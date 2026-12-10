import unittest
from svidreader import filtergraph
import numpy as np
from svidreader.video_supplier import VideoSupplier
import logging

logger = logging.getLogger(__name__)


class DummyIndexVideo(VideoSupplier):
    def __init__(self, num_frames=10):
        super().__init__(num_frames, ())

    def read(self, index, force_type=None):
        return VideoSupplier.convert(np.full(shape=(1, 1, 1), fill_value=index), force_type)


class TestFilterFunctions(unittest.TestCase):
    def test_named_graph(self):
        with filtergraph.get_reader("./test/cubes.mp4", cache=False) as reader:
            fg = filtergraph.create_filtergraph_from_string([reader],
                                                            '[input_0]cache[cached];[cached]tblend[out]')
            fg['out'].get_data(50)
            print("got", 50)
            for i in range(30, 200):
                fg['out'].get_data(i)

    def test_get_reader(self):
        with filtergraph.get_reader("./test/cubes.mp4|tblend",cache=True) as reader:
            reader.get_data(50)
            print("got",50)
            for i in range(30,200):
                reader.get_data(i)

    def test_brackets(self):
        with filtergraph.get_reader("./test/cubes.mp4") as reader:
            np.testing.assert_equal(reader.read(0), reader[0])


    def test_performance(self):
        import time
        with filtergraph.get_reader("./test/cubes.mp4|analyze", cache=True, options={'lib':'np'}) as reader:
            reader.get_data(0)
            starttime = time.time()
            for i in range(1, 301):
                reader.get_data(i)
            logger.log(logging.INFO, f"analyze ran at {300 / (time.time() - starttime)} fps")

    def test_iterator(self):
        reader = DummyIndexVideo(num_frames=10)
        import itertools
        for (i_frame, frame) in enumerate(itertools.islice(reader, 2, 5)):
            assert np.all(reader.get_data(i_frame + 2) == frame)

    def test_permutation(self):
        reader = filtergraph.create_filtergraph_from_string([DummyIndexVideo(num_frames=10)],
                                                            "[input_0]permutate=map=./test/test_permutation.csv")['out']
        assert reader.n_frames == 8
        assert reader.read(5).flatten()[0] == 4

        reader = filtergraph.create_filtergraph_from_string([DummyIndexVideo(num_frames=10)],
                                                            "[input_0]permutate=map=./test/test_permutation.csv:sourceoffset=2")['out']
        assert reader.n_frames == 10
        assert reader.read(4).flatten()[0] == 5

        reader = filtergraph.create_filtergraph_from_string([DummyIndexVideo(num_frames=10)],
                                                            "[input_0]permutate=map=./test/test_permutation.csv:sourceoffset=2:destinationoffset=1")['out']
        assert reader.n_frames == 10
        assert reader.read(4).flatten()[0] == 6


class TestPipelineRoundTrip(unittest.TestCase):
    """to_pipeline_string must produce a pipeline string that
    create_filtergraph_from_string re-parses into an equivalent filter
    graph: graph -> string -> graph -> string is idempotent."""

    PIPELINES = [
        "scale=scale=1.5",
        "[input_0]scale=scale=1.5 [e0];[e0]crop=size=8x8 [e1]",
        "uint8",
        "gaussian=sigma=2.5",
        "math=exp=out=abs(i0):library=numpy",
        "crop=rect=1x2x3x4",
        "convert_colorspace=source=rgb:destination=hsv",
        "fix_overexposure=overexposure_boost=2:rtol=0.001",
        "change_framerate=factor=2",
        "integral_downsample=factor=3",
        "const=frame=3",
        "alphamask=mask=circle",
        "cache=cmax=50:preload=5",
        "argmax=count=2:radius=3",
        "arange=ncols=2",
        "[input_0]scale=scale=1.5 [e0];[input_0]scale=scale=0.5 [e1];[e0][e1]overlay=x=1:y=2",
        "[input_0]scale=scale=1.5 [e0];[e0][e0]concatenate [e1]",
        "permutate=map=./test/test_permutation.csv:sourceoffset=2",
    ]

    def _check(self, pipeline):
        with filtergraph.get_reader("./test/cubes.mp4", cache=False) as reader:
            fg = filtergraph.create_filtergraph_from_string([reader], pipeline)
            inputs, s = fg['out'].to_pipeline_string()
            fg2 = filtergraph.create_filtergraph_from_string(inputs, s)
            inputs2, s2 = fg2['out'].to_pipeline_string()
            self.assertEqual(s, s2,
                             f"round trip not idempotent for {pipeline!r}:\n{s}\n{s2}")
            self.assertEqual(len(inputs), len(inputs2))
            for a, b in zip(inputs, inputs2):
                self.assertIs(a, b)

    def test_round_trip(self):
        for pipeline in self.PIPELINES:
            with self.subTest(pipeline=pipeline):
                self._check(pipeline)

    def test_dump_round_trip(self):
        import os
        import tempfile
        tmpdir = tempfile.mkdtemp(prefix="svidreader_roundtrip_")
        self._check(f'dump=output="{os.path.join(tmpdir, "out.zip")}"')
        self._check(f'dump=output="{os.path.join(tmpdir, "out2.zip")}:mkdir:comment="hello world"')


class TestCopyFiltergraph(unittest.TestCase):
    """copy_filtergraph re-parses the serialized graph, so the copy
    consists of new effect objects with independent state. With
    omit_caches, ImageCache nodes, which only speed up reading and don't
    influence the output data, are dropped from the copy."""

    PIPELINES = [
        "cache=cmax=50 [e0];[e0]scale=scale=1.5",
        "[input_0]scale=scale=1.5 [e0];[e0]cache=cmax=30 [e1];[e1][input_0]overlay=x=1:y=2",
    ]
    FRAMES = (0, 40, 80)

    def _graph_nodes(self, root):
        nodes = []
        seen = set()

        def visit(node):
            if id(node) in seen:
                return
            seen.add(id(node))
            nodes.append(node)
            for inp in (node.inputs or ()):
                visit(inp)

        visit(root)
        return nodes

    def _check_copy(self, pipeline, omit_caches):
        with filtergraph.get_reader("./test/cubes.mp4", cache=False) as reader:
            fg = filtergraph.create_filtergraph_from_string([reader], pipeline)
            orig = fg['out']
            copy = filtergraph.copy_filtergraph(fg, omit_caches=omit_caches)['out']
            self.assertIsNot(copy, orig)
            orig_ids = {id(n) for n in self._graph_nodes(orig) if n.inputs}
            for node in self._graph_nodes(copy):
                if node.inputs:
                    # Every non-root node of the copy is a new object.
                    self.assertNotIn(id(node), orig_ids)
                else:
                    # The root readers are shared with the original graph.
                    self.assertIs(node, reader)
            copy_caches = [n for n in self._graph_nodes(copy)
                           if isinstance(n, filtergraph.ImageCache)]
            orig_caches = [n for n in self._graph_nodes(orig)
                           if isinstance(n, filtergraph.ImageCache)]
            if omit_caches:
                self.assertEqual(copy_caches, [])
            else:
                self.assertEqual(len(copy_caches), len(orig_caches))
            self.assertEqual(copy.n_frames, orig.n_frames)
            orig_cached_sizes = {id(c): len(c.cached) for c in orig_caches}
            copy_frames = [copy.read(i) for i in self.FRAMES]
            # Reading the copy must not touch the original cache state.
            for c in orig_caches:
                self.assertEqual(len(c.cached), orig_cached_sizes[id(c)])
            orig_frames = [orig.read(i) for i in self.FRAMES]
            for a, b in zip(orig_frames, copy_frames):
                np.testing.assert_array_equal(a, b)

    def test_copy(self):
        for pipeline in self.PIPELINES:
            with self.subTest(pipeline=pipeline):
                self._check_copy(pipeline, omit_caches=False)

    def test_copy_omit_caches(self):
        for pipeline in self.PIPELINES:
            with self.subTest(pipeline=pipeline):
                self._check_copy(pipeline, omit_caches=True)

    def test_copy_omit_caches_cache_only(self):
        with filtergraph.get_reader("./test/cubes.mp4", cache=False) as reader:
            fg = filtergraph.create_filtergraph_from_string([reader], "cache=cmax=50")
            self.assertIsInstance(fg['out'], filtergraph.ImageCache)
            copy = filtergraph.copy_filtergraph(fg, omit_caches=True)['out']
            # With the cache dropped, the graph consists only of the reader.
            self.assertIs(copy, reader)


if __name__ == '__main__':
    unittest.main()

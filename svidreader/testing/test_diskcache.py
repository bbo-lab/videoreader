import os
import shutil
import tempfile
import unittest

import numpy as np

from svidreader.video_supplier import VideoSupplier
from svidreader.cache.diskcache import DiskImageCache
from svidreader import filtergraph


class Uint8IndexVideo(VideoSupplier):
    """uint8 frames whose value encodes the index, with a controllable layout."""

    def __init__(self, num_frames=10, shape=(2, 3, 1)):
        super().__init__(num_frames, ())
        self.shape = shape

    def read(self, index, force_type=None):
        arr = np.full(shape=self.shape, fill_value=index, dtype=np.uint8)
        return VideoSupplier.convert(arr, force_type)


class FloatVideo(VideoSupplier):
    def __init__(self, num_frames=3):
        super().__init__(num_frames, ())

    def read(self, index, force_type=None):
        arr = np.full(shape=(2, 2), fill_value=index, dtype=np.float32)
        return VideoSupplier.convert(arr, force_type)


class TestDiskImageCache(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="diskcache_test_")

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_write_then_read_back(self):
        reader = Uint8IndexVideo(num_frames=5, shape=(2, 3, 1))
        cache = DiskImageCache(reader, base_dir=self.tmpdir, hashcode="abc")
        try:
            # Slow path: not on disk yet. Must return the child's data
            # immediately, without waiting for the background encode.
            first = cache.read(2)
            np.testing.assert_equal(first, np.full((2, 3, 1), 2, dtype=np.uint8))

            cache.flush()
            # The frame must now be on disk.
            self.assertTrue(os.path.isfile(os.path.join(cache.cache_dir, "2.png")))

            # Fast path: served from disk, identical to the first read.
            second = cache.read(2)
            np.testing.assert_equal(second, first)
        finally:
            cache.close()

    def test_color_roundtrip(self):
        frames = 4
        reader = Uint8IndexVideo(num_frames=frames, shape=(2, 2, 3))
        cache = DiskImageCache(reader, base_dir=self.tmpdir, hashcode="col")
        try:
            for i in range(frames):
                # First read (slow path) must already be correct.
                np.testing.assert_equal(cache.read(i),
                                        np.full((2, 2, 3), i, dtype=np.uint8))
            cache.flush()
            for i in range(frames):
                # Second read (fast path) must be identical.
                np.testing.assert_equal(cache.read(i),
                                        np.full((2, 2, 3), i, dtype=np.uint8))
        finally:
            cache.close()

    def test_non_cacheable_dtype_bypasses_disk(self):
        # float32 is not losslessly storable in a PNG, so it must never be
        # written -- the cache must remain transparent for it.
        cache = DiskImageCache(FloatVideo(), base_dir=self.tmpdir, hashcode="fl")
        try:
            np.testing.assert_allclose(cache.read(1), np.full((2, 2), 1, dtype=np.float32))
            cache.flush()
            files = os.listdir(cache.cache_dir)
            self.assertEqual(files, [], f"non-cacheable frame was written: {files}")
        finally:
            cache.close()

    def test_fast_path_matches_child(self):
        reader = Uint8IndexVideo(num_frames=3, shape=(2, 2, 1))
        cache = DiskImageCache(reader, base_dir=self.tmpdir, hashcode="fp")
        try:
            for i in range(3):
                cache.read(i)
            cache.flush()
            for i in range(3):
                np.testing.assert_equal(cache.read(i), reader.read(i, force_type=np))
        finally:
            cache.close()

    def test_filtergraph_effect(self):
        reader = Uint8IndexVideo(num_frames=6, shape=(2, 2, 1))
        fg = filtergraph.create_filtergraph_from_string(
            [reader],
            f'[input_0]diskcache=dir={self.tmpdir}:hashcode=fg[out]')
        out = fg['out']
        try:
            np.testing.assert_equal(out.read(3), np.full((2, 2, 1), 3, dtype=np.uint8))
            out.flush()
            np.testing.assert_equal(out.read(3), np.full((2, 2, 1), 3, dtype=np.uint8))
        finally:
            out.close()


if __name__ == '__main__':
    unittest.main()

import json
import os
import subprocess
import tempfile
import unittest

import imageio_ffmpeg
import numpy as np

from svidreader import filtergraph
from svidreader.videowrapper.pyav_video_wrapper import PyAvVideoReader

WIDTH, HEIGHT, N_FRAMES = 64, 40, 6
SENSOR = {"offset": [8, 4], "size": [1456, 1088], "clock": 0, "exposure": 2.0, "gain": 15.0}
METADATA = {"format_version": 1, "header": {"camera_type": "Basler", "sensor": SENSOR}}


def write_video(filename, metadata=None):
    """ Writes a gray video, with the tag that ccvtools writes for videos converted from ccv files if metadata is
    given """
    images = np.random.default_rng(1).integers(0, 256, size=(N_FRAMES, HEIGHT, WIDTH), dtype=np.uint8)
    tags = [] if metadata is None else ["-metadata", "CCV_METADATA=" + json.dumps(metadata)]
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error",
                    "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{WIDTH}x{HEIGHT}", "-r", "25", "-i", "pipe:0",
                    "-c:v", "ffv1", "-pix_fmt", "gray"] + tags + [filename],
                   input=images.tobytes(), check=True)


class TestBboMetadata(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.plain = os.path.join(self.tmp.name, "plain.mkv")
        self.tagged = os.path.join(self.tmp.name, "tagged.mkv")
        write_video(self.plain)
        write_video(self.tagged, METADATA)

    def tearDown(self):
        self.tmp.cleanup()

    def readers(self, filename):
        yield "iio", filtergraph.get_reader(filename, backend="iio", cache=False)
        yield "decord", filtergraph.get_reader(filename, backend="decord")
        yield "pyav", PyAvVideoReader(filename, hwaccel=None)

    def test_video_with_tags(self):
        for backend, reader in self.readers(self.tagged):
            with self.subTest(backend=backend), reader:
                mdata = reader.get_meta_data()
                self.assertEqual(mdata["sensor"], SENSOR)
                self.assertEqual(mdata["ccv"], METADATA)

    def test_video_without_tags_has_offset_zero(self):
        for backend, reader in self.readers(self.plain):
            with self.subTest(backend=backend), reader:
                mdata = reader.get_meta_data()
                self.assertEqual(mdata["sensor"], {"offset": [0, 0], "size": [WIDTH, HEIGHT]})
                self.assertNotIn("ccv", mdata)


if __name__ == "__main__":
    unittest.main()

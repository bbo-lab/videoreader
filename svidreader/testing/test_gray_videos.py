import os
import subprocess
import tempfile
import unittest

import imageio_ffmpeg
import numpy as np

from svidreader import SVidReader, filtergraph

WIDTH, HEIGHT, N_FRAMES = 64, 40, 6


def write_video(filename, images, pix_fmt, codec="ffv1"):
    """ Writes gray images (frames x height x width, uint8 or uint16) as a video with the given pixel format """
    in_fmt = "gray" if images.dtype == np.uint8 else "gray16le"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error",
                    "-f", "rawvideo", "-pix_fmt", in_fmt, "-s", f"{images.shape[2]}x{images.shape[1]}", "-r", "25",
                    "-i", "pipe:0", "-c:v", codec, "-pix_fmt", pix_fmt, filename],
                   input=images.astype("<u2" if in_fmt == "gray16le" else np.uint8).tobytes(), check=True)


class TestGrayVideos(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(1)
        self.images8 = rng.integers(0, 256, size=(N_FRAMES, HEIGHT, WIDTH), dtype=np.uint8)
        self.images16 = rng.integers(0, 65536, size=(N_FRAMES, HEIGHT, WIDTH), dtype=np.uint16)

    def tearDown(self):
        self.tmp.cleanup()

    def file(self, name):
        return os.path.join(self.tmp.name, name)

    def test_gray8_is_read_as_gray(self):
        filename = self.file("gray.mkv")
        write_video(filename, self.images8, "gray")
        with filtergraph.get_reader(filename, backend="iio", cache=False) as reader:
            self.assertEqual(len(reader), N_FRAMES)
            for fr in (0, 3, 1, N_FRAMES - 1):
                frame = reader.get_data(fr)  # 2D, as for ccv files
                self.assertEqual(frame.dtype, np.uint8)
                np.testing.assert_equal(frame, self.images8[fr])
                np.testing.assert_equal(reader.read(fr), self.images8[fr][:, :, np.newaxis])
            self.assertEqual(tuple(reader.improps().shape)[1:], (HEIGHT, WIDTH))

    def test_gray16_is_read_as_gray(self):
        filename = self.file("gray16.mkv")
        write_video(filename, self.images16, "gray16le")
        with filtergraph.get_reader(filename, backend="iio", cache=False) as reader:
            for fr in (0, 3, 1, N_FRAMES - 1):
                frame = reader.get_data(fr)
                self.assertEqual(frame.dtype, np.uint16)
                np.testing.assert_equal(frame, self.images16[fr])

    def test_gray_with_cache_and_hashes(self):
        filename = self.file("gray.mkv")
        write_video(filename, self.images8, "gray")
        with SVidReader(filename) as reader:  # Default: frames go through an ImageCache
            for fr in (2, 0, 5):
                np.testing.assert_equal(reader.get_data(fr), self.images8[fr])
        with SVidReader(filename, calc_hashes=True, hash_iterator=lambda frames, total=None: frames,
                        cache=False) as reader:
            self.assertEqual(len(reader.hashes), N_FRAMES)
            for fr in (2, 0, 5):
                np.testing.assert_equal(reader.get_data(fr), self.images8[fr])

    def test_colour_video_stays_colour(self):
        filename = self.file("yuv.mkv")
        write_video(filename, self.images8, "yuv420p", codec="libx264")
        with filtergraph.get_reader(filename, backend="iio", cache=False) as reader:
            self.assertEqual(reader.get_data(0).shape, (HEIGHT, WIDTH, 3))


if __name__ == "__main__":
    unittest.main()

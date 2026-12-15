""" A ccv file and the lossless video that ccvtools converts it to have to read exactly the same through svidreader:
the same frames (values, shape, dtype) and the same sensor metadata. """

import os
import tempfile
import unittest

import numpy as np
from ccvtools import conversion
from ccvtools.rawio.CamCommandoFormat import FRAME_FIELDS
from ccvtools.rawio.ccv_header import CamCommandoHeader

from svidreader import SVidReader, filtergraph

WIDTH, HEIGHT, N_FRAMES = 64, 40, 300  # More frames than one group of pictures of the video
SENSOR = dict(offset=[8, 4], size=[1456, 1088], clock=0, exposure=2.0, gain=15.0)


def write_ccv(path):
    """ Writes a ccv file (8 bit, header version 0.13) and returns its images """
    images = np.random.default_rng(1).integers(0, 256, size=(N_FRAMES, HEIGHT, WIDTH), dtype=np.uint8)
    fields = dict(header_size=0,
                  camera_type=dict(length=6, data=b"Basler"),
                  header_version=0.13,
                  image_type=dict(length=5, data=b"Mono8"),
                  bytes_per_pixel=1, bits_per_pixel=8,
                  frame_bytes_on_disk=WIDTH * HEIGHT + FRAME_FIELDS.size + 1,
                  width=WIDTH, height=HEIGHT, frame_rate=200.0, packed=0, frame_count=N_FRAMES,
                  sensor=SENSOR)
    fields["header_size"] = len(CamCommandoHeader.build(fields))
    with open(path, "wb") as file:
        file.write(CamCommandoHeader.build(fields))
        for i in range(N_FRAMES):
            file.write(images[i].tobytes())
            file.write(FRAME_FIELDS.pack(1000 + i, 3719714.3 + i / 200, 5000000 * i))
            file.write(b"\x00")
    return images


class TestConvertedCcv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ccv = os.path.join(cls.tmp.name, "video.ccv")
        cls.mkv = os.path.join(cls.tmp.name, "video.mkv")
        cls.images = write_ccv(cls.ccv)
        conversion.convert(cls.ccv, cls.mkv, codec="ffv1", progress=False)
        # Frames in sequence, backwards, and in jumps
        rng = np.random.default_rng(2)
        cls.frame_order = (list(range(N_FRAMES)) + list(range(N_FRAMES - 1, N_FRAMES - 40, -1))
                           + rng.integers(0, N_FRAMES, size=60).tolist())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def compare_readers(self, ccv_reader, mkv_reader):
        self.assertEqual(len(mkv_reader), len(ccv_reader))
        self.assertEqual(len(mkv_reader), N_FRAMES)
        self.assertEqual(mkv_reader.get_meta_data()["sensor"], ccv_reader.get_meta_data()["sensor"])
        self.assertEqual(mkv_reader.get_meta_data()["sensor"], SENSOR)
        for fr in self.frame_order:
            for method in ("get_data", "read"):
                from_ccv = getattr(ccv_reader, method)(fr)
                from_mkv = getattr(mkv_reader, method)(fr)
                self.assertEqual(from_mkv.shape, from_ccv.shape, f"{method}({fr})")
                self.assertEqual(from_mkv.dtype, from_ccv.dtype, f"{method}({fr})")
                if not np.array_equal(from_mkv, from_ccv):
                    self.fail(f"{method}({fr}) differs between ccv and converted video")
            if not np.array_equal(mkv_reader.get_data(fr), self.images[fr]):
                self.fail(f"Frame {fr} of the converted video differs from the image written to the ccv file")

    def test_iio_backend(self):
        """ The backend that calibcam uses """
        with filtergraph.get_reader(self.ccv, backend="iio", cache=False) as ccv_reader, \
                filtergraph.get_reader(self.mkv, backend="iio", cache=False) as mkv_reader:
            self.compare_readers(ccv_reader, mkv_reader)

    def test_iio_backend_with_cache(self):
        with SVidReader(self.ccv) as ccv_reader, SVidReader(self.mkv) as mkv_reader:
            self.compare_readers(ccv_reader, mkv_reader)

    def test_decord_backend(self):
        with filtergraph.get_reader(self.ccv, backend="iio", cache=False) as ccv_reader, \
                filtergraph.get_reader(self.mkv, backend="decord") as mkv_reader:
            self.assertEqual(mkv_reader.get_meta_data()["sensor"], ccv_reader.get_meta_data()["sensor"])
            for fr in self.frame_order:
                from_ccv, from_mkv = ccv_reader.read(fr), mkv_reader.read(fr)
                self.assertEqual(from_mkv.shape, from_ccv.shape)
                self.assertEqual(from_mkv.dtype, from_ccv.dtype)
                if not np.array_equal(from_mkv, from_ccv):
                    self.fail(f"read({fr}) differs between ccv and converted video")

    def test_frame_metadata_from_readers(self):
        """ Readers return the per-frame table of the video, with and without cache and for each backend """
        expected = conversion.read_frame_metadata(self.ccv)
        readers = [filtergraph.get_reader(self.mkv, backend="iio", cache=False), SVidReader(self.mkv),
                   filtergraph.get_reader(self.mkv, backend="decord"),
                   filtergraph.get_reader(self.ccv, backend="iio", cache=False)]
        for reader in readers:
            with reader:
                table = reader.get_frame_metadata()
                self.assertEqual(len(table), N_FRAMES)
                np.testing.assert_array_equal(table, expected)
                self.assertEqual(table["index"][3], 1003)
                self.assertIs(reader.get_frame_metadata(), table)  # Read from the file once

    def test_no_frame_metadata(self):
        """ A video that was not converted from a ccv file has no per-frame table """
        import imageio
        plain = os.path.join(self.tmp.name, "plain.mkv")
        with imageio.get_writer(plain, fps=25, codec="ffv1", pixelformat="gray", macro_block_size=1) as writer:
            for image in self.images[:5]:
                writer.append_data(image)
        with filtergraph.get_reader(plain, backend="iio", cache=False) as reader:
            self.assertIsNone(reader.get_frame_metadata())

    def test_frame_metadata(self):
        from_ccv = conversion.read_frame_metadata(self.ccv)
        from_mkv = conversion.read_frame_metadata(self.mkv)
        self.assertEqual(len(from_mkv), N_FRAMES)
        np.testing.assert_array_equal(from_mkv, from_ccv)
        self.assertEqual(conversion.read_metadata(self.mkv)["header"], conversion.read_metadata(self.ccv)["header"])


if __name__ == "__main__":
    unittest.main()

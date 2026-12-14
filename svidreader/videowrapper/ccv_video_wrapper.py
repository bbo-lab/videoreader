"""Reading of ccv files with the imageio format of ccvtools (see svidreader.reader.SVidReader)."""

import imageio.v2 as iio2


class CcvReader:
    """Frames of a ccv file from a single imageio (v2) reader that stays open, with the interface that SVidReader
    uses of imageio's v3 readers."""

    def __init__(self, iio2_reader):
        self.iio2_reader = iio2_reader
        self.n_frames = len(iio2_reader)

    def read(self, index, **kwargs):
        return self.iio2_reader.get_data(int(index))

    def __len__(self):
        return self.n_frames

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self, recursive=False):
        self.iio2_reader.close()


def open_video(video):
    """Opens a ccv file. Returns the reader and the metadata of the file, with plain Python types.

    One reader for the whole lifetime: imageio's v3 interface would open the file anew for every frame (seek to the
    start, parse the header, seek to the frame), which is slow on network file systems and keeps the ccv reader from
    reading frames ahead in blocks.
    """
    # This import is needed for imageio to read ccv files, even though it is not used directly.
    from ccvtools import rawio  # noqa
    iio2_reader = iio2.get_reader(video)
    mdata = iio2_reader.get_meta_data()
    mdata["sensor"] = dict(mdata["sensor"])
    for key in ["offset", "size"]:
        mdata["sensor"][key] = list(mdata["sensor"][key])
    del mdata["sensor"]["_io"]
    return CcvReader(iio2_reader), mdata

"""Reading of videos with imageio's pyav plugin (backend "iio", see svidreader.reader.SVidReader) in the pixel
format of the video: imageio converts all frames to RGB unless a format is given."""

import imageio.v3 as iio


class PixelFormatReader:
    """Frames of an imageio (v3) reader in a given pixel format instead of RGB, e.g. "gray" for 2D frames."""

    def __init__(self, reader, pixel_format):
        self.reader = reader
        self.pixel_format = pixel_format
        self.n_frames = getattr(reader, "n_frames", 0)

    def read(self, index, **kwargs):
        return self.reader.read(index=index, format=self.pixel_format)

    def __iter__(self):
        return self.reader.iter(format=self.pixel_format)

    def __len__(self):
        return self.n_frames

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self, recursive=False):
        self.reader.close()


def gray_pixel_format(video_format):
    """Pixel format to read the frames of a gray video in, None for videos with colour.

    8 bit videos are read as "gray" (uint8), videos with more bits as "gray16le" (uint16, in which the values are
    scaled to the full 16 bit by the decoder).
    """
    video_format = str(video_format)
    if video_format == "gray":
        return "gray"
    if video_format.startswith("gray") and video_format[4:6].isdigit():  # gray10le, gray12le, gray16be, ...
        return "gray16le"
    return None


def open_video(video, plugin, video_format, vprops):
    """Opens a video with imageio. Gray videos are read as gray images (2D, as the frames of ccv files).

    video_format is the pixel format of the video (entry of imageio's immeta), vprops its improps.
    Returns the reader, the improps of the frames as they are read, and the pixel format that frames are read in
    (None: RGB, as imageio returns them).
    """
    reader = iio.imopen(video, "r", plugin=plugin)
    pixel_format = gray_pixel_format(video_format)
    if pixel_format is not None:
        vprops = iio.improps(video, plugin=plugin, format=pixel_format)
        reader = PixelFormatReader(reader, pixel_format)
    return reader, vprops, pixel_format

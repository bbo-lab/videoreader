import logging
from copy import deepcopy

logger = logging.getLogger(__name__)


def _from_ccv_tags(mdata, tags):
    """ Metadata of videos that ccvtools converted from ccv files (tag CCV_METADATA). Returns the standard entries,
    or None if the video has no such tag. mdata gets the entry 'ccv' with the complete metadata of this format (ccv
    header and conversion parameters). """
    try:
        from ccvtools import conversion
    except ImportError:
        logger.warning("ccvtools is too old to read the metadata of videos that were converted from ccv files")
        return None
    # The per-frame table of MP4 files is a large encoded string, it is read with ccvtools.conversion
    for key in [key for key in mdata if isinstance(key, str) and key.upper() == conversion.FRAMES_TAG]:
        del mdata[key]
    ccv = conversion.metadata_from_tags(tags)
    if ccv is None:
        return None
    mdata["ccv"] = ccv
    sensor = ccv.get("header", {}).get("sensor")
    return None if sensor is None else {"sensor": deepcopy(sensor)}


# The metadata formats that are translated to the standard entries. The first one that a video has is used.
FORMATS = (_from_ccv_tags,)


def read_frame_metadata(filename):
    """ Per-frame metadata of a video: a numpy structured array with one row per frame, or None if the video holds
    none. For ccv files and for videos that ccvtools converted from ccv files, the columns are source_frame (position
    of the frame in the ccv file), index (frame number stored with the frame), timestamp_computer, timestamp_cam and
    extra (see ccvtools.conversion).

    The table is read from the file with each call, which takes a moment for long videos (ccv files: minutes).
    """
    try:
        from ccvtools import conversion
    except ImportError:
        logger.warning("ccvtools is too old to read the per-frame metadata of videos")
        return None
    return conversion.read_frame_metadata(str(filename))


def add_bbo_metadata(mdata, tags=None, size=None, filename=None):
    """ Adds the metadata that tools of the BBO lab expect of a video to the metadata of a video.

    The standard entry is 'sensor', with the offset of the recorded field on the sensor ('offset') and the size of
    the sensor ('size'), as the metadata of a ccv file has it. Videos may hold this in different formats (see
    FORMATS), which are translated here. For videos that hold none, the offset is [0, 0] and the size of the sensor
    is the size of the frames.

    The tags of the video and the size of its frames (width, height) are taken from tags and size, or read from the
    file if only filename is given.
    """
    if (tags is None or size is None) and filename is not None:
        try:
            import av
            with av.open(filename) as container:
                if tags is None:
                    tags = dict(container.metadata)
                if size is None:
                    stream = container.streams.video[0]
                    size = (stream.width, stream.height)
        except Exception as e:
            logger.warning(f"Could not read tags and frame size of {filename}: {e}")

    for translate in FORMATS:
        entries = translate(mdata, tags)
        if entries is not None:
            mdata.update(entries)
            break

    if "sensor" not in mdata:
        mdata["sensor"] = {"offset": [0, 0]}
        if size is not None:
            mdata["sensor"]["size"] = [int(size[0]), int(size[1])]
    return mdata

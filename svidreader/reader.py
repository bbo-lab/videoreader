import hashlib
import threading
from copy import deepcopy

import imageio.v3 as iio
import os
import numpy as np
from svidreader.video_supplier import VideoSupplier
from svidreader.imagecache import ImageCache
from svidreader.bbo_metadata import add_bbo_metadata
from svidreader.videowrapper import ccv_video_wrapper, iio_video_wrapper
import logging
logger = logging.getLogger(__name__)


class SVidReader(VideoSupplier):
    _read_lock = threading.RLock()  # Replaced by a lock of its own for each reader that gets as far as opening
    _closed = False

    def __init__(self, video, calc_hashes=False, hash_iterator=iter, cache=None):
        video = str(video)
        self._read_lock = threading.RLock()

        self.video = video
        self.vprops = []
        self.hashes = []
        self.last_frame = -1
        self.has_issues = False
        self.plugin = "pyav"
        self.hash = None
        self.pixel_format = None  # Set for gray videos, their frames are read with one channel

        if video[-4:] == '.ccv':
            # This import is needed for imageio to read ccv files, even though it is not used directly.
            from ccvtools import rawio
            self.plugin = None

        pipe = self.video.find("|")
        if pipe >= 0:
            self.video = self.video[0:pipe]
        if not os.path.exists(self.video):
            raise FileNotFoundError(f"Video file {self.video} does not exist.")
        self.vprops = iio.improps(self.video, plugin=self.plugin)
        self.mdata = iio.immeta(self.video, plugin=self.plugin, exclude_applied=False)
        if video[-4:] == '.ccv':
            self.reader, self.mdata = ccv_video_wrapper.open_video(self.video)
        else:
            # Videos that were converted from ccv files hold the sensor offset in their tags, others get offset 0
            add_bbo_metadata(self.mdata, tags=dict(self.mdata),
                             size=(self.vprops.shape[2], self.vprops.shape[1]))
            self.reader, self.vprops, self.pixel_format = iio_video_wrapper.open_video(
                self.video, self.plugin, self.mdata.get("video_format"), self.vprops)
            self.reader.n_frames = self.vprops.shape[0]
            if self.reader.n_frames == 0:
                duration = self.mdata.get("DURATION")
                fps = self.mdata.get("fps")

                if duration and fps:
                    h, m, s = duration.split(":")
                    total_seconds = int(h) * 3600 + int(m) * 60 + float(s)
                    self.reader.n_frames = int(round(total_seconds * fps))
                else:
                    # Fallback: count manually (slower)
                    count = 0
                    for _ in self.reader:
                        count += 1
                    self.reader.n_frames = count
        if cache is None:
            self.reader.get_key_indices = lambda : None
            self.reader = ImageCache(self.reader, maxcount=500)
        elif cache != False:
            cache.inputs = (self.reader,)
            self.reader = cache

        if pipe >= 0:
            import svidreader.filtergraph as filtergraph
            self.reader = filtergraph.create_filtergraph_from_string([self.reader],video[pipe+1:len(video)])['out']

        if calc_hashes:
            # The hashes are compared with frames of get_data, so they need the same pixel format
            format_options = {} if self.pixel_format is None else {"format": self.pixel_format}
            for img in hash_iterator(iio.imiter(video,
                                                plugin=self.plugin,
                                                thread_type="FRAME",
                                                thread_count=16,
                                                **format_options
                                                ), total=self.reader.n_frames):
                self.hashes.append(hashlib.md5(img).hexdigest())
        self.n_frames = self.reader.n_frames
        self.mdata['num_frames'] = self.n_frames

        # Without cache, the reader is the one of imageio, which is no part of a filter graph: this is a root reader
        super().__init__(n_frames=self.n_frames,
                         inputs=(self.reader,) if isinstance(self.reader, VideoSupplier) else ())

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        self.close()

    def get_fps(self):
        return self.mdata.get("fps")

    def close(self, recursive=False):
        # Not while a frame is read: caches read ahead in other threads, and imageio's reader crashes if it is
        # closed during a read or read after it was closed
        with self._read_lock:
            if not self._closed:
                self._closed = True
                if getattr(self, "reader", None) is not None:
                    self.reader.close()

    def _read(self, index):
        with self._read_lock:
            if self._closed:
                raise RuntimeError(f"{self.video} is closed")
            return self.reader.read(index=index)

    def get_data(self, fr_idx):
        requ_idx = fr_idx
        # If we know this file is problematic, start with one frame earlier, as going backwards is expensive
        if self.has_issues and requ_idx >= 1 and self.last_frame + 1 != fr_idx:
            requ_idx = requ_idx - 1

        img = self._read(requ_idx)

        if len(self.hashes) == 0:
            return img

        fr_hash = self.hashes[fr_idx]
        imghash = hashlib.md5(img).hexdigest()

        tries = 0
        while imghash != fr_hash:
            cur_fr_idx = self.hashes.index(imghash)
            logger.log(logging.WARNING, f"SVidReader: Wanted {fr_idx}, tryed {requ_idx}, got {cur_fr_idx},")
            self.has_issues = True
            if tries > 5:
                logger.log(logging.ERROR, "quitting")
                raise FrameNotFoundError()
            tries += 1

            requ_idx = requ_idx + fr_idx - cur_fr_idx
            logger.log(logging.WARNING, f"try {requ_idx}")

            img = self._read(requ_idx)
            imghash = hashlib.md5(img).hexdigest()

        return img

    def __hash__(self, fast_unsafe=False):
        # Currently, this function is just used to get hash which is used as src_id of the video.
        block_size = 65536
        hash_fun = hashlib.md5()

        if fast_unsafe:
            read_max = block_size * 100
            read_bytes = 0
            with open(self.video, 'rb') as f:
                buffer = f.read(block_size)
                while len(buffer) > 0 and read_bytes < read_max:  # arbitrary count limit
                    hash_fun.update(buffer[0:min(len(buffer), read_max - read_bytes)])
                    read_bytes += len(buffer)
                    buffer = f.read(block_size)
            return int(hash_fun.hexdigest(), 16)

        with open(self.video, 'rb') as f:
            if self.hash is None:
                buffer = f.read(block_size)
                while len(buffer) > 0 :  # arbitrary count limit
                    hash_fun.update(buffer)
                    buffer = f.read(block_size)
                self.hash = int(hash_fun.hexdigest(), 16)
            return self.hash

    def read(self, index, force_type=None):
        tmp = self.get_data(fr_idx = index)
        if len(tmp.shape) == 2:
            tmp = tmp[:,:,np.newaxis]
        return VideoSupplier.convert(tmp, force_type)

    def improps(self):
        return deepcopy(self.vprops)

    def get_meta_data(self):
        return deepcopy(self.mdata)

    def __len__(self):
        return self.n_frames

    def get_key_indices(self):
        return None

class FrameNotFoundError(Exception):
    pass

import os
import logging
from threading import Lock
from concurrent.futures import ThreadPoolExecutor, wait

import numpy as np
import hashlib
import imageio.v3 as iio

from svidreader.video_supplier import VideoSupplier

logger = logging.getLogger(__name__)


class DiskImageCache(VideoSupplier):
    """
    A :class:`VideoSupplier` that caches frames as PNG files on disk.

    For a given frame index the cache looks for an already encoded image at
    ``<base_dir>/<hashcode>/<index>.png``.

    * If the file is present it is decoded and returned directly (fast path).
    * Otherwise the frame is read from the wrapped child supplier and handed
      back immediately, while a background worker encodes the frame and
      writes it to disk so that the next read hits the fast path.

    The encode + write therefore never delays the return of the current frame.

    The *hashcode* identifies the source video and thus the cache directory.
    It is **not** implemented here -- a separate component will provide it.
    Until then a per-instance placeholder is used (see :meth:`_get_hashcode`).
    Pass ``hashcode=`` to the constructor to override the placeholder.

    Only frames that a PNG can store **losslessly** are cached, because the
    cache must never hand back altered data:

    * ``uint8`` -- any layout (grayscale, RGB, RGBA)
    * ``uint16`` -- single channel only (PNG has no 16-bit RGB)

    Frames of any other dtype (float, int, ...) or non-array payloads are
    always served from the child supplier and never written. If an encode
    fails, the error is logged and the frame is simply not cached.
    """

    def __init__(self,
                 reader,
                 base_dir="/tmp",
                 hashcode=None,
                 extension=".png",
                 num_workers=1):
        super().__init__(n_frames=len(reader), inputs=(reader,))
        # Initialize thread state up front so close() is safe even if the
        # rest of construction raises (e.g. an invalid base_dir).
        self._write_lock = Lock()
        self._pending = set()    # indices with an in-flight background write
        self._futures = []       # in-flight write futures (used by :meth:`flush`)
        self._executor = None
        self.base_dir = base_dir
        self.extension = extension
        if hashcode is None:
            hashcode = self._get_hashcode()
        self.hashcode = str(hashcode)
        self.cache_dir = os.path.join(base_dir, self.hashcode)
        os.makedirs(self.cache_dir, exist_ok=True)

        self._executor = ThreadPoolExecutor(max_workers=num_workers,
                                            thread_name_prefix="diskimagecache")

    # ------------------------------------------------------------------ #
    # hashcode
    # ------------------------------------------------------------------ #
    def _get_hashcode(self):
        str = self.to_pipeline_string()
        return hashlib.md5(str.encode()).hexdigest()

    # ------------------------------------------------------------------ #
    # paths / helpers
    # ------------------------------------------------------------------ #
    def _frame_path(self, index):
        return os.path.join(self.cache_dir, f"{index}{self.extension}")

    @staticmethod
    def _is_cacheable(data):
        """True if a PNG can store this array losslessly."""
        if not isinstance(data, np.ndarray):
            return False
        if data.dtype == np.uint8:
            return True
        if data.dtype == np.uint16:
            # PNG stores 16-bit samples only as a single channel.
            squeezed = data
            if squeezed.ndim == 3 and squeezed.shape[-1] == 1:
                squeezed = squeezed[:, :, 0]
            return squeezed.ndim == 2
        return False

    # ------------------------------------------------------------------ #
    # reading
    # ------------------------------------------------------------------ #
    def read(self, index, force_type=None):
        if index >= self.n_frames:
            raise Exception(f'Out of bounds, frame {index} of {self.n_frames} requested')
        path = self._frame_path(index)
        if os.path.isfile(path):
            return VideoSupplier.convert(self._load_frame(path), force_type)
        data = self.inputs[0].read(index=index, force_type=force_type)
        self._schedule_write(index, data, path)
        return VideoSupplier.convert(data, force_type)

    def _load_frame(self, path):
        img = iio.imread(path)
        if isinstance(img, np.ndarray) and img.ndim == 2:
            img = img[:, :, np.newaxis]
        return img

    # ------------------------------------------------------------------ #
    # background writing
    # ------------------------------------------------------------------ #
    def _schedule_write(self, index, data, path):
        arr = VideoSupplier.convert(data, module=np)
        if not self._is_cacheable(arr):
            return None
        with self._write_lock:
            if index in self._pending:
                return None
            self._pending.add(index)
            self._futures = [f for f in self._futures if not f.done()]
            try:
                fut = self._executor.submit(self._write_task, index, arr, path)
            except RuntimeError:  # executor already shut down
                self._pending.discard(index)
                return None
            self._futures.append(fut)
        return fut

    def _write_task(self, index, arr, path):
        try:
            DiskImageCache._write_frame(arr, path)
        except Exception as e:
            logger.log(logging.ERROR,
                       f"DiskImageCache: failed to write frame {index} to {path}: {e}")
        finally:
            with self._write_lock:
                self._pending.discard(index)

    @staticmethod
    def _write_frame(arr, path):
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[:, :, 0]
        tmp = f"{path}.tmp.png"
        iio.imwrite(tmp, arr)
        os.replace(tmp, path)

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def flush(self):
        """Block until all pending background writes have finished."""
        if getattr(self, '_executor', None) is None:
            return
        with self._write_lock:
            futures = list(self._futures)
        wait(futures)

    def close(self, recursive=False):
        executor = getattr(self, '_executor', None)
        if executor is not None:
            executor.shutdown(wait=True)
            self._executor = None
        super().close(recursive=recursive)

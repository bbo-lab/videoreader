import logging
from threading import Lock

import numpy as np
import PyNvVideoCodec as nvc

from svidreader.video_supplier import VideoSupplier
from svidreader.bbo_metadata import add_bbo_metadata

logger = logging.getLogger(__name__)


class PyNvVideoCodecReader(VideoSupplier):
    def __init__(self, filename, gpu_id=0):
        logger.warning(
            "PyNvVideoCodecReader: random frame access (seeking to a non-"
            "consecutive frame index) is not working as expected yet. "
            "Sequential reads work; expect incorrect results when frames "
            "are requested out of order."
        )
        self.filename = filename
        self.video = filename
        self.mutex = Lock()

        self.vr = nvc.SimpleDecoder(
            filename,
            gpu_id=gpu_id,
            use_device_memory=False,
            output_color_type=nvc.OutputColorType.RGB,
            need_scanned_stream_metadata=True,
        )

        self._metadata = self.vr.get_stream_metadata()

        super().__init__(
            n_frames=len(self.vr),
            inputs=(),
        )

        self.count = 0
        self.last_index = -1
        self.closed = False

    def get_fps(self):
        fps = getattr(self._metadata, "average_fps", None)

        if fps is not None:
            return float(fps)

        fps = getattr(self._metadata, "avg_frame_rate", None)

        if fps is not None:
            return float(fps)

        raise RuntimeError("Could not determine video FPS")

    def get_key_indices(self):
        metadata = self.vr.get_scanned_stream_metadata()

        indices = getattr(metadata, "key_frame_indices", None)

        if indices is None:
            indices = getattr(metadata, "keyframe_indices", None)

        if indices is None:
            raise RuntimeError(
                "PyNvVideoCodec did not expose keyframe indices"
            )

        return np.asarray(indices, dtype=int)

    def read(self, index, force_type=None):
        index = int(index)

        if index < 0 or index >= self.n_frames:
            raise IndexError(
                f"Frame index {index} outside "
                f"[0, {self.n_frames - 1}]"
            )

        if index != self.last_index + 1:
            logging.debug(
                "Non-sequential %s -> %s",
                self.last_index,
                index,
            )

        with self.mutex:
            frames = self.vr.get_batch_frames_by_index([index])

            if len(frames) != 1:
                raise RuntimeError(
                    f"Expected one frame, got {len(frames)}"
                )

            frame = np.from_dlpack(frames[0])

        self.count += 1
        self.last_index = index

        return VideoSupplier.convert(frame, force_type)

    def read_batch(self, indices, force_type=None):
        indices = np.asarray(indices, dtype=int)

        if np.any(indices < 0) or np.any(indices >= self.n_frames):
            raise IndexError("Frame index outside valid range")

        with self.mutex:
            frames = self.vr.get_batch_frames_by_index(
                indices.tolist()
            )

            result = np.stack(
                [np.from_dlpack(frame) for frame in frames],
                axis=0,
            )

        self.count += len(indices)

        if len(indices):
            self.last_index = int(indices[-1])

        return VideoSupplier.convert(result, force_type)

    def get_meta_data(self):
        return add_bbo_metadata({
            "key_indices": self.get_key_indices(),
            "fps": self.get_fps(),
        }, filename=self.filename)

    def close(self, recursive=False):
        if self.closed:
            return

        self.closed = True

        with self.mutex:
            self.vr = None

        super().close(recursive=recursive)
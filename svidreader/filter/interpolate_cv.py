import numpy as np
from svidreader.video_supplier import VideoSupplier


class InterpolateCV(VideoSupplier):
    def __init__(self, reader, multiplier=1):
        super().__init__(n_frames=reader.n_frames, inputs=(reader,))
        self.multiplier = multiplier
        self.cache = (None, None)

    def _flow(self, previous, current):
        import cv2 as cv

        flow = np.zeros(
            (*current.shape[:2], 2),
            dtype=np.float32
        )

        for i in range(current.shape[2]):
            flow += cv.calcOpticalFlowFarneback(
                previous[:, :, i],
                current[:, :, i],
                None,
                0.3,
                6,
                31,
                5,
                7,
                1.5,
                cv.OPTFLOW_FARNEBACK_GAUSSIAN
            )

        flow /= current.shape[2]
        return flow

    def _warp(self, image, flow):
        import cv2 as cv

        h, w = image.shape[:2]

        x, y = np.meshgrid(
            np.arange(w, dtype=np.float32),
            np.arange(h, dtype=np.float32)
        )

        map_x = x - flow[:, :, 0]
        map_y = y - flow[:, :, 1]

        return cv.remap(
            image,
            map_x,
            map_y,
            interpolation=cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT
        )

    def read(self, index, force_type=np):
        import numpy as np
        index = index / self.multiplier
        # Integer indices pass through directly.
        if float(index).is_integer():
            return self.inputs[0].read(
                int(index),
                force_type=force_type
            )

        i0 = int(np.floor(index))
        alpha = float(index - i0)

        cache = self.cache
        if cache[0] == i0:
            previous = cache[1]
        else:
            previous = self.inputs[0].read(
                index=i0,
                force_type=np
            )

        current = self.inputs[0].read(
            index=i0 + 1,
            force_type=np
        )

        self.cache = (i0 + 1, current)

        flow = self._flow(previous, current)

        prev_warped = self._warp(
            previous,
            alpha * flow
        )

        curr_warped = self._warp(
            current,
            -(1.0 - alpha) * flow
        )
        print(alpha)
        result = (
            (1.0 - alpha) * prev_warped.astype(np.float32)
            + alpha * curr_warped.astype(np.float32)
        )

        if np.issubdtype(previous.dtype, np.integer):
            result = np.clip(
                result,
                np.iinfo(previous.dtype).min,
                np.iinfo(previous.dtype).max
            ).astype(previous.dtype)

        return VideoSupplier.convert(result, force_type)
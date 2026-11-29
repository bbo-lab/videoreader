import numpy as np
from svidreader.video_supplier import VideoSupplier

import sys
sys.path.append("/home/paul/git/frame-interpolation")


class FILMInterpolation(VideoSupplier):
    def __init__(
        self,
        reader,
        model_path=None,
        align=64,
        multiplier=2,
        block_height=1,
        block_width=1
    ):
        super().__init__(n_frames=reader.n_frames, inputs=(reader,))
        self.interpolator = None
        self.block_height = block_height
        self.block_width = block_width
        self.align = align
        self.multiplier = multiplier
        if model_path is None:
            model_path = "/home/paul/Caesar/google_flow_net/film_net/L1/saved_model/"
        self.model_path = model_path
        self.cache = (None, None, None)

    def get_effect_name(self):
        return "interpolate"

    def _prep(self, img):
        """
        FILM expects uint8 RGB images.
        """
        #if img.dtype != np.uint8:
        #    img = np.clip(img, 0, 255).astype(np.uint8)
        img = img.astype(np.float32) / 255.0
        return img

    def _infer(self, img1, img2, t):
        """
        Core FILM call (matches eval.interpolator_test exactly)
        """
        import numpy as np

        img_batch_1 = np.expand_dims(img1, axis=0)
        img_batch_2 = np.expand_dims(img2, axis=0)
        dt_batch = np.array([t], dtype=np.float32)
        out = self.interpolator(img_batch_1, img_batch_2, dt_batch)

        return out[0]

    def read(self, index, force_type=np):
        index = index / self.multiplier
        if float(index).is_integer():
            print("fast return")
            return self.inputs[0].read(int(index), force_type=force_type)

        import numpy as np
        if self.interpolator is None:
            from eval import interpolator as interpolator_lib

            self.interpolator = interpolator_lib.Interpolator(
                model_path=self.model_path,
                align=self.align,
                block_shape=[self.block_height, self.block_width],
            )

        i0 = int(np.floor(index))
        alpha = float(index - i0)

        cache = self.cache
        if cache[0] == i0:
            img1, img2 = cache[1], cache[2]
        else:
            img1 = self.inputs[0].read(i0, force_type=np)
            img2 = self.inputs[0].read(i0 + 1, force_type=np)
            self.cache = (i0, img1, img2)

        img1 = self._prep(img1)
        img2 = self._prep(img2)

        out = self._infer(img1, img2, alpha)

        return np.clip(out * 255, 0, 255).astype(np.uint8)
"""Motion interpolation from an arbitrary motion vector field.

Takes two inputs: an image sequence and a motion vector sequence, and
produces a frame-rate-increased video running at `multiplier` times the
input frame rate: output frame `i` is taken at position
`i / multiplier` of the input timeline. With an integral multiplier the
original frames are kept, so the output contains every input frame.

The motion vectors are not computed here; any motion estimator can be
used (e.g. the GPU `vkflow` effect or the CPU `flow` effect). Frame `i`
of the motion input must describe the displacement from image `i` to
image `i+1`: a float array of shape (H, W, C) with C >= 2, whose first
two channels are (dx, dy) in pixels, i.e. content at position (y, x) of
image `i` appears at position (y + dy, x + dx) of image `i+1`. This
matches the forward flow of `vkflow`. The vector field must be at the
same spatial resolution as the images; upsampling or resizing is not
done here.

The effect runs on the array module (numpy or cupy) of the image input:
with cupy images the warp runs on the GPU and nothing is copied to the
host.
"""
from svidreader.video_supplier import VideoSupplier


def _warp(img, disp_x, disp_y, xp, map_coordinates):
    """Warp img (H, W, C) by a per-pixel displacement: out[y, x] = img at
    (y - disp_y, x - disp_x), bilinearly, mirroring about the edge for
    out-of-range coordinates (the ``"mirror"`` mode of
    ``map_coordinates``). The output dtype is the input's.
    """
    h, w = img.shape[:2]
    map_y = xp.arange(h, dtype=xp.float32)[:, None] - disp_y
    map_x = xp.arange(w, dtype=xp.float32)[None, :] - disp_x
    return xp.stack([map_coordinates(img[..., c], [map_y, map_x], order=1, mode="mirror")
                     for c in range(img.shape[2])], axis=-1)


class MotionInterpolation(VideoSupplier):
    """Interpolate frames between consecutive images using a motion vector field.

    Two inputs: the image sequence and the motion vectors. Frame `i` of the
    motion input is the displacement from image `i` to image `i+1` (see the
    module docstring for the exact convention; `vkflow` forward flow matches
    it). Output frame `i` is taken at position `p = i / multiplier` of the
    input timeline: where `p` is an integer the original image is passed
    through unchanged, otherwise the images at `floor(p)` and `floor(p) + 1`
    are warped towards each other by the motion vectors and blended at
    `t = p - floor(p)`. With an integral multiplier the output has
    `(n_images - 1) * multiplier + 1` frames and contains every original
    frame; with a non-integral multiplier the length is truncated to that
    formula and some original frames may not appear.

    Each output frame has the shape and dtype of the input images.
    """

    def __init__(self, reader, flow_reader, multiplier=2.0):
        multiplier = float(multiplier)
        if multiplier <= 0:
            raise ValueError("multiplier must be > 0")
        n_images = max(min(len(reader), len(flow_reader) + 1), 0)
        n_frames = 0 if n_images == 0 else int((n_images - 1) * multiplier) + 1
        super().__init__(n_frames=n_frames, inputs=(reader, flow_reader))
        self.multiplier = multiplier
        self._cache = (None,) * 7  # ((pair, force_type), a, b, flow, a_f32, b_f32, xp)

    def get_effect_name(self):
        return "motioninterp"

    def get_effect_options(self):
        # Only non-default options, in a form create_filtergraph_from_string parses back.
        if self.multiplier == 2.0:
            return {}
        return {"multiplier": self.multiplier}

    def _pair(self, pair, flow_reader, force_type):
        key = (pair, force_type)
        c = self._cache
        if c[0] == key:
            return c[1:]
        a = self.inputs[0].read(pair, force_type=force_type)
        b = self.inputs[0].read(pair + 1, force_type=force_type)
        flow = flow_reader.read(pair, force_type=force_type)
        xp = force_type if force_type is not None else VideoSupplier.get_array_module(a)
        # The warps work in float32; convert each image once per pair, not
        # once per interpolated frame.
        self._cache = (key, a, b, flow, a.astype(xp.float32), b.astype(xp.float32), xp)
        return self._cache[1:]

    def read(self, index, force_type=None):
        if not 0 <= index < self.n_frames:
            raise IndexError(f"index {index} out of range for {self.n_frames} frames")
        reader, flow_reader = self.inputs
        p = index / self.multiplier
        pair = int(p)
        t = p - pair
        if t == 0.0:
            # Original frame, passed through unchanged.
            return reader.read(pair, force_type=force_type)
        a, b, flow, a_f, b_f, xp = self._pair(pair, flow_reader, force_type)
        if a.shape != b.shape:
            raise ValueError(f"frame shapes differ: {a.shape} vs {b.shape}")
        if flow.ndim < 3 or flow.shape[2] < 2:
            raise ValueError(f"motion vector frame must have shape (H, W, C) with C >= 2, got {flow.shape}")
        f = flow[..., :2].astype(xp.float32, copy=False)
        if f.shape[:2] != a.shape[:2]:
            raise ValueError(
                f"motion vector field is at resolution {f.shape[:2]} but the image "
                f"is at {a.shape[:2]}; run the flow at image resolution or "
                f"insert a resizing effect in the filtergraph")
        match xp.__name__:
            case "numpy":
                from scipy.ndimage import map_coordinates as flowmap
            case "cupy":
                from cupyx.scipy.ndimage import map_coordinates as flowmap
            case _:
                raise ValueError(f"unrecognized array module {xp.__name__}")
        a_t = _warp(a_f, t * f[..., 0], t * f[..., 1], xp, flowmap)
        b_t = _warp(b_f, -(1.0 - t) * f[..., 0], -(1.0 - t) * f[..., 1], xp, flowmap)
        res = (1.0 - t) * a_t + t * b_t
        if a.dtype.kind in "iu":
            info = xp.iinfo(a.dtype)
            res = xp.clip(xp.rint(res), info.min, info.max)
        # Keep the stream's dtype consistent: pass-through originals are in the
        # input dtype, so interpolated frames must be as well.
        res = res.astype(a.dtype, copy=False)
        return VideoSupplier.convert(res, force_type)

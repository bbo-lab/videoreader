from svidreader.video_supplier import VideoSupplier
import numpy as np
import logging
import os
import threading
import urllib.request

logger = logging.getLogger(__name__)

_MP_BASE = "https://storage.googleapis.com/mediapipe-models"
#name -> (filename, url)
SEGMENTER_MODELS = {
    "multiclass": ("selfie_multiclass_256x256.tflite",
                   f"{_MP_BASE}/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"),
    "selfie": ("selfie_segmenter.tflite",
               f"{_MP_BASE}/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"),
}
DETECTOR_MODELS = {
    "lite0": ("efficientdet_lite0.tflite",
              f"{_MP_BASE}/object_detector/efficientdet_lite0/float32/latest/efficientdet_lite0.tflite"),
    "lite2": ("efficientdet_lite2.tflite",
              f"{_MP_BASE}/object_detector/efficientdet_lite2/float32/latest/efficientdet_lite2.tflite"),
}
#Kept for backwards compatibility
DEFAULT_MODEL_NAME, DEFAULT_MODEL_URL = SEGMENTER_MODELS["multiclass"]

#Class order of the selfie-multiclass model (embedded labels.txt)
CLASS_LABELS = ["background", "hair", "body-skin", "face-skin", "clothes", "others"]
#Short/legacy names mapped to the model classes
CLASS_ALIASES = {"skin": ["body-skin", "face-skin"], "accessories": ["others"]}


def _parse_bool(value, default):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in ("0", "false", "no", "off", "")


def _parse_float(value, default):
    return default if value is None else float(value)


class MediaPipeSegmentation(VideoSupplier):
    """
    Whole-person segmentation mask (uint8, 0..255) using MediaPipe.

    Pipeline:
      1. (optional) detect persons with an EfficientDet object detector,
      2. segment each person in an enlarged, square crop around its box, so that the
         256x256 segmentation model sees the person at high resolution,
      3. merge the per-person masks; fall back to full-frame segmentation if nobody is found,
      4. (optional) threshold and clean up the mask.

    Options (all optional, given as filter options):
      model       multiclass (default) | selfie | <path to .tflite>
      detector    lite2 (default) | lite0 | none | <path to .tflite>
      det_score   detection score threshold (default 0.3)
      margin      relative enlargement of each person box per side (default 0.2)
      fallback    full (default) | none : what to do if no person is detected
      labels      comma separated classes of the multiclass model to include
                  (default: everything except background)
      threshold   if set (e.g. 0.5), output a binary mask instead of the soft probability
      fill_holes  fill enclosed holes of the binary mask (default 1, needs threshold)
      min_area    remove binary blobs smaller than this many pixels (default 0)
      dilate      grow the binary mask by this many pixels (default 0)
    """

    def __init__(self, reader: VideoSupplier, options=None, labels=None):
        super().__init__(n_frames=reader.n_frames, inputs=(reader,))
        if options is None:
            options = {}
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self.mp = mp
        self.segmenter = None
        self.detector = None
        self.lock = threading.Lock()

        self.include = self._resolve_labels(labels, options)
        self.margin = _parse_float(options.get('margin'), 0.2)
        self.fallback = str(options.get('fallback', 'full')).lower()
        self.threshold = options.get('threshold')
        self.threshold = None if self.threshold is None else float(self.threshold)
        self.fill_holes = _parse_bool(options.get('fill_holes'), True)
        self.min_area = int(_parse_float(options.get('min_area'), 0))
        self.dilate = int(_parse_float(options.get('dilate'), 0))

        seg_path = self._resolve_model(options.get('model', None), SEGMENTER_MODELS, "multiclass")
        self.segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=seg_path),
            running_mode=vision.RunningMode.IMAGE,
            output_confidence_masks=True,
            output_category_mask=False))

        detector = options.get('detector', 'lite2')
        if detector is not None and str(detector).lower() not in ("none", "0", "false", "off"):
            det_path = self._resolve_model(detector, DETECTOR_MODELS, "lite2")
            self.detector = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
                base_options=mp_python.BaseOptions(model_asset_path=det_path),
                running_mode=vision.RunningMode.IMAGE,
                score_threshold=_parse_float(options.get('det_score'), 0.3),
                category_allowlist=["person"],
                max_results=-1))

    @staticmethod
    def _resolve_labels(labels, options):
        if labels is None:
            labels = options.get('labels', None)
        if labels is None:
            #None means: everything that is not background, i.e. 1 - P(background)
            return None
        if isinstance(labels, str):
            idx = []
            for name in labels.split(','):
                name = name.strip().lower()
                if name.isdigit():
                    idx.append(int(name))
                    continue
                names = CLASS_ALIASES.get(name, [name])
                idx.extend(CLASS_LABELS.index(n) for n in names)
            return idx
        return list(labels)

    @staticmethod
    def _resolve_model(model, registry, default):
        if model is None:
            model = default
        if model not in registry:
            return model  #explicit path
        filename, url = registry[model]
        local = os.path.join(os.path.expanduser("~"), "Downloads", filename)
        if os.path.exists(local):
            return local
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "videoreader")
        os.makedirs(cache_dir, exist_ok=True)
        target = os.path.join(cache_dir, filename)
        if not os.path.exists(target):
            logger.log(logging.INFO, f"Downloading mediapipe model to {target}")
            urllib.request.urlretrieve(url, target + ".part")
            os.replace(target + ".part", target)
        return target

    def close(self, recursive=False):
        if self.segmenter is not None:
            self.segmenter.close()
            self.segmenter = None
        if self.detector is not None:
            self.detector.close()
            self.detector = None
        super().close(recursive=recursive)

    @staticmethod
    def _to_rgb_uint8(img):
        if img.dtype.kind == 'f':
            img = np.clip(img * (255.0 / max(float(img.max()), 1e-12)), 0, 255).astype(np.uint8)
        elif img.dtype == np.uint8:
            pass
        elif img.dtype == np.bool_:
            img = img.astype(np.uint8) * 255
        else:
            #Scale by bit depth instead of wrapping around
            shift = img.dtype.itemsize * 8 - 8
            img = (np.clip(img, 0, None) >> shift).astype(np.uint8)
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        elif img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)
        elif img.shape[2] > 3:
            img = img[..., :3]
        return np.ascontiguousarray(img)

    def _mp_image(self, img):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(img))

    @staticmethod
    def _pad_square(img):
        """Zero-pad bottom/right to a square so the models do not distort the aspect ratio."""
        h, w = img.shape[:2]
        s = max(h, w)
        if h == w:
            return img
        padded = np.zeros((s, s, img.shape[2]), dtype=img.dtype)
        padded[:h, :w] = img
        return padded

    def _foreground(self, result, shape):
        masks = [np.asarray(m.numpy_view(), dtype=np.float32) for m in result.confidence_masks]
        if len(masks) == 1 and masks[0].ndim == 3 and masks[0].shape[-1] != 1:
            multi = masks[0]  #old API: single (H, W, C) mask
        else:
            #new API: one (H, W[, 1]) mask per class
            multi = np.stack([m[..., 0] if m.ndim == 3 else m for m in masks], axis=-1)
        if multi.shape[-1] == 1:
            prob = multi[..., 0]  #single-class model: foreground probability
        elif self.include is None:
            #Union of all person classes. Classes are softmax-exclusive, so this is
            #1 - P(background); taking the max of the classes would leave holes at
            #boundaries between e.g. hair and face where both are ~0.5.
            prob = 1.0 - multi[..., 0]
        else:
            prob = np.sum(multi[..., self.include], axis=-1)
        if prob.shape != tuple(shape):
            from scipy.ndimage import zoom
            prob = zoom(prob, (shape[0] / prob.shape[0], shape[1] / prob.shape[1]), order=1)
        return np.clip(prob, 0, 1)

    def _segment(self, img):
        h, w = img.shape[:2]
        padded = self._pad_square(img)
        result = self.segmenter.segment(self._mp_image(padded))
        return self._foreground(result, padded.shape[:2])[:h, :w]

    def _detect(self, img):
        h, w = img.shape[:2]
        result = self.detector.detect(self._mp_image(self._pad_square(img)))
        boxes = []
        for det in result.detections:
            b = det.bounding_box
            x0, y0 = max(b.origin_x, 0), max(b.origin_y, 0)
            x1, y1 = min(b.origin_x + b.width, w), min(b.origin_y + b.height, h)
            if x1 > x0 and y1 > y0:
                boxes.append((x0, y0, x1, y1))
        return boxes

    def _crop_region(self, box, h, w):
        """Enlarge box by margin and make it square (as far as the image allows)."""
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        side = max(bw, bh) * (1 + 2 * self.margin)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side = min(side, max(h, w))
        nx0 = int(round(cx - side / 2))
        ny0 = int(round(cy - side / 2))
        nx1, ny1 = nx0 + int(round(side)), ny0 + int(round(side))
        #shift into the image before clipping, to keep as much context as possible
        if nx0 < 0: nx1, nx0 = nx1 - nx0, 0
        if ny0 < 0: ny1, ny0 = ny1 - ny0, 0
        if nx1 > w: nx0, nx1 = max(nx0 - (nx1 - w), 0), w
        if ny1 > h: ny0, ny1 = max(ny0 - (ny1 - h), 0), h
        return nx0, ny0, nx1, ny1

    def _postprocess(self, prob):
        if self.threshold is None:
            return prob
        from scipy import ndimage
        binary = prob >= self.threshold
        if self.fill_holes:
            binary = ndimage.binary_fill_holes(binary)
        if self.min_area > 0:
            labeled, n = ndimage.label(binary)
            if n > 0:
                sizes = np.bincount(labeled.ravel())
                keep = sizes >= self.min_area
                keep[0] = False
                binary = keep[labeled]
        if self.dilate > 0:
            binary = ndimage.binary_dilation(binary, iterations=self.dilate)
        return binary.astype(np.float32)

    def compute_mask(self, img):
        """Returns float32 person probability (or binary mask if threshold is set) in [0, 1]."""
        img = self._to_rgb_uint8(img)
        h, w = img.shape[:2]
        boxes = self._detect(img) if self.detector is not None else None
        if boxes:
            prob = np.zeros((h, w), dtype=np.float32)
            for box in boxes:
                x0, y0, x1, y1 = self._crop_region(box, h, w)
                crop_prob = self._segment(img[y0:y1, x0:x1])
                np.maximum(prob[y0:y1, x0:x1], crop_prob, out=prob[y0:y1, x0:x1])
        elif boxes is None or self.fallback == 'full':
            prob = self._segment(img)
        else:
            prob = np.zeros((h, w), dtype=np.float32)
        return self._postprocess(prob)

    def read(self, index, force_type=None):
        img = self.inputs[0].read(index=index, force_type=np)
        #MediaPipe task objects are not thread safe
        with self.lock:
            mask = self.compute_mask(img)
        mask = np.round(mask * 255).astype(np.uint8)
        return VideoSupplier.convert(mask, force_type)

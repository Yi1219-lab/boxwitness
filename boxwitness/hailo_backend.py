"""ASUS UGen300 (Hailo-10H) inference backend.

Pipeline per frame
------------------
1. Letterbox the BGR camera frame to the model's 640x640 RGB input
   (keep aspect ratio, pad with grey 114, the same as YOLOv8 training).
2. Run the compiled YOLOv8n HEF on the Hailo-10H through HailoRT.
   The HEF from the Hailo Model Zoo already contains the YOLOv8 NMS
   post-process, so the device returns final boxes, not raw feature maps.
3. Map the normalised boxes back to camera pixels and filter them.
4. Track on the host CPU with Ultralytics' ByteTrack (cheap: a few dozen
   boxes per frame), so the counting logic stays exactly the same as Stage I.
   If PyTorch cannot be loaded, a built-in two-stage IoU tracker is used.

Output format ("HAILO NMS BY CLASS", FLOAT32)
---------------------------------------------
For each of the 80 COCO classes: a box count, then that many boxes of
[y_min, x_min, y_max, x_max, score], coordinates normalised to 0..1 of the
640x640 model input. pyHailoRT may hand this back either already split per
class (a list of 80 arrays) or as one flat float buffer; both are handled.
"""

import time

import cv2
import numpy as np

from .counter import Detection

# COCO class names in the order used by YOLOv8 / the Hailo Model Zoo.
COCO80 = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
)


# ---------------------------------------------------------------------------
# Pure helpers (no Hailo dependency, unit-tested)
# ---------------------------------------------------------------------------

def letterbox(frame_bgr, size=(640, 640), pad_value=114):
    """Resize keeping aspect ratio and pad. Returns (rgb_image, scale, pad_x, pad_y)."""
    in_h, in_w = size
    h, w = frame_bgr.shape[:2]
    scale = min(in_w / w, in_h / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((in_h, in_w, 3), pad_value, dtype=np.uint8)
    pad_x, pad_y = (in_w - new_w) // 2, (in_h - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb), scale, pad_x, pad_y


def parse_nms_by_class(raw, num_classes=80, max_boxes=100):
    """Return a list of (class_id, score, y_min, x_min, y_max, x_max), normalised coords."""
    out = []
    # Case 1: already split per class (list/tuple/object array of per-class arrays).
    if isinstance(raw, (list, tuple)) or (isinstance(raw, np.ndarray) and raw.dtype == object):
        per_class = list(raw)
        if len(per_class) == 1 and len(per_class[0]) == num_classes:   # batch dimension of 1
            per_class = list(per_class[0])
        for cls_id, boxes in enumerate(per_class[:num_classes]):
            arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 5)
            for y0, x0, y1, x1, s in arr:
                out.append((cls_id, float(s), float(y0), float(x0), float(y1), float(x1)))
        return out

    # Case 2: one flat FLOAT32 buffer: [count, count x 5 floats] per class.
    flat = np.asarray(raw, dtype=np.float32).ravel()
    idx = 0
    for cls_id in range(num_classes):
        if idx >= flat.size:
            break
        count = flat[idx]
        if count < 0 or count > max_boxes or count != int(count):
            raise ValueError(
                f"Unexpected NMS buffer layout (class {cls_id}, count={count}). "
                f"type={type(raw)}, shape={getattr(raw, 'shape', None)}; run tools/hailo_probe.py")
        count = int(count)
        idx += 1
        arr = flat[idx:idx + 5 * count].reshape(count, 5)
        idx += 5 * count
        for y0, x0, y1, x1, s in arr:
            out.append((cls_id, float(s), float(y0), float(x0), float(y1), float(x1)))
    return out


def agnostic_nms(rows, iou_thr=0.7):
    """Drop boxes that overlap a higher-scoring box of ANY class.

    The on-chip NMS works per class, so one mug can come back as both
    'cup' and 'vase'. Keeping only the best label per object prevents one
    physical item from being counted twice. rows: (N, 6) [x1,y1,x2,y2,conf,cls].
    """
    rows = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
    if len(rows) < 2:
        return rows
    order = np.argsort(-rows[:, 4])
    keep = []
    for i in order:
        a = rows[i]
        ok = True
        for j in keep:
            b = rows[j]
            x1, y1 = max(a[0], b[0]), max(a[1], b[1])
            x2, y2 = min(a[2], b[2]), min(a[3], b[3])
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            if union > 0 and inter / union > iou_thr:
                ok = False
                break
        if ok:
            keep.append(i)
    return rows[sorted(keep)]


def to_frame_xyxy(y0, x0, y1, x1, in_size, scale, pad_x, pad_y, frame_shape):
    """Normalised model-input box -> pixel box in the original camera frame."""
    in_h, in_w = in_size
    fh, fw = frame_shape[:2]
    ax0 = (x0 * in_w - pad_x) / scale
    ay0 = (y0 * in_h - pad_y) / scale
    ax1 = (x1 * in_w - pad_x) / scale
    ay1 = (y1 * in_h - pad_y) / scale
    return (float(np.clip(ax0, 0, fw)), float(np.clip(ay0, 0, fh)),
            float(np.clip(ax1, 0, fw)), float(np.clip(ay1, 0, fh)))


# ---------------------------------------------------------------------------
# Host-side tracker (Ultralytics ByteTrack, version-tolerant wrapper)
# ---------------------------------------------------------------------------

class ByteTrackWrapper:
    def __init__(self, frame_rate=30):
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml
        try:
            from ultralytics.utils import YAML
            cfg_dict = YAML.load(check_yaml("bytetrack.yaml"))
        except ImportError:  # older Ultralytics
            from ultralytics.utils import yaml_load
            cfg_dict = yaml_load(check_yaml("bytetrack.yaml"))
        cfg = IterableSimpleNamespace(**cfg_dict)
        try:
            self.tracker = BYTETracker(cfg, frame_rate=frame_rate)
        except TypeError:
            self.tracker = BYTETracker(cfg)
        self._Boxes = Boxes

    def update(self, dets_xyxy_conf_cls, frame_shape):
        """dets: (N, 6) array [x1, y1, x2, y2, conf, cls]. Returns (M, >=7) [x1,y1,x2,y2,id,score,cls,...]."""
        data = np.asarray(dets_xyxy_conf_cls, dtype=np.float32).reshape(-1, 6)
        boxes = self._Boxes(data, frame_shape[:2])
        tracks = self.tracker.update(boxes)
        return np.asarray(tracks).reshape(-1, tracks.shape[1] if len(tracks) else 8)


class SimpleTracker:
    """Fallback when PyTorch/Ultralytics cannot load: ByteTrack's two-stage idea
    without the Kalman filter. Detections are matched to existing tracks of the
    same class by IoU, confident detections first, weak ones second; only
    confident unmatched detections start new tracks."""

    def __init__(self, high=0.5, iou_thr=0.3, max_misses=30):
        self.high, self.iou_thr, self.max_misses = high, iou_thr, max_misses
        self.tracks = {}            # id -> [xyxy(np.array), cls, misses]
        self.next_id = 1

    @staticmethod
    def _iou(a, b):
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    def update(self, dets, frame_shape=None):
        dets = np.asarray(dets, dtype=np.float32).reshape(-1, 6)
        unmatched_tracks = set(self.tracks)
        out = []
        order = np.argsort(-dets[:, 4]) if len(dets) else []
        stages = ([i for i in order if dets[i, 4] >= self.high],
                  [i for i in order if dets[i, 4] < self.high])
        for stage, idxs in enumerate(stages):
            for i in idxs:
                box, score, cls = dets[i, :4], float(dets[i, 4]), int(dets[i, 5])
                best, best_iou = None, self.iou_thr
                for tid in unmatched_tracks:
                    tbox, tcls, _ = self.tracks[tid]
                    if tcls == cls:
                        v = self._iou(box, tbox)
                        if v > best_iou:
                            best, best_iou = tid, v
                if best is None:
                    if stage == 1:
                        continue                  # weak detections never start tracks
                    best = self.next_id
                    self.next_id += 1
                else:
                    unmatched_tracks.discard(best)
                self.tracks[best] = [box, cls, 0]
                out.append([*box, best, score, cls])
        for tid in unmatched_tracks:
            self.tracks[tid][2] += 1
            if self.tracks[tid][2] > self.max_misses:
                del self.tracks[tid]
        return np.asarray(out, dtype=np.float32).reshape(-1, 7)


def make_tracker():
    try:
        return ByteTrackWrapper()
    except Exception as exc:  # e.g. PyTorch DLL failure on Windows
        print(f"[TRACKER] Ultralytics ByteTrack unavailable ({type(exc).__name__}: {exc}); "
              "using the built-in IoU tracker")
        return SimpleTracker()


# ---------------------------------------------------------------------------
# The backend
# ---------------------------------------------------------------------------

class HailoDetector:
    """Same interface as UltralyticsDetector: track(frame) -> (list[Detection], infer_ms)."""

    name = "UGen300 (Hailo-10H)"

    def __init__(self, hef_path, conf=0.35, ignore_classes=(), class_names=COCO80,
                 timeout_ms=1000, allowed_classes=None, agnostic_iou=0.7):
        # Build the tracker BEFORE touching HailoRT. On Windows, loading PyTorch
        # (pulled in by Ultralytics' ByteTrack) after HailoRT's DLLs can fail
        # with WinError 1114, so PyTorch must be loaded first, or not at all.
        self.tracker = make_tracker()

        from hailo_platform import FormatType, VDevice

        self.conf = conf
        self.names = class_names
        self.ignore = set(ignore_classes)
        self.allowed = set(allowed_classes) if allowed_classes else None
        self.agnostic_iou = agnostic_iou
        self.timeout_ms = timeout_ms

        self.vdevice = VDevice()
        self.model = self.vdevice.create_infer_model(hef_path)
        self.model.set_batch_size(1)
        self.model.output().set_format_type(FormatType.FLOAT32)
        shape = tuple(self.model.input().shape)          # (640, 640, 3)
        self.in_size = (shape[0], shape[1])

        self._cm = self.model.configure()
        self.configured = self._cm.__enter__()
        self.bindings = self.configured.create_bindings()
        self.out_buf = np.empty(self.model.output().shape, dtype=np.float32)
        self.bindings.output().set_buffer(self.out_buf)

    def infer_raw(self, frame_bgr):
        """Run one frame on the device. Returns (raw_output, letterbox_params, device_ms)."""
        img, scale, pad_x, pad_y = letterbox(frame_bgr, self.in_size)
        self.bindings.input().set_buffer(img)
        t0 = time.perf_counter()
        self.configured.run([self.bindings], self.timeout_ms)
        ms = (time.perf_counter() - t0) * 1000.0
        return self.bindings.output().get_buffer(), (scale, pad_x, pad_y), ms

    def detect(self, frame_bgr):
        """Returns (N, 6) array [x1, y1, x2, y2, conf, cls] in frame pixels, and device ms."""
        raw, (scale, pad_x, pad_y), ms = self.infer_raw(frame_bgr)
        rows = []
        for cls_id, score, y0, x0, y1, x1 in parse_nms_by_class(raw, len(self.names)):
            name = self.names[cls_id]
            if score < self.conf or name in self.ignore:
                continue
            if self.allowed is not None and name not in self.allowed:
                continue
            bx = to_frame_xyxy(y0, x0, y1, x1, self.in_size, scale, pad_x, pad_y, frame_bgr.shape)
            rows.append((*bx, score, cls_id))
        rows = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
        if self.agnostic_iou:
            rows = agnostic_nms(rows, self.agnostic_iou)
        return rows, ms

    def track(self, frame_bgr):
        dets, ms = self.detect(frame_bgr)
        tracks = self.tracker.update(dets, frame_bgr.shape)
        out = []
        for row in tracks:
            x1, y1, x2, y2, tid, score, cls_id = row[:7]
            out.append(Detection(int(tid), self.names[int(cls_id)], float(score),
                                 (float(x1), float(y1), float(x2), float(y2))))
        return out, ms

    def close(self):
        try:
            self._cm.__exit__(None, None, None)
        finally:
            self.vdevice.release()

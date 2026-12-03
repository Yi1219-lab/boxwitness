"""Inference backends.

Stage I runs YOLOv8n + ByteTrack on the laptop CPU via Ultralytics.
Stage II runs the same YOLOv8n on the ASUS UGen300 (Hailo-10H) via HailoRT. The `Detector` interface is deliberately small so that the
Stage II backend for the ASUS UGen300 (Hailo-10H) can be dropped in without
touching the application logic.
"""

import time

from .counter import Detection


class Detector:
    def track(self, frame):
        """Return (list[Detection], inference_ms)."""
        raise NotImplementedError


class UltralyticsDetector(Detector):
    name = "CPU (Ultralytics)"

    def __init__(self, model_path, imgsz=640, conf=0.35, tracker="bytetrack.yaml",
                 ignore_classes=(), allowed_classes=None):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.names = self.model.names
        self.imgsz, self.conf, self.tracker = imgsz, conf, tracker
        allowed = set(allowed_classes) if allowed_classes else None
        self.keep = [i for i, n in self.names.items()
                     if n not in set(ignore_classes) and (allowed is None or n in allowed)]

    def track(self, frame):
        t0 = time.perf_counter()
        res = self.model.track(frame, persist=True, tracker=self.tracker,
                               imgsz=self.imgsz, conf=self.conf,
                               classes=self.keep, agnostic_nms=True, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000.0
        dets = []
        boxes = res.boxes
        if boxes is not None and boxes.id is not None:
            for xyxy, cls, conf, tid in zip(boxes.xyxy.tolist(), boxes.cls.tolist(),
                                            boxes.conf.tolist(), boxes.id.tolist()):
                dets.append(Detection(int(tid), self.names[int(cls)], float(conf), tuple(xyxy)))
        return dets, ms


def HailoDetector(*args, **kwargs):
    """Stage II backend for the ASUS UGen300 (Hailo-10H). See hailo_backend.py.

    Imported lazily so the CPU backend keeps working on machines without HailoRT.
    """
    from .hailo_backend import HailoDetector as _HailoDetector
    return _HailoDetector(*args, **kwargs)

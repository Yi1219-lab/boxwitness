"""One-shot check of the UGen300 backend on a real camera frame or image.

    python tools/hailo_probe.py                 # grab one frame from webcam 0
    python tools/hailo_probe.py --image a.jpg   # or use an image file

Prints what HailoRT returns, the parsed detections, the device time, and
writes probe.jpg with the boxes drawn, so you can check boxes line up.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from boxwitness.hailo_backend import COCO80, HailoDetector, parse_nms_by_class  # noqa: E402


def grab_webcam(index=0):
    for api in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, api)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        frame = None
        for _ in range(15):                      # let auto-exposure settle
            ok, f = cap.read()
            if ok:
                frame = f
        cap.release()
        if frame is not None:
            return frame
    raise SystemExit("Could not read a frame from the webcam.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hef", default="models/yolov8s.hef")
    ap.add_argument("--image")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--orders", default="orders.json",
                    help="restrict labels to items in this file, as app.py does; '' for all 80")
    args = ap.parse_args()

    frame = cv2.imread(args.image) if args.image else grab_webcam()
    if frame is None:
        raise SystemExit(f"Could not read {args.image}")

    allowed = None
    if args.orders and os.path.exists(args.orders):
        with open(args.orders, encoding="utf-8") as f:
            allowed = sorted({i for items in json.load(f).values() for i in items})
        print(f"Recognising only: {', '.join(allowed)}")
    det = HailoDetector(args.hef, conf=args.conf, allowed_classes=allowed)
    print(f"Model input size: {det.in_size}, output buffer shape: {det.out_buf.shape}")

    raw, _, ms = det.infer_raw(frame)
    print(f"Raw output type: {type(raw).__name__}", end="")
    if isinstance(raw, np.ndarray):
        print(f", dtype={raw.dtype}, shape={raw.shape}")
    else:
        print(f", len={len(raw)}, first item type={type(raw[0]).__name__}")
    print(f"Device inference time: {ms:.2f} ms")

    parsed = parse_nms_by_class(raw)
    print(f"All boxes the model returned (score >= 0.2, before any filtering): {len(parsed)}")
    for cls_id, score, *_ in sorted(parsed, key=lambda r: -r[1]):
        print(f"  {COCO80[cls_id]:14s} {score:.2f}")

    dets, _ = det.detect(frame)
    print(f"Boxes above conf {args.conf}:")
    for x1, y1, x2, y2, s, c in dets:
        print(f"  {COCO80[int(c)]:12s} {s:.2f}  ({x1:.0f}, {y1:.0f}) - ({x2:.0f}, {y2:.0f})")
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 170, 255), 2)
        cv2.putText(frame, f"{COCO80[int(c)]} {s:.2f}", (int(x1), max(18, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 170, 255), 2)

    times = []
    for _ in range(50):
        times.append(det.infer_raw(frame)[2])
    print(f"Device time over 50 runs: median {np.median(times):.2f} ms, "
          f"p95 {np.percentile(times, 95):.2f} ms (~{1000 / np.median(times):.0f} FPS sequential)")

    cv2.imwrite("probe.jpg", frame)
    print("Wrote probe.jpg")
    det.close()


if __name__ == "__main__":
    main()

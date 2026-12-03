# BoxWitness

**Edge-AI packing verification that turns every shipment into searchable evidence.**

ASUS UGen AI League 2026 · Battlefield Lightning (ASUS UGen300 / Hailo-10H) · Workplace AI

Author: Heng-Yi Li (李衡毅), NTU CSIE

---

## The problem

Online sellers lose money on "item missing" disputes. Many already film their packing desk, but that footage is not linked to orders, nobody checks the items before the box is sealed, and finding the right 40 seconds in a day of video takes far too long.

## What BoxWitness does

1. **Scan**: the packer shows the order's QR code. A clip starts recording, including 2 s of pre-roll.
2. **Count**: a YOLOv8s detector (on the ASUS UGen300) plus ByteTrack counts each item as it moves into the box region.
3. **Verify**: counted items are compared with the order. `PASS`, `MISSING`, `EXTRA` or `MISMATCH` is shown on screen.
4. **Index**: one clip per order, with the verdict burned into the video, stored in SQLite and searchable by order ID.

## Architecture

```
USB webcam
   │
   ├─► [CPU] QR order scan (OpenCV) ─► state machine (IDLE / PACKING)
   │
   ├─► [CPU] letterbox 640x640 ─► [NPU] YOLOv8s on ASUS UGen300, every frame (18.9 ms)
   │        └─► [CPU] ByteTrack + box-ROI counter ─► order verifier
   │
   └─► [CPU] ring-buffer recorder ─► per-order clip ─► SQLite evidence index

--backend hailo : detector runs on the ASUS UGen300 (Hailo-10H) via HailoRT 5.5.0
--backend cpu   : same detector on the host CPU via Ultralytics (baseline for comparison)
```

**Cascade design.** The detector is small and runs every frame. Heavier work (the planned SKU-embedding model) will run only when an event happens, such as an item entering the box. This keeps the always-on cost low enough for a 2.5 W USB accelerator.

### Counting rule (`boxwitness/counter.py`)

A detector sees the same object in many frames, so we count **tracks**, not detections. A track is counted once, when:

1. it has been seen **outside** the box at least once, and
2. its centre then stays **inside** the box for `min_inside_frames` consecutive frames (default 4).

Rule 1 prevents double counting when the tracker loses an item already in the box and gives it a new ID. Rule 2 ignores items that are only swept across the box edge.

### Verification (`boxwitness/orders.py`)

Orders and counts are multisets: `missing = expected - counted`, `extra = counted - expected`.

## Project layout

```
app.py                 main loop (camera → detect/track → count → verify → record)
search.py              find a clip by order ID
orders.json            demo orders (COCO class names)
boxwitness/config.py    all tunable parameters
boxwitness/counter.py   tracking-based counting
boxwitness/orders.py    order loading, state machine, verification
boxwitness/recorder.py  pre-roll ring buffer, clip writer, SQLite index
boxwitness/detector.py  backend selection (CPU / UGen300)
boxwitness/hailo_backend.py  UGen300 backend: letterbox, HailoRT inference, NMS parsing, ByteTrack
boxwitness/ui.py        overlay drawn on screen and burned into clips
tools/make_qr.py       generate a QR image per order
tools/hailo_probe.py   one-frame check of the UGen300 backend (writes probe.jpg)
tests/test_logic.py    unit tests for counting, verification and state machine
tests/test_hailo_backend.py  unit tests for letterbox, box mapping, NMS parsing, tracking
```

## Quick start (Windows, Python 3.10–3.12)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python tools/make_qr.py          # writes qr/ORD-1001.png ...
python app.py                    # CPU backend, webcam 0; first run downloads yolov8s.pt
```

macOS / Linux: use `source .venv/bin/activate` instead.

**Using it**

- Open `qr/ORD-1001.png` on your phone and hold it up to the camera: the order starts.
- Move each item from the left side of the frame into the green **BOX** region on the right and hold it there for half a second.
- Show the same QR again to finish. The verdict appears at the bottom of the window.
- Keys: `n` start the next order without a QR, `f` finish the current order, `q` quit.

```powershell
python search.py ORD-1001          # list clips for that order
python search.py ORD-1001 --play   # open the newest clip
python search.py --all
```

Other sources: `python app.py --source 1` (second camera) or `python app.py --source demo.mp4`.

**Detector classes.** The detector is COCO-pretrained, so demo orders use COCO classes that are easy to find at home: `bottle`, `cup`, `cell phone`, `scissors`, `book`, `remote`. Edit `orders.json` to match what you have.

## Running on the ASUS UGen300 (Hailo-10H)

1. Install **HailoRT 5.5.0 for Windows** from the Hailo Developer Zone (free registration).
   In the installer, enable **Python Package (pyHailoRT)**; it is off by default. Reboot.
2. If `hailortcli scan` reports incompatible firmware, update it:
   `hailo_usb_loader fw-update` (run PowerShell as administrator).
3. Install pyHailoRT into the virtual environment:

```powershell
pip install (Get-ChildItem "C:\Program Files\HailoRT\python\*cp312*win_amd64.whl").FullName
```

4. Download the pre-compiled YOLOv8s for Hailo-10H (Hailo Model Zoo v5.5.0, must match HailoRT 5.5.0). `yolov8n.hef` from the same folder also works with `--hef`:

```powershell
mkdir models
Invoke-WebRequest -Uri "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.5.0/hailo10h/yolov8s.hef" -OutFile "models\yolov8s.hef"
```

5. Check one frame, then run the app on the accelerator:

```powershell
python tools/hailo_probe.py
python app.py --backend hailo          # uses models/yolov8s.hef
python app.py --backend cpu            # same app on the CPU, for comparison
```

The overlay shows `AI: UGen300 (Hailo-10H)` and `metrics.csv` records the backend used.

## Performance (measured)

Same Windows laptop (Intel 12th-gen CPU, USB 3.1 Type-C port), same app, same YOLOv8s model at 640 × 640, switching only `--backend`. Figures are from `metrics.csv`, one recorded order session per backend.

| YOLOv8s, 640 × 640 | UGen300 (`--backend hailo`) | Laptop CPU (`--backend cpu`) | Speed-up |
|---|---|---|---|
| Inference, median (p50) | **18.9 ms** | 69.6 ms | 3.7× |
| Inference, p95 | **19.7 ms** | 82.7 ms | 4.2× |
| Whole loop per frame (mean) | **41.1 ms** | 100.2 ms | 2.4× |
| End-to-end frame rate | **24.3 FPS** | 10.0 FPS | 2.4× |
| Order verdict | PASS | PASS | |

- **Design target is 15 FPS per station.** Only the UGen300 path meets it.
- **Tail latency.** On the NPU, p95 is 0.8 ms above the median; on the CPU it is 13 ms above. Steadier frame timing makes the N-frame counting rule more reliable.
- **Where the rest of the loop goes.** With the NPU, inference is 19 of the 41 ms per frame. The remainder is camera capture (the webcam delivers at most 30 FPS), QR decoding, drawing and video writing on the host. The NPU is no longer the bottleneck.
- A second CPU session (the MISSING scenario) gave 69.6 ms p50 and 10.8 FPS, consistent with the first.

**Throughput vs latency.** `hailortcli run2` reports **159 FPS** for YOLOv8n on our UGen300 over USB. That is pipelined throughput, with many frames in flight. The app sends one frame at a time and waits for the result, so per-frame latency is what limits it: about 15.5 ms for YOLOv8n and 18.9 ms for YOLOv8s. For comparison, the Hailo Model Zoo lists 375 FPS for YOLOv8n on Hailo-10H over PCIe.

**Not measured yet.** Item-count accuracy on a labelled test set, alert latency, and power at the wall. The 2.5 W figure is the ASUS specification.

## Model information

| | |
|---|---|
| Detector | YOLOv8s, COCO-pretrained (80 classes) |
| UGen300 model file | `yolov8s.hef`, pre-compiled for Hailo-10H by the Hailo Model Zoo v5.5.0 (quantized) |
| Runtime | HailoRT 5.5.0 for Windows, firmware 5.5.0, pyHailoRT `InferModel` API, batch 1 |
| Input | 640 × 640 × 3 RGB, letterboxed (padding value 114) |
| Output | `HAILO NMS BY CLASS`, FLOAT32: per class up to 100 boxes of `[ymin, xmin, ymax, xmax, score]`, normalised |
| Host post-processing | confidence ≥ 0.25 → keep only catalogue classes → class-agnostic NMS (IoU 0.7) → ByteTrack |
| CPU baseline | Same YOLOv8s weights (`yolov8s.pt`) in Ultralytics / PyTorch, FP32 |

**Why YOLOv8s, not YOLOv8n.** With YOLOv8n, a bottle held in the hand was often detected as a "cell phone". YOLOv8s fixed most of these errors and costs only about 3 ms more per frame on the NPU. On the CPU the same switch would have pushed the frame rate further below target.

**Why catalogue restriction and class-agnostic NMS.** One cup was sometimes detected as both "cup" and "vase" at the same time and counted twice. Suppressing overlapping boxes across classes, and only accepting classes that appear in `orders.json`, removed the duplicates.

## Tests

```powershell
pip install pytest
python -m pytest -q tests
```

15 unit tests: counting rule, verification, state machine, letterbox and box mapping, NMS output parsing, and tracking. On exit, `app.py` writes `metrics.csv` with mean, p50 and p95 inference time, loop time, FPS and the backend used.

## Status

| Part | Status |
|---|---|
| Full loop: QR → count → verify → clip → search | Done |
| Detector on the UGen300 (`--backend hailo`) | Done, measured above |
| Side-by-side CPU baseline (`--backend cpu`) | Done |
| SKU-level matching (few-shot embeddings on the NPU) | Not built yet |
| Field test at a real packing desk; accuracy and power | Not done yet |

## Related products

Packing-video evidence is an existing product category:

- **Recording-only apps** (for example Shopify apps that save one packing video per order) link video to orders but do not check what went into the box.
- **Enterprise pack-station systems** (for example Rabot's packing video verification) integrate with a warehouse management system and advertise vision AI that flags items that do not match the order.

BoxWitness aims at the gap between them: item verification for small sellers who have no WMS, running on a single low-power USB accelerator plugged into an existing laptop, with all footage kept on-site.

## Known limitations

- The COCO detector recognises generic categories ("bottle"), not specific products. Few-shot SKU matching is planned but not built.
- Hands and box flaps can hide items. Camera placement and the N-frame rule reduce this.
- A hand-held item can still be misclassified; placing items with a short pause outside the box first helps the tracker.
- Performance figures come from one session per backend on one laptop, not a long benchmark.

## License

MIT

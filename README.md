# ppe-video-analytics

Real-time RTSP/CCTV safety-critical video analytics and PPE compliance pipeline built with PyTorch, Ultralytics YOLO (v8/v11), RT-DETR, OpenCV, ByteTrack, ONNX Runtime / TensorRT, and FastAPI.

## Architecture

```
RTSP / CCTV Stream
        |
        v
+-----------------------+     latest-frame slot (drops stale buffered frames,
|   RTSPFrameGrabber    |     exponential-backoff reconnect, stream health)
+-----------------------+
        |
        v
+-----------------------+     Ultralytics YOLOv8/YOLO11, RT-DETR, TensorRT (.engine),
|    Detector Backend   |     or ONNX Runtime (.onnx, CPU/CUDA, FP16, letterbox + NMS)
+-----------------------+
        |
        v
+-----------------------+     ByteTrack (supervision) / two-stage IoU-velocity fallback
|  MultiObjectTracker   |     assigns persistent track IDs across frames
+-----------------------+
        |
        v
+-----------------------+     Polygon safety zones (cv2.pointPolygonTest / ray-cast)
| Zone & PPE Compliance |     + person-to-helmet/vest IoU & containment pairing
+-----------------------+
        |
        v
+-----------------------+     Per-(track_id, violation_type, zone_id) cooldown
| AlertCooldownManager  |     + annotated JPEG snapshot capture
+-----------------------+
        |
        +-----> GET /health
        +-----> GET /alerts
        +-----> GET /snapshots/{alert_id}
        +-----> WS  /ws/alerts (live JSON stream)
```

## Key Design Decisions

- **Zero-lag RTSP ingestion:** OpenCV's internal `VideoCapture` buffer causes multi-second drift when camera FPS exceeds inference throughput. `RTSPFrameGrabber` reads frames on a dedicated daemon thread and keeps only the freshest frame, exposing dropped-frame counts, rolling FPS, reconnect count, and frame staleness via `/health`.
- **Leakage-free dataset splitting:** `scripts/split_dataset.py` groups frames by `video_id` / clip prefix before assigning train/val/test splits so consecutive CCTV frames never leak across splits, and validates YOLO bounding-box labels before training.
- **Alert storm suppression:** `AlertCooldownManager` deduplicates alerts per `(track_id, violation_type, zone_id)` tuple over a configurable cooldown window instead of firing on every frame.
- **Pluggable inference backends:** A single `BaseDetector` interface runs PyTorch `.pt` (YOLOv8, YOLO11, RT-DETR), TensorRT `.engine`, or standalone `onnxruntime` `.onnx` models with identical downstream tracking, zone, and API behavior.

## Repository Layout

```
├── src/ppe_analytics/
│   ├── config.py          # Pydantic settings + YAML/JSON safety-zone loader
│   ├── models.py          # BoundingBox, Detection, TrackedObject, ViolationEvent, StreamHealth
│   ├── stream.py          # Decoupled RTSPFrameGrabber thread, backoff reconnect, health metrics
│   ├── detector.py        # Ultralytics YOLO/RT-DETR & ONNX Runtime backends + PPE pairing
│   ├── tracker.py         # ByteTrack wrapper + IoU/velocity fallback + AlertCooldownManager
│   ├── zones.py           # Polygon safety-zone checking (OpenCV + ray-casting fallback)
│   ├── pipeline.py        # End-to-end analytics pipeline, annotation & WebSocket broadcaster
│   ├── api.py             # FastAPI service (/health, /alerts, /snapshots/{id}, /ws/alerts)
│   └── cli.py             # CLI server entrypoint (`ppe-analytics`)
├── scripts/
│   ├── split_dataset.py   # Video-grouped YOLO train/val/test splitter + label validator
│   ├── train.py           # YOLOv8/YOLO11 & RT-DETR training/eval (Precision, Recall, F1, mAP)
│   └── export_benchmark.py# PyTorch -> ONNX / TensorRT FP16 export + p50/p95/FPS harness
├── configs/
│   ├── ppe_dataset.yaml   # 5-class YOLO PPE dataset schema
│   ├── augmentations.yaml # CCTV-tuned Mosaic + Albumentations hyperparameters
│   └── zones.example.yaml # Example restricted and PPE-mandatory polygon zones
├── tests/                 # Unit and integration tests (stream, zones, PPE, tracker, split, API)
├── Dockerfile
└── docker-compose.yml
```

## Quickstart

### 1. Install locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,onnx]"
```

Optional extras:
- `.[train]` — Ultralytics (YOLOv8/YOLO11/RT-DETR) and Albumentations for training/export
- `.[tracking]` — `supervision` ByteTrack backend (falls back to built-in two-stage IoU tracker if omitted)

### 2. Run the API service

```bash
ppe-analytics \
  --source rtsp://camera-host:554/stream1 \
  --model models/ppe_yolo11s.onnx \
  --zones configs/zones.example.yaml \
  --conf 0.35 \
  --cooldown 30
```

Or via Docker Compose:

```bash
PPE_SOURCE="rtsp://camera-host:554/stream1" \
PPE_MODEL_PATH="/app/models/ppe_yolo11s.onnx" \
docker compose up --build
```

Inspect live telemetry and alerts:

```bash
curl http://localhost:8000/health
curl "http://localhost:8000/alerts?limit=20"
# Live WebSocket stream: ws://localhost:8000/ws/alerts
```

### 3. Dataset hygiene & video-grouped split

```bash
python scripts/split_dataset.py \
  --images-dir data/raw/images \
  --labels-dir data/raw/labels \
  --output-dir data/ppe_split \
  --train 0.7 --val 0.2 --test 0.1 \
  --num-classes 5
```

### 4. Train & evaluate (YOLOv8 / YOLO11 / RT-DETR)

```bash
# Fine-tune YOLO11
python scripts/train.py \
  --model-family yolo11 \
  --weights yolo11s.pt \
  --data data/ppe_split/dataset.yaml \
  --aug-config configs/augmentations.yaml \
  --device 0 \
  --metrics-out runs/ppe/yolo11s_metrics.json

# Evaluate RT-DETR baseline
python scripts/train.py \
  --model-family rtdetr \
  --weights rtdetr-l.pt \
  --data data/ppe_split/dataset.yaml \
  --aug-config configs/augmentations.yaml \
  --device 0 \
  --metrics-out runs/ppe/rtdetr_metrics.json
```

### 5. Exporting & Benchmarking Your Model

Export a trained `.pt` checkpoint to ONNX (`opset=17`) or TensorRT FP16 and measure warmup-adjusted latency (`mean`, `p50`, `p95`, `p99`, `FPS`) on your target hardware:

```bash
# Export to ONNX and benchmark with ONNX Runtime
python scripts/export_benchmark.py \
  --weights runs/ppe/exp/weights/best.pt \
  --format onnx \
  --imgsz 640 \
  --opset 17 \
  --device cpu \
  --warmup 20 \
  --iters 100 \
  --report-out runs/ppe/onnx_bench.json

# Export to TensorRT FP16 engine on an NVIDIA GPU
python scripts/export_benchmark.py \
  --weights runs/ppe/exp/weights/best.pt \
  --format engine \
  --imgsz 640 \
  --half \
  --device 0 \
  --report-out runs/ppe/trt_fp16_bench.json
```

### 6. Run tests & linter

```bash
pytest -v
ruff check src scripts tests
```

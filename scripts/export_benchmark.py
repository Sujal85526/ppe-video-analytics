#!/usr/bin/env python3
"""Export PyTorch PPE weights to ONNX / TensorRT FP16 and benchmark latency (p50/p95/FPS)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np


def summarize_latencies_ms(latencies_ms: list[float]) -> dict[str, float]:
    """Compute mean, p50, p95, p99 latency (ms) and throughput (FPS)."""
    if not latencies_ms:
        raise ValueError("latencies_ms must be non-empty")
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "samples": int(arr.size),
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def export_to_onnx(
    weights: Path,
    *,
    imgsz: int = 640,
    opset: int = 17,
    dynamic: bool = False,
    half: bool = False,
    simplify: bool = True,
    device: str = "cpu",
) -> Path:
    from ultralytics import YOLO  # type: ignore[import-not-found]

    model = YOLO(str(weights))
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        dynamic=dynamic,
        half=half,
        simplify=simplify,
        device=device,
    )
    return Path(exported)


def export_to_tensorrt(
    weights: Path,
    *,
    imgsz: int = 640,
    half: bool = True,
    workspace_gb: int = 4,
    device: str = "0",
    use_trtexec: bool = False,
) -> Path:
    """Export `.pt` via Ultralytics TensorRT or convert an `.onnx` via `trtexec`."""
    if use_trtexec or weights.suffix.lower() == ".onnx":
        trtexec = shutil.which("trtexec")
        if trtexec is None:
            raise RuntimeError("`trtexec` binary not found in PATH.")
        engine_path = weights.with_suffix(".engine")
        cmd = [
            trtexec,
            f"--onnx={weights}",
            f"--saveEngine={engine_path}",
            f"--memPoolSize=workspace:{workspace_gb * 1024}M",
        ]
        if half:
            cmd.append("--fp16")
        subprocess.run(cmd, check=True)
        return engine_path

    from ultralytics import YOLO  # type: ignore[import-not-found]

    model = YOLO(str(weights))
    exported = model.export(
        format="engine",
        imgsz=imgsz,
        half=half,
        workspace=workspace_gb,
        device=device,
    )
    return Path(exported)


def benchmark_onnx_model(
    onnx_path: Path,
    *,
    imgsz: int = 640,
    warmup: int = 20,
    iters: int = 100,
    device: str = "cpu",
) -> dict[str, Any]:
    import onnxruntime as ort  # type: ignore[import-not-found]

    available = ort.get_available_providers()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if device.lower().startswith("cuda") and "CUDAExecutionProvider" in available
        else ["CPUExecutionProvider"]
    )
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    inp = session.get_inputs()[0]
    dtype = np.float16 if "float16" in str(inp.type).lower() else np.float32
    dummy = np.random.rand(1, 3, imgsz, imgsz).astype(dtype)

    for _ in range(warmup):
        session.run(None, {inp.name: dummy})

    latencies: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        session.run(None, {inp.name: dummy})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    return {
        "model": str(onnx_path),
        "runtime": "onnxruntime",
        "providers": session.get_providers(),
        "imgsz": imgsz,
        "dtype": str(dtype.__name__),
        **summarize_latencies_ms(latencies),
    }


def benchmark_ultralytics_model(
    model_path: Path,
    *,
    imgsz: int = 640,
    warmup: int = 20,
    iters: int = 100,
    device: str = "cpu",
    half: bool = False,
) -> dict[str, Any]:
    from ultralytics import YOLO  # type: ignore[import-not-found]

    model = YOLO(str(model_path))
    dummy = np.random.randint(0, 255, size=(imgsz, imgsz, 3), dtype=np.uint8)

    for _ in range(warmup):
        model.predict(dummy, imgsz=imgsz, device=device, half=half, verbose=False)

    latencies: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model.predict(dummy, imgsz=imgsz, device=device, half=half, verbose=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    return {
        "model": str(model_path),
        "runtime": "ultralytics",
        "device": device,
        "imgsz": imgsz,
        "fp16": half,
        **summarize_latencies_ms(latencies),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export PPE weights to ONNX / TensorRT FP16 and benchmark latency."
    )
    parser.add_argument("--weights", type=Path, required=True, help="Input .pt or .onnx weights.")
    parser.add_argument(
        "--format",
        choices=["onnx", "engine", "benchmark-only"],
        default="onnx",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--half", action="store_true", help="Export/run in FP16.")
    parser.add_argument("--use-trtexec", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--report-out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    artifact_path = args.weights

    if args.format == "onnx":
        artifact_path = export_to_onnx(
            args.weights,
            imgsz=args.imgsz,
            opset=args.opset,
            dynamic=args.dynamic,
            half=args.half,
            device=args.device,
        )
    elif args.format == "engine":
        artifact_path = export_to_tensorrt(
            args.weights,
            imgsz=args.imgsz,
            half=True if args.format == "engine" else args.half,
            device=args.device,
            use_trtexec=args.use_trtexec,
        )

    result: dict[str, Any] = {"exported_artifact": str(artifact_path)}
    if not args.skip_benchmark:
        if artifact_path.suffix.lower() == ".onnx":
            result["benchmark"] = benchmark_onnx_model(
                artifact_path,
                imgsz=args.imgsz,
                warmup=args.warmup,
                iters=args.iters,
                device=args.device,
            )
        else:
            result["benchmark"] = benchmark_ultralytics_model(
                artifact_path,
                imgsz=args.imgsz,
                warmup=args.warmup,
                iters=args.iters,
                device=args.device,
                half=args.half,
            )

    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Command-line entrypoint for running the PPE analytics API server."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from ppe_analytics.api import create_app
from ppe_analytics.config import PipelineSettings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ppe-analytics",
        description="Run the real-time RTSP/CCTV PPE video analytics FastAPI service.",
    )
    parser.add_argument("--source", type=str, help="RTSP URL, video file path, or camera index.")
    parser.add_argument("--model", type=Path, help="Path to .pt, .onnx, or .engine weights.")
    parser.add_argument(
        "--backend",
        choices=["auto", "ultralytics", "rtdetr", "onnx"],
        help="Detector backend override.",
    )
    parser.add_argument("--zones", type=Path, help="Path to YAML or JSON safety zones file.")
    parser.add_argument("--conf", type=float, help="Detection confidence threshold.")
    parser.add_argument("--cooldown", type=float, help="Alert cooldown seconds per track/zone.")
    parser.add_argument("--host", type=str, default=None, help="Bind host (default 0.0.0.0).")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default 8000).")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    overrides: dict[str, object] = {}
    if args.source is not None:
        overrides["source"] = args.source
    if args.model is not None:
        overrides["model_path"] = args.model
    if args.backend is not None:
        overrides["backend"] = args.backend
    if args.zones is not None:
        overrides["zones_path"] = args.zones
    if args.conf is not None:
        overrides["conf_threshold"] = args.conf
    if args.cooldown is not None:
        overrides["alert_cooldown_seconds"] = args.cooldown
    if args.host is not None:
        overrides["api_host"] = args.host
    if args.port is not None:
        overrides["api_port"] = args.port

    settings = PipelineSettings(**overrides)
    application = create_app(settings=settings, start_pipeline=True)
    uvicorn.run(application, host=settings.api_host, port=settings.api_port)


if __name__ == "__main__":
    main()

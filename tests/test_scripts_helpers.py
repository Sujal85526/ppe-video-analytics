"""Unit tests for training metrics and latency benchmark helper functions."""

from __future__ import annotations

from types import SimpleNamespace

from scripts.export_benchmark import summarize_latencies_ms
from scripts.train import compute_f1, extract_validation_metrics


def test_compute_f1_and_extract_validation_metrics() -> None:
    assert compute_f1(0.0, 0.0) == 0.0
    assert round(compute_f1(0.8, 0.8), 4) == 0.8

    fake_val = SimpleNamespace(
        box=SimpleNamespace(mp=0.90, mr=0.80, map50=0.86, map=0.62)
    )
    metrics = extract_validation_metrics(fake_val)
    assert metrics["precision"] == 0.9
    assert metrics["recall"] == 0.8
    assert metrics["f1"] == round(2 * 0.9 * 0.8 / 1.7, 4)
    assert metrics["map50"] == 0.86
    assert metrics["map50_95"] == 0.62


def test_summarize_latencies_ms() -> None:
    stats = summarize_latencies_ms([10.0, 12.0, 14.0, 16.0, 20.0])
    assert stats["samples"] == 5
    assert stats["p50_ms"] == 14.0
    assert stats["p95_ms"] >= stats["p50_ms"]
    assert stats["mean_ms"] == 14.4
    assert stats["fps"] == round(1000.0 / 14.4, 2)

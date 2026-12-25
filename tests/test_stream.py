"""Tests for decoupled RTSPFrameGrabber lag handling, reconnects, and health metrics."""

from __future__ import annotations

import threading
import time

import numpy as np

from ppe_analytics.stream import RTSPFrameGrabber


class FakeCapture:
    """Deterministic in-memory capture emitting frame index encoded in pixel [0, 0, 0]."""

    def __init__(
        self,
        total_frames: int = 50,
        frame_interval_s: float = 0.002,
        fail_after: int | None = None,
        open_ok: bool = True,
    ) -> None:
        self.total_frames = total_frames
        self.frame_interval_s = frame_interval_s
        self.fail_after = fail_after
        self._opened = open_ok
        self.index = 0
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened:
            return False, None
        if self.fail_after is not None and self.index >= self.fail_after:
            return False, None
        if self.frame_interval_s > 0:
            time.sleep(self.frame_interval_s)
        self.index += 1
        frame = np.full((16, 16, 3), self.index % 255, dtype=np.uint8)
        return True, frame

    def release(self) -> None:
        self.released = True
        self._opened = False


def test_frame_grabber_drops_stale_frames_for_slow_consumer() -> None:
    capture = FakeCapture(frame_interval_s=0.003)
    grabber = RTSPFrameGrabber(
        "rtsp://mock/cam1",
        capture_factory=lambda _src: capture,
        reconnect_initial_delay_s=0.01,
    )
    grabber.start()
    try:
        # Let background thread grab multiple frames before consumer reads
        deadline = time.monotonic() + 2.0
        while grabber.health().frames_grabbed < 12 and time.monotonic() < deadline:
            time.sleep(0.01)

        first_frame, seq1, ts1 = grabber.read_latest(wait_timeout_s=0.5)
        assert first_frame is not None
        assert ts1 is not None
        assert seq1 >= 12
        # Slow consumer must jump directly to the freshest frame, not frame #1
        assert int(first_frame[0, 0, 0]) == seq1 % 255

        # Wait again so additional unread frames accumulate and get dropped
        time.sleep(0.05)
        second_frame, seq2, _ = grabber.read_latest(wait_timeout_s=0.5, last_seq=seq1)
        assert second_frame is not None
        assert seq2 > seq1

        health = grabber.health()
        assert health.connected is True
        assert health.running is True
        assert health.frames_grabbed >= seq2
        assert health.frames_dropped > 0
        assert health.fps > 0.0
        assert health.frame_staleness_ms is not None and health.frame_staleness_ms >= 0.0
    finally:
        grabber.stop()

    assert capture.released is True


def test_frame_grabber_reconnects_with_exponential_backoff() -> None:
    attempts = 0
    backoff_delays: list[float] = []
    lock = threading.Lock()

    def factory(_src: str | int) -> FakeCapture:
        nonlocal attempts
        with lock:
            attempts += 1
            current = attempts
        # First attempt fails to open, second drops after 2 frames, third stays healthy
        if current == 1:
            return FakeCapture(open_ok=False)
        if current == 2:
            return FakeCapture(frame_interval_s=0.002, fail_after=2)
        return FakeCapture(frame_interval_s=0.005)

    def record_sleep(delay: float) -> None:
        backoff_delays.append(delay)
        time.sleep(0.005)

    grabber = RTSPFrameGrabber(
        "rtsp://mock/flaky",
        reconnect_initial_delay_s=0.05,
        reconnect_max_delay_s=0.2,
        capture_factory=factory,
        sleep_fn=record_sleep,
    )
    grabber.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            h = grabber.health()
            if h.connected and h.reconnect_count >= 2 and h.frames_grabbed >= 5:
                break
            time.sleep(0.01)

        health = grabber.health()
        assert health.connected is True
        assert health.reconnect_count >= 2
        assert health.frames_grabbed >= 5
        assert len(backoff_delays) >= 2
        # Attempt 1 failed -> 0.05; attempt 2 opened then failed -> backoff reset to 0.05
        assert backoff_delays[0] == 0.05
    finally:
        grabber.stop()

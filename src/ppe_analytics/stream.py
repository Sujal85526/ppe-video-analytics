"""Decoupled background RTSP/CCTV frame grabber with reconnect and health metrics."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Protocol

import cv2
import numpy as np

from ppe_analytics.models import StreamHealth

logger = logging.getLogger(__name__)


class VideoCaptureProtocol(Protocol):
    """Minimal subset of `cv2.VideoCapture` needed by `RTSPFrameGrabber`."""

    def isOpened(self) -> bool: ...
    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def release(self) -> None: ...
    def set(self, prop_id: int, value: float) -> bool: ...


def _default_capture_factory(source: str | int) -> VideoCaptureProtocol:
    parsed: str | int = int(source) if isinstance(source, str) and source.isdigit() else source
    cap = cv2.VideoCapture(parsed)
    # Minimize OpenCV internal decode buffer where backend supports it
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


class RTSPFrameGrabber:
    """Reads video frames on a daemon thread and retains only the freshest frame.

    OpenCV's `VideoCapture` queues incoming RTSP frames internally; if inference runs
    slower than the camera FPS, reading directly in the inference loop accumulates
    multi-second latency. Decoupling capture into a dedicated reader thread that
    overwrites a single latest-frame slot guarantees bounded latency regardless of
    downstream inference speed.
    """

    def __init__(
        self,
        source: str | int,
        *,
        reconnect_initial_delay_s: float = 0.5,
        reconnect_max_delay_s: float = 15.0,
        fps_window: int = 30,
        capture_factory: Callable[[str | int], VideoCaptureProtocol] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.source = str(source)
        self._raw_source = source
        self._reconnect_initial_delay_s = reconnect_initial_delay_s
        self._reconnect_max_delay_s = reconnect_max_delay_s
        self._capture_factory = capture_factory or _default_capture_factory
        self._clock = clock
        self._sleep_fn = sleep_fn

        self._lock = threading.Lock()
        self._frame_ready = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest_frame: np.ndarray | None = None
        self._latest_frame_seq: int = 0
        self._latest_frame_ts: float | None = None
        self._frame_unread: bool = False

        self._connected: bool = False
        self._frames_grabbed: int = 0
        self._frames_dropped: int = 0
        self._reconnect_count: int = 0
        self._last_error: str | None = None
        self._frame_timestamps: deque[float] = deque(maxlen=max(2, fps_window))

    def start(self) -> RTSPFrameGrabber:
        """Start the background capture daemon thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._capture_loop,
                name=f"rtsp-grabber-{self.source[:24]}",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self, timeout: float = 3.0) -> None:
        """Signal the capture thread to stop and wait briefly for cleanup."""
        self._stop_event.set()
        with self._frame_ready:
            self._frame_ready.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._lock:
            self._connected = False

    def read_latest(
        self,
        *,
        wait_timeout_s: float = 0.0,
        last_seq: int | None = None,
        copy: bool = True,
    ) -> tuple[np.ndarray | None, int, float | None]:
        """Return `(frame, sequence_number, monotonic_timestamp)` for the latest frame.

        If `last_seq` is supplied and matches the current sequence number, waits up to
        `wait_timeout_s` for a newer frame before returning `(None, last_seq, None)`.
        """
        deadline = self._clock() + wait_timeout_s if wait_timeout_s > 0 else 0.0
        with self._frame_ready:
            while not self._stop_event.is_set():
                has_new = self._latest_frame is not None and (
                    last_seq is None or self._latest_frame_seq != last_seq
                )
                if has_new:
                    frame = self._latest_frame.copy() if copy else self._latest_frame
                    seq = self._latest_frame_seq
                    ts = self._latest_frame_ts
                    self._frame_unread = False
                    return frame, seq, ts

                if wait_timeout_s <= 0:
                    return None, self._latest_frame_seq, None

                remaining = deadline - self._clock()
                if remaining <= 0:
                    return None, self._latest_frame_seq, None
                self._frame_ready.wait(timeout=remaining)

        return None, self._latest_frame_seq, None

    def health(self) -> StreamHealth:
        """Return a point-in-time snapshot of stream health metrics."""
        now = self._clock()
        with self._lock:
            fps = 0.0
            if len(self._frame_timestamps) >= 2:
                elapsed = self._frame_timestamps[-1] - self._frame_timestamps[0]
                if elapsed > 0:
                    fps = (len(self._frame_timestamps) - 1) / elapsed

            staleness_ms: float | None = None
            if self._latest_frame_ts is not None:
                staleness_ms = max(0.0, (now - self._latest_frame_ts) * 1000.0)

            return StreamHealth(
                source=self.source,
                connected=self._connected,
                running=self._thread is not None and self._thread.is_alive(),
                fps=round(fps, 2),
                frames_grabbed=self._frames_grabbed,
                frames_dropped=self._frames_dropped,
                reconnect_count=self._reconnect_count,
                frame_staleness_ms=round(staleness_ms, 2) if staleness_ms is not None else None,
                last_error=self._last_error,
            )

    def _wait_backoff(self, delay_s: float) -> None:
        if self._sleep_fn is not None:
            self._sleep_fn(delay_s)
        else:
            self._stop_event.wait(timeout=delay_s)

    def _capture_loop(self) -> None:
        backoff = self._reconnect_initial_delay_s
        first_attempt = True

        while not self._stop_event.is_set():
            cap: Any | None = None
            try:
                if not first_attempt:
                    with self._lock:
                        self._reconnect_count += 1
                first_attempt = False

                cap = self._capture_factory(self._raw_source)
                if not cap.isOpened():
                    raise ConnectionError(f"Failed to open video source: {self.source}")

                with self._lock:
                    self._connected = True
                    self._last_error = None
                backoff = self._reconnect_initial_delay_s

                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise ConnectionError(f"Stream read failed for source: {self.source}")

                    now = self._clock()
                    with self._frame_ready:
                        if self._frame_unread:
                            self._frames_dropped += 1
                        self._latest_frame = frame
                        self._latest_frame_seq += 1
                        self._latest_frame_ts = now
                        self._frame_unread = True
                        self._frames_grabbed += 1
                        self._frame_timestamps.append(now)
                        self._frame_ready.notify_all()

            except Exception as exc:
                logger.warning("RTSP grabber error on %s: %s", self.source, exc)
                with self._lock:
                    self._connected = False
                    self._last_error = str(exc)
                if not self._stop_event.is_set():
                    self._wait_backoff(backoff)
                    backoff = min(backoff * 2.0, self._reconnect_max_delay_s)
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

        with self._lock:
            self._connected = False

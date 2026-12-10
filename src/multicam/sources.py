"""Concurrency: each input gets a capture thread; latest-frame mailboxes bound memory."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
import time
from urllib.request import urlopen

import cv2
import numpy as np

from .config import Source

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReplayClock:
    """A single wall/media time zero shared by every recorded input in a run.

    File frames are scheduled against the SAME monotonic start even when one
    decoder opens later than another. Only pre-aligned recording clips should
    share this clock; trim_start_seconds supplies per-file video alignment.
    """
    monotonic_start: float
    wall_start: float

    @classmethod
    def after(cls, delay_seconds: float) -> "ReplayClock":
        return cls(time.monotonic() + delay_seconds, time.time() + delay_seconds)


@dataclass
class Packet:
    camera_id: str
    frame: np.ndarray
    timestamp: float  # wall-clock UTC seconds, adjusted by configured synchronization offset
    sequence: int
    fps: float


class LatestFrameBus:
    """Overwrites stale frames independently per source; consumers never chase video lag."""
    def __init__(self):
        self.cv = threading.Condition()
        self.pending: dict[str, Packet] = {}
        self.dropped: dict[str, int] = {}
        self.finished: set[str] = set()

    def publish(self, packet: Packet) -> None:
        with self.cv:
            if packet.camera_id in self.pending:
                self.dropped[packet.camera_id] = self.dropped.get(packet.camera_id, 0) + 1
            self.pending[packet.camera_id] = packet
            self.cv.notify_all()

    def finish(self, camera_id: str) -> None:
        with self.cv:
            self.finished.add(camera_id)
            self.cv.notify_all()

    def take(self, max_batch: int, wait_seconds: float) -> list[Packet]:
        with self.cv:
            if not self.pending:
                self.cv.wait(timeout=wait_seconds)
            # Oldest available frames first, with a maximum of one frame per camera.
            keys = sorted(self.pending, key=lambda k: self.pending[k].timestamp)[:max_batch]
            return [self.pending.pop(k) for k in keys]


def capture_source(source: Source, bus: LatestFrameBus, stop: threading.Event,
                   replay_clock: ReplayClock | None = None) -> None:
    """Read file/live stream/snapshot into the same Packet structure."""
    seq = 0
    backoff = 0.5
    # When run standalone, use a clock local to the worker. Runner supplies one
    # shared clock for ALL file feeds so their replay timestamps line up.
    if source.kind == "file" and replay_clock is None:
        replay_clock = ReplayClock.after(0.0)
    replay_cycle_elapsed = 0.0
    try:
        while not stop.is_set():
            if source.kind == "snapshot":
                try:
                    start = time.monotonic()
                    with urlopen(str(source.uri), timeout=3.0) as response:
                        raw = response.read(16 * 1024 * 1024 + 1)
                    if len(raw) > 16 * 1024 * 1024:
                        raise ValueError("Snapshot exceeded 16 MiB")
                    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        raise ValueError("Snapshot is not a valid image")
                    bus.publish(Packet(source.id, frame, time.time() + source.offset_seconds, seq, source.fps))
                    seq += 1
                    backoff = 0.5
                    stop.wait(max(0.0, 1 / source.fps - (time.monotonic() - start)))
                except (OSError, ValueError, cv2.error) as exc:
                    LOG.warning("Snapshot %s failed: %s; retry in %.1fs", source.id, exc, backoff)
                    stop.wait(backoff)
                    backoff = min(8.0, backoff * 2)
                continue

            device = source.uri
            cap = cv2.VideoCapture(device)
            if not cap.isOpened():
                cap.release()
                if source.kind == "file":
                    LOG.error("Cannot open file: %s", device)
                    return
                LOG.warning("Camera %s disconnected; retry in %.1fs", source.id, backoff)
                stop.wait(backoff)
                backoff = min(8.0, backoff * 2)
                continue
            backoff = 0.5
            native_fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not np.isfinite(native_fps) or native_fps < 1.0 or native_fps > 240.0:
                native_fps = source.fps
            fps = source.fps  # desired inference samples per second
            next_live_emit = time.monotonic()
            last_media_emit = -float("inf")
            decoded = 0
            try:
                while not stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    now = time.monotonic()
                    if source.kind == "file":
                        # All files share replay_clock, including their timestamp origin.
                        # trim_start_seconds aligns each recording to a common scene marker.
                        assert replay_clock is not None
                        scene_seconds = decoded / native_fps - source.trim_start_seconds
                        decoded += 1
                        if scene_seconds < -1e-6:
                            continue
                        scene_seconds = max(0.0, scene_seconds) + replay_cycle_elapsed
                        if scene_seconds - last_media_emit < 1.0 / fps - 1e-6:
                            continue
                        due = replay_clock.monotonic_start + scene_seconds
                        # Drop late frames to preserve scene time instead of showing old
                        # footage as though it were happening right now.
                        if now - due > max(2.0 / fps, 0.25):
                            continue
                        stop.wait(max(0.0, due - now))
                        if stop.is_set():
                            break
                        last_media_emit = scene_seconds
                        timestamp = replay_clock.wall_start + scene_seconds + source.offset_seconds
                    else:
                        # Live cameras are decoded continuously to drain stale frames, but
                        # inference only sees a user-configurable target frame rate.
                        if now < next_live_emit:
                            continue
                        next_live_emit = now + 1.0 / fps
                        timestamp = time.time() + source.offset_seconds
                    bus.publish(Packet(source.id, frame, timestamp, seq, fps))
                    seq += 1
            finally:
                cap.release()
            if source.kind == "file":
                if not source.loop:
                    break
                # Replayed loops must not jump backwards on the shared timeline.
                # They can also distort identity evaluation; prefer loop: false.
                replay_cycle_elapsed += max(0.0, decoded / native_fps - source.trim_start_seconds)
                LOG.info("Looping file source %s", source.id)
                continue
            LOG.warning("Camera %s stream ended; reconnecting", source.id)
            stop.wait(backoff)
            backoff = min(8.0, backoff * 2)
    finally:
        bus.finish(source.id)

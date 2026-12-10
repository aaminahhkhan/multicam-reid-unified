"""Real OpenCV file capture, single shared clock, fake/zero models not required."""
import threading
import time

import cv2
import numpy as np
import pytest

from multicam.config import Source
from multicam.sources import LatestFrameBus, ReplayClock, capture_source


def make_video(path, values, fps=12):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (48, 48))
    assert writer.isOpened()
    for value in values:
        writer.write(np.full((48, 48, 3), value, dtype=np.uint8))
    writer.release()


def test_recordings_have_same_scene_epoch_and_trim_to_marker(tmp_path):
    a, b = tmp_path / 'a.avi', tmp_path / 'b.avi'
    # Camera B captured three extra frames before the shared visual marker.
    make_video(a, [90] * 18)
    make_video(b, [10] * 3 + [170] * 18)
    bus, stop = LatestFrameBus(), threading.Event()
    clock = ReplayClock.after(0.35)
    src_a = Source('a', 'file', str(a), fps=6)
    src_b = Source('b', 'file', str(b), fps=6, trim_start_seconds=3 / 12)
    threads = [threading.Thread(target=capture_source, args=(src_a, bus, stop, clock)),
               threading.Thread(target=capture_source, args=(src_b, bus, stop, clock))]
    threads[0].start()
    time.sleep(0.08)  # independently started worker must not change scene timestamp origin
    threads[1].start()
    first = {}
    deadline = time.monotonic() + 4.5
    try:
        while time.monotonic() < deadline and len(first) < 2:
            for packet in bus.take(2, 0.03):
                first.setdefault(packet.camera_id, packet)
        assert set(first) == {'a', 'b'}
        assert first['a'].sequence == first['b'].sequence == 0
        assert first['a'].timestamp == pytest.approx(clock.wall_start, abs=0.04)
        assert first['b'].timestamp == pytest.approx(clock.wall_start, abs=0.04)
        assert abs(first['a'].timestamp - first['b'].timestamp) < 0.04
        assert 80 < first['a'].frame.mean() < 100
        assert 160 < first['b'].frame.mean() < 180
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=2)


def test_timestamp_offset_changes_matching_time_not_replay_time(tmp_path):
    path = tmp_path / 'offset.avi'
    make_video(path, [65] * 8)
    bus, stop = LatestFrameBus(), threading.Event()
    clock = ReplayClock.after(0.1)
    source = Source('a', 'file', str(path), fps=12, offset_seconds=7.0)
    thread = threading.Thread(target=capture_source, args=(source, bus, stop, clock))
    thread.start()
    try:
        first = bus.take(1, 0.8)
        assert first
        assert first[0].timestamp == pytest.approx(clock.wall_start + 7.0, abs=0.04)
    finally:
        stop.set()
        thread.join(timeout=2)

"""Offline no-camera/no-model demonstration of camera handoff and uncertainty."""
from dataclasses import replace
from multicam.config import Settings, Source, Transition
from multicam.identities import GlobalAssociator
import numpy as np

cfg = replace(
    Settings(sources=tuple(Source(f"cam{i}", "file", f"cam{i}.mp4") for i in range(1, 9))),
    transitions=(Transition("cam1", "cam4", 3, 100), Transition("cam4", "cam8", 3, 100)),
)
bank = GlobalAssociator(cfg)
appearance = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
for cam, tid, timestamp in [("cam1", 1, 100.0), ("cam4", 7, 120.0), ("cam8", 5, 150.0)]:
    for _ in range(cfg.min_confirm_samples):
        result = bank.observe(cam, tid, appearance, timestamp)
    print(f"{cam}: local track {tid} -> {result.status} / global {result.global_id}")
print("All camera sightings:", bank.snapshot())

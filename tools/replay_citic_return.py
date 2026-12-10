"""Run and save the three-camera CITIC Capture 1 return-path replay."""

from dataclasses import replace
import sys

import torch
from torchreid.reid import utils

from citic_browser import Replay


if __name__ == "__main__":
    sys.modules.setdefault("torchreid.utils", utils)
    torch.set_num_threads(2)
    replay = Replay()
    # Capture 1 only. Measure live travel times before configuring this route
    # for another camera installation.
    replay.cfg = replace(
        replay.cfg,
        transitions=tuple(
            replace(route, min_seconds=30, appearance_threshold=0.61)
            if route.source == "Passage" else route
            for route in replay.cfg.transitions
        ),
    )
    replay.run(realtime=False)
    if replay.state["status"] != "Finished":
        raise SystemExit(replay.state)
    replay.action("/save")
    print(replay.state)

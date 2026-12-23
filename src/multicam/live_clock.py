"""Play recordings as if they were live cameras: follow the clock, never look ahead."""
from __future__ import annotations

import time


class LiveClock:
    """One shared start for all cameras, counted in ticks of the fastest camera."""

    def __init__(self, rate: float, now=time.monotonic, sleep=time.sleep):
        self.rate = rate
        self.now, self.sleep = now, sleep
        self.start = now()

    def next_tick(self, minimum: int) -> int:
        """The newest tick that has already happened; waits if `minimum` is still ahead.

        When processing is slower than the cameras, the moments in between are skipped.
        """
        while (tick := int((self.now() - self.start) * self.rate + 1e-7)) < minimum:
            self.sleep(max(.001, self.start + minimum / self.rate - self.now()))
        return tick


def read_frame(capture, current: int, target: int):
    """Move from frame `current` to `target` and decode only that one. None at the end."""
    for _ in range(target - current):
        if not capture.grab():
            return None
    ok, frame = capture.retrieve()
    return frame if ok else None

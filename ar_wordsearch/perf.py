"""Owner: member 1. FPS, per-stage timing, and snapshot saving."""
import json
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


class StageTimer:
    """Keeps the last `window` durations of each stage, reports the median in ms."""

    def __init__(self, window=60, clock=time.perf_counter):
        self.clock = clock
        self.window = window
        self.times = {}

    @contextmanager
    def stage(self, name):
        start = self.clock()
        try:
            yield
        finally:
            self.add(name, self.clock() - start)

    def add(self, name, seconds):
        self.times.setdefault(name, deque(maxlen=self.window)).append(seconds)

    def median_ms(self, name):
        values = self.times.get(name)
        return float(np.median(values)) * 1000 if values else 0.0

    def fps(self):
        """Based on the median duration of the whole frame (stage "total")."""
        ms = self.median_ms("total")
        return 1000 / ms if ms > 0 else 0.0

    def report(self):
        return {"fps_median": round(self.fps(), 2),
                "stages_ms": {n: round(self.median_ms(n), 2) for n in self.times}}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.report(), indent=2), encoding="utf-8")


def draw_timings(image, timer):
    lines = [f"FPS: {timer.fps():.1f}"]
    lines += [f"{n}: {timer.median_ms(n):.1f} ms" for n in timer.times]
    for i, text in enumerate(lines):
        org = (10, 30 + 28 * i)
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)


def save_snapshot(image, folder="data/snapshots"):
    """Save the clean frame as PNG (lossless) and return its path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"snap_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise IOError("Could not encode snapshot")
    data.tofile(path)   # works with non-English paths on Windows
    return path

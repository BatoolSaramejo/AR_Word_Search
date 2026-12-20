"""Owner: member 1. FPS, per-stage timing, image statistics, snapshot saving and log."""
import csv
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


def draw_timings(image, timer, extra=()):
    lines = [f"FPS: {timer.fps():.1f}"]
    lines += [f"{n}: {timer.median_ms(n):.1f} ms" for n in timer.times]
    lines += list(extra)
    for i, text in enumerate(lines):
        org = (10, 30 + 28 * i)
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)


def image_stats(image):
    """Quality numbers of a frame. Compare sharpness only at the same resolution."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {"sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),   # low = blurry
            "brightness": float(gray.mean()),
            "contrast": float(gray.std())}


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


LOG_COLUMNS = ["file", "time", "width", "height", "rotation_deg", "distance_cm", "light",
               "note", "sharpness", "brightness", "contrast", "preprocess_ms",
               "ink_fraction", "reading_accuracy"]   # accuracy is filled in later


def append_snapshot_log(row, path="results/snapshots_log.csv"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, LOG_COLUMNS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def record_snapshot(image, conditions=None, folder="data/snapshots",
                    log_path="results/snapshots_log.csv"):
    """Save the clean frame and one log row with its conditions and measurements."""
    from .preprocessing import preprocess      # imported here: perf stays light for others

    path = save_snapshot(image, folder)
    start = time.perf_counter()
    binary = preprocess(image)
    preprocess_ms = (time.perf_counter() - start) * 1000
    row = {"file": path.name,
           "time": datetime.now().isoformat(timespec="seconds"),
           "height": image.shape[0], "width": image.shape[1],
           **(conditions or {}), **image_stats(image),
           "preprocess_ms": round(preprocess_ms, 2),
           "ink_fraction": round(float(np.mean(binary > 0)), 4)}
    append_snapshot_log(row, log_path)
    return path, row

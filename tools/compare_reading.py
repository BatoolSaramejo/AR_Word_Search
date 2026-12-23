"""Effect of the denoising filters on LETTER READING accuracy.

    python -m tools.compare_reading

The clean sheet is detected and warped once, the warp is degraded, filtered and read.
Writes results/reading_accuracy.csv.
"""
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.contracts import Frame
from ar_wordsearch.grid_detector import detect_grid
from ar_wordsearch.letter_reader import read_board
from ar_wordsearch.preprocessing import (FILTERS, add_gaussian_noise, add_motion_blur,
                                         add_salt_pepper, to_gray)
from tools.compare_filters import load_gray

SHEETS = ["grid_8x8_a", "grid_8x8_b", "grid_16x16_a", "grid_16x16_b"]
DEGRADATIONS = {
    "clean": lambda g: g,
    "gaussian_noise_s40": lambda g: add_gaussian_noise(g, 40),
    "salt_pepper_5pct": lambda g: add_salt_pepper(g, 0.05),
    "motion_blur_11px": lambda g: add_motion_blur(g, 11, 0),
}


def truth_of(name):
    lines = Path(f"data/examples/{name}_grid.txt").read_text().split("\n")
    return [line.replace(" ", "").strip() for line in lines if line.strip()]


def main():
    totals = {}
    for name in SHEETS:
        gray = load_gray(Path(f"data/examples/sheets/{name}.png"))
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        scale = min(1.0, 640 / image.shape[1])
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        grid = detect_grid(Frame(image, small, scale, 0))
        if grid is None:
            print(f"{name}: no grid")
            continue
        truth = truth_of(name)
        for case, degrade in DEGRADATIONS.items():
            noisy = degrade(to_gray(grid.warp))
            for fname, fn in [("none", lambda g: g)] + list(FILTERS.items()):
                start = time.perf_counter()
                filtered = fn(noisy)
                filter_ms = (time.perf_counter() - start) * 1000
                board = read_board(cv2.cvtColor(filtered, cv2.COLOR_GRAY2BGR),
                                   grid.rows, grid.cols)
                good = sum(board[r][c].letter == truth[r][c]
                           for r in range(grid.rows) for c in range(grid.cols))
                t = totals.setdefault((case, fname), [0, 0, []])
                t[0] += good
                t[1] += grid.rows * grid.cols
                t[2].append(filter_ms)
        print(f"{name} done", flush=True)

    Path("results").mkdir(exist_ok=True)
    with open("results/reading_accuracy.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["degradation", "filter", "correct", "cells", "accuracy", "filter_ms"])
        for (case, fname), (good, cells, times) in totals.items():
            row = [case, fname, good, cells, round(good / cells, 4),
                   round(float(np.median(times)), 2)]
            writer.writerow(row)
            print(*row)


if __name__ == "__main__":
    main()

"""Reading accuracy on the camera snapshots; fills results/snapshots_log.csv.

    python -m tools.snapshot_accuracy data/examples/grid_8x8_a_grid.txt

Give the true grid of the sheet that appears in the snapshots. Only rows whose
reading_accuracy is still empty are filled, so run it once per sheet after its
snapshots. A snapshot with no detected grid (or a wrong size) scores 0.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.contracts import Frame
from ar_wordsearch.grid_detector import detect_grid
from ar_wordsearch.letter_reader import read_board
from ar_wordsearch.perf import LOG_COLUMNS

LOG = Path("results/snapshots_log.csv")
FOLDER = Path("data/snapshots")


def accuracy(image, truth):
    """Best share of correct letters over the four rotations of the detected grid."""
    scale = min(1.0, 640 / image.shape[1])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    grid = detect_grid(Frame(image, small, scale, 0))
    if grid is None:
        return 0.0
    best = 0.0
    for k in range(4):
        warp = np.ascontiguousarray(np.rot90(grid.warp, k))
        rows, cols = warp.shape[0] // 64, warp.shape[1] // 64
        if (rows, cols) != (len(truth), len(truth[0])):
            continue
        board = read_board(warp, rows, cols)
        good = sum(board[r][c].letter == truth[r][c]
                   for r in range(rows) for c in range(cols))
        best = max(best, good / (rows * cols))
    return best


def main():
    lines = Path(sys.argv[1]).read_text().split("\n")
    truth = [line.replace(" ", "").strip() for line in lines if line.strip()]
    with open(LOG, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        path = FOLDER / row["file"]
        if row["reading_accuracy"] or not path.exists():
            continue
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        row["reading_accuracy"] = round(accuracy(image, truth), 4)
        print(row["file"], row["reading_accuracy"], flush=True)
    with open(LOG, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

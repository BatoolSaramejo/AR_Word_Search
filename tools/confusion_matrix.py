"""Confusion matrix of the letter reader on the labelled sheets.

    python -m tools.confusion_matrix

Each sheet is read clean and with three degradations. Writes results/confusion_*.csv,
results/confusion_matrix.png and results/confusion_summary.json.
"""
import collections
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.contracts import Frame
from ar_wordsearch.grid_detector import detect_grid
from ar_wordsearch.letter_reader import build_confusion_matrix, read_board

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ROOT = Path("data/examples")


def motion_blur(image, length=9):
    return cv2.filter2D(image, -1, np.full((1, length), 1 / length, np.float32))


def low_res(image, factor=0.45):
    small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (image.shape[1], image.shape[0]))


def noise(image, sigma=35):
    rng = np.random.default_rng(0)
    return np.clip(image + rng.normal(0, sigma, image.shape), 0, 255).astype(np.uint8)


CASES = {"clean": lambda w: w, "motion_blur": motion_blur, "low_res": low_res, "noise": noise}


def labelled_sheets():
    for path in sorted((ROOT / "sheets").iterdir()):
        truth_file = ROOT / f"{path.stem}_grid.txt"
        if not truth_file.exists():
            continue
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        truth = [line.replace(" ", "").strip()
                 for line in truth_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        yield path.stem, image, truth


def main():
    pairs = {case: ([], []) for case in CASES}
    unread = collections.Counter()
    for name, image, truth in labelled_sheets():
        scale = min(1.0, 640 / image.shape[1])
        small = cv2.resize(image, None, fx=scale, fy=scale)
        grid = detect_grid(Frame(image, small, scale, 0))
        if grid is None:
            print(f"{name}: grid not found")
            continue
        for case, degrade in CASES.items():
            board = read_board(degrade(grid.warp), grid.rows, grid.cols)
            for r in range(grid.rows):
                for c in range(grid.cols):
                    letter = board[r][c].letter
                    if letter in LETTERS and len(letter) == 1:
                        pairs[case][0].append(truth[r][c])
                        pairs[case][1].append(letter)
                    else:
                        unread[case] += 1

    Path("results").mkdir(exist_ok=True)
    total = np.zeros((26, 26), int)
    summary = {}
    for case, (true, predicted) in pairs.items():
        matrix = build_confusion_matrix(true, predicted)
        total += matrix
        cells = len(true) + unread[case]
        summary[case] = {"cells": cells, "correct": int(np.trace(matrix)),
                         "unread": unread[case],
                         "accuracy": round(float(np.trace(matrix)) / cells, 4)}
    errors = sorted(((int(total[i, j]), LETTERS[i], LETTERS[j])
                     for i in range(26) for j in range(26) if i != j and total[i, j]),
                    reverse=True)
    summary["top_errors"] = [{"true": t, "read_as": p, "count": n} for n, t, p in errors[:10]]

    with open("results/confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\read", *LETTERS])
        for letter, row in zip(LETTERS, total):
            writer.writerow([letter, *row])
    Path("results/confusion_summary.json").write_text(json.dumps(summary, indent=2),
                                                      encoding="utf-8")

    cell = 30
    canvas = np.full((cell * 27, cell * 27, 3), 255, np.uint8)
    for k, letter in enumerate(LETTERS, 1):
        for x, y in ((k * cell, 0), (0, k * cell)):
            cv2.putText(canvas, letter, (x + 8, y + 21), 0, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    for i in range(26):
        share = total[i] / max(1, total[i].sum())
        for j in range(26):
            x, y = (j + 1) * cell, (i + 1) * cell
            v = int(255 * (1 - np.sqrt(share[j])))
            color = (255, v, v) if i == j else (v, v, 255)
            cv2.rectangle(canvas, (x, y), (x + cell, y + cell), color, -1)
            cv2.rectangle(canvas, (x, y), (x + cell, y + cell), (200, 200, 200), 1)
            if total[i, j] and i != j:
                cv2.putText(canvas, str(total[i, j]), (x + 3, y + 20), 0, 0.4, (0, 0, 0), 1)
    cv2.imwrite("results/confusion_matrix.png", canvas)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

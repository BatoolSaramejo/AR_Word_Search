"""Compare binarization methods under uneven lighting.

python -m tools.compare_thresholds [folder]     (default: data/examples/sheets)
Writes results/thresholds_comparison.csv and results/thresholds_<sheet>.png
Reference = Otsu on the clean image. Score = F1 of the ink pixels (1.0 = identical).
"""
import csv
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.preprocessing import (METHODS, add_gaussian_noise, add_light_gradient,
                                         add_shadow, ink_f1, threshold_otsu)
from tools.compare_filters import REPEATS, load_gray

CASES = {
    "uniform_dim_x0.4": lambda g: (g * 0.4).astype(np.uint8),
    "light_gradient": lambda g: add_light_gradient(g, 0.3),
    "shadow_blob": lambda g: add_shadow(g, 0.65),
    "gradient_plus_noise": lambda g: add_gaussian_noise(add_light_gradient(g, 0.3), 10),
}


def center_crop(gray):
    """The part inside the paper, similar to a warped grid."""
    h, w = gray.shape
    return gray[int(h * 0.3):int(h * 0.7), int(w * 0.3):int(w * 0.7)]


def time_ms(fn, image):
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn(image)
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def label(image, text):
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    strip = np.full((22, out.shape[1], 3), 255, np.uint8)
    cv2.putText(strip, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return np.vstack([strip, out])


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/examples/sheets")
    Path("results").mkdir(exist_ok=True)
    rows = []
    for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}):
        clean = center_crop(load_gray(path))
        reference = threshold_otsu(clean)
        montage = []
        for case, degrade in CASES.items():
            dark = degrade(clean)
            tiles = [label(dark, case)]
            for name, fn in METHODS.items():
                result = fn(dark)
                score = ink_f1(reference, result)
                rows.append([path.name, case, name, round(score, 3), round(time_ms(fn, dark), 2)])
                tiles.append(label(result, f"{name} F1={score:.2f}"))
            montage.append(np.hstack(tiles))
        cv2.imwrite(f"results/thresholds_{path.stem}.png", np.vstack(montage))

    with open("results/thresholds_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sheet", "case", "method", "f1_ink", "time_ms"])
        writer.writerows(rows)
    print(f"{'sheet':14} {'case':21} {'method':16} {'F1':>6} {'ms':>7}")
    for r in rows:
        print(f"{r[0]:14} {r[1]:21} {r[2]:16} {r[3]:6.3f} {r[4]:7.2f}")


if __name__ == "__main__":
    main()

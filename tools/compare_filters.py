"""Compare filters on degraded sheets.

python -m tools.compare_filters [folder]        (default: data/examples/sheets)
Writes results/filters_comparison.csv and results/filters_<sheet>.png
"""
import csv
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.preprocessing import (FILTERS, add_gaussian_noise, add_motion_blur,
                                         add_salt_pepper, psnr, to_gray)

LONG_SIDE = 1280        # camera-like size, so timings are comparable
REPEATS = 5
DEGRADATIONS = {
    "gaussian_noise_s15": lambda g: add_gaussian_noise(g, 15),
    "salt_pepper_2pct": lambda g: add_salt_pepper(g, 0.02),
    "motion_blur_15px": lambda g: add_motion_blur(g, 15, 0),
}


def load_gray(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    gray = to_gray(image)
    scale = LONG_SIDE / max(gray.shape)
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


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
    rows = []
    Path("results").mkdir(exist_ok=True)
    for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}):
        clean = load_gray(path)
        h, w = clean.shape
        box = (slice(h // 2 - 60, h // 2 + 60), slice(w // 2 - 90, w // 2 + 90))  # center crop
        montage = []
        for deg_name, degrade in DEGRADATIONS.items():
            noisy = degrade(clean)
            outputs = {"none": noisy}
            for fname, fn in FILTERS.items():
                outputs[fname] = fn(noisy)
            for fname, image in outputs.items():
                ms = 0.0 if fname == "none" else time_ms(FILTERS[fname], noisy)
                rows.append([path.name, deg_name, fname, round(psnr(clean, image), 2), round(ms, 2)])
            tiles = [label(clean[box], "clean")] + [label(img[box], f"{n} {psnr(clean, img):.1f}dB")
                                                    for n, img in outputs.items()]
            montage.append(np.hstack(tiles))
        cv2.imwrite(f"results/filters_{path.stem}.png", np.vstack(montage))

    with open("results/filters_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sheet", "degradation", "filter", "psnr_db", "time_ms"])
        writer.writerows(rows)
    print(f"{'sheet':14} {'degradation':20} {'filter':10} {'PSNR dB':>8} {'ms':>8}")
    for r in rows:
        print(f"{r[0]:14} {r[1]:20} {r[2]:10} {r[3]:8.2f} {r[4]:8.2f}")


if __name__ == "__main__":
    main()

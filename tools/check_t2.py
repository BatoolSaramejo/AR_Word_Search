"""Independent T2 debug tool: run from the project root using python -m tools.check_t2."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ar_wordsearch.contracts import Frame
from ar_wordsearch.grid_detector import (detect_grid, find_candidates, letter_mask,
                                        cell_center_in_frame)
from ar_wordsearch.mocks import mock_frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('images', nargs='*', help='image paths; no paths = mock test')
    parser.add_argument('--out', default='results/t2')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    images = [(Path(p).stem, cv2.imread(p)) for p in args.images]
    if not images:
        images = [('mock8', mock_frame()), ('mock12', mock_frame(12, 12)),
                  ('mock16', mock_frame(16, 16)),
                  ('blank', np.full((720, 1280, 3), 255, np.uint8))]
    results = []
    for index, (name, image) in enumerate(images):
        if image is None:
            print(f'Cannot read {name}'); continue
        scale = min(1.0, 640 / image.shape[1])
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        candidates = find_candidates(small)
        debug = small.copy()
        for corners in candidates:
            cv2.polylines(debug, [np.rint(corners).astype(np.int32)], True, (0, 165, 255), 2)
        cv2.imwrite(str(out / f'{name}_candidates.png'), debug)
        t = perf_counter()
        grid = detect_grid(Frame(image, small, scale, index))
        elapsed = (perf_counter() - t) * 1000
        annotated = image.copy()
        if grid is None:
            print(f'{name}: No Grid Detected ({elapsed:.1f} ms)')
            results.append((name, 'no_grid', '', '', round(elapsed, 2)))
        else:
            print(f'{name}: {grid.rows} x {grid.cols} ({elapsed:.1f} ms)')
            print('Corners (full frame):', grid.corners.tolist())
            cv2.polylines(annotated, [np.rint(grid.corners).astype(np.int32)], True, (0, 180, 0), 3)
            for i, (x, y) in enumerate(grid.corners):
                point = (round(float(x)), round(float(y)))
                cv2.circle(annotated, point, 5, (0, 0, 255), -1)
                cv2.putText(annotated, ('TL', 'TR', 'BR', 'BL')[i], point,
                            cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
            for r in range(grid.rows):
                for c in range(grid.cols):
                    x, y = cell_center_in_frame(grid, r, c)
                    cv2.circle(annotated, (round(x), round(y)), 3, (255, 0, 0), -1)
            cv2.imwrite(str(out / f'{name}_warp.png'), grid.warp)
            preview = cv2.resize(grid.warp, (512, 512))
            ink = letter_mask(preview)
            cv2.imwrite(str(out / f'{name}_ink.png'), ink)
            np.savetxt(out / f'{name}_row_profile.csv', np.count_nonzero(ink, axis=1), fmt='%d')
            np.savetxt(out / f'{name}_col_profile.csv', np.count_nonzero(ink, axis=0), fmt='%d')
            results.append((name, 'grid', grid.rows, grid.cols, round(elapsed, 2)))
        cv2.imwrite(str(out / f'{name}_detected.png'), annotated)
    with (out / 'measurements.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'status', 'rows', 'cols', 'detection_ms'])
        writer.writerows(results)


if __name__ == '__main__':
    main()

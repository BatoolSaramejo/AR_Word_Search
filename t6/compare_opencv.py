
import argparse
from pathlib import Path
from time import perf_counter
import csv

import cv2
import numpy as np

from .homography import (
    compute_homography,
    homography_ransac,
    reprojection_error,
    transform_points
)
from .inverse_warping import inverse_warp
from .template_matching import match_template
from .morphology import erode, dilate, opening, closing
from .components import connected_components

from ar_wordsearch.contracts import Frame
from ar_wordsearch.grid_detector import detect_grid


def mae(a, b):
    return float(np.mean(np.abs(
        a.astype(float) - b.astype(float)
    )))


def timed(function, *args, **kwargs):
    start = perf_counter()
    result = function(*args, **kwargs)
    elapsed = (perf_counter() - start) * 1000
    return result, elapsed


def compare_image(path, show=True):

    image = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise FileNotFoundError(path)

    image = cv2.resize(image, (512, 512))

    output = Path("results/t6") / Path(path).stem
    output.mkdir(parents=True, exist_ok=True)

    records = []
    panels = []

    def record(name, metric, ours, reference,
               error, our_ms, cv_ms):

        records.append([
            name, metric, ours, reference,
            error, our_ms, cv_ms
        ])

        print(f"\n--- {name} ---")
        print("Metric:", metric)
        print("Our result:", ours)
        print("OpenCV result:", reference)
        print("Difference:", error)
        print(f"Our time: {our_ms:.3f} ms")
        print(f"OpenCV time: {cv_ms:.3f} ms")

    def save(name, img):
        cv2.imwrite(str(output / f"{name}.png"), img)

    def pair(name, a, b):

        save(name + "_ours", a)
        save(name + "_opencv", b)

        images = []

        for img, label in [
            (a, "NumPy"),
            (b, "OpenCV")
        ]:

            if img.ndim == 2:
                img = cv2.cvtColor(
                    img, cv2.COLOR_GRAY2BGR
                )

            img = cv2.resize(img, (300, 300))

            img = cv2.copyMakeBorder(
                img, 30, 0, 0, 0,
                cv2.BORDER_CONSTANT,
                value=(30, 30, 30)
            )

            cv2.putText(
                img, name + " - " + label,
                (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1
            )

            images.append(img)

        panel = np.hstack(images)
        panels.append(panel)
        save(name + "_comparison", panel)

    save("original", image)

    # =========================================
    # 1. Homography: DLT + Normalization
    # =========================================

    frame = Frame(
        full=image,
        small=image,
        scale=1.0,
        index=0
    )

    grid = detect_grid(frame)

    if grid is None:
        raise RuntimeError("No Grid Detected")

    src = grid.corners.astype(np.float32)

    width = grid.cols * 40
    height = grid.rows * 40

    dst = np.float32([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ])

    H, t1 = timed(compute_homography, src, dst)

    H_cv, t2 = timed(
        cv2.getPerspectiveTransform, src, dst
    )

    H = H / H[2, 2]
    H_cv = H_cv / H_cv[2, 2]

    error_ours = reprojection_error(
        src, dst, H
    ).mean()

    error_cv = reprojection_error(
        src, dst, H_cv
    ).mean()

    print("\nDetected grid:",
          grid.rows, "x", grid.cols)

    print("Our Homography:\n", H)
    print("OpenCV Homography:\n", H_cv)

    print("Absolute matrix difference:\n",
          np.abs(H - H_cv))

    record(
        "Homography",
        "Mean reprojection error (px)",
        error_ours, error_cv,
        abs(error_ours - error_cv),
        t1, t2
    )

    matrix_error = mae(H, H_cv)

    print("Matrix MAE:", matrix_error)

    records.append([
        "Homography", "Matrix MAE",
        "", "", matrix_error, t1, t2
    ])

    # =========================================
    # 2. RANSAC
    # =========================================

    rng = np.random.default_rng(42)

    # Generate correspondences inside the grid
    clean_target = rng.uniform(
        [0, 0],
        [width - 1, height - 1],
        size=(30, 2)
    )

    points = transform_points(
        clean_target, np.linalg.inv(H)
    )

    target = clean_target.copy()

    # Introduce six known outliers
    target[:6] += 100

    expected = np.ones(30, dtype=bool)
    expected[:6] = False

    (H_r, inliers), t1 = timed(
        homography_ransac,
        points, target,
        threshold=3.0
    )

    (H_r_cv, mask_cv), t2 = timed(
        cv2.findHomography,
        points, target,
        cv2.RANSAC, 3.0
    )

    if H_r_cv is None or mask_cv is None:
        raise RuntimeError("OpenCV RANSAC failed")

    inliers_cv = mask_cv.ravel().astype(bool)

    record(
        "RANSAC",
        "Inlier count",
        int(inliers.sum()),
        int(inliers_cv.sum()),
        abs(int(inliers.sum()) -
            int(inliers_cv.sum())),
        t1, t2
    )

    print("Same inliers:",
          np.array_equal(inliers, inliers_cv))

    print("Our mask accuracy:",
          np.mean(inliers == expected))

    print("OpenCV mask accuracy:",
          np.mean(inliers_cv == expected))

    # Compare both on the known clean points
    err1 = reprojection_error(
        points[expected],
        clean_target[expected], H_r
    ).mean()

    err2 = reprojection_error(
        points[expected],
        clean_target[expected], H_r_cv
    ).mean()

    record(
        "RANSAC",
        "Clean-point reprojection error (px)",
        err1, err2, abs(err1 - err2),
        t1, t2
    )

    # =========================================
    # 3. Inverse Warping
    # =========================================

    ours, t1 = timed(
        inverse_warp,
        image, H, (width, height)
    )

    reference, t2 = timed(
        cv2.warpPerspective,
        image, H, (width, height)
    )

    warp_error = mae(ours, reference)

    record(
        "Inverse Warping",
        "Mean pixel intensity",
        float(ours.mean()),
        float(reference.mean()),
        warp_error, t1, t2
    )

    difference = cv2.absdiff(ours, reference)

    print("Warp MAE:", warp_error)
    print("Maximum difference:", difference.max())

    pair("Warp", ours, reference)

    save("warp_difference", difference)

    enhanced = np.clip(
        difference.astype(float) * 10,
        0, 255
    ).astype(np.uint8)

    save("warp_difference_x10", enhanced)

    # =========================================
    # 4. Template Matching (NCC)
    # =========================================

    # Same input for both implementations
    gray = cv2.cvtColor(
        reference, cv2.COLOR_BGR2GRAY
    )

    # First grid cell: avoid the black frame
    template = gray[5:35, 5:35].copy()

    if template.std() < 1e-6:
        raise RuntimeError("Constant NCC template")

    search = gray[:120, :120].copy()

    scores, t1 = timed(
        match_template, search, template
    )

    scores_cv, t2 = timed(
        cv2.matchTemplate,
        search, template,
        cv2.TM_CCOEFF_NORMED
    )

    record(
        "NCC",
        "Maximum correlation",
        float(scores.max()),
        float(scores_cv.max()),
        mae(scores, scores_cv),
        t1, t2
    )

    print("NCC MAE:", mae(scores, scores_cv))

    loc1 = np.unravel_index(
        scores.argmax(), scores.shape
    )

    loc2 = np.unravel_index(
        scores_cv.argmax(), scores_cv.shape
    )

    print("Our best location:", loc1)
    print("OpenCV best location:", loc2)

    def draw_match(location):
        y, x = map(int, location)

        img = cv2.cvtColor(
            search, cv2.COLOR_GRAY2BGR
        )

        h, w = template.shape

        cv2.rectangle(
            img, (x, y),
            (x + w - 1, y + h - 1),
            (0, 255, 0), 1
        )

        return img

    pair(
        "NCC",
        draw_match(loc1),
        draw_match(loc2)
    )

    save("NCC_template", template)

    # =========================================
    # 5. Morphology
    # =========================================

    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )

    kernel = np.ones((3, 3), np.uint8)

    operations = [
        ("Erosion", erode,
         lambda a, k: cv2.erode(a, k)),

        ("Dilation", dilate,
         lambda a, k: cv2.dilate(a, k)),

        ("Opening", opening,
         lambda a, k: cv2.morphologyEx(
             a, cv2.MORPH_OPEN, k
         )),

        ("Closing", closing,
         lambda a, k: cv2.morphologyEx(
             a, cv2.MORPH_CLOSE, k
         ))
    ]

    save("binary", binary)

    for name, our_function, cv_function in operations:

        a, t1 = timed(
            our_function, binary, kernel
        )

        b, t2 = timed(
            cv_function, binary, kernel
        )

        record(
            name,
            "Foreground pixel count",
            int(np.count_nonzero(a)),
            int(np.count_nonzero(b)),
            mae(a, b),
            t1, t2
        )

        print("Different pixels:",
              np.count_nonzero(a != b))

        pair(name, a, b)

    # =========================================
    # 6. Connected Components
    # =========================================

    (count, labels), t1 = timed(
        connected_components,
        binary, connectivity=8
    )

    (count_cv, labels_cv), t2 = timed(
        cv2.connectedComponents,
        binary, connectivity=8
    )

    record(
        "Connected Components",
        "Label count including background",
        count, count_cv,
        abs(count - count_cv),
        t1, t2
    )

    pairs = np.unique(
        np.column_stack([
            labels.ravel(),
            labels_cv.ravel()
        ]),
        axis=0
    )

    same_partition = (
        len(pairs) == count == count_cv
    )

    print("Same component partition:",
          same_partition)

    records.append([
        "Connected Components",
        "Same partition",
        same_partition, True,
        int(not same_partition), t1, t2
    ])

    colors = rng.integers(
        40, 256,
        size=(max(count, count_cv), 3),
        dtype=np.uint8
    )

    colors[0] = 0

    # Align colors when label numbering differs
    if same_partition:
        cv_colors = np.zeros_like(colors)
        cv_colors[pairs[:, 1]] = colors[pairs[:, 0]]
    else:
        cv_colors = colors

    pair(
        "Components",
        colors[labels],
        cv_colors[labels_cv]
    )

    # =========================================
    # 7. Save comparison results
    # =========================================

    with open(
        output / "comparison.csv",
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Algorithm",
            "Metric",
            "NumPy result",
            "OpenCV result",
            "Error",
            "NumPy time (ms)",
            "OpenCV time (ms)"
        ])

        writer.writerows(records)

    # Save one visual overview
    blank = np.zeros_like(panels[0])

    if len(panels) % 2:
        panels.append(blank)

    dashboard = np.vstack([
        np.hstack(panels[i:i + 2])
        for i in range(0, len(panels), 2)
    ])

    save("dashboard", dashboard)

    print("\nResults saved to:", output)

    if show:
        preview = cv2.resize(
            dashboard,
            None, fx=0.7, fy=0.7
        )

        cv2.imshow("T6 Comparison", preview)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        nargs="+",
        default=[
            "data/examples/sheets/example_1.png",
            "data/examples/sheets/example_2.jpg"
        ]
    )

    parser.add_argument(
        "--no-gui",
        action="store_true"
    )

    args = parser.parse_args()

    for path in args.image:

        print("\n" + "=" * 60)
        print("Testing:", path)
        print("=" * 60)

        compare_image(
            path, show=not args.no_gui
        )


if __name__ == "__main__":
    main()

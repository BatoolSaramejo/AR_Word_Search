
import numpy as np


def transform_points(points, H):
    points = np.asarray(points, dtype=np.float64)

    homogeneous = np.column_stack(
        (points, np.ones(len(points)))
    )

    transformed = (H @ homogeneous.T).T

    return transformed[:, :2] / transformed[:, 2:3]


def normalize_points(points):
    points = np.asarray(points, dtype=np.float64)

    center = points.mean(axis=0)
    shifted = points - center

    mean_distance = np.mean(
        np.linalg.norm(shifted, axis=1)
    )

    if mean_distance < 1e-12:
        raise ValueError("Degenerate points")

    scale = np.sqrt(2) / mean_distance

    T = np.array([
        [scale, 0, -scale * center[0]],
        [0, scale, -scale * center[1]],
        [0, 0, 1]
    ])

    normalized = transform_points(points, T)

    return normalized, T


def compute_homography(src, dst):
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)

    if src.shape != dst.shape or len(src) < 4:
        raise ValueError("At least four matching points required")

    src_norm, T_src = normalize_points(src)
    dst_norm, T_dst = normalize_points(dst)

    A = []

    for (x, y), (u, v) in zip(src_norm, dst_norm):

        A.append([
            -x, -y, -1,
            0, 0, 0,
            u*x, u*y, u
        ])

        A.append([
            0, 0, 0,
            -x, -y, -1,
            v*x, v*y, v
        ])

    A = np.asarray(A)

    if np.linalg.matrix_rank(A) < 8:
        raise ValueError("Degenerate point configuration")

    _, _, Vt = np.linalg.svd(A)

    H_norm = Vt[-1].reshape(3, 3)

    H = np.linalg.inv(T_dst) @ H_norm @ T_src

    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    else:
        H = H / np.linalg.norm(H)

    return H


def reprojection_error(src, dst, H):
    predicted = transform_points(src, H)

    return np.linalg.norm(
        predicted - dst, axis=1
    )


def homography_ransac(
    src, dst, threshold=3.0,
    iterations=1000, seed=42
):
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)

    if src.shape != dst.shape or len(src) < 4:
        raise ValueError("Invalid correspondences")

    rng = np.random.default_rng(seed)

    best_inliers = None
    best_count = 0
    best_error = np.inf

    for _ in range(iterations):

        indices = rng.choice(
            len(src), 4, replace=False
        )

        try:
            H = compute_homography(
                src[indices], dst[indices]
            )

            if np.linalg.matrix_rank(H) < 3:
                continue

        except (ValueError, np.linalg.LinAlgError):
            continue

        errors = reprojection_error(src, dst, H)

        inliers = errors < threshold
        count = np.count_nonzero(inliers)

        if count < 4:
            continue

        error = errors[inliers].mean()

        if count > best_count or (
            count == best_count and error < best_error
        ):
            best_count = count
            best_error = error
            best_inliers = inliers

    if best_inliers is None:
        raise ValueError("RANSAC failed")

    H = compute_homography(
        src[best_inliers],
        dst[best_inliers]
    )

    return H, best_inliers

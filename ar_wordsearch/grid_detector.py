"""T2: detect the black grid frame and recover its geometry."""
import cv2
import numpy as np

from .contracts import CELL_SIZE, MIN_GRID, MAX_GRID, Frame, GridResult

PREVIEW_SIZE = 512
MIN_AREA_RATIO = 0.015


def order_corners(points):
    """Clockwise image-space order, starting at the upper-left-like corner."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def find_candidates(image):
    """Return convex four-corner candidates in image pixel coordinates."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 7)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    area_min = gray.size * MIN_AREA_RATIO
    candidates = []
    for mask in (binary, otsu):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) < area_min:
                continue
            perimeter = cv2.arcLength(contour, True)
            quad = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            corners = order_corners(quad)
            sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
            if sides.min() < 24 or sides.max() / sides.min() > 5:
                continue
            if not any(np.max(np.linalg.norm(corners - old, axis=1)) < 2 for old in candidates):
                candidates.append(corners)
    return candidates


def perspective(corners, width, height):
    """Homography from source corners to the continuous cell-grid extent."""
    dest = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    return cv2.getPerspectiveTransform(np.float32(corners), dest)


def refine_corners(gray, corners):
    """Refine full-resolution corners. Keep initial points if they move too far."""
    initial = np.asarray(corners, np.float32).reshape(4, 2)
    refined = initial.copy()
    h, w = gray.shape
    for i, (x, y) in enumerate(initial):
        if not (6 <= x < w - 6 and 6 <= y < h - 6):
            continue
        point = np.float32([[[x, y]]])
        cv2.cornerSubPix(gray, point, (5, 5), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
        if np.linalg.norm(point[0, 0] - initial[i]) <= 5:
            refined[i] = point[0, 0]
    return refined


def letter_mask(preview):
    """White foreground letters, excluding the frame and long cell lines."""
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 7)
    h, w = ink.shape
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, int(w * .65)), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((int(h * .65), 1), np.uint8))
    ink[cv2.bitwise_or(horizontal, vertical) > 0] = 0
    margin = max(2, round(min(h, w) * .018))
    ink[:margin] = ink[-margin:] = 0
    ink[:, :margin] = ink[:, -margin:] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    _, _, bw, bh, area = stats.T
    keep = (area >= 8) & (bh >= 3) & (bh <= h / 5) & (bw >= 2) & (bw <= w / 5)
    keep[0] = False  # background is not a letter
    return (keep[labels].astype(np.uint8) * 255)


def projection_count(profile):
    """Count separated ink bands and check their spacing and centering."""
    profile = np.asarray(profile, dtype=np.float32).reshape(-1)
    smooth = cv2.GaussianBlur(profile.reshape(1, -1), (5, 1), 0).ravel()
    if smooth.max() == 0:
        return None
    active = smooth > 0.13 * smooth.max()
    edges = np.diff(np.r_[False, active, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    bands = [(a, b) for a, b in zip(starts, ends) if b - a >= 3]
    n = len(bands)
    if not MIN_GRID <= n <= MAX_GRID:
        return None
    centers = np.array([(a + b - 1) / 2 for a, b in bands])
    pitch = len(profile) / n
    expected = (np.arange(n) + .5) * pitch
    center_error = np.mean(np.abs(centers - expected)) / pitch
    spacing_error = np.std(np.diff(centers)) / pitch
    if center_error > .22 or spacing_error > .23:
        return None
    return n, float(center_error + spacing_error)


def grid_quality(preview):
    """Return (rows, cols, score), or None for irregular/non-grid candidates."""
    ink = letter_mask(preview)
    row_result = projection_count(np.count_nonzero(ink, axis=1))
    col_result = projection_count(np.count_nonzero(ink, axis=0))
    if row_result is None or col_result is None:
        return None
    rows, row_error = row_result
    cols, col_error = col_result
    # Verify a letter-like amount of ink inside almost every proposed cell.
    h, w = ink.shape
    filled = 0
    for r in range(rows):
        for c in range(cols):
            cell = ink[round(r*h/rows):round((r+1)*h/rows),
                       round(c*w/cols):round((c+1)*w/cols)]
            fraction = np.count_nonzero(cell) / cell.size
            if .018 <= fraction <= .60:
                filled += 1
    occupancy = filled / (rows * cols)
    if occupancy < .90:
        return None
    return rows, cols, occupancy - row_error - col_error


def cell_center_in_frame(grid, row, col):
    """Map a cell center from the rectified grid into full-frame pixels."""
    point = np.float32([[grid.cell_center(row, col)]])
    return tuple(map(float, cv2.perspectiveTransform(point, grid.H_inv)[0, 0]))


def detect_grid(frame: Frame):
    """Frame -> GridResult, or None when no plausible letter grid is found."""
    best = None
    for corners in find_candidates(frame.small):
        H = perspective(corners, PREVIEW_SIZE, PREVIEW_SIZE)
        preview = cv2.warpPerspective(frame.small, H, (PREVIEW_SIZE, PREVIEW_SIZE))
        quality = grid_quality(preview)
        if quality is None:
            continue
        rows, cols, score = quality
        # Two contours can describe the inside and outside of the same frame.
        # If both pass the regularity test, keep the outer edge.
        area = abs(cv2.contourArea(corners))
        if best is None:
            best = (score, area, corners, rows, cols)
            continue
        old_score, old_area, old_corners, old_rows, old_cols = best
        same_grid = (rows == old_rows and cols == old_cols
                     and np.max(np.linalg.norm(corners - old_corners, axis=1))
                     < .05 * np.sqrt(old_area))
        if (same_grid and area > old_area) or (not same_grid and score > old_score):
            best = (score, area, corners, rows, cols)
    if best is None:
        return None
    _, _, corners, rows, cols = best
    full_gray = cv2.cvtColor(frame.full, cv2.COLOR_BGR2GRAY)
    corners = refine_corners(full_gray, corners / frame.scale)
    width, height = cols * CELL_SIZE, rows * CELL_SIZE
    H = perspective(corners, width, height)
    H_inv = np.linalg.inv(H)
    warp = cv2.warpPerspective(frame.full, H, (width, height))
    return GridResult(corners, H, H_inv, warp, rows, cols)

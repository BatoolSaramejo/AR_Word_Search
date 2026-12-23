"""Owner: member 4. Follows the grid between frames and finds the covered cells.

How it works
- start() picks corner features inside the grid and remembers where each one sits
  on the sheet (its warp coordinates, which never change).
- update() follows the features with Lucas-Kanade optical flow (forward-backward
  checked) and fits a homography warp -> frame with RANSAC.
- The reprojection error is the mean distance between the fitted position of each
  inlier feature and the place where the flow found it.
- The frame is also warped to a small flat image of the grid and compared cell by
  cell (normalized cross-correlation) with a reference taken while the sheet was
  clean. A cell that no longer looks like itself is covered (hand, pen) or the
  paper was replaced. NCC ignores brightness changes, so shadows are tolerated.
- Blur is measured on the same flat image. A blurry frame never refreshes the
  occlusion mask, and a blurry frame where the flow fails is "coasted" on the last
  good pose for a few frames instead of losing the sheet.

Everything inside works on frame.small. The result is converted to full-frame
pixels, as the contract requires.
"""
import cv2
import numpy as np

from .contracts import CELL_SIZE, Frame, GridResult, State, TrackResult

# ---- tunable numbers (the report quotes them) ----
MAX_POINTS = 150          # features kept on the sheet
MIN_POINTS = 12           # fewer RANSAC inliers than this -> the sheet is lost
RESEED_FRACTION = 0.5     # re-seed when fewer than this share of the seeds is left
MIN_RESEED_POINTS = 40
FEATURE_QUALITY = 0.01
FEATURE_DISTANCE = 6      # px between features (small frame)
LK_WINDOW = (21, 21)
LK_LEVELS = 3
LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
FB_MAX_ERROR = 1.5        # forward-backward flow check, px (small frame)
RANSAC_THRESHOLD = 3.0    # px (small frame)
MAX_REPROJ_ERROR = 4.0    # px in the FULL frame; above this the pose is not trusted
AREA_RANGE = (0.1, 8.0)   # allowed area of the sheet relative to the start

OCC_CELL = 16             # px per cell in the flat comparison image
OCC_BORDER = 2            # px ignored at each cell border
OCC_NCC_ON = 0.45         # NCC below this -> cell becomes covered
OCC_NCC_OFF = 0.60        # NCC above this -> a covered cell is clear again (hysteresis)

BLUR_RATIO = 0.5          # sharpness below this share of the recent best -> blurry
SHARP_DECAY = 0.99        # the "recent best" fades by this factor each frame
STILL_MOTION = 2.0        # mean corner motion (px per frame, small frame) of a still sheet
COAST_FRAMES = 5          # frames a blurry sheet is kept on its last pose


def _gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _is_convex(quad):
    cross = []
    for i in range(4):
        a, b, c = quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]
        cross.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    return all(v > 0 for v in cross) or all(v < 0 for v in cross)


def _area(quad):
    return abs(cv2.contourArea(np.asarray(quad, np.float32)))


def cell_ncc(reference, current, rows, cols, size=OCC_CELL, border=OCC_BORDER):
    """Normalized cross-correlation of every cell. Returns a float array (rows, cols).

    1.0 = same pattern, near 0 = unrelated or flat (a hand has no letter on it).
    """
    def cells(image):
        blocks = image.astype(np.float32).reshape(rows, size, cols, size)
        blocks = blocks[:, border:size - border, :, border:size - border]
        return blocks.transpose(0, 2, 1, 3).reshape(rows, cols, -1)

    a, b = cells(reference), cells(current)
    a = a - a.mean(axis=2, keepdims=True)
    b = b - b.mean(axis=2, keepdims=True)
    numerator = (a * b).sum(axis=2)
    denominator = np.sqrt((a * a).sum(axis=2) * (b * b).sum(axis=2)) + 1e-3
    return numerator / denominator


class Tracker:
    """Usage: start(frame, grid) once, then update(frame) on every following frame."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.info = {}
        self.rows = self.cols = 0
        self.scale = 1.0
        self.coast = 0
        self.motion = 0.0
        self.blurry = False
        self.occluded = np.zeros((1, 1), bool)

    # ------------------------------------------------------------------ start
    def start(self, frame: Frame, grid: GridResult):
        gray = _gray(frame.small)
        self.rows, self.cols = grid.rows, grid.cols
        self.scale = frame.scale
        to_small = np.diag([frame.scale, frame.scale, 1.0])
        self.H_inv_s = to_small @ np.asarray(grid.H_inv, np.float64)     # warp -> small
        self.prev_gray = gray
        self.pts = np.zeros((0, 1, 2), np.float32)
        self.src = np.zeros((0, 2), np.float32)
        self.occluded = np.zeros((self.rows, self.cols), bool)
        self.coast = 0
        corners = self._corners_small()
        self.prev_corners = corners
        self.area0 = _area(corners)
        self._seed(gray)
        rect = self._rectify(gray)
        self.reference = rect
        self.sharp_ref = self._sharpness(rect)
        self.sharp_area = self.area0
        self.motion = 0.0
        self.blurry = False
        self.ncc = np.ones((self.rows, self.cols), np.float32)
        self.info = {}
        self.active = True
        self.info = self._make_info(coasting=False, error_small=0.0)

    # ----------------------------------------------------------------- update
    def update(self, frame: Frame) -> TrackResult:
        if not self.active:
            return self._lost()
        gray = _gray(frame.small)
        estimate = self._estimate(gray)
        if estimate is not None:
            H, points, sources, error_small = estimate
            corners = cv2.perspectiveTransform(
                self._warp_corners().reshape(1, 4, 2), H).reshape(4, 2)
            area = _area(corners)
            plausible = (np.isfinite(corners).all() and _is_convex(corners)
                         and AREA_RANGE[0] <= area / self.area0 <= AREA_RANGE[1])
            if not plausible or error_small / self.scale > MAX_REPROJ_ERROR:
                estimate = None

        if estimate is None:
            if self.coast < COAST_FRAMES and self._looks_blurry(gray):
                self.coast += 1             # keep the last pose, wait for a sharp frame
                self.info = self._make_info(coasting=True)
                return self._result(error=self.info["reprojection_error"])
            self.active = False
            self.info = {}
            return self._lost()

        self.coast = 0
        self.H_inv_s = H
        self.pts = points.reshape(-1, 1, 2).astype(np.float32)
        self.src = sources.astype(np.float32)
        self.prev_gray = gray
        self.motion = float(np.mean(np.linalg.norm(corners - self.prev_corners, axis=1)))
        self.prev_corners = corners

        rect = self._rectify(gray)
        sharp = self._sharpness(rect)
        if abs(area / self.sharp_area - 1) > 0.25:      # zoomed: sharpness is not comparable
            self.sharp_ref, self.sharp_area = sharp, area
        self.blurry = sharp < BLUR_RATIO * self.sharp_ref
        if not self.blurry:
            self.sharp_ref = max(self.sharp_ref * SHARP_DECAY, sharp)
            self.ncc = cell_ncc(self.reference, rect, self.rows, self.cols)
            self.occluded = np.where(self.occluded, self.ncc < OCC_NCC_OFF,
                                     self.ncc < OCC_NCC_ON)
        # a blurry frame keeps the previous occlusion mask

        if len(self.pts) < max(MIN_RESEED_POINTS, RESEED_FRACTION * self.seed_count):
            self._seed(gray)
        self.info = self._make_info(coasting=False, error_small=error_small)
        return self._result(error=error_small / self.scale)

    # --------------------------------------------------------------- queries
    @property
    def stable(self):
        """True when the sheet is sharp and (almost) not moving: safe to read letters."""
        return (self.active and not self.blurry and self.coast == 0
                and self.motion < STILL_MOTION)

    @property
    def H_inv(self):
        """warp -> FULL frame (3, 3), or None when nothing is tracked."""
        if not self.active:
            return None
        return np.diag([1 / self.scale, 1 / self.scale, 1.0]) @ self.H_inv_s

    def corners(self):
        """Current sheet corners in FULL frame pixels, order TL, TR, BR, BL."""
        return (self._corners_small() / self.scale).astype(np.float32)

    def refresh_reference(self, frame: Frame):
        """Re-take the clean reference for the cells that are not covered now."""
        rect = self._rectify(_gray(frame.small))
        keep = ~np.kron(self.occluded, np.ones((OCC_CELL, OCC_CELL), bool))
        self.reference = np.where(keep, rect, self.reference)

    def reset_reference(self, frame: Frame):
        """The paper was replaced: take the whole reference again, nothing is covered."""
        self.reference = self._rectify(_gray(frame.small))
        self.occluded = np.zeros((self.rows, self.cols), bool)
        self.ncc = np.ones((self.rows, self.cols), np.float32)

    # --------------------------------------------------------------- helpers
    def _warp_corners(self):
        w, h = self.cols * CELL_SIZE, self.rows * CELL_SIZE
        return np.float32([[0, 0], [w, 0], [w, h], [0, h]])

    def _corners_small(self):
        return cv2.perspectiveTransform(
            self._warp_corners().reshape(1, 4, 2), self.H_inv_s).reshape(4, 2)

    def _to_rect(self):
        """small frame -> flat comparison image (rows*OCC_CELL, cols*OCC_CELL)."""
        k = OCC_CELL / CELL_SIZE
        return np.diag([k, k, 1.0]) @ np.linalg.inv(self.H_inv_s)

    def _rectify(self, gray):
        return cv2.warpPerspective(gray, self._to_rect(),
                                   (self.cols * OCC_CELL, self.rows * OCC_CELL),
                                   flags=cv2.INTER_LINEAR)

    @staticmethod
    def _sharpness(rect):
        return float(cv2.Laplacian(rect, cv2.CV_64F).var())

    def _looks_blurry(self, gray):
        return self._sharpness(self._rectify(gray)) < BLUR_RATIO * self.sharp_ref

    def _estimate(self, gray):
        if len(self.pts) < 4:
            return None
        nxt, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.pts, None,
                                               winSize=LK_WINDOW, maxLevel=LK_LEVELS,
                                               criteria=LK_CRITERIA)
        if nxt is None:
            return None
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, nxt, None,
                                                winSize=LK_WINDOW, maxLevel=LK_LEVELS,
                                                criteria=LK_CRITERIA)
        if back is None:
            return None
        flat_next = nxt.reshape(-1, 2)
        fb_error = np.linalg.norm(self.pts.reshape(-1, 2) - back.reshape(-1, 2), axis=1)
        h, w = gray.shape
        good = ((st1.ravel() == 1) & (st2.ravel() == 1) & (fb_error < FB_MAX_ERROR)
                & (flat_next[:, 0] >= 0) & (flat_next[:, 0] < w)
                & (flat_next[:, 1] >= 0) & (flat_next[:, 1] < h))
        if good.sum() < max(4, MIN_POINTS):
            return None
        points, sources = flat_next[good], self.src[good]
        H, mask = cv2.findHomography(sources, points, cv2.RANSAC, RANSAC_THRESHOLD)
        if H is None or mask is None:
            return None
        inliers = mask.ravel().astype(bool)
        if inliers.sum() < MIN_POINTS:
            return None
        fitted = cv2.perspectiveTransform(sources[inliers].reshape(-1, 1, 2), H).reshape(-1, 2)
        error = float(np.mean(np.linalg.norm(fitted - points[inliers], axis=1)))
        return H, points[inliers], sources[inliers], error

    def _seed(self, gray):
        """Add features on the sheet where there are none yet, and not on covered cells."""
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.rint(self._corners_small()).astype(np.int32), 255)
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
        if self.occluded.any():
            flat = np.kron(self.occluded.astype(np.uint8) * 255,
                           np.ones((OCC_CELL, OCC_CELL), np.uint8))
            back = cv2.warpPerspective(flat, self._to_rect(), (gray.shape[1], gray.shape[0]),
                                       flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            mask[back > 0] = 0
        for x, y in self.pts.reshape(-1, 2):
            cv2.circle(mask, (int(round(x)), int(round(y))), FEATURE_DISTANCE, 0, -1)
        want = MAX_POINTS - len(self.pts)
        if want > 0:
            new = cv2.goodFeaturesToTrack(gray, want, FEATURE_QUALITY, FEATURE_DISTANCE,
                                          mask=mask, blockSize=5)
            if new is not None:
                on_sheet = cv2.perspectiveTransform(new, np.linalg.inv(self.H_inv_s))
                self.pts = np.vstack([self.pts, new.astype(np.float32)])
                self.src = np.vstack([self.src, on_sheet.reshape(-1, 2).astype(np.float32)])
        self.seed_count = len(self.pts)

    def _make_info(self, coasting, error_small=None):
        previous = self.info.get("reprojection_error", float("inf")) if self.info else float("inf")
        error = previous if error_small is None else error_small / self.scale
        return {"points": int(len(self.pts)), "reprojection_error": float(error),
                "motion": float(self.motion), "blurry": bool(self.blurry),
                "coasting": bool(coasting), "occluded_fraction": float(self.occluded.mean()),
                "ncc_mean": float(self.ncc.mean())}

    def _result(self, error):
        return TrackResult(State.TRACK, self.H_inv, float(error), self.occluded.copy(), False)

    def _lost(self):
        return TrackResult(State.LOST, None, float("inf"),
                           np.zeros((max(self.rows, 1), max(self.cols, 1)), bool), False)

"""Fake camera frames built from a printed sheet image (used by the tests and check_t4).

A Scene puts a sheet picture on a dark table with any position, rotation, tilt and
size, then adds the things a real camera does: uneven light, motion blur, noise,
a hand over some cells. The exact corners of the grid are known for every frame,
so the tracker's pose can be measured, not just looked at.
"""
import cv2
import numpy as np

from ar_wordsearch.contracts import Frame

FRAME_SIZE = (1280, 720)       # width, height of the fake camera
DETECT_WIDTH = 640             # width of Frame.small
SKIN = (120, 150, 205)         # BGR


def to_frame(image, index=0, detect_width=DETECT_WIDTH):
    scale = min(1.0, detect_width / image.shape[1])
    small = image if scale == 1.0 else cv2.resize(
        image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return Frame(image, small, scale, index)


def pose(cx=640, cy=360, size=0.8, angle=0.0, tilt_x=0.0, tilt_y=0.0):
    """size = height of the page as a share of the frame height."""
    return dict(cx=cx, cy=cy, size=size, angle=angle, tilt_x=tilt_x, tilt_y=tilt_y)


def blend_pose(a, b, t):
    return {k: (1 - t) * a[k] + t * b[k] for k in a}


class Scene:
    def __init__(self, sheet_path, frame_size=FRAME_SIZE, seed=0):
        self.page = cv2.imdecode(np.fromfile(str(sheet_path), np.uint8), cv2.IMREAD_COLOR)       
        if self.page is None:
            raise FileNotFoundError(sheet_path)
        self.w, self.h = frame_size
        rng = np.random.default_rng(seed)
        ys, xs = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        table = 70 + 35 * (xs / self.w) + 20 * np.sin(ys / 90.0 + seed)
        table = table + rng.normal(0, 5, table.shape)
        table = cv2.GaussianBlur(table.astype(np.float32), (0, 0), 1.2)
        self.table = cv2.merge([table * 0.8, table * 0.9, table]).clip(0, 255).astype(np.uint8)
        self.grid_page = self._find_grid_in_page()      # (4, 2) in page pixels

    # ------------------------------------------------------------------ geometry
    def _find_grid_in_page(self):
        from ar_wordsearch.grid_detector import detect_grid
        p = pose(size=0.95)
        frame, _ = self.render(p)
        grid = detect_grid(to_frame(frame))
        if grid is None:
            raise RuntimeError("the grid frame was not found in the sheet picture")
        H = self.page_to_frame(p)
        return cv2.perspectiveTransform(grid.corners.reshape(1, 4, 2).astype(np.float64),
                                        np.linalg.inv(H)).reshape(4, 2)

    def page_to_frame(self, p):
        ph, pw = self.page.shape[:2]
        s = p["size"] * self.h / ph
        a = np.deg2rad(p["angle"])
        to_center = np.array([[1, 0, -pw / 2], [0, 1, -ph / 2], [0, 0, 1]], float)
        scale = np.diag([s, s, 1.0])
        persp = np.array([[1, 0, 0], [0, 1, 0], [p["tilt_x"] * 1e-3, p["tilt_y"] * 1e-3, 1]], float)
        rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], float)
        place = np.array([[1, 0, p["cx"]], [0, 1, p["cy"]], [0, 0, 1]], float)
        return place @ rot @ persp @ scale @ to_center

    def corners(self, p):
        """True grid corners (TL, TR, BR, BL of the page layout) in the frame."""
        H = self.page_to_frame(p)
        return cv2.perspectiveTransform(self.grid_page.reshape(1, 4, 2), H).reshape(4, 2)

    def cell_polygon(self, p, rows, cols, r0, r1, c0, c1):
        """Frame polygon around cells rows r0..r1-1, cols c0..c1-1 (grid page axes)."""
        (x0, y0), (x1, _), (_, y1) = self.grid_page[0], self.grid_page[1], self.grid_page[2]
        cw, ch = (x1 - x0) / cols, (y1 - y0) / rows
        quad = np.float64([[x0 + c0 * cw, y0 + r0 * ch], [x0 + c1 * cw, y0 + r0 * ch],
                           [x0 + c1 * cw, y0 + r1 * ch], [x0 + c0 * cw, y0 + r1 * ch]])
        return cv2.perspectiveTransform(quad.reshape(1, 4, 2), self.page_to_frame(p)).reshape(4, 2)

    # ------------------------------------------------------------------- render
    def render(self, p, light=1.0, gradient=0.0, blur=0, blur_angle=0, noise=0.0,
               cover=None, rng=None):
        """Return (image, covered_polygon_or_None).

        cover = (rows, cols, r0, r1, c0, c1) paints a hand over those cells.
        blur = motion blur length in px, noise = sigma of the gaussian noise.
        """
        H = self.page_to_frame(p)
        size = (self.w, self.h)
        page = cv2.warpPerspective(self.page, H, size, flags=cv2.INTER_AREA
                                   if p["size"] < 0.5 else cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full(self.page.shape[:2], 255, np.uint8), H, size)
        image = np.where(mask[..., None] > 127, page, self.table)
        polygon = None
        if cover is not None:
            polygon = self.cell_polygon(p, *cover)
            hand = np.rint(polygon).astype(np.int32)
            cv2.fillConvexPoly(image, hand, SKIN, cv2.LINE_AA)
        image = image.astype(np.float32)
        if gradient or light != 1.0:
            ramp = 1 + gradient * (np.arange(self.w, dtype=np.float32) / self.w - 0.5)
            image = image * (light * ramp)[None, :, None]
        image = image.clip(0, 255).astype(np.uint8)
        if blur > 1:
            kernel = np.zeros((blur, blur), np.float32)
            kernel[blur // 2, :] = 1.0
            R = cv2.getRotationMatrix2D((blur / 2 - .5, blur / 2 - .5), blur_angle, 1)
            kernel = cv2.warpAffine(kernel, R, (blur, blur))
            image = cv2.filter2D(image, -1, kernel / kernel.sum())
        if noise > 0:
            rng = rng or np.random.default_rng(1)
            image = (image + rng.normal(0, noise, image.shape)).clip(0, 255).astype(np.uint8)
        return image, polygon

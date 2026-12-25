
import numpy as np


def inverse_warp(image, H, size):

    width, height = size
    src_h, src_w = image.shape[:2]

    # Destination coordinates
    y, x = np.indices((height, width))

    coordinates = np.stack([
        x.ravel(),
        y.ravel(),
        np.ones(width * height)
    ])

    # Inverse mapping
    H_inv = np.linalg.inv(H)

    source = H_inv @ coordinates

    valid_w = np.abs(source[2]) > 1e-12

    sx = np.divide(
        source[0], source[2],
        out=np.zeros_like(source[0]),
        where=valid_w
    )

    sy = np.divide(
        source[1], source[2],
        out=np.zeros_like(source[1]),
        where=valid_w
    )

    valid = (
        valid_w
        & np.isfinite(sx)
        & np.isfinite(sy)
        & (sx > -1)
        & (sx < src_w)
        & (sy > -1)
        & (sy < src_h)
    )

    sx = np.where(valid, sx, 0)
    sy = np.where(valid, sy, 0)

    # Four neighboring pixels
    x0 = np.floor(sx).astype(int)
    y0 = np.floor(sy).astype(int)

    x1 = x0 + 1
    y1 = y0 + 1

    dx = sx - x0
    dy = sy - y0

    def sample(px, py):

        inside = (
            valid
            & (px >= 0)
            & (px < src_w)
            & (py >= 0)
            & (py < src_h)
        )

        values = image[
            np.clip(py, 0, src_h - 1),
            np.clip(px, 0, src_w - 1)
        ].astype(np.float64)

        if image.ndim == 3:
            inside = inside[:, None]

        return values * inside

    Ia = sample(x0, y0)
    Ib = sample(x1, y0)
    Ic = sample(x0, y1)
    Id = sample(x1, y1)

    if image.ndim == 3:
        dx = dx[:, None]
        dy = dy[:, None]

    # Bilinear interpolation
    result = (
        Ia * (1 - dx) * (1 - dy)
        + Ib * dx * (1 - dy)
        + Ic * (1 - dx) * dy
        + Id * dx * dy
    )

    shape = (height, width) + image.shape[2:]

    result = result.reshape(shape)

    if np.issubdtype(image.dtype, np.integer):
        limits = np.iinfo(image.dtype)
        result = np.clip(
            np.rint(result), limits.min, limits.max
        )

    return result.astype(image.dtype)

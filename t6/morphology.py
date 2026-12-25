
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def morphology(image, kernel, operation):

    image = np.asarray(image)
    kernel = np.asarray(kernel, dtype=bool)

    if image.ndim != 2:
        raise ValueError("Expected grayscale image")

    kh, kw = kernel.shape

    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("Use odd kernel dimensions")

    if not kernel.any():
        raise ValueError("Empty kernel")

    ph, pw = kh // 2, kw // 2

    if operation == "erosion":
        border = image.max()
    elif operation == "dilation":
        border = image.min()
    else:
        raise ValueError("Unknown operation")

    padded = np.pad(
        image,
        ((ph, ph), (pw, pw)),
        mode="constant",
        constant_values=border
    )

    windows = sliding_window_view(
        padded, (kh, kw)
    )

    selected = windows[..., kernel]

    if operation == "erosion":
        return selected.min(axis=-1)

    return selected.max(axis=-1)


def erode(image, kernel):
    return morphology(image, kernel, "erosion")


def dilate(image, kernel):
    return morphology(image, kernel, "dilation")


def opening(image, kernel):
    return dilate(erode(image, kernel), kernel)


def closing(image, kernel):
    return erode(dilate(image, kernel), kernel)

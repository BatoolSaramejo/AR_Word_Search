
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def ncc(image, template):

    image = np.asarray(image, dtype=np.float64)
    template = np.asarray(template, dtype=np.float64)

    if image.shape != template.shape:
        raise ValueError("Shapes must match")

    image = image - image.mean()
    template = template - template.mean()

    numerator = np.sum(image * template)

    denominator = np.sqrt(
        np.sum(image ** 2)
        * np.sum(template ** 2)
    )

    if denominator < 1e-12:
        return 0.0

    return float(numerator / denominator)


def match_template(image, template):

    image = np.asarray(image, dtype=np.float64)
    template = np.asarray(template, dtype=np.float64)

    if image.ndim != 2 or template.ndim != 2:
        raise ValueError("Expected grayscale images")

    h, w = template.shape

    if h > image.shape[0] or w > image.shape[1]:
        raise ValueError("Template is too large")

    windows = sliding_window_view(image, (h, w))

    centered_template = template - template.mean()

    template_energy = np.sum(centered_template ** 2)

    centered_windows = windows - windows.mean(
        axis=(-2, -1), keepdims=True
    )

    numerator = np.sum(
        centered_windows * centered_template,
        axis=(-2, -1)
    )

    denominator = np.sqrt(
        np.sum(centered_windows ** 2, axis=(-2, -1))
        * template_energy
    )

    scores = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 1e-12
    )

    return np.clip(scores, -1, 1)

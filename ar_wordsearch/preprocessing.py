"""Owner: member 1. Noise / blur / lighting simulation, filters, PSNR, binarization."""
import cv2
import numpy as np

# name -> function(gray) -> gray. Parameters are constants so the report can quote them.
GAUSSIAN_KERNEL = 5
MEDIAN_KERNEL = 5
BILATERAL = dict(d=9, sigmaColor=50, sigmaSpace=50)

# Binarization constants, tuned for the 64 px cells of the warped grid.
ADAPTIVE_BLOCK = 51       # odd, a bit smaller than one cell
ADAPTIVE_C = 10
BACKGROUND_KERNEL = 21    # full-resolution size, must be wider than a letter stroke
BACKGROUND_SCALE = 0.25   # the background is smooth, so estimate it on a small copy
CLAHE_CLIP = 2.0
CLAHE_TILES = (8, 8)


def to_gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# ---------- simulating bad conditions (for experiments only) ----------

def add_gaussian_noise(gray, sigma=15, seed=0):
    rng = np.random.default_rng(seed)
    noisy = gray.astype(np.float32) + rng.normal(0, sigma, gray.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper(gray, amount=0.02, seed=0):
    """amount = fraction of pixels replaced (half black, half white)."""
    rng = np.random.default_rng(seed)
    out = gray.copy()
    chance = rng.random(gray.shape)
    out[chance < amount / 2] = 0
    out[chance > 1 - amount / 2] = 255
    return out


def motion_blur_kernel(length, angle):
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1
    rotation = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1)
    kernel = cv2.warpAffine(kernel, rotation, (length, length))
    return kernel / kernel.sum()


def add_motion_blur(gray, length=15, angle=0):
    return cv2.filter2D(gray, -1, motion_blur_kernel(length, angle))


# ---------- denoising filters ----------

def gaussian_filter(gray):
    return cv2.GaussianBlur(gray, (GAUSSIAN_KERNEL, GAUSSIAN_KERNEL), 0)


def median_filter(gray):
    return cv2.medianBlur(gray, MEDIAN_KERNEL)


def bilateral_filter(gray):
    return cv2.bilateralFilter(gray, **BILATERAL)


FILTERS = {"gaussian": gaussian_filter, "median": median_filter,
           "bilateral": bilateral_filter}


# ---------- quality measure ----------

def psnr(reference, other):
    """Peak signal-to-noise ratio in dB (higher = closer to the reference)."""
    mse = np.mean((reference.astype(np.float64) - other.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10(255.0 ** 2 / mse)


# ---------- simulating uneven lighting (for experiments only) ----------

def add_light_gradient(gray, dark=0.3):
    """Brightness falls linearly from 1.0 (left) to `dark` (right)."""
    ramp = np.linspace(1.0, dark, gray.shape[1], dtype=np.float32)[None, :]
    return np.clip(gray.astype(np.float32) * ramp, 0, 255).astype(np.uint8)


def add_shadow(gray, strength=0.65):
    """A soft dark blob (like a hand or a lamp shadow) over the right-center part."""
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    blob = np.exp(-(((xx - 0.65 * w) / (0.35 * w)) ** 2 + ((yy - 0.5 * h) / (0.45 * h)) ** 2))
    return np.clip(gray.astype(np.float32) * (1 - strength * blob), 0, 255).astype(np.uint8)


# ---------- binarization: ink = 255, background = 0 ----------

def threshold_otsu(gray):
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]


def threshold_adaptive(gray):
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, ADAPTIVE_BLOCK, ADAPTIVE_C)


def clahe(gray):
    return cv2.createCLAHE(CLAHE_CLIP, CLAHE_TILES).apply(gray)


def normalize_background(gray):
    """Divide by an estimate of the paper brightness: flat paper becomes ~255."""
    small = cv2.resize(gray, None, fx=BACKGROUND_SCALE, fy=BACKGROUND_SCALE,
                       interpolation=cv2.INTER_AREA)
    size = max(3, int(round(BACKGROUND_KERNEL * BACKGROUND_SCALE)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)   # removes dark letters
    background = cv2.GaussianBlur(background, (0, 0), BACKGROUND_KERNEL * BACKGROUND_SCALE)
    background = cv2.resize(background, (gray.shape[1], gray.shape[0]),
                            interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, np.maximum(background, 1), scale=255)


def threshold_clahe_otsu(gray):
    return threshold_otsu(clahe(gray))


def threshold_background_otsu(gray):
    return threshold_otsu(normalize_background(gray))


METHODS = {"otsu": threshold_otsu, "adaptive": threshold_adaptive,
           "clahe_otsu": threshold_clahe_otsu, "background_otsu": threshold_background_otsu}


def ink_f1(reference, result):
    """F1 score of the ink pixels (255) of `result` against `reference`."""
    ref, res = reference > 0, result > 0
    true_pos = np.count_nonzero(ref & res)
    denominator = np.count_nonzero(ref) + np.count_nonzero(res)
    return 1.0 if denominator == 0 else 2 * true_pos / denominator


def preprocess(image_bgr, method="background_otsu"):
    """BGR or gray image -> binary image, ink = 255, background = 0."""
    return METHODS[method](to_gray(image_bgr))

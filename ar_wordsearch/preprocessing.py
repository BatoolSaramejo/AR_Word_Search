"""Owner: member 1. Noise / blur simulation, denoising filters, PSNR."""
import cv2
import numpy as np

# name -> function(gray) -> gray. Parameters are constants so the report can quote them.
GAUSSIAN_KERNEL = 5
MEDIAN_KERNEL = 5
BILATERAL = dict(d=9, sigmaColor=50, sigmaSpace=50)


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


def preprocess(image_bgr):
    """Return a clean binary image: ink = 255, background = 0. (next stage)"""
    raise NotImplementedError

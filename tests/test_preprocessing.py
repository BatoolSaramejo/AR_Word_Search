import unittest

import cv2
import numpy as np

from ar_wordsearch.preprocessing import (FILTERS, add_gaussian_noise, add_motion_blur,
                                         add_salt_pepper, motion_blur_kernel, psnr)


def sample():
    image = np.full((120, 160), 200, np.uint8)
    cv2.putText(image, "AB", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 20, 6)
    return image


class PreprocessingTest(unittest.TestCase):
    def test_psnr_identical_and_matches_opencv(self):
        a = sample()
        self.assertEqual(psnr(a, a), float("inf"))
        noisy = add_gaussian_noise(a, 10)
        self.assertAlmostEqual(psnr(a, noisy), cv2.PSNR(a, noisy), places=4)

    def test_more_noise_lower_psnr(self):
        a = sample()
        self.assertGreater(psnr(a, add_gaussian_noise(a, 5)), psnr(a, add_gaussian_noise(a, 25)))

    def test_noise_is_reproducible(self):
        a = sample()
        np.testing.assert_array_equal(add_gaussian_noise(a, 10, seed=3), add_gaussian_noise(a, 10, seed=3))

    def test_salt_pepper_fraction(self):
        flat = np.full((200, 200), 128, np.uint8)
        changed = np.mean(add_salt_pepper(flat, 0.05) != 128)
        self.assertAlmostEqual(changed, 0.05, delta=0.01)

    def test_motion_kernel_sums_to_one_for_any_angle(self):
        for angle in (0, 30, 45, 90):
            self.assertAlmostEqual(float(motion_blur_kernel(15, angle).sum()), 1.0, places=4)

    def test_motion_blur_keeps_flat_image_and_blurs_edges(self):
        flat = np.full((60, 60), 90, np.uint8)
        np.testing.assert_array_equal(add_motion_blur(flat, 9, 0)[10:-10, 10:-10], flat[10:-10, 10:-10])
        a = sample()
        self.assertLess(psnr(a, add_motion_blur(a, 15, 0)), 40)

    def test_filters_keep_shape_and_type(self):
        a = sample()
        for name, fn in FILTERS.items():
            out = fn(a)
            self.assertEqual((out.shape, out.dtype), (a.shape, a.dtype), name)

    def test_median_beats_gaussian_on_salt_pepper(self):
        a = sample()
        noisy = add_salt_pepper(a, 0.05)
        self.assertGreater(psnr(a, FILTERS["median"](noisy)), psnr(a, FILTERS["gaussian"](noisy)))


if __name__ == "__main__":
    unittest.main()

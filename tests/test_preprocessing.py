import unittest

import cv2
import numpy as np

from ar_wordsearch.preprocessing import (FILTERS, METHODS, add_gaussian_noise, add_light_gradient,
                                         add_motion_blur, add_salt_pepper, add_shadow, ink_f1,
                                         motion_blur_kernel, preprocess, psnr, threshold_otsu)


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


class BinarizationTest(unittest.TestCase):
    def setUp(self):
        self.clean = sample()
        self.truth = (self.clean < 100).astype(np.uint8) * 255

    def test_output_is_binary_with_ink_white(self):
        for name, fn in METHODS.items():
            out = fn(self.clean)
            self.assertEqual(out.shape, self.clean.shape, name)
            self.assertTrue(set(np.unique(out)) <= {0, 255}, name)
            self.assertGreater(out[self.truth > 0].mean(), 200, name)   # letters are ink

    def test_clean_image_is_read_well(self):
        self.assertGreater(ink_f1(self.truth, preprocess(self.clean)), 0.9)

    def test_background_normalization_survives_light_gradient(self):
        dark = add_light_gradient(self.clean, 0.3)
        reference = threshold_otsu(self.clean)
        self.assertLess(ink_f1(reference, threshold_otsu(dark)), 0.6)       # Otsu fails
        self.assertGreater(ink_f1(reference, preprocess(dark)), 0.9)        # ours does not

    def test_survives_shadow(self):
        self.assertGreater(ink_f1(threshold_otsu(self.clean),
                                  preprocess(add_shadow(self.clean))), 0.9)

    def test_blank_paper_has_no_ink(self):
        blank = np.full((100, 100), 180, np.uint8)
        self.assertEqual(int(preprocess(blank).sum()), 0)

    def test_accepts_bgr(self):
        bgr = cv2.cvtColor(self.clean, cv2.COLOR_GRAY2BGR)
        np.testing.assert_array_equal(preprocess(bgr), preprocess(self.clean))

    def test_lighting_simulators(self):
        flat = np.full((50, 80), 200, np.uint8)
        gradient = add_light_gradient(flat, 0.3)
        self.assertEqual(gradient[0, 0], 200)
        self.assertAlmostEqual(gradient[0, -1] / 200, 0.3, delta=0.02)
        self.assertEqual(add_shadow(flat).shape, flat.shape)
        self.assertLess(add_shadow(flat).min(), 120)

    def test_ink_f1(self):
        a = np.array([[255, 255, 0, 0]], np.uint8)
        self.assertEqual(ink_f1(a, a), 1.0)
        self.assertEqual(ink_f1(a, np.array([[0, 0, 255, 255]], np.uint8)), 0.0)


if __name__ == "__main__":
    unittest.main()

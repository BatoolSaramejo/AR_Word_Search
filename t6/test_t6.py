
import unittest
import numpy as np

from .homography import (
    compute_homography,
    transform_points,
    homography_ransac
)

from .inverse_warping import inverse_warp
from .template_matching import ncc, match_template
from .morphology import erode, dilate, opening, closing
from .components import connected_components


class TestHomography(unittest.TestCase):

    def test_identity(self):

        src = np.array([
            [0, 0], [10, 0],
            [10, 10], [0, 10]
        ])

        H = compute_homography(src, src)

        np.testing.assert_allclose(
            H, np.eye(3), atol=1e-8
        )

    def test_translation(self):

        src = np.array([
            [0, 0], [10, 0],
            [10, 10], [0, 10]
        ])

        dst = src + [5, 3]

        H = compute_homography(src, dst)

        np.testing.assert_allclose(
            transform_points(src, H),
            dst, atol=1e-8
        )

    def test_degenerate_points(self):

        src = np.array([
            [0, 0], [1, 1],
            [2, 2], [3, 3]
        ])

        with self.assertRaises(ValueError):
            compute_homography(src, src)

    def test_ransac(self):

        rng = np.random.default_rng(42)

        src = rng.uniform(0, 100, (30, 2))
        dst = src + [10, 20]

        dst[:6] += 100

        H, inliers = homography_ransac(
            src, dst, threshold=1.0
        )

        self.assertEqual(inliers.sum(), 24)
        self.assertFalse(inliers[:6].any())
        self.assertTrue(inliers[6:].all())


class TestInverseWarp(unittest.TestCase):

    def test_identity(self):

        image = np.arange(
            25, dtype=np.uint8
        ).reshape(5, 5)

        result = inverse_warp(
            image, np.eye(3), (5, 5)
        )

        np.testing.assert_array_equal(
            result, image
        )

    def test_bilinear(self):

        image = np.array([
            [0, 100],
            [100, 200]
        ], dtype=np.uint8)

        H = np.array([
            [1, 0, -0.5],
            [0, 1, -0.5],
            [0, 0, 1]
        ])

        result = inverse_warp(image, H, (1, 1))

        self.assertEqual(result[0, 0], 100)


class TestNCC(unittest.TestCase):

    def test_identical(self):

        image = np.array([
            [10, 20],
            [30, 40]
        ])

        self.assertAlmostEqual(
            ncc(image, image), 1.0
        )

    def test_brightness(self):

        image = np.array([
            [10, 20],
            [30, 40]
        ])

        changed = image * 2 + 30

        self.assertAlmostEqual(
            ncc(image, changed), 1.0
        )

    def test_location(self):

        rng = np.random.default_rng(42)

        image = rng.integers(
            0, 256, (20, 20)
        )

        template = image[5:10, 7:12]

        scores = match_template(
            image, template
        )

        location = np.unravel_index(
            scores.argmax(), scores.shape
        )

        self.assertEqual(location, (5, 7))


class TestMorphology(unittest.TestCase):

    def setUp(self):

        self.image = np.zeros(
            (7, 7), dtype=np.uint8
        )

        self.image[2:5, 2:5] = 255

        self.kernel = np.ones(
            (3, 3), dtype=np.uint8
        )

    def test_erosion(self):

        result = erode(
            self.image, self.kernel
        )

        self.assertEqual(
            np.count_nonzero(result), 1
        )

    def test_dilation(self):

        result = dilate(
            self.image, self.kernel
        )

        self.assertEqual(
            np.count_nonzero(result), 25
        )

    def test_opening(self):

        image = self.image.copy()
        image[0, 0] = 255

        result = opening(image, self.kernel)

        np.testing.assert_array_equal(
            result, self.image
        )

    def test_closing(self):

        image = self.image.copy()
        image[3, 3] = 0

        result = closing(image, self.kernel)

        np.testing.assert_array_equal(
            result, self.image
        )


class TestComponents(unittest.TestCase):

    def test_connectivity(self):

        image = np.array([
            [255, 0],
            [0, 255]
        ], dtype=np.uint8)

        count4, _ = connected_components(
            image, connectivity=4
        )

        count8, _ = connected_components(
            image, connectivity=8
        )

        self.assertEqual(count4, 3)
        self.assertEqual(count8, 2)

    def test_empty(self):

        image = np.zeros(
            (5, 5), dtype=np.uint8
        )

        count, labels = connected_components(image)

        self.assertEqual(count, 1)
        self.assertFalse(labels.any())


if __name__ == "__main__":
    unittest.main()

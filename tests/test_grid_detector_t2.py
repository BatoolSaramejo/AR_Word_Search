"""Additional independent tests; does not replace the team's existing tests."""
import unittest
import cv2
import numpy as np
from ar_wordsearch.contracts import Frame, CELL_SIZE
from ar_wordsearch.grid_detector import detect_grid, order_corners, cell_center_in_frame
from ar_wordsearch.mocks import mock_frame, mock_grid


def frame(image):
    return Frame(image, cv2.resize(image, None, fx=.5, fy=.5,
                                   interpolation=cv2.INTER_AREA), .5, 0)


class GridDetectorT2Tests(unittest.TestCase):
    def test_order(self):
        expected = np.float32([[10, 10], [80, 20], [70, 90], [5, 80]])
        np.testing.assert_array_equal(order_corners(expected[[2, 0, 3, 1]]), expected)

    def test_dynamic_sizes(self):
        for rows, cols in [(8, 8), (12, 12), (16, 16), (8, 12)]:
            with self.subTest(rows=rows, cols=cols):
                grid = detect_grid(frame(mock_frame(rows, cols)))
                self.assertIsNotNone(grid)
                self.assertEqual((grid.rows, grid.cols), (rows, cols))
                self.assertEqual(grid.warp.shape, (rows*CELL_SIZE, cols*CELL_SIZE, 3))
                self.assertLess(float(np.max(np.linalg.norm(grid.corners - mock_grid(rows, cols).corners, axis=1))), 6)

    def test_geometry(self):
        grid = detect_grid(frame(mock_frame()))
        self.assertIsNotNone(grid)
        np.testing.assert_allclose(grid.H @ grid.H_inv, np.eye(3), atol=1e-8)
        p = np.float32([[cell_center_in_frame(grid, 3, 4)]])
        q = cv2.perspectiveTransform(p, grid.H)[0, 0]
        np.testing.assert_allclose(q, grid.cell_center(3, 4), atol=1e-3)
        self.assertEqual(len(grid.neighbors(0, 0)), 3)
        self.assertEqual(len(grid.neighbors(0, 4)), 5)
        self.assertEqual(len(grid.neighbors(3, 4)), 8)

    def test_rotation(self):
        image = mock_frame(8, 12)
        for angle in (30, 45, 90, 135, 180, 270):
            with self.subTest(angle=angle):
                transform = cv2.getRotationMatrix2D((640, 360), angle, .8)
                rotated = cv2.warpAffine(image, transform, (1280, 720), borderValue=(90, 90, 90))
                grid = detect_grid(frame(rotated))
                self.assertIsNotNone(grid)
                self.assertEqual(sorted((grid.rows, grid.cols)), [8, 12])

    def test_reject_blank(self):
        self.assertIsNone(detect_grid(frame(np.full((720, 1280, 3), 255, np.uint8))))

    def test_reject_text(self):
        image = np.full((720, 1280, 3), 255, np.uint8)
        cv2.rectangle(image, (100, 60), (1100, 650), (0, 0, 0), 4)
        for i in range(12):
            cv2.putText(image, 'Ordinary text on a page, not a puzzle.', (150, 100+i*45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        self.assertIsNone(detect_grid(frame(image)))


if __name__ == '__main__':
    unittest.main()

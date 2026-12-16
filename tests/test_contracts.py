import unittest

import cv2
import numpy as np

from ar_wordsearch import mocks
from ar_wordsearch.contracts import CELL_SIZE, State

SIZES = [(8, 8), (12, 12), (16, 16), (8, 14)]


class MocksTest(unittest.TestCase):
    def test_grid_geometry(self):
        for rows, cols in SIZES:
            g = mocks.mock_grid(rows, cols)
            self.assertEqual(g.warp.shape, (rows * CELL_SIZE, cols * CELL_SIZE, 3))
            flat = cv2.perspectiveTransform(g.corners[None], g.H)[0]
            w, h = cols * CELL_SIZE, rows * CELL_SIZE
            np.testing.assert_allclose(flat, [[0, 0], [w, 0], [w, h], [0, h]], atol=0.01)
            np.testing.assert_allclose(g.H @ g.H_inv, np.eye(3), atol=1e-6)

    def test_matches_agree_with_board(self):
        board = mocks.mock_board()
        for m in mocks.mock_matches():
            for cells in [m.cells] + m.other_cells:
                for (r, c), ch in zip(cells, m.word):
                    self.assertIn(ch, [x for x, _ in board[r][c].candidates])

    def test_every_track_state(self):
        for state in State:
            t = mocks.mock_track(state, occluded_cells=[(1, 2)])
            self.assertEqual(t.H_inv is None, state in (State.SEARCH, State.LOST))
            self.assertEqual(t.occluded.sum(), 1)


if __name__ == "__main__":
    unittest.main()

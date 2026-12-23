import unittest
from pathlib import Path

import numpy as np

from ar_wordsearch.contracts import State
from ar_wordsearch.grid_detector import detect_grid
from ar_wordsearch.tracker import MAX_REPROJ_ERROR, Tracker, cell_ncc
from tools.synth_scene import Scene, blend_pose, pose, to_frame

SHEET = Path(__file__).resolve().parents[1] / "data" / "examples" / "sheets" / "grid_8x8_a.png"
A = pose(cx=520, cy=340, size=0.72)


@unittest.skipUnless(SHEET.exists(), "test sheet missing")
class TrackerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Scene(SHEET)

    def start(self, p=A, **kw):
        image, _ = self.scene.render(p, noise=2, rng=np.random.default_rng(0), **kw)
        frame = to_frame(image, 0)
        grid = detect_grid(frame)
        self.assertIsNotNone(grid)
        tracker = Tracker()
        tracker.start(frame, grid)
        return tracker

    def corner_error(self, tracker, p):
        return float(np.mean(np.linalg.norm(tracker.corners() - self.scene.corners(p), axis=1)))

    def test_follows_a_moving_sheet(self):
        tracker = self.start()
        target = pose(cx=700, cy=380, size=0.85, angle=35, tilt_x=0.4)
        for i in range(1, 41):
            p = blend_pose(A, target, i / 40)
            image, _ = self.scene.render(p, noise=2, rng=np.random.default_rng(i))
            result = tracker.update(to_frame(image, i))
            self.assertIs(result.state, State.TRACK)
            self.assertFalse(result.full_detect_used)
        self.assertLess(self.corner_error(tracker, target), 4.0)
        self.assertLess(result.reprojection_error, MAX_REPROJ_ERROR)

    def test_result_follows_the_contract(self):
        tracker = self.start()
        image, _ = self.scene.render(A, noise=2, rng=np.random.default_rng(1))
        result = tracker.update(to_frame(image, 1))
        self.assertEqual(result.H_inv.shape, (3, 3))
        self.assertEqual(result.occluded.shape, (8, 8))
        self.assertEqual(result.occluded.dtype, bool)
        # H_inv maps the warp corner (0, 0) onto the real top-left corner, in FULL frame pixels
        top_left = result.H_inv @ np.array([0, 0, 1.0])
        top_left = top_left[:2] / top_left[2]
        self.assertLess(np.linalg.norm(top_left - self.scene.corners(A)[0]), 2.0)

    def test_covered_cells_are_found(self):
        cover = (8, 8, 2, 6, 4, 8)                     # 16 cells = 25 %
        tracker = self.start()
        for i in range(1, 25):
            image, _ = self.scene.render(A, noise=2, cover=cover, rng=np.random.default_rng(i))
            result = tracker.update(to_frame(image, i))
        truth = np.zeros((8, 8), bool)
        truth[2:6, 4:8] = True
        self.assertIs(result.state, State.TRACK)
        self.assertGreaterEqual((truth & result.occluded).sum(), 15)       # at least 15 of 16
        self.assertLessEqual((~truth & result.occluded).sum(), 2)

    def test_uncovered_again_clears_the_mask(self):
        cover = (8, 8, 2, 6, 4, 8)
        tracker = self.start()
        for i in range(1, 15):
            image, _ = self.scene.render(A, cover=cover, rng=np.random.default_rng(i))
            tracker.update(to_frame(image, i))
        for i in range(15, 30):
            image, _ = self.scene.render(A, rng=np.random.default_rng(i))
            result = tracker.update(to_frame(image, i))
        self.assertLessEqual(result.occluded.sum(), 1)

    def test_darker_light_does_not_look_like_a_hand(self):
        tracker = self.start()
        for i in range(1, 40):                         # the light fades over a second or so
            fade = min(1.0, i / 20)
            image, _ = self.scene.render(A, light=1 - 0.5 * fade, gradient=0.8 * fade, noise=2,
                                         rng=np.random.default_rng(i))
            result = tracker.update(to_frame(image, i))
        self.assertIs(result.state, State.TRACK)
        self.assertLessEqual(result.occluded.sum(), 2)

    def test_lost_when_the_sheet_disappears(self):
        tracker = self.start()
        states = []
        for i in range(1, 15):
            image, _ = self.scene.render(pose(cx=-6000), rng=np.random.default_rng(i))
            states.append(tracker.update(to_frame(image, i)))
        self.assertIs(states[-1].state, State.LOST)
        self.assertIsNone(states[-1].H_inv)
        self.assertEqual(states[-1].reprojection_error, float("inf"))
        self.assertFalse(tracker.active)

    def test_still_sheet_is_stable_and_moving_sheet_is_not(self):
        tracker = self.start()
        image, _ = self.scene.render(A, rng=np.random.default_rng(1))
        tracker.update(to_frame(image, 1))
        self.assertTrue(tracker.stable)
        p = pose(cx=560, cy=340, size=0.72, angle=6)
        image, _ = self.scene.render(p, rng=np.random.default_rng(2))
        tracker.update(to_frame(image, 2))
        self.assertFalse(tracker.stable)

    def test_reset_empties_the_tracker(self):
        tracker = self.start()
        tracker.reset()
        self.assertFalse(tracker.active)
        self.assertIsNone(tracker.H_inv)
        self.assertIs(tracker.update(to_frame(self.scene.table, 1)).state, State.LOST)


class CellNccTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.ref = (rng.random((4 * 16, 5 * 16)) * 255).astype(np.uint8)

    def test_same_image_is_one(self):
        self.assertTrue((cell_ncc(self.ref, self.ref, 4, 5) > 0.99).all())

    def test_gain_and_offset_do_not_matter(self):
        darker = (self.ref * 0.5 + 10).astype(np.uint8)
        self.assertTrue((cell_ncc(self.ref, darker, 4, 5) > 0.97).all())

    def test_flat_or_unrelated_cell_is_low(self):
        other = self.ref.copy()
        other[:16, :16] = 128                              # flat patch, like a hand
        other[16:32, 16:32] = np.random.default_rng(5).random((16, 16)) * 255
        ncc = cell_ncc(self.ref, other, 4, 5)
        self.assertLess(ncc[0, 0], 0.1)
        self.assertLess(ncc[1, 1], 0.4)
        self.assertGreater(ncc[3, 4], 0.99)


if __name__ == "__main__":
    unittest.main()

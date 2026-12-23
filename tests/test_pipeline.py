import unittest
from pathlib import Path

import numpy as np

from ar_wordsearch.contracts import CellReading, State, Status
from ar_wordsearch.pipeline import Pipeline, Votes
from ar_wordsearch.word_search import board_letters, load_words
from tools.synth_scene import Scene, pose, to_frame

ROOT = Path(__file__).resolve().parents[1]
SHEETS = ROOT / "data" / "examples" / "sheets"
EXAMPLES = ROOT / "data" / "examples"
SHEET = SHEETS / "grid_8x8_a.png"
A = pose(cx=520, cy=340, size=0.72)
HAVE_DATA = SHEET.exists() and (EXAMPLES / "grid_8x8_a_grid.txt").exists()


def fake_reader(warp, rows, cols):
    """Instant 'reader' that always sees the letter A. Enough to test the state machine."""
    return [[CellReading([("A", 0.9), ("B", 0.05)]) for _ in range(cols)] for _ in range(rows)]


def truth(name):
    with open(EXAMPLES / f"{name}_grid.txt") as f:
        return [l.strip() for l in f if l.strip()]


def feed(pipe, scene, p, n, start=0, **kw):
    out = []
    for i in range(start, start + n):
        image, _ = scene.render(p, noise=2, rng=np.random.default_rng(i), **kw)
        out.append(pipe.process(to_frame(image, i)))
    return out


class VotesTests(unittest.TestCase):
    def cell(self, *pairs):
        return CellReading(list(pairs))

    def test_best_mean_score_wins(self):
        votes = Votes(1, 1)
        votes.add([[self.cell(("O", 0.6), ("Q", 0.5))]])
        votes.add([[self.cell(("Q", 0.9), ("O", 0.1))]])
        votes.add([[self.cell(("Q", 0.8), ("O", 0.2))]])
        self.assertEqual(votes.board()[0][0].letter, "Q")
        self.assertEqual(votes.passes, 3)

    def test_covered_cells_get_no_vote(self):
        votes = Votes(1, 2)
        skip = np.array([[False, True]])
        votes.add([[self.cell(("A", 0.9)), self.cell(("Z", 0.9))]], skip)
        self.assertEqual(votes.counts.tolist(), [[1, 0]])
        self.assertEqual(votes.board()[0][1].candidates, [])

    def test_agreement(self):
        votes = Votes(1, 2)
        votes.add([[self.cell(("A", 0.9)), self.cell(("B", 0.9))]])
        same = [[self.cell(("A", 0.8)), self.cell(("B", 0.7))]]
        other = [[self.cell(("A", 0.8)), self.cell(("C", 0.7))]]
        self.assertEqual(votes.agreement(same), 1.0)
        self.assertEqual(votes.agreement(other), 0.5)


class OrientationTests(unittest.TestCase):
    def test_found_words_beat_higher_confidence(self):
        # Each quadrant has its own gray level, so the fake reader knows the rotation.
        warp = np.zeros((8 * 64, 8 * 64, 3), np.uint8)
        warp[:256, :256], warp[:256, 256:] = 10, 20
        warp[256:, :256], warp[256:, 256:] = 30, 40

        def reader(image, rows, cols):
            upside_down = image[0, 0, 0] == 40          # rotation 2
            letter, score = ("A", 0.70) if upside_down else ("B", 0.99)
            return [[CellReading([(letter, score)]) for _ in range(cols)] for _ in range(rows)]

        pipe = Pipeline(["AAA"], reader=reader, async_read=False)
        rot, board = pipe._read_job(warp, None)
        self.assertEqual(rot, 2)
        self.assertEqual(board[0][0].letter, "A")


@unittest.skipUnless(HAVE_DATA, "test sheet missing")
class StateMachineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Scene(SHEET)
        cls.words = load_words(EXAMPLES / "grid_8x8_a_words.txt")

    def pipe(self, reader=fake_reader):
        return Pipeline(self.words, reader=reader, async_read=False)

    def test_blank_table_stays_in_search(self):
        pipe = self.pipe()
        for grid, track, matches in feed(pipe, self.scene, pose(cx=-6000), 10):
            self.assertIs(track.state, State.SEARCH)
            self.assertIsNone(grid)
            self.assertIsNone(track.H_inv)
            self.assertEqual(matches, [])
            self.assertTrue(track.full_detect_used)

    def test_states_come_in_order(self):
        pipe = self.pipe()
        order = []
        for _, track, _ in feed(pipe, self.scene, A, 20):
            if not order or order[-1] != track.state:
                order.append(track.state)
        self.assertEqual(order, [State.LOCK, State.READ, State.TRACK])

    def test_output_follows_the_contract(self):
        pipe = self.pipe()
        grid, track, matches = feed(pipe, self.scene, A, 20)[-1]
        self.assertEqual((grid.rows, grid.cols), (8, 8))
        self.assertEqual(grid.warp.shape, (8 * 64, 8 * 64, 3))
        self.assertEqual(track.occluded.shape, (8, 8))
        self.assertEqual([m.word for m in matches], self.words)
        self.assertTrue(all(m.status is Status.NOT_FOUND for m in matches))   # all-A board

    def test_full_detection_is_rare_on_a_still_sheet(self):
        pipe = self.pipe()
        feed(pipe, self.scene, A, 100)
        self.assertLessEqual(pipe.full_detect_ratio, 0.20)
        self.assertLessEqual(pipe.stats["full_detects"], 5)

    def test_search_runs_again_only_when_letters_change(self):
        pipe = self.pipe()
        feed(pipe, self.scene, A, 80)
        self.assertEqual(pipe.votes.passes, 3)             # three passes voted together
        self.assertEqual(pipe.stats["searches"], 1)        # ...but the same letters: one search

    def test_covering_cells_does_not_lose_the_sheet(self):
        pipe = self.pipe()
        feed(pipe, self.scene, A, 25)
        out = feed(pipe, self.scene, A, 30, start=25, cover=(8, 8, 2, 6, 4, 8))
        self.assertTrue(all(t.state is State.TRACK for _, t, _ in out))
        self.assertEqual(int(out[-1][1].occluded.sum()), 16)

    def test_sheet_leaves_then_returns(self):
        pipe = self.pipe()
        feed(pipe, self.scene, A, 25)
        out = feed(pipe, self.scene, pose(cx=-6000), 8, start=25)
        states = [t.state for _, t, _ in out]
        self.assertIn(State.LOST, states)
        self.assertIs(states[-1], State.SEARCH)
        self.assertEqual(out[-1][2], [])
        out = feed(pipe, self.scene, pose(cx=700, cy=380, size=0.8, angle=20), 25, start=33)
        self.assertIs(out[-1][1].state, State.TRACK)

    def test_reset_goes_back_to_search(self):
        pipe = self.pipe()
        feed(pipe, self.scene, A, 20)
        pipe.reset()
        self.assertIs(pipe.state, State.SEARCH)
        self.assertEqual(pipe.stats["frames"], 0)
        grid, track, matches = feed(pipe, self.scene, A, 1, start=100)[0]
        self.assertIs(track.state, State.LOCK)
        self.assertEqual(matches, [])

    def test_small_cells_are_tracked_but_not_read(self):
        pipe = self.pipe()
        out = feed(pipe, self.scene, pose(cx=520, cy=340, size=0.34), 30)  # cell about 17 px
        states = {t.state for _, t, _ in out}
        self.assertIn(State.LOCK, states)                  # the sheet is found and followed...
        self.assertNotIn(State.READ, states)               # ...but never read: too small
        self.assertNotIn(State.TRACK, states)
        self.assertEqual(pipe.stats["reads"], 0)


@unittest.skipUnless(HAVE_DATA, "test sheet missing")
class RealReaderTests(unittest.TestCase):
    """Slow (a few seconds each): the real letter reader on the fake camera."""

    @classmethod
    def setUpClass(cls):
        try:
            from ar_wordsearch import letter_reader   # noqa: F401
        except ImportError as error:
            raise unittest.SkipTest(f"letter_reader cannot be imported: {error}")
        cls.scene = Scene(SHEET)
        cls.words = load_words(EXAMPLES / "grid_8x8_a_words.txt")
        cls.truth = truth("grid_8x8_a")

    def run_sheet(self, p, frames=20, **kw):
        pipe = Pipeline(self.words, async_read=False)
        out = feed(pipe, self.scene, p, frames, **kw)
        return pipe, out

    def letters_correct(self, pipe):
        got = board_letters(pipe.votes.board())
        return sum(a == b for t, g in zip(self.truth, got) for a, b in zip(t, g))

    def test_reads_the_sheet_and_finds_the_words(self):
        pipe, out = self.run_sheet(A)
        self.assertIs(out[-1][1].state, State.TRACK)
        self.assertGreaterEqual(self.letters_correct(pipe), 60)
        status = {m.word: m.status for m in out[-1][2]}
        self.assertIs(status["MOON"], Status.NOT_FOUND)
        self.assertEqual(sum(s is Status.FOUND for s in status.values()), 6)

    def test_paper_turned_by_any_quarter_turn_is_read_upright(self):
        for angle in (90, 180, 270):
            with self.subTest(angle=angle):
                pipe, out = self.run_sheet(pose(cx=520, cy=340, size=0.72, angle=angle))
                self.assertGreaterEqual(self.letters_correct(pipe), 60)
                self.assertEqual(sum(m.status is Status.FOUND for m in out[-1][2]), 6)

    def test_overlay_corners_match_the_real_corners(self):
        import cv2
        pipe, out = self.run_sheet(pose(cx=560, cy=350, size=0.8, angle=90, tilt_x=0.3))
        grid, track, _ = out[-1]
        w, h = grid.cols * 64, grid.rows * 64
        corners = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(1, 4, 2),
                                           track.H_inv).reshape(4, 2)
        real = self.scene.corners(pose(cx=560, cy=350, size=0.8, angle=90, tilt_x=0.3))
        self.assertLess(np.mean(np.linalg.norm(corners - real, axis=1)), 2.0)

    def test_a_different_paper_in_the_same_place_is_noticed(self):
        other = Scene(SHEETS / "grid_8x8_b.png", seed=3)
        pipe = Pipeline(self.words, async_read=False)
        feed(pipe, self.scene, A, 30)
        before = board_letters(pipe.votes.board())
        feed(pipe, other, A, 60, start=30)
        self.assertNotEqual(board_letters(pipe.votes.board()), before)
        truth_b = truth("grid_8x8_b")
        got = board_letters(pipe.votes.board())
        same = sum(a == b for t, g in zip(truth_b, got) for a, b in zip(t, g))
        self.assertGreaterEqual(same, 60)


if __name__ == "__main__":
    unittest.main()

import unittest
from pathlib import Path

from ar_wordsearch import mocks
from ar_wordsearch.contracts import CellReading, Status
from ar_wordsearch.word_search import load_words, search

EXAMPLES = Path(__file__).resolve().parent.parent / "data" / "examples"


def board_from_text(lines):
    return [[CellReading([(ch, 1.0)]) for ch in line] for line in lines]


class ExactSearchTest(unittest.TestCase):
    def test_mock_board_matches_expected(self):
        results = {m.word: m for m in search(mocks.mock_board(), mocks.WORDS)}
        for expected in mocks.mock_matches():
            got = results[expected.word]
            self.assertEqual(got.status, expected.status, expected.word)
            if expected.status == Status.NOT_FOUND:
                self.assertEqual(got.cells, [])
                continue
            self.assertEqual({frozenset(c) for c in [got.cells] + got.other_cells},
                             {frozenset(c) for c in [expected.cells] + expected.other_cells},
                             expected.word)

    def test_exact_only_mode(self):
        results = {m.word: m for m in search(mocks.mock_board(), mocks.WORDS, tolerance=0)}
        self.assertEqual(results["BOAT"].status, Status.NOT_FOUND)
        self.assertEqual(results["CAT"].status, Status.FOUND)

    def test_all_eight_directions(self):
        board = board_from_text(["ABC", "DEF", "GHI"])
        for word, start in [("ABC", (0, 0)), ("CBA", (0, 2)), ("ADG", (0, 0)), ("GDA", (2, 0)),
                            ("AEI", (0, 0)), ("IEA", (2, 2)), ("CEG", (0, 2)), ("GEC", (2, 0))]:
            m = search(board, [word])[0]
            self.assertEqual(m.status, Status.FOUND, word)
            self.assertEqual(m.cells[0], start, word)

    def test_palindrome_is_one_occurrence(self):
        m = search(board_from_text(["LEVEL"]), ["LEVEL"])[0]
        self.assertEqual(m.status, Status.FOUND)
        self.assertEqual(m.other_cells, [])

    def test_crossing_words_share_a_cell(self):
        board = board_from_text(["CAT", "XOX", "XWX"])
        a, b = search(board, ["CAT", "AOW"])
        self.assertEqual((a.status, b.status), (Status.FOUND, Status.FOUND))
        self.assertIn((0, 1), set(a.cells) & set(b.cells))

    def test_word_longer_than_board_and_missing(self):
        board = board_from_text(["AB", "CD"])
        self.assertEqual(search(board, ["ABCDE", "ZZ"])[0].status, Status.NOT_FOUND)
        self.assertEqual(search(board, ["ABCDE", "ZZ"])[1].status, Status.NOT_FOUND)

    def test_real_sheet_example_1(self):
        lines = (EXAMPLES / "example_1_grid.txt").read_text().split()
        words = load_words(EXAMPLES / "words.txt")
        for m in search(board_from_text(lines), words):
            # ROBOT is not highlighted in example_1_solution.png: it is not in the grid
            want = Status.NOT_FOUND if m.word == "ROBOT" else Status.FOUND
            self.assertEqual(m.status, want, m.word)



def cell(top, conf, *others):
    return CellReading([(top, conf)] + list(others))


class TolerantSearchTest(unittest.TestCase):
    def row(self, *cells):
        return [list(cells)]

    def test_ambiguous_cell_is_replaced(self):
        board = self.row(cell("C", 0.9), cell("X", 0.4, ("A", 0.39)), cell("T", 0.9))
        m = search(board, ["CAT"])[0]
        self.assertEqual(m.status, Status.UNCERTAIN)
        self.assertEqual(m.cells, [(0, 0), (0, 1), (0, 2)])

    def test_clear_cell_is_never_replaced(self):
        board = self.row(cell("C", 0.9), cell("X", 0.95, ("A", 0.3)), cell("T", 0.9))
        self.assertEqual(search(board, ["CAT"])[0].status, Status.NOT_FOUND)

    def test_high_score_but_almost_tied_cell_is_replaced(self):
        board = self.row(cell("C", 0.9), cell("O", 0.85, ("G", 0.84)), cell("T", 0.9))
        self.assertEqual(search(board, ["CGT"])[0].status, Status.UNCERTAIN)

    def test_candidate_must_be_in_the_cell(self):
        board = self.row(cell("C", 0.9), cell("X", 0.3, ("B", 0.2)), cell("T", 0.9))
        self.assertEqual(search(board, ["CAT"])[0].status, Status.NOT_FOUND)

    def test_limit_on_replacements(self):
        def weak(wrong, right):
            return cell(wrong, 0.4, (right, 0.39))
        word = "CAMERA"
        two = self.row(cell("C", .9), weak("X", "A"), cell("M", .9), cell("E", .9),
                       weak("Y", "R"), cell("A", .9))
        three = self.row(cell("C", .9), weak("X", "A"), weak("Z", "M"), cell("E", .9),
                         weak("Y", "R"), cell("A", .9))
        self.assertEqual(search(two, [word])[0].status, Status.UNCERTAIN)
        self.assertEqual(search(three, [word])[0].status, Status.NOT_FOUND)

    def test_short_word_allows_one_replacement_at_most(self):
        board = self.row(cell("X", .4, ("C", .3)), cell("Y", .4, ("A", .3)), cell("T", .9))
        self.assertEqual(search(board, ["CAT"])[0].status, Status.NOT_FOUND)

    def test_exact_match_wins(self):
        board = self.row(cell("C", .9), cell("A", .9), cell("T", .9))
        self.assertEqual(search(board, ["CAT"])[0].status, Status.FOUND)

    def test_exact_occurrence_beats_replaced_one(self):
        board = [[cell("C", .9), cell("X", .4, ("A", .35)), cell("T", .9)],
                 [cell("C", .9), cell("A", .55), cell("T", .9)]]
        m = search(board, ["CAT"])[0]
        self.assertEqual(m.status, Status.FOUND)    # row 1 is an exact match


if __name__ == "__main__":
    unittest.main()

import unittest

from ar_wordsearch import mocks
from ar_wordsearch.word_search import search


class WordSearchTest(unittest.TestCase):
    def setUp(self):
        try:
            self.results = {m.word: m for m in search(mocks.mock_board(), mocks.WORDS)}
        except NotImplementedError:
            self.skipTest("search() not implemented yet")

    def test_status_and_cells(self):
        for expected in mocks.mock_matches():
            got = self.results[expected.word]
            self.assertEqual(got.status, expected.status, expected.word)
            if not expected.cells:
                self.assertEqual(got.cells, [])
                continue
            found = [got.cells] + got.other_cells
            wanted = [expected.cells] + expected.other_cells
            # as sets: a palindrome may be reported from either end
            self.assertEqual({frozenset(c) for c in found},
                             {frozenset(c) for c in wanted}, expected.word)


if __name__ == "__main__":
    unittest.main()

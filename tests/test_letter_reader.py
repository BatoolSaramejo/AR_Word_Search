import unittest

import numpy as np

from ar_wordsearch.contracts import CELL_SIZE
from ar_wordsearch.letter_reader import build_confusion_matrix, generate_templates, read_board
from tools.confusion_matrix import labelled_sheets


class LetterReaderTests(unittest.TestCase):
    def test_templates_cover_the_alphabet_with_several_fonts(self):
        templates = generate_templates()
        self.assertEqual(len(templates), 26)
        self.assertTrue(all(len(shapes) >= 4 for shapes in templates.values()))

    def test_blank_cells_have_no_letter(self):
        warp = np.full((2 * CELL_SIZE, 2 * CELL_SIZE, 3), 255, np.uint8)
        board = read_board(warp, 2, 2)
        self.assertTrue(all(cell.letter == "?" for row in board for cell in row))

    def test_wrong_size_is_rejected(self):
        with self.assertRaises(ValueError):
            read_board(np.zeros((10, 10, 3), np.uint8), 2, 2)

    def test_confusion_matrix_counts(self):
        matrix = build_confusion_matrix("AAB", "ABB")
        self.assertEqual((matrix[0, 0], matrix[0, 1], matrix[1, 1]), (1, 1, 1))

    def test_labelled_sheets_exist(self):
        self.assertGreaterEqual(len(list(labelled_sheets())), 5)


if __name__ == "__main__":
    unittest.main()

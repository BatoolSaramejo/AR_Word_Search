"""Solve a typed grid: python -m tools.solve_grid data/examples/example_1_grid.txt data/examples/words.txt"""
import sys

from ar_wordsearch.contracts import CellReading
from ar_wordsearch.word_search import DIRECTION_NAMES, load_words, search


def main():
    grid_path, words_path = sys.argv[1], sys.argv[2]
    with open(grid_path, encoding="ascii") as f:
        lines = [line.strip().upper() for line in f if line.strip()]
    board = [[CellReading([(ch, 1.0)]) for ch in line] for line in lines]
    print(f"grid: {len(board)} x {len(board[0])}")
    for m in search(board, load_words(words_path)):
        if m.cells:
            print(f"{m.word:8} {m.status.name:9} start (row, col) = {m.cells[0]}, "
                  f"direction = {DIRECTION_NAMES[m.direction]}, extra occurrences: {len(m.other_cells)}")
        else:
            print(f"{m.word:8} NOT FOUND")


if __name__ == "__main__":
    main()

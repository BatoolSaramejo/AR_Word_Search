"""Fake data so every member can work before the others finish.

mock_board()   -> input for word search (the real search() must solve it)
mock_matches() -> ready results, only for testing the renderer
"""
import cv2
import numpy as np

from .contracts import (CELL_SIZE, CellReading, GridResult, State, Status,
                        TrackResult, WordMatch)

# Filler letters appear in no test word, so there are no accidental matches.
FILLER = "QXZJKWFHMP"
WORDS = ["CAT", "SUN", "DOG", "BIRD", "LEVEL", "BOAT", "MOON"]

# word -> (start cell, direction)
PLACED = [("CAT", (0, 0), (0, 1)),
          ("SUN", (0, 7), (1, 0)),
          ("DOG", (2, 0), (1, 1)),
          ("BIRD", (5, 6), (0, -1)),   # reversed
          ("LEVEL", (6, 0), (0, 1)),   # palindrome
          ("BOAT", (3, 3), (0, 1)),    # found only by tolerant search
          ("CAT", (7, 5), (0, 1))]     # repeated word


def _cells(word, start, step):
    return [(start[0] + i * step[0], start[1] + i * step[1]) for i in range(len(word))]


def mock_board(rows=8, cols=8):
    """Board of CellReading, 8x8 up to 16x16, with Top-3 candidates."""
    if rows < 8 or cols < 8:
        raise ValueError("mock board needs at least 8x8")
    letters = [[FILLER[(3 * r + c) % len(FILLER)] for c in range(cols)] for r in range(rows)]
    for word, start, step in PLACED:
        for (r, c), ch in zip(_cells(word, start, step), word):
            letters[r][c] = ch
    board = [[CellReading([(ch, 0.95), ("I", 0.40), ("V", 0.30)]) for ch in row]
             for row in letters]
    board[0][0] = CellReading([("C", 0.45), ("G", 0.43), ("O", 0.30)])  # low but correct
    board[3][4] = CellReading([("Q", 0.41), ("O", 0.39), ("D", 0.30)])  # wrong first guess
    return board


def mock_matches():
    """Expected results for WORDS on mock_board()."""
    result = {}
    for word, start, step in PLACED:
        cells = _cells(word, start, step)
        if word in result:
            result[word].other_cells.append(cells)
        else:
            status = Status.UNCERTAIN if word == "BOAT" else Status.FOUND
            result[word] = WordMatch(word, status, cells, step)
    result["MOON"] = WordMatch("MOON", Status.NOT_FOUND, [])
    return [result[w] for w in WORDS]


def mock_grid(rows=8, cols=8):
    """A drawn sheet seen tilted in a 1280x720 frame."""
    board = mock_board(rows, cols)
    w, h = cols * CELL_SIZE, rows * CELL_SIZE
    warp = np.full((h, w, 3), 255, np.uint8)
    k = CELL_SIZE / 64
    for r, row in enumerate(board):
        for c, cell in enumerate(row):
            org = (int((c * 64 + 16) * k), int((r * 64 + 46) * k))
            truth = "O" if (r, c) == (3, 4) else cell.letter
            cv2.putText(warp, truth, org, cv2.FONT_HERSHEY_SIMPLEX, 1.2 * k, (0, 0, 0), 3)
    cv2.rectangle(warp, (0, 0), (w - 1, h - 1), (0, 0, 0), 6)

    half = np.float32([w, h]) * (460 / max(w, h)) / 2
    tilt = np.float32([[-0.95, -1.0], [1.0, -0.88], [0.93, 1.0], [-1.05, 0.92]])
    corners = np.float32([640, 370]) + tilt * half
    flat = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H = cv2.getPerspectiveTransform(corners, flat)
    return GridResult(corners, H, np.linalg.inv(H), warp, rows, cols)


def mock_frame(rows=8, cols=8):
    """Camera frame: background, white paper with a title, black grid frame inside."""
    grid = mock_grid(rows, cols)
    h, w = grid.warp.shape[:2]
    m = CELL_SIZE
    paper = np.full((h + 2 * m, w + 2 * m, 3), 235, np.uint8)
    paper[m:m + h, m:m + w] = grid.warp
    cv2.putText(paper, "WORD SEARCH", (m, m - 18), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    shift = np.array([[1, 0, -m], [0, 1, -m], [0, 0, 1]], float)
    background = np.full((720, 1280, 3), 90, np.uint8)
    return cv2.warpPerspective(paper, grid.H_inv @ shift, (1280, 720), dst=background,
                               borderMode=cv2.BORDER_TRANSPARENT)


def mock_track(state=State.TRACK, rows=8, cols=8, occluded_cells=(),
               error=0.5, full_detect_used=False):
    occluded = np.zeros((rows, cols), bool)
    for r, c in occluded_cells:
        occluded[r, c] = True
    if state in (State.SEARCH, State.LOST):
        return TrackResult(state, None, float("inf"), occluded, full_detect_used)
    return TrackResult(state, mock_grid(rows, cols).H_inv, error, occluded, full_detect_used)

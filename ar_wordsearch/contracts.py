"""Shared data types. Nobody changes this file without telling the whole team.

Conventions
- Images: uint8, color order BGR.
- Pixel points: (x, y). Cells: (row, col), zero based.
- Corners: float32 array (4, 2), order TL, TR, BR, BL, in FULL frame pixels.
- H maps full frame -> warped grid. H_inv maps warped grid -> full frame.
- warp.shape == (rows * CELL_SIZE, cols * CELL_SIZE, 3).
  It covers the black GRID FRAME edge to edge, not the paper edge.
- Real sheets: rows and cols are within MIN_GRID..MAX_GRID (the detector checks this).
- Letters: 'A'..'Z'. Confidence is a matching score in [0, 1], not a probability.
"""
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

CELL_SIZE = 64
MIN_GRID, MAX_GRID = 8, 16


class State(Enum):
    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


class Status(Enum):
    FOUND = "found"
    UNCERTAIN = "uncertain"
    NOT_FOUND = "not_found"


@dataclass
class Frame:
    full: np.ndarray    # original BGR frame
    small: np.ndarray   # downscaled BGR frame, for grid detection
    scale: float        # same factor on x and y: small = full * scale.
                        # Detected corners must be divided by it (full frame pixels).
    index: int


@dataclass
class GridResult:
    corners: np.ndarray  # float32 (4, 2): TL, TR, BR, BL, full frame pixels
    H: np.ndarray        # (3, 3), full frame -> warp
    H_inv: np.ndarray    # (3, 3), warp -> full frame
    warp: np.ndarray     # uint8 BGR, (rows * CELL_SIZE, cols * CELL_SIZE, 3)
    rows: int
    cols: int

    def cell_box(self, row, col):
        """(x, y, w, h) of a cell inside the warped image."""
        return col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE

    def cell_center(self, row, col):
        """(x, y) center of a cell inside the warped image."""
        return (col + 0.5) * CELL_SIZE, (row + 0.5) * CELL_SIZE

    def neighbors(self, row, col):
        return [(row + dr, col + dc)
                for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr or dc) and 0 <= row + dr < self.rows and 0 <= col + dc < self.cols]


@dataclass
class CellReading:
    candidates: list[tuple[str, float]]   # up to 3, best score first

    @property
    def letter(self):
        return self.candidates[0][0] if self.candidates else "?"

    @property
    def confidence(self):
        return self.candidates[0][1] if self.candidates else 0.0


@dataclass
class WordMatch:
    word: str
    status: Status      # FOUND = exact, UNCERTAIN = tolerant, NOT_FOUND
    cells: list         # [(row, col), ...] first letter to last; [] if not found
    direction: tuple = (0, 0)   # (d_row, d_col)
    other_cells: list = field(default_factory=list)  # more occurrences: [cells, ...]


@dataclass
class TrackResult:
    state: State
    H_inv: np.ndarray | None    # warp -> full frame; None in SEARCH and LOST
    reprojection_error: float   # pixels; inf when H_inv is None
    occluded: np.ndarray        # bool (rows, cols), True = covered
    full_detect_used: bool      # True if full detection ran on this frame

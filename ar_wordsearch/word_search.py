"""Owner: member 1."""
from .contracts import *  # noqa: F401,F403


def load_words(path):
    raise NotImplementedError


def search(board, words):
    """board: list of rows of CellReading. Return one WordMatch per word."""
    raise NotImplementedError

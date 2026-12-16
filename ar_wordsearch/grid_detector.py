"""Owner: member 2."""
from .contracts import *  # noqa: F401,F403


def detect_grid(frame):
    """Frame -> GridResult, or None if there is no grid."""
    raise NotImplementedError

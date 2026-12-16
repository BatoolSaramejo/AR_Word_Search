"""Owner: member 4."""
from .contracts import *  # noqa: F401,F403


class Pipeline:
    """State machine: connects detector, reader, search and tracker."""

    def process(self, frame):
        """Return (grid, track, matches)."""
        raise NotImplementedError

    def reset(self):
        raise NotImplementedError

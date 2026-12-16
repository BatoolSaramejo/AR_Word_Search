"""Owner: member 4."""
from .contracts import *  # noqa: F401,F403


class Tracker:
    def start(self, frame, grid):
        raise NotImplementedError

    def update(self, frame):
        """Return a TrackResult."""
        raise NotImplementedError

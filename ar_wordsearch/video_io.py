"""Owner: member 1."""
from .contracts import *  # noqa: F401,F403


class VideoSource:
    """Same interface for camera index, video file, or image folder."""

    def __init__(self, source, mirror=False):
        raise NotImplementedError

    def read(self):
        """Return a Frame, or None when the source ends."""
        raise NotImplementedError

    def release(self):
        raise NotImplementedError

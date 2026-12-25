"""Owner: member 1. One interface for camera, video file, and image folder."""
import sys
from pathlib import Path

import cv2
import numpy as np

from .contracts import Frame

CAMERA_SIZE = (1280, 720)   # requested (width, height)
SMALL_WIDTH = 640           # width of the copy used for grid detection
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


class VideoSource:
    """source: camera index (0 or "0"), video file, stream URL, or image folder."""

    def __init__(self, source, mirror=False, small_width=SMALL_WIDTH):
        self.mirror = mirror
        self.small_width = small_width
        self._index = 0
        self._capture = None
        self._images = None
        self._still = None

        source = str(source)
        if Path(source).is_file() and Path(source).suffix.lower() in IMAGE_EXTENSIONS:
            data = np.fromfile(source, np.uint8)
            self._still = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
            if self._still is None:
                raise IOError(f"Cannot read image: {source}")
            return
        if Path(source).is_dir():
            self._images = iter(sorted(p for p in Path(source).iterdir()
                                       if p.suffix.lower() in IMAGE_EXTENSIONS))
            return

        is_camera = source.isdigit()
        if is_camera:
            self._capture = self._open_camera(int(source))
        else:
            self._capture = cv2.VideoCapture(source)
        if not self._capture.isOpened():
            self._capture.release()
            raise IOError(f"Cannot open video source: {source}")
        if is_camera:
            # MJPG first: raw formats are often limited to ~7-10 FPS at 720p
            self._capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])

    @staticmethod
    def _open_camera(index):
        if sys.platform == "win32":      # DirectShow gives better control on Windows
            capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if capture.isOpened():
                return capture
            capture.release()
        return cv2.VideoCapture(index)

    def read(self):
        """Return the next Frame, or None when the source ends."""
        image = self._next_image()
        if image is None:
            return None
        if self.mirror:
            image = cv2.flip(image, 1)

        scale = min(1.0, self.small_width / image.shape[1])   # never upscale
        small = image
        if scale < 1.0:
            small = cv2.resize(image, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
        frame = Frame(image, small, scale, self._index)
        self._index += 1
        return frame

    def _next_image(self):
        if self._still is not None:          # one picture: repeat it until the user quits
            return self._still.copy()
        if self._images is None:
            if self._capture is None:
                return None
            ok, image = self._capture.read()
            return image if ok else None

        for path in self._images:
            # imdecode also works with non-English paths on Windows
            data = np.fromfile(path, np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
            if image is not None:
                return image        # unreadable files are skipped
        return None

    def release(self):
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._still = None
        self._images = None if self._images is None else iter(())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.video_io import VideoSource


class VideoSourceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        image = np.zeros((720, 1280, 3), np.uint8)
        image[:, :100] = 255            # white stripe on the LEFT
        cv2.imwrite(str(self.folder / "a.png"), image)
        cv2.imwrite(str(self.folder / "b.png"), image)
        (self.folder / "bad.jpg").write_bytes(b"not an image")

    def tearDown(self):
        self.tmp.cleanup()

    def test_folder_reads_all_then_none(self):
        with VideoSource(self.folder) as source:
            self.assertEqual(source.read().index, 0)
            self.assertEqual(source.read().index, 1)
            self.assertIsNone(source.read())

    def test_small_copy_and_scale(self):
        with VideoSource(self.folder) as source:
            frame = source.read()
        self.assertEqual(frame.full.shape, (720, 1280, 3))
        self.assertEqual(frame.small.shape, (360, 640, 3))
        self.assertEqual(frame.scale, 0.5)

    def test_mirror_moves_stripe_to_right(self):
        with VideoSource(self.folder, mirror=True) as source:
            frame = source.read()
        self.assertEqual(frame.full[0, -1, 0], 255)
        self.assertEqual(frame.full[0, 0, 0], 0)

    def test_video_file(self):
        path = str(self.folder / "clip.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
        for _ in range(3):
            writer.write(np.zeros((240, 320, 3), np.uint8))
        writer.release()
        with VideoSource(path) as source:
            frames = 0
            while source.read() is not None:
                frames += 1
        self.assertEqual(frames, 3)

    def test_missing_source(self):
        with self.assertRaises(IOError):
            VideoSource(self.folder / "nothing.mp4")


if __name__ == "__main__":
    unittest.main()

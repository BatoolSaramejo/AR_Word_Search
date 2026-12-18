import tempfile
import unittest

import cv2
import numpy as np

from ar_wordsearch.perf import StageTimer, save_snapshot


class PerfTest(unittest.TestCase):
    def test_median_and_fps(self):
        timer = StageTimer()
        for seconds in (0.05, 0.05, 1.0):   # one slow frame must not matter
            timer.add("total", seconds)
        self.assertAlmostEqual(timer.median_ms("total"), 50)
        self.assertAlmostEqual(timer.fps(), 20)

    def test_empty_timer(self):
        self.assertEqual(StageTimer().fps(), 0)

    def test_snapshot_is_lossless(self):
        image = np.random.randint(0, 256, (20, 30, 3), np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = save_snapshot(image, folder)
            np.testing.assert_array_equal(cv2.imread(str(path)), image)


if __name__ == "__main__":
    unittest.main()

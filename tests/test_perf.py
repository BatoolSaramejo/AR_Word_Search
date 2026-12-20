import csv
import tempfile
from pathlib import Path
import unittest

import cv2
import numpy as np

from ar_wordsearch.perf import (LOG_COLUMNS, StageTimer, image_stats, record_snapshot,
                                save_snapshot)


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


def sheet_like():
    image = np.full((240, 320, 3), 230, np.uint8)
    cv2.putText(image, "ABC", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, (10, 10, 10), 8)
    return image


class StatsAndLogTest(unittest.TestCase):
    def test_blur_lowers_sharpness(self):
        image = sheet_like()
        blurred = cv2.GaussianBlur(image, (0, 0), 4)
        self.assertLess(image_stats(blurred)["sharpness"], image_stats(image)["sharpness"] / 5)

    def test_brightness_of_flat_image(self):
        self.assertAlmostEqual(image_stats(np.full((10, 10), 100, np.uint8))["brightness"], 100)

    def test_record_snapshot_writes_file_and_one_log_row_each_time(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "log.csv"
            for rotation in ("0", "45"):
                path, row = record_snapshot(sheet_like(), {"rotation_deg": rotation, "light": "dim"},
                                            folder, log)
                self.assertTrue(path.exists())
            rows = list(csv.DictReader(open(log, encoding="utf-8")))
            self.assertEqual([r["rotation_deg"] for r in rows], ["0", "45"])
            self.assertEqual(list(rows[0].keys()), LOG_COLUMNS)
            self.assertEqual((rows[0]["width"], rows[0]["height"]), ("320", "240"))
            self.assertGreater(float(rows[0]["ink_fraction"]), 0)


if __name__ == "__main__":
    unittest.main()

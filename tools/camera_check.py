"""Real camera speed: python -m tools.camera_check --source 0 [--seconds 5]

Counts how many frames are really new. A frame identical to the previous one is a
repeated (stale) frame, so it does not count as a real frame.
"""
import argparse
import time

import cv2
import numpy as np

from ar_wordsearch.video_io import VideoSource


def measure(source, seconds=5.0):
    reads = distinct = 0
    previous = None
    with VideoSource(source) as video:
        reported = video._capture.get(cv2.CAP_PROP_FPS) if video._capture else 0
        start = time.perf_counter()
        while time.perf_counter() - start < seconds:
            frame = video.read()
            if frame is None:
                break
            reads += 1
            if previous is None or not np.array_equal(frame.small, previous):
                distinct += 1
            previous = frame.small
        elapsed = time.perf_counter() - start
    return {"reported_fps": reported, "reads_per_s": reads / elapsed,
            "real_frames_per_s": distinct / elapsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()
    result = measure(args.source, args.seconds)
    print(f"camera says:        {result['reported_fps']:.1f} FPS")
    print(f"read() calls/s:     {result['reads_per_s']:.1f}")
    print(f"really new frames/s: {result['real_frames_per_s']:.1f}")


if __name__ == "__main__":
    main()

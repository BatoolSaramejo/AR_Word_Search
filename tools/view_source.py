"""Quick check: python -m tools.view_source 0   (press q to quit)."""
import sys

import cv2
from pathlib import Path

from ar_wordsearch.video_io import VideoSource


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "0"
    with VideoSource(source) as video:
        while (frame := video.read()) is not None:
            h, w = frame.full.shape[:2]
            if frame.index == 0:
                print(f"full: {w}x{h}, scale: {frame.scale}")
            cv2.imshow("source", frame.small)
            delay = 0 if Path(source).is_dir() else 30   # 0 = wait for a key
            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

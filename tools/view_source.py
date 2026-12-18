"""Live loop: python -m tools.view_source --source 0 [--mirror]

q / Esc: quit    space: pause    s: save snapshot
"""
import argparse
from pathlib import Path

import cv2

from ar_wordsearch.perf import StageTimer, draw_timings, save_snapshot
from ar_wordsearch.video_io import VideoSource

WINDOW = "source"


def run(source, mirror=False):
    timer = StageTimer()
    is_folder = Path(source).is_dir()
    paused = False
    frame = None

    with VideoSource(source, mirror=mirror) as video:
        while True:
            start = timer.clock()
            if not paused:
                with timer.stage("read"):
                    frame = video.read()
                if frame is None:
                    break
                if frame.index == 0:
                    h, w = frame.full.shape[:2]
                    print(f"full: {w}x{h}, scale: {frame.scale}")

            with timer.stage("display"):
                view = frame.full.copy()    # never draw on the original
                draw_timings(view, timer)
                cv2.imshow(WINDOW, view)

            # folder mode waits for a key; that wait is not processing time
            if is_folder and not paused:
                timer.add("total", timer.clock() - start)
            key = cv2.waitKey(0 if is_folder else (30 if paused else 1)) & 0xFF
            if not is_folder and not paused:
                timer.add("total", timer.clock() - start)

            if key in (ord("q"), 27):
                break
            if key == ord(" ") and not is_folder:
                paused = not paused
            elif key == ord("s"):
                print("saved:", save_snapshot(frame.full))

    cv2.destroyAllWindows()
    timer.save("results/performance.json")
    print(timer.report())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()
    run(args.source, args.mirror)


if __name__ == "__main__":
    main()

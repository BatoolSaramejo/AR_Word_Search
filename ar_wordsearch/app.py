"""Owner: member 5. The application: camera -> pipeline -> AR overlay.

    python -m ar_wordsearch --source 0 --words data/words.txt [--mirror] [--debug]

Keys: q / Esc quit, space pause, r reset, d debug, s save snapshot.
"""
import cv2

from .ar_renderer import render, reset_renderer
from .perf import StageTimer, record_snapshot
from .pipeline import Pipeline
from .video_io import VideoSource
from .word_search import load_words

WINDOW = "AR Word Search"
KEY_ESC = 27


def run(source, words_path, mirror=False, debug=False):
    words = load_words(words_path)
    if not words:
        raise ValueError(f"No words in {words_path}")

    timer = StageTimer()
    pipeline = Pipeline(words)
    reset_renderer()
    paused = False
    frame = view = None

    try:
        # mirroring is done by VideoSource, BEFORE any processing
        with VideoSource(source, mirror=mirror) as video:
            while True:
                start = timer.clock()
                if not paused:
                    with timer.stage("read"):
                        frame = video.read()
                    if frame is None:
                        break
                    with timer.stage("process"):
                        grid, track, matches = pipeline.process(frame)
                    with timer.stage("render"):
                        view = render(frame.full.copy(), grid, track, matches,
                                      timer.fps(), debug=debug)

                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(30 if paused else 1) & 0xFF
                if not paused:
                    timer.add("total", timer.clock() - start)

                if key in (ord("q"), KEY_ESC):
                    break
                elif key == ord(" "):
                    paused = not paused
                elif key == ord("r"):
                    pipeline.reset()
                    reset_renderer()
                elif key == ord("d"):
                    debug = not debug
                elif key == ord("s"):
                    path, _ = record_snapshot(frame.full)   # clean frame, without drawings
                    print(f"saved: {path}")
    finally:
        pipeline.close()
        cv2.destroyAllWindows()
        if timer.times:
            timer.save("results/performance.json")
            print(timer.report())
            print(f"full detection ratio: {pipeline.full_detect_ratio:.1%}")

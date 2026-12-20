"""Live loop: python -m tools.view_source --source 0 [--mirror] [--ask]

q / Esc: quit   space: pause   s: save snapshot + log it   b: show binary (preprocess)
--ask: after pressing s, type the conditions in the console (Enter keeps the old value).
"""
import argparse
from pathlib import Path

import cv2

from ar_wordsearch.perf import StageTimer, draw_timings, image_stats, record_snapshot
from ar_wordsearch.preprocessing import preprocess
from ar_wordsearch.video_io import VideoSource

WINDOW = "source"
QUESTIONS = [("rotation_deg", "rotation (deg)"), ("distance_cm", "distance (cm)"),
             ("light", "light (normal/dim/bright/shadow)"), ("note", "note")]


def ask_conditions(previous):
    answers = {}
    for key, text in QUESTIONS:
        default = previous.get(key, "")
        answers[key] = input(f"{text} [{default}]: ").strip() or default
    return answers


def run(source, mirror=False, ask=False, conditions=None):
    timer = StageTimer()
    is_folder = Path(source).is_dir()
    conditions = dict(conditions or {})
    paused = skip_read = show_binary = False
    frame = binary = None
    stats = {"sharpness": 0.0, "brightness": 0.0}

    with VideoSource(source, mirror=mirror) as video:
        while True:
            start = timer.clock()
            if not paused and not skip_read:
                with timer.stage("read"):
                    frame = video.read()
                if frame is None:
                    break
                binary = None
                stats = image_stats(frame.small)
                if frame.index == 0:
                    h, w = frame.full.shape[:2]
                    print(f"full: {w}x{h}, scale: {frame.scale}")
            skip_read = False

            if show_binary and binary is None:
                with timer.stage("preprocess"):
                    binary = preprocess(frame.full)

            with timer.stage("display"):
                view = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR) if show_binary else frame.full.copy()
                draw_timings(view, timer, [f"sharp: {stats['sharpness']:.0f}",
                                           f"bright: {stats['brightness']:.0f}"])
                cv2.putText(view, "q quit | space pause | s snapshot | b binary",
                            (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 255), 1)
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
            elif key == ord("b"):
                show_binary, binary = not show_binary, None
                skip_read = is_folder           # stay on the same image
            elif key == ord("s"):
                if ask:
                    conditions = ask_conditions(conditions)
                path, row = record_snapshot(frame.full, conditions)
                print(f"saved: {path}  sharp={row['sharpness']:.0f} "
                      f"bright={row['brightness']:.0f} preprocess={row['preprocess_ms']} ms")
                skip_read = is_folder

    cv2.destroyAllWindows()
    timer.save("results/performance.json")
    print(timer.report())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--ask", action="store_true", help="type conditions after each snapshot")
    parser.add_argument("--rotation", default="")
    parser.add_argument("--distance", default="")
    parser.add_argument("--light", default="")
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    run(args.source, args.mirror, args.ask,
        {"rotation_deg": args.rotation, "distance_cm": args.distance,
         "light": args.light, "note": args.note})


if __name__ == "__main__":
    main()

"""Tries backend / resolution / format combinations and prints real frame rates.

python -m tools.camera_matrix --source 0     (takes about 1-2 minutes)
"""
import argparse
import sys
import time

import cv2
import numpy as np

BACKENDS = [("default", cv2.CAP_ANY)]
if sys.platform == "win32":
    BACKENDS += [("dshow", cv2.CAP_DSHOW), ("msmf", cv2.CAP_MSMF)]
SIZES = [(1280, 720), (640, 480)]
FORMATS = [("MJPG", "MJPG"), ("YUY2", "YUY2"), ("not set", None)]


def fourcc_text(value):
    value = int(value)
    return "".join(chr((value >> (8 * i)) & 0xFF) for i in range(4)).strip() or "?"


def measure(index, backend, size, fmt, seconds):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    if fmt:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fmt))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    for _ in range(5):          # let the camera settle
        cap.read()
    reads = distinct = 0
    previous = None
    shape = None
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        reads += 1
        shape = frame.shape
        if previous is None or not np.array_equal(frame, previous):
            distinct += 1
        previous = frame
    elapsed = time.perf_counter() - start
    applied = fourcc_text(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    if not reads:
        return None
    return reads / elapsed, distinct / elapsed, f"{shape[1]}x{shape[0]}", applied


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()
    print(f"{'backend':8} {'asked size':10} {'asked fmt':8} | {'reads/s':>7} {'REAL/s':>7}  got size, format")
    for name, backend in BACKENDS:
        for size in SIZES:
            for fmt_name, fmt in FORMATS:
                result = measure(args.source, backend, size, fmt, args.seconds)
                head = f"{name:8} {size[0]}x{size[1]:<5} {fmt_name:8} |"
                if result is None:
                    print(head, "cannot open / no frames")
                else:
                    reads, real, got, applied = result
                    print(head, f"{reads:7.1f} {real:7.1f}  {got}, {applied}")


if __name__ == "__main__":
    main()

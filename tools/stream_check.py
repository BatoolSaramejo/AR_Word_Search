"""Raw MJPEG stream speed, without OpenCV decoding.

python -m tools.stream_check http://192.168.x.x:8080/video [seconds]
"""
import sys
import time
import urllib.request

JPEG_START = b"\xff\xd8"


def measure(url, seconds=6.0):
    frames = total = 0
    tail = b""
    # direct connection: ignore system / VPN proxy settings, like OpenCV does
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=10) as stream:
        start = time.perf_counter()
        while time.perf_counter() - start < seconds:
            chunk = stream.read1(65536)   # returns as soon as some data is there
            if not chunk:
                break
            total += len(chunk)
            frames += (tail + chunk).count(JPEG_START)
            tail = chunk[-1:]
        elapsed = time.perf_counter() - start
    return {"frames_per_s": frames / elapsed,
            "mbit_per_s": total * 8 / elapsed / 1e6,
            "kb_per_frame": total / max(frames, 1) / 1024}


def main():
    url = sys.argv[1]
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
    r = measure(url, seconds)
    print(f"frames arriving:  {r['frames_per_s']:.1f} per second")
    print(f"network speed:    {r['mbit_per_s']:.1f} Mbit/s")
    print(f"average frame:    {r['kb_per_frame']:.0f} KB")


if __name__ == "__main__":
    main()

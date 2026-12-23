#!/usr/bin/env python3
"""A frame-skipping experiment, measured against a steady video source.

    python vision/stream.py --skip 1                      detect on every frame
    python vision/stream.py --skip 3                      detect on every third frame
    python vision/stream.py --skip 3 --min-latency 164    pretend that each picture takes at least 164 ms

The source is images/ played as video at --fps. Frames that arrive while the
detector is busy are dropped, as with a live camera.
"""
import argparse
import itertools
import time
from pathlib import Path

from PIL import Image

from detector import Detector

PROJECT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=Path, default=PROJECT / "images", help="folder of images")
    parser.add_argument("--skip", type=int, default=3, help="N: detect on every Nth frame")
    parser.add_argument("--fps", type=float, default=30, help="speed of the video source")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--min-latency", type=float, default=0,
                        help="keep the CPU busy until each detection has taken this many ms")
    parser.add_argument("--model", default=PROJECT / "models" / "model.tflite")
    parser.add_argument("--labels", default=PROJECT / "models" / "labels.txt")
    args = parser.parse_args()

    paths = sorted(p for p in args.frames.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not paths:
        parser.error(f"no images in {args.frames}; run vision/download.py first")
    detector = Detector(args.model, args.labels)
    # Decode up front, so that reading JPEGs does not count as detection time.
    images = [Image.open(p).convert("RGB") for p in paths[:20]]
    detector.detect(images[0])  # the first run is slower, so leave it out

    total = int(args.fps * args.seconds)
    latencies, shown, dropped = [], 0, 0
    pictures = itertools.cycle(images)
    wall, cpu = time.perf_counter(), time.process_time()
    for number in range(total):
        due = wall + number / args.fps
        now = time.perf_counter()
        if now > due + 1 / args.fps:
            dropped += 1  # its moment passed while the detector was busy
            continue
        if now < due:
            time.sleep(due - now)
        shown += 1
        if (shown - 1) % args.skip == 0:
            started = time.perf_counter()
            detector.detect(next(pictures))
            while (time.perf_counter() - started) * 1000 < args.min_latency:
                pass
            latencies.append(time.perf_counter() - started)
    wall = max(time.perf_counter() - wall, total / args.fps)
    cpu = time.process_time() - cpu

    print(f"detection latency : {1000 * sum(latencies) / len(latencies):.1f} ms average")
    print(f"detections        : {len(latencies) / wall:.2f} per second")
    print(f"frames handled    : {shown / wall:.2f} per second ({dropped} of {total} dropped)")
    print(f"CPU, one core     : {100 * cpu / wall:.0f}%")


if __name__ == "__main__":
    main()

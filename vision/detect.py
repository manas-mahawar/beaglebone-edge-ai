#!/usr/bin/env python3
"""Find objects in one photo and save an annotated copy.

    python vision/detect.py photo.jpg
    python vision/detect.py photo.jpg --threshold 0.3
"""
import argparse
import time
from pathlib import Path

from PIL import Image

from detector import Detector, draw

PROJECT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=Path("detected.jpg"))
    parser.add_argument("--model", default=PROJECT / "models" / "model.tflite")
    parser.add_argument("--labels", default=PROJECT / "models" / "labels.txt")
    args = parser.parse_args()

    detector = Detector(args.model, args.labels)
    image = Image.open(args.image)
    started = time.perf_counter()
    found = detector.detect(image, args.threshold)
    print(f"{(time.perf_counter() - started) * 1000:.1f} ms")
    for label, score, box in found:
        print(f"  {label:15} {score:.0%}  at {[round(v) for v in box]}")
    draw(image, found).save(args.output)
    print("saved", args.output)


if __name__ == "__main__":
    main()

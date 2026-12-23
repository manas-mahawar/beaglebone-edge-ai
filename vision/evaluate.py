#!/usr/bin/env python3
"""Measure accuracy on labelled COCO photos: mAP50, and precision/recall per threshold.

    python vision/evaluate.py
    python vision/evaluate.py --brightness 0.15    darkened photos, a stand-in for low light
    python vision/evaluate.py --model models/mobilenet_v3_small.tflite
    python vision/evaluate.py --model models/person.tflite --only person
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from detector import Detector

PROJECT = Path(__file__).resolve().parent.parent


def overlap(a, b):
    """Intersection over union (IoU) of two (left, top, right, bottom) boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    areas = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return shared / (areas - shared)


def match(detections, truth):
    """Give each detection, best score first, to an unused true object with IoU >= 0.5.

    Returns [(label, score, is_correct), ...].
    """
    used, judged = set(), []
    for label, score, box in sorted(detections, key=lambda d: -d[1]):
        candidates = [(overlap(box, t["box"]), i) for i, t in enumerate(truth)
                      if t["label"] == label and i not in used]
        best, index = max(candidates, default=(0.0, None))
        if best >= 0.5:
            used.add(index)
        judged.append((label, score, best >= 0.5))
    return judged


def average_precision(judged, positives):
    """Area under the precision-recall curve for one class."""
    judged = sorted(judged, key=lambda j: -j[1])
    correct = np.cumsum([j[2] for j in judged])
    recall = correct / positives
    precision = correct / np.arange(1, len(judged) + 1)
    # At each recall level, use the best precision available at that recall or higher.
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], recall])) * precision))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--brightness", type=float, default=1.0)
    parser.add_argument("--only", help="count one kind of object, such as person")
    parser.add_argument("--model", default=PROJECT / "models" / "model.tflite")
    parser.add_argument("--labels", default=PROJECT / "models" / "labels.txt")
    args = parser.parse_args()

    detector = Detector(args.model, args.labels)
    truth = json.loads((PROJECT / "vision" / "coco_subset.json").read_text())
    judged, positives, seconds = [], defaultdict(int), []
    for name, objects in truth.items():
        image = Image.open(PROJECT / "images" / name).convert("RGB")
        if args.brightness != 1.0:
            image = ImageEnhance.Brightness(image).enhance(args.brightness)
        image.load()  # decode the JPEG now, so that it does not count as detection time
        started = time.perf_counter()
        found = detector.detect(image, threshold=0.0)
        seconds.append(time.perf_counter() - started)
        if args.only:
            found = [f for f in found if f[0] == args.only]
            objects = [o for o in objects if o["label"] == args.only]
        judged += match(found, objects)
        for item in objects:
            positives[item["label"]] += 1

    by_label = defaultdict(list)
    for item in judged:
        by_label[item[0]].append(item)
    scores = [average_precision(by_label[label], count) if by_label[label] else 0.0
              for label, count in positives.items()]
    total = sum(positives.values())
    print(f"{len(truth)} photos, {total} objects, {len(positives)} classes")
    print(f"mAP50: {100 * np.mean(scores):.1f}%")
    print(f"detection time: {1000 * np.mean(seconds):.0f} ms average\n")
    print("threshold  precision  recall")
    for threshold in np.arange(0.1, 0.95, 0.1):
        kept = [correct for _, score, correct in judged if score >= threshold]
        precision = f"{100 * np.mean(kept):8.1f}%" if kept else "       -"
        print(f"{threshold:9.1f}  {precision}  {100 * sum(kept) / total:5.1f}%")


if __name__ == "__main__":
    main()

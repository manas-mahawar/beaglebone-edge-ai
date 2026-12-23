#!/usr/bin/env python3
"""Compare models at finding people, on the 2,000 COCO test photos in their original size.

    python training/compare.py --data data --photos photos models/model.tflite models/person.tflite
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "vision"))
from detector import Detector  # noqa: E402
from train import average_precision  # noqa: E402

URL = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"


def download(names, folder):
    import urllib.request
    folder.mkdir(parents=True, exist_ok=True)

    def one(name):
        if not (folder / name).exists():
            partial = folder / (name + ".part")
            urllib.request.urlretrieve(URL + name, partial)
            partial.replace(folder / name)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(one, names))


def at_threshold(results, threshold, share):
    """Precision and recall for people over the given share of the photo."""
    right = wrong = missed = 0
    for boxes, scores, truth in results:
        area = (truth[:, 2] - truth[:, 0]) * (truth[:, 3] - truth[:, 1])
        ignore = (truth[:, 4] > 0) | (area < share)
        used = np.zeros(len(truth), bool)
        for box, score in zip(boxes, scores):
            if score < threshold:
                continue
            w = np.minimum(box[2], truth[:, 2]) - np.maximum(box[0], truth[:, 0])
            h = np.minimum(box[3], truth[:, 3]) - np.maximum(box[1], truth[:, 1])
            shared = np.maximum(w, 0) * np.maximum(h, 0)
            own = (box[2] - box[0]) * (box[3] - box[1])
            iou = shared / np.maximum(own + area - shared, 1e-9)
            free = np.where(used | ignore, -1, iou)
            if len(truth) and free.max() >= 0.5:
                used[free.argmax()] = True
                right += 1
            elif own >= share and not (len(truth) and ((iou >= 0.5) & ignore).any()):
                wrong += 1
        missed += int((~ignore & ~used).sum())
    return right / max(right + wrong, 1), right / max(right + missed, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--labels", default=PROJECT / "models" / "labels.txt")
    args = parser.parse_args()
    info = np.load(args.data / "val2017_boxes.npz")
    names = [str(n) for n in info["names"]]
    download(names, args.photos)

    for path in args.models:
        detector, results, seconds = Detector(path, args.labels), [], 0.0
        for i, name in enumerate(names):
            image = Image.open(args.photos / name).convert("RGB")
            size = np.array([image.width, image.height, image.width, image.height])
            started = time.perf_counter()
            found = detector.detect(image, 0.01)
            seconds += time.perf_counter() - started
            found = sorted((f for f in found if f[0] == "person"), key=lambda f: -f[1])
            boxes = np.array([f[2] for f in found]).reshape(-1, 4) / size
            results.append((boxes, [f[1] for f in found], info["boxes"][i, :info["counts"][i]]))
        print(f"{path}: AP50 {average_precision(results):.1%}, people over 5% of the photo "
              f"{average_precision(results, 0.05):.1%}, {seconds / len(names) * 1000:.1f} ms here")
        for threshold in (0.3, 0.4, 0.5, 0.6):
            precision, recall = at_threshold(results, threshold, 0.05)
            print(f"  threshold {threshold}: precision {precision:.1%}, recall {recall:.1%} (over 5%)",
                  flush=True)


if __name__ == "__main__":
    main()

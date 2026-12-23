#!/usr/bin/env python3
"""Build the training set: COCO photos with and without people, shrunk to 256 x 256.

    python training/prepare.py --annotations annotations --out data

Get the annotations first (253 MB):
https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip
"""
import argparse
import io
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

URL = "https://s3.amazonaws.com/images.cocodataset.org/{split}/{name}"
SIZE = 256      # training crops 224 x 224 out of this
MAX_BOXES = 30
SMALLEST = 0.004  # people smaller than this share of the photo are ignored, not learned


def read_people(path):
    """Return {file name: [[left, top, right, bottom, ignore], ...]} with positions from 0 to 1."""
    data = json.loads(Path(path).read_text())
    images = {i["id"]: i for i in data["images"]}
    person = next(c["id"] for c in data["categories"] if c["name"] == "person")
    people = {i["file_name"]: [] for i in data["images"]}
    for a in data["annotations"]:
        if a["category_id"] != person:
            continue
        image = images[a["image_id"]]
        x, y, w, h = a["bbox"]
        share = w * h / (image["width"] * image["height"])
        ignore = bool(a["iscrowd"]) or share < SMALLEST
        people[image["file_name"]].append([
            x / image["width"], y / image["height"],
            (x + w) / image["width"], (y + h) / image["height"], float(ignore)])
    return people


def choose(people, with_people, without, seed=0):
    rng = random.Random(seed)
    yes = [n for n, b in people.items() if any(not x[4] for x in b)]
    no = [n for n, b in people.items() if not b]
    names = rng.sample(yes, min(with_people, len(yes))) + rng.sample(no, min(without, len(no)))
    rng.shuffle(names)
    return names


def fetch(split, name):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(URL.format(split=split, name=name), timeout=30) as r:
                image = Image.open(io.BytesIO(r.read()))
            image.draft("RGB", (SIZE, SIZE))  # decode at a reduced size, which is much faster
            return np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
        except OSError:
            time.sleep(1 + attempt)
    return None


def build(out, split, people, names):
    pixels = np.lib.format.open_memmap(out / f"{split}_images.npy", mode="w+", dtype=np.uint8,
                                       shape=(len(names), SIZE, SIZE, 3))
    boxes = np.zeros((len(names), MAX_BOXES, 5), np.float32)
    counts = np.zeros(len(names), np.int32)

    def one(i):
        image = fetch(split, names[i])
        if image is None:
            return False
        pixels[i] = image
        # Largest people first, in case a photo has more than MAX_BOXES.
        found = sorted(people[names[i]], key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:MAX_BOXES]
        if found:
            boxes[i, :len(found)] = found
        counts[i] = len(found)
        return True

    with ThreadPoolExecutor(48) as pool:
        good = np.array(list(pool.map(one, range(len(names)))))
    np.savez(out / f"{split}_boxes.npz", boxes=boxes, counts=counts, good=good, names=np.array(names))
    print(f"{split}: {good.sum()} of {len(names)} photos ready", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--with-people", type=int, default=30000)
    parser.add_argument("--without", type=int, default=16000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # val2017 is a separate set of photos, so the model is tested on photos it never saw.
    people = read_people(args.annotations / "instances_val2017.json")
    build(args.out, "val2017", people, choose(people, 1000, 1000))
    people = read_people(args.annotations / "instances_train2017.json")
    build(args.out, "train2017", people, choose(people, args.with_people, args.without))


if __name__ == "__main__":
    main()

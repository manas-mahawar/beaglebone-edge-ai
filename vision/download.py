#!/usr/bin/env python3
"""Download the detection model, its labels, and the COCO photos used by evaluate.py."""
import json
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
CORAL = "https://raw.githubusercontent.com/google-coral/test_data/master/"
FILES = {
    "models/model.tflite": CORAL + "ssd_mobilenet_v2_coco_quant_postprocess.tflite",
    "models/labels.txt": CORAL + "coco_labels.txt",
}
COCO = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"


def fetch(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(url, partial)
    partial.replace(path)
    print("downloaded", path.relative_to(PROJECT))


def main():
    for name, url in FILES.items():
        fetch(url, PROJECT / name)
    truth = json.loads((PROJECT / "vision" / "coco_subset.json").read_text())
    for name in truth:
        fetch(COCO + name, PROJECT / "images" / name)
    print("Ready.")


if __name__ == "__main__":
    main()

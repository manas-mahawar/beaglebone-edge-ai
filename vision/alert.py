#!/usr/bin/env python3
"""Light an LED on the BeagleBone when a photo contains a person. Runs ON the board.

    python3 vision/alert.py photo.jpg                  check one photo or several
    python3 vision/alert.py --watch inbox              check every photo that arrives in inbox/
    python3 vision/alert.py photo.jpg --object bottle  look for something else

The LED stays on or off until the next photo. Press Ctrl+C to stop watching.
"""
import argparse
import sys
import time
from pathlib import Path

from PIL import Image

from detector import Detector

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "board"))
import led_agent  # noqa: E402  (found through the line above)

PHOTO_TYPES = (".jpg", ".jpeg", ".png")


def new_photos(folder):
    """Yield each photo in the folder once it has stopped growing, then wait for more."""
    done, previous = set(), {}
    while True:
        current = {}
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in PHOTO_TYPES:
                info = path.stat()
                current[path] = (info.st_size, info.st_mtime_ns)
        for path, version in current.items():
            # Unchanged since the last look means that the copy has finished.
            if previous.get(path) == version and (path, version) not in done:
                done.add((path, version))
                yield path
        previous = current
        time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", nargs="*", type=Path)
    parser.add_argument("--watch", type=Path, metavar="FOLDER", help="wait for photos in this folder")
    parser.add_argument("--object", default="person", help="what to look for; see models/labels.txt")
    parser.add_argument("--led", type=int, choices=range(4), default=3)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--model", default=PROJECT / "models" / "model.tflite")
    parser.add_argument("--labels", default=PROJECT / "models" / "labels.txt")
    args = parser.parse_args()
    if bool(args.photos) == bool(args.watch):
        parser.error("give either photos or --watch FOLDER")

    detector = Detector(args.model, args.labels)
    if args.object not in detector.labels:
        parser.error(f"the model does not know '{args.object}'; see {args.labels}")
    leds = led_agent.find_leds()
    led_agent.take_control(leds)
    for path in leds.values():
        led_agent.write(path, "brightness", 0)

    if args.watch:
        args.watch.mkdir(parents=True, exist_ok=True)
        print(f"Watching {args.watch} for photos. Press Ctrl+C to stop.", flush=True)
    try:
        for photo in new_photos(args.watch) if args.watch else args.photos:
            started = time.perf_counter()
            try:
                found = detector.detect(Image.open(photo), args.threshold)
            except OSError as error:
                print(f"{photo.name}: could not read it ({error})", flush=True)
                continue
            scores = [score for label, score, _ in found if label == args.object]
            led_agent.write(leds[args.led], "brightness", 1 if scores else 0)
            result = (f"{len(scores)} x {args.object}, best {max(scores):.0%}, LED {args.led} on"
                      if scores else f"no {args.object}, LED {args.led} off")
            print(f"{photo.name}: {result} ({time.perf_counter() - started:.1f} s)", flush=True)
    except KeyboardInterrupt:
        led_agent.write(leds[args.led], "brightness", 0)
        print("\nStopped, LED off.")


if __name__ == "__main__":
    main()

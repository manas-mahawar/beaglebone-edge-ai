#!/usr/bin/env python3
"""The board's half of live camera detection. host/camera.py on the laptop starts it.

It reads pictures from standard input, finds objects, switches the LED, and answers each
picture with one line of JSON. A picture arrives as 4 bytes that give its size, then a JPEG.
"""
import argparse
import io
import json
import signal
import struct
import sys
import time
from pathlib import Path

from PIL import Image

from detector import Detector

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "board"))
import led_agent  # noqa: E402  (found through the line above)

# One missed detection should not make the LED flicker, so it takes two in a row to go off.
MISSES_BEFORE_OFF = 2
# If the cable is pulled, no picture and no end of input arrives. Stop after this many seconds.
SILENCE_LIMIT = 10


def pictures(stream):
    while True:
        header = stream.read(4)
        if len(header) < 4:
            return
        data = stream.read(struct.unpack(">I", header)[0])
        yield Image.open(io.BytesIO(data))


def answer(message):
    print(json.dumps(message), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--object", default="person", help="what lights the LED")
    parser.add_argument("--led", type=int, choices=range(4), default=3)
    parser.add_argument("--no-led", action="store_true", help="only answer, and leave the LEDs alone")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--model", default=PROJECT / "models" / "model.tflite")
    parser.add_argument("--labels", default=PROJECT / "models" / "labels.txt")
    args = parser.parse_args()

    detector = Detector(args.model, args.labels)
    if args.object not in detector.labels:
        sys.exit(f"The model does not know '{args.object}'. See {args.labels}.")
    led = None
    if not args.no_led:
        leds = led_agent.find_leds()
        led_agent.take_control(leds)
        for path in leds.values():
            led_agent.write(path, "brightness", 0)
        led = leds[args.led]

    has_alarm = hasattr(signal, "alarm")  # not on Windows, where only the simulator runs
    if has_alarm:
        signal.signal(signal.SIGALRM, lambda *_: sys.exit("No picture arrived for a while."))

    answer({"width": int(detector.width), "height": int(detector.height)})
    lit, misses = False, 0
    try:
        if has_alarm:
            signal.alarm(SILENCE_LIMIT)
        for picture in pictures(sys.stdin.buffer):
            started = time.perf_counter()
            found = detector.detect(picture, args.threshold)
            if any(label == args.object for label, _, _ in found):
                lit, misses = True, 0
            else:
                misses += 1
                lit = lit and misses < MISSES_BEFORE_OFF
            if led:
                led_agent.write(led, "brightness", int(lit))
            # Boxes go back as fractions, because the laptop shows a larger picture.
            answer({
                "led": lit,
                "ms": round((time.perf_counter() - started) * 1000),
                "found": [[label, round(score, 3),
                           [round(box[0] / picture.width, 4), round(box[1] / picture.height, 4),
                            round(box[2] / picture.width, 4), round(box[3] / picture.height, 4)]]
                          for label, score, box in found],
            })
            if has_alarm:
                signal.alarm(SILENCE_LIMIT)
    finally:
        if led:
            led_agent.write(led, "brightness", 0)


if __name__ == "__main__":
    main()

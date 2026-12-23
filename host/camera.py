#!/usr/bin/env python3
"""Live detection: the laptop's camera, the BeagleBone's detector and LED.

    python host/camera.py --board ssh --install    first time: also copies the programs
    python host/camera.py --board ssh              real board at debian@192.168.7.2
    python host/camera.py --board sim              no board: this computer does the detection
    python host/camera.py --board ssh --object bottle
    python host/camera.py --board ssh --model models/person.tflite    our own faster model

The laptop shows smooth video. It sends the board a new picture only when the board has
finished the last one, so the board always works on the newest picture. Press Q to stop.
Pictures are not saved, and go only to the board.
"""
import argparse
import json
import os
import queue
import shlex
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter

import cv2

from board import PROJECT, BoardError, SimulatedBoard

WINDOW = "BeagleBone live detection (press Q to stop)"
GREEN, GREY = (90, 220, 0), (170, 170, 170)  # OpenCV colours are blue, green, red
DARK = 12  # average brightness, from 0 to 255, below which a picture is useless


class RemoteDetector:
    """Runs vision/live.py and exchanges pictures and answers with it."""

    def __init__(self, command, env=None, folder=None):
        self.errors = tempfile.TemporaryFile()
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.errors, env=env, cwd=folder)
        self.answers = queue.Queue()
        threading.Thread(target=self._listen, daemon=True).start()
        try:
            size = self.answers.get(timeout=30)
        except queue.Empty:
            self.close()
            raise BoardError("The board did not start within 30 seconds.")
        if size is None:
            raise self._failure()
        self.size = (size["width"], size["height"])

    def _listen(self):
        for line in self.process.stdout:
            self.answers.put(json.loads(line))
        self.answers.put(None)  # the program has ended

    def _failure(self):
        self.close()
        self.errors.seek(0)
        text = self.errors.read().decode(errors="replace").strip()
        return BoardError(text or "The program on the board stopped.")

    def send(self, frame):
        small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        try:
            self.process.stdin.write(struct.pack(">I", len(jpeg)) + jpeg)
            self.process.stdin.flush()
        except OSError:
            raise self._failure()

    def poll(self):
        """Return the board's answer, or None if it is still working."""
        try:
            answer = self.answers.get_nowait()
        except queue.Empty:
            return None
        if answer is None:
            raise self._failure()
        return answer

    def wait(self):
        try:
            answer = self.answers.get(timeout=30)
        except queue.Empty:
            raise BoardError("The board did not answer within 30 seconds.")
        if answer is None:
            raise self._failure()
        return answer

    def close(self):
        """End the input. The program on the board then turns the LED off and stops."""
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()


def install(target):
    for folder, files in (("vision", ("live.py", "detector.py")), ("board", ("led_agent.py",)),
                          ("models", ("person.tflite",))):
        paths = [str(PROJECT / folder / name) for name in files]
        for command in (["ssh", "-o", "BatchMode=yes", target, f"mkdir -p edge-ai/{folder}"],
                        ["scp", "-o", "BatchMode=yes", *paths, f"{target}:edge-ai/{folder}/"]):
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                raise BoardError(result.stderr.strip())


def start(board, target, options):
    if board == "sim":
        env = {**os.environ, "LED_ROOT": str(SimulatedBoard().root)}
        return RemoteDetector([sys.executable, str(PROJECT / "vision" / "live.py"), *options], env, PROJECT)
    remote = ("cd edge-ai && PYTHONPATH=libx exec python3 vision/live.py "
              + " ".join(map(shlex.quote, options)))
    # LogLevel=ERROR hides the board's welcome text.
    return RemoteDetector(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                           "-o", "LogLevel=ERROR", target, remote])


def open_source(source):
    if source.isdigit():
        # On Windows, DirectShow opens most webcams much faster than the default.
        capture = cv2.VideoCapture(int(source), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    else:
        capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise BoardError(f"Could not open camera or video '{source}'. Close other programs that "
                         "use the camera, and check Windows Settings > Privacy > Camera.")
    return capture


def newest_frame(capture, seconds):
    """Read pictures for a while and return the last one, or None if there was none."""
    frame, end = None, time.perf_counter() + seconds
    while time.perf_counter() < end:
        ok, newer = capture.read()
        if not ok:
            break
        frame = newer
    return frame


def look(board, target, source):
    """Return what the board finds in front of the camera, such as {"person": 2}.

    A single picture can miss someone, so this checks up to three and stops at a person.
    """
    seen = Counter()
    capture = open_source(source)
    try:
        detector = start(board, target, ["--no-led"])
        try:
            # A webcam's first pictures are often dark, until it has adjusted to the light.
            frame = newest_frame(capture, 1.5)
            if frame is None:
                raise BoardError("The camera gave no picture.")
            for _ in range(8):  # some webcams stay dark longer, so allow 4 more seconds
                if frame.mean() >= DARK:
                    break
                newer = newest_frame(capture, 0.5)
                if newer is None:
                    break  # a photo or a video has ended
                frame = newer
            if frame.mean() < DARK:
                raise BoardError("The picture is almost black. Is the camera's cover closed?")
            for _ in range(3):
                detector.send(frame)
                # Keep the highest count of each object, not the sum.
                seen |= Counter(label for label, _, _ in detector.wait()["found"])
                if "person" in seen:
                    break
                frame = newest_frame(capture, 0.3)
                if frame is None:
                    break  # a photo or a video has ended
        finally:
            detector.close()
    finally:
        capture.release()
    return dict(seen)


def annotate(frame, answer, wanted):
    height, width = frame.shape[:2]
    for label, score, (left, top, right, bottom) in answer["found"]:
        colour = GREEN if label == wanted else GREY
        corner = (int(left * width), int(top * height))
        cv2.rectangle(frame, corner, (int(right * width), int(bottom * height)), colour, 2)
        cv2.putText(frame, f"{label} {score:.0%}", (corner[0] + 4, max(20, corner[1] + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    text = f"LED {'ON' if answer['led'] else 'off'}   {answer['ms']} ms on the board"
    cv2.rectangle(frame, (0, height - 30), (width, height), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, height - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                GREEN if answer["led"] else GREY, 2)


def watch(args, detector, capture):
    answer = {"found": [], "led": False, "ms": 0}
    sent_at, frames, times, delays = None, 0, [], []
    started = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("The camera or video has no more pictures.")
                break
            frames += 1
            result = detector.poll()
            if result is not None:
                delays.append(time.perf_counter() - sent_at)
                times.append(result["ms"])
                sent_at = None
                if result["led"] != answer["led"]:
                    print(f"{time.strftime('%H:%M:%S')}  "
                          + (f"{args.object} seen, LED on" if result["led"]
                             else f"no {args.object}, LED off"), flush=True)
                answer = result
            if sent_at is None:
                detector.send(frame)
                sent_at = time.perf_counter()
            if args.no_window:
                time.sleep(1 / 30)
                continue
            annotate(frame, answer, args.object)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(30 if not args.source.isdigit() else 1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(
                    WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    seconds = time.perf_counter() - started
    if times:
        print(f"{len(times)} pictures checked in {seconds:.0f} s, {frames / seconds:.0f} frames/s "
              f"shown. Average: {sum(times) / len(times):.0f} ms on the board, "
              f"{sum(delays) / len(delays) * 1000:.0f} ms from picture to answer.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--board", choices=["sim", "ssh"], default="ssh")
    parser.add_argument("--target", default="debian@192.168.7.2", help="ssh user@address of the board")
    parser.add_argument("--install", action="store_true", help="copy the programs to the board first")
    parser.add_argument("--source", default="0", help="camera number, or a video file")
    parser.add_argument("--object", default="person", help="what lights the LED; see models/labels.txt")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--model", default="models/model.tflite",
                        help="path inside the project folder, with / between the parts")
    parser.add_argument("--no-window", action="store_true", help="print results only")
    args = parser.parse_args()

    try:
        capture = open_source(args.source)
        try:
            print("Starting the detector...", flush=True)
            if args.install and args.board == "ssh":
                install(args.target)
            detector = start(args.board, args.target,
                             ["--object", args.object, "--threshold", str(args.threshold),
                              "--model", args.model])
            try:
                print("Running. Press Ctrl+C to stop." if args.no_window
                      else "Running. Press Q in the video window to stop.", flush=True)
                watch(args, detector, capture)
            finally:
                detector.close()
        finally:
            capture.release()
    except BoardError as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()

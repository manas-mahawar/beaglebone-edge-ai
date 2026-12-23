#!/usr/bin/env python3
"""Controls the BeagleBone's four user LEDs. Runs ON the board (standard library only).

    python3 led_agent.py on all
    python3 led_agent.py off 0 2
    python3 led_agent.py blink all --interval 0.2
    python3 led_agent.py stop
    python3 led_agent.py status

LED_ROOT overrides /sys/class/leds. The simulator uses that to run this same file
against ordinary folders on a laptop.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid

LED_ROOT = os.environ.get("LED_ROOT", "/sys/class/leds")
# One blink loop runs at a time. It keeps going only while this file holds its token,
# so any later command stops it by changing the file. No process killing needed.
TOKEN_FILE = os.path.join(
    LED_ROOT if "LED_ROOT" in os.environ else tempfile.gettempdir(), "led_agent.token"
)


def find_leds():
    """Return {0: path, ...}. Matches "beaglebone:green:usr0" and similar names."""
    leds = {}
    for name in os.listdir(LED_ROOT):
        match = re.search(r"usr([0-3])$", name)
        if match:
            leds[int(match.group(1))] = os.path.join(LED_ROOT, name)
    if not leds:
        sys.exit(f"No user LEDs found under {LED_ROOT}")
    return leds


def write(led_path, filename, value):
    with open(os.path.join(led_path, filename), "w") as f:
        f.write(str(value))


def read_brightness(led_path):
    with open(os.path.join(led_path, "brightness")) as f:
        return int(f.read().strip() or 0)


def set_token(token):
    with open(TOKEN_FILE, "w") as f:
        f.write(token)


def get_token():
    try:
        with open(TOKEN_FILE) as f:
            return f.read()
    except FileNotFoundError:
        return ""


def take_control(leds):
    """Stop any blink loop, and detach the LEDs from kernel triggers such as heartbeat."""
    was_blinking = bool(get_token())
    set_token("")
    if was_blinking:
        time.sleep(0.05)  # let the loop finish a round it has already started
    for path in leds.values():
        write(path, "trigger", "none")
        if was_blinking:
            write(path, "brightness", 0)  # do not leave LEDs lit in mid-blink


def blink_loop(leds, interval, token):
    state = 1
    while get_token() == token:
        for path in leds.values():
            write(path, "brightness", state)
        state = 1 - state
        time.sleep(interval)


def start_blinking(numbers, interval):
    token = uuid.uuid4().hex
    set_token(token)
    command = [sys.executable, os.path.abspath(__file__), "_loop", *map(str, numbers),
               "--interval", str(interval), "--token", token]
    # Detach fully, so that the SSH command that started the loop can return.
    options = {"start_new_session": True}
    if os.name == "nt":
        options = {"creationflags": subprocess.CREATE_NO_WINDOW}
    subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["on", "off", "blink", "stop", "status", "_loop"])
    parser.add_argument("leds", nargs="*", default=["all"], help="0 1 2 3, or all")
    parser.add_argument("--interval", type=float, default=0.5, help="seconds between changes")
    parser.add_argument("--token", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    available = find_leds()
    try:
        numbers = sorted(available) if "all" in args.leds else [int(n) for n in args.leds]
        chosen = {n: available[n] for n in numbers}
    except (ValueError, KeyError):
        parser.error(f"LEDs must be 'all' or some of {sorted(available)}")

    if args.action == "_loop":
        blink_loop(chosen, args.interval, args.token)
        return
    if args.action != "status":
        take_control(available)
    if args.action in ("on", "off"):
        for path in chosen.values():
            write(path, "brightness", 1 if args.action == "on" else 0)
    elif args.action == "blink":
        start_blinking(numbers, max(0.05, args.interval))
    elif args.action == "stop":
        for path in available.values():
            write(path, "brightness", 0)

    print(json.dumps({
        "leds": {f"usr{n}": read_brightness(path) for n, path in sorted(available.items())},
        "blinking": bool(get_token()),
    }))


if __name__ == "__main__":
    main()

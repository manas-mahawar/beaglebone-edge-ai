#!/usr/bin/env python3
"""Natural-language control of the BeagleBone's LEDs through a local LLM (Ollama).

    python host/assistant.py --board sim                  simulated board
    python host/assistant.py --board ssh                  real board at debian@192.168.7.2
    python host/assistant.py --board ssh "blink all lights quickly"
    python host/assistant.py --llm rules                  keyword matching, no Ollama needed
    python host/assistant.py --board ssh --camera 0 "is anyone there?"

Only --camera needs more than the standard library.
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request

from board import BoardError, SimulatedBoard, SshBoard

# 127.0.0.1 rather than "localhost", which Windows may first try over IPv6 and wait for.
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

SYSTEM_PROMPT = """You control four LEDs, numbered 0, 1, 2 and 3, on a circuit board.
Turn the user's request into one JSON command.

action:
- "on": turn LEDs on
- "off": turn LEDs off
- "blink": start blinking or flashing
- "stop": stop blinking or flashing
- "status": report the state of the LEDs
- "look": use the camera to see who or what is there
- "none": the request is not about the LEDs
leds: the LED numbers the user means. Use [0,1,2,3] for all, or when no LED is named.
speed: "slow", "normal" or "fast". Use "normal" unless the user mentions speed."""

EXAMPLES = [
    ("what is the capital of France?", {"action": "none", "leds": [], "speed": "normal"}),
    ("Turn on all lights", {"action": "on", "leds": [0, 1, 2, 3], "speed": "normal"}),
    ("switch off led 2", {"action": "off", "leds": [2], "speed": "normal"}),
    ("light up just led 3", {"action": "on", "leds": [3], "speed": "normal"}),
    ("flash all onboard lights rapidly", {"action": "blink", "leds": [0, 1, 2, 3], "speed": "fast"}),
    ("terminate the flashing sequence", {"action": "stop", "leds": [0, 1, 2, 3], "speed": "normal"}),
    ("is anybody in front of you?", {"action": "look", "leds": [], "speed": "normal"}),
    ("what do you see right now?", {"action": "look", "leds": [], "speed": "normal"}),
    ("did somebody just walk in?", {"action": "look", "leds": [], "speed": "normal"}),
    ("recommend a good book", {"action": "none", "leds": [], "speed": "normal"}),
]

ACTIONS = ["on", "off", "blink", "stop", "status", "look", "none"]
INTERVALS = {"slow": "1.0", "normal": "0.5", "fast": "0.1"}

# Ollama constrains the model's output to this schema, so the reply is always valid JSON.
SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ACTIONS},
        "leds": {"type": "array", "items": {"type": "integer", "enum": [0, 1, 2, 3]}},
        "speed": {"type": "string", "enum": list(INTERVALS)},
    },
    "required": ["action", "leds", "speed"],
}


def ask_ollama(text, model):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for question, answer in EXAMPLES:
        messages.append({"role": "user", "content": question})
        messages.append({"role": "assistant", "content": json.dumps(answer)})
    messages.append({"role": "user", "content": text})
    body = json.dumps({"model": model, "messages": messages, "format": SCHEMA,
                       "stream": False, "options": {"temperature": 0}}).encode()
    request = urllib.request.Request(OLLAMA_URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(json.load(response)["message"]["content"])


def ask_rules(text, model=None):
    """A baseline without AI. Compare it with the LLM to see what the LLM adds."""
    words = text.lower()
    if re.search(r"\b(stop|terminate|halt)\b", words):
        action = "stop"
    elif re.search(r"\b(blink|flash)", words):
        action = "blink"
    elif re.search(r"\b(see|look|camera|anyone|anybody|someone|somebody)\b", words):
        action = "look"
    elif re.search(r"\boff\b", words):
        action = "off"
    elif re.search(r"\bon\b", words):
        action = "on"
    elif re.search(r"\b(status|state)\b", words):
        action = "status"
    else:
        action = "none"
    speed = "fast" if re.search(r"rapid|fast|quick", words) else "slow" if "slow" in words else "normal"
    return {"action": action, "leds": [int(n) for n in re.findall(r"\b[0-3]\b", words)], "speed": speed}


def to_arguments(command):
    """Check the model's command and turn it into led_agent.py arguments, or ["look"].

    Model output is never passed to a shell as it is: only these known words get through.
    """
    action = command.get("action")
    if action not in ACTIONS or action == "none":
        return None
    if action in ("stop", "status", "look"):
        return [action]
    leds = sorted({n for n in command.get("leds", []) if n in (0, 1, 2, 3)})
    arguments = [action, *(map(str, leds) if leds else ["all"])]
    if action == "blink":
        arguments += ["--interval", INTERVALS.get(command.get("speed"), "0.5")]
    return arguments


def show(state):
    lights = "  ".join(f"{name} {'●' if value else '○'}" for name, value in state["leds"].items())
    return lights + ("   (blinking)" if state["blinking"] else "")


def describe(seen):
    if not seen:
        return "Nothing I recognise."
    things = ", ".join(f"{label} x {count}" for label, count in seen.items())
    return ("Yes, someone is there. " if "person" in seen else "No person found. ") + f"I see: {things}."


def handle(text, ask, model, board, look=None):
    started = time.perf_counter()
    command = ask(text, model)
    thought = time.perf_counter()
    print(f"  model said : {json.dumps(command)}")
    arguments = to_arguments(command)
    if arguments is None:
        print("  no LED command in that request, so nothing was sent")
        return
    if arguments == ["look"]:
        if look is None:
            print("  that needs the camera: start again with --camera to allow it")
            return
        print("  looking through the camera...", flush=True)
        print(f"  answer     : {describe(look())}")
        print(f"  time       : model {thought - started:.2f} s, "
              f"camera and board {time.perf_counter() - thought:.2f} s")
        return
    print(f"  sent       : led_agent.py {' '.join(arguments)}")
    state = board.send(arguments)
    print(f"  board      : {show(state)}")
    print(f"  time       : model {thought - started:.2f} s, board {time.perf_counter() - thought:.2f} s")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="*", help="one request; leave out for an interactive prompt")
    parser.add_argument("--board", choices=["sim", "ssh"], default="sim")
    parser.add_argument("--target", default="debian@192.168.7.2", help="ssh user@address of the board")
    parser.add_argument("--sudo", action="store_true", help="run the agent with sudo on the board")
    parser.add_argument("--install", action="store_true", help="copy led_agent.py to the board first")
    parser.add_argument("--llm", choices=["ollama", "rules"], default="ollama")
    parser.add_argument("--model", default="llama3.2:1b")
    parser.add_argument("--camera", nargs="?", const="0", metavar="SOURCE",
                        help="allow questions about what the camera sees; SOURCE is a camera "
                             "number, a photo or a video (default: camera 0)")
    args = parser.parse_args()

    ask = ask_ollama if args.llm == "ollama" else ask_rules
    board = SimulatedBoard() if args.board == "sim" else SshBoard(args.target, args.sudo)
    look = None
    if args.camera:
        import camera  # needs OpenCV, which the rest of the assistant does not
        look = lambda: camera.look(args.board, args.target, args.camera)  # noqa: E731
    try:
        if args.install and args.board == "ssh":
            board.install()
            if args.camera:
                camera.install(args.target)
        if args.text:
            handle(" ".join(args.text), ask, args.model, board, look)
            return
        print("Type a request such as 'blink all lights quickly'. Type 'quit' to leave.")
        while (text := input("> ").strip()) not in ("quit", "exit"):
            if text:
                try:
                    handle(text, ask, args.model, board, look)
                except BoardError as error:
                    print(f"  board error: {error}")
    except (EOFError, KeyboardInterrupt):
        print()
    except BoardError as error:
        sys.exit(f"Board error: {error}")
    except urllib.error.URLError as error:
        sys.exit(f"Could not get an answer from Ollama ({error}). Is it running, and did you run "
                 f"'ollama pull {args.model}'?")


if __name__ == "__main__":
    main()

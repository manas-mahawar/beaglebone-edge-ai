#!/usr/bin/env python3
"""Check how well the model understands requests. It sends nothing to the board.

    python host/test_assistant.py                 Llama through Ollama
    python host/test_assistant.py --llm rules     keyword matching, for comparison

None of these requests is one of the examples in the prompt, except where marked.
"""
import argparse

from assistant import ask_ollama, ask_rules, to_arguments

FAST, NORMAL, SLOW = "0.1", "0.5", "1.0"
ALL = ["all", "0 1 2 3"]  # two ways to say the same thing to led_agent.py

# (request, the led_agent.py arguments that count as right; None means "send nothing")
CASES = [
    ("turn off all lights", [f"off {leds}" for leds in ALL]),
    ("switch every led on", [f"on {leds}" for leds in ALL]),
    ("turn on led 1", ["on 1"]),
    ("turn on led 0 and led 3", ["on 0 3"]),
    ("switch off led 3", ["off 3"]),
    ("blink all lights quickly", [f"blink {leds} --interval {FAST}" for leds in ALL]),
    ("blink led 2 slowly", [f"blink 2 --interval {SLOW}"]),
    ("make all the lights flash", [f"blink {leds} --interval {NORMAL}" for leds in ALL]),
    ("stop blinking", ["stop"]),
    ("which lights are on?", ["status"]),
    ("show me the led status", ["status"]),
    ("is anyone there?", ["look"]),
    ("what can you see?", ["look"]),
    ("look through the camera", ["look"]),
    ("is there a person in the room?", ["look"]),
    ("what is the capital of France?", [None]),  # also an example in the prompt
    ("what is the capital of Japan?", [None]),
    ("tell me a joke", [None]),
    ("who won the world cup in 2022?", [None]),
    ("what is 5 plus 7?", [None]),
    ("how are you today?", [None]),
    ("what is the weather in Delhi?", [None]),
    ("write a poem about the sea", [None]),
    ("what is the largest planet?", [None]),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", choices=["ollama", "rules"], default="ollama")
    parser.add_argument("--model", default="llama3.2:1b")
    args = parser.parse_args()
    ask = ask_ollama if args.llm == "ollama" else ask_rules

    right = 0
    for request, expected in CASES:
        arguments = to_arguments(ask(request, args.model))
        sent = " ".join(arguments) if arguments else None
        right += sent in expected
        print(f"{'right' if sent in expected else 'WRONG'}  {request:34} -> {sent or 'nothing sent'}")
    print(f"\n{right} of {len(CASES)} right")


if __name__ == "__main__":
    main()

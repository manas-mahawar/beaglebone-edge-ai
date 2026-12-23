"""Two interchangeable boards: a real BeagleBone over SSH, and a simulated one.

Both run the same board/led_agent.py, so what works on one works on the other.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
AGENT = PROJECT / "board" / "led_agent.py"
REMOTE_AGENT = "led_agent.py"  # in the board user's home folder


class BoardError(RuntimeError):
    pass


def _run(command, **kwargs):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=20, **kwargs)
    except subprocess.TimeoutExpired:
        raise BoardError("The board did not answer within 20 seconds.")
    if result.returncode != 0:
        raise BoardError(result.stderr.strip() or f"exit code {result.returncode}")
    return result.stdout


class SimulatedBoard:
    """Folders on this computer stand in for /sys/class/leds."""

    def __init__(self, root=PROJECT / "sim_leds"):
        self.root = Path(root)
        for n in range(4):
            # Windows does not allow ":" in file names, so the names use "-" here.
            led = self.root / f"beaglebone-green-usr{n}"
            led.mkdir(parents=True, exist_ok=True)
            for name, value in (("brightness", "0"), ("trigger", "none")):
                if not (led / name).exists():
                    (led / name).write_text(value)

    def send(self, arguments):
        env = {**os.environ, "LED_ROOT": str(self.root)}
        return json.loads(_run([sys.executable, str(AGENT), *arguments], env=env))


class SshBoard:
    """The real board. Uses the ssh program, so keys and ~/.ssh/config apply."""

    def __init__(self, target="debian@192.168.7.2", sudo=False):
        self.target = target
        self.prefix = ["sudo", "-n"] if sudo else []

    def install(self):
        _run(["scp", "-o", "BatchMode=yes", str(AGENT), f"{self.target}:{REMOTE_AGENT}"])

    def send(self, arguments):
        # arguments come from assistant.to_arguments, which only lets known words through.
        remote = " ".join([*self.prefix, "python3", REMOTE_AGENT, *arguments])
        # BatchMode makes ssh fail instead of stopping to ask for a password.
        return json.loads(_run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                                self.target, remote]))

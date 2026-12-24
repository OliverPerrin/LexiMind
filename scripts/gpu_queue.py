"""Run a resumable GPU command only while nobody else needs the card (Linux or WSL).

    python scripts/gpu_queue.py --log outputs/queue.log --lock ~/other-project/gpu.lock -- \\
        python scripts/research.py merge-study run outputs/merge-study/v2 --device cuda

The command starts once the card has been idle for ``--idle-minutes``. It is stopped within
seconds when another process opens the GPU or takes one of the ``--lock`` files, and starts
again after the next idle spell, until it exits by itself. The locks are only ever read, so
jobs that queue on them never wait for this one. GPU use by Windows programs shows up only as
memory and utilisation, which delay a start but do not stop a running command.

Exit status: the command's own, or 75 if the deadline passed first.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

GAVE_UP = 75
GPU_DEVICES = ("/dev/dxg", "/dev/nvidia0")
SMI = ("nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi")


def lock_held(path: Path, table: Path = Path("/proc/locks")) -> bool:
    """Whether any process holds a lock on the file, without touching the lock."""
    if not path.exists():
        return False
    inode = f":{path.stat().st_ino} "
    return any(inode in line for line in table.read_text().splitlines())


def gpu_user(own_session: int, proc: Path = Path("/proc")) -> str | None:
    """A process outside our session that has the GPU open, if there is one."""
    for process in proc.glob("[0-9]*"):
        try:
            # The session is the fourth field after the parenthesised command name.
            name, _, fields = (process / "stat").read_text().rpartition(")")
            if int(fields.split()[3]) == own_session or name.endswith("(nvidia-smi"):
                continue  # Looking at the card is not using it.
            if any(os.readlink(fd) in GPU_DEVICES for fd in (process / "fd").iterdir()):
                command = (process / "cmdline").read_text().replace("\0", " ").strip()
                return f"process {process.name}: {command[:120]}"
        except (OSError, IndexError, ValueError):
            continue  # The process ended or belongs to another user.
    return None


def card_load() -> str | None:
    """Why the card does not look idle, or None; catches users that /proc cannot show."""
    for command in SMI:
        try:
            query = [command, "--query-gpu=memory.used,utilization.gpu"]
            shown = subprocess.run(
                [*query, "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            memory, load = (int(value) for value in shown.stdout.splitlines()[0].split(","))
        except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
            continue
        return f"card shows {memory} MiB and {load}% use" if memory > 2000 or load > 20 else None
    return "nvidia-smi gave no reading"


def run_until_needed(
    command: list[str], needed: Callable[[int], str | None], say: Callable[[str], None]
) -> int | None:
    """Run the command; None means it was stopped because someone else needs the card."""
    child = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    assert child.stdout is not None
    output = child.stdout
    reader = threading.Thread(target=lambda: [say(line.rstrip()) for line in output], daemon=True)
    reader.start()
    reason = None
    try:
        while child.poll() is None and reason is None:
            time.sleep(2)
            reason = needed(child.pid)
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
    reader.join(5)
    if reason is not None:
        say(f"STOPPED for {reason}")
        return None
    return child.returncode


def queue(
    busy: Callable[[], str | None],
    launch: Callable[[], int | None],
    say: Callable[[str], None],
    idle: float,
    deadline: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Launch after every idle spell until the command finishes or the deadline passes."""
    begun, quiet_since, was_busy = clock(), None, None
    while clock() - begun < deadline:
        reason = busy()
        if reason is not None:
            if not was_busy:
                say(f"WAITING for {reason}")
            quiet_since, was_busy = None, True
        elif quiet_since is None:
            quiet_since, was_busy = clock(), False
        elif clock() - quiet_since >= idle:
            say("STARTED")
            status = launch()
            if status is not None:
                say(f"FINISHED with status {status}")
                return status
            quiet_since, was_busy = None, None
            continue
        sleep(15)
    say("GAVE UP at the deadline")
    return GAVE_UP


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a GPU command only while the card is idle")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--lock", type=Path, action="append", default=[], help="Repeatable")
    parser.add_argument("--idle-minutes", type=float, default=10)
    parser.add_argument("--deadline-hours", type=float, default=72)
    parser.add_argument("command", nargs="+", help="Put -- before the command")
    args = parser.parse_args()
    locks = [path.expanduser() for path in args.lock]

    def needed(session: int) -> str | None:
        held = next((path for path in locks if lock_held(path)), None)
        return f"lock {held}" if held else gpu_user(session)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("a", buffering=1) as log:

        def say(text: str) -> None:
            log.write(f"{time.strftime('%m-%d %H:%M:%S')} {text}\n")

        return queue(
            busy=lambda: needed(os.getsid(0)) or card_load(),
            launch=lambda: run_until_needed(args.command, needed, say),
            say=say,
            idle=args.idle_minutes * 60,
            deadline=args.deadline_hours * 3600,
        )


if __name__ == "__main__":
    sys.exit(main())

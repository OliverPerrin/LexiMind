"""Run a resumable GPU command only while nobody else needs the card (Linux or WSL).

    python scripts/gpu_queue.py --log outputs/queue.log --lock ~/other-project/gpu.lock -- \\
        python scripts/research.py merge-study run outputs/merge-study/v2 --device cuda

The command starts once the card has been idle for ``--idle-minutes``. It is stopped within
seconds when another process opens the GPU or takes one of the ``--lock`` files, and starts
again after the next idle spell, until it exits by itself. The locks are only ever read, so
jobs that queue on them never wait for this one. Stopping the queue stops the command too.

Windows programs and other users' processes show up only as memory and utilisation. Those
delay a start but do not stop a running command.

Exit status: the command's own, or 75 if the deadline passed first.
"""

from __future__ import annotations

import argparse
import ctypes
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


def lock_held(path: Path, proc: Path = Path("/proc")) -> bool:
    """Whether any process holds a lock on the file, without touching the lock."""
    try:
        inode = f":{path.stat().st_ino} "
    except OSError:
        return False
    if inode in (proc / "locks").read_text():
        return True
    # The table omits locks whose taker has exited, as in `exec 9>lock; flock 9`. The process
    # that still has the file open lists them.
    for info in proc.glob("[0-9]*/fdinfo/*"):
        try:
            if any(inode in line for line in info.read_text().splitlines() if "lock:" in line):
                return True
        except OSError:
            continue
    return False


def gpu_user(own_session: int, proc: Path = Path("/proc")) -> str | None:
    """A process outside our session that has the GPU open, if there is one."""
    for process in proc.glob("[0-9]*"):
        try:
            # The session is the fourth field after the parenthesised command name.
            name, _, fields = (process / "stat").read_text().rpartition(")")
            if int(fields.split()[3]) == own_session or name.endswith("(nvidia-smi"):
                continue  # Looking at the card is not using it.
            files = list((process / "fd").iterdir())
        except (OSError, IndexError, ValueError):
            continue  # The process ended or belongs to another user.
        for file in files:
            try:
                if os.readlink(file) not in GPU_DEVICES:
                    continue
                command = (process / "cmdline").read_text(errors="replace")
            except OSError:
                continue  # This file was closed during the scan.
            return f"process {process.name}: {command.replace(chr(0), ' ').strip()[:120]}"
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


def _stop_group(child: subprocess.Popen, grace: float = 5) -> None:
    """End the command and everything it started, including workers that ignore SIGTERM."""
    for number in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(child.pid, number)
        except (ProcessLookupError, PermissionError):  # Nothing is left to stop.
            break
        if number == signal.SIGTERM and child.poll() is None:
            try:
                child.wait(grace)
            except subprocess.TimeoutExpired:
                pass
    child.wait()


def _die_with_queue() -> None:
    """Linux ends the command even if the queue itself is killed outright."""
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


def run_until_needed(
    command: list[str],
    needed: Callable[[int], str | None],
    say: Callable[[str], None],
    poll: float = 2,
) -> int | None:
    """Run the command; None means it was stopped because someone else needs the card."""
    child = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
        preexec_fn=_die_with_queue if sys.platform == "linux" else None,
    )
    assert child.stdout is not None
    output = child.stdout

    def copy_output() -> None:
        for line in output:
            try:
                say(line.rstrip())
            except OSError:
                pass  # Keep reading: a full pipe would block the command on the GPU.

    reader = threading.Thread(target=copy_output, daemon=True)
    reader.start()
    reason = None
    try:
        while child.poll() is None and reason is None:
            time.sleep(poll)
            reason = needed(child.pid)
        finished = child.poll()
    finally:
        _stop_group(child)
    reader.join(5)
    if finished is None:
        say(f"STOPPED for {reason}")
    return finished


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
            if status == 0 or (status is not None and busy() is None):
                say(f"FINISHED with status {status}")
                return status
            if status is not None:  # For example, another job took the memory first.
                say(f"FAILED with status {status} while the card was in use; will try again")
            quiet_since, was_busy = None, None
            continue
        sleep(min(15, max(idle, 0.1)))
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
    for number in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(number) != signal.SIG_IGN:  # nohup ignores SIGHUP on purpose.
            signal.signal(number, lambda received, _: sys.exit(128 + received))

    def needed(session: int) -> str | None:
        held = next((path for path in locks if lock_held(path)), None)
        return f"lock {held}" if held else gpu_user(session)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("a", buffering=1) as log:

        def say(text: str) -> None:
            log.write(f"{time.strftime('%m-%d %H:%M:%S')} {text}\n")

        return queue(
            busy=lambda: needed(-1) or card_load(),
            launch=lambda: run_until_needed(args.command, needed, say),
            say=say,
            idle=args.idle_minutes * 60,
            deadline=args.deadline_hours * 3600,
        )


if __name__ == "__main__":
    sys.exit(main())

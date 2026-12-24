"""The GPU queue starts only after real idle spells and gives way to other work."""

import sys

from scripts.gpu_queue import GAVE_UP, gpu_user, lock_held, queue, run_until_needed


def play(busy_at, results, deadline=6 * 3600.0):
    """Run the queue against a simulated clock; each launch takes ten minutes."""
    now, log, launches = [0.0], [], []

    def launch():
        launches.append(now[0])
        now[0] += 600
        return results.pop(0)

    status = queue(
        busy=lambda: "another job" if busy_at(now[0]) else None,
        launch=launch,
        say=log.append,
        idle=1200,
        deadline=deadline,
        clock=lambda: now[0],
        sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
    )
    return status, launches, log


def test_short_gaps_do_not_start_the_command_and_a_stopped_one_starts_again():
    # Busy for an hour, idle for ten minutes, busy until two hours, then free.
    status, launches, log = play(lambda t: t < 3600 or 4200 < t < 7200, [None, 0])
    assert status == 0 and len(launches) == 2
    assert launches[0] >= 7200 + 1200
    assert launches[1] >= launches[0] + 600 + 1200  # A full idle spell again after giving way.
    assert log.count("STARTED") == 2 and log[-1] == "FINISHED with status 0"


def test_failures_are_reported_once_and_a_busy_card_ends_at_the_deadline():
    assert play(lambda t: False, [3])[0] == 3
    status, launches, log = play(lambda t: True, [])
    assert status == GAVE_UP and not launches and log[-1].startswith("GAVE UP")


def test_command_output_is_logged_and_the_command_stops_when_the_card_is_needed():
    log = []
    done = [sys.executable, "-c", "print('hello')"]
    assert run_until_needed(done, lambda session: None, log.append) == 0
    assert "hello" in log
    waiting = [sys.executable, "-c", "import time; time.sleep(60)"]
    assert run_until_needed(waiting, lambda session: "a test", log.append) is None
    assert log[-1] == "STOPPED for a test"


def test_other_gpu_processes_are_found_and_our_own_session_is_not(tmp_path):
    def process(pid, session, device, name="odd) name"):
        folder = tmp_path / str(pid)
        (folder / "fd").mkdir(parents=True)
        (folder / "stat").write_text(f"{pid} ({name}) S 1 {pid} {session} 0")
        (folder / "cmdline").write_text("server\0--port\0")
        (folder / "fd" / "3").symlink_to(device)

    process(10, 10, "/dev/null")
    process(20, 77, "/dev/dxg")
    process(30, 30, "/dev/dxg", name="nvidia-smi")  # Looking at the card is not using it.
    assert gpu_user(77, tmp_path) is None
    assert gpu_user(5, tmp_path) == "process 20: server --port"


def test_locks_are_read_from_the_kernel_table(tmp_path):
    lock, table = tmp_path / "gpu.lock", tmp_path / "locks"
    table.write_text("")
    assert not lock_held(lock, table)
    lock.touch()
    assert not lock_held(lock, table)
    table.write_text(f"1: FLOCK  ADVISORY  WRITE 9 08:30:{lock.stat().st_ino} 0 EOF\n")
    assert lock_held(lock, table)

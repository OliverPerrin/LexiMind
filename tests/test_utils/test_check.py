"""The parallel check runner covers every test file and reports every failure."""

import sys
from pathlib import Path

from scripts.check import ROOT, STUDY, commands, main


def test_every_test_file_runs_in_exactly_one_group():
    groups = []
    for command in commands().values():
        paths = {ROOT / part for part in command if part.startswith("tests/")}
        if not paths:
            continue
        ignored = {ROOT / part.split("=")[1] for part in command if part.startswith("--ignore=")}
        files = {path for path in paths if path.is_file()}
        files |= {file for path in paths for file in path.rglob("test_*.py")}
        groups.append(files - ignored)
    every = set((ROOT / "tests").rglob("test_*.py"))
    assert sum(len(files) for files in groups) == len(every)
    assert set().union(*groups) == every and ROOT / STUDY in every


def test_new_test_folders_and_files_join_the_last_group(tmp_path: Path):
    (tmp_path / "tests/test_new").mkdir(parents=True)
    (tmp_path / "tests/test_alone.py").touch()
    last = list(commands(tmp_path).values())[-1]
    assert {"tests/test_new", "tests/test_alone.py"} <= set(last)


def test_one_failure_fails_the_run_and_shows_its_output(capsys):
    checks = {
        "good": [sys.executable, "-c", "print('fine')"],
        "bad": [sys.executable, "-c", "print('the reason'); raise SystemExit(3)"],
    }
    assert main(checks) == 1
    shown = capsys.readouterr().out
    assert "    the reason" in shown and "failed: bad" in shown and "good: fine" in shown
    assert main({"good": checks["good"]}) == 0

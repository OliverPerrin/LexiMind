"""Run every local check at once: lint, formatting, types and the whole test suite.

    python scripts/check.py

The test groups are separate processes, so nothing is skipped and the wait is the slowest
group instead of the sum. The exit code is 0 only if everything passed.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = "tests/test_research/test_merge_study.py"
# Groups that take about equally long. Tests not named here always join the last group.
TEST_GROUPS = {
    "tests: merge study": [STUDY],
    "tests: research, catalogue": ["tests/test_research", "tests/test_catalog"],
    "tests: data, utilities": ["tests/test_data", "tests/test_utils"],
}
FAILURE_LINES = 60


def commands(root: Path = ROOT) -> dict[str, list[str]]:
    named = {path for paths in TEST_GROUPS.values() for path in paths}
    found = [path for path in (root / "tests").glob("test_*") if path.is_dir() or path.suffix]
    rest = sorted({path.relative_to(root).as_posix() for path in found} - named)
    python = [sys.executable, "-m"]
    checks = {
        "ruff": [*python, "ruff", "check", "."],
        "formatting": [*python, "ruff", "format", "--check", "."],
        "mypy": [*python, "mypy", "src/", "--ignore-missing-imports"],
    }
    for name, paths in (TEST_GROUPS | {"tests: everything else": rest}).items():
        # Parallel groups must not rewrite one shared cache directory.
        command = [*python, "pytest", "-q", "--tb=short", "-p", "no:cacheprovider", *paths]
        checks[name] = command if STUDY in paths else [*command, f"--ignore={STUDY}"]
    return checks


def run(command: list[str]) -> tuple[int, str, float]:
    started = time.perf_counter()
    # Several groups share the processor, so none may start a thread for every core.
    env = os.environ | {"OMP_NUM_THREADS": "2"}
    done = subprocess.run(
        command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    return done.returncode, done.stdout.strip(), time.perf_counter() - started


def main(checks: dict[str, list[str]] | None = None) -> int:
    checks = commands() if checks is None else checks
    started, failed = time.perf_counter(), []
    with ThreadPoolExecutor(len(checks)) as pool:
        running = {pool.submit(run, command): name for name, command in checks.items()}
        for future in as_completed(running):
            name, (code, output, seconds) = running[future], future.result()
            lines = output.splitlines() or [""]
            print(f"{'FAIL' if code else 'ok':4} {seconds:5.1f}s  {name}: {lines[-1]}", flush=True)
            if code:
                failed.append(name)
                print("\n".join(f"    {line}" for line in lines[-FAILURE_LINES:]), flush=True)
    outcome = f"failed: {', '.join(failed)}" if failed else "all passed"
    print(f"{len(checks)} checks in {time.perf_counter() - started:.1f}s, {outcome}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

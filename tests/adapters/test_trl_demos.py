"""A TRL demo, run end to end. A demo that rots is worse than no demo.

``tests/test_example_demo.py`` does this for the stdlib demo and stays in the fast
suite; this one needs torch, so it lives here behind ``-m trl``.

It runs in a **subprocess**, for the same reason the stdlib demo's test does: the adoption
path a reader follows is ``python examples/<name>.py``, and an in-process import
would not exercise the interpreter start, the argument parsing, or the receipt
that gets printed at the end. The assertions are about the *claims the demo makes
on stdout*: a demo whose receipt stops saying what it is shipped as saying has
rotted even when the exit code is 0.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("trl")

pytestmark = pytest.mark.trl

REPO = Path(__file__).resolve().parents[2]


def _run(script: str, *args: str) -> tuple[str, float]:
    started = time.perf_counter()
    result = subprocess.run(
        [sys.executable, str(REPO / "examples" / script), *args],
        capture_output=True,
        text=True,
        cwd=REPO,
        check=False,
    )
    elapsed = time.perf_counter() - started
    assert result.returncode == 0, f"{script} failed:\n{result.stdout}\n{result.stderr}"
    return result.stdout, elapsed


def test_guard_my_run_guarded_actually_stops_the_run(tmp_path):
    """The same fault, the same predicate, one rung up."""
    stdout, elapsed = _run(
        "guard_my_run.py", "--guard", "--steps", "20", "--fault-at", "10",
        "--out", str(tmp_path),
    )
    assert elapsed < 300, f"demo took {elapsed:.1f}s"
    assert "mode=guard" in stdout
    assert "HALT emitted at step 10" in stdout
    assert "terminal status                halted" in stdout
    assert "run stopped at step      10  of 20" in stdout
    assert (tmp_path / "guard_my_run_armed.jsonl").exists()

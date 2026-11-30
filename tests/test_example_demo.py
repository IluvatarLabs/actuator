"""The shipped demo must keep working, and keep being honest.

A demo that silently rots is worse than no demo. This runs
``examples/synthetic_run.py`` end to end in a subprocess (so it also re-proves
the zero-torch property under a real interpreter start) and checks the emitted
JSONL trace, not just the exit code.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
DEMO = REPO / "examples" / "synthetic_run.py"
TRACE = REPO / "examples" / "out" / "synthetic_run.jsonl"


@pytest.fixture(scope="module")
def demo_run():
    started = time.perf_counter()
    result = subprocess.run(
        [sys.executable, str(DEMO)], capture_output=True, text=True, cwd=REPO, check=False
    )
    elapsed = time.perf_counter() - started
    assert result.returncode == 0, f"demo failed:\n{result.stdout}\n{result.stderr}"
    events = [json.loads(line) for line in TRACE.read_text().splitlines()]
    return {"stdout": result.stdout, "elapsed": elapsed, "events": events}


def test_demo_retunes_and_tracks(demo_run):
    """The retunes come from the demo's PROBE windows: the RETUNE gate refuses a
    window that does not identify tau, and a regulating loop does not excite its
    plant. The PI is dormant while a window owns the knob, so those ticks carry no
    error to score."""
    events = demo_run["events"]
    retunes = [e for e in events if e["kind"] == "controller.retune"]
    assert len(retunes) > 10, "SIMC never re-tuned on a 400x drifting plant"
    # the gains fall by orders of magnitude as the plant gain rises
    assert retunes[-1]["payload"]["k_p"] < retunes[0]["payload"]["k_p"] / 100.0
    assert abs(retunes[-1]["payload"]["K"]) > 100 * abs(retunes[0]["payload"]["K"])

    pi_records = [
        e for e in events
        if e["kind"] == "controller.decision" and e["payload"].get("kind") == "pi"
        and not e["payload"].get("held") and not e["payload"].get("dormant")
    ]
    assert pi_records, "no PI decision records in the trace"
    tail = pi_records[-200:]
    mean_abs_error = sum(abs(r["payload"]["error"]) for r in tail) / len(tail)
    assert mean_abs_error < 0.05, f"demo did not hold its setpoint (|e|={mean_abs_error:.4f})"

"""``python -m actuator.contract.simdemo`` — the closed-loop journey, asserted on its trace.

This pins an ordinary installed command whose record shows the full ladder:
applied ACTIVE writes, an audited shadow->active promotion, and a guardrail-driven
rollback — and that it says SIMULATION out loud instead of implying a model was
steered.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp("simdemo")
    proc = subprocess.run(
        [sys.executable, "-m", "actuator.contract.simdemo", "--out", str(out)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    record = out / "simdemo.jsonl"
    rows = [json.loads(line) for line in record.read_text().strip().split("\n")]
    return {"out": out, "stdout": proc.stdout, "rows": rows, "record": record}


def test_active_writes_were_actually_applied_to_the_plant(demo):
    applied = [
        r
        for r in demo["rows"]
        if r.get("type") == "decision"
        and r.get("mode") == "active"
        and r["controller"]["id"] == "anchor_pi"
        for w in r["decision"]["writes"]
        if w["suppressed_by"] is None
    ]
    assert len(applied) > 100, (
        "the thermostat must demonstrably steer: this is the differentiator, "
        "and it must be visible"
    )

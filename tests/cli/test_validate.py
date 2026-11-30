"""``actuator validate`` — the dry preflight.

The command exists so the answer to "will this recipe run?" costs no GPU, no
model download and no training step. Two properties make that real: it must reach
a verdict without importing a trainer stack, and its refusals must be the *same*
refusals the run would produce, named at the same keys.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from actuator.cli import main

DATA = Path(__file__).resolve().parents[2] / "examples" / "data"

ANCHORED = f"""
run:
  id: anchored
model: tiny
transform:
  kind: dpo
  dataset: {DATA / "tiny-dpo.jsonl"}
budget:
  steps: 20
preserve:
  - probe: gsm8k-mini
    setpoint: within 3% of baseline
    sensor: probe.drift/mse
  - probe: format-invariants
    setpoint: no-regression
controllers:
  anchor:
    law: pi
    mode: guard
    gains:
      k_p: 40.0
      k_i: 2.0
guardrails: [nan_halt]
report: out/
"""


def write(tmp_path, text, name="r.yaml"):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


# ---------------------------------------------------------------------------
# errors are errors, never tracebacks
# ---------------------------------------------------------------------------


def test_an_active_mode_downgrade_is_disclosed_rather_than_discovered_by_running(
    tmp_path, capsys
) -> None:
    """``mode: active`` is unreachable through the appliance and validate says so.

    Nothing in the recipe schema can assert a sensor qualification — deliberately,
    because a bare ``qualified: true`` would launder an ungated correlation into an
    authorisation — so the run always caps an ``active`` controller at ``guard``.
    A validate that rendered ``anchor  pi  mode=active`` with no note, or called the
    cap "host-conditional" when it is certain here, would leave an operator to discover
    the downgrade by running.
    """
    text = ANCHORED.replace("mode: guard", "mode: active")
    assert main(["validate", write(tmp_path, text)]) == 0
    out = capsys.readouterr().out
    assert "WILL be capped at guard" in out


# ---------------------------------------------------------------------------
# the no-ML-stack property
# ---------------------------------------------------------------------------


def test_validate_reaches_a_verdict_without_importing_torch(tmp_path) -> None:
    """Why pydantic and PyYAML are the base dependencies.

    Checking a recipe on a laptop with no trainer stack is a real product
    property, and the only way it stays true is if something asserts it. A lazy
    import added to the wrong module breaks this and nothing else.
    """
    path = write(tmp_path, ANCHORED)
    program = (
        "import sys\n"
        "from actuator.cli import main\n"
        f"code = main(['validate', {path!r}])\n"
        "heavy = sorted(m for m in ('torch','transformers','trl','datasets') "
        "if m in sys.modules)\n"
        "print('CODE=%d HEAVY=%s' % (code, ','.join(heavy)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    verdict = [ln for ln in result.stdout.splitlines() if ln.startswith("CODE=")]
    assert verdict, result.stdout + result.stderr
    assert verdict[0].endswith("HEAVY="), f"validate pulled in a trainer stack: {verdict[0]}"

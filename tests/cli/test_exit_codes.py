"""The CLI's exit codes: a defect in Actuator is a crash, never a refusal.

``actuator/cli/__init__.py`` promises: *"Every refusal this tool can anticipate — a
malformed document, a knob nothing can bind, a capability the host does not offer —
is caught and printed as one line naming the recipe key that caused it."* A genuine
bug in Actuator still raises.

``1`` is deliberately unused: if a blocked ship-gate and an uncaught ``TypeError``
both exited ``1``, they would be the same event to CI, and ``actuator run r.yaml &&
deploy`` could not distinguish "the gate said no" from "the tool fell over".
"""

from __future__ import annotations

from pathlib import Path

import yaml

from actuator.cli._main import (
    EXIT_CRASH,
    main,
)

DATA = Path(__file__).resolve().parents[2] / "examples" / "data"

RECIPE: dict = {
    "model": "tiny",
    "transform": {"kind": "dpo", "dataset": str(DATA / "tiny-dpo.jsonl")},
    "budget": {"steps": 4},
    "preserve": [
        {"probe": "gsm8k-mini", "setpoint": "within 3% of baseline", "sensor": "probe.drift/mse"},
        {"probe": "format-invariants", "setpoint": "no-regression"},
    ],
    "controllers": {"anchor": {"law": "pi", "mode": "guard", "gains": {"k_p": 40.0, "k_i": 2.0}}},
    "guardrails": ["nan_halt"],
    "report": "out/",
}


def write(tmp_path, **over):
    payload = {k: (v.copy() if isinstance(v, (dict, list)) else v) for k, v in RECIPE.items()}
    payload.update(over)
    path = tmp_path / "r.yaml"
    path.write_text(yaml.safe_dump(payload))
    return str(path)


# ---------------------------------------------------------------------------
# a defect is a crash, not a refusal
# ---------------------------------------------------------------------------


def test_an_internal_defect_exits_crash_and_prints_its_traceback(
    tmp_path, capsys, monkeypatch
) -> None:
    """A ``KeyError`` injected into a handler exits 3 and prints its traceback.

    Caught as a refusal, it would print ``error: 'internal_bug_key'`` and return
    **2**, the refusal code; a defect rendered as a polite refusal is
    indistinguishable from a rule working.
    """
    from actuator.cli import _main

    def boom(_args):
        raise KeyError("internal_bug_key")

    monkeypatch.setitem(_main.__dict__, "_cmd_validate", boom)
    code = main(["validate", write(tmp_path)])
    captured = capsys.readouterr()
    # `== EXIT_CRASH` is the binding assertion: a defect is exactly 3, and 4 is a
    # completed outcome.
    assert code == EXIT_CRASH
    assert "Traceback" in captured.err, "the traceback is printed, not swallowed"
    assert "INTERNAL ERROR" in captured.err
    assert "verdict is UNKNOWN" in captured.err

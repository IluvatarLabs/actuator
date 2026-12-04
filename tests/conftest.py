"""A synthetic run directory — one receipt, one append-only log, both real shapes.

Built by hand rather than by running training, so the fast suite stays millisecond-fast
with no trainer stack. The audit log matches :mod:`actuator.audit.log`'s row format:

* an ``outcome`` is a SEPARATE row keyed by ``ref_seq``, never a field on the
  decision it refers to;
* a **suppressed** write's ``applied`` is the knob's unchanged ``current`` value,
  not the request — so a fixture that set ``applied`` to the request would let a
  broken join look correct.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest


def _write_receipt_fixture(root: Path, payload: dict[str, Any]) -> None:
    """Write ``receipt.json`` and its digest file without eager heavy imports."""
    try:
        from actuator.audit.receipt import write_receipt

        write_receipt(root, payload)
        return
    except ModuleNotFoundError:
        pass
    target = root / "receipt.json"
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    target.write_text(encoded, encoding="utf-8")
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    (root / "receipt.json.sha256").write_text(f"{digest}  receipt.json\n", encoding="utf-8")


def _decision(
    seq: int,
    step: int,
    controller: str,
    mode: str,
    *,
    writes: list[dict[str, Any]] | None = None,
    verbs: list[dict[str, Any]] | None = None,
    suppressed_by: str | None = None,
    cause: str = "",
    inputs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "type": "decision",
        "v": 1,
        "seq": seq,
        "run_id": "brief-fixture",
        "branch_id": "main",
        "round": 0,
        "step_decided": step,
        "ts": 1000.0 + seq,
        "controller": {"id": controller, "version": "1.0", "state_digest": "sha256:abc"},
        "mode": mode,
        "counterfactual": "open_loop" if mode == "shadow" else None,
        "controller_state": None,
        "inputs": inputs
        or [{"name": "probe/kl", "value": 0.25, "as_of_step": step, "staleness": 0}],
        "internal": {"p_term": 0.1, "i_term": 0.02},
        "decision": {"writes": writes or [], "verbs": verbs or [], "effects": []},
        "suppressed_by": suppressed_by,
        "outcome": {
            "applied_at_step": None,
            "confirmed": None,
            "after_events": [],
            "ok": None,
            "error": None,
        },
        "cause": cause,
    }


def _write(knob: str, controller: str, *, current: float, applied: float, suppressed: str | None):
    return {
        "knob": knob,
        "controller": controller,
        "requested": 1.4,
        "slewed": 1.3,
        "clamped": 1.25,
        # As the write pipeline records it: a suppressed write's `applied` is the knob's
        # CURRENT value. The fixture reproduces that rather than the tidier lie.
        "applied": applied,
        "current": current,
        "mode": "shadow" if suppressed else "active",
        "phase": None,
        "suppressed_by": suppressed,
    }


@pytest.fixture(autouse=True, scope="module")
def _actuator_home(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Each test module's ``ACTUATOR_HOME`` is a folder of its own, so no test reads or writes the
    real ``~/Actuator``, where every run keeps the original model's measurements for the next.
    Module-wide, because module-scoped fixtures run flows too, and an autouse fixture applies first
    within its scope (pytest's fixture order)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ACTUATOR_HOME", str(tmp_path_factory.mktemp("actuator-home")))
        yield


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    """A report directory holding ``receipt.json`` and ``audit.jsonl``."""
    root = tmp_path / "run"
    root.mkdir()
    rows: list[dict[str, Any]] = [
        {
            "type": "note",
            "kind": "preflight",
            "seq": 0,
            "step": 0,
            "ts": 999.0,
            "run_id": "brief-fixture",
            "branch_id": "main",
            "verdict": "pass",
            "ok": True,
            "capped": {"preserve_kl": "guard"},
        },
        {
            "type": "note",
            "kind": "run.start",
            "seq": 1,
            "step": 0,
            "ts": 999.5,
            "run_id": "brief-fixture",
            "branch_id": "main",
        },
        # An APPLIED write: the schedule actuates (a feedforward stage has no
        # inputs, so preflight's cap on unqualified sensors has nothing to say about it).
        _decision(
            2,
            0,
            "clip_schedule",
            "active",
            writes=[_write("optim.max_grad_norm", "clip_schedule", current=0.0, applied=0.25, suppressed=None)],
            inputs=[],
            cause="active: clean",
        ),
        # A WITHHELD write: the closed loop is capped at guard and applies nothing.
        _decision(
            3,
            1,
            "preserve_kl",
            "shadow",
            writes=[_write("distill.weight", "preserve_kl", current=0.5, applied=0.5, suppressed="shadow")],
            suppressed_by="shadow",
            cause="error -0.0001 vs setpoint 0.0001",
        ),
        _decision(
            4,
            2,
            "preserve_kl",
            "shadow",
            writes=[_write("distill.weight", "preserve_kl", current=0.5, applied=0.5, suppressed="shadow")],
            suppressed_by="shadow",
            cause="error -0.0002 vs setpoint 0.0001",
        ),
        {
            "type": "note",
            "kind": "phase.change",
            "seq": 5,
            "step": 3,
            "ts": 1005.0,
            "run_id": "brief-fixture",
            "branch_id": "main",
            "from": "calibrate",
            "to": "observe",
        },
        # A verb, honoured, with its outcome patch arriving as a separate row.
        _decision(
            6,
            4,
            "cost_ceiling",
            "guard",
            verbs=[{"kind": "halt", "reason": "budget_fraction 0.9167 > 0.900"}],
            inputs=[
                {"name": "cost/budget_fraction", "value": 0.9167, "as_of_step": 4, "staleness": 0}
            ],
            cause="breach",
        ),
        {
            "type": "outcome",
            "seq": 7,
            "ref_seq": 6,
            "run_id": "brief-fixture",
            "branch_id": "main",
            "ts": 1007.0,
            "applied_at_step": 4,
            "confirmed": "host",
            "after_events": ["AFTER_HALT"],
            "ok": True,
            "error": None,
        },
        {
            "type": "note",
            "kind": "run.end",
            "seq": 8,
            "step": 4,
            "ts": 1008.0,
            "run_id": "brief-fixture",
            "branch_id": "main",
            "status": "halted",
        },
    ]
    (root / "audit.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8"
    )
    _write_receipt_fixture(root, _receipt())  # the receipt and its digest, as a run writes them
    return root


def _receipt() -> dict[str, Any]:
    return {
        "schema": "actuator.receipt/v1",
        "run": {
            "id": "brief-fixture",
            "seed": 0,
            "model": "tiny/model",
            "transform": "distill",
            "dataset": "examples/data/tiny-sft.jsonl",
            "backend": "trl",
            "budget_steps": 24,
            "compute": "local",
            "source": "recipe.yaml",
        },
        "flow": [
            {"name": "baseline", "status": "measured", "seconds": 1.5, "detail": "gsm8k-mini 0/64"},
            {"name": "steer + guard", "status": "halted", "seconds": 4.4, "detail": "22 steps"},
        ],
        "sensors": [
            {"registry": "probe.kl", "wire": "probe/kl", "variant": "", "origin": "preserve[0].sensor"}
        ],
        "probe_packs": {},
        "gains": {"preserve_kl": {"law": "pi", "k_p": 2.0, "k_i": 0.2, "source": "operator-supplied"}},
        "steered": ["gsm8k-mini"],
        "calibration": {"note": "resolved", "pv_range": {"gsm8k-mini": {"lo": 0.0, "hi": 1.0, "n": 5}}},
        "preserved": [
            {
                "probe": "gsm8k-mini",
                "declared": "within 3% of baseline",
                "kind": "relative",
                "reference": 0.5,
                "final": 0.49,
                "delta": -0.01,
                "target": 0.0001,
                "target_wire": "probe/kl",
                "target_unit": "nats",
                "tolerance": 0.03,
                "regulated": False,
                "met": True,
                "reason": "32/64 -> 31/64 (-0.010); no write was applied",
            },
            {
                "probe": "format-invariants",
                "declared": "no-regression",
                "kind": "no_regression",
                "reference": 0.17,
                "final": 0.11,
                "delta": -0.06,
                "target": None,
                "target_wire": "",
                "target_unit": "",
                "tolerance": 0.0,
                "regulated": False,
                "met": False,
                "reason": "11/64 -> 7/64 (-0.060)",
            },
        ],
        "traded": {
            "measured": True,
            "knobs": [
                {
                    "knob": "optim.max_grad_norm",
                    "envelope": [0.0, 1.0],
                    "default": 0.0,
                    "final": 1.0,
                    "writers": ["clip_schedule"],
                    "applied_writes": 10,
                    "shadow_writes": 0,
                    "origin": "controllers.clip_schedule.knob",
                },
                {
                    "knob": "distill.weight",
                    "envelope": [0.5, 2.0],
                    "default": 0.5,
                    "final": 0.5,
                    "writers": ["preserve_kl"],
                    "applied_writes": 0,
                    "shadow_writes": 16,
                    "origin": "controllers.preserve_kl.bounds",
                },
            ],
            "verbs_applied": {"halt": 1},
            "steps_run": 22,
            "budget_steps": 24,
            "wall_clock_seconds": 8.1,
            "properties_missed": ["format-invariants"],
            "properties_unmeasurable": [],
            "properties_regulated": [],
        },
        "interventions": [],
        "ship_gate": {
            "status": "blocked",
            "certified": False,
            "blocks_export": True,
            "tolerance": 0.0,
            "checks": [
                {"probe": "format-invariants", "verdict": "REGRESSED", "reason": "11/64 -> 7/64"}
            ],
            "reason": "a declared invariant regressed",
        },
        "export": {"performed": False, "blocked": True},
        "contract": {
            "status": "halted",
            "steps": 22,
            "budget": 24,
            "decision_records": 100,
            "applied_writes": {"clip_schedule": 10},
            "shadow_writes": {"preserve_kl": 16},
            "verbs_applied": {"halt": 1},
            "breaches": [],
            "capped": {"preserve_kl": "guard"},
        },
        "evidence": [],
    }

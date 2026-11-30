"""Fixtures for the AHC conformance battery.

The recipes here are the ones the battery drives. They are deliberately built
through :func:`actuator.contract.loader.build` rather than by hand: a conformance
suite that assembles its subject differently from the product is testing a
different system.
"""

from __future__ import annotations

import copy

import pytest

from actuator.contract._sim import FOPDTPlant
from actuator.contract.simhost import SimulatedPlantHost

# ---------------------------------------------------------------------------
# The reference recipe: one graph, an exciter handing its knob to a PI, a guardrail.
# ---------------------------------------------------------------------------

def _synthetic_qualification(probe: str) -> dict:
    """Correlation-gate evidence with its **samples**, for a declared-synthetic plant.

    The battery drives its PI at ``active``, which the sensor gate permits only for
    a qualified sensor — so this fixture has to declare one, with samples. A bare
    summary (``{"rho": -0.70, "n": 24}``, no ``p``, no data) is precisely the
    self-attestation the gate refuses for every host: nothing could recompute it,
    so ``qualified: true`` would mean only that someone typed it.

    These are real, monotone, recomputable samples that
    ``actuator.contract.qualify.check_gate`` genuinely passes. The plant is
    ``FOPDTPlant`` and is declared synthetic throughout the battery; **no claim is
    made that ``probe/drift`` predicts any capability of any model.** What the
    battery tests is the contract, and the contract needs a qualified signal to
    exist — not a true one.
    """
    return {
        "probe": f"synthetic-plant:{probe}",
        "samples": {
            # Frozen: innovations rho = -0.940, p = 1.9e-06, n = 13. Linear ramps
            # would be the co-trending vacuity the innovations gate refuses, and
            # this block names its plant.
            "sensor": [1.0, 0.7945, 0.5834, 0.2996, 0.036, -0.0144, -0.1756,
                       -0.4382, -0.6234, -0.8287, -1.0176, -1.2434, -1.4349,
                       -1.523],
            "target": [0.05, 0.2219, 0.4026, 0.6635, 0.9127, 0.9635, 1.1098,
                       1.3423, 1.4941, 1.6783, 1.8605, 2.051, 2.2224, 2.3055],
            "plant": {"model": "synthetic-conformance-plant",
                      "run_id": "battery-fixture"},
        },
    }


REFERENCE_CONFIG: dict = {
    # `objective_leverage` for the same reason `_synthetic_qualification` exists:
    # the battery drives its PI at `active`, and the contract door fails closed —
    # undeclared leverage caps feedback at guard, exactly as an unqualified
    # sensor would. The plant is declared synthetic throughout; no claim is made
    # about any real objective. What the battery tests is the contract, and the
    # contract needs a declared adversarial pairing to exist — not a true one.
    "run": {"id": "conformance", "objective_leverage": "adversarial"},
    "budget": {"total_optimizer_steps": 400},
    "phases": {"mode": "end_fraction", "spec": [["warm", 0.25], ["ramp", 0.9], ["gate", 1.0]]},
    "signals": {
        "probe/drift": {
            "mode": "host",
            "reduce": "mean",
            "unit": "l2",
            "qualified": True,
            "qualification": _synthetic_qualification("probe/drift"),
        },
        "probe/quality": {
            "mode": "host",
            "reduce": "rank0",
            "unit": "capability loss (lower is better)",
            "qualified": True,
            "qualification": _synthetic_qualification("probe/quality"),
        },
    },
    "knobs": {
        "loss.kl_weight": {
            "min": 0.0,
            "max": 5.0,
            "max_delta": 0.5,
            "deadband": 1e-4,
            "default": 0.0,
            "writers": [
                {"controller": "prbs", "phases": ["warm"]},
                {"controller": "anchor_pi", "phases": ["ramp", "gate"]},
            ],
        }
    },
    "controllers": {
        "prbs": {
            "kind": "exciter",
            "mode": "active",
            "phases": ["warm"],
            "knob": "loss.kl_weight",
            "window_phase": "warm",
            "window_frac": 1.0,
            "level_lo": 0.0,
            "level_hi": 3.0,
            "min_hold_steps": 5,
            "max_hold_steps": 12,
            "seed": 20260810,
        },
        "anchor_pi": {
            "kind": "pi",
            "mode": "active",
            "phases": ["ramp", "gate"],
            "measurement": "signal:probe/drift",
            "knob": "loss.kl_weight",
            "k_p": 1.2,
            "k_i": 0.25,
            "bounds": [0.0, 5.0],
            "slew": 0.5,
            "action": "reverse",
            "setpoint": {"kind": "absolute", "value": 0.5},
            "subscribe": {"cadence": "1step"},
        },
        "probe_cliff": {
            "kind": "guardrail",
            "mode": "guard",
            "observes": "signal:probe/quality",
            "predicate": {"kind": "best_seen_delta", "delta": 0.45},
            "halt_patience": 2,
            "rollback_patience": 2,
            "halt_max_checks": 4,
            "initial_state": "armed",
            "runs_after": ["anchor_pi"],
            "verbs": ["halt", "rollback"],
            "subscribe": {"cadence": "1step", "patience": 1},
        },
    },
}


def config(*, steps: int | None = None, **overrides) -> dict:
    """A deep copy of the reference recipe with ``a__b__c`` overrides applied.

    ``steps=`` sets ``budget.total_optimizer_steps``. It is a required part of every
    scenario, not a convenience: the contract owns the step budget, so a test
    that runs N steps declares a budget of N or the host refuses. That refusal is
    the point — the phase boundaries in this recipe are *fractions of the budget*,
    so a 400-step budget driven for 40 steps is a run whose every phase-scoped
    ownership window is wrong.
    """
    cfg = copy.deepcopy(REFERENCE_CONFIG)
    if steps is not None:
        cfg["budget"]["total_optimizer_steps"] = int(steps)
    for dotted, value in overrides.items():
        node = cfg
        parts = dotted.split("__")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    return cfg


def make_host(
    *,
    cliff_at: int | None = None,
    quality=None,
    faults=(),
    checkpoint_dir=None,
    b0: float = 0.10,
    noise: float = 0.0,
    y0: float = 1.5,
    eval_latency_steps: int = 10,
    auto_checkpoint_every: int | None = None,
) -> SimulatedPlantHost:
    plant = FOPDTPlant(a1=0.85, b0=b0, y0=y0, noise_sigma=noise, seed=7, y_max=50.0)
    if quality is None:
        quality = (
            SimulatedPlantHost.quality_cliff(cliff_at)
            if cliff_at is not None
            else (lambda host, step: 0.05)
        )
    return SimulatedPlantHost(
        plant=plant,
        signals={
            "probe/drift": SimulatedPlantHost.pv,
            "probe/quality": quality,
        },
        knob="loss.kl_weight",
        faults=faults,
        checkpoint_dir=checkpoint_dir,
        eval_latency_steps=eval_latency_steps,
        auto_checkpoint_every=auto_checkpoint_every,
    )


@pytest.fixture
def host() -> SimulatedPlantHost:
    return make_host()

"""The shipped guardrail presets, exercised **through the contract**.

A preset that only ever gets asserted as a dictionary is a dictionary, not a
guardrail. Every test here assembles the preset into a real recipe, drives it on
the reference host, and reads the verdict out of the audit log — the same path a
TRL run takes.

These tests are stdlib-only and stay in the fast suite: the presets are configs,
and the reference plant is the contract's own simulator.
"""

from __future__ import annotations

from actuator.contract import KnobSpec, SignalSpec, build
from actuator.contract._sim import FOPDTPlant
from actuator.contract.simhost import SimulatedPlantHost
from actuator.recipes.presets import apply_presets, preset

STEPS = 120


def _base_recipe(steps: int = STEPS) -> dict:
    return {
        "run": {"id": "preset-test"},
        "budget": {"total_optimizer_steps": steps},
        "phases": {"mode": "end_fraction", "spec": [["warm", 0.25], ["ramp", 1.0]]},
        "signals": {},
        "knobs": {},
        "controllers": {},
    }


def _host(signal_fns: dict, *, knobs=(), checkpoint_dir=None) -> SimulatedPlantHost:
    host = SimulatedPlantHost(
        plant=FOPDTPlant(a1=0.85, b0=0.10, y0=1.5, noise_sigma=0.0, seed=7, y_max=50.0),
        signals=signal_fns,
        knob="optim.max_grad_norm",
        signal_specs=tuple(
            SignalSpec(name, mode="host", reduce="max", qualified=False)
            for name in signal_fns
        ),
        checkpoint_dir=checkpoint_dir,
        auto_checkpoint_every=20 if checkpoint_dir else None,
    )
    for spec in knobs:
        host.declare_knob(spec)
    return host


def _drive(recipe, host, *, steps=STEPS):
    assembly = build(recipe, host=host)
    result = host.advance(assembly.session, steps=steps)
    return assembly, result


# ---------------------------------------------------------------------------
# entropy_floor  ("override-select to relax anchoring on mode collapse")
# ---------------------------------------------------------------------------


def _entropy_floor_host(entropy, drift=lambda h, s: 0.0):
    knob = preset("entropy_floor").knobs["anchor.lambda"]
    return _host(
        {"policy/entropy": entropy, "probe/drift": drift},
        knobs=[
            KnobSpec(
                name="anchor.lambda",
                min=knob["min"],
                max=knob["max"],
                max_delta=knob["max_delta"],
                default=knob["default"],
            )
        ],
    )


def test_collapsing_entropy_relaxes_the_anchor_rather_than_tightening_it():
    """The behaviour the preset exists for, read off the applied knob.

    Both loops own ``anchor.lambda``. The drift loop is starved (drift pinned far
    above its 1e-4 target, so it demands the maximum lambda it can) while entropy
    collapses through the floor. Min-select must hand the knob to the entropy loop,
    so the demanded lambda *falls* instead of climbing to the drift loop's demand —
    "relax anchoring on mode collapse", as a number rather than as prose.

    Read off ``WriteProvenance.requested``, and left at the preset's own ``guard``
    mode: the signals ship ``qualified: false``, so declaring the selector active
    to make the writes land would mean writing an unbacked qualification into a
    test — the exact laundering the gate exists to stop. The counterfactual write
    is recorded in full, which is what makes asserting on it possible at all.
    """
    recipe = apply_presets(_base_recipe(), ["entropy_floor"])
    host = _entropy_floor_host(
        entropy=lambda h, s: 2.0 if s < 40 else 0.05,   # collapse at step 40
        drift=lambda h, s: 1.0,                          # always wants more anchor
    )
    assembly, _result = _drive(recipe, host)

    demanded = [
        (r.step_decided, w.requested)
        for r in assembly.session.audit.records()
        for w in r.writes
        if w.controller == "entropy_floor"
    ]
    assert demanded, "the selector never staged a write"
    before = max(v for s, v in demanded if s < 40)
    after = min(v for s, v in demanded if s > 60)
    assert after < before, (
        f"collapsing entropy must relax the anchor: lambda {before:.4f} -> {after:.4f}"
    )
    assert all(w.suppressed_by for r in assembly.session.audit.records() for w in r.writes), (
        "a guard-mode selector on unqualified sensors must not touch the plant"
    )

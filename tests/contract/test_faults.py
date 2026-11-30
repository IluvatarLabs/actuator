"""Fault injection through the host — what the contract does when the plant lies.

Three faults, three distinct required behaviours. The point of injecting them at
the *host* rather than poking the kernel is that a real trainer's NaN arrives the
same way: as a number in a frame.

Every scenario declares its budget (``config(steps=N)``) because the contract owns
the step count: the recipe's ``total_optimizer_steps`` is what every phase boundary
is a fraction of, so a run of a different length is a run with different phases.
"""

from __future__ import annotations

import math

import pytest

from actuator.contract import ShadowMode, VerbKind, build
from actuator.contract._sim import NanEpisode

from .conftest import config, make_host

# ---------------------------------------------------------------------------
# NaN: hold, then escalate. Never reach a law, never reach a knob.
# ---------------------------------------------------------------------------


def test_a_nan_episode_freezes_the_knob_rather_than_railing_it():
    host = make_host(faults=[NanEpisode(start=140, length=5, signal="probe/drift")])
    assembly = build(config(steps=200), host=host)
    result = host.run(assembly.session)
    by_step = {t["step"]: t["knobs"]["loss.kl_weight"] for t in result.trace}
    during = [by_step[s] for s in range(140, 145)]  # the episode is [140, 145)
    assert during == [by_step[139]] * 5, f"the knob must hold through the episode: {during}"
    assert all(math.isfinite(v) for v in during)


def test_the_loop_recovers_after_the_episode_ends():
    """After the episode the law decides on every tick again, with finite outputs.
    'Resumes' is read from the decision records, not the knob: this loop had
    settled before the episode, so its knob barely moves either way."""
    cfg = config(steps=260)
    host = make_host(faults=[NanEpisode(start=140, length=5, signal="probe/drift")])
    assembly = build(cfg, host=host)
    host.run(assembly.session)
    decided = {
        r.step_decided: r
        for r in assembly.session.audit.records()
        if r.controller_id == "anchor_pi"
    }
    resumed = [decided.get(step) for step in range(145, 260)]
    assert all(r is not None and math.isfinite(r.internal["delta"]) for r in resumed), (
        "control must resume once finite samples return"
    )


@pytest.mark.parametrize("cadence", ["1step", "2step", "10step"])
def test_a_decimated_controller_on_a_dead_sensor_still_escalates(cadence):
    """Consecutive holds are counted over *offered* ticks, at every cadence.

    If dormancy cleared ``_hold_runs``, a controller offered every other tick could
    never reach ``max_consecutive_holds``: one dormant tick would erase arbitrarily
    much evidence, so a controller at any cadence above 1 would run to completion on
    a dead sensor and the host would report terminal status ``completed`` with the
    knob frozen. Counted over offered ticks, the escalation the guarantee promises
    arrives at every cadence.
    """
    cfg = config(steps=300)
    cfg["non_finite"] = {"policy": "hold", "max_consecutive_holds": 5}
    cfg["controllers"]["anchor_pi"]["subscribe"] = {"cadence": cadence}
    host = make_host(faults=[NanEpisode(start=100, length=200, signal="probe/drift")])
    assembly = build(cfg, host=host)
    result = host.run(assembly.session)

    escalations = [
        r
        for r in assembly.session.audit.rows()
        if r.get("kind") == "sensor.non_finite_escalated"
    ]
    assert escalations, f"cadence {cadence}: a dead sensor must escalate, not run out the clock"
    assert VerbKind.HALT in result.verbs
    assert result.status == "halted"
    assert result.steps < 300, "the run must not reach the end of the budget"


# ---------------------------------------------------------------------------
# The ladder gates ALL THREE cross-stage conversions, not just derate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode", [ShadowMode.SHADOW, ShadowMode.GUARD, ShadowMode.ACTIVE]
)
def test_a_tuners_set_gains_follows_the_write_rung(mode):
    """``set_gains`` follows the write rung, as ``derate_slew`` and ``retarget`` do.

    On this scenario (the tuner seeing WARM's PRBS window), a shadow or guard tuner
    leaves the PI at its declared gains, its ``set_gains`` withheld with full
    ``would_be`` and no ``controller.retune`` rows; an active one applies them.
    """
    cfg = config(steps=400)
    cfg["controllers"]["plant_id"] = {
        "kind": "tuner",
        "mode": mode,
        # The tuner sees WARM's PRBS window: the gate retunes only on a window that
        # identifies tau, which regulated, noise-free data does not.
        "phases": ["warm", "ramp", "gate"],
        "measurement": "signal:probe/drift",
        "knob": "loss.kl_weight",
        "targets": ["anchor_pi"],
        "retune_every": 25,
        "gate": {"pv_hi": 2.0, "pv_lo": 0.0, "u_max": 5.0},
    }
    cfg["plant_id_gate"] = {"tier": "retune"}
    host = make_host()
    assembly = build(cfg, host=host)
    before = (assembly.node("anchor_pi").config.k_p, assembly.node("anchor_pi").config.k_i)
    host.run(assembly.session)
    after = (assembly.node("anchor_pi").config.k_p, assembly.node("anchor_pi").config.k_i)

    effects = [
        e
        for r in assembly.session.audit.records()
        if r.controller_id == "plant_id"
        for e in r.effects
    ]
    assert effects, "the tuner must reach its gate in every arm"
    assert all(e["effect"] == "set_gains" for e in effects)
    retunes = [
        r for r in assembly.session.audit.rows() if r.get("kind") == "controller.retune"
    ]

    if mode == ShadowMode.ACTIVE:
        assert after != before
        assert all(e["applied"] for e in effects)
        assert retunes
    else:
        assert after == before, f"a {mode} tuner rewrote a live PI's gains"
        assert not any(e["applied"] for e in effects)
        assert not retunes, "a withheld retune must not be reported as a retune"
        assert {"k_p", "k_i"} <= set(effects[0]["detail"]["would_be"])

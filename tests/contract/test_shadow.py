"""AHC — the shadow ladder, and the honesty rules that come with it.

The claim the ladder makes is strong: *shadow runs the full pipeline*. Not a
dry-run stub, not "the controller would probably have done something" — deadband,
patience, cooldown, slew and clamp all execute, and the record shows the number
that would have reached the plant.

**How that is tested, and why it is tested this way.** The obvious test — run the
same scenario twice, once shadowed and once active, and diff the records — is
wrong, and the AHC's shadow-state honesty rule says why: a shadowed
*feedback* controller never experiences its own actuation, so the plant follows a
different trajectory and the two runs legitimately diverge after the first tick.
Testing them as equal would be testing that shadow mode is broken.

So the counterfactual-integrity test drives both modes with an **identical
recorded frame sequence**. Same inputs, same laws, same pipeline: the records must
then be identical modulo the applied flags. And a second test asserts the *live*
divergence is real and correctly stamped, so nobody reads the first test as
"shadow and active are the same run".
"""

from __future__ import annotations

import pytest

from actuator.contract import ShadowMode, SuppressionCause, build
from actuator.contract.knobs import stage_write
from actuator.contract.signals import SignalFrame
from actuator.errors import ActuatorRefusal

from .conftest import config, make_host


def _recorded_frames(steps=140):
    """One canonical frame sequence, captured from a live run, replayed by both arms."""
    host = make_host()
    assembly = build(config(steps=steps), host=host)
    session = assembly.session
    session.run_start()
    frames = []
    for step in range(steps):
        phase = assembly.phases.step(step)
        frame = host.build_frame(session, step, phase)
        frames.append(frame.as_dict())
        outcome = session.control_point(frame)
        host._apply(session, outcome, type("R", (), {"rollbacks": [], "checkpoints": []})())
    return frames


def _replay(frames, *, mode, controller="anchor_pi"):
    cfg = config(steps=len(frames))
    cfg["controllers"][controller]["mode"] = mode
    host = make_host()
    assembly = build(cfg, host=host)
    session = assembly.session
    session.run_start()
    for raw in frames:
        session.control_point(SignalFrame.from_dict(raw))
    return assembly


# ---------------------------------------------------------------------------
# Counterfactual integrity
# ---------------------------------------------------------------------------


def test_shadow_and_active_produce_identical_records_on_identical_inputs():
    frames = _recorded_frames()
    shadow = _replay(frames, mode=ShadowMode.SHADOW)
    active = _replay(frames, mode=ShadowMode.ACTIVE)

    def rows(a):
        return [
            r.as_dict()
            for r in a.session.audit.records()
            if r.controller_id == "anchor_pi"
        ]

    s_rows, a_rows = rows(shadow), rows(active)
    assert s_rows and len(s_rows) == len(a_rows)
    for s, a in zip(s_rows, a_rows):
        assert s["step_decided"] == a["step_decided"]
        assert s["inputs"] == a["inputs"]
        assert s["internal"] == a["internal"]
        assert s["cause"] == a["cause"]
        sw, aw = s["decision"]["writes"], a["decision"]["writes"]
        assert len(sw) == len(aw)
        for x, y in zip(sw, aw):
            # Everything up to the applied flag is identical: the full pipeline ran.
            for key in ("current", "requested", "slewed", "clamped"):
                assert x[key] == pytest.approx(y[key]), key


def test_a_shadow_record_shows_what_would_have_reached_the_plant():
    """The claim is not "the record says shadow" — ``_replay`` set that. It is that
    the *whole* pipeline ran: deadband, slew and clamp all executed and the record
    carries the number that would have been applied, while the host's knob never
    moved.

    Observed on the shadowed PRBS exciter, a level writer. The velocity-form PI is
    exempt from the knob's deadband and its own slew and bounds are the knob's, so
    the knob pipeline never alters its request and could not tell a recorded chain
    from an echo; the exciter's holds meet the deadband and its flips the slew."""
    frames = _recorded_frames(140)
    shadow = _replay(frames, mode=ShadowMode.SHADOW, controller="prbs")
    rows = [
        r.as_dict()
        for r in shadow.session.audit.records()
        if r.controller_id == "prbs"
    ]
    assert rows
    assert all(r["counterfactual"] == "open_loop" for r in rows)

    writes = [w for r in rows for w in r["decision"]["writes"]]
    assert writes
    # Every recorded chain is reproducible from (current, requested) by the declared
    # pipeline. A record that merely echoed the request would fail this; so would one
    # that skipped a stage in shadow.
    spec = shadow.knobs.spec("loss.kl_weight")
    for w in writes:
        expected = stage_write(
            spec,
            current=w["current"],
            requested=w["requested"],
            controller="prbs",
            phase=w["phase"],
            deadband=None,
        )
        assert w["slewed"] == pytest.approx(expected.slewed)
        assert w["clamped"] == pytest.approx(expected.clamped)
        # The pipeline's own cause is preserved; the mode is layered on top of a
        # write the pipeline would otherwise have let through.
        assert w["suppressed_by"] == (
            expected.suppressed_by or SuppressionCause.SHADOW
        )
        assert w["applied"] == w["current"], "nothing may reach the plant in shadow"

    # ...and the deadband really fired, so the pipeline is not trivially pass-through.
    assert [w for w in writes if w["suppressed_by"] == SuppressionCause.DEADBAND]


# ---------------------------------------------------------------------------
# The ladder itself
# ---------------------------------------------------------------------------


def test_guard_keeps_verbs_live_and_writes_shadowed():
    cfg = config(steps=200)
    cfg["controllers"]["anchor_pi"]["mode"] = ShadowMode.GUARD
    cfg["controllers"]["probe_cliff"]["halt_patience"] = 1
    host = make_host(cliff_at=140)
    a = build(cfg, host=host)
    result = host.run(a.session)
    assert result.status == "halted", "guard-mode verbs must reach the host"
    writes = [
        w
        for r in a.session.audit.records()
        if r.controller_id == "anchor_pi"
        for w in r.writes
    ]
    assert writes
    assert all(w.suppressed_by == SuppressionCause.GUARD_MODE for w in writes)


def test_shadow_mode_verbs_never_reach_the_host():
    cfg = config(steps=140)
    cfg["controllers"]["probe_cliff"]["mode"] = ShadowMode.SHADOW
    cfg["controllers"]["probe_cliff"]["halt_patience"] = 1
    host = make_host(cliff_at=40)
    a = build(cfg, host=host)
    result = host.run(a.session)
    assert result.status == "completed"
    assert not result.verbs
    shadowed = [
        v
        for r in a.session.audit.records()
        if r.controller_id == "probe_cliff"
        for v in r.verbs
    ]
    assert shadowed, "the guardrail still decided; it just did not act"


# ---------------------------------------------------------------------------
# Promotion
# ---------------------------------------------------------------------------


def test_promotion_to_active_resets_the_controller_memory_by_default():
    cfg = config(steps=160)
    cfg["controllers"]["anchor_pi"]["mode"] = ShadowMode.SHADOW
    host = make_host()
    a = build(cfg, host=host)
    host.run(a.session)
    node = a.node("anchor_pi")
    assert node.state.last_error is not None
    payload = a.session.set_mode(
        "anchor_pi", ShadowMode.ACTIVE, reason="operator promotion", step=160
    )
    assert payload["integral_reset"] is True
    assert node.state.last_error is None


def test_a_selector_promoted_into_active_keeps_steering():
    """Consumer: a host promoting a shadow selector through the contract door.

    The promotion's reset is of the controller's memory, not its calibration.
    Reaching ``OverrideSelector.reset()`` instead (the rollback reset, which
    de-calibrates) would leave nothing to re-arm the selector, so the promoted
    controller would pass the knob through for the rest of the run.
    """
    cfg = config(steps=400)
    pi = cfg["controllers"].pop("anchor_pi")
    child = {k: v for k, v in pi.items() if k not in ("kind", "mode", "phases", "knob", "subscribe")}
    cfg["controllers"]["anchor_pi"] = {
        "kind": "selector",
        "mode": ShadowMode.SHADOW,
        "phases": ["ramp", "gate"],
        "knob": "loss.kl_weight",
        "select": "max",
        "subscribe": {"cadence": "1step"},
        "children": {"a": child, "b": dict(child, setpoint={"kind": "absolute", "value": 0.4})},
    }
    host = make_host()
    a = build(cfg, host=host)
    promoted = {}

    def promote(step, _outcome):
        if step == 150:
            promoted.update(
                a.session.set_mode(
                    "anchor_pi", ShadowMode.ACTIVE, reason="operator", actor="operator", step=step
                )
            )

    result = host.run(a.session, on_step=promote)
    assert promoted["integral_reset"] is True, "the scenario must take the reset branch"
    applied = [
        w
        for r in a.session.audit.records()
        if r.controller_id == "anchor_pi" and r.step_decided > 150
        for w in r.writes
        if w.suppressed_by is None
    ]
    tail = [abs(t["y"] - 0.5) for t in result.trace[-50:]]
    assert applied and max(tail) <= 0.01, (
        f"{len(applied)} writes applied after the promotion; PV off its setpoint by up "
        f"to {max(tail):.3f} over the last 50 ticks (the ±2% band is 0.01)"
    )


def test_a_guardrail_that_breached_in_shadow_halts_once_promoted():
    """Consumer: a host promoting a shadow guardrail through the contract door. Failure:
    a guardrail that entered its halted, latched state for a halt shadow withheld would,
    once promoted, never fire on a breach that persists, and the run would go to the
    end of its budget."""
    cfg = config(steps=400, controllers__probe_cliff__mode=ShadowMode.SHADOW,
                 controllers__probe_cliff__latch="recoverable")
    host = make_host(cliff_at=120)
    a = build(cfg, host=host)

    def promote(step, _outcome):
        if step == 150:
            a.session.set_mode("probe_cliff", ShadowMode.ACTIVE, reason="t", actor="operator", step=step)

    result = host.run(a.session, on_step=promote)
    assert result.status == "halted" and 150 < result.halted_at < 160


def test_promotion_to_active_is_held_to_the_attach_gates():
    """A shadow controller promoted mid-run is held to the sensor gate.

    Were the sensor and leverage gates run only for bindings *declared* active at
    preflight, an operator promoting a shadow PI that reads an unqualified sensor
    would get an ACTIVE controller writing to the plant. The promotion must be
    refused with the gate's own finding, recorded, and leave every later write
    withheld — the consequence an operator and a receipt reader both rely on.
    """
    cfg = config(steps=160)
    cfg["controllers"]["anchor_pi"]["mode"] = ShadowMode.SHADOW
    cfg["signals"]["probe/drift"]["qualified"] = False
    del cfg["signals"]["probe/drift"]["qualification"]
    host = make_host()
    a = build(cfg, host=host)
    session = a.session
    refused = []

    def promote(step, _outcome):
        if step == 60 and not refused:
            with pytest.raises(ActuatorRefusal, match=r"\[sensor\.unqualified\]"):
                session.set_mode(
                    "anchor_pi", ShadowMode.ACTIVE, reason="operator", actor="operator", step=step
                )
            refused.append(step)

    host.run(session, on_step=promote)
    assert refused, "the scenario must attempt the promotion"
    assert session.binding("anchor_pi").mode == ShadowMode.SHADOW
    applied = [
        w
        for r in session.audit.records()
        if r.controller_id == "anchor_pi"
        for w in r.writes
        if w.suppressed_by is None
    ]
    assert applied == [], "no write may reach the plant after a refused promotion"
    notes = [r for r in session.audit.rows() if r.get("kind") == "mode.refused"]
    assert [f["code"] for f in notes[-1]["findings"]] == ["sensor.unqualified"]

"""Preflight and loader refusals — one test per failure mode.

The product's claim is that a run which cannot work refuses to start, with a
sentence naming the reason. Each test below asserts both halves: that it refuses,
and that the message tells the operator what to change.
"""

from __future__ import annotations

from actuator.contract import (
    ShadowMode,
    build,
)

from .conftest import config, make_host

# ---------------------------------------------------------------------------
# Plant-ID gate tier policy
# ---------------------------------------------------------------------------


def _with_tuner(cfg, **tuner):
    base = {
        "kind": "tuner",
        "mode": "active",
        "phases": ["ramp", "gate"],
        "measurement": "signal:probe/drift",
        "knob": "loss.kl_weight",
        "targets": ["anchor_pi"],
        "retune_every": 25,
        "gate": {"pv_hi": 2.0, "pv_lo": 0.0, "u_max": 5.0},
    }
    base.update(tuner)
    cfg["controllers"]["plant_id"] = base
    return cfg


# ---------------------------------------------------------------------------
# Read surface
# ---------------------------------------------------------------------------


def test_an_unqualified_sensor_caps_an_active_controller_at_guard():
    """The thermostat-in-the-kitchen lesson, enforced."""
    cfg = config(steps=40)
    cfg["signals"]["probe/drift"]["qualified"] = False
    assembly = build(cfg, host=make_host())
    assert assembly.session.binding("anchor_pi").mode == ShadowMode.GUARD
    codes = [f.code for f in assembly.report.findings]
    assert "sensor.unqualified" in codes


# ---------------------------------------------------------------------------
# The declared gate tier reaches the gate
# ---------------------------------------------------------------------------


def test_both_tiers_run_and_the_stricter_one_authorizes_less():
    """Through a recipe, end to end: the tier is a policy an operator can feel."""
    from actuator.contract._sim import FOPDTPlant
    from actuator.contract.simhost import SimulatedPlantHost

    def run(tier):
        # The tuner sees WARM's PRBS window: both tiers retune only on a window that
        # identifies tau, so a tuner that only ever sees the regulated loop
        # authorizes nothing at either tier and cannot show them separate.
        cfg = _with_tuner(config(steps=400), phases=["warm", "ramp", "gate"])
        cfg["plant_id_gate"] = {"tier": tier}
        cfg["controllers"]["plant_id"]["retune_every"] = 10
        plant = FOPDTPlant(a1=0.85, b0=0.10, y0=1.5, noise_sigma=0.02, seed=7, y_max=50.0)
        host = SimulatedPlantHost(
            plant=plant,
            signals={
                "probe/drift": SimulatedPlantHost.pv,
                "probe/quality": lambda h, s: 0.05,
            },
            knob="loss.kl_weight",
        )
        assembly = build(cfg, host=host)
        host.run(assembly.session)
        rows = assembly.session.audit.rows()
        return (
            len([r for r in rows if r.get("kind") == "controller.retune"]),
            len([r for r in rows if r.get("kind") == "gate.retune_refused"]),
        )

    retune_ok, retune_refused = run("retune")
    authorize_ok, authorize_refused = run("authorize")
    assert retune_ok + retune_refused > 0, "the tuner must reach its gate"
    # Strictly fewer, not merely "no more": if the tier were discarded, the two arms
    # would be identical and a "no more" assertion would still pass.
    assert authorize_ok < retune_ok, (
        f"AUTHORIZE (K_snr >= 3.0) must authorize strictly fewer retunes than RETUNE "
        f"(>= 1.0): {authorize_ok} vs {retune_ok}"
    )
    assert authorize_refused > retune_refused


# ---------------------------------------------------------------------------
# A restored value stays inside the declared bounds
# ---------------------------------------------------------------------------


def test_a_restored_knob_value_is_still_clamped_to_the_declared_bounds():
    """A recipe whose ``[min, max]`` tightened between checkpoint and resume must
    not have ``KnobRegistry.load_state_dict`` poke an out-of-range value into the
    plant silently through ``spec.set``."""
    from actuator.contract import KnobRegistry, KnobSpec, WriterWindow

    applied: list[float] = []
    reg = KnobRegistry()
    reg.declare(
        KnobSpec(
            "lam", min=0.0, max=1.0, writers=(WriterWindow("c"),), set=applied.append
        )
    )
    reg.load_state_dict({"values": {"lam": 9.0}})
    assert applied == [1.0]
    assert reg.readback()["lam"] == 1.0

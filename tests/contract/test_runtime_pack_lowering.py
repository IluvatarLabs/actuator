"""Runtime Packs lower into the one AHC graph/session/barrier pipeline."""

from __future__ import annotations

import copy

import pytest

from actuator.contract import SignalFrame, SignalValue
from actuator.contract.loader import RecipeError, build
from actuator.errors import ActuatorRefusal
from actuator.packs.laws import IFCPILaw
from actuator.packs.runtime import (
    BoundedKnob,
    ContextSensor,
    ControlAction,
    LoopSpec,
    Pack,
)

from .conftest import config as battery_config
from .conftest import make_host


def _config(name: str, **pack_config):
    return {
        "run": {"id": "pack-test", "objective_leverage": "adversarial"},
        "budget": {"total_optimizer_steps": 8},
        "packs": {"loop": {"name": name, **pack_config}},
    }


def _frame(assembly, step: int, signals: dict[str, float]) -> SignalFrame:
    return SignalFrame(
        run_id="pack-test",
        branch_id="main",
        step=step,
        signals={
            name: SignalValue(value, as_of_step=step)
            for name, value in signals.items()
        },
        knobs={name: assembly.knobs.value(name) for name in assembly.knobs.names},
        counters={},
    )


def test_scalar_pack_decision_is_shadowed_staged_audited_and_checkpointed() -> None:
    assembly = build(_config("constrained-opt", mode="shadow"))
    assert assembly.graph.order == ("loop",)
    assert assembly.signals.names == ("constraint/strict_violation",)
    assert assembly.knobs.names == ("loss_weight",)

    before = assembly.session.state_dict()
    outcome = assembly.session.control_point(
        _frame(assembly, 0, {"constraint/strict_violation": 1.0})
    )
    assert outcome.applied_writes == ()
    assert len(outcome.shadow_writes) == 1
    write = outcome.shadow_writes[0]
    assert write.controller == "loop" and write.knob == "loss_weight"
    assert assembly.knobs.value("loss_weight") == 0.0
    assert outcome.records[0].controller_id == "loop"

    saved = assembly.session.state_dict()
    assert saved != before
    restored = build(_config("constrained-opt", mode="shadow"))
    restored.session.load_state_dict(copy.deepcopy(saved))
    assert restored.session.state_dict()["graph"] == saved["graph"]


@pytest.mark.parametrize("name", ["constrained-opt", "safe-rl"])
def test_transferred_feedback_gains_cannot_activate_without_a_real_identification_path(
    name: str,
) -> None:
    with pytest.raises(RecipeError, match="plant-identified"):
        build(_config(name, mode="active"))

    assembly = build(_config(name, mode="shadow"))
    with pytest.raises(ActuatorRefusal, match="plant-identified"):
        assembly.session.set_mode(
            "loop", "active", reason="generic promotion is not plant identification"
        )


@pytest.mark.parametrize(
    ("bad_kind", "message"),
    [("target", "undeclared target"), ("verb", "undeclared verb")],
)
def test_pack_runtime_refuses_outputs_that_change_after_install_verification(
    monkeypatch: pytest.MonkeyPatch, bad_kind: str, message: str
) -> None:
    class ConditionalLaw:
        name = "conditional"

        def decide(self, measurement, setpoint, state):
            del setpoint, state
            if measurement.value == 1.0:
                return ControlAction({"weight": 0.5}), {}
            if bad_kind == "target":
                return ControlAction({"other": 0.5}), {}
            return ControlAction({"weight": 0.5}, verbs=("halt",)), {}

    pack = Pack(
        name="conditional",
        version="1",
        sensors={"value": ContextSensor("value", "signal/value")},
        laws={"conditional": ConditionalLaw()},
        knobs={"weight": BoundedKnob("weight", 0.0, 1.0, 0.1)},
        recipe=LoopSpec("value", "conditional", ("weight",), "1step"),
    )
    monkeypatch.setattr(
        "actuator.packs.discovery.runtime_packs",
        lambda *, verify=False: {pack.name: pack},
    )
    assembly = build(_config(pack.name, mode="shadow"))

    with pytest.raises(ValueError, match=message):
        assembly.session.control_point(_frame(assembly, 0, {"signal/value": 2.0}))


def test_a_pack_pi_tracks_its_setpoint_as_the_kernel_pi_does(monkeypatch) -> None:
    """Consumer: any pack user. Failure: a pack loop stepping from an output the
    plant never applied (wound up in shadow, or ahead of a slewed knob), so it steps
    the knob on promotion and settles late. The kernel PI's plant, gains, bounds and
    slews; shadow until tick 3, then promoted; the knob slews 0.02 a tick, the law 0.5."""
    knob = BoundedKnob("loss.kl_weight", 0.0, 5.0, max_delta=0.02)
    law = IFCPILaw(output=knob.name, proportional_gain=1.2, integral_gain=0.25,
                   output_min=0.0, output_max=5.0, max_delta=0.5, action="reverse")
    pack = Pack(name="pi", version="1", sensors={"pv": ContextSensor("pv", "probe/drift")},
                laws={law.name: law}, knobs={knob.name: knob},
                recipe=LoopSpec("pv", law.name, (knob.name,), "1step", setpoint=0.5))
    monkeypatch.setattr("actuator.packs.discovery.runtime_packs", lambda *, verify=False: {"pi": pack})
    kernel = {"kind": "pi", "mode": "shadow", "measurement": "signal:probe/drift",
              "knob": knob.name, "k_p": 1.2, "k_i": 0.25, "bounds": [0.0, 5.0], "slew": 0.5,
              "action": "reverse", "setpoint": {"kind": "absolute", "value": 0.5}}
    arms = {"kernel": {"knobs": dict(knob.configs(writer="loop")), "controllers": {"loop": kernel}},
            "pack": {"knobs": {}, "controllers": {}, "packs": {"loop": {"name": "pi", "mode": "shadow"}}}}
    traces = {}
    for arm, declared in arms.items():
        cfg = {**battery_config(steps=300), **declared}
        cfg.pop("phases")
        host = make_host()
        session = build(cfg, host=host).session

        def promote(step, _outcome, session=session):
            if step == 3:
                session.set_mode("loop", "active", reason="test", actor="operator", step=step)

        traces[arm] = [t["y"] for t in host.run(session, on_step=promote).trace]
    assert traces["pack"] == pytest.approx(traces["kernel"], abs=1e-12)
    assert max(abs(y - 0.5) for y in traces["pack"][-50:]) <= 0.01

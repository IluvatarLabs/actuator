"""The operating envelope is a preflight rule, keyed on the pair.

The classification reads the declared **(training pressure, preserved property)
pair**, not the transform kind alone, and each refused pair states its own
mechanism: distillation's CE and KL push the same gradient direction; SFT steering
on reference fidelity is a sensor-selection problem, so SFT refuses that pair and
admits the task-capability pair, which is in genuine tension with it. Undeclared
leverage fails closed at the contract door.
"""

from __future__ import annotations

import pytest

from actuator.contract import ShadowMode, build
from actuator.recipes.compile import (
    CompileError,
    compile_recipe,
)
from actuator.recipes.schema import parse_recipe


def payload(kind: str, *, mode: str = "active", sensor: str = "probe.drift/mse") -> dict:
    return {
        "run": {"id": "leverage", "seed": 0},
        "model": "tiny",
        "transform": {"kind": kind, "dataset": "d.jsonl"},
        "budget": {"steps": 10},
        "preserve": [
            {
                "probe": "gsm8k-mini",
                "setpoint": "within 3% of baseline",
                "sensor": sensor,
            }
        ],
        "controllers": {
            "anchor": {
                "law": "pi",
                "mode": mode,
                "gains": {"k_p": 1.0, "k_i": 0.1},
            }
        },
        "guardrails": ["nan_halt"],
        "report": "out/",
    }


# ---------------------------------------------------------------------------
# compile-time enforcement, each pair refused with its own mechanism
# ---------------------------------------------------------------------------


def test_sft_on_drift_refuses_active_feedback_with_its_own_mechanism() -> None:
    with pytest.raises(CompileError) as exc:
        compile_recipe(parse_recipe(payload("sft"), source="<aligned>"))
    message = str(exc.value)
    assert "controllers.anchor.mode" in message
    assert "aligned" in message
    # The SFT refusal states SFT's own mechanism (a sensor-selection problem) and
    # names the pair the envelope admits.
    assert "sensor-selection" in message
    assert "probe.task" in message
    assert "'sft'" in message and "'probe.drift/mse'" in message
    # Naming the admitted pair is only honest if the string names the sensor that
    # works on an appliance recipe, `probe.loss`, with what it needs (the anchor tier
    # on an SFT run trains a LoRA adapter), and says `probe.task` does not (its wire is
    # unproducible on the shipped backend). A refusal whose advice the next refusal
    # rejects is broken.
    assert "CLASSIFICATION-ONLY" in message
    assert "probe/quality" in message
    assert "probe.loss" in message
    assert "LoRA" in message
    assert "shadow" in message


def test_dpo_against_the_anchor_pair_still_compiles_active_and_emits_adversarial() -> None:
    compiled = compile_recipe(parse_recipe(payload("dpo"), source="<dpo-active>"))
    assert compiled.config["run"]["objective_leverage"] == "adversarial"
    assert compiled.config["controllers"]["anchor"]["mode"] == "active"


@pytest.mark.parametrize("where", ["transform", "recipe"])
def test_an_operator_cannot_declare_the_classification_directly(where: str) -> None:
    from actuator.recipes.schema import RecipeValidationError

    document = payload("sft", mode="shadow")
    if where == "transform":
        document["transform"]["objective_leverage"] = "adversarial"
    else:
        # The derivation lives on the recipe, so the forged-key refusal has to
        # cover the recipe level too or the door it keeps shut is open there.
        document["objective_leverage"] = "adversarial"
    with pytest.raises(RecipeValidationError):
        parse_recipe(document, source="<forged-leverage>")


# ---------------------------------------------------------------------------
# the contract door: aligned refuses, adversarial passes, unknown fails CLOSED
# ---------------------------------------------------------------------------


def test_undeclared_leverage_fails_closed_to_guard_at_the_contract_door() -> None:
    # strict=False so this pins the LEVERAGE door in isolation: the sensor
    # gate's independent verdicts on the fixture's synthetic qualification
    # evidence must not be able to hide or mimic the leverage cap.
    from tests.contract.conftest import config, make_host

    cfg = config(steps=20)
    del cfg["run"]["objective_leverage"]
    assembly = build(cfg, host=make_host(), strict=False)
    # The active PI is capped at guard — the same fail-closed direction as an
    # unqualified sensor — while excitation (not a feedback kind) is untouched.
    assert assembly.session.binding("anchor_pi").mode == ShadowMode.GUARD
    assert assembly.session.binding("prbs").mode == ShadowMode.ACTIVE
    findings = {f.code: f for f in assembly.report.findings}
    assert "leverage.undeclared" in findings
    capped = findings["leverage.undeclared"]
    assert capped.severity == "degrade"
    assert "run.objective_leverage" in capped.detail  # names what to declare

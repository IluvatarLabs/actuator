"""The appliance flow's decisions, tested without a plant.

Everything here is reachable with no trainer stack, which is itself the property
being protected: ``actuator/recipes/flows.py`` imports torch **inside functions**
so that ``validate`` and ``explain`` stay usable on a machine that has none. The
end-to-end runs live in ``tests/adapters/test_appliance_e2e.py`` behind ``-m trl``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from actuator.probes.pack import PackScore
from actuator.recipes.compile import CompileError, compile_recipe
from actuator.recipes.flows import (
    Reference,
    _authorized_identification,
    _pv_references,
    _shadowed,
    calibrate,
)
from actuator.recipes.schema import parse_recipe

ANCHORED = {
    "run": {"id": "t", "seed": 0},
    "model": "tiny",
    "transform": {"kind": "dpo", "dataset": "d.jsonl"},
    "budget": {"steps": 12},
    "preserve": [
        {"probe": "gsm8k-mini", "setpoint": "within 3% of baseline", "sensor": "probe.drift/mse"},
        {"probe": "format-invariants", "setpoint": "no-regression"},
    ],
    # Most flow tests exercise SETPOINT_CAL rather than plant identification.
    # An explicit operator override keeps those tests on their named path; the
    # calibration tests below remove it deliberately.
    "controllers": {
        "anchor": {
            "law": "pi",
            "mode": "guard",
            "gains": {"k_p": 3.0, "k_i": 0.25},
        }
    },
    "guardrails": ["nan_halt"],
    "report": "out/",
}


def compiled():
    return compile_recipe(parse_recipe(ANCHORED, source="<t>"))


def ungained_payload():
    payload = dict(ANCHORED)
    payload["controllers"] = {"anchor": {"law": "pi", "mode": "guard"}}
    return payload


def score(hits: int, n: int = 64, *, pack: str = "format-invariants") -> PackScore:
    per = tuple([1.0] * hits + [0.0] * (n - hits))
    return PackScore(pack=pack, n=n, scored=n, hits=hits, per_probe=per, digest="sha256:x")


# ---------------------------------------------------------------------------
# WARM shadows everything
# ---------------------------------------------------------------------------


def test_the_warm_window_shadows_every_controller() -> None:
    """WARM observes. A controller that acted during calibration would be steering
    against a setpoint that calibration has not produced yet."""
    recipe = parse_recipe(ungained_payload(), source="<t>")
    c = compile_recipe(recipe)
    warm = _shadowed(c.config, 3)
    assert {b["mode"] for b in warm["controllers"].values()} == {"shadow"}
    assert warm["budget"]["total_optimizer_steps"] == 3
    assert warm["run"]["id"].endswith("-warm")
    # And the original is untouched: the WARM config is a copy, not an edit.
    assert c.config["controllers"]["anchor"]["mode"] == "guard"
    assert c.config["budget"]["total_optimizer_steps"] == 12


# ---------------------------------------------------------------------------
# SETPOINT_CAL resolves from the PV's own range, and enforces reachability
# ---------------------------------------------------------------------------


def test_a_flat_pv_range_is_unreachable_and_resolves_nothing() -> None:
    """Setpoints are calibrated from the run, never guessed (SETPOINT_CAL), and
    reachability is enforced. A range with no width cannot host a target."""
    c = compiled()
    refs, _ranges, unreachable = _pv_references(c, {"probe/drift": [0.0, 0.3, 0.3, 0.3]})
    assert refs == {}
    assert unreachable == ["gsm8k-mini"]


def test_calibrate_does_not_resolve_a_drift_target_from_a_probe_score(monkeypatch, tmp_path) -> None:
    """A drift target never comes from a probe score.

    Resolving the fast PV's target as ``score_fraction * (1 + alpha)`` would be
    wrong: a probe-score fraction and a hidden-state MSE are different quantities in
    different units; mapping one onto the other is only licensed by a *qualified*
    sensor, which ``probe/drift`` has not been. On a fixture scoring
    0/64 it would silently produce ``target = 0.0`` — a plausible-looking number from
    nowhere. The target must come from the PV's own measured range.
    """
    from actuator.recipes import flows

    c = compiled()
    reference = Reference(
        scores={"gsm8k-mini": score(0, pack="gsm8k-mini"), "format-invariants": score(11)}
    )
    monkeypatch.setattr(
        flows, "_warm_measure", lambda *a, **k: {"probe/drift": [0.0, 0.01, 0.02, 0.04]}
    )
    resolved, calibration = calibrate(
        parse_recipe(ANCHORED, source="<t>"), c, reference, tmp_path
    )
    target = resolved.config["controllers"]["anchor"]["setpoint"]["value"]
    assert target == pytest.approx(0.04 * 1.03)
    assert target != 0.0, "a zero probe score must not become a zero drift target"
    assert calibration["pv_range"]["gsm8k-mini"]["hi"] == 0.04
    assert "different quantity" in calibration["note"]


def test_only_a_shadow_authorize_record_can_supply_identified_gains() -> None:
    record = SimpleNamespace(
        controller_id="__calibration_tuner",
        internal={
            "tier": "authorize",
            "gate": {
                "valid": True,
                "snr_passes": True,
                "authority_passes": True,
                "K_snr": 4.5,
            },
            "fopdt": {"K": -0.2, "tau": 2.0, "theta": 1.0, "valid": True},
        },
        effects=(
            {
                "effect": "set_gains",
                "target": "__calibration_pi",
                "applied": False,
                "detail": {"would_be": {"k_p": 2.5, "k_i": 0.3}},
            },
        ),
    )
    gains, gate, fopdt = _authorized_identification(
        [record],
        cid="anchor",
        tuner_id="__calibration_tuner",
        target_id="__calibration_pi",
    )
    assert gains == {"k_p": 2.5, "k_i": 0.3}
    assert gate["K_snr"] == 4.5
    assert fopdt["valid"] is True

    record.internal["gate"]["snr_passes"] = False
    with pytest.raises(CompileError, match="no AUTHORIZE-tier plant model"):
        _authorized_identification(
            [record],
            cid="anchor",
            tuner_id="__calibration_tuner",
            target_id="__calibration_pi",
        )

    record.internal["gate"]["snr_passes"] = True
    record.internal["gate"]["backtest_passes"] = False
    with pytest.raises(CompileError, match="replay backtest"):
        _authorized_identification(
            [record],
            cid="anchor",
            tuner_id="__calibration_tuner",
            target_id="__calibration_pi",
        )


def test_an_unresolved_controller_is_switched_off_rather_than_left_at_a_placeholder() -> None:
    """A placeholder setpoint is not a safe target.

    ``compile`` emits ``{"kind": "absolute", "value": 0.0}`` for a setpoint that
    still needs a measured reference, so the config stays structurally valid for
    a plantless preflight. On a strictly positive drift PV a target of zero is the
    *most aggressive* setpoint expressible, so a controller that keeps its
    placeholder does not steer nothing. ``off`` makes "steers nothing" true.
    """
    from actuator.recipes.flows import _stand_down_unresolved

    c = compiled()
    assert c.unresolved == ("anchor",)
    assert c.config["controllers"]["anchor"]["mode"] == "guard"
    calibration = {"note": "NOT RESOLVED — the fast PV did not move"}
    stood_down = _stand_down_unresolved(c, calibration)
    assert stood_down.config["controllers"]["anchor"]["mode"] == "off"
    assert calibration["stood_down"] == ["anchor"]
    assert "switched OFF" in calibration["note"]
    # And the compiled recipe it was derived from is untouched.
    assert c.config["controllers"]["anchor"]["mode"] == "guard"

"""Anti-trap regression tests — at least one per trap class.

No component may be named or shaped like the four trap classes below. These tests
are the tripwires that keep it that way. Each is named for its trap so a failure
names the regression directly.

============================  =====================================================
Trap                          Test
============================  =====================================================
half-added PID (`k_d`)        :func:`test_trap_kd_field_absent_from_every_controller_config`
floating step budgets         :func:`test_trap_step_budget`
double-subtracted setpoints   :func:`test_trap_double_subtraction_no_public_target_field_to_zero`
`lambda_reduction_on_rollback` :func:`test_trap_rollback_polarity`
============================  =====================================================
"""

from __future__ import annotations

import pytest
from plants.fopdt import FOPDTPlant

from actuator.core.budget import BudgetMismatchError, StepBudget
from actuator.core.cascade import CascadeConfig
from actuator.core.graph import ControllerGraph, FeedforwardStage
from actuator.core.guardrail import GuardrailConfig
from actuator.core.phases import PhaseSchedule
from actuator.core.pi import PIConfig, PINode
from actuator.core.rollback import AmbiguousRollbackKeyError, RollbackPolicy
from actuator.core.select import OverrideSelectConfig
from actuator.core.setpoint import Setpoint

# ==========================================================================
# Trap 1: k_d — a half-added PID term
# ==========================================================================


def test_trap_kd_field_absent_from_every_controller_config():
    for cls in (PIConfig, CascadeConfig, OverrideSelectConfig, GuardrailConfig):
        names = {f for f in cls.__dataclass_fields__}
        assert "k_d" not in names, f"{cls.__name__} grew a k_d field"
        assert not any("derivative" in n for n in names), f"{cls.__name__} grew a D term"


# ==========================================================================
# Trap 2: floating step budgets (independent derivations, disagreeing formulas)
# ==========================================================================


def test_trap_step_budget():
    """The trap is INDEPENDENT derivations disagreeing — so derive independently.

    A test that built one budget and asserted that things derived from it agreed
    with it could not fail. Here two components compute the run length from the
    same token budget two ways — one including world_size, one omitting it — and
    the graph is asked to accept both.
    """
    total_tokens = 8 * 4 * 8 * 2048 * 500
    micro_batch, grad_accum, seq_len, world_size = 4, 8, 2048, 8

    # (a) the CORRECT derivation, the one StepBudget owns
    correct = StepBudget.from_tokens(
        total_tokens=total_tokens, micro_batch=micro_batch, grad_accum=grad_accum,
        world_size=world_size, seq_len=seq_len,
    )

    # (b) the BUG: a derivation that omits world_size
    buggy_steps = total_tokens // (micro_batch * grad_accum * seq_len)
    buggy = StepBudget(
        total_optimizer_steps=buggy_steps, micro_batch=micro_batch,
        grad_accum=grad_accum, world_size=1, seq_len=seq_len,
    )
    assert buggy.total_optimizer_steps == world_size * correct.total_optimizer_steps, (
        "the two formulas must differ by exactly world_size, or this test proves nothing"
    )

    # A phase machine on one derivation and a schedule on the other must not assemble.
    phases = PhaseSchedule([("warm", 0.15), ("gate", 1.0)], buggy)
    with pytest.raises(BudgetMismatchError) as exc:
        ControllerGraph(
            [FeedforwardStage("bits", lambda s: 0.0, knob="bits", budget=correct)],
            budget=correct,
            phases=phases,
        )
    assert "__phases__" in str(exc.value)

    # ...and the disagreement is exactly the 8x of world_size = 8
    assert phases.boundary("warm") > correct.total_optimizer_steps


# ==========================================================================
# Trap 3: double subtraction
# ==========================================================================


BANNED_SETPOINT_FIELDS = ("fairness_gap_target", "setpoint", "target", "alpha",
                          "outer_setpoint", "probe_setpoint", "target_gap")


def test_trap_double_subtraction_no_public_target_field_to_zero():
    """No config anywhere carries a mutable target field, and no private flag to poke.

    Every controller config is inspected, not only PIConfig: a public float such as
    an `outer_setpoint` field on `CascadeConfig`, overwritten by
    `calibrate_from_warm()` on every call, would be the same trap in another config.
    """
    for cls in (PIConfig, CascadeConfig, OverrideSelectConfig, GuardrailConfig):
        fields = set(cls.__dataclass_fields__)
        for banned in BANNED_SETPOINT_FIELDS:
            assert banned not in fields, f"{cls.__name__} grew a mutable target field: {banned}"
    node = PINode(PIConfig(), Setpoint.absolute(0.1))
    assert not hasattr(node, "_relative_target_set")
    assert not hasattr(node, "set_relative_target")


# ==========================================================================
# Trap 4: rollback polarity
# ==========================================================================


def test_trap_rollback_polarity():
    """One declared recipe must move effort toward the objective on all four cells.

    One training script can multiply lambda by the factor and another divide by it —
    same config key, opposite arithmetic, each correct for its own plant.

    Polarity needs TWO signs. Keying off the plant gain alone is right for a
    direct-acting channel (PV is a badness measure) and backwards for a
    reverse-acting one (PV held above a floor): on the entropy channel ``tighten``
    would return ``1/factor``, halving lambda after a mode-collapse rollback. Both
    halves are tested here.
    """
    lambda_before = 1.0
    horizon = 120

    def settle(b0: float, u: float) -> float:
        p = FOPDTPlant(a1=0.85, b0=b0, y0=1.0, noise_sigma=0.0, seed=1,
                       y_min=-50.0, y_max=50.0)
        for _ in range(horizon):
            p.step(u)
        return p.y

    # ---- half 1: direct-acting channels. The PV is a badness measure (drift, KL,
    # quality gap); "toward the objective" means LOWER. K<0 is the stable pairing.
    for label, b0 in (("direct/K<0 (stable)", -0.05), ("direct/K>0 (inconsistent)", 0.05)):
        gain_sign = 1.0 if b0 > 0 else -1.0
        tightened = RollbackPolicy(direction="tighten", factor=2.0).apply(
            lambda_before, gain_sign=gain_sign, action="direct", bounds=(0.0, 5.0)
        )
        relaxed = RollbackPolicy(direction="relax", factor=2.0).apply(
            lambda_before, gain_sign=gain_sign, action="direct", bounds=(0.0, 5.0)
        )
        pv_before = settle(b0, lambda_before)
        assert settle(b0, tightened) < pv_before, f"{label}: tighten raised the badness PV"
        assert settle(b0, relaxed) > pv_before, f"{label}: relax did not back off"

    # ---- half 2: reverse-acting channels. The PV is a goodness measure held above a
    # floor (entropy, worst-group accuracy); "toward the objective" means HIGHER.
    # K>0 is the stable pairing, and this is the half a gain-sign-only rule inverts.
    for label, b0 in (("reverse/K>0 (stable)", 0.05), ("reverse/K<0 (inconsistent)", -0.05)):
        gain_sign = 1.0 if b0 > 0 else -1.0
        tightened = RollbackPolicy(direction="tighten", factor=2.0).apply(
            lambda_before, gain_sign=gain_sign, action="reverse", bounds=(0.0, 5.0)
        )
        relaxed = RollbackPolicy(direction="relax", factor=2.0).apply(
            lambda_before, gain_sign=gain_sign, action="reverse", bounds=(0.0, 5.0)
        )
        pv_before = settle(b0, lambda_before)
        assert settle(b0, tightened) > pv_before, f"{label}: tighten lowered the goodness PV"
        assert settle(b0, relaxed) < pv_before, f"{label}: relax did not back off"


def test_trap_rollback_polarity_ambiguous_key_hard_errors():
    with pytest.raises(AmbiguousRollbackKeyError) as exc:
        GuardrailConfig.from_config(
            {"halt_patience": 3, "lambda_reduction_on_rollback": 0.5}
        )
    message = str(exc.value)
    assert "lambda_reduction_on_rollback" in message
    assert "MULTIPLIES" in message
    assert "DIVIDES" in message
    assert "RollbackPolicy(direction='tighten'" in message

"""The composition hooks under the velocity-form PI.

``retarget()`` is how the cascade moves the inner loop's setpoint, and ``reset()``
is half of the reference rollback sequence. Under the velocity-form law the
integrator is the knob, so neither rewrites an integral from outside the update
loop, and a bumpless retarget is a one-line edit of the previous error. These tests
pin the property that matters: a setpoint move never kicks the knob through the
proportional term, while a real change in the measurement still does.
"""

from __future__ import annotations

import pytest

from actuator.core.pi import PIConfig, PINode, ResetScope
from actuator.core.setpoint import Setpoint

EMA_ALPHAS = [0.0, 0.1, 0.3, 1.0]


def _node(setpoint_value, *, ema_alpha=0.0, k_p=2.0, k_i=0.5, action="direct"):
    return PINode(
        PIConfig(
            k_p=k_p, k_i=k_i, output_min=0.0, output_max=5.0,
            max_decay=1.0, max_increase=1.0, ema_alpha=ema_alpha, action=action,
        ),
        Setpoint.absolute(setpoint_value),
    )


# ==========================================================================
# retarget(bumpless=True): the setpoint step never reaches the P term
# ==========================================================================


@pytest.mark.parametrize("alpha", EMA_ALPHAS)
def test_a_bumpless_retarget_keeps_the_setpoint_step_out_of_the_proportional_term(alpha):
    """Consumer: the cascade, which retargets the inner PI every outer update.
    Failure: every move kicks the knob by ``k_p * (r_new - r_old)``, or the
    transfer also hides a genuine change in the measurement.

    Two identical nodes, one retargeted bumplessly, one not, then one more tick at
    the same raw measurement (under EMA the smoothed value still moves).
    """
    k_p, old_target, new_target = 2.0, 0.10, 0.20
    nodes = {}
    for bumpless in (True, False):
        node = _node(old_target, ema_alpha=alpha, k_p=k_p)
        for m in (0.50, 0.42, 0.36, 0.31):
            node.update(m, 1.0)
        previous = node.state.last_smoothed_measurement
        node.retarget(Setpoint.absolute(new_target), bumpless=bumpless)
        nodes[bumpless] = (node.update(0.31, 1.0)[1], previous)

    (smooth, previous), (kicked, _) = nodes[True], nodes[False]
    measured = smooth["smoothed_measurement"]
    assert smooth["p_term"] == pytest.approx(k_p * (measured - previous), abs=1e-15)
    assert kicked["p_term"] - smooth["p_term"] == pytest.approx(
        -k_p * (new_target - old_target)
    )
    assert smooth["i_term"] == kicked["i_term"]


# ==========================================================================
# The reset -> retarget path (the reference rollback sequence)
# ==========================================================================


def test_full_post_rollback_path_breach_rollback_reset_retarget_is_bumpless():
    """breach -> rollback -> reset -> retarget(bumpless) -> next measurement: the
    first tick after the rollback has no proportional kick, although both the
    setpoint and the measurement moved; only the integral term acts."""
    from actuator.core.guardrail import (
        BestSeenDelta,
        GuardrailConfig,
        GuardrailNode,
    )

    node = _node(0.10, k_p=2.0, k_i=0.5)
    guard = GuardrailNode(
        BestSeenDelta(delta=0.05),
        GuardrailConfig(halt_patience=1, rollback_patience=1, halt_max_checks=5),
    )
    guard.activate()

    output = 1.0
    checkpoint = None
    rolled_back = False
    for step, measurement in enumerate([0.10, 0.10, 0.90, 0.90]):
        output, _ = node.update(measurement, output)
        if step == 1:
            checkpoint = node.state_dict()
        result = guard.check(measurement, step=step)
        if result.should_rollback:
            rolled_back = True
            node.load_state_dict(checkpoint)
            node.reset(ResetScope.INTEGRAL)
            node.retarget(Setpoint.absolute(0.20), bumpless=True)
            break
    assert rolled_back, "the guardrail never rolled back; the scenario proves nothing"

    _, decision = node.update(0.35, output)
    assert decision["p_term"] == 0.0
    assert decision["i_term"] == pytest.approx(0.5 * (0.35 - 0.20))
    assert decision["setpoint"] == 0.20

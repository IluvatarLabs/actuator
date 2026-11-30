"""The executable pack interface, through the ``ifc_pi`` law."""

from __future__ import annotations

import pytest

from actuator.packs.laws import (
    IFCPILaw,
)
from actuator.packs.runtime import (
    Controller,
    Measurement,
)


def _tick(law: Controller, value, state, *, setpoint=0.0):
    measurement = Measurement("signal", value, as_of_step=3, reduce="mean")
    return law.decide(measurement, setpoint, state)


def test_ifc_pi_is_pure_and_conditionally_stops_integrating_at_a_bound() -> None:
    law = IFCPILaw(
        output="weight",
        proportional_gain=1.0,
        integral_gain=1.0,
        output_min=0.0,
        output_max=1.0,
        max_delta=1.0,
    )
    prior = {"output": 1.0, "previous_error": 0.75}
    action, state = _tick(law, 1.0, prior)
    assert prior == {"output": 1.0, "previous_error": 0.75}, "decide mutated caller state"
    assert action.targets == {"weight": 1.0}
    # At the upper bound with the error pushing further, the integral increment is
    # dropped; the proportional increment still sees the change in error.
    assert action.audit["i_term"] == 0.0
    assert action.audit["p_term"] == pytest.approx(0.25)
    assert state["previous_error"] == 1.0

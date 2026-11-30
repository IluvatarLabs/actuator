"""Sensor qualification — a re-export of :mod:`actuator.contract.qualify`.

Everything here is defined in the contract: the gate has to be enforced where the
cap is decided (``actuator.contract.host.preflight``), the contract may not import a
sensor, and qualification is a contract concept anyway — the rule is about what may
*authorize steering*, which is the contract's grant to make.

``from actuator.sensors.qualify import check_gate`` works as well, because the sensor
pack's own tests import it from here. The single definition lives in the contract;
this is one line of indirection with no second copy of the thresholds, the Spearman
implementation or its t-tail.
"""

from __future__ import annotations

from actuator.contract.qualify import (
    DEFAULT_MAX_P,
    DEFAULT_MIN_ABS_RHO,
    DEFAULT_MIN_N,
    Qualification,
    QualificationError,
    check_gate,
    rankdata,
    spearman,
    validate_declared_qualification,
)

__all__ = [
    "DEFAULT_MAX_P",
    "DEFAULT_MIN_ABS_RHO",
    "DEFAULT_MIN_N",
    "Qualification",
    "QualificationError",
    "check_gate",
    "rankdata",
    "spearman",
    "validate_declared_qualification",
]

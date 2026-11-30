"""Re-export of the plant simulator, which ships in the package.

``FOPDTPlant`` lives in ``actuator/contract/_sim.py``: the reference host
(:mod:`actuator.contract.simhost`) is built on it, and the conformance battery
that every adapter must pass cannot import from ``tests/``. The plant tests
import the same objects from here.
"""

from __future__ import annotations

from actuator.contract._sim import (
    FOPDTPlant,
    band_violation,
    exponential_drift,
    integrated_absolute_error,
    step_drift,
)

__all__ = [
    "FOPDTPlant",
    "band_violation",
    "exponential_drift",
    "integrated_absolute_error",
    "step_drift",
]

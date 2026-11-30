"""AHC — the actuation surface: KnobSpec and the verb set.

The write pipeline in particular
(``requested -> deadband -> slew -> clamp -> applied``) is the thing every
downstream receipt quotes, so its provenance shape is a test, not a convention.
"""

from __future__ import annotations

import pytest

from actuator.contract.knobs import (
    KnobSpec,
    WriterWindow,
    stage_write,
)

# ---------------------------------------------------------------------------
# KnobSpec: bounds, slew, deadband, authority
# ---------------------------------------------------------------------------


def _knob(**kw):
    base = {
        "name": "loss.kl_weight",
        "min": 0.0,
        "max": 5.0,
        "max_delta": 0.05,
        "deadband": 1e-3,
        "default": 0.1,
        "writers": (WriterWindow("kl_pi"),),
    }
    base.update(kw)
    return KnobSpec(**base)


def test_slew_limits_both_directions():
    up = stage_write(_knob(), current=1.0, requested=9.0, controller="kl_pi", phase=None)
    down = stage_write(_knob(), current=1.0, requested=-9.0, controller="kl_pi", phase=None)
    assert up.slewed == pytest.approx(1.05)
    assert down.slewed == pytest.approx(0.95)


def test_clamp_is_the_last_gate_and_is_recorded_separately_from_slew():
    prov = stage_write(
        _knob(max_delta=10.0), current=4.9, requested=99.0, controller="kl_pi", phase=None
    )
    assert prov.slewed == pytest.approx(14.9)
    assert prov.clamped == pytest.approx(5.0)
    assert prov.applied == pytest.approx(5.0)

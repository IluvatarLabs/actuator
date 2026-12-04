"""Unit tests for actuator.control.adaptive."""

from __future__ import annotations

import json
import math

import pytest

from actuator.control.adaptive import (
    AdaptiveControllerConfig,
    AdaptiveEntropyController,
    AdaptiveKLController,
)


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="target"):
        AdaptiveControllerConfig(target=-0.1, init_value=0.1)
    with pytest.raises(ValueError, match="factor"):
        AdaptiveControllerConfig(target=0.1, init_value=0.1, factor=1.0)
    with pytest.raises(ValueError, match="init_value"):
        AdaptiveControllerConfig(target=0.1, init_value=20.0, max_value=10.0)
    with pytest.raises(ValueError, match="deadband"):
        AdaptiveControllerConfig(target=0.1, init_value=0.1, deadband=-0.1)
    with pytest.raises(ValueError, match="ema_alpha"):
        AdaptiveControllerConfig(target=0.1, init_value=0.1, ema_alpha=0.0)


def test_adaptive_kl_band_clamping_and_hold() -> None:
    ctrl = AdaptiveKLController(
        target=0.1, init_value=0.1, min_value=0.02, max_value=0.5, factor=2.0, deadband=0.2
    )
    assert ctrl.config.lower_bound == pytest.approx(0.08)
    assert ctrl.config.upper_bound == pytest.approx(0.12)

    # Inside deadband -> hold
    s1 = ctrl.update(0.10, step=1)
    assert s1.action == "hold"
    assert ctrl.kl_coef == pytest.approx(0.1)

    # Above upper bound -> multiply and clamp at max_value
    assert ctrl.update(0.20, step=2).new_value == pytest.approx(0.2)
    assert ctrl.update(0.20, step=3).new_value == pytest.approx(0.4)
    assert ctrl.update(0.20, step=4).new_value == pytest.approx(0.5)
    assert ctrl.kl_coef == pytest.approx(0.5)

    # Below lower bound -> divide down to min_value
    for i in range(6):
        ctrl.update(0.01, step=5 + i)
    assert ctrl.kl_coef == pytest.approx(0.02)


def test_adaptive_entropy_ema_non_finite_and_state_roundtrip() -> None:
    ctrl = AdaptiveEntropyController(
        target=0.5,
        init_value=0.01,
        min_value=0.0,
        max_value=0.5,
        factor=2.0,
        deadband=0.2,
        ema_alpha=0.5,
    )
    # First reading low -> raises entropy bonus
    s0 = ctrl.update(0.2, step=0)
    assert s0.action == "increase"
    assert ctrl.entropy_coef == pytest.approx(0.02)

    # Non-finite reading -> skipped cleanly without corrupting EMA or value
    sn = ctrl.update(float("nan"), step=1)
    assert sn.action == "skip_non_finite"
    assert math.isfinite(ctrl.ema or 0.0)
    assert ctrl.entropy_coef == pytest.approx(0.02)

    # EMA smooths sudden spike: 0.5*0.2 + 0.5*0.8 = 0.5 (inside deadband -> hold)
    s2 = ctrl.update(0.8, step=2)
    assert s2.smoothed == pytest.approx(0.5)
    assert s2.action == "hold"

    # JSON round-trip preserves exact state
    blob = json.dumps(ctrl.state_dict())
    restored = AdaptiveEntropyController(ctrl.config)
    restored.load_state_dict(json.loads(blob))
    assert restored.state_dict() == ctrl.state_dict()

    # apply_to updates target attribute
    class Box:
        entropy_coef = 0.0

    box = Box()
    restored.apply_to(box, "entropy_coef")
    assert box.entropy_coef == pytest.approx(restored.entropy_coef)

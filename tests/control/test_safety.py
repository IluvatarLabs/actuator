"""Unit tests for actuator.control.safety."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from actuator.control.safety import (  # noqa: E402
    ClipMode,
    GradientInterlock,
    NonFiniteSensor,
    SafetyConfig,
    SafetyGuard,
    ZClip,
    ZClipConfig,
    walk_gradients,
)


def test_walk_gradients_matches_torch_clip_norm_and_detects_overflow() -> None:
    a = torch.tensor([3.0, 4.0])
    b = torch.tensor([12.0])
    walk = walk_gradients(grads=[a, b])
    assert not walk.non_finite
    assert not walk.unmeasurable
    assert walk.n_tensors == 2
    assert walk.n_non_finite == 0
    assert walk.grad_norm == pytest.approx(13.0)

    # Overflow in combined norm (all tensors individually finite)
    huge = torch.tensor([1e38], dtype=torch.float32)
    walk_ov = walk_gradients(grads=[huge, huge.clone()])
    assert walk_ov.non_finite
    assert walk_ov.n_non_finite == 0
    assert math.isnan(walk_ov.grad_norm)
    assert "overflowed" in walk_ov.cause


def test_non_finite_sensor_checks_direct_loss_and_grads() -> None:
    sensor = NonFiniteSensor()
    clean = sensor.check(grads=[torch.tensor([1.0, 2.0])], loss=torch.tensor(0.5))
    assert not clean.detected
    assert clean.value == 0.0

    bad_loss = sensor.check(grads=[torch.tensor([1.0])], loss=torch.tensor(float("nan")))
    assert bad_loss.detected
    assert bad_loss.loss_non_finite
    assert bad_loss.value == 1.0


def test_gradient_interlock_protects_weights_from_nan_corruption() -> None:
    model = torch.nn.Linear(4, 2, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    model.weight.grad = torch.full_like(model.weight, float("nan"))

    interlock = GradientInterlock(armed=True)
    walk = walk_gradients(model.parameters())
    zeroed = interlock.check_and_neutralize(model, walk, step=7)
    assert zeroed == 1
    assert interlock.breaches == 1
    assert interlock.prevented == 1
    assert interlock.breaching_update_applied is False

    opt.step()
    assert torch.isfinite(model.weight).all()

    # Disarmed interlock records breach without neutralizing
    disarmed = GradientInterlock(armed=False)
    model.weight.grad = torch.full_like(model.weight, float("nan"))
    assert disarmed.check_and_neutralize(model, walk_gradients(model.parameters()), step=8) is None
    assert disarmed.breaching_update_applied is True


@pytest.mark.parametrize("mode", [ClipMode.RECIPROCAL, ClipMode.MAX, ClipMode.MEAN])
def test_zclip_modes_latch_and_state_roundtrip(mode: ClipMode) -> None:
    cfg = ZClipConfig(
        alpha_new=0.1, z_threshold=2.0, warmup_steps=5, mode=mode, halt_consecutive=3
    )
    zc = ZClip(cfg)
    for g in (1.0, 1.1, 0.9, 1.05, 0.95):
        res = zc.update(g)
        assert res.in_warmup
        assert not res.fired

    # First post-warmup calm observation arms tracker
    calm = zc.update(1.0)
    assert calm.armed
    assert not calm.fired

    # Sustained spikes fire and latch after halt_consecutive strikes
    for _ in range(3):
        spike = zc.update(50.0)
        assert spike.fired
        assert spike.clipped_norm < 50.0
    assert zc.latched

    # Non-finite input preserves latch and statistics
    mean_before = zc.mean
    nf = zc.update(float("nan"))
    assert nf.non_finite
    assert zc.latched
    assert zc.mean == mean_before

    blob = json.dumps(zc.state_dict())
    restored = ZClip(cfg)
    restored.load_state_dict(json.loads(blob))
    assert restored.state_dict() == zc.state_dict()


def test_safety_guard_end_to_end_clip_interlock_backoff_and_rollback() -> None:
    model = torch.nn.Linear(4, 2, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    guard = SafetyGuard(
        SafetyConfig(
            interlock=True,
            zclip=True,
            zclip_config=ZClipConfig(warmup_steps=4, z_threshold=2.0, halt_consecutive=2),
            max_grad_norm=5.0,
            max_consecutive_non_finite=2,
            loss_warmup_steps=2,
            loss_spike_factor=2.5,
            loss_spike_patience=2,
            lr_backoff_factor=0.5,
            max_lr_backoffs=1,
            halt_on_rollback=True,
        )
    )
    control = SimpleNamespace(should_training_stop=False)
    state = SimpleNamespace(global_step=0)

    # Save healthy checkpoint
    state.global_step = 4
    guard.on_save(None, state, control)
    assert guard.latest_checkpoint == "checkpoint-4"

    # Warmup ZClip with varied finite norms
    for i, val in enumerate((0.5, 0.7, 0.6, 0.8), start=1):
        model.weight.grad = torch.full_like(model.weight, val)
        res = guard.before_optimizer_step(model, step=i, optimizer=opt)
        assert not res.non_finite.detected

    # Huge finite gradient gets clipped by ZClip below hard_max_grad_norm
    model.weight.grad = torch.full_like(model.weight, 100.0)
    res_spike = guard.before_optimizer_step(model, step=5, optimizer=opt)
    assert res_spike.zclip is not None and res_spike.zclip.fired
    assert res_spike.applied_clip_bound is not None
    assert walk_gradients(model.parameters()).grad_norm <= res_spike.applied_clip_bound + 1e-4

    # Repeated non-finite grads neutralized by interlock -> rollback requested on 2nd
    for s in (6, 7):
        state.global_step = s
        model.weight.grad = torch.full_like(model.weight, float("nan"))
        guard.on_pre_optimizer_step(None, state, control, model=model, optimizer=opt)
        assert torch.all(model.weight.grad == 0.0)
    assert guard.rollback_request is not None
    assert guard.rollback_request.checkpoint == "checkpoint-4"
    assert guard.rollback_request.reason == "repeated_non_finite_gradients"
    assert control.should_training_stop is True

    # JSON state_dict round-trip
    blob = json.dumps(guard.state_dict())
    restored = SafetyGuard(guard.config)
    restored.load_state_dict(json.loads(blob))
    assert restored.state_dict() == guard.state_dict()

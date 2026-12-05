"""Anti-trap regression tests for ML-native closed-loop control.

Each test pins a concrete failure mode that silently breaks training loops:

1. Polarity inversion on direct-acting KL control vs reverse-acting multiplicative dual control.
2. Multiplicative zero-trap where ``0.0 * factor == 0.0`` leaves a controller
   stuck at zero permanently.
3. Silent ``0.0`` substitution on unmeasurable or partially non-finite
   gradients, or division-by-epsilon on flat ZClip warm-up.
4. Blind gradient-norm sensing behind a trainer's fixed clip or loss-scaled fp16.
5. LR scheduler overwriting an emergency LR backoff on the very next scheduler step.
6. Control omission leaking hooks or mutating the trainer.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from actuator.control import (
    AdaptiveControllerConfig,
    AdaptiveKLController,
    ControlConfig,
    MultiplicativeDualController,
    NonFiniteSensor,
    SafetyConfig,
    SafetyGuard,
    ZClip,
    ZClipConfig,
    attach_control,
    walk_gradients,
)


def test_trap_polarity_kl_direct_vs_reverse_acting() -> None:
    """High KL raises kl_coef; reverse-acting dual controller flips polarity cleanly."""
    kl = AdaptiveKLController(target=0.1, init_value=0.1, factor=2.0, deadband=0.2)
    step_high_kl = kl.update(0.25)
    assert step_high_kl.action == "increase"
    assert kl.kl_coef == pytest.approx(0.2)
    step_low_kl = kl.update(0.01)
    assert step_low_kl.action == "decrease"
    assert kl.kl_coef == pytest.approx(0.1)

    rev = MultiplicativeDualController(
        AdaptiveControllerConfig(target=0.5, init_value=0.02, factor=2.0, deadband=0.2),
        direct_acting=False,
    )
    assert rev.update(0.1).action == "increase"
    assert rev.value == pytest.approx(0.04)
    assert rev.update(0.9).action == "decrease"
    assert rev.value == pytest.approx(0.02)


def test_trap_multiplicative_zero_stickiness() -> None:
    """A controller starting at 0.0 must still step up via zero_step when triggered."""
    kl = AdaptiveKLController(
        target=0.1, init_value=0.0, min_value=0.0, max_value=1.0, factor=2.0, zero_step=1e-3
    )
    res = kl.update(0.5)
    assert res.action == "increase"
    assert kl.kl_coef == pytest.approx(1e-3)
    kl.update(0.5)
    assert kl.kl_coef == pytest.approx(2e-3)


def test_trap_never_substitute_zero_for_unmeasurable_or_partial_nan() -> None:
    """Empty grads, partial NaNs, and zero-variance ZClip never emit fake clean numbers."""
    torch = pytest.importorskip("torch")

    p_no_grad = torch.nn.Parameter(torch.ones(4))
    empty_walk = walk_gradients([p_no_grad])
    assert empty_walk.unmeasurable
    assert math.isnan(empty_walk.grad_norm)
    nf_empty = NonFiniteSensor().check(walk=empty_walk)
    assert nf_empty.unmeasurable
    assert math.isnan(nf_empty.value)

    p_ok = torch.nn.Parameter(torch.ones(4))
    p_ok.grad = torch.ones(4)
    p_nan = torch.nn.Parameter(torch.ones(4))
    p_nan.grad = torch.tensor([1.0, float("nan"), 0.0, 0.0])
    partial_walk = walk_gradients([p_ok, p_nan])
    assert partial_walk.non_finite
    assert not partial_walk.unmeasurable
    assert math.isnan(partial_walk.grad_norm)
    assert partial_walk.n_non_finite == 1

    zclip = ZClip(ZClipConfig(warmup_steps=4, z_threshold=2.0))
    for _ in range(4):
        zclip.update(1.0)
    flat_step = zclip.update(1.00001)
    assert flat_step.degenerate_variance
    assert not flat_step.armed
    assert not flat_step.fired
    assert math.isnan(flat_step.z)


def test_trap_blind_grad_sensing_and_fp16_scaler_refusal() -> None:
    """ZClip adopts trainer.args.max_grad_norm and refuses loss-scaled fp16."""
    trainer = SimpleNamespace(
        args=SimpleNamespace(max_grad_norm=1.0, fp16=False),
        accelerator=SimpleNamespace(scaler=None),
    )
    guard = SafetyGuard(SafetyConfig(zclip=True))
    guard.attach_trainer(trainer)
    assert trainer.args.max_grad_norm == 0.0
    assert guard.hard_max_grad_norm == pytest.approx(1.0)

    fp16_trainer = SimpleNamespace(
        args=SimpleNamespace(max_grad_norm=1.0, fp16=True),
        accelerator=SimpleNamespace(scaler=None),
    )
    with pytest.raises(ValueError, match="fp16"):
        SafetyGuard(SafetyConfig(zclip=True)).attach_trainer(fp16_trainer)

    scaler_trainer = SimpleNamespace(
        args=SimpleNamespace(max_grad_norm=1.0, fp16=False),
        accelerator=SimpleNamespace(scaler=object()),
    )
    with pytest.raises(ValueError, match="GradScaler"):
        SafetyGuard(SafetyConfig(zclip=True)).attach_trainer(scaler_trainer)


def test_trap_lr_scheduler_cannot_undo_lr_backoff_or_plateau_decay() -> None:
    """LR decay must scale scheduler.base_lrs so subsequent scheduler.step() keeps it."""
    torch = pytest.importorskip("torch")

    param = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([param], lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda step: 1.0)
    opt.step()
    sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-2)

    guard = SafetyGuard(
        SafetyConfig(
            loss_warmup_steps=2,
            loss_spike_factor=2.0,
            loss_spike_patience=1,
            lr_backoff_factor=0.5,
            max_lr_backoffs=2,
        )
    )
    guard.observe_loss(1.0, step=1, optimizer=opt, lr_scheduler=sched)
    guard.observe_loss(1.0, step=2, optimizer=opt, lr_scheduler=sched)
    action = guard.observe_loss(5.0, step=3, optimizer=opt, lr_scheduler=sched)
    assert action == "lr_backoff"
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-3)
    opt.step()
    sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-3)


def test_trap_complete_omission_leaves_trainer_untouched() -> None:
    """None or ControlConfig.none() must add zero callbacks and wrap nothing."""
    callbacks: list[object] = []

    def compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None):
        return 0.0

    trainer = SimpleNamespace(
        args=SimpleNamespace(max_grad_norm=1.0, restore_callback_states_from_checkpoint=False),
        compute_loss=compute_loss,
        add_callback=callbacks.append,
    )
    for cfg in (None, ControlConfig.none(), ControlConfig()):
        session = attach_control(trainer, cfg)
        assert not session.attached
        assert session.callback is None
        assert callbacks == []
        assert trainer.compute_loss is compute_loss
        assert trainer.args.max_grad_norm == 1.0
        assert trainer.args.restore_callback_states_from_checkpoint is False

"""Unit tests for actuator.control.early_stop."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from actuator.control.early_stop import EarlyStopConfig, PlateauEarlyStop


def test_plateau_decay_then_stop_keeping_best_checkpoint() -> None:
    opt = SimpleNamespace(param_groups=[{"lr": 2e-4}])
    sched = SimpleNamespace(base_lrs=[2e-4], _last_lr=[2e-4])
    es = PlateauEarlyStop(
        EarlyStopConfig(
            metric="eval_loss",
            mode="min",
            min_delta=0.01,
            patience=2,
            lr_decay_factor=0.5,
            max_lr_decays=1,
        )
    )

    assert es.observe(1.50, step=10, optimizer=opt, lr_scheduler=sched).improved
    assert es.observe(1.20, step=20, optimizer=opt, lr_scheduler=sched).improved
    assert es.best_checkpoint == "checkpoint-20"

    # Two non-improving evals -> first plateau triggers LR decay, NOT stop
    d1 = es.observe(1.21, step=30, optimizer=opt, lr_scheduler=sched)
    assert d1.action == "continue"
    d2 = es.observe(1.22, step=40, optimizer=opt, lr_scheduler=sched)
    assert d2.action == "decay_lr"
    assert not es.stopped
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert sched.base_lrs == [pytest.approx(1e-4)]

    # Sustained plateau after decay budget exhausted -> clean early stop
    assert es.observe(1.25, step=50, optimizer=opt, lr_scheduler=sched).action == "continue"
    d_stop = es.observe(1.30, step=60, optimizer=opt, lr_scheduler=sched)
    assert d_stop.action == "stop"
    assert es.stopped
    assert es.best_checkpoint == "checkpoint-20"
    assert es.best_step == 20


def test_non_finite_warmup_callback_and_state_roundtrip() -> None:
    es = PlateauEarlyStop(
        EarlyStopConfig(metric="loss", mode="min", patience=1, max_lr_decays=0, warmup_evals=1)
    )
    control = SimpleNamespace(should_save=False, should_training_stop=False)
    state = SimpleNamespace(global_step=5)

    # Reads eval_loss fallback when metric="loss"
    es.on_evaluate(None, state, control, metrics={"eval_loss": 1.0})
    assert control.should_save
    assert not control.should_training_stop

    # Non-finite ignored cleanly
    dec_nan = es.observe(float("nan"), step=6)
    assert dec_nan.action == "skip_non_finite"

    # Next non-improving eval triggers stop
    control.should_save = False
    state.global_step = 10
    es.on_evaluate(None, state, control, metrics={"eval_loss": 1.1})
    assert control.should_training_stop
    assert not control.should_save

    # Unknown HF lifecycle hook is a clean no-op
    assert es.on_train_begin(None, state, control) is control

    blob = json.dumps(es.state_dict())
    restored = PlateauEarlyStop(es.config)
    restored.load_state_dict(json.loads(blob))
    assert restored.state_dict() == es.state_dict()

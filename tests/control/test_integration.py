"""End-to-end integration tests for ControlConfig and attach_control."""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import pytest

from actuator.control import (
    AdaptiveControllerConfig,
    ControlConfig,
    CurriculumConfig,
    EarlyStopConfig,
    PreservationAnchorConfig,
    SafetyConfig,
    ZClipConfig,
    attach_control,
)


def test_control_config_from_dict_and_to_dict_roundtrip() -> None:
    raw = {
        "enabled": True,
        "safety": {
            "interlock": True,
            "zclip": True,
            "zclip_config": {"warmup_steps": 10, "mode": "max"},
        },
        "preserve": {"kl_coef": 0.05, "every_n_steps": 2, "replay_ratio": 0.1},
        "adaptive_kl": {"target": 0.1, "init_value": 0.05, "factor": 1.5},
        "adaptive_entropy": {"target": 0.4, "init_value": 0.01, "factor": 1.5},
        "curriculum": {"goldilocks_low": 0.2, "goldilocks_high": 0.8},
        "early_stop": {"patience": 2, "lr_decay_factor": 0.5},
    }
    cfg = ControlConfig.from_dict(raw)
    assert cfg.is_active
    assert cfg.safety is not None and cfg.safety.zclip_config.warmup_steps == 10
    assert cfg.preserve is not None and cfg.preserve.kl_coef == 0.05
    assert cfg.adaptive_kl is not None and cfg.adaptive_kl.target == 0.1
    assert cfg.adaptive_entropy is not None and cfg.adaptive_entropy.target == 0.4
    assert cfg.curriculum is not None and cfg.curriculum.goldilocks_high == 0.8
    assert cfg.early_stop is not None and cfg.early_stop.patience == 2
    assert isinstance(cfg.to_dict(), dict)

    assert not ControlConfig.from_dict(None).is_active
    assert not ControlConfig.from_dict({"enabled": False, "safety": {}}).is_active


def test_attach_control_steers_trainer_beta_entropy_and_checkpoints_state() -> None:
    callbacks: list[object] = []

    class MockTrainer:
        def __init__(self) -> None:
            self.args = SimpleNamespace(
                max_grad_norm=1.0,
                fp16=False,
                restore_callback_states_from_checkpoint=False,
            )
            self.accelerator = SimpleNamespace(scaler=None)
            self.state = SimpleNamespace(global_step=0)
            self.beta = 0.05
            self.entropy_coef = 0.01

        def add_callback(self, cb) -> None:
            callbacks.append(cb)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            return 0.0

    trainer = MockTrainer()
    cfg = ControlConfig(
        safety=SafetyConfig(zclip=True, zclip_config=ZClipConfig(warmup_steps=5)),
        adaptive_kl=AdaptiveControllerConfig(
            target=0.1, init_value=0.05, factor=2.0, deadband=0.2
        ),
        adaptive_entropy=AdaptiveControllerConfig(
            target=0.5, init_value=0.01, factor=2.0, deadband=0.2
        ),
        curriculum=CurriculumConfig(),
        early_stop=EarlyStopConfig(patience=1, max_lr_decays=0),
    )
    session = attach_control(trainer, cfg)
    assert session.attached
    assert len(callbacks) == 1
    assert trainer.args.max_grad_norm == 0.0
    assert trainer.args.restore_callback_states_from_checkpoint is True

    cb = session.callback
    control = SimpleNamespace(should_save=False, should_training_stop=False)
    trainer.state.global_step = 1

    # High KL raises trainer.beta; low entropy raises trainer.entropy_coef
    cb.on_log(trainer.args, trainer.state, control, logs={"kl": 0.3, "entropy": 0.1})
    assert trainer.beta == pytest.approx(0.10)
    assert trainer.entropy_coef == pytest.approx(0.02)

    # Early-stop callback hooks through unified callback
    cb.on_evaluate(trainer.args, trainer.state, control, metrics={"eval_loss": 1.0})
    assert control.should_save
    trainer.state.global_step = 2
    cb.on_evaluate(trainer.args, trainer.state, control, metrics={"eval_loss": 1.2})
    assert control.should_training_stop

    # ExportableState checkpoint save & restore into a fresh session
    saved = json.loads(json.dumps(session.state_dict()))
    trainer2 = MockTrainer()
    session2 = attach_control(trainer2, cfg)
    session2.callback.control_state = saved
    session2.callback.on_train_begin(trainer2.args, trainer2.state, control)
    assert session2.adaptive_kl.kl_coef == pytest.approx(0.10)
    assert session2.adaptive_entropy.entropy_coef == pytest.approx(0.02)
    assert session2.early_stop.stopped is True


def test_attach_control_adaptive_kl_with_preserve_updates_only_on_measured_steps() -> None:
    torch = pytest.importorskip("torch")
    callbacks: list[object] = []

    class TinyLora(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(4, 4))
            self.adapter = True

        @contextlib.contextmanager
        def disable_adapter(self):
            prev = self.adapter
            self.adapter = False
            try:
                yield
            finally:
                self.adapter = prev

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            x = torch.nn.functional.one_hot(input_ids, num_classes=4).float()
            logits = x @ (self.w if self.adapter else torch.zeros_like(self.w))
            return SimpleNamespace(logits=logits)

    class MockTrainer:
        def __init__(self) -> None:
            self.args = SimpleNamespace(
                max_grad_norm=0.0, fp16=False, restore_callback_states_from_checkpoint=True
            )
            self.state = SimpleNamespace(global_step=0)
            self.current_gradient_accumulation_steps = 1
            self.model_accepts_loss_kwargs = False
            self.compute_loss_func = None

        def add_callback(self, cb) -> None:
            callbacks.append(cb)

        def compute_loss(self, m, inp, return_outputs=False, num_items_in_batch=None):
            out = m(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"])
            loss = out.logits.pow(2).mean()
            return (loss, out) if return_outputs else loss

    torch.manual_seed(0)
    model = TinyLora()
    trainer = MockTrainer()
    session = attach_control(
        trainer,
        ControlConfig(
            preserve=PreservationAnchorConfig(kl_coef=0.1, every_n_steps=2),
            adaptive_kl=AdaptiveControllerConfig(
                target=0.01, init_value=0.1, factor=2.0, deadband=0.1
            ),
        ),
    )
    inputs = {
        "input_ids": torch.randint(0, 4, (2, 4)),
        "attention_mask": torch.ones(2, 4, dtype=torch.long),
        "labels": torch.randint(0, 4, (2, 4)),
    }
    control = SimpleNamespace()

    # Step 0: measured -> adaptive_kl updates once (0.1 -> 0.2)
    trainer.state.global_step = 0
    trainer.compute_loss(model, inputs)
    session.callback.on_step_end(trainer.args, trainer.state, control)
    assert session.adaptive_kl.steps == 1
    assert session.preserve.kl_coef == pytest.approx(0.2)

    # Step 1: skipped by every_n_steps=2 -> adaptive_kl MUST NOT double-update on stale last_kl
    trainer.state.global_step = 1
    trainer.compute_loss(model, inputs)
    session.callback.on_step_end(trainer.args, trainer.state, control)
    assert session.adaptive_kl.steps == 1
    assert session.preserve.kl_coef == pytest.approx(0.2)


def test_real_transformers_callback_handler_and_exportable_state() -> None:
    """Verify ExportableState + CallbackHandler compatibility against installed transformers."""
    transformers = pytest.importorskip("transformers")
    from transformers.trainer_callback import (
        CallbackHandler,
        ExportableState,
        TrainerCallback,
        TrainerControl,
        TrainerState,
    )

    class StubTrainer:
        def __init__(self) -> None:
            self.args = SimpleNamespace(
                max_grad_norm=1.0, fp16=False, restore_callback_states_from_checkpoint=False
            )
            self.accelerator = SimpleNamespace(scaler=None)
            self.state = TrainerState()
            self.beta = 0.05
            self.callbacks: list[object] = []

        def add_callback(self, cb) -> None:
            self.callbacks.append(cb)

        def compute_loss(self, m, inp, return_outputs=False, num_items_in_batch=None):
            return 0.0

    trainer = StubTrainer()
    session = attach_control(
        trainer,
        ControlConfig(
            safety=SafetyConfig(zclip=True),
            adaptive_kl=AdaptiveControllerConfig(target=0.1, init_value=0.05, factor=2.0),
            early_stop=EarlyStopConfig(patience=2),
        ),
    )
    cb = session.callback
    assert isinstance(cb, TrainerCallback)
    assert isinstance(cb, ExportableState)

    handler = CallbackHandler(
        [cb], model=None, processing_class=None, optimizer=None, lr_scheduler=None
    )
    state = TrainerState()
    control = TrainerControl()
    handler.on_train_begin(trainer.args, state, control)
    handler.on_log(trainer.args, state, control, logs={"kl": 0.5, "loss": 1.0})
    assert trainer.beta == pytest.approx(0.10)

    exported = cb.state()
    assert "args" in exported and "attributes" in exported
    rebuilt = type(cb).from_state(exported)
    assert rebuilt.control_state["adaptive_kl"]["value"] == pytest.approx(0.10)
    assert transformers.__version__


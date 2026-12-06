#!/usr/bin/env python3
"""Attach Actuator's ML-native closed-loop control to any Hugging Face / TRL trainer.

Control is strictly optional and requires zero calibration passes:
- ``SafetyGuard``: O(1)-sync non-finite gradient interlock, adaptive EMA ZClip,
  and sustained loss-spike LR backoff / rollback signaling.
- ``PreservationAnchor``: live-batch KL-to-reference penalty using LoRA
  ``disable_adapter()`` (no second copy of the base weights).
- ``AdaptiveKLController``: deadband multiplicative dual KL adjustment.

Early stopping on a development split is not part of ``actuator.control``: it is the native
trainer's own ``EarlyStoppingCallback`` (transformers), which ``actuator train --early-stop``
(or ``training.select_best: true`` with ``training.early_stopping_patience`` in a recipe) turns on.

Run the zero-GPU walkthrough right away:

    python examples/attach_control_trl.py

Or import :func:`build_guarded_sft_trainer` to wrap a real TRL ``SFTTrainer``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from actuator.control import (
    AdaptiveControllerConfig,
    ControlConfig,
    ControlSession,
    PreservationAnchorConfig,
    SafetyConfig,
    ZClipConfig,
    attach_control,
)


def default_control_config() -> ControlConfig:
    """Build a composable ML-native control configuration."""
    return ControlConfig(
        safety=SafetyConfig(
            interlock=True,
            zclip=True,
            zclip_config=ZClipConfig(warmup_steps=5, z_threshold=2.5),
            loss_warmup_steps=3,
            loss_spike_factor=3.0,
            loss_spike_patience=2,
            lr_backoff_factor=0.5,
            max_lr_backoffs=2,
        ),
        preserve=PreservationAnchorConfig(
            kl_coef=0.05,
            every_n_steps=4,
        ),
        adaptive_kl=AdaptiveControllerConfig(
            target=0.06,
            init_value=0.05,
            min_value=0.01,
            max_value=0.40,
            factor=1.25,
            deadband=0.2,
        ),
    )


def build_guarded_sft_trainer(
    model: Any,
    tokenizer: Any,
    train_dataset: Any,
    *,
    output_dir: str = "runs/guarded-sft",
    control: ControlConfig | None = None,
    **sft_kwargs: Any,
) -> tuple[Any, ControlSession]:
    """Wrap a stock TRL ``SFTTrainer`` with Actuator's ML-native control hooks."""
    from trl import SFTConfig, SFTTrainer

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        args=SFTConfig(output_dir=output_dir, **sft_kwargs),
    )
    session = attach_control(trainer, control or default_control_config())
    return trainer, session


@dataclass
class _DemoTrainer:
    """Minimal trainer double for running the control walkthrough without a GPU."""

    beta: float = 0.05
    callbacks: list[Any] | None = None

    def __post_init__(self) -> None:
        if self.callbacks is None:
            self.callbacks = []

    def add_callback(self, callback: Any) -> None:
        assert self.callbacks is not None
        self.callbacks.append(callback)

    def compute_loss(self, model: Any, inputs: Any, return_outputs: bool = False) -> Any:
        return 0.0


def run_walkthrough() -> int:
    """Exercise SafetyGuard and AdaptiveKLController locally."""
    trainer = _DemoTrainer()
    session = attach_control(trainer, default_control_config())
    assert session.attached
    assert session.safety is not None
    assert session.adaptive_kl is not None

    optimizer = type("Opt", (), {"param_groups": [{"lr": 2e-4}]})()

    print("1. Adaptive KL controller (target=0.06, deadband=20%):")
    for step, kl in ((1, 0.06), (2, 0.14), (3, 0.18), (4, 0.02)):
        update = session.adaptive_kl.update(kl, step=step)
        print(
            f"   step={step} kl={kl:.3f} -> action={update.action:<8s} "
            f"kl_coef={update.new_value:.4f}"
        )

    print("\n2. SafetyGuard loss-spike detection & automatic LR backoff:")
    for step, loss in ((1, 1.5), (2, 1.4), (3, 1.3), (4, 6.2), (5, 6.5)):
        status = session.safety.observe_loss(loss, step=step, optimizer=optimizer)
        print(
            f"   step={step} loss={loss:.2f} -> status={status:<10s} "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

    print("\nSerialized checkpoint state keys:", sorted(session.state_dict()))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_walkthrough())

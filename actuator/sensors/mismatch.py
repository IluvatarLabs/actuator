"""Trainer-vs-inference KL.

This module owns no divergence math.  It binds the trainer and inference logits
to the single masked-KL kernel in :mod:`actuator.sensors.kl`, keeping this signal
distinct from preservation KL while making the arithmetic identical.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from actuator.sensors.base import Measurement
from actuator.sensors.kl import MaskPolicy, ProbeKLContext, ProbeKLSensor

__all__ = ["MismatchContext", "TrainerInferenceMismatchSensor"]


@dataclass(frozen=True)
class MismatchContext:
    trainer_logits: torch.Tensor
    inference_logits: torch.Tensor
    attention_mask: torch.Tensor | None = None
    labels: torch.Tensor | None = None


@dataclass
class TrainerInferenceMismatchSensor:
    mask_policy: MaskPolicy
    name: str = "mismatch.kl"
    temperature: float = 1.0
    t_squared: bool = False
    reduce: str = "mean"

    def measure(self, ctx: MismatchContext, step: int) -> Measurement:
        sensor = ProbeKLSensor(
            mask_policy=self.mask_policy,
            t_squared=self.t_squared,
            name=self.name,
            temperature=self.temperature,
            reduce=self.reduce,
            meta_extra={"comparison": "trainer-vs-inference"},
        )
        return sensor.measure(
            ProbeKLContext(
                reference_logits=ctx.trainer_logits,
                policy_logits=ctx.inference_logits,
                attention_mask=ctx.attention_mask,
                labels=ctx.labels,
            ),
            step,
        )

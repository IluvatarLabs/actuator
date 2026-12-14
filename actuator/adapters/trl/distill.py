"""Knowledge distillation on stock TRL ``SFTTrainer``.

The student keeps TRL's supervised SFT loss while a frozen, explicitly identified
teacher supplies forward ``KL(teacher || student)`` over the same labelled tokens:

``supervised_loss + distill_weight * T**2 * masked_kl(teacher_logits, student_logits)``.

The teacher runs in ``eval()`` under ``torch.no_grad()`` with all parameters
frozen so gradients flow strictly into student parameters through a single
backward pass.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from trl import SFTTrainer

__all__ = ["ActuatorDistillTrainer", "DistillationTier", "masked_kl", "resolve_teacher_source"]


def resolve_teacher_source(teacher_source: str, model_source: str) -> str:
    """Resolve ``teacher_source``, mapping ``"self"`` to ``model_source``."""
    text = str(teacher_source).strip()
    if text.lower() == "self":
        return str(model_source)
    return str(teacher_source)


def masked_kl(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    labels: torch.Tensor,
    temperature: float = 1.0,
    t_squared: bool = True,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Mean forward KL(teacher || student) over labelled next-token positions.

    Computes log-probabilities in float32 for numerical stability across bf16/fp16
    student/teacher models. Returns a zero tensor attached to ``student_logits``
    if no active tokens exist in ``labels``.
    """
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and positive, got {temperature!r}")
    mask = labels != ignore_index
    active = mask.sum()
    if int(active.item()) == 0:
        return student_logits.sum() * 0.0
    t_flat = teacher_logits[mask].float() / temperature
    s_flat = student_logits[mask].float() / temperature
    t_log_probs = F.log_softmax(t_flat, dim=-1)
    s_log_probs = F.log_softmax(s_flat, dim=-1)
    kl_per_token = F.kl_div(s_log_probs, t_log_probs, log_target=True, reduction="none").sum(dim=-1)
    mean_kl = kl_per_token.mean().to(dtype=student_logits.dtype)
    if t_squared:
        mean_kl = mean_kl * (temperature * temperature)
    return mean_kl


@dataclass
class DistillationTier:
    """Live distillation loss state and telemetry."""

    weight: float
    start_weight: float
    teacher_source: str
    temperature: float
    t_squared: bool = True
    self_distill: bool = False
    weight_in_force: float = 0.0
    last_supervised_loss: float = float("nan")
    last_train_kl: float = float("nan")
    last_contribution: float = float("nan")
    last_total_loss: float = float("nan")
    last_step: int = -1
    teacher_forwards: int = 0
    non_finite: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "weight": self.weight,
            "weight_in_force": self.weight_in_force,
            "teacher_source": self.teacher_source,
            "self_distill": self.self_distill,
            "temperature": self.temperature,
            "t_squared": self.t_squared,
            "last_supervised_loss": self.last_supervised_loss,
            "last_train_kl": self.last_train_kl,
            "last_contribution": self.last_contribution,
            "last_total_loss": self.last_total_loss,
            "last_step": self.last_step,
            "teacher_forwards": self.teacher_forwards,
            "non_finite": self.non_finite,
            "teacher_frozen": True,
        }


class ActuatorDistillTrainer(SFTTrainer):
    """TRL ``SFTTrainer`` plus a frozen-teacher masked-KL distillation term."""

    def __init__(
        self,
        *args: Any,
        teacher_model: Any,
        teacher_source: str,
        distill_weight: float,
        distill_temperature: float,
        self_distill: bool = False,
        **kwargs: Any,
    ) -> None:
        weight = float(distill_weight)
        temperature = float(distill_temperature)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(
                f"distill_weight must be a finite nonnegative value, got {weight!r}"
            )
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(
                f"distill_temperature must be a positive finite value, got {temperature!r}"
            )
        if not str(teacher_source):
            raise ValueError("teacher_source must identify the frozen teacher")
        trainer_args = kwargs.get("args")
        if trainer_args is not None and getattr(trainer_args, "loss_type", None) != "nll":
            raise ValueError(
                "ActuatorDistillTrainer requires SFTConfig(loss_type='nll') so the "
                "single student forward returns logits for masked KL."
            )

        super().__init__(*args, **kwargs)

        teacher_model.requires_grad_(False)
        teacher_model.eval()
        if self.is_deepspeed_enabled:
            from trl.models import prepare_deepspeed

            self.teacher_model = prepare_deepspeed(teacher_model, self.accelerator)
        else:
            self.teacher_model = self.accelerator.prepare_model(
                teacher_model, evaluation_mode=True
            )
        self.teacher_model.requires_grad_(False)
        self.teacher_model.eval()

        self.actuator_distill = DistillationTier(
            weight=weight,
            start_weight=weight,
            teacher_source=str(teacher_source),
            temperature=temperature,
            self_distill=bool(self_distill),
        )

    def compute_loss(  # type: ignore[override]
        self,
        model: Any,
        inputs: Mapping[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        """Return supervised SFT loss plus weighted teacher KL in a single backward graph."""
        labels = inputs.get("labels")
        attention_mask = inputs.get("attention_mask")
        input_ids = inputs.get("input_ids")
        if labels is None or attention_mask is None or input_ids is None:
            missing = [
                name
                for name, value in (
                    ("input_ids", input_ids),
                    ("attention_mask", attention_mask),
                    ("labels", labels),
                )
                if value is None
            ]
            raise ValueError(
                f"distillation requires tokenized SFT inputs with {missing}; the "
                "labels mask defines which next-token positions enter KL."
            )

        if not model.training and not return_outputs:
            return super().compute_loss(
                model,
                inputs,
                return_outputs=False,
                num_items_in_batch=num_items_in_batch,
            )

        # Call base HF Trainer.compute_loss directly so the model runs a single
        # differentiable forward pass (fused_lm_head=False) producing both the
        # supervised NLL loss and full student logits. TRL 1.19's SFTTrainer.compute_loss
        # recomputes logits inside torch.no_grad() when return_outputs=True, which would
        # detach student logits and zero out distillation gradients.
        fwd_inputs = dict(inputs)
        fwd_inputs["use_cache"] = False
        if getattr(self, "aux_loss_enabled", False):
            fwd_inputs["output_router_logits"] = True
        supervised, outputs = super(SFTTrainer, self).compute_loss(
            model,
            fwd_inputs,
            return_outputs=True,
            num_items_in_batch=num_items_in_batch,
        )
        mode = "train" if model.training else "eval"
        metrics_by_mode = getattr(self, "_metrics", None)
        if isinstance(metrics_by_mode, Mapping) and mode in metrics_by_mode:
            if mode == "train" and "attention_mask" in inputs:
                num_tokens_in_batch = (
                    self.accelerator.gather_for_metrics(inputs["attention_mask"].sum()).sum().item()
                )
                self._total_train_tokens = getattr(self, "_total_train_tokens", 0) + (
                    num_tokens_in_batch // getattr(self, "_tp_size", 1)
                )
            metrics_by_mode[mode]["num_tokens"] = [getattr(self, "_total_train_tokens", 0)]
        if not model.training:
            return (supervised, outputs) if return_outputs else supervised

        student_logits = getattr(outputs, "logits", None)
        if outputs is None or student_logits is None:
            raise RuntimeError(
                "ActuatorDistillTrainer requires full student logits from forward(), "
                f"got {type(outputs).__name__} without logits."
            )
        if torch.is_grad_enabled() and not student_logits.requires_grad:
            raise RuntimeError(
                "ActuatorDistillTrainer received detached student logits "
                "(requires_grad=False); gradients would not flow through distillation KL."
            )

        state = self.actuator_distill
        state.last_step = int(self.state.global_step)
        state.weight_in_force = float(state.weight)
        state.last_supervised_loss = float(supervised.detach())

        contribution: torch.Tensor | None = None
        if state.weight_in_force != 0.0:
            self.teacher_model.eval()
            with torch.no_grad():
                teacher_outputs = self.teacher_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
            train_kl = masked_kl(
                teacher_outputs.logits[..., :-1, :],
                student_logits[..., :-1, :],
                labels=labels[..., 1:],
                temperature=state.temperature,
                t_squared=True,
            )
            if num_items_in_batch is not None:
                local_items = (labels[..., 1:] != -100).sum().to(train_kl.device)
                denominator = torch.as_tensor(
                    num_items_in_batch,
                    device=train_kl.device,
                    dtype=train_kl.dtype,
                ).clamp_min(1)
                train_kl = train_kl * local_items.to(train_kl.dtype) / denominator
                train_kl = train_kl * self._token_average_scale()
            contribution = train_kl * state.weight_in_force
            state.last_train_kl = float(train_kl.detach())
            state.last_contribution = float(contribution.detach())
            state.teacher_forwards += 1
        else:
            state.last_train_kl = float("nan")
            state.last_contribution = 0.0

        loss = supervised if contribution is None else supervised + contribution
        state.last_total_loss = float(loss.detach())
        state.non_finite = not all(
            math.isfinite(value)
            for value in (state.last_supervised_loss, state.last_total_loss)
        ) or (
            state.weight_in_force != 0.0 and not math.isfinite(state.last_train_kl)
        )
        return (loss, outputs) if return_outputs else loss

    def _token_average_scale(self) -> int:
        if not self.args.average_tokens_across_devices:
            return 1
        scale = self.accelerator.num_processes
        parallelism = getattr(self.accelerator, "parallelism_config", None)
        if parallelism is not None:
            scale //= parallelism.tp_size
        return scale

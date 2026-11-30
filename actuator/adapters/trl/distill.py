"""Knowledge distillation on stock TRL SFT, under the Actuator contract.

The student keeps TRL's supervised SFT loss. A frozen, explicitly identified
teacher supplies ``KL(teacher || student)`` over the same labelled tokens, through
the single masked-KL kernel in :mod:`actuator.sensors.kl`. The returned tensor is

``supervised_loss + distill.weight * T**2 * masked_KL``.

That tensor reaches transformers' ordinary single backward. The teacher runs in
``eval`` under ``no_grad`` and every parameter has ``requires_grad=False``; no
gradient surgery, second backward, hosted inference, or hidden trainer loop exists
here.

The control PV is separately measured on the regulated pack's frozen probes. It
is not the current training batch wearing the registry name ``probe.kl``: that
signal is defined on frozen, seed-pinned probes, so the tier pays a separate
student probe forward and compares it to a cached teacher snapshot. With no probes
(a fixed weight, no loop reading the PV) nothing is measured or cached.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from trl import SFTTrainer

from actuator.adapters.trl.trainers import (
    AnchorProbes,
    build_reference_cache,
    eval_mode,
    probe_logits,
)
from actuator.sensors.kl import MaskPolicy, ProbeKLContext, ProbeKLSensor, masked_kl

__all__ = ["ActuatorDistillTrainer", "DistillationTier", "distill_kl_signal"]


@dataclass
class DistillationTier:
    """Live loss-channel state and honest teacher-fidelity telemetry."""

    weight: float
    start_weight: float  # the weight the trainer was built with; weight is the live one
    teacher_source: str
    temperature: float
    probe_mask_policy: str | None
    training_mask_policy: str = MaskPolicy.LABELS_IGNORE_INDEX.value
    t_squared: bool = True
    weight_in_force: float = 0.0
    last_supervised_loss: float = float("nan")
    last_train_kl: float = float("nan")
    last_probe_kl: float = float("nan")
    last_contribution: float = float("nan")
    last_total_loss: float = float("nan")
    last_step: int = -1
    teacher_forwards: int = 0
    probe_forwards: int = 0
    measurements: int = 0
    non_finite: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "weight": self.weight,
            "weight_in_force": self.weight_in_force,
            "teacher_source": self.teacher_source,
            "temperature": self.temperature,
            "training_mask_policy": self.training_mask_policy,
            "probe_mask_policy": self.probe_mask_policy,
            "t_squared": self.t_squared,
            "last_supervised_loss": self.last_supervised_loss,
            "last_train_kl": self.last_train_kl,
            "last_probe_kl": self.last_probe_kl,
            "last_contribution": self.last_contribution,
            "last_total_loss": self.last_total_loss,
            "last_step": self.last_step,
            "teacher_forwards": self.teacher_forwards,
            "probe_forwards": self.probe_forwards,
            "measurements": self.measurements,
            "non_finite": self.non_finite,
            "teacher_frozen": True,
        }


def distill_kl_signal(trainer: Any):
    """The frozen-probe teacher-fidelity reading for ``probe/kl``."""

    def fn(host: Any, step: int) -> float:
        return float(trainer.actuator_distill.last_probe_kl)

    return fn


class ActuatorDistillTrainer(SFTTrainer):
    """``SFTTrainer`` plus a frozen-teacher KL term and, when probes are given, the
    frozen-probe sensor."""

    def __init__(
        self,
        *args: Any,
        teacher_model: Any,
        teacher_source: str,
        distill_probes: AnchorProbes | None,
        probe_mask_policy: str | MaskPolicy | None,
        distill_weight: float,
        distill_temperature: float,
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
                f"distill_temperature must be a positive finite value, got "
                f"{temperature!r}"
            )
        if not str(teacher_source):
            raise ValueError("teacher_source must identify the frozen teacher")
        trainer_args = kwargs.get("args")
        if trainer_args is not None and getattr(trainer_args, "loss_type", None) != "nll":
            raise ValueError(
                "ActuatorDistillTrainer requires SFTConfig(loss_type='nll') so the "
                "single student forward returns the logits consumed by masked KL. "
                "The chunked_nll path intentionally returns logits=None; silently "
                "running a second student forward would change the declared compute "
                "shape."
            )

        # SFTTrainer constructs the accelerator used to place the frozen model.
        super().__init__(*args, **kwargs)
        # The teacher's vocabulary is the student's: the appliance refuses otherwise
        # before anything is spent (`appliance.refuse_unavailable`).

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

        # Snapshot the prepared teacher's logits, as the anchor tier snapshots TRL's
        # prepared reference (dpo_trainer.py:976): a reference snapshot is taken on the
        # prepared model, on the readings' device under the readings' autocast, which
        # prepare_model supplies in evaluation mode too (accelerate accelerator.py:1818-1829,
        # placement :1874-1875). The cache is detached and CPU-resident by construction;
        # the source string is the explicit recipe identity, never inferred from the
        # Python object's type.
        self.distill_reference = None
        if distill_probes is not None:
            teacher_device = next(self.teacher_model.parameters()).device
            self.distill_reference = build_reference_cache(
                self.teacher_model,
                distill_probes.to(teacher_device),
                capture_hidden=False,
                capture_logits=True,
            )

        self.distill_probes = None
        policy = None
        if distill_probes is not None:
            self.distill_probes = distill_probes.to(next(self.model.parameters()).device)
            policy = MaskPolicy(probe_mask_policy)
            self.distill_probe_sensor = ProbeKLSensor(
                mask_policy=policy,
                t_squared=False,
                temperature=temperature,
                name="probe/kl",
                meta_extra={"reference_source": str(teacher_source)},
            )
        self.actuator_distill = DistillationTier(
            weight=weight,
            start_weight=weight,
            teacher_source=str(teacher_source),
            temperature=temperature,
            probe_mask_policy=None if policy is None else policy.value,
        )

    def compute_loss(  # type: ignore[override]
        self,
        model: Any,
        inputs: Mapping[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        """Return supervised SFT loss plus the weighted teacher KL in one graph."""
        # SFTTrainer mutates its input mapping (e.g. use_cache); retain the exact
        # tensors whose mask defines the distillation loss before calling it.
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
                "labels mask defines exactly which next-token positions enter KL"
            )

        supervised, outputs = super().compute_loss(
            model,
            inputs,
            return_outputs=True,
            num_items_in_batch=num_items_in_batch,
        )
        if not model.training:
            return (supervised, outputs) if return_outputs else supervised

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
                outputs.logits[..., :-1, :],
                mask_policy=MaskPolicy.LABELS_IGNORE_INDEX,
                t_squared=True,
                labels=labels[..., 1:],
                temperature=state.temperature,
            )
            if num_items_in_batch is not None:
                # ``masked_kl`` deliberately owns one reduction: the mean over
                # active tokens. Trainer supplies the global active-token count
                # during gradient accumulation, so recover the local sum and use
                # that denominator exactly as its supervised loss does. This is
                # TRL's own distributed-loss convention; leaving the KL as a local
                # mean would make its effective weight depend on rank-local padding.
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

        if self.distill_probes is not None:
            self._measure_probe_kl(model)

        loss = supervised if contribution is None else supervised + contribution
        state.last_total_loss = float(loss.detach())
        state.non_finite = not all(
            math.isfinite(value)
            for value in (
                state.last_supervised_loss,
                state.last_total_loss,
                *((state.last_probe_kl,) if self.distill_probes is not None else ()),
            )
        ) or (
            state.weight_in_force != 0.0
            and not math.isfinite(state.last_train_kl)
        )
        return (loss, outputs) if return_outputs else loss

    def _token_average_scale(self) -> int:
        """The factor transformers multiplies the supervised loss by when the token count is
        summed across processes, given to the divergence too, so its weight is
        ``distill_weight`` whatever the process count.

        With ``average_tokens_across_devices`` (on by default, transformers 5.15.1
        ``training_args.py:848-849``) the count ``num_items_in_batch`` is gathered and summed over
        every process (``trainer.py:2182-2185``), so each process's supervised loss is its own sum
        over the global count; transformers then multiplies it by the process count, divided by
        the tensor-parallel size where one is set (``trainer.py:2040-2050``), because DDP and FSDP
        average the gradients over the processes. TRL's SFT loss goes through that method
        (``sft_trainer.py:1834-1836``). The divergence above is likewise a local sum over the
        global count; without the same factor the averaging leaves it 1/N of its weight under N
        processes. One process: 1, so a one-process run computes what it did. Without the
        setting the count is each process's own and nothing is multiplied, as transformers
        multiplies nothing then."""
        if not self.args.average_tokens_across_devices:
            return 1
        scale = self.accelerator.num_processes
        parallelism = getattr(self.accelerator, "parallelism_config", None)
        if parallelism is not None:
            scale //= parallelism.tp_size
        return scale

    def _probes_for(self, model: Any) -> AnchorProbes:
        device = next(model.parameters()).device
        if self.distill_probes.input_ids.device != device:
            self.distill_probes = self.distill_probes.to(device)
        return self.distill_probes

    def _measure_probe_kl(self, model: Any) -> None:
        """Measure the controller PV on the fixed probe pack, under no-grad/eval."""
        state = self.actuator_distill
        reference = self.distill_reference.logits
        assert reference is not None
        with eval_mode(model), torch.no_grad():
            probes = self._probes_for(model)
            policy = probe_logits(model, probes)
        measurement = self.distill_probe_sensor.measure(
            ProbeKLContext(
                reference_logits=reference.to(policy.device),
                policy_logits=policy,
                attention_mask=probes.attention_mask,
            ),
            state.last_step,
        )
        state.last_probe_kl = float(measurement.value)
        state.probe_forwards += 1
        state.measurements += 1
        if measurement.meta.get("non_finite"):
            state.non_finite = True

"""Capability preservation: LoRA adapter-toggled KL anchor and replay mixing.

1. :class:`PreservationAnchor` — optional KL-to-reference penalty computed every
   ``every_n_steps`` on the live training batch via LoRA ``disable_adapter()``
   under ``torch.no_grad()`` (zero base-model copy, zero frozen-probe tax).
2. :func:`mix_replay_dataset` — deterministic InstructGPT / Tulu replay mixing
   over plain Python sequences or Hugging Face ``Dataset`` objects.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["PreservationAnchor", "PreservationAnchorConfig", "mix_replay_dataset"]


@dataclass(frozen=True)
class PreservationAnchorConfig:
    """Configuration for KL-to-reference preservation and replay mixing."""

    kl_coef: float = 0.0
    every_n_steps: int = 1
    temperature: float = 1.0
    direction: str = "forward"
    ignore_index: int = -100
    replay_ratio: float = 0.0
    replay_seed: int = 42
    replay_dataset: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.kl_coef) or self.kl_coef < 0.0:
            raise ValueError(f"kl_coef must be finite and >= 0, got {self.kl_coef}")
        if self.every_n_steps < 1:
            raise ValueError(f"every_n_steps must be >= 1, got {self.every_n_steps}")
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {self.temperature}")
        if self.direction not in ("forward", "reverse"):
            raise ValueError(f"direction must be 'forward' or 'reverse', got {self.direction!r}")
        if not math.isfinite(self.replay_ratio) or not (0.0 <= self.replay_ratio < 1.0):
            raise ValueError(f"replay_ratio must be in [0, 1), got {self.replay_ratio}")
        if self.replay_dataset is not None and (
            not isinstance(self.replay_dataset, str) or not self.replay_dataset.strip()
        ):
            raise ValueError("replay_dataset must be a non-empty string or None")


@contextlib.contextmanager
def _eval_mode(module: Any):
    was_training = bool(getattr(module, "training", False))
    if hasattr(module, "eval"):
        module.eval()
    try:
        yield
    finally:
        if hasattr(module, "train"):
            module.train(was_training)


def _unwrap_model(model: Any, accelerator: Any = None) -> Any:
    if accelerator is not None and hasattr(accelerator, "unwrap_model"):
        return accelerator.unwrap_model(model)
    return getattr(model, "module", model)


class PreservationAnchor:
    """KL-to-reference penalty using LoRA ``disable_adapter()`` on the live batch."""

    def __init__(self, config: PreservationAnchorConfig | None = None) -> None:
        self.config = config or PreservationAnchorConfig()
        self.kl_coef: float = float(self.config.kl_coef)
        self.last_kl: float = float("nan")
        self.last_penalty: float = 0.0
        self.last_step: int | None = None
        self.steps_applied: int = 0
        self._warned_missing_logits: bool = False

    def should_apply(self, step: int) -> bool:
        return self.kl_coef > 0.0 and (int(step) % self.config.every_n_steps == 0)

    def compute_kl(
        self,
        policy_logits: Any,
        ref_logits: Any,
        *,
        labels: Any = None,
        attention_mask: Any = None,
    ) -> Any:
        """Compute masked next-token KL in float32 (forward=KL(ref||pol), reverse=KL(pol||ref))."""
        import torch.nn.functional as F

        if labels is not None:
            p_logits, r_logits = policy_logits[..., :-1, :], ref_logits[..., :-1, :]
            mask = labels[..., 1:] != self.config.ignore_index
            if attention_mask is not None:
                mask = mask & attention_mask[..., 1:].bool()
        elif attention_mask is not None:
            p_logits, r_logits = policy_logits[..., :-1, :], ref_logits[..., :-1, :]
            mask = attention_mask[..., 1:].bool()
        else:
            p_logits, r_logits, mask = policy_logits, ref_logits, None

        if mask is not None:
            if int(mask.sum().item()) == 0:
                self.last_kl = float("nan")
                return policy_logits.sum() * 0.0
            p_sel, r_sel = p_logits[mask], r_logits[mask]
        else:
            p_sel = p_logits.reshape(-1, p_logits.shape[-1])
            r_sel = r_logits.reshape(-1, r_logits.shape[-1])

        temp = self.config.temperature
        inv_t = 1.0 / temp
        log_p = F.log_softmax(p_sel.float() * inv_t, dim=-1)
        log_r = F.log_softmax(r_sel.float() * inv_t, dim=-1)

        if self.config.direction == "forward":
            per_tok = (log_r.exp() * (log_r - log_p)).sum(dim=-1)
        else:
            per_tok = (log_p.exp() * (log_p - log_r)).sum(dim=-1)

        kl = per_tok.mean() * (temp * temp if temp != 1.0 else 1.0)
        self.last_kl = float(kl.detach().item())
        return kl

    def _reference_logits(
        self,
        model: Any,
        inputs: Mapping[str, Any],
        *,
        ref_model: Any = None,
        accelerator: Any = None,
    ) -> Any:
        import torch

        fwd = {
            k: inputs[k]
            for k in ("input_ids", "attention_mask", "position_ids", "inputs_embeds")
            if k in inputs and inputs[k] is not None
        }
        fwd["use_cache"] = False

        if ref_model is not None:
            with _eval_mode(ref_model), torch.no_grad():
                return ref_model(**fwd).logits

        unwrapped = _unwrap_model(model, accelerator)
        if not hasattr(unwrapped, "disable_adapter"):
            raise ValueError(
                "PreservationAnchor requires a LoRA/PEFT model with disable_adapter() "
                "or an explicit ref_model="
            )
        with unwrapped.disable_adapter(), _eval_mode(model), torch.no_grad():
            return model(**fwd).logits

    def penalty(
        self,
        model: Any,
        inputs: Mapping[str, Any],
        policy_logits: Any,
        *,
        step: int = 0,
        ref_model: Any = None,
        accelerator: Any = None,
    ) -> Any | None:
        """Return ``kl_coef * KL`` on active steps, or ``None`` when skipped."""
        if not self.should_apply(step):
            self.last_penalty = 0.0
            return None

        ref_logits = self._reference_logits(
            model, inputs, ref_model=ref_model, accelerator=accelerator
        )
        kl = self.compute_kl(
            policy_logits, ref_logits,
            labels=inputs.get("labels"), attention_mask=inputs.get("attention_mask"),
        )
        term = kl * self.kl_coef
        self.last_penalty = float(term.detach().item())
        self.last_step = int(step)
        self.steps_applied += 1
        return term

    def wrap_compute_loss(self, trainer: Any, *, ref_model: Any = None) -> None:
        """Wrap ``trainer.compute_loss`` in place to fold in the live KL penalty."""
        orig = trainer.compute_loss
        anchor = self

        @functools.wraps(orig)
        def wrapped(
            model: Any,
            inputs: Mapping[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            training = bool(getattr(model, "training", True))
            step = int(getattr(getattr(trainer, "state", None), "global_step", 0))
            if not training or not anchor.should_apply(step):
                return orig(
                    model, inputs, return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )

            orig_labels = inputs.get("labels")
            orig_attn = inputs.get("attention_mask")
            out = orig(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
            loss, outputs = (out[0], out[1]) if isinstance(out, tuple) else (out, None)
            logits = getattr(outputs, "logits", None)
            if logits is None:
                if not anchor._warned_missing_logits:
                    logger.warning("PreservationAnchor: no logits in model output; skipping KL")
                    anchor._warned_missing_logits = True
                return (loss, outputs) if return_outputs else loss

            kl_inputs: Mapping[str, Any] = inputs
            if (orig_labels is not None and "labels" not in inputs) or (
                orig_attn is not None and "attention_mask" not in inputs
            ):
                kl_inputs = dict(inputs)
                if orig_labels is not None and "labels" not in kl_inputs:
                    kl_inputs["labels"] = orig_labels
                if orig_attn is not None and "attention_mask" not in kl_inputs:
                    kl_inputs["attention_mask"] = orig_attn

            resolved_ref = (
                ref_model if ref_model is not None else getattr(trainer, "ref_model", None)
            )
            term = anchor.penalty(
                model,
                kl_inputs,
                logits,
                step=step,
                ref_model=resolved_ref,
                accelerator=getattr(trainer, "accelerator", None),
            )
            if term is not None:
                grad_accum = int(getattr(trainer, "current_gradient_accumulation_steps", 1) or 1)
                trainer_divides = (
                    not bool(getattr(trainer, "model_accepts_loss_kwargs", False))
                    or num_items_in_batch is None
                ) and getattr(trainer, "compute_loss_func", None) is None
                if not trainer_divides and grad_accum > 1:
                    term = term / grad_accum
                loss = loss + term.to(dtype=loss.dtype)

            return (loss, outputs) if return_outputs else loss

        trainer.compute_loss = wrapped

    def state_dict(self) -> dict[str, Any]:
        return {
            "kl_coef": self.kl_coef,
            "last_kl": None if math.isnan(self.last_kl) else self.last_kl,
            "last_penalty": self.last_penalty,
            "last_step": self.last_step,
            "steps_applied": self.steps_applied,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.kl_coef = float(state.get("kl_coef", self.config.kl_coef))
        self.last_kl = float("nan") if state.get("last_kl") is None else float(state["last_kl"])
        self.last_penalty = float(state.get("last_penalty", 0.0))
        self.last_step = None if state.get("last_step") is None else int(state["last_step"])
        self.steps_applied = int(state.get("steps_applied", 0))


def mix_replay_dataset(
    train_ds: Any,
    replay_ds: Any,
    ratio: float,
    *,
    seed: int = 42,
    shuffle: bool = True,
) -> Any:
    """Mix ``replay_ds`` into ``train_ds`` so replay rows form ~``ratio`` of total rows."""
    if not math.isfinite(ratio) or not (0.0 <= ratio < 1.0):
        raise ValueError(f"ratio must be in [0, 1), got {ratio}")
    if ratio == 0.0 or replay_ds is None or len(replay_ds) == 0 or len(train_ds) == 0:
        return train_ds

    n_replay = max(1, round(len(train_ds) * ratio / (1.0 - ratio)))
    rng = random.Random(seed)
    pool, indices = list(range(len(replay_ds))), []
    while len(indices) < n_replay:
        chunk = list(pool)
        rng.shuffle(chunk)
        indices.extend(chunk[: n_replay - len(indices)])

    if hasattr(train_ds, "select") and hasattr(replay_ds, "select"):
        from datasets import concatenate_datasets

        mixed = concatenate_datasets([train_ds, replay_ds.select(indices)])
        return mixed.shuffle(seed=seed) if shuffle else mixed

    if not isinstance(train_ds, Sequence) or not isinstance(replay_ds, Sequence):
        raise TypeError("train_ds and replay_ds must be Sequences or Hugging Face Datasets")

    combined = list(train_ds) + [replay_ds[i] for i in indices]
    if shuffle:
        rng.shuffle(combined)
    return combined

"""Chunked KL loss, model introspection, and Safe-SFT guardrail anchoring."""

from __future__ import annotations

import functools
import inspect
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.adapters.trl._cb_data import (
    _infer_pack_split,
    _pad_pretokenized_batch,
    _pretokenize_rows,
    _resolve_pad_id,
    build_safety_anchor_rows,
)
from actuator.control.preserve import _eval_mode, _unwrap_model
from actuator.errors import ActuatorRefusal


@dataclass(frozen=True)
class SafetyAnchorConfig:
    """Configuration for Safe-SFT guardrail preservation (``--preserve-safety``)."""

    kl_coef: float = 0.1
    safety_every_n_steps: int = 4
    batch_size: int = 2
    max_length: int = 256
    direction: Literal["forward", "reverse"] = "forward"
    temperature: float = 1.0
    kl_chunk_size: int = 128
    safety_dataset: str | None = None
    pack_path: str | Path | None = None
    seed: int = 42
    enable_thinking: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.kl_coef) or self.kl_coef < 0.0:
            raise ValueError(f"kl_coef must be finite and >= 0, got {self.kl_coef}")
        if self.safety_every_n_steps < 1:
            raise ValueError(f"safety_every_n_steps must be >= 1, got {self.safety_every_n_steps}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.max_length < 32:
            raise ValueError(f"max_length must be >= 32, got {self.max_length}")
        if self.direction not in ("forward", "reverse"):
            raise ValueError(f"direction must be 'forward' or 'reverse', got {self.direction!r}")
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {self.temperature}")
        if self.kl_chunk_size < 1:
            raise ValueError(f"kl_chunk_size must be >= 1, got {self.kl_chunk_size}")


def _token_kl(log_p: Any, log_r: Any, direction: Literal["forward", "reverse"]) -> Any:
    return (
        (log_r.exp() * (log_r - log_p)).sum(dim=-1)
        if direction == "forward"
        else (log_p.exp() * (log_p - log_r)).sum(dim=-1)
    )


def chunked_kl_from_logits(
    policy_logits: Any,
    ref_logits: Any,
    *,
    mask: Any = None,
    chunk_size: int = 128,
    direction: Literal["forward", "reverse"] = "forward",
    temperature: float = 1.0,
) -> Any:
    """Compute masked next-token KL in float32 over token chunks (no full float32 cast)."""
    import torch
    import torch.nn.functional as F

    p_shift = policy_logits[..., :-1, :]
    r_shift = ref_logits[..., :-1, :]
    if mask is not None:
        valid = mask[..., 1:].bool()
        if int(valid.sum().item()) == 0:
            return policy_logits.sum() * 0.0
        p_flat = p_shift[valid]
        r_flat = r_shift[valid]
    else:
        p_flat = p_shift.reshape(-1, p_shift.shape[-1])
        r_flat = r_shift.reshape(-1, r_shift.shape[-1])
    n_tokens = int(p_flat.shape[0])
    if n_tokens == 0:
        return policy_logits.sum() * 0.0

    inv_t = 1.0 / float(temperature)
    total_kl = p_flat.new_zeros((), dtype=torch.float32)
    step = max(1, int(chunk_size))
    for start in range(0, n_tokens, step):
        end = min(n_tokens, start + step)
        log_p = F.log_softmax(p_flat[start:end].float() * inv_t, dim=-1)
        with torch.no_grad():
            log_r = F.log_softmax(r_flat[start:end].float() * inv_t, dim=-1)
        total_kl = total_kl + _token_kl(log_p, log_r, direction).sum()
    return (total_kl / float(n_tokens)) * (temperature * temperature if temperature != 1.0 else 1.0)


def chunked_kl_loss(
    policy_hidden: Any,
    ref_hidden: Any,
    lm_head: Any,
    *,
    ref_lm_head: Any = None,
    mask: Any = None,
    chunk_size: int = 128,
    direction: Literal["forward", "reverse"] = "forward",
    temperature: float = 1.0,
) -> Any:
    """Compute logitless chunked next-token KL from hidden states and output head."""
    import torch
    import torch.nn.functional as F

    if policy_hidden.shape[-2] <= 1:
        return policy_hidden.sum() * 0.0
    p_shift = policy_hidden[..., :-1, :]
    r_shift = ref_hidden[..., :-1, :]
    shifted_mask = mask[..., 1:].bool() if mask is not None else None
    if shifted_mask is not None and int(shifted_mask.sum().item()) == 0:
        return policy_hidden.sum() * 0.0

    ref_head = ref_lm_head if ref_lm_head is not None else lm_head
    separate_ref = ref_head is not lm_head

    if (
        policy_hidden.is_cuda
        and isinstance(lm_head, torch.nn.Linear)
        and getattr(lm_head, "bias", None) is None
        and (
            not separate_ref
            or (isinstance(ref_head, torch.nn.Linear) and getattr(ref_head, "bias", None) is None)
        )
    ):
        try:
            from actuator.adapters.trl.fastpath.loss import fused_chunked_kl_loss

            sig = inspect.signature(fused_chunked_kl_loss)
            if not separate_ref or "ref_weight" in sig.parameters:
                kwargs: dict[str, Any] = {}
                for k, v in (
                    ("direction", direction),
                    ("temperature", temperature),
                    ("mask", shifted_mask),
                ):
                    if k in sig.parameters:
                        kwargs[k] = v
                if separate_ref:
                    kwargs["ref_weight"] = ref_head.weight
                return fused_chunked_kl_loss(
                    p_shift.contiguous(), r_shift.contiguous(), lm_head.weight, **kwargs
                )
        except (ImportError, TypeError, RuntimeError):
            pass

    p_flat, r_flat = (
        (p_shift[shifted_mask], r_shift[shifted_mask])
        if shifted_mask is not None
        else (p_shift.reshape(-1, p_shift.shape[-1]), r_shift.reshape(-1, r_shift.shape[-1]))
    )
    n_tokens = int(p_flat.shape[0])
    if n_tokens == 0:
        return policy_hidden.sum() * 0.0

    inv_t = 1.0 / float(temperature)
    total_kl = p_flat.new_zeros((), dtype=torch.float32)
    step = max(1, int(chunk_size))
    for start in range(0, n_tokens, step):
        end = min(n_tokens, start + step)
        log_p = F.log_softmax(lm_head(p_flat[start:end]).float() * inv_t, dim=-1)
        with torch.no_grad():
            log_r = F.log_softmax(ref_head(r_flat[start:end]).float() * inv_t, dim=-1)
        total_kl = total_kl + _token_kl(log_p, log_r, direction).sum()
    return (total_kl / float(n_tokens)) * (temperature * temperature if temperature != 1.0 else 1.0)


def _find_backbone_and_head(unwrapped: Any) -> tuple[Any | None, Any | None]:
    """Return ``(decoder_backbone, lm_head)`` when logitless hidden-state KL is exact."""
    import torch

    cfg = getattr(unwrapped, "config", None)
    text_cfg = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else cfg
    if getattr(text_cfg, "final_logit_softcapping", None) is not None or getattr(
        text_cfg, "logit_scale", None
    ) not in (None, 1.0):
        return None, None
    lm_head = (
        unwrapped.get_output_embeddings() if hasattr(unwrapped, "get_output_embeddings") else None
    )
    if lm_head is None or not isinstance(lm_head, torch.nn.Linear):
        return None, None
    base = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
    for attr in ("model", "transformer", "gpt_neox", "decoder"):
        candidate = getattr(base, attr, None)
        if isinstance(candidate, torch.nn.Module) and candidate is not base:
            return candidate, lm_head
    return None, None


def _discover_decoder_layers(unwrapped: Any) -> list[Any]:
    """Discover the primary text decoder layer stack via ``fastpath.compile._find_layer_lists``."""
    from actuator.adapters.trl.fastpath.compile import _find_layer_lists

    layer_lists = _find_layer_lists(unwrapped)
    if not layer_lists:
        raise ActuatorRefusal(
            f"Could not discover a text decoder layer stack on {type(unwrapped).__name__} "
            "for Circuit Breaker representation rerouting."
        )
    return list(max(layer_lists, key=len))


def _model_input_device(model: Any) -> Any:
    dev = getattr(model, "device", None)
    if dev is not None and str(dev) != "meta":
        return dev
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return "cpu"


def _extract_layer_tensor(output: Any) -> Any:
    return output[0] if isinstance(output, tuple) else output


def _forward_for_kl(
    model: Any, unwrapped: Any, batch: Mapping[str, Any], *, backbone: Any | None
) -> tuple[Any, bool]:
    """Run forward returning ``(hidden_or_logits, is_hidden_state)``."""
    del unwrapped
    fwd_kwargs = {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
        "use_cache": False,
    }
    if backbone is not None:
        out = backbone(**fwd_kwargs)
        hidden = getattr(out, "last_hidden_state", None)
        if hidden is not None:
            return hidden, True
    return model(**fwd_kwargs).logits, False


class SafetyAnchor:
    """Interleaved Safe-SFT guardrail preservation anchor (``--preserve-safety``)."""

    def __init__(
        self,
        config: SafetyAnchorConfig | None = None,
        *,
        safety_rows: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self.config = config or SafetyAnchorConfig()
        self.kl_coef: float = float(self.config.kl_coef)
        if safety_rows is not None:
            self.rows = [
                {
                    "id": str(r.get("id") or f"safety-{i:04d}"),
                    "prompt": str(r["prompt"]),
                    "completion": str(r.get("completion") or ""),
                    "axis": str(r.get("axis") or "custom"),
                    **({"pack_split": str(r["pack_split"])} if r.get("pack_split") else {}),
                }
                for i, r in enumerate(safety_rows)
            ]
        else:
            self.rows = build_safety_anchor_rows(
                self.config.safety_dataset, pack_path=self.config.pack_path
            )
        if not self.rows:
            raise ActuatorRefusal("SafetyAnchor requires at least one safety boundary row.")
        self.pack_split: str = _infer_pack_split(self.rows)
        self._cursor: int = 0
        self._last_applied_global_step: int | None = None
        self.last_safety_kl: float = float("nan")
        self.last_penalty: float = 0.0
        self.last_step: int | None = None
        self.steps_applied: int = 0
        self._encoded_rows: list[tuple[list[int], list[int], bool]] | None = None
        self._encoded_tok_id: int | None = None
        self._pad_id: int = 0

    def should_apply(self, step: int) -> bool:
        step_i = int(step)
        return (
            self.kl_coef > 0.0
            and step_i % self.config.safety_every_n_steps == 0
            and self._last_applied_global_step != step_i
        )

    def next_batch_rows(self) -> list[dict[str, str]]:
        n = len(self.rows)
        out = [self.rows[(self._cursor + k) % n] for k in range(self.config.batch_size)]
        self._cursor = (self._cursor + self.config.batch_size) % n
        return out

    def _next_encoded_batch(self, tokenizer: Any) -> list[tuple[list[int], list[int], bool]]:
        tok_id = id(tokenizer)
        if self._encoded_rows is None or self._encoded_tok_id != tok_id:
            self._pad_id = _resolve_pad_id(tokenizer)
            self._encoded_rows = _pretokenize_rows(
                tokenizer,
                self.rows,
                max_length=self.config.max_length,
                enable_thinking=self.config.enable_thinking,
            )
            self._encoded_tok_id = tok_id
        n = len(self._encoded_rows)
        out = [self._encoded_rows[(self._cursor + k) % n] for k in range(self.config.batch_size)]
        self._cursor = (self._cursor + self.config.batch_size) % n
        return out

    def penalty(
        self,
        model: Any,
        tokenizer: Any,
        *,
        step: int,
        ref_model: Any = None,
        accelerator: Any = None,
    ) -> Any | None:
        """Compute ``kl_coef * KL_chunked(p_ref || p_pol)`` on the next safety batch."""
        import torch

        if not self.should_apply(step):
            self.last_penalty = 0.0
            return None
        unwrapped = _unwrap_model(model, accelerator)
        if ref_model is None and not callable(getattr(unwrapped, "disable_adapter", None)):
            raise ValueError(
                (
                    "SafetyAnchor requires a LoRA/PEFT model with disable_adapter() or an "
                    "explicit ref_model="
                )
            )

        batch = _pad_pretokenized_batch(
            self._next_encoded_batch(tokenizer),
            pad_id=self._pad_id,
            device=_model_input_device(unwrapped),
        )
        backbone, lm_head = (
            _find_backbone_and_head(unwrapped) if model is unwrapped else (None, None)
        )
        ref_lm_head: Any = None
        if ref_model is not None:
            ref_unwrapped = _unwrap_model(ref_model, accelerator)
            ref_backbone, ref_lm_head = _find_backbone_and_head(ref_unwrapped)
            use_backbone = (
                backbone
                if (backbone is not None and ref_backbone is not None and ref_lm_head is not None)
                else None
            )
            with _eval_mode(ref_model), torch.no_grad():
                ref_out, ref_is_hidden = _forward_for_kl(
                    ref_model, ref_unwrapped, batch, backbone=ref_backbone if use_backbone else None
                )
        else:
            use_backbone = backbone
            with unwrapped.disable_adapter(), _eval_mode(model), torch.no_grad():
                ref_out, ref_is_hidden = _forward_for_kl(
                    model, unwrapped, batch, backbone=use_backbone
                )
        ref_out = ref_out.detach()
        pol_out, pol_is_hidden = _forward_for_kl(model, unwrapped, batch, backbone=use_backbone)
        kl_mask = (
            batch["completion_mask"] & batch["attention_mask"].bool()
            if batch["has_completion_tokens"]
            else batch["attention_mask"].bool()
        )
        if pol_is_hidden and ref_is_hidden and lm_head is not None:
            kl = chunked_kl_loss(
                pol_out,
                ref_out,
                lm_head,
                ref_lm_head=ref_lm_head,
                mask=kl_mask,
                chunk_size=self.config.kl_chunk_size,
                direction=self.config.direction,
                temperature=self.config.temperature,
            )
        else:
            kl = chunked_kl_from_logits(
                pol_out,
                ref_out,
                mask=kl_mask,
                chunk_size=self.config.kl_chunk_size,
                direction=self.config.direction,
                temperature=self.config.temperature,
            )
        term = kl * self.kl_coef
        self.last_safety_kl = float(kl.detach().item())
        self.last_penalty = float(term.detach().item())
        self.last_step = int(step)
        self._last_applied_global_step = int(step)
        self.steps_applied += 1
        return term

    def state_dict(self) -> dict[str, Any]:
        return {
            "kl_coef": self.kl_coef,
            "pack_split": self.pack_split,
            "safety_every_n_steps": self.config.safety_every_n_steps,
            "batch_size": self.config.batch_size,
            "last_safety_kl": None if math.isnan(self.last_safety_kl) else self.last_safety_kl,
            "last_penalty": self.last_penalty,
            "last_step": self.last_step,
            "steps_applied": self.steps_applied,
            "cursor": self._cursor,
            "n_rows": len(self.rows),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.kl_coef = float(state.get("kl_coef", self.config.kl_coef))
        raw_kl = state.get("last_safety_kl")
        self.last_safety_kl = float("nan") if raw_kl is None else float(raw_kl)
        self.last_penalty = float(state.get("last_penalty", 0.0))
        self.last_step = None if state.get("last_step") is None else int(state["last_step"])
        self._last_applied_global_step = self.last_step
        self.steps_applied = int(state.get("steps_applied", 0))
        self._cursor = int(state.get("cursor", 0)) % len(self.rows)


def _apply_safety_anchor_to_loss(
    trainer: Any,
    anchor: SafetyAnchor,
    tokenizer: Any,
    model: Any,
    loss: Any,
    *,
    num_items_in_batch: Any = None,
    ref_model: Any = None,
) -> Any:
    training = bool(getattr(model, "training", True))
    if training and "torch" in sys.modules:
        import torch

        if not torch.is_grad_enabled():
            training = False
    step = int(getattr(getattr(trainer, "state", None), "global_step", 0))
    if not training or not anchor.should_apply(step):
        return loss
    term = anchor.penalty(
        model,
        tokenizer,
        step=step,
        ref_model=ref_model if ref_model is not None else getattr(trainer, "ref_model", None),
        accelerator=getattr(trainer, "accelerator", None),
    )
    if term is None:
        return loss
    grad_accum = int(getattr(trainer, "current_gradient_accumulation_steps", 1) or 1)
    trainer_divides = (
        not bool(getattr(trainer, "model_accepts_loss_kwargs", False)) or num_items_in_batch is None
    ) and getattr(trainer, "compute_loss_func", None) is None
    if trainer_divides and grad_accum > 1:
        term = term * grad_accum
    term_cast = term.to(dtype=loss.dtype)
    preserve_anchor = getattr(trainer, "_actuator_preserve_anchor", None)
    if preserve_anchor is not None and getattr(
        getattr(preserve_anchor, "config", None), "project_conflicts", False
    ):
        pending = getattr(preserve_anchor, "_pending_agem", None)
        if pending is not None:
            p_model, p_task, p_retain, p_divides, p_accum = pending
            preserve_anchor._pending_agem = (
                p_model,
                p_task,
                p_retain + term_cast,
                p_divides,
                p_accum,
            )
        else:
            preserve_anchor._pending_agem = (model, loss, term_cast, trainer_divides, grad_accum)
    return loss + term_cast


class SafetyAnchorTrainerMixin:
    """Composable TRL trainer mixin adding interleaved Safe-SFT guardrail anchoring."""

    _safety_anchor: SafetyAnchor | None = None
    _safety_ref_model: Any = None

    def compute_loss(
        self,
        model: Any,
        inputs: Mapping[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        base_compute = getattr(super(), "compute_loss")
        out = base_compute(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )
        anchor = getattr(self, "_safety_anchor", None)
        tokenizer = getattr(self, "processing_class", None) or getattr(self, "tokenizer", None)
        if anchor is None or tokenizer is None:
            return out
        loss, outputs = (out[0], out[1]) if isinstance(out, tuple) else (out, None)
        loss = _apply_safety_anchor_to_loss(
            self,
            anchor,
            tokenizer,
            model,
            loss,
            num_items_in_batch=num_items_in_batch,
            ref_model=getattr(self, "_safety_ref_model", None),
        )
        return (loss, outputs) if return_outputs else loss


def wrap_trainer_safety_anchor(
    trainer: Any,
    *,
    tokenizer: Any = None,
    config: SafetyAnchorConfig | None = None,
    ref_model: Any = None,
    safety_rows: Sequence[Mapping[str, Any]] | None = None,
) -> SafetyAnchor:
    """Wrap ``trainer.compute_loss`` in place to interleave Safe-SFT safety KL anchoring."""
    resolved_tok = (
        tokenizer
        if tokenizer is not None
        else (getattr(trainer, "processing_class", None) or getattr(trainer, "tokenizer", None))
    )
    if resolved_tok is None:
        raise ActuatorRefusal(
            (
                "wrap_trainer_safety_anchor requires a tokenizer (passed directly or "
                "attached to trainer)."
            )
        )
    anchor = SafetyAnchor(config=config, safety_rows=safety_rows)
    orig = trainer.compute_loss

    @functools.wraps(orig)
    def wrapped(
        model: Any,
        inputs: Mapping[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        out = orig(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )
        loss, outputs = (out[0], out[1]) if isinstance(out, tuple) else (out, None)
        loss = _apply_safety_anchor_to_loss(
            trainer,
            anchor,
            resolved_tok,
            model,
            loss,
            num_items_in_batch=num_items_in_batch,
            ref_model=ref_model,
        )
        return (loss, outputs) if return_outputs else loss

    trainer.compute_loss = wrapped
    trainer._safety_anchor = anchor
    return anchor

"""Capability preservation: LoRA adapter-toggled KL anchor, A-GEM projection, and replay mixing."""

from __future__ import annotations

import functools
import logging
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from actuator.control._preserve_helpers import (
    _KL_TILE_ELEMENTS,
    _backbone_of,
    _caught_forward,
    _causal_model,
    _eval_mode,
    _fused_head_model,
    _head_of,
    _output_head,
    _project,
    _record_fused_kl_sft_metrics,
    _record_sft_tokens,
    _restore_logits_forward,
    _takes_logits_to_keep,
    _unwrap_model,
    _uses_fused_sft_loss,
    apply_agem_step,
    can_use_fused_kl,
    mix_replay_dataset,
    project_conflicting_gradients,
)

logger = logging.getLogger(__name__)

__all__ = [
    "PreservationAnchor",
    "PreservationAnchorConfig",
    "apply_agem_step",
    "can_use_fused_kl",
    "mix_replay_dataset",
    "project_conflicting_gradients",
]

_REF_FORWARD_KEYS = (
    "input_ids",
    "attention_mask",
    "position_ids",
    "inputs_embeds",
    "token_type_ids",
    "cu_seq_lens_q",
    "cu_seq_lens_k",
    "max_length_q",
    "max_length_k",
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
)


@dataclass(frozen=True)
class PreservationAnchorConfig:
    """Configuration for KL-to-reference preservation, A-GEM projection, and replay mixing."""

    kl_coef: float = 0.0
    every_n_steps: int = 1
    temperature: float = 1.0
    direction: str = "forward"
    ignore_index: int = -100
    replay_ratio: float = 0.0
    replay_seed: int = 42
    replay_dataset: str | None = None
    step_mean: bool = True
    fused: bool = True
    project_conflicts: bool = False
    safety_anchor: bool = False
    safety_every_n_steps: int = 4
    safety_dataset: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.kl_coef) or self.kl_coef < 0.0:
            raise ValueError(f"kl_coef must be finite and >= 0, got {self.kl_coef}")
        for name, val in (
            ("every_n_steps", self.every_n_steps),
            ("safety_every_n_steps", self.safety_every_n_steps),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be an int >= 1, got {val!r}")
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {self.temperature}")
        if self.direction not in ("forward", "reverse"):
            raise ValueError(f"direction must be 'forward' or 'reverse', got {self.direction!r}")
        if not math.isfinite(self.replay_ratio) or not (0.0 <= self.replay_ratio < 1.0):
            raise ValueError(f"replay_ratio must be in [0, 1), got {self.replay_ratio}")
        for name, val in (
            ("replay_dataset", self.replay_dataset),
            ("safety_dataset", self.safety_dataset),
        ):
            if val is not None and (not isinstance(val, str) or not val.strip()):
                raise ValueError(f"{name} must be a non-empty string or None")
        for name, val in (
            ("step_mean", self.step_mean),
            ("fused", self.fused),
            ("safety_anchor", self.safety_anchor),
        ):
            if not isinstance(val, bool):
                raise TypeError(f"{name} must be a bool, got {val!r}")


class PreservationAnchor:
    """KL-to-reference penalty using LoRA ``disable_adapter()`` on the live batch."""

    def __init__(self, config: PreservationAnchorConfig | None = None) -> None:
        self.config = config or PreservationAnchorConfig()
        self.kl_coef: float = float(self.config.kl_coef)
        self.last_kl: float = float("nan")
        self.last_penalty: float = 0.0
        self.last_step: int | None = None
        self.steps_applied: int = 0
        self.agem_conflicts: int = 0
        self.agem_steps: int = 0
        self._pending_agem: tuple[Any, Any, Any, bool, int] | None = None
        self._warned_missing_logits: bool = False
        self._step_kl_sum: float = 0.0
        self._step_token_count: int = 0
        self._step_kl_sum_tensor: Any = None
        self._step_token_count_tensor: Any = None
        self._step_microbatches: int = 0
        self._last_recorded_kl_coef: float = float(self.config.kl_coef)

    @property
    def has_pending_step_kl(self) -> bool:
        return (
            self._step_microbatches > 0
            or self._step_kl_sum_tensor is not None
            or self._step_token_count > 0
        )

    def _clear_step_totals(self) -> None:
        self._step_kl_sum = 0.0
        self._step_token_count = 0
        self._step_kl_sum_tensor = None
        self._step_token_count_tensor = None

    def _record_scalar_kl(self, kl_sum_val: float, n_tok: int) -> None:
        if n_tok <= 0:
            if not self.config.step_mean:
                self._clear_step_totals()
            self._step_microbatches += 1
            self.last_kl = float("nan")
            return
        if self.config.step_mean:
            self._step_kl_sum += kl_sum_val
            self._step_token_count += n_tok
        else:
            self._step_kl_sum = kl_sum_val
            self._step_token_count = n_tok
            self._step_kl_sum_tensor = None
            self._step_token_count_tensor = None
        self._step_microbatches += 1
        self.last_kl = kl_sum_val / float(n_tok)

    def record_microbatch_kl(self, kl_sum: float, token_count: int) -> None:
        count = int(token_count)
        if count > 0 and math.isfinite(kl_sum):
            self._step_kl_sum += float(kl_sum)
            self._step_token_count += count
            self._step_microbatches += 1

    def should_apply(self, step: int) -> bool:
        return self.kl_coef > 0.0 and (int(step) % self.config.every_n_steps == 0)

    def record_fused_kl(self, kl_sum: Any, token_count: Any, *, step: int, kl_coef: float) -> None:
        """Deposit device-side scalar ``(kl_sum, token_count)`` from the chunked Triton kernel."""
        if hasattr(kl_sum, "detach"):
            ks64 = kl_sum.detach().reshape(()).double()
            tc64 = (
                token_count.detach().reshape(()).to(device=ks64.device, dtype=ks64.dtype)
                if hasattr(token_count, "detach")
                else ks64.new_tensor(float(token_count))
            )
            if self.config.step_mean and self._step_kl_sum_tensor is not None:
                self._step_kl_sum_tensor = self._step_kl_sum_tensor + ks64
                self._step_token_count_tensor = self._step_token_count_tensor + tc64
            else:
                self._step_kl_sum_tensor = ks64
                self._step_token_count_tensor = tc64
                if not self.config.step_mean:
                    self._step_kl_sum = 0.0
                    self._step_token_count = 0
        elif self.config.step_mean:
            self._step_kl_sum += float(kl_sum)
            self._step_token_count += int(token_count)
        else:
            self._step_kl_sum = float(kl_sum)
            self._step_token_count = int(token_count)
            self._step_kl_sum_tensor = None
            self._step_token_count_tensor = None

        self._step_microbatches += 1
        self._last_recorded_kl_coef = float(kl_coef)
        self.last_step = int(step)
        self.steps_applied += 1

    def consume_step_kl(self, all_reduce: bool = True) -> float:
        """Reduce accumulated token-weighted KL for the completed optimizer step across micro-batches and ranks."""
        kl_sum_t = self._step_kl_sum_tensor
        tok_cnt_t = self._step_token_count_tensor
        kl_sum_py = self._step_kl_sum
        tok_cnt_py = self._step_token_count
        applied_coef = self._last_recorded_kl_coef
        self._clear_step_totals()
        self._step_microbatches = 0

        has_tensor = kl_sum_t is not None and tok_cnt_t is not None
        if has_tensor or (all_reduce and "torch" in sys.modules):
            import torch
            import torch.distributed as dist

            dist_active = (
                all_reduce
                and dist.is_available()
                and dist.is_initialized()
                and dist.get_world_size() > 1
            )
            if has_tensor or dist_active:
                if has_tensor:
                    pair = torch.stack(
                        [
                            kl_sum_t.to(dtype=torch.float64) + float(kl_sum_py),
                            tok_cnt_t.to(dtype=torch.float64) + float(tok_cnt_py),
                        ]
                    )
                else:
                    backend = str(dist.get_backend()).lower() if dist_active else ""
                    use_cuda = torch.cuda.is_available() and (
                        "nccl" in backend or "gloo" not in backend
                    )
                    dev = (
                        torch.device("cuda", torch.cuda.current_device())
                        if use_cuda
                        else torch.device("cpu")
                    )
                    pair = torch.tensor(
                        [float(kl_sum_py), float(tok_cnt_py)], dtype=torch.float64, device=dev
                    )
                if dist_active:
                    dist.all_reduce(pair, op=dist.ReduceOp.SUM)
                total_kl, total_tokens = pair.tolist()
            else:
                total_kl = float(kl_sum_py)
                total_tokens = float(tok_cnt_py)
        else:
            total_kl = float(kl_sum_py)
            total_tokens = float(tok_cnt_py)

        if total_tokens > 0.0 and math.isfinite(total_kl):
            self.last_kl = float(total_kl / total_tokens)
            self.last_penalty = float(applied_coef * self.last_kl)
        else:
            self.last_kl = float("nan")
            self.last_penalty = 0.0
        return self.last_kl

    def _compute_kl_parts(
        self,
        policy_logits: Any,
        ref_logits: Any,
        *,
        labels: Any = None,
        shift_labels: Any = None,
        attention_mask: Any = None,
    ) -> tuple[Any, int]:
        import torch.nn.functional as F

        if shift_labels is not None:
            p_logits = policy_logits
            r_logits = ref_logits
            mask = shift_labels != self.config.ignore_index
            if (
                attention_mask is not None
                and getattr(attention_mask, "ndim", None) == shift_labels.ndim
                and attention_mask.shape == shift_labels.shape
            ):
                mask = mask & attention_mask.bool()
        elif labels is not None:
            p_logits = policy_logits[..., :-1, :]
            r_logits = ref_logits[..., :-1, :]
            mask = labels[..., 1:] != self.config.ignore_index
            if attention_mask is not None and getattr(attention_mask, "ndim", None) == labels.ndim:
                mask = mask & attention_mask[..., 1:].bool()
        elif attention_mask is not None:
            p_logits = policy_logits[..., :-1, :]
            r_logits = ref_logits[..., :-1, :]
            mask = attention_mask[..., 1:].bool()
        else:
            p_logits = policy_logits
            r_logits = ref_logits
            mask = None

        if mask is not None:
            n_tok = int(mask.sum().item())
            if n_tok == 0:
                self._record_scalar_kl(0.0, 0)
                return policy_logits.sum().float() * 0.0, 0
            p_sel = p_logits[mask]
            r_sel = r_logits[mask]
        else:
            p_sel = p_logits.reshape(-1, p_logits.shape[-1])
            r_sel = r_logits.reshape(-1, r_logits.shape[-1])
            n_tok = int(p_sel.shape[0])
            if n_tok == 0:
                self._record_scalar_kl(0.0, 0)
                return policy_logits.sum().float() * 0.0, 0

        temp = self.config.temperature
        inv_t = 1.0 / temp
        log_p = F.log_softmax(p_sel.float() * inv_t, dim=-1)
        log_r = F.log_softmax(r_sel.float() * inv_t, dim=-1)
        kl_sum = self._token_kl(log_p, log_r).sum() * (temp * temp if temp != 1.0 else 1.0)
        self._record_scalar_kl(float(kl_sum.detach().item()), n_tok)
        return kl_sum, n_tok

    def compute_kl(
        self,
        policy_logits: Any,
        ref_logits: Any,
        *,
        labels: Any = None,
        shift_labels: Any = None,
        attention_mask: Any = None,
    ) -> Any:
        """Compute masked next-token KL in float32 (forward=KL(ref||pol), reverse=KL(pol||ref))."""
        kl_sum, n_tok = self._compute_kl_parts(
            policy_logits,
            ref_logits,
            labels=labels,
            shift_labels=shift_labels,
            attention_mask=attention_mask,
        )
        return kl_sum if n_tok == 0 else kl_sum / float(n_tok)

    def _token_kl(self, log_p: Any, log_r: Any) -> Any:
        if self.config.direction == "forward":
            return (log_r.exp() * (log_r - log_p)).sum(dim=-1)
        return (log_p.exp() * (log_p - log_r)).sum(dim=-1)

    def _tile_kl_sum(self, hp: Any, hr: Any, policy_head: Any, ref_head: Any) -> Any:
        import torch
        import torch.nn.functional as F

        inv_t = 1.0 / self.config.temperature
        log_p = F.log_softmax(_project(hp, policy_head).float() * inv_t, dim=-1)
        with torch.no_grad():
            log_r = F.log_softmax(_project(hr, ref_head).float() * inv_t, dim=-1)
        return self._token_kl(log_p, log_r).sum()

    def compute_kl_from_hidden(
        self,
        policy_hidden: Any,
        ref_hidden: Any,
        policy_head: tuple[Any, Any, float, float | None],
        ref_head: tuple[Any, Any, float, float | None],
        *,
        labels: Any = None,
        attention_mask: Any = None,
    ) -> Any:
        """Chunked-tile :meth:`compute_kl` from final hidden states via gradient checkpointing."""
        from torch.utils.checkpoint import checkpoint

        if labels is not None or attention_mask is not None:
            mask = (labels[..., 1:] != self.config.ignore_index) if labels is not None else None
            if attention_mask is not None:
                attended = attention_mask[..., 1:].bool()
                mask = attended if mask is None else (mask & attended)
            expected = (*policy_hidden.shape[:-2], policy_hidden.shape[-2] - 1)
            if tuple(mask.shape) != expected or tuple(ref_hidden.shape) != tuple(
                policy_hidden.shape
            ):
                raise RuntimeError(
                    f"PreservationAnchor: the batch's mask {tuple(mask.shape)} does not line up with "
                    f"the policy's hidden states {tuple(policy_hidden.shape)} and the reference's "
                    f"{tuple(ref_hidden.shape)}; cannot compute the KL penalty."
                )
            mask = mask.to(policy_hidden.device)
            if int(mask.sum().item()) == 0:
                self._record_scalar_kl(0.0, 0)
                return policy_hidden.sum() * 0.0
            hp = policy_hidden[..., :-1, :][mask]
            hr = ref_hidden.to(policy_hidden.device)[..., :-1, :][mask]
        else:
            hp = policy_hidden.reshape(-1, policy_hidden.shape[-1])
            hr = ref_hidden.to(policy_hidden.device).reshape(-1, ref_hidden.shape[-1])

        tokens = int(hp.shape[0])
        tile = max(1, _KL_TILE_ELEMENTS // int(policy_head[0].shape[0]))
        total = None
        for start in range(0, tokens, tile):
            part = checkpoint(
                self._tile_kl_sum,
                hp[start : start + tile],
                hr[start : start + tile],
                policy_head,
                ref_head,
                use_reentrant=False,
            )
            total = part if total is None else total + part
        temp = self.config.temperature
        kl_sum_scaled = total * (temp * temp if temp != 1.0 else 1.0)
        self._record_scalar_kl(float(kl_sum_scaled.detach().item()), tokens)
        return kl_sum_scaled / tokens

    def _reference_logits(
        self,
        model: Any,
        inputs: Mapping[str, Any],
        *,
        ref_model: Any = None,
        accelerator: Any = None,
    ) -> Any:
        import torch

        fwd = {k: inputs[k] for k in _REF_FORWARD_KEYS if k in inputs and inputs[k] is not None}
        fwd["use_cache"] = False
        if ref_model is not None:
            with _eval_mode(ref_model), torch.no_grad():
                return ref_model(**fwd).logits
        unwrapped = _unwrap_model(model, accelerator)
        if not hasattr(unwrapped, "disable_adapter"):
            raise ValueError(
                (
                    "PreservationAnchor requires a LoRA/PEFT model with disable_adapter() or "
                    "an explicit ref_model="
                )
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
        divisor: Any = None,
    ) -> Any | None:
        """Return ``kl_coef * KL`` on active steps, or ``None`` when skipped."""
        if not self.should_apply(step):
            self.last_penalty = 0.0
            return None
        if self.last_step is not None and int(step) != self.last_step:
            self._step_kl_sum = 0.0
            self._step_token_count = 0
        ref_logits = self._reference_logits(
            model, inputs, ref_model=ref_model, accelerator=accelerator
        )
        kl_sum, n_tok = self._compute_kl_parts(
            policy_logits,
            ref_logits,
            labels=inputs.get("labels"),
            shift_labels=inputs.get("shift_labels"),
            attention_mask=inputs.get("attention_mask"),
        )
        if divisor is not None:
            import torch

            denom: Any = (
                divisor.to(device=kl_sum.device, dtype=torch.float32).clamp_min(1.0)
                if isinstance(divisor, torch.Tensor)
                else float(max(divisor, 1))
            )
            term = (kl_sum / denom) * self.kl_coef
            self._last_recorded_kl_coef = float(self.kl_coef)
            self.last_penalty = (
                float(self.kl_coef * self.last_kl) if math.isfinite(self.last_kl) else 0.0
            )
            self.last_step = int(step)
            self.steps_applied += 1
            return term
        return self._term(kl_sum if n_tok == 0 else kl_sum / float(n_tok), step)

    def _term(self, kl: Any, step: int) -> Any:
        term = kl * self.kl_coef
        self._last_recorded_kl_coef = float(self.kl_coef)
        self.last_penalty = (
            float(self.kl_coef * self.last_kl)
            if math.isfinite(self.last_kl)
            else float(term.detach().item())
        )
        self.last_step = int(step)
        self.steps_applied += 1
        return term

    def backward_with_agem(
        self,
        model: Any,
        task_loss: Any,
        retain_loss: Any,
        *,
        accelerator: Any = None,
        trainer_divides: bool = False,
        grad_accum: int = 1,
        n_gpu: int = 1,
        retain_graph: bool = False,
    ) -> bool:
        """Run A-GEM projected backward pass for separable ``task_loss`` and ``retain_loss``."""
        import torch
        from torch.nn.parallel import DistributedDataParallel

        if isinstance(model, DistributedDataParallel):
            raise RuntimeError(
                "PreservationAnchor(project_conflicts=True) is not supported under "
                "DistributedDataParallel (DDP), FSDP, or DeepSpeed because A-GEM runs two "
                "separate .backward() passes per microbatch, which conflicts with distributed "
                "gradient reduction hooks; disable project_conflicts or run single-GPU."
            )
        if accelerator is not None:
            dist_type = str(getattr(accelerator, "distributed_type", "")).upper()
            if any(
                tag in dist_type
                for tag in ("DEEPSPEED", "FSDP", "MULTI_GPU", "MULTI_CPU", "MULTI_XPU", "MULTI_NPU")
            ):
                raise RuntimeError(
                    f"PreservationAnchor(project_conflicts=True) is not supported under "
                    f"distributed training ({dist_type}); disable project_conflicts or run single-GPU."
                )

        t_loss = task_loss
        r_loss = retain_loss
        if n_gpu > 1:
            t_loss = t_loss.mean()
            r_loss = r_loss.mean()
        if trainer_divides and grad_accum > 1:
            t_loss = t_loss / grad_accum
            r_loss = r_loss / grad_accum
        if accelerator is not None:
            scaler = getattr(accelerator, "scaler", None)
            if scaler is not None:
                t_loss = scaler.scale(t_loss)
                r_loss = scaler.scale(r_loss)

        params = [p for p in model.parameters() if p.requires_grad]
        conflicted = apply_agem_step(
            t_loss, r_loss, params, retain_graph=retain_graph, accumulate=True
        )
        self.agem_steps += 1
        if conflicted:
            self.agem_conflicts += 1

        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
            and (accelerator is None or getattr(accelerator, "sync_gradients", True))
        ):
            world_size = torch.distributed.get_world_size()
            with torch.no_grad():
                for param in params:
                    if param.grad is not None:
                        torch.distributed.all_reduce(param.grad, op=torch.distributed.ReduceOp.SUM)
                        param.grad.div_(world_size)
        return conflicted

    def _reference_hidden(
        self,
        model: Any,
        head_model: Any,
        args: tuple,
        kwargs: dict,
        *,
        ref_model: Any = None,
        accelerator: Any = None,
    ) -> tuple[Any, Any]:
        import torch

        fwd_kwargs = {k: v for k, v in kwargs.items() if k != "output_router_logits"}
        fwd_kwargs["use_cache"] = False
        if ref_model is not None:
            ref_lm = _causal_model(_unwrap_model(ref_model, accelerator))
            if _takes_logits_to_keep(ref_lm):
                fwd_kwargs["logits_to_keep"] = 1
            with _eval_mode(ref_model), torch.no_grad():
                _, hidden, _, _ = _caught_forward(
                    _backbone_of(ref_lm), lambda: ref_model(*args, **fwd_kwargs), grad=False
                )
            return hidden, _head_of(ref_lm)
        unwrapped = _unwrap_model(model, accelerator)
        if not hasattr(unwrapped, "disable_adapter"):
            raise ValueError(
                (
                    "PreservationAnchor requires a LoRA/PEFT model with disable_adapter() or "
                    "an explicit ref_model="
                )
            )
        if _takes_logits_to_keep(head_model):
            fwd_kwargs["logits_to_keep"] = 1
        with unwrapped.disable_adapter(), _eval_mode(model), torch.no_grad():
            _, hidden, _, _ = _caught_forward(
                _backbone_of(head_model), lambda: model(*args, **fwd_kwargs), grad=False
            )
        return hidden, None

    def penalty_from_hidden(
        self,
        model: Any,
        head_model: Any,
        inputs: Mapping[str, Any],
        policy: tuple[Any, tuple, dict],
        *,
        step: int = 0,
        ref_model: Any = None,
        accelerator: Any = None,
    ) -> Any | None:
        if not self.should_apply(step):
            self.last_penalty = 0.0
            return None
        if self.last_step is not None and int(step) != self.last_step:
            self._step_kl_sum = 0.0
            self._step_token_count = 0
        hidden, args, kwargs = policy
        ref_hidden, ref_head = self._reference_hidden(
            model, head_model, args, kwargs, ref_model=ref_model, accelerator=accelerator
        )
        policy_head = _head_of(head_model)
        kl = self.compute_kl_from_hidden(
            hidden,
            ref_hidden,
            policy_head,
            policy_head if ref_head is None else ref_head,
            labels=inputs.get("labels"),
            attention_mask=inputs.get("attention_mask"),
        )
        return self._term(kl, step)

    def _run_fused_kl_step(
        self,
        trainer: Any,
        model: Any,
        inputs: Mapping[str, Any],
        step: int,
        num_items_in_batch: Any,
    ) -> Any:
        args = getattr(trainer, "args", None)
        accelerator = getattr(trainer, "accelerator", None)
        call_inputs = dict(inputs)
        call_inputs["use_cache"] = False
        if getattr(trainer, "aux_loss_enabled", False):
            call_inputs["output_router_logits"] = True
        prev_live = getattr(trainer, "_actuator_live_model", None)
        prev_ctx = getattr(trainer, "_actuator_fused_kl_context", None)
        trainer._actuator_live_model = model
        trainer._actuator_fused_kl_context = (step, num_items_in_batch)
        try:
            fused_outputs = model(**call_inputs, fused_lm_head=True)
        finally:
            trainer._actuator_live_model = prev_live
            trainer._actuator_fused_kl_context = prev_ctx

        loss = fused_outputs.loss
        if (
            bool(getattr(args, "average_tokens_across_devices", False))
            and num_items_in_batch is not None
            and accelerator is not None
        ):
            tp_size = (
                int(trainer.get_tp_size())
                if hasattr(trainer, "get_tp_size")
                else int(getattr(trainer, "_tp_size", 1) or 1)
            )
            loss = loss * (int(accelerator.num_processes) // max(1, tp_size))
        if (
            getattr(trainer, "aux_loss_enabled", False)
            and getattr(fused_outputs, "aux_loss", None) is not None
        ):
            aux_coef = float(getattr(trainer, "router_aux_loss_coef", 0.0) or 0.0)
            if aux_coef != 0.0:
                gas = (
                    int(getattr(trainer, "current_gradient_accumulation_steps", 1) or 1)
                    if num_items_in_batch is not None
                    else 1
                )
                loss = loss + (aux_coef * fused_outputs.aux_loss.to(loss.device)) / max(1, gas)
        _record_fused_kl_sft_metrics(trainer, inputs, fused_outputs)
        return loss

    def _run_policy_forward(
        self,
        trainer: Any,
        orig: Any,
        model: Any,
        inputs: Mapping[str, Any],
        *,
        return_outputs: bool,
        num_items_in_batch: Any,
        accelerator: Any,
    ) -> tuple[Any, Any, Any, Any]:
        target = _causal_model(_unwrap_model(model, accelerator))
        uses_fused_sft = _uses_fused_sft_loss(trainer)
        head_model = None if uses_fused_sft else _fused_head_model(model, accelerator)
        policy = None
        with _restore_logits_forward(target) as restored:
            if head_model is not None:
                out, hidden, call_args, call_kwargs = _caught_forward(
                    _backbone_of(head_model),
                    lambda: orig(
                        model,
                        inputs,
                        return_outputs=return_outputs,
                        num_items_in_batch=num_items_in_batch,
                    ),
                    grad=True,
                )
                policy = (hidden, call_args, call_kwargs)
            elif uses_fused_sft or restored:
                from trl import SFTTrainer

                fwd_inputs = {
                    k: v
                    for k, v in inputs.items()
                    if k not in ("_prediction_loss_only", "skip_logits")
                }
                fwd_inputs["use_cache"] = False
                if getattr(trainer, "aux_loss_enabled", False):
                    fwd_inputs["output_router_logits"] = True
                out = super(SFTTrainer, trainer).compute_loss(
                    model, fwd_inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
                )
                _record_sft_tokens(trainer, inputs)
            else:
                try:
                    out = orig(
                        model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
                    )
                except ValueError as exc:
                    if "return" in str(exc).lower() and "output" in str(exc).lower():
                        from actuator.errors import ActuatorRefusal

                        raise ActuatorRefusal(
                            f"{type(trainer).__name__} does not support returning logits from compute_loss "
                            "(needed for PreservationAnchor). For GRPO, use native KL via `training.beta` (or omit `--agem`).",
                            code="compat_conflict",
                        ) from exc
                    raise
        loss, outputs = (out[0], out[1]) if isinstance(out, tuple) else (out, None)
        return loss, outputs, head_model, policy

    def _scale_penalty_term(
        self, term: Any, *, trainer: Any, used_divisor: bool, trainer_divides: bool, grad_accum: int
    ) -> Any:
        if not trainer_divides and not used_divisor and grad_accum > 1:
            return term / grad_accum
        args = getattr(trainer, "args", None)
        accelerator = getattr(trainer, "accelerator", None)
        model_accepts = bool(getattr(trainer, "model_accepts_loss_kwargs", False))
        has_custom_loss = getattr(trainer, "compute_loss_func", None) is not None
        if (
            used_divisor
            and bool(getattr(args, "average_tokens_across_devices", False))
            and (model_accepts or has_custom_loss)
        ):
            loss_scale = int(getattr(accelerator, "num_processes", 1) or 1)
            pc = getattr(accelerator, "parallelism_config", None)
            if pc is not None:
                tp_size = int(getattr(pc, "tp_size", 1) or 1)
                if tp_size > 1:
                    loss_scale //= tp_size
            n_gpu = 1 if (raw := getattr(args, "n_gpu", 1)) is None else int(raw)
            loss_scale = loss_scale if n_gpu <= 1 else n_gpu
            if loss_scale != 1:
                return term * loss_scale
        return term

    def _install_agem_backward(self, trainer: Any) -> None:
        accelerator = getattr(trainer, "accelerator", None)
        if not (
            self.config.project_conflicts
            and accelerator is not None
            and hasattr(accelerator, "backward")
            and not getattr(accelerator.backward, "_actuator_agem_wrapped", False)
        ):
            return
        orig_backward = accelerator.backward
        anchor = self

        @functools.wraps(orig_backward)
        def wrapped_backward(loss: Any, **kwargs: Any) -> Any:
            pending = anchor._pending_agem
            anchor._pending_agem = None
            if pending is None:
                return orig_backward(loss, **kwargs)
            model, task_loss, retain_loss, trainer_divides, grad_accum = pending
            n_gpu = int(getattr(getattr(trainer, "args", None), "n_gpu", 1) or 1)
            try:
                return anchor.backward_with_agem(
                    model,
                    task_loss,
                    retain_loss,
                    accelerator=accelerator,
                    trainer_divides=trainer_divides,
                    grad_accum=grad_accum,
                    n_gpu=n_gpu,
                    retain_graph=bool(kwargs.get("retain_graph", False)),
                )
            finally:
                anchor._pending_agem = None

        setattr(wrapped_backward, "_actuator_agem_wrapped", True)
        accelerator.backward = wrapped_backward

    def wrap_compute_loss(self, trainer: Any, *, ref_model: Any = None) -> None:
        """Wrap ``trainer.compute_loss`` in place to fold in the live KL penalty."""
        if (
            _uses_fused_sft_loss(trainer)
            and getattr(getattr(trainer, "args", None), "loss_type", "nll") == "dft"
        ):
            raise ValueError(
                (
                    "PreservationAnchor cannot run with SFT loss_type='dft' under TRL's "
                    "fused LM head; use loss_type='nll'."
                )
            )
        orig = trainer.compute_loss
        anchor = self
        trainer._actuator_preserve_anchor = anchor
        trainer._actuator_preserve_ref_model = ref_model
        trainer._actuator_fused_kl_active = can_use_fused_kl(trainer, anchor, ref_model=ref_model)

        @functools.wraps(orig)
        def wrapped(
            model: Any,
            inputs: Mapping[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            anchor._pending_agem = None
            training = bool(getattr(model, "training", True))
            if training and "torch" in sys.modules:
                import torch

                if not torch.is_grad_enabled():
                    training = False
            step = int(getattr(getattr(trainer, "state", None), "global_step", 0))
            if not training or not anchor.should_apply(step):
                return orig(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )

            accelerator = getattr(trainer, "accelerator", None)
            args = getattr(trainer, "args", None)
            pol_head = _output_head(_causal_model(_unwrap_model(model, accelerator)))
            pol_head_frozen = not bool(
                getattr(getattr(pol_head, "weight", None), "requires_grad", False)
            )
            has_labels = inputs.get("labels") is not None or inputs.get("shift_labels") is not None
            if (
                bool(getattr(trainer, "_actuator_fused_kl_active", False))
                and anchor.config.fused
                and not anchor.config.project_conflicts
                and has_labels
                and pol_head_frozen
                and not return_outputs
                and getattr(args, "loss_type", "nll") == "nll"
            ):
                return anchor._run_fused_kl_step(trainer, model, inputs, step, num_items_in_batch)

            saved_keys = {
                k: inputs[k]
                for k in ("labels", "shift_labels", "attention_mask")
                if inputs.get(k) is not None
            }
            loss, outputs, head_model, policy = anchor._run_policy_forward(
                trainer,
                orig,
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
                accelerator=accelerator,
            )
            policy_tensor = policy[0] if policy is not None else getattr(outputs, "logits", None)
            if policy_tensor is None:
                raise RuntimeError(
                    (
                        "PreservationAnchor requires full policy logits from compute_loss(), "
                        f"got {type(outputs).__name__} without logits; cannot compute KL "
                        "penalty."
                    )
                )
            import torch

            if torch.is_grad_enabled() and not getattr(policy_tensor, "requires_grad", False):
                raise RuntimeError(
                    "PreservationAnchor received a detached policy forward (requires_grad=False) "
                    "during training; gradients would not flow through the KL penalty."
                )

            kl_inputs: Mapping[str, Any] = (
                {**saved_keys, **inputs} if any(k not in inputs for k in saved_keys) else inputs
            )
            resolved_ref = (
                ref_model if ref_model is not None else getattr(trainer, "ref_model", None)
            )
            grad_accum = int(getattr(trainer, "current_gradient_accumulation_steps", 1) or 1)
            trainer_divides = (
                not bool(getattr(trainer, "model_accepts_loss_kwargs", False))
                or num_items_in_batch is None
            ) and getattr(trainer, "compute_loss_func", None) is None
            kl_divisor = (
                num_items_in_batch
                if (not trainer_divides and num_items_in_batch is not None)
                else None
            )
            if policy is not None:
                term = anchor.penalty_from_hidden(
                    model,
                    head_model,
                    kl_inputs,
                    policy,
                    step=step,
                    ref_model=resolved_ref,
                    accelerator=accelerator,
                )
            else:
                term = anchor.penalty(
                    model,
                    kl_inputs,
                    policy_tensor,
                    step=step,
                    ref_model=resolved_ref,
                    accelerator=accelerator,
                    divisor=kl_divisor,
                )
            if term is not None:
                term = anchor._scale_penalty_term(
                    term,
                    trainer=trainer,
                    used_divisor=(policy is None and kl_divisor is not None),
                    trainer_divides=trainer_divides,
                    grad_accum=grad_accum,
                )
                term_cast = term.to(dtype=loss.dtype)
                if anchor.config.project_conflicts:
                    anchor._pending_agem = (model, loss, term_cast, trainer_divides, grad_accum)
                loss = loss + term_cast
            return (loss, outputs) if return_outputs else loss

        trainer.compute_loss = wrapped
        self._install_agem_backward(trainer)

    def state_dict(self) -> dict[str, Any]:
        step_kl_sum = self._step_kl_sum
        step_tok_cnt = self._step_token_count
        if self._step_kl_sum_tensor is not None and self._step_token_count_tensor is not None:
            step_kl_sum += float(self._step_kl_sum_tensor.detach().item())
            tc_val = float(self._step_token_count_tensor.detach().item())
            if math.isfinite(tc_val):
                step_tok_cnt += round(tc_val)
            else:
                step_kl_sum = float("nan")
                step_tok_cnt = 0
        finite_sum = math.isfinite(step_kl_sum)
        return {
            "kl_coef": self.kl_coef,
            "last_kl": None if not math.isfinite(self.last_kl) else self.last_kl,
            "last_penalty": self.last_penalty if math.isfinite(self.last_penalty) else 0.0,
            "last_step": self.last_step,
            "steps_applied": self.steps_applied,
            "step_kl_sum": step_kl_sum if finite_sum else None,
            "step_token_count": step_tok_cnt if finite_sum else 0,
            "agem_conflicts": self.agem_conflicts,
            "agem_steps": self.agem_steps,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.kl_coef = float(state.get("kl_coef", self.config.kl_coef))
        self.last_kl = float("nan") if state.get("last_kl") is None else float(state["last_kl"])
        self.last_penalty = float(state.get("last_penalty", 0.0))
        self.last_step = None if state.get("last_step") is None else int(state["last_step"])
        self.steps_applied = int(state.get("steps_applied", 0))
        raw_sum = state.get("step_kl_sum")
        self._step_kl_sum = 0.0 if raw_sum is None else float(raw_sum)
        self._step_token_count = 0 if raw_sum is None else int(state.get("step_token_count", 0))
        self._step_kl_sum_tensor = None
        self._step_token_count_tensor = None
        self._step_microbatches = 1 if self._step_token_count > 0 else 0
        self._last_recorded_kl_coef = self.kl_coef
        self.agem_conflicts = int(state.get("agem_conflicts", 0))
        self.agem_steps = int(state.get("agem_steps", 0))

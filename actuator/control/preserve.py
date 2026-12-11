"""Capability preservation: LoRA adapter-toggled KL anchor, A-GEM projection, and replay mixing.

1. :class:`PreservationAnchor` — optional KL-to-reference penalty computed every
   ``every_n_steps`` on the live training batch via LoRA ``disable_adapter()``
   under ``torch.no_grad()`` (zero base-model copy, zero frozen-probe tax), with
   token-weighted step-mean KL accumulation across gradient accumulation and
   distributed ranks, plus opt-in A-GEM orthogonal gradient projection.
2. :func:`project_conflicting_gradients` / :func:`apply_agem_step` — standalone
   A-GEM projection (Chaudhry et al., 2019) projecting conflicting task gradients
   orthogonal to retain gradients when ``dot(g_task, g_ret) < 0``.
3. :func:`mix_replay_dataset` — deterministic InstructGPT / Tulu replay mixing
   over plain Python sequences or Hugging Face ``Dataset`` objects.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import math
import random
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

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
        if (
            isinstance(self.every_n_steps, bool)
            or not isinstance(self.every_n_steps, int)
            or self.every_n_steps < 1
        ):
            raise ValueError(f"every_n_steps must be an int >= 1, got {self.every_n_steps!r}")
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
        if not isinstance(self.step_mean, bool):
            raise TypeError(f"step_mean must be a bool, got {self.step_mean!r}")
        if not isinstance(self.fused, bool):
            raise TypeError(f"fused must be a bool, got {self.fused!r}")
        if not isinstance(self.safety_anchor, bool):
            raise TypeError(f"safety_anchor must be a bool, got {self.safety_anchor!r}")
        if (
            isinstance(self.safety_every_n_steps, bool)
            or not isinstance(self.safety_every_n_steps, int)
            or self.safety_every_n_steps < 1
        ):
            raise ValueError(
                f"safety_every_n_steps must be an int >= 1, got {self.safety_every_n_steps!r}"
            )
        if self.safety_dataset is not None and (
            not isinstance(self.safety_dataset, str) or not self.safety_dataset.strip()
        ):
            raise ValueError("safety_dataset must be a non-empty string or None")


@contextlib.contextmanager
def _eval_mode(module: Any, *, walks: Any = None):
    if (
        walks is not None
        and hasattr(walks, "of")
        and getattr(walks, "model", None) in (None, module)
    ):
        all_modules = walks.of(module).modules
    elif hasattr(module, "modules"):
        all_modules = module.modules()
    else:
        all_modules = (module,)
    flipped = [m for m in all_modules if getattr(m, "training", False) is True]
    for m in flipped:
        m.training = False
    try:
        yield
    finally:
        for m in flipped:
            m.training = True


def _unwrap_model(model: Any, accelerator: Any = None) -> Any:
    if accelerator is not None and hasattr(accelerator, "unwrap_model"):
        return accelerator.unwrap_model(model)
    return getattr(model, "module", model)


def _causal_model(model: Any) -> Any:
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _output_head(target: Any) -> Any:
    head = getattr(target, "lm_head", None)
    if head is not None:
        return head
    getter = getattr(target, "get_output_embeddings", None)
    return getter() if callable(getter) else None


def _softcap_of(target: Any) -> float:
    config = getattr(target, "config", None)
    if config is None:
        return 0.0
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    cap = getattr(text, "final_logit_softcapping", None)
    return float(cap) if isinstance(cap, (int, float)) and cap > 0 else 0.0


_LOGIT_SCALE_ATTRS = ("logit_scale", "logits_scaling", "output_multiplier")


def _has_non_unit_logit_scale(target: Any) -> bool:
    config = getattr(target, "config", None)
    if config is None:
        return False
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    for attr in _LOGIT_SCALE_ATTRS:
        val = getattr(text, attr, None)
        if not isinstance(val, bool) and isinstance(val, (int, float)) and float(val) != 1.0:
            return True
    return False


def can_use_fused_kl(
    trainer: Any,
    anchor: PreservationAnchor,
    *,
    ref_model: Any = None,
) -> bool:
    """Whether ``trainer`` can evaluate ``anchor`` through the chunked Triton fused CE+KL path."""
    if not bool(getattr(trainer, "_actuator_fused_loss_active", False)):
        return False
    if not anchor.config.fused or anchor.config.project_conflicts:
        return False
    if getattr(trainer, "compute_loss_func", None) is not None:
        return False
    if getattr(trainer, "label_smoother", None) is not None:
        return False
    if int(getattr(trainer, "num_virtual_tokens", 0) or 0) > 0:
        return False
    model = getattr(trainer, "model", None)
    if model is None:
        return False

    accelerator = getattr(trainer, "accelerator", None)
    resolved_ref = ref_model if ref_model is not None else getattr(trainer, "ref_model", None)
    unwrapped = _unwrap_model(model, accelerator)
    pol_causal = _causal_model(unwrapped)
    pol_head = _output_head(pol_causal)
    pol_w = getattr(pol_head, "weight", None)
    if pol_w is not None and bool(getattr(pol_w, "requires_grad", False)):
        return False
    if _has_non_unit_logit_scale(pol_causal):
        return False
    if resolved_ref is None:
        return hasattr(unwrapped, "disable_adapter")

    ref_causal = _causal_model(_unwrap_model(resolved_ref, accelerator))
    if not hasattr(ref_causal, "base_model"):
        return False
    ref_head = _output_head(ref_causal)
    if pol_head is None or ref_head is None:
        return False
    ref_w = getattr(ref_head, "weight", None)
    if pol_w is None or ref_w is None or getattr(ref_head, "bias", None) is not None:
        return False
    if (
        bool(getattr(trainer, "is_fsdp_enabled", False))
        or hasattr(ref_w, "full_tensor")
        or hasattr(resolved_ref, "unshard")
        or hasattr(ref_causal, "unshard")
    ):
        return False
    if pol_w.dim() != 2 or ref_w.dim() != 2 or pol_w.size(0) != ref_w.size(0):
        return False
    if pol_w.device != ref_w.device:
        return False
    if _has_non_unit_logit_scale(ref_causal):
        return False
    return _softcap_of(pol_causal) == _softcap_of(ref_causal)


@contextlib.contextmanager
def _restore_logits_forward(target: Any):
    """Temporarily restore a causal LM's unpatched ``forward`` when a chunked CE forward
    omits ``outputs.logits`` during eager preservation KL fallback."""
    inst_fwd = vars(target).get("forward") if hasattr(target, "__dict__") else None
    fn = getattr(inst_fwd, "__func__", None)
    fn_name = getattr(fn, "__name__", None)
    if fn_name not in ("_chunked_ce_forward", "_actuator_fused_ce_forward"):
        yield False
        return

    original = getattr(fn, "_actuator_original_forward", None)
    if original is None and fn is not None:
        try:
            original = inspect.getclosurevars(fn).nonlocals.get("original_forward")
        except Exception:  # noqa: BLE001 - best-effort closure lookup
            original = None

    if original is not None:
        target.forward = original
    else:
        delattr(target, "forward")
    try:
        yield True
    finally:
        target.forward = inst_fwd


def project_conflicting_gradients(
    task_grads: Sequence[Any],
    retain_grads: Sequence[Any],
    *,
    eps: float = 1e-30,
) -> tuple[list[Any], bool]:
    """Project ``task_grads`` orthogonal to ``retain_grads`` when ``dot < 0`` (A-GEM).

    Returns ``(projected_task_grads, conflicted)``. When the global inner product
    is non-negative (or ``retain_grads`` has near-zero norm / non-finite values),
    ``task_grads`` is returned unchanged with ``conflicted=False``.
    """
    if len(task_grads) != len(retain_grads):
        raise ValueError(
            f"task_grads and retain_grads must have equal length, "
            f"got {len(task_grads)} and {len(retain_grads)}"
        )
    if not task_grads:
        return [], False

    import torch

    dot_acc: Any = None
    ret_acc: Any = None
    for gt, gr in zip(task_grads, retain_grads, strict=True):
        if gr is None:
            continue
        gr_f = gr.detach().float()
        r_sq = (gr_f * gr_f).sum()
        ret_acc = r_sq if ret_acc is None else (ret_acc + r_sq.to(ret_acc.device))
        if gt is not None:
            gt_f = gt.detach().float().to(gr_f.device)
            d_val = (gt_f * gr_f).sum()
            dot_acc = d_val if dot_acc is None else (dot_acc + d_val.to(dot_acc.device))

    if dot_acc is None or ret_acc is None:
        return list(task_grads), False

    dot_val, ret_norm_sq = torch.stack([dot_acc, ret_acc.to(dot_acc.device)]).tolist()
    if (
        not math.isfinite(dot_val)
        or not math.isfinite(ret_norm_sq)
        or ret_norm_sq <= eps
        or dot_val >= 0.0
    ):
        return list(task_grads), False

    coeff = dot_val / max(ret_norm_sq, eps)
    projected: list[Any] = []
    with torch.no_grad():
        for gt, gr in zip(task_grads, retain_grads, strict=True):
            if gt is None and gr is None:
                projected.append(None)
            elif gr is None:
                projected.append(gt)
            elif gt is None:
                projected.append((-coeff * gr.detach().float()).to(dtype=gr.dtype))
            else:
                gt_f = gt.detach().float()
                gr_f = gr.detach().float().to(device=gt_f.device)
                projected.append((gt_f - coeff * gr_f).to(dtype=gt.dtype))
    return projected, True


def apply_agem_step(
    task_loss: Any,
    retain_loss: Any,
    params: Iterable[Any],
    *,
    retain_graph: bool = False,
    accumulate: bool = True,
    eps: float = 1e-30,
) -> bool:
    """Compute task & retain gradients, project conflicts (A-GEM), and write ``g_proj + g_ret``.

    Uses native ``.backward()`` with stashed ``param.grad`` buffers rather than
    ``torch.autograd.grad`` so reentrant gradient checkpointing, ``torch.compile``
    layer wrappers, and custom Triton LoRA autograd functions all populate gradients
    reliably.

    Returns ``True`` iff a gradient conflict was detected and projected.
    """
    import torch

    params_list = [p for p in params if getattr(p, "requires_grad", False)]
    if not params_list:
        return False

    task_req = bool(getattr(task_loss, "requires_grad", False))
    ret_req = bool(getattr(retain_loss, "requires_grad", False))
    if not task_req and not ret_req:
        return False

    saved_grads: list[Any] = [p.grad for p in params_list] if accumulate else [None] * len(params_list)
    try:
        for p in params_list:
            p.grad = None

        if task_req:
            task_loss.backward(retain_graph=True if ret_req else retain_graph)
            task_grads: tuple[Any, ...] = tuple(
                p.grad.detach().clone() if p.grad is not None else None for p in params_list
            )
            if not any(g is not None for g in task_grads):
                raise RuntimeError(
                    "A-GEM backward pass produced no gradients for any trainable parameter."
                )
        else:
            task_grads = (None,) * len(params_list)

        for p in params_list:
            p.grad = None

        if ret_req:
            retain_loss.backward(retain_graph=retain_graph)
            retain_grads: tuple[Any, ...] = tuple(
                p.grad.detach().clone() if p.grad is not None else None for p in params_list
            )
        else:
            retain_grads = (None,) * len(params_list)

        proj_task_grads, conflicted = project_conflicting_gradients(
            task_grads, retain_grads, eps=eps
        )

        with torch.no_grad():
            for param, prev, gp, gr in zip(
                params_list, saved_grads, proj_task_grads, retain_grads, strict=True
            ):
                if gp is None and gr is None:
                    param.grad = prev
                    continue
                if gp is not None and gr is not None:
                    combined = gp.detach().to(device=param.device, dtype=param.dtype) + gr.detach().to(
                        device=param.device, dtype=param.dtype
                    )
                elif gp is not None:
                    combined = gp.detach().to(device=param.device, dtype=param.dtype)
                else:
                    combined = gr.detach().to(device=param.device, dtype=param.dtype)
                if prev is not None:
                    prev.add_(combined)
                    param.grad = prev
                else:
                    param.grad = combined.clone()
    except Exception:
        for param, prev in zip(params_list, saved_grads, strict=True):
            param.grad = prev
        raise

    return conflicted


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
        """Whether at least one micro-batch KL reading is waiting for :meth:`consume_step_kl`."""
        return (
            self._step_microbatches > 0
            or self._step_kl_sum_tensor is not None
            or self._step_token_count > 0
        )

    def record_microbatch_kl(self, kl_sum: float, token_count: int) -> None:
        """Accumulate a micro-batch's token-weighted KL sum for step-mean reduction."""
        count = int(token_count)
        if count > 0 and math.isfinite(kl_sum):
            self._step_kl_sum += float(kl_sum)
            self._step_token_count += count
            self._step_microbatches += 1

    def should_apply(self, step: int) -> bool:
        return self.kl_coef > 0.0 and (int(step) % self.config.every_n_steps == 0)

    def record_fused_kl(
        self,
        kl_sum: Any,
        token_count: Any,
        *,
        step: int,
        kl_coef: float,
    ) -> None:
        """Deposit device-side scalar ``(kl_sum, token_count)`` from the chunked Triton kernel.

        Avoids per-micro-batch device-to-host synchronization; :meth:`consume_step_kl` performs
        the single reduction and host read once per optimizer step. ``kl_sum`` must already carry
        the ``temperature**2`` factor so ``kl_sum / token_count`` is the token-weighted mean KL.
        """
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
        else:
            if self.config.step_mean:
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
        """Reduce accumulated token-weighted KL for the completed optimizer step across all
        micro-batches and (when ``all_reduce=True``) distributed ranks (DDP / FSDP2), update
        :attr:`last_kl` and :attr:`last_penalty`, reset the accumulator, and return the mean KL.
        """
        kl_sum_t = self._step_kl_sum_tensor
        tok_cnt_t = self._step_token_count_tensor
        kl_sum_py = self._step_kl_sum
        tok_cnt_py = self._step_token_count
        applied_coef = self._last_recorded_kl_coef

        self._step_kl_sum = 0.0
        self._step_token_count = 0
        self._step_kl_sum_tensor = None
        self._step_token_count_tensor = None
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
                    device = (
                        torch.device("cuda", torch.cuda.current_device())
                        if use_cuda
                        else torch.device("cpu")
                    )
                    pair = torch.tensor(
                        [float(kl_sum_py), float(tok_cnt_py)], dtype=torch.float64, device=device
                    )
                if dist_active:
                    dist.all_reduce(pair, op=dist.ReduceOp.SUM)
                total_kl, total_tokens = pair.tolist()
            else:
                total_kl, total_tokens = float(kl_sum_py), float(tok_cnt_py)
        else:
            total_kl, total_tokens = float(kl_sum_py), float(tok_cnt_py)

        if total_tokens > 0.0 and math.isfinite(total_kl):
            mean_kl = float(total_kl / total_tokens)
            self.last_kl = mean_kl
            self.last_penalty = float(applied_coef * mean_kl)
        else:
            mean_kl = float("nan")
            self.last_kl = mean_kl
            self.last_penalty = 0.0
        return mean_kl

    def _compute_kl_parts(
        self,
        policy_logits: Any,
        ref_logits: Any,
        *,
        labels: Any = None,
        shift_labels: Any = None,
        attention_mask: Any = None,
    ) -> tuple[Any, int]:
        """Return ``(kl_sum_scaled, n_tok)`` and update step-mean accumulators without storing any
        autograd tensor on ``self``."""
        import torch.nn.functional as F

        if shift_labels is not None:
            p_logits, r_logits = policy_logits, ref_logits
            mask = shift_labels != self.config.ignore_index
            if (
                attention_mask is not None
                and getattr(attention_mask, "ndim", None) == shift_labels.ndim
                and attention_mask.shape == shift_labels.shape
            ):
                mask = mask & attention_mask.bool()
        elif labels is not None:
            p_logits, r_logits = policy_logits[..., :-1, :], ref_logits[..., :-1, :]
            mask = labels[..., 1:] != self.config.ignore_index
            if attention_mask is not None and getattr(attention_mask, "ndim", None) == labels.ndim:
                mask = mask & attention_mask[..., 1:].bool()
        elif attention_mask is not None:
            p_logits, r_logits = policy_logits[..., :-1, :], ref_logits[..., :-1, :]
            mask = attention_mask[..., 1:].bool()
        else:
            p_logits, r_logits, mask = policy_logits, ref_logits, None

        if mask is not None:
            n_tok = int(mask.sum().item())
            if n_tok == 0:
                if not self.config.step_mean:
                    self._step_kl_sum = 0.0
                    self._step_token_count = 0
                    self._step_kl_sum_tensor = None
                    self._step_token_count_tensor = None
                self._step_microbatches += 1
                self.last_kl = float("nan")
                return policy_logits.sum().float() * 0.0, 0
            p_sel, r_sel = p_logits[mask], r_logits[mask]
        else:
            p_sel = p_logits.reshape(-1, p_logits.shape[-1])
            r_sel = r_logits.reshape(-1, r_logits.shape[-1])
            n_tok = int(p_sel.shape[0])
            if n_tok == 0:
                if not self.config.step_mean:
                    self._step_kl_sum = 0.0
                    self._step_token_count = 0
                    self._step_kl_sum_tensor = None
                    self._step_token_count_tensor = None
                self._step_microbatches += 1
                self.last_kl = float("nan")
                return policy_logits.sum().float() * 0.0, 0

        temp = self.config.temperature
        inv_t = 1.0 / temp
        log_p = F.log_softmax(p_sel.float() * inv_t, dim=-1)
        log_r = F.log_softmax(r_sel.float() * inv_t, dim=-1)

        if self.config.direction == "forward":
            per_tok = (log_r.exp() * (log_r - log_p)).sum(dim=-1)
        else:
            per_tok = (log_p.exp() * (log_p - log_r)).sum(dim=-1)

        scale_t2 = temp * temp if temp != 1.0 else 1.0
        kl_sum = per_tok.sum() * scale_t2

        kl_sum_val = float(kl_sum.detach().item())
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
            for k in _REF_FORWARD_KEYS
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
        divisor: Any = None,
    ) -> Any | None:
        """Return ``kl_coef * KL`` on active steps, or ``None`` when skipped.

        When ``divisor`` is provided (e.g. ``num_items_in_batch`` during token-weighted gradient
        accumulation), divides the token-summed KL directly by ``divisor`` instead of the local
        micro-batch token count.
        """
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

            if isinstance(divisor, torch.Tensor):
                denom: Any = divisor.to(device=kl_sum.device, dtype=torch.float32).clamp_min(1.0)
            else:
                denom = float(max(divisor, 1))
            term = (kl_sum / denom) * self.kl_coef
        else:
            kl = kl_sum if n_tok == 0 else kl_sum / float(n_tok)
            term = kl * self.kl_coef
        self._last_recorded_kl_coef = float(self.kl_coef)
        self.last_penalty = float(self.kl_coef * self.last_kl) if math.isfinite(self.last_kl) else 0.0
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
            raise RuntimeError(  # noqa: TRY004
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

        t_loss, r_loss = task_loss, retain_loss
        if n_gpu > 1:
            t_loss = t_loss.mean()
            r_loss = r_loss.mean()
        if trainer_divides and grad_accum > 1:
            t_loss = t_loss / grad_accum
            r_loss = r_loss / grad_accum

        scaler = getattr(accelerator, "scaler", None) if accelerator is not None else None
        if scaler is not None:
            t_loss = scaler.scale(t_loss)
            r_loss = scaler.scale(r_loss)

        params = [p for p in model.parameters() if p.requires_grad]
        conflicted = apply_agem_step(
            t_loss,
            r_loss,
            params,
            retain_graph=retain_graph,
            accumulate=True,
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
                        torch.distributed.all_reduce(
                            param.grad, op=torch.distributed.ReduceOp.SUM
                        )
                        param.grad.div_(world_size)

        return conflicted

    def wrap_compute_loss(self, trainer: Any, *, ref_model: Any = None) -> None:
        """Wrap ``trainer.compute_loss`` in place to fold in the live KL penalty."""
        orig = trainer.compute_loss
        anchor = self
        trainer._actuator_preserve_anchor = anchor
        trainer._actuator_preserve_ref_model = ref_model
        trainer._actuator_fused_kl_active = can_use_fused_kl(
            trainer, anchor, ref_model=ref_model
        )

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
            has_labels = (
                inputs.get("labels") is not None or inputs.get("shift_labels") is not None
            )
            pol_head = _output_head(_causal_model(_unwrap_model(model, accelerator)))
            pol_head_frozen = not bool(
                getattr(getattr(pol_head, "weight", None), "requires_grad", False)
            )
            if (
                bool(getattr(trainer, "_actuator_fused_kl_active", False))
                and anchor.config.fused
                and not anchor.config.project_conflicts
                and has_labels
                and pol_head_frozen
            ):
                prev_live = getattr(trainer, "_actuator_live_model", None)
                trainer._actuator_live_model = model
                try:
                    return orig(
                        model,
                        inputs,
                        return_outputs=return_outputs,
                        num_items_in_batch=num_items_in_batch,
                    )
                finally:
                    trainer._actuator_live_model = prev_live

            orig_labels = inputs.get("labels")
            orig_shift_labels = inputs.get("shift_labels")
            orig_attn = inputs.get("attention_mask")
            target = _causal_model(_unwrap_model(model, accelerator))

            with _restore_logits_forward(target) as restored:
                sft_cls: type[Any] | None = None
                if (
                    restored
                    or getattr(getattr(trainer, "args", None), "loss_type", None) == "chunked_nll"
                    or getattr(getattr(trainer, "args", None), "use_liger_kernel", False)
                ):
                    try:
                        from trl import SFTTrainer as _SFTTrainer

                        if isinstance(trainer, _SFTTrainer):
                            sft_cls = _SFTTrainer
                    except ImportError:
                        sft_cls = None

                if sft_cls is not None:
                    call_inputs = dict(inputs)
                    call_inputs.pop("_prediction_loss_only", None)
                    call_inputs.pop("skip_logits", None)
                    call_inputs["use_cache"] = False
                    if getattr(trainer, "aux_loss_enabled", False):
                        call_inputs["output_router_logits"] = True
                    out = super(sft_cls, trainer).compute_loss(
                        model,
                        call_inputs,
                        return_outputs=True,
                        num_items_in_batch=num_items_in_batch,
                    )
                else:
                    try:
                        out = orig(
                            model,
                            inputs,
                            return_outputs=True,
                            num_items_in_batch=num_items_in_batch,
                        )
                    except ValueError as exc:
                        if "return" in str(exc).lower() and "output" in str(exc).lower():
                            from actuator.errors import ActuatorRefusal

                            raise ActuatorRefusal(
                                f"{type(trainer).__name__} does not support returning logits from "
                                f"compute_loss (needed for PreservationAnchor). For GRPO, use "
                                f"native KL via `training.beta` (or omit `--agem`).",
                                code="compat_conflict",
                            ) from exc
                        raise

            loss, outputs = (out[0], out[1]) if isinstance(out, tuple) else (out, None)
            logits = getattr(outputs, "logits", None)
            if logits is None:
                if not anchor._warned_missing_logits:
                    logger.warning("PreservationAnchor: no logits in model output; skipping KL")
                    anchor._warned_missing_logits = True
                return (loss, outputs) if return_outputs else loss

            kl_inputs: Mapping[str, Any] = inputs
            if (
                (orig_labels is not None and "labels" not in inputs)
                or (orig_shift_labels is not None and "shift_labels" not in inputs)
                or (orig_attn is not None and "attention_mask" not in inputs)
            ):
                kl_inputs = dict(inputs)
                if orig_labels is not None and "labels" not in kl_inputs:
                    kl_inputs["labels"] = orig_labels
                if orig_shift_labels is not None and "shift_labels" not in kl_inputs:
                    kl_inputs["shift_labels"] = orig_shift_labels
                if orig_attn is not None and "attention_mask" not in kl_inputs:
                    kl_inputs["attention_mask"] = orig_attn

            resolved_ref = (
                ref_model if ref_model is not None else getattr(trainer, "ref_model", None)
            )
            args = getattr(trainer, "args", None)
            model_accepts_loss_kwargs = bool(getattr(trainer, "model_accepts_loss_kwargs", False))
            compute_loss_func = getattr(trainer, "compute_loss_func", None)
            grad_accum = int(getattr(trainer, "current_gradient_accumulation_steps", 1) or 1)
            trainer_divides = (
                not model_accepts_loss_kwargs or num_items_in_batch is None
            ) and compute_loss_func is None
            kl_divisor = (
                num_items_in_batch
                if (not trainer_divides and num_items_in_batch is not None)
                else None
            )
            term = anchor.penalty(
                model,
                kl_inputs,
                logits,
                step=step,
                ref_model=resolved_ref,
                accelerator=accelerator,
                divisor=kl_divisor,
            )
            if term is not None:
                if not trainer_divides and kl_divisor is None and grad_accum > 1:
                    term = term / grad_accum
                elif (
                    kl_divisor is not None
                    and bool(getattr(args, "average_tokens_across_devices", False))
                    and (model_accepts_loss_kwargs or compute_loss_func is not None)
                ):
                    loss_scale = int(getattr(accelerator, "num_processes", 1) or 1)
                    if (pc := getattr(accelerator, "parallelism_config", None)) is not None:
                        tp_size = int(getattr(pc, "tp_size", 1) or 1)
                        if tp_size > 1:
                            loss_scale //= tp_size
                    n_gpu_raw = getattr(args, "n_gpu", 1)
                    n_gpu = 1 if n_gpu_raw is None else int(n_gpu_raw)
                    loss_scale = loss_scale if n_gpu <= 1 else n_gpu
                    if loss_scale != 1:
                        term = term * loss_scale
                term_cast = term.to(dtype=loss.dtype)
                if anchor.config.project_conflicts:
                    anchor._pending_agem = (
                        model,
                        loss,
                        term_cast,
                        trainer_divides,
                        grad_accum,
                    )
                loss = loss + term_cast

            return (loss, outputs) if return_outputs else loss

        trainer.compute_loss = wrapped

        accelerator = getattr(trainer, "accelerator", None)
        if (
            self.config.project_conflicts
            and accelerator is not None
            and hasattr(accelerator, "backward")
            and not getattr(accelerator.backward, "_actuator_agem_wrapped", False)
        ):
            orig_backward = accelerator.backward

            @functools.wraps(orig_backward)
            def wrapped_backward(loss: Any, **kwargs: Any) -> Any:
                pending = anchor._pending_agem
                anchor._pending_agem = None
                if pending is None:
                    return orig_backward(loss, **kwargs)
                model, task_loss, retain_loss, trainer_divides, grad_accum = pending
                n_gpu = int(getattr(getattr(trainer, "args", None), "n_gpu", 1) or 1)
                retain_graph = bool(kwargs.get("retain_graph", False))
                try:
                    return anchor.backward_with_agem(
                        model,
                        task_loss,
                        retain_loss,
                        accelerator=accelerator,
                        trainer_divides=trainer_divides,
                        grad_accum=grad_accum,
                        n_gpu=n_gpu,
                        retain_graph=retain_graph,
                    )
                finally:
                    anchor._pending_agem = None

            wrapped_backward._actuator_agem_wrapped = True  # type: ignore[attr-defined]
            accelerator.backward = wrapped_backward

    def state_dict(self) -> dict[str, Any]:
        step_kl_sum = self._step_kl_sum
        step_tok_cnt = self._step_token_count
        if self._step_kl_sum_tensor is not None and self._step_token_count_tensor is not None:
            ks_val = float(self._step_kl_sum_tensor.detach().item())
            tc_val = float(self._step_token_count_tensor.detach().item())
            step_kl_sum += ks_val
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
        raw_step_kl_sum = state.get("step_kl_sum")
        self._step_kl_sum = 0.0 if raw_step_kl_sum is None else float(raw_step_kl_sum)
        self._step_token_count = (
            0 if raw_step_kl_sum is None else int(state.get("step_token_count", 0))
        )
        self._step_kl_sum_tensor = None
        self._step_token_count_tensor = None
        self._step_microbatches = 1 if self._step_token_count > 0 else 0
        self._last_recorded_kl_coef = self.kl_coef
        self.agem_conflicts = int(state.get("agem_conflicts", 0))
        self.agem_steps = int(state.get("agem_steps", 0))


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

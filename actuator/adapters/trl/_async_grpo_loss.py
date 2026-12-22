"""Off-policy GRPO loss functions, microbatch packing, trajectory collation, and pad trimming.

Lazy-torch at import time so pure-Python modules (such as ``sequential_grpo``) can import
``OffPolicyLossConfig`` and ``pack_dynamic_microbatches`` without loading PyTorch.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from actuator.adapters.trl._grpo_shared import Trajectory
from actuator.errors import ActuatorRefusal

if TYPE_CHECKING:
    import torch

__all__ = [
    "OffPolicyLossConfig",
    "_capped_importance_ratio",
    "_collate_trajectories",
    "_huber_k3_loss",
    "_make_dummy_sync_microbatch",
    "_mismatch_kl",
    "_reference_adapter_context",
    "_slice_subbatch",
    "_trim_pad_columns",
    "compute_off_policy_loss",
    "pack_dynamic_microbatches",
    "sync_microbatch_chunk_count",
]


@dataclass
class OffPolicyLossConfig:
    """Configuration for off-policy importance-sampling RL losses."""

    loss_type: Literal["icepop", "ipo", "ppo", "cispo", "dapo", "dr_grpo", "trl"] = "icepop"
    ratio_low: float = 0.5
    ratio_high: float = 2.0
    ipo_eps: float = 0.2
    max_importance_ratio: float = 10.0
    beta: float = 0.0
    adv_tau: float = 1.0
    max_completion_length: int | None = None
    seq_veto_threshold: float | None = 1e-4


def _capped_importance_ratio(log_ratio: torch.Tensor, max_ratio: float) -> torch.Tensor:
    import torch

    max_log = log_ratio.new_tensor(max(max_ratio, 1.0)).log()
    capped = log_ratio.detach().clamp(max=max_log)
    return torch.exp(capped + (log_ratio - log_ratio.detach()))


def _mismatch_kl(log_ratio: torch.Tensor) -> torch.Tensor:
    import torch

    d = log_ratio.clamp(-20.0, 20.0)
    return (torch.expm1(d) - d).clamp_min(0.0)


def _huber_k3_loss(diff: torch.Tensor, knee: float = 2.0) -> torch.Tensor:
    """Smooth Huber-style Schulman k3 KL loss for gradient-carrying RL penalty paths."""
    import torch

    d_exp = diff.clamp(min=-20.0, max=knee + 1.0)
    k3_knee = math.expm1(knee) - knee
    slope = math.expm1(knee)
    return torch.where(
        diff <= knee,
        torch.expm1(d_exp) - diff,
        k3_knee + slope * (diff - knee),
    ).clamp_min(0.0)


def _normalize_per_token_terms(
    per_tok: torch.Tensor,
    w: torch.Tensor | None,
    denom: torch.Tensor | None,
    pre_veto_count: float,
    has_positive_weight: bool,
    anchor: torch.Tensor,
    *,
    dr_denom: float | None = None,
) -> torch.Tensor:
    if not has_positive_weight:
        return anchor
    if dr_denom is not None:
        return ((w * per_tok) if w is not None else per_tok).sum() / dr_denom
    if w is not None and denom is not None:
        return (w * per_tok).sum() / denom
    if denom is not None:
        return per_tok.sum() / denom
    return per_tok.sum() / pre_veto_count


def _compute_pg_objective(
    t_lp: torch.Tensor,
    i_lp: torch.Tensor,
    adv: torch.Tensor,
    log_ratio: torch.Tensor,
    config: OffPolicyLossConfig,
    *,
    norm_ctx: tuple[torch.Tensor | None, torch.Tensor | None, float, bool],
    anchor: torch.Tensor,
    batch_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch

    w, denom, pre_veto_count, has_positive_weight = norm_ctx
    detached_lr = log_ratio.detach()
    is_masked = torch.zeros_like(t_lp, dtype=torch.bool)
    is_clipped = torch.zeros_like(t_lp, dtype=torch.bool)

    if config.loss_type in ("icepop", "ipo"):
        if config.loss_type == "icepop":
            log_low = t_lp.new_tensor(max(config.ratio_low, 1e-6)).log()
            log_high = t_lp.new_tensor(max(config.ratio_high, 1e-6)).log()
            is_masked = (detached_lr < log_low) | (detached_lr > log_high)
        else:
            larger = torch.maximum(t_lp.detach(), i_lp.detach())
            smaller = torch.minimum(t_lp.detach(), i_lp.detach())
            is_masked = (torch.exp(larger) * -torch.expm1(smaller - larger)) > config.ipo_eps
        keep = ~is_masked
        if bool(keep.any()) and has_positive_weight:
            ratio = _capped_importance_ratio(log_ratio[keep], config.max_importance_ratio)
            pg_loss = _normalize_per_token_terms(
                -adv[keep] * ratio,
                w[keep] if w is not None else None,
                denom,
                pre_veto_count,
                True,
                anchor,
            )
        else:
            pg_loss = anchor
        return pg_loss, is_masked, is_clipped

    if config.loss_type in ("ppo", "dapo", "dr_grpo"):
        ratio = _capped_importance_ratio(log_ratio, config.max_importance_ratio)
        per_tok = -torch.minimum(
            adv * ratio, adv * ratio.clamp(config.ratio_low, config.ratio_high)
        )
        is_clipped = ((adv > 0) & (ratio.detach() > config.ratio_high)) | (
            (adv < 0) & (ratio.detach() < config.ratio_low)
        )
        dr_denom = (
            max(float(batch_rows * int(config.max_completion_length)), 1e-8)
            if (config.loss_type == "dr_grpo" and config.max_completion_length and denom is None)
            else None
        )
        return (
            _normalize_per_token_terms(
                per_tok, w, denom, pre_veto_count, has_positive_weight, anchor, dr_denom=dr_denom
            ),
            is_masked,
            is_clipped,
        )

    if config.loss_type == "cispo":
        log_low = t_lp.new_tensor(max(config.ratio_low, 1e-6)).log()
        log_high = t_lp.new_tensor(max(config.ratio_high, 1e-6)).log()
        is_clipped = (detached_lr < log_low) | (detached_lr > log_high)
        per_tok = -detached_lr.clamp(min=log_low, max=log_high).exp() * adv * t_lp
        return (
            _normalize_per_token_terms(
                per_tok, w, denom, pre_veto_count, has_positive_weight, anchor
            ),
            is_masked,
            is_clipped,
        )

    raise ValueError(f"Unsupported off-policy loss_type {config.loss_type!r}")


def compute_off_policy_loss(
    trainer_logprobs: torch.Tensor,
    inference_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    config: OffPolicyLossConfig,
    *,
    ref_logprobs: torch.Tensor | None = None,
    token_weights: torch.Tensor | None = None,
    weight_normalizer: torch.Tensor | float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute token-level off-policy RL loss with IS correction (IcePop / IPO / PPO / CISPO)."""
    import torch

    from actuator.adapters.trl.rl_stability import compute_rollout_drift_and_veto

    if advantages.dim() == 1:
        advantages = advantages.unsqueeze(1).expand_as(trainer_logprobs)
    elif advantages.shape != trainer_logprobs.shape:
        advantages = advantages.expand_as(trainer_logprobs)

    mask = loss_mask.bool()
    anchor = (
        torch.where(
            torch.isfinite(trainer_logprobs), trainer_logprobs, trainer_logprobs.new_zeros(())
        ).sum()
        * 0.0
    )
    veto_threshold = 0.0 if config.seq_veto_threshold is None else float(config.seq_veto_threshold)
    seq_keep_mask, drift = compute_rollout_drift_and_veto(
        trainer_logprobs, inference_logprobs, mask, veto_threshold=veto_threshold
    )
    drift_out = {
        k: drift[k]
        for k in (
            "kl_sample_train",
            "mismatch_mean",
            "mismatch_max",
            "pre_rs_token_count",
            "veto_seq_count",
            "veto_seq_fraction",
        )
    }
    seq_keep = (
        seq_keep_mask.view(mask.shape[0], *([1] * (mask.ndim - 1))) > 0.5
        if mask.ndim > 1
        else seq_keep_mask > 0.5
    )
    eff_mask = mask & seq_keep
    if not bool(eff_mask.any()):
        return anchor, {
            "is_masked": 1.0,
            "is_clipped": 0.0,
            "mismatch_kl": drift["kl_sample_train"],
            "mean_ratio": 1.0,
            **drift_out,
        }

    t_lp = trainer_logprobs[eff_mask]
    i_lp = torch.nan_to_num(inference_logprobs[eff_mask].to(t_lp.dtype), nan=0.0)
    adv = config.adv_tau * advantages[eff_mask].to(t_lp.dtype)
    log_ratio = t_lp - i_lp
    detached_lr = log_ratio.detach()

    w: torch.Tensor | None = None
    denom: torch.Tensor | None = None
    has_pos_w = True
    pre_veto = max(float(drift["pre_rs_token_count"]), 1.0)
    if token_weights is not None:
        w = torch.nan_to_num(token_weights[eff_mask].to(t_lp.dtype), nan=0.0).clamp(min=0.0)
        has_pos_w = bool((w > 0).any())
        denom = (
            torch.as_tensor(weight_normalizer, dtype=t_lp.dtype, device=t_lp.device).clamp(min=1e-6)
            if weight_normalizer is not None
            else torch.nan_to_num(token_weights[mask].to(t_lp.dtype), nan=0.0)
            .clamp(min=0.0)
            .sum()
            .clamp(min=1e-6)
        )
    elif weight_normalizer is not None:
        denom = torch.as_tensor(weight_normalizer, dtype=t_lp.dtype, device=t_lp.device).clamp(
            min=1e-6
        )

    pg_loss, is_masked, is_clipped = _compute_pg_objective(
        t_lp,
        i_lp,
        adv,
        log_ratio,
        config,
        norm_ctx=(w, denom, pre_veto, has_pos_w),
        anchor=anchor,
        batch_rows=int(trainer_logprobs.shape[0]),
    )
    total_loss = pg_loss
    metrics: dict[str, float] = {
        "is_masked": float(is_masked.float().mean().item()),
        "is_clipped": float(is_clipped.float().mean().item()),
        "mismatch_kl": float(_mismatch_kl(detached_lr).mean().item()),
        "mean_ratio": float(detached_lr.clamp(-10.0, 10.0).exp().mean().item()),
        **drift_out,
    }
    if config.beta > 0.0 and ref_logprobs is not None:
        per_tok_kl = _huber_k3_loss(ref_logprobs[eff_mask].to(t_lp.dtype) - t_lp)
        kl_loss = _normalize_per_token_terms(per_tok_kl, w, denom, pre_veto, has_pos_w, anchor)
        total_loss = total_loss + config.beta * kl_loss
        metrics["kl"] = float(per_tok_kl.detach().mean().item())
    return total_loss + anchor, metrics


def pack_dynamic_microbatches(
    lengths: Sequence[int], *, max_tokens_per_microbatch: int
) -> list[list[int]]:
    """Group row indices into micro-batches of at most ``max_tokens_per_microbatch`` padded tokens."""
    if (
        isinstance(max_tokens_per_microbatch, bool)
        or not isinstance(max_tokens_per_microbatch, int)
        or max_tokens_per_microbatch <= 0
    ):
        raise ValueError(
            f"max_tokens_per_microbatch must be a positive int, got {max_tokens_per_microbatch!r}"
        )
    ordered = sorted(enumerate(int(n) for n in lengths), key=lambda pair: (-pair[1], pair[0]))
    bins: list[tuple[list[int], int]] = []
    for idx, seq_len in ordered:
        best: int | None = None
        for pos, (members, longest) in enumerate(bins):
            if (len(members) + 1) * max(longest, seq_len) > max_tokens_per_microbatch:
                continue
            if best is None or (longest, len(members)) < (bins[best][1], len(bins[best][0])):
                best = pos
        if best is None:
            bins.append(([idx], seq_len))
        else:
            members, longest = bins[best]
            members.append(idx)
            bins[best] = (members, max(longest, seq_len))
    return [members for members, _ in bins]


def sync_microbatch_chunk_count(local_chunks: int, *, device: Any = None) -> int:
    """All-reduce ``MAX(local_chunks)`` across distributed ranks to prevent DDP/FSDP2 deadlocks."""
    if isinstance(local_chunks, bool) or not isinstance(local_chunks, int) or local_chunks < 0:
        raise ValueError(f"local_chunks must be a non-negative int, got {local_chunks!r}")
    import torch

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        target_device = device
        if target_device is None:
            try:
                backend = str(torch.distributed.get_backend() or "").lower()
            except RuntimeError:
                backend = ""
            target_device = (
                torch.device("cuda", torch.cuda.current_device())
                if (backend == "nccl" and torch.cuda.is_available())
                else torch.device("cpu")
            )
        count_t = torch.tensor([int(local_chunks)], dtype=torch.int64, device=target_device)
        torch.distributed.all_reduce(count_t, op=torch.distributed.ReduceOp.MAX)
        return int(count_t.item())
    return int(local_chunks)


def _collate_trajectories(
    trajectories: Sequence[Trajectory],
    *,
    pad_token_id: int,
    device: Any,
) -> dict[str, torch.Tensor]:
    """Pad variable-length stitched trajectories into TRL's GRPO batch tensor dictionary."""
    import torch

    batch_size = len(trajectories)
    if batch_size == 0:
        raise ActuatorRefusal(
            "Cannot collate an empty rollout batch: all rollouts failed or were dropped."
        )
    max_prompt = max(1, max((len(t.prompt_token_ids) for t in trajectories), default=1))
    max_comp = max(1, max((len(t.completion_token_ids) for t in trajectories), default=1))

    prompt_ids = torch.full((batch_size, max_prompt), pad_token_id, dtype=torch.long, device=device)
    prompt_mask = torch.zeros((batch_size, max_prompt), dtype=torch.long, device=device)
    comp_ids = torch.full((batch_size, max_comp), pad_token_id, dtype=torch.long, device=device)
    comp_mask = torch.zeros((batch_size, max_comp), dtype=torch.long, device=device)
    tool_mask = torch.zeros((batch_size, max_comp), dtype=torch.long, device=device)
    sampling_lps = torch.zeros((batch_size, max_comp), dtype=torch.float32, device=device)
    token_weights = torch.zeros((batch_size, max_comp), dtype=torch.float32, device=device)
    advantages = torch.zeros((batch_size,), dtype=torch.float32, device=device)

    for idx, traj in enumerate(trajectories):
        if traj.prompt_token_ids:
            prompt_ids[idx, max_prompt - len(traj.prompt_token_ids) :] = torch.tensor(
                traj.prompt_token_ids, dtype=torch.long, device=device
            )
            prompt_mask[idx, max_prompt - len(traj.prompt_token_ids) :] = 1
        if traj.completion_token_ids:
            clen = len(traj.completion_token_ids)
            comp_ids[idx, :clen] = torch.tensor(
                traj.completion_token_ids, dtype=torch.long, device=device
            )
            comp_mask[idx, :clen] = 1
            tool_mask[idx, :clen] = torch.tensor(traj.loss_mask, dtype=torch.long, device=device)
            sampling_lps[idx, :clen] = torch.tensor(
                traj.completion_logprobs, dtype=torch.float32, device=device
            )
            if traj.token_weights is not None:
                if len(traj.token_weights) != clen:
                    raise ValueError(
                        f"Trajectory token_weights length mismatch: "
                        f"token_weights={len(traj.token_weights)}, completion_token_ids={clen}"
                    )
                token_weights[idx, :clen] = torch.tensor(
                    traj.token_weights, dtype=torch.float32, device=device
                )
            else:
                token_weights[idx, :clen] = tool_mask[idx, :clen].to(torch.float32)
        advantages[idx] = float(traj.advantage) if math.isfinite(traj.advantage) else 0.0

    return {
        "prompt_ids": prompt_ids,
        "prompt_mask": prompt_mask,
        "completion_ids": comp_ids,
        "completion_mask": comp_mask,
        "tool_mask": tool_mask,
        "sampling_per_token_logps": sampling_lps,
        "token_weights": token_weights,
        "advantages": advantages,
        "num_items_in_batch": (comp_mask * tool_mask).sum().to(torch.float32).clamp(min=1.0),
    }


@contextmanager
def _reference_adapter_context(unwrapped: Any) -> Iterator[None]:
    """Use the frozen ``"reference"`` adapter when attached, else disable adapters (raw base)."""
    peft_cfgs = getattr(unwrapped, "peft_config", None)
    if (
        isinstance(peft_cfgs, Mapping)
        and "reference" in peft_cfgs
        and callable(getattr(unwrapped, "set_adapter", None))
    ):
        prev = getattr(unwrapped, "active_adapter", None)
        restore = prev if isinstance(prev, str) and prev and prev != "reference" else "default"
        unwrapped.set_adapter("reference")
        try:
            yield
        finally:
            unwrapped.set_adapter(restore)
        return
    with unwrapped.disable_adapter():
        yield


def _trim_pad_columns(
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    *comp_aligned: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    tuple[torch.Tensor | None, ...],
]:
    """Trim pure-pad leading prompt columns and trailing completion columns shared across rows."""
    if prompt_mask.size(1) > 1:
        active_p = prompt_mask.bool().any(dim=0)
        if bool(active_p.any()):
            first_p = int(active_p.nonzero(as_tuple=False)[0].item())
            if first_p > 0:
                prompt_ids = prompt_ids[:, first_p:]
                prompt_mask = prompt_mask[:, first_p:]
    kept_c = completion_mask.size(1)
    aligned = list(comp_aligned)
    if kept_c > 1:
        active_c = completion_mask.bool().any(dim=0)
        if bool(active_c.any()):
            last_c = int(active_c.nonzero(as_tuple=False)[-1].item()) + 1
            if last_c < kept_c:
                kept_c = last_c
                completion_ids = completion_ids[:, :kept_c]
                completion_mask = completion_mask[:, :kept_c]
                aligned = [t[:, :kept_c] if t is not None else None for t in aligned]
    return prompt_ids, prompt_mask, completion_ids, completion_mask, kept_c, tuple(aligned)


def _slice_subbatch(
    prepared: Mapping[str, Any],
    indices: Sequence[int],
    *,
    row_count: int,
    trim: bool = True,
) -> dict[str, Any]:
    """Slice a batch dict to ``indices`` and optionally trim padding to the chunk's local max."""
    import torch

    idx_list = [int(i) for i in indices]
    idx_cache: dict[torch.device, torch.Tensor] = {}
    sub: dict[str, Any] = {}
    for key, val in prepared.items():
        if isinstance(val, torch.Tensor) and val.ndim > 0 and val.size(0) == row_count:
            idx_t = idx_cache.setdefault(
                val.device, torch.tensor(idx_list, dtype=torch.long, device=val.device)
            )
            sub[key] = val.index_select(0, idx_t)
        elif isinstance(val, list) and len(val) == row_count:
            sub[key] = [val[i] for i in idx_list]
        else:
            sub[key] = val

    if trim and all(
        k in sub for k in ("prompt_ids", "prompt_mask", "completion_ids", "completion_mask")
    ):
        p_ids, p_mask, c_ids, c_mask, _, aligned = _trim_pad_columns(
            sub["prompt_ids"],
            sub["prompt_mask"],
            sub["completion_ids"],
            sub["completion_mask"],
            sub.get("tool_mask"),
            sub.get("sampling_per_token_logps"),
            sub.get("token_weights"),
            sub.get("ref_per_token_logps"),
        )
        sub.update(
            {
                "prompt_ids": p_ids,
                "prompt_mask": p_mask,
                "completion_ids": c_ids,
                "completion_mask": c_mask,
            }
        )
        for k, t in zip(
            ("tool_mask", "sampling_per_token_logps", "token_weights", "ref_per_token_logps"),
            aligned,
            strict=True,
        ):
            if t is not None:
                sub[k] = t
    return sub


def _make_dummy_sync_microbatch(prepared: Mapping[str, Any], *, row_count: int) -> dict[str, Any]:
    """Build a minimal 1-row zero-masked microbatch so shorter ranks match distributed chunk counts."""
    import torch

    sub = _slice_subbatch(prepared, [0], row_count=row_count, trim=False)
    p_ids = sub["prompt_ids"][:, -1:]
    c_ids = sub["completion_ids"][:, :1]
    sub["prompt_ids"] = p_ids
    sub["prompt_mask"] = torch.ones_like(p_ids, dtype=sub["prompt_mask"].dtype)
    sub["completion_ids"] = c_ids
    sub["completion_mask"] = torch.zeros_like(c_ids, dtype=sub["completion_mask"].dtype)
    if isinstance(sub.get("tool_mask"), torch.Tensor):
        sub["tool_mask"] = torch.zeros_like(c_ids, dtype=sub["tool_mask"].dtype)
    for key in ("sampling_per_token_logps", "token_weights", "ref_per_token_logps"):
        if isinstance(sub.get(key), torch.Tensor):
            sub[key] = torch.zeros((1, 1), dtype=sub[key].dtype, device=sub[key].device)
    if isinstance(sub.get("advantages"), torch.Tensor):
        sub["advantages"] = torch.zeros_like(sub["advantages"])
    sub["_is_dummy_sync_chunk"] = True
    return sub

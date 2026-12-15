"""Clean-room sample-wise trust-region stabilizer (TRSD) and annealed teacher tilting.

Apache-2.0 pure-PyTorch implementation with lazy ``torch`` imports (zero
``torch`` or ``trl`` loaded at module import time) and zero overhead when
disabled: callers only construct a subclass via the factory functions below
when ``trsd_trust_region=True``, ``skald_tilt_init > 0``, or
``skald_advantage_gate=True``.

Two complementary stabilization modes operate strictly on already-computed
student and teacher distributions (zero extra model forward passes):

1. **Logit-level trust-region projection** (``full_logits`` / ``topk_logits`` in
   ``SDFTTrainer`` and ``SDPOTrainer``): sequences whose mean divergence
   ``D_i <= epsilon`` remain bit-for-bit unmodified; sequences with
   ``D_i > epsilon`` project the teacher onto the exponential-family geodesic
   ``log_softmax((1 - lambda) * log_q + lambda * log_p)`` via vectorized
   bisection so the constrained target stays within ``epsilon``.
2. **Sample-wise divergence damping** (``sampled_token``, chunked
   ``DistillationTrainer``, and packed ``AsyncDistillationTrainer``): scales
   each sequence's (or packed segment's) distillation contribution by the
   detached weight ``min(1.0, epsilon / max(D_i, 1e-8))`` without materializing
   full ``(B, C, V)`` logits or running extra ``lm_head`` projections.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = [
    "DEFAULT_TRSD_EPSILON",
    "TRSD_DIVERGENCES",
    "apply_skald_annealed_tilt",
    "compute_distribution_divergence",
    "compute_packed_segment_damping_weights",
    "compute_sequence_damping_weights",
    "make_trsd_async_distillation_trainer_cls",
    "make_trsd_distillation_trainer_cls",
    "make_trsd_sdft_trainer_cls",
    "make_trsd_sdpo_trainer_cls",
    "project_teacher_logprobs_trsd",
    "resolve_chunked_trsd_divergence",
]

DEFAULT_TRSD_EPSILON = 0.5
TRSD_DIVERGENCES: frozenset[str] = frozenset({"reverse_kl", "forward_kl", "hellinger"})


def _validate_epsilon(epsilon: float) -> float:
    eps = float(epsilon)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"trsd_epsilon must be a positive finite float, got {epsilon!r}.")
    return eps


def _validate_divergence(divergence: str) -> str:
    div = str(divergence).strip().lower()
    if div not in TRSD_DIVERGENCES:
        raise ValueError(
            f"Unsupported trsd_divergence {divergence!r}; expected one of {sorted(TRSD_DIVERGENCES)}."
        )
    return div


def resolve_chunked_trsd_divergence(
    divergence: str,
    beta: float,
    *,
    explicit: bool = True,
) -> str:
    """Validate and resolve the active TRSD divergence for chunked ``DistillationTrainer`` / ``AsyncDistillationTrainer``.

    Both chunked trainers damp using the trainer's ``beta``-controlled generalized JSD loss
    without materializing full ``(B, C, V)`` logits. Therefore ``hellinger`` is always refused,
    explicit ``forward_kl`` with ``beta == 1.0`` or explicit ``reverse_kl`` with ``beta == 0.0``
    is refused rather than silently ignored, and the honest active label ``"jsd(beta=<beta>)"``
    is returned for telemetry/receipts.
    """
    div = _validate_divergence(divergence)
    beta_val = float(beta)
    if div == "hellinger":
        raise ValueError(
            "trsd_divergence='hellinger' is not supported on chunked on-policy distill or mopd "
            "(which damp using the trainer's beta-controlled generalized JSD loss without "
            "materializing full logits). Omit trsd_divergence or set it to match training.beta."
        )
    if explicit:
        if div == "forward_kl" and abs(beta_val - 1.0) < 1e-9:
            raise ValueError(
                "trsd_divergence='forward_kl' conflicts with training.beta=1.0 (pure reverse KL) "
                "on chunked distill/mopd. Set training.beta: 0.0 for forward KL, or set "
                "trsd_divergence: reverse_kl."
            )
        if div == "reverse_kl" and abs(beta_val - 0.0) < 1e-9:
            raise ValueError(
                "trsd_divergence='reverse_kl' conflicts with training.beta=0.0 (pure forward KL) "
                "on chunked distill/mopd. Set training.beta: 1.0 for reverse KL, or set "
                "trsd_divergence: forward_kl."
            )
    return f"jsd(beta={beta_val:g})"


def _quantile_95(values: torch.Tensor) -> float:
    import torch

    if values.numel() == 0:
        return 0.0
    if values.numel() == 1:
        return float(values.item())
    return float(torch.quantile(values.float(), 0.95).item())


def compute_distribution_divergence(
    student_logp: torch.Tensor,
    teacher_logp: torch.Tensor,
    divergence: str = "reverse_kl",
) -> torch.Tensor:
    """Compute per-position divergence in float32 from normalized log-probabilities.

    Supports:
    - ``"reverse_kl"``: ``KL(student || teacher)``
    - ``"forward_kl"``: ``KL(teacher || student)``
    - ``"hellinger"``: squared Hellinger distance
      ``1 - sum(exp(0.5 * (log_p + log_q)))`` computed in log-space and clamped to ``[0, 1]``.
    """
    import torch
    import torch.nn.functional as F

    div = _validate_divergence(divergence)
    q = student_logp.float()
    p = teacher_logp.float()
    if div == "reverse_kl":
        out = F.kl_div(p, q, log_target=True, reduction="none").sum(dim=-1)
    elif div == "forward_kl":
        out = F.kl_div(q, p, log_target=True, reduction="none").sum(dim=-1)
    else:
        # Squared Hellinger distance in log-space via logsumexp of Bhattacharyya log-terms.
        log_bc = torch.logsumexp(0.5 * (p + q), dim=-1)
        bc = torch.exp(log_bc.clamp(max=0.0)).clamp(0.0, 1.0)
        out = (1.0 - bc).clamp(0.0, 1.0)
    return torch.nan_to_num(out, nan=0.0, posinf=1e6, neginf=0.0).clamp_min(0.0)


def project_teacher_logprobs_trsd(
    student_logp: torch.Tensor,
    teacher_logp: torch.Tensor,
    mask: torch.Tensor,
    *,
    epsilon: float,
    divergence: str = "reverse_kl",
    steps: int = 10,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Project teacher log-probabilities per sequence into the ``epsilon`` trust region.

    Sequences with mean divergence ``D_i <= epsilon`` remain 100% unmodified
    (``lambda_i = 1.0``). Sequences with ``D_i > epsilon`` solve for
    ``lambda_i in (0, 1)`` along the exponential geodesic
    ``log_softmax((1 - lambda) * log_q + lambda * log_p)`` using vectorized
    bisection (default 10 steps, resolution ``< 1e-3``) with a monotonic
    feasibility fallback.
    """
    import torch
    import torch.nn.functional as F

    eps = _validate_epsilon(epsilon)
    div = _validate_divergence(divergence)
    n_steps = max(1, int(steps))

    with torch.no_grad():
        q = student_logp.detach().float()
        p = teacher_logp.detach().float()
        m = mask.to(device=q.device, dtype=torch.float32)

        raw_tok_div = compute_distribution_divergence(q, p, divergence=div)
        tok_counts = m.sum(dim=-1)
        has_tokens = tok_counts > 0
        seq_div = (raw_tok_div * m).sum(dim=-1) / tok_counts.clamp(min=1.0)

        valid_divs = seq_div[has_tokens]
        p95 = _quantile_95(valid_divs)
        active = has_tokens & (seq_div > eps)

        if not bool(active.any().item()):
            telemetry = {
                "trsd/active_frac": 0.0,
                "trsd/mean_scale": 1.0,
                "trsd/raw_divergence_p95": p95,
            }
            return teacher_logp.detach(), telemetry

        idx = active.nonzero(as_tuple=False).squeeze(-1)
        q_act = q[idx]
        p_act = p[idx]
        m_act = m[idx]
        cnt_act = tok_counts[idx].clamp(min=1.0)

        lo = torch.zeros(idx.numel(), device=q.device, dtype=torch.float32)
        hi = torch.ones(idx.numel(), device=q.device, dtype=torch.float32)
        for _ in range(n_steps):
            mid = 0.5 * (lo + hi)
            lam_3d = mid.view(-1, 1, 1)
            cand_logp = F.log_softmax((1.0 - lam_3d) * q_act + lam_3d * p_act, dim=-1)
            cand_div = (
                compute_distribution_divergence(q_act, cand_logp, divergence=div) * m_act
            ).sum(dim=-1) / cnt_act
            exceeds = cand_div > eps
            hi = torch.where(exceeds, mid, hi)
            lo = torch.where(exceeds, lo, mid)

        lam_act = lo
        lam_3d = lam_act.view(-1, 1, 1)
        proj_act = F.log_softmax((1.0 - lam_3d) * q_act + lam_3d * p_act, dim=-1)

        # Monotonic safety fallback if floating-point rounding leaves any active row above epsilon.
        for _ in range(4):
            check_div = (
                compute_distribution_divergence(q_act, proj_act, divergence=div) * m_act
            ).sum(dim=-1) / cnt_act
            still_over = check_div > eps * 1.005
            if not bool(still_over.any().item()):
                break
            lam_act = torch.where(still_over, lam_act * 0.5, lam_act)
            lam_3d = lam_act.view(-1, 1, 1)
            proj_act = F.log_softmax((1.0 - lam_3d) * q_act + lam_3d * p_act, dim=-1)

        out = teacher_logp.detach().clone()
        out[idx] = proj_act.to(dtype=teacher_logp.dtype)

        scales = torch.ones_like(seq_div)
        scales[idx] = lam_act
        valid_count = int(has_tokens.sum().item())
        active_frac = float(active.sum().item()) / float(max(1, valid_count))
        mean_scale = float(scales[has_tokens].mean().item()) if valid_count > 0 else 1.0
        telemetry = {
            "trsd/active_frac": active_frac,
            "trsd/mean_scale": mean_scale,
            "trsd/raw_divergence_p95": p95,
        }
        return out, telemetry


def compute_sequence_damping_weights(
    per_token_div: torch.Tensor,
    mask: torch.Tensor,
    *,
    epsilon: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute detached per-sequence trust-region damping weights ``min(1, eps / D_i)``."""
    import torch

    eps = _validate_epsilon(epsilon)
    with torch.no_grad():
        div = torch.nan_to_num(per_token_div.detach().float(), nan=0.0, posinf=1e6, neginf=0.0).clamp_min(0.0)
        m = mask.to(device=div.device, dtype=torch.float32)
        counts = m.sum(dim=-1)
        has_tokens = counts > 0
        seq_div = (div * m).sum(dim=-1) / counts.clamp(min=1.0)

        active = has_tokens & (seq_div > eps)
        damped = (eps / seq_div.clamp(min=1e-8)).clamp(max=1.0)
        weights = torch.where(active, damped, torch.ones_like(seq_div))

        valid_divs = seq_div[has_tokens]
        valid_count = int(has_tokens.sum().item())
        telemetry = {
            "trsd/active_frac": float(active.sum().item()) / float(max(1, valid_count)),
            "trsd/mean_scale": float(weights[has_tokens].mean().item()) if valid_count > 0 else 1.0,
            "trsd/raw_divergence_p95": _quantile_95(valid_divs),
        }
        return weights.detach(), telemetry


def compute_packed_segment_damping_weights(
    per_token_div: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    epsilon: float,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute detached per-token trust-region weights respecting packed ``position_ids`` segments.

    Accepts either:
    - Full-row ``position_ids`` + boolean ``mask`` alongside compacted
      ``per_token_div`` of length ``mask.sum()`` (the ``AsyncDistillationTrainer``
      layout), or
    - Aligned 1D ``per_token_div`` and ``position_ids`` (with optional ``mask``).
    """
    import torch

    eps = _validate_epsilon(epsilon)
    with torch.no_grad():
        div = torch.nan_to_num(per_token_div.detach().float().reshape(-1), nan=0.0, posinf=1e6, neginf=0.0).clamp_min(0.0)
        n_tok = div.numel()
        if n_tok == 0:
            return (
                div.new_ones((0,), dtype=torch.float32),
                {"trsd/active_frac": 0.0, "trsd/mean_scale": 1.0, "trsd/raw_divergence_p95": 0.0},
            )

        pos = position_ids.reshape(-1).to(device=div.device)
        if pos.numel() == 0:
            return (
                div.new_ones((n_tok,), dtype=torch.float32),
                {"trsd/active_frac": 0.0, "trsd/mean_scale": 1.0, "trsd/raw_divergence_p95": 0.0},
            )

        # Segment boundary whenever position_ids resets (or at index 0).
        starts = torch.zeros(pos.numel(), device=div.device, dtype=torch.bool)
        starts[0] = True
        if pos.numel() > 1:
            starts[1:] = pos[1:] <= pos[:-1]
        full_seg_ids = torch.cumsum(starts.long(), dim=0) - 1

        if mask is not None:
            mask_flat = mask.reshape(-1).to(device=div.device)
            mask_bool = mask_flat.bool()
            if pos.numel() == mask_bool.numel() and n_tok == int(mask_bool.sum().item()):
                seg_ids = full_seg_ids[mask_bool]
                valid_f = torch.ones(n_tok, device=div.device, dtype=torch.float32)
            elif mask_bool.numel() == n_tok and pos.numel() == n_tok:
                seg_ids = full_seg_ids
                valid_f = mask_bool.float()
            else:
                raise ValueError(
                    f"Incompatible shapes for packed TRSD damping: per_token_div={n_tok}, "
                    f"position_ids={pos.numel()}, mask={mask_bool.numel()}."
                )
        else:
            if pos.numel() != n_tok:
                raise ValueError(
                    f"position_ids length ({pos.numel()}) must match per_token_div ({n_tok}) when mask is None."
                )
            seg_ids = full_seg_ids
            valid_f = torch.ones(n_tok, device=div.device, dtype=torch.float32)

        num_segs = int(seg_ids.max().item()) + 1
        seg_sums = torch.zeros(num_segs, device=div.device, dtype=torch.float32)
        seg_counts = torch.zeros(num_segs, device=div.device, dtype=torch.float32)
        seg_sums.scatter_add_(0, seg_ids, div * valid_f)
        seg_counts.scatter_add_(0, seg_ids, valid_f)

        has_tokens = seg_counts > 0
        seg_div = seg_sums / seg_counts.clamp(min=1.0)
        active = has_tokens & (seg_div > eps)
        damped = (eps / seg_div.clamp(min=1e-8)).clamp(max=1.0)
        seg_weights = torch.where(active, damped, torch.ones_like(seg_div))

        token_weights = seg_weights[seg_ids]
        valid_divs = seg_div[has_tokens]
        valid_seg_count = int(has_tokens.sum().item())
        telemetry = {
            "trsd/active_frac": float(active.sum().item()) / float(max(1, valid_seg_count)),
            "trsd/mean_scale": float(seg_weights[has_tokens].mean().item()) if valid_seg_count > 0 else 1.0,
            "trsd/raw_divergence_p95": _quantile_95(valid_divs),
        }
        return token_weights.detach(), telemetry


def apply_skald_annealed_tilt(
    student_logp: torch.Tensor,
    teacher_logp: torch.Tensor,
    *,
    tilt_init: float,
    global_step: int,
    max_steps: int,
) -> tuple[torch.Tensor, float]:
    """Annealed exponential teacher tilt ``log_softmax(log_p + gamma(t) * log_q.detach())``.

    With ``gamma(t) = gamma_0 * max(0, 1 - t / max(1, T))``, recovers the exact
    unmodified teacher target monotonically at ``t >= T``.
    """
    import torch.nn.functional as F

    gamma0 = float(tilt_init)
    if gamma0 <= 0.0:
        return teacher_logp, 0.0
    denom = float(max(1, int(max_steps)))
    progress = max(0.0, min(1.0, float(max(0, int(global_step))) / denom))
    gamma = gamma0 * max(0.0, 1.0 - progress)
    if gamma <= 0.0:
        return teacher_logp, 0.0
    tilted = F.log_softmax(
        teacher_logp.float() + gamma * student_logp.detach().float(), dim=-1
    ).to(dtype=teacher_logp.dtype)
    return tilted, float(gamma)


def _record_metrics(trainer: Any, mode: str, metrics: Mapping[str, float]) -> None:
    sink = getattr(trainer, "_metrics", None)
    if not isinstance(sink, dict):
        return
    bucket = sink.setdefault(mode, defaultdict(list))
    for key, val in metrics.items():
        fval = float(val)
        if math.isfinite(fval):
            bucket[key].append(fval)


def _sampled_token_nonneg_divergence(
    student_logps: torch.Tensor,
    teacher_logps: torch.Tensor,
    divergence: str,
) -> torch.Tensor:
    """Non-negative unbiased per-token KL estimator (k3) for sampled-token TRSD damping."""
    import torch

    div = _validate_divergence(divergence)
    if div == "hellinger":
        raise ValueError(
            "trsd_divergence='hellinger' requires full_logits or topk_logits; "
            "sampled_token mode does not expose full/top-k support."
        )
    diff = (student_logps - teacher_logps).detach().float()
    if div == "forward_kl":
        diff = -diff
    clamped = diff.clamp(min=-20.0, max=20.0)
    return (torch.expm1(-clamped) + clamped).clamp_min(0.0)


def _self_distillation_trsd_loss(
    trainer: Any,
    model: Any,
    inputs: Mapping[str, Any],
    distillation_logits: Any,
    *,
    loss_utils: Any,
) -> torch.Tensor:
    """Shared TRSD + SKALD tilt self-distillation loss for ``SDFTTrainer`` & ``SDPOTrainer``."""
    import torch
    import torch.nn.functional as F
    from trl.trainer.utils import selective_log_softmax

    args = trainer.args
    mode_name = args.distillation_mode
    mask = distillation_logits.loss_mask
    mode = "train" if model.training else "eval"

    trsd_on = bool(getattr(trainer, "_trsd_enabled", False))
    trsd_eps = float(getattr(trainer, "_trsd_epsilon", DEFAULT_TRSD_EPSILON))
    trsd_div = str(getattr(trainer, "_trsd_divergence", "reverse_kl"))
    trsd_steps = int(getattr(trainer, "_trsd_steps", 10))
    tilt_init = float(getattr(trainer, "_skald_tilt_init", 0.0))

    global_step = int(getattr(getattr(trainer, "state", None), "global_step", 0) or 0)
    max_steps = int(
        getattr(getattr(trainer, "state", None), "max_steps", 0)
        or getattr(args, "max_steps", 0)
        or 1
    )

    if mode_name == "sampled_token" and trsd_on and trsd_div == "hellinger":
        raise ValueError(
            "trsd_divergence='hellinger' is unsupported with distillation_mode='sampled_token'; "
            "use trsd_divergence='reverse_kl' or switch distillation_mode to 'topk_logits' or 'full_logits'."
        )
    if mode_name == "sampled_token" and tilt_init > 0.0:
        raise ValueError(
            "skald_tilt_init > 0.0 is unsupported with distillation_mode='sampled_token' "
            "(tilting requires token distribution logits); set distillation_mode to 'topk_logits' "
            "or 'full_logits', or set skald_tilt_init=0.0."
        )

    telemetry: dict[str, float] = {}
    seq_damping_weights: torch.Tensor | None = None

    if mode_name == "topk_logits":
        if args.distillation_topk is None:
            raise ValueError("`distillation_mode='topk_logits'` requires `distillation_topk` to be set.")
        student_logits = distillation_logits.student_logits
        teacher_logits = distillation_logits.teacher_logits
        student_lse = torch.logsumexp(student_logits, dim=-1, keepdim=True)
        topk_student_logits, topk_indices = torch.topk(student_logits, k=args.distillation_topk, dim=-1)
        topk_student_logp = topk_student_logits - student_lse

        teacher_lse = torch.logsumexp(teacher_logits, dim=-1, keepdim=True)
        topk_teacher_logits = torch.gather(teacher_logits, dim=-1, index=topk_indices)
        topk_teacher_logp = topk_teacher_logits - teacher_lse

        if args.distillation_add_tail:
            topk_student_logp = loss_utils.add_tail_bucket(topk_student_logp)
            topk_teacher_logp = loss_utils.add_tail_bucket(topk_teacher_logp)
        else:
            topk_student_logp = topk_student_logp - torch.logsumexp(topk_student_logp, dim=-1, keepdim=True)
            topk_teacher_logp = topk_teacher_logp - torch.logsumexp(topk_teacher_logp, dim=-1, keepdim=True)

        if tilt_init > 0.0:
            topk_teacher_logp, gamma = apply_skald_annealed_tilt(
                topk_student_logp,
                topk_teacher_logp,
                tilt_init=tilt_init,
                global_step=global_step,
                max_steps=max_steps,
            )
            telemetry["skald/tilt_gamma"] = gamma
        if trsd_on:
            topk_teacher_logp, trsd_stats = project_teacher_logprobs_trsd(
                topk_student_logp,
                topk_teacher_logp,
                mask,
                epsilon=trsd_eps,
                divergence=trsd_div,
                steps=trsd_steps,
            )
            telemetry.update(trsd_stats)
        per_token_loss = loss_utils.compute_divergence(
            topk_student_logp, topk_teacher_logp, args.distillation_alpha
        )
    elif mode_name == "full_logits":
        student_logp = F.log_softmax(distillation_logits.student_logits, dim=-1)
        teacher_logp = F.log_softmax(distillation_logits.teacher_logits, dim=-1)
        if tilt_init > 0.0:
            teacher_logp, gamma = apply_skald_annealed_tilt(
                student_logp,
                teacher_logp,
                tilt_init=tilt_init,
                global_step=global_step,
                max_steps=max_steps,
            )
            telemetry["skald/tilt_gamma"] = gamma
        if trsd_on:
            teacher_logp, trsd_stats = project_teacher_logprobs_trsd(
                student_logp,
                teacher_logp,
                mask,
                epsilon=trsd_eps,
                divergence=trsd_div,
                steps=trsd_steps,
            )
            telemetry.update(trsd_stats)
        per_token_loss = loss_utils.compute_divergence(
            student_logp, teacher_logp, args.distillation_alpha
        )
    elif mode_name == "sampled_token":
        if args.distillation_alpha != 1.0:
            raise ValueError(
                "Only reverse KL (alpha=1.0) is supported when distillation_mode='sampled_token', "
                f"got distillation_alpha={args.distillation_alpha}."
            )
        student_per_token_logps = selective_log_softmax(
            distillation_logits.student_logits, distillation_logits.completion_ids
        )
        teacher_per_token_logps = selective_log_softmax(
            distillation_logits.teacher_logits, distillation_logits.completion_ids
        )
        log_ratio = student_per_token_logps - teacher_per_token_logps
        per_token_loss = log_ratio.detach() * student_per_token_logps
        if trsd_on:
            tok_div = _sampled_token_nonneg_divergence(
                student_per_token_logps, teacher_per_token_logps, trsd_div
            )
            seq_damping_weights, trsd_stats = compute_sequence_damping_weights(
                tok_div, mask, epsilon=trsd_eps
            )
            telemetry.update(trsd_stats)
    else:
        raise ValueError(
            "distillation_mode must be one of: 'sampled_token', 'full_logits', 'topk_logits', "
            f"got {mode_name!r}"
        )

    old_per_token_logps = inputs.get("old_per_token_logps")
    if args.distillation_is_clip is not None and old_per_token_logps is not None:
        student_per_token_logps = selective_log_softmax(
            distillation_logits.student_logits,
            distillation_logits.completion_ids,
        )
        per_token_loss = loss_utils.apply_importance_sampling_clipping(
            per_token_loss,
            student_per_token_logps,
            old_per_token_logps,
            args.distillation_is_clip,
        )

    seq_loss = (per_token_loss * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
    if seq_damping_weights is not None:
        seq_loss = seq_loss * seq_damping_weights.to(dtype=seq_loss.dtype, device=seq_loss.device)
    loss = seq_loss.mean()

    def _global_masked_mean(x: torch.Tensor) -> float:
        local_sum = (x * mask).sum().float()
        local_count = mask.sum().float()
        totals = trainer.accelerator.reduce(torch.stack([local_sum, local_count]), reduction="sum")
        return float((totals[0] / totals[1].clamp(min=1.0)).item())

    trainer._log_self_distillation_metric(mode, _global_masked_mean(per_token_loss))
    if telemetry:
        _record_metrics(trainer, mode, telemetry)
    return loss


def _server_distillation_trsd_loss(
    trainer: Any,
    model: Any,
    inputs: Mapping[str, Any],
    *,
    loss_utils: Any,
    is_sdpo: bool,
) -> torch.Tensor:
    """Server-teacher TRSD + SKALD tilt path for ``SDFTTrainer`` and ``SDPOTrainer``."""
    import torch
    from trl.trainer.utils import selective_log_softmax

    args = trainer.args
    if trainer.state.global_step != trainer._last_loaded_step:
        trainer.vllm_generation.sync_weights()
        trainer.accelerator.wait_for_everyone()
        trainer._last_loaded_step = trainer.state.global_step

    completion_ids = inputs["completion_ids"]
    completion_mask = inputs["completion_mask"]
    logits_to_keep = completion_ids.size(1)

    if is_sdpo:
        self_distillation_mask = inputs.get("self_distillation_mask")
        loss_mask = (
            completion_mask
            if self_distillation_mask is None
            else completion_mask * self_distillation_mask.unsqueeze(1)
        )
    else:
        loss_mask = completion_mask
        if trainer.num_loss_tokens_to_skip > 0:
            token_positions = torch.arange(
                completion_mask.size(1), device=completion_mask.device
            ).unsqueeze(0)
            loss_mask = completion_mask * (token_positions >= trainer.num_loss_tokens_to_skip).long()

    student_input_ids = torch.cat([inputs["prompt_ids"], completion_ids], dim=1)
    student_attention_mask = torch.cat([inputs["prompt_mask"], completion_mask], dim=1)
    student_logits = trainer._forward_logits(
        model=model,
        input_ids=student_input_ids,
        attention_mask=student_attention_mask,
        logits_to_keep=logits_to_keep,
    )

    mode = "train" if model.training else "eval"
    teacher = trainer._get_teacher_token_logprobs_from_server(inputs, logits_to_keep)
    required = loss_mask.bool()
    student_per_token_logps = selective_log_softmax(student_logits, completion_ids)

    teacher_per_token_logps = teacher["actual_logprobs"]
    if (required & ~torch.isfinite(teacher_per_token_logps)).any():
        raise ValueError("Teacher server returned no logprob for a required completion token.")
    teacher_per_token_logps = torch.where(
        required, teacher_per_token_logps, torch.zeros_like(teacher_per_token_logps)
    )

    def _global_masked_mean(x: torch.Tensor) -> float:
        local_sum = (x * loss_mask).sum().float()
        local_count = loss_mask.sum().float()
        totals = trainer.accelerator.reduce(torch.stack([local_sum, local_count]), reduction="sum")
        return float((totals[0] / totals[1].clamp(min=1.0)).item())

    abs_diff = (student_per_token_logps.detach() - teacher_per_token_logps).abs()
    trainer._metrics[mode]["self_distillation/server_logprob_abs_diff"].append(
        _global_masked_mean(abs_diff)
    )

    trsd_on = bool(getattr(trainer, "_trsd_enabled", False))
    trsd_eps = float(getattr(trainer, "_trsd_epsilon", DEFAULT_TRSD_EPSILON))
    trsd_div = str(getattr(trainer, "_trsd_divergence", "reverse_kl"))
    trsd_steps = int(getattr(trainer, "_trsd_steps", 10))
    tilt_init = float(getattr(trainer, "_skald_tilt_init", 0.0))
    global_step = int(getattr(getattr(trainer, "state", None), "global_step", 0) or 0)
    max_steps = int(
        getattr(getattr(trainer, "state", None), "max_steps", 0)
        or getattr(args, "max_steps", 0)
        or 1
    )

    telemetry: dict[str, float] = {}
    seq_damping_weights: torch.Tensor | None = None

    if args.distillation_mode == "sampled_token":
        if trsd_on and trsd_div == "hellinger":
            raise ValueError(
                "trsd_divergence='hellinger' is unsupported with distillation_mode='sampled_token'; "
                "use trsd_divergence='reverse_kl' or switch distillation_mode to 'topk_logits' or 'full_logits'."
            )
        if tilt_init > 0.0:
            raise ValueError(
                "skald_tilt_init > 0.0 is unsupported with distillation_mode='sampled_token'; "
                "set distillation_mode to 'topk_logits' or 'full_logits', or set skald_tilt_init=0.0."
            )
        per_token_loss = (
            student_per_token_logps - teacher_per_token_logps
        ).detach() * student_per_token_logps
        if trsd_on:
            tok_div = _sampled_token_nonneg_divergence(
                student_per_token_logps, teacher_per_token_logps, trsd_div
            )
            seq_damping_weights, trsd_stats = compute_sequence_damping_weights(
                tok_div, loss_mask, epsilon=trsd_eps
            )
            telemetry.update(trsd_stats)
    else:
        teacher_topk_logps = teacher["topk_logprobs"]
        teacher_topk_ids = teacher["topk_token_ids"]
        keep = required.unsqueeze(-1)
        student_topk_logps = torch.gather(
            torch.log_softmax(student_logits, dim=-1), dim=-1, index=teacher_topk_ids
        )
        student_topk_logps = torch.where(keep, student_topk_logps, torch.zeros_like(student_topk_logps))
        teacher_topk_logps = torch.where(keep, teacher_topk_logps, torch.zeros_like(teacher_topk_logps))
        if args.distillation_add_tail:
            student_topk_logps = loss_utils.add_tail_bucket(student_topk_logps)
            teacher_topk_logps = loss_utils.add_tail_bucket(teacher_topk_logps)
        else:
            student_topk_logps = student_topk_logps - torch.logsumexp(
                student_topk_logps, dim=-1, keepdim=True
            )
            teacher_topk_logps = teacher_topk_logps - torch.logsumexp(
                teacher_topk_logps, dim=-1, keepdim=True
            )
        if tilt_init > 0.0:
            teacher_topk_logps, gamma = apply_skald_annealed_tilt(
                student_topk_logps,
                teacher_topk_logps,
                tilt_init=tilt_init,
                global_step=global_step,
                max_steps=max_steps,
            )
            telemetry["skald/tilt_gamma"] = gamma
        if trsd_on:
            teacher_topk_logps, trsd_stats = project_teacher_logprobs_trsd(
                student_topk_logps,
                teacher_topk_logps,
                loss_mask,
                epsilon=trsd_eps,
                divergence=trsd_div,
                steps=trsd_steps,
            )
            telemetry.update(trsd_stats)
        per_token_loss = loss_utils.compute_divergence(
            student_topk_logps, teacher_topk_logps, args.distillation_alpha
        )

    old_per_token_logps = inputs.get("old_per_token_logps")
    if args.distillation_is_clip is not None and old_per_token_logps is not None:
        per_token_loss = loss_utils.apply_importance_sampling_clipping(
            per_token_loss, student_per_token_logps, old_per_token_logps, args.distillation_is_clip
        )

    seq_loss = (per_token_loss * loss_mask).sum(-1) / loss_mask.sum(-1).clamp(min=1.0)
    if seq_damping_weights is not None:
        seq_loss = seq_loss * seq_damping_weights.to(dtype=seq_loss.dtype, device=seq_loss.device)
    loss = seq_loss.mean()
    trainer._log_self_distillation_metric(mode, _global_masked_mean(per_token_loss))
    if telemetry:
        _record_metrics(trainer, mode, telemetry)
    return loss


def make_trsd_sdft_trainer_cls(base_cls: type) -> type:
    """Build a lightweight ``SDFTTrainer`` subclass adding TRSD and/or SKALD annealed tilt."""

    class TRSDSDFTTrainer(base_cls):  # type: ignore[misc,valid-type]
        def __init__(
            self,
            *args: Any,
            trsd_enabled: bool = False,
            trsd_epsilon: float = DEFAULT_TRSD_EPSILON,
            trsd_divergence: str = "reverse_kl",
            trsd_steps: int = 10,
            skald_tilt_init: float = 0.0,
            **kwargs: Any,
        ) -> None:
            self._trsd_enabled = bool(trsd_enabled)
            self._trsd_epsilon = _validate_epsilon(trsd_epsilon)
            self._trsd_divergence = _validate_divergence(trsd_divergence)
            self._trsd_steps = max(1, int(trsd_steps))
            self._skald_tilt_init = max(0.0, float(skald_tilt_init))
            super().__init__(*args, **kwargs)

        def _compute_self_distillation_loss(
            self, model: Any, inputs: Any, distillation_logits: Any
        ) -> Any:
            from trl.experimental.sdft import loss_utils

            return _self_distillation_trsd_loss(
                self, model, inputs, distillation_logits, loss_utils=loss_utils
            )

        def _compute_server_distillation_loss(self, model: Any, inputs: Any) -> Any:
            from trl.experimental.sdft import loss_utils

            return _server_distillation_trsd_loss(
                self, model, inputs, loss_utils=loss_utils, is_sdpo=False
            )

    TRSDSDFTTrainer.__name__ = f"TRSD{base_cls.__name__}"
    return TRSDSDFTTrainer


def make_trsd_sdpo_trainer_cls(base_cls: type) -> type:
    """Build a lightweight ``SDPOTrainer`` subclass adding TRSD, SKALD tilt, and advantage gating.

    Scales strictly ``distillation_loss`` (never ``policy_loss`` when
    ``distillation_weight < 1.0``). When ``skald_advantage_gate=True``, gates
    ``self_distillation_mask`` strictly to prompt groups with positive empirical
    advantage (``max_group(A) > 0``) and logs ``skald/advantage_gate_active_frac``.
    """

    class TRSDSDPOTrainer(base_cls):  # type: ignore[misc,valid-type]
        def __init__(
            self,
            *args: Any,
            trsd_enabled: bool = False,
            trsd_epsilon: float = DEFAULT_TRSD_EPSILON,
            trsd_divergence: str = "reverse_kl",
            trsd_steps: int = 10,
            skald_tilt_init: float = 0.0,
            skald_advantage_gate: bool = False,
            **kwargs: Any,
        ) -> None:
            self._trsd_enabled = bool(trsd_enabled)
            self._trsd_epsilon = _validate_epsilon(trsd_epsilon)
            self._trsd_divergence = _validate_divergence(trsd_divergence)
            self._trsd_steps = max(1, int(trsd_steps))
            self._skald_tilt_init = max(0.0, float(skald_tilt_init))
            self._skald_advantage_gate = bool(skald_advantage_gate)
            super().__init__(*args, **kwargs)

        def _prepare_training_batch(self, inputs: Any) -> Any:
            batch = super()._prepare_training_batch(inputs)
            if not self._skald_advantage_gate:
                return batch
            advantages = batch.get("advantages")
            sd_mask = batch.get("self_distillation_mask")
            if advantages is None or sd_mask is None:
                return batch

            mode = "train" if self.model.training else "eval"
            num_gen = int(self.num_generations if mode == "train" else self.num_generations_eval)
            local_bs = int(advantages.shape[0])
            all_adv = self.accelerator.gather(advantages)
            if num_gen > 1 and all_adv.numel() % num_gen == 0:
                prompt_positive = (
                    all_adv.view(-1, num_gen).max(dim=1).values > 0.0
                ).repeat_interleave(num_gen)
            else:
                prompt_positive = all_adv > 0.0
            proc_start = int(self.accelerator.process_index) * local_bs
            local_gate = prompt_positive[proc_start : proc_start + local_bs].to(
                device=sd_mask.device, dtype=sd_mask.dtype
            )
            batch["self_distillation_mask"] = sd_mask * local_gate
            _record_metrics(
                self,
                mode,
                {"skald/advantage_gate_active_frac": float(prompt_positive.float().mean().item())},
            )
            return batch

        def _compute_self_distillation_loss(
            self, model: Any, inputs: Any, distillation_logits: Any
        ) -> Any:
            from trl.experimental.sdpo import loss_utils

            return _self_distillation_trsd_loss(
                self, model, inputs, distillation_logits, loss_utils=loss_utils
            )

        def _compute_server_distillation_loss(self, model: Any, inputs: Any) -> Any:
            from trl.experimental.sdpo import loss_utils

            return _server_distillation_trsd_loss(
                self, model, inputs, loss_utils=loss_utils, is_sdpo=True
            )

    TRSDSDPOTrainer.__name__ = f"TRSD{base_cls.__name__}"
    return TRSDSDPOTrainer


def _chunked_divergence_loss_trsd(
    student_hidden_states: torch.Tensor,
    teacher_hidden_states: torch.Tensor,
    student_lm_head_weight: torch.Tensor,
    teacher_lm_head_weight: torch.Tensor,
    completion_mask: torch.Tensor,
    beta: float,
    *,
    epsilon: float,
    num_items_in_batch: Any = None,
    student_lm_head_bias: torch.Tensor | None = None,
    teacher_lm_head_bias: torch.Tensor | None = None,
    student_logit_scale: float = 1.0,
    teacher_logit_scale: float = 1.0,
    student_final_logit_softcapping: float | None = None,
    teacher_final_logit_softcapping: float | None = None,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Chunked generalized JSD with sequence-wise TRSD damping and zero ``(B, C, V)`` logits."""
    import torch
    from trl.kernels.chunked_divergence import ChunkedDivergenceFunction
    from trl.kernels.chunked_logprob import _use_triton

    if isinstance(student_lm_head_weight, torch.distributed.tensor.DTensor):
        student_lm_head_weight = student_lm_head_weight.full_tensor().to(student_hidden_states.dtype)
        if student_lm_head_bias is not None:
            student_lm_head_bias = student_lm_head_bias.full_tensor()
    if isinstance(teacher_lm_head_weight, torch.distributed.tensor.DTensor):
        teacher_lm_head_weight = teacher_lm_head_weight.full_tensor().to(teacher_hidden_states.dtype)
        if teacher_lm_head_bias is not None:
            teacher_lm_head_bias = teacher_lm_head_bias.full_tensor()

    valid = completion_mask.reshape(-1) != 0
    n_valid_tensor = valid.sum()
    h_s = student_hidden_states.reshape(-1, student_hidden_states.size(-1))
    h_t = teacher_hidden_states.reshape(-1, teacher_hidden_states.size(-1))
    compact = _use_triton(student_hidden_states.device)
    if compact:
        h_s, h_t = h_s[valid], h_t[valid]

    per_token_divergence, per_token_entropy = ChunkedDivergenceFunction.apply(
        h_s,
        student_lm_head_weight,
        student_lm_head_bias,
        h_t,
        teacher_lm_head_weight,
        teacher_lm_head_bias,
        beta,
        temperature,
        student_logit_scale,
        student_final_logit_softcapping,
        teacher_logit_scale,
        teacher_final_logit_softcapping,
    )

    if not compact:
        per_token_divergence = per_token_divergence.masked_fill(~valid, 0)
        per_token_entropy = per_token_entropy.masked_fill(~valid, 0)
        div_2d = per_token_divergence.detach().reshape_as(completion_mask)
    else:
        div_flat = torch.zeros(
            valid.numel(), device=per_token_divergence.device, dtype=torch.float32
        )
        div_flat[valid] = per_token_divergence.detach().float()
        div_2d = div_flat.reshape_as(completion_mask)

    seq_weights, telemetry = compute_sequence_damping_weights(
        div_2d, completion_mask, epsilon=epsilon
    )
    tok_weights_2d = seq_weights.unsqueeze(1).expand_as(completion_mask)
    tok_weights = tok_weights_2d.reshape(-1)[valid] if compact else tok_weights_2d.reshape(-1)
    loss = (per_token_divergence * tok_weights.to(dtype=per_token_divergence.dtype)).sum()
    entropy_sum = per_token_entropy.sum()

    if num_items_in_batch is None:
        loss = loss / n_valid_tensor.clamp(min=1)
    else:
        if isinstance(num_items_in_batch, torch.Tensor):
            num_items_in_batch = num_items_in_batch.to(loss.device)
        loss = loss / num_items_in_batch
    return loss, entropy_sum, n_valid_tensor, telemetry


def make_trsd_distillation_trainer_cls(base_cls: type) -> type:
    """Build a ``DistillationTrainer`` subclass applying chunked TRSD damping without full logits."""

    class TRSDDistillationTrainer(base_cls):  # type: ignore[misc,valid-type]
        def __init__(
            self,
            *args: Any,
            trsd_enabled: bool = True,
            trsd_epsilon: float = DEFAULT_TRSD_EPSILON,
            trsd_divergence: str = "reverse_kl",
            trsd_divergence_explicit: bool = False,
            **kwargs: Any,
        ) -> None:
            self._trsd_enabled = bool(trsd_enabled)
            self._trsd_epsilon = _validate_epsilon(trsd_epsilon)
            _validate_divergence(trsd_divergence)
            self._last_trsd_telemetry: dict[str, float] = {}
            super().__init__(*args, **kwargs)
            eff_beta = float(getattr(getattr(self, "args", None), "beta", 1.0))
            self._trsd_divergence = resolve_chunked_trsd_divergence(
                trsd_divergence,
                eff_beta,
                explicit=bool(trsd_divergence_explicit),
            )

        def compute_loss(
            self,
            model: Any,
            inputs: Any,
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            self._last_trsd_telemetry = {}
            out = super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )
            if self._last_trsd_telemetry:
                mode = "train" if self.model.training else "eval"
                _record_metrics(self, mode, self._last_trsd_telemetry)
            return out

        def _compute_loss(self, unwrapped_student: Any, inputs: Any, num_items_in_batch: Any) -> Any:
            import torch

            if not self._trsd_enabled:
                return super()._compute_loss(unwrapped_student, inputs, num_items_in_batch)

            input_ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], dim=1)
            attention_mask = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], dim=1)
            completion_mask = inputs["completion_mask"]
            loss_mask = (
                completion_mask if "tool_mask" not in inputs else completion_mask * inputs["tool_mask"]
            )
            logits_to_keep = inputs["completion_ids"].size(1)

            multimodal_keys = (
                "pixel_values",
                "image_grid_thw",
                "pixel_attention_mask",
                "spatial_shapes",
                "image_sizes",
                "token_type_ids",
                "mm_token_type_ids",
                "image_position_ids",
            )
            multimodal_inputs = {k: inputs[k] for k in multimodal_keys if k in inputs}
            student_hidden_states = self._get_last_hidden_state(
                unwrapped_student, input_ids, attention_mask, logits_to_keep, **multimodal_inputs
            )
            student_lm_head = unwrapped_student.get_output_embeddings()
            student_hidden_states = student_hidden_states.to(student_lm_head.weight.device)
            loss_mask = loss_mask.to(student_lm_head.weight.device)

            student_config = unwrapped_student.config.get_text_config()
            student_logit_scale = getattr(student_config, "logit_scale", None)
            if student_logit_scale is None:
                student_logit_scale = getattr(student_config, "output_multiplier", None)
            if student_logit_scale is None:
                student_logit_scale = getattr(student_config, "lm_head_multiplier", None)
            if student_logit_scale is None and getattr(student_config, "logits_scaling", None) is not None:
                logits_scaling = student_config.logits_scaling
                student_logit_scale = (
                    logits_scaling if student_config.model_type == "hyperclovax" else 1 / logits_scaling
                )
            student_logit_scale = 1.0 if student_logit_scale is None else student_logit_scale

            denominator = loss_mask.sum().clamp(min=1) if num_items_in_batch is None else num_items_in_batch
            teacher_ids = inputs["teacher_id"] if self._multi_teacher else [None] * input_ids.size(0)
            loss: Any = 0.0
            entropy_sum: Any = 0.0
            n_valid: Any = 0
            teacher_stats = torch.zeros(
                2, len(self.teacher_models), device=student_hidden_states.device
            )
            zero3 = (
                self.args.deepspeed_plugin is not None
                and self.args.deepspeed_plugin.zero_stage == 3
            )
            telem_samples: list[dict[str, float]] = []

            for teacher_index, (teacher_id, teacher_model) in enumerate(self.teacher_models.items()):
                rows = [i for i, t in enumerate(teacher_ids) if t == teacher_id]
                if not rows and not zero3:
                    continue
                scored = rows or [0]

                teacher_model.eval()
                unwrapped_teacher = self.accelerator.unwrap_model(teacher_model)
                with torch.no_grad():
                    teacher_hidden_states = self._forward_redirection(
                        teacher_model,
                        unwrapped_teacher,
                        self._get_last_hidden_state,
                        unwrapped_teacher,
                        input_ids[scored],
                        attention_mask[scored],
                        logits_to_keep,
                        **multimodal_inputs,
                    )

                teacher_lm_head = unwrapped_teacher.get_output_embeddings()
                if student_lm_head.weight.device != teacher_lm_head.weight.device:
                    raise ValueError(
                        f"The student `lm_head` is on {student_lm_head.weight.device} but the teacher "
                        f"`lm_head` is on {teacher_lm_head.weight.device}."
                    )
                teacher_loss_mask = loss_mask[scored] if rows else torch.zeros_like(loss_mask[:1])
                teacher_hidden_states = teacher_hidden_states.to(teacher_lm_head.weight.device)

                teacher_config = unwrapped_teacher.config.get_text_config()
                teacher_logit_scale = getattr(teacher_config, "logit_scale", None)
                if teacher_logit_scale is None:
                    teacher_logit_scale = getattr(teacher_config, "output_multiplier", None)
                if teacher_logit_scale is None:
                    teacher_logit_scale = getattr(teacher_config, "lm_head_multiplier", None)
                if teacher_logit_scale is None and getattr(teacher_config, "logits_scaling", None) is not None:
                    logits_scaling = teacher_config.logits_scaling
                    teacher_logit_scale = (
                        logits_scaling if teacher_config.model_type == "hyperclovax" else 1 / logits_scaling
                    )
                teacher_logit_scale = 1.0 if teacher_logit_scale is None else teacher_logit_scale

                teacher_loss, teacher_entropy_sum, teacher_n_valid, telem = _chunked_divergence_loss_trsd(
                    student_hidden_states[scored],
                    teacher_hidden_states,
                    student_lm_head.weight,
                    teacher_lm_head.weight,
                    teacher_loss_mask,
                    self.beta,
                    epsilon=self._trsd_epsilon,
                    num_items_in_batch=denominator,
                    student_lm_head_bias=student_lm_head.bias,
                    teacher_lm_head_bias=teacher_lm_head.bias,
                    student_logit_scale=student_logit_scale,
                    teacher_logit_scale=teacher_logit_scale,
                    student_final_logit_softcapping=getattr(student_config, "final_logit_softcapping", None),
                    teacher_final_logit_softcapping=getattr(teacher_config, "final_logit_softcapping", None),
                    temperature=self.temperature,
                )
                loss = loss + teacher_loss
                entropy_sum = entropy_sum + teacher_entropy_sum
                n_valid = n_valid + teacher_n_valid
                teacher_stats[0, teacher_index] = teacher_loss.detach() * denominator
                teacher_stats[1, teacher_index] = teacher_n_valid
                if rows:
                    telem_samples.append(telem)

            if telem_samples:
                self._last_trsd_telemetry = {
                    "trsd/active_frac": sum(t["trsd/active_frac"] for t in telem_samples)
                    / len(telem_samples),
                    "trsd/mean_scale": sum(t["trsd/mean_scale"] for t in telem_samples)
                    / len(telem_samples),
                    "trsd/raw_divergence_p95": max(
                        t["trsd/raw_divergence_p95"] for t in telem_samples
                    ),
                }
            return loss, entropy_sum.detach(), n_valid, teacher_stats

    TRSDDistillationTrainer.__name__ = f"TRSD{base_cls.__name__}"
    return TRSDDistillationTrainer


def _async_jsd_per_token_chunk(
    hidden_chunk: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None,
    logit_scale: float,
    final_logit_softcapping: float | None,
    target_ids_chunk: torch.Tensor,
    teacher_logps_chunk: torch.Tensor,
    candidate_mask_chunk: torch.Tensor,
    beta: float,
    temperature: float,
    add_tail_bucket: bool,
    teacher_id_idx_chunk: torch.Tensor | None,
    num_teachers: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One checkpointed chunk returning 1D per-token JSD (no ``(N, V)`` logit retention)."""
    import torch
    import torch.nn.functional as F
    from trl.experimental.async_distillation.async_distillation_trainer import (
        _add_tail_bucket,
        _jsd_divergence,
    )

    logits = hidden_chunk.float() @ lm_head_weight.float().t()
    if lm_head_bias is not None:
        logits = logits + lm_head_bias.float()
    if logit_scale != 1.0:
        logits = logits * logit_scale
    if final_logit_softcapping is not None:
        logits = final_logit_softcapping * torch.tanh(logits / final_logit_softcapping)
    logits = logits / temperature

    student_log_probs_full = F.log_softmax(logits, dim=-1)
    neg_inf = torch.full(
        (), float("-inf"), dtype=student_log_probs_full.dtype, device=student_log_probs_full.device
    )
    student_support_logps = student_log_probs_full.gather(-1, target_ids_chunk.clamp_min(0))
    student_support_logps = torch.where(candidate_mask_chunk, student_support_logps, neg_inf)
    teacher_support_logps = torch.where(candidate_mask_chunk, teacher_logps_chunk, neg_inf)

    if add_tail_bucket:
        student_log_probs, support_mask = _add_tail_bucket(student_support_logps, candidate_mask_chunk)
        teacher_log_probs, _ = _add_tail_bucket(teacher_support_logps, candidate_mask_chunk)
    else:
        student_log_probs = student_support_logps - torch.logsumexp(
            student_support_logps, dim=-1, keepdim=True
        )
        teacher_log_probs = teacher_support_logps - torch.logsumexp(
            teacher_support_logps, dim=-1, keepdim=True
        )
        support_mask = candidate_mask_chunk

    jsd = _jsd_divergence(student_log_probs, teacher_log_probs, beta=beta, support_mask=support_mask)
    per_token_loss = jsd.sum(dim=-1)

    with torch.no_grad():
        per_token_jsd = per_token_loss.detach()
        chunk_jsd_sum = per_token_jsd.sum()

        student_probs_full = student_log_probs_full.exp()
        per_token_entropy = -(student_probs_full * student_log_probs_full).sum(dim=-1)
        chunk_entropy_sum = per_token_entropy.sum()

        safe_teacher_log_probs = torch.where(
            support_mask, teacher_log_probs, torch.zeros_like(teacher_log_probs)
        )
        teacher_probs = torch.where(
            support_mask, teacher_log_probs.exp(), torch.zeros_like(teacher_log_probs)
        )
        per_token_teacher_entropy = torch.nan_to_num(
            -(teacher_probs * safe_teacher_log_probs).sum(dim=-1), nan=0.0
        )
        chunk_teacher_entropy_sum = per_token_teacher_entropy.sum()

        chunk_per_teacher_stats = jsd.new_zeros(3 * num_teachers)
        if teacher_id_idx_chunk is not None:
            stats = []
            for idx in range(num_teachers):
                teacher_mask = teacher_id_idx_chunk == idx
                stats.append(teacher_mask.sum().float())
                stats.append(per_token_jsd[teacher_mask].sum())
                stats.append(per_token_teacher_entropy[teacher_mask].sum())
            chunk_per_teacher_stats = torch.stack(stats)

    return (
        per_token_loss,
        chunk_jsd_sum,
        chunk_entropy_sum,
        chunk_teacher_entropy_sum,
        chunk_per_teacher_stats,
    )


def make_trsd_async_distillation_trainer_cls(base_cls: type) -> type:
    """Build an ``AsyncDistillationTrainer`` subclass applying packed-segment TRSD damping."""

    class TRSDAsyncDistillationTrainer(base_cls):  # type: ignore[misc,valid-type]
        def __init__(
            self,
            *args: Any,
            trsd_enabled: bool = True,
            trsd_epsilon: float = DEFAULT_TRSD_EPSILON,
            trsd_divergence: str = "reverse_kl",
            trsd_divergence_explicit: bool = False,
            **kwargs: Any,
        ) -> None:
            self._trsd_enabled = bool(trsd_enabled)
            self._trsd_epsilon = _validate_epsilon(trsd_epsilon)
            _validate_divergence(trsd_divergence)
            super().__init__(*args, **kwargs)
            eff_beta = float(getattr(getattr(self, "args", None), "beta", 0.0))
            self._trsd_divergence = resolve_chunked_trsd_divergence(
                trsd_divergence,
                eff_beta,
                explicit=bool(trsd_divergence_explicit),
            )

        def _compute_loss(self, unwrapped_model: Any, inputs: Any) -> Any:
            import time

            import torch
            import transformers
            from accelerate.utils import is_peft_model
            from packaging.version import Version
            from torch.distributed.tensor import DTensor
            from trl.experimental.async_distillation.async_distillation_trainer import (
                _CHUNKED_LM_HEAD_CHUNK_SIZE,
                _narrow_top1_actual_support,
            )

            if not self._trsd_enabled:
                return super()._compute_loss(unwrapped_model, inputs)

            mask_bool = inputs["attention_mask"].bool()
            input_ids = inputs["input_ids"][mask_bool].unsqueeze(0)
            completion_mask = inputs["completion_mask"][mask_bool].unsqueeze(0)
            position_ids = inputs["position_ids"][mask_bool].unsqueeze(0)
            teacher_topk_ids = inputs["teacher_topk_ids"][mask_bool].unsqueeze(0)
            teacher_topk_logprobs = inputs["teacher_topk_logprobs"][mask_bool].unsqueeze(0)
            teacher_id_idx = (
                inputs["teacher_id_idx"][mask_bool].unsqueeze(0)
                if "teacher_id_idx" in inputs
                else None
            )

            completion_mask = completion_mask[:, 1:]
            teacher_topk_ids = teacher_topk_ids[:, 1:, :]
            teacher_topk_logprobs = teacher_topk_logprobs[:, 1:, :]
            if teacher_id_idx is not None:
                teacher_id_idx = teacher_id_idx[:, 1:]

            valid_candidate_mask_wide = teacher_topk_ids != -1
            if self.args.beta == 0.0:
                valid_candidate_mask = valid_candidate_mask_wide
                target_ids = teacher_topk_ids
                teacher_target_logps = teacher_topk_logprobs
            else:
                actual_token_ids = input_ids[:, 1:]
                target_ids, teacher_target_logps, valid_candidate_mask = _narrow_top1_actual_support(
                    teacher_topk_ids,
                    teacher_topk_logprobs,
                    actual_token_ids,
                    valid_candidate_mask_wide,
                    self.args.beta,
                )

            has_teacher_signal = valid_candidate_mask.any(dim=-1)
            token_mask_1d = (completion_mask.bool() & has_teacher_signal)[0]

            causal_lm = (
                unwrapped_model.get_base_model()
                if is_peft_model(unwrapped_model)
                else unwrapped_model
            )
            if self._is_vlm and Version(transformers.__version__) < Version("5.0.0"):
                backbone = causal_lm.model
            else:
                backbone = causal_lm.base_model

            forward_start = time.time()
            router_kwargs = {"output_router_logits": True} if self.aux_loss_enabled else {}
            with self.accelerator.autocast():
                backbone_outputs = backbone(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    use_cache=False,
                    **router_kwargs,
                )
            hidden_states = backbone_outputs.last_hidden_state
            self._last_forward_time_s = time.time() - forward_start
            hidden_states = hidden_states[:, :-1, :][0]

            lm_head = unwrapped_model.get_output_embeddings()
            lm_head_weight = lm_head.weight
            lm_head_bias = lm_head.bias
            if isinstance(lm_head_weight, DTensor):
                lm_head_weight = lm_head_weight.full_tensor()
                if lm_head_bias is not None:
                    lm_head_bias = lm_head_bias.full_tensor()

            config = unwrapped_model.config.get_text_config()
            logit_scale = getattr(config, "logit_scale", None)
            if logit_scale is None:
                logit_scale = getattr(config, "output_multiplier", None)
            if logit_scale is None:
                logit_scale = getattr(config, "lm_head_multiplier", None)
            if logit_scale is None and getattr(config, "logits_scaling", None) is not None:
                logits_scaling = config.logits_scaling
                logit_scale = (
                    logits_scaling if config.model_type == "hyperclovax" else 1 / logits_scaling
                )
            logit_scale = 1.0 if logit_scale is None else logit_scale
            final_logit_softcapping = getattr(config, "final_logit_softcapping", None)

            target_ids = target_ids[0][token_mask_1d]
            teacher_target_logps = teacher_target_logps[0][token_mask_1d]
            valid_candidate_mask = valid_candidate_mask[0][token_mask_1d]
            teacher_id_idx_valid = (
                teacher_id_idx[0][token_mask_1d] if teacher_id_idx is not None else None
            )
            hidden_valid = hidden_states[token_mask_1d]
            n_valid = hidden_valid.size(0)
            num_teachers = len(self._teacher_ids)

            telemetry: dict[str, float] = {}
            if n_valid == 0:
                loss = (hidden_states.sum() + lm_head_weight.sum()) * 0.0
                if lm_head_bias is not None:
                    loss = loss + lm_head_bias.sum() * 0.0
                local_jsd_sum = hidden_valid.new_zeros(())
                local_entropy_sum = hidden_valid.new_zeros(())
                local_teacher_entropy_sum = hidden_valid.new_zeros(())
                local_per_teacher_stats = hidden_valid.new_zeros(3 * num_teachers)
            else:
                chunk_losses: list[torch.Tensor] = []
                local_jsd_sum = hidden_valid.new_zeros(())
                local_entropy_sum = hidden_valid.new_zeros(())
                local_teacher_entropy_sum = hidden_valid.new_zeros(())
                local_per_teacher_stats = hidden_valid.new_zeros(3 * num_teachers)

                for start in range(0, n_valid, _CHUNKED_LM_HEAD_CHUNK_SIZE):
                    end = start + _CHUNKED_LM_HEAD_CHUNK_SIZE
                    (
                        chunk_per_tok,
                        chunk_jsd_sum,
                        chunk_entropy_sum,
                        chunk_teacher_entropy_sum,
                        chunk_per_teacher_stats,
                    ) = torch.utils.checkpoint.checkpoint(
                        _async_jsd_per_token_chunk,
                        hidden_valid[start:end],
                        lm_head_weight,
                        lm_head_bias,
                        logit_scale,
                        final_logit_softcapping,
                        target_ids[start:end],
                        teacher_target_logps[start:end],
                        valid_candidate_mask[start:end],
                        self.args.beta,
                        self.args.teacher_temperature,
                        self.args.add_tail_bucket,
                        teacher_id_idx_valid[start:end] if teacher_id_idx_valid is not None else None,
                        num_teachers,
                        use_reentrant=False,
                    )
                    chunk_losses.append(chunk_per_tok)
                    local_jsd_sum = local_jsd_sum + chunk_jsd_sum
                    local_entropy_sum = local_entropy_sum + chunk_entropy_sum
                    local_teacher_entropy_sum = local_teacher_entropy_sum + chunk_teacher_entropy_sum
                    local_per_teacher_stats = local_per_teacher_stats + chunk_per_teacher_stats

                per_token_loss = torch.cat(chunk_losses, dim=0)
                tok_weights, telemetry = compute_packed_segment_damping_weights(
                    per_token_loss.detach(),
                    position_ids[:, :-1],
                    epsilon=self._trsd_epsilon,
                    mask=token_mask_1d,
                )
                loss = (per_token_loss * tok_weights.to(dtype=per_token_loss.dtype)).sum()

            global_n_tokens = inputs["global_n_tokens"][0]
            world_size = self.accelerator.num_processes
            tokens_per_rank = (global_n_tokens / world_size).clamp(min=1.0)
            loss = loss / tokens_per_rank.to(torch.float32)
            loss = loss / self.current_gradient_accumulation_steps

            if self.aux_loss_enabled:
                from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

                router_logits = backbone_outputs.router_logits
                if router_logits:
                    if Version(transformers.__version__) < Version("5.0.0"):
                        num_experts_per_tok = causal_lm.num_experts_per_tok
                    else:
                        num_experts_per_tok = config.num_experts_per_tok
                    num_experts = router_logits[0].shape[-1]
                    aux_loss = load_balancing_loss_func(
                        router_logits, num_experts, num_experts_per_tok, None
                    )
                else:
                    aux_loss = loss.new_zeros(())
                loss = (
                    loss
                    + self.router_aux_loss_coef * aux_loss / self.current_gradient_accumulation_steps
                )

            with torch.no_grad():
                local_count = token_mask_1d.sum().float()
                stats = torch.stack(
                    [local_jsd_sum, local_entropy_sum, local_teacher_entropy_sum, local_count]
                )
                stats = self.accelerator.reduce(stats, reduction="sum")
                global_jsd_sum, global_entropy_sum, global_teacher_entropy_sum, global_count = (
                    stats.unbind(0)
                )
                if global_count > 0:
                    self._metrics["train"]["jsd"].append((global_jsd_sum / global_count).item())
                    self._metrics["train"]["entropy"].append(
                        (global_entropy_sum / global_count).item()
                    )
                    self._metrics["train"]["teacher_entropy"].append(
                        (global_teacher_entropy_sum / global_count).item()
                    )
                else:
                    self._metrics["train"]["jsd"].append(float("nan"))
                    self._metrics["train"]["entropy"].append(float("nan"))
                    self._metrics["train"]["teacher_entropy"].append(float("nan"))

                if teacher_id_idx is not None:
                    per_teacher_stats = self.accelerator.reduce(
                        local_per_teacher_stats, reduction="sum"
                    )
                    for i, teacher_id in enumerate(self._teacher_ids):
                        t_count, t_jsd_sum, t_teacher_entropy_sum = per_teacher_stats[
                            3 * i : 3 * i + 3
                        ]
                        self._metrics["train"][f"teacher/{teacher_id}/token_frac"].append(
                            (t_count.item(), global_count.item())
                        )
                        if t_count > 0:
                            self._metrics["train"][f"teacher/{teacher_id}/jsd"].append(
                                (t_jsd_sum / t_count).item()
                            )
                            self._metrics["train"][f"teacher/{teacher_id}/entropy"].append(
                                (t_teacher_entropy_sum / t_count).item()
                            )
                        else:
                            self._metrics["train"][f"teacher/{teacher_id}/jsd"].append(float("nan"))
                            self._metrics["train"][f"teacher/{teacher_id}/entropy"].append(
                                float("nan")
                            )

                if self.aux_loss_enabled:
                    gathered_aux = self.accelerator.reduce(
                        aux_loss.detach().to(torch.float32), reduction="sum"
                    )
                    self._metrics["train"]["aux_loss"].append((gathered_aux / world_size).item())

                if telemetry:
                    _record_metrics(self, "train", telemetry)

            n_forward_tokens = float(inputs["global_n_forward_tokens"][0])
            mean_seq_len = float(inputs["mean_seq_len"][0])
            self._step_forward_tokens += n_forward_tokens
            self._step_trained_tokens += float(global_n_tokens)
            self._step_seq_len_weighted += mean_seq_len * n_forward_tokens
            self._step_samples += n_forward_tokens / mean_seq_len
            self._step_forward_s += self._last_forward_time_s
            return loss

    TRSDAsyncDistillationTrainer.__name__ = f"TRSD{base_cls.__name__}"
    return TRSDAsyncDistillationTrainer

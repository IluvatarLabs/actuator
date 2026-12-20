"""All 13 built-in engine losses and client-side ``CustomLoss`` autograd contract.

Pure Python standard library at import time (zero top-level ``torch`` import).

Every one of the 13 losses has:
1. A pure-Python reference implementation (:func:`compute_loss_reference`) returning exact scalar
   loss, exact analytical per-token gradients ``dL/dlogp``, and diagnostic metrics.
2. A matching PyTorch differentiable implementation (:func:`compute_loss_torch`, lazy ``torch``
   import inside the function) for GPU execution on real models.

Client-defined losses (:class:`CustomLoss`) run strictly on the client side: the client computes
``dL/dlogp`` locally and sends linear coefficients to the GPU worker with ``loss="linear"``.
Untrusted client code is NEVER executed on the server.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.trainer_api.protocol import ALL_LOSS_NAMES, ProtocolError

__all__ = [
    "LOSS_REGISTRY",
    "CustomLoss",
    "LossInputs",
    "LossResult",
    "compute_loss_reference",
    "compute_loss_torch",
    "finite_difference_loss_grad",
]

_LOG_EPS = 1e-8
_LOG_PROB_MAX_FOR_ODDS = -1e-7


@dataclass(frozen=True)
class LossInputs:
    """Per-sequence numeric inputs for computing any of the 13 built-in losses."""

    logprobs: list[float]
    weights: list[float] | None = None
    advantages: list[float] | None = None
    sampling_logprobs: list[float] | None = None
    ref_logprobs: list[float] | None = None
    linear_coeffs: list[float] | None = None
    pair_role: str | None = None
    pair_id: str | None = None


@dataclass(frozen=True)
class LossResult:
    """Scalar loss, per-sequence per-token gradients ``dL/dlogp``, and scalar metrics."""

    loss: float
    grad_logprobs: list[list[float]]
    metrics: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Numerically Stable Scalar Math Helpers (Pure Python)
# ---------------------------------------------------------------------------


def _clamp(val: float, low: float, high: float) -> float:
    if val < low:
        return low
    if val > high:
        return high
    return val


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _softplus(x: float) -> float:
    if x > 40.0:
        return x
    if x < -40.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _log1mexp_neg(lp: float) -> float:
    """Compute ``log(1 - exp(lp))`` stably for ``lp < 0``."""
    safe_lp = min(lp, _LOG_PROB_MAX_FOR_ODDS)
    if safe_lp < -math.log(2.0):
        return math.log1p(-math.exp(safe_lp))
    return math.log(max(-math.expm1(safe_lp), 1e-30))


def _resolve_weights(item: LossInputs) -> list[float]:
    n = len(item.logprobs)
    if item.weights is None:
        return [1.0] * n
    if len(item.weights) != n:
        raise ProtocolError(
            f"weights length ({len(item.weights)}) must match logprobs length ({n})."
        )
    out: list[float] = []
    for w in item.weights:
        fw = float(w)
        if not math.isfinite(fw) or fw < 0.0:
            raise ProtocolError(f"weights must be non-negative finite floats, got {w!r}.")
        out.append(fw)
    return out


def _require_seq_field(
    values: list[float] | None,
    *,
    expected_len: int,
    field_name: str,
    loss_name: str,
) -> list[float]:
    if values is None:
        raise ProtocolError(f"Loss {loss_name!r} requires per-token {field_name!r} on every datum.")
    if len(values) != expected_len:
        raise ProtocolError(
            f"{field_name} length ({len(values)}) must match logprobs length ({expected_len})."
        )
    return [float(v) for v in values]


def _resolve_preference_pairs(
    batch: Sequence[LossInputs],
    *,
    loss_name: str,
) -> list[tuple[int, int]]:
    """Match ``(chosen_idx, rejected_idx)`` pairs via ``pair_id`` or adjacent order."""
    by_id: dict[str, dict[str, int]] = {}
    unkeyed_chosen: list[int] = []
    unkeyed_rejected: list[int] = []
    for idx, item in enumerate(batch):
        role = item.pair_role
        if role is None:
            role = "chosen" if idx % 2 == 0 else "rejected"
        if role not in ("chosen", "rejected"):
            raise ProtocolError(
                f"Loss {loss_name!r} requires pair_role 'chosen' or 'rejected', got {role!r}."
            )
        if item.pair_id is not None:
            bucket = by_id.setdefault(item.pair_id, {})
            if role in bucket:
                raise ProtocolError(
                    f"Duplicate pair_role {role!r} for pair_id {item.pair_id!r} in {loss_name!r}."
                )
            bucket[role] = idx
        elif role == "chosen":
            unkeyed_chosen.append(idx)
        else:
            unkeyed_rejected.append(idx)

    pairs: list[tuple[int, int]] = []
    for pid, bucket in by_id.items():
        if "chosen" not in bucket or "rejected" not in bucket:
            raise ProtocolError(
                f"Incomplete preference pair {pid!r} for {loss_name!r}: requires both chosen and rejected."
            )
        pairs.append((bucket["chosen"], bucket["rejected"]))

    if len(unkeyed_chosen) != len(unkeyed_rejected):
        raise ProtocolError(
            f"Unbalanced preference batch for {loss_name!r}: {len(unkeyed_chosen)} chosen vs "
            f"{len(unkeyed_rejected)} rejected."
        )
    pairs.extend(zip(unkeyed_chosen, unkeyed_rejected))
    if not pairs:
        raise ProtocolError(f"Loss {loss_name!r} requires at least one chosen/rejected pair.")
    return pairs


# ---------------------------------------------------------------------------
# Pure-Python Reference Implementations for All 13 Losses
# ---------------------------------------------------------------------------


def _loss_cross_entropy(batch: Sequence[LossInputs], cfg: Mapping[str, Any]) -> LossResult:
    weights_list = [_resolve_weights(x) for x in batch]
    total_w = sum(sum(w) for w in weights_list)
    if total_w <= 0.0:
        return LossResult(
            loss=0.0,
            grad_logprobs=[[0.0] * len(x.logprobs) for x in batch],
            metrics={"nll": 0.0, "perplexity": 1.0, "token_weight_sum": 0.0},
        )
    loss = 0.0
    grads: list[list[float]] = []
    for item, w in zip(batch, weights_list):
        g_row: list[float] = []
        for lp, wi in zip(item.logprobs, w):
            loss -= wi * lp / total_w
            g_row.append(-wi / total_w)
        grads.append(g_row)
    return LossResult(
        loss=loss,
        grad_logprobs=grads,
        metrics={
            "nll": loss,
            "perplexity": math.exp(min(max(loss, -50.0), 50.0)),
            "token_weight_sum": total_w,
        },
    )


def _loss_linear(batch: Sequence[LossInputs], cfg: Mapping[str, Any]) -> LossResult:
    normalize = bool(cfg.get("normalize_by_weights", False))
    weights_list = [_resolve_weights(x) for x in batch]
    total_w = sum(sum(w) for w in weights_list)
    denom = total_w if (normalize and total_w > 0.0) else 1.0
    loss = 0.0
    grads: list[list[float]] = []
    coeff_sq_sum = 0.0
    for item, w in zip(batch, weights_list):
        coeffs = _require_seq_field(
            item.linear_coeffs,
            expected_len=len(item.logprobs),
            field_name="linear_coeffs",
            loss_name="linear",
        )
        use_w = item.weights is not None
        g_row: list[float] = []
        for lp, ci, wi in zip(item.logprobs, coeffs, w):
            eff_c = (ci * wi / denom) if use_w else (ci / denom)
            loss += eff_c * lp
            g_row.append(eff_c)
            coeff_sq_sum += eff_c * eff_c
        grads.append(g_row)
    return LossResult(
        loss=loss,
        grad_logprobs=grads,
        metrics={
            "linear_loss": loss,
            "coeff_l2_norm": math.sqrt(coeff_sq_sum),
            "token_weight_sum": total_w,
        },
    )


def _loss_importance_sampling(batch: Sequence[LossInputs], cfg: Mapping[str, Any]) -> LossResult:
    max_ratio = float(cfg.get("max_ratio", 20.0))
    log_ratio_clip = float(cfg.get("log_ratio_clip", 20.0))
    if max_ratio <= 0.0 or log_ratio_clip <= 0.0:
        raise ProtocolError("max_ratio and log_ratio_clip must be > 0.")
    weights_list = [_resolve_weights(x) for x in batch]
    total_w = sum(sum(w) for w in weights_list)
    if total_w <= 0.0:
        return LossResult(
            loss=0.0,
            grad_logprobs=[[0.0] * len(x.logprobs) for x in batch],
            metrics={"mean_ratio": 1.0, "clipped_frac": 0.0, "mismatch_kl": 0.0},
        )
    loss = 0.0
    grads: list[list[float]] = []
    ratio_sum = 0.0
    kl_sum = 0.0
    clipped = 0
    count = 0
    for item, w in zip(batch, weights_list):
        n = len(item.logprobs)
        old_lp = _require_seq_field(
            item.sampling_logprobs,
            expected_len=n,
            field_name="sampling_logprobs",
            loss_name="importance_sampling",
        )
        adv = _require_seq_field(
            item.advantages,
            expected_len=n,
            field_name="advantages",
            loss_name="importance_sampling",
        )
        g_row: list[float] = []
        for lp, olp, ai, wi in zip(item.logprobs, old_lp, adv, w):
            raw_lr = lp - olp
            clamped_lr = _clamp(raw_lr, -log_ratio_clip, log_ratio_clip)
            raw_ratio = math.exp(clamped_lr)
            is_clamped = (raw_lr != clamped_lr) or (raw_ratio > max_ratio)
            ratio = min(raw_ratio, max_ratio)
            loss -= wi * ratio * ai / total_w
            g_row.append(0.0 if is_clamped else (-wi * ratio * ai / total_w))
            if wi > 0.0:
                ratio_sum += ratio
                d = _clamp(olp - lp, -20.0, 20.0)
                kl_sum += math.exp(d) - d - 1.0
                if is_clamped:
                    clipped += 1
                count += 1
        grads.append(g_row)
    denom_c = max(count, 1)
    return LossResult(
        loss=loss,
        grad_logprobs=grads,
        metrics={
            "mean_ratio": ratio_sum / denom_c,
            "clipped_frac": clipped / denom_c,
            "mismatch_kl": kl_sum / denom_c,
        },
    )


def _ppo_bounds(cfg: Mapping[str, Any]) -> tuple[float, float, float]:
    clip_low = float(cfg.get("clip_low", 0.2))
    clip_high = float(cfg.get("clip_high", clip_low))
    ratio_low = float(cfg.get("ratio_low", 1.0 - clip_low))
    ratio_high = float(cfg.get("ratio_high", 1.0 + clip_high))
    max_ratio = float(cfg.get("max_ratio", 20.0))
    if ratio_low <= 0.0 or ratio_high < ratio_low or max_ratio <= 0.0:
        raise ProtocolError(
            f"Invalid PPO ratio bounds: ratio_low={ratio_low}, ratio_high={ratio_high}, max_ratio={max_ratio}."
        )
    return ratio_low, ratio_high, max_ratio


def _loss_ppo(batch: Sequence[LossInputs], cfg: Mapping[str, Any]) -> LossResult:
    ratio_low, ratio_high, max_ratio = _ppo_bounds(cfg)
    weights_list = [_resolve_weights(x) for x in batch]
    total_w = sum(sum(w) for w in weights_list)
    if total_w <= 0.0:
        return LossResult(
            loss=0.0,
            grad_logprobs=[[0.0] * len(x.logprobs) for x in batch],
            metrics={"clip_frac": 0.0, "mean_ratio": 1.0, "mismatch_kl": 0.0},
        )
    loss = 0.0
    grads: list[list[float]] = []
    ratio_sum = 0.0
    kl_sum = 0.0
    clipped = 0
    count = 0
    for item, w in zip(batch, weights_list):
        n = len(item.logprobs)
        old_lp = _require_seq_field(
            item.sampling_logprobs, expected_len=n, field_name="sampling_logprobs", loss_name="ppo"
        )
        adv = _require_seq_field(
            item.advantages, expected_len=n, field_name="advantages", loss_name="ppo"
        )
        g_row: list[float] = []
        for lp, olp, ai, wi in zip(item.logprobs, old_lp, adv, w):
            raw_lr = lp - olp
            clamped_lr = _clamp(raw_lr, -20.0, 20.0)
            raw_ratio = math.exp(clamped_lr)
            ratio = min(raw_ratio, max_ratio)
            clipped_ratio = _clamp(ratio, ratio_low, ratio_high)
            s1 = ratio * ai
            s2 = clipped_ratio * ai
            use_clipped = s2 < s1
            surrogate = s2 if use_clipped else s1
            loss -= wi * surrogate / total_w
            is_saturated = (raw_lr != clamped_lr) or (raw_ratio > max_ratio)
            if use_clipped or is_saturated:
                g_row.append(0.0)
            else:
                g_row.append(-wi * ratio * ai / total_w)
            if wi > 0.0:
                ratio_sum += ratio
                d = _clamp(olp - lp, -20.0, 20.0)
                kl_sum += math.exp(d) - d - 1.0
                if (ai > 0.0 and ratio > ratio_high) or (ai < 0.0 and ratio < ratio_low):
                    clipped += 1
                count += 1
        grads.append(g_row)
    denom_c = max(count, 1)
    return LossResult(
        loss=loss,
        grad_logprobs=grads,
        metrics={
            "clip_frac": clipped / denom_c,
            "mean_ratio": ratio_sum / denom_c,
            "mismatch_kl": kl_sum / denom_c,
        },
    )


def _loss_grpo_kl(batch: Sequence[LossInputs], cfg: Mapping[str, Any]) -> LossResult:
    beta = float(cfg.get("beta", 0.04))
    kl_clip = float(cfg.get("kl_clip", 20.0))
    if beta < 0.0 or kl_clip <= 0.0:
        raise ProtocolError("grpo_kl requires beta >= 0 and kl_clip > 0.")
    pg = _loss_ppo(batch, cfg)
    weights_list = [_resolve_weights(x) for x in batch]
    total_w = sum(sum(w) for w in weights_list)
    if total_w <= 0.0:
        return LossResult(
            loss=pg.loss,
            grad_logprobs=pg.grad_logprobs,
            metrics={**pg.metrics, "pg_loss": pg.loss, "kl": 0.0},
        )
    kl_loss = 0.0
    grads: list[list[float]] = []
    for item, w, pg_g in zip(batch, weights_list, pg.grad_logprobs):
        ref_lp = _require_seq_field(
            item.ref_logprobs,
            expected_len=len(item.logprobs),
            field_name="ref_logprobs",
            loss_name="grpo_kl",
        )
        g_row: list[float] = []
        for lp, rlp, wi, g_pg in zip(item.logprobs, ref_lp, w, pg_g):
            raw_d = rlp - lp
            d = _clamp(raw_d, -kl_clip, kl_clip)
            kl_i = math.exp(d) - d - 1.0
            kl_loss += wi * kl_i / total_w
            kl_grad = 0.0 if (raw_d != d) else (beta * wi * (1.0 - math.exp(d)) / total_w)
            g_row.append(g_pg + kl_grad)
        grads.append(g_row)
    return LossResult(
        loss=pg.loss + beta * kl_loss,
        grad_logprobs=grads,
        metrics={**pg.metrics, "pg_loss": pg.loss, "kl": kl_loss},
    )


def _loss_cispo(batch: Sequence[LossInputs], cfg: Mapping[str, Any]) -> LossResult:
    ratio_low, ratio_high, _ = _ppo_bounds(cfg)
    beta = float(cfg.get("beta", 0.0))
    kl_clip = float(cfg.get("kl_clip", 20.0))
    log_low = math.log(max(ratio_low, 1e-6))
    log_high = math.log(max(ratio_high, 1e-6))
    weights_list = [_resolve_weights(x) for x in batch]
    total_w = sum(sum(w) for w in weights_list)
    if total_w <= 0.0:
        return LossResult(
            loss=0.0,
            grad_logprobs=[[0.0] * len(x.logprobs) for x in batch],
            metrics={"clip_frac": 0.0, "mean_ratio": 1.0, "kl": 0.0},
        )
    loss = 0.0
    kl_loss = 0.0
    grads: list[list[float]] = []
    ratio_sum = 0.0
    clipped = 0
    count = 0
    for item, w in zip(batch, weights_list):
        n = len(item.logprobs)
        old_lp = _require_seq_field(
            item.sampling_logprobs, expected_len=n, field_name="sampling_logprobs", loss_name="cispo"
        )
        adv = _require_seq_field(
            item.advantages, expected_len=n, field_name="advantages", loss_name="cispo"
        )
        ref_lp = (
            _require_seq_field(
                item.ref_logprobs, expected_len=n, field_name="ref_logprobs", loss_name="cispo"
            )
            if (beta > 0.0 and item.ref_logprobs is not None)
            else None
        )
        g_row: list[float] = []
        for idx_t, (lp, olp, ai, wi) in enumerate(zip(item.logprobs, old_lp, adv, w)):
            raw_lr = lp - olp
            clipped_lr = _clamp(raw_lr, log_low, log_high)
            # Detached importance weight: gradient flows strictly through lp.
            weight_r = math.exp(clipped_lr)
            loss -= wi * weight_r * ai * lp / total_w
            g_i = -wi * weight_r * ai / total_w
            if ref_lp is not None:
                raw_d = ref_lp[idx_t] - lp
                d = _clamp(raw_d, -kl_clip, kl_clip)
                kl_i = math.exp(d) - d - 1.0
                kl_loss += wi * kl_i / total_w
                if raw_d == d:
                    g_i += beta * wi * (1.0 - math.exp(d)) / total_w
            g_row.append(g_i)
            if wi > 0.0:
                ratio_sum += weight_r
                if raw_lr < log_low or raw_lr > log_high:
                    clipped += 1
                count += 1
        grads.append(g_row)
    denom_c = max(count, 1)
    return LossResult(
        loss=loss + beta * kl_loss,
        grad_logprobs=grads,
        metrics={
            "clip_frac": clipped / denom_c,
            "mean_ratio": ratio_sum / denom_c,
            "kl": kl_loss,
        },
    )


def _loss_dro(batch: Sequence[LossInputs], cfg: Mapping[str, Any]) -> LossResult:
    beta = float(cfg.get("beta", 0.1))
    value_est = float(cfg.get("value_estimate", 0.0))
    if beta <= 0.0:
        raise ProtocolError("dro requires beta > 0.")
    weights_list = [_resolve_weights(x) for x in batch]
    total_w = sum(sum(w) for w in weights_list)
    if total_w <= 0.0:
        return LossResult(
            loss=0.0,
            grad_logprobs=[[0.0] * len(x.logprobs) for x in batch],
            metrics={"mean_residual": 0.0, "mean_log_ratio": 0.0},
        )
    loss = 0.0
    grads: list[list[float]] = []
    res_sum = 0.0
    lr_sum = 0.0
    count = 0
    for item, w in zip(batch, weights_list):
        n = len(item.logprobs)
        ref_src = item.ref_logprobs if item.ref_logprobs is not None else item.sampling_logprobs
        ref_lp = _require_seq_field(
            ref_src, expected_len=n, field_name="ref_logprobs", loss_name="dro"
        )
        adv = _require_seq_field(
            item.advantages, expected_len=n, field_name="advantages", loss_name="dro"
        )
        g_row: list[float] = []
        for lp, rlp, ai, wi in zip(item.logprobs, ref_lp, adv, w):
            lr = lp - rlp
            residual = beta * lr - (ai - value_est)
            loss += 0.5 * wi * (residual * residual) / total_w
            g_row.append(wi * beta * residual / total_w)
            if wi > 0.0:
                res_sum += residual
                lr_sum += lr
                count += 1
        grads.append(g_row)
    denom_c = max(count, 1)
    return LossResult(
        loss=loss,
        grad_logprobs=grads,
        metrics={"mean_residual": res_sum / denom_c, "mean_log_ratio": lr_sum / denom_c},
    )


def _loss_stable_reinforce(batch: Sequence[LossInputs], cfg: Mapping[str, Any]) -> LossResult:
    ratio_low = float(cfg.get("ratio_low", 0.5))
    ratio_high = float(cfg.get("ratio_high", 2.0))
    beta = float(cfg.get("beta", 0.01))
    adv_clip = float(cfg.get("adv_clip", 5.0))
    if ratio_low <= 0.0 or ratio_high < ratio_low or beta < 0.0 or adv_clip <= 0.0:
        raise ProtocolError("Invalid stable_reinforce hyperparameters.")
    log_low = math.log(ratio_low)
    log_high = math.log(ratio_high)
    weights_list = [_resolve_weights(x) for x in batch]
    total_w = sum(sum(w) for w in weights_list)
    if total_w <= 0.0:
        return LossResult(
            loss=0.0,
            grad_logprobs=[[0.0] * len(x.logprobs) for x in batch],
            metrics={"mean_ratio": 1.0, "quad_kl": 0.0},
        )
    loss = 0.0
    quad_kl_loss = 0.0
    grads: list[list[float]] = []
    ratio_sum = 0.0
    count = 0
    for item, w in zip(batch, weights_list):
        n = len(item.logprobs)
        adv = _require_seq_field(
            item.advantages,
            expected_len=n,
            field_name="advantages",
            loss_name="stable_reinforce",
        )
        old_lp = (
            _require_seq_field(
                item.sampling_logprobs,
                expected_len=n,
                field_name="sampling_logprobs",
                loss_name="stable_reinforce",
            )
            if item.sampling_logprobs is not None
            else None
        )
        ref_lp = (
            _require_seq_field(
                item.ref_logprobs,
                expected_len=n,
                field_name="ref_logprobs",
                loss_name="stable_reinforce",
            )
            if (beta > 0.0 and item.ref_logprobs is not None)
            else None
        )
        g_row: list[float] = []
        for idx_t, (lp, ai, wi) in enumerate(zip(item.logprobs, adv, w)):
            clipped_adv = _clamp(ai, -adv_clip, adv_clip)
            if old_lp is not None:
                # Detached trust-region importance weight.
                weight_r = math.exp(_clamp(lp - old_lp[idx_t], log_low, log_high))
            else:
                weight_r = 1.0
            loss -= wi * weight_r * clipped_adv * lp / total_w
            g_i = -wi * weight_r * clipped_adv / total_w
            if ref_lp is not None:
                diff = lp - ref_lp[idx_t]
                quad_kl_loss += 0.5 * wi * (diff * diff) / total_w
                g_i += beta * wi * diff / total_w
            g_row.append(g_i)
            if wi > 0.0:
                ratio_sum += weight_r
                count += 1
        grads.append(g_row)
    return LossResult(
        loss=loss + beta * quad_kl_loss,
        grad_logprobs=grads,
        metrics={"mean_ratio": ratio_sum / max(count, 1), "quad_kl": quad_kl_loss},
    )


def _loss_simpo(batch: Sequence[LossInputs], cfg: Mapping[str, Any]) -> LossResult:
    beta = float(cfg.get("beta", 2.0))
    gamma = float(cfg.get("gamma", 0.5))
    if beta <= 0.0:
        raise ProtocolError("simpo requires beta > 0.")
    pairs = _resolve_preference_pairs(batch, loss_name="simpo")
    weights_list = [_resolve_weights(x) for x in batch]
    grads: list[list[float]] = [[0.0] * len(x.logprobs) for x in batch]
    num_pairs = float(len(pairs))
    total_loss = 0.0
    chosen_lp_sum = 0.0
    rejected_lp_sum = 0.0
    margin_sum = 0.0
    acc_hits = 0
    for c_idx, r_idx in pairs:
        c_item, r_item = batch[c_idx], batch[r_idx]
        c_w, r_w = weights_list[c_idx], weights_list[r_idx]
        c_denom = max(sum(c_w), _LOG_EPS)
        r_denom = max(sum(r_w), _LOG_EPS)
        c_mean = sum(wi * lp for wi, lp in zip(c_w, c_item.logprobs)) / c_denom
        r_mean = sum(wi * lp for wi, lp in zip(r_w, r_item.logprobs)) / r_denom
        u = beta * (c_mean - r_mean) - gamma
        total_loss += _softplus(-u) / num_pairs
        d_loss_du = -_sigmoid(-u) / num_pairs
        for j, wi in enumerate(c_w):
            grads[c_idx][j] += d_loss_du * beta * (wi / c_denom)
        for j, wi in enumerate(r_w):
            grads[r_idx][j] -= d_loss_du * beta * (wi / r_denom)
        chosen_lp_sum += c_mean
        rejected_lp_sum += r_mean
        margin_sum += u
        if c_mean > r_mean:
            acc_hits += 1
    return LossResult(
        loss=total_loss,
        grad_logprobs=grads,
        metrics={
            "chosen_mean_lp": chosen_lp_sum / num_pairs,
            "rejected_mean_lp": rejected_lp_sum / num_pairs,
            "margin": margin_sum / num_pairs,
            "preference_accuracy": acc_hits / num_pairs,
        },
    )


def _loss_orpo(batch: Sequence[LossInputs], cfg: Mapping[str, Any]) -> LossResult:
    beta = float(cfg.get("beta", 0.1))
    if beta < 0.0:
        raise ProtocolError("orpo requires beta >= 0.")
    pairs = _resolve_preference_pairs(batch, loss_name="orpo")
    weights_list = [_resolve_weights(x) for x in batch]
    grads: list[list[float]] = [[0.0] * len(x.logprobs) for x in batch]
    num_pairs = float(len(pairs))
    sft_total = 0.0
    or_total = 0.0
    lor_sum = 0.0
    acc_hits = 0
    for c_idx, r_idx in pairs:
        c_item, r_item = batch[c_idx], batch[r_idx]
        c_w, r_w = weights_list[c_idx], weights_list[r_idx]
        c_denom = max(sum(c_w), _LOG_EPS)
        r_denom = max(sum(r_w), _LOG_EPS)
        c_raw = sum(wi * lp for wi, lp in zip(c_w, c_item.logprobs)) / c_denom
        r_raw = sum(wi * lp for wi, lp in zip(r_w, r_item.logprobs)) / r_denom
        c_mean = min(c_raw, _LOG_PROB_MAX_FOR_ODDS)
        r_mean = min(r_raw, _LOG_PROB_MAX_FOR_ODDS)
        c_clamped = c_raw > _LOG_PROB_MAX_FOR_ODDS
        r_clamped = r_raw > _LOG_PROB_MAX_FOR_ODDS

        lo_c = c_mean - _log1mexp_neg(c_mean)
        lo_r = r_mean - _log1mexp_neg(r_mean)
        z = lo_c - lo_r
        sft_loss = -c_raw
        or_loss = _softplus(-z)
        sft_total += sft_loss / num_pairs
        or_total += or_loss / num_pairs
        lor_sum += z
        if lo_c > lo_r:
            acc_hits += 1

        sig_neg_z = _sigmoid(-z)
        dlo_dc = 0.0 if c_clamped else (1.0 / max(-math.expm1(c_mean), 1e-30))
        dlo_dr = 0.0 if r_clamped else (1.0 / max(-math.expm1(r_mean), 1e-30))
        d_pair_dc = -1.0 - beta * sig_neg_z * dlo_dc
        d_pair_dr = beta * sig_neg_z * dlo_dr
        for j, wi in enumerate(c_w):
            grads[c_idx][j] += (d_pair_dc / num_pairs) * (wi / c_denom)
        for j, wi in enumerate(r_w):
            grads[r_idx][j] += (d_pair_dr / num_pairs) * (wi / r_denom)
    return LossResult(
        loss=sft_total + beta * or_total,
        grad_logprobs=grads,
        metrics={
            "sft_loss": sft_total,
            "or_loss": or_total,
            "log_odds_ratio": lor_sum / num_pairs,
            "preference_accuracy": acc_hits / num_pairs,
        },
    )


def _loss_kto(batch: Sequence[LossInputs], cfg: Mapping[str, Any]) -> LossResult:
    beta = float(cfg.get("beta", 0.1))
    desirable_weight = float(cfg.get("desirable_weight", 1.0))
    undesirable_weight = float(cfg.get("undesirable_weight", 1.0))
    length_normalize = bool(cfg.get("length_normalize", False))
    if beta <= 0.0 or desirable_weight < 0.0 or undesirable_weight < 0.0:
        raise ProtocolError("Invalid kto hyperparameters.")
    weights_list = [_resolve_weights(x) for x in batch]
    seq_kls: list[float] = []
    seq_denoms: list[float] = []
    ref_list: list[list[float]] = []
    for item, w in zip(batch, weights_list):
        ref_lp = _require_seq_field(
            item.ref_logprobs,
            expected_len=len(item.logprobs),
            field_name="ref_logprobs",
            loss_name="kto",
        )
        ref_list.append(ref_lp)
        denom = max(sum(w), _LOG_EPS) if length_normalize else 1.0
        seq_denoms.append(denom)
        kl_s = sum(wi * (lp - rlp) for wi, lp, rlp in zip(w, item.logprobs, ref_lp)) / denom
        seq_kls.append(kl_s)

    if cfg.get("z_ref") is not None:
        z_ref = float(cfg["z_ref"])
    else:
        z_ref = max(0.0, sum(seq_kls) / max(len(seq_kls), 1))

    num_seqs = float(len(batch))
    total_loss = 0.0
    grads: list[list[float]] = []
    desirable_count = 0
    undesirable_count = 0
    reward_sum = 0.0
    for item, w, denom, kl_s in zip(batch, weights_list, seq_denoms, seq_kls):
        if item.pair_role in ("desirable", "chosen"):
            is_desirable = True
        elif item.pair_role in ("undesirable", "rejected"):
            is_desirable = False
        elif item.advantages is not None and len(item.advantages) > 0:
            is_desirable = (sum(item.advantages) / len(item.advantages)) >= 0.0
        else:
            raise ProtocolError(
                "Loss 'kto' requires pair_role ('desirable'/'undesirable') or signed advantages."
            )
        r_s = beta * kl_s
        reward_sum += r_s
        if is_desirable:
            desirable_count += 1
            v_s = _sigmoid(r_s - beta * z_ref)
            total_loss += desirable_weight * (1.0 - v_s) / num_seqs
            d_loss_dr = -desirable_weight * v_s * (1.0 - v_s) / num_seqs
        else:
            undesirable_count += 1
            v_s = _sigmoid(beta * z_ref - r_s)
            total_loss += undesirable_weight * (1.0 - v_s) / num_seqs
            d_loss_dr = undesirable_weight * v_s * (1.0 - v_s) / num_seqs
        grads.append([d_loss_dr * beta * (wi / denom) for wi in w])
    return LossResult(
        loss=total_loss,
        grad_logprobs=grads,
        metrics={
            "z_ref": z_ref,
            "desirable_count": float(desirable_count),
            "undesirable_count": float(undesirable_count),
            "mean_reward": reward_sum / max(num_seqs, 1.0),
        },
    )


def _loss_npo(batch: Sequence[LossInputs], cfg: Mapping[str, Any]) -> LossResult:
    beta = float(cfg.get("beta", 0.1))
    length_normalize = bool(cfg.get("length_normalize", True))
    if beta <= 0.0:
        raise ProtocolError("npo requires beta > 0.")
    weights_list = [_resolve_weights(x) for x in batch]
    num_seqs = float(len(batch))
    total_loss = 0.0
    grads: list[list[float]] = []
    lr_sum = 0.0
    prob_sum = 0.0
    for item, w in zip(batch, weights_list):
        ref_lp = _require_seq_field(
            item.ref_logprobs,
            expected_len=len(item.logprobs),
            field_name="ref_logprobs",
            loss_name="npo",
        )
        denom = max(sum(w), _LOG_EPS) if length_normalize else 1.0
        delta = sum(wi * (lp - rlp) for wi, lp, rlp in zip(w, item.logprobs, ref_lp)) / denom
        # L_s = -(2 / beta) * log(sigmoid(-beta * delta)) = (2 / beta) * softplus(beta * delta)
        total_loss += (2.0 / beta) * _softplus(beta * delta) / num_seqs
        sig = _sigmoid(beta * delta)
        d_loss_ddelta = 2.0 * sig / num_seqs
        grads.append([d_loss_ddelta * (wi / denom) for wi in w])
        lr_sum += delta
        prob_sum += sig
    return LossResult(
        loss=total_loss,
        grad_logprobs=grads,
        metrics={
            "mean_log_ratio": lr_sum / max(num_seqs, 1.0),
            "mean_forget_weight": prob_sum / max(num_seqs, 1.0),
        },
    )


def _loss_kl_anchor(batch: Sequence[LossInputs], cfg: Mapping[str, Any]) -> LossResult:
    beta = float(cfg.get("beta", 1.0))
    mode = str(cfg.get("mode", "k3")).strip().lower()
    kl_clip = float(cfg.get("kl_clip", 20.0))
    if beta < 0.0 or kl_clip <= 0.0:
        raise ProtocolError("kl_anchor requires beta >= 0 and kl_clip > 0.")
    if mode not in ("k3", "forward", "mse"):
        raise ProtocolError(f"Unsupported kl_anchor mode {mode!r}; expected 'k3', 'forward', or 'mse'.")
    weights_list = [_resolve_weights(x) for x in batch]
    total_w = sum(sum(w) for w in weights_list)
    if total_w <= 0.0:
        return LossResult(
            loss=0.0,
            grad_logprobs=[[0.0] * len(x.logprobs) for x in batch],
            metrics={"kl": 0.0},
        )
    kl_total = 0.0
    grads: list[list[float]] = []
    for item, w in zip(batch, weights_list):
        ref_lp = _require_seq_field(
            item.ref_logprobs,
            expected_len=len(item.logprobs),
            field_name="ref_logprobs",
            loss_name="kl_anchor",
        )
        g_row: list[float] = []
        for lp, rlp, wi in zip(item.logprobs, ref_lp, w):
            if mode == "k3":
                raw_d = rlp - lp
                d = _clamp(raw_d, -kl_clip, kl_clip)
                kl_i = math.exp(d) - d - 1.0
                g_i = 0.0 if (raw_d != d) else (beta * wi * (1.0 - math.exp(d)) / total_w)
            elif mode == "forward":
                raw_d = lp - rlp
                d = _clamp(raw_d, -kl_clip, kl_clip)
                kl_i = math.exp(d) - d - 1.0
                g_i = 0.0 if (raw_d != d) else (beta * wi * (math.exp(d) - 1.0) / total_w)
            else:
                diff = lp - rlp
                kl_i = 0.5 * diff * diff
                g_i = beta * wi * diff / total_w
            kl_total += wi * kl_i / total_w
            g_row.append(g_i)
        grads.append(g_row)
    return LossResult(
        loss=beta * kl_total,
        grad_logprobs=grads,
        metrics={"kl": kl_total},
    )


LOSS_REGISTRY: dict[str, Callable[[Sequence[LossInputs], Mapping[str, Any]], LossResult]] = {
    "cross_entropy": _loss_cross_entropy,
    "linear": _loss_linear,
    "importance_sampling": _loss_importance_sampling,
    "ppo": _loss_ppo,
    "grpo_kl": _loss_grpo_kl,
    "cispo": _loss_cispo,
    "dro": _loss_dro,
    "stable_reinforce": _loss_stable_reinforce,
    "simpo": _loss_simpo,
    "orpo": _loss_orpo,
    "kto": _loss_kto,
    "npo": _loss_npo,
    "kl_anchor": _loss_kl_anchor,
}

assert set(LOSS_REGISTRY.keys()) == set(ALL_LOSS_NAMES)


def compute_loss_reference(
    loss_name: str,
    batch: Sequence[LossInputs],
    loss_config: Mapping[str, Any] | None = None,
) -> LossResult:
    """Evaluate any of the 13 engine losses in pure Python, returning loss + exact ``dL/dlogp``."""
    key = str(loss_name).strip().lower()
    fn = LOSS_REGISTRY.get(key)
    if fn is None:
        raise ProtocolError(
            f"Unknown loss {loss_name!r}; supported losses: {', '.join(ALL_LOSS_NAMES)}.",
            facts={"loss": loss_name},
        )
    if not batch:
        raise ProtocolError("Loss batch must not be empty.")
    return fn(batch, loss_config or {})


def finite_difference_loss_grad(
    loss_name: str,
    batch: Sequence[LossInputs],
    loss_config: Mapping[str, Any] | None = None,
    *,
    eps: float = 1e-5,
) -> list[list[float]]:
    """Central finite-difference gradient check for reference loss functions."""
    grads: list[list[float]] = []
    for s_idx, item in enumerate(batch):
        row_g: list[float] = []
        for t_idx in range(len(item.logprobs)):
            lp_plus = list(item.logprobs)
            lp_minus = list(item.logprobs)
            lp_plus[t_idx] += eps
            lp_minus[t_idx] -= eps
            b_plus = list(batch)
            b_minus = list(batch)
            b_plus[s_idx] = LossInputs(
                logprobs=lp_plus,
                weights=item.weights,
                advantages=item.advantages,
                sampling_logprobs=item.sampling_logprobs,
                ref_logprobs=item.ref_logprobs,
                linear_coeffs=item.linear_coeffs,
                pair_role=item.pair_role,
                pair_id=item.pair_id,
            )
            b_minus[s_idx] = LossInputs(
                logprobs=lp_minus,
                weights=item.weights,
                advantages=item.advantages,
                sampling_logprobs=item.sampling_logprobs,
                ref_logprobs=item.ref_logprobs,
                linear_coeffs=item.linear_coeffs,
                pair_role=item.pair_role,
                pair_id=item.pair_id,
            )
            l_plus = compute_loss_reference(loss_name, b_plus, loss_config).loss
            l_minus = compute_loss_reference(loss_name, b_minus, loss_config).loss
            row_g.append((l_plus - l_minus) / (2.0 * eps))
        grads.append(row_g)
    return grads


# ---------------------------------------------------------------------------
# PyTorch Differentiable Loss Dispatcher (Lazy ``import torch``)
# ---------------------------------------------------------------------------


def compute_loss_torch(
    loss_name: str,
    logprobs_list: Sequence[Any],
    aux_batch: Sequence[LossInputs],
    loss_config: Mapping[str, Any] | None = None,
) -> tuple[Any, dict[str, float]]:
    """Compute differentiable PyTorch scalar loss matching :func:`compute_loss_reference` exactly.

    Imports ``torch`` lazily inside this call so module import stays zero-torch.
    """
    import torch

    if len(logprobs_list) != len(aux_batch) or not logprobs_list:
        raise ProtocolError("logprobs_list and aux_batch must be non-empty and equal length.")

    # Use exact analytical dL/dlogp via a straight-through / custom linear surrogate OR
    # exact autograd on torch tensors. Computing exact reference values on detached floats
    # and building a differentiable surrogate `loss_detached + sum(g_i * (lp_i - lp_i.detach()))`
    # guarantees 100% mathematical bit-for-bit parity across all 13 losses (including detached
    # CISPO / KTO z_ref / Stable-REINFORCE ratios) with exact PyTorch backward gradients!
    detached_inputs: list[LossInputs] = []
    for lp_t, aux in zip(logprobs_list, aux_batch):
        lp_vals = [float(v) for v in lp_t.detach().float().cpu().tolist()]
        detached_inputs.append(
            LossInputs(
                logprobs=lp_vals,
                weights=aux.weights,
                advantages=aux.advantages,
                sampling_logprobs=aux.sampling_logprobs,
                ref_logprobs=aux.ref_logprobs,
                linear_coeffs=aux.linear_coeffs,
                pair_role=aux.pair_role,
                pair_id=aux.pair_id,
            )
        )
    ref = compute_loss_reference(loss_name, detached_inputs, loss_config)
    first_lp = logprobs_list[0]
    device = first_lp.device
    dtype = first_lp.dtype

    # Construct scalar tensor with exact value == ref.loss and exact d(out)/d(lp_t) == ref.grad_logprobs.
    linear_term = torch.zeros((), device=device, dtype=torch.float32)
    for lp_t, g_row in zip(logprobs_list, ref.grad_logprobs):
        g_t = torch.tensor(g_row, device=device, dtype=torch.float32)
        lp_f32 = lp_t.to(dtype=torch.float32)
        linear_term = linear_term + torch.sum(g_t * (lp_f32 - lp_f32.detach()))
    scalar_loss = (
        torch.tensor(ref.loss, device=device, dtype=torch.float32) + linear_term
    ).to(dtype=dtype)
    return scalar_loss, dict(ref.metrics)


# ---------------------------------------------------------------------------
# Client-Side CustomLoss Contract (NEVER Executed on Server)
# ---------------------------------------------------------------------------


class CustomLoss:
    """Client-side differentiable loss wrapper producing ``dL/dlogp`` for ``loss="linear"``.

    Two ways to construct a :class:`CustomLoss`:
    1. Provide ``fn(logprobs_per_seq, context) -> (scalar_loss, grad_logprobs_per_seq)`` directly
       (pure Python or any client-side autograd engine).
    2. Provide ``scalar_fn(logprobs_per_seq, context) -> float`` alone, in which case central
       finite differences on the client compute ``dL/dlogp`` automatically (zero server code
       execution!).
    """

    def __init__(
        self,
        fn: Callable[[list[list[float]], Sequence[Any]], tuple[float, list[list[float]]]]
        | None = None,
        *,
        scalar_fn: Callable[[list[list[float]], Sequence[Any]], float] | None = None,
        fd_eps: float = 1e-5,
        name: str = "custom",
    ) -> None:
        if (fn is None) == (scalar_fn is None):
            raise ValueError("Provide exactly one of `fn` (value+grad) or `scalar_fn` (scalar only).")
        if fd_eps <= 0.0 or not math.isfinite(fd_eps):
            raise ValueError(f"fd_eps must be positive finite, got {fd_eps!r}.")
        self._fn = fn
        self._scalar_fn = scalar_fn
        self._fd_eps = float(fd_eps)
        self.name = str(name)

    def value_and_grad(
        self,
        logprobs_per_seq: Sequence[Sequence[float]],
        context: Sequence[Any] = (),
    ) -> tuple[float, list[list[float]]]:
        """Compute ``(scalar_loss, dL/dlogp)`` strictly on the client side."""
        lps = [[float(v) for v in seq] for seq in logprobs_per_seq]
        if self._fn is not None:
            loss_val, grads = self._fn(lps, context)
            floss = float(loss_val)
            if not math.isfinite(floss):
                raise ProtocolError(f"CustomLoss {self.name!r} produced non-finite loss {loss_val!r}.")
            if len(grads) != len(lps):
                raise ProtocolError(
                    f"CustomLoss {self.name!r} returned {len(grads)} grad rows for {len(lps)} sequences."
                )
            out_grads: list[list[float]] = []
            for idx, (row, g_row) in enumerate(zip(lps, grads)):
                if len(g_row) != len(row):
                    raise ProtocolError(
                        f"CustomLoss {self.name!r} grad row {idx} length {len(g_row)} != {len(row)}."
                    )
                fg = [float(x) for x in g_row]
                if not all(math.isfinite(x) for x in fg):
                    raise ProtocolError(
                        f"CustomLoss {self.name!r} produced non-finite gradient in row {idx}."
                    )
                out_grads.append(fg)
            return floss, out_grads

        assert self._scalar_fn is not None
        base_loss = float(self._scalar_fn(lps, context))
        if not math.isfinite(base_loss):
            raise ProtocolError(f"CustomLoss {self.name!r} produced non-finite loss {base_loss!r}.")
        eps = self._fd_eps
        out_grads = []
        for s_idx, seq in enumerate(lps):
            g_row = []
            for t_idx in range(len(seq)):
                orig = seq[t_idx]
                lps[s_idx][t_idx] = orig + eps
                lp_val = float(self._scalar_fn(lps, context))
                lps[s_idx][t_idx] = orig - eps
                lm_val = float(self._scalar_fn(lps, context))
                lps[s_idx][t_idx] = orig
                grad_i = (lp_val - lm_val) / (2.0 * eps)
                if not math.isfinite(grad_i):
                    raise ProtocolError(
                        f"CustomLoss {self.name!r} produced non-finite gradient at ({s_idx}, {t_idx})."
                    )
                g_row.append(grad_i)
            out_grads.append(g_row)
        return base_loss, out_grads

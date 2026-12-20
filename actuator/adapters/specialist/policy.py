"""Pure-stdlib policy, calibration, metrics, split, Ship-Gate, and bundle-integrity primitives
for Actuator specialist workflows (``decision`` and ``router``).

Zero third-party imports (zero ``torch``, zero ``numpy``) so runtime handles, CLI dry-runs,
and receipt/manifest verification stay fast and dependency-free.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TypeAlias

from actuator.errors import ActuatorRefusal

PolicyKind: TypeAlias = Literal["utility", "threshold"]
RouterRow: TypeAlias = tuple[Mapping[str, float], Mapping[str, float]] | Mapping[str, Any]

BUNDLE_MANIFEST_SCHEMA = "actuator.specialist-bundle/v1"
BUNDLE_MANIFEST_FILENAME = "bundle_manifest.json"

MIN_ROUTER_COMPLETE_GROUPS = 10
"""Minimum untouched complete counterfactual prompt groups required before a router run can certify."""

_NEVER = math.inf
_UNSET: Any = object()
_CHUNK_BYTES = 1024 * 1024

# 121-point log-spaced calibration grid on [0.05, 20.0] guaranteed to include 1.0.
_LOG_LO = math.log(0.05)
_LOG_HI = math.log(20.0)
_RAW_GRID = [math.exp(_LOG_LO + (_LOG_HI - _LOG_LO) * i / 120.0) for i in range(121)]
if all(abs(t - 1.0) > 1e-12 for t in _RAW_GRID):
    _RAW_GRID.append(1.0)
TEMP_GRID: tuple[float, ...] = tuple(sorted(_RAW_GRID))


# ---------------------------------------------------------------------------
# Typed Specialist Exceptions (NEVER swallowed by runtime fail-open fallbacks)
# ---------------------------------------------------------------------------


class SpecialistError(ActuatorRefusal):
    """Base typed error for specialist bundle loading, contract checks, and verification."""


class IntegrityError(SpecialistError):
    """Raised when a specialist bundle fails SHA-256 or manifest integrity verification."""

    def __init__(self, message: str, *, facts: Mapping[str, Any] | None = None) -> None:
        super().__init__(message, code="specialist_bundle_integrity_error", facts=facts)


class ContractMismatch(SpecialistError):
    """Raised when caller schema, candidates, fallback, or tokenizer contract drifts from a bundle."""

    def __init__(
        self,
        message: str,
        *,
        errors: Sequence[str] = (),
        facts: Mapping[str, Any] | None = None,
    ) -> None:
        merged_facts = dict(facts or {})
        if errors:
            merged_facts.setdefault("errors", list(errors))
        super().__init__(message, code="specialist_contract_mismatch", facts=merged_facts or None)
        self.errors = tuple(str(e) for e in errors)


# ---------------------------------------------------------------------------
# Basic math & validation helpers
# ---------------------------------------------------------------------------


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _validate_positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number.")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a positive finite number.")
    return out


def _validate_non_negative_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite number.")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number.")
    return out


def _normalize_costs(costs: Mapping[str, float]) -> dict[str, float]:
    return {str(k): _validate_non_negative_finite(v, f"pricing[{k!r}]") for k, v in costs.items()}


def _round_opt(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    fval = float(value)
    return None if not math.isfinite(fval) else round(fval, digits)


# ---------------------------------------------------------------------------
# Temperature calibration & classification/ordinal metrics (pure stdlib)
# ---------------------------------------------------------------------------


def fit_temperature(
    loss_fn: Callable[[float], float],
    *,
    grid: Sequence[float] = TEMP_GRID,
) -> float:
    """Grid-search temperature ``T > 0`` minimizing ``loss_fn(T)`` (ties favor ``1.0``)."""
    best_t = 1.0
    best_loss = math.inf
    for raw_t in grid:
        t = float(raw_t)
        if not math.isfinite(t) or t <= 0.0:
            continue
        loss = float(loss_fn(t))
        if not math.isfinite(loss):
            continue
        if loss < best_loss - 1e-12 or (
            abs(loss - best_loss) <= 1e-12 and abs(t - 1.0) < abs(best_t - 1.0)
        ):
            best_loss = loss
            best_t = t
    return best_t


def expected_calibration_error(
    confidences: Sequence[float],
    correctness: Sequence[float],
    *,
    bins: int = 10,
) -> float:
    """Weighted 10-bin Expected Calibration Error (ECE)."""
    n = len(confidences)
    if n == 0 or len(correctness) != n:
        return 0.0
    sums = [[0.0, 0.0, 0] for _ in range(bins)]
    for raw_c, raw_y in zip(confidences, correctness, strict=True):
        c = min(1.0, max(0.0, float(raw_c)))
        y = float(raw_y)
        idx = min(bins - 1, int(c * bins))
        sums[idx][0] += c
        sums[idx][1] += y
        sums[idx][2] += 1
    ece = 0.0
    for sp, so, count in sums:
        if count > 0:
            ece += (count / n) * abs((sp / count) - (so / count))
    return ece


def calibration_bins_10(
    predicted: Sequence[float],
    observed: Sequence[float],
    *,
    bins: int = 10,
) -> list[dict[str, Any]]:
    """10-bin reliability diagram (non-empty equal-width bins on ``[0, 1]``)."""
    sums = [[0.0, 0.0, 0] for _ in range(bins)]
    for raw_p, raw_o in zip(predicted, observed, strict=True):
        p = min(1.0, max(0.0, float(raw_p)))
        o = float(raw_o)
        idx = min(bins - 1, int(p * bins))
        sums[idx][0] += p
        sums[idx][1] += o
        sums[idx][2] += 1
    return [
        {
            "lo": round(i / bins, 2),
            "hi": round((i + 1) / bins, 2),
            "count": count,
            "mean_predicted": _round_opt(sp / count, 4),
            "mean_observed": _round_opt(so / count, 4),
        }
        for i, (sp, so, count) in enumerate(sums)
        if count > 0
    ]


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Area under the ROC curve (ties count half); returns ``None`` unless both classes occur."""
    pos = [float(s) for s, y in zip(scores, labels, strict=True) if int(y)]
    neg = [float(s) for s, y in zip(scores, labels, strict=True) if not int(y)]
    if not pos or not neg:
        return None
    ranked = sorted(float(s) for s in scores)
    rank_map: dict[float, float] = {}
    i = 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j] == ranked[i]:
            j += 1
        rank_map[ranked[i]] = (i + j + 1) / 2.0
        i = j
    total = sum(rank_map[s] for s in pos)
    return (total - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def quadratic_weighted_kappa(
    truth: Sequence[int],
    predicted: Sequence[int],
    levels: int,
) -> float | None:
    """Cohen's quadratic weighted kappa (QWK); returns ``None`` when denominator is 0."""
    n = len(truth)
    if n == 0 or levels < 2 or len(predicted) != n:
        return None
    observed = [[0.0] * levels for _ in range(levels)]
    row_sums = [0.0] * levels
    col_sums = [0.0] * levels
    for a, b in zip(truth, predicted, strict=True):
        ia = max(0, min(levels - 1, int(a)))
        ib = max(0, min(levels - 1, int(b)))
        observed[ia][ib] += 1.0
        row_sums[ia] += 1.0
        col_sums[ib] += 1.0
    denom_sq = float((levels - 1) ** 2)
    num = 0.0
    den = 0.0
    for i in range(levels):
        for j in range(levels):
            w = ((i - j) ** 2) / denom_sq
            exp_ij = (row_sums[i] * col_sums[j]) / n
            num += w * observed[i][j]
            den += w * exp_ij
    if den <= 0.0:
        return None
    return 1.0 - (num / den)


def per_class_report(
    truth: Sequence[str],
    predicted: Sequence[str],
    options: Sequence[str],
) -> dict[str, Any]:
    """Accuracy, macro-F1, and per-option precision/recall/F1/support."""
    n = len(truth)
    correct = sum(1 for t, p in zip(truth, predicted, strict=True) if t == p)
    per_option: dict[str, dict[str, Any]] = {}
    f1s: list[float] = []
    for opt in options:
        tp = sum(1 for t, p in zip(truth, predicted, strict=True) if t == opt and p == opt)
        fp = sum(1 for t, p in zip(truth, predicted, strict=True) if t != opt and p == opt)
        fn = sum(1 for t, p in zip(truth, predicted, strict=True) if t == opt and p != opt)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        per_option[opt] = {
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "support": support,
        }
        if support > 0:
            f1s.append(f1)
    macro_f1 = (sum(f1s) / len(f1s)) if f1s else 0.0
    return {
        "accuracy": (correct / n) if n else 0.0,
        "macro_f1": macro_f1,
        "per_option": per_option,
    }


def _binary_f1(probs: Sequence[float], labels: Sequence[int], threshold: float) -> tuple[float, float, float]:
    tp = fp = fn = 0
    for p, y in zip(probs, labels, strict=True):
        pred = 1 if float(p) >= threshold else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 1:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return f1, prec, rec


def recommended_noul_threshold(
    probs: Sequence[float],
    labels: Sequence[int],
) -> dict[str, Any]:
    """Find the F1-maximizing probability threshold for ``noul`` alongside default ``0.5``."""
    p_list = [float(p) for p in probs]
    y_list = [int(y) for y in labels]
    default_f1, default_prec, default_rec = _binary_f1(p_list, y_list, 0.5)
    candidates = sorted({0.5, *[round(i / 100.0, 2) for i in range(5, 96)], *p_list})
    best_th = 0.5
    best_f1, best_prec, best_rec = default_f1, default_prec, default_rec
    for th in candidates:
        if not (0.0 < th < 1.0):
            continue
        f1, prec, rec = _binary_f1(p_list, y_list, th)
        if f1 > best_f1 + 1e-12 or (
            abs(f1 - best_f1) <= 1e-12 and abs(th - 0.5) < abs(best_th - 0.5)
        ):
            best_th, best_f1, best_prec, best_rec = th, f1, prec, rec
    return {
        "threshold": round(best_th, 4),
        "f1": round(best_f1, 6),
        "precision": round(best_prec, 6),
        "recall": round(best_rec, 6),
        "default_threshold": 0.5,
        "default_f1": round(default_f1, 6),
        "default_precision": round(default_prec, 6),
        "default_recall": round(default_rec, 6),
    }


def decision_question_metrics(
    kind: str,
    options: Sequence[str],
    probs: Sequence[Any],
    y: Sequence[float],
    *,
    nll_value: float | None = None,
    recommended_threshold_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute held-out metrics for one decision question (``noul`` / ``choice`` / ``score``)."""
    n = len(y)
    if n == 0:
        return {"type": kind, "examples": 0, "nll": nll_value}
    if kind == "noul":
        p = [float(v) for v in probs]
        labels = [float(v) for v in y]
        hard = [1 if v >= 0.5 else 0 for v in labels]
        confidence = [max(v, 1.0 - v) for v in p]
        correct = [1.0 if (v >= 0.5) == bool(t) else 0.0 for v, t in zip(p, hard, strict=True)]
        preds_str = ["true" if v >= 0.5 else "false" for v in p]
        truth_str = ["true" if t else "false" for t in hard]
        cls_rep = per_class_report(truth_str, preds_str, ("true", "false"))
        brier = sum((v - t) ** 2 for v, t in zip(p, labels, strict=True)) / n
        rec_th = (
            dict(recommended_threshold_info)
            if recommended_threshold_info is not None
            else recommended_noul_threshold(p, hard)
        )
        return {
            "type": "noul",
            "examples": n,
            "accuracy": sum(correct) / n,
            "brier": brier,
            "auroc": auroc(p, hard),
            "ece": expected_calibration_error(confidence, correct),
            "nll": nll_value,
            "macro_f1": cls_rep["macro_f1"],
            "per_option": cls_rep["per_option"],
            "calibration_bins": calibration_bins_10(p, labels),
            "default_threshold": 0.5,
            "recommended_threshold": rec_th,
        }

    prob_rows = [[float(x) for x in row] for row in probs]
    truth = [int(v) for v in y]
    preds = [max(range(len(row)), key=lambda i: row[i]) for row in prob_rows]
    cls_rep = per_class_report([options[t] for t in truth], [options[p] for p in preds], options)
    top_conf = [max(row) for row in prob_rows]
    hit_flags = [1.0 if p == t else 0.0 for p, t in zip(preds, truth, strict=True)]
    brier = (
        sum(
            sum((row[j] - (1.0 if j == t else 0.0)) ** 2 for j in range(len(row)))
            for row, t in zip(prob_rows, truth, strict=True)
        )
        / n
    )
    report: dict[str, Any] = {
        "type": kind,
        "examples": n,
        "accuracy": cls_rep["accuracy"],
        "brier": brier,
        "ece": expected_calibration_error(top_conf, hit_flags),
        "nll": nll_value,
        "macro_f1": cls_rep["macro_f1"],
        "per_option": cls_rep["per_option"],
        "calibration_bins": calibration_bins_10(top_conf, hit_flags),
    }
    if kind == "score":
        expected = [sum(idx * p_val for idx, p_val in enumerate(row)) for row in prob_rows]
        report["mae"] = sum(abs(e - t) for e, t in zip(expected, truth, strict=True)) / n
        rounded = [min(len(options) - 1, max(0, int(round(e)))) for e in expected]
        report["qwk"] = quadratic_weighted_kappa(truth, rounded, len(options))
    return report


# ---------------------------------------------------------------------------
# Bootstrap CI for router quality_drop (pure stdlib, 1000 resamples default)
# ---------------------------------------------------------------------------


def bootstrap_quality_drop_ci(
    fallback_scores: Sequence[float],
    routed_scores: Sequence[float],
    *,
    resamples: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Seeded paired bootstrap 95% CI on ``mean(fallback_score - routed_score)``."""
    n = len(fallback_scores)
    if n == 0 or len(routed_scores) != n:
        return {
            "mean": None,
            "ci_low": None,
            "ci_high": None,
            "resamples": resamples,
            "n": n,
        }
    deltas = [float(fb) - float(rt) for fb, rt in zip(fallback_scores, routed_scores, strict=True)]
    point = sum(deltas) / n
    if n == 1:
        return {
            "mean": point,
            "ci_low": point,
            "ci_high": point,
            "resamples": resamples,
            "n": 1,
        }
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(resamples):
        s = 0.0
        for _ in range(n):
            s += deltas[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    lo_idx = max(0, min(resamples - 1, int(math.floor((alpha / 2.0) * resamples))))
    hi_idx = max(0, min(resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * resamples)) - 1))
    return {
        "mean": point,
        "ci_low": boot_means[lo_idx],
        "ci_high": boot_means[hi_idx],
        "resamples": resamples,
        "n": n,
    }


# ---------------------------------------------------------------------------
# Router policy, exact upper-envelope lambda sweep, threshold fallback & Pareto
# ---------------------------------------------------------------------------


def _unpack_rows(rows: Sequence[RouterRow]) -> list[tuple[dict[str, float], dict[str, float]]]:
    out: list[tuple[dict[str, float], dict[str, float]]] = []
    for row in rows:
        if isinstance(row, Mapping):
            probs_raw = row.get("probs")
            scores_raw = row.get("scores")
            if not isinstance(probs_raw, Mapping) or not isinstance(scores_raw, Mapping):
                raise ValueError("Mapping row must contain 'probs' and 'scores' mappings.")
            out.append(
                (
                    {str(k): float(v) for k, v in probs_raw.items()},
                    {str(k): float(v) for k, v in scores_raw.items()},
                )
            )
        else:
            probs_raw, scores_raw = row
            out.append(
                (
                    {str(k): float(v) for k, v in probs_raw.items()},
                    {str(k): float(v) for k, v in scores_raw.items()},
                )
            )
    return out


def _validate_prob(value: Any, model: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Probability for {model!r} must be a finite number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Probability for {model!r} must be a finite number, got {value!r}.")
    return fval


def _route_threshold(
    probs: Mapping[str, float],
    order: Sequence[str],
    fallback: str,
    threshold: float,
) -> str:
    if isinstance(threshold, bool) or math.isnan(float(threshold)) or float(threshold) == -math.inf:
        raise ValueError(
            f"threshold must be a finite number (or +inf for never offload), got {threshold!r}."
        )
    for model in order:
        if _validate_prob(probs[model], model) >= threshold:
            return model
    return fallback


def _route_utility(
    probs: Mapping[str, float],
    order: Sequence[str],
    fallback: str,
    costs: Mapping[str, float],
    lam: float | None,
) -> str:
    if lam is None:
        return fallback
    pool = [*order, fallback]
    validated = {m: _validate_prob(probs[m], m) for m in pool}
    order_idx = {m: i for i, m in enumerate(order)}
    return max(
        pool,
        key=lambda m: (
            validated[m] - lam * costs[m],
            -costs[m],
            1 if m == fallback else 0,
            -order_idx.get(m, len(order)),
        ),
    )


def _prompt_upper_envelope(
    probs: Mapping[str, float],
    pool: Sequence[str],
    costs: Mapping[str, float],
    fallback: str,
    order_idx: Mapping[str, int],
) -> list[tuple[str, float]]:
    """Exact upper envelope of linear utility functions ``f_m(lambda) = p_m - lambda * cost_m``."""
    best_at_cost: dict[float, str] = {}
    for m in pool:
        c = costs[m]
        prev = best_at_cost.get(c)
        if prev is None or (
            probs[m],
            1 if m == fallback else 0,
            -order_idx.get(m, len(pool)),
        ) > (
            probs[prev],
            1 if prev == fallback else 0,
            -order_idx.get(prev, len(pool)),
        ):
            best_at_cost[c] = m
    ordered = [best_at_cost[c] for c in sorted(best_at_cost, reverse=True)]
    stack: list[tuple[str, float]] = []
    for m in ordered:
        while stack:
            prev_m, prev_start = stack[-1]
            x = (probs[prev_m] - probs[m]) / (costs[prev_m] - costs[m])
            if x <= 0.0 or x <= prev_start:
                stack.pop()
            else:
                break
        start = (
            0.0
            if not stack
            else (probs[stack[-1][0]] - probs[m]) / (costs[stack[-1][0]] - costs[m])
        )
        stack.append((m, start))
    return stack


def _utility_sweep_points(
    rows: list[tuple[dict[str, float], dict[str, float]]],
    order: Sequence[str],
    fallback: str,
    costs: Mapping[str, float],
    candidates: Sequence[str],
) -> list[dict[str, Any]]:
    """Sweep every exact breakpoint interval induced by prompt upper envelopes."""
    pool = [*order, fallback]
    order_idx = {m: i for i, m in enumerate(order)}
    n = len(rows)
    fallback_cost = costs[fallback]
    fallback_q_sum = sum(scores[fallback] for _, scores in rows)
    fallback_q = fallback_q_sum / n

    points: list[dict[str, Any]] = [
        {
            "policy": "utility",
            "lambda": None,
            "threshold": None,
            "quality": fallback_q,
            "routed_quality": fallback_q,
            "fallback_quality": fallback_q,
            "quality_drop": 0.0,
            "offload_rate": 0.0,
            "cost_savings_pct": 0.0 if fallback_cost > 0.0 else None,
            "routed_shares": {m: (1.0 if m == fallback else 0.0) for m in candidates},
        }
    ]

    current: list[str] = []
    events: list[tuple[float, int, str]] = []
    for idx, (probs, _) in enumerate(rows):
        env = _prompt_upper_envelope(probs, pool, costs, fallback, order_idx)
        current.append(env[0][0])
        for model, bp in env[1:]:
            if math.isfinite(bp) and bp > 0.0:
                events.append((bp, idx, model))
    events.sort(key=lambda e: e[0])

    unique_bps = sorted({e[0] for e in events})
    lambdas: list[float] = [0.0]
    for i in range(len(unique_bps) - 1):
        mid = 0.5 * (unique_bps[i] + unique_bps[i + 1])
        if unique_bps[i] < mid < unique_bps[i + 1]:
            lambdas.append(mid)
    if unique_bps:
        lambdas.append(unique_bps[-1] * 1.01 + 1e-9)

    routed_q_sum = sum(rows[i][1][current[i]] for i in range(n))
    cost_sum = sum(costs[current[i]] for i in range(n))
    offloaded = sum(1 for m in current if m != fallback)
    counts = {m: 0 for m in candidates}
    for m in current:
        counts[m] = counts.get(m, 0) + 1

    ev_idx = 0
    for lam in lambdas:
        while ev_idx < len(events) and events[ev_idx][0] < lam:
            _, row_i, new_m = events[ev_idx]
            old_m = current[row_i]
            if old_m != new_m:
                scores = rows[row_i][1]
                routed_q_sum += scores[new_m] - scores[old_m]
                cost_sum += costs[new_m] - costs[old_m]
                offloaded += int(new_m != fallback) - int(old_m != fallback)
                counts[old_m] -= 1
                counts[new_m] = counts.get(new_m, 0) + 1
                current[row_i] = new_m
            ev_idx += 1
        if offloaded == 0:
            mean_q, mean_c, drop = fallback_q, fallback_cost, 0.0
        else:
            mean_q = routed_q_sum / n
            mean_c = cost_sum / n
            drop = (fallback_q_sum - routed_q_sum) / n
        savings = (1.0 - mean_c / fallback_cost) if fallback_cost > 0.0 else None
        points.append(
            {
                "policy": "utility",
                "lambda": lam,
                "threshold": None,
                "quality": mean_q,
                "routed_quality": mean_q,
                "fallback_quality": fallback_q,
                "quality_drop": drop,
                "offload_rate": offloaded / n,
                "cost_savings_pct": savings,
                "routed_shares": {m: counts[m] / n for m in candidates},
            }
        )
    return points


def _pareto_frontier(
    points: list[dict[str, Any]],
    *,
    use_cost: bool,
    max_points: int | None = None,
) -> list[dict[str, Any]]:
    """Deduplicated non-dominated Pareto curve trading quality drop against savings/offload."""
    if not points:
        return []

    def value_of(pt: dict[str, Any]) -> float:
        if use_cost and pt["cost_savings_pct"] is not None:
            return float(pt["cost_savings_pct"])
        return float(pt["offload_rate"])

    ordered = sorted(
        points,
        key=lambda pt: (
            round(float(pt["quality_drop"]), 12),
            -round(value_of(pt), 12),
            0 if (pt["lambda"] is None and pt["threshold"] is None) else 1,
            float(pt["lambda"]) if pt["lambda"] is not None else -1.0,
            -(float(pt["threshold"]) if pt["threshold"] is not None else math.inf),
        ),
    )
    frontier: list[dict[str, Any]] = []
    best_val = -math.inf
    for pt in ordered:
        val = value_of(pt)
        if not frontier or val > best_val + 1e-12:
            if (
                frontier
                and abs(float(pt["quality_drop"]) - float(frontier[-1]["quality_drop"])) <= 1e-12
            ):
                frontier[-1] = pt
            else:
                frontier.append(pt)
            best_val = val

    if max_points is not None and len(frontier) > max_points:
        if max_points <= 1:
            return frontier[:max_points]
        idxs = sorted(
            {round(i * (len(frontier) - 1) / (max_points - 1)) for i in range(max_points)}
        )
        frontier = [frontier[i] for i in idxs]
    return frontier


class RouterPolicy:
    """Zero-dependency routing policy loaded from a router bundle's ``router_config.json``."""

    def __init__(
        self,
        *,
        candidates: Sequence[str],
        route_order: Sequence[str],
        fallback_model: str,
        policy: PolicyKind = "threshold",
        lambda_: float | None = None,
        threshold: float | None = None,
        temperature: float = 1.0,
        temperatures: Mapping[str, float] | None = None,
        pricing: Mapping[str, float] | None = None,
        max_quality_drop: float | None = None,
        calibrated: bool = False,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        cands = tuple(str(m) for m in candidates)
        if len(cands) < 2 or len(set(cands)) != len(cands):
            raise ValueError("candidates must contain at least 2 unique model identifiers.")
        fb = str(fallback_model)
        if fb not in cands:
            raise ValueError(f"fallback_model {fb!r} must be in candidates {list(cands)!r}.")
        if policy not in ("utility", "threshold"):
            raise ValueError(f"Unsupported router policy {policy!r}; expected 'utility' or 'threshold'.")
        temp = _validate_positive_finite(temperature, "temperature")
        per_temp: dict[str, float] = {m: temp for m in cands}
        if temperatures is not None:
            for m, t in temperatures.items():
                per_temp[str(m)] = _validate_positive_finite(t, f"temperatures[{m!r}]")
        lam_val = _validate_non_negative_finite(lambda_, "lambda") if lambda_ is not None else None
        th_val: float | None = None
        if threshold is not None:
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not math.isfinite(float(threshold))
            ):
                raise ValueError("threshold must be a finite number or None.")
            th_val = float(threshold)
        costs_val = _normalize_costs(pricing) if pricing is not None else None

        self.candidates: tuple[str, ...] = cands
        self.route_order: tuple[str, ...] = tuple(str(m) for m in route_order)
        self.fallback_model: str = fb
        self.policy: PolicyKind = policy
        self.lambda_: float | None = lam_val
        self.threshold: float | None = th_val
        self.temperature: float = temp
        self.temperatures: dict[str, float] = per_temp
        self.pricing: dict[str, float] | None = costs_val
        self.max_quality_drop: float | None = (
            float(max_quality_drop) if max_quality_drop is not None else None
        )
        self.calibrated: bool = bool(calibrated)
        self.config: dict[str, Any] = dict(config) if config is not None else {}

    @classmethod
    def from_config(cls, config_or_path: Mapping[str, Any] | str | Path) -> RouterPolicy:
        if isinstance(config_or_path, (str, Path)):
            path = Path(config_or_path)
            if path.is_dir():
                path = path / "router_config.json"
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, Mapping):
                raise ValueError(f"{path} must contain a JSON object.")
            cfg: Mapping[str, Any] = raw
        elif isinstance(config_or_path, Mapping):
            cfg = config_or_path
        else:
            raise TypeError("config_or_path must be a mapping, str, or Path.")

        candidates_raw = cfg.get("candidates")
        if (
            not isinstance(candidates_raw, Sequence)
            or isinstance(candidates_raw, (str, bytes))
            or len(candidates_raw) < 2
        ):
            raise ValueError("router_config must include a 'candidates' list with >= 2 models.")
        candidates = [str(m) for m in candidates_raw]
        fallback_raw = cfg.get("fallback_model")
        if not isinstance(fallback_raw, str) or not fallback_raw:
            raise ValueError("router_config must include 'fallback_model'.")
        order_raw = cfg.get("route_order")
        if order_raw is None:
            route_order = [m for m in candidates if m != fallback_raw]
        elif isinstance(order_raw, Sequence) and not isinstance(order_raw, (str, bytes)):
            route_order = [str(m) for m in order_raw]
        else:
            raise ValueError("'route_order' must be a list of candidate names.")

        policy_raw = cfg.get("policy", "threshold")
        if policy_raw not in ("utility", "threshold"):
            raise ValueError(
                f"Unsupported router policy {policy_raw!r}; expected 'utility' or 'threshold'."
            )
        policy: PolicyKind = "utility" if policy_raw == "utility" else "threshold"

        pricing_raw = cfg.get("pricing")
        pricing: Mapping[str, float] | None = None
        if pricing_raw is not None:
            if not isinstance(pricing_raw, Mapping):
                raise ValueError("'pricing' must be a mapping or null.")
            pricing = pricing_raw

        temps_raw = cfg.get("temperatures")
        temperatures: Mapping[str, float] | None = None
        if temps_raw is not None:
            if not isinstance(temps_raw, Mapping):
                raise ValueError("'temperatures' must be a mapping.")
            temperatures = temps_raw

        return cls(
            candidates=candidates,
            route_order=route_order,
            fallback_model=fallback_raw,
            policy=policy,
            lambda_=cfg.get("lambda"),
            threshold=cfg.get("threshold"),
            temperature=cfg.get("temperature", 1.0),
            temperatures=temperatures,
            pricing=pricing,
            max_quality_drop=cfg.get("max_quality_drop"),
            calibrated=bool(cfg.get("calibrated", False)),
            config=cfg,
        )

    def _effective_costs(self, costs: Mapping[str, float] | None) -> dict[str, float] | None:
        if costs is not None:
            return _normalize_costs(costs)
        return self.pricing

    def _require_complete_costs(self, costs: Mapping[str, float] | None) -> dict[str, float]:
        eff = self._effective_costs(costs)
        if eff is None:
            raise ValueError("Utility routing requires per-candidate pricing/costs.")
        missing = [m for m in (*self.route_order, self.fallback_model) if m not in eff]
        if missing:
            raise ValueError(f"Missing costs for candidates: {missing}.")
        return eff

    def probabilities(self, logits: Sequence[float] | Mapping[str, float]) -> dict[str, float]:
        """Convert raw head logits into calibrated per-candidate success probabilities."""
        if isinstance(logits, Mapping):
            missing = [m for m in self.candidates if m not in logits]
            if missing:
                raise KeyError(f"Missing logits for candidates: {missing}.")
            return {
                m: _sigmoid(float(logits[m]) / self.temperatures.get(m, self.temperature))
                for m in self.candidates
            }
        if len(logits) != len(self.candidates):
            raise ValueError(f"Expected {len(self.candidates)} logits, got {len(logits)}.")
        return {
            m: _sigmoid(float(z) / self.temperatures.get(m, self.temperature))
            for m, z in zip(self.candidates, logits, strict=True)
        }

    def route(
        self,
        probs: Mapping[str, float],
        *,
        lambda_: float | None = _UNSET,
        threshold: float | None = _UNSET,
        costs: Mapping[str, float] | None = None,
    ) -> str:
        """Choose the target model for one prompt given calibrated probabilities."""
        has_lam = lambda_ is not _UNSET
        has_th = threshold is not _UNSET
        if has_lam and has_th:
            raise ValueError("Pass at most one of lambda_ or threshold.")

        if has_th:
            if threshold is None:
                return self.fallback_model
            return _route_threshold(probs, self.route_order, self.fallback_model, float(threshold))

        if has_lam:
            if lambda_ is None:
                return self.fallback_model
            lam = _validate_non_negative_finite(lambda_, "lambda_")
            eff_costs = self._require_complete_costs(costs)
            return _route_utility(probs, self.route_order, self.fallback_model, eff_costs, lam)

        return self._route_configured(probs, self.route_order, self.fallback_model, costs)

    def _route_configured(
        self,
        probs: Mapping[str, float],
        order: Sequence[str],
        fallback: str,
        costs: Mapping[str, float] | None = None,
    ) -> str:
        if self.policy == "utility":
            if self.lambda_ is None:
                return fallback
            policy_costs = self._effective_costs(costs)
            if policy_costs is None:
                return fallback
            missing = [m for m in (*order, fallback) if m not in policy_costs]
            if missing:
                raise ValueError(f"Missing costs for candidates: {missing}.")
            return _route_utility(probs, order, fallback, policy_costs, self.lambda_)

        if self.threshold is None:
            return fallback
        return _route_threshold(probs, order, fallback, self.threshold)

    def decide(
        self,
        logits: Sequence[float] | Mapping[str, float],
        *,
        allowed: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Apply the configured policy to raw head logits, optionally restricted to ``allowed``."""
        probs = self.probabilities(logits)
        names = list(self.candidates) if allowed is None else [str(m) for m in allowed]
        if not names:
            raise ValueError("allowed must name at least one candidate.")
        if len(set(names)) != len(names):
            raise ValueError("allowed must not repeat a candidate.")
        unknown = [m for m in names if m not in probs]
        if unknown:
            raise ValueError(
                f"Unknown candidates {unknown}; this router was trained on {list(self.candidates)}."
            )

        offered = set(names)
        if offered == set(self.candidates):
            choice = self.route(probs)
        elif len(names) == 1:
            choice = names[0]
        else:
            if self.fallback_model in offered:
                fallback = self.fallback_model
            else:
                price = self.pricing or {}
                index = {m: i for i, m in enumerate(self.candidates)}
                fallback = max(names, key=lambda m: (probs[m], -price.get(m, 0.0), -index[m]))
            order = [m for m in self.route_order if m in offered and m != fallback]
            choice = self._route_configured(probs, order, fallback)
        return {
            "choice": choice,
            "confidence": probs[choice],
            "probabilities": {m: probs[m] for m in names},
        }

    def evaluate(
        self,
        rows: Sequence[RouterRow],
        *,
        lambda_: float | None = _UNSET,
        threshold: float | None = _UNSET,
        costs: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Evaluate routing metrics across complete-score rows of ``(probs, scores)``."""
        unpacked = _unpack_rows(rows)
        if not unpacked:
            return {
                "quality": None,
                "routed_quality": None,
                "fallback_quality": None,
                "oracle_quality": None,
                "quality_drop": None,
                "offload_rate": None,
                "cost_savings_pct": None,
                "routed_shares": {m: 0.0 for m in self.candidates},
            }

        eff_costs = self._effective_costs(costs)
        pool = (*self.route_order, self.fallback_model)
        has_all_costs = eff_costs is not None and all(m in eff_costs for m in pool)

        routed_q = 0.0
        fallback_q = 0.0
        oracle_q = 0.0
        deltas = 0.0
        offloaded = 0
        routed_cost = 0.0
        counts = {m: 0 for m in self.candidates}
        for probs, scores in unpacked:
            chosen = self.route(probs, lambda_=lambda_, threshold=threshold, costs=eff_costs)
            routed_q += scores[chosen]
            fallback_q += scores[self.fallback_model]
            oracle_q += max(scores[m] for m in pool)
            deltas += scores[self.fallback_model] - scores[chosen]
            offloaded += int(chosen != self.fallback_model)
            counts[chosen] = counts.get(chosen, 0) + 1
            if has_all_costs and eff_costs is not None:
                routed_cost += eff_costs[chosen]

        n = len(unpacked)
        mean_q = routed_q / n
        mean_fb = fallback_q / n
        mean_oracle = oracle_q / n
        savings: float | None = None
        if has_all_costs and eff_costs is not None and eff_costs[self.fallback_model] > 0.0:
            savings = 1.0 - (routed_cost / n) / eff_costs[self.fallback_model]

        return {
            "quality": mean_q,
            "routed_quality": mean_q,
            "fallback_quality": mean_fb,
            "oracle_quality": mean_oracle,
            "quality_drop": deltas / n,
            "offload_rate": offloaded / n,
            "cost_savings_pct": savings,
            "routed_shares": {m: counts[m] / n for m in self.candidates},
        }

    def sweep(
        self,
        rows: Sequence[RouterRow],
        *,
        costs: Mapping[str, float] | None = None,
        max_quality_drop: float | None = None,
        max_points: int | None = None,
    ) -> list[dict[str, Any]]:
        """Compute the deduplicated non-dominated Pareto curve across exact breakpoints or thresholds."""
        unpacked = _unpack_rows(rows)
        if not unpacked:
            return []

        eff_costs = self._effective_costs(costs)
        if self.policy == "utility":
            complete_costs = self._require_complete_costs(eff_costs)
            raw_points = _utility_sweep_points(
                unpacked, self.route_order, self.fallback_model, complete_costs, self.candidates
            )
            use_cost = True
        else:
            thresholds = sorted(
                {p[m] for p, _ in unpacked for m in self.route_order} | {_NEVER}, reverse=True
            )
            raw_points = []
            for th in thresholds:
                res = self.evaluate(unpacked, threshold=th, costs=eff_costs)
                raw_points.append(
                    {
                        "policy": "threshold",
                        "lambda": None,
                        "threshold": None if th == _NEVER else th,
                        **res,
                    }
                )
            use_cost = eff_costs is not None and all(
                m in eff_costs for m in (*self.route_order, self.fallback_model)
            )

        frontier = _pareto_frontier(raw_points, use_cost=use_cost, max_points=max_points)
        if max_quality_drop is not None:
            frontier = [
                pt for pt in frontier if float(pt["quality_drop"]) <= max_quality_drop + 1e-12
            ]
        return frontier

    def choose_lambda(
        self,
        rows: Sequence[RouterRow],
        *,
        max_quality_drop: float,
        costs: Mapping[str, float] | None = None,
    ) -> float | None:
        """Select the exact utility ``lambda`` maximizing ``cost_savings_pct`` within ``max_quality_drop``."""
        unpacked = _unpack_rows(rows)
        complete_costs = self._require_complete_costs(costs)
        if not unpacked or complete_costs[self.fallback_model] <= 0.0:
            return None

        best_lam: float | None = None
        best_savings = 0.0
        best_drop = 0.0
        for pt in _utility_sweep_points(
            unpacked, self.route_order, self.fallback_model, complete_costs, self.candidates
        ):
            lam = pt["lambda"]
            if lam is None:
                continue
            drop = float(pt["quality_drop"])
            savings = pt["cost_savings_pct"]
            if drop > max_quality_drop + 1e-12 or savings is None or float(savings) <= 1e-12:
                continue
            sav = float(savings)
            if best_lam is None or sav > best_savings + 1e-12:
                best_lam, best_savings, best_drop = float(lam), sav, drop
            elif abs(sav - best_savings) <= 1e-12:
                if drop < best_drop - 1e-12 or (
                    abs(drop - best_drop) <= 1e-12 and float(lam) < best_lam
                ):
                    best_lam, best_savings, best_drop = float(lam), sav, drop
        return best_lam

    def choose_threshold(
        self,
        rows: Sequence[RouterRow],
        *,
        max_quality_drop: float,
        costs: Mapping[str, float] | None = None,
    ) -> float | None:
        """Degrade cleanly when pricing is absent: pick threshold maximizing offload within ``max_quality_drop``."""
        unpacked = _unpack_rows(rows)
        if not unpacked or not self.route_order:
            return None
        eff_costs = self._effective_costs(costs)
        thresholds = sorted(
            {p[m] for p, _ in unpacked for m in self.route_order}, reverse=True
        )
        best_th: float | None = None
        best_offload = 0.0
        best_drop = 0.0
        for th in thresholds:
            res = self.evaluate(unpacked, threshold=th, costs=eff_costs)
            drop = float(res["quality_drop"])
            offload = float(res["offload_rate"])
            if drop > max_quality_drop + 1e-12 or offload <= 1e-12:
                continue
            if best_th is None or offload > best_offload + 1e-12:
                best_th, best_offload, best_drop = float(th), offload, drop
            elif abs(offload - best_offload) <= 1e-12:
                if drop < best_drop - 1e-12 or (
                    abs(drop - best_drop) <= 1e-12 and float(th) > best_th
                ):
                    best_th, best_offload, best_drop = float(th), offload, drop
        return best_th


# ---------------------------------------------------------------------------
# Specialist Router Ship-Gate Enforcement
# ---------------------------------------------------------------------------


def evaluate_router_ship_gate(
    *,
    complete_groups: int,
    quality_drop: float | None,
    quality_drop_ci_high: float | None,
    max_quality_drop: float,
    cost_savings_pct: float | None,
    offload_rate: float | None,
    policy: str,
    strict_gate: bool = False,
    ci_tolerance: float = 0.01,
) -> dict[str, Any]:
    """Evaluate honest Ship-Gate Verdict for a trained router on untouched ``report_fold``.

    Enforces:
    - ``complete_groups < 10`` (or missing score) -> ``inconclusive`` (never ``certified``)
    - ``quality_drop > max_quality_drop`` -> ``regressed`` (``blocks_export`` under ``strict_gate``)
    - ``certified`` (``improved``) ONLY when ``quality_drop <= max_quality_drop`` AND positive
      net benefit (``cost_savings_pct > 0`` for utility policy, or ``offload_rate > 0`` for
      threshold policy) with ``complete_groups >= 10``; otherwise ``inconclusive``.
    """
    if complete_groups < MIN_ROUTER_COMPLETE_GROUPS or quality_drop is None:
        return {
            "status": "blocked" if strict_gate else "indeterminate",
            "verdict": "inconclusive",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "reason": (
                f"Router evaluation has {complete_groups} complete counterfactual group(s) on "
                f"untouched report_fold, below the {MIN_ROUTER_COMPLETE_GROUPS}-group minimum "
                "required for certification. Marked inconclusive."
            ),
            "ci_breached": False,
        }

    q_drop = float(quality_drop)
    ci_breached = (
        quality_drop_ci_high is not None
        and float(quality_drop_ci_high) > max_quality_drop + ci_tolerance + 1e-12
    )

    if q_drop > max_quality_drop + 1e-12:
        return {
            "status": "blocked" if strict_gate else "regressed",
            "verdict": "regressed",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "reason": (
                f"Router regressed on untouched report_fold ({complete_groups} complete groups): "
                f"quality_drop={q_drop:.4f} exceeded max_quality_drop={max_quality_drop:.4f}."
            ),
            "ci_breached": ci_breached,
        }

    if policy == "utility":
        has_savings = cost_savings_pct is not None and float(cost_savings_pct) > 1e-12
    else:
        has_savings = (offload_rate is not None and float(offload_rate) > 1e-12) or (
            cost_savings_pct is not None and float(cost_savings_pct) > 1e-12
        )

    if not has_savings:
        ci_note = (
            f" (95% CI upper bound {float(quality_drop_ci_high):.4f} exceeds "
            f"{max_quality_drop + ci_tolerance:.4f})"
            if ci_breached and quality_drop_ci_high is not None
            else ""
        )
        return {
            "status": "blocked" if strict_gate else "indeterminate",
            "verdict": "inconclusive",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "reason": (
                f"Router kept fallback quality (quality_drop={q_drop:.4f} <= {max_quality_drop:.4f}) "
                f"on {complete_groups} complete groups, but achieved no positive "
                f"{'cost savings' if policy == 'utility' else 'offload rate'}{ci_note}. "
                "Marked inconclusive."
            ),
            "ci_breached": ci_breached,
        }

    benefit_str = (
        f"cost_savings_pct={float(cost_savings_pct):.4f}"
        if cost_savings_pct is not None
        else f"offload_rate={float(offload_rate or 0.0):.4f}"
    )
    ci_note = (
        f"; note: 95% bootstrap CI upper bound {float(quality_drop_ci_high):.4f} exceeds "
        f"{max_quality_drop + ci_tolerance:.4f}"
        if ci_breached and quality_drop_ci_high is not None
        else ""
    )
    return {
        "status": "certified",
        "verdict": "improved",
        "certified": True,
        "blocks_export": False,
        "reason": (
            f"Router certified on {complete_groups} untouched complete counterfactual groups: "
            f"quality_drop={q_drop:.4f} <= {max_quality_drop:.4f} with {benefit_str}{ci_note}."
        ),
        "ci_breached": ci_breached,
    }


# ---------------------------------------------------------------------------
# Leakage-free grouped 3-way splits (train / select_fold / report_fold)
# ---------------------------------------------------------------------------


def normalize_prompt_key(value: Any) -> str:
    """Deterministic group key for a prompt/state so duplicate prompts stay in one fold."""
    if isinstance(value, str):
        return " ".join(value.split())
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def group_split_indices(
    group_keys: Sequence[str],
    *,
    seed: int = 42,
    select_fraction: float = 0.15,
    report_fraction: float = 0.15,
    eligible_for_eval: Sequence[bool] | None = None,
) -> dict[str, list[int]]:
    """Deterministically assign every row to ``train``, ``select``, or ``report`` by group key.

    Zero cross-fold group leakage: all rows sharing a ``group_key`` land in the exact same fold.
    When ``eligible_for_eval`` is provided (e.g. complete-score groups for routers), only groups
    where ``eligible_for_eval`` is True may be placed into ``select`` or ``report``; incomplete
    groups always go strictly to ``train``.
    """
    n = len(group_keys)
    if n == 0:
        return {"train": [], "select": [], "report": []}
    if eligible_for_eval is not None and len(eligible_for_eval) != n:
        raise ValueError("eligible_for_eval must match group_keys length.")

    groups: dict[str, list[int]] = {}
    group_eval_ok: dict[str, bool] = {}
    for idx, raw_key in enumerate(group_keys):
        key = str(raw_key)
        groups.setdefault(key, []).append(idx)
        is_ok = True if eligible_for_eval is None else bool(eligible_for_eval[idx])
        if key not in group_eval_ok:
            group_eval_ok[key] = is_ok
        else:
            group_eval_ok[key] = group_eval_ok[key] and is_ok

    eval_keys = sorted(k for k, ok in group_eval_ok.items() if ok)
    train_only_keys = sorted(k for k, ok in group_eval_ok.items() if not ok)

    rng = random.Random(seed)
    rng.shuffle(eval_keys)

    n_eval_pool = len(eval_keys)
    # Keep at least 1 group for train when no train_only_keys exist.
    min_train_from_eval = 1 if (not train_only_keys and n_eval_pool > 0) else 0
    available_for_holdout = max(0, n_eval_pool - min_train_from_eval)

    n_report = min(available_for_holdout, round(n_eval_pool * report_fraction))
    if report_fraction > 0.0 and n_report == 0 and available_for_holdout >= 1:
        n_report = 1
    rem = available_for_holdout - n_report
    n_select = min(rem, round(n_eval_pool * select_fraction))
    if select_fraction > 0.0 and n_select == 0 and rem >= 1:
        n_select = 1

    report_keys = set(eval_keys[:n_report])
    select_keys = set(eval_keys[n_report : n_report + n_select])

    train_idx: list[int] = []
    select_idx: list[int] = []
    report_idx: list[int] = []
    for k, idxs in groups.items():
        if k in report_keys:
            report_idx.extend(idxs)
        elif k in select_keys:
            select_idx.extend(idxs)
        else:
            train_idx.extend(idxs)

    return {
        "train": sorted(train_idx),
        "select": sorted(select_idx),
        "report": sorted(report_idx),
    }


# ---------------------------------------------------------------------------
# Bundle Manifest Integrity & Fingerprinting
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def router_fingerprint(candidates: Sequence[str], fallback_model: str) -> str:
    """Canonical SHA-256 contract fingerprint for a router's candidate set and fallback."""
    return sha256_json(
        {
            "candidates": sorted(str(c) for c in candidates),
            "fallback": str(fallback_model),
        }
    )


def decision_fingerprint(questions: Mapping[str, Mapping[str, Any]]) -> str:
    """Canonical SHA-256 contract fingerprint for a decision bundle's questions."""
    canonical = {
        str(name): {
            "type": str(spec.get("type", "")),
            "options": [str(o) for o in (spec.get("options") or ())],
            "instructions": spec.get("instructions"),
            "criteria": spec.get("criteria"),
        }
        for name, spec in sorted(questions.items())
    }
    return sha256_json(canonical)


def _safe_rel_path(bundle_dir: Path, rel_name: Any) -> Path:
    if (
        not isinstance(rel_name, str)
        or not rel_name
        or rel_name.startswith("/")
        or "\\" in rel_name
        or "\x00" in rel_name
        or Path(rel_name).is_absolute()
        or ":" in rel_name.split("/")[0]
        or any(seg in ("", ".", "..") for seg in rel_name.split("/"))
    ):
        raise IntegrityError(f"Unsafe file path {rel_name!r} in specialist bundle manifest.")
    root = bundle_dir.resolve()
    cur = root
    for seg in rel_name.split("/"):
        cur = cur / seg
        if cur.is_symlink():
            raise IntegrityError(f"Refusing symlink {rel_name!r} in specialist bundle.")
    resolved = cur.resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise IntegrityError(
            f"Bundle file {rel_name!r} resolves outside bundle directory {root}."
        ) from None
    return resolved


def write_bundle_manifest(
    bundle_dir: Path,
    *,
    kind: Literal["decision", "router"],
    config_filename: str,
    head_filename: str,
    eval_report_filename: str | None,
    split_manifest_sha256: str,
    base_model: str,
    base_model_revision: str | None = None,
    tokenizer_fingerprint: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> tuple[Path, str]:
    """Write SHA-256 ``bundle_manifest.json`` binding every specialist bundle artifact."""
    bundle_dir = Path(bundle_dir)
    declared_names = [config_filename, head_filename]
    if eval_report_filename is not None:
        declared_names.append(eval_report_filename)

    files_sha: dict[str, str] = {}
    for name in sorted(set(declared_names)):
        target = _safe_rel_path(bundle_dir, name)
        if not target.is_file():
            raise IntegrityError(f"Cannot build bundle manifest: missing file {name!r} in {bundle_dir}.")
        files_sha[name] = sha256_file(target)

    manifest: dict[str, Any] = {
        "schema": BUNDLE_MANIFEST_SCHEMA,
        "kind": kind,
        "config_file": config_filename,
        "head_file": head_filename,
        "eval_report_file": eval_report_filename,
        "files": files_sha,
        "split_manifest_sha256": str(split_manifest_sha256),
        "base_model": str(base_model),
        "base_model_revision": base_model_revision,
        "tokenizer_fingerprint": tokenizer_fingerprint,
    }
    if extra:
        for k, v in extra.items():
            manifest.setdefault(str(k), v)

    manifest_path = bundle_dir / BUNDLE_MANIFEST_FILENAME
    encoded = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = manifest_path.with_name(f".{BUNDLE_MANIFEST_FILENAME}.{os.getpid()}.tmp")
    tmp.write_bytes(encoded)
    os.replace(tmp, manifest_path)
    return manifest_path, hashlib.sha256(encoded).hexdigest()


def verify_bundle_manifest(
    bundle_dir: str | Path,
    *,
    expected_kind: str | None = None,
    include_bytes: bool = False,
) -> dict[str, Any]:
    """Verify ``bundle_manifest.json`` and every declared file's SHA-256 before inference.

    When ``include_bytes=True``, attaches ``verified_files: dict[str, bytes]`` containing the
    exact bytes verified against the manifest digests so callers can parse JSON and load weights
    without a TOCTOU gap.
    """
    root = Path(bundle_dir)
    manifest_path = root / BUNDLE_MANIFEST_FILENAME
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise IntegrityError(
            f"Specialist bundle at {root} is missing {BUNDLE_MANIFEST_FILENAME}."
        )
    try:
        manifest_path.resolve().relative_to(root.resolve())
    except ValueError:
        raise IntegrityError(
            f"{BUNDLE_MANIFEST_FILENAME} resolves outside specialist bundle directory {root}."
        ) from None
    try:
        raw_bytes = manifest_path.read_bytes()
        raw_text = raw_bytes.decode("utf-8")
        manifest = json.loads(raw_text)
    except (OSError, ValueError) as exc:
        raise IntegrityError(f"Corrupt {BUNDLE_MANIFEST_FILENAME} in {root}: {exc}") from None

    if not isinstance(manifest, dict):
        raise IntegrityError(f"{BUNDLE_MANIFEST_FILENAME} in {root} must be a JSON object.")
    if manifest.get("schema") != BUNDLE_MANIFEST_SCHEMA:
        raise IntegrityError(
            f"Unsupported specialist bundle manifest schema {manifest.get('schema')!r}; "
            f"expected {BUNDLE_MANIFEST_SCHEMA!r}."
        )
    kind = manifest.get("kind")
    if kind not in ("decision", "router", "cartridge", "reward_head"):
        raise IntegrityError(f"Unknown specialist bundle kind {kind!r} in {manifest_path}.")
    if expected_kind is not None and kind != expected_kind:
        raise ContractMismatch(
            f"Expected a {expected_kind!r} specialist bundle at {root}, found {kind!r}.",
            errors=(f"bundle kind mismatch: expected {expected_kind!r}, got {kind!r}",),
        )

    files_map = manifest.get("files")
    if not isinstance(files_map, Mapping) or not files_map:
        raise IntegrityError(f"{BUNDLE_MANIFEST_FILENAME} in {root} has no declared 'files' digests.")

    for required_key in ("config_file", "head_file"):
        fname = manifest.get(required_key)
        if not isinstance(fname, str) or not fname or fname not in files_map:
            raise IntegrityError(
                f"{BUNDLE_MANIFEST_FILENAME} in {root} is missing required entry {required_key!r}."
            )
        _safe_rel_path(root, fname)

    eval_fname = manifest.get("eval_report_file")
    if eval_fname is not None:
        if not isinstance(eval_fname, str) or not eval_fname or eval_fname not in files_map:
            raise IntegrityError(
                f"{BUNDLE_MANIFEST_FILENAME} in {root} declares eval_report_file={eval_fname!r} "
                "not present in hashed 'files' map."
            )
        _safe_rel_path(root, eval_fname)

    verified_files: dict[str, bytes] = {}
    for rel_name, expected_sha in files_map.items():
        if (
            not isinstance(expected_sha, str)
            or len(expected_sha) != 64
            or any(ch not in "0123456789abcdef" for ch in expected_sha.lower())
        ):
            raise IntegrityError(
                f"Invalid SHA-256 digest for {rel_name!r} in {manifest_path}."
            )
        target = _safe_rel_path(root, rel_name)
        if not target.is_file():
            raise IntegrityError(
                f"Specialist bundle at {root} is missing declared file {rel_name!r}."
            )
        if include_bytes:
            try:
                file_bytes = target.read_bytes()
            except OSError as exc:
                raise IntegrityError(
                    f"Failed to read declared bundle file {rel_name!r} in {root}: {exc}"
                ) from None
            actual_sha = hashlib.sha256(file_bytes).hexdigest()
        else:
            actual_sha = sha256_file(target)
        if actual_sha != expected_sha.lower():
            raise IntegrityError(
                f"SHA-256 mismatch for {rel_name!r} in {root}: expected {expected_sha}, got {actual_sha}.",
                facts={"file": str(rel_name), "expected": expected_sha, "actual": actual_sha},
            )
        if include_bytes:
            verified_files[str(rel_name)] = file_bytes

    manifest["manifest_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    if include_bytes:
        manifest["verified_files"] = verified_files
    return manifest


__all__ = [
    "BUNDLE_MANIFEST_FILENAME",
    "BUNDLE_MANIFEST_SCHEMA",
    "MIN_ROUTER_COMPLETE_GROUPS",
    "TEMP_GRID",
    "ContractMismatch",
    "IntegrityError",
    "PolicyKind",
    "RouterPolicy",
    "RouterRow",
    "SpecialistError",
    "_pareto_frontier",
    "_prompt_upper_envelope",
    "_sigmoid",
    "_utility_sweep_points",
    "auroc",
    "bootstrap_quality_drop_ci",
    "calibration_bins_10",
    "decision_fingerprint",
    "decision_question_metrics",
    "evaluate_router_ship_gate",
    "expected_calibration_error",
    "fit_temperature",
    "group_split_indices",
    "normalize_prompt_key",
    "per_class_report",
    "quadratic_weighted_kappa",
    "recommended_noul_threshold",
    "router_fingerprint",
    "sha256_file",
    "sha256_json",
    "verify_bundle_manifest",
    "write_bundle_manifest",
]

"""Pure-stdlib calibration, classification, ordinal, and bootstrap metrics for specialists.

Zero third-party imports (zero ``torch``, zero ``numpy``).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

_LOG_LO = math.log(0.05)
_LOG_HI = math.log(20.0)
_RAW_GRID = [math.exp(_LOG_LO + (_LOG_HI - _LOG_LO) * i / 120.0) for i in range(121)]
if all(abs(t - 1.0) > 1e-12 for t in _RAW_GRID):
    _RAW_GRID.append(1.0)
TEMP_GRID: tuple[float, ...] = tuple(sorted(_RAW_GRID))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _round_opt(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    fval = float(value)
    return None if not math.isfinite(fval) else round(fval, digits)


def _accumulate_bins(xs: Sequence[float], ys: Sequence[float], bins: int) -> list[list[float]]:
    sums: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(bins)]
    for raw_x, raw_y in zip(xs, ys, strict=True):
        x = min(1.0, max(0.0, float(raw_x)))
        idx = min(bins - 1, int(x * bins))
        sums[idx][0] += x
        sums[idx][1] += float(raw_y)
        sums[idx][2] += 1.0
    return sums


def fit_temperature(
    loss_fn: Callable[[float], float], *, grid: Sequence[float] = TEMP_GRID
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
    confidences: Sequence[float], correctness: Sequence[float], *, bins: int = 10
) -> float:
    """Weighted 10-bin Expected Calibration Error (ECE)."""
    n = len(confidences)
    if n == 0 or len(correctness) != n:
        return 0.0
    return sum(
        (cnt / n) * abs((sp / cnt) - (so / cnt))
        for sp, so, cnt in _accumulate_bins(confidences, correctness, bins)
        if cnt > 0
    )


def calibration_bins_10(
    predicted: Sequence[float], observed: Sequence[float], *, bins: int = 10
) -> list[dict[str, Any]]:
    """10-bin reliability diagram (non-empty equal-width bins on ``[0, 1]``)."""
    return [
        {
            "lo": round(i / bins, 2),
            "hi": round((i + 1) / bins, 2),
            "count": int(cnt),
            "mean_predicted": _round_opt(sp / cnt, 4),
            "mean_observed": _round_opt(so / cnt, 4),
        }
        for i, (sp, so, cnt) in enumerate(_accumulate_bins(predicted, observed, bins))
        if cnt > 0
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
    return (sum(rank_map[s] for s in pos) - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def quadratic_weighted_kappa(
    truth: Sequence[int], predicted: Sequence[int], levels: int
) -> float | None:
    """Cohen's quadratic weighted kappa (QWK); returns ``None`` when denominator is 0."""
    n = len(truth)
    if n == 0 or levels < 2 or len(predicted) != n:
        return None
    obs = [[0.0] * levels for _ in range(levels)]
    row_s = [0.0] * levels
    col_s = [0.0] * levels
    for a, b in zip(truth, predicted, strict=True):
        ia = max(0, min(levels - 1, int(a)))
        ib = max(0, min(levels - 1, int(b)))
        obs[ia][ib] += 1.0
        row_s[ia] += 1.0
        col_s[ib] += 1.0
    denom_sq = float((levels - 1) ** 2)
    num = den = 0.0
    for i in range(levels):
        for j in range(levels):
            w = ((i - j) ** 2) / denom_sq
            num += w * obs[i][j]
            den += w * (row_s[i] * col_s[j]) / n
    return None if den <= 0.0 else 1.0 - (num / den)


def per_class_report(
    truth: Sequence[str], predicted: Sequence[str], options: Sequence[str]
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
        sup = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / sup if sup > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        per_option[opt] = {
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "support": sup,
        }
        if sup > 0:
            f1s.append(f1)
    return {
        "accuracy": (correct / n) if n else 0.0,
        "macro_f1": (sum(f1s) / len(f1s)) if f1s else 0.0,
        "per_option": per_option,
    }


def _binary_f1(
    probs: Sequence[float], labels: Sequence[int], threshold: float
) -> tuple[float, float, float]:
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


def recommended_noul_threshold(probs: Sequence[float], labels: Sequence[int]) -> dict[str, Any]:
    """Find the F1-maximizing probability threshold for ``noul`` alongside default ``0.5``."""
    p_list = [float(p) for p in probs]
    y_list = [int(y) for y in labels]
    def_f1, def_p, def_r = _binary_f1(p_list, y_list, 0.5)
    best_th = 0.5
    best_f1 = def_f1
    best_p = def_p
    best_r = def_r
    for th in sorted({0.5, *[round(i / 100.0, 2) for i in range(5, 96)], *p_list}):
        if not (0.0 < th < 1.0):
            continue
        f1, prec, rec = _binary_f1(p_list, y_list, th)
        if f1 > best_f1 + 1e-12 or (
            abs(f1 - best_f1) <= 1e-12 and abs(th - 0.5) < abs(best_th - 0.5)
        ):
            best_th = th
            best_f1 = f1
            best_p = prec
            best_r = rec
    return {
        "threshold": round(best_th, 4),
        "f1": round(best_f1, 6),
        "precision": round(best_p, 6),
        "recall": round(best_r, 6),
        "default_threshold": 0.5,
        "default_f1": round(def_f1, 6),
        "default_precision": round(def_p, 6),
        "default_recall": round(def_r, 6),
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
        conf = [max(v, 1.0 - v) for v in p]
        corr = [1.0 if (v >= 0.5) == bool(t) else 0.0 for v, t in zip(p, hard, strict=True)]
        cls_rep = per_class_report(
            ["true" if t else "false" for t in hard],
            ["true" if v >= 0.5 else "false" for v in p],
            ("true", "false"),
        )
        rec_th = (
            dict(recommended_threshold_info)
            if recommended_threshold_info is not None
            else recommended_noul_threshold(p, hard)
        )
        return {
            "type": "noul",
            "examples": n,
            "accuracy": sum(corr) / n,
            "brier": sum((v - t) ** 2 for v, t in zip(p, labels, strict=True)) / n,
            "auroc": auroc(p, hard),
            "ece": expected_calibration_error(conf, corr),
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
    hits = [1.0 if p == t else 0.0 for p, t in zip(preds, truth, strict=True)]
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
        "ece": expected_calibration_error(top_conf, hits),
        "nll": nll_value,
        "macro_f1": cls_rep["macro_f1"],
        "per_option": cls_rep["per_option"],
        "calibration_bins": calibration_bins_10(top_conf, hits),
    }
    if kind == "score":
        expected = [sum(idx * pv for idx, pv in enumerate(row)) for row in prob_rows]
        report["mae"] = sum(abs(e - t) for e, t in zip(expected, truth, strict=True)) / n
        rounded = [min(len(options) - 1, max(0, int(round(e)))) for e in expected]
        report["qwk"] = quadratic_weighted_kappa(truth, rounded, len(options))
    return report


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
        return {"mean": None, "ci_low": None, "ci_high": None, "resamples": resamples, "n": n}
    deltas = [float(fb) - float(rt) for fb, rt in zip(fallback_scores, routed_scores, strict=True)]
    point = sum(deltas) / n
    if n == 1:
        return {"mean": point, "ci_low": point, "ci_high": point, "resamples": resamples, "n": 1}
    rng = random.Random(seed)
    boot = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo = max(0, min(resamples - 1, int(math.floor((alpha / 2.0) * resamples))))
    hi = max(0, min(resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * resamples)) - 1))
    return {"mean": point, "ci_low": boot[lo], "ci_high": boot[hi], "resamples": resamples, "n": n}

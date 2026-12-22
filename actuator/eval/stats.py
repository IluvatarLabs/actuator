"""Exact paired statistics for the verdict layer (pure stdlib, no scipy)."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import NormalDist
from typing import Any

__all__ = [
    "ALPHA",
    "BOOTSTRAP_RESAMPLES",
    "BOOTSTRAP_SEED",
    "continuous_paired_test",
    "continuous_significant_improvement",
    "continuous_significant_regression",
    "is_binary_outcomes",
    "mcnemar_exact",
    "minimal_detectable_regression",
    "paired_bootstrap_ci",
    "paired_counts",
    "paired_delta_ci",
    "paired_verdict_statistics",
    "pass_is_resolvable",
    "sign",
    "sign_counts",
    "sign_test",
    "significant_improvement",
    "significant_regression",
    "wilcoxon_signed_rank",
    "wilson_interval",
]

ALPHA = 0.05
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0
_WILCOXON_EXACT_MAX_M = 20
_BOOTSTRAP_GATE_MIN_N = 10
_ITEM_EPSILON = 1e-9


def _validate_paired(reference: Sequence[Any], candidate: Sequence[Any]) -> None:
    if len(reference) != len(candidate):
        raise ValueError(
            f"paired vectors must align item for item, got {len(reference)} and {len(candidate)}"
        )
    if not reference:
        raise ValueError("paired statistics need at least one item")


def paired_counts(
    reference: Sequence[float | int | bool], candidate: Sequence[float | int | bool]
) -> tuple[int, int, int, int]:
    """Paired 2x2 table ``(both_hit, ref_only, cand_only, both_miss)`` for binary outcomes."""
    _validate_paired(reference, candidate)
    table = [0, 0, 0, 0]
    for before, after in zip(reference, candidate):
        if float(before) not in (0.0, 1.0) or float(after) not in (0.0, 1.0):
            raise ValueError(f"per-item scores must be binary outcomes, got {before!r}/{after!r}")
        table[(2 if not before else 0) + (1 if not after else 0)] += 1
    return table[0], table[1], table[2], table[3]


def _binomial_tail(k: int, d: int) -> float:
    """``P(X >= k)`` for ``X ~ Binomial(d, 1/2)``, exact via ``math.comb``."""
    if k <= 0:
        return 1.0
    if k > d:
        return 0.0
    return sum(math.comb(d, i) for i in range(k, d + 1)) / 2**d


def mcnemar_exact(*, gains: int, losses: int) -> tuple[float, float]:
    """Exact conditional McNemar p-values ``(one_sided, two_sided)`` from discordant counts."""
    if gains < 0 or losses < 0:
        raise ValueError("discordant counts cannot be negative")
    d = gains + losses
    if d == 0:
        return 1.0, 1.0
    upper = _binomial_tail(losses, d)
    lower = 1.0 - _binomial_tail(losses + 1, d)
    return upper, min(1.0, 2.0 * min(upper, lower))


def wilson_interval(hits: int, n: int, *, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score confidence interval (1927) for ``hits / n`` at confidence ``1 - alpha``."""
    if n <= 0 or not 0 <= hits <= n:
        raise ValueError(f"wilson_interval needs 0 <= hits <= n, got {hits}/{n}")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    p = hits / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n)) / denom
    return (0.0 if hits == 0 else max(0.0, centre - half)), (
        1.0 if hits == n else min(1.0, centre + half)
    )


def paired_delta_ci(
    *, both_hit: int, ref_only: int, cand_only: int, both_miss: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Newcombe (1998) method 10 CI on paired difference ``candidate - reference``."""
    counts = (both_hit, ref_only, cand_only, both_miss)
    if any(v < 0 for v in counts):
        raise ValueError("paired table counts cannot be negative")
    n = sum(counts)
    if n == 0:
        raise ValueError("paired statistics need at least one item")
    ref_hits = both_hit + ref_only
    cand_hits = both_hit + cand_only
    p_ref = ref_hits / n
    p_cand = cand_hits / n
    l1, u1 = wilson_interval(ref_hits, n, alpha=alpha)
    l2, u2 = wilson_interval(cand_hits, n, alpha=alpha)
    product = ref_hits * (n - ref_hits) * cand_hits * (n - cand_hits)
    phi = (both_hit * both_miss - ref_only * cand_only) / math.sqrt(product) if product > 0 else 0.0
    delta = p_cand - p_ref
    lower = delta - math.sqrt(
        max(0.0, (p_cand - l2) ** 2 - 2.0 * phi * (p_cand - l2) * (u1 - p_ref) + (u1 - p_ref) ** 2)
    )
    upper = delta + math.sqrt(
        max(0.0, (u2 - p_cand) ** 2 - 2.0 * phi * (u2 - p_cand) * (p_ref - l1) + (p_ref - l1) ** 2)
    )
    return max(-1.0, lower), min(1.0, upper)


def minimal_detectable_regression(
    n_items: int, discordant: int, *, alpha: float = 0.05
) -> int | None:
    """Smallest net regression (in items) resolvable at ``alpha`` one-sided given ``discordant``."""
    if n_items <= 0:
        raise ValueError("n_items must be positive")
    if not 0 <= discordant <= n_items:
        raise ValueError(
            f"assumed discordance must be within the item count, got {discordant} of {n_items}"
        )
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if discordant == 0:
        return 0
    for k in range(discordant + 1):
        if _binomial_tail(k, discordant) <= alpha:
            return 2 * k - discordant
    return None


def paired_verdict_statistics(
    reference: Sequence[float | int | bool],
    candidate: Sequence[float | int | bool],
    *,
    alpha: float = ALPHA,
) -> dict[str, Any] | None:
    """Frozen paired statistics block for binary per-item vectors, or ``None`` if non-binary."""
    try:
        both_hit, losses, gains, both_miss = paired_counts(reference, candidate)
    except ValueError:
        return None
    one_sided, two_sided = mcnemar_exact(gains=gains, losses=losses)
    low, high = paired_delta_ci(
        both_hit=both_hit, ref_only=losses, cand_only=gains, both_miss=both_miss, alpha=alpha
    )
    return {
        "gains": gains,
        "losses": losses,
        "discordant": gains + losses,
        "p_one_sided": one_sided,
        "p_two_sided": two_sided,
        "delta_ci": [low, high],
        "alpha": alpha,
    }


def pass_is_resolvable(*, bound_items: float, detectable: int | None, adverse_items: int) -> bool:
    """Whether a point-pass on a bound of ``bound_items`` establishes it under observed churn."""
    if adverse_items <= 0:
        return True
    if detectable is None:
        return False
    return bound_items + _ITEM_EPSILON >= detectable


def sign(before: float, after: float, *, higher_is_better: bool = True) -> int:
    """Per-item comparison sign (1 better, -1 worse, 0 tie); non-finite candidate is worse."""
    if not math.isfinite(before):
        raise ValueError(f"the reference's per-item value {before!r} is not a measurement")
    if not math.isfinite(after):
        return -1
    if after == before:
        return 0
    return 1 if (after > before) == higher_is_better else -1


def sign_counts(
    reference: Sequence[float | int | bool],
    candidate: Sequence[float | int | bool],
    *,
    higher_is_better: bool = True,
) -> tuple[int, int, int]:
    """``(better, worse, ties)`` counts comparing ``candidate`` against ``reference``."""
    _validate_paired(reference, candidate)
    signs = [sign(b, a, higher_is_better=higher_is_better) for b, a in zip(reference, candidate)]
    better = signs.count(1)
    worse = signs.count(-1)
    return better, worse, len(reference) - better - worse


def significant_regression(*, better: int, worse: int, alpha: float = ALPHA) -> bool:
    """Exact one-sided sign/McNemar test in the regression direction."""
    return mcnemar_exact(gains=better, losses=worse)[0] <= alpha


def significant_improvement(*, better: int, worse: int, alpha: float = ALPHA) -> bool:
    """Exact one-sided sign/McNemar test in the improvement direction."""
    return significant_regression(better=worse, worse=better, alpha=alpha)


def sign_test(better: int, worse: int, ties: int, *, alpha: float = ALPHA) -> dict[str, Any]:
    """Held-out check statistics block from :func:`sign_counts`."""
    n = better + worse + ties
    if min(better, worse, ties) < 0 or n == 0:
        raise ValueError("a sign test needs non-negative counts and at least one item")
    changed = better + worse
    interval = [0.0, 0.0]
    if changed:
        low, high = wilson_interval(better, changed, alpha=alpha)
        interval = [changed / n * (2.0 * low - 1.0), changed / n * (2.0 * high - 1.0)]
    return {
        "n": n,
        "better": better,
        "worse": worse,
        "ties": ties,
        "p_value": mcnemar_exact(gains=better, losses=worse)[0],
        "delta": (better - worse) / n,
        "interval": interval,
        "confidence": 1.0 - alpha,
        "alpha": alpha,
    }


def is_binary_outcomes(
    reference: Sequence[float | int | bool], candidate: Sequence[float | int | bool]
) -> bool:
    """Whether every finite entry in both aligned vectors is a binary 0/1 outcome."""
    if not reference or len(reference) != len(candidate):
        return False
    return all(
        math.isfinite(b) and math.isfinite(a) and float(b) in (0.0, 1.0) and float(a) in (0.0, 1.0)
        for b, a in zip(reference, candidate)
    )


def _improvement_deltas(
    reference: Sequence[float | int | bool],
    candidate: Sequence[float | int | bool],
    *,
    higher_is_better: bool = True,
) -> tuple[list[float], list[float], int]:
    """Paired ``(finite_improvement_deltas, finite_raw_deltas, non_finite_candidate_count)``."""
    _validate_paired(reference, candidate)
    imp: list[float] = []
    raw: list[float] = []
    non_finite = 0
    for before, after in zip(reference, candidate):
        b = float(before)
        a = float(after)
        if not math.isfinite(b):
            raise ValueError(f"the reference's per-item value {before!r} is not a measurement")
        if not math.isfinite(a):
            non_finite += 1
            continue
        raw_d = a - b
        imp.append(raw_d if higher_is_better else -raw_d)
        raw.append(raw_d)
    return imp, raw, non_finite


def _wilcoxon_exact_tails(
    doubled_ranks: Sequence[int], w_neg2: int, w_pos2: int
) -> tuple[float, float]:
    """Exact one-sided Wilcoxon signed-rank tails via subset-sum DP on doubled midranks."""
    m = len(doubled_ranks)
    dp = [0] * (sum(doubled_ranks) + 1)
    dp[0] = 1
    running = 0
    for r2 in doubled_ranks:
        for s in range(running, -1, -1):
            dp[s + r2] += dp[s]
        running += r2
    denom = 1 << m
    return min(1.0, max(0.0, sum(dp[w_neg2:]) / denom)), min(
        1.0, max(0.0, sum(dp[w_pos2:]) / denom)
    )


def wilcoxon_signed_rank(
    reference: Sequence[float | int | bool],
    candidate: Sequence[float | int | bool],
    *,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test on continuous per-item scores (pure stdlib)."""
    imp, _raw, non_finite = _improvement_deltas(
        reference, candidate, higher_is_better=higher_is_better
    )
    nonzero: list[tuple[float, int]] = [(abs(d), 1 if d > 0.0 else -1) for d in imp if d != 0.0]
    if non_finite:
        sentinel = (max((mag for mag, _ in nonzero), default=0.0) + 1.0) * 2.0
        nonzero.extend((sentinel, -1) for _ in range(non_finite))
    m = len(nonzero)
    if m == 0:
        return {
            "w_pos": 0.0,
            "w_neg": 0.0,
            "n_nonzero": 0,
            "p_regression": 1.0,
            "p_improvement": 1.0,
            "p_two_sided": 1.0,
            "exact": True,
        }

    nonzero.sort(key=lambda item: item[0])
    ranks: list[tuple[float, int]] = []
    tie_term = 0
    i = 0
    while i < m:
        j = i + 1
        while j < m and nonzero[j][0] == nonzero[i][0]:
            j += 1
        t = j - i
        if t > 1:
            tie_term += t * t * t - t
        midrank = 0.5 * ((i + 1) + j)
        ranks.extend((midrank, nonzero[k][1]) for k in range(i, j))
        i = j

    w_pos = sum(r for r, s in ranks if s > 0)
    w_neg = sum(r for r, s in ranks if s < 0)
    if m <= _WILCOXON_EXACT_MAX_M:
        doubled = [round(2.0 * r) for r, _ in ranks]
        w_neg2 = sum(r2 for (_, s), r2 in zip(ranks, doubled) if s < 0)
        p_reg, p_imp = _wilcoxon_exact_tails(doubled, w_neg2, sum(doubled) - w_neg2)
        exact = True
    else:
        mu = m * (m + 1) / 4.0
        var = m * (m + 1) * (2 * m + 1) / 24.0 - tie_term / 48.0
        if var <= 0.0:
            p_reg = 1.0 if w_neg <= mu else 0.0
            p_imp = 1.0 if w_pos <= mu else 0.0
        else:
            sigma = math.sqrt(var)
            norm = NormalDist()
            p_reg = (
                1.0 if w_neg <= 0.0 else min(1.0, max(0.0, norm.cdf(-(w_neg - 0.5 - mu) / sigma)))
            )
            p_imp = (
                1.0 if w_pos <= 0.0 else min(1.0, max(0.0, norm.cdf(-(w_pos - 0.5 - mu) / sigma)))
            )
        exact = False

    return {
        "w_pos": w_pos,
        "w_neg": w_neg,
        "n_nonzero": m,
        "p_regression": p_reg,
        "p_improvement": p_imp,
        "p_two_sided": min(1.0, 2.0 * min(p_reg, p_imp)),
        "exact": exact,
    }


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_values) - 1, lo + 1)
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


def paired_bootstrap_ci(
    reference: Sequence[float | int | bool],
    candidate: Sequence[float | int | bool],
    *,
    higher_is_better: bool = True,
    alpha: float = ALPHA,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float | None, float | None]:
    """Deterministic seeded paired bootstrap ``(1 - alpha)`` CI on mean improvement delta."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    imp, _raw, non_finite = _improvement_deltas(
        reference, candidate, higher_is_better=higher_is_better
    )
    if non_finite or not imp:
        return None, None
    lo_val = min(imp)
    hi_val = max(imp)
    if lo_val == hi_val:
        return lo_val, hi_val
    n = len(imp)
    rng = random.Random(seed)
    inv_n = 1.0 / n
    means = sorted(math.fsum(rng.choices(imp, k=n)) * inv_n for _ in range(n_resamples))
    return _percentile(means, alpha / 2.0), _percentile(means, 1.0 - alpha / 2.0)


def continuous_paired_test(
    reference: Sequence[float | int | bool],
    candidate: Sequence[float | int | bool],
    *,
    higher_is_better: bool = True,
    alpha: float = ALPHA,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Complete paired statistics (sign, Wilcoxon, bootstrap CI) for continuous metrics."""
    imp, raw, non_finite = _improvement_deltas(
        reference, candidate, higher_is_better=higher_is_better
    )
    better, worse, ties = sign_counts(reference, candidate, higher_is_better=higher_is_better)
    sign_block = sign_test(better, worse, ties, alpha=alpha)
    wilcoxon = wilcoxon_signed_rank(reference, candidate, higher_is_better=higher_is_better)
    if non_finite:
        mean_delta = mean_raw_delta = None
        boot_ci: list[float] | None = None
    else:
        n_finite = len(imp)
        mean_delta = math.fsum(imp) / n_finite
        mean_raw_delta = math.fsum(raw) / n_finite
        ci_low, ci_high = paired_bootstrap_ci(
            reference,
            candidate,
            higher_is_better=higher_is_better,
            alpha=alpha,
            n_resamples=n_resamples,
            seed=seed,
        )
        boot_ci = [ci_low, ci_high] if ci_low is not None and ci_high is not None else None
    return {
        **sign_block,
        "sign_p_value": sign_block["p_value"],
        "wilcoxon": wilcoxon,
        "mean_delta": mean_delta,
        "mean_raw_delta": mean_raw_delta,
        "bootstrap_ci": boot_ci,
        "non_finite_candidate": non_finite,
    }


def continuous_significant_regression(statistics: dict[str, Any], *, alpha: float = ALPHA) -> bool:
    """Whether continuous paired statistics show a real regression at ``alpha``."""
    n = int(statistics.get("n") or 0)
    if not n or not significant_regression(better=0, worse=n, alpha=alpha):
        return False
    wilcoxon = statistics.get("wilcoxon") or {}
    if wilcoxon and float(wilcoxon.get("p_regression", 1.0)) <= alpha:
        return True
    boot_ci = statistics.get("bootstrap_ci")
    if (
        n >= _BOOTSTRAP_GATE_MIN_N
        and isinstance(boot_ci, (list, tuple))
        and len(boot_ci) == 2
        and boot_ci[1] is not None
        and float(boot_ci[1]) < 0.0
    ):
        return True
    return int(statistics.get("non_finite_candidate") or 0) > 0


def continuous_significant_improvement(statistics: dict[str, Any], *, alpha: float = ALPHA) -> bool:
    """Whether continuous paired statistics show a genuine improvement at ``alpha``."""
    n = int(statistics.get("n") or 0)
    if not n or not significant_regression(better=0, worse=n, alpha=alpha):
        return False
    if int(statistics.get("non_finite_candidate") or 0) > 0 or continuous_significant_regression(
        statistics, alpha=alpha
    ):
        return False
    wilcoxon = statistics.get("wilcoxon") or {}
    if not wilcoxon or float(wilcoxon.get("p_improvement", 1.0)) > alpha:
        return False
    mean_delta = statistics.get("mean_delta")
    if mean_delta is None or float(mean_delta) <= 0.0:
        return False
    boot_ci = statistics.get("bootstrap_ci")
    if (
        n >= _BOOTSTRAP_GATE_MIN_N
        and isinstance(boot_ci, (list, tuple))
        and len(boot_ci) == 2
        and boot_ci[0] is not None
        and float(boot_ci[0]) <= 0.0
    ):
        return False
    return True

"""Exact paired statistics for the verdict layer. Stdlib, no scipy.

Binary verdicts from per-item point arithmetic are, on 64-item packs, noise-width
at the margin — a truly neutral candidate with odd churn fails a zero-tolerance
point comparison with probability exactly 0.5. The per-item data needed for
honest paired statistics is already in every score (``pack.py`` retains
``per_probe``); this module supplies the exact arithmetic the verdict layer
attaches to its checks.

Methods, with sources:

- :func:`mcnemar_exact` — the exact conditional McNemar test: under no true
  difference the losses among discordant pairs are Binomial(d, 1/2)
  (McNemar 1947, *Psychometrika* 12:153-157; exact conditional form as in
  Fagerland, Lydersen & Laake 2013, *BMC Med Res Methodol* 13:91). Computed by
  direct ``math.comb`` summation — exact rational arithmetic, then one float.
- :func:`wilson_interval` — the Wilson score interval (Wilson 1927, *JASA*
  22:209-212).
- :func:`paired_delta_ci` — Newcombe's method 10 for the difference between
  paired binomial proportions: Wilson intervals on both marginals combined with
  the phi-coefficient correction for the pairing (Newcombe 1998, *Statistics in
  Medicine* 17:2635-2650, "Improved confidence intervals for the difference
  between binomial proportions based on paired data", method 10).
- :func:`minimal_detectable_regression` — freeze-time resolvability: the
  smallest observed net regression (in items) that can reach one-sided
  significance at ``alpha`` given a discordance level, so a declared bound can
  be checked against what the instrument can actually distinguish from churn.
- :func:`wilcoxon_signed_rank` — paired Wilcoxon signed-rank test (Wilcoxon 1945)
  for continuous per-item metrics (NLL, preference margins, continuous rewards).
  Uses exact dynamic programming over doubled midranks for ``m <= 20`` non-zero
  pairs and tie-corrected normal approximation with continuity correction above
  20, so magnitude blow-ups cannot hide behind tiny majority wins.
- :func:`paired_bootstrap_ci` — deterministic seeded paired bootstrap confidence
  interval on the mean improvement delta (Efron & Tibshirani 1993).
- :func:`continuous_paired_test` — combines sign counts, Wilcoxon signed-rank,
  and paired bootstrap CI on mean delta into one verdict statistics block for
  continuous metrics, alongside :func:`continuous_significant_regression` and
  :func:`continuous_significant_improvement`.

Two compositions sit on top of the binary methods, shared across the verdict
surfaces (``eval/runtime.py`` and ``audit/receipt.py``):

- :func:`paired_verdict_statistics` — the frozen statistics block every
  binary verdict surface attaches to a check.
- :func:`pass_is_resolvable` — the direction-aware resolvability rule (consult
  the observed direction before demoting a point-pass).
"""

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

#: The significance level, the verdict layer's default.
ALPHA = 0.05

#: Default paired bootstrap resample count and seed for deterministic CIs.
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0

#: Exact DP cutoff for Wilcoxon signed-rank (doubled midranks stay tiny <= 420).
_WILCOXON_EXACT_MAX_M = 20

#: Minimum sample size before bootstrap CI alone triggers magnitude regression/improvement
#: (avoids small-sample bootstrap under-coverage below 10 paired items).
_BOOTSTRAP_GATE_MIN_N = 10

#: Item counts are compared as floats (a bound is ``tolerance x n``), so the
#: comparison carries a small epsilon.
_ITEM_EPSILON = 1e-9


def paired_counts(
    reference: Sequence[float | int | bool], candidate: Sequence[float | int | bool]
) -> tuple[int, int, int, int]:
    """The paired 2x2 table ``(both_hit, ref_only, cand_only, both_miss)``.

    ``ref_only`` items are losses (the reference scored, the candidate did not);
    ``cand_only`` items are gains. Only binary outcomes are paired outcomes: a
    fractional per-item score is not a hit/miss and is refused rather than
    rounded into one.
    """
    if len(reference) != len(candidate):
        raise ValueError(
            f"paired vectors must align item for item, got {len(reference)} "
            f"and {len(candidate)}"
        )
    if not reference:
        raise ValueError("paired statistics need at least one item")
    table = [0, 0, 0, 0]
    for before, after in zip(reference, candidate):
        if float(before) not in (0.0, 1.0) or float(after) not in (0.0, 1.0):
            raise ValueError(
                f"per-item scores must be binary outcomes, got {before!r}/{after!r}"
            )
        table[(2 if not before else 0) + (1 if not after else 0)] += 1
    both_hit, ref_only, cand_only, both_miss = table
    return both_hit, ref_only, cand_only, both_miss


def _binomial_tail(k: int, d: int) -> float:
    """``P(X >= k)`` for ``X ~ Binomial(d, 1/2)``, exact via ``math.comb``."""
    if k <= 0:
        return 1.0
    if k > d:
        return 0.0
    return sum(math.comb(d, i) for i in range(k, d + 1)) / 2**d


def mcnemar_exact(*, gains: int, losses: int) -> tuple[float, float]:
    """Exact McNemar p-values ``(one_sided, two_sided)`` from discordant counts.

    Under no true difference, the ``losses`` among the ``gains + losses``
    discordant items are Binomial(d, 1/2). ``one_sided`` is the probability of
    at least the observed number of losses — the pre-declared regression
    direction, which is the honest test for a preservation bound.
    ``two_sided`` is twice the smaller tail, capped at 1. Zero discordance is
    no evidence of any difference: both p-values are 1.
    """
    if gains < 0 or losses < 0:
        raise ValueError("discordant counts cannot be negative")
    d = gains + losses
    if d == 0:
        return 1.0, 1.0
    upper = _binomial_tail(losses, d)
    lower = 1.0 - _binomial_tail(losses + 1, d)
    return upper, min(1.0, 2.0 * min(upper, lower))


def wilson_interval(hits: int, n: int, *, alpha: float = 0.05) -> tuple[float, float]:
    """The Wilson score interval for ``hits / n`` at confidence ``1 - alpha``.

    Wilson (1927). At the boundaries the analytic roots are exactly 0 and 1,
    so they are returned exactly rather than through floating-point residue.
    """
    if n <= 0 or not 0 <= hits <= n:
        raise ValueError(f"wilson_interval needs 0 <= hits <= n, got {hits}/{n}")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    p = hits / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n)) / denominator
    low = 0.0 if hits == 0 else max(0.0, centre - half)
    high = 1.0 if hits == n else min(1.0, centre + half)
    return low, high


def paired_delta_ci(
    *,
    both_hit: int,
    ref_only: int,
    cand_only: int,
    both_miss: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Confidence interval on the paired difference ``candidate - reference``.

    Newcombe (1998) method 10: Wilson score intervals for each arm's marginal
    proportion, combined with the phi coefficient of the paired 2x2 table so
    the interval honours the pairing instead of treating the arms as
    independent. The delta convention matches the product's rule that *change
    always means candidate - original reference*. When any marginal is empty
    the phi estimate is undefined and Newcombe sets it to zero. The interval
    is clamped to the representable delta range [-1, 1].
    """
    counts = (both_hit, ref_only, cand_only, both_miss)
    if any(value < 0 for value in counts):
        raise ValueError("paired table counts cannot be negative")
    n = sum(counts)
    if n == 0:
        raise ValueError("paired statistics need at least one item")
    reference_hits = both_hit + ref_only
    candidate_hits = both_hit + cand_only
    p_reference, p_candidate = reference_hits / n, candidate_hits / n
    l1, u1 = wilson_interval(reference_hits, n, alpha=alpha)
    l2, u2 = wilson_interval(candidate_hits, n, alpha=alpha)
    product = (
        reference_hits * (n - reference_hits) * candidate_hits * (n - candidate_hits)
    )
    phi = (
        (both_hit * both_miss - ref_only * cand_only) / math.sqrt(product)
        if product > 0
        else 0.0
    )
    delta = p_candidate - p_reference
    lower = delta - math.sqrt(
        max(
            0.0,
            (p_candidate - l2) ** 2
            - 2.0 * phi * (p_candidate - l2) * (u1 - p_reference)
            + (u1 - p_reference) ** 2,
        )
    )
    upper = delta + math.sqrt(
        max(
            0.0,
            (u2 - p_candidate) ** 2
            - 2.0 * phi * (u2 - p_candidate) * (p_reference - l1)
            + (p_reference - l1) ** 2,
        )
    )
    return max(-1.0, lower), min(1.0, upper)


def minimal_detectable_regression(
    n_items: int, discordant: int, *, alpha: float = 0.05
) -> int | None:
    """The smallest net regression (in items) resolvable at ``alpha`` one-sided.

    Freeze-time resolvability: given ``n_items`` and an assumed
    discordance level of ``discordant`` items, the exact McNemar test declares
    a regression only when the losses reach the critical count ``k*`` with
    ``P(Binomial(d, 1/2) >= k*) <= alpha``; the corresponding net regression is
    ``2 k* - d`` items. A declared bound narrower than this value asks the
    instrument for a distinction it cannot make at that churn.

    Returns ``0`` for zero assumed discordance — item-identical arms have no
    churn to resolve against and the observed delta is exact — and ``None``
    when no outcome at that discordance reaches significance at all (for
    ``alpha = 0.05``, any discordance below five items).
    """
    if n_items <= 0:
        raise ValueError("n_items must be positive")
    if not 0 <= discordant <= n_items:
        raise ValueError(
            f"assumed discordance must be within the item count, got "
            f"{discordant} of {n_items}"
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
    """The verdict layer's statistics block for two per-item vectors.

    One composition of the exact methods above, so every verdict surface
    attaches the **same keys computed the same way**: ``gains``, ``losses``,
    ``discordant``, ``p_one_sided``, ``p_two_sided``, ``delta_ci`` (delta =
    candidate - reference, in per-item fraction units) and ``alpha``.

    ``p_one_sided`` is the tail in the **regression** direction (the losses
    tail), which is the product's pre-declared direction for a preservation
    bound; an improvement is the same exact test the other way.
    ``delta_ci`` is the estimate's two-sided range at ``1 - alpha``, shown as a range only:
    an approximate score interval is dual to no exact test at any level, so
    whether a change is real is the exact test's to say, in either direction
    (:func:`significant_regression`, :func:`significant_improvement`).

    Returns ``None`` when the two vectors are not paired binary outcomes —
    mismatched lengths, empty, or a fractional per-item score. A rubric whose
    per-item scores are not hit/miss gets no statistics block, never invented
    statistics.
    """
    try:
        both_hit, losses, gains, both_miss = paired_counts(reference, candidate)
    except ValueError:
        return None
    one_sided, two_sided = mcnemar_exact(gains=gains, losses=losses)
    low, high = paired_delta_ci(
        both_hit=both_hit,
        ref_only=losses,
        cand_only=gains,
        both_miss=both_miss,
        alpha=alpha,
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


def pass_is_resolvable(
    *, bound_items: float, detectable: int | None, adverse_items: int
) -> bool:
    """Whether a point-pass on a bound of ``bound_items`` items establishes it.

    The resolvability policy, in one function because three verdict surfaces
    apply it and a policy drifting between them is a defect. ``detectable`` is
    :func:`minimal_detectable_regression` at the observed discordance;
    ``adverse_items`` is the number of items that moved in the direction the
    bound guards against (losses for a floor on the change, gains for a cap).

    Three cases:

    * **No adverse movement** — the pass stands. Nothing moved in the guarded
      direction, so there is no churn for an unresolved difference to hide in:
      the same epistemic position as item-identical arms (``discordant == 0``),
      which this rule exempts too. Consulting only the bound's width would
      record a candidate that regressed on *no item* as not having established
      preservation — dishonest in the opposite direction.
    * **Nothing is detectable at this churn** (``detectable is None``) — no net
      movement of any size reaches significance, so no bound is resolvable
      here and a pass establishes nothing.
    * **Otherwise** the bound is resolvable exactly when it is at least as wide
      as the smallest movement the instrument can distinguish from churn.

    A point-**fail** is never routed through this rule: whether it is a regression is
    :func:`significant_regression`'s question (a significant one blocks with its exact p
    and interval beside it; one that is not significant cannot be told from chance).
    """
    if adverse_items <= 0:
        return True
    if detectable is None:
        return False
    return bound_items + _ITEM_EPSILON >= detectable


def sign_counts(
    reference: Sequence[float | int | bool],
    candidate: Sequence[float | int | bool],
    *,
    higher_is_better: bool = True,
) -> tuple[int, int, int]:
    """``(better, worse, ties)``: the items on which the candidate scored better than, worse
    than, or exactly as the reference did; ``higher_is_better=False`` for a loss.

    For 0/1 outcomes ``better`` and ``worse`` are :func:`paired_counts`' gains and losses,
    McNemar's discordant cells; for a continuous per-item score (a completion's NLL, a
    preference margin, a reward) they are the sign test's signs.

    A value that is not a finite number is never ranked by comparison, where a NaN would
    read as better on a loss: a candidate's counts as **worse** (a diverged
    model's NaN loss is the worst outcome there is), and a reference's is refused, because
    the untouched model was then not measured (the flow refuses it in plain words before
    training; reaching it here is a defect).
    """
    if len(reference) != len(candidate):
        raise ValueError(
            f"paired vectors must align item for item, got {len(reference)} "
            f"and {len(candidate)}"
        )
    if not reference:
        raise ValueError("paired statistics need at least one item")
    signs = [
        sign(before, after, higher_is_better=higher_is_better)
        for before, after in zip(reference, candidate)
    ]
    better, worse = signs.count(1), signs.count(-1)
    return better, worse, len(reference) - better - worse


def sign(before: float, after: float, *, higher_is_better: bool = True) -> int:
    """One item of :func:`sign_counts`: ``1`` when the candidate scored better than the
    reference, ``-1`` worse, ``0`` exactly the same, by the same rule (a candidate's value that
    is not a finite number is worse; a reference's is refused)."""
    if not math.isfinite(before):
        raise ValueError(f"the reference's per-item value {before!r} is not a measurement")
    if not math.isfinite(after):
        return -1
    if after == before:
        return 0
    return 1 if (after > before) == higher_is_better else -1


def significant_regression(*, better: int, worse: int, alpha: float = ALPHA) -> bool:
    """The ship-gate's blocking rule: the exact one-sided sign test on the changed items puts
    the ``worse`` count at or below ``alpha`` (:func:`mcnemar_exact`'s regression tail, which
    is McNemar's conditional test and the sign test at once). A difference that is not
    significant does not block. ``significant_regression(better=0, worse=k)`` is whether any
    outcome of ``k`` adverse items could block at all."""
    return mcnemar_exact(gains=better, losses=worse)[0] <= alpha


def significant_improvement(*, better: int, worse: int, alpha: float = ALPHA) -> bool:
    """The gate's own exact one-sided sign test (:func:`significant_regression`), in the
    other direction: the ``better`` count at or below ``alpha``. Every claim that a change is
    real, an improvement or a drop, reads one of these two, never an interval."""
    return significant_regression(better=worse, worse=better, alpha=alpha)


def sign_test(better: int, worse: int, ties: int, *, alpha: float = ALPHA) -> dict[str, Any]:
    """The held-out check's statistics block, from :func:`sign_counts`.

    ``p_value`` is the exact one-sided p in the regression direction, the number the gate
    decides on (:func:`significant_regression`). ``delta`` is the net share of items that
    got better, ``(better - worse) / n``: the item-fraction unit of every other gate
    statistic (on 0/1 items it is the change in the fraction right), positive when the
    candidate is better. ``interval`` is its two-sided range at ``confidence`` ``= 1 -
    alpha``, shown as a range only (whether the change is real is the exact test's,
    :func:`significant_regression` and :func:`significant_improvement`);
    conditional on the number of items that changed, as the sign test is:
    :func:`wilson_interval` on the share of the changed items that got better, mapped
    through ``delta = changed / n * (2 * share - 1)``.
    """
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
    reference: Sequence[float | int | bool],
    candidate: Sequence[float | int | bool],
) -> bool:
    """Whether every finite entry in both vectors is a binary 0/1 outcome."""
    if not reference or len(reference) != len(candidate):
        return False
    for before, after in zip(reference, candidate):
        if not math.isfinite(before) or not math.isfinite(after):
            return False
        if float(before) not in (0.0, 1.0) or float(after) not in (0.0, 1.0):
            return False
    return True


def _improvement_deltas(
    reference: Sequence[float | int | bool],
    candidate: Sequence[float | int | bool],
    *,
    higher_is_better: bool = True,
) -> tuple[list[float], list[float], int]:
    """Paired ``(finite_improvement_deltas, finite_raw_deltas, non_finite_candidate_count)``.

    Improvement delta is positive when ``candidate`` beats ``reference``:
    ``candidate - reference`` when ``higher_is_better`` is True, else
    ``reference - candidate``. A non-finite reference raises ``ValueError``; a
    non-finite candidate is counted as a catastrophic regression.
    """
    if len(reference) != len(candidate):
        raise ValueError(
            f"paired vectors must align item for item, got {len(reference)} "
            f"and {len(candidate)}"
        )
    if not reference:
        raise ValueError("paired statistics need at least one item")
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


def _wilcoxon_exact_tails(doubled_ranks: Sequence[int], w_neg2: int, w_pos2: int) -> tuple[float, float]:
    """Exact one-sided Wilcoxon signed-rank tails via subset-sum DP on doubled midranks."""
    m = len(doubled_ranks)
    total2 = sum(doubled_ranks)
    dp = [0] * (total2 + 1)
    dp[0] = 1
    running = 0
    for r2 in doubled_ranks:
        for s in range(running, -1, -1):
            dp[s + r2] += dp[s]
        running += r2
    denom = 1 << m
    p_reg = min(1.0, max(0.0, sum(dp[w_neg2:]) / denom))
    p_imp = min(1.0, max(0.0, sum(dp[w_pos2:]) / denom))
    return p_reg, p_imp


def wilcoxon_signed_rank(
    reference: Sequence[float | int | bool],
    candidate: Sequence[float | int | bool],
    *,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test on continuous per-item scores (pure stdlib).

    Ranks the magnitudes of non-zero paired differences ``|d_i|`` with average
    midranks for ties. Any non-finite candidate score (NaN/Inf) is assigned a
    catastrophic adverse magnitude larger than every finite difference so a
    diverged model never drops out of the rank sum.

    Returns a mapping with:
    - ``w_pos``: sum of ranks of improving items (candidate better than reference)
    - ``w_neg``: sum of ranks of regressing items (candidate worse than reference)
    - ``n_nonzero``: number of non-zero paired differences ranked
    - ``p_regression``: one-sided p-value for regression (``W-`` large)
    - ``p_improvement``: one-sided p-value for improvement (``W+`` large)
    - ``p_two_sided``: two-sided p-value, capped at 1.0
    - ``exact``: whether exact DP (``m <= 20``) or tie-corrected normal approx was used
    """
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
        for k in range(i, j):
            ranks.append((midrank, nonzero[k][1]))
        i = j

    w_pos = sum(r for r, sign in ranks if sign > 0)
    w_neg = sum(r for r, sign in ranks if sign < 0)

    if m <= _WILCOXON_EXACT_MAX_M:
        doubled = [round(2.0 * r) for r, _ in ranks]
        w_neg2 = sum(r2 for (_, sign), r2 in zip(ranks, doubled) if sign < 0)
        w_pos2 = sum(doubled) - w_neg2
        p_reg, p_imp = _wilcoxon_exact_tails(doubled, w_neg2, w_pos2)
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
                1.0
                if w_neg <= 0.0
                else min(1.0, max(0.0, norm.cdf(-(w_neg - 0.5 - mu) / sigma)))
            )
            p_imp = (
                1.0
                if w_pos <= 0.0
                else min(1.0, max(0.0, norm.cdf(-(w_pos - 0.5 - mu) / sigma)))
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
    frac = pos - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def paired_bootstrap_ci(
    reference: Sequence[float | int | bool],
    candidate: Sequence[float | int | bool],
    *,
    higher_is_better: bool = True,
    alpha: float = ALPHA,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float | None, float | None]:
    """Deterministic seeded paired bootstrap ``(1 - alpha)`` CI on mean improvement delta.

    Improvement delta is positive when ``candidate`` beats ``reference`` (lower
    NLL or higher margin/reward). Returns ``(None, None)`` when any candidate
    entry is non-finite so JSON outputs stay strictly finite.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    imp, _raw, non_finite = _improvement_deltas(
        reference, candidate, higher_is_better=higher_is_better
    )
    if non_finite or not imp:
        return None, None
    lo_val, hi_val = min(imp), max(imp)
    if lo_val == hi_val:
        return lo_val, hi_val
    n = len(imp)
    inv_n = 1.0 / n
    rng = random.Random(seed)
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
    """Complete paired statistics for continuous per-item metrics (NLL, margin, reward).

    Combines exact item win/loss counts (:func:`sign_test`), magnitude-sensitive
    :func:`wilcoxon_signed_rank`, and deterministic :func:`paired_bootstrap_ci`
    on the mean improvement delta. Catching both rank-weighted and mean-magnitude
    regressions ensures that tiny majority wins cannot mask catastrophic
    blow-ups on the remaining items.
    """
    imp, raw, non_finite = _improvement_deltas(
        reference, candidate, higher_is_better=higher_is_better
    )
    better, worse, ties = sign_counts(
        reference, candidate, higher_is_better=higher_is_better
    )
    sign_block = sign_test(better, worse, ties, alpha=alpha)
    wilcoxon = wilcoxon_signed_rank(
        reference, candidate, higher_is_better=higher_is_better
    )
    if non_finite:
        mean_delta: float | None = None
        mean_raw_delta: float | None = None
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


def continuous_significant_regression(
    statistics: dict[str, Any], *, alpha: float = ALPHA
) -> bool:
    """Whether continuous paired statistics show a real regression at ``alpha``.

    Returns True when any of the following hold (assuming enough items to
    distinguish a drop from chance):
    1. Non-finite candidate values produced a significant adverse Wilcoxon tail
       or corrupted the candidate mean;
    2. Wilcoxon signed-rank one-sided regression tail ``p_regression <= alpha``;
    3. For ``n >= 10``, the paired bootstrap ``(1 - alpha)`` CI on mean
       improvement delta lies strictly below zero (catching tail blow-ups).
    """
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
    if int(statistics.get("non_finite_candidate") or 0) > 0:
        # Even a single NaN/Inf on a resolvable evaluation is a hard numerical failure.
        return True
    return False


def continuous_significant_improvement(
    statistics: dict[str, Any], *, alpha: float = ALPHA
) -> bool:
    """Whether continuous paired statistics show a genuine improvement at ``alpha``.

    Requires zero non-finite candidate rows, no magnitude regression, a
    significant Wilcoxon improvement tail (``p_improvement <= alpha``), a
    positive mean improvement delta, and (for ``n >= 10``) a paired bootstrap
    confidence interval strictly above zero.
    """
    n = int(statistics.get("n") or 0)
    if not n or not significant_regression(better=0, worse=n, alpha=alpha):
        return False
    if int(statistics.get("non_finite_candidate") or 0) > 0:
        return False
    if continuous_significant_regression(statistics, alpha=alpha):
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

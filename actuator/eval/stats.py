"""Exact paired statistics for the verdict layer. Stdlib, no scipy.

Binary verdicts from per-item point arithmetic are, on 64-item packs, noise-width
at the margin — a truly neutral candidate with odd churn fails a zero-tolerance
point comparison with probability exactly 0.5. The per-item data needed for
honest paired statistics is already in every score (``pack.py`` retains
``per_probe``); this module supplies the exact arithmetic the verdict layer
attaches to its checks. The no-scipy discipline follows the exact t-tail
(Abramowitz and Stegun's finite series) in ``actuator/contract/qualify.py``.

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

Two compositions sit on top of them, and they are here rather than in a
qualifier because **three** verdict surfaces apply the same policy — the
runtime qualifier (``eval/runtime.py``), the receipt (``audit/receipt.py``, the
most-used verdict surface) and the native qualifier (``recipes/native.py``). A
policy drifting between surfaces is a defect, so the arithmetic and the rule live
in one place and only the per-surface *vocabulary* differs:

- :func:`paired_verdict_statistics` — the frozen statistics block every
  surface attaches to a check.
- :func:`pass_is_resolvable` — the direction-aware resolvability rule (consult
  the observed direction before demoting a point-pass).

Neither adds arithmetic; both compose the exact methods above.

**The gate's rule:** the export is blocked only by a regression significant at
:data:`ALPHA`, one-sided, so the probability-0.5 false block above does not reach
the ship-gate. One test serves every
scorer, item by item: :func:`sign_counts` reduces two per-item vectors to better / worse /
tied items (for 0/1 outcomes these are exactly McNemar's discordant cells), and
:func:`significant_regression` is :func:`mcnemar_exact`'s one-sided tail on them (the exact
sign test, which McNemar's conditional form is). :func:`sign_test` is the statistics block
the held-out check records. None of them adds arithmetic.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist
from typing import Any

__all__ = [
    "ALPHA",
    "mcnemar_exact",
    "minimal_detectable_regression",
    "paired_counts",
    "paired_delta_ci",
    "paired_verdict_statistics",
    "pass_is_resolvable",
    "sign_counts",
    "sign_test",
    "significant_improvement",
    "significant_regression",
    "wilson_interval",
]

#: The significance level, the verdict layer's default.
ALPHA = 0.05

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
    better = worse = 0
    for before, after in zip(reference, candidate):
        if not math.isfinite(before):
            raise ValueError(f"the reference's per-item value {before!r} is not a measurement")
        if not math.isfinite(after):
            worse += 1
            continue
        if after == before:
            continue
        if (after > before) == higher_is_better:
            better += 1
        else:
            worse += 1
    return better, worse, len(reference) - better - worse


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

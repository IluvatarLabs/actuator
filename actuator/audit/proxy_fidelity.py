"""Proxy yardstick fidelity gate and median-of-reruns estimator.

Pure Python standard library (zero ``torch``, ``scipy``, or ``numpy`` imports).
Implements the DuoDiscover repeat-eval noise calibration and restricted
Kendall's tau validation gate:

1. Estimate within-state repeat evaluation noise ``sigma_ucb`` (exact 95% upper
   confidence bound via the chi-squared lower quantile).
2. Filter state pairs separated in true score by strictly more than
   ``max(2 * sigma_ucb, min_gap_floor)`` (default floor ``0.01``).
3. Compute restricted Kendall's tau over the resolved pairs and a one-sided
   exact or seeded Monte-Carlo permutation p-value for positive rank agreement.
4. Validate the proxy yardstick iff ``resolved_states >= 6``, ``tau >= 0.5``,
   and ``p_value < 0.05``; immediately invalidate the proxy whenever ``tau < 0.5``.
5. Report true candidate scores via :func:`median_of_reruns`, never search-max.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_CONFIDENCE",
    "DEFAULT_MIN_GAP_FLOOR",
    "DEFAULT_MIN_RESOLVED_STATES",
    "DEFAULT_MIN_TAU",
    "DEFAULT_PERMUTATIONS",
    "ProxyFidelityResult",
    "SigmaEstimate",
    "chi2_lower_quantile",
    "estimate_repeat_eval_sigma",
    "median_of_reruns",
    "validate_proxy_fidelity",
]

DEFAULT_CONFIDENCE = 0.95
DEFAULT_MIN_GAP_FLOOR = 0.01
DEFAULT_MIN_RESOLVED_STATES = 6
DEFAULT_MIN_TAU = 0.5
DEFAULT_ALPHA = 0.05
DEFAULT_PERMUTATIONS = 10_000
_EXACT_PERM_MAX_N = 7


def _coerce_finite_float(value: Any, *, label: str = "score") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return out


def median_of_reruns(scores: Sequence[float | int]) -> float:
    """Return the exact median across repeated true evaluations (never search-max)."""
    if not scores:
        raise ValueError("median_of_reruns requires at least one score")
    clean = [_coerce_finite_float(v, label="rerun score") for v in scores]
    return float(statistics.median(clean))


def _regularized_gamma_p(a: float, x: float) -> float:
    """Regularized lower incomplete gamma function ``P(a, x)`` for ``a > 0, x >= 0``."""
    if a <= 0.0:
        raise ValueError("gamma shape parameter a must be positive")
    if x <= 0.0:
        return 0.0

    log_prefactor = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1.0:
        # Series representation: converges rapidly when x < a + 1.
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1e-15:
                break
        return min(1.0, max(0.0, total * math.exp(log_prefactor)))

    # Modified Lentz continued fraction for upper incomplete gamma Q(a, x).
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-15:
            break
    q = h * math.exp(log_prefactor)
    return min(1.0, max(0.0, 1.0 - q))


def chi2_lower_quantile(df: int, prob: float) -> float:
    """Exact lower quantile ``q`` satisfying ``P(Chi2(df) <= q) == prob``."""
    if isinstance(df, bool) or df < 1:
        raise ValueError(f"degrees of freedom must be a positive integer, got {df!r}")
    if not 0.0 < prob < 1.0:
        raise ValueError(f"prob must lie in (0, 1), got {prob!r}")

    a = 0.5 * df
    lo = 0.0
    hi = max(float(df), 1.0)
    while _regularized_gamma_p(a, 0.5 * hi) < prob:
        hi *= 2.0
        if hi > 1e12:
            break

    for _ in range(120):
        mid = 0.5 * (lo + hi)
        cdf = _regularized_gamma_p(a, 0.5 * mid)
        if cdf < prob:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class SigmaEstimate:
    """Pooled within-state repeat-evaluation noise estimate and upper confidence bound."""

    sigma_point: float
    sigma_ucb: float
    degrees_of_freedom: int
    n_groups: int
    total_runs: int
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sigma_point": round(self.sigma_point, 8),
            "sigma_ucb": round(self.sigma_ucb, 8),
            "degrees_of_freedom": self.degrees_of_freedom,
            "n_groups": self.n_groups,
            "total_runs": self.total_runs,
            "confidence": self.confidence,
        }


def estimate_repeat_eval_sigma(
    rerun_groups: Sequence[Sequence[float | int]],
    *,
    confidence: float = DEFAULT_CONFIDENCE,
) -> SigmaEstimate:
    """Estimate repeat-eval standard deviation and its exact chi-squared upper bound.

    Each element of ``rerun_groups`` is a sequence of repeated true-evaluation
    scores measured on the same frozen candidate/state. Groups with ``len >= 2``
    contribute ``len - 1`` degrees of freedom to the pooled within-state sum of
    squares.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {confidence!r}")
    if not rerun_groups:
        raise ValueError("rerun_groups must contain at least one state group")

    ss_total = 0.0
    df_total = 0
    total_runs = 0
    contributing_groups = 0

    for group in rerun_groups:
        if not group:
            raise ValueError("rerun group cannot be empty")
        vals = [_coerce_finite_float(v, label="rerun score") for v in group]
        total_runs += len(vals)
        if len(vals) < 2:
            continue
        contributing_groups += 1
        mean_val = math.fsum(vals) / len(vals)
        ss_total += math.fsum((v - mean_val) ** 2 for v in vals)
        df_total += len(vals) - 1

    if df_total <= 0:
        raise ValueError(
            "repeat-eval noise estimation requires at least one state with >= 2 reruns"
        )

    variance = ss_total / df_total
    sigma_point = math.sqrt(max(0.0, variance))
    if ss_total == 0.0:
        sigma_ucb = 0.0
    else:
        lower_chi2 = chi2_lower_quantile(df_total, 1.0 - confidence)
        sigma_ucb = math.sqrt(ss_total / lower_chi2)

    return SigmaEstimate(
        sigma_point=sigma_point,
        sigma_ucb=sigma_ucb,
        degrees_of_freedom=df_total,
        n_groups=contributing_groups,
        total_runs=total_runs,
        confidence=confidence,
    )


FidelityStatus = Literal[
    "valid",
    "invalidated",
    "insufficient_states",
    "no_resolved_pairs",
    "not_significant",
]


@dataclass(frozen=True)
class ProxyFidelityResult:
    """Outcome of the proxy yardstick fidelity validation gate."""

    valid: bool
    invalidated: bool
    status: FidelityStatus
    reason: str
    total_states: int
    resolved_states: int
    resolved_pairs: int
    concordant: int
    discordant: int
    proxy_ties: int
    tau: float
    p_value: float
    exact_permutation: bool
    n_permutations: int
    sigma_point: float | None
    sigma_ucb: float
    min_gap: float
    min_tau: float
    alpha: float
    min_resolved_states: int
    true_medians: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "invalidated": self.invalidated,
            "status": self.status,
            "reason": self.reason,
            "total_states": self.total_states,
            "resolved_states": self.resolved_states,
            "resolved_pairs": self.resolved_pairs,
            "concordant": self.concordant,
            "discordant": self.discordant,
            "proxy_ties": self.proxy_ties,
            "tau": round(self.tau, 6),
            "p_value": round(self.p_value, 6),
            "exact_permutation": self.exact_permutation,
            "n_permutations": self.n_permutations,
            "sigma_point": None if self.sigma_point is None else round(self.sigma_point, 8),
            "sigma_ucb": round(self.sigma_ucb, 8),
            "min_gap": round(self.min_gap, 8),
            "min_tau": self.min_tau,
            "alpha": self.alpha,
            "min_resolved_states": self.min_resolved_states,
            "true_medians": [round(v, 6) for v in self.true_medians],
        }


def _restricted_kendall_counts(
    proxy_scores: Sequence[float],
    resolved_pairs: Sequence[tuple[int, int, int]],
) -> tuple[int, int, int]:
    """Return ``(concordant, discordant, proxy_ties)`` across pre-resolved true pairs."""
    concordant = 0
    discordant = 0
    proxy_ties = 0
    for i, j, true_sign in resolved_pairs:
        dx = proxy_scores[i] - proxy_scores[j]
        if dx == 0.0:
            proxy_ties += 1
        elif (dx > 0.0 and true_sign > 0) or (dx < 0.0 and true_sign < 0):
            concordant += 1
        else:
            discordant += 1
    return concordant, discordant, proxy_ties


def _permutation_p_value(
    proxy_scores: Sequence[float],
    resolved_pairs: Sequence[tuple[int, int, int]],
    observed_diff: int,
    *,
    n_permutations: int,
    seed: int,
) -> tuple[float, bool, int]:
    """One-sided permutation p-value ``P(tau_perm >= tau_obs)`` under independence."""
    n = len(proxy_scores)
    if not resolved_pairs:
        return 1.0, True, 0

    if n <= _EXACT_PERM_MAX_N:
        total = 0
        ge_count = 0
        for perm in itertools.permutations(proxy_scores):
            total += 1
            diff = 0
            for i, j, true_sign in resolved_pairs:
                dx = perm[i] - perm[j]
                if dx > 0.0:
                    diff += true_sign
                elif dx < 0.0:
                    diff -= true_sign
            if diff >= observed_diff:
                ge_count += 1
        return ge_count / total, True, total

    rng = random.Random(seed)
    pool = list(proxy_scores)
    ge_count = 0
    for _ in range(n_permutations):
        rng.shuffle(pool)
        diff = 0
        for i, j, true_sign in resolved_pairs:
            dx = pool[i] - pool[j]
            if dx > 0.0:
                diff += true_sign
            elif dx < 0.0:
                diff -= true_sign
        if diff >= observed_diff:
            ge_count += 1
    # Phipson-Smyth exact Monte-Carlo p-value prevents zero-p artifacts.
    return (ge_count + 1) / (n_permutations + 1), False, n_permutations


def validate_proxy_fidelity(
    proxy_scores: Sequence[float | int],
    true_scores: Sequence[float | int | Sequence[float | int]],
    *,
    repeat_eval_groups: Sequence[Sequence[float | int]] | None = None,
    sigma_ucb: float | None = None,
    confidence: float = DEFAULT_CONFIDENCE,
    min_gap_floor: float = DEFAULT_MIN_GAP_FLOOR,
    min_resolved_states: int = DEFAULT_MIN_RESOLVED_STATES,
    min_tau: float = DEFAULT_MIN_TAU,
    alpha: float = DEFAULT_ALPHA,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = 0,
) -> ProxyFidelityResult:
    """Validate whether a fast proxy yardstick reliably ranks states against true evals.

    Parameters
    ----------
    proxy_scores:
        One proxy score per evaluated state.
    true_scores:
        Aligned true evaluation scores — either one scalar per state or a
        sequence of repeated true evaluation scores per state (in which case
        :func:`median_of_reruns` reduces each state's true score and repeat
        groups automatically calibrate ``sigma_ucb`` when ``repeat_eval_groups``
        and ``sigma_ucb`` are omitted).
    repeat_eval_groups:
        Optional explicit repeated true-eval groups used to compute ``sigma_ucb``.
    sigma_ucb:
        Optional pre-calibrated 95% upper confidence bound on repeat-eval noise.
    """
    if len(proxy_scores) != len(true_scores):
        raise ValueError(
            f"proxy_scores and true_scores must have equal length, got "
            f"{len(proxy_scores)} and {len(true_scores)}"
        )
    if not proxy_scores:
        raise ValueError("proxy_scores cannot be empty")
    if min_gap_floor < 0.0 or not math.isfinite(min_gap_floor):
        raise ValueError(f"min_gap_floor must be non-negative and finite, got {min_gap_floor!r}")
    if min_resolved_states < 2:
        raise ValueError(f"min_resolved_states must be >= 2, got {min_resolved_states!r}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations!r}")

    clean_proxy = [_coerce_finite_float(v, label="proxy_score") for v in proxy_scores]
    inferred_groups: list[list[float]] = []
    clean_true: list[float] = []
    for raw_true in true_scores:
        if isinstance(raw_true, Sequence) and not isinstance(raw_true, (str, bytes)):
            group = [_coerce_finite_float(v, label="true_score") for v in raw_true]
            if not group:
                raise ValueError("per-state true rerun sequence cannot be empty")
            clean_true.append(median_of_reruns(group))
            if len(group) >= 2:
                inferred_groups.append(group)
        else:
            clean_true.append(_coerce_finite_float(raw_true, label="true_score"))

    sigma_point: float | None = None
    if sigma_ucb is not None:
        resolved_sigma_ucb = _coerce_finite_float(sigma_ucb, label="sigma_ucb")
        if resolved_sigma_ucb < 0.0:
            raise ValueError(f"sigma_ucb must be non-negative, got {resolved_sigma_ucb!r}")
    elif repeat_eval_groups is not None:
        sig = estimate_repeat_eval_sigma(repeat_eval_groups, confidence=confidence)
        sigma_point = sig.sigma_point
        resolved_sigma_ucb = sig.sigma_ucb
    elif inferred_groups:
        sig = estimate_repeat_eval_sigma(inferred_groups, confidence=confidence)
        sigma_point = sig.sigma_point
        resolved_sigma_ucb = sig.sigma_ucb
    else:
        resolved_sigma_ucb = 0.0

    min_gap = max(2.0 * resolved_sigma_ucb, min_gap_floor)

    n = len(clean_proxy)
    resolved_pairs: list[tuple[int, int, int]] = []
    resolved_state_indices: set[int] = set()
    for i in range(n):
        for j in range(i + 1, n):
            dy = clean_true[i] - clean_true[j]
            if abs(dy) > min_gap:
                resolved_pairs.append((i, j, 1 if dy > 0.0 else -1))
                resolved_state_indices.add(i)
                resolved_state_indices.add(j)

    n_resolved_pairs = len(resolved_pairs)
    n_resolved_states = len(resolved_state_indices)

    if n_resolved_pairs == 0:
        return ProxyFidelityResult(
            valid=False,
            invalidated=True,
            status="no_resolved_pairs",
            reason=(
                f"No state pairs exceeded min_gap={min_gap:.4f} "
                f"(2*sigma_ucb={2.0 * resolved_sigma_ucb:.4f}, floor={min_gap_floor:.4f})."
            ),
            total_states=n,
            resolved_states=0,
            resolved_pairs=0,
            concordant=0,
            discordant=0,
            proxy_ties=0,
            tau=0.0,
            p_value=1.0,
            exact_permutation=True,
            n_permutations=0,
            sigma_point=sigma_point,
            sigma_ucb=resolved_sigma_ucb,
            min_gap=min_gap,
            min_tau=min_tau,
            alpha=alpha,
            min_resolved_states=min_resolved_states,
            true_medians=tuple(clean_true),
        )

    concordant, discordant, proxy_ties = _restricted_kendall_counts(clean_proxy, resolved_pairs)
    diff = concordant - discordant
    tau = diff / n_resolved_pairs
    p_value, exact_perm, perm_count = _permutation_p_value(
        clean_proxy,
        resolved_pairs,
        diff,
        n_permutations=n_permutations,
        seed=seed,
    )

    # Immediately invalidate whenever tau drops below min_tau (default 0.5).
    if tau < min_tau:
        status: FidelityStatus = "invalidated"
        valid = False
        invalidated = True
        reason = (
            f"Proxy yardstick invalidated immediately: restricted Kendall tau={tau:.4f} "
            f"< {min_tau:.2f} across {n_resolved_pairs} resolved pairs "
            f"({n_resolved_states} states, p={p_value:.4g})."
        )
    elif n_resolved_states < min_resolved_states:
        status = "insufficient_states"
        valid = False
        invalidated = False
        reason = (
            f"Insufficient resolved states for proxy validation: got {n_resolved_states}, "
            f"need at least {min_resolved_states} states separated by > {min_gap:.4f}."
        )
    elif p_value >= alpha:
        status = "not_significant"
        valid = False
        invalidated = False
        reason = (
            f"Proxy rank correlation is not statistically significant: tau={tau:.4f}, "
            f"p={p_value:.4g} >= alpha={alpha:.4g}."
        )
    else:
        status = "valid"
        valid = True
        invalidated = False
        reason = (
            f"Proxy yardstick validated: tau={tau:.4f} >= {min_tau:.2f}, "
            f"p={p_value:.4g} < {alpha:.4g} across {n_resolved_states} resolved states "
            f"({n_resolved_pairs} pairs, min_gap={min_gap:.4f})."
        )

    return ProxyFidelityResult(
        valid=valid,
        invalidated=invalidated,
        status=status,
        reason=reason,
        total_states=n,
        resolved_states=n_resolved_states,
        resolved_pairs=n_resolved_pairs,
        concordant=concordant,
        discordant=discordant,
        proxy_ties=proxy_ties,
        tau=tau,
        p_value=p_value,
        exact_permutation=exact_perm,
        n_permutations=perm_count,
        sigma_point=sigma_point,
        sigma_ucb=resolved_sigma_ucb,
        min_gap=min_gap,
        min_tau=min_tau,
        alpha=alpha,
        min_resolved_states=min_resolved_states,
        true_medians=tuple(clean_true),
    )

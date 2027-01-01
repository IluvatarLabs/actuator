"""Exact paired statistics for verdicts, in the standard library alone."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import groupby
from statistics import NormalDist
from typing import Any

ALPHA = 0.05
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0
_EXACT_WILCOXON_MAX = 20
_BOOTSTRAP_GATE_MIN = 10
Scores = Sequence[float]
OptionalScores = Sequence[float | None]


def _aligned(reference: Sequence[Any], candidate: Sequence[Any]) -> list[tuple[Any, Any]]:
    if len(reference) != len(candidate):
        raise ValueError(
            f"paired vectors must align item for item, got {len(reference)} and {len(candidate)}"
        )
    return list(zip(reference, candidate))


def _clamped(p: float) -> float:
    return min(1.0, max(0.0, p))


def _binomial_tail(k: int, d: int) -> float:
    """``P(X >= k)`` for ``X ~ Binomial(d, 1/2)``."""
    return 1.0 if k <= 0 else sum(math.comb(d, i) for i in range(k, d + 1)) / 2**d


def mcnemar_exact(*, gains: int, losses: int) -> tuple[float, float]:
    """Exact conditional McNemar p-values: one-sided for a regression, and two-sided."""
    if gains < 0 or losses < 0:
        raise ValueError("discordant counts cannot be negative")
    d = gains + losses
    if d == 0:
        return 1.0, 1.0
    worse = _binomial_tail(losses, d)
    better = 1.0 - _binomial_tail(losses + 1, d)
    return worse, min(1.0, 2.0 * min(worse, better))


def significant_regression(*, better: int, worse: int, alpha: float = ALPHA) -> bool:
    return mcnemar_exact(gains=better, losses=worse)[0] <= alpha


def significant_improvement(*, better: int, worse: int, alpha: float = ALPHA) -> bool:
    return significant_regression(better=worse, worse=better, alpha=alpha)


def wilson_interval(hits: int, n: int, *, alpha: float = ALPHA) -> tuple[float, float]:
    """Wilson (1927) score interval for the rate ``hits / n``."""
    if n <= 0 or not 0 <= hits <= n:
        raise ValueError(f"wilson_interval needs 0 <= hits <= n, got {hits}/{n}")
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    p = hits / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n)) / denom
    low = 0.0 if hits == 0 else _clamped(centre - half)
    return low, 1.0 if hits == n else _clamped(centre + half)


def _newcombe(both: int, ref_only: int, cand_only: int, neither: int, alpha: float) -> list[float]:
    """Newcombe (1998) method 10 interval on the paired difference ``candidate - reference``."""
    n = both + ref_only + cand_only + neither
    ref = both + ref_only
    cand = both + cand_only
    ref_low, ref_high = wilson_interval(ref, n, alpha=alpha)
    cand_low, cand_high = wilson_interval(cand, n, alpha=alpha)
    spread = ref * (n - ref) * cand * (n - cand)
    num = both * neither - ref_only * cand_only
    corr = max(0.0, num - n / 2.0) if num > 0 else num
    phi = corr / math.sqrt(spread) if spread > 0 else 0.0

    def width(a: float, b: float) -> float:
        return math.sqrt(max(0.0, a**2 - 2.0 * phi * a * b + b**2))

    delta = cand / n - ref / n
    low = delta - width(cand / n - cand_low, ref_high - ref / n)
    high = delta + width(cand_high - cand / n, ref / n - ref_low)
    return [max(-1.0, low), min(1.0, high)]


def minimal_detectable_regression(
    n_items: int, discordant: int, *, alpha: float = ALPHA
) -> int | None:
    """The smallest net loss of items that ``alpha`` can resolve when ``discordant`` items flip."""
    if not 0 <= discordant <= n_items:
        raise ValueError(
            f"assumed discordance must be within the item count, got {discordant} of {n_items}"
        )
    if discordant == 0:
        return 0
    resolved = (k for k in range(discordant + 1) if _binomial_tail(k, discordant) <= alpha)
    needed = next(resolved, None)
    return None if needed is None else 2 * needed - discordant


def pass_is_resolvable(*, bound_items: float, detectable: int | None, adverse_items: int) -> bool:
    """Whether staying within ``bound_items`` proves anything, given the churn seen."""
    if adverse_items <= 0:
        return True
    return detectable is not None and bound_items + 1e-9 >= detectable


_DERIVED = (
    "base_rate",
    "trained_rate",
    "delta",
    "discordant",
    "significant_regression",
    "significant_improvement",
)


@dataclass(frozen=True)
class PairedAxis:
    """One 0/1 property before and after. Gains and losses count the good and the bad direction."""

    n_total: int
    n_paired: int = 0
    base_hits: int = 0
    trained_hits: int = 0
    gains: int = 0
    losses: int = 0
    p_regression: float = 1.0
    p_improvement: float = 1.0
    p_two_sided: float = 1.0
    delta_ci: list[float] | None = None
    alpha: float = ALPHA

    @property
    def base_rate(self) -> float | None:
        return self.base_hits / self.n_paired if self.n_paired else None

    @property
    def trained_rate(self) -> float | None:
        return self.trained_hits / self.n_paired if self.n_paired else None

    @property
    def delta(self) -> float | None:
        return self.trained_rate - self.base_rate if self.n_paired else None

    @property
    def discordant(self) -> int:
        return self.gains + self.losses

    @property
    def significant_regression(self) -> bool:
        return self.losses > self.gains and self.p_regression <= self.alpha

    @property
    def significant_improvement(self) -> bool:
        return self.gains > self.losses and self.p_improvement <= self.alpha

    @property
    def verdict(self) -> str:
        if not self.n_paired:
            return "not_applicable"
        if self.significant_regression:
            return "regressed"
        return "improved" if self.significant_improvement else "held"

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), **{name: getattr(self, name) for name in _DERIVED}}


def paired_axis(
    reference: OptionalScores,
    candidate: OptionalScores,
    *,
    higher_is_better: bool = True,
    alpha: float = ALPHA,
) -> PairedAxis:
    """Exact McNemar test and Newcombe interval, leaving out pairs where either side is ``None``."""
    scored = [pair for pair in _aligned(reference, candidate) if None not in pair]
    table = [0, 0, 0, 0]
    for before, after in scored:
        if float(before) not in (0.0, 1.0) or float(after) not in (0.0, 1.0):
            raise ValueError(f"per-item scores must be binary outcomes, got {before!r}/{after!r}")
        table[2 * (not before) + (not after)] += 1
    if not scored:
        return PairedAxis(n_total=len(reference), alpha=alpha)
    both, ref_only, cand_only, _ = table
    gains, losses = (cand_only, ref_only) if higher_is_better else (ref_only, cand_only)
    p_regression, p_two_sided = mcnemar_exact(gains=gains, losses=losses)
    return PairedAxis(
        n_total=len(reference),
        n_paired=len(scored),
        base_hits=both + ref_only,
        trained_hits=both + cand_only,
        gains=gains,
        losses=losses,
        p_regression=p_regression,
        p_improvement=mcnemar_exact(gains=losses, losses=gains)[0],
        p_two_sided=p_two_sided,
        delta_ci=_newcombe(*table, alpha),
        alpha=alpha,
    )


def compare_paired_axis(
    reference: OptionalScores, candidate: OptionalScores, **options: Any
) -> dict[str, Any]:
    """:func:`paired_axis` as the dictionary written into audit files."""
    return paired_axis(reference, candidate, **options).as_dict()


def axis_sentence(axis: Mapping[str, Any], words: str, **fields: Any) -> str:
    """``words`` filled in from ``fields`` and a paired axis; ``{rates}`` is before and after, and
    ``{change}`` the points between them."""
    if axis["delta"] is not None:
        fields["rates"] = f"{axis['base_rate']:.1%} -> {axis['trained_rate']:.1%}"
        fields["change"] = f"delta {100 * axis['delta']:+.1f} pts"
    return words.format(**{**axis, **fields})


def is_binary_outcomes(reference: Scores, candidate: Scores) -> bool:
    """Whether the two vectors align, hold something, and hold only 0 and 1."""
    return (
        bool(reference) and len(reference) == len(candidate) and {*reference, *candidate} <= {0, 1}
    )


def paired_verdict_statistics(
    reference: Scores, candidate: Scores, *, alpha: float = ALPHA
) -> dict[str, Any] | None:
    """The statistics a check records for pass/fail items, or ``None`` for any other scores."""
    if not is_binary_outcomes(reference, candidate):
        return None
    axis = compare_paired_axis(reference, candidate, alpha=alpha)
    kept = ("gains", "losses", "discordant", "p_two_sided", "delta_ci", "alpha")
    return {**{name: axis[name] for name in kept}, "p_one_sided": axis["p_regression"]}


def _gains(
    reference: Scores, candidate: Scores, *, higher_is_better: bool = True
) -> tuple[list[float], int]:
    """How much each item improved, and how many candidate scores are not finite numbers."""
    pairs = _aligned(reference, candidate)
    if not pairs:
        raise ValueError("paired statistics need at least one item")
    for before in reference:
        if not math.isfinite(before):
            raise ValueError(f"the reference's per-item value {before!r} is not a measurement")
    deltas = [float(after) - float(before) for before, after in pairs if math.isfinite(after)]
    lost = len(pairs) - len(deltas)
    return deltas if higher_is_better else [-delta for delta in deltas], lost


def sign_counts(
    reference: Scores, candidate: Scores, *, higher_is_better: bool = True
) -> tuple[int, int, int]:
    """How many items got better, got worse (a non-finite score always did) and stayed equal."""
    gains, lost = _gains(reference, candidate, higher_is_better=higher_is_better)
    return sum(g > 0 for g in gains), sum(g < 0 for g in gains) + lost, sum(g == 0 for g in gains)


def sign(before: float, after: float, *, higher_is_better: bool = True) -> int:
    """1 when one item got better, -1 when worse, 0 when equal."""
    better, worse, _ = sign_counts([before], [after], higher_is_better=higher_is_better)
    return better - worse


def sign_test(better: int, worse: int, ties: int, *, alpha: float = ALPHA) -> dict[str, Any]:
    """The sign test on :func:`sign_counts`, with an interval on the net share of better items."""
    n = better + worse + ties
    if min(better, worse, ties) < 0 or n == 0:
        raise ValueError("a sign test needs non-negative counts and at least one item")
    interval = [0.0, 0.0]
    changed = better + worse
    if changed:
        rates = wilson_interval(better, changed, alpha=alpha)
        interval = [changed / n * (2.0 * rate - 1.0) for rate in rates]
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


def _midranks(values: Scores) -> tuple[dict[float, float], int]:
    """Each value's rank, ties sharing the middle one, and the tie term of the rank variance."""
    ranks = {}
    ties = 0
    seen = 0
    for value, group in groupby(sorted(values)):
        size = len(list(group))
        ranks[value] = seen + (size + 1) / 2.0
        ties += size**3 - size
        seen += size
    return ranks, ties


def _exact_rank_tail(ranks: Scores, w: float) -> float:
    """P(sum >= w), counting every assignment of signs on doubled ranks."""
    doubled = [round(2.0 * rank) for rank in ranks]
    ways = [1] + [0] * sum(doubled)
    for rank in doubled:
        for total in range(len(ways) - 1, rank - 1, -1):
            ways[total] += ways[total - rank]
    return _clamped(sum(ways[round(2.0 * w) :]) / 2 ** len(ranks))


def _normal_rank_tail(m: int, ties: int, w: float) -> float:
    mean = m * (m + 1) / 4.0
    variance = m * (m + 1) * (2 * m + 1) / 24.0 - ties / 48.0
    if variance <= 0.0:
        return float(w <= mean)
    return _clamped(NormalDist().cdf((mean + 0.5 - w) / math.sqrt(variance))) if w > 0 else 1.0


def _wilcoxon(gains: Scores, lost: int) -> dict[str, Any]:
    """The signed-rank test; a score that is not finite ranks as the largest loss."""
    moved = [gain for gain in gains if gain]
    moved += [-2.0 * (max(map(abs, moved), default=0.0) + 1.0)] * lost
    m = len(moved)
    ranks, ties = _midranks([abs(gain) for gain in moved])
    w_pos = sum(ranks[gain] for gain in moved if gain > 0)
    w_neg = sum(ranks[-gain] for gain in moved if gain < 0)
    exact = m <= _EXACT_WILCOXON_MAX
    if exact:
        tails = [_exact_rank_tail([ranks[abs(gain)] for gain in moved], w) for w in (w_neg, w_pos)]
    else:
        tails = [_normal_rank_tail(m, ties, w) for w in (w_neg, w_pos)]
    return {
        "w_pos": float(w_pos),
        "w_neg": float(w_neg),
        "n_nonzero": m,
        "p_regression": tails[0],
        "p_improvement": tails[1],
        "p_two_sided": min(1.0, 2.0 * min(tails)),
        "exact": exact,
    }


def _percentile(sorted_values: Scores, q: float) -> float:
    pos = q * (len(sorted_values) - 1)
    low = int(pos)
    high = min(len(sorted_values) - 1, low + 1)
    return sorted_values[low] + (pos - low) * (sorted_values[high] - sorted_values[low])


def paired_bootstrap_ci(
    reference: Scores,
    candidate: Scores,
    *,
    higher_is_better: bool = True,
    alpha: float = ALPHA,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float | None, float | None]:
    """Seeded paired bootstrap interval on the mean improvement."""
    gains, lost = _gains(reference, candidate, higher_is_better=higher_is_better)
    if lost:
        return None, None
    if min(gains) == max(gains):
        return gains[0], gains[0]
    n = len(gains)
    rng = random.Random(seed)
    means = sorted(math.fsum(rng.choices(gains, k=n)) * (1.0 / n) for _ in range(n_resamples))
    return _percentile(means, alpha / 2.0), _percentile(means, 1.0 - alpha / 2.0)


def continuous_paired_test(
    reference: Scores, candidate: Scores, *, higher_is_better: bool = True, alpha: float = ALPHA
) -> dict[str, Any]:
    """Sign test, Wilcoxon and bootstrap interval of one continuous metric."""
    better = {"higher_is_better": higher_is_better}
    gains, lost = _gains(reference, candidate, **better)
    signs = sign_test(*sign_counts(reference, candidate, **better), alpha=alpha)
    mean = None if lost else math.fsum(gains) / len(gains)
    interval = paired_bootstrap_ci(reference, candidate, alpha=alpha, **better)
    return {
        **signs,
        "sign_p_value": signs["p_value"],
        "wilcoxon": _wilcoxon(gains, lost),
        "mean_delta": mean,
        "mean_raw_delta": mean if lost or higher_is_better else -mean,
        "bootstrap_ci": None if lost else list(interval),
        "non_finite_candidate": lost,
    }


def _direction(statistics: Mapping[str, Any], alpha: float) -> int:
    """-1 when :func:`continuous_paired_test` shows a real regression, 1 a real improvement."""
    n = int(statistics.get("n") or 0)
    if n <= 0 or not significant_regression(better=0, worse=n, alpha=alpha):
        return 0
    ranks = statistics.get("wilcoxon") or {}
    bounds = statistics.get("bootstrap_ci") if n >= _BOOTSTRAP_GATE_MIN else None
    low, high = bounds or (None, None)
    fell = ranks.get("p_regression", 1.0) <= alpha or (high is not None and high < 0.0)
    if fell or statistics.get("non_finite_candidate"):
        return -1
    rose = ranks.get("p_improvement", 1.0) <= alpha and (low is None or low > 0.0)
    return int(rose and (statistics.get("mean_delta") or 0.0) > 0.0)


def continuous_significant_regression(
    statistics: Mapping[str, Any], *, alpha: float = ALPHA
) -> bool:
    return _direction(statistics, alpha) < 0


def continuous_significant_improvement(
    statistics: Mapping[str, Any], *, alpha: float = ALPHA
) -> bool:
    return _direction(statistics, alpha) > 0


def auroc(scores: Scores, labels: Sequence[int | bool]) -> float | None:
    """Area under the ROC curve, ties counting half; ``None`` unless both classes are present."""
    positive = [float(score) for score, label in zip(scores, labels, strict=True) if int(label)]
    negatives = len(scores) - len(positive)
    if not positive or not negatives:
        return None
    ranks, _ = _midranks([float(score) for score in scores])
    wins = sum(ranks[score] for score in positive) - len(positive) * (len(positive) + 1) / 2.0
    return wins / (len(positive) * negatives)


def calibration_bin_sums(
    confidences: Scores, correctness: Scores, *, bins: int = 10
) -> list[list[float]]:
    """Per equal-width bin on ``[0, 1]``: ``[sum of confidence, sum of correctness, count]``."""
    sums = [[0.0, 0.0, 0.0] for _ in range(bins)]
    for raw, correct in zip(confidences, correctness, strict=True):
        confidence = _clamped(float(raw))
        row = sums[min(bins - 1, int(confidence * bins))]
        row[0] += confidence
        row[1] += float(correct)
        row[2] += 1.0
    return sums


def expected_calibration_error(
    confidences: Scores, correctness: Scores, *, bins: int = 10
) -> float:
    """The gap between confidence and accuracy per bin, weighted by the bin's share of items."""
    n = len(confidences)
    if n == 0 or len(correctness) != n:
        return 0.0
    return sum(
        (count / n) * abs(confidence / count - correct / count)
        for confidence, correct, count in calibration_bin_sums(confidences, correctness, bins=bins)
        if count
    )

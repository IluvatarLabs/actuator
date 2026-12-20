"""Multi-harness generalization matrix for cross-harness model evaluation.

Evaluates a ``(base_model, candidate_model)`` pair across two or more distinct
agent harnesses (following the multi-harness transfer principle popularized by
FineEnvs) using Actuator's exact paired statistics (:mod:`actuator.eval.stats`):

- Binary 0/1 task outcomes use exact conditional McNemar (:func:`mcnemar_exact`)
  and Newcombe paired proportion intervals (:func:`paired_delta_ci`).
- Continuous per-task scores use paired Wilcoxon signed-rank and deterministic
  seeded bootstrap confidence intervals (:func:`continuous_paired_test`,
  :func:`paired_bootstrap_ci`).

Anti-overfitting guarantee:
- Refuses to certify ``"harness_independent_gain"`` unless at least two distinct
  harnesses show statistically significant (or non-regressing positive)
  improvement, transfer ratio meets the configured floor, and **zero** harnesses
  suffer a statistically significant regression.
- Explicitly flags ``"harness_bound_overfit"`` when gains materialize on only
  one harness while regressing or stalling on another.

Pure Python standard library plus :mod:`actuator.eval.stats` (zero ``torch``
imports at module load time).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from actuator.eval.stats import (
    ALPHA,
    continuous_paired_test,
    continuous_significant_improvement,
    continuous_significant_regression,
    is_binary_outcomes,
    mcnemar_exact,
    paired_bootstrap_ci,
    paired_counts,
    paired_delta_ci,
    significant_improvement,
    significant_regression,
)

__all__ = [
    "VERDICT_HARNESS_BOUND_OVERFIT",
    "VERDICT_HARNESS_INDEPENDENT_GAIN",
    "VERDICT_NO_GAIN",
    "VERDICT_REGRESSED",
    "HarnessEvalArm",
    "HarnessPairVerdict",
    "MultiHarnessReport",
    "MultiHarnessVerdictKind",
    "evaluate_multi_harness_generalization",
]

VERDICT_HARNESS_INDEPENDENT_GAIN = "harness_independent_gain"
VERDICT_HARNESS_BOUND_OVERFIT = "harness_bound_overfit"
VERDICT_REGRESSED = "regressed"
VERDICT_NO_GAIN = "no_gain"

MultiHarnessVerdictKind = Literal[
    "harness_independent_gain",
    "harness_bound_overfit",
    "regressed",
    "no_gain",
]

_EPS = 1e-12


@dataclass(frozen=True)
class HarnessEvalArm:
    """Paired base-vs-candidate per-task measurements for one agent harness."""

    harness_name: str
    base_scores: Mapping[str, float]
    candidate_scores: Mapping[str, float]
    higher_is_better: bool = True
    is_primary: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        clean_name = str(self.harness_name or "").strip()
        if not clean_name:
            raise ValueError("HarnessEvalArm.harness_name must be a non-empty string")
        object.__setattr__(self, "harness_name", clean_name)

        if not isinstance(self.base_scores, Mapping) or not isinstance(
            self.candidate_scores, Mapping
        ):
            raise ValueError(
                f"HarnessEvalArm({clean_name!r}) base_scores and candidate_scores must be mappings"
            )
        base_keys = set(self.base_scores.keys())
        cand_keys = set(self.candidate_scores.keys())
        if not base_keys or not cand_keys:
            raise ValueError(
                f"HarnessEvalArm({clean_name!r}) requires non-empty paired task scores"
            )
        if base_keys != cand_keys:
            only_base = sorted(base_keys - cand_keys)[:5]
            only_cand = sorted(cand_keys - base_keys)[:5]
            raise ValueError(
                f"HarnessEvalArm({clean_name!r}) base and candidate task IDs must align exactly "
                f"(only_base={only_base}, only_cand={only_cand})"
            )
        for tid, raw_val in self.base_scores.items():
            val = float(raw_val)
            if not math.isfinite(val):
                raise ValueError(
                    f"HarnessEvalArm({clean_name!r}) base_scores[{tid!r}] must be finite, "
                    f"got {raw_val!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "harness_name": self.harness_name,
            "base_scores": {str(k): float(v) for k, v in sorted(self.base_scores.items())},
            "candidate_scores": {
                str(k): float(v) for k, v in sorted(self.candidate_scores.items())
            },
            "higher_is_better": self.higher_is_better,
            "is_primary": self.is_primary,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class HarnessPairVerdict:
    """Exact paired statistical verdict for one harness in the generalization matrix."""

    harness_name: str
    is_primary: bool
    higher_is_better: bool
    n_tasks: int
    task_ids: tuple[str, ...]
    base_mean: float
    candidate_mean: float | None
    delta: float | None
    raw_delta: float | None
    p_improvement: float
    p_regression: float
    p_two_sided: float
    ci_95: tuple[float, float] | None
    test_kind: Literal["mcnemar", "wilcoxon"]
    significant_improvement: bool
    significant_regression: bool
    positive_non_regressing: bool
    non_finite_candidate: int
    statistics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "harness_name": self.harness_name,
            "is_primary": self.is_primary,
            "higher_is_better": self.higher_is_better,
            "n_tasks": self.n_tasks,
            "task_ids": list(self.task_ids),
            "base_mean": round(self.base_mean, 6),
            "candidate_mean": (
                None if self.candidate_mean is None else round(self.candidate_mean, 6)
            ),
            "delta": None if self.delta is None else round(self.delta, 6),
            "raw_delta": None if self.raw_delta is None else round(self.raw_delta, 6),
            "p_improvement": round(self.p_improvement, 8),
            "p_regression": round(self.p_regression, 8),
            "p_two_sided": round(self.p_two_sided, 8),
            "ci_95": (
                [round(self.ci_95[0], 6), round(self.ci_95[1], 6)]
                if self.ci_95 is not None
                else None
            ),
            "test_kind": self.test_kind,
            "significant_improvement": self.significant_improvement,
            "significant_regression": self.significant_regression,
            "positive_non_regressing": self.positive_non_regressing,
            "non_finite_candidate": self.non_finite_candidate,
            "statistics": dict(self.statistics),
        }


@dataclass(frozen=True)
class MultiHarnessReport:
    """Cross-harness generalization verdict across ``>= 2`` distinct agent harnesses."""

    base_model: str
    candidate_model: str
    primary_harness: str
    harness_names: tuple[str, ...]
    per_harness: dict[str, HarnessPairVerdict]
    primary_delta: float | None
    min_other_harness_delta: float | None
    worst_harness_name: str
    worst_harness_delta: float | None
    transfer_ratio: float | None
    improving_harnesses: tuple[str, ...]
    significant_improving_harnesses: tuple[str, ...]
    regressing_harnesses: tuple[str, ...]
    verdict: MultiHarnessVerdictKind
    certified: bool
    alpha: float
    min_transfer_ratio: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_model": self.base_model,
            "candidate_model": self.candidate_model,
            "primary_harness": self.primary_harness,
            "harness_names": list(self.harness_names),
            "per_harness": {name: v.to_dict() for name, v in self.per_harness.items()},
            "primary_delta": (
                None if self.primary_delta is None else round(self.primary_delta, 6)
            ),
            "min_other_harness_delta": (
                None
                if self.min_other_harness_delta is None
                else round(self.min_other_harness_delta, 6)
            ),
            "worst_harness_name": self.worst_harness_name,
            "worst_harness_delta": (
                None
                if self.worst_harness_delta is None
                else round(self.worst_harness_delta, 6)
            ),
            "transfer_ratio": (
                None if self.transfer_ratio is None else round(self.transfer_ratio, 6)
            ),
            "improving_harnesses": list(self.improving_harnesses),
            "significant_improving_harnesses": list(self.significant_improving_harnesses),
            "regressing_harnesses": list(self.regressing_harnesses),
            "verdict": self.verdict,
            "certified": self.certified,
            "alpha": self.alpha,
            "min_transfer_ratio": self.min_transfer_ratio,
            "reason": self.reason,
        }


def _evaluate_single_harness_arm(
    arm: HarnessEvalArm,
    *,
    is_primary: bool,
    alpha: float,
    min_positive_delta: float,
) -> HarnessPairVerdict:
    task_ids = tuple(sorted(arm.base_scores.keys()))
    ref_vec = [float(arm.base_scores[tid]) for tid in task_ids]
    cand_vec = [float(arm.candidate_scores[tid]) for tid in task_ids]
    n = len(task_ids)
    base_mean = math.fsum(ref_vec) / n

    non_finite_cand = sum(1 for v in cand_vec if not math.isfinite(v))

    if non_finite_cand == 0 and is_binary_outcomes(ref_vec, cand_vec):
        cand_mean: float | None = math.fsum(cand_vec) / n
        raw_delta: float | None = cand_mean - base_mean
        delta: float | None = raw_delta if arm.higher_is_better else -raw_delta
        both_hit, ref_only, cand_only, both_miss = paired_counts(ref_vec, cand_vec)
        if arm.higher_is_better:
            gains, losses = cand_only, ref_only
            ci_lo, ci_hi = paired_delta_ci(
                both_hit=both_hit,
                ref_only=ref_only,
                cand_only=cand_only,
                both_miss=both_miss,
                alpha=alpha,
            )
        else:
            gains, losses = ref_only, cand_only
            raw_lo, raw_hi = paired_delta_ci(
                both_hit=both_hit,
                ref_only=ref_only,
                cand_only=cand_only,
                both_miss=both_miss,
                alpha=alpha,
            )
            ci_lo, ci_hi = -raw_hi, -raw_lo

        p_reg, p_two = mcnemar_exact(gains=gains, losses=losses)
        p_imp, _ = mcnemar_exact(gains=losses, losses=gains)
        boot_lo, boot_hi = paired_bootstrap_ci(
            ref_vec, cand_vec, higher_is_better=arm.higher_is_better, alpha=alpha
        )
        sig_reg = significant_regression(better=gains, worse=losses, alpha=alpha)
        sig_imp = significant_improvement(better=gains, worse=losses, alpha=alpha)
        ci_95: tuple[float, float] | None = (ci_lo, ci_hi)
        stats: dict[str, Any] = {
            "n": n,
            "both_hit": both_hit,
            "ref_only": ref_only,
            "cand_only": cand_only,
            "both_miss": both_miss,
            "gains": gains,
            "losses": losses,
            "discordant": gains + losses,
            "p_improvement": p_imp,
            "p_regression": p_reg,
            "p_two_sided": p_two,
            "delta_ci": [ci_lo, ci_hi],
            "bootstrap_ci": (
                [boot_lo, boot_hi] if boot_lo is not None and boot_hi is not None else None
            ),
            "alpha": alpha,
        }
        test_kind: Literal["mcnemar", "wilcoxon"] = "mcnemar"
    else:
        cont = continuous_paired_test(
            ref_vec,
            cand_vec,
            higher_is_better=arm.higher_is_better,
            alpha=alpha,
        )
        wilc = cont["wilcoxon"]
        p_reg = float(wilc["p_regression"])
        p_imp = float(wilc["p_improvement"])
        p_two = float(wilc["p_two_sided"])
        raw_boot = cont.get("bootstrap_ci")
        if (
            isinstance(raw_boot, (list, tuple))
            and len(raw_boot) == 2
            and raw_boot[0] is not None
            and raw_boot[1] is not None
        ):
            ci_95 = (float(raw_boot[0]), float(raw_boot[1]))
        else:
            ci_95 = None

        if non_finite_cand > 0:
            cand_mean = None
            raw_delta = None
            delta = None
            sig_reg = True
            sig_imp = False
        else:
            cand_mean = math.fsum(cand_vec) / n
            raw_delta = cand_mean - base_mean
            delta = raw_delta if arm.higher_is_better else -raw_delta
            sig_reg = continuous_significant_regression(cont, alpha=alpha)
            sig_imp = continuous_significant_improvement(cont, alpha=alpha)

        stats = dict(cont)
        test_kind = "wilcoxon"

    positive_non_regressing = (
        non_finite_cand == 0
        and not sig_reg
        and delta is not None
        and delta > min_positive_delta + _EPS
    )

    return HarnessPairVerdict(
        harness_name=arm.harness_name,
        is_primary=is_primary,
        higher_is_better=arm.higher_is_better,
        n_tasks=n,
        task_ids=task_ids,
        base_mean=base_mean,
        candidate_mean=cand_mean,
        delta=delta,
        raw_delta=raw_delta,
        p_improvement=p_imp,
        p_regression=p_reg,
        p_two_sided=p_two,
        ci_95=ci_95,
        test_kind=test_kind,
        significant_improvement=sig_imp,
        significant_regression=sig_reg,
        positive_non_regressing=positive_non_regressing,
        non_finite_candidate=non_finite_cand,
        statistics=stats,
    )


def evaluate_multi_harness_generalization(
    arms: Sequence[HarnessEvalArm] | Mapping[str, HarnessEvalArm],
    *,
    base_model: str = "base",
    candidate_model: str = "candidate",
    primary_harness: str | None = None,
    alpha: float = ALPHA,
    min_positive_delta: float = 0.0,
    min_transfer_ratio: float = 0.25,
    max_regression_tolerance: float = 0.0,
    require_significant_secondary: bool = False,
) -> MultiHarnessReport:
    """Evaluate ``(base_model, candidate_model)`` across ``>= 2`` distinct agent harnesses.

    Computes exact paired statistics per harness via :mod:`actuator.eval.stats`,
    measures worst-harness regression and ``transfer_ratio = min_other_harness_delta /
    primary_harness_delta``, and refuses to certify ``"harness_independent_gain"``
    unless at least two harnesses improve without regressing any harness.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not math.isfinite(min_positive_delta) or min_positive_delta < 0.0:
        raise ValueError("min_positive_delta must be finite and non-negative")
    if not math.isfinite(min_transfer_ratio) or min_transfer_ratio < 0.0:
        raise ValueError("min_transfer_ratio must be finite and non-negative")
    if not math.isfinite(max_regression_tolerance) or max_regression_tolerance < 0.0:
        raise ValueError("max_regression_tolerance must be finite and non-negative")

    arm_list: list[HarnessEvalArm] = (
        list(arms.values()) if isinstance(arms, Mapping) else list(arms)
    )
    if len(arm_list) < 2:
        raise ValueError(
            f"Multi-harness generalization evaluation requires >= 2 distinct harnesses, "
            f"got {len(arm_list)}"
        )

    seen_names: set[str] = set()
    for arm in arm_list:
        if not isinstance(arm, HarnessEvalArm):
            raise TypeError(f"Expected HarnessEvalArm, got {type(arm).__name__}")
        if arm.harness_name in seen_names:
            raise ValueError(
                f"Duplicate harness_name in multi-harness evaluation: {arm.harness_name!r}"
            )
        seen_names.add(arm.harness_name)

    marked_primary = [arm.harness_name for arm in arm_list if arm.is_primary]
    if primary_harness is not None:
        resolved_primary = str(primary_harness).strip()
        if resolved_primary not in seen_names:
            raise ValueError(
                f"primary_harness {resolved_primary!r} not found in arms {sorted(seen_names)}"
            )
    elif len(marked_primary) > 1:
        raise ValueError(
            f"At most one HarnessEvalArm may set is_primary=True, got {marked_primary}"
        )
    elif len(marked_primary) == 1:
        resolved_primary = marked_primary[0]
    else:
        resolved_primary = arm_list[0].harness_name

    per_harness: dict[str, HarnessPairVerdict] = {}
    for arm in arm_list:
        per_harness[arm.harness_name] = _evaluate_single_harness_arm(
            arm,
            is_primary=(arm.harness_name == resolved_primary),
            alpha=alpha,
            min_positive_delta=min_positive_delta,
        )

    harness_names = tuple(arm.harness_name for arm in arm_list)
    primary_verdict = per_harness[resolved_primary]
    other_verdicts = [v for name, v in per_harness.items() if name != resolved_primary]

    primary_delta = primary_verdict.delta

    def _sort_delta(v: HarnessPairVerdict) -> float:
        return -math.inf if v.delta is None else v.delta

    worst_other = min(other_verdicts, key=_sort_delta)
    min_other_delta = worst_other.delta

    worst_overall = min(per_harness.values(), key=_sort_delta)
    worst_harness_name = worst_overall.harness_name
    worst_harness_delta = worst_overall.delta

    if (
        primary_delta is not None
        and primary_delta > _EPS
        and min_other_delta is not None
    ):
        transfer_ratio: float | None = min_other_delta / primary_delta
    else:
        transfer_ratio = None

    improving = tuple(
        name
        for name, v in per_harness.items()
        if v.significant_improvement or v.positive_non_regressing
    )
    sig_improving = tuple(
        name for name, v in per_harness.items() if v.significant_improvement
    )
    regressing = tuple(
        name
        for name, v in per_harness.items()
        if v.significant_regression or v.non_finite_candidate > 0
    )
    tolerance_breached = tuple(
        name
        for name, v in per_harness.items()
        if v.delta is None or v.delta < -max_regression_tolerance - _EPS
    )

    # Anti-overfitting decision rule:
    # 1. Any statistically significant regression or non-finite output blocks certification.
    #    If another harness improved while one regressed, classify as harness_bound_overfit.
    # 2. Certification requires >= 2 improving harnesses (and >= 2 statistically significant
    #    when require_significant_secondary=True), zero regressing harnesses, no harness
    #    breaching max_regression_tolerance, and transfer_ratio >= min_transfer_ratio when
    #    the primary harness improved.
    verdict: MultiHarnessVerdictKind
    certified = False
    reason: str

    if regressing:
        if improving:
            verdict = VERDICT_HARNESS_BOUND_OVERFIT
            reason = (
                f"harness-bound overfit: candidate improved on {list(improving)} "
                f"but significantly regressed on {list(regressing)}"
            )
        else:
            verdict = VERDICT_REGRESSED
            reason = (
                f"candidate significantly regressed on harness(es) {list(regressing)} "
                f"with zero improving harnesses"
            )
    elif len(improving) >= 2:
        secondary_sig_ok = (not require_significant_secondary) or (len(sig_improving) >= 2)
        transfer_ok = (transfer_ratio is None) or (
            transfer_ratio >= min_transfer_ratio - _EPS
        )
        tolerance_ok = len(tolerance_breached) == 0

        if secondary_sig_ok and transfer_ok and tolerance_ok:
            verdict = VERDICT_HARNESS_INDEPENDENT_GAIN
            certified = True
            ratio_str = "n/a" if transfer_ratio is None else f"{transfer_ratio:.3f}"
            reason = (
                f"certified harness-independent gain across {len(improving)}/{len(harness_names)} "
                f"harnesses ({list(improving)}), zero regressions, transfer_ratio={ratio_str}"
            )
        elif not transfer_ok:
            verdict = VERDICT_HARNESS_BOUND_OVERFIT
            reason = (
                f"harness-bound overfit: transfer_ratio={transfer_ratio:.3f} < "
                f"min_transfer_ratio={min_transfer_ratio:.3f} "
                f"(primary={resolved_primary} delta={primary_delta:+.4f}, "
                f"worst_other={worst_other.harness_name} delta={min_other_delta:+.4f})"
            )
        elif not tolerance_ok:
            verdict = VERDICT_HARNESS_BOUND_OVERFIT
            reason = (
                f"harness-bound overfit: harness(es) {list(tolerance_breached)} dropped beyond "
                f"max_regression_tolerance={max_regression_tolerance:.4f}"
            )
        else:
            verdict = VERDICT_HARNESS_BOUND_OVERFIT
            reason = (
                f"harness-bound overfit: require_significant_secondary=True requires >= 2 "
                f"statistically significant harnesses, got {list(sig_improving)}"
            )
    elif len(improving) == 1:
        verdict = VERDICT_HARNESS_BOUND_OVERFIT
        stalled = [name for name in harness_names if name not in improving]
        reason = (
            f"harness-bound overfit: gains appeared on only 1 harness ({improving[0]!r}) "
            f"while stalling or regressing on {stalled} "
            f"(worst={worst_harness_name!r}, delta={worst_harness_delta})"
        )
    elif tolerance_breached:
        verdict = VERDICT_REGRESSED
        reason = (
            f"candidate dropped beyond max_regression_tolerance={max_regression_tolerance:.4f} "
            f"on {list(tolerance_breached)} with zero improving harnesses"
        )
    else:
        verdict = VERDICT_NO_GAIN
        reason = (
            f"no positive improvement detected across harnesses {list(harness_names)}"
        )

    return MultiHarnessReport(
        base_model=str(base_model),
        candidate_model=str(candidate_model),
        primary_harness=resolved_primary,
        harness_names=harness_names,
        per_harness=per_harness,
        primary_delta=primary_delta,
        min_other_harness_delta=min_other_delta,
        worst_harness_name=worst_harness_name,
        worst_harness_delta=worst_harness_delta,
        transfer_ratio=transfer_ratio,
        improving_harnesses=improving,
        significant_improving_harnesses=sig_improving,
        regressing_harnesses=regressing,
        verdict=verdict,
        certified=certified,
        alpha=alpha,
        min_transfer_ratio=min_transfer_ratio,
        reason=reason,
    )

"""Alternating harness-and-weight co-optimization scheduler for Actuator.

Adapted from WHALE (which used RSFT + Meta-Harness on training-signal
patience); Actuator adapts the interleaved schedule to pluggable harness
refinement (``gepa`` or online ``skillopt``) + GRPO/adapter weight training.

Enforces strict 3-way split hygiene:

- ``train_ids`` drives weight training, reflection rollouts, and patience signals.
- ``dev_ids`` drives harness candidate selection and promotion gates only
  (never used for patience stopping).
- ``test_ids`` remains untouched throughout optimization and is evaluated
  **exactly once** at the end across frozen arms (``test_reads == 1``) for
  honest path attribution and 2x2 interaction analysis.

Pure stdlib plus lightweight pure-Python Actuator contracts/stats (zero heavy
ML imports at module import time).
"""

from __future__ import annotations

import inspect
import json
import math
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from actuator.errors import ActuatorRefusal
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
from actuator.harness.contracts import (
    HarnessPatchArtifact,
    HarnessSurface,
    QualifiedTaskSplit,
    StageRunnerProtocol,
    empty_split_refusal,
)
from actuator.harness.refine import BudgetExhaustedError, BudgetLedger

if TYPE_CHECKING:
    from actuator.harness.blocks import CooptBlocksConfig

__all__ = [
    "ARM_BASELINE",
    "ARM_BASE_HARNESS_TRAINED_ADAPTER",
    "ARM_CO_OPTIMIZED",
    "ARM_HARNESS_REFINED",
    "ARM_MATCHED_BUDGET_WEIGHTS",
    "ARM_WEIGHT_TRAINED",
    "CooptArmMetrics",
    "CooptConfig",
    "CooptInteractionAttribution",
    "CooptPhaseRecord",
    "CooptReport",
    "FrozenArmSpec",
    "WeightPromotionDecision",
    "assert_three_way_split_hygiene",
    "compute_interaction_attribution",
    "coopt_plan",
    "promote_weight_step",
    "run_alternating_coopt",
]

ARM_BASELINE = "Baseline"
ARM_HARNESS_REFINED = "Harness-Refined"
ARM_WEIGHT_TRAINED = "Weight-Trained"
ARM_CO_OPTIMIZED = "Co-Optimized"
ARM_BASE_HARNESS_TRAINED_ADAPTER = "Base-Harness+Trained-Adapter"
ARM_MATCHED_BUDGET_WEIGHTS = "Matched-Budget-Weights-Only"

# Explicit training-only metric keys permitted for patience tracking (NEVER dev or test!).
_POSITIVE_TRAIN_SIGNAL_KEYS: tuple[str, ...] = (
    "train_signal",
    "train_reward",
    "train_avg_at_k",
    "train_score",
)


@dataclass(frozen=True)
class CooptConfig:
    """Configuration for adapted-WHALE alternating harness and weight co-optimization."""

    schedule: Literal["alternating"] = "alternating"
    max_cycles: int = 2
    harness_engine: Literal["gepa", "skillopt"] = "gepa"
    patience: int = 2
    weight_steps_per_cycle: int = 50
    run_interaction_arm: bool = True
    run_matched_budget_arm: bool = False
    min_train_improvement: float = 1e-4
    alpha: float = ALPHA
    blocks: CooptBlocksConfig | None = None
    gate_weight_promotion: bool = False
    weight_promotion_noise_floor: float = 0.0
    weight_promotion_require_improvement: bool = False

    def __post_init__(self) -> None:
        if self.schedule != "alternating":
            raise ValueError(f"unsupported co-optimization schedule: {self.schedule!r}")
        if self.max_cycles < 1:
            raise ValueError("max_cycles must be >= 1")
        if self.patience < 1:
            raise ValueError("patience must be >= 1")
        if self.weight_steps_per_cycle < 1:
            raise ValueError("weight_steps_per_cycle must be >= 1")
        if self.min_train_improvement < 0.0:
            raise ValueError("min_train_improvement must be non-negative")
        if not math.isfinite(self.weight_promotion_noise_floor) or self.weight_promotion_noise_floor < 0.0:
            raise ValueError("weight_promotion_noise_floor must be finite and non-negative")


@dataclass(frozen=True)
class WeightPromotionDecision:
    """Paired dev/confirmation promotion decision for one co-optimization weight step."""

    promoted: bool
    rolled_back: bool
    champion_score: float
    candidate_score: float
    delta: float
    p_regression: float
    p_improvement: float
    bootstrap_ci: tuple[float, float] | None
    test_kind: Literal["mcnemar", "wilcoxon"]
    statistics: dict[str, Any]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "rolled_back": self.rolled_back,
            "champion_score": round(self.champion_score, 4),
            "candidate_score": round(self.candidate_score, 4),
            "delta": round(self.delta, 4),
            "p_regression": round(self.p_regression, 6),
            "p_improvement": round(self.p_improvement, 6),
            "bootstrap_ci": (
                [round(self.bootstrap_ci[0], 4), round(self.bootstrap_ci[1], 4)]
                if self.bootstrap_ci is not None
                else None
            ),
            "test_kind": self.test_kind,
            "statistics": dict(self.statistics),
            "reason": self.reason,
        }


def promote_weight_step(
    *,
    champion_dev_scores: Mapping[str, float],
    candidate_dev_scores: Mapping[str, float],
    split: QualifiedTaskSplit,
    alpha: float = ALPHA,
    noise_floor: float = 0.0,
    require_improvement: bool = False,
) -> WeightPromotionDecision:
    """Evaluate a weight-step candidate against the current champion on ``split.dev_ids`` only.

    Reuses :mod:`actuator.eval.stats` directly (exact McNemar for binary 0/1 outcomes,
    paired Wilcoxon signed-rank + seeded paired bootstrap CI for continuous scores) with
    zero duplicate statistics code. Rolls back to champion on non-finite scores,
    statistically significant regression, or mean drop exceeding ``noise_floor``.
    """
    dev_ids = tuple(split.dev_ids)
    if not dev_ids:
        raise ValueError("promote_weight_step requires non-empty split.dev_ids")
    dev_set = set(dev_ids)
    test_set = set(split.test_ids)
    champ_keys = set(champion_dev_scores.keys())
    cand_keys = set(candidate_dev_scores.keys())
    leaked_test = (champ_keys | cand_keys) & test_set
    if leaked_test:
        raise ValueError(
            f"test split task IDs must never enter promote_weight_step: {sorted(leaked_test)[:5]}"
        )
    for label, keys in (("champion_dev_scores", champ_keys), ("candidate_dev_scores", cand_keys)):
        extra = keys - dev_set
        if extra:
            raise ValueError(
                f"{label} contains task IDs outside split.dev_ids: {sorted(extra)[:5]}"
            )

    compared = [tid for tid in dev_ids if tid in champ_keys and tid in cand_keys]
    if not compared:
        return WeightPromotionDecision(
            promoted=False,
            rolled_back=True,
            champion_score=0.0,
            candidate_score=0.0,
            delta=0.0,
            p_regression=1.0,
            p_improvement=1.0,
            bootstrap_ci=None,
            test_kind="wilcoxon",
            statistics={"n_dev_compared": 0},
            reason="rolled back to champion: no shared dev tasks were scored for both arms",
        )

    ref_vec = [float(champion_dev_scores[tid]) for tid in compared]
    cand_vec = [float(candidate_dev_scores[tid]) for tid in compared]
    champ_mean = math.fsum(ref_vec) / len(ref_vec)
    eff_noise = max(0.0, float(noise_floor))

    if any(not math.isfinite(v) for v in cand_vec):
        return WeightPromotionDecision(
            promoted=False,
            rolled_back=True,
            champion_score=champ_mean,
            candidate_score=0.0,
            delta=0.0,
            p_regression=0.0,
            p_improvement=1.0,
            bootstrap_ci=None,
            test_kind="wilcoxon",
            statistics={"n_dev_compared": len(compared), "non_finite_candidate": True},
            reason="rolled back to champion: candidate produced non-finite dev scores",
        )

    cand_mean = math.fsum(cand_vec) / len(cand_vec)
    delta = cand_mean - champ_mean

    if is_binary_outcomes(ref_vec, cand_vec):
        both_hit, losses, gains, both_miss = paired_counts(ref_vec, cand_vec)
        p_reg, p_two = mcnemar_exact(gains=gains, losses=losses)
        p_imp, _ = mcnemar_exact(gains=losses, losses=gains)
        ci_lo, ci_hi = paired_delta_ci(
            both_hit=both_hit,
            ref_only=losses,
            cand_only=gains,
            both_miss=both_miss,
            alpha=alpha,
        )
        boot_lo, boot_hi = paired_bootstrap_ci(ref_vec, cand_vec, higher_is_better=True, alpha=alpha)
        boot_ci = (boot_lo, boot_hi) if (boot_lo is not None and boot_hi is not None) else (ci_lo, ci_hi)
        sig_reg = significant_regression(better=gains, worse=losses, alpha=alpha)
        sig_imp = significant_improvement(better=gains, worse=losses, alpha=alpha)
        stats: dict[str, Any] = {
            "n_dev_compared": len(compared),
            "gains": gains,
            "losses": losses,
            "discordant": gains + losses,
            "p_regression": p_reg,
            "p_improvement": p_imp,
            "p_two_sided": p_two,
            "delta_ci": [ci_lo, ci_hi],
            "bootstrap_ci": [boot_ci[0], boot_ci[1]],
            "alpha": alpha,
        }
        test_kind: Literal["mcnemar", "wilcoxon"] = "mcnemar"
    else:
        cont = continuous_paired_test(ref_vec, cand_vec, higher_is_better=True, alpha=alpha)
        wilc = cont["wilcoxon"]
        p_reg = float(wilc["p_regression"])
        p_imp = float(wilc["p_improvement"])
        raw_ci = cont.get("bootstrap_ci")
        boot_ci = (
            (float(raw_ci[0]), float(raw_ci[1]))
            if isinstance(raw_ci, (list, tuple)) and len(raw_ci) == 2 and raw_ci[0] is not None
            else None
        )
        sig_reg = continuous_significant_regression(cont, alpha=alpha)
        sig_imp = continuous_significant_improvement(cont, alpha=alpha)
        stats = {**cont, "n_dev_compared": len(compared)}
        test_kind = "wilcoxon"

    if sig_reg:
        return WeightPromotionDecision(
            promoted=False,
            rolled_back=True,
            champion_score=champ_mean,
            candidate_score=cand_mean,
            delta=delta,
            p_regression=p_reg,
            p_improvement=p_imp,
            bootstrap_ci=boot_ci,
            test_kind=test_kind,
            statistics=stats,
            reason=(
                f"rolled back to champion: statistically significant dev regression "
                f"({champ_mean:.4f} -> {cand_mean:.4f}, delta={delta:+.4f}, "
                f"{test_kind} p_reg={p_reg:.4g} <= {alpha:g})"
            ),
        )

    if delta < -eff_noise - 1e-12:
        return WeightPromotionDecision(
            promoted=False,
            rolled_back=True,
            champion_score=champ_mean,
            candidate_score=cand_mean,
            delta=delta,
            p_regression=p_reg,
            p_improvement=p_imp,
            bootstrap_ci=boot_ci,
            test_kind=test_kind,
            statistics=stats,
            reason=(
                f"rolled back to champion: dev score dropped {champ_mean:.4f} -> {cand_mean:.4f} "
                f"(delta={delta:+.4f} < -noise_floor={-eff_noise:+.4f})"
            ),
        )

    if require_improvement and (delta <= max(1e-9, eff_noise) or not sig_imp):
        return WeightPromotionDecision(
            promoted=False,
            rolled_back=True,
            champion_score=champ_mean,
            candidate_score=cand_mean,
            delta=delta,
            p_regression=p_reg,
            p_improvement=p_imp,
            bootstrap_ci=boot_ci,
            test_kind=test_kind,
            statistics=stats,
            reason=(
                f"rolled back to champion: dev delta {delta:+.4f} did not achieve required "
                f"significant improvement ({test_kind} p_imp={p_imp:.4g}, noise_floor={eff_noise:.4f})"
            ),
        )

    return WeightPromotionDecision(
        promoted=True,
        rolled_back=False,
        champion_score=champ_mean,
        candidate_score=cand_mean,
        delta=delta,
        p_regression=p_reg,
        p_improvement=p_imp,
        bootstrap_ci=boot_ci,
        test_kind=test_kind,
        statistics=stats,
        reason=(
            f"promoted weight step: dev score {champ_mean:.4f} -> {cand_mean:.4f} "
            f"(delta={delta:+.4f}, {test_kind} p_reg={p_reg:.4g}, p_imp={p_imp:.4g})"
        ),
    )


@dataclass(frozen=True)
class FrozenArmSpec:
    """Frozen (model/adapter, harness patch) pair handed to the one-shot final test evaluator."""

    arm_name: str
    model_or_adapter: str
    harness_patch_dir: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "model_or_adapter": self.model_or_adapter,
            "harness_patch_dir": str(self.harness_patch_dir) if self.harness_patch_dir else None,
        }


@dataclass(frozen=True)
class CooptArmMetrics:
    """Evaluated untouched-``test`` metrics for one frozen co-optimization arm."""

    arm_name: str
    model_or_adapter: str
    harness_patch_dir: Path | None
    mean_avg_at_k: float
    per_task_scores: dict[str, float]
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "model_or_adapter": self.model_or_adapter,
            "harness_patch_dir": str(self.harness_patch_dir) if self.harness_patch_dir else None,
            "mean_avg_at_k": round(self.mean_avg_at_k, 4),
            "per_task_scores": {k: round(float(v), 4) for k, v in sorted(self.per_task_scores.items())},
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class CooptPhaseRecord:
    """Audit record for one executed harness-refinement, weight-training, ablation, or hygiene step."""

    cycle: int
    kind: Literal["harness_refine", "weight_step", "edg_ablation", "hygiene_audit"]
    train_signal: float | None
    promoted: bool
    artifact_path: Path | None
    rollouts_used: int = 0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle": self.cycle,
            "kind": self.kind,
            "train_signal": None if self.train_signal is None else round(self.train_signal, 4),
            "promoted": self.promoted,
            "artifact_path": str(self.artifact_path) if self.artifact_path else None,
            "rollouts_used": self.rollouts_used,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CooptInteractionAttribution:
    """Path attribution and 2x2 harness-vs-weight interaction decomposition on untouched ``test``."""

    baseline_score: float
    harness_refined_score: float
    weight_trained_score: float
    co_optimized_score: float
    base_harness_trained_adapter_score: float | None
    matched_budget_weights_score: float | None
    harness_path_delta: float
    weight_path_delta: float
    coopt_over_weight_trained_delta: float
    total_coopt_delta: float
    interaction_term: float | None
    synergy_over_best_single_lever: float | None
    harness_changed: bool | None = None
    model_changed: bool | None = None
    excluded_task_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "harness_changed": self.harness_changed,
            "model_changed": self.model_changed,
            "excluded_task_ids": list(self.excluded_task_ids),
            "baseline_score": round(self.baseline_score, 4),
            "harness_refined_score": round(self.harness_refined_score, 4),
            "weight_trained_score": round(self.weight_trained_score, 4),
            "co_optimized_score": round(self.co_optimized_score, 4),
            "base_harness_trained_adapter_score": (
                None
                if self.base_harness_trained_adapter_score is None
                else round(self.base_harness_trained_adapter_score, 4)
            ),
            "matched_budget_weights_score": (
                None
                if self.matched_budget_weights_score is None
                else round(self.matched_budget_weights_score, 4)
            ),
            "harness_path_delta": round(self.harness_path_delta, 4),
            "weight_path_delta": round(self.weight_path_delta, 4),
            "coopt_over_weight_trained_delta": round(self.coopt_over_weight_trained_delta, 4),
            "total_coopt_delta": round(self.total_coopt_delta, 4),
            "interaction_term": (
                None if self.interaction_term is None else round(self.interaction_term, 4)
            ),
            "synergy_over_best_single_lever": (
                None
                if self.synergy_over_best_single_lever is None
                else round(self.synergy_over_best_single_lever, 4)
            ),
        }


@dataclass(frozen=True)
class CooptReport:
    """Structured final report emitted after one-shot evaluation on untouched ``test``."""

    schedule: str
    cycles_completed: int
    stopped_reason: str
    arms: dict[str, CooptArmMetrics]
    phases: tuple[CooptPhaseRecord, ...]
    attribution: CooptInteractionAttribution
    paired_vs_baseline: dict[str, Any]
    coopt_beats_baseline: bool
    coopt_regressed_vs_baseline: bool
    adapter_path: Path | None
    harness_patch: HarnessPatchArtifact | None
    test_reads: int
    split_digests: dict[str, str] = field(default_factory=dict)
    harness_changed: bool = False
    model_changed: bool = False
    excluded_task_ids: tuple[str, ...] = ()
    matched_budget: dict[str, Any] | None = None
    blocks_summary: dict[str, Any] = field(default_factory=dict)
    token_accounting: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "harness_changed": self.harness_changed,
            "model_changed": self.model_changed,
            "excluded_task_ids": list(self.excluded_task_ids),
            "matched_budget": dict(self.matched_budget) if self.matched_budget else None,
            "blocks_summary": dict(self.blocks_summary),
            "token_accounting": dict(self.token_accounting) if self.token_accounting else None,
            "schedule": self.schedule,
            "cycles_completed": self.cycles_completed,
            "stopped_reason": self.stopped_reason,
            "arms": {name: arm.to_dict() for name, arm in self.arms.items()},
            "phases": [phase.to_dict() for phase in self.phases],
            "attribution": self.attribution.to_dict(),
            "paired_vs_baseline": dict(self.paired_vs_baseline),
            "coopt_beats_baseline": self.coopt_beats_baseline,
            "coopt_regressed_vs_baseline": self.coopt_regressed_vs_baseline,
            "adapter_path": str(self.adapter_path) if self.adapter_path else None,
            "harness_patch": self.harness_patch.to_dict() if self.harness_patch else None,
            "test_reads": self.test_reads,
            "split_digests": dict(self.split_digests),
        }


def _whole(raw: Any, default: int) -> int:
    try:
        return max(0, int(raw)) if raw is not None and not isinstance(raw, bool) else default
    except (TypeError, ValueError):
        return default


def coopt_plan(
    config: Mapping[str, Any], recipe: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """What a ``coopt`` pipeline step (its ``config`` and its weight-training ``recipe``) trains at
    most, read with the defaults the pipeline runs it with: ``weight_steps``, its weight legs'
    optimizer steps (``cycles`` x ``weight_steps_per_cycle``); ``matched_arm``, whether it also
    trains the model alone on the same rollout budget (``run_matched_budget_arm``); and
    ``matched_steps_max``, an estimate of that arm's steps at most: the legs' own, plus the
    harness legs' rollout caps (``harness_rollouts_max``, ``harness_rollout_budget_per_cycle``
    per cycle) at ``num_generations`` rollouts a step, the rate the pipeline counts a weight leg
    at when it reports none (:func:`run_alternating_coopt` converts at the legs' measured
    rate). Patience or a spent budget can end either sooner."""
    cycles = _whole(config.get("cycles", config.get("max_cycles")), 2)
    per_cycle = _whole(config.get("weight_steps_per_cycle"), 50)
    weight_steps = cycles * per_cycle
    matched = config.get("run_matched_budget_arm") is True
    plan: dict[str, Any] = {
        "weight_steps": weight_steps,
        "matched_arm": matched,
        "matched_steps_max": 0,
        "harness_rollouts_max": 0,
    }
    if not matched:
        return plan
    budget = _whole(
        config.get(
            "harness_rollout_budget_per_cycle",
            config.get("rollout_budget", config.get("max_rollout_calls")),
        ),
        80,
    )
    trainer_args = (recipe or {}).get("trainer_args")
    raw_gens = (trainer_args or {}).get("num_generations") if isinstance(trainer_args, Mapping) else None
    gens = max(1, _whole(raw_gens or config.get("num_generations"), 4))
    harness_rollouts = cycles * budget
    plan["harness_rollouts_max"] = harness_rollouts
    plan["matched_steps_max"] = weight_steps + math.ceil(harness_rollouts / gens)
    return plan


def assert_three_way_split_hygiene(split: QualifiedTaskSplit) -> None:
    """Refuse loudly unless ``train`` / ``dev`` / untouched ``test`` are non-empty and disjoint."""
    if not split.train_ids:
        raise empty_split_refusal(split, what="co-optimization", missing="train_ids")
    if not split.dev_ids:
        raise empty_split_refusal(split, what="co-optimization", missing="dev_ids")
    if not split.test_ids:
        raise ValueError("co-optimization requires non-empty untouched split.test_ids")
    if split.test_reads != 0:
        raise ValueError(
            f"untouched test split hygiene violated: expected split.test_reads == 0, "
            f"got {split.test_reads}"
        )

    train_set = set(split.train_ids)
    dev_set = set(split.dev_ids)
    test_set = set(split.test_ids)

    overlap_train_test = sorted(train_set & test_set)
    if overlap_train_test:
        raise ValueError(
            f"split hygiene violation: train_ids overlaps test_ids ({overlap_train_test[:5]})"
        )
    overlap_dev_test = sorted(dev_set & test_set)
    if overlap_dev_test:
        raise ValueError(
            f"split hygiene violation: dev_ids overlaps test_ids ({overlap_dev_test[:5]})"
        )
    overlap_train_dev = sorted(train_set & dev_set)
    if overlap_train_dev:
        raise ValueError(
            f"split hygiene violation: train_ids overlaps dev_ids ({overlap_train_dev[:5]})"
        )


def _extract_train_signal(metrics: Mapping[str, Any] | None) -> float | None:
    """Extract a scalar optimization signal strictly from training metrics (never dev or test)."""
    if not isinstance(metrics, Mapping):
        return None
    for key in _POSITIVE_TRAIN_SIGNAL_KEYS:
        raw = metrics.get(key)
        if raw is not None:
            val = float(raw)
            if math.isfinite(val):
                return val
    loss = metrics.get("train_loss")
    if loss is not None:
        val = float(loss)
        if math.isfinite(val):
            return -val
    return None


def compute_interaction_attribution(
    arms: Mapping[str, CooptArmMetrics],
    *,
    harness_changed: bool | None = None,
    model_changed: bool | None = None,
    excluded_task_ids: Sequence[str] = (),
) -> CooptInteractionAttribution:
    """Compute sequential path attribution and 2x2 harness-vs-weight interaction term.

    ``harness_changed`` / ``model_changed`` record whether co-optimization kept any harness
    change / any trained adapter (an arm named for a change that was not kept is the
    baseline's harness or model, and its score says nothing about a change)."""
    baseline = arms[ARM_BASELINE].mean_avg_at_k
    harness_refined = arms[ARM_HARNESS_REFINED].mean_avg_at_k
    weight_trained = arms[ARM_WEIGHT_TRAINED].mean_avg_at_k
    co_optimized = arms[ARM_CO_OPTIMIZED].mean_avg_at_k

    base_harness_trained = (
        arms[ARM_BASE_HARNESS_TRAINED_ADAPTER].mean_avg_at_k
        if ARM_BASE_HARNESS_TRAINED_ADAPTER in arms
        else None
    )
    matched_budget_weights = (
        arms[ARM_MATCHED_BUDGET_WEIGHTS].mean_avg_at_k
        if ARM_MATCHED_BUDGET_WEIGHTS in arms
        else None
    )

    harness_path_delta = harness_refined - baseline
    weight_path_delta = co_optimized - harness_refined
    coopt_over_weight_trained_delta = co_optimized - weight_trained
    total_coopt_delta = co_optimized - baseline

    # 2x2 interaction: (S_coopt - S_harness_only) - (S_weights_only - S_baseline)
    interaction_term: float | None = None
    if base_harness_trained is not None:
        interaction_term = (co_optimized - harness_refined) - (base_harness_trained - baseline)

    # Synergy is claimed only against weights-only training given the same rollout budget
    # (plan: Co-Optimized must beat max(Harness-Refined, matched-budget weights-only)). The
    # base-harness arm reuses co-opt's own weights, trained on fewer rollouts, so comparing
    # against it would tilt the claim toward co-optimization: without the matched arm, no
    # synergy figure is reported.
    synergy_over_best_single_lever: float | None = None
    if matched_budget_weights is not None:
        synergy_over_best_single_lever = co_optimized - max(harness_refined, matched_budget_weights)

    return CooptInteractionAttribution(
        baseline_score=baseline,
        harness_refined_score=harness_refined,
        weight_trained_score=weight_trained,
        co_optimized_score=co_optimized,
        base_harness_trained_adapter_score=base_harness_trained,
        matched_budget_weights_score=matched_budget_weights,
        harness_path_delta=harness_path_delta,
        weight_path_delta=weight_path_delta,
        coopt_over_weight_trained_delta=coopt_over_weight_trained_delta,
        total_coopt_delta=total_coopt_delta,
        interaction_term=interaction_term,
        synergy_over_best_single_lever=synergy_over_best_single_lever,
        harness_changed=harness_changed,
        model_changed=model_changed,
        excluded_task_ids=tuple(excluded_task_ids),
    )


def _normalize_arm_metrics(
    spec: FrozenArmSpec,
    raw_value: CooptArmMetrics | Mapping[str, Any],
    test_ids: tuple[str, ...],
) -> CooptArmMetrics:
    expected_set = set(test_ids)
    if isinstance(raw_value, CooptArmMetrics):
        per_task = {str(k): float(v) for k, v in raw_value.per_task_scores.items()}
        extra = dict(raw_value.extra)
    elif isinstance(raw_value, Mapping):
        if "per_task_scores" in raw_value and isinstance(raw_value["per_task_scores"], Mapping):
            per_task = {str(k): float(v) for k, v in raw_value["per_task_scores"].items()}
            extra = {
                k: v
                for k, v in raw_value.items()
                if k not in ("per_task_scores", "mean_avg_at_k")
            }
        else:
            per_task = {str(k): float(v) for k, v in raw_value.items()}
            extra = {}
    else:
        raise TypeError(
            f"final_test_evaluator returned unsupported value for arm {spec.arm_name!r}: "
            f"{type(raw_value).__name__}"
        )

    # A held-back task absent from an arm's scores had no attempt scored there (every attempt
    # failed on this computer); it is left out of every arm's comparison, never a 0.
    unexpected = sorted(set(per_task.keys()) - expected_set)
    if unexpected:
        raise ValueError(
            f"arm {spec.arm_name!r} per_task_scores hold tasks outside split.test_ids "
            f"({unexpected[:5]})"
        )
    scores = [per_task[tid] for tid in test_ids if tid in per_task]
    if any(not math.isfinite(s) for s in scores):
        raise ValueError(f"arm {spec.arm_name!r} produced non-finite test scores")
    mean_score = math.fsum(scores) / len(scores) if scores else math.nan
    return CooptArmMetrics(
        arm_name=spec.arm_name,
        model_or_adapter=spec.model_or_adapter,
        harness_patch_dir=spec.harness_patch_dir,
        mean_avg_at_k=mean_score,
        per_task_scores=per_task,
        extra=extra,
    )


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _is_actuator_patch_manifest(path: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(raw, Mapping) and "patch_id" in raw and "base_surface_sha256" in raw


def _assert_patch_dir_clean(patch_dir: Path | None, split: QualifiedTaskSplit) -> None:
    """Unconditionally check active harness patch tree for grader verdict leaks."""
    if patch_dir is None:
        return
    p = Path(patch_dir)
    if not p.is_dir():
        return
    from actuator.harness.blocks.coevo_router import (
        assert_no_grader_verdicts,
        ignored_actuator_manifest_files,
    )

    ignore_root = ignored_actuator_manifest_files(p)
    assert_no_grader_verdicts(p, split=split, ignore_root_files=ignore_root)


def _read_allowlisted_files_from_dir(root_dir: Path, surface: HarnessSurface) -> dict[str, str]:
    from actuator.harness.refine import _TEXT_SUFFIXES

    root = Path(root_dir).resolve()
    texts: dict[str, str] = {}
    for entry in surface.allowlisted_paths:
        norm = str(entry).replace("\\", "/").lstrip("./").rstrip("/")
        target = root / norm
        if target.is_file():
            texts[norm] = target.read_text(encoding="utf-8", errors="replace")
        elif target.is_dir():
            for child in sorted(target.rglob("*")):
                if child.is_file() and child.suffix.lower() in _TEXT_SUFFIXES:
                    rel = child.relative_to(root).as_posix()
                    texts[rel] = child.read_text(encoding="utf-8", errors="replace")
    return dict(sorted(texts.items()))


def _call_harness_refiner(
    harness_refiner: Callable[..., HarnessPatchArtifact],
    *,
    cycle: int,
    model_or_adapter: str,
    current_patch_dir: Path | None,
    split: QualifiedTaskSplit,
    engine: str,
    out_dir: Path,
    ledger: BudgetLedger | None,
    blocks: CooptBlocksConfig | None,
) -> HarnessPatchArtifact:
    kwargs: dict[str, Any] = {
        "cycle": cycle,
        "model_or_adapter": model_or_adapter,
        "current_patch_dir": current_patch_dir,
        "split": split,
        "engine": engine,
        "out_dir": out_dir,
        "ledger": ledger,
    }
    try:
        sig = inspect.signature(harness_refiner)
        params = sig.parameters
        if "blocks" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            kwargs["blocks"] = blocks
    except (TypeError, ValueError):
        pass
    return harness_refiner(**kwargs)


def run_alternating_coopt(
    *,
    config: CooptConfig,
    base_model: str,
    split: QualifiedTaskSplit,
    stage_runner: StageRunnerProtocol,
    harness_refiner: Callable[..., HarnessPatchArtifact],
    final_test_evaluator: Callable[
        [Sequence[FrozenArmSpec], tuple[str, ...]],
        Mapping[str, CooptArmMetrics | Mapping[str, Any]],
    ],
    out_dir: Path,
    initial_harness_patch_dir: Path | None = None,
    ledger: BudgetLedger | None = None,
    weight_dev_evaluator: Callable[[str, Path | None, tuple[str, ...]], Mapping[str, float]] | None = None,
    train_trace_collector: Callable[..., Sequence[Any]] | None = None,
    edg_surface: HarnessSurface | None = None,
    edg_dev_evaluator: Callable[[Mapping[str, str], tuple[str, ...]], float | Mapping[str, float]] | None = None,
) -> CooptReport:
    """Execute adapted-WHALE alternating ``harness_refine <-> weight_step`` co-optimization.

    1. Refuses loudly on any 3-way split-hygiene violation before spending compute.
    2. Unconditionally checks active harness patch trees with
       :func:`~actuator.harness.blocks.coevo_router.assert_no_grader_verdicts`
       before every refinement cycle so grader verdicts can never leak.
    3. Alternates bounded ``harness_refine`` and ``weight_step`` (optionally
       routed by CoEvo-RSI failure attribution, gated against champion rollback
       via :func:`promote_weight_step`, and followed by HarnessMM EDG minimal
       scaffolding ablation when enabled).
    4. Invokes ``final_test_evaluator`` **exactly once** on ``split.test_ids``
       across all frozen arms, records ``test_reads = 1``, computes path
       attribution and the 2x2 interaction term, writes ``coopt_report.json``,
       and returns :class:`CooptReport`.
    """
    from actuator.harness.blocks.edg_adapter import CompleteTaskTokenAccount

    assert_three_way_split_hygiene(split)
    if not str(base_model).strip():
        raise ValueError("base_model must be non-empty")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    blocks = config.blocks
    token_account = CompleteTaskTokenAccount()

    current_model = str(base_model)
    initial_patch_path: Path | None = (
        Path(initial_harness_patch_dir) if initial_harness_patch_dir is not None else None
    )
    current_patch_dir: Path | None = initial_patch_path
    latest_patch: HarnessPatchArtifact | None = None
    first_harness_patch_dir: Path | None = None
    first_weight_adapter: str | None = None
    first_weight_harness_dir: Path | None = current_patch_dir

    phases: list[CooptPhaseRecord] = []
    best_train_signal: float | None = None
    no_improve_streak = 0
    cycles_completed = 0
    total_weight_steps_run = 0
    stopped_reason = f"max_cycles_reached ({config.max_cycles})"

    prior_harness_delta = 0.0
    prior_weight_delta = 0.0
    last_train_traces: list[Any] = []
    coevo_routing_history: list[dict[str, Any]] = []
    weight_promotion_history: list[dict[str, Any]] = []
    edg_ablation_history: list[dict[str, Any]] = []
    champion_dev_cache: dict[tuple[str, str | None], dict[str, float]] = {}

    def _get_champion_dev_scores() -> dict[str, float] | None:
        if weight_dev_evaluator is None:
            return None
        key = (
            current_model,
            str(current_patch_dir.resolve()) if current_patch_dir is not None else None,
        )
        if key not in champion_dev_cache:
            raw = weight_dev_evaluator(current_model, current_patch_dir, tuple(split.dev_ids))
            champion_dev_cache[key] = {str(k): float(v) for k, v in raw.items()}
        return champion_dev_cache[key]

    for cycle in range(1, config.max_cycles + 1):
        if ledger is not None and ledger.exhausted():
            stopped_reason = f"budget_exhausted ({ledger.exhaustion_reason()})"
            break

        # Unconditional grader-verdict leak guard before every cycle's reflection/refinement.
        _assert_patch_dir_clean(current_patch_dir, split)

        cycle_dir = out_path / f"cycle_{cycle:02d}"
        cycle_dir.mkdir(parents=True, exist_ok=True)

        # Optional CoEvo-RSI failure attribution routing (train-only traces).
        run_harness_leg = True
        run_weight_leg = True
        if blocks is not None and blocks.coevo.enabled:
            from actuator.harness.blocks.coevo_router import attribute_failure_batch

            traces_for_routing: Sequence[Any] = ()
            if train_trace_collector is not None:
                traces_for_routing = train_trace_collector(
                    cycle=cycle,
                    model_or_adapter=current_model,
                    current_patch_dir=current_patch_dir,
                    train_ids=split.train_ids,
                )
            elif last_train_traces:
                traces_for_routing = last_train_traces

            if traces_for_routing:
                attribution_res = attribute_failure_batch(
                    traces_for_routing,
                    split=split,
                    prior_harness_delta=prior_harness_delta,
                    prior_weight_delta=prior_weight_delta,
                    verifier_suspect_threshold=blocks.coevo.verifier_suspect_threshold,
                    delta_momentum=blocks.coevo.delta_momentum,
                )
                coevo_routing_history.append({"cycle": cycle, **attribution_res.to_dict()})
                if attribution_res.recommended_action == "hygiene_audit":
                    phases.append(
                        CooptPhaseRecord(
                            cycle=cycle,
                            kind="hygiene_audit",
                            train_signal=None,
                            promoted=False,
                            artifact_path=None,
                            rollouts_used=0,
                            reason=attribution_res.reason,
                        )
                    )
                    cycles_completed = cycle
                    stopped_reason = f"verifier_hygiene_quarantine ({attribution_res.reason})"
                    break
                if attribution_res.recommended_action == "weight_train":
                    run_harness_leg = False
                elif attribution_res.recommended_action == "harness_refine":
                    run_weight_leg = False

        # Stage A: Harness refinement (strictly train reflection + dev gate + Semantic Floor).
        if run_harness_leg:
            rollouts_before_harness = ledger.rollout_calls if ledger is not None else 0
            harness_out_dir = cycle_dir / "harness_refine"
            patch_artifact = _call_harness_refiner(
                harness_refiner,
                cycle=cycle,
                model_or_adapter=current_model,
                current_patch_dir=current_patch_dir,
                split=split,
                engine=config.harness_engine,
                out_dir=harness_out_dir,
                ledger=ledger,
                blocks=blocks,
            )
            rollouts_harness = (
                max(0, ledger.rollout_calls - rollouts_before_harness)
                if ledger is not None
                else 0
            )
            # Merge token accounting from EVERY harness leg (accepted AND rejected).
            merged_harness_tokens = False
            if patch_artifact.promoted:
                prior_harness_delta = float(
                    patch_artifact.dev_score_after - patch_artifact.dev_score_before
                )
                current_patch_dir = Path(patch_artifact.patch_dir)
                latest_patch = patch_artifact
                if first_harness_patch_dir is None:
                    first_harness_patch_dir = current_patch_dir
                manifest_path = current_patch_dir / "manifest.json"
                if manifest_path.is_file():
                    try:
                        m_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                        if isinstance(m_payload, Mapping) and isinstance(
                            m_payload.get("token_accounting"), Mapping
                        ):
                            token_account.merge(m_payload["token_accounting"])
                            merged_harness_tokens = True
                    except (OSError, ValueError):
                        pass
            if not merged_harness_tokens:
                tok_path = harness_out_dir / "token_accounting.json"
                if tok_path.is_file():
                    try:
                        t_payload = json.loads(tok_path.read_text(encoding="utf-8"))
                        if isinstance(t_payload, Mapping):
                            token_account.merge(t_payload)
                            merged_harness_tokens = True
                    except (OSError, ValueError):
                        pass
            if not merged_harness_tokens:
                inline_tok = getattr(patch_artifact, "token_accounting", None)
                if isinstance(inline_tok, Mapping):
                    token_account.merge(inline_tok)

            phases.append(
                CooptPhaseRecord(
                    cycle=cycle,
                    kind="harness_refine",
                    train_signal=None,
                    promoted=bool(patch_artifact.promoted),
                    artifact_path=Path(patch_artifact.patch_dir) if patch_artifact.promoted else None,
                    rollouts_used=rollouts_harness,
                    reason=patch_artifact.reason,
                )
            )

            if ledger is not None and ledger.exhausted():
                cycles_completed = cycle
                stopped_reason = f"budget_exhausted ({ledger.exhaustion_reason()})"
                break

        if not run_weight_leg:
            cycles_completed = cycle
            continue

        # Stage B: Bounded weight/adapter training on train_ids ONLY (never dev or test).
        weight_result = stage_runner.run_weight_step(
            step_id=f"cycle_{cycle:02d}_weight",
            model_or_adapter=current_model,
            train_task_ids=split.train_ids,
            harness_patch_dir=current_patch_dir,
            budget_steps=config.weight_steps_per_cycle,
            out_dir=cycle_dir / "weight_step",
        )
        total_weight_steps_run += config.weight_steps_per_cycle
        if isinstance(weight_result.get("token_accounting"), Mapping):
            token_account.merge(weight_result["token_accounting"])
        elif isinstance(weight_result.get("tokens_used"), int):
            token_account.record(weight_train=max(0, int(weight_result["tokens_used"])))
        if isinstance(weight_result.get("train_traces"), Sequence) and not isinstance(
            weight_result.get("train_traces"), (str, bytes)
        ):
            last_train_traces = list(weight_result["train_traces"])

        adapter_raw = weight_result.get("adapter_path")
        weight_promoted = False
        weight_reason = str(weight_result.get("reason") or "")

        if adapter_raw and weight_result.get("promoted") is not False:
            has_inline_dev = isinstance(weight_result.get("dev_scores"), Mapping) or (
                isinstance(weight_result.get("champion_dev_scores"), Mapping)
                and isinstance(weight_result.get("candidate_dev_scores"), Mapping)
            )
            must_gate = bool(
                config.gate_weight_promotion or weight_dev_evaluator is not None or has_inline_dev
            )
            if must_gate:
                champ_scores: Mapping[str, float] | None = None
                cand_scores: Mapping[str, float] | None = None
                if isinstance(weight_result.get("champion_dev_scores"), Mapping) and isinstance(
                    weight_result.get("candidate_dev_scores"), Mapping
                ):
                    champ_scores = weight_result["champion_dev_scores"]
                    cand_scores = weight_result["candidate_dev_scores"]
                elif weight_dev_evaluator is not None:
                    champ_scores = _get_champion_dev_scores()
                    raw_cand = weight_dev_evaluator(
                        str(adapter_raw), current_patch_dir, tuple(split.dev_ids)
                    )
                    cand_scores = {str(k): float(v) for k, v in raw_cand.items()}
                elif isinstance(weight_result.get("dev_scores"), Mapping):
                    champ_scores = _get_champion_dev_scores()
                    cand_scores = {
                        str(k): float(v) for k, v in weight_result["dev_scores"].items()
                    }

                if champ_scores is None or cand_scores is None:
                    # Fail closed when strict weight promotion gating is enabled without dev scores.
                    weight_promoted = False
                    weight_reason = (
                        "rolled back to champion: weight promotion gate enabled but no "
                        "dev/confirmation scores were available"
                    )
                    weight_promotion_history.append(
                        {"cycle": cycle, "promoted": False, "rolled_back": True, "reason": weight_reason}
                    )
                else:
                    w_decision = promote_weight_step(
                        champion_dev_scores=champ_scores,
                        candidate_dev_scores=cand_scores,
                        split=split,
                        alpha=config.alpha,
                        noise_floor=config.weight_promotion_noise_floor,
                        require_improvement=config.weight_promotion_require_improvement,
                    )
                    weight_promotion_history.append({"cycle": cycle, **w_decision.to_dict()})
                    weight_promoted = w_decision.promoted
                    weight_reason = w_decision.reason
                    if w_decision.promoted:
                        prior_weight_delta = w_decision.delta
                        current_model = str(adapter_raw)
                        cache_key = (
                            current_model,
                            str(current_patch_dir.resolve())
                            if current_patch_dir is not None
                            else None,
                        )
                        champion_dev_cache[cache_key] = {
                            str(k): float(v) for k, v in cand_scores.items()
                        }
                        if first_weight_adapter is None:
                            first_weight_adapter = current_model
                            first_weight_harness_dir = current_patch_dir
            else:
                weight_promoted = True
                current_model = str(adapter_raw)
                if first_weight_adapter is None:
                    first_weight_adapter = current_model
                    first_weight_harness_dir = current_patch_dir
        elif adapter_raw and weight_result.get("promoted") is False:
            weight_promoted = False
            weight_reason = weight_reason or "weight step marked promoted=False; kept champion"

        train_signal = _extract_train_signal(weight_result)
        weight_rollouts = int(weight_result.get("rollouts_used") or 0)
        budget_hit_reason: str | None = None
        if ledger is not None and weight_rollouts > 0:
            try:
                ledger.consume_rollouts(weight_rollouts)
            except BudgetExhaustedError as exc:
                budget_hit_reason = str(exc)

        if train_signal is not None:
            if (
                best_train_signal is None
                or train_signal > best_train_signal + config.min_train_improvement
            ):
                best_train_signal = train_signal
                no_improve_streak = 0
            else:
                no_improve_streak += 1

        phases.append(
            CooptPhaseRecord(
                cycle=cycle,
                kind="weight_step",
                train_signal=train_signal,
                promoted=weight_promoted,
                artifact_path=Path(str(adapter_raw)) if weight_promoted and adapter_raw else None,
                rollouts_used=weight_rollouts,
                reason=weight_reason,
            )
        )

        # Stage C (opt-in HarnessMM EDG): post-weight-training scaffolding ablation.
        if (
            weight_promoted
            and blocks is not None
            and blocks.edg.enabled
            and edg_surface is not None
            and edg_dev_evaluator is not None
            and (ledger is None or not ledger.exhausted())
        ):
            from actuator.harness.blocks.edg_adapter import ablate_minimal_harness

            src_dir = (
                current_patch_dir
                if current_patch_dir is not None and current_patch_dir.is_dir()
                else Path(edg_surface.editable_root)
            )
            active_files = _read_allowlisted_files_from_dir(src_dir, edg_surface)
            if active_files:
                edg_accepts_model = False
                try:
                    edg_sig = inspect.signature(edg_dev_evaluator)
                    edg_accepts_model = "model_or_adapter" in edg_sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in edg_sig.parameters.values()
                    )
                except (TypeError, ValueError):
                    edg_accepts_model = False

                def _bound_edg_eval(
                    files_map: Mapping[str, str],
                    dev_ids: tuple[str, ...],
                    *,
                    _model: str = current_model,
                    _pass_model: bool = edg_accepts_model,
                ) -> float | Mapping[str, float]:
                    if _pass_model:
                        return edg_dev_evaluator(files_map, dev_ids, model_or_adapter=_model)  # type: ignore[call-arg]
                    return edg_dev_evaluator(files_map, dev_ids)

                base_edg_raw = _bound_edg_eval(active_files, tuple(split.dev_ids))
                if isinstance(base_edg_raw, Mapping):
                    vals = [float(v) for v in base_edg_raw.values()]
                    base_edg_score = math.fsum(vals) / max(1, len(vals))
                else:
                    base_edg_score = float(base_edg_raw)
                edg_report = ablate_minimal_harness(
                    active_files,
                    _bound_edg_eval,
                    split=split,
                    surface=edg_surface,
                    baseline_score=base_edg_score,
                    noise_floor=blocks.edg.noise_floor,
                    max_regression=blocks.edg.max_regression,
                    budget=ledger,
                    protected_sections=blocks.edg.preserve_headings,
                    min_section_tokens=blocks.edg.min_section_tokens,
                )
                edg_ablation_history.append({"cycle": cycle, **edg_report.to_dict()})
                ablated_promoted = bool(edg_report.removed_section_ids)
                ablated_dir: Path | None = None
                if ablated_promoted:
                    ablated_dir = cycle_dir / "edg_ablated_patch"
                    if ablated_dir.exists():
                        shutil.rmtree(ablated_dir)
                    shutil.copytree(src_dir, ablated_dir, ignore=shutil.ignore_patterns(".git"))
                    for rel_path, minimal_content in edg_report.minimal_files.items():
                        dest = ablated_dir / rel_path
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_text(minimal_content, encoding="utf-8")
                    current_patch_dir = ablated_dir
                phases.append(
                    CooptPhaseRecord(
                        cycle=cycle,
                        kind="edg_ablation",
                        train_signal=None,
                        promoted=ablated_promoted,
                        artifact_path=ablated_dir,
                        rollouts_used=edg_report.dev_evals_run * len(split.dev_ids),
                        reason=(
                            f"EDG removed {len(edg_report.removed_section_ids)} section(s), "
                            f"saved {edg_report.tokens_saved} token(s)"
                            if ablated_promoted
                            else "EDG kept all scaffolding sections"
                        ),
                    )
                )

        cycles_completed = cycle

        if budget_hit_reason is not None:
            stopped_reason = f"budget_exhausted ({budget_hit_reason})"
            break

        # Patience switches/stops strictly on training signals (never dev or test!).
        if no_improve_streak >= config.patience:
            stopped_reason = (
                f"training_patience_exhausted (streak={no_improve_streak}, "
                f"patience={config.patience})"
            )
            break

    # Optional weights-only matched-budget comparison arm (trained strictly on train_ids) with
    # the same total rollouts co-optimization spent: its weight legs' and its harness legs'.
    # Steps convert to rollouts at the rate the weight legs ran (rollouts per training step).
    matched_budget_adapter: str | None = None
    matched_budget: dict[str, Any] | None = None
    if config.run_matched_budget_arm:
        weight_rollouts = sum(p.rollouts_used for p in phases if p.kind == "weight_step")
        harness_rollouts = (
            sum(p.rollouts_used for p in phases if p.kind == "harness_refine")
            if ledger is not None
            else None
        )
        total_rollouts = weight_rollouts + (harness_rollouts or 0)
        if total_weight_steps_run > 0 and weight_rollouts > 0:
            per_step = weight_rollouts / total_weight_steps_run
            matched_steps = max(1, math.ceil(total_rollouts / per_step))
            basis = "total_rollouts" if harness_rollouts is not None else "weight_rollouts_only"
        else:
            # No weight leg ran or none reported its rollouts: the rate is unknown, so the arm
            # trains as many steps as the weight legs did and says so.
            per_step = None
            matched_steps = max(config.weight_steps_per_cycle, total_weight_steps_run)
            basis = "weight_steps"
        matched_res = stage_runner.run_weight_step(
            step_id="matched_budget_weights_only",
            model_or_adapter=str(base_model),
            train_task_ids=split.train_ids,
            harness_patch_dir=initial_patch_path,
            budget_steps=matched_steps,
            out_dir=out_path / "matched_budget_weights_only",
        )
        matched_budget_adapter = str(matched_res.get("adapter_path") or base_model)
        matched_budget = {
            "basis": basis,
            "coopt_weight_rollouts": weight_rollouts,
            "coopt_harness_rollouts": harness_rollouts,
            "coopt_total_rollouts": total_rollouts,
            "coopt_weight_steps": total_weight_steps_run,
            "rollouts_per_weight_step": None if per_step is None else round(per_step, 4),
            "matched_steps": matched_steps,
            "matched_rollouts_used": int(matched_res.get("rollouts_used") or 0),
        }

    # Assemble frozen arms for the SINGLE untouched-test evaluation.
    frozen_arms: list[FrozenArmSpec] = [
        FrozenArmSpec(
            arm_name=ARM_BASELINE,
            model_or_adapter=str(base_model),
            harness_patch_dir=initial_patch_path,
        ),
        FrozenArmSpec(
            arm_name=ARM_HARNESS_REFINED,
            model_or_adapter=str(base_model),
            harness_patch_dir=first_harness_patch_dir or current_patch_dir,
        ),
        FrozenArmSpec(
            arm_name=ARM_WEIGHT_TRAINED,
            model_or_adapter=first_weight_adapter or current_model,
            harness_patch_dir=first_weight_harness_dir,
        ),
        FrozenArmSpec(
            arm_name=ARM_CO_OPTIMIZED,
            model_or_adapter=current_model,
            harness_patch_dir=current_patch_dir,
        ),
    ]
    if config.run_interaction_arm:
        frozen_arms.append(
            FrozenArmSpec(
                arm_name=ARM_BASE_HARNESS_TRAINED_ADAPTER,
                model_or_adapter=current_model,
                harness_patch_dir=initial_patch_path,
            )
        )
    if config.run_matched_budget_arm and matched_budget_adapter is not None:
        frozen_arms.append(
            FrozenArmSpec(
                arm_name=ARM_MATCHED_BUDGET_WEIGHTS,
                model_or_adapter=matched_budget_adapter,
                harness_patch_dir=initial_patch_path,
            )
        )

    # Evaluate frozen arms on untouched split.test_ids EXACTLY ONCE.
    test_ids = tuple(split.test_ids)
    raw_arm_results = final_test_evaluator(tuple(frozen_arms), test_ids)
    test_reads = split.test_reads + 1

    evaluated_arms: dict[str, CooptArmMetrics] = {}
    for spec in frozen_arms:
        if spec.arm_name not in raw_arm_results:
            raise KeyError(
                f"final_test_evaluator omitted required frozen arm {spec.arm_name!r}"
            )
        evaluated_arms[spec.arm_name] = _normalize_arm_metrics(
            spec,
            raw_arm_results[spec.arm_name],
            test_ids,
        )

    # Every arm is scored on the same held-back tasks: those each arm scored.
    compared_ids = tuple(
        tid
        for tid in test_ids
        if all(tid in arm.per_task_scores for arm in evaluated_arms.values())
    )
    excluded_ids = tuple(tid for tid in test_ids if tid not in set(compared_ids))
    if not compared_ids:
        raise ActuatorRefusal(
            f"None of the {len(test_ids)} held-back tasks could be scored in every arm: each "
            "had every attempt fail on this computer (Docker, a task container or the model "
            "server) in at least one arm, so co-optimization cannot be judged. Fix the cause "
            "and run again.",
            code="refused",
            facts={"tasks": len(test_ids)},
        )
    if excluded_ids:
        evaluated_arms = {
            name: replace(
                arm,
                mean_avg_at_k=math.fsum(arm.per_task_scores[tid] for tid in compared_ids)
                / len(compared_ids),
                extra={**arm.extra, "n_tasks_compared": len(compared_ids)},
            )
            for name, arm in evaluated_arms.items()
        }

    harness_changed = latest_patch is not None
    model_changed = current_model != str(base_model)
    attribution = compute_interaction_attribution(
        evaluated_arms,
        harness_changed=harness_changed,
        model_changed=model_changed,
        excluded_task_ids=excluded_ids,
    )
    base_vec = [evaluated_arms[ARM_BASELINE].per_task_scores[tid] for tid in compared_ids]
    coopt_vec = [evaluated_arms[ARM_CO_OPTIMIZED].per_task_scores[tid] for tid in compared_ids]
    paired_stats = continuous_paired_test(
        base_vec,
        coopt_vec,
        higher_is_better=True,
        alpha=config.alpha,
    )
    coopt_beats_baseline = continuous_significant_improvement(paired_stats, alpha=config.alpha)
    coopt_regressed = continuous_significant_regression(paired_stats, alpha=config.alpha)

    blocks_summary: dict[str, Any] = {
        "config": blocks.to_dict() if blocks is not None else {"enabled_blocks": []},
        "coevo_routing": coevo_routing_history,
        "weight_promotions": weight_promotion_history,
        "edg_ablations": edg_ablation_history,
    }
    final_adapter_path = Path(current_model) if current_model != str(base_model) else None
    report = CooptReport(
        schedule=config.schedule,
        cycles_completed=cycles_completed,
        stopped_reason=stopped_reason,
        arms=evaluated_arms,
        phases=tuple(phases),
        attribution=attribution,
        paired_vs_baseline=paired_stats,
        coopt_beats_baseline=coopt_beats_baseline,
        coopt_regressed_vs_baseline=coopt_regressed,
        adapter_path=final_adapter_path,
        harness_patch=latest_patch,
        test_reads=test_reads,
        split_digests=dict(split.split_digests),
        harness_changed=harness_changed,
        model_changed=model_changed,
        excluded_task_ids=excluded_ids,
        matched_budget=matched_budget,
        blocks_summary=blocks_summary,
        token_accounting=token_account.to_dict(),
    )
    _write_json_atomic(out_path / "coopt_report.json", report.to_dict())
    return report

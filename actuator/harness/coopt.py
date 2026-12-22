"""Alternating harness-and-weight co-optimization scheduler for Actuator.

Enforces strict 3-way split hygiene: ``train_ids`` drives weight training,
reflection rollouts, and patience signals; ``dev_ids`` drives candidate
selection and promotion gates only; ``test_ids`` is evaluated exactly once at
the end across frozen arms (``test_reads == 1``). Pure stdlib + Actuator core.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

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
from actuator.io.atomic import atomic_write_json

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
_POSITIVE_TRAIN_SIGNAL_KEYS: tuple[str, ...] = (
    "train_signal",
    "train_reward",
    "train_avg_at_k",
    "train_score",
)


@dataclass(frozen=True)
class CooptConfig:
    """Configuration for alternating harness and weight co-optimization."""

    schedule: Literal["alternating"] = "alternating"
    max_cycles: int = 2
    harness_engine: Literal["gepa", "skillopt"] = "gepa"
    patience: int = 2
    weight_steps_per_cycle: int = 50
    run_interaction_arm: bool = True
    run_matched_budget_arm: bool = False
    min_train_improvement: float = 1e-4
    alpha: float = ALPHA
    gate_weight_promotion: bool = False
    weight_promotion_noise_floor: float = 0.0
    weight_promotion_require_improvement: bool = False

    def __post_init__(self) -> None:
        if self.schedule != "alternating":
            raise ValueError(f"unsupported co-optimization schedule: {self.schedule!r}")
        if self.max_cycles < 1 or self.patience < 1 or self.weight_steps_per_cycle < 1:
            raise ValueError("max_cycles, patience, and weight_steps_per_cycle must be >= 1")
        if self.min_train_improvement < 0.0:
            raise ValueError("min_train_improvement must be non-negative")
        if (
            not math.isfinite(self.weight_promotion_noise_floor)
            or self.weight_promotion_noise_floor < 0.0
        ):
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
            "bootstrap_ci": [round(self.bootstrap_ci[0], 4), round(self.bootstrap_ci[1], 4)]
            if self.bootstrap_ci is not None
            else None,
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
    """Evaluate a weight-step candidate against the champion on ``split.dev_ids`` only."""
    dev_ids = tuple(split.dev_ids)
    if not dev_ids:
        raise ValueError("promote_weight_step requires non-empty split.dev_ids")
    dev_set = set(dev_ids)
    test_set = set(split.test_ids)
    champ_keys = set(champion_dev_scores.keys())
    cand_keys = set(candidate_dev_scores.keys())
    leaked = (champ_keys | cand_keys) & test_set
    if leaked:
        raise ValueError(
            f"test split task IDs must never enter promote_weight_step: {sorted(leaked)[:5]}"
        )
    for lbl, keys in (("champion_dev_scores", champ_keys), ("candidate_dev_scores", cand_keys)):
        extra = keys - dev_set
        if extra:
            raise ValueError(f"{lbl} contains task IDs outside split.dev_ids: {sorted(extra)[:5]}")

    compared = [tid for tid in dev_ids if tid in champ_keys and tid in cand_keys]
    if not compared:
        return WeightPromotionDecision(
            False,
            True,
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            None,
            "wilcoxon",
            {"n_dev_compared": 0},
            "rolled back to champion: no shared dev tasks were scored for both arms",
        )
    ref_vec = [float(champion_dev_scores[t]) for t in compared]
    cand_vec = [float(candidate_dev_scores[t]) for t in compared]
    champ_mean = math.fsum(ref_vec) / len(ref_vec)
    eff_noise = max(0.0, float(noise_floor))
    if any(not math.isfinite(v) for v in cand_vec):
        return WeightPromotionDecision(
            False,
            True,
            champ_mean,
            0.0,
            0.0,
            0.0,
            1.0,
            None,
            "wilcoxon",
            {"n_dev_compared": len(compared), "non_finite_candidate": True},
            "rolled back to champion: candidate produced non-finite dev scores",
        )

    cand_mean = math.fsum(cand_vec) / len(cand_vec)
    delta = cand_mean - champ_mean
    if is_binary_outcomes(ref_vec, cand_vec):
        bh, losses, gains, bm = paired_counts(ref_vec, cand_vec)
        p_reg, p_two = mcnemar_exact(gains=gains, losses=losses)
        p_imp, _ = mcnemar_exact(gains=losses, losses=gains)
        ci_lo, ci_hi = paired_delta_ci(
            both_hit=bh, ref_only=losses, cand_only=gains, both_miss=bm, alpha=alpha
        )
        b_lo, b_hi = paired_bootstrap_ci(ref_vec, cand_vec, higher_is_better=True, alpha=alpha)
        boot_ci: tuple[float, float] | None = (
            (b_lo, b_hi) if (b_lo is not None and b_hi is not None) else (ci_lo, ci_hi)
        )
        sig_reg = significant_regression(better=gains, worse=losses, alpha=alpha)
        sig_imp = significant_improvement(better=gains, worse=losses, alpha=alpha)
        kind = "mcnemar"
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
    else:
        cont = continuous_paired_test(ref_vec, cand_vec, higher_is_better=True, alpha=alpha)
        p_reg = float(cont["wilcoxon"]["p_regression"])
        p_imp = float(cont["wilcoxon"]["p_improvement"])
        raw_ci = cont.get("bootstrap_ci")
        boot_ci = (
            (float(raw_ci[0]), float(raw_ci[1]))
            if isinstance(raw_ci, (list, tuple)) and len(raw_ci) == 2 and raw_ci[0] is not None
            else None
        )
        sig_reg = continuous_significant_regression(cont, alpha=alpha)
        sig_imp = continuous_significant_improvement(cont, alpha=alpha)
        kind = "wilcoxon"
        stats = {**cont, "n_dev_compared": len(compared)}

    if sig_reg:
        return WeightPromotionDecision(
            False,
            True,
            champ_mean,
            cand_mean,
            delta,
            p_reg,
            p_imp,
            boot_ci,
            kind,
            stats,
            (
                "rolled back to champion: statistically significant dev regression ("
                f"{champ_mean:.4f} -> {cand_mean:.4f}, delta={delta:+.4f}, {kind} p_reg="
                f"{p_reg:.4g} <= {alpha:g})"
            ),
        )
    if delta < -eff_noise - 1e-12:
        return WeightPromotionDecision(
            False,
            True,
            champ_mean,
            cand_mean,
            delta,
            p_reg,
            p_imp,
            boot_ci,
            kind,
            stats,
            (
                f"rolled back to champion: dev score dropped {champ_mean:.4f} -> "
                f"{cand_mean:.4f} (delta={delta:+.4f} < -noise_floor={-eff_noise:+.4f})"
            ),
        )
    if require_improvement and (delta <= max(1e-9, eff_noise) or not sig_imp):
        return WeightPromotionDecision(
            False,
            True,
            champ_mean,
            cand_mean,
            delta,
            p_reg,
            p_imp,
            boot_ci,
            kind,
            stats,
            (
                f"rolled back to champion: dev delta {delta:+.4f} did not achieve required "
                f"significant improvement ({kind} p_imp={p_imp:.4g}, noise_floor="
                f"{eff_noise:.4f})"
            ),
        )
    return WeightPromotionDecision(
        True,
        False,
        champ_mean,
        cand_mean,
        delta,
        p_reg,
        p_imp,
        boot_ci,
        kind,
        stats,
        (
            f"promoted weight step: dev score {champ_mean:.4f} -> {cand_mean:.4f} (delta="
            f"{delta:+.4f}, {kind} p_reg={p_reg:.4g}, p_imp={p_imp:.4g})"
        ),
    )


@dataclass(frozen=True)
class FrozenArmSpec:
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
            "per_task_scores": {
                k: round(float(v), 4) for k, v in sorted(self.per_task_scores.items())
            },
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class CooptPhaseRecord:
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
        r4 = lambda v: None if v is None else round(v, 4)
        return {
            "harness_changed": self.harness_changed,
            "model_changed": self.model_changed,
            "excluded_task_ids": list(self.excluded_task_ids),
            "baseline_score": round(self.baseline_score, 4),
            "harness_refined_score": round(self.harness_refined_score, 4),
            "weight_trained_score": round(self.weight_trained_score, 4),
            "co_optimized_score": round(self.co_optimized_score, 4),
            "base_harness_trained_adapter_score": r4(self.base_harness_trained_adapter_score),
            "matched_budget_weights_score": r4(self.matched_budget_weights_score),
            "harness_path_delta": round(self.harness_path_delta, 4),
            "weight_path_delta": round(self.weight_path_delta, 4),
            "coopt_over_weight_trained_delta": round(self.coopt_over_weight_trained_delta, 4),
            "total_coopt_delta": round(self.total_coopt_delta, 4),
            "interaction_term": r4(self.interaction_term),
            "synergy_over_best_single_lever": r4(self.synergy_over_best_single_lever),
        }


@dataclass(frozen=True)
class CooptReport:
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
            "arms": {n: a.to_dict() for n, a in self.arms.items()},
            "phases": [p.to_dict() for p in self.phases],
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
    """Return max weight steps and matched-budget step estimate for a ``coopt`` pipeline step."""
    cycles = _whole(config.get("cycles", config.get("max_cycles")), 2)
    weight_steps = cycles * _whole(config.get("weight_steps_per_cycle"), 50)
    matched = config.get("run_matched_budget_arm") is True
    if not matched:
        return {
            "weight_steps": weight_steps,
            "matched_arm": False,
            "matched_steps_max": 0,
            "harness_rollouts_max": 0,
        }
    budget = _whole(
        config.get(
            "harness_rollout_budget_per_cycle",
            config.get("rollout_budget", config.get("max_rollout_calls")),
        ),
        80,
    )
    ta = (recipe or {}).get("trainer_args")
    gens = max(
        1,
        _whole(
            (ta.get("num_generations") if isinstance(ta, Mapping) else None)
            or config.get("num_generations"),
            4,
        ),
    )
    h_rollouts = cycles * budget
    return {
        "weight_steps": weight_steps,
        "matched_arm": True,
        "harness_rollouts_max": h_rollouts,
        "matched_steps_max": weight_steps + math.ceil(h_rollouts / gens),
    }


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
            (
                "untouched test split hygiene violated: expected split.test_reads == 0, got "
                f"{split.test_reads}"
            )
        )
    t_set = set(split.train_ids)
    d_set = set(split.dev_ids)
    te_set = set(split.test_ids)
    for label, ov in (
        ("train_ids overlaps test_ids", t_set & te_set),
        ("dev_ids overlaps test_ids", d_set & te_set),
        ("train_ids overlaps dev_ids", t_set & d_set),
    ):
        if ov:
            raise ValueError(f"split hygiene violation: {label} ({sorted(ov)[:5]})")


def _extract_train_signal(metrics: Mapping[str, Any] | None) -> float | None:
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
    """Compute sequential path attribution and 2x2 harness-vs-weight interaction term."""
    base = arms[ARM_BASELINE].mean_avg_at_k
    href = arms[ARM_HARNESS_REFINED].mean_avg_at_k
    wtr = arms[ARM_WEIGHT_TRAINED].mean_avg_at_k
    coopt = arms[ARM_CO_OPTIMIZED].mean_avg_at_k
    bh_tr = (
        arms[ARM_BASE_HARNESS_TRAINED_ADAPTER].mean_avg_at_k
        if ARM_BASE_HARNESS_TRAINED_ADAPTER in arms
        else None
    )
    matched = (
        arms[ARM_MATCHED_BUDGET_WEIGHTS].mean_avg_at_k
        if ARM_MATCHED_BUDGET_WEIGHTS in arms
        else None
    )
    return CooptInteractionAttribution(
        baseline_score=base,
        harness_refined_score=href,
        weight_trained_score=wtr,
        co_optimized_score=coopt,
        base_harness_trained_adapter_score=bh_tr,
        matched_budget_weights_score=matched,
        harness_path_delta=href - base,
        weight_path_delta=coopt - href,
        coopt_over_weight_trained_delta=coopt - wtr,
        total_coopt_delta=coopt - base,
        interaction_term=((coopt - href) - (bh_tr - base)) if bh_tr is not None else None,
        synergy_over_best_single_lever=(coopt - max(href, matched))
        if matched is not None
        else None,
        harness_changed=harness_changed,
        model_changed=model_changed,
        excluded_task_ids=tuple(excluded_task_ids),
    )


def _normalize_arm_metrics(
    spec: FrozenArmSpec, raw_value: CooptArmMetrics | Mapping[str, Any], test_ids: tuple[str, ...]
) -> CooptArmMetrics:
    if isinstance(raw_value, CooptArmMetrics):
        per_task = {str(k): float(v) for k, v in raw_value.per_task_scores.items()}
        extra = dict(raw_value.extra)
    elif isinstance(raw_value, Mapping):
        if isinstance(raw_value.get("per_task_scores"), Mapping):
            per_task = {str(k): float(v) for k, v in raw_value["per_task_scores"].items()}
            extra = {
                k: v for k, v in raw_value.items() if k not in ("per_task_scores", "mean_avg_at_k")
            }
        else:
            per_task = {str(k): float(v) for k, v in raw_value.items()}
            extra = {}
    else:
        raise TypeError(
            (
                f"final_test_evaluator returned unsupported value for arm {spec.arm_name!r}: "
                f"{type(raw_value).__name__}"
            )
        )
    unexpected = sorted(set(per_task) - set(test_ids))
    if unexpected:
        raise ValueError(
            (
                f"arm {spec.arm_name!r} per_task_scores hold tasks outside split.test_ids ("
                f"{unexpected[:5]})"
            )
        )
    scores = [per_task[tid] for tid in test_ids if tid in per_task]
    if any(not math.isfinite(s) for s in scores):
        raise ValueError(f"arm {spec.arm_name!r} produced non-finite test scores")
    return CooptArmMetrics(
        spec.arm_name,
        spec.model_or_adapter,
        spec.harness_patch_dir,
        math.fsum(scores) / len(scores) if scores else math.nan,
        per_task,
        extra,
    )


def _assert_patch_dir_clean(patch_dir: Path | None, split: QualifiedTaskSplit) -> None:
    if patch_dir is None:
        return
    p = Path(patch_dir)
    if not p.is_dir():
        return
    from actuator.harness.grader_guards import (
        assert_no_grader_verdicts,
        ignored_actuator_manifest_files,
    )

    assert_no_grader_verdicts(p, split=split, ignore_root_files=ignored_actuator_manifest_files(p))


def _merge_harness_leg_tokens(
    token_account: Any, patch_artifact: HarnessPatchArtifact, harness_out_dir: Path
) -> None:
    if patch_artifact.promoted:
        mp = Path(patch_artifact.patch_dir) / "manifest.json"
        if mp.is_file():
            try:
                payload = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(payload, Mapping) and isinstance(
                    payload.get("token_accounting"), Mapping
                ):
                    token_account.merge(payload["token_accounting"])
                    return
            except (OSError, ValueError):
                pass
    tp = harness_out_dir / "token_accounting.json"
    if tp.is_file():
        try:
            payload = json.loads(tp.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping):
                token_account.merge(payload)
                return
        except (OSError, ValueError):
            pass
    inline = getattr(patch_artifact, "token_accounting", None)
    if isinstance(inline, Mapping):
        token_account.merge(inline)


def _resolve_weight_promotion(
    *,
    cycle: int,
    config: CooptConfig,
    split: QualifiedTaskSplit,
    weight_result: Mapping[str, Any],
    adapter_raw: str,
    current_patch_dir: Path | None,
    get_champ_dev: Callable[[], dict[str, float] | None],
    weight_dev_evaluator: Callable[[str, Path | None, tuple[str, ...]], Mapping[str, float]] | None,
    champion_dev_cache: dict[tuple[str, str | None], dict[str, float]],
    history: list[dict[str, Any]],
) -> tuple[bool, str, bool]:
    has_inline = isinstance(weight_result.get("dev_scores"), Mapping) or (
        isinstance(weight_result.get("champion_dev_scores"), Mapping)
        and isinstance(weight_result.get("candidate_dev_scores"), Mapping)
    )
    if not (config.gate_weight_promotion or weight_dev_evaluator is not None or has_inline):
        return True, str(weight_result.get("reason") or ""), True
    champ_scores: Mapping[str, float] | None = None
    cand_scores: Mapping[str, float] | None = None
    if isinstance(weight_result.get("champion_dev_scores"), Mapping) and isinstance(
        weight_result.get("candidate_dev_scores"), Mapping
    ):
        champ_scores = weight_result["champion_dev_scores"]
        cand_scores = weight_result["candidate_dev_scores"]
    elif weight_dev_evaluator is not None:
        champ_scores = get_champ_dev()
        cand_scores = {
            str(k): float(v)
            for k, v in weight_dev_evaluator(
                adapter_raw, current_patch_dir, tuple(split.dev_ids)
            ).items()
        }
    elif isinstance(weight_result.get("dev_scores"), Mapping):
        champ_scores = get_champ_dev()
        cand_scores = {str(k): float(v) for k, v in weight_result["dev_scores"].items()}
    if champ_scores is None or cand_scores is None:
        reason = (
            "rolled back to champion: weight promotion gate enabled but no dev/confirmation "
            "scores were available"
        )
        history.append({"cycle": cycle, "promoted": False, "rolled_back": True, "reason": reason})
        return False, reason, False
    dec = promote_weight_step(
        champion_dev_scores=champ_scores,
        candidate_dev_scores=cand_scores,
        split=split,
        alpha=config.alpha,
        noise_floor=config.weight_promotion_noise_floor,
        require_improvement=config.weight_promotion_require_improvement,
    )
    history.append({"cycle": cycle, **dec.to_dict()})
    if dec.promoted:
        key = (
            adapter_raw,
            str(current_patch_dir.resolve()) if current_patch_dir is not None else None,
        )
        champion_dev_cache[key] = {str(k): float(v) for k, v in cand_scores.items()}
    return dec.promoted, dec.reason, dec.promoted


def _run_matched_budget_arm(
    *,
    config: CooptConfig,
    base_model: str,
    split: QualifiedTaskSplit,
    stage_runner: StageRunnerProtocol,
    initial_patch_path: Path | None,
    out_path: Path,
    phases: Sequence[CooptPhaseRecord],
    total_weight_steps_run: int,
    ledger: BudgetLedger | None,
) -> tuple[str, dict[str, Any]]:
    w_roll = sum(p.rollouts_used for p in phases if p.kind == "weight_step")
    h_roll = (
        sum(p.rollouts_used for p in phases if p.kind == "harness_refine")
        if ledger is not None
        else None
    )
    tot_roll = w_roll + (h_roll or 0)
    if total_weight_steps_run > 0 and w_roll > 0:
        per_step = w_roll / total_weight_steps_run
        steps = max(1, math.ceil(tot_roll / per_step))
        basis = "total_rollouts" if h_roll is not None else "weight_rollouts_only"
    else:
        per_step = None
        steps = max(config.weight_steps_per_cycle, total_weight_steps_run)
        basis = "weight_steps"
    res = stage_runner.run_weight_step(
        step_id="matched_budget_weights_only",
        model_or_adapter=str(base_model),
        train_task_ids=split.train_ids,
        harness_patch_dir=initial_patch_path,
        budget_steps=steps,
        out_dir=out_path / "matched_budget_weights_only",
    )
    return str(res.get("adapter_path") or base_model), {
        "basis": basis,
        "coopt_weight_rollouts": w_roll,
        "coopt_harness_rollouts": h_roll,
        "coopt_total_rollouts": tot_roll,
        "coopt_weight_steps": total_weight_steps_run,
        "rollouts_per_weight_step": None if per_step is None else round(per_step, 4),
        "matched_steps": steps,
        "matched_rollouts_used": int(res.get("rollouts_used") or 0),
    }


def _evaluate_frozen_test_arms(
    frozen_arms: Sequence[FrozenArmSpec],
    split: QualifiedTaskSplit,
    final_test_evaluator: Callable[
        [Sequence[FrozenArmSpec], tuple[str, ...]],
        Mapping[str, CooptArmMetrics | Mapping[str, Any]],
    ],
) -> tuple[dict[str, CooptArmMetrics], tuple[str, ...], tuple[str, ...]]:
    test_ids = tuple(split.test_ids)
    raw_results = final_test_evaluator(tuple(frozen_arms), test_ids)
    evaluated: dict[str, CooptArmMetrics] = {}
    for spec in frozen_arms:
        if spec.arm_name not in raw_results:
            raise KeyError(f"final_test_evaluator omitted required frozen arm {spec.arm_name!r}")
        evaluated[spec.arm_name] = _normalize_arm_metrics(
            spec, raw_results[spec.arm_name], test_ids
        )
    compared = tuple(
        tid for tid in test_ids if all(tid in arm.per_task_scores for arm in evaluated.values())
    )
    excluded = tuple(tid for tid in test_ids if tid not in set(compared))
    if not compared:
        raise ActuatorRefusal(
            (
                f"None of the {len(test_ids)} held-back tasks could be scored in every arm. "
                "Fix the cause and run again."
            ),
            code="refused",
            facts={"tasks": len(test_ids)},
        )
    if excluded:
        evaluated = {
            n: replace(
                arm,
                mean_avg_at_k=math.fsum(arm.per_task_scores[t] for t in compared) / len(compared),
                extra={**arm.extra, "n_tasks_compared": len(compared)},
            )
            for n, arm in evaluated.items()
        }
    return evaluated, compared, excluded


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
    weight_dev_evaluator: Callable[[str, Path | None, tuple[str, ...]], Mapping[str, float]]
    | None = None,
    train_trace_collector: Callable[..., Sequence[Any]] | None = None,
    edg_surface: HarnessSurface | None = None,
    edg_dev_evaluator: Callable[[Mapping[str, str], tuple[str, ...]], float | Mapping[str, float]]
    | None = None,
) -> CooptReport:
    """Execute alternating ``harness_refine <-> weight_step`` co-optimization with one-shot untouched test eval."""
    from actuator.harness.grader_guards import CompleteTaskTokenAccount

    _ = (train_trace_collector, edg_surface, edg_dev_evaluator)
    assert_three_way_split_hygiene(split)
    if not str(base_model).strip():
        raise ValueError("base_model must be non-empty")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    token_account = CompleteTaskTokenAccount()

    current_model = str(base_model)
    initial_patch = (
        Path(initial_harness_patch_dir) if initial_harness_patch_dir is not None else None
    )
    current_patch: Path | None = initial_patch
    latest_patch: HarnessPatchArtifact | None = None
    first_h_patch: Path | None = None
    first_w_adapter: str | None = None
    first_w_harness: Path | None = current_patch

    phases: list[CooptPhaseRecord] = []
    best_signal = None
    no_imp_streak = 0
    cycles_done = 0
    total_w_steps = 0
    stopped_reason = f"max_cycles_reached ({config.max_cycles})"
    w_history: list[dict[str, Any]] = []
    champ_cache: dict[tuple[str, str | None], dict[str, float]] = {}

    def _get_champ_dev() -> dict[str, float] | None:
        if weight_dev_evaluator is None:
            return None
        key = (current_model, str(current_patch.resolve()) if current_patch is not None else None)
        if key not in champ_cache:
            champ_cache[key] = {
                str(k): float(v)
                for k, v in weight_dev_evaluator(
                    current_model, current_patch, tuple(split.dev_ids)
                ).items()
            }
        return champ_cache[key]

    for cycle in range(1, config.max_cycles + 1):
        if ledger is not None and ledger.exhausted():
            stopped_reason = f"budget_exhausted ({ledger.exhaustion_reason()})"
            break
        _assert_patch_dir_clean(current_patch, split)
        cycle_dir = out_path / f"cycle_{cycle:02d}"
        cycle_dir.mkdir(parents=True, exist_ok=True)

        r_before = ledger.rollout_calls if ledger is not None else 0
        h_out = cycle_dir / "harness_refine"
        p_art = harness_refiner(
            cycle=cycle,
            model_or_adapter=current_model,
            current_patch_dir=current_patch,
            split=split,
            engine=config.harness_engine,
            out_dir=h_out,
            ledger=ledger,
        )
        if p_art.promoted:
            current_patch = Path(p_art.patch_dir)
            latest_patch = p_art
            first_h_patch = first_h_patch or current_patch
        _merge_harness_leg_tokens(token_account, p_art, h_out)
        phases.append(
            CooptPhaseRecord(
                cycle,
                "harness_refine",
                None,
                bool(p_art.promoted),
                Path(p_art.patch_dir) if p_art.promoted else None,
                max(0, ledger.rollout_calls - r_before) if ledger else 0,
                p_art.reason,
            )
        )
        if ledger is not None and ledger.exhausted():
            cycles_done = cycle
            stopped_reason = f"budget_exhausted ({ledger.exhaustion_reason()})"
            break

        w_res = stage_runner.run_weight_step(
            step_id=f"cycle_{cycle:02d}_weight",
            model_or_adapter=current_model,
            train_task_ids=split.train_ids,
            harness_patch_dir=current_patch,
            budget_steps=config.weight_steps_per_cycle,
            out_dir=cycle_dir / "weight_step",
        )
        total_w_steps += config.weight_steps_per_cycle
        if isinstance(w_res.get("token_accounting"), Mapping):
            token_account.merge(w_res["token_accounting"])
        elif isinstance(w_res.get("tokens_used"), int):
            token_account.record(weight_train=max(0, int(w_res["tokens_used"])))

        adapter_raw = w_res.get("adapter_path")
        w_promoted = False
        w_reason = str(w_res.get("reason") or "")
        if adapter_raw and w_res.get("promoted") is not False:
            w_promoted, w_reason, adopt = _resolve_weight_promotion(
                cycle=cycle,
                config=config,
                split=split,
                weight_result=w_res,
                adapter_raw=str(adapter_raw),
                current_patch_dir=current_patch,
                get_champ_dev=_get_champ_dev,
                weight_dev_evaluator=weight_dev_evaluator,
                champion_dev_cache=champ_cache,
                history=w_history,
            )
            if adopt:
                current_model = str(adapter_raw)
                if first_w_adapter is None:
                    first_w_adapter = current_model
                    first_w_harness = current_patch
        elif adapter_raw and w_res.get("promoted") is False:
            w_reason = w_reason or "weight step marked promoted=False; kept champion"

        sig = _extract_train_signal(w_res)
        w_roll = int(w_res.get("rollouts_used") or 0)
        hit_reason = None
        if ledger is not None and w_roll > 0:
            try:
                ledger.consume_rollouts(w_roll)
            except BudgetExhaustedError as exc:
                hit_reason = str(exc)
        if sig is not None:
            if best_signal is None or sig > best_signal + config.min_train_improvement:
                best_signal = sig
                no_imp_streak = 0
            else:
                no_imp_streak += 1
        phases.append(
            CooptPhaseRecord(
                cycle,
                "weight_step",
                sig,
                w_promoted,
                Path(str(adapter_raw)) if (w_promoted and adapter_raw) else None,
                w_roll,
                w_reason,
            )
        )
        cycles_done = cycle
        if hit_reason is not None:
            stopped_reason = f"budget_exhausted ({hit_reason})"
            break
        if no_imp_streak >= config.patience:
            stopped_reason = (
                f"training_patience_exhausted (streak={no_imp_streak}, patience={config.patience})"
            )
            break

    matched_adapter, matched_budget = (
        _run_matched_budget_arm(
            config=config,
            base_model=base_model,
            split=split,
            stage_runner=stage_runner,
            initial_patch_path=initial_patch,
            out_path=out_path,
            phases=phases,
            total_weight_steps_run=total_w_steps,
            ledger=ledger,
        )
        if config.run_matched_budget_arm
        else (None, None)
    )
    frozen_arms = [
        FrozenArmSpec(ARM_BASELINE, str(base_model), initial_patch),
        FrozenArmSpec(ARM_HARNESS_REFINED, str(base_model), first_h_patch or current_patch),
        FrozenArmSpec(ARM_WEIGHT_TRAINED, first_w_adapter or current_model, first_w_harness),
        FrozenArmSpec(ARM_CO_OPTIMIZED, current_model, current_patch),
        *(
            [FrozenArmSpec(ARM_BASE_HARNESS_TRAINED_ADAPTER, current_model, initial_patch)]
            if config.run_interaction_arm
            else []
        ),
        *(
            [FrozenArmSpec(ARM_MATCHED_BUDGET_WEIGHTS, matched_adapter, initial_patch)]
            if (config.run_matched_budget_arm and matched_adapter is not None)
            else []
        ),
    ]
    evaluated_arms, compared_ids, excluded_ids = _evaluate_frozen_test_arms(
        frozen_arms, split, final_test_evaluator
    )
    harness_changed = latest_patch is not None
    model_changed = current_model != str(base_model)
    attribution = compute_interaction_attribution(
        evaluated_arms,
        harness_changed=harness_changed,
        model_changed=model_changed,
        excluded_task_ids=excluded_ids,
    )
    paired_stats = continuous_paired_test(
        [evaluated_arms[ARM_BASELINE].per_task_scores[t] for t in compared_ids],
        [evaluated_arms[ARM_CO_OPTIMIZED].per_task_scores[t] for t in compared_ids],
        higher_is_better=True,
        alpha=config.alpha,
    )
    report = CooptReport(
        schedule=config.schedule,
        cycles_completed=cycles_done,
        stopped_reason=stopped_reason,
        arms=evaluated_arms,
        phases=tuple(phases),
        attribution=attribution,
        paired_vs_baseline=paired_stats,
        coopt_beats_baseline=continuous_significant_improvement(paired_stats, alpha=config.alpha),
        coopt_regressed_vs_baseline=continuous_significant_regression(
            paired_stats, alpha=config.alpha
        ),
        adapter_path=Path(current_model) if model_changed else None,
        harness_patch=latest_patch,
        test_reads=split.test_reads + 1,
        split_digests=dict(split.split_digests),
        harness_changed=harness_changed,
        model_changed=model_changed,
        excluded_task_ids=excluded_ids,
        matched_budget=matched_budget,
        blocks_summary={"config": {"enabled_blocks": []}, "weight_promotions": w_history},
        token_accounting=token_account.to_dict(),
    )
    atomic_write_json(out_path / "coopt_report.json", report.to_dict(), sort_keys=True)
    return report

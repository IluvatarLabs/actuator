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

import json
import math
import os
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
)
from actuator.harness.contracts import (
    HarnessPatchArtifact,
    QualifiedTaskSplit,
    StageRunnerProtocol,
    empty_split_refusal,
)
from actuator.harness.refine import BudgetExhaustedError, BudgetLedger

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
    "assert_three_way_split_hygiene",
    "compute_interaction_attribution",
    "coopt_plan",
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
    """Audit record for one executed harness-refinement or weight-training step."""

    cycle: int
    kind: Literal["harness_refine", "weight_step"]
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "harness_changed": self.harness_changed,
            "model_changed": self.model_changed,
            "excluded_task_ids": list(self.excluded_task_ids),
            "matched_budget": dict(self.matched_budget) if self.matched_budget else None,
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
) -> CooptReport:
    """Execute adapted-WHALE alternating ``harness_refine <-> weight_step`` co-optimization.

    1. Refuses loudly on any 3-way split-hygiene violation before spending compute.
    2. Alternates bounded ``harness_refine`` (train reflection + dev gate +
       Behavioral Semantic Floor) and ``weight_step`` (via
       ``stage_runner.run_weight_step`` on ``split.train_ids`` only) for up to
       ``config.max_cycles``, stopping early when training-signal patience is
       exhausted (never peeking at ``dev`` or ``test`` for patience).
    3. Invokes ``final_test_evaluator`` **exactly once** on ``split.test_ids``
       across all frozen arms, records ``test_reads = 1``, computes path
       attribution and the 2x2 interaction term, writes ``coopt_report.json``,
       and returns :class:`CooptReport`.
    """
    assert_three_way_split_hygiene(split)
    if not str(base_model).strip():
        raise ValueError("base_model must be non-empty")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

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

    for cycle in range(1, config.max_cycles + 1):
        if ledger is not None and ledger.exhausted():
            stopped_reason = f"budget_exhausted ({ledger.exhaustion_reason()})"
            break

        cycle_dir = out_path / f"cycle_{cycle:02d}"
        cycle_dir.mkdir(parents=True, exist_ok=True)

        # Stage A: Harness refinement (strictly train reflection + dev gate + Semantic Floor).
        rollouts_before_harness = ledger.rollout_calls if ledger is not None else 0
        patch_artifact = harness_refiner(
            cycle=cycle,
            model_or_adapter=current_model,
            current_patch_dir=current_patch_dir,
            split=split,
            engine=config.harness_engine,
            out_dir=cycle_dir / "harness_refine",
            ledger=ledger,
        )
        rollouts_harness = (
            max(0, ledger.rollout_calls - rollouts_before_harness)
            if ledger is not None
            else 0
        )
        if patch_artifact.promoted:
            current_patch_dir = Path(patch_artifact.patch_dir)
            latest_patch = patch_artifact
            if first_harness_patch_dir is None:
                first_harness_patch_dir = current_patch_dir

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
        adapter_raw = weight_result.get("adapter_path")
        if adapter_raw:
            current_model = str(adapter_raw)
            if first_weight_adapter is None:
                first_weight_adapter = current_model
                first_weight_harness_dir = current_patch_dir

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
                promoted=bool(adapter_raw),
                artifact_path=Path(str(adapter_raw)) if adapter_raw else None,
                rollouts_used=weight_rollouts,
                reason=str(weight_result.get("reason") or ""),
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
    )
    _write_json_atomic(out_path / "coopt_report.json", report.to_dict())
    return report

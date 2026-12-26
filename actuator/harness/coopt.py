"""Co-optimization: improve the harness and the model's weights in turns, then score every
combination once on the held-back tasks to say what each of the two was worth."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import astuple, dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic.dataclasses import dataclass as checked

from actuator.errors import ActuatorRefusal
from actuator.eval import stats
from actuator.harness._refine_runtime import BudgetLedger, judge_on_dev
from actuator.harness._traces_records import as_number
from actuator.harness import contracts, grader_guards
from actuator.io.atomic import atomic_write_json, read_json
from actuator.recipes.schema.fields import option
from actuator.recipes.schema.options import one_of

ARM_BASELINE = "Baseline"
ARM_HARNESS_REFINED = "Harness-Refined"
ARM_WEIGHT_TRAINED = "Weight-Trained"
ARM_CO_OPTIMIZED = "Co-Optimized"
ARM_BASE_HARNESS_TRAINED_ADAPTER = "Base-Harness+Trained-Adapter"
ARM_MATCHED_BUDGET_WEIGHTS = "Matched-Budget-Weights-Only"

DevEvaluator = Callable[[str, Path | None, tuple[str, ...]], Mapping[str, float]]


@checked(frozen=True)
class CooptConfig:
    schedule: Annotated[one_of("alternating"), option("How the two take turns.")] = "alternating"
    cycles: Annotated[
        contracts.Count, option("Times program and weights take turns.", was=("max_cycles",))
    ] = 2
    harness_engine: Annotated[
        one_of("gepa", "skillopt"), option("How the program is searched.")
    ] = "gepa"
    patience: Annotated[contracts.Count, option("Turns without gain before it stops.")] = 2
    weight_steps_per_cycle: Annotated[
        contracts.Count, option("Training steps each time; else those of `budget.steps`.")
    ] = 50
    evaluate_interaction_grid: Annotated[
        bool, option("Also measure each of the two alone.", was=("run_interaction_arm",))
    ] = True
    run_matched_budget_arm: Annotated[bool, option("Also train the weights alone for as long.")] = (
        False
    )
    min_train_improvement: Annotated[
        contracts.NoiseFloor, option("Least gain in training that counts.")
    ] = 1e-4
    alpha: Annotated[contracts.Alpha, option("Error rate of its verdicts.")] = stats.ALPHA
    gate_weight_promotion: Annotated[
        bool, option("Keep trained weights only when dev tasks do not get worse.")
    ] = False
    weight_promotion_noise_floor: Annotated[
        contracts.NoiseFloor, option("Loss on dev tasks that is still chance.")
    ] = 0.0
    weight_promotion_require_improvement: Annotated[
        bool, option("Keep trained weights only when dev tasks get better.")
    ] = False


@dataclass(frozen=True)
class FrozenArmSpec:
    arm_name: str
    model_or_adapter: str
    harness_patch_dir: Path | None = None


@dataclass(frozen=True)
class CooptArmMetrics(contracts.JsonRecord):
    arm_name: str
    model_or_adapter: str
    harness_patch_dir: Path | None
    mean_avg_at_k: float = contracts.rounded(4)
    per_task_scores: dict[str, float] = contracts.rounded(4)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CooptPhaseRecord(contracts.JsonRecord):
    cycle: int
    kind: Literal["harness_refine", "weight_step"]
    train_signal: float | None = contracts.rounded(4)
    promoted: bool
    artifact_path: Path | None
    rollouts_used: int = 0
    reason: str = ""


@dataclass(frozen=True)
class CooptInteractionAttribution(contracts.JsonRecord):
    baseline_score: float = contracts.rounded(4)
    harness_refined_score: float = contracts.rounded(4)
    weight_trained_score: float = contracts.rounded(4)
    co_optimized_score: float = contracts.rounded(4)
    base_harness_trained_adapter_score: float | None = contracts.rounded(4)
    matched_budget_weights_score: float | None = contracts.rounded(4)
    harness_path_delta: float = contracts.rounded(4)
    weight_path_delta: float = contracts.rounded(4)
    coopt_over_weight_trained_delta: float = contracts.rounded(4)
    total_coopt_delta: float = contracts.rounded(4)
    interaction_term: float | None = contracts.rounded(4)
    synergy_over_best_single_lever: float | None = contracts.rounded(4)
    harness_changed: bool | None = None
    model_changed: bool | None = None
    excluded_task_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CooptReport(contracts.JsonRecord):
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
    harness_patch: contracts.HarnessPatchArtifact | None
    test_reads: int
    split_digests: dict[str, str] = field(default_factory=dict)
    harness_changed: bool = False
    model_changed: bool = False
    excluded_task_ids: tuple[str, ...] = ()
    matched_budget: dict[str, Any] | None = None
    blocks_summary: dict[str, Any] = field(default_factory=dict)
    token_accounting: dict[str, Any] | None = None


def steps_each_cycle(options: Any, recipe: Mapping[str, Any] | None = None) -> int:
    budget = (recipe or {}).get("budget") or {}
    stated = "weight_steps_per_cycle" in options.model_fields_set
    return int((not stated and budget.get("steps")) or options.weight_steps_per_cycle)


def coopt_plan(options: Any, recipe: Mapping[str, Any] | None = None) -> dict[str, Any]:
    steps = options.cycles * steps_each_cycle(options, recipe)
    matched = options.run_matched_budget_arm
    rollouts = options.cycles * options.harness_rollout_budget_per_cycle * matched
    gens = as_number(((recipe or {}).get("trainer_args") or {}).get("num_generations"), int)
    per_step = max(1, 4 if gens is None else gens)
    return {
        "weight_steps": steps,
        "matched_arm": matched,
        "harness_rollouts_max": rollouts,
        "matched_steps_max": matched * (steps + math.ceil(rollouts / per_step)),
    }


@dataclass
class _Alternation:
    config: CooptConfig
    split: contracts.QualifiedTaskSplit
    train: Callable[..., Mapping[str, Any]]
    refine: Callable[..., contracts.HarnessPatchArtifact]
    dev_evaluator: DevEvaluator | None
    out_dir: Path
    ledger: BudgetLedger
    model: str
    patch: contracts.HarnessPatchArtifact | None = None
    first_patch_dir: Path | None = None
    first_trained: tuple[str, Path | None] | None = None
    phases: list[CooptPhaseRecord] = field(default_factory=list)
    weight_checks: list[dict[str, Any]] = field(default_factory=list)
    tokens: grader_guards.CompleteTaskTokenAccount = field(
        default_factory=grader_guards.CompleteTaskTokenAccount
    )
    best_signal: float = -math.inf
    stale: int = 0
    _dev_scores: dict[tuple[str, Path | None], Mapping[str, float]] = field(default_factory=dict)

    @property
    def patch_dir(self) -> Path | None:
        return self.patch.patch_dir if self.patch else None

    def _improve_harness(self, cycle: int) -> None:
        here = self.patch_dir
        if here is not None and here.is_dir():
            own = grader_guards.ignored_actuator_manifest_files(here)
            grader_guards.assert_no_grader_verdicts(here, split=self.split, ignore_root_files=own)
        out_dir = self.out_dir / f"cycle_{cycle:02d}" / "harness_refine"
        before = self.ledger.rollout_calls
        patch = self.refine(
            cycle=cycle,
            model_or_adapter=self.model,
            current_patch_dir=here,
            split=self.split,
            engine=self.config.harness_engine,
            out_dir=out_dir,
            ledger=self.ledger,
        )
        if patch.promoted:
            self.patch = patch
            self.first_patch_dir = self.first_patch_dir or patch.patch_dir
        self.tokens.merge(read_json(out_dir / "token_accounting.json") or {})
        made = patch.patch_dir if patch.promoted else None
        used = self.ledger.rollout_calls - before
        self.phases.append(
            CooptPhaseRecord(
                cycle, "harness_refine", None, patch.promoted, made, used, patch.reason
            )
        )

    def _on_dev(self, model: str) -> Mapping[str, float]:
        key = (model, self.patch_dir)
        if key not in self._dev_scores:
            self._dev_scores[key] = self.dev_evaluator(*key, self.split.dev_ids)
        return self._dev_scores[key]

    def _improve_weights(self, cycle: int) -> None:
        done = self.train(
            step_id=f"cycle_{cycle:02d}_weight",
            model_or_adapter=self.model,
            train_task_ids=self.split.train_ids,
            harness_patch_dir=self.patch_dir,
            budget_steps=self.config.weight_steps_per_cycle,
            out_dir=self.out_dir / f"cycle_{cycle:02d}" / "weight_step",
        )
        adapter = str(done["adapter_path"])
        keep = True
        reason = str(done.get("reason") or "")
        if self.dev_evaluator is not None:
            noise = self.config.weight_promotion_noise_floor
            must_gain = self.config.weight_promotion_require_improvement
            found = judge_on_dev(
                self.split,
                self._on_dev(self.model),
                self._on_dev(adapter),
                alpha=self.config.alpha,
                least=noise if must_gain else -noise,
                need_significance=must_gain,
            )
            keep = found.promoted
            reason = f"weight step {found.reason}"
            self.weight_checks.append({"cycle": cycle, "rolled_back": not keep, **found.to_dict()})
        if keep:
            self.model = adapter
            self.first_trained = self.first_trained or (adapter, self.patch_dir)
        signal = done.get("train_signal")
        used = int(done.get("rollouts_used") or 0)
        made = Path(adapter) if keep else None
        self.phases.append(CooptPhaseRecord(cycle, "weight_step", signal, keep, made, used, reason))
        self.ledger.consume_rollouts(used)
        if signal is not None:
            self.stale += 1
            if signal > self.best_signal + self.config.min_train_improvement:
                self.best_signal = signal
                self.stale = 0

    def run(self) -> str:
        for cycle in range(1, self.config.cycles + 1):
            self._improve_harness(cycle)
            self._improve_weights(cycle)
            if self.stale >= self.config.patience:
                return f"training_patience_exhausted (streak={self.stale}, patience={self.config.patience})"
        return f"max_cycles_reached ({self.config.cycles})"

    def train_alone(self, base_model: str) -> tuple[str, dict[str, Any]]:
        used = Counter[str]()
        for phase in self.phases:
            used[phase.kind] += phase.rollouts_used
        weight = used["weight_step"]
        harness = used["harness_refine"]
        steps = self.config.weight_steps_per_cycle * (len(self.phases) // 2)
        per_step = weight / steps if weight else None
        matched = math.ceil((weight + harness) / per_step) if per_step else steps
        done = self.train(
            step_id="matched_budget_weights_only",
            model_or_adapter=base_model,
            train_task_ids=self.split.train_ids,
            harness_patch_dir=None,
            budget_steps=matched,
            out_dir=self.out_dir / "matched_budget_weights_only",
        )
        return str(done["adapter_path"]), {
            "basis": "total_rollouts" if per_step else "weight_steps",
            "coopt_weight_rollouts": weight,
            "coopt_harness_rollouts": harness,
            "coopt_total_rollouts": weight + harness,
            "coopt_weight_steps": steps,
            "rollouts_per_weight_step": None if per_step is None else round(per_step, 4),
            "matched_steps": matched,
            "matched_rollouts_used": int(done.get("rollouts_used") or 0),
        }


def _score_arms(
    specs: Sequence[FrozenArmSpec],
    test_ids: tuple[str, ...],
    evaluate: Callable[[Sequence[FrozenArmSpec], tuple[str, ...]], Mapping[str, Mapping[str, Any]]],
) -> tuple[dict[str, CooptArmMetrics], list[str]]:
    raw = evaluate(specs, test_ids)
    scores = {s.arm_name: dict(raw[s.arm_name]["per_task_scores"]) for s in specs}
    for name, found in scores.items():
        if not all(map(math.isfinite, found.values())):
            raise ValueError(f"arm {name!r} produced non-finite test scores")
    tasks = [t for t in test_ids if all(t in arm for arm in scores.values())]
    if not tasks:
        raise ActuatorRefusal(
            f"None of the {len(test_ids)} held-back tasks could be scored in every arm. Fix the "
            "cause and run again."
        )
    partial = {"n_tasks_compared": len(tasks)} if len(tasks) < len(test_ids) else {}
    arms = {
        s.arm_name: CooptArmMetrics(
            *astuple(s),
            statistics.fmean(scores[s.arm_name][t] for t in tasks),
            scores[s.arm_name],
            {k: v for k, v in raw[s.arm_name].items() if k != "per_task_scores"} | partial,
        )
        for s in specs
    }
    return arms, tasks


def _attribute(arms: Mapping[str, CooptArmMetrics], **facts: Any) -> CooptInteractionAttribution:
    m = {name: arm.mean_avg_at_k for name, arm in arms.items()}
    base = m[ARM_BASELINE]
    harness = m[ARM_HARNESS_REFINED]
    trained = m[ARM_WEIGHT_TRAINED]
    both = m[ARM_CO_OPTIMIZED]
    adapter_only = m.get(ARM_BASE_HARNESS_TRAINED_ADAPTER)
    matched = m.get(ARM_MATCHED_BUDGET_WEIGHTS)
    return CooptInteractionAttribution(
        baseline_score=base,
        harness_refined_score=harness,
        weight_trained_score=trained,
        co_optimized_score=both,
        base_harness_trained_adapter_score=adapter_only,
        matched_budget_weights_score=matched,
        harness_path_delta=harness - base,
        weight_path_delta=both - harness,
        coopt_over_weight_trained_delta=both - trained,
        total_coopt_delta=both - base,
        interaction_term=None if adapter_only is None else both - harness - adapter_only + base,
        synergy_over_best_single_lever=None if matched is None else both - max(harness, matched),
        **facts,
    )


def run_alternating_coopt(
    *,
    config: CooptConfig,
    base_model: str,
    split: contracts.QualifiedTaskSplit,
    stage_runner: Any,
    harness_refiner: Callable[..., contracts.HarnessPatchArtifact],
    final_test_evaluator: Callable[
        [Sequence[FrozenArmSpec], tuple[str, ...]], Mapping[str, Mapping[str, Any]]
    ],
    out_dir: Path,
    ledger: BudgetLedger,
    weight_dev_evaluator: DevEvaluator | None = None,
) -> CooptReport:
    """Alternate harness refinement and training, then score the frozen arms once on test tasks."""
    contracts.check_split(split, "co-optimization", "train_ids", "dev_ids")
    if not split.test_ids:
        raise ValueError("co-optimization requires non-empty untouched split.test_ids")
    if split.test_reads != 0:
        raise ValueError(
            "untouched test split hygiene violated: expected split.test_reads == 0, got "
            f"{split.test_reads}"
        )
    if not str(base_model).strip():
        raise ValueError("base_model must be non-empty")
    base_model = str(base_model)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train = stage_runner.run_weight_step
    run = _Alternation(
        config, split, train, harness_refiner, weight_dev_evaluator, out_path, ledger, base_model
    )
    stopped = run.run()
    trained, trained_with = run.first_trained or (run.model, None)
    specs = [
        FrozenArmSpec(ARM_BASELINE, base_model),
        FrozenArmSpec(ARM_HARNESS_REFINED, base_model, run.first_patch_dir),
        FrozenArmSpec(ARM_WEIGHT_TRAINED, trained, trained_with),
        FrozenArmSpec(ARM_CO_OPTIMIZED, run.model, run.patch_dir),
    ]
    if config.evaluate_interaction_grid:
        specs.append(FrozenArmSpec(ARM_BASE_HARNESS_TRAINED_ADAPTER, run.model))
    matched_budget = None
    if config.run_matched_budget_arm:
        adapter, matched_budget = run.train_alone(base_model)
        specs.append(FrozenArmSpec(ARM_MATCHED_BUDGET_WEIGHTS, adapter))
    arms, tasks = _score_arms(specs, tuple(split.test_ids), final_test_evaluator)
    before = [arms[ARM_BASELINE].per_task_scores[task] for task in tasks]
    after = [arms[ARM_CO_OPTIMIZED].per_task_scores[task] for task in tasks]
    alpha = config.alpha
    paired = stats.continuous_paired_test(before, after, alpha=alpha)
    changed = {
        "harness_changed": run.patch is not None,
        "model_changed": run.model != base_model,
        "excluded_task_ids": tuple(task for task in split.test_ids if task not in tasks),
    }
    report = CooptReport(
        schedule=config.schedule,
        cycles_completed=len(run.phases) // 2,
        stopped_reason=stopped,
        arms=arms,
        phases=tuple(run.phases),
        attribution=_attribute(arms, **changed),
        paired_vs_baseline=paired,
        coopt_beats_baseline=stats.continuous_significant_improvement(paired, alpha=alpha),
        coopt_regressed_vs_baseline=stats.continuous_significant_regression(paired, alpha=alpha),
        adapter_path=Path(run.model) if changed["model_changed"] else None,
        harness_patch=run.patch,
        test_reads=split.test_reads + 1,
        split_digests=dict(split.split_digests),
        matched_budget=matched_budget,
        blocks_summary={"config": {"enabled_blocks": []}, "weight_promotions": run.weight_checks},
        token_accounting=run.tokens.to_dict(),
        **changed,
    )
    atomic_write_json(out_path / "coopt_report.json", report.to_dict(), sort_keys=True)
    return report

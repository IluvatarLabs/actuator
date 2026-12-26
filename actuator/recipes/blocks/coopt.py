"""``coopt`` improves an agent's harness and its model's weights in turns; ``eval_harness`` scores a
harness patch and a trained model against the base on test tasks."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any

from actuator.eval.harness_verdict import arm_efficiency
from actuator.eval.stats import ALPHA
from actuator.harness import contracts, coopt as alternating
from actuator.harness.refine import BudgetLedger, is_scored_rollout
from actuator.harness.semantic_floor import SemanticFloorGuard
from actuator.recipes.blocks import harness as agents
from actuator.recipes.blocks._common import settings_from
from actuator.recipes.blocks.harness import THREE_WAY, Plays, Refines
from actuator.recipes.blocks.train_step import LearnsFromPlay, base_model, compile_step, train
from actuator.recipes.pipeline import types as flow
from actuator.recipes.pipeline.state import Artifact, Outcome, Run, same_ref
from actuator.recipes.schema.fields import Count, checked, setting
from actuator.recipes.schema.options import File, Paths, one_of, only
from actuator.recipes.stages import StepSpec


class Alternates(Refines, LearnsFromPlay):
    """What is this block's own beside the settings of its two searches."""

    harness_rollout_budget_per_cycle: Count = setting(
        80, "Tasks it may play each time.", was=("rollout_budget", "max_rollout_calls")
    )
    max_iterations: Count = setting(4, "Rounds of the search each time.")
    switch_patience_steps: Count | None = setting(
        None, "Steps without gain before it stops; else `patience` turns."
    )
    k_test_attempts: Count = setting(3, "Tries of each test task.")
    split_mode: THREE_WAY = "three_way"
    weights_frozen: only(False, "invalid_step_option", "this step trains them") = False


class JudgesAgent(Plays):
    split: File = setting(None, "Tasks, as a split that `qualify` made.")
    k_attempts: Count = setting(3, "Tries of each task.")
    alpha: contracts.Alpha = setting(ALPHA, "Error rate of the verdict.")
    strict_gate: bool = setting(False, "Fail unless it clearly improved.")
    effort_frontier: one_of("off", "on", true="on", false="off") = setting(
        "off", "Measure it at every level of reasoning."
    )
    reasoning_effort: Annotated[str | None, checked(contracts.reasoning_control)] = setting(
        None, "How hard the model thinks; else as it was trained."
    )
    report_attribution: bool = setting(False, "Say what program and weights each added.")
    adapters: Paths = setting((), "Adapters that the model it serves has already.")


def run_coopt(run: Run, step: StepSpec, out: Path) -> Outcome:
    o = step.options
    split = agents.step_split(run, step, "train_ids", "dev_ids")
    base = base_model(run, step)
    compiled = compile_step(run, step, base)
    effort = contracts.harness_training_reasoning_effort(compiled)
    arena = agents.Arena.open(run, step, out, split.dataset, effort=effort)
    model = str((base and base.ref) or run.pipeline.model or "base")
    run.set_baseline(model)
    # How long to wait for training to improve may be given in training steps instead of cycles.
    steps = alternating.steps_each_cycle(o, step.recipe)
    waits = o.switch_patience_steps
    known = {} if waits is None else {"patience": math.ceil(waits / steps)}
    config = settings_from(alternating.CooptConfig, step, weight_steps_per_cycle=steps, **known)
    attempts = o.k_test_attempts
    with arena.guarded(step):
        surface = agents.editable_surface(step, out, split, arena.tasks)
        graders = SemanticFloorGuard(
            surface, agents.floor_controls(arena, split, model, arena.seed)
        )
        turns = _Turns(run, step, arena, base, surface, graders, config.alpha, attempts)
        report = alternating.run_alternating_coopt(
            config=config,
            base_model=model,
            split=split,
            stage_runner=SimpleNamespace(run_weight_step=turns.train),
            harness_refiner=turns.refine,
            final_test_evaluator=turns.score,
            out_dir=out,
            ledger=BudgetLedger(),
            weight_dev_evaluator=turns.on_dev if config.gate_weight_promotion else None,
        )
    run.test_reads += max(0, int(report.test_reads))
    conditions = scoring_conditions(arena, step, split, attempts)
    scored = {"report": report, "rollouts": turns.scored, "conditions": conditions}
    patch = report.harness_patch
    made = [
        Artifact("coopt_run", out / "coopt_report.json", obj=scored),
        Artifact("harness_patch", patch and Path(patch.patch_dir), obj=patch),
    ]
    if report.adapter_path is not None:
        adapter = Path(report.adapter_path)
        made.append(
            Artifact("adapter", adapter, run_dir=out, reasoning=contracts.reasoning_setting(effort))
        )
    return Outcome(
        made,
        report.attribution.to_dict(),
        kind="bundle" if report.adapter_path and report.harness_patch else "adapter",
        path=out / "coopt_report.json",
        sections=arena.facts,
        detail=f"{report.cycles_completed} cycle(s), {report.stopped_reason}",
    )


def scoring_conditions(
    arena: agents.Arena, step: StepSpec, split: Any, attempts: int, *others: StepSpec
) -> dict[str, Any]:
    guards, plugins = agents.guard_of(step, *others)
    limits = ("max_output_tokens", "temperature", "max_concurrent_containers")
    return {
        "target": asdict(arena.targets[0]),
        "split": {"digests": dict(split.split_digests or {}), "test_ids": list(split.test_ids)},
        "attempts": attempts,
        "seed": arena.seed,
        "server": "managed" if arena.managed else arena.url,
        "guard": [guards, list(plugins), arena.guard_url, not arena.injected],
        **{name: step.asked(name) for name in limits},
    }


@dataclass
class _Turns:
    run: Run
    step: StepSpec
    arena: agents.Arena
    base: Artifact | None
    surface: Any
    graders: SemanticFloorGuard
    alpha: float
    attempts: int
    scored: dict[str, list[Any]] = field(default_factory=dict)
    dev_reads: int = 0

    def train(self, *, step_id: str, model_or_adapter: str, **asked: Any) -> dict[str, Any]:
        if not asked["train_task_ids"]:
            raise flow.refusal(self.step, f"has no training tasks for its weight step {step_id!r}.")
        named = f"{self.run.pipeline.run.id}-{step_id}"
        plain = re.sub(r"[^a-zA-Z0-9_-]+", "-", f"{self.arena.targets[0].name}-{step_id}")
        lora = f"actuator-{plain[:35]}-{hashlib.sha256(named.encode()).hexdigest()[:6]}"
        compiled = compile_step(
            self.run,
            self.step,
            self.base,
            task_ids=tuple(asked["train_task_ids"]),
            harness_patch_dir=asked["harness_patch_dir"],
            init_adapter_path=flow._is_local_lora_adapter_dir(model_or_adapter),
            vllm_lora_name=lora,
        )
        steps = asked["budget_steps"]
        changes: dict[str, Any] = {"run": compiled.run.model_copy(update={"id": named})}
        if compiled.budget is not None:
            changes["budget"] = compiled.budget.model_copy(update={"steps": steps})
        compiled = compiled.model_copy(update=changes)
        try:
            done = train(self.run, self.step, compiled, asked["out_dir"])
        finally:
            control = flow.vllm_control(self.run.vllm)
            if control is not None:
                for served in flow._served_models(self.run.vllm, timeout_s=5.0) or ():
                    if str(served.get("id")).startswith(f"{lora}-v"):
                        control.unload_lora(served["id"])
        self.graders.assert_unchanged()
        path = done.artifact_path
        if done.exit_code != flow.EXIT_OK or path is None or not Path(path).exists():
            raise flow.refusal(
                self.step, f"failed in its weight step {step_id!r} (rc={done.exit_code})."
            )
        training = (done.receipt or {}).get("training") or {}
        reward = training.get("reward")
        health = training.get("grpo_health") or {}
        played = health.get("total_rollouts") or (health.get("cumulative") or {}).get("episodes")
        if not played:
            each = int(compiled.trainer_args.get("num_generations") or 4)
            played = each * int(training.get("steps") or max(1, steps))
        return {
            "adapter_path": str(path),
            "train_signal": float(reward) if contracts.finite(reward) else None,
            "rollouts_used": int(played),
            "reason": done.verdict,
        }

    def refine(self, *, cycle: int, model_or_adapter: str, ledger: Any, **asked: Any) -> Any:
        here = asked["current_patch_dir"]
        surf = replace(self.surface, editable_root=here) if here and here.is_dir() else self.surface
        config = agents.refine_config(
            self.run,
            self.step,
            engine=asked["engine"],
            rollout_budget=self.step.options.harness_rollout_budget_per_cycle,
            max_iterations=self.step.options.max_iterations,
            seed=self.arena.seed + cycle * 101,
            alpha=self.alpha,
        )
        own = BudgetLedger(
            config.rollout_budget, config.max_reflection_calls, config.max_wall_seconds
        )
        tried = (self.run, self.arena, surf, config, asked["split"], asked["out_dir"])
        try:
            with self.arena.serving(model_or_adapter, f"coopt-c{cycle}") as model:
                return agents.refine(*tried, model=model, ledger=own)
        finally:
            if own.rollout_calls:
                ledger.consume_rollouts(own.rollout_calls)

    def score(self, arms: Sequence[Any], test_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        scores: dict[str, dict[str, Any]] = {}
        seen: dict[tuple[str, str], str] = {}
        for place, arm in enumerate(arms):
            pair = (arm.model_or_adapter, same_ref(arm.harness_patch_dir))
            twin = seen.setdefault(pair, arm.arm_name)
            if twin != arm.arm_name:
                self.scored[arm.arm_name] = self.scored[twin]
                scores[arm.arm_name] = {**scores[twin], "same_as": twin}
                continue
            tested = (arm.model_or_adapter, arm.harness_patch_dir, test_ids)
            how = (f"coopt_test:{arm.arm_name}", place, self.attempts)
            played = self.arena.play_alone(*tested, *how)
            self.graders.assert_unchanged()
            self.scored[arm.arm_name] = played
            means = task_means(played)
            spent = arm_efficiency(played)
            scores[arm.arm_name] = {
                "per_task_scores": means,
                "n_rollouts": len(played),
                "infra_errors": int(spent["n_unscored"]),
                "unscored_task_ids": sorted(set(test_ids) - set(means)),
                "efficiency": spent,
            }
        return scores

    def on_dev(self, model: str, patch: Path | None, dev_ids: Sequence[str]) -> dict[str, float]:
        self.dev_reads += 1
        how = (f"coopt_wdev:{self.dev_reads}", self.dev_reads, self.step.options.k_dev_attempts)
        played = self.arena.play_alone(model, patch, dev_ids, *how)
        self.graders.assert_unchanged()
        return task_means(played)


def task_means(played: Sequence[Any]) -> dict[str, float]:
    scores: dict[str, list[float]] = {}
    for rollout in filter(is_scored_rollout, played):
        scores.setdefault(rollout.task_id, []).append(float(rollout.correctness))
    return {task: math.fsum(found) / len(found) for task, found in scores.items()}


def run_eval_harness(run: Run, step: StepSpec, out: Path) -> Outcome:
    o = step.options
    split = agents.step_split(run, step)
    adapter = run.take(step, ("adapter",))
    patch = run.take(step, ("harness_patch",), ("patch",))
    coopts = [s for s in run.earlier if s.kind == "coopt" and s.id in run.sources(step)]
    coopt = coopts[0] if len(coopts) == 1 else None
    listed = () if step.inputs else o.adapters
    trained = agents.trained_reasoning([adapter] if adapter else [run.at(path) for path in listed])
    effort = contracts.reasoning_effort_for(trained)
    if o.reasoning_effort is not None:
        effort = contracts.reasoning_control(o.reasoning_effort)
    arena = agents.Arena.open(run, step, out, split.dataset, split.test_ids, effort)
    base = str(o.model or run.pipeline.model or "base")
    candidate = adapter.ref if adapter else base
    settings = {
        "alpha": o.alpha,
        "trained_reasoning": trained,
        "evaluated_reasoning": contracts.reasoning_setting(effort),
        "split_digests": split.split_digests,
    }
    attempts = o.k_attempts
    pair = agents.Pair(arena, split.test_ids, base, agents.applied(patch), attempts, settings)
    others = (coopt,) if coopt else ()
    ran = run.of_step(coopt.id, ("coopt_run",)) if coopt else None
    played = None
    if (
        ran
        and o.effort_frontier == "off"
        and len(arena.targets) == 1
        and scoring_conditions(arena, step, split, attempts, *others) == ran.obj["conditions"]
    ):
        arms = dict(ran.obj["report"].arms)
        before = arms.pop(alternating.ARM_BASELINE)
        if same_ref(before.model_or_adapter) == same_ref(base):
            wanted = (same_ref(candidate), same_ref(pair.patch))
            for name in sorted(arms, key=lambda n: n != alternating.ARM_CO_OPTIMIZED):
                arm = arms[name]
                if (same_ref(arm.model_or_adapter), same_ref(arm.harness_patch_dir)) == wanted:
                    rolls = ran.obj["rollouts"]
                    played = (rolls[alternating.ARM_BASELINE], rolls[name])
                    break
    if played is not None:
        verdict = pair.judge(*played, test_reads=max(1, run.test_reads))
    else:
        efforts = () if o.effort_frontier == "off" else ("low", "medium", "high")
        run.test_reads += 1
        with arena.guarded(step, *others), arena.serving(candidate, "eval-cand") as served:
            verdict = pair.play(served, out, efforts=efforts, test_reads=run.test_reads)
    if o.report_attribution and ran is not None:
        verdict = agents.describing(verdict, attribution=ran.obj["report"].attribution.to_dict())
    flow.write_json(out / "verdict.json", verdict.to_dict())
    scored = [a.key for a, used in ((adapter, adapter), (patch, pair.patch)) if a and used]
    facts = {"scored": tuple(scored), "reasoning": trained, "obj": verdict}
    metrics = {
        **verdict.to_dict(),
        "evaluated_model": same_ref(adapter.ref) if adapter else None,
        "evaluated_patch_dir": str(pair.patch) if pair.patch else None,
    }
    moved = f"{verdict.base_avg_at_k:.3f} -> {verdict.candidate_avg_at_k:.3f}"
    return Outcome(
        [Artifact("verdict", out / "verdict.json", **facts)],
        metrics,
        sections=arena.facts,
        stage=verdict.verdict,
        detail=f"avg@{attempts}: {moved}",
    )

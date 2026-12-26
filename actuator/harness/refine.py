"""Harness refinement by GEPA or online SkillOpt: search on practice tasks, promote on tuning ones."""

from __future__ import annotations

import dataclasses
import importlib
import itertools
import json
import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field
from pydantic.dataclasses import dataclass as checked

from actuator.audit.spend import SpendError
from actuator.errors import ActuatorRefusal, addon_missing, install_command
from actuator.eval.providers import estimate_token_count
from actuator.eval.stats import significant_regression
from actuator.harness import _refine_runtime as runtime, contracts, grader_guards
from actuator.harness._refine_runtime import (
    DEFAULT_SKILL_MAX_TOKENS as DEFAULT_SKILL_MAX_TOKENS,
    DEFAULT_SKILL_MIN_TOKENS as DEFAULT_SKILL_MIN_TOKENS,
    BudgetExhaustedError,
    BudgetLedger,
    GateOutcome,
    ReflectionLMConfig as ReflectionLMConfig,
    RolloutInfraFailure,
    check_infra_failures as check_infra_failures,
    is_scored_rollout,
    validate_reflection_credentials as validate_reflection_credentials,
)
from actuator.harness.semantic_floor import (
    SemanticFloorGuard,
    SemanticFloorViolation,
    editable_path,
)
from actuator.io.atomic import atomic_write_json
from actuator.recipes.schema.fields import option
from actuator.recipes.schema.options import one_of

GEPA_MERGE_MIN_BILLIONS = 8.0
_TRIES_TO_SCORE = 3
_EPS = 1e-6
_ON_TUNING = "checking a harness change on the tuning tasks"
_UNDECIDED = "no harness change was decided on, because the budget ran out first: "


@checked(frozen=True)
class RefineConfig(runtime.SkillSearchConfig):
    engine: Annotated[one_of("gepa", "skillopt"), option("How it searches.")] = "gepa"
    model_param_billions: Annotated[
        float | None, option("Size of the model, which decides whether GEPA joins versions.")
    ] = None
    enable_merge: Annotated[bool | None, option("GEPA: join two good versions.")] = None
    rollout_budget: Annotated[
        contracts.Count, option("Tasks it may play.", was=("max_rollout_calls",))
    ] = 120
    max_reflection_calls: Annotated[int, option("Times it may ask the stronger model.")] = 20
    max_wall_seconds: Annotated[contracts.Seconds, option("Seconds it may take.")] = 1800.0
    k_dev_attempts: Annotated[contracts.Count, option("Tries of each dev task.")] = 3
    k_train_attempts: Annotated[contracts.Count, option("Tries of each training task.")] = 1
    baseline_noise_repeats: Annotated[
        contracts.Count, option("Times the program is measured as it is.")
    ] = 2
    max_dev_tasks: Annotated[contracts.Count | None, option("Dev tasks at most.")] = None
    minibatch_size: Annotated[contracts.Count, option("Training tasks of each round.")] = 3
    max_iterations: Annotated[contracts.Count, option("Rounds of the search.")] = 6
    seed: int = 42
    objective: Annotated[str, option("What a change should improve.")] = (
        "Improve generalizable agent problem-solving reliability and tool discipline "
        "on unseen tasks without referencing specific task IDs, benchmarks, or test paths."
    )
    background: Annotated[str, option("What it must know and keep to.")] = (
        f"Edit only general workflow instructions or reusable skills. {runtime.NEVER_SAY}"
    )
    require_execution_evidence: Annotated[
        bool, option("Learn only from tries whose steps were recorded.")
    ] = False
    scheduler_mode: Annotated[
        Literal["standard", "fork_and_flush", "forgetting"],
        option("SkillOpt: how versions follow each other."),
    ] = "standard"
    fork_branches: Annotated[contracts.Count, option("SkillOpt: versions at each fork.")] = 2
    fork_checkpoints: Annotated[
        tuple[Annotated[float, Field(gt=0, lt=1)], ...],
        option("SkillOpt: shares of the search after which it forks."),
    ] = (0.33, 0.66)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.engine == "gepa" and self.scheduler_mode != "standard":
            raise ValueError(
                f"scheduler_mode={self.scheduler_mode!r} is only supported with engine='skillopt'"
            )


@dataclasses.dataclass
class _Search:
    config: RefineConfig
    gate: runtime.CandidateGate
    ledger: BudgetLedger
    task_dirs: Mapping[str, Path]
    served: Mapping[str, Any]
    runner: Any
    proposer: Callable[..., Any] | None
    reflect: runtime.ReflectionLM | None
    seed_texts: dict[str, str]
    tokens: grader_guards.CompleteTaskTokenAccount = dataclasses.field(
        default_factory=grader_guards.CompleteTaskTokenAccount
    )
    tried: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    dev: dict[str, float] = dataclasses.field(default_factory=dict)
    noise_floor: float = 0.0
    fatal: Exception | None = None

    @property
    def split(self) -> contracts.QualifiedTaskSplit:
        return self.gate.split

    @property
    def dev_rollouts(self) -> int:
        return len(self.split.dev_ids) * self.config.k_dev_attempts

    def redacted(self, text: str) -> str:
        return grader_guards.redact_grader_verdict_tokens(text, split=self.split)

    def run(
        self, tasks: Sequence[str], attempts: int, patch: Path, *, seed: int, group: str, what: str
    ) -> tuple[dict[str, float], Sequence[contracts.RolloutResult]]:
        self.ledger.consume_rollouts(len(tasks) * attempts)
        todo = {task: Path(self.task_dirs[task]) for task in tasks}
        seeds = {"seed": self.config.seed + seed, "stride": 1009}
        how = {**self.served, **seeds, "attempts": attempts, "harness_patch_dir": patch}
        results = contracts.play(self.runner, todo, group, **how)
        self.ledger.record_outcomes(results, what=what)
        scored: list[dict[str, float]] = []
        for result in results:
            spent = result.output_tokens or estimate_token_count(result.final_text)
            if is_scored_rollout(result):
                done = int(result.correctness >= 1.0 - _EPS)
                self.tokens.record(selection=spent, completed_tasks=done)
                scored.append({result.task_id: float(result.correctness)})
            else:
                self.tokens.record(failures=spent)
        return runtime.mean_scores(scored, tasks), results

    def check(
        self, files: dict[str, str], since: Mapping[str, str], *, seed: int, group: str
    ) -> GateOutcome:
        config = self.config
        dev = self.split.dev_ids
        tries = config.k_dev_attempts
        return self.gate.check(
            files,
            self.dev,
            lambda stage: self.run(dev, tries, stage, seed=seed, group=group, what=_ON_TUNING),
            noise_floor=self.noise_floor,
            used_since=since if config.require_execution_evidence else None,
        )

    def remember(
        self, number: int, outcome: GateOutcome, files: Sequence[str], named: str = ""
    ) -> str:
        why = self.redacted(outcome.reason)
        before = self.dev
        after = outcome.dev
        hoped = sorted(task for task, score in before.items() if score < 1.0 - _EPS)
        fixed = [task for task in hoped if after.get(task, 0.0) > before[task] + _EPS]
        attempt = {
            "what": why,
            "files": list(files),
            "predicted": hoped,
            "fixed": fixed,
            "missed": [task for task in hoped if task not in fixed] if after else [],
            "passed": sum(score >= 1.0 - _EPS for score in after.values()),
            "total": len(after),
            "accepted": outcome.promoted,
            "status": "evaluated" if after else "not_evaluated",
        }
        kind = "gepa_cand" if self.config.engine == "gepa" else "skillopt_iter"
        name = outcome.rejected_as or named
        idea = {"id": f"{kind}_{number}", "name": name, "opened_round": number}
        self.tried.append({**idea, "attempts": [attempt]})
        atomic_write_json(self.gate.out_dir / "sim_memory.json", self.tried, sort_keys=True)
        return why

    def tried_so_far(self) -> str:
        lines: list[str] = []
        for idea in self.tried[-8:]:
            tried = idea["attempts"][0]
            label = "ACCEPTED" if tried["accepted"] else "REJECTED"
            scored = f" | passed={tried['passed']}/{tried['total']} fixed={len(tried['fixed'])} "
            scored += f"missed={len(tried['missed'])}"
            if not tried["total"]:
                label += " / not_evaluated"
                scored = ""
            lines.append(
                f"- [{label}] {idea['id']} ({idea['name']}, opened={idea['opened_round']}): "
                f"{tried['what']} | files=[{', '.join(tried['files']) or 'none'}]{scored}"
            )
        title = "SIM root-cause ledger (do not repeat falsified hypotheses):"
        return self.redacted("\n".join([title, *lines])) if lines else ""

    def ask(self, prompt: str | Sequence[Mapping[str, Any]]) -> str:
        if self.fatal:
            raise self.fatal
        try:
            self.refuse_verdicts(prompt, f"{self.config.engine}_reflection_prompt")
            self.tokens.record(authorship=estimate_token_count(str(prompt)))
            reply = self.reflect(prompt)
        except (runtime.ReflectionReplyError, SpendError) as exc:
            self.fatal = exc
            raise
        self.tokens.record(authorship=estimate_token_count(reply))
        return reply

    def refuse_verdicts(self, text: str | Sequence[Mapping[str, Any]], context: str) -> None:
        try:
            grader_guards.assert_no_grader_verdicts_in_text(text, split=self.split, context=context)
        except grader_guards.GraderLeakError as exc:
            self.fatal = exc
            raise

    def feedback(self, results: Sequence[contracts.RolloutResult]) -> str:
        notes = {
            "agent": " note='the agent ran out of time; the task was graded as it left it'",
            "verifier": " note='the task's checker ran out of time on what the agent left, so it "
            "scored 0'",
        }
        lines: list[str] = []
        for number, result in enumerate(results, 1):
            said = self.redacted((result.final_text or "").strip().replace("\n", " ")[:240])
            lines.append(
                f"Episode {number}: status={'PASS' if result.correctness >= 1.0 else 'FAIL'} "
                f"correctness={result.correctness:.2f} tool_calls={result.n_tool_calls} "
                f"guard_blocks={result.guard_blocks}{notes.get(result.timed_out or '', '')} "
                f"summary={said!r}"
                if is_scored_rollout(result)
                else f"Episode {number}: status=NOT_SCORED (failed on this computer before a "
                "score, not by the agent; ignore it) cause="
                f"{self.redacted(runtime.infra_cause(result))!r}"
            )
        return "\n".join(lines)


def _gepa_score(
    search: _Search, files: dict[str, str], task: str, numbers: Iterator[int], stop: Callable
) -> tuple[float, dict[str, Any]]:
    if files == search.seed_texts and task in search.dev:
        cached = {"Feedback": "baseline cached dev score", "semantic_floor_passed": True}
        return search.dev[task], cached
    if not stop():
        held = search.gate.holds_floor(files)
        if not held.passed:
            why = search.redacted(f"Rejected by Behavioral Semantic Floor: {held.reason}")
            return 0.0, {"Feedback": why, "semantic_floor_passed": False}
    attempts = search.config.k_train_attempts
    causes: dict[str, None] = {}
    for _ in range(_TRIES_TO_SCORE):
        if stop():
            return 0.0, {"Feedback": "budget exhausted or reserved for final dev gate"}
        number = next(numbers)
        group = f"gepa_eval_{number}"
        what = "trying harness changes"
        with search.gate.staged(files) as stage:
            scores, results = search.run(
                [task], attempts, stage, seed=number * 97, group=group, what=what
            )
        if task in scores:
            feedback = search.feedback(results)
            return scores[task], {"Feedback": feedback, "semantic_floor_passed": True}
        causes.update(dict.fromkeys(map(runtime.infra_cause, results)))
    raise RolloutInfraFailure(
        f"Task {task} could not be scored on this computer in {_TRIES_TO_SCORE * attempts} tries "
        f"({'; '.join(list(causes)[:2])}). Fix the cause and run again."
    )


def _gepa_candidates(search: _Search, gepa: Any) -> list[tuple[dict[str, str], dict[str, str]]]:
    config = search.config
    split = search.split
    need = search.dev_rollouts + config.k_train_attempts
    left = search.ledger.remaining_rollouts()
    numbers = itertools.count(1)
    if not search.ledger.can_spend(need):
        return []

    def stop(_state: Any = None) -> bool:
        return search.fatal is not None or not search.ledger.can_spend(need)

    def score(candidate: dict[str, str], example: Any) -> tuple[float, dict[str, Any]]:
        task = str(example)
        if task not in {*split.train_ids, *split.dev_ids}:
            raise ValueError(f"GEPA evaluator refused out-of-split task_id={task!r}")
        try:
            return _gepa_score(search, candidate, task, numbers, stop)
        except BudgetExhaustedError as exc:
            return 0.0, {"Feedback": f"budget exhausted: {exc}"}
        except (RolloutInfraFailure, SemanticFloorViolation) as exc:
            search.fatal = exc
            return 0.0, {"Feedback": "stopped: this run can no longer score anything"}

    def propose(files: dict[str, str], examples: Any, names: list[str]) -> dict[str, str]:
        if search.fatal:
            raise search.fatal
        search.refuse_verdicts(json.dumps(examples, default=str), "gepa_proposer_dataset")
        search.ledger.consume_reflection()
        proposed = search.proposer(files, examples, names)
        if not isinstance(proposed, Mapping):
            return {}
        surface = search.gate.surface
        return {editable_path("GEPA proposal", n, surface): str(t) for n, t in proposed.items()}

    merge = config.enable_merge
    if merge is None:
        merge = (config.model_param_billions or 0.0) > GEPA_MERGE_MIN_BILLIONS
    calls = config.rollout_budget if left is None else left - search.dev_rollouts
    found = gepa.optimize_anything(
        seed_candidate=dict(search.seed_texts),
        evaluator=score,
        dataset=list(split.train_ids),
        valset=list(split.dev_ids),
        objective=config.objective,
        background=config.background,
        config=gepa.GEPAConfig(
            engine=gepa.EngineConfig(
                max_metric_calls=max(1, calls // config.k_train_attempts),
                max_candidate_proposals=config.max_iterations,
                parallel=False,
                seed=config.seed,
                raise_on_exception=False,
                display_progress_bar=False,
                use_cloudpickle=False,
            ),
            reflection=gepa.ReflectionConfig(
                reflection_minibatch_size=min(config.minibatch_size, len(split.train_ids)),
                reflection_lm=search.ask,
                custom_candidate_proposer=propose if search.proposer else None,
            ),
            merge=gepa.MergeConfig() if merge else None,
            stop_callbacks=[stop],
        ),
    )
    if search.fatal:
        raise search.fatal
    tried = zip(found.val_aggregate_scores, found.candidates, found.parents)
    return [
        (dict(files), dict(found.candidates[parents[0]]))
        for _, files, parents in sorted(tried, key=lambda candidate: -candidate[0])
        if runtime.changed_files(search.seed_texts, files)
    ]


def _refine_with_gepa(
    search: _Search, writer: runtime.PatchWriter, gepa: Any
) -> contracts.HarnessPatchArtifact:
    seeds = search.seed_texts
    last: GateOutcome | None = None
    for index, (files, parent) in enumerate(_gepa_candidates(search, gepa)):
        group = f"gepa_dev_gate_{index}"
        try:
            outcome = search.check(files, seeds, seed=70001 + index * 1013, group=group)
        except BudgetExhaustedError as exc:
            return writer.unpromoted(last, _UNDECIDED + str(exc))
        changed = runtime.changed_files(seeds if outcome.dev else parent, files)
        search.remember(index + 1, outcome, changed, "gepa_dev_gate")
        if outcome.promoted:
            return writer.publish(files, outcome, **_spent(search))
        if last is None or outcome.decision or not last.decision:
            last = outcome
    return writer.unpromoted(last)


class _SkillRounds:
    def __init__(self, search: _Search) -> None:
        self.search = search
        purpose = "You are refining a reusable markdown skill for an AI coding/tool agent."
        self.editor = runtime.SkillEditor(
            search.gate, search.ledger, purpose, search.proposer, search.ask
        )
        self.edited = [self.editor.path]
        self.files = dict(search.seed_texts)
        self.notes: list[str] = []
        self.forks = list(enumerate(search.config.fork_checkpoints))
        self.outcome: GateOutcome | None = None

    def _propose(self, heading: str, feedback: str, notes: Sequence[str] = ()) -> dict[str, str]:
        if self.search.proposer is not None:
            self.search.tokens.record(authorship=estimate_token_count(feedback))
        return self.editor.propose(self.files, heading, feedback, feedback, notes)

    def _keep(self, files: dict[str, str], outcome: GateOutcome) -> None:
        self.files = files
        self.search.dev = dict(outcome.dev)
        self.outcome = outcome

    def _fork(self, checkpoint: int) -> None:
        passed: list[tuple[float, dict[str, str], GateOutcome]] = []
        for branch in range(self.search.config.fork_branches):
            feedback = f"fork_checkpoint={checkpoint} branch={branch} (flushed history)"
            seed = (checkpoint + 1) * 60000 + branch * 1009
            group = f"skillopt_fork_{checkpoint}_{branch}"
            try:
                files = self._propose("Fresh Branch Context", feedback)
                outcome = self.search.check(files, self.files, seed=seed, group=group)
            except runtime.ProposalRejected:
                continue
            except BudgetExhaustedError:
                break
            if outcome.promoted:
                passed.append((outcome.decision.dev_score_after, files, outcome))
        if passed:
            _, files, outcome = max(passed, key=lambda branch: branch[0])
            self._keep(files, outcome)

    def round(self, index: int) -> bool:
        search = self.search
        config = search.config
        if config.scheduler_mode == "forgetting":
            self.notes.clear()
        progress = (index + 1) / config.max_iterations + _EPS
        due = next((fork for fork in self.forks if progress >= fork[1]), None)
        if due and config.scheduler_mode == "fork_and_flush":
            self.forks.remove(due)
            self._fork(due[0])
            self.notes.clear()
        tasks = search.split.train_ids
        attempts = config.k_train_attempts
        size = min(config.minibatch_size, len(tasks))
        batch = [tasks[(index * config.minibatch_size + n) % len(tasks)] for n in range(size)]
        if not search.ledger.can_spend(size * attempts + search.dev_rollouts):
            return True
        group = f"skillopt_train_{index}"
        what = "trying the harness on practice tasks"
        with search.gate.staged(self.files) as stage:
            _, runs = search.run(batch, attempts, stage, seed=index * 10007, group=group, what=what)
        tried = [note for note in (*self.notes[-3:], search.tried_so_far()) if note]
        try:
            files = self._propose("Recent Rollout Feedback", search.feedback(runs), tried)
        except runtime.ProposalRejected as exc:
            self.notes.append(f"iteration {index + 1}: {exc}")
            if exc.kind != "no_change":
                failed = contracts.SemanticFloorResult.failed("")
                rejected = GateOutcome(failed, rejected_as=exc.kind, reason=self.notes[-1])
                search.remember(index + 1, rejected, self.edited)
            return False
        group = f"skillopt_dev_{index}"
        outcome = search.check(files, self.files, seed=(index + 1) * 30011, group=group)
        why = search.remember(index + 1, outcome, self.edited, "skillopt_dev_gate")
        if outcome.promoted:
            self._keep(files, outcome)
            return False
        if outcome.rejected_as == "semantic_floor_rejection":
            why = f"semantic floor rejected ({why})"
        self.notes.append(f"iteration {index + 1}: {why}")
        if self.outcome is None or (outcome.decision and not self.outcome.decision):
            self.outcome = outcome
        return False

    def finish(self, writer: runtime.PatchWriter) -> contracts.HarnessPatchArtifact:
        search = self.search
        runtime.run_rounds(self.round, rounds=search.config.max_iterations, ledger=search.ledger)
        best = self.outcome
        spent = search.ledger.reached() if best is None else None
        if spent:
            return writer.unpromoted(None, _UNDECIDED + spent)
        patch = None
        if best is not None and best.promoted:
            patch = writer.publish(self.files, best, **_spent(search))
        return patch or writer.unpromoted(best)


def _spent(search: _Search) -> dict[str, Any]:
    return {"budget": search.ledger.to_dict(), "token_accounting": search.tokens.to_dict()}


def _tuning_split(
    config: RefineConfig, split: contracts.QualifiedTaskSplit
) -> contracts.QualifiedTaskSplit:
    cap = config.max_dev_tasks
    if cap is None:
        return split
    total = len(split.dev_ids)
    dev = split.dev_ids
    if total > cap:
        dev = tuple(sorted(random.Random(config.seed).sample(sorted(dev), cap)))
    alpha = config.alpha
    worst = (n for n in range(1, 999) if significant_regression(better=0, worse=n, alpha=alpha))
    enough = next(worst, 999)
    if config.require_statistical_significance and cap < enough:
        small = total < enough
        itself = f" (the split itself also has only {total} dev tasks)" if small else ""
        provide = f" and provide at least {enough} dev tasks" if small else ""
        raise ActuatorRefusal(
            f"Harness refinement with max_dev_tasks={cap} caps tuning at {len(dev)} tasks{itself}, "
            f"which cannot reach statistical significance at alpha={alpha} (requires at least "
            f"{enough} tuning tasks). Raise max_dev_tasks to at least {enough}{provide} or set "
            "require_statistical_significance: false."
        )
    return dataclasses.replace(split, dev_ids=dev)


def _load_engine(config: RefineConfig, *, own_proposer: bool) -> Any:
    module = "gepa.optimize_anything" if config.engine == "gepa" else "skillopt.optimizer.skill"
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError:
        if config.engine == "skillopt" and own_proposer:
            return None
        name = "GEPA harness" if config.engine == "gepa" else "Online skillopt"
        command = install_command("optimize")
        why = f"{name} refinement requires the optional 'optimize' add-on. Install it with: "
        facts = {"command": command, "in_app": False, "engine": config.engine}
        raise addon_missing(f"{why}{command}", "optimize", **facts) from None


def refine_harness(
    *,
    config: RefineConfig,
    surface: contracts.HarnessSurface,
    target: contracts.HarnessTarget,
    split: contracts.QualifiedTaskSplit,
    task_dirs: Mapping[str, Path],
    rollout_runner: Any,
    semantic_floor: SemanticFloorGuard,
    out_dir: Path,
    llm_url: str = "http://127.0.0.1:8000/v1",
    model_name: str = "",
    guard_url: str | None = None,
    baseline_guard_block_rate: float | None = None,
    ledger: BudgetLedger | None = None,
    proposer_fn: Callable[..., Any] | None = None,
    reflection_lm_fn: runtime.ReflectionLM | None = None,
) -> contracts.HarnessPatchArtifact:
    """Improve editable harness files on train/dev and publish ``out_dir/harness_patch``."""
    root = Path(surface.editable_root).resolve()
    own = grader_guards.ignored_actuator_manifest_files(
        root, allowlisted_paths=surface.allowlisted_paths
    )
    grader_guards.assert_no_grader_verdicts(root, split=split, ignore_root_files=own)
    contracts.check_split(split, "harness refinement", "train_ids", "dev_ids")
    tuning = _tuning_split(config, split)
    ledger = ledger or BudgetLedger(
        config.rollout_budget, config.max_reflection_calls, config.max_wall_seconds
    )
    final = config.k_dev_attempts * len(tuning.dev_ids)
    baseline = config.baseline_noise_repeats * final
    batch = min(config.minibatch_size, len(split.train_ids)) if config.engine == "skillopt" else 1
    search_n = batch * config.k_train_attempts
    needed = baseline + final + search_n
    left = ledger.remaining_rollouts()
    if left is not None and left < needed:
        raise ActuatorRefusal(
            f"Harness refinement needs at least {needed} rollouts for {len(tuning.dev_ids)} tuning "
            f"tasks ({baseline} baseline, {final} reserved for dev gate, {search_n} search), but "
            f"only {left} rollouts remain."
        )
    engine = _load_engine(config, own_proposer=proposer_fn is not None)
    what_lm = f"{config.engine} harness refinement"
    reflect = (
        None
        if proposer_fn
        else runtime.reflection_model(what_lm, config.reflection_lm, reflection_lm_fn, ledger)
    )
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "sim_memory.json").unlink(missing_ok=True)
    ids = (*split.train_ids, *split.dev_ids, *split.test_ids)
    rate = baseline_guard_block_rate
    gate = runtime.CandidateGate(
        surface, semantic_floor, tuning, ids, config, out_path, "refinement", rate
    )
    writer = runtime.PatchWriter(gate, config.engine)
    model = model_name or target.model
    served = {"harness": target, "llm_url": llm_url, "model_name": model, "guard_url": guard_url}
    seeds = runtime.read_surface_texts(surface)
    args = (config, gate, ledger, task_dirs, served, rollout_runner, proposer_fn, reflect, seeds)
    search = _Search(*args)
    skill_rounds = _SkillRounds(search) if config.engine == "skillopt" else None
    gate.baseline_block_rate()
    dev = tuning.dev_ids
    tries = config.k_dev_attempts
    what = "measuring the starting harness on the tuning tasks"
    try:
        runs = [
            search.run(dev, tries, root, seed=n * 5003, group=f"baseline_dev_{n}", what=what)[0]
            for n in range(config.baseline_noise_repeats)
        ]
        empty = RolloutInfraFailure(
            "No tuning task could be scored with the starting harness on this computer. Fix "
            "the cause and run again."
        )
        search.dev, search.noise_floor = runtime.measure_baseline_dev(
            runs, dev, minimum=config.min_noise_floor, empty_error=empty
        )
        writer.dev_before = search.dev
        return (
            skill_rounds.finish(writer)
            if skill_rounds
            else _refine_with_gepa(search, writer, engine)
        )
    except BudgetExhaustedError as exc:
        return writer.unpromoted(None, f"budget exhausted during baseline dev evaluation: {exc}")
    finally:
        atomic_write_json(
            out_path / "token_accounting.json", search.tokens.to_dict(), sort_keys=True
        )

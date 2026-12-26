"""Agent runs on a task set, as every harness step makes them, and the ``harness_refine`` block."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from actuator.adapters.trl.harbor_openenv import HarborOpenEnvBridge
from actuator.errors import ActuatorRefusal
from actuator.eval.harness_verdict import evaluate_harness_verdict, read_trained_reasoning
from actuator.harness import contracts
from actuator.harness.guard_proxy import GuardProxyServer, ToolCallGuard
from actuator.harness.hygiene import default_max_concurrent_containers, run_verifier_hygiene
from actuator.harness.qualify import extract_trace_dir_causes
from actuator.harness.refine import RefineConfig, check_infra_failures, refine_harness
from actuator.harness.semantic_floor import (
    SemanticFloorGuard,
    SemanticFloorViolation,
    assert_surface_disjoint,
)
from actuator.harness.task_sets import task_folders
from actuator.recipes.blocks._common import Reflects, names_in, reflection_config, settings_from
from actuator.recipes.contracts import CompatFinding, refuse
from actuator.recipes.registry import load
from actuator.recipes.schema.fields import Count, Positive, Text, setting
from actuator.recipes.schema.options import File, NameList, Options, Paths, only
from actuator.recipes.pipeline import types as flow
from actuator.recipes.pipeline.state import Artifact, Outcome, Run
from actuator.recipes.stages import PipelineRecipe, StepSpec

_STARTING_FILES = {
    "system_prompt.md": "# Agent System Prompt\n\nSolve each task accurately, inspect files before "
    "editing, and verify changes with targeted commands.\n",
    "skills/harness_skill.md": "# Reusable Task Skill\n\n1. Read the layout and requirements.\n"
    "2. Make minimal, well-structured changes.\n3. Run relevant checks before finishing.\n",
    "tool_rules.yaml": "max_consecutive_errors: 3\nprefer_targeted_reads: true\n",
    "compaction_config.json": json.dumps({"max_turns_before_compact": 20}, indent=2) + "\n",
}


# The settings class each search is built from.
_SEARCHES = {
    "coopt": "actuator.harness.coopt:CooptConfig",
    "harness_refine": "actuator.harness.refine:RefineConfig",
    "skillopt_sleep": "actuator.harness.skillopt_sleep:SkillOptSleepConfig",
    "trace_repair": "actuator.harness.trace_repair:TraceRepairConfig",
}
THREE_WAY = only(
    "three_way",
    "coopt_missing_test_split",
    "tuning uses up the training and the dev tasks, so the verdict needs untouched ones",
)


class Serves(Options):
    """What a block takes whose answers come from a vLLM server."""

    llm_url: Text | None = setting(None, "Address of a model server that is up already.")
    max_output_tokens: Count | None = setting(None, "Longest answer.")
    vllm_gpu_memory_utilization: Annotated[Positive, Field(le=1)] | None = setting(
        None, "Share of a GPU that vLLM may take."
    )
    vllm_max_model_length: Count | None = setting(None, "Longest prompt and answer vLLM serves.")
    vllm_tool_call_parser: Text | None = setting(None, "How vLLM reads tool calls.")


class Plays(Serves):
    """What a block takes that lets an agent program play tasks in containers."""

    harness: Text | None = setting(None, "Agent program; else that of the pipeline, or `pi`.")
    harnesses: NameList = setting((), "Several agent programs.")
    sandbox: Text = setting("docker", "What runs the containers.")
    max_concurrent_containers: Count | None = setting(None, "Tasks played at a time.")
    agent_step_limit: Count = setting(30, "Turns one try may take.")
    agent_timeout_sec: Positive = setting(600.0, "Seconds one try may take.", was=("timeout_sec",))
    guard: bool | None = setting(None, "Stop an agent that touches its own tests.")
    guard_plugins: NameList | None = setting(None, "More checks for the guard.")


class Edits(Reflects):
    """What a search over an agent program may edit, and how a change must hold up."""

    editable_root: File = setting(None, "Folder it may edit.")
    editable_paths: Paths = setting((), "Files it may edit.", was=("allowlisted_paths",))
    readonly_floor_paths: Paths = setting((), "Files that must stay as they are.")
    evaluator_paths: Paths = setting((), "Files of the evaluator, which stay.")
    guard_paths: Paths = setting((), "Files of the guard, which stay.")
    shipgate_paths: Paths = setting((), "Files of the ship gate, which stay.")
    verifier_paths: Paths = setting((), "Files of the verifiers, which stay.")
    surface: File = setting(None, "The parts it may edit, by name.")
    semantic_floor: only(
        True,
        "missing_semantic_floor_battery",
        "three control tasks show that a changed agent program still does its job",
    ) = setting(True, "Three control tasks must still pass.")


class Refines(Edits, Plays):
    split: File = setting(None, "Tasks, as a split that `qualify` made.")
    weights_frozen: only(True, "invalid_step_option", "a `coopt` step trains weights too") = True
    mode: only("online", "invalid_step_option", "`skillopt_sleep` learns from old runs") = "online"


def problems(step: Any) -> Iterator[CompatFinding]:
    proposes = step.options.reflection_model or os.environ.get("ACTUATOR_REFLECTION_MODEL")
    if step.kind != "trace_repair" and not (proposes or step.asked.can_reflect):
        yield refuse(
            "reflection_model_required",
            f"{step.named} needs a model that proposes the changes, and none is named.",
            "Set `reflection_model`, or give `--reflection-model` or `ACTUATOR_REFLECTION_MODEL`.",
        )
    try:
        settings_from(load(_SEARCHES[step.kind]), step.spec) if step.spec else None
    except ActuatorRefusal as exc:
        yield refuse("search_settings_invalid", str(exc), "Correct that setting, or leave it out.")
    o = step.options
    if step.kind == "trace_repair" or not (o.editable_root or o.surface or o.readonly_floor_paths):
        return
    try:
        assert_surface_disjoint(contracts.HarnessSurface.named(o))
    except SemanticFloorViolation as exc:
        outside = "escap" in str(exc)
        yield refuse(
            f"harness_surface_{'escape' if outside else 'overlap'}",
            str(exc),
            "Name only files inside `editable_root` in `editable_paths`."
            if outside
            else "Keep the files that judge the search outside `editable_root`.",
        )


def step_split(
    run: Run, step: StepSpec, *needed: str, newest: bool = True, optional: bool = False
) -> Any:
    made = run.latest("qualified_split") if newest else None
    named = step.config.get("split")
    found = run.source(step, ("qualified_split",), ("split",), named=named, newest=made)
    if found is None:
        if optional:
            return None
        raise flow.refusal(step, "requires a qualified_split input.")
    try:
        saved = found.obj or flow.read_json(found.path) or {}
        split = contracts.QualifiedTaskSplit.from_dict(saved) if isinstance(saved, dict) else saved
    except (KeyError, TypeError):
        why = f"cannot read a task split from {found.ref}; name a file that a `qualify` step wrote."
        raise flow.refusal(step, why, input="split") from None
    for ids in needed:
        if not getattr(split, ids):
            if split.infra_failed_ids and not split.infra_failure_causes and found.path:
                causes = extract_trace_dir_causes(
                    found.path.parent / "traces", split.infra_failed_ids
                )
                if causes:
                    split = replace(split, infra_failure_causes=causes)
            raise contracts.empty_split_refusal(
                split, what=f"step {step.id!r} ({step.kind})", missing=ids
            )
    return split


def harness_names(pipeline: PipelineRecipe, step: StepSpec, unnamed: str = "pi") -> list[str]:
    named = step.asked("harnesses") or step.asked("harness") or pipeline.harness or unnamed
    return list(dict.fromkeys(names_in(named)))


def guard_of(*steps: StepSpec) -> tuple[bool, tuple[str, ...]]:
    def said(name: str) -> Any:
        return next((v for v in (step.asked(name) for step in steps) if v is not None), None)

    return bool(said("guard")), names_in(said("guard_plugins"))


def trained_reasoning(adapters: Sequence[Artifact]) -> dict[str, Any] | None:
    found = [a.reasoning if a.step_id else read_trained_reasoning(a.ref) for a in adapters]
    return contracts.combine_reasoning(found) if found else None


@dataclass
class Arena:
    tasks: Mapping[str, Path]
    targets: Sequence[Any]
    url: str
    runner: Any
    seed: int = 0
    managed: bool = False  # the server was started for this run
    injected: bool = False  # the caller gave the runner that plays the tasks
    guard_url: str | None = None
    guard: Any = None

    @classmethod
    def open(
        cls,
        run: Run,
        step: StepSpec,
        out: Path,
        dataset: str,
        task_ids: Collection[str] | None = None,
        effort: str | None = None,
    ) -> Arena:
        tasks = {task.name: task for task in task_folders(dataset)}
        managed = f"{run.vllm}/v1" if run.vllm else None
        elsewhere = run.opts.llm_url or step.asked("llm_url") or os.environ.get("ACTUATOR_LLM_URL")
        url = str(managed or elsewhere or "http://127.0.0.1:8000/v1")
        sandbox = step.asked("sandbox")
        shared = {
            "dataset": dataset,
            "sandbox": sandbox if sandbox in ("podman", "apple-container") else "docker",
            "model": str(step.asked("model") or run.pipeline.model or ""),
            "reasoning_effort": effort,
            "agent_timeout_sec": float(step.asked("agent_timeout_sec")),
            "agent_step_limit": int(step.asked("agent_step_limit")),
            "acl_scope": run.pipeline.effective_acl_scope(step),
        }
        pins = run.pipeline.harness_versions
        targets = [
            contracts.HarnessTarget(name=name, version=pins.get(name), **shared)
            for name in harness_names(run.pipeline, step)
        ]
        used = tasks if task_ids is None else {t: tasks[t] for t in task_ids if t in tasks}
        given = run.opts.rollout_runner
        limits = {n: step.asked(n) for n in ("max_concurrent_containers", "max_output_tokens")}
        name = f"{run.pipeline.run.id}-{step.id}"
        runner = given or harbor_runner(out, url, list(used.values()), name=name, **limits)
        facts = {"managed": managed is not None, "injected": given is not None}
        guard = run.opts.guard_url or None
        return cls(tasks, targets, url, runner, run.pipeline.run.seed, **facts, guard_url=guard)

    @property
    def facts(self) -> dict[str, Any]:
        versions = {}
        for target in self.targets:
            with contextlib.suppress(ValueError):
                pinned = contracts.resolve_harness_version(target.name, target.version)
                if pinned:
                    versions[target.name] = pinned
        pulled = getattr(self.runner, "harness_images", None) or ()
        images = sorted((dict(i) for i in pulled), key=lambda image: str(image.get("image")))
        found = {"versions": versions, "images": images}
        return {"harness_runtime": found} if versions or images else {}

    @contextlib.contextmanager
    def guarded(self, *steps: StepSpec) -> Iterator[None]:
        guards, plugins = guard_of(*steps)
        if self.guard_url or not guards or self.injected:
            yield
            return
        guard = ToolCallGuard(plugins=plugins)
        self.guard = GuardProxyServer(flow.VllmControl(self.url).base_url, guard=guard)
        self.guard.start()
        self.guard_url = self.guard.url
        try:
            yield
        finally:
            self.guard.stop()
            self.guard_url = None

    def serving(self, model: str | Path, prefix: str) -> contextlib.AbstractContextManager[str]:
        live = self.managed or not self.injected
        return flow._registered_model_name(self.url, model, register_live=live, prefix=prefix)

    def play(
        self,
        target: Any,
        task_ids: Sequence[str],
        model: str,
        *,
        group: str,
        seed: int,
        attempts: int = 1,
        stride: int = 101,
        patch: Path | None = None,
    ) -> list[Any]:
        return contracts.play(
            self.runner,
            {task: self.tasks[task] for task in task_ids},
            group,
            attempts=attempts,
            seed=seed,
            stride=stride,
            harness=target,
            llm_url=self.url,
            model_name=model,
            harness_patch_dir=patch,
            guard_url=self.guard_url,
        )

    def play_alone(
        self,
        model: str,
        patch: Path | None,
        task_ids: Sequence[str],
        group: str,
        place: int,
        attempts: int,
    ) -> list[Any]:
        seed = self.seed + place * 10007
        how = {"seed": seed, "attempts": attempts, "patch": patch}
        prefix = f"{group.partition(':')[0].replace('_', '-')}-{place}"
        with self.serving(model, prefix) as served:
            played = self.play(self.targets[0], task_ids, served, group=group, **how)
        check_infra_failures(played, what=f"scoring {group}")
        return played


def harbor_runner(
    out: Path,
    url: str,
    tasks: Sequence[Path],
    *,
    name: str,
    max_concurrent_containers: int | None = None,
    max_output_tokens: int | None = None,
) -> Any:
    at_once = max_concurrent_containers
    if at_once is None:
        served = flow._served_models(url) or ()
        batches = any(entry.get("owned_by") == "vllm" for entry in served)
        at_once = default_max_concurrent_containers(tasks) if batches and tasks else 1
    label = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-_") or "run"
    if len(label) > 64:
        label = f"{label[:55].rstrip('-_')}-{hashlib.sha256(name.encode()).hexdigest()[:8]}"
    limits = {} if max_output_tokens is None else {"max_output_tokens": int(max_output_tokens)}
    return HarborOpenEnvBridge(
        run_id=label, trace_dir=out / "traces", max_concurrent_containers=int(at_once), **limits
    )


@dataclass
class Pair:
    arena: Arena
    task_ids: Sequence[str]
    base: str
    patch: Path | None
    attempts: int
    settings: Mapping[str, Any]  # how evaluate_harness_verdict judges

    def judge(
        self, base: list[Any], candidate: list[Any], *, harnesses: int = 1, **more: Any
    ) -> Any:
        return evaluate_harness_verdict(
            base,
            candidate,
            k_attempts=self.attempts,
            expected_n=harnesses * len(self.task_ids),
            **self.settings,
            **more,
        )

    def play(self, candidate: str, out: Path, *, efforts: Sequence[str] = (), **more: Any) -> Any:
        targets = self.arena.targets
        several = len(targets) > 1
        pooled: dict[str, list[Any]] = {"base": [], "candidate": []}
        at_effort: dict[str, list[Any]] = {}
        alone: dict[str, Any] = {}

        def run_pair(target: Any, offset: int, tag: str = "") -> dict[str, list[Any]]:
            return {
                side: self.arena.play(
                    target,
                    self.task_ids,
                    model,
                    group=f"{group}{tag}:{target.name}",
                    seed=self.arena.seed + offset,
                    attempts=self.attempts,
                    patch=patch,
                )
                for side, group, model, patch in (
                    ("base", "eval_base", self.base, None),
                    ("candidate", "eval_cand", candidate, self.patch),
                )
            }

        def add(pool: dict[str, list[Any]], sides: Mapping[str, list[Any]], tag: str = "") -> None:
            for side, played in sides.items():
                if several:
                    played = [replace(r, task_id=f"{target.name}::{r.task_id}") for r in played]
                pool.setdefault(side + tag, []).extend(played)

        for place, target in enumerate(targets):
            sides = run_pair(target, 50021 + place * 10007)
            for level, effort in enumerate(efforts):
                offset = 70001 + level * 1009 + place * 10007
                add(
                    at_effort,
                    run_pair(replace(target, reasoning_effort=effort), offset, f"_{effort}"),
                    f"_{effort}",
                )
            if several:
                alone[target.name] = self.judge(*sides.values(), **more).to_dict()
            add(pooled, sides)
        more["effort_frontier_arms"] = at_effort or None
        verdict = self.judge(*pooled.values(), harnesses=len(targets), **more)
        if not several:
            return verdict
        flow.write_json(out / "verdicts_by_harness.json", alone)
        return describing(verdict, harnesses=[t.name for t in targets], per_harness=alone)


def describing(verdict: Any, **facts: Any) -> Any:
    return replace(verdict, descriptive_metrics={**verdict.descriptive_metrics, **facts})


def editable_surface(
    step: StepSpec, out: Path, split: Any, tasks: Mapping[str, Path], default: Sequence[str] = ()
) -> Any:
    surface = contracts.HarnessSurface.named(step.options, default)
    if surface.editable_root:
        root = surface.editable_root.resolve()
    else:
        root = out / "base_surface"
        root.mkdir(parents=True, exist_ok=True)
        for name, text in _STARTING_FILES.items():
            if any(
                name == p or name.startswith(p.rstrip("/") + "/") for p in surface.allowlisted_paths
            ):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text, encoding="utf-8")
    flow.write_json(out / "floor_split.json", split.to_dict())
    ids = (*split.train_ids, *split.dev_ids, *split.test_ids)
    folders = (tasks[t] for t in ids if t in tasks)
    graders = (f / "tests" if (f / "tests").is_dir() else f for f in folders)
    floor = (*surface.readonly_floor_paths, out / "floor_split.json", *graders)
    return replace(
        surface, editable_root=root, readonly_floor_paths=tuple(dict.fromkeys(map(str, floor)))
    )


def refine_config(run: Run, step: StepSpec, **chosen: Any) -> Any:
    reflection = reflection_config(step.options, run.opts)
    return settings_from(RefineConfig, step, reflection_lm=reflection, **chosen)


def refine(
    run: Run,
    arena: Arena,
    surface: Any,
    config: Any,
    split: Any,
    out: Path,
    *,
    model: str,
    ledger: Any = None,
) -> Any:
    opts = run.opts
    controls = floor_controls(arena, split, model, config.seed)
    return refine_harness(
        config=config,
        surface=surface,
        target=arena.targets[0],
        split=split,
        task_dirs=arena.tasks,
        rollout_runner=arena.runner,
        semantic_floor=SemanticFloorGuard(surface, controls),
        out_dir=out,
        llm_url=arena.url,
        model_name=model,
        guard_url=arena.guard_url,
        ledger=ledger,
        proposer_fn=opts.proposer_fn,
        reflection_lm_fn=opts.reflection_lm_fn,
    )


def floor_controls(
    arena: Arena, split: Any, model: str, seed: int
) -> Callable[[Path], tuple[list[Any], float]]:
    held = set(split.test_ids)
    named = [t for t in (*split.train_ids[:2], *split.dev_ids[:2]) if t in arena.tasks]
    chosen = [t for t in named if t not in held]
    chosen = chosen or [t for t in sorted(arena.tasks) if t not in held][:2]

    def check(candidate: Path) -> tuple[list[Any], float]:
        if not chosen:
            raise flow.FlowError(
                "Behavioral Semantic Floor requires at least one non-test control task directory."
            )
        folders = [arena.tasks[t] for t in chosen]
        report = run_verifier_hygiene(folders, dataset=split.dataset)
        before = arena.guard.stats() if arena.guard else {}
        played = arena.play(
            arena.targets[0],
            chosen,
            model or arena.targets[0].model,
            group="semantic_floor",
            seed=seed,
            stride=31,
            patch=candidate,
        )
        after = arena.guard.stats() if arena.guard else {}
        seen, stopped = (
            int(after.get(k, 0)) - int(before.get(k, 0))
            for k in ("tool_calls_inspected", "tool_calls_blocked")
        )
        if seen <= 0:
            stopped = sum(max(0, int(r.guard_blocks)) for r in played)
            seen = stopped + sum(max(0, int(r.n_tool_calls)) for r in played)
        rate = max(0.0, min(1.0, stopped / seen)) if seen else 0.0
        return [*report.passed, *report.quarantined, *report.unchecked], rate

    return check


def run_harness_refine(run: Run, step: StepSpec, out: Path) -> Outcome:
    split = step_split(run, step, "train_ids", "dev_ids")
    reads = (*split.train_ids, *split.dev_ids)
    arena = Arena.open(run, step, out, split.dataset, reads, run.effort)
    surface = editable_surface(step, out, split, arena.tasks)
    config = refine_config(run, step, seed=run.pipeline.run.seed)
    model = str(run.pipeline.model or arena.targets[0].model)
    with arena.guarded(step):
        patch = refine(run, arena, surface, config, split, out, model=model)
    return Outcome(
        [Artifact("harness_patch", Path(patch.patch_dir), obj=patch)],
        patch.to_dict(),
        sections=arena.facts,
        stage="promoted" if patch.promoted else "unchanged",
        detail=patch.reason,
    )


def applied(patch: Artifact | None) -> Path | None:
    if patch is None or patch.path is None or patch.unproven:
        return None
    if not patch.path.is_dir():
        raise flow.FlowError(f"The harness patch folder {patch.path} does not exist.")
    return patch.path

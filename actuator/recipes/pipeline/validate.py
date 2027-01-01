"""Pre-spend validation and step training plans for single recipes and pipelines."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.adapters import mlx
from actuator.data.rows import DataRefusal, load_hub, rows_as_trained, split_parts
from actuator.errors import ActuatorRefusal
from actuator.eval.behavioral import (
    load_behavioral_pack,
    validate_step_checks as behavioral_checks,
)
from actuator.eval.heldout import MIN_HELDOUT_ROWS
from actuator.eval.spec import HELDOUT, is_pack, lm_eval_task
from actuator.harness import contracts
from actuator.harness.contracts import container_runs_refusal, harness_training_reasoning_effort
from actuator.harness.coopt import coopt_plan
from actuator.io.checkpoints import refuse_unresumable
from actuator.probes import load_pack
from actuator.probes.envs import load_environment
from actuator.probes.reward import reward_problem, row_checking_environments
from actuator.recipes import compat, hardware, stages
from actuator.recipes.pipeline import heldout, types as flow
from actuator.recipes.pipeline.state import Run
from actuator.recipes.pipeline.types import not_run
from actuator.recipes.schema import WRITERS, ApplianceRecipe, hub_source
from actuator.recipes.stages import PipelineRecipe
from actuator.recipes.train import complete
from actuator.recipes.train.steps import PENDING_ROWS, pending_outputs, step_recipe

_DATA_STEPS = ("task_synth", "acl_filter", "company_brain")
_TASK_STEPS = ("qualify", "harness_refine", "coopt", "eval_harness", "harness_adapter")
_PREFERENCE_KINDS = ("dpo", "orpo", "simpo", "reward")
_TEXT_KINDS = ("sft", "distill", "self_distill")


def training_plan(run: Run) -> tuple[str | None, dict[str, int]]:
    """Shared reasoning effort and planned step counts across a pipeline's training steps."""
    planned: dict[str, int] = {}
    efforts: dict[str, str | None] = {}
    seen: set[str] = set()
    for step in run.steps:
        if step.kind in _DATA_STEPS:
            seen.add(step.kind)
        if step.kind == "coopt":
            planned[step.id] = coopt_plan(step.options, step.recipe)["weight_steps"]
        elif step.kind in stages.TRAINING_RECIPE_KINDS:
            planned[step.id] = int(step.asked("budget.steps", 0))
        if not step.recipe or step.id not in planned:
            continue
        compiled = step_recipe(
            run.pipeline, step, parent_out=run.dir, **pending_outputs(step, seen)
        )
        if step.kind == "coopt" or (
            compiled.transform.kind == "grpo" and compiled.transform.harnesses
        ):
            efforts[step.id] = harness_training_reasoning_effort(compiled)
    if len(set(efforts.values())) > 1:
        said = ", ".join(f"{name}: {val or 'server default'}" for name, val in efforts.items())
        print(
            f"[actuator] note: agent steps use the server's reasoning default ({said}).",
            file=sys.stderr,
            flush=True,
        )
        return None, planned
    return next(iter(efforts.values()), None), planned


def check_pipeline(run: Run) -> tuple[str, ...]:
    """Refuse a pipeline that cannot run; return advisories for one that can."""
    from actuator.harness.refine import validate_reflection_credentials
    from actuator.recipes.blocks._common import reflection_config
    from actuator.surgery.run import refuse_missing_packages

    opts = run.opts
    loaded = run.pipeline
    if (
        opts.rollout_runner is None
        and stages.runs_agent_tasks(loaded)
        and container_runs_refusal() is None
    ):
        refuse_without_docker()
    writes = opts.proposer_fn or opts.reflection_lm_fn or str(opts.reflection_model or "").strip()
    _, report = validate_document(
        loaded,
        processes=opts.gpus,
        has_reflection_lm=bool(writes),
        export_mode=opts.export_mode,
        starts=True,
    )
    for step in () if opts.dry_run else run.steps:
        rewrites = step.kind == "trace_repair" and opts.rewriter_fn is None
        if (rewrites or step.kind in ("harness_refine", "coopt", "skillopt_sleep")) and not (
            opts.proposer_fn or opts.reflection_lm_fn
        ):
            cfg = reflection_config(step.options, opts)
            if cfg is not None:
                validate_reflection_credentials(cfg)
        if step.kind == "abliterate":
            method = step.asked("transform.surgery.method", "actuator")
            if method != "heretic":
                refuse_missing_packages(searches=method == "actuator")
        for check in behavioral_checks(step):
            if not flow.looks_like_local_dataset_path(check.pack):
                load_behavioral_pack(check.pack)
    return report.warnings


def refuse_without_docker(*, what: str = "run") -> None:
    for reason, code in (
        (contracts.container_runs_refusal(), stages.AGENT_TASKS_PLATFORM_CODE),
        (contracts.container_runtime_refusal(), contracts.DOCKER_UNAVAILABLE_CODE),
    ):
        if reason is not None:
            raise ActuatorRefusal(f"{reason} Nothing was {what}.", code=code)


def validate_document(
    recipe: ApplianceRecipe | PipelineRecipe,
    *,
    processes: int | None = None,
    has_reflection_lm: bool = False,
    export_mode: str | None = None,
    starts: bool = False,
    read_hub: bool = True,
    offload: bool = False,
) -> tuple[ApplianceRecipe | PipelineRecipe, flow.ValidationReport]:
    """Validate any recipe or pipeline before spending compute, returning advisories."""
    problem = stages.agent_tasks_refusal(recipe)
    if problem is not None:
        raise problem
    gpus = processes or int(os.environ.get("WORLD_SIZE", "1"))
    if isinstance(recipe, ApplianceRecipe):
        recipe = complete(recipe, gpus=gpus, read_hub=read_hub)
    report = compat.check(
        recipe,
        machine=hardware.detect(),
        gpus=gpus,
        can_reflect=has_reflection_lm,
        export_mode=export_mode,
        draft=not starts,
        read_hub=read_hub,
        offload=offload,
    )
    report.raise_if_incompatible(flow.FlowError)
    notes = tuple(f"[{f.state.upper()}] ({f.code}) {f.sentence}" for f in report.notes)
    found = report.to_dict()
    if isinstance(recipe, PipelineRecipe):
        from actuator.recipes.blocks.harness import harness_names

        if recipe.model is not None:
            hub_source(recipe.model)
        pins = recipe.harness_versions
        for step in recipe.enabled_steps():
            behavioral_checks(step)
            if step.kind in _TASK_STEPS:
                unnamed = "" if stages.is_local_mlx_harness_step(step) else "pi"
                for name in filter(None, harness_names(recipe, step, unnamed)):
                    _check_harness(name, pins)
            shipped = str(step.asked("dataset") or "").strip()
            if step.kind == "acl_filter" and shipped.startswith("example:"):
                flow.local_dataset_path(shipped)
            compiled = report.recipes.get(step.id)
            if compiled is not None:
                _check_training(compiled, gpus, pins=pins, surgery=step.kind == "abliterate")
        return recipe, flow.ValidationReport(True, notes, (), found, report.recipes)
    _check_training(recipe, gpus)
    heldout.counted(recipe, processes=gpus)
    held = heldout.plan_held_out(recipe, read_hub=False)
    ds_path = (
        flow.local_dataset_path(recipe.transform.dataset) if recipe.transform.dataset else None
    )
    if ds_path and ds_path.is_file() and ds_path.suffix.lower() == ".parquet":
        if not (held and held.write and held.rows is not None):
            rows_as_trained(ds_path, recipe.transform.kind)
    for name in filter(is_pack, dict.fromkeys(recipe.probes)):
        load_pack(name)
    if recipe.trainer_settings.engine == "mlx":
        notes += tuple(mlx.mlx_key_notes(recipe))
    return recipe, flow.ValidationReport(warnings=notes, compatibility=found)


def _check_harness(name: str, pins: Mapping[str, str]) -> None:
    reason = flow.harness_runnable_refusal(name, pins.get(name))
    if reason is not None:
        raise ActuatorRefusal(f"{reason} Nothing was run.", code="refused", facts={"harness": name})


def coopt_plan_notes(recipe: Any) -> list[str]:
    notes = []
    for step in recipe.enabled_steps() if isinstance(recipe, PipelineRecipe) else ():
        if step.kind == "coopt":
            p = coopt_plan(step.options, step.recipe)
            tail = (
                f"Up to {p['matched_steps_max']:,} more train the model alone, to compare."
                if p["matched_arm"]
                else "Set run_matched_budget_arm: true to compare with training the model alone."
            )
            notes.append(
                f"The harness and the model improve in turns, over up to {p['weight_steps']:,} training steps. {tail}"
            )
    return notes


def _check_training(
    recipe: ApplianceRecipe, processes: int, *, pins: Mapping[str, str] = {}, surgery: bool = False
) -> None:
    t = recipe.transform
    for name in (
        recipe.model,
        recipe.tokenizer,
        recipe.trainer_settings.chat_template,
        t.teacher_model,
        *(t.teacher_models or {}).values(),
    ):
        if name is not None:
            hub_source(name)
    path = (
        flow.local_dataset_path(t.dataset)
        if t.dataset is not None and t.dataset not in PENDING_ROWS.values()
        else None
    )
    _check_probes(recipe)
    s = recipe.trainer_settings
    if (
        t.kind == "grpo"
        and s.engine != "mlx"
        and all(map(importlib.util.find_spec, ("torch", "trl")))
    ):
        from actuator.adapters.trl.methods import group_size_problem

        problem = group_size_problem(recipe, processes)
        if problem is not None:
            raise flow.FlowError(problem)
    if t.kind == "abliterate" and not surgery:
        raise not_run(f"Use `actuator abliterate {recipe.model} --out DIR`, or a pipeline step.")
    if t.kind == "circuit_breaker" and recipe.eval.mode == "strict":
        raise not_run("transform.kind: circuit_breaker takes eval.mode: fast or none, not strict.")
    if s.resume_from_checkpoint is not None:
        refuse_unresumable(s.resume_from_checkpoint, error_cls=flow.FlowError)
    parts = split_parts(t.dataset) if t.dataset is not None else None
    if s.select_best and parts is not None and "dev" not in parts:
        raise not_run(f"training.select_best needs development rows, and {t.dataset} has none.")
    for name in t.harnesses:
        _check_harness(name, pins)
    _check_rows(recipe, path)
    preserve = recipe.control_config().preserve if recipe.control_config().enabled else None
    for name in ("replay_dataset", "safety_dataset") if preserve else ():
        named = getattr(preserve, name)
        if named is not None:
            flow.local_dataset_path(named, f"control.preserve.{name}")


def _check_probes(recipe: ApplianceRecipe) -> None:
    t = recipe.transform
    problem = heldout.unmade_check(recipe)
    if problem is not None:
        asks = bool(recipe.canary_suites) or recipe.eval.safety_audit or recipe.eval.epistemic
        raise not_run(problem, "canary_unscored" if asks and recipe.eval.mode != "fast" else None)
    others = sorted(p for p in set(recipe.probes) if p != HELDOUT)
    if t.kind not in WRITERS and others:
        raise not_run(f"eval.checks: only heldout can judge a {t.kind} model, not {others}.")
    for entry in recipe.eval.checks:
        if entry.probe == HELDOUT and not entry.setpoint.is_invariant:
            raise not_run(
                f"eval.checks: heldout takes no-regression only, not {entry.setpoint.text!r}."
            )
    if recipe.probe_scores is not None:
        named = [p for p in (recipe.probe_scores.items or ()) if not is_pack(p)]
        if named:
            raise not_run(f"probe_scores.items: only probe packs run during training, not {named}.")
        if not any(is_pack(e.probe) for e in recipe.eval.checks):
            raise not_run("probe_scores scores the probe packs in eval.checks, which names none.")
    asked = heldout.asked_check(recipe)
    if (
        asked
        and t.dataset is None
        and t.kind != "circuit_breaker"
        and len(heldout._environment_rows(recipe)) < MIN_HELDOUT_ROWS * 2
    ):
        raise not_run(f"{asked} needs held-back examples: name a dataset beside {t.environment}.")
    if recipe.eval.mode != "none":
        from actuator.eval.harness import task_problem

        for task in sorted({lm_eval_task(p) for p in recipe.probes} - {None}):
            issue = task_problem(task)
            if issue is not None:
                raise not_run(issue)


def _check_rows(recipe: ApplianceRecipe, path: Path | None) -> None:
    def score(spec: str, rows: Any, where: str = "") -> None:
        problem = reward_problem(spec, rows)
        if problem:
            raise not_run(f"{where}{problem}.")

    t = recipe.transform
    env = [t.environment] if str(t.environment or "").startswith("env:") else []
    if t.dataset is None:
        for spec in env:
            score(spec, load_environment(spec).dataset_rows())
        return
    specs = [*([t.reward] if t.reward else []), *env]
    if path is not None and path.is_file():
        try:
            rows = [
                r
                for r in rows_as_trained(path, t.kind, allow_embedded_images=True)[0]
                if isinstance(r, dict)
            ]
        except DataRefusal:
            rows = []
        if rows:
            pair = "chosen" in rows[0] and "rejected" in rows[0]
            if t.kind in (_TEXT_KINDS if pair else _PREFERENCE_KINDS):
                wants = "text or chat rows, not" if pair else "rows with"
                msg = (
                    f"transform.kind {t.kind!r} trains on {wants} preference pairs "
                    f"('chosen' and 'rejected'): {t.dataset!r}."
                )
                raise not_run(msg)
            for spec in specs:
                score(spec, rows)
    entries = dict.fromkeys(e for spec in specs for e in row_checking_environments(spec))
    held: dict[str, list[Any]] = {}
    if entries and path is not None:
        for name, file in (split_parts(t.dataset) or {}).items():
            if name != "train":
                held[str(file)] = [
                    json.loads(ln)
                    for ln in file.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
    elif (
        entries
        and not t.dataset.startswith(("harbor:", "local:"))
        and importlib.util.find_spec("datasets")
    ):
        held[t.dataset] = list(load_hub(t.dataset))
    for entry in entries:
        for where, found in held.items():
            score(entry, [r for r in found if isinstance(r, dict)], f"In {where}: ")

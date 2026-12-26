"""Blocks that learn from recorded agent runs: repair them, train on them, or write a skill."""

from __future__ import annotations

import contextlib
import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.data.rows import DataRefusal, iter_rows, validate
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import MDEEstimate, QualifiedTaskSplit
from actuator.harness.qualify import compute_split_digest
from actuator.harness.skillopt_sleep import SkillOptSleepConfig, run_skillopt_sleep as sleep
from actuator.harness.trace_repair import TraceRepairConfig, build_trace_repair_dataset
from actuator.harness.traces import export_trace_sft_jsonl
from actuator.recipes.blocks import _common as common
from actuator.recipes.blocks._common import Reflects
from actuator.recipes.blocks.harness import Edits, editable_surface, step_split
from actuator.recipes.blocks.train_step import (
    TraceFormat,
    base_model,
    compile_step,
    trained_step,
)
from actuator.recipes.hardware import detect
from actuator.recipes.pipeline.state import Artifact, Outcome, Run, key_of, valid_scope
from actuator.recipes.pipeline.types import refusal, write_json
from actuator.recipes.schema.fields import Text, setting
from actuator.recipes.schema.options import File, NameList, Options, Trains
from actuator.recipes.stages import StepSpec, parse_step_input_ref


class ReadsTraces(Options):
    """What a block takes that reads recorded runs."""

    traces: File = setting(None, "Recorded runs.")
    source: File = setting(None, "The same, as a file or a store.")
    trace_format: TraceFormat = setting("auto", "Format of those runs.", was=("format",))
    require_weight_eligible: bool = setting(True, "Use only runs that may be trained on.")
    allow_public_without_flag: bool = setting(True, "Use public runs that do not say so.")
    harness: Text | None = setting(None, "Agent program that made them.")
    harnesses: NameList = setting((), "Agent programs that made them.")


class LearnsFromTraces(ReadsTraces, Trains):
    include_failed: bool = setting(False, "Learn from failed runs too.")


class Repairs(ReadsTraces, Reflects):
    out: File = setting(None, "File to write.")


class Sleeps(ReadsTraces, Edits):
    train_ids: NameList | None = setting(None, "Runs to learn from.")
    dev_ids: NameList | None = setting(None, "Runs to choose on.")
    test_ids: NameList | None = setting(None, "Runs kept for the verdict.")
    split: File = setting(None, "The same, as a split that `qualify` made.")


def named_traces(step: StepSpec) -> Any:
    """What the step's inputs or settings name as its traces; refused where nothing does."""
    refs = [(key_of(key), ref, parse_step_input_ref(ref)) for key, ref in step.inputs.items()]
    named = [ref for key, ref, to in refs if key == "traces" or (to and key_of(to[2]) == "traces")]
    named += [step.asked(key) for key in ("traces", "dataset", "source")]
    found = next((n for n in named if str(n or "").strip()), None)
    if found is None:
        raise refusal(step, "requires a trace source in inputs.traces or config.traces.")
    return found


def _trace_source(run: Run, step: StepSpec) -> Path:
    given = run.take(step, ("traces",))
    return Path(str(given.path if given else named_traces(step))).expanduser()


def _written_scope(step: StepSpec, written: Any, target: str) -> str:
    path = written.out_path
    try:
        return common.shared_scope(
            step, [valid_scope(written.effective_acl_scope)], target, target, path
        )
    except ActuatorRefusal:
        path.unlink(missing_ok=True)
        raise


def run_trace_repair(run: Run, step: StepSpec, out: Path) -> Outcome:
    """Rewrite the turn where a failed run went wrong, and keep the rewrites that then pass."""
    source = _trace_source(run, step)
    target = run.scope(step)
    traces = common.recorded_runs(step, source, run.pipeline.effective_acl_scope(step))
    common.shared_scope(step, [valid_scope(t.acl_scope) for t in traces], target, target, source)
    config = common.settings_from(
        TraceRepairConfig,
        step,
        seed=run.pipeline.run.seed,
        reflection_lm=common.reflection_config(step.options, run.opts),
    )
    done = build_trace_repair_dataset(
        traces,
        Path(step.options.out or out / "trace_repair.jsonl").expanduser(),
        config=config,
        continuation_verifier=run.opts.continuation_verifier,
        rewriter_fn=run.opts.rewriter_fn,
        reflection_lm_fn=run.opts.reflection_lm_fn,
    )
    scope = _written_scope(step, done, target)
    manifest = {**done.to_dict(), "source": str(source), "input_trace_count": len(traces)}
    write_json(out / "trace_repair_manifest.json", manifest)
    return Outcome(
        [Artifact("traces", done.out_path, acl=scope)],
        manifest,
        detail=f"repaired={done.repaired_count} passing={done.passing_count}",
    )


def run_trace_sft(run: Run, step: StepSpec, out: Path) -> Outcome:
    """Fine-tune on recorded runs, or on the rows a ``trace_repair`` step wrote."""
    rows, scope, facts = _training_rows(run, step, out)
    body = dict(step.recipe or {})
    training = dict(body.get("training") or {})
    if facts["dataset_shape"] == "prompt-completion":
        training["assistant_only_loss"] = False
    needs_torch = body.get("control") or step.asked("eval.canary") or step.asked("select_best")
    if not (needs_torch or "engine" in training):
        if detect().kind == "mps" and importlib.util.find_spec("mlx_lm") is not None:
            training["engine"] = "mlx"
    body["transform"] = {
        **(body.get("transform") or {}),
        "kind": "sft",
        "dataset": str(rows),
        "acl_scope": scope,
    }
    if training:
        body["training"] = training
    trains = step.model_copy(update={"recipe": body})
    adapter = run.take(step, ("adapter",))
    base = base_model(run, trains)
    compiled = compile_step(
        run, trains, base, rows=None, **({"init_adapter_path": adapter.path} if adapter else {})
    )
    return trained_step(run, trains, out, compiled, base, facts)


def _training_rows(run: Run, step: StepSpec, out: Path) -> tuple[Path, str, dict[str, Any]]:
    source = _trace_source(run, step)
    target = run.scope(step)
    facts: dict[str, Any] = {}
    is_comp = False
    with contextlib.suppress(DataRefusal, OSError, ValueError):
        row = next(iter_rows(source), None) if source.suffix.lower() == ".jsonl" else None
        is_comp = isinstance(row, Mapping) and {"prompt", "completion"} <= set(row) - {"messages"}
    if is_comp:
        rows = source
        labels = [
            (r.get("acl_scope"), bool(r.get("weight_eligible")))
            for r in iter_rows(rows)
            if isinstance(r, Mapping)
        ]
        scope = common.scope_of_rows(
            step, labels, common.unlabelled_scope(step, target), target, rows
        )
    else:
        which = ("include_failed", "require_weight_eligible", "allow_public_without_flag")
        done = export_trace_sft_jsonl(
            common.recorded_runs(step, source, target),
            out / "trace_sft.jsonl",
            **common.chosen(step, *which),
        )
        rows = done.out_path
        scope = _written_scope(step, done, target)
        facts = done.to_dict()
    checked = validate(rows, kind="sft")
    facts |= {"dataset_shape": checked.shape, "row_count": len(checked.rows)}
    return rows, scope, {**facts, "effective_acl_scope": scope}


def run_skillopt_sleep(run: Run, step: StepSpec, out: Path) -> Outcome:
    """Turn the failures that recur in old runs into one reusable skill."""
    source = _trace_source(run, step)
    traces = common.recorded_runs(step, source, run.pipeline.effective_acl_scope(step))
    config = common.settings_from(
        SkillOptSleepConfig,
        step,
        target_acl_scope=run.pipeline.effective_acl_scope(step),
        reflection_lm=common.reflection_config(step.options, run.opts),
    )
    split = _sleep_split(run, step, source, traces, config.proposal_only)
    done = sleep(
        traces=traces,
        surface=editable_surface(step, out, split, {}, default=("skills",)),
        split=split,
        out_dir=out,
        config=config,
        semantic_floor_guard=run.opts.semantic_floor_guard,
        dev_evaluator=run.opts.dev_evaluator,
        proposer_fn=run.opts.proposer_fn,
        reflection_lm_fn=run.opts.reflection_lm_fn,
    )
    write_json(out / "sleep_report.json", done.to_dict())
    patch = done.artifact
    kept = done.promoted and patch.patch_dir.is_dir()
    made = Artifact("harness_patch", patch.patch_dir if kept else None, obj=patch)
    stage = (
        "promoted" if done.promoted else ("proposal_only" if config.proposal_only else "unchanged")
    )
    return Outcome(
        [made],
        done.to_dict(),
        path=made.path or out / "sleep_report.json",
        stage=stage,
        detail=patch.reason,
    )


def _sleep_split(
    run: Run, step: StepSpec, source: Path, traces: list[Any], proposal_only: bool
) -> Any:
    o = step.options
    found = step_split(run, step, optional=True)
    if found is not None:
        return found
    ids = {"train": o.train_ids, "dev": o.dev_ids, "test": o.test_ids}
    named = any(tasks is not None for tasks in ids.values())
    ids = {name: tasks or () for name, tasks in ids.items()}
    note = "offline SkillOpt-Sleep split"
    if not named:
        if not proposal_only:
            raise refusal(step, "requires a qualified split or train_ids/dev_ids/test_ids.")
        ids["train"] = tuple(sorted({t.task_id for t in traces if t.task_id}))
        note = f"proposal-only {note}"
    return QualifiedTaskSplit(
        dataset=str(source),
        harness_name=o.harness or run.pipeline.harness or "offline",
        base_model=str(o.model or run.pipeline.model or "offline"),
        **{f"{name}_ids": tasks for name, tasks in ids.items()},
        split_digests={name: compute_split_digest(tasks) for name, tasks in ids.items()},
        mde=MDEEstimate(len(ids["test"]), 1, 0.0, 1.0, 3, False, note),
    )

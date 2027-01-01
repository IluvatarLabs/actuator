"""Blocks that make data: filter by access scope, consolidate documents, and write, check and
split agent tasks."""

from __future__ import annotations

import re
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from actuator import company_brain as brain
from actuator.company_brain.acl import BRAIN_MODES, CLASSIFICATIONS
from actuator.harness import qualify
from actuator.harness.hygiene import run_verifier_hygiene as check
from actuator.harness.task_sets import task_folders
from actuator.harness.task_synth import SynthConfig, synthesize_tasks
from actuator.recipes.blocks import _common as common
from actuator.recipes.blocks.harness import THREE_WAY, Arena, Plays
from actuator.recipes.pipeline.state import Artifact, Outcome, Run
from actuator.recipes.pipeline.types import read_json, refusal, write_json
from actuator.recipes.schema.fields import Count, Positive, Share, setting
from actuator.recipes.schema.options import File, NameList, Options, Unread, one_of
from actuator.recipes.stages import TRAINING_RECIPE_KINDS, StepSpec
from actuator.recipes.train.steps import reads_placeholder


class _Brain(Options):
    mode: one_of(*BRAIN_MODES) = setting("brightendata", "What may leave.")


class AclFilter(_Brain):
    allow_classifications: NameList | None = setting(None, "Which of those may pass.")
    out_path: File = setting(None, "File to write.")


class CompanyBrain(_Brain):
    classification: one_of(*CLASSIFICATIONS) | None = setting(None, "How secret the rows are.")
    out_dir: File = setting(None, "Folder to write to.")
    source: File = setting(None, "Documents to read.")
    store: File = setting(None, "Store to keep them in.")
    scrub_secrets: bool = setting(True, "Take secrets out.")


class Hygiene(Options):
    sandbox: Unread = setting(None, "It checks tasks in Docker.")
    max_concurrent_containers: Count | None = setting(None, "Tasks checked at a time.")
    cache: Annotated[bool, Field(strict=True)] = setting(True, "Keep verdicts for the next run.")
    include_alt_valid: bool = setting(False, "Also try other right answers.")
    min_timeout_sec: Positive = setting(10.0, "Shortest time a check gets.")
    timeout_sec: Unread = setting(None, "Each task names a time limit of its own.")
    allow_task_env: NameList = setting((), "Environment variables a task may read.")


class Qualifies(Plays):
    k_attempts: Count = setting(4, "Tries of each task.", was=("k_rollouts",))
    train_fraction: Share = setting(0.60, "Share of the tasks to train on.", was=("train_frac",))
    dev_fraction: Share = setting(0.20, "Share to choose on.", was=("dev_frac",))
    test_fraction: Share | None = setting(
        None, "Share kept for the verdict; else what is left.", was=("test_frac",)
    )
    group_size: Count | None = setting(None, "Answers compared in training.")
    keep_all_fail: bool | None = setting(None, "Keep tasks it never solved.")
    min_mixed_prob: Share = setting(0.25, "Chance that a group holds right and wrong.")
    base_pass_rate: Share | None = setting(None, "Share of these tasks the model solves today.")
    split_mode: THREE_WAY = "three_way"


class Writes(Options):
    traces: File = setting(None, "Recorded runs to make tasks of.")
    out_dir: File = setting(None, "Folder to write to.")


_BRAIN_SCOPES = {"org": "org:public", "public": "public:public"}


def _read_later(run: Run, step: StepSpec, placeholder: str) -> bool:
    return any(
        reads_placeholder(placeholder, later) or step.id in run.sources(later)
        for later in run.later
    )


def _brain_rules(run: Run, step: StepSpec) -> dict[str, Any]:
    o = step.options
    target = o.target_acl_scope or run.pipeline.effective_acl_scope(step)
    rules = {"mode": o.mode, "target_acl_scope": _BRAIN_SCOPES.get(target, target)}
    if o.source_acl_scope:
        rules["source_acl_scope"] = _BRAIN_SCOPES.get(o.source_acl_scope, o.source_acl_scope)
    return rules


def _filtered(
    rules: Mapping[str, Any], manifest: Path, made: Sequence[Artifact], **told: Any
) -> Outcome:
    detail = told.pop("detail")
    kept = ("source_doc_shas", "store_dir", "out_dir")
    section = {k: rules[k] for k in ("mode", "target_acl_scope")} | {k: told.get(k) for k in kept}
    section["manifest_paths"] = [str(manifest.resolve())]
    return Outcome(
        made,
        {**rules, **told},
        receipt=manifest,
        sections={"company_brain": section},
        detail=detail,
    )


def run_acl_filter(run: Run, step: StepSpec, out: Path) -> Outcome:
    o = step.options
    dataset = run.data_file(o.dataset, keeps_scope=True)
    if not dataset:
        raise refusal(step, "requires config.dataset.")
    rules = _brain_rules(run, step)
    target = rules["target_acl_scope"]
    done = brain.filter_dataset_by_acl(
        dataset,
        Path(o.out_path or out / "acl_filtered.jsonl").expanduser(),
        require_weight_eligible=o.weight_eligible is not False,
        allow_classifications=o.allow_classifications or None,
        **{"source_acl_scope": None, **rules},
    )
    rows = Path(done["out_path"])
    report = Path(done["report_path"])
    if not done["kept"] and _read_later(run, step, "$acl_filter"):
        raise refusal(
            step, f"kept 0 rows for {target!r} (dropped {done['dropped']}); see {report}."
        )
    outcome = _filtered(
        rules,
        report,
        [Artifact("acl_filtered_dataset", rows, acl=target)],
        kept=done["kept"],
        dropped=done["dropped"],
        source_doc_shas=done["source_doc_shas"],
        out_dir=str(rows.parent.resolve()),
        detail=f"kept {done['kept']}, dropped {done['dropped']} for {target}",
    )
    earlier = run.told().get("company_brain")
    if earlier:
        outcome.sections["company_brain"].update(
            {k: earlier[k] for k in ("mode", "target_acl_scope", "out_dir")}
        )
    return outcome


def run_company_brain(run: Run, step: StepSpec, out: Path) -> Outcome:
    o = step.options
    store = Path(o.store or out / "brain_store").expanduser()
    folder = Path(o.out_dir or out / "consolidated").expanduser()
    rules = _brain_rules(run, step)
    target = rules["target_acl_scope"]
    told: dict[str, Any] = {}
    source = o.source or o.dataset
    if source:
        told["ingested"] = brain.company_brain_ingest(
            store,
            run.dataset(source, keeps_scope=True),
            acl_scope=rules.get("source_acl_scope"),
            **common.chosen(step, "classification", "weight_eligible", "scrub_secrets"),
        )["ingested"]
    done = brain.company_brain_consolidate(
        store, folder, dry_run=False, mode=rules["mode"], target_acl_scope=target
    )
    manifest = Path(done["manifest_path"])
    eligible = int(done["eligible_doc_count"])
    if not eligible and _read_later(run, step, "$company_brain"):
        raise refusal(step, f"produced 0 eligible rows for {target!r}; see {manifest}.")
    counts = ("eligible_doc_count", "excluded_doc_count", "estimated_write_tokens")
    return _filtered(
        rules,
        manifest,
        [
            Artifact("company_brain_skills", Path(done["skill_cards_dir"]), acl=target),
            Artifact("company_brain_dataset", Path(done["rows_path"]), acl=target),
        ],
        **told,
        **{k: done[k] for k in counts if k in done},
        source_doc_shas=list(done.get("source_doc_shas") or done.get("eligible_doc_shas") or ()),
        store_dir=str(Path(done["store_dir"]).resolve()),
        out_dir=str(Path(done["out_dir"]).resolve()),
        detail=f"{eligible} eligible row(s) consolidated ({rules['mode']}, {target})",
    )


def run_task_synth(run: Run, step: StepSpec, out: Path) -> Outcome:
    o = step.options
    traces = o.traces or o.dataset
    if not traces:
        raise refusal(step, "requires config.traces (or config.dataset).")
    config = common.settings_from(SynthConfig, step)
    report = synthesize_tasks(traces, Path(o.out_dir or out).expanduser(), config)
    good = len(report.passed_task_ids)
    if not good:
        why = f"made no task that passes its check from {report.traces_read} trace(s)"
        raise refusal(step, f"{why}; see {report.manifest_path}.")
    told = ("traces_read", "traces_quarantined", "candidates_built", "verify_mode")
    counts = {"passed_count": good, "quarantined_count": len(report.quarantined_tasks)}
    return Outcome(
        [Artifact("synthesized_tasks", Path(report.tasks_dir))],
        {**counts, **{k: getattr(report, k) for k in told}},
        receipt=Path(report.manifest_path),
        detail=f"{good}/{report.candidates_built} verified ({config.verify_mode})",
    )


def _task_set(run: Run, step: StepSpec, default: str = "") -> str:
    written = "$task_synth" if run.latest("synthesized_tasks") else ""
    dataset = run.dataset(step.options.dataset or default or written)
    if not dataset:
        raise refusal(step, "requires config.dataset.")
    return dataset


def run_verifier_hygiene(run: Run, step: StepSpec, out: Path) -> Outcome:
    o = step.options
    dataset = _task_set(run, step)
    tasks = {task.name: task for task in task_folders(dataset)}
    report = check(
        list(tasks.values()),
        dataset=dataset,
        out_dir=out,
        use_cache=o.cache,
        **common.chosen(
            step,
            "allow_task_env",
            "min_timeout_sec",
            "max_concurrent_containers",
            "include_alt_valid",
        ),
    )
    if report.unchecked:
        _say_unchecked(step, report, tasks)
    groups = (
        ("passed_count", report.passed_task_ids),
        ("quarantined_count", report.quarantined),
        ("reference_unavailable_count", report.reference_unavailable_ids),
        ("unchecked_count", report.unchecked),
    )
    counts = ("checks_total", "checks_cached", "checks_infra_failed")
    return Outcome(
        [Artifact("quarantine_report", out / "quarantined.json")],
        {**{k: len(v) for k, v in groups}, **{k: getattr(report, k) for k in counts}},
        detail=f"{len(report.passed_task_ids)} passed, {len(report.quarantined)} quarantined",
    )


def _say_unchecked(step: StepSpec, report: Any, tasks: Mapping[str, Path]) -> None:
    said = Counter(
        re.sub(r"hyg-[0-9a-f]+-\d+-[a-z]+[\w.-]*", "<check>", str(status.reason).split("; ")[0])
        for status in report.unchecked
    )
    causes = "; ".join(f"{n} task(s): {why[:200]}" for why, n in said.most_common(3))
    total = len(report.passed_task_ids) + len(report.quarantined) + len(report.unchecked)
    told = f"could not check {len(report.unchecked)} of {total} tasks on this computer ({causes})"
    print(f"actuator: verifier hygiene {told}", file=sys.stderr, flush=True)
    passed = [tasks[t] for t in report.passed_task_ids if t in tasks]
    families = len(set(qualify.infer_task_families(passed)[0].values())) if passed else 0
    if families < qualify.MIN_SPLIT_FAMILIES:
        needs = f"{families} task families passed (need >= {qualify.MIN_SPLIT_FAMILIES})"
        raise refusal(step, f"{told}; only {needs}. Nothing was trained.")


def run_qualify(run: Run, step: StepSpec, out: Path) -> Outcome:
    o = step.options
    checked = run.source(
        step, ("quarantine_report",), ("quarantine",), newest=run.latest("quarantine_report")
    )
    report = read_json(checked.path) if checked else {}
    if report is None or (checked and not isinstance(report.get("passed_task_ids"), list)):
        raise refusal(step, f"cannot read {checked.path}.")
    dataset = _task_set(run, step, str(report.get("dataset") or ""))
    passed = report.get("passed_task_ids")
    arena = Arena.open(run, step, out, dataset, passed, run.effort)
    names = arena.tasks if passed is None else [t for t in passed if t in arena.tasks]
    chosen = [arena.tasks[t] for t in names]
    if not chosen:
        raise refusal(step, "received 0 passing tasks after verifier hygiene.")
    held = o.test_fraction
    if held is not None and (
        held <= 0 or abs(o.train_fraction + o.dev_fraction + held - 1.0) > 1e-3
    ):
        raise refusal(step, "takes split fractions that are positive and sum to 1.0.")
    trains = [s for s in run.later if s.kind in (*TRAINING_RECIPE_KINDS, "coopt")]
    groups = [int(s.asked("trainer_args.num_generations") or 0) for s in trains]
    improves = [s for s in run.later if s.kind in ("harness_refine", "coopt")]
    refined = any("split" not in s.inputs or step.id in run.sources(s) for s in improves)
    base = str(run.pipeline.model or arena.targets[0].model or "base")
    several = len(arena.targets) > 1
    splits = {}
    for target in arena.targets:
        folder = out / f"qualify_{target.name}" if several else out
        folder.mkdir(parents=True, exist_ok=True)
        splits[target.name] = qualify.qualify_tasks(
            chosen,
            harness=target,
            out_dir=folder,
            base_model=base,
            rollout_runner=arena.runner,
            llm_url=arena.url,
            k_rollouts=o.k_attempts,
            group_size=max(2, o.group_size or max([4, o.k_attempts, *groups])),
            seed=run.pipeline.run.seed,
            min_mixed_prob=o.min_mixed_prob,
            keep_all_fail=refined if o.keep_all_fail is None else o.keep_all_fail,
            train_frac=o.train_fraction,
            dev_frac=o.dev_fraction,
        )
    split = _pooled(splits, dataset, base) if several else next(iter(splits.values()))
    if several:
        write_json(out / "qualified_tasks.json", split.to_dict())
        write_json(
            out / "qualified_tasks_by_harness.json",
            {name: s.to_dict() for name, s in splits.items()},
        )
    run.test_reads = max(run.test_reads, int(split.test_reads))
    parts = ("train", "dev", "test", "mixed", "all_fail", "all_pass")
    sizes = {f"n_{name}": len(getattr(split, f"{name}_ids")) for name in parts}
    return Outcome(
        [Artifact("qualified_split", out / "qualified_tasks.json", obj=split)],
        {
            **sizes,
            "harnesses": list(splits),
            "mde_95": split.mde.mde_95,
            "sufficient_power": split.mde.sufficient_power,
            "family_key": split.family_key,
            "n_families": len(set(split.family_map.values())),
        },
        sections=arena.facts,
        detail=" ".join(f"{name}={sizes[f'n_{name}']}" for name in parts[:3]),
    )


def _pooled(splits: Mapping[str, Any], dataset: str, base_model: str) -> Any:
    every = list(splits.values())
    first = every[0]

    def ids(name: str, join: Callable[..., set[str]]) -> tuple[str, ...]:
        return tuple(sorted(join(*(set(getattr(split, name)) for split in every))))

    pooled = {name: ids(name, set.union) for name in ("train_ids", "dev_ids", "mixed_ids")}
    pooled |= {name: ids(name, set.intersection) for name in ("all_fail_ids", "all_pass_ids")}
    parts = {"train": pooled["train_ids"], "dev": pooled["dev_ids"], "test": tuple(first.test_ids)}
    calls: dict[str, list[float]] = {}
    for split in every:
        for family, median in split.median_passing_tool_calls.items():
            calls.setdefault(family, []).append(float(median))
    weakest = max(splits, key=lambda n: (splits[n].mde.mde_95, splits[n].mde.estimated_task_sd))
    mde = splits[weakest].mde
    return replace(
        first,
        dataset=dataset,
        harness_name=",".join(splits),
        base_model=base_model,
        **pooled,
        family_map=dict(sorted((k, v) for split in every for k, v in split.family_map.items())),
        median_passing_tool_calls={f: sum(v) / len(v) for f, v in sorted(calls.items())},
        split_digests={name: qualify.compute_split_digest(tasks) for name, tasks in parts.items()},
        mde=replace(
            mde,
            n_test=len(first.test_ids),
            recommended_k=max(split.mde.recommended_k for split in every),
            sufficient_power=all(split.mde.sufficient_power for split in every),
            note=f"{mde.note} (the least sensitive of {', '.join(splits)}: {weakest})",
        ),
        test_reads=0,
    )

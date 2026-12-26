"""``actuator data``: validate, split, generate, filter, import, build and publish datasets."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping
from dataclasses import fields
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from actuator.cli.declare import Flag, add_actions, arg, as_json, flag
from actuator.data.rows import (
    SHAPES,
    TARGETS,
    DataRefusal,
    Validated,
    near_duplicates,
    parse_columns,
    split,
    validate,
    write_split,
)
from actuator.errors import install_command
from actuator.io.atomic import atomic_write_jsonl
from actuator.recipes.data import PromptDistillSpec, load_concept_spec, load_generate_spec

COMMAND = "data"
HELP = (
    "validate, split, generate, filter, import traces, synthesize Harbor tasks, search or "
    "push datasets"
)
SPLIT_DEFAULTS = {"seed": 0, "dev": 0.1, "unseen": 0.1}
_KINDS = sorted({kind for kinds in SHAPES.values() for kind in kinds})
_FAMILIES = ("repair", "build", "extend")

Handler = Callable[[argparse.Namespace], int | tuple[Any, str]]
_ACTIONS: dict[str, tuple[str, SimpleNamespace, Handler]] = {}


def _action(name: str, about: str, /, **flags: Flag) -> Callable[[Handler], Handler]:
    def added(handler: Handler) -> Handler:
        _ACTIONS[name] = (about, SimpleNamespace(**flags), handler)
        return handler

    return added


def _asked(options: type, args: argparse.Namespace) -> dict[str, Any]:
    return {f.name: getattr(args, f.name) for f in fields(options) if hasattr(args, f.name)}


def _unread(record: Mapping[str, Any]) -> str:
    count = record["judge_unread"]
    if not count:
        return ""
    return (
        f"\n  {count} of the judge's replies were neither the JSON asked for nor a plain yes or no, "
        "and their rows are left out"
    )


def _print_quality(report: Mapping[str, Any]) -> None:
    from actuator.data.quality import quality_facts

    found = (f"{name} {said}" for name, said in quality_facts(report).items())
    print(f"  quality: {', '.join(found)}")
    groups = report.get("group_distribution")
    if groups:
        print(
            f"  groups ({groups['column']}): {groups['unique_groups']} unique "
            f"(min={groups['min_rows_per_group']}, median={groups['median_rows_per_group']}, "
            f"max={groups['max_rows_per_group']}, missing={groups['missing_rows']})"
        )


def _print_tokens(rows: Validated, model: str, method: str | None) -> None:
    try:
        from actuator.adapters.trl.preview import load_tokenizer, masked_tokens

        shown = masked_tokens(rows.rows[0], rows.shape, load_tokenizer(model), method)
    except ModuleNotFoundError as exc:
        raise DataRefusal(
            f"--model lays the rows out with the model's tokenizer, which needs the [trl] extra "
            f"({exc.name} is not installed): {install_command('trl')}"
        ) from exc
    for key, answer in (("tokens", "chosen answer"), ("rejected_tokens", "rejected answer")):
        if key not in shown:
            continue
        tokens = shown[key]
        named = f"row 1's {answer}" if rows.shape == "preference" else "row 1"
        print(
            f"  {named} as {model}'s tokenizer lays it out for training: {len(tokens)} "
            f"tokens, {sum(t['trained'] for t in tokens)} trained"
        )
        for trained, stretch in groupby(tokens, key=lambda t: t["trained"]):
            text = json.dumps("".join(t["text"] for t in stretch), ensure_ascii=False)
            print(f"    {'trained' if trained else 'not trained'}: {text}")
    if "note" in shown:
        print(f"  {shown['note']}")


@_action(
    "validate",
    "map a file's rows to one TRL format and say which methods train on it",
    file=arg(),
    method=flag("refuse unless this method trains on the rows", choices=_KINDS),
    model=flag("show row 1's tokens under MODEL's tokenizer"),
    scrub_pii=flag("mask PII/secrets in rows (write with --out)", False),
    strip_reasoning_blobs=flag("strip encrypted reasoning blobs (use --out)", False),
    group_by=flag("audit group counts/missing values for COL", metavar="COL"),
    dedupe=flag("remove near-duplicate rows (5-gram MinHash; use --out)", False),
    threshold=flag("similarity threshold for --dedupe (default 0.85)", 0.85),
    out=flag("output JSONL path for cleaned rows", metavar="FILE"),
    quality_json=flag("emit full validation and quality report as JSON", False),
    preview=flag("preview up to N validated rows without weights", 0, metavar="N"),
)
def _validate(args: argparse.Namespace) -> int:
    from actuator.data.corpus import format_row_previews, preview_rows
    from actuator.data.quality import curate_dataset

    rows = validate(args.file, args.method)
    if not 0.0 < args.threshold <= 1.0:
        raise DataRefusal(f"--threshold must be in (0, 1], got {args.threshold!r}")
    if args.preview < 0:
        raise DataRefusal(f"--preview must be >= 0, got {args.preview!r}")
    curated, report = curate_dataset(
        rows.rows,
        dedupe=args.dedupe,
        scrub_pii=args.scrub_pii,
        strip_reasoning_blobs=args.strip_reasoning_blobs,
        group_by=args.group_by,
        near_dup_threshold=args.threshold,
    )
    previews = preview_rows(curated, limit=args.preview)
    if args.out:
        atomic_write_jsonl(Path(args.out).expanduser(), curated, mode=0o644)
    if args.quality_json:
        document = {
            "path": str(rows.path),
            "shape": rows.shape,
            "methods": list(rows.methods),
            "rows": len(curated),
            "original_rows": len(rows.rows),
            "read": dict(rows.read),
            "auto_mapped": dict(rows.auto_mapped),
            "unused_columns": list(rows.unused_columns),
            **({"out": str(args.out)} if args.out else {}),
            **({"preview": previews} if args.preview else {}),
            "quality": report,
        }
        print(json.dumps(document, indent=2, ensure_ascii=False))
        return 0
    lines = [f"{rows.path}: {len(curated)} rows, {rows.shape}; trains {', '.join(rows.methods)}"]
    if rows.auto_mapped:
        lines.append(
            "  auto-mapped columns: " + ", ".join(f"{s}={d}" for s, d in rows.auto_mapped.items())
        )
    print("\n".join(lines))
    _print_quality(report)
    if args.out:
        print(f"  wrote {len(curated)} curated row(s) to {args.out}")
    if previews:
        print("\n".join(format_row_previews(previews)))
    if args.model:
        _print_tokens(rows, args.model, args.method)
    return 0


@_action(
    "split",
    "write train/dev/unseen files and split.json; check them against --eval packs",
    file=arg(),
    out=flag("the directory for the split files", required=True),
    method=flag("refuse unless this method trains on the rows", choices=_KINDS),
    columns=flag(f"columns as {', '.join(TARGETS)} or self", metavar="SRC=DST[,SRC=DST]"),
    seed=flag(default=SPLIT_DEFAULTS["seed"]),
    dev=flag("held-out dev fraction (default 0.1; 0 holds none)", SPLIT_DEFAULTS["dev"]),
    unseen=flag("held-out unseen fraction (default 0.1)", SPLIT_DEFAULTS["unseen"]),
    eval=flag("eval pack or lm-eval:<task> for 8-gram check (repeatable)", []),
    near_duplicates=flag(
        "drop near-duplicates >= THRESHOLD", type=float, nargs="?", const=0.9, metavar="THRESHOLD"
    ),
    group_by=flag("group-stratified split column (zero group leakage)", metavar="COL"),
)
def _split(args: argparse.Namespace) -> int:
    columns = parse_columns(args.columns) if args.columns else None
    group = args.group_by
    if columns and group and group not in (*columns, *columns.values()):
        columns = {**columns, group: group}
    rows = validate(args.file, args.method, columns=columns)
    print(f"{rows.path}: {len(rows.rows)} rows, {rows.shape}; trains {', '.join(rows.methods)}")
    near = None
    kept = list(range(len(rows.rows)))
    if args.near_duplicates is not None:
        dropped = near_duplicates(rows.rows, shape=rows.shape, threshold=args.near_duplicates)
        kept = sorted(set(kept) - set(dropped))
        near = {"threshold": args.near_duplicates, "left_out": dropped}
        print(f"  left out {len(dropped)} near-duplicate rows (similarity {args.near_duplicates})")
    cut = split(
        [rows.rows[i] for i in kept],
        shape=rows.shape,
        seed=args.seed,
        dev=args.dev,
        unseen=args.unseen,
        group_by=group,
    )
    parts = {name: [kept[i] for i in indices] for name, indices in cut.items()}
    out = Path(args.out)
    record = write_split(
        rows,
        parts,
        out,
        source=str(rows.path.resolve()),
        seed=args.seed,
        fractions={"dev": args.dev, "unseen": args.unseen},
        evals=args.eval,
        columns=columns,
        near_duplicates=near,
        group_by=group,
    )
    summary = ", ".join(f"{name} {len(indices)}" for name, indices in parts.items())
    print(f"  {summary} rows: {out}" + (f" (grouped by {group})" if group else ""))
    if record.get("split_note"):
        print(f"  {record['split_note']}")
    checks = {name: c for name, c in record["contamination"].items() if c["status"] != "clean"}
    for name, check in checks.items():
        if check["status"] != "overlap":
            print(f"  {name}: {check['status']}: {check['reason']}")
        else:
            overlapping = [parts["train"][i] for i in check["overlapping_rows"]]
            print(
                f"  {name}: {check['status']}; {check['overlapping_items']} of its test items are "
                f"more than half covered by 8-grams of one prompt in source rows {overlapping} "
                f"(largest share {check['max_score']:.0%})"
            )
    return 2 if checks else 0


@_action(
    "generate",
    "write rows with a local model, local CLI subscription, or API teacher",
    spec=arg("YAML generation spec (omit with --prompts and --teacher)", nargs="?"),
    out=flag("output dir for generated/sft/dpo JSONL and generation.json", required=True),
    prompts=flag("prompt file (JSONL/JSON/CSV/text) for teacher generation", metavar="FILE"),
    system_prompt=flag("system prompt (text or @FILE) for teacher", metavar="TEXT_OR_FILE"),
    teacher=flag("teacher backend (vllm://, ollama/, cli:, or API)", metavar="SPEC"),
    with_student=flag("also capture student replies and emit dpo.jsonl", metavar="MODEL"),
    judge=flag("judge to filter rows and verify teacher preference", metavar="SPEC"),
    rubric=flag("rubric text or @FILE for judge filtering", metavar="TEXT_OR_FILE"),
    eval_packs=flag(
        "eval pack for 8-gram check (repeatable)", [], metavar="PACK", names=("--eval-pack",)
    ),
    mask_pii=flag("redact PII/secrets before remote calls", False),
    documents=flag(f"doc/folder/URL for Q&A ({install_command('documents')})", metavar="PATH"),
    use_ocr=flag("with --documents: use docling OCR/tables for scanned PDFs", False),
    allow_urls=flag("with --documents: allow SSRF-checked public HTTP(S) URLs", False),
    no_verify_grounding=flag("with --documents: skip Q&A grounding check", False),
    count=flag("with --documents: questions per document (default 25)", int, metavar="N"),
    best_of=flag("sample N answers and keep best per --reward (default 1)", 1, metavar="N"),
    reward=flag("reward spec scoring answers for --best-of", metavar="SPEC"),
    pairs=flag("write best and worst answer as (chosen, rejected)", False),
)
def _generate(args: argparse.Namespace) -> int:
    from actuator.data.generate import TEACHER_GENERATION_SCHEMA, GenerateOptions, generate

    if not (args.spec or args.prompts or args.documents):
        raise DataRefusal(
            "give a YAML spec, --prompts FILE with --teacher SPEC, or --documents PATH."
        )
    record = generate(
        load_generate_spec(args.spec) if args.spec else None,
        args.out,
        GenerateOptions(
            **_asked(GenerateOptions, args),
            prompts_file=args.prompts,
            verify_grounding=not args.no_verify_grounding,
        ),
        source=str(args.spec or args.prompts or args.documents),
    )
    if record["schema"] == TEACHER_GENERATION_SCHEMA:
        pairs = f" and {record['dpo_rows']} DPO pair(s)" if record["student"] else ""
        print(
            f"generated {record['sft_rows']} SFT row(s){pairs} from {record['total_prompts']} "
            f"prompt(s) (rejected: {record['rejected']}, contaminated: "
            f"{record['contaminated']}): {Path(args.out)}{_unread(record)}"
        )
        return 0
    model = record["spec"]["model"]
    print(f"generated {record['rows']} rows with {model}: {Path(args.out) / 'generated.jsonl'}")
    coverage = record.get("coverage")
    if coverage:
        print(
            f"  grounding: kept {record['grounded_kept']}, dropped "
            f"{record['ungrounded_dropped']}, near-duplicates dropped "
            f"{record['near_duplicates_dropped']}; coverage {coverage['covered_chunks']}"
            f"/{coverage['total_chunks']} chunks ({coverage['coverage_ratio']:.0%}){_unread(record)}"
        )
    if record.get("unread"):
        print(
            f"  {record['unread']} of {record['of']} answers could not be read as the "
            "JSON list of questions and answers the prompt asks for, and gave no rows"
        )
    return 0


@_action(
    "filter",
    "keep the prompts a model solves sometimes but not always, the ones GRPO learns from",
    data=arg("the prompt rows to filter"),
    model=flag("model answering prompts (optional for --stage grade)"),
    reward=flag("reward scorer (optional with --env or --stage generate)", metavar="SPEC"),
    env=flag("RL env (env:/vf:/openenv:/harbor:) scoring each answer", metavar="SPEC"),
    samples=flag("answers per prompt (default 8)", 8, metavar="K"),
    min_pass=flag("min pass rate in [0, 1] (reward >= 0.5 is solved)", float, metavar="FRACTION"),
    max_pass=flag("maximum pass rate in [0.0, 1.0]", float, metavar="FRACTION"),
    enable_thinking=flag("chat template enable_thinking", action=argparse.BooleanOptionalAction),
    reasoning_effort=flag("reasoning_effort for rollout generation", metavar="LEVEL"),
    max_new_tokens=flag(
        "max tokens per answer", 512, metavar="TOKENS", names=("--max-new-tokens", "--max-length")
    ),
    use_vllm=flag("generate rollouts via OpenAI-compatible vLLM server", False),
    vllm_url=flag("OpenAI-compatible vLLM server base URL", metavar="URL"),
    batch_size=flag("prompts per batch (halves automatically on OOM)", int, metavar="N"),
    work_dir=flag("staging dir for resumable 2-phase filtering", metavar="DIR"),
    stage=flag("mode: generate, grade, or all", "all", choices=("all", "generate", "grade")),
    answer_judge=flag("non-same-family answer-equivalence judge spec", metavar="SPEC"),
    judge_reasoning_effort=flag("reasoning_effort for --answer-judge", metavar="LEVEL"),
    out=flag("output file for kept rows (required for all/grade)", metavar="FILE"),
)
def _filter(args: argparse.Namespace) -> int:
    from actuator.data.filter import (
        FILTER_SAMPLES,
        FilterOptions,
        filter_prompts,
        filter_record,
        filter_summary,
    )

    options = FilterOptions(**_asked(FilterOptions, args))
    record = filter_prompts(args.data, options)
    if record["stage"] == "generate":
        samples = record["samples"]
        asked = f" --samples {samples}" if samples != FILTER_SAMPLES else ""
        print(
            f"cached rollouts for {record['total_rows']} prompts (generated "
            f"{record['generated_rows']}, resumed {record['cached_rows']}, {samples} samples "
            f"each): {record['raw_rollouts_path']}\n"
            f"  next: run `actuator data filter {args.data} --stage grade --work-dir "
            f"{record['work_dir']}{asked} --reward SPEC --out KEPT.jsonl`"
        )
        return 0
    kept, left = filter_summary(record, options)
    print(
        f"kept {record['kept_rows']} of {record['total_rows']} prompts, {kept}: {args.out}\n"
        f"  left out {', '.join(left)}; recorded in {filter_record(args.out)}"
    )
    return 0


@_action(
    "traces",
    "import passing agent execution traces (OpenAI, Anthropic, Harbor) into JSONL rows",
    input=arg("agent trace JSON/JSONL file or directory"),
    out=flag("output JSONL for passing conversational rows", required=True, metavar="FILE"),
    min_reward=flag("min reward for scored traces (default 1.0)", 1.0, metavar="SCORE"),
    drop_leaked=flag("drop traces with secrets/PII instead of redacting", False),
    strip_reasoning_blobs=flag(
        "strip encrypted reasoning blobs", action=argparse.BooleanOptionalAction, default=True
    ),
    as_json=as_json("emit the import summary as JSON"),
)
def _traces(args: argparse.Namespace) -> tuple[Any, str]:
    from actuator.harness._traces_records import import_traces

    found = import_traces(
        args.input,
        args.out,
        min_reward=args.min_reward,
        redact_secrets=not args.drop_leaked,
        drop_leaked=args.drop_leaked,
        strip_reasoning_blobs=args.strip_reasoning_blobs,
    )
    blobs = found.get("encrypted_reasoning_blocks_stripped")
    return found, (
        f"imported {found['kept']} passing trace(s) of {found['total_traces']} to {found['out']}\n"
        f"  rejected failed: {found['rejected_failed']}, invalid: {found['rejected_invalid']}, "
        f"dropped leaked: {found['rejected_leaked']}, redacted rows: {found['redacted_rows']} "
        f"(findings: {found['total_pii_findings']})"
        + (f", stripped encrypted reasoning blocks: {blobs}" if blobs else "")
    )


@_action(
    "synth-tasks",
    "synthesize 4-control verified Harbor tasks from operational agent traces",
    traces=arg("operational agent trace file or directory"),
    out=flag("output dir for Harbor tasks and synth_manifest.json", required=True, metavar="DIR"),
    family=flag("task family to synthesize (default all)", "all", choices=("all", *_FAMILIES)),
    verify_mode=flag("verification mode", "static", choices=("static", "local-python", "docker")),
    min_mutant_kill_rate=flag("min mutant kill rate (default 0.5)", 0.5, metavar="RATE"),
    base_image=flag("base image for task Dockerfiles", "python:3.12-slim", metavar="IMAGE"),
    max_tasks=flag("maximum number of synthesized tasks to build", int, metavar="N"),
    require_atif_scan=flag("fail loudly if atif-scan is not installed", False),
    no_atif_scan=flag("skip optional atif-scan trace scanning", False),
    as_json=as_json("emit the synthesis report as JSON"),
)
def _tasks(args: argparse.Namespace) -> tuple[Any, str]:
    from actuator.harness.task_synth import SynthConfig, synthesize_tasks

    if args.require_atif_scan and args.no_atif_scan:
        raise DataRefusal("Pass at most one of --require-atif-scan and --no-atif-scan.")
    if not 0.0 <= args.min_mutant_kill_rate <= 1.0:
        raise DataRefusal(f"--min-mutant-kill-rate {args.min_mutant_kill_rate!r} is not 0.0 to 1.0")
    if args.max_tasks is not None and args.max_tasks < 1:
        raise DataRefusal(f"--max-tasks must be at least 1, got {args.max_tasks!r}")
    traces = Path(args.traces).expanduser()
    if not traces.exists():
        raise DataRefusal(f"Traces path does not exist: {traces}")
    config = SynthConfig(
        **_asked(SynthConfig, args),
        families=args.family,
        enable_atif_scan=not args.no_atif_scan,
    )
    found = synthesize_tasks(traces, args.out, config)
    return found.to_dict(), (
        f"synthesized {len(found.passed_task_ids)} verified Harbor task(s) of "
        f"{found.candidates_built} candidate(s) from {found.traces_read} trace(s) "
        f"({found.verify_mode}): {found.tasks_dir}\n"
        f"  quarantined tasks: {len(found.quarantined_tasks)}, quarantined traces: "
        f"{found.traces_quarantined}, manifest: {found.manifest_path}"
    )


@_action(
    "push",
    "validate a dataset, render its dataset card, and push it to Hugging Face Hub",
    dataset=arg("local dataset file or split directory to push"),
    repo_id=arg("destination Hugging Face dataset repo (owner/name)"),
    public=flag("create/push public Hub repo (default private)", False),
    license=flag("SPDX license for dataset card (default apache-2.0)", "apache-2.0"),
    dry_run=flag("validate and render card without contacting Hub", False),
    allow_pii=flag("allow pushing even if PII/secrets/blobs are found", False),
    as_json=as_json("emit push result or dry-run preview as JSON"),
)
def _push(args: argparse.Namespace) -> tuple[Any, str]:
    from actuator.actuators.hub import push_dataset_to_hub

    pushed = push_dataset_to_hub(
        args.dataset,
        args.repo_id,
        private=not args.public,
        license_id=args.license,
        dry_run=args.dry_run,
        allow_pii=args.allow_pii,
    )
    return pushed, (
        f"{'[dry-run] would push' if pushed['dry_run'] else 'pushed'} {pushed['rows']} "
        f"{pushed['shape']} row(s) to {pushed['repo_id']} "
        f"({'private' if pushed['private'] else 'public'}, license={pushed['license']}): "
        f"{pushed['url']}"
    )


@_action(
    "search",
    "search Hugging Face Hub datasets with license, size, gating, and recipe fit",
    query=arg("search keywords (e.g. 'medical qa', 'dpo preference')"),
    limit=flag("max datasets to return (default 15)", 15, metavar="N"),
    task=flag("optional task hint for recipe fit recommendations", metavar="HINT"),
    as_json=as_json("emit search results as JSON"),
)
def _search(args: argparse.Namespace) -> tuple[Any, str]:
    from actuator.actuators.hub import search_hub_datasets

    found = search_hub_datasets(args.query, limit=args.limit, task_hint=args.task)
    lines = [
        f"{item['id']} | license={item['license']} "
        f"({'commercial-ok' if item['commercial_ok'] else 'check-license'}) "
        f"| size={item['size_category']} | downloads={item['downloads']}"
        f"{' gated' if item['gated'] else ''} | fit={item['recipe_fit']}"
        for item in found
    ]
    return found, "\n".join(lines) or f"no Hub datasets found for {args.query!r}"


@_action(
    "pull",
    "pull traces from SITREP, Langfuse, LangSmith, Braintrust, PostHog, or local files",
)
def _pull(args: argparse.Namespace) -> int:
    from actuator.cli import corpus_cli

    args.corpus_command = "pull"
    return corpus_cli.run(args)


@_action(
    "plan",
    "build a deterministic concept-dataset plan",
    spec=arg("YAML concept dataset spec", metavar="SPEC"),
    out=flag("optional path for plan.json", metavar="FILE"),
    as_json=as_json("print plan as JSON"),
)
def _plan(args: argparse.Namespace) -> tuple[Any, str]:
    from actuator.data.concept import plan_concept_dataset

    plan = plan_concept_dataset(load_concept_spec(args.spec), out_path=args.out)
    counts = plan["counts"]
    said = [
        f"plan {plan['name']} ({plan['method']}): {counts['heldout']} held-out (built first) + "
        f"{counts['train']} train = {counts['total']} rows "
        f"(~{plan['estimated_calls']} calls via {plan['provider']})"
    ]
    if plan["provider_egress_notice"]:
        said.append(f"  {plan['provider_egress_notice']}")
    if args.out:
        said.append(f"  wrote {plan['plan_file']}")
    return plan, "\n".join(said)


@_action(
    "preview",
    "generate a small preview sample from a concept spec",
    spec=arg("YAML concept dataset spec", metavar="SPEC"),
    count=flag("preview rows to generate (default 5)", 5, metavar="N"),
    as_json=as_json("print preview as JSON"),
)
def _preview(args: argparse.Namespace) -> tuple[Any, str]:
    from actuator.data.concept import preview_concept_dataset
    from actuator.data.synth import prompt_text

    shown = preview_concept_dataset(load_concept_spec(args.spec), preview_count=args.count)
    asked = (prompt_text(row).replace("\n", " ")[:120] for row in shown["rows"])
    return shown, (
        f"preview {shown['name']} ({shown['method']}): {shown['generated']}/"
        f"{shown['requested_preview']} rows generated (rejected: {shown['rejected']}){_unread(shown)}"
        + "".join(f"\n  [{number}] {text}" for number, text in enumerate(asked, 1))
    )


@_action(
    "build",
    "build a concept dataset (held-out first, SHA-256)",
    spec=arg("YAML concept dataset spec", metavar="SPEC"),
    out=flag("output directory for dataset files", required=True, metavar="DIR"),
    as_json=as_json("print build manifest as JSON"),
)
def _build(args: argparse.Namespace) -> tuple[Any, str]:
    from actuator.data.concept import build_concept_dataset

    built = build_concept_dataset(load_concept_spec(args.spec), args.out)
    kept = built["rl_sanity_kept"]
    dropped = built["rl_sanity_dropped"]
    return built, (
        f"built {built['name']} ({built['method']}): {built['heldout_rows']} held-out + "
        f"{built['train_rows']} train rows (rejected: {built['rejected_total']}"
        + (f", rl_sanity={kept} kept/{dropped} dropped" if kept or dropped else "")
        + f"): {args.out}{_unread(built)}"
    )


@_action(
    "distill-prompt",
    "distill a system prompt into weight-trainable rows",
    system_prompt=flag("system prompt text or @FILE to distill", metavar="TEXT_OR_FILE"),
    prompts=flag("prompt file (JSONL, JSON, CSV, or text)", metavar="FILE"),
    teacher=flag("teacher provider spec", metavar="SPEC"),
    out=flag("output directory for distilled dataset", metavar="DIR"),
    bake_template=flag("HF/MLX model dir for chat_template baking", metavar="MODEL_DIR"),
    residual_prompt=flag("residual system prompt text or @FILE", metavar="TEXT_OR_FILE"),
    student_model=flag("student model", "Qwen/Qwen3-4B", metavar="MODEL", names=("--student",)),
    name=flag("run/dataset name", metavar="NAME"),
    max_samples=flag("cap total prompts before splitting", int, metavar="N"),
    seed=flag("deterministic split seed (default 42)", 42),
    judge=flag("optional judge provider spec", metavar="SPEC"),
    rubric=flag("optional rubric text or @FILE", metavar="TEXT_OR_FILE"),
    mask_pii=flag("redact PII/secrets before remote calls", False),
    as_json=as_json("print manifest as JSON"),
)
def _distill(args: argparse.Namespace) -> tuple[Any, str]:
    from pydantic import ValidationError

    from actuator.data import distill_prompt

    target = None
    if args.bake_template:
        residual = args.residual_prompt or (None if args.out else args.system_prompt)
        target = distill_prompt.bake_target(args.bake_template, residual)
    if target and not args.out:
        baked = distill_prompt.bake_system_prompt_into_chat_template(*target)
        return baked, (
            f"baked residual system prompt into {baked['tokenizer_config_path']} "
            f"(verified={baked['verified']}, jinja2_roundtrip={baked['jinja2_roundtrip']})\n"
            f"  backup: {baked['backup_path']}"
        )
    missing = [
        f"--{name.replace('_', '-')}"
        for name in ("system_prompt", "prompts", "teacher", "out")
        if not getattr(args, name)
    ]
    if missing:
        raise DataRefusal(
            f"`actuator data distill-prompt` requires {', '.join(missing)} (or "
            "--bake-template MODEL_DIR --residual-prompt TEXT|@FILE)."
        )
    given = {k: getattr(args, k) for k in PromptDistillSpec.model_fields if hasattr(args, k)}
    given.update(name=args.name or Path(args.out).name, prompts_file=args.prompts)
    try:
        spec = PromptDistillSpec(**given)
    except ValidationError as exc:
        found = (f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}" for e in exc.errors())
        raise DataRefusal(f"invalid distill-prompt options: {'; '.join(found)}") from None
    written = distill_prompt.distill_system_prompt(spec, args.out)
    files = written["files"]
    said = (
        f"distilled system prompt into {written['accepted']} training rows (rejected: "
        f"{written['rejected']}, held-out: {written['heldout_count']}, system prompt stripped): "
        f"{args.out}\n"
        f"  train:  {files['train_no_sysprompt']}\n"
        f"  recipe: {files['distill_recipe']}\n"
        f"  eval:   {files['eval_plan']}{_unread(written)}"
    )
    if target:
        baked = distill_prompt.bake_system_prompt_into_chat_template(*target)
        written["chat_template_bake"] = baked
        said += f"\n  baked:  {baked['tokenizer_config_path']} (verified={baked['verified']})"
    return written, said


def add_arguments(parser: argparse.ArgumentParser) -> None:
    from actuator.cli.corpus_cli import PullFlags

    declared = {name: (about, flags) for name, (about, flags, _) in _ACTIONS.items()}
    add_actions(parser, "data_command", declared | {"pull": (_ACTIONS["pull"][0], PullFlags)})


def run(args: argparse.Namespace) -> int:
    said = _ACTIONS[args.data_command][2](args)
    if isinstance(said, int):
        return said
    document, text = said
    print(json.dumps(document, indent=2, ensure_ascii=False) if args.as_json else text)
    return 0

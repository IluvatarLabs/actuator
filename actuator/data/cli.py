"""``actuator data {validate|split|generate|filter|traces|pull|synth-tasks|push|search}`` CLI."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from itertools import groupby
from pathlib import Path
from typing import Any

from actuator.data._synth import write_jsonl_safe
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

__all__ = ["COMMAND", "HELP", "SPLIT_DEFAULTS", "add_arguments", "run"]

COMMAND = "data"
HELP = (
    "validate, split, generate, filter, import traces, synthesize Harbor tasks, search or "
    "push datasets"
)
SPLIT_DEFAULTS = {"seed": 0, "dev": 0.1, "unseen": 0.1}
_KINDS = sorted({kind for kinds in SHAPES.values() for kind in kinds})
_FILTER_SAMPLES = 8
_FILTER_TOKENS = 512


def _add_opts(
    parser: argparse.ArgumentParser, specs: tuple[tuple[tuple[str, ...], dict[str, Any]], ...]
) -> None:
    for flags, kwargs in specs:
        parser.add_argument(*flags, **kwargs)


def _add_validate_and_split(sub: Any) -> None:
    check = sub.add_parser(
        "validate", help="map a file's rows to one TRL format and say which methods train on it"
    )
    _add_opts(
        check,
        (
            (("file",), {}),
            (
                ("--method",),
                {"choices": _KINDS, "help": "refuse unless this method trains on the rows"},
            ),
            (
                ("--model",),
                {
                    "default": None,
                    "metavar": "MODEL",
                    "help": "show row 1's tokens as MODEL's tokenizer lays them out for training",
                },
            ),
            (
                ("--scrub-pii",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": (
                        "mask detected PII and secrets in the validated rows (write with "
                        "--out FILE)"
                    ),
                },
            ),
            (
                ("--strip-reasoning-blobs",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": (
                        "strip opaque encrypted reasoning blocks/signatures (write with --out FILE)"
                    ),
                },
            ),
            (
                ("--group-by",),
                {
                    "default": None,
                    "metavar": "COL",
                    "help": (
                        "audit group counts and missing group values for a "
                        "patient/study/repo/scaffold column"
                    ),
                },
            ),
            (
                ("--dedupe",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": (
                        "remove near-duplicate rows using 5-gram Jaccard/MinHash (write with "
                        "--out FILE)"
                    ),
                },
            ),
            (
                ("--threshold",),
                {
                    "type": float,
                    "default": 0.85,
                    "metavar": "THRESHOLD",
                    "help": "similarity threshold for --dedupe (default 0.85)",
                },
            ),
            (
                ("--out",),
                {
                    "default": None,
                    "metavar": "FILE",
                    "help": (
                        "optional output JSONL path to write cleaned rows when using "
                        "--scrub-pii or --dedupe"
                    ),
                },
            ),
            (
                ("--quality-json",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": "emit the full dataset validation and quality report as JSON",
                },
            ),
            (
                ("--preview",),
                {
                    "type": int,
                    "default": 0,
                    "metavar": "N",
                    "help": "preview up to N validated rows with zero model weights loaded",
                },
            ),
        ),
    )

    cut = sub.add_parser(
        "split", help="write train/dev/unseen files and split.json; check them against --eval packs"
    )
    _add_opts(
        cut,
        (
            (("file",), {}),
            (("--out",), {"required": True, "help": "the directory for the split files"}),
            (
                ("--method",),
                {"choices": _KINDS, "help": "refuse unless this method trains on the rows"},
            ),
            (
                ("--columns",),
                {
                    "default": None,
                    "metavar": "SRC=DST[,SRC=DST]",
                    "help": (
                        f"name the columns to read, each as one of {', '.join(TARGETS)} or as "
                        "itself"
                    ),
                },
            ),
            (("--seed",), {"type": int, "default": SPLIT_DEFAULTS["seed"]}),
            (
                ("--dev",),
                {
                    "type": float,
                    "default": SPLIT_DEFAULTS["dev"],
                    "help": (
                        "fraction of distinct rows held out for development (0.1 default; 0 "
                        "holds none)"
                    ),
                },
            ),
            (
                ("--unseen",),
                {
                    "type": float,
                    "default": SPLIT_DEFAULTS["unseen"],
                    "help": "fraction of distinct rows held out unseen (0.1 default)",
                },
            ),
            (
                ("--eval",),
                {
                    "action": "append",
                    "default": [],
                    "metavar": "EVAL",
                    "help": (
                        "evaluation pack or lm-eval:<task> checked via Tulu 3 8-gram "
                        "decontamination (repeatable)"
                    ),
                },
            ),
            (
                ("--near-duplicates",),
                {
                    "type": float,
                    "nargs": "?",
                    "const": 0.9,
                    "default": None,
                    "metavar": "THRESHOLD",
                    "help": (
                        "drop near-duplicate rows before splitting at similarity >= "
                        "THRESHOLD (default 0.9)"
                    ),
                },
            ),
            (
                ("--group-by",),
                {
                    "default": None,
                    "metavar": "COL",
                    "help": "group-stratified split column (zero cross-split group leakage)",
                },
            ),
        ),
    )


def _add_generate_and_filter(sub: Any) -> None:
    make = sub.add_parser(
        "generate", help="write rows with a local model, local CLI subscription, or API teacher"
    )
    _add_opts(
        make,
        (
            (
                ("spec",),
                {
                    "nargs": "?",
                    "default": None,
                    "help": (
                        "optional YAML generation spec (omit when passing --prompts and --teacher)"
                    ),
                },
            ),
            (
                ("--out",),
                {
                    "required": True,
                    "help": (
                        "output directory for generated.jsonl or "
                        "sft.jsonl/dpo.jsonl/paired_all.jsonl and generation.json"
                    ),
                },
            ),
            (
                ("--prompts",),
                {
                    "default": None,
                    "metavar": "FILE",
                    "help": (
                        "prompt list file (JSONL, JSON, CSV, or plain text) for teacher data "
                        "generation"
                    ),
                },
            ),
            (
                ("--system-prompt",),
                {
                    "default": None,
                    "metavar": "TEXT_OR_FILE",
                    "help": "system prompt (inline text or @FILE) sent to the teacher",
                },
            ),
            (
                ("--teacher",),
                dict(
                    default=None,
                    metavar="SPEC",
                    help="teacher backend (vllm://..., ollama/<model>, cli:claude, or API model)",
                ),
            ),
            (
                ("--with-student",),
                {
                    "default": None,
                    "metavar": "MODEL",
                    "help": (
                        "capture student base model replies beside teacher replies and emit "
                        "dpo.jsonl"
                    ),
                },
            ),
            (
                ("--judge",),
                dict(
                    default=None,
                    metavar="SPEC",
                    help=(
                        "optional judge to filter accepted rows and verify "
                        "teacher-over-student preference"
                    ),
                ),
            ),
            (
                ("--rubric",),
                {
                    "default": None,
                    "metavar": "TEXT_OR_FILE",
                    "help": "optional rubric text or @FILE for judge filtering",
                },
            ),
            (
                ("--eval-pack",),
                {
                    "action": "append",
                    "default": [],
                    "metavar": "PACK",
                    "dest": "eval_packs",
                    "help": "evaluation pack checked via 8-gram decontamination (repeatable)",
                },
            ),
            (
                ("--mask-pii",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": (
                        "redact detected secrets and PII before sending prompts to a remote "
                        "API or local CLI"
                    ),
                },
            ),
            (
                ("--documents",),
                {
                    "default": None,
                    "metavar": "PATH",
                    "help": (
                        "document, folder, or public URL (with --allow-urls) to generate Q&A "
                        f"from ({install_command('documents')})"
                    ),
                },
            ),
            (
                ("--use-ocr",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": (
                        "with --documents: use optional docling OCR and table extraction for "
                        "scanned PDFs"
                    ),
                },
            ),
            (
                ("--allow-urls",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": "with --documents: allow fetching public HTTP(S) URLs (SSRF-checked)",
                },
            ),
            (
                ("--no-verify-grounding",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": (
                        "with --documents: skip source-passage grounding verification on "
                        "generated Q&A pairs"
                    ),
                },
            ),
            (
                ("--count",),
                {
                    "type": int,
                    "default": None,
                    "metavar": "N",
                    "help": "with --documents: questions to write per document (default 25)",
                },
            ),
            (
                ("--best-of",),
                {
                    "type": int,
                    "default": 1,
                    "metavar": "N",
                    "help": (
                        "answer each prompt N times and keep the answer --reward scores best "
                        "(default 1)"
                    ),
                },
            ),
            (
                ("--reward",),
                dict(
                    default=None, metavar="SPEC", help="reward spec scoring answers for --best-of"
                ),
            ),
            (
                ("--pairs",),
                {
                    "action": "store_true",
                    "help": (
                        "write the best and the worst answer as a preference pair (chosen, "
                        "rejected)"
                    ),
                },
            ),
        ),
    )

    keep = sub.add_parser(
        "filter",
        help="keep the prompts a model solves sometimes but not always, the ones GRPO learns from",
    )
    _add_opts(
        keep,
        (
            (("data",), {"help": "the prompt rows to filter"}),
            (
                ("--model",),
                {
                    "default": None,
                    "help": (
                        "the model that answers them (optional when resuming --stage grade "
                        "from --work-dir)"
                    ),
                },
            ),
            (
                ("--reward",),
                dict(
                    default=None,
                    metavar="SPEC",
                    help=(
                        "what scores each answer (optional when --env or --stage generate is given)"
                    ),
                ),
            ),
            (
                ("--env",),
                dict(
                    default=None,
                    metavar="SPEC",
                    help=(
                        "optional RL environment (env:, vf:, openenv:, or harbor:) used to "
                        "score each answer"
                    ),
                ),
            ),
            (
                ("--samples",),
                {
                    "type": int,
                    "default": _FILTER_SAMPLES,
                    "metavar": "K",
                    "help": f"answers per prompt (default {_FILTER_SAMPLES})",
                },
            ),
            (
                ("--min-pass",),
                {
                    "type": float,
                    "default": None,
                    "metavar": "FRACTION",
                    "help": "minimum pass rate in [0.0, 1.0] (reward >= 0.5 counts as solved)",
                },
            ),
            (
                ("--max-pass",),
                {
                    "type": float,
                    "default": None,
                    "metavar": "FRACTION",
                    "help": "maximum pass rate in [0.0, 1.0]",
                },
            ),
            (
                ("--enable-thinking",),
                {
                    "action": argparse.BooleanOptionalAction,
                    "default": None,
                    "help": "set enable_thinking explicitly on the model's chat template",
                },
            ),
            (
                ("--reasoning-effort",),
                {
                    "default": None,
                    "metavar": "LEVEL",
                    "help": "optional reasoning_effort level passed to rollout generation",
                },
            ),
            (
                ("--max-new-tokens", "--max-length"),
                {
                    "dest": "max_new_tokens",
                    "type": int,
                    "default": _FILTER_TOKENS,
                    "metavar": "TOKENS",
                    "help": f"maximum tokens generated per answer (default {_FILTER_TOKENS})",
                },
            ),
            (
                ("--use-vllm",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": "generate rollouts through an OpenAI-compatible vLLM server",
                },
            ),
            (
                ("--vllm-url",),
                {
                    "default": None,
                    "metavar": "URL",
                    "help": "OpenAI-compatible vLLM server base URL",
                },
            ),
            (
                ("--batch-size",),
                {
                    "type": int,
                    "default": None,
                    "metavar": "N",
                    "help": "prompts generated per inference batch (halves automatically on OOM)",
                },
            ),
            (
                ("--work-dir",),
                {
                    "default": None,
                    "metavar": "DIR",
                    "help": "staging directory for resumable 2-phase filtering",
                },
            ),
            (
                ("--stage",),
                {
                    "default": "all",
                    "choices": ("all", "generate", "grade"),
                    "help": "two-stage execution mode: generate, grade, or all (default)",
                },
            ),
            (
                ("--answer-judge",),
                dict(
                    default=None,
                    metavar="SPEC",
                    help="optional non-same-family answer-equivalence judge spec",
                ),
            ),
            (
                ("--judge-reasoning-effort",),
                {
                    "default": None,
                    "metavar": "LEVEL",
                    "help": "optional reasoning_effort forwarded to --answer-judge",
                },
            ),
            (
                ("--out",),
                {
                    "default": None,
                    "metavar": "FILE",
                    "help": (
                        "output file for kept rows (required for --stage all and --stage grade)"
                    ),
                },
            ),
        ),
    )


def _add_trace_and_hub_parsers(sub: Any) -> None:
    tr = sub.add_parser(
        "traces",
        help="import passing agent execution traces (OpenAI, Anthropic, Harbor) into JSONL rows",
    )
    _add_opts(
        tr,
        (
            (("input",), {"help": "agent trace JSON/JSONL file or directory"}),
            (
                ("--out",),
                {
                    "required": True,
                    "metavar": "FILE",
                    "help": "output JSONL file for passing conversational training rows",
                },
            ),
            (
                ("--min-reward",),
                {
                    "type": float,
                    "default": 1.0,
                    "metavar": "SCORE",
                    "help": "minimum reward required to keep reward-scored traces (default 1.0)",
                },
            ),
            (
                ("--drop-leaked",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": "drop traces containing secrets or PII instead of redacting them",
                },
            ),
            (
                ("--strip-reasoning-blobs",),
                {
                    "action": argparse.BooleanOptionalAction,
                    "default": True,
                    "help": "strip opaque encrypted reasoning blocks/signatures by default",
                },
            ),
            (
                ("--json",),
                {
                    "action": "store_true",
                    "default": False,
                    "dest": "as_json",
                    "help": "emit the import summary as JSON",
                },
            ),
        ),
    )

    st = sub.add_parser(
        "synth-tasks",
        help="synthesize 4-control verified Harbor tasks from operational agent traces",
    )
    _add_opts(
        st,
        (
            (("traces",), {"help": "operational agent trace file or directory"}),
            (
                ("--out",),
                {
                    "required": True,
                    "metavar": "DIR",
                    "help": (
                        "output directory for verified Harbor task bundles and synth_manifest.json"
                    ),
                },
            ),
            (
                ("--family",),
                {
                    "default": "all",
                    "choices": ("all", "repair", "build", "extend"),
                    "help": "task family to synthesize (default all)",
                },
            ),
            (
                ("--verify-mode",),
                {
                    "default": "static",
                    "choices": ("static", "local-python", "docker"),
                    "help": "task verification mode: static (default), docker, or local-python",
                },
            ),
            (
                ("--min-mutant-kill-rate",),
                {
                    "type": float,
                    "default": 0.5,
                    "metavar": "RATE",
                    "help": (
                        "minimum fraction of injected mutants a synthesized verifier must "
                        "kill (default 0.5)"
                    ),
                },
            ),
            (
                ("--base-image",),
                {
                    "default": "python:3.12-slim",
                    "metavar": "IMAGE",
                    "help": "base container image for synthesized task Dockerfiles",
                },
            ),
            (
                ("--max-tasks",),
                {
                    "type": int,
                    "default": None,
                    "metavar": "N",
                    "help": "maximum number of synthesized tasks to build",
                },
            ),
            (
                ("--require-atif-scan",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": "fail loudly if atif-scan is not installed",
                },
            ),
            (
                ("--no-atif-scan",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": "skip optional atif-scan trace scanning during synthesis",
                },
            ),
            (
                ("--json",),
                {
                    "action": "store_true",
                    "default": False,
                    "dest": "as_json",
                    "help": "emit the synthesis report as JSON",
                },
            ),
        ),
    )

    dp = sub.add_parser(
        "push", help="validate a dataset, render its dataset card, and push it to Hugging Face Hub"
    )
    _add_opts(
        dp,
        (
            (("dataset",), {"help": "local dataset file or split directory to push"}),
            (("repo_id",), {"help": "destination Hugging Face dataset repository (owner/name)"}),
            (
                ("--public",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": "create or push to a public Hub dataset repository (default private)",
                },
            ),
            (
                ("--license",),
                {
                    "default": "apache-2.0",
                    "metavar": "LICENSE",
                    "help": (
                        "SPDX license identifier written to the dataset card (default apache-2.0)"
                    ),
                },
            ),
            (
                ("--dry-run",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": (
                        "validate locally and render the dataset card without contacting the Hub"
                    ),
                },
            ),
            (
                ("--allow-pii",),
                {
                    "action": "store_true",
                    "default": False,
                    "help": (
                        "explicitly allow pushing even if PII/secrets or encrypted reasoning "
                        "blocks are detected"
                    ),
                },
            ),
            (
                ("--json",),
                {
                    "action": "store_true",
                    "default": False,
                    "dest": "as_json",
                    "help": "emit the push result or dry-run preview as JSON",
                },
            ),
        ),
    )

    sr = sub.add_parser(
        "search", help="search Hugging Face Hub datasets with license, size, gating, and recipe fit"
    )
    _add_opts(
        sr,
        (
            (("query",), {"help": "search keywords (e.g. 'medical qa', 'dpo preference')"}),
            (
                ("--limit",),
                {
                    "type": int,
                    "default": 15,
                    "metavar": "N",
                    "help": "maximum number of datasets to return (default 15)",
                },
            ),
            (
                ("--task",),
                {
                    "default": None,
                    "metavar": "HINT",
                    "help": "optional task hint to guide recipe fit recommendations",
                },
            ),
            (
                ("--json",),
                {
                    "action": "store_true",
                    "default": False,
                    "dest": "as_json",
                    "help": "emit search results as JSON",
                },
            ),
        ),
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="data_command", required=True)
    _add_validate_and_split(sub)
    _add_generate_and_filter(sub)
    _add_trace_and_hub_parsers(sub)

    from actuator.cli.corpus_cli import add_pull_arguments
    from actuator.data.concept import register_concept_and_distill_commands

    add_pull_arguments(
        sub.add_parser(
            "pull",
            help=(
                "pull traces from SITREP, Langfuse, LangSmith, Braintrust, PostHog, or local "
                "files into a corpus"
            ),
        )
    )
    register_concept_and_distill_commands(sub)


def _run_pull(args: argparse.Namespace) -> int:
    from actuator.cli.corpus_cli import build_pull_filters
    from actuator.data.corpus import pull_trace_corpus

    manifest = pull_trace_corpus(
        args.source,
        out_dir=args.out,
        shape=args.shape,
        host=args.host,
        project=args.project,
        filters=build_pull_filters(args),
        limit=args.limit,
        redact_pii=not bool(args.no_redact_pii),
        strip_reasoning_blobs=not bool(args.keep_reasoning_blobs),
        allow_insecure_http=bool(args.allow_insecure_http),
        allow_private_lan=bool(getattr(args, "allow_private_lan", False)),
        allow_env_credentials_on_custom_host=bool(getattr(args, "allow_env_credentials", False)),
    )
    if args.as_json:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0
    red = manifest["redaction"]
    print(
        (
            f"pulled {manifest['row_count']} {manifest['shape']} row(s) from "
            f"{manifest['source']} to {manifest['rows_path']}"
        )
    )
    print(
        (
            f"  fetched: {manifest['total_fetched']}, filtered out: {manifest['filtered_out']}"
            f", skipped unusable: {manifest['skipped_unusable']}, redacted rows: "
            f"{red['redacted_rows']} (findings: {red['total_findings']})"
        )
    )
    print(f"  manifest: {manifest['manifest_path']}")
    return 0


def _run_traces(args: argparse.Namespace) -> int:
    from actuator.data.traces import import_traces

    summary = import_traces(
        args.input,
        args.out,
        min_reward=args.min_reward,
        redact_secrets=not args.drop_leaked,
        drop_leaked=bool(args.drop_leaked),
        strip_reasoning_blobs=bool(getattr(args, "strip_reasoning_blobs", True)),
    )
    if args.as_json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    print(
        (
            f"imported {summary['kept']} passing trace(s) of {summary['total_traces']} to "
            f"{summary['out']}"
        )
    )
    enc_note = (
        f", stripped encrypted reasoning blocks: {summary['encrypted_reasoning_blocks_stripped']}"
        if summary.get("encrypted_reasoning_blocks_stripped")
        else ""
    )
    print(
        f"  rejected failed: {summary['rejected_failed']}, invalid: {summary['rejected_invalid']}, "
        f"dropped leaked: {summary['rejected_leaked']}, redacted rows: {summary['redacted_rows']} "
        f"(findings: {summary['total_pii_findings']}){enc_note}"
    )
    return 0


def _run_synth_tasks(args: argparse.Namespace) -> int:
    if args.require_atif_scan and args.no_atif_scan:
        raise DataRefusal("Pass at most one of --require-atif-scan and --no-atif-scan.")
    if not (0.0 <= float(args.min_mutant_kill_rate) <= 1.0):
        raise DataRefusal(
            f"--min-mutant-kill-rate must be between 0.0 and 1.0, got {args.min_mutant_kill_rate!r}"
        )
    if args.max_tasks is not None and args.max_tasks < 1:
        raise DataRefusal(f"--max-tasks must be at least 1, got {args.max_tasks!r}")
    traces_path = Path(args.traces).expanduser()
    if not traces_path.exists():
        raise DataRefusal(f"Traces path does not exist: {traces_path}")

    from actuator.harness.task_synth import synthesize_tasks

    report = synthesize_tasks(
        traces_path,
        args.out,
        families=("repair", "build", "extend") if args.family == "all" else (args.family,),
        verify_mode=str(args.verify_mode).replace("-", "_"),
        min_mutant_kill_rate=float(args.min_mutant_kill_rate),
        base_image=str(args.base_image),
        max_tasks=args.max_tasks,
        require_atif_scan=bool(args.require_atif_scan),
        enable_atif_scan=not bool(args.no_atif_scan),
    )
    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(
        (
            f"synthesized {len(report.passed_task_ids)} verified Harbor task(s) of "
            f"{report.candidates_built} candidate(s) from {report.traces_read} trace(s) ("
            f"{report.verify_mode}): {report.tasks_dir}"
        )
    )
    print(
        (
            f"  quarantined tasks: {len(report.quarantined_tasks)}, quarantined traces: "
            f"{report.traces_quarantined}, manifest: {report.manifest_path}"
        )
    )
    return 0


def _run_push(args: argparse.Namespace) -> int:
    from actuator.actuators.hub import push_dataset_to_hub

    result = push_dataset_to_hub(
        args.dataset,
        args.repo_id,
        private=not args.public,
        license_id=args.license,
        dry_run=bool(args.dry_run),
        allow_pii=bool(getattr(args, "allow_pii", False)),
    )
    if args.as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    vis = "private" if result["private"] else "public"
    prefix = "[dry-run] would push" if result["dry_run"] else "pushed"
    print(
        (
            f"{prefix} {result['rows']} {result['shape']} row(s) to {result['repo_id']} ({vis}"
            f", license={result['license']}): {result['url']}"
        )
    )
    return 0


def _run_search(args: argparse.Namespace) -> int:
    from actuator.actuators.hub import search_hub_datasets

    results = search_hub_datasets(args.query, limit=args.limit, task_hint=args.task)
    if args.as_json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return 0
    if not results:
        print(f"no Hub datasets found for {args.query!r}")
        return 0
    for item in results:
        comm = "commercial-ok" if item["commercial_ok"] else "check-license"
        gate = " gated" if item["gated"] else ""
        print(
            (
                f"{item['id']} | license={item['license']} ({comm}) | size="
                f"{item['size_category']} | downloads={item['downloads']}{gate} | fit="
                f"{item['recipe_fit']}"
            )
        )
    return 0


def _run_generate(args: argparse.Namespace) -> int:
    from actuator.data.generate import TEACHER_GENERATION_SCHEMA, generate
    from actuator.recipes.data import load_generate_spec

    loaded_spec = load_generate_spec(args.spec) if args.spec is not None else None
    if loaded_spec is None and args.prompts is None and args.documents is None:
        raise DataRefusal(
            "Pass a YAML generation spec, --prompts FILE with --teacher SPEC, or --documents PATH."
        )
    record = generate(
        loaded_spec,
        args.out,
        source=str(args.spec or args.prompts or args.documents),
        documents=args.documents,
        best_of=args.best_of,
        reward=args.reward,
        pairs=args.pairs,
        count=args.count,
        prompts_file=args.prompts,
        system_prompt=args.system_prompt,
        teacher=args.teacher,
        with_student=args.with_student,
        judge=args.judge,
        rubric=args.rubric,
        eval_packs=tuple(args.eval_packs or ()),
        mask_pii=bool(args.mask_pii),
        verify_grounding=not bool(getattr(args, "no_verify_grounding", False)),
        use_ocr=bool(getattr(args, "use_ocr", False)),
        allow_urls=bool(getattr(args, "allow_urls", False)),
    )
    if record.get("schema") == TEACHER_GENERATION_SCHEMA:
        dpo_note = f" and {record['dpo_rows']} DPO pair(s)" if record.get("student") else ""
        print(
            (
                f"generated {record['sft_rows']} SFT row(s){dpo_note} from "
                f"{record['total_prompts']} prompt(s) (rejected: {record['rejected']}, "
                f"contaminated: {record['contaminated']}): {Path(args.out)}"
            )
        )
        return 0
    print(
        (
            f"generated {record['rows']} rows with {record['spec']['model']}: "
            f"{Path(args.out) / 'generated.jsonl'}"
        )
    )
    if "coverage" in record:
        cov = record["coverage"]
        print(
            (
                f"  grounding: kept {record.get('grounded_kept', 0)}, dropped "
                f"{record.get('ungrounded_dropped', 0)}, near-duplicates dropped "
                f"{record.get('near_duplicates_dropped', 0)}; coverage {cov['covered_chunks']}"
                f"/{cov['total_chunks']} chunks ({cov['coverage_ratio']:.0%})"
            )
        )
    if record.get("unread"):
        print(
            (
                f"  {record['unread']} of {record['of']} answers could not be read as the "
                "JSON list of questions and answers the prompt asks for, and gave no rows"
            )
        )
    return 0


def _run_filter(args: argparse.Namespace) -> int:
    from actuator.data.generate import filter_prompts, filter_record

    record = filter_prompts(
        args.data,
        model=args.model,
        reward=args.reward,
        env=args.env,
        samples=args.samples,
        out=args.out,
        work_dir=getattr(args, "work_dir", None),
        stage=getattr(args, "stage", "all"),
        min_pass=args.min_pass,
        max_pass=args.max_pass,
        enable_thinking=args.enable_thinking,
        reasoning_effort=getattr(args, "reasoning_effort", None),
        max_new_tokens=args.max_new_tokens,
        use_vllm=args.use_vllm,
        vllm_url=args.vllm_url,
        batch_size=args.batch_size,
        answer_judge=getattr(args, "answer_judge", None),
        judge_reasoning_effort=getattr(args, "judge_reasoning_effort", None),
    )
    if record.get("stage") == "generate":
        print(
            (
                f"cached rollouts for {record['total_rows']} prompts (generated "
                f"{record['generated_rows']}, resumed {record['cached_rows']}, "
                f"{record['samples']} samples each): {record['raw_rollouts_path']}"
            )
        )
        s_flag = (
            f" --samples {record['samples']}" if int(record["samples"]) != _FILTER_SAMPLES else ""
        )
        print(
            (
                f"  next: run `actuator data filter {args.data} --stage grade --work-dir "
                f"{record['work_dir']}{s_flag} --reward SPEC --out KEPT.jsonl`"
            )
        )
        return 0
    display_model = record.get("model") or args.model or "model"
    if record["rule"] == "band":
        low = f"at least {args.min_pass:g}" if args.min_pass is not None else "above 0"
        high = f"at most {args.max_pass:g}" if args.max_pass is not None else "below 1"
        kept_what = f"the ones {display_model} solves at a rate {low} and {high}"
        details = [
            f"{record['dropped_all_pass']} always solved",
            f"{record['dropped_all_fail']} never solved",
        ]
        if record.get("dropped_out_of_band"):
            details.append(f"{record['dropped_out_of_band']} solved at a rate outside the band")
    else:
        kept_what = f"the ones whose answers from {display_model} scored differently"
        other = record["all_alike"] - record["always_solved"] - record["never_solved"]
        details = [
            f"{record['all_alike']} whose answers all scored the same ({record['always_solved']} scored 1 every time, "
            f"{record['never_solved']} scored 0 every time"
            + (f", {other} the same other score every time" if other else "")
            + ")"
        ]
    print(f"kept {record['kept_rows']} of {record['total_rows']} prompts, {kept_what}: {args.out}")
    if record.get("dropped_unscored"):
        details.append(f"{record['dropped_unscored']} whose answers could not be scored")
    print(f"  left out {', '.join(details)}; recorded in {filter_record(args.out)}")
    return 0


def _resolve_columns(args: argparse.Namespace) -> dict[str, str] | None:
    text = getattr(args, "columns", None)
    columns = parse_columns(text) if text else None
    group_by = getattr(args, "group_by", None)
    if (
        columns is not None
        and group_by
        and group_by not in columns
        and group_by not in columns.values()
    ):
        columns = {**columns, group_by: group_by}
    return columns


def _run_validate(args: argparse.Namespace) -> int:
    from actuator.data.quality import curate_dataset

    group_by = getattr(args, "group_by", None)
    rows = validate(args.file, args.method, columns=_resolve_columns(args), check_quality=False)
    threshold = float(getattr(args, "threshold", 0.85))
    if not (0.0 < threshold <= 1.0):
        raise DataRefusal(f"--threshold must be in (0, 1], got {threshold!r}")
    preview_n = int(getattr(args, "preview", 0) or 0)
    if preview_n < 0:
        raise DataRefusal(f"--preview must be >= 0, got {preview_n!r}")

    curated_rows, q_report = curate_dataset(
        rows.rows,
        dedupe=bool(getattr(args, "dedupe", False)),
        scrub_pii=bool(getattr(args, "scrub_pii", False)),
        strip_reasoning_blobs=bool(getattr(args, "strip_reasoning_blobs", False)),
        group_by=group_by,
        near_dup_threshold=threshold,
    )
    row_previews = None
    if preview_n > 0:
        from actuator.data.corpus import format_row_previews, preview_rows

        row_previews = preview_rows(curated_rows, limit=preview_n)
    out_path = getattr(args, "out", None)
    if out_path:
        write_jsonl_safe(Path(out_path).expanduser(), curated_rows)
    if getattr(args, "quality_json", False):
        print(
            json.dumps(
                {
                    "path": str(rows.path),
                    "shape": rows.shape,
                    "methods": list(rows.methods),
                    "rows": len(curated_rows),
                    "original_rows": len(rows.rows),
                    "read": dict(rows.read),
                    "auto_mapped": dict(rows.auto_mapped),
                    "unused_columns": list(rows.unused_columns),
                    **({"out": str(out_path)} if out_path else {}),
                    **({"preview": row_previews} if row_previews is not None else {}),
                    "quality": q_report,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    print(f"{rows.path}: {len(curated_rows)} rows, {rows.shape}; trains {', '.join(rows.methods)}")
    if rows.auto_mapped:
        print(
            f"  auto-mapped columns: {', '.join(f'{s}={d}' for s, d in rows.auto_mapped.items())}"
        )
    struct = q_report["structure"]
    pii = q_report["pii"]
    enc = q_report["encrypted_reasoning"]
    near = q_report["near_duplicates"]
    print(
        f"  quality: structural issues {struct['issue_rows']}, "
        f"PII/secrets {pii['total_findings']} in {pii['affected_rows']} row(s){' (scrubbed)' if pii.get('scrubbed') else ''}, "
        f"encrypted reasoning {enc['total_blocks']} in {enc['affected_rows']} row(s){' (stripped)' if enc.get('stripped') else ''}, "
        f"near-duplicates {near['duplicate_count']}{' (removed)' if near.get('applied') else ''}"
    )
    gd = q_report.get("group_distribution")
    if gd:
        print(
            (
                f"  groups ({gd['column']}): {gd['unique_groups']} unique (min="
                f"{gd['min_rows_per_group']}, median={gd['median_rows_per_group']}, max="
                f"{gd['max_rows_per_group']}, missing={gd['missing_rows']})"
            )
        )
    if out_path:
        print(f"  wrote {len(curated_rows)} curated row(s) to {out_path}")
    if row_previews:
        for line in format_row_previews(row_previews):
            print(line)
    if args.model:
        _show_tokens(rows, args.model, args.method)
    return 0


def _show_tokens(rows: Validated, model: str, method: str | None) -> None:
    try:
        from actuator.adapters.trl.preview import load_tokenizer, masked_tokens
    except ModuleNotFoundError as exc:
        raise DataRefusal(
            f"--model lays the rows out with the model's tokenizer, which needs the [trl] extra "
            f"({exc.name} is not installed): {install_command('trl')}"
        ) from exc
    shown = masked_tokens(rows.rows[0], rows.shape, load_tokenizer(model), method)
    for key, what in (("tokens", "chosen answer"), ("rejected_tokens", "rejected answer")):
        if key not in shown:
            continue
        tokens = shown[key]
        named = f"row 1's {what}" if rows.shape == "preference" else "row 1"
        print(
            (
                f"  {named} as {model}'s tokenizer lays it out for training: {len(tokens)} "
                f"tokens, {sum(t['trained'] for t in tokens)} trained"
            )
        )
        for trained, stretch in groupby(tokens, key=lambda t: t["trained"]):
            print(
                (
                    f"    {'trained' if trained else 'not trained'}: "
                    f"{json.dumps(''.join(t['text'] for t in stretch), ensure_ascii=False)}"
                )
            )
    if "note" in shown:
        print(f"  {shown['note']}")


def _run_split(args: argparse.Namespace) -> int:
    columns = _resolve_columns(args)
    rows = validate(args.file, args.method, columns=columns)
    print(f"{rows.path}: {len(rows.rows)} rows, {rows.shape}; trains {', '.join(rows.methods)}")
    near = None
    kept = list(range(len(rows.rows)))
    group_by = getattr(args, "group_by", None)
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
        group_by=group_by,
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
        group_by=group_by,
    )
    print(
        "  "
        + ", ".join(f"{n} {len(idx)}" for n, idx in parts.items())
        + f" rows: {out}"
        + (f" (grouped by {group_by})" if group_by else "")
    )
    overlap = {n: c for n, c in record["contamination"].items() if c["status"] != "clean"}
    for name, check in overlap.items():
        print(
            f"  {name}: {check['status']}; {check['overlapping_items']} of its test items are more than half covered "
            f"by 8-grams of one prompt in source rows {[parts['train'][i] for i in check['overlapping_rows']]} (largest share {check['max_score']:.0%})"
            if check["status"] == "overlap"
            else f"  {name}: {check['status']}: {check['reason']}"
        )
    return 2 if overlap else 0


_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "pull": _run_pull,
    "traces": _run_traces,
    "synth-tasks": _run_synth_tasks,
    "push": _run_push,
    "search": _run_search,
    "generate": _run_generate,
    "filter": _run_filter,
    "validate": _run_validate,
    "split": _run_split,
}


def run(args: argparse.Namespace) -> int:
    from actuator.data.concept import run_concept_or_distill_command

    handled = run_concept_or_distill_command(args)
    if handled is not None:
        return handled
    return _HANDLERS[args.data_command](args)

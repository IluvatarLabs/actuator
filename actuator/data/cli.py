"""``actuator data {validate|split|generate|filter|traces|pull|synth-tasks|push|search}``, in the CLI's registration shape.

``COMMAND``/``HELP``/``add_arguments``/``run`` are what ``actuator/cli/_main.py``
registers. A refusal raises :class:`~actuator.data.rows.DataRefusal` (exit 2 through the
CLI's handler); ``split`` also exits 2 when the training rows overlap an evaluation pack,
after writing the record that says so.
"""

from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path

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
HELP = "validate, split, generate, filter, import traces, synthesize Harbor tasks, search or push datasets"

SPLIT_DEFAULTS = {"seed": 0, "dev": 0.1, "unseen": 0.1}
"""``split``'s defaults, the one home ``actuator train`` reads them from (it holds out the
development part only for ``training.select_best``, the one reader of those rows)."""
_KINDS = sorted({kind for kinds in SHAPES.values() for kind in kinds})
_FILTER_SAMPLES = 8
"""``data filter``'s answers per prompt: TRL's ``GRPOConfig.num_generations`` default,
the group GRPO samples, so a kept prompt is one whose group falls inside the calibrated
pass-rate band (neither all right nor all wrong by default)."""
_FILTER_TOKENS = 512
"""``data filter``'s default completion token cap per sampled answer."""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="data_command", required=True)
    check = sub.add_parser(
        "validate", help="map a file's rows to one TRL format and say which methods train on it"
    )
    check.add_argument("file")
    check.add_argument(
        "--method", choices=_KINDS, help="refuse unless this method trains on the rows"
    )
    check.add_argument(
        "--model",
        default=None,
        metavar="MODEL",
        help=(
            "also show the first row's tokens as MODEL's tokenizer lays them out for training "
            "on the actuator, trl and unsloth engines, each stretch marked trained or not trained "
            "(owner/name[@revision] or a model folder)"
        ),
    )
    check.add_argument(
        "--scrub-pii",
        action="store_true",
        default=False,
        help="mask detected PII and secrets in the validated rows (write with --out FILE)",
    )
    check.add_argument(
        "--strip-reasoning-blobs",
        action="store_true",
        default=False,
        help="strip opaque encrypted reasoning blocks/signatures (write with --out FILE)",
    )
    check.add_argument(
        "--group-by",
        default=None,
        metavar="COL",
        help="audit group counts and missing group values for a patient/study/repo/scaffold column",
    )
    check.add_argument(
        "--dedupe",
        action="store_true",
        default=False,
        help="remove near-duplicate rows using 5-gram Jaccard/MinHash (write with --out FILE)",
    )
    check.add_argument(
        "--threshold",
        type=float,
        default=0.85,
        metavar="THRESHOLD",
        help="similarity threshold for --dedupe (default 0.85)",
    )
    check.add_argument(
        "--out",
        default=None,
        metavar="FILE",
        help="optional output JSONL path to write cleaned rows when using --scrub-pii or --dedupe",
    )
    check.add_argument(
        "--quality-json",
        action="store_true",
        default=False,
        help="emit the full dataset validation and quality report as JSON",
    )
    check.add_argument(
        "--preview",
        type=int,
        default=0,
        metavar="N",
        help=(
            "preview up to N validated rows with zero model weights loaded, showing estimated "
            "tokens, trained assistant share, and truncated context vs train spans"
        ),
    )
    cut = sub.add_parser(
        "split", help="write train/dev/unseen files and split.json; check them against --eval packs"
    )
    cut.add_argument("file")
    cut.add_argument("--out", required=True, help="the directory for the split files")
    cut.add_argument(
        "--method", choices=_KINDS, help="refuse unless this method trains on the rows"
    )
    cut.add_argument(
        "--columns",
        default=None,
        metavar="SRC=DST[,SRC=DST]",
        help=(
            f"name the columns to read, each as one of {', '.join(TARGETS)} or as itself; the "
            f"columns not named are not read. E.g. question=prompt,answer=completion"
        ),
    )
    cut.add_argument("--seed", type=int, default=SPLIT_DEFAULTS["seed"])
    cut.add_argument(
        "--dev",
        type=float,
        default=SPLIT_DEFAULTS["dev"],
        help=(
            "fraction of distinct rows held out for development, read only by "
            "training.select_best (0.1: a starting point, not a published rule; 0 holds none)"
        ),
    )
    cut.add_argument(
        "--unseen",
        type=float,
        default=SPLIT_DEFAULTS["unseen"],
        help="fraction of distinct rows held out unseen (0.1, likewise)",
    )
    cut.add_argument(
        "--eval",
        action="append",
        default=[],
        metavar="EVAL",
        help=(
            "an evaluation (a probe pack or lm-eval:<task>) whose test items the training rows "
            "must not contain (Tulu 3's check: an item more than half covered by 8-grams of one "
            "training prompt; a pack's item is its prompt, an lm-eval task's the text it "
            "declares for decontamination, else its prompt; repeatable; heldout has none to "
            "check)"
        ),
    )
    cut.add_argument(
        "--near-duplicates",
        type=float,
        nargs="?",
        const=0.9,
        default=None,
        metavar="THRESHOLD",
        help=(
            "leave out every row that is a near copy of an earlier one before splitting: its "
            "words' estimated similarity at least THRESHOLD (0.9, datasketch's MinHash LSH "
            "default); off unless given"
        ),
    )
    cut.add_argument(
        "--group-by",
        default=None,
        metavar="COL",
        help=(
            "group-stratified split column (e.g. patient_id, study_id, repo, scaffold): "
            "all rows sharing a group stay strictly in one split with zero cross-split leakage"
        ),
    )
    make = sub.add_parser(
        "generate",
        help="write rows with a local model, local CLI subscription, or API teacher",
    )
    make.add_argument(
        "spec",
        nargs="?",
        default=None,
        help="optional YAML generation spec (omit when passing --prompts and --teacher)",
    )
    make.add_argument(
        "--out",
        required=True,
        help="output directory for generated.jsonl or sft.jsonl/dpo.jsonl/paired_all.jsonl and generation.json",
    )
    make.add_argument(
        "--prompts",
        default=None,
        metavar="FILE",
        help="prompt list file (JSONL, JSON, CSV, or plain text) for teacher data generation",
    )
    make.add_argument(
        "--system-prompt",
        default=None,
        metavar="TEXT_OR_FILE",
        help="system prompt (inline text or @FILE) sent to the teacher",
    )
    make.add_argument(
        "--teacher",
        default=None,
        metavar="SPEC",
        help=(
            "teacher backend (vllm://http://localhost:8000/model, ollama/<model>, "
            "cli:claude, cli:codex, cli:agy, or API model)"
        ),
    )
    make.add_argument(
        "--with-student",
        default=None,
        metavar="MODEL",
        help="capture student base model replies beside teacher replies and emit dpo.jsonl",
    )
    make.add_argument(
        "--judge",
        default=None,
        metavar="SPEC",
        help="optional judge to filter accepted rows and verify teacher-over-student preference",
    )
    make.add_argument(
        "--rubric",
        default=None,
        metavar="TEXT_OR_FILE",
        help="optional rubric text or @FILE for judge filtering",
    )
    make.add_argument(
        "--eval-pack",
        action="append",
        default=[],
        metavar="PACK",
        dest="eval_packs",
        help="evaluation pack checked via 8-gram decontamination (repeatable; contaminated rows are dropped)",
    )
    make.add_argument(
        "--mask-pii",
        action="store_true",
        default=False,
        help="redact detected secrets and PII before sending prompts to a remote API or local CLI",
    )
    make.add_argument(
        "--documents",
        default=None,
        metavar="PATH",
        help=(
            "a document (PDF, Word, PowerPoint, Excel, HTML, Markdown, text), a folder of them, "
            "or a public URL (with --allow-urls) whose text Q&A rows are generated from "
            f"(optional rich parsers: {install_command('documents')})"
        ),
    )
    make.add_argument(
        "--use-ocr",
        action="store_true",
        default=False,
        help="with --documents: use optional docling OCR and table extraction for scanned PDFs",
    )
    make.add_argument(
        "--allow-urls",
        action="store_true",
        default=False,
        help="with --documents: allow fetching public HTTP(S) URLs (SSRF-checked)",
    )
    make.add_argument(
        "--no-verify-grounding",
        action="store_true",
        default=False,
        help="with --documents: skip source-passage grounding verification on generated Q&A pairs",
    )
    make.add_argument(
        "--count",
        type=int,
        default=None,
        metavar="N",
        help=(
            "with --documents: the questions to write from each document, shared among its "
            "pieces (default 25, synthetic-data-kit's num_pairs)"
        ),
    )
    make.add_argument(
        "--best-of",
        type=int,
        default=1,
        metavar="N",
        help="answer each prompt N times and keep the answer --reward scores best (default 1)",
    )
    make.add_argument(
        "--reward",
        default=None,
        metavar="SPEC",
        help="what scores the answers for --best-of, in transform.reward's grammar",
    )
    make.add_argument(
        "--pairs",
        action="store_true",
        help="write the best and the worst answer as a preference pair (chosen, rejected)",
    )
    keep = sub.add_parser(
        "filter",
        help=(
            "keep the prompts a model solves sometimes but not always, the ones GRPO learns from "
            "(or, with --min-pass/--max-pass, those it solves at a rate in that band)"
        ),
    )
    keep.add_argument("data", help="the prompt rows to filter")
    keep.add_argument(
        "--model",
        default=None,
        help="the model that answers them (optional when resuming --stage grade from --work-dir)",
    )
    keep.add_argument(
        "--reward",
        default=None,
        metavar="SPEC",
        help="what scores each answer (transform.reward; optional when --env or --stage generate is given)",
    )
    keep.add_argument(
        "--env",
        default=None,
        metavar="SPEC",
        help=(
            "optional RL environment (env:, vf:, openenv:, or harbor:) used to score each answer "
            "when --reward is omitted or paired with it"
        ),
    )
    keep.add_argument(
        "--samples",
        type=int,
        default=_FILTER_SAMPLES,
        metavar="K",
        help=f"answers per prompt (default {_FILTER_SAMPLES}, GRPO's own group size)",
    )
    keep.add_argument(
        "--min-pass",
        type=float,
        default=None,
        metavar="FRACTION",
        help=(
            "keep prompts solved at least this share of the time, 0.0 to 1.0 (e.g. 0.125 for 1 "
            "of 8), an answer counting as solved at a reward of 0.5 or more; without --min-pass "
            "and --max-pass a prompt is kept when its answers' rewards are not all the same"
        ),
    )
    keep.add_argument(
        "--max-pass",
        type=float,
        default=None,
        metavar="FRACTION",
        help=(
            "keep prompts solved at most this share of the time, 0.0 to 1.0 (e.g. 0.875 for 7 "
            "of 8); with --min-pass alone, prompts solved every time are left out"
        ),
    )
    keep.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "set enable_thinking explicitly on the model's chat template "
            "(--enable-thinking or --no-enable-thinking; unset uses the model default)"
        ),
    )
    keep.add_argument(
        "--reasoning-effort",
        default=None,
        metavar="LEVEL",
        help="optional reasoning_effort level passed to rollout generation (e.g. low, medium, high)",
    )
    keep.add_argument(
        "--max-new-tokens",
        "--max-length",
        dest="max_new_tokens",
        type=int,
        default=_FILTER_TOKENS,
        metavar="TOKENS",
        help=f"maximum tokens generated per answer (default {_FILTER_TOKENS})",
    )
    keep.add_argument(
        "--use-vllm",
        action="store_true",
        default=False,
        help=(
            "generate rollouts through an OpenAI-compatible vLLM server "
            "(defaults to http://127.0.0.1:8000 unless --vllm-url is given)"
        ),
    )
    keep.add_argument(
        "--vllm-url",
        default=None,
        metavar="URL",
        help=(
            "OpenAI-compatible vLLM server base URL for fast batched rollout generation "
            "(e.g. http://127.0.0.1:8000)"
        ),
    )
    keep.add_argument(
        "--batch-size",
        type=int,
        default=None,
        metavar="N",
        help=(
            "prompts generated per inference batch (or concurrent requests with vLLM; "
            "halves automatically if GPU memory runs short)"
        ),
    )
    keep.add_argument(
        "--work-dir",
        default=None,
        metavar="DIR",
        help=(
            "staging directory for resumable 2-phase filtering (caches raw_rollouts.jsonl and "
            "graded_prompts.jsonl across restarts and sequential policy/judge runs)"
        ),
    )
    keep.add_argument(
        "--stage",
        default="all",
        choices=("all", "generate", "grade"),
        help=(
            "two-stage execution mode: generate (rollout caching only), grade (score from "
            "--work-dir cache), or all (default combined run)"
        ),
    )
    keep.add_argument(
        "--answer-judge",
        default=None,
        metavar="SPEC",
        help=(
            "optional non-same-family answer-equivalence judge spec or OpenAI-compatible URL "
            "for free-form verifier:long_context_rlvr grading"
        ),
    )
    keep.add_argument(
        "--judge-reasoning-effort",
        default=None,
        metavar="LEVEL",
        help="optional reasoning_effort forwarded to --answer-judge (e.g. low)",
    )
    keep.add_argument(
        "--out",
        default=None,
        metavar="FILE",
        help=(
            "the file the kept rows go to (required for --stage all and --stage grade); "
            "the counts are recorded beside it, in FILE.filter.json"
        ),
    )

    tr = sub.add_parser(
        "traces",
        help="import passing agent execution traces (OpenAI, Anthropic, Harbor) into JSONL rows",
    )
    tr.add_argument("input", help="agent trace JSON/JSONL file or directory")
    tr.add_argument(
        "--out",
        required=True,
        metavar="FILE",
        help="output JSONL file for passing conversational training rows",
    )
    tr.add_argument(
        "--min-reward",
        type=float,
        default=1.0,
        metavar="SCORE",
        help="minimum reward required to keep reward-scored traces (default 1.0)",
    )
    tr.add_argument(
        "--drop-leaked",
        action="store_true",
        default=False,
        help="drop traces containing secrets or PII instead of redacting them",
    )
    tr.add_argument(
        "--strip-reasoning-blobs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="strip opaque encrypted reasoning blocks/signatures by default (use --no-strip-reasoning-blobs to keep)",
    )
    tr.add_argument(
        "--json",
        action="store_true",
        default=False,
        dest="as_json",
        help="emit the import summary as JSON",
    )

    st = sub.add_parser(
        "synth-tasks",
        help="synthesize 4-control verified Harbor tasks from operational agent traces",
    )
    st.add_argument(
        "traces",
        help="operational agent trace file or directory (Claude Code, Codex, pi, OpenCode, or ATIF JSON/JSONL)",
    )
    st.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="output directory for verified Harbor task bundles (<out>/tasks/) and synth_manifest.json",
    )
    st.add_argument(
        "--family",
        default="all",
        choices=("all", "repair", "build", "extend"),
        help="task family to synthesize: repair, build, extend, or all (default all)",
    )
    st.add_argument(
        "--verify-mode",
        default="static",
        choices=("static", "local-python", "docker"),
        help=(
            "task verification mode: "
            "static (default; static + AST anti-cheat checks with zero host code execution), "
            "docker (Linux + Docker >= 28.0 isolated 4-control + mutant verification), or "
            "local-python (unsandboxed local host Python execution — trusted traces only)"
        ),
    )
    st.add_argument(
        "--min-mutant-kill-rate",
        type=float,
        default=0.5,
        metavar="RATE",
        help="minimum fraction of injected mutants a synthesized verifier must kill (0.0 to 1.0, default 0.5)",
    )
    st.add_argument(
        "--base-image",
        default="python:3.12-slim",
        metavar="IMAGE",
        help="base container image for synthesized task Dockerfiles (default python:3.12-slim)",
    )
    st.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        metavar="N",
        help="maximum number of synthesized tasks to build (default unlimited)",
    )
    st.add_argument(
        "--require-atif-scan",
        action="store_true",
        default=False,
        help="fail loudly if atif-scan is not installed instead of skipping optional trace security scanning",
    )
    st.add_argument(
        "--no-atif-scan",
        action="store_true",
        default=False,
        help="skip optional atif-scan trace scanning during synthesis",
    )
    st.add_argument(
        "--json",
        action="store_true",
        default=False,
        dest="as_json",
        help="emit the synthesis report as JSON",
    )

    dp = sub.add_parser(
        "push",
        help="validate a dataset, render its dataset card, and push it to Hugging Face Hub",
    )
    dp.add_argument("dataset", help="local dataset file or split directory to push")
    dp.add_argument("repo_id", help="destination Hugging Face dataset repository (owner/name)")
    dp.add_argument(
        "--public",
        action="store_true",
        default=False,
        help="create or push to a public Hub dataset repository (default is private)",
    )
    dp.add_argument(
        "--license",
        default="apache-2.0",
        metavar="LICENSE",
        help="SPDX license identifier written to the dataset card (default apache-2.0)",
    )
    dp.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="validate locally and render the dataset card without contacting the Hub",
    )
    dp.add_argument(
        "--allow-pii",
        action="store_true",
        default=False,
        help="explicitly allow pushing even if PII/secrets or encrypted reasoning blocks are detected",
    )
    dp.add_argument(
        "--json",
        action="store_true",
        default=False,
        dest="as_json",
        help="emit the push result or dry-run preview as JSON",
    )

    sr = sub.add_parser(
        "search",
        help="search Hugging Face Hub datasets with license, size, gating, and recipe fit",
    )
    sr.add_argument("query", help="search keywords (e.g. 'medical qa', 'dpo preference')")
    sr.add_argument(
        "--limit",
        type=int,
        default=15,
        metavar="N",
        help="maximum number of datasets to return (default 15)",
    )
    sr.add_argument(
        "--task",
        default=None,
        metavar="HINT",
        help="optional task hint to guide recipe fit recommendations",
    )
    sr.add_argument(
        "--json",
        action="store_true",
        default=False,
        dest="as_json",
        help="emit search results as JSON",
    )

    from actuator.cli.corpus_cli import add_pull_arguments

    pull_p = sub.add_parser(
        "pull",
        help="pull traces from SITREP, Langfuse, LangSmith, Braintrust, PostHog, or local files into a corpus",
    )
    add_pull_arguments(pull_p)

    from actuator.data.concept import register_concept_and_distill_commands

    register_concept_and_distill_commands(sub)


def run(args: argparse.Namespace) -> int:
    from actuator.data.concept import run_concept_or_distill_command

    handled = run_concept_or_distill_command(args)
    if handled is not None:
        return handled
    if args.data_command == "pull":
        from actuator.cli.corpus_cli import build_pull_filters
        from actuator.data.corpus import pull_trace_corpus

        manifest = pull_trace_corpus(
            args.source,
            out_dir=args.out,
            shape=args.shape,
            host=args.host,
            project=args.project,
            filters=build_pull_filters(args),
            redact_pii=not bool(args.no_redact_pii),
            strip_reasoning_blobs=not bool(args.keep_reasoning_blobs),
            allow_insecure_http=bool(args.allow_insecure_http),
            allow_private_lan=bool(getattr(args, "allow_private_lan", False)),
            allow_env_credentials_on_custom_host=bool(getattr(args, "allow_env_credentials", False)),
            limit=args.limit,
        )
        if args.as_json:
            print(json.dumps(manifest, indent=2, ensure_ascii=False))
            return 0
        red = manifest["redaction"]
        print(
            f"pulled {manifest['row_count']} {manifest['shape']} row(s) from {manifest['source']} "
            f"to {manifest['rows_path']}"
        )
        print(
            f"  fetched: {manifest['total_fetched']}, filtered out: {manifest['filtered_out']}, "
            f"skipped unusable: {manifest['skipped_unusable']}, "
            f"redacted rows: {red['redacted_rows']} (findings: {red['total_findings']})"
        )
        print(f"  manifest: {manifest['manifest_path']}")
        return 0
    if args.data_command == "traces":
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
            f"imported {summary['kept']} passing trace(s) of {summary['total_traces']} to "
            f"{summary['out']}"
        )
        print(
            f"  rejected failed: {summary['rejected_failed']}, "
            f"invalid: {summary['rejected_invalid']}, "
            f"dropped leaked: {summary['rejected_leaked']}, "
            f"redacted rows: {summary['redacted_rows']} "
            f"(findings: {summary['total_pii_findings']})"
            + (
                f", stripped encrypted reasoning blocks: "
                f"{summary['encrypted_reasoning_blocks_stripped']}"
                if summary.get("encrypted_reasoning_blocks_stripped")
                else ""
            )
        )
        return 0
    if args.data_command == "synth-tasks":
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

        families = ("repair", "build", "extend") if args.family == "all" else (args.family,)
        verify_mode = str(args.verify_mode).replace("-", "_")
        report = synthesize_tasks(
            traces_path,
            args.out,
            families=families,
            verify_mode=verify_mode,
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
            f"synthesized {len(report.passed_task_ids)} verified Harbor task(s) of "
            f"{report.candidates_built} candidate(s) from {report.traces_read} trace(s) "
            f"({report.verify_mode}): {report.tasks_dir}"
        )
        print(
            f"  quarantined tasks: {len(report.quarantined_tasks)}, "
            f"quarantined traces: {report.traces_quarantined}, "
            f"manifest: {report.manifest_path}"
        )
        return 0
    if args.data_command == "push":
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
        visibility = "private" if result["private"] else "public"
        prefix = "[dry-run] would push" if result["dry_run"] else "pushed"
        print(
            f"{prefix} {result['rows']} {result['shape']} row(s) to {result['repo_id']} "
            f"({visibility}, license={result['license']}): {result['url']}"
        )
        return 0
    if args.data_command == "search":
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
                f"{item['id']} | license={item['license']} ({comm}) | size={item['size_category']} "
                f"| downloads={item['downloads']}{gate} | fit={item['recipe_fit']}"
            )
        return 0
    if args.data_command == "generate":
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
            print(
                f"generated {record['sft_rows']} SFT row(s)"
                + (
                    f" and {record['dpo_rows']} DPO pair(s)"
                    if record.get("student")
                    else ""
                )
                + f" from {record['total_prompts']} prompt(s) "
                + f"(rejected: {record['rejected']}, contaminated: {record['contaminated']}): "
                + f"{Path(args.out)}"
            )
            return 0
        print(
            f"generated {record['rows']} rows with {record['spec']['model']}: {Path(args.out) / 'generated.jsonl'}"
        )
        if "coverage" in record:
            cov = record["coverage"]
            print(
                f"  grounding: kept {record.get('grounded_kept', 0)}, "
                f"dropped {record.get('ungrounded_dropped', 0)}, "
                f"near-duplicates dropped {record.get('near_duplicates_dropped', 0)}; "
                f"coverage {cov['covered_chunks']}/{cov['total_chunks']} chunks "
                f"({cov['coverage_ratio']:.0%})"
            )
        if record.get("unread"):
            print(
                f"  {record['unread']} of {record['of']} answers could not be read as the JSON "
                f"list of questions and answers the prompt asks for, and gave no rows"
            )
        return 0
    if args.data_command == "filter":
        from actuator.data.generate import filter_prompts, filter_record

        record = filter_prompts(
            args.data,
            model=args.model,
            reward=args.reward,
            env=args.env,
            samples=args.samples,
            out=args.out,
            min_pass=args.min_pass,
            max_pass=args.max_pass,
            enable_thinking=args.enable_thinking,
            reasoning_effort=getattr(args, "reasoning_effort", None),
            max_new_tokens=args.max_new_tokens,
            use_vllm=args.use_vllm,
            vllm_url=args.vllm_url,
            batch_size=args.batch_size,
            work_dir=getattr(args, "work_dir", None),
            stage=getattr(args, "stage", "all"),
            answer_judge=getattr(args, "answer_judge", None),
            judge_reasoning_effort=getattr(args, "judge_reasoning_effort", None),
        )
        if record.get("stage") == "generate":
            print(
                f"cached rollouts for {record['total_rows']} prompts "
                f"(generated {record['generated_rows']}, resumed {record['cached_rows']}, "
                f"{record['samples']} samples each): {record['raw_rollouts_path']}"
            )
            samples_flag = (
                f" --samples {record['samples']}"
                if int(record["samples"]) != _FILTER_SAMPLES
                else ""
            )
            print(
                f"  next: run `actuator data filter {args.data} --stage grade "
                f"--work-dir {record['work_dir']}{samples_flag} --reward SPEC --out KEPT.jsonl`"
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
                f"{record['all_alike']} whose answers all scored the same ("
                f"{record['always_solved']} scored 1 every time, {record['never_solved']} scored 0 every time"
                + (f", {other} the same other score every time" if other else "")
                + ")"
            ]
        print(f"kept {record['kept_rows']} of {record['total_rows']} prompts, {kept_what}: {args.out}")
        if record.get("dropped_unscored"):
            details.append(f"{record['dropped_unscored']} whose answers could not be scored")
        print(f"  left out {', '.join(details)}; recorded in {filter_record(args.out)}")
        return 0
    text = getattr(args, "columns", None)  # `validate` has no --columns
    columns = parse_columns(text) if text else None
    group_by = getattr(args, "group_by", None)
    if columns is not None and group_by and group_by not in columns and group_by not in columns.values():
        columns = {**columns, group_by: group_by}
    if args.data_command == "validate":
        from actuator.data.quality import curate_dataset

        rows = validate(args.file, args.method, columns=columns, check_quality=False)
        scrub_pii = bool(getattr(args, "scrub_pii", False))
        strip_reasoning = bool(getattr(args, "strip_reasoning_blobs", False))
        dedupe = bool(getattr(args, "dedupe", False))
        threshold = float(getattr(args, "threshold", 0.85))
        if not (0.0 < threshold <= 1.0):
            raise DataRefusal(
                f"--threshold must be in (0, 1], got {threshold!r}"
            )
        preview_n = int(getattr(args, "preview", 0) or 0)
        if preview_n < 0:
            raise DataRefusal(f"--preview must be >= 0, got {preview_n!r}")
        curated_rows, q_report = curate_dataset(
            rows.rows,
            dedupe=dedupe,
            scrub_pii=scrub_pii,
            strip_reasoning_blobs=strip_reasoning,
            group_by=group_by,
            near_dup_threshold=threshold,
        )
        row_previews = None
        if preview_n > 0:
            from actuator.data.corpus import format_row_previews, preview_rows

            row_previews = preview_rows(curated_rows, limit=preview_n)
        out_path = getattr(args, "out", None)
        if out_path:
            target = Path(out_path).expanduser()
            staged = target.with_name(target.name + ".partial")
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in curated_rows),
                encoding="utf-8",
            )
            staged.replace(target)
        if getattr(args, "quality_json", False):
            payload = {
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
            }
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0
        print(f"{rows.path}: {len(curated_rows)} rows, {rows.shape}; trains {', '.join(rows.methods)}")
        if rows.auto_mapped:
            mapped_str = ", ".join(f"{src}={dst}" for src, dst in rows.auto_mapped.items())
            print(f"  auto-mapped columns: {mapped_str}")
        struct = q_report["structure"]
        pii = q_report["pii"]
        enc = q_report["encrypted_reasoning"]
        near = q_report["near_duplicates"]
        print(
            f"  quality: structural issues {struct['issue_rows']}, "
            f"PII/secrets {pii['total_findings']} in {pii['affected_rows']} row(s)"
            + (" (scrubbed)" if pii.get("scrubbed") else "")
            + f", encrypted reasoning {enc['total_blocks']} in {enc['affected_rows']} row(s)"
            + (" (stripped)" if enc.get("stripped") else "")
            + f", near-duplicates {near['duplicate_count']}"
            + (" (removed)" if near.get("applied") else "")
        )
        if q_report.get("group_distribution"):
            gd = q_report["group_distribution"]
            print(
                f"  groups ({gd['column']}): {gd['unique_groups']} unique "
                f"(min={gd['min_rows_per_group']}, median={gd['median_rows_per_group']}, "
                f"max={gd['max_rows_per_group']}, missing={gd['missing_rows']})"
            )
        if out_path:
            print(f"  wrote {len(curated_rows)} curated row(s) to {out_path}")
        if row_previews:
            for line in format_row_previews(row_previews):
                print(line)
        if args.model:
            _show_tokens(rows, args.model, args.method)
        return 0
    rows = validate(args.file, args.method, columns=columns)
    print(f"{rows.path}: {len(rows.rows)} rows, {rows.shape}; trains {', '.join(rows.methods)}")
    return _split(rows, args, columns)


def _show_tokens(rows: Validated, model: str, method: str | None) -> None:
    """The first row's tokens as ``model``'s tokenizer lays them out for training
    (``actuator.adapters.trl.preview.masked_tokens``, imported here as ``generate`` imports its
    model code), in stretches marked trained or not trained, with the counts: Axolotl's
    ``preprocess --debug`` (``utils/tokenization.py:25-53``: each token marked by whether it
    trains, the input length and the trained count; one row by default, ``cli/args.py:13``),
    printed as quoted text, so a stretch's spaces and line breaks show."""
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
            f"  {named} as {model}'s tokenizer lays it out for training: {len(tokens)} tokens, "
            f"{sum(token['trained'] for token in tokens)} trained"
        )
        for trained, stretch in groupby(tokens, key=lambda token: token["trained"]):
            text = json.dumps("".join(token["text"] for token in stretch), ensure_ascii=False)
            print(f"    {'trained' if trained else 'not trained'}: {text}")
    if "note" in shown:
        print(f"  {shown['note']}")


def _split(rows, args: argparse.Namespace, columns: dict[str, str] | None = None) -> int:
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
    contamination = record["contamination"]
    print(
        "  "
        + ", ".join(f"{name} {len(indices)}" for name, indices in parts.items())
        + f" rows: {out}"
        + (f" (grouped by {group_by})" if group_by else "")
    )
    overlap = {name: c for name, c in contamination.items() if c["status"] != "clean"}
    for name, check in overlap.items():
        print(
            f"  {name}: {check['status']}; {check['overlapping_items']} of its test items are more "
            f"than half covered by 8-grams of one prompt in source rows "
            f"{[parts['train'][i] for i in check['overlapping_rows']]} (largest share "
            f"{check['max_score']:.0%})"
            if check["status"] == "overlap"
            else f"  {name}: {check['status']}: {check['reason']}"
        )
    return 2 if overlap else 0

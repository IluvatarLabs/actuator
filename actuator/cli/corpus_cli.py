"""``actuator corpus {vibe|pull|inspect}`` CLI command.

Pure stdlib at import time (zero PyTorch imports). Never accepts raw secrets on CLI argv —
credentials are read exclusively from environment variables or ``ACTUATOR_CREDENTIAL_FILE``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from actuator.data.connectors import CANONICAL_SHAPES, list_connectors
from actuator.data.rows import DataRefusal

__all__ = ["COMMAND", "HELP", "add_arguments", "add_pull_arguments", "build_pull_filters", "run"]

COMMAND = "corpus"
HELP = (
    "draft a vibe-corpus spec from a topic, pull traces from SITREP/observability tools, or "
    "inspect a corpus"
)


def add_pull_arguments(parser: argparse.ArgumentParser) -> None:
    """Shared argument registration for ``actuator corpus pull`` and ``actuator data pull``."""
    connectors_list = ", ".join(list_connectors())
    parser.add_argument(
        "source",
        help=(
            f"trace connector ({connectors_list}, or URI such as sitrep://127.0.0.1:7487) "
            "or a local trace file/directory (.jsonl/.ndjson/.json). Credentials are read from "
            "env vars (SITREP_TOKEN, LANGFUSE_PUBLIC_KEY/SECRET_KEY, LANGSMITH_API_KEY, "
            "BRAINTRUST_API_KEY, POSTHOG_PERSONAL_API_KEY) or ACTUATOR_CREDENTIAL_FILE."
        ),
    )
    parser.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="output directory for train.jsonl and SHA-256 corpus.json manifest",
    )
    parser.add_argument(
        "--shape",
        choices=CANONICAL_SHAPES,
        default="sft",
        help="canonical output corpus shape (default: sft)",
    )
    parser.add_argument(
        "--host",
        default=None,
        metavar="URL",
        help=(
            "override connector host URL (e.g. http://127.0.0.1:7487 or https://cloud.langfuse.com)"
        ),
    )
    parser.add_argument(
        "--project",
        default=None,
        metavar="PROJECT",
        help=(
            "project name or ID (SITREP project, LangSmith project, Braintrust project, "
            "PostHog numeric ID)"
        ),
    )
    parser.add_argument(
        "--tag",
        action="append",
        default=[],
        dest="tags",
        metavar="TAG",
        help="filter to traces carrying this tag (repeatable)",
    )
    parser.add_argument("--model", default=None, metavar="MODEL", help="filter by model name")
    parser.add_argument("--environment", default=None, metavar="ENV", help="filter by environment")
    parser.add_argument(
        "--session-id", default=None, metavar="ID", help="filter by session/thread ID"
    )
    parser.add_argument(
        "--from",
        "--since",
        dest="from_time",
        default=None,
        metavar="ISO_OR_DAY",
        help="start timestamp (ISO 8601) or day (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--to",
        "--until",
        dest="to_time",
        default=None,
        metavar="ISO_OR_DAY",
        help="end timestamp (ISO 8601) or day (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--has-feedback",
        action="store_true",
        default=False,
        help="keep only traces that carry numeric feedback/scores or an expected_output",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        metavar="FLOAT",
        help="keep only traces whose numeric scores are all >= FLOAT",
    )
    parser.add_argument(
        "--tool",
        default=None,
        metavar="TOOL",
        help="SITREP filter: keep sessions invoking TOOL",
    )
    parser.add_argument(
        "--end",
        default=None,
        metavar="REASON",
        help="SITREP filter: keep sessions ending with REASON",
    )
    parser.add_argument(
        "--fb",
        "--feedback",
        dest="fb",
        default=None,
        metavar="TAG",
        help="SITREP filter: keep sessions tagged with feedback TAG",
    )
    parser.add_argument(
        "--q",
        default=None,
        metavar="QUERY",
        help="SITREP filter: full-text search phrase",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="maximum number of traces to keep",
    )
    parser.add_argument(
        "--no-redact-pii",
        action="store_true",
        default=False,
        help="disable default PII/secret redaction (enabled by default)",
    )
    parser.add_argument(
        "--keep-reasoning-blobs",
        action="store_true",
        default=False,
        help="keep opaque encrypted reasoning blocks instead of stripping them by default",
    )
    parser.add_argument(
        "--allow-insecure-http",
        action="store_true",
        default=False,
        help="explicitly opt in to plaintext http:// with credentials for a trusted LAN server",
    )
    parser.add_argument(
        "--allow-private-lan",
        action="store_true",
        default=False,
        help=(
            "explicitly opt in to RFC1918/ULA private LAN hosts (e.g. http://10.0.x.x:7487); "
            "cloud metadata, link-local, CGNAT, and unspecified addresses remain blocked"
        ),
    )
    parser.add_argument(
        "--allow-env-credentials",
        action="store_true",
        default=False,
        help=(
            "allow reading ambient provider env credentials when --host targets a custom non-default "
            "server (default: env credentials are sent only to official default origins and local SITREP)"
        ),
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="print the corpus manifest as JSON",
    )


def build_pull_filters(args: argparse.Namespace) -> dict[str, Any]:
    """Extract normalized filter dictionary from parsed pull CLI arguments."""
    filters: dict[str, Any] = {}
    if getattr(args, "tags", None):
        filters["tags"] = list(args.tags)
    for attr, key in (
        ("model", "model"),
        ("environment", "environment"),
        ("session_id", "session_id"),
        ("from_time", "from"),
        ("to_time", "to"),
        ("tool", "tool"),
        ("end", "end"),
        ("fb", "fb"),
        ("q", "q"),
    ):
        val = getattr(args, attr, None)
        if val is not None and str(val).strip():
            filters[key] = str(val).strip()
    if getattr(args, "has_feedback", False):
        filters["has_feedback"] = True
    if getattr(args, "min_score", None) is not None:
        filters["min_score"] = float(args.min_score)
    return filters


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="corpus_command", required=True)

    # actuator corpus vibe
    vibe = sub.add_parser(
        "vibe",
        help="draft a validated ConceptDataSpec YAML and zero-token plan from a topic",
    )
    vibe.add_argument("topic", help="topic or goal for the synthetic training corpus")
    vibe.add_argument(
        "--method",
        choices=("sft", "dpo", "grpo", "kto"),
        default="sft",
        help="training method shape (default: sft)",
    )
    vibe.add_argument(
        "--rows",
        type=int,
        default=100,
        metavar="N",
        help="target number of training rows (default: 100)",
    )
    vibe.add_argument(
        "--heldout",
        type=int,
        default=20,
        metavar="N",
        help="target number of held-out evaluation rows (default: 20)",
    )
    vibe.add_argument(
        "--provider",
        default="ollama:qwen3:8b",
        metavar="SPEC",
        help="generation provider recorded in the spec (default: ollama:qwen3:8b)",
    )
    vibe.add_argument(
        "--assistant-provider",
        default=None,
        metavar="SPEC",
        help="optional LLM provider to refine the drafted axes and system prompt",
    )
    vibe.add_argument(
        "--example",
        action="append",
        default=[],
        dest="examples",
        metavar="TEXT",
        help="seed example text to anchor the vibe corpus (repeatable)",
    )
    vibe.add_argument(
        "--name",
        default=None,
        metavar="SLUG",
        help="optional corpus slug name",
    )
    vibe.add_argument(
        "--seed", type=int, default=42, help="deterministic sampling seed (default: 42)"
    )
    vibe.add_argument(
        "--mask-pii",
        action="store_true",
        default=False,
        help="enable PII masking during dataset generation",
    )
    vibe.add_argument(
        "--out",
        default=None,
        metavar="FILE",
        help="optional output YAML path to write the drafted ConceptDataSpec",
    )
    vibe.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="print the drafted spec + zero-token plan as JSON",
    )

    # actuator corpus pull
    pull = sub.add_parser(
        "pull",
        help="pull traces from SITREP, Langfuse, LangSmith, Braintrust, PostHog, or local files",
    )
    add_pull_arguments(pull)

    # actuator corpus inspect
    inspect_p = sub.add_parser(
        "inspect",
        help=(
            "verify SHA-256 digests in corpus.json and summarize rows, shape, source, and redaction"
        ),
    )
    inspect_p.add_argument("path", help="corpus directory or corpus.json manifest path")
    inspect_p.add_argument(
        "--preview",
        type=int,
        default=0,
        metavar="N",
        help="show zero-weight token count and trained-span preview for the first N rows",
    )
    inspect_p.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="print inspection report as JSON",
    )


def run(args: argparse.Namespace) -> int:
    from actuator.data.corpus import (
        draft_vibe_concept_spec,
        format_row_previews,
        inspect_corpus,
        pull_trace_corpus,
    )

    cmd = args.corpus_command
    if cmd == "vibe":
        draft = draft_vibe_concept_spec(
            args.topic,
            examples=tuple(args.examples or ()),
            method=args.method,
            target_rows=args.rows,
            heldout_rows=args.heldout,
            provider=args.provider,
            name=args.name,
            seed=args.seed,
            mask_pii=bool(args.mask_pii),
            assistant_provider=args.assistant_provider,
        )
        if args.out:
            out_path = Path(args.out).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            staged = out_path.with_name(out_path.name + ".partial")
            try:
                staged.write_text(draft["yaml"], encoding="utf-8")
                staged.replace(out_path)
            except OSError as exc:
                staged.unlink(missing_ok=True)
                raise DataRefusal(f"{out_path}: could not write YAML spec: {exc}") from None
            draft["out"] = str(out_path)
        if getattr(args, "as_json", False):
            print(json.dumps(draft, indent=2, ensure_ascii=False))
            return 0
        if args.out:
            print(f"wrote vibe corpus spec '{draft['name']}' ({draft['method']}) to {args.out}")
            print(
                f"  planned rows: {draft['plan']['counts']['train']} train + "
                f"{draft['plan']['counts']['heldout']} heldout "
                f"({draft['plan']['estimated_calls']} estimated calls)"
            )
        else:
            print(draft["yaml"], end="")
        return 0

    if cmd == "pull":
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
            allow_env_credentials_on_custom_host=bool(
                getattr(args, "allow_env_credentials", False)
            ),
            limit=args.limit,
        )
        if getattr(args, "as_json", False):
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

    if cmd == "inspect":
        preview_n = int(getattr(args, "preview", 0) or 0)
        report = inspect_corpus(args.path, verify=True, preview=preview_n)
        if getattr(args, "as_json", False):
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0
        status = "OK" if report["integrity_ok"] else "FAILED"
        red = report.get("redaction") or {}
        print(
            f"{report['manifest_path']}: {report['row_count']} {report['shape']} row(s) "
            f"from {report['source']} (SHA-256: {status})"
        )
        if red:
            print(
                f"  redaction: enabled={red.get('enabled')}, redacted_rows={red.get('redacted_rows', 0)}, "
                f"findings={red.get('total_findings', 0)}, "
                f"encrypted_reasoning_stripped={red.get('encrypted_reasoning_stripped', 0)}"
            )
        for fname, finfo in report["files"].items():
            print(
                (
                    f"  file {fname}: {finfo.get('bytes', 0)} bytes, sha256="
                    f"{finfo.get('sha256', '')[:16]}..."
                )
            )
        previews = report.get("preview")
        if previews:
            print("  preview:")
            for line in format_row_previews(previews):
                print(line)
        return 0

    raise DataRefusal(f"Unknown corpus subcommand {cmd!r}")

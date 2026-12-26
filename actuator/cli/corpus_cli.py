"""``actuator corpus {vibe|pull|inspect}`` CLI command."""

from __future__ import annotations

import argparse
from pathlib import Path

from actuator.cli._render import show
from actuator.cli.declare import add_actions, arg, as_json, flag, given
from actuator.data import corpus
from actuator.data.connectors import CANONICAL_SHAPES, list_connectors
from actuator.data.rows import DataRefusal
from actuator.io.atomic import atomic_write_text

_FILTERS = (
    "tags",
    "model",
    "environment",
    "session_id",
    "from_time",
    "to_time",
    "has_feedback",
    "min_score",
    "tool",
    "end",
    "fb",
    "q",
)
_DRAFTED = ("name", "method", "counts", "estimated_calls", "out")
_PULLED = (
    "source",
    "shape",
    "row_count",
    "total_fetched",
    "filtered_out",
    "skipped_unusable",
    "redaction",
    "rows_path",
    "manifest_path",
)
_INSPECTED = ("manifest_path", "source", "shape", "row_count", "integrity_ok", "redaction", "files")

VibeFlags = {
    "topic": arg("topic or goal for the synthetic training corpus"),
    "method": flag(
        "training method shape (default: sft)", "sft", choices=("sft", "dpo", "grpo", "kto")
    ),
    "rows": flag("target number of training rows (default: 100)", 100, "N"),
    "heldout": flag("target number of held-out evaluation rows (default: 20)", 20, "N"),
    "provider": flag(
        "generation provider recorded in the spec (default: ollama:qwen3:8b)",
        "ollama:qwen3:8b",
        metavar="SPEC",
    ),
    "assistant_provider": flag(
        "optional LLM provider to refine the drafted axes and system prompt", metavar="SPEC"
    ),
    "examples": flag(
        "seed example text to anchor the vibe corpus (repeatable)", [], "TEXT", names=("--example",)
    ),
    "name": flag("optional corpus slug name", metavar="SLUG"),
    "seed": flag("deterministic sampling seed (default: 42)", 42),
    "mask_pii": flag("enable PII masking during dataset generation", False),
    "out": flag("optional output YAML path to write the drafted ConceptDataSpec", metavar="FILE"),
    "as_json": as_json("print the drafted spec + zero-token plan as JSON"),
}

PullFlags = {
    "source": arg(
        f"trace connector ({', '.join(list_connectors())}, or URI such as sitrep://127.0.0.1:7487) or a local trace "
        "file/directory (.jsonl/.ndjson/.json). Credentials are read from env vars (SITREP_TOKEN, "
        "LANGFUSE_PUBLIC_KEY/SECRET_KEY, LANGSMITH_API_KEY, BRAINTRUST_API_KEY, "
        "POSTHOG_PERSONAL_API_KEY) or ACTUATOR_CREDENTIAL_FILE."
    ),
    "out": flag(
        "output directory for train.jsonl and SHA-256 corpus.json manifest",
        metavar="DIR",
        required=True,
    ),
    "shape": flag("canonical output corpus shape (default: sft)", "sft", choices=CANONICAL_SHAPES),
    "host": flag(
        "override connector host URL (e.g. http://127.0.0.1:7487 or https://cloud.langfuse.com)",
        metavar="URL",
    ),
    "project": flag(
        "project name or ID (SITREP project, LangSmith project, Braintrust project, PostHog numeric ID)",
        metavar="PROJECT",
    ),
    "tags": flag("filter to traces carrying this tag (repeatable)", [], "TAG", names=("--tag",)),
    "model": flag("filter by model name", metavar="MODEL"),
    "environment": flag("filter by environment", metavar="ENV"),
    "session_id": flag("filter by session/thread ID", metavar="ID"),
    "from_time": flag(
        "start timestamp (ISO 8601) or day (YYYY-MM-DD)",
        metavar="ISO_OR_DAY",
        names=("--from", "--since"),
    ),
    "to_time": flag(
        "end timestamp (ISO 8601) or day (YYYY-MM-DD)",
        metavar="ISO_OR_DAY",
        names=("--to", "--until"),
    ),
    "has_feedback": flag(
        "keep only traces that carry numeric feedback/scores or an expected_output", False
    ),
    "min_score": flag("keep only traces whose numeric scores are all >= FLOAT", float, "FLOAT"),
    "tool": flag("SITREP filter: keep sessions invoking TOOL", metavar="TOOL"),
    "end": flag("SITREP filter: keep sessions ending with REASON", metavar="REASON"),
    "fb": flag(
        "SITREP filter: keep sessions tagged with feedback TAG",
        metavar="TAG",
        names=("--fb", "--feedback"),
    ),
    "q": flag("SITREP filter: full-text search phrase", metavar="QUERY"),
    "limit": flag("maximum number of traces to keep", int, "N"),
    "no_redact_pii": flag("disable default PII/secret redaction (enabled by default)", False),
    "keep_reasoning_blobs": flag(
        "keep opaque encrypted reasoning blocks instead of stripping them by default", False
    ),
    "allow_insecure_http": flag(
        "explicitly opt in to plaintext http:// with credentials for a trusted LAN server", False
    ),
    "allow_private_lan": flag(
        "explicitly opt in to RFC1918/ULA private LAN hosts (e.g. http://10.0.x.x:7487); cloud "
        "metadata, link-local, CGNAT, and unspecified addresses remain blocked",
        False,
    ),
    "allow_env_credentials": flag(
        "allow reading ambient provider env credentials when --host targets a custom non-default "
        "server (default: env credentials are sent only to official default origins and local "
        "SITREP)",
        False,
    ),
    "as_json": as_json("print the corpus manifest as JSON"),
}

InspectFlags = {
    "path": arg("corpus directory or corpus.json manifest path"),
    "preview": flag(
        "show zero-weight token count and trained-span preview for the first N rows", 0, "N"
    ),
    "as_json": as_json("print inspection report as JSON"),
}

_ACTIONS = {
    "vibe": ("draft a validated ConceptDataSpec YAML and zero-token plan from a topic", VibeFlags),
    "pull": (
        "pull traces from SITREP, Langfuse, LangSmith, Braintrust, PostHog, or local files",
        PullFlags,
    ),
    "inspect": (
        "verify SHA-256 digests in corpus.json and summarize rows, shape, source, and redaction",
        InspectFlags,
    ),
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_actions(parser, "corpus_command", _ACTIONS)


def run(args: argparse.Namespace) -> int:
    cmd = args.corpus_command
    if cmd == "vibe":
        asked = given(args, VibeFlags)
        as_j = asked.pop("as_json")
        out = asked.pop("out")
        draft = corpus.draft_vibe_concept_spec(
            asked.pop("topic"),
            target_rows=asked.pop("rows"),
            heldout_rows=asked.pop("heldout"),
            **asked,
        )
        if out:
            draft["out"] = str(Path(out).expanduser())
            try:
                atomic_write_text(Path(draft["out"]), draft["yaml"])
            except OSError as exc:
                raise DataRefusal(f"{out}: could not write YAML spec: {exc}") from None
        if as_j or out:
            planned = {k: draft["plan"][k] for k in ("counts", "estimated_calls")}
            show(draft if as_j else draft | planned, *_DRAFTED, as_json=as_j)
        else:
            print(draft["yaml"], end="")
    elif cmd == "pull":
        asked = given(args, PullFlags)
        filters = {k.removesuffix("_time"): asked.pop(k) for k in _FILTERS}
        kept = {
            k: v.strip() if isinstance(v, str) else v
            for k, v in filters.items()
            if (v.strip() if isinstance(v, str) else v) or (k == "min_score" and v is not None)
        }
        as_j = asked.pop("as_json")
        manifest = corpus.pull_trace_corpus(
            asked.pop("source"),
            out_dir=asked.pop("out"),
            filters=kept,
            redact_pii=not asked.pop("no_redact_pii"),
            strip_reasoning_blobs=not asked.pop("keep_reasoning_blobs"),
            allow_env_credentials_on_custom_host=asked.pop("allow_env_credentials"),
            **asked,
        )
        show(manifest, *_PULLED, as_json=as_j)
    else:
        found = corpus.inspect_corpus(args.path, preview=args.preview or 0)
        show(found, *_INSPECTED, as_json=args.as_json)
        previews = found.get("preview")
        if previews and not args.as_json:
            print("  preview:\n" + "\n".join(corpus.format_row_previews(previews)))
    return 0

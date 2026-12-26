"""A training corpus from traces or from a topic: drafting its spec, pulling it, and checking it."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from actuator.data.concept import SFT_COLUMNS, plan_concept_dataset
from actuator.data.connectors import (
    SITREP_STREAM_NOTE,
    connector_named,
    list_connectors,
    pull_records,
)
from actuator.data.rows.media import iter_rows
from actuator.data.rows.types import DataRefusal
from actuator.data.traces import CANONICAL_SHAPES, TraceFilters, as_map, local_record, shape_records
from actuator.errors import ActuatorRefusal
from actuator.harness import _traces_records as _tr
from actuator.io.atomic import atomic_write_json, atomic_write_jsonl, iter_jsonl_lines
from actuator.io.safe_tree import check_regular_file, sha256_file
from actuator.recipes.data import ColumnSpec, ConceptDataSpec

CORPUS_SCHEMA = "actuator.corpus/v1"

# --- Drafting a concept spec from a topic --------------------------------------------------------

_SCENARIOS = (
    (
        ("code", "python", "sql", "bug", "debug", "refactor", "api"),
        ("bug_fix", "implementation", "code_review", "edge_case"),
    ),
    (
        ("support", "ticket", "customer", "billing", "refund", "triage"),
        ("routine_request", "policy_exception", "missing_details", "escalation"),
    ),
    (
        ("math", "proof", "logic", "reason", "verify", "science"),
        ("direct_derivation", "multi_step", "boundary_case", "counterexample"),
    ),
    (
        ("safety", "injection", "security", "compliance", "policy"),
        ("benign_similar", "subtle_violation", "direct_attack", "ambiguous_context"),
    ),
    ((), ("everyday_case", "nuanced_case", "ambiguous_input", "edge_case")),
)
_STYLES = {
    "grpo": ("concise_exact", "structured_steps", "verified_final"),
    "dpo": ("concise_direct", "thorough_grounded", "clarifying_helpful"),
}
_ASKED_AXES = (
    (
        ("edge case", "edge-case", "corner case", "adversarial", "malformed", "tricky"),
        ("edge_case", ("standard", "adversarial", "malformed_input", "boundary_condition")),
        "added an edge_case variety axis (adversarial/malformed/boundary)",
    ),
    (
        ("abstain", "abstention", "refuse", "missing info", "missing context", "unanswerable"),
        ("answerability", ("answerable", "missing_context_abstain", "out_of_scope_abstain")),
        "added an answerability axis with abstention cases",
    ),
    (
        ("tool call", "function call", "tools"),
        ("tool_usage", ("no_tool_needed", "single_tool_call", "tool_error_recovery")),
        "added a tool_usage variety axis",
    ),
)
_JSON_COLUMNS = (*SFT_COLUMNS, ColumnSpec(name="json_valid", kind="code_check", template="json"))
_REFINED_TOKENS = 1536
_REFINABLE = ("concept", "system_prompt", "axes", "columns", "count", "heldout_count")


def _described(spec: ConceptDataSpec, problem: str | None = None) -> dict[str, Any]:
    written = spec.model_dump(mode="json", exclude_none=True)
    if not spec.columns:
        written.pop("columns", None)
    return {
        "name": spec.name,
        "method": spec.method,
        "spec": written,
        "yaml": yaml.safe_dump(written, sort_keys=False, allow_unicode=True),
        "plan": plan_concept_dataset(spec),
        "assistant_problem": problem,
    }


def _fitted(spec: ConceptDataSpec, part: str, value: Any) -> ConceptDataSpec:
    try:
        return ConceptDataSpec.model_validate({**spec.model_dump(), part: value})
    except ValidationError:
        return spec


def refined_draft(draft: Mapping[str, Any], provider: str, **call: bool) -> dict[str, Any]:
    """The draft with each part of its spec that ``provider`` improves and that still fits."""
    from actuator.eval.providers import complete_text
    from actuator.probes.judge import extract_json_object

    spec = ConceptDataSpec.model_validate(draft["spec"])
    parts = spec.model_dump(mode="json", include={*_REFINABLE}, exclude_none=True)
    asked = (
        "Improve this specification of a synthetic training corpus. Return ONLY a JSON object with "
        "the keys you change, each in the form it has here, and with 2-4 axes of 2-6 values each.\n"
        f"Topic: {draft['topic']}\nTraining method: {spec.method}\n{json.dumps(parts, indent=1)}"
    )
    problem = f"{provider} gave nothing that fits a corpus spec, so the draft is used as it is."
    try:
        reply = as_map(
            extract_json_object(complete_text(provider, asked, max_tokens=_REFINED_TOKENS, **call))
        )
    except ActuatorRefusal:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        reply = {}
        problem = f"{provider} could not refine the draft, which is used as it is: {exc}"
    better = spec
    for part in _REFINABLE:
        value = reply.get(part)
        if not value:
            continue
        if isinstance(value, list):
            value = [one for one in value if _fitted(spec, part, [one]) != spec]
        if value:
            better = _fitted(better, part, value)
    return {**draft, **_described(better, problem if better == spec else None)}


def draft_vibe_concept_spec(
    topic: str,
    *,
    guidance: Sequence[str] = (),
    examples: Sequence[str | Mapping[str, Any]] = (),
    method: str = "sft",
    target_rows: int = 100,
    heldout_rows: int = 20,
    provider: str = "ollama:qwen3:8b",
    name: str | None = None,
    assistant_provider: str | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """A checked concept spec for ``topic`` and ``guidance``, as YAML, with its slot plan."""
    topic = topic.strip()
    if not topic:
        raise DataRefusal("Topic must be a non-empty string.")
    if method not in ("sft", "dpo", "grpo", "kto"):
        raise DataRefusal(f"method {method!r} is not one of sft, dpo, grpo, kto.")
    if target_rows < 1 or heldout_rows < 0:
        raise DataRefusal(
            f"target_rows is 1 or more and heldout_rows 0 or more, not {target_rows!r} and "
            f"{heldout_rows!r}"
        )
    words = " ".join([topic, *guidance]).lower()

    def mentions(terms: Sequence[str]) -> bool:
        return any(term in words for term in terms)

    axes = [
        ("scenario", next(v for terms, v in _SCENARIOS if not terms or mentions(terms))),
        ("difficulty", ("standard", "challenging", "edge_case")),
        ("style", _STYLES.get(method, ("concise", "detailed", "step_by_step"))),
    ]
    applied = []
    system = [
        f"You are a focused specialist assistant trained for: {topic}. Be accurate, "
        "grounded, and consistent with the requested format."
    ]
    for terms, axis, note in _ASKED_AXES:
        if mentions(terms):
            axes.append(axis)
            applied.append(note)
            if axis[0] == "answerability":
                system.append(
                    "When target answerability asks for abstention, clearly abstain instead of "
                    "guessing."
                )
    if mentions(("concise", "brief", "short", "terse")):
        system.append("Keep assistant responses concise, direct, and free of filler.")
    wants_json = method in ("sft", "kto") and mentions(("json", "structured", "schema"))
    if wants_json:
        applied.append("added a required json_valid code_check column")
    given = [
        ex if isinstance(ex, str) else json.dumps(ex, ensure_ascii=False) for ex in examples[:5]
    ]
    seeds = [f"Example {i}: {text.strip()}" for i, text in enumerate(given, 1) if text.strip()]
    said = [f"Refinements: {' | '.join(guidance[-4:])}"] if guidance else []
    slug = re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower() or topic.lower()).strip("-")
    draft = {
        "name": slug[:48] or "vibe-corpus",
        "concept": "\n".join([topic, *said, *(["Seed examples:", *seeds] if seeds else [])]),
        "method": method,
        "provider": provider.strip(),
        "count": target_rows,
        "heldout_count": heldout_rows,
        "system_prompt": " ".join(system),
        "axes": [{"name": axis, "values": values} for axis, values in axes],
        "columns": _JSON_COLUMNS if wants_json else (),
        **fields,
    }
    vibe = {
        "schema": CORPUS_SCHEMA,
        "kind": "vibe_draft",
        "topic": topic,
        "refinements_applied": applied,
        **_described(ConceptDataSpec.model_validate(draft)),
    }
    return refined_draft(vibe, assistant_provider) if assistant_provider else vibe


# --- Pulling traces ------------------------------------------------------------------------------


def _file_records(source: str) -> tuple[str, list[dict[str, Any]], list[str]]:
    path = Path(source).expanduser()
    if not path.exists():
        known = ", ".join(list_connectors())
        raise DataRefusal(f"{source!r} is no local file and no trace connector ({known}).")
    held = _tr.load_trace_records(path)
    if _tr.is_sitrep_stream(held):
        return f"file:{path.name}", _tr.reconstruct_sitrep_sessions(held), [SITREP_STREAM_NOTE]
    return f"file:{path.name}", [local_record(record) for record in held], []


def pull_trace_corpus(
    source: str,
    *,
    out_dir: str | Path,
    shape: str = "sft",
    host: str | None = None,
    project: str | None = None,
    filters: Mapping[str, Any] | None = None,
    limit: int | None = None,
    redact_pii: bool = True,
    strip_reasoning_blobs: bool = True,
    **allowed: bool,
) -> dict[str, Any]:
    """Write ``train.jsonl`` and ``corpus.json`` from a trace service or a local export."""
    if shape not in CANONICAL_SHAPES:
        raise DataRefusal(f"shape {shape!r} is not one of {', '.join(CANONICAL_SHAPES)}.")
    if limit is not None and limit < 1:
        raise DataRefusal(f"limit must be >= 1, got {limit!r}")
    wanted = TraceFilters.of(filters or {})
    named = connector_named(source)
    truncated = False
    if named is None:
        connector = "file"
        label, records, notes = _file_records(source)
    else:
        connector, address = named
        label, records, pull = pull_records(
            connector,
            host=host or address,
            project=project,
            filters=wanted,
            shape=shape,
            limit=limit,
            **allowed,
        )
        notes = pull.notes
        truncated = pull.truncated
    matched = [r for r in records if wanted.keep(r, undated=connector == "sitrep")]
    left_out = len(records) - len(matched)
    rows, unusable, redaction = shape_records(
        matched[:limit],
        shape=shape,
        service=connector,
        redact_pii=redact_pii,
        strip_reasoning_blobs=strip_reasoning_blobs,
    )
    if not rows:
        raise DataRefusal(
            f"{label}: 0 usable {shape!r} rows produced from {len(records)} fetched trace(s) "
            f"(filtered_out={left_out}, skipped_unusable={unusable}); no corpus files were written."
        )
    out = Path(out_dir).expanduser()
    written = atomic_write_jsonl(out / "train.jsonl", rows, mode=0o644)
    manifest = {
        "schema": CORPUS_SCHEMA,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "source": label,
        "connector": connector,
        "shape": shape,
        "row_count": len(rows),
        "total_fetched": len(records),
        "filtered_out": left_out,
        "skipped_unusable": unusable,
        "truncated": truncated,
        "redaction": redaction,
        "files": {
            "train.jsonl": {
                "sha256": sha256_file(written),
                "bytes": written.stat().st_size,
                "rows": len(rows),
            }
        },
        "notes": notes,
    }
    saved = atomic_write_json(out / "corpus.json", manifest, mode=0o644)
    return {
        **manifest,
        "out_dir": str(out),
        "manifest_path": str(saved),
        "rows_path": str(written),
    }


# --- Showing rows without a tokenizer ------------------------------------------------------------


def _as_text(value: Any) -> str:
    turns = [as_map(turn) for turn in value] if isinstance(value, list) else []
    if turns and all("role" in turn for turn in turns):
        return "\n".join(f"{t['role']}: {_tr.content_text(t.get('content'))}" for t in turns)
    return _tr.content_text(value)


def _read_and_trained(row: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    if isinstance(row.get("messages"), list):
        said = [
            (str(turn.get("role") or "user").strip().lower(), _as_text(turn.get("content")))
            for turn in map(as_map, row["messages"])
        ]
        said = [(role, text) for role, text in said if text]
        return (
            [f"{role}: {text}" for role, text in said if role != "assistant"],
            [text for role, text in said if role == "assistant"],
        )
    if "chosen" in row and "rejected" in row:
        replies = []
        for k in ("chosen", "rejected"):
            v = _as_text(row[k])
            if v:
                replies.append(f"[{k}] {v}")
        return [_as_text(row.get("prompt"))], replies
    if "prompt" in row or "instruction" in row:
        asked = ("prompt" if "prompt" in row else "instruction", "input")
        answer = next(
            (
                row[k]
                for k in ("completion", "output", "response", "answer")
                if row.get(k) is not None
            ),
            None,
        )
        return [_as_text(row.get(k)) for k in asked], [_as_text(answer)]
    if "state" in row and "expected_output" in row:
        return [_as_text(row["state"])], [_as_text(row["expected_output"])]
    return [], [_as_text(row.get("text", row))]


def preview_rows(rows: Sequence[Any], *, limit: int) -> list[dict[str, Any]]:
    """The first ``limit`` rows, with an estimate of their tokens and how many are trained on."""

    def brief(text: str) -> str:
        line = " ".join(text.split())
        return line if len(line) <= 160 else line[:157].rstrip() + "..."

    shown = []
    for i, row in enumerate(rows[:limit]):
        if not isinstance(row, Mapping):
            continue
        context, trained = ("\n".join(filter(None, part)) for part in _read_and_trained(row))
        tokens = [math.ceil(len(text) / 4) for text in (context, trained)]
        share = tokens[1] / (sum(tokens) or 1)
        shown.append(
            {
                "index": i,
                "estimated_tokens": sum(tokens),
                "context_tokens": tokens[0],
                "train_tokens": tokens[1],
                "trained_ratio": round(share, 4),
                "trained_pct": round(share * 100, 1),
                "context_preview": brief(context),
                "train_preview": brief(trained),
            }
        )
    return shown


def format_row_previews(previews: Sequence[Mapping[str, Any]]) -> list[str]:
    return [
        f"  row {it['index'] + 1}: ~{it['estimated_tokens']} est. tokens "
        f"({it['trained_pct']:.1f}% trained) | context: "
        f"{json.dumps(it['context_preview'], ensure_ascii=False)} | train: "
        f"{json.dumps(it['train_preview'], ensure_ascii=False)}"
        for it in previews
    ]


# --- Checking a corpus against its manifest ------------------------------------------------------


def _listed_files(
    manifest: Mapping[str, Any], folder: Path, own: Path
) -> tuple[dict[str, tuple[str, str]], list[str]]:
    digests = as_map(manifest.get("sha256"))
    listed: dict[str, tuple[str, str]] = {}
    odd = []
    used = set()
    for label, entry in manifest["files"].items():
        if isinstance(entry, Mapping):
            listed[label] = (str(entry.get("path") or label), str(entry.get("sha256") or ""))
        elif isinstance(entry, str) and digests:
            name = next((k for k in (Path(entry).name, label, entry) if k in digests), None)
            if name is None and (folder / entry).resolve() == own.resolve():
                continue
            used.add(name)
            listed[label] = (entry, str(digests.get(name) or ""))
        else:
            odd.append(label)
    unlisted = {k: (k, str(v or "")) for k, v in digests.items() if k not in used}
    return {**unlisted, **listed}, odd


def _checked_file(folder: Path, label: str, path: str, sha256: str) -> tuple[dict[str, Any], str]:
    file, problem = check_regular_file(folder / path, label=label, within_root=folder)
    if file is None:
        return {}, problem or ""
    found = sha256_file(file)
    entry: dict[str, Any] = {
        "ok": True,
        "path": str(file),
        "sha256": found,
        "expected_sha256": sha256,
        "bytes": file.stat().st_size,
    }
    wrong = (
        [f"{label}: SHA-256 mismatch (expected {sha256[:12]}..., got {found[:12]}...)"]
        if found != sha256
        else []
    )
    if file.suffix.lower() in (".jsonl", ".ndjson"):
        try:
            entry["rows"] = sum(1 for _ in iter_jsonl_lines(file))
        except UnicodeDecodeError as exc:
            wrong.append(f"{label}: corrupt UTF-8: {exc}")
    return entry, "; ".join(wrong)


def inspect_corpus(path: str | Path, *, preview: int = 0) -> dict[str, Any]:
    """Check a corpus folder, or its manifest, against the digests it records, and summarize it."""
    if preview < 0:
        raise DataRefusal(f"preview must be >= 0, got {preview!r}")
    target = Path(path).expanduser()
    folders = [target / "corpus.json", target / "manifest.json"] if target.is_dir() else [target]
    file = next((f for f in folders if f.is_file()), None)
    if file is None:
        raise DataRefusal(f"{target}: corpus manifest not found.")
    try:
        manifest = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataRefusal(f"{file}: could not read corpus manifest JSON: {exc}") from None
    if not as_map(as_map(manifest).get("files")):
        raise DataRefusal(f"{file}: corpus manifest must be a JSON object with 'files' entries.")
    folder = file.parent.resolve()
    listed, odd = _listed_files(manifest, folder, file)
    files = {}
    problems = [f"{label}: unexpected non-mapping file entry in manifest" for label in odd]
    for label, (named, sha256) in listed.items():
        files[label], problem = _checked_file(folder, label, named, sha256)
        if problem:
            problems.append(problem)
    if problems:
        raise DataRefusal(f"{file} does not verify: {'; '.join(problems)}", code="refused")
    read = list(files.values())
    if not read:
        raise DataRefusal(f"{file}: corpus manifest verified 0 files.", code="refused")
    total = as_map(manifest.get("counts")).get("total", sum(e.get("rows", 0) for e in read))
    report = {
        "schema": str(manifest.get("schema") or CORPUS_SCHEMA),
        "manifest_path": str(file),
        "corpus_dir": str(folder),
        "integrity_ok": True,
        "mismatches": [],
        "source": manifest.get("source") or manifest.get("name") or "unknown",
        "connector": manifest.get("connector") or "concept",
        "shape": manifest.get("shape") or manifest.get("method") or "unknown",
        "row_count": int(manifest.get("row_count", total)),
        "redaction": manifest.get("redaction") or {},
        "files": files,
        "created_at": manifest.get("created_at"),
        "notes": list(manifest.get("notes") or ()),
    }
    if preview:
        ordered = [files.get("train.jsonl", {}), files.get("train", {}), *read]
        rows_file = next((Path(e["path"]) for e in ordered if "rows" in e), None)
        rows = list(islice(iter_rows(rows_file), preview)) if rows_file else []
        report["preview"] = preview_rows(rows, limit=preview)
    return report

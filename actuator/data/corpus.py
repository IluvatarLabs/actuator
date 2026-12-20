"""Unified Corpus orchestrator: Vibe-Corpus drafting, trace pulling, and SHA-256 inspection.

Provides Stage-0 corpus workflows using only the Python standard library + Actuator's existing
YAML/Pydantic spec models (zero PyTorch imports):

1. :func:`draft_vibe_concept_spec` — converts a topic, optional vibe-chat history, and optional
   seed examples into a validated :class:`~actuator.recipes.data.ConceptDataSpec` YAML plus a
   deterministic zero-token :func:`~actuator.data.concept.plan_concept_dataset` plan.
2. :func:`pull_trace_corpus` — pulls production traces from SITREP, Langfuse, LangSmith,
   Braintrust, PostHog, or local trace files, applies two-stage filtering, strips encrypted
   reasoning blocks, redacts PII/secrets by default, shapes to canonical Actuator JSONL
   (``sft``, ``decision``, ``router``, ``tasks``), and writes ``train.jsonl`` + SHA-256
   ``corpus.json`` atomically via ``.partial`` staging files.
3. :func:`inspect_corpus` — verifies SHA-256 digests in ``corpus.json`` (or concept
   ``manifest.json``) and reports row counts, shape, source, and redaction summary.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from actuator.data.concept import plan_concept_dataset
from actuator.data.connectors import (
    CANONICAL_SHAPES,
    CONNECTORS,
    TraceFilters,
    coerce_messages,
    coerce_scores,
    create_connector,
    list_connectors,
    parse_connector_source,
    shape_records,
)
from actuator.data.rows import DataRefusal
from actuator.data.traces import (
    is_sitrep_stream,
    load_trace_records,
    reconstruct_sitrep_sessions,
)
from actuator.recipes.data import ColumnSpec, ConceptDataSpec, VarietyAxis

__all__ = [
    "CORPUS_SCHEMA",
    "draft_vibe_concept_spec",
    "estimate_tokens",
    "extract_row_spans",
    "format_row_previews",
    "inspect_corpus",
    "preview_rows",
    "pull_trace_corpus",
]

CORPUS_SCHEMA = "actuator.corpus/v1"

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_VALID_VIBE_METHODS = ("sft", "dpo", "grpo", "kto")


def _slugify(text: str) -> str:
    slug = _SLUG_RE.sub("-", text.strip().lower()).strip("-")
    return slug[:48] or "vibe-corpus"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text_atomic(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_name(target.name + ".partial")
    try:
        staged.write_text(content, encoding="utf-8")
        staged.replace(target)
    except Exception:
        staged.unlink(missing_ok=True)
        raise


def _format_examples_block(examples: Sequence[Mapping[str, Any] | str]) -> str:
    rendered: list[str] = []
    for idx, ex in enumerate(examples[:5], start=1):
        if isinstance(ex, str):
            cleaned = ex.strip()
            if cleaned:
                rendered.append(f"Example {idx}: {cleaned}")
        elif isinstance(ex, Mapping):
            compact = json.dumps(dict(ex), ensure_ascii=False)
            rendered.append(f"Example {idx}: {compact}")
    return "\n".join(rendered)


def _extract_chat_guidance(chat_history: Sequence[Mapping[str, Any]]) -> list[str]:
    notes: list[str] = []
    for msg in chat_history:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        content = msg.get("content")
        if role == "user" and isinstance(content, str) and content.strip():
            notes.append(content.strip())
    return notes


def _default_axes_for_vibe(topic: str, method: str, guidance: Sequence[str]) -> tuple[VarietyAxis, ...]:
    lower_blob = " ".join([topic, *guidance]).lower()
    if any(w in lower_blob for w in ("code", "python", "sql", "bug", "debug", "refactor", "api")):
        scenarios = ("bug_fix", "implementation", "code_review", "edge_case")
    elif any(w in lower_blob for w in ("support", "ticket", "customer", "billing", "refund", "triage")):
        scenarios = ("routine_request", "policy_exception", "missing_details", "escalation")
    elif any(w in lower_blob for w in ("math", "proof", "logic", "reason", "verify", "science")):
        scenarios = ("direct_derivation", "multi_step", "boundary_case", "counterexample")
    elif any(w in lower_blob for w in ("safety", "injection", "security", "compliance", "policy")):
        scenarios = ("benign_similar", "subtle_violation", "direct_attack", "ambiguous_context")
    else:
        scenarios = ("everyday_case", "nuanced_case", "ambiguous_input", "edge_case")

    if method == "grpo":
        styles = ("concise_exact", "structured_steps", "verified_final")
    elif method == "dpo":
        styles = ("concise_direct", "thorough_grounded", "clarifying_helpful")
    else:
        styles = ("concise", "detailed", "step_by_step")

    return (
        VarietyAxis(name="scenario", values=scenarios),
        VarietyAxis(name="difficulty", values=("standard", "challenging", "edge_case")),
        VarietyAxis(name="style", values=styles),
    )


def _try_llm_refine(
    *,
    topic: str,
    method: str,
    base_concept: str,
    base_system_prompt: str,
    base_axes: tuple[VarietyAxis, ...],
    assistant_provider: str | None,
    complete_fn: Callable[..., Any] | None,
) -> tuple[str, str, tuple[VarietyAxis, ...]]:
    prompt = (
        "You are designing a synthetic training corpus specification for Actuator.\n"
        f"Topic: {topic}\n"
        f"Training method: {method}\n"
        f"Current concept summary: {base_concept}\n"
        "Return ONLY valid JSON with keys: "
        '"concept" (string), "system_prompt" (string), and '
        '"axes" (list of {"name": str, "values": [str, ...]} with 2-4 axes of 2-6 values each).'
    )
    try:
        if complete_fn is not None:
            raw = str(complete_fn(prompt))
        elif assistant_provider:
            from actuator.eval.providers import complete_text

            raw = complete_text(assistant_provider, prompt)
        else:
            return base_concept, base_system_prompt, base_axes
        stripped = raw.strip()
        if "```" in stripped:
            parts = stripped.split("```")
            for chunk in parts:
                chunk_s = chunk.strip()
                if chunk_s.startswith("json"):
                    chunk_s = chunk_s[4:].strip()
                if chunk_s.startswith("{") and chunk_s.endswith("}"):
                    stripped = chunk_s
                    break
        parsed = json.loads(stripped)
        if not isinstance(parsed, Mapping):
            return base_concept, base_system_prompt, base_axes
        new_concept = str(parsed.get("concept") or base_concept).strip() or base_concept
        new_sys = str(parsed.get("system_prompt") or base_system_prompt).strip() or base_system_prompt
        raw_axes = parsed.get("axes")
        new_axes: list[VarietyAxis] = []
        if isinstance(raw_axes, list):
            for item in raw_axes[:5]:
                if isinstance(item, Mapping) and item.get("name") and isinstance(item.get("values"), list):
                    vals = tuple(str(v).strip() for v in item["values"] if str(v).strip())
                    if vals:
                        new_axes.append(VarietyAxis(name=str(item["name"]).strip(), values=vals))
        axes_final = tuple(new_axes) if new_axes else base_axes
        return new_concept, new_sys, axes_final
    except (ValueError, TypeError, KeyError, RuntimeError, OSError, DataRefusal):
        return base_concept, base_system_prompt, base_axes


def draft_vibe_concept_spec(
    topic: str,
    *,
    chat_history: Sequence[Mapping[str, Any]] = (),
    examples: Sequence[Mapping[str, Any] | str] = (),
    method: str = "sft",
    target_rows: int = 100,
    heldout_rows: int = 20,
    provider: str = "ollama:qwen3:8b",
    name: str | None = None,
    seed: int = 42,
    mask_pii: bool = False,
    verifier: str | None = None,
    assistant_provider: str | None = None,
    complete_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Draft a validated :class:`ConceptDataSpec` YAML and deterministic zero-token plan.

    Runs 100% deterministically offline by default (zero tokens spent). When
    ``assistant_provider`` or ``complete_fn`` is given, optionally refines the concept
    description, system prompt, and variety axes while enforcing strict Pydantic validation.
    """
    if not isinstance(topic, str) or not topic.strip():
        raise DataRefusal("Topic must be a non-empty string.")
    cleaned_topic = topic.strip()
    norm_method = str(method or "sft").strip().lower()
    if norm_method not in _VALID_VIBE_METHODS:
        raise DataRefusal(
            f"Unsupported concept method {method!r}; expected one of {', '.join(_VALID_VIBE_METHODS)}."
        )
    if target_rows < 1:
        raise DataRefusal(f"target_rows must be >= 1, got {target_rows!r}")
    if heldout_rows < 0:
        raise DataRefusal(f"heldout_rows must be >= 0, got {heldout_rows!r}")

    guidance = _extract_chat_guidance(chat_history)
    examples_block = _format_examples_block(examples)

    concept_parts = [cleaned_topic]
    if guidance:
        concept_parts.append("Refinements: " + " | ".join(guidance[-4:]))
    if examples_block:
        concept_parts.append("Seed examples:\n" + examples_block)
    base_concept = "\n".join(concept_parts)

    base_system_prompt = (
        f"You are a focused specialist assistant trained for: {cleaned_topic}. "
        "Be accurate, grounded, and consistent with the requested format."
    )
    base_axes = _default_axes_for_vibe(cleaned_topic, norm_method, guidance)

    if assistant_provider is not None or complete_fn is not None:
        concept_text, sys_prompt, axes = _try_llm_refine(
            topic=cleaned_topic,
            method=norm_method,
            base_concept=base_concept,
            base_system_prompt=base_system_prompt,
            base_axes=base_axes,
            assistant_provider=assistant_provider,
            complete_fn=complete_fn,
        )
    else:
        concept_text, sys_prompt, axes = base_concept, base_system_prompt, base_axes

    spec_name = _slugify(name) if name and name.strip() else _slugify(cleaned_topic)
    columns: tuple[ColumnSpec, ...] = ()

    spec = ConceptDataSpec(
        name=spec_name,
        concept=concept_text,
        method=norm_method,  # type: ignore[arg-type]
        provider=provider.strip(),
        count=int(target_rows),
        heldout_count=int(heldout_rows),
        seed=int(seed),
        system_prompt=sys_prompt,
        axes=axes,
        columns=columns,
        verifier=verifier,
        mask_pii=bool(mask_pii),
    )

    plan = plan_concept_dataset(spec)
    spec_dict = spec.model_dump(mode="json", exclude_none=True)
    # Remove empty columns list so YAML stays clean and uses default columns cleanly
    if not spec_dict.get("columns"):
        spec_dict.pop("columns", None)
    yaml_text = yaml.safe_dump(spec_dict, sort_keys=False, allow_unicode=True)

    return {
        "schema": CORPUS_SCHEMA,
        "kind": "vibe_draft",
        "name": spec.name,
        "topic": cleaned_topic,
        "method": spec.method,
        "spec": spec_dict,
        "yaml": yaml_text,
        "plan": plan,
    }


def _is_connector_source(source: str) -> bool:
    cleaned = source.strip().lower()
    if cleaned in CONNECTORS:
        return True
    return any(
        cleaned.startswith((f"{name}://", f"{name}+http://", f"{name}+https://"))
        for name in CONNECTORS
    )


def _normalize_local_trace_record(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a local trace row (Actuator, Langfuse, LangSmith, Braintrust, PostHog, or OpenAI)."""
    # Already-shaped decision row
    if "state" in raw and "expected_output" in raw:
        return dict(raw)

    messages: list[dict[str, Any]] = []
    if isinstance(raw.get("messages"), list):
        messages = coerce_messages(raw["messages"], default_role="user")
    elif "inputs" in raw or "outputs" in raw:
        inp = raw.get("inputs")
        messages = coerce_messages(inp.get("messages", inp) if isinstance(inp, Mapping) else inp, default_role="user")
        messages += coerce_messages(raw.get("outputs"), default_role="assistant")
    elif "input" in raw or "output" in raw:
        messages = coerce_messages(raw.get("input"), default_role="user")
        messages += coerce_messages(raw.get("output"), default_role="assistant")
    elif "$ai_input" in raw or isinstance(raw.get("properties"), Mapping):
        props = raw.get("properties") if isinstance(raw.get("properties"), Mapping) else raw
        messages = coerce_messages(props.get("$ai_input"), default_role="user")
        messages += coerce_messages(
            props.get("$ai_output_choices") or props.get("$ai_output"),
            default_role="assistant",
        )
    elif isinstance(raw.get("request"), Mapping):
        req = raw["request"]
        messages = coerce_messages(req.get("messages"), default_role="user")
        resp = raw.get("response")
        if isinstance(resp, Mapping):
            messages += coerce_messages(resp.get("choices") or resp.get("content"), default_role="assistant")

    meta = dict(raw["metadata"]) if isinstance(raw.get("metadata"), Mapping) else {}
    if raw.get("model") and not meta.get("model"):
        meta["model"] = raw["model"]
    if raw.get("session_id") and not meta.get("session_id"):
        meta["session_id"] = str(raw["session_id"])

    out: dict[str, Any] = {
        "id": str(raw.get("id") or raw.get("trace_id") or raw.get("run_id") or ""),
        "session_id": str(raw.get("session_id") or meta.get("session_id") or raw.get("id") or ""),
        "messages": messages,
        "metadata": meta,
        "scores": coerce_scores(raw.get("scores") or raw.get("feedback_stats")),
        "metrics": dict(raw["metrics"]) if isinstance(raw.get("metrics"), Mapping) else {},
    }
    if raw.get("timestamp") or raw.get("created") or raw.get("start_time"):
        out["timestamp"] = raw.get("timestamp") or raw.get("created") or raw.get("start_time")
    if raw.get("expected_output") is not None:
        out["expected_output"] = raw["expected_output"]
    elif raw.get("expected") is not None:
        out["expected_output"] = raw["expected"]
    return out


def pull_trace_corpus(
    source: str,
    *,
    out_dir: str | Path,
    shape: str = "sft",
    host: str | None = None,
    project: str | None = None,
    filters: Mapping[str, Any] | None = None,
    credentials: Mapping[str, str] | None = None,
    redact_pii: bool = True,
    strip_reasoning_blobs: bool = True,
    allow_insecure_http: bool = False,
    allow_loopback: bool = True,
    allow_private_lan: bool = False,
    allow_env_credentials_on_custom_host: bool = False,
    limit: int | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Pull traces from a connector or local file, shape to canonical JSONL, and write SHA-256 ``corpus.json``."""
    if shape not in CANONICAL_SHAPES:
        raise DataRefusal(
            f"Unsupported corpus shape {shape!r}; expected one of {', '.join(CANONICAL_SHAPES)}."
        )
    if limit is not None and limit < 1:
        raise DataRefusal(f"limit must be >= 1, got {limit!r}")

    trace_filters = TraceFilters(filters or {})
    notes: list[str] = []
    truncated = False

    if _is_connector_source(source):
        connector_name, _ = parse_connector_source(source)
        connector = create_connector(
            source,
            host=host,
            project=project,
            credentials=credentials,
            allow_loopback=allow_loopback,
            allow_private_lan=allow_private_lan,
            allow_insecure_http=allow_insecure_http,
            allow_env_credentials_on_custom_host=allow_env_credentials_on_custom_host,
            env=env,
        )
        result = connector.pull(filters=trace_filters, shape=shape, limit=limit)
        raw_records = result.records
        source_label = result.source
        total_fetched = result.total_fetched
        filtered_out = result.filtered_out
        truncated = bool(result.truncated)
        notes.extend(result.notes)
    else:
        local_path = Path(source).expanduser()
        if not local_path.exists():
            raise DataRefusal(
                f"{source!r}: not a known trace connector ({', '.join(list_connectors())}) "
                f"and local file/directory does not exist."
            )
        connector_name = "file"
        source_label = f"file:{local_path.name}"
        loaded = load_trace_records(local_path)
        if is_sitrep_stream(loaded):
            normalized_all = reconstruct_sitrep_sessions(loaded)
            notes.append("Reconstructed conversations from raw SITREP NDJSON stream.")
        else:
            normalized_all = [_normalize_local_trace_record(r) for r in loaded]
        total_fetched = len(normalized_all)
        raw_records = []
        filtered_out = 0
        for rec in normalized_all:
            if not trace_filters.matches_all(rec):
                filtered_out += 1
                continue
            raw_records.append(rec)
            if limit is not None and len(raw_records) >= limit:
                break

    shaped_rows, shape_stats = shape_records(
        raw_records,
        shape=shape,
        provider_default=connector_name,
        redact_pii=redact_pii,
        strip_reasoning_blobs=strip_reasoning_blobs,
    )
    if not shaped_rows:
        raise DataRefusal(
            f"{source_label}: 0 usable {shape!r} rows produced from {total_fetched} fetched trace(s) "
            f"(filtered_out={filtered_out}, skipped_unusable={shape_stats['skipped_unusable']}); "
            "no corpus files were written."
        )

    out_path = Path(out_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)
    rows_file = out_path / "train.jsonl"
    jsonl_payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in shaped_rows)
    _write_text_atomic(rows_file, jsonl_payload)
    rows_sha = _sha256_file(rows_file)
    rows_bytes = rows_file.stat().st_size

    manifest: dict[str, Any] = {
        "schema": CORPUS_SCHEMA,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "source": source_label,
        "connector": connector_name,
        "shape": shape,
        "row_count": len(shaped_rows),
        "total_fetched": total_fetched,
        "filtered_out": filtered_out,
        "skipped_unusable": shape_stats["skipped_unusable"],
        "truncated": truncated,
        "redaction": shape_stats["redaction"],
        "files": {
            "train.jsonl": {
                "sha256": rows_sha,
                "bytes": rows_bytes,
                "rows": len(shaped_rows),
            }
        },
        "notes": notes,
    }
    manifest_file = out_path / "corpus.json"
    _write_text_atomic(manifest_file, json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    return {
        **manifest,
        "out_dir": str(out_path),
        "manifest_path": str(manifest_file),
        "rows_path": str(rows_file),
    }


def estimate_tokens(text: str) -> int:
    """Zero-weight character-based token estimate (~4 characters per token)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4.0))


def _truncate_preview(text: str, max_chars: int) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max(0, max_chars - 3)].rstrip() + "..."


def _flatten_content(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        parts: list[str] = []
        for item in value:
            if isinstance(item, Mapping):
                if "role" in item and "content" in item:
                    parts.append(f"{item['role']}: {_flatten_content(item['content'])}")
                elif "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(json.dumps(dict(item), ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    if isinstance(value, Mapping):
        return json.dumps(dict(value), ensure_ascii=False, sort_keys=True)
    return str(value)


def extract_row_spans(
    row: Mapping[str, Any],
    *,
    index: int = 0,
    max_chars: int = 160,
) -> dict[str, Any]:
    """Split one dataset row into ``context`` vs ``train`` spans with zero model weights."""
    context_parts: list[str] = []
    train_parts: list[str] = []

    if isinstance(row.get("messages"), list):
        for turn in row["messages"]:
            if not isinstance(turn, Mapping):
                continue
            role = str(turn.get("role") or "user").strip().lower()
            text = _flatten_content(turn.get("content"))
            if not text:
                continue
            if role == "assistant":
                train_parts.append(text)
            else:
                context_parts.append(f"{role}: {text}")
    elif "chosen" in row and "rejected" in row:
        if row.get("prompt") is not None:
            context_parts.append(_flatten_content(row.get("prompt")))
        chosen_text = _flatten_content(row.get("chosen"))
        rejected_text = _flatten_content(row.get("rejected"))
        if chosen_text:
            train_parts.append(f"[chosen] {chosen_text}")
        if rejected_text:
            train_parts.append(f"[rejected] {rejected_text}")
    elif "prompt" in row or "instruction" in row:
        prompt_val = row.get("prompt") if "prompt" in row else row.get("instruction")
        if prompt_val is not None:
            context_parts.append(_flatten_content(prompt_val))
        if row.get("input"):
            context_parts.append(_flatten_content(row.get("input")))
        for key in ("completion", "output", "response", "answer"):
            if row.get(key) is not None:
                train_parts.append(_flatten_content(row.get(key)))
                break
    elif "state" in row and "expected_output" in row:
        context_parts.append(_flatten_content(row.get("state")))
        train_parts.append(_flatten_content(row.get("expected_output")))
    elif "text" in row:
        train_parts.append(_flatten_content(row.get("text")))
    else:
        train_parts.append(_flatten_content(row))

    context_text = "\n".join(p for p in context_parts if p)
    train_text = "\n".join(p for p in train_parts if p)
    context_tokens = estimate_tokens(context_text)
    train_tokens = estimate_tokens(train_text)
    total_tokens = context_tokens + train_tokens
    trained_ratio = (train_tokens / total_tokens) if total_tokens > 0 else 0.0

    return {
        "index": index,
        "estimated_tokens": total_tokens,
        "context_tokens": context_tokens,
        "train_tokens": train_tokens,
        "trained_ratio": round(trained_ratio, 4),
        "trained_pct": round(trained_ratio * 100.0, 1),
        "context_preview": _truncate_preview(context_text, max_chars),
        "train_preview": _truncate_preview(train_text, max_chars),
    }


def preview_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    limit: int = 5,
    max_chars: int = 160,
) -> list[dict[str, Any]]:
    """Build zero-weight previews for up to ``limit`` rows."""
    if isinstance(limit, bool) or limit < 0:
        raise DataRefusal(f"preview limit must be >= 0, got {limit!r}")
    if limit == 0:
        return []
    return [
        extract_row_spans(row, index=idx, max_chars=max_chars)
        for idx, row in enumerate(rows[:limit])
        if isinstance(row, Mapping)
    ]


def format_row_previews(previews: Sequence[Mapping[str, Any]]) -> list[str]:
    """Render concise single-row summary lines for CLI preview output."""
    lines: list[str] = []
    for item in previews:
        idx = int(item.get("index", 0)) + 1
        est = int(item.get("estimated_tokens", 0))
        pct = float(item.get("trained_pct", 0.0))
        ctx = str(item.get("context_preview") or "")
        trn = str(item.get("train_preview") or "")
        lines.append(
            f"  row {idx}: ~{est} est. tokens ({pct:.1f}% trained) | "
            f"context: {json.dumps(ctx, ensure_ascii=False)} | "
            f"train: {json.dumps(trn, ensure_ascii=False)}"
        )
    return lines


def _load_preview_rows_from_file(path: Path, limit: int) -> list[dict[str, Any]]:
    loaded: list[Mapping[str, Any]] = []
    if limit <= 0 or not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except ValueError:
                continue
            if isinstance(obj, Mapping):
                loaded.append(obj)
                if len(loaded) >= limit:
                    break
    return preview_rows(loaded, limit=limit)


def inspect_corpus(path: str | Path, *, verify: bool = True, preview: int = 0) -> dict[str, Any]:
    """Inspect a corpus directory or ``corpus.json`` manifest and verify all SHA-256 digests."""
    if isinstance(preview, bool) or preview < 0:
        raise DataRefusal(f"preview must be >= 0, got {preview!r}")
    target = Path(path).expanduser()
    if target.is_dir():
        if (target / "corpus.json").is_file():
            manifest_path = target / "corpus.json"
        elif (target / "manifest.json").is_file():
            manifest_path = target / "manifest.json"
        else:
            raise DataRefusal(f"{target}: no corpus.json or manifest.json found in directory.")
    elif target.is_file():
        manifest_path = target
    else:
        raise DataRefusal(f"{target}: corpus path does not exist.")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise DataRefusal(f"{manifest_path}: could not read corpus manifest JSON: {exc}") from None
    if not isinstance(manifest, Mapping):
        raise DataRefusal(f"{manifest_path}: corpus manifest must be a JSON object.")

    corpus_dir = manifest_path.parent.resolve()
    manifest_resolved = manifest_path.resolve()
    files_meta = manifest.get("files")
    top_sha256 = manifest.get("sha256")
    has_top_sha256 = isinstance(top_sha256, Mapping)
    if not isinstance(files_meta, Mapping) or not files_meta:
        raise DataRefusal(f"{manifest_path}: corpus manifest has no 'files' entries to verify.")

    verified_files: dict[str, dict[str, Any]] = {}
    mismatches: list[str] = []
    total_rows = 0
    files_verified = 0
    covered_sha_keys: set[str] = set()

    def _verify_one(label: str, raw_rel: str, expected_sha: str) -> None:
        nonlocal total_rows, files_verified
        raw_p = Path(raw_rel)
        candidate = (raw_p if raw_p.is_absolute() else (corpus_dir / raw_p)).resolve()
        try:
            candidate.relative_to(corpus_dir)
        except ValueError:
            mismatches.append(f"{label}: path escapes corpus directory")
            verified_files[label] = {"ok": False, "error": "path_escape"}
            return
        if not candidate.is_file():
            mismatches.append(f"{label}: missing file {raw_rel}")
            verified_files[label] = {"ok": False, "error": "missing"}
            return

        # Hash raw bytes BEFORE decoding UTF-8 so binary corruption is caught cleanly.
        actual_sha = _sha256_file(candidate)
        actual_bytes = candidate.stat().st_size
        files_verified += 1
        sha_ok = bool(expected_sha) and actual_sha == expected_sha
        if not sha_ok:
            mismatches.append(
                f"{label}: SHA-256 mismatch (expected {expected_sha[:12]}..., got {actual_sha[:12]}...)"
            )

        actual_rows: int | None = None
        decode_error: str | None = None
        if candidate.suffix.lower() in (".jsonl", ".ndjson"):
            try:
                from actuator.data.jsonl import iter_jsonl_lines

                actual_rows = sum(
                    1 for _ in iter_jsonl_lines(candidate.read_text(encoding="utf-8"))
                )
                total_rows += actual_rows
            except UnicodeDecodeError as exc:
                decode_error = f"corrupt UTF-8: {exc}"
                mismatches.append(f"{label}: {decode_error}")

        file_ok = sha_ok and decode_error is None
        entry: dict[str, Any] = {
            "ok": file_ok,
            "path": str(candidate),
            "sha256": actual_sha,
            "expected_sha256": expected_sha,
            "bytes": actual_bytes,
        }
        if actual_rows is not None:
            entry["rows"] = actual_rows
        if decode_error is not None:
            entry["error"] = "corrupt_utf8"
        verified_files[label] = entry

    for rel_key, info in files_meta.items():
        key_str = str(rel_key)
        if isinstance(info, Mapping):
            rel_name = str(info.get("path") or key_str)
            expected_sha = str(info.get("sha256") or "")
            _verify_one(key_str, rel_name, expected_sha)
        elif isinstance(info, str) and has_top_sha256:
            assert isinstance(top_sha256, Mapping)
            raw_p = Path(info)
            candidate = (raw_p if raw_p.is_absolute() else (corpus_dir / raw_p)).resolve()
            try:
                candidate.relative_to(corpus_dir)
            except ValueError:
                mismatches.append(f"{key_str}: path escapes corpus directory")
                verified_files[key_str] = {"ok": False, "error": "path_escape"}
                continue
            sha_lookup_key: str | None = None
            for cand_key in (candidate.name, key_str, info):
                if cand_key in top_sha256:
                    sha_lookup_key = cand_key
                    break
            # Concept manifest.json lists itself under files["manifest"] without a self-hash.
            if sha_lookup_key is None and key_str == "manifest" and candidate == manifest_resolved:
                continue
            if sha_lookup_key is not None:
                covered_sha_keys.add(sha_lookup_key)
                expected_sha = str(top_sha256.get(sha_lookup_key) or "")
            else:
                expected_sha = ""
            _verify_one(key_str, info, expected_sha)
        else:
            mismatches.append(f"{key_str}: unexpected non-mapping file entry in manifest")
            verified_files[key_str] = {"ok": False, "error": "invalid_entry"}

    if has_top_sha256:
        assert isinstance(top_sha256, Mapping)
        for sha_name, sha_hex in top_sha256.items():
            sha_name_str = str(sha_name)
            if sha_name_str in covered_sha_keys or sha_name_str in verified_files:
                continue
            _verify_one(sha_name_str, sha_name_str, str(sha_hex or ""))

    integrity_ok = len(mismatches) == 0 and files_verified > 0
    if verify and mismatches:
        raise DataRefusal(
            f"{manifest_path}: corpus integrity verification failed: {'; '.join(mismatches)}",
            code="refused",
        )
    if files_verified == 0:
        raise DataRefusal(
            f"{manifest_path}: corpus manifest verified 0 files.",
            code="refused",
        )

    row_count = manifest.get("row_count")
    if row_count is None:
        counts = manifest.get("counts")
        if isinstance(counts, Mapping) and isinstance(counts.get("total"), int):
            row_count = counts["total"]
        else:
            row_count = total_rows

    report: dict[str, Any] = {
        "schema": str(manifest.get("schema") or CORPUS_SCHEMA),
        "manifest_path": str(manifest_path),
        "corpus_dir": str(corpus_dir),
        "integrity_ok": integrity_ok,
        "mismatches": mismatches,
        "source": manifest.get("source") or manifest.get("name") or "unknown",
        "connector": manifest.get("connector") or "concept",
        "shape": manifest.get("shape") or manifest.get("method") or "unknown",
        "row_count": int(row_count),
        "redaction": manifest.get("redaction") or {},
        "files": verified_files,
        "created_at": manifest.get("created_at"),
        "notes": list(manifest.get("notes") or ()),
    }
    if preview > 0:
        preview_target: Path | None = None
        for preferred in ("train.jsonl", "train"):
            entry = verified_files.get(preferred)
            if isinstance(entry, Mapping) and entry.get("ok") and entry.get("path"):
                cand = Path(str(entry["path"]))
                if cand.suffix.lower() in (".jsonl", ".ndjson"):
                    preview_target = cand
                    break
        if preview_target is None:
            for entry in verified_files.values():
                if isinstance(entry, Mapping) and entry.get("ok") and entry.get("path"):
                    cand = Path(str(entry["path"]))
                    if cand.suffix.lower() in (".jsonl", ".ndjson"):
                        preview_target = cand
                        break
        report["preview"] = (
            _load_preview_rows_from_file(preview_target, preview)
            if preview_target is not None
            else []
        )
    return report

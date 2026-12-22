"""Unified Corpus orchestrator: Vibe-Corpus drafting, trace pulling, and SHA-256 inspection.

Pure Python standard library + Pydantic/YAML spec models (zero PyTorch imports).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from actuator.data._synth import pop_known_options, sha256_file, write_json_safe, write_jsonl_safe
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
from actuator.data.jsonl import iter_jsonl_lines
from actuator.data.rows import DataRefusal
from actuator.io.atomic import iter_jsonl_lines as iter_jsonl_file_lines

if TYPE_CHECKING:
    from actuator.recipes.data import VarietyAxis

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
_DRAFT_OPTION_DEFAULTS: dict[str, Any] = {
    "chat_history": (),
    "examples": (),
    "mask_pii": False,
    "verifier": None,
    "assistant_provider": None,
    "complete_fn": None,
}
_PULL_OPTION_DEFAULTS: dict[str, Any] = {
    "credentials": None,
    "redact_pii": True,
    "strip_reasoning_blobs": True,
    "allow_insecure_http": False,
    "allow_loopback": True,
    "allow_private_lan": False,
    "allow_env_credentials_on_custom_host": False,
    "env": None,
}


def _slugify(text: str) -> str:
    return _SLUG_RE.sub("-", text.strip().lower()).strip("-")[:48] or "vibe-corpus"


def _format_examples_block(examples: Sequence[Mapping[str, Any] | str]) -> str:
    rendered: list[str] = []
    for idx, ex in enumerate(examples[:5], start=1):
        if isinstance(ex, str) and ex.strip():
            rendered.append(f"Example {idx}: {ex.strip()}")
        elif isinstance(ex, Mapping):
            rendered.append(f"Example {idx}: {json.dumps(dict(ex), ensure_ascii=False)}")
    return "\n".join(rendered)


def _extract_chat_guidance(chat_history: Sequence[Mapping[str, Any]]) -> list[str]:
    return [
        content.strip()
        for msg in chat_history
        if isinstance(msg, Mapping)
        and str(msg.get("role") or "user").strip().lower() == "user"
        and isinstance(content := msg.get("content"), str)
        and content.strip()
    ]


def _default_axes_for_vibe(
    topic: str, method: str, guidance: Sequence[str]
) -> tuple[VarietyAxis, ...]:
    from actuator.recipes.data import VarietyAxis

    blob = " ".join([topic, *guidance]).lower()
    if any(w in blob for w in ("code", "python", "sql", "bug", "debug", "refactor", "api")):
        scenarios = ("bug_fix", "implementation", "code_review", "edge_case")
    elif any(w in blob for w in ("support", "ticket", "customer", "billing", "refund", "triage")):
        scenarios = ("routine_request", "policy_exception", "missing_details", "escalation")
    elif any(w in blob for w in ("math", "proof", "logic", "reason", "verify", "science")):
        scenarios = ("direct_derivation", "multi_step", "boundary_case", "counterexample")
    elif any(w in blob for w in ("safety", "injection", "security", "compliance", "policy")):
        scenarios = ("benign_similar", "subtle_violation", "direct_attack", "ambiguous_context")
    else:
        scenarios = ("everyday_case", "nuanced_case", "ambiguous_input", "edge_case")

    styles = (
        ("concise_exact", "structured_steps", "verified_final")
        if method == "grpo"
        else ("concise_direct", "thorough_grounded", "clarifying_helpful")
        if method == "dpo"
        else ("concise", "detailed", "step_by_step")
    )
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
        f"Topic: {topic}\nTraining method: {method}\nCurrent concept summary: {base_concept}\n"
        'Return ONLY valid JSON with keys: "concept" (string), "system_prompt" (string), and '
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
            for chunk in stripped.split("```"):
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
        new_sys = (
            str(parsed.get("system_prompt") or base_system_prompt).strip() or base_system_prompt
        )
        new_axes: list[VarietyAxis] = []
        raw_axes = parsed.get("axes")
        if isinstance(raw_axes, list):
            from actuator.recipes.data import VarietyAxis

            for item in raw_axes[:5]:
                if (
                    isinstance(item, Mapping)
                    and item.get("name")
                    and isinstance(item.get("values"), list)
                ):
                    vals = tuple(str(v).strip() for v in item["values"] if str(v).strip())
                    if vals:
                        new_axes.append(VarietyAxis(name=str(item["name"]).strip(), values=vals))
        return new_concept, new_sys, tuple(new_axes) if new_axes else base_axes
    except (ValueError, TypeError, KeyError, RuntimeError, OSError, DataRefusal):
        return base_concept, base_system_prompt, base_axes


def draft_vibe_concept_spec(
    topic: str,
    *,
    method: str = "sft",
    target_rows: int = 100,
    heldout_rows: int = 20,
    provider: str = "ollama:qwen3:8b",
    name: str | None = None,
    seed: int = 42,
    **options: Any,
) -> dict[str, Any]:
    """Draft a validated :class:`ConceptDataSpec` YAML and deterministic zero-token plan."""
    opts = pop_known_options(options, _DRAFT_OPTION_DEFAULTS, "draft_vibe_concept_spec")
    if not isinstance(topic, str) or not topic.strip():
        raise DataRefusal("Topic must be a non-empty string.")
    cleaned_topic = topic.strip()
    norm_method = str(method or "sft").strip().lower()
    if norm_method not in _VALID_VIBE_METHODS:
        raise DataRefusal(
            (
                f"Unsupported concept method {method!r}; expected one of "
                f"{', '.join(_VALID_VIBE_METHODS)}."
            )
        )
    if target_rows < 1:
        raise DataRefusal(f"target_rows must be >= 1, got {target_rows!r}")
    if heldout_rows < 0:
        raise DataRefusal(f"heldout_rows must be >= 0, got {heldout_rows!r}")

    guidance = _extract_chat_guidance(opts["chat_history"])
    examples_block = _format_examples_block(opts["examples"])
    parts = [cleaned_topic]
    if guidance:
        parts.append("Refinements: " + " | ".join(guidance[-4:]))
    if examples_block:
        parts.append("Seed examples:\n" + examples_block)
    base_concept = "\n".join(parts)
    base_sys = (
        f"You are a focused specialist assistant trained for: {cleaned_topic}. "
        "Be accurate, grounded, and consistent with the requested format."
    )
    base_axes = _default_axes_for_vibe(cleaned_topic, norm_method, guidance)

    if opts["assistant_provider"] is not None or opts["complete_fn"] is not None:
        concept_text, sys_prompt, axes = _try_llm_refine(
            topic=cleaned_topic,
            method=norm_method,
            base_concept=base_concept,
            base_system_prompt=base_sys,
            base_axes=base_axes,
            assistant_provider=opts["assistant_provider"],
            complete_fn=opts["complete_fn"],
        )
    else:
        concept_text = base_concept
        sys_prompt = base_sys
        axes = base_axes

    from actuator.recipes.data import ConceptDataSpec

    spec = ConceptDataSpec.model_validate(
        {
            "name": _slugify(name) if name and name.strip() else _slugify(cleaned_topic),
            "concept": concept_text,
            "method": norm_method,
            "provider": provider.strip(),
            "count": int(target_rows),
            "heldout_count": int(heldout_rows),
            "seed": int(seed),
            "system_prompt": sys_prompt,
            "axes": [ax.model_dump(mode="python") for ax in axes],
            "columns": (),
            "verifier": opts["verifier"],
            "mask_pii": bool(opts["mask_pii"]),
        }
    )
    plan = plan_concept_dataset(spec)
    spec_dict = spec.model_dump(mode="json", exclude_none=True)
    if not spec_dict.get("columns"):
        spec_dict.pop("columns", None)
    return {
        "schema": CORPUS_SCHEMA,
        "kind": "vibe_draft",
        "name": spec.name,
        "topic": cleaned_topic,
        "method": spec.method,
        "spec": spec_dict,
        "yaml": yaml.safe_dump(spec_dict, sort_keys=False, allow_unicode=True),
        "plan": plan,
    }


def _is_connector_source(source: str) -> bool:
    cleaned = source.strip().lower()
    return cleaned in CONNECTORS or any(
        cleaned.startswith((f"{n}://", f"{n}+http://", f"{n}+https://")) for n in CONNECTORS
    )


def _normalize_local_trace_record(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a local trace row into the intermediate connector record schema."""
    if "state" in raw and "expected_output" in raw:
        return dict(raw)
    messages: list[dict[str, Any]] = []
    if isinstance(raw.get("messages"), list):
        messages = coerce_messages(raw["messages"], default_role="user")
    elif "inputs" in raw or "outputs" in raw:
        inp = raw.get("inputs")
        messages = coerce_messages(
            inp.get("messages", inp) if isinstance(inp, Mapping) else inp, default_role="user"
        )
        messages += coerce_messages(raw.get("outputs"), default_role="assistant")
    elif "input" in raw or "output" in raw:
        messages = coerce_messages(raw.get("input"), default_role="user")
        messages += coerce_messages(raw.get("output"), default_role="assistant")
    elif "$ai_input" in raw or isinstance(raw.get("properties"), Mapping):
        props = raw["properties"] if isinstance(raw.get("properties"), Mapping) else raw
        messages = coerce_messages(props.get("$ai_input"), default_role="user")
        messages += coerce_messages(
            props.get("$ai_output_choices") or props.get("$ai_output"), default_role="assistant"
        )
    elif isinstance(raw.get("request"), Mapping):
        messages = coerce_messages(raw["request"].get("messages"), default_role="user")
        resp = raw.get("response")
        if isinstance(resp, Mapping):
            messages += coerce_messages(
                resp.get("choices") or resp.get("content"), default_role="assistant"
            )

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
    ts = raw.get("timestamp") or raw.get("created") or raw.get("start_time")
    if ts:
        out["timestamp"] = ts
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
    limit: int | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Pull traces from a connector or local file, shape to canonical JSONL, and write SHA-256 ``corpus.json``."""
    opts = pop_known_options(options, _PULL_OPTION_DEFAULTS, "pull_trace_corpus")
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
            credentials=opts["credentials"],
            allow_loopback=opts["allow_loopback"],
            allow_private_lan=opts["allow_private_lan"],
            allow_insecure_http=opts["allow_insecure_http"],
            allow_env_credentials_on_custom_host=opts["allow_env_credentials_on_custom_host"],
            env=opts["env"],
        )
        res = connector.pull(filters=trace_filters, shape=shape, limit=limit)
        raw_records = res.records
        source_label = res.source
        total_fetched = res.total_fetched
        filtered_out = res.filtered_out
        truncated = bool(res.truncated)
        notes.extend(res.notes)
    else:
        local_path = Path(source).expanduser()
        if not local_path.exists():
            raise DataRefusal(
                f"{source!r}: not a known trace connector ({', '.join(list_connectors())}) "
                "and local file/directory does not exist."
            )
        connector_name = "file"
        source_label = f"file:{local_path.name}"
        from actuator.data.traces import (
            is_sitrep_stream,
            load_trace_records,
            reconstruct_sitrep_sessions,
        )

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
        redact_pii=opts["redact_pii"],
        strip_reasoning_blobs=opts["strip_reasoning_blobs"],
    )
    if not shaped_rows:
        raise DataRefusal(
            f"{source_label}: 0 usable {shape!r} rows produced from {total_fetched} fetched trace(s) "
            f"(filtered_out={filtered_out}, skipped_unusable={shape_stats['skipped_unusable']}); "
            "no corpus files were written."
        )

    out_path = Path(out_dir).expanduser()
    rows_file = out_path / "train.jsonl"
    manifest_file = out_path / "corpus.json"
    write_jsonl_safe(rows_file, shaped_rows)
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
                "sha256": sha256_file(rows_file),
                "bytes": rows_file.stat().st_size,
                "rows": len(shaped_rows),
            }
        },
        "notes": notes,
    }
    write_json_safe(manifest_file, manifest, indent=2, sort_keys=True)
    return {
        **manifest,
        "out_dir": str(out_path),
        "manifest_path": str(manifest_file),
        "rows_path": str(rows_file),
    }


def estimate_tokens(text: str) -> int:
    """Zero-weight character-based token estimate (~4 characters per token)."""
    return max(1, math.ceil(len(text) / 4.0)) if text else 0


def _truncate_preview(text: str, max_chars: int) -> str:
    compact = " ".join(text.split())
    return (
        compact if len(compact) <= max_chars else compact[: max(0, max_chars - 3)].rstrip() + "..."
    )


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
    return (
        json.dumps(dict(value), ensure_ascii=False, sort_keys=True)
        if isinstance(value, Mapping)
        else str(value)
    )


def extract_row_spans(
    row: Mapping[str, Any], *, index: int = 0, max_chars: int = 160
) -> dict[str, Any]:
    """Split one dataset row into ``context`` vs ``train`` spans with zero model weights."""
    ctx_parts: list[str] = []
    trn_parts: list[str] = []
    if isinstance(row.get("messages"), list):
        for turn in row["messages"]:
            if isinstance(turn, Mapping):
                text = _flatten_content(turn.get("content"))
                if text:
                    role = str(turn.get("role") or "user").strip().lower()
                    (trn_parts if role == "assistant" else ctx_parts).append(
                        text if role == "assistant" else f"{role}: {text}"
                    )
    elif "chosen" in row and "rejected" in row:
        if row.get("prompt") is not None:
            ctx_parts.append(_flatten_content(row["prompt"]))
        ct = _flatten_content(row.get("chosen"))
        if ct:
            trn_parts.append(f"[chosen] {ct}")
        rt = _flatten_content(row.get("rejected"))
        if rt:
            trn_parts.append(f"[rejected] {rt}")
    elif "prompt" in row or "instruction" in row:
        pval = row["prompt"] if "prompt" in row else row["instruction"]
        if pval is not None:
            ctx_parts.append(_flatten_content(pval))
        if row.get("input"):
            ctx_parts.append(_flatten_content(row["input"]))
        for key in ("completion", "output", "response", "answer"):
            if row.get(key) is not None:
                trn_parts.append(_flatten_content(row[key]))
                break
    elif "state" in row and "expected_output" in row:
        ctx_parts.append(_flatten_content(row["state"]))
        trn_parts.append(_flatten_content(row["expected_output"]))
    else:
        trn_parts.append(_flatten_content(row.get("text") if "text" in row else row))

    ctx_text = "\n".join(p for p in ctx_parts if p)
    trn_text = "\n".join(p for p in trn_parts if p)
    ctx_tok = estimate_tokens(ctx_text)
    trn_tok = estimate_tokens(trn_text)
    total_tok = ctx_tok + trn_tok
    ratio = (trn_tok / total_tok) if total_tok > 0 else 0.0
    return {
        "index": index,
        "estimated_tokens": total_tok,
        "context_tokens": ctx_tok,
        "train_tokens": trn_tok,
        "trained_ratio": round(ratio, 4),
        "trained_pct": round(ratio * 100.0, 1),
        "context_preview": _truncate_preview(ctx_text, max_chars),
        "train_preview": _truncate_preview(trn_text, max_chars),
    }


def preview_rows(
    rows: Sequence[Mapping[str, Any]], *, limit: int = 5, max_chars: int = 160
) -> list[dict[str, Any]]:
    """Build zero-weight previews for up to ``limit`` rows."""
    if isinstance(limit, bool) or limit < 0:
        raise DataRefusal(f"preview limit must be >= 0, got {limit!r}")
    return [
        extract_row_spans(row, index=i, max_chars=max_chars)
        for i, row in enumerate(rows[:limit])
        if isinstance(row, Mapping)
    ]


def format_row_previews(previews: Sequence[Mapping[str, Any]]) -> list[str]:
    """Render concise single-row summary lines for CLI preview output."""
    return [
        f"  row {int(it.get('index', 0)) + 1}: ~{int(it.get('estimated_tokens', 0))} est. tokens "
        f"({float(it.get('trained_pct', 0.0)):.1f}% trained) | "
        f"context: {json.dumps(str(it.get('context_preview') or ''), ensure_ascii=False)} | "
        f"train: {json.dumps(str(it.get('train_preview') or ''), ensure_ascii=False)}"
        for it in previews
    ]


def _load_preview_rows_from_file(path: Path, limit: int) -> list[dict[str, Any]]:
    if limit <= 0 or not path.is_file():
        return []
    loaded: list[Mapping[str, Any]] = []
    for line in iter_jsonl_file_lines(path):
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, Mapping):
            loaded.append(obj)
            if len(loaded) >= limit:
                break
    return preview_rows(loaded, limit=limit)


def _verify_manifest_entry(
    corpus_dir: Path, label: str, raw_rel: str, expected_sha: str, mismatches: list[str]
) -> tuple[dict[str, Any], int, int]:
    raw_p = Path(raw_rel)
    candidate = (raw_p if raw_p.is_absolute() else (corpus_dir / raw_p)).resolve()
    try:
        candidate.relative_to(corpus_dir)
    except ValueError:
        mismatches.append(f"{label}: path escapes corpus directory")
        return {"ok": False, "error": "path_escape"}, 0, 0
    if not candidate.is_file():
        mismatches.append(f"{label}: missing file {raw_rel}")
        return {"ok": False, "error": "missing"}, 0, 0

    actual_sha = sha256_file(candidate)
    actual_bytes = candidate.stat().st_size
    sha_ok = bool(expected_sha) and actual_sha == expected_sha
    if not sha_ok:
        mismatches.append(
            f"{label}: SHA-256 mismatch (expected {expected_sha[:12]}..., got {actual_sha[:12]}...)"
        )

    actual_rows: int | None = None
    decode_error: str | None = None
    if candidate.suffix.lower() in (".jsonl", ".ndjson"):
        try:
            actual_rows = sum(1 for _ in iter_jsonl_lines(candidate.read_text(encoding="utf-8")))
        except UnicodeDecodeError as exc:
            decode_error = f"corrupt UTF-8: {exc}"
            mismatches.append(f"{label}: {decode_error}")

    entry: dict[str, Any] = {
        "ok": sha_ok and decode_error is None,
        "path": str(candidate),
        "sha256": actual_sha,
        "expected_sha256": expected_sha,
        "bytes": actual_bytes,
    }
    if actual_rows is not None:
        entry["rows"] = actual_rows
    if decode_error is not None:
        entry["error"] = "corrupt_utf8"
    return entry, 1, (actual_rows or 0)


def inspect_corpus(path: str | Path, *, verify: bool = True, preview: int = 0) -> dict[str, Any]:
    """Inspect a corpus directory or ``corpus.json`` manifest and verify all SHA-256 digests."""
    if isinstance(preview, bool) or preview < 0:
        raise DataRefusal(f"preview must be >= 0, got {preview!r}")
    target = Path(path).expanduser()
    if target.is_dir():
        manifest_path = (
            target / "corpus.json"
            if (target / "corpus.json").is_file()
            else target / "manifest.json"
        )
        if not manifest_path.is_file():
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
    has_top_sha = isinstance(top_sha256, Mapping)
    if not isinstance(files_meta, Mapping) or not files_meta:
        raise DataRefusal(f"{manifest_path}: corpus manifest has no 'files' entries to verify.")

    verified_files: dict[str, dict[str, Any]] = {}
    mismatches: list[str] = []
    total_rows = files_verified = 0
    covered_sha_keys: set[str] = set()

    for rel_key, info in files_meta.items():
        key_str = str(rel_key)
        if isinstance(info, Mapping):
            entry, n_ver, n_rows = _verify_manifest_entry(
                corpus_dir,
                key_str,
                str(info.get("path") or key_str),
                str(info.get("sha256") or ""),
                mismatches,
            )
            verified_files[key_str], files_verified, total_rows = (
                entry,
                files_verified + n_ver,
                total_rows + n_rows,
            )
        elif isinstance(info, str) and has_top_sha:
            assert isinstance(top_sha256, Mapping)
            raw_p = Path(info)
            cand = (raw_p if raw_p.is_absolute() else (corpus_dir / raw_p)).resolve()
            try:
                cand.relative_to(corpus_dir)
            except ValueError:
                mismatches.append(f"{key_str}: path escapes corpus directory")
                verified_files[key_str] = {"ok": False, "error": "path_escape"}
                continue
            sha_key = next((k for k in (cand.name, key_str, info) if k in top_sha256), None)
            if sha_key is None and key_str == "manifest" and cand == manifest_resolved:
                continue
            expected_sha = str(top_sha256.get(sha_key) or "") if sha_key is not None else ""
            if sha_key is not None:
                covered_sha_keys.add(sha_key)
            entry, n_ver, n_rows = _verify_manifest_entry(
                corpus_dir, key_str, info, expected_sha, mismatches
            )
            verified_files[key_str], files_verified, total_rows = (
                entry,
                files_verified + n_ver,
                total_rows + n_rows,
            )
        else:
            mismatches.append(f"{key_str}: unexpected non-mapping file entry in manifest")
            verified_files[key_str] = {"ok": False, "error": "invalid_entry"}

    if has_top_sha:
        assert isinstance(top_sha256, Mapping)
        for sha_name, sha_hex in top_sha256.items():
            s_key = str(sha_name)
            if s_key not in covered_sha_keys and s_key not in verified_files:
                entry, n_ver, n_rows = _verify_manifest_entry(
                    corpus_dir, s_key, s_key, str(sha_hex or ""), mismatches
                )
                verified_files[s_key], files_verified, total_rows = (
                    entry,
                    files_verified + n_ver,
                    total_rows + n_rows,
                )

    integrity_ok = len(mismatches) == 0 and files_verified > 0
    if verify and mismatches:
        raise DataRefusal(
            f"{manifest_path}: corpus integrity verification failed: {'; '.join(mismatches)}",
            code="refused",
        )
    if files_verified == 0:
        raise DataRefusal(f"{manifest_path}: corpus manifest verified 0 files.", code="refused")

    row_count = manifest.get("row_count")
    if row_count is None:
        counts = manifest.get("counts")
        row_count = (
            counts["total"]
            if (isinstance(counts, Mapping) and isinstance(counts.get("total"), int))
            else total_rows
        )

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
        candidates = [
            verified_files.get("train.jsonl"),
            verified_files.get("train"),
            *verified_files.values(),
        ]
        target_p = next(
            (
                Path(str(e["path"]))
                for e in candidates
                if isinstance(e, Mapping)
                and e.get("ok")
                and e.get("path")
                and Path(str(e["path"])).suffix.lower() in (".jsonl", ".ndjson")
            ),
            None,
        )
        report["preview"] = (
            _load_preview_rows_from_file(target_p, preview) if target_p is not None else []
        )
    return report

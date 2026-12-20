"""Trace importers, secret redaction, ACL enforcement, and SFT export.

Pure Python standard library plus Actuator's pre-write secret redactor and
ACL-scope contract (zero heavy ML imports). Normalizes agent trajectories from
eight sources into frozen :class:`CapturedTrace` records:

1. ``proxy_sqlite`` — SQLite capture database (``sessions`` + ``turns`` tables)
2. ``proxy_jsonl`` — JSONL exported by Actuator's capture proxy
3. ``atif`` — ATIF JSON / JSONL (``schema_version`` + ``steps``)
4. ``sitrep`` — SITREP JSONL trajectories
5. ``claude_code`` — Claude Code session JSONL
6. ``codex`` — Codex rollout JSONL (``session_meta`` / ``response_item`` / ``event_msg``)
7. ``opencode`` — OpenCode exported session JSON
8. ``pi_hermes`` — Pi and Hermes session JSONL
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.proxy.redact import RedactionStats, redact_object, redact_text
from actuator.recipes.stages import intersect_acl_scopes, validate_acl_scope

__all__ = [
    "SUPPORTED_TRACE_FORMATS",
    "CapturedTrace",
    "ExportSummary",
    "ToolCallRecord",
    "TraceTurn",
    "detect_trace_format",
    "export_trace_sft_jsonl",
    "is_tool_error_turn",
    "load_traces",
    "sanitize_trace",
]

TraceFormat = Literal[
    "auto",
    "proxy_sqlite",
    "proxy_jsonl",
    "atif",
    "sitrep",
    "claude_code",
    "codex",
    "opencode",
    "pi_hermes",
    "otel",
]

SUPPORTED_TRACE_FORMATS: tuple[str, ...] = (
    "auto",
    "proxy_sqlite",
    "proxy_jsonl",
    "atif",
    "sitrep",
    "claude_code",
    "codex",
    "opencode",
    "pi_hermes",
    "otel",
)

_SQLITE_MAGIC = b"SQLite format 3\x00"
_TRACE_FILE_SUFFIXES = frozenset({".jsonl", ".json", ".db", ".sqlite", ".sqlite3"})

_EXIT_CODE_RE = re.compile(
    r"(?:exit[_\s-]*code|exited with(?: status| code)?|return[_\s-]*code)\s*[:=]\s*(-?\d+)",
    re.IGNORECASE,
)
_TOOL_ERROR_TEXT_RE = re.compile(
    r"(?:Traceback \(most recent call last\):|"
    r"\b(?:AssertionError|SyntaxError|IndentationError|ModuleNotFoundError|ImportError|"
    r"FileNotFoundError|PermissionError|CalledProcessError|TimeoutError|RuntimeError|"
    r"TypeError|ValueError|KeyError|NameError|AttributeError|OSError)\b|"
    r"\bcommand not found\b|\bpermission denied\b|\bno such file or directory\b|"
    r"\bnon-zero exit\b|\bfatal:\s|\berror:\s)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ToolCallRecord:
    """Single normalized tool invocation emitted by an assistant turn."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = ""
    output: str | None = None
    exit_code: int | None = None
    is_error: bool = False

    def to_chat_tool_call(self, fallback_index: int = 0) -> dict[str, Any]:
        """Serialize into TRL/OpenAI chat-template ``tool_calls`` entry shape."""
        call_id = self.call_id or f"call_{fallback_index}"
        return {
            "id": call_id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": dict(self.arguments),
            },
        }

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "arguments": dict(self.arguments),
        }
        if self.call_id:
            out["call_id"] = self.call_id
        if self.output is not None:
            out["output"] = self.output
        if self.exit_code is not None:
            out["exit_code"] = self.exit_code
        if self.is_error:
            out["is_error"] = True
        return out


@dataclass(frozen=True)
class TraceTurn:
    """Single normalized turn inside a captured agent trajectory."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: tuple[ToolCallRecord, ...] = ()
    tool_call_id: str = ""
    tool_name: str = ""
    exit_code: int | None = None
    is_error: bool = False
    token_ids: tuple[int, ...] = ()
    logprobs: tuple[float, ...] = ()
    prompt_token_ids: tuple[int, ...] = ()
    reasoning: str = ""
    redacted_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_chat_message(self, *, include_tool_calls: bool = True) -> dict[str, Any]:
        """Convert to a TRL/MLX-compatible chat message dictionary."""
        msg: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.role == "assistant" and include_tool_calls and self.tool_calls:
            msg["tool_calls"] = [
                tc.to_chat_tool_call(idx) for idx, tc in enumerate(self.tool_calls)
            ]
        elif self.role == "tool":
            if self.tool_call_id:
                msg["tool_call_id"] = self.tool_call_id
            if self.tool_name:
                msg["name"] = self.tool_name
        return msg

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
        }
        if self.tool_calls:
            out["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_call_id:
            out["tool_call_id"] = self.tool_call_id
        if self.tool_name:
            out["tool_name"] = self.tool_name
        if self.exit_code is not None:
            out["exit_code"] = self.exit_code
        if self.is_error:
            out["is_error"] = True
        if self.token_ids:
            out["token_ids"] = list(self.token_ids)
        if self.logprobs:
            out["logprobs"] = list(self.logprobs)
        if self.prompt_token_ids:
            out["prompt_token_ids"] = list(self.prompt_token_ids)
        if self.reasoning:
            out["reasoning"] = self.reasoning
        if self.redacted_count:
            out["redacted_count"] = self.redacted_count
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out


@dataclass(frozen=True)
class CapturedTrace:
    """Normalized, secret-redacted, ACL-tagged agent trajectory."""

    trace_id: str
    source_format: str
    harness: str = ""
    model: str = ""
    task_id: str = ""
    passed: bool | None = None
    reward: float | None = None
    acl_scope: str = "org"
    weight_eligible: bool = False
    turns: tuple[TraceTurn, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validated = validate_acl_scope(self.acl_scope)
        object.__setattr__(self, "acl_scope", validated)

    def to_messages(self, *, include_tool_calls: bool = True) -> list[dict[str, Any]]:
        """Render turns as TRL/MLX chat messages."""
        return [t.to_chat_message(include_tool_calls=include_tool_calls) for t in self.turns]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "source_format": self.source_format,
            "harness": self.harness,
            "model": self.model,
            "task_id": self.task_id,
            "passed": self.passed,
            "reward": self.reward,
            "acl_scope": self.acl_scope,
            "weight_eligible": self.weight_eligible,
            "turns": [t.to_dict() for t in self.turns],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ExportSummary:
    """Audit summary emitted by :func:`export_trace_sft_jsonl`."""

    out_path: Path
    total_input: int
    exported_count: int
    skipped_failed: int
    skipped_no_assistant: int
    effective_acl_scope: str
    source_formats: tuple[str, ...]
    redactions_total: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "out_path": str(self.out_path),
            "total_input": self.total_input,
            "exported_count": self.exported_count,
            "skipped_failed": self.skipped_failed,
            "skipped_no_assistant": self.skipped_no_assistant,
            "effective_acl_scope": self.effective_acl_scope,
            "source_formats": list(self.source_formats),
            "redactions_total": self.redactions_total,
            "sha256": self.sha256,
        }


def is_tool_error_turn(turn: TraceTurn) -> bool:
    """Return True when ``turn`` represents a failed tool call or non-zero tool result."""
    if turn.is_error:
        return True
    if turn.exit_code is not None and turn.exit_code != 0:
        return True
    if any(tc.is_error or (tc.exit_code is not None and tc.exit_code != 0) for tc in turn.tool_calls):
        return True
    if turn.role != "tool":
        return False
    inferred_exit = _infer_exit_code(turn.content)
    if inferred_exit is not None and inferred_exit != 0:
        return True
    return bool(_TOOL_ERROR_TEXT_RE.search(turn.content))


# ---------------------------------------------------------------------------
# Internal Normalization & Secret Redaction Helpers
# ---------------------------------------------------------------------------


def _infer_exit_code(text: str) -> int | None:
    if not text:
        return None
    match = _EXIT_CODE_RE.search(text)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _parse_json_if_str(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return None
    if stripped[0] not in ("{", "["):
        return value
    try:
        return json.loads(stripped)
    except ValueError:
        return value


def _normalize_arguments(raw: Any) -> dict[str, Any]:
    parsed = _parse_json_if_str(raw)
    if isinstance(parsed, Mapping):
        return dict(parsed)
    if parsed is None or parsed == "":
        return {}
    return {"raw": parsed}


def _normalize_role(raw: Any) -> Literal["system", "user", "assistant", "tool"]:
    text = str(raw or "").strip().lower()
    if text in ("system", "developer"):
        return "system"
    if text in ("user", "human"):
        return "user"
    if text in ("assistant", "agent", "model", "gpt"):
        return "assistant"
    if text in ("tool", "toolresult", "tool_result", "observation", "function"):
        return "tool"
    return "user"


def _as_optional_bool(raw: Any) -> bool | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    return None


def _as_optional_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _as_optional_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _as_int_tuple(raw: Any) -> tuple[int, ...]:
    parsed = _parse_json_if_str(raw)
    if not isinstance(parsed, Sequence) or isinstance(parsed, (str, bytes)):
        return ()
    out: list[int] = []
    for item in parsed:
        if isinstance(item, bool):
            continue
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            return ()
    return tuple(out)


def _as_float_tuple(raw: Any) -> tuple[float, ...]:
    parsed = _parse_json_if_str(raw)
    if not isinstance(parsed, Sequence) or isinstance(parsed, (str, bytes)):
        return ()
    out: list[float] = []
    for item in parsed:
        if isinstance(item, bool):
            continue
        try:
            out.append(float(item))
        except (TypeError, ValueError):
            return ()
    return tuple(out)


def _extract_content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        if "text" in content:
            return str(content.get("text") or "")
        if "content" in content:
            return _extract_content_text(content.get("content"))
        return json.dumps(content, ensure_ascii=False, sort_keys=True)
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                btype = str(item.get("type") or "").lower()
                if btype in ("text", "input_text", "output_text", "summary_text"):
                    parts.append(str(item.get("text") or ""))
                elif btype == "tool_result":
                    parts.append(_extract_content_text(item.get("content")))
        return "\n".join(p for p in parts if p)
    return str(content)


def _resolve_acl_scope(recorded: Any, default_acl_scope: str) -> str:
    """Validate and resolve ACL scope without silently widening a recorded scope."""
    if recorded is not None and str(recorded).strip():
        try:
            return validate_acl_scope(str(recorded))
        except ValueError as exc:
            raise ActuatorRefusal(str(exc), code="refused") from None
    try:
        return validate_acl_scope(default_acl_scope)
    except ValueError as exc:
        raise ActuatorRefusal(str(exc), code="refused") from None


def _resolve_weight_eligible(recorded: Any, default_weight_eligible: bool) -> bool:
    """Never silently override an explicitly recorded ``weight_eligible=False`` tag to ``True``."""
    parsed = _as_optional_bool(recorded)
    if parsed is False:
        return False
    if parsed is True:
        return True
    return bool(default_weight_eligible)


def _merge_acl_scopes(
    recorded_scopes: Sequence[Any],
    default_acl_scope: str,
    *,
    context: str,
) -> str:
    """Validate and intersect all recorded ACL scopes without widening; refuse disjoint mixes."""
    valid_scopes: list[str] = []
    for raw in recorded_scopes:
        if raw is None or not str(raw).strip():
            continue
        try:
            valid_scopes.append(validate_acl_scope(str(raw)))
        except ValueError as exc:
            raise ActuatorRefusal(str(exc), code="refused") from None
    if not valid_scopes:
        return _resolve_acl_scope(None, default_acl_scope)
    merged = intersect_acl_scopes(valid_scopes)
    if merged is None:
        distinct = sorted(set(valid_scopes))
        raise ActuatorRefusal(
            f"Refusing to load {context} with incompatible ACL scopes ({', '.join(distinct)}). "
            "Keep tenant and group scopes strictly separated.",
            code="refused",
            facts={"acl_scopes": distinct, "context": context},
        )
    return merged


def _merge_weight_eligible(
    recorded_flags: Sequence[Any],
    default_weight_eligible: bool,
) -> bool:
    """AND all explicit weight_eligible flags so any recorded False always wins over True."""
    parsed = [
        val
        for raw in recorded_flags
        if (val := _as_optional_bool(raw)) is not None
    ]
    if not parsed:
        return bool(default_weight_eligible)
    return all(parsed)


def sanitize_trace(trace: CapturedTrace) -> tuple[CapturedTrace, RedactionStats]:
    """Redact all secrets across ``trace`` and drop token IDs/logprobs on redacted turns.

    If redaction hits a turn (``stats.total > 0``), ``token_ids``, ``logprobs``,
    and ``prompt_token_ids`` are dropped on that turn so detokenizing IDs can
    never reconstruct a redacted secret. Any subsequent turn in the same trace
    also drops ``prompt_token_ids`` because prompts carry earlier turns.
    """
    total_stats = RedactionStats()
    meta_stats = RedactionStats()
    clean_meta = redact_object(dict(trace.metadata), meta_stats)
    if not isinstance(clean_meta, dict):
        clean_meta = {}
    total_stats.merge(meta_stats)

    clean_trace_id = redact_text(trace.trace_id, total_stats)
    clean_harness = redact_text(trace.harness, total_stats)
    clean_model = redact_text(trace.model, total_stats)
    clean_task_id = redact_text(trace.task_id, total_stats)

    prior_redacted = meta_stats.total > 0
    clean_turns: list[TraceTurn] = []
    for turn in trace.turns:
        turn_stats = RedactionStats()
        clean_content = redact_text(turn.content, turn_stats)
        clean_reasoning = redact_text(turn.reasoning, turn_stats)
        clean_tool_name = redact_text(turn.tool_name, turn_stats)
        clean_turn_meta = redact_object(dict(turn.metadata), turn_stats)
        if not isinstance(clean_turn_meta, dict):
            clean_turn_meta = {}

        clean_calls: list[ToolCallRecord] = []
        for tc in turn.tool_calls:
            tc_name = redact_text(tc.name, turn_stats)
            tc_args_raw = redact_object(dict(tc.arguments), turn_stats)
            tc_args = tc_args_raw if isinstance(tc_args_raw, dict) else {"raw": tc_args_raw}
            tc_out = redact_text(tc.output, turn_stats) if tc.output is not None else None
            clean_calls.append(
                ToolCallRecord(
                    name=tc_name,
                    arguments=tc_args,
                    call_id=tc.call_id,
                    output=tc_out,
                    exit_code=tc.exit_code,
                    is_error=tc.is_error,
                )
            )

        if turn_stats.total > 0 or turn.redacted_count > 0:
            token_ids: tuple[int, ...] = ()
            logprobs: tuple[float, ...] = ()
            prompt_token_ids: tuple[int, ...] = ()
            prior_redacted = True
        else:
            token_ids = turn.token_ids
            logprobs = turn.logprobs
            prompt_token_ids = () if prior_redacted else turn.prompt_token_ids

        total_stats.merge(turn_stats)
        clean_turns.append(
            TraceTurn(
                role=turn.role,
                content=clean_content,
                tool_calls=tuple(clean_calls),
                tool_call_id=turn.tool_call_id,
                tool_name=clean_tool_name,
                exit_code=turn.exit_code,
                is_error=turn.is_error,
                token_ids=token_ids,
                logprobs=logprobs,
                prompt_token_ids=prompt_token_ids,
                reasoning=clean_reasoning,
                redacted_count=turn.redacted_count + turn_stats.total,
                metadata=clean_turn_meta,
            )
        )

    if total_stats.total > 0:
        clean_meta["redaction_stats"] = total_stats.to_dict()

    sanitized = CapturedTrace(
        trace_id=clean_trace_id,
        source_format=trace.source_format,
        harness=clean_harness,
        model=clean_model,
        task_id=clean_task_id,
        passed=trace.passed,
        reward=trace.reward,
        acl_scope=trace.acl_scope,
        weight_eligible=trace.weight_eligible,
        turns=tuple(clean_turns),
        metadata=clean_meta,
    )
    return sanitized, total_stats


# ---------------------------------------------------------------------------
# Format Auto-Detection
# ---------------------------------------------------------------------------


def _is_sqlite_file(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(len(_SQLITE_MAGIC)) == _SQLITE_MAGIC
    except OSError:
        return False


def _read_json_records(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """Read a JSON object/array or JSONL file, returning ``(records, is_jsonl)``."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ActuatorRefusal(f"{path}: cannot read trace file as UTF-8: {exc}", code="refused") from None
    stripped = text.strip()
    if not stripped:
        return [], path.suffix.lower() == ".jsonl"
    if path.suffix.lower() == ".json" or stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return [parsed], False
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)], False
        except ValueError:
            pass
    from actuator.data.jsonl import iter_jsonl_lines_numbered

    records: list[dict[str, Any]] = []
    for line_no, raw_line in iter_jsonl_lines_numbered(text):
        line = raw_line.strip()
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise ActuatorRefusal(
                f"{path}: line {line_no} is not valid JSON: {exc}",
                code="refused",
            ) from None
        if isinstance(obj, dict):
            records.append(obj)
    return records, True


def detect_trace_format(path: Path | str) -> str:
    """Detect which supported trace format ``path`` holds."""
    target = Path(path)
    if not target.exists():
        raise ActuatorRefusal(f"Trace path does not exist: {target}", code="refused")
    if target.is_dir():
        raise ActuatorRefusal(
            f"detect_trace_format expects a file, not directory {target}",
            code="refused",
        )
    if _is_sqlite_file(target):
        return "proxy_sqlite"

    records, _is_jsonl = _read_json_records(target)
    if not records:
        raise ActuatorRefusal(f"{target}: trace file contains no JSON records.", code="refused")
    return _detect_format_from_records(records, target)


def _detect_format_from_records(records: Sequence[Mapping[str, Any]], path: Path) -> str:
    sample = records[:25]
    first = sample[0]

    # 1. ATIF JSON / JSONL: schema_version starting with ATIF or steps with source/step_id.
    if any(
        str(rec.get("schema_version") or "").upper().startswith("ATIF")
        or (
            isinstance(rec.get("steps"), list)
            and rec["steps"]
            and isinstance(rec["steps"][0], Mapping)
            and "source" in rec["steps"][0]
        )
        for rec in sample
    ):
        return "atif"

    # 2. OpenCode exported session JSON: info dict + messages list with info/parts.
    if any(
        isinstance(rec.get("info"), Mapping)
        and isinstance(rec.get("messages"), list)
        and (
            not rec["messages"]
            or (
                isinstance(rec["messages"][0], Mapping)
                and ("parts" in rec["messages"][0] or "info" in rec["messages"][0])
            )
        )
        for rec in sample
    ):
        return "opencode"

    # 3. Codex rollout JSONL: session_meta / response_item / event_msg / turn_context.
    codex_types = {
        "session_meta",
        "response_item",
        "event_msg",
        "turn_context",
        "function_call",
        "function_call_output",
        "custom_tool_call",
        "custom_tool_call_output",
    }
    if any(str(rec.get("type") or "") in codex_types for rec in sample):
        return "codex"

    # 4. Pi session JSONL: type=="session" with version or type=="model_change" or message.role=="toolResult".
    if any(
        str(rec.get("type") or "") in ("session", "model_change", "compaction")
        or (
            str(rec.get("type") or "") == "message"
            and isinstance(rec.get("message"), Mapping)
        )
        for rec in sample
    ):
        return "pi_hermes"

    # 5. Claude Code session JSONL: sessionId / parentUuid or type in (user, assistant) with message dict.
    if any(
        (
            str(rec.get("type") or "") in ("user", "assistant", "system", "summary", "progress")
            and (
                "sessionId" in rec
                or "parentUuid" in rec
                or (
                    isinstance(rec.get("message"), Mapping)
                    and "role" in rec["message"]
                )
            )
        )
        for rec in sample
    ):
        return "claude_code"

    # 6. SITREP JSONL trajectories.
    if any(
        str(rec.get("format") or "").lower() == "sitrep"
        or str(rec.get("schema") or "").lower().startswith("sitrep")
        or "sitrep_version" in rec
        or (
            "trajectory_id" in rec
            and any(k in rec for k in ("events", "trajectory", "turns", "messages"))
        )
        for rec in sample
    ):
        return "sitrep"

    # 6b. OpenTelemetry (OTLP / GenAI semantic conventions) & OpenInference spans.
    if any(_is_otel_record(rec) for rec in sample):
        return "otel"

    # 7. Actuator capture proxy JSONL (explicit markers first).
    if any(
        str(rec.get("schema") or "").lower().startswith("actuator.proxy")
        or str(rec.get("source") or "").lower() in ("actuator_proxy", "actuator-proxy", "proxy")
        or "proxy_version" in rec
        or ("turn_id" in rec and "assistant_text" in rec and "session_id" in rec)
        for rec in sample
    ):
        return "proxy_jsonl"

    # 8. Hermes / Pi session JSONL with explicit harness or event type.
    if any(
        str(rec.get("harness") or rec.get("agent") or "").lower() in ("pi", "hermes")
        or str(rec.get("type") or "") in ("session_start", "turn")
        for rec in sample
    ):
        return "pi_hermes"

    # 9. Actuator capture proxy JSONL (structural session/request/response shape).
    if any(
        ("session_id" in rec or "trace_id" in rec)
        and any(
            k in rec
            for k in (
                "request",
                "response",
                "request_json",
                "response_json",
                "turns",
                "acl_scope",
                "weight_eligible",
            )
        )
        for rec in sample
    ):
        return "proxy_jsonl"

    # 10. Generic role-content session JSONL (Hermes / Pi chat logs).
    if any("role" in rec and ("content" in rec or "tool_calls" in rec) for rec in sample):
        return "pi_hermes"

    keys = ", ".join(sorted(str(k) for k in first)[:10])
    raise ActuatorRefusal(
        f"{path}: unable to detect trace format from keys [{keys}]. "
        f"Pass an explicit format from {', '.join(SUPPORTED_TRACE_FORMATS[1:])}.",
        code="refused",
    )


# ---------------------------------------------------------------------------
# Format-Specific Parsers (All 8 Formats)
# ---------------------------------------------------------------------------


def _parse_openai_tool_calls(raw_calls: Any) -> list[ToolCallRecord]:
    parsed = _parse_json_if_str(raw_calls)
    if not isinstance(parsed, Sequence) or isinstance(parsed, (str, bytes)):
        return []
    out: list[ToolCallRecord] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, Mapping):
            continue
        fn = item.get("function") if isinstance(item.get("function"), Mapping) else item
        name = str(fn.get("name") or item.get("function_name") or "").strip()
        if not name:
            continue
        call_id = str(item.get("id") or item.get("tool_call_id") or item.get("call_id") or f"call_{idx}")
        args = _normalize_arguments(fn.get("arguments", item.get("input", {})))
        out.append(
            ToolCallRecord(
                name=name,
                arguments=args,
                call_id=call_id,
                output=str(item["output"]) if item.get("output") is not None else None,
                exit_code=_as_optional_int(item.get("exit_code")),
                is_error=bool(item.get("is_error", False)),
            )
        )
    return out


def _turns_from_message_dicts(
    raw_messages: Sequence[Mapping[str, Any]],
) -> list[TraceTurn]:
    turns: list[TraceTurn] = []
    call_name_by_id: dict[str, str] = {}
    for msg in raw_messages:
        if not isinstance(msg, Mapping):
            continue
        role = _normalize_role(msg.get("role"))
        content_raw = msg.get("content")
        reasoning = str(msg.get("reasoning") or msg.get("reasoning_content") or "")
        tool_calls = _parse_openai_tool_calls(msg.get("tool_calls"))

        # Handle Anthropic-style content block lists inside user/assistant messages.
        if isinstance(content_raw, list):
            text_parts: list[str] = []
            tool_result_blocks: list[Mapping[str, Any]] = []
            for block in content_raw:
                if isinstance(block, str):
                    text_parts.append(block)
                    continue
                if not isinstance(block, Mapping):
                    continue
                btype = str(block.get("type") or "").lower()
                if btype in ("text", "input_text", "output_text"):
                    text_parts.append(str(block.get("text") or ""))
                elif btype in ("thinking", "reasoning"):
                    part = str(block.get("thinking") or block.get("text") or "")
                    if part:
                        reasoning = f"{reasoning}\n{part}".strip() if reasoning else part
                elif btype in ("tool_use", "toolcall", "tool_call"):
                    name = str(block.get("name") or "").strip()
                    if name:
                        cid = str(block.get("id") or f"call_{len(tool_calls)}")
                        args = _normalize_arguments(block.get("input", block.get("arguments", {})))
                        tool_calls.append(ToolCallRecord(name=name, arguments=args, call_id=cid))
                elif btype == "tool_result":
                    tool_result_blocks.append(block)
            if tool_result_blocks:
                for block in tool_result_blocks:
                    cid = str(block.get("tool_use_id") or block.get("tool_call_id") or "")
                    tr_text = _extract_content_text(block.get("content"))
                    tr_exit = _as_optional_int(block.get("exit_code"))
                    if tr_exit is None:
                        tr_exit = _infer_exit_code(tr_text)
                    tr_err = bool(block.get("is_error", False)) or (
                        tr_exit is not None and tr_exit != 0
                    )
                    turns.append(
                        TraceTurn(
                            role="tool",
                            content=tr_text,
                            tool_call_id=cid,
                            tool_name=str(block.get("name") or call_name_by_id.get(cid, "")),
                            exit_code=tr_exit,
                            is_error=tr_err,
                        )
                    )
                if not any(p.strip() for p in text_parts):
                    continue
            content_text = "\n".join(p for p in text_parts if p)
        else:
            content_text = _extract_content_text(content_raw)

        for tc in tool_calls:
            if tc.call_id:
                call_name_by_id[tc.call_id] = tc.name

        cid = str(msg.get("tool_call_id") or msg.get("call_id") or msg.get("toolCallId") or "")
        tname = str(msg.get("tool_name") or msg.get("name") or msg.get("toolName") or "")
        if role == "tool" and not tname and cid:
            tname = call_name_by_id.get(cid, "")
        exit_code = _as_optional_int(msg.get("exit_code"))
        if role == "tool" and exit_code is None:
            exit_code = _infer_exit_code(content_text)
        is_err = bool(msg.get("is_error", msg.get("isError", False))) or (
            exit_code is not None and exit_code != 0
        )

        msg_redacted_count = (
            _as_optional_int(msg.get("raw_redacted_count"))
            or _as_optional_int(msg.get("redacted_count"))
            or 0
        )
        msg_truncated = bool(_as_optional_bool(msg.get("truncated")))
        drop_msg_tokens = msg_redacted_count > 0 or msg_truncated

        turns.append(
            TraceTurn(
                role=role,
                content=content_text,
                tool_calls=tuple(tool_calls),
                tool_call_id=cid,
                tool_name=tname,
                exit_code=exit_code,
                is_error=is_err,
                token_ids=(
                    ()
                    if drop_msg_tokens
                    else _as_int_tuple(
                        msg.get("token_ids")
                        or msg.get("output_token_ids")
                        or msg.get("completion_token_ids")
                    )
                ),
                logprobs=(
                    ()
                    if drop_msg_tokens
                    else _as_float_tuple(msg.get("logprobs") or msg.get("output_logprobs"))
                ),
                prompt_token_ids=(
                    () if drop_msg_tokens else _as_int_tuple(msg.get("prompt_token_ids"))
                ),
                reasoning=reasoning,
                redacted_count=msg_redacted_count,
                metadata=dict(msg["metadata"]) if isinstance(msg.get("metadata"), Mapping) else {},
            )
        )
    return turns


def _extract_request_messages(req_obj: Mapping[str, Any]) -> list[TraceTurn]:
    raw_msgs: list[dict[str, Any]] = []
    system_val = req_obj.get("system")
    if isinstance(system_val, str) and system_val.strip():
        raw_msgs.append({"role": "system", "content": system_val})
    elif isinstance(system_val, list):
        sys_text = _extract_content_text(system_val)
        if sys_text.strip():
            raw_msgs.append({"role": "system", "content": sys_text})
    messages = req_obj.get("messages")
    if isinstance(messages, list):
        raw_msgs.extend(m for m in messages if isinstance(m, Mapping))
    elif isinstance(req_obj.get("input"), list):
        for item in req_obj["input"]:
            if isinstance(item, Mapping) and "role" in item:
                raw_msgs.append(dict(item))
    elif isinstance(req_obj.get("input"), str):
        raw_msgs.append({"role": "user", "content": req_obj["input"]})
    return _turns_from_message_dicts(raw_msgs)


def _extract_response_turn(
    resp_obj: Mapping[str, Any],
    *,
    token_ids: tuple[int, ...] = (),
    logprobs: tuple[float, ...] = (),
    prompt_token_ids: tuple[int, ...] = (),
    drop_tokens: bool = False,
    redacted_count: int = 0,
) -> TraceTurn | None:
    # OpenAI Chat Completions format
    choices = resp_obj.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        choice = choices[0]
        msg = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
        if drop_tokens:
            tok_ids: tuple[int, ...] = ()
            p_ids: tuple[int, ...] = ()
            lps: tuple[float, ...] = ()
        else:
            tok_ids = token_ids or _as_int_tuple(
                choice.get("token_ids")
                or resp_obj.get("token_ids")
                or resp_obj.get("output_token_ids")
            )
            p_ids = prompt_token_ids or _as_int_tuple(
                resp_obj.get("prompt_token_ids") or choice.get("prompt_token_ids")
            )
            lps = (
                logprobs
                or _extract_openai_logprobs(choice.get("logprobs"))
                or _as_float_tuple(resp_obj.get("logprobs"))
            )
        parsed = _turns_from_message_dicts([{"role": "assistant", **dict(msg)}])
        if parsed:
            base = parsed[0]
            return TraceTurn(
                role="assistant",
                content=base.content,
                tool_calls=base.tool_calls,
                reasoning=base.reasoning,
                token_ids=tok_ids,
                logprobs=lps,
                prompt_token_ids=p_ids,
                redacted_count=max(base.redacted_count, redacted_count),
                metadata=base.metadata,
            )
    # Anthropic Messages API format
    if resp_obj.get("role") == "assistant" or isinstance(resp_obj.get("content"), list):
        parsed = _turns_from_message_dicts(
            [{"role": "assistant", "content": resp_obj.get("content", "")}]
        )
        if parsed:
            base = parsed[0]
            return TraceTurn(
                role="assistant",
                content=base.content,
                tool_calls=base.tool_calls,
                reasoning=base.reasoning,
                token_ids=() if drop_tokens else (token_ids or _as_int_tuple(resp_obj.get("token_ids"))),
                logprobs=() if drop_tokens else (logprobs or _as_float_tuple(resp_obj.get("logprobs"))),
                prompt_token_ids=(
                    ()
                    if drop_tokens
                    else (prompt_token_ids or _as_int_tuple(resp_obj.get("prompt_token_ids")))
                ),
                redacted_count=max(base.redacted_count, redacted_count),
            )
    return None


def _extract_openai_logprobs(raw: Any) -> tuple[float, ...]:
    if isinstance(raw, Mapping):
        content = raw.get("content")
        if isinstance(content, list):
            vals: list[float] = []
            for entry in content:
                if isinstance(entry, Mapping) and entry.get("logprob") is not None:
                    val = _as_optional_float(entry.get("logprob"))
                    if val is not None:
                        vals.append(val)
            return tuple(vals)
    return _as_float_tuple(raw)


def _merge_proxy_roundtrip_turns(
    roundtrips: Sequence[tuple[list[TraceTurn], TraceTurn | None]],
) -> list[TraceTurn]:
    """Reconstruct one ordered turn list from sequential HTTP proxy request/response pairs."""
    merged: list[TraceTurn] = []

    def _turn_key(t: TraceTurn) -> tuple[str, str, tuple[str, ...]]:
        return (t.role, t.content, tuple(tc.name for tc in t.tool_calls))

    for req_turns, resp_turn in roundtrips:
        if not merged:
            merged.extend(req_turns)
        else:
            # Advance past the prefix already captured in merged.
            existing_keys = [_turn_key(t) for t in merged]
            req_keys = [_turn_key(t) for t in req_turns]
            match_len = 0
            limit = min(len(existing_keys), len(req_keys))
            while match_len < limit and existing_keys[match_len] == req_keys[match_len]:
                match_len += 1
            merged.extend(req_turns[match_len:])
        if resp_turn is not None:
            merged.append(resp_turn)
    return merged


def _parse_proxy_sqlite(
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[CapturedTrace]:
    try:
        conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    except sqlite3.Error:
        conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            str(row[0])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "sessions" not in tables or "turns" not in tables:
            raise ActuatorRefusal(
                f"{path}: SQLite database is missing required 'sessions' and 'turns' tables "
                f"(found: {sorted(tables)}).",
                code="refused",
            )
        session_cols = {
            str(row[1]) for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
        }
        turn_cols = {str(row[1]) for row in conn.execute("PRAGMA table_info(turns)").fetchall()}

        session_id_col = next(
            (c for c in ("session_id", "id", "trace_id") if c in session_cols),
            None,
        )
        turn_fk_col = next(
            (c for c in ("session_id", "trace_id") if c in turn_cols),
            None,
        )
        if not session_id_col or not turn_fk_col:
            raise ActuatorRefusal(
                f"{path}: cannot link 'sessions' and 'turns' tables (missing session_id column).",
                code="refused",
            )
        turn_order_col = next(
            (c for c in ("turn_idx", "turn_index", "seq", "step_idx", "id") if c in turn_cols),
            "rowid",
        )

        sessions = conn.execute(f"SELECT * FROM sessions ORDER BY {session_id_col}").fetchall()
        traces: list[CapturedTrace] = []
        for srow in sessions:
            sdict = dict(srow)
            sid = str(sdict.get(session_id_col) or "")
            trows = conn.execute(
                f"SELECT * FROM turns WHERE {turn_fk_col} = ? ORDER BY {turn_order_col}",
                (sid,),
            ).fetchall()

            turns: list[TraceTurn] = []
            roundtrips: list[tuple[list[TraceTurn], TraceTurn | None]] = []
            raw_msgs: list[dict[str, Any]] = []
            acl_scopes: list[Any] = [sdict.get("acl_scope")]
            elig_flags: list[Any] = [sdict.get("weight_eligible")]
            turn_task_id = ""
            turn_passed: bool | None = None
            turn_reward: float | None = None
            for trow in trows:
                td = dict(trow)
                acl_scopes.append(td.get("acl_scope"))
                elig_flags.append(td.get("weight_eligible"))
                raw_redacted_count = (
                    _as_optional_int(td.get("raw_redacted_count"))
                    or _as_optional_int(td.get("redacted_count"))
                    or 0
                )
                turn_truncated = bool(_as_optional_bool(td.get("truncated")))
                drop_tokens = raw_redacted_count > 0 or turn_truncated

                tmeta_raw = _parse_json_if_str(td.get("metadata_json") or td.get("metadata"))
                tmeta_dict = dict(tmeta_raw) if isinstance(tmeta_raw, Mapping) else {}
                if not turn_task_id and tmeta_dict.get("task_id"):
                    turn_task_id = str(tmeta_dict["task_id"])
                if tmeta_dict.get("passed") is not None:
                    turn_passed = _as_optional_bool(tmeta_dict.get("passed"))
                if tmeta_dict.get("reward") is not None:
                    turn_reward = _as_optional_float(tmeta_dict.get("reward"))
                if td.get("role") is not None:
                    msg_dict: dict[str, Any] = {
                        "role": td.get("role"),
                        "content": td.get("content") or "",
                        "tool_calls": td.get("tool_calls_json") or td.get("tool_calls"),
                        "tool_call_id": td.get("tool_call_id") or "",
                        "tool_name": td.get("tool_name") or td.get("name") or "",
                        "exit_code": td.get("exit_code"),
                        "is_error": td.get("is_error"),
                        "token_ids": (
                            None
                            if drop_tokens
                            else (
                                td.get("token_ids_json")
                                or td.get("token_ids")
                                or td.get("output_token_ids_json")
                                or td.get("output_token_ids")
                                or td.get("completion_token_ids_json")
                            )
                        ),
                        "logprobs": (
                            None
                            if drop_tokens
                            else (
                                td.get("logprobs_json")
                                or td.get("output_logprobs_json")
                                or td.get("logprobs")
                            )
                        ),
                        "prompt_token_ids": (
                            None
                            if drop_tokens
                            else (td.get("prompt_token_ids_json") or td.get("prompt_token_ids"))
                        ),
                        "reasoning": td.get("reasoning") or td.get("reasoning_text") or "",
                        "raw_redacted_count": raw_redacted_count,
                        "truncated": turn_truncated,
                    }
                    if tmeta_dict:
                        msg_dict["metadata"] = tmeta_dict
                    raw_msgs.append(msg_dict)
                elif (
                    td.get("messages_json") is not None
                    or td.get("assistant_text") is not None
                    or td.get("tool_calls_json") is not None
                ):
                    raw_req_msgs = _parse_json_if_str(td.get("messages_json"))
                    req_turns = (
                        _turns_from_message_dicts(raw_req_msgs)
                        if isinstance(raw_req_msgs, Sequence)
                        and not isinstance(raw_req_msgs, (str, bytes))
                        else []
                    )
                    asst_text = str(td.get("assistant_text") or "")
                    asst_reasoning = str(td.get("reasoning_text") or td.get("reasoning") or "")
                    asst_tcs = _parse_openai_tool_calls(td.get("tool_calls_json"))
                    if drop_tokens:
                        tok_ids: tuple[int, ...] = ()
                        p_ids: tuple[int, ...] = ()
                        lps: tuple[float, ...] = ()
                    else:
                        tok_ids = _as_int_tuple(
                            td.get("completion_token_ids_json")
                            or td.get("token_ids_json")
                            or td.get("output_token_ids_json")
                            or td.get("token_ids")
                            or td.get("output_token_ids")
                        )
                        p_ids = _as_int_tuple(
                            td.get("prompt_token_ids_json") or td.get("prompt_token_ids")
                        )
                        lps = _as_float_tuple(
                            td.get("logprobs_json")
                            or td.get("output_logprobs_json")
                            or td.get("logprobs")
                        )
                    resp_turn: TraceTurn | None = None
                    if asst_text or asst_tcs or asst_reasoning or tok_ids:
                        resp_turn = TraceTurn(
                            role="assistant",
                            content=asst_text,
                            tool_calls=tuple(asst_tcs),
                            token_ids=tok_ids,
                            logprobs=lps,
                            prompt_token_ids=p_ids,
                            reasoning=asst_reasoning,
                            redacted_count=raw_redacted_count,
                            metadata=tmeta_dict,
                        )
                    elif raw_redacted_count > 0 and req_turns:
                        last_req = req_turns[-1]
                        req_turns[-1] = TraceTurn(
                            role=last_req.role,
                            content=last_req.content,
                            tool_calls=last_req.tool_calls,
                            tool_call_id=last_req.tool_call_id,
                            tool_name=last_req.tool_name,
                            exit_code=last_req.exit_code,
                            is_error=last_req.is_error,
                            token_ids=(),
                            logprobs=(),
                            prompt_token_ids=(),
                            reasoning=last_req.reasoning,
                            redacted_count=max(last_req.redacted_count, raw_redacted_count),
                            metadata=last_req.metadata,
                        )
                    roundtrips.append((req_turns, resp_turn))
                elif any(
                    td.get(k) is not None
                    for k in (
                        "request_json",
                        "request_body_json",
                        "request_body",
                        "request",
                        "response_json",
                        "response_body_json",
                        "response_body",
                        "response",
                    )
                ):
                    req_raw = _parse_json_if_str(
                        td.get("request_json")
                        or td.get("request_body_json")
                        or td.get("request_body")
                        or td.get("request")
                    )
                    resp_raw = _parse_json_if_str(
                        td.get("response_json")
                        or td.get("response_body_json")
                        or td.get("response_body")
                        or td.get("response")
                    )
                    if drop_tokens:
                        tok_ids = ()
                        p_ids = ()
                        lps = ()
                    else:
                        tok_ids = _as_int_tuple(
                            td.get("completion_token_ids_json")
                            or td.get("token_ids_json")
                            or td.get("output_token_ids_json")
                            or td.get("token_ids")
                            or td.get("output_token_ids")
                        )
                        p_ids = _as_int_tuple(
                            td.get("prompt_token_ids_json") or td.get("prompt_token_ids")
                        )
                        lps = _as_float_tuple(
                            td.get("logprobs_json")
                            or td.get("output_logprobs_json")
                            or td.get("logprobs")
                        )
                    req_turns = _extract_request_messages(req_raw) if isinstance(req_raw, Mapping) else []
                    resp_turn = (
                        _extract_response_turn(
                            resp_raw,
                            token_ids=tok_ids,
                            logprobs=lps,
                            prompt_token_ids=p_ids,
                            drop_tokens=drop_tokens,
                            redacted_count=raw_redacted_count,
                        )
                        if isinstance(resp_raw, Mapping)
                        else None
                    )
                    if resp_turn is None and raw_redacted_count > 0 and req_turns:
                        last_req = req_turns[-1]
                        req_turns[-1] = TraceTurn(
                            role=last_req.role,
                            content=last_req.content,
                            tool_calls=last_req.tool_calls,
                            tool_call_id=last_req.tool_call_id,
                            tool_name=last_req.tool_name,
                            exit_code=last_req.exit_code,
                            is_error=last_req.is_error,
                            token_ids=(),
                            logprobs=(),
                            prompt_token_ids=(),
                            reasoning=last_req.reasoning,
                            redacted_count=max(last_req.redacted_count, raw_redacted_count),
                            metadata=last_req.metadata,
                        )
                    roundtrips.append((req_turns, resp_turn))
            if roundtrips:
                turns.extend(_merge_proxy_roundtrip_turns(roundtrips))
            if raw_msgs:
                turns.extend(_turns_from_message_dicts(raw_msgs))

            meta_raw = _parse_json_if_str(sdict.get("metadata_json") or sdict.get("metadata"))
            meta = dict(meta_raw) if isinstance(meta_raw, Mapping) else {}
            acl = _merge_acl_scopes(
                acl_scopes,
                default_acl_scope,
                context=f"{path} (session {sid or len(traces)})",
            )
            eligible = _merge_weight_eligible(elig_flags, default_weight_eligible)
            resolved_task_id = str(
                sdict.get("task_id") or sdict.get("task") or meta.get("task_id") or turn_task_id or ""
            )
            resolved_passed = _as_optional_bool(sdict.get("passed"))
            if resolved_passed is None:
                resolved_passed = _as_optional_bool(meta.get("passed"))
            if resolved_passed is None:
                resolved_passed = turn_passed
            resolved_reward = _as_optional_float(sdict.get("reward"))
            if resolved_reward is None:
                resolved_reward = _as_optional_float(meta.get("reward"))
            if resolved_reward is None:
                resolved_reward = turn_reward
            trace = CapturedTrace(
                trace_id=sid or f"{path.stem}_{len(traces)}",
                source_format="proxy_sqlite",
                harness=str(sdict.get("harness") or sdict.get("agent") or sdict.get("client") or ""),
                model=str(sdict.get("model") or sdict.get("model_name") or ""),
                task_id=resolved_task_id,
                passed=resolved_passed,
                reward=resolved_reward,
                acl_scope=acl,
                weight_eligible=eligible,
                turns=tuple(turns),
                metadata=meta,
            )
            clean, _ = sanitize_trace(trace)
            traces.append(clean)
        return traces
    finally:
        conn.close()


def _parse_proxy_jsonl(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[CapturedTrace]:
    traces: list[CapturedTrace] = []
    grouped_roundtrips: dict[str, list[Mapping[str, Any]]] = {}
    group_order: list[str] = []

    for idx, rec in enumerate(records):
        is_proxy_turn_export = isinstance(rec.get("messages"), list) and any(
            k in rec for k in ("assistant_text", "turn_id", "completion_token_ids")
        )
        if not is_proxy_turn_export and (
            isinstance(rec.get("turns"), list) or isinstance(rec.get("messages"), list)
        ):
            raw_turns = rec.get("turns") if isinstance(rec.get("turns"), list) else rec.get("messages")
            turns = _turns_from_message_dicts(raw_turns or [])
            rec_acl_scopes: list[Any] = [rec.get("acl_scope")]
            rec_elig_flags: list[Any] = [rec.get("weight_eligible")]
            for item_msg in raw_turns or ():
                if isinstance(item_msg, Mapping):
                    rec_acl_scopes.append(item_msg.get("acl_scope"))
                    rec_elig_flags.append(item_msg.get("weight_eligible"))
            trace_id = str(
                rec.get("trace_id") or rec.get("session_id") or rec.get("id") or f"{path.stem}_{idx}"
            )
            acl = _merge_acl_scopes(
                rec_acl_scopes,
                default_acl_scope,
                context=f"{path} (trace {trace_id})",
            )
            eligible = _merge_weight_eligible(rec_elig_flags, default_weight_eligible)
            meta = dict(rec["metadata"]) if isinstance(rec.get("metadata"), Mapping) else {}
            trace = CapturedTrace(
                trace_id=trace_id,
                source_format="proxy_jsonl",
                harness=str(rec.get("harness") or rec.get("agent") or ""),
                model=str(rec.get("model") or rec.get("model_name") or ""),
                task_id=str(rec.get("task_id") or rec.get("task") or ""),
                passed=_as_optional_bool(rec.get("passed")),
                reward=_as_optional_float(rec.get("reward")),
                acl_scope=acl,
                weight_eligible=eligible,
                turns=tuple(turns),
                metadata=meta,
            )
            clean, _ = sanitize_trace(trace)
            traces.append(clean)
        else:
            sid = str(rec.get("session_id") or rec.get("trace_id") or path.stem)
            if sid not in grouped_roundtrips:
                grouped_roundtrips[sid] = []
                group_order.append(sid)
            grouped_roundtrips[sid].append(rec)

    for sid in group_order:
        items = grouped_roundtrips[sid]
        first = items[0]
        roundtrips: list[tuple[list[TraceTurn], TraceTurn | None]] = []
        direct_msgs: list[Mapping[str, Any]] = []
        acl_scopes: list[Any] = []
        elig_flags: list[Any] = []
        harness = ""
        model = ""
        task_id = ""
        passed: bool | None = None
        reward: float | None = None
        meta: dict[str, Any] = {}
        for item in items:
            acl_scopes.append(item.get("acl_scope"))
            elig_flags.append(item.get("weight_eligible"))
            if isinstance(item.get("messages"), list):
                for m in item["messages"]:
                    if isinstance(m, Mapping):
                        acl_scopes.append(m.get("acl_scope"))
                        elig_flags.append(m.get("weight_eligible"))
            harness = harness or str(item.get("harness") or item.get("agent") or "")
            model = model or str(item.get("model") or item.get("model_name") or "")
            task_id = task_id or str(item.get("task_id") or item.get("task") or "")
            if item.get("passed") is not None:
                passed = _as_optional_bool(item.get("passed"))
            if item.get("reward") is not None:
                reward = _as_optional_float(item.get("reward"))
            if isinstance(item.get("metadata"), Mapping):
                meta.update(item["metadata"])

            item_redacted_count = (
                _as_optional_int(item.get("raw_redacted_count"))
                or _as_optional_int(item.get("redacted_count"))
                or 0
            )
            item_truncated = bool(_as_optional_bool(item.get("truncated")))
            item_drop_tokens = item_redacted_count > 0 or item_truncated

            req_raw = _parse_json_if_str(item.get("request") or item.get("request_json"))
            resp_raw = _parse_json_if_str(item.get("response") or item.get("response_json"))
            if isinstance(item.get("messages"), list) and any(
                k in item for k in ("assistant_text", "turn_id", "completion_token_ids")
            ):
                req_turns = _turns_from_message_dicts(item["messages"])
                asst_text = str(item.get("assistant_text") or "")
                asst_reasoning = str(item.get("reasoning_text") or item.get("reasoning") or "")
                asst_tcs = _parse_openai_tool_calls(item.get("tool_calls"))
                if item_drop_tokens:
                    tok_ids: tuple[int, ...] = ()
                    p_ids: tuple[int, ...] = ()
                    lps: tuple[float, ...] = ()
                else:
                    tok_ids = _as_int_tuple(
                        item.get("completion_token_ids")
                        or item.get("token_ids")
                        or item.get("output_token_ids")
                    )
                    p_ids = _as_int_tuple(item.get("prompt_token_ids"))
                    lps = _as_float_tuple(item.get("logprobs"))
                resp_turn: TraceTurn | None = None
                if asst_text or asst_tcs or asst_reasoning or tok_ids:
                    resp_turn = TraceTurn(
                        role="assistant",
                        content=asst_text,
                        tool_calls=tuple(asst_tcs),
                        token_ids=tok_ids,
                        logprobs=lps,
                        prompt_token_ids=p_ids,
                        reasoning=asst_reasoning,
                        redacted_count=item_redacted_count,
                    )
                roundtrips.append((req_turns, resp_turn))
            elif isinstance(req_raw, Mapping) or isinstance(resp_raw, Mapping):
                req_turns = _extract_request_messages(req_raw) if isinstance(req_raw, Mapping) else []
                resp_turn = (
                    _extract_response_turn(
                        resp_raw,
                        token_ids=(
                            ()
                            if item_drop_tokens
                            else _as_int_tuple(
                                item.get("completion_token_ids")
                                or item.get("token_ids")
                                or item.get("output_token_ids")
                            )
                        ),
                        logprobs=() if item_drop_tokens else _as_float_tuple(item.get("logprobs")),
                        prompt_token_ids=(
                            () if item_drop_tokens else _as_int_tuple(item.get("prompt_token_ids"))
                        ),
                        drop_tokens=item_drop_tokens,
                        redacted_count=item_redacted_count,
                    )
                    if isinstance(resp_raw, Mapping)
                    else None
                )
                roundtrips.append((req_turns, resp_turn))
            elif "role" in item:
                direct_msgs.append(item)
        turns = (
            _merge_proxy_roundtrip_turns(roundtrips)
            if roundtrips
            else _turns_from_message_dicts(direct_msgs)
        )
        trace = CapturedTrace(
            trace_id=sid or str(first.get("id") or path.stem),
            source_format="proxy_jsonl",
            harness=harness,
            model=model,
            task_id=task_id,
            passed=passed,
            reward=reward,
            acl_scope=_merge_acl_scopes(
                acl_scopes,
                default_acl_scope,
                context=f"{path} (session {sid})",
            ),
            weight_eligible=_merge_weight_eligible(elig_flags, default_weight_eligible),
            turns=tuple(turns),
            metadata=meta,
        )
        clean, _ = sanitize_trace(trace)
        traces.append(clean)
    return traces


def _parse_atif(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[CapturedTrace]:
    traces: list[CapturedTrace] = []
    for idx, rec in enumerate(records):
        steps = rec.get("steps")
        if not isinstance(steps, list):
            continue
        agent = rec.get("agent") if isinstance(rec.get("agent"), Mapping) else {}
        extra = rec.get("extra") if isinstance(rec.get("extra"), Mapping) else {}
        meta = dict(rec["metadata"]) if isinstance(rec.get("metadata"), Mapping) else {}
        if rec.get("schema_version"):
            meta["schema_version"] = str(rec["schema_version"])
        if extra:
            meta["extra"] = dict(extra)

        agent_extra = agent.get("extra") if isinstance(agent.get("extra"), Mapping) else {}
        acl_scopes: list[Any] = [
            rec.get("acl_scope"),
            extra.get("acl_scope"),
            agent_extra.get("acl_scope"),
        ]
        elig_flags: list[Any] = [
            rec.get("weight_eligible"),
            extra.get("weight_eligible"),
            agent_extra.get("weight_eligible"),
        ]
        turns: list[TraceTurn] = []
        call_name_by_id: dict[str, str] = {}
        for step in steps:
            if not isinstance(step, Mapping):
                continue
            step_extra = step.get("extra") if isinstance(step.get("extra"), Mapping) else {}
            acl_scopes.append(step.get("acl_scope"))
            acl_scopes.append(step_extra.get("acl_scope"))
            elig_flags.append(step.get("weight_eligible"))
            elig_flags.append(step_extra.get("weight_eligible"))
            step_redacted = (
                _as_optional_int(step_extra.get("raw_redacted_count"))
                or _as_optional_int(step.get("raw_redacted_count"))
                or 0
            )
            step_truncated = bool(
                _as_optional_bool(step_extra.get("truncated"))
                or _as_optional_bool(step.get("truncated"))
            )
            step_drop_tokens = step_redacted > 0 or step_truncated

            source = str(step.get("source") or "").strip().lower()
            role = _normalize_role(source)
            msg_text = _extract_content_text(step.get("message"))
            reasoning = str(step.get("reasoning_content") or step.get("reasoning") or "")
            metrics = step.get("metrics") if isinstance(step.get("metrics"), Mapping) else {}

            tcalls: list[ToolCallRecord] = []
            for tc_idx, raw_tc in enumerate(step.get("tool_calls") or ()):
                if not isinstance(raw_tc, Mapping):
                    continue
                name = str(raw_tc.get("function_name") or raw_tc.get("name") or "").strip()
                if not name:
                    continue
                cid = str(raw_tc.get("tool_call_id") or raw_tc.get("id") or f"call_{tc_idx}")
                args = _normalize_arguments(raw_tc.get("arguments", {}))
                call_name_by_id[cid] = name
                tcalls.append(ToolCallRecord(name=name, arguments=args, call_id=cid))

            if step_drop_tokens:
                tok_ids: tuple[int, ...] = ()
                p_ids: tuple[int, ...] = ()
                lps: tuple[float, ...] = ()
            else:
                tok_ids = _as_int_tuple(
                    metrics.get("completion_token_ids")
                    or metrics.get("output_token_ids")
                    or step.get("token_ids")
                )
                p_ids = _as_int_tuple(metrics.get("prompt_token_ids") or step.get("prompt_token_ids"))
                lps = _as_float_tuple(metrics.get("logprobs") or step.get("logprobs"))

            turns.append(
                TraceTurn(
                    role=role,
                    content=msg_text,
                    tool_calls=tuple(tcalls),
                    token_ids=tok_ids,
                    logprobs=lps,
                    prompt_token_ids=p_ids,
                    reasoning=reasoning,
                    redacted_count=step_redacted,
                )
            )

            obs = step.get("observation")
            if isinstance(obs, Mapping) and isinstance(obs.get("results"), list):
                for obs_res in obs["results"]:
                    if not isinstance(obs_res, Mapping):
                        continue
                    cid = str(obs_res.get("source_call_id") or obs_res.get("tool_call_id") or "")
                    obs_text = _extract_content_text(obs_res.get("content"))
                    obs_exit = _as_optional_int(obs_res.get("exit_code"))
                    if obs_exit is None:
                        obs_exit = _infer_exit_code(obs_text)
                    obs_err = bool(obs_res.get("is_error", False)) or (
                        obs_exit is not None and obs_exit != 0
                    )
                    turns.append(
                        TraceTurn(
                            role="tool",
                            content=obs_text,
                            tool_call_id=cid,
                            tool_name=str(obs_res.get("tool_name") or call_name_by_id.get(cid, "")),
                            exit_code=obs_exit,
                            is_error=obs_err,
                        )
                    )

        final_metrics = (
            rec.get("final_metrics") if isinstance(rec.get("final_metrics"), Mapping) else {}
        )
        reward = _as_optional_float(
            rec.get("reward", final_metrics.get("reward", extra.get("reward")))
        )
        passed = _as_optional_bool(
            rec.get("passed", final_metrics.get("passed", extra.get("passed")))
        )
        if passed is None and reward is not None:
            passed = reward > 0.0
        trace_id = str(
            rec.get("session_id")
            or rec.get("trajectory_id")
            or rec.get("trace_id")
            or f"{path.stem}_{idx}"
        )
        acl = _merge_acl_scopes(
            acl_scopes,
            default_acl_scope,
            context=f"{path} (trace {trace_id})",
        )
        eligible = _merge_weight_eligible(elig_flags, default_weight_eligible)
        trace = CapturedTrace(
            trace_id=trace_id,
            source_format="atif",
            harness=str(agent.get("name") or rec.get("harness") or ""),
            model=str(agent.get("model_name") or rec.get("model") or ""),
            task_id=str(rec.get("task_id") or extra.get("task_id") or meta.get("task_id") or ""),
            passed=passed,
            reward=reward,
            acl_scope=acl,
            weight_eligible=eligible,
            turns=tuple(turns),
            metadata=meta,
        )
        clean, _ = sanitize_trace(trace)
        traces.append(clean)
    return traces


def _parse_sitrep(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[CapturedTrace]:
    traces: list[CapturedTrace] = []
    for idx, rec in enumerate(records):
        raw_seq = (
            rec.get("turns")
            if isinstance(rec.get("turns"), list)
            else rec.get("messages")
            if isinstance(rec.get("messages"), list)
            else rec.get("trajectory")
            if isinstance(rec.get("trajectory"), list)
            else rec.get("events")
            if isinstance(rec.get("events"), list)
            else []
        )
        turns = _turns_from_message_dicts(raw_seq)
        reward = _as_optional_float(rec.get("reward", rec.get("score")))
        passed = _as_optional_bool(
            rec.get("passed", rec.get("success", rec.get("resolved")))
        )
        if passed is None and reward is not None:
            passed = reward > 0.0
        meta = dict(rec["metadata"]) if isinstance(rec.get("metadata"), Mapping) else {}
        if rec.get("sitrep_version") is not None:
            meta["sitrep_version"] = str(rec["sitrep_version"])
        trace = CapturedTrace(
            trace_id=str(
                rec.get("trajectory_id") or rec.get("trace_id") or rec.get("id") or f"{path.stem}_{idx}"
            ),
            source_format="sitrep",
            harness=str(rec.get("harness") or rec.get("agent") or ""),
            model=str(rec.get("model") or rec.get("model_name") or ""),
            task_id=str(rec.get("task_id") or rec.get("task") or ""),
            passed=passed,
            reward=reward,
            acl_scope=_resolve_acl_scope(rec.get("acl_scope"), default_acl_scope),
            weight_eligible=_resolve_weight_eligible(
                rec.get("weight_eligible"),
                default_weight_eligible,
            ),
            turns=tuple(turns),
            metadata=meta,
        )
        clean, _ = sanitize_trace(trace)
        traces.append(clean)
    return traces


def _parse_claude_code(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[CapturedTrace]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    order: list[str] = []
    for rec in records:
        rec_type = str(rec.get("type") or "").strip().lower()
        if rec_type not in ("user", "assistant", "system"):
            continue
        sid = str(rec.get("sessionId") or rec.get("session_id") or path.stem)
        if sid not in grouped:
            grouped[sid] = []
            order.append(sid)
        grouped[sid].append(rec)

    traces: list[CapturedTrace] = []
    for sid in order:
        items = grouped[sid]
        raw_msgs: list[Mapping[str, Any]] = []
        model = ""
        cwd = ""
        task_id = ""
        for item in items:
            msg = item.get("message")
            if isinstance(msg, Mapping):
                if not model and msg.get("model"):
                    model = str(msg["model"])
                raw_msgs.append({"role": msg.get("role") or item.get("type"), **dict(msg)})
            elif "content" in item:
                raw_msgs.append({"role": item.get("type"), "content": item.get("content")})
            if not cwd and item.get("cwd"):
                cwd = str(item["cwd"])
            if not task_id and item.get("task_id"):
                task_id = str(item["task_id"])
        turns = _turns_from_message_dicts(raw_msgs)
        meta: dict[str, Any] = {}
        if cwd:
            meta["cwd"] = cwd
        trace = CapturedTrace(
            trace_id=sid,
            source_format="claude_code",
            harness="claude_code",
            model=model,
            task_id=task_id,
            passed=None,
            reward=None,
            acl_scope=_resolve_acl_scope(None, default_acl_scope),
            weight_eligible=_resolve_weight_eligible(None, default_weight_eligible),
            turns=tuple(turns),
            metadata=meta,
        )
        clean, _ = sanitize_trace(trace)
        traces.append(clean)
    return traces


def _parse_codex_tool_output(raw_output: Any) -> tuple[str, int | None]:
    parsed = _parse_json_if_str(raw_output)
    if isinstance(parsed, Mapping):
        text = str(parsed.get("output") or parsed.get("stdout") or "")
        meta = parsed.get("metadata") if isinstance(parsed.get("metadata"), Mapping) else {}
        exit_code = _as_optional_int(meta.get("exit_code", parsed.get("exit_code")))
        return text, exit_code
    text = _extract_content_text(raw_output)
    return text, _infer_exit_code(text)


def _parse_codex(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[CapturedTrace]:
    session_id = path.stem
    model = ""
    cwd = ""
    task_id = ""
    has_response_items = any(
        str(rec.get("type") or "")
        in ("response_item", "message", "function_call", "function_call_output", "custom_tool_call", "custom_tool_call_output")
        for rec in records
    )

    turns: list[TraceTurn] = []
    call_name_by_id: dict[str, str] = {}
    pending_reasoning: list[str] = []

    def _append_tool_call(name: str, args_raw: Any, call_id: str) -> None:
        nonlocal pending_reasoning
        tc = ToolCallRecord(
            name=name,
            arguments=_normalize_arguments(args_raw),
            call_id=call_id,
        )
        if call_id:
            call_name_by_id[call_id] = name
        if turns and turns[-1].role == "assistant":
            prev = turns[-1]
            reasoning = prev.reasoning
            if pending_reasoning:
                extra = "\n".join(pending_reasoning)
                reasoning = f"{reasoning}\n{extra}".strip() if reasoning else extra
                pending_reasoning = []
            turns[-1] = TraceTurn(
                role="assistant",
                content=prev.content,
                tool_calls=(*prev.tool_calls, tc),
                reasoning=reasoning,
                token_ids=prev.token_ids,
                logprobs=prev.logprobs,
                prompt_token_ids=prev.prompt_token_ids,
                metadata=prev.metadata,
            )
        else:
            reasoning = "\n".join(pending_reasoning)
            pending_reasoning = []
            turns.append(TraceTurn(role="assistant", content="", tool_calls=(tc,), reasoning=reasoning))

    for rec in records:
        rtype = str(rec.get("type") or "").strip().lower()
        payload = rec.get("payload") if isinstance(rec.get("payload"), Mapping) else rec

        if rtype == "session_meta":
            session_id = str(payload.get("id") or session_id)
            model = str(payload.get("model") or model)
            cwd = str(payload.get("cwd") or cwd)
            task_id = str(payload.get("task_id") or task_id)
            continue
        if rtype == "turn_context":
            model = str(payload.get("model") or model)
            cwd = str(payload.get("cwd") or cwd)
            continue

        item_type = str(payload.get("type") or rtype).strip().lower()
        if rtype == "response_item" or item_type in (
            "message",
            "reasoning",
            "function_call",
            "function_call_output",
            "custom_tool_call",
            "custom_tool_call_output",
        ):
            if item_type == "reasoning":
                summary = payload.get("summary")
                if isinstance(summary, list):
                    rtext = _extract_content_text(summary)
                else:
                    rtext = _extract_content_text(payload.get("content") or payload.get("text"))
                if rtext.strip():
                    pending_reasoning.append(rtext.strip())
            elif item_type == "message":
                role = _normalize_role(payload.get("role"))
                text = _extract_content_text(payload.get("content"))
                reasoning = ""
                if role == "assistant" and pending_reasoning:
                    reasoning = "\n".join(pending_reasoning)
                    pending_reasoning = []
                turns.append(TraceTurn(role=role, content=text, reasoning=reasoning))
            elif item_type in ("function_call", "custom_tool_call"):
                name = str(payload.get("name") or "").strip()
                if name:
                    cid = str(payload.get("call_id") or payload.get("id") or f"call_{len(turns)}")
                    args_raw = payload.get("arguments", payload.get("input", {}))
                    _append_tool_call(name, args_raw, cid)
            elif item_type in ("function_call_output", "custom_tool_call_output"):
                cid = str(payload.get("call_id") or payload.get("id") or "")
                out_text, exit_code = _parse_codex_tool_output(payload.get("output"))
                is_err = bool(payload.get("is_error", False)) or (
                    exit_code is not None and exit_code != 0
                )
                turns.append(
                    TraceTurn(
                        role="tool",
                        content=out_text,
                        tool_call_id=cid,
                        tool_name=str(payload.get("name") or call_name_by_id.get(cid, "")),
                        exit_code=exit_code,
                        is_error=is_err,
                    )
                )
            continue

        if rtype == "event_msg" and not has_response_items:
            ev_type = str(payload.get("type") or "").strip().lower()
            if ev_type == "user_message":
                turns.append(
                    TraceTurn(role="user", content=_extract_content_text(payload.get("message")))
                )
            elif ev_type == "agent_message":
                turns.append(
                    TraceTurn(
                        role="assistant",
                        content=_extract_content_text(payload.get("message")),
                    )
                )

    meta: dict[str, Any] = {}
    if cwd:
        meta["cwd"] = cwd
    trace = CapturedTrace(
        trace_id=session_id,
        source_format="codex",
        harness="codex",
        model=model,
        task_id=task_id,
        passed=None,
        reward=None,
        acl_scope=_resolve_acl_scope(None, default_acl_scope),
        weight_eligible=_resolve_weight_eligible(None, default_weight_eligible),
        turns=tuple(turns),
        metadata=meta,
    )
    clean, _ = sanitize_trace(trace)
    return [clean]


def _parse_opencode(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[CapturedTrace]:
    traces: list[CapturedTrace] = []
    for idx, rec in enumerate(records):
        info = rec.get("info") if isinstance(rec.get("info"), Mapping) else {}
        messages = rec.get("messages")
        if not isinstance(messages, list):
            continue
        model = str(info.get("modelID") or info.get("model") or "")
        turns: list[TraceTurn] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            minfo = msg.get("info") if isinstance(msg.get("info"), Mapping) else msg
            role = _normalize_role(minfo.get("role"))
            if not model and minfo.get("modelID"):
                provider = str(minfo.get("providerID") or "").strip()
                mid = str(minfo.get("modelID")).strip()
                model = f"{provider}/{mid}" if provider else mid
            parts = msg.get("parts") if isinstance(msg.get("parts"), list) else []
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            tcalls: list[ToolCallRecord] = []
            tool_result_turns: list[TraceTurn] = []

            if not parts and "content" in msg:
                text_parts.append(_extract_content_text(msg.get("content")))

            for p_idx, part in enumerate(parts):
                if not isinstance(part, Mapping):
                    continue
                ptype = str(part.get("type") or "").strip().lower()
                if ptype == "text":
                    text_parts.append(str(part.get("text") or ""))
                elif ptype in ("reasoning", "thinking"):
                    r = str(part.get("text") or part.get("thinking") or "")
                    if r:
                        reasoning_parts.append(r)
                elif ptype in ("tool", "tool-invocation", "tool_call"):
                    state = part.get("state") if isinstance(part.get("state"), Mapping) else {}
                    tname = str(part.get("tool") or part.get("name") or "").strip()
                    cid = str(part.get("callID") or part.get("id") or f"call_{p_idx}")
                    args = _normalize_arguments(state.get("input", part.get("input", {})))
                    status = str(state.get("status") or "").strip().lower()
                    smeta = state.get("metadata") if isinstance(state.get("metadata"), Mapping) else {}
                    exit_code = _as_optional_int(
                        smeta.get("exit", smeta.get("exit_code", state.get("exit_code")))
                    )
                    output = state.get("output")
                    error_text = state.get("error")
                    tool_text = (
                        str(output)
                        if output is not None and str(output) != ""
                        else str(error_text or "")
                    )
                    if exit_code is None:
                        exit_code = _infer_exit_code(tool_text)
                    is_err = (
                        status == "error"
                        or bool(error_text)
                        or (exit_code is not None and exit_code != 0)
                    )
                    if tname:
                        tcalls.append(
                            ToolCallRecord(
                                name=tname,
                                arguments=args,
                                call_id=cid,
                                output=tool_text if tool_text else None,
                                exit_code=exit_code,
                                is_error=is_err,
                            )
                        )
                    if status in ("completed", "error") or tool_text:
                        tool_result_turns.append(
                            TraceTurn(
                                role="tool",
                                content=tool_text,
                                tool_call_id=cid,
                                tool_name=tname,
                                exit_code=exit_code,
                                is_error=is_err,
                            )
                        )

            turns.append(
                TraceTurn(
                    role=role,
                    content="\n".join(p for p in text_parts if p),
                    tool_calls=tuple(tcalls),
                    reasoning="\n".join(r for r in reasoning_parts if r),
                )
            )
            turns.extend(tool_result_turns)

        meta: dict[str, Any] = {}
        if info.get("directory"):
            meta["cwd"] = str(info["directory"])
        if info.get("title"):
            meta["title"] = str(info["title"])
        trace = CapturedTrace(
            trace_id=str(info.get("id") or rec.get("id") or f"{path.stem}_{idx}"),
            source_format="opencode",
            harness="opencode",
            model=model,
            task_id=str(rec.get("task_id") or info.get("task_id") or ""),
            passed=_as_optional_bool(rec.get("passed")),
            reward=_as_optional_float(rec.get("reward")),
            acl_scope=_resolve_acl_scope(rec.get("acl_scope"), default_acl_scope),
            weight_eligible=_resolve_weight_eligible(
                rec.get("weight_eligible"),
                default_weight_eligible,
            ),
            turns=tuple(turns),
            metadata=meta,
        )
        clean, _ = sanitize_trace(trace)
        traces.append(clean)
    return traces


def _parse_pi_hermes(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[CapturedTrace]:
    session_id = path.stem
    harness = "pi"
    model = ""
    cwd = ""
    task_id = ""
    passed: bool | None = None
    reward: float | None = None
    acl_scopes: list[Any] = []
    elig_flags: list[Any] = []
    raw_msgs: list[Mapping[str, Any]] = []

    for rec in records:
        rtype = str(rec.get("type") or "").strip().lower()
        if rec.get("harness") or rec.get("agent"):
            candidate_h = str(rec.get("harness") or rec.get("agent")).strip().lower()
            if candidate_h in ("pi", "hermes"):
                harness = candidate_h
        acl_scopes.append(rec.get("acl_scope"))
        elig_flags.append(rec.get("weight_eligible"))
        if rec.get("passed") is not None:
            passed = _as_optional_bool(rec.get("passed"))
        if rec.get("reward") is not None:
            reward = _as_optional_float(rec.get("reward"))
        if rec.get("task_id") and not task_id:
            task_id = str(rec["task_id"])

        if rtype in ("session", "session_start"):
            session_id = str(rec.get("id") or rec.get("session_id") or session_id)
            cwd = str(rec.get("cwd") or cwd)
            model = str(rec.get("model") or rec.get("modelId") or model)
            continue
        if rtype == "model_change":
            provider = str(rec.get("provider") or "").strip()
            mid = str(rec.get("modelId") or rec.get("model") or "").strip()
            if mid:
                model = f"{provider}/{mid}" if provider else mid
            continue
        if rtype == "message" and isinstance(rec.get("message"), Mapping):
            msg = rec["message"]
            acl_scopes.append(msg.get("acl_scope"))
            elig_flags.append(msg.get("weight_eligible"))
            if not model and msg.get("model"):
                model = str(msg["model"])
            raw_msgs.append(msg)
            continue
        if rtype == "turn" and isinstance(rec.get("message"), Mapping):
            msg = rec["message"]
            acl_scopes.append(msg.get("acl_scope"))
            elig_flags.append(msg.get("weight_eligible"))
            raw_msgs.append(msg)
            continue
        if isinstance(rec.get("messages"), list):
            harness = str(rec.get("harness") or rec.get("agent") or "hermes")
            session_id = str(rec.get("session_id") or rec.get("trace_id") or session_id)
            model = str(rec.get("model") or model)
            for m in rec["messages"]:
                if isinstance(m, Mapping):
                    acl_scopes.append(m.get("acl_scope"))
                    elig_flags.append(m.get("weight_eligible"))
                    raw_msgs.append(m)
            continue
        if "role" in rec:
            if not any(r.get("type") in ("session", "model_change") for r in records[:5]):
                harness = str(rec.get("harness") or rec.get("agent") or "hermes")
            raw_msgs.append(rec)

    turns = _turns_from_message_dicts(raw_msgs)
    meta: dict[str, Any] = {}
    if cwd:
        meta["cwd"] = cwd
    trace = CapturedTrace(
        trace_id=session_id,
        source_format="pi_hermes",
        harness=harness,
        model=model,
        task_id=task_id,
        passed=passed,
        reward=reward,
        acl_scope=_merge_acl_scopes(
            acl_scopes,
            default_acl_scope,
            context=f"{path} (session {session_id})",
        ),
        weight_eligible=_merge_weight_eligible(elig_flags, default_weight_eligible),
        turns=tuple(turns),
        metadata=meta,
    )
    clean, _ = sanitize_trace(trace)
    return [clean]


# ---------------------------------------------------------------------------
# OpenTelemetry (OTLP / GenAI Semantic Conventions) & OpenInference Parser
# ---------------------------------------------------------------------------

_OTEL_ATTR_PREFIXES: tuple[str, ...] = (
    "gen_ai.",
    "llm.input_messages.",
    "llm.output_messages.",
    "llm.model_name",
    "openinference.",
)
_GENAI_PROMPT_RE = re.compile(r"^gen_ai\.(prompt|completion)\.(\d+)\.(.+)$")
_OI_MSG_RE = re.compile(r"^llm\.(input_messages|output_messages)\.(\d+)\.message\.(.+)$")
_OI_TC_RE = re.compile(
    r"^tool_calls\.(\d+)\.(?:tool_call\.)?(?:(id|name)|function\.(name|arguments))$"
)
_GENAI_TC_RE = re.compile(r"^tool_calls\.(\d+)\.(?:(id|name)|function\.(name|arguments))$")


def _unwrap_otlp_any_value(val: Any) -> Any:
    if not isinstance(val, Mapping):
        return val
    for key in ("stringValue", "string_value"):
        if key in val:
            return str(val[key])
    for key in ("boolValue", "bool_value"):
        if key in val:
            return bool(val[key])
    for key in ("intValue", "int_value"):
        if key in val:
            try:
                return int(val[key])
            except (TypeError, ValueError):
                return val[key]
    for key in ("doubleValue", "double_value"):
        if key in val:
            try:
                return float(val[key])
            except (TypeError, ValueError):
                return val[key]
    for key in ("arrayValue", "array_value"):
        if key in val and isinstance(val[key], Mapping):
            raw_vals = val[key].get("values") or ()
            return [_unwrap_otlp_any_value(v) for v in raw_vals]
    for key in ("kvlistValue", "kvlist_value"):
        if key in val and isinstance(val[key], Mapping):
            out: dict[str, Any] = {}
            for kv in val[key].get("values") or ():
                if isinstance(kv, Mapping) and "key" in kv:
                    out[str(kv["key"])] = _unwrap_otlp_any_value(kv.get("value"))
            return out
    return dict(val)


def _flatten_otel_attributes(raw_attrs: Any) -> dict[str, Any]:
    """Flatten OTLP ``[{key, value}]`` arrays or plain attribute dicts into ``dict[str, Any]``."""
    if isinstance(raw_attrs, Mapping):
        return {str(k): _unwrap_otlp_any_value(v) for k, v in raw_attrs.items()}
    if isinstance(raw_attrs, Sequence) and not isinstance(raw_attrs, (str, bytes)):
        out: dict[str, Any] = {}
        for item in raw_attrs:
            if not isinstance(item, Mapping):
                continue
            k = item.get("key")
            if k is None:
                continue
            out[str(k)] = _unwrap_otlp_any_value(item.get("value"))
        return out
    return {}


def _is_otel_record(rec: Mapping[str, Any]) -> bool:
    if any(k in rec for k in ("resourceSpans", "resource_spans", "scopeSpans", "scope_spans")):
        return True
    if any(str(k).startswith(_OTEL_ATTR_PREFIXES) for k in rec):
        return True
    attrs = _flatten_otel_attributes(rec.get("attributes"))
    if any(k.startswith(_OTEL_ATTR_PREFIXES) for k in attrs):
        return True
    has_span_ids = ("spanId" in rec or "span_id" in rec) and (
        "traceId" in rec or "trace_id" in rec
    )
    if has_span_ids and (
        "attributes" in rec
        or "events" in rec
        or "parentSpanId" in rec
        or "parent_span_id" in rec
    ):
        return True
    return False


def _iter_otel_spans(
    records: Sequence[Mapping[str, Any]],
) -> list[tuple[Mapping[str, Any], dict[str, Any]]]:
    """Unwrap OTLP envelopes or flat span JSONL into ``(span_dict, resource_attrs)`` pairs."""
    spans: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
    for rec in records:
        res_spans = rec.get("resourceSpans") or rec.get("resource_spans")
        if isinstance(res_spans, Sequence) and not isinstance(res_spans, (str, bytes)):
            for rs in res_spans:
                if not isinstance(rs, Mapping):
                    continue
                res_obj = rs.get("resource") if isinstance(rs.get("resource"), Mapping) else {}
                res_attrs = _flatten_otel_attributes(res_obj.get("attributes"))
                scope_spans = rs.get("scopeSpans") or rs.get("scope_spans") or ()
                for ss in scope_spans:
                    if not isinstance(ss, Mapping):
                        continue
                    for sp in ss.get("spans") or ():
                        if isinstance(sp, Mapping):
                            spans.append((sp, res_attrs))
            continue
        scope_spans = rec.get("scopeSpans") or rec.get("scope_spans")
        if isinstance(scope_spans, Sequence) and not isinstance(scope_spans, (str, bytes)):
            for ss in scope_spans:
                if not isinstance(ss, Mapping):
                    continue
                for sp in ss.get("spans") or ():
                    if isinstance(sp, Mapping):
                        spans.append((sp, {}))
            continue
        spans.append((rec, {}))
    return spans


def _extract_otel_message_parts_detailed(
    raw_parts: Any,
) -> tuple[list[str], list[ToolCallRecord], list[tuple[str, str, str]]]:
    """Extract ``(text_chunks, tool_calls, tool_responses)`` from OTEL message ``parts``.

    Each ``tool_responses`` entry is ``(response_text, tool_call_id, tool_name)``.
    """
    if not isinstance(raw_parts, Sequence) or isinstance(raw_parts, (str, bytes)):
        txt = _extract_content_text(raw_parts)
        return ([txt] if txt else []), [], []
    text_chunks: list[str] = []
    tool_calls: list[ToolCallRecord] = []
    tool_responses: list[tuple[str, str, str]] = []
    for idx, part in enumerate(raw_parts):
        if isinstance(part, str):
            text_chunks.append(part)
            continue
        if not isinstance(part, Mapping):
            continue
        ptype = str(part.get("type") or "").strip().lower()
        if ptype in ("text", "input_text", "output_text", ""):
            txt = part.get("content", part.get("text"))
            if txt is not None and str(txt):
                text_chunks.append(str(txt))
        elif ptype == "tool_call":
            name = str(part.get("name") or "").strip()
            if name:
                tool_calls.append(
                    ToolCallRecord(
                        name=name,
                        arguments=_normalize_arguments(part.get("arguments")),
                        call_id=str(part.get("id") or f"call_{idx}"),
                    )
                )
        elif ptype == "tool_call_response":
            resp = part.get("response", part.get("content", part.get("result")))
            resp_text = _extract_content_text(resp) if resp is not None else ""
            resp_id = str(part.get("id") or part.get("tool_call_id") or "")
            resp_name = str(part.get("name") or part.get("tool_name") or "")
            tool_responses.append((resp_text, resp_id, resp_name))
    return text_chunks, tool_calls, tool_responses


def _extract_otel_message_parts(raw_parts: Any) -> tuple[str, list[ToolCallRecord]]:
    text_chunks, tool_calls, tool_responses = _extract_otel_message_parts_detailed(raw_parts)
    all_chunks = [*text_chunks, *(resp_text for resp_text, _, _ in tool_responses if resp_text)]
    return "\n".join(c for c in all_chunks if c), tool_calls


def _turns_from_otel_structured_messages(raw_messages: Any) -> list[TraceTurn]:
    parsed = _parse_json_if_str(raw_messages)
    if not isinstance(parsed, Sequence) or isinstance(parsed, (str, bytes)):
        return []
    turns: list[TraceTurn] = []
    for item in parsed:
        if not isinstance(item, Mapping):
            continue
        role = _normalize_role(item.get("role"))
        tool_calls = _parse_openai_tool_calls(item.get("tool_calls"))
        item_tc_id = str(item.get("tool_call_id") or item.get("id") or "")
        item_tname = str(item.get("name") or item.get("tool_name") or "")
        if "parts" in item and isinstance(item.get("parts"), Sequence):
            text_chunks, part_calls, tool_responses = _extract_otel_message_parts_detailed(
                item.get("parts")
            )
            if part_calls:
                tool_calls.extend(part_calls)
            if len(tool_responses) > 1 and not text_chunks and not tool_calls:
                for resp_text, resp_id, resp_name in tool_responses:
                    turns.append(
                        TraceTurn(
                            role="tool",
                            content=resp_text,
                            tool_calls=(),
                            tool_call_id=resp_id or item_tc_id,
                            tool_name=resp_name or item_tname,
                        )
                    )
                continue
            all_chunks = [
                *text_chunks,
                *(resp_text for resp_text, _, _ in tool_responses if resp_text),
            ]
            content = "\n".join(c for c in all_chunks if c)
            part_tc_id = next((rid for _, rid, _ in tool_responses if rid), "")
            part_tname = next((rname for _, _, rname in tool_responses if rname), "")
            if role == "tool" or (tool_responses and not text_chunks and not tool_calls):
                effective_role = "tool" if (tool_responses and not text_chunks and not tool_calls) else role
                tool_call_id = item_tc_id or part_tc_id
                tool_name = item_tname or part_tname
                role = effective_role
            else:
                tool_call_id = ""
                tool_name = ""
        else:
            content = _extract_content_text(item.get("content"))
            tool_call_id = item_tc_id if role == "tool" else ""
            tool_name = item_tname if role == "tool" else ""
        turns.append(
            TraceTurn(
                role=role,
                content=content,
                tool_calls=tuple(tool_calls),
                tool_call_id=tool_call_id,
                tool_name=tool_name,
            )
        )
    return turns


def _turns_from_indexed_otel_attrs(
    attrs: Mapping[str, Any],
    *,
    pattern: re.Pattern[str],
    tc_pattern: re.Pattern[str],
    input_key: str,
    output_key: str,
) -> list[TraceTurn]:
    buckets: dict[tuple[str, int], dict[str, Any]] = {}
    tc_buckets: dict[tuple[str, int, int], dict[str, Any]] = {}

    for key, val in attrs.items():
        m = pattern.match(key)
        if not m:
            continue
        section, raw_idx, tail = m.group(1), int(m.group(2)), m.group(3)
        tc_m = tc_pattern.match(tail)
        if tc_m:
            tc_idx = int(tc_m.group(1))
            slot = tc_buckets.setdefault((section, raw_idx, tc_idx), {})
            field_name = tc_m.group(2) or tc_m.group(3)
            if field_name:
                slot[field_name] = val
            continue
        buckets.setdefault((section, raw_idx), {})[tail] = val

    turns: list[TraceTurn] = []
    for section in (input_key, output_key):
        indices = sorted(idx for sec, idx in buckets if sec == section)
        tc_only = {idx for sec, idx, _ in tc_buckets if sec == section}
        for idx in sorted(set(indices) | tc_only):
            fields = buckets.get((section, idx), {})
            default_role = "assistant" if section == output_key else "user"
            role = _normalize_role(fields.get("role", default_role))
            content = _extract_content_text(fields.get("content"))
            tool_calls = _parse_openai_tool_calls(fields.get("tool_calls"))
            for tc_idx in sorted(
                t_i for sec, m_i, t_i in tc_buckets if sec == section and m_i == idx
            ):
                tc_fields = tc_buckets[(section, idx, tc_idx)]
                tc_name = str(tc_fields.get("name") or "").strip()
                if tc_name:
                    tool_calls.append(
                        ToolCallRecord(
                            name=tc_name,
                            arguments=_normalize_arguments(tc_fields.get("arguments")),
                            call_id=str(tc_fields.get("id") or f"call_{tc_idx}"),
                        )
                    )
            tool_call_id = (
                str(
                    fields.get("tool_call_id")
                    or fields.get("tool_call.id")
                    or fields.get("id")
                    or ""
                )
                if role == "tool"
                else ""
            )
            tool_name = str(fields.get("name") or fields.get("tool_name") or "") if role == "tool" else ""
            if content or tool_calls or tool_call_id:
                turns.append(
                    TraceTurn(
                        role=role,
                        content=content,
                        tool_calls=tuple(tool_calls),
                        tool_call_id=tool_call_id,
                        tool_name=tool_name,
                    )
                )
    return turns


def _extract_otel_span_turns(
    span: Mapping[str, Any],
    attrs: Mapping[str, Any],
) -> list[TraceTurn]:
    turns: list[TraceTurn] = []

    sys_instr = attrs.get("gen_ai.system_instructions")
    if sys_instr is not None and str(sys_instr).strip():
        parsed_sys = _parse_json_if_str(sys_instr)
        sys_text, _ = (
            _extract_otel_message_parts(parsed_sys)
            if isinstance(parsed_sys, list)
            else (_extract_content_text(parsed_sys), [])
        )
        if sys_text.strip():
            turns.append(TraceTurn(role="system", content=sys_text))

    # 1. OTEL GenAI structured JSON message lists (gen_ai.input.messages / gen_ai.output.messages).
    if "gen_ai.input.messages" in attrs or "gen_ai.output.messages" in attrs:
        turns.extend(_turns_from_otel_structured_messages(attrs.get("gen_ai.input.messages")))
        turns.extend(_turns_from_otel_structured_messages(attrs.get("gen_ai.output.messages")))
        return turns

    # 2. OTEL GenAI indexed attributes (gen_ai.prompt.N.* / gen_ai.completion.N.*).
    genai_indexed = _turns_from_indexed_otel_attrs(
        attrs,
        pattern=_GENAI_PROMPT_RE,
        tc_pattern=_GENAI_TC_RE,
        input_key="prompt",
        output_key="completion",
    )
    if genai_indexed:
        turns.extend(genai_indexed)
        return turns

    # 3. OpenInference indexed attributes (llm.input_messages.N.message.* / llm.output_messages.N.message.*).
    oi_indexed = _turns_from_indexed_otel_attrs(
        attrs,
        pattern=_OI_MSG_RE,
        tc_pattern=_OI_TC_RE,
        input_key="input_messages",
        output_key="output_messages",
    )
    if oi_indexed:
        turns.extend(oi_indexed)
        return turns

    # 4. OTEL GenAI span events (gen_ai.{system,user,assistant,tool}.message / gen_ai.choice).
    raw_events = span.get("events")
    if isinstance(raw_events, Sequence) and not isinstance(raw_events, (str, bytes)):
        event_turns: list[TraceTurn] = []
        for ev in raw_events:
            if not isinstance(ev, Mapping):
                continue
            ev_name = str(ev.get("name") or "").strip().lower()
            ev_attrs = _flatten_otel_attributes(ev.get("attributes"))
            if ev_name == "gen_ai.system.message":
                event_turns.append(TraceTurn(role="system", content=_extract_content_text(ev_attrs.get("content"))))
            elif ev_name == "gen_ai.user.message":
                event_turns.append(TraceTurn(role="user", content=_extract_content_text(ev_attrs.get("content"))))
            elif ev_name in ("gen_ai.assistant.message", "gen_ai.choice"):
                msg_raw = _parse_json_if_str(ev_attrs.get("message"))
                if isinstance(msg_raw, Mapping):
                    event_turns.append(
                        TraceTurn(
                            role=_normalize_role(msg_raw.get("role", "assistant")),
                            content=_extract_content_text(msg_raw.get("content")),
                            tool_calls=tuple(_parse_openai_tool_calls(msg_raw.get("tool_calls"))),
                        )
                    )
                else:
                    event_turns.append(
                        TraceTurn(
                            role="assistant",
                            content=_extract_content_text(ev_attrs.get("content")),
                            tool_calls=tuple(_parse_openai_tool_calls(ev_attrs.get("tool_calls"))),
                        )
                    )
            elif ev_name == "gen_ai.tool.message":
                event_turns.append(
                    TraceTurn(
                        role="tool",
                        content=_extract_content_text(ev_attrs.get("content")),
                        tool_call_id=str(ev_attrs.get("id") or ev_attrs.get("tool_call_id") or ""),
                        tool_name=str(ev_attrs.get("name") or ""),
                    )
                )
        if event_turns:
            turns.extend(event_turns)
            return turns

    # 5. OpenInference generic input.value / output.value fallback.
    span_kind = str(attrs.get("openinference.span.kind") or "").strip().upper()
    in_val = attrs.get("input.value")
    out_val = attrs.get("output.value")
    if span_kind == "TOOL" and out_val is not None:
        turns.append(
            TraceTurn(
                role="tool",
                content=_extract_content_text(out_val),
                tool_call_id=str(
                    attrs.get("tool_call.id")
                    or attrs.get("tool.call_id")
                    or attrs.get("gen_ai.tool.call.id")
                    or attrs.get("tool_call_id")
                    or ""
                ),
                tool_name=str(attrs.get("tool.name") or span.get("name") or ""),
            )
        )
    else:
        if in_val is not None and str(in_val).strip():
            turns.append(TraceTurn(role="user", content=_extract_content_text(in_val)))
        if out_val is not None and str(out_val).strip():
            turns.append(TraceTurn(role="assistant", content=_extract_content_text(out_val)))
    return turns


def _otel_turns_match(existing: TraceTurn, incoming: TraceTurn) -> bool:
    if existing.role != incoming.role or existing.content != incoming.content:
        return False
    if len(existing.tool_calls) != len(incoming.tool_calls):
        return False
    for left, right in zip(existing.tool_calls, incoming.tool_calls):
        if left.name != right.name or left.arguments != right.arguments:
            return False
        if left.call_id and right.call_id and left.call_id != right.call_id:
            return False
    if existing.tool_call_id and incoming.tool_call_id and existing.tool_call_id != incoming.tool_call_id:
        return False
    return True


def _merge_richer_turn(existing: TraceTurn, incoming: TraceTurn) -> TraceTurn:
    from dataclasses import replace as _dc_replace

    tool_call_id = existing.tool_call_id or incoming.tool_call_id
    tool_name = existing.tool_name or incoming.tool_name
    tool_calls = existing.tool_calls or incoming.tool_calls
    if (
        tool_call_id == existing.tool_call_id
        and tool_name == existing.tool_name
        and tool_calls == existing.tool_calls
    ):
        return existing
    return _dc_replace(
        existing,
        tool_calls=tool_calls,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
    )


def _merge_otel_span_turns(acc: list[TraceTurn], incoming: Sequence[TraceTurn]) -> None:
    """Append ``incoming`` span turns while deduplicating cumulative per-span chat prefixes."""
    if not incoming:
        return
    if not acc:
        acc.extend(incoming)
        return

    # 1. Longest common prefix from the start of the accumulated history (standard cumulative LLM spans).
    max_lcp = min(len(acc), len(incoming))
    lcp = 0
    while lcp < max_lcp and _otel_turns_match(acc[lcp], incoming[lcp]):
        lcp += 1
    if lcp > 0:
        for i in range(lcp):
            acc[i] = _merge_richer_turn(acc[i], incoming[i])
        acc.extend(incoming[lcp:])
        return

    # 2. Longest suffix-of-acc == prefix-of-incoming overlap (e.g., when a subsequent span omits system prompt).
    max_ov = min(len(acc), len(incoming))
    for k in range(max_ov, 1, -1):
        base_idx = len(acc) - k
        if all(_otel_turns_match(acc[base_idx + j], incoming[j]) for j in range(k)):
            for j in range(k):
                acc[base_idx + j] = _merge_richer_turn(acc[base_idx + j], incoming[j])
            acc.extend(incoming[k:])
            return

    acc.extend(incoming)


def _parse_otel(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[CapturedTrace]:
    """Parse OTLP / OTEL GenAI semantic conventions & OpenInference spans into ``CapturedTrace``s."""
    spans_with_res = _iter_otel_spans(records)
    if not spans_with_res:
        return []

    grouped: dict[str, list[tuple[int, Mapping[str, Any], dict[str, Any]]]] = {}
    for seq_idx, (span, res_attrs) in enumerate(spans_with_res):
        raw_tid = span.get("traceId") or span.get("trace_id") or f"{path.stem}_{seq_idx}"
        tid = str(raw_tid).strip() or f"{path.stem}_{seq_idx}"
        grouped.setdefault(tid, []).append((seq_idx, span, res_attrs))

    traces: list[CapturedTrace] = []
    for trace_id, items in grouped.items():
        def _span_sort_key(entry: tuple[int, Mapping[str, Any], dict[str, Any]]) -> tuple[int, int]:
            idx, sp, _ = entry
            raw_ts = sp.get("startTimeUnixNano") or sp.get("start_time_unix_nano") or 0
            try:
                ts_int = int(raw_ts)
            except (TypeError, ValueError):
                ts_int = 0
            return (ts_int, idx)

        items.sort(key=_span_sort_key)

        turns: list[TraceTurn] = []
        acl_candidates: list[Any] = []
        elig_candidates: list[Any] = []
        model_name = ""
        harness_name = ""
        task_id = ""
        explicit_passed: bool | None = None
        explicit_passed_prio = -1
        saw_span_error = False
        reward: float | None = None
        span_count = 0

        for _idx, span, res_attrs in items:
            span_count += 1
            span_attrs = _flatten_otel_attributes(span.get("attributes"))
            merged_attrs = {**res_attrs, **span_attrs}
            for k, v in span.items():
                if str(k).startswith(_OTEL_ATTR_PREFIXES) and str(k) not in merged_attrs:
                    merged_attrs[str(k)] = v

            if not model_name:
                for mkey in ("gen_ai.response.model", "gen_ai.request.model", "llm.model_name", "model"):
                    mv = merged_attrs.get(mkey) or span.get(mkey)
                    if mv is not None and str(mv).strip():
                        model_name = str(mv).strip()
                        break
            if not harness_name:
                for hkey in ("actuator.harness", "gen_ai.agent.name", "openinference.project.name", "service.name"):
                    hv = merged_attrs.get(hkey) or span.get(hkey)
                    if hv is not None and str(hv).strip():
                        harness_name = str(hv).strip()
                        break
            if not task_id:
                for tkey in ("actuator.task_id", "task.id", "task_id"):
                    tv = merged_attrs.get(tkey) or span.get(tkey)
                    if tv is not None and str(tv).strip():
                        task_id = str(tv).strip()
                        break

            for akey in ("actuator.acl_scope", "acl_scope"):
                if akey in merged_attrs:
                    acl_candidates.append(merged_attrs[akey])
                elif akey in span:
                    acl_candidates.append(span[akey])
            for ekey in ("actuator.weight_eligible", "weight_eligible"):
                if ekey in merged_attrs:
                    elig_candidates.append(merged_attrs[ekey])
                elif ekey in span:
                    elig_candidates.append(span[ekey])

            for rkey in ("actuator.reward", "eval.score", "reward"):
                rv = _as_optional_float(merged_attrs.get(rkey, span.get(rkey)))
                if rv is not None:
                    reward = rv
                    break
            for prio, pkey in (
                (4, "actuator.passed"),
                (3, "eval.passed"),
                (2, "test.passed"),
                (1, "passed"),
            ):
                pv = _as_optional_bool(merged_attrs.get(pkey, span.get(pkey)))
                if pv is not None:
                    if prio >= explicit_passed_prio:
                        explicit_passed = pv
                        explicit_passed_prio = prio
                    break
            status_obj = span.get("status")
            if isinstance(status_obj, Mapping):
                scode = str(status_obj.get("code") or "").upper()
                if scode in ("STATUS_CODE_ERROR", "ERROR", "2"):
                    saw_span_error = True

            span_turns = _extract_otel_span_turns(span, merged_attrs)
            _merge_otel_span_turns(turns, span_turns)

        acl = _merge_acl_scopes(
            acl_candidates,
            default_acl_scope,
            context=f"{path.name}:{trace_id}",
        )
        eligible = _merge_weight_eligible(elig_candidates, default_weight_eligible)
        passed: bool | None = None
        if explicit_passed is not None:
            passed = explicit_passed
        elif reward is not None:
            passed = reward > 0.0
        elif saw_span_error:
            passed = False

        trace = CapturedTrace(
            trace_id=trace_id,
            source_format="otel",
            harness=harness_name or "otel",
            model=model_name,
            task_id=task_id,
            passed=passed,
            reward=reward,
            acl_scope=acl,
            weight_eligible=eligible,
            turns=tuple(turns),
            metadata={"span_count": span_count},
        )
        clean, _ = sanitize_trace(trace)
        traces.append(clean)

    return traces


# ---------------------------------------------------------------------------
# Public Loader & SFT Exporter
# ---------------------------------------------------------------------------


def _load_single_file(
    file_path: Path,
    *,
    fmt: str,
    acl_scope: str,
    weight_eligible: bool,
) -> list[CapturedTrace]:
    resolved_fmt = detect_trace_format(file_path) if fmt == "auto" else fmt
    if resolved_fmt == "proxy_sqlite":
        return _parse_proxy_sqlite(
            file_path,
            default_acl_scope=acl_scope,
            default_weight_eligible=weight_eligible,
        )
    records, _ = _read_json_records(file_path)
    if not records:
        return []
    if resolved_fmt == "proxy_jsonl":
        return _parse_proxy_jsonl(
            records,
            file_path,
            default_acl_scope=acl_scope,
            default_weight_eligible=weight_eligible,
        )
    if resolved_fmt == "atif":
        return _parse_atif(
            records,
            file_path,
            default_acl_scope=acl_scope,
            default_weight_eligible=weight_eligible,
        )
    if resolved_fmt == "sitrep":
        return _parse_sitrep(
            records,
            file_path,
            default_acl_scope=acl_scope,
            default_weight_eligible=weight_eligible,
        )
    if resolved_fmt == "claude_code":
        return _parse_claude_code(
            records,
            file_path,
            default_acl_scope=acl_scope,
            default_weight_eligible=weight_eligible,
        )
    if resolved_fmt == "codex":
        return _parse_codex(
            records,
            file_path,
            default_acl_scope=acl_scope,
            default_weight_eligible=weight_eligible,
        )
    if resolved_fmt == "opencode":
        return _parse_opencode(
            records,
            file_path,
            default_acl_scope=acl_scope,
            default_weight_eligible=weight_eligible,
        )
    if resolved_fmt == "pi_hermes":
        return _parse_pi_hermes(
            records,
            file_path,
            default_acl_scope=acl_scope,
            default_weight_eligible=weight_eligible,
        )
    if resolved_fmt == "otel":
        return _parse_otel(
            records,
            file_path,
            default_acl_scope=acl_scope,
            default_weight_eligible=weight_eligible,
        )
    raise ActuatorRefusal(
        f"Unsupported trace format {resolved_fmt!r}; expected one of "
        f"{', '.join(SUPPORTED_TRACE_FORMATS)}.",
        code="refused",
    )


def load_traces(
    path: Path | str,
    format: str = "auto",
    *,
    acl_scope: str = "org",
    weight_eligible: bool = False,
) -> list[CapturedTrace]:
    """Load, normalize, and secret-redact agent trajectories from ``path``.

    Supports a single trace file or a directory tree of trace files. Every
    ``acl_scope`` is validated through :func:`validate_acl_scope`. Recorded
    ``weight_eligible=False`` tags are never silently upgraded to ``True``.
    """
    fmt = str(format or "auto").strip().lower()
    if fmt not in SUPPORTED_TRACE_FORMATS:
        raise ActuatorRefusal(
            f"Unsupported trace format {format!r}; expected one of "
            f"{', '.join(SUPPORTED_TRACE_FORMATS)}.",
            code="refused",
        )
    try:
        validated_acl = validate_acl_scope(acl_scope)
    except ValueError as exc:
        raise ActuatorRefusal(str(exc), code="refused") from None

    target = Path(path).expanduser()
    if not target.exists():
        raise ActuatorRefusal(f"Trace source does not exist: {target}", code="refused")

    if target.is_file():
        return _load_single_file(
            target,
            fmt=fmt,
            acl_scope=validated_acl,
            weight_eligible=bool(weight_eligible),
        )

    files = sorted(
        p
        for p in target.rglob("*")
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in _TRACE_FILE_SUFFIXES
    )
    if not files:
        raise ActuatorRefusal(
            f"No trace files ({', '.join(sorted(_TRACE_FILE_SUFFIXES))}) found under {target}.",
            code="refused",
        )
    traces: list[CapturedTrace] = []
    for file_path in files:
        traces.extend(
            _load_single_file(
                file_path,
                fmt=fmt,
                acl_scope=validated_acl,
                weight_eligible=bool(weight_eligible),
            )
        )
    return traces


def _is_failed_trace(trace: CapturedTrace) -> bool:
    if trace.passed is False:
        return True
    return trace.passed is None and trace.reward is not None and trace.reward <= 0.0


def _atomic_write_jsonl(out_path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    """Write ``rows`` atomically as UTF-8 JSONL and return ``sha256:...`` digest."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".traces_", suffix=".jsonl.tmp", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as handle:
            for row in rows:
                line = (json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n").encode(
                    "utf-8"
                )
                handle.write(line)
                digest.update(line)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return "sha256:" + digest.hexdigest()


def export_trace_sft_jsonl(
    traces: Sequence[CapturedTrace],
    out_path: Path | str,
    *,
    include_failed: bool = False,
    require_weight_eligible: bool = True,
    allow_public_without_flag: bool = True,
) -> ExportSummary:
    """Export normalized traces to Actuator chat JSONL (``messages`` shape) for SFT.

    Enforces:
    - ``require_weight_eligible=True`` by default: refuses any non-``public``
      trace with ``weight_eligible=False`` (and never silently upgrades
      ``weight_eligible=False`` to ``True``).
    - Strict ACL boundary via :func:`intersect_acl_scopes`: refuses cross-tenant
      or cross-group mixes where no shared scope exists.
    - Unconditional pre-write secret redaction via :func:`sanitize_trace`.
    """
    if not traces:
        raise ActuatorRefusal("No traces were provided to export for SFT.", code="refused")

    selected: list[CapturedTrace] = []
    skipped_failed = 0
    for trace in traces:
        try:
            validate_acl_scope(trace.acl_scope)
        except ValueError as exc:
            raise ActuatorRefusal(str(exc), code="refused") from None
        if not include_failed and _is_failed_trace(trace):
            skipped_failed += 1
            continue
        selected.append(trace)

    if not selected:
        raise ActuatorRefusal(
            "No eligible traces remained to export after filtering failed trajectories "
            f"(skipped_failed={skipped_failed}). Pass include_failed=True only if intended.",
            code="refused",
            facts={"total_input": len(traces), "skipped_failed": skipped_failed},
        )

    if require_weight_eligible:
        ineligible = [
            t.trace_id
            for t in selected
            if not t.weight_eligible and not (allow_public_without_flag and t.acl_scope == "public")
        ]
        if ineligible:
            preview = ", ".join(ineligible[:5])
            raise ActuatorRefusal(
                f"Refusing to export {len(ineligible)} non-public trace(s) with "
                f"weight_eligible=False ({preview}) for weight training. Only traces explicitly "
                "marked weight_eligible=True (or public traces when allowed) may train model weights.",
                code="refused",
                facts={"ineligible_count": len(ineligible), "ineligible_ids": ineligible[:10]},
            )

    shared_acl = intersect_acl_scopes([t.acl_scope for t in selected])
    if shared_acl is None:
        distinct = sorted({t.acl_scope for t in selected})
        raise ActuatorRefusal(
            f"Refusing to mix traces across incompatible ACL scopes ({', '.join(distinct)}). "
            "Keep tenant or group scopes separated before exporting weight-training data.",
            code="refused",
            facts={"acl_scopes": distinct},
        )

    rows: list[dict[str, Any]] = []
    skipped_no_assistant = 0
    redactions_total = 0
    source_formats: set[str] = set()

    for trace in selected:
        clean, stats = sanitize_trace(trace)
        redactions_total += stats.total
        messages = clean.to_messages()
        if not any(m.get("role") == "assistant" for m in messages):
            skipped_no_assistant += 1
            continue
        source_formats.add(clean.source_format)
        rows.append(
            {
                "messages": messages,
                "source_trace_id": clean.trace_id,
                "source_format": clean.source_format,
                "harness": clean.harness,
                "task_id": clean.task_id,
                "acl_scope": shared_acl,
                "weight_eligible": clean.weight_eligible,
            }
        )

    if not rows:
        raise ActuatorRefusal(
            "No traces contained an assistant turn suitable for SFT export "
            f"(skipped_no_assistant={skipped_no_assistant}).",
            code="refused",
            facts={"skipped_no_assistant": skipped_no_assistant},
        )

    dest = Path(out_path)
    digest = _atomic_write_jsonl(dest, rows)
    return ExportSummary(
        out_path=dest,
        total_input=len(traces),
        exported_count=len(rows),
        skipped_failed=skipped_failed,
        skipped_no_assistant=skipped_no_assistant,
        effective_acl_scope=shared_acl,
        source_formats=tuple(sorted(source_formats)),
        redactions_total=redactions_total,
        sha256=digest,
    )

"""Canonical trace importer, secret redaction, ACL enforcement, and SFT export.

Pure stdlib plus Actuator's pre-write secret redactor and ACL-scope contract
(zero heavy ML imports). Normalizes agent trajectories across proxy SQLite/JSONL,
ATIF, SITREP, Claude Code, Codex, OpenCode, Pi/Hermes, and OpenTelemetry formats.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.harness._traces_parsers import (
    _detect_format_from_records,
    _is_sqlite_file,
    _parse_atif,
    _parse_claude_code,
    _parse_codex,
    _parse_opencode,
    _parse_pi_hermes,
    _parse_proxy_jsonl,
    _parse_proxy_sqlite,
    _parse_sitrep,
    _read_json_records,
)
from actuator.harness._traces_records import (
    TRACE_SCHEMA,
    _parse_otel,
    convert_traces,
    import_traces,
    is_sitrep_stream,
    load_trace_records,
    reconstruct_sitrep_sessions,
)
from actuator.io.atomic import atomic_write_bytes
from actuator.proxy.redact import RedactionStats, redact_object, redact_text
from actuator.recipes.stages import intersect_acl_scopes, validate_acl_scope

__all__ = [
    "SUPPORTED_TRACE_FORMATS",
    "TRACE_SCHEMA",
    "CapturedTrace",
    "ExportSummary",
    "ToolCallRecord",
    "TraceTurn",
    "convert_traces",
    "detect_trace_format",
    "export_trace_sft_jsonl",
    "import_traces",
    "is_sitrep_stream",
    "is_tool_error_turn",
    "load_trace_records",
    "load_traces",
    "reconstruct_sitrep_sessions",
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
_TRACE_FILE_SUFFIXES = frozenset({".jsonl", ".json", ".db", ".sqlite", ".sqlite3"})
_EXIT_CODE_RE = re.compile(
    r"(?:exit[_\s-]*code|exited with(?: status| code)?|return[_\s-]*code)\s*[:=]\s*(-?\d+)",
    re.IGNORECASE,
)
_TOOL_ERROR_TEXT_RE = re.compile(
    r"(?:Traceback \(most recent call last\):|\b(?:AssertionError|SyntaxError|IndentationError|"
    r"ModuleNotFoundError|ImportError|FileNotFoundError|PermissionError|CalledProcessError|"
    r"TimeoutError|RuntimeError|TypeError|ValueError|KeyError|NameError|AttributeError|OSError)\b|"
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
        return {
            "id": self.call_id or f"call_{fallback_index}",
            "type": "function",
            "function": {"name": self.name, "arguments": dict(self.arguments)},
        }

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "arguments": dict(self.arguments)}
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
        msg: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.role == "assistant" and include_tool_calls and self.tool_calls:
            msg["tool_calls"] = [tc.to_chat_tool_call(i) for i, tc in enumerate(self.tool_calls)]
        elif self.role == "tool":
            if self.tool_call_id:
                msg["tool_call_id"] = self.tool_call_id
            if self.tool_name:
                msg["name"] = self.tool_name
        return msg

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            out["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        for k, v in (
            ("tool_call_id", self.tool_call_id),
            ("tool_name", self.tool_name),
            ("reasoning", self.reasoning),
            ("redacted_count", self.redacted_count),
        ):
            if v:
                out[k] = v
        if self.exit_code is not None:
            out["exit_code"] = self.exit_code
        if self.is_error:
            out["is_error"] = True
        for k, seq in (
            ("token_ids", self.token_ids),
            ("logprobs", self.logprobs),
            ("prompt_token_ids", self.prompt_token_ids),
        ):
            if seq:
                out[k] = list(seq)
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
        object.__setattr__(self, "acl_scope", validate_acl_scope(self.acl_scope))

    def to_messages(self, *, include_tool_calls: bool = True) -> list[dict[str, Any]]:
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
    if turn.is_error or (turn.exit_code is not None and turn.exit_code != 0):
        return True
    if any(
        tc.is_error or (tc.exit_code is not None and tc.exit_code != 0) for tc in turn.tool_calls
    ):
        return True
    if turn.role != "tool":
        return False
    inferred = _infer_exit_code(turn.content)
    return (inferred is not None and inferred != 0) or bool(
        _TOOL_ERROR_TEXT_RE.search(turn.content)
    )


def _infer_exit_code(text: str) -> int | None:
    if not text:
        return None
    m = _EXIT_CODE_RE.search(text)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _parse_json_if_str(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    s = value.strip()
    if not s:
        return None
    if s[0] not in ("{", "["):
        return value
    try:
        return json.loads(s)
    except ValueError:
        return value


def _normalize_arguments(raw: Any) -> dict[str, Any]:
    parsed = _parse_json_if_str(raw)
    return (
        dict(parsed)
        if isinstance(parsed, Mapping)
        else ({} if parsed in (None, "") else {"raw": parsed})
    )


def _normalize_role(raw: Any) -> Literal["system", "user", "assistant", "tool"]:
    text = str(raw or "").strip().lower()
    if text in ("system", "developer"):
        return "system"
    if text in ("assistant", "agent", "model", "gpt"):
        return "assistant"
    if text in ("tool", "toolresult", "tool_result", "observation", "function"):
        return "tool"
    return "user"


def _as_optional_bool(raw: Any) -> bool | None:
    if raw is None or isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        return (
            True
            if low in ("true", "1", "yes")
            else (False if low in ("false", "0", "no") else None)
        )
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


def _as_num_tuple(raw: Any, conv: type[int] | type[float]) -> tuple[Any, ...]:
    parsed = _parse_json_if_str(raw)
    if not isinstance(parsed, Sequence) or isinstance(parsed, (str, bytes)):
        return ()
    out = []
    for item in parsed:
        if isinstance(item, bool):
            continue
        try:
            out.append(conv(item))
        except (TypeError, ValueError):
            return ()
    return tuple(out)


def _as_int_tuple(raw: Any) -> tuple[int, ...]:
    return _as_num_tuple(raw, int)


def _as_float_tuple(raw: Any) -> tuple[float, ...]:
    return _as_num_tuple(raw, float)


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
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                bt = str(item.get("type") or "").lower()
                if bt in ("text", "input_text", "output_text", "summary_text"):
                    parts.append(str(item.get("text") or ""))
                elif bt == "tool_result":
                    parts.append(_extract_content_text(item.get("content")))
        return "\n".join(p for p in parts if p)
    return str(content)


def _resolve_acl_scope(recorded: Any, default_acl_scope: str) -> str:
    raw = str(recorded) if recorded is not None and str(recorded).strip() else default_acl_scope
    try:
        return validate_acl_scope(raw)
    except ValueError as exc:
        raise ActuatorRefusal(str(exc), code="refused") from None


def _resolve_weight_eligible(recorded: Any, default_weight_eligible: bool) -> bool:
    parsed = _as_optional_bool(recorded)
    return bool(default_weight_eligible) if parsed is None else parsed


def _merge_acl_scopes(
    recorded_scopes: Sequence[Any], default_acl_scope: str, *, context: str
) -> str:
    valid: list[str] = []
    for raw in recorded_scopes:
        if raw is not None and str(raw).strip():
            valid.append(_resolve_acl_scope(raw, default_acl_scope))
    if not valid:
        return _resolve_acl_scope(None, default_acl_scope)
    merged = intersect_acl_scopes(valid)
    if merged is None:
        distinct = sorted(set(valid))
        raise ActuatorRefusal(
            f"Refusing to load {context} with incompatible ACL scopes ({', '.join(distinct)}). "
            "Keep tenant and group scopes strictly separated.",
            code="refused",
            facts={"acl_scopes": distinct, "context": context},
        )
    return merged


def _merge_weight_eligible(recorded_flags: Sequence[Any], default_weight_eligible: bool) -> bool:
    parsed = [v for raw in recorded_flags if (v := _as_optional_bool(raw)) is not None]
    return all(parsed) if parsed else bool(default_weight_eligible)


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
        out.append(
            ToolCallRecord(
                name=name,
                arguments=_normalize_arguments(fn.get("arguments", item.get("input", {}))),
                call_id=str(
                    item.get("id")
                    or item.get("tool_call_id")
                    or item.get("call_id")
                    or f"call_{idx}"
                ),
                output=str(item["output"]) if item.get("output") is not None else None,
                exit_code=_as_optional_int(item.get("exit_code")),
                is_error=bool(item.get("is_error", False)),
            )
        )
    return out


def _turns_from_message_dicts(raw_messages: Sequence[Mapping[str, Any]]) -> list[TraceTurn]:
    turns: list[TraceTurn] = []
    call_names: dict[str, str] = {}
    for msg in raw_messages:
        if not isinstance(msg, Mapping):
            continue
        role = _normalize_role(msg.get("role"))
        content_raw = msg.get("content")
        reasoning = str(msg.get("reasoning") or msg.get("reasoning_content") or "")
        calls = _parse_openai_tool_calls(msg.get("tool_calls"))
        if isinstance(content_raw, list):
            text_parts = []
            tr_blocks = []
            for blk in content_raw:
                if isinstance(blk, str):
                    text_parts.append(blk)
                elif isinstance(blk, Mapping):
                    bt = str(blk.get("type") or "").lower()
                    if bt in ("text", "input_text", "output_text"):
                        text_parts.append(str(blk.get("text") or ""))
                    else:
                        if bt in ("thinking", "reasoning") and (
                            part := str(blk.get("thinking") or blk.get("text") or "")
                        ):
                            reasoning = f"{reasoning}\n{part}".strip() if reasoning else part
                        else:
                            if bt in ("tool_use", "toolcall", "tool_call") and (
                                name := str(blk.get("name") or "").strip()
                            ):
                                calls.append(
                                    ToolCallRecord(
                                        name=name,
                                        arguments=_normalize_arguments(
                                            blk.get("input", blk.get("arguments", {}))
                                        ),
                                        call_id=str(blk.get("id") or f"call_{len(calls)}"),
                                    )
                                )
                            elif bt == "tool_result":
                                tr_blocks.append(blk)
            for blk in tr_blocks:
                cid = str(blk.get("tool_use_id") or blk.get("tool_call_id") or "")
                tr_txt = _extract_content_text(blk.get("content"))
                ec = _as_optional_int(blk.get("exit_code"))
                ec = _infer_exit_code(tr_txt) if ec is None else ec
                turns.append(
                    TraceTurn(
                        role="tool",
                        content=tr_txt,
                        tool_call_id=cid,
                        tool_name=str(blk.get("name") or call_names.get(cid, "")),
                        exit_code=ec,
                        is_error=bool(blk.get("is_error", False)) or (ec is not None and ec != 0),
                    )
                )
            if tr_blocks and not any(p.strip() for p in text_parts):
                continue
            content_text = "\n".join(p for p in text_parts if p)
        else:
            content_text = _extract_content_text(content_raw)

        for tc in calls:
            if tc.call_id:
                call_names[tc.call_id] = tc.name
        cid = str(msg.get("tool_call_id") or msg.get("call_id") or msg.get("toolCallId") or "")
        tname = str(
            msg.get("tool_name")
            or msg.get("name")
            or msg.get("toolName")
            or (call_names.get(cid, "") if role == "tool" and cid else "")
        )
        ec = _as_optional_int(msg.get("exit_code"))
        ec = _infer_exit_code(content_text) if (role == "tool" and ec is None) else ec
        redacted = (
            _as_optional_int(msg.get("raw_redacted_count"))
            or _as_optional_int(msg.get("redacted_count"))
            or 0
        )
        drop = redacted > 0 or bool(_as_optional_bool(msg.get("truncated")))
        turns.append(
            TraceTurn(
                role=role,
                content=content_text,
                tool_calls=tuple(calls),
                tool_call_id=cid,
                tool_name=tname,
                exit_code=ec,
                is_error=bool(msg.get("is_error", msg.get("isError", False)))
                or (ec is not None and ec != 0),
                token_ids=()
                if drop
                else _as_int_tuple(
                    msg.get("token_ids")
                    or msg.get("output_token_ids")
                    or msg.get("completion_token_ids")
                ),
                logprobs=()
                if drop
                else _as_float_tuple(msg.get("logprobs") or msg.get("output_logprobs")),
                prompt_token_ids=() if drop else _as_int_tuple(msg.get("prompt_token_ids")),
                reasoning=reasoning,
                redacted_count=redacted,
                metadata=dict(msg["metadata"]) if isinstance(msg.get("metadata"), Mapping) else {},
            )
        )
    return turns


def sanitize_trace(trace: CapturedTrace) -> tuple[CapturedTrace, RedactionStats]:
    """Redact all secrets across ``trace`` and drop token IDs/logprobs on redacted turns."""
    total_stats = RedactionStats()
    meta_stats = RedactionStats()
    clean_meta = redact_object(dict(trace.metadata), meta_stats)
    clean_meta = clean_meta if isinstance(clean_meta, dict) else {}
    total_stats.merge(meta_stats)
    clean_trace_id = redact_text(trace.trace_id, total_stats)
    clean_harness = redact_text(trace.harness, total_stats)
    clean_model = redact_text(trace.model, total_stats)
    clean_task_id = redact_text(trace.task_id, total_stats)
    prior_redacted = meta_stats.total > 0
    clean_turns: list[TraceTurn] = []
    for turn in trace.turns:
        ts = RedactionStats()
        clean_content = redact_text(turn.content, ts)
        clean_reasoning = redact_text(turn.reasoning, ts)
        clean_tool_name = redact_text(turn.tool_name, ts)
        clean_tmeta = redact_object(dict(turn.metadata), ts)
        clean_calls = tuple(
            ToolCallRecord(
                name=redact_text(tc.name, ts),
                arguments=a
                if isinstance((a := redact_object(dict(tc.arguments), ts)), dict)
                else {"raw": a},
                call_id=tc.call_id,
                output=redact_text(tc.output, ts) if tc.output is not None else None,
                exit_code=tc.exit_code,
                is_error=tc.is_error,
            )
            for tc in turn.tool_calls
        )
        redacted_here = ts.total > 0 or turn.redacted_count > 0
        prior_redacted = prior_redacted or redacted_here
        total_stats.merge(ts)
        clean_turns.append(
            TraceTurn(
                role=turn.role,
                content=clean_content,
                tool_calls=clean_calls,
                tool_call_id=turn.tool_call_id,
                tool_name=clean_tool_name,
                exit_code=turn.exit_code,
                is_error=turn.is_error,
                token_ids=() if redacted_here else turn.token_ids,
                logprobs=() if redacted_here else turn.logprobs,
                prompt_token_ids=() if prior_redacted else turn.prompt_token_ids,
                reasoning=clean_reasoning,
                redacted_count=turn.redacted_count + ts.total,
                metadata=clean_tmeta if isinstance(clean_tmeta, dict) else {},
            )
        )
    if total_stats.total > 0:
        clean_meta["redaction_stats"] = total_stats.to_dict()
    return CapturedTrace(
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
    ), total_stats


def detect_trace_format(path: Path | str) -> str:
    """Detect which supported trace format ``path`` holds."""
    target = Path(path)
    if not target.exists():
        raise ActuatorRefusal(f"Trace path does not exist: {target}", code="refused")
    if target.is_dir():
        raise ActuatorRefusal(
            f"detect_trace_format expects a file, not directory {target}", code="refused"
        )
    if _is_sqlite_file(target):
        return "proxy_sqlite"
    records, _ = _read_json_records(target)
    if not records:
        raise ActuatorRefusal(f"{target}: trace file contains no JSON records.", code="refused")
    return _detect_format_from_records(records, target)


_RECORD_PARSERS = {
    "proxy_jsonl": _parse_proxy_jsonl,
    "atif": _parse_atif,
    "sitrep": _parse_sitrep,
    "claude_code": _parse_claude_code,
    "codex": _parse_codex,
    "opencode": _parse_opencode,
    "pi_hermes": _parse_pi_hermes,
    "otel": _parse_otel,
}


def _load_single_file(
    file_path: Path, *, fmt: str, acl_scope: str, weight_eligible: bool
) -> list[CapturedTrace]:
    resolved = detect_trace_format(file_path) if fmt == "auto" else fmt
    if resolved == "proxy_sqlite":
        return _parse_proxy_sqlite(
            file_path, default_acl_scope=acl_scope, default_weight_eligible=weight_eligible
        )
    parser = _RECORD_PARSERS.get(resolved)
    if parser is None:
        raise ActuatorRefusal(
            (
                f"Unsupported trace format {resolved!r}; expected one of "
                f"{', '.join(SUPPORTED_TRACE_FORMATS)}."
            ),
            code="refused",
        )
    records, _ = _read_json_records(file_path)
    return (
        parser(
            records, file_path, default_acl_scope=acl_scope, default_weight_eligible=weight_eligible
        )
        if records
        else []
    )


def load_traces(
    path: Path | str, format: str = "auto", *, acl_scope: str = "org", weight_eligible: bool = False
) -> list[CapturedTrace]:
    """Load, normalize, and secret-redact agent trajectories from ``path``."""
    fmt = str(format or "auto").strip().lower()
    if fmt not in SUPPORTED_TRACE_FORMATS:
        raise ActuatorRefusal(
            (
                f"Unsupported trace format {format!r}; expected one of "
                f"{', '.join(SUPPORTED_TRACE_FORMATS)}."
            ),
            code="refused",
        )
    validated_acl = _resolve_acl_scope(acl_scope, "org")
    target = Path(path).expanduser()
    if not target.exists():
        raise ActuatorRefusal(f"Trace source does not exist: {target}", code="refused")
    if target.is_file():
        return _load_single_file(
            target, fmt=fmt, acl_scope=validated_acl, weight_eligible=bool(weight_eligible)
        )
    files = sorted(
        p
        for p in target.rglob("*")
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _TRACE_FILE_SUFFIXES
    )
    if not files:
        raise ActuatorRefusal(
            f"No trace files ({', '.join(sorted(_TRACE_FILE_SUFFIXES))}) found under {target}.",
            code="refused",
        )
    return [
        t
        for fp in files
        for t in _load_single_file(
            fp, fmt=fmt, acl_scope=validated_acl, weight_eligible=bool(weight_eligible)
        )
    ]


def _is_failed_trace(trace: CapturedTrace) -> bool:
    return trace.passed is False or (
        trace.passed is None and trace.reward is not None and trace.reward <= 0.0
    )


def _write_hashed_jsonl(out_path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    """Write ``rows`` atomically as UTF-8 JSONL and return ``sha256:...`` digest."""
    payload = b"".join(
        (json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        for row in rows
    )
    atomic_write_bytes(out_path, payload)
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def export_trace_sft_jsonl(
    traces: Sequence[CapturedTrace],
    out_path: Path | str,
    *,
    include_failed: bool = False,
    require_weight_eligible: bool = True,
    allow_public_without_flag: bool = True,
) -> ExportSummary:
    """Export normalized traces to Actuator chat JSONL (``messages`` shape) for SFT."""
    if not traces:
        raise ActuatorRefusal("No traces were provided to export for SFT.", code="refused")
    selected: list[CapturedTrace] = []
    skipped_failed = 0
    for trace in traces:
        _resolve_acl_scope(trace.acl_scope, "org")
        if not include_failed and _is_failed_trace(trace):
            skipped_failed += 1
        else:
            selected.append(trace)
    if not selected:
        raise ActuatorRefusal(
            (
                "No eligible traces remained to export after filtering failed trajectories "
                f"(skipped_failed={skipped_failed})."
            ),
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
            raise ActuatorRefusal(
                (
                    f"Refusing to export {len(ineligible)} non-public trace(s) with "
                    f"weight_eligible=False ({', '.join(ineligible[:5])}) for weight training."
                ),
                code="refused",
                facts={"ineligible_count": len(ineligible), "ineligible_ids": ineligible[:10]},
            )
    shared_acl = intersect_acl_scopes([t.acl_scope for t in selected])
    if shared_acl is None:
        distinct = sorted({t.acl_scope for t in selected})
        raise ActuatorRefusal(
            f"Refusing to mix traces across incompatible ACL scopes ({', '.join(distinct)}).",
            code="refused",
            facts={"acl_scopes": distinct},
        )

    rows = []
    skipped_no_asst = 0
    redactions_total = 0
    formats = set()
    for trace in selected:
        clean, stats = sanitize_trace(trace)
        redactions_total += stats.total
        messages = clean.to_messages()
        if not any(m.get("role") == "assistant" for m in messages):
            skipped_no_asst += 1
            continue
        formats.add(clean.source_format)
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
            (
                "No traces contained an assistant turn suitable for SFT export "
                f"(skipped_no_assistant={skipped_no_asst})."
            ),
            code="refused",
            facts={"skipped_no_assistant": skipped_no_asst},
        )
    dest = Path(out_path)
    return ExportSummary(
        out_path=dest,
        total_input=len(traces),
        exported_count=len(rows),
        skipped_failed=skipped_failed,
        skipped_no_assistant=skipped_no_asst,
        effective_acl_scope=shared_acl,
        source_formats=tuple(sorted(formats)),
        redactions_total=redactions_total,
        sha256=_write_hashed_jsonl(dest, rows),
    )

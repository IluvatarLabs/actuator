"""One set of types for agent traces, the reader for every tool's messages, and ``data`` import."""

from __future__ import annotations

import functools
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from actuator.data.rows import DataRefusal
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import JsonRecord, finite
from actuator.io.atomic import atomic_write_jsonl, iter_jsonl_text_numbered
from actuator.net.redact import redact_mapping
from actuator.proxy.dialects import as_map, as_maps, json_text, parse_request, parse_response
from actuator.recipes.stages import validate_acl_scope

Record = Mapping[str, Any]
Records = Sequence[Record]

TRACE_SCHEMA = "actuator.agent-traces/v1"
JSON_SUFFIXES = (".jsonl", ".ndjson", ".json")
TOOL_KINDS = {
    "shell": r"bash|cmd|exec(?:ute)?_command|local_shell(?:_call)?|run_(?:shell_)?command|sh|"
    r"shell(?:_command)?|terminal",
    "read": r"read|read_file|view_file|cat|file_read",
    "write": r"write|write_file|create_file|file_write|write_to_file|save_file",
    "edit": r"edit|edit_file|str_replace(?:_editor|_based_edit_tool)?|file_edit|"
    r"replace_file_content|multi_?edit",
    "patch": r"apply_patch|patch",
    "delete": r"delete|delete_file|remove_file|rm",
    "find": r"grep|search|glob|ls|find|list_dir",
}
"""What each agent tool calls the few things they all can do."""
_SHELL_EXIT = re.compile(
    r"(?im)^\s*(?:\[\s*)?(?:(?:process|command)\s+)?(?:exit[_\s-]*code|exited with(?: status| code)?)"
    r"\s*(?:[:=]\s*|\s+)(-?\d+)\s*(?:\]\s*)?$",
)
_ERROR_TEXT = re.compile(
    r"(?i)(?:Traceback \(most recent call last\):|\b(?:AssertionError|SyntaxError|IndentationError|"
    r"ModuleNotFoundError|ImportError|FileNotFoundError|PermissionError|CalledProcessError|"
    r"TimeoutError|RuntimeError|TypeError|ValueError|KeyError|NameError|AttributeError|OSError)\b|"
    r"\b(?:command not found|permission denied|no such file or directory|non-zero exit)\b|"
    r"\b(?:fatal|error):\s)",
)
_ROLES = {
    "system": r"system|developer",
    "user": r"user|human",
    "assistant": r"assistant|agent|ai|model|gpt",
    "tool": r"tool|tool_?result|observation|function",
}
_TEXT_BLOCKS = ("text", "input_text", "output_text", "summary_text", "")
_CALL_BLOCKS = ("tool_use", "toolcall", "tool_call", "tool", "tool-invocation")
_RESULT_BLOCKS = ("tool_result", "tool_call_response")
_CALL_IDS = ("tool_call_id", "call_id", "tool_use_id", "source_call_id", "toolCallId", "callID")
_CONVERSATIONS = ("messages", "trajectory", "turns", "conversations", "conversation", "steps")
_WRAPPERS = ("traces", "sessions", "episodes", "items", "records")
CAPTURED_KEYS = {"assistant_text", "turn_id", "parent_turn_id", "completion_token_ids"}
_TOKENS = {
    "token_ids": (int, "completion_token_ids", "token_ids", "output_token_ids"),
    "logprobs": (float, "logprobs", "output_logprobs"),
    "prompt_token_ids": (int, "prompt_token_ids"),
}
_TOKEN_FIELDS = ("prompt_token_ids", "completion_token_ids", "logprobs")
_REPLY_FIELDS = ("assistant_text", "reasoning_text", "tool_calls", *_TOKEN_FIELDS)
_REQUEST_KEYS = ("request_json", "request_body_json", "request_body", "request")
_RESPONSE_KEYS = ("response_json", "response_body_json", "response_body", "response")
_SPAN_KEYS = ("resourceSpans", "resource_spans", "scopeSpans", "scope_spans")
_MARKERS = {*_CONVERSATIONS, *_REQUEST_KEYS, *_RESPONSE_KEYS, *_SPAN_KEYS, "events", "role", "type"}
_OUTCOMES = ("verifier", "evaluation", "eval", "result", "outcome", "metrics", "result_summary")
_PASSED = re.compile(r"pass(?:ed)?|success|succeeded|(?:completed_)?ok")
_SITREP_PASSED = re.compile(r"answer|completed|done|ok|success")
_FAILED = re.compile(
    r"aborted|cancelled|error(?:ed)?|fail(?:ed|ure)?|refusal|rejected|timed_out|timeout"
)


def _chat_call(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    said = {"name": name, "arguments": arguments}
    return {"id": call_id, "type": "function", "function": said}


@dataclass(frozen=True)
class ToolCallRecord(JsonRecord):
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = ""
    output: str | None = None
    exit_code: int | None = None
    is_error: bool = False

    def to_chat_tool_call(self, fallback_index: int = 0) -> dict[str, Any]:
        return _chat_call(self.call_id or f"call_{fallback_index}", self.name, dict(self.arguments))


@dataclass(frozen=True)
class TraceTurn(JsonRecord):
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
        message: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.role == "assistant" and include_tool_calls and self.tool_calls:
            message["tool_calls"] = [
                call.to_chat_tool_call(index) for index, call in enumerate(self.tool_calls)
            ]
        elif self.role == "tool":
            named = {"tool_call_id": self.tool_call_id, "name": self.tool_name}
            message.update({key: value for key, value in named.items() if value})
        return message


@dataclass(frozen=True)
class CapturedTrace(JsonRecord):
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
        if self.passed is None and self.reward is not None:
            object.__setattr__(self, "passed", self.reward > 0)

    def to_messages(self, *, include_tool_calls: bool = True) -> list[dict[str, Any]]:
        return [turn.to_chat_message(include_tool_calls=include_tool_calls) for turn in self.turns]


def pick(record: Record, *names: str) -> Any:
    for name in names:
        value = record.get(name)
        if value is not None and value != "":
            return value
    return None


_SAID = {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}


def as_bool(value: Any) -> bool | None:
    return None if value is None else _SAID.get(str(value).strip().lower())


def as_number(value: Any, kind: type[int] | type[float] = float) -> Any:
    if value is None or isinstance(value, bool):
        return None
    try:
        return kind(value)
    except (TypeError, ValueError):
        return None


def parse_json(value: Any) -> Any:
    if isinstance(value, str) and value.strip()[:1] in ("{", "["):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def content_text(content: Any) -> str:
    if isinstance(content, Mapping):
        if content.keys().isdisjoint(("text", "content")):
            return json.dumps(content, ensure_ascii=False, sort_keys=True)
        return content_text(pick(content, "text", "content"))
    if isinstance(content, (list, tuple)):
        shown = (*_TEXT_BLOCKS, *_RESULT_BLOCKS)
        parts = [{"type": "text", "text": c} if isinstance(c, str) else c for c in content]
        kept = [part for part in as_maps(parts) if part.get("type", "") in shown]
        return "\n".join(filter(None, map(content_text, kept)))
    return "" if content is None else str(content)


def unwrap_reply(reply: Any, exit_code: int | None) -> tuple[Any, int | None]:
    wrapped = as_map(parse_json(reply))
    for box in (wrapped, as_map(wrapped.get("metadata")), as_map(wrapped.get("details"))):
        if exit_code is None:
            exit_code = as_number(pick(box, "exit_code", "exitCode", "returncode"), int)
        if exit_code is None and as_bool(pick(box, "is_error", "isError")):
            exit_code = 1
    said = pick(wrapped, "output", "stdout", "text", "content")
    return reply if said is None else str(said), exit_code


def _numbers(value: Any, kind: type[int] | type[float]) -> tuple[Any, ...]:
    value = parse_json(value)
    if isinstance(value, Mapping):
        value = value.get("content")
    if not isinstance(value, (list, tuple)):
        return ()
    found = [as_number(v.get("logprob") if isinstance(v, Mapping) else v, kind) for v in value]
    return () if None in found else tuple(found)


def _named(name: str, table: Mapping[str, str]) -> str:
    name = name.strip().lower()
    return next((kind for kind, names in table.items() if re.fullmatch(names, name)), "")


@functools.lru_cache(maxsize=1024)
def tool_kind(name: str) -> str:
    return _named(name, TOOL_KINDS)


@functools.lru_cache(maxsize=1024)
def _role(name: str) -> str:
    return _named(name, _ROLES)


def _shell_exit_code(text: str, tool_name: str) -> int | None:
    found = _SHELL_EXIT.search(text) if tool_kind(tool_name) == "shell" else None
    return int(found[1]) if found else None


def is_tool_error_turn(turn: TraceTurn) -> bool:
    if turn.is_error or turn.exit_code or any(c.is_error or c.exit_code for c in turn.tool_calls):
        return True
    if (
        turn.role != "tool"
        or turn.exit_code == 0
        or turn.metadata.get("explicit_is_error") is False
        or tool_kind(turn.tool_name) in ("read", "write", "edit", "patch", "find")
    ):
        return False
    return bool(_shell_exit_code(turn.content, turn.tool_name) or _ERROR_TEXT.search(turn.content))


def read_calls(raw: Any, first: int = 0) -> list[ToolCallRecord]:
    items = parse_json(raw)
    calls: list[ToolCallRecord] = []
    for index, item in enumerate(items if isinstance(items, (list, tuple)) else (), first):
        call = as_map(as_map(item).get("tool_call")) or as_map(item)
        function = as_map(call.get("function")) or call
        name = str(pick(function, "name", "function_name", "tool") or "").strip()
        arguments = parse_json(pick(function, "arguments", "input", "args"))
        if not isinstance(arguments, Mapping):
            arguments = {} if arguments is None else {"raw": arguments}
        call_id = str(pick(call, "id", *_CALL_IDS) or f"call_{index}")
        said = None if call.get("output") is None else str(call["output"])
        ended = (as_number(call.get("exit_code"), int), bool(call.get("is_error")))
        if name:
            calls.append(ToolCallRecord(name, dict(arguments), call_id, said, *ended))
    return calls


def _read_result(result: Record, text: str, names: Mapping[str, str]) -> TraceTurn:
    call_id = str(pick(result, *_CALL_IDS, "id") or "")
    name = str(pick(result, "tool_name", "name", "toolName") or names.get(call_id, ""))
    said_error = as_bool(pick(result, "is_error", "isError"))
    exit_code = as_number(result.get("exit_code"), int)
    if exit_code is None and said_error is not False:
        exit_code = _shell_exit_code(text, name)
    metadata = dict(as_map(result.get("metadata")))
    if said_error is False:
        metadata["explicit_is_error"] = False
    call = {"tool_call_id": call_id, "tool_name": name, "exit_code": exit_code}
    broke = bool(said_error or exit_code)
    hidden = as_number(pick(result, "raw_redacted_count", "redacted_count"), int) or 0
    return TraceTurn("tool", text, **call, is_error=broke, redacted_count=hidden, metadata=metadata)


def _read_opencode_part(part: Record, fallback_id: str) -> list[Any]:
    state = as_map(part.get("state"))
    given = pick(state, "input") or part.get("input")
    calls = read_calls([{"callID": fallback_id, **part, "input": given}])
    if not calls:
        return []
    text = str(pick(state, "output", "error") or "")
    ended = {
        "call_id": calls[0].call_id,
        "name": calls[0].name,
        "exit_code": pick({**state, **as_map(state.get("metadata"))}, "exit", "exit_code"),
        "is_error": state.get("status") == "error" or bool(state.get("error")),
    }
    result = _read_result(ended, text, {})
    seen = {"exit_code": result.exit_code, "is_error": result.is_error}
    has_result = bool(text) or state.get("status") in ("completed", "error")
    return [replace(calls[0], output=text or None, **seen), *([result] if has_result else [])]


def _read_message(message: Record, names: dict[str, str], speaker: str) -> list[TraceTurn]:
    for wrapper in ("data", "message"):
        if wrapper in message and isinstance(message[wrapper], Mapping):
            message = {**message, wrapper: None, **message[wrapper]}
    said_role = str(pick(message, "role", "from", "speaker", "source", "type") or "")
    role = _role(said_role) or speaker or "user"
    body = pick(message, "parts", "content", "value", "text", "message")
    calls = []
    texts = []
    thoughts = [str(pick(message, "reasoning", "reasoning_text", "reasoning_content") or "")]
    results = []
    for block in body if isinstance(body, list) else [content_text(body)]:
        kind = str(as_map(block).get("type") or "").lower()
        if isinstance(block, str):
            texts.append(block)
        elif not isinstance(block, Mapping):
            continue
        elif kind in _TEXT_BLOCKS and "state" not in block:
            texts.append(str(pick(block, "text", "content") or ""))
        elif kind in ("thinking", "reasoning"):
            thoughts.append(str(pick(block, "thinking", "text") or ""))
        elif kind in _RESULT_BLOCKS:
            text = content_text(pick(block, "content", "response", "result"))
            results.append(_read_result(block, text, names))
        elif "state" in block:
            found = _read_opencode_part(block, f"call_{len(calls)}")
            calls += found[:1]
            results += found[1:]
        elif kind in _CALL_BLOCKS:
            calls += read_calls([block], len(calls))
    told = {call.call_id for call in calls}
    listed = read_calls(pick(message, "tool_calls_json", "tool_calls"), len(calls))
    calls += [call for call in listed if call.call_id not in told]
    names.update({call.call_id: call.name for call in calls})
    text = "\n".join(filter(None, texts))
    if results and not text.strip() and not calls:
        return results
    if role == "tool":
        return [*results, _read_result(message, text, names)]
    redacted = as_number(pick(message, "raw_redacted_count", "redacted_count"), int) or 0
    captured: dict[str, Any] = {}
    if not redacted and not as_bool(message.get("truncated")):
        for name, (number, *spellings) in _TOKENS.items():
            found = pick(message, *spellings)
            if found is not None:
                captured[name] = _numbers(found, number)
    kept = {"redacted_count": redacted, "metadata": dict(as_map(message.get("metadata")))}
    reasoning = "\n".join(filter(None, thoughts))
    turn = TraceTurn(role, text, tuple(calls), reasoning=reasoning, **kept, **captured)
    return [turn, *results] if role == "assistant" else [*results, turn]


def read_turns(
    messages: Any, names: dict[str, str] | None = None, *, speaker: str = ""
) -> list[TraceTurn]:
    names = {} if names is None else names
    if speaker and isinstance(messages, list):
        messages = [{"content": m} if isinstance(m, str) else m for m in messages]
    return [
        turn for message in as_maps(messages) for turn in _read_message(message, names, speaker)
    ]


def read_chat(messages: Any, *, speaker: str = "") -> list[dict[str, Any]]:
    chat = [turn.to_chat_message() for turn in read_turns(messages, speaker=speaker)]
    chat = [m for m in chat if m["content"].strip() or m.get("tool_calls")]
    for call in (call for message in chat for call in message.get("tool_calls", ())):
        arguments = json.dumps(call["function"]["arguments"], ensure_ascii=False, sort_keys=True)
        call["function"]["arguments"] = arguments
    return chat


def read_exchange(row: Record) -> list[Record] | None:
    reply = {name: pick(row, f"{name}_json", name) for name in _REPLY_FIELDS}
    request = parse_json(pick(row, "messages_json", "messages"))
    captured = isinstance(request, list) and not CAPTURED_KEYS.isdisjoint(row)
    if captured or pick(row, "messages_json", "assistant_text", "tool_calls_json") is not None:
        reply["reasoning_text"] = pick(row, "reasoning_text", "reasoning")
        reply["metadata"] = parse_json(pick(row, "metadata_json", "metadata"))
    elif pick(row, *_REQUEST_KEYS, *_RESPONSE_KEYS) is not None:
        sent = as_map(parse_json(pick(row, *_REQUEST_KEYS)))
        received = as_map(parse_json(pick(row, *_RESPONSE_KEYS)))
        path = "/v1/messages" if "system" in sent else "/v1/chat/completions"
        request = parse_request("/v1/responses" if "input" in sent else path, sent).messages
        answer = parse_response("openai_chat" if "choices" in received else "anthropic", received)
        reply = {name: value or getattr(answer, name) for name, value in reply.items()}
    else:
        return None
    messages = as_maps(request)
    hidden = pick(row, "raw_redacted_count", "redacted_count")
    said = ("assistant_text", "reasoning_text", "tool_calls", "completion_token_ids")
    if any(parse_json(reply[name]) for name in said):
        labels = {"truncated": row.get("truncated"), "raw_redacted_count": hidden}
        text = {"role": "assistant", "content": reply["assistant_text"]}
        return [*messages, {**text, **reply, **labels}]
    if hidden and messages:
        messages[-1] = {**messages[-1], "raw_redacted_count": hidden}
    return messages


def read_json_records(path: Path, *, strict: bool = False) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ActuatorRefusal(f"{path}: cannot read trace file as UTF-8: {exc}") from None
    found: list[Any] = []
    whole = path.suffix.lower() == ".json" or text.lstrip().startswith("[")
    try:
        document = json.loads(text) if whole and text.strip() else None
        if isinstance(document, Mapping) and not _MARKERS & document.keys():
            lists = (document[key] for key in _WRAPPERS if isinstance(document.get(key), list))
            document = next(lists, document)
        if whole:
            found = document if isinstance(document, list) else [document or {}]
    except ValueError as exc:
        if strict and path.suffix.lower() == ".json":
            raise ActuatorRefusal(f"{path}: invalid JSON: {exc}") from None
        whole = False
    for number, line in iter_jsonl_text_numbered("" if whole else text):
        try:
            found.append(json.loads(line))
        except ValueError as exc:
            raise ActuatorRefusal(f"{path}: line {number} is not valid JSON: {exc}") from None
    wrong = next((i for i, record in enumerate(found) if not isinstance(record, dict)), None)
    if strict and wrong is not None:
        raise ActuatorRefusal(f"{path}[{wrong}]: trace entry must be a JSON object")
    return [record for record in found if isinstance(record, dict) and record]


def load_trace_records(input_path: str | Path) -> list[dict[str, Any]]:
    path = Path(input_path).expanduser()
    if not path.exists():
        raise DataRefusal(f"{path}: trace file or directory not found")
    files = [path]
    if path.is_dir():
        files = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in JSON_SUFFIXES
        )
        if not files:
            raise DataRefusal(f"{path}: contains no .jsonl, .ndjson, or .json trace files")
    elif path.suffix.lower() not in JSON_SUFFIXES:
        raise DataRefusal(
            f"{path}: expected a .jsonl, .ndjson, or .json agent trace file, not "
            f"{path.suffix or 'no extension'}"
        )
    read = ((file, record) for file in files for record in read_json_records(file, strict=True))
    records = [{"_source_file": file.name, **record} for file, record in read]
    if not records:
        raise DataRefusal(f"{path}: contains no trace records")
    return records


def _read_outcome(record: Record, min_reward: float) -> tuple[bool | None, float | None]:
    boxes = [record]
    level = boxes
    for _ in range(3):
        next_level = []
        for box in level:
            for k in (*_OUTCOMES, "metadata"):
                sub = box.get(k)
                if isinstance(sub, Mapping):
                    next_level.append(sub)
        level = next_level
        boxes = boxes + level
    flags = {b.get(k) for b in boxes for k in ("passed", "success", "ok", "is_success", "solved")}
    words: set[str] = set()
    for b in boxes:
        for k in ("status", "outcome", "verdict", "result"):
            v = b.get(k)
            if isinstance(v, str):
                words.add(v.strip().lower())
    scores = [
        float(b[k])
        for b in boxes
        for k in ("reward", "final_reward", "verifier_reward", "score")
        if isinstance(b.get(k), (int, float)) and not isinstance(b[k], bool)
    ]
    rewards = [s for s in scores if math.isfinite(s)]
    reward = min(rewards) if rewards else None
    if (
        any(f is False for f in flags)
        or any(map(_FAILED.fullmatch, words))
        or len(rewards) < len(scores)
    ):
        return False, reward
    if reward is not None:
        return reward >= min_reward, reward
    if any(f is True for f in flags) or any(map(_PASSED.fullmatch, words)):
        return True, None
    return None, None


def _conversation(record: Record) -> list[dict[str, Any]]:
    raw = read_exchange(record)
    if raw is None:
        raw = next((record[k] for k in _CONVERSATIONS if record.get(k)), [])
    choices = record.get("choices")
    if isinstance(choices, list) and choices:
        raw = [*raw, choices[0]]
    msgs = read_chat(raw)
    system = content_text(record.get("system")).strip()
    if system and (not msgs or msgs[0]["role"] != "system"):
        msgs.insert(0, {"role": "system", "content": system})
    return msgs


def is_sitrep_stream(records: Records) -> bool:
    kinds = {str(r.get("type")) for r in records}
    owned = any(r.get("type") == "row" and pick(r, "sessionId", "session_id") for r in records)
    return kinds <= {"session", "row", "feedback", "issue"} and ("session" in kinds or owned)


def named(value: Any) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def moment(value: Any) -> datetime | None:
    try:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return datetime.fromtimestamp(value / 1000 if abs(value) > 1e11 else value, UTC)
        parsed = datetime.fromisoformat(str(value).strip())
    except (OverflowError, OSError, ValueError):
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def iso(value: datetime | None) -> str | None:
    return None if value is None else value.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _sitrep_session(session_id: str, held: Record) -> dict[str, Any]:
    session = held["session"]
    feedback = held["feedback"] or [f for f in session.get("feedback") or () if as_map(f)]
    messages = []
    model = named(session.get("model"))
    last_end = None
    used = Counter()
    rows = sorted(
        held["row"],
        key=lambda r: [
            math.inf if n is None else n for n in (as_number(r.get("seq")), as_number(r.get("t0")))
        ],
    )
    for index, row in enumerate(rows):
        text = as_map(row.get("text"))
        kind = row.get("kind")
        if kind == "turn":
            if named(text.get("prompt")):
                messages.append({"role": "user", "content": text["prompt"]})
            last_end = named(row.get("end")) or last_end
        elif kind == "request":
            model = model or named(row.get("model"))
            tokens = as_map(row.get("tokens"))
            used.update({k: int(tokens[k]) for k in ("input", "output") if finite(tokens.get(k))})
            reply = pick(text, "message", "response", "output")
            if named(reply):
                messages.append({"role": "assistant", "content": reply})
        elif kind == "tool":
            call_id = str(row.get("id") or f"call_{index}")
            name = str(row.get("tool") or "tool")
            if str(pick(text, "input") or "").strip():
                if not messages or messages[-1]["role"] != "assistant":
                    messages.append({"role": "assistant", "content": ""})
                call = _chat_call(call_id, name, json_text(text["input"]))
                messages[-1].setdefault("tool_calls", []).append(call)
            if str(pick(text, "output") or "").strip():
                res = {"role": "tool", "name": name, "tool_call_id": call_id}
                messages.append({**res, "content": json_text(text["output"])})
    scores = {}
    expected = {}
    for note in feedback:
        key = str(note.get("key") or "").strip()
        if not key:
            continue
        expected.setdefault(key, None)
        if finite(note.get("score")):
            scores[key] = expected[key] = float(note["score"])
        value = note.get("value")
        if named(value):
            expected[key] = {"true": True, "false": False}.get(value.strip().lower(), value)
        elif isinstance(value, bool) or finite(value):
            expected[key] = value
    end = (named(session.get("endReason")) or last_end or "").lower()
    cost = session.get("costUsd")
    labels = {
        "name": session.get("name"),
        "machine_name": session.get("machineName"),
        "end_reason": end,
        "tags": list(expected),
    }
    extra: dict[str, Any] = {
        "timestamp": iso(moment(pick(session, "startedAt", "endedAt"))),
        "expected_output": {k: v for k, v in expected.items() if v is not None} or None,
        "reward": min(scores.values()) if scores else None,
        "_source_file": session.get("_source_file"),
    }
    if _SITREP_PASSED.fullmatch(end) or _FAILED.fullmatch(end):
        extra["passed"] = bool(_SITREP_PASSED.fullmatch(end))
        extra["status"] = "passed" if extra["passed"] else "failed"
    return {
        "id": session_id,
        "session_id": session_id,
        "messages": messages,
        "metadata": {
            "session_id": session_id,
            "model": model,
            "provider": str(session.get("provider") or "sitrep"),
            "project": named(session.get("project")),
            **{k: v for k, v in labels.items() if v},
        },
        "scores": scores,
        "metrics": {
            "cost_usd": float(cost) if finite(cost) else None,
            "input_tokens": used.get("input"),
            "output_tokens": used.get("output"),
        },
        **{k: v for k, v in extra.items() if v is not None},
    }


def reconstruct_sitrep_sessions(records: Records) -> list[dict[str, Any]]:
    sessions: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        kind = str(record.get("type"))
        owner = (
            pick(record, "id", "sessionId") or f"sitrep-{index}"
            if kind == "session"
            else pick(record, "sessionId", "session_id")
        )
        if owner and kind in ("session", "row", "feedback"):
            held = sessions.setdefault(str(owner), {"session": {}, "row": [], "feedback": []})
            if kind == "session":
                held[kind].update(record)
            else:
                held[kind].append(record)
    return [_sitrep_session(session_id, held) for session_id, held in sessions.items()]


_CONVERT_KEYS = (
    "rejected_failed",
    "rejected_unknown_outcome",
    "rejected_invalid",
    "rejected_leaked",
    "redacted_rows",
    "rows_with_encrypted_reasoning",
    "encrypted_reasoning_blocks_detected",
    "encrypted_reasoning_blocks_stripped",
)


def convert_traces(
    records: Records,
    *,
    min_reward: float = 1.0,
    redact_secrets: bool = True,
    drop_leaked: bool = False,
    strip_reasoning_blobs: bool = True,
    source: str = "traces",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Training rows from the traces that passed, and a count of what was dropped or cleaned."""
    from actuator.data.quality import PII_CATEGORIES, strip_encrypted_reasoning_blocks

    if is_sitrep_stream(records):
        records = reconstruct_sitrep_sessions(records)
    kept = []
    counts = dict.fromkeys(_CONVERT_KEYS, 0)
    pii = Counter(dict.fromkeys(PII_CATEGORIES, 0))
    for index, record in enumerate(records):
        passed, reward = _read_outcome(record, min_reward)
        if not passed:
            counts["rejected_unknown_outcome" if passed is None else "rejected_failed"] += 1
            continue
        shown, blobs = strip_encrypted_reasoning_blocks(record)
        stripped = blobs if strip_reasoning_blobs else 0
        counts["rows_with_encrypted_reasoning"] += bool(blobs)
        counts["encrypted_reasoning_blocks_detected"] += blobs
        counts["encrypted_reasoning_blocks_stripped"] += stripped
        messages = _conversation(shown if stripped else record)
        if not {"user", "assistant"} <= {m["role"] for m in messages}:
            counts["rejected_invalid"] += 1
            continue
        clean, leaks = redact_mapping(messages, redact_pii=True, redact_sensitive_fields=False)
        leaks = {"api_key" if k == "api_secret" else k: n for k, n in leaks.items()}
        pii.update(leaks)
        if leaks and drop_leaked:
            counts["rejected_leaked"] += 1
            continue
        if leaks and redact_secrets:
            messages = clean
            counts["redacted_rows"] += 1
        trace_id = pick(record, "episode_id", "trace_id", "run_id", "id") or f"trace-{index}"
        prov = {
            "source": str(record.get("_source_file") or source),
            "trace_index": index,
            "trace_id": str(trace_id),
            "passed": True,
            "secrets_redacted": bool(leaks and redact_secrets),
            "encrypted_reasoning_stripped": stripped > 0,
            **({} if reward is None else {"reward": reward}),
        }
        kept.append({"messages": messages, "provenance": prov})
    return kept, {
        "schema": TRACE_SCHEMA,
        "source": str(source),
        "total_traces": len(records),
        "kept": len(kept),
        **counts,
        "pii_counts": dict(pii),
        "total_pii_findings": pii.total(),
        "strip_reasoning_blobs": bool(strip_reasoning_blobs),
        "min_reward": min_reward,
        "redact_secrets": bool(redact_secrets),
        "drop_leaked": bool(drop_leaked),
    }


def import_traces(input_path: str | Path, out_path: str | Path, **options: Any) -> dict[str, Any]:
    """Convert a trace file or folder into a training file; options as ``convert_traces`` takes."""
    target = Path(out_path).expanduser()
    if target.is_dir():
        raise DataRefusal(
            f"{target}: --out must be a file path, not an existing directory (e.g. "
            f"{target / 'traces.jsonl'})"
        )
    records = load_trace_records(input_path)
    kept, summary = convert_traces(records, source=str(input_path), **options)
    if not kept:
        unk = summary["rejected_unknown_outcome"]
        hint = (
            f"; {unk} trace(s) had unknown outcome (neither passed nor failed — label or grade "
            "them before importing)"
            if unk
            else ""
        )
        raise DataRefusal(
            f"{input_path}: 0 passing usable traces kept out of {len(records)} (failed: "
            f"{summary['rejected_failed']}, unknown_outcome: {unk}, invalid: "
            f"{summary['rejected_invalid']}, leaked/dropped: {summary['rejected_leaked']})"
            f"{hint}; no output file was written"
        )
    try:
        atomic_write_jsonl(target, kept)
    except OSError as exc:
        raise DataRefusal(f"{target}: could not write trace output file: {exc}") from None
    return {**summary, "out": str(target)}

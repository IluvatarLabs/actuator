"""Read any agent tool's traces into one form, remove secrets, keep ACLs, and export for SFT."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import groupby
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.harness._traces_records import (
    CAPTURED_KEYS,
    JSON_SUFFIXES,
    CapturedTrace,
    Record,
    Records,
    TraceTurn,
    as_bool,
    as_number,
    content_text,
    is_sitrep_stream,
    parse_json,
    pick,
    read_exchange,
    read_json_records,
    read_turns,
    reconstruct_sitrep_sessions,
    unwrap_reply,
)
from actuator.harness.contracts import JsonRecord
from actuator.io.atomic import atomic_write_jsonl
from actuator.io.safe_tree import scan_regular_tree, sha256_file
from actuator.proxy.dialects import as_map, as_maps, responses_call_parts
from actuator.proxy.redact import RedactionStats, redact_object
from actuator.proxy.store import ProxyStore, reconstruct_turn_branches
from actuator.recipes.stages import intersect_acl_scopes, is_public_acl_scope, validate_acl_scope

_TRACE_SUFFIXES = (*JSON_SUFFIXES, ".db", ".sqlite", ".sqlite3")
_SQLITE_MAGIC = b"SQLite format 3\x00"
_CODEX_CALLS = ("function_call", "custom_tool_call", "local_shell_call")
_CODEX_RESULTS = tuple(f"{kind}_output" for kind in _CODEX_CALLS)
_CODEX_ITEMS = ("message", "reasoning", *_CODEX_CALLS, *_CODEX_RESULTS)
_CODEX_KINDS = ("session_meta", "response_item", "event_msg", "turn_context", *_CODEX_ITEMS[2:])
_SESSION_HEADERS = ("session", "session_start")
_LABELLED = ("extra", "agent", "message", "messages", "turns", "steps")
_OTEL_NAMES = ("gen_ai.", "llm.input_messages.", "llm.output_messages.", "llm.model_name")
_OTEL_EVENT = re.compile(r"gen_ai\.(?:choice|(system|user|assistant|tool)\.message)", re.I)
_OTEL_LISTS = (
    ("gen_ai.prompt", "user"),
    ("llm.input_messages", "user"),
    ("gen_ai.completion", "assistant"),
    ("llm.output_messages", "assistant"),
)
_OTEL_LABELS = dict(
    harness=("actuator.harness", "gen_ai.agent.name", "openinference.project.name", "service.name"),
    model=("gen_ai.response.model", "gen_ai.request.model", "llm.model_name", "model"),
    task_id=("actuator.task_id", "task.id", "task_id"),
    acl_scope=("actuator.acl_scope",),
    weight_eligible=("actuator.weight_eligible",),
)
_OTEL_PASSED = ("actuator.passed", "eval.passed", "test.passed", "passed")
_OTEL_REWARD = ("actuator.reward", "eval.score", "reward")


@dataclass
class _Session:
    trace_id: str
    harness: str = ""
    model: str = ""
    task_id: str = ""
    passed: bool | None = None
    reward: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    labelled: list[Record] = field(default_factory=list)
    turns: list[TraceTurn] = field(default_factory=list)
    _heard: list[tuple[Record, list[TraceTurn]]] = field(default_factory=list)
    _names: dict[str, str] = field(default_factory=dict)

    def note(self, record: Record) -> None:
        details = as_map(parse_json(pick(record, "metadata_json", "metadata")))
        self.labelled.append(record)
        self.metadata.update(details)
        if record.get("cwd"):
            self.metadata.setdefault("cwd", str(record["cwd"]))
        for src in (record, details) if details else (record,):
            self.harness = self.harness or str(pick(src, "harness", "agent", "client") or "")
            self.model = self.model or str(pick(src, "model", "model_name", "modelId") or "")
            self.task_id = self.task_id or str(pick(src, "task_id", "task") or "")
        for src in (details, record) if details else (record,):
            passed = as_bool(pick(src, "passed", "success", "resolved"))
            reward = as_number(pick(src, "reward", "score"))
            self.passed = self.passed if passed is None else passed
            self.reward = self.reward if reward is None else reward

    def hear(self, messages: Sequence[Record]) -> list[TraceTurn]:
        last = self._heard
        self._heard = [
            last[at]
            if at < len(last) and last[at][0] == message
            else (message, read_turns([message], self._names))
            for at, message in enumerate(messages)
        ]
        return [turn for _, turns in self._heard for turn in turns]

    def add_history(self, turns: Sequence[TraceTurn], start: int = 0) -> bool:
        known_turns = len(self.turns)
        shared = start
        for known, again in zip(self.turns[start:], turns):
            if not _same(known, again):
                break
            call_id = known.tool_call_id or again.tool_call_id
            name = known.tool_name or again.tool_name
            if (call_id, name) != (known.tool_call_id, known.tool_name):
                self.turns[shared] = replace(known, tool_call_id=call_id, tool_name=name)
            shared += 1
        new = turns[shared - start :]
        self.turns.extend(new)
        return not known_turns or (
            shared == known_turns and bool(new) and new[0].role != "assistant"
        )

    def finish(self, source_format: str, path: Path, scope: str, eligible: bool) -> CapturedTrace:
        scopes = [_checked_scope(g) for g in _labels(self.labelled, "acl_scope")]
        shared = intersect_acl_scopes(scopes) if scopes else scope
        if shared is None:
            raise ActuatorRefusal(
                f"Refusing to load {path} (trace {self.trace_id}) with incompatible ACL scopes "
                f"({', '.join(sorted(set(scopes)))}). Keep tenant and group scopes strictly "
                "separated."
            )
        said = [f for f in map(as_bool, _labels(self.labelled, "weight_eligible")) if f is not None]
        read = {k: v for k, v in vars(self).items() if k[0] != "_" and k != "labelled"}
        read |= {"turns": tuple(self.turns), "acl_scope": shared}
        read["weight_eligible"] = all(said) if said else eligible
        return sanitize_trace(CapturedTrace(source_format=source_format, **read))[0]


def _same(one: TraceTurn, other: TraceTurn) -> bool:
    if one is other or one.role != other.role or one.content != other.content:
        return one is other
    ours, theirs = ([(c.name, c.arguments) for c in t.tool_calls] for t in (one, other))
    return ours == theirs


def _checked_scope(scope: Any) -> str:
    try:
        return validate_acl_scope(str(scope))
    except ValueError as exc:
        raise ActuatorRefusal(str(exc)) from None


def _labels(records: Any, name: str) -> Iterator[Any]:
    for record in records if isinstance(records, list) else [records]:
        if isinstance(record, Mapping):
            value = pick(record, name)
            if value is not None:
                yield value
            for key in _LABELLED:
                if key in record:
                    yield from _labels(record[key], name)


def _clean(record: Any, names: Sequence[str], stats: RedactionStats) -> Any:
    before = stats.total
    clean = {n: redact_object(getattr(record, n), stats) for n in names if getattr(record, n)}
    return record if stats.total == before else replace(record, **clean)


def sanitize_trace(trace: CapturedTrace) -> tuple[CapturedTrace, RedactionStats]:
    total = RedactionStats()
    metadata = redact_object(trace.metadata, total)
    leaked = total.total > 0
    turns: list[TraceTurn] = []
    for turn in trace.turns:
        stats = RedactionStats()
        calls = [_clean(call, ("name", "arguments", "output"), stats) for call in turn.tool_calls]
        clean = _clean(turn, ("content", "tool_name", "reasoning", "metadata"), stats)
        if stats.total:
            clean = replace(clean, tool_calls=tuple(calls))
            total.merge_counts(stats.by_kind)
        removed = turn.redacted_count + stats.total
        if removed:
            clean = replace(clean, token_ids=(), logprobs=(), redacted_count=removed)
        leaked = leaked or removed > 0
        spelled = leaked and clean.prompt_token_ids
        turns.append(replace(clean, prompt_token_ids=()) if spelled else clean)
    if total.total:
        metadata["redaction_stats"] = {"total": total.total, "by_kind": dict(total.by_kind)}
    trace = _clean(trace, ("trace_id", "harness", "model", "task_id"), total)
    return replace(trace, turns=tuple(turns), metadata=metadata), total


def _otel_value(value: Any) -> Any:
    if not isinstance(value, Mapping) or len(value) != 1:
        return value
    kind, inner = next(iter(value.items()))
    kind = kind.replace("_", "").lower()
    if kind == "arrayvalue":
        return [_otel_value(i) for i in as_map(inner).get("values") or ()]
    if kind == "kvlistvalue":
        return _otel_attributes(as_map(inner).get("values"))
    if kind == "intvalue":
        return as_number(inner, int)
    return inner if kind in ("stringvalue", "boolvalue", "doublevalue") else value


def _otel_attributes(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return {str(k): _otel_value(v) for k, v in raw.items()}
    pairs = [as_map(i) for i in raw] if isinstance(raw, list) else []
    return {str(p["key"]): _otel_value(p.get("value")) for p in pairs if "key" in p}


def _format_clue(r: Record) -> tuple[int, str]:
    kind = str(r.get("type") or "")
    msg = as_map(r.get("message"))
    steps = r.get("steps")
    msgs = r.get("messages")
    marks = f"{r.get('schema') or ''} {r.get('source') or ''}".lower()
    if str(r.get("schema_version") or "").upper().startswith("ATIF") or (
        isinstance(steps, list) and steps and "source" in as_map(steps[0])
    ):
        return 0, "atif"
    if isinstance(r.get("info"), Mapping) and isinstance(msgs, list):
        if not msgs or {"parts", "info"} & as_map(msgs[0]).keys():
            return 1, "opencode"
    if kind in _CODEX_KINDS:
        return 2, "codex"
    if (
        re.search("actuator[._-]proxy", marks)
        or {"proxy_version", "turn_id", "parent_turn_id"} & {*r, *msg}
        or (msg and {"raw_redacted_count", "redacted_count", "truncated"} & r.keys())
    ):
        return 4, "proxy_jsonl"
    if kind in ("session", "model_change", "compaction") or (kind == "message" and msg):
        return 5, "pi_hermes"
    if kind in ("user", "assistant", "system", "summary", "progress") and (
        "sessionId" in r or "parentUuid" in r or "role" in msg
    ):
        return 5, "claude_code"
    if "sitrep_version" in r or "trajectory_id" in r or "sitrep" in marks:
        return 5, "sitrep"
    names = [*r, *_otel_attributes(r.get("attributes"))]
    has_span = (
        pick(r, "spanId", "span_id") is not None and pick(r, "traceId", "trace_id") is not None
    )
    if (
        pick(r, "resourceSpans", "resource_spans", "scopeSpans", "scope_spans")
        or any(n.startswith((*_OTEL_NAMES, "openinference.")) for n in names)
        or (has_span and {"attributes", "events", "parentSpanId", "parent_span_id"} & r.keys())
    ):
        return 6, "otel"
    turn_ev = kind in ("session_start", "turn")
    if (
        any(isinstance(r.get(k), list) for k in ("messages", "turns"))
        or ("session_id" in r and not turn_ev)
        or pick(r, "request", "response", "request_json", "response_json") is not None
    ):
        return 7, "proxy_jsonl"
    named = str(pick(r, "harness", "agent") or "").lower() in ("pi", "hermes")
    if named or turn_ev or ("role" in r and {"content", "tool_calls"} & r.keys()):
        return 8, "pi_hermes"
    return 9, ""


def _detect(path: Path) -> tuple[str, list[dict[str, Any]]]:
    with path.open("rb") as stream:
        if stream.read(len(_SQLITE_MAGIC)) == _SQLITE_MAGIC:
            return "proxy_sqlite", []
    records = read_json_records(path)
    if not records:
        raise ActuatorRefusal(f"{path}: trace file contains no JSON records.")
    rank, found = min(map(_format_clue, records), key=lambda clue: clue[0])
    pi_headers = all(r.get("type") == "session" and "version" in r for r in records)
    if rank > 2 and is_sitrep_stream(records) and not pi_headers:
        return "sitrep", records
    if not found:
        raise ActuatorRefusal(
            f"{path}: unable to detect trace format from keys "
            f"[{', '.join(sorted(records[0])[:10])}]. Pass an explicit format from "
            f"{', '.join(SUPPORTED_TRACE_FORMATS[1:])}."
        )
    return found, records


def _atif(records: Records, path: Path) -> Iterator[_Session]:
    for i, r in enumerate(records):
        if not isinstance(r.get("steps"), list):
            continue
        agent = as_map(r.get("agent"))
        extra = as_map(r.get("extra"))
        tid = pick(r, "session_id", "trajectory_id", "trace_id")
        s = _Session(str(tid or f"{path.stem}_{i}"))
        s.note({**extra, **as_map(r.get("final_metrics")), "metadata": None})
        names = {"harness": agent.get("name"), "model": agent.get("model_name")}
        s.note({**r, **{k: v for k, v in names.items() if v}})
        if r.get("schema_version"):
            s.metadata["schema_version"] = r["schema_version"]
        if extra:
            s.metadata["extra"] = dict(extra)
        msgs: list[Record] = []
        for step in as_maps(r["steps"]):
            msgs.append({**as_map(step.get("metrics")), **as_map(step.get("extra")), **step})
            res = as_maps(as_map(step.get("observation")).get("results"))
            msgs += [{**item, "role": "tool"} for item in res]
        s.turns = read_turns(msgs)
        yield s


def _sitrep(records: Records, path: Path) -> Iterator[_Session]:
    headers = {str(pick(r, "id", "sessionId")): r for r in records if r.get("type") == "session"}
    stream = is_sitrep_stream(records)
    for i, r in enumerate(reconstruct_sitrep_sessions(records) if stream else records):
        tid = str(pick(r, "trajectory_id", "trace_id", "session_id", "id") or f"{path.stem}_{i}")
        s = _Session(tid)
        s.note(r)
        s.labelled.append(headers.get(tid, {}))
        details = as_map(r.get("metadata"))
        s.harness = s.harness or str(details.get("provider") or "")
        s.task_id = s.task_id or str(details.get("project") or "")
        if r.get("sitrep_version") is not None:
            s.metadata["sitrep_version"] = str(r["sitrep_version"])
        raw = next(
            (
                r[k]
                for k in ("turns", "messages", "trajectory", "events")
                if isinstance(r.get(k), list)
            ),
            [],
        )
        s.turns = read_turns(raw)
        yield s


def _claude_code(records: Records, path: Path) -> Iterator[_Session]:
    sessions = {}
    for r in records:
        role = str(r.get("type") or "")
        if role not in ("user", "assistant", "system"):
            continue
        tid = str(pick(r, "sessionId", "session_id") or path.stem)
        s, msgs = sessions.setdefault(tid, (_Session(tid, harness="claude_code"), []))
        msg = as_map(r.get("message")) or r
        s.model = s.model or str(msg.get("model") or "")
        s.note(r)
        if msg is not r or "content" in r:
            msgs.append(msg if "role" in msg else {"role": role, **msg})
    for s, msgs in sessions.values():
        s.turns = read_turns(msgs)
        yield s


def _codex(records: Records, path: Path) -> Iterator[_Session]:
    s = _Session(path.stem, harness="codex")
    items = []
    spoken = []
    for r in records:
        kind = str(r.get("type") or "")
        p = as_map(r.get("payload")) or r
        if kind in ("session_meta", "turn_context"):
            s.trace_id = str(p.get("id") or s.trace_id)
            s.model = ""
            s.note(p)
        elif kind == "event_msg":
            role = {"user_message": "user", "agent_message": "assistant"}.get(p.get("type"))
            if role:
                spoken.append({"role": role, "content": p.get("message")})
        elif p.get("type") in _CODEX_ITEMS:
            items.append((p["type"], p))
    msgs = []
    thoughts = []
    for kind, item in items:
        if kind == "reasoning":
            thoughts.append(content_text(pick(item, "summary", "content", "text")))
        elif kind in _CODEX_RESULTS:
            out, code = unwrap_reply(
                pick(item, "output", "result"), as_number(item.get("exit_code"), int)
            )
            shell = "local_shell_call" if kind == "local_shell_call_output" else None
            msgs.append(
                {
                    "role": "tool",
                    "content": out,
                    "tool_call_id": pick(item, "call_id", "id"),
                    "name": item.get("name") or shell,
                    "exit_code": code,
                    "is_error": item.get("is_error"),
                }
            )
        else:
            parts = responses_call_parts(item)
            if not parts or not msgs or msgs[-1]["role"] != "assistant":
                role = "assistant" if parts else item.get("role")
                msgs.append({"role": role, "content": item.get("content"), "tool_calls": []})
            if parts:
                name = "local_shell_call" if kind == "local_shell_call" else parts[0]
                msgs[-1]["tool_calls"].append(
                    {"id": pick(item, "call_id", "id"), "name": name, "arguments": parts[1]}
                )
            if msgs[-1]["role"] == "assistant" and thoughts:
                msgs[-1]["reasoning"] = "\n".join(
                    filter(None, [msgs[-1].get("reasoning"), *thoughts])
                )
                thoughts.clear()
    s.turns = read_turns(msgs if items else spoken)
    yield s


def _opencode(records: Records, path: Path) -> Iterator[_Session]:
    for i, r in enumerate(records):
        info = as_map(r.get("info"))
        msgs = as_maps(r.get("messages"))
        details = [as_map(m.get("info")) or m for m in msgs]
        s = _Session(str(info.get("id") or r.get("id") or f"{path.stem}_{i}"), harness="opencode")
        s.model = str(pick(info, "modelID", "model") or "")
        named = next((d for d in details if d.get("modelID")), None)
        if named and not s.model:
            s.model = "/".join(filter(None, [named.get("providerID"), named["modelID"]]))
        s.note({"task_id": info.get("task_id"), **r, "metadata": None})
        for dst, src in (("cwd", "directory"), ("title", "title")):
            if info.get(src):
                s.metadata[dst] = str(info[src])
        s.turns = read_turns([{**m, "role": d.get("role")} for m, d in zip(msgs, details)])
        yield s


def _session_id(record: Record, path: Path) -> str:
    def named(item: Any) -> set[str]:
        if isinstance(item, list):
            return set().union(*map(named, item))
        item = as_map(item)
        own = str(pick(item, "session_id", "trace_id") or "").strip()
        inner = [item[k] for k in ("message", "messages", "turns") if k in item]
        return {own, *(named(inner) if inner else ())} - {""}

    found = named(record)
    if len(found) > 1:
        raise ActuatorRefusal(
            f"{path}: conflicting session_id values within record ({sorted(found)})."
        )
    if not found and record.get("type") in _SESSION_HEADERS:
        return str(record.get("id") or "").strip()
    return next(iter(found), "")


def _by_session(
    records: Records, path: Path, *, whole_apart: bool = True
) -> list[tuple[str, list[Record]]]:
    owners = [_session_id(r, path) for r in records]
    whole = []
    groups = {}
    current = "" if any(owners) else path.stem
    whole_apart = whole_apart or not any(owners)
    for i, (owner, r) in enumerate(zip(owners, records)):
        header = r.get("type") in _SESSION_HEADERS
        if header and not owner and (groups or not current):
            raise ActuatorRefusal(f"{path}: ambiguous session header missing session_id/id.")
        apart = whole_apart and _is_whole(r)
        if apart:
            whole.append((owner or str(r.get("id") or f"{path.stem}_{i}"), [r]))
        elif not owner and not current:
            raise ActuatorRefusal(
                f"{path}: ambiguous session ownership for turn(s) without session_id in "
                "multi-session trace."
            )
        else:
            groups.setdefault(owner or current, []).append(r)
        if owner != current and (owner or apart):
            current = owner if header else ""
    return [*whole, *groups.items()]


def _is_whole(r: Record) -> bool:
    return (
        isinstance(r.get("turns"), list) or isinstance(r.get("messages"), list)
    ) and CAPTURED_KEYS.isdisjoint(r)


def _check_without_ids(turns: Sequence[TraceTurn], context: str) -> None:
    prev = "system"
    prompts: set[str] = set()
    for t in turns:
        problem = None
        if t.role == "system" != prev:
            problem = "reset"
        elif t.role == "assistant" == prev:
            problem = "retry (multiple assistant turns)"
        elif t.role == "user" and t.content in prompts:
            problem = "retry (repeated prompt)"
        if problem:
            raise ActuatorRefusal(
                f"Refusing to reconstruct {context}: ambiguous ID-less {problem} without "
                "turn_id/parent_turn_id."
            )
        prev = t.role
        if prev == "user":
            prompts.add(t.content)


def _turn_ids(row: Record) -> list[Any]:
    boxes = (
        row,
        as_map(parse_json(pick(row, "metadata_json", "metadata"))),
        as_map(row.get("message")),
    )
    return [
        next((b[k] for b in boxes if b.get(k) is not None), None)
        for k in ("turn_id", "parent_turn_id")
    ]


def _captured(session: _Session, rows: Records, path: Path) -> Iterator[_Session]:
    ctx = f"{path} (session {session.trace_id})"
    session.labelled.extend(rows)
    branches: list[list[Record]] = [list(rows)]
    has_ids = any(n not in (None, "") for r in rows for n in _turn_ids(r))
    if has_ids:
        try:
            branches = reconstruct_turn_branches(rows, ids=_turn_ids, context=ctx)
        except ValueError as exc:
            raise ActuatorRefusal(str(exc)) from None
    for idx, branch in enumerate(branches, 1):
        line = replace(session, metadata=dict(session.metadata), turns=[], _heard=[], _names={})
        single = False
        for row in branch:
            line.note({"model": as_map(row.get("message")).get("model"), **row})
            whole = read_exchange(row) if "role" not in row else None
            if whole is not None:
                if not line.add_history(line.hear(whole)) and not has_ids:
                    raise ActuatorRefusal(
                        f"Refusing to reconstruct {ctx}: ambiguous ID-less retry or fork "
                        "without turn_id/parent_turn_id."
                    )
                continue
            held = {k: v for k, v in as_map(row.get("message")).items() if v is not None}
            if "role" in {**row, **held}:
                line.turns.extend(read_turns([{**row, **held}], line._names))
                single = True
        if single and not has_ids:
            _check_without_ids(line.turns, ctx)
        if len(branches) > 1:
            leaf = str(_turn_ids(branch[-1])[0])
            line.trace_id = f"{session.trace_id}#{leaf}"
            line.metadata |= {
                "source_session_id": session.trace_id,
                "branch_leaf_turn_id": leaf,
                "branch_index": idx,
                "branch_count": len(branches),
            }
        yield line


def _proxy_jsonl(records: Records, path: Path) -> Iterator[_Session]:
    for tid, group in _by_session(records, path):
        s = _Session(tid)
        rows: list[Record] = []
        for r in group:
            whole = _is_whole(r)
            if whole or r.get("type") in _SESSION_HEADERS:
                s.note(r)
            if whole:
                rows += pick(r, "turns", "messages")
            elif r.get("type") not in _SESSION_HEADERS:
                rows.append(r)
        yield from _captured(s, as_maps(rows), path)


def _proxy_sqlite(_records: Any, path: Path) -> Iterator[_Session]:
    with ProxyStore.open_readonly(path) as store:
        try:
            rows = store.query_sessions(limit=None)
        except sqlite3.OperationalError as exc:
            msg = f"{path}: SQLite database is missing required 'sessions' and 'turns' tables ({exc})."
            raise ActuatorRefusal(msg) from None
        for r in sorted(rows, key=lambda x: x["session_id"]):
            s = _Session(r["session_id"])
            s.note(r)
            yield from _captured(s, store.get_session_turns(r["session_id"]), path)


def _pi_hermes(records: Records, path: Path) -> Iterator[_Session]:
    for tid, rows in _by_session(records, path, whole_apart=False):
        s = _Session(tid)
        msgs: list[Record] = []
        for r in rows:
            s.note(r)
            s.model = s.model or str(as_map(r.get("message")).get("model") or "")
            if r.get("type") == "model_change" and pick(r, "modelId", "model"):
                s.model = "/".join(filter(None, [r.get("provider"), pick(r, "modelId", "model")]))
            if isinstance(r.get("messages"), list):
                msgs += r["messages"]
            elif as_map(r.get("message")):
                msgs.append({**r, **as_map(r.get("message"))})
            elif "role" in r:
                msgs.append(r)
        s.harness = s.harness or ("pi" if any(r.get("type") for r in rows) else "hermes")
        s.turns = read_turns(msgs)
        if any("role" in r for r in rows):
            _check_without_ids(s.turns, f"{path} (session {tid})")
        yield s


def _nested(attributes: Record, prefix: str) -> list[dict[str, Any]]:
    def unflatten(flat: Record) -> Any:
        groups: dict[str, dict[str, Any]] = {}
        for name, value in flat.items():
            head, _, rest = name.partition(".")
            groups.setdefault(head, {})[rest] = value
        whole = {k: v[""] if "" in v else unflatten(v) for k, v in groups.items()}
        return (
            [whole[k] for k in sorted(whole, key=int)] if all(k.isdigit() for k in whole) else whole
        )

    flat = {k[len(prefix) + 1 :]: v for k, v in attributes.items() if k.startswith(f"{prefix}.")}
    return [dict(as_map(m.get("message")) or m) for m in (as_maps(unflatten(flat)) if flat else ())]


def _otel_messages(span: Record, attrs: Record) -> list[Record]:
    system = content_text(parse_json(attrs.get("gen_ai.system_instructions"))).strip()
    start = [{"role": "system", "content": system}] if system else []
    msgs: list[Record] = [
        m
        for k in ("gen_ai.input.messages", "gen_ai.output.messages")
        for m in as_maps(parse_json(attrs.get(k)))
    ]
    if not msgs:
        msgs = [{"role": r, **m} for pref, r in _OTEL_LISTS for m in _nested(attrs, pref)]
    if not msgs:
        for ev in map(as_map, span.get("events") or ()):
            named = _OTEL_EVENT.fullmatch(str(ev.get("name") or "").strip())
            if named:
                said = _otel_attributes(ev.get("attributes"))
                role = (named[1] or "assistant").lower()
                msgs.append({"role": role, **(as_map(parse_json(said.get("message"))) or said)})
    if msgs:
        return [*start, *msgs]
    if str(attrs.get("openinference.span.kind") or "").upper() == "TOOL":
        ids = ("tool_call.id", "tool.call_id", "gen_ai.tool.call.id", "tool_call_id")
        name = pick(attrs, "tool.name") or span.get("name")
        res = {"role": "tool", "content": attrs.get("output.value"), "name": name}
        return [*start, {**res, "tool_call_id": pick(attrs, *ids)}]
    sides = (("user", "input.value"), ("assistant", "output.value"))
    return [*start, *[{"role": r, "content": attrs[k]} for r, k in sides if pick(attrs, k)]]


def _otel(records: Records, path: Path) -> Iterator[_Session]:
    traces = {}
    idx = 0
    for rec in records:
        for svc in map(as_map, pick(rec, "resourceSpans", "resource_spans") or [rec]):
            shared = _otel_attributes(as_map(svc.get("resource")).get("attributes"))
            for scope in pick(svc, "scopeSpans", "scope_spans") or [{"spans": [svc]}]:
                for span in map(as_map, as_map(scope).get("spans") or ()):
                    attrs = {**span, **shared, **_otel_attributes(span.get("attributes"))}
                    tid = str(pick(span, "traceId", "trace_id") or f"{path.stem}_{idx}").strip()
                    t0 = as_number(pick(span, "startTimeUnixNano", "start_time_unix_nano"), int)
                    traces.setdefault(tid, []).append((t0 or 0, span, attrs))
                    idx += 1
    for tid, spans in traces.items():
        spans.sort(key=lambda item: item[0])
        s = _Session(tid)
        failed = False
        for _, span, said in spans:
            s.note({name: pick(said, *keys) for name, keys in _OTEL_LABELS.items()})
            s.labelled.append(said)
            code = str(as_map(span.get("status")).get("code") or "").upper()
            failed = failed or code in ("STATUS_CODE_ERROR", "ERROR", "2")
            turns = s.hear(_otel_messages(span, said))
            start = len(s.turns)
            while start and s.turns[start - 1].role == "tool":
                start -= 1
            runs = [[*r] for role, r in groupby(turns, key=lambda t: t.role) if role == "tool"]
            listed = {(t.tool_call_id, t.content): t for t in (runs[-1] if runs else ())}
            early = {(t.tool_call_id, t.content): t for t in s.turns[start:]}
            if early and early.keys() <= listed.keys():
                s.turns[start:] = {**listed, **early}.values()
            resume = 0
            if s.turns and turns and not _same(s.turns[0], turns[0]):
                lo = max(1, len(s.turns) - len(turns))
                resume = next(
                    (
                        at
                        for at in range(lo, len(s.turns) - 1)
                        if _same(s.turns[at], turns[0]) and all(map(_same, s.turns[at:], turns))
                    ),
                    0,
                )
            s.add_history(turns, resume)
        latest = [said for *_, said in reversed(spans)]
        s.passed = next(
            (v for v in (as_bool(x.get(n)) for n in _OTEL_PASSED for x in latest) if v is not None),
            None,
        )
        s.reward = next(
            (
                v
                for v in (as_number(x.get(n)) for x in latest for n in _OTEL_REWARD)
                if v is not None
            ),
            None,
        )
        if failed and s.passed is None and s.reward is None:
            s.passed = False
        s.harness = s.harness or "otel"
        s.metadata = {"span_count": len(spans)}
        yield s


def _share_labels(sessions: Sequence[_Session]) -> None:
    named: dict[str, list[_Session]] = {}
    for s in sessions:
        named.setdefault(s.metadata.get("source_session_id", s.trace_id), []).append(s)
    for name, same in named.items():
        labelled = [r for s in same for r in s.labelled]
        whole = [s for s in same if s.trace_id == name]
        scored = {s.reward > 0 for s in whole if s.passed is None and s.reward is not None}
        failed = False in {*scored, *(s.passed for s in whole)}
        for s in same:
            s.labelled = labelled
            s.passed = False if failed else s.passed


_READERS: dict[str, Callable[[Any, Path], Iterator[_Session]]] = {
    "proxy_sqlite": _proxy_sqlite,
    "proxy_jsonl": _proxy_jsonl,
    "atif": _atif,
    "sitrep": _sitrep,
    "claude_code": _claude_code,
    "codex": _codex,
    "opencode": _opencode,
    "pi_hermes": _pi_hermes,
    "otel": _otel,
}
SUPPORTED_TRACE_FORMATS = ("auto", *_READERS)


def collect_trace_files(target: Path) -> list[Path]:
    entries, _ = scan_regular_tree(target, target.resolve(), label="traces", validate_paths=False)
    visible = [name for name in entries if not re.search(r"(?:^|/)\.", name)]
    return [target / name for name in visible if name.lower().endswith(_TRACE_SUFFIXES)]


def load_traces(
    path: Path | str, format: str = "auto", *, acl_scope: str = "org", weight_eligible: bool = False
) -> list[CapturedTrace]:
    """Read a trace file or folder; the ACL options apply to traces that carry no label."""
    wanted = str(format or "auto").strip().lower()
    if wanted not in SUPPORTED_TRACE_FORMATS:
        raise ActuatorRefusal(
            f"Unsupported trace format {format!r}; expected one of "
            f"{', '.join(SUPPORTED_TRACE_FORMATS)}."
        )
    default_scope = _checked_scope(acl_scope)
    target = Path(path).expanduser()
    if not target.exists():
        raise ActuatorRefusal(f"Trace source does not exist: {target}")
    files = [target] if target.is_file() else collect_trace_files(target)
    if not files:
        raise ActuatorRefusal(
            f"No trace files ({', '.join(sorted(_TRACE_SUFFIXES))}) found under {target}."
        )
    traces: list[CapturedTrace] = []
    for file in files:
        found, records = _detect(file) if wanted == "auto" else (wanted, None)
        if records is None and found != "proxy_sqlite":
            records = read_json_records(file)
        sessions = list(_READERS[found](records, file))
        _share_labels(sessions)
        traces += [s.finish(found, file, default_scope, bool(weight_eligible)) for s in sessions]
    return traces


def write_hashed_jsonl(out_path: Path, rows: Records) -> str:
    atomic_write_jsonl(out_path, rows, sort_keys=True)
    return f"sha256:{sha256_file(out_path)}"


def shared_trace_scope(
    traces: Sequence[CapturedTrace], context: str, need_flag: bool, public_ok: bool
) -> str:
    if need_flag:
        held = [trace for trace in traces if not trace.weight_eligible]
        held = [t for t in held if not (public_ok and is_public_acl_scope(t.acl_scope))]
        blocked = [trace.trace_id for trace in held]
        if blocked:
            raise ActuatorRefusal(
                f"Refusing {context} on {len(blocked)} non-public trace(s) with "
                f"weight_eligible=False ({', '.join(blocked[:5])})."
            )
    scopes = [trace.acl_scope for trace in traces]
    shared = intersect_acl_scopes(scopes)
    if shared is None:
        raise ActuatorRefusal(
            "Refusing to mix traces across incompatible ACL scopes "
            f"({', '.join(sorted(set(scopes)))}) in {context}."
        )
    return shared


@dataclass(frozen=True)
class ExportSummary(JsonRecord):
    out_path: Path
    total_input: int
    exported_count: int
    skipped_failed: int
    skipped_no_assistant: int
    effective_acl_scope: str
    source_formats: tuple[str, ...]
    redactions_total: int
    sha256: str


def export_trace_sft_jsonl(
    traces: Sequence[CapturedTrace],
    out_path: Path | str,
    *,
    include_failed: bool = False,
    require_weight_eligible: bool = True,
    allow_public_without_flag: bool = True,
) -> ExportSummary:
    """Write one ``messages`` row per usable trace, under the one scope they all allow."""
    if not traces:
        raise ActuatorRefusal("No traces were provided to export for SFT.")
    selected = [trace for trace in traces if include_failed or trace.passed is not False]
    failed = len(traces) - len(selected)
    if not selected:
        raise ActuatorRefusal(
            "No eligible traces remained to export after filtering failed trajectories "
            f"(skipped_failed={failed})."
        )
    what = "weight training export"
    scope = shared_trace_scope(selected, what, require_weight_eligible, allow_public_without_flag)
    cleaned = [sanitize_trace(trace) for trace in selected]
    usable = [trace for trace, _ in cleaned if any(t.role == "assistant" for t in trace.turns)]
    silent = len(selected) - len(usable)
    if not usable:
        raise ActuatorRefusal(
            "No traces contained an assistant turn suitable for SFT export "
            f"(skipped_no_assistant={silent})."
        )
    rows = []
    for trace in usable:
        row = {"messages": trace.to_messages(), "source_trace_id": trace.trace_id}
        names = ("source_format", "harness", "task_id", "weight_eligible")
        rows.append({**row, "acl_scope": scope, **{n: getattr(trace, n) for n in names}})
    destination = Path(out_path)
    return ExportSummary(
        out_path=destination,
        total_input=len(traces),
        exported_count=len(rows),
        skipped_failed=failed,
        skipped_no_assistant=silent,
        effective_acl_scope=scope,
        source_formats=tuple(sorted({trace.source_format for trace in usable})),
        redactions_total=sum(stats.total for _, stats in cleaned),
        sha256=write_hashed_jsonl(destination, rows),
    )

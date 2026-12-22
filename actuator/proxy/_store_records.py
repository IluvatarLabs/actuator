"""SQLite capture schema, TurnRecord, message-prefix DAG lineage, redaction, and file permissions."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.io.atomic import atomic_write_text
from actuator.proxy.redact import RedactionStats, redact_object, redact_text, redact_url
from actuator.recipes.stages import validate_acl_scope

DEFAULT_ACL_SCOPE = "org"
DEFAULT_QUEUE_MAXSIZE = 1024

_SYSTEM_SHARED_DIRS = frozenset(
    {"/", "/tmp", "/var/tmp", "/private/tmp", "/var", "/Users", "/home"}
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS proxy_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    acl_scope TEXT NOT NULL, weight_eligible INTEGER NOT NULL DEFAULT 0,
    dialect TEXT NOT NULL DEFAULT '', model TEXT NOT NULL DEFAULT '',
    harness TEXT NOT NULL DEFAULT '', metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS turns (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, turn_id TEXT UNIQUE NOT NULL,
    session_id TEXT NOT NULL REFERENCES sessions(session_id), parent_turn_id TEXT,
    prefix_hash TEXT NOT NULL DEFAULT '', post_turn_hash TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL, dialect TEXT NOT NULL, method TEXT NOT NULL DEFAULT 'POST',
    endpoint TEXT NOT NULL DEFAULT '', model TEXT NOT NULL DEFAULT '',
    status_code INTEGER NOT NULL DEFAULT 0, streamed INTEGER NOT NULL DEFAULT 0,
    truncated INTEGER NOT NULL DEFAULT 0, latency_ms REAL NOT NULL DEFAULT 0.0,
    acl_scope TEXT NOT NULL, weight_eligible INTEGER NOT NULL DEFAULT 0,
    raw_redacted_count INTEGER NOT NULL DEFAULT 0, redacted_kinds_json TEXT NOT NULL DEFAULT '{}',
    messages_json TEXT NOT NULL DEFAULT '[]', assistant_text TEXT NOT NULL DEFAULT '',
    reasoning_text TEXT NOT NULL DEFAULT '', tool_calls_json TEXT NOT NULL DEFAULT '[]',
    finish_reason TEXT NOT NULL DEFAULT '', usage_json TEXT NOT NULL DEFAULT '{}',
    prompt_token_ids_json TEXT, completion_token_ids_json TEXT, logprobs_json TEXT,
    request_body_json TEXT NOT NULL DEFAULT '{}', response_body_json TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL DEFAULT '', metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_turns_session_seq ON turns(session_id, seq);
CREATE INDEX IF NOT EXISTS idx_turns_session_post_hash ON turns(session_id, post_turn_hash);
CREATE INDEX IF NOT EXISTS idx_turns_parent ON turns(parent_turn_id);
"""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _json_loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except ValueError:
        return default


def _canonical_tool_call(tc: Mapping[str, Any]) -> dict[str, Any]:
    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
    args = fn.get("arguments", tc.get("input", {}))
    if isinstance(args, str):
        try:
            parsed = json.loads(args.strip())
            if isinstance(parsed, Mapping):
                args = dict(parsed)
        except ValueError:
            pass
    elif isinstance(args, Mapping):
        args = dict(args)
    return {"name": str(fn.get("name") or ""), "arguments": args}


def _canonical_message(msg: Mapping[str, Any]) -> dict[str, Any]:
    role = str(msg.get("role") or "user").strip().lower()
    content = msg.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = [
            it
            if isinstance(it, str)
            else (
                it["text"]
                if isinstance(it, Mapping) and isinstance(it.get("text"), str)
                else (
                    it["content"]
                    if isinstance(it, Mapping) and isinstance(it.get("content"), str)
                    else ""
                )
            )
            for it in content
        ]
        text = "".join(parts)
    else:
        text = "" if content is None else str(content)
    out: dict[str, Any] = {"role": role, "content": text}
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        out["tool_calls"] = [_canonical_tool_call(tc) for tc in tcs if isinstance(tc, Mapping)]
    if msg.get("tool_call_id"):
        out["tool_call_id"] = str(msg["tool_call_id"])
    return out


def _norm_role_name(raw: Any) -> str:
    r = str(raw or "user").strip().lower()
    if r in ("system", "developer"):
        return "system"
    if r in ("assistant", "agent", "model", "gpt"):
        return "assistant"
    if r in ("tool", "toolresult", "tool_result", "observation", "function"):
        return "tool"
    return "user"


def _canonical_turn_msg(msg: Any) -> dict[str, Any]:
    if isinstance(msg, Mapping):
        return _canonical_message(msg)
    out: dict[str, Any] = {
        "role": _norm_role_name(getattr(msg, "role", "user")),
        "content": str(getattr(msg, "content", "") or ""),
    }
    tcs = getattr(msg, "tool_calls", ())
    if tcs:
        out["tool_calls"] = [
            {"name": str(getattr(tc, "name", "") or ""), "arguments": getattr(tc, "arguments", {})}
            for tc in tcs
        ]
    cid = getattr(msg, "tool_call_id", "")
    if cid:
        out["tool_call_id"] = str(cid)
    return out


def _effective_direct_role(msg: Any) -> str:
    role = _norm_role_name(
        msg.get("role") if isinstance(msg, Mapping) else getattr(msg, "role", None)
    )
    if (role == "user") and (isinstance(msg, Mapping)):
        content = msg.get("content")
        if isinstance(content, list):
            has_tr = any(
                isinstance(b, Mapping) and str(b.get("type") or "").lower() == "tool_result"
                for b in content
            )
            has_txt = any(
                (isinstance(b, str) and b.strip())
                or (
                    isinstance(b, Mapping)
                    and str(b.get("type") or "").lower() in ("text", "input_text", "output_text")
                    and str(b.get("text") or "").strip()
                )
                for b in content
            )
            if has_tr and not has_txt:
                return "tool"
    return role


def _classify_idless_turn(turn: Any) -> tuple[str, Any, Any]:
    if isinstance(turn, Mapping):
        if (
            "req" in turn
            and isinstance(turn.get("req"), Sequence)
            and not isinstance(turn.get("req"), (str, bytes))
        ):
            return (
                "rt",
                [_canonical_turn_msg(m) for m in turn["req"]],
                _canonical_turn_msg(turn["resp"]) if turn.get("resp") is not None else None,
            )
        if (
            "messages" in turn
            and "role" not in turn
            and isinstance(turn.get("messages"), Sequence)
            and not isinstance(turn.get("messages"), (str, bytes))
        ):
            asst = str(turn.get("assistant_text") or "")
            tcs = turn.get("tool_calls") or []
            resp = (
                _canonical_message(
                    {"role": "assistant", "content": asst, **({"tool_calls": tcs} if tcs else {})}
                )
                if (asst or tcs)
                else None
            )
            return ("rt", [_canonical_turn_msg(m) for m in turn["messages"]], resp)
        raw = turn.get("raw_msg")
        if isinstance(raw, Mapping):
            return ("msg", _effective_direct_role(raw), _canonical_message(raw))
        if "role" in turn:
            return ("msg", _effective_direct_role(turn), _canonical_message(turn))
        return ("opaque", None, None)
    if hasattr(turn, "messages") and not hasattr(turn, "role"):
        asst = str(getattr(turn, "assistant_text", "") or "")
        tcs = getattr(turn, "tool_calls", ()) or ()
        resp = (
            _canonical_message(
                {"role": "assistant", "content": asst, **({"tool_calls": tcs} if tcs else {})}
            )
            if (asst or tcs)
            else None
        )
        return ("rt", [_canonical_turn_msg(m) for m in getattr(turn, "messages", ()) or ()], resp)
    if hasattr(turn, "role"):
        return ("msg", _effective_direct_role(turn), _canonical_turn_msg(turn))
    return ("opaque", None, None)


def _validate_idless_turns(turns: Sequence[Any], context: str) -> None:
    if len(turns) <= 1:
        return
    items = [_classify_idless_turn(t) for t in turns]
    kinds = {k for k, _, _ in items}
    if kinds == {"rt"}:
        for i in range(1, len(items)):
            prev_req = items[i - 1][1]
            prev_resp = items[i - 1][2]
            cur_req = items[i][1]
            prev_post = [*prev_req, prev_resp] if prev_resp is not None else list(prev_req)
            if (
                cur_req == prev_req
                or len(cur_req) <= len(prev_post)
                or cur_req[: len(prev_post)] != prev_post
            ):
                raise ValueError(
                    (
                        f"Refusing to reconstruct {context}: ambiguous ID-less retry or fork "
                        "without turn_id/parent_turn_id."
                    )
                )
        return
    if kinds == {"msg"}:
        prev_role = None
        seen_non_sys = False
        seen_users = set()
        for _, role, norm in items:
            if role == "system":
                if seen_non_sys:
                    raise ValueError(
                        (
                            f"Refusing to reconstruct {context}: ambiguous ID-less reset "
                            "without turn_id/parent_turn_id."
                        )
                    )
            else:
                seen_non_sys = True
            if role == "assistant" and prev_role == "assistant":
                raise ValueError(
                    (
                        f"Refusing to reconstruct {context}: ambiguous ID-less retry "
                        "(multiple assistant turns without turn_id/parent_turn_id)."
                    )
                )
            if role == "user":
                sig = _json_dumps(norm)
                if sig in seen_users:
                    raise ValueError(
                        (
                            f"Refusing to reconstruct {context}: ambiguous ID-less retry "
                            "(repeated prompt without turn_id/parent_turn_id)."
                        )
                    )
                seen_users.add(sig)
            prev_role = role
        return
    raise ValueError(
        (
            f"Refusing to reconstruct {context}: ambiguous ID-less multi-turn sequence "
            "without turn_id/parent_turn_id."
        )
    )


def reconstruct_turn_branches(
    turns: Sequence[Any],
    *,
    get_turn_id: Callable[[Any], str | None],
    get_parent_id: Callable[[Any], str | None],
    context: str = "session",
) -> list[list[Any]]:
    """Reconstruct root-to-leaf turn branches from ``parent_turn_id`` DAG edges.

    Linear single-branch sessions return ``[list(turns)]`` unchanged; retries, forks, or
    compacted roots split into distinct root-to-leaf trajectories ordered by leaf capture
    order. Raises :class:`ValueError` on duplicate turn IDs, missing parents, cycles, or
    ambiguous ID-less retries.
    """
    if not turns:
        return []
    ids = [
        str(v).strip() if (v := get_turn_id(t)) is not None and str(v).strip() else None
        for t in turns
    ]
    parents = [
        str(v).strip() if (v := get_parent_id(t)) is not None and str(v).strip() else None
        for t in turns
    ]
    if not any(ids) and not any(parents):
        _validate_idless_turns(turns, context)
        return [list(turns)]
    if not all(ids):
        raise ValueError(
            f"Refusing to reconstruct {context}: ambiguous ancestry (some turns lack turn_id)."
        )

    by_id: dict[str, int] = {}
    for idx, tid in enumerate(ids):
        assert tid is not None
        if tid in by_id:
            raise ValueError(
                (
                    f"Refusing to reconstruct {context}: duplicate turn_id {tid!r} creates "
                    "ambiguous ancestry."
                )
            )
        by_id[tid] = idx

    has_child: set[int] = set()
    parent_idx: list[int | None] = []
    for idx, pid in enumerate(parents):
        if pid is None:
            parent_idx.append(None)
            continue
        if pid not in by_id:
            raise ValueError(
                (
                    f"Refusing to reconstruct {context}: turn {ids[idx]!r} references missing "
                    f"parent_turn_id {pid!r}."
                )
            )
        pidx = by_id[pid]
        if pidx == idx:
            raise ValueError(
                f"Refusing to reconstruct {context}: cyclic ancestry on turn {ids[idx]!r}."
            )
        has_child.add(pidx)
        parent_idx.append(pidx)

    state = [0] * len(turns)
    for start in range(len(turns)):
        cur: int | None = start
        trail: list[int] = []
        while cur is not None and state[cur] == 0:
            state[cur] = 1
            trail.append(cur)
            cur = parent_idx[cur]
        if cur is not None and state[cur] == 1:
            raise ValueError(
                (
                    f"Refusing to reconstruct {context}: cyclic parent_turn_id ancestry "
                    f"involving turn {ids[cur]!r}."
                )
            )
        for node in trail:
            state[node] = 2

    branches: list[list[Any]] = []
    for leaf in (idx for idx in range(len(turns)) if idx not in has_child):
        path: list[Any] = []
        cur_idx: int | None = leaf
        while cur_idx is not None:
            path.append(turns[cur_idx])
            cur_idx = parent_idx[cur_idx]
        path.reverse()
        branches.append(path)
    return branches


def canonical_messages_hash(messages: Sequence[Mapping[str, Any]]) -> str:
    """Compute a deterministic SHA-256 hex digest of a normalized message prefix."""
    normalized = [_canonical_message(m) for m in messages if isinstance(m, Mapping)]
    return hashlib.sha256(_json_dumps(normalized).encode("utf-8")).hexdigest()


def _compute_turn_hashes(
    messages: Sequence[Mapping[str, Any]], assistant_msg: Mapping[str, Any] | None = None
) -> tuple[list[str], str, str]:
    """Compute ``(prefix_hashes, full_prefix_hash, post_turn_hash)`` in O(M) time."""
    hasher = hashlib.sha256(b"[")
    prefix_hashes = []
    seen = 0
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        if seen:
            hasher.update(b",")
        hasher.update(_json_dumps(_canonical_message(msg)).encode("utf-8"))
        seen += 1
        snap = hasher.copy()
        snap.update(b"]")
        prefix_hashes.append(snap.hexdigest())
    post_turn_hash = ""
    if assistant_msg is not None:
        if seen:
            hasher.update(b",")
        hasher.update(_json_dumps(_canonical_message(assistant_msg)).encode("utf-8"))
        hasher.update(b"]")
        post_turn_hash = hasher.hexdigest()
    return prefix_hashes, (prefix_hashes[-1] if prefix_hashes else ""), post_turn_hash


def _ensure_private_dir(directory: Path) -> None:
    """Create ``directory`` with ``0o700`` permissions without weakening shared system dirs."""
    try:
        resolved_home: Path | None = Path.home().resolve()
    except OSError:
        resolved_home = None
    existed = directory.exists()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "nt":
        return
    resolved = directory.resolve()
    if str(resolved) in _SYSTEM_SHARED_DIRS or (
        resolved_home is not None and resolved == resolved_home
    ):
        return
    with contextlib.suppress(OSError):
        st = directory.stat()
        if (not existed or st.st_uid == os.getuid()) and (st.st_mode & 0o777) != 0o700:
            os.chmod(directory, 0o700)


def _precreate_private_file(path: Path, mode: int = 0o600) -> None:
    """Pre-create a file with ``mode`` (default ``0o600``) to prevent permission races."""
    if os.name == "nt":
        return
    try:
        os.close(os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_RDWR, mode))
    except FileExistsError:
        with contextlib.suppress(OSError):
            if (os.stat(path).st_mode & 0o777) != mode:
                os.chmod(path, mode)


def _enforce_sqlite_file_modes(db_path: Path) -> None:
    """Enforce ``0o600`` mode on the SQLite DB, ``-wal``, and ``-shm`` files."""
    if os.name == "nt":
        return
    base = str(db_path)
    for candidate in (base, f"{base}-wal", f"{base}-shm"):
        with contextlib.suppress(OSError):
            if (os.stat(candidate).st_mode & 0o777) != 0o600:
                os.chmod(candidate, 0o600)


def _write_private_text(path: Path, text: str) -> None:
    _ensure_private_dir(path.parent)
    atomic_write_text(path, text, mode=0o600)


@dataclass
class TurnRecord:
    """One captured inference turn ready for pre-write redaction and SQLite persistence."""

    session_id: str
    dialect: str
    endpoint: str
    method: str = "POST"
    model: str = ""
    status_code: int = 200
    streamed: bool = False
    truncated: bool = False
    latency_ms: float = 0.0
    acl_scope: str | None = None
    weight_eligible: bool | None = None
    harness: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    assistant_text: str = ""
    reasoning_text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    prompt_token_ids: list[int] | None = None
    completion_token_ids: list[int] | None = None
    logprobs: Any = None
    request_body: dict[str, Any] = field(default_factory=dict)
    response_body: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_redacted_count: int = 0
    redacted_kinds: dict[str, int] = field(default_factory=dict)
    turn_id: str = field(default_factory=lambda: f"turn-{uuid.uuid4().hex[:16]}")
    parent_turn_id: str | None = None
    created_at: str = field(default_factory=_utc_now_iso)


def _sanitize_turn_for_storage(
    turn: TurnRecord, *, default_acl_scope: str, default_weight_eligible: bool
) -> TurnRecord:
    """Apply unconditional pre-write redaction, ACL validation, and token-ID drop invariant."""
    acl_scope = validate_acl_scope(
        turn.acl_scope if turn.acl_scope is not None else default_acl_scope
    )
    weight_eligible = (
        bool(turn.weight_eligible)
        if turn.weight_eligible is not None
        else bool(default_weight_eligible)
    )

    body_stats = RedactionStats()
    url_stats = RedactionStats()
    for kind, count in (turn.redacted_kinds or {}).items():
        body_stats.add(str(kind), int(count))
    clean_endpoint = redact_url(str(turn.endpoint or ""), url_stats)
    body_stats.merge(url_stats)

    clean_messages = redact_object(list(turn.messages or []), body_stats)
    clean_assistant = redact_text(str(turn.assistant_text or ""), body_stats)
    clean_reasoning = redact_text(str(turn.reasoning_text or ""), body_stats)
    clean_tool_calls = redact_object(list(turn.tool_calls or []), body_stats)
    clean_req_body = redact_object(dict(turn.request_body or {}), body_stats)
    clean_resp_body = redact_object(dict(turn.response_body or {}), body_stats)
    clean_error = redact_text(str(turn.error or ""), body_stats)
    clean_metadata = redact_object(dict(turn.metadata or {}), body_stats)
    clean_logprobs = redact_object(turn.logprobs, body_stats) if turn.logprobs is not None else None

    prior_raw = int(turn.raw_redacted_count or 0)
    effective_redacted = max(prior_raw, body_stats.total)
    if prior_raw > 0 and body_stats.total > 0:
        effective_redacted = prior_raw + max(
            0, body_stats.total - sum(int(v) for v in (turn.redacted_kinds or {}).values())
        )

    if effective_redacted > 0 or bool(turn.truncated):
        prompt_tids = completion_tids = clean_logprobs = None
    else:
        prompt_tids = [int(t) for t in turn.prompt_token_ids] if turn.prompt_token_ids else None
        completion_tids = (
            [int(t) for t in turn.completion_token_ids] if turn.completion_token_ids else None
        )

    return TurnRecord(
        session_id=str(turn.session_id or "default").strip() or "default",
        dialect=str(turn.dialect or "other"),
        endpoint=clean_endpoint,
        method=str(turn.method or "POST").upper(),
        model=str(turn.model or ""),
        status_code=int(turn.status_code or 0),
        streamed=bool(turn.streamed),
        truncated=bool(turn.truncated),
        latency_ms=float(turn.latency_ms or 0.0),
        acl_scope=acl_scope,
        weight_eligible=weight_eligible,
        harness=str(turn.harness or ""),
        messages=clean_messages if isinstance(clean_messages, list) else [],
        assistant_text=clean_assistant,
        reasoning_text=clean_reasoning,
        tool_calls=clean_tool_calls if isinstance(clean_tool_calls, list) else [],
        finish_reason=str(turn.finish_reason or ""),
        usage={str(k): int(v) for k, v in (turn.usage or {}).items() if isinstance(v, int)},
        prompt_token_ids=prompt_tids,
        completion_token_ids=completion_tids,
        logprobs=clean_logprobs,
        request_body=clean_req_body if isinstance(clean_req_body, dict) else {},
        response_body=clean_resp_body if isinstance(clean_resp_body, dict) else {},
        error=clean_error,
        metadata=clean_metadata if isinstance(clean_metadata, dict) else {},
        raw_redacted_count=effective_redacted,
        redacted_kinds=dict(sorted(body_stats.by_kind.items())),
        turn_id=str(turn.turn_id or f"turn-{uuid.uuid4().hex[:16]}"),
        parent_turn_id=turn.parent_turn_id,
        created_at=str(turn.created_at or _utc_now_iso()),
    )


_VFS_LOCK_ERRCODES = frozenset(
    {
        getattr(sqlite3, "SQLITE_PROTOCOL", 15),
        getattr(sqlite3, "SQLITE_IOERR_UNLOCK", 2058),
        getattr(sqlite3, "SQLITE_IOERR_RDLOCK", 2314),
        getattr(sqlite3, "SQLITE_IOERR_CHECKRESERVEDLOCK", 3594),
        getattr(sqlite3, "SQLITE_IOERR_LOCK", 3850),
        getattr(sqlite3, "SQLITE_IOERR_SHMOPEN", 4618),
        getattr(sqlite3, "SQLITE_IOERR_SHMSIZE", 4874),
        getattr(sqlite3, "SQLITE_IOERR_SHMLOCK", 5130),
        getattr(sqlite3, "SQLITE_IOERR_SHMMAP", 5386),
    }
)


def _is_vfs_locking_unsupported(exc: sqlite3.OperationalError) -> bool:
    code = getattr(exc, "sqlite_errorcode", None)
    msg = str(exc).lower()
    if (
        isinstance(code, int) and (code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    ) or any(
        t in msg
        for t in ("database is locked", "database table is locked", "database schema is locked")
    ):
        return False
    if isinstance(code, int) and (
        code in _VFS_LOCK_ERRCODES or (code & 0xFF) == sqlite3.SQLITE_PROTOCOL
    ):
        return True
    return any(
        t in msg for t in ("locking protocol", "operation not supported", "cannot change into wal")
    )

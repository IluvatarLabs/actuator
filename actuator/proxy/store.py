"""Pure-stdlib SQLite WAL capture store with dedicated writer thread and ATIF v1.7 export.

Security and operational invariants
-----------------------------------
- Pure Python ``sqlite3`` (zero ``aiosqlite`` or third-party DB drivers).
- Dedicated single-writer background thread consuming from a bounded :class:`queue.Queue`
  with non-blocking drop accounting (``dropped_writes``) so live client streaming never stalls.
- Restrictive permissions: parent directory ``0700``, database file plus ``-wal`` and ``-shm``
  files ``0600`` created and enforced during initialization, after writes/checkpoints, and on
  :meth:`ProxyStore.close`.
- Valid ACL scopes validated through :func:`actuator.recipes.stages.validate_acl_scope`
  (default ``"org"``, default ``weight_eligible=False``).
- Unconditional pre-write secret redaction via :mod:`actuator.proxy.redact`. Whenever
  ``raw_redacted_count > 0`` on a turn (request, response, or logprobs triggered any redaction),
  ``prompt_token_ids``, ``completion_token_ids``, and ``logprobs`` are dropped (stored as
  ``NULL``) so detokenizing saved token IDs can never recover a redacted secret verbatim.
- Deterministic message-prefix DAG lineage (``parent_turn_id``) via SHA-256 prefix hashing
  within each ``session_id`` so retries, compaction, and subagent forks branch cleanly.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import queue
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from actuator.proxy.redact import (
    RedactionStats,
    redact_object,
    redact_text,
    redact_url,
)
from actuator.recipes.stages import intersect_acl_scopes, validate_acl_scope

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_ACL_SCOPE",
    "DEFAULT_QUEUE_MAXSIZE",
    "ProxyStore",
    "TurnRecord",
    "canonical_messages_hash",
]

DEFAULT_ACL_SCOPE = "org"
DEFAULT_QUEUE_MAXSIZE = 1024

_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_SYSTEM_SHARED_DIRS = frozenset({"/", "/tmp", "/var/tmp", "/private/tmp", "/var", "/Users", "/home"})

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS proxy_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    acl_scope TEXT NOT NULL,
    weight_eligible INTEGER NOT NULL DEFAULT 0,
    dialect TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    harness TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS turns (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id TEXT UNIQUE NOT NULL,
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    parent_turn_id TEXT,
    prefix_hash TEXT NOT NULL DEFAULT '',
    post_turn_hash TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    dialect TEXT NOT NULL,
    method TEXT NOT NULL DEFAULT 'POST',
    endpoint TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    status_code INTEGER NOT NULL DEFAULT 0,
    streamed INTEGER NOT NULL DEFAULT 0,
    truncated INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    acl_scope TEXT NOT NULL,
    weight_eligible INTEGER NOT NULL DEFAULT 0,
    raw_redacted_count INTEGER NOT NULL DEFAULT 0,
    redacted_kinds_json TEXT NOT NULL DEFAULT '{}',
    messages_json TEXT NOT NULL DEFAULT '[]',
    assistant_text TEXT NOT NULL DEFAULT '',
    reasoning_text TEXT NOT NULL DEFAULT '',
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    finish_reason TEXT NOT NULL DEFAULT '',
    usage_json TEXT NOT NULL DEFAULT '{}',
    prompt_token_ids_json TEXT,
    completion_token_ids_json TEXT,
    logprobs_json TEXT,
    request_body_json TEXT NOT NULL DEFAULT '{}',
    response_body_json TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_turns_session_seq
    ON turns(session_id, seq);

CREATE INDEX IF NOT EXISTS idx_turns_session_post_hash
    ON turns(session_id, post_turn_hash);

CREATE INDEX IF NOT EXISTS idx_turns_parent
    ON turns(parent_turn_id);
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
    name = str(fn.get("name") or "")
    args = fn.get("arguments", tc.get("input", {}))
    if isinstance(args, str):
        stripped = args.strip()
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, Mapping):
                args = dict(parsed)
        except ValueError:
            pass
    elif isinstance(args, Mapping):
        args = dict(args)
    return {"name": name, "arguments": args}


def _canonical_message(msg: Mapping[str, Any]) -> dict[str, Any]:
    role = str(msg.get("role") or "user").strip().lower()
    content = msg.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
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


def canonical_messages_hash(messages: Sequence[Mapping[str, Any]]) -> str:
    """Compute a deterministic SHA-256 hex digest of a normalized message prefix."""
    normalized = [_canonical_message(m) for m in messages if isinstance(m, Mapping)]
    encoded = _json_dumps(normalized).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _ensure_private_dir(directory: Path) -> None:
    """Create ``directory`` with ``0o700`` permissions without weakening shared system dirs."""
    resolved_home: Path | None = None
    try:
        resolved_home = Path.home().resolve()
    except OSError:
        resolved_home = None

    existed = directory.exists()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "nt":
        return

    resolved = directory.resolve()
    if str(resolved) in _SYSTEM_SHARED_DIRS or (resolved_home is not None and resolved == resolved_home):
        return
    try:
        st = directory.stat()
        if (not existed or st.st_uid == os.getuid()) and (st.st_mode & 0o777) != 0o700:
            os.chmod(directory, 0o700)
    except OSError:
        pass


def _precreate_private_file(path: Path, mode: int = 0o600) -> None:
    """Pre-create a file with ``mode`` (default ``0o600``) to avoid a creation-time permission race."""
    if os.name == "nt":
        return
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_RDWR, mode)
        os.close(fd)
    except FileExistsError:
        try:
            st = os.stat(path)
            if (st.st_mode & 0o777) != mode:
                os.chmod(path, mode)
        except OSError:
            pass


def _enforce_sqlite_file_modes(db_path: Path) -> None:
    """Enforce ``0o600`` mode on the SQLite DB, ``-wal``, and ``-shm`` files."""
    if os.name == "nt":
        return
    base = str(db_path)
    for candidate in (base, f"{base}-wal", f"{base}-shm"):
        try:
            st = os.stat(candidate)
        except FileNotFoundError:
            continue
        except OSError:
            continue
        if (st.st_mode & 0o777) != 0o600:
            try:
                os.chmod(candidate, 0o600)
            except OSError:
                pass


def _write_private_text(path: Path, text: str) -> None:
    """Write ``text`` atomically (via temp file or direct write) with ``0o600`` permissions."""
    _ensure_private_dir(path.parent)
    _precreate_private_file(path)
    path.write_text(text, encoding="utf-8")
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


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
    turn: TurnRecord,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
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
    for kind, count in (turn.redacted_kinds or {}).items():
        body_stats.add(str(kind), int(count))

    # Endpoint URL scrubbing removes embedded credentials and query secrets; fold any
    # URL/query redaction hits into body_stats so secrets in query parameters also drop
    # saved token IDs and logprobs.
    url_stats = RedactionStats()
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

    # Always scrub token strings inside logprobs before deciding whether to retain them.
    clean_logprobs = (
        redact_object(turn.logprobs, body_stats) if turn.logprobs is not None else None
    )

    effective_redacted_count = max(int(turn.raw_redacted_count or 0), body_stats.total)
    if int(turn.raw_redacted_count or 0) > 0 and body_stats.total > 0:
        # Caller may have pre-redacted some fields before handing to the store; keep the
        # additive total when caller stats were not already folded into redacted_kinds.
        prior_kinds_total = sum(int(v) for v in (turn.redacted_kinds or {}).values())
        new_hits = body_stats.total - prior_kinds_total
        effective_redacted_count = int(turn.raw_redacted_count) + max(0, new_hits)

    # Critical invariant: whenever ANY redaction triggered on a turn (or capture was
    # truncated before full secret scanning), drop token IDs and logprobs so detokenizing
    # saved token IDs can never recover a redacted or unscanned secret verbatim.
    if effective_redacted_count > 0 or bool(turn.truncated):
        prompt_token_ids = None
        completion_token_ids = None
        clean_logprobs = None
    else:
        prompt_token_ids = (
            [int(t) for t in turn.prompt_token_ids] if turn.prompt_token_ids else None
        )
        completion_token_ids = (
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
        prompt_token_ids=prompt_token_ids,
        completion_token_ids=completion_token_ids,
        logprobs=clean_logprobs,
        request_body=clean_req_body if isinstance(clean_req_body, dict) else {},
        response_body=clean_resp_body if isinstance(clean_resp_body, dict) else {},
        error=clean_error,
        metadata=clean_metadata if isinstance(clean_metadata, dict) else {},
        raw_redacted_count=effective_redacted_count,
        redacted_kinds=dict(sorted(body_stats.by_kind.items())),
        turn_id=str(turn.turn_id or f"turn-{uuid.uuid4().hex[:16]}"),
        parent_turn_id=turn.parent_turn_id,
        created_at=str(turn.created_at or _utc_now_iso()),
    )


class ProxyStore:
    """Thread-safe SQLite WAL capture store backed by a dedicated writer thread."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        default_acl_scope: str = DEFAULT_ACL_SCOPE,
        default_weight_eligible: bool = False,
        max_queue_size: int = DEFAULT_QUEUE_MAXSIZE,
        read_only: bool = False,
    ) -> None:
        self.db_path = Path(db_path).expanduser()
        self.default_acl_scope = validate_acl_scope(default_acl_scope)
        self.default_weight_eligible = bool(default_weight_eligible)
        self._max_queue_size = max(1, int(max_queue_size))
        self._read_only = bool(read_only)

        self._queue: queue.Queue[TurnRecord | None] = queue.Queue(maxsize=self._max_queue_size)
        self._cond = threading.Condition()
        self._enqueued_writes = 0
        self._committed_writes = 0
        self._dropped_writes = 0
        self._failed_writes = 0
        self._closed = False
        self._closed_event = threading.Event()

        self._ready_event = threading.Event()
        self._init_error: BaseException | None = None
        self._writer_thread: threading.Thread | None = None

        if not self._read_only:
            _ensure_private_dir(self.db_path.parent)
            _precreate_private_file(self.db_path, 0o600)
            _precreate_private_file(Path(f"{self.db_path}-wal"), 0o600)
            _precreate_private_file(Path(f"{self.db_path}-shm"), 0o600)
            self._writer_thread = threading.Thread(
                target=self._writer_loop,
                name="actuator-proxy-store-writer",
                daemon=True,
            )
            self._writer_thread.start()
            self._ready_event.wait(timeout=15.0)
            if self._init_error is not None:
                raise RuntimeError(
                    f"Failed to initialize ProxyStore at {self.db_path}: {self._init_error}"
                ) from self._init_error
            if not self._ready_event.is_set():
                raise TimeoutError(f"ProxyStore writer failed to initialize {self.db_path}")

    @classmethod
    def open_readonly(cls, db_path: str | Path) -> ProxyStore:
        """Open an existing capture database for read-only status/inspect/export queries."""
        return cls(db_path, read_only=True)

    @property
    def dropped_writes(self) -> int:
        with self._cond:
            return self._dropped_writes

    def _open_read_conn(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"Capture database not found: {self.db_path}")
        uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA query_only=ON;")
        return conn

    def _writer_loop(self) -> None:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=5.0)
            conn.execute("PRAGMA journal_mode=WAL;")
            _enforce_sqlite_file_modes(self.db_path)
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.executescript(_SCHEMA_SQL)
            # Materialize -wal and -shm immediately so 0600 modes are applied before __init__ returns.
            conn.execute(
                "INSERT OR REPLACE INTO proxy_meta (key, value) VALUES (?, ?)",
                ("schema_version", "1"),
            )
            conn.execute(
                "INSERT OR REPLACE INTO proxy_meta (key, value) VALUES (?, ?)",
                ("opened_at", _utc_now_iso()),
            )
            conn.commit()
            _enforce_sqlite_file_modes(self.db_path)
        except BaseException as exc:  # noqa: BLE001
            self._init_error = exc
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._ready_event.set()
            return

        self._ready_event.set()

        try:
            while True:
                try:
                    item = self._queue.get(timeout=0.25)
                except queue.Empty:
                    if self._closed_event.is_set() and self._queue.empty():
                        break
                    continue
                if item is None:
                    self._queue.task_done()
                    if self._closed_event.is_set() and self._queue.empty():
                        break
                    continue
                try:
                    self._insert_turn(conn, item)
                    conn.commit()
                    _enforce_sqlite_file_modes(self.db_path)
                    with self._cond:
                        self._committed_writes += 1
                        self._cond.notify_all()
                except Exception as exc:  # noqa: BLE001
                    try:
                        conn.rollback()
                    except sqlite3.Error:
                        pass
                    with self._cond:
                        self._failed_writes += 1
                        self._cond.notify_all()
                    logger.error(
                        "Capture proxy SQLite write failed for turn %s: %s",
                        item.turn_id,
                        redact_text(str(exc)),
                    )
                finally:
                    self._queue.task_done()
                if self._closed_event.is_set() and self._queue.empty():
                    break
        finally:
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except sqlite3.Error:
                pass
            try:
                conn.close()
            except sqlite3.Error:
                pass
            _enforce_sqlite_file_modes(self.db_path)

    def _resolve_parent_turn_id(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        messages: Sequence[Mapping[str, Any]],
    ) -> str | None:
        if not messages:
            return None
        # Search longest matching normalized prefix against prior turns' post_turn_hash.
        for prefix_len in range(len(messages), 0, -1):
            candidate_hash = canonical_messages_hash(messages[:prefix_len])
            row = conn.execute(
                """
                SELECT turn_id FROM turns
                WHERE session_id = ? AND post_turn_hash = ? AND post_turn_hash != ''
                ORDER BY seq DESC
                LIMIT 1
                """,
                (session_id, candidate_hash),
            ).fetchone()
            if row is not None:
                return str(row[0])
        return None

    def _insert_turn(self, conn: sqlite3.Connection, turn: TurnRecord) -> None:
        now = turn.created_at or _utc_now_iso()
        acl_scope = validate_acl_scope(turn.acl_scope or self.default_acl_scope)
        weight_int = 1 if turn.weight_eligible else 0

        existing_sess = conn.execute(
            "SELECT acl_scope, weight_eligible FROM sessions WHERE session_id = ?",
            (turn.session_id,),
        ).fetchone()
        if existing_sess is not None:
            existing_acl = validate_acl_scope(str(existing_sess[0]))
            existing_elig = 1 if int(existing_sess[1]) else 0
            merged_acl = intersect_acl_scopes([existing_acl, acl_scope])
            if merged_acl is None:
                raise ValueError(
                    f"Refusing to mix incompatible ACL scopes ({existing_acl!r} and {acl_scope!r}) "
                    f"in session {turn.session_id!r}."
                )
            merged_weight_int = min(existing_elig, weight_int)
            conn.execute(
                """
                UPDATE sessions SET
                    updated_at = ?,
                    acl_scope = ?,
                    weight_eligible = ?,
                    dialect = CASE WHEN ? != '' THEN ? ELSE dialect END,
                    model = CASE WHEN ? != '' THEN ? ELSE model END,
                    harness = CASE WHEN ? != '' THEN ? ELSE harness END
                WHERE session_id = ?
                """,
                (
                    now,
                    merged_acl,
                    merged_weight_int,
                    turn.dialect,
                    turn.dialect,
                    turn.model,
                    turn.model,
                    turn.harness,
                    turn.harness,
                    turn.session_id,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, created_at, updated_at, acl_scope, weight_eligible,
                    dialect, model, harness, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    turn.session_id,
                    now,
                    now,
                    acl_scope,
                    weight_int,
                    turn.dialect,
                    turn.model,
                    turn.harness,
                    _json_dumps(turn.metadata),
                ),
            )

        prefix_hash = canonical_messages_hash(turn.messages) if turn.messages else ""
        parent_turn_id = turn.parent_turn_id
        if parent_turn_id is None and turn.messages:
            parent_turn_id = self._resolve_parent_turn_id(conn, turn.session_id, turn.messages)

        has_assistant_reply = bool(turn.assistant_text or turn.tool_calls) and (
            turn.status_code == 0 or 200 <= turn.status_code < 400
        )
        if has_assistant_reply:
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": turn.assistant_text,
            }
            if turn.tool_calls:
                assistant_msg["tool_calls"] = turn.tool_calls
            post_turn_hash = canonical_messages_hash([*turn.messages, assistant_msg])
        else:
            post_turn_hash = ""

        # Final belt-and-suspenders enforcement before SQL INSERT.
        if turn.raw_redacted_count > 0 or turn.truncated:
            prompt_tids_json = None
            completion_tids_json = None
            logprobs_json = None
        else:
            prompt_tids_json = (
                _json_dumps(turn.prompt_token_ids) if turn.prompt_token_ids is not None else None
            )
            completion_tids_json = (
                _json_dumps(turn.completion_token_ids)
                if turn.completion_token_ids is not None
                else None
            )
            logprobs_json = _json_dumps(turn.logprobs) if turn.logprobs is not None else None

        conn.execute(
            """
            INSERT INTO turns (
                turn_id, session_id, parent_turn_id, prefix_hash, post_turn_hash,
                created_at, dialect, method, endpoint, model,
                status_code, streamed, truncated, latency_ms,
                acl_scope, weight_eligible, raw_redacted_count, redacted_kinds_json,
                messages_json, assistant_text, reasoning_text, tool_calls_json,
                finish_reason, usage_json,
                prompt_token_ids_json, completion_token_ids_json, logprobs_json,
                request_body_json, response_body_json, error, metadata_json
            ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?
            )
            """,
            (
                turn.turn_id,
                turn.session_id,
                parent_turn_id,
                prefix_hash,
                post_turn_hash,
                now,
                turn.dialect,
                turn.method,
                turn.endpoint,
                turn.model,
                int(turn.status_code),
                1 if turn.streamed else 0,
                1 if turn.truncated else 0,
                float(turn.latency_ms),
                acl_scope,
                weight_int,
                int(turn.raw_redacted_count),
                _json_dumps(turn.redacted_kinds),
                _json_dumps(turn.messages),
                turn.assistant_text,
                turn.reasoning_text,
                _json_dumps(turn.tool_calls),
                turn.finish_reason,
                _json_dumps(turn.usage),
                prompt_tids_json,
                completion_tids_json,
                logprobs_json,
                _json_dumps(turn.request_body),
                _json_dumps(turn.response_body),
                turn.error,
                _json_dumps(turn.metadata),
            ),
        )

    def enqueue_turn(self, turn: TurnRecord) -> bool:
        """Redact and enqueue ``turn`` without blocking; returns ``False`` on queue overflow."""
        if self._read_only:
            raise RuntimeError("Cannot write to a read-only ProxyStore")
        sanitized = _sanitize_turn_for_storage(
            turn,
            default_acl_scope=self.default_acl_scope,
            default_weight_eligible=self.default_weight_eligible,
        )
        dropped: int | None = None
        with self._cond:
            if self._closed:
                return False
            try:
                self._queue.put_nowait(sanitized)
            except queue.Full:
                self._dropped_writes += 1
                dropped = self._dropped_writes
            else:
                self._enqueued_writes += 1

        if dropped is not None:
            logger.warning(
                "Capture proxy write queue full (maxsize=%d); dropped turn %s (dropped_writes=%d)",
                self._max_queue_size,
                sanitized.turn_id,
                dropped,
            )
            return False
        return True

    def record_turn(self, turn: TurnRecord, *, wait: bool = False, timeout_s: float = 5.0) -> bool:
        """Convenience wrapper around :meth:`enqueue_turn`, optionally waiting for commit."""
        accepted = self.enqueue_turn(turn)
        if accepted and wait:
            return self.flush(timeout_s=timeout_s)
        return accepted

    def flush(self, timeout_s: float = 5.0) -> bool:
        """Wait until all currently enqueued writes have been committed to SQLite."""
        if self._read_only:
            return True
        deadline = time.monotonic() + float(timeout_s)
        with self._cond:
            target = self._enqueued_writes
            while (self._committed_writes + self._failed_writes) < target and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)
            return (self._committed_writes + self._failed_writes) >= target

    def close(self, timeout_s: float = 5.0) -> None:
        """Flush pending writes, checkpoint WAL, close writer, and re-enforce ``0600`` modes."""
        if self._read_only:
            return
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._closed_event.set()
            self._cond.notify_all()

        thread = self._writer_thread
        if thread is not None and thread.is_alive():
            with contextlib.suppress(queue.Full):
                self._queue.put_nowait(None)
            thread.join(timeout=float(timeout_s))
        _enforce_sqlite_file_modes(self.db_path)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- Queries & Exporters -------------------------------------------------

    def stats(self) -> dict[str, Any]:
        """Return queue accounting plus persisted session/turn/redaction counts."""
        with self._cond:
            base = {
                "db_path": str(self.db_path),
                "default_acl_scope": self.default_acl_scope,
                "default_weight_eligible": self.default_weight_eligible,
                "enqueued_writes": self._enqueued_writes,
                "committed_writes": self._committed_writes,
                "dropped_writes": self._dropped_writes,
                "failed_writes": self._failed_writes,
                "queue_size": self._queue.qsize(),
                "queue_maxsize": self._max_queue_size,
            }
        sessions_count = 0
        turns_count = 0
        redacted_turns = 0
        if self.db_path.exists():
            conn = self._open_read_conn()
            try:
                sessions_count = int(conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0])
                turns_count = int(conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0])
                redacted_turns = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM turns WHERE raw_redacted_count > 0"
                    ).fetchone()[0]
                )
            finally:
                conn.close()
        base["sessions_count"] = sessions_count
        base["turns_count"] = turns_count
        base["redacted_turns_count"] = redacted_turns
        return base

    def query_sessions(
        self,
        *,
        acl_scope: str | None = None,
        model: str | None = None,
        dialect: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List captured sessions with aggregated turn and redaction counts."""
        if acl_scope is not None:
            acl_scope = validate_acl_scope(acl_scope)
        clauses: list[str] = []
        params: list[Any] = []
        if acl_scope is not None:
            clauses.append("s.acl_scope = ?")
            params.append(acl_scope)
        if model is not None:
            clauses.append("s.model = ?")
            params.append(model)
        if dialect is not None:
            clauses.append("s.dialect = ?")
            params.append(dialect)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                s.session_id,
                s.created_at,
                s.updated_at,
                s.acl_scope,
                s.weight_eligible,
                s.dialect,
                s.model,
                s.harness,
                s.metadata_json,
                COUNT(t.seq) AS turn_count,
                COALESCE(SUM(CASE WHEN t.raw_redacted_count > 0 THEN 1 ELSE 0 END), 0) AS redacted_turns
            FROM sessions s
            LEFT JOIN turns t ON t.session_id = s.session_id
            {where_sql}
            GROUP BY s.session_id
            ORDER BY s.updated_at DESC, s.session_id ASC
            LIMIT ? OFFSET ?
        """
        params.extend([max(1, int(limit)), max(0, int(offset))])
        conn = self._open_read_conn()
        try:
            rows = conn.execute(sql, params).fetchall()
        finally:
            conn.close()
        return [
            {
                "session_id": str(r["session_id"]),
                "created_at": str(r["created_at"]),
                "updated_at": str(r["updated_at"]),
                "acl_scope": str(r["acl_scope"]),
                "weight_eligible": bool(r["weight_eligible"]),
                "dialect": str(r["dialect"]),
                "model": str(r["model"]),
                "harness": str(r["harness"]),
                "metadata": _json_loads(r["metadata_json"], {}),
                "turn_count": int(r["turn_count"]),
                "redacted_turns": int(r["redacted_turns"]),
            }
            for r in rows
        ]

    @staticmethod
    def _decode_turn_row(row: sqlite3.Row) -> dict[str, Any]:
        raw_redacted = int(row["raw_redacted_count"])
        truncated = bool(row["truncated"])
        drop_tokens = raw_redacted > 0 or truncated
        prompt_tids = (
            None if drop_tokens else _json_loads(row["prompt_token_ids_json"], None)
        )
        completion_tids = (
            None if drop_tokens else _json_loads(row["completion_token_ids_json"], None)
        )
        logprobs = None if drop_tokens else _json_loads(row["logprobs_json"], None)
        return {
            "seq": int(row["seq"]),
            "turn_id": str(row["turn_id"]),
            "session_id": str(row["session_id"]),
            "parent_turn_id": row["parent_turn_id"],
            "prefix_hash": str(row["prefix_hash"]),
            "post_turn_hash": str(row["post_turn_hash"]),
            "created_at": str(row["created_at"]),
            "dialect": str(row["dialect"]),
            "method": str(row["method"]),
            "endpoint": str(row["endpoint"]),
            "model": str(row["model"]),
            "status_code": int(row["status_code"]),
            "streamed": bool(row["streamed"]),
            "truncated": bool(row["truncated"]),
            "latency_ms": float(row["latency_ms"]),
            "acl_scope": str(row["acl_scope"]),
            "weight_eligible": bool(row["weight_eligible"]),
            "raw_redacted_count": raw_redacted,
            "redacted_kinds": _json_loads(row["redacted_kinds_json"], {}),
            "messages": _json_loads(row["messages_json"], []),
            "assistant_text": str(row["assistant_text"]),
            "reasoning_text": str(row["reasoning_text"]),
            "tool_calls": _json_loads(row["tool_calls_json"], []),
            "finish_reason": str(row["finish_reason"]),
            "usage": _json_loads(row["usage_json"], {}),
            "prompt_token_ids": prompt_tids,
            "completion_token_ids": completion_tids,
            "logprobs": logprobs,
            "request_body": _json_loads(row["request_body_json"], {}),
            "response_body": _json_loads(row["response_body_json"], {}),
            "error": str(row["error"]),
            "metadata": _json_loads(row["metadata_json"], {}),
        }

    def get_session_turns(self, session_id: str) -> list[dict[str, Any]]:
        """Return all persisted turns for ``session_id`` ordered by capture sequence."""
        conn = self._open_read_conn()
        try:
            rows = conn.execute(
                "SELECT * FROM turns WHERE session_id = ? ORDER BY seq ASC",
                (session_id,),
            ).fetchall()
        finally:
            conn.close()
        return [self._decode_turn_row(r) for r in rows]

    def _select_session_ids(self, session_ids: Sequence[str] | None) -> list[str]:
        if session_ids is not None:
            return [str(s) for s in session_ids]
        conn = self._open_read_conn()
        try:
            rows = conn.execute(
                "SELECT session_id FROM sessions ORDER BY created_at ASC, session_id ASC"
            ).fetchall()
        finally:
            conn.close()
        return [str(r[0]) for r in rows]

    def export_jsonl(
        self,
        out_path: str | Path,
        *,
        session_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Export pre-redacted turns to JSONL with strict token-ID redaction guarantees."""
        dest = Path(out_path).expanduser()
        selected_sessions = self._select_session_ids(session_ids)
        lines: list[str] = []
        total_turns = 0
        for sid in selected_sessions:
            for turn in self.get_session_turns(sid):
                record: dict[str, Any] = {
                    "session_id": turn["session_id"],
                    "turn_id": turn["turn_id"],
                    "parent_turn_id": turn["parent_turn_id"],
                    "prefix_hash": turn["prefix_hash"],
                    "post_turn_hash": turn["post_turn_hash"],
                    "created_at": turn["created_at"],
                    "dialect": turn["dialect"],
                    "endpoint": turn["endpoint"],
                    "model": turn["model"],
                    "status_code": turn["status_code"],
                    "streamed": turn["streamed"],
                    "truncated": turn["truncated"],
                    "latency_ms": turn["latency_ms"],
                    "acl_scope": turn["acl_scope"],
                    "weight_eligible": turn["weight_eligible"],
                    "raw_redacted_count": turn["raw_redacted_count"],
                    "redacted_kinds": turn["redacted_kinds"],
                    "messages": turn["messages"],
                    "assistant_text": turn["assistant_text"],
                    "reasoning_text": turn["reasoning_text"],
                    "tool_calls": turn["tool_calls"],
                    "finish_reason": turn["finish_reason"],
                    "usage": turn["usage"],
                    "prompt_token_ids": (
                        turn["prompt_token_ids"]
                        if turn["raw_redacted_count"] == 0 and not turn["truncated"]
                        else None
                    ),
                    "completion_token_ids": (
                        turn["completion_token_ids"]
                        if turn["raw_redacted_count"] == 0 and not turn["truncated"]
                        else None
                    ),
                    "logprobs": (
                        turn["logprobs"]
                        if turn["raw_redacted_count"] == 0 and not turn["truncated"]
                        else None
                    ),
                    "error": turn["error"],
                }
                lines.append(json.dumps(record, ensure_ascii=False))
                total_turns += 1

        content = ("\n".join(lines) + "\n") if lines else ""
        _write_private_text(dest, content)
        return {
            "path": str(dest),
            "format": "jsonl",
            "sessions": len(selected_sessions),
            "turns": total_turns,
        }

    def _build_atif_trajectory(self, session_id: str) -> dict[str, Any]:
        conn = self._open_read_conn()
        try:
            sess_row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        finally:
            conn.close()

        turns = self.get_session_turns(session_id)
        scope_candidates: list[str] = []
        if sess_row is not None and sess_row["acl_scope"]:
            scope_candidates.append(validate_acl_scope(str(sess_row["acl_scope"])))
        for turn in turns:
            if turn.get("acl_scope"):
                scope_candidates.append(validate_acl_scope(str(turn["acl_scope"])))
        if scope_candidates:
            merged_acl = intersect_acl_scopes(scope_candidates)
            if merged_acl is None:
                distinct = sorted(set(scope_candidates))
                raise ValueError(
                    f"Refusing to export session {session_id!r} with incompatible ACL scopes "
                    f"({', '.join(distinct)})."
                )
            acl_scope = merged_acl
        else:
            acl_scope = self.default_acl_scope

        elig_flags: list[bool] = []
        if sess_row is not None and sess_row["weight_eligible"] is not None:
            elig_flags.append(bool(sess_row["weight_eligible"]))
        for turn in turns:
            if turn.get("weight_eligible") is not None:
                elig_flags.append(bool(turn["weight_eligible"]))
        weight_eligible = all(elig_flags) if elig_flags else self.default_weight_eligible
        agent_name = (
            str(sess_row["harness"]) if sess_row is not None and sess_row["harness"] else "actuator-proxy"
        )
        model_name = (
            str(sess_row["model"])
            if sess_row is not None and sess_row["model"]
            else next((t["model"] for t in turns if t["model"]), "unknown")
        )
        dialect = (
            str(sess_row["dialect"])
            if sess_row is not None and sess_row["dialect"]
            else (turns[0]["dialect"] if turns else "other")
        )

        steps: list[dict[str, Any]] = []
        step_id = 1
        emitted_len_by_turn: dict[str, int] = {}
        agent_step_by_turn: dict[str, dict[str, Any]] = {}
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_redacted = 0

        for turn in turns:
            total_redacted += int(turn["raw_redacted_count"])
            usage = turn["usage"] or {}
            total_prompt_tokens += int(usage.get("prompt_tokens", 0))
            total_completion_tokens += int(usage.get("completion_tokens", 0))

            msgs: list[dict[str, Any]] = list(turn["messages"] or [])
            parent_id = turn["parent_turn_id"]
            start_idx = 0
            parent_agent_step: dict[str, Any] | None = None
            if parent_id and parent_id in emitted_len_by_turn:
                prev_len = emitted_len_by_turn[parent_id]
                if len(msgs) >= prev_len:
                    start_idx = prev_len
                    parent_agent_step = agent_step_by_turn.get(parent_id)

            new_msgs = msgs[start_idx:]
            pending_obs: list[dict[str, Any]] = []
            for msg in new_msgs:
                role = str(msg.get("role") or "user").lower()
                if role == "tool":
                    pending_obs.append(
                        {
                            "source_call_id": str(msg.get("tool_call_id") or ""),
                            "content": str(msg.get("content") or ""),
                        }
                    )
                    continue
                if pending_obs:
                    target_step = parent_agent_step or (
                        steps[-1] if steps and steps[-1].get("source") == "agent" else None
                    )
                    if target_step is not None:
                        obs = target_step.setdefault("observation", {"results": []})
                        obs["results"].extend(pending_obs)
                    pending_obs = []
                    parent_agent_step = None

                if role in ("system", "developer"):
                    steps.append(
                        {
                            "step_id": step_id,
                            "timestamp": turn["created_at"],
                            "source": "system",
                            "message": str(msg.get("content") or ""),
                        }
                    )
                    step_id += 1
                elif role == "user":
                    steps.append(
                        {
                            "step_id": step_id,
                            "timestamp": turn["created_at"],
                            "source": "user",
                            "message": str(msg.get("content") or ""),
                        }
                    )
                    step_id += 1
                elif role == "assistant":
                    hist_step: dict[str, Any] = {
                        "step_id": step_id,
                        "timestamp": turn["created_at"],
                        "source": "agent",
                        "model_name": turn["model"] or model_name,
                        "message": str(msg.get("content") or ""),
                    }
                    if msg.get("tool_calls"):
                        hist_step["tool_calls"] = [
                            {
                                "tool_call_id": str(tc.get("id") or f"call_{step_id}_{i}"),
                                "function_name": str(tc.get("name") or ""),
                                "arguments": tc.get("arguments", {}),
                            }
                            for i, tc in enumerate(msg["tool_calls"])
                            if isinstance(tc, Mapping)
                        ]
                    steps.append(hist_step)
                    step_id += 1

            if pending_obs:
                target_step = parent_agent_step or (
                    steps[-1] if steps and steps[-1].get("source") == "agent" else None
                )
                if target_step is not None:
                    obs = target_step.setdefault("observation", {"results": []})
                    obs["results"].extend(pending_obs)

            metrics: dict[str, Any] = {}
            if "prompt_tokens" in usage:
                metrics["prompt_tokens"] = usage["prompt_tokens"]
            if "completion_tokens" in usage:
                metrics["completion_tokens"] = usage["completion_tokens"]
            if turn["raw_redacted_count"] == 0 and not turn["truncated"]:
                if turn["prompt_token_ids"] is not None:
                    metrics["prompt_token_ids"] = turn["prompt_token_ids"]
                if turn["completion_token_ids"] is not None:
                    metrics["completion_token_ids"] = turn["completion_token_ids"]
                if turn["logprobs"] is not None:
                    metrics["logprobs"] = turn["logprobs"]

            agent_step: dict[str, Any] = {
                "step_id": step_id,
                "timestamp": turn["created_at"],
                "source": "agent",
                "model_name": turn["model"] or model_name,
                "message": turn["assistant_text"],
                "extra": {
                    "turn_id": turn["turn_id"],
                    "parent_turn_id": turn["parent_turn_id"],
                    "dialect": turn["dialect"],
                    "endpoint": turn["endpoint"],
                    "status_code": turn["status_code"],
                    "streamed": turn["streamed"],
                    "truncated": turn["truncated"],
                    "finish_reason": turn["finish_reason"],
                    "latency_ms": turn["latency_ms"],
                    "acl_scope": turn["acl_scope"],
                    "weight_eligible": turn["weight_eligible"],
                    "raw_redacted_count": turn["raw_redacted_count"],
                },
            }
            if turn["reasoning_text"]:
                agent_step["reasoning_content"] = turn["reasoning_text"]
            if turn["tool_calls"]:
                agent_step["tool_calls"] = [
                    {
                        "tool_call_id": str(tc.get("id") or f"call_{step_id}_{i}"),
                        "function_name": str(tc.get("name") or ""),
                        "arguments": tc.get("arguments", {}),
                    }
                    for i, tc in enumerate(turn["tool_calls"])
                    if isinstance(tc, Mapping)
                ]
            if metrics:
                agent_step["metrics"] = metrics
            steps.append(agent_step)
            step_id += 1

            emitted_len_by_turn[turn["turn_id"]] = len(msgs) + 1
            agent_step_by_turn[turn["turn_id"]] = agent_step

        return {
            "schema_version": "ATIF-v1.7",
            "session_id": session_id,
            "agent": {
                "name": agent_name,
                "version": "1",
                "model_name": model_name,
                "extra": {
                    "dialect": dialect,
                    "acl_scope": acl_scope,
                    "weight_eligible": weight_eligible,
                },
            },
            "steps": steps,
            "final_metrics": {
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "total_steps": len(steps),
            },
            "extra": {
                "acl_scope": acl_scope,
                "weight_eligible": weight_eligible,
                "pre_redacted": True,
                "raw_redacted_count": total_redacted,
            },
        }

    def export_atif(
        self,
        out_path: str | Path,
        *,
        session_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Export captured sessions in ATIF-v1.7 format (pre-redacted, ACL-tagged).

        - If ``out_path`` ends with ``.jsonl``, writes one ATIF-v1.7 trajectory JSON object per line.
        - If ``out_path`` is an existing directory or has no file suffix, writes one
          ``<session_id>.atif.json`` file per session inside that directory.
        - Otherwise writes JSON (a single ATIF object when exporting 1 session, or a JSON list
          of ATIF objects when exporting multiple sessions).
        """
        dest = Path(out_path).expanduser()
        selected_sessions = self._select_session_ids(session_ids)
        trajectories = [self._build_atif_trajectory(sid) for sid in selected_sessions]
        total_turns = sum(len(self.get_session_turns(sid)) for sid in selected_sessions)
        written_files: list[str] = []

        if dest.suffix == ".jsonl":
            lines = [json.dumps(t, ensure_ascii=False) for t in trajectories]
            _write_private_text(dest, ("\n".join(lines) + "\n") if lines else "")
            written_files.append(str(dest))
        elif dest.is_dir() or not dest.suffix:
            _ensure_private_dir(dest)
            for traj in trajectories:
                safe_sid = _SAFE_FILENAME_RE.sub("_", str(traj["session_id"])).strip("._") or "session"
                target = dest / f"{safe_sid}.atif.json"
                _write_private_text(target, json.dumps(traj, indent=2, ensure_ascii=False) + "\n")
                written_files.append(str(target))
        else:
            payload: Any = trajectories[0] if len(trajectories) == 1 else trajectories
            _write_private_text(dest, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            written_files.append(str(dest))

        return {
            "path": str(dest),
            "format": "atif",
            "schema_version": "ATIF-v1.7",
            "sessions": len(trajectories),
            "turns": total_turns,
            "files": written_files,
        }

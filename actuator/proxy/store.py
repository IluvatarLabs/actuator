"""Pure-stdlib SQLite WAL capture store with dedicated writer thread and ATIF v1.7 export.

Enforces ``0700`` parent directory / ``0600`` DB+WAL+SHM permissions, unconditional pre-write
secret & PII redaction (dropping saved token IDs and logprobs on any redaction or truncation),
monotonic ACL & weight-eligibility tightening, and deterministic O(M) message-prefix DAG lineage.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Self
from urllib.parse import quote

from actuator.proxy._store_export import (
    _CLEAN_ATIF_STEM_RE as _CLEAN_ATIF_STEM_RE,
    _SAFE_FILENAME_RE as _SAFE_FILENAME_RE,
    _append_turn_atif_steps,
    _atif_filename_stem,
    _atif_record_owner,
    _flush_atif_obs as _flush_atif_obs,
    _format_atif_tool_calls as _format_atif_tool_calls,
    _verify_existing_export_owner,
)
from actuator.proxy._store_records import (
    _SCHEMA_SQL,
    _SYSTEM_SHARED_DIRS as _SYSTEM_SHARED_DIRS,
    _VFS_LOCK_ERRCODES as _VFS_LOCK_ERRCODES,
    DEFAULT_ACL_SCOPE,
    DEFAULT_QUEUE_MAXSIZE,
    TurnRecord,
    _canonical_message as _canonical_message,
    _canonical_tool_call as _canonical_tool_call,
    _canonical_turn_msg as _canonical_turn_msg,
    _classify_idless_turn as _classify_idless_turn,
    _compute_turn_hashes,
    _effective_direct_role as _effective_direct_role,
    _enforce_sqlite_file_modes,
    _ensure_private_dir,
    _is_vfs_locking_unsupported,
    _json_dumps,
    _json_loads,
    _norm_role_name as _norm_role_name,
    _precreate_private_file,
    _sanitize_turn_for_storage,
    _utc_now_iso,
    _validate_idless_turns as _validate_idless_turns,
    _write_private_text,
    canonical_messages_hash,
    reconstruct_turn_branches,
)
from actuator.proxy.redact import redact_text
from actuator.recipes.stages import intersect_acl_scopes, validate_acl_scope

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_ACL_SCOPE",
    "DEFAULT_QUEUE_MAXSIZE",
    "ProxyStore",
    "TurnRecord",
    "canonical_messages_hash",
    "reconstruct_turn_branches",
]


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
        self._queue: queue.Queue[tuple[TurnRecord, list[bool] | None] | None] = queue.Queue(
            maxsize=self._max_queue_size
        )
        self._cond = threading.Condition()
        self._enqueued_writes = self._committed_writes = self._dropped_writes = (
            self._failed_writes
        ) = self._unacked_failures = 0
        self._unacked_cells: dict[int, list[bool]] = {}
        self._closed = False
        self._writer_done = self._read_only
        self._closed_event = threading.Event()
        self._ready_event = threading.Event()
        self._init_error: BaseException | None = None
        self._writer_error: BaseException | None = None
        self._writer_thread: threading.Thread | None = None
        self._use_dotfile_vfs = False

        if not self._read_only:
            _ensure_private_dir(self.db_path.parent)
            for suffix in ("", "-wal", "-shm"):
                _precreate_private_file(Path(f"{self.db_path}{suffix}"), 0o600)
            self._writer_thread = threading.Thread(
                target=self._writer_loop, name="actuator-proxy-store-writer", daemon=True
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
    def dropped_writes(self) -> int | None:
        if self._read_only:
            return None
        with self._cond:
            return self._dropped_writes

    def _sqlite_uri(self, *params: str) -> str:
        base = f"file:{quote(str(self.db_path.resolve()), safe='/')}"
        return f"{base}?{'&'.join(params)}" if params else base

    def _connect_sqlite(
        self,
        primary: tuple[str, bool],
        fallback: tuple[str, bool],
        setup: Callable[[sqlite3.Connection, bool], None],
    ) -> tuple[sqlite3.Connection, bool]:
        attempts = (
            ((False, *fallback),)
            if self._use_dotfile_vfs
            else ((True, *primary), (False, *fallback))
        )
        for is_primary, target, uri in attempts:
            conn: sqlite3.Connection | None = None
            try:
                conn = sqlite3.connect(target, uri=uri, timeout=5.0)
                setup(conn, is_primary)
                return conn, is_primary
            except BaseException as exc:
                if conn is not None:
                    with contextlib.suppress(sqlite3.Error):
                        conn.close()
                if (
                    isinstance(exc, sqlite3.OperationalError)
                    and is_primary
                    and _is_vfs_locking_unsupported(exc)
                ):
                    self._use_dotfile_vfs = True
                    continue
                raise
        raise AssertionError("unreachable")

    def _open_conn(self) -> tuple[sqlite3.Connection, bool]:
        def _init(conn: sqlite3.Connection, use_wal: bool) -> None:
            conn.execute("PRAGMA journal_mode=WAL;" if use_wal else "PRAGMA journal_mode=DELETE;")
            _enforce_sqlite_file_modes(self.db_path)
            for stmt in (
                "PRAGMA synchronous=NORMAL;",
                "PRAGMA busy_timeout=5000;",
                "PRAGMA foreign_keys=ON;",
            ):
                conn.execute(stmt)
            conn.executescript(_SCHEMA_SQL)
            conn.executemany(
                "INSERT OR REPLACE INTO proxy_meta (key, value) VALUES (?, ?)",
                [("schema_version", "1"), ("opened_at", _utc_now_iso())],
            )
            conn.commit()
            _enforce_sqlite_file_modes(self.db_path)

        return self._connect_sqlite(
            (str(self.db_path), False), (self._sqlite_uri("vfs=unix-dotfile"), True), _init
        )

    def _open_read_conn(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"Capture database not found: {self.db_path}")

        def _init(conn: sqlite3.Connection, _primary: bool) -> None:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA query_only=ON;")
            conn.execute("PRAGMA schema_version;").fetchone()

        return self._connect_sqlite(
            (self._sqlite_uri("mode=ro"), True),
            (self._sqlite_uri("mode=ro", "vfs=unix-dotfile"), True),
            _init,
        )[0]

    def _writer_loop(self) -> None:
        conn: sqlite3.Connection | None = None
        use_wal = True
        try:
            conn, use_wal = self._open_conn()
        except BaseException as exc:
            self._init_error = exc
            with self._cond:
                self._writer_done = True
                self._cond.notify_all()
            self._ready_event.set()
            return

        self._ready_event.set()
        try:
            while True:
                try:
                    first = self._queue.get(timeout=0.25)
                except queue.Empty:
                    if self._closed_event.is_set() and self._queue.empty():
                        break
                    continue
                if first is None:
                    self._queue.task_done()
                    if self._closed_event.is_set() and self._queue.empty():
                        break
                    continue
                batch = [first]
                stop_after = False
                while len(batch) < 64:
                    try:
                        nxt = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        self._queue.task_done()
                        stop_after = True
                        break
                    batch.append(nxt)
                self._commit_batch(conn, batch)
                if (stop_after or self._closed_event.is_set()) and self._queue.empty():
                    break
        except BaseException as exc:
            with self._cond:
                self._writer_error = exc
            logger.error("Capture proxy writer loop exited unexpectedly: %s", redact_text(str(exc)))
        finally:
            if use_wal:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            with contextlib.suppress(sqlite3.Error):
                conn.close()
            _enforce_sqlite_file_modes(self.db_path)
            with self._cond:
                self._writer_done = True
                self._cond.notify_all()

    def _commit_batch(
        self, conn: sqlite3.Connection, batch: Sequence[tuple[TurnRecord, list[bool] | None]]
    ) -> None:
        staged = failed = committed = 0
        staged_cells: list[list[bool] | None] = []
        failed_cells: list[list[bool] | None] = []
        try:
            for item, cell in batch:
                try:
                    conn.execute("SAVEPOINT turn_write")
                    self._insert_turn(conn, item)
                    conn.execute("RELEASE SAVEPOINT turn_write")
                    staged += 1
                    staged_cells.append(cell)
                except Exception as exc:
                    with contextlib.suppress(sqlite3.Error):
                        conn.execute("ROLLBACK TO SAVEPOINT turn_write")
                        conn.execute("RELEASE SAVEPOINT turn_write")
                    failed += 1
                    failed_cells.append(cell)
                    logger.error(
                        "Capture proxy SQLite write failed for turn %s: %s",
                        item.turn_id,
                        redact_text(str(exc)),
                    )
            if staged:
                try:
                    conn.commit()
                    committed = staged
                except Exception as exc:
                    with contextlib.suppress(sqlite3.Error):
                        conn.rollback()
                    failed += staged
                    failed_cells.extend(staged_cells)
                    staged_cells.clear()
                    logger.error(
                        "Capture proxy SQLite commit failed for %d turn(s): %s",
                        staged,
                        redact_text(str(exc)),
                    )
            else:
                with contextlib.suppress(sqlite3.Error):
                    conn.rollback()
        finally:
            for _ in batch:
                self._queue.task_done()
            with self._cond:
                self._committed_writes += committed
                self._failed_writes += failed
                self._unacked_failures += failed
                for cell in staged_cells:
                    if cell is not None:
                        cell.append(True)
                for cell in failed_cells:
                    if cell is not None:
                        cell.extend((False, True))
                        self._unacked_cells[id(cell)] = cell
                self._cond.notify_all()

    def _resolve_parent_turn_id(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        messages: Sequence[Mapping[str, Any]],
        prefix_hashes: Sequence[str] | None = None,
    ) -> str | None:
        hashes = (
            list(prefix_hashes)
            if prefix_hashes is not None
            else (_compute_turn_hashes(messages)[0] if messages else [])
        )
        if not hashes:
            return None
        found: dict[str, str] = {}
        unique = list(dict.fromkeys(hashes))
        for start in range(0, len(unique), 500):
            chunk = unique[start : start + 500]
            q = ",".join("?" for _ in chunk)
            for post_hash, turn_id in conn.execute(
                (
                    "SELECT post_turn_hash, turn_id FROM turns WHERE session_id = ? AND "
                    f"post_turn_hash IN ({q}) ORDER BY seq ASC"
                ),
                (session_id, *chunk),
            ):
                found[str(post_hash)] = str(turn_id)
        return next((found[h] for h in reversed(hashes) if h in found), None)

    def _insert_turn(self, conn: sqlite3.Connection, turn: TurnRecord) -> None:
        now = turn.created_at or _utc_now_iso()
        acl_scope = validate_acl_scope(turn.acl_scope or self.default_acl_scope)
        weight_int = 1 if turn.weight_eligible else 0
        existing = conn.execute(
            "SELECT acl_scope, weight_eligible FROM sessions WHERE session_id = ?",
            (turn.session_id,),
        ).fetchone()
        if existing is not None:
            existing_acl = validate_acl_scope(str(existing[0]))
            merged_acl = intersect_acl_scopes([existing_acl, acl_scope])
            if merged_acl is None:
                raise ValueError(
                    (
                        f"Refusing to mix incompatible ACL scopes ({existing_acl!r} and "
                        f"{acl_scope!r}) in session {turn.session_id!r}."
                    )
                )
            conn.execute(
                "UPDATE sessions SET updated_at=?, acl_scope=?, weight_eligible=?, "
                "dialect=CASE WHEN ?!='' THEN ? ELSE dialect END, model=CASE WHEN ?!='' THEN ? ELSE model END, "
                "harness=CASE WHEN ?!='' THEN ? ELSE harness END WHERE session_id=?",
                (
                    now,
                    merged_acl,
                    min(1 if int(existing[1]) else 0, weight_int),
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
                (
                    "INSERT INTO sessions (session_id, created_at, updated_at, acl_scope, "
                    "weight_eligible, dialect, model, harness, metadata_json) VALUES (?, ?, "
                    "?, ?, ?, ?, ?, ?, ?)"
                ),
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

        has_reply = bool(turn.assistant_text or turn.tool_calls) and (
            turn.status_code == 0 or 200 <= turn.status_code < 400
        )
        assistant_msg = (
            {
                "role": "assistant",
                "content": turn.assistant_text,
                **({"tool_calls": turn.tool_calls} if turn.tool_calls else {}),
            }
            if has_reply
            else None
        )
        prefix_hashes, prefix_hash, post_turn_hash = _compute_turn_hashes(
            turn.messages, assistant_msg
        )
        parent_turn_id = turn.parent_turn_id
        if parent_turn_id is None and turn.messages:
            parent_turn_id = self._resolve_parent_turn_id(
                conn, turn.session_id, turn.messages, prefix_hashes
            )

        drop_tokens = turn.raw_redacted_count > 0 or turn.truncated
        prompt_tids_json = (
            None
            if (drop_tokens or turn.prompt_token_ids is None)
            else _json_dumps(turn.prompt_token_ids)
        )
        comp_tids_json = (
            None
            if (drop_tokens or turn.completion_token_ids is None)
            else _json_dumps(turn.completion_token_ids)
        )
        logprobs_json = (
            None if (drop_tokens or turn.logprobs is None) else _json_dumps(turn.logprobs)
        )

        conn.execute(
            "INSERT INTO turns (turn_id, session_id, parent_turn_id, prefix_hash, post_turn_hash, "
            "created_at, dialect, method, endpoint, model, status_code, streamed, truncated, latency_ms, "
            "acl_scope, weight_eligible, raw_redacted_count, redacted_kinds_json, messages_json, "
            "assistant_text, reasoning_text, tool_calls_json, finish_reason, usage_json, "
            "prompt_token_ids_json, completion_token_ids_json, logprobs_json, "
            "request_body_json, response_body_json, error, metadata_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                int(bool(turn.streamed)),
                int(bool(turn.truncated)),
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
                comp_tids_json,
                logprobs_json,
                _json_dumps(turn.request_body),
                _json_dumps(turn.response_body),
                turn.error,
                _json_dumps(turn.metadata),
            ),
        )

    def _enqueue(self, turn: TurnRecord, outcome: list[bool] | None = None) -> bool:
        if self._read_only:
            raise RuntimeError("Cannot write to a read-only ProxyStore")
        sanitized = _sanitize_turn_for_storage(
            turn,
            default_acl_scope=self.default_acl_scope,
            default_weight_eligible=self.default_weight_eligible,
        )
        dropped: int | None = None
        with self._cond:
            if self._closed or self._writer_done:
                return False
            try:
                self._queue.put_nowait((sanitized, outcome))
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

    def enqueue_turn(self, turn: TurnRecord) -> bool:
        """Redact and enqueue ``turn`` without blocking; returns ``False`` on queue overflow."""
        return self._enqueue(turn)

    def record_turn(self, turn: TurnRecord, *, wait: bool = False, timeout_s: float = 5.0) -> bool:
        """Enqueue ``turn`` and, when ``wait=True``, return ``True`` only if SQLite committed it."""
        if not wait:
            return self.enqueue_turn(turn)
        outcome: list[bool] = []
        if not self._enqueue(turn, outcome):
            return False
        deadline = time.monotonic() + float(timeout_s)
        with self._cond:
            while not outcome and not self._writer_done:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)
            if not outcome:
                return False
            if not outcome[0] and len(outcome) > 1 and outcome[1]:
                outcome[1] = False
                self._unacked_failures = max(0, self._unacked_failures - 1)
                self._unacked_cells.pop(id(outcome), None)
            return bool(outcome[0])

    def flush(self, timeout_s: float = 5.0) -> bool:
        """Wait for enqueued writes to settle; return ``True`` only if all drained with zero unacked write failures."""
        if self._read_only:
            return True
        deadline = time.monotonic() + float(timeout_s)
        with self._cond:
            target = self._enqueued_writes
            while (self._committed_writes + self._failed_writes) < target and not self._writer_done:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)
            settled = (self._committed_writes + self._failed_writes) >= target
            unacked = self._unacked_failures
            if settled and unacked:
                self._unacked_failures = 0
                for cell in self._unacked_cells.values():
                    cell[1] = False
                self._unacked_cells.clear()
            return settled and unacked == 0 and self._writer_error is None

    def close(self, timeout_s: float = 5.0, *, check_failures: bool = True) -> None:
        """Flush pending writes, verify drain completion, checkpoint WAL, and enforce ``0600`` modes."""
        if self._read_only:
            return
        with self._cond:
            if self._closed and self._writer_done:
                return
            first_close = not self._closed
            self._closed = True
            self._closed_event.set()
            self._cond.notify_all()
        thread = self._writer_thread
        if thread is not None and thread.is_alive():
            if first_close:
                with contextlib.suppress(queue.Full):
                    self._queue.put_nowait(None)
            thread.join(timeout=float(timeout_s))
        _enforce_sqlite_file_modes(self.db_path)
        still_alive = thread is not None and thread.is_alive()
        with self._cond:
            pending = self._enqueued_writes - (self._committed_writes + self._failed_writes)
            writer_err = self._writer_error
            unacked = self._unacked_failures
            if check_failures and unacked:
                self._unacked_failures = 0
                for cell in self._unacked_cells.values():
                    cell[1] = False
                self._unacked_cells.clear()
        if writer_err is not None:
            raise RuntimeError(
                (
                    f"ProxyStore writer failed during shutdown with {max(0, pending)} "
                    f"undrained write(s): {writer_err}"
                )
            ) from writer_err
        if still_alive or pending > 0:
            raise TimeoutError(
                (
                    f"ProxyStore.close() timed out after {timeout_s}s; writer drain "
                    f"incomplete (pending_writes={max(0, pending)}, writer_alive={still_alive}"
                    ")"
                )
            )
        if check_failures and unacked > 0:
            raise RuntimeError(
                (
                    f"ProxyStore.close() detected {unacked} unacknowledged write failure(s) "
                    "during shutdown"
                )
            )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def stats(self) -> dict[str, Any]:
        """Return persisted DB counts plus live writer counters (omitted on read-only handles)."""
        if self._read_only:
            base: dict[str, Any] = {
                "db_path": str(self.db_path),
                "read_only": True,
                "writer_stats_available": False,
            }
        else:
            with self._cond:
                base = {
                    "db_path": str(self.db_path),
                    "read_only": False,
                    "writer_stats_available": True,
                    "default_acl_scope": self.default_acl_scope,
                    "default_weight_eligible": self.default_weight_eligible,
                    "enqueued_writes": self._enqueued_writes,
                    "committed_writes": self._committed_writes,
                    "dropped_writes": self._dropped_writes,
                    "failed_writes": self._failed_writes,
                    "queue_size": self._queue.qsize(),
                    "queue_maxsize": self._max_queue_size,
                }
        sessions_count = turns_count = redacted_turns = 0
        if self.db_path.exists():
            with contextlib.closing(self._open_read_conn()) as conn:
                sessions_count = int(conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0])
                turns_count = int(conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0])
                redacted_turns = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM turns WHERE raw_redacted_count > 0"
                    ).fetchone()[0]
                )
        base.update(
            sessions_count=sessions_count,
            turns_count=turns_count,
            redacted_turns_count=redacted_turns,
        )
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
        clauses = []
        params = []
        if acl_scope is not None:
            clauses.append("s.acl_scope = ?")
            params.append(validate_acl_scope(acl_scope))
        if model is not None:
            clauses.append("s.model = ?")
            params.append(model)
        if dialect is not None:
            clauses.append("s.dialect = ?")
            params.append(dialect)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT s.session_id, s.created_at, s.updated_at, s.acl_scope, s.weight_eligible, "
            "s.dialect, s.model, s.harness, s.metadata_json, COUNT(t.seq) AS turn_count, "
            "COALESCE(SUM(CASE WHEN t.raw_redacted_count > 0 THEN 1 ELSE 0 END), 0) AS redacted_turns "
            f"FROM sessions s LEFT JOIN turns t ON t.session_id = s.session_id {where_sql} "
            "GROUP BY s.session_id ORDER BY s.updated_at DESC, s.session_id ASC LIMIT ? OFFSET ?"
        )
        params.extend([max(1, int(limit)), max(0, int(offset))])
        with contextlib.closing(self._open_read_conn()) as conn:
            rows = conn.execute(sql, params).fetchall()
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
        drop = raw_redacted > 0 or truncated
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
            "truncated": truncated,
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
            "prompt_token_ids": None if drop else _json_loads(row["prompt_token_ids_json"], None),
            "completion_token_ids": None
            if drop
            else _json_loads(row["completion_token_ids_json"], None),
            "logprobs": None if drop else _json_loads(row["logprobs_json"], None),
            "request_body": _json_loads(row["request_body_json"], {}),
            "response_body": _json_loads(row["response_body_json"], {}),
            "error": str(row["error"]),
            "metadata": _json_loads(row["metadata_json"], {}),
        }

    def get_session_turns(self, session_id: str) -> list[dict[str, Any]]:
        """Return all persisted turns for ``session_id`` ordered by capture sequence."""
        with contextlib.closing(self._open_read_conn()) as conn:
            rows = conn.execute(
                "SELECT * FROM turns WHERE session_id = ? ORDER BY seq ASC", (session_id,)
            ).fetchall()
        return [self._decode_turn_row(r) for r in rows]

    def _select_session_ids(self, session_ids: Sequence[str] | None) -> list[str]:
        if session_ids is not None:
            return [str(s) for s in session_ids]
        with contextlib.closing(self._open_read_conn()) as conn:
            rows = conn.execute(
                "SELECT session_id FROM sessions ORDER BY created_at ASC, session_id ASC"
            ).fetchall()
        return [str(r[0]) for r in rows]

    def _protected_db_paths(self) -> set[Path]:
        raw = self.db_path.expanduser()
        bases = {raw.parent.resolve(strict=False) / raw.name, raw.resolve(strict=False)}
        return {
            Path(f"{base}{sfx}").resolve(strict=False)
            for base in bases
            for sfx in ("", "-wal", "-shm", "-journal")
        }

    def _assert_safe_export_paths(self, paths: Sequence[Path]) -> None:
        protected = self._protected_db_paths()
        protected_norm = {os.path.normcase(str(p)) for p in protected}
        existing_protected = [p for p in protected if p.exists()]
        for target in paths:
            exp = target.expanduser()
            cands = (exp.parent.resolve(strict=False) / exp.name, exp.resolve(strict=False))
            for cand in cands:
                same_existing = cand.exists() and any(
                    os.path.samefile(cand, p) for p in existing_protected
                )
                if (
                    cand in protected
                    or os.path.normcase(str(cand)) in protected_norm
                    or same_existing
                ):
                    raise ValueError(
                        f"Refusing to export to {target}: destination resolves to the source SQLite database "
                        f"or its sidecar file ({self.db_path})."
                    )

    def export_jsonl(
        self, out_path: str | Path, *, session_ids: Sequence[str] | None = None
    ) -> dict[str, Any]:
        """Export pre-redacted turns to JSONL with strict token-ID redaction and ownership checks."""
        dest = Path(out_path).expanduser()
        self._assert_safe_export_paths([dest])
        selected = self._select_session_ids(session_ids)
        lines = []
        exported_sids = set()
        keep_keys = (
            "session_id",
            "turn_id",
            "parent_turn_id",
            "prefix_hash",
            "post_turn_hash",
            "created_at",
            "dialect",
            "endpoint",
            "model",
            "status_code",
            "streamed",
            "truncated",
            "latency_ms",
            "acl_scope",
            "weight_eligible",
            "raw_redacted_count",
            "redacted_kinds",
            "messages",
            "assistant_text",
            "reasoning_text",
            "tool_calls",
            "finish_reason",
            "usage",
            "error",
        )
        for sid in selected:
            for turn in self.get_session_turns(sid):
                safe_tokens = turn["raw_redacted_count"] == 0 and not turn["truncated"]
                rec = {k: turn[k] for k in keep_keys}
                rec.update(
                    prompt_token_ids=turn["prompt_token_ids"] if safe_tokens else None,
                    completion_token_ids=turn["completion_token_ids"] if safe_tokens else None,
                    logprobs=turn["logprobs"] if safe_tokens else None,
                )
                exported_sids.add(str(rec["session_id"]))
                lines.append(json.dumps(rec, ensure_ascii=False))
        self._verify_existing_export_owner(dest, expected_sessions=exported_sids, fmt="jsonl")
        _write_private_text(dest, ("\n".join(lines) + "\n") if lines else "")
        return {
            "path": str(dest),
            "format": "jsonl",
            "sessions": len(selected),
            "turns": len(lines),
        }

    def _resolve_session_policy(
        self, session_id: str, sess_row: sqlite3.Row | None, turns: Sequence[Mapping[str, Any]]
    ) -> tuple[str, bool]:
        scopes = [
            validate_acl_scope(str(v))
            for v in (
                [sess_row["acl_scope"]] if sess_row is not None and sess_row["acl_scope"] else []
            )
            + [t["acl_scope"] for t in turns if t.get("acl_scope")]
        ]
        if scopes:
            acl_scope = intersect_acl_scopes(scopes)
            if acl_scope is None:
                raise ValueError(
                    (
                        f"Refusing to export session {session_id!r} with incompatible ACL "
                        f"scopes ({', '.join(sorted(set(scopes)))})."
                    )
                )
        else:
            acl_scope = self.default_acl_scope
        elig = (
            [bool(sess_row["weight_eligible"])]
            if sess_row is not None and sess_row["weight_eligible"] is not None
            else []
        ) + [bool(t["weight_eligible"]) for t in turns if t.get("weight_eligible") is not None]
        return acl_scope, (all(elig) if elig else self.default_weight_eligible)

    _append_turn_atif_steps = staticmethod(_append_turn_atif_steps)

    def _build_atif_trajectories(self, session_id: str) -> tuple[list[dict[str, Any]], int]:
        with contextlib.closing(self._open_read_conn()) as conn:
            sess_row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        turns = self.get_session_turns(session_id)
        acl_scope, weight_eligible = self._resolve_session_policy(session_id, sess_row, turns)
        agent_name = (
            str(sess_row["harness"])
            if sess_row is not None and sess_row["harness"]
            else "actuator-proxy"
        )
        default_model = (
            str(sess_row["model"])
            if sess_row is not None and sess_row["model"]
            else next((t["model"] for t in turns if t["model"]), "unknown")
        )
        default_dialect = (
            str(sess_row["dialect"])
            if sess_row is not None and sess_row["dialect"]
            else (turns[0]["dialect"] if turns else "other")
        )
        branches = (
            reconstruct_turn_branches(
                turns,
                get_turn_id=lambda t: t.get("turn_id"),
                get_parent_id=lambda t: t.get("parent_turn_id"),
                context=f"session {session_id!r}",
            )
            if turns
            else [[]]
        )
        multi = len(branches) > 1
        out = []
        for bi, branch in enumerate(branches):
            model_name = next((t["model"] for t in branch if t.get("model")), default_model)
            dialect = (
                branch[0]["dialect"] if branch and branch[0].get("dialect") else default_dialect
            )
            steps = []
            emitted_len = {}
            agent_steps = {}
            step_id = 1
            tot_prompt = tot_comp = tot_redacted = 0
            for turn in branch:
                tot_redacted += int(turn["raw_redacted_count"])
                usage = turn["usage"] or {}
                tot_prompt += int(usage.get("prompt_tokens", 0))
                tot_comp += int(usage.get("completion_tokens", 0))
                step_id = self._append_turn_atif_steps(
                    turn, model_name, steps, step_id, emitted_len, agent_steps
                )
            root_id, leaf_id = (
                (str(branch[0]["turn_id"]), str(branch[-1]["turn_id"])) if branch else ("", "")
            )
            extra: dict[str, Any] = {
                "actuator_session_id": session_id,
                "acl_scope": acl_scope,
                "weight_eligible": weight_eligible,
                "pre_redacted": True,
                "raw_redacted_count": tot_redacted,
                **(
                    {"branch_root_turn_id": root_id, "branch_leaf_turn_id": leaf_id}
                    if branch
                    else {}
                ),
                **(
                    {
                        "source_session_id": session_id,
                        "branch_index": bi + 1,
                        "branch_count": len(branches),
                    }
                    if multi
                    else {}
                ),
            }
            out.append(
                {
                    "schema_version": "ATIF-v1.7",
                    "session_id": f"{session_id}#{leaf_id}" if (multi and leaf_id) else session_id,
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
                        "total_prompt_tokens": tot_prompt,
                        "total_completion_tokens": tot_comp,
                        "total_steps": len(steps),
                    },
                    "extra": extra,
                }
            )
        return out, len(turns)

    _atif_filename_stem = staticmethod(_atif_filename_stem)
    _atif_record_owner = staticmethod(_atif_record_owner)
    _verify_existing_export_owner = staticmethod(_verify_existing_export_owner)

    def _plan_atif_writes(
        self, dest: Path, trajectories: Sequence[dict[str, Any]]
    ) -> tuple[bool, list[tuple[Path, str]]]:
        self._assert_safe_export_paths([dest])
        exp_sessions = {str(t["extra"]["actuator_session_id"]) for t in trajectories}
        if dest.suffix == ".jsonl":
            self._verify_existing_export_owner(
                dest, expected_sessions=exp_sessions, fmt="atif_jsonl"
            )
            lines = [json.dumps(t, ensure_ascii=False) for t in trajectories]
            return False, [(dest, ("\n".join(lines) + "\n") if lines else "")]
        if dest.is_dir() or not dest.suffix:
            if dest.exists() and not dest.is_dir():
                raise ValueError(f"Refusing to export ATIF directory to existing file: {dest}")
            planned = []
            seen = set()
            for traj in trajectories:
                sid = str(traj["session_id"])
                src_sid = str(traj["extra"]["actuator_session_id"])
                target = dest / f"{self._atif_filename_stem(sid)}.atif.json"
                norm = os.path.normcase(str(target.resolve(strict=False)))
                if norm in seen:
                    raise ValueError(
                        f"Refusing ATIF export: multiple trajectories map to {target}."
                    )
                seen.add(norm)
                self._assert_safe_export_paths([target])
                self._verify_existing_export_owner(
                    target, expected_sessions={src_sid}, fmt="atif_json", expected_traj_id=sid
                )
                planned.append((target, json.dumps(traj, indent=2, ensure_ascii=False) + "\n"))
            return True, planned
        self._verify_existing_export_owner(
            dest,
            expected_sessions=exp_sessions,
            fmt="atif_json",
            expected_traj_id=(
                str(trajectories[0]["session_id"]) if len(trajectories) == 1 else None
            ),
        )
        payload: Any = trajectories[0] if len(trajectories) == 1 else list(trajectories)
        return False, [(dest, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")]

    def export_atif(
        self, out_path: str | Path, *, session_ids: Sequence[str] | None = None
    ) -> dict[str, Any]:
        """Export captured sessions in ATIF-v1.7 format (branch-separated, pre-redacted, ACL-tagged)."""
        dest = Path(out_path).expanduser()
        self._assert_safe_export_paths([dest])
        selected = self._select_session_ids(session_ids)
        trajectories = []
        total_turns = 0
        for sid in selected:
            branch_trajs, n_turns = self._build_atif_trajectories(sid)
            trajectories.extend(branch_trajs)
            total_turns += n_turns
        is_dir_export, planned = self._plan_atif_writes(dest, trajectories)
        if is_dir_export:
            _ensure_private_dir(dest)
        written_files = []
        for target, text in planned:
            _write_private_text(target, text)
            written_files.append(str(target))
        return {
            "path": str(dest),
            "format": "atif",
            "schema_version": "ATIF-v1.7",
            "sessions": len(selected),
            "trajectories": len(trajectories),
            "turns": total_turns,
            "files": written_files,
        }

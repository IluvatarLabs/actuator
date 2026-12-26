"""SQLite WAL capture store with single-worker executor, DAG lineage, and ATIF v1.7 export."""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import logging
import re
import sqlite3
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from operator import itemgetter
from pathlib import Path
from typing import Any

from actuator.io.atomic import atomic_write_json, atomic_write_jsonl, iter_jsonl_text
from actuator.io import sqlite
from actuator.net.redact import RedactionStats
from actuator.proxy.dialects import Answer
from actuator.proxy.redact import redact_object, redact_text, redact_url
from actuator.recipes.stages import intersect_acl_scopes, validate_acl_scope

logger = logging.getLogger(__name__)
DEFAULT_ACL_SCOPE = "org"
_QUEUE_LIMIT = 1024
ATIF_SCHEMA_VERSION = "ATIF-v1.7"
_TOKEN_FIELDS = ("prompt_token_ids", "completion_token_ids", "logprobs")
_BODIES = ("request_body", "response_body", "metadata")
_TEXTS = ("assistant_text", "reasoning_text", "error", "messages", "tool_calls", "logprobs")
_ATIF_EXTRA = (
    "turn_id",
    "parent_turn_id",
    "dialect",
    "endpoint",
    "status_code",
    "streamed",
    "truncated",
    "finish_reason",
    "latency_ms",
    "acl_scope",
    "weight_eligible",
    "raw_redacted_count",
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _jdumps(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _jloads(raw: str | None, default: Any) -> Any:
    try:
        return json.loads(raw) if raw else default
    except ValueError:
        return default


@dataclass
class TurnRecord(Answer):
    session_id: str
    dialect: str
    endpoint: str
    method: str = "POST"
    status_code: int = 200
    streamed: bool = False
    latency_ms: float = 0.0
    acl_scope: str | None = None
    weight_eligible: bool | None = None
    harness: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    request_body: dict[str, Any] = field(default_factory=dict)
    response_body: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_redacted_count: int = 0
    redacted_kinds: dict[str, int] = field(default_factory=dict)
    turn_id: str = field(default_factory=lambda: f"turn-{uuid.uuid4().hex[:16]}")
    parent_turn_id: str | None = None
    created_at: str = field(default_factory=_now)


_JSON_COLS = {
    f.name: None if f.default is None else f.default_factory()
    for f in fields(TurnRecord)
    if f.type.startswith(("dict", "list", "Any"))
}
"""Turn fields stored as JSON text, with what an unreadable one reads back as."""
_DB_FIELDS = [f.name for f in fields(TurnRecord) if f.name != "harness"]
_DB_FIELDS += ["prefix_hash", "post_turn_hash"]
_COLUMNS = {name: f"{name}_json" if name in _JSON_COLS else name for name in _DB_FIELDS}
_SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS proxy_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY, created_at TEXT, updated_at TEXT, acl_scope TEXT NOT NULL,
    weight_eligible INTEGER NOT NULL, dialect TEXT, model TEXT, harness TEXT, metadata_json TEXT);
CREATE TABLE IF NOT EXISTS turns (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, {", ".join(_COLUMNS.values())},
    UNIQUE (turn_id), FOREIGN KEY (session_id) REFERENCES sessions (session_id));
CREATE INDEX IF NOT EXISTS idx_turns_sess_seq ON turns (session_id, seq);
CREATE INDEX IF NOT EXISTS idx_turns_sess_post ON turns (session_id, post_turn_hash);
INSERT OR REPLACE INTO proxy_meta VALUES
    ('schema_version', '1'), ('opened_at', strftime('%Y-%m-%dT%H:%M:%fZ', 'now'));
"""


def _agent_step(steps: Sequence[Any], text: str, calls: Any, model: str | None) -> dict[str, Any]:
    number = len(steps) + 1
    asked = [
        {
            "tool_call_id": str(c.get("id") or f"call_{number}_{i}"),
            "function_name": str(c.get("name") or ""),
            "arguments": c.get("arguments", {}),
        }
        for i, c in enumerate(calls or ())
        if isinstance(c, Mapping)
    ]
    step = {
        "step_id": number,
        "source": "agent",
        "message": text,
        "model_name": model,
        "tool_calls": asked,
    }
    return {k: v for k, v in step.items() if v or k == "message"}


def append_message_steps(
    messages: Sequence[Mapping[str, Any]],
    steps: list[dict[str, Any]],
    *,
    timestamp: str | None = None,
    model_name: str | None = None,
    parent_step: dict[str, Any] | None = None,
) -> None:
    when = {"timestamp": timestamp} if timestamp else {}
    for m in messages:
        role = str(m.get("role") or "user").lower()
        text = str(m.get("content") or "")
        if role == "tool":
            asked = parent_step or (steps[-1] if steps else {})
            if asked.get("source") == "agent":
                result = {"source_call_id": str(m.get("tool_call_id") or ""), "content": text}
                asked.setdefault("observation", {"results": []})["results"].append(result)
            continue
        parent_step = None
        if role == "assistant":
            steps.append({**_agent_step(steps, text, m.get("tool_calls"), model_name), **when})
        elif role in ("user", "system", "developer"):
            source = "user" if role == "user" else "system"
            steps.append({"step_id": len(steps) + 1, "source": source, "message": text, **when})


def _prefix_hashes(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    digest = hashlib.sha256(b"[")
    prefixes: list[str] = []
    for m in messages:
        same = {k: m[k] for k in ("role", "content", "tool_call_id") if m.get(k) or k == "content"}
        if m.get("tool_calls"):
            same["tool_calls"] = [{k: c[k] for k in ("name", "arguments")} for c in m["tool_calls"]]
        digest.update((b"," if prefixes else b"") + _jdumps(same).encode())
        closed = digest.copy()
        closed.update(b"]")
        prefixes.append(closed.hexdigest())
    return prefixes


def reconstruct_turn_branches(
    turns: Sequence[Any], *, ids: Callable[[Any], tuple[Any, Any]], context: str = "session"
) -> list[list[Any]]:
    prefix = f"Refusing to reconstruct {context}:"
    by_id = {}
    parents = {}
    for turn in turns:
        tid, parent = (str(name or "").strip() for name in ids(turn))
        if not tid:
            raise ValueError(f"{prefix} ambiguous ancestry (some turns lack turn_id).")
        if tid in by_id:
            raise ValueError(f"{prefix} duplicate turn_id {tid!r} creates ambiguous ancestry.")
        by_id[tid] = turn
        parents[tid] = parent
    for tid, parent in parents.items():
        if parent and parent not in by_id:
            raise ValueError(f"{prefix} turn {tid!r} references missing parent_turn_id {parent!r}.")
    branches = []
    placed = set()
    continued = set(parents.values())
    for leaf in [tid for tid in by_id if tid not in continued]:
        path = [leaf]
        while parents[path[-1]] and len(path) <= len(by_id):
            path.append(parents[path[-1]])
        if len(path) <= len(by_id):
            placed.update(path)
            branches.append([by_id[tid] for tid in reversed(path)])
    stray = next((tid for tid in by_id if tid not in placed), None)
    if stray:
        raise ValueError(f"{prefix} cyclic parent_turn_id ancestry involving turn {stray!r}.")
    return branches


class ProxyStore(contextlib.AbstractContextManager):
    """Thread-safe SQLite WAL capture store, written by one worker so that no reply waits for it."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        default_acl_scope: str = DEFAULT_ACL_SCOPE,
        default_weight_eligible: bool = False,
        read_only: bool = False,
    ) -> None:
        self.db_path = Path(db_path).expanduser()
        self.default_acl_scope = validate_acl_scope(default_acl_scope)
        self.default_weight_eligible = default_weight_eligible
        self._read_only = read_only
        self._lock = threading.Lock()
        self._counts = dict.fromkeys(("enqueued", "committed", "dropped", "failed"), 0)
        self._reported = 0  # failed writes that a caller has been told about
        self._dotfile_locks = False
        self._conn: sqlite3.Connection | None = None
        self._worker: concurrent.futures.ThreadPoolExecutor | None = None
        if read_only:
            return
        sqlite.ensure_private_dir(self.db_path.parent)
        for suffix in ("", "-wal", "-shm"):
            sqlite.precreate_private_file(Path(f"{self.db_path}{suffix}"))
        self._worker = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="actuator-proxy"
        )
        try:
            self._conn = self._worker.submit(self._open).result(timeout=15.0)
        except BaseException as exc:
            self._worker.shutdown(wait=False)
            raise RuntimeError(f"Failed to init ProxyStore {self.db_path}: {exc}") from exc

    @classmethod
    def open_readonly(cls, db_path: str | Path) -> ProxyStore:
        return cls(db_path, read_only=True)

    def _open(self, *, read_only: bool = False) -> sqlite3.Connection:
        conn, wal = sqlite.open_sqlite(
            self.db_path,
            read_only=read_only,
            use_dotfile_vfs=self._dotfile_locks,
            row_factory=sqlite3.Row,
            on_open=None if read_only else lambda conn, _wal: conn.executescript(_SCHEMA_SQL),
        )
        self._dotfile_locks = self._dotfile_locks or not wal
        return conn

    def _read(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        with contextlib.closing(self._open(read_only=True)) as conn:
            return [dict(row) for row in conn.execute(sql, params)]

    def _write(self, turn: TurnRecord) -> bool:
        done = "committed"
        try:
            with self._conn:
                self._insert(self._conn, turn)
        except Exception as exc:
            logger.error("SQLite write failed for %s: %s", turn.turn_id, redact_text(str(exc)))
            done = "failed"
        with self._lock:
            self._counts[done] += 1
        return done == "committed"

    @staticmethod
    def _insert(conn: sqlite3.Connection, turn: TurnRecord) -> None:
        known = conn.execute(
            "SELECT acl_scope, weight_eligible FROM sessions WHERE session_id=?", (turn.session_id,)
        ).fetchone()
        scope = turn.acl_scope
        if known is not None:
            scope = intersect_acl_scopes([validate_acl_scope(known["acl_scope"]), scope])
        if scope is None:
            raise ValueError(f"Incompatible ACL scopes in session {turn.session_id!r}.")
        conn.execute(
            "INSERT INTO sessions (session_id, created_at, updated_at, acl_scope, weight_eligible,"
            " dialect, model, harness, metadata_json) VALUES (:session_id, :created_at,"
            " :created_at, :acl_scope, :weight_eligible, :dialect, :model, :harness, :metadata)"
            " ON CONFLICT(session_id) DO UPDATE SET updated_at=:created_at, acl_scope=:acl_scope,"
            " weight_eligible=:weight_eligible, dialect=COALESCE(NULLIF(:dialect, ''), dialect),"
            " model=COALESCE(NULLIF(:model, ''), model),"
            " harness=COALESCE(NULLIF(:harness, ''), harness)",
            {
                **vars(turn),
                "acl_scope": scope,
                "weight_eligible": turn.weight_eligible and (known is None or bool(known[1])),
                "metadata": _jdumps(turn.metadata),
            },
        )
        prefixes = _prefix_hashes(turn.messages)
        row = {**vars(turn), "prefix_hash": prefixes[-1] if prefixes else "", "post_turn_hash": ""}
        if turn.parent_turn_id is None:
            parent = conn.execute(
                "SELECT t.turn_id FROM json_each(?) AS p JOIN turns t"
                " ON t.session_id = ? AND t.post_turn_hash = p.value"
                " ORDER BY p.key DESC, t.seq DESC LIMIT 1",
                (json.dumps(prefixes), turn.session_id),
            ).fetchone()
            row["parent_turn_id"] = parent and parent[0]
        answered = turn.status_code == 0 or 200 <= turn.status_code < 400
        if answered and (turn.assistant_text or turn.tool_calls):
            reply = {
                "role": "assistant",
                "content": turn.assistant_text,
                "tool_calls": turn.tool_calls,
            }
            row["post_turn_hash"] = _prefix_hashes([*turn.messages, reply])[-1]
        packed = {k: _jdumps(row[k]) for k in _JSON_COLS if row[k] is not None}
        stored = {column: packed.get(name, row[name]) for name, column in _COLUMNS.items()}
        marks = ", ".join(f":{column}" for column in stored)
        conn.execute(f"INSERT INTO turns ({', '.join(stored)}) VALUES ({marks})", stored)

    def _submit(self, turn: TurnRecord) -> concurrent.futures.Future[bool] | None:
        if self._read_only:
            raise RuntimeError("Cannot write to a read-only ProxyStore")
        stats = RedactionStats()
        scope = self.default_acl_scope if turn.acl_scope is None else turn.acl_scope
        flag = turn.weight_eligible
        clean = replace(
            turn,
            session_id=turn.session_id.strip() or "default",
            endpoint=redact_url(turn.endpoint, stats),
            acl_scope=validate_acl_scope(scope),
            weight_eligible=bool(self.default_weight_eligible if flag is None else flag),
            usage={str(k): int(v) for k, v in turn.usage.items() if isinstance(v, int)},
            **{name: redact_object(getattr(turn, name), stats) for name in (*_TEXTS, *_BODIES)},
        )
        earlier = max(turn.raw_redacted_count, sum(turn.redacted_kinds.values()))
        clean.raw_redacted_count = earlier + stats.total
        stats.merge_counts(turn.redacted_kinds)
        clean.redacted_kinds = dict(sorted(stats.by_kind.items()))
        if clean.raw_redacted_count or clean.truncated:
            clean = replace(clean, **dict.fromkeys(_TOKEN_FIELDS))
        with self._lock:
            pending = self._counts["enqueued"] - self._counts["committed"] - self._counts["failed"]
            if self._worker is None or pending >= _QUEUE_LIMIT:
                self._counts["dropped"] += 1
                return None
            self._counts["enqueued"] += 1
            return self._worker.submit(self._write, clean)

    def enqueue_turn(self, turn: TurnRecord) -> bool:
        return self._submit(turn) is not None

    def record_turn(self, turn: TurnRecord, *, wait: bool = False, timeout_s: float = 5.0) -> bool:
        future = self._submit(turn)
        if future is None or not wait:
            return future is not None
        try:
            stored = future.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError:
            return False
        self._reported += not stored
        return stored

    def _unreported_failures(self) -> int:
        with self._lock:
            unreported = self._counts["failed"] - self._reported
            self._reported = self._counts["failed"]
        return unreported

    def flush(self, timeout_s: float = 5.0) -> bool:
        if self._worker is None:
            return True
        try:
            self._worker.submit(lambda: None).result(timeout=timeout_s)
        except (concurrent.futures.TimeoutError, RuntimeError):
            return False
        return not self._unreported_failures()

    def close(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            worker = self._worker
            self._worker = None
        if worker is None:
            return

        def finish() -> None:
            with contextlib.suppress(sqlite3.Error):
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            self._conn.close()
            sqlite.enforce_sqlite_file_modes(self.db_path)

        try:
            worker.submit(finish).result(timeout=timeout_s)
        except concurrent.futures.TimeoutError as exc:
            raise TimeoutError("ProxyStore.close() timed out") from exc
        finally:
            worker.shutdown(wait=False)
        failed = self._unreported_failures()
        if failed:
            raise RuntimeError(f"ProxyStore.close() saw {failed} unacknowledged write failure(s)")

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def stats(self) -> dict[str, Any]:
        out = {
            "db_path": str(self.db_path),
            "read_only": self._read_only,
            "writer_stats_available": not self._read_only,
            "sessions_count": 0,
            "turns_count": 0,
            "redacted_turns_count": 0,
        }
        if not self._read_only:
            with self._lock:
                c = self._counts
                out |= {
                    "default_acl_scope": self.default_acl_scope,
                    "default_weight_eligible": self.default_weight_eligible,
                    "queue_size": c["enqueued"] - c["committed"] - c["failed"],
                    "queue_maxsize": _QUEUE_LIMIT,
                    **{f"{name}_writes": count for name, count in c.items()},
                }
        if self.db_path.exists():
            out |= self._read(
                "SELECT (SELECT COUNT(*) FROM sessions) AS sessions_count, COUNT(*) AS turns_count,"
                " COALESCE(SUM(raw_redacted_count > 0), 0) AS redacted_turns_count FROM turns"
            )[0]
        return out

    def query_sessions(self, *, limit: int | None = 100) -> list[dict[str, Any]]:
        rows = self._read(
            "SELECT s.session_id, s.created_at, s.updated_at, s.acl_scope, s.weight_eligible, "
            "s.dialect, s.model, s.harness, s.metadata_json AS metadata, COUNT(t.seq) AS turn_count, "
            "COALESCE(SUM(t.raw_redacted_count > 0), 0) AS redacted_turns "
            "FROM sessions s LEFT JOIN turns t ON t.session_id = s.session_id "
            "GROUP BY s.session_id ORDER BY s.updated_at DESC, s.session_id ASC LIMIT ?",
            (-1 if limit is None else max(1, limit),),
        )
        for row in rows:
            row["weight_eligible"] = bool(row["weight_eligible"])
            row["metadata"] = _jloads(row["metadata"], {})
        return rows

    def get_session_turns(self, session_id: str) -> list[dict[str, Any]]:
        rows = self._read("SELECT * FROM turns WHERE session_id = ? ORDER BY seq", (session_id,))
        for row in rows:
            for name, empty in _JSON_COLS.items():
                row[name] = _jloads(row.pop(f"{name}_json"), empty)
            for name in ("streamed", "truncated", "weight_eligible"):
                row[name] = bool(row[name])
            if row["raw_redacted_count"] or row["truncated"]:
                row.update(dict.fromkeys(_TOKEN_FIELDS))
        return rows

    def _selected(self, session_ids: Sequence[str] | None) -> dict[str, list[dict[str, Any]]]:
        if session_ids is None:
            rows = self._read("SELECT session_id FROM sessions ORDER BY created_at, session_id")
            session_ids = [row["session_id"] for row in rows]
        return {sid: self.get_session_turns(sid) for sid in map(str, session_ids)}

    def _check_target(self, target: Path, sessions: set[str], kind: str) -> None:
        beside = str(target.resolve()).removeprefix(str(self.db_path.resolve()))
        if beside in ("", "-wal", "-shm", "-journal"):
            raise ValueError(
                f"Refusing to export to {target}: destination resolves to the source SQLite "
                f"database or its sidecar file ({self.db_path})."
            )
        if not target.exists() and not target.is_symlink():
            return
        if target.is_symlink() or target.is_dir():
            raise ValueError(f"Refusing {kind} export: {target} is not a regular file.")
        try:
            raw = target.read_text(encoding="utf-8")
            by_line = target.suffix == ".jsonl" or kind == "jsonl"
            found = list(map(json.loads, iter_jsonl_text(raw))) if by_line else json.loads(raw)
            items = found if isinstance(found, list) else [found]
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"Refusing {kind} export: cannot read existing file {target}: {exc}"
            ) from None
        owners = {
            str((it.get("extra") or {}).get("actuator_session_id") or it.get("session_id") or "")
            for it in items
            if isinstance(it, Mapping)
        } - {""}
        if not owners or owners != sessions:
            raise ValueError(
                f"Refusing {kind} export: existing file {target} belongs to {sorted(owners)!r}, "
                f"not {sorted(sessions)!r}."
            )

    def export_jsonl(
        self, out_path: str | Path, *, session_ids: Sequence[str] | None = None
    ) -> dict[str, Any]:
        dest = Path(out_path).expanduser()
        selected = self._selected(session_ids)
        self._check_target(dest, set(selected), "jsonl")
        kept = [name for name in _DB_FIELDS if name not in ("method", *_BODIES)]
        rows = [{k: t[k] for k in kept} for turns in selected.values() for t in turns]
        sqlite.ensure_private_dir(dest.parent)
        atomic_write_jsonl(dest, rows, mode=0o600)
        counts = {"sessions": len(selected), "turns": len(rows)}
        return {"path": str(dest), "format": "jsonl", **counts}

    def _trajectories(self, sid: str, turns: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        session = self._read("SELECT * FROM sessions WHERE session_id = ?", (sid,))
        rows = [*session, *turns]
        scope = intersect_acl_scopes([validate_acl_scope(r["acl_scope"]) for r in rows])
        if scope is None:
            raise ValueError(f"Incompatible ACL scopes in session {sid!r}.")
        access = {"acl_scope": scope, "weight_eligible": all(r["weight_eligible"] for r in rows)}
        branches = reconstruct_turn_branches(
            turns, ids=itemgetter("turn_id", "parent_turn_id"), context=f"session {sid!r}"
        )
        for idx, branch in enumerate(branches, 1):
            model = next((r["model"] for r in (*branch, *session) if r["model"]), "unknown")
            steps = _branch_steps(branch, model)
            leaf = branch[-1]["turn_id"]
            extra = {
                "actuator_session_id": sid,
                **access,
                "pre_redacted": True,
                "raw_redacted_count": sum(t["raw_redacted_count"] for t in branch),
                "branch_root_turn_id": branch[0]["turn_id"],
                "branch_leaf_turn_id": leaf,
            }
            if len(branches) > 1:
                extra |= {
                    "source_session_id": sid,
                    "branch_index": idx,
                    "branch_count": len(branches),
                }
            kinds = ("prompt_tokens", "completion_tokens")
            used = {f"total_{k}": sum(int(t["usage"].get(k, 0)) for t in branch) for k in kinds}
            yield {
                "schema_version": ATIF_SCHEMA_VERSION,
                "session_id": f"{sid}#{leaf}" if len(branches) > 1 else sid,
                "agent": {
                    "name": session[0]["harness"] or "actuator-proxy",
                    "version": "1",
                    "model_name": model,
                    "extra": {"dialect": branch[0]["dialect"] or "other", **access},
                },
                "steps": steps,
                "final_metrics": {**used, "total_steps": len(steps)},
                "extra": extra,
            }

    def export_atif(
        self, out_path: str | Path, *, session_ids: Sequence[str] | None = None
    ) -> dict[str, Any]:
        dest = Path(out_path).expanduser()
        selected = self._selected(session_ids)
        found = [t for sid, turns in selected.items() for t in self._trajectories(sid, turns)]
        files = {dest: found}
        if dest.is_dir() or not dest.suffix:
            if dest.exists() and not dest.is_dir():
                raise ValueError(f"Refusing to export ATIF directory to existing file: {dest}")
            files = {}
            for traj in found:
                name = traj["session_id"]
                safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("._").lower() or "session"
                if safe != name or not name[0].isalnum():
                    safe = f"{safe}-{hashlib.sha256(name.encode()).hexdigest()[:8]}"
                target = dest / f"{safe}.atif.json"
                if target in files:
                    raise ValueError(
                        f"Refusing ATIF export: multiple trajectories map to {target}."
                    )
                files[target] = [traj]
            sqlite.ensure_private_dir(dest)
        for target, held in files.items():
            self._check_target(target, {t["extra"]["actuator_session_id"] for t in held}, "ATIF")
        for target, held in files.items():
            sqlite.ensure_private_dir(target.parent)
            if target.suffix == ".jsonl":
                atomic_write_jsonl(target, held, mode=0o600)
            else:
                atomic_write_json(target, held[0] if len(held) == 1 else held, mode=0o600)
        return {
            "path": str(dest),
            "format": "atif",
            "schema_version": ATIF_SCHEMA_VERSION,
            "sessions": len(selected),
            "trajectories": len(found),
            "turns": sum(map(len, selected.values())),
            "files": [str(t) for t in files],
        }


def _branch_steps(branch: Sequence[Mapping[str, Any]], model: str) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    parent: dict[str, Any] | None = None
    seen = 0
    for turn in branch:
        msgs = turn["messages"]
        rep = seen if parent is not None and len(msgs) >= seen else 0
        name = turn["model"] or model
        when = turn["created_at"]
        append_message_steps(
            msgs[rep:], steps, timestamp=when, model_name=name, parent_step=parent if rep else None
        )
        counts = {k: turn["usage"].get(k) for k in ("prompt_tokens", "completion_tokens")}
        metrics = {**counts, **{k: turn[k] for k in _TOKEN_FIELDS}}
        parent = {
            **_agent_step(steps, turn["assistant_text"], turn["tool_calls"], name),
            "timestamp": when,
            "extra": {k: turn[k] for k in _ATIF_EXTRA},
            "reasoning_content": turn["reasoning_text"],
            "metrics": {k: v for k, v in metrics.items() if v is not None},
        }
        parent = {k: v for k, v in parent.items() if v or k == "message"}
        steps.append(parent)
        seen = len(msgs) + 1
    return steps

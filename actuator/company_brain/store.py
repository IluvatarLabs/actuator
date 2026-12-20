"""SQLite-backed ACL-pre-filtered document store for the Company Brain runtime.

Pure Apache-2.0 standard-library implementation using SQLite WAL mode with full-text
search (``fts5``) and a pure-Python term-frequency fallback. Enforces SQL-level ACL
pre-filtering (``WHERE revoked = 0 AND acl_scope IN (?, ...)``) strictly *before*
ranking or top-k selection, tracks monotonic ``corpus_epoch`` increments on every
mutation, and scrubs secrets, PII, and developer home paths prior to persistence.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from actuator.company_brain.acl import (
    COMPANY_BRAIN_SCHEMA,
    Principal,
    _chmod_safe,
    _ensure_secure_dir,
    _is_within_root,
    _scrub_text,
    _scrub_value,
    _utc_now_iso,
    is_scope_permitted,
    validate_acl_scope,
    validate_classification,
)
from actuator.errors import ActuatorRefusal

__all__ = [
    "BrainDocument",
    "CompanyBrainStore",
]

_SUPPORTED_SUFFIXES = frozenset({".jsonl", ".json", ".md", ".txt"})
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_HEX_PREFIX_RE = re.compile(r"^[0-9a-f]{12,64}$")


@dataclass(frozen=True)
class BrainDocument:
    """One document stored in the Company Brain SQLite corpus."""

    doc_id: str
    doc_sha: str
    title: str
    content: str
    acl_scope: str
    classification: str
    weight_eligible: bool
    revoked: bool
    ingested_at: str
    source_path: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "doc_sha": self.doc_sha,
            "title": self.title,
            "content": self.content,
            "acl_scope": self.acl_scope,
            "classification": self.classification,
            "weight_eligible": self.weight_eligible,
            "revoked": self.revoked,
            "ingested_at": self.ingested_at,
            "source_path": self.source_path,
            "metadata": dict(self.metadata),
        }


def _row_to_document(row: sqlite3.Row) -> BrainDocument:
    try:
        meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        if not isinstance(meta, dict):
            meta = {}
    except ValueError:
        meta = {}
    return BrainDocument(
        doc_id=str(row["doc_id"]),
        doc_sha=str(row["doc_sha"]),
        title=str(row["title"]),
        content=str(row["content"]),
        acl_scope=str(row["acl_scope"]),
        classification=str(row["classification"]),
        weight_eligible=bool(row["weight_eligible"]),
        revoked=bool(row["revoked"]),
        ingested_at=str(row["ingested_at"]),
        source_path=str(row["source_path"]) if row["source_path"] is not None else None,
        metadata=meta,
    )


def _extract_tokens(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _compute_content_sha(clean_content: str) -> str:
    """Compute SHA-256 of canonical normalized scrubbed document content."""
    return hashlib.sha256(clean_content.strip().encode("utf-8")).hexdigest()


def _parse_file_records(file_path: Path, display_source: str) -> list[dict[str, Any]]:
    suffix = file_path.suffix.lower()
    try:
        raw = file_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ActuatorRefusal(
            f"Unable to read document source {file_path}: {exc}",
            code="invalid_source",
            facts={"source_path": display_source},
        ) from None

    if suffix in (".md", ".txt"):
        if not raw.strip():
            return []
        title = file_path.stem
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                heading = stripped.lstrip("#").strip()
                if heading:
                    title = heading
                    break
        return [{"title": title, "content": raw, "source_path": display_source}]

    if suffix == ".jsonl":
        from actuator.data.jsonl import iter_jsonl_lines_numbered

        records: list[dict[str, Any]] = []
        for line_no, line in iter_jsonl_lines_numbered(raw):
            stripped = line.strip()
            try:
                parsed = json.loads(stripped)
            except ValueError as exc:
                raise ActuatorRefusal(
                    f"Malformed JSON on line {line_no} of {file_path}: {exc}",
                    code="invalid_source",
                    facts={"source_path": display_source, "line": line_no},
                ) from None
            if not isinstance(parsed, Mapping):
                raise ActuatorRefusal(
                    f"Expected JSON object on line {line_no} of {file_path}.",
                    code="invalid_source",
                    facts={"source_path": display_source, "line": line_no},
                )
            item = dict(parsed)
            item.setdefault("source_path", display_source)
            records.append(item)
        return records

    # .json
    if not raw.strip():
        return []
    try:
        parsed_doc = json.loads(raw)
    except ValueError as exc:
        raise ActuatorRefusal(
            f"Malformed JSON in {file_path}: {exc}",
            code="invalid_source",
            facts={"source_path": display_source},
        ) from None

    if isinstance(parsed_doc, list):
        candidates = parsed_doc
    elif isinstance(parsed_doc, Mapping):
        if isinstance(parsed_doc.get("documents"), list):
            candidates = parsed_doc["documents"]
        elif isinstance(parsed_doc.get("rows"), list):
            candidates = parsed_doc["rows"]
        else:
            candidates = [parsed_doc]
    else:
        raise ActuatorRefusal(
            f"Expected JSON object or list of document objects in {file_path}.",
            code="invalid_source",
            facts={"source_path": display_source},
        )

    out: list[dict[str, Any]] = []
    for idx, entry in enumerate(candidates):
        if not isinstance(entry, Mapping):
            raise ActuatorRefusal(
                f"Entry {idx} in {file_path} must be a JSON object.",
                code="invalid_source",
                facts={"source_path": display_source, "index": idx},
            )
        item = dict(entry)
        item.setdefault("source_path", display_source)
        out.append(item)
    return out


class CompanyBrainStore:
    """Persistent SQLite document store with strict SQL-level ACL pre-filtering."""

    def __init__(self, store_dir: str | Path) -> None:
        self.store_dir = _ensure_secure_dir(Path(store_dir).expanduser().resolve())
        self.db_path = self.store_dir / "brain.sqlite3"
        self._conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._has_fts = False
        try:
            self._init_db(use_wal=True)
        except sqlite3.OperationalError:
            # CIFS/SMB mounts without POSIX fcntl locks reject default SQLite locking;
            # reopen with SQLite's built-in unix-dotfile VFS and DELETE journaling.
            self.close()
            from urllib.parse import quote

            uri = f"file:{quote(str(self.db_path), safe='/')}?vfs=unix-dotfile"
            self._conn = sqlite3.connect(uri, uri=True, timeout=5.0)
            self._conn.row_factory = sqlite3.Row
            self._init_db(use_wal=False)
        self._tighten_db_permissions()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_conn", None) is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None  # type: ignore[assignment]

    def _tighten_db_permissions(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(f"{self.db_path}{suffix}")
            if candidate.exists():
                _chmod_safe(candidate, 0o600)

    def _init_db(self, *, use_wal: bool = True) -> None:
        with self._conn:
            if use_wal:
                try:
                    self._conn.execute("PRAGMA journal_mode=WAL;")
                except sqlite3.OperationalError:
                    # Network filesystems (e.g. SMB/CIFS) may reject WAL shm locking.
                    self._conn.execute("PRAGMA journal_mode=DELETE;")
            else:
                self._conn.execute("PRAGMA journal_mode=DELETE;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS corpus_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    doc_sha TEXT NOT NULL UNIQUE,
                    content_sha TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    acl_scope TEXT NOT NULL,
                    classification TEXT NOT NULL,
                    weight_eligible INTEGER NOT NULL DEFAULT 0,
                    revoked INTEGER NOT NULL DEFAULT 0,
                    ingested_at TEXT NOT NULL,
                    revoked_at TEXT,
                    source_path TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            existing_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(documents)").fetchall()
            }
            if "content_sha" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE documents ADD COLUMN content_sha TEXT NOT NULL DEFAULT ''"
                )
            missing_csha_rows = self._conn.execute(
                "SELECT rowid, content FROM documents WHERE content_sha IS NULL OR content_sha = ''"
            ).fetchall()
            for mrow in missing_csha_rows:
                self._conn.execute(
                    "UPDATE documents SET content_sha = ? WHERE rowid = ?",
                    (_compute_content_sha(str(mrow["content"])), int(mrow["rowid"])),
                )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS revoked_tombstones (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_sha TEXT NOT NULL,
                    content_sha TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    revoked_at TEXT NOT NULL,
                    UNIQUE (doc_sha, content_sha, doc_id)
                )
                """
            )
            self._conn.execute(
                """
                INSERT OR IGNORE INTO revoked_tombstones (doc_sha, content_sha, doc_id, revoked_at)
                SELECT doc_sha, content_sha, doc_id, COALESCE(revoked_at, ingested_at)
                FROM documents
                WHERE revoked = 1
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_documents_acl_revoked
                ON documents (revoked, acl_scope)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_documents_sha
                ON documents (doc_sha)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_documents_content_sha
                ON documents (content_sha)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_documents_doc_id
                ON documents (doc_id)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_revoked_tombstones_doc_sha
                ON revoked_tombstones (doc_sha)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_revoked_tombstones_content_sha
                ON revoked_tombstones (content_sha)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_revoked_tombstones_doc_id
                ON revoked_tombstones (doc_id)
                """
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO corpus_meta (key, value) VALUES ('corpus_epoch', '0')"
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO corpus_meta (key, value) VALUES ('schema_version', ?)",
                (COMPANY_BRAIN_SCHEMA,),
            )

        try:
            with self._conn:
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
                        title,
                        content,
                        content='documents',
                        content_rowid='rowid',
                        tokenize='porter unicode61'
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
                        INSERT INTO documents_fts(rowid, title, content)
                        VALUES (new.rowid, new.title, new.content);
                    END
                    """
                )
                self._conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN
                        INSERT INTO documents_fts(documents_fts, rowid, title, content)
                        VALUES ('delete', old.rowid, old.title, old.content);
                    END
                    """
                )
                self._conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS documents_au
                    AFTER UPDATE OF title, content ON documents BEGIN
                        INSERT INTO documents_fts(documents_fts, rowid, title, content)
                        VALUES ('delete', old.rowid, old.title, old.content);
                        INSERT INTO documents_fts(rowid, title, content)
                        VALUES (new.rowid, new.title, new.content);
                    END
                    """
                )
            self._has_fts = True
        except sqlite3.OperationalError:
            self._has_fts = False

    def get_corpus_epoch(self) -> int:
        row = self._conn.execute(
            "SELECT value FROM corpus_meta WHERE key = 'corpus_epoch'"
        ).fetchone()
        return int(row["value"]) if row is not None else 0

    def _bump_corpus_epoch(self) -> int:
        next_epoch = self.get_corpus_epoch() + 1
        self._conn.execute(
            "INSERT INTO corpus_meta (key, value) VALUES ('corpus_epoch', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(next_epoch),),
        )
        return next_epoch

    def ingest_documents(
        self,
        source: str | Path | Sequence[Mapping[str, Any]],
        *,
        acl_scope: str | None = None,
        classification: str | None = None,
        weight_eligible: bool | None = None,
        scrub_secrets: bool = True,
    ) -> dict[str, Any]:
        """Ingest documents from files, directories, or in-memory mappings into SQLite.

        Enforces fail-closed defaults: omitted ``weight_eligible`` always defaults to ``False``,
        omitted ``classification`` defaults to ``restricted``, invalid ``acl_scope`` or
        ``classification`` values are refused, symlinks escaping a source directory are skipped,
        and secrets/PII/home paths are scrubbed before persistence when ``scrub_secrets=True``.
        """
        default_scope = validate_acl_scope(acl_scope) if acl_scope is not None else None
        default_cls = (
            validate_classification(classification) if classification is not None else "restricted"
        )
        if weight_eligible is not None and not isinstance(weight_eligible, bool):
            raise ActuatorRefusal(
                f"weight_eligible must be a boolean, got {weight_eligible!r}.",
                code="invalid_weight_eligible",
                facts={"weight_eligible": weight_eligible},
            )
        default_weight_eligible = bool(weight_eligible) if weight_eligible is not None else False

        raw_records: list[dict[str, Any]] = []
        skipped_symlinks: list[str] = []

        if isinstance(source, (str, Path)):
            src_path = Path(source).expanduser()
            if not src_path.exists():
                raise ActuatorRefusal(
                    f"Company brain ingest source not found: {src_path}",
                    code="source_not_found",
                    facts={"source": str(src_path)},
                )
            if src_path.is_dir():
                root_resolved = src_path.resolve(strict=True)
                for dirpath, dirnames, filenames in os.walk(str(src_path), followlinks=False):
                    current_dir = Path(dirpath)
                    safe_dirs: list[str] = []
                    for dname in sorted(dirnames):
                        sub = current_dir / dname
                        if sub.is_symlink():
                            if not _is_within_root(sub, root_resolved):
                                skipped_symlinks.append(str(sub))
                            continue
                        safe_dirs.append(dname)
                    dirnames[:] = safe_dirs

                    for fname in sorted(filenames):
                        candidate = current_dir / fname
                        if candidate.is_symlink():
                            if not _is_within_root(candidate, root_resolved):
                                skipped_symlinks.append(str(candidate))
                                continue
                            # Even intra-root symlinks are skipped if pointing to directories
                            if not candidate.is_file():
                                continue
                        elif not _is_within_root(candidate, root_resolved):
                            skipped_symlinks.append(str(candidate))
                            continue
                        if candidate.suffix.lower() not in _SUPPORTED_SUFFIXES:
                            continue
                        rel_display = candidate.resolve().relative_to(root_resolved).as_posix()
                        raw_records.extend(_parse_file_records(candidate, rel_display))
            elif src_path.is_file():
                if src_path.suffix.lower() not in _SUPPORTED_SUFFIXES:
                    raise ActuatorRefusal(
                        f"Unsupported ingest file extension {src_path.suffix or '(none)'}; "
                        f"expected one of {', '.join(sorted(_SUPPORTED_SUFFIXES))}.",
                        code="invalid_source",
                        facts={"source": str(src_path)},
                    )
                raw_records.extend(_parse_file_records(src_path, src_path.name))
            else:
                raise ActuatorRefusal(
                    f"Ingest source is neither a readable file nor directory: {src_path}",
                    code="invalid_source",
                    facts={"source": str(src_path)},
                )
        elif isinstance(source, Sequence) and not isinstance(source, (bytes, bytearray)):
            for idx, entry in enumerate(source):
                if not isinstance(entry, Mapping):
                    raise ActuatorRefusal(
                        f"In-memory document at index {idx} must be a mapping.",
                        code="invalid_source",
                        facts={"index": idx},
                    )
                raw_records.append(dict(entry))
        else:
            raise ActuatorRefusal(
                "Ingest source must be a file path, directory path, or sequence of document mappings.",
                code="invalid_source",
            )

        now = _utc_now_iso()
        ingested = 0
        updated = 0
        skipped_revoked = 0
        doc_shas: list[str] = []
        redaction_counts: dict[str, int] = {}
        mutated = False

        with self._conn:
            for idx, record in enumerate(raw_records):
                raw_content = record.get("content", record.get("text"))
                if not isinstance(raw_content, str) or not raw_content.strip():
                    raise ActuatorRefusal(
                        f"Document record {idx} is missing non-empty 'content' text.",
                        code="invalid_source",
                        facts={"index": idx},
                    )
                raw_title = record.get("title")
                title_str = str(raw_title).strip() if raw_title is not None else ""
                if not title_str:
                    title_str = f"Document {idx + 1}"

                rec_scope = record.get("acl_scope")
                if rec_scope is None:
                    if default_scope is None:
                        raise ActuatorRefusal(
                            f"Document record {idx} is missing required acl_scope and no default acl_scope was provided.",
                            code="invalid_acl_scope",
                            facts={"index": idx},
                        )
                    doc_scope = default_scope
                else:
                    doc_scope = validate_acl_scope(rec_scope)

                rec_cls = record.get("classification")
                doc_cls = (
                    validate_classification(rec_cls) if rec_cls is not None else default_cls
                )

                if "weight_eligible" in record and record["weight_eligible"] is not None:
                    raw_we = record["weight_eligible"]
                    if not isinstance(raw_we, bool):
                        raise ActuatorRefusal(
                            f"Document record {idx} has non-boolean weight_eligible={raw_we!r}.",
                            code="invalid_weight_eligible",
                            facts={"index": idx, "weight_eligible": raw_we},
                        )
                    doc_weight_eligible = raw_we
                else:
                    doc_weight_eligible = default_weight_eligible

                raw_meta = record.get("metadata")
                metadata_dict = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
                raw_source_path = record.get("source_path")
                source_path_str = str(raw_source_path) if raw_source_path is not None else None

                if scrub_secrets:
                    clean_title, t_counts = _scrub_text(title_str)
                    clean_content, c_counts = _scrub_text(raw_content)
                    for k, v in t_counts.items():
                        redaction_counts[k] = redaction_counts.get(k, 0) + v
                    for k, v in c_counts.items():
                        redaction_counts[k] = redaction_counts.get(k, 0) + v
                    clean_meta = _scrub_value(metadata_dict, redaction_counts)
                    if source_path_str is not None:
                        source_path_str, p_counts = _scrub_text(source_path_str)
                        for k, v in p_counts.items():
                            redaction_counts[k] = redaction_counts.get(k, 0) + v
                else:
                    clean_title = title_str
                    clean_content = raw_content
                    clean_meta = metadata_dict

                canonical = json.dumps(
                    {
                        "acl_scope": doc_scope,
                        "classification": doc_cls,
                        "content": clean_content,
                        "title": clean_title,
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
                doc_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
                content_sha = _compute_content_sha(clean_content)
                raw_doc_id = record.get("doc_id")
                doc_id = (
                    str(raw_doc_id).strip()
                    if isinstance(raw_doc_id, str) and raw_doc_id.strip()
                    else f"doc_{doc_sha[:16]}"
                )
                meta_json = json.dumps(clean_meta, sort_keys=True, ensure_ascii=False)

                revoked_match = self._conn.execute(
                    """
                    SELECT 1 FROM revoked_tombstones
                    WHERE doc_sha = ? OR content_sha = ? OR doc_id = ?
                    LIMIT 1
                    """,
                    (doc_sha, content_sha, doc_id),
                ).fetchone()
                if revoked_match is None:
                    revoked_match = self._conn.execute(
                        """
                        SELECT 1 FROM documents
                        WHERE revoked = 1 AND (doc_sha = ? OR content_sha = ? OR doc_id = ?)
                        LIMIT 1
                        """,
                        (doc_sha, content_sha, doc_id),
                    ).fetchone()
                if revoked_match is not None:
                    skipped_revoked += 1
                    continue

                existing = self._conn.execute(
                    "SELECT rowid, revoked, weight_eligible, metadata_json, source_path "
                    "FROM documents WHERE doc_sha = ?",
                    (doc_sha,),
                ).fetchone()
                if existing is not None:
                    if int(existing["revoked"]) != 0:
                        skipped_revoked += 1
                        continue
                    if (
                        int(existing["weight_eligible"]) != int(doc_weight_eligible)
                        or str(existing["metadata_json"]) != meta_json
                        or existing["source_path"] != source_path_str
                    ):
                        self._conn.execute(
                            """
                            UPDATE documents
                            SET weight_eligible = ?, metadata_json = ?, source_path = ?
                            WHERE doc_sha = ?
                            """,
                            (int(doc_weight_eligible), meta_json, source_path_str, doc_sha),
                        )
                        updated += 1
                        mutated = True
                    doc_shas.append(doc_sha)
                    continue

                self._conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, doc_sha, content_sha, title, content, acl_scope, classification,
                        weight_eligible, revoked, ingested_at, source_path, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        doc_sha,
                        content_sha,
                        clean_title,
                        clean_content,
                        doc_scope,
                        doc_cls,
                        int(doc_weight_eligible),
                        now,
                        source_path_str,
                        meta_json,
                    ),
                )
                ingested += 1
                mutated = True
                doc_shas.append(doc_sha)

            epoch = self._bump_corpus_epoch() if mutated else self.get_corpus_epoch()

        self._tighten_db_permissions()
        return {
            "schema_version": COMPANY_BRAIN_SCHEMA,
            "ingested": ingested,
            "updated": updated,
            "skipped_revoked": skipped_revoked,
            "skipped_symlinks": skipped_symlinks,
            "doc_shas": doc_shas,
            "corpus_epoch": epoch,
            "redaction_counts": redaction_counts,
        }

    def _validate_principal_for_query(self, principal: Principal) -> tuple[str, ...]:
        if (
            not isinstance(principal, Principal)
            or not principal.authenticated
            or not isinstance(principal.principal_id, str)
            or not principal.principal_id.strip()
            or not principal.allowed_scopes
        ):
            raise ActuatorRefusal(
                "Retrieval refused: an authenticated Principal with non-empty allowed_scopes is required.",
                code="principal_unauthenticated",
            )
        clean_scopes: list[str] = []
        for scope in principal.allowed_scopes:
            try:
                clean_scopes.append(validate_acl_scope(scope))
            except ActuatorRefusal as exc:
                raise ActuatorRefusal(
                    f"Retrieval refused: invalid scope in principal.allowed_scopes: {exc}",
                    code="principal_unauthenticated",
                ) from None
        return tuple(sorted(set(clean_scopes)))

    def retrieve(
        self,
        query: str,
        *,
        principal: Principal,
        top_k: int = 5,
        include_revoked: bool = False,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k matching documents with SQL-level ACL pre-filtering BEFORE ranking.

        Never performs post-filtering after global top-k selection: the SQL ``WHERE`` clause
        restricts candidate rows to ``acl_scope IN (?, ...)`` (and ``revoked = 0`` unless
        ``include_revoked=True``) before any relevance scoring or ``LIMIT`` executes.
        """
        allowed_scopes = self._validate_principal_for_query(principal)
        if not isinstance(top_k, int) or top_k <= 0:
            return []

        tokens = _extract_tokens(str(query or ""))
        if not tokens:
            return []

        placeholders = ",".join("?" for _ in allowed_scopes)
        revoked_filter = "" if include_revoked else "d.revoked = 0 AND "

        hits: list[dict[str, Any]] = []
        if self._has_fts:
            fts_expr = " OR ".join(f'"{tok}"' for tok in dict.fromkeys(tokens))
            sql = (
                "SELECT d.doc_id, d.doc_sha, d.title, d.content, d.acl_scope, "
                "d.classification, d.weight_eligible, d.revoked, d.ingested_at, "
                "d.source_path, d.metadata_json, bm25(documents_fts) AS rank_score "
                "FROM documents_fts "
                "JOIN documents AS d ON d.rowid = documents_fts.rowid "
                f"WHERE documents_fts MATCH ? AND {revoked_filter}d.acl_scope IN ({placeholders}) "
                "ORDER BY rank_score ASC, d.rowid ASC "
                "LIMIT ?"
            )
            params: list[Any] = [fts_expr, *allowed_scopes, top_k]
            rows = self._conn.execute(sql, params).fetchall()
            for row in rows:
                doc = _row_to_document(row)
                if not is_scope_permitted(doc.acl_scope, allowed_scopes):
                    continue
                payload = doc.to_dict()
                payload["score"] = round(-float(row["rank_score"]), 6)
                hits.append(payload)
            return hits

        # Pure-Python fallback when SQLite lacks full-text search: STILL ACL-pre-filtered in SQL!
        revoked_sql = "" if include_revoked else "revoked = 0 AND "
        sql = (
            "SELECT doc_id, doc_sha, title, content, acl_scope, classification, "
            "weight_eligible, revoked, ingested_at, source_path, metadata_json "
            "FROM documents "
            f"WHERE {revoked_sql}acl_scope IN ({placeholders})"
        )
        rows = self._conn.execute(sql, list(allowed_scopes)).fetchall()
        if not rows:
            return []

        query_terms = list(dict.fromkeys(tokens))
        doc_tokens: list[tuple[BrainDocument, Counter[str], int]] = []
        df: Counter[str] = Counter()
        for row in rows:
            doc = _row_to_document(row)
            if not is_scope_permitted(doc.acl_scope, allowed_scopes):
                continue
            toks = _extract_tokens(f"{doc.title} {doc.content}")
            tf = Counter(toks)
            doc_tokens.append((doc, tf, max(len(toks), 1)))
            for term in query_terms:
                if term in tf:
                    df[term] += 1

        num_docs = len(doc_tokens)
        avg_len = sum(length for _, _, length in doc_tokens) / max(num_docs, 1)
        scored: list[tuple[float, BrainDocument]] = []
        k_param = 1.5
        b_param = 0.75
        for doc, tf, doc_len in doc_tokens:
            score = 0.0
            for term in query_terms:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                idf = math.log(1.0 + (num_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = freq + k_param * (1.0 - b_param + b_param * (doc_len / max(avg_len, 1.0)))
                score += idf * ((freq * (k_param + 1.0)) / denom)
            if score > 0.0:
                scored.append((score, doc))

        scored.sort(key=lambda item: (-item[0], item[1].doc_sha))
        for score, doc in scored[:top_k]:
            payload = doc.to_dict()
            payload["score"] = round(score, 6)
            hits.append(payload)
        return hits

    def list_documents(
        self,
        *,
        include_revoked: bool = False,
        acl_scope: str | None = None,
    ) -> list[BrainDocument]:
        clauses: list[str] = []
        params: list[Any] = []
        if not include_revoked:
            clauses.append("revoked = 0")
        if acl_scope is not None:
            clauses.append("acl_scope = ?")
            params.append(validate_acl_scope(acl_scope))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            "SELECT doc_id, doc_sha, title, content, acl_scope, classification, "
            "weight_eligible, revoked, ingested_at, source_path, metadata_json "
            f"FROM documents {where} ORDER BY rowid ASC",
            params,
        ).fetchall()
        return [_row_to_document(row) for row in rows]

    def get_document(self, doc_sha: str) -> BrainDocument | None:
        row = self._conn.execute(
            "SELECT doc_id, doc_sha, title, content, acl_scope, classification, "
            "weight_eligible, revoked, ingested_at, source_path, metadata_json "
            "FROM documents WHERE doc_sha = ?",
            (doc_sha.strip().lower(),),
        ).fetchone()
        return _row_to_document(row) if row is not None else None

    def find_by_sha_prefix(self, prefix: str) -> list[BrainDocument]:
        clean = prefix.strip().lower()
        if not _HEX_PREFIX_RE.fullmatch(clean):
            return []
        rows = self._conn.execute(
            "SELECT doc_id, doc_sha, title, content, acl_scope, classification, "
            "weight_eligible, revoked, ingested_at, source_path, metadata_json "
            "FROM documents WHERE doc_sha LIKE ? ORDER BY rowid ASC",
            (f"{clean}%",),
        ).fetchall()
        return [_row_to_document(row) for row in rows]

    def find_related_doc_shas(self, doc_sha: str) -> list[str]:
        """Return all ``doc_sha`` values sharing the same ``content_sha`` as ``doc_sha``."""
        clean_sha = doc_sha.strip().lower()
        target_row = self._conn.execute(
            "SELECT doc_sha, content, content_sha FROM documents WHERE doc_sha = ?",
            (clean_sha,),
        ).fetchone()
        if target_row is None:
            return []
        target_csha = (
            str(target_row["content_sha"])
            if target_row["content_sha"]
            else _compute_content_sha(str(target_row["content"]))
        )
        rows = self._conn.execute(
            "SELECT doc_sha FROM documents WHERE doc_sha = ? OR content_sha = ? ORDER BY rowid ASC",
            (clean_sha, target_csha),
        ).fetchall()
        return [str(r["doc_sha"]) for r in rows]

    def mark_revoked(self, doc_sha: str, *, revoked_at: str | None = None) -> int:
        ts = revoked_at or _utc_now_iso()
        clean_sha = doc_sha.strip().lower()
        with self._conn:
            target_row = self._conn.execute(
                "SELECT doc_id, doc_sha, content, content_sha FROM documents WHERE doc_sha = ?",
                (clean_sha,),
            ).fetchone()
            if target_row is None:
                raise ActuatorRefusal(
                    f"Document {doc_sha!r} not found in company brain store.",
                    code="doc_not_found",
                    facts={"doc_sha": doc_sha},
                )
            target_csha = (
                str(target_row["content_sha"])
                if target_row["content_sha"]
                else _compute_content_sha(str(target_row["content"]))
            )
            affected_rows = self._conn.execute(
                "SELECT doc_id, doc_sha, content, content_sha FROM documents "
                "WHERE doc_sha = ? OR content_sha = ?",
                (clean_sha, target_csha),
            ).fetchall()
            self._conn.execute(
                "UPDATE documents SET revoked = 1, revoked_at = ? "
                "WHERE doc_sha = ? OR content_sha = ?",
                (ts, clean_sha, target_csha),
            )
            for row in affected_rows:
                row_csha = (
                    str(row["content_sha"])
                    if row["content_sha"]
                    else _compute_content_sha(str(row["content"]))
                )
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO revoked_tombstones (
                        doc_sha, content_sha, doc_id, revoked_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (str(row["doc_sha"]), row_csha, str(row["doc_id"]), ts),
                )
            epoch = self._bump_corpus_epoch()
        self._tighten_db_permissions()
        return epoch

    def status(self) -> dict[str, Any]:
        by_acl: dict[str, int] = {}
        for row in self._conn.execute(
            "SELECT acl_scope, COUNT(*) AS cnt FROM documents WHERE revoked = 0 GROUP BY acl_scope"
        ).fetchall():
            by_acl[str(row["acl_scope"])] = int(row["cnt"])

        by_cls: dict[str, int] = {}
        for row in self._conn.execute(
            "SELECT classification, COUNT(*) AS cnt FROM documents WHERE revoked = 0 "
            "GROUP BY classification"
        ).fetchall():
            by_cls[str(row["classification"])] = int(row["cnt"])

        totals = self._conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN revoked = 0 THEN 1 ELSE 0 END) AS active,
                SUM(CASE WHEN revoked = 1 THEN 1 ELSE 0 END) AS revoked,
                SUM(CASE WHEN revoked = 0 AND weight_eligible = 1 THEN 1 ELSE 0 END) AS weight_eligible
            FROM documents
            """
        ).fetchone()
        return {
            "schema_version": COMPANY_BRAIN_SCHEMA,
            "db_path": str(self.db_path),
            "corpus_epoch": self.get_corpus_epoch(),
            "total": int(totals["total"] or 0),
            "active": int(totals["active"] or 0),
            "revoked": int(totals["revoked"] or 0),
            "weight_eligible": int(totals["weight_eligible"] or 0),
            "by_acl_scope": by_acl,
            "by_classification": by_cls,
            "fts_enabled": self._has_fts,
        }

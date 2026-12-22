"""SQLite-backed ACL-pre-filtered document store for the Company Brain runtime.

Pure Apache-2.0 stdlib core (with lazy optional PDF/DOCX extraction) using SQLite WAL mode,
full-text search (``fts5``), SQL-level ACL pre-filtering strictly before ranking/top-k,
monotonic ``corpus_epoch`` tracking, revocation tombstones, and pre-write secret/PII redaction.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Self
from urllib.parse import quote

from actuator.company_brain.acl import (
    COMPANY_BRAIN_SCHEMA,
    Principal,
    _chmod_safe,
    _ensure_secure_dir,
    _is_within_root,
    _read_json_records,
    _scrub_mapping,
    _utc_now_iso,
    is_scope_permitted,
    validate_acl_scope,
    validate_classification,
)
from actuator.errors import ActuatorRefusal

__all__ = ["BrainDocument", "CompanyBrainStore"]

_SUPPORTED_SUFFIXES = frozenset({".jsonl", ".json", ".md", ".txt", ".docx", ".pdf"})
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_HEX_PREFIX_RE = re.compile(r"^[0-9a-f]{12,64}$")
_MAX_DOCX_XML_BYTES = 50 * 1024 * 1024
_DOC_COLS = (
    "doc_id, doc_sha, title, content, acl_scope, classification, weight_eligible, revoked, "
    "ingested_at, source_path, metadata_json"
)
_TABLE_STMTS = (
    "CREATE TABLE IF NOT EXISTS corpus_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    (
        "CREATE TABLE IF NOT EXISTS documents (rowid INTEGER PRIMARY KEY AUTOINCREMENT, "
        "doc_id TEXT NOT NULL, doc_sha TEXT NOT NULL UNIQUE, content_sha TEXT NOT NULL "
        "DEFAULT '', title TEXT NOT NULL, content TEXT NOT NULL, acl_scope TEXT NOT NULL, "
        "classification TEXT NOT NULL, weight_eligible INTEGER NOT NULL DEFAULT 0, revoked "
        "INTEGER NOT NULL DEFAULT 0, ingested_at TEXT NOT NULL, revoked_at TEXT, source_path "
        "TEXT, metadata_json TEXT NOT NULL DEFAULT '{}')"
    ),
    (
        "CREATE TABLE IF NOT EXISTS revoked_tombstones (id INTEGER PRIMARY KEY "
        "AUTOINCREMENT, doc_sha TEXT NOT NULL, content_sha TEXT NOT NULL, doc_id TEXT NOT "
        "NULL, revoked_at TEXT NOT NULL, UNIQUE (doc_sha, content_sha, doc_id))"
    ),
)
_INDEX_DEFS = (
    ("documents_acl_revoked", "documents", "revoked, acl_scope"),
    ("documents_sha", "documents", "doc_sha"),
    ("documents_content_sha", "documents", "content_sha"),
    ("documents_doc_id", "documents", "doc_id"),
    ("revoked_tombstones_doc_sha", "revoked_tombstones", "doc_sha"),
    ("revoked_tombstones_content_sha", "revoked_tombstones", "content_sha"),
    ("revoked_tombstones_doc_id", "revoked_tombstones", "doc_id"),
)
_FTS_STMTS = (
    (
        "CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(title, content, "
        "content='documents', content_rowid='rowid', tokenize='porter unicode61')"
    ),
    (
        "CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN INSERT "
        "INTO documents_fts(rowid, title, content) VALUES (new.rowid, new.title, "
        "new.content); END"
    ),
    (
        "CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN INSERT "
        "INTO documents_fts(documents_fts, rowid, title, content) VALUES ('delete', "
        "old.rowid, old.title, old.content); END"
    ),
    (
        "CREATE TRIGGER IF NOT EXISTS documents_au AFTER UPDATE OF title, content ON "
        "documents BEGIN INSERT INTO documents_fts(documents_fts, rowid, title, content) "
        "VALUES ('delete', old.rowid, old.title, old.content); INSERT INTO "
        "documents_fts(rowid, title, content) VALUES (new.rowid, new.title, new.content); END"
    ),
)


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
        return {**asdict(self), "metadata": dict(self.metadata)}


def _row_to_document(row: sqlite3.Row) -> BrainDocument:
    try:
        meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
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
        metadata=meta if isinstance(meta, dict) else {},
    )


def _compute_content_sha(clean_content: str) -> str:
    return hashlib.sha256(clean_content.strip().encode("utf-8")).hexdigest()


def _row_csha(row: sqlite3.Row) -> str:
    return (
        str(row["content_sha"]) if row["content_sha"] else _compute_content_sha(str(row["content"]))
    )


def _try_markitdown(file_path: Path, display_source: str) -> str | None:
    try:
        from markitdown import MarkItDown, MarkItDownException
    except ImportError:
        return None
    try:
        text = MarkItDown().convert(file_path).markdown
        return text.strip() if isinstance(text, str) else ""
    except (MarkItDownException, OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"Unable to read {file_path} via markitdown: {exc}",
            code="invalid_source",
            facts={"source_path": display_source},
        ) from None


def _extract_docx_text(file_path: Path, display_source: str) -> str:
    """Extract paragraph text from ``.docx`` via pure stdlib (fallback: optional ``markitdown``)."""
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            if "word/document.xml" not in zf.namelist():
                raise KeyError("missing word/document.xml")
            chunks = []
            total = 0
            with zf.open("word/document.xml", "r") as fh:
                while chunk := fh.read(min(65536, _MAX_DOCX_XML_BYTES - total + 1)):
                    total += len(chunk)
                    if total > _MAX_DOCX_XML_BYTES:
                        raise ActuatorRefusal(
                            f"DOCX {file_path} exceeds XML expansion limit.", code="invalid_source"
                        )
                    chunks.append(chunk)
        root = ET.fromstring(b"".join(chunks))
        paras = [
            line
            for el in root.iter()
            if el.tag.endswith("}p") or el.tag == "p"
            if (
                line := "".join(
                    n.text for n in el.iter() if (n.tag.endswith("}t") or n.tag == "t") and n.text
                ).strip()
            )
        ]
        return "\n\n".join(paras) if paras else (_try_markitdown(file_path, display_source) or "")
    except ActuatorRefusal:
        raise
    except (zipfile.BadZipFile, ET.ParseError, OSError, KeyError) as exc:
        fallback = _try_markitdown(file_path, display_source)
        if fallback:
            return fallback
        raise ActuatorRefusal(
            f"Unable to read DOCX {file_path}: {exc}",
            code="invalid_source",
            facts={"source_path": display_source},
        ) from None


def _extract_pdf_text(file_path: Path, display_source: str) -> str:
    """Extract text from ``.pdf`` using optional ``markitdown`` or ``pypdf``."""
    mid = _try_markitdown(file_path, display_source)
    if mid:
        return mid
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError:
        if mid is not None:
            return ""
        raise ActuatorRefusal(
            (
                f"Reading PDF {file_path} requires optional PDF support. Install with: pip "
                'install "actuator-train[documents]"'
            ),
            code="addon_missing",
            facts={"source_path": display_source, "addon": "documents"},
            remedies=(
                {"addon": "documents"},
                {"command": 'pip install "actuator-train[documents]"'},
            ),
        ) from None
    try:
        return "\n\n".join(
            c for p in PdfReader(str(file_path)).pages if (c := (p.extract_text() or "").strip())
        )
    except (PyPdfError, OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"Unable to read PDF {file_path}: {exc}",
            code="invalid_source",
            facts={"source_path": display_source},
        ) from None


def _parse_file_records(file_path: Path, display_source: str) -> list[dict[str, Any]]:
    suffix = file_path.suffix.lower()
    if suffix in (".docx", ".pdf"):
        text = (
            _extract_docx_text(file_path, display_source)
            if suffix == ".docx"
            else _extract_pdf_text(file_path, display_source)
        )
        return (
            [{"title": file_path.stem, "content": text, "source_path": display_source}]
            if text.strip()
            else []
        )
    if suffix in (".jsonl", ".json"):
        rows = _read_json_records(
            file_path,
            allow_single_object=True,
            error_code="invalid_source",
            display_source=display_source,
        )
        for item in rows:
            item.setdefault("source_path", display_source)
        return rows
    try:
        raw = file_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ActuatorRefusal(
            f"Unable to read document {file_path}: {exc}", code="invalid_source"
        ) from None
    if not raw.strip():
        return []
    heading = next(
        (ln.strip().lstrip("#").strip() for ln in raw.splitlines() if ln.strip().startswith("#")),
        "",
    )
    return [{"title": heading or file_path.stem, "content": raw, "source_path": display_source}]


def _collect_ingest_records(
    source: str | Path | Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    raw_records = []
    skipped = []
    if isinstance(source, (str, Path)):
        src = Path(source).expanduser()
        if not src.exists():
            raise ActuatorRefusal(
                f"Company brain ingest source not found: {src}", code="source_not_found"
            )
        if src.is_dir():
            root_res = src.resolve(strict=True)
            for dirpath, dirnames, filenames in os.walk(str(src), followlinks=False):
                cur = Path(dirpath)
                skipped.extend(
                    str(sub)
                    for d in sorted(dirnames)
                    if (sub := cur / d).is_symlink() and not _is_within_root(sub, root_res)
                )
                dirnames[:] = [d for d in sorted(dirnames) if not (cur / d).is_symlink()]
                for fname in sorted(filenames):
                    cand = cur / fname
                    if not _is_within_root(cand, root_res):
                        skipped.append(str(cand))
                    elif (
                        not cand.is_symlink() or cand.is_file()
                    ) and cand.suffix.lower() in _SUPPORTED_SUFFIXES:
                        raw_records.extend(
                            _parse_file_records(
                                cand, cand.resolve().relative_to(root_res).as_posix()
                            )
                        )
            return raw_records, skipped
        if src.is_file():
            if src.suffix.lower() not in _SUPPORTED_SUFFIXES:
                raise ActuatorRefusal(
                    (
                        f"Unsupported extension {src.suffix or '(none)'}; expected "
                        f"{', '.join(sorted(_SUPPORTED_SUFFIXES))}."
                    ),
                    code="invalid_source",
                )
            return _parse_file_records(src, src.name), skipped
        raise ActuatorRefusal(
            f"Ingest source is neither a readable file nor directory: {src}", code="invalid_source"
        )
    if isinstance(source, Sequence) and not isinstance(source, (bytes, bytearray)):
        for idx, entry in enumerate(source):
            if not isinstance(entry, Mapping):
                raise ActuatorRefusal(
                    f"In-memory document at index {idx} must be a mapping.", code="invalid_source"
                )
            raw_records.append(dict(entry))
        return raw_records, skipped
    raise ActuatorRefusal(
        "Ingest source must be a file, directory, or sequence of mappings.", code="invalid_source"
    )


def _prepare_record(
    idx: int,
    record: Mapping[str, Any],
    *,
    default_scope: str | None,
    default_cls: str,
    default_we: bool,
    scrub_secrets: bool,
    redaction_counts: dict[str, int],
) -> dict[str, Any]:
    raw_content = record.get("content", record.get("text"))
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise ActuatorRefusal(
            f"Document record {idx} is missing non-empty 'content' text.", code="invalid_source"
        )
    title = (
        str(record["title"]).strip() if record.get("title") is not None else ""
    ) or f"Document {idx + 1}"
    if record.get("acl_scope") is None and default_scope is None:
        raise ActuatorRefusal(
            f"Document record {idx} is missing required acl_scope.", code="invalid_acl_scope"
        )
    doc_scope = (
        default_scope
        if record.get("acl_scope") is None
        else validate_acl_scope(record["acl_scope"])
    )
    doc_cls = (
        validate_classification(record["classification"])
        if record.get("classification") is not None
        else default_cls
    )
    raw_we = record.get("weight_eligible")
    if raw_we is not None and not isinstance(raw_we, bool):
        raise ActuatorRefusal(
            f"Document record {idx} has non-boolean weight_eligible={raw_we!r}.",
            code="invalid_weight_eligible",
        )
    meta = dict(record["metadata"]) if isinstance(record.get("metadata"), Mapping) else {}
    src_path = str(record["source_path"]) if record.get("source_path") is not None else None
    if scrub_secrets:
        title = _scrub_mapping(title, redaction_counts)
        content = _scrub_mapping(raw_content, redaction_counts)
        meta = _scrub_mapping(meta, redaction_counts)
        src_path = _scrub_mapping(src_path, redaction_counts) if src_path is not None else None
    else:
        content = raw_content
    canonical = json.dumps(
        {"acl_scope": doc_scope, "classification": doc_cls, "content": content, "title": title},
        sort_keys=True,
        ensure_ascii=False,
    )
    doc_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    raw_id = record.get("doc_id")
    return {
        "doc_id": raw_id.strip()
        if isinstance(raw_id, str) and raw_id.strip()
        else f"doc_{doc_sha[:16]}",
        "doc_sha": doc_sha,
        "content_sha": _compute_content_sha(content),
        "title": title,
        "content": content,
        "acl_scope": doc_scope,
        "classification": doc_cls,
        "weight_eligible": int(default_we if raw_we is None else raw_we),
        "source_path": src_path,
        "metadata_json": json.dumps(meta, sort_keys=True, ensure_ascii=False),
    }


class CompanyBrainStore:
    """Persistent SQLite document store with strict SQL-level ACL pre-filtering."""

    def __init__(self, store_dir: str | Path) -> None:
        self.store_dir = _ensure_secure_dir(Path(store_dir).expanduser().resolve())
        self.db_path = self.store_dir / "brain.sqlite3"
        self._conn: sqlite3.Connection | None = sqlite3.connect(str(self.db_path), timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._has_fts = False
        try:
            self._init_db(use_wal=True)
        except sqlite3.OperationalError:
            self.close()
            self._conn = sqlite3.connect(
                f"file:{quote(str(self.db_path), safe='/')}?vfs=unix-dotfile", uri=True, timeout=5.0
            )
            self._conn.row_factory = sqlite3.Row
            self._init_db(use_wal=False)
        self._tighten_db_permissions()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            raise ActuatorRefusal("Company brain store connection is closed.", code="store_closed")
        return self._conn

    def _tighten_db_permissions(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            cand = Path(f"{self.db_path}{suffix}")
            if cand.exists():
                _chmod_safe(cand, 0o600)

    def _init_db(self, *, use_wal: bool = True) -> None:
        conn = self._db()
        with conn:
            try:
                conn.execute(
                    "PRAGMA journal_mode=WAL;" if use_wal else "PRAGMA journal_mode=DELETE;"
                )
            except sqlite3.OperationalError:
                conn.execute("PRAGMA journal_mode=DELETE;")
            for stmt in (
                "PRAGMA busy_timeout=5000;",
                "PRAGMA synchronous=NORMAL;",
                "PRAGMA foreign_keys=ON;",
                *_TABLE_STMTS,
            ):
                conn.execute(stmt)
            if "content_sha" not in {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(documents)").fetchall()
            }:
                conn.execute(
                    "ALTER TABLE documents ADD COLUMN content_sha TEXT NOT NULL DEFAULT ''"
                )
            for mrow in conn.execute(
                "SELECT rowid, content FROM documents WHERE content_sha IS NULL OR content_sha = ''"
            ).fetchall():
                conn.execute(
                    "UPDATE documents SET content_sha = ? WHERE rowid = ?",
                    (_compute_content_sha(str(mrow["content"])), int(mrow["rowid"])),
                )
            for name, tbl, cols in _INDEX_DEFS:
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{name} ON {tbl} ({cols})")
            conn.execute(
                (
                    "INSERT OR IGNORE INTO revoked_tombstones (doc_sha, content_sha, doc_id, "
                    "revoked_at) SELECT doc_sha, content_sha, doc_id, COALESCE(revoked_at, "
                    "ingested_at) FROM documents WHERE revoked = 1"
                )
            )
            conn.execute(
                "INSERT OR IGNORE INTO corpus_meta (key, value) VALUES ('corpus_epoch', '0')"
            )
            conn.execute(
                "INSERT OR IGNORE INTO corpus_meta (key, value) VALUES ('schema_version', ?)",
                (COMPANY_BRAIN_SCHEMA,),
            )
        try:
            with conn:
                for stmt in _FTS_STMTS:
                    conn.execute(stmt)
            self._has_fts = True
        except sqlite3.OperationalError:
            self._has_fts = False

    def get_corpus_epoch(self) -> int:
        row = (
            self._db()
            .execute("SELECT value FROM corpus_meta WHERE key = 'corpus_epoch'")
            .fetchone()
        )
        return int(row["value"]) if row is not None else 0

    def _bump_corpus_epoch(self) -> int:
        nxt = self.get_corpus_epoch() + 1
        self._db().execute(
            (
                "INSERT INTO corpus_meta (key, value) VALUES ('corpus_epoch', ?) ON "
                "CONFLICT(key) DO UPDATE SET value = excluded.value"
            ),
            (str(nxt),),
        )
        return nxt

    def ingest_documents(
        self,
        source: str | Path | Sequence[Mapping[str, Any]],
        *,
        acl_scope: str | None = None,
        classification: str | None = None,
        weight_eligible: bool | None = None,
        scrub_secrets: bool = True,
    ) -> dict[str, Any]:
        """Ingest JSONL, JSON, Markdown, text, DOCX, or PDF documents with fail-closed defaults."""
        default_scope = validate_acl_scope(acl_scope) if acl_scope is not None else None
        default_cls = (
            validate_classification(classification) if classification is not None else "restricted"
        )
        if weight_eligible is not None and not isinstance(weight_eligible, bool):
            raise ActuatorRefusal(
                f"weight_eligible must be a boolean, got {weight_eligible!r}.",
                code="invalid_weight_eligible",
            )
        raw_records, skipped_symlinks = _collect_ingest_records(source)

        now = _utc_now_iso()
        ingested = 0
        updated = 0
        skipped_revoked = 0
        mutated = False
        doc_shas = []
        redaction_counts = {}
        conn = self._db()
        with conn:
            for idx, record in enumerate(raw_records):
                prep = _prepare_record(
                    idx,
                    record,
                    default_scope=default_scope,
                    default_cls=default_cls,
                    default_we=bool(weight_eligible) if weight_eligible is not None else False,
                    scrub_secrets=scrub_secrets,
                    redaction_counts=redaction_counts,
                )
                keys = (prep["doc_sha"], prep["content_sha"], prep["doc_id"])
                if conn.execute(
                    "SELECT 1 FROM revoked_tombstones WHERE doc_sha = ? OR content_sha = ? OR doc_id = ? "
                    "UNION ALL SELECT 1 FROM documents WHERE revoked = 1 AND (doc_sha = ? OR content_sha = ? OR doc_id = ?) LIMIT 1",
                    (*keys, *keys),
                ).fetchone():
                    skipped_revoked += 1
                    continue
                ex = conn.execute(
                    (
                        "SELECT weight_eligible, metadata_json, source_path FROM "
                        "documents WHERE doc_sha = ?"
                    ),
                    (prep["doc_sha"],),
                ).fetchone()
                if (ex) is not None:
                    if (
                        int(ex["weight_eligible"]),
                        str(ex["metadata_json"]),
                        ex["source_path"],
                    ) != (prep["weight_eligible"], prep["metadata_json"], prep["source_path"]):
                        conn.execute(
                            (
                                "UPDATE documents SET weight_eligible = ?, metadata_json = "
                                "?, source_path = ? WHERE doc_sha = ?"
                            ),
                            (
                                prep["weight_eligible"],
                                prep["metadata_json"],
                                prep["source_path"],
                                prep["doc_sha"],
                            ),
                        )
                        updated = updated + 1
                        mutated = True
                    doc_shas.append(prep["doc_sha"])
                    continue
                conn.execute(
                    (
                        "INSERT INTO documents (doc_id, doc_sha, content_sha, title, "
                        "content, acl_scope, classification, weight_eligible, revoked, "
                        "ingested_at, source_path, metadata_json) VALUES (?, ?, ?, ?, ?, ?, "
                        "?, ?, 0, ?, ?, ?)"
                    ),
                    (
                        prep["doc_id"],
                        prep["doc_sha"],
                        prep["content_sha"],
                        prep["title"],
                        prep["content"],
                        prep["acl_scope"],
                        prep["classification"],
                        prep["weight_eligible"],
                        now,
                        prep["source_path"],
                        prep["metadata_json"],
                    ),
                )
                ingested = ingested + 1
                mutated = True
                doc_shas.append(prep["doc_sha"])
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
                "Retrieval refused: validated Principal with non-empty allowed_scopes required.",
                code="principal_unauthenticated",
            )
        try:
            return tuple(sorted({validate_acl_scope(s) for s in principal.allowed_scopes}))
        except ActuatorRefusal as exc:
            raise ActuatorRefusal(
                f"Retrieval refused: invalid principal scope: {exc}",
                code="principal_unauthenticated",
            ) from None

    def retrieve(
        self, query: str, *, principal: Principal, top_k: int = 5, include_revoked: bool = False
    ) -> list[dict[str, Any]]:
        """Retrieve top-k documents with SQL-level ACL pre-filtering strictly before ranking."""
        allowed = self._validate_principal_for_query(principal)
        tokens = [t.lower() for t in _TOKEN_RE.findall(str(query or ""))]
        if not isinstance(top_k, int) or top_k <= 0 or not tokens:
            return []
        ph = ",".join("?" for _ in allowed)
        if self._has_fts:
            fts_expr = " OR ".join(f'"{tok}"' for tok in dict.fromkeys(tokens))
            rev_sql = "" if include_revoked else "d.revoked = 0 AND "
            rows = (
                self._db()
                .execute(
                    f"SELECT d.doc_id, d.doc_sha, d.title, d.content, d.acl_scope, d.classification, d.weight_eligible, d.revoked, d.ingested_at, d.source_path, d.metadata_json, bm25(documents_fts) AS rank_score "
                    f"FROM documents_fts JOIN documents AS d ON d.rowid = documents_fts.rowid WHERE documents_fts MATCH ? AND {rev_sql}d.acl_scope IN ({ph}) ORDER BY rank_score ASC, d.rowid ASC LIMIT ?",
                    [fts_expr, *allowed, top_k],
                )
                .fetchall()
            )
            return [
                {**doc.to_dict(), "score": round(-float(r["rank_score"]), 6)}
                for r in rows
                if is_scope_permitted((doc := _row_to_document(r)).acl_scope, allowed)
            ]

        rev_sql = "" if include_revoked else "revoked = 0 AND "
        rows = (
            self._db()
            .execute(
                f"SELECT {_DOC_COLS} FROM documents WHERE {rev_sql}acl_scope IN ({ph})",
                list(allowed),
            )
            .fetchall()
        )
        qset = set(tokens)
        scored = sorted(
            [
                (
                    float(
                        len(
                            qset
                            & {t.lower() for t in _TOKEN_RE.findall(f"{doc.title} {doc.content}")}
                        )
                    ),
                    doc,
                )
                for r in rows
                if is_scope_permitted((doc := _row_to_document(r)).acl_scope, allowed)
            ],
            key=lambda item: (-item[0], item[1].doc_sha),
        )
        return [
            {**doc.to_dict(), "score": round(score, 6)}
            for score, doc in scored[:top_k]
            if score > 0.0
        ]

    def list_documents(
        self, *, include_revoked: bool = False, acl_scope: str | None = None
    ) -> list[BrainDocument]:
        clauses = [] if include_revoked else ["revoked = 0"]
        params = []
        if acl_scope is not None:
            clauses.append("acl_scope = ?")
            params.append(validate_acl_scope(acl_scope))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return [
            _row_to_document(r)
            for r in self._db()
            .execute(f"SELECT {_DOC_COLS} FROM documents {where} ORDER BY rowid ASC", params)
            .fetchall()
        ]

    def get_document(self, doc_sha: str) -> BrainDocument | None:
        row = (
            self._db()
            .execute(
                f"SELECT {_DOC_COLS} FROM documents WHERE doc_sha = ?", (doc_sha.strip().lower(),)
            )
            .fetchone()
        )
        return _row_to_document(row) if row is not None else None

    def find_by_sha_prefix(self, prefix: str) -> list[BrainDocument]:
        clean = prefix.strip().lower()
        return (
            []
            if not _HEX_PREFIX_RE.fullmatch(clean)
            else [
                _row_to_document(r)
                for r in self._db()
                .execute(
                    f"SELECT {_DOC_COLS} FROM documents WHERE doc_sha LIKE ? ORDER BY rowid ASC",
                    (f"{clean}%",),
                )
                .fetchall()
            ]
        )

    def find_related_doc_shas(self, doc_sha: str) -> list[str]:
        clean = doc_sha.strip().lower()
        target = (
            self._db()
            .execute(
                "SELECT doc_sha, content, content_sha FROM documents WHERE doc_sha = ?", (clean,)
            )
            .fetchone()
        )
        if (target) is None:
            return []
        return [
            str(r["doc_sha"])
            for r in self._db()
            .execute(
                (
                    "SELECT doc_sha FROM documents WHERE doc_sha = ? OR content_sha = ? "
                    "ORDER BY rowid ASC"
                ),
                (clean, _row_csha(target)),
            )
            .fetchall()
        ]

    def mark_revoked(self, doc_sha: str, *, revoked_at: str | None = None) -> int:
        ts = revoked_at or _utc_now_iso()
        clean = doc_sha.strip().lower()
        conn = self._db()
        with conn:
            target = conn.execute(
                "SELECT doc_id, doc_sha, content, content_sha FROM documents WHERE doc_sha = ?",
                (clean,),
            ).fetchone()
            if (target) is None:
                raise ActuatorRefusal(
                    f"Document {doc_sha!r} not found in company brain store.", code="doc_not_found"
                )
            csha = _row_csha(target)
            affected = conn.execute(
                (
                    "SELECT doc_id, doc_sha, content, content_sha FROM documents WHERE "
                    "doc_sha = ? OR content_sha = ?"
                ),
                (clean, csha),
            ).fetchall()
            conn.execute(
                (
                    "UPDATE documents SET revoked = 1, revoked_at = ? WHERE doc_sha = ? OR "
                    "content_sha = ?"
                ),
                (ts, clean, csha),
            )
            for row in affected:
                conn.execute(
                    (
                        "INSERT OR IGNORE INTO revoked_tombstones (doc_sha, content_sha, "
                        "doc_id, revoked_at) VALUES (?, ?, ?, ?)"
                    ),
                    (str(row["doc_sha"]), _row_csha(row), str(row["doc_id"]), ts),
                )
            epoch = self._bump_corpus_epoch()
        self._tighten_db_permissions()
        return epoch

    def status(self) -> dict[str, Any]:
        conn = self._db()
        by_acl = {
            str(r["acl_scope"]): int(r["cnt"])
            for r in conn.execute(
                (
                    "SELECT acl_scope, COUNT(*) AS cnt FROM documents WHERE revoked = 0 "
                    "GROUP BY acl_scope"
                )
            ).fetchall()
        }
        by_cls = {
            str(r["classification"]): int(r["cnt"])
            for r in conn.execute(
                (
                    "SELECT classification, COUNT(*) AS cnt FROM documents WHERE revoked = 0 "
                    "GROUP BY classification"
                )
            ).fetchall()
        }
        t = conn.execute(
            (
                "SELECT COUNT(*) AS total, SUM(CASE WHEN revoked = 0 THEN 1 ELSE 0 END) AS "
                "active, SUM(CASE WHEN revoked = 1 THEN 1 ELSE 0 END) AS revoked, SUM(CASE "
                "WHEN revoked = 0 AND weight_eligible = 1 THEN 1 ELSE 0 END) AS "
                "weight_eligible FROM documents"
            )
        ).fetchone()
        return {
            "schema_version": COMPANY_BRAIN_SCHEMA,
            "db_path": str(self.db_path),
            "corpus_epoch": self.get_corpus_epoch(),
            "total": int(t["total"] or 0),
            "active": int(t["active"] or 0),
            "revoked": int(t["revoked"] or 0),
            "weight_eligible": int(t["weight_eligible"] or 0),
            "by_acl_scope": by_acl,
            "by_classification": by_cls,
            "fts_enabled": self._has_fts,
        }

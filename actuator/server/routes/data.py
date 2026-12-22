# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Uploads, dataset preview/review/golden split, and corpus builder/pull routes."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import math
import mimetypes
import os
import re
import shutil
import tempfile
import uuid
from contextlib import suppress
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_text
from actuator.net.redact import SECRET_CATEGORIES, redact_text
from actuator.server.corpus import (
    collect_secret_values,
    draft_vibe_corpus,
    normalize_corpus_pull_request,
    preview_vibe_corpus,
    sanitize_secret_text,
    validate_concept_spec_yaml,
)
from actuator.server.jobs import train_suffix
from actuator.server.routes import (
    ServerContext,
    _NotFound,
    _PayloadTooLarge,
    finite_response,
    json_object,
    shown_job,
)

try:
    from fastapi import Request, UploadFile
    from fastapi.responses import Response
except ModuleNotFoundError:
    Request = Any
    UploadFile = Any
    Response = Any

UPLOAD_EXTENSIONS = frozenset(
    {
        ".jsonl",
        ".json",
        ".csv",
        ".parquet",
        ".txt",
        ".md",
        ".markdown",
        ".pdf",
        ".docx",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
    }
)
DOCUMENT_EXTENSIONS = frozenset({".pdf", ".docx", ".md", ".markdown", ".txt"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
UPLOAD_CHUNK_BYTES = 1024 * 1024
_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def sanitize_filename(filename: str | None) -> str:
    raw = Path(filename or "upload.jsonl").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    return cleaned or "upload.jsonl"


def _upload_kind(suffix: str) -> str:
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    return "document" if suffix in DOCUMENT_EXTENSIONS else "dataset"


def _validate_dataset_id(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ActuatorRefusal("Invalid dataset identifier.", code="invalid_dataset_id")
    cleaned = raw.strip()
    if (
        not cleaned
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or not _DATASET_ID_RE.fullmatch(cleaned)
    ):
        raise ActuatorRefusal(
            f"Invalid dataset id {raw!r}; path traversal and path separators are refused.",
            code="invalid_dataset_id",
        )
    return cleaned


def _resolve_review_dataset(
    store_root: Path, uploads_root: Path, upload_id: str
) -> tuple[Path, Path, str]:
    valid_id = _validate_dataset_id(upload_id)
    root_res = store_root.resolve()
    up_res = uploads_root.resolve()
    if uploads_root.is_dir() and not uploads_root.is_symlink():
        cand_dir = uploads_root / valid_id
        if cand_dir.is_symlink():
            raise ActuatorRefusal(
                f"Dataset folder {valid_id!r} cannot be a symbolic link.", code="invalid_dataset_id"
            )
        if cand_dir.is_dir():
            res_dir = cand_dir.resolve()
            if not res_dir.is_relative_to(up_res) or res_dir.parent != up_res:
                raise ActuatorRefusal(
                    f"Dataset folder {valid_id!r} escaped the uploads directory.",
                    code="invalid_dataset_id",
                )
            meta_f = res_dir / ".meta.json"
            fname: str | None = None
            if meta_f.is_file() and not meta_f.is_symlink():
                with suppress(OSError, ValueError):
                    meta = json.loads(meta_f.read_text(encoding="utf-8"))
                    if isinstance(meta, dict) and isinstance(meta.get("filename"), str):
                        fname = Path(meta["filename"]).name
            if fname:
                fp = res_dir / fname
                if fp.is_symlink():
                    raise ActuatorRefusal(
                        "Dataset file cannot be a symbolic link.", code="invalid_dataset_id"
                    )
                rf = fp.resolve(strict=False)
                if rf.is_file() and rf.is_relative_to(res_dir) and rf.parent == res_dir:
                    return res_dir, rf, fname
            for entry in sorted(res_dir.iterdir()):
                if (
                    entry.is_file()
                    and not entry.is_symlink()
                    and not entry.name.startswith(".")
                    and entry.name not in ("curated.jsonl", "golden.jsonl")
                ):
                    rf = entry.resolve()
                    if rf.is_relative_to(res_dir):
                        return res_dir, rf, entry.name
    try:
        is_uuid = str(uuid.UUID(valid_id)) == valid_id
    except ValueError:
        is_uuid = False
    if is_uuid:
        job_dir = store_root / valid_id
        if not job_dir.is_symlink() and job_dir.is_dir():
            res_job = job_dir.resolve()
            if res_job.is_relative_to(root_res) and res_job.parent == root_res:
                for rel in (
                    "corpus/train.jsonl",
                    "corpus/corpus.jsonl",
                    "corpus/heldout.jsonl",
                    "report/generated.jsonl",
                    "report/kept.jsonl",
                    "generated.jsonl",
                    "source.jsonl",
                ):
                    cand = res_job / rel
                    if cand.parent != res_job and cand.parent.is_symlink():
                        continue
                    if cand.is_file() and not cand.is_symlink():
                        rc = cand.resolve()
                        if rc.is_relative_to(res_job):
                            return rc.parent, rc, rc.name
    raise _NotFound(f"no dataset {valid_id}")


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        val = float(value)
        return val if math.isfinite(val) else str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(x) for x in value]
    for meth in ("as_py", "item"):
        fn = getattr(value, meth, None)
        if callable(fn):
            with suppress(Exception):
                return _json_safe(fn())
    return str(value)


def _load_rows(file_path: Path) -> list[dict[str, Any]]:
    suffix = file_path.suffix.lower()
    if suffix == ".jsonl":
        from actuator.data.jsonl import iter_jsonl_lines_numbered

        out: list[dict[str, Any]] = []
        for ln, raw in iter_jsonl_lines_numbered(
            file_path.read_text(encoding="utf-8-sig", errors="replace")
        ):
            try:
                parsed = json.loads(raw.strip())
            except ValueError as exc:
                raise ActuatorRefusal(f"Invalid JSON on line {ln}: {exc}") from None
            row = _json_safe(parsed)
            out.append(row if isinstance(row, dict) else {"text": str(row)})
        return out
    if suffix == ".json":
        try:
            parsed = json.loads(file_path.read_text(encoding="utf-8-sig", errors="replace"))
        except ValueError as exc:
            raise ActuatorRefusal(f"Invalid JSON file: {exc}") from None
        if isinstance(parsed, list):
            return [
                x if isinstance(x, dict) else {"text": str(x)}
                for x in (_json_safe(e) for e in parsed)
            ]
        safe = _json_safe(parsed)
        return [safe] if isinstance(safe, dict) else [{"text": str(safe)}]
    if suffix == ".csv":
        with open(file_path, encoding="utf-8-sig", errors="replace", newline="") as fh:
            return [_json_safe(dict(r)) for r in csv.DictReader(fh)]
    if suffix == ".txt":
        return [
            {"text": ln}
            for ln in file_path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
            if ln.strip()
        ]
    from actuator.data.rows import _iter_raw

    return [
        (s if isinstance(s, dict) else {"text": str(s)})
        for item in _iter_raw(file_path)
        for s in (_json_safe(dict(item) if isinstance(item, dict) else {"text": str(item)}),)
    ]


def _scan_and_mask(value: Any) -> tuple[Any, dict[str, int]]:
    totals: dict[str, int] = {}

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            masked, counts = redact_text(node, redact_secrets=True, redact_pii=True)
            for k, v in counts.items():
                totals[k] = totals.get(k, 0) + int(v)
            return masked
        if isinstance(node, list):
            return [_walk(x) for x in node]
        return (
            {str(_walk(str(k))): _walk(v) for k, v in node.items()}
            if isinstance(node, dict)
            else node
        )

    return _walk(value), totals


def _row_summary(row: dict[str, Any]) -> str:
    parts: list[str] = []
    if isinstance(row.get("messages"), list):
        for msg in row["messages"]:
            if (
                isinstance(msg, dict)
                and isinstance(msg.get("content"), str)
                and msg["content"].strip()
            ):
                role = str(msg.get("role") or "")
                parts.append(
                    f"{role}: {msg['content'].strip()}" if role else msg["content"].strip()
                )
    else:
        for k, v in row.items():
            if isinstance(v, str) and v.strip():
                parts.append(f"{k}: {v.strip()}")
            elif v is not None and not isinstance(v, (dict, list)):
                parts.append(f"{k}: {v}")
    return " | ".join(parts)


def _row_flags(row: dict[str, Any], text: str, pii: dict[str, int], seen: set[str]) -> list[str]:
    flags: list[str] = []
    s = text.strip()
    if not s:
        flags.append("empty_text")
    else:
        if len(s) < 10:
            flags.append("short_text")
        if len(s) > 16000:
            flags.append("long_text")
        dig = hashlib.sha256(" ".join(s.lower().split()).encode("utf-8")).hexdigest()
        if dig in seen:
            flags.append("duplicate")
        else:
            seen.add(dig)
    if isinstance(row.get("messages"), list):
        roles = [
            str(m.get("role") or "").strip().lower() for m in row["messages"] if isinstance(m, dict)
        ]
        non_sys = [r for r in roles if r != "system"]
        if any(non_sys[i] == non_sys[i + 1] for i in range(len(non_sys) - 1)):
            flags.append("non_alternating_turns")
        if "assistant" not in non_sys:
            flags.append("missing_assistant")
    if any(k in SECRET_CATEGORIES for k in pii):
        flags.append("contains_secret")
    if any(k not in SECRET_CATEGORIES for k in pii):
        flags.append("contains_pii")
    return flags


def _read_review_state(dataset_dir: Path) -> dict[str, Any]:
    sf = dataset_dir / ".review.json"
    if sf.is_symlink() or not sf.is_file():
        return {"edits": {}, "rejected": [], "golden": []}
    try:
        data = json.loads(sf.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"edits": {}, "rejected": [], "golden": []}
    if not isinstance(data, dict):
        return {"edits": {}, "rejected": [], "golden": []}
    return {
        "edits": data["edits"] if isinstance(data.get("edits"), dict) else {},
        "rejected": [
            int(i)
            for i in data.get("rejected", [])
            if isinstance(i, int) and not isinstance(i, bool)
        ],
        "golden": [
            int(i) for i in data.get("golden", []) if isinstance(i, int) and not isinstance(i, bool)
        ],
    }


def _write_no_symlink(dest: Path, content: str) -> None:
    if dest.is_symlink():
        raise ActuatorRefusal(f"Refusing to write through symbolic link {dest.name}.")
    atomic_write_text(dest, content)


def _env_data_preview(spec: str, *, targets: list[str], n: int = 5) -> dict[str, Any]:
    from actuator.probes.envs import load_environment

    tasks = list(load_environment(spec).tasks())
    has_ans = any(t.answer is not None for t in tasks[:n])
    has_tid = any(bool(t.task_id) for t in tasks[:n])
    sample = []
    for t in tasks[:n]:
        ptxt = (
            t.prompt
            if isinstance(t.prompt, str)
            else "\n".join(
                str(m.get("content", ""))
                for m in t.prompt
                if isinstance(m, dict) and m.get("content")
            )
        )
        row: dict[str, Any] = {"prompt": ptxt}
        if has_ans:
            row["answer"] = t.answer
        if has_tid:
            row["task_id"] = t.task_id
        sample.append(row)
    cols = ["prompt", *(["answer"] if has_ans else []), *(["task_id"] if has_tid else [])]
    return json.loads(
        json.dumps(
            {
                "shape": "tasks",
                "methods": ["grpo"],
                "columns": cols,
                "rows": len(tasks),
                "sample": sample,
                "read": {"prompt": "prompt"},
                "unused_columns": [c for c in cols if c != "prompt"],
                "images": 0,
                "targets": targets,
            },
            default=str,
        )
    )


def _data_preview(body: dict[str, Any]) -> Any:
    from actuator.data.rows import TARGETS, preview

    cols = body.get("columns") or None
    method = body.get("goal")

    def _read(src: str | Path) -> Any:
        return json.loads(
            json.dumps(
                {**preview(src, columns=cols, method=method), "targets": list(TARGETS)}, default=str
            )
        )

    if body.get("source_text") is None:
        if not body.get("source"):
            raise ActuatorRefusal(
                (
                    "give source (a file on this computer or a Hub dataset id) or "
                    "source_text (the rows themselves)"
                )
            )
        raw = str(body["source"]).strip()
        if raw.startswith("env:"):
            return _env_data_preview(raw, targets=list(TARGETS))
        if raw.startswith(("vf:", "harbor:")):
            return {
                "shape": "tasks",
                "methods": ["grpo"],
                "columns": [],
                "rows": 0,
                "sample": [],
                "read": {},
                "unused_columns": [],
                "images": 0,
                "targets": list(TARGETS),
            }
        from actuator.recipes.train import _example

        return _read(_example(raw))
    name = Path(body.get("source_name") or "source.jsonl").name or "source.jsonl"
    train_suffix(name)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / name
        path.write_text(str(body["source_text"]), encoding="utf-8")
        try:
            return _read(path)
        except ActuatorRefusal as exc:
            raise ActuatorRefusal(str(exc).replace(folder + os.sep, "")) from None


def _parse_review_edits(
    raw_edits: Any, total: int, redact_secrets: bool, edits: dict[str, Any]
) -> None:
    if raw_edits is None:
        return
    if isinstance(raw_edits, dict):
        items = [(k, v) for k, v in raw_edits.items()]
    elif isinstance(raw_edits, list):
        items = []
        for entry in raw_edits:
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("index"), int)
                or isinstance(entry.get("index"), bool)
            ):
                raise ActuatorRefusal(
                    "Each edit list entry must have integer 'index' and object 'data'."
                )
            items.append((entry["index"], entry.get("data")))
    else:
        raise ActuatorRefusal(
            "edits must be an object mapping row index to row object, or a list of {index, data}."
        )
    for key, val in items:
        try:
            idx = int(key)
        except (TypeError, ValueError):
            raise ActuatorRefusal(f"Invalid edit row index {key!r}") from None
        if idx < 0 or idx >= total:
            raise ActuatorRefusal(f"Edit row index {idx} is out of range (0..{total - 1}).")
        if not isinstance(val, dict):
            raise ActuatorRefusal(f"Edited row {idx} must be a JSON object.")
        safe = _json_safe(dict(val))
        if redact_secrets:
            safe, _ = _scan_and_mask(safe)
        edits[str(idx)] = safe


def _parse_indices(
    body: dict[str, Any], field_name: str, default: list[int], total: int
) -> set[int]:
    raw_list = body.get(field_name)
    if raw_list is None:
        return set(default)
    if not isinstance(raw_list, list):
        raise ActuatorRefusal(f"{field_name} must be a list of integer row indices.")
    out: set[int] = set()
    for item in raw_list:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ActuatorRefusal(f"{field_name} entries must be integers, not {item!r}.")
        if item < 0 or item >= total:
            raise ActuatorRefusal(
                f"{field_name} index {item} is out of range (0..{max(0, total - 1)})."
            )
        out.add(item)
    return out


def register_data_routes(app: Any, ctx: ServerContext) -> None:
    """Register uploads, data preview, dataset review, and corpus builder/pull routes."""
    from fastapi import File, Form
    from fastapi.responses import Response

    uploads_root = ctx.store.root / ".uploads"

    def _check_uploads_root() -> None:
        if uploads_root.is_symlink():
            raise ActuatorRefusal(
                (
                    f"Uploads folder {uploads_root} is a link to {os.readlink(uploads_root)}, "
                    "not a folder this server made."
                )
            )
        if uploads_root.exists() and not uploads_root.is_dir():
            raise ActuatorRefusal(
                (
                    f"Uploads path {uploads_root} is not a folder; remove or move it so "
                    "Actuator can save uploads."
                )
            )

    @app.post("/v0/uploads", tags=["Uploads"], status_code=201, response_model=None)
    def post_upload(file: UploadFile = File(...), project: str | None = Form(default=None)):
        _check_uploads_root()
        safe_name = sanitize_filename(file.filename)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in UPLOAD_EXTENSIONS:
            raise ActuatorRefusal(
                (
                    f"Unsupported file type {suffix or '(none)'!r}; accepted formats are "
                    f"{sorted(UPLOAD_EXTENSIONS)}"
                )
            )
        upload_id = str(uuid.uuid4())
        target_dir = uploads_root / upload_id
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ActuatorRefusal(f"Could not create upload folder {target_dir}: {exc}") from None
        dest = target_dir / safe_name
        digest = hashlib.sha256()
        total = 0
        try:
            with open(dest, "wb") as out:
                while chunk := file.file.read(UPLOAD_CHUNK_BYTES):
                    total += len(chunk)
                    if total > ctx.upload_limit:
                        raise _PayloadTooLarge(
                            f"File exceeds the upload limit of {ctx.upload_limit} bytes."
                        )
                    digest.update(chunk)
                    out.write(chunk)
        except BaseException:
            shutil.rmtree(target_dir, ignore_errors=True)
            raise
        finally:
            file.file.close()
        meta = {
            "id": upload_id,
            "filename": safe_name,
            "path": str(dest.resolve()),
            "size_bytes": total,
            "sha256": digest.hexdigest(),
            "content_type": file.content_type
            or mimetypes.guess_type(safe_name)[0]
            or "application/octet-stream",
            "kind": _upload_kind(suffix),
            "project": project,
        }
        (target_dir / ".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return finite_response(meta, status_code=201)

    @app.get("/v0/uploads", tags=["Uploads"], response_model=None)
    def get_uploads():
        _check_uploads_root()
        items = []
        if uploads_root.is_dir():
            for mp in sorted(uploads_root.glob("*/.meta.json"), reverse=True):
                if mp.parent.is_symlink() or mp.is_symlink():
                    continue
                with suppress(OSError, ValueError):
                    items.append(json.loads(mp.read_text(encoding="utf-8")))
        return finite_response({"uploads": items})

    @app.delete(
        "/v0/uploads/{upload_id}", tags=["Uploads"], status_code=204, response_class=Response
    )
    def delete_upload(upload_id: str) -> None:
        _check_uploads_root()
        try:
            if str(uuid.UUID(upload_id)) != upload_id:
                raise _NotFound(f"no upload {upload_id}")
        except ValueError:
            raise _NotFound(f"no upload {upload_id}") from None
        target = uploads_root / upload_id
        if target.is_symlink():
            raise ActuatorRefusal(
                (
                    f"Nothing was removed: {target} is a link to {os.readlink(target)}, not a "
                    "folder this server made."
                )
            )
        if not target.is_dir():
            raise _NotFound(f"no upload {upload_id}")
        shutil.rmtree(target)

    @app.post("/v0/data/preview", tags=["Data"], response_model=None)
    async def post_data_preview(request: Request):
        return finite_response(await asyncio.to_thread(_data_preview, await json_object(request)))

    @app.get("/v0/datasets/{upload_id:path}/rows", tags=["Data"], response_model=None)
    async def get_dataset_rows(upload_id: str, offset: int = 0, limit: int = 50):
        if offset < 0:
            raise ActuatorRefusal("offset must be >= 0")
        clamped = max(1, min(int(limit), 200))

        def _read_rows() -> dict[str, Any]:
            ds_dir, ds_file, fname = _resolve_review_dataset(
                ctx.store.root, uploads_root, upload_id
            )
            raw_rows = _load_rows(ds_file)
            state = _read_review_state(ds_dir)
            edits = state["edits"]
            rej = set(state["rejected"])
            gold = set(state["golden"]) - set(state["rejected"])
            seen: set[str] = set()
            pii_by_type: dict[str, int] = {}
            pii_total = keep_c = rej_c = gold_c = 0
            page: list[dict[str, Any]] = []
            for idx, orig in enumerate(raw_rows):
                row = dict(edits[str(idx)]) if isinstance(edits.get(str(idx)), dict) else dict(orig)
                san, row_pii = _scan_and_mask(row)
                for pk, pv in row_pii.items():
                    pii_by_type[pk] = pii_by_type.get(pk, 0) + int(pv)
                    pii_total += int(pv)
                stxt = _row_summary(san)
                flags = _row_flags(san, stxt, row_pii, seen)
                if idx in rej:
                    status = "rejected"
                    rej_c = rej_c + 1
                elif idx in gold:
                    status = "golden"
                    gold_c = gold_c + 1
                else:
                    status = "keep"
                    keep_c = keep_c + 1
                if offset <= idx < offset + clamped:
                    page.append(
                        {
                            "index": idx,
                            "status": status,
                            "data": san,
                            "text_preview": stxt[:400],
                            "quality_flags": flags,
                            "pii_counts": row_pii,
                            "pii_total": sum(row_pii.values()),
                        }
                    )
            cur_f = ds_dir / "curated.jsonl"
            gold_f = ds_dir / "golden.jsonl"
            return {
                "upload_id": _validate_dataset_id(upload_id),
                "filename": fname,
                "total": len(raw_rows),
                "offset": offset,
                "limit": clamped,
                "counts": {"keep": keep_c, "rejected": rej_c, "golden": gold_c},
                "rejected": sorted(i for i in rej if 0 <= i < len(raw_rows)),
                "golden": sorted(i for i in gold if 0 <= i < len(raw_rows)),
                "pii_summary": {"total": pii_total, "by_type": pii_by_type},
                "curated_path": str(cur_f.resolve())
                if (cur_f.is_file() and not cur_f.is_symlink())
                else None,
                "golden_path": str(gold_f.resolve())
                if (gold_f.is_file() and not gold_f.is_symlink())
                else None,
                "rows": page,
            }

        return finite_response(await asyncio.to_thread(_read_rows))

    @app.post("/v0/datasets/{upload_id:path}/review", tags=["Data"], response_model=None)
    async def post_dataset_review(upload_id: str, request: Request):
        body = await json_object(request)

        def _apply() -> dict[str, Any]:
            ds_dir, ds_file, fname = _resolve_review_dataset(
                ctx.store.root, uploads_root, upload_id
            )
            raw_rows = _load_rows(ds_file)
            total = len(raw_rows)
            prev = _read_review_state(ds_dir)
            edits = dict(prev["edits"])
            redact_s = body.get("redact_secrets", True)
            if not isinstance(redact_s, bool):
                raise ActuatorRefusal("redact_secrets must be a boolean.")
            if redact_s:
                edits = {
                    k: _scan_and_mask(_json_safe(v))[0]
                    for k, v in edits.items()
                    if isinstance(v, dict)
                }
            _parse_review_edits(body.get("edits"), total, redact_s, edits)
            rej = _parse_indices(body, "rejected", prev["rejected"], total)
            gold = _parse_indices(body, "golden", prev["golden"], total)
            overlap = sorted(rej & gold)
            if overlap:
                raise ActuatorRefusal(
                    f"Rows cannot be both rejected and golden: {overlap[:10]}.",
                    code="invalid_review_split",
                )
            cur_lines = []
            gold_lines = []
            for idx, orig in enumerate(raw_rows):
                safe = _json_safe(dict(edits[str(idx)]) if str(idx) in edits else dict(orig))
                if redact_s:
                    safe, _ = _scan_and_mask(safe)
                if idx in rej:
                    continue
                (gold_lines if idx in gold else cur_lines).append(
                    json.dumps(safe, ensure_ascii=False)
                )
            cur_p = ds_dir / "curated.jsonl"
            gold_p = ds_dir / "golden.jsonl"
            _write_no_symlink(cur_p, ("\n".join(cur_lines) + "\n") if cur_lines else "")
            _write_no_symlink(gold_p, ("\n".join(gold_lines) + "\n") if gold_lines else "")
            _write_no_symlink(
                ds_dir / ".review.json",
                json.dumps(
                    {"edits": edits, "rejected": sorted(rej), "golden": sorted(gold)},
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
            )
            return {
                "upload_id": _validate_dataset_id(upload_id),
                "filename": fname,
                "total": total,
                "counts": {"keep": len(cur_lines), "rejected": len(rej), "golden": len(gold_lines)},
                "curated_count": len(cur_lines),
                "golden_count": len(gold_lines),
                "rejected_count": len(rej),
                "curated_path": str(cur_p.resolve()),
                "golden_path": str(gold_p.resolve()),
            }

        return finite_response(await asyncio.to_thread(_apply))

    @app.post("/v0/corpus/vibe-draft", tags=["Data"], response_model=None)
    async def post_corpus_vibe_draft(request: Request):
        return finite_response(
            await asyncio.to_thread(draft_vibe_corpus, await json_object(request))
        )

    @app.post("/v0/corpus/preview", tags=["Data"], response_model=None)
    async def post_corpus_preview(request: Request):
        return finite_response(
            await asyncio.to_thread(preview_vibe_corpus, await json_object(request))
        )

    @app.post("/v0/corpus/build", tags=["Data"], status_code=201, response_model=None)
    async def post_corpus_build(request: Request):
        body = await json_object(request)
        spec, canonical = await asyncio.to_thread(
            validate_concept_spec_yaml, str(body.get("spec_yaml") or "")
        )
        job_body: dict[str, Any] = {
            "kind": "corpus-build",
            "spec_yaml": canonical,
            "name": str(body.get("name") or spec.name),
        }
        for k in ("project", "out"):
            if body.get(k) is not None:
                job_body[k] = body[k]
        created = await asyncio.to_thread(ctx.store.create, job_body)
        return finite_response(shown_job(ctx.store, created), status_code=201)

    @app.post("/v0/corpus/pull", tags=["Data"], status_code=201, response_model=None)
    async def post_corpus_pull(request: Request):
        body = await json_object(request)
        hcreds = {
            k: v for k in ("x-sitrep-token", "x-provider-token") if (v := request.headers.get(k))
        }
        sanitized, creds = await asyncio.to_thread(
            normalize_corpus_pull_request, body, header_credentials=hcreds
        )
        secrets = collect_secret_values(creds)
        try:
            created = await asyncio.to_thread(ctx.store.create, sanitized, credentials=creds)
        except ActuatorRefusal as exc:
            if secrets:
                raise ActuatorRefusal(
                    sanitize_secret_text(str(exc), secrets),
                    code=exc.code,
                    facts=exc.facts,
                    remedies=exc.remedies,
                ) from None
            raise
        return finite_response(shown_job(ctx.store, created), status_code=201)

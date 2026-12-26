# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""The examples you bring: uploads, previews, row-by-row review, and corpora to build or pull."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import yaml
from fastapi import File, Form, UploadFile
from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    ValidationError,
)

from actuator.data.concept import preview_concept_dataset
from actuator.data.connectors import CANONICAL_SHAPES, list_connectors
from actuator.data.corpus import draft_vibe_concept_spec, refined_draft
from actuator.data.rows import TARGETS, iter_rows, preview
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_text
from actuator.io.safe_tree import check_regular_dir, check_regular_file
from actuator.net.redact import SECRET_CATEGORIES, redact_mapping
from actuator.recipes.data import ConceptDataSpec
from actuator.recipes.train import example
from actuator.server.jobs.kinds import train_suffix
from actuator.server.jobs.store import JobStore, hide_secrets
from actuator.server.summary import Payload, part, read_json
from actuator.server.web import (
    Asked,
    Body,
    Context,
    Ctx,
    NotFound,
    Request,
    Routes,
    TooLarge,
    finite,
    shown_job,
    what_is_wrong,
    yaml_mapping,
)

MAX_RECIPE_BYTES = 131_072
CREDENTIALS = ("token", "sitrep_token", "api_key", "secret_key", "public_key", "personal_api_key")
PULL_SOURCES = sorted((*list_connectors(), "jsonl", "file"))
DOCUMENTS = frozenset({".pdf", ".docx", ".md", ".markdown", ".txt"})
IMAGES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
UPLOADS = DOCUMENTS | IMAGES | {".jsonl", ".json", ".csv", ".parquet"}
_REVIEWED = ("curated.jsonl", "golden.jsonl")
_JOB_DATA = (
    "corpus/train.jsonl",
    "corpus/corpus.jsonl",
    "corpus/heldout.jsonl",
    "report/generated.jsonl",
    "report/kept.jsonl",
    "generated.jsonl",
    "source.jsonl",
)
uploads = Routes("Uploads")
data = Routes("Data")
ROUTES = (uploads, data)


def sanitize_filename(name: str | None) -> str:
    plain = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name or "upload.jsonl").name).strip("._")
    return plain or "upload.jsonl"


class Example(Asked):
    """An example someone gives, by whichever names its two sides came with."""

    input: str = Field("", validation_alias=AliasChoices("input", "prompt", "question"))
    output: str = Field(
        "", validation_alias=AliasChoices("output", "expected", "completion", "answer")
    )


Examples = Annotated[
    list[Example], AfterValidator(lambda given: [e for e in given[:20] if e.input or e.output])
]


def _plain(value: Any) -> Any:
    """A value JSON has no form for, such as one read from Parquet, as one it has."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return finite(float(value)) if value.is_finite() else None
    return value.tolist() if hasattr(value, "tolist") else str(value)


def _as_json(value: Any) -> Any:
    return json.loads(json.dumps(finite(value), default=_plain))


def _masked(value: Any) -> tuple[Any, dict[str, int]]:
    """``value`` with personal details and secrets masked, in its keys too, and how many of each."""
    return redact_mapping(value, redact_sensitive_fields=False, redact_keys=True)


def _uploads(ctx: Context) -> Path:
    folder = ctx.store.root / ".uploads"
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        raise ActuatorRefusal(f"Uploads folder {folder} is a link or a file; remove or move it.")
    return folder


@uploads.post("/v0/uploads", status_code=201)
def post_upload(
    ctx: Ctx, file: Annotated[UploadFile, File()], project: Annotated[str | None, Form()] = None
) -> Payload:
    name = sanitize_filename(file.filename)
    suffix = Path(name).suffix.lower()
    if suffix not in UPLOADS:
        taken = ", ".join(sorted(UPLOADS))
        raise ActuatorRefusal(f"File type {suffix or '(none)'!r} is not one of {taken}")
    upload_id = str(uuid.uuid4())
    folder = _uploads(ctx) / upload_id
    try:
        folder.mkdir(parents=True)
    except OSError as exc:
        raise ActuatorRefusal(f"Could not create upload folder {folder}: {exc}") from None
    path = folder / name
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("wb") as out:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > ctx.upload_limit:
                    said = f"File exceeds the upload limit of {ctx.upload_limit} bytes."
                    raise TooLarge(said)
                digest.update(chunk)
                out.write(chunk)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    kind = "document" if suffix in DOCUMENTS else "dataset"
    guessed = mimetypes.guess_type(name)[0] or "application/octet-stream"
    meta = {
        "id": upload_id,
        "filename": name,
        "path": str(path.resolve()),
        "size_bytes": size,
        "sha256": digest.hexdigest(),
        "content_type": file.content_type or guessed,
        "kind": "image" if suffix in IMAGES else kind,
        "project": project,
    }
    (folder / ".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


@uploads.get("/v0/uploads")
def get_uploads(ctx: Ctx) -> Payload:
    records = sorted(_uploads(ctx).glob("*/.meta.json"), reverse=True)
    found = []
    for path in records:
        if path.is_symlink() or path.parent.is_symlink():
            continue
        meta = read_json(path)
        if meta:
            found.append(meta)
    return {"uploads": found}


@uploads.delete("/v0/uploads/{upload_id}", status_code=204)
def delete_upload(ctx: Ctx, upload_id: str) -> None:
    folder = _uploads(ctx) / upload_id
    if not re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", upload_id):
        raise NotFound(f"no upload {upload_id}")
    if folder.is_symlink():
        raise ActuatorRefusal(f"Nothing was removed: {folder} is a link to {os.readlink(folder)}.")
    if not folder.is_dir():
        raise NotFound(f"no upload {upload_id}")
    shutil.rmtree(folder)


def _tasks_preview(raw: str) -> Payload:
    """The first tasks of a training environment, as a preview of examples is shown."""
    from actuator.probes.envs import load_environment

    tasks = list(load_environment(raw).tasks()) if raw.startswith("env:") else []
    head = tasks[:5]
    columns = ["prompt"] if head else []
    columns += ["answer"] if any(task.answer is not None for task in head) else []
    columns += ["task_id"] if any(task.task_id for task in head) else []
    sample = []
    for task in head:
        prompt = task.prompt
        if not isinstance(prompt, str):
            prompt = "\n".join(str(m["content"]) for m in prompt if m.get("content"))
        row = {"prompt": prompt, "answer": task.answer, "task_id": task.task_id}
        sample.append({name: row[name] for name in columns})
    return {
        "shape": "tasks",
        "methods": ["grpo"],
        "columns": columns,
        "rows": len(tasks),
        "sample": sample,
        "read": {"prompt": "prompt"} if head else {},
        "unused_columns": columns[1:],
        "images": 0,
        "targets": list(TARGETS),
    }


@data.post("/v0/data/preview")
def post_data_preview(body: Body) -> Payload:
    def read(source: str | Path) -> Payload:
        seen = preview(source, columns=body.get("columns") or None, method=body.get("goal"))
        return {**seen, "targets": list(TARGETS)}

    text = body.get("source_text")
    if text is None:
        source = str(body.get("source") or "").strip()
        if not source:
            raise ActuatorRefusal(
                "give source (a file here or a Hub dataset id) or source_text (the rows themselves)"
            )
        tasks = source.startswith(("env:", "vf:", "harbor:"))
        return _as_json(_tasks_preview(source) if tasks else read(example(source)))
    name = Path(body.get("source_name") or "").name or "source.jsonl"
    train_suffix(name)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / name
        path.write_text(str(text), encoding="utf-8")
        try:
            return _as_json(read(path))
        except ActuatorRefusal as exc:
            raise ActuatorRefusal(str(exc).replace(f"{folder}{os.sep}", "")) from None


def _bad_dataset(why: str) -> ActuatorRefusal:
    return ActuatorRefusal(why, code="invalid_dataset_id")


def _dataset(ctx: Context, raw: str) -> tuple[str, Path]:
    """The file an upload or a job's data is in, never one reached through a link."""
    name = raw.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", name):
        raise _bad_dataset(f"Invalid dataset id {raw!r}: it is a name, not a path.")
    folder = _uploads(ctx) / name
    if folder.is_symlink():
        raise _bad_dataset(f"Dataset folder {name!r} cannot be a symbolic link.")
    if folder.is_dir():
        meta = folder / ".meta.json"
        named = "" if meta.is_symlink() else str(read_json(meta).get("filename") or "")
        first = folder / (Path(named).name or "-")
        if first.is_symlink():
            raise _bad_dataset("Dataset file cannot be a symbolic link.")
        others = [p for p in sorted(folder.glob("[!.]*")) if p.name not in _REVIEWED]
        inside = [first, *others]
    else:
        folder = ctx.store.root / name
        known = ctx.store.get(name) is not None and check_regular_dir(folder)[1] is None
        inside = [folder / leaf for leaf in _JOB_DATA] if known else []
    for path in inside:
        file, _ = check_regular_file(path, label="dataset file", within_root=folder)
        if file is not None:
            return name, file
    raise NotFound(f"no dataset {name}")


def _review(folder: Path) -> tuple[Payload, set[int], set[int]]:
    """The edits, rejected rows and golden rows saved for a dataset."""
    path = folder / ".review.json"
    saved = {} if path.is_symlink() else read_json(path)
    rejected = set(saved.get("rejected") or ())
    return part(saved, "edits"), rejected, set(saved.get("golden") or ()) - rejected


def _rows(path: Path) -> list[Payload]:
    rows = (_as_json(row) for row in iter_rows(path))
    return [row if isinstance(row, dict) else {"text": str(row)} for row in rows]


def _turns(row: Payload) -> list[Payload] | None:
    turns = row.get("messages")
    return [m for m in turns if isinstance(m, dict)] if isinstance(turns, list) else None


def _row_text(row: Payload) -> str:
    """A row on one line: who said what, else each column's value."""
    turns = _turns(row)
    if turns is not None:
        said = [(str(m.get("role") or ""), m.get("content")) for m in turns]
        named = [(role, text.strip()) for role, text in said if isinstance(text, str)]
    else:
        plain = {k: v for k, v in row.items() if not isinstance(v, (dict, list, type(None)))}
        named = [(k, str(v).strip()) for k, v in plain.items()]
    return " | ".join(": ".join(filter(None, pair)) for pair in named if pair[1])


def _row_flags(row: Payload, text: str, found: dict[str, int], seen: set[str]) -> list[str]:
    """What a reviewer should look at in a row; ``seen`` collects each distinct one's text."""
    same = " ".join(text.lower().split())
    roles = [str(m.get("role") or "").strip().lower() for m in _turns(row) or ()]
    spoken = [role for role in roles if role != "system"]
    chat = _turns(row) is not None
    flags = {
        "empty_text": not text,
        "short_text": 0 < len(text) < 10,
        "long_text": len(text) > 16_000,
        "duplicate": bool(text) and same in seen,
        "non_alternating_turns": any(one == two for one, two in pairwise(spoken)),
        "missing_assistant": chat and "assistant" not in spoken,
        "contains_secret": any(kind in SECRET_CATEGORIES for kind in found),
        "contains_pii": any(kind not in SECRET_CATEGORIES for kind in found),
    }
    seen.add(same)
    return [name for name, raised in flags.items() if raised]


def _reviewed_file(folder: Path, name: str) -> str | None:
    path = folder / name
    return str(path.resolve()) if path.is_file() and not path.is_symlink() else None


@data.get("/v0/datasets/{upload_id:path}/rows")
def get_dataset_rows(ctx: Ctx, upload_id: str, offset: int = 0, limit: int = 50) -> Payload:
    if offset < 0:
        raise ActuatorRefusal("offset must be >= 0")
    limit = max(1, min(limit, 200))
    name, file = _dataset(ctx, upload_id)
    edits, rejected, golden = _review(file.parent)
    rows = _rows(file)
    seen: set[str] = set()
    totals: dict[str, int] = {}
    counts = {"keep": 0, "rejected": 0, "golden": 0}
    page = []
    for index, original in enumerate(rows):
        row, kinds = _masked(edits.get(str(index), original))
        for kind, count in kinds.items():
            totals[kind] = totals.get(kind, 0) + count
        text = _row_text(row)
        flags = _row_flags(row, text, kinds, seen)
        status = "golden" if index in golden else "keep"
        status = "rejected" if index in rejected else status
        counts[status] += 1
        if offset <= index < offset + limit:
            shown = {
                "index": index,
                "status": status,
                "data": row,
                "text_preview": text[:400],
                "quality_flags": flags,
                "pii_counts": kinds,
                "pii_total": sum(kinds.values()),
            }
            page.append(shown)
    return {
        "upload_id": name,
        "filename": file.name,
        "total": len(rows),
        "offset": offset,
        "limit": limit,
        "counts": counts,
        "rejected": sorted(i for i in rejected if i < len(rows)),
        "golden": sorted(i for i in golden if i < len(rows)),
        "pii_summary": {"total": sum(totals.values()), "by_type": totals},
        "curated_path": _reviewed_file(file.parent, "curated.jsonl"),
        "golden_path": _reviewed_file(file.parent, "golden.jsonl"),
        "rows": page,
    }


class _Edit(BaseModel):
    index: StrictInt
    data: Payload


class _Review(Asked):
    """What a reviewer decided about rows, each by its number."""

    model_config = ConfigDict(str_strip_whitespace=False)
    edits: dict[int, Payload] | list[_Edit] = {}
    rejected: set[StrictInt] | None = None
    golden: set[StrictInt] | None = None
    redact_secrets: StrictBool = True


@data.post("/v0/datasets/{upload_id:path}/review")
def post_dataset_review(ctx: Ctx, upload_id: str, body: Body) -> Payload:
    name, file = _dataset(ctx, upload_id)
    folder = file.parent
    rows = _rows(file)
    edits, rejected, golden = _review(folder)
    asked = _Review.of(body)
    mask = asked.redact_secrets
    given = asked.edits
    changed = {e.index: e.data for e in given} if isinstance(given, list) else given
    rejected = rejected if asked.rejected is None else asked.rejected
    golden = golden if asked.golden is None else asked.golden
    beyond = sorted(i for i in (*changed, *rejected, *golden) if not 0 <= i < len(rows))
    if beyond:
        raise ActuatorRefusal(f"Row {beyond[0]} is out of range: there are {len(rows)} rows.")
    both = sorted(rejected & golden)
    if both:
        said = f"Rows cannot be both rejected and golden: {both[:10]}."
        raise ActuatorRefusal(said, code="invalid_review_split")
    edits |= {str(index): row for index, row in changed.items()}
    if mask:
        edits = {index: _masked(row)[0] for index, row in edits.items()}
    kept: dict[str, list[str]] = {leaf: [] for leaf in _REVIEWED}
    for index, original in enumerate(rows):
        row = edits.get(str(index), original)
        if index not in rejected:
            line = json.dumps(_masked(row)[0] if mask else row, ensure_ascii=False)
            kept["golden.jsonl" if index in golden else "curated.jsonl"].append(line + "\n")
    review = {"edits": edits, "rejected": sorted(rejected), "golden": sorted(golden)}
    written = {leaf: "".join(lines) for leaf, lines in kept.items()}
    written[".review.json"] = json.dumps(review, indent=2, ensure_ascii=False) + "\n"
    for leaf, text in written.items():
        if (folder / leaf).is_symlink():
            raise ActuatorRefusal(f"Refusing to write through symbolic link {leaf}.")
        atomic_write_text(folder / leaf, text)
    counts = {
        "keep": len(kept["curated.jsonl"]),
        "rejected": len(rejected),
        "golden": len(golden),
    }
    return {
        "upload_id": name,
        "filename": file.name,
        "total": len(rows),
        "counts": counts,
        "curated_count": counts["keep"],
        "golden_count": counts["golden"],
        "rejected_count": counts["rejected"],
        "curated_path": str((folder / "curated.jsonl").resolve()),
        "golden_path": str((folder / "golden.jsonl").resolve()),
    }


def corpus_spec(text: Any) -> tuple[ConceptDataSpec, str]:
    """A corpus spec from its YAML, and the YAML as Actuator writes it."""
    document = yaml_mapping(text, "spec_yaml")
    if set(document) == {"data"} and isinstance(document["data"], Mapping):
        document = document["data"]
    try:
        spec = ConceptDataSpec(**document)
    except ValidationError as exc:
        raise ActuatorRefusal(f"Invalid corpus spec: {what_is_wrong(exc)}") from None
    written = spec.model_dump(mode="json", exclude_none=True)
    return spec, yaml.safe_dump(written, sort_keys=False)


class _Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class _CorpusDraft(Asked):
    """The corpus a person describes, in a first request or over a chat about it."""

    topic: str = ""
    good_criteria: str = ""
    method: Literal["dpo", "grpo", "kto", "sft"] = "sft"
    target_rows: int = Field(100, ge=1, le=50_000, strict=True)
    heldout_rows: int = Field(20, ge=0, le=10_000, strict=True)
    provider: str = "ollama/qwen3:8b"
    seed: StrictInt = 42
    chat_history: list[_Turn] = []
    examples: Examples = []
    mask_pii: bool = True
    assistant_provider: str = ""
    allow_unisolated_cli: bool = False


@data.post("/v0/corpus/vibe-draft")
def post_corpus_vibe_draft(body: Body) -> Payload:
    if body.get("method") in ("decision", "router"):
        raise ActuatorRefusal(
            f"{body['method']} corpora are built from traces: POST /v0/corpus/pull."
        )
    asked = _CorpusDraft.of(body)
    turns = [turn for turn in asked.chat_history[-20:] if turn.content]
    wanted = [turn.content for turn in turns if turn.role == "user"]
    topic = asked.topic or next(iter(wanted), "")
    if not topic:
        raise ActuatorRefusal("Describe the topic or goal for this corpus (topic is required).")
    good = asked.good_criteria
    draft = draft_vibe_concept_spec(
        topic=topic,
        guidance=[*wanted, *([f"Quality criteria: {good}"] if good else [])],
        examples=[e.model_dump() for e in asked.examples],
        **asked.model_dump(
            include={"method", "target_rows", "heldout_rows", "provider", "seed", "mask_pii"}
        ),
    )
    if asked.assistant_provider:
        unisolated = asked.allow_unisolated_cli
        draft = refined_draft(draft, asked.assistant_provider, allow_unisolated_cli=unisolated)
    spec = draft["spec"]
    rows = f"{spec['count']} train + {spec['heldout_count']} held-out rows"
    problem = draft["assistant_problem"]
    refined = "; ".join(draft["refinements_applied"])
    said = (
        f"Drafted a {asked.method} corpus spec ({rows} across {len(spec['axes'])} variety axes)."
        f"{f' Applied refinements: {refined}.' if refined else ''}"
    )
    assisted = bool(asked.assistant_provider) and problem is None
    if assisted:
        said = f"Refined the corpus spec via {asked.assistant_provider} ({rows})."
    return {
        "spec_yaml": draft["yaml"],
        "spec": spec,
        "target_method": asked.method,
        "plan": draft["plan"],
        "warnings": [problem] if problem else [],
        "assistant_reply": said,
        "draft_source": "assistant" if assisted else "deterministic",
    }


class _CorpusPreview(Asked):
    count: int = Field(5, ge=1, le=10, strict=True)


@data.post("/v0/corpus/preview")
def post_corpus_preview(body: Body) -> Payload:
    spec, _ = corpus_spec(body.get("spec_yaml"))
    return preview_concept_dataset(spec, preview_count=_CorpusPreview.of(body).count)


@data.post("/v0/corpus/build", status_code=201)
def post_corpus_build(ctx: Ctx, body: Body) -> Payload:
    spec, written = corpus_spec(body.get("spec_yaml"))
    request = {
        "kind": "corpus-build",
        "spec_yaml": written,
        "name": str(body.get("name") or spec.name),
        **{key: body[key] for key in ("project", "out") if body.get(key) is not None},
    }
    return shown_job(ctx.store, ctx.store.create(request))


def _without_credentials(value: Any, found: Payload) -> Any:
    """``value`` without the credentials anywhere in it, which are put in ``found``."""
    if isinstance(value, list):
        return [_without_credentials(item, found) for item in value]
    if not isinstance(value, Mapping):
        return value
    kept = {}
    for name, item in value.items():
        key = str(name).lower()
        if key == "auth_headers" and isinstance(item, Mapping):
            sent = {k: v.strip() for k, v in item.items() if isinstance(v, str) and v.strip()}
            found.setdefault("auth_headers", {}).update(sent)
        elif key == "credentials" and isinstance(item, Mapping):
            found.update({str(k): v for k, v in item.items() if v not in (None, "")})
        elif key in (*CREDENTIALS, "auth_headers", "credentials"):
            found.update({key: item} if item not in (None, "") else {})
        else:
            kept[str(name)] = _without_credentials(item, found)
    return kept


def _refuse_bad_address(raw: str, what: str) -> None:
    """Refuse an address that is not a plain http(s) one, or that carries more than an address."""
    plain = re.sub(r"^sitrep(\+http)?(?=:)", "http", raw, flags=re.IGNORECASE)
    try:
        parsed = urlsplit(plain)
    except ValueError:
        raise ActuatorRefusal(f"{what} URL is malformed.") from None
    if parsed.scheme.lower() not in ("http", "https", "sitrep+https") or not parsed.hostname:
        said = "must be a valid http:// or https:// URL"
        if what == "source":
            said = f"must be one of {PULL_SOURCES} or a file this server can read"
        raise ActuatorRefusal(f"{what} {said}.")
    if parsed.username is not None or "?" in raw or "#" in raw:
        raise ActuatorRefusal(
            f"{what} URL cannot hold credentials, a query or a fragment; send the token separately."
        )


class _Pull(Asked):
    """Which traces to pull, from where, in what shape."""

    source: str
    source_path: str = Field("", exclude=True)
    host: str = ""
    shape: str = "sft"
    limit: int | None = Field(None, ge=1, strict=True)
    tag: list[str] | str = []


def _pull_request(body: Payload) -> Payload:
    asked = _Pull.of(body)
    source = asked.source
    if source.lower() in ("jsonl", "file"):
        path = Path(asked.source_path or "-").expanduser()
        if not path.is_file():
            said = f"source_path {asked.source_path!r} is not a file this server can read."
            raise ActuatorRefusal(said)
        source = str(path.resolve())
    elif source.lower() not in PULL_SOURCES and not Path(source).expanduser().is_file():
        _refuse_bad_address(source, "source")
    if asked.host:
        _refuse_bad_address(asked.host, "host")
    shape = asked.shape.lower()
    if shape not in CANONICAL_SHAPES:
        raise ActuatorRefusal(f"shape {shape!r} is not one of {sorted(CANONICAL_SHAPES)}.")
    tags = asked.tag.split(",") if isinstance(asked.tag, str) else asked.tag
    named = {"host": asked.host, "tag": [tag.strip() for tag in tags if tag.strip()]}
    rest = {k: v for k, v in body.items() if k not in ("host", "tag", "source_path")}
    given = {key: value for key, value in named.items() if value}
    return {**rest, **given, "source": source, "shape": shape, "kind": "corpus-pull"}


def start_pull(store: JobStore, body: Mapping[str, Any], headers: Mapping[str, str]) -> Payload:
    """Pull a corpus from traces, keeping credentials out of the job's record and any refusal."""
    credentials: Payload = {}
    request = _without_credentials(body, credentials)
    for header, name in (("x-sitrep-token", "sitrep_token"), ("x-provider-token", "token")):
        sent = headers.get(header, "").strip()
        if sent:
            credentials.setdefault(name, sent)
    try:
        return store.create(_pull_request(request), credentials=credentials)
    except ActuatorRefusal as exc:
        raise ActuatorRefusal(
            hide_secrets(str(exc), credentials),
            code=exc.code,
            facts=exc.facts,
            remedies=exc.remedies,
        ) from None


@data.post("/v0/corpus/pull", status_code=201)
def post_corpus_pull(ctx: Ctx, body: Body, request: Request) -> Payload:
    return shown_job(ctx.store, start_pull(ctx.store, body, request.headers))

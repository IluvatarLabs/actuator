"""A dataset's rows: read from where they are, mapped to one shape TRL trains on, and checked."""

from __future__ import annotations

import functools
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.data.rows import images
from actuator.data.rows.formats import (
    _TRL_KEYS as _TRL_KEYS,
    _ANSWERS,
    HOW_TO_NAME,
    TARGETS as TARGETS,
    after_system,
    check_targets,
    clean_chat_template_kwargs as clean_chat_template_kwargs,
    conversational as conversational,
    inferred_columns,
    parse_columns as parse_columns,
    read_row,
    supports_per_row_chat_template_kwargs as supports_per_row_chat_template_kwargs,
    usual_names,
    validate_chat_template_kwargs_rows as validate_chat_template_kwargs_rows,
)
from actuator.data.rows.images import images_digest as images_digest
from actuator.data.rows.media import (
    _fetch_tasks as _fetch_tasks,
    _load_hub,
    _read,
    example_path as example_path,
    file_rows,
    hub_parts as hub_parts,
    hub_rows,
    iter_rows as iter_rows,
    load_hub as load_hub,
    table_row as table_row,
    task_set,
)
from actuator.data.rows.splitting import (
    CONTAMINATION_NGRAM as CONTAMINATION_NGRAM,
    CONTAMINATION_THRESHOLD as CONTAMINATION_THRESHOLD,
    contamination as contamination,
    distinct_examples as distinct_examples,
    joined as joined,
    mixed as mixed,
    near_duplicates as near_duplicates,
    split as split,
    write_split as write_split,
)
from actuator.data.rows.types import (
    _IMAGE_COLUMNS,
    GOAL_KINDS as GOAL_KINDS,
    SHAPES,
    SPLIT_SCHEMA,
    SUFFIXES as SUFFIXES,
    DataRefusal,
    Validated,
)
from actuator.io.atomic import iter_jsonl_lines


def _split_record(path: Path) -> dict[str, Any] | None:
    if path.name not in ("train.jsonl", "dev.jsonl", "unseen.jsonl"):
        return None
    try:
        record = json.loads((path.parent / "split.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    ours = isinstance(record, dict) and record.get("schema") == SPLIT_SCHEMA
    return record if ours and record.get("shape") in SHAPES else None


def split_parts(dataset: str | Path) -> dict[str, Path] | None:
    path = Path(dataset).expanduser()
    if path.name != "train.jsonl" or _split_record(path) is None:
        return None
    files = {n: path.parent / f"{n}.jsonl" for n in ("train", "dev", "unseen")}
    parts = {n: p for n, p in files.items() if p.is_file()}
    return parts if {"train", "unseen"} <= parts.keys() else None


def _from_split(
    path: Path, digest: str, raw: list[Any], record: Mapping[str, Any], kind: str | None
) -> Validated:
    shape = record["shape"]
    if not raw and record.get(path.stem) == []:
        raise DataRefusal(
            f"{path}: the run that wrote this split held no examples back for it; name a file that "
            "holds examples"
        )
    if not raw or not all(isinstance(row, dict) for row in raw):
        raise DataRefusal(f"{path}: a split part whose rows are not the records it wrote")
    _check_kind(path, shape, kind)
    pictured = record.get("images", 0)
    return Validated(
        Path(record["source"]["path"]) if shape == "tasks" else path,
        digest,
        shape,
        raw,
        tuple(record.get("unused_columns", ())),
        images=pictured,
        tasks=record.get("tasks"),
        content=record.get("content"),
        digests=tuple(tuple(Path(f).stem for f in row.get("images") or ()) for row in raw)
        if pictured
        else (),
    )


def _check_kind(path: Path, shape: str, kind: str | None, note: str = "") -> None:
    if kind is not None and kind not in SHAPES[shape]:
        raise DataRefusal(
            f"{path}: its rows are {shape}, which {list(SHAPES[shape])} train on, not {kind!r}{note}"
        )


class _Columns:
    def __init__(
        self, raw: Sequence[Any], asked: Mapping[str, str], prefer: str | None, path: Path | str
    ) -> None:
        self.found = list(dict.fromkeys(k for row in raw if isinstance(row, dict) for k in row))
        self.asked = dict(asked)
        self.inferred = {} if asked else inferred_columns(self.found, prefer)
        check_targets(self.asked, path)
        self.parts = {
            source: [source] if source in self.found else source.split("+") for source in asked
        }

    def _joined(self, row: Mapping[str, Any], source: str, where: str) -> Any:
        parts = self.parts[source]
        if len(parts) == 1:
            return row[parts[0]]
        texts = []
        for name in parts:
            value = row.get(name)
            if isinstance(value, (list, dict)):
                raise DataRefusal(
                    f"{where}'s {name} is not text, so it cannot be joined into {source}; join "
                    "only columns that hold text"
                )
            if value not in (None, ""):
                texts.append(str(value))
        return "\n\n".join(texts)

    def named(self, row: dict[str, Any], where: str) -> tuple[dict[str, Any], dict[str, str]]:
        if not self.asked:
            return usual_names(row, self.inferred), {self.inferred.get(k, k): k for k in row}
        mapped = {
            self.asked[source]: self._joined(row, source, where)
            for source, parts in self.parts.items()
            if any(part in row for part in parts)
        }
        return mapped, {target: source for source, target in self.asked.items()}

    def read(
        self, row: dict[str, Any], prefer: str | None, where: str
    ) -> tuple[str, dict[str, Any], set[str], dict[str, Any], dict[str, str]]:
        named, origin = self.named(row, where)
        try:
            return *read_row(named, prefer, origin, where), named, origin
        except DataRefusal as exc:
            raise self.unmapped(row, where) if self.asked and exc.columns else exc from None

    def unmapped(self, row: Mapping[str, Any], where: str) -> DataRefusal:
        lacking = sorted(s for s, parts in self.parts.items() if not any(p in row for p in parts))
        if lacking:
            return DataRefusal(
                f"{where} has no column {', '.join(lacking)} (its columns: {', '.join(sorted(row))})"
            )
        given = sorted((target, source) for source, target in self.asked.items())
        named = ", ".join(t if s == t else f"{s} as {t}" for t, s in given)
        return DataRefusal(
            f"{where}: --columns reads only {named}, and those make no format Actuator reads (each "
            "needs its own fields, for example prompt and completion, or messages). Name every "
            f"column to read, {HOW_TO_NAME}",
            columns=sorted(self.asked),
        )


def _validated(
    path: Path,
    digest: str,
    raw: list[Any],
    kind: str | None,
    columns: Mapping[str, str] | None,
    prefer: str | None = None,
    *,
    base: Path | None = None,
) -> Validated:
    if not raw:
        raise DataRefusal(f"{path}: contains no rows")
    naming = _Columns(raw, columns or {}, prefer or kind, path)
    missing = [n for parts in naming.parts.values() for n in parts if n not in naming.found]
    if missing:
        raise DataRefusal(
            f"{path}: has no column {', '.join(missing)} (its columns: {', '.join(naming.found)})"
        )
    shape = ""
    rows = []
    unused: dict[str, None] = {}
    fields: dict[str, str] = {}
    digests: list[tuple[str, ...]] = []
    for number, given in enumerate(raw, start=1):
        where = f"{path}: row {number}"
        if not isinstance(given, dict):
            raise DataRefusal(f"{where} is not a record of named fields")
        row = json.loads(json.dumps(given, default=str))
        row_shape, mapped, used, read, origin = naming.read(row, prefer or kind, where)
        shape = shape or row_shape
        if row_shape != shape:
            raise DataRefusal(
                f"{where} is {row_shape} and those before it are {shape}; one file trains one "
                "method, so split the file"
            )
        fields.update((name, origin[name]) for name in read if name in used)
        taken = {part for n in used for part in naming.parts.get(origin[n], [origin[n]])}
        unused.update(dict.fromkeys(column for column in row if column not in taken))
        shown = images.row_images(read, base, where)
        digests.append(tuple(sha for _, sha in shown))
        rows.append({**mapped, "images": [image for image, _ in shown]} if shown else mapped)
    validate_chat_template_kwargs_rows(rows, source=path)
    count = sum(map(bool, digests))
    if count:
        if shape == "text" and not images.marked(rows, digests, path):
            shape = "prompt-completion"
            rows = [images.shown_first(r, len(d)) for r, d in zip(rows, digests, strict=True)]
        rows = [{"images": [], **conversational(row, shape)} for row in rows]
        for number, (row, shas) in enumerate(zip(rows, digests, strict=True), start=1):
            images.check_places(row, shape, len(shas), f"{path}: row {number}")
    elif shape in _ANSWERS and any(isinstance(row["prompt"], list) for row in rows):
        rows = [conversational(row, shape) for row in rows]
    unread = f"; not trained on: {', '.join(unused)}" if unused else ""
    _check_kind(path, shape, kind, f"{unread}. Name the columns to read with --columns")
    return Validated(
        path,
        digest,
        shape,
        rows,
        tuple(unused),
        fields,
        images=count,
        content=images_digest(digests) if count else None,
        digests=tuple(digests) if count else (),
        auto_mapped={s: t for s, t in naming.inferred.items() if fields.get(t) == s},
    )


def validate(
    path: str | Path,
    kind: str | None = None,
    *,
    columns: Mapping[str, str] | None = None,
    prefer: str | None = None,
) -> Validated:
    try:
        found = Path(path).stat()
    except OSError:
        found = None
    seen = found and (found.st_mtime_ns, found.st_size)
    return _validate(Path(path), seen, kind, tuple((columns or {}).items()), prefer)


@functools.lru_cache(maxsize=1)
def _validate(
    path: Path,
    _seen: tuple[int, int] | None,
    kind: str | None,
    named: tuple[tuple[str, str], ...],
    prefer: str | None,
) -> Validated:
    columns = dict(named) or None
    pictures = images.image_columns(columns)
    digest, raw = _read(path, pictures)
    record = None if columns else _split_record(path)
    if record is not None:
        return _from_split(path, digest, raw, record, kind)
    rows = _validated(path, digest, raw, kind, columns, prefer, base=path.parent)
    if rows.images and path.suffix.lower() == ".parquet":
        return replace(rows, tables=((path.resolve(), pictures),))
    return rows


def hub_validated(
    spec: str,
    kind: str | None = None,
    *,
    columns: Mapping[str, str] | None = None,
    prefer: str | None = None,
) -> Validated:
    from actuator.recipes.schema import HARBOR

    if spec.startswith(HARBOR):
        return task_set(spec, kind, columns)
    found, verified = _load_hub(spec)
    pictures = images.image_columns(columns)
    digest, raw = hub_rows(found, pictures, spec)
    rows = _validated(Path(spec), digest, raw, kind, columns, prefer)
    return replace(
        rows, revision_verified=verified, tables=((found, pictures),) if rows.images else ()
    )


def with_system_prompt(rows: Validated, text: str) -> Validated:
    if rows.shape in ("text", "tasks"):
        holds = "plain text" if rows.shape == "text" else "tasks with instructions of their own"
        raise DataRefusal(
            f"{rows.path}: holds {holds}, so a system prompt has no turns to frame; leave it out, "
            "or give prompts with answers or conversations"
        )
    field = "messages" if rows.shape == "messages" else "prompt"
    return replace(
        rows,
        rows=[
            {**row, field: after_system(text, row[field])}
            for row in (conversational(r, rows.shape) for r in rows.rows)
        ],
    )


def prompted(rows: Validated) -> Validated:
    if rows.shape in ("prompt-completion", "prompt-only"):
        return rows
    if rows.shape != "messages":
        raise DataRefusal(
            f"{rows.path}: holds {rows.shape} rows, and distillation needs a prompt in each; give "
            "prompts (with or without answers) or conversations"
        )
    out = []
    for number, row in enumerate(rows.rows, start=1):
        turns = row["messages"]
        last = max((i for i, t in enumerate(turns) if t.get("role") == "assistant"), default=0)
        if not last:
            raise DataRefusal(
                f"{rows.path}: example {number} has no assistant reply after a question; give "
                "every conversation at least one of each"
            )
        kept = {k: v for k, v in row.items() if k != "messages"}
        out.append({**kept, "prompt": turns[:last], "completion": [turns[last]]})
    return replace(rows, shape="prompt-completion", rows=out)


def rows_as_trained(
    path: str | Path, kind: str | None, *, allow_embedded_images: bool = False
) -> tuple[list[Any], bool]:
    """The rows as training reads them, and whether they hold images."""
    from actuator.eval.heldout import MIN_SPLIT_ROWS

    path = Path(path)
    try:
        read = validate(path, prefer=kind)
    except DataRefusal as exc:
        raw = [] if exc.code == "invalid_chat_template_kwargs" else _read(path, frozenset())[1]
        if not raw:
            raise
        return raw, any(isinstance(row, dict) and {*_IMAGE_COLUMNS} & row.keys() for row in raw)
    if read.tables and not allow_embedded_images:
        raise DataRefusal(
            f"{path}: holds its images inside the file, which training reads from the split its "
            f"check writes: leave out --no-eval, with {MIN_SPLIT_ROWS} or more examples, or give "
            "image paths"
        )
    return read.rows, read.images > 0


def row_as_trained(
    row: dict[str, Any],
    kind: str | None,
    *,
    columns: Mapping[str, str] | None = None,
    where: str = "the row",
) -> tuple[str, dict[str, Any]]:
    naming = _Columns([row], columns or {}, kind, where)
    shape, mapped, _, named, _ = naming.read(row, kind, where)
    pictures = {c: named[c] for c in _IMAGE_COLUMNS if named.get(c) not in (None, "", [])}
    return shape, {**mapped, **pictures}


def iter_rows_as_trained(path: str | Path, kind: str | None) -> Iterator[Any]:
    path = Path(path)
    if _split_record(path) is not None:
        try:
            yield from map(json.loads, iter_jsonl_lines(path, encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise DataRefusal(f"{path}: cannot be read as JSON Lines: {exc}") from None
        return
    for number, row in enumerate(file_rows(path), start=1):
        if isinstance(row, dict):
            with suppress(DataRefusal):
                row = row_as_trained(row, kind, where=f"{path}: row {number}")[1]
        yield row


def preview(
    source: str | Path,
    *,
    columns: Mapping[str, str] | None = None,
    n: int = 5,
    method: str | None = None,
) -> dict[str, Any]:
    from actuator.recipes.pipeline import local_dataset_path

    pictures = images.image_columns(columns)
    path = local_dataset_path(str(source))
    digest, raw = (
        hub_rows(load_hub(str(source)), pictures, str(source))
        if path is None
        else _read(path, pictures)
    )
    prefer = None if method in (None, "auto") else GOAL_KINDS.get(method, method)
    first = slice(max(n, 0))
    found = _Columns(raw, {}, None, path or Path(source)).found
    seen = {"shape": None, "methods": [], "columns": found, "rows": len(raw), "read": {}}
    try:
        rows = _validated(
            path or Path(source), digest, raw, None, columns, prefer, base=path and path.parent
        )
    except DataRefusal as exc:
        if not exc.columns:
            raise
        shown = [images.without_images(row, pictures) for row in raw[first]]
        held = (isinstance(r, dict) and any(r.get(c) for c in pictures) for r in raw)
        return {
            **seen,
            "sample": json.loads(json.dumps(shown, default=str)),
            "unused_columns": found,
            "images": sum(held),
        }
    return {
        **seen,
        "shape": rows.shape,
        "methods": list(rows.methods),
        "read": dict(rows.read),
        "sample": [images.without_images(row, pictures) for row in rows.rows[first]],
        "unused_columns": list(rows.unused_columns),
        "images": rows.images,
        **({"auto_mapped": dict(rows.auto_mapped)} if rows.auto_mapped else {}),
    }

"""File/Parquet/table streaming, image validation, and hashing helpers for dataset rows."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import os
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.data.jsonl import iter_jsonl_lines
from actuator.data.rows.types import (
    _IMAGE_COLUMNS,
    _IMAGE_TOKEN,
    _ROWS_AT_ONCE,
    SUFFIXES,
    DataRefusal,
    parse_qa_text,
)
from actuator.errors import install_command


def _file_sha256(path: str | Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sha256_json(value: Any) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(value).encode()).hexdigest()


def images_digest(digests: Sequence[Sequence[str]]) -> str:
    """Return the SHA-256 over image-carrying rows' digest lists in row order."""
    return _sha256_json([list(row) for row in digests if row])


def _plain(row: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(row, default=str))


def _line(row: Mapping[str, Any]) -> bytes:
    return (json.dumps(row, sort_keys=True, default=str) + "\n").encode()


def _unfilled(row: dict[str, Any]) -> dict[str, Any]:
    def drop(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: drop(v) for k, v in value.items() if v is not None}
        if isinstance(value, list):
            return [drop(it) for it in value]
        return value

    return {col: drop(val) for col, val in row.items()}


def _parts(source: str, columns: Sequence[str]) -> list[str]:
    return [source] if source in columns or "+" not in source else source.split("+")


def _joined_columns(
    row: Mapping[str, Any], names: Sequence[str], path: Path, number: int, source: str
) -> Any:
    if len(names) == 1:
        return row[names[0]]
    texts: list[str] = []
    for name in names:
        val = row.get(name)
        if isinstance(val, (list, dict)):
            raise DataRefusal(
                f"{path}: row {number}'s {name} is not text, so it cannot be joined into "
                f"{source}; join only columns that hold text"
            )
        if val not in (None, ""):
            texts.append(str(val))
    return "\n\n".join(texts)


def _image_sources(columns: Mapping[str, str] | None) -> frozenset[str]:
    if not columns:
        return frozenset(_IMAGE_COLUMNS)
    return frozenset(src for src, dst in columns.items() if dst in _IMAGE_COLUMNS)


def _imageless(row: Any, keys: Collection[str]) -> Any:
    if not isinstance(row, Mapping):
        return row
    return {k: v for k, v in row.items() if k not in keys and k not in _IMAGE_COLUMNS}


def _image_entries(row: Mapping[str, Any], path: Path, number: int) -> list[Any]:
    one = None if row.get("image") in (None, "") else row["image"]
    several = None if row.get("images") in (None, "", []) else row["images"]
    if one is not None and several is not None:
        raise DataRefusal(
            f"{path}: row {number} has both an image and an images column, and training would "
            "read the one image in place of the list; give all of the row's images in images"
        )
    if several is not None and not isinstance(several, list):
        raise DataRefusal(
            f"{path}: row {number}'s images is not a list; give a list of images, or one image "
            "in a column named image"
        )
    return [one] if one is not None else list(several or ())


def _marked(
    rows: Sequence[Mapping[str, Any]], digests: Sequence[Sequence[str]], path: Path
) -> bool:
    marks = [
        (num, _IMAGE_TOKEN.search(row["text"]) if isinstance(row["text"], str) else None)
        for num, (row, shas) in enumerate(zip(rows, digests, strict=True), start=1)
        if shas
    ]
    marked = next(((n, m) for n, m in marks if m), None)
    unmarked = next((n for n, m in marks if not m), None)
    if marked and unmarked:
        raise DataRefusal(
            f"{path}: row {marked[0]}'s text marks where its images go ({marked[1].group()}) and "
            f"row {unmarked}'s does not, and one file trains one way: mark every row's images in "
            "its text, or none (a text with no mark is trained as the answer to its images)"
        )
    return marked is not None


def _paired(row: dict[str, Any], count: int) -> dict[str, Any]:
    return {
        "prompt": [{"role": "user", "content": [{"type": "image"} for _ in range(count)]}],
        "completion": [{"role": "assistant", "content": row["text"]}],
        **{k: v for k, v in row.items() if k != "text"},
    }


def _placed(row: Mapping[str, Any], shape: str, count: int, path: Path, number: int) -> None:
    if shape not in ("messages", "prompt-completion"):
        return
    if row.get("tools"):
        raise DataRefusal(
            f"{path}: row {number} has tools, and training on rows with images shows a model "
            "no tools; leave out the tools, or the images"
        )
    places = {"messages": count} if shape == "messages" else {"prompt": count, "completion": 0}
    for key, given in places.items():
        turns = row[key]
        if not isinstance(turns, list):
            continue
        room = 0
        opened = False
        for turn in turns:
            role = turn.get("role") if isinstance(turn, dict) else None
            content = turn.get("content") if isinstance(turn, dict) else None
            if role not in ("system", "user", "assistant", "tool"):
                raise DataRefusal(
                    f"{path}: row {number} has a turn whose role is {role!r}, and training on "
                    "rows with images reads the roles system, user, assistant and tool only"
                )
            if role == "user" and isinstance(content, str) and not opened:
                room = room + given
                opened = True
            elif role != "tool" and isinstance(content, list):
                for part in content:
                    if not (isinstance(part, dict) and part.get("type") == "image"):
                        continue
                    if "image" in part:
                        raise DataRefusal(
                            f"{path}: row {number} gives an image inside a turn, and training "
                            "reads a row's images from its images list alone; put that image's "
                            'path there, in order, and leave {"type": "image"} in its place'
                        )
                    room += 1
        if key == "completion" and room:
            raise DataRefusal(
                f'{path}: row {number}\'s completion holds {{"type": "image"}}, and an answer '
                "holds no image; put the image's place in the prompt"
            )
        if room != given:
            raise DataRefusal(
                f"{path}: row {number} has {count} image{'s' * (count != 1)} and its turns have "
                f"room for {room}: the images go, in order, before the first user turn's text, "
                'or into each {"type": "image"} of a turn; give one image for each place'
            )


def _opens(image: Path | io.BytesIO, what: str, path: Path, number: int) -> None:
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError:
        raise DataRefusal(
            f"{path}: row {number} names images, and opening them needs Pillow, which comes "
            f"with the trl extra: {install_command('trl')}"
        ) from None
    try:
        Image.open(image).close()
    except (UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise DataRefusal(
            (
                f"{what} is not an image Pillow opens ({exc}); give an image Pillow opens, "
                "such as a PNG or a JPEG"
            )
        ) from None


def _image(entry: Any, base: Path | None, path: Path, number: int, at: int) -> tuple[Any, str]:
    what = f"{path}: row {number}'s image {at}"
    if isinstance(entry, Mapping) and set(entry) == {"sha256", "suffix"}:
        return entry, entry["sha256"]
    if isinstance(entry, Mapping) and entry.get("bytes") is None and entry.get("path"):
        entry = entry["path"]
    if not isinstance(entry, str) or not entry:
        raise DataRefusal(
            f"{what} is neither an image file's path nor an image's bytes (it holds "
            f"{type(entry).__name__}); give each image as its file's path, absolute or relative "
            "to the data file's folder, or leave the column out by naming the columns to read with --columns"
        )
    file = Path(entry).expanduser()
    if not file.is_absolute():
        if base is None:
            raise DataRefusal(
                f"{what}, {entry}, is a relative path, and a Hub dataset has no folder on this "
                "computer to read it from; give it as an absolute path"
            )
        file = base / file
    file = file.resolve()
    try:
        sha = _file_sha256(file)
    except OSError as exc:
        raise DataRefusal(
            f"{what}, {entry}, cannot be read at {file}: {exc.strerror or exc}. A relative path "
            "is read from the data file's folder; give the image's path from there, or an absolute one"
        ) from None
    _opens(file, f"{what}, {file},", path, number)
    return str(file), sha


def _suffix(name: Any) -> str:
    suffix = Path(name).suffix.lower() if isinstance(name, str) else ""
    return suffix if suffix[1:].isalnum() else ""


def _in_table(
    row: dict[str, Any], keys: Collection[str], source: str | Path, number: int
) -> dict[str, Any]:
    def bytes_of(entry: Any) -> bytes | bytearray | None:
        data = entry.get("bytes") if isinstance(entry, Mapping) else None
        return data if isinstance(data, bytes | bytearray) else None

    def held(entry: Any, at: int) -> Any:
        data = bytes_of(entry)
        if data is None:
            return entry
        _opens(io.BytesIO(data), f"{source}: row {number}'s image {at}", Path(source), number)
        return {"sha256": hashlib.sha256(data).hexdigest(), "suffix": _suffix(entry.get("path"))}

    for key in {*_IMAGE_COLUMNS, *keys}:
        value = row.get(key)
        entries = value if isinstance(value, list) else [value]
        if key not in keys:
            if any(bytes_of(e) is not None for e in entries):
                row[key] = None
        elif value is not None:
            held_entries = [held(e, at) for at, e in enumerate(entries, start=1)]
            row[key] = held_entries if isinstance(value, list) else held_entries[0]
    return row


def _image_sha(image: Any) -> str:
    return image["sha256"] if isinstance(image, Mapping) else _file_sha256(image)


def _written(file: Path, write: Callable[[Path], Any]) -> None:
    if file.is_file():
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    staged = file.with_name(f".{file.name}.{os.getpid()}")
    try:
        write(staged)
        os.replace(staged, file)
    finally:
        staged.unlink(missing_ok=True)


def _require_pyarrow(path: Path) -> None:
    if importlib.util.find_spec("pyarrow.parquet") is None:
        raise DataRefusal(
            (
                f"{path}: Parquet needs pyarrow, which comes with the trl extra: "
                f"{install_command('trl')}"
            )
        )


def _table_rows(table: Any) -> Iterator[dict[str, Any]]:
    if not isinstance(table, Path):
        for start in range(0, len(table), _ROWS_AT_ONCE):
            yield from table.select(range(start, min(start + _ROWS_AT_ONCE, len(table)))).to_list()
        return
    import pyarrow
    import pyarrow.parquet

    try:
        stream = pyarrow.parquet.ParquetFile(table)
    except (OSError, pyarrow.ArrowException) as exc:
        raise DataRefusal(f"{table}: cannot be read as a Parquet file: {exc}") from None
    with stream:
        for batch in stream.iter_batches(batch_size=_ROWS_AT_ONCE, use_threads=False):
            yield from batch.to_pylist()


def _check_suffix(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".partial":
        raise DataRefusal(
            f"{path}: a generation that did not finish; only a completed one is renamed "
            "to .jsonl, and a partial one is never a dataset"
        )
    if suffix not in SUFFIXES:
        raise DataRefusal(f"{path}: reads {', '.join(SUFFIXES)} files, not {suffix!r}")
    return suffix


def _parquet(path: Path, keys: Collection[str]) -> tuple[str, list[Any]]:
    _require_pyarrow(path)
    try:
        digest = "sha256:" + _file_sha256(path)
    except OSError as exc:
        raise DataRefusal(f"{path}: cannot be read as a Parquet file: {exc}") from None
    return digest, [
        _in_table(_unfilled(row), keys, path, i) for i, row in enumerate(_table_rows(path), start=1)
    ]


def _read(path: Path, keys: Collection[str]) -> tuple[str, list[Any]]:
    suffix = _check_suffix(path)
    if suffix == ".parquet":
        return _parquet(path, keys)
    try:
        data = path.read_bytes()
        text = data.decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise DataRefusal(f"{path}: cannot be read as UTF-8 text: {exc}") from None
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    if suffix in (".txt", ".md"):
        qa_rows = parse_qa_text(text)
        if qa_rows:
            return digest, qa_rows
        return digest, [{"text": ln.rstrip("\r")} for ln in text.split("\n") if ln.strip()]
    if suffix == ".csv":
        return digest, list(csv.DictReader(io.StringIO(text)))
    if suffix == ".json" and text.lstrip().startswith("["):
        try:
            return digest, json.loads(text)
        except ValueError as exc:
            raise DataRefusal(f"{path}: is not a JSON array of records: {exc}") from None
    rows: list[Any] = []
    for num, line in enumerate(iter_jsonl_lines(text), start=1):
        try:
            rows.append(json.loads(line))
        except ValueError as exc:
            raise DataRefusal(f"{path}: row {num} is not JSON: {exc}") from None
    return digest, rows


def _iter_raw(path: Path) -> Iterator[Any]:
    """Stream raw records from ``path`` lazily without reading the whole file into memory."""
    suffix = _check_suffix(path)
    if suffix == ".parquet":
        _require_pyarrow(path)
        for row in _table_rows(path):
            yield _unfilled(row)
        return
    if suffix == ".csv":
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    yield dict(row)
        except (OSError, UnicodeDecodeError) as exc:
            raise DataRefusal(f"{path}: cannot be read as UTF-8 text: {exc}") from None
        return
    if suffix in (".txt", ".md"):
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise DataRefusal(f"{path}: cannot be read as UTF-8 text: {exc}") from None
        qa_rows = parse_qa_text(text)
        if qa_rows:
            yield from qa_rows
            return
        for ln in text.split("\n"):
            line = ln[:-1] if ln.endswith("\r") else ln
            if line.strip():
                yield {"text": line}
        return
    try:
        with path.open("r", encoding="utf-8-sig", newline="\n") as stream:
            if suffix == ".json":
                first = ""
                while ch := stream.read(1):
                    if not ch.isspace():
                        first = ch
                        break
                stream.seek(0)
                if first == "[":
                    try:
                        parsed = json.load(stream)
                    except ValueError as exc:
                        raise DataRefusal(
                            f"{path}: is not a JSON array of records: {exc}"
                        ) from None
                    if isinstance(parsed, list):
                        yield from parsed
                    return
            number = 0
            for raw_line in stream:
                line = raw_line.rstrip("\r\n")
                if not line.strip():
                    continue
                number += 1
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise DataRefusal(f"{path}: row {number} is not JSON: {exc}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise DataRefusal(f"{path}: cannot be read as UTF-8 text: {exc}") from None

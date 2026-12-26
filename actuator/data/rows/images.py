"""Images in dataset rows: found by path or inside a table, bounded to fit ``max_length``,
matched to the turns that show them, and copied beside a written split."""

from __future__ import annotations

import functools
import hashlib
import io
import json
import math
import os
import re
import shutil
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.data.rows.types import _IMAGE_COLUMNS, DataRefusal, Validated
from actuator.errors import install_command
from actuator.io.safe_tree import sha256_file

_MARK = re.compile(
    r"[<\[][^<>\[\]\s\\{}]*(?:image|img|vision|media)[^<>\[\]\s\\{}]*[>\]]", re.IGNORECASE
)
_ROLES = ("system", "user", "assistant", "tool")


def json_digest(value: Any) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(value).encode()).hexdigest()


def images_digest(digests: Sequence[Sequence[str]]) -> str:
    return json_digest([list(row) for row in digests if row])


def image_sha(image: Any) -> str:
    return image["sha256"] if isinstance(image, Mapping) else sha256_file(Path(image))


def image_columns(columns: Mapping[str, str] | None) -> frozenset[str]:
    if not columns:
        return frozenset(_IMAGE_COLUMNS)
    return frozenset(source for source, target in columns.items() if target in _IMAGE_COLUMNS)


def without_images(row: Any, columns: Collection[str]) -> Any:
    if not isinstance(row, Mapping):
        return row
    return {k: v for k, v in row.items() if k not in columns and k not in _IMAGE_COLUMNS}


# -- bounding oversized vision images -------------------------------------------------------------


def processor_image_grid(processor: Any) -> tuple[int, int]:
    """Return ``(patch_size, merge_size)`` from ``processor.image_processor`` (default 14, 2)."""
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return 14, 2

    def dim(attr: str, default: int) -> int:
        raw = getattr(ip, attr, None)
        vals = (
            raw.values()
            if isinstance(raw, Mapping)
            else raw
            if isinstance(raw, (list, tuple))
            else (raw,)
        )
        return min(
            (
                int(v)
                for v in vals
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
            ),
            default=default,
        )

    return dim("patch_size", 14), dim("merge_size", 2)


def image_pixel_budget(
    max_length: int, *, patch_size: int = 14, merge_size: int = 2, count: int = 1
) -> tuple[int, int]:
    """Return ``(max_pixels, factor)`` so ``count`` images fit inside ``max_length``."""
    factor = max(1, int(patch_size) * max(1, int(merge_size)))
    reserve = 256 if max_length > 512 else max_length // 4
    tokens = max(16, min(max_length - reserve, int(max_length * 0.75)))
    return max(16, tokens // max(1, int(count))) * factor * factor, factor


def resize_image(
    image: Any,
    *,
    max_pixels: int | None = None,
    image_size: int | tuple[int, int] | None = None,
    factor: int = 1,
    algorithm: str = "lanczos",
) -> Any:
    """Downscale ``image`` (PIL Image or path) preserving aspect ratio; untouched if it fits."""
    if max_pixels is None and image_size is None:
        return image
    from PIL import Image

    is_path = isinstance(image, (str, Path))
    img = Image.open(image) if is_path else image
    try:
        size = getattr(img, "size", None)
        if not (isinstance(size, tuple) and len(size) == 2 and hasattr(img, "resize")):
            return image
        w = int(size[0])
        h = int(size[1])
        limits = [1.0]
        if max_pixels and w * h > max_pixels:
            limits.append(math.sqrt(max_pixels / (w * h)))
        if isinstance(image_size, int) and max(w, h) > image_size:
            limits.append(image_size / max(w, h))
        elif isinstance(image_size, tuple) and (w > image_size[0] or h > image_size[1]):
            limits += [image_size[0] / w, image_size[1] / h]
        scale = min(limits)
        if scale >= 1.0:
            return image
        nw = (
            max(factor, int(w * scale) // factor * factor)
            if w >= factor
            else max(1, int(w * scale))
        )
        nh = (
            max(factor, int(h * scale) // factor * factor)
            if h >= factor
            else max(1, int(h * scale))
        )
        while max_pixels and nw * nh > max_pixels and max(nw, nh) > factor:
            if nw >= nh:
                nw -= factor
            else:
                nh -= factor
        mode = getattr(Image.Resampling, algorithm.upper(), Image.Resampling.LANCZOS)
        rgb = img.convert("RGB") if getattr(img, "mode", None) != "RGB" else img
        return rgb.resize((nw, nh), mode)
    finally:
        if is_path:
            img.close()


def row_image_values(row: Mapping[str, Any]) -> list[Any]:
    """All image objects/refs carried by ``row`` across image columns and chat content parts."""
    found = [
        img
        for k in _IMAGE_COLUMNS
        if row.get(k) is not None
        for img in (row[k] if isinstance(row[k], (list, tuple)) else [row[k]])
    ]
    found += [
        p["image"]
        for k in ("messages", "prompt")
        for t in (row.get(k) if isinstance(row.get(k), list) else ())
        if isinstance(t, Mapping) and isinstance(t.get("content"), list)
        for p in t["content"]
        if isinstance(p, Mapping) and p.get("image") is not None
    ]
    return found


def fit_row_images(
    row: Mapping[str, Any],
    *,
    max_length: int | None,
    processor: Any = None,
    patch_size: int = 14,
    merge_size: int = 2,
    image_size: int | tuple[int, int] | None = None,
    algorithm: str = "lanczos",
) -> Any:
    """Return ``row`` with oversized images downscaled to fit ``max_length``; unchanged if all fit."""
    if not isinstance(row, Mapping) or (max_length is None and image_size is None):
        return row
    found = row_image_values(row)
    if not found:
        return row
    if processor is not None:
        patch_size, merge_size = processor_image_grid(processor)
    max_pixels, factor = (
        image_pixel_budget(
            max_length, patch_size=patch_size, merge_size=merge_size, count=len(found)
        )
        if max_length is not None
        else (None, 1)
    )
    resized = [
        resize_image(
            img, max_pixels=max_pixels, image_size=image_size, factor=factor, algorithm=algorithm
        )
        for img in found
    ]
    if all(a is b for a, b in zip(resized, found, strict=True)):
        return row
    it = iter(resized)
    out = dict(row)
    for k in _IMAGE_COLUMNS:
        if out.get(k) is not None:
            out[k] = [next(it) for _ in out[k]] if isinstance(out[k], (list, tuple)) else next(it)
    for k in ("messages", "prompt"):
        if isinstance(out.get(k), list):
            out[k] = [
                {
                    **t,
                    "content": [
                        {**p, "image": next(it)}
                        if isinstance(p, Mapping) and p.get("image") is not None
                        else p
                        for p in t["content"]
                    ],
                }
                if isinstance(t, Mapping) and isinstance(t.get("content"), list)
                else t
                for t in out[k]
            ]
    return out


# -- finding them ---------------------------------------------------------------------------------


def _check_opens(image: Path | io.BytesIO, what: str, where: str) -> None:
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError:
        raise DataRefusal(
            f"{where} names images, and opening them needs Pillow, which comes with the trl "
            f"extra: {install_command('trl')}"
        ) from None
    try:
        Image.open(image).close()
    except (UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise DataRefusal(f"{what} cannot be opened ({exc}); give a PNG or a JPEG") from None


def _suffix(name: Any) -> str:
    suffix = Path(name).suffix.lower() if isinstance(name, str) else ""
    return suffix if suffix[1:].isalnum() else ""


def _bytes_of(entry: Any) -> bytes | None:
    held = entry.get("bytes") if isinstance(entry, Mapping) else None
    return bytes(held) if isinstance(held, bytes | bytearray) else None


def set_aside(row: dict[str, Any], columns: Collection[str], where: str) -> dict[str, Any]:
    for column in {*_IMAGE_COLUMNS, *columns}:
        value = row.get(column)
        entries = list(value) if isinstance(value, list) else [value]
        for at, data in enumerate(map(_bytes_of, entries)):
            if data is None:
                continue
            if column not in columns:
                row[column] = None
            else:
                _check_opens(io.BytesIO(data), f"{where}'s image {at + 1}", where)
                entries[at] = {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "suffix": _suffix(entries[at].get("path")),
                }
                row[column] = entries if isinstance(value, list) else entries[0]
    return row


def _found(entry: Any, base: Path | None, what: str, where: str) -> tuple[Any, str]:
    if isinstance(entry, Mapping) and entry.keys() == {"sha256", "suffix"}:
        return entry, entry["sha256"]
    if isinstance(entry, Mapping) and entry.get("bytes") is None and entry.get("path"):
        entry = entry["path"]
    if not isinstance(entry, str) or not entry:
        raise DataRefusal(
            f"{what} is neither a file's path nor an image's bytes (it holds "
            f"{type(entry).__name__}); give the file's path, or leave the column out with --columns"
        )
    file = Path(entry).expanduser()
    if not file.is_absolute() and base is None:
        raise DataRefusal(
            f"{what}, {entry}, must be an absolute path: a Hub dataset has no folder here"
        )
    file = Path(base or "", file).resolve()
    try:
        sha = sha256_file(file)
    except OSError as exc:
        raise DataRefusal(
            f"{what}, {entry}, cannot be read at {file}: {exc.strerror or exc}. Give its path from "
            "the data file's folder, or an absolute one"
        ) from None
    _check_opens(file, f"{what}, {file},", where)
    return str(file), sha


def row_images(row: Mapping[str, Any], base: Path | None, where: str) -> list[tuple[Any, str]]:
    one, many = (row.get(name) or None for name in _IMAGE_COLUMNS)
    if one and many:
        raise DataRefusal(
            f"{where} has an image and an images column; give all its images in images"
        )
    if many is not None and not isinstance(many, list):
        raise DataRefusal(f"{where}'s images is not a list; one image goes in a column named image")
    entries = many or ([one] if one else [])
    return [_found(e, base, f"{where}'s image {at}", where) for at, e in enumerate(entries, 1)]


# -- the turns that show them ---------------------------------------------------------------------


def _places(turns: Sequence[Any], count: int, where: str) -> int:
    places = 0
    opened = False
    for turn in turns:
        role = turn.get("role") if isinstance(turn, dict) else None
        if role not in _ROLES:
            raise DataRefusal(
                f"{where} has a turn whose role, {role!r}, is not one of {', '.join(_ROLES)}"
            )
        content = turn.get("content")
        if isinstance(content, str) and role == "user" and not opened:
            places += count
            opened = True
        if not isinstance(content, list) or role == "tool":
            continue
        shown = [p for p in content if isinstance(p, dict) and p.get("type") == "image"]
        if any("image" in part for part in shown):
            raise DataRefusal(
                f"{where} gives an image inside a turn; put its path in the row's images list and "
                'leave {"type": "image"} in its place'
            )
        places += len(shown)
    return places


def check_places(row: Mapping[str, Any], shape: str, count: int, where: str) -> None:
    if shape not in ("messages", "prompt-completion"):
        return
    if row.get("tools"):
        raise DataRefusal(
            f"{where} has tools and images, and training shows a model only one; leave one out"
        )
    field = "messages" if shape == "messages" else "prompt"
    if isinstance(row.get("completion"), list) and _places(row["completion"], 0, where):
        raise DataRefusal(f"{where}'s completion shows an image; put it in the prompt")
    if isinstance(row[field], list):
        places = _places(row[field], count, where)
        if places != count:
            raise DataRefusal(
                f"{where} has {count} image{'s' * (count != 1)} and its turns have room for "
                f"{places}: they go before the first user turn's text, or one into each "
                '{"type": "image"} of a turn'
            )


def marked(rows: Sequence[Mapping[str, Any]], digests: Sequence[Sequence[str]], path: Path) -> bool:
    marks = {
        number: _MARK.search(str(row["text"]))
        for number, (row, shas) in enumerate(zip(rows, digests, strict=True), start=1)
        if shas
    }
    some = next((number for number, mark in marks.items() if mark), None)
    none = next((number for number, mark in marks.items() if not mark), None)
    if some and none:
        raise DataRefusal(
            f"{path}: row {some}'s text marks where its images go ({marks[some][0]}) and row "
            f"{none}'s does not; mark every row's images in its text, or none"
        )
    return some is not None


def shown_first(row: dict[str, Any], count: int) -> dict[str, Any]:
    return {
        "prompt": [{"role": "user", "content": [{"type": "image"}] * count}],
        "completion": [{"role": "assistant", "content": row["text"]}],
        **{k: v for k, v in row.items() if k != "text"},
    }


# -- a written split ------------------------------------------------------------------------------


def _write_once(file: Path, write: Callable[[Path], Any]) -> None:
    if file.is_file():
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    staged = file.with_name(f".{file.name}.{os.getpid()}")
    try:
        write(staged)
        os.replace(staged, file)
    finally:
        staged.unlink(missing_ok=True)


def _file_name(image: Any, sha: str) -> str:
    return sha + (image["suffix"] if isinstance(image, Mapping) else _suffix(image))


def copied(rows: Validated, index: int, folder: Path) -> dict[str, Any]:
    row = rows.rows[index]
    if not row.get("images"):
        return row
    files = []
    for image, sha in zip(row["images"], rows.digests[index], strict=True):
        target = folder / _file_name(image, sha)
        files.append(str(target))
        if not isinstance(image, Mapping):
            _write_once(target, functools.partial(shutil.copyfile, image))
    return {**row, "images": files}


def copy_from_tables(
    rows: Validated,
    indices: Iterable[int],
    folder: Path,
    read: Callable[[Any], Iterable[Mapping[str, Any]]],
) -> None:
    wanted: dict[str, set[Path]] = {}
    for index in indices:
        for image in rows.rows[index].get("images") or ():
            if isinstance(image, Mapping):
                file = folder / _file_name(image, image["sha256"])
                if not file.is_file():
                    wanted.setdefault(image["sha256"], set()).add(file)
    for table, columns in rows.tables:
        if not wanted:
            return
        for row in read(table):
            for column in columns:
                value = row.get(column)
                for entry in value if isinstance(value, list) else [value]:
                    data = _bytes_of(entry)
                    if data is None:
                        continue
                    for file in wanted.pop(hashlib.sha256(data).hexdigest(), ()):
                        _write_once(file, functools.partial(Path.write_bytes, data=data))
            if not wanted:
                return
    if wanted:
        raise DataRefusal(
            f"{rows.path}: changed while its split was being written ({len(wanted)} images are "
            "gone), so none was written; run it again"
        )

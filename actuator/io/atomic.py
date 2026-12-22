"""Canonical pure-stdlib atomic file writes and strict JSONL line iteration."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

__all__ = [
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_jsonl",
    "atomic_write_text",
    "iter_jsonl_lines",
    "iter_jsonl_lines_numbered",
    "iter_jsonl_text",
    "iter_jsonl_text_numbered",
]


def _chmod_if_supported(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        if os.name != "nt":
            raise


def atomic_write_bytes(
    path: str | Path,
    data: bytes | bytearray | memoryview,
    *,
    mode: int | None = None,
    dir_mode: int | None = None,
) -> Path:
    """Write ``data`` to ``path`` atomically via a same-directory temp file, fsync, and replace.

    Defaults to ``0o600`` permissions via :func:`tempfile.mkstemp`; pass ``mode`` explicitly
    (e.g. ``0o644``) when broader read permissions are required.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if dir_mode is not None:
        _chmod_if_supported(target.parent, dir_mode)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    fd_owned = True
    try:
        with os.fdopen(fd, "wb") as handle:
            fd_owned = False
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            _chmod_if_supported(tmp_path, mode)
        os.replace(str(tmp_path), str(target))
    except BaseException:
        if fd_owned:
            os.close(fd)
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    mode: int | None = None,
    encoding: str = "utf-8",
    dir_mode: int | None = None,
) -> Path:
    """Atomically write UTF-8 (or specified encoding) text to ``path``."""
    return atomic_write_bytes(path, text.encode(encoding), mode=mode, dir_mode=dir_mode)


def _encode_json_bytes(
    obj: Any,
    *,
    indent: int | None,
    sort_keys: bool,
    ensure_ascii: bool,
    separators: tuple[str, str] | None = None,
    trailing_newline: bool = True,
) -> bytes:
    suffix = "\n" if trailing_newline else ""
    serialized = json.dumps(
        obj, indent=indent, sort_keys=sort_keys, ensure_ascii=ensure_ascii, separators=separators
    )
    try:
        return (serialized + suffix).encode("utf-8")
    except UnicodeEncodeError:
        escaped = json.dumps(
            obj, indent=indent, sort_keys=sort_keys, ensure_ascii=True, separators=separators
        )
        return (escaped + suffix).encode("ascii")


def atomic_write_json(
    path: str | Path,
    obj: Any,
    *,
    indent: int | None = 2,
    mode: int | None = None,
    sort_keys: bool = False,
    ensure_ascii: bool = False,
    trailing_newline: bool = True,
    dir_mode: int | None = None,
) -> Path:
    """Atomically serialize ``obj`` as JSON and write it to ``path``."""
    payload = _encode_json_bytes(
        obj,
        indent=indent,
        sort_keys=sort_keys,
        ensure_ascii=ensure_ascii,
        trailing_newline=trailing_newline,
    )
    return atomic_write_bytes(path, payload, mode=mode, dir_mode=dir_mode)


def atomic_write_jsonl(
    path: str | Path,
    rows: Iterable[Any],
    *,
    mode: int | None = None,
    sort_keys: bool = False,
    ensure_ascii: bool = False,
    dir_mode: int | None = None,
) -> Path:
    """Atomically serialize ``rows`` as newline-delimited JSON records."""
    chunks = [
        _encode_json_bytes(
            row,
            indent=None,
            sort_keys=sort_keys,
            ensure_ascii=ensure_ascii,
            separators=(",", ":"),
            trailing_newline=True,
        )
        for row in rows
    ]
    return atomic_write_bytes(path, b"".join(chunks), mode=mode, dir_mode=dir_mode)


def iter_jsonl_text(text: str) -> Iterator[str]:
    """Yield non-blank JSONL lines from ``text``, splitting strictly on ``"\\n"`` (never ``splitlines``)."""
    for raw in text.split("\n"):
        line = raw[:-1] if raw.endswith("\r") else raw
        if line.strip():
            yield line


def iter_jsonl_text_numbered(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(1-based line_no, line)`` from ``text``, splitting strictly on ``"\\n"``."""
    for line_no, raw in enumerate(text.split("\n"), start=1):
        line = raw[:-1] if raw.endswith("\r") else raw
        if line.strip():
            yield line_no, line


def iter_jsonl_lines_numbered(
    path: str | Path, *, encoding: str = "utf-8"
) -> Iterator[tuple[int, str]]:
    """Stream ``(1-based line_no, line)`` from a JSONL file, splitting strictly on ``b"\\n"``.

    Preserves embedded Unicode separators (U+2028, U+2029, U+0085) inside JSON strings.
    """
    with Path(path).open("rb") as stream:
        for line_no, raw_bytes in enumerate(stream, start=1):
            if raw_bytes.endswith(b"\n"):
                raw_bytes = raw_bytes[:-1]
            if raw_bytes.endswith(b"\r"):
                raw_bytes = raw_bytes[:-1]
            line = raw_bytes.decode(encoding)
            if line.strip():
                yield line_no, line


def iter_jsonl_lines(path: str | Path, *, encoding: str = "utf-8") -> Iterator[str]:
    """Stream non-blank JSONL lines from ``path``, splitting strictly on ``b"\\n"``."""
    for _line_no, line in iter_jsonl_lines_numbered(path, encoding=encoding):
        yield line

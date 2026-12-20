"""Strict JSON Lines (JSONL) line splitting.

JSON strings may legally contain unescaped Unicode line-separator characters
(U+2028 LINE SEPARATOR, U+2029 PARAGRAPH SEPARATOR, U+0085 NEXT LINE, etc.).
Python's :meth:`str.splitlines` splits on all of them, silently breaking valid
JSONL records in half. Always split JSONL payloads strictly on ``"\\n"``.

Pure stdlib; zero third-party or PyTorch imports.
"""

from __future__ import annotations

from collections.abc import Iterator

__all__ = ["iter_jsonl_lines", "iter_jsonl_lines_numbered"]


def iter_jsonl_lines(text: str) -> Iterator[str]:
    """Yield non-blank JSONL lines from ``text``, splitting strictly on ``"\\n"``.

    Strips a single trailing ``"\\r"`` (CRLF files) and skips blank/whitespace-only
    lines while preserving embedded Unicode line separators (``\\u2028``, ``\\u2029``,
    ``\\u0085``) inside JSON string values.
    """
    for raw in text.split("\n"):
        line = raw[:-1] if raw.endswith("\r") else raw
        if line.strip():
            yield line


def iter_jsonl_lines_numbered(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(1-based line_no, line)`` for non-blank JSONL lines, splitting strictly on ``"\\n"``.

    Preserves exact 1-based file line numbers (counting blank lines) for error reporting,
    strips a single trailing ``"\\r"``, and preserves embedded Unicode line separators inside
    JSON string values.
    """
    for line_no, raw in enumerate(text.split("\n"), start=1):
        line = raw[:-1] if raw.endswith("\r") else raw
        if line.strip():
            yield line_no, line

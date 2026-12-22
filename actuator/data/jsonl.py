"""Strict JSON Lines (JSONL) line splitting (pure stdlib; delegates to ``actuator.io.atomic``)."""

from __future__ import annotations

from collections.abc import Iterator

from actuator.io.atomic import iter_jsonl_text, iter_jsonl_text_numbered

__all__ = ["iter_jsonl_lines", "iter_jsonl_lines_numbered"]


def iter_jsonl_lines(text: str) -> Iterator[str]:
    """Yield non-blank JSONL lines from ``text``, splitting strictly on ``"\\n"``."""
    return iter_jsonl_text(text)


def iter_jsonl_lines_numbered(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(1-based line_no, line)`` for non-blank JSONL lines, splitting strictly on ``"\\n"``."""
    return iter_jsonl_text_numbered(text)

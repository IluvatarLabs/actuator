"""Canonical pure-stdlib reasoning-block parsing and stripping across model families."""

from __future__ import annotations

import re

__all__ = [
    "THINK_CLOSE_MARKERS",
    "THINK_OPEN_MARKERS",
    "has_unclosed_thinking",
    "prompt_opens_reasoning",
    "split_thinking",
    "strip_thinking",
]

THINK_OPEN_MARKERS: tuple[str, ...] = (
    "<think>",
    "<thought>",
    "<|channel>thought",
    "<|content_thinking|>",
    "[THINK]",
    "<|channel|>analysis<|message|>",
)
THINK_CLOSE_MARKERS: tuple[str, ...] = (
    "</think>",
    "</thought>",
    "<channel|>",
    "<|end_message|>",
    "[/THINK]",
    "<|channel|>final<|message|>",
)

_TAG_PAIRS: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "<think>",
        re.compile(r"<think(?:\s[^>]*)?>", re.IGNORECASE),
        re.compile(r"</think\s*>", re.IGNORECASE),
    ),
    (
        "<thought>",
        re.compile(r"<thought(?:\s[^>]*)?>", re.IGNORECASE),
        re.compile(r"</thought\s*>", re.IGNORECASE),
    ),
    (
        "<|channel>thought",
        re.compile(r"<\|channel>thought", re.IGNORECASE),
        re.compile(r"<channel\|>", re.IGNORECASE),
    ),
    (
        "<|content_thinking|>",
        re.compile(r"<\|content_thinking\|>", re.IGNORECASE),
        re.compile(r"<\|end_message\|>", re.IGNORECASE),
    ),
    ("[THINK]", re.compile(r"\[THINK\]"), re.compile(r"\[/THINK\]")),
    (
        "<|channel|>analysis<|message|>",
        re.compile(r"<\|channel\|>analysis<\|message\|>"),
        re.compile(r"<\|channel\|>final<\|message\|>"),
    ),
)
_OPEN_KEY_TO_CLOSE: dict[str, re.Pattern[str]] = {k: close_re for k, _, close_re in _TAG_PAIRS}
_ORPHAN_CLOSE_RE = re.compile(
    r"</think\s*>|</thought\s*>|<channel\|>|\[/THINK\]|<\|channel\|>final<\|message\|>",
    re.IGNORECASE,
)


def prompt_opens_reasoning(prompt_text: str | None) -> str | None:
    """Return the canonical open marker if ``prompt_text`` ends inside a reasoning block."""
    if not prompt_text:
        return None
    lowered = prompt_text.rstrip().lower()
    for open_tag in THINK_OPEN_MARKERS:
        if lowered.endswith(open_tag.lower()):
            return open_tag
    return None


def _next_open_match(text: str, start: int) -> tuple[re.Match[str], re.Pattern[str]] | None:
    best_match: re.Match[str] | None = None
    best_close: re.Pattern[str] | None = None
    for _key, open_re, close_re in _TAG_PAIRS:
        match = open_re.search(text, start)
        if match is not None and (best_match is None or match.start() < best_match.start()):
            best_match = match
            best_close = close_re
    return None if (best_match is None or best_close is None) else (best_match, best_close)


def split_thinking(text: str | None, *, prompt_opened: str | None = None) -> tuple[str, str, bool]:
    """Split ``text`` into ``(thinking, answer, has_unclosed_think)``."""
    raw = "" if text is None else str(text)
    if not raw:
        return "", "", bool(prompt_opened)

    thinking_parts: list[str] = []
    answer_parts: list[str] = []
    cursor = 0
    unclosed = False

    if prompt_opened:
        close_re = _OPEN_KEY_TO_CLOSE.get(prompt_opened, _TAG_PAIRS[0][2])
        close_match = close_re.search(raw, cursor)
        if close_match is None:
            return raw.strip(), "", True
        chunk = raw[cursor : close_match.start()].strip()
        if chunk:
            thinking_parts.append(chunk)
        cursor = close_match.end()

    while cursor < len(raw):
        found = _next_open_match(raw, cursor)
        open_pos = found[0].start() if found is not None else len(raw)

        if not thinking_parts and not prompt_opened:
            orphan = _ORPHAN_CLOSE_RE.search(raw, cursor, open_pos)
            if orphan is not None:
                chunk = raw[cursor : orphan.start()].strip()
                if chunk:
                    thinking_parts.append(chunk)
                cursor = orphan.end()
                continue

        if found is None:
            answer_parts.append(raw[cursor:])
            break

        open_match, close_re = found
        if open_match.start() > cursor:
            answer_parts.append(raw[cursor : open_match.start()])

        close_match = close_re.search(raw, open_match.end())
        if close_match is None:
            tail = raw[open_match.end() :].strip()
            if tail:
                thinking_parts.append(tail)
            unclosed = True
            break

        chunk = raw[open_match.end() : close_match.start()].strip()
        if chunk:
            thinking_parts.append(chunk)
        cursor = close_match.end()

    return "\n\n".join(thinking_parts), "".join(answer_parts).strip(), unclosed


def strip_thinking(text: str | None, *, prompt_opened: str | None = None) -> str:
    """Return the visible answer portion of ``text`` with reasoning blocks stripped."""
    _, answer, _ = split_thinking(text, prompt_opened=prompt_opened)
    return answer


def has_unclosed_thinking(text: str | None, *, prompt_opened: str | None = None) -> bool:
    """Return True iff ``text`` contains an unclosed reasoning block."""
    _, _, unclosed = split_thinking(text, prompt_opened=prompt_opened)
    return unclosed

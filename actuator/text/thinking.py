"""Split a reasoning model's thinking trace from its final answer."""

from __future__ import annotations

import re

_PAIRS = (
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<|channel>thought", "<channel|>"),
    ("<|content_thinking|>", "<|end_message|>"),
    ("[THINK]", "[/THINK]"),
    ("<|channel|>analysis<|message|>", "<|channel|>final<|message|>"),
)
THINK_OPEN_MARKERS: tuple[str, ...] = tuple(o for o, _ in _PAIRS)
THINK_CLOSE_MARKERS: tuple[str, ...] = tuple(c for _, c in _PAIRS)


def _pattern(marker: str) -> str:
    if re.fullmatch(r"</?\w+>", marker):
        inside = r"\s*" if marker.startswith("</") else r"(?:\s[^>]*)?"
        return f"(?i:{marker[:-1]}{inside}>)"
    return re.escape(marker)


_OPENINGS = re.compile("|".join(f"({_pattern(m)})" for m in THINK_OPEN_MARKERS))
_CLOSINGS = [re.compile(_pattern(m)) for m in THINK_CLOSE_MARKERS]
_LONE_CLOSING = re.compile(
    "|".join(_pattern(m) for m in THINK_CLOSE_MARKERS if m != "<|end_message|>")
)


def prompt_opens_reasoning(prompt_text: str | None) -> str | None:
    end = (prompt_text or "").rstrip().lower()
    return next((m for m in THINK_OPEN_MARKERS if end.endswith(m.lower())), None)


def split_thinking(text: str | None, *, prompt_opened: str | None = None) -> tuple[str, str, bool]:
    raw = "" if text is None else str(text)
    thinking: list[str] = []
    answer: list[str] = []
    at = 0
    closing = (
        _CLOSINGS[
            THINK_OPEN_MARKERS.index(prompt_opened) if prompt_opened in THINK_OPEN_MARKERS else 0
        ]
        if prompt_opened
        else None
    )
    while True:
        if closing is not None:
            closed = closing.search(raw, at)
            thinking.append(raw[at : closed.start() if closed else None].strip())
            if closed is None:
                break
            at = closed.end()
        opened = _OPENINGS.search(raw, at)
        end = opened.start() if opened else len(raw)
        closing = None
        if not any(thinking) and not prompt_opened:
            lone = _LONE_CLOSING.search(raw, at, end)
            if lone is not None:
                thinking.append(raw[at : lone.start()].strip())
                at = lone.end()
                continue
        answer.append(raw[at:end])
        if opened is None:
            break
        closing = _CLOSINGS[(opened.lastindex or 1) - 1]
        at = opened.end()
    return "\n\n".join(filter(None, thinking)), "".join(answer).strip(), closing is not None


def strip_thinking(text: str | None, *, prompt_opened: str | None = None) -> str:
    return split_thinking(text, prompt_opened=prompt_opened)[1]


def has_unclosed_thinking(text: str | None, *, prompt_opened: str | None = None) -> bool:
    return split_thinking(text, prompt_opened=prompt_opened)[2]

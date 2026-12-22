"""Canonical pure-stdlib text parsing primitives."""

from __future__ import annotations

from actuator.text.thinking import (
    THINK_CLOSE_MARKERS,
    THINK_OPEN_MARKERS,
    has_unclosed_thinking,
    prompt_opens_reasoning,
    split_thinking,
    strip_thinking,
)

__all__ = [
    "THINK_CLOSE_MARKERS",
    "THINK_OPEN_MARKERS",
    "has_unclosed_thinking",
    "prompt_opens_reasoning",
    "split_thinking",
    "strip_thinking",
]

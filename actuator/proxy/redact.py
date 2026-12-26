"""Pre-write redaction of captured traces: every secret and PII class in ``net.redact``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from actuator.net import redact as _net
from actuator.net.redact import RedactionStats


def _scrub(redactor: Callable[..., Any], value: Any, stats: RedactionStats | None) -> Any:
    cleaned, counts = redactor(value, redact_secrets=True, redact_pii=True)
    if stats is not None and counts:
        stats.merge_counts(counts)
    return cleaned


def redact_text(text: str, stats: RedactionStats | None = None) -> str:
    return _scrub(_net.redact_text, text, stats)


def redact_url(url: str, stats: RedactionStats | None = None) -> str:
    return _scrub(_net.redact_url, url, stats)


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return _scrub(_net.redact_headers, headers, None)


def redact_object(value: Any, stats: RedactionStats | None = None) -> Any:
    return _scrub(_net.redact_mapping, value, stats)

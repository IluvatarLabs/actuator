"""Pre-write secret and PII redaction for captured agent traces.

Thin pure-stdlib compatibility facade over :mod:`actuator.net.redact`, redacting all
secret classes and all customer PII classes before anything is persisted or exported.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from actuator.net import redact as _net_redact
from actuator.net.redact import (
    SENSITIVE_HEADERS,
    SENSITIVE_QUERY_KEYS,
    RedactionStats,
)

__all__ = [
    "SENSITIVE_HEADERS",
    "SENSITIVE_QUERY_KEYS",
    "RedactionStats",
    "redact_headers",
    "redact_object",
    "redact_text",
    "redact_url",
]


def redact_text(text: str, stats: RedactionStats | None = None) -> str:
    """Scrub recognized secrets and PII from ``text`` before persistence."""
    cleaned, counts = _net_redact.redact_text(text, redact_secrets=True, redact_pii=True)
    if stats is not None and counts:
        stats.merge_counts(counts)
    return cleaned


def redact_url(url: str, stats: RedactionStats | None = None) -> str:
    """Strip userinfo, sensitive query parameters, secrets, and PII from a URL."""
    cleaned, counts = _net_redact.redact_url(url, redact_secrets=True, redact_pii=True)
    if stats is not None and counts:
        stats.merge_counts(counts)
    return cleaned


def redact_headers(
    headers: Mapping[str, str],
    stats: RedactionStats | None = None,
) -> dict[str, str]:
    """Return a copy of HTTP headers with sensitive auth/cookie headers removed and values scrubbed."""
    clean, counts = _net_redact.redact_headers(headers, redact_secrets=True, redact_pii=True)
    if stats is not None and counts:
        stats.merge_counts(counts)
    return clean


def redact_object(value: Any, stats: RedactionStats | None = None) -> Any:
    """Recursively scrub secrets and PII from nested JSON-compatible structures."""
    cleaned, counts = _net_redact.redact_mapping(value, redact_secrets=True, redact_pii=True)
    if stats is not None and counts:
        stats.merge_counts(counts)
    return cleaned

"""Pre-write secret and credential redaction for captured agent traces.

Pure stdlib so every proxy, trace importer, and offline trace-repair module can
scrub credentials unconditionally before anything is persisted or exported.
"""

from __future__ import annotations

import re
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "SENSITIVE_HEADERS",
    "SENSITIVE_QUERY_KEYS",
    "RedactionStats",
    "redact_headers",
    "redact_object",
    "redact_text",
    "redact_url",
]

SENSITIVE_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "x-goog-api-key",
        "api-key",
        "cookie",
        "set-cookie",
        "x-auth-token",
        "x-actuator-token",
    }
)

SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "key",
        "api_key",
        "apikey",
        "access_token",
        "token",
        "auth",
        "signature",
        "sig",
        "x-api-key",
        "x-goog-api-key",
    }
)

# Ordered from most specific to most general so tokens are tagged accurately.
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "pem_private_key",
        re.compile(
            r"-----BEGIN [0-9A-Z ]*PRIVATE KEY-----[\s\S]+?-----END [0-9A-Z ]*PRIVATE KEY-----"
        ),
    ),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{12,}\b")),
    ("actuator_proxy_token", re.compile(r"\bsk-act-[A-Za-z0-9_\-.]{12,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{25,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b")),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
    ),
    ("bearer_token", re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._\-~+/=]{12,}")),
    ("url_credentials", re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)([^/\s:@]+):([^/\s@]+)@")),
    (
        "query_secret",
        re.compile(
            r"(?i)([?&](?:key|api_key|apikey|access_token|token|auth|x-api-key|x-goog-api-key)=)([^&\s#\"']+)"
        ),
    ),
)

_SENSITIVE_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "proxy_authorization",
        "access_token",
        "refresh_token",
        "secret",
        "client_secret",
        "private_key",
        "password",
        "passwd",
        "cookie",
        "set_cookie",
        "x_api_key",
        "x_goog_api_key",
    }
)


@dataclass
class RedactionStats:
    """Cumulative count of redacted secrets without storing raw secret values."""

    total: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)

    def add(self, kind: str, count: int = 1) -> None:
        if count <= 0:
            return
        self.total += count
        self.by_kind[kind] = self.by_kind.get(kind, 0) + count

    def merge(self, other: RedactionStats) -> None:
        for kind, count in other.by_kind.items():
            self.add(kind, count)

    def to_dict(self) -> dict[str, Any]:
        return {"total": self.total, "by_kind": dict(sorted(self.by_kind.items()))}


def redact_text(text: str, stats: RedactionStats | None = None) -> str:
    """Scrub recognized secrets and credentials from ``text`` before persistence."""
    if not text:
        return text
    out = text
    for kind, pattern in _SECRET_PATTERNS:
        if kind == "bearer_token":
            def _sub_bearer(match: re.Match[str], _kind: str = kind) -> str:
                if stats is not None:
                    stats.add(_kind)
                return f"{match.group(1)}[REDACTED:{_kind}]"

            out = pattern.sub(_sub_bearer, out)
        elif kind == "url_credentials":
            def _sub_url_creds(match: re.Match[str], _kind: str = kind) -> str:
                if stats is not None:
                    stats.add(_kind)
                return f"{match.group(1)}[REDACTED:{_kind}]@"

            out = pattern.sub(_sub_url_creds, out)
        elif kind == "query_secret":
            def _sub_query(match: re.Match[str], _kind: str = kind) -> str:
                if stats is not None:
                    stats.add(_kind)
                return f"{match.group(1)}[REDACTED:{_kind}]"

            out = pattern.sub(_sub_query, out)
        else:
            def _sub_plain(match: re.Match[str], _kind: str = kind) -> str:
                if stats is not None:
                    stats.add(_kind)
                return f"[REDACTED:{_kind}]"

            out = pattern.sub(_sub_plain, out)
    return out


def redact_url(url: str, stats: RedactionStats | None = None) -> str:
    """Strip userinfo and sensitive query parameters (such as ``?key=``) from a URL."""
    if not url:
        return url
    parsed = urllib.parse.urlsplit(url)
    netloc = parsed.netloc
    if "@" in netloc:
        _, hostport = netloc.rsplit("@", 1)
        netloc = hostport
        if stats is not None:
            stats.add("url_credentials")
    query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    clean_pairs: list[tuple[str, str]] = []
    for k, v in query_pairs:
        if k.strip().lower() in SENSITIVE_QUERY_KEYS:
            if stats is not None:
                stats.add("query_secret")
            continue
        clean_pairs.append((k, redact_text(v, stats)))
    clean_query = urllib.parse.urlencode(clean_pairs)
    rebuilt = urllib.parse.urlunsplit(
        (parsed.scheme, netloc, parsed.path, clean_query, parsed.fragment)
    )
    return redact_text(rebuilt, stats)


def redact_headers(
    headers: Mapping[str, str],
    stats: RedactionStats | None = None,
) -> dict[str, str]:
    """Return a copy of HTTP headers with sensitive auth/cookie headers removed."""
    clean: dict[str, str] = {}
    for raw_k, raw_v in headers.items():
        key = str(raw_k)
        if key.strip().lower() in SENSITIVE_HEADERS:
            if stats is not None:
                stats.add("sensitive_header")
            continue
        clean[key] = redact_text(str(raw_v), stats)
    return clean


def redact_object(value: Any, stats: RedactionStats | None = None) -> Any:
    """Recursively scrub secrets from nested JSON-compatible structures."""
    if isinstance(value, str):
        return redact_text(value, stats)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for raw_k, raw_v in value.items():
            key = str(raw_k)
            norm = key.strip().lower().replace("-", "_")
            if norm in _SENSITIVE_FIELD_NAMES and raw_v not in (None, ""):
                if stats is not None:
                    stats.add("sensitive_field")
                out[key] = "[REDACTED:sensitive_field]"
            else:
                out[key] = redact_object(raw_v, stats)
        return out
    if isinstance(value, list):
        return [redact_object(item, stats) for item in value]
    if isinstance(value, tuple):
        return [redact_object(item, stats) for item in value]
    return value

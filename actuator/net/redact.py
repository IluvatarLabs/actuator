"""Unified pure-stdlib secret and PII redaction across traces, providers, and storage."""

from __future__ import annotations

import re
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "PII_CATEGORIES",
    "SECRET_CATEGORIES",
    "SENSITIVE_FIELD_NAMES",
    "SENSITIVE_HEADERS",
    "SENSITIVE_QUERY_KEYS",
    "RedactionStats",
    "mask_pii_and_secrets",
    "redact_headers",
    "redact_mapping",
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
        "x-sitrep-token",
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
        "secret",
        "password",
        "passwd",
        "signature",
        "sig",
        "x-api-key",
        "x-goog-api-key",
    }
)
SENSITIVE_FIELD_NAMES: frozenset[str] = frozenset(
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
        "x_auth_token",
        "x_actuator_token",
        "x_sitrep_token",
    }
)
SECRET_CATEGORIES: frozenset[str] = frozenset(
    {
        "private_key",
        "api_secret",
        "github_token",
        "aws_access_key",
        "google_api_key",
        "jwt",
        "url_credentials",
        "query_secret",
        "bearer_token",
        "extra_secret",
        "sensitive_header",
        "sensitive_field",
    }
)
PII_CATEGORIES: frozenset[str] = frozenset({"email", "ssn", "credit_card", "phone", "home_path"})

_PLAIN_SECRET_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN [0-9A-Za-z ]*PRIVATE KEY-----[\s\S]+?-----END [0-9A-Za-z ]*PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "github_token",
        re.compile(
            r"\b(?:github_pat_[A-Za-z0-9_]{20,}|(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,})\b"
        ),
        "[REDACTED_GITHUB_TOKEN]",
    ),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{25,}\b"), "[REDACTED_GOOGLE_KEY]"),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
        "[REDACTED_JWT]",
    ),
    (
        "api_secret",
        re.compile(
            r"\b(?:sk-ant-[A-Za-z0-9_\-]{12,}|sk-act-[A-Za-z0-9_\-.]{12,}"
            r"|sk-(?:proj-|svcacct-|admin-|or-v1-|live-|test-)?[A-Za-z0-9_\-]{16,}"
            r"|hf_[A-Za-z0-9]{16,}|xox[baprs]-[0-9A-Za-z\-]{10,})\b"
        ),
        "[REDACTED_SECRET]",
    ),
)

_PREFIX_SECRET_RULES: tuple[tuple[str, re.Pattern[str], str, str], ...] = (
    (
        "url_credentials",
        re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)(?!\[REDACTED)([^/\s:@]+):([^/\s@]+)@"),
        "[REDACTED_URL_CREDS]",
        "@",
    ),
    (
        "query_secret",
        re.compile(
            r"(?i)([?&](?:key|api_key|apikey|access_token|token|auth|secret|password|passwd"
            r"|signature|sig|x-api-key|x-goog-api-key)=)(?!\[REDACTED)([^&\s#\"'<>]+)"
        ),
        "[REDACTED_QUERY_SECRET]",
        "",
    ),
    (
        "bearer_token",
        re.compile(
            r"(?i)\b(Authorization\s*:\s*(?:Bearer|Basic)\s+)(?!\[REDACTED)[A-Za-z0-9._\-~+/=]{6,}"
        ),
        "[REDACTED_TOKEN]",
        "",
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\b(Bearer\s+)(?!\[REDACTED)[A-Za-z0-9._\-~+/=]{12,}"),
        "[REDACTED_TOKEN]",
        "",
    ),
    (
        "bearer_token",
        re.compile(
            r"\b(Basic\s+)(?!\[REDACTED)(?=[A-Za-z0-9+/]*[0-9+/=]|.[A-Za-z0-9+/]*[A-Z])[A-Za-z0-9+/]{8,}={0,2}(?![A-Za-z0-9+/=])"
        ),
        "[REDACTED_TOKEN]",
        "",
    ),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_CREDIT_CARD_RE = re.compile(r"\b\d(?:[ \-]?\d){12,18}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]\d{3}[\s.\-]\d{4}(?!\w)"
)
_HOME_PATH_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9_])/[U]sers/[^/\s\"'`,;:\]\)]+"),
    re.compile(r"(?<![A-Za-z0-9_])/[h]ome/[^/\s\"'`,;:\]\)]+"),
    re.compile(r"[A-Za-z]:(?:\\{1,2}|/)[U]sers(?:\\{1,2}|/)[^\\/\s\"'`,;:\]\)]+"),
)


@dataclass
class RedactionStats:
    """Cumulative counts of redacted categories without retaining raw secret values."""

    total: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)

    def add(self, kind: str, count: int = 1) -> None:
        if count > 0:
            self.total += count
            self.by_kind[kind] = self.by_kind.get(kind, 0) + count

    def merge_counts(self, counts: Mapping[str, int]) -> None:
        for kind, count in counts.items():
            self.add(kind, count)

    def merge(self, other: RedactionStats) -> None:
        self.merge_counts(other.by_kind)

    def to_dict(self) -> dict[str, Any]:
        return {"total": self.total, "by_kind": dict(sorted(self.by_kind.items()))}


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(digits[::-1]):
        d = int(ch)
        total += (d * 2 - 9 if d > 4 else d * 2) if idx % 2 == 1 else d
    return total % 10 == 0


def _merge_counts(target: dict[str, int], delta: Mapping[str, int]) -> None:
    for kind, count in delta.items():
        if count > 0:
            target[kind] = target.get(kind, 0) + count


def _redact_secrets(text: str, counts: dict[str, int], extra_secrets: Sequence[str]) -> str:
    out = text
    for secret in sorted({s for s in extra_secrets if s and len(s) >= 8}, key=len, reverse=True):
        hits = out.count(secret)
        if hits:
            out = out.replace(secret, "[REDACTED_SECRET]")
            counts["extra_secret"] = counts.get("extra_secret", 0) + hits
    for kind, pattern, repl in _PLAIN_SECRET_RULES:
        out, n = pattern.subn(repl, out)
        if n:
            counts[kind] = counts.get(kind, 0) + n
    for kind, pattern, repl, suffix in _PREFIX_SECRET_RULES:

        def _sub(match: re.Match[str], _k: str = kind, _r: str = repl, _s: str = suffix) -> str:
            counts[_k] = counts.get(_k, 0) + 1
            return f"{match.group(1)}{_r}{_s}"

        out = pattern.sub(_sub, out)
    return out


def _redact_pii(text: str, counts: dict[str, int], home_replacement: str) -> str:
    out = text
    for kind, pattern, repl in (
        ("email", _EMAIL_RE, "[REDACTED_EMAIL]"),
        ("ssn", _SSN_RE, "[REDACTED_SSN]"),
    ):
        out, n = pattern.subn(repl, out)
        if n:
            counts[kind] = counts.get(kind, 0) + n

    def _cc_sub(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _passes_luhn(re.sub(r"\D", "", raw)):
            counts["credit_card"] = counts.get("credit_card", 0) + 1
            return "[REDACTED_CARD]"
        return raw

    out = _CREDIT_CARD_RE.sub(_cc_sub, out)
    out, phone_n = _PHONE_RE.subn("[REDACTED_PHONE]", out)
    if phone_n:
        counts["phone"] = counts.get("phone", 0) + phone_n
    for pattern in _HOME_PATH_RES:
        out, home_n = pattern.subn(home_replacement, out)
        if home_n:
            counts["home_path"] = counts.get("home_path", 0) + home_n
    return out


def redact_text(
    text: str,
    *,
    redact_secrets: bool = True,
    redact_pii: bool = True,
    extra_secrets: Sequence[str] = (),
    home_replacement: str = "[REDACTED_HOME]",
) -> tuple[str, dict[str, int]]:
    """Redact all supported secret classes and/or customer PII from ``text``."""
    if not text:
        return text, {}
    counts: dict[str, int] = {}
    out = _redact_secrets(text, counts, extra_secrets) if redact_secrets else text
    if redact_pii:
        out = _redact_pii(out, counts, home_replacement)
    return out, counts


def mask_pii_and_secrets(text: str) -> tuple[str, dict[str, int]]:
    """Drop-in compatible alias redacting all secret and PII classes from ``text``."""
    return redact_text(text, redact_secrets=True, redact_pii=True)


def redact_mapping(
    obj: Any,
    *,
    redact_secrets: bool = True,
    redact_pii: bool = True,
    extra_secrets: Sequence[str] = (),
    redact_sensitive_fields: bool = True,
    home_replacement: str = "[REDACTED_HOME]",
) -> tuple[Any, dict[str, int]]:
    """Recursively redact nested mappings, lists, and tuples while preserving structure."""
    counts: dict[str, int] = {}

    def _walk(value: Any) -> Any:
        if isinstance(value, str):
            cleaned, delta = redact_text(
                value,
                redact_secrets=redact_secrets,
                redact_pii=redact_pii,
                extra_secrets=extra_secrets,
                home_replacement=home_replacement,
            )
            _merge_counts(counts, delta)
            return cleaned
        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            for raw_k, raw_v in value.items():
                key = str(raw_k)
                norm = str(raw_k).strip().lower().replace("-", "_")
                if (
                    redact_secrets
                    and redact_sensitive_fields
                    and norm in SENSITIVE_FIELD_NAMES
                    and raw_v not in (None, "")
                    and not isinstance(raw_v, (Mapping, list, tuple))
                ):
                    counts["sensitive_field"] = counts.get("sensitive_field", 0) + 1
                    out[key] = "[REDACTED_SENSITIVE_FIELD]"
                else:
                    out[key] = _walk(raw_v)
            return out
        if isinstance(value, list):
            return [_walk(item) for item in value]
        if isinstance(value, tuple):
            return tuple(_walk(item) for item in value)
        return value

    return _walk(obj), counts


def redact_headers(
    headers: Mapping[str, str],
    *,
    redact_secrets: bool = True,
    redact_pii: bool = False,
    extra_secrets: Sequence[str] = (),
) -> tuple[dict[str, str], dict[str, int]]:
    """Drop sensitive HTTP auth/cookie headers and redact remaining header values."""
    counts: dict[str, int] = {}
    clean: dict[str, str] = {}
    for raw_k, raw_v in headers.items():
        key = str(raw_k)
        if redact_secrets and key.strip().lower() in SENSITIVE_HEADERS:
            counts["sensitive_header"] = counts.get("sensitive_header", 0) + 1
            continue
        cleaned, delta = redact_text(
            str(raw_v),
            redact_secrets=redact_secrets,
            redact_pii=redact_pii,
            extra_secrets=extra_secrets,
        )
        _merge_counts(counts, delta)
        clean[key] = cleaned
    return clean, counts


def redact_url(
    url: str, *, redact_secrets: bool = True, redact_pii: bool = False
) -> tuple[str, dict[str, int]]:
    """Strip embedded URL credentials and sensitive query parameters, then redact text."""
    if not url:
        return url, {}
    counts: dict[str, int] = {}
    parsed = urllib.parse.urlsplit(url)
    netloc = parsed.netloc
    if redact_secrets and "@" in netloc:
        netloc = netloc.rsplit("@", 1)[1]
        counts["url_credentials"] = counts.get("url_credentials", 0) + 1
    clean_pairs: list[tuple[str, str]] = []
    for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True):
        if redact_secrets and k.strip().lower() in SENSITIVE_QUERY_KEYS:
            counts["query_secret"] = counts.get("query_secret", 0) + 1
            continue
        cleaned_v, delta = redact_text(v, redact_secrets=redact_secrets, redact_pii=redact_pii)
        _merge_counts(counts, delta)
        clean_pairs.append((k, cleaned_v))
    rebuilt = urllib.parse.urlunsplit(
        (parsed.scheme, netloc, parsed.path, urllib.parse.urlencode(clean_pairs), parsed.fragment)
    )
    final_url, delta = redact_text(rebuilt, redact_secrets=redact_secrets, redact_pii=redact_pii)
    _merge_counts(counts, delta)
    return final_url, counts

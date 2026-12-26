"""Unified secret and PII redaction across text, nested mappings, headers, and URLs."""

from __future__ import annotations

import re
import urllib.parse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

SENSITIVE_HEADERS: frozenset[str] = frozenset(
    (
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "api-key",
        "x-api-key",
        "x-goog-api-key",
        "x-auth-token",
        "x-actuator-token",
        "x-sitrep-token",
    )
)
_SECRET_NAMES = ("apikey", "access_token", "secret", "password", "passwd")
SENSITIVE_FIELD_NAMES: frozenset[str] = frozenset(
    ("refresh_token", "client_secret", "private_key", *_SECRET_NAMES)
) | {name.replace("-", "_") for name in SENSITIVE_HEADERS}
SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    (
        "x-api-key",
        "x-goog-api-key",
        "key",
        "api_key",
        "token",
        "auth",
        "signature",
        "sig",
        *_SECRET_NAMES,
    )
)
_DIGITS = "0123456789"
_SECRET_RULES = (
    (
        "private_key",
        ("private key-----",),
        r"-----BEGIN [0-9A-Za-z ]*PRIVATE KEY-----[\s\S]+?-----END [0-9A-Za-z ]*PRIVATE KEY-----",
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "github_token",
        ("github_pat_", "ghp_", "gho_", "ghu_", "ghs_", "ghr_"),
        r"\b(?:github_pat_[A-Za-z0-9_]{20,}|(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,})\b",
        "[REDACTED_GITHUB_TOKEN]",
    ),
    ("aws_access_key", ("akia", "asia"), r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b", "[REDACTED_AWS_KEY]"),
    ("google_api_key", ("aiza",), r"\bAIza[0-9A-Za-z_\-]{25,}\b", "[REDACTED_GOOGLE_KEY]"),
    (
        "jwt",
        (".eyj",),
        r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b",
        "[REDACTED_JWT]",
    ),
    (
        "api_secret",
        ("sk-", "hf_", "xox"),
        r"\b(?:sk-ant-[A-Za-z0-9_\-]{12,}|sk-act-[A-Za-z0-9_\-.]{12,}"
        r"|sk-(?:proj-|svcacct-|admin-|or-v1-|live-|test-)?[A-Za-z0-9_\-]{16,}"
        r"|hf_[A-Za-z0-9]{16,}|xox[baprs]-[0-9A-Za-z\-]{10,})\b",
        "[REDACTED_SECRET]",
    ),
    (
        "url_credentials",
        ("://",),
        r"([a-zA-Z][a-zA-Z0-9+.\-]*://)(?!\[REDACTED)([^/\s:@]+):([^/\s@]+)@",
        r"\g<1>[REDACTED_URL_CREDS]@",
    ),
    (
        "query_secret",
        ("?", "&"),
        rf"(?i)([?&](?:{'|'.join(sorted(SENSITIVE_QUERY_KEYS))})=)(?!\[REDACTED)([^&\s#\"'<>]+)",
        r"\g<1>[REDACTED_QUERY_SECRET]",
    ),
    (
        "bearer_token",
        ("author",),
        r"(?i)\b(Authorization\s*:\s*(?:Bearer|Basic)\s+)(?!\[REDACTED)[A-Za-z0-9._\-~+/=]{6,}",
        r"\g<1>[REDACTED_TOKEN]",
    ),
    (
        "bearer_token",
        ("bearer",),
        r"(?i)\b(Bearer\s+)(?!\[REDACTED)[A-Za-z0-9._\-~+/=]{12,}",
        r"\g<1>[REDACTED_TOKEN]",
    ),
    (
        "bearer_token",
        ("basic",),
        r"\b(Basic\s+)(?!\[REDACTED)(?=[A-Za-z0-9+/]*[0-9+/=]|.[A-Za-z0-9+/]*[A-Z])"
        r"[A-Za-z0-9+/]{8,}={0,2}(?![A-Za-z0-9+/=])",
        r"\g<1>[REDACTED_TOKEN]",
    ),
)
_PII_RULES = (
    ("email", ("@",), r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b", "[REDACTED_EMAIL]"),
    ("ssn", _DIGITS, r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b", "[REDACTED_SSN]"),
    (
        "phone",
        _DIGITS,
        r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]\d{3}[\s.\-]\d{4}(?!\w)",
        "[REDACTED_PHONE]",
    ),
    ("home_path", ("users",), r"(?<![A-Za-z0-9_])/[U]sers/[^/\s\"'`,;:\]\)]+", ""),
    ("home_path", ("home/",), r"(?<![A-Za-z0-9_])/[h]ome/[^/\s\"'`,;:\]\)]+", ""),
    (
        "home_path",
        ("users",),
        r"[A-Za-z]:(?:\\{1,2}|/)[U]sers(?:\\{1,2}|/)[^\\/\s\"'`,;:\]\)]+",
        "",
    ),
)
_SECRETS = [(k, c, re.compile(f), p) for k, c, f, p in _SECRET_RULES]
_PERSONAL = [(k, c, re.compile(f), p) for k, c, f, p in _PII_RULES]
_CLUES = {clue for _, clues, *_ in (*_SECRETS, *_PERSONAL) for clue in clues}
_CARDS = (
    re.compile(r"\b\d(?:[ \-]?\d){12,18}\b"),
    re.compile(r"(?<!\b\d[ \-])\b\d(?:[ \-]\d){12,18}\b(?![ \-]\d\b)"),
)
_CARD_GROUPS = (
    *(
        rf"\d{{4}}(?:\1\d{{4}}){{{(s - 1) // 4 - 1}}}\1\d{{{(s - 1) % 4 + 1}}}"
        for s in range(13, 20)
    ),
    r"\d{4}\1\d{6}\1\d{5}",
    r"\d{4}\1\d{6}\1\d{4}",
)
_GROUPED_CARD = re.compile(
    r"\b(?=[3-6]|22(?:2[1-9]|[3-9])|2[3-6]|27(?:[01]|20))(?=\d{4}([ \-]?))"
    + "".join(rf"(?=({g}\b)?)" for g in _CARD_GROUPS)
)
SECRET_CATEGORIES: frozenset[str] = frozenset(
    ("extra_secret", "sensitive_header", "sensitive_field", *(r[0] for r in _SECRET_RULES))
)
Redacted = tuple[str, dict[str, int]]


@dataclass
class RedactionStats:
    total: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)

    def merge_counts(self, counts: Mapping[str, int]) -> None:
        self.by_kind = dict(Counter(self.by_kind) + Counter(counts))
        self.total = sum(self.by_kind.values())


def _is_card(number: str) -> bool:
    digits = [int(ch) for ch in reversed(number) if ch.isdigit()]
    return sum(sum(divmod(2 * d, 10)) if i % 2 else d for i, d in enumerate(digits)) % 10 == 0


def _redact_numbers(text: str, phone: re.Pattern[str], counts: dict[str, int]) -> str:
    runs = [m for card in _CARDS for m in card.finditer(text)]
    cards = [m.span() for m in runs if _is_card(m[0])]
    for m in _GROUPED_CARD.finditer(text) if runs else ():
        cards += [m.span(at) for at, num in enumerate(m.groups()[1:], 2) if num and _is_card(num)]
    found = [(*s, "credit_card", "[REDACTED_CARD]") for s in cards] + [
        (*m.span(), "phone", "[REDACTED_PHONE]") for m in phone.finditer(text)
    ]
    pieces: list[str] = []
    done = 0
    for start, end, kind, put in sorted(found):
        if start >= done:
            pieces += [text[done:start], put]
            counts[kind] = counts.get(kind, 0) + 1
        done = max(done, end)
    return "".join([*pieces, text[done:]])


def redact_text(
    text: str,
    *,
    redact_secrets: bool = True,
    redact_pii: bool = True,
    extra_secrets: Sequence[str] = (),
    home_replacement: str = "[REDACTED_HOME]",
) -> Redacted:
    if not text:
        return text, {}
    counts: dict[str, int] = {}

    def replace(kind: str, finder: re.Pattern[str], replacement: str) -> str:
        def swap(match: re.Match[str]) -> str:
            counts[kind] = counts.get(kind, 0) + 1
            return match.expand(replacement)

        return finder.sub(swap, text)

    if redact_secrets:
        for secret in sorted(
            {s for s in extra_secrets if s and len(s) >= 8}, key=len, reverse=True
        ):
            text = replace("extra_secret", re.compile(re.escape(secret)), "[REDACTED_SECRET]")
    lower = text.lower()
    seen = {clue for clue in _CLUES if clue in lower}
    if not text.isascii():
        seen.update(_DIGITS)
    if not seen:
        return text, counts
    for kind, clues, finder, put in _SECRETS * redact_secrets + _PERSONAL * redact_pii:
        if seen.isdisjoint(clues):
            continue
        if kind == "phone":
            text = _redact_numbers(text, finder, counts)
        text = replace(kind, finder, put or home_replacement)
    return text, counts


def mask_pii_and_secrets(text: str) -> Redacted:
    return redact_text(text)


def redact_mapping(
    obj: Any, *, redact_sensitive_fields: bool = True, redact_keys: bool = False, **how: Any
) -> tuple[Any, dict[str, int]]:
    if isinstance(obj, str):
        return redact_text(obj, **how)
    counts: Counter[str] = Counter()
    by_name = redact_sensitive_fields and how.get("redact_secrets", True)

    def walk(value: Any) -> Any:
        if isinstance(value, str):
            value, found = redact_text(value, **how)
            if found:
                counts.update(found)
        elif isinstance(value, Mapping):
            return {walk(str(k)) if redact_keys else str(k): entry(k, v) for k, v in value.items()}
        elif isinstance(value, (list, tuple)):
            return type(value)([walk(item) for item in value])
        return value

    def entry(name: Any, value: Any) -> Any:
        plain = value not in (None, "") and not isinstance(value, (Mapping, list, tuple))
        if (
            by_name
            and plain
            and str(name).strip().lower().replace("-", "_") in SENSITIVE_FIELD_NAMES
        ):
            counts["sensitive_field"] += 1
            return "[REDACTED_SENSITIVE_FIELD]"
        return walk(value)

    return walk(obj), dict(counts)


def redact_headers(
    headers: Mapping[str, str], *, redact_secrets: bool = True, redact_pii: bool = False, **how: Any
) -> tuple[dict[str, str], dict[str, int]]:
    kept = {
        str(k): str(v)
        for k, v in headers.items()
        if not (redact_secrets and str(k).strip().lower() in SENSITIVE_HEADERS)
    }
    clean, counts = redact_mapping(
        kept,
        redact_sensitive_fields=False,
        **(how | {"redact_secrets": redact_secrets, "redact_pii": redact_pii}),
    )
    left_out = len(headers) - len(kept)
    if left_out:
        counts["sensitive_header"] = left_out
    return clean, counts


def redact_url(url: str, *, redact_secrets: bool = True, redact_pii: bool = False) -> Redacted:
    if not url:
        return url, {}
    counts: Counter[str] = Counter()
    how = {"redact_secrets": redact_secrets, "redact_pii": redact_pii}
    parts = urllib.parse.urlsplit(url)
    asked = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    if redact_secrets:
        kept = [p for p in asked if p[0].strip().lower() not in SENSITIVE_QUERY_KEYS]
        counts["query_secret"] = len(asked) - len(kept)
        asked = kept
        counts["url_credentials"] = int("@" in parts.netloc)
        parts = parts._replace(netloc=parts.netloc.rpartition("@")[2])
    pairs = []
    for name, value in asked:
        clean, found = redact_text(value, **how)
        counts.update(found)
        pairs.append((name, clean))
    text, found = redact_text(parts._replace(query=urllib.parse.urlencode(pairs)).geturl(), **how)
    counts.update(found)
    return text, dict(+counts)

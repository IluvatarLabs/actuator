"""Pure-stdlib long-document passage retriever and update-linked episodic memory.

Provides two model-agnostic inference helpers with zero third-party or framework imports:

1. :func:`retrieve_passages`: linear-time passage retrieval for multi-megabyte documents using
   query-only scanning, Okapi term-frequency / inverse-document-frequency ranking, submodular
   marginal query-term coverage, optional multi-hop associative expansion, and chronological
   passage emission within a strict character budget.
2. :class:`EpisodicMemory` and :class:`EpisodicChatSession`: timestamped, update-linked
   episodic memory that preserves superseded facts in explicit revision chains, recalls
   relevant history with recency/status weighting and chain traversal, persists atomically as
   JSONL, and wraps any OpenAI-compatible client or plain chat callable.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import re
import string
import tempfile
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "EpisodicChatSession",
    "EpisodicMemory",
    "EpisodicTurnResult",
    "MemoryRecord",
    "RetrievedPassage",
    "retrieve_passages",
]

# Okapi term-frequency / inverse-document-frequency ranking parameters.
_OKAPI_TERM_SATURATION = 1.5
_OKAPI_LENGTH_NORM = 0.75
_EXPANSION_WEIGHT = 0.45
_EXPANSION_BUDGET_FRACTION = 0.25

# Standard English grammatical stopwords (kept purely linguistic and domain-agnostic).
_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "aren",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "cannot",
        "could",
        "couldn",
        "did",
        "didn",
        "do",
        "does",
        "doesn",
        "doing",
        "don",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "hadn",
        "has",
        "hasn",
        "have",
        "haven",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "isn",
        "it",
        "its",
        "itself",
        "just",
        "let",
        "me",
        "might",
        "more",
        "most",
        "must",
        "mustn",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "ought",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "shall",
        "she",
        "should",
        "shouldn",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "wasn",
        "we",
        "were",
        "weren",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "won",
        "would",
        "wouldn",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)

# Discourse labels that should not become structured key: value subject keys.
_DISCOURSE_PREFIXES = frozenset(
    {
        "actually",
        "answer",
        "assistant",
        "btw",
        "clarification",
        "context",
        "correction",
        "detail",
        "details",
        "edit",
        "example",
        "fyi",
        "info",
        "information",
        "note",
        "notes",
        "ps",
        "query",
        "question",
        "reminder",
        "response",
        "summary",
        "system",
        "tip",
        "update",
        "updated",
        "user",
        "warning",
        "注意",
        "更新",
        "备注",
        "提醒",
        "用户",
        "助手",
    }
)

# Discourse/announcement suffix words on the left side of "<header>: <statement>" that mark a
# conversational or broadcast header rather than a structured key: value assignment.
_DISCOURSE_COLON_SUFFIX_WORDS = frozenset(
    {
        "alert",
        "announcement",
        "change",
        "clarification",
        "correction",
        "fyi",
        "info",
        "memo",
        "message",
        "note",
        "notice",
        "reminder",
        "status",
        "update",
    }
)

# Standard single-word key: value field names that remain structured keys even when capitalized
# and paired with a multi-word value.
_SINGLE_WORD_KV_KEYS = frozenset(
    {
        "abteilung",
        "address",
        "adresse",
        "author",
        "bucket",
        "budget",
        "caterer",
        "channel",
        "city",
        "client",
        "code",
        "color",
        "company",
        "country",
        "date",
        "deadline",
        "department",
        "description",
        "destination",
        "diet",
        "dir",
        "email",
        "endpoint",
        "file",
        "gate",
        "host",
        "id",
        "key",
        "lead",
        "level",
        "limit",
        "location",
        "manager",
        "mode",
        "model",
        "name",
        "office",
        "owner",
        "passkey",
        "password",
        "path",
        "phone",
        "pin",
        "plan",
        "policy",
        "port",
        "preference",
        "price",
        "priority",
        "project",
        "rate",
        "region",
        "role",
        "room",
        "schedule",
        "source",
        "standort",
        "status",
        "target",
        "team",
        "tier",
        "time",
        "timeout",
        "title",
        "token",
        "topic",
        "ubicacion",
        "ubicación",
        "url",
        "vendor",
        "venue",
        "version",
    }
)

# Finite assignment/update clause indicators on the right side of "<header>: <statement>".
_RHS_ASSIGNMENT_CLAUSE_RE = re.compile(
    r"\b(?:is|was|are|were)\s+(?:now|currently|set|scheduled|moved|changed|updated|revised)\b"
    r"|\b(?:changed|updated|moved|rescheduled|reassigned|switched|revised)\s+to\b",
    re.IGNORECASE,
)

# Finite verb, auxiliary, or personal-pronoun clause markers distinguishing an unpunctuated
# natural-language speaker utterance from a bare multi-word KV noun phrase/address/title/date.
_SPEAKER_CLAUSE_RE = re.compile(
    r"\b(?:i|we|you|he|she|they|it|there|let's|lets)\b"
    r"|\b(?:i'm|we're|you're|he's|she's|they're|it's|don't|doesn't|didn't|won't|can't|"
    r"couldn't|shouldn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't)\b"
    r"|\b(?:is|are|was|were|am|be|been|has|have|had|do|does|did|will|would|shall|should|"
    r"can|could|may|might|must|crashed|failed|started|stopped|moved|changed|updated|opened|"
    r"closed|sent|received|booked|rebooked|scheduled|rescheduled|cancelled|canceled|approved|"
    r"rejected|finished|completed|fixed|broke|dropped|restarted|deployed|shipped|arrived|"
    r"left|met|said|told|asked|called|needs?|wants?|works?|runs?|costs?)\b",
    re.IGNORECASE,
)

_LEADING_DISCOURSE_RE = re.compile(
    r"^\s*(?:(?:actually|btw|by the way|correction|fyi|note|quick update|reminder|update)"
    r"\s*[:,\-]\s*|(?:actually|btw|by the way|fyi)\s+)+",
    re.IGNORECASE,
)


def _build_bmp_combining_mark_ranges() -> str:
    """Build compact regex character-class ranges for all non-CJK BMP combining marks."""
    ranges: list[str] = []
    start: int | None = None
    prev = -2
    cat = unicodedata.category
    for cp in range(0x0080, 0x10000):
        if (
            0x4E00 <= cp <= 0x9FFF
            or 0x3040 <= cp <= 0x30FA
            or 0x30FC <= cp <= 0x30FF
            or 0xAC00 <= cp <= 0xD7AF
            or 0x3400 <= cp <= 0x4DBF
            or 0xF900 <= cp <= 0xFAFF
        ):
            continue
        if cat(chr(cp))[0] == "M":
            if start is None:
                start = cp
                prev = cp
            elif cp == prev + 1:
                prev = cp
            else:
                ranges.append(f"\\u{start:04x}" if start == prev else f"\\u{start:04x}-\\u{prev:04x}")
                start = cp
                prev = cp
    if start is not None:
        ranges.append(f"\\u{start:04x}" if start == prev else f"\\u{start:04x}-\\u{prev:04x}")
    return "".join(ranges)


# Tokenization patterns (Unicode-aware, with dedicated CJK non-whitespace script handling).
_ASCII_TOKEN_CHARS = frozenset(string.ascii_letters + string.digits + "_")
_CJK_CHAR_CLASS = r"\u3040-\u30fa\u30fc-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
_COMBINING_MARKS = _build_bmp_combining_mark_ranges()
_NON_CJK_WORD_CHAR = rf"(?:[^\W_{_CJK_CHAR_CLASS}]|[{_COMBINING_MARKS}])"
_NON_CJK_TOKEN_CHAR = rf"(?:[^\W{_CJK_CHAR_CLASS}]|[{_COMBINING_MARKS}])"
_NON_CJK_BASE_LETTER = rf"[^\W\d_{_CJK_CHAR_CLASS}]"
_NON_CJK_LETTER_CHAR = rf"(?:[^\W\d_{_CJK_CHAR_CLASS}]|[{_COMBINING_MARKS}])"

_COMPOUND_TOKEN_RE = re.compile(
    rf"{_NON_CJK_WORD_CHAR}+(?:[-_./:]{_NON_CJK_WORD_CHAR}+)+"
)
_SIMPLE_TOKEN_RE = re.compile(
    rf"{_NON_CJK_WORD_CHAR}+(?:'{_NON_CJK_WORD_CHAR}+)?|[{_CJK_CHAR_CLASS}]+"
)
_SENTENCE_BOUNDARY_RE = re.compile(
    r"(?<=[。！？])(?![。！？])([」』”’）》】\"'\)\]]*)\s*(?=\S)"
    r"|(?<=[.!?؟])([」』”’）》】\"'\)\]]*)\s+(?=\S)"
)

_ABBREV_END_RE = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|fig|no|vol|dept|inc|ltd|corp|co|jan|feb|mar|apr|"
    r"jun|jul|aug|sep|sept|oct|nov|dec|mon|tue|wed|thu|fri|sat|sun|e\.g|i\.e|a\.m|p\.m|u\.s|u\.k)"
    r"|\b[A-Za-z])\.$",
    re.IGNORECASE,
)

# Structured assignment patterns for episodic memory.
_ASSIGN_EQ_RE = re.compile(
    rf"^\s*([^\W\d_][\w{_COMBINING_MARKS} \-./'&]{{0,58}}?)\s*=\s*(.+?)\s*$"
)
_ASSIGN_COLON_RE = re.compile(
    rf"^\s*([^\W\d_][\w{_COMBINING_MARKS} \-./'&]{{0,58}}?)\s*(?::\s+(?!//)|：\s*)(.+?)\s*$"
)
_ASSIGN_VERB_TO_RE = re.compile(
    r"^\s*(?:please\s+)?(?:i\s+|we\s+|they\s+|he\s+|she\s+)?"
    r"(?:have\s+|has\s+|just\s+|also\s+)?"
    r"(?:set|change[ds]?|update[ds]?|move[ds]?|reschedule[ds]?|switch(?:ed|es)?|"
    r"reassign(?:ed|s)?|assign(?:ed|s)?|revise[ds]?|bump(?:ed|s)?|raise[ds]?|lower(?:ed|s)?)\s+"
    r"(.{2,70}?)\s+to\s+(.+?)\s*$",
    re.IGNORECASE,
)
_ASSIGN_IS_NOW_RE = re.compile(
    r"^\s*(.{2,70}?)\s+"
    r"(?:(?:is|are|was|were)\s+now|(?:has|have)\s+been\s+"
    r"(?:changed|updated|moved|rescheduled|revised|switched|set)\s+to|"
    r"(?:was|were)\s+(?:changed|updated|moved|rescheduled|revised|switched|set)\s+to)\s+"
    r"(.+?)\s*$",
    re.IGNORECASE,
)
_ASSIGN_COPULA_RE = re.compile(
    r"^\s*(.{2,70}?)\s+(?:is|are)\s+(.+?)\s*$",
    re.IGNORECASE,
)

# Concrete value extractors for natural-language update detection.
_CURRENCY_RE = re.compile(
    r"(?:[$€£¥]\s*\d(?:[\d,]*\d)?(?:\.\d+)?(?:\s*(?:k|m|b|million|billion|thousand))?"
    r"|\b(?:usd|eur|gbp|cad|aud|jpy)\s*\d(?:[\d,]*\d)?(?:\.\d+)?\b"
    r"|\b\d(?:[\d,]*\d)?(?:\.\d+)?\s*(?:dollars?|euros?|pounds?|usd|eur|gbp)\b)",
    re.IGNORECASE,
)
_TIME_RE = re.compile(
    r"\b(?:\d{1,2}:\d{2}(?:\s*(?:a\.?m\.?|p\.?m\.?))?|\d{1,2}\s*(?:a\.?m\.?|p\.?m\.?))\b",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}(?:/\d{2,4})?"
    r"|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?))\b",
    re.IGNORECASE,
)
_WEEKDAY_RE = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(rf"(?<!{_NON_CJK_TOKEN_CHAR})\d+(?:\.\d+)?%")
_NUMBER_RE = re.compile(
    rf"(?<!{_NON_CJK_TOKEN_CHAR})\d(?:[\d,]*\d)?(?:\.\d+)?(?!{_NON_CJK_TOKEN_CHAR})"
)
_IDENTIFIER_RE = re.compile(
    rf"(?<!{_NON_CJK_TOKEN_CHAR})(?:"
    rf"{_NON_CJK_BASE_LETTER}{_NON_CJK_LETTER_CHAR}*[-_]{_NON_CJK_TOKEN_CHAR}(?:[-_]*{_NON_CJK_TOKEN_CHAR})*"
    rf"|{_NON_CJK_BASE_LETTER}{_NON_CJK_LETTER_CHAR}*\d+(?:[._-]*{_NON_CJK_TOKEN_CHAR})*"
    rf"|\d+{_NON_CJK_BASE_LETTER}(?:[._-]*{_NON_CJK_TOKEN_CHAR})*"
    rf")(?!{_NON_CJK_TOKEN_CHAR})"
)

_UPDATE_CUE_RE = re.compile(
    r"\b(?:now|updated|update|changed|change|rescheduled|reschedule|moved\s+to|switched\s+to|"
    r"switched|instead|actually|new|second|revised|corrected|replaced|no\s+longer|rather\s+than|"
    r"moved|reassigned)\b",
    re.IGNORECASE,
)
_UPDATE_CUE_WORDS = frozenset(
    {
        "actually",
        "change",
        "changed",
        "corrected",
        "formerly",
        "instead",
        "longer",
        "moved",
        "new",
        "now",
        "previously",
        "rather",
        "reassigned",
        "replaced",
        "reschedule",
        "rescheduled",
        "revised",
        "second",
        "switched",
        "update",
        "updated",
    }
)

_HISTORICAL_CUE_RE = re.compile(
    r"\b(?:original|originally|previous|previously|earlier|first|before|used\s+to|old|history|"
    r"changed\s+from|initially|initial|prior|former|formerly)\b",
    re.IGNORECASE,
)

_AMBIGUOUS_START_WORDS = frozenset(
    {
        "both",
        "either",
        "former",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "it",
        "its",
        "latter",
        "neither",
        "same",
        "she",
        "such",
        "that",
        "their",
        "theirs",
        "them",
        "there",
        "these",
        "they",
        "this",
        "those",
    }
)
_LEADING_WORD_RE = re.compile(r"^\s*[\"'(\[]*([A-Za-z]+)")
_LEADING_DETERMINER_RE = re.compile(r"^(?:the|a|an|my|our|this|that)\s+", re.IGNORECASE)
_POSSESSIVE_SUBJECT_RE = re.compile(r"\b(?:my|our|their|his|her|its)\b|'s\b", re.IGNORECASE)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_FROM_CLAUSE_RE = re.compile(r"\s+from\s+.+$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Shared Text Normalization & Query Term Helpers
# ---------------------------------------------------------------------------


def _safe_lower(text: str) -> str:
    """Lowercase ``text`` while guaranteeing identical character length and offsets."""
    lowered = text.lower()
    if len(lowered) == len(text):
        return lowered
    return "".join(ch.lower() if len(ch.lower()) == 1 else ch for ch in text)


def _is_cjk_char(ch: str) -> bool:
    """Return True for CJK ideographs, Hiragana, Katakana, and Hangul syllables."""
    code = ord(ch)
    if code < 0x3040:
        return False
    return (
        0x4E00 <= code <= 0x9FFF
        or (0x3040 <= code <= 0x30FF and code != 0x30FB)
        or 0xAC00 <= code <= 0xD7AF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
    )


def _is_alpha_word(word: str) -> bool:
    """Return True if ``word`` contains only letters and combining marks (with at least one letter)."""
    if not word:
        return False
    has_alpha = False
    for ch in word:
        if ch.isalpha():
            has_alpha = True
        elif unicodedata.category(ch)[0] != "M":
            return False
    return has_alpha


def _is_boundary_token_char(ch: str) -> bool:
    """Return True for non-CJK token characters that block word-boundary matches."""
    if ch in _ASCII_TOKEN_CHARS:
        return True
    if ch <= "\x7f":
        return False
    if _is_cjk_char(ch):
        return False
    return ch.isalnum() or (ord(ch) <= 0xFFFF and unicodedata.category(ch)[0] == "M")


def _with_unicode_forms(needles: tuple[str, ...]) -> tuple[str, ...]:
    """Append deduped NFC/NFD forms for non-ASCII needles while preserving order."""
    out: list[str] = []
    seen: set[str] = set()
    for needle in needles:
        if needle not in seen:
            seen.add(needle)
            out.append(needle)
        if not needle.isascii():
            for form in ("NFC", "NFD"):
                norm = unicodedata.normalize(form, needle)
                if norm not in seen:
                    seen.add(norm)
                    out.append(norm)
    return tuple(out)


def _cjk_ngrams(run: str) -> list[str]:
    """Emit overlapping CJK 2-grams (plus full run if length <= 4, or single char if length == 1)."""
    length = len(run)
    if length == 0:
        return []
    if length == 1:
        return [run]
    grams = [run[i : i + 2] for i in range(length - 1)]
    if 3 <= length <= 4:
        grams.append(run)
    return list(dict.fromkeys(grams))


@dataclass(frozen=True)
class _QueryTerm:
    key: str
    needles: tuple[str, ...]
    weight: float
    allow_plural_suffix: bool
    require_boundaries: bool = True


def _needles_for_word(word_lower: str) -> tuple[tuple[str, ...], bool]:
    """Return ``(needles, allow_plural_suffix)`` for a lowercase alphanumeric token."""
    if word_lower.isascii():
        if not word_lower.isalpha() or len(word_lower) < 4:
            return (word_lower,), False
        if word_lower.endswith("ies") and len(word_lower) >= 5:
            return (word_lower, f"{word_lower[:-3]}y"), False
        if word_lower.endswith(("ches", "shes", "xes", "zes", "ses")) and len(word_lower) >= 5:
            return (word_lower, word_lower[:-2]), False
        if word_lower.endswith("s") and not word_lower.endswith(("ss", "us", "is", "as")):
            return (word_lower, word_lower[:-1]), False
        if word_lower.endswith("y") and word_lower[-2] not in "aeiou":
            return (word_lower, f"{word_lower[:-1]}ies"), False
        return (word_lower,), True

    nfc = unicodedata.normalize("NFC", word_lower)
    if not _is_alpha_word(nfc) or len(nfc) < 4 or ord(nfc[-1]) >= 0x0250:
        return _with_unicode_forms((nfc, word_lower)), False
    if nfc.endswith("ies") and len(nfc) >= 5:
        return _with_unicode_forms((nfc, f"{nfc[:-3]}y")), False
    if nfc.endswith(("ches", "shes", "xes", "zes", "ses")) and len(nfc) >= 5:
        return _with_unicode_forms((nfc, nfc[:-2])), False
    if nfc.endswith("s") and not nfc.endswith(("ss", "us", "is", "as")):
        return _with_unicode_forms((nfc, nfc[:-1])), False
    if nfc.endswith("y") and nfc[-2] not in "aeiou":
        return _with_unicode_forms((nfc, f"{nfc[:-1]}ies")), False
    return _with_unicode_forms((nfc,)), True


def _canonical_word_key(word_lower: str, needles: tuple[str, ...]) -> str:
    """Return the canonical NFC/singular key for a lowercase word and its needles."""
    if word_lower.isascii():
        return needles[-1] if len(needles) > 1 and len(needles[-1]) < len(word_lower) else word_lower
    nfc = unicodedata.normalize("NFC", word_lower)
    best = nfc
    for cand in needles:
        cand_nfc = unicodedata.normalize("NFC", cand)
        if len(cand_nfc) < len(best):
            best = cand_nfc
    return best


def _extract_query_terms(query: str, *, max_terms: int = 64) -> list[_QueryTerm]:
    """Extract normalized content words and distinctive identifiers from ``query``."""
    cleaned = query.strip()
    if not cleaned:
        return []

    by_key: dict[str, _QueryTerm] = {}
    order: list[str] = []

    def _add(
        key: str,
        needles: tuple[str, ...],
        weight: float,
        allow_plural: bool,
        require_boundaries: bool = True,
    ) -> None:
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = _QueryTerm(
                key=key,
                needles=needles,
                weight=weight,
                allow_plural_suffix=allow_plural,
                require_boundaries=require_boundaries,
            )
            order.append(key)
        else:
            merged_allow_plural = existing.allow_plural_suffix or allow_plural
            merged_require_boundaries = existing.require_boundaries and require_boundaries
            merged_needles = tuple(dict.fromkeys((*existing.needles, *needles)))
            if merged_allow_plural and len(merged_needles) > 1:
                needle_set = set(merged_needles)
                merged_needles = tuple(
                    n
                    for n in merged_needles
                    if not (
                        (n.endswith("s") and n[:-1] in needle_set)
                        or (n.endswith("es") and n[:-2] in needle_set)
                    )
                )
            by_key[key] = _QueryTerm(
                key=key,
                needles=merged_needles,
                weight=max(existing.weight, weight),
                allow_plural_suffix=merged_allow_plural,
                require_boundaries=merged_require_boundaries,
            )

    # 1. Compound identifiers, hyphenated/underscored codes, dates, versions, times.
    for match in _COMPOUND_TOKEN_RE.finditer(cleaned):
        raw = match.group(0)
        low = _safe_lower(raw)
        if len(low) >= 3:
            key = low if low.isascii() else unicodedata.normalize("NFC", low)
            _add(key, _with_unicode_forms((low,)), 1.5, False)

    # 2. Simple words, Unicode tokens, CJK n-grams, and numbers.
    first_token_seen = False
    for match in _SIMPLE_TOKEN_RE.finditer(cleaned):
        raw = match.group(0)
        start_pos = match.start()
        is_sentence_start = not first_token_seen or (
            start_pos >= 2
            and cleaned[start_pos - 2 : start_pos].rstrip().endswith((".", "!", "?", "。", "！", "？", "؟", "\n"))
        )
        first_token_seen = True

        if _is_cjk_char(raw[0]):
            for gram in _cjk_ngrams(raw):
                weight = 1.2 if len(gram) >= 3 else 1.0
                _add(gram, (gram,), weight, False, False)
            continue

        # Strip possessive "'s" cleanly.
        if raw.lower().endswith("'s") and len(raw) > 2:
            raw = raw[:-2]
        low = _safe_lower(raw)
        if not low:
            continue

        has_digit = any(ch.isdigit() for ch in low)
        has_alpha = any(ch.isalpha() for ch in low)
        if not has_digit and low in _STOPWORDS:
            continue
        if len(low) == 1 and not has_digit:
            continue

        if has_digit and has_alpha:
            key = low if low.isascii() else unicodedata.normalize("NFC", low)
            _add(key, _with_unicode_forms((low,)), 1.45, False)
        elif has_digit:
            weight = 1.35 if len(low) >= 2 else 1.0
            _add(low, (low,), weight, False)
        else:
            is_upper_acronym = len(raw) >= 2 and raw.isupper()
            is_camel = any(c.isupper() for c in raw[1:])
            is_mid_proper = (not is_sentence_start) and raw[0].isupper()
            weight = 1.35 if (is_upper_acronym or is_camel) else (1.2 if is_mid_proper else 1.0)
            needles, allow_plural = _needles_for_word(low)
            key = _canonical_word_key(low, needles)
            _add(key, needles, weight, allow_plural)

    # Fallback when the query consisted solely of stopwords.
    if not order:
        for match in _SIMPLE_TOKEN_RE.finditer(cleaned):
            low = _safe_lower(match.group(0))
            if len(low) >= 2:
                _add(low, (low,), 1.0, False)

    terms = [by_key[k] for k in order]
    if len(terms) > max_terms:
        terms.sort(key=lambda t: (-t.weight, -len(t.key), t.key))
        terms = terms[:max_terms]
    return terms


def _content_word_set(text: str, *, exclude_update_cues: bool = False) -> set[str]:
    """Extract normalized content words for lightweight comparison."""
    words: set[str] = set()
    for match in _COMPOUND_TOKEN_RE.finditer(text):
        low = _safe_lower(match.group(0))
        if len(low) >= 3:
            words.add(low if low.isascii() else unicodedata.normalize("NFC", low))
    for match in _SIMPLE_TOKEN_RE.finditer(text):
        raw = match.group(0)
        if _is_cjk_char(raw[0]):
            words.update(_cjk_ngrams(raw))
            continue
        if raw.lower().endswith("'s") and len(raw) > 2:
            raw = raw[:-2]
        low = _safe_lower(raw)
        if len(low) < 2 or low in _STOPWORDS:
            continue
        if exclude_update_cues and low in _UPDATE_CUE_WORDS:
            continue
        needles, _ = _needles_for_word(low)
        canonical = _canonical_word_key(low, needles)
        if exclude_update_cues and canonical in _UPDATE_CUE_WORDS:
            continue
        words.add(canonical)
    return words


# ---------------------------------------------------------------------------
# Part A: Fast Linear-Time Passage Retriever
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievedPassage:
    """One chronological excerpt selected from a source document."""

    start: int
    end: int
    text: str
    score: float = 0.0
    hop: int = 0


def _build_chunks(
    document: str,
    chunk_chars: int,
    overlap_chars: int,
) -> tuple[list[int], list[int]]:
    """Split ``document`` into line/sentence-aligned overlapping chunk spans."""
    doc_len = len(document)
    starts: list[int] = []
    ends: list[int] = []
    stride = chunk_chars - overlap_chars
    lookback = min(160, max(32, chunk_chars // 4))
    pos = 0

    while pos < doc_len:
        raw_end = pos + chunk_chars
        if raw_end >= doc_len:
            end = doc_len
        else:
            min_end = max(pos + max(1, stride // 2), raw_end - lookback)
            nl = document.rfind("\n", min_end, raw_end)
            if nl != -1:
                end = nl + 1
            else:
                sent = -1
                for sep in (". ", "! ", "? ", "؟ ", "。", "！", "？"):
                    found = document.rfind(sep, min_end, raw_end)
                    if found > sent:
                        sent = found
                if sent != -1:
                    end = sent + 1
                else:
                    sp = document.rfind(" ", min_end, raw_end)
                    end = sp + 1 if sp != -1 else raw_end

        starts.append(pos)
        ends.append(end)
        if end >= doc_len:
            break

        next_pos = end - overlap_chars
        if next_pos <= pos:
            next_pos = pos + max(1, stride)
        else:
            # Nudge start cleanly to a nearby line or word boundary without losing overlap.
            snap_lo = max(pos + 1, next_pos - 40)
            nl_start = document.rfind("\n", snap_lo, next_pos + 1)
            if nl_start != -1 and nl_start + 1 > pos:
                next_pos = nl_start + 1
            else:
                sp_start = document.rfind(" ", snap_lo, next_pos + 1)
                if sp_start != -1 and sp_start + 1 > pos:
                    next_pos = sp_start + 1
        pos = next_pos

    return starts, ends


def _scan_terms_into_chunks(
    doc_lower: str,
    chunk_starts: list[int],
    chunk_ends: list[int],
    terms: Sequence[_QueryTerm],
    *,
    max_df_cap: int | None = None,
) -> tuple[dict[int, dict[int, int]], list[int], list[bool]]:
    """Scan only ``terms`` across ``doc_lower`` in C-speed linear passes.

    Returns ``(chunk_term_tf, term_df, term_capped)`` where ``chunk_term_tf`` maps
    ``chunk_idx -> {term_idx: tf}``.
    """
    doc_len = len(doc_lower)
    n_chunks = len(chunk_starts)
    chunk_term_tf: dict[int, dict[int, int]] = {}
    term_df = [0] * len(terms)
    term_capped = [False] * len(terms)
    find = doc_lower.find
    ascii_tok = _ASCII_TOKEN_CHARS

    for t_idx, term in enumerate(terms):
        per_chunk: dict[int, int] = {}
        capped = False
        allow_plural = term.allow_plural_suffix
        require_boundaries = term.require_boundaries

        for needle in term.needles:
            nlen = len(needle)
            if nlen == 0:
                continue
            pos = 0
            c_idx = 0
            if not require_boundaries:
                while True:
                    idx = find(needle, pos)
                    if idx == -1:
                        break
                    pos = idx + nlen
                    while c_idx < n_chunks and chunk_ends[c_idx] <= idx:
                        c_idx += 1
                    k = c_idx
                    while k < n_chunks and chunk_starts[k] <= idx:
                        per_chunk[k] = per_chunk.get(k, 0) + 1
                        k += 1
                    if max_df_cap is not None and len(per_chunk) > max_df_cap:
                        capped = True
                        break
                if capped:
                    break
                continue
            while True:
                idx = find(needle, pos)
                if idx == -1:
                    break
                end = idx + nlen
                pos = end

                if idx > 0:
                    prev_ch = doc_lower[idx - 1]
                    if prev_ch in ascii_tok or (
                        prev_ch > "\x7f" and _is_boundary_token_char(prev_ch)
                    ):
                        continue
                if end < doc_len:
                    next_ch = doc_lower[end]
                    if next_ch in ascii_tok or (
                        next_ch > "\x7f" and _is_boundary_token_char(next_ch)
                    ):
                        if not allow_plural:
                            continue
                        if next_ch == "s" and (
                            end + 1 == doc_len
                            or not (
                                doc_lower[end + 1] in ascii_tok
                                or (
                                    doc_lower[end + 1] > "\x7f"
                                    and _is_boundary_token_char(doc_lower[end + 1])
                                )
                            )
                        ):
                            pass
                        elif (
                            next_ch == "e"
                            and end + 1 < doc_len
                            and doc_lower[end + 1] == "s"
                            and (
                                end + 2 == doc_len
                                or not (
                                    doc_lower[end + 2] in ascii_tok
                                    or (
                                        doc_lower[end + 2] > "\x7f"
                                        and _is_boundary_token_char(doc_lower[end + 2])
                                    )
                                )
                            )
                        ):
                            pass
                        else:
                            continue

                while c_idx < n_chunks and chunk_ends[c_idx] <= idx:
                    c_idx += 1
                k = c_idx
                while k < n_chunks and chunk_starts[k] <= idx:
                    per_chunk[k] = per_chunk.get(k, 0) + 1
                    k += 1
                if max_df_cap is not None and len(per_chunk) > max_df_cap:
                    capped = True
                    break
            if capped:
                break

        if capped:
            term_capped[t_idx] = True
            term_df[t_idx] = len(per_chunk)
            continue

        term_df[t_idx] = len(per_chunk)
        for c_key, tf_val in per_chunk.items():
            slot = chunk_term_tf.get(c_key)
            if slot is None:
                chunk_term_tf[c_key] = {t_idx: tf_val}
            else:
                slot[t_idx] = tf_val

    return chunk_term_tf, term_df, term_capped


def _compute_okapi_contributions(
    chunk_term_tf: dict[int, dict[int, int]],
    term_df: list[int],
    terms: Sequence[_QueryTerm],
    chunk_starts: list[int],
    chunk_ends: list[int],
    *,
    weight_scale: float = 1.0,
) -> dict[int, dict[int, float]]:
    """Compute per-chunk Okapi term-frequency / inverse-document-frequency contributions."""
    n_chunks = len(chunk_starts)
    if n_chunks == 0 or not chunk_term_tf:
        return {}
    avgdl = sum(chunk_ends[i] - chunk_starts[i] for i in range(n_chunks)) / n_chunks
    if avgdl <= 0.0:
        avgdl = 1.0

    idfs = [
        math.log(1.0 + (n_chunks - df + 0.5) / (df + 0.5)) if df > 0 else 0.0
        for df in term_df
    ]
    term_sat = _OKAPI_TERM_SATURATION
    len_norm = _OKAPI_LENGTH_NORM
    contrib: dict[int, dict[int, float]] = {}

    for c_idx, tf_map in chunk_term_tf.items():
        dl = max(1, chunk_ends[c_idx] - chunk_starts[c_idx])
        norm = term_sat * (1.0 - len_norm + len_norm * (dl / avgdl))
        scores: dict[int, float] = {}
        for t_idx, tf_val in tf_map.items():
            idf = idfs[t_idx]
            if idf <= 0.0:
                continue
            tf_part = (tf_val * (term_sat + 1.0)) / (tf_val + norm)
            scores[t_idx] = weight_scale * terms[t_idx].weight * idf * tf_part
        if scores:
            contrib[c_idx] = scores

    return contrib


def _select_submodular_chunks(
    contrib: dict[int, dict[int, float]],
    chunk_starts: list[int],
    chunk_ends: list[int],
    *,
    char_budget: int,
    already_selected: set[int],
    already_covered_spans: list[tuple[int, int]],
    hop: int,
    cover_counts: dict[int, int] | None = None,
) -> list[tuple[int, float, int]]:
    """Greedily pick chunks maximizing submodular marginal query-term coverage."""
    if not contrib or char_budget <= 0:
        return []

    base_totals: dict[int, float] = {}
    per_term_best: dict[int, list[tuple[float, int]]] = {}
    for c_idx, t_scores in contrib.items():
        if c_idx in already_selected:
            continue
        base_totals[c_idx] = sum(t_scores.values())
        for t_idx, val in t_scores.items():
            per_term_best.setdefault(t_idx, []).append((val, c_idx))

    if not base_totals:
        return []

    # Bound greedy pool while guaranteeing top hits for every matched query term.
    pool: set[int] = set(
        sorted(base_totals, key=lambda c: (-base_totals[c], chunk_starts[c]))[:256]
    )
    for entries in per_term_best.values():
        entries.sort(key=lambda pair: (-pair[0], chunk_starts[pair[1]]))
        for _val, c_idx in entries[:16]:
            pool.add(c_idx)

    counts = cover_counts if cover_counts is not None else {}
    selected: list[tuple[int, float, int]] = []
    spans = list(already_covered_spans)
    used_chars = 0

    def _incremental_chars(lo: int, hi: int) -> int:
        # Compute characters in [lo, hi) not yet covered by spans.
        rem_lo, rem_hi = lo, hi
        overlaps: list[tuple[int, int]] = []
        for s_lo, s_hi in spans:
            if s_hi <= rem_lo or s_lo >= rem_hi:
                continue
            overlaps.append((max(rem_lo, s_lo), min(rem_hi, s_hi)))
        if not overlaps:
            return hi - lo
        overlaps.sort()
        covered = 0
        cur_lo, cur_hi = overlaps[0]
        for o_lo, o_hi in overlaps[1:]:
            if o_lo <= cur_hi:
                cur_hi = max(cur_hi, o_hi)
            else:
                covered += cur_hi - cur_lo
                cur_lo, cur_hi = o_lo, o_hi
        covered += cur_hi - cur_lo
        return max(0, (hi - lo) - covered)

    while pool and used_chars < char_budget:
        best_c: int | None = None
        best_marginal = -1.0
        best_base = -1.0
        for c_idx in pool:
            marginal = 0.0
            for t_idx, val in contrib[c_idx].items():
                seen = counts.get(t_idx, 0)
                marginal += val / (1.0 + seen)
            base_val = base_totals[c_idx]
            if (
                marginal > best_marginal + 1e-12
                or (
                    abs(marginal - best_marginal) <= 1e-12
                    and (
                        base_val > best_base + 1e-12
                        or (
                            abs(base_val - best_base) <= 1e-12
                            and best_c is not None
                            and chunk_starts[c_idx] < chunk_starts[best_c]
                        )
                    )
                )
            ):
                best_c = c_idx
                best_marginal = marginal
                best_base = base_val

        if best_c is None or best_marginal <= 0.0:
            break

        pool.remove(best_c)
        c_lo, c_hi = chunk_starts[best_c], chunk_ends[best_c]
        inc = _incremental_chars(c_lo, c_hi)
        if inc == 0:
            continue
        if used_chars + inc > char_budget and selected:
            # Skip oversized chunks when budget is nearly full; stop once very tight.
            if char_budget - used_chars < 120:
                break
            continue

        selected.append((best_c, best_marginal, hop))
        already_selected.add(best_c)
        spans.append((c_lo, c_hi))
        used_chars += inc
        for t_idx in contrib[best_c]:
            counts[t_idx] = counts.get(t_idx, 0) + 1

    return selected


def _iter_proper_phrases(text: str) -> list[str]:
    """Extract 2-3 word capitalized Unicode proper-noun phrases."""
    phrases: list[str] = []
    run: list[str] = []
    prev_end = -1
    for match in _SIMPLE_TOKEN_RE.finditer(text):
        tok = match.group(0)
        start = match.start()
        is_cap_word = (
            not _is_cjk_char(tok[0])
            and _is_alpha_word(tok)
            and sum(1 for ch in tok if ch.isalpha()) >= 3
            and tok[0].isupper()
            and tok[1:].islower()
        )
        if not is_cap_word:
            if len(run) >= 2:
                phrases.append(" ".join(run))
            run = []
            prev_end = -1
            continue
        if run:
            gap = text[prev_end:start]
            if gap and gap.isspace() and len(run) < 3:
                run.append(tok)
                prev_end = match.end()
                continue
            if len(run) >= 2:
                phrases.append(" ".join(run))
            run = [tok]
            prev_end = match.end()
        else:
            run = [tok]
            prev_end = match.end()
    if len(run) >= 2:
        phrases.append(" ".join(run))
    return phrases


def _extract_expansion_candidates(
    document: str,
    seed_chunk_indices: Sequence[int],
    chunk_starts: list[int],
    chunk_ends: list[int],
    existing_keys: set[str],
    *,
    shortlist_limit: int,
) -> list[_QueryTerm]:
    """Extract distinctive rare terms, identifiers, and proper names from top seed chunks."""
    seed_texts: list[str] = []
    total_chars = 0
    for c_idx in seed_chunk_indices:
        chunk_text = document[chunk_starts[c_idx] : chunk_ends[c_idx]]
        seed_texts.append(chunk_text)
        total_chars += len(chunk_text)
        if total_chars >= 4800:
            break
    if not seed_texts:
        return []

    combined = "\n".join(seed_texts)
    candidates: dict[str, tuple[float, _QueryTerm]] = {}

    def _consider(
        key: str,
        needles: tuple[str, ...],
        priority: float,
        allow_plural: bool,
        require_boundaries: bool = True,
    ) -> None:
        if not key or key in existing_keys or key in _STOPWORDS:
            return
        if any(n in existing_keys for n in needles):
            return
        cur = candidates.get(key)
        term = _QueryTerm(
            key=key,
            needles=needles,
            weight=min(1.5, priority),
            allow_plural_suffix=allow_plural,
            require_boundaries=require_boundaries,
        )
        if cur is None or priority > cur[0]:
            candidates[key] = (priority, term)

    # 1. Structured identifiers, codes, hyphenated/underscored names.
    for match in _COMPOUND_TOKEN_RE.finditer(combined):
        raw = match.group(0)
        low = _safe_lower(raw)
        if len(low) < 4 or low.replace(".", "").replace(":", "").isdigit():
            continue
        has_alpha = any(ch.isalpha() for ch in low)
        if not has_alpha:
            continue
        key = low if low.isascii() else unicodedata.normalize("NFC", low)
        _consider(key, _with_unicode_forms((low,)), 1.55, False)

    # 2. Multi-word capitalized proper-noun phrases (e.g., person/place/project names).
    for phrase in _iter_proper_phrases(combined):
        parts = phrase.split()
        if any(_safe_lower(p) in _STOPWORDS for p in parts):
            continue
        low = _safe_lower(phrase)
        if len(low) >= 6:
            key = low if low.isascii() else unicodedata.normalize("NFC", low)
            _consider(key, _with_unicode_forms((low,)), 1.50, False)

    # 3. Single identifiers, acronyms, CamelCase, mid-sentence proper nouns, CJK runs, and rare words.
    match_keys = [k for k in existing_keys if len(k) >= 2 or (k and _is_cjk_char(k[0]))]
    matched_lines_lower: list[str] = []
    for line in combined.splitlines():
        line_low = _safe_lower(line)
        if any(k in line_low for k in match_keys):
            matched_lines_lower.append(line_low)
    matched_context = "\n".join(matched_lines_lower)

    freq_in_seed: dict[str, int] = {}
    cjk_freq: dict[str, int] = {}
    short_cjk_runs: set[str] = set()
    token_records: list[tuple[str, str, bool]] = []
    prev_end_sent = True
    for match in _SIMPLE_TOKEN_RE.finditer(combined):
        raw = match.group(0)
        start = match.start()
        if start > 0:
            gap = combined[max(0, start - 3) : start]
            prev_end_sent = any(ch in ".!?。！？؟\n" for ch in gap)
        if _is_cjk_char(raw[0]):
            if len(raw) >= 2:
                if len(raw) <= 4:
                    short_cjk_runs.add(raw)
                for gram in _cjk_ngrams(raw):
                    cjk_freq[gram] = cjk_freq.get(gram, 0) + 1
            continue
        if raw.lower().endswith("'s") and len(raw) > 2:
            raw = raw[:-2]
        low = _safe_lower(raw)
        if len(low) < 3 or low in _STOPWORDS:
            continue
        freq_in_seed[low] = freq_in_seed.get(low, 0) + 1
        token_records.append((raw, low, prev_end_sent))

    for raw, low, at_sent_start in token_records:
        has_digit = any(ch.isdigit() for ch in low)
        has_alpha = any(ch.isalpha() for ch in low)
        if has_digit and has_alpha and len(low) >= 3:
            key = low if low.isascii() else unicodedata.normalize("NFC", low)
            _consider(key, _with_unicode_forms((low,)), 1.45, False)
        elif has_digit:
            if len(low) >= 4:
                _consider(low, (low,), 1.25, False)
        else:
            is_acronym = len(raw) >= 2 and raw.isupper()
            is_camel = any(c.isupper() for c in raw[1:])
            is_proper = (not at_sent_start) and raw[0].isupper() and len(raw) >= 3
            is_caseless_script = has_alpha and not any(c.isupper() or c.islower() for c in raw)
            if is_acronym or is_camel:
                key = low if low.isascii() else unicodedata.normalize("NFC", low)
                _consider(key, _with_unicode_forms((low,)), 1.40, False)
            elif is_proper:
                needles, allow_plural = _needles_for_word(low)
                key = _canonical_word_key(low, needles)
                _consider(key, needles, 1.32, allow_plural)
            elif is_caseless_script and low in matched_context:
                needles, _ = _needles_for_word(low)
                key = _canonical_word_key(low, needles)
                _consider(key, needles, 1.30, False)
            elif len(low) >= 6 or (is_caseless_script and len(low) >= 4):
                needles, allow_plural = _needles_for_word(low)
                key = _canonical_word_key(low, needles)
                bonus = min(0.15, 0.05 * (freq_in_seed.get(low, 1) - 1))
                _consider(key, needles, 1.0 + bonus, allow_plural)

    for gram, freq in cjk_freq.items():
        in_matched = bool(matched_context) and gram in matched_context
        if in_matched:
            priority = 1.32 if gram in short_cjk_runs else 1.28
        elif gram in short_cjk_runs:
            priority = 1.20
        else:
            priority = 1.0 + min(0.15, 0.05 * (freq - 1))
        _consider(gram, (gram,), priority, False, require_boundaries=False)

    ranked = sorted(
        candidates.values(),
        key=lambda item: (-item[0], -len(item[1].key), item[1].key),
    )
    return [term for _, term in ranked[:shortlist_limit]]


def _expand_span_boundaries(
    document: str,
    start: int,
    end: int,
    pad: int,
) -> tuple[int, int]:
    """Expand ``[start, end)`` by up to ``pad`` chars to clean line/sentence/word boundaries."""
    doc_len = len(document)
    if pad <= 0:
        return max(0, start), min(doc_len, end)

    lo_target = max(0, start - pad)
    if lo_target == 0:
        new_start = 0
    else:
        nl = document.rfind("\n", lo_target, start)
        if nl != -1:
            new_start = nl + 1
        else:
            sent = -1
            sent_skip = 0
            for sep, skip in (
                (". ", 2),
                ("! ", 2),
                ("? ", 2),
                ("؟ ", 2),
                ("。", 1),
                ("！", 1),
                ("？", 1),
            ):
                found = document.rfind(sep, lo_target, start)
                if found > sent:
                    sent = found
                    sent_skip = skip
            if sent != -1:
                new_start = sent + sent_skip
            else:
                sp = document.find(" ", lo_target, start)
                new_start = sp + 1 if sp != -1 else lo_target

    hi_target = min(doc_len, end + pad)
    if hi_target == doc_len:
        new_end = doc_len
    else:
        nl = document.find("\n", end, hi_target)
        if nl != -1:
            new_end = nl
        else:
            sent = -1
            for sep in (". ", "! ", "? ", "؟ ", "。", "！", "？"):
                found = document.find(sep, end, hi_target)
                if found != -1 and (sent == -1 or found < sent):
                    sent = found
            if sent != -1:
                new_end = sent + 1
            else:
                sp = document.rfind(" ", end, hi_target)
                new_end = sp if sp != -1 else hi_target

    return max(0, new_start), min(doc_len, max(new_start, new_end))


def _merge_spans(
    spans: Sequence[tuple[int, int, float, int]],
    *,
    merge_gap: int = 24,
) -> list[tuple[int, int, float, int]]:
    """Sort spans chronologically and merge overlapping or nearly adjacent spans."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda item: (item[0], item[1]))
    merged: list[tuple[int, int, float, int]] = [ordered[0]]
    for start, end, score, hop in ordered[1:]:
        p_start, p_end, p_score, p_hop = merged[-1]
        if start <= p_end + merge_gap:
            merged[-1] = (p_start, max(p_end, end), max(p_score, score), min(p_hop, hop))
        else:
            merged.append((start, end, score, hop))
    return merged


def _enforce_span_budget(
    document: str,
    selected: Sequence[tuple[int, float, int]],
    chunk_starts: list[int],
    chunk_ends: list[int],
    *,
    context_pad_chars: int,
    max_chars: int,
) -> list[RetrievedPassage]:
    """Expand, merge, and strictly cap selected chunks to ``max_chars`` in document order."""
    if not selected:
        return []

    pad_trials = [context_pad_chars]
    if context_pad_chars > 0:
        half = context_pad_chars // 2
        if half > 0:
            pad_trials.append(half)
        pad_trials.append(0)

    merged: list[tuple[int, int, float, int]] = []
    for pad in pad_trials:
        expanded = [
            (*_expand_span_boundaries(document, chunk_starts[c], chunk_ends[c], pad), score, hop)
            for c, score, hop in selected
        ]
        merged = _merge_spans(expanded)
        if sum(end - start for start, end, _, _ in merged) <= max_chars:
            return [
                RetrievedPassage(
                    start=start,
                    end=end,
                    text=document[start:end],
                    score=score,
                    hop=hop,
                )
                for start, end, score, hop in merged
            ]

    # Still above max_chars even with pad=0: keep highest-scoring spans strictly within budget.
    prioritized = sorted(merged, key=lambda item: (-item[2], item[3], item[0]))
    kept: list[tuple[int, int, float, int]] = []
    remaining = max_chars
    for start, end, score, hop in prioritized:
        if remaining <= 0:
            break
        span_len = end - start
        if span_len <= remaining:
            kept.append((start, end, score, hop))
            remaining -= span_len
        elif not kept or remaining >= 120:
            cut = start + remaining
            sp = document.rfind(" ", start + max(1, remaining // 2), cut)
            if sp > start:
                cut = sp
            if cut > start:
                kept.append((start, cut, score, hop))
                remaining -= cut - start

    kept.sort(key=lambda item: item[0])
    return [
        RetrievedPassage(start=start, end=end, text=document[start:end], score=score, hop=hop)
        for start, end, score, hop in kept
    ]


def _fallback_head_middle_tail(document: str, max_chars: int) -> list[RetrievedPassage]:
    """Return evenly spaced head, middle, and tail excerpts within ``max_chars``."""
    doc_len = len(document)
    if doc_len == 0 or max_chars <= 0:
        return []
    if doc_len <= max_chars or max_chars < 30:
        end = min(doc_len, max_chars)
        return [RetrievedPassage(start=0, end=end, text=document[:end], score=0.0, hop=0)]

    slice_len = max_chars // 3
    rem = max_chars - slice_len * 3
    head_len = slice_len + (1 if rem >= 1 else 0)
    mid_len = slice_len + (1 if rem >= 2 else 0)
    tail_len = slice_len

    head_end = min(doc_len, head_len)
    sp = document.rfind(" ", max(1, head_end - 40), head_end)
    if sp > 0:
        head_end = sp

    mid_start = max(head_end, (doc_len - mid_len) // 2)
    if mid_start > head_end:
        sp_m = document.find(" ", mid_start, min(doc_len, mid_start + 40))
        if sp_m != -1 and sp_m + 1 < doc_len:
            mid_start = sp_m + 1
    mid_end = min(doc_len, mid_start + mid_len)
    if mid_end < doc_len:
        sp_me = document.rfind(" ", max(mid_start + 1, mid_end - 40), mid_end)
        if sp_me > mid_start:
            mid_end = sp_me

    tail_start = max(mid_end, doc_len - tail_len)
    if tail_start > mid_end:
        sp_t = document.find(" ", tail_start, min(doc_len, tail_start + 40))
        if sp_t != -1 and sp_t + 1 < doc_len:
            tail_start = sp_t + 1
    tail_end = doc_len

    raw_spans = [(0, head_end, 0.0, 0)]
    if mid_end > mid_start:
        raw_spans.append((mid_start, mid_end, 0.0, 0))
    if tail_end > tail_start:
        raw_spans.append((tail_start, tail_end, 0.0, 0))

    merged = _merge_spans(raw_spans, merge_gap=0)
    result: list[RetrievedPassage] = []
    remaining = max_chars
    for start, end, score, hop in merged:
        if remaining <= 0:
            break
        actual_end = min(end, start + remaining)
        if actual_end > start:
            result.append(
                RetrievedPassage(
                    start=start,
                    end=actual_end,
                    text=document[start:actual_end],
                    score=score,
                    hop=hop,
                )
            )
            remaining -= actual_end - start
    return result


def retrieve_passages(
    document: str,
    query: str,
    *,
    max_chars: int = 12_000,
    chunk_chars: int = 750,
    overlap_chars: int = 150,
    context_pad_chars: int = 160,
    expand_hops: int = 1,
    max_expansion_terms: int = 8,
) -> tuple[list[RetrievedPassage], bool]:
    """Retrieve relevant passages from ``document`` in chronological order within ``max_chars``.

    Scales linearly to multi-megabyte documents by scanning only extracted query terms with
    C-level substring search, scoring chunks via Okapi term-frequency / inverse-document-frequency
    ranking with submodular diminishing coverage, and optionally running bounded multi-hop
    associative expansion from top initial passages.
    """
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be an integer >= 1")
    if isinstance(chunk_chars, bool) or not isinstance(chunk_chars, int) or chunk_chars < 1:
        raise ValueError("chunk_chars must be an integer >= 1")
    if isinstance(overlap_chars, bool) or not isinstance(overlap_chars, int) or overlap_chars < 0:
        raise ValueError("overlap_chars must be an integer >= 0")
    if overlap_chars >= chunk_chars:
        raise ValueError("overlap_chars must be < chunk_chars")
    if (
        isinstance(context_pad_chars, bool)
        or not isinstance(context_pad_chars, int)
        or context_pad_chars < 0
    ):
        raise ValueError("context_pad_chars must be an integer >= 0")
    if isinstance(expand_hops, bool) or not isinstance(expand_hops, int) or expand_hops < 0:
        raise ValueError("expand_hops must be an integer >= 0")
    if (
        isinstance(max_expansion_terms, bool)
        or not isinstance(max_expansion_terms, int)
        or max_expansion_terms < 0
    ):
        raise ValueError("max_expansion_terms must be an integer >= 0")

    if not document:
        return [], False
    if len(document) <= max_chars:
        return [RetrievedPassage(start=0, end=len(document), text=document, score=1.0, hop=0)], True

    query_terms = _extract_query_terms(query)
    if not query_terms:
        return _fallback_head_middle_tail(document, max_chars), False

    chunk_starts, chunk_ends = _build_chunks(document, chunk_chars, overlap_chars)
    doc_lower = _safe_lower(document)

    chunk_term_tf, term_df, _capped = _scan_terms_into_chunks(
        doc_lower, chunk_starts, chunk_ends, query_terms
    )
    if not chunk_term_tf:
        return _fallback_head_middle_tail(document, max_chars), False

    primary_contrib = _compute_okapi_contributions(
        chunk_term_tf, term_df, query_terms, chunk_starts, chunk_ends, weight_scale=1.0
    )
    if not primary_contrib:
        return _fallback_head_middle_tail(document, max_chars), False

    will_expand = expand_hops >= 1 and max_expansion_terms > 0 and max_chars >= chunk_chars * 2
    primary_budget = (
        max(chunk_chars, int(max_chars * (1.0 - _EXPANSION_BUDGET_FRACTION)))
        if will_expand
        else max_chars
    )

    already_selected: set[int] = set()
    covered_spans: list[tuple[int, int]] = []
    primary_cover_counts: dict[int, int] = {}

    primary_selected = _select_submodular_chunks(
        primary_contrib,
        chunk_starts,
        chunk_ends,
        char_budget=primary_budget,
        already_selected=already_selected,
        already_covered_spans=covered_spans,
        hop=0,
        cover_counts=primary_cover_counts,
    )
    if not primary_selected:
        return _fallback_head_middle_tail(document, max_chars), False

    all_selected: list[tuple[int, float, int]] = list(primary_selected)
    for c_idx, _, _ in primary_selected:
        covered_spans.append((chunk_starts[c_idx], chunk_ends[c_idx]))

    used_chars = sum(
        end - start
        for start, end, _, _ in _merge_spans(
            [(chunk_starts[c], chunk_ends[c], s, h) for c, s, h in all_selected],
            merge_gap=0,
        )
    )

    # Bounded associative multi-hop expansion passes.
    if will_expand:
        primary_has_more = any(c not in already_selected for c in primary_contrib)
        expansion_budget_cap = (
            max(chunk_chars, int(max_chars * _EXPANSION_BUDGET_FRACTION))
            if primary_has_more
            else max(chunk_chars, max_chars - used_chars)
        )
        expansion_used = 0
        existing_keys: set[str] = set()
        for qt in query_terms:
            existing_keys.add(qt.key)
            existing_keys.update(qt.needles)

        n_chunks = len(chunk_starts)
        max_df_cap = min(max(6, int(n_chunks * 0.15)), 500)
        seed_chunks = [c for c, _, _ in primary_selected[:6]]

        for hop in range(1, expand_hops + 1):
            rem_exp = min(expansion_budget_cap - expansion_used, max_chars - used_chars)
            if rem_exp < min(200, chunk_chars // 2) or not seed_chunks:
                break

            shortlist = _extract_expansion_candidates(
                document,
                seed_chunks,
                chunk_starts,
                chunk_ends,
                existing_keys,
                shortlist_limit=max(16, max_expansion_terms * 2),
            )
            if not shortlist:
                break

            exp_tf, exp_df, exp_capped = _scan_terms_into_chunks(
                doc_lower,
                chunk_starts,
                chunk_ends,
                shortlist,
                max_df_cap=max_df_cap,
            )

            # Retain only rare terms that appear outside the already-selected chunks.
            outside_counts = [0] * len(shortlist)
            for c_idx, tf_map in exp_tf.items():
                if c_idx in already_selected:
                    continue
                for t_idx in tf_map:
                    outside_counts[t_idx] += 1

            ranked_exp: list[tuple[float, int]] = []
            for t_idx, term in enumerate(shortlist):
                df = exp_df[t_idx]
                if exp_capped[t_idx] or df == 0 or outside_counts[t_idx] == 0:
                    continue
                idf = math.log(1.0 + (n_chunks - df + 0.5) / (df + 0.5))
                ranked_exp.append((term.weight * idf, t_idx))

            if not ranked_exp:
                break

            ranked_exp.sort(key=lambda pair: (-pair[0], shortlist[pair[1]].key))
            chosen_indices = [t_idx for _, t_idx in ranked_exp[:max_expansion_terms]]
            chosen_terms = [shortlist[t_idx] for t_idx in chosen_indices]
            remap = {old_idx: new_idx for new_idx, old_idx in enumerate(chosen_indices)}

            for qt in chosen_terms:
                existing_keys.add(qt.key)
                existing_keys.update(qt.needles)

            filtered_tf: dict[int, dict[int, int]] = {}
            for c_idx, tf_map in exp_tf.items():
                if c_idx in already_selected:
                    continue
                mapped = {remap[t_idx]: count for t_idx, count in tf_map.items() if t_idx in remap}
                if mapped:
                    filtered_tf[c_idx] = mapped
            filtered_df = [exp_df[t_idx] for t_idx in chosen_indices]

            exp_contrib = _compute_okapi_contributions(
                filtered_tf,
                filtered_df,
                chosen_terms,
                chunk_starts,
                chunk_ends,
                weight_scale=_EXPANSION_WEIGHT**hop,
            )
            hop_selected = _select_submodular_chunks(
                exp_contrib,
                chunk_starts,
                chunk_ends,
                char_budget=rem_exp,
                already_selected=already_selected,
                already_covered_spans=covered_spans,
                hop=hop,
            )
            if not hop_selected:
                break

            all_selected.extend(hop_selected)
            for c_idx, _, _ in hop_selected:
                covered_spans.append((chunk_starts[c_idx], chunk_ends[c_idx]))
            new_used = sum(
                end - start
                for start, end, _, _ in _merge_spans(
                    [(chunk_starts[c], chunk_ends[c], s, h) for c, s, h in all_selected],
                    merge_gap=0,
                )
            )
            expansion_used += max(0, new_used - used_chars)
            used_chars = new_used
            seed_chunks = [c for c, _, _ in hop_selected[:4]]

        # Backfill any unused budget from remaining primary matches.
        if used_chars < max_chars - min(200, chunk_chars // 2):
            backfill = _select_submodular_chunks(
                primary_contrib,
                chunk_starts,
                chunk_ends,
                char_budget=max_chars - used_chars,
                already_selected=already_selected,
                already_covered_spans=covered_spans,
                hop=0,
                cover_counts=primary_cover_counts,
            )
            if backfill:
                all_selected.extend(backfill)

    passages = _enforce_span_budget(
        document,
        all_selected,
        chunk_starts,
        chunk_ends,
        context_pad_chars=context_pad_chars,
        max_chars=max_chars,
    )
    if not passages:
        return _fallback_head_middle_tail(document, max_chars), False
    return passages, True


# ---------------------------------------------------------------------------
# Part B: Update-Linked Timestamped Episodic Memory
# ---------------------------------------------------------------------------


@dataclass
class MemoryRecord:
    """One timestamped memory statement with explicit supersession chain links."""

    record_id: int
    turn: int
    timestamp: str
    role: str
    text: str
    preceding_context: str = ""
    subject_key: str | None = None
    status: Literal["active", "superseded"] = "active"
    superseded_by: int | None = None
    supersedes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "record_id": self.record_id,
            "turn": self.turn,
            "timestamp": self.timestamp,
            "role": self.role,
            "text": self.text,
            "preceding_context": self.preceding_context,
            "subject_key": self.subject_key,
            "status": self.status,
            "superseded_by": self.superseded_by,
            "supersedes": self.supersedes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryRecord:
        """Deserialize and validate from a JSON dictionary."""
        if not isinstance(data, dict):
            raise ValueError("MemoryRecord entry must be a JSON object")
        status = data.get("status", "active")
        if status not in ("active", "superseded"):
            raise ValueError(f"Unsupported MemoryRecord status {status!r}")
        record_id = data.get("record_id")
        turn = data.get("turn")
        if isinstance(record_id, bool) or not isinstance(record_id, int) or record_id < 1:
            raise ValueError(f"Invalid record_id: {record_id!r}")
        if isinstance(turn, bool) or not isinstance(turn, int) or turn < 0:
            raise ValueError(f"Invalid turn: {turn!r}")
        superseded_by = data.get("superseded_by")
        if superseded_by is not None and (
            isinstance(superseded_by, bool)
            or not isinstance(superseded_by, int)
            or superseded_by < 1
        ):
            raise ValueError(f"Invalid superseded_by: {superseded_by!r}")
        supersedes = data.get("supersedes")
        if supersedes is not None and (
            isinstance(supersedes, bool) or not isinstance(supersedes, int) or supersedes < 1
        ):
            raise ValueError(f"Invalid supersedes: {supersedes!r}")
        subject_key = data.get("subject_key")
        if subject_key is not None and not isinstance(subject_key, str):
            raise ValueError(f"Invalid subject_key: {subject_key!r}")
        if "text" not in data or not isinstance(data["text"], str):
            raise ValueError(f"Invalid text: {data.get('text')!r}")
        text = data["text"]
        timestamp = data["timestamp"] if "timestamp" in data else ""
        if not isinstance(timestamp, str):
            raise ValueError(f"Invalid timestamp: {timestamp!r}")
        role = data["role"] if "role" in data else "user"
        if not isinstance(role, str):
            raise ValueError(f"Invalid role: {role!r}")
        preceding_context = data["preceding_context"] if "preceding_context" in data else ""
        if not isinstance(preceding_context, str):
            raise ValueError(f"Invalid preceding_context: {preceding_context!r}")
        return cls(
            record_id=record_id,
            turn=turn,
            timestamp=timestamp,
            role=role,
            text=text,
            preceding_context=preceding_context,
            subject_key=subject_key,
            status=status,
            superseded_by=superseded_by,
            supersedes=supersedes,
        )


@dataclass(frozen=True)
class _RecordMeta:
    subject_key: str | None
    assigned_value: str | None
    strict_kv: bool
    subject_terms: frozenset[str]
    index_terms: frozenset[str]
    all_terms: frozenset[str]
    concrete_values: dict[str, frozenset[str]]
    has_update_cue: bool
    is_question: bool
    normalized_text: str


def _utc_timestamp() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _trim_tail_context(text: str, max_chars: int = 240) -> str:
    """Return up to ``max_chars`` from the end of ``text`` cleanly trimmed at a word boundary."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    tail = collapsed[-max_chars:]
    sp = tail.find(" ")
    if sp != -1 and sp < max_chars // 3:
        tail = tail[sp + 1 :]
    return tail.strip()


def _is_speaker_sentence(raw_rhs: str, *, require_terminal_punct: bool = False) -> bool:
    """Return True when ``raw_rhs`` is a natural-language sentence (not a bare KV noun phrase)."""
    rhs = raw_rhs.strip()
    if not rhs:
        return False
    rhs_unquoted = rhs.rstrip("\"'”’」』）》】)]")
    ends_sentence = rhs_unquoted.endswith((".", "!", "?", "。", "！", "？", "؟"))
    if rhs_unquoted.endswith(("。", "！", "？")):
        cjk_count = sum(1 for ch in rhs_unquoted if _is_cjk_char(ch))
        if cjk_count >= 4:
            return True
    if require_terminal_punct and not ends_sentence:
        return False
    words = rhs.split()
    n_words = len(words)
    if n_words < 3:
        return False
    if not ends_sentence:
        if n_words < 4 or _SPEAKER_CLAUSE_RE.search(rhs) is None:
            return False
    alpha_words = 0
    for word in words:
        if "://" in word:
            continue
        cleaned = word.strip("\"'`()[]{}:;.,!?。！？،؛«»“”‘’「」『』（）")
        if cleaned and _is_alpha_word(cleaned.replace("'", "").replace("\u2019", "")):
            alpha_words += 1
    return alpha_words >= 2


def _is_discourse_colon_header(raw_lhs: str, raw_rhs: str) -> bool:
    """Return True when ``raw_lhs: raw_rhs`` is a discourse header rather than a strict KV pair."""
    lhs_clean = raw_lhs.strip()
    lhs_low = _safe_lower(lhs_clean)
    if not lhs_low:
        return False
    lhs_nfc = lhs_low if lhs_low.isascii() else unicodedata.normalize("NFC", lhs_low)
    if lhs_nfc in _DISCOURSE_PREFIXES:
        return True
    lhs_words = lhs_nfc.split()
    last_word = lhs_words[-1].strip("\"'`()[]{}:;.,!?")
    if last_word in _DISCOURSE_COLON_SUFFIX_WORDS and lhs_nfc not in _SINGLE_WORD_KV_KEYS:
        return True
    if _RHS_ASSIGNMENT_CLAUSE_RE.search(raw_rhs):
        return True
    rhs_clean = _LEADING_DISCOURSE_RE.sub("", raw_rhs).strip()
    if _ASSIGN_EQ_RE.match(rhs_clean) is not None:
        return True
    if (
        lhs_nfc not in _SINGLE_WORD_KV_KEYS
        and unicodedata.normalize("NFC", last_word) not in _SINGLE_WORD_KV_KEYS
        and len(lhs_words) <= 2
        and "_" not in lhs_clean
        and not any(ch.isdigit() for ch in lhs_clean)
    ):
        m_nested = _ASSIGN_COLON_RE.match(rhs_clean)
        if m_nested is not None and _safe_lower(m_nested.group(1).strip()) not in (
            "http",
            "https",
            "ftp",
            "mailto",
        ):
            return True
    if len(lhs_words) == 1 and lhs_nfc not in _SINGLE_WORD_KV_KEYS and _is_alpha_word(lhs_clean):
        if lhs_clean[0].isupper() and _is_speaker_sentence(raw_rhs):
            return True
        is_caseless_non_ascii = not lhs_clean.isascii() and not any(
            ch.isupper() or ch.islower() for ch in lhs_clean
        )
        if is_caseless_non_ascii:
            cjk_len = sum(1 for ch in lhs_clean if _is_cjk_char(ch))
            if (cjk_len == 0 or cjk_len <= 4) and _is_speaker_sentence(
                raw_rhs, require_terminal_punct=True
            ):
                return True
    return False


def _strip_discourse_headers(text: str, *, _depth: int = 0) -> str:
    """Strip leading discourse labels and speaker/announcement colon headers up to depth 4."""
    cur = _LEADING_DISCOURSE_RE.sub("", text).strip()
    if _depth >= 4 or not cur:
        return cur
    m_col = _ASSIGN_COLON_RE.match(cur)
    if m_col is not None:
        raw_lhs = m_col.group(1).strip()
        raw_rhs = m_col.group(2).strip()
        if _safe_lower(raw_lhs) not in ("http", "https", "ftp", "mailto") and _is_discourse_colon_header(
            raw_lhs, raw_rhs
        ):
            return _strip_discourse_headers(raw_rhs, _depth=_depth + 1)
    return cur


def _split_sentences(line: str) -> list[str]:
    """Split a single line into sentences across ASCII, Unicode, and CJK scripts."""
    parts: list[str] = []
    start = 0
    line_len = len(line)
    for match in _SENTENCE_BOUNDARY_RE.finditer(line):
        end_pos = match.end()
        if end_pos >= line_len:
            continue
        prev_ch = line[match.start() - 1] if match.start() > 0 else ""
        closing = match.group(1) if match.group(1) is not None else (match.group(2) or "")
        split_at = match.start() + len(closing)
        if prev_ch in "。！？":
            parts.append(line[start:split_at])
            start = end_pos
            continue
        nxt = line[end_pos]
        if nxt.isdigit() or nxt in "\"'([«“„「『（《【" or (nxt.isalpha() and not nxt.islower()):
            parts.append(line[start:split_at])
            start = end_pos
    parts.append(line[start:])
    return parts


def _split_statements(text: str) -> list[str]:
    """Split turn text into clean line/sentence statement units."""
    units: list[str] = []
    for raw_line in text.splitlines():
        line = _BULLET_PREFIX_RE.sub("", raw_line).strip()
        if not line:
            continue
        # Keep structured key=value or key: value lines intact.
        m_col_line = _ASSIGN_COLON_RE.match(line)
        if _ASSIGN_EQ_RE.match(line) or (
            m_col_line is not None
            and not _is_discourse_colon_header(m_col_line.group(1), m_col_line.group(2))
        ):
            units.append(line)
            continue

        parts = _split_sentences(line)
        merged: list[str] = []
        for part in parts:
            piece = part.strip()
            if not piece:
                continue
            if merged and _ABBREV_END_RE.search(merged[-1]):
                merged[-1] = f"{merged[-1]} {piece}"
            else:
                merged.append(piece)
        units.extend(merged)
    return units


def _normalize_subject_key(raw_key: str) -> str | None:
    """Normalize a candidate subject key; return None if too generic or invalid."""
    cleaned = _LEADING_DISCOURSE_RE.sub("", raw_key).strip()
    cleaned = cleaned.strip(" \"'`()[]{}:;.,!?：；。，！？؟「」『』（）")
    cleaned = " ".join(cleaned.split())
    cleaned = _LEADING_DETERMINER_RE.sub("", cleaned).strip()
    low = _safe_lower(cleaned)
    if not low.isascii():
        low = unicodedata.normalize("NFC", low)
    if not low or len(low) < 2 or len(low) > 64:
        return None
    if low in _DISCOURSE_PREFIXES or low in _STOPWORDS:
        return None
    words = low.split()
    if len(words) > 7:
        return None
    if not any(ch.isalpha() for ch in low):
        return None
    return low


def _normalize_value_text(raw_val: str) -> str:
    return " ".join(raw_val.strip().rstrip(".!;,。！？؛،").lower().split())


def _extract_assignment(
    statement: str,
    *,
    _depth: int = 0,
) -> tuple[str | None, str | None, bool]:
    """Extract ``(subject_key, normalized_value, is_strict_kv)`` from ``statement``."""
    stripped = _LEADING_DISCOURSE_RE.sub("", statement).strip()
    if not stripped or stripped.endswith(("?", "？", "؟")):
        return None, None, False

    m_eq = _ASSIGN_EQ_RE.match(stripped)
    if m_eq is not None:
        key = _normalize_subject_key(m_eq.group(1))
        val = _normalize_value_text(m_eq.group(2))
        if key and val:
            return key, val, True

    m_col = _ASSIGN_COLON_RE.match(stripped)
    if m_col is not None:
        raw_lhs = m_col.group(1).strip()
        raw_rhs = m_col.group(2).strip()
        lhs_low = _safe_lower(raw_lhs)
        if lhs_low not in ("http", "https", "ftp", "mailto"):
            if _is_discourse_colon_header(raw_lhs, raw_rhs):
                if _depth < 4 and raw_rhs:
                    return _extract_assignment(raw_rhs, _depth=_depth + 1)
                return None, None, False
            key = _normalize_subject_key(raw_lhs)
            val = _normalize_value_text(raw_rhs)
            if key and val:
                return key, val, True

    m_verb = _ASSIGN_VERB_TO_RE.match(stripped)
    if m_verb is not None:
        raw_subj = _FROM_CLAUSE_RE.sub("", m_verb.group(1)).strip()
        key = _normalize_subject_key(raw_subj)
        val = _normalize_value_text(m_verb.group(2))
        if key and val:
            return key, val, False

    m_now = _ASSIGN_IS_NOW_RE.match(stripped)
    if m_now is not None:
        raw_subj = _FROM_CLAUSE_RE.sub("", m_now.group(1)).strip()
        key = _normalize_subject_key(raw_subj)
        val = _normalize_value_text(m_now.group(2))
        if key and val:
            return key, val, False

    m_cop = _ASSIGN_COPULA_RE.match(stripped)
    if m_cop is not None:
        raw_lhs = m_cop.group(1).strip()
        key = _normalize_subject_key(raw_lhs)
        val = _normalize_value_text(m_cop.group(2))
        if key and val:
            # Plain "X is Y" is treated as an attribute assignment only when X is an
            # attribute-shaped subject (multi-word, definite "the <noun>", possessive, or code
            # identifier), not a bare single entity name like "Alice is an engineer" vs
            # "Alice is in Seattle".
            is_attr = (
                len(key.split()) >= 2
                or "_" in key
                or "-" in key
                or raw_lhs.lower().startswith("the ")
                or bool(_POSSESSIVE_SUBJECT_RE.search(raw_lhs))
            )
            if is_attr:
                return key, val, False

    return None, None, False


def _extract_concrete_values(text: str) -> tuple[dict[str, frozenset[str]], set[str]]:
    """Extract typed concrete values and the lowercase tokens consumed by those values."""
    values: dict[str, set[str]] = {}
    value_tokens: set[str] = set()

    extractors = (
        ("currency", _CURRENCY_RE),
        ("time", _TIME_RE),
        ("date", _DATE_RE),
        ("weekday", _WEEKDAY_RE),
        ("percent", _PERCENT_RE),
        ("identifier", _IDENTIFIER_RE),
        ("number", _NUMBER_RE),
    )

    covered_spans: list[tuple[int, int]] = []

    def _overlaps(lo: int, hi: int) -> bool:
        return any(lo < c_hi and hi > c_lo for c_lo, c_hi in covered_spans)

    for kind, pattern in extractors:
        for match in pattern.finditer(text):
            lo, hi = match.span()
            if kind == "number" and _overlaps(lo, hi):
                continue
            raw = match.group(0)
            norm = " ".join(_safe_lower(raw).split())
            values.setdefault(kind, set()).add(norm)
            covered_spans.append((lo, hi))
            for tok in _SIMPLE_TOKEN_RE.findall(norm):
                value_tokens.add(tok if tok.isascii() else unicodedata.normalize("NFC", tok))
            for tok in _COMPOUND_TOKEN_RE.findall(norm):
                value_tokens.add(tok if tok.isascii() else unicodedata.normalize("NFC", tok))
            value_tokens.add(norm if norm.isascii() else unicodedata.normalize("NFC", norm))

    return {k: frozenset(v) for k, v in values.items() if v}, value_tokens


def _analyze_statement(text: str, *, explicit_subject_key: str | None = None) -> _RecordMeta:
    """Compute reusable metadata for supersession detection and recall."""
    parsed_key, assigned_val, is_strict_kv = _extract_assignment(text)
    subject_key = explicit_subject_key if explicit_subject_key is not None else parsed_key
    body_text = _strip_discourse_headers(text) or text
    all_terms = frozenset(_content_word_set(body_text, exclude_update_cues=True))
    concrete_values, val_tokens = _extract_concrete_values(body_text)
    subject_terms = frozenset(t for t in all_terms if t not in val_tokens)
    if not subject_terms:
        subject_terms = all_terms
    index_terms = subject_terms | concrete_values.get("identifier", frozenset())
    has_cue = bool(_UPDATE_CUE_RE.search(text))
    is_question = text.strip().endswith(("?", "？", "؟"))
    normalized_text = " ".join(text.lower().split())
    return _RecordMeta(
        subject_key=subject_key,
        assigned_value=assigned_val,
        strict_kv=is_strict_kv,
        subject_terms=subject_terms,
        index_terms=index_terms,
        all_terms=all_terms,
        concrete_values=concrete_values,
        has_update_cue=has_cue,
        is_question=is_question,
        normalized_text=normalized_text,
    )


def _starts_with_ambiguous_reference(text: str) -> bool:
    """Return True when ``text`` begins with a pronoun or demonstrative reference."""
    match = _LEADING_WORD_RE.match(text)
    if match is None:
        return False
    return match.group(1).lower() in _AMBIGUOUS_START_WORDS


class EpisodicMemory:
    """Update-linked, timestamped episodic memory store with Okapi recall and JSONL persistence."""

    def __init__(self) -> None:
        self._records: list[MemoryRecord] = []
        self._by_id: dict[int, MemoryRecord] = {}
        self._meta: dict[int, _RecordMeta] = {}
        self._term_df: dict[str, int] = {}
        self._active_count = 0
        self._active_by_subject_key: dict[str, list[MemoryRecord]] = {}
        self._active_by_term: dict[str, set[int]] = {}
        self._next_record_id = 1
        self._last_turn = 0
        self._last_turn_tail = ""

    @property
    def records(self) -> list[MemoryRecord]:
        """Return a shallow list copy of all stored memory records in ingestion order."""
        return list(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def _add_active_index(self, record: MemoryRecord, meta: _RecordMeta) -> None:
        if record.status != "active" or meta.is_question:
            return
        self._active_count += 1
        if meta.subject_key is not None:
            sk_bucket = self._active_by_subject_key.get(meta.subject_key)
            if sk_bucket is None:
                self._active_by_subject_key[meta.subject_key] = [record]
            else:
                sk_bucket.append(record)
        rec_id = record.record_id
        active_by_term = self._active_by_term
        for term in meta.index_terms:
            bucket = active_by_term.get(term)
            if bucket is None:
                active_by_term[term] = {rec_id}
            else:
                bucket.add(rec_id)

    def _remove_active_index(self, record: MemoryRecord, meta: _RecordMeta) -> None:
        if record.status != "active" or meta.is_question:
            return
        self._active_count = max(0, self._active_count - 1)
        if meta.subject_key is not None:
            sk_bucket = self._active_by_subject_key.get(meta.subject_key)
            if sk_bucket is not None:
                remaining = [r for r in sk_bucket if r is not record]
                if remaining:
                    self._active_by_subject_key[meta.subject_key] = remaining
                else:
                    del self._active_by_subject_key[meta.subject_key]
        rec_id = record.record_id
        active_by_term = self._active_by_term
        for term in meta.index_terms:
            bucket = active_by_term.get(term)
            if bucket is not None:
                bucket.discard(rec_id)
                if not bucket:
                    del active_by_term[term]

    def _index_meta(self, record: MemoryRecord, meta: _RecordMeta) -> None:
        self._by_id[record.record_id] = record
        self._meta[record.record_id] = meta
        for term in meta.all_terms:
            self._term_df[term] = self._term_df.get(term, 0) + 1
        if record.status == "active":
            self._add_active_index(record, meta)

    def _find_superseded_target(self, new_meta: _RecordMeta) -> MemoryRecord | None:
        """Identify an existing active record superseded by ``new_meta``, if any."""
        if new_meta.is_question or self._active_count == 0:
            return None

        # (a) O(1) lookup for exact normalized subject_key matches with a changed value.
        if new_meta.subject_key is not None:
            existing_list = self._active_by_subject_key.get(new_meta.subject_key)
            if existing_list:
                existing = existing_list[-1]
                old_meta = self._meta[existing.record_id]
                if old_meta.normalized_text == new_meta.normalized_text:
                    return None
                if (
                    old_meta.assigned_value is not None
                    and new_meta.assigned_value is not None
                    and old_meta.assigned_value == new_meta.assigned_value
                ):
                    return None
                return existing
            # Explicit key=value / key: value records with an unseen key never cross-supersede
            # unrelated natural-language statements.
            if new_meta.strict_kv:
                return None

        # (b) Natural-language update via active-term inverted index.
        if not new_meta.index_terms:
            return None

        total_docs = max(1, len(self._records))

        def _term_idf(term: str) -> float:
            df = self._term_df.get(term, 0)
            return math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))

        active_count = self._active_count
        active_by_term = self._active_by_term
        new_term_idfs = {term: _term_idf(term) for term in new_meta.index_terms}
        total_new_idf = sum(new_term_idfs.values())

        candidate_ids: set[int] = set()
        for term in new_meta.index_terms:
            bucket = active_by_term.get(term)
            if not bucket:
                continue
            bucket_len = len(bucket)
            # Skip ultra-common terms (>50% of active records once >=20 active) so boilerplate
            # words never trigger full scans.
            if active_count >= 20 and bucket_len * 2 > active_count:
                continue
            # When high-IDF distinguishing terms dominate the statement, skip oversized generic
            # buckets whose single-term IDF cannot meet the overlap threshold on its own.
            if (
                bucket_len > 128
                and total_new_idf > 0.0
                and new_term_idfs[term] < 0.20 * total_new_idf
            ):
                continue
            candidate_ids.update(bucket)

        if not candidate_ids:
            return None

        best_candidate: MemoryRecord | None = None
        best_score = 0.0
        by_id = self._by_id
        meta_by_id = self._meta

        for rec_id in candidate_ids:
            rec = by_id[rec_id]
            old_meta = meta_by_id[rec_id]
            if old_meta.is_question or old_meta.normalized_text == new_meta.normalized_text:
                continue

            old_idents = old_meta.concrete_values.get("identifier", frozenset())
            new_idents = new_meta.concrete_values.get("identifier", frozenset())
            shared_idents = old_idents & new_idents
            if old_idents and new_idents and not shared_idents:
                other_kinds = (
                    set(old_meta.concrete_values) | set(new_meta.concrete_values)
                ) - {"identifier"}
                if other_kinds or not new_meta.has_update_cue:
                    continue

            old_subj = old_meta.subject_terms | shared_idents
            new_subj = new_meta.subject_terms | shared_idents
            shared = old_subj & new_subj
            if not shared:
                continue

            overlap_count = len(shared)
            min_len = min(len(old_subj), len(new_subj))
            overlap_ratio = overlap_count / max(1, min_len)

            union_terms = old_subj | new_subj
            shared_idf = sum(_term_idf(t) for t in shared)
            union_idf = sum(_term_idf(t) for t in union_terms)
            weighted_jaccard = shared_idf / union_idf if union_idf > 0.0 else 0.0
            min_idf_denom = min(
                sum(_term_idf(t) for t in old_subj),
                sum(_term_idf(t) for t in new_subj),
            )
            weighted_overlap = shared_idf / min_idf_denom if min_idf_denom > 0.0 else 0.0

            shared_kinds = set(old_meta.concrete_values) & set(new_meta.concrete_values)
            diff_concrete = any(
                old_meta.concrete_values[kind] != new_meta.concrete_values[kind]
                for kind in shared_kinds
            )

            matched = False
            if diff_concrete:
                if old_meta.index_terms == new_meta.index_terms and overlap_count >= 1:
                    matched = True
                elif (
                    overlap_count >= 2
                    and overlap_ratio >= 0.5
                    and (weighted_jaccard >= 0.45 or weighted_overlap >= 0.65)
                ):
                    matched = True
                elif (
                    new_meta.has_update_cue
                    and overlap_count >= 1
                    and overlap_ratio >= 0.5
                    and weighted_overlap >= 0.45
                ):
                    matched = True
            elif new_meta.has_update_cue:
                # Require differing non-shared tail/value content so pure echoes do not supersede.
                old_diff = old_meta.all_terms - new_meta.all_terms
                new_diff = new_meta.all_terms - old_meta.all_terms
                if (old_diff or new_diff) and (
                    (overlap_count >= 2 and overlap_ratio >= 0.5 and weighted_overlap >= 0.5)
                    or (overlap_count >= 1 and overlap_ratio >= 0.5 and weighted_jaccard >= 0.35)
                ):
                    matched = True

            if not matched:
                continue

            score = weighted_jaccard + 0.5 * weighted_overlap + (0.25 if diff_concrete else 0.0)
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12
                and (best_candidate is None or rec.record_id > best_candidate.record_id)
            ):
                best_score = score
                best_candidate = rec

        return best_candidate

    def ingest_turn(
        self,
        text: str,
        *,
        role: str = "user",
        timestamp: str | None = None,
        turn: int | None = None,
    ) -> list[MemoryRecord]:
        """Split ``text`` into statement records, detect supersessions, and store them."""
        if turn is not None and (isinstance(turn, bool) or not isinstance(turn, int) or turn < 0):
            raise ValueError("turn must be a non-negative integer or None")
        if turn is None:
            self._last_turn += 1
            resolved_turn = self._last_turn
        else:
            resolved_turn = turn
            self._last_turn = max(self._last_turn, turn)

        resolved_ts = timestamp if timestamp is not None else _utc_timestamp()
        units = _split_statements(text)
        if not units:
            return []

        created: list[MemoryRecord] = []
        running_prefix = self._last_turn_tail

        for unit in units:
            meta = _analyze_statement(unit)
            target = self._find_superseded_target(meta)
            targets: list[MemoryRecord] = []
            if target is not None:
                target_key = self._meta[target.record_id].subject_key
                if target_key is not None:
                    targets = list(self._active_by_subject_key.get(target_key, ()))
                if target not in targets:
                    targets.append(target)

            rec = MemoryRecord(
                record_id=self._next_record_id,
                turn=resolved_turn,
                timestamp=resolved_ts,
                role=role,
                text=unit,
                preceding_context=_trim_tail_context(running_prefix, 240) if running_prefix else "",
                subject_key=meta.subject_key,
                status="active",
                superseded_by=None,
                supersedes=targets[-1].record_id if targets else None,
            )
            self._next_record_id += 1

            for old in targets:
                self._remove_active_index(old, self._meta[old.record_id])
                old.status = "superseded"
                old.superseded_by = rec.record_id

            self._records.append(rec)
            self._index_meta(rec, meta)
            created.append(rec)
            running_prefix = f"{running_prefix} {unit}".strip() if running_prefix else unit

        self._last_turn_tail = _trim_tail_context(text, 240)
        return created

    def _collect_chain(self, record: MemoryRecord) -> tuple[MemoryRecord | None, list[MemoryRecord]]:
        """Collect ``(active_head, companions)`` along the forward and backward revision chain."""
        visited: set[int] = {record.record_id}

        # Walk forward to active head.
        forward: list[MemoryRecord] = []
        cur = record
        while cur.superseded_by is not None and cur.superseded_by not in visited:
            nxt = self._by_id.get(cur.superseded_by)
            if nxt is None:
                break
            visited.add(nxt.record_id)
            forward.append(nxt)
            cur = nxt

        # Walk backward to prior revisions in the chain.
        backward: list[MemoryRecord] = []
        cur = record
        while cur.supersedes is not None and cur.supersedes not in visited:
            prev = self._by_id.get(cur.supersedes)
            if prev is None:
                break
            visited.add(prev.record_id)
            backward.append(prev)
            cur = prev

        # Only treat the forward terminal as active_head when it is genuinely active.
        active_head: MemoryRecord | None = None
        companions: list[MemoryRecord] = []
        if forward and forward[-1].status == "active":
            active_head = forward[-1]
            companions.extend(reversed(forward[:-1]))
        else:
            companions.extend(reversed(forward))
        companions.extend(backward)
        return active_head, companions

    def _format_single_record(
        self,
        record: MemoryRecord,
        lookup: dict[int, MemoryRecord] | None = None,
    ) -> str:
        if record.status == "superseded":
            sup_rec = (
                self._by_id.get(record.superseded_by)
                if record.superseded_by is not None
                else None
            )
            if sup_rec is None and lookup is not None and record.superseded_by is not None:
                sup_rec = lookup.get(record.superseded_by)
            if sup_rec is not None:
                status_label = f"SUPERSEDED by Turn {sup_rec.turn}"
            else:
                status_label = "SUPERSEDED"
        else:
            status_label = "CURRENT"

        header = f"[Turn {record.turn} | {record.timestamp} | {status_label}]"
        if record.preceding_context.strip() and _starts_with_ambiguous_reference(record.text):
            ctx = _trim_tail_context(record.preceding_context, 240)
            return f"{header} (context: {ctx}) {record.text}"
        return f"{header} {record.text}"

    def format_recalled(self, records: Sequence[MemoryRecord]) -> str:
        """Format recalled records as concise chronological lines with status tags."""
        if not records:
            return ""
        lookup = {r.record_id: r for r in records}
        ordered = sorted(records, key=lambda r: (r.turn, r.record_id))
        return "\n".join(self._format_single_record(r, lookup=lookup) for r in ordered)

    def recall(
        self,
        query: str,
        *,
        max_records: int = 12,
        max_chars: int = 8000,
        exclude_recent_turns: int = 0,
        include_history: bool = True,
    ) -> list[MemoryRecord]:
        """Recall relevant memory records with Okapi + submodular scoring and chain traversal."""
        if isinstance(max_records, bool) or not isinstance(max_records, int) or max_records < 1:
            raise ValueError("max_records must be an integer >= 1")
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
            raise ValueError("max_chars must be an integer >= 1")
        if (
            isinstance(exclude_recent_turns, bool)
            or not isinstance(exclude_recent_turns, int)
            or exclude_recent_turns < 0
        ):
            raise ValueError("exclude_recent_turns must be an integer >= 0")

        if not self._records:
            return []

        if exclude_recent_turns > 0:
            cutoff_turn = self._last_turn - exclude_recent_turns
            candidates = [rec for rec in self._records if rec.turn <= cutoff_turn]
        else:
            candidates = list(self._records)
        if not candidates:
            return []

        query_terms = _extract_query_terms(query)
        if not query_terms:
            return []

        historical_query = bool(_HISTORICAL_CUE_RE.search(query))
        n_docs = len(candidates)
        lowered_texts = [_safe_lower(rec.text) for rec in candidates]
        lowered_ctxs = [
            _safe_lower(rec.preceding_context)
            if (rec.preceding_context and _starts_with_ambiguous_reference(rec.text))
            else ""
            for rec in candidates
        ]
        avgdl = sum(max(1, len(txt)) for txt in lowered_texts) / n_docs

        # Count term frequencies across candidate records.
        rec_tf: dict[int, dict[int, float]] = {}
        term_df = [0] * len(query_terms)

        for t_idx, term in enumerate(query_terms):
            df_count = 0
            for idx, txt in enumerate(lowered_texts):
                tf_main = _count_term_occurrences(txt, term)
                tf_ctx = (
                    0.35 * _count_term_occurrences(lowered_ctxs[idx], term)
                    if lowered_ctxs[idx]
                    else 0.0
                )
                tf_total = tf_main + tf_ctx
                if tf_total > 0.0:
                    df_count += 1
                    rec_tf.setdefault(idx, {})[t_idx] = tf_total
            term_df[t_idx] = df_count

        if not rec_tf:
            return []

        idfs = [
            math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) if df > 0 else 0.0
            for df in term_df
        ]

        term_sat = _OKAPI_TERM_SATURATION
        len_norm = _OKAPI_LENGTH_NORM
        contrib: dict[int, dict[int, float]] = {}
        base_totals: dict[int, float] = {}
        for idx, tf_map in rec_tf.items():
            rec = candidates[idx]
            dl = max(1, len(lowered_texts[idx]))
            norm = term_sat * (1.0 - len_norm + len_norm * (dl / avgdl))
            if historical_query:
                status_mult = 1.15 if rec.status == "superseded" else 1.0
            else:
                status_mult = 1.35 if rec.status == "active" else 0.65
            scores: dict[int, float] = {}
            for t_idx, tf_val in tf_map.items():
                idf = idfs[t_idx]
                if idf <= 0.0:
                    continue
                tf_part = (tf_val * (term_sat + 1.0)) / (tf_val + norm)
                scores[t_idx] = status_mult * query_terms[t_idx].weight * idf * tf_part
            if scores:
                contrib[idx] = scores
                base_totals[idx] = sum(scores.values())

        if not contrib:
            return []

        # Greedy submodular selection with optional revision-chain inclusion.
        remaining_indices = set(contrib)
        selected_ids: set[int] = set()
        selected_records: list[MemoryRecord] = []
        cover_counts: dict[int, int] = {}
        used_chars = 0

        def _line_cost(rec: MemoryRecord) -> int:
            line_len = len(self._format_single_record(rec))
            return line_len + (1 if selected_records else 0)

        while remaining_indices and len(selected_records) < max_records:
            best_idx: int | None = None
            best_marginal = -1.0
            best_base = -1.0
            for idx in remaining_indices:
                marginal = 0.0
                for t_idx, val in contrib[idx].items():
                    seen = cover_counts.get(t_idx, 0)
                    marginal += val / (1.0 + seen)
                base_val = base_totals[idx]
                if (
                    marginal > best_marginal + 1e-12
                    or (
                        abs(marginal - best_marginal) <= 1e-12
                        and (
                            base_val > best_base + 1e-12
                            or (
                                abs(base_val - best_base) <= 1e-12
                                and best_idx is not None
                                and candidates[idx].record_id > candidates[best_idx].record_id
                            )
                        )
                    )
                ):
                    best_idx = idx
                    best_marginal = marginal
                    best_base = base_val

            if best_idx is None or best_marginal <= 0.0:
                break

            remaining_indices.remove(best_idx)
            rec = candidates[best_idx]
            if rec.record_id in selected_ids:
                continue

            # When include_history=True and rec is superseded, check whether its active head
            # fits alongside it so retired facts always bring their current head.
            active_head: MemoryRecord | None = None
            companions: list[MemoryRecord] = []
            if include_history:
                active_head, companions = self._collect_chain(rec)
            required_bundle: list[MemoryRecord] = [rec]
            optional_companions: list[MemoryRecord] = []
            if include_history:
                if (
                    rec.status == "superseded"
                    and active_head is not None
                    and active_head.record_id not in selected_ids
                ):
                    if max_records == 1 and not historical_query:
                        required_bundle = [active_head]
                    elif max_records >= 2:
                        required_bundle.append(active_head)
                        optional_companions = [
                            c for c in companions if c.record_id not in selected_ids
                        ]
                else:
                    optional_companions = [
                        c for c in companions if c.record_id not in selected_ids
                    ]

            bundle_cost = sum(
                len(self._format_single_record(item))
                + (1 if (selected_records or i > 0) else 0)
                for i, item in enumerate(required_bundle)
            )
            if (
                len(selected_records) + len(required_bundle) > max_records
                or used_chars + bundle_cost > max_chars
            ):
                continue

            for item in required_bundle:
                selected_records.append(item)
                selected_ids.add(item.record_id)
            used_chars += bundle_cost

            for t_idx in contrib[best_idx]:
                cover_counts[t_idx] = cover_counts.get(t_idx, 0) + 1

            for comp in optional_companions:
                if len(selected_records) >= max_records:
                    break
                if comp.record_id in selected_ids:
                    continue
                comp_cost = _line_cost(comp)
                if used_chars + comp_cost > max_chars:
                    continue
                selected_records.append(comp)
                selected_ids.add(comp.record_id)
                used_chars += comp_cost

        selected_records.sort(key=lambda r: (r.turn, r.record_id))
        return selected_records

    def save(self, path: str | Path) -> None:
        """Persist all memory records atomically to a UTF-8 JSONL file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = fh.name
                max_rec_turn = max((rec.turn for rec in self._records), default=0)
                for rec in self._records:
                    fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
                if self._last_turn > max_rec_turn:
                    fh.write(
                        json.dumps({"_meta": "state", "last_turn": self._last_turn}) + "\n"
                    )
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    @classmethod
    def load(cls, path: str | Path) -> EpisodicMemory:
        """Load an :class:`EpisodicMemory` instance from a JSONL file written by :meth:`save`."""
        mem = cls()
        source = Path(path)
        with source.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, 1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL on line {line_no} of {source}: {exc}") from exc
                if isinstance(payload, dict) and payload.get("_meta") == "state":
                    raw_last = payload.get("last_turn")
                    if (
                        isinstance(raw_last, bool)
                        or not isinstance(raw_last, int)
                        or raw_last < 0
                    ):
                        raise ValueError(
                            f"Invalid memory state last_turn on line {line_no} of {source}"
                        )
                    mem._last_turn = max(mem._last_turn, raw_last)
                    continue
                rec = MemoryRecord.from_dict(payload)
                if rec.record_id in mem._by_id:
                    raise ValueError(
                        f"Duplicate record_id {rec.record_id} on line {line_no} of {source}"
                    )
                meta = _analyze_statement(rec.text, explicit_subject_key=rec.subject_key)
                mem._records.append(rec)
                mem._index_meta(rec, meta)
                mem._next_record_id = max(mem._next_record_id, rec.record_id + 1)
                mem._last_turn = max(mem._last_turn, rec.turn)
                mem._last_turn_tail = _trim_tail_context(rec.text, 240)
        return mem


def _count_term_occurrences(text_lower: str, term: _QueryTerm) -> int:
    """Count occurrences of ``term`` inside ``text_lower``."""
    text_len = len(text_lower)
    total = 0
    allow_plural = term.allow_plural_suffix
    require_boundaries = term.require_boundaries
    find = text_lower.find

    for needle in term.needles:
        nlen = len(needle)
        if nlen == 0:
            continue
        pos = 0
        if not require_boundaries:
            while True:
                idx = find(needle, pos)
                if idx == -1:
                    break
                pos = idx + nlen
                total += 1
            continue
        while True:
            idx = find(needle, pos)
            if idx == -1:
                break
            end = idx + nlen
            pos = end
            if idx > 0 and _is_boundary_token_char(text_lower[idx - 1]):
                continue
            if end < text_len:
                next_ch = text_lower[end]
                if _is_boundary_token_char(next_ch):
                    if not allow_plural:
                        continue
                    if next_ch == "s" and (
                        end + 1 == text_len or not _is_boundary_token_char(text_lower[end + 1])
                    ):
                        pass
                    elif (
                        next_ch == "e"
                        and end + 1 < text_len
                        and text_lower[end + 1] == "s"
                        and (
                            end + 2 == text_len
                            or not _is_boundary_token_char(text_lower[end + 2])
                        )
                    ):
                        pass
                    else:
                        continue
            total += 1
    return total


@dataclass
class EpisodicTurnResult:
    """Structured result returned by :meth:`EpisodicChatSession.send`."""

    reply: str
    turn: int
    recalled_records: list[MemoryRecord]
    ingested_records: list[MemoryRecord]
    prompt_tokens: int = 0
    completion_tokens: int = 0


class EpisodicChatSession:
    """Bounded-window chat session backed by :class:`EpisodicMemory`.

    Wraps either an OpenAI-compatible client exposing ``_chat_completion_turn`` (such as
    ``LongContextClient``) or any plain callable ``(messages) -> str``.
    """

    def __init__(
        self,
        backend: Callable[[list[dict[str, str]]], str] | Any,
        *,
        memory: EpisodicMemory | None = None,
        system_prompt: str | None = None,
        window_turns: int = 6,
        recall_max_records: int = 12,
        recall_max_chars: int = 8000,
        include_history: bool = True,
        ingest_assistant: bool = False,
        max_tokens: int | None = None,
    ) -> None:
        if not callable(backend) and not callable(getattr(backend, "_chat_completion_turn", None)):
            raise TypeError(
                "backend must be a callable(messages) -> str or a client with "
                "_chat_completion_turn()"
            )
        if isinstance(window_turns, bool) or not isinstance(window_turns, int) or window_turns < 0:
            raise ValueError("window_turns must be an integer >= 0")
        if (
            isinstance(recall_max_records, bool)
            or not isinstance(recall_max_records, int)
            or recall_max_records < 1
        ):
            raise ValueError("recall_max_records must be an integer >= 1")
        if (
            isinstance(recall_max_chars, bool)
            or not isinstance(recall_max_chars, int)
            or recall_max_chars < 1
        ):
            raise ValueError("recall_max_chars must be an integer >= 1")
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
        ):
            raise ValueError("max_tokens must be an integer >= 1 or None")

        self._backend = backend
        self.memory = memory if memory is not None else EpisodicMemory()
        self.system_prompt = system_prompt
        self.window_turns = window_turns
        self.recall_max_records = recall_max_records
        self.recall_max_chars = recall_max_chars
        self.include_history = include_history
        self.ingest_assistant = ingest_assistant
        self.max_tokens = max_tokens
        self._recent_turns: list[tuple[str, str]] = []
        self._turn_count = self.memory._last_turn

    @property
    def turn_count(self) -> int:
        """Return the latest turn number completed in this session."""
        return self._turn_count

    @property
    def recent_turns(self) -> tuple[tuple[str, str], ...]:
        """Return the bounded recent ``(user_message, assistant_reply)`` pairs."""
        return tuple(self._recent_turns)

    def _build_messages(
        self,
        user_message: str,
        recalled_records: Sequence[MemoryRecord],
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        sys_parts: list[str] = []
        if self.system_prompt and self.system_prompt.strip():
            sys_parts.append(self.system_prompt.strip())
        if recalled_records:
            formatted = self.memory.format_recalled(recalled_records)
            sys_parts.append(
                "Recalled memory from prior turns (chronological; prefer CURRENT facts "
                "unless the user asks about prior values):\n"
                f"{formatted}"
            )
        if sys_parts:
            messages.append({"role": "system", "content": "\n\n".join(sys_parts)})

        if self.window_turns > 0:
            for prev_user, prev_assistant in self._recent_turns[-self.window_turns :]:
                messages.append({"role": "user", "content": prev_user})
                messages.append({"role": "assistant", "content": prev_assistant})

        messages.append({"role": "user", "content": user_message})
        return messages

    def send(
        self,
        user_message: str,
        *,
        timestamp: str | None = None,
    ) -> EpisodicTurnResult:
        """Recall relevant memory, run one chat turn, ingest the turn, and return the result."""
        effective_exclude = min(self.window_turns, len(self._recent_turns))
        recalled = self.memory.recall(
            user_message,
            max_records=self.recall_max_records,
            max_chars=self.recall_max_chars,
            exclude_recent_turns=effective_exclude,
            include_history=self.include_history,
        )
        messages = self._build_messages(user_message, recalled)

        prompt_tokens = 0
        completion_tokens = 0
        if callable(self._backend):
            reply = str(self._backend(messages))
        else:
            default_max = getattr(getattr(self._backend, "config", None), "direct_max_tokens", 512)
            eff_max_tokens = self.max_tokens if self.max_tokens is not None else int(default_max)
            turn_res = self._backend._chat_completion_turn(messages, max_tokens=eff_max_tokens)
            reply = str(turn_res.content)
            usage = getattr(turn_res, "usage", None)
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)

        next_turn = max(self._turn_count, self.memory._last_turn) + 1
        self._turn_count = next_turn
        turn_num = next_turn
        resolved_ts = timestamp if timestamp is not None else _utc_timestamp()
        ingested = self.memory.ingest_turn(
            user_message,
            role="user",
            timestamp=resolved_ts,
            turn=turn_num,
        )
        if self.ingest_assistant and reply.strip():
            ingested.extend(
                self.memory.ingest_turn(
                    reply,
                    role="assistant",
                    timestamp=resolved_ts,
                    turn=turn_num,
                )
            )

        if self.window_turns > 0:
            self._recent_turns.append((user_message, reply))
            if len(self._recent_turns) > self.window_turns:
                del self._recent_turns[: -self.window_turns]

        return EpisodicTurnResult(
            reply=reply,
            turn=turn_num,
            recalled_records=recalled,
            ingested_records=ingested,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

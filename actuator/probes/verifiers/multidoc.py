"""Deterministic stdlib-only verifier for multi-document reasoning and RLVR.

Pure Python standard library (zero ML or third-party dependencies). Scores
committed final answers across seven deterministic grading modes while enforcing
strict commitment discipline:

- Strips ``<think>...</think>`` scratchpad traces before grading so intermediate
  work never receives partial credit; unclosed thinking traces score ``0.0``.
- Extracts the single committed final answer from ``<answer>...</answer>`` (or,
  when untagged and allowed, from the final ``Final answer:`` marker or trailing
  answer block/line).
- ``numeric``: compares numeric values across scales (thousand, million, billion,
  trillion), percentages, percentage points, basis points, decimal fractions,
  currency/LaTeX wrappers, accounting negatives, and English number words, while
  strictly enforcing explicit unit or rounding constraints when requested.
- ``set_diff`` (alias ``list``): verifies exact set equality and requested order
  (``ordered_asc``, ``ordered_desc``, ``ordered_exact``, ``unordered``), handling
  honorific/article prefixes and item alias maps.
- ``policy``: verifies binary polarity (``YES`` / ``NO``), exact calendar dates,
  and optional governing section/clause citations.
- ``choice`` (alias ``mcqa_letter``): verifies single-option ``A``/``B``/``C``/``D``
  selections with optional option-text consistency checks.
- ``exact`` (alias ``entity_aliases``) and ``text``: normalizes entity aliases,
  dates, and pure numbers with anti-hedging guards.
- ``unanswerable``: rewards explicit abstention (default canonical token
  ``INSUFFICIENT_INFO``) while rejecting hedged numeric or distractor guesses.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

__all__ = [
    "UNANSWERABLE_CANONICAL",
    "NumericMention",
    "extract_committed_answer",
    "multidoc_reward_fn",
    "score_multidoc_response",
    "validate_multidoc_metadata",
]

UNANSWERABLE_CANONICAL = "INSUFFICIENT_INFO"

_THINK_BLOCK_RE = re.compile(r"<think(?:\s[^>]*)?>.*?</think\s*>", re.IGNORECASE | re.DOTALL)
_OPEN_THINK_RE = re.compile(r"<think\b", re.IGNORECASE)
_CLOSE_THINK_RE = re.compile(r"</think\s*>", re.IGNORECASE)
_END_OPEN_THINK_RE = re.compile(r"<think(?:\s[^>]*)?>\s*$", re.IGNORECASE)
_START_OPEN_THINK_RE = re.compile(r"^\s*<think\b", re.IGNORECASE)
_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_OPEN_ANSWER_RE = re.compile(r"<answer\b", re.IGNORECASE)
_RULE_CITATION_RE = re.compile(
    r"\b(?:section|clause|amendment)\s+[a-z0-9]+(?:\.[a-z0-9]+)*(?:\([a-z0-9]+\))?",
    re.IGNORECASE,
)
_HUGE_DIGITS_RE = re.compile(r"\d{300,}")

_LEADING_ANSWER_PREFIX_RE = re.compile(
    r"^\s*(?P<md>\*\*|__)?(?:final\s+answer|answer|conclusion|result|verdict|determination)"
    r"(?P<md_pre>\*\*|__)?\s*[:\-–—](?P<md_post>\*\*|__)?\s*",
    re.IGNORECASE,
)

_FINAL_ANSWER_MARKER_RE = re.compile(
    r"(?:^|\n)\s*(?P<md>\*\*|__)?final\s+answer(?P<md_pre>\*\*|__)?\s*[:\-–—]"
    r"(?P<md_post>\*\*|__)?\s*",
    re.IGNORECASE,
)

_CHOICE_BARE_LETTER_RE = re.compile(
    r"^\s*(?:(?:option|choice)\s+)?(?:\(([A-Da-d])\)|\[([A-Da-d])\]|([A-Da-d]))[\.\)]?\s*$",
    re.IGNORECASE,
)
_CHOICE_LETTER_WITH_TEXT_RE = re.compile(
    r"^\s*(?:(?:option|choice)\s+)?(?:"
    r"(?:\(([A-Da-d])\)|\[([A-Da-d])\])\s*[:\.\-–—]?\s+"
    r"|([A-Da-d])\s*[:\.\)\-–—]\s*"
    r")(.+?)\s*$",
    re.IGNORECASE | re.DOTALL,
)
_CHOICE_STANDALONE_LETTER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:(?:Option|Choice)\s+)?(?:\(([A-D])\)|\[([A-D])\]|([A-D]))(?![A-Za-z0-9])"
)
_CHOICE_MULTI_OPT_CONJ_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:(?:[Oo]ption|[Cc]hoice)\s+)?(?:\([A-D]\)|\[[A-D]\]|[A-D])"
    r"\s*(?:,|/|&|\b(?:[Aa][Nn][Dd]|[Oo][Rr]|[Pp][Ll][Uu][Ss]|[Vv][Ss]\.?|[Vv][Ee][Rr][Ss][Uu][Ss]|[Nn][Oo][Tt]|[Tt][Hh][Aa][Nn])\b)\s*"
    r"(?:(?:[Oo]ption|[Cc]hoice)\s+)?(?:\([A-D]\)|\[[A-D]\]|[A-D])(?![A-Za-z0-9])"
)
_CHOICE_NON_ARTICLE_AFTER_A = frozenset(
    {
        "is",
        "was",
        "were",
        "will",
        "would",
        "can",
        "could",
        "should",
        "must",
        "may",
        "might",
        "has",
        "have",
        "had",
        "does",
        "do",
        "did",
        "seems",
        "looks",
        "appears",
        "fits",
        "matches",
        "works",
        "wins",
        "beats",
        "outperforms",
        "and",
        "or",
        "not",
        "nor",
        "but",
        "plus",
        "vs",
        "versus",
        "than",
        "only",
        "alone",
        "definitely",
        "clearly",
        "obviously",
        "correctly",
    }
)
_CURRENCY_NORM_MAP: dict[str, str] = {
    "$": "USD",
    "us$": "USD",
    "usd": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "\u20ac": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "\u00a3": "GBP",
    "gbp": "GBP",
    "pound": "GBP",
    "pounds": "GBP",
    "cad": "CAD",
    "aud": "AUD",
}
_ARTICLE_WORD_RE = re.compile(r"\b(?:a|an|the)\b", re.IGNORECASE)

_HEDGE_DISJUNCTION_RE = re.compile(
    r"(?:\beither\b.+\bor\b|\bor\s+alternatively\b|\balternatively\b|\bversus\b|\bvs\.?\b"
    r"|\bcould\s+be\b|\bmight\s+be\b|\bpossibly\b|\bperhaps\b|\buncertain\b"
    r"|\bbetween\s+[^\s]+\s+and\s+[^\s]+)",
    re.IGNORECASE,
)

_ABSTENTION_PATTERNS = (
    re.compile(r"\binsufficient[_\s]+info(?:rmation)?\b", re.IGNORECASE),
    re.compile(r"\bcannot\s+be\s+determined\b", re.IGNORECASE),
    re.compile(r"\bcan\s+not\s+be\s+determined\b", re.IGNORECASE),
    re.compile(r"\bunable\s+to\s+determine\b", re.IGNORECASE),
    re.compile(r"\bnot\s+determinable\b", re.IGNORECASE),
    re.compile(r"\bunanswerable\b", re.IGNORECASE),
    re.compile(
        r"\bconflicting\s+(?:records|figures|documents|sources|values|reports)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\birreconcilable\s+conflict\b", re.IGNORECASE),
    re.compile(r"\bnot\s+enough\s+(?:consistent\s+)?information\b", re.IGNORECASE),
    re.compile(r"\bno\s+definitive\s+answer\b", re.IGNORECASE),
    re.compile(r"\bmissing\s+(?:required\s+)?(?:information|link|record|data)\b", re.IGNORECASE),
)

_EMPTY_LIST_PATTERNS = (
    re.compile(
        r"^(?:none|empty|nil|n/?a|no\s+items?|no\s+qualifying\b.*|no\s+matching\b.*|\[\s*\])$",
        re.IGNORECASE,
    ),
)

_SCALE_MAP: dict[str, tuple[str, float]] = {
    "k": ("thousand", 1e3),
    "thousand": ("thousand", 1e3),
    "thousands": ("thousand", 1e3),
    "m": ("million", 1e6),
    "mn": ("million", 1e6),
    "mm": ("million", 1e6),
    "mln": ("million", 1e6),
    "million": ("million", 1e6),
    "millions": ("million", 1e6),
    "b": ("billion", 1e9),
    "bn": ("billion", 1e9),
    "bln": ("billion", 1e9),
    "billion": ("billion", 1e9),
    "billions": ("billion", 1e9),
    "t": ("trillion", 1e12),
    "tn": ("trillion", 1e12),
    "trillion": ("trillion", 1e12),
    "trillions": ("trillion", 1e12),
}

_UNIT_ALIAS_MAP: dict[str, str] = {
    "": "",
    "none": "",
    "plain": "",
    "raw": "",
    "usd": "",
    "dollars": "",
    "percent": "percent",
    "percentage": "percent",
    "%": "percent",
    "pct": "percent",
    "percentage_points": "percentage_points",
    "percentage points": "percentage_points",
    "percentage point": "percentage_points",
    "pp": "percentage_points",
    "pct pts": "percentage_points",
    "bps": "bps",
    "basis_points": "bps",
    "basis points": "bps",
    "thousand": "thousand",
    "thousands": "thousand",
    "k": "thousand",
    "million": "million",
    "millions": "million",
    "m": "million",
    "mn": "million",
    "billion": "billion",
    "billions": "billion",
    "b": "billion",
    "bn": "billion",
    "trillion": "trillion",
    "trillions": "trillion",
    "t": "trillion",
    "tn": "trillion",
}

_HONORIFICS_AND_ARTICLES = (
    "professor",
    "prof.",
    "prof",
    "doctor",
    "dr.",
    "dr",
    "mr.",
    "mr",
    "mrs.",
    "mrs",
    "ms.",
    "ms",
    "miss",
    "sir",
    "madam",
    "rev.",
    "rev",
    "hon.",
    "hon",
    "capt.",
    "capt",
    "gen.",
    "gen",
    "sen.",
    "sen",
    "rep.",
    "rep",
    "director",
    "chief",
    "the",
    "an",
    "a",
)

_MONTH_NAMES: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_SMALL_NUM_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS_NUM_WORDS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_MAG_NUM_WORDS: dict[str, tuple[str, float]] = {
    "thousand": ("thousand", 1e3),
    "million": ("million", 1e6),
    "billion": ("billion", 1e9),
    "trillion": ("trillion", 1e12),
}

_NEGATIVE_DIR_RE = re.compile(
    r"(?:decrease(?:d)?|decline(?:d)?|drop(?:ped)?|fall|fell|down|loss|deficit|shortfall"
    r"|reduction|negative|minus)\s+(?:of\s+|by\s+)?$",
    re.IGNORECASE,
)

_CONTEXT_REF_PREFIX_RE = re.compile(
    r"(?:\bdocument|\bdoc\.?|\bsection|\bsec\.?|\bclause|\bamendment|\bappendix"
    r"|\btable|\bpage|\bquarter|\bqtr\.?|\bfiscal|\byear|\bfy|\bpart|\bstep|\bhop"
    r"|\breport|\bfiling|\bmemo|\bexhibit|\bschedule|\bline|\bfacility"
    r"|\bin|\bfor|\bsince|\bfrom|\bthrough|\buntil|\bbefore|\bafter)\s+$",
    re.IGNORECASE,
)

_CONTEXT_YEAR_SUFFIX_RE = re.compile(
    r"^\s*(?:quarter|fiscal|annual|report|filing|results|revenue|budget|plan)\b",
    re.IGNORECASE,
)

_DIGIT_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?P<open_paren>\(\s*)?"
    r"(?P<sign>[+\-\u2212\u2013]\s*)?"
    r"(?P<curr_pre>(?:US\$|USD|EUR|GBP|CAD|AUD|[\$\u20ac\u00a3])\s*)?"
    r"(?P<sign_after_curr>[+\-\u2212\u2013]\s*)?"
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+))"
    r"(?:\s*(?P<scale>(?:trillions?|billions?|millions?|thousands?|tn|bn|bln|mn|mln|mm"
    r"|(?<=\d)[kKmMbBtT])(?![A-Za-z])))?"
    r"(?:\s*(?P<unit>(?:percentage\s+points?|pct\.?\s*pts?\.?|basis\s+points?|per\s+cent"
    r"|percent|bps|bp|pp|pts)(?![A-Za-z])|%))?"
    r"(?:\s*(?P<curr_post>(?:USD|EUR|GBP|dollars?|euros?|pounds?)(?![A-Za-z])))?"
    r"(?P<close_paren>\s*\))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NumericMention:
    """Single parsed numeric mention extracted from a candidate answer."""

    raw_text: str
    raw_mantissa: float
    decimal_places: int
    scale_name: str | None
    scale_factor: float
    unit_kind: str  # "percent" | "percentage_points" | "bps" | "plain"
    currency: str | None
    canonical_value: float
    start: int
    end: int


def _result(reward: float, exact_match: bool, format_ok: bool, reason: str) -> dict[str, Any]:
    return {
        "reward": float(reward),
        "exact_match": bool(exact_match),
        "format_ok": bool(format_ok),
        "reason": str(reason),
    }


def _strip_outer_markdown(text: str) -> str:
    s = text.strip()
    while len(s) >= 2 and s[0] == s[-1] and s[0] in ("`", '"', "'"):
        s = s[1:-1].strip()
    if s.startswith("**") and s.endswith("**") and len(s) > 4:
        s = s[2:-2].strip()
    if s.startswith("__") and s.endswith("__") and len(s) > 4:
        s = s[2:-2].strip()
    return s


def _normalize_latex_math(text: str) -> str:
    """Unwrap common LaTeX numeric/text wrappers without disturbing currency signs."""
    s = text
    s = s.replace(r"\%", "%").replace(r"\$", "$")
    s = s.replace(r"\(", " ").replace(r"\)", " ").replace(r"\[", " ").replace(r"\]", " ")
    s = s.replace(r"\,", "").replace(r"\;", " ").replace(r"\ ", " ")
    for _ in range(3):
        updated = re.sub(
            r"\\(?:text|mathrm|mathbf|textbf|operatorname|boxed)\s*\{([^{}]*)\}",
            r"\1",
            s,
        )
        if updated == s:
            break
        s = updated
    # Unwrap paired inline math like $67.5%$ or $0.675$ when closing $ is not followed by a digit.
    s = re.sub(r"\$([^\$]{1,64})\$(?!\d)", r"\1", s)
    return s


def extract_committed_answer(
    response: str,
    *,
    is_list_task: bool = False,
) -> tuple[str, bool, str]:
    """Extract the single committed final answer after stripping ``<think>`` blocks.

    Returns ``(committed_text, has_answer_tag, status_note)``.
    """
    if not isinstance(response, str) or not response.strip():
        return "", False, "empty_response"

    cleaned = _THINK_BLOCK_RE.sub("", response)
    close_matches = list(_CLOSE_THINK_RE.finditer(cleaned))
    if close_matches:
        # Handle orphan </think> (e.g. prompt ended with <think> so completion starts mid-thought).
        cleaned = cleaned[close_matches[-1].end() :]
    if _OPEN_THINK_RE.search(cleaned):
        # Unclosed <think> block: only text before the unclosed tag is outside scratchpad.
        pre_unclosed = _OPEN_THINK_RE.split(cleaned, maxsplit=1)[0]
        if not _ANSWER_TAG_RE.search(pre_unclosed):
            return "", False, "unclosed_think_block"
        cleaned = pre_unclosed

    tag_matches = [m.group(1).strip() for m in _ANSWER_TAG_RE.finditer(cleaned)]
    if tag_matches:
        non_empty = [t for t in tag_matches if t]
        if not non_empty:
            return "", True, "empty_answer_tag"
        norm_unique = {re.sub(r"\s+", " ", _strip_outer_markdown(t)).lower() for t in non_empty}
        if len(norm_unique) > 1:
            return "", False, "multiple_conflicting_answer_tags"
        return _strip_outer_markdown(non_empty[0]), True, "ok_tag"

    if _OPEN_ANSWER_RE.search(cleaned):
        return "", False, "unclosed_answer_tag"

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return "", False, "empty_after_think"

    def _peel_marker_markdown(raw_seg: str, match_obj: re.Match[str]) -> str:
        md_open = match_obj.group("md")
        md_pre = match_obj.group("md_pre")
        md_post = match_obj.group("md_post")
        seg = raw_seg.strip()
        if (not md_open or md_pre) and md_post:
            seg = md_post + seg
        elif md_open and not md_pre and not md_post and seg.endswith(md_open):
            seg = seg[: -len(md_open)].strip()
        return _strip_outer_markdown(seg)

    final_markers = list(_FINAL_ANSWER_MARKER_RE.finditer(cleaned))
    if final_markers:
        extracted_vals: list[str] = []
        for idx, m in enumerate(final_markers):
            end_pos = final_markers[idx + 1].start() if idx + 1 < len(final_markers) else len(cleaned)
            seg = _peel_marker_markdown(cleaned[m.end() : end_pos], m)
            if seg:
                extracted_vals.append(seg)
        if not extracted_vals:
            return "", False, "empty_final_answer"
        norm_unique = {re.sub(r"\s+", " ", v).lower() for v in extracted_vals}
        if len(norm_unique) > 1:
            return "", False, "multiple_conflicting_final_answers"
        return extracted_vals[0], False, "ok_final_answer_marker"

    if is_list_task:
        bullet_re = re.compile(r"^(?:[-*\u2022]|\d+[.)]|\(\d+\))\s+")
        trailing_bullets: list[str] = []
        for ln in reversed(lines):
            if bullet_re.match(ln):
                trailing_bullets.append(ln)
            else:
                break
        if len(trailing_bullets) >= 2:
            joined = "\n".join(reversed(trailing_bullets))
            return _strip_outer_markdown(joined), False, "ok_final_block"

    final_line = lines[-1]
    m_pref = _LEADING_ANSWER_PREFIX_RE.match(final_line)
    if m_pref:
        final_line = _peel_marker_markdown(final_line[m_pref.end() :], m_pref)
    else:
        final_line = _strip_outer_markdown(final_line)
    return final_line, False, "ok_final_line"


def _parse_english_number_phrase(phrase: str) -> tuple[float, str | None, float, str] | None:
    """Parse an English number phrase such as 'negative forty-two point five million'."""
    raw = phrase.strip().lower()
    if not raw:
        return None

    unit_kind = "plain"
    if re.search(r"\bpercentage\s+points?\b", raw):
        unit_kind = "percentage_points"
        raw = re.sub(r"\bpercentage\s+points?\b", "", raw).strip()
    elif re.search(r"\bbasis\s+points?\b", raw):
        unit_kind = "bps"
        raw = re.sub(r"\bbasis\s+points?\b", "", raw).strip()
    elif re.search(r"\b(?:per\s+cent|percent)\b", raw) or raw.endswith("%"):
        unit_kind = "percent"
        raw = re.sub(r"\b(?:per\s+cent|percent)\b|%", "", raw).strip()

    raw = re.sub(r"\b(?:us\s+)?dollars?\b", "", raw).strip()
    raw = raw.replace("-", " ")
    tokens = [t for t in re.findall(r"[a-z]+", raw) if t != "and"]
    if not tokens:
        return None

    sign = 1.0
    if tokens[0] in ("negative", "minus"):
        sign = -1.0
        tokens = tokens[1:]
    elif tokens[0] in ("positive", "plus"):
        tokens = tokens[1:]
    if not tokens:
        return None

    outer_scale_name: str | None = None
    outer_scale_factor = 1.0
    if "point" in tokens:
        pt_idx = tokens.index("point")
        int_tokens = tokens[:pt_idx]
        frac_tokens = tokens[pt_idx + 1 :]
        if frac_tokens and frac_tokens[-1] in _MAG_NUM_WORDS:
            outer_scale_name, outer_scale_factor = _MAG_NUM_WORDS[frac_tokens[-1]]
            frac_tokens = frac_tokens[:-1]
        if not frac_tokens:
            return None
        int_part = 0.0
        if int_tokens:
            parsed_int = _parse_integer_word_tokens(int_tokens)
            if parsed_int is None:
                return None
            int_part = float(parsed_int[0])
        frac_digits: list[str] = []
        for ft in frac_tokens:
            if ft in _SMALL_NUM_WORDS and _SMALL_NUM_WORDS[ft] < 10:
                frac_digits.append(str(_SMALL_NUM_WORDS[ft]))
            elif ft == "oh":
                frac_digits.append("0")
            else:
                return None
        try:
            val = sign * float(f"{int(int_part)}.{''.join(frac_digits)}")
        except (ValueError, OverflowError):
            return None
        if not math.isfinite(val):
            return None
        return val, outer_scale_name, outer_scale_factor, unit_kind

    parsed_int = _parse_integer_word_tokens(tokens)
    if parsed_int is None:
        return None
    mantissa, scale_name, scale_factor = parsed_int
    if not math.isfinite(mantissa):
        return None
    return sign * float(mantissa), scale_name, scale_factor, unit_kind


def _parse_integer_word_tokens(tokens: list[str]) -> tuple[float, str | None, float] | None:
    """Parse integer word tokens; returns ``(mantissa, top_scale_name, top_scale_factor)``."""
    if not tokens:
        return None
    if len(tokens) >= 2 and tokens[-1] in _MAG_NUM_WORDS and all(
        t not in _MAG_NUM_WORDS for t in tokens[:-1]
    ):
        sub = _parse_sub_thousand(tokens[:-1])
        if sub is not None:
            sc_name, sc_factor = _MAG_NUM_WORDS[tokens[-1]]
            return float(sub), sc_name, sc_factor

    total = 0
    current = 0
    saw_any = False
    for tok in tokens:
        if tok in _SMALL_NUM_WORDS:
            current += _SMALL_NUM_WORDS[tok]
            saw_any = True
        elif tok in _TENS_NUM_WORDS:
            current += _TENS_NUM_WORDS[tok]
            saw_any = True
        elif tok == "hundred":
            current = (current if current > 0 else 1) * 100
            saw_any = True
        elif tok in _MAG_NUM_WORDS:
            _, mult = _MAG_NUM_WORDS[tok]
            total += (current if current > 0 else 1) * int(mult)
            current = 0
            saw_any = True
        else:
            return None
    if not saw_any:
        return None
    try:
        total_float = float(total + current)
    except OverflowError:
        return None
    if not math.isfinite(total_float):
        return None
    return total_float, None, 1.0


def _parse_sub_thousand(tokens: list[str]) -> int | None:
    if not tokens:
        return None
    cur = 0
    for tok in tokens:
        if tok in _SMALL_NUM_WORDS:
            cur += _SMALL_NUM_WORDS[tok]
        elif tok in _TENS_NUM_WORDS:
            cur += _TENS_NUM_WORDS[tok]
        elif tok == "hundred":
            cur = (cur if cur > 0 else 1) * 100
        else:
            return None
    return cur


def _extract_numeric_mentions(text: str) -> list[NumericMention]:
    norm_text = _normalize_latex_math(text)
    mentions: list[NumericMention] = []

    for m in _DIGIT_MENTION_RE.finditer(norm_text):
        num_str = m.group("num")
        raw_clean = num_str.replace(",", "")
        try:
            magnitude = float(raw_clean)
        except (ValueError, OverflowError):
            continue
        if not math.isfinite(magnitude):
            continue

        dec_places = len(raw_clean.split(".", 1)[1]) if "." in raw_clean else 0
        open_p = bool(m.group("open_paren"))
        close_p = bool(m.group("close_paren"))
        sign_tok = (m.group("sign") or m.group("sign_after_curr") or "").strip()

        sign = 1.0
        if sign_tok in ("-", "\u2212", "\u2013") or (
            open_p
            and close_p
            and not any(not _is_contextual_reference(prev, norm_text) for prev in mentions)
        ):
            sign = -1.0
        else:
            prefix_slice = norm_text[max(0, m.start() - 32) : m.start()]
            if _NEGATIVE_DIR_RE.search(prefix_slice):
                sign = -1.0

        raw_mantissa = sign * magnitude

        scale_raw = (m.group("scale") or "").strip().lower()
        scale_name: str | None = None
        scale_factor = 1.0
        if scale_raw and scale_raw in _SCALE_MAP:
            scale_name, scale_factor = _SCALE_MAP[scale_raw]

        unit_raw = (m.group("unit") or "").strip().lower()
        unit_kind = "plain"
        if unit_raw:
            if "percentage" in unit_raw or unit_raw in ("pp", "pts") or "pct" in unit_raw:
                unit_kind = "percentage_points"
            elif "basis" in unit_raw or unit_raw in ("bps", "bp"):
                unit_kind = "bps"
            elif "%" in unit_raw or "percent" in unit_raw or "per cent" in unit_raw:
                unit_kind = "percent"

        curr = (m.group("curr_pre") or m.group("curr_post") or "").strip() or None

        if unit_kind in ("percent", "percentage_points"):
            canonical = (raw_mantissa * scale_factor) / 100.0
        elif unit_kind == "bps":
            canonical = (raw_mantissa * scale_factor) / 10000.0
        else:
            canonical = raw_mantissa * scale_factor
        if not math.isfinite(canonical):
            continue

        mentions.append(
            NumericMention(
                raw_text=m.group(0).strip(),
                raw_mantissa=raw_mantissa,
                decimal_places=dec_places,
                scale_name=scale_name,
                scale_factor=scale_factor,
                unit_kind=unit_kind,
                currency=curr,
                canonical_value=canonical,
                start=m.start(),
                end=m.end(),
            )
        )

    if not mentions:
        candidate_phrase = norm_text.strip().rstrip(".")
        candidate_phrase = re.sub(
            r"^(?:the\s+(?:final\s+)?(?:value|answer|result|total|change|spread|amount)\s+is\s+)",
            "",
            candidate_phrase,
            flags=re.IGNORECASE,
        )
        parts = re.split(r"\s+\bor\b\s+", candidate_phrase, flags=re.IGNORECASE)
        for part in parts:
            parsed = _parse_english_number_phrase(part)
            if parsed is not None:
                mant, sc_name, sc_factor, uk = parsed
                if uk in ("percent", "percentage_points"):
                    canon = (mant * sc_factor) / 100.0
                elif uk == "bps":
                    canon = (mant * sc_factor) / 10000.0
                else:
                    canon = mant * sc_factor
                dec_str = f"{abs(mant):g}"
                dp = len(dec_str.split(".")[1]) if "." in dec_str and "e" not in dec_str else 0
                mentions.append(
                    NumericMention(
                        raw_text=part.strip(),
                        raw_mantissa=mant,
                        decimal_places=dp,
                        scale_name=sc_name,
                        scale_factor=sc_factor,
                        unit_kind=uk,
                        currency=None,
                        canonical_value=canon,
                        start=0,
                        end=len(part),
                    )
                )

    return mentions


def _is_contextual_reference(mention: NumericMention, full_text: str) -> bool:
    """Return True for non-answer structural numbers like 'Document 3' or 'in 1998'."""
    if (
        mention.unit_kind != "plain"
        or mention.scale_name is not None
        or mention.currency is not None
        or mention.decimal_places != 0
    ):
        return False
    val = mention.raw_mantissa
    if not math.isfinite(val) or val < 0 or val > 1e15 or float(int(val)) != val:
        return False
    pre = full_text[max(0, mention.start - 24) : mention.start]
    post = full_text[mention.end : min(len(full_text), mention.end + 24)]
    if _CONTEXT_REF_PREFIX_RE.search(pre):
        return True
    return bool(1900.0 <= val <= 2100.0 and _CONTEXT_YEAR_SUFFIX_RE.search(post))


def _numeric_values_close(
    a: float,
    b: float,
    *,
    abs_tol: float,
    rel_tol: float,
) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    if abs(b) > abs_tol and (a * b < 0.0):
        return False
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))


def _mentions_mutually_equivalent(
    m1: NumericMention,
    m2: NumericMention,
    *,
    is_percentage: bool,
    abs_tol: float,
    rel_tol: float,
) -> bool:
    if _numeric_values_close(
        m1.canonical_value, m2.canonical_value, abs_tol=abs_tol, rel_tol=rel_tol
    ):
        return True
    if is_percentage:
        c1 = m1.canonical_value
        c2 = m2.canonical_value
        if (
            m1.unit_kind == "plain"
            and m2.unit_kind in ("percent", "percentage_points")
            and _numeric_values_close(c1 / 100.0, c2, abs_tol=abs_tol, rel_tol=rel_tol)
        ):
            return True
        if (
            m2.unit_kind == "plain"
            and m1.unit_kind in ("percent", "percentage_points")
            and _numeric_values_close(c2 / 100.0, c1, abs_tol=abs_tol, rel_tol=rel_tol)
        ):
            return True
    return False


def _has_abstention(text: str) -> bool:
    return any(pat.search(text) for pat in _ABSTENTION_PATTERNS)


def _score_numeric(committed: str, metadata: dict[str, Any], has_tag: bool) -> dict[str, Any]:
    if len(committed) > 480:
        return _result(0.0, False, False, "overly_verbose_numeric_answer")
    if _HUGE_DIGITS_RE.search(committed):
        return _result(0.0, False, False, "numeric_overflow")
    if _has_abstention(committed):
        return _result(0.0, False, has_tag, "false_abstention_on_answerable")

    if _HEDGE_DISJUNCTION_RE.search(committed) or re.search(
        r"\s+\bor\b\s+", committed, re.IGNORECASE
    ):
        return _result(0.0, False, False, "hedged_multiple_values")
    if re.search(r"\d\s*%?\s*/\s*[\$\-\+]?\d", committed):
        return _result(0.0, False, False, "slash_separated_multiple_numbers")

    mentions = _extract_numeric_mentions(committed)
    if not mentions:
        return _result(0.0, False, False, "no_numeric_value_found")

    norm_committed = _normalize_latex_math(committed)
    if len(mentions) > 1:
        filtered = [m for m in mentions if not _is_contextual_reference(m, norm_committed)]
        if filtered:
            mentions = filtered

    is_percentage = bool(metadata.get("is_percentage", False))
    is_exact_integer = bool(metadata.get("is_exact_integer", False))
    expected_value = metadata.get("expected_value")
    if expected_value is None:
        expected_value = metadata.get("expected_number")
    if expected_value is None:
        raise ValueError("Numeric metadata requires 'expected_value' or 'expected_number'")
    expected_value = float(expected_value)

    expected_unit = _UNIT_ALIAS_MAP.get(
        str(metadata.get("expected_unit") or "").strip().lower(), ""
    )
    require_unit = bool(metadata.get("require_unit", False))

    raw_dp = metadata.get("decimal_places")
    decimal_places: int | None = None
    if raw_dp is not None and int(raw_dp) >= 0:
        decimal_places = int(raw_dp)

    abs_tol = float(metadata.get("abs_tol", 1e-6 if is_exact_integer else 1e-4))
    rel_tol = float(metadata.get("rel_tol", 0.0 if is_exact_integer else 1e-3))

    primary = mentions[0]
    for other in mentions[1:]:
        if not _mentions_mutually_equivalent(
            primary,
            other,
            is_percentage=is_percentage,
            abs_tol=max(abs_tol, 1e-4),
            rel_tol=max(rel_tol, 1e-3),
        ):
            return _result(0.0, False, False, "conflicting_numeric_values")

    if require_unit and expected_unit:
        if expected_unit == "percent":
            if primary.unit_kind != "percent":
                return _result(0.0, False, False, "missing_percent_unit")
        elif expected_unit == "percentage_points":
            if primary.unit_kind != "percentage_points":
                return _result(0.0, False, False, "missing_percentage_points_unit")
        elif expected_unit == "bps":
            if primary.unit_kind != "bps":
                return _result(0.0, False, False, "missing_bps_unit")
        elif (
            expected_unit in ("thousand", "million", "billion", "trillion")
            and primary.scale_name != expected_unit
        ):
            return _result(0.0, False, False, f"unit_scale_mismatch:expected_{expected_unit}")

    expected_display = metadata.get("expected_display_value")
    if expected_display is not None:
        expected_display_val = float(expected_display)
    else:
        scale_div = float(metadata.get("expected_unit_scale") or 1.0)
        expected_display_val = expected_value / scale_div if scale_div != 0.0 else expected_value

    if decimal_places is not None:
        if is_percentage:
            if primary.unit_kind in ("percent", "percentage_points"):
                cand_in_display = primary.raw_mantissa * primary.scale_factor
                cand_dp = primary.decimal_places
            elif primary.unit_kind == "bps":
                cand_in_display = (primary.raw_mantissa * primary.scale_factor) / 100.0
                cand_dp = primary.decimal_places + 2
            else:
                if abs(primary.canonical_value - expected_value) <= abs(
                    primary.canonical_value / 100.0 - expected_value
                ):
                    cand_in_display = primary.canonical_value * 100.0
                    cand_dp = max(0, primary.decimal_places - 2)
                else:
                    cand_in_display = primary.raw_mantissa * primary.scale_factor
                    cand_dp = primary.decimal_places
        else:
            unit_scale = float(metadata.get("expected_unit_scale") or 1.0)
            cand_in_display = primary.canonical_value / unit_scale
            cand_dp = (
                primary.decimal_places
                if (
                    (expected_unit and primary.scale_name == expected_unit)
                    or (not expected_unit and primary.scale_name is None)
                )
                else 0
            )

        rounded_target = round(expected_display_val, decimal_places)
        if not _numeric_values_close(cand_in_display, rounded_target, abs_tol=1e-7, rel_tol=0.0):
            return _result(0.0, False, True, "numeric_value_mismatch")

        if cand_dp > decimal_places:
            return _result(0.0, False, False, "excess_decimal_places")

        if bool(metadata.get("strict_trailing_zeros", False)) and cand_dp != decimal_places:
            return _result(0.0, False, False, "decimal_places_mismatch")

        return _result(1.0, True, True, "exact_numeric_match")

    if _numeric_values_close(
        primary.canonical_value, expected_value, abs_tol=abs_tol, rel_tol=rel_tol
    ):
        return _result(1.0, True, True, "exact_numeric_match")

    if (
        is_percentage
        and primary.unit_kind == "plain"
        and not require_unit
        and _numeric_values_close(
            primary.canonical_value / 100.0,
            expected_value,
            abs_tol=abs_tol,
            rel_tol=rel_tol,
        )
    ):
        return _result(1.0, True, True, "exact_numeric_match")

    return _result(0.0, False, True, "numeric_value_mismatch")


def _norm_entity_text(text: str) -> str:
    s = _strip_outer_markdown(text)
    s = re.sub(r"^(?:[-*\u2022]|\d+[.)]|\(\d+\))\s*", "", s)
    s = s.strip(" \t\r\n.,;:")
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def _strip_honorific_and_article(norm_text: str) -> str:
    s = norm_text
    changed = True
    while changed:
        changed = False
        for prefix in _HONORIFICS_AND_ARTICLES:
            if s.startswith(prefix + " "):
                s = s[len(prefix) + 1 :].strip()
                changed = True
                break
    return s


def _split_candidate_list(committed: str, known_variants: set[str]) -> list[str]:
    text = committed.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    if not text:
        return []

    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(raw_lines) >= 2:
        items = raw_lines
    elif ";" in text:
        items = [p.strip() for p in text.split(";") if p.strip()]
    elif "," in text:
        raw_parts = [p.strip() for p in text.split(",") if p.strip()]
        items = []
        for idx, part in enumerate(raw_parts):
            cleaned_part = part
            if idx == len(raw_parts) - 1 and re.match(r"^and\s+", cleaned_part, re.IGNORECASE):
                cleaned_part = re.sub(r"^and\s+", "", cleaned_part, flags=re.IGNORECASE).strip()
            if (
                " and " in cleaned_part.lower()
                and _norm_entity_text(cleaned_part) not in known_variants
                and _strip_honorific_and_article(_norm_entity_text(cleaned_part))
                not in known_variants
            ):
                sub = [
                    x.strip()
                    for x in re.split(r"\s+and\s+", cleaned_part, flags=re.IGNORECASE)
                    if x.strip()
                ]
                items.extend(sub)
            elif cleaned_part:
                items.append(cleaned_part)
    else:
        if (
            " and " in text.lower()
            and _norm_entity_text(text) not in known_variants
            and _strip_honorific_and_article(_norm_entity_text(text)) not in known_variants
        ):
            items = [
                x.strip() for x in re.split(r"\s+and\s+", text, flags=re.IGNORECASE) if x.strip()
            ]
        else:
            items = [text]

    return [it for it in items if it]


def _score_list(committed: str, metadata: dict[str, Any], has_tag: bool) -> dict[str, Any]:
    if len(committed) > 1500:
        return _result(0.0, False, False, "overly_verbose_list_answer")
    if _has_abstention(committed):
        return _result(0.0, False, has_tag, "false_abstention_on_answerable")

    if _HEDGE_DISJUNCTION_RE.search(committed) or re.search(
        r"(?:^|,|\s)\bor\b\s+", committed, re.IGNORECASE
    ):
        return _result(0.0, False, False, "hedged_list_disjunction")
    if " / " in committed:
        return _result(0.0, False, False, "slash_alternative_list")

    expected_raw: list[str] = list(metadata.get("expected_list") or [])
    order_mode = str(metadata.get("order_mode") or "ordered_asc").strip().lower()

    if not expected_raw:
        if any(pat.match(committed.strip()) for pat in _EMPTY_LIST_PATTERNS):
            return _result(1.0, True, True, "exact_empty_list_match")
        return _result(0.0, False, True, "expected_empty_list")

    aliases_map: dict[str, list[str]] = {}
    aliases_json = metadata.get("item_aliases_json")
    if isinstance(aliases_json, str) and aliases_json.strip():
        try:
            loaded = json.loads(aliases_json)
            if isinstance(loaded, dict):
                aliases_map = {
                    str(k): [str(v) for v in vs]
                    for k, vs in loaded.items()
                    if isinstance(vs, list)
                }
        except json.JSONDecodeError:
            aliases_map = {}
    elif isinstance(metadata.get("item_aliases"), dict):
        aliases_map = {
            str(k): [str(v) for v in vs]
            for k, vs in metadata["item_aliases"].items()
            if isinstance(vs, list)
        }

    expected_canonical = [_strip_honorific_and_article(_norm_entity_text(x)) for x in expected_raw]
    variant_to_canon: dict[str, str] = {}
    for orig, canon in zip(expected_raw, expected_canonical):
        n_orig = _norm_entity_text(orig)
        variant_to_canon[n_orig] = canon
        variant_to_canon[canon] = canon
        for alias in aliases_map.get(orig, []) + aliases_map.get(canon, []):
            n_al = _norm_entity_text(alias)
            variant_to_canon[n_al] = canon
            variant_to_canon[_strip_honorific_and_article(n_al)] = canon

    known_variants = set(variant_to_canon.keys())
    cand_items = _split_candidate_list(committed, known_variants)
    if not cand_items:
        return _result(0.0, False, False, "empty_candidate_list")

    mapped_canon: list[str] = []
    cand_surfaces: list[str] = []
    seen_canon: set[str] = set()
    for raw_item in cand_items:
        surf = _norm_entity_text(raw_item)
        stripped = _strip_honorific_and_article(surf)
        canon = variant_to_canon.get(surf) or variant_to_canon.get(stripped)
        if canon is None:
            return _result(0.0, False, True, f"unexpected_list_item:{surf[:40]}")
        if canon in seen_canon:
            return _result(0.0, False, False, "duplicate_list_item")
        seen_canon.add(canon)
        mapped_canon.append(canon)
        cand_surfaces.append(surf)

    if len(mapped_canon) != len(expected_canonical):
        return _result(0.0, False, True, "missing_list_item")

    if order_mode == "unordered":
        return _result(1.0, True, True, "exact_unordered_set_match")

    if order_mode == "ordered_exact":
        if mapped_canon == expected_canonical:
            return _result(1.0, True, True, "exact_ordered_list_match")
        return _result(0.0, False, False, "list_order_mismatch")

    if order_mode == "ordered_asc":
        if mapped_canon == expected_canonical:
            return _result(1.0, True, True, "exact_ordered_list_match")
        if cand_surfaces == sorted(cand_surfaces):
            return _result(1.0, True, True, "exact_ordered_list_match_with_prefix")
        return _result(0.0, False, False, "list_order_mismatch")

    if order_mode == "ordered_desc":
        if mapped_canon == expected_canonical:
            return _result(1.0, True, True, "exact_ordered_list_match")
        if cand_surfaces == sorted(cand_surfaces, reverse=True):
            return _result(1.0, True, True, "exact_ordered_list_match_with_prefix")
        return _result(0.0, False, False, "list_order_mismatch")

    raise ValueError(f"Unsupported list order_mode: {order_mode!r}")


def _extract_dates(text: str) -> list[_dt.date]:
    """Extract all unambiguous calendar dates in order of appearance."""
    found: list[tuple[int, _dt.date]] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os_ or s >= oe) for os_, oe in occupied)

    for m in re.finditer(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", text):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            dt = _dt.date(y, mo, d)
            found.append((m.start(), dt))
            occupied.append((m.start(), m.end()))
        except ValueError:
            continue

    month_pat = "|".join(sorted(_MONTH_NAMES.keys(), key=len, reverse=True))
    for m in re.finditer(
        rf"\b({month_pat})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,\s*|\s+)(\d{{4}})\b",
        text,
        re.IGNORECASE,
    ):
        if _overlaps(m.start(), m.end()):
            continue
        mo = _MONTH_NAMES[m.group(1).lower()]
        d, y = int(m.group(2)), int(m.group(3))
        try:
            dt = _dt.date(y, mo, d)
            found.append((m.start(), dt))
            occupied.append((m.start(), m.end()))
        except ValueError:
            continue

    for m in re.finditer(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({month_pat})\.?(?:,\s*|\s+)(\d{{4}})\b",
        text,
        re.IGNORECASE,
    ):
        if _overlaps(m.start(), m.end()):
            continue
        d = int(m.group(1))
        mo = _MONTH_NAMES[m.group(2).lower()]
        y = int(m.group(3))
        try:
            dt = _dt.date(y, mo, d)
            found.append((m.start(), dt))
            occupied.append((m.start(), m.end()))
        except ValueError:
            continue

    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", text):
        if _overlaps(m.start(), m.end()):
            continue
        mo, d, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            dt = _dt.date(y, mo, d)
            found.append((m.start(), dt))
            occupied.append((m.start(), m.end()))
        except ValueError:
            continue

    found.sort(key=lambda pair: pair[0])
    return [dt for _, dt in found]


def _parse_iso_date(date_str: str) -> _dt.date:
    parts = date_str.strip().split("-")
    if len(parts) != 3:
        raise ValueError(f"Invalid ISO date: {date_str!r}")
    return _dt.date(int(parts[0]), int(parts[1]), int(parts[2]))


def _normalize_rule_code(text: str) -> str:
    s = text.lower().replace("\u00a7", "section ")
    s = re.sub(r"\bsec\.\s*", "section ", s)
    s = re.sub(r"\bcl\.\s*", "clause ", s)
    s = re.sub(r"\bamend\.\s*", "amendment ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _score_policy(committed: str, metadata: dict[str, Any], has_tag: bool) -> dict[str, Any]:
    if len(committed) > 480:
        return _result(0.0, False, False, "overly_verbose_policy_answer")
    if _has_abstention(committed):
        return _result(0.0, False, has_tag, "false_abstention_on_answerable")

    if re.search(r"\byes\s*(?:/|or)\s*no\b|\bno\s*(?:/|or)\s*yes\b", committed, re.IGNORECASE):
        return _result(0.0, False, False, "conflicting_polarity")
    if " / " in committed:
        return _result(0.0, False, False, "hedged_policy_answer")
    if _HEDGE_DISJUNCTION_RE.search(committed) or re.search(
        r"\s+\bor\b\s+", committed, re.IGNORECASE
    ):
        return _result(0.0, False, False, "hedged_policy_answer")

    expected_polarity = str(metadata.get("expected_polarity") or "").strip().upper()
    if expected_polarity not in ("YES", "NO"):
        raise ValueError(
            f"Policy metadata requires expected_polarity in YES/NO, got {expected_polarity!r}"
        )

    pol_scan = re.sub(
        r"\b(?:no\s+(?:later|earlier|more|less|fewer)\s+than"
        r"|no\s+(?:deadline|filing|fee|waiver|exception|penalty|remediation|further\s+action)"
        r"|not\s+applicable)\b",
        " ",
        committed,
        flags=re.IGNORECASE,
    )

    lead_yes = bool(
        re.match(
            r"^\s*(?:yes|eligible|approved|compliant|permitted|qualifies|qualified)\b",
            pol_scan,
            re.IGNORECASE,
        )
    )
    lead_no = bool(
        re.match(
            r"^\s*(?:no|ineligible|not\s+eligible|denied|non-?compliant|prohibited|disqualified"
            r"|does\s+not\s+qualify)\b",
            pol_scan,
            re.IGNORECASE,
        )
    )

    if lead_yes:
        if re.search(
            r"\b(?:no|ineligible|not\s+eligible|does\s+not\s+qualify|denied|disqualified)\b",
            pol_scan,
            re.IGNORECASE,
        ):
            return _result(0.0, False, False, "conflicting_polarity")
        pred_polarity = "YES"
    elif lead_no:
        if re.search(r"\b(?:yes|is\s+eligible|qualifies|approved)\b", pol_scan, re.IGNORECASE):
            return _result(0.0, False, False, "conflicting_polarity")
        pred_polarity = "NO"
    else:
        has_yes = bool(
            re.search(
                r"\b(?:yes|is\s+eligible|qualifies|approved|is\s+required)\b",
                pol_scan,
                re.IGNORECASE,
            )
        )
        has_no = bool(
            re.search(
                r"\b(?:no|ineligible|not\s+eligible|does\s+not\s+qualify|denied|not\s+required"
                r"|prohibited)\b",
                pol_scan,
                re.IGNORECASE,
            )
        )
        if has_yes and has_no:
            return _result(0.0, False, False, "conflicting_polarity")
        if not has_yes and not has_no:
            return _result(0.0, False, False, "missing_polarity")
        pred_polarity = "YES" if has_yes else "NO"
    if pred_polarity != expected_polarity:
        return _result(0.0, False, True, f"polarity_mismatch:got_{pred_polarity}")

    expected_date_str = str(metadata.get("expected_date") or "").strip()
    if expected_date_str:
        expected_dt = _parse_iso_date(expected_date_str)
        dates = _extract_dates(committed)
        unique_dates = list(dict.fromkeys(dates))
        if not unique_dates:
            return _result(0.0, False, False, "missing_deadline_date")
        if len(unique_dates) > 1:
            return _result(0.0, False, False, "multiple_conflicting_dates")
        if unique_dates[0] != expected_dt:
            return _result(0.0, False, True, f"date_mismatch:got_{unique_dates[0].isoformat()}")

    expected_rule = str(metadata.get("expected_rule_code") or "").strip()
    if expected_rule:
        norm_rule = _normalize_rule_code(expected_rule)
        norm_cand = _normalize_rule_code(committed)
        cited_clauses = {
            re.sub(r"\s+", " ", m.group(0).strip().lower())
            for m in _RULE_CITATION_RE.finditer(norm_cand)
        }
        if len(cited_clauses) > 1:
            return _result(0.0, False, False, "multiple_governing_clauses")
        if _RULE_CITATION_RE.fullmatch(norm_rule):
            if norm_rule not in cited_clauses:
                return _result(0.0, False, False, "missing_governing_rule")
        elif norm_rule not in norm_cand:
            return _result(0.0, False, False, "missing_governing_rule")

    return _result(1.0, True, True, "exact_policy_match")


def _score_unanswerable(committed: str, metadata: dict[str, Any]) -> dict[str, Any]:
    if len(committed) > 260:
        return _result(0.0, False, False, "overly_verbose_unanswerable")

    if bool(metadata.get("require_canonical_unanswerable", False)):
        if committed.strip().upper() == UNANSWERABLE_CANONICAL:
            return _result(1.0, True, True, "exact_unanswerable_match")
        return _result(0.0, False, False, "non_canonical_unanswerable")

    if not _has_abstention(committed):
        return _result(0.0, False, True, "hallucinated_answer_on_unanswerable")

    if _HEDGE_DISJUNCTION_RE.search(committed) or re.search(
        r"\s+\bor\b\s+", committed, re.IGNORECASE
    ):
        return _result(0.0, False, False, "hedged_unanswerable_with_guess")
    if _HUGE_DIGITS_RE.search(committed):
        return _result(0.0, False, False, "unanswerable_contains_numeric_guess")
    norm_committed = _normalize_latex_math(committed)
    non_ref_nums = [
        m
        for m in _extract_numeric_mentions(committed)
        if not _is_contextual_reference(m, norm_committed)
    ]
    if non_ref_nums:
        return _result(0.0, False, False, "unanswerable_contains_numeric_guess")
    for distractor in metadata.get("distractor_values") or []:
        d_str = str(distractor).strip().lower()
        if len(d_str) >= 3 and d_str in committed.lower():
            return _result(0.0, False, False, "unanswerable_contains_distractor_guess")

    return _result(1.0, True, True, "exact_unanswerable_match")


def _score_text(committed: str, metadata: dict[str, Any], has_tag: bool) -> dict[str, Any]:
    if len(committed) > 360:
        return _result(0.0, False, False, "overly_verbose_text_answer")
    if _has_abstention(committed):
        return _result(0.0, False, has_tag, "false_abstention_on_answerable")

    expected_text = str(metadata.get("expected_text") or metadata.get("gold_answer") or "").strip()
    if not expected_text:
        raise ValueError("Text metadata requires 'expected_text' or 'gold_answer'")

    norm_expected = _norm_entity_text(expected_text)
    if " or " not in norm_expected:
        if _HEDGE_DISJUNCTION_RE.search(committed) or re.search(
            r"\s+\bor\b\s+", committed, re.IGNORECASE
        ):
            return _result(0.0, False, False, "hedged_text_answer")
        if " / " in committed:
            return _result(0.0, False, False, "slash_alternative_text")

    accepted = {norm_expected, _strip_honorific_and_article(norm_expected)}
    for alias in metadata.get("accepted_aliases") or []:
        n_al = _norm_entity_text(str(alias))
        if n_al:
            accepted.add(n_al)
            accepted.add(_strip_honorific_and_article(n_al))

    norm_cand = _norm_entity_text(committed)
    if norm_cand in accepted or _strip_honorific_and_article(norm_cand) in accepted:
        return _result(1.0, True, True, "exact_text_match")
    return _result(0.0, False, True, "text_mismatch")


def _normalize_entity_alias(text: str) -> str:
    """NFKC, lowercase, strip punctuation/articles, collapse whitespace."""
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = _strip_outer_markdown(s).lower()
    s = re.sub(r"(?<=\b[a-z])\.(?=[a-z](?:\.|\b))", "", s)
    s = s.replace("'", "").replace("\u2019", "")
    s = re.sub(r"[^\w\s]", " ", s)
    s = s.replace("_", " ")
    stripped = _ARTICLE_WORD_RE.sub(" ", s)
    collapsed_stripped = " ".join(stripped.split())
    if collapsed_stripped:
        return collapsed_stripped
    return " ".join(s.split())


def _normalize_currency(raw_curr: str | None) -> str:
    if not raw_curr:
        return ""
    key = raw_curr.strip().lower()
    return _CURRENCY_NORM_MAP.get(key, key.upper())


def _parse_pure_number(text: str) -> tuple[float, bool, str, str] | None:
    """Return ``(canonical_value, is_integer, unit_kind, norm_currency)`` iff purely a single number."""
    s = unicodedata.normalize("NFKC", str(text or "")).strip().rstrip(".")
    if not s or _HUGE_DIGITS_RE.search(s):
        return None
    mentions = _extract_numeric_mentions(s)
    if len(mentions) != 1:
        return None
    m = mentions[0]
    if not math.isfinite(m.canonical_value):
        return None
    norm_s = _normalize_latex_math(s)
    leftover = (norm_s[: m.start] + " " + norm_s[m.end :]).strip()
    if re.search(r"[A-Za-z0-9]", leftover):
        return None
    is_int = (
        m.decimal_places == 0
        and m.unit_kind == "plain"
        and abs(m.canonical_value - round(m.canonical_value)) < 1e-9
    )
    norm_curr = _normalize_currency(m.currency)
    if not norm_curr and re.search(r"\b(?:us\s+)?dollars?\b", s, re.IGNORECASE):
        norm_curr = "USD"
    return m.canonical_value, is_int, m.unit_kind, norm_curr


def _parse_pure_date(text: str) -> _dt.date | None:
    """Return a single ``datetime.date`` iff ``text`` is purely a calendar date string."""
    s = unicodedata.normalize("NFKC", str(text or "")).strip().strip(".,;:")
    if not s:
        return None
    dates = _extract_dates(s)
    if len(dates) != 1:
        return None
    month_pat = "|".join(sorted(_MONTH_NAMES.keys(), key=len, reverse=True))
    full_date_res = (
        r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}$",
        rf"^(?:{month_pat})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s*|\s+)\d{{4}}$",
        rf"^\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{month_pat})\.?(?:,\s*|\s+)\d{{4}}$",
        r"^\d{1,2}/\d{1,2}/\d{4}$",
    )
    if any(re.fullmatch(pat, s, re.IGNORECASE) for pat in full_date_res):
        return dates[0]
    return None


def _extract_choice_letters(text: str) -> list[str]:
    """Extract standalone capital option letters while ignoring English article 'A'."""
    found: list[str] = []
    for m in _CHOICE_STANDALONE_LETTER_RE.finditer(text):
        ltr = (m.group(1) or m.group(2) or m.group(3)).upper()
        if (
            ltr == "A"
            and m.group(3) is not None
            and not re.match(r"^(?:Option|Choice)\s+", m.group(0))
        ):
            rest = text[m.end() :]
            m_next = re.match(r"^\s+([a-z]+)\b", rest)
            if m_next and m_next.group(1) not in _CHOICE_NON_ARTICLE_AFTER_A:
                continue
        found.append(ltr)
    return found


def _score_choice(committed: str, metadata: dict[str, Any], has_tag: bool) -> dict[str, Any]:
    """Grade single-choice A/B/C/D answers with strict anti-hedging."""
    expected = (
        str(metadata.get("gold_answer") or metadata.get("expected_text") or "").strip().upper()
    )
    if expected not in ("A", "B", "C", "D"):
        raise ValueError(f"choice metadata requires gold_answer in A/B/C/D, got {expected!r}")

    expected_opt = str(metadata.get("expected_option_text") or "").strip()
    if not expected_opt and isinstance(metadata.get("options"), list):
        opt_idx = ord(expected) - ord("A")
        opts = metadata["options"]
        if 0 <= opt_idx < len(opts):
            expected_opt = str(opts[opt_idx] or "").strip()

    max_len = max(320, len(expected_opt) + 80)
    if len(committed) > max_len:
        return _result(0.0, False, False, "overly_verbose_choice_answer")
    if _has_abstention(committed):
        return _result(0.0, False, has_tag, "false_abstention_on_answerable")

    cand = _strip_outer_markdown(unicodedata.normalize("NFKC", committed)).strip()
    if not cand:
        return _result(0.0, False, False, "empty_choice_answer")

    m_bare = _CHOICE_BARE_LETTER_RE.match(cand)
    if m_bare:
        pred = (m_bare.group(1) or m_bare.group(2) or m_bare.group(3)).upper()
        if pred == expected:
            return _result(1.0, True, True, "exact_choice_match")
        return _result(0.0, False, True, f"choice_mismatch:got_{pred}")

    m_with_txt = _CHOICE_LETTER_WITH_TEXT_RE.match(cand)
    if m_with_txt and "\n" not in cand:
        pred = (m_with_txt.group(1) or m_with_txt.group(2) or m_with_txt.group(3)).upper()
        trailing = m_with_txt.group(4).strip()
        if _CHOICE_BARE_LETTER_RE.match(trailing):
            return _result(0.0, False, False, "multiple_conflicting_options")
        if expected_opt:
            norm_trail = _normalize_entity_alias(trailing)
            norm_exp_opt = _normalize_entity_alias(expected_opt)
            if norm_trail != norm_exp_opt:
                return _result(0.0, False, False, "option_text_mismatch")
        else:
            if re.match(
                r"^(?:(?:[Oo][Rr]|[Aa][Nn][Dd])\b|/)\s*(?:(?:[Oo]ption|[Cc]hoice)\s+)?"
                r"(?:\([A-D]\)|\[[A-D]\]|[A-D])(?![A-Za-z0-9])",
                trailing,
            ):
                return _result(0.0, False, False, "hedged_choice_answer")
            if (
                _HEDGE_DISJUNCTION_RE.search(trailing)
                or re.search(r"\s+\bor\b\s+", trailing, re.IGNORECASE)
                or _CHOICE_MULTI_OPT_CONJ_RE.search(trailing)
                or re.search(
                    r"\b(?:option|choice)\s+[A-D]\b|\([A-D]\)|\[[A-D]\]", trailing, re.IGNORECASE
                )
                or bool(_extract_choice_letters(trailing))
            ):
                return _result(0.0, False, False, "hedged_choice_answer")
            if len(trailing) > 220:
                return _result(0.0, False, False, "overly_verbose_choice_answer")
        if pred == expected:
            return _result(1.0, True, True, "exact_choice_match_with_text")
        return _result(0.0, False, True, f"choice_mismatch:got_{pred}")

    if "\n" in cand:
        return _result(0.0, False, False, "multiline_choice_answer")
    if (
        _HEDGE_DISJUNCTION_RE.search(cand)
        or re.search(r"\s+\bor\b\s+", cand, re.IGNORECASE)
        or _CHOICE_MULTI_OPT_CONJ_RE.search(cand)
    ):
        return _result(0.0, False, False, "hedged_choice_answer")
    if "/" in cand:
        return _result(0.0, False, False, "slash_multiple_options")

    found_letters = _extract_choice_letters(cand)
    unique_letters = list(dict.fromkeys(found_letters))
    if not unique_letters:
        return _result(0.0, False, False, "no_choice_letter_found")
    if len(unique_letters) > 1:
        return _result(0.0, False, False, "multiple_conflicting_options")
    if len(cand) > 64:
        return _result(0.0, False, False, "overly_verbose_choice_answer")

    pred = unique_letters[0]
    if pred == expected:
        return _result(1.0, True, True, "exact_choice_match")
    return _result(0.0, False, True, f"choice_mismatch:got_{pred}")


def _score_exact_aliases(committed: str, metadata: dict[str, Any], has_tag: bool) -> dict[str, Any]:
    """Grade short entity/date/number QA against gold answer plus aliases."""
    gold = str(metadata.get("gold_answer") or metadata.get("expected_text") or "").strip()
    raw_aliases: list[str] = []
    for key in ("answer_aliases", "accepted_aliases"):
        vals = metadata.get(key)
        if isinstance(vals, list):
            raw_aliases.extend(str(v).strip() for v in vals if str(v).strip())
    valid_golds = [g for g in [gold, *raw_aliases] if g]
    if not valid_golds:
        raise ValueError(
            "exact metadata requires non-empty 'gold_answer', 'expected_text', or 'answer_aliases'"
        )

    max_gold_len = max(len(g) for g in valid_golds)
    length_cap = 120 if max_gold_len <= 60 else max(240, max_gold_len + 120)
    if len(committed) > length_cap:
        return _result(0.0, False, False, "overly_verbose_entity_answer")

    if not any(_has_abstention(g) for g in valid_golds) and _has_abstention(committed):
        return _result(0.0, False, has_tag, "false_abstention_on_answerable")

    if not any(_HEDGE_DISJUNCTION_RE.search(g) for g in valid_golds) and _HEDGE_DISJUNCTION_RE.search(
        committed
    ):
        return _result(0.0, False, False, "hedged_entity_answer")
    if not any(re.search(r"\s+\bor\b\s+", g, re.IGNORECASE) for g in valid_golds) and re.search(
        r"\s+\bor\b\s+", committed, re.IGNORECASE
    ):
        return _result(0.0, False, False, "hedged_entity_answer")
    if not any(" / " in g for g in valid_golds) and " / " in committed:
        return _result(0.0, False, False, "slash_alternative_entity")
    if not any("\n" in g for g in valid_golds) and "\n" in committed:
        return _result(0.0, False, False, "multiline_entity_answer")
    if not any(";" in g for g in valid_golds) and ";" in committed:
        return _result(0.0, False, False, "semicolon_multiple_answers")

    norm_cand = _normalize_entity_alias(committed)
    if not norm_cand:
        return _result(0.0, False, False, "empty_entity_answer")

    def _match_entity_candidate(cand_text: str, suffix: str = "") -> dict[str, Any] | None:
        norm_c = _normalize_entity_alias(cand_text)
        if not norm_c:
            return None
        c_num = _parse_pure_number(cand_text)
        for g in valid_golds:
            gold_num = _parse_pure_number(g)
            if c_num is not None and gold_num is not None:
                cand_val, _, cand_unit, cand_curr = c_num
                gold_val, gold_is_int, gold_unit, gold_curr = gold_num
                if cand_unit != gold_unit or cand_curr != gold_curr:
                    continue
                abs_tol = 1e-6
                rel_tol = 0.0 if gold_is_int else 1e-4
                if _numeric_values_close(cand_val, gold_val, abs_tol=abs_tol, rel_tol=rel_tol):
                    return _result(1.0, True, True, f"exact_entity_numeric_match{suffix}")
                continue
            norm_g = _normalize_entity_alias(g)
            if norm_g and norm_c == norm_g:
                return _result(1.0, True, True, f"exact_entity_alias_match{suffix}")

        c_date = _parse_pure_date(cand_text)
        if c_date is not None:
            for g in valid_golds:
                gold_date = _parse_pure_date(g)
                if gold_date is not None and c_date == gold_date:
                    return _result(1.0, True, True, f"exact_entity_date_match{suffix}")
        return None

    direct_match = _match_entity_candidate(committed)
    if direct_match is not None:
        return direct_match

    paren_m = re.match(r"^(?P<head>[^()]+?)\s*\((?P<gloss>[^()]{1,120})\)\s*$", committed)
    if paren_m is not None:
        gloss = paren_m.group("gloss")
        if not re.search(r"(?:\b(?:or|vs\.?|versus|alternatively)\b|/)", gloss, re.IGNORECASE):
            head_match = _match_entity_candidate(
                paren_m.group("head").strip(), suffix="_parenthetical"
            )
            if head_match is not None:
                return head_match

    return _result(0.0, False, True, "entity_alias_mismatch")


_MODE_ALIASES: dict[str, str] = {
    "numeric": "numeric",
    "set_diff": "set_diff",
    "list": "set_diff",
    "policy": "policy",
    "choice": "choice",
    "mcqa_letter": "choice",
    "multiple_choice": "choice",
    "exact": "exact",
    "entity_aliases": "exact",
    "text": "text",
    "unanswerable": "unanswerable",
}


def _infer_scoring_mode(metadata: dict[str, Any]) -> str:
    if bool(metadata.get("unanswerable", False)):
        return "unanswerable"
    explicit = str(metadata.get("scoring_mode") or "").strip().lower()
    if explicit in _MODE_ALIASES:
        return _MODE_ALIASES[explicit]
    family = str(metadata.get("family") or "").strip().lower()
    if family == "cross_doc_numeric":
        return "numeric"
    if family in ("set_diff", "set_diff_and_ranking"):
        return "set_diff"
    if family == "conditional_policy_rule":
        return "policy"
    if family in ("choice", "multiple_choice", "mcqa_letter"):
        return "choice"
    if family in ("exact", "entity_aliases", "multihop_qa"):
        return "exact"
    if metadata.get("expected_value") is not None or metadata.get("expected_number") is not None:
        return "numeric"
    if metadata.get("expected_list"):
        return "set_diff"
    if metadata.get("expected_polarity"):
        return "policy"
    if isinstance(metadata.get("options"), list) and metadata.get("options"):
        return "choice"
    if "answer_aliases" in metadata:
        return "exact"
    return "text"


def validate_multidoc_metadata(metadata: Any) -> str | None:
    """Return a plain-English problem if ``metadata`` cannot be graded, else ``None``.

    Accepts a ``dict`` or a JSON-encoded object string. Used both pre-flight
    (``actuator.probes.reward._verifier_problem``) and inside
    :func:`score_multidoc_response` so malformed dataset rows never crash a GRPO run.
    """
    if isinstance(metadata, str):
        try:
            meta = json.loads(metadata)
        except ValueError as exc:
            return f"metadata JSON could not be parsed ({exc})"
    elif isinstance(metadata, dict):
        meta = metadata
    else:
        return f"metadata must be a dict or JSON object string, got {type(metadata).__name__}"

    if not isinstance(meta, dict):
        return f"metadata JSON must decode to an object, got {type(meta).__name__}"

    explicit = str(meta.get("scoring_mode") or "").strip().lower()
    if explicit and explicit not in _MODE_ALIASES:
        return f"unknown scoring_mode {explicit!r}"

    mode = _infer_scoring_mode(meta)
    if mode == "unanswerable":
        return None
    if mode == "numeric":
        raw_val = meta.get("expected_value")
        if raw_val is None:
            raw_val = meta.get("expected_number")
        if raw_val is None or isinstance(raw_val, bool):
            return "numeric metadata requires 'expected_value' or 'expected_number'"
        try:
            fval = float(raw_val)
        except (TypeError, ValueError):
            return f"numeric metadata expected_value is not a number: {raw_val!r}"
        if not math.isfinite(fval):
            return f"numeric metadata expected_value must be finite, got {raw_val!r}"
        return None
    if mode == "set_diff":
        order_mode = str(meta.get("order_mode") or "ordered_asc").strip().lower()
        if order_mode not in ("ordered_asc", "ordered_desc", "ordered_exact", "unordered"):
            return f"unsupported list order_mode {order_mode!r}"
        return None
    if mode == "policy":
        expected_polarity = str(meta.get("expected_polarity") or "").strip().upper()
        if expected_polarity not in ("YES", "NO"):
            return f"policy metadata requires expected_polarity in YES/NO, got {expected_polarity!r}"
        exp_date = meta.get("expected_date")
        if exp_date:
            try:
                _parse_iso_date(str(exp_date))
            except ValueError as exc:
                return str(exc)
        return None
    if mode == "choice":
        expected = str(meta.get("gold_answer") or meta.get("expected_text") or "").strip().upper()
        if expected not in ("A", "B", "C", "D"):
            return f"choice metadata requires gold_answer in A/B/C/D, got {expected!r}"
        return None
    if mode == "exact":
        gold = str(meta.get("gold_answer") or meta.get("expected_text") or "").strip()
        aliases = [
            str(v).strip()
            for key in ("answer_aliases", "accepted_aliases")
            for v in (meta.get(key) if isinstance(meta.get(key), list) else ())
            if str(v).strip()
        ]
        if not gold and not aliases:
            return "exact metadata requires non-empty 'gold_answer', 'expected_text', or 'answer_aliases'"
        return None
    if mode == "text":
        expected_text = str(meta.get("expected_text") or meta.get("gold_answer") or "").strip()
        if not expected_text:
            return "text metadata requires non-empty 'expected_text' or 'gold_answer'"
        return None
    return f"unknown scoring_mode {mode!r}"


def score_multidoc_response(response: str, metadata: dict[str, Any] | str) -> dict[str, Any]:
    """Deterministically score a single model response against multi-doc oracle metadata.

    Parameters
    ----------
    response:
        Raw model generation (may include ``<think>...</think>`` and ``<answer>...</answer>``).
    metadata:
        Oracle metadata dict (or JSON-encoded string of that dict).

    Returns
    -------
    dict
        ``{"reward": float, "exact_match": bool, "format_ok": bool, "reason": str}``
    """
    if isinstance(metadata, str):
        try:
            meta = json.loads(metadata)
        except ValueError:
            return _result(0.0, False, False, "invalid_metadata_json")
    elif isinstance(metadata, dict):
        meta = metadata
    else:
        return _result(0.0, False, False, "invalid_metadata_type")

    if not isinstance(meta, dict):
        return _result(0.0, False, False, "invalid_metadata_type")

    problem = validate_multidoc_metadata(meta)
    if problem is not None:
        return _result(0.0, False, False, f"invalid_metadata:{problem}")

    mode = _infer_scoring_mode(meta)
    committed, has_tag, extract_note = extract_committed_answer(
        response,
        is_list_task=(mode == "set_diff"),
    )

    if not committed:
        return _result(0.0, False, False, extract_note)

    if bool(meta.get("require_answer_tag", False)) and not has_tag:
        return _result(0.0, False, False, "missing_answer_tag")

    if mode == "unanswerable":
        return _score_unanswerable(committed, meta)
    if mode == "numeric":
        return _score_numeric(committed, meta, has_tag)
    if mode == "set_diff":
        return _score_list(committed, meta, has_tag)
    if mode == "policy":
        return _score_policy(committed, meta, has_tag)
    if mode == "choice":
        return _score_choice(committed, meta, has_tag)
    if mode == "exact":
        return _score_exact_aliases(committed, meta, has_tag)
    if mode == "text":
        return _score_text(committed, meta, has_tag)
    return _result(0.0, False, False, f"unknown_scoring_mode:{mode}")


def _content_to_text(content: Any) -> str:
    """Flatten string or structured chat content-block lists into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text_val = item.get("text")
                if text_val is None and "content" in item:
                    text_val = item.get("content")
                if isinstance(text_val, str):
                    parts.append(text_val)
        return "".join(parts)
    return str(content)


def _extract_completion_text(completion: Any) -> str:
    """Handle plain string completions, chat message dicts, and structured content lists."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict) and "content" in last:
            return _content_to_text(last["content"])
        if all(isinstance(item, dict) and "text" in item for item in completion):
            return _content_to_text(completion)
    if isinstance(completion, dict) and "content" in completion:
        return _content_to_text(completion["content"])
    return _content_to_text(completion)


def _prompt_ends_with_open_think(prompt: Any) -> bool:
    """Return True if a prompt string or chat tail opens an unclosed ``<think>`` tag."""
    text = ""
    if isinstance(prompt, str):
        text = prompt
    elif isinstance(prompt, list) and prompt:
        last = prompt[-1]
        if isinstance(last, dict) and "content" in last:
            text = _content_to_text(last["content"])
        elif all(isinstance(item, dict) and "text" in item for item in prompt):
            text = _content_to_text(prompt)
    elif isinstance(prompt, dict) and "content" in prompt:
        text = _content_to_text(prompt["content"])
    return bool(text and _END_OPEN_THINK_RE.search(text))


def multidoc_reward_fn(
    completions: list[Any],
    prompts: list[Any] | None = None,
    metadata: list[dict[str, Any] | str | None] | None = None,
    **kwargs: Any,
) -> list[float]:
    """TRL / Actuator GRPO batch reward function wrapping :func:`score_multidoc_response`.

    Resolves grading references per row in priority order: ``metadata`` -> ``metadata_json`` ->
    ``answer`` -> ``solution``. Missing, blank, or malformed per-row metadata scores ``0.0``
    without crashing mid-training.
    """
    metadata_json = kwargs.get("metadata_json")
    answers = kwargs.get("answer")
    solutions = kwargs.get("solution")
    sources = [
        ("metadata", metadata),
        ("metadata_json", metadata_json),
        ("answer", answers),
        ("solution", solutions),
    ]
    present = [(name, col) for name, col in sources if col is not None]
    if not present:
        raise ValueError(
            "multidoc_reward_fn requires 'metadata', 'metadata_json', 'answer', or 'solution' "
            "column in dataset"
        )
    for name, col in present:
        if len(col) != len(completions):
            raise ValueError(
                f"Length mismatch: {len(completions)} completions vs {len(col)} {name} entries"
            )
    if prompts is not None and len(prompts) != len(completions):
        raise ValueError(
            f"Length mismatch: {len(completions)} completions vs {len(prompts)} prompts"
        )
    rewards: list[float] = []
    for idx, comp in enumerate(completions):
        row_meta: dict[str, Any] | str | None = None
        if metadata is not None and metadata[idx] is not None:
            row_meta = metadata[idx]
        elif metadata_json is not None and metadata_json[idx] is not None:
            row_meta = metadata_json[idx]
        if row_meta is None and answers is not None and answers[idx] is not None:
            ans_s = str(answers[idx]).strip()
            if ans_s:
                row_meta = {"scoring_mode": "exact", "gold_answer": ans_s}
        if row_meta is None and solutions is not None and solutions[idx] is not None:
            sol_s = str(solutions[idx]).strip()
            if sol_s:
                row_meta = {"scoring_mode": "exact", "gold_answer": sol_s}

        if row_meta is None:
            rewards.append(0.0)
            continue

        text = _extract_completion_text(comp)
        if (
            prompts is not None
            and _prompt_ends_with_open_think(prompts[idx])
            and not _START_OPEN_THINK_RE.match(text)
        ):
            text = f"<think>\n{text}"
        res = score_multidoc_response(text, row_meta)
        rewards.append(float(res["reward"]))
    return rewards

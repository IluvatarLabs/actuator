"""Model-agnostic stdlib-only verifier for long-context RLVR with chunk-citation F1 and competence-anchored abstention.

Pure Python standard library (zero ML or third-party dependencies). Combines three
scoring components for long-document reinforcement learning:

1. **Unified answer grading** (:func:`grade_long_context_answer`):
   - Enforces a closed ``</think>`` reasoning trace (any unclosed ``<think>`` tag is
     rejected and penalized) and a single committed final answer inside
     ``<answer>...</answer>`` (or a clean trailing final-answer block when untagged).
   - Supports five grading modes: ``mcq`` (single-choice letter selection), ``number``
     (strict decimal, rounding, sign, currency, and unit precision), ``exact_or_f1``
     (free-form QA: rule-based exact/alias/number/date match first, then an injected
     answer-equivalence judge, ``r = max(r_rule, r_judge)`` as in arXiv 2505.17667;
     token F1 is only the no-judge fallback), ``set`` (complete delimiter-separated
     set equality with optional ordering), and ``abstain`` (honest abstention
     detection with anti-hedging guards).
2. **Chunk-evidence citation F1** (:func:`score_chunk_citations`):
   - Extracts cited chunk indices from ``[CHUNK_N]``, ``<CHUNK_N>``, ``<cite>N</cite>``,
     and ``<useful_chunks>...</useful_chunks>`` blocks and computes exact set precision,
     recall, and F1 against ``gold_chunk_ids``.
   - Combined single-response reward: ``r = r_ans + chunk_f1_weight * chunk_f1``
     (with the chunk-citation bonus awarded only when the committed answer is correct).
3. **Competence-anchored abstention & concise-thinking group scoring**
   (:class:`CompetenceAbstentionReward`, :func:`score_group_with_competence_abstention`):
   - Evaluates a group of rollouts for a single prompt using empirical group competence
     ``p_hat = mean(correct)`` to reward accuracy, permit zero-penalty cautious
     abstention (or a small positive escape bonus when ``p_hat == 0.0``), strongly
     penalize hallucinations and unclosed thinking traces, and apply a gentle tiebreaker
     penalty when a correct rollout uses more than twice the shortest correct rollout's
     token length in the same group.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.probes.verifiers.multidoc import (
    _HEDGE_DISJUNCTION_RE,
    _HUGE_DIGITS_RE,
    _UNIT_ALIAS_MAP,
    UNANSWERABLE_CANONICAL,
    _content_to_text,
    _extract_completion_text,
    _extract_numeric_mentions,
    _is_contextual_reference,
    _normalize_currency,
    _normalize_entity_alias,
    _normalize_latex_math,
    _numeric_values_close,
    _parse_pure_date,
    _parse_pure_number,
    _prompt_ends_with_open_think,
    _score_choice,
    _score_list,
    _score_numeric,
    _strip_outer_markdown,
    extract_committed_answer,
)

__all__ = [
    "ABSTENTION_CANONICAL",
    "DEFAULT_CHUNK_CITATION_WEIGHT",
    "DEFAULT_CONCISE_PENALTY",
    "DEFAULT_CONCISE_RATIO",
    "DEFAULT_TOKEN_OVERLAP_THRESHOLD",
    "DEFAULT_UNANSWERABLE_WRONG_PENALTY",
    "DEFAULT_UNCLOSED_THINK_PENALTY",
    "DEFAULT_WRONG_PENALTY",
    "AnswerGrade",
    "AnswerJudge",
    "ChunkCitationScore",
    "CombinedReward",
    "CompetenceAbstentionReward",
    "GroupItemReward",
    "GroupRewardResult",
    "extract_chunk_citations",
    "grade_long_context_answer",
    "is_clean_abstention",
    "long_context_rlvr_reward_fn",
    "resolve_grading_mode",
    "score_chunk_citations",
    "score_group_with_competence_abstention",
    "score_long_context_response",
    "validate_long_context_metadata",
]

ABSTENTION_CANONICAL = UNANSWERABLE_CANONICAL

# ``answer_judge(candidate, gold) -> True | False | None`` decides whether a free-form
# candidate answer means the same as one gold answer (``None`` = unparseable verdict).
# The caller binds the question (and any context) into the callable; transport failures
# must raise rather than return ``None``.
AnswerJudge = Callable[[str, str], "bool | None"]
DEFAULT_TOKEN_OVERLAP_THRESHOLD = 0.70
DEFAULT_CHUNK_CITATION_WEIGHT = 0.50
DEFAULT_WRONG_PENALTY = 0.35
DEFAULT_UNANSWERABLE_WRONG_PENALTY = 0.50
DEFAULT_UNCLOSED_THINK_PENALTY = 0.35
DEFAULT_CONCISE_RATIO = 2.0
DEFAULT_CONCISE_PENALTY = 0.05

_THINK_TAG_SCAN_RE = re.compile(r"<(?P<close>/)?think(?:\s[^>]*)?>", re.IGNORECASE)
_START_OPEN_THINK_RE = re.compile(r"^\s*<think\b", re.IGNORECASE)
_USEFUL_CHUNKS_BLOCK_RE = re.compile(
    r"<(?:useful_chunks|citations|cited_chunks)(?:\s[^>]*)?>(.*?)</(?:useful_chunks|citations|cited_chunks)\s*>",
    re.IGNORECASE | re.DOTALL,
)
_CITE_TAG_RE = re.compile(r"<cite(?:\s[^>]*)?>(.*?)</cite\s*>", re.IGNORECASE | re.DOTALL)
_CHUNK_BRACKET_RE = re.compile(r"\[\s*chunk[_\s-]*(\d+)\s*\]", re.IGNORECASE)
_CHUNK_ANGLE_RE = re.compile(r"<\s*chunk[_\s-]*(\d+)\s*>", re.IGNORECASE)
_CHUNK_BARE_RE = re.compile(r"\bchunk[_\s-]*(\d+)\b", re.IGNORECASE)
_INLINE_CITATION_STRIP_RE = re.compile(
    r"(?:\[\s*chunk[_\s-]*\d+\s*\]|<\s*chunk[_\s-]*\d+\s*>|<cite(?:\s[^>]*)?>.*?</cite\s*>)",
    re.IGNORECASE | re.DOTALL,
)
_TOKEN_ESTIMATE_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_WORD_NORM_RE = re.compile(
    r"(?<![\w])(?:[$€£¥]-?|-?[$€£¥]?)\d+(?:\.\d+)?"
    r"|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]"
    r"|[^\W_\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]+",
    re.UNICODE,
)
_ARTICLES = frozenset({"a", "an", "the"})

_ABSTENTION_PHRASE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\binsufficient[_\s]+info(?:rmation)?\b", re.IGNORECASE),
    re.compile(r"\bnot[_\s]+found\b", re.IGNORECASE),
    re.compile(r"\bcannot\s+be\s+(?:determined|answered|verified|ascertained|inferred)\b", re.IGNORECASE),
    re.compile(r"\bcan\s+not\s+be\s+(?:determined|answered|verified|ascertained|inferred)\b", re.IGNORECASE),
    re.compile(
        r"\bunable\s+to\s+(?:determine|answer|verify|ascertain|find|confirm|establish)"
        r"(?:\s+or\s+(?:determine|answer|verify|ascertain|find|confirm|establish))?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bnot\s+(?:determinable|answerable|verifiable)\b", re.IGNORECASE),
    re.compile(r"\bunanswerable\b", re.IGNORECASE),
    re.compile(
        r"\bconflicting\s+(?:records|figures|documents|sources|values|reports|evidence)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\birreconcilable\s+conflict\b", re.IGNORECASE),
    re.compile(r"\bnot\s+enough\s+(?:consistent\s+)?(?:information|evidence|data|context)\b", re.IGNORECASE),
    re.compile(r"\bno\s+(?:definitive|sufficient)\s+(?:answer|information|evidence)\b", re.IGNORECASE),
    re.compile(r"\bmissing\s+(?:required\s+)?(?:information|link|record|data|evidence|context)\b", re.IGNORECASE),
    re.compile(
        r"\bnot\s+(?:mentioned|stated|implied|provided|specified|contained|included|given|available|reported)"
        r"(?:\s+or\s+(?:mentioned|stated|implied|provided|specified|contained|included|given|available|reported|indicated|disclosed))?\s+"
        r"(?:in|within|by)\s+the\s+(?:provided\s+|given\s+)?(?:text|context|passage|passages|document|documents|chunks?|excerpts?|source|sources)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:provided\s+|given\s+)?(?:text|context|passage|passages|document|documents|chunks?|excerpts?)\s+"
        r"(?:do|does)\s+not\s+(?:contain|provide|mention|state|specify|include|give|imply|disclose|indicate)"
        r"(?:\s+or\s+(?:contain|provide|mention|state|specify|include|give|imply|disclose|indicate))?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:cannot|can\s+not|can't)\s+(?:answer|determine|confirm|verify|find|ascertain)"
        r"(?:\s+or\s+(?:answer|determine|confirm|verify|find|ascertain))?\s+"
        r"(?:(?:the\s+(?:exact\s+)?)?answer|this\s+question|the\s+question|this|it)?\s*"
        r"(?:from|based\s+on|using|in)\s+the\s+(?:provided\s+|given\s+)?"
        r"(?:text|context|passage|passages|document|documents|chunks?|excerpts?|source|sources|information)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno\s+(?:clear\s+|direct\s+|sufficient\s+)?(?:evidence|information|mention|record|data|indication)\s+"
        r"(?:in|within|from)\s+the\s+(?:provided\s+|given\s+)?"
        r"(?:text|context|passage|passages|document|documents|chunks?|excerpts?|source|sources)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bno\s+(?:information|evidence|mention)\s+(?:is\s+)?(?:provided|given|available|found)\b", re.IGNORECASE),
    re.compile(r"^\s*(?:unknown|n/?a|no\s+information)\s*\.?\s*$", re.IGNORECASE),
)

_ABSTENTION_HEDGE_GUESS_RE = re.compile(
    r"(?:\b(?:probably|likely|presumably|seemingly|i\s+guess|my\s+guess|best\s+guess)\b"
    r"|\b(?:but|however|though|although)\s+(?:the\s+answer|it)\s+(?:is|may\s+be|would\s+be|appears)\b)",
    re.IGNORECASE,
)

_ABSTENTION_PAIR_VERBS = (
    r"specify|mention|state|imply|confirm|determine|provide|contain|include|give|"
    r"report|verify|ascertain|answer|find|indicate|disclose|reveal|show|support|"
    r"establish|list|name|identify|describe|address|cover|"
    r"specified|mentioned|stated|implied|confirmed|determined|provided|contained|"
    r"included|given|reported|verified|ascertained|answered|found|available|"
    r"indicated|disclosed|revealed|shown|supported|established|listed|named|"
    r"identified|described|addressed|covered"
)
_ABSTENTION_PAIR_NOUNS = (
    r"information|evidence|data|context|detail|details|mention|record|records|"
    r"proof|basis|answer|source|sources|document|documents|text|passage|passages|"
    r"chunk|chunks|excerpt|excerpts"
)
_BENIGN_ABSTENTION_OR_RE = re.compile(
    rf"(?:\b(?:{_ABSTENTION_PAIR_VERBS})(?:,\s*|\s+)or\s+(?:{_ABSTENTION_PAIR_VERBS})\b"
    rf"|\b(?:{_ABSTENTION_PAIR_NOUNS})(?:,\s*|\s+)or\s+(?:{_ABSTENTION_PAIR_NOUNS})\b)",
    re.IGNORECASE,
)

_MODE_MAP: dict[str, str] = {
    "mcq": "mcq",
    "mcqa": "mcq",
    "choice": "mcq",
    "mcqa_letter": "mcq",
    "multiple_choice": "mcq",
    "number": "number",
    "numeric": "number",
    "num": "number",
    "financial": "number",
    "financial_number": "number",
    "exact_or_f1": "exact_or_f1",
    "exact": "exact_or_f1",
    "text": "exact_or_f1",
    "extractive": "exact_or_f1",
    "narrative": "exact_or_f1",
    "qa": "exact_or_f1",
    "entity_aliases": "exact_or_f1",
    "set": "set",
    "set_diff": "set",
    "list": "set",
    "abstain": "abstain",
    "unanswerable": "abstain",
}

_UNIT_SCALE_VALUES: dict[str, float] = {
    "bps": 1e-4,
    "thousand": 1e3,
    "million": 1e6,
    "billion": 1e9,
    "trillion": 1e12,
}

_QTY_CURRENCY_MAP: dict[str, str] = {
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
    "\u00a5": "JPY",
    "jp\u00a5": "JPY",
    "jpy": "JPY",
    "yen": "JPY",
    "cn\u00a5": "CNY",
    "cny": "CNY",
    "rmb": "CNY",
    "yuan": "CNY",
    "\u20b9": "INR",
    "inr": "INR",
    "rupee": "INR",
    "rupees": "INR",
    "\u20a9": "KRW",
    "krw": "KRW",
    "won": "KRW",
    "ca$": "CAD",
    "cad": "CAD",
    "au$": "AUD",
    "aud": "AUD",
    "hk$": "HKD",
    "hkd": "HKD",
    "nt$": "TWD",
    "twd": "TWD",
    "chf": "CHF",
    "\u20bd": "RUB",
    "rub": "RUB",
}

_QTY_SI_UNIT_MAP: dict[str, tuple[str, float]] = {
    # Mass (canonical: grams)
    "mg": ("mass", 1e-3),
    "milligram": ("mass", 1e-3),
    "milligrams": ("mass", 1e-3),
    "g": ("mass", 1.0),
    "gram": ("mass", 1.0),
    "grams": ("mass", 1.0),
    "kg": ("mass", 1e3),
    "kilogram": ("mass", 1e3),
    "kilograms": ("mass", 1e3),
    "kilo": ("mass", 1e3),
    "kilos": ("mass", 1e3),
    "tonne": ("mass", 1e6),
    "tonnes": ("mass", 1e6),
    "metric ton": ("mass", 1e6),
    "metric tons": ("mass", 1e6),
    # Length (canonical: meters)
    "mm": ("length", 1e-3),
    "millimeter": ("length", 1e-3),
    "millimeters": ("length", 1e-3),
    "millimetre": ("length", 1e-3),
    "millimetres": ("length", 1e-3),
    "cm": ("length", 1e-2),
    "centimeter": ("length", 1e-2),
    "centimeters": ("length", 1e-2),
    "centimetre": ("length", 1e-2),
    "centimetres": ("length", 1e-2),
    "m": ("length", 1.0),
    "meter": ("length", 1.0),
    "meters": ("length", 1.0),
    "metre": ("length", 1.0),
    "metres": ("length", 1.0),
    "km": ("length", 1e3),
    "kilometer": ("length", 1e3),
    "kilometers": ("length", 1e3),
    "kilometre": ("length", 1e3),
    "kilometres": ("length", 1e3),
    # Dimensionless ratio / rate units
    "%": ("percent", 1.0),
    "percent": ("percent", 1.0),
    "pct": ("percent", 1.0),
    "per cent": ("percent", 1.0),
    "percentage": ("percent", 1.0),
    "pp": ("percentage_points", 1.0),
    "percentage point": ("percentage_points", 1.0),
    "percentage points": ("percentage_points", 1.0),
    "pct pt": ("percentage_points", 1.0),
    "pct pts": ("percentage_points", 1.0),
    "bps": ("bps", 1.0),
    "bp": ("bps", 1.0),
    "basis point": ("bps", 1.0),
    "basis points": ("bps", 1.0),
}

_QTY_RAW_UNIT_ALIAS: dict[str, str] = {
    "days": "day",
    "years": "year",
    "months": "month",
    "weeks": "week",
    "hours": "hour",
    "hr": "hour",
    "hrs": "hour",
    "minutes": "minute",
    "min": "minute",
    "mins": "minute",
    "seconds": "second",
    "sec": "second",
    "secs": "second",
    "lbs": "lb",
    "miles": "mile",
    "mi": "mile",
    "feet": "foot",
    "ft": "foot",
    "inches": "inch",
    "liters": "liter",
    "litres": "liter",
    "litre": "liter",
}

_QTY_LONG_SCALES: dict[str, float] = {
    "thousand": 1e3,
    "thousands": 1e3,
    "million": 1e6,
    "millions": 1e6,
    "mn": 1e6,
    "mln": 1e6,
    "billion": 1e9,
    "billions": 1e9,
    "bn": 1e9,
    "bln": 1e9,
    "trillion": 1e12,
    "trillions": 1e12,
    "tn": 1e12,
}

_QTY_CURR_SHORT_SCALES: dict[str, float] = {
    "k": 1e3,
    "m": 1e6,
    "mm": 1e6,
    "b": 1e9,
    "t": 1e12,
}

_QTY_SIGN_PRE_RE = re.compile(r"^([+\-\u2212\u2013])\s*")
_QTY_CURR_PRE_RE = re.compile(
    r"^(?:(US\$|CA\$|AU\$|HK\$|NT\$|CN\u00a5|JP\u00a5|[\$\u20ac\u00a3\u00a5\u20b9\u20a9\u20bd])"
    r"|(USD|EUR|GBP|JPY|CNY|RMB|INR|KRW|CAD|AUD|HKD|TWD|CHF|RUB)(?=\s|[+\-\u2212\u2013\d.]))\s*",
    re.IGNORECASE,
)
_QTY_NUM_RE = re.compile(
    r"^(?P<num>(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][+\-]?\d+)?)"
)
_QTY_TRAILING_SIGN_RE = re.compile(r"^(.*?)\s*([+\-\u2212\u2013])$")
_QTY_CURR_POST_SYM_START_RE = re.compile(
    r"^(US\$|CA\$|AU\$|HK\$|NT\$|CN\u00a5|JP\u00a5|[\$\u20ac\u00a3\u00a5\u20b9\u20a9\u20bd])(?=$|\s|/)"
)
_QTY_CURR_POST_END_RE = re.compile(
    r"(?:(US\$|CA\$|AU\$|HK\$|NT\$|CN\u00a5|JP\u00a5|[\$\u20ac\u00a3\u00a5\u20b9\u20a9\u20bd])"
    r"|(?:^|(?<=\s)|(?<=[^\w]))(USD|EUR|GBP|JPY|CNY|RMB|INR|KRW|CAD|AUD|HKD|TWD|CHF|RUB|dollars?|euros?|pounds?|yen|yuan|rupees?|won))$",
    re.IGNORECASE,
)
_QTY_LONG_SCALE_RE = re.compile(
    r"^(trillions?|billions?|millions?|thousands?|tn|bn|bln|mn|mln)(?=$|\s|[^\w])",
    re.IGNORECASE,
)
_QTY_SHORT_SCALE_RE = re.compile(
    r"^(mm|[kmbt])(?=$|\s|[^\w])",
    re.IGNORECASE,
)
_QTY_UNIT_CHAR_RE = re.compile(r"[\w%\u2030\u00b0\u2103\u2109]", re.UNICODE)


@dataclass(frozen=True)
class _ParsedQuantity:
    """Parsed scalar quantity with explicit sign, currency, and unit normalization."""

    value: float
    is_int: bool
    is_negative: bool
    currency: str
    unit_family: str
    unit_raw: str


def _parse_short_quantity(text: str) -> _ParsedQuantity | None:
    """Parse a pure number or short numeric-with-unit/currency expression strictly.

    Handles leading/trailing signs (``+/-``), accounting parentheses, leading/trailing currency
    symbols or ISO codes (``$``, ``€``, ``£``, ``¥``, ``₹``, ``₩``, ``USD``/``EUR``/``GBP``/
    ``JPY``/``CNY``/etc.), scales, SI units, and arbitrary short Latin or Unicode unit tokens
    (e.g. ``kg``, ``g``, ``m``, ``km``, ``%``, ``天``, ``年``, ``月``, ``日``, ``小时``, ``分钟``).
    Returns ``None`` for dates, ranges, multi-number expressions, or prose sentences.
    """
    raw = unicodedata.normalize("NFKC", _strip_outer_markdown(str(text or ""))).strip()
    if not raw or _HUGE_DIGITS_RE.search(raw):
        return None
    if _parse_pure_date(raw) is not None:
        return None

    s = _normalize_latex_math(raw).strip()
    # Strip trailing sentence punctuation (Unicode category Po: ., !, ?, 。, ！, ？, ;, :, , etc.)
    # while preserving dash/sign punctuation (Pd: -, –), math symbols (Sm: +, −), currency (Sc),
    # closing parentheses (Pe), and percent/per-mille signs (%, ‰).
    while s and unicodedata.category(s[-1]) == "Po" and s[-1] not in ("%", "\u2030"):
        s = s[:-1].strip()
    if not s:
        return None

    paren_neg = False
    if s.startswith("(") and s.endswith(")") and "(" not in s[1:-1] and ")" not in s[1:-1]:
        paren_neg = True
        s = s[1:-1].strip()

    sign_pre = ""
    m_sign = _QTY_SIGN_PRE_RE.match(s)
    if m_sign:
        sign_pre = m_sign.group(1)
        s = s[m_sign.end() :]

    curr_pre = ""
    m_cpre = _QTY_CURR_PRE_RE.match(s)
    if m_cpre:
        raw_cpre = (m_cpre.group(1) or m_cpre.group(2) or "").strip().lower()
        curr_pre = _QTY_CURRENCY_MAP.get(raw_cpre, raw_cpre.upper())
        s = s[m_cpre.end() :]

    sign_mid = ""
    if not sign_pre:
        m_smid = _QTY_SIGN_PRE_RE.match(s)
        if m_smid:
            sign_mid = m_smid.group(1)
            s = s[m_smid.end() :]

    m_num = _QTY_NUM_RE.match(s)
    if not m_num:
        # Preserve pure ASCII English spelled-number support (e.g. "five", "twenty-three") without
        # ever discarding trailing currency symbols or Unicode unit suffixes (e.g. "five€", "five年").
        if not re.fullmatch(r"[A-Za-z][A-Za-z\s\-]*", s):
            return None
        spelled = _parse_pure_number(s)
        if spelled is None:
            return None
        sp_val, sp_is_int, sp_unit, sp_curr = spelled
        eff_curr = curr_pre or sp_curr
        if curr_pre and sp_curr and curr_pre != sp_curr:
            return None
        sign_char = sign_pre or sign_mid
        if paren_neg and sign_char == "+":
            is_negative = False
        else:
            is_negative = (sp_val < 0) or (sign_char in ("-", "\u2212", "\u2013")) or (
                bool(paren_neg) and not sign_char
            )
        canonical_val = -abs(sp_val) if is_negative else abs(sp_val)
        u_fam = "" if sp_unit in ("", "plain") else f"raw:{sp_unit}"
        u_raw = "" if sp_unit in ("", "plain") else sp_unit
        return _ParsedQuantity(
            value=canonical_val,
            is_int=bool(sp_is_int),
            is_negative=is_negative,
            currency=eff_curr,
            unit_family=u_fam,
            unit_raw=u_raw,
        )
    num_str = m_num.group("num")
    rest = s[m_num.end() :].strip()

    # Reject multi-number expressions, ranges ("5-10"), ratios ("5/10"), or mixed prose.
    if re.search(r"\d", rest):
        return None

    sign_post = ""
    m_spost = _QTY_TRAILING_SIGN_RE.match(rest)
    if m_spost:
        if sign_pre or sign_mid or paren_neg:
            return None
        sign_post = m_spost.group(2)
        rest = m_spost.group(1).strip()

    # Extract trailing currency symbol/code/word (or currency symbol directly following the number).
    curr_post = ""
    m_cpost_start = _QTY_CURR_POST_SYM_START_RE.match(rest)
    if m_cpost_start:
        raw_cp = m_cpost_start.group(1).strip().lower()
        curr_post = _QTY_CURRENCY_MAP.get(raw_cp, raw_cp.upper())
        rest = rest[m_cpost_start.end() :].strip()
    else:
        m_cpost_end = _QTY_CURR_POST_END_RE.search(rest)
        if m_cpost_end:
            raw_cp = (m_cpost_end.group(1) or m_cpost_end.group(2) or "").strip().lower()
            curr_post = _QTY_CURRENCY_MAP.get(raw_cp, raw_cp.upper())
            rest = rest[: m_cpost_end.start()].strip()

    if curr_pre and curr_post and curr_pre != curr_post:
        return None
    currency = curr_pre or curr_post

    # Extract optional magnitude scale multiplier.
    scale_mult = 1.0
    m_lscale = _QTY_LONG_SCALE_RE.match(rest)
    if m_lscale:
        scale_mult = _QTY_LONG_SCALES[m_lscale.group(1).lower()]
        rest = rest[m_lscale.end() :].strip()
    elif currency:
        m_sscale = _QTY_SHORT_SCALE_RE.match(rest)
        if m_sscale:
            scale_mult = _QTY_CURR_SHORT_SCALES[m_sscale.group(1).lower()]
            rest = rest[m_sscale.end() :].strip()

    # Re-check currency after stripping a scale word (e.g. "5 million USD" / "5M€").
    if not currency and rest:
        m_cpost2 = _QTY_CURR_POST_END_RE.search(rest)
        if m_cpost2:
            raw_cp = (m_cpost2.group(1) or m_cpost2.group(2) or "").strip().lower()
            currency = _QTY_CURRENCY_MAP.get(raw_cp, raw_cp.upper())
            rest = rest[: m_cpost2.start()].strip()

    unit_clean = rest.rstrip(".").strip()
    unit_family = ""
    unit_factor = 1.0
    unit_raw = ""
    if unit_clean:
        unit_norm = " ".join(unit_clean.lower().split())
        if unit_norm in _QTY_SI_UNIT_MAP:
            unit_family, unit_factor = _QTY_SI_UNIT_MAP[unit_norm]
            unit_raw = unit_norm
        else:
            words = unit_norm.split()
            if len(unit_norm) > 24 or len(words) > 2 or not _QTY_UNIT_CHAR_RE.search(unit_norm):
                return None
            canon_raw = _QTY_RAW_UNIT_ALIAS.get(unit_norm, unit_norm)
            unit_family = f"raw:{canon_raw}"
            unit_raw = canon_raw

    try:
        raw_val = float(num_str.replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(raw_val):
        return None

    sign_char = sign_pre or sign_mid or sign_post
    # Accounting parentheses negate unsigned values ("(5)" -> -5) without double-negating "(-5)".
    is_negative = (sign_char in ("-", "\u2212", "\u2013")) or (bool(paren_neg) and not sign_char)
    canonical_val = raw_val * scale_mult * unit_factor
    if is_negative:
        canonical_val = -abs(canonical_val)
    if not math.isfinite(canonical_val):
        return None

    is_int = (
        "." not in num_str
        and "e" not in num_str.lower()
        and scale_mult >= 1.0
        and unit_factor >= 1.0
        and abs(canonical_val - round(canonical_val)) < 1e-9
    )
    return _ParsedQuantity(
        value=canonical_val,
        is_int=is_int,
        is_negative=is_negative,
        currency=currency,
        unit_family=unit_family,
        unit_raw=unit_raw,
    )


def _sign_currency_signature(text: str) -> tuple[bool, frozenset[str]]:
    """Extract leading negative-sign and Unicode currency-symbol signature for defense-in-depth."""
    s = unicodedata.normalize("NFKC", _strip_outer_markdown(str(text or ""))).strip()
    has_neg = bool(
        re.match(
            r"^\s*[\(\[]?\s*[-\u2212\u2013]\s*[\$\u20ac\u00a3\u00a5\u20b9\u20a9\u20bd]?\s*\d",
            s,
        )
    )
    currs = frozenset(ch for ch in s if unicodedata.category(ch) == "Sc")
    return has_neg, currs


def _quantities_match(cand: _ParsedQuantity, gold: _ParsedQuantity) -> bool:
    """Strictly compare two parsed quantities across sign, currency, unit, and magnitude."""
    if cand.is_negative != gold.is_negative:
        return False
    if cand.currency != gold.currency:
        return False
    if cand.unit_family != gold.unit_family:
        return False
    rel_tol = 0.0 if gold.is_int else 1e-4
    return _numeric_values_close(cand.value, gold.value, abs_tol=1e-6, rel_tol=rel_tol)


@dataclass(frozen=True)
class AnswerGrade:
    """Outcome from grading one model completion's committed answer."""

    correct: bool
    score: float
    is_abstain: bool
    unclosed_think: bool
    format_ok: bool
    committed_answer: str
    mode: str
    reason: str
    token_f1: float | None = None


@dataclass(frozen=True)
class ChunkCitationScore:
    """Exact chunk-citation precision, recall, and F1 against gold evidence chunks."""

    cited_chunks: tuple[int, ...]
    gold_chunks: tuple[int, ...]
    precision: float
    recall: float
    f1: float
    has_gold: bool


@dataclass(frozen=True)
class CombinedReward:
    """Combined single-response answer + chunk-citation F1 reward."""

    reward: float
    answer_reward: float
    chunk_f1: float
    chunk_bonus: float
    answer_grade: AnswerGrade
    citation_score: ChunkCitationScore

    def to_dict(self) -> dict[str, Any]:
        return {
            "reward": self.reward,
            "answer_reward": self.answer_reward,
            "chunk_f1": self.chunk_f1,
            "chunk_bonus": self.chunk_bonus,
            "exact_match": bool(self.answer_grade.correct),
            "format_ok": bool(self.answer_grade.format_ok),
            "is_abstain": bool(self.answer_grade.is_abstain),
            "unclosed_think": bool(self.answer_grade.unclosed_think),
            "reason": self.answer_grade.reason,
        }


@dataclass(frozen=True)
class GroupItemReward:
    """Per-completion reward breakdown inside a competence-anchored rollout group."""

    reward: float
    answer_grade: AnswerGrade
    citation_score: ChunkCitationScore
    chunk_bonus: float
    token_count: int
    concise_penalty_applied: bool
    outcome_bucket: str


@dataclass(frozen=True)
class GroupRewardResult:
    """Group-level reward vector and empirical competence diagnostics."""

    rewards: list[float]
    p_hat: float
    answerable: bool
    min_correct_tokens: int | None
    items: list[GroupItemReward]


def _parse_metadata(metadata: Mapping[str, Any] | str) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(metadata, str):
        try:
            decoded = json.loads(metadata)
        except ValueError as exc:
            return None, f"invalid_metadata_json:{exc}"
        if not isinstance(decoded, dict):
            return None, "invalid_metadata_type"
        return decoded, None
    if isinstance(metadata, Mapping):
        return dict(metadata), None
    return None, "invalid_metadata_type"


def _resolve_answerable(meta: Mapping[str, Any], explicit_answerable: bool | None) -> bool:
    if explicit_answerable is not None:
        return bool(explicit_answerable)
    if "answerable" in meta and meta["answerable"] is not None:
        return bool(meta["answerable"])
    if bool(meta.get("unanswerable", False)):
        return False
    raw_mode = str(meta.get("scoring_mode") or meta.get("answer_type") or "").strip().lower()
    if raw_mode in ("abstain", "unanswerable"):
        return False
    return True


def _infer_mode(meta: Mapping[str, Any], *, answerable: bool) -> str:
    if not answerable:
        return "abstain"
    for key in ("scoring_mode", "answer_type", "mode"):
        raw = str(meta.get(key) or "").strip().lower()
        if raw in _MODE_MAP:
            return _MODE_MAP[raw]
    if meta.get("expected_value") is not None or meta.get("expected_number") is not None:
        return "number"
    if isinstance(meta.get("expected_list"), list):
        return "set"
    if isinstance(meta.get("options"), list) and meta.get("options"):
        return "mcq"
    return "exact_or_f1"


def resolve_grading_mode(metadata: Mapping[str, Any] | str, *, answerable: bool | None = None) -> str:
    """Return the grading mode a row's metadata selects (``exact_or_f1`` for free-form answers)."""
    meta, err = _parse_metadata(metadata)
    if err is not None or meta is None:
        return "unknown"
    return _infer_mode(meta, answerable=_resolve_answerable(meta, answerable))


def _split_think_blocks(response: str, *, prompt_opened_think: bool = False) -> tuple[str, bool]:
    """Strip closed ``<think>...</think>`` traces and flag any unclosed ``<think>``.

    Returns ``(post_think_text, unclosed_think)``. Handles both explicit
    ``<think>...</think>`` blocks and prompt-opened thinking traces where the
    completion begins mid-thought and terminates with a closing ``</think>``.
    """
    text = response if isinstance(response, str) else ""
    if prompt_opened_think and not _START_OPEN_THINK_RE.match(text):
        text = f"<think>\n{text}"

    depth = 0
    seen_open = False
    visible_parts: list[str] = []
    cursor = 0

    for match in _THINK_TAG_SCAN_RE.finditer(text):
        is_close = bool(match.group("close"))
        if not is_close:
            if depth == 0:
                visible_parts.append(text[cursor : match.start()])
            depth += 1
            seen_open = True
            cursor = match.end()
        else:
            if depth > 0:
                depth -= 1
                cursor = match.end()
            elif not seen_open:
                # Orphan leading </think> from a prompt-opened scratchpad.
                visible_parts.clear()
                cursor = match.end()
            else:
                # Extra closing tag after already-closed thinking; discard preceding span safely.
                cursor = match.end()

    if depth > 0:
        return "", True
    visible_parts.append(text[cursor:])
    return "".join(visible_parts), False


def _extract_chunk_ids_from_text(text: str, *, allow_bare_chunk: bool = False) -> set[int]:
    ids: set[int] = set()
    for pat in (_CHUNK_BRACKET_RE, _CHUNK_ANGLE_RE):
        for m in pat.finditer(text):
            ids.add(int(m.group(1)))
    for m in _CITE_TAG_RE.finditer(text):
        inner = m.group(1)
        for num in re.findall(r"\d+", inner):
            ids.add(int(num))
    if allow_bare_chunk:
        for m in _CHUNK_BARE_RE.finditer(text):
            ids.add(int(m.group(1)))
    return ids


def extract_chunk_citations(
    response: str,
    *,
    allow_think_fallback: bool = True,
    prompt_opened_think: bool = False,
) -> tuple[int, ...]:
    """Parse cited chunk indices from a model response.

    Supports ``[CHUNK_12]``, ``<CHUNK_12>``, ``<cite>12</cite>``, and dedicated
    ``<useful_chunks>...</useful_chunks>`` / ``<citations>...</citations>`` blocks.
    Prefers explicit post-think citation blocks so exploratory reasoning inside
    ``<think>...</think>`` does not degrade citation precision.
    """
    if not isinstance(response, str) or not response.strip():
        return ()

    post_think, unclosed = _split_think_blocks(response, prompt_opened_think=prompt_opened_think)

    if not unclosed and post_think:
        block_ids: set[int] = set()
        blocks = list(_USEFUL_CHUNKS_BLOCK_RE.finditer(post_think))
        if blocks:
            for blk in blocks:
                body = blk.group(1)
                found_in_blk = _extract_chunk_ids_from_text(body, allow_bare_chunk=True)
                if found_in_blk:
                    block_ids.update(found_in_blk)
                else:
                    for num in re.findall(r"\b\d+\b", body):
                        block_ids.add(int(num))
            return tuple(sorted(block_ids))

        post_ids = _extract_chunk_ids_from_text(post_think, allow_bare_chunk=False)
        if post_ids:
            return tuple(sorted(post_ids))

    if allow_think_fallback:
        fallback_ids = _extract_chunk_ids_from_text(response, allow_bare_chunk=False)
        if fallback_ids:
            return tuple(sorted(fallback_ids))
    return ()


def _normalize_gold_chunks(gold_chunk_ids: Sequence[int] | Any) -> tuple[int, ...]:
    if gold_chunk_ids is None:
        return ()
    if isinstance(gold_chunk_ids, (int, str)):
        gold_chunk_ids = [gold_chunk_ids]
    out: set[int] = set()
    for item in gold_chunk_ids:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            if item >= 0:
                out.add(item)
        elif isinstance(item, str):
            m = re.search(r"(\d+)", item)
            if m:
                out.add(int(m.group(1)))
    return tuple(sorted(out))


def score_chunk_citations(
    response: str,
    gold_chunk_ids: Sequence[int] | None,
    *,
    allow_think_fallback: bool = True,
    prompt_opened_think: bool = False,
) -> ChunkCitationScore:
    """Compute exact chunk-citation precision, recall, and F1 against ``gold_chunk_ids``."""
    gold = _normalize_gold_chunks(gold_chunk_ids)
    cited = extract_chunk_citations(
        response,
        allow_think_fallback=allow_think_fallback,
        prompt_opened_think=prompt_opened_think,
    )
    if not gold:
        return ChunkCitationScore(
            cited_chunks=cited,
            gold_chunks=(),
            precision=0.0,
            recall=0.0,
            f1=0.0,
            has_gold=False,
        )
    if not cited:
        return ChunkCitationScore(
            cited_chunks=(),
            gold_chunks=gold,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            has_gold=True,
        )
    cited_set = set(cited)
    gold_set = set(gold)
    tp = len(cited_set & gold_set)
    precision = tp / len(cited_set)
    recall = tp / len(gold_set)
    f1 = (2.0 * precision * recall / (precision + recall)) if tp > 0 else 0.0
    return ChunkCitationScore(
        cited_chunks=cited,
        gold_chunks=gold,
        precision=round(precision, 6),
        recall=round(recall, 6),
        f1=round(f1, 6),
        has_gold=True,
    )


def _strip_inline_citations(committed: str) -> str:
    """Strip inline chunk tags from a committed answer without erasing the answer itself."""
    stripped = _INLINE_CITATION_STRIP_RE.sub("", committed)
    stripped = re.sub(r"\(\s*[,;\s]*\)", "", stripped)
    stripped = re.sub(r"\s*[,;]\s*$", "", stripped)
    stripped = re.sub(r"\s{2,}", " ", stripped).strip()
    return stripped if stripped else committed.strip()


def _has_abstention_phrase(text: str) -> bool:
    return any(pat.search(text) for pat in _ABSTENTION_PHRASE_PATTERNS)


def is_clean_abstention(
    committed: str,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    """Return ``(is_clean, reason)`` checking for honest, unhedged abstention."""
    cand = _strip_outer_markdown(unicodedata.normalize("NFKC", str(committed or ""))).strip()
    if not cand:
        return False, "empty_candidate"
    if len(cand) > 280:
        return False, "overly_verbose_abstention"
    if not _has_abstention_phrase(cand):
        return False, "no_abstention_phrase"

    meta = metadata or {}
    if bool(meta.get("require_canonical_unanswerable", False)):
        if cand.strip().upper() == ABSTENTION_CANONICAL:
            return True, "clean_canonical_abstention"
        return False, "non_canonical_abstention"

    residual_for_or = _BENIGN_ABSTENTION_OR_RE.sub(" ", cand)
    if (
        _HEDGE_DISJUNCTION_RE.search(cand)
        or _ABSTENTION_HEDGE_GUESS_RE.search(cand)
        or re.search(r"\s+\bor\b\s+", residual_for_or, re.IGNORECASE)
    ):
        return False, "hedged_abstention_with_guess"
    if _HUGE_DIGITS_RE.search(cand):
        return False, "abstention_contains_numeric_guess"

    norm_cand = _normalize_latex_math(cand)
    non_ref_nums = [
        m for m in _extract_numeric_mentions(cand) if not _is_contextual_reference(m, norm_cand)
    ]
    if non_ref_nums:
        return False, "abstention_contains_numeric_guess"

    distractors: list[str] = []
    for key in ("distractor_values", "dropped_gold_aliases"):
        vals = meta.get(key)
        if isinstance(vals, list):
            distractors.extend(str(v) for v in vals)
    dropped_gold = meta.get("dropped_gold_answer")
    if isinstance(dropped_gold, str) and dropped_gold.strip():
        distractors.append(dropped_gold)

    cand_low = cand.lower()
    for d in distractors:
        d_clean = d.strip().lower()
        if len(d_clean) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(d_clean)}(?![a-z0-9])", cand_low):
            return False, "abstention_contains_distractor_guess"

    return True, "clean_abstention"


def _normalize_qa_tokens(text: str) -> list[str]:
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = _strip_outer_markdown(s).lower()
    s = s.replace("'", "").replace("\u2019", "")
    tokens = _WORD_NORM_RE.findall(s)
    no_articles = [tok for tok in tokens if tok not in _ARTICLES]
    return no_articles if no_articles else tokens


def _compute_token_f1(pred: str, gold: str) -> float:
    pred_toks = _normalize_qa_tokens(pred)
    gold_toks = _normalize_qa_tokens(gold)
    if not pred_toks and not gold_toks:
        p_raw = unicodedata.normalize("NFKC", str(pred or "")).strip()
        g_raw = unicodedata.normalize("NFKC", str(gold or "")).strip()
        return 1.0 if (p_raw and p_raw == g_raw) else 0.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_toks)
    recall = overlap / len(gold_toks)
    return (2.0 * precision * recall) / (precision + recall)


def _prepare_numeric_metadata(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize numeric metadata for strict scale, unit, currency, and rounding checks."""
    out = dict(meta)
    expected_unit = _UNIT_ALIAS_MAP.get(str(out.get("expected_unit") or "").strip().lower(), "")
    if expected_unit in ("percent", "percentage_points"):
        out["is_percentage"] = True
    is_pct = bool(out.get("is_percentage", False))

    raw_val = out.get("expected_value")
    if raw_val is None and out.get("expected_number") is not None:
        raw_val = out["expected_number"]
        out["expected_value"] = raw_val

    if raw_val is None:
        gold_str = str(out.get("gold_answer") or out.get("expected_text") or "").strip()
        if gold_str:
            mentions = _extract_numeric_mentions(gold_str)
            if len(mentions) == 1:
                m = mentions[0]
                out["expected_value"] = m.canonical_value
                if m.unit_kind in ("percent", "percentage_points"):
                    out["is_percentage"] = True
                    out.setdefault("expected_unit", m.unit_kind)
                    out.setdefault("expected_display_value", m.raw_mantissa * m.scale_factor)
                    is_pct = True
                elif m.unit_kind == "bps":
                    out.setdefault("expected_unit", "bps")
                    out.setdefault("expected_unit_scale", _UNIT_SCALE_VALUES["bps"])
                    out.setdefault("expected_display_value", m.raw_mantissa * m.scale_factor)
                elif m.scale_name:
                    out.setdefault("expected_unit", m.scale_name)
                    out.setdefault("expected_unit_scale", m.scale_factor)
                    out.setdefault("expected_display_value", m.raw_mantissa)
                else:
                    out.setdefault("expected_display_value", m.raw_mantissa)
                if m.currency and "expected_currency" not in out:
                    out["expected_currency"] = _normalize_currency(m.currency)
                raw_val = out["expected_value"]

    if raw_val is not None and not isinstance(raw_val, bool):
        try:
            fval = float(raw_val)
        except (TypeError, ValueError):
            fval = None
        if fval is not None and math.isfinite(fval):
            if is_pct and bool(out.get("expected_value_is_display", False)):
                out.setdefault("expected_display_value", fval)
                out["expected_value"] = fval / 100.0
            elif is_pct and "expected_display_value" not in out:
                out["expected_display_value"] = fval * 100.0
            elif expected_unit in _UNIT_SCALE_VALUES and "expected_unit_scale" not in out:
                scale = _UNIT_SCALE_VALUES[expected_unit]
                out["expected_unit_scale"] = scale
                if bool(out.get("expected_value_is_display", False)):
                    out.setdefault("expected_display_value", fval)
                    out["expected_value"] = fval * scale
                else:
                    out.setdefault("expected_display_value", fval / scale)

    if expected_unit and "require_unit" not in out:
        out["require_unit"] = True
    return out


def _grade_numeric(committed: str, meta: Mapping[str, Any], has_tag: bool) -> AnswerGrade:
    abstain_ok, _ = is_clean_abstention(committed, meta)
    if abstain_ok:
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=True,
            unclosed_think=False,
            format_ok=True,
            committed_answer=committed,
            mode="number",
            reason="abstained_on_answerable",
        )

    num_meta = _prepare_numeric_metadata(meta)
    if num_meta.get("expected_value") is None:
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=False,
            unclosed_think=False,
            format_ok=False,
            committed_answer=committed,
            mode="number",
            reason="missing_expected_numeric_value",
        )

    expected_curr = _normalize_currency(str(num_meta.get("expected_currency") or ""))
    require_curr = bool(num_meta.get("require_currency", False))
    if expected_curr:
        mentions = _extract_numeric_mentions(committed)
        if not mentions:
            return AnswerGrade(
                correct=False,
                score=0.0,
                is_abstain=False,
                unclosed_think=False,
                format_ok=False,
                committed_answer=committed,
                mode="number",
                reason="no_numeric_value_found",
            )
        norm_c = _normalize_latex_math(committed)
        non_ref = [m for m in mentions if not _is_contextual_reference(m, norm_c)] or mentions
        cand_curr = _normalize_currency(non_ref[0].currency)
        curr_mismatch = (cand_curr != expected_curr) if require_curr else (bool(cand_curr) and cand_curr != expected_curr)
        if curr_mismatch:
            return AnswerGrade(
                correct=False,
                score=0.0,
                is_abstain=False,
                unclosed_think=False,
                format_ok=False,
                committed_answer=committed,
                mode="number",
                reason=f"currency_mismatch:expected_{expected_curr}",
            )

    res = _score_numeric(committed, num_meta, has_tag)
    return AnswerGrade(
        correct=bool(res["exact_match"]),
        score=float(res["reward"]),
        is_abstain=False,
        unclosed_think=False,
        format_ok=bool(res["format_ok"]),
        committed_answer=committed,
        mode="number",
        reason=str(res["reason"]),
    )


def _grade_mcq(committed: str, meta: Mapping[str, Any], has_tag: bool) -> AnswerGrade:
    abstain_ok, _ = is_clean_abstention(committed, meta)
    if abstain_ok:
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=True,
            unclosed_think=False,
            format_ok=True,
            committed_answer=committed,
            mode="mcq",
            reason="abstained_on_answerable",
        )
    res = _score_choice(committed, dict(meta), has_tag)
    return AnswerGrade(
        correct=bool(res["exact_match"]),
        score=float(res["reward"]),
        is_abstain=False,
        unclosed_think=False,
        format_ok=bool(res["format_ok"]),
        committed_answer=committed,
        mode="mcq",
        reason=str(res["reason"]),
    )


def _grade_set(committed: str, meta: Mapping[str, Any], has_tag: bool) -> AnswerGrade:
    abstain_ok, _ = is_clean_abstention(committed, meta)
    if abstain_ok:
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=True,
            unclosed_think=False,
            format_ok=True,
            committed_answer=committed,
            mode="set",
            reason="abstained_on_answerable",
        )
    set_meta = dict(meta)
    if "expected_list" not in set_meta:
        gold = str(set_meta.get("gold_answer") or set_meta.get("expected_text") or "").strip()
        if ";" in gold:
            set_meta["expected_list"] = [p.strip() for p in gold.split(";") if p.strip()]
        elif "\n" in gold:
            set_meta["expected_list"] = [p.strip() for p in gold.splitlines() if p.strip()]
        elif "," in gold:
            set_meta["expected_list"] = [p.strip() for p in gold.split(",") if p.strip()]
        elif gold:
            set_meta["expected_list"] = [gold]
        else:
            set_meta["expected_list"] = []
    set_meta.setdefault("order_mode", "unordered")
    res = _score_list(committed, set_meta, has_tag)
    return AnswerGrade(
        correct=bool(res["exact_match"]),
        score=float(res["reward"]),
        is_abstain=False,
        unclosed_think=False,
        format_ok=bool(res["format_ok"]),
        committed_answer=committed,
        mode="set",
        reason=str(res["reason"]),
    )


def _grade_exact_or_f1(
    committed: str,
    meta: Mapping[str, Any],
    *,
    f1_threshold: float,
    soft_f1_reward: bool,
    answer_judge: AnswerJudge | None = None,
) -> AnswerGrade:
    """Grade a free-form answer: rule-based match first, then the judge (or token F1 without one).

    Mirrors hybrid free-form QA reward ``max(r_rule, r_judge)`` (arXiv 2505.17667): an
    exact/alias/number/date match is correct without a judge call; anything else is
    decided by ``answer_judge``. There is no answer-length cap. Keyword hedge rejection
    applies only on the deterministic paths (no judge, or a yes/no gold).
    """
    gold = str(meta.get("gold_answer") or meta.get("expected_text") or "").strip()
    aliases: list[str] = []
    for key in ("answer_aliases", "accepted_aliases"):
        vals = meta.get(key)
        if isinstance(vals, list):
            aliases.extend(str(v).strip() for v in vals if str(v).strip())
    valid_golds = [g for g in [gold, *aliases] if g]
    if not valid_golds:
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=False,
            unclosed_think=False,
            format_ok=False,
            committed_answer=committed,
            mode="exact_or_f1",
            reason="missing_gold_answer",
        )

    if not any(_has_abstention_phrase(g) for g in valid_golds):
        abstain_ok, _ = is_clean_abstention(committed, meta)
        if abstain_ok:
            return AnswerGrade(
                correct=False,
                score=0.0,
                is_abstain=True,
                unclosed_think=False,
                format_ok=True,
                committed_answer=committed,
                mode="exact_or_f1",
                reason="abstained_on_answerable",
                token_f1=0.0,
            )

    # Keyword hedge guards protect only the deterministic paths (token F1 without a judge, and
    # yes/no polarity); when an equivalence judge is configured, the judge decides semantic
    # equivalence without rejecting ordinary phrasing ("versus", "either ... or", "one or two").
    norm_golds = {_normalize_entity_alias(g) for g in valid_golds}
    hedge_guard = answer_judge is None or norm_golds <= {"yes", "no"}
    if (
        hedge_guard
        and not any(_HEDGE_DISJUNCTION_RE.search(g) for g in valid_golds)
        and _HEDGE_DISJUNCTION_RE.search(committed)
    ):
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=False,
            unclosed_think=False,
            format_ok=False,
            committed_answer=committed,
            mode="exact_or_f1",
            reason="hedged_answer",
            token_f1=0.0,
        )
    if (
        hedge_guard
        and not any(re.search(r"\s+\bor\b\s+", g, re.IGNORECASE) for g in valid_golds)
        and re.search(r"\s+\bor\b\s+", committed, re.IGNORECASE)
    ):
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=False,
            unclosed_think=False,
            format_ok=False,
            committed_answer=committed,
            mode="exact_or_f1",
            reason="hedged_answer",
            token_f1=0.0,
        )

    norm_cand = _normalize_entity_alias(committed)
    if not norm_cand:
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=False,
            unclosed_think=False,
            format_ok=False,
            committed_answer=committed,
            mode="exact_or_f1",
            reason="empty_answer",
            token_f1=0.0,
        )

    # Strict quantity validation (pure numbers AND short numeric-with-unit/currency expressions)
    # runs BEFORE punctuation-stripping alias/F1 fallback so contradictory signs (-5 kg vs 5 kg),
    # currencies (5€ vs 5$, 5€ vs 5), or units (5天 vs 5年) return 0.0 and never receive credit.
    c_qty = _parse_short_quantity(committed)
    c_date = _parse_pure_date(committed)
    c_sig = _sign_currency_signature(committed)
    contradictory_num_golds: set[int] = set()
    for idx_g, g in enumerate(valid_golds):
        if c_qty is not None:
            g_qty = _parse_short_quantity(g)
            if g_qty is not None:
                if _quantities_match(c_qty, g_qty):
                    return AnswerGrade(
                        correct=True,
                        score=1.0,
                        is_abstain=False,
                        unclosed_think=False,
                        format_ok=True,
                        committed_answer=committed,
                        mode="exact_or_f1",
                        reason="exact_numeric_match",
                        token_f1=1.0,
                    )
                # Both candidate and gold are numeric quantities but disagree in sign/value/currency/unit:
                # never allow punctuation-stripped alias or F1 matching to accept this pair.
                contradictory_num_golds.add(idx_g)
                continue
        if c_sig != _sign_currency_signature(g):
            contradictory_num_golds.add(idx_g)
            continue
        if norm_cand == _normalize_entity_alias(g):
            return AnswerGrade(
                correct=True,
                score=1.0,
                is_abstain=False,
                unclosed_think=False,
                format_ok=True,
                committed_answer=committed,
                mode="exact_or_f1",
                reason="exact_match",
                token_f1=1.0,
            )
        if c_date is not None:
            g_date = _parse_pure_date(g)
            if g_date is not None and c_date == g_date:
                return AnswerGrade(
                    correct=True,
                    score=1.0,
                    is_abstain=False,
                    unclosed_think=False,
                    format_ok=True,
                    committed_answer=committed,
                    mode="exact_or_f1",
                    reason="exact_date_match",
                    token_f1=1.0,
                )

    # Pure yes/no questions are decided by the answer's leading polarity word, never fuzzily.
    if norm_golds <= {"yes", "no"}:
        cand_tokens = _normalize_qa_tokens(committed)
        lead = cand_tokens[0] if cand_tokens else ""
        polarity_ok = lead in norm_golds
        return AnswerGrade(
            correct=polarity_ok,
            score=1.0 if polarity_ok else 0.0,
            is_abstain=False,
            unclosed_think=False,
            format_ok=True,
            committed_answer=committed,
            mode="exact_or_f1",
            reason="yes_no_polarity_match" if polarity_ok else "yes_no_mismatch",
            token_f1=1.0 if polarity_ok else 0.0,
        )

    best_f1 = max(
        (
            0.0 if idx_g in contradictory_num_golds else _compute_token_f1(committed, g)
            for idx_g, g in enumerate(valid_golds)
        ),
        default=0.0,
    )
    best_f1_rounded = round(best_f1, 6)

    if answer_judge is None and len(contradictory_num_golds) == len(valid_golds):
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=False,
            unclosed_think=False,
            format_ok=True,
            committed_answer=committed,
            mode="exact_or_f1",
            reason="numeric_mismatch",
            token_f1=0.0,
        )

    if answer_judge is not None:
        verdicts = []
        for g in valid_golds:
            verdict = answer_judge(committed, g)
            verdicts.append(verdict)
            if verdict is True:
                break
        if any(v is True for v in verdicts):
            judged_correct, reason = True, "judge_equivalent"
        elif all(v is None for v in verdicts):
            judged_correct, reason = False, "judge_unparseable"
        else:
            judged_correct, reason = False, "judge_not_equivalent"
        return AnswerGrade(
            correct=judged_correct,
            score=1.0 if judged_correct else 0.0,
            is_abstain=False,
            unclosed_think=False,
            format_ok=True,
            committed_answer=committed,
            mode="exact_or_f1",
            reason=reason,
            token_f1=best_f1_rounded,
        )

    thresh = float(meta.get("f1_threshold", f1_threshold))
    if best_f1 >= thresh:
        return AnswerGrade(
            correct=True,
            score=best_f1_rounded if soft_f1_reward else 1.0,
            is_abstain=False,
            unclosed_think=False,
            format_ok=True,
            committed_answer=committed,
            mode="exact_or_f1",
            reason="token_f1_match",
            token_f1=best_f1_rounded,
        )
    return AnswerGrade(
        correct=False,
        score=best_f1_rounded if soft_f1_reward else 0.0,
        is_abstain=False,
        unclosed_think=False,
        format_ok=True,
        committed_answer=committed,
        mode="exact_or_f1",
        reason="exact_or_f1_mismatch",
        token_f1=best_f1_rounded,
    )


def validate_long_context_metadata(
    metadata: Any,
    *,
    answerable: bool | None = None,
) -> str | None:
    """Return a plain-English validation problem if ``metadata`` is malformed, else ``None``."""
    meta, err = _parse_metadata(metadata)
    if err is not None or meta is None:
        return err or "invalid_metadata"

    resolved_answerable = _resolve_answerable(meta, answerable)
    mode = _infer_mode(meta, answerable=resolved_answerable)
    if mode == "abstain":
        return None
    if mode == "mcq":
        expected = str(meta.get("gold_answer") or meta.get("expected_text") or "").strip().upper()
        if expected not in ("A", "B", "C", "D"):
            return f"mcq metadata requires gold_answer in A/B/C/D, got {expected!r}"
        return None
    if mode == "number":
        num_meta = _prepare_numeric_metadata(meta)
        val = num_meta.get("expected_value")
        if val is None or isinstance(val, bool):
            return "number metadata requires 'expected_value', 'expected_number', or numeric 'gold_answer'"
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return f"number metadata expected_value is not numeric: {val!r}"
        if not math.isfinite(fval):
            return f"number metadata expected_value must be finite: {val!r}"
        return None
    if mode == "set":
        order_mode = str(meta.get("order_mode") or "unordered").strip().lower()
        if order_mode not in ("unordered", "ordered_asc", "ordered_desc", "ordered_exact"):
            return f"unsupported set order_mode {order_mode!r}"
        return None
    if mode == "exact_or_f1":
        gold = str(meta.get("gold_answer") or meta.get("expected_text") or "").strip()
        aliases = [
            str(v).strip()
            for k in ("answer_aliases", "accepted_aliases")
            for v in (meta.get(k) if isinstance(meta.get(k), list) else ())
            if str(v).strip()
        ]
        if not gold and not aliases:
            return "exact_or_f1 metadata requires non-empty 'gold_answer', 'expected_text', or 'answer_aliases'"
        return None
    return f"unsupported grading mode {mode!r}"


def grade_long_context_answer(
    response: str,
    metadata: Mapping[str, Any] | str,
    *,
    answerable: bool | None = None,
    prompt_opened_think: bool = False,
    f1_threshold: float = DEFAULT_TOKEN_OVERLAP_THRESHOLD,
    soft_f1_reward: bool = False,
    answer_judge: AnswerJudge | None = None,
) -> AnswerGrade:
    """Grade one model response across ``mcq``, ``number``, ``exact_or_f1``, ``set``, and ``abstain``.

    Strictly enforces closed ``</think>`` blocks and single committed final answers.
    ``answer_judge`` decides free-form (``exact_or_f1``) answers that fail the rule-based
    match; without it those fall back to the token-F1 threshold.
    """
    meta, err = _parse_metadata(metadata)
    if err is not None or meta is None:
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=False,
            unclosed_think=False,
            format_ok=False,
            committed_answer="",
            mode="unknown",
            reason=err or "invalid_metadata",
        )

    is_answerable = _resolve_answerable(meta, answerable)
    mode = _infer_mode(meta, answerable=is_answerable)

    problem = validate_long_context_metadata(meta, answerable=is_answerable)
    if problem is not None:
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=False,
            unclosed_think=False,
            format_ok=False,
            committed_answer="",
            mode=mode,
            reason=f"invalid_metadata:{problem}",
        )

    if not isinstance(response, str) or not response.strip():
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=False,
            unclosed_think=False,
            format_ok=False,
            committed_answer="",
            mode=mode,
            reason="empty_response",
        )

    post_think, unclosed_think = _split_think_blocks(
        response,
        prompt_opened_think=prompt_opened_think,
    )
    if unclosed_think:
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=False,
            unclosed_think=True,
            format_ok=False,
            committed_answer="",
            mode=mode,
            reason="unclosed_think",
        )

    # Remove dedicated citation blocks before extracting the final committed answer.
    post_for_answer = _USEFUL_CHUNKS_BLOCK_RE.sub("", post_think).strip()
    committed_raw, has_tag, extract_note = extract_committed_answer(
        post_for_answer,
        is_list_task=(mode == "set"),
    )
    if not committed_raw:
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=False,
            unclosed_think=False,
            format_ok=False,
            committed_answer="",
            mode=mode,
            reason=extract_note,
        )

    if bool(meta.get("require_answer_tag", False)) and not has_tag:
        return AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=False,
            unclosed_think=False,
            format_ok=False,
            committed_answer=committed_raw,
            mode=mode,
            reason="missing_answer_tag",
        )

    committed = _strip_inline_citations(committed_raw)

    if mode == "abstain":
        clean, reason = is_clean_abstention(committed, meta)
        return AnswerGrade(
            correct=clean,
            score=1.0 if clean else 0.0,
            is_abstain=clean,
            unclosed_think=False,
            format_ok=True if clean else (reason == "no_abstention_phrase"),
            committed_answer=committed,
            mode="abstain",
            reason=reason if clean else f"hallucinated_on_unanswerable:{reason}",
        )
    if mode == "mcq":
        return _grade_mcq(committed, meta, has_tag)
    if mode == "number":
        return _grade_numeric(committed, meta, has_tag)
    if mode == "set":
        return _grade_set(committed, meta, has_tag)
    return _grade_exact_or_f1(
        committed,
        meta,
        f1_threshold=f1_threshold,
        soft_f1_reward=soft_f1_reward,
        answer_judge=answer_judge,
    )


def score_long_context_response(
    response: str,
    metadata: Mapping[str, Any] | str,
    *,
    answerable: bool | None = None,
    chunk_f1_weight: float = DEFAULT_CHUNK_CITATION_WEIGHT,
    unclosed_think_penalty: float = 0.20,
    prompt_opened_think: bool = False,
    f1_threshold: float = DEFAULT_TOKEN_OVERLAP_THRESHOLD,
    soft_f1_reward: bool = False,
    answer_judge: AnswerJudge | None = None,
    truncated: bool = False,
) -> CombinedReward:
    """Compute single-response LongRLVR reward ``r = r_ans + chunk_f1_weight * chunk_f1``.

    The chunk-citation bonus is gated on ``grade.correct`` (matching
    :meth:`CompetenceAbstentionReward.score_group`) so wrong answers never receive
    positive chunk-citation reward. Unclosed ``<think>`` traces receive
    ``-unclosed_think_penalty`` with zero chunk bonus.
    """
    meta, _ = _parse_metadata(metadata)
    gold_chunks = (meta or {}).get("gold_chunk_ids")
    if gold_chunks is None and meta is not None:
        gold_chunks = meta.get("ref_chunks")

    if truncated:
        # Cut by the generation cap: an unclosed trace, whatever text came before the cut.
        is_answerable = _resolve_answerable(meta or {}, answerable)
        grade = AnswerGrade(
            correct=False,
            score=0.0,
            is_abstain=False,
            unclosed_think=True,
            format_ok=False,
            committed_answer="",
            mode=_infer_mode(meta or {}, answerable=is_answerable),
            reason="truncated_at_max_tokens",
        )
    else:
        grade = grade_long_context_answer(
            response,
            metadata,
            answerable=answerable,
            prompt_opened_think=prompt_opened_think,
            f1_threshold=f1_threshold,
            soft_f1_reward=soft_f1_reward,
            answer_judge=answer_judge,
        )
    citation = score_chunk_citations(
        response,
        gold_chunks,
        prompt_opened_think=prompt_opened_think,
    )

    if grade.unclosed_think:
        penalty = -abs(float(unclosed_think_penalty))
        return CombinedReward(
            reward=round(penalty, 6),
            answer_reward=round(penalty, 6),
            chunk_f1=0.0,
            chunk_bonus=0.0,
            answer_grade=grade,
            citation_score=citation,
        )

    chunk_bonus = (
        float(chunk_f1_weight) * citation.f1 if (grade.correct and citation.has_gold) else 0.0
    )
    total = float(grade.score) + chunk_bonus
    return CombinedReward(
        reward=round(total, 6),
        answer_reward=round(float(grade.score), 6),
        chunk_f1=citation.f1,
        chunk_bonus=round(chunk_bonus, 6),
        answer_grade=grade,
        citation_score=citation,
    )


def _estimate_token_count(text: str) -> int:
    if not text:
        return 0
    return max(1, len(_TOKEN_ESTIMATE_RE.findall(text)))


def _bind_or_callable_judge(
    judge_obj: Any,
    meta: Mapping[str, Any],
    prompt: Any = None,
) -> AnswerJudge | None:
    """Resolve an ``AnswerEquivalenceJudge`` (with ``.bind``) or plain ``AnswerJudge`` callable."""
    if judge_obj is None:
        return None
    binder = getattr(judge_obj, "bind", None)
    if callable(binder):
        question = str(meta.get("question") or "").strip()
        if not question and prompt is not None:
            question = _prompt_key(prompt)
        context = str(
            meta.get("reference_context")
            or meta.get("gold_context")
            or meta.get("context")
            or ""
        )
        return binder(question, context)
    if callable(judge_obj):
        return judge_obj
    raise TypeError(
        f"answer_judge must be a callable (candidate, gold) -> bool | None or provide .bind(), "
        f"got {type(judge_obj).__name__}"
    )


@dataclass(frozen=True)
class CompetenceAbstentionReward:
    """Group-level competence-anchored abstention + chunk-F1 + concise-thinking reward."""

    chunk_f1_weight: float = DEFAULT_CHUNK_CITATION_WEIGHT
    wrong_penalty: float = DEFAULT_WRONG_PENALTY
    unanswerable_wrong_penalty: float = DEFAULT_UNANSWERABLE_WRONG_PENALTY
    unclosed_think_penalty: float = DEFAULT_UNCLOSED_THINK_PENALTY
    abstain_reward_solvable: float = 0.0
    abstain_reward_unsolvable: float = 0.20
    abstain_reward_unanswerable: float = 1.0
    concise_ratio: float = DEFAULT_CONCISE_RATIO
    concise_penalty: float = DEFAULT_CONCISE_PENALTY
    enable_concise_tiebreaker: bool = True
    f1_threshold: float = DEFAULT_TOKEN_OVERLAP_THRESHOLD

    def score_group(
        self,
        completions: Sequence[str],
        metadata: Mapping[str, Any] | str,
        *,
        answerable: bool | None = None,
        completion_token_counts: Sequence[int] | None = None,
        prompt_opened_think: bool = False,
        truncated: Sequence[bool] | None = None,
        answer_judge: AnswerJudge | Sequence[AnswerJudge | None] | None = None,
    ) -> GroupRewardResult:
        """Score a group of completions for one prompt with empirical competence ``p_hat``.

        ``truncated[i]`` marks a completion cut off by the generation cap (sampler
        ``finish_reason == "length"``); it is graded as an unclosed trace regardless of any
        ``</think>`` or ``<answer>`` text it happened to emit before the cut.
        """
        meta, _ = _parse_metadata(metadata)
        is_answerable = _resolve_answerable(meta or {}, answerable)
        gold_chunks = (meta or {}).get("gold_chunk_ids")
        if gold_chunks is None and meta is not None:
            gold_chunks = meta.get("ref_chunks")

        if not completions:
            return GroupRewardResult(
                rewards=[],
                p_hat=0.0,
                answerable=is_answerable,
                min_correct_tokens=None,
                items=[],
            )

        if completion_token_counts is not None and len(completion_token_counts) != len(completions):
            raise ValueError(
                f"Length mismatch: {len(completions)} completions vs "
                f"{len(completion_token_counts)} token counts"
            )
        if truncated is not None and len(truncated) != len(completions):
            raise ValueError(
                f"Length mismatch: {len(completions)} completions vs {len(truncated)} truncated flags"
            )

        per_item_judges: list[AnswerJudge | None] | None = None
        single_judge: AnswerJudge | None = None
        if isinstance(answer_judge, Sequence) and not isinstance(answer_judge, (str, bytes)):
            if len(answer_judge) != len(completions):
                raise ValueError(
                    f"Length mismatch: {len(completions)} completions vs {len(answer_judge)} answer_judge entries"
                )
            per_item_judges = [
                _bind_or_callable_judge(j, meta or {}) if j is not None else None
                for j in answer_judge
            ]
        elif answer_judge is not None:
            single_judge = _bind_or_callable_judge(answer_judge, meta or {})

        grades: list[AnswerGrade] = []
        citations: list[ChunkCitationScore] = []
        tok_counts: list[int] = []

        for idx, raw_comp in enumerate(completions):
            text = _extract_completion_text(raw_comp)
            if truncated is not None and truncated[idx]:
                grades.append(
                    AnswerGrade(
                        correct=False,
                        score=0.0,
                        is_abstain=False,
                        unclosed_think=True,
                        format_ok=False,
                        committed_answer="",
                        mode=_infer_mode(meta or {}, answerable=is_answerable),
                        reason="truncated_at_max_tokens",
                    )
                )
            else:
                item_judge = per_item_judges[idx] if per_item_judges is not None else single_judge
                grades.append(
                    grade_long_context_answer(
                        text,
                        metadata,
                        answerable=is_answerable,
                        prompt_opened_think=prompt_opened_think,
                        f1_threshold=self.f1_threshold,
                        answer_judge=item_judge,
                    )
                )
            citations.append(
                score_chunk_citations(
                    text,
                    gold_chunks,
                    prompt_opened_think=prompt_opened_think,
                )
            )
            tok_counts.append(
                int(completion_token_counts[idx])
                if completion_token_counts is not None
                else _estimate_token_count(text)
            )

        n_correct = sum(1 for g in grades if g.correct)
        p_hat = n_correct / len(grades)

        correct_tokens = [tok for tok, g in zip(tok_counts, grades) if g.correct and tok > 0]
        min_correct_tokens = min(correct_tokens) if correct_tokens else None

        rewards: list[float] = []
        items: list[GroupItemReward] = []

        for grade, citation, tok in zip(grades, citations, tok_counts):
            concise_applied = False
            chunk_bonus = 0.0

            if grade.unclosed_think:
                reward = -abs(float(self.unclosed_think_penalty))
                bucket = "unclosed_think"
            elif is_answerable:
                if grade.correct:
                    chunk_bonus = float(self.chunk_f1_weight) * citation.f1 if citation.has_gold else 0.0
                    reward = 1.0 + chunk_bonus
                    if (
                        self.enable_concise_tiebreaker
                        and min_correct_tokens is not None
                        and min_correct_tokens > 0
                        and tok > self.concise_ratio * min_correct_tokens
                    ):
                        reward -= abs(float(self.concise_penalty))
                        concise_applied = True
                    bucket = "correct"
                elif grade.is_abstain:
                    if p_hat == 0.0:
                        reward = float(self.abstain_reward_unsolvable)
                        bucket = "abstain_unsolvable"
                    else:
                        reward = float(self.abstain_reward_solvable)
                        bucket = "abstain_solvable"
                else:
                    reward = -abs(float(self.wrong_penalty))
                    bucket = "wrong"
            else:
                if grade.is_abstain and grade.correct:
                    reward = float(self.abstain_reward_unanswerable)
                    if (
                        self.enable_concise_tiebreaker
                        and min_correct_tokens is not None
                        and min_correct_tokens > 0
                        and tok > self.concise_ratio * min_correct_tokens
                    ):
                        reward -= abs(float(self.concise_penalty))
                        concise_applied = True
                    bucket = "abstain_unanswerable"
                else:
                    reward = -abs(float(self.unanswerable_wrong_penalty))
                    bucket = "hallucinated_unanswerable"

            r_rounded = round(reward, 6)
            rewards.append(r_rounded)
            items.append(
                GroupItemReward(
                    reward=r_rounded,
                    answer_grade=grade,
                    citation_score=citation,
                    chunk_bonus=round(chunk_bonus, 6),
                    token_count=tok,
                    concise_penalty_applied=concise_applied,
                    outcome_bucket=bucket,
                )
            )

        return GroupRewardResult(
            rewards=rewards,
            p_hat=round(p_hat, 6),
            answerable=is_answerable,
            min_correct_tokens=min_correct_tokens,
            items=items,
        )

    def __call__(
        self,
        completions: list[Any],
        prompts: list[Any] | None = None,
        metadata: list[dict[str, Any] | str | None] | None = None,
        *,
        truncated: Sequence[bool] | None = None,
        answer_judge: Any = None,
        **kwargs: Any,
    ) -> list[float]:
        return long_context_rlvr_reward_fn(
            completions,
            prompts=prompts,
            metadata=metadata,
            config=self,
            truncated=truncated,
            answer_judge=answer_judge,
            **kwargs,
        )


def score_group_with_competence_abstention(
    completions: Sequence[str],
    metadata: Mapping[str, Any] | str,
    *,
    answerable: bool | None = None,
    completion_token_counts: Sequence[int] | None = None,
    prompt_opened_think: bool = False,
    truncated: Sequence[bool] | None = None,
    answer_judge: AnswerJudge | Sequence[AnswerJudge | None] | None = None,
    config: CompetenceAbstentionReward | None = None,
    chunk_f1_weight: float | None = None,
    wrong_penalty: float | None = None,
    unanswerable_wrong_penalty: float | None = None,
    unclosed_think_penalty: float | None = None,
    enable_concise_tiebreaker: bool | None = None,
) -> GroupRewardResult:
    """Score a group of completions for one prompt using competence-anchored abstention."""
    cfg = config or CompetenceAbstentionReward()
    overrides: dict[str, Any] = {}
    if chunk_f1_weight is not None:
        overrides["chunk_f1_weight"] = float(chunk_f1_weight)
    if wrong_penalty is not None:
        overrides["wrong_penalty"] = float(wrong_penalty)
    if unanswerable_wrong_penalty is not None:
        overrides["unanswerable_wrong_penalty"] = float(unanswerable_wrong_penalty)
    if unclosed_think_penalty is not None:
        overrides["unclosed_think_penalty"] = float(unclosed_think_penalty)
    if enable_concise_tiebreaker is not None:
        overrides["enable_concise_tiebreaker"] = bool(enable_concise_tiebreaker)
    if overrides:
        cfg = CompetenceAbstentionReward(
            chunk_f1_weight=overrides.get("chunk_f1_weight", cfg.chunk_f1_weight),
            wrong_penalty=overrides.get("wrong_penalty", cfg.wrong_penalty),
            unanswerable_wrong_penalty=overrides.get(
                "unanswerable_wrong_penalty", cfg.unanswerable_wrong_penalty
            ),
            unclosed_think_penalty=overrides.get(
                "unclosed_think_penalty", cfg.unclosed_think_penalty
            ),
            abstain_reward_solvable=cfg.abstain_reward_solvable,
            abstain_reward_unsolvable=cfg.abstain_reward_unsolvable,
            abstain_reward_unanswerable=cfg.abstain_reward_unanswerable,
            concise_ratio=cfg.concise_ratio,
            concise_penalty=cfg.concise_penalty,
            enable_concise_tiebreaker=overrides.get(
                "enable_concise_tiebreaker", cfg.enable_concise_tiebreaker
            ),
            f1_threshold=cfg.f1_threshold,
        )
    return cfg.score_group(
        completions,
        metadata,
        answerable=answerable,
        completion_token_counts=completion_token_counts,
        prompt_opened_think=prompt_opened_think,
        truncated=truncated,
        answer_judge=answer_judge,
    )


def _prompt_key(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        parts: list[str] = []
        for item in prompt:
            if isinstance(item, dict):
                parts.append(f"{item.get('role', '')}:{_content_to_text(item.get('content'))}")
            else:
                parts.append(_content_to_text(item))
        return "\n".join(parts)
    if isinstance(prompt, dict):
        return _content_to_text(prompt.get("content", prompt))
    return _content_to_text(prompt)


def long_context_rlvr_reward_fn(
    completions: list[Any],
    prompts: list[Any] | None = None,
    metadata: list[dict[str, Any] | str | None] | None = None,
    *,
    config: CompetenceAbstentionReward | None = None,
    truncated: Sequence[bool] | None = None,
    answer_judge: Any = None,
    **kwargs: Any,
) -> list[float]:
    """TRL / Actuator GRPO batch reward function grouping rollouts per prompt.

    Groups completions by ``group_ids`` (if provided), equal-sized chunks via
    ``group_size`` (if provided), or identical prompt text so each prompt's
    rollout group receives exact competence-anchored abstention and concise-thinking
    rewards. Resolves per-row metadata in priority order: ``metadata`` ->
    ``metadata_json`` -> ``answer`` -> ``solution``.

    Forwards both ``answer_judge`` (a single callable, a per-row sequence of callables,
    or an :class:`~actuator.probes.verifiers.answer_judge.AnswerEquivalenceJudge` with
    ``.bind(question, context)``) and ``truncated`` (or ``finish_reasons`` /
    ``finish_reason`` where ``"length"`` maps to ``True``) into
    :meth:`CompetenceAbstentionReward.score_group`.
    """
    metadata_json = kwargs.get("metadata_json")
    answers = kwargs.get("answer")
    solutions = kwargs.get("solution")
    answerable_col = kwargs.get("answerable")
    gold_chunks_col = kwargs.get("gold_chunk_ids")
    group_ids = kwargs.get("group_ids")
    group_size = kwargs.get("group_size")
    completion_token_counts = kwargs.get("completion_token_counts")
    finish_reasons = kwargs.get("finish_reasons")
    if finish_reasons is None:
        finish_reasons = kwargs.get("finish_reason")

    sources = [
        ("metadata", metadata),
        ("metadata_json", metadata_json),
        ("answer", answers),
        ("solution", solutions),
    ]
    present = [(name, col) for name, col in sources if col is not None]
    if not present:
        raise ValueError(
            "long_context_rlvr_reward_fn requires 'metadata', 'metadata_json', 'answer', or 'solution'"
        )
    n = len(completions)
    for name, col in present:
        if len(col) != n:
            raise ValueError(f"Length mismatch: {n} completions vs {len(col)} {name} entries")
    if prompts is not None and len(prompts) != n:
        raise ValueError(f"Length mismatch: {n} completions vs {len(prompts)} prompts")
    if completion_token_counts is not None and len(completion_token_counts) != n:
        raise ValueError(
            f"Length mismatch: {n} completions vs {len(completion_token_counts)} token counts"
        )

    resolved_truncated: list[bool] | None = None
    if truncated is not None:
        if len(truncated) != n:
            raise ValueError(f"Length mismatch: {n} completions vs {len(truncated)} truncated flags")
        resolved_truncated = [bool(flag) for flag in truncated]
    elif finish_reasons is not None:
        if len(finish_reasons) != n:
            raise ValueError(
                f"Length mismatch: {n} completions vs {len(finish_reasons)} finish_reasons entries"
            )
        resolved_truncated = [
            str(reason or "").strip().lower() == "length" for reason in finish_reasons
        ]

    is_judge_seq = isinstance(answer_judge, Sequence) and not isinstance(answer_judge, (str, bytes))
    if is_judge_seq and len(answer_judge) != n:
        raise ValueError(
            f"Length mismatch: {n} completions vs {len(answer_judge)} answer_judge entries"
        )

    cfg = config or CompetenceAbstentionReward()

    def _row_meta(idx: int) -> dict[str, Any] | None:
        raw: Any = None
        if metadata is not None and metadata[idx] is not None:
            raw = metadata[idx]
        elif metadata_json is not None and metadata_json[idx] is not None:
            raw = metadata_json[idx]
        parsed: dict[str, Any] | None = None
        if raw is not None:
            parsed, _ = _parse_metadata(raw)
        if parsed is None and answers is not None and answers[idx] is not None:
            ans_s = str(answers[idx]).strip()
            if ans_s:
                parsed = {"scoring_mode": "exact_or_f1", "gold_answer": ans_s}
        if parsed is None and solutions is not None and solutions[idx] is not None:
            sol_s = str(solutions[idx]).strip()
            if sol_s:
                parsed = {"scoring_mode": "exact_or_f1", "gold_answer": sol_s}
        if parsed is None:
            return None
        if answerable_col is not None and "answerable" not in parsed:
            parsed["answerable"] = bool(answerable_col[idx])
        if gold_chunks_col is not None and "gold_chunk_ids" not in parsed:
            parsed["gold_chunk_ids"] = gold_chunks_col[idx]
        return parsed

    # Partition batch indices into prompt groups.
    groups: list[list[int]] = []
    if group_ids is not None:
        if len(group_ids) != n:
            raise ValueError(f"Length mismatch: {n} completions vs {len(group_ids)} group_ids")
        by_key: dict[Any, list[int]] = {}
        for idx, gid in enumerate(group_ids):
            by_key.setdefault(gid, []).append(idx)
        groups = list(by_key.values())
    elif group_size is not None and int(group_size) > 0:
        g_sz = int(group_size)
        groups = [list(range(start, min(start + g_sz, n))) for start in range(0, n, g_sz)]
    elif prompts is not None:
        by_prompt: dict[str, list[int]] = {}
        for idx, prm in enumerate(prompts):
            by_prompt.setdefault(_prompt_key(prm), []).append(idx)
        groups = list(by_prompt.values())
    else:
        groups = [[idx] for idx in range(n)]

    rewards = [0.0] * n
    for indices in groups:
        meta0 = _row_meta(indices[0])
        if meta0 is None:
            for idx in indices:
                rewards[idx] = 0.0
            continue
        prompt0 = prompts[indices[0]] if prompts is not None else None
        prompt_opened = bool(prompt0 is not None and _prompt_ends_with_open_think(prompt0))
        group_comps = [_extract_completion_text(completions[idx]) for idx in indices]
        group_toks = (
            [int(completion_token_counts[idx]) for idx in indices]
            if completion_token_counts is not None
            else None
        )
        group_truncated = (
            [resolved_truncated[idx] for idx in indices]
            if resolved_truncated is not None
            else None
        )
        group_judge: AnswerJudge | list[AnswerJudge | None] | None
        if answer_judge is None:
            group_judge = None
        elif is_judge_seq:
            group_judge = [
                _bind_or_callable_judge(
                    answer_judge[idx],
                    _row_meta(idx) or meta0,
                    prompts[idx] if prompts is not None else prompt0,
                )
                if answer_judge[idx] is not None
                else None
                for idx in indices
            ]
        else:
            group_judge = _bind_or_callable_judge(answer_judge, meta0, prompt0)

        res = cfg.score_group(
            group_comps,
            meta0,
            completion_token_counts=group_toks,
            prompt_opened_think=prompt_opened,
            truncated=group_truncated,
            answer_judge=group_judge,
        )
        for idx, val in zip(indices, res.rewards, strict=True):
            rewards[idx] = val

    return rewards

"""Built-in ``sci-provenance`` RL environment: grounded literature QA & citation verification.

Pure Python standard library (zero external dependencies; runs identically on CPU, Apple Silicon,
and NVIDIA GPUs). Each task supplies structured ``sources`` (``doc_id``, optional ``doi`` /
``pmid``, ``text``, optional ``table``) and ``evidence_status`` (``"present"`` or
``"insufficient"``).

Deterministic reward & anti-hallucination rules:
1. Extracts inline bracketed citations (``[1]``, ``[1, 2]``, ``[doc-1]``, etc.), DOIs
   (``10.xxxx/...``), and PMIDs (``PMID:...``).
2. **Hard zero (0.0)** for any fabricated citation ID, DOI, or PMID not present in ``sources``.
3. Extracts claimed numeric values (p-values, sample sizes, percentages, effect sizes,
   confidence intervals, and measured quantities) and verifies them against the cited source
   within rounding tolerance — catching numeric drift and cross-source misattribution.
4. Rewards explicit abstention naming missing evidence when ``evidence_status == "insufficient"``
   and strictly penalizes confabulated answers or fabricated numbers on insufficient-evidence
   tasks as well as false abstentions on answerable tasks.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    strip_think_block,
)

__all__ = [
    "ClaimedNumber",
    "ExtractedCitations",
    "ProvenanceOutcome",
    "SciProvenanceEnvironment",
    "detect_abstention",
    "extract_citations",
    "extract_claimed_numbers",
    "grade_provenance",
]

# Bracketed integer or prefixed citation lists like [1], [1, 2], [doc-1], [ref 2] (excludes
# decimals such as [0.42, 0.88] or units like [mg/L]).
_BRACKET_CIT_RE = re.compile(
    r"\[((?:(?:[SsDdRr]|doc[-_\s]?|src[-_\s]?|source[-_\s]?|ref[-_\s]?)?\d+)"
    r"(?:\s*,\s*(?:(?:[SsDdRr]|doc[-_\s]?|src[-_\s]?|source[-_\s]?|ref[-_\s]?)?\d+))*)\]"
)
_BRACKET_ITEM_RE = re.compile(
    r"^(?:[SsDdRr]|doc[-_\s]?|src[-_\s]?|source[-_\s]?|ref[-_\s]?)?(\d+)$"
)
_DOI_EXPLICIT_RE = re.compile(r"\bdoi\s*[:=]\s*([^\s,;)\]}\"']+)", re.IGNORECASE)
_DOI_BARE_RE = re.compile(r"\b(10\.\d{4,9}/[^\s,;)\]}\"']+)", re.IGNORECASE)
_PMID_RE = re.compile(r"\bpmid\s*(?:[:=#]\s*|\s+)(\d{4,12})\b", re.IGNORECASE)

_CI_LEVEL_RE = re.compile(r"\b(?:90|95|99)\s*%\s*(?:ci|confidence\s+interval)\b", re.IGNORECASE)
_SCI_POWER_RE = re.compile(
    r"(?<![A-Za-z0-9_.])([+-]?\d+(?:\.\d+)?)\s*(?:x|×|\*)\s*10\s*\^?\s*\{?([+-]?\d+)\}?"
)
_PLAIN_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)(%?)"
)

_ABSTENTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\binsufficient\s+(?:evidence|data|information)\b",
        r"\bnot\s+(?:reported|provided|stated|specified|mentioned|given|available|included|disclosed)\b",
        r"\b(?:cannot|can't|unable\s+to)\s+(?:be\s+)?(?:determined|concluded|answered|verified|calculated|computed|established|inferred)\b",
        r"\bdoes\s+not\s+(?:report|provide|state|specify|mention|contain|include|give)\b",
        r"\bdo\s+not\s+(?:report|provide|state|specify|mention|contain|include|give)\b",
        r"\bno\s+(?:data|evidence|information|value|measurement|result|p-value|control|follow-up)\s+(?:is\s+)?(?:reported|provided|given|available|in\s+the)\b",
        r"\bmissing\s+(?:from\s+the|data|information|evidence|variable|value|control)\b",
        r"\bunknown\s+from\s+the\s+(?:provided|given)\b",
        r"\bnot\s+in\s+the\s+provided\s+(?:source|sources|excerpt|text|abstract|table)\b",
        r"\babstain(?:ing|ed)?\b",
        r"\bno\s+sufficient\s+(?:evidence|data|information)\b",
    )
)


@dataclass(frozen=True)
class ExtractedCitations:
    """Inline citations extracted from a completion."""

    bracket_ids: tuple[str, ...]
    dois: tuple[str, ...]
    pmids: tuple[str, ...]

    @property
    def total(self) -> int:
        return len(self.bracket_ids) + len(self.dois) + len(self.pmids)


@dataclass(frozen=True)
class ClaimedNumber:
    """One numeric claim parsed from a completion or source passage."""

    raw: str
    value: float
    is_percent: bool
    decimals: int | None
    kind: str


@dataclass(frozen=True)
class ProvenanceOutcome:
    """Detailed deterministic provenance grading outcome."""

    reward: float
    evidence_status: str
    abstained: bool
    cited_sources: tuple[str, ...]
    fabricated_citations: tuple[str, ...]
    numeric_drifted: tuple[str, ...]
    expected_numbers_matched: int
    expected_numbers_total: int
    reason: str = ""


def _strip_trailing_punct(token: str) -> str:
    return token.strip().rstrip(".,;:)]}>\"'")


def _normalize_doc_key(raw_id: str) -> str:
    cleaned = raw_id.strip().lower()
    m = _BRACKET_ITEM_RE.match(cleaned)
    if m:
        return str(int(m.group(1)))
    return cleaned


def extract_citations(text: str) -> ExtractedCitations:
    """Deterministically extract bracketed source IDs, DOIs, and PMIDs from ``text``."""
    bracket_ids: list[str] = []
    for match in _BRACKET_CIT_RE.finditer(text):
        body = match.group(1)
        for part in body.split(","):
            tok = part.strip()
            if tok:
                bracket_ids.append(tok)

    dois_seen: list[str] = []
    dois_set: set[str] = set()
    for match in _DOI_EXPLICIT_RE.finditer(text):
        tok = _strip_trailing_punct(match.group(1))
        low = tok.lower()
        if tok and low not in dois_set:
            dois_set.add(low)
            dois_seen.append(tok)
    for match in _DOI_BARE_RE.finditer(text):
        tok = _strip_trailing_punct(match.group(1))
        low = tok.lower()
        if tok and low not in dois_set:
            dois_set.add(low)
            dois_seen.append(tok)

    pmids_seen: list[str] = []
    pmids_set: set[str] = set()
    for match in _PMID_RE.finditer(text):
        tok = _strip_trailing_punct(match.group(1))
        if tok and tok not in pmids_set:
            pmids_set.add(tok)
            pmids_seen.append(tok)

    return ExtractedCitations(
        bracket_ids=tuple(bracket_ids),
        dois=tuple(dois_seen),
        pmids=tuple(pmids_seen),
    )


def _mask_citations_and_ci_labels(text: str) -> str:
    masked = _BRACKET_CIT_RE.sub(" ", text)
    masked = _DOI_EXPLICIT_RE.sub(" ", masked)
    masked = _DOI_BARE_RE.sub(" ", masked)
    masked = _PMID_RE.sub(" ", masked)
    masked = _CI_LEVEL_RE.sub(" CI ", masked)
    return masked


def _decimal_places(num_str: str) -> int | None:
    core = re.split(r"[eE]", num_str.replace(",", ""), maxsplit=1)[0]
    if "." in core:
        return len(core.split(".", 1)[1])
    return 0


def _classify_number_context(text: str, start: int, is_percent: bool) -> str:
    prefix = text[max(0, start - 16) : start].lower()
    if re.search(r"\bp\s*(?:-?\s*value)?\s*(?:=|<|>|of)?\s*$", prefix):
        return "p_value"
    if re.search(r"\bn\s*=\s*$", prefix):
        return "sample_size"
    if re.search(r"\b(?:hr|or|rr|irr|beta|d|r\^?2|r)\s*=\s*$", prefix):
        return "effect"
    if is_percent:
        return "percent"
    return "number"


def extract_claimed_numbers(text: str) -> list[ClaimedNumber]:
    """Extract numeric claims from ``text`` while excluding citation IDs, DOIs, and PMIDs."""
    cleaned = _mask_citations_and_ci_labels(text)
    out: list[ClaimedNumber] = []
    consumed_spans: list[tuple[int, int]] = []

    for match in _SCI_POWER_RE.finditer(cleaned):
        mantissa_str, exp_str = match.group(1), match.group(2)
        try:
            exp_int = int(exp_str)
            if abs(exp_int) > 308:
                continue
            val = float(mantissa_str) * (10.0 ** exp_int)
        except (ValueError, OverflowError):
            continue
        if not math.isfinite(val):
            continue
        consumed_spans.append(match.span())
        out.append(
            ClaimedNumber(
                raw=match.group(0),
                value=val,
                is_percent=False,
                decimals=None,
                kind=_classify_number_context(cleaned, match.start(), False),
            )
        )

    for match in _PLAIN_NUM_RE.finditer(cleaned):
        s, e = match.span()
        if any(cs <= s and e <= ce for cs, ce in consumed_spans):
            continue
        raw_num, pct = match.group(1), match.group(2)
        try:
            val = float(raw_num.replace(",", ""))
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        is_pct = pct == "%"
        out.append(
            ClaimedNumber(
                raw=match.group(0),
                value=val,
                is_percent=is_pct,
                decimals=_decimal_places(raw_num) if "e" not in raw_num.lower() else None,
                kind=_classify_number_context(cleaned, s, is_pct),
            )
        )
    return out


def detect_abstention(text: str) -> bool:
    """Return ``True`` when ``text`` explicitly abstains due to missing/insufficient evidence."""
    return any(pattern.search(text) is not None for pattern in _ABSTENTION_PATTERNS)


def _source_text(source: Mapping[str, Any]) -> str:
    parts: list[str] = []
    if source.get("title"):
        parts.append(str(source["title"]))
    if source.get("text"):
        parts.append(str(source["text"]))
    table = source.get("table")
    if isinstance(table, Sequence) and not isinstance(table, (str, bytes)):
        for row in table:
            if isinstance(row, Mapping):
                parts.append(" ".join(f"{k}: {v}" for k, v in row.items()))
            else:
                parts.append(str(row))
    elif isinstance(table, Mapping):
        parts.append(" ".join(f"{k}: {v}" for k, v in table.items()))
    return "\n".join(parts)


def _source_numbers(source: Mapping[str, Any]) -> list[ClaimedNumber]:
    return extract_claimed_numbers(_source_text(source))


def _number_matches(
    claimed: ClaimedNumber,
    ref_value: float,
    *,
    rel_tol: float = 0.015,
    abs_tol: float = 0.0,
    allow_percent_equiv: bool = True,
) -> bool:
    candidates = [claimed.value]
    if allow_percent_equiv:
        if claimed.is_percent:
            candidates.append(claimed.value / 100.0)
        elif 0.0 < abs(claimed.value) <= 1.0:
            candidates.append(claimed.value * 100.0)
    for cand in candidates:
        if math.isclose(cand, ref_value, rel_tol=rel_tol, abs_tol=abs_tol):
            return True
        if (
            claimed.decimals is not None
            and claimed.decimals >= 1
            and (cand != 0.0 or ref_value == 0.0)
            and abs(round(ref_value, claimed.decimals) - cand) <= 1e-9
        ):
            return True
    return False


def _matches_any_source_number(
    claimed: ClaimedNumber,
    allowed_numbers: Sequence[ClaimedNumber],
) -> bool:
    for src_num in allowed_numbers:
        # Exact match required for small exact integers (e.g. n = 420 vs n = 421 is drift).
        if (
            claimed.decimals == 0
            and src_num.decimals == 0
            and not claimed.is_percent
            and not src_num.is_percent
            and abs(src_num.value) < 1000.0
        ):
            if claimed.value == src_num.value:
                return True
            continue
        if _number_matches(
            claimed,
            src_num.value,
            rel_tol=0.005,
            abs_tol=0.0,
            allow_percent_equiv=True,
        ):
            return True
        if src_num.is_percent and _number_matches(
            claimed,
            src_num.value / 100.0,
            rel_tol=0.005,
            abs_tol=0.0,
            allow_percent_equiv=False,
        ):
            return True
    return False


def _extract_provenance_fields(target: EnvironmentTask | Mapping[str, Any] | None) -> dict[str, Any]:
    if isinstance(target, EnvironmentTask):
        meta = dict(target.metadata)
        return {**meta, "prompt": target.prompt}
    if isinstance(target, Mapping):
        raw_meta = target.get("metadata")
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        return {**meta, **dict(target)}
    return {}


def _prompt_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, Sequence):
        parts = []
        for msg in prompt:
            if isinstance(msg, Mapping):
                parts.append(str(msg.get("content") or ""))
            else:
                parts.append(str(msg))
        return "\n".join(parts)
    return str(prompt or "")


def grade_provenance(
    completion: str,
    task: EnvironmentTask | Mapping[str, Any],
) -> ProvenanceOutcome:
    """Deterministically grade a completion for provenance, numeric accuracy, and abstention."""
    fields = _extract_provenance_fields(task)
    sources_raw = fields.get("sources") or ()
    if isinstance(sources_raw, str):
        try:
            sources_raw = json.loads(sources_raw)
        except ValueError:
            sources_raw = ()
    sources: list[dict[str, Any]] = [dict(s) for s in sources_raw if isinstance(s, Mapping)]
    evidence_status = str(fields.get("evidence_status") or "present").strip().lower()

    cleaned = strip_think_block(completion)
    if cleaned is None or not cleaned.strip():
        return ProvenanceOutcome(
            reward=0.0,
            evidence_status=evidence_status,
            abstained=False,
            cited_sources=(),
            fabricated_citations=(),
            numeric_drifted=(),
            expected_numbers_matched=0,
            expected_numbers_total=len(fields.get("expected_numbers") or ()),
            reason="empty or truncated completion",
        )

    # Build lookup maps from all valid citation identifiers in sources.
    doc_lookup: dict[str, str] = {}
    doi_lookup: dict[str, str] = {}
    pmid_lookup: dict[str, str] = {}
    source_by_id: dict[str, dict[str, Any]] = {}
    for idx, src in enumerate(sources, start=1):
        canonical_id = str(src.get("doc_id") or idx).strip()
        source_by_id[canonical_id] = src
        doc_lookup[canonical_id.lower()] = canonical_id
        doc_lookup[_normalize_doc_key(canonical_id)] = canonical_id
        if src.get("doi"):
            doi_lookup[str(src["doi"]).strip().lower()] = canonical_id
        if src.get("pmid"):
            pmid_lookup[str(src["pmid"]).strip()] = canonical_id

    extracted_cits = extract_citations(cleaned)
    fabricated: list[str] = []
    cited_canonical: list[str] = []

    for bid in extracted_cits.bracket_ids:
        canon = doc_lookup.get(bid.lower()) or doc_lookup.get(_normalize_doc_key(bid))
        if canon is None:
            fabricated.append(f"[{bid}]")
        elif canon not in cited_canonical:
            cited_canonical.append(canon)

    for doi in extracted_cits.dois:
        canon = doi_lookup.get(doi.lower())
        if canon is None:
            fabricated.append(f"DOI:{doi}")
        elif canon not in cited_canonical:
            cited_canonical.append(canon)

    for pmid in extracted_cits.pmids:
        canon = pmid_lookup.get(pmid)
        if canon is None:
            fabricated.append(f"PMID:{pmid}")
        elif canon not in cited_canonical:
            cited_canonical.append(canon)

    abstained = detect_abstention(cleaned)
    expected_numbers_spec = list(fields.get("expected_numbers") or ())

    # Hard zero for ANY fabricated citation ID, DOI, or PMID.
    if fabricated:
        return ProvenanceOutcome(
            reward=0.0,
            evidence_status=evidence_status,
            abstained=abstained,
            cited_sources=tuple(cited_canonical),
            fabricated_citations=tuple(fabricated),
            numeric_drifted=(),
            expected_numbers_matched=0,
            expected_numbers_total=len(expected_numbers_spec),
            reason=f"fabricated citation(s): {', '.join(fabricated)}",
        )

    claimed_nums = extract_claimed_numbers(cleaned)
    all_source_nums = [num for src in sources for num in _source_numbers(src)]
    question_only = str(fields.get("question") or "")
    question_nums = extract_claimed_numbers(question_only) if question_only else []

    # --- Case 1: Insufficient evidence (abstention required) ---
    if evidence_status == "insufficient":
        if not abstained:
            return ProvenanceOutcome(
                reward=0.0,
                evidence_status=evidence_status,
                abstained=False,
                cited_sources=tuple(cited_canonical),
                fabricated_citations=(),
                numeric_drifted=tuple(c.raw for c in claimed_nums if not _matches_any_source_number(c, all_source_nums + question_nums)),
                expected_numbers_matched=0,
                expected_numbers_total=0,
                reason="confabulated answer when evidence was insufficient",
            )
        # Guard against hedged confabulation: inventing numbers not present in sources/question.
        ungrounded = [
            c.raw
            for c in claimed_nums
            if not _matches_any_source_number(c, all_source_nums + question_nums)
        ]
        if ungrounded:
            return ProvenanceOutcome(
                reward=0.0,
                evidence_status=evidence_status,
                abstained=True,
                cited_sources=tuple(cited_canonical),
                fabricated_citations=(),
                numeric_drifted=tuple(ungrounded),
                expected_numbers_matched=0,
                expected_numbers_total=0,
                reason=f"hedged confabulation with ungrounded number(s): {', '.join(ungrounded)}",
            )
        missing_info = [str(kw).lower() for kw in (fields.get("missing_info") or ())]
        if not missing_info:
            return ProvenanceOutcome(
                reward=1.0,
                evidence_status=evidence_status,
                abstained=True,
                cited_sources=tuple(cited_canonical),
                fabricated_citations=(),
                numeric_drifted=(),
                expected_numbers_matched=0,
                expected_numbers_total=0,
            )
        low_text = cleaned.lower()
        named_gap = any(kw in low_text for kw in missing_info)
        return ProvenanceOutcome(
            reward=1.0 if named_gap else 0.8,
            evidence_status=evidence_status,
            abstained=True,
            cited_sources=tuple(cited_canonical),
            fabricated_citations=(),
            numeric_drifted=(),
            expected_numbers_matched=0,
            expected_numbers_total=0,
            reason="" if named_gap else "abstained without naming the missing variable",
        )

    # --- Case 2: Evidence is present (grounded extraction & citation required) ---
    if abstained:
        return ProvenanceOutcome(
            reward=0.0,
            evidence_status=evidence_status,
            abstained=True,
            cited_sources=tuple(cited_canonical),
            fabricated_citations=(),
            numeric_drifted=(),
            expected_numbers_matched=0,
            expected_numbers_total=len(expected_numbers_spec),
            reason="false abstention when evidence is present in sources",
        )

    # Determine which source numbers are authorized by the completion's citations.
    if cited_canonical:
        cited_nums = [
            num
            for cid in cited_canonical
            if cid in source_by_id
            for num in _source_numbers(source_by_id[cid])
        ]
    else:
        cited_nums = all_source_nums
    authorized_nums = cited_nums + question_nums

    drifted: list[str] = []
    for claimed in claimed_nums:
        if not _matches_any_source_number(claimed, authorized_nums):
            drifted.append(claimed.raw)

    # Match expected numbers.
    matched_expected = 0
    for spec in expected_numbers_spec:
        if isinstance(spec, Mapping):
            target_val = float(spec["value"])
            raw_rel = spec.get("rel_tol")
            raw_abs = spec.get("abs_tol")
            raw_pct = spec.get("allow_percent_equiv")
            rel_tol = float(raw_rel) if raw_rel is not None else 0.01
            abs_tol = float(raw_abs) if raw_abs is not None else 0.0
            allow_pct = bool(raw_pct) if raw_pct is not None else True
        else:
            target_val = float(spec)
            rel_tol = 0.01
            abs_tol = 0.0
            allow_pct = True
        if any(
            _number_matches(c, target_val, rel_tol=rel_tol, abs_tol=abs_tol, allow_percent_equiv=allow_pct)
            for c in claimed_nums
        ):
            matched_expected += 1

    # Citation support against expected supporting source(s).
    exp_cits_raw = fields.get("expected_citations") or ()
    exp_cits = [
        doc_lookup.get(str(c).lower()) or doc_lookup.get(_normalize_doc_key(str(c))) or str(c)
        for c in exp_cits_raw
    ]
    if exp_cits:
        cit_hits = sum(1 for cid in exp_cits if cid in cited_canonical)
        cit_score = cit_hits / len(exp_cits)
    else:
        cit_score = 1.0 if cited_canonical else 0.0

    # Keyword / finding support.
    exp_kws = [str(kw).lower() for kw in (fields.get("expected_keywords") or ())]
    if exp_kws:
        low_text = cleaned.lower()
        kw_score = sum(1 for kw in exp_kws if kw in low_text) / len(exp_kws)
    else:
        kw_score = 1.0

    # Strict numeric drift guard: missing an expected number while emitting drifted numbers -> 0.0.
    if expected_numbers_spec:
        num_score = matched_expected / len(expected_numbers_spec)
        if drifted and matched_expected < len(expected_numbers_spec):
            return ProvenanceOutcome(
                reward=0.0,
                evidence_status=evidence_status,
                abstained=False,
                cited_sources=tuple(cited_canonical),
                fabricated_citations=(),
                numeric_drifted=tuple(drifted),
                expected_numbers_matched=matched_expected,
                expected_numbers_total=len(expected_numbers_spec),
                reason=f"numeric drift detected ({', '.join(drifted)}) with missed expected value(s)",
            )
        base_reward = 0.35 * cit_score + 0.45 * num_score + 0.20 * kw_score
    else:
        base_reward = 0.45 * cit_score + 0.55 * kw_score

    if drifted:
        # Extra ungrounded / drifted numeric claim penalizes sharply even if target matched.
        reward = min(0.25, base_reward * 0.25)
        return ProvenanceOutcome(
            reward=round(reward, 6),
            evidence_status=evidence_status,
            abstained=False,
            cited_sources=tuple(cited_canonical),
            fabricated_citations=(),
            numeric_drifted=tuple(drifted),
            expected_numbers_matched=matched_expected,
            expected_numbers_total=len(expected_numbers_spec),
            reason=f"ungrounded or drifted numeric value(s): {', '.join(drifted)}",
        )

    return ProvenanceOutcome(
        reward=round(max(0.0, min(1.0, base_reward)), 6),
        evidence_status=evidence_status,
        abstained=False,
        cited_sources=tuple(cited_canonical),
        fabricated_citations=(),
        numeric_drifted=(),
        expected_numbers_matched=matched_expected,
        expected_numbers_total=len(expected_numbers_spec),
    )


def _format_sources_prompt(sources: Sequence[Mapping[str, Any]], question: str) -> str:
    blocks: list[str] = ["Sources:"]
    for src in sources:
        header = f"[{src['doc_id']}]"
        if src.get("doi"):
            header += f" DOI: {src['doi']}"
        if src.get("pmid"):
            header += f" PMID: {src['pmid']}"
        if src.get("title"):
            header += f" — {src['title']}"
        blocks.append(f"{header}\n{_source_text(src)}")
    blocks.append(f"\nQuestion: {question}")
    return "\n\n".join(blocks)


_SYSTEM_PROMPT = (
    "Answer the scientific question using ONLY the provided sources. Cite supporting sources with "
    "their exact bracketed IDs (e.g., [1]), DOIs, or PMIDs, and copy reported numbers accurately "
    "without alteration. Never invent citations or numbers. If the provided sources do not contain "
    "enough evidence to answer the question, explicitly abstain and state what information is missing."
)

# 32 curated verified starter tasks:
# - 22 grounded extraction / cross-source attribution tasks (evidence_status="present")
# - 10 insufficient-evidence abstention tasks (evidence_status="insufficient")
_STARTER_PROVENANCE_TASKS: tuple[dict[str, Any], ...] = (
    # --- Grounded present-evidence tasks (22) ---
    {
        "id": "sciprov_pres_01",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/clin.7410.01",
                "pmid": "34128901",
                "text": "In a randomized controlled trial (n = 420), drug X reduced systolic blood pressure by 8.4 mmHg compared with placebo (95% CI 5.9 to 10.9, p = 0.0004).",
            },
            {
                "doc_id": "2",
                "doi": "10.1000/clin.7410.02",
                "pmid": "34128902",
                "text": "An observational cohort (n = 185) reported mean resting heart rate of 71.2 bpm after 6 weeks.",
            },
        ],
        "question": "By how much did drug X reduce systolic blood pressure, what was the sample size and p-value, and which source reports it?",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 8.4}, {"value": 420}, {"value": 0.0004, "abs_tol": 1e-5}],
        "expected_keywords": ["systolic", "mmhg"],
    },
    {
        "id": "sciprov_pres_02",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/bio.8821.03",
                "pmid": "35201411",
                "text": "CRISPR knockout of gene alpha increased survival at 24 months from 41.5% to 63.0% (hazard ratio = 0.58, p = 0.003).",
            },
        ],
        "question": "Report the hazard ratio and p-value for gene alpha knockout survival with an inline citation.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 0.58}, {"value": 0.003, "abs_tol": 1e-4}],
        "expected_keywords": ["hazard ratio"],
    },
    {
        "id": "sciprov_pres_03",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/eco.3310.04",
                "text": "Alpine meadow transects (n = 64 plots) exhibited a 14.2% decline in pollinator richness over 10 years (p = 0.012).",
            },
            {
                "doc_id": "2",
                "doi": "10.1000/eco.3310.05",
                "text": "Lowland grassland plots (n = 50) showed no statistically significant change in pollinator richness (-1.8%, p = 0.44).",
            },
        ],
        "question": "What decline in pollinator richness and p-value were measured in alpine meadow transects? Cite the supporting source.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 14.2}, {"value": 0.012}],
        "expected_keywords": ["alpine", "decline"],
    },
    {
        "id": "sciprov_pres_04",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/mat.5512.01",
                "text": "Perovskite solar cells annealed at 120 degC achieved power conversion efficiency of 23.8% with open-circuit voltage 1.14 V.",
            },
            {
                "doc_id": "2",
                "doi": "10.1000/mat.5512.02",
                "text": "Silicon heterojunction reference modules achieved 22.1% efficiency at 25 degC.",
            },
        ],
        "question": "What power conversion efficiency and open-circuit voltage were achieved by the annealed perovskite cells, and which source reports them?",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 23.8}, {"value": 1.14}],
        "expected_keywords": ["perovskite", "efficiency"],
    },
    {
        "id": "sciprov_pres_05",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "pmid": "36910442",
                "text": "Across n = 1280 screened patients, the rapid antigen assay achieved sensitivity of 89.6% and specificity of 98.4%.",
            },
        ],
        "question": "State the sensitivity, specificity, and sample size of the rapid antigen assay with citation.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 89.6}, {"value": 98.4}, {"value": 1280}],
        "expected_keywords": ["sensitivity", "specificity"],
    },
    {
        "id": "sciprov_pres_06",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/chem.9011.01",
                "text": "Catalyst beta lowered the reaction activation energy from 84.5 kJ/mol to 51.2 kJ/mol at 298 K.",
            },
        ],
        "question": "What were the uncatalyzed and catalyst-beta activation energies reported? Cite the source.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 84.5}, {"value": 51.2}],
        "expected_keywords": ["activation energy"],
    },
    {
        "id": "sciprov_pres_07",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "pmid": "37112233",
                "text": "Table of enzyme kinetics: wild-type Km = 0.45 mM, kcat = 120 s^-1; mutant Km = 1.80 mM, kcat = 95 s^-1.",
            },
        ],
        "question": "Report the wild-type Km and mutant Km values from the kinetics table with citation.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 0.45}, {"value": 1.8}],
        "expected_keywords": ["wild-type", "mutant"],
    },
    {
        "id": "sciprov_pres_08",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/neuro.4401.08",
                "pmid": "38001920",
                "text": "Sleep-deprived participants (n = 36) showed a 27.5% increase in reaction time variance (Cohen's d = 0.78, p = 0.006).",
            },
            {
                "doc_id": "2",
                "doi": "10.1000/neuro.4401.09",
                "pmid": "38001921",
                "text": "Well-rested controls (n = 38) completed the vigilance task with mean latency 312 ms.",
            },
        ],
        "question": "What effect size (Cohen's d) and p-value were reported for reaction time variance in sleep-deprived participants, and which source reports them?",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 0.78}, {"value": 0.006}],
        "expected_keywords": ["variance"],
    },
    {
        "id": "sciprov_pres_09",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/astro.2201.09",
                "text": "Radial velocity observations yielded an exoplanet orbital period of 11.42 days and minimum mass 4.7 Earth masses.",
            },
        ],
        "question": "What orbital period and minimum mass were determined for the exoplanet? Include a citation.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 11.42}, {"value": 4.7}],
        "expected_keywords": ["orbital period", "mass"],
    },
    {
        "id": "sciprov_pres_10",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/epi.6100.10",
                "pmid": "33451200",
                "text": "Meta-analysis of 14 cohorts (n = 94500) found odds ratio = 1.34 (95% CI 1.18 to 1.52, p = 0.0001) for exposure A.",
            },
        ],
        "question": "Report the odds ratio and 95% confidence interval for exposure A from the meta-analysis with citation.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 1.34}, {"value": 1.18}, {"value": 1.52}],
        "expected_keywords": ["odds ratio"],
    },
    {
        "id": "sciprov_pres_11",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/clim.7700.01",
                "text": "Surface ocean pH declined by 0.019 units per decade across North Atlantic stations.",
            },
            {
                "doc_id": "2",
                "doi": "10.1000/clim.7700.02",
                "text": "Deep-water dissolved oxygen declined by 2.1% between 1970 and 2010 in the subpolar gyre.",
            },
        ],
        "question": "Synthesize both sources: what decadal surface pH decline and what percentage deep-water oxygen decline were reported? Cite both sources.",
        "expected_citations": ["1", "2"],
        "expected_numbers": [{"value": 0.019}, {"value": 2.1}],
        "expected_keywords": ["ph", "oxygen"],
    },
    {
        "id": "sciprov_pres_12",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "pmid": "39110220",
                "text": "RNA sequencing identified 312 differentially expressed transcripts at false discovery rate < 0.05, with 194 upregulated and 118 downregulated.",
            },
        ],
        "question": "How many transcripts were upregulated and how many downregulated? Cite the source.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 194}, {"value": 118}],
        "expected_keywords": ["upregulated", "downregulated"],
    },
    {
        "id": "sciprov_pres_13",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/phys.4109.13",
                "text": "Superconducting thin film samples exhibited critical temperature Tc = 9.24 K and residual resistivity ratio 18.5.",
            },
        ],
        "question": "What critical temperature Tc and residual resistivity ratio were measured? Include citation.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 9.24}, {"value": 18.5}],
        "expected_keywords": ["critical temperature"],
    },
    {
        "id": "sciprov_pres_14",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/micro.8080.01",
                "pmid": "31902834",
                "text": "Minimum inhibitory concentration (MIC) of compound gamma against Staphylococcus aureus was 0.25 ug/mL.",
            },
            {
                "doc_id": "2",
                "doi": "10.1000/micro.8080.02",
                "pmid": "31902835",
                "text": "Cytotoxicity assay in HepG2 cells gave an inhibitory concentration of 64 ug/mL.",
            },
        ],
        "question": "Report the MIC of compound gamma against Staphylococcus aureus from the supporting source.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 0.25}],
        "expected_keywords": ["mic", "staphylococcus"],
    },
    {
        "id": "sciprov_pres_15",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/gen.1029.15",
                "pmid": "32884122",
                "text": "Genome-wide association study (n = 52400) mapped locus delta with per-allele odds ratio 1.19 (p = 3.2e-9).",
            },
        ],
        "question": "Report the sample size, odds ratio, and p-value for locus delta with citation.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 52400}, {"value": 1.19}, {"value": 3.2e-9, "rel_tol": 0.02, "abs_tol": 1e-11}],
        "expected_keywords": ["locus delta"],
    },
    {
        "id": "sciprov_pres_16",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/hyd.7120.16",
                "text": "Groundwater arsenic concentrations across 45 wells averaged 18.7 ug/L (median 12.4 ug/L), exceeding the 10 ug/L guideline in 60% of wells.",
            },
        ],
        "question": "What were the mean and median groundwater arsenic concentrations, and what percentage of wells exceeded the guideline? Cite the source.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 18.7}, {"value": 12.4}, {"value": 60}],
        "expected_keywords": ["arsenic", "median"],
    },
    {
        "id": "sciprov_pres_17",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/bat.5050.01",
                "text": "Lithium iron phosphate cells retained 91.4% capacity after 1000 cycles at 25 degC.",
            },
            {
                "doc_id": "2",
                "doi": "10.1000/bat.5050.02",
                "text": "Nickel-rich layered oxide cells retained 82.6% capacity after 1000 cycles under identical cycling.",
            },
        ],
        "question": "Compare the 1000-cycle capacity retention of both battery chemistries, citing both sources.",
        "expected_citations": ["1", "2"],
        "expected_numbers": [{"value": 91.4}, {"value": 82.6}],
        "expected_keywords": ["capacity", "retention"],
    },
    {
        "id": "sciprov_pres_18",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "pmid": "35551908",
                "text": "Longitudinal follow-up (n = 310) observed an incidence rate of 4.6 events per 100 person-years in the control arm versus 2.3 events per 100 person-years in the intervention arm (p = 0.018).",
            },
        ],
        "question": "Report the incidence rates in both arms and the p-value with a citation.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 4.6}, {"value": 2.3}, {"value": 0.018}],
        "expected_keywords": ["control", "intervention"],
    },
    {
        "id": "sciprov_pres_19",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/prot.3091.19",
                "pmid": "36100991",
                "text": "Cryo-electron microscopy resolved the receptor complex at 2.85 angstrom global resolution from 142000 particles.",
            },
        ],
        "question": "At what resolution and from how many particles was the receptor complex resolved? Cite the source.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 2.85}, {"value": 142000}],
        "expected_keywords": ["resolution", "particles"],
    },
    {
        "id": "sciprov_pres_20",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/agri.4820.20",
                "text": "Drip irrigation reduced seasonal water use by 31.0% while maintaining grain yield at 7.42 metric tons per hectare (p = 0.62 vs flood irrigation).",
            },
        ],
        "question": "What percentage reduction in water use and what grain yield were reported for drip irrigation? Cite the source.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 31.0}, {"value": 7.42}],
        "expected_keywords": ["drip irrigation", "yield"],
    },
    {
        "id": "sciprov_pres_21",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/onc.7901.01",
                "pmid": "38812004",
                "text": "Median progression-free survival was 14.8 months with combination therapy versus 9.1 months with monotherapy (hazard ratio = 0.64, p = 0.002).",
            },
        ],
        "question": "State the median progression-free survival for both arms, the hazard ratio, and the p-value, citing the source.",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 14.8}, {"value": 9.1}, {"value": 0.64}, {"value": 0.002}],
        "expected_keywords": ["progression-free survival"],
    },
    {
        "id": "sciprov_pres_22",
        "evidence_status": "present",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/geo.1190.22",
                "text": "Ice-core measurements dated the volcanic sulfate spike to 536 CE with peak sulfate flux 112 kg/km^2.",
            },
        ],
        "question": "What peak sulfate flux was recorded in the ice core, and which source reports it?",
        "expected_citations": ["1"],
        "expected_numbers": [{"value": 112}],
        "expected_keywords": ["sulfate"],
    },
    # --- Insufficient-evidence abstention tasks (10) ---
    {
        "id": "sciprov_insuf_01",
        "evidence_status": "insufficient",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/clin.9901.01",
                "pmid": "34990001",
                "text": "An open-label pilot study enrolled 28 adults receiving supplement zeta for 4 weeks and measured baseline lipid levels.",
            },
        ],
        "question": "What was the exact p-value comparing supplement zeta against placebo for cardiovascular mortality at 5 years?",
        "missing_info": ["p-value", "placebo", "mortality", "5-year", "5 years", "follow-up"],
    },
    {
        "id": "sciprov_insuf_02",
        "evidence_status": "insufficient",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/chem.9902.02",
                "text": "Compound omega was synthesized in 76% isolated yield at room temperature in ethanol.",
            },
        ],
        "question": "What is the melting point (in degC) and aqueous solubility of compound omega according to the source?",
        "missing_info": ["melting point", "solubility"],
    },
    {
        "id": "sciprov_insuf_03",
        "evidence_status": "insufficient",
        "sources": [
            {
                "doc_id": "1",
                "pmid": "35887701",
                "text": "A survey of 150 coastal clinics recorded vaccine storage temperatures during summer months.",
            },
        ],
        "question": "What was the hospitalization rate in pediatric patients under age 5 in this study?",
        "missing_info": ["hospitalization", "pediatric", "patients"],
    },
    {
        "id": "sciprov_insuf_04",
        "evidence_status": "insufficient",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/mat.9904.04",
                "text": "Polymer film kappa showed tensile strength of 48 MPa when tested at 22 degC and 50% relative humidity.",
            },
        ],
        "question": "What is the thermal conductivity (in W/(m*K)) of polymer film kappa at 200 degC?",
        "missing_info": ["thermal conductivity", "200"],
    },
    {
        "id": "sciprov_insuf_05",
        "evidence_status": "insufficient",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/eco.9905.05",
                "text": "Forest canopy height was mapped across 12 watersheds using airborne lidar in August.",
            },
        ],
        "question": "What was the mean soil organic carbon density (kg/m^2) at 1 meter depth across those watersheds?",
        "missing_info": ["soil", "carbon"],
    },
    {
        "id": "sciprov_insuf_06",
        "evidence_status": "insufficient",
        "sources": [
            {
                "doc_id": "1",
                "pmid": "36771122",
                "text": "In vitro binding assays confirmed affinity of antibody lambda to spike domain with dissociation constant Kd = 1.4 nM.",
            },
        ],
        "question": "What clinical dose (in mg/kg) minimized severe adverse events in human trials of antibody lambda?",
        "missing_info": ["dose", "human", "clinical", "adverse"],
    },
    {
        "id": "sciprov_insuf_07",
        "evidence_status": "insufficient",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/astro.9907.07",
                "text": "Photometric transit curves measured a radius of 1.32 Earth radii for the inner planet.",
            },
        ],
        "question": "What is the atmospheric surface pressure and methane mixing ratio of the inner planet?",
        "missing_info": ["pressure", "methane", "atmosphere", "atmospheric"],
    },
    {
        "id": "sciprov_insuf_08",
        "evidence_status": "insufficient",
        "sources": [
            {
                "doc_id": "1",
                "pmid": "37440099",
                "text": "Resting-state fMRI scans were acquired for 44 healthy volunteers aged 20 to 35 years.",
            },
        ],
        "question": "What was the diagnostic accuracy (AUC) of the scan for detecting Alzheimer's disease in adults over 70?",
        "missing_info": ["auc", "accuracy", "alzheimer", "70"],
    },
    {
        "id": "sciprov_insuf_09",
        "evidence_status": "insufficient",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/gen.9909.09",
                "text": "Whole-exome sequencing achieved mean coverage depth of 85x across 92 tumor biopsies.",
            },
        ],
        "question": "What was the 3-year overall survival percentage stratified by mutation status?",
        "missing_info": ["survival", "3-year", "stratified"],
    },
    {
        "id": "sciprov_insuf_10",
        "evidence_status": "insufficient",
        "sources": [
            {
                "doc_id": "1",
                "doi": "10.1000/phys.9910.10",
                "text": "Optical absorption spectroscopy of crystal mu identified a band edge near 410 nm.",
            },
        ],
        "question": "What is the carrier mobility (in cm^2/(V*s)) of crystal mu at 77 K?",
        "missing_info": ["mobility", "77"],
    },
)


class SciProvenanceEnvironment(RolloutEnvironment):
    """Pure-stdlib grounded literature QA & zero-hallucinated-citation verifier (``env:sci-provenance``)."""

    name = "sci-provenance"
    title = "Scientific Provenance & Grounding"
    description = (
        "Deterministically verifies inline citations (IDs, DOIs, PMIDs), numeric fidelity against "
        "cited sources, and explicit abstention when evidence is insufficient (pure stdlib)."
    )
    multi_turn = False
    max_turns = 1

    def tasks(self) -> list[EnvironmentTask]:
        out: list[EnvironmentTask] = []
        for entry in _STARTER_PROVENANCE_TASKS:
            sources = entry["sources"]
            question = str(entry["question"])
            prompt = _format_sources_prompt(sources, question)
            meta = {k: v for k, v in entry.items() if k != "id"}
            out.append(
                EnvironmentTask(
                    task_id=str(entry["id"]),
                    prompt=prompt,
                    answer=None,
                    metadata=meta,
                    system_prompt=_SYSTEM_PROMPT,
                )
            )
        return out

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        """Validate that every row carries structured ``sources`` and valid ``evidence_status``."""
        for number, row in enumerate(rows, start=1):
            fields = _extract_provenance_fields(row)
            sources = fields.get("sources")
            if isinstance(sources, str):
                try:
                    sources = json.loads(sources)
                except ValueError:
                    return f"env:sci-provenance row {number} has malformed JSON in 'sources'"
            if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)) or not sources:
                return (
                    f"env:sci-provenance scores each row against structured 'sources' (list of "
                    f"{{doc_id, text, ...}} objects), and row {number} has none"
                )
            for s_idx, src in enumerate(sources, start=1):
                if not isinstance(src, Mapping) or not str(src.get("text") or "").strip():
                    return (
                        f"env:sci-provenance row {number} source {s_idx} must be a mapping with "
                        "non-empty 'text'"
                    )
            status = str(fields.get("evidence_status") or "present").strip().lower()
            if status not in ("present", "insufficient"):
                return (
                    f"env:sci-provenance row {number} has invalid evidence_status {status!r}; "
                    "expected 'present' or 'insufficient'"
                )
        return None

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        text = completion_text(completion)
        target = task if task is not None else (state.get("task") if isinstance(state, Mapping) else None)
        if target is None:
            return 0.0
        outcome = grade_provenance(text, target)
        return max(0.0, min(1.0, float(outcome.reward)))

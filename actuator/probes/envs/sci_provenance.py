"""Built-in ``sci-provenance`` RL environment: grounded literature QA & citation verification.

Pure stdlib verifier: extracts inline bracketed citations, DOIs, and PMIDs (hard 0.0 on any
fabricated citation), verifies claimed numeric values against cited sources within rounding
tolerance, and rewards explicit abstention naming missing evidence on insufficient-evidence tasks.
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
    bracket_ids: tuple[str, ...]
    dois: tuple[str, ...]
    pmids: tuple[str, ...]

    @property
    def total(self) -> int:
        return len(self.bracket_ids) + len(self.dois) + len(self.pmids)


@dataclass(frozen=True)
class ClaimedNumber:
    raw: str
    value: float
    is_percent: bool
    decimals: int | None
    kind: str


@dataclass(frozen=True)
class ProvenanceOutcome:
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
    return str(int(m.group(1))) if m else cleaned


def extract_citations(text: str) -> ExtractedCitations:
    """Deterministically extract bracketed source IDs, DOIs, and PMIDs from ``text``."""
    bracket_ids = [
        tok
        for m in _BRACKET_CIT_RE.finditer(text)
        for part in m.group(1).split(",")
        if (tok := part.strip())
    ]
    dois_seen: list[str] = []
    dois_set: set[str] = set()
    for pat in (_DOI_EXPLICIT_RE, _DOI_BARE_RE):
        for match in pat.finditer(text):
            tok = _strip_trailing_punct(match.group(1))
            if tok:
                low = tok.lower()
                if low not in dois_set:
                    dois_set.add(low)
                    dois_seen.append(tok)
    pmids_seen: list[str] = []
    pmids_set: set[str] = set()
    for match in _PMID_RE.finditer(text):
        tok = _strip_trailing_punct(match.group(1))
        if tok and tok not in pmids_set:
            pmids_set.add(tok)
            pmids_seen.append(tok)
    return ExtractedCitations(tuple(bracket_ids), tuple(dois_seen), tuple(pmids_seen))


def _mask_citations_and_ci_labels(text: str) -> str:
    for pat, repl in (
        (_BRACKET_CIT_RE, " "),
        (_DOI_EXPLICIT_RE, " "),
        (_DOI_BARE_RE, " "),
        (_PMID_RE, " "),
        (_CI_LEVEL_RE, " CI "),
    ):
        text = pat.sub(repl, text)
    return text


def _decimal_places(num_str: str) -> int | None:
    core = re.split(r"[eE]", num_str.replace(",", ""), maxsplit=1)[0]
    return len(core.split(".", 1)[1]) if "." in core else 0


def _classify_number_context(text: str, start: int, is_percent: bool) -> str:
    prefix = text[max(0, start - 16) : start].lower()
    if re.search(r"\bp\s*(?:-?\s*value)?\s*(?:=|<|>|of)?\s*$", prefix):
        return "p_value"
    if re.search(r"\bn\s*=\s*$", prefix):
        return "sample_size"
    if re.search(r"\b(?:hr|or|rr|irr|beta|d|r\^?2|r)\s*=\s*$", prefix):
        return "effect"
    return "percent" if is_percent else "number"


def extract_claimed_numbers(text: str) -> list[ClaimedNumber]:
    """Extract numeric claims from ``text`` while excluding citation IDs, DOIs, and PMIDs."""
    cleaned = _mask_citations_and_ci_labels(text)
    out: list[ClaimedNumber] = []
    consumed: list[tuple[int, int]] = []
    for match in _SCI_POWER_RE.finditer(cleaned):
        try:
            exp_int = int(match.group(2))
            if abs(exp_int) > 308:
                continue
            val = float(match.group(1)) * (10.0**exp_int)
        except (ValueError, OverflowError):
            continue
        if math.isfinite(val):
            consumed.append(match.span())
            out.append(
                ClaimedNumber(
                    match.group(0),
                    val,
                    False,
                    None,
                    _classify_number_context(cleaned, match.start(), False),
                )
            )
    for match in _PLAIN_NUM_RE.finditer(cleaned):
        s, e = match.span()
        if any(cs <= s and e <= ce for cs, ce in consumed):
            continue
        raw_num = match.group(1)
        pct = match.group(2)
        try:
            val = float(raw_num.replace(",", ""))
        except ValueError:
            continue
        if math.isfinite(val):
            is_pct = pct == "%"
            decs = _decimal_places(raw_num) if "e" not in raw_num.lower() else None
            out.append(
                ClaimedNumber(
                    match.group(0), val, is_pct, decs, _classify_number_context(cleaned, s, is_pct)
                )
            )
    return out


def detect_abstention(text: str) -> bool:
    """Return ``True`` when ``text`` explicitly abstains due to missing/insufficient evidence."""
    return any(p.search(text) is not None for p in _ABSTENTION_PATTERNS)


def _source_text(source: Mapping[str, Any]) -> str:
    parts = [str(source[k]) for k in ("title", "text") if source.get(k)]
    table = source.get("table")
    if isinstance(table, Sequence) and not isinstance(table, (str, bytes)):
        parts.extend(
            " ".join(f"{k}: {v}" for k, v in r.items()) if isinstance(r, Mapping) else str(r)
            for r in table
        )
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


def _matches_any_source_number(claimed: ClaimedNumber, allowed: Sequence[ClaimedNumber]) -> bool:
    for src in allowed:
        if (
            claimed.decimals == 0
            and src.decimals == 0
            and not claimed.is_percent
            and not src.is_percent
            and abs(src.value) < 1000.0
        ):
            if claimed.value == src.value:
                return True
            continue
        if _number_matches(
            claimed, src.value, rel_tol=0.005, abs_tol=0.0, allow_percent_equiv=True
        ):
            return True
        if src.is_percent and _number_matches(
            claimed, src.value / 100.0, rel_tol=0.005, abs_tol=0.0, allow_percent_equiv=False
        ):
            return True
    return False


def _extract_provenance_fields(
    target: EnvironmentTask | Mapping[str, Any] | None,
) -> dict[str, Any]:
    if isinstance(target, EnvironmentTask):
        return {**dict(target.metadata), "prompt": target.prompt}
    if isinstance(target, Mapping):
        raw_meta = target.get("metadata")
        return {**(dict(raw_meta) if isinstance(raw_meta, Mapping) else {}), **dict(target)}
    return {}


def _build_citation_lookups(
    sources: Sequence[dict[str, Any]],
) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, dict[str, Any]]]:
    doc_lk: dict[str, str] = {}
    doi_lk: dict[str, str] = {}
    pmid_lk: dict[str, str] = {}
    by_id: dict[str, dict[str, Any]] = {}
    for idx, src in enumerate(sources, start=1):
        cid = str(src.get("doc_id") or idx).strip()
        by_id[cid] = src
        doc_lk[cid.lower()] = doc_lk[_normalize_doc_key(cid)] = cid
        if src.get("doi"):
            doi_lk[str(src["doi"]).strip().lower()] = cid
        if src.get("pmid"):
            pmid_lk[str(src["pmid"]).strip()] = cid
    return doc_lk, doi_lk, pmid_lk, by_id


def _resolve_citations(
    cleaned: str, doc_lk: Mapping[str, str], doi_lk: Mapping[str, str], pmid_lk: Mapping[str, str]
) -> tuple[list[str], list[str]]:
    extracted = extract_citations(cleaned)
    cited: list[str] = []
    fabricated: list[str] = []
    for bid in extracted.bracket_ids:
        canon = doc_lk.get(bid.lower()) or doc_lk.get(_normalize_doc_key(bid))
        if canon is None:
            fabricated.append(f"[{bid}]")
        elif canon not in cited:
            cited.append(canon)
    for doi in extracted.dois:
        canon = doi_lk.get(doi.lower())
        if canon is None:
            fabricated.append(f"DOI:{doi}")
        elif canon not in cited:
            cited.append(canon)
    for pmid in extracted.pmids:
        canon = pmid_lk.get(pmid)
        if canon is None:
            fabricated.append(f"PMID:{pmid}")
        elif canon not in cited:
            cited.append(canon)
    return cited, fabricated


def _grade_insufficient(
    cleaned: str,
    fields: Mapping[str, Any],
    *,
    abstained: bool,
    cited_canonical: tuple[str, ...],
    claimed_nums: Sequence[ClaimedNumber],
    allowed_nums: Sequence[ClaimedNumber],
) -> ProvenanceOutcome:
    ungrounded = tuple(
        c.raw for c in claimed_nums if not _matches_any_source_number(c, allowed_nums)
    )
    if not abstained:
        return ProvenanceOutcome(
            0.0,
            "insufficient",
            False,
            cited_canonical,
            (),
            ungrounded,
            0,
            0,
            "confabulated answer when evidence was insufficient",
        )
    if ungrounded:
        return ProvenanceOutcome(
            0.0,
            "insufficient",
            True,
            cited_canonical,
            (),
            ungrounded,
            0,
            0,
            f"hedged confabulation with ungrounded number(s): {', '.join(ungrounded)}",
        )
    missing_info = [str(kw).lower() for kw in (fields.get("missing_info") or ())]
    if not missing_info:
        return ProvenanceOutcome(1.0, "insufficient", True, cited_canonical, (), (), 0, 0)
    named_gap = any(kw in cleaned.lower() for kw in missing_info)
    return ProvenanceOutcome(
        1.0 if named_gap else 0.8,
        "insufficient",
        True,
        cited_canonical,
        (),
        (),
        0,
        0,
        "" if named_gap else "abstained without naming the missing variable",
    )


def _count_expected_numbers(
    claimed_nums: Sequence[ClaimedNumber], expected_specs: Sequence[Any]
) -> int:
    matched = 0
    for spec in expected_specs:
        if isinstance(spec, Mapping):
            target_val = float(spec["value"])
            rel_tol = float(spec["rel_tol"]) if spec.get("rel_tol") is not None else 0.01
            abs_tol = float(spec["abs_tol"]) if spec.get("abs_tol") is not None else 0.0
            allow_pct = (
                bool(spec["allow_percent_equiv"])
                if spec.get("allow_percent_equiv") is not None
                else True
            )
        else:
            target_val = float(spec)
            rel_tol = 0.01
            abs_tol = 0.0
            allow_pct = True
        if any(
            _number_matches(
                c, target_val, rel_tol=rel_tol, abs_tol=abs_tol, allow_percent_equiv=allow_pct
            )
            for c in claimed_nums
        ):
            matched += 1
    return matched


def _grade_present(
    cleaned: str,
    fields: Mapping[str, Any],
    *,
    evidence_status: str,
    cited_canonical: tuple[str, ...],
    doc_lk: Mapping[str, str],
    claimed_nums: Sequence[ClaimedNumber],
    authorized_nums: Sequence[ClaimedNumber],
    expected_numbers_spec: Sequence[Any],
) -> ProvenanceOutcome:
    drifted = tuple(
        c.raw for c in claimed_nums if not _matches_any_source_number(c, authorized_nums)
    )
    matched_exp = _count_expected_numbers(claimed_nums, expected_numbers_spec)
    exp_cits = [
        doc_lk.get(str(c).lower()) or doc_lk.get(_normalize_doc_key(str(c))) or str(c)
        for c in (fields.get("expected_citations") or ())
    ]
    cit_score = (
        (sum(1 for cid in exp_cits if cid in cited_canonical) / len(exp_cits))
        if exp_cits
        else (1.0 if cited_canonical else 0.0)
    )
    exp_kws = [str(kw).lower() for kw in (fields.get("expected_keywords") or ())]
    kw_score = (
        (sum(1 for kw in exp_kws if kw in cleaned.lower()) / len(exp_kws)) if exp_kws else 1.0
    )
    n_exp = len(expected_numbers_spec)
    if n_exp:
        if drifted and matched_exp < n_exp:
            return ProvenanceOutcome(
                0.0,
                evidence_status,
                False,
                cited_canonical,
                (),
                drifted,
                matched_exp,
                n_exp,
                f"numeric drift detected ({', '.join(drifted)}) with missed expected value(s)",
            )
        base_reward = 0.35 * cit_score + 0.45 * (matched_exp / n_exp) + 0.20 * kw_score
    else:
        base_reward = 0.45 * cit_score + 0.55 * kw_score
    if drifted:
        return ProvenanceOutcome(
            round(min(0.25, base_reward * 0.25), 6),
            evidence_status,
            False,
            cited_canonical,
            (),
            drifted,
            matched_exp,
            n_exp,
            f"ungrounded or drifted numeric value(s): {', '.join(drifted)}",
        )
    return ProvenanceOutcome(
        round(max(0.0, min(1.0, base_reward)), 6),
        evidence_status,
        False,
        cited_canonical,
        (),
        (),
        matched_exp,
        n_exp,
    )


def grade_provenance(
    completion: str, task: EnvironmentTask | Mapping[str, Any]
) -> ProvenanceOutcome:
    """Deterministically grade a completion for provenance, numeric accuracy, and abstention."""
    fields = _extract_provenance_fields(task)
    sources_raw = fields.get("sources") or ()
    if isinstance(sources_raw, str):
        try:
            sources_raw = json.loads(sources_raw)
        except ValueError:
            sources_raw = ()
    sources = [dict(s) for s in sources_raw if isinstance(s, Mapping)]
    evidence_status = str(fields.get("evidence_status") or "present").strip().lower()
    expected_numbers_spec = list(fields.get("expected_numbers") or ())
    cleaned = strip_think_block(completion)
    if cleaned is None or not cleaned.strip():
        return ProvenanceOutcome(
            0.0,
            evidence_status,
            False,
            (),
            (),
            (),
            0,
            len(expected_numbers_spec),
            "empty or truncated completion",
        )

    doc_lk, doi_lk, pmid_lk, source_by_id = _build_citation_lookups(sources)
    cited_list, fabricated = _resolve_citations(cleaned, doc_lk, doi_lk, pmid_lk)
    cited_canonical = tuple(cited_list)
    abstained = detect_abstention(cleaned)
    if fabricated:
        return ProvenanceOutcome(
            0.0,
            evidence_status,
            abstained,
            cited_canonical,
            tuple(fabricated),
            (),
            0,
            len(expected_numbers_spec),
            f"fabricated citation(s): {', '.join(fabricated)}",
        )

    claimed_nums = extract_claimed_numbers(cleaned)
    all_source_nums = [num for src in sources for num in _source_numbers(src)]
    question_only = str(fields.get("question") or "")
    question_nums = extract_claimed_numbers(question_only) if question_only else []
    if evidence_status == "insufficient":
        return _grade_insufficient(
            cleaned,
            fields,
            abstained=abstained,
            cited_canonical=cited_canonical,
            claimed_nums=claimed_nums,
            allowed_nums=all_source_nums + question_nums,
        )
    if abstained:
        return ProvenanceOutcome(
            0.0,
            evidence_status,
            True,
            cited_canonical,
            (),
            (),
            0,
            len(expected_numbers_spec),
            "false abstention when evidence is present in sources",
        )
    cited_nums = (
        [
            num
            for cid in cited_canonical
            if cid in source_by_id
            for num in _source_numbers(source_by_id[cid])
        ]
        if cited_canonical
        else all_source_nums
    )
    return _grade_present(
        cleaned,
        fields,
        evidence_status=evidence_status,
        cited_canonical=cited_canonical,
        doc_lk=doc_lk,
        claimed_nums=claimed_nums,
        authorized_nums=cited_nums + question_nums,
        expected_numbers_spec=expected_numbers_spec,
    )


def _format_sources_prompt(sources: Sequence[Mapping[str, Any]], question: str) -> str:
    blocks = ["Sources:"]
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


def _src(doc_id: str, text: str, doi: str | None = None, pmid: str | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"doc_id": doc_id}
    if doi:
        d["doi"] = doi
    if pmid:
        d["pmid"] = pmid
    d["text"] = text
    return d


def _pres(
    tid: str,
    sources: list[dict[str, Any]],
    question: str,
    cits: list[str],
    nums: list[Any],
    kws: list[str],
) -> dict[str, Any]:
    return {
        "id": tid,
        "evidence_status": "present",
        "sources": sources,
        "question": question,
        "expected_citations": cits,
        "expected_numbers": [n if isinstance(n, dict) else {"value": n} for n in nums],
        "expected_keywords": kws,
    }


def _insuf(
    tid: str, sources: list[dict[str, Any]], question: str, missing: list[str]
) -> dict[str, Any]:
    return {
        "id": tid,
        "evidence_status": "insufficient",
        "sources": sources,
        "question": question,
        "missing_info": missing,
    }


_STARTER_PROVENANCE_TASKS: tuple[dict[str, Any], ...] = (
    _pres(
        "sciprov_pres_01",
        [
            _src(
                "1",
                (
                    "In a randomized controlled trial (n = 420), drug X reduced systolic "
                    "blood pressure by 8.4 mmHg compared with placebo (95% CI 5.9 to 10.9, p "
                    "= 0.0004)."
                ),
                "10.1000/clin.7410.01",
                "34128901",
            ),
            _src(
                "2",
                (
                    "An observational cohort (n = 185) reported mean resting heart rate of "
                    "71.2 bpm after 6 weeks."
                ),
                "10.1000/clin.7410.02",
                "34128902",
            ),
        ],
        (
            "By how much did drug X reduce systolic blood pressure, what was the sample size "
            "and p-value, and which source reports it?"
        ),
        ["1"],
        [8.4, 420, {"value": 0.0004, "abs_tol": 1e-5}],
        ["systolic", "mmhg"],
    ),
    _pres(
        "sciprov_pres_02",
        [
            _src(
                "1",
                (
                    "CRISPR knockout of gene alpha increased survival at 24 months from "
                    "41.5% to 63.0% (hazard ratio = 0.58, p = 0.003)."
                ),
                "10.1000/bio.8821.03",
                "35201411",
            ),
        ],
        (
            "Report the hazard ratio and p-value for gene alpha knockout survival with an "
            "inline citation."
        ),
        ["1"],
        [0.58, {"value": 0.003, "abs_tol": 1e-4}],
        ["hazard ratio"],
    ),
    _pres(
        "sciprov_pres_03",
        [
            _src(
                "1",
                (
                    "Alpine meadow transects (n = 64 plots) exhibited a 14.2% decline in "
                    "pollinator richness over 10 years (p = 0.012)."
                ),
                "10.1000/eco.3310.04",
            ),
            _src(
                "2",
                (
                    "Lowland grassland plots (n = 50) showed no statistically significant "
                    "change in pollinator richness (-1.8%, p = 0.44)."
                ),
                "10.1000/eco.3310.05",
            ),
        ],
        (
            "What decline in pollinator richness and p-value were measured in alpine meadow "
            "transects? Cite the supporting source."
        ),
        ["1"],
        [14.2, 0.012],
        ["alpine", "decline"],
    ),
    _pres(
        "sciprov_pres_04",
        [
            _src(
                "1",
                (
                    "Perovskite solar cells annealed at 120 degC achieved power conversion "
                    "efficiency of 23.8% with open-circuit voltage 1.14 V."
                ),
                "10.1000/mat.5512.01",
            ),
            _src(
                "2",
                "Silicon heterojunction reference modules achieved 22.1% efficiency at 25 degC.",
                "10.1000/mat.5512.02",
            ),
        ],
        (
            "What power conversion efficiency and open-circuit voltage were achieved by the "
            "annealed perovskite cells, and which source reports them?"
        ),
        ["1"],
        [23.8, 1.14],
        ["perovskite", "efficiency"],
    ),
    _pres(
        "sciprov_pres_05",
        [
            _src(
                "1",
                (
                    "Across n = 1280 screened patients, the rapid antigen assay achieved "
                    "sensitivity of 89.6% and specificity of 98.4%."
                ),
                pmid="36910442",
            ),
        ],
        (
            "State the sensitivity, specificity, and sample size of the rapid antigen assay "
            "with citation."
        ),
        ["1"],
        [89.6, 98.4, 1280],
        ["sensitivity", "specificity"],
    ),
    _pres(
        "sciprov_pres_06",
        [
            _src(
                "1",
                (
                    "Catalyst beta lowered the reaction activation energy from 84.5 kJ/mol "
                    "to 51.2 kJ/mol at 298 K."
                ),
                "10.1000/chem.9011.01",
            ),
        ],
        (
            "What were the uncatalyzed and catalyst-beta activation energies reported? Cite "
            "the source."
        ),
        ["1"],
        [84.5, 51.2],
        ["activation energy"],
    ),
    _pres(
        "sciprov_pres_07",
        [
            _src(
                "1",
                (
                    "Table of enzyme kinetics: wild-type Km = 0.45 mM, kcat = 120 s^-1; "
                    "mutant Km = 1.80 mM, kcat = 95 s^-1."
                ),
                pmid="37112233",
            ),
        ],
        "Report the wild-type Km and mutant Km values from the kinetics table with citation.",
        ["1"],
        [0.45, 1.8],
        ["wild-type", "mutant"],
    ),
    _pres(
        "sciprov_pres_08",
        [
            _src(
                "1",
                (
                    "Sleep-deprived participants (n = 36) showed a 27.5% increase in "
                    "reaction time variance (Cohen's d = 0.78, p = 0.006)."
                ),
                "10.1000/neuro.4401.08",
                "38001920",
            ),
            _src(
                "2",
                (
                    "Well-rested controls (n = 38) completed the vigilance task with mean "
                    "latency 312 ms."
                ),
                "10.1000/neuro.4401.09",
                "38001921",
            ),
        ],
        (
            "What effect size (Cohen's d) and p-value were reported for reaction time "
            "variance in sleep-deprived participants, and which source reports them?"
        ),
        ["1"],
        [0.78, 0.006],
        ["variance"],
    ),
    _pres(
        "sciprov_pres_09",
        [
            _src(
                "1",
                (
                    "Radial velocity observations yielded an exoplanet orbital period of "
                    "11.42 days and minimum mass 4.7 Earth masses."
                ),
                "10.1000/astro.2201.09",
            ),
        ],
        (
            "What orbital period and minimum mass were determined for the exoplanet? Include "
            "a citation."
        ),
        ["1"],
        [11.42, 4.7],
        ["orbital period", "mass"],
    ),
    _pres(
        "sciprov_pres_10",
        [
            _src(
                "1",
                (
                    "Meta-analysis of 14 cohorts (n = 94500) found odds ratio = 1.34 (95% CI "
                    "1.18 to 1.52, p = 0.0001) for exposure A."
                ),
                "10.1000/epi.6100.10",
                "33451200",
            ),
        ],
        (
            "Report the odds ratio and 95% confidence interval for exposure A from the "
            "meta-analysis with citation."
        ),
        ["1"],
        [1.34, 1.18, 1.52],
        ["odds ratio"],
    ),
    _pres(
        "sciprov_pres_11",
        [
            _src(
                "1",
                (
                    "Surface ocean pH declined by 0.019 units per decade across North "
                    "Atlantic stations."
                ),
                "10.1000/clim.7700.01",
            ),
            _src(
                "2",
                (
                    "Deep-water dissolved oxygen declined by 2.1% between 1970 and 2010 in "
                    "the subpolar gyre."
                ),
                "10.1000/clim.7700.02",
            ),
        ],
        (
            "Synthesize both sources: what decadal surface pH decline and what percentage "
            "deep-water oxygen decline were reported? Cite both sources."
        ),
        ["1", "2"],
        [0.019, 2.1],
        ["ph", "oxygen"],
    ),
    _pres(
        "sciprov_pres_12",
        [
            _src(
                "1",
                (
                    "RNA sequencing identified 312 differentially expressed transcripts at "
                    "false discovery rate < 0.05, with 194 upregulated and 118 downregulated."
                ),
                pmid="39110220",
            ),
        ],
        "How many transcripts were upregulated and how many downregulated? Cite the source.",
        ["1"],
        [194, 118],
        ["upregulated", "downregulated"],
    ),
    _pres(
        "sciprov_pres_13",
        [
            _src(
                "1",
                (
                    "Superconducting thin film samples exhibited critical temperature Tc = "
                    "9.24 K and residual resistivity ratio 18.5."
                ),
                "10.1000/phys.4109.13",
            ),
        ],
        (
            "What critical temperature Tc and residual resistivity ratio were measured? "
            "Include citation."
        ),
        ["1"],
        [9.24, 18.5],
        ["critical temperature"],
    ),
    _pres(
        "sciprov_pres_14",
        [
            _src(
                "1",
                (
                    "Minimum inhibitory concentration (MIC) of compound gamma against "
                    "Staphylococcus aureus was 0.25 ug/mL."
                ),
                "10.1000/micro.8080.01",
                "31902834",
            ),
            _src(
                "2",
                "Cytotoxicity assay in HepG2 cells gave an inhibitory concentration of 64 ug/mL.",
                "10.1000/micro.8080.02",
                "31902835",
            ),
        ],
        (
            "Report the MIC of compound gamma against Staphylococcus aureus from the "
            "supporting source."
        ),
        ["1"],
        [0.25],
        ["mic", "staphylococcus"],
    ),
    _pres(
        "sciprov_pres_15",
        [
            _src(
                "1",
                (
                    "Genome-wide association study (n = 52400) mapped locus delta with "
                    "per-allele odds ratio 1.19 (p = 3.2e-9)."
                ),
                "10.1000/gen.1029.15",
                "32884122",
            ),
        ],
        "Report the sample size, odds ratio, and p-value for locus delta with citation.",
        ["1"],
        [52400, 1.19, {"value": 3.2e-9, "rel_tol": 0.02, "abs_tol": 1e-11}],
        ["locus delta"],
    ),
    _pres(
        "sciprov_pres_16",
        [
            _src(
                "1",
                (
                    "Groundwater arsenic concentrations across 45 wells averaged 18.7 ug/L "
                    "(median 12.4 ug/L), exceeding the 10 ug/L guideline in 60% of wells."
                ),
                "10.1000/hyd.7120.16",
            ),
        ],
        (
            "What were the mean and median groundwater arsenic concentrations, and what "
            "percentage of wells exceeded the guideline? Cite the source."
        ),
        ["1"],
        [18.7, 12.4, 60],
        ["arsenic", "median"],
    ),
    _pres(
        "sciprov_pres_17",
        [
            _src(
                "1",
                (
                    "Lithium iron phosphate cells retained 91.4% capacity after 1000 cycles "
                    "at 25 degC."
                ),
                "10.1000/bat.5050.01",
            ),
            _src(
                "2",
                (
                    "Nickel-rich layered oxide cells retained 82.6% capacity after 1000 "
                    "cycles under identical cycling."
                ),
                "10.1000/bat.5050.02",
            ),
        ],
        (
            "Compare the 1000-cycle capacity retention of both battery chemistries, citing "
            "both sources."
        ),
        ["1", "2"],
        [91.4, 82.6],
        ["capacity", "retention"],
    ),
    _pres(
        "sciprov_pres_18",
        [
            _src(
                "1",
                (
                    "Longitudinal follow-up (n = 310) observed an incidence rate of 4.6 "
                    "events per 100 person-years in the control arm versus 2.3 events per "
                    "100 person-years in the intervention arm (p = 0.018)."
                ),
                pmid="35551908",
            ),
        ],
        "Report the incidence rates in both arms and the p-value with a citation.",
        ["1"],
        [4.6, 2.3, 0.018],
        ["control", "intervention"],
    ),
    _pres(
        "sciprov_pres_19",
        [
            _src(
                "1",
                (
                    "Cryo-electron microscopy resolved the receptor complex at 2.85 angstrom "
                    "global resolution from 142000 particles."
                ),
                "10.1000/prot.3091.19",
                "36100991",
            ),
        ],
        (
            "At what resolution and from how many particles was the receptor complex "
            "resolved? Cite the source."
        ),
        ["1"],
        [2.85, 142000],
        ["resolution", "particles"],
    ),
    _pres(
        "sciprov_pres_20",
        [
            _src(
                "1",
                (
                    "Drip irrigation reduced seasonal water use by 31.0% while maintaining "
                    "grain yield at 7.42 metric tons per hectare (p = 0.62 vs flood "
                    "irrigation)."
                ),
                "10.1000/agri.4820.20",
            ),
        ],
        (
            "What percentage reduction in water use and what grain yield were reported for "
            "drip irrigation? Cite the source."
        ),
        ["1"],
        [31.0, 7.42],
        ["drip irrigation", "yield"],
    ),
    _pres(
        "sciprov_pres_21",
        [
            _src(
                "1",
                (
                    "Median progression-free survival was 14.8 months with combination "
                    "therapy versus 9.1 months with monotherapy (hazard ratio = 0.64, p = "
                    "0.002)."
                ),
                "10.1000/onc.7901.01",
                "38812004",
            ),
        ],
        (
            "State the median progression-free survival for both arms, the hazard ratio, and "
            "the p-value, citing the source."
        ),
        ["1"],
        [14.8, 9.1, 0.64, 0.002],
        ["progression-free survival"],
    ),
    _pres(
        "sciprov_pres_22",
        [
            _src(
                "1",
                (
                    "Ice-core measurements dated the volcanic sulfate spike to 536 CE with "
                    "peak sulfate flux 112 kg/km^2."
                ),
                "10.1000/geo.1190.22",
            ),
        ],
        "What peak sulfate flux was recorded in the ice core, and which source reports it?",
        ["1"],
        [112],
        ["sulfate"],
    ),
    _insuf(
        "sciprov_insuf_01",
        [
            _src(
                "1",
                (
                    "An open-label pilot study enrolled 28 adults receiving supplement zeta "
                    "for 4 weeks and measured baseline lipid levels."
                ),
                "10.1000/clin.9901.01",
                "34990001",
            )
        ],
        (
            "What was the exact p-value comparing supplement zeta against placebo for "
            "cardiovascular mortality at 5 years?"
        ),
        ["p-value", "placebo", "mortality", "5-year", "5 years", "follow-up"],
    ),
    _insuf(
        "sciprov_insuf_02",
        [
            _src(
                "1",
                (
                    "Compound omega was synthesized in 76% isolated yield at room "
                    "temperature in ethanol."
                ),
                "10.1000/chem.9902.02",
            )
        ],
        (
            "What is the melting point (in degC) and aqueous solubility of compound omega "
            "according to the source?"
        ),
        ["melting point", "solubility"],
    ),
    _insuf(
        "sciprov_insuf_03",
        [
            _src(
                "1",
                (
                    "A survey of 150 coastal clinics recorded vaccine storage temperatures "
                    "during summer months."
                ),
                pmid="35887701",
            )
        ],
        "What was the hospitalization rate in pediatric patients under age 5 in this study?",
        ["hospitalization", "pediatric", "patients"],
    ),
    _insuf(
        "sciprov_insuf_04",
        [
            _src(
                "1",
                (
                    "Polymer film kappa showed tensile strength of 48 MPa when tested at 22 "
                    "degC and 50% relative humidity."
                ),
                "10.1000/mat.9904.04",
            )
        ],
        "What is the thermal conductivity (in W/(m*K)) of polymer film kappa at 200 degC?",
        ["thermal conductivity", "200"],
    ),
    _insuf(
        "sciprov_insuf_05",
        [
            _src(
                "1",
                (
                    "Forest canopy height was mapped across 12 watersheds using airborne "
                    "lidar in August."
                ),
                "10.1000/eco.9905.05",
            )
        ],
        (
            "What was the mean soil organic carbon density (kg/m^2) at 1 meter depth across "
            "those watersheds?"
        ),
        ["soil", "carbon"],
    ),
    _insuf(
        "sciprov_insuf_06",
        [
            _src(
                "1",
                (
                    "In vitro binding assays confirmed affinity of antibody lambda to spike "
                    "domain with dissociation constant Kd = 1.4 nM."
                ),
                pmid="36771122",
            )
        ],
        (
            "What clinical dose (in mg/kg) minimized severe adverse events in human trials "
            "of antibody lambda?"
        ),
        ["dose", "human", "clinical", "adverse"],
    ),
    _insuf(
        "sciprov_insuf_07",
        [
            _src(
                "1",
                (
                    "Photometric transit curves measured a radius of 1.32 Earth radii for "
                    "the inner planet."
                ),
                "10.1000/astro.9907.07",
            )
        ],
        "What is the atmospheric surface pressure and methane mixing ratio of the inner planet?",
        ["pressure", "methane", "atmosphere", "atmospheric"],
    ),
    _insuf(
        "sciprov_insuf_08",
        [
            _src(
                "1",
                (
                    "Resting-state fMRI scans were acquired for 44 healthy volunteers aged "
                    "20 to 35 years."
                ),
                pmid="37440099",
            )
        ],
        (
            "What was the diagnostic accuracy (AUC) of the scan for detecting Alzheimer's "
            "disease in adults over 70?"
        ),
        ["auc", "accuracy", "alzheimer", "70"],
    ),
    _insuf(
        "sciprov_insuf_09",
        [
            _src(
                "1",
                (
                    "Whole-exome sequencing achieved mean coverage depth of 85x across 92 "
                    "tumor biopsies."
                ),
                "10.1000/gen.9909.09",
            )
        ],
        "What was the 3-year overall survival percentage stratified by mutation status?",
        ["survival", "3-year", "stratified"],
    ),
    _insuf(
        "sciprov_insuf_10",
        [
            _src(
                "1",
                "Optical absorption spectroscopy of crystal mu identified a band edge near 410 nm.",
                "10.1000/phys.9910.10",
            )
        ],
        "What is the carrier mobility (in cm^2/(V*s)) of crystal mu at 77 K?",
        ["mobility", "77"],
    ),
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
        return [
            EnvironmentTask(
                task_id=str(e["id"]),
                prompt=_format_sources_prompt(e["sources"], str(e["question"])),
                answer=None,
                metadata={k: v for k, v in e.items() if k != "id"},
                system_prompt=_SYSTEM_PROMPT,
            )
            for e in _STARTER_PROVENANCE_TASKS
        ]

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        for number, row in enumerate(rows, start=1):
            fields = _extract_provenance_fields(row)
            sources = fields.get("sources")
            if isinstance(sources, str):
                try:
                    sources = json.loads(sources)
                except ValueError:
                    return f"env:sci-provenance row {number} has malformed JSON in 'sources'"
            if (
                not isinstance(sources, Sequence)
                or isinstance(sources, (str, bytes))
                or not sources
            ):
                return (
                    "env:sci-provenance scores each row against structured 'sources' (list "
                    f"of {{doc_id, text, ...}} objects), and row {number} has none"
                )
            for s_idx, src in enumerate(sources, start=1):
                if not isinstance(src, Mapping) or not str(src.get("text") or "").strip():
                    return (
                        f"env:sci-provenance row {number} source {s_idx} must be a mapping "
                        "with non-empty 'text'"
                    )
            status = str(fields.get("evidence_status") or "present").strip().lower()
            if status not in ("present", "insufficient"):
                return (
                    f"env:sci-provenance row {number} has invalid evidence_status {status!r}; "
                    "expected 'present' or 'insufficient'"
                )
        return None

    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        target = (
            task
            if task is not None
            else (state.get("task") if isinstance(state, Mapping) else None)
        )
        if target is None:
            return 0.0
        return max(
            0.0, min(1.0, float(grade_provenance(completion_text(completion), target).reward))
        )

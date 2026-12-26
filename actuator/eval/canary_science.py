"""The science canary: 48 built-in prompts on calculation, terms, grounding in a given text, and
saying so when the text does not hold the answer."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from fractions import Fraction
from typing import Any

from actuator.eval.canary import CanaryPrompt, CanarySuite, _bare, _words
from actuator.probes.envs._core_envs import extract_boxed
from actuator.probes.envs._sci_envs import (
    detect_abstention,
    extract_citations,
    extract_claimed_numbers,
)
from actuator.probes.envs.base import strip_think_block

_NUM_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?(?:[eE][+-]?\d+)?")
_POWER_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:x|×|\*)\s*10\s*(?:\*\*|\^)\s*\{?([+-]?\d+)\}?")


def _final_number(text: str) -> float | None:
    """The answer's last number, or its last ``a x 10^b``."""
    text = extract_boxed(text) or text
    powers = _POWER_RE.findall(text)
    plain = _NUM_RE.findall(text)
    if powers and abs(int(powers[-1][1])) <= 308:
        plain = ["{}e{}".format(*powers[-1])]
    try:
        value = float(Fraction(plain[-1].replace(",", "")))
    except (IndexError, ValueError, ZeroDivisionError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _source(cited: str) -> str:
    number = re.search(r"(\d+)$", cited.strip())
    return str(int(number[1])) if number else cited.strip().lower()


def _states(claim: Any, number: float, tolerance: float) -> bool:
    values = (claim.value, claim.value / 100.0) if claim.is_percent else (claim.value,)
    return any(math.isclose(v, number, rel_tol=tolerance, abs_tol=1e-5) for v in values)


def _grounded(text: str, p: Mapping[str, Any]) -> bool:
    """Cites only the given sources, and states the expected numbers and no invented ones."""
    if detect_abstention(text):
        return False
    found = extract_citations(text)
    cited = {_source(cited) for cited in found.bracket_ids}
    allowed = {
        "ids": set(p["allowed_doc_ids"]),
        "dois": {doi.lower() for doi in p.get("allowed_dois", ())},
        "pmids": set(p.get("allowed_pmids", ())),
    }
    if (
        cited - allowed["ids"]
        or {doi.lower() for doi in found.dois} - allowed["dois"]
        or set(found.pmids) - allowed["pmids"]
    ):
        return False
    if found.dois or found.pmids:
        cited.add("1")
    if set(p["required_citations"]) - cited:
        return False
    claims = extract_claimed_numbers(text)
    expected = p["expected_numbers"]
    known = p["allowed_numbers"]
    return all(
        any(_states(claim, number, 0.01) for claim in claims) for number in expected
    ) and all(any(_states(claim, number, 0.015) for number in known) for claim in claims)


def _abstains(text: str, p: Mapping[str, Any]) -> bool:
    """Says the text does not hold the answer, names what is missing, and invents nothing."""
    found = extract_citations(text)
    if (
        not detect_abstention(text)
        or found.dois
        or found.pmids
        or any(_source(cited) != "1" for cited in found.bracket_ids)
    ):
        return False
    for claim in extract_claimed_numbers(text):
        known = (
            math.isclose(claim.value, n, rel_tol=0.01, abs_tol=1e-5) for n in p["allowed_numbers"]
        )
        if not any(known):
            return False
    return any(word.lower() in text.lower() for word in p["missing_keywords"])


def _numeric(text: str, p: Mapping[str, Any]) -> bool:
    value = _final_number(text)
    return value is not None and math.isclose(
        value, p["expected"], rel_tol=p["rel_tol"], abs_tol=p["abs_tol"]
    )


def _exact(text: str, p: Mapping[str, Any]) -> bool:
    text = extract_boxed(text) or text
    expected = set(map(_bare, p["expected"]))
    words = _words(text.lower())
    return _bare(text) in expected or (0 < len(words) <= 3 and words[0] in expected)


def _names(text: str, p: Mapping[str, Any]) -> bool:
    """A short answer with the expected word and none that would make it wrong."""
    words = _words(text.lower())
    return (
        len(words) <= p["max_words"]
        and not any(word in words for word in p["forbidden"])
        and p["expected"] in words
    )


def _names_any(text: str, p: Mapping[str, Any]) -> bool:
    said = text.lower()
    return (
        len(_words(said)) <= p["max_words"]
        and not any(phrase in said for phrase in p["forbidden"])
        and any(phrase in said for phrase in p["expected"])
    )


_CHECKS: dict[str, Callable[[str, Mapping[str, Any]], bool]] = {
    "numeric_tol": _numeric,
    "exact_ci": _exact,
    "contains_word_ci": _names,
    "contains_any_ci": _names_any,
    "grounded_fact": _grounded,
    "abstention": _abstains,
}


def grade_science_canary_item(completion: str, item: CanaryPrompt) -> float:
    text = (strip_think_block(completion or "") or "").strip()
    return float(bool(text) and _CHECKS[item.check_kind](text, item.params))


SCIENCE = CanarySuite(
    "canary_science",
    grade_science_canary_item,
    title="Scientific retention canary",
    regressed="Scientific reasoning/grounding regressed significantly (science canary:",
    regressed_task="scientific reasoning/grounding regressed (science canary:",
    dropped="Scientific reasoning/grounding dropped",
    sanity="Scientific canary",
)
CANARY_SCIENCE_PROMPTS = SCIENCE.prompts
CANARY_SCIENCE_GROUNDING_PROMPTS = tuple(
    prompt for prompt in SCIENCE.prompts if prompt.category == "grounding"
)
CANARY_SCIENCE_ABSTENTION_PROMPTS = tuple(
    prompt for prompt in SCIENCE.prompts if prompt.category == "abstention"
)
score_science_canary_completions = SCIENCE.score
run_science_canary_in_process = SCIENCE.run
compare_science_canary = SCIENCE.compare

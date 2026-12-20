"""Built-in deterministic stdlib-only RLVR reward verifiers (``verifier:<name>``)."""

from __future__ import annotations

from collections.abc import Callable

from actuator.errors import ActuatorRefusal
from actuator.probes.verifiers.answer_judge import (
    AnswerEquivalenceJudge,
    connect_answer_judge,
    parse_equivalence_verdict,
    validate_judge_against_policy,
)
from actuator.probes.verifiers.long_context_rlvr import (
    ABSTENTION_CANONICAL,
    AnswerGrade,
    AnswerJudge,
    ChunkCitationScore,
    CombinedReward,
    CompetenceAbstentionReward,
    GroupItemReward,
    GroupRewardResult,
    extract_chunk_citations,
    grade_long_context_answer,
    is_clean_abstention,
    long_context_rlvr_reward_fn,
    resolve_grading_mode,
    score_chunk_citations,
    score_group_with_competence_abstention,
    score_long_context_response,
    validate_long_context_metadata,
)
from actuator.probes.verifiers.multidoc import (
    UNANSWERABLE_CANONICAL,
    NumericMention,
    extract_committed_answer,
    multidoc_reward_fn,
    score_multidoc_response,
    validate_multidoc_metadata,
)

__all__ = [
    "ABSTENTION_CANONICAL",
    "BUILTIN_VERIFIER_NAMES",
    "UNANSWERABLE_CANONICAL",
    "AnswerEquivalenceJudge",
    "AnswerGrade",
    "AnswerJudge",
    "ChunkCitationScore",
    "CombinedReward",
    "CompetenceAbstentionReward",
    "GroupItemReward",
    "GroupRewardResult",
    "NumericMention",
    "connect_answer_judge",
    "extract_chunk_citations",
    "extract_committed_answer",
    "grade_long_context_answer",
    "is_clean_abstention",
    "load_verifier",
    "long_context_rlvr_reward_fn",
    "multidoc_reward_fn",
    "parse_equivalence_verdict",
    "resolve_grading_mode",
    "score_chunk_citations",
    "score_group_with_competence_abstention",
    "score_long_context_response",
    "score_multidoc_response",
    "validate_judge_against_policy",
    "validate_long_context_metadata",
    "validate_multidoc_metadata",
]

_REGISTRY: dict[str, tuple[Callable[..., list[float]], str]] = {
    "multidoc": (
        multidoc_reward_fn,
        "Deterministic multi-document RLVR verifier (exact, numeric, set_diff, choice, policy, unanswerable, text).",
    ),
    "long_context_rlvr": (
        long_context_rlvr_reward_fn,
        "Long-context RLVR verifier with hybrid max(r_rule, r_judge) QA grading, chunk citation F1, and competence-anchored abstention.",
    ),
    "long_context": (
        long_context_rlvr_reward_fn,
        "Alias for verifier:long_context_rlvr.",
    ),
}

BUILTIN_VERIFIER_NAMES: tuple[str, ...] = tuple(_REGISTRY)


def load_verifier(spec: str) -> Callable[..., list[float]]:
    """Resolve a built-in verifier reward callable by ``verifier:<name>`` or bare ``<name>``."""
    raw = (spec or "").strip()
    name = raw.removeprefix("verifier:").strip().lower() if raw.startswith("verifier:") else raw.lower()
    entry = _REGISTRY.get(name)
    if entry is None:
        known = ", ".join(f"verifier:{n}" for n in BUILTIN_VERIFIER_NAMES)
        raise ActuatorRefusal(
            f"Unknown built-in verifier {spec!r}. Available verifiers: {known}."
        )
    return entry[0]

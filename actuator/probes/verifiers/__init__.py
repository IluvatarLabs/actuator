"""Built-in stdlib-only RLVR reward verifiers and answer-equivalence judge."""

from __future__ import annotations

from collections.abc import Callable

from actuator.errors import ActuatorRefusal
from actuator.probes.verifiers.answer_judge import (
    AnswerEquivalenceJudge,
    AnswerJudge,
    connect_answer_judge,
    parse_equivalence_verdict,
    validate_judge_against_policy,
)

__all__ = [
    "BUILTIN_VERIFIER_NAMES",
    "AnswerEquivalenceJudge",
    "AnswerJudge",
    "connect_answer_judge",
    "load_verifier",
    "parse_equivalence_verdict",
    "validate_judge_against_policy",
]

_REGISTRY: dict[str, tuple[Callable[..., list[float]], str]] = {}

BUILTIN_VERIFIER_NAMES: tuple[str, ...] = tuple(_REGISTRY)


def load_verifier(spec: str) -> Callable[..., list[float]]:
    """Resolve a built-in verifier reward callable by ``verifier:<name>`` or bare ``<name>``."""
    raw = (spec or "").strip()
    name = (
        raw.removeprefix("verifier:").strip().lower()
        if raw.startswith("verifier:")
        else raw.lower()
    )
    entry = _REGISTRY.get(name)
    if entry is None:
        known = ", ".join(f"verifier:{n}" for n in BUILTIN_VERIFIER_NAMES) or "none"
        raise ActuatorRefusal(f"Unknown built-in verifier {spec!r}. Available verifiers: {known}.")
    return entry[0]

"""Built-in deterministic stdlib-only RLVR reward verifiers (``verifier:<name>``)."""

from __future__ import annotations

from collections.abc import Callable

from actuator.errors import ActuatorRefusal
from actuator.probes.verifiers.multidoc import (
    UNANSWERABLE_CANONICAL,
    NumericMention,
    extract_committed_answer,
    multidoc_reward_fn,
    score_multidoc_response,
    validate_multidoc_metadata,
)

__all__ = [
    "BUILTIN_VERIFIER_NAMES",
    "UNANSWERABLE_CANONICAL",
    "NumericMention",
    "extract_committed_answer",
    "list_verifiers",
    "load_verifier",
    "multidoc_reward_fn",
    "score_multidoc_response",
    "validate_multidoc_metadata",
]

_REGISTRY: dict[str, tuple[Callable[..., list[float]], str]] = {
    "multidoc": (
        multidoc_reward_fn,
        "Deterministic multi-document RLVR verifier (exact, numeric, set_diff, choice, policy, unanswerable).",
    ),
}

BUILTIN_VERIFIER_NAMES: tuple[str, ...] = tuple(_REGISTRY)


def list_verifiers() -> list[dict[str, str]]:
    """Return metadata for every registered built-in deterministic verifier."""
    return [
        {"name": name, "spec": f"verifier:{name}", "description": desc}
        for name, (_fn, desc) in _REGISTRY.items()
    ]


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

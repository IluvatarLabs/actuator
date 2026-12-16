"""Modular frozen-backbone specialist workflows (``decision`` and ``router``).

Provides zero-torch top-level entry points, dependency refusal hooks, bundle integrity
verification, and runtime handles (:class:`DecisionHandle`, :class:`RouterHandle`).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.adapters.specialist.policy import (
    BUNDLE_MANIFEST_FILENAME,
    BUNDLE_MANIFEST_SCHEMA,
    MIN_ROUTER_COMPLETE_GROUPS,
    ContractMismatch,
    IntegrityError,
    RouterPolicy,
    SpecialistError,
    evaluate_router_ship_gate,
    verify_bundle_manifest,
)
from actuator.adapters.specialist.runtime import (
    Answers,
    ChoiceAnswer,
    DecisionHandle,
    DecisionResult,
    RouterHandle,
    RouterSelection,
    ScoreAnswer,
    YesNoAnswer,
    normalize_router_request,
    open_decision,
    open_router,
)
from actuator.errors import ActuatorRefusal, install_command


@dataclass(frozen=True)
class SpecialistRunResult:
    """Structured result emitted by :func:`run_specialist_recipe`."""

    kind: str  # "decision" | "router"
    output_dir: Path
    bundle_dir: Path
    bundle_manifest_sha256: str
    artifact_kind: str  # "decision_bundle" | "router_bundle"
    steps_completed: int
    train_loss: float | None
    elapsed_seconds: float
    baseline_heldout: Any = None
    trained_heldout: Any = None
    eval_report: dict[str, Any] = field(default_factory=dict)
    training_summary: dict[str, Any] = field(default_factory=dict)
    ship_gate_summary: dict[str, Any] | None = None


def refuse_unavailable_specialist(recipe: Any) -> None:
    """Refuse pre-spend when PyTorch, Transformers, or Safetensors are missing."""
    kind = str(getattr(getattr(recipe, "transform", None), "kind", "specialist"))
    missing = [
        pkg
        for pkg in ("torch", "transformers", "safetensors")
        if importlib.util.find_spec(pkg) is None
    ]
    if missing:
        raise ActuatorRefusal(
            f"transform.kind: {kind} requires {', '.join(missing)} to extract frozen backbone "
            f"features and train specialist heads ({install_command('trl')}). Nothing was run.",
            code="specialist_deps_missing",
            facts={"kind": kind, "missing": missing},
        )


def run_specialist_recipe(
    recipe: Any,
    *,
    rows: Sequence[Mapping[str, Any]],
    run_dir: Path,
    output_dir: Path,
    eval_mode: str = "fast",
    verbose: bool = False,
) -> SpecialistRunResult:
    """Dispatch a ``decision`` or ``router`` specialist training run lazily."""
    kind = str(recipe.transform.kind)
    if kind == "decision":
        from actuator.adapters.specialist.decision import run_decision_recipe

        return run_decision_recipe(
            recipe,
            rows=rows,
            run_dir=run_dir,
            output_dir=output_dir,
            eval_mode=eval_mode,
            verbose=verbose,
        )
    if kind == "router":
        from actuator.adapters.specialist.router import run_router_recipe

        return run_router_recipe(
            recipe,
            rows=rows,
            run_dir=run_dir,
            output_dir=output_dir,
            eval_mode=eval_mode,
            verbose=verbose,
        )
    raise ActuatorRefusal(f"Unsupported specialist transform.kind: {kind!r}.")


__all__ = [
    "BUNDLE_MANIFEST_FILENAME",
    "BUNDLE_MANIFEST_SCHEMA",
    "MIN_ROUTER_COMPLETE_GROUPS",
    "Answers",
    "ChoiceAnswer",
    "ContractMismatch",
    "DecisionHandle",
    "DecisionResult",
    "IntegrityError",
    "RouterHandle",
    "RouterPolicy",
    "RouterSelection",
    "ScoreAnswer",
    "SpecialistError",
    "SpecialistRunResult",
    "YesNoAnswer",
    "evaluate_router_ship_gate",
    "normalize_router_request",
    "open_decision",
    "open_router",
    "refuse_unavailable_specialist",
    "run_specialist_recipe",
    "verify_bundle_manifest",
]

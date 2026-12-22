"""Modular frozen-backbone specialist workflows (``decision``, ``router``, ``cartridge``, ``reward_head``).

Provides zero-torch top-level entry points, dependency refusal hooks, bundle integrity
verification, and runtime handles (:class:`DecisionHandle`, :class:`RouterHandle`,
:class:`CartridgePrefix`, :class:`RewardHandle`).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.adapters.specialist.cartridge import (
    CARTRIDGE_ARTIFACT_KIND,
    CARTRIDGE_INSERT_POSITIONS,
    CARTRIDGE_KIND,
    CARTRIDGE_MODES,
    CARTRIDGE_SUPPORTED_OUTPUTS,
    CARTRIDGE_UNSUPPORTED_TARGETS,
    CartridgePrefix,
    compute_base_model_arch_fingerprint,
    compute_base_model_fingerprint,
    compute_tokenizer_fingerprint,
    evaluate_cartridge_ship_gate,
    load_cartridge_prefix,
    verify_cartridge_bundle,
)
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
from actuator.adapters.specialist.reward_head import (
    REWARD_HEAD_ARTIFACT_KIND,
    RewardHandle,
    RewardScore,
    evaluate_reward_ship_gate,
    open_reward_head,
    verify_reward_head_bundle,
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

    kind: str  # "decision" | "router" | "cartridge" | "reward_head"
    output_dir: Path
    bundle_dir: Path
    bundle_manifest_sha256: str
    artifact_kind: (
        str  # "decision_bundle" | "router_bundle" | "cartridge_bundle" | "reward_head_bundle"
    )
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
    heldout_rows: Sequence[Mapping[str, Any]] | None = None,
) -> SpecialistRunResult:
    """Dispatch a ``decision``, ``router``, ``cartridge``, or ``reward_head`` specialist run lazily."""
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
    if kind == "cartridge":
        from actuator.adapters.specialist.cartridge import run_cartridge_recipe

        return run_cartridge_recipe(
            recipe,
            rows=rows,
            heldout_rows=heldout_rows,
            run_dir=run_dir,
            output_dir=output_dir,
            eval_mode=eval_mode,
            verbose=verbose,
        )
    if kind == "reward_head":
        from actuator.adapters.specialist.reward_head import run_reward_head_recipe

        return run_reward_head_recipe(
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
    "CARTRIDGE_ARTIFACT_KIND",
    "CARTRIDGE_INSERT_POSITIONS",
    "CARTRIDGE_KIND",
    "CARTRIDGE_MODES",
    "CARTRIDGE_SUPPORTED_OUTPUTS",
    "CARTRIDGE_UNSUPPORTED_TARGETS",
    "MIN_ROUTER_COMPLETE_GROUPS",
    "REWARD_HEAD_ARTIFACT_KIND",
    "Answers",
    "CartridgePrefix",
    "ChoiceAnswer",
    "ContractMismatch",
    "DecisionHandle",
    "DecisionResult",
    "IntegrityError",
    "RewardHandle",
    "RewardScore",
    "RouterHandle",
    "RouterPolicy",
    "RouterSelection",
    "ScoreAnswer",
    "SpecialistError",
    "SpecialistRunResult",
    "YesNoAnswer",
    "compute_base_model_arch_fingerprint",
    "compute_base_model_fingerprint",
    "compute_tokenizer_fingerprint",
    "evaluate_cartridge_ship_gate",
    "evaluate_reward_ship_gate",
    "evaluate_router_ship_gate",
    "load_cartridge_prefix",
    "normalize_router_request",
    "open_decision",
    "open_router",
    "open_reward_head",
    "refuse_unavailable_specialist",
    "run_specialist_recipe",
    "verify_bundle_manifest",
    "verify_cartridge_bundle",
    "verify_reward_head_bundle",
]

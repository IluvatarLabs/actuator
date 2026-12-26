"""Specialists on a frozen model: ``decision``, ``router``, ``reward_head`` and ``cartridge``."""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, install_command

_MODULES = {
    "decision": "runtime",
    "router": "router",
    "reward_head": "reward_head",
    "cartridge": "cartridge",
}
_OPENERS = {
    "open_decision": "runtime",
    "open_router": "router",
    "open_reward_head": "reward_head",
    "load_cartridge_prefix": "cartridge",
}


@dataclass(frozen=True)
class SpecialistRunResult:
    """What a specialist run made and how it measured."""

    kind: str
    artifact_kind: str
    bundle_dir: Path
    bundle_manifest_sha256: str
    steps_completed: int
    train_loss: float | None
    baseline_heldout: Any = None
    trained_heldout: Any = None
    eval_report: dict[str, Any] = field(default_factory=dict)
    training_summary: dict[str, Any] = field(default_factory=dict)
    ship_gate_summary: dict[str, Any] | None = None


def refuse_unavailable_specialist(recipe: Any) -> None:
    """Refuse pre-spend when PyTorch, Transformers, or Safetensors are missing."""
    kind = str(getattr(getattr(recipe, "transform", None), "kind", "specialist"))
    needed = ("torch", "transformers", "safetensors")
    missing = [p for p in needed if importlib.util.find_spec(p) is None]
    if missing:
        raise ActuatorRefusal(
            f"transform.kind: {kind} requires {', '.join(missing)} ({install_command('trl')}). "
            "Nothing was run.",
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
    """Train the specialist that ``transform.kind`` names."""
    kind = str(recipe.transform.kind)
    if kind not in _MODULES:
        raise ActuatorRefusal(f"Unsupported specialist transform.kind: {kind!r}.")
    module = importlib.import_module(f"{__name__}.{_MODULES[kind]}")
    extra = {"heldout_rows": heldout_rows} if kind == "cartridge" else {}
    return getattr(module, f"run_{kind}_recipe")(
        recipe,
        rows=rows,
        run_dir=run_dir,
        output_dir=output_dir,
        eval_mode=eval_mode,
        verbose=verbose,
        **extra,
    )


def __getattr__(name: str) -> Any:
    if name in _OPENERS:
        return getattr(importlib.import_module(f"{__name__}.{_OPENERS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

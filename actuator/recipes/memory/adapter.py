"""Whether training can go on from an adapter: its model, its shape, and how its model was held."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.memory.lora_targets import (
    experts_adapted,
    is_excluded_lora_target_name,
    is_routed_expert_name,
    is_shared_backbone_targets,
)
from actuator.recipes.schema import ApplianceRecipe, hub_source
from actuator.recipes.traits import _read_json_dict

# What an adapter says of its shape, by the place where a recipe says it.
_SHAPE = {"lora.r": "r", "lora.alpha": "lora_alpha"}
_Difference = tuple[str, Any, Any]


def _settings(folder: Path) -> dict[str, Any]:
    """PEFT's settings of an adapter, or a refusal where the folder holds none."""
    held = _read_json_dict(folder / "adapter_config.json")
    if held is None:
        why = f"{folder} holds no adapter to go on from: its adapter_config.json cannot be read."
        raise ActuatorRefusal(why, code="refused", facts={"init_adapter_path": str(folder)})
    return held


def adapter_shape(folder: Path) -> dict[str, Any]:
    """The lines a recipe takes from the adapter it goes on from."""
    held = _settings(folder)
    return {path: held[name] for path, name in _SHAPE.items() if held.get(name) is not None}


def _same_model(one: str, other: str) -> bool:
    try:
        return one == other or Path(one).expanduser().samefile(Path(other).expanduser())
    except OSError:
        return False


def _names(value: Any) -> list[str]:
    return [value] if isinstance(value, str) else [str(name) for name in value or ()]


def _differences(
    recipe: ApplianceRecipe, folder: Path, held_in: str | None
) -> Iterator[_Difference]:
    """Each thing the recipe says otherwise than the adapter: its name, and the two values."""
    held = _settings(folder)
    model, revision = hub_source(recipe.model)
    made_for, was_at = hub_source(str(held.get("base_model_name_or_path") or recipe.model))
    was_at = was_at or held.get("revision")
    if not _same_model(model, made_for):
        yield "base_model_name_or_path", model, made_for
    if revision and was_at and revision != was_at:
        yield "revision", revision, was_at
    run = (_read_json_dict(folder / "receipt.json") or {}).get("training") or {}
    if held_in and run.get("quantization") not in (None, held_in):
        yield "quantization", held_in, run["quantization"]
    lora = recipe.lora
    if lora is None:
        return
    for path, has in adapter_shape(folder).items():
        if recipe.setting(path) != has:
            yield _SHAPE[path], recipe.setting(path), has
    trains = _names(held.get("target_modules"))
    if is_shared_backbone_targets(lora.targets):
        beyond = [n for n in trains if is_routed_expert_name(n) or is_excluded_lora_target_name(n)]
        if beyond or trains == ["all-linear"]:
            yield "target_modules", lora.targets, beyond[:5] or trains
    elif lora.targets != "all-linear" and not isinstance(held.get("target_modules"), str):
        wants, has = ({n.rpartition(".")[2] for n in _names(v)} for v in (lora.targets, trains))
        if has and wants != has:
            yield "target_modules", sorted(wants), sorted(has)
    asked = recipe.lora_args.get("target_parameters")
    experts = sorted(_names(held.get("target_parameters")))
    follows = asked is None and experts_adapted(lora.targets, lora.dropout, recipe.lora_args)
    if not follows and sorted(_names(asked)) != experts:
        yield "target_parameters", sorted(_names(asked)), experts


def refuse_other(recipe: ApplianceRecipe, *differs: _Difference) -> list[dict[str, Any]]:
    """Refuse an adapter that this recipe would train as something else, unless it is told to."""
    folder = str(recipe.transform.init_adapter_path)
    found = [
        {
            "field": name,
            "expected": wants,
            "actual": has,
            "message": f"{name}: the recipe has {wants!r}, and the adapter {has!r}",
        }
        for name, wants, has in differs
    ]
    if found and not recipe.transform.allow_init_adapter_mismatch:
        listed = "\n".join(f"  - {row['message']}" for row in found)
        raise ActuatorRefusal(
            f"The adapter {folder} was trained as something else than this recipe trains:\n{listed}\n"
            "Set the recipe to what the adapter has, or go on all the same with "
            "transform.allow_init_adapter_mismatch: true.",
            code="init_adapter_envelope_mismatch",
            facts={"init_adapter_path": folder, "mismatches": found},
            remedies=({"setting": "transform.allow_init_adapter_mismatch", "value": True},),
        )
    return found


def check_earlier_adapter(
    recipe: ApplianceRecipe, *, held_in: str | None = None
) -> list[dict[str, Any]]:
    """What the adapter a recipe goes on from has otherwise, where the recipe allows that.

    ``held_in`` is how the loaded model is held, as ``nf4``.
    """
    folder = Path(recipe.transform.init_adapter_path).expanduser()
    return refuse_other(recipe, *_differences(recipe, folder, held_in))

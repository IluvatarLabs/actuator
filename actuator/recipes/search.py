"""Search spec schema and base-recipe honesty checks (Pydantic + YAML)."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from actuator.errors import ActuatorRefusal
from actuator.recipes.pipeline import validate_document
from actuator.recipes.schema import (
    ApplianceRecipe,
    RecipeValidationError,
    load_recipe,
    load_spec,
)
from actuator.recipes.schema.places import former, put, value_at
from actuator.recipes.schema.sections import Cadence


def refused(path: str | Path, problems: list[tuple[str, str]]) -> RecipeValidationError:
    """The refusal of a search file, with each key that is wrong."""
    return RecipeValidationError(str(path), problems)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Range(_Strict):
    low: int | float
    high: int | float
    log: bool = False

    @model_validator(mode="after")
    def _ordered(self) -> Range:
        if not self.low < self.high:
            raise ValueError("low must be less than high")
        if self.log and self.low <= 0:
            raise ValueError("a log-scaled range needs low > 0")
        return self


class Choices(_Strict):
    choices: list[str | int | float | bool | None] = Field(min_length=1)


class Secondary(_Strict):
    kind: Literal["wall_seconds", "tokens_seen", "probe"]
    probe: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _probe_iff_kind(self) -> Secondary:
        if (self.kind == "probe") != (self.probe is not None):
            raise ValueError("probe names the pack exactly when kind is 'probe'")
        return self

    @property
    def direction(self) -> Literal["maximize", "minimize"]:
        return "maximize" if self.kind == "probe" else "minimize"


class Objective(_Strict):
    kind: Literal["probe", "lm_eval"] = "probe"
    probe: str | None = Field(default=None, min_length=1)
    task: str | None = Field(default=None, min_length=1)
    include_path: str | None = Field(default=None, min_length=1)
    batch_size: int | None = Field(default=None, ge=1)
    metric: Literal["fraction"] = "fraction"
    direction: Literal["maximize"] = "maximize"
    split: Literal["dev"] = "dev"
    secondary: Secondary | None = None

    @model_validator(mode="after")
    def _one_source(self) -> Objective:
        lm_keys = self.task or self.include_path or self.batch_size is not None
        if self.kind == "probe" and (self.probe is None or lm_keys):
            raise ValueError("probe objective requires `probe`, not lm_eval keys")
        if self.kind == "lm_eval" and (self.task is None or self.probe):
            raise ValueError("lm_eval objective requires `task`, not `probe`")
        return self

    @property
    def name(self) -> str:
        return str(self.probe or self.task)


class Budget(_Strict):
    trials: int = Field(ge=1)
    finalists: int = Field(default=1, ge=1)
    reseeds: int = Field(default=2, ge=2)
    max_wall_seconds: int | None = Field(default=None, gt=0)


class Splits(_Strict):
    seed: int = 0
    dev_fraction: float = Field(default=0.5, gt=0.0, lt=1.0)


class Pruning(_Strict):
    cadence: Cadence


class SearchSpec(_Strict):
    version: Literal[1]
    base: str = Field(min_length=1)
    space: dict[str, Range | Choices] = Field(min_length=1)
    objective: Objective
    budget: Budget
    splits: Splits = Field(default_factory=Splits)
    pruning: Pruning | None = None

    @model_validator(mode="after")
    def _prunable(self) -> SearchSpec:
        if self.pruning is not None and self.objective.secondary is not None:
            raise ValueError(
                "pruning is single-objective only; remove pruning or objective.secondary"
            )
        if self.pruning is not None and self.objective.kind == "lm_eval":
            raise ValueError("pruning is unsupported with lm_eval objectives")
        return self


def with_values(document: Mapping[str, Any], values: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(document))
    out.pop("named_recipes", None)
    for dotted, value in values.items():
        put(out, dotted, value)
    return out


def _space_problem(dotted: str, dim: Range | Choices, doc: Mapping[str, Any]) -> str:
    """Why a key of the base recipe cannot be searched over ``dim``; empty when it can."""
    if dotted == "run.seed":
        return "run.seed cannot be searched; seed noise is measured via finalist re-seeding"
    value = value_at(doc, dotted, KeyError)
    if value is KeyError:
        return "is not a key of the base recipe"
    if isinstance(value, (Mapping, list)):
        return "names a section, not a scalar value"
    if isinstance(dim, Range):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"range requires numeric base value, got {value!r}; use choices"
        if isinstance(value, int) and not (isinstance(dim.low, int) and isinstance(dim.high, int)):
            return f"integer base value ({value}) requires integer low/high bounds"
    return ""


def load_search_spec(path: str | Path) -> tuple[SearchSpec, dict[str, Any], ApplianceRecipe]:
    """The search a file asks for, its base recipe as a document, and that recipe. Both name each
    setting by the place it has today."""
    spec = load_spec(path, SearchSpec)
    base = load_recipe(spec.base)
    doc = base.model_dump(mode="json", exclude_unset=True)
    moved = former(base.transform.kind)
    space = {moved.get(dotted, dotted): dim for dotted, dim in spec.space.items()}
    spec = spec.model_copy(update={"space": space})
    problems = []
    for dotted, dim in spec.space.items():
        why = _space_problem(dotted, dim, doc)
        if why:
            problems.append((f"space.{dotted}", why))
    declared = list(base.probes)
    second = spec.objective.secondary
    for where, probe in (
        ("objective.probe", spec.objective.probe),
        ("objective.secondary.probe", second and second.probe),
    ):
        if probe is not None and probe not in declared:
            problems.append(
                (where, f"{probe!r} is not one of the base recipe's eval.checks {declared}")
            )
    try:
        validate_document(base)
    except ActuatorRefusal as exc:
        problems.append(("base", f"`actuator validate` refuses it: {exc}"))
    if problems:
        raise refused(path, problems)
    return spec, doc, base


def write_recipe(path: str | Path, document: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.write_text(yaml.safe_dump(dict(document), sort_keys=False))
    return target

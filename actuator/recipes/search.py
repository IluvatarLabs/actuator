"""The search spec: one base recipe, a declared space, an objective, a budget.

Actuator *drives* an HPO engine as a ``search`` stage and builds no sweep
engine. This module is the document a user writes to declare that stage. It
is validated the way a recipe is (:mod:`actuator.recipes.schema`): pydantic,
``extra="forbid"``, read with ``yaml.safe_load``, and every refusal names the
key the author typed.

**Why it lives in ``actuator/recipes``.** pydantic and pyyaml enter the tree
through the config packages only (``THIRD_PARTY_SANCTIONS`` in
``tests/test_import_purity.py``), and a search spec is a config document like
``native.py``'s and ``workflow.py``'s. :mod:`actuator.search` holds the driver,
the selection rules and the result document, and stays stdlib at import.

The refusals carry the honesty rules, and each is checked against the base
recipe itself rather than taken on trust. All of them happen before anything is
written or run:

* ``budget.trials`` has no default. A search with an implicit trial count is a
  spend nobody declared.
* Every ``space`` key is a dotted path that exists in the base recipe's own
  document with a scalar there; a numeric range takes its integer-or-float type
  from that value. A key the base recipe does not carry would be written into a
  document nothing reads at that place, and the study would run the base recipe
  N times and "find" a winner in noise. ``run.seed`` is refused by name: seed
  noise is measured by re-seeding the finalists, never searched (a seed in the
  space selects on noise, and its draws can coincide with the re-seeds, which
  are then not fresh).
* ``objective.probe`` is a pack the base recipe declares under ``preserve``. The
  objective is read from the per-item vector the run's own receipt records, and
  a run measures only what its recipe declares. An ``lm_eval`` objective names an
  lm-eval task instead (``objective.task``; ``objective.include_path`` is lm-eval's
  ``--include_path`` and ``objective.batch_size`` its ``--batch_size``), which the driver
  resolves and refuses at load when it is a group
  or tag (:func:`actuator.eval.harness.task_decontamination_texts`, which also gives the
  contamination check its items). ``objective.secondary`` makes the
  study multi-objective; ``pruning`` is refused beside it and beside an ``lm_eval``
  objective (Optuna's ``Trial.report`` is single-objective only, and an lm-eval task is
  scored on the exported model, never at a training cadence).
* The base recipe passes the sequence ``actuator validate`` runs
  (:func:`actuator.recipes.flows.validate_document`), so a base ``actuator run``
  would refuse is refused here rather than spent on. Sampled values are not
  checked here: the parser or ``actuator run`` refuses a bad one before any model
  loads, and the driver records that trial as refused.
* The objective pack is not the pack a controller loop regulates
  (:func:`sandbox_refusal`), checked on the base here and on every trial's recipe
  by the driver.

Paths in the spec (``base``) resolve against the working directory, exactly as a
recipe's ``transform.dataset`` and ``report`` do: the trial runs are subprocesses
of ``actuator run`` started from the same directory.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import tomllib
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from actuator.errors import ActuatorRefusal
from actuator.recipes.compile import CompiledRecipe
from actuator.recipes.flows import validate_document
from actuator.recipes.schema import ApplianceRecipe, load_recipe

__all__ = [
    "Choices",
    "Objective",
    "Pruning",
    "Range",
    "SearchSpec",
    "SearchSpecError",
    "Secondary",
    "get_path",
    "load_search_spec",
    "sandbox_refusal",
    "with_values",
    "write_recipe",
]


class SearchSpecError(ActuatorRefusal, ValueError):
    """The search spec is not valid; every problem is named at its key."""

    def __init__(self, source: str, problems: list[tuple[str, str]]) -> None:
        self.source = source
        self.problems = problems
        lines = [f"{source}: {len(problems)} problem(s)"]
        lines += [f"  {path}: {message}" for path, message in problems]
        super().__init__("\n".join(lines))


class _Strict(BaseModel):
    # strict: a YAML `true` is not a trial count and `"20"` is not a step count.
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Range(_Strict):
    """A numeric dimension. Integer or float is the base recipe value's type."""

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
    """A categorical dimension; each value is re-validated by the recipe parser."""

    choices: list[str | int | float | bool | None] = Field(min_length=1)


class Secondary(_Strict):
    """The second objective of a Pareto search (Optuna multi-objective). ``wall_seconds``
    is each run's wall time as the driver measured it and ``tokens_seen`` the receipt's
    ``training.tokens_seen``, both minimized; ``probe`` is the fraction of a second pack's
    items, maximized."""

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
    """lm-eval's own ``batch_size`` for an ``lm_eval`` objective; absent, the harness's
    ``"auto"`` stands (lm-eval's probe, which can fall back to batch 1)."""
    metric: Literal["fraction"] = "fraction"
    direction: Literal["maximize"] = "maximize"
    split: Literal["dev"] = "dev"
    secondary: Secondary | None = None

    @model_validator(mode="after")
    def _one_source(self) -> Objective:
        lm_eval_keys = self.task or self.include_path or self.batch_size is not None
        if self.kind == "probe" and (self.probe is None or lm_eval_keys):
            raise ValueError(
                "a probe objective names `probe` (a pack), not an lm-eval task or its arguments"
            )
        if self.kind == "lm_eval" and (self.task is None or self.probe):
            raise ValueError("an lm_eval objective names `task` (an lm-eval task), not `probe`")
        return self

    @property
    def name(self) -> str:
        """The pack or the lm-eval task, as messages name it."""
        return str(self.probe or self.task)


class Budget(_Strict):
    trials: int = Field(ge=1)
    """Required. No default: a trial count is a spend the author declares."""

    finalists: int = Field(default=1, ge=1)
    reseeds: int = Field(default=2, ge=2)
    """Fresh ``run.seed`` re-runs per finalist. At least two, so every finalist is
    judged on k >= 3 runs (its own and the re-seeds). Seed noise is the hazard
    re-seeding exists to measure."""

    max_wall_seconds: int | None = Field(default=None, gt=0)


class Splits(_Strict):
    seed: int = 0
    dev_fraction: float = Field(default=0.5, gt=0.0, lt=1.0)


class Pruning(_Strict):
    """Stop a trial whose best dev score so far falls below the median of the completed
    trials' dev scores at the same step, checked at the cadence (Optuna's ``MedianPruner``).
    The driver writes ``cadence``, and the dev items, into each trial's ``probe_scores``."""

    cadence: str

    @field_validator("cadence")
    @classmethod
    def _steps(cls, value: str) -> str:
        from actuator.recipes.schema import ProbeScores

        try:
            ProbeScores(cadence=value)  # the recipe's own grammar: "<N>step"
        except ValidationError as exc:
            raise ValueError(str(exc.errors()[0]["ctx"]["error"])) from None
        return value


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
                "pruning: Optuna prunes single-objective studies only (Trial.report); "
                "remove pruning or objective.secondary"
            )
        if self.pruning is not None and self.objective.kind == "lm_eval":
            raise ValueError(
                "pruning: an lm_eval objective is scored on each run's exported model, "
                "never at a training cadence; remove pruning"
            )
        return self


def get_path(document: Mapping[str, Any], dotted: str) -> Any:
    """The value at ``budget.steps`` in a recipe document; ``KeyError`` if absent."""
    node: Any = document
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            raise KeyError(dotted)
        node = node[part]
    return node


def with_values(document: Mapping[str, Any], values: Mapping[str, Any]) -> dict[str, Any]:
    """A deep copy of ``document`` with each dotted path set to its value.

    Every path was checked against this document by :func:`load_search_spec`,
    so the parents exist; nothing else in the copy changes but ``named_recipes``, dropped:
    that record says how ``actuator train`` composed the base, not the trial.
    """
    out = copy.deepcopy(dict(document))
    out.pop("named_recipes", None)  # a trial is the driver's composition, not train's
    for dotted, value in values.items():
        *parents, leaf = dotted.split(".")
        node = out
        for part in parents:
            node = node[part]
        node[leaf] = value
    return out


def _space_problems(
    space: Mapping[str, Range | Choices], document: Mapping[str, Any]
) -> list[tuple[str, str]]:
    problems: list[tuple[str, str]] = []
    for dotted, dim in space.items():
        where = f"space.{dotted}"
        if dotted == "run.seed":
            problems.append(
                (
                    where,
                    (
                        "is the seed the protocol re-draws for every finalist (seed + 1000·k): "
                        "seed noise is measured by re-seeding, never searched. A seed in the "
                        "space selects on noise, and its draws can coincide with the re-seeds, "
                        "which are then not fresh"
                    ),
                )
            )
            continue
        try:
            value = get_path(document, dotted)
        except KeyError:
            problems.append(
                (
                    where,
                    (
                        "is not a key of the base recipe; a sampled value must replace "
                        "one the base recipe actually sets"
                    ),
                )
            )
            continue
        if isinstance(value, (Mapping, list)):
            problems.append((where, "names a section of the base recipe, not a single value"))
            continue
        if isinstance(dim, Range):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(
                    (
                        where,
                        (
                            f"has a low/high range, but the base recipe's value {value!r} "
                            "is not a number; use choices"
                        ),
                    )
                )
            elif isinstance(value, int) and not all(
                isinstance(bound, int) for bound in (dim.low, dim.high)
            ):
                problems.append(
                    (
                        where,
                        (
                            f"is an integer in the base recipe ({value}), so low and "
                            "high must be integers"
                        ),
                    )
                )
    return problems


def load_search_spec(path: str | Path) -> tuple[SearchSpec, dict[str, Any], ApplianceRecipe]:
    """Read and validate a spec and its base recipe; refuse with every problem named.

    Returns the spec, the base recipe's raw document (what trials are written
    from) and the parsed base recipe (what the checks are made against).
    """
    source = str(path)
    try:
        raw = yaml.safe_load(Path(path).read_text())
    except OSError as exc:
        raise SearchSpecError(source, [("<file>", f"cannot be read: {exc.strerror}")]) from None
    except yaml.YAMLError as exc:
        detail = str(exc).replace("\n", " ")
        raise SearchSpecError(source, [("<yaml>", f"is not valid YAML: {detail}")]) from None
    if not isinstance(raw, Mapping):
        raise SearchSpecError(source, [("<document>", "is not a YAML mapping")])
    try:
        spec = SearchSpec(**raw)
    except ValidationError as exc:
        raise SearchSpecError(
            source,
            [
                (".".join(str(part) for part in error["loc"]) or "<document>", error["msg"])
                for error in exc.errors()
            ],
        ) from None

    base_recipe = load_recipe(spec.base)  # a RecipeValidationError is a refusal by name
    text = Path(spec.base).read_text()
    # The same two grammars load_recipe accepts; trials are written back as YAML.
    document = tomllib.loads(text) if spec.base.lower().endswith(".toml") else yaml.safe_load(text)
    problems = _space_problems(spec.space, document)
    declared = [entry.probe for entry in base_recipe.preserve]
    secondary = spec.objective.secondary
    for where, probe in (
        ("objective.probe", spec.objective.probe),
        ("objective.secondary.probe", secondary.probe if secondary else None),
    ):
        if probe is not None and probe not in declared:
            problems.append(
                (
                    where,
                    (
                        f"{probe!r} is not measured by the base recipe, whose preserve "
                        f"entries are {declared}; the objective is read from the run's own "
                        "receipt"
                    ),
                )
            )
    problems += [("base", message) for message in _refusals(base_recipe, spec.objective.probe)]
    if problems:
        raise SearchSpecError(source, problems)
    return spec, document, base_recipe


def _refusals(recipe: ApplianceRecipe, probe: str | None) -> list[str]:
    """Why the base recipe cannot be this search's reference run; empty when it can.

    ``actuator validate``'s refusals, read the way ``_cmd_validate`` reads them
    (a raised refusal, or a preflight report that is not ok), and
    :func:`sandbox_refusal`.
    """
    try:
        compiled, report = validate_document(recipe)
    except ActuatorRefusal as exc:
        return [f"`actuator validate` refuses it: {exc}"]
    # `explain` renders one line per finding, in order, in the recipe's own keys.
    problems = [
        f"`actuator validate` refuses it: {line}"
        for finding, line in zip(report.findings, compiled.explain(report))
        if finding.severity == "refuse"
    ]
    sandbox = sandbox_refusal(compiled, probe)
    return problems + ([sandbox] if sandbox else [])


def sandbox_refusal(compiled: CompiledRecipe, probe: str | None) -> str | None:
    """Why a recipe cannot be a run of a search on ``probe``, or ``None``.

    The anchored trainer puts the first prompts of the pack a controller loop
    regulates (``CompiledRecipe.regulated_probe``) into the training loss, so a
    run regulating the objective pack would be ranked and reported on items its
    training read. A ``choices`` value can move a controller's ``preserve`` link
    onto the objective pack, so the driver applies this to every trial's recipe.
    """
    if probe is None or compiled.regulated_probe != probe:  # an lm-eval task is no pack
        return None
    return (
        f"its controller loop regulates {probe!r}, the objective pack: the anchored "
        "trainer puts that pack's first prompts into the training loss, so the search "
        "would rank and report on items training read (trials may not read "
        "the unseen split). Declare the objective on a preserve pack no controller "
        "regulates."
    )


def write_recipe(path: str | Path, document: Mapping[str, Any]) -> Path:
    """Write a recipe document as YAML, keys in the base recipe's order."""
    target = Path(path)
    target.write_text(yaml.safe_dump(dict(document), sort_keys=False))
    return target

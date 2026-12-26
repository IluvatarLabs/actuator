"""The options of the blocks that are no training setting, and reading them from a step.

An option is a field of the class that reads it, with its type, default and help, and
``blocks.json`` names the classes of each block. What every block takes stands here.
"""

from __future__ import annotations

import dataclasses
import difflib
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, get_args, get_type_hints

from pydantic import AfterValidator, BaseModel, BeforeValidator, ValidationError, create_model
from pydantic.fields import FieldInfo

from actuator.recipes import contracts, registry
from actuator.recipes.schema.fields import Names, Section, Text, Whole, about, checked, setting
from actuator.recipes.schema.places import (
    bare_names,
    described,
    in_place,
    of_step,
    unknown,
)
from actuator.recipes.stages import method_of, validate_acl_scope

# Types that blocks have and training settings do not


def one_of(*values: str, case: Any = str.lower, **also: str) -> Any:
    """One of a few names, however they are capitalised; ``also`` are others for some of them."""

    def named(said: Any) -> Any:
        text = case(str(said).strip())
        return also.get(text, text)

    return Annotated[Literal[tuple(sorted(values))], BeforeValidator(named)]


def coded(kind: Any, code: str) -> Any:
    """A type whose refusal has a code of its own."""
    return Annotated[kind, code]


def only(value: Any, code: str, why: str) -> Any:
    """An option with one value that works, so that stating another says why it does not."""

    def same(said: Any) -> None:
        if said != value:
            raise ValueError(f"only `{str(value).lower()}` works, because {why}")

    return coded(Annotated[Any, checked(same)], code)


def _named(value: Any) -> None:
    if isinstance(value, Mapping) and not value.get("from_step"):
        raise ValueError("it names a step's output as `from_step` and `artifact`")
    if not isinstance(value, (str, Path, Mapping)):
        raise ValueError("it takes a path or a name")


def _paths(value: Any) -> list[str]:
    listed = value if isinstance(value, (list, tuple)) else [value]
    if not all(isinstance(one, (str, Path)) for one in listed):
        raise ValueError("it takes a path, or a list of them")
    return [str(one) for one in listed]


Unread = coded(Any, "unread")  # v0.4 wrote it into recipes, and nothing ever read it
Word = Annotated[str, BeforeValidator(lambda said: str(said).strip().lower())]
NUMERIC = BeforeValidator(lambda v: int(v) if isinstance(v, str) and v.strip().isdigit() else v)
Scope = coded(Annotated[str, AfterValidator(validate_acl_scope)] | None, "invalid_acl_scope")
File = Annotated[Any, checked(_named)] | None
Paths = Annotated[tuple[str, ...], BeforeValidator(_paths)]
NameList = Annotated[tuple[Text, ...], Names]


# What every block takes


class Options(Section):
    """What every step takes."""

    model: File = setting(None, "Model to work on; else the newest of the steps before.")
    dataset: File = setting(None, "Rows to work on.")
    target_acl_scope: Scope = setting(None, "Who may read what it makes.")
    output_acl_scope: Scope = setting(None, "Who may read what it makes.")
    source_acl_scope: Scope = setting(None, "Who may read what it is made of.")
    data_acl_scope: Scope = setting(None, "Who may read its rows.")
    dataset_acl_scope: Scope = setting(None, "Who may read its rows.")
    calibration_data: File = setting(None, "Rows that show which weights matter.")
    eval_data: File = setting(None, "Rows to judge on.")
    weight_eligible: bool | None = setting(None, "The rows may be trained on.")


class Trains(Options):
    """What a training step takes beside the settings of its method."""

    gpus: Whole | None = setting(None, "GPUs of this step.")


class DistillTrains(Trains):
    """Distillation step options, accepting v0.4 Studio's unread ``async_distill``."""

    async_distill: Unread = setting(None, "Distillation runs with its own schedule.")


# Reading the options of a step


class Read(NamedTuple):
    """The options a step states, all of them as their types, what was renamed, and what is wrong."""

    stated: dict[str, Any]
    options: Any
    notes: tuple[str, ...]
    wrong: list[contracts.CompatFinding]


def _fields(named: str) -> dict[str, tuple[Any, Any]]:
    """The options that a class has: the fields with a help text, each with its type and default."""
    kind = registry.load(named) if ":" in named else globals()[named]
    if issubclass(kind, BaseModel):
        return {name: (one.annotation, one) for name, one in kind.model_fields.items()}
    hints = get_type_hints(kind, include_extras=True)
    return {
        one.name: (hints[one.name], one.default)
        for one in dataclasses.fields(kind)
        if any(isinstance(said, FieldInfo) for said in get_args(hints[one.name]))
    }


@cache
def options_of(kind: str, form: str = "") -> type[Options]:
    """The options of a block. A step that packs weights has those of the format it names."""
    named = [*registry.BLOCKS[kind].options]
    if kind in ("quantize", "export") and (form in contracts.PACKED or kind == "quantize"):
        form = form if form in contracts.PACKED else "gguf"
        named += registry.BLOCKS[f"quantize_{form}"].options
    named = named or ["Trains"] * (method_of(kind) is not None)
    found = {name: one for each in named for name, one in _fields(each).items()}
    model = create_model(kind, __base__=Options, **found)
    taken = {old for one in model.model_fields.values() for old in about(one).was}
    if not taken & found.keys():
        return model
    return create_model(kind, __base__=Options, **{k: found[k] for k in found.keys() - taken})


def _models(kind: str) -> list[type[Options]]:
    formats = contracts.PACKED if kind in ("quantize", "export") else ()
    return [options_of(kind), *(options_of(kind, form) for form in formats)]


@cache
def accepted(kind: str) -> frozenset[str]:
    """Every option a step of this kind may state, whatever its format. One that is a setting of
    its training is no option, so a name leads to one place."""
    method = method_of(kind)
    every = {name for model in _models(kind) for name in model.model_fields}
    return frozenset(every - {*(bare_names(method) if method else ())})


def option(kind: str, name: str) -> dict[str, Any] | None:
    """Type, choices and help of an option as a form reads them, or ``None`` when it is none."""
    found = (model.model_fields.get(name) for model in _models(kind))
    return next((described(one) for one in found if one), None)


@cache
def _renamed(model: type[Options]) -> dict[str, str]:
    return {old: name for name, one in model.model_fields.items() for old in about(one).was}


def settle(
    kind: str, config: Mapping[str, Any], recipe: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], tuple[str, ...], tuple[tuple[str, str], ...]]:
    """A step's own options, its recipe with every setting ``config:`` names, what was renamed, and
    what nothing reads. An option with a wrong value stays as it is, for the check of the step."""
    if registry.BLOCKS[kind].unshipped:  # refused with what to use instead
        return dict(config), dict(recipe), (), ()
    method = method_of(kind)
    named = bare_names(method) if method else {}
    settings = {name: value for name, value in config.items() if name in named}
    own = {name: value for name, value in config.items() if name not in named}
    placed = [of_step(method, settings, recipe)] if method else []
    placed += [in_place(placed[0].document, method)] if method else []
    known = accepted(kind).union(*map(_renamed, _models(kind)))
    wrong = [problem for moved in placed for problem in moved.problems]
    wrong += [(f"config.{name}", unknown(name, method)) for name in own if name not in known]
    read = read_options(kind, own)
    notes = (*(note for moved in placed for note in moved.notes), *read.notes)
    body = placed[-1].document if placed else dict(recipe)
    return own if read.wrong else read.stated, body, notes, tuple(wrong)


def read_options(kind: str, stated: Mapping[str, Any]) -> Read:
    """The options of a step under their own names, each as its type."""
    model = options_of(kind, str(stated.get("format") or "").strip().lower())
    said: dict[str, Any] = {}
    notes: list[str] = []
    wrong: list[contracts.CompatFinding] = []
    for name, value in stated.items():
        if value is None or value == "":
            continue
        place = name if name in model.model_fields else _renamed(model).get(name)
        if place and "unread" in model.model_fields[place].metadata:
            why = model.model_fields[place].description
            notes.append(f"`{name}` does nothing, so it is left out. {why}")
        elif place is None:
            wrong.append(_not_read(kind, name, stated))
        elif str(said.setdefault(place, value)).lower() != str(value).lower():
            what = f"`{place}` is stated twice, as `{said[place]}` and as `{value}`."
            wrong.append(contracts.refuse("option_stated_twice", what, "Remove one of them."))
        elif place != name:
            notes.append(f"`{name}` is `{place}` now.")
    try:
        options = model.model_validate(said)
    except ValidationError as exc:
        wrong += _unfit(model, said, exc)
        return Read(said, model.model_construct(**said), tuple(notes), wrong)
    typed = {name: getattr(options, name) for name in said}
    listed = {name: list(v) if isinstance(v, tuple) else v for name, v in typed.items()}
    return Read(listed, options, tuple(notes), wrong)


_GGUF_ONLY = {
    "max_kld": "dynamic_budget_requires_gguf",
    "target_vram": "dynamic_budget_requires_gguf",
    "trim_vocab": "vocab_trim_requires_gguf",
}


def _not_read(kind: str, name: str, stated: Mapping[str, Any]) -> contracts.CompatFinding:
    form = stated.get("format") or "gguf"
    who = f"`format: {form}`" if kind in ("quantize", "export") else f"`{kind}`"
    code = _GGUF_ONLY.get(name, "option_not_read") if form != "gguf" else "option_not_read"
    near = difflib.get_close_matches(name, accepted(kind), n=1)
    undo = "Set `format: gguf`." if code != "option_not_read" else f"Remove `{name}`."
    undo = f"Write `{near[0]}`, or remove it." if near and near[0] != name else undo
    return contracts.refuse(code, f"{who} does not read `{name}`.", undo, option=name)


def _unfit(
    model: type[Options], stated: Mapping[str, Any], exc: ValidationError
) -> list[contracts.CompatFinding]:
    """What Pydantic refused, one finding for each option."""
    errors = exc.errors()
    wrong = []
    for name in dict.fromkeys(str(error["loc"][0]) for error in errors):
        mine = [error for error in errors if error["loc"][0] == name]
        exact = [error for error in mine if len(error["loc"]) > 1] or mine
        texts = (error["msg"].removeprefix("Value error, ") for error in exact)
        expected = " or ".join(dict.fromkeys(text[:1].lower() + text[1:] for text in texts))
        marks = [text for text in model.model_fields[name].metadata if isinstance(text, str)]
        wrong.append(
            contracts.refuse(
                next(iter(marks), "invalid_step_option"),
                f"`{name}: {stated[name]}` cannot be used: {expected}.",
                f"Change `{name}`, or leave it out.",
                option=name,
            )
        )
    return wrong

"""The command-line flags of a recipe's settings, made from the settings themselves."""

from __future__ import annotations

import argparse
import functools
import json
from collections.abc import Mapping
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from actuator.errors import ActuatorRefusal
from actuator.recipes.schema.fields import about
from actuator.recipes.schema.places import (
    PASSTHROUGHS as PASSTHROUGHS,
    Setting,
    described,
    every_setting,
    typed as reader,
)

ABOUT = (
    "Each sets the line of the recipe it names, over the named recipes and train's defaults, and is "
    "recorded as an override. A value is read as YAML: null leaves an optional line out."
)


@functools.cache
def flagged() -> dict[str, Setting]:
    """The settings that have a flag, by their place: those of ``training:`` and ``budget:``, and
    every other whose field names one. A library's own go in together (``--trainer-args``)."""
    open_to = ("training.", "budget.")
    every = every_setting().items()
    return {
        path: one
        for path, one in every
        if about(one.field).flag
        or path in PASSTHROUGHS
        or (path.startswith(open_to) and path.count(".") < 2)
    }


@functools.cache
def kinds(path: str) -> list[dict[str, Any]]:
    """What a setting may be, beside being left out."""
    schema = described(every_setting()[path].field)
    return [each for each in schema.get("anyOf", [schema]) if each.get("type") != "null"]


def is_switch(path: str) -> bool:
    return all(each.get("type") == "boolean" for each in kinds(path))


def shown(path: str, value: Any = True) -> str:
    """The flag of a setting, as it is typed for a value that turns it off or leaves it out."""
    flag = flagged()[path].flag
    if value is False and is_switch(path):
        return f"--no-{flag[2:]}"
    return f"{flag} null" if value is None else flag


def add_flags(group: Any, *above: str) -> None:
    """Give a group of a parser the flags of the settings that stand under these places."""
    for path, one in flagged().items():
        if not path.startswith(above):
            continue
        known = about(one.field)
        how: dict[str, Any] = {"type": functools.partial(_read, path), "metavar": "VALUE"}
        if is_switch(path):
            how = {"action": argparse.BooleanOptionalAction}
        elif known.bare is not None:
            how |= {"nargs": "?", "const": known.bare}
        said = one.field.description.replace("%", "%%")
        names = (known.flag or one.flag).split()
        group.add_argument(*names, dest=path, default=argparse.SUPPRESS, help=said, **how)


def typed(args: argparse.Namespace) -> dict[str, Any]:
    """The settings given as flags, by their place."""
    return {path: getattr(args, path) for path in flagged() if hasattr(args, path)}


def value_of(path: str, text: str) -> Any:
    """What a flag was given: words as they are, and everything else as YAML."""
    words = all(each.get("type") == "string" and "enum" not in each for each in kinds(path))
    try:
        said = text if words and text != "null" else yaml.safe_load(text)
        value = reader(every_setting()[path].field).validate_python(said)
    except yaml.YAMLError as exc:
        raise ValueError(f"{text!r} is not YAML: {exc}") from None
    except ValidationError as exc:
        raise ValueError(f"{text!r}: {'; '.join(e['msg'] for e in exc.errors())}") from None
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_unset=True)
    return list(value) if isinstance(value, tuple) else value


def _read(path: str, text: str) -> Any:
    try:
        return value_of(path, text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def argv(overrides: Mapping[str, Any]) -> list[str]:
    """The settings of a form as the flags that set them."""
    moved = {old: path for path, one in every_setting().items() for old in about(one.field).was}
    found = []
    for name, value in overrides.items():
        path = moved.get(name, name)
        if path not in flagged() or (is_switch(path) and not isinstance(value, bool)):
            raise ActuatorRefusal(f"overrides: {name}: {value!r} is not a setting that has a flag")
        text = value if isinstance(value, str) else json.dumps(value)
        found.append(shown(path, value) if is_switch(path) else f"{flagged()[path].flag}={text}")
    return found

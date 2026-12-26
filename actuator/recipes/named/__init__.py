"""Named recipes: a few settings under one name, which ``actuator train`` puts under yours."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from importlib import resources
from typing import Any

import yaml

from actuator.errors import ActuatorRefusal
from actuator.recipes.schema import flags
from actuator.recipes.schema.places import described, leaves

DEFAULT = "balanced"
LENGTHS = ("budget.steps", "budget.epochs")
_SETTINGS = ("budget", "quantization", "training")


@functools.cache
def _recipes() -> dict[str, dict[str, Any]]:
    files = sorted(resources.files(__package__).iterdir(), key=lambda entry: entry.name)
    texts = {file.name.removesuffix(".yaml"): file for file in files if file.name[-5:] == ".yaml"}
    return {name: yaml.safe_load(file.read_text("utf-8")) for name, file in texts.items()}


def available() -> tuple[str, ...]:
    return tuple(_recipes())


def about(name: str) -> str:
    return _recipes()[name]["about"]


def read(name: str, *who: str | None) -> dict[str, Any]:
    """The settings of a named recipe, by their place.

    ``who`` are the method, the engine and the kind of data, each of which may have a part of its
    own in the file: it is read over the rest, and ``null`` there leaves a setting out.
    """
    whole = _recipes()[name]
    found: dict[str, Any] = {}
    for part in (whole, *(whole.get(one) or {} for one in who)):
        said = dict(leaves({key: part[key] for key in _SETTINGS if key in part}))
        if {*LENGTHS} & {*said}:
            found = {path: value for path, value in found.items() if path not in LENGTHS}
        found |= said
    return {path: value for path, value in found.items() if value is not None}


def modes() -> tuple[str, ...]:
    """The named recipes that say how long a run is."""
    return tuple(name for name in available() if {*LENGTHS} & {*read(name)})


def compose(names: Sequence[str]) -> list[str]:
    """The named recipes of a run: the one that sets its length, then the others as given."""
    asked = list(dict.fromkeys(names))
    lengths = [name for name in asked if name in modes()]
    if len(lengths) > 1:
        both = " and ".join(lengths)
        raise ActuatorRefusal(
            f"The named recipes {both} both set the length of the run: name one of them. Nothing "
            "was written."
        )
    return (lengths or [DEFAULT]) + [name for name in asked if name not in lengths]


def listing() -> dict[str, Any]:
    """The named recipes and the settings that have a flag, for Studio's form."""
    return {
        "default": DEFAULT,
        "recipes": [
            {"name": name, "about": about(name), "sets": read(name), "length": name in modes()}
            for name in available()
        ],
        "keys": [
            {"key": path, "schema": described(one.field), "flag": one.flag}
            for path, one in flags.flagged().items()
        ],
    }

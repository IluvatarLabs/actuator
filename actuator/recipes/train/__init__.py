"""``actuator train``: the recipe a command asks for, and what a recipe file leaves out."""

from __future__ import annotations

import importlib
from typing import Any

_HOMES = {
    "render": (
        "EXAMPLE",
        "GOALS",
        "GOAL_WORDS",
        "RECIPE_FILENAME",
        "as_yaml",
        "example",
        "heading",
    ),
    "compile": ("Compiled", "compile_train"),
    "draft": ("complete",),
}


def __getattr__(name: str) -> Any:
    for module, lent in _HOMES.items():
        if name in lent:
            return getattr(importlib.import_module(f"{__name__}.{module}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

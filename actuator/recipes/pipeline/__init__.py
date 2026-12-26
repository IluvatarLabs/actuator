"""Running a recipe: one training run, or the blocks of a ``steps:`` recipe in order.

A name loads the module that has it on first use, lightest first, so reading a constant here never
loads the runner or its blocks.
"""

from __future__ import annotations

import importlib
from typing import Any

importlib.import_module("actuator.recipes.blocks")  # names the function behind each step kind

_MODULES = (
    "actuator.recipes.pipeline.types",
    "actuator.io.checkpoints",
    "actuator.recipes.pipeline.heldout",
    "actuator.recipes.pipeline.validate",
    "actuator.recipes.blocks.measure",
    "actuator.recipes.blocks.weights",
    "actuator.recipes.pipeline.training",
    "actuator.recipes.pipeline.runtime",
)


def __getattr__(name: str) -> Any:
    if f"{__name__}.{name}" in _MODULES:
        return importlib.import_module(f"{__name__}.{name}")
    for module in () if name.startswith("__") else _MODULES:
        found = vars(importlib.import_module(module))
        if name in found:
            return found[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""Recipes: schema, catalog lookup, and unified 1-process execution pipeline."""

from __future__ import annotations

import importlib
from typing import Any

_HOMES = {
    "ApplianceRecipe": "schema",
    "PipelineResult": "pipeline",
    "fetch_catalog": "catalog",
    "list_catalog": "catalog",
    "load_recipe": "schema",
    "parse_recipe": "schema",
    "run_pipeline": "pipeline",
}
__all__ = sorted(_HOMES)


def __getattr__(name: str) -> Any:
    if name not in _HOMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{_HOMES[name]}"), name)

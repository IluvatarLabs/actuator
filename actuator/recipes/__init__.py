"""Recipes: schema, catalog lookup, and unified 1-process execution pipeline."""

from __future__ import annotations

from actuator.recipes.catalog import fetch_catalog, list_catalog
from actuator.recipes.pipeline import PipelineResult, run_pipeline
from actuator.recipes.schema import ApplianceRecipe, load_recipe, parse_recipe

__all__ = [
    "ApplianceRecipe",
    "PipelineResult",
    "fetch_catalog",
    "list_catalog",
    "load_recipe",
    "parse_recipe",
    "run_pipeline",
]

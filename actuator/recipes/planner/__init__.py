# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Iluvatar Labs

"""Apache-2.0 Core pipeline planner: block catalog, pre-parse ordering, and round-trip edits.

Pure Core module derived strictly from ``actuator.recipes.{contracts,stages,compat,optimizers}``
with zero imports from ``actuator.server``, ``torch``, ``mlx``, ``transformers``, or ``trl``.
"""

from __future__ import annotations

from actuator.recipes.planner.catalog import (
    BlockDescriptor,
    FieldDescriptor,
    STANDALONE_ONLY_KINDS,
    build_block_catalog,
)
from actuator.recipes.planner.order import analyze_pipeline_order
from actuator.recipes.planner.plan import (
    dry_compile_training_steps,
    plan_pipeline_document,
    pydantic_error_findings,
)
from actuator.recipes.planner.roundtrip import (
    COMMENTS_POLICY,
    apply_pipeline_edits,
    extract_leading_comments,
    extract_pipeline_doc,
    normalize_steps_enabled,
    rename_step_id,
    reorder_pipeline_doc,
    serialize_pipeline_yaml,
    step_enabled,
    unique_step_id,
)

__all__ = [
    "COMMENTS_POLICY",
    "STANDALONE_ONLY_KINDS",
    "BlockDescriptor",
    "FieldDescriptor",
    "analyze_pipeline_order",
    "apply_pipeline_edits",
    "build_block_catalog",
    "dry_compile_training_steps",
    "extract_leading_comments",
    "extract_pipeline_doc",
    "normalize_steps_enabled",
    "plan_pipeline_document",
    "pydantic_error_findings",
    "rename_step_id",
    "reorder_pipeline_doc",
    "serialize_pipeline_yaml",
    "step_enabled",
    "unique_step_id",
]

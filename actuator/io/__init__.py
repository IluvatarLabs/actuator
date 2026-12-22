"""Canonical pure-stdlib atomic I/O, strict JSONL, and checkpoint integrity primitives."""

from __future__ import annotations

from actuator.io.atomic import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    iter_jsonl_lines,
    iter_jsonl_lines_numbered,
    iter_jsonl_text,
    iter_jsonl_text_numbered,
)
from actuator.io.checkpoints import (
    checkpoint_problem,
    is_fsdp_checkpoint,
    is_torch_archive_whole,
    random_state_ranks,
    refuse_unresumable,
    safetensors_tensors,
    whole_checkpoint,
)

__all__ = [
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_jsonl",
    "atomic_write_text",
    "checkpoint_problem",
    "is_fsdp_checkpoint",
    "is_torch_archive_whole",
    "iter_jsonl_lines",
    "iter_jsonl_lines_numbered",
    "iter_jsonl_text",
    "iter_jsonl_text_numbered",
    "random_state_ranks",
    "refuse_unresumable",
    "safetensors_tensors",
    "whole_checkpoint",
]

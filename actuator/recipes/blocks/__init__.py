"""Lazy registration of all built-in modular pipeline block executors.

Importing this package stores ``'module.path:callable'`` strings in
:mod:`actuator.recipes.contracts` without importing any heavy ML/runtime dependencies.
"""

from __future__ import annotations

from actuator.recipes.contracts import register_block
from actuator.recipes.stages import TRAINING_RECIPE_KINDS

_BUILTIN_BLOCK_PATHS: dict[str, str] = {
    "acl_filter": "actuator.recipes.blocks.data_prep:run_acl_filter",
    "company_brain": "actuator.recipes.blocks.data_prep:run_company_brain",
    "task_synth": "actuator.recipes.blocks.data_prep:run_task_synth",
    "verifier_hygiene": "actuator.recipes.blocks.data_prep:run_verifier_hygiene",
    "qualify": "actuator.recipes.blocks.data_prep:run_qualify",
    "trace_repair": "actuator.recipes.blocks.traces:run_trace_repair",
    "trace_sft": "actuator.recipes.blocks.traces:run_trace_sft",
    "skillopt_sleep": "actuator.recipes.blocks.traces:run_skillopt_sleep",
    "abliterate": "actuator.recipes.blocks.surgery:run_abliterate_step",
    "harness_refine": "actuator.recipes.blocks.harness_ops:run_harness_refine",
    "coopt": "actuator.recipes.blocks.harness_ops:run_coopt",
    "eval_harness": "actuator.recipes.blocks.harness_ops:run_eval_harness",
    "soft_prompt_compose": "actuator.recipes.blocks.compose:run_soft_prompt_compose",
    "lora_soup": "actuator.recipes.blocks.compose:run_adapter_compose",
    "super_adapter": "actuator.recipes.blocks.compose:run_adapter_compose",
    "mergekit": "actuator.recipes.blocks.compose:run_mergekit",
    "bundle": "actuator.recipes.blocks.delivery:run_bundle",
    "export": "actuator.recipes.blocks.delivery:run_export",
    "merge_base": "actuator.recipes.blocks.transform:run_merge_base",
    "convert": "actuator.recipes.blocks.transform:run_convert",
    "rotate": "actuator.recipes.blocks.transform:run_rotate",
    "prune_moe": "actuator.recipes.blocks.transform:run_prune_moe",
    "recover_eora": "actuator.recipes.blocks.transform:run_recover_eora",
    "kernel_opt": "actuator.recipes.blocks.transform:run_kernel_opt",
    "quantize": "actuator.recipes.blocks.quantize:run_quantize",
    "eval_heldout": "actuator.recipes.blocks.eval_blocks:run_eval_heldout",
    "eval_safety": "actuator.recipes.blocks.eval_blocks:run_eval_safety",
    "eval_epistemic": "actuator.recipes.blocks.eval_blocks:run_eval_epistemic",
    "eval_quantized": "actuator.recipes.blocks.eval_blocks:run_eval_quantized",
    **{k: "actuator.recipes.blocks.train_step:run_training_block" for k in TRAINING_RECIPE_KINDS},
}

_REGISTERED = False


def register_builtin_blocks(*, force: bool = False) -> None:
    """Register lazy module paths for every built-in executable block kind."""
    global _REGISTERED
    if _REGISTERED and not force:
        return
    for kind, path in _BUILTIN_BLOCK_PATHS.items():
        register_block(kind, path, replace=True)
    _REGISTERED = True


__all__ = ["register_builtin_blocks"]

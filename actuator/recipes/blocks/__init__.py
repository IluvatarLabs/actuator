"""Which function runs each kind of pipeline step. Nothing is imported until a step runs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from actuator.recipes.registry import register_block
from actuator.recipes.stages import TRAINING_RECIPE_KINDS

# Every training kind shares one block, except ``abliterate``, which edits weights.
_BUILTIN_BLOCK_PATHS: dict[str, str] = {
    **dict.fromkeys(TRAINING_RECIPE_KINDS, "train_step:run_training"),
    "abliterate": "transform:run_abliterate",
    "acl_filter": "data_prep:run_acl_filter",
    "bundle": "delivery:run_bundle",
    "calibrate_sparse_attention": "transform:run_calibrate_sparse_attention",
    "company_brain": "data_prep:run_company_brain",
    "convert": "transform:run_convert",
    "coopt": "coopt:run_coopt",
    "eval_epistemic": "eval_blocks:run_audit",
    "eval_harness": "coopt:run_eval_harness",
    "eval_heldout": "eval_blocks:run_eval_heldout",
    "eval_quantized": "eval_blocks:run_eval_quantized",
    "eval_safety": "eval_blocks:run_audit",
    "export": "delivery:run_export",
    "harness_refine": "harness:run_harness_refine",
    "kernel_opt": "transform:run_kernel_opt",
    "lora_soup": "transform:run_adapter_compose",
    "merge_base": "transform:run_merge_base",
    "mergekit": "transform:run_mergekit",
    "prune_moe": "transform:run_prune_moe",
    "qualify": "data_prep:run_qualify",
    "quantize": "delivery:run_quantize",
    "recover_eora": "transform:run_recover_eora",
    "rotate": "transform:run_rotate",
    "skillopt_sleep": "traces:run_skillopt_sleep",
    "soft_prompt_compose": "transform:run_soft_prompt_compose",
    "super_adapter": "transform:run_adapter_compose",
    "task_synth": "data_prep:run_task_synth",
    "trace_repair": "traces:run_trace_repair",
    "trace_sft": "traces:run_trace_sft",
    "verifier_hygiene": "data_prep:run_verifier_hygiene",
}

# What a step leaves of the model it is given. A verdict about a model holds for the ``same`` one:
# merged into its own base, or written in another format. One that was trained, mixed, edited or cut
# is ``new`` and needs a verdict of its own. The rest make data, skills, kernels or verdicts.
MODEL_AFTER: dict[str, str] = {
    **dict.fromkeys(("bundle", "export", "merge_base", "quantize"), "same"),
    **dict.fromkeys(TRAINING_RECIPE_KINDS, "new"),
    **dict.fromkeys(("convert", "coopt", "lora_soup", "mergekit", "prune_moe"), "new"),
    **dict.fromkeys(("recover_eora", "rotate", "soft_prompt_compose", "super_adapter"), "new"),
    "trace_sft": "new",
    **dict.fromkeys(("acl_filter", "company_brain", "qualify", "task_synth"), "none"),
    **dict.fromkeys(
        (
            "calibrate_sparse_attention",
            "harness_refine",
            "kernel_opt",
            "skillopt_sleep",
            "trace_repair",
        ),
        "none",
    ),
    **dict.fromkeys(("eval_epistemic", "eval_harness", "eval_heldout", "eval_quantized"), "none"),
    **dict.fromkeys(("eval_safety", "verifier_hygiene"), "none"),
}
# Settings with which an export cuts the model as well.
_CUTS = ("prune_experts", "trim_vocab")


def same_model(kind: str, config: Mapping[str, Any]) -> bool:
    """Whether a verdict about the model a step was given also holds for what it makes of it."""
    return MODEL_AFTER.get(kind) == "same" and not any(config.get(cut) for cut in _CUTS)


for _kind, _path in _BUILTIN_BLOCK_PATHS.items():
    register_block(_kind, f"{__name__}.{_path}", replace=True)

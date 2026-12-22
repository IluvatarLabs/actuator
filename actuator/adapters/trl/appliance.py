"""The appliance's TRL backend facade: trainer assembly, preflight checks, and single-process runs.

Everything touching torch/TRL stays behind ``adapters/`` so ``recipes/`` and ``cli/`` keep
zero-torch import purity. Implementation is modularized across ``_appliance_*.py`` submodules
and re-exported explicitly here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.trl._appliance_build import (
    CHECKPOINTS_DIR,
    LIGER_KERNELS_OFF,
    MAX_LENGTH,
    SFT_LIGER_KERNELS,
    build_trainer,
    train_kwargs,
    trainer_arguments,
)
from actuator.adapters.trl._appliance_chat import (
    _holds_reasoning as _holds_reasoning,
    _kept_as_written as _kept_as_written,
    _say_templated as _say_templated,
    _scan_chat_reasoning as _scan_chat_reasoning,
    as_written,
    beginning_of_text,
    frames_as_chat,
    has_chat_template,
    reads_thinking,
    template_frame,
    template_source,
    thinking_setting,
    trained_as_chat,
    trains_at_default,
    written_with,
)
from actuator.adapters.trl._appliance_data import (
    VLM_SUPPORTED_KINDS,
    _classes as _classes,
    _normalize_vlm_image_columns as _normalize_vlm_image_columns,
    coerce_dataclass_scalars,
    dev_dataset_for,
    has_image_columns,
    is_vlm_config,
    load_dataset_for,
    resolve_vlm_loaders,
    synced_to_vllm,
)
from actuator.adapters.trl._appliance_eval import (
    _run_trajectory_integrity_audit as _run_trajectory_integrity_audit,
    heldout_bits_per_byte,
)
from actuator.adapters.trl._appliance_load import (
    _dequantized as _dequantized,
    _is_packed_gguf_recipe as _is_packed_gguf_recipe,
    _model_options as _model_options,
    _stored_4bit as _stored_4bit,
    _tokenizer as _tokenizer,
    expandable_segments_on,
    experts_held,
    merged_dtype,
)
from actuator.adapters.trl._appliance_qat import QAT_SCHEMES
from actuator.adapters.trl._appliance_refuse import refuse_unavailable
from actuator.adapters.trl._appliance_run import _run_single_process_impl, _SingleProcessRunCfg
from actuator.adapters.trl._appliance_runtime import (
    PADDING_FREE_ATTENTION,
    _actgra_config_for as _actgra_config_for,
    appliance_device,
    appliance_dtype,
    cuda_levers_unavailable,
    fsdp_offloaded,
    launch_engine,
    launch_read_back,
    launched_processes,
    liger_unavailable,
    padding_free_unavailable,
    passthrough_problem,
    rank0_loading,
    resolve_vllm_weight_sharing,
)
from actuator.adapters.trl._appliance_save import (
    MAX_NEW_TOKENS,
    discard_scratch,
    gather_adapter,
    gather_sharded,
    generate_with,
    place,
    probe_score_callback,
    quiet_backend_logging,
    run_profile,
    saved_dir,
)
from actuator.probes import ProbePack
from actuator.recipes.schema import ApplianceRecipe

__all__ = [
    "CHECKPOINTS_DIR",
    "LIGER_KERNELS_OFF",
    "MAX_LENGTH",
    "MAX_NEW_TOKENS",
    "PADDING_FREE_ATTENTION",
    "QAT_SCHEMES",
    "SFT_LIGER_KERNELS",
    "VLM_SUPPORTED_KINDS",
    "appliance_device",
    "appliance_dtype",
    "as_written",
    "beginning_of_text",
    "build_trainer",
    "coerce_dataclass_scalars",
    "cuda_levers_unavailable",
    "dev_dataset_for",
    "discard_scratch",
    "expandable_segments_on",
    "experts_held",
    "frames_as_chat",
    "fsdp_offloaded",
    "gather_adapter",
    "gather_sharded",
    "generate_with",
    "has_chat_template",
    "has_image_columns",
    "heldout_bits_per_byte",
    "is_vlm_config",
    "launch_engine",
    "launch_read_back",
    "launched_processes",
    "liger_unavailable",
    "load_dataset_for",
    "merged_dtype",
    "padding_free_unavailable",
    "passthrough_problem",
    "place",
    "probe_score_callback",
    "quiet_backend_logging",
    "rank0_loading",
    "reads_thinking",
    "refuse_unavailable",
    "resolve_vllm_weight_sharing",
    "resolve_vlm_loaders",
    "run_profile",
    "run_single_process",
    "saved_dir",
    "synced_to_vllm",
    "template_frame",
    "template_source",
    "thinking_setting",
    "train_kwargs",
    "trained_as_chat",
    "trainer_arguments",
    "trains_at_default",
    "written_with",
]


def run_single_process(
    recipe: ApplianceRecipe,
    *,
    run_dir: Path,
    eval_mode: str = "fast",
    export_mode: str = "adapter",
    strict_gate: bool = False,
    canary: bool | str | Sequence[str] = False,
    safety_audit: bool = False,
    epistemic: bool = False,
    judge: str | None = None,
    heldout_plan: Mapping[str, Any] | None = None,
    packs: Mapping[str, ProbePack] | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Unified 1-process training, in-process Verdict, and artifact save."""
    return _run_single_process_impl(
        recipe,
        _SingleProcessRunCfg(
            run_dir=run_dir,
            eval_mode=eval_mode,
            export_mode=export_mode,
            strict_gate=strict_gate,
            canary=canary,
            safety_audit=safety_audit,
            epistemic=epistemic,
            judge=judge,
            heldout_plan=heldout_plan,
            packs=dict(packs or {}),
            verbose=verbose,
        ),
    )

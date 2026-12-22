"""Generic pre-download memory estimation, LoRA target filtering, and envelope validation."""

from __future__ import annotations

from actuator.recipes.memory.config_io import _config_json as _config_json
from actuator.recipes.memory.config_io import downloaded, read_config
from actuator.recipes.memory.describe import (
    MLX_LOW,
    basis,
    describe,
    low_keys,
    low_memory,
    settings_of,
    summary,
    toggles,
    train_default_settings,
)
from actuator.recipes.memory.describe import (
    _estimated as _estimated,
)
from actuator.recipes.memory.envelope import validate_init_adapter_envelope
from actuator.recipes.memory.estimate import (
    checkpoint_dtype,
    estimate,
    estimate_harness_memory,
    fit_batch,
    outside,
    weights,
)
from actuator.recipes.memory.lora_targets import (
    MLP_NAMES,
    SHARED_BACKBONE_TARGET,
    all_linear,
    experts_adapted,
    freezes_moe_router,
    is_excluded_lora_target_name,
    is_moe_router_name,
    is_routed_expert_name,
    is_shared_backbone_targets,
    resolve_shared_backbone_modules,
    shared_backbone_linear,
)
from actuator.recipes.memory.lora_targets import (
    _is_linear_like_module as _is_linear_like_module,
)
from actuator.recipes.memory.lora_targets import (
    _matches_exclude_modules as _matches_exclude_modules,
)
from actuator.recipes.memory.types import (
    _GGUF_META as _GGUF_META,
)
from actuator.recipes.memory.types import (
    AFFINE4_BYTES,
    DISTILL_BYTES,
    FSDP2_UNEXPLAINED,
    FULL_LOGITS,
    FUSE_SHARD,
    GIB,
    LOSS_CHUNK,
    METHOD_LOGITS,
    MLX_OVERHEAD,
    MPS_LEFT,
    MXFP4_BYTES,
    NF4_BYTES,
    OVERHEAD,
    SELF_DISTILL_BYTES,
    Estimate,
    HarnessMemoryEstimate,
    Settings,
    Share,
    Unavailable,
    as_loaded,
    bitsandbytes_4bit,
    least_batch,
    refittable,
    share,
    stored_quantization,
)
from actuator.recipes.memory.types import (
    _extract_shape as _extract_shape,
)
from actuator.recipes.memory.types import (
    _Offline as _Offline,
)

__all__ = [
    "AFFINE4_BYTES",
    "DISTILL_BYTES",
    "FSDP2_UNEXPLAINED",
    "FULL_LOGITS",
    "FUSE_SHARD",
    "GIB",
    "LOSS_CHUNK",
    "METHOD_LOGITS",
    "MLP_NAMES",
    "MLX_LOW",
    "MLX_OVERHEAD",
    "MPS_LEFT",
    "MXFP4_BYTES",
    "NF4_BYTES",
    "OVERHEAD",
    "SELF_DISTILL_BYTES",
    "SHARED_BACKBONE_TARGET",
    "Estimate",
    "HarnessMemoryEstimate",
    "Settings",
    "Share",
    "Unavailable",
    "all_linear",
    "as_loaded",
    "basis",
    "bitsandbytes_4bit",
    "checkpoint_dtype",
    "describe",
    "downloaded",
    "estimate",
    "estimate_harness_memory",
    "experts_adapted",
    "fit_batch",
    "freezes_moe_router",
    "is_excluded_lora_target_name",
    "is_moe_router_name",
    "is_routed_expert_name",
    "is_shared_backbone_targets",
    "least_batch",
    "low_keys",
    "low_memory",
    "outside",
    "read_config",
    "refittable",
    "resolve_shared_backbone_modules",
    "settings_of",
    "share",
    "shared_backbone_linear",
    "stored_quantization",
    "summary",
    "toggles",
    "train_default_settings",
    "validate_init_adapter_envelope",
    "weights",
]

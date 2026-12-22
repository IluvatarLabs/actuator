"""Hardware detection, fit estimation, vLLM checks, and recipe hardware requirements."""

from __future__ import annotations

from actuator.recipes.hardware.detect import (
    _GIB as _GIB,
)
from actuator.recipes.hardware.detect import (
    _MAC_ROOM as _MAC_ROOM,
)
from actuator.recipes.hardware.detect import (
    _WORDS as _WORDS,
)
from actuator.recipes.hardware.detect import (
    GPU,
    Machine,
    apply_vram_cap_gib,
    detect,
    home,
    host_memory,
    mac_available_memory,
    mac_room,
    other_gpu_accelerator,
    placement_memory,
    processor_bfloat16,
    spill_bound,
    training_cards,
    vram_limit_gib,
)
from actuator.recipes.hardware.detect import (
    _parse_compute_cap as _parse_compute_cap,
)
from actuator.recipes.hardware.detect import (
    _parse_vm_stat_available as _parse_vm_stat_available,
)
from actuator.recipes.hardware.detect import (
    _visible as _visible,
)
from actuator.recipes.hardware.fit import (
    SERVER_VLLM_SHARE,
    TRL_VLLM_SHARE,
    UNSLOTH_VLLM_SHARE,
    Fit,
    colocated_share,
    default_model,
    fits,
    judge,
    vllm_4bit_unavailable,
    vllm_fits,
    vllm_harness_fits,
)
from actuator.recipes.hardware.fit import (
    _listed as _listed,
)
from actuator.recipes.hardware.fit import (
    _parsed as _parsed,
)
from actuator.recipes.hardware.fit import (
    _spec as _spec,
)
from actuator.recipes.hardware.requirements import (
    _cuda_only_settings as _cuda_only_settings,
)
from actuator.recipes.hardware.requirements import (
    _extract_hardware_fields as _extract_hardware_fields,
)
from actuator.recipes.hardware.requirements import (
    _extract_single_hardware_fields as _extract_single_hardware_fields,
)
from actuator.recipes.hardware.requirements import (
    _is_cuda_only_optim as _is_cuda_only_optim,
)
from actuator.recipes.hardware.requirements import (
    cuda_only_recipe_refusal,
    hardware_recipe_refusal,
    recipe_hardware_requirement,
)

__all__ = [
    "GPU",
    "SERVER_VLLM_SHARE",
    "TRL_VLLM_SHARE",
    "UNSLOTH_VLLM_SHARE",
    "Fit",
    "Machine",
    "apply_vram_cap_gib",
    "colocated_share",
    "cuda_only_recipe_refusal",
    "default_model",
    "detect",
    "fits",
    "hardware_recipe_refusal",
    "home",
    "host_memory",
    "judge",
    "mac_available_memory",
    "mac_room",
    "other_gpu_accelerator",
    "placement_memory",
    "processor_bfloat16",
    "recipe_hardware_requirement",
    "spill_bound",
    "training_cards",
    "vllm_4bit_unavailable",
    "vllm_fits",
    "vllm_harness_fits",
    "vram_limit_gib",
]

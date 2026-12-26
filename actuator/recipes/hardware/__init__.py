"""This computer: its GPUs and memory, and whether a run fits them."""

from actuator.recipes.hardware.detect import (
    Machine as Machine,
    cards as cards,
    detect as detect,
    home as home,
    host_memory as host_memory,
    other_gpu_accelerator as other_gpu_accelerator,
    placement_memory as placement_memory,
    processor_bfloat16 as processor_bfloat16,
    spill_bound as spill_bound,
    vram_limit_gib as vram_limit_gib,
)
from actuator.recipes.hardware.fit import (
    SERVER_VLLM_SHARE as SERVER_VLLM_SHARE,
    Fit as Fit,
    Way as Way,
    default_model as default_model,
    fit as fit,
    fits as fits,
    listed as listed,
    pinned as pinned,
)

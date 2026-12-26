"""What a run takes in memory, told before the download; LoRA target names; earlier adapters."""

from actuator.recipes.gguf_header import _GGUF_META as _GGUF_META
from actuator.recipes.memory.adapter import (
    adapter_shape as adapter_shape,
    check_earlier_adapter as check_earlier_adapter,
    refuse_other as refuse_other,
)
from actuator.recipes.memory.estimate import (
    GIB as GIB,
    OVERHEAD as OVERHEAD,
    checkpoint_dtype as checkpoint_dtype,
    describe as describe,
    estimate as estimate,
    outside as outside,
    share as share,
    summary as summary,
    weights as weights,
)
from actuator.recipes.memory.layout import (
    downloaded as downloaded,
    read_config as read_config,
    stored_quantization as stored_quantization,
)
from actuator.recipes.memory.lora_targets import (
    _is_linear_like_module as _is_linear_like_module,
    all_linear as all_linear,
    experts_adapted as experts_adapted,
    freezes_moe_router as freezes_moe_router,
    is_excluded_lora_target_name as is_excluded_lora_target_name,
    is_moe_router_name as is_moe_router_name,
    is_shared_backbone_targets as is_shared_backbone_targets,
    resolve_shared_backbone_modules as resolve_shared_backbone_modules,
)
from actuator.recipes.memory.settings import Load as Load, load as load
from actuator.recipes.traits import Unavailable as Unavailable

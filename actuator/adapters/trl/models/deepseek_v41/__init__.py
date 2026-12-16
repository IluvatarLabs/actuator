"""Clean-room Hugging Face-compatible DeepSeek-V4.1 (Flash-1214) implementation."""

from __future__ import annotations

from actuator.adapters.trl.models.deepseek_v41.configuration_deepseek_v41 import (
    DeepseekV41Config,
)
from actuator.adapters.trl.models.deepseek_v41.modeling_deepseek_v41 import (
    DeepseekV41ForCausalLM,
    DeepseekV41Model,
    register_deepseek_v41,
)

__all__ = [
    "DeepseekV41Config",
    "DeepseekV41ForCausalLM",
    "DeepseekV41Model",
    "register_deepseek_v41",
]

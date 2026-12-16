"""Clean-room Hugging Face-compatible model definitions bundled with Actuator."""

from __future__ import annotations

from actuator.adapters.trl.models.deepseek_v41 import (
    DeepseekV41Config,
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

"""What the fast path has to know about a model family that its modules do not show."""

from __future__ import annotations

from typing import Any

PRE_NORM = frozenset({"llama", "mistral", "qwen2", "qwen3"})
"""Families in which every norm's output feeds the block after it and nothing else."""
GATED_MLP = PRE_NORM | {"qwen3_5_text", "gemma4_text"}
"""Families in which nothing but the MLP reads the MLP's input."""

ASIDE: dict[str, dict[str, str]] = {
    "qwen3_5_text": {
        "stack": "its Gated DeltaNet layers mix positions by convolution and recurrence rather than uniform attention",
    },
    "gemma4_text": {
        "layer": "its decoder layers differ in attention window and KV sharing",
        "stack": "most of its layers attend within a sliding window",
    },
    "gpt_oss": {
        "mlp": "its MLP routes tokens to experts rather than a dense gated MLP",
        "layer": "its decoder layers differ in attention window",
        "stack": "its attention adds learned sinks and alternates sliding-window layers",
    },
}


def family(config: Any) -> str:
    """The ``model_type`` of the text decoder."""
    if isinstance(config, dict):
        text = config.get("text_config") or {}
        return str(text.get("model_type") or config.get("model_type", ""))
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    return str(getattr(text, "model_type", ""))

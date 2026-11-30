"""The model families Actuator's own engine knows, one row each, and the key a model is found by.

A family's row names, for each part of the fast path bound to a model's classes, the class that
part recognises (``fused_lora``: the gated MLP and the attention module whose projections it
fuses; ``compile_layers``: the decoder layer; ``fast_attention``: the decoder stack whose forward
it routes; ``fused_norm``: the RMSNorm), and the transformers module that defines them. A part
finds its classes by that module and name, wherever the loaded model holds them: inside a causal
language model, or inside an image-text model whose text decoder is nested. A column that is
``None`` is a part that has nothing of its own for that family; :data:`ASIDE` says why, in one
clause, and the part's report carries the clause. A model of a family outside the table trains
with transformers' and PEFT's own code wherever a part is bound to its classes, as it does on
every other library's kernels.

This module imports nothing but the standard library, so it can be read where transformers is
not installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["ASIDE", "FAMILIES", "Family", "family"]


@dataclass(frozen=True)
class Family:
    """One family's classes, by name, as the fast path's parts recognise them, and the
    transformers module that defines them. ``None``: that part has nothing of its own for this
    family and stands aside with its reason."""

    module: str
    mlp: str | None
    attention: str | None
    layer: str | None
    stack: str | None
    norm: str | None


FAMILIES: dict[str, Family] = {
    "llama": Family(
        module="transformers.models.llama.modeling_llama",
        mlp="LlamaMLP",
        attention="LlamaAttention",
        layer="LlamaDecoderLayer",
        stack="LlamaModel",
        norm="LlamaRMSNorm",
    ),
    "mistral": Family(
        module="transformers.models.mistral.modeling_mistral",
        mlp="MistralMLP",
        attention="MistralAttention",
        layer="MistralDecoderLayer",
        stack="MistralModel",
        norm="MistralRMSNorm",
    ),
    "qwen2": Family(
        module="transformers.models.qwen2.modeling_qwen2",
        mlp="Qwen2MLP",
        attention="Qwen2Attention",
        layer="Qwen2DecoderLayer",
        stack="Qwen2Model",
        norm="Qwen2RMSNorm",
    ),
    "qwen3": Family(
        module="transformers.models.qwen3.modeling_qwen3",
        mlp="Qwen3MLP",
        attention="Qwen3Attention",
        layer="Qwen3DecoderLayer",
        stack="Qwen3Model",
        norm="Qwen3RMSNorm",
    ),
    "qwen3_5_text": Family(
        module="transformers.models.qwen3_5.modeling_qwen3_5",
        mlp="Qwen3_5MLP",
        attention="Qwen3_5Attention",
        layer=None,
        stack=None,
        norm="Qwen3_5RMSNorm",
    ),
    "gemma4_text": Family(
        module="transformers.models.gemma4.modeling_gemma4",
        mlp="Gemma4TextMLP",
        attention="Gemma4TextAttention",
        layer=None,
        stack=None,
        norm="Gemma4RMSNorm",
    ),
    "gpt_oss": Family(
        module="transformers.models.gpt_oss.modeling_gpt_oss",
        mlp=None,
        attention="GptOssAttention",
        layer=None,
        stack=None,
        norm="GptOssRMSNorm",
    ),
}
"""A family's key (:func:`family`) to its classes."""

ASIDE: dict[str, dict[str, str]] = {
    "qwen3_5_text": {
        "layer": (
            "its decoder layers are of two kinds, a Gated DeltaNet or an attention block "
            "(transformers 5.15.1 models/qwen3_5/modeling_qwen3_5.py:744-748, read at "
            ":767-783), so they do not share the one compiled graph a region is written for"
        ),
        "stack": (
            "its Gated DeltaNet layers mix positions by a short convolution and a recurrence, "
            "never call the attention function, and run in transformers' own code without a "
            "packed row's boundaries (modeling_qwen3_5.py:219-239, :470-476, :515, :528)"
        ),
    },
    "gemma4_text": {
        "layer": (
            "its decoder layers differ in attention window and key-value sharing (transformers "
            "5.15.1 models/gemma4/modeling_gemma4.py:1174-1175, :1187, read at :1240, :1258, "
            ":1273), so they do not share the one compiled graph a region is written for"
        ),
        "stack": (
            "most of its layers attend within a sliding window (modeling_gemma4.py:1175, "
            ":1273), which neither the causal route nor the packed-row kernel computes"
        ),
    },
    "gpt_oss": {
        "mlp": (
            "its MLP sends each token to experts a router chooses (transformers 5.15.1 "
            "models/gpt_oss/modeling_gpt_oss.py:134-146), not through the gated MLP the fused "
            "functions compute"
        ),
        "layer": (
            "its decoder layers differ in attention window (modeling_gpt_oss.py:292, read at "
            ":328), so they do not share the one compiled graph a region is written for"
        ),
        "stack": (
            "its attention adds a learned sink to every softmax and every other layer attends "
            "within a sliding window (modeling_gpt_oss.py:251-252, :292-293, :328-329), neither "
            "of which the attention routes compute"
        ),
    },
}
"""For a family whose column in :data:`FAMILIES` is ``None``, keyed by the column's name: why that
part stands aside, the family's arithmetic or structure the part does not compute, in one clause.
Adding a family is its row here and, for each column it leaves ``None``, its clause."""


def family(config: Any) -> str:
    """The key of the family a transformers configuration belongs to: the model type of its text
    decoder, ``config.get_text_config().model_type``.

    One checkpoint reports different model types by how it is loaded, and the key must be the
    same for all of them. A Qwen3.5 checkpoint declares ``qwen3_5``; ``AutoModelForCausalLM``
    loads one as ``Qwen3_5ForCausalLM`` with its text configuration (transformers 5.15.1
    ``models/auto/auto_factory.py:388-396``, in ``from_pretrained``), which reports
    ``qwen3_5_text`` (``models/qwen3_5/configuration_qwen3_5.py:56``), while its image-text class
    keeps the configuration that reports ``qwen3_5`` (``:170``). ``PreTrainedConfig.get_text_config``
    (``configuration_utils.py:1302``) returns the text section of a composite configuration and
    the configuration itself otherwise, so this gives one key for the checkpoint's configuration,
    for the text model and for the image-text model: ``qwen3_5_text``, ``gemma4_text``,
    ``gpt_oss``, ``llama``, ``mistral``, ``qwen2`` and ``qwen3``.

    A reader that holds a ``config.json`` as a mapping, where transformers may not be imported,
    reads ``config.get("text_config", config)["model_type"]``, which is the same key for every
    family in :data:`FAMILIES`: ``get_text_config`` also knows the section names ``decoder``,
    ``generator`` and ``text_encoder`` (``configuration_utils.py:1322-1345``), and none of these
    families uses one."""
    return config.get_text_config().model_type

"""Modular model compression blocks.

Zero heavy ML imports at package import time: all submodules avoid top-level
``torch`` / ``numpy`` / ``transformers`` / ``peft`` imports and load them lazily
only inside functions that need them.
"""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # Streaming GGUF reader/writer
    "GGMLTypeSpec": ("actuator.compress._gguf_io", "GGMLTypeSpec"),
    "GGML_TYPE_BY_NAME": ("actuator.compress._gguf_io", "GGML_TYPE_BY_NAME"),
    "GGML_TYPE_INFO": ("actuator.compress._gguf_io", "GGML_TYPE_INFO"),
    "GGUFHeader": ("actuator.compress._gguf_io", "GGUFHeader"),
    "GGUFKVEntry": ("actuator.compress._gguf_io", "GGUFKVEntry"),
    "GGUFTensorInfo": ("actuator.compress._gguf_io", "GGUFTensorInfo"),
    "read_gguf_header": ("actuator.compress._gguf_io", "read_gguf_header"),
    "sha256_file": ("actuator.compress._gguf_io", "sha256_file"),
    "splice_u32_kvs": ("actuator.compress._gguf_io", "splice_u32_kvs"),
    "write_gguf_atomic": ("actuator.compress._gguf_io", "write_gguf_atomic"),
    # Physical MoE expert pruning & Wanda MLP width slicing
    "MLPSliceResult": ("actuator.compress.moe_prune", "MLPSliceResult"),
    "MoEPruneResult": ("actuator.compress.moe_prune", "MoEPruneResult"),
    "STOCK_ARRAY_FFN_ARCHS": ("actuator.compress.moe_prune", "STOCK_ARRAY_FFN_ARCHS"),
    "prune_moe_experts": ("actuator.compress.moe_prune", "prune_moe_experts"),
    "rank_mlp_neurons_wanda": ("actuator.compress.moe_prune", "rank_mlp_neurons_wanda"),
    "rank_moe_experts": ("actuator.compress.moe_prune", "rank_moe_experts"),
    "slice_mlp_widths": ("actuator.compress.moe_prune", "slice_mlp_widths"),
    "subset_imatrix_gguf": ("actuator.compress.moe_prune", "subset_imatrix_gguf"),
    # Structural cut quality judge (KLD against unpruned source GGUF)
    "JudgeText": ("actuator.compress.structural_judge", "JudgeText"),
    "OK_KLD": ("actuator.compress.structural_judge", "OK_KLD"),
    "WRECK_KLD": ("actuator.compress.structural_judge", "WRECK_KLD"),
    "classify_cut": ("actuator.compress.structural_judge", "classify_cut"),
    "default_judge_text": ("actuator.compress.structural_judge", "default_judge_text"),
    "describe_cut": ("actuator.compress.structural_judge", "describe_cut"),
    "judge_text_from_file": ("actuator.compress.structural_judge", "judge_text_from_file"),
    "measure_cut": ("actuator.compress.structural_judge", "measure_cut"),
    "refuse_cut": ("actuator.compress.structural_judge", "refuse_cut"),
    "validate_max_kld": ("actuator.compress.structural_judge", "validate_max_kld"),
    # Rule-P BPE vocabulary trimming (byte-exact copy for kept rows; drops unused vocab)
    "GGUFTokenizer": ("actuator.compress.vocab_trim", "GGUFTokenizer"),
    "PROTECTED_MARKERS": ("actuator.compress.vocab_trim", "PROTECTED_MARKERS"),
    "VocabTrimResult": ("actuator.compress.vocab_trim", "VocabTrimResult"),
    "count_tokens_from_texts": ("actuator.compress.vocab_trim", "count_tokens_from_texts"),
    "read_gguf_tokenizer": ("actuator.compress.vocab_trim", "read_gguf_tokenizer"),
    "rule_p_keep_set": ("actuator.compress.vocab_trim", "rule_p_keep_set"),
    "trim_gguf_vocab": ("actuator.compress.vocab_trim", "trim_gguf_vocab"),
    # Training-free clean-room EoRA recovery adapter (compressed-tensors dense models)
    "DENSE_LORA_QUANT_PROJECTIONS": ("actuator.compress.eora", "DENSE_LORA_QUANT_PROJECTIONS"),
    "EORA_RECEIPT_FILE": ("actuator.compress.eora", "EORA_RECEIPT_FILE"),
    "EORA_SCHEMA": ("actuator.compress.eora", "EORA_SCHEMA"),
    "EoRAResult": ("actuator.compress.eora", "EoRAResult"),
    "compute_eora_factors_numpy": ("actuator.compress.eora", "compute_eora_factors_numpy"),
    "recover_eora": ("actuator.compress.eora", "recover_eora"),
    "verify_eora_binding": ("actuator.compress.eora", "verify_eora_binding"),
    # Speculative draft-head training (EAGLE-3 / MTP via isolated SpecForge venv)
    "DRAFT_HEAD_RECEIPT_FILE": ("actuator.compress.draft_head", "DRAFT_HEAD_RECEIPT_FILE"),
    "DRAFT_HEAD_SCHEMA": ("actuator.compress.draft_head", "DRAFT_HEAD_SCHEMA"),
    "EAGLE3_GGUF_ARCHITECTURES": ("actuator.compress.draft_head", "EAGLE3_GGUF_ARCHITECTURES"),
    "DraftHeadResult": ("actuator.compress.draft_head", "DraftHeadResult"),
    "build_launch_commands": ("actuator.compress.draft_head", "build_launch_commands"),
    "convert_eagle3_to_gguf": ("actuator.compress.draft_head", "convert_eagle3_to_gguf"),
    "draft_head_program": ("actuator.compress.draft_head", "program"),
    "train_draft_head": ("actuator.compress.draft_head", "train_draft_head"),
    # Autonomous verifier-gated Optuna Pareto quantization-config search
    "SEARCH_RECEIPT_FILE": ("actuator.compress.quant_search", "SEARCH_RECEIPT_FILE"),
    "SEARCH_SCHEMA": ("actuator.compress.quant_search", "SEARCH_SCHEMA"),
    "QuantSearchResult": ("actuator.compress.quant_search", "QuantSearchResult"),
    "SearchTrialResult": ("actuator.compress.quant_search", "SearchTrialResult"),
    "compute_pareto_frontier": ("actuator.compress.quant_search", "compute_pareto_frontier"),
    "search_quant_config": ("actuator.compress.quant_search", "search_quant_config"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = target
    module = importlib.import_module(mod_name)
    return getattr(module, attr)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


class _CallableCompressModule(types.ModuleType):
    """Keep ``actuator.compress(...)`` callable after ``actuator.compress.*`` imports."""

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        from actuator import _compress_sdk

        return _compress_sdk(*args, **kwargs)


sys.modules[__name__].__class__ = _CallableCompressModule

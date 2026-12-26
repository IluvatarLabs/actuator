"""Hugging Face ``PretrainedConfig`` for DeepSeek-V4.1 (``deepseek_v41``)."""

from __future__ import annotations

from typing import Any, ClassVar

from transformers.configuration_utils import PretrainedConfig

__all__ = ["DeepseekV41Config"]


def _opt_int_list(val: Any) -> list[int] | None:
    return [int(x) for x in val] if val is not None else None


def _int_list(val: Any) -> list[int]:
    return [int(x) for x in val] if val is not None else []


def _opt_dict(val: Any) -> dict[str, Any] | None:
    return dict(val) if isinstance(val, dict) else None


_TEXT_FIELDS: tuple[tuple[str, Any, Any], ...] = (
    ("vocab_size", 129280, int),
    ("hidden_size", 5120, int),
    ("moe_intermediate_size", 2304, int),
    ("num_hidden_layers", 40, int),
    ("num_attention_heads", 64, int),
    ("num_key_value_heads", 1, int),
    ("head_dim", 512, int),
    ("qk_rope_head_dim", 64, int),
    ("q_lora_rank", 1280, int),
    ("o_lora_rank", 1024, int),
    ("o_groups", 8, int),
    ("hidden_act", "silu", str),
    ("swiglu_limit", 10.0, float),
    ("rms_norm_eps", 1e-20, float),
    ("attention_bias", False, bool),
    ("attention_dropout", 0.0, float),
    ("initializer_range", 0.02, float),
    ("use_cache", True, bool),
    ("tie_word_embeddings", False, bool),
    ("max_position_embeddings", 1048576, int),
    ("rope_theta", 10000.0, float),
    ("rope_scaling", None, _opt_dict),
    ("n_routed_experts", 384, int),
    ("n_shared_experts", 1, int),
    ("num_experts_per_tok", 6, int),
    ("scoring_func", "sqrtsoftplus", str),
    ("topk_method", "noaux_tc", str),
    ("norm_topk_prob", True, bool),
    ("routed_scaling_factor", 1.5, float),
    ("sliding_window", 128, int),
    ("compress_ratios", None, _opt_int_list),
    ("compress_rope_theta", 160000.0, float),
    ("kv_source_layer_ids", None, _int_list),
    ("index_source_layer_ids", None, _int_list),
    ("index_n_heads", 32, int),
    ("index_head_dim", 128, int),
    ("index_topk", 512, int),
    ("candidate_source_layer_id", -1, int),
    ("candidate_topk_blocks", 0, int),
    ("candidate_block_size", 8, int),
    ("hc_mult", 4, int),
    ("hc_sinkhorn_iters", 20, int),
    ("hc_eps", 1e-6, float),
    ("engram_layer_ids", None, _int_list),
    ("engram_num_embeddings", None, _int_list),
    ("engram_max_ngram_size", 4, int),
    ("engram_vocab_size", 16000000, int),
    ("engram_n_heads", 8, int),
    ("engram_head_dim", 256, int),
    ("engram_pad_token_id", 2, int),
    ("engram_compressed_vocab_size", 99092, int),
    ("num_nextn_predict_layers", 0, int),
)
_EXTRA_ENGRAM_FIELDS: tuple[str, ...] = (
    "engram_layer_multipliers",
    "engram_head_offsets",
    "engram_head_vocab_sizes",
    "engram_token_map",
)


class DeepseekV41Config(PretrainedConfig):
    """Configuration class for DeepSeek-V4.1 (MLA + DSA indexer + mHC + 384-expert MoE + Engram)."""

    model_type = "deepseek_v41"
    keys_to_ignore_at_inference: ClassVar[list[str]] = ["past_key_values"]

    def __init__(
        self,
        *,
        intermediate_size: int | None = None,
        bos_token_id: int | None = 0,
        eos_token_id: int | None = 1,
        pad_token_id: int | None = 2,
        text_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        raw: dict[str, Any] = {name: default for name, default, _ in _TEXT_FIELDS}
        for name in list(kwargs):
            if name in raw:
                raw[name] = kwargs.pop(name)
        if isinstance(text_config, dict):
            merged = dict(text_config)
            merged.pop("model_type", None)
            for k, v in merged.items():
                if k in raw:
                    raw[k] = v
                else:
                    kwargs.setdefault(k, v)

        for name, _, caster in _TEXT_FIELDS:
            if name == "tie_word_embeddings":
                continue
            setattr(self, name, caster(raw[name]))

        self.intermediate_size = int(
            intermediate_size if intermediate_size is not None else self.moe_intermediate_size
        )
        self.num_experts = self.n_routed_experts
        if self.compress_ratios is None:
            self.compress_ratios = [0] * self.num_hidden_layers
        for fname in _EXTRA_ENGRAM_FIELDS:
            setattr(self, fname, _opt_int_list(kwargs.pop(fname, None)))

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=bool(raw["tie_word_embeddings"]),
            **kwargs,
        )

    def get_text_config(self, decoder: bool = False) -> DeepseekV41Config:
        del decoder
        return self

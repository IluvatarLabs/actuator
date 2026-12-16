"""Hugging Face ``PretrainedConfig`` for DeepSeek-V4.1 (``deepseek_v41``).

Clean-room Apache-2.0 configuration matching ``deepseek-ai/DeepSeek-V4.1-Flash-1214``
(both flat GGUF-synthesized configs and nested ``text_config`` HF ``config.json`` files).
"""

from __future__ import annotations

from typing import Any, ClassVar

from transformers.configuration_utils import PretrainedConfig

__all__ = ["DeepseekV41Config"]


class DeepseekV41Config(PretrainedConfig):
    """Configuration class for DeepSeek-V4.1 (MLA + DSA indexer + mHC + 384-expert MoE + Engram)."""

    model_type = "deepseek_v41"
    keys_to_ignore_at_inference: ClassVar[list[str]] = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 129280,
        hidden_size: int = 5120,
        moe_intermediate_size: int = 2304,
        intermediate_size: int | None = None,
        num_hidden_layers: int = 40,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 1,
        head_dim: int = 512,
        qk_rope_head_dim: int = 64,
        q_lora_rank: int = 1280,
        o_lora_rank: int = 1024,
        o_groups: int = 8,
        hidden_act: str = "silu",
        swiglu_limit: float = 10.0,
        rms_norm_eps: float = 1e-20,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        use_cache: bool = True,
        tie_word_embeddings: bool = False,
        max_position_embeddings: int = 1048576,
        rope_theta: float = 10000.0,
        rope_scaling: dict[str, Any] | None = None,
        n_routed_experts: int = 384,
        n_shared_experts: int = 1,
        num_experts_per_tok: int = 6,
        scoring_func: str = "sqrtsoftplus",
        topk_method: str = "noaux_tc",
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 1.5,
        sliding_window: int = 128,
        compress_ratios: list[int] | None = None,
        compress_rope_theta: float = 160000.0,
        kv_source_layer_ids: list[int] | None = None,
        index_source_layer_ids: list[int] | None = None,
        index_n_heads: int = 32,
        index_head_dim: int = 128,
        index_topk: int = 512,
        candidate_source_layer_id: int = -1,
        candidate_topk_blocks: int = 0,
        candidate_block_size: int = 8,
        hc_mult: int = 4,
        hc_sinkhorn_iters: int = 20,
        hc_eps: float = 1e-6,
        engram_layer_ids: list[int] | None = None,
        engram_num_embeddings: list[int] | None = None,
        engram_max_ngram_size: int = 4,
        engram_vocab_size: int = 16000000,
        engram_n_heads: int = 8,
        engram_head_dim: int = 256,
        engram_pad_token_id: int = 2,
        engram_compressed_vocab_size: int = 99092,
        # Optional GGUF-sourced engram metadata (precomputed primes/offsets/multipliers)
        engram_layer_multipliers: list[int] | None = None,
        engram_head_offsets: list[int] | None = None,
        engram_head_vocab_sizes: list[int] | None = None,
        engram_token_map: list[int] | None = None,
        num_nextn_predict_layers: int = 0,
        bos_token_id: int | None = 0,
        eos_token_id: int | None = 1,
        pad_token_id: int | None = 2,
        text_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        # Unpack nested HF text_config (e.g. deepseek-ai/DeepSeek-V4.1-Flash-1214/config.json)
        if isinstance(text_config, dict):
            merged = dict(text_config)
            merged.pop("model_type", None)
            local_overrides = {
                "vocab_size": vocab_size,
                "hidden_size": hidden_size,
                "moe_intermediate_size": moe_intermediate_size,
                "num_hidden_layers": num_hidden_layers,
                "num_attention_heads": num_attention_heads,
                "num_key_value_heads": num_key_value_heads,
                "head_dim": head_dim,
                "qk_rope_head_dim": qk_rope_head_dim,
                "q_lora_rank": q_lora_rank,
                "o_lora_rank": o_lora_rank,
                "o_groups": o_groups,
                "hidden_act": hidden_act,
                "swiglu_limit": swiglu_limit,
                "rms_norm_eps": rms_norm_eps,
                "attention_bias": attention_bias,
                "attention_dropout": attention_dropout,
                "initializer_range": initializer_range,
                "use_cache": use_cache,
                "tie_word_embeddings": tie_word_embeddings,
                "max_position_embeddings": max_position_embeddings,
                "rope_theta": rope_theta,
                "rope_scaling": rope_scaling,
                "n_routed_experts": n_routed_experts,
                "n_shared_experts": n_shared_experts,
                "num_experts_per_tok": num_experts_per_tok,
                "scoring_func": scoring_func,
                "topk_method": topk_method,
                "norm_topk_prob": norm_topk_prob,
                "routed_scaling_factor": routed_scaling_factor,
                "sliding_window": sliding_window,
                "compress_ratios": compress_ratios,
                "compress_rope_theta": compress_rope_theta,
                "kv_source_layer_ids": kv_source_layer_ids,
                "index_source_layer_ids": index_source_layer_ids,
                "index_n_heads": index_n_heads,
                "index_head_dim": index_head_dim,
                "index_topk": index_topk,
                "candidate_source_layer_id": candidate_source_layer_id,
                "candidate_topk_blocks": candidate_topk_blocks,
                "candidate_block_size": candidate_block_size,
                "hc_mult": hc_mult,
                "hc_sinkhorn_iters": hc_sinkhorn_iters,
                "hc_eps": hc_eps,
                "engram_layer_ids": engram_layer_ids,
                "engram_num_embeddings": engram_num_embeddings,
                "engram_max_ngram_size": engram_max_ngram_size,
                "engram_vocab_size": engram_vocab_size,
                "engram_n_heads": engram_n_heads,
                "engram_head_dim": engram_head_dim,
                "engram_pad_token_id": engram_pad_token_id,
                "engram_compressed_vocab_size": engram_compressed_vocab_size,
                "num_nextn_predict_layers": num_nextn_predict_layers,
            }
            for k, v in merged.items():
                if k in local_overrides:
                    local_overrides[k] = v
                else:
                    kwargs.setdefault(k, v)
            vocab_size = int(local_overrides["vocab_size"])
            hidden_size = int(local_overrides["hidden_size"])
            moe_intermediate_size = int(local_overrides["moe_intermediate_size"])
            num_hidden_layers = int(local_overrides["num_hidden_layers"])
            num_attention_heads = int(local_overrides["num_attention_heads"])
            num_key_value_heads = int(local_overrides["num_key_value_heads"])
            head_dim = int(local_overrides["head_dim"])
            qk_rope_head_dim = int(local_overrides["qk_rope_head_dim"])
            q_lora_rank = int(local_overrides["q_lora_rank"])
            o_lora_rank = int(local_overrides["o_lora_rank"])
            o_groups = int(local_overrides["o_groups"])
            hidden_act = str(local_overrides["hidden_act"])
            swiglu_limit = float(local_overrides["swiglu_limit"])
            rms_norm_eps = float(local_overrides["rms_norm_eps"])
            attention_bias = bool(local_overrides["attention_bias"])
            attention_dropout = float(local_overrides["attention_dropout"])
            initializer_range = float(local_overrides["initializer_range"])
            use_cache = bool(local_overrides["use_cache"])
            tie_word_embeddings = bool(local_overrides["tie_word_embeddings"])
            max_position_embeddings = int(local_overrides["max_position_embeddings"])
            rope_theta = float(local_overrides["rope_theta"])
            rope_scaling = local_overrides["rope_scaling"]
            n_routed_experts = int(local_overrides["n_routed_experts"])
            n_shared_experts = int(local_overrides["n_shared_experts"])
            num_experts_per_tok = int(local_overrides["num_experts_per_tok"])
            scoring_func = str(local_overrides["scoring_func"])
            topk_method = str(local_overrides["topk_method"])
            norm_topk_prob = bool(local_overrides["norm_topk_prob"])
            routed_scaling_factor = float(local_overrides["routed_scaling_factor"])
            sliding_window = int(local_overrides["sliding_window"])
            compress_ratios = local_overrides["compress_ratios"]
            compress_rope_theta = float(local_overrides["compress_rope_theta"])
            kv_source_layer_ids = local_overrides["kv_source_layer_ids"]
            index_source_layer_ids = local_overrides["index_source_layer_ids"]
            index_n_heads = int(local_overrides["index_n_heads"])
            index_head_dim = int(local_overrides["index_head_dim"])
            index_topk = int(local_overrides["index_topk"])
            candidate_source_layer_id = int(local_overrides["candidate_source_layer_id"])
            candidate_topk_blocks = int(local_overrides["candidate_topk_blocks"])
            candidate_block_size = int(local_overrides["candidate_block_size"])
            hc_mult = int(local_overrides["hc_mult"])
            hc_sinkhorn_iters = int(local_overrides["hc_sinkhorn_iters"])
            hc_eps = float(local_overrides["hc_eps"])
            engram_layer_ids = local_overrides["engram_layer_ids"]
            engram_num_embeddings = local_overrides["engram_num_embeddings"]
            engram_max_ngram_size = int(local_overrides["engram_max_ngram_size"])
            engram_vocab_size = int(local_overrides["engram_vocab_size"])
            engram_n_heads = int(local_overrides["engram_n_heads"])
            engram_head_dim = int(local_overrides["engram_head_dim"])
            engram_pad_token_id = int(local_overrides["engram_pad_token_id"])
            engram_compressed_vocab_size = int(local_overrides["engram_compressed_vocab_size"])
            num_nextn_predict_layers = int(local_overrides["num_nextn_predict_layers"])

        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.intermediate_size = int(
            intermediate_size if intermediate_size is not None else moe_intermediate_size
        )
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        self.q_lora_rank = int(q_lora_rank)
        self.o_lora_rank = int(o_lora_rank)
        self.o_groups = int(o_groups)
        self.hidden_act = str(hidden_act)
        self.swiglu_limit = float(swiglu_limit)
        self.rms_norm_eps = float(rms_norm_eps)
        self.attention_bias = bool(attention_bias)
        self.attention_dropout = float(attention_dropout)
        self.initializer_range = float(initializer_range)
        self.use_cache = bool(use_cache)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.rope_scaling = dict(rope_scaling) if isinstance(rope_scaling, dict) else None

        self.n_routed_experts = int(n_routed_experts)
        self.num_experts = int(n_routed_experts)  # Standard HF/Actuator trait alias
        self.n_shared_experts = int(n_shared_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.scoring_func = str(scoring_func)
        self.topk_method = str(topk_method)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.routed_scaling_factor = float(routed_scaling_factor)

        self.sliding_window = int(sliding_window)
        self.compress_ratios = (
            [int(x) for x in compress_ratios]
            if compress_ratios is not None
            else [0] * int(num_hidden_layers)
        )
        self.compress_rope_theta = float(compress_rope_theta)
        self.kv_source_layer_ids = (
            [int(x) for x in kv_source_layer_ids] if kv_source_layer_ids is not None else []
        )
        self.index_source_layer_ids = (
            [int(x) for x in index_source_layer_ids] if index_source_layer_ids is not None else []
        )
        self.index_n_heads = int(index_n_heads)
        self.index_head_dim = int(index_head_dim)
        self.index_topk = int(index_topk)
        self.candidate_source_layer_id = int(candidate_source_layer_id)
        self.candidate_topk_blocks = int(candidate_topk_blocks)
        self.candidate_block_size = int(candidate_block_size)

        self.hc_mult = int(hc_mult)
        self.hc_sinkhorn_iters = int(hc_sinkhorn_iters)
        self.hc_eps = float(hc_eps)

        self.engram_layer_ids = (
            [int(x) for x in engram_layer_ids] if engram_layer_ids is not None else []
        )
        self.engram_num_embeddings = (
            [int(x) for x in engram_num_embeddings] if engram_num_embeddings is not None else []
        )
        self.engram_max_ngram_size = int(engram_max_ngram_size)
        self.engram_vocab_size = int(engram_vocab_size)
        self.engram_n_heads = int(engram_n_heads)
        self.engram_head_dim = int(engram_head_dim)
        self.engram_pad_token_id = int(engram_pad_token_id)
        self.engram_compressed_vocab_size = int(engram_compressed_vocab_size)
        self.engram_layer_multipliers = (
            [int(x) for x in engram_layer_multipliers]
            if engram_layer_multipliers is not None
            else None
        )
        self.engram_head_offsets = (
            [int(x) for x in engram_head_offsets] if engram_head_offsets is not None else None
        )
        self.engram_head_vocab_sizes = (
            [int(x) for x in engram_head_vocab_sizes]
            if engram_head_vocab_sizes is not None
            else None
        )
        self.engram_token_map = (
            [int(x) for x in engram_token_map] if engram_token_map is not None else None
        )
        self.num_nextn_predict_layers = int(num_nextn_predict_layers)

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def get_text_config(self, decoder: bool = False) -> DeepseekV41Config:
        """Return ``self`` (flat text config) for transformers/Actuator helpers."""
        return self

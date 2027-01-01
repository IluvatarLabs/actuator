"""What a GGUF file says about its model: a Hugging Face config, tokenizer and module names."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.compress._gguf_contracts import FusedSliceSpec
from actuator.compress._gguf_io import GGUFTensorInfo, read_gguf_header
from actuator.errors import ActuatorRefusal
from actuator.recipes.gguf_header import (
    resolve_gguf_shards_strict,
    resolve_local_or_cached_gguf_shards,
)
from actuator.recipes.schema import hub_source

# general.architecture -> transformers' model type, where the two differ
_MODEL_TYPES = {
    "mistral3": "mistral",
    "qwen2moe": "qwen2_moe",
    "qwen3moe": "qwen3_moe",
    "gemma3": "gemma3_text",
    "gemma4": "gemma4_text",
    "gpt-oss": "gpt_oss",
    "gptoss": "gpt_oss",
    "lfm2moe": "lfm2_moe",
    "granitemoe": "granitemoe",
    "granitehybrid": "granitemoehybrid",
}
# Classic interleaved-RoPE families whose attn_q / attn_k rows llama.cpp permutes.
INTERLEAVED_ROPE_ARCHS = frozenset(
    {
        "llama",
        "mistral",
        "mistral3",
        "granite",
        "granitemoe",
        "granitehybrid",
        "smollm",
        "smollm3",
    }
)


@dataclass(frozen=True)
class GGUFShardTensor:
    info: GGUFTensorInfo
    shard_path: Path
    abs_offset: int
    alignment: int

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in reversed(self.info.dims))


@dataclass(frozen=True)
class GGUFIndex:
    """The metadata and tensors of a GGUF file in one or more parts."""

    architecture: str
    kv: Mapping[str, Any]  # arrays of strings as their lengths
    tensors: Mapping[str, GGUFShardTensor]

    def fact(self, key: str, default: Any = None) -> Any:
        for arch in (self.architecture, self.architecture.replace("-", "")):
            if f"{arch}.{key}" in self.kv:
                return self.kv[f"{arch}.{key}"]
        return default

    def facts(self, wanted: Sequence[tuple[str, str]]) -> dict[str, Any]:
        """``{config name: value}`` for the metadata keys the file has."""
        found = {name: self.fact(key) for name, key in wanted}
        return {name: value for name, value in found.items() if value is not None}

    def size(self, name: str, dim: int) -> int | None:
        """A dimension of one tensor, counted as GGUF does, from the fastest moving."""
        dims = self.tensors[name].info.dims if name in self.tensors else ()
        return int(dims[dim]) if dim < len(dims) else None


def _transformers_gguf(*names: str) -> tuple[Any, ...]:
    try:
        from transformers.integrations import gguf

        return tuple(getattr(gguf, name) for name in names)
    except (ImportError, ModuleNotFoundError, AttributeError) as exc:
        raise ActuatorRefusal(
            "Packed GGUF loading requires transformers>=5.18 "
            "(transformers.integrations.gguf is unavailable in this environment).",
            code="incompatible_block",
        ) from exc


def read_index(shards: Sequence[Path]) -> GGUFIndex:
    (read_gguf_metadata,) = _transformers_gguf("read_gguf_metadata")

    kv, _ = read_gguf_metadata(str(shards[0]))
    tensors = {}
    for path in shards:
        header = read_gguf_header(path)
        for info in header.tensors:
            offset = header.tensor_abs_offset(info)
            tensors[info.name] = GGUFShardTensor(info, path, offset, header.alignment)
    return GGUFIndex(str(kv["general.architecture"]).strip().lower(), kv, tensors)


# --- Config ---

_MOE = (
    ("num_experts_per_tok", "expert_used_count"),
    ("moe_intermediate_size", "expert_feed_forward_length"),
    ("shared_expert_intermediate_size", "expert_shared_feed_forward_length"),
)
_GRANITE_FIELDS = (
    ("embedding_multiplier", "embedding_scale"),
    ("residual_multiplier", "residual_scale"),
    ("attention_multiplier", "attention.scale"),
    ("logits_scaling", "logit_scale"),
)
_ROPE_SCALING_FIELDS = (
    ("beta_fast", "rope.scaling.yarn_beta_fast"),
    ("beta_slow", "rope.scaling.yarn_beta_slow"),
    ("low_freq_factor", "rope.scaling.low_freq_factor"),
    ("high_freq_factor", "rope.scaling.high_freq_factor"),
)
_GENERIC = (
    *_MOE,
    ("num_experts", "expert_count"),
    ("num_local_experts", "expert_count"),
    ("sliding_window", "attention.sliding_window"),
    ("final_logit_softcapping", "final_logit_softcapping"),
    ("attn_logit_softcapping", "attn_logit_softcapping"),
)
_DEEPSEEK41 = (
    ("moe_intermediate_size", "expert_feed_forward_length"),
    ("qk_rope_head_dim", "rope.dimension_count"),
    ("n_routed_experts", "expert_count"),
    ("n_shared_experts", "expert_shared_count"),
    ("num_experts_per_tok", "expert_used_count"),
    ("routed_scaling_factor", "expert_weights_scale"),
    ("sliding_window", "attention.sliding_window"),
    ("compress_rope_theta", "attention.compress_rope_freq_base"),
    ("kv_source_layer_ids", "attention.kv_source_layers"),
    ("index_source_layer_ids", "attention.indexer.source_layers"),
    ("index_n_heads", "attention.indexer.head_count"),
    ("index_head_dim", "attention.indexer.key_length"),
    ("index_topk", "attention.indexer.top_k"),
    ("candidate_source_layer_id", "attention.indexer.candidate_source_layer"),
    ("candidate_topk_blocks", "attention.indexer.candidate_top_k_blocks"),
    ("candidate_block_size", "attention.indexer.candidate_block_size"),
    ("hc_sinkhorn_iters", "hyper_connection.sinkhorn_iterations"),
    ("hc_eps", "hyper_connection.epsilon"),
    ("engram_layer_ids", "ple.layers"),
    ("engram_max_ngram_size", "ple.ngram_size"),
    ("engram_n_heads", "ple.heads_per_ngram"),
    ("engram_head_dim", "embedding_length_per_layer_input"),
    ("engram_pad_token_id", "engram.pad_token_id"),
    ("engram_layer_multipliers", "ple.layer_multipliers"),
    ("engram_head_offsets", "ple.head_offsets"),
    ("engram_head_vocab_sizes", "ple.head_vocab_sizes"),
    ("engram_token_map", "engram.token_map"),
)
_QWEN4EXP = (
    *_MOE,
    ("num_experts", "expert_count"),
    ("hc_count", "hyper_connection.count"),
    ("hc_lowrank", "hyper_connection.low_rank"),
    ("linear_conv_kernel_dim", "ssm.conv_kernel"),
    ("linear_key_head_dim", "ssm.state_size"),
    ("linear_num_key_heads", "ssm.group_count"),
    ("linear_num_value_heads", "ssm.time_step_rank"),
)
_QWEN4EXP_PLE = (
    ("ple_embed_dim", "embedding_length"),
    ("ple_conv_kernel_size", "ple.conv_kernel"),
    ("ngram_size", "ple.ngram_size"),
    ("heads_per_ngram", "ple.heads_per_ngram"),
)
# The n-gram hash constants a file states -> the buffers that hold them.
PLE_BUFFERS = (
    ("ple.head_vocab_sizes", "ngram_heads_vocab_sizes"),
    ("ple.head_offsets", "ngram_heads_offsets"),
    ("ple.layer_multipliers", "layer_multipliers"),
)


def _first(value: Any) -> Any:
    return value[0] if isinstance(value, (list, tuple)) else value


def _common(index: GGUFIndex) -> dict[str, Any]:
    heads = index.fact("attention.head_count", 32)
    hidden = index.fact("embedding_length", 4096)
    feed_forward = _first(index.fact("feed_forward_length"))
    if feed_forward is None:
        feed_forward = index.fact("expert_feed_forward_length", hidden * 4)
    vocab = index.fact("vocab_size") or index.kv.get("tokenizer.ggml.tokens")
    config = {
        "vocab_size": vocab or index.size("token_embd.weight", 1) or 32000,
        "hidden_size": hidden,
        "intermediate_size": feed_forward,
        "num_hidden_layers": index.fact("block_count", 32),
        "num_attention_heads": heads,
        "num_key_value_heads": _first(index.fact("attention.head_count_kv", heads)),
        "head_dim": index.fact("attention.key_length", hidden // heads),
        "max_position_embeddings": index.fact("context_length", 4096),
        "rms_norm_eps": index.fact("attention.layer_norm_rms_epsilon", 1e-6),
        "rope_theta": index.fact("rope.freq_base", 10000.0),
        "tie_word_embeddings": "output.weight" not in index.tensors,
    }
    for name, key in (("bos", "bos"), ("eos", "eos"), ("pad", "padding")):
        token = index.kv.get(f"tokenizer.ggml.{key}_token_id")
        if token is not None:
            config[f"{name}_token_id"] = token
    return config


def _rope_scaling(index: GGUFIndex) -> dict[str, Any] | None:
    kind = index.fact("rope.scaling.type")
    if kind is None:
        return None
    scaling: dict[str, Any] = {
        "rope_type": str(kind),
        "factor": float(index.fact("rope.scaling.factor", 1.0)),
        **{k: float(v) for k, v in index.facts(_ROPE_SCALING_FIELDS).items()},
    }
    orig = index.fact("rope.scaling.original_context_length")
    if orig is not None:
        scaling["original_max_position_embeddings"] = int(orig)
    return scaling


def _deepseek41(index: GGUFIndex, config: dict[str, Any]) -> dict[str, Any]:
    config.update(index.facts(_DEEPSEEK41))
    ranks = {
        "q_lora_rank": index.fact("attention.q_lora_rank")
        or index.size("blk.0.attn_q_a.weight", 1),
        "o_lora_rank": index.fact("attention.output_lora_rank")
        or index.fact("attention.o_lora_rank"),
        "o_groups": index.fact("attention.output_group_count") or index.fact("attention.o_groups"),
    }
    rank = index.size("blk.0.attn_output_a.weight", 1)
    groups = index.size("blk.0.attn_output_a.weight", 2)
    if not ranks["o_lora_rank"] and rank is not None:
        ranks["o_groups"] = groups or ranks["o_groups"] or 8
        ranks["o_lora_rank"] = rank if groups else rank // ranks["o_groups"]
    config.update({name: value for name, value in ranks.items() if value})
    streams = index.size("blk.0.hc_attn_fn.weight", 0)
    streams = streams // config["hidden_size"] if streams else index.fact("hyper_connection.count")
    if streams:
        config["hc_mult"] = streams
    clamp = _first(index.fact("swiglu_clamp_exp") or index.fact("swiglu_clamp"))
    if clamp:
        config["swiglu_limit"] = clamp
    ratios = index.fact("attention.compress_ratios")
    if ratios is not None:
        config["compress_ratios"] = ratios[: config["num_hidden_layers"]]
    kind = index.fact("rope.scaling.type")
    if kind is not None:
        config["rope_scaling"] = {
            "rope_type": kind,
            "factor": index.fact("rope.scaling.factor", 1.0),
            "original_max_position_embeddings": index.fact(
                "rope.scaling.original_context_length", 0
            ),
            "beta_fast": index.fact("rope.scaling.yarn_beta_fast", 32.0),
            "beta_slow": index.fact("rope.scaling.yarn_beta_slow", 1.0),
        }
    return config


def _qwen4exp(index: GGUFIndex, config: dict[str, Any]) -> dict[str, Any]:
    config.update(index.facts(_QWEN4EXP))
    del config["intermediate_size"]
    # The file counts the layers that predict several tokens ahead; the decoder does not have them.
    config["num_hidden_layers"] -= index.fact("nextn_predict_layers", 0)
    count = config["num_hidden_layers"]
    config["eos_token_id"] = index.fact("ple.eos_token_id", config.get("eos_token_id", 248044))
    rotary = index.fact("rope.dimension_count", config["head_dim"] / 4) / config["head_dim"]
    config["rope_parameters"] = {
        "partial_rotary_factor": rotary,
        "rope_theta": config.pop("rope_theta"),
        "rope_type": "default",
    }
    config["output_gate_type"] = "sigmoid"
    values = index.fact("ssm.inner_size")
    if values is not None:
        config["linear_value_head_dim"] = values // config.get("linear_num_value_heads", 32)
    recurrent = index.fact("attention.recurrent_layers")
    if recurrent is None:
        config["full_attention_interval"] = index.fact("full_attention_interval", 4)
    else:
        kinds = ("full_attention", "linear_attention")
        config["layer_types"] = [kinds[bool(r)] for r in recurrent[:count]]
    heads = index.fact("attention.indexer.head_count")
    if heads is not None:
        ratios = index.fact("attention.compress_ratios", ())[:count]
        config.update(
            indexer_n_heads=heads,
            indexer_kv_heads=1,
            indexer_head_dim=index.fact("attention.indexer.key_length", 128),
            indexer_budget=index.fact("attention.indexer.top_k", 2048),
            indexer_compress_ratio=max((r for r in ratios if r > 0), default=4),
        )
    layers = index.fact("ple.layers")
    if layers is not None:
        config.update(index.facts(_QWEN4EXP_PLE), ple_layer_ids=[i + 1 for i in layers])
        config.update(_ngram_vocabulary(index))
    return config


def _ngram_vocabulary(index: GGUFIndex) -> dict[str, int]:
    """The config values that give the hash table the file's number of rows."""
    sizes = index.fact("ple.head_vocab_sizes")
    if not sizes:
        return {}
    base = sizes[0] // 1_000_000 * 1_000_000 or sizes[0]
    rows = index.size("per_layer_token_embd.weight", 1)
    fits = (d for d in (512, 128, 256, 64) if math.ceil(sum(sizes) / d) * d == rows)
    return {
        "ngram_vocab_size_base": base,
        "make_ngram_vocab_size_divisible_by": next(fits, 512),
    }


# Gemma 2/3 27B scale queries by hidden_size // num_attention_heads (144 / 168); smaller sizes use head_dim.
# Matches llama.cpp src/models/gemma2.cpp and src/models/gemma3.cpp.
_GEMMA_27B_LAYERS = {"gemma2": 46, "gemma3": 62, "gemma3_text": 62}


def _patch_gguf_config(index: GGUFIndex, cfg: dict[str, Any]) -> dict[str, Any]:
    """Fill metadata fields upstream ``get_gguf_config`` omits (Granite, Gemma, SmolLM, tie)."""
    arch = index.architecture
    cfg["tie_word_embeddings"] = "output.weight" not in index.tensors
    if "blk.0.attn_q.bias" in index.tensors:
        cfg.setdefault("attention_bias", True)
    if arch in ("qwen3moe", "qwen3_moe"):
        cfg.setdefault("norm_topk_prob", True)
    if arch in _GEMMA_27B_LAYERS and cfg.get("query_pre_attn_scalar") is None:
        explicit = index.fact("attention.query_pre_attn_scalar")
        layers = cfg.get("num_hidden_layers") or index.fact("block_count")
        heads = int(cfg.get("num_attention_heads") or index.fact("attention.head_count") or 0)
        hidden = int(cfg.get("hidden_size") or index.fact("embedding_length") or 0)
        head_dim = cfg.get("head_dim") or index.fact("attention.key_length")
        if explicit is not None:
            cfg["query_pre_attn_scalar"] = int(explicit)
        elif layers == _GEMMA_27B_LAYERS[arch] and heads > 0 and hidden > 0:
            cfg["query_pre_attn_scalar"] = hidden // heads
        elif head_dim:
            cfg["query_pre_attn_scalar"] = int(head_dim)
    if arch.startswith("granite"):
        cfg.update({k: float(v) for k, v in index.facts(_GRANITE_FIELDS).items()})
    if arch.startswith("smollm") and index.fact("attention.no_rope_layers") is not None:
        cfg["no_rope_layers"] = list(index.fact("attention.no_rope_layers"))
    rope_scaling = _rope_scaling(index)
    if rope_scaling is not None and not cfg.get("rope_scaling"):
        cfg["rope_scaling"] = rope_scaling
    return cfg


def synthesize_hf_config(index: GGUFIndex) -> Any:
    from transformers import AutoConfig

    from actuator.adapters.trl.models.deepseek_v41 import DeepseekV41Config

    arch = index.architecture
    if arch == "deepseek41":
        return DeepseekV41Config(**_deepseek41(index, _common(index)))
    if arch == "qwen4exp":
        return AutoConfig.for_model("qwen4_exp_text", **_qwen4exp(index, _common(index)))
    gguf_config_archs, get_gguf_config = _transformers_gguf("GGUF_CONFIG_ARCHS", "get_gguf_config")
    if arch in gguf_config_archs:
        built = dict(get_gguf_config(dict(index.kv), tuple(index.tensors)))
        return AutoConfig.for_model(**_patch_gguf_config(index, built))
    kind = _MODEL_TYPES.get(arch, arch)
    return AutoConfig.for_model(
        kind, **_patch_gguf_config(index, {**_common(index), **index.facts(_GENERIC)})
    )


# --- Tensor names ---

_BLOCK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_PLE_TABLE = "per_layer_token_embd.weight"
_MODEL: dict[str, str] = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "token_embd_norm.weight": "model.embedding_norm.weight",
    "output.weight": "lm_head.weight",
    _PLE_TABLE: "model.per_layer_token_embd.weight",
    "output_hc_norm.weight": "model.hyper_connection_mixer.hc_norm.weight",
    "output_hc_down.weight": "model.hyper_connection_mixer.input_mix_weight_down.weight",
    "output_hc_up.weight": "model.hyper_connection_mixer.input_mix_weight_up.weight",
}
_STACKS = ("gate", "up", "down", "gate_up")
# A layer's tensors; where models name a module differently, the first name the model has is meant.
_LAYER: dict[str, tuple[str, ...]] = {
    "attn_norm.weight": ("input_layernorm.weight", "operator_norm.weight"),
    "attn_q_norm.weight": ("self_attn.q_norm.weight", "self_attn.q_layernorm.weight"),
    "attn_k_norm.weight": ("self_attn.k_norm.weight", "self_attn.k_layernorm.weight"),
    "attn_sinks.weight": ("self_attn.sinks",),
    "ffn_norm.weight": (
        "pre_feedforward_layernorm.weight",
        "post_attention_layernorm.weight",
        "ffn_norm.weight",
    ),
    "post_attention_norm.weight": ("post_attention_layernorm.weight",),
    "post_ffw_norm.weight": ("post_feedforward_layernorm.weight",),
    "ffn_gate.weight": ("mlp.gate_proj.weight", "feed_forward.w1.weight"),
    "ffn_down.weight": ("mlp.down_proj.weight", "feed_forward.w2.weight"),
    "ffn_up.weight": ("mlp.up_proj.weight", "feed_forward.w3.weight"),
    "ffn_gate_inp.weight": ("mlp.gate.weight", "mlp.router.weight"),
    "ffn_gate_inp.bias": ("mlp.gate.bias", "mlp.router.bias"),
    "exp_probs_b.bias": ("mlp.gate.e_score_correction_bias",),
    "ffn_gate_inp_shexp.weight": ("mlp.shared_expert_gate.weight",),
    "attn_qkv.weight": ("linear_attn.in_proj_qkv.weight",),
    "attn_gate.weight": ("linear_attn.in_proj_z.weight",),
    "ssm_conv1d.weight": ("linear_attn.conv1d.weight",),
    "ssm_dt.bias": ("linear_attn.dt_bias",),
    "ssm_a": ("linear_attn.A_log",),
    "ssm_alpha.weight": ("linear_attn.in_proj_a.weight",),
    "ssm_beta.weight": ("linear_attn.in_proj_b.weight",),
    "ssm_norm.weight": ("linear_attn.norm.weight",),
    "ssm_out.weight": ("linear_attn.out_proj.weight",),
    "indexer.q_norm.weight": ("self_attn.indexer.q_layernorm.weight",),
    "indexer.k_norm.weight": ("self_attn.indexer.k_layernorm.weight",),
}
_LAYER.update(
    (f"attn_{short}.{kind}", (f"self_attn.{name}_proj.{kind}", f"self_attn.{other}_proj.{kind}"))
    for short, name, other in (
        ("q", "q", "q"),
        ("k", "k", "k"),
        ("v", "v", "v"),
        ("output", "o", "out"),
    )
    for kind in ("weight", "bias")
)
_LAYER.update(
    (f"ffn_{part}_exps.{kind}", (f"mlp.experts.{part}_proj{end}",))
    for part in _STACKS
    for kind, end in (("weight", ""), ("bias", "_bias"))
)
_LAYER.update(
    (f"ffn_{part}_shexp.weight", (f"mlp.shared_expert.{part}_proj.weight",)) for part in _STACKS
)
_LAYER.update(
    (f"hc_{short}_{part}.weight", (f"{name}_hyper_connection.{module}.weight",))
    for short, name in (("attn", "attn"), ("ffn", "mlp"))
    for part, module in (
        ("norm", "hc_norm"),
        ("down", "input_mix_weight_down"),
        ("up", "input_mix_weight_up"),
        ("inject", "block_inject_weight"),
    )
)
_LAYER.update(
    (f"ple_{part}.weight", (f"ple.{module}.weight",))
    for part, module in (
        ("key", "key_proj"),
        ("value", "value_proj"),
        ("norm_key", "norm_key"),
        ("norm_query", "norm_query"),
        ("norm_conv", "norm_conv"),
        ("conv1d", "conv1d"),
    )
)
_LAYER.update(
    (f"shortconv.{part}.weight", (f"conv.{part}.weight",))
    for part in ("conv", "in_proj", "out_proj")
)
_DEEPSEEK41_LAYER: dict[str, str] = {
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_sinks.weight": "self_attn.attn_sink",
    "attn_q_a.weight": "self_attn.wq_a.weight",
    "attn_q_a_norm.weight": "self_attn.q_norm.weight",
    "attn_q_b.weight": "self_attn.wq_b.weight",
    "attn_kv.weight": "self_attn.wkv.weight",
    "attn_kv_a_norm.weight": "self_attn.kv_norm.weight",
    "attn_output_a.weight": "self_attn.wo_a.weight",
    "attn_output_b.weight": "self_attn.wo_b.weight",
    "attn_compressor_kv.weight": "self_attn.compressor.wkv.weight",
    "attn_compressor_gate.weight": "self_attn.compressor.wgate.weight",
    "attn_compressor_norm.weight": "self_attn.compressor.norm.weight",
    "indexer.attn_k.weight": "self_attn.indexer.wk.weight",
    "indexer.k_norm.weight": "self_attn.indexer.k_norm.weight",
    "indexer.attn_q_b.weight": "self_attn.indexer.wq_b.weight",
    "indexer.proj.weight": "self_attn.indexer.weights_proj.weight",
    "engram_kv.weight": "engram.wkv.weight",
    "engram_gate.weight": "engram.gate_weight",
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "exp_probs_b.bias": "mlp.gate.bias",
    **{
        f"hc_{side}_{part}.weight": f"hc_{side}_{part}"
        for side in ("attn", "ffn")
        for part in ("fn", "base", "scale")
    },
    **{f"ffn_{part}_exps.weight": f"mlp.experts.{part}_proj" for part in _STACKS[:3]},
    **{
        f"ffn_{part}_shexp.weight": f"mlp.shared_experts.{part}_proj.weight" for part in _STACKS[:3]
    },
}
# One tensor whose rows belong to several modules, one after the other.
_SHARED_ROWS: dict[str, tuple[str, ...]] = {
    "attn_qkv_gate.weight": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
    "ssm_beta_alpha.weight": ("linear_attn.in_proj_b", "linear_attn.in_proj_a"),
    "attn_qkv.weight": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "ffn_gate_up.weight": ("mlp.gate_proj", "mlp.up_proj"),
    **{
        f"hc_{short}_down_inject.weight": (
            f"{name}_hyper_connection.input_mix_weight_down",
            f"{name}_hyper_connection.block_inject_weight",
        )
        for short, name in (("attn", "attn"), ("ffn", "mlp"))
    },
}
_INDEXER_PARTS = ("indexer.q_proj.weight", "indexer.k_proj.weight")


@dataclass(frozen=True)
class GGUFTarget:
    """Where one GGUF tensor belongs in the model."""

    layer: int | None
    names: tuple[str, ...]  # the first one the model has
    sharers: tuple[str, ...] = ()  # or, if it has these modules, the rows of each in turn
    is_experts: bool = False
    is_table: bool = False
    joined: tuple[str, ...] = ()  # tensors stacked to make the parameter


def gguf_target(name: str, arch: str, config: Any) -> GGUFTarget | None:
    table = "engram.embed" in name or "per_layer_token_embd" in name
    block = _BLOCK_RE.match(name)
    if block is None:
        if name == _PLE_TABLE and arch == "qwen4exp":
            at = max(0, next(iter(getattr(config, "ple_layer_ids", None) or ()), 2) - 1)
            path = f"model.layers.{at}.ple.ple_embedding.ngram_embedding.weight"
            return GGUFTarget(None, (path,), is_table=True)
        return GGUFTarget(None, (_MODEL[name],), is_table=table) if name in _MODEL else None
    layer = int(block[1])
    suffix = block[2]
    if layer >= getattr(config, "num_hidden_layers", math.inf):
        return None
    prefix = f"model.layers.{layer}"
    if arch == "qwen4exp" and suffix in _INDEXER_PARTS:
        path = f"{prefix}.self_attn.indexer.index_qk_proj.weight"
        return GGUFTarget(layer, (path,), joined=tuple(f"blk.{layer}.{p}" for p in _INDEXER_PARTS))
    if arch == "deepseek41":
        names = (_DEEPSEEK41_LAYER[suffix],) if suffix in _DEEPSEEK41_LAYER else ()
    else:
        names = _LAYER.get(suffix, ())
    sharers = _SHARED_ROWS.get(suffix, ())
    if not names and not sharers:
        return None
    return GGUFTarget(
        layer,
        tuple(f"{prefix}.{path}" for path in names),
        tuple(f"{prefix}.{path}" for path in sharers),
        is_experts=suffix.endswith("_exps.weight"),
        is_table=table,
    )


def find_slot(model: Any, path: str) -> tuple[Any, str] | None:
    """The module that holds ``path`` and the attribute's name, if the model has it."""
    *steps, name = path.split(".")
    holder = model
    for step in steps:
        holder = holder._modules.get(step)
        if holder is None:
            return None
    return (holder, name) if hasattr(holder, name) else None


def shared_rows(model: Any, name: str, modules: Sequence[str], total: int) -> FusedSliceSpec | None:
    """Which rows of tensor ``name`` belong to each module, or ``None`` if they do not add up."""
    slots = [find_slot(model, path) for path in modules]
    if None in slots:
        return None
    counts = tuple(int(getattr(holder, attr).weight.shape[0]) for holder, attr in slots)
    if sum(counts) != total:
        return None
    starts = tuple(sum(counts[:i]) for i in range(len(counts)))
    return FusedSliceSpec(name, tuple(modules), starts, counts, total)


# --- Files ---


def open_shards(source: str | Path, gguf_file: str | None) -> tuple[Path, ...]:
    """Every part of a GGUF file on disk or in the Hub cache."""
    found = resolve_local_or_cached_gguf_shards(source, gguf_file)
    if not found and not gguf_file and not Path(source).expanduser().exists():
        raise ActuatorRefusal(
            f"Remote GGUF repo {str(source)!r} requires gguf_file to select a quant variant.",
            code="incompatible_block",
            facts={"source": str(source)},
        )
    if not found:
        raise FileNotFoundError(f"{gguf_file or 'A .gguf file'} is neither in {source} nor cached.")
    try:
        return resolve_gguf_shards_strict(found[0], check_header=False)
    except ActuatorRefusal as exc:
        raise FileNotFoundError(f"{source}: {exc}") from exc


def load_gguf_model_config(source: str | Path, *, gguf_file: str | None = None, **_: Any) -> Any:
    return synthesize_hf_config(read_index(open_shards(source, gguf_file)))


def load_gguf_tokenizer(
    source: str | Path,
    *,
    gguf_file: str | None = None,
    tokenizer: str | None = None,
    trust_remote_code: bool = False,
    local_files_only: bool = False,
) -> Any:
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    if tokenizer:
        name, revision = hub_source(tokenizer.strip())
        return AutoTokenizer.from_pretrained(
            name,
            revision=revision,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
    first = open_shards(source, gguf_file)[0]
    if "tokenizer.ggml.tokens" not in read_gguf_header(first).kv_map:
        raise ActuatorRefusal(
            f"GGUF file {first} has no embedded tokenizer.ggml.tokens; "
            "pass --tokenizer <repo_or_path>.",
            code="incompatible_block",
            facts={"path": str(first)},
        )
    convert_gguf_tokenizer, get_gguf_tokenizer = _transformers_gguf(
        "convert_gguf_tokenizer", "get_gguf_tokenizer"
    )

    arch, vocabulary, settings = get_gguf_tokenizer(str(first))
    # Qwen4 splits text as Qwen3.5 does, and transformers does not know its name for that yet.
    if vocabulary.get("pre_tokenizer_type") == "qwen4":
        vocabulary["pre_tokenizer_type"] = "qwen35"
    backend, _ = convert_gguf_tokenizer(arch, vocabulary)
    return PreTrainedTokenizerFast(tokenizer_object=backend, **settings)

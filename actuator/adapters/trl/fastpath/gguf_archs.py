"""Model-agnostic GGUF <-> Hugging Face config synthesizer and tensor name mapper.

Covers:
``llama``, ``mistral``, ``qwen2``, ``qwen3``, ``qwen2moe``, ``qwen3moe``, ``qwen35``,
``qwen35moe``, ``gemma2``, ``gemma3``, ``gemma4``, ``gpt-oss``, ``lfm2``, ``lfm2moe``,
``qwen4exp`` (including fused ``attn_qkv_gate``, ``ssm_beta_alpha``,
``hc_attn_down_inject``, ``hc_ffn_down_inject``, and ``per_layer_token_embd.weight``),
and ``deepseek41`` (MLA, DSA indexer, mHC, 384-expert MoE, and engram tables).

Uses :mod:`actuator.compress._gguf_io` (pure stdlib) and
:mod:`actuator.compress._gguf_contracts` (shared cross-lane contracts).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.compress._gguf_contracts import FUSED_GGUF_SPLITS, FusedSliceSpec
from actuator.compress._gguf_io import GGUFHeader, GGUFTensorInfo, read_gguf_header

__all__ = [
    "ARCH_TO_HF_MODEL_TYPE",
    "GGUFShardTensor",
    "HFTargetMapping",
    "MergedGGUFIndex",
    "build_fused_slice_specs",
    "gguf_arch_from_kv",
    "is_frozen_table_tensor",
    "map_gguf_tensor_to_hf",
    "merge_gguf_headers",
    "resolve_hf_submodule_for_gguf",
    "synthesize_hf_config",
    "tensor_layer_index",
]

ARCH_TO_HF_MODEL_TYPE: dict[str, str] = {
    "llama": "llama",
    "mistral": "mistral",
    "mistral3": "mistral",
    "qwen2": "qwen2",
    "qwen3": "qwen3",
    "qwen2moe": "qwen2_moe",
    "qwen3moe": "qwen3_moe",
    "qwen35": "qwen3_5",
    "qwen35moe": "qwen3_5_moe",
    "qwen4exp": "qwen4_exp_text",
    "gemma2": "gemma2",
    "gemma3": "gemma3_text",
    "gemma4": "gemma4_text",
    "gpt-oss": "gpt_oss",
    "gptoss": "gpt_oss",
    "lfm2": "lfm2",
    "lfm2moe": "lfm2_moe",
    "deepseek41": "deepseek_v41",
}

_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


@dataclass(frozen=True)
class GGUFShardTensor:
    """One tensor's exact location across a single- or multi-shard GGUF checkpoint."""

    info: GGUFTensorInfo
    shard_path: Path
    abs_offset: int
    alignment: int


@dataclass(frozen=True)
class MergedGGUFIndex:
    """Merged KV metadata and tensor directory across all shards of a GGUF model."""

    shard_paths: tuple[Path, ...]
    headers: tuple[GGUFHeader, ...]
    kv: dict[str, Any]
    tensors: dict[str, GGUFShardTensor]
    architecture: str

    @property
    def total_nbytes(self) -> int:
        return sum(t.info.nbytes for t in self.tensors.values())


@dataclass(frozen=True)
class HFTargetMapping:
    """Resolved mapping from one GGUF tensor to one or more HF parameter/module paths."""

    gguf_name: str
    hf_targets: tuple[str, ...]
    is_fused: bool = False
    is_expert_stack: bool = False
    is_frozen_table: bool = False
    layer_index: int | None = None
    concat_sources: tuple[str, ...] = ()


def merge_gguf_headers(paths: Sequence[str | Path]) -> MergedGGUFIndex:
    """Read and merge headers across one or more GGUF shards without reading payloads."""
    shard_paths = tuple(Path(p) for p in paths)
    if not shard_paths:
        raise FileNotFoundError("No GGUF shard files provided.")
    headers: list[GGUFHeader] = []
    kv: dict[str, Any] = {}
    tensors: dict[str, GGUFShardTensor] = {}

    for sp in shard_paths:
        hdr = read_gguf_header(sp)
        headers.append(hdr)
        for entry in hdr.kv_entries:
            if entry.key not in kv:
                kv[entry.key] = entry.decode()
        for info in hdr.tensors:
            tensors[info.name] = GGUFShardTensor(
                info=info,
                shard_path=sp,
                abs_offset=hdr.tensor_abs_offset(info),
                alignment=hdr.alignment,
            )

    arch = gguf_arch_from_kv(kv)
    return MergedGGUFIndex(
        shard_paths=shard_paths,
        headers=tuple(headers),
        kv=kv,
        tensors=tensors,
        architecture=arch,
    )


def gguf_arch_from_kv(kv: Mapping[str, Any]) -> str:
    """Extract canonical lowercase GGUF ``general.architecture`` string."""
    raw = str(kv.get("general.architecture", "llama")).strip().lower()
    return raw or "llama"


def tensor_layer_index(gguf_name: str) -> int | None:
    """Return decoder layer index ``i`` for ``blk.{i}.*`` tensors, else ``None``."""
    m = _BLK_RE.match(gguf_name)
    return int(m.group(1)) if m is not None else None


def is_frozen_table_tensor(gguf_name: str, arch: str = "") -> bool:
    """Return True for large frozen lookup tables (Engram / Per-Layer Embeddings)."""
    lower = gguf_name.lower()
    if lower in (
        "per_layer_token_embd.weight",
        "per_layer_token_embd.scale",
        "per_layer_model_proj.weight",
    ):
        return True
    return "engram.embed" in lower or "per_layer_token_embd" in lower


def _arch_kv(kv: Mapping[str, Any], arch: str, suffix: str, default: Any = None) -> Any:
    """Lookup ``{arch}.{suffix}`` in GGUF KV map with fallback aliases."""
    key = f"{arch}.{suffix}"
    if key in kv:
        return kv[key]
    # Common alias fallback (e.g. gpt-oss vs gptoss)
    alt = arch.replace("-", "")
    if alt != arch and f"{alt}.{suffix}" in kv:
        return kv[f"{alt}.{suffix}"]
    return default


def _infer_vocab_size(kv: Mapping[str, Any], arch: str, tensors: Mapping[str, Any] | None) -> int:
    v = _arch_kv(kv, arch, "vocab_size")
    if v is not None:
        return int(v)
    toks = kv.get("tokenizer.ggml.tokens")
    if isinstance(toks, (list, tuple)) and len(toks) > 0:
        return len(toks)
    if tensors:
        emb = tensors.get("token_embd.weight")
        if emb is not None:
            dims = emb.info.dims if isinstance(emb, GGUFShardTensor) else emb.dims
            if len(dims) >= 2:
                return int(dims[1])
    return 32000


def _infer_from_tensor_dim(
    tensors: Mapping[str, Any] | None,
    name: str,
    dim_idx: int,
    default: int | None = None,
) -> int | None:
    if not tensors or name not in tensors:
        return default
    t = tensors[name]
    dims = t.info.dims if isinstance(t, GGUFShardTensor) else t.dims
    if dim_idx < len(dims):
        return int(dims[dim_idx])
    return default


def synthesize_hf_config(
    kv: Mapping[str, Any],
    tensors: Mapping[str, Any] | None = None,
) -> Any:
    """Synthesize a Hugging Face ``PretrainedConfig`` directly from GGUF KV headers."""
    from transformers import AutoConfig, PretrainedConfig

    from actuator.adapters.trl.models.deepseek_v41 import (
        DeepseekV41Config,
        register_deepseek_v41,
    )

    register_deepseek_v41()

    arch = gguf_arch_from_kv(kv)
    hf_type = ARCH_TO_HF_MODEL_TYPE.get(arch, arch)
    vocab_size = _infer_vocab_size(kv, arch, tensors)
    hidden_size = int(_arch_kv(kv, arch, "embedding_length", 4096))
    num_layers = int(_arch_kv(kv, arch, "block_count", 32))
    num_heads = int(_arch_kv(kv, arch, "attention.head_count", 32))
    num_kv_heads_raw = _arch_kv(kv, arch, "attention.head_count_kv", num_heads)
    if isinstance(num_kv_heads_raw, (list, tuple)):
        num_kv_heads = int(num_kv_heads_raw[0]) if num_kv_heads_raw else num_heads
    else:
        num_kv_heads = int(num_kv_heads_raw)

    ff_raw = _arch_kv(kv, arch, "feed_forward_length")
    if isinstance(ff_raw, (list, tuple)):
        intermediate_size = int(ff_raw[0]) if ff_raw else hidden_size * 4
    elif ff_raw is not None:
        intermediate_size = int(ff_raw)
    else:
        intermediate_size = int(_arch_kv(kv, arch, "expert_feed_forward_length", hidden_size * 4))

    max_pos = int(_arch_kv(kv, arch, "context_length", 4096))
    rms_eps = float(_arch_kv(kv, arch, "attention.layer_norm_rms_epsilon", 1e-6))
    rope_theta = float(_arch_kv(kv, arch, "rope.freq_base", 10000.0))
    head_dim = _arch_kv(kv, arch, "attention.key_length")
    if head_dim is not None:
        head_dim = int(head_dim)
    else:
        head_dim = hidden_size // max(1, num_heads)

    tie_word_embeddings = bool(tensors is not None and "output.weight" not in tensors)
    bos_id = kv.get("tokenizer.ggml.bos_token_id")
    eos_id = kv.get("tokenizer.ggml.eos_token_id")
    pad_id = kv.get("tokenizer.ggml.pad_token_id")

    # ---- DeepSeek-V4.1 ----
    if arch == "deepseek41":
        q_lora = _arch_kv(kv, arch, "attention.q_lora_rank")
        if q_lora is None:
            q_lora = _infer_from_tensor_dim(tensors, "blk.0.attn_q_a.weight", 1, 1280)
        o_lora = _arch_kv(kv, arch, "attention.output_lora_rank")
        if o_lora is None:
            o_lora = _arch_kv(kv, arch, "attention.o_lora_rank")
        o_groups_raw = _arch_kv(kv, arch, "attention.output_group_count")
        if o_groups_raw is None:
            o_groups_raw = _arch_kv(kv, arch, "attention.o_groups")
        o_groups = int(o_groups_raw) if o_groups_raw is not None else 8
        if o_lora is None:
            out_a_dim1 = _infer_from_tensor_dim(tensors, "blk.0.attn_output_a.weight", 1)
            out_a_dim2 = _infer_from_tensor_dim(tensors, "blk.0.attn_output_a.weight", 2)
            if out_a_dim1 is not None and out_a_dim2 is not None:
                o_lora = out_a_dim1
                o_groups = out_a_dim2
            elif out_a_dim1 is not None and o_groups > 0 and out_a_dim1 % o_groups == 0:
                o_lora = out_a_dim1 // o_groups
            else:
                o_lora = 1024
        rope_dim = int(_arch_kv(kv, arch, "rope.dimension_count", 64))
        moe_inter = int(_arch_kv(kv, arch, "expert_feed_forward_length", intermediate_size))
        n_experts = int(_arch_kv(kv, arch, "expert_count", 384))
        n_used = int(_arch_kv(kv, arch, "expert_used_count", 6))
        n_shared = int(_arch_kv(kv, arch, "expert_shared_count", 1))
        hc_mult = int(_arch_kv(kv, arch, "hyper_connection.count", 4))
        if tensors and "blk.0.hc_attn_fn.weight" in tensors:
            hc_dim = _infer_from_tensor_dim(tensors, "blk.0.hc_attn_fn.weight", 0)
            if hc_dim and hidden_size > 0 and hc_dim % hidden_size == 0:
                hc_mult = hc_dim // hidden_size
        hc_sinkhorn = int(_arch_kv(kv, arch, "hyper_connection.sinkhorn_iterations", 20))
        hc_eps = float(_arch_kv(kv, arch, "hyper_connection.epsilon", 1e-6))
        swiglu_clamp = _arch_kv(kv, arch, "swiglu_clamp_exp")
        if swiglu_clamp is None:
            swiglu_clamp = _arch_kv(kv, arch, "swiglu_clamp", 10.0)
        comp_ratios = _arch_kv(kv, arch, "attention.compress_ratios")
        kv_src = _arch_kv(kv, arch, "attention.kv_source_layers", [])
        idx_src = _arch_kv(kv, arch, "attention.indexer.source_layers", [])
        engram_layers = _arch_kv(kv, arch, "ple.layers", [])
        engram_head_dim = int(_arch_kv(kv, arch, "embedding_length_per_layer_input", 256))
        engram_ngram = int(_arch_kv(kv, arch, "ple.ngram_size", 4))
        engram_heads = int(_arch_kv(kv, arch, "ple.heads_per_ngram", 8))
        rope_scaling = None
        if _arch_kv(kv, arch, "rope.scaling.type") is not None:
            rope_scaling = {
                "rope_type": str(_arch_kv(kv, arch, "rope.scaling.type")),
                "factor": float(_arch_kv(kv, arch, "rope.scaling.factor", 1.0)),
                "original_max_position_embeddings": int(
                    _arch_kv(kv, arch, "rope.scaling.original_context_length", 0)
                ),
                "beta_fast": float(_arch_kv(kv, arch, "rope.scaling.yarn_beta_fast", 32.0)),
                "beta_slow": float(_arch_kv(kv, arch, "rope.scaling.yarn_beta_slow", 1.0)),
            }
        swiglu_clamp_val = (
            float(swiglu_clamp[0])
            if isinstance(swiglu_clamp, (list, tuple)) and swiglu_clamp
            else float(swiglu_clamp if swiglu_clamp is not None else 10.0)
        )
        return DeepseekV41Config(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_inter,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            qk_rope_head_dim=rope_dim,
            q_lora_rank=int(q_lora or 1280),
            o_lora_rank=int(o_lora),
            o_groups=int(o_groups),
            swiglu_limit=swiglu_clamp_val,
            rms_norm_eps=rms_eps,
            tie_word_embeddings=tie_word_embeddings,
            max_position_embeddings=max_pos,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            n_routed_experts=n_experts,
            n_shared_experts=n_shared,
            num_experts_per_tok=n_used,
            routed_scaling_factor=float(_arch_kv(kv, arch, "expert_weights_scale", 1.5)),
            sliding_window=int(_arch_kv(kv, arch, "attention.sliding_window", 128)),
            compress_ratios=(
                [int(x) for x in list(comp_ratios)[:num_layers]]
                if comp_ratios is not None
                else [0] * num_layers
            ),
            compress_rope_theta=float(
                _arch_kv(kv, arch, "attention.compress_rope_freq_base", 160000.0)
            ),
            kv_source_layer_ids=[int(x) for x in kv_src],
            index_source_layer_ids=[int(x) for x in idx_src],
            index_n_heads=int(_arch_kv(kv, arch, "attention.indexer.head_count", 32)),
            index_head_dim=int(_arch_kv(kv, arch, "attention.indexer.key_length", 128)),
            index_topk=int(_arch_kv(kv, arch, "attention.indexer.top_k", 512)),
            candidate_source_layer_id=int(
                _arch_kv(kv, arch, "attention.indexer.candidate_source_layer", -1)
            ),
            candidate_topk_blocks=int(
                _arch_kv(kv, arch, "attention.indexer.candidate_top_k_blocks", 0)
            ),
            candidate_block_size=int(
                _arch_kv(kv, arch, "attention.indexer.candidate_block_size", 8)
            ),
            hc_mult=hc_mult,
            hc_sinkhorn_iters=hc_sinkhorn,
            hc_eps=hc_eps,
            engram_layer_ids=[int(x) for x in engram_layers],
            engram_max_ngram_size=engram_ngram,
            engram_n_heads=engram_heads,
            engram_head_dim=engram_head_dim,
            engram_pad_token_id=int(_arch_kv(kv, arch, "engram.pad_token_id", 2)),
            engram_layer_multipliers=_arch_kv(kv, arch, "ple.layer_multipliers"),
            engram_head_offsets=_arch_kv(kv, arch, "ple.head_offsets"),
            engram_head_vocab_sizes=_arch_kv(kv, arch, "ple.head_vocab_sizes"),
            engram_token_map=_arch_kv(kv, arch, "engram.token_map"),
            bos_token_id=int(bos_id) if bos_id is not None else 0,
            eos_token_id=int(eos_id) if eos_id is not None else 1,
            pad_token_id=int(pad_id) if pad_id is not None else 2,
        )

    # ---- Qwen4-Exp (Qwen4ExpTextConfig -> Qwen4ExpForCausalLM) ----
    if arch == "qwen4exp":
        nextn = int(_arch_kv(kv, arch, "nextn_predict_layers", 0) or 0)
        q4_layers = max(1, num_layers - nextn)
        q4_eos = _arch_kv(kv, arch, "ple.eos_token_id")
        if q4_eos is None:
            q4_eos = eos_id if eos_id is not None else 248044
        rope_dim = _arch_kv(kv, arch, "rope.dimension_count")
        partial_rotary = (
            float(rope_dim) / float(head_dim) if rope_dim is not None and head_dim > 0 else 0.25
        )
        lin_k_heads = int(_arch_kv(kv, arch, "ssm.group_count", 16))
        lin_v_heads = int(_arch_kv(kv, arch, "ssm.time_step_rank", 32))
        ssm_inner = int(_arch_kv(kv, arch, "ssm.inner_size", 4096))

        q4_kwargs: dict[str, Any] = {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "num_hidden_layers": q4_layers,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "max_position_embeddings": max_pos,
            "rms_norm_eps": rms_eps,
            "tie_word_embeddings": tie_word_embeddings,
            "eos_token_id": int(q4_eos),
            "rope_parameters": {
                "partial_rotary_factor": partial_rotary,
                "rope_theta": float(rope_theta),
                "rope_type": "default",
            },
            "output_gate_type": "sigmoid",
            "hc_count": int(_arch_kv(kv, arch, "hyper_connection.count", 4)),
            "hc_lowrank": int(_arch_kv(kv, arch, "hyper_connection.low_rank", 256)),
            "linear_conv_kernel_dim": int(_arch_kv(kv, arch, "ssm.conv_kernel", 4)),
            "linear_key_head_dim": int(_arch_kv(kv, arch, "ssm.state_size", 128)),
            "linear_num_key_heads": lin_k_heads,
            "linear_num_value_heads": lin_v_heads,
            "linear_value_head_dim": ssm_inner // max(1, lin_v_heads),
        }
        if bos_id is not None:
            q4_kwargs["bos_token_id"] = int(bos_id)
        if pad_id is not None:
            q4_kwargs["pad_token_id"] = int(pad_id)

        n_experts_q4 = _arch_kv(kv, arch, "expert_count")
        if n_experts_q4 is not None:
            q4_kwargs["num_experts"] = int(n_experts_q4)
        n_used_q4 = _arch_kv(kv, arch, "expert_used_count")
        if n_used_q4 is not None:
            q4_kwargs["num_experts_per_tok"] = int(n_used_q4)
        exp_ff_q4 = _arch_kv(kv, arch, "expert_feed_forward_length")
        if exp_ff_q4 is not None:
            q4_kwargs["moe_intermediate_size"] = int(exp_ff_q4)
        sh_ff_q4 = _arch_kv(kv, arch, "expert_shared_feed_forward_length")
        if sh_ff_q4 is not None:
            q4_kwargs["shared_expert_intermediate_size"] = int(sh_ff_q4)

        recurrent = _arch_kv(kv, arch, "attention.recurrent_layers")
        if recurrent is not None:
            q4_kwargs["layer_types"] = [
                "linear_attention" if r else "full_attention" for r in list(recurrent)[:q4_layers]
            ]
        else:
            q4_kwargs["full_attention_interval"] = int(
                _arch_kv(kv, arch, "full_attention_interval", 4)
            )

        idx_heads = _arch_kv(kv, arch, "attention.indexer.head_count")
        if idx_heads is not None:
            comp_ratios_q4 = _arch_kv(kv, arch, "attention.compress_ratios")
            idx_comp = (
                max(
                    (int(r) for r in list(comp_ratios_q4)[:q4_layers] if int(r) > 0),
                    default=4,
                )
                if comp_ratios_q4 is not None
                else 4
            )
            q4_kwargs["indexer_n_heads"] = int(idx_heads)
            q4_kwargs["indexer_kv_heads"] = 1
            q4_kwargs["indexer_head_dim"] = int(
                _arch_kv(kv, arch, "attention.indexer.key_length", 128)
            )
            q4_kwargs["indexer_budget"] = int(_arch_kv(kv, arch, "attention.indexer.top_k", 2048))
            q4_kwargs["indexer_compress_ratio"] = int(idx_comp)

        ple_layers = _arch_kv(kv, arch, "ple.layers")
        head_vocab_sizes = _arch_kv(kv, arch, "ple.head_vocab_sizes")
        if ple_layers is not None:
            # Qwen4ExpTextConfig expects 1-indexed PLE layer IDs (GGUF [1] -> HF [2]).
            q4_kwargs["ple_layer_ids"] = [int(i) + 1 for i in ple_layers]
            q4_kwargs["ple_embed_dim"] = int(_arch_kv(kv, arch, "embedding_length", hidden_size))
            q4_kwargs["ple_conv_kernel_size"] = int(_arch_kv(kv, arch, "ple.conv_kernel", 4))
            q4_kwargs["ngram_size"] = int(_arch_kv(kv, arch, "ple.ngram_size", 3))
            q4_kwargs["heads_per_ngram"] = int(_arch_kv(kv, arch, "ple.heads_per_ngram", 8))
            if head_vocab_sizes:
                hv0 = int(head_vocab_sizes[0])
                q4_kwargs["ngram_vocab_size_base"] = (
                    (hv0 // 1_000_000) * 1_000_000 if hv0 >= 1_000_000 else hv0
                )
                total_hv = sum(int(x) for x in head_vocab_sizes)
                emb_rows = _infer_from_tensor_dim(tensors, "per_layer_token_embd.weight", 1)
                div = 512
                if emb_rows is not None and total_hv > 0:
                    for cand_div in (512, 128, 256, 64):
                        if math.ceil(total_hv / cand_div) * cand_div == emb_rows:
                            div = cand_div
                            break
                q4_kwargs["make_ngram_vocab_size_divisible_by"] = div

        try:
            cfg = AutoConfig.for_model(hf_type, **q4_kwargs)
        except Exception:  # noqa: BLE001 - older transformers without qwen4_exp_text
            cfg = PretrainedConfig(**q4_kwargs)
            cfg.model_type = hf_type
        cfg.gguf_architecture = arch
        ple_mults = _arch_kv(kv, arch, "ple.layer_multipliers")
        ple_offs = _arch_kv(kv, arch, "ple.head_offsets")
        if ple_mults is not None:
            cfg._gguf_ple_layer_multipliers = [int(x) for x in ple_mults]
        if head_vocab_sizes is not None:
            cfg._gguf_ple_head_vocab_sizes = [int(x) for x in head_vocab_sizes]
        if ple_offs is not None:
            cfg._gguf_ple_head_offsets = [int(x) for x in ple_offs]
        return cfg

    # ---- Generic HF architectures (llama, qwen2/3/35/4exp, gemma2/3/4, gpt-oss, lfm2, mistral) ----
    kwargs: dict[str, Any] = {
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": max_pos,
        "rms_norm_eps": rms_eps,
        "rope_theta": rope_theta,
        "tie_word_embeddings": tie_word_embeddings,
    }
    if bos_id is not None:
        kwargs["bos_token_id"] = int(bos_id)
    if eos_id is not None:
        kwargs["eos_token_id"] = int(eos_id)
    if pad_id is not None:
        kwargs["pad_token_id"] = int(pad_id)

    # Optional MoE / sliding-window / softcap / SSM / PLE traits
    n_experts = _arch_kv(kv, arch, "expert_count")
    if n_experts is not None:
        kwargs["num_experts"] = int(n_experts)
        kwargs["num_local_experts"] = int(n_experts)
    n_used = _arch_kv(kv, arch, "expert_used_count")
    if n_used is not None:
        kwargs["num_experts_per_tok"] = int(n_used)
    exp_ff = _arch_kv(kv, arch, "expert_feed_forward_length")
    if exp_ff is not None:
        kwargs["moe_intermediate_size"] = int(exp_ff)
    sh_ff = _arch_kv(kv, arch, "expert_shared_feed_forward_length")
    if sh_ff is not None:
        kwargs["shared_expert_intermediate_size"] = int(sh_ff)
    sw = _arch_kv(kv, arch, "attention.sliding_window")
    if sw is not None:
        kwargs["sliding_window"] = int(sw)
    softcap = _arch_kv(kv, arch, "final_logit_softcapping")
    if softcap is not None:
        kwargs["final_logit_softcapping"] = float(softcap)
    attn_softcap = _arch_kv(kv, arch, "attn_logit_softcapping")
    if attn_softcap is not None:
        kwargs["attn_logit_softcapping"] = float(attn_softcap)

    # Architecture-specific HF config construction (with graceful fallback to generic PretrainedConfig)
    try:
        cfg = AutoConfig.for_model(hf_type, **kwargs)
    except Exception:  # noqa: BLE001 - newer arch not yet in installed transformers
        cfg = PretrainedConfig(**kwargs)
        cfg.model_type = hf_type
    # Attach GGUF architecture provenance for downstream compat/loader checks
    cfg.gguf_architecture = arch
    return cfg


# ---------------------------------------------------------------------------
# Canonical GGUF tensor -> HF module/parameter mapping
# ---------------------------------------------------------------------------

# Non-layer (global) GGUF tensor mappings
_GLOBAL_GGUF_TO_HF: dict[str, str] = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "token_embd_norm.weight": "model.embedding_norm.weight",  # LFM2
    "output.weight": "lm_head.weight",
    "per_layer_token_embd.weight": "model.per_layer_token_embd.weight",
    "output_hc_norm.weight": "model.hyper_connection_mixer.hc_norm.weight",
    "output_hc_down.weight": "model.hyper_connection_mixer.input_mix_weight_down.weight",
    "output_hc_up.weight": "model.hyper_connection_mixer.input_mix_weight_up.weight",
}

# Standard per-layer GGUF suffix -> HF relative suffix (under `model.layers.{i}.`)
_STD_LAYER_GGUF_TO_HF: dict[str, str] = {
    # Attention projections
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_q.bias": "self_attn.q_proj.bias",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_k.bias": "self_attn.k_proj.bias",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_v.bias": "self_attn.v_proj.bias",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_output.bias": "self_attn.o_proj.bias",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_sinks.weight": "self_attn.sinks",
    # Norms
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
    # Dense MLP
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    # MoE router & shared experts
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "ffn_gate_inp.bias": "mlp.gate.bias",
    "exp_probs_b.bias": "mlp.gate.e_score_correction_bias",
    "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
    "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
    # 3D MoE expert stacks
    "ffn_gate_exps.weight": "mlp.experts.gate_proj",
    "ffn_up_exps.weight": "mlp.experts.up_proj",
    "ffn_down_exps.weight": "mlp.experts.down_proj",
    "ffn_gate_up_exps.weight": "mlp.experts.gate_up_proj",
    "ffn_gate_up_exps.bias": "mlp.experts.gate_up_proj_bias",
    "ffn_down_exps.bias": "mlp.experts.down_proj_bias",
    # Qwen3.5 / Qwen4Exp SSM / Linear Attention
    "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_a": "linear_attn.A_log",
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "ssm_norm.weight": "linear_attn.norm.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight",
    "attn_gate.weight": "linear_attn.in_proj_z.weight",
    # Qwen4Exp Hyper-Connections, PLE & QSA Indexer
    "hc_attn_norm.weight": "attn_hyper_connection.hc_norm.weight",
    "hc_attn_down.weight": "attn_hyper_connection.input_mix_weight_down.weight",
    "hc_attn_up.weight": "attn_hyper_connection.input_mix_weight_up.weight",
    "hc_attn_inject.weight": "attn_hyper_connection.block_inject_weight.weight",
    "hc_ffn_norm.weight": "mlp_hyper_connection.hc_norm.weight",
    "hc_ffn_down.weight": "mlp_hyper_connection.input_mix_weight_down.weight",
    "hc_ffn_up.weight": "mlp_hyper_connection.input_mix_weight_up.weight",
    "hc_ffn_inject.weight": "mlp_hyper_connection.block_inject_weight.weight",
    "ple_key.weight": "ple.key_proj.weight",
    "ple_value.weight": "ple.value_proj.weight",
    "ple_norm_key.weight": "ple.norm_key.weight",
    "ple_norm_query.weight": "ple.norm_query.weight",
    "ple_norm_conv.weight": "ple.norm_conv.weight",
    "ple_conv1d.weight": "ple.conv1d.weight",
    "indexer.q_norm.weight": "self_attn.indexer.q_layernorm.weight",
    "indexer.k_norm.weight": "self_attn.indexer.k_layernorm.weight",
    # LFM2 shortconv
    "shortconv.conv.weight": "conv.conv.weight",
    "shortconv.in_proj.weight": "conv.in_proj.weight",
    "shortconv.out_proj.weight": "conv.out_proj.weight",
}

# DeepSeek-V4.1 overrides (exact match to deepseek41.cpp <-> DeepseekV41ForCausalLM)
_DEEPSEEK41_LAYER_GGUF_TO_HF: dict[str, str] = {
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
    "hc_attn_fn.weight": "hc_attn_fn",
    "hc_attn_base.weight": "hc_attn_base",
    "hc_attn_scale.weight": "hc_attn_scale",
    "hc_ffn_fn.weight": "hc_ffn_fn",
    "hc_ffn_base.weight": "hc_ffn_base",
    "hc_ffn_scale.weight": "hc_ffn_scale",
    "engram_kv.weight": "engram.wkv.weight",
    "engram_gate.weight": "engram.gate_weight",
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "exp_probs_b.bias": "mlp.gate.bias",
    "ffn_gate_exps.weight": "mlp.experts.gate_proj",
    "ffn_up_exps.weight": "mlp.experts.up_proj",
    "ffn_down_exps.weight": "mlp.experts.down_proj",
    "ffn_gate_shexp.weight": "mlp.shared_experts.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_experts.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_experts.down_proj.weight",
}

# Canonical fused GGUF layer suffixes -> HF module prefixes per constituent slice
_FUSED_SUFFIX_HF_MODULES: dict[str, tuple[str, ...]] = {
    "attn_qkv_gate.weight": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
    "ssm_beta_alpha.weight": ("linear_attn.in_proj_b", "linear_attn.in_proj_a"),
    "attn_qkv.weight": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "ffn_gate_up.weight": ("mlp.gate_proj", "mlp.up_proj"),
    "hc_attn_down_inject.weight": (
        "attn_hyper_connection.input_mix_weight_down",
        "attn_hyper_connection.block_inject_weight",
    ),
    "hc_ffn_down_inject.weight": (
        "mlp_hyper_connection.input_mix_weight_down",
        "mlp_hyper_connection.block_inject_weight",
    ),
}

# Multi-GGUF -> single concatenated HF weight targets (dim-0 concat)
_CONCAT_LAYER_GGUF_TO_HF: dict[str, dict[str, tuple[tuple[str, ...], str]]] = {
    "qwen4exp": {
        "indexer.q_proj.weight": (
            ("indexer.q_proj.weight", "indexer.k_proj.weight"),
            "self_attn.indexer.index_qk_proj.weight",
        ),
        "indexer.k_proj.weight": (
            ("indexer.q_proj.weight", "indexer.k_proj.weight"),
            "self_attn.indexer.index_qk_proj.weight",
        ),
    },
}

_EXPERT_STACK_SUFFIXES: frozenset[str] = frozenset(
    {
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
        "ffn_gate_up_exps.weight",
    }
)


def map_gguf_tensor_to_hf(
    gguf_name: str,
    arch: str,
    config: Any = None,
) -> HFTargetMapping | None:
    """Map one GGUF tensor name to its canonical HF parameter/module path(s).

    Returns ``None`` for auxiliary/unmapped tensors (e.g., MTP draft heads or vision-only
    tensors not present in the text CausalLM skeleton).
    """
    layer_idx = tensor_layer_index(gguf_name)
    frozen_table = is_frozen_table_tensor(gguf_name, arch)

    if layer_idx is None:
        if gguf_name == "per_layer_token_embd.weight" and arch == "qwen4exp":
            ple_ids = getattr(config, "ple_layer_ids", None) if config is not None else None
            # Qwen4ExpTextConfig stores 1-indexed ple_layer_ids ([2] -> layer index 1).
            ple_0idx = max(0, int(ple_ids[0]) - 1) if ple_ids else 1
            return HFTargetMapping(
                gguf_name=gguf_name,
                hf_targets=(f"model.layers.{ple_0idx}.ple.ple_embedding.ngram_embedding.weight",),
                is_frozen_table=True,
                layer_index=None,
            )
        hf_global = _GLOBAL_GGUF_TO_HF.get(gguf_name)
        if hf_global is None:
            return None
        return HFTargetMapping(
            gguf_name=gguf_name,
            hf_targets=(hf_global,),
            is_frozen_table=frozen_table,
            layer_index=None,
        )

    # Skip auxiliary/MTP blocks beyond num_hidden_layers cleanly (e.g. Qwen4Exp blk.40.*).
    if config is not None:
        n_layers = getattr(config, "num_hidden_layers", None)
        if n_layers is not None and layer_idx >= int(n_layers):
            return None

    suffix = _BLK_RE.match(gguf_name).group(2)  # type: ignore[union-attr]
    prefix = f"model.layers.{layer_idx}"

    # Concatenated multi-GGUF -> single HF weight (e.g. qwen4exp indexer q_proj + k_proj -> index_qk_proj)
    concat_table = _CONCAT_LAYER_GGUF_TO_HF.get(arch)
    if concat_table is not None and suffix in concat_table:
        src_suffixes, rel_target = concat_table[suffix]
        return HFTargetMapping(
            gguf_name=gguf_name,
            hf_targets=(f"{prefix}.{rel_target}",),
            is_fused=False,
            is_expert_stack=False,
            is_frozen_table=frozen_table,
            layer_index=layer_idx,
            concat_sources=tuple(f"blk.{layer_idx}.{s}" for s in src_suffixes),
        )

    # Fused GGUF tensors split across multiple HF modules (using _gguf_contracts.FUSED_GGUF_SPLITS)
    if suffix in FUSED_GGUF_SPLITS and suffix in _FUSED_SUFFIX_HF_MODULES:
        mods = tuple(f"{prefix}.{m}" for m in _FUSED_SUFFIX_HF_MODULES[suffix])
        return HFTargetMapping(
            gguf_name=gguf_name,
            hf_targets=mods,
            is_fused=True,
            is_expert_stack=False,
            is_frozen_table=frozen_table,
            layer_index=layer_idx,
        )

    if arch == "deepseek41":
        rel = _DEEPSEEK41_LAYER_GGUF_TO_HF.get(suffix)
    else:
        rel = _STD_LAYER_GGUF_TO_HF.get(suffix)

    if rel is None:
        return None

    return HFTargetMapping(
        gguf_name=gguf_name,
        hf_targets=(f"{prefix}.{rel}",),
        is_fused=False,
        is_expert_stack=suffix in _EXPERT_STACK_SUFFIXES,
        is_frozen_table=frozen_table,
        layer_index=layer_idx,
    )


def resolve_hf_submodule_for_gguf(model: Any, hf_path: str) -> tuple[Any, str] | None:
    """Locate ``(parent_module, attr_name)`` on ``model`` for a dotted ``hf_path``, or ``None``."""
    parts = hf_path.split(".")
    cur = model
    for p in parts[:-1]:
        if p.isdigit() and hasattr(cur, "__getitem__"):
            idx = int(p)
            if idx >= len(cur):
                return None
            cur = cur[idx]
        else:
            cur = getattr(cur, p, None)
            if cur is None:
                return None
    attr = parts[-1]
    if not hasattr(cur, attr):
        if attr in ("gate_proj", "up_proj") and (
            "gate_up_proj" in getattr(cur, "_parameters", {})
            or getattr(cur, "_actuator_split_gate_up", False)
        ):
            return cur, attr
        return None
    return cur, attr


def build_fused_slice_specs(
    model: Any,
    gguf_name: str,
    hf_module_paths: Sequence[str],
    total_rows: int,
) -> FusedSliceSpec | None:
    """Compute exact ``(row_offsets, row_counts)`` for a fused GGUF tensor from ``model`` shapes."""
    counts: list[int] = []
    offsets: list[int] = []
    cur_off = 0
    for mod_path in hf_module_paths:
        resolved = resolve_hf_submodule_for_gguf(model, mod_path)
        if resolved is None:
            return None
        parent, attr = resolved
        submod = getattr(parent, attr)
        out_f = getattr(submod, "out_features", None)
        if out_f is None:
            w = getattr(submod, "weight", None)
            if w is None or w.ndim < 1:
                return None
            out_f = int(w.shape[0])
        counts.append(int(out_f))
        offsets.append(cur_off)
        cur_off += int(out_f)

    if cur_off != total_rows:
        return None
    return FusedSliceSpec(
        gguf_tensor=gguf_name,
        hf_modules=tuple(hf_module_paths),
        row_offsets=tuple(offsets),
        row_counts=tuple(counts),
        total_rows=int(total_rows),
    )

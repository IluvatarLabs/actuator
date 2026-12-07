"""Consumer 24 GB GPU (1x or 2x RTX 3090) 4-bit NF4 OpenAI-compatible server for Qwen4.

Serves Qwen4-architecture 35B-A3B MoE models (default ``Qwen/Qwen4-35B-A3B``) on
consumer 24 GB CUDA GPUs + 64 GB host RAM using three memory-saving components:

1. Streaming per-expert 4-bit NF4 double quantization (:class:`FastNF4MoEExperts`), dequantizing
   only the active routed experts per token instead of all 256.
2. Explicit host CPU RAM placement of the ~38 GiB BF16 PLE/Engram ``ngram_embedding`` table
   pre-allocated once without duplicate concatenation spikes.
3. Cache-aware exact QSA sparse attention fastpath (:func:`patch_qwen4_qsa_inference_fastpath`)
   backed by Actuator's Triton ``qsa_sparse_attention`` kernel and chunked indexer scoring.

Example::

    python -m actuator.adapters.trl.serve_consumer \\
      --model Qwen/Qwen4-35B-A3B \\
      --placement 2gpu \\
      --host 127.0.0.1 --port 8000

Heavy CUDA / quantization dependencies (``bitsandbytes``, ``safetensors``, ``transformers``,
``huggingface_hub``) are imported lazily so CLI inspection and CPU unit tests run cleanly
without CUDA hardware.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import http.server
import json
import math
import os
import re
import resource
import socketserver
import struct
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "DEFAULT_MODEL",
    "FastNF4MoEExperts",
    "_render_qwen4_messages",
    "_start_local_openai_server",
    "build_openai_server",
    "generate_qwen4",
    "load_qwen4_consumer",
    "main",
    "parse_args",
    "patch_qwen4_qsa_inference_fastpath",
    "resolve_model_dir",
]

DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B"


# ---------------------------------------------------------------------------
# System / Memory Telemetry Helpers
# ---------------------------------------------------------------------------


def _host_rss_gib() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024.0**2), 3)
    except OSError:
        pass
    # On Linux ru_maxrss is in KiB; on macOS it is in bytes.
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = float(1024**3) if os.uname().sysname == "Darwin" else float(1024**2)
    return round(raw / divisor, 3)


def _host_peak_rss_gib() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024.0**2), 3)
    except OSError:
        pass
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = float(1024**3) if os.uname().sysname == "Darwin" else float(1024**2)
    return round(raw / divisor, 3)


def _gpu_mem_snapshot(devices: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not devices or not torch.cuda.is_available():
        return out
    for idx in devices:
        props = torch.cuda.get_device_properties(idx)
        free_b, total_b = torch.cuda.mem_get_info(idx)
        out[f"cuda:{idx}"] = {
            "name": props.name,
            "sm": f"sm_{props.major}{props.minor}",
            "total_gib": round(total_b / (1024.0**3), 3),
            "allocated_gib": round(torch.cuda.memory_allocated(idx) / (1024.0**3), 3),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated(idx) / (1024.0**3), 3),
            "reserved_gib": round(torch.cuda.memory_reserved(idx) / (1024.0**3), 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved(idx) / (1024.0**3), 3),
            "free_gib": round(free_b / (1024.0**3), 3),
        }
    return out


def _reset_gpu_peaks(devices: list[int]) -> None:
    if not devices or not torch.cuda.is_available():
        return
    for idx in devices:
        torch.cuda.reset_peak_memory_stats(idx)


def _sync_gpus(devices: list[int]) -> None:
    if not devices or not torch.cuda.is_available():
        return
    for idx in devices:
        torch.cuda.synchronize(idx)


# ---------------------------------------------------------------------------
# Per-Expert 4-bit NF4 MoE Experts Module
# ---------------------------------------------------------------------------


class FastNF4MoEExperts(nn.Module):
    """Per-expert 4-bit NF4 double-quantized MoE experts module.

    Quantizes each of the ``num_experts`` expert matrices (``gate_up_proj[e]`` and
    ``down_proj[e]``) independently with ``bitsandbytes.functional.quantize_4bit(quant_type="nf4",
    compress_statistics=True, blocksize=64)`` and dequantizes only the active routed experts
    during forward.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: Any,
        device: torch.device | str,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.act_fn = act_fn
        self.target_device = torch.device(device)
        self.gate_up_q: list[tuple[torch.Tensor, Any]] = []
        self.down_q: list[tuple[torch.Tensor, Any]] = []

    def load_gate_up_from_bf16(self, weight_3d_cpu: torch.Tensor) -> None:
        import bitsandbytes.functional as F_bnb

        expected = (self.num_experts, 2 * self.intermediate_dim, self.hidden_dim)
        if tuple(weight_3d_cpu.shape) != expected:
            raise ValueError(
                f"Expected gate_up_proj shape {expected}, got {tuple(weight_3d_cpu.shape)}"
            )
        self.gate_up_q = []
        dev = self.target_device
        with torch.cuda.device(dev):
            for e in range(self.num_experts):
                w_e = weight_3d_cpu[e].to(device=dev, dtype=torch.bfloat16, non_blocking=False)
                qw, qs = F_bnb.quantize_4bit(
                    w_e, quant_type="nf4", compress_statistics=True, blocksize=64
                )
                self.gate_up_q.append((qw, qs))
                del w_e

    def load_down_from_bf16(self, weight_3d_cpu: torch.Tensor) -> None:
        import bitsandbytes.functional as F_bnb

        expected = (self.num_experts, self.hidden_dim, self.intermediate_dim)
        if tuple(weight_3d_cpu.shape) != expected:
            raise ValueError(
                f"Expected down_proj shape {expected}, got {tuple(weight_3d_cpu.shape)}"
            )
        self.down_q = []
        dev = self.target_device
        with torch.cuda.device(dev):
            for e in range(self.num_experts):
                w_e = weight_3d_cpu[e].to(device=dev, dtype=torch.bfloat16, non_blocking=False)
                qw, qs = F_bnb.quantize_4bit(
                    w_e, quant_type="nf4", compress_statistics=True, blocksize=64
                )
                self.down_q.append((qw, qs))
                del w_e

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        import bitsandbytes.functional as F_bnb

        dev = hidden_states.device
        dev_ctx = torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()
        with dev_ctx:
            if hidden_states.shape[0] == 1:
                x = hidden_states
                idxs = top_k_index[0].tolist()
                wts = top_k_weights[0]
                out = torch.zeros_like(x)
                for k_pos, e in enumerate(idxs):
                    if e < 0 or e >= self.num_experts:
                        continue
                    gu_qw, gu_qs = self.gate_up_q[e]
                    gu_w = F_bnb.dequantize_4bit(gu_qw, gu_qs).to(dtype=x.dtype)
                    gate, up = F.linear(x, gu_w).chunk(2, dim=-1)
                    act = self.act_fn(gate) * up
                    dn_qw, dn_qs = self.down_q[e]
                    dn_w = F_bnb.dequantize_4bit(dn_qw, dn_qs).to(dtype=act.dtype)
                    out = out + F.linear(act, dn_w).to(out.dtype) * wts[k_pos]
                return out

            final_hidden_states = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
                expert_mask = expert_mask.permute(2, 1, 0)
                expert_hit = (
                    torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()
                )

            for e in expert_hit:
                if e == self.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e])
                current_state = hidden_states[token_idx]

                gu_qw, gu_qs = self.gate_up_q[e]
                gu_w = F_bnb.dequantize_4bit(gu_qw, gu_qs).to(dtype=current_state.dtype)
                gate, up = F.linear(current_state, gu_w).chunk(2, dim=-1)
                del gu_w
                act = self.act_fn(gate) * up

                dn_qw, dn_qs = self.down_q[e]
                dn_w = F_bnb.dequantize_4bit(dn_qw, dn_qs).to(dtype=act.dtype)
                cur_out = F.linear(act, dn_w)
                del dn_w

                cur_out = cur_out * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(
                    0, token_idx, cur_out.to(final_hidden_states.dtype)
                )

            return final_hidden_states


# ---------------------------------------------------------------------------
# Cache-Aware Exact QSA Fastpath (Prefill + Decode with DynamicCache)
# ---------------------------------------------------------------------------


def patch_qwen4_qsa_inference_fastpath(
    model: nn.Module,
    *,
    q_chunk: int = 512,
) -> dict[str, Any]:
    """Patch Qwen4 QSA attention + indexer for both ``cache=None`` and ``cache is not None``.

    Installs Actuator's :func:`patch_qwen4_qsa_fastpath` first for the uncached path, then
    wraps each ``Qwen4MoeTextAttention`` and its indexer so cached prefill and decode also run
    chunked indexer scoring and Actuator's Triton ``qsa_sparse_attention`` kernel without dense
    ``[B, 1, T_q, T_kv]`` boolean masks or ``[B, T_q, 4, T_kv / 4]`` FP32 score allocations.
    """
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    from actuator.adapters.trl.fastpath.qwen4_qsa import (
        patch_qwen4_qsa_fastpath,
        qsa_sparse_attention,
    )

    base_report = patch_qwen4_qsa_fastpath(model, q_chunk=q_chunk)
    patched = 0

    for mod in model.modules():
        if not isinstance(mod, mq.Qwen4MoeTextAttention):
            continue
        attn = mod
        indexer = attn.indexer

        def _make_cached_indexer(idx_mod: Any, chunk_sz: int) -> Any:
            def _fwd(
                hidden_states: torch.Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor],
                attention_mask: torch.Tensor,
                cache: Any = None,
                **kwargs: Any,
            ) -> torch.Tensor:
                if cache is None and kwargs.get("past_key_values") is not None:
                    cache = kwargs.pop("past_key_values")
                batch_size, seq_length, _ = hidden_states.shape
                hidden_shape = (batch_size, seq_length, -1, idx_mod.index_head_dim)
                group_size = idx_mod.compress_ratio
                tail = (
                    cache.get_compression_tail(idx_mod.layer_idx) if cache is not None else None
                )

                cos, sin = position_embeddings
                qk = idx_mod.index_qk_proj(hidden_states)
                q, k = torch.split(
                    qk,
                    [
                        idx_mod.index_n_heads * idx_mod.index_head_dim,
                        idx_mod.index_kv_heads * idx_mod.index_head_dim,
                    ],
                    dim=-1,
                )
                del qk
                q = idx_mod.q_layernorm(q.reshape(*hidden_shape))
                q = mq.apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
                k = k.reshape(*hidden_shape).squeeze(2)

                rope_dim = cos.shape[-1]
                states = torch.cat(
                    (k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1
                )
                groups, tail = mq.prepare_compression_groups(
                    states, attention_mask, group_size=group_size, tail=tail
                )
                del states
                keys, cos_groups, sin_groups = groups.split(
                    [idx_mod.index_head_dim, rope_dim, rope_dim], dim=-1
                )
                k_comp = idx_mod.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
                k_comp = mq.apply_rotary_pos_emb(
                    k_comp.unsqueeze(2),
                    cos=cos_groups[:, :, 0],
                    sin=sin_groups[:, :, 0],
                    unsqueeze_dim=2,
                ).squeeze(2)
                del keys, cos_groups, sin_groups, k

                if cache is not None:
                    k_comp = cache.update_compressed_states(
                        k_comp,
                        idx_mod.layer_idx,
                        attention_mask,
                        seq_length,
                        group_size=group_size,
                        tail=tail,
                        groups=groups,
                    )
                del groups

                k_t_fp32 = k_comp.transpose(-1, -2).float().unsqueeze(1)
                scale_denom = math.sqrt(idx_mod.index_head_dim)

                if seq_length <= chunk_sz:
                    scores = torch.matmul(q.float(), k_t_fp32)
                    scores.relu_()
                    scores = scores.sum(dim=-2) / scale_denom
                    return mq.select_compression_indices(
                        scores, attention_mask, idx_mod.token_budget, group_size=group_size
                    )

                attn_mask_2d = torch.atleast_2d(attention_mask)
                mask_len = int(attn_mask_2d.shape[-1])
                parts: list[torch.Tensor] = []
                for start in range(0, seq_length, chunk_sz):
                    end = min(seq_length, start + chunk_sz)
                    q_slice = q[:, start:end, :, :].float()
                    scores_c = torch.matmul(q_slice, k_t_fp32)
                    scores_c.relu_()
                    scores_c = scores_c.sum(dim=-2) / scale_denom
                    mask_slice = attn_mask_2d[:, : mask_len - seq_length + end]
                    parts.append(
                        mq.select_compression_indices(
                            scores_c, mask_slice, idx_mod.token_budget, group_size=group_size
                        )
                    )
                return torch.cat(parts, dim=1)

            return _fwd

        def _make_cached_attn(attn_mod: Any) -> Any:
            def _fwd(
                hidden_states: torch.Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor],
                attention_mask: torch.Tensor | None = None,
                cache: Any = None,
                **kwargs: Any,
            ) -> tuple[torch.Tensor, torch.Tensor | None]:
                active_cache = cache if cache is not None else kwargs.pop("past_key_values", None)
                input_shape = hidden_states.shape[:-1]
                head_dim = int(attn_mod.head_dim)
                hidden_shape = (*input_shape, -1, head_dim)

                query_states, gate = torch.chunk(
                    attn_mod.q_proj(hidden_states).view(*input_shape, -1, head_dim * 2), 2, dim=-1
                )
                gate = gate.reshape(*input_shape, -1)

                query_states = attn_mod.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
                key_states = attn_mod.k_norm(
                    attn_mod.k_proj(hidden_states).view(hidden_shape)
                ).transpose(1, 2)
                value_states = attn_mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                cos, sin = position_embeddings
                query_states, key_states = mq.apply_rotary_pos_emb(
                    query_states, key_states, cos, sin
                )

                if active_cache is not None:
                    key_states, value_states = active_cache.update(
                        key_states, value_states, attn_mod.layer_idx, kwargs=kwargs
                    )

                topk_indices = attn_mod.indexer(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    cache=active_cache,
                    **kwargs,
                )

                attn_output = qsa_sparse_attention(
                    query_states,
                    key_states,
                    value_states,
                    topk_indices,
                    scaling=float(attn_mod.scaling),
                    dropout_p=0.0,
                )
                attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                attn_output = attn_output * torch.sigmoid(gate)
                attn_output = attn_mod.o_proj(attn_output)
                return attn_output, None

            return _fwd

        indexer.forward = _make_cached_indexer(indexer, q_chunk)
        attn.forward = _make_cached_attn(attn)
        patched += 1

    return {
        "base_fastpath": base_report,
        "cache_aware_qsa_modules": patched,
        "q_chunk": int(q_chunk),
    }


# ---------------------------------------------------------------------------
# Streaming Consumer Loader (2x 24 GB or 1x 24 GB, Zero Load-Time OOM)
# ---------------------------------------------------------------------------


def resolve_model_dir(model_ref: str) -> Path:
    """Resolve an existing local model directory or download a Hugging Face Hub snapshot."""
    candidate = Path(model_ref).expanduser()
    if candidate.is_dir():
        return candidate
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_ref))


def _set_nested_attr(root: nn.Module, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur: Any = root
    for part in parts[:-1]:
        cur = getattr(cur, part)
    setattr(cur, parts[-1], value)


def _get_parent_and_leaf(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    cur: Any = root
    for part in parts[:-1]:
        cur = getattr(cur, part)
    return cur, parts[-1]


def _make_bnb_linear4bit(
    weight_cpu: torch.Tensor,
    bias_cpu: torch.Tensor | None,
    device: torch.device,
) -> nn.Module:
    import bitsandbytes as bnb

    out_f, in_f = int(weight_cpu.shape[0]), int(weight_cpu.shape[1])
    lin = bnb.nn.Linear4bit(
        in_f,
        out_f,
        bias=(bias_cpu is not None),
        compute_dtype=torch.bfloat16,
        compress_statistics=True,
        quant_type="nf4",
    )
    lin.weight = bnb.nn.Params4bit(
        weight_cpu.to(dtype=torch.bfloat16).contiguous(),
        requires_grad=False,
        compress_statistics=True,
        quant_type="nf4",
    ).to(device)
    if bias_cpu is not None:
        lin.bias = nn.Parameter(
            bias_cpu.to(device=device, dtype=torch.bfloat16), requires_grad=False
        )
    return lin


def load_qwen4_consumer(
    model_path: str,
    *,
    placement: str = "2gpu",
    split_layer: int = 20,
    quantize_linears_4bit: bool = False,
    q_chunk: int = 512,
) -> tuple[Any, Any, dict[str, Any]]:
    """Stream-load Qwen4-35B-A3B directly into 4-bit NF4 on 2x or 1x 24 GB GPUs + CPU PLE."""
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    t0 = time.perf_counter()
    snap = resolve_model_dir(model_path)
    index_path = snap / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Expected sharded checkpoint index at {index_path}; "
            f"check that {model_path!r} is a valid Qwen4 safetensors snapshot."
        )

    tokenizer = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    cfg = AutoConfig.from_pretrained(str(snap))
    text_cfg = cfg.text_config if hasattr(cfg, "text_config") else cfg
    text_cfg.use_cache = True
    text_cfg.output_router_logits = False

    n_layers = int(text_cfg.num_hidden_layers)
    if placement == "2gpu":
        if torch.cuda.device_count() < 2:
            raise RuntimeError(
                f"Need >=2 CUDA GPUs for placement='2gpu', found {torch.cuda.device_count()}"
            )
        if not (0 < split_layer < n_layers):
            raise ValueError(f"split_layer must satisfy 0 < split_layer < {n_layers}, got {split_layer}")
        devices = [0, 1]

        def _layer_device(layer_idx: int) -> torch.device:
            return torch.device("cuda:0") if layer_idx < split_layer else torch.device("cuda:1")

        embed_dev = torch.device("cuda:0")
        head_dev = torch.device("cuda:1")
    elif placement == "1gpu":
        if torch.cuda.device_count() < 1:
            raise RuntimeError("No CUDA GPU found for placement='1gpu'")
        devices = [0]

        def _layer_device(layer_idx: int) -> torch.device:
            del layer_idx
            return torch.device("cuda:0")

        embed_dev = torch.device("cuda:0")
        head_dev = torch.device("cuda:0")
    else:
        raise ValueError(f"Unsupported placement: {placement!r} (expected '2gpu' or '1gpu')")

    _reset_gpu_peaks(devices)

    # 1. Construct skeleton on meta device (0 bytes RAM/VRAM)
    with torch.device("meta"):
        model = mq.Qwen4MoeForCausalLM(text_cfg)

    # 2. Replace each Qwen4MoeTextExperts with FastNF4MoEExperts on its target GPU
    for layer_idx in range(n_layers):
        layer = model.model.layers[layer_idx]
        old_exp = layer.mlp.experts
        layer.mlp.experts = FastNF4MoEExperts(
            num_experts=old_exp.num_experts,
            hidden_dim=old_exp.hidden_dim,
            intermediate_dim=old_exp.intermediate_dim,
            act_fn=old_exp.act_fn,
            device=_layer_device(layer_idx),
        )

    # 3. Materialize non-checkpoint / computed buffers cleanly on their target devices
    model.model.rotary_emb = mq.Qwen4MoeTextRotaryEmbedding(text_cfg).to(embed_dev)
    ple_meta_shape: tuple[int, int] | None = None
    ple_layer_idx: int | None = None
    for layer_idx, layer in enumerate(model.model.layers):
        if getattr(layer, "ple", None) is not None:
            ple_layer_idx = layer_idx
            ple_dev = _layer_device(layer_idx)
            ple_emb = layer.ple.ple_embedding
            ple_meta_shape = tuple(int(x) for x in ple_emb.ngram_embedding.weight.shape)
            ple_emb.register_buffer(
                "ngram_heads_vocab_sizes",
                torch.tensor(ple_emb.head_vocab_sizes, dtype=torch.long, device=ple_dev),
                persistent=True,
            )
            ple_emb.register_buffer(
                "ngram_heads_offsets",
                torch.tensor(ple_emb.head_offsets, dtype=torch.long, device=ple_dev),
                persistent=True,
            )
            ple_emb.register_buffer(
                "layer_multipliers",
                mq._build_layer_multipliers(
                    ple_emb.unigram_vocab_size,
                    ple_emb.ngram_size,
                    ple_emb.ple_layer_index,
                    ple_emb.seed,
                ).to(device=ple_dev),
                persistent=True,
            )

    # 4. Pre-allocate ONE contiguous BF16 CPU buffer for the ~38 GiB PLE ngram_embedding
    if ple_meta_shape is None or ple_layer_idx is None:
        raise RuntimeError("Could not locate PLE ngram_embedding module on Qwen4 model skeleton")
    print(
        f"[load] Pre-allocating CPU PLE ngram_embedding {ple_meta_shape} BF16 "
        f"({ple_meta_shape[0] * ple_meta_shape[1] * 2 / 1024**3:.2f} GiB)...",
        flush=True,
    )
    ple_cpu_table = torch.empty(ple_meta_shape, dtype=torch.bfloat16, device="cpu")

    # 5. Read safetensors index and pre-scan shard row counts for ngram_embedding.shard_k
    idx_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_data["weight_map"]

    by_shard: dict[str, list[str]] = {}
    ngram_shard_re = re.compile(r"ngram_embedding\.shard_(\d+)\.weight$")
    ngram_shard_rows: dict[int, int] = {}

    for ckpt_key, shard_name in weight_map.items():
        by_shard.setdefault(shard_name, []).append(ckpt_key)

    for shard_name, keys in sorted(by_shard.items()):
        if not any("ngram_embedding.shard_" in k for k in keys):
            continue
        with open(snap / shard_name, "rb") as fh:
            hlen = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hlen))
        for k in keys:
            m = ngram_shard_re.search(k)
            if m:
                ngram_shard_rows[int(m.group(1))] = int(hdr[k]["shape"][0])

    ngram_offsets: dict[int, int] = {}
    cur_row = 0
    for k_idx in sorted(ngram_shard_rows):
        ngram_offsets[k_idx] = cur_row
        cur_row += ngram_shard_rows[k_idx]
    if cur_row != ple_meta_shape[0]:
        raise RuntimeError(f"PLE shard rows {cur_row} != expected {ple_meta_shape[0]}")

    layer_re = re.compile(r"^model\.layers\.(\d+)\.")

    def _target_dev_for_key(model_key: str) -> torch.device:
        m = layer_re.match(model_key)
        if m:
            return _layer_device(int(m.group(1)))
        if model_key.startswith("model.embed_tokens"):
            return embed_dev
        return head_dev

    # Keep tiny routers, norms, embeddings, lm_head, GDN scalar gates, and QSA indexer in BF16.
    linear4_exclude_leaves = {
        "gate",
        "shared_expert_gate",
        "lm_head",
        "in_proj_a",
        "in_proj_b",
        "index_qk_proj",
    }

    linear_modules: dict[str, nn.Linear] = {}
    if quantize_linears_4bit:
        for mod_name, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                leaf = mod_name.rsplit(".", 1)[-1]
                if leaf not in linear4_exclude_leaves and mod_name.startswith("model.layers."):
                    linear_modules[mod_name] = mod

    pending_linear_weights: dict[str, torch.Tensor] = {}
    pending_linear_biases: dict[str, torch.Tensor] = {}

    n_shards = len(by_shard)
    n_experts_quantized = 0
    n_linears_quantized = 0
    n_ple_shards = 0
    n_skipped_non_lm = 0

    print(
        f"[load] Streaming {n_shards} safetensors shards (placement={placement}, "
        f"quantize_linears_4bit={quantize_linears_4bit})...",
        flush=True,
    )

    for shard_i, (shard_name, keys) in enumerate(sorted(by_shard.items()), start=1):
        with safe_open(str(snap / shard_name), framework="pt", device="cpu") as sf:
            for ckpt_key in keys:
                if ckpt_key.startswith("model.visual.") or ckpt_key.startswith("mtp."):
                    n_skipped_non_lm += 1
                    continue

                if ckpt_key.startswith("model.language_model."):
                    model_key = "model." + ckpt_key[len("model.language_model.") :]
                else:
                    model_key = ckpt_key

                # Case A: PLE ngram_embedding shard -> copy directly into pre-allocated CPU table
                m_ng = ngram_shard_re.search(model_key)
                if m_ng:
                    s_idx = int(m_ng.group(1))
                    row0 = ngram_offsets[s_idx]
                    t_cpu = sf.get_tensor(ckpt_key)
                    ple_cpu_table[row0 : row0 + t_cpu.shape[0]].copy_(t_cpu)
                    del t_cpu
                    n_ple_shards += 1
                    continue

                # Case B: 3D MoE expert weights -> quantize per-expert to 4-bit NF4 on target GPU
                if model_key.endswith(".mlp.experts.gate_up_proj"):
                    m_l = layer_re.match(model_key)
                    assert m_l is not None
                    t_cpu = sf.get_tensor(ckpt_key)
                    model.model.layers[int(m_l.group(1))].mlp.experts.load_gate_up_from_bf16(t_cpu)
                    del t_cpu
                    n_experts_quantized += 1
                    continue
                if model_key.endswith(".mlp.experts.down_proj"):
                    m_l = layer_re.match(model_key)
                    assert m_l is not None
                    t_cpu = sf.get_tensor(ckpt_key)
                    model.model.layers[int(m_l.group(1))].mlp.experts.load_down_from_bf16(t_cpu)
                    del t_cpu
                    n_experts_quantized += 1
                    continue

                # Case C: Optional 4-bit NF4 quantization for non-expert linear projections (1x 24 GB)
                if quantize_linears_4bit and "." in model_key:
                    parent_mod_name, leaf_param = model_key.rsplit(".", 1)
                    if parent_mod_name in linear_modules:
                        t_cpu = sf.get_tensor(ckpt_key)
                        if leaf_param == "weight":
                            if linear_modules[parent_mod_name].bias is None:
                                dev = _target_dev_for_key(model_key)
                                lin4 = _make_bnb_linear4bit(t_cpu, None, dev)
                                _set_nested_attr(model, parent_mod_name, lin4)
                                n_linears_quantized += 1
                            else:
                                pending_linear_weights[parent_mod_name] = t_cpu
                        elif leaf_param == "bias":
                            pending_linear_biases[parent_mod_name] = t_cpu
                        if (
                            parent_mod_name in pending_linear_weights
                            and parent_mod_name in pending_linear_biases
                        ):
                            dev = _target_dev_for_key(model_key)
                            lin4 = _make_bnb_linear4bit(
                                pending_linear_weights.pop(parent_mod_name),
                                pending_linear_biases.pop(parent_mod_name),
                                dev,
                            )
                            _set_nested_attr(model, parent_mod_name, lin4)
                            n_linears_quantized += 1
                        del t_cpu
                        continue

                # Case D: Regular parameter or buffer -> move to target device
                parent_mod, leaf = _get_parent_and_leaf(model, model_key)
                t_cpu = sf.get_tensor(ckpt_key)
                dev = _target_dev_for_key(model_key)
                if leaf in parent_mod._parameters:
                    cur_p = parent_mod._parameters[leaf]
                    dst_dtype = (
                        torch.float32
                        if (leaf in ("A_log", "dt_bias") or t_cpu.dtype == torch.float32)
                        else torch.bfloat16
                    )
                    if cur_p is not None and tuple(cur_p.shape) != tuple(t_cpu.shape):
                        raise RuntimeError(
                            f"Shape mismatch on {model_key}: meta={tuple(cur_p.shape)} "
                            f"ckpt={tuple(t_cpu.shape)}"
                        )
                    parent_mod.register_parameter(
                        leaf, nn.Parameter(t_cpu.to(device=dev, dtype=dst_dtype), requires_grad=False)
                    )
                elif leaf in parent_mod._buffers:
                    non_persistent = getattr(parent_mod, "_non_persistent_buffers_set", set())
                    parent_mod.register_buffer(
                        leaf,
                        t_cpu.to(device=dev),
                        persistent=(leaf not in non_persistent),
                    )
                else:
                    raise RuntimeError(f"Unexpected checkpoint key {ckpt_key} -> {model_key}")
                del t_cpu

        if shard_i % 8 == 0 or shard_i == n_shards:
            mem = _gpu_mem_snapshot(devices)
            gpu_str = " | ".join(f"{k}={v['allocated_gib']:.2f}GiB" for k, v in mem.items())
            print(
                f"[load] Shard {shard_i}/{n_shards} | {gpu_str} | Host RSS={_host_rss_gib():.2f}GiB",
                flush=True,
            )
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                fd = os.open(str(snap / shard_name), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass

    # Flush any remaining pending 4-bit linears without bias
    for mod_name, w_cpu in list(pending_linear_weights.items()):
        b_cpu = pending_linear_biases.pop(mod_name, None)
        dev = _target_dev_for_key(f"{mod_name}.weight")
        _set_nested_attr(model, mod_name, _make_bnb_linear4bit(w_cpu, b_cpu, dev))
        n_linears_quantized += 1
    pending_linear_weights.clear()

    # 6. Install pre-allocated CPU PLE table into ngram_embedding
    ple_emb_mod = model.model.layers[ple_layer_idx].ple.ple_embedding.ngram_embedding
    ple_emb_mod.register_parameter("weight", nn.Parameter(ple_cpu_table, requires_grad=False))

    # 7. Verify zero meta tensors remain
    meta_params = [n for n, p in model.named_parameters() if p.is_meta]
    meta_bufs = [n for n, b in model.named_buffers() if b is not None and b.is_meta]
    if meta_params or meta_bufs:
        raise RuntimeError(
            f"Unmaterialized meta tensors remain! params={meta_params[:8]} bufs={meta_bufs[:8]}"
        )

    # 8. Install cross-GPU pipeline boundary & active CUDA device guard for 2gpu mode
    if placement == "2gpu":

        def _wrap_cuda1_module(mod: nn.Module) -> None:
            orig_fwd = mod.forward
            dst = torch.device("cuda:1")

            def _cuda1_fwd(
                *args: Any, _orig: Any = orig_fwd, _dst: torch.device = dst, **kwargs: Any
            ) -> Any:
                new_args = tuple(
                    a.to(_dst) if isinstance(a, torch.Tensor) and a.device != _dst else a
                    for a in args
                )
                new_kwargs: dict[str, Any] = {}
                for k, v in kwargs.items():
                    if k == "position_embeddings" and isinstance(v, tuple):
                        new_kwargs[k] = tuple(
                            t.to(_dst) if isinstance(t, torch.Tensor) and t.device != _dst else t
                            for t in v
                        )
                    elif isinstance(v, torch.Tensor) and v.device != _dst:
                        new_kwargs[k] = v.to(_dst)
                    else:
                        new_kwargs[k] = v
                with torch.cuda.device(_dst):
                    return _orig(*new_args, **new_kwargs)

            mod.forward = _cuda1_fwd  # type: ignore[method-assign]

        for layer_idx in range(split_layer, n_layers):
            _wrap_cuda1_module(model.model.layers[layer_idx])
        _wrap_cuda1_module(model.model.hyper_connection_mixer)
        _wrap_cuda1_module(model.lm_head)

    # 9. Patch cache-aware exact QSA Triton fastpath
    qsa_report = patch_qwen4_qsa_inference_fastpath(model, q_chunk=q_chunk)
    model.eval()

    gc.collect()
    for idx in devices:
        torch.cuda.empty_cache()

    load_sec = round(time.perf_counter() - t0, 2)
    load_info = {
        "model_path": str(snap),
        "placement": placement,
        "split_layer": split_layer if placement == "2gpu" else None,
        "quantize_linears_4bit": bool(quantize_linears_4bit),
        "experts_quantized_tensors": n_experts_quantized,
        "linears_quantized_modules": n_linears_quantized,
        "ple_shards_loaded": n_ple_shards,
        "ple_device": str(ple_emb_mod.weight.device),
        "ple_gib": round(ple_emb_mod.weight.nbytes / (1024.0**3), 3),
        "skipped_non_lm_tensors": n_skipped_non_lm,
        "qsa_fastpath": qsa_report,
        "load_sec": load_sec,
        "host_rss_gib": _host_rss_gib(),
        "host_peak_rss_gib": _host_peak_rss_gib(),
        "gpu_memory_after_load": _gpu_mem_snapshot(devices),
    }
    print("[load] COMPLETE:", json.dumps(load_info, indent=2), flush=True)
    return model, tokenizer, load_info


# ---------------------------------------------------------------------------
# Chunked Prefill + Fast Greedy/Sampled Decode
# ---------------------------------------------------------------------------


def _render_qwen4_messages(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    reasoning_effort: str | None = "low",
    enable_thinking: bool | None = None,
) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    try:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
        if isinstance(rendered, str):
            return rendered
    except (TypeError, ValueError):
        pass
    try:
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if isinstance(rendered, str):
            return rendered
    except (TypeError, ValueError):
        pass
    parts = [f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>" for m in messages]
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


@torch.inference_mode()
def generate_qwen4(
    model: Any,
    tokenizer: Any,
    input_ids: list[int],
    *,
    max_new_tokens: int = 64,
    prefill_chunk: int = 2048,
    temperature: float = 0.0,
    top_p: float = 1.0,
    devices: list[int] | None = None,
) -> dict[str, Any]:
    """Run exact chunked prefill + cached decode with timing and VRAM telemetry."""
    from transformers.cache_utils import DynamicCache

    if not input_ids:
        raise ValueError("input_ids must be non-empty")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    if prefill_chunk < 1:
        raise ValueError(f"prefill_chunk must be >= 1, got {prefill_chunk}")

    if devices is None:
        if torch.cuda.is_available():
            devices = [0, 1] if torch.cuda.device_count() >= 2 else [0]
        else:
            devices = []

    embed_dev = next(model.model.embed_tokens.parameters()).device
    eos_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, (list, tuple)):
            eos_ids.update(int(x) for x in tokenizer.eos_token_id)
        else:
            eos_ids.add(int(tokenizer.eos_token_id))
    cfg_eos = getattr(getattr(model, "config", None), "eos_token_id", None)
    if cfg_eos is not None:
        if isinstance(cfg_eos, (list, tuple)):
            eos_ids.update(int(x) for x in cfg_eos)
        else:
            eos_ids.add(int(cfg_eos))
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)

    model_cfg = getattr(model, "config", None)
    if model_cfg is not None and hasattr(model_cfg, "get_text_config"):
        try:
            cache = DynamicCache(config=model_cfg)
        except TypeError:
            cache = DynamicCache()
    else:
        cache = DynamicCache()

    prompt_len = len(input_ids)
    ids_t = torch.tensor(input_ids, dtype=torch.long, device=embed_dev).unsqueeze(0)

    _sync_gpus(devices)
    _reset_gpu_peaks(devices)
    t_start = time.perf_counter()

    # Chunked prefill
    last_logits: torch.Tensor | None = None
    for start in range(0, prompt_len, prefill_chunk):
        end = min(prompt_len, start + prefill_chunk)
        chunk = ids_t[:, start:end]
        out = model.model(input_ids=chunk, cache=cache, use_cache=True)
        if end == prompt_len:
            last_h = out.last_hidden_state[:, -1:, :]
            last_logits = model.lm_head(last_h)[:, -1, :]
        del out

    assert last_logits is not None

    def _sample_next(logits: torch.Tensor) -> int:
        if temperature <= 0.0:
            return int(torch.argmax(logits, dim=-1).item())
        scaled = logits.float() / float(temperature)
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
            probs = torch.softmax(sorted_logits, dim=-1)
            cumprobs = torch.cumsum(probs, dim=-1)
            mask = cumprobs - probs > top_p
            sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
            probs = torch.softmax(sorted_logits, dim=-1)
            choice = torch.multinomial(probs, num_samples=1)
            return int(sorted_idx.gather(-1, choice).item())
        probs = torch.softmax(scaled, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    first_tok = _sample_next(last_logits)
    _sync_gpus(devices)
    t_first = time.perf_counter()
    ttft_sec = t_first - t_start

    generated: list[int] = [first_tok]
    finish_reason = "length"
    if first_tok in eos_ids:
        finish_reason = "stop"
    else:
        cur_tok = first_tok
        for _ in range(max_new_tokens - 1):
            step_ids = torch.tensor([[cur_tok]], dtype=torch.long, device=embed_dev)
            out = model.model(input_ids=step_ids, cache=cache, use_cache=True)
            logits = model.lm_head(out.last_hidden_state)[:, -1, :]
            cur_tok = _sample_next(logits)
            generated.append(cur_tok)
            if cur_tok in eos_ids:
                finish_reason = "stop"
                break

    _sync_gpus(devices)
    t_end = time.perf_counter()
    decode_sec = max(1e-6, t_end - t_first)
    decode_tokens = max(0, len(generated) - 1)
    decode_tok_s = (decode_tokens / decode_sec) if decode_tokens > 0 else 0.0
    prefill_tok_s = prompt_len / max(1e-6, ttft_sec)

    peak_mem = _gpu_mem_snapshot(devices)
    del cache, ids_t, last_logits
    gc.collect()
    if devices and torch.cuda.is_available():
        for idx in devices:
            torch.cuda.empty_cache()

    raw_text = tokenizer.decode(generated, skip_special_tokens=False)
    clean_text = tokenizer.decode(
        [t for t in generated if t not in eos_ids], skip_special_tokens=True
    )
    return {
        "prompt_tokens": prompt_len,
        "completion_tokens": len(generated),
        "decode_tokens_timed": decode_tokens,
        "ttft_sec": round(ttft_sec, 3),
        "prefill_tok_s": round(prefill_tok_s, 1),
        "decode_sec": round(decode_sec, 3),
        "decode_tok_s": round(decode_tok_s, 2),
        "total_sec": round(t_end - t_start, 3),
        "finish_reason": finish_reason,
        "raw_text": raw_text,
        "clean_text": clean_text,
        "gpu_memory_peak": peak_mem,
        "host_rss_gib": _host_rss_gib(),
    }


# ---------------------------------------------------------------------------
# OpenAI-Compatible Local HTTP Server
# ---------------------------------------------------------------------------


def build_openai_server(
    model: Any,
    tokenizer: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    devices: list[int] | None = None,
    prefill_chunk: int = 2048,
    model_name: str = DEFAULT_MODEL,
) -> socketserver.TCPServer:
    """Create a threaded OpenAI-compatible HTTP server exposing /health, /v1/models, and /v1/chat/completions."""
    lock = threading.Lock()
    active_devices = devices

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            del fmt, args

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/health":
                self._send_json(200, {"status": "ok", "model": model_name})
                return
            if path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_name,
                                "object": "model",
                                "owned_by": "actuator",
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/")
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                if not isinstance(req, dict):
                    raise ValueError("JSON request body must be an object")
            except (ValueError, UnicodeDecodeError) as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON request: {exc}"}})
                return

            messages = req.get("messages") or []
            if not isinstance(messages, list):
                self._send_json(400, {"error": {"message": "'messages' must be a list"}})
                return

            raw_max_tokens = req.get("max_tokens")
            if raw_max_tokens is None:
                raw_max_tokens = req.get("max_completion_tokens")
            try:
                max_tokens = max(1, int(raw_max_tokens if raw_max_tokens is not None else 512))
                temperature = float(
                    req["temperature"] if req.get("temperature") is not None else 0.0
                )
                top_p = float(req["top_p"] if req.get("top_p") is not None else 1.0)
            except (TypeError, ValueError) as exc:
                self._send_json(400, {"error": {"message": f"Invalid generation parameter: {exc}"}})
                return

            raw_ctk = req.get("chat_template_kwargs")
            ctk = raw_ctk if isinstance(raw_ctk, dict) else {}
            reasoning_effort = req.get("reasoning_effort")
            if reasoning_effort is None:
                reasoning_effort = ctk.get("reasoning_effort")
            enable_thinking = ctk.get("enable_thinking")
            if reasoning_effort is None and enable_thinking is None:
                reasoning_effort = "low"

            rendered = _render_qwen4_messages(
                tokenizer,
                messages,
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
            )
            ids = tokenizer.encode(rendered, add_special_tokens=False)
            if not ids:
                self._send_json(
                    400, {"error": {"message": "Rendered prompt tokenized to zero tokens"}}
                )
                return

            try:
                with lock:
                    res = generate_qwen4(
                        model,
                        tokenizer,
                        ids,
                        max_new_tokens=max_tokens,
                        prefill_chunk=prefill_chunk,
                        temperature=temperature,
                        top_p=top_p,
                        devices=active_devices,
                    )
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": {"message": f"{type(exc).__name__}: {exc}"}})
                return

            raw_txt = res["raw_text"]
            reasoning_txt = ""
            content_txt = res["clean_text"]
            if "</think>" in raw_txt:
                pre, post = raw_txt.split("</think>", 1)
                reasoning_txt = pre.replace("<think>", "").strip()
                for tok in ("<|im_end|>", "<|endoftext|>"):
                    post = post.replace(tok, "")
                content_txt = post.strip()

            resp_obj = {
                "id": f"chatcmpl-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": content_txt,
                            "reasoning_content": reasoning_txt or None,
                        },
                        "finish_reason": res["finish_reason"],
                    }
                ],
                "usage": {
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                },
            }
            self._send_json(200, resp_obj)

    class _ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    return _ThreadingServer((host, int(port)), _Handler)


def _start_local_openai_server(
    model: Any,
    tokenizer: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    devices: list[int] | None = None,
    prefill_chunk: int = 2048,
    model_name: str = DEFAULT_MODEL,
) -> tuple[socketserver.TCPServer, int]:
    """Start the OpenAI-compatible server on a background daemon thread and return ``(server, port)``."""
    srv = build_openai_server(
        model,
        tokenizer,
        host=host,
        port=port,
        devices=devices,
        prefill_chunk=prefill_chunk,
        model_name=model_name,
    )
    actual_port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, actual_port


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m actuator.adapters.trl.serve_consumer",
        description=(
            "Serve Qwen4-35B-A3B in 4-bit NF4 on 1x or 2x 24 GB consumer CUDA GPUs "
            "over an OpenAI-compatible HTTP API."
        ),
    )
    p.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Local model directory or Hugging Face Hub repo ID (default: {DEFAULT_MODEL}).",
    )
    p.add_argument(
        "--placement",
        choices=("2gpu", "1gpu"),
        default="2gpu",
        help="GPU placement strategy: '2gpu' pipeline split (default) or '1gpu'.",
    )
    p.add_argument(
        "--split-layer",
        type=int,
        default=20,
        help="Decoder layer index where 2gpu placement transitions from cuda:0 to cuda:1 (default: 20).",
    )
    p.add_argument(
        "--quantize-linears-4bit",
        action="store_true",
        default=False,
        help="Also quantize non-expert decoder linear projections to 4-bit NF4 (recommended for 1gpu 24 GB).",
    )
    p.add_argument(
        "--q-chunk",
        type=int,
        default=512,
        help="Query chunk size for chunked QSA indexer scoring (default: 512).",
    )
    p.add_argument(
        "--prefill-chunk",
        type=int,
        default=2048,
        help="Chunk size in tokens for chunked prefill (default: 2048).",
    )
    p.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1).",
    )
    p.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind TCP port (default: 8000).",
    )
    p.add_argument(
        "--served-model-name",
        default=None,
        help="Model ID exposed by /v1/models and /v1/chat/completions (defaults to --model).",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    devices = [0, 1] if args.placement == "2gpu" else [0]
    served_name = args.served_model_name or args.model

    model, tokenizer, _load_info = load_qwen4_consumer(
        args.model,
        placement=args.placement,
        split_layer=args.split_layer,
        quantize_linears_4bit=args.quantize_linears_4bit,
        q_chunk=args.q_chunk,
    )
    srv = build_openai_server(
        model,
        tokenizer,
        host=args.host,
        port=args.port,
        devices=devices,
        prefill_chunk=args.prefill_chunk,
        model_name=served_name,
    )
    actual_port = int(srv.server_address[1])
    print(
        f"[serve] OpenAI-compatible server listening on http://{args.host}:{actual_port}/v1 "
        f"(model={served_name!r}, placement={args.placement}, health=http://{args.host}:{actual_port}/health)",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

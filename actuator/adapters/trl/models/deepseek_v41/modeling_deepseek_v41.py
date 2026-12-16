"""Clean-room Hugging Face-compatible DeepSeek-V4.1 (``DeepseekV41ForCausalLM``).

Pure-PyTorch implementation derived from DeepSeek's MIT-licensed reference architecture
(``deepseek-ai/DeepSeek-V4.1-Flash-1214``):

- Multi-Head Latent Attention (MLA) with low-rank Q (``wq_a``/``q_norm``/``wq_b``),
  grouped low-rank output projection (``wo_a``/``wo_b``), learnable ``attn_sink``,
  sliding-window + compressed KV (``Compressor``), and DeepSeek Sparse Attention
  indexer (``Indexer``).
- Manifold-Constrained Hyper-Connections (mHC, ``hc_mult=4``) with differentiable
  Sinkhorn-Knopp doubly stochastic residual mixing.
- 384-expert SwiGLU MoE with ``sqrtsoftplus`` routing + shared expert + packed-GGUF
  3D expert parameter support (Regime C active-expert-only grouped GEMM).
- Engram n-gram hash table layers (``engram_layer_ids=[1, 14]``) compatible with
  both GGUF shared ``per_layer_token_embd`` and SSD-mmapped frozen tables.
- Supports zero-inflation ``with torch.device("meta"):`` instantiation, gradient
  checkpointing, PEFT LoRA, and KV-cache ``generate()``.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel

from actuator.adapters.trl.fastpath.gguf_kernels import gguf_grouped_mm, gguf_linear
from actuator.adapters.trl.models.deepseek_v41.configuration_deepseek_v41 import (
    DeepseekV41Config,
)
from actuator.compress._gguf_contracts import is_packed_expert_param

__all__ = [
    "DeepseekV41Attention",
    "DeepseekV41DecoderLayer",
    "DeepseekV41Engram",
    "DeepseekV41Experts",
    "DeepseekV41ForCausalLM",
    "DeepseekV41MoE",
    "DeepseekV41Model",
    "DeepseekV41RMSNorm",
    "register_deepseek_v41",
]


class DeepseekV41RMSNorm(nn.Module):
    """RMSNorm matching DeepSeek-V4.1's float32 variance & ``rms_norm_eps=1e-20``."""

    def __init__(self, hidden_size: int, eps: float = 1e-20) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f = x.float()
        var = x_f.square().mean(dim=-1, keepdim=True)
        normed = x_f * torch.rsqrt(var + self.eps)
        return (self.weight.float() * normed).to(dtype)


def _precompute_freqs_cis(
    dim: int,
    seqlen: int,
    base: float,
    rope_scaling: dict[str, Any] | None,
    device: torch.device,
) -> torch.Tensor:
    """Compute complex RoPE exponentials ``(seqlen, dim // 2)`` with optional YaRN scaling."""
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    if isinstance(rope_scaling, dict):
        orig_len = int(rope_scaling.get("original_max_position_embeddings", 0) or 0)
        factor = float(rope_scaling.get("factor", 1.0) or 1.0)
        if orig_len > 0 and factor > 1.0:
            beta_fast = float(rope_scaling.get("beta_fast", 32.0))
            beta_slow = float(rope_scaling.get("beta_slow", 1.0))

            def _corr_dim(rotations: float) -> float:
                return dim * math.log(orig_len / (rotations * 2.0 * math.pi)) / (2.0 * math.log(base))

            low = max(math.floor(_corr_dim(beta_fast)), 0)
            high = min(math.ceil(_corr_dim(beta_slow)), dim - 1)
            ramp = (
                (torch.arange(dim // 2, device=device, dtype=torch.float32) - low)
                / max(high - low, 1e-3)
            ).clamp(0.0, 1.0)
            smooth = 1.0 - ramp
            freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    positions = torch.arange(seqlen, device=device, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    return torch.polar(torch.ones_like(angles), angles)


def _apply_rotary_emb(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Out-of-place differentiable complex-pair rotary embedding for ``[B, S, D]`` or ``[B, S, H, D]``."""
    orig_dtype = x.dtype
    x_c = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if x_c.ndim == 3:
        fc = fc.view(1, x_c.size(1), x_c.size(-1))
    else:
        fc = fc.view(1, x_c.size(1), 1, x_c.size(-1))
    out = torch.view_as_real(x_c * fc).flatten(-2)
    return out.to(orig_dtype)


def _apply_rope_tail(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    rope_dim: int,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply rotary embedding to the trailing ``rope_dim`` channels without in-place mutation."""
    if rope_dim <= 0:
        return x
    head = x[..., :-rope_dim]
    tail = _apply_rotary_emb(x[..., -rope_dim:], freqs_cis, inverse=inverse)
    return torch.cat([head, tail], dim=-1)


def _hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable Sinkhorn-Knopp hyper-connection split matching DeepSeek-V4.1."""
    s0, s1, s2 = hc_scale[0], hc_scale[1], hc_scale[2]
    pre = torch.sigmoid(mixes[..., :hc_mult] * s0 + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * s1 + hc_base[hc_mult : 2 * hc_mult])
    comb_raw = mixes[..., 2 * hc_mult :] * s2 + hc_base[2 * hc_mult :]
    comb = comb_raw.unflatten(-1, (hc_mult, hc_mult))
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(max(0, sinkhorn_iters - 1)):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def _sparse_attn_torch(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Pure-PyTorch differentiable sparse MLA attention with learnable ``attn_sink`` bias.

    - ``q``: ``(B, M, H, D)``
    - ``kv``: ``(B, N, D)``
    - ``attn_sink``: ``(H,)``
    - ``topk_idxs``: ``(B, M, K)`` int32/int64 indices into ``kv`` (``-1`` = masked)
    """
    bsz, seqlen, n_heads, head_dim = q.shape
    topk = topk_idxs.size(-1)
    if topk == 0:
        return torch.zeros_like(q)

    valid = topk_idxs >= 0  # (B, M, K)
    safe_idx = topk_idxs.clamp(min=0).long()  # (B, M, K)
    flat_idx = safe_idx.reshape(bsz, seqlen * topk)
    kv_f = kv.float()
    gathered = torch.gather(
        kv_f,
        1,
        flat_idx.unsqueeze(-1).expand(bsz, seqlen * topk, head_dim),
    ).view(bsz, seqlen, topk, head_dim)

    scores = torch.einsum("bmhd,bmkd->bmhk", q.float(), gathered) * float(softmax_scale)
    scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))

    # Numerically stable softmax with virtual sink logit (value vector = 0)
    sink = attn_sink.float().view(1, 1, n_heads, 1)
    row_max = scores.amax(dim=-1, keepdim=True)
    max_all = torch.maximum(row_max.clamp_min(-1e30), sink)
    exp_scores = torch.where(valid.unsqueeze(2), torch.exp(scores - max_all), torch.zeros_like(scores))
    denom = exp_scores.sum(dim=-1, keepdim=True) + torch.exp(sink - max_all)
    probs = exp_scores / denom.clamp_min(1e-30)
    out = torch.einsum("bmhk,bmkd->bmhd", probs, gathered)
    return out.to(q.dtype)


class DeepseekV41Compressor(nn.Module):
    """Pools ``compress_ratio`` consecutive tokens into one compressed KV latent."""

    def __init__(self, config: DeepseekV41Config, layer_id: int) -> None:
        super().__init__()
        self.compress_ratio = int(config.compress_ratios[layer_id])
        self.head_dim = config.head_dim
        self.norm = DeepseekV41RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.wkv = nn.Linear(config.hidden_size, config.head_dim, bias=False)
        self.wgate = (
            nn.Linear(config.hidden_size, config.head_dim, bias=False)
            if self.compress_ratio > 1
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor | None:
        bsz, seqlen, _ = x.shape
        ratio = self.compress_ratio
        if ratio <= 1:
            return self.norm(self.wkv(x))
        n_groups = seqlen // ratio
        if n_groups == 0:
            return None
        cutoff = n_groups * ratio
        x_cut = x[:, :cutoff, :]
        kv = self.wkv(x_cut).float().view(bsz, n_groups, ratio, self.head_dim)
        gate = self.wgate(x_cut).float().view(bsz, n_groups, ratio, self.head_dim)  # type: ignore[misc]
        pooled = (kv * gate.softmax(dim=2)).sum(dim=2)
        return self.norm(pooled.to(x.dtype))


class DeepseekV41Indexer(nn.Module):
    """DeepSeek Sparse Attention (DSA) indexer selecting top-k compressed KV slots."""

    def __init__(self, config: DeepseekV41Config, layer_id: int) -> None:
        super().__init__()
        self.owns_k = layer_id in config.kv_source_layer_ids
        self.compress_ratio = int(config.compress_ratios[layer_id])
        self.n_heads = config.index_n_heads
        self.index_head_dim = config.index_head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.softmax_scale = self.index_head_dim**-0.5
        self.wq_b = nn.Linear(config.q_lora_rank, self.n_heads * self.index_head_dim, bias=False)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)
        if self.owns_k:
            self.wk = nn.Linear(config.head_dim, self.index_head_dim, bias=False)
            self.k_norm = DeepseekV41RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        else:
            self.wk = None
            self.k_norm = None

    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        latent: torch.Tensor | None,
        freqs_cis: torch.Tensor,
        offset: int,
        index_k: torch.Tensor | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seqlen, _ = x.shape
        ratio = self.compress_ratio
        n_comp = seqlen // ratio
        if n_comp == 0:
            return torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=x.device), index_k

        if self.owns_k and latent is not None and self.wk is not None and self.k_norm is not None:
            k_freqs = freqs_cis[: n_comp * ratio : ratio]
            k = self.k_norm(self.wk(latent))
            k = _apply_rope_tail(k, k_freqs, self.rope_head_dim)
            index_k = k

        if index_k is None or index_k.size(1) == 0:
            return torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=x.device), index_k

        q = self.wq_b(qr).view(bsz, seqlen, self.n_heads, self.index_head_dim)
        q = _apply_rope_tail(q, freqs_cis[:seqlen], self.rope_head_dim)
        weights = self.weights_proj(x).float() * (self.softmax_scale * (self.n_heads**-0.5))
        scores = torch.einsum("bshd,btd->bsht", q.float(), index_k.float())
        scores = (F.relu(scores) * weights.unsqueeze(-1)).sum(dim=2)

        comp_lens = (torch.arange(1, seqlen + 1, device=x.device) // ratio).unsqueeze(-1)
        pos_comp = torch.arange(index_k.size(1), device=x.device).unsqueeze(0)
        valid_comp = pos_comp < comp_lens
        if attention_mask is not None and attention_mask.ndim == 2:
            n_k_slots = index_k.size(1)
            need_toks = n_k_slots * ratio
            if attention_mask.size(1) >= need_toks:
                slot_valid = (
                    attention_mask[:, :need_toks]
                    .to(device=x.device)
                    .bool()
                    .view(bsz, n_k_slots, ratio)
                    .any(dim=-1)
                )
                valid_comp = valid_comp.unsqueeze(0) & slot_valid.unsqueeze(1)
        scores = scores.masked_fill(~valid_comp, float("-inf"))

        topk = min(self.index_topk, index_k.size(1))
        idxs = scores.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
        if valid_comp.ndim == 3:
            sel_valid = valid_comp.gather(2, idxs)
        else:
            sel_valid = idxs < comp_lens
        out_idxs = torch.where(sel_valid, idxs + offset, torch.full_like(idxs, -1)).to(torch.int32)
        return out_idxs, index_k


class DeepseekV41Attention(nn.Module):
    """DeepSeek-V4.1 MLA attention with sliding window + compressed KV + grouped ``wo_a``."""

    def __init__(self, config: DeepseekV41Config, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.q_lora_rank = config.q_lora_rank
        self.o_lora_rank = config.o_lora_rank
        self.o_groups = config.o_groups
        self.window_size = config.sliding_window
        self.compress_ratio = (
            int(config.compress_ratios[layer_id])
            if layer_id < len(config.compress_ratios)
            else 0
        )
        self.rope_theta = config.compress_rope_theta if self.compress_ratio else config.rope_theta
        self.rope_scaling = config.rope_scaling if self.compress_ratio else None
        self.softmax_scale = self.head_dim**-0.5

        self.attn_sink = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        self.wq_a = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
        self.q_norm = DeepseekV41RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.wq_b = nn.Linear(self.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.wkv = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.kv_norm = DeepseekV41RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        group_in = (self.num_heads * self.head_dim) // self.o_groups
        self.wo_a = nn.Linear(group_in, self.o_groups * self.o_lora_rank, bias=False)
        self.wo_b = nn.Linear(self.o_groups * self.o_lora_rank, self.hidden_size, bias=False)

        self.is_kv_source = self.compress_ratio > 0 and layer_id in config.kv_source_layer_ids
        self.is_index_source = self.compress_ratio > 0 and layer_id in config.index_source_layer_ids
        self.compressor = DeepseekV41Compressor(config, layer_id) if self.is_kv_source else None
        self.indexer = DeepseekV41Indexer(config, layer_id) if self.is_index_source else None

    def _project_wo_a(self, o: torch.Tensor) -> torch.Tensor:
        """Apply grouped low-rank output projection ``wo_a`` supporting dense, packed-GGUF, and LoRA.

        For packed GGUF and PEFT LoRA wrappers, decodes and multiplies strictly each group's
        ``o_lora_rank`` row slice (1x total decode instead of ``o_groups``x redundant full decode).
        """
        bsz, seqlen, _, _ = o.shape
        o_grouped = o.reshape(bsz, seqlen, self.o_groups, -1)
        r = self.o_lora_rank
        mod = self.wo_a

        # Plain dense nn.Linear
        if isinstance(mod, nn.Linear) and mod.weight.is_floating_point():
            w = mod.weight.to(o_grouped.dtype).view(self.o_groups, r, -1)
            out = torch.einsum("bsgd,grd->bsgr", o_grouped, w)
            if mod.bias is not None:
                out = out + mod.bias.to(out.dtype).view(1, 1, self.o_groups, r)
            return out.reshape(bsz, seqlen, -1)

        # Standalone packed ActuatorGGUFLinear OR PEFT LoraLayer wrapping nn.Linear / ActuatorGGUFLinear
        base = mod.get_base_layer() if hasattr(mod, "get_base_layer") else mod
        is_peft_lora = (
            base is not mod
            and hasattr(mod, "lora_A")
            and hasattr(mod, "lora_B")
            and hasattr(mod, "active_adapters")
        )
        base_is_gguf = bool(getattr(base, "is_gguf_linear", False))
        base_is_dense = isinstance(base, nn.Linear) and base.weight.is_floating_point()

        if base_is_gguf or base_is_dense:
            if base_is_dense:
                w = base.weight.to(o_grouped.dtype).view(self.o_groups, r, -1)
                base_out = torch.einsum("bsgd,grd->bsgr", o_grouped, w)
                if base.bias is not None:
                    base_out = base_out + base.bias.to(base_out.dtype).view(1, 1, self.o_groups, r)
                chunks = [base_out[:, :, g, :] for g in range(self.o_groups)]
            else:
                base_off = int(getattr(base, "row_offset", 0))
                total_out = int(getattr(base, "total_out_features", base.out_features))
                in_f = int(base.in_features)
                cdtype = getattr(base, "compute_dtype", o_grouped.dtype)
                b_bias = getattr(base, "bias", None)
                w_scale = getattr(base, "weight_scale", None)
                chunks = []
                for g in range(self.o_groups):
                    g_bias = b_bias[g * r : (g + 1) * r] if b_bias is not None else None
                    chunks.append(
                        gguf_linear(
                            o_grouped[:, :, g, :],
                            base.weight,
                            base.ggml_type,
                            (total_out, in_f),
                            bias=g_bias,
                            compute_dtype=cdtype,
                            row_offset=base_off + g * r,
                            row_count=r,
                            weight_scale=w_scale,
                        )
                    )

            if is_peft_lora and not getattr(mod, "disable_adapters", False) and not getattr(mod, "merged", False):
                for active_adapter in mod.active_adapters:
                    if active_adapter not in mod.lora_A:
                        continue
                    lora_a = mod.lora_A[active_adapter]
                    lora_b = mod.lora_B[active_adapter]
                    dropout = mod.lora_dropout[active_adapter]
                    scaling = mod.scaling[active_adapter]
                    b_w = lora_b.weight
                    b_b = lora_b.bias
                    for g in range(self.o_groups):
                        x_g = o_grouped[:, :, g, :].to(
                            device=lora_a.weight.device, dtype=lora_a.weight.dtype
                        )
                        h_g = lora_a(dropout(x_g))
                        delta_g = F.linear(
                            h_g,
                            b_w[g * r : (g + 1) * r],
                            b_b[g * r : (g + 1) * r] if b_b is not None else None,
                        ) * scaling
                        chunks[g] = chunks[g] + delta_g.to(
                            device=chunks[g].device, dtype=chunks[g].dtype
                        )
            return torch.cat(chunks, dim=-1)

        # Generic fallback for custom modules
        chunks = []
        for g in range(self.o_groups):
            out_g = mod(o_grouped[:, :, g, :])
            chunks.append(out_g[..., g * r : (g + 1) * r])
        return torch.cat(chunks, dim=-1)

    @staticmethod
    def _apply_attention_mask_to_indices(
        win_topk_idxs: torch.Tensor,
        attention_mask: torch.Tensor | None,
        *,
        kv_len: int,
        seqlen: int,
    ) -> torch.Tensor:
        """Mask out padding/disallowed key positions in ``win_topk_idxs`` (setting them to ``-1``)."""
        if attention_mask is None:
            return win_topk_idxs
        bsz = win_topk_idxs.size(0)
        if attention_mask.ndim == 2:
            if attention_mask.size(1) >= kv_len:
                key_valid = attention_mask[:, :kv_len].to(device=win_topk_idxs.device).bool()
            else:
                pad_len = kv_len - attention_mask.size(1)
                pad_t = torch.ones((bsz, pad_len), dtype=torch.bool, device=win_topk_idxs.device)
                key_valid = torch.cat(
                    [attention_mask.to(device=win_topk_idxs.device).bool(), pad_t], dim=1
                )
            safe_idx = win_topk_idxs.clamp(min=0).long()
            k_mask = key_valid.gather(1, safe_idx.reshape(bsz, -1)).view_as(win_topk_idxs)
            return torch.where(k_mask, win_topk_idxs, torch.full_like(win_topk_idxs, -1))
        if attention_mask.ndim == 4:
            m = attention_mask[:, 0, -seqlen:, :kv_len].to(device=win_topk_idxs.device)
            valid_4d = m.bool() if m.dtype == torch.bool else (m >= -1e4)
            if valid_4d.size(0) == 1 and bsz > 1:
                valid_4d = valid_4d.expand(bsz, -1, -1)
            safe_idx = win_topk_idxs.clamp(min=0).long()
            k_mask = valid_4d.gather(2, safe_idx)
            return torch.where(k_mask, win_topk_idxs, torch.full_like(win_topk_idxs, -1))
        return win_topk_idxs

    def forward(
        self,
        x: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        past_key_value: dict[str, torch.Tensor] | None = None,
        use_cache: bool = False,
        compress_kv: torch.Tensor | None = None,
        topk_idxs: torch.Tensor | None = None,
        index_k: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor] | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        bsz, seqlen, _ = x.shape
        prev_kv = past_key_value.get("kv") if isinstance(past_key_value, dict) else None
        past_len = int(prev_kv.size(1)) if prev_kv is not None else 0
        total_len = past_len + seqlen

        freqs_all = _precompute_freqs_cis(
            self.rope_head_dim,
            total_len,
            self.rope_theta,
            self.rope_scaling,
            x.device,
        )
        freqs_cur = freqs_all[past_len:total_len]

        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).view(bsz, seqlen, self.num_heads, self.head_dim)
        q = _apply_rope_tail(q, freqs_cur, self.rope_head_dim)

        kv_cur = self.kv_norm(self.wkv(x))
        kv_cur = _apply_rope_tail(kv_cur, freqs_cur, self.rope_head_dim)
        kv_win = torch.cat([prev_kv, kv_cur], dim=1) if prev_kv is not None else kv_cur
        new_cache = {"kv": kv_win.detach()} if use_cache else None

        # Build causal sliding-window indices into kv_win and apply attention_mask
        win = min(self.window_size, kv_win.size(1))
        q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
        offsets = torch.arange(win, device=x.device).unsqueeze(0)
        win_idxs = (q_pos - win + 1).clamp(min=0) + offsets
        win_idxs = torch.where(win_idxs > q_pos, torch.full_like(win_idxs, -1), win_idxs)
        attn_topk_idxs = win_idxs.to(torch.int32).unsqueeze(0).expand(bsz, -1, -1)
        attn_topk_idxs = self._apply_attention_mask_to_indices(
            attn_topk_idxs, attention_mask, kv_len=kv_win.size(1), seqlen=seqlen
        )

        new_compress_kv = compress_kv
        new_topk_idxs = topk_idxs
        new_index_k = index_k
        kv_all = kv_win
        if self.compress_ratio > 0 and past_len == 0:
            latent = self.compressor(x) if self.compressor is not None else None
            if self.indexer is not None:
                c_idxs, new_index_k = self.indexer(
                    x,
                    qr,
                    latent,
                    freqs_all,
                    kv_win.size(1),
                    index_k=new_index_k,
                    attention_mask=attention_mask,
                )
                new_topk_idxs = c_idxs
            else:
                c_idxs = new_topk_idxs
            if latent is not None:
                n_comp = latent.size(1)
                c_freqs = freqs_all[: n_comp * self.compress_ratio : self.compress_ratio]
                new_compress_kv = _apply_rope_tail(latent, c_freqs, self.rope_head_dim)
            if new_compress_kv is not None and c_idxs is not None and c_idxs.size(-1) > 0:
                kv_all = torch.cat([kv_win, new_compress_kv], dim=1)
                attn_topk_idxs = torch.cat([attn_topk_idxs, c_idxs], dim=-1)

        o = _sparse_attn_torch(q, kv_all, self.attn_sink, attn_topk_idxs, self.softmax_scale)
        o = _apply_rope_tail(o, freqs_cur, self.rope_head_dim, inverse=True)
        o_proj = self._project_wo_a(o)
        return self.wo_b(o_proj), new_cache, new_compress_kv, new_topk_idxs, new_index_k


class DeepseekV41MLP(nn.Module):
    """Clamped SwiGLU FFN (shared expert)."""

    def __init__(self, hidden_size: int, intermediate_size: int, swiglu_limit: float = 0.0) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.swiglu_limit = float(swiglu_limit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        gate = self.gate_proj(x).float()
        up = self.up_proj(x).float()
        if self.swiglu_limit > 0.0:
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = gate.clamp(max=self.swiglu_limit)
        return self.down_proj((F.silu(gate) * up).to(dtype))


class DeepseekV41Experts(nn.Module):
    """3D MoE expert stack supporting dense float weights AND packed ``ActuatorGGUFExpertParam``."""

    _actuator_native_packed_experts: bool = True

    def __init__(self, config: DeepseekV41Config) -> None:
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.swiglu_limit = config.swiglu_limit
        self.is_transposed = False
        # Matches GGUF ffn_{gate,up,down}_exps shapes (E, out, in) directly
        self.gate_proj = nn.Parameter(
            torch.empty(self.num_experts, self.intermediate_size, self.hidden_size)
        )
        self.up_proj = nn.Parameter(
            torch.empty(self.num_experts, self.intermediate_size, self.hidden_size)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, self.intermediate_size)
        )

    def _apply_proj(self, name: str, x_sorted: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        weight = getattr(self, name)
        counts_list = counts.detach().to("cpu").tolist()
        if is_packed_expert_param(weight):
            p_shape = (
                weight.packed_shape
                if hasattr(weight, "packed_shape")
                else tuple(int(d) for d in weight.logical_shape)
            )
            out = gguf_grouped_mm(
                x_sorted,
                weight.data,
                counts,
                weight.ggml_type,
                p_shape,
                compute_dtype=x_sorted.dtype,
                weight_scale=getattr(weight, "packed_scales", None),
            )
        else:
            out_dim = weight.shape[2] if self.is_transposed else weight.shape[1]
            out = torch.empty((x_sorted.shape[0], out_dim), dtype=x_sorted.dtype, device=x_sorted.device)
            w_cast = weight.to(x_sorted.dtype)
            pos = 0
            for e_idx, cnt in enumerate(counts_list):
                c = int(cnt)
                if c > 0:
                    if self.is_transposed:
                        out[pos : pos + c] = torch.mm(x_sorted[pos : pos + c], w_cast[e_idx])
                    else:
                        out[pos : pos + c] = torch.mm(x_sorted[pos : pos + c], w_cast[e_idx].t())
                    pos += c

        # Optional separated PEFT ParamWrapper LoRA slot
        lora = getattr(self, f"{name}_lora", None)
        if lora is not None:
            lhs, rhs, scaling = lora
            delta_parts: list[torch.Tensor] = []
            pos = 0
            for e_idx, cnt in enumerate(counts_list):
                c = int(cnt)
                if c > 0:
                    x_e = x_sorted[pos : pos + c]
                    if self.is_transposed:
                        # ParamWrapper returns lhs = weight_A^T (E, in, r), rhs = weight_B^T (E, r, out)
                        d_e = torch.mm(
                            torch.mm(x_e, lhs[e_idx].to(device=x_e.device, dtype=x_e.dtype)),
                            rhs[e_idx].to(device=x_e.device, dtype=x_e.dtype),
                        )
                    else:
                        # ParamWrapper returns lhs = weight_B (E, out, r), rhs = weight_A (E, r, in);
                        # base forward is x_e @ W_e^T so delta is (x_e @ rhs^T) @ lhs^T.
                        d_e = torch.mm(
                            torch.mm(x_e, rhs[e_idx].to(device=x_e.device, dtype=x_e.dtype).t()),
                            lhs[e_idx].to(device=x_e.device, dtype=x_e.dtype).t(),
                        )
                    delta_parts.append(d_e)
                    pos += c
            if delta_parts:
                out = out + scaling * torch.cat(delta_parts, dim=0)
        return out

    def forward(
        self,
        x_flat: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = x_flat.shape
        top_k = topk_indices.size(-1)
        expert_ids, perm = torch.sort(topk_indices.reshape(-1))
        x_sorted = x_flat[perm // top_k]
        w_sorted = topk_weights.reshape(-1)[perm]
        counts = torch.bincount(expert_ids, minlength=self.num_experts).to(torch.int32)

        gate = self._apply_proj("gate_proj", x_sorted, counts).float()
        up = self._apply_proj("up_proj", x_sorted, counts).float()
        if self.swiglu_limit > 0.0:
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = gate.clamp(max=self.swiglu_limit)
        act = (F.silu(gate) * up * w_sorted.float().unsqueeze(-1)).to(x_flat.dtype)
        down = self._apply_proj("down_proj", act, counts)

        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.numel(), device=perm.device)
        out = down[inv].view(num_tokens, top_k, hidden_dim).sum(dim=1)
        return out.to(x_flat.dtype)


class DeepseekV41Gate(nn.Module):
    """DeepSeek-V4.1 MoE router with ``sqrtsoftplus`` + correction bias."""

    def __init__(self, config: DeepseekV41Config) -> None:
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.scoring_func = config.scoring_func
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty(self.num_experts, config.hidden_size))
        self.bias = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))

    def forward(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.linear(x_flat.float(), self.weight.float())
        if self.scoring_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.scoring_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()
        indices = (scores + self.bias.float()).topk(self.top_k, dim=-1).indices
        weights = scores.gather(1, indices)
        if self.norm_topk_prob and self.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.routed_scaling_factor
        return weights, indices


class DeepseekV41MoE(nn.Module):
    """Top-k routed experts + shared expert."""

    def __init__(self, config: DeepseekV41Config) -> None:
        super().__init__()
        self.gate = DeepseekV41Gate(config)
        self.experts = DeepseekV41Experts(config)
        self.shared_experts = DeepseekV41MLP(
            config.hidden_size,
            config.moe_intermediate_size * max(1, config.n_shared_experts),
            swiglu_limit=config.swiglu_limit,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        weights, indices = self.gate(x_flat)
        routed = self.experts(x_flat, indices, weights)
        shared = self.shared_experts(x_flat)
        return (routed + shared).reshape(orig_shape)


class DeepseekV41Engram(nn.Module):
    """Engram n-gram lookup injection into the ``hc_mult`` residual stream."""

    def __init__(self, config: DeepseekV41Config, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.layer_hash_index = config.engram_layer_ids.index(layer_id)
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.eps = config.rms_norm_eps
        self.clamp_value = 1e-6
        n_hash_cols = max(1, (config.engram_max_ngram_size - 1) * config.engram_n_heads)
        self.wkv = nn.Linear(
            n_hash_cols * config.engram_head_dim,
            config.hidden_size * (config.hc_mult + 1),
            bias=False,
        )
        # Matches GGUF blk.{i}.engram_gate.weight (pre-multiplied q_weight * k_weight)
        self.gate_weight = nn.Parameter(torch.ones(config.hc_mult, config.hidden_size))
        # Optional frozen table reference populated by loader / frozen_tables.py
        self.embed: nn.Module | None = None

    def forward(
        self,
        h: torch.Tensor,
        hash_ids: torch.Tensor | None,
        shared_table: nn.Module | None = None,
    ) -> torch.Tensor:
        table = self.embed if self.embed is not None else shared_table
        if table is None or hash_ids is None:
            return h
        looked = table(hash_ids).flatten(-2).to(h.dtype)
        kv = self.wkv(looked)
        key, value = kv.split([self.hc_mult * self.hidden_size, self.hidden_size], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.hidden_size))
        h_f = h.float()
        rstd = torch.rsqrt(h_f.square().mean(dim=-1) + self.eps) * torch.rsqrt(
            key.square().mean(dim=-1) + self.eps
        )
        dot = (h_f * self.gate_weight.float() * key).sum(dim=-1) * rstd * (self.hidden_size**-0.5)
        signed_sqrt = torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot)
        gate = torch.sigmoid(signed_sqrt)
        return (h_f + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(h.dtype)


class DeepseekV41DecoderLayer(nn.Module):
    """DeepSeek-V4.1 transformer block with mHC hyper-connections, MLA, MoE, and optional Engram."""

    def __init__(self, config: DeepseekV41Config, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = config.rms_norm_eps
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps

        self.input_layernorm = DeepseekV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = DeepseekV41Attention(config, layer_id)
        self.post_attention_layernorm = DeepseekV41RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = DeepseekV41MoE(config)
        self.engram = (
            DeepseekV41Engram(config, layer_id) if layer_id in config.engram_layer_ids else None
        )

        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * config.hidden_size
        self.hc_attn_fn = nn.Parameter(torch.zeros(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.zeros(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.zeros(mix_hc, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.zeros(mix_hc, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.ones(3, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.ones(3, dtype=torch.float32))

    def _hc_mixes(
        self,
        h: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = h.flatten(2).float()
        rsqrt = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(flat, hc_fn.float()) * rsqrt
        return _hc_split_sinkhorn(
            mixes, hc_scale.float(), hc_base.float(), self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps
        )

    @staticmethod
    def hc_pre(h: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        return torch.sum(pre_mix.float().unsqueeze(-1) * h.float(), dim=2).to(h.dtype)

    @staticmethod
    def hc_post(
        sub_out: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        y = post.unsqueeze(-1) * sub_out.float().unsqueeze(-2) + torch.sum(
            comb.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2
        )
        return y.to(sub_out.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        pre_mix: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        past_key_value: dict[str, torch.Tensor] | None = None,
        use_cache: bool = False,
        compress_kv: torch.Tensor | None = None,
        topk_idxs: torch.Tensor | None = None,
        index_k: torch.Tensor | None = None,
        engram_hash_ids: torch.Tensor | None = None,
        shared_engram_table: nn.Module | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor] | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        h = hidden_states
        if self.engram is not None:
            h = self.engram(h, engram_hash_ids, shared_table=shared_engram_table)

        residual = h
        attn_pre, attn_post, attn_comb = self._hc_mixes(
            h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base
        )
        x = self.input_layernorm(self.hc_pre(h, pre_mix))
        attn_out, new_cache, new_compress_kv, new_topk_idxs, new_index_k = self.self_attn(
            x,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
            compress_kv=compress_kv,
            topk_idxs=topk_idxs,
            index_k=index_k,
        )
        h = self.hc_post(attn_out, residual, attn_post, attn_comb)

        residual = h
        ffn_pre, ffn_post, ffn_comb = self._hc_mixes(
            h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base
        )
        x = self.post_attention_layernorm(self.hc_pre(h, attn_pre))
        mlp_out = self.mlp(x)
        h = self.hc_post(mlp_out, residual, ffn_post, ffn_comb)
        return h, ffn_pre, new_cache, new_compress_kv, new_topk_idxs, new_index_k


class DeepseekV41PreTrainedModel(PreTrainedModel):
    config_class = DeepseekV41Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules: ClassVar[list[str]] = ["DeepseekV41DecoderLayer"]

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)


class DeepseekV41Model(DeepseekV41PreTrainedModel):
    """DeepSeek-V4.1 decoder backbone."""

    def __init__(self, config: DeepseekV41Config) -> None:
        super().__init__(config)
        self.config = config
        self.hc_mult = config.hc_mult
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DeepseekV41DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = DeepseekV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Optional shared GGUF per-layer engram table (populated by loader or frozen_tables.py)
        self.per_layer_token_embd: nn.Module | None = None
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed_tokens = value  # type: ignore[assignment]

    def _compute_engram_hashes(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        """Compute per-layer n-gram hash IDs from GGUF engram KV metadata when available."""
        cfg = self.config
        if (
            not cfg.engram_layer_ids
            or cfg.engram_head_offsets is None
            or cfg.engram_head_vocab_sizes is None
            or cfg.engram_layer_multipliers is None
        ):
            return None
        bsz, seqlen = input_ids.shape
        n_e = len(cfg.engram_layer_ids)
        n_gram = cfg.engram_max_ngram_size
        n_heads = cfg.engram_n_heads
        n_cols = (n_gram - 1) * n_heads
        if n_cols <= 0:
            return None

        ids_cpu = input_ids.detach().to("cpu", dtype=torch.int64)
        if cfg.engram_token_map is not None:
            tmap = torch.tensor(cfg.engram_token_map, dtype=torch.int64)
            compressed = tmap[ids_cpu.clamp(0, tmap.numel() - 1)]
            pad_id = int(tmap[min(cfg.engram_pad_token_id, tmap.numel() - 1)].item())
        else:
            compressed = ids_cpu
            pad_id = int(cfg.engram_pad_token_id)

        positions = torch.arange(seqlen, dtype=torch.int64).unsqueeze(0).expand(bsz, seqlen)
        shifted = []
        for shift in range(n_gram):
            src = compressed.gather(1, (positions - shift).clamp_min(0))
            shifted.append(torch.where(positions < shift, pad_id, src))
        tokens = torch.stack(shifted, dim=-1)  # (B, S, n_gram)

        import numpy as np

        tokens_u64 = tokens.numpy().astype(np.uint64, copy=False)  # (B, S, n_gram)
        mults_u64 = np.asarray(
            [int(v) & 0xFFFFFFFFFFFFFFFF for v in cfg.engram_layer_multipliers],
            dtype=np.uint64,
        ).reshape(n_e, n_gram)
        primes_u64 = np.asarray(
            [int(v) & 0xFFFFFFFFFFFFFFFF for v in cfg.engram_head_vocab_sizes],
            dtype=np.uint64,
        ).reshape(n_e, n_gram - 1, n_heads)
        offsets_i64 = np.asarray(cfg.engram_head_offsets, dtype=np.int64).reshape(n_e, n_cols)

        # Unsigned uint64 wrap-around multiply/XOR/remainder matching GGML/C++ engram hashing exactly.
        with np.errstate(over="ignore"):
            products = tokens_u64[:, :, None, :] * mults_u64[None, None, :, :]
        rolling = products[..., 0]
        hashes_u64: list[np.ndarray] = []
        for g in range(1, n_gram):
            rolling = np.bitwise_xor(rolling, products[..., g])
            hashes_u64.append(np.remainder(rolling[..., None], primes_u64[None, None, :, g - 1, :]))
        out_i64 = np.concatenate(hashes_u64, axis=-1).astype(np.int64) + offsets_i64[None, None, :, :]
        return torch.from_numpy(np.ascontiguousarray(out_i64, dtype=np.int64)).to(
            device=input_ids.device
        )

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: list[dict[str, torch.Tensor]] | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        use_cache = self.config.use_cache if use_cache is None else bool(use_cache)
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided.")
            h = self.embed_tokens(input_ids)
        else:
            h = inputs_embeds

        engram_hashes = (
            self._compute_engram_hashes(input_ids)
            if input_ids is not None and self.per_layer_token_embd is not None
            else None
        )

        bsz, seqlen, _ = h.shape
        h_stream = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre_mix = h.new_zeros((bsz, seqlen, self.hc_mult), dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0

        compress_kv: torch.Tensor | None = None
        topk_idxs: torch.Tensor | None = None
        index_k: torch.Tensor | None = None
        next_cache: list[dict[str, torch.Tensor]] | None = [] if use_cache else None
        all_hidden_states = (h,) if output_hidden_states else None

        for idx, layer in enumerate(self.layers):
            layer_past = (
                past_key_values[idx]
                if isinstance(past_key_values, list) and idx < len(past_key_values)
                else None
            )
            layer_hashes = (
                engram_hashes[:, :, layer.engram.layer_hash_index, :]
                if engram_hashes is not None and layer.engram is not None
                else None
            )
            is_stream_managed = bool(getattr(layer, "_actuator_stream_managed", False))
            if self.gradient_checkpointing and self.training and not use_cache and not is_stream_managed:
                def _run_layer(
                    hs: torch.Tensor,
                    pm: torch.Tensor,
                    ckv: torch.Tensor | None,
                    tidxs: torch.Tensor | None,
                    ik: torch.Tensor | None,
                    _layer: DeepseekV41DecoderLayer = layer,
                    _lh: torch.Tensor | None = layer_hashes,
                    _amask: torch.Tensor | None = attention_mask,
                ) -> tuple[
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor | None,
                    torch.Tensor | None,
                    torch.Tensor | None,
                ]:
                    out_h, out_pm, _, out_ckv, out_tidxs, out_ik = _layer(
                        hs,
                        pm,
                        attention_mask=_amask,
                        past_key_value=None,
                        use_cache=False,
                        compress_kv=ckv,
                        topk_idxs=tidxs,
                        index_k=ik,
                        engram_hash_ids=_lh,
                        shared_engram_table=self.per_layer_token_embd,
                    )
                    return out_h, out_pm, out_ckv, out_tidxs, out_ik

                h_stream, pre_mix, compress_kv, topk_idxs, index_k = (
                    self._gradient_checkpointing_func(
                        _run_layer, h_stream, pre_mix, compress_kv, topk_idxs, index_k
                    )
                )
                new_layer_cache = None
            else:
                h_stream, pre_mix, new_layer_cache, compress_kv, topk_idxs, index_k = layer(
                    h_stream,
                    pre_mix,
                    attention_mask=attention_mask,
                    past_key_value=layer_past,
                    use_cache=use_cache,
                    compress_kv=compress_kv,
                    topk_idxs=topk_idxs,
                    index_k=index_k,
                    engram_hash_ids=layer_hashes,
                    shared_engram_table=self.per_layer_token_embd,
                )
            if next_cache is not None and new_layer_cache is not None:
                next_cache.append(new_layer_cache)
            if all_hidden_states is not None:
                all_hidden_states = (*all_hidden_states, DeepseekV41DecoderLayer.hc_pre(h_stream, pre_mix))

        final_h = DeepseekV41DecoderLayer.hc_pre(h_stream, pre_mix)
        final_h = self.norm(final_h)
        return BaseModelOutputWithPast(
            last_hidden_state=final_h,
            past_key_values=next_cache,  # type: ignore[arg-type]
            hidden_states=all_hidden_states,
        )


class DeepseekV41ForCausalLM(DeepseekV41PreTrainedModel, GenerationMixin):
    """Causal LM head wrapping :class:`DeepseekV41Model`."""

    _tied_weights_keys: ClassVar[list[str]] = ["lm_head.weight"]

    def __init__(self, config: DeepseekV41Config) -> None:
        super().__init__(config)
        self.model = DeepseekV41Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value  # type: ignore[assignment]

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings  # type: ignore[assignment]

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: list[dict[str, torch.Tensor]] | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        num_items_in_batch: Any = None,
        shift_labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        hidden_states = outputs.last_hidden_state

        loss = None
        logits = None
        if labels is not None or shift_labels is not None:
            # Use chunked packed loss when lm_head is a packed GGUF output head
            if getattr(self.lm_head, "is_gguf_output_head", False):
                from actuator.adapters.trl.fastpath.loss import packed_chunked_causal_lm_loss

                loss = packed_chunked_causal_lm_loss(
                    self.lm_head,
                    hidden_states,
                    labels,
                    shift_labels=shift_labels,
                    num_items_in_batch=num_items_in_batch,
                )
            else:
                logits = self.lm_head(hidden_states)
                if shift_labels is not None:
                    use_logits = logits
                    use_labels = shift_labels
                else:
                    assert labels is not None
                    use_logits = logits[..., :-1, :].contiguous()
                    use_labels = labels[..., 1:].contiguous()
                if num_items_in_batch is not None:
                    div = (
                        num_items_in_batch.to(device=use_logits.device, dtype=torch.float32).clamp_min(1.0)
                        if isinstance(num_items_in_batch, torch.Tensor)
                        else float(max(num_items_in_batch, 1))
                    )
                    loss = (
                        F.cross_entropy(
                            use_logits.view(-1, use_logits.size(-1)).float(),
                            use_labels.view(-1).to(use_logits.device),
                            ignore_index=-100,
                            reduction="sum",
                        )
                        / div
                    )
                else:
                    loss = F.cross_entropy(
                        use_logits.view(-1, use_logits.size(-1)).float(),
                        use_labels.view(-1).to(use_logits.device),
                        ignore_index=-100,
                    )
        else:
            logits = self.lm_head(hidden_states)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.Tensor,
        past_key_values: Any = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if past_key_values:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "attention_mask": attention_mask,
            "use_cache": kwargs.get("use_cache", True),
        }


_REGISTERED = False


def register_deepseek_v41() -> None:
    """Register ``deepseek_v41`` with ``AutoConfig`` & ``AutoModelForCausalLM`` only when absent."""
    global _REGISTERED
    if _REGISTERED:
        return
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    if "deepseek_v41" not in CONFIG_MAPPING_NAMES:
        AutoConfig.register("deepseek_v41", DeepseekV41Config)
    if "deepseek_v41" not in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        AutoModelForCausalLM.register(DeepseekV41Config, DeepseekV41ForCausalLM)
    _REGISTERED = True

"""Clean-room Open-DBSA v3 sparse attention with Peak-Aligned int8 Lightning Max-Pool.

Provides three composable components for long-context attention across dense and hybrid
language models with zero retraining:

1. **Three-stage Open-DBSA (:func:`open_dbsa_attention`)**: O(N/B) per-block ``(k_min, k_max,
   k_mean)`` index construction, Quest exact per-dimension upper-bound block routing with
   mandatory sink and local windows, and a lazy-compiled Triton selected-block FlashAttention
   kernel with ``HEAD_DIM_PAD`` masking for non-power-of-2 head dimensions (e.g. ``D=96``)
   plus an exact PyTorch fallback when Triton or CUDA is unavailable.
2. **Peak-Aligned int8 Lightning Max-Pool (:func:`lightning_maxpool_attention`)**: symmetric
   per-token-head int8 key quantization (:func:`quantize_keys_int8`) with streamed fine-block
   max-pooling (default ``block_n=8``, ``top_k_blocks=512``) and per-``(query_head, query_token)``
   remote peak alignment (``rel_scores = blk_max - remote_peak``) before GQA union so sharp
   needle-retrieval heads are never drowned out by high-norm syntax or sink heads.
3. **Optional CPU KV Offload & Model-Agnostic Patching (:class:`OpenDBSAOffloadState`,
   :func:`enable_open_dbsa`, :func:`disable_open_dbsa`)**: CPU-pinned KV storage with a
   GPU- or CPU-resident int8 routing index and structural discovery of full-attention modules
   (supporting separate QKV, fused ``qkv_proj``, QK-norm, output-gated Q, partial RoPE, and
   linear/sliding hybrid decoders without model-family whitelists).

This module performs no heavy imports and no side effects at import time.
"""

from __future__ import annotations

import inspect
import math
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = [
    "OPEN_DBSA_PRESETS",
    "OpenDBSAConfig",
    "OpenDBSAOffloadState",
    "build_block_index",
    "disable_open_dbsa",
    "discover_full_attention_modules",
    "enable_open_dbsa",
    "lightning_maxpool_attention",
    "open_dbsa_attention",
    "quantize_keys_int8",
    "reset_open_dbsa_cache",
    "select_dbsa_blocks",
]

_STATE_ATTR = "_actuator_open_dbsa_state"
_FINAL_CHUNK_ATTR = "_dbsa_is_final_chunk"

_NON_FULL_MODULE_ATTRS = (
    "conv1d",
    "A_log",
    "dt_bias",
    "dt_proj",
    "in_proj_qkvz",
    "in_proj_ba",
    "ssm",
)

_TRITON_KERNEL: Any = None
_TRITON_UNAVAILABLE: bool = False


@dataclass
class OpenDBSAConfig:
    """Configuration for Open-DBSA v3 bulk prefill and Lightning Max-Pool tail/decode routing.

    Attributes:
        block_m: Query tile size for bulk Open-DBSA prefill.
        block_n: Fine KV block size for Peak-Aligned int8 Lightning Max-Pool routing.
        top_k_blocks: Number of remote fine blocks selected per KV head in Lightning Max-Pool.
        bulk_block_n: Coarse KV block size for bulk Open-DBSA prefill.
        bulk_top_k: Number of remote coarse blocks selected per query block during bulk prefill.
        sink_blocks: Initial fine blocks (in units of ``block_n``) always retained as sinks.
        local_blocks: Trailing fine blocks (in units of ``block_n``) always retained locally.
        tail_tokens: Final prompt query tokens routed with fine Lightning Max-Pool during prefill.
        cpu_offload: When ``True``, store full KV tensors in CPU RAM via
            :class:`OpenDBSAOffloadState` and gather only selected blocks onto the compute device.
        gpu_index_max_len: Maximum sequence length for keeping the int8 routing index on GPU when
            ``cpu_offload`` is enabled; longer sequences automatically demote the index to CPU.
        min_sparse_len: Sequences with ``kv_len <= min_sparse_len`` use exact dense SDPA directly.
        skip_first_n_attn_layers: Number of leading discovered full-attention modules (in model
            forward order) left untouched as exact dense attention by :func:`enable_open_dbsa`.
        top_p: Optional cumulative softmax routing probability threshold in ``(0.0, 1.0]`` for
            adaptive remote block selection (capped at ``top_k_blocks`` / ``bulk_top_k`` with at
            least one remote block when available). ``None`` uses fixed top-K routing.
    """

    block_m: int = 64
    block_n: int = 8
    top_k_blocks: int = 512
    bulk_block_n: int = 64
    bulk_top_k: int = 32
    sink_blocks: int = 16
    local_blocks: int = 64
    tail_tokens: int = 128
    cpu_offload: bool = False
    gpu_index_max_len: int = 262144
    min_sparse_len: int = 4096
    skip_first_n_attn_layers: int = 0
    top_p: float | None = None

    def __post_init__(self) -> None:
        if self.block_m < 1:
            raise ValueError(f"block_m must be >= 1, got {self.block_m}")
        if self.block_n < 1:
            raise ValueError(f"block_n must be >= 1, got {self.block_n}")
        if self.top_k_blocks < 1:
            raise ValueError(f"top_k_blocks must be >= 1, got {self.top_k_blocks}")
        if self.bulk_block_n < 1:
            raise ValueError(f"bulk_block_n must be >= 1, got {self.bulk_block_n}")
        if self.bulk_top_k < 1:
            raise ValueError(f"bulk_top_k must be >= 1, got {self.bulk_top_k}")
        if self.sink_blocks < 0:
            raise ValueError(f"sink_blocks must be >= 0, got {self.sink_blocks}")
        if self.local_blocks < 0:
            raise ValueError(f"local_blocks must be >= 0, got {self.local_blocks}")
        if self.tail_tokens < 0:
            raise ValueError(f"tail_tokens must be >= 0, got {self.tail_tokens}")
        if self.gpu_index_max_len < 0:
            raise ValueError(f"gpu_index_max_len must be >= 0, got {self.gpu_index_max_len}")
        if self.min_sparse_len < 0:
            raise ValueError(f"min_sparse_len must be >= 0, got {self.min_sparse_len}")
        if (
            isinstance(self.skip_first_n_attn_layers, bool)
            or not isinstance(self.skip_first_n_attn_layers, int)
            or self.skip_first_n_attn_layers < 0
        ):
            raise ValueError(
                f"skip_first_n_attn_layers must be >= 0, got {self.skip_first_n_attn_layers!r}"
            )
        self.top_p = _validate_top_p(self.top_p)

    @property
    def bulk_sink_blocks(self) -> int:
        if self.sink_blocks <= 0:
            return 0
        return max(1, math.ceil((self.sink_blocks * self.block_n) / self.bulk_block_n))

    @property
    def bulk_local_blocks(self) -> int:
        if self.local_blocks <= 0:
            return 0
        return max(1, math.ceil((self.local_blocks * self.block_n) / self.bulk_block_n))

    @classmethod
    def preset_names(cls) -> tuple[str, ...]:
        """Return canonical preset names accepted by :meth:`preset`."""
        return tuple(OPEN_DBSA_PRESETS)

    @classmethod
    def preset(cls, name: str, **overrides: Any) -> OpenDBSAConfig:
        """Build an :class:`OpenDBSAConfig` from a named preset with optional field overrides."""
        if not isinstance(name, str) or not name.strip():
            available = ", ".join(cls.preset_names())
            raise ValueError(f"Unknown Open-DBSA preset {name!r}; available presets: {available}")
        key = name.strip().lower()
        canonical = _OPEN_DBSA_PRESET_ALIASES.get(key, key)
        if canonical not in OPEN_DBSA_PRESETS:
            available = ", ".join(cls.preset_names())
            aliases = ", ".join(f"{a} -> {t}" for a, t in _OPEN_DBSA_PRESET_ALIASES.items())
            raise ValueError(
                f"Unknown Open-DBSA preset {name!r}; available presets: {available} "
                f"(aliases: {aliases})"
            )
        valid_fields = {f.name for f in fields(cls)}
        unknown = sorted(set(overrides) - valid_fields)
        if unknown:
            raise TypeError(
                f"{cls.__name__}.preset() got unexpected keyword argument(s): {', '.join(unknown)}"
            )
        params = {**OPEN_DBSA_PRESETS[canonical], **overrides}
        return cls(**params)


OPEN_DBSA_PRESETS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "balanced": MappingProxyType(
            {
                "block_n": 64,
                "top_k_blocks": 118,
                "bulk_block_n": 64,
                "bulk_top_k": 118,
                "sink_blocks": 2,
                "local_blocks": 8,
                "skip_first_n_attn_layers": 2,
                "top_p": 0.98,
            }
        ),
        "equal8k_fast": MappingProxyType(
            {
                "block_n": 64,
                "top_k_blocks": 118,
                "bulk_block_n": 64,
                "bulk_top_k": 118,
                "sink_blocks": 2,
                "local_blocks": 8,
                "skip_first_n_attn_layers": 0,
                "top_p": None,
            }
        ),
        "recall_fine": MappingProxyType(
            {
                "block_n": 8,
                "top_k_blocks": 512,
                "bulk_block_n": 64,
                "bulk_top_k": 32,
                "sink_blocks": 16,
                "local_blocks": 64,
                "skip_first_n_attn_layers": 0,
                "top_p": None,
            }
        ),
        "cpu_offload_1m": MappingProxyType(
            {
                "block_n": 64,
                "top_k_blocks": 118,
                "bulk_block_n": 64,
                "bulk_top_k": 118,
                "sink_blocks": 2,
                "local_blocks": 8,
                "skip_first_n_attn_layers": 2,
                "top_p": 0.98,
                "cpu_offload": True,
                "gpu_index_max_len": 262144,
            }
        ),
    }
)

_OPEN_DBSA_PRESET_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "consumer_24gb": "balanced",
    }
)


# ---------------------------------------------------------------------------
# 1. Lazy Triton Selected-Block FlashAttention Kernel & PyTorch Fallback
# ---------------------------------------------------------------------------


def _validate_top_p(top_p: float | None) -> float | None:
    if top_p is None:
        return None
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
        raise ValueError(f"top_p must be None or a float in (0.0, 1.0], got {top_p!r}")  # noqa: TRY004
    val = float(top_p)
    if not math.isfinite(val) or not (0.0 < val <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p!r}")
    return val


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _get_triton_kernel() -> tuple[Any, Any] | None:
    """Build the Open-DBSA Triton forward kernel on first use, or return ``None`` if unavailable."""
    global _TRITON_KERNEL, _TRITON_UNAVAILABLE
    if _TRITON_UNAVAILABLE:
        return None
    if _TRITON_KERNEL is not None:
        return _TRITON_KERNEL
    try:
        import triton
        import triton.language as tl
    except ImportError:
        _TRITON_UNAVAILABLE = True
        return None

    @triton.jit
    def _dbsa_block_attn_fwd_kernel(
        Q,
        K,
        V,
        Out,
        BLOCK_INDICES,
        sm_scale,
        stride_q_bh,
        stride_q_n,
        stride_q_d,
        stride_k_bh,
        stride_k_n,
        stride_k_d,
        stride_v_bh,
        stride_v_n,
        stride_v_d,
        stride_o_bh,
        stride_o_n,
        stride_o_d,
        stride_idx_bh,
        stride_idx_qb,
        stride_idx_k,
        N_Q,
        N_KV,
        TOP_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HEAD_DIM_PAD: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        CAUSAL: tl.constexpr,
        Q_OFFSET,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        kv_bh = pid_bh // GQA_GROUP

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM_PAD).to(tl.int64)
        q_mask = offs_m < N_Q
        d_mask = offs_d < HEAD_DIM

        q_ptrs = (
            Q + pid_bh * stride_q_bh + offs_m[:, None] * stride_q_n + offs_d[None, :] * stride_q_d
        )
        q = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM_PAD], dtype=tl.float32)

        q_pos = Q_OFFSET + offs_m

        for k_slot in range(TOP_K):
            blk_id = tl.load(
                BLOCK_INDICES
                + pid_bh * stride_idx_bh
                + pid_m * stride_idx_qb
                + k_slot * stride_idx_k
            )
            if blk_id >= 0:
                start_n = blk_id.to(tl.int64) * BLOCK_N
                offs_n = start_n + tl.arange(0, BLOCK_N).to(tl.int64)
                kv_mask = offs_n < N_KV

                k_ptrs = (
                    K
                    + kv_bh * stride_k_bh
                    + offs_n[:, None] * stride_k_n
                    + offs_d[None, :] * stride_k_d
                )
                v_ptrs = (
                    V
                    + kv_bh * stride_v_bh
                    + offs_n[:, None] * stride_v_n
                    + offs_d[None, :] * stride_v_d
                )
                k = tl.load(k_ptrs, mask=kv_mask[:, None] & d_mask[None, :], other=0.0)
                v = tl.load(v_ptrs, mask=kv_mask[:, None] & d_mask[None, :], other=0.0)

                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if CAUSAL:
                    valid = kv_mask[None, :] & (offs_n[None, :] <= q_pos[:, None])
                else:
                    valid = kv_mask[None, :]
                qk = tl.where(valid, qk, float("-inf"))

                m_ij = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.exp(m_i - m_safe)
                p = tl.exp(qk - m_safe[:, None])
                p = tl.where(valid, p, 0.0)

                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                m_i = m_new

        out = acc / tl.maximum(l_i[:, None], 1e-6)
        o_ptrs = (
            Out + pid_bh * stride_o_bh + offs_m[:, None] * stride_o_n + offs_d[None, :] * stride_o_d
        )
        tl.store(o_ptrs, out.to(Out.dtype.element_ty), mask=q_mask[:, None] & d_mask[None, :])

    _TRITON_KERNEL = (triton, _dbsa_block_attn_fwd_kernel)
    return _TRITON_KERNEL


def _safe_masked_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    *,
    sm_scale: float,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Run ``F.scaled_dot_product_attention`` with a boolean mask, guarding all-masked rows."""
    import torch.nn.functional as F

    if k.dtype != q.dtype:
        k = k.to(q.dtype)
    if v.dtype != q.dtype:
        v = v.to(q.dtype)

    any_valid = mask.any(dim=-1, keepdim=True)
    if bool(any_valid.all()):
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=False, scale=sm_scale, enable_gqa=enable_gqa
        )
    safe_mask = mask.clone()
    safe_mask[..., 0:1] = safe_mask[..., 0:1] | ~any_valid
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=safe_mask, is_causal=False, scale=sm_scale, enable_gqa=enable_gqa
    )
    return out.masked_fill(~any_valid, 0.0)


def _dense_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    q_offset: int,
    sm_scale: float,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact dense SDPA supporting GQA and arbitrary ``q_offset`` causal alignment."""
    import torch
    import torch.nn.functional as F

    bsz, h_q, n_q, _ = q.shape
    _, h_kv, n_kv, _ = k.shape
    enable_gqa = h_q != h_kv
    if n_q == 0 or n_kv == 0:
        return torch.zeros_like(q)

    if k.dtype != q.dtype:
        k = k.to(q.dtype)
    if v.dtype != q.dtype:
        v = v.to(q.dtype)

    if attention_mask is not None:
        mask = attention_mask
        if mask.ndim == 2:
            key_ok = mask[:, :n_kv].to(device=q.device, dtype=torch.bool).view(bsz, 1, 1, n_kv)
            if causal:
                q_pos = (q_offset + torch.arange(n_q, device=q.device)).view(1, 1, n_q, 1)
                kv_pos = torch.arange(n_kv, device=q.device).view(1, 1, 1, n_kv)
                mask_4d = key_ok & (kv_pos <= q_pos)
            else:
                mask_4d = key_ok.expand(bsz, 1, n_q, n_kv)
            return _safe_masked_sdpa(q, k, v, mask_4d, sm_scale=sm_scale, enable_gqa=enable_gqa)
        if mask.ndim == 4 and mask.shape[-1] > n_kv:
            mask = mask[:, :, :, :n_kv]
        if mask.dtype == torch.bool:
            return _safe_masked_sdpa(q, k, v, mask, sm_scale=sm_scale, enable_gqa=enable_gqa)
        if mask.is_floating_point() and mask.dtype != q.dtype:
            mask = mask.to(q.dtype)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=False, scale=sm_scale, enable_gqa=enable_gqa
        )

    if not causal:
        return F.scaled_dot_product_attention(
            q, k, v, is_causal=False, scale=sm_scale, enable_gqa=enable_gqa
        )
    if q_offset == 0 and n_q == n_kv:
        return F.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=sm_scale, enable_gqa=enable_gqa
        )
    if n_q == 1 and q_offset >= n_kv - 1:
        return F.scaled_dot_product_attention(
            q, k, v, is_causal=False, scale=sm_scale, enable_gqa=enable_gqa
        )

    # Fast zero-materialization lower-right causal SDPA (Flash/Efficient/cuDNN) for
    # standard chunked prefill where q aligns to the suffix of k/v (q_offset == n_kv - n_q).
    if (
        q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and q_offset == n_kv - n_q
        and n_q <= n_kv
    ):
        try:
            from torch.nn.attention.bias import causal_lower_right

            lr_bias = causal_lower_right(n_q, n_kv)
            if not enable_gqa:
                return F.scaled_dot_product_attention(
                    q, k, v, attn_mask=lr_bias, is_causal=False, scale=sm_scale
                )
            # Expand each KV head via zero-copy view per GQA group so FlashAttention/mem-efficient
            # handles arbitrary GQA ratios without materializing expanded K/V in VRAM.
            group_size = h_q // h_kv
            gqa_chunks: list[torch.Tensor] = []
            for kv_h in range(h_kv):
                q_h = q[:, kv_h * group_size : (kv_h + 1) * group_size, :, :]
                k_h = k[:, kv_h : kv_h + 1, :, :].expand(-1, group_size, -1, -1)
                v_h = v[:, kv_h : kv_h + 1, :, :].expand(-1, group_size, -1, -1)
                gqa_chunks.append(
                    F.scaled_dot_product_attention(
                        q_h, k_h, v_h, attn_mask=lr_bias, is_causal=False, scale=sm_scale
                    )
                )
            return torch.cat(gqa_chunks, dim=1)
        except (ImportError, RuntimeError):
            pass

    # Chunk large offset-causal prefill queries (and GQA KV-head groups) so PyTorch SDPA
    # never materializes a multi-GB [B, H_q, n_q, n_kv] score/K/V buffer on 24 GB GPUs.
    max_pairs = 2_097_152
    kv_pos = torch.arange(n_kv, device=q.device).view(1, 1, 1, n_kv)
    if n_q * n_kv <= max_pairs:
        q_pos = (q_offset + torch.arange(n_q, device=q.device)).view(1, 1, n_q, 1)
        mask = kv_pos <= q_pos
        return _safe_masked_sdpa(q, k, v, mask, sm_scale=sm_scale, enable_gqa=enable_gqa)

    q_chunk = max(1, min(n_q, max_pairs // max(1, n_kv)))
    group_size = h_q // h_kv if enable_gqa else 1
    head_chunks: list[torch.Tensor] = []
    for kv_h in range(h_kv):
        q_h0 = kv_h * group_size
        q_h1 = q_h0 + group_size
        k_h = k[:, kv_h : kv_h + 1, :, :]
        v_h = v[:, kv_h : kv_h + 1, :, :]
        g_enable = group_size > 1
        q_slices: list[torch.Tensor] = []
        for q_start in range(0, n_q, q_chunk):
            q_end = min(n_q, q_start + q_chunk)
            q_sl = q[:, q_h0:q_h1, q_start:q_end, :]
            q_pos = (q_offset + torch.arange(q_start, q_end, device=q.device)).view(1, 1, q_end - q_start, 1)
            mask_sl = kv_pos <= q_pos
            q_slices.append(
                _safe_masked_sdpa(q_sl, k_h, v_h, mask_sl, sm_scale=sm_scale, enable_gqa=g_enable)
            )
        head_chunks.append(torch.cat(q_slices, dim=2))
    return torch.cat(head_chunks, dim=1)


def build_block_index(
    k: torch.Tensor, block_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-block ``(k_min, k_max, k_mean)`` summaries of ``k`` in O(N).

    Args:
        k: Key tensor of shape ``[B, H_kv, N_kv, D]``.
        block_size: Tokens per block.

    Returns:
        Tuple ``(k_min, k_max, k_mean)``, each of shape ``[B, H_kv, num_blocks, D]``.
    """
    import torch

    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    bsz, h_kv, n_kv, d = k.shape
    if n_kv == 0:
        empty = k.new_empty((bsz, h_kv, 0, d))
        return empty, empty, empty

    pad = (block_size - (n_kv % block_size)) % block_size
    if pad:
        # Repeat the last valid key so amin/amax on the trailing partial block are exact.
        k_pad = torch.cat((k, k[:, :, -1:, :].expand(-1, -1, pad, -1)), dim=2)
    else:
        k_pad = k
    n_blk = k_pad.shape[2] // block_size
    k_blk = k_pad.reshape(bsz, h_kv, n_blk, block_size, d)
    k_min = k_blk.amin(dim=3)
    k_max = k_blk.amax(dim=3)
    k_mean = k_blk.mean(dim=3)
    if pad:
        tail_start = (n_blk - 1) * block_size
        k_mean = k_mean.clone()
        k_mean[:, :, -1, :] = k[:, :, tail_start:, :].mean(dim=2)
    return k_min, k_max, k_mean


def select_dbsa_blocks(
    q: torch.Tensor,
    k_min: torch.Tensor,
    k_max: torch.Tensor,
    k_mean: torch.Tensor,
    *,
    block_m: int = 64,
    block_n: int = 64,
    top_k: int = 32,
    sink_blocks: int = 2,
    local_blocks: int = 8,
    q_offset: int = 0,
    causal: bool = True,
    mode: str = "quest_max",
    q_chunk: int = 512,
    top_p: float | None = None,
) -> torch.Tensor:
    """Select sink, local, and top-K (or adaptive top-p) remote KV block IDs per query block.

    Uses Quest's exact per-dimension upper bound ``sum_d max(q_d * k_min_d, q_d * k_max_d)``
    (``mode="quest_max"``) or centroid dot product (``mode="mean"``), chunked along
    ``num_q_blocks`` by ``q_chunk`` to bound peak routing memory at ultra-long context lengths.
    When ``top_p`` is set in ``(0.0, 1.0]``, keeps the minimal descending-score prefix of
    remote blocks (capped at ``top_k`` and at least one block when available) whose softmax
    cumulative routing mass over remote blocks reaches ``top_p``, marking unused slots ``-1``.

    Returns:
        Contiguous ``int32`` tensor of shape ``[B * H_q, num_q_blocks, k_eff]`` where ``-1``
        marks skipped slots.
    """
    import torch
    import torch.nn.functional as F

    if q_chunk < 1:
        raise ValueError(f"q_chunk must be >= 1, got {q_chunk}")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    if mode not in ("quest_max", "mean"):
        raise ValueError(f"Unsupported routing mode {mode!r}; expected 'quest_max' or 'mean'")
    top_p_val = _validate_top_p(top_p)

    bsz, h_q, n_q, d = q.shape
    h_kv = k_mean.shape[1]
    n_kv_blk = k_mean.shape[2]
    if h_q % h_kv != 0:
        raise ValueError(f"Query heads ({h_q}) must be divisible by KV heads ({h_kv})")
    gqa = h_q // h_kv

    with torch.no_grad():
        pad_q = (block_m - (n_q % block_m)) % block_m
        q_pad = F.pad(q, (0, 0, 0, pad_q)) if pad_q else q
        n_q_blk = q_pad.shape[2] // block_m
        q_blk_mean = q_pad.reshape(bsz, h_q, n_q_blk, block_m, d).mean(dim=3)
        if pad_q:
            tail_start = (n_q_blk - 1) * block_m
            q_blk_mean = q_blk_mean.clone()
            q_blk_mean[:, :, -1, :] = q[:, :, tail_start:, :].mean(dim=2)

        if n_kv_blk == 0:
            return torch.empty((bsz * h_q, n_q_blk, 0), dtype=torch.int32, device=q.device)

        if mode == "quest_max":
            klo_t = (k_min.repeat_interleave(gqa, dim=1) if gqa > 1 else k_min).transpose(-1, -2)
            khi_t = (k_max.repeat_interleave(gqa, dim=1) if gqa > 1 else k_max).transpose(-1, -2)
            km_t = None
            score_dtype = khi_t.dtype
        else:
            km_t = (k_mean.repeat_interleave(gqa, dim=1) if gqa > 1 else k_mean).transpose(-1, -2)
            klo_t = None
            khi_t = None
            score_dtype = km_t.dtype

        q_blk_mean = q_blk_mean.to(score_dtype) * (1.0 / math.sqrt(d))
        kv_ids = torch.arange(n_kv_blk, device=q.device)[None, :]
        kv_blk_start = kv_ids * block_n
        is_sink = kv_ids < sink_blocks

        k_eff = min(n_kv_blk, max(1, top_k + sink_blocks + local_blocks))
        k_forced = min(n_kv_blk, max(0, sink_blocks) + max(0, local_blocks))
        k_rem = min(top_k, n_kv_blk)
        out = torch.empty((bsz, h_q, n_q_blk, k_eff), dtype=torch.int32, device=q.device)

        for qs in range(0, n_q_blk, q_chunk):
            qe = min(n_q_blk, qs + q_chunk)
            q_c = q_blk_mean[:, :, qs:qe, :]
            if mode == "quest_max":
                assert khi_t is not None and klo_t is not None
                q_pos_c = F.relu(q_c)
                q_neg_c = q_c - q_pos_c
                scores_c = torch.matmul(q_pos_c, khi_t)
                scores_c.add_(torch.matmul(q_neg_c, klo_t))
            else:
                assert km_t is not None
                scores_c = torch.matmul(q_c, km_t)

            q_len_c = qe - qs
            if causal:
                q_blk_end_c = q_offset + torch.clamp(
                    (torch.arange(qs, qe, device=q.device) + 1) * block_m - 1,
                    max=n_q - 1,
                )
                causal_ok = kv_blk_start <= q_blk_end_c[:, None]
                last_valid_blk = (q_blk_end_c // block_n).clamp(min=0, max=n_kv_blk - 1)
            else:
                causal_ok = torch.ones((q_len_c, n_kv_blk), dtype=torch.bool, device=q.device)
                last_valid_blk = torch.full(
                    (q_len_c,), n_kv_blk - 1, dtype=torch.long, device=q.device
                )

            is_local = (kv_ids <= last_valid_blk[:, None]) & (
                kv_ids > (last_valid_blk[:, None] - local_blocks)
            )
            forced = (is_sink | is_local) & causal_ok

            if top_p_val is None:
                scores_c = scores_c.float()
                scores_c.masked_fill_(~causal_ok[None, None, :, :], float("-inf"))
                scores_c.masked_fill_(forced[None, None, :, :], 1e9)

                top_vals, top_idx = torch.topk(scores_c, k=k_eff, dim=-1, sorted=False)
                top_idx = torch.where(
                    torch.isfinite(top_vals), top_idx, torch.full_like(top_idx, -1)
                )
                out[:, :, qs:qe, :] = top_idx.to(torch.int32)
            else:
                if k_forced > 0:
                    forced_f = torch.where(
                        forced,
                        kv_ids.to(torch.float32).expand(q_len_c, -1),
                        torch.full(
                            (q_len_c, n_kv_blk),
                            float("-inf"),
                            dtype=torch.float32,
                            device=q.device,
                        ),
                    )
                    f_vals, f_idx = torch.topk(
                        forced_f, k=k_forced, dim=-1, largest=True, sorted=True
                    )
                    f_idx = torch.where(
                        torch.isfinite(f_vals), f_idx, torch.full_like(f_idx, -1)
                    ).to(torch.int32)
                else:
                    f_idx = torch.empty((q_len_c, 0), dtype=torch.int32, device=q.device)

                if k_rem > 0:
                    remote_mask = (causal_ok & ~forced)[None, None, :, :]
                    scores_c = scores_c.float()
                    scores_c.masked_fill_(~remote_mask, float("-inf"))
                    rem_vals, rem_idx = torch.topk(
                        scores_c, k=k_rem, dim=-1, largest=True, sorted=True
                    )
                    remote_max = rem_vals[..., :1]
                    safe_max = torch.where(
                        torch.isfinite(remote_max), remote_max, torch.zeros_like(remote_max)
                    )
                    scores_c.sub_(safe_max)
                    scores_c.exp_()
                    denom = scores_c.sum(dim=-1, keepdim=True).clamp(min=1e-30)
                    top_probs = torch.where(
                        torch.isfinite(rem_vals),
                        torch.exp(rem_vals - safe_max) / denom,
                        torch.zeros_like(rem_vals),
                    )
                    cum_probs = torch.cumsum(top_probs, dim=-1)
                    prev_cum = torch.zeros_like(cum_probs)
                    if k_rem > 1:
                        prev_cum[..., 1:] = cum_probs[..., :-1]
                    keep_rem = torch.isfinite(rem_vals) & (prev_cum < top_p_val)
                    keep_rem[..., 0] = torch.isfinite(rem_vals[..., 0])
                    rem_out = torch.where(
                        keep_rem, rem_idx, torch.full_like(rem_idx, -1)
                    ).to(torch.int32)
                else:
                    rem_out = torch.empty(
                        (bsz, h_q, q_len_c, 0), dtype=torch.int32, device=q.device
                    )

                if k_forced + k_rem == k_eff:
                    if k_forced > 0:
                        out[:, :, qs:qe, :k_forced] = f_idx[None, None, :, :]
                    if k_rem > 0:
                        out[:, :, qs:qe, k_forced:] = rem_out
                elif k_forced + k_rem < k_eff:
                    out[:, :, qs:qe, :] = -1
                else:
                    f_exp = f_idx[None, None, :, :].expand(bsz, h_q, -1, -1)
                    combined = torch.cat((f_exp, rem_out), dim=-1)
                    combined_sorted, _ = torch.sort(combined, dim=-1, descending=True)
                    out[:, :, qs:qe, :] = combined_sorted[..., :k_eff]

        return out.reshape(bsz * h_q, n_q_blk, k_eff).contiguous()


def _dbsa_pytorch_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    *,
    block_m: int,
    block_n: int,
    q_offset: int,
    causal: bool,
    sm_scale: float,
) -> torch.Tensor:
    """Exact PyTorch selected-block attention fallback when Triton or CUDA is unavailable."""
    import torch

    bsz, h_q, n_q, d = q.shape
    _, h_kv, n_kv, _ = k.shape
    if k.dtype != q.dtype:
        k = k.to(q.dtype)
    if v.dtype != q.dtype:
        v = v.to(q.dtype)
    gqa = h_q // h_kv
    n_q_blk = block_indices.shape[1]
    k_eff = block_indices.shape[2]
    idx_4d = block_indices.view(bsz, h_q, n_q_blk, k_eff).long()

    # Zero-copy GQA view for per-query-head block gathering without copying full KV.
    k_view = k.unsqueeze(2).expand(bsz, h_kv, gqa, n_kv, d)
    v_view = v.unsqueeze(2).expand(bsz, h_kv, gqa, n_kv, d)
    offsets = torch.arange(block_n, device=q.device)

    out_chunks: list[torch.Tensor] = []
    for qb in range(n_q_blk):
        qs = qb * block_m
        qe = min(n_q, qs + block_m)
        blk_ids = idx_4d[:, :, qb, :]  # [B, H_q, k_eff]
        valid_blk = blk_ids >= 0
        safe_blk = blk_ids.clamp(min=0)
        tok_idx = (safe_blk.unsqueeze(-1) * block_n + offsets).reshape(bsz, h_q, k_eff * block_n)
        valid_tok = valid_blk.unsqueeze(-1).expand(-1, -1, -1, block_n).reshape(
            bsz, h_q, k_eff * block_n
        ) & (tok_idx < n_kv)
        tok_idx_safe = tok_idx.clamp(max=n_kv - 1)

        gather_idx = tok_idx_safe.view(bsz, h_kv, gqa, k_eff * block_n, 1).expand(-1, -1, -1, -1, d)
        k_sel = torch.gather(k_view, dim=3, index=gather_idx).reshape(bsz, h_q, k_eff * block_n, d)
        v_sel = torch.gather(v_view, dim=3, index=gather_idx).reshape(bsz, h_q, k_eff * block_n, d)

        q_blk = q[:, :, qs:qe, :]
        q_pos = (q_offset + torch.arange(qs, qe, device=q.device)).view(1, 1, qe - qs, 1)
        kv_pos = tok_idx.view(bsz, h_q, 1, k_eff * block_n)
        mask = valid_tok.view(bsz, h_q, 1, k_eff * block_n).expand(
            bsz, h_q, qe - qs, k_eff * block_n
        )
        if causal:
            mask = mask & (kv_pos <= q_pos)
        out_chunks.append(_safe_masked_sdpa(q_blk, k_sel, v_sel, mask, sm_scale=sm_scale))

    return torch.cat(out_chunks, dim=2)


def open_dbsa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    k_index: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    block_m: int = 64,
    block_n: int = 64,
    top_k: int = 32,
    sink_blocks: int = 2,
    local_blocks: int = 8,
    q_offset: int = 0,
    causal: bool = True,
    mode: str = "quest_max",
    sm_scale: float | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Run 3-stage Open-DBSA selected-block attention on ``q, k, v`` (``[B, H, N, D]``).

    Uses the lazy-compiled Triton FlashAttention kernel on CUDA when ``block_m >= 16`` and
    ``block_n >= 16`` are powers of two and gradients are not required, preserving
    ``HEAD_DIM_PAD`` masking for non-power-of-2 head dimensions (e.g. ``D=96``). Falls back
    transparently to an exact PyTorch selected-block implementation otherwise.
    """
    import torch

    top_p_val = _validate_top_p(top_p)
    bsz, h_q, n_q, d = q.shape
    _, h_kv, n_kv, _ = k.shape
    if h_q % h_kv != 0:
        raise ValueError(f"Query heads ({h_q}) must be divisible by KV heads ({h_kv})")
    if n_q == 0 or n_kv == 0:
        return torch.zeros_like(q)

    gqa = h_q // h_kv
    scale = (1.0 / math.sqrt(d)) if sm_scale is None else float(sm_scale)

    if k_index is None:
        k_index = build_block_index(k, block_size=block_n)
    k_min, k_max, k_mean = k_index

    block_indices = select_dbsa_blocks(
        q,
        k_min,
        k_max,
        k_mean,
        block_m=block_m,
        block_n=block_n,
        top_k=top_k,
        sink_blocks=sink_blocks,
        local_blocks=local_blocks,
        q_offset=q_offset,
        causal=causal,
        mode=mode,
        top_p=top_p_val,
    )
    k_eff = block_indices.shape[-1]

    can_use_triton = (
        q.is_cuda
        and k.is_cuda
        and v.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and d <= 256
        and not (q.requires_grad or k.requires_grad or v.requires_grad)
        and block_m >= 16
        and block_n >= 16
        and _is_power_of_two(block_m)
        and _is_power_of_two(block_n)
    )
    triton_pair = _get_triton_kernel() if can_use_triton else None
    if triton_pair is not None:
        triton_mod, kernel = triton_pair
        k_cast = k if k.dtype == q.dtype else k.to(q.dtype)
        v_cast = v if v.dtype == q.dtype else v.to(q.dtype)
        q_flat = q.reshape(bsz * h_q, n_q, d).contiguous()
        k_flat = k_cast.reshape(bsz * h_kv, n_kv, d).contiguous()
        v_flat = v_cast.reshape(bsz * h_kv, n_kv, d).contiguous()
        out = torch.empty_like(q_flat)

        d_pad = max(16, triton_mod.next_power_of_2(d))
        grid = (triton_mod.cdiv(n_q, block_m), bsz * h_q)
        with torch.cuda.device(q.device):
            kernel[grid](
                q_flat,
                k_flat,
                v_flat,
                out,
                block_indices,
                scale,
                q_flat.stride(0),
                q_flat.stride(1),
                q_flat.stride(2),
                k_flat.stride(0),
                k_flat.stride(1),
                k_flat.stride(2),
                v_flat.stride(0),
                v_flat.stride(1),
                v_flat.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                block_indices.stride(0),
                block_indices.stride(1),
                block_indices.stride(2),
                n_q,
                n_kv,
                TOP_K=k_eff,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                HEAD_DIM=d,
                HEAD_DIM_PAD=d_pad,
                GQA_GROUP=gqa,
                CAUSAL=causal,
                Q_OFFSET=q_offset,
                num_warps=4 if d_pad <= 128 else 8,
                num_stages=2,
            )
        return out.view(bsz, h_q, n_q, d)

    return _dbsa_pytorch_fallback(
        q,
        k,
        v,
        block_indices,
        block_m=block_m,
        block_n=block_n,
        q_offset=q_offset,
        causal=causal,
        sm_scale=scale,
    )


# ---------------------------------------------------------------------------
# 2. Peak-Aligned int8 Lightning Max-Pool Router & Attention
# ---------------------------------------------------------------------------


def quantize_keys_int8(k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token-head int8 quantization of keys ``[B, H_kv, N_kv, D]``.

    Computes an independent scale per ``(batch, head, token)`` in FP32 so outlier channels
    never clip across tokens and all-zero rows never underflow to NaN.

    Returns:
        Tuple ``(k_int8, scale)`` where ``k_int8`` is ``torch.int8`` of shape
        ``[B, H_kv, N_kv, D]`` and ``scale`` is ``torch.float32`` of shape
        ``[B, H_kv, N_kv, 1]`` satisfying ``k_approx = k_int8.float() * scale``.
    """
    import torch

    with torch.no_grad():
        k_f32 = k.float()
        amax = k_f32.abs().amax(dim=-1, keepdim=True)
        scale = (amax / 127.0).clamp(min=1e-12)
        k_q = torch.clamp(torch.round(k_f32 / scale), -127, 127).to(torch.int8)
    return k_q, scale


def _route_lightning_blocks(
    q_sub: torch.Tensor,
    k_int8: torch.Tensor,
    k_scale: torch.Tensor,
    *,
    n_kv: int,
    block_n: int,
    top_k_blocks: int,
    sink_blocks: int,
    local_blocks: int,
    q_end_pos: int,
    causal: bool,
    sm_scale: float,
    kv_stripe: int,
    top_p: float | None = None,
) -> torch.Tensor:
    """Compute Peak-Aligned int8 Lightning Max-Pool top-K block IDs for one query stripe.

    Args:
        q_sub: Query stripe of shape ``[B, H_kv, gqa, s, D]``.
        k_int8: Quantized keys ``[B, H_kv, N_kv, D]`` on GPU or CPU.
        k_scale: Per-token-head scales ``[B, H_kv, N_kv, 1]`` on GPU or CPU.

    Returns:
        Sorted block IDs of shape ``[B, H_kv, k_eff]`` on ``q_sub.device``.
    """
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        bsz, h_kv, gqa, s_len, d = q_sub.shape
        n_blk = (n_kv + block_n - 1) // block_n
        n_q_flat = gqa * s_len
        q_scaled = q_sub.reshape(bsz, h_kv, n_q_flat, d) * sm_scale
        device = q_sub.device
        compute_dtype = q_sub.dtype

        # Align stripe width to block_n so every non-final stripe ends cleanly on a block boundary.
        stripe_aligned = max(block_n, ((kv_stripe + block_n - 1) // block_n) * block_n)

        blk_max_parts: list[torch.Tensor] = []
        kv_pos_c = 0
        while kv_pos_c < n_kv:
            kv_end_c = min(n_kv, kv_pos_c + stripe_aligned)
            c_len = kv_end_c - kv_pos_c
            pad_c = (block_n - (c_len % block_n)) % block_n
            nb_c = (c_len + pad_c) // block_n

            if causal and kv_pos_c > q_end_pos:
                blk_max_parts.append(
                    torch.full(
                        (bsz, h_kv, n_q_flat, nb_c),
                        float("-inf"),
                        dtype=torch.float32,
                        device=device,
                    )
                )
                kv_pos_c = kv_end_c
                continue

            kq_c = k_int8[:, :, kv_pos_c:kv_end_c, :]
            ks_c = k_scale[:, :, kv_pos_c:kv_end_c, :]
            if kq_c.device != device:
                kq_c = kq_c.to(device, non_blocking=True)
                ks_c = ks_c.to(device, non_blocking=True)
            k_deq_c = kq_c.to(compute_dtype) * ks_c.to(compute_dtype)
            sc = torch.matmul(q_scaled, k_deq_c.transpose(-1, -2))

            if causal and kv_end_c - 1 > q_end_pos:
                tok_positions = torch.arange(kv_pos_c, kv_end_c, device=device)
                sc = sc.masked_fill(tok_positions > q_end_pos, float("-inf"))

            if pad_c:
                sc = F.pad(sc, (0, pad_c), value=float("-inf"))
            blk_max_parts.append(sc.view(bsz, h_kv, n_q_flat, nb_c, block_n).amax(dim=-1).float())
            del kq_c, ks_c, k_deq_c, sc
            kv_pos_c = kv_end_c

        blk_max = torch.cat(blk_max_parts, dim=-1)[:, :, :, :n_blk]  # [B, H_kv, gqa*s, n_blk]

        blk_ids = torch.arange(n_blk, device=device)[None, None, None, :]
        if causal:
            causal_ok = (blk_ids * block_n) <= q_end_pos
            last_valid_blk = min(n_blk - 1, max(0, q_end_pos // block_n))
        else:
            causal_ok = torch.ones((1, 1, 1, n_blk), dtype=torch.bool, device=device)
            last_valid_blk = n_blk - 1

        is_sink = blk_ids < sink_blocks
        is_local = (blk_ids <= last_valid_blk) & (blk_ids > (last_valid_blk - local_blocks))
        forced = (is_sink | is_local) & causal_ok

        # Peak-align each (query_head, query_token) over remote causal blocks before GQA union.
        remote_only = blk_max.masked_fill(~causal_ok | forced, float("-inf"))
        remote_peak = remote_only.amax(dim=-1, keepdim=True)
        remote_peak = torch.where(
            torch.isfinite(remote_peak), remote_peak, torch.zeros_like(remote_peak)
        )
        rel_scores = blk_max - remote_peak
        head_blk_scores = rel_scores.amax(dim=2)  # [B, H_kv, n_blk]

        if top_p is None:
            head_blk_scores = head_blk_scores.masked_fill(~causal_ok.squeeze(2), float("-inf"))
            head_blk_scores = head_blk_scores.masked_fill(forced.squeeze(2), 1e9)

            k_eff = min(n_blk, max(1, top_k_blocks + sink_blocks + local_blocks))
            _, top_blks = torch.topk(head_blk_scores, k=k_eff, dim=-1, sorted=False)
            top_blks, _ = torch.sort(top_blks, dim=-1)
            return top_blks

        causal_1d = causal_ok.squeeze(2)
        forced_1d = forced.squeeze(2)
        forced_ids = torch.nonzero(forced_1d.view(-1), as_tuple=False).view(-1)

        k_rem = min(max(0, top_k_blocks), n_blk)
        if k_rem > 0:
            remote_mask = causal_1d & ~forced_1d
            remote_scores = head_blk_scores.masked_fill(~remote_mask, float("-inf"))
            rem_vals, rem_idx = torch.topk(
                remote_scores, k=k_rem, dim=-1, largest=True, sorted=True
            )
            remote_max = rem_vals[..., :1]
            safe_max = torch.where(
                torch.isfinite(remote_max), remote_max, torch.zeros_like(remote_max)
            )
            remote_scores.sub_(safe_max)
            remote_scores.exp_()
            denom = remote_scores.sum(dim=-1, keepdim=True).clamp(min=1e-30)
            top_probs = torch.where(
                torch.isfinite(rem_vals),
                torch.exp(rem_vals - safe_max) / denom,
                torch.zeros_like(rem_vals),
            )
            cum_probs = torch.cumsum(top_probs, dim=-1)
            prev_cum = torch.zeros_like(cum_probs)
            if k_rem > 1:
                prev_cum[..., 1:] = cum_probs[..., :-1]
            keep_rem = torch.isfinite(rem_vals) & (prev_cum < top_p)
            keep_rem[..., 0] = torch.isfinite(rem_vals[..., 0])
            max_rem = int(keep_rem.sum(dim=-1).amax().item())
            if max_rem > 0:
                rem_kept = torch.where(
                    keep_rem[..., :max_rem],
                    rem_idx[..., :max_rem],
                    torch.full((bsz, h_kv, max_rem), -1, dtype=rem_idx.dtype, device=device),
                )
            else:
                rem_kept = torch.empty((bsz, h_kv, 0), dtype=rem_idx.dtype, device=device)
        else:
            rem_kept = torch.empty((bsz, h_kv, 0), dtype=torch.long, device=device)

        forced_exp = forced_ids.view(1, 1, -1).expand(bsz, h_kv, -1)
        combined = torch.cat((forced_exp, rem_kept), dim=-1)
        if combined.shape[-1] == 0:
            return torch.full((bsz, h_kv, 1), -1, dtype=torch.long, device=device)
        top_blks, _ = torch.sort(combined, dim=-1)
        return top_blks


def lightning_maxpool_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    k_int8: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    block_n: int = 8,
    top_k_blocks: int = 512,
    sink_blocks: int = 16,
    local_blocks: int = 64,
    q_offset: int = 0,
    causal: bool = True,
    sm_scale: float | None = None,
    q_stripe: int = 16,
    kv_stripe: int = 32768,
    top_p: float | None = None,
) -> torch.Tensor:
    """Exact fine-block sparse attention routed by Peak-Aligned int8 Lightning Max-Pool.

    Scores all KV tokens against quantized int8 keys in bounded memory stripes, max-pools
    scores over fine ``block_n`` blocks, peak-aligns each ``(query_head, query_token)`` over
    remote causal blocks (``rel_scores = blk_max - remote_peak``) before taking the GQA union,
    and executes exact SDPA over the selected blocks plus sink and local windows.

    Args:
        q: Query tensor ``[B, H_q, N_q, D]``.
        k, v: Key and value tensors ``[B, H_kv, N_kv, D]``.
        k_int8, k_scale: Optional precomputed output of :func:`quantize_keys_int8`.
        block_n: Fine KV block size (default ``8``).
        top_k_blocks: Number of remote fine blocks selected per KV head (default ``512``).
        sink_blocks: Leading fine blocks always included.
        local_blocks: Trailing local fine blocks always included.
        q_offset: Absolute sequence position of ``q[:, :, 0, :]``.
        causal: Apply causal masking relative to ``q_offset``.
        sm_scale: Softmax scale (defaults to ``1 / sqrt(D)``).
        q_stripe: Query tokens scored per stripe to cap peak score memory.
        kv_stripe: KV tokens dequantized per stripe to cap peak score memory.
        top_p: Optional cumulative softmax probability threshold in ``(0.0, 1.0]`` for adaptive
            remote block selection (capped at ``top_k_blocks``, minimum one remote block when
            available). ``None`` selects fixed ``top_k_blocks``.
    """
    import torch

    top_p_val = _validate_top_p(top_p)
    bsz, h_q, n_q, d = q.shape
    _, h_kv, n_kv, _ = k.shape
    if h_q % h_kv != 0:
        raise ValueError(f"Query heads ({h_q}) must be divisible by KV heads ({h_kv})")
    if n_q == 0 or n_kv == 0:
        return torch.zeros_like(q)

    gqa = h_q // h_kv
    scale = (1.0 / math.sqrt(d)) if sm_scale is None else float(sm_scale)

    n_blk = (n_kv + block_n - 1) // block_n
    if top_p_val is None:
        dense_cutoff = top_k_blocks + sink_blocks + local_blocks
    else:
        dense_cutoff = sink_blocks + local_blocks + (1 if top_k_blocks >= 1 else 0)
    if n_blk <= dense_cutoff:
        return _dense_sdpa(q, k, v, causal=causal, q_offset=q_offset, sm_scale=scale)

    if k_int8 is None or k_scale is None:
        k_int8, k_scale = quantize_keys_int8(k)

    q_grp = q.reshape(bsz, h_kv, gqa, n_q, d)
    offsets = torch.arange(block_n, device=q.device)
    out_chunks: list[torch.Tensor] = []

    for qs in range(0, n_q, q_stripe):
        qe = min(n_q, qs + q_stripe)
        q_sub = q_grp[:, :, :, qs:qe, :]  # [B, H_kv, gqa, s, D]
        top_blks = _route_lightning_blocks(
            q_sub,
            k_int8,
            k_scale,
            n_kv=n_kv,
            block_n=block_n,
            top_k_blocks=top_k_blocks,
            sink_blocks=sink_blocks,
            local_blocks=local_blocks,
            q_end_pos=q_offset + qe - 1,
            causal=causal,
            sm_scale=scale,
            kv_stripe=kv_stripe,
            top_p=top_p_val,
        )
        k_eff = top_blks.shape[-1]

        if top_p_val is None:
            tok_idx = (top_blks.unsqueeze(-1) * block_n + offsets).reshape(
                bsz, h_kv, k_eff * block_n
            )
            valid_tok = tok_idx < n_kv
        else:
            valid_blk = top_blks >= 0
            safe_blks = top_blks.clamp(min=0)
            tok_idx = (safe_blks.unsqueeze(-1) * block_n + offsets).reshape(
                bsz, h_kv, k_eff * block_n
            )
            valid_tok = (
                valid_blk.unsqueeze(-1)
                .expand(-1, -1, -1, block_n)
                .reshape(bsz, h_kv, k_eff * block_n)
                & (tok_idx < n_kv)
            )
        tok_idx_safe = tok_idx.clamp(max=n_kv - 1)

        idx_exp = tok_idx_safe.unsqueeze(-1).expand(-1, -1, -1, d)
        k_sel = torch.gather(k, dim=2, index=idx_exp)
        v_sel = torch.gather(v, dim=2, index=idx_exp)
        if k_sel.dtype != q.dtype:
            k_sel = k_sel.to(q.dtype)
        if v_sel.dtype != q.dtype:
            v_sel = v_sel.to(q.dtype)

        q_pos = (q_offset + torch.arange(qs, qe, device=q.device)).view(1, 1, 1, qe - qs, 1)
        kv_pos = tok_idx.view(bsz, h_kv, 1, 1, k_eff * block_n)
        valid_mask = valid_tok.view(bsz, h_kv, 1, 1, k_eff * block_n).expand(
            bsz, h_kv, 1, qe - qs, k_eff * block_n
        )
        if causal:
            valid_mask = valid_mask & (kv_pos <= q_pos)

        q_4d = q_sub.reshape(bsz * h_kv, gqa, qe - qs, d)
        k_4d = k_sel.reshape(bsz * h_kv, 1, k_sel.shape[2], d).expand(-1, gqa, -1, -1)
        v_4d = v_sel.reshape(bsz * h_kv, 1, v_sel.shape[2], d).expand(-1, gqa, -1, -1)
        m_4d = valid_mask.reshape(bsz * h_kv, 1, qe - qs, k_sel.shape[2]).expand(-1, gqa, -1, -1)

        out_sub = _safe_masked_sdpa(q_4d, k_4d, v_4d, m_4d, sm_scale=scale)
        out_chunks.append(out_sub.reshape(bsz, h_q, qe - qs, d))

    return torch.cat(out_chunks, dim=2)


# ---------------------------------------------------------------------------
# 3. CPU-Pinned KV Offload State with GPU/CPU int8 Index
# ---------------------------------------------------------------------------


class _GrowableSeqBuffer:
    """Geometrically growing tensor buffer along sequence dimension ``dim=2``.

    Backs each layer slot with a preallocated buffer (2x growth below 4096 tokens, 1.5x at
    >= 4096 tokens, preserving ``pin_memory`` on CPU when requested) and a ``used_len``
    cursor, writing appended chunks in-place and returning zero-copy slices.
    """

    __slots__ = ("buf", "pin_memory", "used_len")

    def __init__(self, *, pin_memory: bool = False) -> None:
        self.buf: torch.Tensor | None = None
        self.used_len: int = 0
        self.pin_memory: bool = pin_memory

    @property
    def capacity(self) -> int:
        return 0 if self.buf is None else int(self.buf.shape[2])

    def _alloc(
        self,
        shape: tuple[int, int, int, int],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        import torch

        use_pin = self.pin_memory and device.type == "cpu" and torch.cuda.is_available()
        return torch.empty(shape, dtype=dtype, device=device, pin_memory=use_pin)

    def append(
        self, chunk: torch.Tensor, *, target_device: torch.device | None = None
    ) -> int:
        """Append ``chunk`` of shape ``[B, H, L, D]`` in-place and return new ``used_len``."""
        src = chunk.detach()
        bsz, heads, add_len, dim = src.shape
        if add_len == 0:
            return self.used_len
        dev = src.device if target_device is None else target_device

        old_len = self.used_len
        new_len = old_len + add_len

        if self.buf is None:
            self.buf = self._alloc((bsz, heads, new_len, dim), dtype=src.dtype, device=dev)
        elif (
            new_len > int(self.buf.shape[2])
            or self.buf.device != dev
            or self.buf.dtype != src.dtype
            or int(self.buf.shape[0]) != bsz
            or int(self.buf.shape[1]) != heads
            or int(self.buf.shape[3]) != dim
        ):
            if (
                int(self.buf.shape[0]) != bsz
                or int(self.buf.shape[1]) != heads
                or int(self.buf.shape[3]) != dim
            ):
                raise ValueError(
                    f"Incompatible KV chunk shape {tuple(src.shape)} for buffer "
                    f"with shape {tuple(self.buf.shape)}"
                )
            old_cap = int(self.buf.shape[2])
            if new_len <= old_cap:
                new_cap = old_cap
            elif old_cap < 4096:
                new_cap = max(new_len, old_cap * 2, old_cap + 64)
            else:
                new_cap = max(new_len, old_cap + (old_cap // 2))
            new_buf = self._alloc((bsz, heads, new_cap, dim), dtype=src.dtype, device=dev)
            if old_len > 0:
                new_buf[:, :, :old_len, :].copy_(
                    self.buf[:, :, :old_len, :], non_blocking=False
                )
            self.buf = new_buf

        self.buf[:, :, old_len:new_len, :].copy_(src, non_blocking=False)
        self.used_len = new_len
        return new_len

    def view(self) -> torch.Tensor:
        """Return zero-copy slice ``buf[:, :, :used_len, :]``."""
        if self.buf is None:
            raise KeyError("Sequence buffer is empty")
        return self.buf[:, :, : self.used_len, :]


class OpenDBSAOffloadState:
    """Stores full-attention K, V caches in CPU RAM alongside a compact GPU or CPU int8 index.

    Enables 256K-512K+ native context on consumer 24 GB GPUs by keeping BF16 KV blocks in
    geometrically preallocated pinned host RAM and transferring only the top-K blocks selected
    by Peak-Aligned int8 Lightning Max-Pool onto the compute device per query stripe.
    """

    def __init__(
        self,
        *,
        block_n: int = 8,
        keep_index_on_gpu: bool = True,
        gpu_index_max_len: int = 262144,
        pin_memory: bool = True,
    ) -> None:
        if block_n < 1:
            raise ValueError(f"block_n must be >= 1, got {block_n}")
        if gpu_index_max_len < 0:
            raise ValueError(f"gpu_index_max_len must be >= 0, got {gpu_index_max_len}")
        self.block_n = block_n
        self.keep_index_on_gpu = keep_index_on_gpu
        self.gpu_index_max_len = gpu_index_max_len
        self.pin_memory = pin_memory
        self.k_cpu: dict[int, _GrowableSeqBuffer] = {}
        self.v_cpu: dict[int, _GrowableSeqBuffer] = {}
        self.k_int8: dict[int, _GrowableSeqBuffer] = {}
        self.k_scale: dict[int, _GrowableSeqBuffer] = {}
        self.total_len: dict[int, int] = {}
        self._index_on_cpu: set[int] = set()

    def seq_len(self, layer_idx: int = 0) -> int:
        """Total number of cached tokens stored for ``layer_idx``."""
        return self.total_len.get(layer_idx, 0)

    def clear(self, layer_idx: int | None = None) -> None:
        """Release cached KV tensors and int8 indices for one layer or all layers."""
        if layer_idx is None:
            self.k_cpu.clear()
            self.v_cpu.clear()
            self.k_int8.clear()
            self.k_scale.clear()
            self.total_len.clear()
            self._index_on_cpu.clear()
            return
        self.k_cpu.pop(layer_idx, None)
        self.v_cpu.pop(layer_idx, None)
        self.k_int8.pop(layer_idx, None)
        self.k_scale.pop(layer_idx, None)
        self.total_len.pop(layer_idx, None)
        self._index_on_cpu.discard(layer_idx)

    def reset(self) -> None:
        """Alias for :meth:`clear` with no arguments."""
        self.clear()

    def append(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor) -> int:
        """Append a new KV chunk ``[B, H_kv, chunk, D]`` to CPU RAM and update the int8 index."""
        import torch

        k_q, k_s = quantize_keys_int8(k_new)
        new_total = self.total_len.get(layer_idx, 0) + int(k_new.shape[2])

        demote_to_cpu = (
            not self.keep_index_on_gpu
            or not k_new.is_cuda
            or new_total > self.gpu_index_max_len
            or layer_idx in self._index_on_cpu
        )
        cpu_dev = torch.device("cpu")
        if demote_to_cpu:
            self._index_on_cpu.add(layer_idx)
            idx_device = cpu_dev
        else:
            idx_device = k_q.device

        k_buf = self.k_cpu.get(layer_idx)
        if k_buf is None:
            k_buf = _GrowableSeqBuffer(pin_memory=self.pin_memory)
            self.k_cpu[layer_idx] = k_buf
        v_buf = self.v_cpu.get(layer_idx)
        if v_buf is None:
            v_buf = _GrowableSeqBuffer(pin_memory=self.pin_memory)
            self.v_cpu[layer_idx] = v_buf
        q_buf = self.k_int8.get(layer_idx)
        if q_buf is None:
            q_buf = _GrowableSeqBuffer(pin_memory=self.pin_memory)
            self.k_int8[layer_idx] = q_buf
        s_buf = self.k_scale.get(layer_idx)
        if s_buf is None:
            s_buf = _GrowableSeqBuffer(pin_memory=self.pin_memory)
            self.k_scale[layer_idx] = s_buf

        k_buf.append(k_new, target_device=cpu_dev)
        v_buf.append(v_new, target_device=cpu_dev)
        q_buf.append(k_q, target_device=idx_device)
        s_buf.append(k_s, target_device=idx_device)
        self.total_len[layer_idx] = new_total
        return new_total

    def get_index(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return zero-copy ``(k_int8, k_scale)`` views for ``layer_idx``."""
        return self.k_int8[layer_idx].view(), self.k_scale[layer_idx].view()

    def get_kv(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return zero-copy ``(k_cpu, v_cpu)`` views for ``layer_idx``."""
        return self.k_cpu[layer_idx].view(), self.v_cpu[layer_idx].view()

    def _consolidate_kv(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.get_kv(layer_idx)

    def gather_blocks_to_gpu(
        self, layer_idx: int, top_blks: torch.Tensor, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather selected ``block_n`` blocks for ``layer_idx`` from CPU RAM onto ``device``."""
        import torch

        k_all, v_all = self.get_kv(layer_idx)
        bsz, h_kv, n_kv, d = k_all.shape
        k_eff = top_blks.shape[-1]
        blks_cpu = top_blks.to("cpu")
        valid_blk = blks_cpu >= 0
        safe_blks = blks_cpu.clamp(min=0)
        offsets = torch.arange(self.block_n)
        tok_idx = (safe_blks.unsqueeze(-1) * self.block_n + offsets).reshape(
            bsz, h_kv, k_eff * self.block_n
        )
        tok_idx_safe = tok_idx.clamp(max=n_kv - 1)
        idx_exp = tok_idx_safe.unsqueeze(-1).expand(-1, -1, -1, d)
        non_blocking = device.type == "cuda"
        k_sel = torch.gather(k_all, dim=2, index=idx_exp).to(device, non_blocking=non_blocking)
        v_sel = torch.gather(v_all, dim=2, index=idx_exp).to(device, non_blocking=non_blocking)
        if not bool(valid_blk.all()):
            valid_tok = (
                valid_blk.unsqueeze(-1)
                .expand(-1, -1, -1, self.block_n)
                .reshape(bsz, h_kv, k_eff * self.block_n)
            )
            tok_idx = torch.where(valid_tok, tok_idx, torch.full_like(tok_idx, n_kv))
        return k_sel, v_sel, tok_idx.to(device, non_blocking=non_blocking)

    def attend(
        self,
        layer_idx: int,
        q: torch.Tensor,
        *,
        top_k_blocks: int = 512,
        sink_blocks: int = 16,
        local_blocks: int = 64,
        q_offset: int = 0,
        causal: bool = True,
        sm_scale: float | None = None,
        q_stripe: int = 16,
        kv_stripe: int = 32768,
        top_p: float | None = None,
    ) -> torch.Tensor:
        """Route ``q`` via stored int8 keys and attend over blocks gathered from CPU RAM."""
        import torch

        top_p_val = _validate_top_p(top_p)
        bsz, h_q, n_q, d = q.shape
        n_kv = self.total_len.get(layer_idx, 0)
        if n_q == 0 or n_kv == 0:
            return torch.zeros_like(q)

        k_q_all, k_s_all = self.get_index(layer_idx)
        h_kv = k_q_all.shape[1]
        if h_q % h_kv != 0:
            raise ValueError(f"Query heads ({h_q}) must be divisible by KV heads ({h_kv})")
        gqa = h_q // h_kv
        scale = (1.0 / math.sqrt(d)) if sm_scale is None else float(sm_scale)

        n_blk = (n_kv + self.block_n - 1) // self.block_n
        if top_p_val is None:
            dense_cutoff = top_k_blocks + sink_blocks + local_blocks
        else:
            dense_cutoff = sink_blocks + local_blocks + (1 if top_k_blocks >= 1 else 0)
        if n_blk <= dense_cutoff:
            k_all, v_all = self.get_kv(layer_idx)
            non_blocking = q.device.type == "cuda"
            k_dev = k_all.to(q.device, non_blocking=non_blocking)
            v_dev = v_all.to(q.device, non_blocking=non_blocking)
            return _dense_sdpa(q, k_dev, v_dev, causal=causal, q_offset=q_offset, sm_scale=scale)

        q_grp = q.reshape(bsz, h_kv, gqa, n_q, d)
        out_chunks: list[torch.Tensor] = []

        for qs in range(0, n_q, q_stripe):
            qe = min(n_q, qs + q_stripe)
            q_sub = q_grp[:, :, :, qs:qe, :]
            top_blks = _route_lightning_blocks(
                q_sub,
                k_q_all,
                k_s_all,
                n_kv=n_kv,
                block_n=self.block_n,
                top_k_blocks=top_k_blocks,
                sink_blocks=sink_blocks,
                local_blocks=local_blocks,
                q_end_pos=q_offset + qe - 1,
                causal=causal,
                sm_scale=scale,
                kv_stripe=kv_stripe,
                top_p=top_p_val,
            )
            k_sel, v_sel, tok_idx = self.gather_blocks_to_gpu(layer_idx, top_blks, q.device)
            if k_sel.dtype != q.dtype:
                k_sel = k_sel.to(q.dtype)
            if v_sel.dtype != q.dtype:
                v_sel = v_sel.to(q.dtype)

            q_pos = (q_offset + torch.arange(qs, qe, device=q.device)).view(1, 1, 1, qe - qs, 1)
            kv_pos = tok_idx.view(bsz, h_kv, 1, 1, k_sel.shape[2])
            valid_mask = ((kv_pos >= 0) & (kv_pos < n_kv)).expand(
                bsz, h_kv, 1, qe - qs, k_sel.shape[2]
            )
            if causal:
                valid_mask = valid_mask & (kv_pos <= q_pos)

            q_4d = q_sub.reshape(bsz * h_kv, gqa, qe - qs, d)
            k_4d = k_sel.reshape(bsz * h_kv, 1, k_sel.shape[2], d).expand(-1, gqa, -1, -1)
            v_4d = v_sel.reshape(bsz * h_kv, 1, v_sel.shape[2], d).expand(-1, gqa, -1, -1)
            m_4d = valid_mask.reshape(bsz * h_kv, 1, qe - qs, k_sel.shape[2]).expand(
                -1, gqa, -1, -1
            )
            out_sub = _safe_masked_sdpa(q_4d, k_4d, v_4d, m_4d, sm_scale=scale)
            out_chunks.append(out_sub.reshape(bsz, h_q, qe - qs, d))

        return torch.cat(out_chunks, dim=2)


# ---------------------------------------------------------------------------
# 4. Model-Agnostic Structural Discovery & Patch / Restore
# ---------------------------------------------------------------------------


def _text_config(obj: Any) -> Any:
    cfg = getattr(obj, "config", None)
    if cfg is None:
        return None
    getter = getattr(cfg, "get_text_config", None)
    if callable(getter):
        try:
            return getter()
        except Exception:  # noqa: BLE001, S110
            pass
    return getattr(cfg, "text_config", cfg)


def _direct_child(module: Any, attr: str) -> Any:
    from torch import nn

    children = getattr(module, "_modules", None)
    if isinstance(children, dict) and attr in children:
        child = children[attr]
        return child if isinstance(child, nn.Module) else None
    child = getattr(module, attr, None)
    return child if isinstance(child, nn.Module) else None


def _has_qkv_projections(module: Any) -> bool:
    has_out = _direct_child(module, "o_proj") is not None or (
        _direct_child(module, "out_proj") is not None
    )
    if not has_out:
        return False
    has_separate = (
        _direct_child(module, "q_proj") is not None
        and _direct_child(module, "k_proj") is not None
        and _direct_child(module, "v_proj") is not None
    )
    has_fused = _direct_child(module, "qkv_proj") is not None
    return has_separate or has_fused


def _skip_reason_for_attention(
    module: Any,
    model_text_cfg: Any,
    parent_layer_type: str | None,
) -> str | None:
    if any(hasattr(module, attr) for attr in _NON_FULL_MODULE_ATTRS):
        return "linear_or_recurrent"
    if getattr(module, "is_cross_attention", False) is True:
        return "cross_attention"
    if getattr(module, "is_causal", True) is False:
        return "bidirectional_attention"
    if getattr(module, "is_sliding", False) is True:
        return "sliding_attention"
    if getattr(module, "sliding_window", None) is not None:
        return "sliding_attention"

    mod_layer_type = getattr(module, "layer_type", None) or parent_layer_type
    if isinstance(mod_layer_type, str) and mod_layer_type != "full_attention":
        return mod_layer_type

    mod_cfg = getattr(module, "config", None) or model_text_cfg
    if getattr(mod_cfg, "is_causal", True) is False:
        return "bidirectional_attention"
    layer_idx = getattr(module, "layer_idx", None)
    layer_types = getattr(mod_cfg, "layer_types", None) or getattr(
        model_text_cfg, "layer_types", None
    )
    if (
        isinstance(layer_idx, int)
        and not isinstance(layer_idx, bool)
        and isinstance(layer_types, (list, tuple))
        and 0 <= layer_idx < len(layer_types)
    ):
        declared = str(layer_types[layer_idx])
        if declared != "full_attention":
            return declared

    if (
        getattr(mod_cfg, "use_sliding_window", False) is True
        and getattr(mod_cfg, "sliding_window", None) is not None
        and isinstance(layer_idx, int)
        and not isinstance(layer_idx, bool)
        and layer_idx >= int(getattr(mod_cfg, "max_window_layers", 0))
    ):
        return "sliding_attention"

    return None


def discover_full_attention_modules(
    model: Any,
) -> tuple[list[tuple[str, Any]], dict[str, int]]:
    """Discover full-attention modules structurally without model-family whitelists.

    Matches modules owning either separate ``(q_proj, k_proj, v_proj)`` or fused ``qkv_proj``
    alongside an output projection (``o_proj`` / ``out_proj``), excluding linear-attention,
    recurrent/SSM, cross-attention, and sliding-window layers.

    Returns:
        Tuple ``(discovered, skipped)`` where ``discovered`` is a list of
        ``(qualified_name, module)`` pairs and ``skipped`` counts excluded attention-like
        modules by reason.
    """
    model_text_cfg = _text_config(model)
    modules_by_name = dict(model.named_modules())
    discovered: list[tuple[str, Any]] = []
    skipped: dict[str, int] = {}

    for name, module in modules_by_name.items():
        if not _has_qkv_projections(module):
            continue
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        parent = modules_by_name.get(parent_name) if parent_name else None
        parent_layer_type = getattr(parent, "layer_type", None) if parent is not None else None
        reason = _skip_reason_for_attention(module, model_text_cfg, parent_layer_type)
        if reason is not None:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        discovered.append((name, module))

    return discovered, skipped


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    import torch

    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Model-agnostic RoPE supporting both full and partial rotary dimensions."""
    import torch

    if cos.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    rotary_dim = cos.shape[-1]
    if rotary_dim == q.shape[-1]:
        q_embed = (q * cos) + (_rotate_half(q) * sin)
        k_embed = (k * cos) + (_rotate_half(k) * sin)
        return q_embed.to(q.dtype), k_embed.to(k.dtype)
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_rot = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    k_rot = (k_rot * cos) + (_rotate_half(k_rot) * sin)
    q_embed = torch.cat((q_rot.to(q.dtype), q_pass), dim=-1)
    k_embed = torch.cat((k_rot.to(k.dtype), k_pass), dim=-1)
    return q_embed.to(q.dtype), k_embed.to(k.dtype)


def _linear_in_features(module: Any) -> int | None:
    val = getattr(module, "in_features", None)
    if isinstance(val, int):
        return val
    base = getattr(module, "base_layer", None)
    val = getattr(base, "in_features", None)
    return val if isinstance(val, int) else None


def _resolve_attention_dims(module: Any, name: str) -> tuple[int, int, int]:
    """Infer ``(head_dim, num_heads, num_kv_heads)`` structurally from an attention module."""
    cfg = getattr(module, "config", None)
    out_proj = _direct_child(module, "o_proj") or _direct_child(module, "out_proj")
    o_in = _linear_in_features(out_proj)

    head_dim = getattr(module, "head_dim", None)
    if not isinstance(head_dim, int):
        cfg_hd = getattr(cfg, "head_dim", None)
        head_dim = cfg_hd if isinstance(cfg_hd, int) else None

    num_heads = getattr(module, "num_heads", None)
    if not isinstance(num_heads, int):
        cfg_nh = getattr(cfg, "num_attention_heads", None)
        num_heads = cfg_nh if isinstance(cfg_nh, int) else None

    if head_dim is None and num_heads is not None and o_in is not None:
        head_dim = o_in // num_heads
    if head_dim is None and num_heads is not None:
        hidden_size = getattr(cfg, "hidden_size", None)
        if isinstance(hidden_size, int):
            head_dim = hidden_size // num_heads
    if head_dim is None:
        raise ValueError(f"Cannot infer head_dim for attention module {name!r}")

    if num_heads is None:
        if o_in is not None:
            num_heads = o_in // head_dim
        else:
            raise ValueError(f"Cannot infer num_heads for attention module {name!r}")

    num_kv_heads = getattr(module, "num_key_value_heads", None)
    if not isinstance(num_kv_heads, int):
        cfg_nkv = getattr(cfg, "num_key_value_heads", None)
        num_kv_heads = cfg_nkv if isinstance(cfg_nkv, int) else None
    if num_kv_heads is None:
        nkv_groups = getattr(module, "num_key_value_groups", None)
        if isinstance(nkv_groups, int) and nkv_groups > 0:
            num_kv_heads = num_heads // nkv_groups
        else:
            k_proj = _direct_child(module, "k_proj")
            k_out = getattr(k_proj, "out_features", None)
            if not isinstance(k_out, int) and k_proj is not None:
                k_out = getattr(getattr(k_proj, "base_layer", None), "out_features", None)
            if isinstance(k_out, int):
                num_kv_heads = k_out // head_dim
            else:
                qkv_proj = _direct_child(module, "qkv_proj")
                qkv_out = getattr(qkv_proj, "out_features", None)
                if not isinstance(qkv_out, int) and qkv_proj is not None:
                    qkv_out = getattr(getattr(qkv_proj, "base_layer", None), "out_features", None)
                if isinstance(qkv_out, int):
                    num_kv_heads = (qkv_out - num_heads * head_dim) // (2 * head_dim)
                else:
                    num_kv_heads = num_heads

    return head_dim, num_heads, num_kv_heads


def _expects_tuple_return(module: Any, orig_forward: Any) -> bool:
    if hasattr(getattr(module, "config", None), "_attn_implementation"):
        return True
    try:
        sig = inspect.signature(orig_forward)
    except (TypeError, ValueError):
        return False
    ret = sig.return_annotation
    if ret is not inspect.Signature.empty:
        ret_str = str(ret).lower()
        if "tuple" in ret_str:
            return True
        if "tensor" in ret_str:
            return False
    params = sig.parameters
    return any(p in params for p in ("past_key_values", "past_key_value", "position_embeddings"))


def _safe_hf_layer_idx(module: Any, fallback_layer_idx: int) -> int:
    raw_idx = getattr(module, "layer_idx", None)
    return (
        raw_idx
        if isinstance(raw_idx, int) and not isinstance(raw_idx, bool)
        else fallback_layer_idx
    )


def _make_weak_ref(obj: Any) -> Any:
    if obj is None:
        return None
    try:
        return weakref.ref(obj)
    except TypeError:
        return obj


def _resolve_weak_ref(ref: Any) -> Any:
    if isinstance(ref, weakref.ReferenceType):
        return ref()
    return ref


def _key_fingerprint(
    key: torch.Tensor, length: int
) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
    mid = length // 2
    return (
        mid,
        key[:, :, 0, :].detach().clone(),
        key[:, :, mid, :].detach().clone(),
        key[:, :, length - 1, :].detach().clone(),
    )


def _cache_seq_len(cache_obj: Any, hf_layer_idx: int | None) -> int | None:
    if cache_obj is None or not hasattr(cache_obj, "get_seq_length"):
        return None
    try:
        val = (
            cache_obj.get_seq_length(hf_layer_idx)
            if hf_layer_idx is not None
            else cache_obj.get_seq_length()
        )
    except TypeError:
        try:
            val = cache_obj.get_seq_length()
        except Exception:  # noqa: BLE001
            return None
    except Exception:  # noqa: BLE001
        return None
    if val is None:
        return None
    try:
        return int(val)
    except Exception:  # noqa: BLE001
        return None


def _has_masked_keys(
    attention_mask: torch.Tensor | None,
    *,
    bsz: int,
    q_len: int,
    kv_len: int,
    q_offset: int,
    causal: bool,
) -> bool:
    """Return ``True`` when ``attention_mask`` differs from standard unpadded causal attention."""
    if attention_mask is None:
        return False
    if attention_mask.ndim == 2:
        m2 = attention_mask[:, :kv_len]
        return not bool(m2.bool().all())
    if attention_mask.ndim == 4:
        import torch

        m4 = attention_mask[:, :, :, :kv_len]
        allowed = m4 if m4.dtype == torch.bool else (m4 == 0)
        if not causal or (q_len == 1 and q_offset >= kv_len - 1):
            return not bool(allowed.all())
        q_pos = (q_offset + torch.arange(q_len, device=allowed.device)).view(1, 1, q_len, 1)
        kv_pos = torch.arange(kv_len, device=allowed.device).view(1, 1, 1, kv_len)
        causal_region = kv_pos <= q_pos
        return bool((allowed != causal_region).any())
    return bsz > 1


@dataclass
class _SavedForward:
    name: str
    module: Any
    had_instance_attr: bool
    saved_instance_attr: Any


@dataclass
class _SavedAttr:
    module: Any
    attr_name: str
    had_instance_attr: bool
    saved_instance_attr: Any


@dataclass
class _BoundCacheOverride:
    cache_ref: Any
    orig_attrs: dict[str, tuple[bool, Any]]


@dataclass
class _Int8KeyCacheEntry:
    k_int8: _GrowableSeqBuffer
    k_scale: _GrowableSeqBuffer
    has_cache_obj: bool
    cache_ref: Any
    fingerprint: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass
class _OpenDBSAModelState:
    config: OpenDBSAConfig
    patched: list[_SavedForward] = field(default_factory=list)
    patched_ids: set[int] = field(default_factory=set)
    skipped_first_n_attn_layers: int = 0
    skipped_first_layer_names: list[str] = field(default_factory=list)
    patched_mask_hooks: list[_SavedAttr] = field(default_factory=list)
    saved_attn_impls: list[tuple[Any, Any]] = field(default_factory=list)
    registered_impl_name: str | None = None
    registered_mask_interface: bool = False
    orig_fallback_impl: str | None = None
    hf_layer_by_slot: dict[int, int] = field(default_factory=dict)
    offload_slot_by_hf_layer: dict[int, int] = field(default_factory=dict)
    first_offload_slot_key: int | None = None
    active_call_cache: dict[int, Any] = field(default_factory=dict)
    int8_cache: dict[int, _Int8KeyCacheEntry] = field(default_factory=dict)
    offload: OpenDBSAOffloadState | None = None
    offload_cache_refs: dict[int, Any] = field(default_factory=dict)
    bound_cache_overrides: dict[int, _BoundCacheOverride] = field(default_factory=dict)

    def _restore_cache_override(self, cache_id: int) -> None:
        override = self.bound_cache_overrides.pop(cache_id, None)
        if override is None:
            return
        cache_obj = _resolve_weak_ref(override.cache_ref)
        if cache_obj is None:
            return
        inst_dict = getattr(cache_obj, "__dict__", None)
        for attr_name, (had_attr, saved_val) in override.orig_attrs.items():
            if had_attr:
                setattr(cache_obj, attr_name, saved_val)
            elif isinstance(inst_dict, dict):
                inst_dict.pop(attr_name, None)

    def restore_all_cache_overrides(self) -> None:
        for cache_id in list(self.bound_cache_overrides.keys()):
            self._restore_cache_override(cache_id)

    def clear_caches(self) -> None:
        self.int8_cache.clear()
        self.active_call_cache.clear()
        self.offload_cache_refs.clear()
        self.restore_all_cache_overrides()
        if self.offload is not None:
            self.offload.clear()

    def get_or_update_int8_keys(
        self,
        slot_key: int,
        key: torch.Tensor,
        *,
        q_len: int,
        cache_obj: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import torch

        kv_len = int(key.shape[2])
        if kv_len == 0:
            return quantize_keys_int8(key)

        entry = self.int8_cache.get(slot_key)
        can_reuse = False
        if entry is not None and q_len < kv_len:
            has_cache = cache_obj is not None
            prev_cache = _resolve_weak_ref(entry.cache_ref)
            same_cache = (entry.has_cache_obj == has_cache) and (
                (not has_cache) or (prev_cache is cache_obj)
            )
            old_n = entry.k_int8.used_len
            buf_q = entry.k_int8.buf
            if (
                same_cache
                and buf_q is not None
                and 0 < old_n <= kv_len
                and int(buf_q.shape[0]) == int(key.shape[0])
                and int(buf_q.shape[1]) == int(key.shape[1])
                and int(buf_q.shape[3]) == int(key.shape[3])
                and buf_q.device == key.device
            ):
                mid_idx, fp_first, fp_mid, fp_last = entry.fingerprint
                if (
                    fp_first.dtype == key.dtype
                    and fp_first.device == key.device
                    and fp_first.shape == (key.shape[0], key.shape[1], key.shape[3])
                    and bool(torch.equal(key[:, :, 0, :], fp_first))
                    and bool(torch.equal(key[:, :, mid_idx, :], fp_mid))
                    and bool(torch.equal(key[:, :, old_n - 1, :], fp_last))
                ):
                    can_reuse = True

        if not can_reuse:
            k_q, k_s = quantize_keys_int8(key)
            q_buf = _GrowableSeqBuffer(pin_memory=False)
            s_buf = _GrowableSeqBuffer(pin_memory=False)
            q_buf.append(k_q)
            s_buf.append(k_s)
            self.int8_cache[slot_key] = _Int8KeyCacheEntry(
                k_int8=q_buf,
                k_scale=s_buf,
                has_cache_obj=(cache_obj is not None),
                cache_ref=_make_weak_ref(cache_obj),
                fingerprint=_key_fingerprint(key, kv_len),
            )
            return q_buf.view(), s_buf.view()

        assert entry is not None
        old_n = entry.k_int8.used_len
        if old_n < kv_len:
            new_q, new_s = quantize_keys_int8(key[:, :, old_n:kv_len, :])
            entry.k_int8.append(new_q)
            entry.k_scale.append(new_s)
            entry.fingerprint = _key_fingerprint(key, kv_len)
        return entry.k_int8.view(), entry.k_scale.view()


def _dispatch_open_dbsa_v3(
    state: _OpenDBSAModelState,
    slot_key: int,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    sm_scale: float | None,
    is_final_chunk: bool,
    attention_mask: torch.Tensor | None = None,
    cache_obj: Any = None,
    hf_layer_idx: int | None = None,
) -> torch.Tensor:
    import torch

    cfg = state.config
    bsz = int(query.shape[0])
    q_len = int(query.shape[2])
    kv_len = int(key.shape[2])
    causal = q_len > 1
    scale = (1.0 / math.sqrt(query.shape[-1])) if sm_scale is None else float(sm_scale)

    # StaticCache (and similar preallocated caches) returns full max_cache_len buffers whose
    # trailing entries beyond cache.get_seq_length() are uninitialized zeros.
    valid_kv_len = _cache_seq_len(cache_obj, hf_layer_idx)
    if valid_kv_len is not None and 0 < valid_kv_len < kv_len:
        if valid_kv_len < q_len:
            state.int8_cache.pop(slot_key, None)
            return _dense_sdpa(
                query,
                key,
                value,
                causal=causal,
                q_offset=0,
                sm_scale=scale,
                attention_mask=attention_mask,
            )
        key = key[:, :, :valid_kv_len, :]
        value = value[:, :, :valid_kv_len, :]
        kv_len = valid_kv_len
        if (
            attention_mask is not None
            and attention_mask.ndim == 4
            and attention_mask.shape[-1] > kv_len
        ):
            attention_mask = attention_mask[:, :, :, :kv_len]

    q_offset = kv_len - q_len

    if q_len == kv_len:
        state.int8_cache.pop(slot_key, None)

    if kv_len <= cfg.min_sparse_len or _has_masked_keys(
        attention_mask,
        bsz=bsz,
        q_len=q_len,
        kv_len=kv_len,
        q_offset=q_offset,
        causal=causal,
    ):
        return _dense_sdpa(
            query,
            key,
            value,
            causal=causal,
            q_offset=q_offset,
            sm_scale=scale,
            attention_mask=attention_mask,
        )

    is_final_or_decode = (q_len == 1) or is_final_chunk
    if not is_final_or_decode:
        return open_dbsa_attention(
            query,
            key,
            value,
            block_m=cfg.block_m,
            block_n=cfg.bulk_block_n,
            top_k=cfg.bulk_top_k,
            sink_blocks=cfg.bulk_sink_blocks,
            local_blocks=cfg.bulk_local_blocks,
            q_offset=q_offset,
            causal=causal,
            sm_scale=scale,
            top_p=cfg.top_p,
        )

    k_q, k_s = state.get_or_update_int8_keys(
        slot_key, key, q_len=q_len, cache_obj=cache_obj
    )
    if cfg.tail_tokens > 0 and q_len > cfg.tail_tokens:
        q_pre = query[:, :, : -cfg.tail_tokens, :]
        q_tail = query[:, :, -cfg.tail_tokens :, :]
        out_pre = open_dbsa_attention(
            q_pre,
            key,
            value,
            block_m=cfg.block_m,
            block_n=cfg.bulk_block_n,
            top_k=cfg.bulk_top_k,
            sink_blocks=cfg.bulk_sink_blocks,
            local_blocks=cfg.bulk_local_blocks,
            q_offset=q_offset,
            causal=True,
            sm_scale=scale,
            top_p=cfg.top_p,
        )
        out_tail = lightning_maxpool_attention(
            q_tail,
            key,
            value,
            k_int8=k_q,
            k_scale=k_s,
            block_n=cfg.block_n,
            top_k_blocks=cfg.top_k_blocks,
            sink_blocks=cfg.sink_blocks,
            local_blocks=cfg.local_blocks,
            q_offset=kv_len - cfg.tail_tokens,
            causal=True,
            sm_scale=scale,
            top_p=cfg.top_p,
        )
        return torch.cat((out_pre, out_tail), dim=2)

    return lightning_maxpool_attention(
        query,
        key,
        value,
        k_int8=k_q,
        k_scale=k_s,
        block_n=cfg.block_n,
        top_k_blocks=cfg.top_k_blocks,
        sink_blocks=cfg.sink_blocks,
        local_blocks=cfg.local_blocks,
        q_offset=q_offset,
        causal=causal,
        sm_scale=scale,
        top_p=cfg.top_p,
    )


def _bind_offload_cache_hooks(state: _OpenDBSAModelState, cache_obj: Any) -> None:
    """Bind per-instance ``get_seq_length``/``get_mask_sizes`` overrides on an HF ``Cache``."""
    cache_id = id(cache_obj)
    existing = state.bound_cache_overrides.get(cache_id)
    if existing is not None:
        if _resolve_weak_ref(existing.cache_ref) is cache_obj:
            return
        state._restore_cache_override(cache_id)

    inst_dict = getattr(cache_obj, "__dict__", None)
    if not isinstance(inst_dict, dict):
        return
    if not hasattr(cache_obj, "get_seq_length"):
        return

    orig_attrs: dict[str, tuple[bool, Any]] = {}

    def _is_layer0_sliding() -> bool:
        sliding = getattr(cache_obj, "is_sliding", None)
        if sliding is None:
            return False
        if isinstance(sliding, bool):
            return sliding
        try:
            return len(sliding) > 0 and bool(sliding[0])
        except (TypeError, IndexError):
            return bool(sliding)

    def _offload_len_for_layer(layer_idx: int) -> int:
        if state.offload is None:
            return 0
        slot_key = state.offload_slot_by_hf_layer.get(layer_idx)
        if slot_key is None:
            if layer_idx == 0 and state.first_offload_slot_key is not None:
                slot_key = state.first_offload_slot_key
            else:
                return 0
        return state.offload.seq_len(slot_key)

    orig_get_seq_length = cache_obj.get_seq_length
    orig_attrs["get_seq_length"] = (
        "get_seq_length" in inst_dict,
        inst_dict.get("get_seq_length"),
    )

    def _get_seq_length(layer_idx: int = 0) -> int:
        offload_len = _offload_len_for_layer(layer_idx)
        try:
            orig_val = orig_get_seq_length(layer_idx)
        except ValueError:
            if offload_len > 0:
                return offload_len
            raise
        if offload_len > 0:
            return max(int(orig_val), offload_len)
        return orig_val

    cache_obj.get_seq_length = _get_seq_length

    if hasattr(cache_obj, "get_mask_sizes"):
        orig_get_mask_sizes = cache_obj.get_mask_sizes
        orig_attrs["get_mask_sizes"] = (
            "get_mask_sizes" in inst_dict,
            inst_dict.get("get_mask_sizes"),
        )

        def _get_mask_sizes(query_length: int, layer_idx: int = 0) -> tuple[int, int]:
            slot_key = state.offload_slot_by_hf_layer.get(layer_idx)
            if slot_key is not None:
                offload_len = state.offload.seq_len(slot_key) if state.offload is not None else 0
                try:
                    orig_kv_len, orig_kv_offset = orig_get_mask_sizes(query_length, layer_idx)
                except ValueError:
                    if offload_len > 0:
                        return offload_len + int(query_length), 0
                    raise
                if offload_len > 0:
                    return max(int(orig_kv_len), offload_len + int(query_length)), orig_kv_offset
                return orig_kv_len, orig_kv_offset

            fallback_len = (
                state.offload.seq_len(state.first_offload_slot_key)
                if (
                    layer_idx == 0
                    and state.offload is not None
                    and state.first_offload_slot_key is not None
                )
                else 0
            )
            try:
                orig_kv_len, orig_kv_offset = orig_get_mask_sizes(query_length, layer_idx)
            except ValueError:
                if fallback_len > 0:
                    return fallback_len + int(query_length), 0
                raise
            if (
                fallback_len > 0
                and int(orig_kv_len) == int(query_length)
                and int(orig_kv_offset) == 0
                and not _is_layer0_sliding()
            ):
                return fallback_len + int(query_length), 0
            return orig_kv_len, orig_kv_offset

        cache_obj.get_mask_sizes = _get_mask_sizes

    state.bound_cache_overrides[cache_id] = _BoundCacheOverride(
        cache_ref=_make_weak_ref(cache_obj),
        orig_attrs=orig_attrs,
    )


def _sync_offload_session(
    state: _OpenDBSAModelState,
    slot_key: int,
    hf_layer_idx: int,
    cache_obj: Any,
) -> bool:
    """Track whether ``cache_obj`` belongs to an ongoing session; returns ``True`` if stateful."""
    assert state.offload is not None
    state.offload_slot_by_hf_layer.setdefault(hf_layer_idx, slot_key)
    if state.first_offload_slot_key is None:
        state.first_offload_slot_key = slot_key

    prev_ref = state.offload_cache_refs.get(slot_key)
    prev_obj = _resolve_weak_ref(prev_ref)

    if cache_obj is None:
        state.offload.clear(slot_key)
        state.offload_cache_refs.pop(slot_key, None)
        if prev_obj is not None:
            still_used = any(
                _resolve_weak_ref(ref) is prev_obj
                for ref in state.offload_cache_refs.values()
            )
            if not still_used:
                state._restore_cache_override(id(prev_obj))
        return False

    if prev_obj is not cache_obj:
        state.offload.clear(slot_key)
        state.offload_cache_refs[slot_key] = _make_weak_ref(cache_obj)
        if prev_obj is not None:
            still_used = any(
                _resolve_weak_ref(ref) is prev_obj
                for ref in state.offload_cache_refs.values()
            )
            if not still_used:
                state._restore_cache_override(id(prev_obj))
    _bind_offload_cache_hooks(state, cache_obj)
    return True


def _make_structural_forward(
    model: Any,
    module: Any,
    name: str,
    fallback_layer_idx: int,
    state: _OpenDBSAModelState,
    *,
    return_tuple: bool,
) -> Any:
    """Create a model-agnostic forward replacement supporting GPU and CPU-offloaded Open-DBSA."""
    head_dim, num_heads, num_kv_heads = _resolve_attention_dims(module, name)
    has_fused_qkv = _direct_child(module, "qkv_proj") is not None
    out_proj = _direct_child(module, "o_proj") or _direct_child(module, "out_proj")
    o_in = _linear_in_features(out_proj) or (num_heads * head_dim)
    hf_layer_idx = _safe_hf_layer_idx(module, fallback_layer_idx)
    slot_key = id(module)
    sm_scale_attr = getattr(module, "scaling", None)
    sm_scale = (
        float(sm_scale_attr)
        if isinstance(sm_scale_attr, (int, float))
        else (1.0 / math.sqrt(head_dim))
    )

    def _forward(
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        past_key_value: Any = None,
        cache_position: torch.Tensor | None = None,
        cache: Any = None,
        **kwargs: Any,
    ) -> Any:
        import torch

        del kwargs
        # transformers 5.24 renamed the attention forward's ``past_key_values`` to ``cache``.
        if cache is None:
            cache = past_key_values if past_key_values is not None else past_key_value
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, head_dim)
        gate: torch.Tensor | None = None

        if has_fused_qkv:
            qkv = module.qkv_proj(hidden_states)
            q_end = num_heads * head_dim
            k_end = q_end + num_kv_heads * head_dim
            q_raw = qkv[..., :q_end].reshape(hidden_shape)
            k_raw = qkv[..., q_end:k_end].reshape(hidden_shape)
            v_raw = qkv[..., k_end:].reshape(hidden_shape)
        else:
            q_out = module.q_proj(hidden_states)
            if q_out.shape[-1] == 2 * o_in:
                q_split, gate_split = torch.chunk(
                    q_out.reshape(*input_shape, -1, head_dim * 2), 2, dim=-1
                )
                q_raw = q_split.reshape(hidden_shape)
                gate = gate_split.reshape(*input_shape, -1)
            else:
                q_raw = q_out.reshape(hidden_shape)
            k_raw = module.k_proj(hidden_states).reshape(hidden_shape)
            v_raw = module.v_proj(hidden_states).reshape(hidden_shape)

        q_norm = getattr(module, "q_norm", None)
        if q_norm is not None:
            q_raw = q_norm(q_raw)
        k_norm = getattr(module, "k_norm", None)
        if k_norm is not None:
            k_raw = k_norm(k_raw)

        q = q_raw.transpose(1, 2)
        k = k_raw.transpose(1, 2)
        v = v_raw.transpose(1, 2)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        is_final_chunk = bool(getattr(model, _FINAL_CHUNK_ATTR, True))
        cfg = state.config

        if state.offload is not None:
            stateful = _sync_offload_session(state, slot_key, hf_layer_idx, cache)
            try:
                n_kv = state.offload.append(slot_key, k, v)
                bsz = int(q.shape[0])
                q_len = int(q.shape[2])
                q_off = n_kv - q_len
                causal = q_len > 1
                is_tail_or_dec = (q_len == 1) or is_final_chunk

                if n_kv <= cfg.min_sparse_len or _has_masked_keys(
                    attention_mask,
                    bsz=bsz,
                    q_len=q_len,
                    kv_len=n_kv,
                    q_offset=q_off,
                    causal=causal,
                ):
                    if q_off == 0:
                        out = _dense_sdpa(
                            q,
                            k,
                            v,
                            causal=causal,
                            q_offset=0,
                            sm_scale=sm_scale,
                            attention_mask=attention_mask,
                        )
                    else:
                        k_all, v_all = state.offload.get_kv(slot_key)
                        non_blocking = q.device.type == "cuda"
                        k_dev = k_all.to(q.device, non_blocking=non_blocking)
                        v_dev = v_all.to(q.device, non_blocking=non_blocking)
                        out = _dense_sdpa(
                            q,
                            k_dev,
                            v_dev,
                            causal=causal,
                            q_offset=q_off,
                            sm_scale=sm_scale,
                            attention_mask=attention_mask,
                        )
                elif not is_tail_or_dec:
                    if q_off == 0:
                        out = open_dbsa_attention(
                            q,
                            k,
                            v,
                            block_m=cfg.block_m,
                            block_n=cfg.bulk_block_n,
                            top_k=cfg.bulk_top_k,
                            sink_blocks=cfg.bulk_sink_blocks,
                            local_blocks=cfg.bulk_local_blocks,
                            q_offset=0,
                            causal=causal,
                            sm_scale=sm_scale,
                            top_p=cfg.top_p,
                        )
                    else:
                        out = state.offload.attend(
                            slot_key,
                            q,
                            top_k_blocks=cfg.top_k_blocks,
                            sink_blocks=cfg.sink_blocks,
                            local_blocks=cfg.local_blocks,
                            q_offset=q_off,
                            causal=causal,
                            sm_scale=sm_scale,
                            top_p=cfg.top_p,
                        )
                elif cfg.tail_tokens > 0 and q_len > cfg.tail_tokens:
                    q_tail_start = q_len - cfg.tail_tokens
                    if q_off == 0:
                        out_pre = open_dbsa_attention(
                            q[:, :, :q_tail_start, :],
                            k[:, :, :q_tail_start, :],
                            v[:, :, :q_tail_start, :],
                            block_m=cfg.block_m,
                            block_n=cfg.bulk_block_n,
                            top_k=cfg.bulk_top_k,
                            sink_blocks=cfg.bulk_sink_blocks,
                            local_blocks=cfg.bulk_local_blocks,
                            q_offset=0,
                            causal=True,
                            sm_scale=sm_scale,
                            top_p=cfg.top_p,
                        )
                    else:
                        out_pre = state.offload.attend(
                            slot_key,
                            q[:, :, :q_tail_start, :],
                            top_k_blocks=cfg.top_k_blocks,
                            sink_blocks=cfg.sink_blocks,
                            local_blocks=cfg.local_blocks,
                            q_offset=q_off,
                            causal=True,
                            sm_scale=sm_scale,
                            top_p=cfg.top_p,
                        )
                    out_tail = state.offload.attend(
                        slot_key,
                        q[:, :, q_tail_start:, :],
                        top_k_blocks=cfg.top_k_blocks,
                        sink_blocks=cfg.sink_blocks,
                        local_blocks=cfg.local_blocks,
                        q_offset=q_off + q_tail_start,
                        causal=True,
                        sm_scale=sm_scale,
                        top_p=cfg.top_p,
                    )
                    out = torch.cat((out_pre, out_tail), dim=2)
                else:
                    out = state.offload.attend(
                        slot_key,
                        q,
                        top_k_blocks=cfg.top_k_blocks,
                        sink_blocks=cfg.sink_blocks,
                        local_blocks=cfg.local_blocks,
                        q_offset=q_off,
                        causal=causal,
                        sm_scale=sm_scale,
                        top_p=cfg.top_p,
                    )
            finally:
                if not stateful:
                    state.offload.clear(slot_key)
        else:
            if cache is not None and hasattr(cache, "update"):
                cache_kwargs: dict[str, Any] = {}
                if position_embeddings is not None:
                    cache_kwargs["cos"], cache_kwargs["sin"] = position_embeddings
                if cache_position is not None:
                    cache_kwargs["cache_position"] = cache_position
                k, v = cache.update(k, v, hf_layer_idx, cache_kwargs)

            out = _dispatch_open_dbsa_v3(
                state,
                slot_key,
                q,
                k,
                v,
                sm_scale=sm_scale,
                is_final_chunk=is_final_chunk,
                attention_mask=attention_mask,
                cache_obj=cache,
                hf_layer_idx=hf_layer_idx,
            )

        out = out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        if gate is not None:
            out = out * torch.sigmoid(gate)
        out = out_proj(out)
        return (out, None) if return_tuple else out

    return _forward


def _register_interface_entry(iface: Any, iface_cls: Any, key: str, value: Any) -> None:
    """Register ``key`` on a ``GeneralInterface`` globally (falling back to item assignment)."""
    register_fn = getattr(iface, "register", None)
    if not callable(register_fn) and iface_cls is not None:
        register_fn = getattr(iface_cls, "register", None)
    if callable(register_fn):
        register_fn(key, value)
    else:
        iface[key] = value


def _unregister_interface_entry(iface: Any, key: str) -> None:
    """Remove ``key`` from a ``GeneralInterface`` or plain dict without calling ``pop``/``del``."""
    local_map = getattr(iface, "_local_mapping", None)
    global_map = getattr(iface, "_global_mapping", None)
    if isinstance(local_map, dict) or isinstance(global_map, dict):
        if isinstance(local_map, dict):
            local_map.pop(key, None)
        if isinstance(global_map, dict):
            global_map.pop(key, None)
        return
    if isinstance(iface, dict):
        iface.pop(key, None)


def _register_hf_attention(
    model: Any, state: _OpenDBSAModelState
) -> tuple[str, bool, str | None] | None:
    """Register a model-bound Open-DBSA v3 callback in transformers' attention & mask registries."""
    try:
        from transformers import modeling_utils as _mu
    except ImportError:
        return None

    all_attn = getattr(_mu, "ALL_ATTENTION_FUNCTIONS", None)
    if all_attn is None:
        return None
    attn_iface_cls = getattr(_mu, "AttentionInterface", None)

    impl_name = f"actuator_open_dbsa_{id(state)}"

    def _hf_open_dbsa_forward(
        module: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scaling: float,
        dropout: float = 0.0,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        if id(module) not in state.patched_ids:
            is_causal_kw = kwargs.get("is_causal")
            is_causal = (
                getattr(module, "is_causal", True) if is_causal_kw is None else bool(is_causal_kw)
            )
            # When the mask interface elided the 4D causal mask on a chunked prefill (q_len > 1
            # and kv_len > q_len), HF's sdpa_attention_forward passes is_causal=True with a
            # top-left causal triangle instead of aligning to q_offset = kv_len - q_len.
            needs_offset_causal = (
                attention_mask is None
                and is_causal
                and query.shape[2] > 1
                and key.shape[2] > query.shape[2]
            )
            if not needs_offset_causal:
                force_sdpa_fallback = (
                    state.registered_mask_interface
                    or bool(state.patched_mask_hooks)
                    or (attention_mask is not None and getattr(attention_mask, "ndim", 0) == 4)
                )
                if force_sdpa_fallback:
                    fallback_name = "sdpa" if "sdpa" in all_attn else None
                else:
                    fallback_name = state.orig_fallback_impl
                if fallback_name and fallback_name != "eager" and fallback_name in all_attn:
                    return all_attn[fallback_name](
                        module,
                        query,
                        key,
                        value,
                        attention_mask,
                        scaling=scaling,
                        dropout=dropout,
                        **kwargs,
                    )
            out_fb = _dense_sdpa(
                query,
                key,
                value,
                causal=(is_causal and query.shape[2] > 1),
                q_offset=int(key.shape[2] - query.shape[2]),
                sm_scale=float(scaling),
                attention_mask=attention_mask,
            )
            return out_fb.transpose(1, 2).contiguous(), None

        del dropout, kwargs
        slot_key = id(module)
        hf_layer_idx = state.hf_layer_by_slot.get(slot_key)
        cache_obj = state.active_call_cache.get(slot_key)
        is_final_chunk = bool(getattr(model, _FINAL_CHUNK_ATTR, True))
        out = _dispatch_open_dbsa_v3(
            state,
            slot_key,
            query,
            key,
            value,
            sm_scale=float(scaling),
            is_final_chunk=is_final_chunk,
            attention_mask=attention_mask,
            cache_obj=cache_obj,
            hf_layer_idx=hf_layer_idx,
        )
        return out.transpose(1, 2).contiguous(), None

    _register_interface_entry(all_attn, attn_iface_cls, impl_name, _hf_open_dbsa_forward)

    mask_registered = False
    try:
        from transformers import masking_utils as _mku
    except ImportError:
        _mku = None

    if _mku is not None:
        all_mask = getattr(_mku, "ALL_MASK_ATTENTION_FUNCTIONS", None)
        mask_iface_cls = getattr(_mku, "AttentionMaskInterface", None)
        sdpa_mask_fn = getattr(_mku, "sdpa_mask", None)
        causal_mask_fn = getattr(_mku, "causal_mask_function", None)
        if all_mask is not None and callable(sdpa_mask_fn):

            def _open_dbsa_mask_interface(
                batch_size: int,
                q_length: int,
                kv_length: int,
                q_offset: int = 0,
                kv_offset: int = 0,
                mask_function: Any = None,
                attention_mask: Any = None,
                local_size: int | None = None,
                allow_is_causal_skip: bool = True,
                **kwargs: Any,
            ) -> Any:
                # Elide dense O(N^2) 4D causal mask materialization on unpadded full-attention
                # calls (including chunked prefill where q_offset > 0), falling back to sdpa_mask
                # only when actual padding, 4D masks, sliding windows, or custom masks are used.
                if (
                    allow_is_causal_skip
                    and local_size is None
                    and kv_offset == 0
                    and (mask_function is None or mask_function is causal_mask_fn)
                ):
                    if attention_mask is None:
                        if isinstance(q_offset, int) and kv_length <= q_offset + q_length:
                            return None
                    elif (
                        hasattr(attention_mask, "ndim")
                        and attention_mask.ndim == 2
                        and int(attention_mask.shape[-1]) == kv_length
                        and bool(attention_mask.bool().all())
                    ):
                        return None

                call_kwargs = dict(kwargs)
                if mask_function is not None:
                    call_kwargs["mask_function"] = mask_function
                return sdpa_mask_fn(
                    batch_size=batch_size,
                    q_length=q_length,
                    kv_length=kv_length,
                    q_offset=q_offset,
                    kv_offset=kv_offset,
                    attention_mask=attention_mask,
                    local_size=local_size,
                    allow_is_causal_skip=allow_is_causal_skip,
                    **call_kwargs,
                )

            _register_interface_entry(
                all_mask, mask_iface_cls, impl_name, _open_dbsa_mask_interface
            )
            mask_registered = True

    orig_fallback: str | None = None
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "_attn_implementation"):
        orig_fallback = getattr(cfg, "_attn_implementation", None)
    return impl_name, mask_registered, orig_fallback


def _unregister_hf_attention(impl_name: str, mask_registered: bool) -> None:
    try:
        from transformers import modeling_utils as _mu
    except ImportError:
        _mu = None
    if _mu is not None:
        all_attn = getattr(_mu, "ALL_ATTENTION_FUNCTIONS", None)
        if all_attn is not None:
            _unregister_interface_entry(all_attn, impl_name)
        attn_cls = getattr(_mu, "AttentionInterface", None)
        if attn_cls is not None:
            _unregister_interface_entry(attn_cls, impl_name)

    if mask_registered:
        try:
            from transformers import masking_utils as _mku
        except ImportError:
            _mku = None
        if _mku is not None:
            all_mask = getattr(_mku, "ALL_MASK_ATTENTION_FUNCTIONS", None)
            if all_mask is not None:
                _unregister_interface_entry(all_mask, impl_name)
            mask_cls = getattr(_mku, "AttentionMaskInterface", None)
            if mask_cls is not None:
                _unregister_interface_entry(mask_cls, impl_name)


def _make_update_causal_mask_wrapper(module: Any, orig_fn: Any) -> Any:
    """Wrap transformers 4.x ``_update_causal_mask`` to elide unpadded 4D causal masks."""
    try:
        sig = inspect.signature(orig_fn)
    except (TypeError, ValueError):
        sig = None

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        bound_args: dict[str, Any] = {}
        if sig is not None:
            try:
                bound = sig.bind_partial(*args, **kwargs)
                bound.apply_defaults()
                bound_args = dict(bound.arguments)
            except TypeError:
                bound_args = {}

        if bound_args:
            attention_mask = bound_args.get("attention_mask")
            input_tensor = bound_args.get("input_tensor")
            if input_tensor is None:
                input_tensor = bound_args.get("inputs_embeds")
            past_key_values = bound_args.get("past_key_values")
            if past_key_values is None:
                past_key_values = bound_args.get("past_key_value")
            output_attentions = bool(bound_args.get("output_attentions", False))
        else:
            attention_mask = kwargs.get("attention_mask", args[0] if len(args) > 0 else None)
            input_tensor = kwargs.get("input_tensor", args[1] if len(args) > 1 else None)
            past_key_values = kwargs.get("past_key_values", args[3] if len(args) > 3 else None)
            output_attentions = bool(
                kwargs.get("output_attentions", args[4] if len(args) > 4 else False)
            )

        mod_cfg = getattr(module, "config", None)
        if (
            output_attentions
            or getattr(mod_cfg, "is_causal", True) is False
            or getattr(mod_cfg, "use_sliding_window", False) is True
            or getattr(mod_cfg, "sliding_window", None) is not None
        ):
            return orig_fn(*args, **kwargs)

        if past_key_values is not None:
            if getattr(past_key_values, "is_compileable", False):
                return orig_fn(*args, **kwargs)
            if "static" in type(past_key_values).__name__.lower():
                return orig_fn(*args, **kwargs)

        if attention_mask is None:
            return None

        if (
            hasattr(attention_mask, "ndim")
            and attention_mask.ndim == 2
            and bool(attention_mask.bool().all())
        ):
            q_len = (
                int(input_tensor.shape[1])
                if input_tensor is not None
                and hasattr(input_tensor, "shape")
                and len(input_tensor.shape) >= 2
                else None
            )
            if (
                past_key_values is not None
                and hasattr(past_key_values, "get_seq_length")
                and q_len is not None
            ):
                past_len = int(past_key_values.get_seq_length())
                if int(attention_mask.shape[-1]) == past_len + q_len:
                    return None
            elif q_len is None or int(attention_mask.shape[-1]) == q_len:
                return None

        return orig_fn(*args, **kwargs)

    return _wrapped


def _make_passthrough_forward(
    orig_fn: Any,
    slot_key: int,
    state: _OpenDBSAModelState,
) -> Any:
    """Wrap an HF attention ``forward`` to record the active cache's identity per call (named
    ``cache`` from transformers 5.24, ``past_key_values`` or ``past_key_value`` before)."""
    cache_pos_idx: int | None = None
    try:
        params = list(inspect.signature(orig_fn).parameters.values())
        for idx, param in enumerate(params):
            if param.name in ("cache", "past_key_values", "past_key_value") and param.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                cache_pos_idx = idx
                break
    except (TypeError, ValueError):
        cache_pos_idx = None

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        cache_obj = kwargs.get("cache")
        if cache_obj is None:
            cache_obj = kwargs.get("past_key_values")
        if cache_obj is None:
            cache_obj = kwargs.get("past_key_value")
        if cache_obj is None and cache_pos_idx is not None and len(args) > cache_pos_idx:
            cache_obj = args[cache_pos_idx]
        prev_active = state.active_call_cache.get(slot_key)
        state.active_call_cache[slot_key] = cache_obj
        try:
            return orig_fn(*args, **kwargs)
        finally:
            if prev_active is None:
                state.active_call_cache.pop(slot_key, None)
            else:
                state.active_call_cache[slot_key] = prev_active

    return _wrapped


def _collect_attn_configs(model: Any, discovered: list[tuple[str, Any]]) -> list[Any]:
    seen: set[int] = set()
    configs: list[Any] = []
    candidates: list[Any] = [getattr(model, "config", None)]
    text_cfg = _text_config(model)
    if text_cfg is not None:
        candidates.append(text_cfg)
    for _, module in discovered:
        candidates.append(getattr(module, "config", None))
    for cfg in candidates:
        if cfg is not None and id(cfg) not in seen and hasattr(cfg, "_attn_implementation"):
            seen.add(id(cfg))
            configs.append(cfg)
    return configs


def enable_open_dbsa(
    model: Any, config: OpenDBSAConfig | None = None
) -> dict[str, Any]:
    """Enable Open-DBSA v3 on every discovered full-attention module in ``model``.

    Discovers full-attention modules structurally (separate ``q/k/v/o`` or fused ``qkv/o``,
    excluding linear-attention, recurrent/SSM, cross-attention, bidirectional, and
    sliding-window layers) without hardcoded model-family whitelists. Saves every original
    ``forward``, mask hook, and config setting so :func:`disable_open_dbsa` restores the exact
    untouched state.

    Calling ``enable_open_dbsa`` on a model that already has Open-DBSA enabled cleanly
    restores the original state before applying the new configuration.
    """
    if getattr(model, _STATE_ATTR, None) is not None:
        disable_open_dbsa(model)

    cfg = config if config is not None else OpenDBSAConfig()
    discovered, skipped = discover_full_attention_modules(model)
    if not discovered:
        return {
            "active": False,
            "modules": 0,
            "module_names": [],
            "skipped": skipped,
            "skipped_first_n_attn_layers": 0,
            "skipped_first_layer_names": [],
            "cpu_offload": cfg.cpu_offload,
            "offload_state": None,
            "why_not": "No full-attention modules were discovered on this model.",
        }

    n_skip_first = min(cfg.skip_first_n_attn_layers, len(discovered))
    skipped_first = discovered[:n_skip_first]
    to_patch = discovered[n_skip_first:]
    skipped_first_names = [name for name, _ in skipped_first]
    if n_skip_first > 0:
        skipped["skip_first_n_attn_layers"] = (
            skipped.get("skip_first_n_attn_layers", 0) + n_skip_first
        )

    if not to_patch:
        return {
            "active": False,
            "modules": 0,
            "module_names": [],
            "skipped": skipped,
            "skipped_first_n_attn_layers": n_skip_first,
            "skipped_first_layer_names": skipped_first_names,
            "cpu_offload": cfg.cpu_offload,
            "offload_state": None,
            "why_not": (
                f"All {len(discovered)} discovered full-attention modules were skipped by "
                f"skip_first_n_attn_layers={cfg.skip_first_n_attn_layers}."
            ),
        }

    offload_state = (
        OpenDBSAOffloadState(
            block_n=cfg.block_n,
            keep_index_on_gpu=(cfg.gpu_index_max_len > 0),
            gpu_index_max_len=cfg.gpu_index_max_len,
        )
        if cfg.cpu_offload
        else None
    )
    state = _OpenDBSAModelState(
        config=cfg,
        offload=offload_state,
        skipped_first_n_attn_layers=n_skip_first,
        skipped_first_layer_names=skipped_first_names,
    )
    setattr(model, _STATE_ATTR, state)

    try:
        attn_configs = _collect_attn_configs(model, discovered)
        if attn_configs:
            reg = _register_hf_attention(model, state)
            if reg is not None:
                impl_name, mask_reg, orig_fb = reg
                state.registered_impl_name = impl_name
                state.registered_mask_interface = mask_reg
                state.orig_fallback_impl = orig_fb
                for c_obj in attn_configs:
                    state.saved_attn_impls.append((c_obj, c_obj._attn_implementation))
                    c_obj._attn_implementation = impl_name

        # On transformers 4.x (no masking_utils) or any decoder defining _update_causal_mask,
        # wrap _update_causal_mask to elide dense O(N^2) 4D causal masks for unpadded inputs.
        for _, mod in model.named_modules():
            if callable(getattr(mod, "_update_causal_mask", None)):
                had_hook = "_update_causal_mask" in mod.__dict__
                saved_hook = mod.__dict__.get("_update_causal_mask")
                bound_hook = mod._update_causal_mask
                state.patched_mask_hooks.append(
                    _SavedAttr(
                        module=mod,
                        attr_name="_update_causal_mask",
                        had_instance_attr=had_hook,
                        saved_instance_attr=saved_hook,
                    )
                )
                mod._update_causal_mask = _make_update_causal_mask_wrapper(mod, bound_hook)

        use_hf_registry = (not cfg.cpu_offload) and (state.registered_impl_name is not None)
        patched_names: list[str] = []
        for idx, (name, module) in enumerate(to_patch, start=n_skip_first):
            had_attr = "forward" in module.__dict__
            saved_attr = module.__dict__.get("forward")
            bound_orig = module.forward
            slot_key = id(module)
            hf_layer_idx = _safe_hf_layer_idx(module, idx)

            state.patched.append(
                _SavedForward(
                    name=name,
                    module=module,
                    had_instance_attr=had_attr,
                    saved_instance_attr=saved_attr,
                )
            )
            state.patched_ids.add(slot_key)
            state.hf_layer_by_slot[slot_key] = hf_layer_idx
            state.offload_slot_by_hf_layer.setdefault(hf_layer_idx, slot_key)
            if state.first_offload_slot_key is None:
                state.first_offload_slot_key = slot_key

            if use_hf_registry and hasattr(getattr(module, "config", None), "_attn_implementation"):
                module.forward = _make_passthrough_forward(bound_orig, slot_key, state)
            else:
                ret_tuple = _expects_tuple_return(module, bound_orig)
                module.forward = _make_structural_forward(
                    model,
                    module,
                    name,
                    idx,
                    state,
                    return_tuple=ret_tuple,
                )
            patched_names.append(name)
    except Exception:
        disable_open_dbsa(model)
        raise

    return {
        "active": True,
        "modules": len(patched_names),
        "module_names": patched_names,
        "skipped": skipped,
        "skipped_first_n_attn_layers": n_skip_first,
        "skipped_first_layer_names": skipped_first_names,
        "cpu_offload": cfg.cpu_offload,
        "offload_state": state.offload,
        "why_not": None,
    }


def disable_open_dbsa(model: Any) -> dict[str, Any]:
    """Restore every attention module and config setting patched by :func:`enable_open_dbsa`."""
    state: _OpenDBSAModelState | None = getattr(model, _STATE_ATTR, None)
    if state is None:
        return {"active": False, "restored": 0, "module_names": []}

    restored_names: list[str] = []
    try:
        for entry in state.patched:
            if entry.had_instance_attr:
                entry.module.forward = entry.saved_instance_attr
            else:
                entry.module.__dict__.pop("forward", None)
            restored_names.append(entry.name)

        for attr_entry in state.patched_mask_hooks:
            if attr_entry.had_instance_attr:
                setattr(attr_entry.module, attr_entry.attr_name, attr_entry.saved_instance_attr)
            else:
                attr_entry.module.__dict__.pop(attr_entry.attr_name, None)

        for c_obj, orig_impl in state.saved_attn_impls:
            c_obj._attn_implementation = orig_impl

        if state.registered_impl_name is not None:
            _unregister_hf_attention(state.registered_impl_name, state.registered_mask_interface)
    finally:
        state.clear_caches()
        if hasattr(model, _STATE_ATTR):
            delattr(model, _STATE_ATTR)

    return {
        "active": False,
        "restored": len(restored_names),
        "module_names": restored_names,
    }


def reset_open_dbsa_cache(model: Any) -> None:
    """Clear per-layer int8 routing caches and any offloaded KV state on ``model``."""
    state: _OpenDBSAModelState | None = getattr(model, _STATE_ATTR, None)
    if state is not None:
        state.clear_caches()

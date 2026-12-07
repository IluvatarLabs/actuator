"""Unit tests for the exact memory-bounded Qwen4 QSA fastpath."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from actuator.adapters.trl.fastpath.qwen4_qsa import (
    _default_apply_rotary_pos_emb,
    chunked_qsa_indexer_forward,
    patch_qwen4_qsa_fastpath,
    qsa_sparse_attention,
    unpatch_qwen4_qsa_fastpath,
)

# ---------------------------------------------------------------------------
# Reference HF Qwen4 QSA Indexer & Attention (Dense Materialized Ground Truth)
# ---------------------------------------------------------------------------


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        return (x_f * torch.rsqrt(var + self.eps)).to(orig_dtype) * self.weight


def _ref_prepare_compression_groups(
    states: torch.Tensor,
    attention_mask: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, seq_length, dim = states.shape
    device = states.device

    candidate_length = attention_mask.shape[-1] - 1 if attention_mask.ndim == 1 else seq_length
    num_candidates = (candidate_length + group_size - 1) // group_size

    counts = torch.atleast_2d(attention_mask[..., -(seq_length + 1) :])
    past_groups = counts[:, :1] // group_size
    new_groups = counts[:, -1:] // group_size - past_groups

    window = states.new_zeros(batch_size, (num_candidates + 1) * group_size, dim)
    slots = (counts[:, 1:] - 1 - past_groups * group_size).clamp_min(0).long()
    valid = counts.diff(dim=1) > 0

    window.scatter_add_(
        1,
        slots[..., None].expand_as(states),
        states.masked_fill(~valid[..., None], 0),
    )

    groups = window.unflatten(1, (-1, group_size))
    batch_indices = torch.arange(batch_size, device=device)
    tail = groups[batch_indices, new_groups.squeeze(1)]
    return groups[:, :-1], tail


def _ref_select_compression_indices(
    scores: torch.Tensor,
    attention_mask: torch.Tensor,
    budget: int,
    group_size: int,
    include_tail: bool = True,
) -> torch.Tensor:
    attention_mask = torch.atleast_2d(attention_mask)
    counts = attention_mask[:, -(scores.shape[-2] + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)

    sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
    first_group = sequence_starts // group_size
    complete_groups = query_counts // group_size

    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < first_group) | (candidates >= complete_groups)
    scores = scores.masked_fill(invalid, float("-inf"))

    group_budget = budget // group_size
    k = min(group_budget, scores.shape[-1])
    top_scores, groups = scores.topk(k, dim=-1)
    groups = groups.masked_fill(top_scores == float("-inf"), -1)

    offsets = torch.arange(group_size, device=scores.device)
    indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)

    if include_tail:
        tail = complete_groups * group_size + offsets[:-1]
        indices = torch.cat((indices, tail.masked_fill(tail >= query_counts, -1)), dim=-1)

    return (
        torch.searchsorted(attention_mask, indices.flatten(1), right=True, out_int32=True)
        .reshape_as(indices)
        - 1
        + attention_mask[0, 0]
    )


def _make_varlen_compression_mask(
    seq_len: int,
    cu_seq_lens_q: list[int],
    group_size: int,
    device: torch.device,
) -> torch.Tensor:
    cu = torch.tensor(cu_seq_lens_q, dtype=torch.long, device=device)
    lengths = cu.diff()
    offsets = F.pad((lengths // group_size + 1).cumsum(0), (1, 0)) * group_size - cu
    positions = torch.arange(seq_len, device=device)
    sequence_ids = torch.searchsorted(cu[1:], positions, right=True)
    counts = positions + offsets[sequence_ids] + 1
    capacity = (cu.numel() - 2) * group_size
    return torch.cat((torch.arange(-capacity, 1, device=device), counts))


def _make_padded_compression_mask(
    binary_mask: list[list[int]],
    device: torch.device,
) -> torch.Tensor:
    m = torch.tensor(binary_mask, dtype=torch.long, device=device)
    return F.pad(m.cumsum(dim=-1), (1, 0), value=0)


def _make_rope_cos_sin(
    batch_size: int,
    seq_len: int,
    rope_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rope_dim, 2, device=device).float() / rope_dim))
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(0).expand(batch_size, -1, -1).to(dtype).contiguous()
    sin = emb.sin().unsqueeze(0).expand(batch_size, -1, -1).to(dtype).contiguous()
    return cos, sin


class _RefQSAIndexer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        index_n_heads: int = 4,
        index_kv_heads: int = 1,
        index_head_dim: int = 16,
        token_budget: int = 12,
        compress_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.index_n_heads = index_n_heads
        self.index_kv_heads = index_kv_heads
        self.index_head_dim = index_head_dim
        self.token_budget = token_budget
        self.compress_ratio = compress_ratio
        self.index_qk_proj = nn.Linear(
            hidden_size, (index_n_heads + index_kv_heads) * index_head_dim, bias=False
        )
        self.q_layernorm = _RMSNorm(index_head_dim)
        self.k_layernorm = _RMSNorm(index_head_dim)
        self.fallback_calls = 0

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        cache: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        if cache is not None:
            self.fallback_calls += 1
            return torch.full(
                (hidden_states.shape[0], hidden_states.shape[1], self.token_budget + self.compress_ratio - 1),
                -1,
                dtype=torch.int32,
                device=hidden_states.device,
            )

        batch_size, seq_length, _ = hidden_states.shape
        hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
        group_size = self.compress_ratio

        cos, sin = position_embeddings
        qk = self.index_qk_proj(hidden_states)
        q, k = torch.split(
            qk,
            [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim],
            dim=-1,
        )
        q = self.q_layernorm(q.reshape(*hidden_shape))
        q = _default_apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
        k = k.reshape(*hidden_shape).squeeze(2)

        rope_dim = cos.shape[-1]
        states = torch.cat(
            (k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1
        )
        groups, _ = _ref_prepare_compression_groups(states, attention_mask, group_size=group_size)
        keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)
        k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
        k = _default_apply_rotary_pos_emb(
            k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
        ).squeeze(2)

        scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))
        scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
        return _ref_select_compression_indices(
            scores, attention_mask, self.token_budget, group_size=group_size
        )


def _dense_masked_eager_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    topk_indices: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Reference dense [B, 1, T_q, T_kv] boolean-masked eager attention with all-masked guard."""
    batch_size, n_q_heads, t_q, _ = query.shape
    _, n_kv_heads, t_kv, _ = key.shape
    gqa_group = n_q_heads // n_kv_heads
    acc_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32

    if gqa_group > 1:
        key = key[:, :, None, :, :].expand(batch_size, n_kv_heads, gqa_group, t_kv, -1)
        key = key.reshape(batch_size, n_q_heads, t_kv, -1)
        value = value[:, :, None, :, :].expand(batch_size, n_kv_heads, gqa_group, t_kv, -1)
        value = value.reshape(batch_size, n_q_heads, t_kv, -1)

    valid = (topk_indices >= 0) & (topk_indices < t_kv)
    safe_idx = topk_indices.clamp(0, max(t_kv - 1, 0)).long()
    counts = torch.zeros((batch_size, t_q, t_kv), dtype=torch.int32, device=query.device)
    if t_kv > 0 and topk_indices.shape[-1] > 0:
        counts.scatter_add_(-1, safe_idx, valid.int())
    mask = counts.ne(0).unsqueeze(1)  # [B, 1, T_q, T_kv]

    scores = torch.matmul(query.to(acc_dtype), key.to(acc_dtype).transpose(-1, -2)) * scaling
    row_has_valid = mask.any(dim=-1, keepdim=True)
    masked_scores = scores.masked_fill(~mask, float("-inf"))
    safe_scores = torch.where(row_has_valid, masked_scores, torch.zeros_like(masked_scores))
    probs = torch.softmax(safe_scores, dim=-1) * row_has_valid.to(acc_dtype)
    return torch.matmul(probs.to(value.dtype), value)


class _RefQSAAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int = 64,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        head_dim: int = 16,
        index_n_heads: int = 4,
        index_head_dim: int = 16,
        token_budget: int = 12,
        compress_ratio: int = 4,
        attention_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.num_key_value_groups = num_attention_heads // num_key_value_heads
        self.scaling = head_dim**-0.5
        self.attention_dropout = attention_dropout
        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim * 2, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)
        self.q_norm = _RMSNorm(head_dim)
        self.k_norm = _RMSNorm(head_dim)
        self.indexer = _RefQSAIndexer(
            hidden_size=hidden_size,
            index_n_heads=index_n_heads,
            index_kv_heads=1,
            index_head_dim=index_head_dim,
            token_budget=token_budget,
            compress_ratio=compress_ratio,
        )
        self.orig_calls = 0

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        cache: Any = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.orig_calls += 1
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)
        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = _default_apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if attention_mask is None:
            attention_mask = (
                torch.arange(hidden_states.shape[1] + 1, device=hidden_states.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(hidden_states.shape[0], -1)
                .contiguous()
            )
        topk_indices = self.indexer(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )

        attn_output = _dense_masked_eager_attention(
            query_states, key_states, value_states, topk_indices, self.scaling
        )
        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        attn_output = self.o_proj(attn_output)
        attn_weights = torch.zeros(1, device=hidden_states.device) if kwargs.get("output_attentions") else None
        return attn_output, attn_weights


# ---------------------------------------------------------------------------
# Component A Tests: Chunked Exact QSA Indexer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len,q_chunk", [(37, 7), (25, 1), (16, 16), (19, 100)])
def test_chunked_qsa_indexer_bit_exact_standard(seq_len: int, q_chunk: int) -> None:
    torch.manual_seed(17)
    indexer = _RefQSAIndexer(
        hidden_size=48, index_n_heads=4, index_head_dim=16, token_budget=12, compress_ratio=4
    )
    for p in indexer.parameters():
        p.requires_grad_(False)

    hidden = torch.randn(2, seq_len, 48, requires_grad=True)
    # Partial RoPE (rope_dim=8 < index_head_dim=16) exercises rope/nope concatenation too.
    cos, sin = _make_rope_cos_sin(2, seq_len, rope_dim=8, device=hidden.device, dtype=hidden.dtype)
    mask = torch.arange(seq_len + 1, dtype=torch.long).unsqueeze(0).expand(2, -1).contiguous()

    expected = indexer(hidden, (cos, sin), mask)
    actual = chunked_qsa_indexer_forward(indexer, hidden, (cos, sin), mask, q_chunk=q_chunk)

    assert actual.dtype == torch.int32
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


def test_chunked_qsa_indexer_bit_exact_padded_and_packed() -> None:
    torch.manual_seed(29)
    indexer = _RefQSAIndexer(
        hidden_size=32, index_n_heads=4, index_head_dim=16, token_budget=12, compress_ratio=4
    )

    # 1) Padded batch with left-padding, internal padding, and right-padding.
    pad_rows = [
        [0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ]
    seq_len = len(pad_rows[0])
    hidden = torch.randn(2, seq_len, 32)
    cos, sin = _make_rope_cos_sin(2, seq_len, rope_dim=16, device=hidden.device, dtype=hidden.dtype)
    pad_mask = _make_padded_compression_mask(pad_rows, device=hidden.device)

    ref_pad = indexer(hidden, (cos, sin), pad_mask)
    for q_chunk in (1, 5, 13, 64):
        got_pad = chunked_qsa_indexer_forward(indexer, hidden, (cos, sin), pad_mask, q_chunk=q_chunk)
        assert torch.equal(got_pad, ref_pad)
    # Leading padded positions in row 0 must have all -1 indices.
    assert (ref_pad[0, :3] == -1).all()

    # 2) Packed multi-sequence 1D cumulative mask crossing chunk boundaries.
    cu_seq_lens = [0, 7, 16, 29, 31]
    packed_len = cu_seq_lens[-1]
    hidden_p = torch.randn(1, packed_len, 32)
    cos_p, sin_p = _make_rope_cos_sin(
        1, packed_len, rope_dim=8, device=hidden_p.device, dtype=hidden_p.dtype
    )
    packed_mask = _make_varlen_compression_mask(
        packed_len, cu_seq_lens, group_size=4, device=hidden_p.device
    )

    ref_packed = indexer(hidden_p, (cos_p, sin_p), packed_mask)
    for q_chunk in (1, 3, 6, 17, 64):
        got_packed = chunked_qsa_indexer_forward(
            indexer, hidden_p, (cos_p, sin_p), packed_mask, q_chunk=q_chunk
        )
        assert torch.equal(got_packed, ref_packed)

    # Verify strict packed isolation: tokens in sequence 1 (indices 7..15) never attend to seq 0 (< 7).
    seq1_idx = ref_packed[0, 7:16]
    valid_seq1 = seq1_idx[seq1_idx >= 0]
    assert valid_seq1.numel() > 0
    assert (valid_seq1 >= 7).all() and (valid_seq1 < 16).all()


@pytest.mark.parametrize("seq_len", [1, 2, 3])
def test_chunked_qsa_indexer_tiny_below_group_size(seq_len: int) -> None:
    torch.manual_seed(41)
    indexer = _RefQSAIndexer(
        hidden_size=24, index_n_heads=2, index_head_dim=8, token_budget=8, compress_ratio=4
    )
    hidden = torch.randn(2, seq_len, 24)
    cos, sin = _make_rope_cos_sin(2, seq_len, rope_dim=8, device=hidden.device, dtype=hidden.dtype)
    mask = torch.arange(seq_len + 1, dtype=torch.long).unsqueeze(0).expand(2, -1).contiguous()

    expected = indexer(hidden, (cos, sin), mask)
    actual = chunked_qsa_indexer_forward(indexer, hidden, (cos, sin), mask, q_chunk=2)
    assert torch.equal(actual, expected)
    # Token 0 attends only to token 0 (placed in the unfinished tail slot).
    assert set(actual[0, 0].tolist()) == {-1, 0}


def test_chunked_qsa_indexer_cache_fallback_and_frozen_no_grad() -> None:
    torch.manual_seed(53)
    indexer = _RefQSAIndexer(
        hidden_size=24, index_n_heads=2, index_head_dim=8, token_budget=8, compress_ratio=4
    )
    for p in indexer.parameters():
        p.requires_grad_(False)

    grad_seen: list[bool] = []
    indexer.index_qk_proj.register_forward_pre_hook(
        lambda _m, _inp: grad_seen.append(torch.is_grad_enabled())
    )

    hidden = torch.randn(1, 10, 24, requires_grad=True)
    cos, sin = _make_rope_cos_sin(1, 10, rope_dim=8, device=hidden.device, dtype=hidden.dtype)
    mask = torch.arange(11, dtype=torch.long).unsqueeze(0)

    out = chunked_qsa_indexer_forward(
        indexer, hidden, (cos, sin), mask, q_chunk=4, original_forward=indexer.forward
    )
    assert out.dtype == torch.int32
    assert grad_seen == [False]

    # Even with unfrozen indexer parameters, non-differentiable int32 index selection stays no_grad.
    for p in indexer.parameters():
        p.requires_grad_(True)
    grad_seen.clear()
    out_unfrozen = chunked_qsa_indexer_forward(
        indexer, hidden, (cos, sin), mask, q_chunk=4, original_forward=indexer.forward
    )
    assert torch.equal(out_unfrozen, out)
    assert grad_seen == [False]

    # Passing a non-None cache must delegate directly to original_forward.
    sentinel_cache = object()
    cached_out = chunked_qsa_indexer_forward(
        indexer,
        hidden,
        (cos, sin),
        mask,
        cache=sentinel_cache,
        q_chunk=4,
        original_forward=indexer.forward,
    )
    assert indexer.fallback_calls == 1
    assert (cached_out == -1).all()


# ---------------------------------------------------------------------------
# Component B Tests: Exact Indexed Sparse Attention (Forward + Backward)
# ---------------------------------------------------------------------------


def _make_distinct_sparse_indices(
    batch_size: int,
    t_q: int,
    t_kv: int,
    k_sel: int,
    *,
    all_masked_rows: tuple[tuple[int, int], ...] = (),
    seed: int = 123,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    idx = torch.full((batch_size, t_q, k_sel), -1, dtype=torch.int32)
    masked_set = set(all_masked_rows)
    for b in range(batch_size):
        for t in range(t_q):
            if (b, t) in masked_set:
                continue
            max_avail = min(t_kv, max(1, (t + 1) if t < t_kv else t_kv))
            n_pick = min(max_avail, max(1, int(torch.randint(1, min(k_sel, max_avail) + 1, (1,), generator=gen).item())))
            perm = torch.randperm(max_avail, generator=gen)[:n_pick].to(torch.int32)
            # Scatter picked indices into non-contiguous slots to exercise mixed -1 patterns.
            slot_perm = torch.randperm(k_sel, generator=gen)[:n_pick]
            idx[b, t, slot_perm] = perm
    return idx.to(device=device)


@pytest.mark.parametrize(
    "n_q_heads,n_kv_heads,head_dim,k_sel",
    [
        (16, 2, 64, 131),
        (16, 2, 128, 73),
        (4, 4, 64, 19),
        (4, 1, 256, 37),
    ],
)
def test_qsa_sparse_attention_fwd_bwd_exact_cpu(
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    k_sel: int,
) -> None:
    torch.manual_seed(77)
    batch_size, t_q, t_kv = 2, 19, 150
    scale = head_dim**-0.5

    q_base = torch.randn(batch_size, n_q_heads, t_q, head_dim, dtype=torch.float32)
    k_base = torch.randn(batch_size, n_kv_heads, t_kv, head_dim, dtype=torch.float32)
    v_base = torch.randn(batch_size, n_kv_heads, t_kv, head_dim, dtype=torch.float32)
    grad_out = torch.randn_like(q_base)

    # Include all-masked rows (batch 0 row 0, batch 1 row 5) AND active-row >= t_kv and < -1
    # sentinels sharing a tile with valid indices!
    topk = _make_distinct_sparse_indices(
        batch_size,
        t_q,
        t_kv,
        k_sel,
        all_masked_rows=((0, 0), (1, 5)),
        seed=91 + head_dim,
    )
    topk[0, 0, 3] = t_kv + 5  # Out-of-bounds sentinel on all-masked row.
    # Place >= t_kv and < -1 sentinels on an active row alongside valid indices in tile 0.
    active_invalid = (topk[0, 7] < 0).nonzero(as_tuple=False).flatten()
    if active_invalid.numel() >= 2:
        topk[0, 7, active_invalid[0]] = t_kv + 11
        topk[0, 7, active_invalid[1]] = -5
    else:
        topk[0, 7, 0] = t_kv + 11
        topk[0, 7, 1] = -5
        topk[0, 7, 2] = t_kv - 1

    q_ref = q_base.clone().requires_grad_(True)
    k_ref = k_base.clone().requires_grad_(True)
    v_ref = v_base.clone().requires_grad_(True)
    out_ref = _dense_masked_eager_attention(q_ref, k_ref, v_ref, topk, scale)
    out_ref.backward(grad_out)

    q_got = q_base.clone().requires_grad_(True)
    k_got = k_base.clone().requires_grad_(True)
    v_got = v_base.clone().requires_grad_(True)
    out_got = qsa_sparse_attention(q_got, k_got, v_got, topk, scaling=scale, q_chunk_fallback=7)
    out_got.backward(grad_out)

    assert (out_got - out_ref).abs().max().item() < 1e-5
    assert (q_got.grad - q_ref.grad).abs().max().item() < 1e-5
    assert (k_got.grad - k_ref.grad).abs().max().item() < 1e-5
    assert (v_got.grad - v_ref.grad).abs().max().item() < 1e-5

    # All-masked rows must produce exact 0.0 output and exact 0.0 dQ with zero NaN/Inf.
    for b_idx, t_idx in ((0, 0), (1, 5)):
        assert torch.equal(out_got[b_idx, :, t_idx, :], torch.zeros(n_q_heads, head_dim))
        assert torch.equal(q_got.grad[b_idx, :, t_idx, :], torch.zeros(n_q_heads, head_dim))
    for tensor in (out_got, q_got.grad, k_got.grad, v_got.grad):
        assert torch.isfinite(tensor).all()


def test_qsa_sparse_attention_all_masked_batch_and_dropout_guard() -> None:
    torch.manual_seed(103)
    q = torch.randn(2, 8, 5, 64, requires_grad=True)
    k = torch.randn(2, 2, 12, 64, requires_grad=True)
    v = torch.randn(2, 2, 12, 64, requires_grad=True)
    all_neg = torch.full((2, 5, 17), -1, dtype=torch.int32)

    out = qsa_sparse_attention(q, k, v, all_neg)
    out.backward(torch.randn_like(out))
    assert torch.equal(out, torch.zeros_like(out))
    assert torch.equal(q.grad, torch.zeros_like(q))
    assert torch.equal(k.grad, torch.zeros_like(k))
    assert torch.equal(v.grad, torch.zeros_like(v))

    # Empty K=0 edge case (including FP16 large values that would overflow sum() * 0.0 -> NaN).
    q2 = torch.randn(1, 4, 3, 64, requires_grad=True)
    k2 = torch.randn(1, 2, 6, 64, requires_grad=True)
    v2 = torch.randn(1, 2, 6, 64, requires_grad=True)
    empty_idx = torch.empty((1, 3, 0), dtype=torch.int32)
    out2 = qsa_sparse_attention(q2, k2, v2, empty_idx)
    out2.backward(torch.ones_like(out2))
    assert torch.equal(out2, torch.zeros_like(out2))
    assert torch.equal(q2.grad, torch.zeros_like(q2))

    q_fp16 = torch.full((1, 4, 8, 64), 100.0, dtype=torch.float16, requires_grad=True)
    k_fp16 = torch.full((1, 2, 8, 64), 100.0, dtype=torch.float16, requires_grad=True)
    v_fp16 = torch.full((1, 2, 8, 64), 100.0, dtype=torch.float16, requires_grad=True)
    out_fp16 = qsa_sparse_attention(q_fp16, k_fp16, v_fp16, torch.empty((1, 8, 0), dtype=torch.int32))
    out_fp16.backward(torch.ones_like(out_fp16))
    for tensor in (out_fp16, q_fp16.grad, k_fp16.grad, v_fp16.grad):
        assert torch.isfinite(tensor).all()
        assert torch.equal(tensor, torch.zeros_like(tensor))

    # Non-zero dropout is explicitly rejected rather than silently ignored.
    with pytest.raises(NotImplementedError, match="dropout_p"):
        qsa_sparse_attention(q.detach(), k.detach(), v.detach(), all_neg, dropout_p=0.1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel check")
@pytest.mark.parametrize(
    "head_dim,dtype,rtol,atol",
    [
        (64, torch.float32, 0.0, 1e-5),
        (128, torch.float32, 0.0, 1e-5),
        (256, torch.float32, 0.0, 1e-5),
        (256, torch.bfloat16, 2e-2, 2e-2),
        (256, torch.float16, 5e-3, 5e-3),
    ],
)
def test_qsa_sparse_attention_triton_cuda_fwd_bwd(
    head_dim: int,
    dtype: torch.dtype,
    rtol: float,
    atol: float,
) -> None:
    torch.manual_seed(149)
    device = torch.device("cuda")
    batch_size, n_q_heads, n_kv_heads, t_q, t_kv, k_sel = 2, 16, 2, 23, 192, 131
    scale = head_dim**-0.5

    q_base = torch.randn(batch_size, n_q_heads, t_q, head_dim, device=device, dtype=dtype)
    k_base = torch.randn(batch_size, n_kv_heads, t_kv, head_dim, device=device, dtype=dtype)
    v_base = torch.randn(batch_size, n_kv_heads, t_kv, head_dim, device=device, dtype=dtype)
    grad_out = torch.randn_like(q_base)

    topk = _make_distinct_sparse_indices(
        batch_size,
        t_q,
        t_kv,
        k_sel,
        all_masked_rows=((0, 0), (1, 11)),
        seed=211 + head_dim,
        device=device,
    )
    topk[0, 0, 5] = t_kv + 9
    # Active-row >= t_kv and < -1 sentinels sharing tile 0 with valid indices!
    active_row = 15
    tile0_valid = ((topk[0, active_row, :16] >= 0) & (topk[0, active_row, :16] < t_kv)).any()
    if not tile0_valid:
        topk[0, active_row, 0] = t_kv - 1
    tile0_empty = (topk[0, active_row, :16] < 0).nonzero(as_tuple=False).flatten()
    assert tile0_empty.numel() >= 2
    topk[0, active_row, tile0_empty[0]] = t_kv + 13
    topk[0, active_row, tile0_empty[1]] = -7

    # Compute dense reference in float64 so cuBLAS TensorFloat-32 never skews FP32 checks.
    q_ref = q_base.double().clone().requires_grad_(True)
    k_ref = k_base.double().clone().requires_grad_(True)
    v_ref = v_base.double().clone().requires_grad_(True)
    out_ref = _dense_masked_eager_attention(q_ref, k_ref, v_ref, topk, scale)
    out_ref.backward(grad_out.double())

    q_got = q_base.clone().requires_grad_(True)
    k_got = k_base.clone().requires_grad_(True)
    v_got = v_base.clone().requires_grad_(True)
    out_got = qsa_sparse_attention(q_got, k_got, v_got, topk, scaling=scale)
    out_got.backward(grad_out)

    torch.testing.assert_close(out_got.double(), out_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(q_got.grad.double(), q_ref.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(k_got.grad.double(), k_ref.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(v_got.grad.double(), v_ref.grad, rtol=rtol, atol=atol)

    for b_idx, t_idx in ((0, 0), (1, 11)):
        assert torch.equal(
            out_got[b_idx, :, t_idx, :],
            torch.zeros(n_q_heads, head_dim, device=device, dtype=dtype),
        )
        assert torch.equal(
            q_got.grad[b_idx, :, t_idx, :],
            torch.zeros(n_q_heads, head_dim, device=device, dtype=dtype),
        )
    for tensor in (out_got, q_got.grad, k_got.grad, v_got.grad):
        assert torch.isfinite(tensor).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel check")
def test_qsa_sparse_attention_triton_cuda_edge_layouts_and_guards() -> None:
    torch.manual_seed(271)
    device = torch.device("cuda")
    batch_size, n_q_heads, n_kv_heads, t_q, t_kv, head_dim, k_sel = 2, 16, 2, 17, 96, 128, 73
    scale = head_dim**-0.5

    # 1) Non-contiguous (B, T, H, D).transpose(1, 2) layout + int64 topk_indices.
    q_raw = torch.randn(batch_size, t_q, n_q_heads, head_dim, device=device, dtype=torch.float32)
    k_raw = torch.randn(batch_size, t_kv, n_kv_heads, head_dim, device=device, dtype=torch.float32)
    v_raw = torch.randn(batch_size, t_kv, n_kv_heads, head_dim, device=device, dtype=torch.float32)
    grad_out = torch.randn(batch_size, n_q_heads, t_q, head_dim, device=device, dtype=torch.float32)

    topk_i64 = _make_distinct_sparse_indices(
        batch_size, t_q, t_kv, k_sel, all_masked_rows=((0, 2),), seed=313, device=device
    ).to(torch.int64)
    # Mix >= t_kv and < -1 sentinels onto an active row in the first tile alongside a valid entry.
    if not ((topk_i64[1, 10, :16] >= 0) & (topk_i64[1, 10, :16] < t_kv)).any():
        topk_i64[1, 10, 0] = t_kv - 1
    active_slots = (topk_i64[1, 10, :16] < 0).nonzero(as_tuple=False).flatten()
    assert active_slots.numel() >= 2
    topk_i64[1, 10, active_slots[0]] = t_kv + 3
    topk_i64[1, 10, active_slots[1]] = -9

    q_ref = q_raw.transpose(1, 2).double().clone().detach().requires_grad_(True)
    k_ref = k_raw.transpose(1, 2).double().clone().detach().requires_grad_(True)
    v_ref = v_raw.transpose(1, 2).double().clone().detach().requires_grad_(True)
    out_ref = _dense_masked_eager_attention(q_ref, k_ref, v_ref, topk_i64, scale)
    out_ref.backward(grad_out.double())

    q_tr = q_raw.clone().detach().requires_grad_(True)
    k_tr = k_raw.clone().detach().requires_grad_(True)
    v_tr = v_raw.clone().detach().requires_grad_(True)
    out_tr = qsa_sparse_attention(
        q_tr.transpose(1, 2), k_tr.transpose(1, 2), v_tr.transpose(1, 2), topk_i64, scaling=scale
    )
    out_tr.backward(grad_out)

    torch.testing.assert_close(out_tr.double(), out_ref, rtol=0.0, atol=1e-5)
    torch.testing.assert_close(q_tr.grad.transpose(1, 2).double(), q_ref.grad, rtol=0.0, atol=1e-5)
    torch.testing.assert_close(k_tr.grad.transpose(1, 2).double(), k_ref.grad, rtol=0.0, atol=1e-5)
    torch.testing.assert_close(v_tr.grad.transpose(1, 2).double(), v_ref.grad, rtol=0.0, atol=1e-5)

    # 2) Empty K=0 on CUDA (Triton BF16/FP16 path + fallback FP16 large-value zero-NaN guard).
    for n_q_e, n_kv_e, dtype, fill_val in (
        (16, 2, torch.bfloat16, 1.0),
        (16, 2, torch.float16, 100.0),
        (64, 1, torch.float16, 100.0),
    ):
        qe = torch.full((1, n_q_e, 8, 256), fill_val, device=device, dtype=dtype, requires_grad=True)
        ke = torch.full((1, n_kv_e, 16, 256), fill_val, device=device, dtype=dtype, requires_grad=True)
        ve = torch.full((1, n_kv_e, 16, 256), fill_val, device=device, dtype=dtype, requires_grad=True)
        empty_idx = torch.empty((1, 8, 0), device=device, dtype=torch.int32)
        oe = qsa_sparse_attention(qe, ke, ve, empty_idx)
        oe.backward(torch.ones_like(oe))
        for tensor in (oe, qe.grad, ke.grad, ve.grad):
            assert torch.isfinite(tensor).all()
            assert torch.equal(tensor, torch.zeros_like(tensor))

    # 3) High-GQA bounded-tile Triton path (G=32, D=256, BF16 -> block_k=16, num_stages=1)
    #    and over-cap fallback (G=64, D=256 -> PyTorch chunked gather).
    for gqa_g, dtype, rtol, atol in (
        (32, torch.bfloat16, 3e-2, 3e-2),
        (64, torch.float16, 2e-2, 2e-2),
    ):
        qh = torch.randn(1, gqa_g, 5, 256, device=device, dtype=dtype, requires_grad=True)
        kh = torch.randn(1, 1, 32, 256, device=device, dtype=dtype, requires_grad=True)
        vh = torch.randn(1, 1, 32, 256, device=device, dtype=dtype, requires_grad=True)
        idx_h = _make_distinct_sparse_indices(1, 5, 32, 19, seed=409 + gqa_g, device=device)
        oh = qsa_sparse_attention(qh, kh, vh, idx_h)
        gh = torch.randn_like(oh)
        oh.backward(gh)
        qr_h = qh.detach().double().requires_grad_(True)
        kr_h = kh.detach().double().requires_grad_(True)
        vr_h = vh.detach().double().requires_grad_(True)
        or_h = _dense_masked_eager_attention(qr_h, kr_h, vr_h, idx_h, 256**-0.5)
        or_h.backward(gh.double())
        torch.testing.assert_close(oh.double(), or_h, rtol=rtol, atol=atol)
        torch.testing.assert_close(qh.grad.double(), qr_h.grad, rtol=rtol, atol=atol)
        torch.testing.assert_close(kh.grad.double(), kr_h.grad, rtol=rtol, atol=atol)
        torch.testing.assert_close(vh.grad.double(), vr_h.grad, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# Component C Tests: Structural Patcher, PEFT LoRA Grad Flow & Unpatch
# ---------------------------------------------------------------------------


class _LoRALinearWrapper(nn.Module):
    """Minimal PEFT-style LoRA linear wrapper exposing base_layer + lora_A + lora_B."""

    def __init__(self, base_layer: nn.Linear, r: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Linear(base_layer.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base_layer.out_features, bias=False)
        nn.init.normal_(self.lora_A.weight, std=0.05)
        nn.init.normal_(self.lora_B.weight, std=0.05)
        self.scaling = alpha / float(r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self.lora_B(self.lora_A(x)) * self.scaling


def _wrap_proj_with_lora(attn: _RefQSAAttention) -> None:
    for p in attn.parameters():
        p.requires_grad_(False)
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        base_lin = getattr(attn, name)
        setattr(attn, name, _LoRALinearWrapper(base_lin, r=4, alpha=8.0))


@pytest.mark.parametrize("patch_before_lora", [True, False])
def test_patch_qwen4_qsa_fastpath_lora_grad_flow_and_unpatch(patch_before_lora: bool) -> None:
    torch.manual_seed(307)
    ref_model = nn.Sequential(_RefQSAAttention(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16))
    fast_model = nn.Sequential(_RefQSAAttention(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16))
    fast_model.load_state_dict(ref_model.state_dict())

    if patch_before_lora:
        report = patch_qwen4_qsa_fastpath(fast_model, q_chunk=5)
        assert report == {"active": True, "modules": 1, "why_not": None, "q_chunk": 5}

    torch.manual_seed(401)
    _wrap_proj_with_lora(ref_model[0])
    torch.manual_seed(401)
    _wrap_proj_with_lora(fast_model[0])

    if not patch_before_lora:
        report = patch_qwen4_qsa_fastpath(fast_model, q_chunk=5)
        assert report == {"active": True, "modules": 1, "why_not": None, "q_chunk": 5}

    # Verify idempotent re-patch updates q_chunk without clobbering original forward.
    report_again = patch_qwen4_qsa_fastpath(fast_model, q_chunk=6)
    assert report_again == {"active": True, "modules": 1, "why_not": None, "q_chunk": 6}

    hidden_ref = torch.randn(2, 17, 64, requires_grad=True)
    hidden_fast = hidden_ref.detach().clone().requires_grad_(True)
    cos, sin = _make_rope_cos_sin(2, 17, rope_dim=8, device=hidden_ref.device, dtype=hidden_ref.dtype)
    mask = torch.arange(18, dtype=torch.long).unsqueeze(0).expand(2, -1).contiguous()

    out_ref, w_ref = ref_model[0](hidden_ref, (cos, sin), attention_mask=mask)
    out_fast, w_fast = fast_model[0](hidden_fast, (cos, sin), attention_mask=mask)
    assert w_ref is None and w_fast is None
    assert fast_model[0].orig_calls == 0
    assert (out_fast - out_ref).abs().max().item() < 1e-5

    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_fast.backward(grad_out)

    assert (hidden_fast.grad - hidden_ref.grad).abs().max().item() < 1e-5

    # Every LoRA A and B weight on q/k/v/o_proj must receive matching non-zero gradients,
    # while all base weights and indexer weights stay frozen with grad=None.
    lora_checked = 0
    for (name, p_ref), (_, p_fast) in zip(
        ref_model.named_parameters(), fast_model.named_parameters(), strict=True
    ):
        if "lora_" in name:
            assert p_fast.requires_grad
            assert p_fast.grad is not None
            assert torch.isfinite(p_fast.grad).all()
            assert p_fast.grad.abs().max().item() > 0.0
            assert (p_fast.grad - p_ref.grad).abs().max().item() < 1e-5
            lora_checked += 1
        else:
            assert not p_fast.requires_grad
            assert p_fast.grad is None
    assert lora_checked == 8

    # Fallback triggers when cache is provided, output_attentions=True, or dropout > 0 during training.
    _, _ = fast_model[0](hidden_fast.detach(), (cos, sin), attention_mask=mask, cache=object())
    assert fast_model[0].orig_calls == 1
    _, attn_w = fast_model[0](
        hidden_fast.detach(), (cos, sin), attention_mask=mask, output_attentions=True
    )
    assert attn_w is not None
    assert fast_model[0].orig_calls == 2
    fast_model[0].attention_dropout = 0.1
    fast_model[0].train()
    _, _ = fast_model[0](hidden_fast.detach(), (cos, sin), attention_mask=mask)
    assert fast_model[0].orig_calls == 3

    # Unpatch cleanly restores original class forward on both attention and indexer.
    restored = unpatch_qwen4_qsa_fastpath(fast_model)
    assert restored == {"restored": 1, "restored_indexers": 1}
    assert "forward" not in fast_model[0].__dict__
    assert "forward" not in fast_model[0].indexer.__dict__

    fast_model[0].attention_dropout = 0.0
    _, _ = fast_model[0](hidden_fast.detach(), (cos, sin), attention_mask=mask)
    assert fast_model[0].orig_calls == 4


def test_patch_qwen4_qsa_fastpath_real_peft_lora_and_disable_adapter() -> None:
    peft = pytest.importorskip("peft")

    torch.manual_seed(509)
    base = _RefQSAAttention(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    report = patch_qwen4_qsa_fastpath(base, q_chunk=5)
    assert report["active"] is True and report["modules"] == 1

    lora_cfg = peft.LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    peft_mod = peft.get_peft_model(base, lora_cfg)
    with torch.no_grad():
        for name, param in peft_mod.named_parameters():
            if "lora_B" in name:
                param.fill_(0.05)

    hidden = torch.randn(1, 17, 64, requires_grad=True)
    cos, sin = _make_rope_cos_sin(1, 17, rope_dim=8, device=hidden.device, dtype=hidden.dtype)
    mask = torch.arange(18, dtype=torch.long).unsqueeze(0)

    out_lora, _ = peft_mod(hidden, (cos, sin), attention_mask=mask)
    out_lora.sum().backward()

    lora_grad_count = 0
    for name, param in peft_mod.named_parameters():
        if "lora_" in name:
            assert param.requires_grad and param.grad is not None
            assert torch.isfinite(param.grad).all()
            assert param.grad.abs().max().item() > 0.0
            lora_grad_count += 1
        else:
            assert not param.requires_grad and param.grad is None
    assert lora_grad_count == 8

    with torch.no_grad(), peft_mod.disable_adapter():
        out_base, _ = peft_mod(hidden.detach(), (cos, sin), attention_mask=mask)
    assert not torch.allclose(out_lora.detach(), out_base)


def test_patch_qwen4_qsa_fastpath_gradient_checkpointing_non_reentrant() -> None:
    torch.manual_seed(613)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_attn = _RefQSAAttention(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16
    ).to(device=device, dtype=torch.float64)
    unckpt_attn = _RefQSAAttention(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16
    ).to(device=device, dtype=torch.float32)
    ckpt_attn = _RefQSAAttention(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16
    ).to(device=device, dtype=torch.float32)
    fp32_state = {k: v.float() for k, v in ref_attn.state_dict().items()}
    unckpt_attn.load_state_dict(fp32_state)
    ckpt_attn.load_state_dict(fp32_state)

    assert patch_qwen4_qsa_fastpath(unckpt_attn, q_chunk=5)["active"] is True
    report = patch_qwen4_qsa_fastpath(ckpt_attn, q_chunk=5)
    assert report["active"] is True and report["modules"] == 1

    hidden_base = torch.randn(2, 19, 64, device=device, dtype=torch.float32)
    hidden_ref = hidden_base.double().clone().requires_grad_(True)
    hidden_unckpt = hidden_base.clone().requires_grad_(True)
    hidden_ckpt = hidden_base.clone().requires_grad_(True)
    cos, sin = _make_rope_cos_sin(2, 19, rope_dim=8, device=device, dtype=torch.float32)
    mask = torch.arange(20, device=device, dtype=torch.long).unsqueeze(0).expand(2, -1).contiguous()

    out_ref, _ = ref_attn(hidden_ref, (cos.double(), sin.double()), attention_mask=mask)
    out_unckpt, _ = unckpt_attn(hidden_unckpt, (cos, sin), attention_mask=mask)

    def _run_layer(h: torch.Tensor) -> torch.Tensor:
        out, _ = ckpt_attn(h, (cos, sin), attention_mask=mask)
        return out

    out_ckpt = torch.utils.checkpoint.checkpoint(_run_layer, hidden_ckpt, use_reentrant=False)
    grad_out = torch.randn_like(out_ckpt)
    out_ref.backward(grad_out.double())
    out_unckpt.backward(grad_out)
    out_ckpt.backward(grad_out)

    # Checkpointed vs uncheckpointed fastpath must agree tightly, and match float64 dense reference.
    torch.testing.assert_close(out_ckpt, out_unckpt, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hidden_ckpt.grad, hidden_unckpt.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_ckpt.double(), out_ref, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(hidden_ckpt.grad.double(), hidden_ref.grad, rtol=1e-3, atol=1e-3)
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        w_unckpt = getattr(unckpt_attn, name).weight.grad
        w_ckpt = getattr(ckpt_attn, name).weight.grad
        assert w_ckpt is not None and torch.isfinite(w_ckpt).all()
        torch.testing.assert_close(w_ckpt, w_unckpt, rtol=1e-5, atol=1e-5)


def test_patch_qwen4_qsa_fastpath_no_qsa_modules_and_lazy_import_purity() -> None:
    plain_model = nn.Sequential(nn.Linear(16, 16), nn.ReLU())
    report = patch_qwen4_qsa_fastpath(plain_model)
    assert report["active"] is False
    assert report["modules"] == 0
    assert isinstance(report["why_not"], str) and report["why_not"]

    # Importing actuator and actuator.adapters.trl.fastpath must keep torch unloaded.
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys, actuator, actuator.adapters.trl.fastpath; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'patch_qwen4_qsa_fastpath' in actuator.adapters.trl.fastpath.__all__"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_lever4_trainer_cli_fast_qsa_flags() -> None:
    trainer_mod = pytest.importorskip("experiments.context_rl.train_lever4_rlvr_qwen4")
    parse_args = trainer_mod.parse_args
    cfg_default = parse_args(["--train-jsonl", "pilot.jsonl", "--output-dir", "out"])
    assert cfg_default.fast_qsa is True
    assert cfg_default.qsa_indexer_chunk_size == 1024

    cfg_custom = parse_args(
        [
            "--train-jsonl",
            "pilot.jsonl",
            "--output-dir",
            "out",
            "--no-fast-qsa",
            "--qsa-indexer-chunk-size",
            "256",
        ]
    )
    assert cfg_custom.fast_qsa is False
    assert cfg_custom.qsa_indexer_chunk_size == 256


def test_fastpath_install_fast_qsa_active_inactive_and_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from actuator.adapters.trl import appliance, fastpath

    monkeypatch.setattr(appliance, "launch_engine", lambda: None)

    def _make_trainer(model: nn.Module) -> Any:
        return SimpleNamespace(
            model=model,
            args=SimpleNamespace(
                per_device_train_batch_size=1,
                use_liger_kernel=False,
                liger_kernel_config=None,
                bf16=False,
                fp16=False,
            ),
            data_collator=SimpleNamespace(padding_free=False),
        )

    def _make_recipe(engine_args: dict[str, Any]) -> Any:
        return SimpleNamespace(
            engine_args=engine_args,
            model_args={},
            model="local/mock-model",
            transform=SimpleNamespace(kind="sft"),
        )

    # 1. Default enabled on a QSA model patches the QSA attention module and reports active=True.
    qsa_model = nn.Sequential(
        _RefQSAAttention(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    )
    trainer_qsa = _make_trainer(qsa_model)
    reports_qsa = fastpath.install(trainer_qsa, _make_recipe({}))
    assert reports_qsa["fast_qsa"] == {
        "active": True,
        "modules": 1,
        "why_not": None,
        "q_chunk": 1024,
    }
    assert "forward" in qsa_model[0].__dict__
    assert trainer_qsa.actuator_fast_path["fast_qsa"]["active"] is True

    # 2. Explicit opt-out via engine_args.fast_qsa: false leaves QSA model untouched.
    qsa_model_off = nn.Sequential(
        _RefQSAAttention(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    )
    trainer_off = _make_trainer(qsa_model_off)
    reports_off = fastpath.install(trainer_off, _make_recipe({"fast_qsa": False}))
    assert reports_off["fast_qsa"]["active"] is False
    assert reports_off["fast_qsa"]["modules"] == 0
    assert "engine_args.fast_qsa: false" in reports_off["fast_qsa"]["why_not"]
    assert "forward" not in qsa_model_off[0].__dict__

    # 3. Default enabled on a plain non-QSA model gracefully reports active=False without raising.
    plain_model = nn.Sequential(nn.Linear(16, 16), nn.ReLU())
    trainer_plain = _make_trainer(plain_model)
    reports_plain = fastpath.install(trainer_plain, _make_recipe({}))
    assert reports_plain["fast_qsa"]["active"] is False
    assert reports_plain["fast_qsa"]["modules"] == 0
    assert isinstance(reports_plain["fast_qsa"]["why_not"], str)
    assert "QSA" in reports_plain["fast_qsa"]["why_not"]


"""Functional tests for clean-room Open-DBSA v3 sparse attention.

Verifies per-token-head int8 key quantization round-trip accuracy, Peak-Aligned int8
Lightning Max-Pool needle retrieval under adversarial GQA head-norm imbalance, 3-stage
Open-DBSA attention with non-power-of-2 head dims (D=96), CPU KV offload parity, and
model-agnostic structural discovery & clean restore on hybrid and Hugging Face models.
"""

from __future__ import annotations

import math
from typing import ClassVar

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F
from torch import nn

from actuator.adapters.trl.fastpath.sparse_attn import (
    OPEN_DBSA_PRESETS,
    OpenDBSAConfig,
    OpenDBSAOffloadState,
    disable_open_dbsa,
    enable_open_dbsa,
    lightning_maxpool_attention,
    open_dbsa_attention,
    quantize_keys_int8,
    reset_open_dbsa_cache,
)


def _offset_causal_sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, q_offset: int
) -> torch.Tensor:
    n_q = q.shape[2]
    n_kv = k.shape[2]
    q_pos = (q_offset + torch.arange(n_q, device=q.device)).view(1, 1, n_q, 1)
    kv_pos = torch.arange(n_kv, device=q.device).view(1, 1, 1, n_kv)
    mask = kv_pos <= q_pos
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, is_causal=False, enable_gqa=(q.shape[1] != k.shape[1])
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_quantize_keys_int8_roundtrip_accuracy(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    # Non-power-of-2 head dim (D=96, Phi-3.5) with an outlier channel and an all-zero row.
    k = torch.randn(2, 4, 128, 96, dtype=dtype)
    k[:, :, :, 7] *= 12.0
    k[0, 1, 13, :] = 0.0

    k_int8, scale = quantize_keys_int8(k)
    assert k_int8.dtype == torch.int8
    assert k_int8.shape == k.shape
    assert scale.shape == (2, 4, 128, 1)
    assert torch.isfinite(scale).all()

    deq = k_int8.float() * scale.float()
    assert torch.isfinite(deq).all()
    assert torch.equal(deq[0, 1, 13], torch.zeros(96))

    # Quantization error is bounded by half an LSB (0.5 * scale) per element.
    abs_err = (deq - k.float()).abs()
    assert float((abs_err / scale.float()).max().item()) <= 0.5005

    # Cosine similarity stays high across all non-zero tokens even with a 12x outlier channel.
    k_flat = k.float().reshape(-1, 96)
    deq_flat = deq.reshape(-1, 96)
    nonzero = k_flat.norm(dim=-1) > 0
    cos = F.cosine_similarity(k_flat[nonzero], deq_flat[nonzero], dim=-1)
    assert float(cos.min().item()) > 0.9995
    assert float(cos.mean().item()) > 0.9998


def test_lightning_maxpool_peak_aligned_needle_retrieval() -> None:
    """Verify Peak-Aligned Lightning Max-Pool retrieves a remote planted needle on CPU
    even when a sibling GQA head has much higher raw logits on 6 distractor blocks."""
    torch.manual_seed(42)
    bsz, h_q, h_kv, n_kv, n_q, d = 1, 4, 2, 512, 1, 96
    needle_pos = 180  # Block 22 for block_n=8, outside sink (0..1) and local (60..63).

    k = torch.randn(bsz, h_kv, n_kv, d) * 0.2
    v = torch.randn(bsz, h_kv, n_kv, d) * 0.05
    q = torch.randn(bsz, h_q, n_q, d) * 0.2

    # Plant a sharp remote needle on KV head 0 at needle_pos with a distinctive value marker.
    needle_dir = F.normalize(torch.randn(d), dim=0)
    needle_val = torch.zeros(d)
    needle_val[0] = 10.0
    needle_val[1] = -7.0
    k[0, 0, needle_pos] = needle_dir * 11.0
    v[0, 0, needle_pos] = needle_val

    # Sibling head 0 (same KV group 0) has strictly higher raw logits (>18 vs needle's ~12.3)
    # on 6 distinct distractor blocks so unaligned GQA pooling would fill all top_k_blocks=4
    # slots with distractors and drop the needle block.
    distractor_dir = F.normalize(torch.randn(d), dim=0)
    distractor_dir = F.normalize(distractor_dir - (distractor_dir @ needle_dir) * needle_dir, dim=0)
    for idx, pos in enumerate((64, 96, 128, 240, 288, 336)):
        k[0, 0, pos] = distractor_dir * (14.0 - 0.8 * idx)
    q[0, 0, :] = distractor_dir * 20.0

    # Retrieval head 1 (same KV group 0) has lower norm targeting the planted needle.
    q[0, 1, :] = needle_dir * 11.0

    q_offset = n_kv - n_q
    dense = _offset_causal_sdpa(q, k, v, q_offset=q_offset)
    sparse = lightning_maxpool_attention(
        q,
        k,
        v,
        block_n=8,
        top_k_blocks=4,
        sink_blocks=2,
        local_blocks=4,
        q_offset=q_offset,
        causal=True,
    )

    assert sparse.shape == dense.shape
    assert torch.isfinite(sparse).all()
    # Retrieval head 1 must recover the planted needle closely matching dense SDPA (~[10, -7]).
    assert abs(float(dense[0, 1, 0, 0].item()) - 10.0) < 0.05
    head_err = (sparse[0, 1] - dense[0, 1]).abs().max().item()
    assert head_err < 0.02, f"needle retrieval head diverged from dense SDPA: {head_err}"

    # Verify the dense shortcut (n_blk <= total_sel) honors q_offset causal masking on multi-token q.
    q_multi = torch.randn(bsz, h_q, 6, d) * 0.2
    dense_multi = _offset_causal_sdpa(q_multi, k, v, q_offset=n_kv - 6)
    dense_shortcut = lightning_maxpool_attention(
        q_multi,
        k,
        v,
        block_n=8,
        top_k_blocks=64,
        sink_blocks=2,
        local_blocks=4,
        q_offset=n_kv - 6,
        causal=True,
    )
    torch.testing.assert_close(dense_shortcut, dense_multi, rtol=1e-5, atol=1e-5)


def test_open_dbsa_attention_matches_dense_and_handles_non_pow2_head_dim() -> None:
    torch.manual_seed(7)
    # Non-contiguous transpose layout + non-power-of-2 head_dim=96 + GQA + non-zero q_offset.
    q = torch.randn(1, 32, 4, 96).transpose(1, 2)
    k = torch.randn(1, 160, 2, 96).transpose(1, 2)
    v = torch.randn(1, 160, 2, 96).transpose(1, 2)
    q_offset = 160 - 32

    dense = _offset_causal_sdpa(q, k, v, q_offset=q_offset)
    full_dbsa = open_dbsa_attention(
        q, k, v, block_m=16, block_n=32, top_k=16, sink_blocks=1, local_blocks=2, q_offset=q_offset
    )
    torch.testing.assert_close(full_dbsa, dense, rtol=1e-5, atol=1e-5)

    sparse_dbsa = open_dbsa_attention(
        q, k, v, block_m=16, block_n=16, top_k=2, sink_blocks=1, local_blocks=1, q_offset=q_offset
    )
    assert sparse_dbsa.shape == q.shape
    assert torch.isfinite(sparse_dbsa).all()


def test_offload_state_chunked_append_and_attend() -> None:
    torch.manual_seed(11)
    k_full = torch.randn(1, 2, 256, 48)
    v_full = torch.randn(1, 2, 256, 48)
    q_tail = torch.randn(1, 4, 8, 48)

    offload = OpenDBSAOffloadState(
        block_n=8, keep_index_on_gpu=True, gpu_index_max_len=128, pin_memory=True
    )
    for start in range(0, 256, 64):
        total = offload.append(0, k_full[:, :, start : start + 64, :], v_full[:, :, start : start + 64, :])
        assert total == start + 64
    assert offload.seq_len(0) == 256

    q_offset = 256 - 8
    out_offload = offload.attend(
        0, q_tail, top_k_blocks=6, sink_blocks=2, local_blocks=4, q_offset=q_offset, causal=True
    )
    out_direct = lightning_maxpool_attention(
        q_tail,
        k_full,
        v_full,
        block_n=8,
        top_k_blocks=6,
        sink_blocks=2,
        local_blocks=4,
        q_offset=q_offset,
        causal=True,
    )
    torch.testing.assert_close(out_offload, out_direct, rtol=1e-5, atol=1e-5)

    offload.clear()
    assert offload.seq_len(0) == 0


class _MockLinearLayer(nn.Module):
    """Minimal GDN-like linear-attention layer that must be skipped by structural discovery."""

    def __init__(self, d_model: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = "linear_attention"
        self.in_proj_qkvz = nn.Linear(d_model, d_model, bias=False)
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.in_proj_qkvz(x)
        y = self.conv1d(y.transpose(1, 2)).transpose(1, 2)
        return self.out_proj(y)


class _MockFullSeparateAttn(nn.Module):
    """Separate-QKV full-attention module with QK-norm and optional output-gated Q."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        layer_idx: int,
        *,
        gated: bool = False,
        is_sliding: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.scaling = 1.0 / math.sqrt(self.head_dim)
        self.is_sliding = is_sliding
        q_out = d_model * (2 if gated else 1)
        self.q_proj = nn.Linear(d_model, q_out, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self._gated = gated

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = x.shape
        if self._gated:
            q_split, gate = torch.chunk(
                self.q_proj(x).reshape(bsz, seq, self.num_heads, self.head_dim * 2), 2, dim=-1
            )
            gate = gate.reshape(bsz, seq, -1)
        else:
            q_split = self.q_proj(x).reshape(bsz, seq, self.num_heads, self.head_dim)
            gate = None
        q = self.q_norm(q_split).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).reshape(bsz, seq, self.num_key_value_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).reshape(bsz, seq, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=self.scaling, enable_gqa=(self.num_heads != self.num_key_value_heads)
        )
        out = out.transpose(1, 2).reshape(bsz, seq, -1)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        return self.o_proj(out)


class _MockFusedQKVAttn(nn.Module):
    """Fused-QKV full-attention module (Phi-3.5 style with non-power-of-2 head_dim=24)."""

    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.scaling = 1.0 / math.sqrt(self.head_dim)
        qkv_dim = (num_heads + 2 * num_kv_heads) * self.head_dim
        self.qkv_proj = nn.Linear(d_model, qkv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = x.shape
        qkv = self.qkv_proj(x)
        q_end = self.num_heads * self.head_dim
        k_end = q_end + self.num_key_value_heads * self.head_dim
        q = qkv[..., :q_end].reshape(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = qkv[..., q_end:k_end].reshape(bsz, seq, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = qkv[..., k_end:].reshape(bsz, seq, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=self.scaling, enable_gqa=(self.num_heads != self.num_key_value_heads)
        )
        return self.o_proj(out.transpose(1, 2).reshape(bsz, seq, -1))


class _MockHybridModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        d_model = 96  # 4 heads x head_dim=24 (non-power-of-2)
        self.layers = nn.ModuleList(
            [
                _MockLinearLayer(d_model, layer_idx=0),
                _MockFullSeparateAttn(d_model, 4, 2, layer_idx=1, gated=True),
                _MockLinearLayer(d_model, layer_idx=2),
                _MockFusedQKVAttn(d_model, 4, 2, layer_idx=3),
                _MockFullSeparateAttn(d_model, 4, 2, layer_idx=4, is_sliding=True),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = x + layer(x)
        return x


@pytest.mark.parametrize("cpu_offload", [False, True])
def test_enable_and_disable_open_dbsa_on_mock_hybrid_model(cpu_offload: bool) -> None:
    torch.manual_seed(3)
    model = _MockHybridModel()
    model.eval()
    x = torch.randn(1, 64, 96)

    orig_forwards = [layer.forward for layer in model.layers]
    with torch.no_grad():
        baseline = model(x)

    # Set top_k large enough to select all blocks -> exact dense equivalence through sparse path.
    cfg_exact = OpenDBSAConfig(
        block_m=16,
        block_n=8,
        top_k_blocks=16,
        bulk_block_n=16,
        bulk_top_k=16,
        sink_blocks=1,
        local_blocks=2,
        tail_tokens=16,
        cpu_offload=cpu_offload,
        min_sparse_len=16,
    )
    report = enable_open_dbsa(model, cfg_exact)
    assert report["active"] is True
    assert report["modules"] == 2
    assert report["module_names"] == ["layers.1", "layers.3"]
    assert report["skipped"] == {"sliding_attention": 1}
    assert (report["offload_state"] is not None) is cpu_offload

    # Linear and sliding layers must remain untouched; full-attention layers must be patched.
    assert "forward" not in model.layers[0].__dict__
    assert "forward" in model.layers[1].__dict__
    assert "forward" not in model.layers[2].__dict__
    assert "forward" in model.layers[3].__dict__
    assert "forward" not in model.layers[4].__dict__

    with torch.no_grad():
        out_exact = model(x)
    torch.testing.assert_close(out_exact, baseline, rtol=1e-5, atol=1e-5)

    # Re-enabling with tight sparsity cleanly re-patches without stacking wrappers.
    cfg_sparse = OpenDBSAConfig(
        block_m=16,
        block_n=8,
        top_k_blocks=2,
        bulk_block_n=16,
        bulk_top_k=1,
        sink_blocks=1,
        local_blocks=1,
        tail_tokens=16,
        cpu_offload=cpu_offload,
        min_sparse_len=16,
    )
    report_sparse = enable_open_dbsa(model, cfg_sparse)
    assert report_sparse["modules"] == 2
    with torch.no_grad():
        out_sparse = model(x)
    assert out_sparse.shape == baseline.shape
    assert torch.isfinite(out_sparse).all()
    reset_open_dbsa_cache(model)

    # Disabling must restore every patched forward cleanly and match baseline bit-for-bit.
    dis = disable_open_dbsa(model)
    assert dis["active"] is False
    assert dis["restored"] == 2
    for idx, layer in enumerate(model.layers):
        assert "forward" not in layer.__dict__
        assert layer.forward == orig_forwards[idx]

    with torch.no_grad():
        restored_out = model(x)
    assert torch.equal(restored_out, baseline)


def test_enable_and_disable_open_dbsa_on_hf_qwen2_model() -> None:
    transformers = pytest.importorskip("transformers")
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    torch.manual_seed(5)
    hf_cfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = transformers.Qwen2ForCausalLM(hf_cfg)
    model.eval()
    orig_impl = model.config._attn_implementation
    registry_before = set(ALL_ATTENTION_FUNCTIONS.keys())

    ids = torch.randint(0, 64, (1, 48))
    with torch.no_grad():
        baseline_logits = model(input_ids=ids, use_cache=False).logits

    cfg = OpenDBSAConfig(
        block_m=16,
        block_n=8,
        top_k_blocks=16,
        bulk_block_n=16,
        bulk_top_k=16,
        sink_blocks=1,
        local_blocks=2,
        tail_tokens=16,
        min_sparse_len=16,
    )
    report = enable_open_dbsa(model, cfg)
    assert report["active"] is True
    assert report["modules"] == 2
    assert model.config._attn_implementation != orig_impl

    with torch.no_grad():
        dbsa_logits = model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(dbsa_logits, baseline_logits, rtol=1e-4, atol=1e-4)

    dis = disable_open_dbsa(model)
    assert dis["restored"] == 2
    assert model.config._attn_implementation == orig_impl
    assert set(ALL_ATTENTION_FUNCTIONS.keys()) == registry_before
    for layer in model.model.layers:
        assert "forward" not in layer.self_attn.__dict__


def test_hf_qwen2_cpu_offload_chunked_prefill_and_decode_matches_dense() -> None:
    """Verify cpu_offload=True preserves cross-chunk attention, advances Cache.get_seq_length(),
    elides 4D causal masks on unpadded chunks, and restores Cache hooks on disable."""
    transformers = pytest.importorskip("transformers")
    from transformers.masking_utils import create_causal_mask

    torch.manual_seed(17)
    hf_cfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = transformers.Qwen2ForCausalLM(hf_cfg).eval()
    ids = torch.randint(0, 64, (1, 51))

    with torch.no_grad():
        dense_logits = model(input_ids=ids, use_cache=False).logits

    cfg = OpenDBSAConfig(
        block_m=16,
        block_n=8,
        top_k_blocks=16,
        bulk_block_n=16,
        bulk_top_k=16,
        sink_blocks=1,
        local_blocks=2,
        tail_tokens=8,
        cpu_offload=True,
        min_sparse_len=16,
    )
    report = enable_open_dbsa(model, cfg)
    assert report["active"] is True
    assert report["cpu_offload"] is True

    with torch.no_grad():
        model._dbsa_is_final_chunk = False
        o1 = model(input_ids=ids[:, :24], use_cache=True)
        cache = o1.past_key_values
        assert cache is not None
        assert cache.get_seq_length() == 24

        # Unpadded chunk-2 mask must be elided (None), while padded 2D mask materializes 4D.
        embeds2 = model.model.embed_tokens(ids[:, 24:48])
        pos2 = torch.arange(24, 48).unsqueeze(0)
        assert (
            create_causal_mask(
                config=model.config,
                inputs_embeds=embeds2,
                attention_mask=None,
                past_key_values=cache,
                position_ids=pos2,
            )
            is None
        )
        assert (
            create_causal_mask(
                config=model.config,
                inputs_embeds=embeds2,
                attention_mask=torch.ones((1, 48), dtype=torch.long),
                past_key_values=cache,
                position_ids=pos2,
            )
            is None
        )
        pad_mask = torch.ones((1, 48), dtype=torch.long)
        pad_mask[0, :4] = 0
        m_pad = create_causal_mask(
            config=model.config,
            inputs_embeds=embeds2,
            attention_mask=pad_mask,
            past_key_values=cache,
            position_ids=pos2,
        )
        assert m_pad is not None and m_pad.ndim == 4

        model._dbsa_is_final_chunk = True
        o2 = model(input_ids=ids[:, 24:48], past_key_values=cache, use_cache=True)
        assert cache.get_seq_length() == 48

        decode_outs = [o1.logits, o2.logits]
        for pos in range(48, 51):
            step_out = model(
                input_ids=ids[:, pos : pos + 1], past_key_values=cache, use_cache=True
            )
            assert cache.get_seq_length() == pos + 1
            decode_outs.append(step_out.logits)

    chunked_logits = torch.cat(decode_outs, dim=1)
    torch.testing.assert_close(chunked_logits, dense_logits, rtol=1e-4, atol=1e-4)

    disable_open_dbsa(model)
    assert "get_seq_length" not in cache.__dict__
    assert "get_mask_sizes" not in cache.__dict__


def test_disable_open_dbsa_respects_general_interface_pop_prohibition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify registration uses global .register() and disable never calls .pop()/__delitem__()
    on GeneralInterface objects (transformers >= 4.53 / 5.x), while always cleaning up state."""
    transformers = pytest.importorskip("transformers")
    import transformers.masking_utils as mku
    import transformers.modeling_utils as mu

    from actuator.adapters.trl.fastpath import sparse_attn as sa

    class _StrictGeneralInterface:
        _global_mapping: ClassVar[dict[str, object]] = {}

        def __init__(self, initial: dict[str, object]) -> None:
            type(self)._global_mapping = dict(initial)
            self._local_mapping: dict[str, object] = {}

        @classmethod
        def register(cls, key: str, value: object) -> None:
            cls._global_mapping[key] = value

        def __contains__(self, key: object) -> bool:
            return key in self._local_mapping or key in self._global_mapping

        def __getitem__(self, key: str) -> object:
            if key in self._local_mapping:
                return self._local_mapping[key]
            return self._global_mapping[key]

        def __setitem__(self, key: str, value: object) -> None:
            self._local_mapping[key] = value

        def __delitem__(self, key: str) -> None:
            raise KeyError(f"GeneralInterface forbids __delitem__ on global key {key!r}")

        def pop(self, key: str, *args: object) -> object:
            raise KeyError(f"GeneralInterface forbids .pop() on global key {key!r}")

        def keys(self) -> list[str]:
            return list({**self._global_mapping, **self._local_mapping}.keys())

        def valid_keys(self) -> list[str]:
            return self.keys()

        def get_interface(self, attn_implementation: str, default: object) -> object:
            if attn_implementation in self:
                return self[attn_implementation]
            return default

    class _StrictAttnInterface(_StrictGeneralInterface):
        _global_mapping: ClassVar[dict[str, object]] = {}

    class _StrictMaskInterface(_StrictGeneralInterface):
        _global_mapping: ClassVar[dict[str, object]] = {}

    strict_attn = _StrictAttnInterface({"sdpa": mu.ALL_ATTENTION_FUNCTIONS["sdpa"]})
    strict_mask = _StrictMaskInterface({"sdpa": mku.ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]})
    monkeypatch.setattr(mu, "ALL_ATTENTION_FUNCTIONS", strict_attn)
    monkeypatch.setattr(mu, "AttentionInterface", _StrictAttnInterface)
    monkeypatch.setattr(mku, "ALL_MASK_ATTENTION_FUNCTIONS", strict_mask)
    monkeypatch.setattr(mku, "AttentionMaskInterface", _StrictMaskInterface)

    hf_cfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = transformers.Qwen2ForCausalLM(hf_cfg).eval()
    enable_open_dbsa(model, OpenDBSAConfig(min_sparse_len=16))
    impl_name = model.config._attn_implementation

    # Must be globally registered in _global_mapping (not local-only).
    assert impl_name in strict_attn._global_mapping
    assert impl_name not in strict_attn._local_mapping
    assert impl_name in strict_mask._global_mapping

    # Disabling must succeed without invoking forbidden .pop()/__delitem__().
    dis = disable_open_dbsa(model)
    assert dis["restored"] == 1
    assert impl_name not in strict_attn._global_mapping
    assert impl_name not in strict_mask._global_mapping
    assert not hasattr(model, sa._STATE_ATTR)

    # Even if unregistration raises unexpectedly, finally-block must clear caches & state attr.
    enable_open_dbsa(model, OpenDBSAConfig(min_sparse_len=16))

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated unregister failure")

    monkeypatch.setattr(sa, "_unregister_hf_attention", _boom)
    with pytest.raises(RuntimeError, match="simulated unregister failure"):
        disable_open_dbsa(model)
    assert not hasattr(model, sa._STATE_ATTR)


def test_layer_idx_none_and_multi_session_int8_cache_isolation() -> None:
    """Verify layer_idx=None never raises TypeError, layers never collide in int8_cache,
    different sessions / reorder_cache / StaticCache invalidate or slice cleanly, and
    4.x-style _update_causal_mask hooks elide unpadded masks and restore cleanly."""
    transformers = pytest.importorskip("transformers")
    from actuator.adapters.trl.fastpath.sparse_attn import _STATE_ATTR

    torch.manual_seed(23)
    # 1. Custom model with two full-attention modules both having layer_idx=None and
    #    a 4.x-style _update_causal_mask hook.
    class _MockLayerIdxNoneModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l0 = _MockFullSeparateAttn(64, 4, 2, layer_idx=0)
            self.l1 = _MockFullSeparateAttn(64, 4, 2, layer_idx=1)
            self.l0.layer_idx = None  # type: ignore[assignment]
            self.l1.layer_idx = None  # type: ignore[assignment]
            self.mask_calls = 0

        def _update_causal_mask(
            self,
            attention_mask: torch.Tensor | None,
            input_tensor: torch.Tensor,
            cache_position: torch.Tensor | None = None,
            past_key_values: object = None,
            output_attentions: bool = False,
        ) -> torch.Tensor:
            del cache_position, past_key_values, output_attentions
            self.mask_calls += 1
            seq = input_tensor.shape[1]
            return torch.ones((input_tensor.shape[0], 1, seq, seq), dtype=torch.bool)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l1(self.l0(x))

    none_model = _MockLayerIdxNoneModel().eval()
    x = torch.randn(1, 32, 64)
    with torch.no_grad():
        base_none = none_model(x)
    rep = enable_open_dbsa(
        none_model,
        OpenDBSAConfig(
            block_m=16,
            block_n=8,
            top_k_blocks=16,
            bulk_block_n=16,
            bulk_top_k=16,
            sink_blocks=1,
            local_blocks=2,
            tail_tokens=8,
            min_sparse_len=16,
        ),
    )
    assert rep["modules"] == 2
    assert "_update_causal_mask" in none_model.__dict__
    # Unpadded 4.x _update_causal_mask must be elided; padded mask delegates to original.
    assert none_model._update_causal_mask(None, x) is None
    assert none_model._update_causal_mask(torch.ones((1, 32), dtype=torch.long), x) is None
    assert none_model.mask_calls == 0
    padded_2d = torch.ones((1, 32), dtype=torch.long)
    padded_2d[0, :4] = 0
    assert none_model._update_causal_mask(padded_2d, x) is not None
    assert none_model.mask_calls == 1

    with torch.no_grad():
        out_none = none_model(x)
    torch.testing.assert_close(out_none, base_none, rtol=1e-5, atol=1e-5)
    state_none = getattr(none_model, _STATE_ATTR)
    assert set(state_none.int8_cache.keys()) == {id(none_model.l0), id(none_model.l1)}
    disable_open_dbsa(none_model)
    assert "_update_causal_mask" not in none_model.__dict__

    # 2. Multi-session isolation, beam-search reorder_cache, and StaticCache on HF Qwen2.
    hf_cfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = transformers.Qwen2ForCausalLM(hf_cfg).eval()
    cfg_sparse = OpenDBSAConfig(
        block_m=16,
        block_n=8,
        top_k_blocks=2,
        bulk_block_n=16,
        bulk_top_k=1,
        sink_blocks=1,
        local_blocks=1,
        tail_tokens=8,
        min_sparse_len=16,
    )
    enable_open_dbsa(model, cfg_sparse)

    ids_a = torch.randint(0, 64, (1, 50))
    ids_b = torch.randint(0, 64, (1, 50))
    cache_a = transformers.DynamicCache(config=hf_cfg)
    cache_b = transformers.DynamicCache(config=hf_cfg)
    with torch.no_grad():
        _ = model(input_ids=ids_a[:, :48], past_key_values=cache_a, use_cache=True)
        _ = model(input_ids=ids_a[:, 48:49], past_key_values=cache_a, use_cache=True)
        # Switch straight to an independent session cache_b populated separately.
        _ = model(input_ids=ids_b[:, :48], past_key_values=cache_b, use_cache=True)
        out_b_after_a = model(
            input_ids=ids_b[:, 48:49], past_key_values=cache_b, use_cache=True
        ).logits
        # Interleave back to cache_a decode step -> must not reuse cache_b's int8 keys!
        out_a_interleaved = model(
            input_ids=ids_a[:, 49:50], past_key_values=cache_a, use_cache=True
        ).logits

    reset_open_dbsa_cache(model)
    cache_a_clean = transformers.DynamicCache(config=hf_cfg)
    cache_b_clean = transformers.DynamicCache(config=hf_cfg)
    with torch.no_grad():
        _ = model(input_ids=ids_b[:, :48], past_key_values=cache_b_clean, use_cache=True)
        out_b_clean = model(
            input_ids=ids_b[:, 48:49], past_key_values=cache_b_clean, use_cache=True
        ).logits
        _ = model(input_ids=ids_a[:, :48], past_key_values=cache_a_clean, use_cache=True)
        _ = model(input_ids=ids_a[:, 48:49], past_key_values=cache_a_clean, use_cache=True)
        out_a_clean = model(
            input_ids=ids_a[:, 49:50], past_key_values=cache_a_clean, use_cache=True
        ).logits
    torch.testing.assert_close(out_b_after_a, out_b_clean, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_a_interleaved, out_a_clean, rtol=1e-5, atol=1e-5)

    # Beam-search in-place reorder_cache must invalidate int8_cache via key fingerprint.
    ids_beam = torch.randint(0, 64, (2, 50))
    cache_beam = transformers.DynamicCache(config=hf_cfg)
    with torch.no_grad():
        _ = model(input_ids=ids_beam[:, :48], past_key_values=cache_beam, use_cache=True)
        _ = model(input_ids=ids_beam[:, 48:49], past_key_values=cache_beam, use_cache=True)
        cache_beam.reorder_cache(torch.tensor([1, 0]))
        out_reordered = model(
            input_ids=ids_beam[:, 49:50], past_key_values=cache_beam, use_cache=True
        ).logits
    reset_open_dbsa_cache(model)
    ids_swapped = torch.cat([ids_beam[[1, 0], :49], ids_beam[:, 49:50]], dim=1)
    cache_swap = transformers.DynamicCache(config=hf_cfg)
    with torch.no_grad():
        _ = model(input_ids=ids_swapped[:, :48], past_key_values=cache_swap, use_cache=True)
        _ = model(input_ids=ids_swapped[:, 48:49], past_key_values=cache_swap, use_cache=True)
        out_swapped_ref = model(
            input_ids=ids_swapped[:, 49:50], past_key_values=cache_swap, use_cache=True
        ).logits
    torch.testing.assert_close(out_reordered, out_swapped_ref, rtol=1e-5, atol=1e-5)

    # StaticCache prefill + decode slices valid prefix instead of attending to trailing zeros.
    disable_open_dbsa(model)
    with torch.no_grad():
        dense_a = model(input_ids=ids_a, use_cache=False).logits
    enable_open_dbsa(
        model,
        OpenDBSAConfig(
            block_m=16,
            block_n=8,
            top_k_blocks=16,
            bulk_block_n=16,
            bulk_top_k=16,
            sink_blocks=1,
            local_blocks=2,
            tail_tokens=8,
            min_sparse_len=16,
        ),
    )
    scache = transformers.StaticCache(config=hf_cfg, max_cache_len=128)
    with torch.no_grad():
        s1 = model(input_ids=ids_a[:, :48], past_key_values=scache, use_cache=True).logits
        s2 = model(input_ids=ids_a[:, 48:49], past_key_values=scache, use_cache=True).logits
        s3 = model(input_ids=ids_a[:, 49:50], past_key_values=scache, use_cache=True).logits
    torch.testing.assert_close(torch.cat([s1, s2, s3], dim=1), dense_a, rtol=1e-4, atol=1e-4)
    disable_open_dbsa(model)


def test_bidirectional_skip_fp16_safety_padded_batch_and_growable_offload() -> None:
    """Verify is_causal=False modules are skipped, FP16 routing/mixed-dtype SDPA stay finite,
    padded B>1 batches match dense SDPA, and OpenDBSAOffloadState grows buffers geometrically."""
    transformers = pytest.importorskip("transformers")
    from actuator.adapters.trl.fastpath.sparse_attn import _apply_rotary_pos_emb

    torch.manual_seed(31)
    # 1. Bidirectional module (is_causal=False) must be skipped by discovery & patching.
    class _MixedCausalAndBidirectional(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.causal_attn = _MockFullSeparateAttn(64, 4, 2, layer_idx=0)
            self.encoder_attn = _MockFullSeparateAttn(64, 4, 2, layer_idx=1)
            self.encoder_attn.is_causal = False

    mixed = _MixedCausalAndBidirectional()
    report = enable_open_dbsa(mixed, OpenDBSAConfig(min_sparse_len=16))
    assert report["module_names"] == ["causal_attn"]
    assert report["skipped"] == {"bidirectional_attention": 1}
    assert "forward" in mixed.causal_attn.__dict__
    assert "forward" not in mixed.encoder_attn.__dict__
    disable_open_dbsa(mixed)

    # 2. FP16 routing pre-scaling prevents overflow when unscaled q@k^T > 65504, and
    #    RoPE / PyTorch fallback preserve and align mixed dtypes without SDPA crash.
    q_fp16 = torch.full((1, 4, 2, 64), 40.0, dtype=torch.float16)
    k_fp16 = torch.full((1, 2, 128, 64), 40.0, dtype=torch.float16)
    v_fp16 = torch.randn((1, 2, 128, 64), dtype=torch.float16)
    out_fp16 = lightning_maxpool_attention(
        q_fp16,
        k_fp16,
        v_fp16,
        block_n=8,
        top_k_blocks=2,
        sink_blocks=1,
        local_blocks=1,
        q_offset=126,
    )
    assert out_fp16.dtype == torch.float16
    assert torch.isfinite(out_fp16).all()

    qr, kr = _apply_rotary_pos_emb(
        q_fp16,
        k_fp16[:, :, :2, :],
        torch.ones((1, 2, 64), dtype=torch.float32),
        torch.zeros((1, 2, 64), dtype=torch.float32),
    )
    assert qr.dtype == torch.float16 and kr.dtype == torch.float16
    out_mix = open_dbsa_attention(
        q_fp16,
        k_fp16.float(),
        v_fp16.bfloat16(),
        block_m=16,
        block_n=16,
        top_k=2,
        sink_blocks=1,
        local_blocks=1,
        q_offset=126,
    )
    assert out_mix.dtype == torch.float16 and torch.isfinite(out_mix).all()

    # 3. Padded B=2 batch falls back cleanly to dense SDPA (both cpu_offload=False and True).
    hf_cfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = transformers.Qwen2ForCausalLM(hf_cfg).eval()
    ids_b2 = torch.randint(0, 64, (2, 48))
    mask_b2 = torch.ones((2, 48), dtype=torch.long)
    mask_b2[1, :10] = 0
    with torch.no_grad():
        dense_b2 = model(input_ids=ids_b2, attention_mask=mask_b2, use_cache=False).logits
    for offload_flag in (False, True):
        enable_open_dbsa(
            model,
            OpenDBSAConfig(
                block_m=16,
                block_n=8,
                top_k_blocks=2,
                bulk_block_n=16,
                bulk_top_k=1,
                sink_blocks=1,
                local_blocks=1,
                tail_tokens=8,
                cpu_offload=offload_flag,
                min_sparse_len=16,
            ),
        )
        with torch.no_grad():
            out_b2 = model(input_ids=ids_b2, attention_mask=mask_b2, use_cache=False).logits
        torch.testing.assert_close(out_b2, dense_b2, rtol=1e-4, atol=1e-4)
        disable_open_dbsa(model)

    # 4. Geometrically growing offload buffers avoid per-token full-history reallocation.
    offload = OpenDBSAOffloadState(block_n=8, pin_memory=False)
    offload.append(0, torch.randn(1, 2, 48, 16), torch.randn(1, 2, 48, 16))
    reallocs = 0
    last_ptr = offload.k_cpu[0].buf.data_ptr()
    for step in range(40):
        offload.append(0, torch.randn(1, 2, 1, 16), torch.randn(1, 2, 1, 16))
        cur_ptr = offload.k_cpu[0].buf.data_ptr()
        if cur_ptr != last_ptr:
            reallocs += 1
            last_ptr = cur_ptr
        k_view, _ = offload.get_kv(0)
        assert k_view.data_ptr() == cur_ptr
        assert k_view.shape[2] == 48 + step + 1
    assert reallocs == 1


def test_offload_get_mask_sizes_preserves_sliding_layer_on_hybrid_cache() -> None:
    """Defect 2: _bind_offload_cache_hooks._get_mask_sizes must never overwrite an active
    or unpopulated sliding-window layer 0 with first_offload_slot_key."""
    from actuator.adapters.trl.fastpath.sparse_attn import (
        _bind_offload_cache_hooks,
        _OpenDBSAModelState,
    )

    class _HybridSlidingCache:
        def __init__(self, *, is_sliding: list[bool], layer0_result: tuple[int, int] | None) -> None:
            self.is_sliding = is_sliding
            self._layer0_result = layer0_result

        def get_seq_length(self, layer_idx: int = 0) -> int:
            if layer_idx == 0 and self._layer0_result is None:
                raise ValueError("linear layer 0 has no seq length")
            return 64 if layer_idx == 0 and self._layer0_result != (4, 0) else 0

        def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
            if layer_idx == 0:
                if self._layer0_result is None:
                    raise ValueError("linear layer 0 has no mask sizes")
                return self._layer0_result
            return int(query_length), 0

    offload = OpenDBSAOffloadState(block_n=8, pin_memory=False)
    slot_full = 101
    offload.append(slot_full, torch.randn(1, 2, 64, 16), torch.randn(1, 2, 64, 16))
    state = _OpenDBSAModelState(
        config=OpenDBSAConfig(cpu_offload=True),
        offload=offload,
        offload_slot_by_hf_layer={1: slot_full},
        first_offload_slot_key=slot_full,
    )

    # 1. Active sliding-window layer 0 keeps its exact (kv_len=16, kv_offset=48) tuple,
    #    while offloaded full-attention layer 1 uses offload length (64 + 1 = 65).
    active_sliding = _HybridSlidingCache(is_sliding=[True, False], layer0_result=(16, 48))
    _bind_offload_cache_hooks(state, active_sliding)
    assert active_sliding.get_mask_sizes(1, layer_idx=0) == (16, 48)
    assert active_sliding.get_mask_sizes(1, layer_idx=1) == (65, 0)

    # 2. Even an unpopulated sliding layer 0 returning (query_length, 0) must NOT be overwritten.
    unpop_sliding = _HybridSlidingCache(is_sliding=[True, False], layer0_result=(4, 0))
    _bind_offload_cache_hooks(state, unpop_sliding)
    assert unpop_sliding.get_mask_sizes(4, layer_idx=0) == (4, 0)
    assert unpop_sliding.get_mask_sizes(4, layer_idx=1) == (68, 0)

    # 3. Linear-first non-sliding cache layer 0 (ValueError or unpopulated (q_len, 0)) falls back.
    linear_err = _HybridSlidingCache(is_sliding=[False, False], layer0_result=None)
    _bind_offload_cache_hooks(state, linear_err)
    assert linear_err.get_mask_sizes(4, layer_idx=0) == (68, 0)

    linear_unpop = _HybridSlidingCache(is_sliding=[False, False], layer0_result=(4, 0))
    _bind_offload_cache_hooks(state, linear_unpop)
    assert linear_unpop.get_mask_sizes(4, layer_idx=0) == (68, 0)
    state.clear_caches()


def test_hf_unpatched_fallback_routes_sdpa_contract_and_preserves_bidirectional(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defect 3: when mask interface is registered, unpatched layers route to sdpa (never
    flash_attention_2/flex_attention) and _dense_sdpa honors module.is_causal / kwargs."""
    transformers = pytest.importorskip("transformers")
    import transformers.modeling_utils as mu

    torch.manual_seed(41)
    hf_cfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = transformers.Qwen2ForCausalLM(hf_cfg).eval()
    model.config._attn_implementation = "flash_attention_2"

    fa2_calls: list[int] = []
    sdpa_calls: list[int] = []
    real_sdpa = mu.ALL_ATTENTION_FUNCTIONS["sdpa"]

    def _forbid_fa2(*_args: object, **_kwargs: object) -> tuple[torch.Tensor, None]:
        fa2_calls.append(1)
        raise AssertionError("flash_attention_2 must not receive sdpa_mask 4D masks")

    def _spy_sdpa(*args: object, **kwargs: object) -> tuple[torch.Tensor, None]:
        sdpa_calls.append(1)
        return real_sdpa(*args, **kwargs)

    local_attn: dict[str, object] = {"sdpa": _spy_sdpa, "flash_attention_2": _forbid_fa2}
    monkeypatch.setattr(mu, "ALL_ATTENTION_FUNCTIONS", local_attn)
    monkeypatch.setattr(mu, "AttentionInterface", None)

    enable_open_dbsa(model, OpenDBSAConfig(min_sparse_len=16))
    impl_name = model.config._attn_implementation
    registered_fn = local_attn[impl_name]

    unpatched_bidir = nn.Module()
    unpatched_bidir.is_causal = False  # type: ignore[attr-defined]
    unpatched_bidir.num_key_value_groups = 1  # type: ignore[attr-defined]

    q = torch.randn(1, 2, 12, 16)
    k = torch.randn(1, 2, 12, 16)
    v = torch.randn(1, 2, 12, 16)
    scale = 1.0 / math.sqrt(16)
    mask_4d = torch.ones((1, 1, 12, 12), dtype=torch.bool)

    # 1. With registered_mask_interface=True and "sdpa" present, routes to sdpa, never flash_attention_2.
    out_sdpa, _ = registered_fn(unpatched_bidir, q, k, v, mask_4d, scaling=scale)  # type: ignore[operator]
    assert len(fa2_calls) == 0
    assert len(sdpa_calls) == 1
    expected_bidir = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale).transpose(1, 2)
    torch.testing.assert_close(out_sdpa, expected_bidir, rtol=1e-5, atol=1e-5)

    # 2. When "sdpa" is absent, _dense_sdpa fallback honors module.is_causal=False (and kwargs).
    local_attn.pop("sdpa")
    out_fb_bidir, _ = registered_fn(unpatched_bidir, q, k, v, None, scaling=scale)  # type: ignore[operator]
    assert len(fa2_calls) == 0
    torch.testing.assert_close(out_fb_bidir, expected_bidir, rtol=1e-5, atol=1e-5)

    expected_causal = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale).transpose(1, 2)
    assert not torch.allclose(out_fb_bidir, expected_causal, atol=1e-3)

    unpatched_causal = nn.Module()
    unpatched_causal.is_causal = True  # type: ignore[attr-defined]
    out_fb_causal, _ = registered_fn(unpatched_causal, q, k, v, None, scaling=scale)  # type: ignore[operator]
    torch.testing.assert_close(out_fb_causal, expected_causal, rtol=1e-5, atol=1e-5)

    out_fb_kw_override, _ = registered_fn(
        unpatched_causal, q, k, v, None, scaling=scale, is_causal=False
    )  # type: ignore[operator]
    torch.testing.assert_close(out_fb_kw_override, expected_bidir, rtol=1e-5, atol=1e-5)

    disable_open_dbsa(model)


def test_has_masked_keys_detects_bidirectional_upper_triangle_4d_masks() -> None:
    """Defect 4: 4D masks with bidirectional upper-triangle blocks (e.g. VLM image tokens)
    must return True from _has_masked_keys and fall back cleanly to dense SDPA."""
    from actuator.adapters.trl.fastpath.sparse_attn import (
        _dispatch_open_dbsa_v3,
        _has_masked_keys,
        _OpenDBSAModelState,
    )

    torch.manual_seed(53)
    seq = 32
    pos = torch.arange(seq)
    causal_4d = (pos.view(1, 1, 1, seq) <= pos.view(1, 1, seq, 1))
    assert (
        _has_masked_keys(causal_4d, bsz=1, q_len=seq, kv_len=seq, q_offset=0, causal=True)
        is False
    )

    # Add a bidirectional image-token block [4:12, 4:12] in the upper triangle.
    vlm_bool_4d = causal_4d.clone()
    vlm_bool_4d[:, :, 4:12, 4:12] = True
    assert (
        _has_masked_keys(vlm_bool_4d, bsz=1, q_len=seq, kv_len=seq, q_offset=0, causal=True)
        is True
    )

    # Same check for floating-point additive 4D masks (0.0 = allowed, -inf = masked).
    vlm_float_4d = torch.where(vlm_bool_4d, torch.zeros((1, 1, seq, seq)), float("-inf"))
    assert (
        _has_masked_keys(vlm_float_4d, bsz=1, q_len=seq, kv_len=seq, q_offset=0, causal=True)
        is True
    )

    # End-to-end dispatch must preserve upper-triangle bidirectional attention exactly.
    q = torch.randn(1, 4, seq, 16)
    k = torch.randn(1, 2, seq, 16)
    v = torch.randn(1, 2, seq, 16)
    state = _OpenDBSAModelState(
        config=OpenDBSAConfig(
            block_m=8,
            block_n=8,
            top_k_blocks=1,
            bulk_block_n=8,
            bulk_top_k=1,
            sink_blocks=1,
            local_blocks=1,
            min_sparse_len=8,
        )
    )
    out_dispatch = _dispatch_open_dbsa_v3(
        state,
        slot_key=1,
        query=q,
        key=k,
        value=v,
        sm_scale=None,
        is_final_chunk=True,
        attention_mask=vlm_bool_4d,
    )
    out_dense_vlm = F.scaled_dot_product_attention(
        q, k, v, attn_mask=vlm_bool_4d, is_causal=False, enable_gqa=True
    )
    out_dense_causal = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    torch.testing.assert_close(out_dispatch, out_dense_vlm, rtol=1e-5, atol=1e-5)
    assert not torch.allclose(out_dispatch[:, :, 4:12, :], out_dense_causal[:, :, 4:12, :], atol=1e-3)


def test_select_dbsa_blocks_chunked_matches_single_shot() -> None:
    """Chunked routing along ``n_q_blk`` (including crossing the default 512 boundary) must match
    single-shot selection identically across quest_max/mean, causal/non-causal, and q_offset."""
    from actuator.adapters.trl.fastpath.sparse_attn import build_block_index, select_dbsa_blocks

    torch.manual_seed(73)
    # 523 query blocks with block_m=1 crosses the default q_chunk=512 boundary cleanly on CPU.
    q_long = torch.randn(1, 2, 523, 8)
    k_long = torch.randn(1, 1, 560, 8)
    k_min, k_max, k_mean = build_block_index(k_long, block_size=4)

    for mode in ("quest_max", "mean"):
        for causal in (True, False):
            q_offset = 37 if causal else 0
            default_chunked = select_dbsa_blocks(
                q_long,
                k_min,
                k_max,
                k_mean,
                block_m=1,
                block_n=4,
                top_k=6,
                sink_blocks=2,
                local_blocks=3,
                q_offset=q_offset,
                causal=causal,
                mode=mode,
            )
            small_chunked = select_dbsa_blocks(
                q_long,
                k_min,
                k_max,
                k_mean,
                block_m=1,
                block_n=4,
                top_k=6,
                sink_blocks=2,
                local_blocks=3,
                q_offset=q_offset,
                causal=causal,
                mode=mode,
                q_chunk=31,
            )
            single_shot = select_dbsa_blocks(
                q_long,
                k_min,
                k_max,
                k_mean,
                block_m=1,
                block_n=4,
                top_k=6,
                sink_blocks=2,
                local_blocks=3,
                q_offset=q_offset,
                causal=causal,
                mode=mode,
                q_chunk=10_000,
            )
            assert default_chunked.dtype == torch.int32
            assert default_chunked.is_contiguous()
            assert torch.equal(default_chunked, single_shot)
            assert torch.equal(small_chunked, single_shot)

    # Also verify non-divisible pad_q tail block handling across chunk boundaries.
    q_pad = torch.randn(2, 4, 75, 16)
    k_pad = torch.randn(2, 2, 110, 16)
    p_min, p_max, p_mean = build_block_index(k_pad, block_size=8)
    chunked_pad = select_dbsa_blocks(
        q_pad, p_min, p_max, p_mean, block_m=4, block_n=8, top_k=3, q_offset=12, q_chunk=5
    )
    full_pad = select_dbsa_blocks(
        q_pad, p_min, p_max, p_mean, block_m=4, block_n=8, top_k=3, q_offset=12, q_chunk=100
    )
    assert torch.equal(chunked_pad, full_pad)

    with pytest.raises(ValueError, match="q_chunk"):
        select_dbsa_blocks(q_pad, p_min, p_max, p_mean, q_chunk=0)


def test_skip_first_n_and_top_p_validation() -> None:
    """Validate defaults and bounds for skip_first_n_attn_layers and top_p."""
    from actuator.adapters.trl.fastpath.sparse_attn import build_block_index, select_dbsa_blocks

    cfg_default = OpenDBSAConfig()
    assert cfg_default.skip_first_n_attn_layers == 0
    assert cfg_default.top_p is None

    cfg_valid = OpenDBSAConfig(skip_first_n_attn_layers=2, top_p=0.95)
    assert cfg_valid.skip_first_n_attn_layers == 2
    assert cfg_valid.top_p == 0.95
    assert OpenDBSAConfig(top_p=1.0).top_p == 1.0

    for bad_skip in (-1, True):
        with pytest.raises(ValueError, match="skip_first_n_attn_layers"):
            OpenDBSAConfig(skip_first_n_attn_layers=bad_skip)  # type: ignore[arg-type]

    q = torch.randn(1, 2, 16, 16)
    k = torch.randn(1, 2, 32, 16)
    v = torch.randn(1, 2, 32, 16)
    k_min, k_max, k_mean = build_block_index(k, block_size=8)
    offload = OpenDBSAOffloadState(block_n=8, pin_memory=False)
    offload.append(0, k, v)

    for bad_top_p in (0.0, -0.25, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="top_p"):
            OpenDBSAConfig(top_p=bad_top_p)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="top_p"):
            select_dbsa_blocks(
                q, k_min, k_max, k_mean, block_m=8, block_n=8, top_p=bad_top_p  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="top_p"):
            open_dbsa_attention(q, k, v, block_m=8, block_n=8, top_p=bad_top_p)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="top_p"):
            lightning_maxpool_attention(q, k, v, block_n=8, top_p=bad_top_p)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="top_p"):
            offload.attend(0, q, top_p=bad_top_p)  # type: ignore[arg-type]


def test_skip_first_n_attn_layers_leaves_leading_layers_exact_dense() -> None:
    """skip_first_n_attn_layers skips the first N discovered full-attention modules in forward
    order, leaving them exact dense attention on both custom hybrid and HF models."""
    transformers = pytest.importorskip("transformers")
    from actuator.adapters.trl.fastpath.sparse_attn import _STATE_ATTR

    torch.manual_seed(83)
    hybrid = _MockHybridModel().eval()
    x = torch.randn(1, 64, 96)

    # Record baseline output of the first full-attention module (layers.1).
    dense_layer1_out: list[torch.Tensor] = []
    h_base = hybrid.layers[1].register_forward_hook(
        lambda _m, _inp, out: dense_layer1_out.append(out.detach().clone())
    )
    with torch.no_grad():
        _ = hybrid(x)
    h_base.remove()

    # 1. Skipping first 1 discovered full-attention layer leaves layers.1 untouched and patches layers.3.
    rep_one = enable_open_dbsa(
        hybrid,
        OpenDBSAConfig(
            block_m=16,
            block_n=8,
            top_k_blocks=1,
            bulk_block_n=16,
            bulk_top_k=1,
            sink_blocks=1,
            local_blocks=1,
            tail_tokens=8,
            min_sparse_len=16,
            skip_first_n_attn_layers=1,
        ),
    )
    assert rep_one["active"] is True
    assert rep_one["modules"] == 1
    assert rep_one["module_names"] == ["layers.3"]
    assert rep_one["skipped"] == {"sliding_attention": 1, "skip_first_n_attn_layers": 1}
    assert rep_one["skipped_first_n_attn_layers"] == 1
    assert rep_one["skipped_first_layer_names"] == ["layers.1"]
    assert "forward" not in hybrid.layers[1].__dict__
    assert "forward" in hybrid.layers[3].__dict__

    sparse_layer1_out: list[torch.Tensor] = []
    h_sp = hybrid.layers[1].register_forward_hook(
        lambda _m, _inp, out: sparse_layer1_out.append(out.detach().clone())
    )
    with torch.no_grad():
        out_hybrid = hybrid(x)
    h_sp.remove()
    assert torch.isfinite(out_hybrid).all()
    assert torch.equal(sparse_layer1_out[0], dense_layer1_out[0])

    dis_one = disable_open_dbsa(hybrid)
    assert dis_one["restored"] == 1
    assert dis_one["module_names"] == ["layers.3"]
    assert "forward" not in hybrid.layers[3].__dict__

    # 2. Skipping >= total discovered modules returns active=False with zero model mutation.
    rep_all = enable_open_dbsa(
        hybrid, OpenDBSAConfig(min_sparse_len=16, skip_first_n_attn_layers=5)
    )
    assert rep_all["active"] is False
    assert rep_all["modules"] == 0
    assert rep_all["module_names"] == []
    assert rep_all["skipped"] == {"sliding_attention": 1, "skip_first_n_attn_layers": 2}
    assert rep_all["skipped_first_n_attn_layers"] == 2
    assert rep_all["skipped_first_layer_names"] == ["layers.1", "layers.3"]
    assert not hasattr(hybrid, _STATE_ATTR)
    assert "forward" not in hybrid.layers[1].__dict__
    assert "forward" not in hybrid.layers[3].__dict__

    # 3. On a 3-layer HF Qwen2 model, verify layer 0 stays exact dense under aggressive sparsity
    #    and chunked prefill + decode matches dense for both cpu_offload=False and True.
    hf_cfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = transformers.Qwen2ForCausalLM(hf_cfg).eval()
    orig_impl = model.config._attn_implementation
    ids = torch.randint(0, 64, (1, 51))

    hf_dense_l0: list[torch.Tensor] = []
    h_l0 = model.model.layers[0].self_attn.register_forward_hook(
        lambda _m, _inp, out: hf_dense_l0.append(out[0].detach().clone())
    )
    with torch.no_grad():
        dense_logits = model(input_ids=ids, use_cache=False).logits
    h_l0.remove()

    for cpu_offload in (False, True):
        # 3a. Aggressive sparsity: layer 0 output must still match dense exactly.
        rep_tight = enable_open_dbsa(
            model,
            OpenDBSAConfig(
                block_m=16,
                block_n=8,
                top_k_blocks=1,
                bulk_block_n=16,
                bulk_top_k=1,
                sink_blocks=1,
                local_blocks=1,
                tail_tokens=8,
                cpu_offload=cpu_offload,
                min_sparse_len=16,
                skip_first_n_attn_layers=1,
                top_p=0.95,
            ),
        )
        assert rep_tight["active"] is True
        assert rep_tight["modules"] == 2
        assert rep_tight["module_names"] == [
            "model.layers.1.self_attn",
            "model.layers.2.self_attn",
        ]
        assert rep_tight["skipped_first_n_attn_layers"] == 1
        assert rep_tight["skipped_first_layer_names"] == ["model.layers.0.self_attn"]
        assert "forward" not in model.model.layers[0].self_attn.__dict__

        hf_sparse_l0: list[torch.Tensor] = []
        h_s0 = model.model.layers[0].self_attn.register_forward_hook(
            lambda _m, _inp, out: hf_sparse_l0.append(out[0].detach().clone())
        )
        with torch.no_grad():
            tight_logits = model(input_ids=ids, use_cache=False).logits
        h_s0.remove()
        assert torch.isfinite(tight_logits).all()
        torch.testing.assert_close(hf_sparse_l0[0], hf_dense_l0[0], rtol=1e-5, atol=1e-5)

        # 3b. Exact-coverage chunked prefill + decode must match dense logits (verifying unpatched
        #     layer 0 handles elided 4D masks with non-zero q_offset correctly).
        enable_open_dbsa(
            model,
            OpenDBSAConfig(
                block_m=16,
                block_n=8,
                top_k_blocks=16,
                bulk_block_n=16,
                bulk_top_k=16,
                sink_blocks=1,
                local_blocks=2,
                tail_tokens=8,
                cpu_offload=cpu_offload,
                min_sparse_len=16,
                skip_first_n_attn_layers=1,
            ),
        )
        with torch.no_grad():
            model._dbsa_is_final_chunk = False
            o1 = model(input_ids=ids[:, :24], use_cache=True)
            cache = o1.past_key_values
            model._dbsa_is_final_chunk = True
            o2 = model(input_ids=ids[:, 24:48], past_key_values=cache, use_cache=True)
            parts = [o1.logits, o2.logits]
            for pos in range(48, 51):
                step = model(
                    input_ids=ids[:, pos : pos + 1], past_key_values=cache, use_cache=True
                )
                parts.append(step.logits)
        torch.testing.assert_close(torch.cat(parts, dim=1), dense_logits, rtol=1e-4, atol=1e-4)

        dis = disable_open_dbsa(model)
        assert dis["restored"] == 2
        assert model.config._attn_implementation == orig_impl


def test_adaptive_top_p_routing_and_parity() -> None:
    """Verify adaptive top-p routing selects minimal softmax mass prefixes over remote blocks,
    handles ragged per-head counts without OOB/NaN, preserves chunked invariance, and matches
    between direct Lightning Max-Pool and CPU offload."""
    from actuator.adapters.trl.fastpath.sparse_attn import (
        _route_lightning_blocks,
        build_block_index,
        select_dbsa_blocks,
    )

    torch.manual_seed(97)
    bsz, h_q, h_kv, n_kv, n_q, d = 1, 2, 2, 256, 32, 32
    block_m, block_n = 16, 16  # 2 query blocks, 16 KV blocks (0..15)
    needle_blk = 6  # Remote block outside sink (0) and local (14..15).

    # Build keys where KV head 0 has one sharp remote needle block and KV head 1 is uniform.
    k = torch.zeros(bsz, h_kv, n_kv, d)
    v = torch.randn(bsz, h_kv, n_kv, d) * 0.1
    q = torch.zeros(bsz, h_q, n_q, d)

    needle_dir = F.normalize(torch.randn(d), dim=0)
    k[0, 0, needle_blk * block_n : (needle_blk + 1) * block_n, :] = needle_dir * 8.0
    v[0, 0, needle_blk * block_n : (needle_blk + 1) * block_n, 0] = 9.0
    q[0, 0, :, :] = needle_dir * 8.0

    # Head 1 has uniform small positive scores across all blocks -> diffuse softmax mass.
    base_dir = F.normalize(torch.randn(d), dim=0)
    k[0, 1, :, :] = base_dir * 0.2
    q[0, 1, :, :] = base_dir * 0.2

    k_min, k_max, k_mean = build_block_index(k, block_size=block_n)
    q_offset = n_kv - n_q  # 224..255 -> all 16 KV blocks causal for final q_block.

    # 1. Default top_p=None matches explicit omission bit-for-bit.
    idx_default = select_dbsa_blocks(
        q, k_min, k_max, k_mean, block_m=block_m, block_n=block_n, top_k=8,
        sink_blocks=1, local_blocks=2, q_offset=q_offset,
    )
    idx_none = select_dbsa_blocks(
        q, k_min, k_max, k_mean, block_m=block_m, block_n=block_n, top_k=8,
        sink_blocks=1, local_blocks=2, q_offset=q_offset, top_p=None,
    )
    assert torch.equal(idx_default, idx_none)

    # 2. Adaptive top_p=0.95 selects strictly 1 remote block for sharp head 0 and full top_k=8
    #    remote blocks for diffuse head 1, with sink/local preserved and unused slots set to -1.
    idx_p = select_dbsa_blocks(
        q, k_min, k_max, k_mean, block_m=block_m, block_n=block_n, top_k=8,
        sink_blocks=1, local_blocks=2, q_offset=q_offset, top_p=0.95,
    )
    assert idx_p.dtype == torch.int32
    assert idx_p.is_contiguous()
    # Check final query block (qb=1, q_pos 240..255, forced = {0, 14, 15}).
    h0_valid = [int(x) for x in idx_p[0, 1].tolist() if x >= 0]
    h1_valid = [int(x) for x in idx_p[1, 1].tolist() if x >= 0]
    assert len(h0_valid) == len(set(h0_valid))  # no duplicate block IDs
    assert len(h1_valid) == len(set(h1_valid))
    assert set(h0_valid) == {0, 14, 15, needle_blk}  # forced + strictly 1 sharp remote block
    assert {0, 14, 15}.issubset(set(h1_valid))
    assert len(h1_valid) == 3 + 8  # forced + capped at top_k=8 diffuse remote blocks

    # Chunked invariance under top_p.
    idx_p_chunked = select_dbsa_blocks(
        q, k_min, k_max, k_mean, block_m=block_m, block_n=block_n, top_k=8,
        sink_blocks=1, local_blocks=2, q_offset=q_offset, top_p=0.95, q_chunk=1,
    )
    assert torch.equal(idx_p, idx_p_chunked)

    # Short-sequence case (k_forced + k_rem > n_kv_blk) and zero-remote early causal block.
    k_short = k[:, :, :96, :]  # 6 blocks
    s_min, s_max, s_mean = build_block_index(k_short, block_size=block_n)
    idx_short = select_dbsa_blocks(
        q, s_min, s_max, s_mean, block_m=block_m, block_n=block_n, top_k=4,
        sink_blocks=2, local_blocks=2, q_offset=0, causal=True, top_p=0.95,
    )
    # qb=0 covers tokens 0..15 -> only block 0 is causal (0 remote blocks -> no NaN, only blk 0).
    assert [int(x) for x in idx_short[0, 0].tolist() if x >= 0] == [0]
    assert [int(x) for x in idx_short[1, 0].tolist() if x >= 0] == [0]
    # Non-causal short sequence: forced={0,1,4,5}, remote={2,3} -> no duplicates, all forced kept.
    idx_short_nc = select_dbsa_blocks(
        q, s_min, s_max, s_mean, block_m=block_m, block_n=block_n, top_k=4,
        sink_blocks=2, local_blocks=2, causal=False, top_p=0.95,
    )
    for row in idx_short_nc[:, 0].tolist():
        valid = [int(x) for x in row if x >= 0]
        assert len(valid) == len(set(valid))
        assert {0, 1, 4, 5}.issubset(set(valid))
        assert all(0 <= x < 6 for x in valid)

    # 3. open_dbsa_attention with top_p=0.95 recovers the planted needle and stays finite.
    dense_ref = _offset_causal_sdpa(q, k, v, q_offset=q_offset)
    out_dbsa_p = open_dbsa_attention(
        q, k, v, block_m=block_m, block_n=block_n, top_k=8,
        sink_blocks=1, local_blocks=2, q_offset=q_offset, top_p=0.95,
    )
    assert out_dbsa_p.shape == dense_ref.shape
    assert torch.isfinite(out_dbsa_p).all()
    assert float((out_dbsa_p[0, 0] - dense_ref[0, 0]).abs().max().item()) < 0.02

    # 4. Lightning Max-Pool & CPU offload with adaptive top_p (ragged counts across KV heads,
    #    and trimmed width when all heads are sharp).
    n_kv_lm = 512
    block_n_lm = 8  # 64 KV blocks
    needle_pos = 180  # block 22
    k_lm = torch.randn(2, 2, n_kv_lm, 32) * 0.1
    v_lm = torch.randn(2, 2, n_kv_lm, 32) * 0.05
    q_lm = torch.randn(2, 4, 4, 32) * 0.1  # GQA=2

    # KV head 0 (q heads 0,1) has a sharp needle at block 22; KV head 1 (q heads 2,3) is diffuse.
    nd = F.normalize(torch.randn(32), dim=0)
    k_lm[:, 0, needle_pos, :] = nd * 12.0
    v_lm[:, 0, needle_pos, 0] = 10.0
    q_lm[:, 0, :, :] = nd * 12.0
    q_lm[:, 1, :, :] = nd * 12.0

    k_int8, k_scale = quantize_keys_int8(k_lm)
    q_grp = q_lm.reshape(2, 2, 2, 4, 32)
    routed_ragged = _route_lightning_blocks(
        q_grp,
        k_int8,
        k_scale,
        n_kv=n_kv_lm,
        block_n=block_n_lm,
        top_k_blocks=16,
        sink_blocks=2,
        local_blocks=4,
        q_end_pos=n_kv_lm - 1,
        causal=True,
        sm_scale=1.0 / math.sqrt(32),
        kv_stripe=32768,
        top_p=0.95,
    )
    # Sharp KV head 0 must keep only 1 remote block (block 22) + 6 forced blocks = 7 valid blocks,
    # while diffuse KV head 1 selects more remote blocks (up to 16), padding KV head 0 with -1.
    for b in range(2):
        valid_h0 = [int(x) for x in routed_ragged[b, 0].tolist() if x >= 0]
        valid_h1 = [int(x) for x in routed_ragged[b, 1].tolist() if x >= 0]
        assert set(valid_h0) == {0, 1, 60, 61, 62, 63, 22}
        assert len(valid_h1) > len(valid_h0)
        assert len(valid_h1) <= 6 + 16
        assert any(int(x) == -1 for x in routed_ragged[b, 0].tolist())

    # When ALL KV heads are sharp, routed width shrinks strictly to n_forced + 1 = 7 (not 6 + 16).
    k_all_sharp = k_lm.clone()
    q_all_sharp = q_lm.clone()
    k_all_sharp[:, 1, needle_pos, :] = nd * 12.0
    q_all_sharp[:, 2:, :, :] = nd * 12.0
    ks_i8, ks_sc = quantize_keys_int8(k_all_sharp)
    routed_trimmed = _route_lightning_blocks(
        q_all_sharp.reshape(2, 2, 2, 4, 32),
        ks_i8,
        ks_sc,
        n_kv=n_kv_lm,
        block_n=block_n_lm,
        top_k_blocks=16,
        sink_blocks=2,
        local_blocks=4,
        q_end_pos=n_kv_lm - 1,
        causal=True,
        sm_scale=1.0 / math.sqrt(32),
        kv_stripe=32768,
        top_p=0.95,
    )
    assert routed_trimmed.shape == (2, 2, 7)

    # Direct Lightning Max-Pool and OpenDBSAOffloadState must agree bit-for-bit under top_p
    # (including when top_k_blocks=64 >= n_blk, ensuring top_p is not bypassed by dense shortcut).
    q_off_lm = n_kv_lm - 4
    dense_lm = _offset_causal_sdpa(q_lm, k_lm, v_lm, q_offset=q_off_lm)
    out_lm = lightning_maxpool_attention(
        q_lm,
        k_lm,
        v_lm,
        block_n=block_n_lm,
        top_k_blocks=64,
        sink_blocks=2,
        local_blocks=4,
        q_offset=q_off_lm,
        causal=True,
        top_p=0.95,
    )
    offload = OpenDBSAOffloadState(block_n=block_n_lm, pin_memory=False)
    offload.append(0, k_lm, v_lm)
    out_off = offload.attend(
        0,
        q_lm,
        top_k_blocks=64,
        sink_blocks=2,
        local_blocks=4,
        q_offset=q_off_lm,
        causal=True,
        top_p=0.95,
    )
    assert torch.isfinite(out_lm).all()
    torch.testing.assert_close(out_off, out_lm, rtol=1e-5, atol=1e-5)
    assert float((out_lm[:, :2] - dense_lm[:, :2]).abs().max().item()) < 0.02


def test_lightning_maxpool_top_p_autograd_no_grad_routing() -> None:
    """Routing and int8 key quantization must run under torch.no_grad() so grad-tracked q/k/v
    never crash on in-place top-p normalization and produce finite non-zero gradients."""
    torch.manual_seed(101)
    for top_p_val in (0.95, None):
        q = torch.randn(1, 4, 16, 32, requires_grad=True)
        k = torch.randn(1, 2, 256, 32, requires_grad=True)
        v = torch.randn(1, 2, 256, 32, requires_grad=True)

        k_int8, k_scale = quantize_keys_int8(k)
        assert not k_int8.requires_grad
        assert not k_scale.requires_grad

        out = lightning_maxpool_attention(
            q,
            k,
            v,
            block_n=8,
            top_k_blocks=8,
            sink_blocks=1,
            local_blocks=2,
            q_offset=256 - 16,
            causal=True,
            kv_stripe=64,
            top_p=top_p_val,
        )
        assert torch.isfinite(out).all()
        out.sum().backward()
        for grad in (q.grad, k.grad, v.grad):
            assert grad is not None
            assert torch.isfinite(grad).all()
            assert float(grad.abs().sum().item()) > 0.0


def test_skip_first_n_updates_and_restores_per_layer_configs_on_chunked_prefill() -> None:
    """Skipped leading layers owning independent module.config copies must still have
    _attn_implementation updated (so chunked prefill hits needs_offset_causal) and restored."""
    import copy

    transformers = pytest.importorskip("transformers")

    torch.manual_seed(103)
    hf_cfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = transformers.Qwen2ForCausalLM(hf_cfg).eval()
    for layer in model.model.layers:
        layer.self_attn.config = copy.deepcopy(model.config)
    orig_impl = model.config._attn_implementation

    ids = torch.randint(0, 64, (1, 48))
    with torch.no_grad():
        dense_logits = model(input_ids=ids, use_cache=False).logits

    rep = enable_open_dbsa(
        model,
        OpenDBSAConfig(
            block_m=16,
            block_n=8,
            top_k_blocks=16,
            bulk_block_n=16,
            bulk_top_k=16,
            sink_blocks=1,
            local_blocks=2,
            tail_tokens=8,
            min_sparse_len=16,
            skip_first_n_attn_layers=1,
        ),
    )
    assert rep["active"] is True
    assert rep["modules"] == 1
    assert rep["skipped_first_n_attn_layers"] == 1
    impl_name = model.config._attn_implementation
    assert model.model.layers[0].self_attn.config._attn_implementation == impl_name
    assert model.model.layers[1].self_attn.config._attn_implementation == impl_name

    with torch.no_grad():
        model._dbsa_is_final_chunk = False
        chunk_first = model(input_ids=ids[:, :24], use_cache=True)
        cache = chunk_first.past_key_values
        model._dbsa_is_final_chunk = True
        chunk_second = model(input_ids=ids[:, 24:48], past_key_values=cache, use_cache=True)
    chunked_logits = torch.cat([chunk_first.logits, chunk_second.logits], dim=1)
    torch.testing.assert_close(chunked_logits, dense_logits, rtol=1e-4, atol=1e-4)

    dis = disable_open_dbsa(model)
    assert dis["restored"] == 1
    assert model.config._attn_implementation == orig_impl
    assert model.model.layers[0].self_attn.config._attn_implementation == orig_impl
    assert model.model.layers[1].self_attn.config._attn_implementation == orig_impl


def test_unpatched_skipped_layer_routes_4d_mask_to_sdpa_when_mask_interface_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When registered_mask_interface is False (transformers 4.x style) and orig_fallback_impl is
    flash_attention_2, unpatched skipped layers must still route 4D masks and wrapped-mask-hook
    calls to sdpa rather than forwarding them to flash_attention_2."""
    transformers = pytest.importorskip("transformers")
    import transformers.masking_utils as mku
    import transformers.modeling_utils as mu

    from actuator.adapters.trl.fastpath.sparse_attn import _STATE_ATTR

    torch.manual_seed(107)
    hf_cfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = transformers.Qwen2ForCausalLM(hf_cfg).eval()
    model.config._attn_implementation = "flash_attention_2"

    fa_calls: list[int] = []
    sdpa_calls: list[int] = []
    real_sdpa = mu.ALL_ATTENTION_FUNCTIONS["sdpa"]

    def _forbid_flash(*_args: object, **_kwargs: object) -> tuple[torch.Tensor, None]:
        fa_calls.append(1)
        raise AssertionError("flash_attention_2 must not receive 4D masks or elided-hook calls")

    def _spy_sdpa(*args: object, **kwargs: object) -> tuple[torch.Tensor, None]:
        sdpa_calls.append(1)
        return real_sdpa(*args, **kwargs)

    local_attn: dict[str, object] = {"sdpa": _spy_sdpa, "flash_attention_2": _forbid_flash}
    monkeypatch.setattr(mu, "ALL_ATTENTION_FUNCTIONS", local_attn)
    monkeypatch.setattr(mu, "AttentionInterface", None)
    # Simulate transformers 4.x where ALL_MASK_ATTENTION_FUNCTIONS is unavailable.
    monkeypatch.setattr(mku, "ALL_MASK_ATTENTION_FUNCTIONS", None)

    rep = enable_open_dbsa(
        model, OpenDBSAConfig(min_sparse_len=16, skip_first_n_attn_layers=1)
    )
    assert rep["active"] is True
    assert rep["modules"] == 1
    assert rep["skipped_first_n_attn_layers"] == 1

    state = getattr(model, _STATE_ATTR)
    assert state.registered_mask_interface is False
    assert state.orig_fallback_impl == "flash_attention_2"
    registered_fn = local_attn[model.config._attn_implementation]
    skipped_layer = model.model.layers[0].self_attn

    q = torch.randn(1, 4, 12, 16)
    k = torch.randn(1, 2, 12, 16)
    v = torch.randn(1, 2, 12, 16)
    scale = 1.0 / math.sqrt(16)
    pos = torch.arange(12)
    causal_bool_4d = pos.view(1, 1, 1, 12) <= pos.view(1, 1, 12, 1)
    causal_add_4d = torch.where(causal_bool_4d, torch.zeros((1, 1, 12, 12)), float("-inf"))
    expected = F.scaled_dot_product_attention(
        q, k, v, attn_mask=causal_add_4d, is_causal=False, scale=scale, enable_gqa=True
    ).transpose(1, 2)

    # 1. 4D additive float mask on skipped layer -> routes to sdpa, never flash_attention_2.
    out_add, _ = registered_fn(skipped_layer, q, k, v, causal_add_4d, scaling=scale)  # type: ignore[operator]
    assert len(fa_calls) == 0
    assert len(sdpa_calls) == 1
    torch.testing.assert_close(out_add, expected, rtol=1e-5, atol=1e-5)

    # 2. 4D boolean mask on skipped layer -> routes to sdpa, never flash_attention_2.
    out_bool, _ = registered_fn(skipped_layer, q, k, v, causal_bool_4d, scaling=scale)  # type: ignore[operator]
    assert len(fa_calls) == 0
    assert len(sdpa_calls) == 2
    torch.testing.assert_close(out_bool, expected, rtol=1e-5, atol=1e-5)

    # 3. With patched_mask_hooks populated (transformers 4.x _update_causal_mask wrapper) and
    #    attention_mask=None -> routes to sdpa, never flash_attention_2.
    state.patched_mask_hooks.append(object())
    out_hook, _ = registered_fn(skipped_layer, q, k, v, None, scaling=scale)  # type: ignore[operator]
    state.patched_mask_hooks.pop()
    assert len(fa_calls) == 0
    assert len(sdpa_calls) == 3
    torch.testing.assert_close(out_hook, expected, rtol=1e-5, atol=1e-5)

    disable_open_dbsa(model)
    assert model.config._attn_implementation == "flash_attention_2"


def test_open_dbsa_presets_overrides_and_validation() -> None:
    assert OpenDBSAConfig.preset_names() == (
        "balanced",
        "equal8k_fast",
        "recall_fine",
        "cpu_offload_1m",
    )
    assert tuple(OPEN_DBSA_PRESETS) == OpenDBSAConfig.preset_names()

    balanced = OpenDBSAConfig.preset("balanced")
    assert balanced.block_n == 64
    assert balanced.top_k_blocks == 118
    assert balanced.bulk_block_n == 64
    assert balanced.bulk_top_k == 118
    assert balanced.sink_blocks == 2
    assert balanced.local_blocks == 8
    assert balanced.skip_first_n_attn_layers == 2
    assert balanced.top_p == pytest.approx(0.98)
    assert balanced.cpu_offload is False

    # Alias consumer_24gb maps identically to balanced.
    assert OpenDBSAConfig.preset("consumer_24gb") == balanced

    equal8k = OpenDBSAConfig.preset("equal8k_fast")
    assert equal8k.block_n == 64
    assert equal8k.top_k_blocks == 118
    assert equal8k.bulk_block_n == 64
    assert equal8k.bulk_top_k == 118
    assert equal8k.sink_blocks == 2
    assert equal8k.local_blocks == 8
    assert equal8k.skip_first_n_attn_layers == 0
    assert equal8k.top_p is None

    recall = OpenDBSAConfig.preset("recall_fine")
    assert recall.block_n == 8
    assert recall.top_k_blocks == 512
    assert recall.bulk_block_n == 64
    assert recall.bulk_top_k == 32
    assert recall.sink_blocks == 16
    assert recall.local_blocks == 64
    assert recall.skip_first_n_attn_layers == 0
    assert recall.top_p is None

    offload = OpenDBSAConfig.preset("cpu_offload_1m")
    assert offload.block_n == balanced.block_n
    assert offload.top_k_blocks == balanced.top_k_blocks
    assert offload.bulk_block_n == balanced.bulk_block_n
    assert offload.bulk_top_k == balanced.bulk_top_k
    assert offload.sink_blocks == balanced.sink_blocks
    assert offload.local_blocks == balanced.local_blocks
    assert offload.skip_first_n_attn_layers == balanced.skip_first_n_attn_layers
    assert offload.top_p == pytest.approx(0.98)
    assert offload.cpu_offload is True
    assert offload.gpu_index_max_len == 262144

    # Field overrides apply without mutating OPEN_DBSA_PRESETS; registries are immutable.
    from actuator.adapters.trl.fastpath.sparse_attn import _OPEN_DBSA_PRESET_ALIASES

    custom = OpenDBSAConfig.preset("balanced", top_p=0.95, min_sparse_len=2048)
    assert custom.top_p == pytest.approx(0.95)
    assert custom.min_sparse_len == 2048
    assert custom.block_n == 64
    assert OPEN_DBSA_PRESETS["balanced"]["top_p"] == pytest.approx(0.98)

    with pytest.raises(TypeError):
        OPEN_DBSA_PRESETS["custom"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        OPEN_DBSA_PRESETS["balanced"]["top_p"] = 0.5  # type: ignore[index]
    with pytest.raises(TypeError):
        _OPEN_DBSA_PRESET_ALIASES["alias"] = "balanced"  # type: ignore[index]

    # Unknown presets fail loudly with available preset names.
    with pytest.raises(ValueError, match="balanced.*equal8k_fast.*recall_fine.*cpu_offload_1m"):
        OpenDBSAConfig.preset("does_not_exist")
    with pytest.raises(ValueError, match="Unknown Open-DBSA preset"):
        OpenDBSAConfig.preset("")

    # Unknown overrides fail with TypeError; invalid field values fail with ValueError.
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        OpenDBSAConfig.preset("balanced", nonexistent_knob=123)
    with pytest.raises(ValueError, match="top_p"):
        OpenDBSAConfig.preset("balanced", top_p=1.5)




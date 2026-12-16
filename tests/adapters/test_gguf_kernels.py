"""Unit tests for clean-room packed-GGUF kernels, loader, PEFT LoRA, chunked loss & DeepSeek-V4.1.

Runs 100% on CPU (fast, tiny synthetic shapes — never loads >1B models on local machines).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F
from torch import nn

from actuator.adapters.trl.fastpath.gguf_archs import (
    is_frozen_table_tensor,
    map_gguf_tensor_to_hf,
)
from actuator.adapters.trl.fastpath.gguf_formats import (
    GGML_FORMATS,
    GGML_TYPE_F8_E4M3_B32,
    dequantize_blocks_torch,
    dequantize_tensor_torch,
    get_ggml_format,
    get_iq_lut,
    packed_byte_shape,
    quantize_blocks_torch,
)
from actuator.adapters.trl.fastpath.gguf_kernels import (
    clear_scratch_cache,
    gguf_grouped_mm,
    recompute_weight_cache,
)
from actuator.adapters.trl.fastpath.gguf_packed import (
    ActuatorGGUFExpertParam,
    ActuatorGGUFLinear,
    ActuatorGGUFLoraLayer,
    ActuatorGGUFOutputHead,
    is_gguf_linear,
    is_gguf_output_head,
    load_gguf_model_config,
    load_gguf_tokenizer,
    load_packed_gguf_model,
    register_peft_gguf_dispatch,
)
from actuator.adapters.trl.fastpath.loss import _head_problem, packed_chunked_causal_lm_loss
from actuator.adapters.trl.models.deepseek_v41 import (
    DeepseekV41Config,
    DeepseekV41ForCausalLM,
    register_deepseek_v41,
)
from actuator.compress._gguf_contracts import (
    is_packed_expert_param,
    packed_expert_compute_dtype,
    packed_expert_logical_shape,
)
from actuator.compress._gguf_io import (
    GGUF_VALUE_ARRAY,
    GGUF_VALUE_FLOAT_32,
    GGUF_VALUE_STRING,
    GGUF_VALUE_UNSIGNED_32,
    GGUFKVEntry,
    encode_kv_value,
    write_gguf_atomic,
)
from actuator.errors import ActuatorRefusal

# ---------------------------------------------------------------------------
# 1. Exact GGML format specs & analytical dequantization math
# ---------------------------------------------------------------------------


def test_ggml_format_table_coverage() -> None:
    required = (
        "f32", "f16", "bf16", "f8_e4m3", "f8_e4m3_b32",
        "q4_0", "q4_1", "q5_0", "q5_1", "q8_0",
        "q2_k", "q3_k", "q4_k", "q5_k", "q6_k",
        "iq2_xxs", "iq2_xs", "iq3_xxs", "iq1_s", "iq4_nl",
        "iq3_s", "iq2_s", "iq4_xs", "iq1_m",
        "tq1_0", "tq2_0", "mxfp4", "nvfp4", "q1_0", "q2_0", "ptq1_0",
    )
    for name in required:
        spec = get_ggml_format(name)
        assert spec.block_size >= 1
        assert spec.block_bytes >= 1
        assert GGML_FORMATS[spec.type_id] == spec
    assert get_ggml_format("f8_e4m3_b32").block_size == 32
    assert get_ggml_format("f8_e4m3_b32").block_bytes == 33


def test_dequant_q4_0_and_q8_0_roundtrip_and_exact_bits() -> None:
    # Exact analytical Q4_0 block: d = 0.5, nibbles: low=9 (+1), high=6 (-2)
    d_bytes = struct.pack("<e", 0.5)
    qs_bytes = bytes([9 | (6 << 4)] * 16)
    raw = torch.tensor(list(d_bytes + qs_bytes), dtype=torch.uint8).unsqueeze(0)
    dec = dequantize_blocks_torch(raw, "q4_0")
    assert dec.shape == (1, 32)
    assert torch.allclose(dec[0, :16], torch.full((16,), 0.5))
    assert torch.allclose(dec[0, 16:], torch.full((16,), -1.0))

    # Exact Q8_0 roundtrip
    torch.manual_seed(0)
    x = torch.randn(4, 64)
    packed = quantize_blocks_torch(x, "q8_0")
    assert tuple(packed.shape) == packed_byte_shape((4, 64), "q8_0")
    rec = dequantize_tensor_torch(packed, "q8_0", (4, 64))
    assert (rec - x).abs().max().item() < 0.05


def test_dequant_k_quants_and_i_quants_exact_math() -> None:
    # Q4_K: 1 super-block (144B), d=1.0, dmin=0.5, all scales=2, all mins=1, all nibbles=5
    # Value = (d * sc) * q - (dmin * m) = (1.0 * 2) * 5 - (0.5 * 1) = 9.5
    d_b = struct.pack("<e", 1.0)
    dm_b = struct.pack("<e", 0.5)
    # scales[0..3]=2 (sc[0..3]=2, top2=0), scales[4..7]=1 (m[0..3]=1, top2=0),
    # scales[8..11]= (2 | (1 << 4)) = 0x12 (sc[4..7]=2, m[4..7]=1)
    scales_b = bytes([2, 2, 2, 2, 1, 1, 1, 1, 0x12, 0x12, 0x12, 0x12])
    qs_b = bytes([0x55] * 128)
    raw_q4k = torch.tensor(list(d_b + dm_b + scales_b + qs_b), dtype=torch.uint8).unsqueeze(0)
    dec_q4k = dequantize_blocks_torch(raw_q4k, "q4_k")
    assert dec_q4k.shape == (1, 256)
    assert torch.allclose(dec_q4k, torch.full((1, 256), 9.5))

    # Q6_K: 1 super-block (210B), ql=0x22 (low=2, hi=2), qh=0xFF (all 2-bit hi=3 -> q=2|(3<<4)=50 -> 50-32=18)
    # scales=int8(2), d=0.25 -> val = 0.25 * 2 * 18 = 9.0
    raw_q6k = torch.tensor(
        list(bytes([0x22] * 128) + bytes([0xFF] * 64) + bytes([2] * 16) + struct.pack("<e", 0.25)),
        dtype=torch.uint8,
    ).unsqueeze(0)
    dec_q6k = dequantize_blocks_torch(raw_q6k, "q6_k")
    assert torch.allclose(dec_q6k, torch.full((1, 256), 9.0))

    # Q2_K: 84B, scales=0x12 (sc=2, m=1), qs=0xFF (all 2-bit=3), d=2.0, dmin=1.0 -> 2*2*3 - 1*1 = 11.0
    raw_q2k = torch.tensor(
        list(bytes([0x12] * 16) + bytes([0xFF] * 64) + struct.pack("<ee", 2.0, 1.0)),
        dtype=torch.uint8,
    ).unsqueeze(0)
    dec_q2k = dequantize_blocks_torch(raw_q2k, "q2_k")
    assert torch.allclose(dec_q2k, torch.full((1, 256), 11.0))

    # Q3_K: 110B, hmask=0xFF (qh_bit=1 -> offset=0), qs=0x55 (all 2-bit=1),
    # scales: lsc=0x22 (lo=2, hi=2), hsc=0xAA (all 2-bit=2 -> sc = 2 | (2<<4) = 34 -> 34-32 = +2), d=0.5
    # val = 0.5 * 2 * 1 = 1.0
    raw_q3k = torch.tensor(
        list(bytes([0xFF] * 32) + bytes([0x55] * 64) + bytes([0x22] * 8 + [0xAA] * 4) + struct.pack("<e", 0.5)),
        dtype=torch.uint8,
    ).unsqueeze(0)
    dec_q3k = dequantize_blocks_torch(raw_q3k, "q3_k")
    assert torch.allclose(dec_q3k, torch.full((1, 256), 1.0))

    # IQ4_NL: 18B, d=0.5, all nibbles=9 -> kvalues[9]=13 -> 6.5
    raw_iq4nl = torch.tensor(list(struct.pack("<e", 0.5) + bytes([0x99] * 16)), dtype=torch.uint8).unsqueeze(0)
    dec_iq4nl = dequantize_blocks_torch(raw_iq4nl, "iq4_nl")
    assert torch.allclose(dec_iq4nl, torch.full((1, 32), 6.5))

    # IQ4_XS: 136B, d=0.5, scales_h=0xAAAA (each 2-bit=2), scales_l=0x22 (each 4-bit=2 -> sc=34 -> +2),
    # qs=0x88 (nibble=8 -> kvalues[8]=1) -> val = 0.5 * 2 * 1 = 1.0
    raw_iq4xs = torch.tensor(
        list(struct.pack("<eH", 0.5, 0xAAAA) + bytes([0x22] * 4) + bytes([0x88] * 128)),
        dtype=torch.uint8,
    ).unsqueeze(0)
    dec_iq4xs = dequantize_blocks_torch(raw_iq4xs, "iq4_xs")
    assert torch.allclose(dec_iq4xs, torch.full((1, 256), 1.0))

    # IQ1_S: 50B, d=1.0, qs=0 (grid idx 0), qh=0 (scale=1, delta=+0.125)
    raw_iq1s = torch.tensor(list(struct.pack("<e", 1.0) + bytes([0] * 48)), dtype=torch.uint8).unsqueeze(0)
    dec_iq1s = dequantize_blocks_torch(raw_iq1s, "iq1_s")
    expected_row = get_iq_lut("iq1_s_grid")[0] + 0.125
    assert torch.allclose(dec_iq1s[0, :8], expected_row)

    # IQ2_XXS: 66B, d=2.0, all qs=0 -> db = 2.0 * 0.5 * 0.25 = 0.25, sign=0 -> +1, grid[0]
    raw_iq2xxs = torch.tensor(list(struct.pack("<e", 2.0) + bytes([0] * 64)), dtype=torch.uint8).unsqueeze(0)
    dec_iq2xxs = dequantize_blocks_torch(raw_iq2xxs, "iq2_xxs")
    assert torch.allclose(dec_iq2xxs[0, :8], 0.25 * get_iq_lut("iq2_xxs_grid")[0])

    # MXFP4: 17B, e=128 (e8m0_to_fp32_half(128) = 1.0), qs=0x32 (lo=2->kval=2, hi=3->kval=3)
    raw_mxfp4 = torch.tensor([128] + [0x32] * 16, dtype=torch.uint8).unsqueeze(0)
    dec_mxfp4 = dequantize_blocks_torch(raw_mxfp4, "mxfp4")
    assert torch.allclose(dec_mxfp4[0, :16], torch.full((16,), 2.0))
    assert torch.allclose(dec_mxfp4[0, 16:], torch.full((16,), 3.0))

    # F8_E4M3_B32: 33B, e=128 (scale=2.0), code=0x38 (exp=7, man=0 -> 1.0) -> val = 2.0
    raw_fp8 = torch.tensor([128] + [0x38] * 32, dtype=torch.uint8).unsqueeze(0)
    dec_fp8 = dequantize_blocks_torch(raw_fp8, GGML_TYPE_F8_E4M3_B32)
    assert torch.allclose(dec_fp8, torch.full((1, 32), 2.0))

    # Smoke-test every remaining quantized format produces finite values of right shape
    for fmt in ("q4_1", "q5_0", "q5_1", "q5_k", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_m", "tq1_0", "tq2_0", "ptq1_0", "nvfp4", "q1_0", "q2_0", "f8_e4m3"):
        spec = get_ggml_format(fmt)
        zeros = torch.zeros((2, spec.block_bytes), dtype=torch.uint8)
        out = dequantize_blocks_torch(zeros, fmt)
        assert out.shape == (2, spec.block_size)
        assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# 2. Autograd forward/backward finite-difference checks (Linear, Fused Slice, MoE, Loss)
# ---------------------------------------------------------------------------


def test_actuator_gguf_linear_autograd_and_fused_slice() -> None:
    torch.manual_seed(42)
    w_ref = torch.randn(48, 64, dtype=torch.float32) * 0.2
    packed = quantize_blocks_torch(w_ref, "q8_0")
    w_dec = dequantize_tensor_torch(packed, "q8_0", (48, 64), dtype=torch.float32)
    bias = torch.randn(48, dtype=torch.float32) * 0.1

    lin = ActuatorGGUFLinear(64, 48, "q8_0", packed, bias=bias, compute_dtype=torch.float32)
    assert is_gguf_linear(lin)
    assert not is_gguf_output_head(lin)
    assert lin.weight.dtype == torch.uint8
    assert not lin.weight.requires_grad

    x = torch.randn(3, 5, 64, dtype=torch.float32, requires_grad=True)
    with recompute_weight_cache():
        y_cached = lin(x)
        assert y_cached.shape == (3, 5, 48)
    grad_out = torch.randn_like(y_cached)
    y = lin(x)
    y.backward(grad_out)

    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = F.linear(x_ref, w_dec, bias)
    y_ref.backward(grad_out)

    assert torch.allclose(y.detach(), y_ref.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)

    # Finite-difference check on fused row slice [16:48]
    lin_slice = ActuatorGGUFLinear(
        64, 48, "q8_0", packed, compute_dtype=torch.float32, row_offset=16, row_count=32
    )
    assert lin_slice.out_features == 32
    xs = torch.randn(2, 64, dtype=torch.float32, requires_grad=True)
    g = torch.randn(2, 32, dtype=torch.float32)
    ys = lin_slice(xs)
    ys.backward(g)
    eps = 1e-3
    num_grad = torch.zeros_like(xs)
    for i in range(2):
        for j in range(0, 64, 8):
            xp = xs.detach().clone()
            xm = xs.detach().clone()
            xp[i, j] += eps
            xm[i, j] -= eps
            fp = (lin_slice(xp) * g).sum()
            fm = (lin_slice(xm) * g).sum()
            num_grad[i, j] = (fp - fm) / (2 * eps)
            assert abs(num_grad[i, j].item() - xs.grad[i, j].item()) < 2e-3
    clear_scratch_cache()


def test_gguf_grouped_mm_and_expert_protocol() -> None:
    torch.manual_seed(7)
    num_e, out_d, in_d = 6, 32, 64
    w_raw = torch.randn(num_e, out_d, in_d, dtype=torch.float32) * 0.2
    packed = quantize_blocks_torch(w_raw, "q4_0")
    param = ActuatorGGUFExpertParam(
        packed,
        ggml_type="q4_0",
        logical_shape=(num_e, out_d, in_d),
        compute_dtype=torch.float32,
    )
    assert is_packed_expert_param(param)
    assert packed_expert_logical_shape(param) == (num_e, out_d, in_d)
    assert packed_expert_compute_dtype(param) == torch.float32

    # Active-expert-only counts: experts 1 and 4 have 0 tokens
    counts = torch.tensor([3, 0, 2, 1, 0, 4], dtype=torch.int32)
    x = torch.randn(10, in_d, dtype=torch.float32, requires_grad=True)
    y = gguf_grouped_mm(x, param.data, counts, "q4_0", (num_e, out_d, in_d), compute_dtype=torch.float32)
    g = torch.randn_like(y)
    y.backward(g)

    # Exact reference
    w_dec = param.dequantize(torch.float32)
    x_ref = x.detach().clone().requires_grad_(True)
    parts = []
    pos = 0
    for e_idx, c in enumerate(counts.tolist()):
        if c > 0:
            parts.append(x_ref[pos : pos + c] @ w_dec[e_idx].t())
            pos += c
    y_ref = torch.cat(parts, dim=0)
    y_ref.backward(g)

    assert torch.allclose(y.detach(), y_ref.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)


def test_packed_chunked_causal_lm_loss_and_head_guard() -> None:
    torch.manual_seed(11)
    vocab, hidden = 128, 64
    w_raw = torch.randn(vocab, hidden, dtype=torch.float32) * 0.2
    packed = quantize_blocks_torch(w_raw, "q8_0")
    head = ActuatorGGUFOutputHead(hidden, vocab, "q8_0", packed, compute_dtype=torch.float32)
    assert is_gguf_output_head(head)

    # _head_problem must reject packed GGUF / uint8 heads cleanly
    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_model = nn.Identity()
            self.lm_head = head

    problem = _head_problem(_DummyModel(), "fallback")
    assert problem is not None
    assert "ActuatorGGUFOutputHead" in problem

    # Exact loss & dH gradient parity vs full-logits F.cross_entropy (with ignore_index & softcap)
    w_dec = head.dequantize(torch.float32)
    h = torch.randn(2, 9, hidden, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, vocab, (2, 9))
    labels[:, :2] = -100
    labels[1, 5] = -100

    for softcap in (0.0, 15.0):
        h_p = h.detach().clone().requires_grad_(True)
        loss_packed = packed_chunked_causal_lm_loss(head, h_p, labels, chunk_size=3, softcap=softcap)
        loss_packed.backward()

        h_r = h.detach().clone().requires_grad_(True)
        logits = F.linear(h_r[:, :-1, :], w_dec)
        if softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        loss_ref = F.cross_entropy(logits.reshape(-1, vocab), labels[:, 1:].reshape(-1), ignore_index=-100)
        loss_ref.backward()

        assert torch.allclose(loss_packed.detach(), loss_ref.detach(), atol=1e-5, rtol=1e-5)
        assert torch.allclose(h_p.grad, h_r.grad, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. PEFT ActuatorGGUFLoraLayer dispatch, float adapters & disable/enable toggle
# ---------------------------------------------------------------------------


def test_peft_gguf_lora_layer_and_disable_enable() -> None:
    from peft import LoraConfig, get_peft_model

    register_peft_gguf_dispatch()
    torch.manual_seed(19)
    packed_q = quantize_blocks_torch(torch.randn(32, 64) * 0.2, "q4_0")
    packed_o = quantize_blocks_torch(torch.randn(64, 32) * 0.2, "q8_0")

    class _TinyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = ActuatorGGUFLinear(64, 32, "q4_0", packed_q, compute_dtype=torch.float32)
            self.o_proj = ActuatorGGUFLinear(32, 64, "q8_0", packed_o, compute_dtype=torch.float32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.o_proj(F.silu(self.q_proj(x)))

    net = _TinyNet()
    x = torch.randn(2, 4, 64)
    with torch.no_grad():
        base_out = net(x).clone()

    cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "o_proj"])
    peft_net = get_peft_model(net, cfg)
    q_mod = peft_net.base_model.model.q_proj
    assert isinstance(q_mod, ActuatorGGUFLoraLayer)
    assert q_mod.lora_A["default"].weight.dtype == torch.float32
    assert q_mod.lora_B["default"].weight.dtype == torch.float32
    assert q_mod.base_layer.weight.dtype == torch.uint8
    assert not q_mod.base_layer.weight.requires_grad

    # Perturb lora_B away from zero so adapter changes output
    with torch.no_grad():
        q_mod.lora_B["default"].weight.fill_(0.05)

    out_enabled = peft_net(x)
    assert not torch.allclose(out_enabled, base_out, atol=1e-4)

    with peft_net.disable_adapter():
        out_disabled = peft_net(x)
    assert torch.allclose(out_disabled, base_out, atol=1e-6)

    # Re-enabled and differentiable
    out_again = peft_net(x)
    out_again.pow(2).mean().backward()
    assert q_mod.lora_A["default"].weight.grad is not None
    assert q_mod.lora_A["default"].weight.grad.abs().sum().item() > 0.0
    assert q_mod.lora_B["default"].weight.grad is not None
    assert q_mod.lora_B["default"].weight.grad.abs().sum().item() > 0.0

    # Refuses merge() and base-mutating init
    with pytest.raises(ActuatorRefusal):
        q_mod.merge()
    with pytest.raises(ActuatorRefusal):
        ActuatorGGUFLoraLayer(
            ActuatorGGUFLinear(64, 32, "q4_0", packed_q, compute_dtype=torch.float32),
            "bad",
            config=LoraConfig(r=4, init_lora_weights="pissa"),
            r=4,
            lora_alpha=8,
        )


# ---------------------------------------------------------------------------
# 4. Synthetic GGUF -> load_gguf_model_config -> load_gguf_tokenizer -> load_packed_gguf_model
# ---------------------------------------------------------------------------


def _kv_str(key: str, val: str) -> GGUFKVEntry:
    return GGUFKVEntry(key, GGUF_VALUE_STRING, encode_kv_value(GGUF_VALUE_STRING, val))


def _kv_u32(key: str, val: int) -> GGUFKVEntry:
    return GGUFKVEntry(key, GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, val))


def _kv_f32(key: str, val: float) -> GGUFKVEntry:
    return GGUFKVEntry(key, GGUF_VALUE_FLOAT_32, encode_kv_value(GGUF_VALUE_FLOAT_32, val))


def _kv_str_arr(key: str, vals: list[str]) -> GGUFKVEntry:
    return GGUFKVEntry(key, GGUF_VALUE_ARRAY, encode_kv_value(GGUF_VALUE_ARRAY, (GGUF_VALUE_STRING, vals)))


def _kv_u32_arr(key: str, vals: list[int]) -> GGUFKVEntry:
    return GGUFKVEntry(key, GGUF_VALUE_ARRAY, encode_kv_value(GGUF_VALUE_ARRAY, (GGUF_VALUE_UNSIGNED_32, vals)))


def _build_synthetic_llama_gguf(path: Path, *, fused_gate_up: bool = False) -> Path:
    torch.manual_seed(123)
    vocab, h, inter, n_layers, n_heads = 64, 64, 128, 2, 4
    tokens = ["<unk>", "<s>", "</s>", "<pad>"] + [f"tok{i}" for i in range(4, vocab)]
    token_types = [3, 3, 3, 3] + [1] * (vocab - 4)
    kvs = [
        _kv_str("general.architecture", "llama"),
        _kv_u32("llama.vocab_size", vocab),
        _kv_u32("llama.embedding_length", h),
        _kv_u32("llama.feed_forward_length", inter),
        _kv_u32("llama.block_count", n_layers),
        _kv_u32("llama.attention.head_count", n_heads),
        _kv_u32("llama.attention.head_count_kv", n_heads),
        _kv_u32("llama.context_length", 128),
        _kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
        _kv_f32("llama.rope.freq_base", 10000.0),
        _kv_str("tokenizer.ggml.model", "gpt2"),
        _kv_str_arr("tokenizer.ggml.tokens", tokens),
        _kv_str_arr("tokenizer.ggml.merges", []),
        _kv_u32_arr("tokenizer.ggml.token_type", token_types),
        _kv_u32("tokenizer.ggml.bos_token_id", 1),
        _kv_u32("tokenizer.ggml.eos_token_id", 2),
        _kv_u32("tokenizer.ggml.pad_token_id", 3),
        _kv_u32("tokenizer.ggml.unk_token_id", 0),
        _kv_str("tokenizer.chat_template", "{% for m in messages %}{{ m.content }}{% endfor %}"),
    ]

    def _f32_bytes(t: torch.Tensor) -> bytes:
        return t.contiguous().to(torch.float32).view(torch.uint8).numpy().tobytes()

    def _q8_bytes(t: torch.Tensor) -> bytes:
        return quantize_blocks_torch(t, "q8_0").numpy().tobytes()

    def _q4_bytes(t: torch.Tensor) -> bytes:
        return quantize_blocks_torch(t, "q4_0").numpy().tobytes()

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (h, vocab), 0, _f32_bytes(torch.randn(vocab, h) * 0.1)),
        ("output_norm.weight", (h,), 0, _f32_bytes(torch.ones(h))),
        ("output.weight", (h, vocab), 8, _q8_bytes(torch.randn(vocab, h) * 0.1)),
    ]
    for i in range(n_layers):
        tensors.extend(
            [
                (f"blk.{i}.attn_norm.weight", (h,), 0, _f32_bytes(torch.ones(h))),
                (f"blk.{i}.ffn_norm.weight", (h,), 0, _f32_bytes(torch.ones(h))),
                (f"blk.{i}.attn_q.weight", (h, h), 2, _q4_bytes(torch.randn(h, h) * 0.1)),
                (f"blk.{i}.attn_k.weight", (h, h), 2, _q4_bytes(torch.randn(h, h) * 0.1)),
                (f"blk.{i}.attn_v.weight", (h, h), 2, _q4_bytes(torch.randn(h, h) * 0.1)),
                (f"blk.{i}.attn_output.weight", (h, h), 8, _q8_bytes(torch.randn(h, h) * 0.1)),
                (f"blk.{i}.ffn_down.weight", (inter, h), 2, _q4_bytes(torch.randn(h, inter) * 0.1)),
            ]
        )
        if fused_gate_up:
            tensors.append(
                (f"blk.{i}.ffn_gate_up.weight", (h, 2 * inter), 2, _q4_bytes(torch.randn(2 * inter, h) * 0.1))
            )
        else:
            tensors.extend(
                [
                    (f"blk.{i}.ffn_gate.weight", (h, inter), 2, _q4_bytes(torch.randn(inter, h) * 0.1)),
                    (f"blk.{i}.ffn_up.weight", (h, inter), 2, _q4_bytes(torch.randn(inter, h) * 0.1)),
                ]
            )

    return write_gguf_atomic(path, version=3, kv_entries=kvs, tensors=tensors)


def test_end_to_end_synthetic_gguf_load_tokenizer_and_forward(tmp_path: Path) -> None:
    gguf_path = _build_synthetic_llama_gguf(tmp_path / "tiny-llama.gguf", fused_gate_up=True)

    cfg = load_gguf_model_config(gguf_path)
    assert cfg.model_type == "llama"
    assert cfg.hidden_size == 64
    assert cfg.num_hidden_layers == 2
    assert cfg.vocab_size == 64

    tok = load_gguf_tokenizer(gguf_path)
    assert tok.bos_token == "<s>"
    assert tok.eos_token == "</s>"
    assert tok.chat_template is not None
    encoded = tok.encode("tok5", add_special_tokens=False)
    assert len(encoded) >= 1

    model, manifest, tier_specs = load_packed_gguf_model(
        gguf_path, device="cpu", compute_dtype=torch.float32
    )
    assert manifest.architecture == "llama"
    assert len(manifest.fused_slices) == 2
    assert manifest.fused_slices[0].gguf_tensor == "blk.0.ffn_gate_up.weight"
    assert manifest.fused_slices[0].row_offsets == (0, 128)
    assert manifest.fused_slices[0].row_counts == (128, 128)
    assert is_gguf_output_head(model.lm_head)
    assert is_gguf_linear(model.model.layers[0].self_attn.q_proj)
    assert is_gguf_linear(model.model.layers[0].mlp.gate_proj)
    assert is_gguf_linear(model.model.layers[0].mlp.up_proj)
    assert all(p.device.type != "meta" for p in model.parameters())
    assert len(tier_specs) > 0

    input_ids = torch.tensor([[1, 5, 6, 7, 2]], dtype=torch.long)
    out = model(input_ids=input_ids, use_cache=False)
    assert out.logits.shape == (1, 5, 64)
    assert torch.isfinite(out.logits).all()

    # Check offload_layers=1 places layer 1 on RAM and sets offloaded guard
    model_off, _, specs_off = load_packed_gguf_model(
        gguf_path, device="cpu", compute_dtype=torch.float32, offload_layers=1
    )
    assert getattr(model_off, "_actuator_offloaded", False) is True
    assert any(s.layer_index == 1 and s.tier == "ram" for s in specs_off)
    assert any(s.layer_index == 0 and s.tier == "vram" for s in specs_off)


# ---------------------------------------------------------------------------
# 5. DeepSeek-V4.1 meta skeleton, tiny forward/backward & GGUF mapping
# ---------------------------------------------------------------------------


def test_deepseek_v41_config_meta_skeleton_and_tiny_forward_backward() -> None:
    register_deepseek_v41()

    # Full DeepSeek-V4.1-Flash-1214 nested text_config parses cleanly and builds on meta with 0 RAM
    full_cfg = DeepseekV41Config(
        text_config={
            "vocab_size": 129280,
            "hidden_size": 5120,
            "moe_intermediate_size": 2304,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "n_routed_experts": 384,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "hc_mult": 4,
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [384006168, 384016682],
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
        }
    )
    assert full_cfg.hidden_size == 5120
    assert full_cfg.n_routed_experts == 384
    assert full_cfg.engram_layer_ids == [1, 14]
    with torch.device("meta"):
        meta_model = DeepseekV41ForCausalLM(full_cfg)
    assert len(meta_model.model.layers) == 40
    assert meta_model.model.layers[1].engram is not None
    assert meta_model.model.layers[14].engram is not None
    assert meta_model.model.layers[0].engram is None
    assert meta_model.model.layers[2].self_attn.compressor is not None
    assert meta_model.model.layers[2].self_attn.indexer is not None
    assert tuple(meta_model.model.layers[0].mlp.experts.gate_proj.shape) == (384, 2304, 5120)

    # Tiny concrete forward + backward on CPU (including compressed KV + DSA indexer + mHC + MoE)
    torch.manual_seed(99)
    tiny_cfg = DeepseekV41Config(
        vocab_size=64,
        hidden_size=32,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        head_dim=16,
        qk_rope_head_dim=8,
        q_lora_rank=16,
        o_lora_rank=8,
        o_groups=2,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        sliding_window=8,
        compress_ratios=[0, 2],
        kv_source_layer_ids=[1],
        index_source_layer_ids=[1],
        index_n_heads=2,
        index_head_dim=8,
        index_topk=4,
        hc_mult=2,
        hc_sinkhorn_iters=4,
        engram_layer_ids=[1],
        engram_max_ngram_size=2,
        engram_n_heads=2,
        engram_head_dim=8,
    )
    model = DeepseekV41ForCausalLM(tiny_cfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.02)
            else:
                p.zero_()
        for layer in model.model.layers:
            layer.input_layernorm.weight.fill_(1.0)
            layer.post_attention_layernorm.weight.fill_(1.0)
            layer.hc_attn_scale.fill_(1.0)
            layer.hc_ffn_scale.fill_(1.0)
        model.model.norm.weight.fill_(1.0)

    ids = torch.randint(0, 64, (2, 6))
    out = model(input_ids=ids, labels=ids, use_cache=False)
    assert out.loss is not None
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert model.model.layers[0].self_attn.wq_a.weight.grad is not None

    # Verify Qwen4Exp & DeepSeek-V4.1 GGUF tensor mappings
    q4_fused = map_gguf_tensor_to_hf("blk.0.attn_qkv_gate.weight", "qwen4exp")
    assert q4_fused is not None and q4_fused.is_fused
    assert q4_fused.hf_targets == ("model.layers.0.linear_attn.in_proj_qkv", "model.layers.0.linear_attn.in_proj_z")

    q4_ssm = map_gguf_tensor_to_hf("blk.0.ssm_beta_alpha.weight", "qwen4exp")
    assert q4_ssm is not None and q4_ssm.is_fused
    assert q4_ssm.hf_targets == ("model.layers.0.linear_attn.in_proj_b", "model.layers.0.linear_attn.in_proj_a")

    q4_hc = map_gguf_tensor_to_hf("blk.0.hc_attn_down_inject.weight", "qwen4exp")
    assert q4_hc is not None and q4_hc.is_fused

    assert is_frozen_table_tensor("per_layer_token_embd.weight", "qwen4exp")
    assert is_frozen_table_tensor("per_layer_token_embd.weight", "deepseek41")

    ds_exp = map_gguf_tensor_to_hf("blk.3.ffn_gate_exps.weight", "deepseek41")
    assert ds_exp is not None and ds_exp.is_expert_stack
    assert ds_exp.hf_targets == ("model.layers.3.mlp.experts.gate_proj",)


def test_synthetic_deepseek_v41_gguf_end_to_end_load_and_peft(tmp_path: Path) -> None:
    """Write a packed DeepSeek-V4.1 GGUF -> load zero-inflation -> PEFT LoRA -> chunked loss backward."""
    from peft import LoraConfig, get_peft_model

    register_deepseek_v41()
    register_peft_gguf_dispatch()
    torch.manual_seed(77)

    vocab, h, moe_inter, n_layers, n_heads = 64, 64, 32, 2, 4
    head_dim, rope_dim, q_lora, o_lora, o_groups = 32, 8, 32, 16, 2
    n_experts, n_used, hc_mult = 4, 2, 2
    mix_hc = (2 + hc_mult) * hc_mult
    hc_dim = hc_mult * h
    group_in = (n_heads * head_dim) // o_groups

    tokens = ["<bos>", "<eos>", "<pad>"] + [f"w{i}" for i in range(3, vocab)]
    kvs = [
        _kv_str("general.architecture", "deepseek41"),
        _kv_u32("deepseek41.vocab_size", vocab),
        _kv_u32("deepseek41.embedding_length", h),
        _kv_u32("deepseek41.expert_feed_forward_length", moe_inter),
        _kv_u32("deepseek41.block_count", n_layers),
        _kv_u32("deepseek41.attention.head_count", n_heads),
        _kv_u32("deepseek41.attention.head_count_kv", 1),
        _kv_u32("deepseek41.attention.key_length", head_dim),
        _kv_u32("deepseek41.rope.dimension_count", rope_dim),
        _kv_u32("deepseek41.attention.q_lora_rank", q_lora),
        _kv_u32("deepseek41.attention.o_lora_rank", o_lora),
        _kv_u32("deepseek41.attention.o_groups", o_groups),
        _kv_u32("deepseek41.expert_count", n_experts),
        _kv_u32("deepseek41.expert_used_count", n_used),
        _kv_u32("deepseek41.expert_shared_count", 1),
        _kv_u32("deepseek41.hyper_connection.count", hc_mult),
        _kv_u32("deepseek41.attention.sliding_window", 16),
        _kv_u32_arr("deepseek41.ple.layers", [1]),
        _kv_u32("deepseek41.embedding_length_per_layer_input", 32),
        _kv_u32("deepseek41.ple.ngram_size", 2),
        _kv_u32("deepseek41.ple.heads_per_ngram", 2),
        _kv_str("tokenizer.ggml.model", "gpt2"),
        _kv_str_arr("tokenizer.ggml.tokens", tokens),
        _kv_str_arr("tokenizer.ggml.merges", []),
        _kv_u32("tokenizer.ggml.bos_token_id", 0),
        _kv_u32("tokenizer.ggml.eos_token_id", 1),
        _kv_u32("tokenizer.ggml.pad_token_id", 2),
    ]

    def _f32(t: torch.Tensor) -> bytes:
        return t.contiguous().to(torch.float32).view(torch.uint8).numpy().tobytes()

    def _q4(t: torch.Tensor) -> bytes:
        return quantize_blocks_torch(t, "q4_0").numpy().tobytes()

    def _q8(t: torch.Tensor) -> bytes:
        return quantize_blocks_torch(t, "q8_0").numpy().tobytes()

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (h, vocab), 0, _f32(torch.randn(vocab, h) * 0.05)),
        ("output_norm.weight", (h,), 0, _f32(torch.ones(h))),
        ("output.weight", (h, vocab), 8, _q8(torch.randn(vocab, h) * 0.05)),
        ("per_layer_token_embd.weight", (32, 16), 8, _q8(torch.randn(16, 32) * 0.05)),
    ]
    for i in range(n_layers):
        tensors.extend(
            [
                (f"blk.{i}.attn_norm.weight", (h,), 0, _f32(torch.ones(h))),
                (f"blk.{i}.ffn_norm.weight", (h,), 0, _f32(torch.ones(h))),
                (f"blk.{i}.attn_sinks.weight", (n_heads,), 0, _f32(torch.zeros(n_heads))),
                (f"blk.{i}.attn_q_a.weight", (h, q_lora), 2, _q4(torch.randn(q_lora, h) * 0.05)),
                (f"blk.{i}.attn_q_a_norm.weight", (q_lora,), 0, _f32(torch.ones(q_lora))),
                (f"blk.{i}.attn_q_b.weight", (q_lora, n_heads * head_dim), 2, _q4(torch.randn(n_heads * head_dim, q_lora) * 0.05)),
                (f"blk.{i}.attn_kv.weight", (h, head_dim), 2, _q4(torch.randn(head_dim, h) * 0.05)),
                (f"blk.{i}.attn_kv_a_norm.weight", (head_dim,), 0, _f32(torch.ones(head_dim))),
                (f"blk.{i}.attn_output_a.weight", (group_in, o_lora, o_groups), 2, _q4(torch.randn(o_groups, o_lora, group_in) * 0.05)),
                (f"blk.{i}.attn_output_b.weight", (o_groups * o_lora, h), 2, _q4(torch.randn(h, o_groups * o_lora) * 0.05)),
                (f"blk.{i}.hc_attn_fn.weight", (hc_dim, mix_hc), 0, _f32(torch.zeros(mix_hc, hc_dim))),
                (f"blk.{i}.hc_attn_base.weight", (mix_hc,), 0, _f32(torch.zeros(mix_hc))),
                (f"blk.{i}.hc_attn_scale.weight", (3,), 0, _f32(torch.ones(3))),
                (f"blk.{i}.hc_ffn_fn.weight", (hc_dim, mix_hc), 0, _f32(torch.zeros(mix_hc, hc_dim))),
                (f"blk.{i}.hc_ffn_base.weight", (mix_hc,), 0, _f32(torch.zeros(mix_hc))),
                (f"blk.{i}.hc_ffn_scale.weight", (3,), 0, _f32(torch.ones(3))),
                (f"blk.{i}.ffn_gate_inp.weight", (h, n_experts), 0, _f32(torch.randn(n_experts, h) * 0.05)),
                (f"blk.{i}.exp_probs_b.bias", (n_experts,), 0, _f32(torch.zeros(n_experts))),
                (f"blk.{i}.ffn_gate_exps.weight", (h, moe_inter, n_experts), 2, _q4(torch.randn(n_experts, moe_inter, h) * 0.05)),
                (f"blk.{i}.ffn_up_exps.weight", (h, moe_inter, n_experts), 2, _q4(torch.randn(n_experts, moe_inter, h) * 0.05)),
                (f"blk.{i}.ffn_down_exps.weight", (moe_inter, h, n_experts), 2, _q4(torch.randn(n_experts, h, moe_inter) * 0.05)),
                (f"blk.{i}.ffn_gate_shexp.weight", (h, moe_inter), 2, _q4(torch.randn(moe_inter, h) * 0.05)),
                (f"blk.{i}.ffn_up_shexp.weight", (h, moe_inter), 2, _q4(torch.randn(moe_inter, h) * 0.05)),
                (f"blk.{i}.ffn_down_shexp.weight", (moe_inter, h), 2, _q4(torch.randn(h, moe_inter) * 0.05)),
            ]
        )

    gguf_path = write_gguf_atomic(tmp_path / "ds41-tiny.gguf", version=3, kv_entries=kvs, tensors=tensors)
    model, manifest, tier_specs = load_packed_gguf_model(
        gguf_path, device="cpu", compute_dtype=torch.float32, engram_offload="ssd"
    )
    assert manifest.architecture == "deepseek41"
    assert is_gguf_output_head(model.lm_head)
    assert is_gguf_linear(model.model.layers[0].self_attn.wq_a)
    assert is_packed_expert_param(model.model.layers[0].mlp.experts.gate_proj)
    assert any(s.is_frozen_table and s.tier == "ssd" and s.file_path == str(gguf_path) for s in tier_specs)

    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["wq_a", "wo_b"]))
    ids = torch.randint(0, vocab, (2, 6))
    out = peft_model(input_ids=ids, labels=ids, use_cache=False)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    wq_a = peft_model.base_model.model.model.layers[0].self_attn.wq_a
    assert isinstance(wq_a, ActuatorGGUFLoraLayer)
    assert wq_a.lora_A["default"].weight.grad is not None
    assert wq_a.lora_B["default"].weight.grad is not None


# ---------------------------------------------------------------------------
# 6. Regression tests for chunked loss, packed experts, DeepSeek-V4.1, UE8M0, and offline cache
# ---------------------------------------------------------------------------


def test_packed_loss_metrics_num_items_shift_labels_and_per_token_logps() -> None:
    from actuator.adapters.trl.fastpath.loss import (
        _project_packed_head_tiled,
        packed_chunked_per_token_logps,
    )

    torch.manual_seed(2026)
    vocab, hidden = 96, 64
    w_raw = torch.randn(vocab, hidden, dtype=torch.float32) * 0.2
    packed = quantize_blocks_torch(w_raw, "q8_0")
    head = ActuatorGGUFOutputHead(hidden, vocab, "q8_0", packed, compute_dtype=torch.float32)
    w_dec = head.dequantize(torch.float32)

    h = torch.randn(2, 7, hidden, dtype=torch.float32)
    labels = torch.randint(0, vocab, (2, 7))
    labels[:, 0] = -100
    labels[1, 4] = -100
    shift_labels = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
    num_items = torch.tensor(40, dtype=torch.long)  # simulates grad_accum > 1

    # 1. _project_packed_head_tiled with softcap
    h_2d = h.reshape(-1, hidden)
    tiled = _project_packed_head_tiled(head, h_2d, softcap=12.0, vocab_tile=32)
    ref_logits = 12.0 * torch.tanh(F.linear(h_2d, w_dec) / 12.0)
    torch.testing.assert_close(tiled, ref_logits, rtol=1e-5, atol=1e-5)

    # 2. packed_chunked_causal_lm_loss with shift_labels, num_items_in_batch, softcap, return_metrics=True
    h_p = h.clone().requires_grad_(True)
    loss_p, corr_p, ent_p, valid_p = packed_chunked_causal_lm_loss(
        head,
        h_p,
        shift_labels=shift_labels,
        num_items_in_batch=num_items,
        softcap=12.0,
        chunk_size=4,
        return_metrics=True,
    )
    loss_p.backward()

    h_r = h.clone().requires_grad_(True)
    z_r = 12.0 * torch.tanh(F.linear(h_r, w_dec) / 12.0)
    valid_mask = shift_labels.reshape(-1) != -100
    safe_t = torch.where(valid_mask, shift_labels.reshape(-1), 0)
    log_p_r = F.log_softmax(z_r.reshape(-1, vocab), dim=-1)
    probs_r = log_p_r.exp()
    loss_r = F.cross_entropy(
        z_r.reshape(-1, vocab), shift_labels.reshape(-1), ignore_index=-100, reduction="sum"
    ) / float(num_items.item())
    loss_r.backward()

    corr_r = ((z_r.reshape(-1, vocab).argmax(dim=-1) == safe_t) & valid_mask).float().sum()
    ent_r = (-(probs_r * log_p_r).sum(dim=-1) * valid_mask.float()).sum()

    torch.testing.assert_close(loss_p.detach(), loss_r.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_p.grad, h_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(corr_p, corr_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ent_p, ent_r, rtol=1e-5, atol=1e-5)
    assert int(valid_p.item()) == int(valid_mask.sum().item())

    # 3. packed_chunked_per_token_logps (DPO path with non-uniform per-token weights & entropy)
    h_dpo_p = h.clone().requires_grad_(True)
    logps_p, ent_dpo_p = packed_chunked_per_token_logps(
        head, h_dpo_p, shift_labels, softcap=12.0, chunk_size=3, compute_entropy=True
    )
    assert ent_dpo_p is not None and logps_p.shape == (2, 7) and ent_dpo_p.shape == (2, 7)
    weights = torch.randn(2, 7, dtype=torch.float32)
    (logps_p * weights).sum().backward()

    h_dpo_r = h.clone().requires_grad_(True)
    z_dpo = 12.0 * torch.tanh(F.linear(h_dpo_r, w_dec) / 12.0)
    lp_all = F.log_softmax(z_dpo, dim=-1)
    v_2d = shift_labels != -100
    st_2d = torch.where(v_2d, shift_labels, 0)
    logps_r = torch.where(v_2d, lp_all.gather(-1, st_2d.unsqueeze(-1)).squeeze(-1), 0.0)
    ent_dpo_r = torch.where(v_2d, -(lp_all.exp() * lp_all).sum(dim=-1), 0.0)
    (logps_r * weights).sum().backward()

    torch.testing.assert_close(logps_p.detach(), logps_r.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ent_dpo_p.detach(), ent_dpo_r.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_dpo_p.grad, h_dpo_r.grad, rtol=1e-5, atol=1e-5)


def test_ue8m0_ocp_semantics_and_fp16_lora_dtype_and_grouped_scales() -> None:
    # OCP UE8M0: e==0 -> 2^-127 (NOT 0.0), e==255 -> NaN
    raw_zero = torch.tensor([[0] + [0x38] * 32], dtype=torch.uint8)  # 0x38 == 1.0 in e4m3
    dec_zero = dequantize_blocks_torch(raw_zero, GGML_TYPE_F8_E4M3_B32)
    assert torch.allclose(dec_zero, torch.full((1, 32), 2.0**-127), rtol=0, atol=0)

    raw_nan = torch.tensor([[255] + [0x38] * 32], dtype=torch.uint8)
    dec_nan = dequantize_blocks_torch(raw_nan, GGML_TYPE_F8_E4M3_B32)
    assert torch.isnan(dec_nan).all()

    # ActuatorGGUFLoraLayer keeps trainable LoRA weights in float32 under float16 compute_dtype
    from peft import LoraConfig

    packed_q = quantize_blocks_torch(torch.randn(32, 64) * 0.2, "q4_0")
    lin_fp16 = ActuatorGGUFLinear(64, 32, "q4_0", packed_q, compute_dtype=torch.float16)
    lora_fp16 = ActuatorGGUFLoraLayer(
        lin_fp16, "default", config=LoraConfig(r=4, lora_alpha=8), r=4, lora_alpha=8
    )
    assert lora_fp16.lora_A["default"].weight.dtype == torch.float32
    assert lora_fp16.lora_B["default"].weight.dtype == torch.float32

    # gguf_grouped_mm & dequant_expert_slice with packed_scales + packed_transposed=True
    torch.manual_seed(33)
    num_e, out_d, in_d = 4, 32, 64
    w_raw = torch.randn(num_e, out_d, in_d) * 0.2
    scales = torch.tensor([0.5, 1.5, 2.0, 0.25], dtype=torch.float32)
    packed = quantize_blocks_torch(w_raw, "q8_0")
    p_trans = ActuatorGGUFExpertParam(
        packed,
        ggml_type="q8_0",
        logical_shape=(num_e, in_d, out_d),  # transposed logical shape (E, in, out)
        compute_dtype=torch.float32,
        packed_scales=scales,
        packed_transposed=True,
    )
    assert tuple(p_trans.logical_shape) == (num_e, in_d, out_d)
    assert p_trans.packed_shape == (num_e, out_d, in_d)
    full_dec = p_trans.dequantize(torch.float32)
    assert full_dec.shape == (num_e, in_d, out_d)
    slice_dec = p_trans.dequant_expert_slice([1, 3], torch.float32)
    torch.testing.assert_close(slice_dec, full_dec[[1, 3]], rtol=1e-5, atol=1e-5)

    counts = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
    x = torch.randn(6, in_d, dtype=torch.float32, requires_grad=True)
    y = gguf_grouped_mm(
        x,
        p_trans.data,
        counts,
        "q8_0",
        p_trans.packed_shape,
        compute_dtype=torch.float32,
        weight_scale=p_trans.packed_scales,
    )
    g = torch.randn_like(y)
    y.backward(g)

    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = torch.cat(
        [
            x_ref[0:2] @ full_dec[0],
            x_ref[2:5] @ full_dec[2],
            x_ref[5:6] @ full_dec[3],
        ],
        dim=0,
    )
    y_ref.backward(g)
    torch.testing.assert_close(y.detach(), y_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-5, atol=1e-5)


def test_install_packed_gguf_experts_split_and_fused_with_param_wrapper() -> None:
    from peft import LoraConfig, get_peft_model

    from actuator.adapters.trl.fastpath.gguf_archs import resolve_hf_submodule_for_gguf
    from actuator.adapters.trl.fastpath.gguf_packed import install_packed_gguf_experts
    from actuator.adapters.trl.methods import _packed_param_wrapper

    _packed_param_wrapper()
    torch.manual_seed(55)
    num_e, hidden, inter = 4, 64, 32
    w_gate = torch.randn(num_e, inter, hidden) * 0.1
    w_up = torch.randn(num_e, inter, hidden) * 0.1
    w_down = torch.randn(num_e, hidden, inter) * 0.1

    class _QwenLikeExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_experts = num_e
            self.act_fn = F.silu
            self.gate_up_proj = nn.Parameter(torch.empty(num_e, 2 * inter, hidden, device="meta"))
            self.down_proj = nn.Parameter(torch.empty(num_e, hidden, inter, device="meta"))

    class _Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = _QwenLikeExperts()

        def forward(self, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return self.experts(x, idx, w)

    m = _Wrapper()
    # Verify resolve_hf_submodule_for_gguf resolves split gate_proj / up_proj onto gate_up_proj module
    assert resolve_hf_submodule_for_gguf(m, "experts.gate_proj") == (m.experts, "gate_proj")
    m.experts._parameters.pop("gate_up_proj", None)
    m.experts._actuator_split_gate_up = True
    assert resolve_hf_submodule_for_gguf(m, "experts.up_proj") == (m.experts, "up_proj")

    p_gate = ActuatorGGUFExpertParam(
        quantize_blocks_torch(w_gate, "q8_0"),
        ggml_type="q8_0",
        logical_shape=(num_e, inter, hidden),
        compute_dtype=torch.float32,
    )
    p_up = ActuatorGGUFExpertParam(
        quantize_blocks_torch(w_up, "q8_0"),
        ggml_type="q8_0",
        logical_shape=(num_e, inter, hidden),
        compute_dtype=torch.float32,
    )
    p_down = ActuatorGGUFExpertParam(
        quantize_blocks_torch(w_down, "q8_0"),
        ggml_type="q8_0",
        logical_shape=(num_e, hidden, inter),
        compute_dtype=torch.float32,
    )
    m.experts._parameters["gate_proj"] = p_gate
    m.experts._parameters["up_proj"] = p_up
    m.experts._parameters["down_proj"] = p_down

    rep = install_packed_gguf_experts(m)
    assert rep["active"] is True and rep["modules"] == 1

    peft_m = get_peft_model(
        m, LoraConfig(r=4, lora_alpha=8, target_parameters=["gate_proj", "down_proj"])
    )
    # Perturb lora_B away from zero so LoRA factors actively contribute
    with torch.no_grad():
        for name, p in peft_m.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.05)

    x = torch.randn(5, hidden, dtype=torch.float32, requires_grad=True)
    top_idx = torch.tensor([[0, 2], [1, 3], [2, 0], [3, 1], [0, 3]], dtype=torch.long)
    top_w = torch.softmax(torch.randn(5, 2), dim=-1)
    y = peft_m(x, top_idx, top_w)
    y.pow(2).mean().backward()

    # Verify exact parity against merged dense dequantize() + get_delta_weight()
    gate_w = p_gate.dequantize(torch.float32)
    up_w = p_up.dequantize(torch.float32)
    down_w = p_down.dequantize(torch.float32)
    outer_pw = peft_m.base_model.model.experts
    inner_pw = outer_pw.base_layer
    pw_by_name = {outer_pw.parameter_name: outer_pw, inner_pw.parameter_name: inner_pw}
    down_w = down_w + pw_by_name["down_proj"].get_delta_weight("default").detach()
    gate_w = gate_w + pw_by_name["gate_proj"].get_delta_weight("default").detach()

    y_ref = torch.zeros_like(x)
    for tok in range(5):
        for k in range(2):
            e = int(top_idx[tok, k].item())
            h_e = x[tok : tok + 1].detach()
            g_e = F.linear(h_e, gate_w[e])
            u_e = F.linear(h_e, up_w[e])
            d_e = F.linear(F.silu(g_e) * u_e, down_w[e])
            y_ref[tok] += top_w[tok, k] * d_e[0]
    torch.testing.assert_close(y.detach(), y_ref, rtol=1e-4, atol=1e-4)


def test_deepseek_v41_wo_a_lora_param_wrapper_mask_ckpt_and_uint64_engram() -> None:
    from peft import LoraConfig, get_peft_model

    from actuator.adapters.trl.methods import _packed_param_wrapper

    register_peft_gguf_dispatch()
    _packed_param_wrapper()
    torch.manual_seed(101)

    cfg = DeepseekV41Config(
        vocab_size=64,
        hidden_size=32,
        moe_intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        head_dim=16,
        qk_rope_head_dim=8,
        q_lora_rank=16,
        o_lora_rank=8,
        o_groups=2,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        sliding_window=8,
        compress_ratios=[0, 2, 2],
        kv_source_layer_ids=[1],
        index_source_layer_ids=[1],
        index_n_heads=2,
        index_head_dim=8,
        index_topk=4,
        hc_mult=2,
        hc_sinkhorn_iters=4,
        engram_layer_ids=[1],
        engram_max_ngram_size=3,
        engram_n_heads=2,
        engram_head_dim=8,
        # Unsigned uint64 multipliers > 2^63 - 1
        engram_layer_multipliers=[11400714819323198485, 14029467366897019727, 1609587929392839161],
        engram_head_vocab_sizes=[101, 103, 107, 109],
        engram_head_offsets=[0, 101, 204, 311],
    )
    from actuator.adapters.trl.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41RMSNorm

    model = DeepseekV41ForCausalLM(cfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.1)
            else:
                p.zero_()
        for mod in model.modules():
            if isinstance(mod, DeepseekV41RMSNorm):
                mod.weight.fill_(1.0)
        for layer in model.model.layers:
            layer.hc_attn_scale.fill_(1.0)
            layer.hc_ffn_scale.fill_(1.0)

    # 1. Unsigned uint64 engram hash verification
    ids = torch.tensor([[5, 12, 33, 7, 19, 2]], dtype=torch.long)
    hashes = model.model._compute_engram_hashes(ids)
    assert hashes is not None and hashes.shape == (1, 6, 1, 4)
    assert hashes.dtype == torch.int64
    # Manually verify position 2 (tokens [33, 12, 5]) in unsigned 64-bit Python int math
    mask64 = (1 << 64) - 1
    m0, m1, m2 = cfg.engram_layer_multipliers
    r1 = ((33 * m0) & mask64) ^ ((12 * m1) & mask64)
    r2 = r1 ^ ((5 * m2) & mask64)
    expected_pos2 = [r1 % 101 + 0, r1 % 103 + 101, r2 % 107 + 204, r2 % 109 + 311]
    assert hashes[0, 2, 0].tolist() == expected_pos2

    # 2. attention_mask masks padding tokens cleanly (different output vs unmasked, finite even all-zero)
    mask_full = torch.ones_like(ids)
    mask_pad = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)
    mask_zero = torch.zeros_like(ids)
    with torch.no_grad():
        out_full = model(input_ids=ids, attention_mask=mask_full, use_cache=False).logits
        out_pad = model(input_ids=ids, attention_mask=mask_pad, use_cache=False).logits
        out_zero = model(input_ids=ids, attention_mask=mask_zero, use_cache=False).logits
    assert torch.isfinite(out_pad).all() and torch.isfinite(out_zero).all()
    assert not torch.allclose(out_full[:, 5], out_pad[:, 5], atol=1e-5)

    # 3. Gradient checkpointing with explicit (compress_kv, topk_idxs, index_k) matches uncheckpointed!
    model.train()
    labels = ids.clone()
    out_plain = model(input_ids=ids, labels=labels, use_cache=False)
    out_plain.loss.backward()
    plain_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    model.zero_grad()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    out_ckpt = model(input_ids=ids, labels=labels, use_cache=False)
    out_ckpt.loss.backward()
    torch.testing.assert_close(out_ckpt.loss.detach(), out_plain.loss.detach(), rtol=1e-5, atol=1e-5)
    for n, p in model.named_parameters():
        if n in plain_grads:
            assert p.grad is not None, f"Missing checkpointed grad for {n}"
            torch.testing.assert_close(p.grad, plain_grads[n], rtol=1e-4, atol=1e-4)

    # 4. _actuator_stream_managed skips outer _gradient_checkpointing_func
    def _boom(*_a: object, **_kw: object) -> None:
        raise AssertionError("Outer checkpointing must be skipped for _actuator_stream_managed layers")

    model.model._gradient_checkpointing_func = _boom  # type: ignore[assignment]
    for lyr in model.model.layers:
        lyr._actuator_stream_managed = True
    out_managed = model(input_ids=ids, shift_labels=labels, num_items_in_batch=12, use_cache=False)
    assert out_managed.loss is not None and torch.isfinite(out_managed.loss)
    for lyr in model.model.layers:
        delattr(lyr, "_actuator_stream_managed")
    model.gradient_checkpointing_disable()

    # 5. DeepseekV41Experts ParamWrapper LoRA + wo_a packed/LoRA sliced forward parity
    attn0 = model.model.layers[0].self_attn
    w_wo_a = attn0.wo_a.weight.detach().clone()
    attn0.wo_a = ActuatorGGUFLinear(
        attn0.wo_a.in_features,
        attn0.wo_a.out_features,
        "q8_0",
        quantize_blocks_torch(w_wo_a, "q8_0"),
        compute_dtype=torch.float32,
    )
    peft_ds = get_peft_model(
        model,
        LoraConfig(r=4, lora_alpha=8, target_modules=["wo_a"], target_parameters=["gate_proj"]),
    )
    with torch.no_grad():
        for name, p in peft_ds.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.05)

    # Verify wo_a sliced forward equals full per-group reference
    wo_a_lora = peft_ds.base_model.model.model.layers[0].self_attn.wo_a
    o_in = torch.randn(2, 4, cfg.num_attention_heads, cfg.head_dim)
    y_sliced = peft_ds.base_model.model.model.layers[0].self_attn._project_wo_a(o_in)
    o_g = o_in.reshape(2, 4, cfg.o_groups, -1)
    y_full = torch.cat(
        [wo_a_lora(o_g[:, :, g, :])[..., g * cfg.o_lora_rank : (g + 1) * cfg.o_lora_rank] for g in range(cfg.o_groups)],
        dim=-1,
    )
    torch.testing.assert_close(y_sliced, y_full, rtol=1e-5, atol=1e-5)

    # Verify DeepseekV41Experts ParamWrapper LoRA matches (W + scaling * B @ A)^T
    exp_pw = peft_ds.base_model.model.model.layers[0].mlp.experts
    exp_base = exp_pw.get_base_layer()
    x_exp = torch.randn(4, cfg.hidden_size)
    t_idx = torch.tensor([[0, 1], [2, 3], [1, 2], [3, 0]], dtype=torch.long)
    t_w = torch.full((4, 2), 0.5)
    y_exp = exp_pw(x_exp, t_idx, t_w)
    # Reference using ParamWrapper.get_delta_weight
    gate_eff = exp_base.gate_proj.detach() + exp_pw.get_delta_weight("default").detach()
    y_exp_ref = torch.zeros_like(x_exp)
    for tok in range(4):
        for k in range(2):
            e = int(t_idx[tok, k].item())
            h_e = x_exp[tok : tok + 1]
            g_v = F.linear(h_e, gate_eff[e]).clamp(max=cfg.swiglu_limit)
            u_v = F.linear(h_e, exp_base.up_proj[e]).clamp(min=-cfg.swiglu_limit, max=cfg.swiglu_limit)
            act = F.silu(g_v) * u_v * t_w[tok, k]
            y_exp_ref[tok] += F.linear(act, exp_base.down_proj[e])[0]
    torch.testing.assert_close(y_exp.detach(), y_exp_ref, rtol=1e-4, atol=1e-4)


def test_plan_layer_tiers_and_local_files_only_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    from actuator.adapters.trl.fastpath.gguf_archs import merge_gguf_headers
    from actuator.adapters.trl.fastpath.gguf_packed import _plan_layer_tiers

    gguf_path = _build_synthetic_llama_gguf(tmp_path / "tiny.gguf", fused_gate_up=False)
    index = merge_gguf_headers([gguf_path])

    # _plan_layer_tiers subtracts non-layer VRAM + 2*max_layer_bytes + reserve and honors _avail_ram_bytes
    tiers_tight = _plan_layer_tiers(
        index,
        2,
        offload_layers="auto",
        vram_limit_bytes=1024,  # too tiny for any layer -> all offloaded
        device=torch.device("cpu"),
        _avail_ram_bytes=1024,  # too tiny for RAM -> spilled to SSD!
    )
    assert tiers_tight == {0: "ssd", 1: "ssd"}

    # local_files_only=True preserves @revision and NEVER hits network
    seen_calls: list[tuple[str, str, str | None]] = []

    def fake_try_cache(repo_id: str, filename: str, revision: str | None = None, **_kw: object) -> str | None:
        seen_calls.append((repo_id, filename, revision))
        if revision == "rev123":
            return str(gguf_path)
        return None

    def fail_if_network(*_a: object, **kw: object) -> str:
        if not kw.get("local_files_only"):
            raise AssertionError("Must NEVER hit network when local_files_only=True!")
        raise FileNotFoundError("not cached")

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", fake_try_cache)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail_if_network)

    cfg = load_gguf_model_config(
        "org/model@rev123", gguf_file="tiny.gguf", local_files_only=True
    )
    assert cfg.model_type == "llama"
    assert seen_calls[-1] == ("org/model", "tiny.gguf", "rev123")

    tok = load_gguf_tokenizer(
        "org/model@rev123", gguf_file="tiny.gguf", local_files_only=True
    )
    assert tok.bos_token == "<s>"

    with pytest.raises(FileNotFoundError):
        load_gguf_model_config(
            "org/model@missingrev", gguf_file="tiny.gguf", local_files_only=True
        )


def test_packed_param_wrapper_meta_expert_and_fp16_amp_safety() -> None:
    """Tier-3 meta ActuatorGGUFExpertParam keeps lora_A/B non-meta and float32 under fp16."""
    from peft import LoraConfig, get_peft_model

    from actuator.adapters.trl.methods import _packed_param_wrapper

    _packed_param_wrapper()
    num_e, out_d, in_d = 4, 32, 64
    meta_bytes = torch.empty((num_e * out_d * (in_d // 32) * 34,), dtype=torch.uint8, device="meta")

    class _Tier3Experts(nn.Module):
        def __init__(self, compute_dtype: torch.dtype) -> None:
            super().__init__()
            self.gate_proj = ActuatorGGUFExpertParam(
                meta_bytes,
                ggml_type="q8_0",
                logical_shape=(num_e, out_d, in_d),
                compute_dtype=compute_dtype,
            )

    class _Wrap(nn.Module):
        def __init__(self, compute_dtype: torch.dtype) -> None:
            super().__init__()
            self.experts = _Tier3Experts(compute_dtype)

    # Under compute_dtype=float16 (fp16 AMP GradScaler): trainable LoRA stays CPU + float32
    # even when autocast_adapter_dtype=False (proving packed_move_adapter itself protects fp16).
    peft_fp16 = get_peft_model(
        _Wrap(torch.float16),
        LoraConfig(r=4, lora_alpha=8, target_parameters=["gate_proj"]),
        autocast_adapter_dtype=False,
    )
    pw_fp16 = peft_fp16.base_model.model.experts
    a_fp16 = pw_fp16.lora_A["default"].weight
    b_fp16 = pw_fp16.lora_B["default"].weight
    assert a_fp16.device.type == "cpu" and not a_fp16.is_meta
    assert b_fp16.device.type == "cpu" and not b_fp16.is_meta
    assert a_fp16.dtype == torch.float32 and b_fp16.dtype == torch.float32
    assert torch.isfinite(a_fp16).all() and a_fp16.abs().sum().item() > 0.0

    # Under compute_dtype=bfloat16 with autocast_adapter_dtype=False: stays CPU + bfloat16 (non-meta)
    peft_bf16 = get_peft_model(
        _Wrap(torch.bfloat16),
        LoraConfig(r=4, lora_alpha=8, target_parameters=["gate_proj"]),
        autocast_adapter_dtype=False,
    )
    pw_bf16 = peft_bf16.base_model.model.experts
    a_bf16 = pw_bf16.lora_A["default"].weight
    assert a_bf16.device.type == "cpu" and not a_bf16.is_meta
    assert a_bf16.dtype == torch.bfloat16


def test_install_packed_gguf_loss_signature_and_trainer_guards() -> None:
    """install_packed_gguf_loss preserves input_ids in signature and honors trainer/args guards."""
    import inspect
    from types import SimpleNamespace

    from trl import SFTTrainer

    from actuator.adapters.trl.methods import install_packed_gguf_loss

    vocab, hidden = 64, 64
    packed = quantize_blocks_torch(torch.randn(vocab, hidden) * 0.1, "q8_0")

    class _MiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Identity()
            self.lm_head = ActuatorGGUFOutputHead(hidden, vocab, "q8_0", packed, compute_dtype=torch.float32)

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def forward(
            self,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            **kwargs: object,
        ) -> object:
            return SimpleNamespace(logits=None)

    class _FakeSFT(SFTTrainer):
        def __init__(self, model: nn.Module, loss_type: str = "chunked_nll", use_liger: bool = False) -> None:
            self.model = model
            self.args = SimpleNamespace(loss_type=loss_type, use_liger_kernel=use_liger)
            self.compute_loss_func = None
            self.label_smoother = None

    class ActuatorDistillTrainer(_FakeSFT):
        pass

    # 1. Skips hooking when loss_type == "nll"
    m_nll = _MiniLM()
    assert install_packed_gguf_loss(_FakeSFT(m_nll, loss_type="nll"), m_nll) is False
    assert not getattr(m_nll, "_actuator_packed_gguf_loss", False)

    # 2. Skips hooking when use_liger_kernel=True or ActuatorDistillTrainer
    m_liger = _MiniLM()
    assert install_packed_gguf_loss(_FakeSFT(m_liger, use_liger=True), m_liger) is False
    m_distill = _MiniLM()
    assert install_packed_gguf_loss(ActuatorDistillTrainer(m_distill), m_distill) is False

    # 3. Installs on SFTTrainer with loss_type="chunked_nll" AND preserves input_ids in signature
    m_ok = _MiniLM()
    assert install_packed_gguf_loss(_FakeSFT(m_ok, loss_type="chunked_nll"), m_ok) is True
    sig_params = list(inspect.signature(m_ok.forward).parameters)
    assert "input_ids" in sig_params
    assert "attention_mask" in sig_params
    assert "labels" in sig_params


def test_install_packed_gguf_loss_trl119_sft_and_dpo_fused_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TRL 1.19 _fused_forward SFT & DPO return exact FusedCausalLMOutput with grad parity."""
    import types
    from dataclasses import dataclass
    from types import SimpleNamespace

    import trl.trainer.utils as _trl_utils
    from trl import DPOTrainer, SFTTrainer

    if not hasattr(_trl_utils, "FusedCausalLMOutput"):
        @dataclass
        class _ShimFusedCausalLMOutput:
            loss: object = None
            log_probs: object = None
            entropy: object = None
            log_sum_sq_probs: object = None
            mean_logits: object = None
            is_top1: object = None
            score_log_probs: object = None
            label_mask: object = None
            aux_loss: object = None

        monkeypatch.setattr(_trl_utils, "FusedCausalLMOutput", _ShimFusedCausalLMOutput, raising=False)
    FusedCausalLMOutput = _trl_utils.FusedCausalLMOutput

    from actuator.adapters.trl.methods import install_packed_gguf_loss

    torch.manual_seed(77)
    vocab, hidden = 64, 64
    w_raw = torch.randn(vocab, hidden, dtype=torch.float32) * 0.2
    packed = quantize_blocks_torch(w_raw, "q8_0")
    w_deq = dequantize_tensor_torch(packed, "q8_0", (vocab, hidden), dtype=torch.float32)

    class _FakeBackbone(nn.Module):
        def __init__(self, hidden_state: torch.Tensor) -> None:
            super().__init__()
            self._h = hidden_state

        def forward(self, **kwargs: object) -> object:
            return SimpleNamespace(last_hidden_state=self._h)

    class _MiniLM(nn.Module):
        def __init__(self, hidden_state: torch.Tensor) -> None:
            super().__init__()
            self.model = _FakeBackbone(hidden_state)
            self.lm_head = ActuatorGGUFOutputHead(hidden, vocab, "q8_0", packed, compute_dtype=torch.float32)

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def forward(
            self,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            **kwargs: object,
        ) -> object:
            return SimpleNamespace(logits=None)

    def _wrap_trl_fused(m: nn.Module) -> None:
        import functools

        original_forward = m.forward

        @functools.wraps(original_forward)
        def _fused_forward(self: object, input_ids: object = None, labels: object = None, fused_lm_head: bool = False, **kw: object) -> object:
            return original_forward(input_ids=input_ids, labels=labels, **kw)

        m.forward = types.MethodType(_fused_forward, m)

    # 1. SFTTrainer with TRL 1.19 _fused_forward (nll) -> returns FusedCausalLMOutput
    h_packed = torch.randn(2, 6, hidden, dtype=torch.float32, requires_grad=True)
    h_ref = h_packed.detach().clone().requires_grad_(True)
    labels = torch.tensor([[-100, 3, 7, 11, -100, 5], [-100, 0, 12, -100, 9, 2]], dtype=torch.long)

    m_sft = _MiniLM(h_packed)
    _wrap_trl_fused(m_sft)

    class _FakeSFT(SFTTrainer):
        def __init__(self, model: nn.Module) -> None:
            self.model = model
            self.args = SimpleNamespace(loss_type="nll", use_liger_kernel=False)
            self.compute_loss_func = None
            self.label_smoother = None

    assert install_packed_gguf_loss(_FakeSFT(m_sft), m_sft, chunk_size=3) is True
    out = m_sft(input_ids=torch.zeros(2, 6, dtype=torch.long), labels=labels, fused_lm_head=True)
    assert isinstance(out, FusedCausalLMOutput)
    assert out.log_probs is not None and out.label_mask is not None
    assert out.entropy is not None and out.is_top1 is not None

    # Dense reference + grad_accum=4 num_items_in_batch scaling parity
    logits_ref = F.linear(h_ref[:, :-1], w_deq)
    targets_shift = labels[:, 1:]
    valid = targets_shift != -100
    safe_t = torch.where(valid, targets_shift, torch.zeros_like(targets_shift))
    logp_all = F.log_softmax(logits_ref, dim=-1)
    logp_ref = torch.where(valid, logp_all.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1), torch.zeros_like(safe_t, dtype=torch.float32))
    probs_ref = logp_all.exp()
    ent_ref = torch.where(valid, -(probs_ref * logp_all).sum(dim=-1), torch.zeros_like(logp_ref))
    top1_ref = (logits_ref.argmax(dim=-1) == safe_t) & valid

    torch.testing.assert_close(out.log_probs, logp_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out.entropy, ent_ref, rtol=1e-5, atol=1e-5)
    assert torch.equal(out.is_top1, top1_ref)
    assert torch.equal(out.label_mask, valid)

    # _LeanSFT scales by num_items_in_batch (e.g. grad_accum=4 * valid tokens)
    num_items = valid.sum() * 4
    loss_packed = (-out.log_probs).sum() / num_items
    loss_ref = (-logp_ref).sum() / num_items
    loss_packed.backward()
    loss_ref.backward()
    torch.testing.assert_close(loss_packed, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_packed.grad, h_ref.grad, rtol=1e-5, atol=1e-5)

    # 2. DPOTrainer with TRL 1.19 _fused_forward -> policy (grad + mean_logits) and ref (no_grad)
    h_pol = torch.randn(2, 6, hidden, dtype=torch.float32, requires_grad=True)
    h_pol_ref = h_pol.detach().clone().requires_grad_(True)
    m_pol = _MiniLM(h_pol)
    m_ref = _MiniLM(h_pol.detach().clone())
    _wrap_trl_fused(m_pol)
    _wrap_trl_fused(m_ref)

    class _FakeDPO(DPOTrainer):
        def __init__(self, model: nn.Module, ref_model: nn.Module) -> None:
            self.model = model
            self.ref_model = ref_model
            self.use_weighting = False
            self.compute_metrics = None

    dpo_trainer = _FakeDPO(m_pol, m_ref)
    assert install_packed_gguf_loss(dpo_trainer, m_pol, chunk_size=3) is True
    assert getattr(dpo_trainer, "_actuator_packed_gguf_dpo", False) is True
    assert getattr(m_ref, "_actuator_packed_gguf_loss", False) is True

    pol_out = m_pol(input_ids=torch.zeros(2, 6, dtype=torch.long), labels=labels, fused_lm_head=True)
    assert isinstance(pol_out, FusedCausalLMOutput)
    assert pol_out.mean_logits is not None and pol_out.entropy is not None and pol_out.is_top1 is not None

    logits_pol_ref = F.linear(h_pol_ref[:, :-1], w_deq)
    logp_pol_ref = torch.where(
        valid,
        F.log_softmax(logits_pol_ref, dim=-1).gather(-1, safe_t.unsqueeze(-1)).squeeze(-1),
        torch.zeros_like(safe_t, dtype=torch.float32),
    )
    mean_ref = torch.where(valid, logits_pol_ref.mean(dim=-1), torch.zeros_like(logp_pol_ref))
    torch.testing.assert_close(pol_out.log_probs, logp_pol_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(pol_out.mean_logits, mean_ref, rtol=1e-5, atol=1e-5)
    pol_out.log_probs.sum().backward()
    logp_pol_ref.sum().backward()
    torch.testing.assert_close(h_pol.grad, h_pol_ref.grad, rtol=1e-5, atol=1e-5)

    with torch.no_grad():
        ref_out = m_ref(input_ids=torch.zeros(2, 6, dtype=torch.long), labels=labels, fused_lm_head=True)
    assert isinstance(ref_out, FusedCausalLMOutput)
    torch.testing.assert_close(ref_out.log_probs, logp_pol_ref.detach(), rtol=1e-5, atol=1e-5)
    assert ref_out.entropy is None and ref_out.mean_logits is None

    # DPO policy eval (self.training=False under torch.no_grad()) still populates entropy/mean_logits
    m_pol.eval()
    with torch.no_grad():
        pol_eval_out = m_pol(input_ids=torch.zeros(2, 6, dtype=torch.long), labels=labels, fused_lm_head=True)
    assert isinstance(pol_eval_out, FusedCausalLMOutput)
    assert pol_eval_out.entropy is not None and pol_eval_out.mean_logits is not None and pol_eval_out.is_top1 is not None
    torch.testing.assert_close(pol_eval_out.log_probs, logp_pol_ref.detach(), rtol=1e-5, atol=1e-5)


def test_linear_row_sliced_and_tiled_head_1d_weight_scale() -> None:
    """Row-sliced ActuatorGGUFLinear & tiled head slice 1D/3D per-row weight_scale properly."""
    from actuator.adapters.trl.fastpath.loss import _project_packed_head_tiled

    torch.manual_seed(303)
    total_out, in_f = 64, 64  # square shape catches row-vs-col broadcasting bugs!
    w_raw = torch.randn(total_out, in_f, dtype=torch.float32) * 0.2
    packed = quantize_blocks_torch(w_raw, "q8_0")
    w_base = dequantize_tensor_torch(packed, "q8_0", (total_out, in_f), dtype=torch.float32)
    scale_1d = torch.linspace(0.5, 2.0, total_out, dtype=torch.float32)
    w_scaled_ref = w_base * scale_1d.unsqueeze(1)

    # 1. Full square linear with 1D per-row scale: must scale ROWS, not columns
    lin_full = ActuatorGGUFLinear(
        in_f, total_out, "q8_0", packed, compute_dtype=torch.float32, weight_scale=scale_1d
    )
    torch.testing.assert_close(lin_full.dequantize(torch.float32), w_scaled_ref, rtol=1e-5, atol=1e-5)
    x = torch.randn(3, in_f, dtype=torch.float32)
    torch.testing.assert_close(lin_full(x), F.linear(x, w_scaled_ref), rtol=1e-5, atol=1e-5)

    # 2. Row-sliced linear [16:48] with full 1D scale (total_out,)
    lin_slice = ActuatorGGUFLinear(
        in_f,
        total_out,
        "q8_0",
        packed,
        compute_dtype=torch.float32,
        row_offset=16,
        row_count=32,
        weight_scale=scale_1d,
    )
    torch.testing.assert_close(
        lin_slice.dequantize(torch.float32), w_scaled_ref[16:48], rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(lin_slice(x), F.linear(x, w_scaled_ref[16:48]), rtol=1e-5, atol=1e-5)

    # 3. 3D grouped scale (4, 16, 1) sliced to [16:32]
    scale_3d = scale_1d.reshape(4, 16, 1)
    lin_3d = ActuatorGGUFLinear(
        in_f,
        total_out,
        "q8_0",
        packed,
        compute_dtype=torch.float32,
        row_offset=16,
        row_count=16,
        weight_scale=scale_3d,
    )
    torch.testing.assert_close(
        lin_3d.dequantize(torch.float32), w_scaled_ref[16:32], rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(lin_3d(x), F.linear(x, w_scaled_ref[16:32]), rtol=1e-5, atol=1e-5)

    # 4. Tiled output head projection & packed_chunked_causal_lm_loss with 1D per-row weight_scale
    head = ActuatorGGUFOutputHead(
        in_f, total_out, "q8_0", packed, compute_dtype=torch.float32, weight_scale=scale_1d
    )
    logits_tiled = _project_packed_head_tiled(head, x, vocab_tile=16)
    torch.testing.assert_close(logits_tiled, F.linear(x, w_scaled_ref), rtol=1e-5, atol=1e-5)

    h = torch.randn(2, 5, in_f, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, total_out, (2, 5))
    loss = packed_chunked_causal_lm_loss(head, h, labels, chunk_size=2)
    loss.backward()
    h_ref = h.detach().clone().requires_grad_(True)
    loss_ref = F.cross_entropy(
        F.linear(h_ref[:, :-1, :], w_scaled_ref).reshape(-1, total_out),
        labels[:, 1:].reshape(-1),
    )
    loss_ref.backward()
    torch.testing.assert_close(loss.detach(), loss_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h.grad, h_ref.grad, rtol=1e-5, atol=1e-5)


def test_packed_chunked_ce_zero_position_and_all_ignored_backward() -> None:
    """1-token (0 shifted positions) and all--100 batches preserve grad and backward cleanly."""
    vocab, hidden = 64, 64
    packed = quantize_blocks_torch(torch.randn(vocab, hidden) * 0.1, "q8_0")
    head = ActuatorGGUFOutputHead(hidden, vocab, "q8_0", packed, compute_dtype=torch.float32)

    # 1-token batch -> 0 shifted positions
    h_one = torch.randn(2, 1, hidden, dtype=torch.float32, requires_grad=True)
    labels_one = torch.tensor([[5], [7]], dtype=torch.long)
    loss, correct, entropy, valid = packed_chunked_causal_lm_loss(
        head, h_one, labels_one, return_metrics=True
    )
    assert loss.requires_grad
    assert float(loss.item()) == 0.0
    assert float(correct.item()) == 0.0
    assert float(entropy.item()) == 0.0
    assert int(valid.item()) == 0
    loss.backward()
    assert h_one.grad is not None and torch.all(h_one.grad == 0.0)

    # All -100 labels batch
    h_ign = torch.randn(2, 4, hidden, dtype=torch.float32, requires_grad=True)
    labels_ign = torch.full((2, 4), -100, dtype=torch.long)
    loss2, correct2, entropy2, valid2 = packed_chunked_causal_lm_loss(
        head, h_ign, labels_ign, return_metrics=True
    )
    assert loss2.requires_grad
    assert float(loss2.item()) == 0.0
    assert float(correct2.item()) == 0.0
    assert float(entropy2.item()) == 0.0
    assert int(valid2.item()) == 0
    loss2.backward()
    assert h_ign.grad is not None and torch.all(h_ign.grad == 0.0)


def test_qwen4exp_real_header_config_and_tensor_mappings(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify Qwen4-35B-A3B-UD-Q4_K_XL real header config synthesis, tensor maps & meta load."""
    from transformers import AutoModelForCausalLM

    from actuator.adapters.trl.fastpath.frozen_tables import (
        MmapFrozenTableEmbedding,
        install_frozen_tables,
    )
    from actuator.adapters.trl.fastpath.gguf_archs import (
        GGUFShardTensor,
        synthesize_hf_config,
    )
    from actuator.compress._gguf_io import GGUFTensorInfo

    # 1. Exact Qwen4-35B-A3B-UD-Q4_K_XL KV header synthesis
    recurrent = [1, 1, 1, 0] * 10 + [0]  # 41 entries incl. 1 MTP layer
    comp_ratios = [0, 0, 0, 4] * 10 + [0]
    head_vocabs = [
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000273, 10000279,
    ]
    kv = {
        "general.architecture": "qwen4exp",
        "qwen4exp.vocab_size": 248320,
        "qwen4exp.embedding_length": 2048,
        "qwen4exp.block_count": 41,
        "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.attention.head_count": 16,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.rope.dimension_count": 64,
        "qwen4exp.rope.freq_base": 10000000.0,
        "qwen4exp.attention.indexer.head_count": 4,
        "qwen4exp.attention.indexer.key_length": 128,
        "qwen4exp.attention.indexer.top_k": 2048,
        "qwen4exp.attention.compress_ratios": comp_ratios,
        "qwen4exp.attention.recurrent_layers": recurrent,
        "qwen4exp.hyper_connection.count": 4,
        "qwen4exp.hyper_connection.low_rank": 256,
        "qwen4exp.ple.layers": [1],
        "qwen4exp.ple.conv_kernel": 4,
        "qwen4exp.ple.ngram_size": 3,
        "qwen4exp.ple.heads_per_ngram": 8,
        "qwen4exp.ple.head_vocab_sizes": head_vocabs,
        "qwen4exp.ple.eos_token_id": 248044,
        "qwen4exp.ssm.conv_kernel": 4,
        "qwen4exp.ssm.state_size": 128,
        "qwen4exp.ssm.group_count": 16,
        "qwen4exp.ssm.time_step_rank": 32,
        "qwen4exp.ssm.inner_size": 4096,
        "qwen4exp.expert_count": 512,
        "qwen4exp.expert_used_count": 10,
        "qwen4exp.expert_feed_forward_length": 512,
        "qwen4exp.expert_shared_feed_forward_length": 512,
    }
    fake_ple = GGUFShardTensor(
        info=GGUFTensorInfo("per_layer_token_embd.weight", (128, 160003584), 20, 0, 11520258048),
        shard_path=tmp_path / "dummy.gguf",
        abs_offset=0,
        alignment=32,
    )
    cfg = synthesize_hf_config(kv, {"per_layer_token_embd.weight": fake_ple})
    assert cfg.model_type == "qwen4_exp_text"
    assert cfg.num_hidden_layers == 40
    assert cfg.indexer_n_heads == 4
    assert cfg.indexer_kv_heads == 1
    assert cfg.indexer_head_dim == 128
    assert cfg.indexer_budget == 2048
    assert cfg.indexer_compress_ratio == 4
    assert len(cfg.layer_types) == 40
    assert cfg.layer_types[:3] == [
        "linear_attention",
        "linear_attention",
        "linear_attention",
    ]
    assert cfg.layer_types[3] in ("full_attention", "indexed_attention")
    assert cfg.hc_count == 4
    assert cfg.hc_lowrank == 256
    assert cfg.ple_layer_ids == [2]
    assert cfg.ple_embed_dim == 2048
    assert cfg.ngram_vocab_size_base == 10_000_000
    assert cfg.make_ngram_vocab_size_divisible_by == 512
    assert cfg.linear_value_head_dim == 128
    assert cfg.eos_token_id == 248044
    assert cfg.rope_parameters["partial_rotary_factor"] == pytest.approx(0.25)
    assert cfg.output_gate_type == "sigmoid"

    # 2. Exact tensor mappings & MTP skip
    ple_m = map_gguf_tensor_to_hf("per_layer_token_embd.weight", "qwen4exp", cfg)
    assert ple_m is not None and ple_m.is_frozen_table
    assert ple_m.hf_targets == ("model.layers.1.ple.ple_embedding.ngram_embedding.weight",)
    assert map_gguf_tensor_to_hf("output_hc_norm.weight", "qwen4exp", cfg).hf_targets == (
        "model.hyper_connection_mixer.hc_norm.weight",
    )
    assert map_gguf_tensor_to_hf("output_hc_down.weight", "qwen4exp", cfg).hf_targets == (
        "model.hyper_connection_mixer.input_mix_weight_down.weight",
    )
    assert map_gguf_tensor_to_hf("output_hc_up.weight", "qwen4exp", cfg).hf_targets == (
        "model.hyper_connection_mixer.input_mix_weight_up.weight",
    )
    hc_attn = map_gguf_tensor_to_hf("blk.0.hc_attn_down_inject.weight", "qwen4exp", cfg)
    assert hc_attn is not None and hc_attn.is_fused
    assert hc_attn.hf_targets == (
        "model.layers.0.attn_hyper_connection.input_mix_weight_down",
        "model.layers.0.attn_hyper_connection.block_inject_weight",
    )
    hc_ffn = map_gguf_tensor_to_hf("blk.0.hc_ffn_down_inject.weight", "qwen4exp", cfg)
    assert hc_ffn is not None and hc_ffn.is_fused
    assert hc_ffn.hf_targets == (
        "model.layers.0.mlp_hyper_connection.input_mix_weight_down",
        "model.layers.0.mlp_hyper_connection.block_inject_weight",
    )
    assert map_gguf_tensor_to_hf("blk.1.ple_norm_key.weight", "qwen4exp", cfg).hf_targets == (
        "model.layers.1.ple.norm_key.weight",
    )
    assert map_gguf_tensor_to_hf("blk.1.ple_norm_query.weight", "qwen4exp", cfg).hf_targets == (
        "model.layers.1.ple.norm_query.weight",
    )
    assert map_gguf_tensor_to_hf("blk.1.ple_norm_conv.weight", "qwen4exp", cfg).hf_targets == (
        "model.layers.1.ple.norm_conv.weight",
    )
    idx_q = map_gguf_tensor_to_hf("blk.3.indexer.q_proj.weight", "qwen4exp", cfg)
    assert idx_q is not None and idx_q.hf_targets == (
        "model.layers.3.self_attn.indexer.index_qk_proj.weight",
    )
    assert idx_q.concat_sources == (
        "blk.3.indexer.q_proj.weight",
        "blk.3.indexer.k_proj.weight",
    )
    assert map_gguf_tensor_to_hf("blk.3.indexer.q_norm.weight", "qwen4exp", cfg).hf_targets == (
        "model.layers.3.self_attn.indexer.q_layernorm.weight",
    )
    assert map_gguf_tensor_to_hf("blk.3.indexer.k_norm.weight", "qwen4exp", cfg).hf_targets == (
        "model.layers.3.self_attn.indexer.k_layernorm.weight",
    )
    # MTP layer blk.40.* must be cleanly skipped
    assert map_gguf_tensor_to_hf("blk.40.attn_q.weight", "qwen4exp", cfg) is None

    # 3. Synthetic Qwen4Exp-shaped skeleton load proving fused HC, conv1d reshape, 1D->(1,D) gate,
    #    indexer Q+K concat, PLE frozen table weight.device proxy, and non-zero PLE hash buffers.
    class _TinyPLEEmb(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ple_layer_index = 0
            self.ngram_heads = 2
            self.ngram_size = 2
            self.head_vocab_sizes = [7, 11]
            self.head_offsets = [0, 7]
            self.register_buffer("layer_multipliers", torch.tensor([13, 17], dtype=torch.long))
            self.register_buffer("ngram_heads_vocab_sizes", torch.tensor([7, 11], dtype=torch.long))
            self.register_buffer("ngram_heads_offsets", torch.tensor([0, 7], dtype=torch.long))
            self.ngram_embedding = nn.Embedding(32, 32)

    class _TinyQ4Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn_hyper_connection = nn.Module()
            self.attn_hyper_connection.input_mix_weight_down = nn.Linear(64, 16, bias=False)
            self.attn_hyper_connection.block_inject_weight = nn.Linear(64, 4, bias=False)
            self.linear_attn = nn.Module()
            self.linear_attn.conv1d = nn.Conv1d(32, 32, kernel_size=4, groups=32, bias=False)
            self.self_attn = nn.Module()
            self.self_attn.indexer = nn.Module()
            self.self_attn.indexer.index_qk_proj = nn.Linear(32, 48, bias=False)
            self.mlp = nn.Module()
            self.mlp.shared_expert_gate = nn.Linear(32, 1, bias=False)
            self.ple = nn.Module()
            self.ple.ple_embedding = _TinyPLEEmb()
            self.ple.conv1d = nn.Conv1d(32, 32, kernel_size=4, groups=32, bias=False)

    class _TinyQ4Model(nn.Module):
        def __init__(self, _cfg: Any) -> None:
            super().__init__()
            self.config = _cfg
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(32, 32)
            self.model.layers = nn.ModuleList([_TinyQ4Layer()])
            self.lm_head = nn.Linear(32, 32, bias=False)

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

    def _f32(t: torch.Tensor) -> bytes:
        return t.contiguous().to(torch.float32).view(torch.uint8).numpy().tobytes()

    def _bf16(t: torch.Tensor) -> bytes:
        return t.contiguous().to(torch.bfloat16).view(torch.uint8).numpy().tobytes()

    def _q8(t: torch.Tensor) -> bytes:
        return quantize_blocks_torch(t, "q8_0").numpy().tobytes()

    q_idx_w = torch.randn(32, 32)
    k_idx_w = torch.randn(16, 32)
    shexp_gate_w = torch.randn(32)
    conv_w = torch.randn(32, 4)
    kvs_tiny = [
        _kv_str("general.architecture", "qwen4exp"),
        _kv_u32("qwen4exp.vocab_size", 32),
        _kv_u32("qwen4exp.embedding_length", 32),
        _kv_u32("qwen4exp.block_count", 2),
        _kv_u32("qwen4exp.nextn_predict_layers", 1),
        _kv_u32("qwen4exp.attention.head_count", 2),
        _kv_u32("qwen4exp.attention.head_count_kv", 1),
        _kv_u32("qwen4exp.attention.key_length", 16),
        _kv_u32("qwen4exp.rope.dimension_count", 8),
        _kv_u32_arr("qwen4exp.ple.layers", [0]),
        _kv_u32_arr("qwen4exp.ple.head_vocab_sizes", [7, 11]),
        _kv_u32_arr("qwen4exp.ple.head_offsets", [0, 7]),
        _kv_u32_arr("qwen4exp.ple.layer_multipliers", [13, 17]),
    ]
    tensors_tiny = [
        ("token_embd.weight", (32, 32), 0, _f32(torch.randn(32, 32))),
        ("output.weight", (32, 32), 8, _q8(torch.randn(32, 32))),
        ("per_layer_token_embd.weight", (32, 32), 8, _q8(torch.randn(32, 32))),
        ("blk.0.hc_attn_down_inject.weight", (64, 20), 8, _q8(torch.randn(20, 64))),
        ("blk.0.ssm_conv1d.weight", (4, 32), 0, _f32(conv_w)),
        ("blk.0.ple_conv1d.weight", (4, 32), 0, _f32(conv_w)),
        ("blk.0.ffn_gate_inp_shexp.weight", (32,), 0, _f32(shexp_gate_w)),
        ("blk.0.indexer.q_proj.weight", (32, 32), 30, _bf16(q_idx_w)),
        ("blk.0.indexer.k_proj.weight", (32, 16), 30, _bf16(k_idx_w)),
        # MTP layer blk.1.* should be skipped without error
        ("blk.1.attn_q.weight", (32, 32), 0, _f32(torch.randn(32, 32))),
    ]
    gguf_path = write_gguf_atomic(tmp_path / "q4-tiny.gguf", version=3, kv_entries=kvs_tiny, tensors=tensors_tiny)
    monkeypatch.setattr(AutoModelForCausalLM, "from_config", classmethod(lambda cls, c, **kw: _TinyQ4Model(c)))

    loaded, _manifest, tier_specs = load_packed_gguf_model(
        gguf_path, device="cpu", compute_dtype=torch.float32, engram_offload="ram"
    )
    lyr = loaded.model.layers[0]
    assert tuple(lyr.linear_attn.conv1d.weight.shape) == (32, 1, 4)
    assert tuple(lyr.ple.conv1d.weight.shape) == (32, 1, 4)
    assert tuple(lyr.mlp.shared_expert_gate.weight.shape) == (1, 32)
    assert tuple(lyr.self_attn.indexer.index_qk_proj.weight.shape) == (48, 32)
    expected_qk = torch.cat([q_idx_w.to(torch.bfloat16), k_idx_w.to(torch.bfloat16)], dim=0).float()
    torch.testing.assert_close(lyr.self_attn.indexer.index_qk_proj.weight, expected_qk)
    assert is_gguf_linear(lyr.attn_hyper_connection.input_mix_weight_down)
    assert is_gguf_linear(lyr.attn_hyper_connection.block_inject_weight)
    assert lyr.attn_hyper_connection.input_mix_weight_down.out_features == 16
    assert lyr.attn_hyper_connection.block_inject_weight.out_features == 4
    # PLE buffers restored (never zeroed!)
    assert lyr.ple.ple_embedding.ngram_heads_vocab_sizes.tolist() == [7, 11]
    assert lyr.ple.ple_embedding.ngram_heads_offsets.tolist() == [0, 7]
    assert lyr.ple.ple_embedding.layer_multipliers.tolist() == [13, 17]

    # Install frozen tables and verify weight.device proxy matches Qwen4ExpTextNGramEmbedding.forward
    ft_info = install_frozen_tables(loaded, mode="ram", device="cpu", tier_specs=tier_specs)
    assert ft_info["active"]
    emb_mod = lyr.ple.ple_embedding.ngram_embedding
    assert isinstance(emb_mod, MmapFrozenTableEmbedding)
    assert list(emb_mod.named_parameters()) == []
    assert emb_mod.weight.device.type == "meta"
    out_ple = emb_mod(torch.tensor([[[1, 9], [2, 10]]], dtype=torch.long))
    assert out_ple.shape == (1, 2, 2, 32)
    emb_mod.close()


def test_deepseek41_real_header_config_and_2d_wo_a_alignment(tmp_path: Path) -> None:
    """Verify DeepSeek-V4.1-Flash-1214 AD-IQ1_M exact KV names, 2D wo_a, engram & indexer load."""
    from actuator.adapters.trl.fastpath.frozen_tables import install_frozen_tables

    register_deepseek_v41()
    vocab, h, moe_inter, n_layers, n_heads = 64, 64, 32, 3, 4
    head_dim, rope_dim, q_lora, o_lora, o_groups = 32, 8, 32, 16, 2
    n_experts, n_used, hc_mult = 4, 2, 2
    mix_hc = (2 + hc_mult) * hc_mult
    hc_dim = hc_mult * h
    group_in = (n_heads * head_dim) // o_groups
    idx_heads, idx_dim = 4, 16

    kvs = [
        _kv_str("general.architecture", "deepseek41"),
        _kv_u32("deepseek41.vocab_size", vocab),
        _kv_u32("deepseek41.embedding_length", h),
        _kv_u32("deepseek41.expert_feed_forward_length", moe_inter),
        _kv_u32("deepseek41.block_count", n_layers),
        _kv_u32("deepseek41.attention.head_count", n_heads),
        _kv_u32("deepseek41.attention.head_count_kv", 1),
        _kv_u32("deepseek41.attention.key_length", head_dim),
        _kv_u32("deepseek41.rope.dimension_count", rope_dim),
        _kv_u32("deepseek41.attention.q_lora_rank", q_lora),
        _kv_u32("deepseek41.attention.output_lora_rank", o_lora),
        _kv_u32("deepseek41.attention.output_group_count", o_groups),
        _kv_u32("deepseek41.expert_count", n_experts),
        _kv_u32("deepseek41.expert_used_count", n_used),
        _kv_u32("deepseek41.expert_shared_count", 1),
        _kv_f32("deepseek41.expert_weights_scale", 1.5),
        _kv_f32("deepseek41.swiglu_clamp_exp", 12.0),
        _kv_u32("deepseek41.hyper_connection.count", hc_mult),
        _kv_u32("deepseek41.hyper_connection.sinkhorn_iterations", 16),
        _kv_f32("deepseek41.hyper_connection.epsilon", 1e-5),
        _kv_u32("deepseek41.attention.sliding_window", 16),
        _kv_u32_arr("deepseek41.attention.compress_ratios", [0, 0, 2]),
        _kv_u32_arr("deepseek41.attention.kv_source_layers", [2]),
        _kv_u32_arr("deepseek41.attention.indexer.source_layers", [2]),
        _kv_u32("deepseek41.attention.indexer.head_count", idx_heads),
        _kv_u32("deepseek41.attention.indexer.key_length", idx_dim),
        _kv_u32("deepseek41.attention.indexer.top_k", 8),
        _kv_u32("deepseek41.attention.indexer.candidate_source_layer", 2),
        _kv_u32("deepseek41.attention.indexer.candidate_top_k_blocks", 64),
        _kv_u32("deepseek41.attention.indexer.candidate_block_size", 8),
        _kv_u32_arr("deepseek41.ple.layers", [1]),
        _kv_u32("deepseek41.embedding_length_per_layer_input", 32),
        _kv_u32("deepseek41.ple.ngram_size", 2),
        _kv_u32("deepseek41.ple.heads_per_ngram", 2),
        _kv_u32_arr("deepseek41.ple.head_vocab_sizes", [7, 11]),
        _kv_u32_arr("deepseek41.ple.head_offsets", [0, 7]),
        _kv_u32_arr("deepseek41.ple.layer_multipliers", [13, 17]),
        _kv_u32("deepseek41.engram.pad_token_id", 2),
    ]

    def _f32(t: torch.Tensor) -> bytes:
        return t.contiguous().to(torch.float32).view(torch.uint8).numpy().tobytes()

    def _q8(t: torch.Tensor) -> bytes:
        return quantize_blocks_torch(t, "q8_0").numpy().tobytes()

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (h, vocab), 0, _f32(torch.randn(vocab, h) * 0.05)),
        ("output_norm.weight", (h,), 0, _f32(torch.ones(h))),
        ("output.weight", (h, vocab), 8, _q8(torch.randn(vocab, h) * 0.05)),
        ("per_layer_token_embd.weight", (32, 24), 8, _q8(torch.randn(24, 32) * 0.05)),
    ]
    for i in range(n_layers):
        tensors.extend(
            [
                (f"blk.{i}.attn_norm.weight", (h,), 0, _f32(torch.ones(h))),
                (f"blk.{i}.ffn_norm.weight", (h,), 0, _f32(torch.ones(h))),
                (f"blk.{i}.attn_sinks.weight", (n_heads,), 0, _f32(torch.zeros(n_heads))),
                (f"blk.{i}.attn_q_a.weight", (h, q_lora), 8, _q8(torch.randn(q_lora, h) * 0.05)),
                (f"blk.{i}.attn_q_a_norm.weight", (q_lora,), 0, _f32(torch.ones(q_lora))),
                (f"blk.{i}.attn_q_b.weight", (q_lora, n_heads * head_dim), 8, _q8(torch.randn(n_heads * head_dim, q_lora) * 0.05)),
                (f"blk.{i}.attn_kv.weight", (h, head_dim), 8, _q8(torch.randn(head_dim, h) * 0.05)),
                (f"blk.{i}.attn_kv_a_norm.weight", (head_dim,), 0, _f32(torch.ones(head_dim))),
                # Real 2D attn_output_a.weight (group_in, o_groups * o_lora)
                (f"blk.{i}.attn_output_a.weight", (group_in, o_groups * o_lora), 8, _q8(torch.randn(o_groups * o_lora, group_in) * 0.05)),
                (f"blk.{i}.attn_output_b.weight", (o_groups * o_lora, h), 8, _q8(torch.randn(h, o_groups * o_lora) * 0.05)),
                (f"blk.{i}.hc_attn_fn.weight", (hc_dim, mix_hc), 0, _f32(torch.zeros(mix_hc, hc_dim))),
                (f"blk.{i}.hc_attn_base.weight", (mix_hc,), 0, _f32(torch.zeros(mix_hc))),
                (f"blk.{i}.hc_attn_scale.weight", (3,), 0, _f32(torch.ones(3))),
                (f"blk.{i}.hc_ffn_fn.weight", (hc_dim, mix_hc), 0, _f32(torch.zeros(mix_hc, hc_dim))),
                (f"blk.{i}.hc_ffn_base.weight", (mix_hc,), 0, _f32(torch.zeros(mix_hc))),
                (f"blk.{i}.hc_ffn_scale.weight", (3,), 0, _f32(torch.ones(3))),
                (f"blk.{i}.ffn_gate_inp.weight", (h, n_experts), 0, _f32(torch.randn(n_experts, h) * 0.05)),
                (f"blk.{i}.exp_probs_b.bias", (n_experts,), 0, _f32(torch.zeros(n_experts))),
                # Vision-only bias ignored gracefully
                (f"blk.{i}.exp_probs_b_vl.bias", (n_experts,), 0, _f32(torch.zeros(n_experts))),
                (f"blk.{i}.ffn_gate_exps.weight", (h, moe_inter, n_experts), 8, _q8(torch.randn(n_experts, moe_inter, h) * 0.05)),
                (f"blk.{i}.ffn_up_exps.weight", (h, moe_inter, n_experts), 8, _q8(torch.randn(n_experts, moe_inter, h) * 0.05)),
                (f"blk.{i}.ffn_down_exps.weight", (moe_inter, h, n_experts), 8, _q8(torch.randn(n_experts, h, moe_inter) * 0.05)),
                (f"blk.{i}.ffn_gate_shexp.weight", (h, moe_inter), 8, _q8(torch.randn(moe_inter, h) * 0.05)),
                (f"blk.{i}.ffn_up_shexp.weight", (h, moe_inter), 8, _q8(torch.randn(moe_inter, h) * 0.05)),
                (f"blk.{i}.ffn_down_shexp.weight", (moe_inter, h), 8, _q8(torch.randn(h, moe_inter) * 0.05)),
            ]
        )
    # Engram on layer 1
    tensors.extend(
        [
            ("blk.1.engram_gate.weight", (h, hc_mult), 0, _f32(torch.ones(hc_mult, h))),
            ("blk.1.engram_kv.weight", (64, h * (hc_mult + 1)), 8, _q8(torch.randn(h * (hc_mult + 1), 64) * 0.05)),
        ]
    )
    # Compressor + Indexer on layer 2
    tensors.extend(
        [
            ("blk.2.attn_compressor_kv.weight", (h, head_dim), 8, _q8(torch.randn(head_dim, h) * 0.05)),
            ("blk.2.attn_compressor_gate.weight", (h, head_dim), 8, _q8(torch.randn(head_dim, h) * 0.05)),
            ("blk.2.attn_compressor_norm.weight", (head_dim,), 0, _f32(torch.ones(head_dim))),
            ("blk.2.indexer.attn_k.weight", (head_dim, idx_dim), 8, _q8(torch.randn(idx_dim, head_dim) * 0.05)),
            ("blk.2.indexer.k_norm.weight", (idx_dim,), 0, _f32(torch.ones(idx_dim))),
            ("blk.2.indexer.attn_q_b.weight", (q_lora, idx_heads * idx_dim), 8, _q8(torch.randn(idx_heads * idx_dim, q_lora) * 0.05)),
            ("blk.2.indexer.proj.weight", (h, idx_heads), 8, _q8(torch.randn(idx_heads, h) * 0.05)),
        ]
    )

    gguf_path = write_gguf_atomic(tmp_path / "ds41-real-shape.gguf", version=3, kv_entries=kvs, tensors=tensors)
    model, _manifest, tier_specs = load_packed_gguf_model(
        gguf_path, device="cpu", compute_dtype=torch.float32, engram_offload="ram"
    )
    cfg = model.config
    assert cfg.o_lora_rank == o_lora
    assert cfg.o_groups == o_groups
    assert cfg.swiglu_limit == pytest.approx(12.0)
    assert cfg.hc_sinkhorn_iters == 16
    assert cfg.hc_eps == pytest.approx(1e-5)
    assert cfg.candidate_source_layer_id == 2
    assert cfg.candidate_topk_blocks == 64
    assert cfg.candidate_block_size == 8
    assert is_gguf_linear(model.model.layers[1].engram.wkv)
    assert tuple(model.model.layers[1].engram.gate_weight.shape) == (hc_mult, h)
    assert is_gguf_linear(model.model.layers[2].self_attn.compressor.wkv)
    assert is_gguf_linear(model.model.layers[2].self_attn.indexer.wk)
    ft = install_frozen_tables(model, mode="ram", device="cpu", tier_specs=tier_specs)
    assert ft["active"]
    ids = torch.randint(0, vocab, (2, 8))
    out = model(input_ids=ids, labels=ids, use_cache=False)
    assert out.loss is not None and torch.isfinite(out.loss)
    model.model.per_layer_token_embd.close()


def test_train_gguf_moe_tight_vram_autofit_and_catalog_recipes(tmp_path: Path, monkeypatch: Any) -> None:
    """Packed GGUF MoE under tight VRAM auto-selects paged_adamw_8bit + attention targets (never nf4)."""
    from types import SimpleNamespace

    from actuator.recipes import hardware, memory
    from actuator.recipes.schema import load_recipe
    from actuator.recipes.train import _fit_memory

    # 1. Both catalog recipes parse cleanly with attention targets & live repos
    repo_root = Path(__file__).resolve().parents[2]
    q4_rec = load_recipe(repo_root / "recipes/catalog/sft/qwen4-35b-gguf-8gb.yaml")
    assert list(q4_rec.lora.targets) == ["q_proj", "k_proj", "v_proj", "o_proj"]
    ds_rec = load_recipe(repo_root / "recipes/catalog/sft/deepseek-v4.1-flash-gguf-16gb.yaml")
    assert ds_rec.model == "AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF"
    assert ds_rec.gguf_file == "AD-IQ1_M/DeepSeek-V4.1-Flash-1214-AD-IQ1_M-00001-of-00007.gguf"
    assert list(ds_rec.lora.targets) == ["wq_a", "wq_b", "wkv", "wo_a", "wo_b"]

    # 2. _fit_memory on Qwen4-35B-A3B packed GGUF with --offload-layers auto --vram-limit-gb 8
    fake_cfg = {
        "model_type": "qwen4exp",
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "intermediate_size": 512,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": False,
        "num_local_experts": 512,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 512,
        "_actuator_gguf_meta": {
            "arch": "qwen4exp",
            "total_bytes": 21 * 1024**3,
            "non_layer_bytes": 1_200 * 1024**2,
            "layer_bytes": {i: 480 * 1024**2 for i in range(40)},
            "frozen_table_bytes": 10 * 1024**3,
            "param_count": 35_000_000_000,
            "quant_summary": "q4_k",
            "shard_count": 2,
        },
    }
    monkeypatch.setattr(memory, "read_config", lambda model, **kw: fake_cfg)
    monkeypatch.setattr(hardware, "host_memory", lambda: 64 * 1024**3)
    fake_machine = SimpleNamespace(
        kind="cuda",
        card_memory_gib=[24.0],
        gpu_memory_gib=[24.0],
        gpu_ids=[0],
    )
    monkeypatch.setattr(hardware, "detect", lambda: fake_machine)

    doc: dict[str, Any] = {
        "run": {"id": "q4-auto", "seed": 0},
        "model": str(tmp_path / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf"),
        "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
        "transform": {"kind": "sft", "dataset": "data.jsonl"},
        "training": {
            "engine": "actuator",
            "gguf_packed": "auto",
            "offload_layers": "auto",
            "vram_limit_gb": 8.0,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "max_length": 1024,
        },
    }
    comments: list[str] = []
    warned: list[tuple[str, str]] = []
    _fit_memory(
        doc,
        comments,
        typed={},
        machine=fake_machine,
        gpus=1,
        kind="sft",
        engine="actuator",
        offload=False,
        available={"training.optim": lambda: None, "quantization": lambda: None},
        out=tmp_path,
        warned=warned,
    )
    assert doc["training"].get("optim") == "paged_adamw_8bit"
    assert doc["lora"]["targets"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert "quantization" not in doc



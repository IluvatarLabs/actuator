"""Bit-exact GGML dequantization, ActuatorGGUFLinear autograd, UE8M0 scales & chunked CE parity."""

from __future__ import annotations

import importlib.util
import struct

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F
from torch import nn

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
)
from actuator.adapters.trl.fastpath.loss import (
    _head_problem,
    _project_packed_head_tiled,
    packed_chunked_causal_lm_loss,
)
from actuator.compress._gguf_contracts import (
    is_packed_expert_param,
    packed_expert_compute_dtype,
    packed_expert_logical_shape,
)


# ---------------------------------------------------------------------------
# 1. Exact GGML Format Table & Bit-Exact Dequantization Math
# ---------------------------------------------------------------------------


def test_ggml_format_table_coverage() -> None:
    required = (
        "f32",
        "f16",
        "bf16",
        "f8_e4m3",
        "f8_e4m3_b32",
        "q4_0",
        "q4_1",
        "q5_0",
        "q5_1",
        "q8_0",
        "q2_k",
        "q3_k",
        "q4_k",
        "q5_k",
        "q6_k",
        "iq2_xxs",
        "iq2_xs",
        "iq3_xxs",
        "iq1_s",
        "iq4_nl",
        "iq3_s",
        "iq2_s",
        "iq4_xs",
        "iq1_m",
        "tq1_0",
        "tq2_0",
        "mxfp4",
        "nvfp4",
        "q1_0",
        "q2_0",
        "ptq1_0",
    )
    for name in required:
        spec = get_ggml_format(name)
        assert spec.block_size >= 1 and spec.block_bytes >= 1
        assert GGML_FORMATS[spec.type_id] == spec
    assert get_ggml_format("f8_e4m3_b32").block_size == 32
    assert get_ggml_format("f8_e4m3_b32").block_bytes == 33


def test_dequant_q4_0_and_q8_0_roundtrip_and_exact_bits() -> None:
    # Q4_0: d=0.5, low nibble=9 (+1 -> +0.5), high nibble=6 (-2 -> -1.0)
    raw = torch.tensor(
        list(struct.pack("<e", 0.5) + bytes([9 | (6 << 4)] * 16)), dtype=torch.uint8
    ).unsqueeze(0)
    dec = dequantize_blocks_torch(raw, "q4_0")
    assert dec.shape == (1, 32)
    assert torch.allclose(dec[0, :16], torch.full((16,), 0.5))
    assert torch.allclose(dec[0, 16:], torch.full((16,), -1.0))

    # Q8_0 pack + dequant roundtrip
    torch.manual_seed(0)
    x = torch.randn(4, 64)
    packed = quantize_blocks_torch(x, "q8_0")
    assert tuple(packed.shape) == packed_byte_shape((4, 64), "q8_0")
    rec = dequantize_tensor_torch(packed, "q8_0", (4, 64))
    assert (rec - x).abs().max().item() < 0.05


def test_dequant_k_quants_and_i_quants_exact_math() -> None:
    # Q4_K: (d=1.0 * sc=2) * q=5 - (dmin=0.5 * m=1) = 9.5
    raw_q4k = torch.tensor(
        list(
            struct.pack("<ee", 1.0, 0.5)
            + bytes([2, 2, 2, 2, 1, 1, 1, 1, 0x12, 0x12, 0x12, 0x12])
            + bytes([0x55] * 128)
        ),
        dtype=torch.uint8,
    ).unsqueeze(0)
    assert torch.allclose(dequantize_blocks_torch(raw_q4k, "q4_k"), torch.full((1, 256), 9.5))

    # Q6_K: d=0.25 * scale=2 * (50 - 32) = 9.0
    raw_q6k = torch.tensor(
        list(bytes([0x22] * 128) + bytes([0xFF] * 64) + bytes([2] * 16) + struct.pack("<e", 0.25)),
        dtype=torch.uint8,
    ).unsqueeze(0)
    assert torch.allclose(dequantize_blocks_torch(raw_q6k, "q6_k"), torch.full((1, 256), 9.0))

    # Q2_K: 2.0 * 2 * 3 - 1.0 * 1 = 11.0
    raw_q2k = torch.tensor(
        list(bytes([0x12] * 16) + bytes([0xFF] * 64) + struct.pack("<ee", 2.0, 1.0)),
        dtype=torch.uint8,
    ).unsqueeze(0)
    assert torch.allclose(dequantize_blocks_torch(raw_q2k, "q2_k"), torch.full((1, 256), 11.0))

    # Q3_K: 0.5 * 2 * 1 = 1.0
    raw_q3k = torch.tensor(
        list(
            bytes([0xFF] * 32)
            + bytes([0x55] * 64)
            + bytes([0x22] * 8 + [0xAA] * 4)
            + struct.pack("<e", 0.5)
        ),
        dtype=torch.uint8,
    ).unsqueeze(0)
    assert torch.allclose(dequantize_blocks_torch(raw_q3k, "q3_k"), torch.full((1, 256), 1.0))

    # IQ4_NL: d=0.5 * kvalues[9]=13 = 6.5
    raw_iq4nl = torch.tensor(
        list(struct.pack("<e", 0.5) + bytes([0x99] * 16)), dtype=torch.uint8
    ).unsqueeze(0)
    assert torch.allclose(dequantize_blocks_torch(raw_iq4nl, "iq4_nl"), torch.full((1, 32), 6.5))

    # IQ4_XS: d=0.5 * scale=+2 * kvalues[8]=1 = 1.0
    raw_iq4xs = torch.tensor(
        list(struct.pack("<eH", 0.5, 0xAAAA) + bytes([0x22] * 4) + bytes([0x88] * 128)),
        dtype=torch.uint8,
    ).unsqueeze(0)
    assert torch.allclose(dequantize_blocks_torch(raw_iq4xs, "iq4_xs"), torch.full((1, 256), 1.0))

    # IQ1_S & IQ2_XXS LUT bit-exact parity
    raw_iq1s = torch.tensor(
        list(struct.pack("<e", 1.0) + bytes([0] * 48)), dtype=torch.uint8
    ).unsqueeze(0)
    assert torch.allclose(
        dequantize_blocks_torch(raw_iq1s, "iq1_s")[0, :8], get_iq_lut("iq1_s_grid")[0] + 0.125
    )

    raw_iq2xxs = torch.tensor(
        list(struct.pack("<e", 2.0) + bytes([0] * 64)), dtype=torch.uint8
    ).unsqueeze(0)
    assert torch.allclose(
        dequantize_blocks_torch(raw_iq2xxs, "iq2_xxs")[0, :8], 0.25 * get_iq_lut("iq2_xxs_grid")[0]
    )

    # MXFP4 & F8_E4M3_B32
    raw_mxfp4 = torch.tensor([128] + [0x32] * 16, dtype=torch.uint8).unsqueeze(0)
    dec_mxfp4 = dequantize_blocks_torch(raw_mxfp4, "mxfp4")
    assert torch.allclose(dec_mxfp4[0, :16], torch.full((16,), 2.0))
    assert torch.allclose(dec_mxfp4[0, 16:], torch.full((16,), 3.0))

    raw_fp8 = torch.tensor([128] + [0x38] * 32, dtype=torch.uint8).unsqueeze(0)
    assert torch.allclose(
        dequantize_blocks_torch(raw_fp8, GGML_TYPE_F8_E4M3_B32), torch.full((1, 32), 2.0)
    )

    # Every remaining quantized format produces finite values of expected shape
    for fmt in (
        "q4_1",
        "q5_0",
        "q5_1",
        "q5_k",
        "iq2_xs",
        "iq2_s",
        "iq3_xxs",
        "iq3_s",
        "iq1_m",
        "tq1_0",
        "tq2_0",
        "ptq1_0",
        "nvfp4",
        "q1_0",
        "q2_0",
        "f8_e4m3",
    ):
        spec = get_ggml_format(fmt)
        out = dequantize_blocks_torch(torch.zeros((2, spec.block_bytes), dtype=torch.uint8), fmt)
        assert out.shape == (2, spec.block_size) and torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# 2. ActuatorGGUFLinear Autograd, Row-Slice & 1D/3D Weight Scales
# ---------------------------------------------------------------------------


def test_actuator_gguf_linear_autograd_slice_and_row_scales() -> None:
    torch.manual_seed(42)
    w_ref = torch.randn(48, 64, dtype=torch.float32) * 0.2
    packed = quantize_blocks_torch(w_ref, "q8_0")
    w_dec = dequantize_tensor_torch(packed, "q8_0", (48, 64), dtype=torch.float32)
    bias = torch.randn(48, dtype=torch.float32) * 0.1

    lin = ActuatorGGUFLinear(64, 48, "q8_0", packed, bias=bias, compute_dtype=torch.float32)
    assert is_gguf_linear(lin) and not is_gguf_output_head(lin)
    assert lin.weight.dtype == torch.uint8 and not lin.weight.requires_grad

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
    torch.testing.assert_close(y.detach(), y_ref.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)

    # Finite-difference gradient check on fused row slice [16:48]
    lin_slice = ActuatorGGUFLinear(
        64, 48, "q8_0", packed, compute_dtype=torch.float32, row_offset=16, row_count=32
    )
    assert lin_slice.out_features == 32
    xs = torch.randn(2, 64, dtype=torch.float32, requires_grad=True)
    g = torch.randn(2, 32, dtype=torch.float32)
    lin_slice(xs).backward(g)
    eps = 1e-3
    for i in range(2):
        for j in range(0, 64, 8):
            xp, xm = xs.detach().clone(), xs.detach().clone()
            xp[i, j] += eps
            xm[i, j] -= eps
            num_grad = ((lin_slice(xp) * g).sum() - (lin_slice(xm) * g).sum()) / (2 * eps)
            assert abs(num_grad.item() - xs.grad[i, j].item()) < 2e-3

    # Square (64, 64) 1D & 3D per-row weight_scale slicing catches row-vs-col broadcasting bugs
    sq_packed = quantize_blocks_torch(torch.randn(64, 64) * 0.2, "q8_0")
    sq_base = dequantize_tensor_torch(sq_packed, "q8_0", (64, 64), dtype=torch.float32)
    scale_1d = torch.linspace(0.5, 2.0, 64, dtype=torch.float32)
    w_scaled_ref = sq_base * scale_1d.unsqueeze(1)
    xq = torch.randn(3, 64, dtype=torch.float32)

    lin_full = ActuatorGGUFLinear(
        64, 64, "q8_0", sq_packed, compute_dtype=torch.float32, weight_scale=scale_1d
    )
    lin_row = ActuatorGGUFLinear(
        64,
        64,
        "q8_0",
        sq_packed,
        compute_dtype=torch.float32,
        row_offset=16,
        row_count=32,
        weight_scale=scale_1d,
    )
    lin_3d = ActuatorGGUFLinear(
        64,
        64,
        "q8_0",
        sq_packed,
        compute_dtype=torch.float32,
        row_offset=16,
        row_count=16,
        weight_scale=scale_1d.reshape(4, 16, 1),
    )
    torch.testing.assert_close(lin_full(xq), F.linear(xq, w_scaled_ref), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lin_row(xq), F.linear(xq, w_scaled_ref[16:48]), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lin_3d(xq), F.linear(xq, w_scaled_ref[16:32]), rtol=1e-5, atol=1e-5)
    clear_scratch_cache()


# ---------------------------------------------------------------------------
# 3. UE8M0 OCP Scale Semantics & Grouped MoE Autograd
# ---------------------------------------------------------------------------


def test_ue8m0_ocp_scales_fp32_lora_and_grouped_mm() -> None:
    # OCP UE8M0: e==0 -> 2^-127 (never 0.0), e==255 -> NaN
    raw_zero = torch.tensor([[0] + [0x38] * 32], dtype=torch.uint8)
    dec_zero = dequantize_blocks_torch(raw_zero, GGML_TYPE_F8_E4M3_B32)
    assert torch.allclose(dec_zero, torch.full((1, 32), 2.0**-127), rtol=0, atol=0)

    raw_nan = torch.tensor([[255] + [0x38] * 32], dtype=torch.uint8)
    assert torch.isnan(dequantize_blocks_torch(raw_nan, GGML_TYPE_F8_E4M3_B32)).all()

    # ActuatorGGUFLoraLayer keeps trainable LoRA weights in float32 under float16 compute_dtype
    if importlib.util.find_spec("peft") is not None:
        from peft import LoraConfig

        packed_q = quantize_blocks_torch(torch.randn(32, 64) * 0.2, "q4_0")
        lin_fp16 = ActuatorGGUFLinear(64, 32, "q4_0", packed_q, compute_dtype=torch.float16)
        lora_fp16 = ActuatorGGUFLoraLayer(
            lin_fp16, "default", config=LoraConfig(r=4, lora_alpha=8), r=4, lora_alpha=8
        )
        assert lora_fp16.lora_A["default"].weight.dtype == torch.float32
        assert lora_fp16.lora_B["default"].weight.dtype == torch.float32

    # Active-expert-only gguf_grouped_mm with Q4_0
    torch.manual_seed(7)
    num_e, out_d, in_d = 6, 32, 64
    packed_e = quantize_blocks_torch(torch.randn(num_e, out_d, in_d) * 0.2, "q4_0")
    param = ActuatorGGUFExpertParam(
        packed_e, ggml_type="q4_0", logical_shape=(num_e, out_d, in_d), compute_dtype=torch.float32
    )
    assert is_packed_expert_param(param)
    assert packed_expert_logical_shape(param) == (num_e, out_d, in_d)
    assert packed_expert_compute_dtype(param) == torch.float32

    counts = torch.tensor([3, 0, 2, 1, 0, 4], dtype=torch.int32)
    x = torch.randn(10, in_d, dtype=torch.float32, requires_grad=True)
    y = gguf_grouped_mm(
        x, param.data, counts, "q4_0", (num_e, out_d, in_d), compute_dtype=torch.float32
    )
    g = torch.randn_like(y)
    y.backward(g)

    w_dec = param.dequantize(torch.float32)
    x_ref = x.detach().clone().requires_grad_(True)
    parts, pos = [], 0
    for e_idx, c in enumerate(counts.tolist()):
        if c > 0:
            parts.append(x_ref[pos : pos + c] @ w_dec[e_idx].t())
            pos += c
    y_ref = torch.cat(parts, dim=0)
    y_ref.backward(g)
    torch.testing.assert_close(y.detach(), y_ref.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)

    # Transposed grouped experts with per-expert packed_scales
    scales = torch.tensor([0.5, 1.5, 2.0, 0.25], dtype=torch.float32)
    packed_t = quantize_blocks_torch(torch.randn(4, out_d, in_d) * 0.2, "q8_0")
    p_trans = ActuatorGGUFExpertParam(
        packed_t,
        ggml_type="q8_0",
        logical_shape=(4, in_d, out_d),
        compute_dtype=torch.float32,
        packed_scales=scales,
        packed_transposed=True,
    )
    full_dec = p_trans.dequantize(torch.float32)
    torch.testing.assert_close(
        p_trans.dequant_expert_slice([1, 3], torch.float32), full_dec[[1, 3]], rtol=1e-5, atol=1e-5
    )

    xt = torch.randn(6, in_d, dtype=torch.float32, requires_grad=True)
    yt = gguf_grouped_mm(
        xt,
        p_trans.data,
        torch.tensor([2, 0, 3, 1], dtype=torch.int32),
        "q8_0",
        p_trans.packed_shape,
        compute_dtype=torch.float32,
        weight_scale=p_trans.packed_scales,
    )
    gt = torch.randn_like(yt)
    yt.backward(gt)
    xt_ref = xt.detach().clone().requires_grad_(True)
    yt_ref = torch.cat(
        [xt_ref[0:2] @ full_dec[0], xt_ref[2:5] @ full_dec[2], xt_ref[5:6] @ full_dec[3]], dim=0
    )
    yt_ref.backward(gt)
    torch.testing.assert_close(yt.detach(), yt_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(xt.grad, xt_ref.grad, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Chunked Causal-LM Cross-Entropy Parity & Edge Cases
# ---------------------------------------------------------------------------


def test_packed_chunked_ce_parity_and_edge_cases() -> None:
    torch.manual_seed(11)
    vocab, hidden = 128, 64
    packed = quantize_blocks_torch(torch.randn(vocab, hidden) * 0.2, "q8_0")
    scale_1d = torch.linspace(0.5, 2.0, vocab, dtype=torch.float32)
    head = ActuatorGGUFOutputHead(
        hidden, vocab, "q8_0", packed, compute_dtype=torch.float32, weight_scale=scale_1d
    )
    assert is_gguf_output_head(head)

    class _HeadContainer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_model = nn.Identity()
            self.lm_head = head

    problem = _head_problem(_HeadContainer(), "fallback")
    assert problem is not None and "ActuatorGGUFOutputHead" in problem

    w_dec = head.dequantize(torch.float32)
    x_proj = torch.randn(3, hidden, dtype=torch.float32)
    torch.testing.assert_close(
        _project_packed_head_tiled(head, x_proj, vocab_tile=16),
        F.linear(x_proj, w_dec),
        rtol=1e-5,
        atol=1e-5,
    )

    # Exact loss & dH gradient parity vs full-logits F.cross_entropy (softcap=0 and softcap=15)
    h = torch.randn(2, 9, hidden, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, vocab, (2, 9))
    labels[:, :2] = -100
    labels[1, 5] = -100
    for softcap in (0.0, 15.0):
        hp = h.detach().clone().requires_grad_(True)
        loss_p = packed_chunked_causal_lm_loss(head, hp, labels, chunk_size=3, softcap=softcap)
        loss_p.backward()

        hr = h.detach().clone().requires_grad_(True)
        logits = F.linear(hr[:, :-1, :], w_dec)
        if softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        loss_r = F.cross_entropy(
            logits.reshape(-1, vocab), labels[:, 1:].reshape(-1), ignore_index=-100
        )
        loss_r.backward()
        torch.testing.assert_close(loss_p.detach(), loss_r.detach(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(hp.grad, hr.grad, atol=1e-5, rtol=1e-5)

    # Edge cases: 1-token batch (0 shifted positions) and all -100 labels keep clean zero grad
    for h_edge, lbl_edge in (
        (torch.randn(2, 1, hidden, requires_grad=True), torch.tensor([[5], [7]], dtype=torch.long)),
        (torch.randn(2, 4, hidden, requires_grad=True), torch.full((2, 4), -100, dtype=torch.long)),
    ):
        loss_e, correct_e, entropy_e, valid_e = packed_chunked_causal_lm_loss(
            head, h_edge, lbl_edge, return_metrics=True
        )
        assert loss_e.requires_grad and float(loss_e.item()) == 0.0
        assert (
            float(correct_e.item()) == 0.0
            and float(entropy_e.item()) == 0.0
            and int(valid_e.item()) == 0
        )
        loss_e.backward()
        assert h_edge.grad is not None and torch.all(h_edge.grad == 0.0)

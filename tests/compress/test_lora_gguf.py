"""Tests for one-pass native GGUF LoRA export, CLI wiring, and llama-server --lora verdict."""

from __future__ import annotations

import argparse
import json
import math
import stat
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from actuator.actuators.export import ExportRefused, export_lora_gguf
from actuator.cli import artifact as artifact_cli
from actuator.compress._gguf_contracts import (
    FusedSliceSpec,
    GgufBaseManifest,
    write_gguf_base_manifest,
)
from actuator.compress._gguf_io import (
    GGML_TYPE_BY_NAME,
    GGUF_VALUE_STRING,
    GGUFKVEntry,
    encode_kv_value,
    kv_get,
    read_gguf_header,
    write_gguf_atomic,
)
from actuator.compress.lora_gguf import (
    dequantize_q8_0,
    encode_lora_tensor,
    export_peft_to_lora_gguf,
    quantize_q8_0,
)
from actuator.errors import ActuatorRefusal
from actuator.eval import quantized as quantized_eval


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray], *, bf16: bool = False) -> None:
    """Write a minimal valid .safetensors file (float32 or bf16) without third-party safetensors."""
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        f32 = np.ascontiguousarray(arr, dtype="<f4")
        if bf16:
            u32 = f32.view("<u4")
            raw = ((u32 + np.uint32(0x00007FFF)) >> np.uint32(16)).astype("<u2").tobytes()
            dtype_tag = "BF16"
        else:
            raw = f32.tobytes()
            dtype_tag = "F32"
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(f32.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)


def _read_gguf_tensor_f32(gguf_path: Path, tensor_name: str) -> tuple[np.ndarray, int]:
    """Read a tensor from a GGUF file back into a C-order float32 numpy array."""
    header = read_gguf_header(gguf_path)
    info = header.tensor_map[tensor_name]
    abs_off = header.tensor_abs_offset(info)
    with gguf_path.open("rb") as fh:
        fh.seek(abs_off)
        raw = fh.read(info.nbytes)
    shape = tuple(reversed(info.dims))
    if info.ggml_type == GGML_TYPE_BY_NAME["f32"].type_id:
        arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    elif info.ggml_type == GGML_TYPE_BY_NAME["f16"].type_id:
        arr = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    elif info.ggml_type == GGML_TYPE_BY_NAME["bf16"].type_id:
        u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
        arr = (u16.astype(np.uint32) << np.uint32(16)).view("<f4").copy()
    elif info.ggml_type == GGML_TYPE_BY_NAME["q8_0"].type_id:
        arr = dequantize_q8_0(raw, shape)
    else:
        raise AssertionError(f"Unexpected ggml_type {info.ggml_type}")
    return arr, info.ggml_type


def _write_dummy_base_gguf(
    path: Path,
    *,
    arch: str,
    tensors: list[tuple[str, tuple[int, ...]]],
) -> Path:
    """Write a tiny valid float32 base GGUF for architecture and shape validation tests."""
    f32_id = GGML_TYPE_BY_NAME["f32"].type_id
    kvs = [
        GGUFKVEntry(
            key="general.architecture",
            value_type=GGUF_VALUE_STRING,
            raw_value=encode_kv_value(GGUF_VALUE_STRING, arch),
        ),
        GGUFKVEntry(
            key="general.type",
            value_type=GGUF_VALUE_STRING,
            raw_value=encode_kv_value(GGUF_VALUE_STRING, "model"),
        ),
    ]
    planned = [
        (name, dims, f32_id, b"\x00" * (4 * math.prod(dims)))
        for name, dims in tensors
    ]
    return write_gguf_atomic(path, version=3, kv_entries=kvs, tensors=planned)


def test_q8_0_quantize_dequantize_accuracy_and_fallback() -> None:
    rng = np.random.default_rng(42)
    x = rng.standard_normal((8, 64)).astype(np.float32) * 0.5
    x[3, :] = 0.0  # all-zero row must not produce NaN

    raw = quantize_q8_0(x)
    assert len(raw) == (8 * 64 // 32) * 34
    recon = dequantize_q8_0(raw, x.shape)
    assert np.all(np.isfinite(recon))
    assert np.all(recon[3] == 0.0)
    # Q8_0 max error is bounded by ~0.5 * (amax / 127) + fp16 rounding.
    max_err = float(np.max(np.abs(x - recon)))
    assert max_err < 0.02

    # Generic dims[0] % 32 != 0 -> f16 fallback
    q8_id = GGML_TYPE_BY_NAME["q8_0"].type_id
    f16_id = GGML_TYPE_BY_NAME["f16"].type_id

    dims_a, type_a, _ = encode_lora_tensor(np.ones((16, 64), dtype=np.float32), "q8_0")
    assert dims_a == (64, 16)
    assert type_a == q8_id

    dims_b, type_b, _ = encode_lora_tensor(np.ones((64, 16), dtype=np.float32), "q8_0")
    assert dims_b == (16, 64)
    assert type_b == f16_id

    dims_odd, type_odd, _ = encode_lora_tensor(np.ones((16, 48), dtype=np.float32), "q8_0")
    assert dims_odd == (48, 16)
    assert type_odd == f16_id

    dims_b32, type_b32, _ = encode_lora_tensor(np.ones((64, 32), dtype=np.float32), "q8_0")
    assert dims_b32 == (32, 64)
    assert type_b32 == q8_id


@pytest.mark.parametrize("lora_dtype", ["q8_0", "f16", "bf16", "f32"])
def test_roundtrip_metadata_and_dtypes(tmp_path: Path, lora_dtype: str) -> None:
    rng = np.random.default_rng(7)
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 16,
                "lora_alpha": 32,
                "use_rslora": False,
                "target_modules": ["q_proj"],
            }
        ),
        encoding="utf-8",
    )
    a_w = rng.standard_normal((16, 64)).astype(np.float32) * 0.1
    b_w = rng.standard_normal((64, 16)).astype(np.float32) * 0.1
    _write_safetensors(
        adapter_dir / "adapter_model.safetensors",
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": a_w,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": b_w,
        },
        bf16=True,
    )
    manifest = GgufBaseManifest(
        architecture="qwen3",
        base_gguf_paths=("/models/qwen3-q4.gguf",),
        base_gguf_repo="example/qwen3-gguf",
        base_gguf_file="qwen3-q4.gguf",
        base_gguf_sha256="a" * 64,
        base_gguf_size=12345678,
        hf_to_gguf={"model.layers.0.self_attn.q_proj": "blk.0.attn_q.weight"},
    )
    write_gguf_base_manifest(adapter_dir, manifest)

    out_path = tmp_path / f"adapter-{lora_dtype}.gguf"
    written = export_peft_to_lora_gguf(adapter_dir, out_path, lora_dtype=lora_dtype)
    assert written == out_path

    header = read_gguf_header(out_path)
    assert header.version == 3
    assert kv_get(header, "general.architecture") == "qwen3"
    assert kv_get(header, "general.type") == "adapter"
    assert kv_get(header, "adapter.type") == "lora"
    assert math.isclose(float(kv_get(header, "adapter.lora.alpha")), 32.0, rel_tol=1e-6)
    assert kv_get(header, "adapter.actuator.base_gguf") == "qwen3-q4.gguf"
    assert kv_get(header, "adapter.actuator.base_gguf_sha256") == "a" * 64
    assert kv_get(header, "adapter.actuator.base_gguf_size") == 12345678
    assert kv_get(header, "adapter.actuator.base_gguf_repo") == "example/qwen3-gguf"

    a_info = header.tensor_map["blk.0.attn_q.weight.lora_a"]
    b_info = header.tensor_map["blk.0.attn_q.weight.lora_b"]
    assert a_info.dims == (64, 16)
    assert b_info.dims == (16, 64)
    if lora_dtype == "q8_0":
        assert a_info.ggml_type == GGML_TYPE_BY_NAME["q8_0"].type_id
        assert b_info.ggml_type == GGML_TYPE_BY_NAME["f16"].type_id  # dims[0]=16 % 32 != 0
    else:
        assert a_info.ggml_type == GGML_TYPE_BY_NAME[lora_dtype].type_id
        assert b_info.ggml_type == GGML_TYPE_BY_NAME[lora_dtype].type_id


def test_rslora_and_alpha_pattern_scaling_math(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 16,
                "lora_alpha": 16,
                "use_rslora": True,
                "alpha_pattern": {"k_proj": 48},
                "rank_pattern": {"k_proj": 9},
            }
        ),
        encoding="utf-8",
    )
    a_q = rng.standard_normal((16, 64)).astype(np.float32)
    b_q = rng.standard_normal((32, 16)).astype(np.float32)
    a_k = rng.standard_normal((9, 64)).astype(np.float32)
    b_k = rng.standard_normal((32, 9)).astype(np.float32)
    _write_safetensors(
        adapter_dir / "adapter_model.safetensors",
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": a_q,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": b_q,
            "base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight": a_k,
            "base_model.model.model.layers.0.self_attn.k_proj.lora_B.weight": b_k,
        },
    )
    base_gguf = _write_dummy_base_gguf(
        tmp_path / "base.gguf",
        arch="llama",
        tensors=[
            ("blk.0.attn_q.weight", (64, 32)),
            ("blk.0.attn_k.weight", (64, 32)),
        ],
    )
    out_path = tmp_path / "lora.gguf"
    export_peft_to_lora_gguf(adapter_dir, out_path, base_gguf=base_gguf, lora_dtype="f32")

    header = read_gguf_header(out_path)
    alpha_gguf = float(kv_get(header, "adapter.lora.alpha"))

    # Verify exact llama.cpp runtime delta: (alpha_gguf / rank) * (B_gguf @ A_gguf) == s_peft * (B @ A)
    aq_g, _ = _read_gguf_tensor_f32(out_path, "blk.0.attn_q.weight.lora_a")
    bq_g, _ = _read_gguf_tensor_f32(out_path, "blk.0.attn_q.weight.lora_b")
    delta_q_runtime = (alpha_gguf / 16.0) * (bq_g @ aq_g)
    delta_q_peft = (16.0 / math.sqrt(16.0)) * (b_q @ a_q)
    np.testing.assert_allclose(delta_q_runtime, delta_q_peft, rtol=1e-5, atol=1e-5)

    ak_g, _ = _read_gguf_tensor_f32(out_path, "blk.0.attn_k.weight.lora_a")
    bk_g, _ = _read_gguf_tensor_f32(out_path, "blk.0.attn_k.weight.lora_b")
    delta_k_runtime = (alpha_gguf / 9.0) * (bk_g @ ak_g)
    delta_k_peft = (48.0 / math.sqrt(9.0)) * (b_k @ a_k)
    np.testing.assert_allclose(delta_k_runtime, delta_k_peft, rtol=1e-5, atol=1e-5)


def test_fused_tensor_block_diagonal_full_and_partial_slices(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 8,
                "lora_alpha": 16,
                "use_rslora": True,
                "alpha_pattern": {"in_proj_z": 32},
                "rank_pattern": {"in_proj_z": 16},
            }
        ),
        encoding="utf-8",
    )
    # Full fused slice: attn_qkv_gate = [in_proj_qkv (48 rows), in_proj_z (24 rows)]
    a_qkv = rng.standard_normal((8, 64)).astype(np.float32)
    b_qkv = rng.standard_normal((48, 8)).astype(np.float32)
    a_z = rng.standard_normal((16, 64)).astype(np.float32)
    b_z = rng.standard_normal((24, 16)).astype(np.float32)
    # Partial fused slice: ssm_beta_alpha = [in_proj_b (16 rows, UNADAPTED), in_proj_a (16 rows, ADAPTED)]
    a_alpha = rng.standard_normal((8, 64)).astype(np.float32)
    b_alpha = rng.standard_normal((16, 8)).astype(np.float32)

    _write_safetensors(
        adapter_dir / "adapter_model.safetensors",
        {
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": a_qkv,
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": b_qkv,
            "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_A.weight": a_z,
            "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_B.weight": b_z,
            "base_model.model.model.layers.0.linear_attn.in_proj_a.lora_A.weight": a_alpha,
            "base_model.model.model.layers.0.linear_attn.in_proj_a.lora_B.weight": b_alpha,
        },
    )
    base_gguf = _write_dummy_base_gguf(
        tmp_path / "base.gguf",
        arch="qwen4exp",
        tensors=[
            ("blk.0.attn_qkv_gate.weight", (64, 72)),
            ("blk.0.ssm_beta_alpha.weight", (64, 32)),
        ],
    )
    manifest = GgufBaseManifest(
        architecture="qwen4exp",
        base_gguf_paths=(str(base_gguf),),
        fused_slices=(
            FusedSliceSpec(
                gguf_tensor="blk.0.attn_qkv_gate.weight",
                hf_modules=(
                    "model.layers.0.linear_attn.in_proj_qkv",
                    "model.layers.0.linear_attn.in_proj_z",
                ),
                row_offsets=(0, 48),
                row_counts=(48, 24),
                total_rows=72,
            ),
            FusedSliceSpec(
                gguf_tensor="blk.0.ssm_beta_alpha.weight",
                hf_modules=(
                    "model.layers.0.linear_attn.in_proj_b",
                    "model.layers.0.linear_attn.in_proj_a",
                ),
                row_offsets=(0, 16),
                row_counts=(16, 16),
                total_rows=32,
            ),
        ),
    )
    write_gguf_base_manifest(adapter_dir, manifest)

    out_path = tmp_path / "fused.gguf"
    export_peft_to_lora_gguf(adapter_dir, out_path, lora_dtype="f32")
    header = read_gguf_header(out_path)
    alpha_gguf = float(kv_get(header, "adapter.lora.alpha"))

    # Full fused: R = 8 + 16 = 24
    af_qkv, _ = _read_gguf_tensor_f32(out_path, "blk.0.attn_qkv_gate.weight.lora_a")
    bf_qkv, _ = _read_gguf_tensor_f32(out_path, "blk.0.attn_qkv_gate.weight.lora_b")
    assert af_qkv.shape == (24, 64)
    assert bf_qkv.shape == (72, 24)
    runtime_full = (alpha_gguf / 24.0) * (bf_qkv @ af_qkv)
    expected_full = np.vstack(
        [
            (16.0 / math.sqrt(8.0)) * (b_qkv @ a_qkv),
            (32.0 / math.sqrt(16.0)) * (b_z @ a_z),
        ]
    )
    np.testing.assert_allclose(runtime_full, expected_full, rtol=1e-5, atol=1e-5)

    # Partial fused: R = 8, rows [0:16] zero-padded, rows [16:32] adapted
    af_ba, _ = _read_gguf_tensor_f32(out_path, "blk.0.ssm_beta_alpha.weight.lora_a")
    bf_ba, _ = _read_gguf_tensor_f32(out_path, "blk.0.ssm_beta_alpha.weight.lora_b")
    assert af_ba.shape == (8, 64)
    assert bf_ba.shape == (32, 8)
    assert np.all(bf_ba[:16, :] == 0.0)
    runtime_partial = (alpha_gguf / 8.0) * (bf_ba @ af_ba)
    expected_partial = np.vstack(
        [
            np.zeros((16, 64), dtype=np.float32),
            (16.0 / math.sqrt(8.0)) * (b_alpha @ a_alpha),
        ]
    )
    np.testing.assert_allclose(runtime_partial, expected_partial, rtol=1e-5, atol=1e-5)


def test_token_embd_lora_a_transposed_and_3d_experts(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 16, "lora_alpha": 16}),
        encoding="utf-8",
    )
    vocab, hidden, n_exp, in_f, out_f = 128, 64, 4, 64, 32
    emb_a = rng.standard_normal((16, vocab)).astype(np.float32)
    emb_b = rng.standard_normal((hidden, 16)).astype(np.float32)
    exp_a = rng.standard_normal((n_exp, 16, in_f)).astype(np.float32)
    exp_b = rng.standard_normal((n_exp, out_f, 16)).astype(np.float32)

    _write_safetensors(
        adapter_dir / "adapter_model.safetensors",
        {
            "base_model.model.model.embed_tokens.lora_embedding_A": emb_a,
            "base_model.model.model.embed_tokens.lora_embedding_B": emb_b,
            "base_model.model.model.layers.0.mlp.experts.gate_proj.lora_A.weight": exp_a,
            "base_model.model.model.layers.0.mlp.experts.gate_proj.lora_B.weight": exp_b,
        },
    )
    base_gguf = _write_dummy_base_gguf(
        tmp_path / "base.gguf",
        arch="qwen3moe",
        tensors=[
            ("token_embd.weight", (hidden, vocab)),
            ("blk.0.ffn_gate_exps.weight", (in_f, out_f, n_exp)),
        ],
    )
    out_path = tmp_path / "emb_exp.gguf"
    export_peft_to_lora_gguf(adapter_dir, out_path, base_gguf=base_gguf, lora_dtype="q8_0")

    header = read_gguf_header(out_path)
    # token_embd.weight.lora_a must be transposed: numpy (vocab, r) -> GGUF dims (r, vocab)
    ea_info = header.tensor_map["token_embd.weight.lora_a"]
    eb_info = header.tensor_map["token_embd.weight.lora_b"]
    assert ea_info.dims == (16, vocab)
    assert eb_info.dims == (16, hidden)
    ea_arr, _ = _read_gguf_tensor_f32(out_path, "token_embd.weight.lora_a")
    np.testing.assert_allclose(ea_arr, emb_a.T, rtol=1e-2, atol=1e-2)

    # 3D stacked experts: lora_a dims (in_f, r, n_exp) [q8_0], lora_b dims (r, out_f, n_exp) [f16]
    xa_info = header.tensor_map["blk.0.ffn_gate_exps.weight.lora_a"]
    xb_info = header.tensor_map["blk.0.ffn_gate_exps.weight.lora_b"]
    assert xa_info.dims == (in_f, 16, n_exp)
    assert xb_info.dims == (16, out_f, n_exp)
    assert xa_info.ggml_type == GGML_TYPE_BY_NAME["q8_0"].type_id
    assert xb_info.ggml_type == GGML_TYPE_BY_NAME["f16"].type_id


def test_export_lora_gguf_wrapper_validation(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}),
        encoding="utf-8",
    )
    _write_safetensors(
        adapter_dir / "adapter_model.safetensors",
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": np.ones((8, 64), dtype=np.float32),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": np.ones((64, 8), dtype=np.float32),
        },
    )
    write_gguf_base_manifest(adapter_dir, GgufBaseManifest(architecture="llama"))

    out_file = tmp_path / "out.gguf"
    art = export_lora_gguf(adapter_dir, out_file, lora_dtype="q8_0")
    assert art.format == "lora-gguf"
    assert art.metadata["general_type"] == "adapter"
    assert art.metadata["adapter_type"] == "lora"
    assert art.metadata["architecture"] == "llama"
    assert art.metadata["tensor_count"] == 2
    assert art.digest and art.digest.startswith("sha256:")

    # Refuses overwriting existing destination
    with pytest.raises(ExportRefused):
        export_lora_gguf(adapter_dir, out_file)

    # Refuses non-.gguf destination
    with pytest.raises(ExportRefused):
        export_lora_gguf(adapter_dir, tmp_path / "bad.bin")

    # Refuses GGUF that is not general.type=adapter / adapter.type=lora
    def fake_bad_converter(_src: Any, dst: Path, **_kw: Any) -> None:
        _write_dummy_base_gguf(dst, arch="llama", tensors=[("blk.0.attn_q.weight", (32, 32))])

    with pytest.raises(ExportRefused, match="general.type='adapter'"):
        export_lora_gguf(adapter_dir, tmp_path / "wrong_type.gguf", converter=fake_bad_converter)


def test_cli_export_lora_gguf_bypasses_whole_and_preserves_compat_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 16, "lora_alpha": 16}),
        encoding="utf-8",
    )
    _write_safetensors(
        adapter_dir / "adapter_model.safetensors",
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": np.ones((16, 64), dtype=np.float32),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": np.ones((64, 16), dtype=np.float32),
        },
    )
    write_gguf_base_manifest(
        adapter_dir,
        GgufBaseManifest(architecture="qwen3", base_gguf_file="qwen3-q4.gguf"),
    )

    # Guard: _whole must NEVER be invoked for --lora-gguf!
    def fail_if_whole_called(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("_whole() must never be called for --lora-gguf!")

    monkeypatch.setattr(artifact_cli, "_whole", fail_if_whole_called)

    # Verify _precheck_export_compat preserves artifact_kind="peft-adapter" when block exists
    seen_kinds: list[str] = []
    from actuator.recipes import compat as compat_mod

    orig_validate = compat_mod.validate_block

    def spy_validate(block: str, traits: Any, **kw: Any) -> Any:
        seen_kinds.append(traits.artifact_kind)
        return compat_mod.CompatReport(state="compatible", issues=())

    monkeypatch.setitem(compat_mod.BLOCKS, "export-lora-gguf", compat_mod.BLOCKS["export-gguf"])
    monkeypatch.setattr(compat_mod, "validate_block", spy_validate)

    parser = argparse.ArgumentParser()
    artifact_cli.add_export_arguments(parser)
    out_dir = tmp_path / "exported"
    args = parser.parse_args([str(adapter_dir), "--lora-gguf", "--lora-dtype", "q8_0", "--out", str(out_dir)])
    rc = artifact_cli.export(args)
    assert rc == 0
    assert seen_kinds == ["peft-adapter"]
    assert (out_dir / "adapter.gguf").is_file()
    hdr = read_gguf_header(out_dir / "adapter.gguf")
    assert kv_get(hdr, "adapter.type") == "lora"

    # --lora-dtype without --lora-gguf is refused
    monkeypatch.setattr(compat_mod, "validate_block", orig_validate)
    bad_args = parser.parse_args(
        [str(adapter_dir), "--adapter", "--lora-dtype", "q8_0", "--out", str(tmp_path / "out2")]
    )
    with pytest.raises(ActuatorRefusal, match="--lora-dtype"):
        artifact_cli.export(bad_args)


def test_judge_lora_gguf_sequential_llama_server_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build valid base.gguf and adapter.gguf
    base_gguf = _write_dummy_base_gguf(
        tmp_path / "base.gguf",
        arch="llama",
        tensors=[("blk.0.attn_q.weight", (64, 64))],
    )
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 16, "lora_alpha": 16}),
        encoding="utf-8",
    )
    _write_safetensors(
        adapter_dir / "adapter_model.safetensors",
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": np.ones((16, 64), dtype=np.float32),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": np.ones((64, 16), dtype=np.float32),
        },
    )
    lora_gguf = export_peft_to_lora_gguf(adapter_dir, tmp_path / "adapter.gguf", base_gguf=base_gguf)

    # Create a tiny fake loopback llama-server script that records invocations and shifts outputs when --lora is passed.
    invocations_log = tmp_path / "invocations.jsonl"
    fake_server = tmp_path / "fake-llama-server"
    fake_server.write_text(
        f"""#!{sys.executable}
import http.server, json, sys

argv = sys.argv[1:]
port = int(argv[argv.index("--port") + 1])
has_lora = "--lora" in argv
lora_arg = argv[argv.index("--lora") + 1] if has_lora else None
with open({str(invocations_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"has_lora": has_lora, "lora": lora_arg}}) + "\\n")

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{{"status":"ok"}}')
            return
        self.send_response(404)
        self.end_headers()
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path == "/tokenize":
            text = body.get("content", "")
            toks = [1] + [10 + (i % 50) for i in range(max(0, len(text.split())))]
            resp = {{"tokens": toks}}
        elif self.path == "/completion":
            if has_lora:
                resp = {{
                    "content": "Correct trained answer.",
                    "tokens": [201, 202, 203, 2],
                    "stop_type": "eos",
                    "timings": {{"prompt_n": 8, "prompt_ms": 20.0, "predicted_n": 4, "predicted_ms": 40.0}},
                }}
            else:
                resp = {{
                    "content": "Base model answer.",
                    "tokens": [101, 102, 103, 2],
                    "stop_type": "eos",
                    "timings": {{"prompt_n": 8, "prompt_ms": 16.0, "predicted_n": 4, "predicted_ms": 32.0}},
                }}
        else:
            resp = {{}}
        encoded = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
""",
        encoding="utf-8",
    )
    fake_server.chmod(fake_server.stat().st_mode | stat.S_IXUSR)

    # Verify invalid ACTUATOR_LLAMA_SERVER_BIN fails loudly
    monkeypatch.setenv("ACTUATOR_LLAMA_SERVER_BIN", str(tmp_path / "does-not-exist"))
    with pytest.raises(ActuatorRefusal, match="ACTUATOR_LLAMA_SERVER_BIN"):
        quantized_eval._tool("llama-server")

    # Run judge_lora_gguf using ACTUATOR_LLAMA_SERVER_BIN override
    monkeypatch.setenv("ACTUATOR_LLAMA_SERVER_BIN", str(fake_server))
    out_dir = tmp_path / "eval_out"
    doc = quantized_eval.judge_lora_gguf(
        base_gguf,
        lora_gguf,
        prompts=["Question one?", "Question two?", "Question three?", "Question four?"],
        max_tokens=128,
        output_dir=out_dir,
        verbose=False,
        scorer=lambda _p, txt: "Correct" in txt,
    )

    records = [json.loads(line) for line in invocations_log.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert records[0]["has_lora"] is False
    assert records[1]["has_lora"] is True
    assert Path(records[1]["lora"]) == lora_gguf.resolve()

    assert doc["runtime"] == "gguf-lora"
    assert doc["verdict"] == "passed"
    assert doc["adapter_effect"]["changed_prompts"] == 4
    assert doc["adapter_effect"]["change_rate"] == 1.0
    assert doc["sanity"]["passed"] is True
    assert doc["paired_verdict"]["task"]["base_hits"] == 0
    assert doc["paired_verdict"]["task"]["lora_hits"] == 4
    assert doc["speed"]["base"]["generated_tokens_per_second"] == pytest.approx(125.0)
    assert doc["speed"]["lora"]["generated_tokens_per_second"] == pytest.approx(100.0)
    assert (out_dir / "quantized.json").is_file()
    assert (out_dir / "quantized.json.sha256").is_file()


def test_nested_param_wrapper_experts_and_deepseek_wo_a_3d_export(tmp_path: Path) -> None:
    """Verify nested PEFT ParamWrapper experts unflatten and DeepSeek-V4.1 3D wo_a expansion."""
    torch = pytest.importorskip("torch")
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict

    torch.manual_seed(42)
    n_exp, hidden, inter = 4, 64, 32
    group_in, o_lora_rank, o_groups = 64, 16, 4
    rank = 8

    class _MiniExperts(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = torch.nn.Parameter(torch.randn(n_exp, inter, hidden))
            self.up_proj = torch.nn.Parameter(torch.randn(n_exp, inter, hidden))
            self.down_proj = torch.nn.Parameter(torch.randn(n_exp, hidden, inter))

    class _MiniLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.wo_a = torch.nn.Linear(group_in, o_groups * o_lora_rank, bias=False)
            self.mlp = torch.nn.Module()
            self.mlp.experts = _MiniExperts()

    class _MiniDS(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([_MiniLayer()])

    peft_m = get_peft_model(
        _MiniDS(),
        LoraConfig(
            r=rank,
            lora_alpha=16,
            use_rslora=True,
            target_modules=["wo_a"],
            target_parameters=["gate_proj", "up_proj", "down_proj"],
        ),
    )
    with torch.no_grad():
        for name, p in peft_m.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.1)

    adapter_dir = tmp_path / "ds_adapter"
    adapter_dir.mkdir()
    peft_m.save_pretrained(str(adapter_dir))

    # Write matching base GGUF with 3D expert stacks AND 3D blk.0.attn_output_a.weight
    base_gguf = _write_dummy_base_gguf(
        tmp_path / "ds_base.gguf",
        arch="deepseek41",
        tensors=[
            ("blk.0.attn_output_a.weight", (group_in, o_lora_rank, o_groups)),
            ("blk.0.ffn_gate_exps.weight", (hidden, inter, n_exp)),
            ("blk.0.ffn_up_exps.weight", (hidden, inter, n_exp)),
            ("blk.0.ffn_down_exps.weight", (inter, hidden, n_exp)),
        ],
    )
    out_gguf = tmp_path / "ds_lora.gguf"
    export_peft_to_lora_gguf(adapter_dir, out_gguf, base_gguf=base_gguf, lora_dtype="f32")

    hdr = read_gguf_header(out_gguf)
    alpha_gguf = float(kv_get(hdr, "adapter.lora.alpha"))

    # All 3 nested expert stacks MUST be exported with exact 3D GGUF dims and exact delta parity!
    outer_pw = peft_m.base_model.model.model.layers[0].mlp.experts  # down_proj
    mid_pw = outer_pw.base_layer  # up_proj
    inner_pw = mid_pw.base_layer  # gate_proj
    for gguf_t, pw_mod, dims_a, dims_b in (
        ("blk.0.ffn_gate_exps.weight", inner_pw, (hidden, rank, n_exp), (rank, inter, n_exp)),
        ("blk.0.ffn_up_exps.weight", mid_pw, (hidden, rank, n_exp), (rank, inter, n_exp)),
        ("blk.0.ffn_down_exps.weight", outer_pw, (inter, rank, n_exp), (rank, hidden, n_exp)),
    ):
        assert hdr.tensor_map[f"{gguf_t}.lora_a"].dims == dims_a
        assert hdr.tensor_map[f"{gguf_t}.lora_b"].dims == dims_b
        a_g, _ = _read_gguf_tensor_f32(out_gguf, f"{gguf_t}.lora_a")
        b_g, _ = _read_gguf_tensor_f32(out_gguf, f"{gguf_t}.lora_b")
        runtime_delta = (alpha_gguf / float(rank)) * np.matmul(b_g, a_g)
        peft_delta = pw_mod.get_delta_weight("default").detach().cpu().numpy()
        np.testing.assert_allclose(runtime_delta, peft_delta, rtol=1e-4, atol=1e-4)

    # 3D wo_a expansion parity
    assert hdr.tensor_map["blk.0.attn_output_a.weight.lora_a"].dims == (group_in, rank, o_groups)
    assert hdr.tensor_map["blk.0.attn_output_a.weight.lora_b"].dims == (rank, o_lora_rank, o_groups)
    wo_a_g, _ = _read_gguf_tensor_f32(out_gguf, "blk.0.attn_output_a.weight.lora_a")
    wo_b_g, _ = _read_gguf_tensor_f32(out_gguf, "blk.0.attn_output_a.weight.lora_b")
    sd = get_peft_model_state_dict(peft_m)
    a_wo_peft = sd["base_model.model.model.layers.0.self_attn.wo_a.lora_A.weight"].numpy()
    b_wo_peft = sd["base_model.model.model.layers.0.self_attn.wo_a.lora_B.weight"].numpy()
    s_peft = 16.0 / math.sqrt(float(rank))
    for g in range(o_groups):
        rt_g = (alpha_gguf / float(rank)) * (wo_b_g[g] @ wo_a_g[g])
        exp_g = s_peft * (b_wo_peft[g * o_lora_rank : (g + 1) * o_lora_rank] @ a_wo_peft)
        np.testing.assert_allclose(rt_g, exp_g, rtol=1e-4, atol=1e-4)


def test_nested_param_wrapper_experts_square_dims_without_base_gguf(tmp_path: Path) -> None:
    """Square dims + base_gguf=None + alphabetically sorted target_parameters never swaps experts."""
    torch = pytest.importorskip("torch")
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(77)
    n_exp, dim, rank = 4, 64, 8  # hidden == intermediate == 64 (square!)

    class _SquareExperts(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Canonical registration order: gate_proj -> up_proj -> down_proj
            self.gate_proj = torch.nn.Parameter(torch.randn(n_exp, dim, dim))
            self.up_proj = torch.nn.Parameter(torch.randn(n_exp, dim, dim))
            self.down_proj = torch.nn.Parameter(torch.randn(n_exp, dim, dim))

    class _SquareLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.experts = _SquareExperts()

    class _SquareModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([_SquareLayer()])

    # Pass alphabetically sorted target_parameters (as methods.py produces!)
    peft_m = get_peft_model(
        _SquareModel(),
        LoraConfig(
            r=rank,
            lora_alpha=16,
            target_parameters=["down_proj", "gate_proj", "up_proj"],
        ),
    )
    outer_pw = peft_m.base_model.model.model.layers[0].mlp.experts
    mid_pw = outer_pw.base_layer
    inner_pw = mid_pw.base_layer
    pw_by_param = {
        outer_pw.parameter_name: outer_pw,
        mid_pw.parameter_name: mid_pw,
        inner_pw.parameter_name: inner_pw,
    }
    # Give each projection a clearly distinct scale so any swap fails immediately
    with torch.no_grad():
        pw_by_param["gate_proj"].lora_B["default"].weight.fill_(0.11)
        pw_by_param["up_proj"].lora_B["default"].weight.fill_(0.37)
        pw_by_param["down_proj"].lora_B["default"].weight.fill_(0.73)

    adapter_dir = tmp_path / "sq_adapter"
    adapter_dir.mkdir()
    peft_m.save_pretrained(str(adapter_dir))
    write_gguf_base_manifest(adapter_dir, GgufBaseManifest(architecture="deepseek41"))

    out_gguf = tmp_path / "sq_lora.gguf"
    export_peft_to_lora_gguf(adapter_dir, out_gguf, base_gguf=None, lora_dtype="f32")

    hdr = read_gguf_header(out_gguf)
    alpha_gguf = float(kv_get(hdr, "adapter.lora.alpha"))
    for gguf_t, p_name in (
        ("blk.0.ffn_gate_exps.weight", "gate_proj"),
        ("blk.0.ffn_up_exps.weight", "up_proj"),
        ("blk.0.ffn_down_exps.weight", "down_proj"),
    ):
        a_g, _ = _read_gguf_tensor_f32(out_gguf, f"{gguf_t}.lora_a")
        b_g, _ = _read_gguf_tensor_f32(out_gguf, f"{gguf_t}.lora_b")
        runtime_delta = (alpha_gguf / float(rank)) * np.matmul(b_g, a_g)
        peft_delta = pw_by_param[p_name].get_delta_weight("default").detach().cpu().numpy()
        np.testing.assert_allclose(runtime_delta, peft_delta, rtol=1e-4, atol=1e-4)


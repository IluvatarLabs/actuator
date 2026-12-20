"""Tests for 3-tier single-GPU layer streaming, SSD-mmapped frozen tables, and moe PLE/Engram helpers."""

from __future__ import annotations

import copy
import itertools
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from actuator.adapters.trl.fastpath import checkpoint as fp_ckpt
from actuator.adapters.trl.fastpath.frozen_tables import (
    MmapFrozenTableEmbedding,
    decode_frozen_rows,
    install_frozen_tables,
    resolve_frozen_table_mode,
)
from actuator.adapters.trl.fastpath.layer_stream import (
    DirectShardReader,
    apply_vram_limit,
    install_layer_stream,
    is_layer_streamed,
    plan_layer_stream,
    uninstall_layer_stream,
)
from actuator.adapters.trl.fastpath.moe import (
    _is_ple_leaf,
    _is_ple_name,
    build_ple_cpu_load_kwargs,
    ensure_ple_on_cpu,
)
from actuator.compress._gguf_contracts import TensorTierSpec


class _ToyLoraLinear(nn.Module):
    """Frozen base linear + trainable low-rank LoRA adapter (mirrors PEFT Linear)."""

    def __init__(self, in_features: int, out_features: int, rank: int = 4) -> None:
        super().__init__()
        self.base_weight = nn.Parameter(
            torch.randn(out_features, in_features) * 0.1, requires_grad=False
        )
        self.base_bias = nn.Parameter(torch.randn(out_features) * 0.05, requires_grad=False)
        self.lora_a = nn.Parameter(torch.randn(rank, in_features) * 0.05, requires_grad=True)
        self.lora_b = nn.Parameter(torch.randn(out_features, rank) * 0.05, requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = torch.nn.functional.linear(x, self.base_weight, self.base_bias)
        delta = (x @ self.lora_a.t()) @ self.lora_b.t()
        return base + 0.5 * delta


class _ToyDecoderLayer(nn.Module):
    def __init__(self, hidden: int, rank: int = 4) -> None:
        super().__init__()
        self.proj1 = _ToyLoraLinear(hidden, hidden * 2, rank=rank)
        self.proj2 = _ToyLoraLinear(hidden * 2, hidden, rank=rank)
        self.norm_weight = nn.Parameter(torch.ones(hidden), requires_grad=False)

    def forward(self, hidden_states: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        h = hidden_states * self.norm_weight
        h = torch.nn.functional.silu(self.proj1(h))
        h = self.proj2(h)
        return hidden_states + scale * h


class _ToyCausalLM(nn.Module):
    def __init__(self, num_layers: int = 6, hidden: int = 32, vocab: int = 64, rank: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.embed_tokens.weight.requires_grad_(False)
        self.layers = nn.ModuleList([_ToyDecoderLayer(hidden, rank=rank) for _ in range(num_layers)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight.requires_grad_(False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, scale=0.25)
        return self.lm_head(h)


def test_apply_vram_limit_and_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ACTUATOR_VRAM_LIMIT_GB", raising=False)
    assert apply_vram_limit(None, device="cpu") is None

    cap = apply_vram_limit(8.0, device="cpu")
    assert cap == 8 * (1024**3)

    monkeypatch.setenv("ACTUATOR_VRAM_LIMIT_GB", "6.5")
    env_cap = apply_vram_limit(None, device="cpu")
    assert env_cap == round(6.5 * (1024**3))

    with pytest.raises(ValueError):
        apply_vram_limit(0.0, device="cpu")
    with pytest.raises(ValueError):
        apply_vram_limit(-2.0, device="cpu")
    with pytest.raises(ValueError):
        apply_vram_limit(True, device="cpu")  # type: ignore[arg-type]


def test_three_tier_plan_8gb_vram_32gb_ram_ssd_spill_and_spread() -> None:
    """Verify 8 GB VRAM + 32 GB RAM + SSD spill, turnaround reuse, and spread placement."""
    torch.manual_seed(0)
    num_layers = 16
    model = _ToyCausalLM(num_layers=num_layers, hidden=32, vocab=64)

    # Simulate a 35B-class model where each layer is ~2.2 GiB on disk (total ~35.2 GiB).
    gib = 1024**3
    per_layer_disk = int(2.2 * gib)
    tier_specs = [
        TensorTierSpec(
            name=f"layers.{i}.proj1.base_weight",
            layer_index=i,
            tier="ram",
            nbytes=per_layer_disk,
            file_path="/fake/model-00001-of-00002.gguf",
            data_offset=i * per_layer_disk,
        )
        for i in range(num_layers)
    ]
    # Replace base_weight with meta tensors so planner reads exact tier_spec nbytes!
    for layer in model.layers:
        layer.proj1.base_weight = nn.Parameter(
            torch.empty((64, 32), device="meta"), requires_grad=False
        )

    plan = plan_layer_stream(
        model,
        offload_layers="auto",
        device="cpu",
        vram_limit_bytes=8 * gib,
        tier_specs=tier_specs,
        seq_len=2048,
        batch_size=1,
        lora_params=10_000_000,
        _free_vram_bytes=8 * gib,
        _avail_ram_bytes=32 * gib,
    )

    assert plan.active
    assert plan.num_layers == num_layers
    assert plan.prefetch_depth == 1
    assert plan.num_slots == 2
    # Pool takes 2 * ~2.2 GiB = ~4.4 GiB; reserve takes ~0.5 GiB -> at most 1 layer fits in Tier 1 VRAM.
    assert len(plan.vram_layers) <= 1
    assert len(plan.streamed_layers) >= 15
    # Usable RAM <= 75% of 32 GiB = 24 GiB -> at most 10 layers in RAM; rest MUST spill to Tier-3 SSD!
    assert plan.ram_bytes <= int(32 * gib * 0.75)
    assert len(plan.ssd_layers) >= 5
    assert len(plan.ram_layers) >= 5

    # Turnaround reuse invariant: BOTH first and last streamed layers MUST be placed in Tier-3 SSD first!
    assert plan.streamed_layers[0] in plan.ssd_layers
    assert plan.streamed_layers[-1] in plan.ssd_layers
    assert set(plan.turnaround_layers) == {plan.streamed_layers[0], plan.streamed_layers[-1]}

    # Spread placement invariant: interior Tier-3 SSD layers must NOT all clump consecutively!
    interior_ssd = [
        idx
        for idx in plan.ssd_layers
        if idx not in (plan.streamed_layers[0], plan.streamed_layers[-1])
    ]
    assert len(interior_ssd) >= 3
    gaps = [b - a for a, b in itertools.pairwise(interior_ssd)]
    assert all(g >= 2 for g in gaps), f"Expected spread interior SSD layers, got {interior_ssd}"

    # Verify offload_layers="none" / False / "off" disables streaming completely.
    for disabled in ("none", "off", False, 0):
        off_plan = plan_layer_stream(model, offload_layers=disabled, device="cpu")
        assert not off_plan.active
        assert len(off_plan.streamed_layers) == 0


def test_direct_shard_reader_aligned_reads(tmp_path: Path) -> None:
    """Verify 4096-byte aligned preadv across unaligned offsets, page boundaries, and EOF."""
    shard = tmp_path / "shard.bin"
    payload = bytes((i * 37 + 13) % 256 for i in range(13_579))
    shard.write_bytes(payload)

    reader = DirectShardReader(ring_slot_bytes=8192, alignment=4096, pin_memory=False)
    try:
        # Unaligned start inside page 0, small slice
        assert reader.read_bytes(shard, 17, 251) == payload[17 : 17 + 251]
        # Crosses page boundary 4096 -> 8192
        assert reader.read_bytes(shard, 3900, 4500) == payload[3900 : 3900 + 4500]
        # Reaches exact EOF in short final page
        assert reader.read_bytes(shard, 12000, len(payload) - 12000) == payload[12000:]
        # Exact page-aligned offset and length
        assert reader.read_bytes(shard, 4096, 4096) == payload[4096:8192]

        # Async background thread read into 2-slot ring with overlay
        overlay = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
        fut1 = reader.submit_layer_read(
            slab_nbytes=64,
            disk_slices=[(0, str(shard), 500, 32, 4096)],
            ram_overlays=[(32, overlay)],
        )
        fut2 = reader.submit_layer_read(
            slab_nbytes=64,
            disk_slices=[(0, str(shard), 5000, 48, 4096)],
            ram_overlays=[],
        )
        r1_idx, r1_buf = fut1.result(timeout=5)
        r2_idx, r2_buf = fut2.result(timeout=5)
        assert r1_idx != r2_idx
        assert bytes(r1_buf[:32].tolist()) == payload[500:532]
        assert r1_buf[32:36].tolist() == [1, 2, 3, 4]
        assert bytes(r2_buf[:48].tolist()) == payload[5000:5048]
    finally:
        reader.close()


def test_streamed_layer_checkpoint_exact_gradient_parity_and_slot_release() -> None:
    """Verify forward+backward gradient parity vs baseline, slot release, turnaround hits, and eval()."""
    torch.manual_seed(42)
    base_model = _ToyCausalLM(num_layers=6, hidden=32, vocab=64, rank=4)
    stream_model = copy.deepcopy(base_model)

    x1 = torch.randint(0, 64, (2, 12))
    x2 = torch.randint(0, 64, (2, 12))

    # Baseline 2-microbatch gradient accumulation
    base_model.train()
    out_b1 = base_model(x1)
    loss_b1 = (out_b1**2).mean() * 0.5
    loss_b1.backward()
    out_b2 = base_model(x2)
    loss_b2 = (out_b2**2).mean() * 0.5
    loss_b2.backward()
    base_grads = {
        name: param.grad.detach().clone()
        for name, param in base_model.named_parameters()
        if param.requires_grad
    }

    # Streamed model (all 6 layers offloaded to Tier-2 RAM, depth=1 -> 2 slots)
    handle = install_layer_stream(
        stream_model,
        offload_layers=6,
        device="cpu",
        prefetch_depth=1,
    )
    assert is_layer_streamed(stream_model)
    assert handle.active
    assert handle.plan.num_slots == 2
    assert len(handle.plan.streamed_layers) == 6
    # All offloaded layers start unbound (0 slots occupied before first forward).
    assert handle.active_resident_slots() == 0

    stream_model.train()
    out_s1 = stream_model(x1)
    torch.testing.assert_close(out_s1, out_b1, rtol=1e-5, atol=1e-5)
    # After forward, only the last turnaround layer stays resident (1 <= 2 slots).
    assert handle.active_resident_slots() == 1

    loss_s1 = (out_s1**2).mean() * 0.5
    loss_s1.backward()
    # After backward, only the first turnaround layer stays resident for next microbatch!
    assert handle.active_resident_slots() == 1
    assert handle.stats["turnaround_hits"] >= 1
    assert handle.stats["slots_released"] >= 10

    # Second microbatch should hit turnaround layer 0 on forward + layer 5 on backward!
    prev_hits = int(handle.stats["turnaround_hits"])
    out_s2 = stream_model(x2)
    torch.testing.assert_close(out_s2, out_b2, rtol=1e-5, atol=1e-5)
    loss_s2 = (out_s2**2).mean() * 0.5
    loss_s2.backward()
    assert int(handle.stats["turnaround_hits"]) >= prev_hits + 2

    # Exact gradient parity on EVERY trainable LoRA parameter across all 6 layers!
    for name, param in stream_model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient on {name}"
            torch.testing.assert_close(param.grad, base_grads[name], rtol=1e-5, atol=1e-5)

    # Eval / no_grad() mode: exact forward parity & zero slots pinned after eval!
    stream_model.eval()
    base_model.eval()
    with torch.no_grad():
        eval_base = base_model(x1)
        eval_stream = stream_model(x1)
    torch.testing.assert_close(eval_stream, eval_base, rtol=1e-5, atol=1e-5)
    assert handle.active_resident_slots() == 0
    assert int(handle.stats["eval_calls"]) == 6

    # Clean uninstall restores all frozen weights to full shape and values!
    uninstall_layer_stream(stream_model)
    assert not is_layer_streamed(stream_model)
    for b_p, s_p in zip(base_model.parameters(), stream_model.parameters(), strict=True):
        assert s_p.shape == b_p.shape
        torch.testing.assert_close(s_p.detach(), b_p.detach())


def test_tier3_ssd_streaming_end_to_end_gradient_parity(tmp_path: Path) -> None:
    """Verify Tier-3 SSD streaming from a real shard file matches non-streamed gradients exactly."""
    torch.manual_seed(7)
    base_model = _ToyCausalLM(num_layers=4, hidden=24, vocab=32, rank=4)
    ssd_model = copy.deepcopy(base_model)

    # Write all frozen layer tensors into a real shard file and create TensorTierSpecs.
    shard_path = tmp_path / "weights.gguf"
    blob = bytearray(4096)  # start at non-zero header offset
    tier_specs: list[TensorTierSpec] = []
    for layer_idx, layer in enumerate(ssd_model.layers):
        for p_name, param in list(layer.named_parameters()):
            if param.requires_grad:
                continue
            raw = param.detach().contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()
            offset = len(blob)
            blob.extend(raw)
            blob.extend(b"\x00" * ((32 - (len(blob) % 32)) % 32))
            tier_specs.append(
                TensorTierSpec(
                    name=f"layers.{layer_idx}.{p_name}",
                    layer_index=layer_idx,
                    tier="ssd",
                    nbytes=len(raw),
                    logical_shape=tuple(param.shape),
                    file_path=str(shard_path),
                    data_offset=offset,
                )
            )
    shard_path.write_bytes(bytes(blob))

    # Replace frozen params on ssd_model with meta tensors to prove zero-RAM SSD load!
    for layer in ssd_model.layers:
        for mod in layer.modules():
            for p_name, param in list(mod.named_parameters(recurse=False)):
                if not param.requires_grad:
                    mod.register_parameter(
                        p_name,
                        nn.Parameter(torch.empty(param.shape, dtype=param.dtype, device="meta"), requires_grad=False),
                    )

    x = torch.randint(0, 32, (2, 8))
    base_out = base_model(x)
    (base_out**2).mean().backward()

    handle = install_layer_stream(
        ssd_model,
        offload_layers=4,
        device="cpu",
        tier_specs=tier_specs,
        _avail_ram_bytes=0,  # force all streamed layers onto Tier-3 SSD
    )
    assert len(handle.plan.ssd_layers) == 4
    ssd_out = ssd_model(x)
    torch.testing.assert_close(ssd_out, base_out, rtol=1e-5, atol=1e-5)
    (ssd_out**2).mean().backward()
    assert int(handle.stats["ssd_reads"]) >= 4

    for (name, bp), (_, sp) in zip(
        base_model.named_parameters(), ssd_model.named_parameters(), strict=True
    ):
        if bp.requires_grad:
            assert sp.grad is not None, f"Missing grad for {name}"
            torch.testing.assert_close(sp.grad, bp.grad, rtol=1e-5, atol=1e-5)

    uninstall_layer_stream(ssd_model)
    assert not is_layer_streamed(ssd_model)


def test_resolve_frozen_table_mode_thresholds() -> None:
    gib = 1024**3
    # < 5% of 20 GiB VRAM (1 GiB) -> gpu
    assert (
        resolve_frozen_table_mode(
            int(0.5 * gib), mode="auto", _free_vram_bytes=20 * gib, _avail_ram_bytes=64 * gib
        )
        == "gpu"
    )
    # >= 5% VRAM, < 50% of 64 GiB RAM (32 GiB) -> ram
    assert (
        resolve_frozen_table_mode(
            int(10 * gib), mode="auto", _free_vram_bytes=20 * gib, _avail_ram_bytes=64 * gib
        )
        == "ram"
    )
    # >= 50% RAM -> ssd
    assert (
        resolve_frozen_table_mode(
            int(40 * gib), mode="auto", _free_vram_bytes=20 * gib, _avail_ram_bytes=64 * gib
        )
        == "ssd"
    )
    # Explicit overrides + YAML 1.1 "off"/False safety
    assert resolve_frozen_table_mode(1024, mode="ssd") == "ssd"
    assert resolve_frozen_table_mode(1024, mode="off") == "none"
    assert resolve_frozen_table_mode(1024, mode=False) == "none"  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        resolve_frozen_table_mode(1024, mode=True)  # type: ignore[arg-type]


def _encode_q8_0_row(values: torch.Tensor) -> bytes:
    """Encode 1D float tensor (multiple of 32) into ggml Q8_0 bytes."""
    assert values.numel() % 32 == 0
    out = bytearray()
    for blk in values.reshape(-1, 32):
        max_abs = float(blk.abs().max().item())
        d = max_abs / 127.0 if max_abs > 0 else 1.0
        d_f16 = torch.tensor(d, dtype=torch.float16)
        d_val = float(d_f16.to(torch.float32).item())
        qs = torch.clamp(torch.round(blk / d_val), -127, 127).to(torch.int8)
        out.extend(d_f16.view(torch.uint16).numpy().tobytes())
        out.extend(qs.numpy().tobytes())
    return bytes(out)


def _encode_f8_e4m3_b32_block(e8m0: int, fp8_vals: list[float]) -> bytes:
    assert len(fp8_vals) == 32
    raw_fp8 = torch.tensor(fp8_vals, dtype=torch.float8_e4m3fn).view(torch.uint8).numpy().tobytes()
    return bytes([e8m0]) + raw_fp8


def _encode_iq4_nl_block(d_val: float, indices: list[int]) -> bytes:
    assert len(indices) == 32
    d_bytes = torch.tensor(d_val, dtype=torch.float16).view(torch.uint16).numpy().tobytes()
    qs = bytes((indices[j] & 0x0F) | ((indices[j + 16] & 0x0F) << 4) for j in range(16))
    return d_bytes + qs


def test_frozen_table_decode_f8_e4m3_b32_iq4_nl_q8_0_and_q5_1() -> None:
    """Verify exact bit-level decoding for F8_E4M3_B32, IQ4_NL, Q8_0, and Q5_1."""
    # 1. F8_E4M3_B32 (e8m0=129 -> scale=4.0; values 0.5, -1.0, 2.0, ...)
    vals = [0.5 if i % 3 == 0 else (-1.0 if i % 3 == 1 else 2.0) for i in range(32)]
    raw_f8 = torch.frombuffer(bytearray(_encode_f8_e4m3_b32_block(129, vals)), dtype=torch.uint8)
    dec_f8 = decode_frozen_rows(raw_f8, "f8_e4m3_b32", 1, 32, out_dtype=torch.float32)
    expected_f8 = torch.tensor([v * 4.0 for v in vals], dtype=torch.float32).unsqueeze(0)
    torch.testing.assert_close(dec_f8, expected_f8, rtol=0, atol=0)

    # 2. IQ4_NL
    lut = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
    idxs = [i % 16 for i in range(32)]
    raw_iq4 = torch.frombuffer(bytearray(_encode_iq4_nl_block(0.25, idxs)), dtype=torch.uint8)
    dec_iq4 = decode_frozen_rows(raw_iq4, "iq4_nl", 1, 32, out_dtype=torch.float32)
    expected_iq4 = torch.tensor([lut[k] * 0.25 for k in idxs], dtype=torch.float32).unsqueeze(0)
    torch.testing.assert_close(dec_iq4, expected_iq4, rtol=1e-5, atol=1e-5)

    # 3. Q8_0
    torch.manual_seed(11)
    src = torch.randn(3, 64)
    raw_q8 = torch.frombuffer(bytearray(b"".join(_encode_q8_0_row(row) for row in src)), dtype=torch.uint8)
    dec_q8 = decode_frozen_rows(raw_q8, "q8_0", 3, 64, out_dtype=torch.float32)
    assert dec_q8.shape == (3, 64)
    torch.testing.assert_close(dec_q8, src, rtol=0.05, atol=0.05)

    # 4. Q5_1: d=0.5, m=-1.0, qh=0xAAAAAAAA, qs=[0x31]*16
    d_b = torch.tensor(0.5, dtype=torch.float16).view(torch.uint16).numpy().tobytes()
    m_b = torch.tensor(-1.0, dtype=torch.float16).view(torch.uint16).numpy().tobytes()
    qh_int = 0xAAAAAAAA
    qh_b = struct.pack("<I", qh_int)
    qs_b = bytes([0x31] * 16)
    raw_q5 = torch.frombuffer(bytearray(d_b + m_b + qh_b + qs_b), dtype=torch.uint8)
    dec_q5 = decode_frozen_rows(raw_q5, "q5_1", 1, 32, out_dtype=torch.float32)
    ref_q5 = []
    for j in range(16):
        q0 = (0x31 & 0x0F) | (((qh_int >> j) & 1) << 4)
        ref_q5.append(q0 * 0.5 - 1.0)
    for j in range(16):
        q1 = (0x31 >> 4) | (((qh_int >> (j + 16)) & 1) << 4)
        ref_q5.append(q1 * 0.5 - 1.0)
    torch.testing.assert_close(dec_q5, torch.tensor([ref_q5], dtype=torch.float32), rtol=0, atol=0)


def test_mmap_frozen_table_unique_gather_and_race_free_recompute_memo(tmp_path: Path) -> None:
    """Verify parameter-free MmapFrozenTableEmbedding, unique gather, multi-microbatch memo, and no_grad bypass."""
    num_rows, dim = 16, 32
    rows = []
    expected_rows = []
    for r in range(num_rows):
        e8m0 = 127 + (r % 3)  # scale = 1, 2, 4
        scale = float(2 ** (e8m0 - 127))
        fp8_vals = [float(((r + c) % 4) - 1) * 0.5 for c in range(dim)]
        rows.append(_encode_f8_e4m3_b32_block(e8m0, fp8_vals))
        expected_rows.append([v * scale for v in fp8_vals])
    expected_table = torch.tensor(expected_rows, dtype=torch.float32)

    shard = tmp_path / "engram.gguf"
    header_pad = b"\x00" * 128
    shard.write_bytes(header_pad + b"".join(rows))

    emb = MmapFrozenTableEmbedding(
        num_embeddings=num_rows,
        embedding_dim=dim,
        ggml_type="f8_e4m3_b32",
        file_path=shard,
        data_offset=len(header_pad),
        nbytes=num_rows * 33,
        mode="ssd",
        device="cpu",
        out_dtype=torch.float32,
    )
    try:
        # Parameter-free & buffer-free & immune to .to()
        assert list(emb.named_parameters()) == []
        assert list(emb.named_buffers()) == []
        assert emb.to(torch.float16) is emb

        # Repeated IDs -> unique gather loads strictly unique rows!
        mb1_ids = torch.tensor([[1, 3, 1, 3, 1, 5], [5, 1, 3, 3, 1, 5]], dtype=torch.long)
        mb2_ids = torch.tensor([[2, 4, 2, 6, 2, 4], [6, 4, 2, 2, 6, 4]], dtype=torch.long)

        # 1. Under torch.no_grad() / eval(): memo MUST be bypassed completely!
        emb.eval()
        with torch.no_grad():
            y_eval = emb(mb1_ids)
        torch.testing.assert_close(y_eval, expected_table[mb1_ids], rtol=0, atol=0)
        assert emb.stats["unique_rows_loaded"] == 3  # only IDs {1, 3, 5}
        assert emb.stats["total_rows_requested"] == 12
        assert emb.stats["memo_writes"] == 0
        assert emb.stats["memo_bypasses"] == 1

        # 2. Microbatch 1: checkpoint forward writes memo -> backward recompute hits & pops!
        emb.train()
        with torch.no_grad(), fp_ckpt.forwarding_scope():
            y_mb1_fwd = emb(mb1_ids)
        torch.testing.assert_close(y_mb1_fwd, expected_table[mb1_ids], rtol=0, atol=0)
        assert emb.stats["memo_writes"] == 1
        assert emb._recompute_memo is not None

        with torch.enable_grad():
            y_mb1_bwd = emb(mb1_ids)
        torch.testing.assert_close(y_mb1_bwd, expected_table[mb1_ids], rtol=0, atol=0)
        assert emb.stats["memo_hits"] == 1
        assert emb._recompute_memo is None  # popped immediately!

        # 3. Microbatch 2: new IDs overwrite cleanly and NEVER return mb1 stale rows!
        with torch.no_grad(), fp_ckpt.forwarding_scope():
            y_mb2_fwd = emb(mb2_ids)
        torch.testing.assert_close(y_mb2_fwd, expected_table[mb2_ids], rtol=0, atol=0)
        assert emb.stats["memo_writes"] == 2

        # Even if a mismatched backward arrives, it pops & discards stale memo and computes fresh!
        with torch.enable_grad():
            y_mismatch = emb(mb1_ids)
        torch.testing.assert_close(y_mismatch, expected_table[mb1_ids], rtol=0, atol=0)
        assert emb.stats["memo_misses"] == 1
        assert emb._recompute_memo is None

        # 4. Standalone torch.no_grad() during train() bypasses memo even if one was stored!
        with torch.no_grad(), fp_ckpt.forwarding_scope():
            _ = emb(mb1_ids)
        with torch.no_grad():
            y_nograd_mb2 = emb(mb2_ids)
        torch.testing.assert_close(y_nograd_mb2, expected_table[mb2_ids], rtol=0, atol=0)
        assert emb.stats["memo_bypasses"] == 2
    finally:
        emb.close()


def test_install_frozen_tables_and_moe_engram_generalization() -> None:
    """Verify install_frozen_tables discovery and moe.py PLE + Engram generalization."""
    class _ModelWithEngram(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(16, 8)
            self.engram_embedding = nn.Embedding(32, 8)
            self.embed_tokens_per_layer = nn.Embedding(32, 8)

    m = _ModelWithEngram()
    orig_engram = m.engram_embedding.weight.detach().clone()
    ids = torch.tensor([0, 5, 11, 5], dtype=torch.long)

    report = install_frozen_tables(m, mode="ram", device="cpu")
    assert report["active"] is True
    assert set(report["tables"]) == {"engram_embedding", "embed_tokens_per_layer"}
    assert isinstance(m.engram_embedding, MmapFrozenTableEmbedding)
    assert isinstance(m.embed_tokens_per_layer, MmapFrozenTableEmbedding)
    # Parameter-free: only regular embed_tokens remains in named_parameters()!
    param_names = [n for n, _ in m.named_parameters()]
    assert param_names == ["embed_tokens.weight"]
    torch.testing.assert_close(m.engram_embedding(ids), orig_engram[ids])

    # Verify moe.py generalized token & config detection
    for tok in (
        "model.layers.1.ngram_embedding",
        "model.layers.14.engram_embedding",
        "blk.1.per_layer_token_embd",
        "model.embed_tokens_per_layer",
    ):
        assert _is_ple_name(tok)
        assert _is_ple_leaf(tok)

    # ensure_ple_on_cpu gracefully recognizes MmapFrozenTableEmbedding without errors
    offloaded = ensure_ple_on_cpu(m)
    assert "engram_embedding" in offloaded
    assert "embed_tokens_per_layer" in offloaded

    # build_ple_cpu_load_kwargs recognizes engram_layer_ids (returns {} on cpu device as documented)
    cfg_engram = SimpleNamespace(engram_layer_ids=[1, 14])
    assert build_ple_cpu_load_kwargs(cfg_engram, target_device="cpu") == {}
    # On CUDA target (even without GPU in unit test, falls back to max_memory dict rather than empty!)
    kw = build_ple_cpu_load_kwargs(cfg_engram, target_device="cuda:0", max_gpu_memory_gib=16)
    assert kw, "Expected non-empty placement kwargs for config with engram_layer_ids"
    cfg_none = SimpleNamespace()
    assert build_ple_cpu_load_kwargs(cfg_none, target_device="cuda:0") == {}


def test_frozen_table_decode_q4_k_and_q6_k_exact() -> None:
    """Verify Q4_K (256-elem / 144B) and Q6_K (256-elem / 210B) decoders against scalar ggml math."""
    # --- Q4_K ---
    d_val, dmin_val = 0.5, 0.25
    d_b = torch.tensor(d_val, dtype=torch.float16).view(torch.uint16).numpy().tobytes()
    dmin_b = torch.tensor(dmin_val, dtype=torch.float16).view(torch.uint16).numpy().tobytes()
    sc_raw = bytes((i * 19 + 5) % 256 for i in range(12))
    qs_raw = bytes((i * 29 + 7) % 256 for i in range(128))
    raw_q4k = torch.frombuffer(bytearray(d_b + dmin_b + sc_raw + qs_raw), dtype=torch.uint8)
    dec_q4k = decode_frozen_rows(raw_q4k, "q4_k", 1, 256, out_dtype=torch.float32)

    ref_q4k: list[float] = []
    for chunk in range(4):
        for half in range(2):
            j = 2 * chunk + half
            if j < 4:
                sc = sc_raw[j] & 63
                m = sc_raw[j + 4] & 63
            else:
                sc = (sc_raw[j + 4] & 0x0F) | ((sc_raw[j - 4] >> 6) << 4)
                m = (sc_raw[j + 4] >> 4) | ((sc_raw[j] >> 6) << 4)
            d_s = d_val * sc
            m_s = dmin_val * m
            for l_idx in range(32):
                byte = qs_raw[chunk * 32 + l_idx]
                q = (byte & 0x0F) if half == 0 else (byte >> 4)
                ref_q4k.append(d_s * q - m_s)
    torch.testing.assert_close(dec_q4k, torch.tensor([ref_q4k], dtype=torch.float32), rtol=1e-5, atol=1e-5)

    # --- Q6_K ---
    ql = bytes((i * 17 + 3) % 256 for i in range(128))
    qh = bytes((i * 41 + 11) % 256 for i in range(64))
    sc_i8 = [((i * 7) % 15) - 7 for i in range(16)]
    sc_b = struct.pack("<16b", *sc_i8)
    d6_val = 0.125
    d6_b = torch.tensor(d6_val, dtype=torch.float16).view(torch.uint16).numpy().tobytes()
    raw_q6k = torch.frombuffer(bytearray(ql + qh + sc_b + d6_b), dtype=torch.uint8)
    dec_q6k = decode_frozen_rows(raw_q6k, "q6_k", 1, 256, out_dtype=torch.float32)

    ref_q6k = [0.0] * 256
    for half in range(2):
        n = half * 128
        ql_off = half * 64
        qh_off = half * 32
        sc_off = half * 8
        for l_idx in range(32):
            is_off = l_idx // 16
            q1 = ((ql[ql_off + l_idx] & 0x0F) | (((qh[qh_off + l_idx] >> 0) & 3) << 4)) - 32
            q2 = ((ql[ql_off + l_idx + 32] & 0x0F) | (((qh[qh_off + l_idx] >> 2) & 3) << 4)) - 32
            q3 = ((ql[ql_off + l_idx] >> 4) | (((qh[qh_off + l_idx] >> 4) & 3) << 4)) - 32
            q4 = ((ql[ql_off + l_idx + 32] >> 4) | (((qh[qh_off + l_idx] >> 6) & 3) << 4)) - 32
            ref_q6k[n + l_idx + 0] = d6_val * sc_i8[sc_off + is_off + 0] * q1
            ref_q6k[n + l_idx + 32] = d6_val * sc_i8[sc_off + is_off + 2] * q2
            ref_q6k[n + l_idx + 64] = d6_val * sc_i8[sc_off + is_off + 4] * q3
            ref_q6k[n + l_idx + 96] = d6_val * sc_i8[sc_off + is_off + 6] * q4
    torch.testing.assert_close(dec_q6k, torch.tensor([ref_q6k], dtype=torch.float32), rtol=1e-5, atol=1e-5)


def test_packed_expert_companion_scales_stream_and_double_ckpt_guard() -> None:
    """Verify packed-expert companion `.scales` stream cleanly and double-checkpointing is suppressed."""

    class _MockPackedExpert(nn.Parameter):
        def __new__(cls, data: torch.Tensor, scales: torch.Tensor):
            p = torch.Tensor._make_subclass(cls, data, False)
            p.is_packed_expert = True
            p.scales = scales
            p.logical_shape = tuple(data.shape)
            return p

        def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
            return self.data.to(dtype or torch.float32) * self.scales

        def __deepcopy__(self, memo: dict) -> _MockPackedExpert:
            return _MockPackedExpert(self.data.clone(), self.scales.clone())

    class _PackedLayer(nn.Module):
        def __init__(self, hidden: int = 16) -> None:
            super().__init__()
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = lambda fn, *a, **kw: (_ for _ in ()).throw(
                AssertionError("Double checkpointing must not fire on streamed layer")
            )
            self.expert_w = _MockPackedExpert(
                torch.randint(1, 5, (hidden, hidden), dtype=torch.uint8),
                torch.full((hidden, 1), 0.1, dtype=torch.float32),
            )
            self.lora = nn.Parameter(torch.randn(hidden, hidden) * 0.05, requires_grad=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = self.expert_w.dequantize(x.dtype)
            return x + x @ w.t() + x @ self.lora.t()

    class _PackedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(16, 16)
            self.embed_tokens.weight.requires_grad_(False)
            self.layers = nn.ModuleList([_PackedLayer(16) for _ in range(3)])

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(ids)
            for layer in self.layers:
                h = layer(h)
            return h

    torch.manual_seed(99)
    base = _PackedModel()
    streamed = copy.deepcopy(base)

    ids = torch.randint(0, 16, (2, 6))
    y_base = base(ids)
    (y_base**2).mean().backward()

    handle = install_layer_stream(streamed, offload_layers=3, device="cpu")
    assert handle.active
    # Also verify checkpoint.checkpoint() passes straight through for _actuator_stream_managed layers.
    called = []
    layer0 = streamed.layers[0]
    assert getattr(layer0, "_actuator_stream_managed", False) is True

    def _bound_probe(x: int) -> int:
        called.append(x)
        return x + 1

    import functools
    from types import MethodType

    probe_fn = functools.partial(MethodType(lambda _self, v: _bound_probe(v), layer0))
    assert fp_ckpt.checkpoint(probe_fn, 41) == 42
    assert called == [41]

    y_stream = streamed(ids)
    torch.testing.assert_close(y_stream, y_base, rtol=1e-5, atol=1e-5)
    (y_stream**2).mean().backward()
    for (n, bp), (_, sp) in zip(base.named_parameters(), streamed.named_parameters(), strict=True):
        if bp.requires_grad:
            assert sp.grad is not None, f"Missing grad for {n}"
            torch.testing.assert_close(sp.grad, bp.grad, rtol=1e-5, atol=1e-5)

    uninstall_layer_stream(streamed)
    assert not is_layer_streamed(streamed)
    for b_l, s_l in zip(base.layers, streamed.layers, strict=True):
        torch.testing.assert_close(s_l.expert_w.data, b_l.expert_w.data)
        torch.testing.assert_close(s_l.expert_w.scales, b_l.expert_w.scales)


def test_fused_gguf_ssd_meta_dedup_overlays_and_meta_restore(tmp_path: Path) -> None:
    """Verify meta SSD stubs, decoded norms in ram_overlays, fused dedup, and meta restore."""
    from peft import LoraConfig, get_peft_model

    from actuator.adapters.trl.fastpath.gguf_packed import (
        load_packed_gguf_model,
        register_peft_gguf_dispatch,
    )
    from tests.adapters.test_gguf_kernels import _build_synthetic_llama_gguf

    register_peft_gguf_dispatch()
    gguf_path = _build_synthetic_llama_gguf(tmp_path / "fused-ssd.gguf", fused_gate_up=True)

    # Baseline all-resident model
    ref_model, _, _ = load_packed_gguf_model(gguf_path, device="cpu", compute_dtype=torch.float32)

    # Offloaded model with fused gate_up -> force SSD tier via tiny VRAM + RAM
    from actuator.adapters.trl.fastpath import gguf_packed as gp_mod

    orig_avail = gp_mod._available_host_ram_bytes
    gp_mod._available_host_ram_bytes = lambda: 1  # force offload layers to Tier-3 SSD
    try:
        ssd_model, _, tier_specs = load_packed_gguf_model(
            gguf_path, device="cpu", compute_dtype=torch.float32, offload_layers=2
        )
    finally:
        gp_mod._available_host_ram_bytes = orig_avail

    # Tier-3 SSD packed weights MUST be meta tensors with exact nbytes (never 0-byte CPU)
    l0 = ssd_model.model.layers[0]
    assert l0.mlp.gate_proj.weight.is_meta
    assert l0.mlp.gate_proj.weight.numel() == l0.mlp.gate_proj.tier_spec.nbytes
    assert l0.mlp.up_proj.weight.is_meta
    assert l0.mlp.gate_proj.tier_spec is l0.mlp.up_proj.tier_spec
    # Decoded norms MUST be on CPU RAM (not meta) and their TensorTierSpec has file_path=None
    assert not l0.input_layernorm.weight.is_meta
    norm_specs = [s for s in tier_specs if s.name.endswith("input_layernorm.weight")]
    assert norm_specs and all(s.file_path is None and s.tier == "ram" for s in norm_specs)

    # Add identical LoRA weights to both models
    torch.manual_seed(17)
    ref_peft = get_peft_model(ref_model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "gate_proj", "up_proj"]))
    torch.manual_seed(17)
    ssd_peft = get_peft_model(ssd_model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "gate_proj", "up_proj"]))

    handle = install_layer_stream(
        ssd_peft,
        offload_layers=2,
        device="cpu",
        tier_specs=tier_specs,
        _avail_ram_bytes=0,
    )
    assert len(handle.plan.ssd_layers) == 2
    # gate_proj and up_proj MUST share ONE deduplicated slab_offset & ONE disk_slice!
    pack0 = handle._controller.packs[0]  # type: ignore[union-attr]
    fused_entries = [
        e for e in pack0.entries if getattr(e.owner, "gguf_name", "") == "blk.0.ffn_gate_up.weight"
    ]
    assert len(fused_entries) == 2
    assert fused_entries[0].slab_offset == fused_entries[1].slab_offset
    assert sum(1 for e in fused_entries if not e.is_alias) == 1
    assert pack0.ram_overlays and len(pack0.ram_overlays) >= 2  # attn_norm & ffn_norm overlays!

    ids = torch.tensor([[1, 5, 6, 7, 2]], dtype=torch.long)
    ref_out = ref_peft(input_ids=ids, use_cache=False).logits
    ssd_out = ssd_peft(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(ssd_out, ref_out, rtol=1e-4, atol=1e-4)

    (ref_out**2).mean().backward()
    (ssd_out**2).mean().backward()
    for (n, rp), (_, sp) in zip(ref_peft.named_parameters(), ssd_peft.named_parameters(), strict=True):
        if rp.requires_grad:
            assert sp.grad is not None, f"Missing grad on {n}"
            torch.testing.assert_close(sp.grad, rp.grad, rtol=1e-4, atol=1e-4)

    # uninstall_layer_stream restores Tier-3 SSD packed weights to meta (never reads back from disk!)
    uninstall_layer_stream(ssd_peft)
    assert l0.mlp.gate_proj.base_layer.weight.is_meta
    assert not l0.input_layernorm.weight.is_meta


def test_frozen_table_unmatched_attach_weight_scale_none_mode_and_ue8m0(tmp_path: Path) -> None:
    """Verify unmatched attach with weight_scale, mode='none' loading, GGML_FORMATS lookup, and UE8M0."""
    from actuator.adapters.trl.fastpath.frozen_tables import _resolve_format
    from actuator.adapters.trl.fastpath.gguf_formats import GGML_TYPE_F8_E4M3_B32

    # Integer lookup for GGML_TYPE_F8_E4M3_B32 works via GGML_FORMATS
    assert _resolve_format(GGML_TYPE_F8_E4M3_B32) == ("f8_e4m3_b32", 32, 33)

    # OCP UE8M0 semantics (e==0 -> 2^-127, e==255 -> NaN)
    raw0 = torch.frombuffer(bytearray(bytes([0]) + bytes([0x38] * 32)), dtype=torch.uint8)
    dec0 = decode_frozen_rows(raw0, "f8_e4m3_b32", 1, 32, out_dtype=torch.float32)
    torch.testing.assert_close(dec0, torch.full((1, 32), 2.0**-127), rtol=0, atol=0)
    raw255 = torch.frombuffer(bytearray(bytes([255]) + bytes([0x38] * 32)), dtype=torch.uint8)
    assert torch.isnan(decode_frozen_rows(raw255, "f8_e4m3_b32", 1, 32, out_dtype=torch.float32)).all()

    # Unmatched frozen spec attaches onto `model.per_layer_token_embd = None` with weight_scale
    num_rows, dim = 8, 32
    vals = torch.arange(num_rows * dim, dtype=torch.float32).reshape(num_rows, dim) * 0.01
    row_scales = torch.linspace(0.5, 2.0, num_rows, dtype=torch.float32)
    raw_table = vals.contiguous().view(torch.uint8).numpy().tobytes()
    raw_scale = row_scales.contiguous().view(torch.uint8).numpy().tobytes()
    shard = tmp_path / "ple.gguf"
    shard.write_bytes(b"\x00" * 64 + raw_table + raw_scale)

    spec = TensorTierSpec(
        name="model.per_layer_token_embd.weight",
        layer_index=None,
        tier="ssd",
        nbytes=len(raw_table),
        ggml_type=0,  # f32
        logical_shape=(num_rows, dim),
        file_path=str(shard),
        data_offset=64,
        is_frozen_table=True,
        weight_scale_path=str(shard),
        weight_scale_offset=64 + len(raw_table),
        weight_scale_nbytes=len(raw_scale),
        weight_scale_ggml_type=0,
    )

    class _Skeleton(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.per_layer_token_embd = None

    # Test mode="none" still loads file-backed GGUF frozen table into RAM instead of leaving None!
    skel_none = _Skeleton()
    rep_none = install_frozen_tables(skel_none, mode="none", device="cpu", tier_specs=[spec])
    assert rep_none["active"] is True
    assert isinstance(skel_none.model.per_layer_token_embd, MmapFrozenTableEmbedding)
    assert skel_none.model.per_layer_token_embd.mode == "ram"
    q_ids = torch.tensor([0, 3, 7, 3], dtype=torch.long)
    expected = vals[q_ids] * row_scales[q_ids].unsqueeze(-1)
    torch.testing.assert_close(skel_none.model.per_layer_token_embd(q_ids), expected, rtol=1e-5, atol=1e-5)
    skel_none.model.per_layer_token_embd.close()


def test_shared_quant_state_code_not_dropped_in_layer_stream() -> None:
    """Verify two modules sharing one qstate.code tensor BOTH stay bound via one deduped slab slice."""

    class _FakeQState:
        def __init__(self, code: torch.Tensor) -> None:
            self.code = code

    shared_code = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)

    class _TwoQModLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m1 = nn.Module()
            p1 = nn.Parameter(torch.randn(8, 8), requires_grad=False)
            p1.quant_state = _FakeQState(shared_code)  # type: ignore[attr-defined]
            self.m1.weight = p1

            self.m2 = nn.Module()
            p2 = nn.Parameter(torch.randn(8, 8), requires_grad=False)
            p2.quant_state = _FakeQState(shared_code)  # type: ignore[attr-defined]
            self.m2.weight = p2

            self.lora = nn.Parameter(torch.randn(8, 8) * 0.05, requires_grad=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s1 = self.m1.weight.quant_state.code.sum()  # type: ignore[attr-defined]
            s2 = self.m2.weight.quant_state.code.sum()  # type: ignore[attr-defined]
            return x + (s1 - s2) * 0.0 + x @ self.lora.t()

    class _QModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(16, 8)
            self.embed_tokens.weight.requires_grad_(False)
            self.layers = nn.ModuleList([_TwoQModLayer(), _TwoQModLayer()])

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(ids)
            for layer in self.layers:
                h = layer(h)
            return h

    qm = _QModel()
    handle = install_layer_stream(qm, offload_layers=2, device="cpu")
    pack0 = handle._controller.packs[0]  # type: ignore[union-attr]
    code_entries = [e for e in pack0.entries if e.attr_name == "code"]
    assert len(code_entries) == 2
    assert code_entries[0].slab_offset == code_entries[1].slab_offset
    assert sum(1 for e in code_entries if not e.is_alias) == 1
    out = qm(torch.tensor([[1, 2, 3]]))
    assert torch.isfinite(out).all()
    uninstall_layer_stream(qm)


def test_resident_only_handle_when_auto_plan_fits_and_refuse_generate() -> None:
    """Auto offload attaches a resident-only handle when all layers fit in VRAM."""
    from actuator.errors import ActuatorRefusal

    model = _ToyCausalLM(num_layers=2, hidden=16, vocab=32)
    gen_calls: list[int] = []
    model.generate = lambda *a, **kw: (gen_calls.append(1), "ok")[1]  # type: ignore[method-assign]

    handle = install_layer_stream(
        model,
        offload_layers="auto",
        device="cpu",
        refuse_generate=True,
        _free_vram_bytes=64 * (1024**3),
    )
    assert not handle.active
    assert not is_layer_streamed(model)
    assert getattr(model, "_actuator_layer_stream_handle", None) is handle

    # generate() MUST be refused while refuse_generate=True even when plan.active == False.
    with pytest.raises(ActuatorRefusal, match="Naive token-by-token"):
        model.generate()
    assert gen_calls == []

    # pause() / resume() work cleanly on the resident-only handle.
    p_rep = handle.pause()
    assert p_rep["paused"] is True and p_rep.get("resident_only") is True
    assert handle.paused is True
    with pytest.raises(RuntimeError, match="paused"):
        model.generate()
    r_rep = handle.resume()
    assert r_rep["resumed"] is True and handle.paused is False

    # Disabling refuse_generate allows generate(); uninstall restores original method.
    assert handle.set_refuse_generate(False) is True
    assert model.generate() == "ok"
    assert gen_calls == [1]
    uninstall_layer_stream(model)
    assert getattr(model, "_actuator_layer_stream_handle", None) is None
    assert model.generate() == "ok"


def test_pause_rollback_on_mid_offload_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """Codex #14: LayerStreamController.pause() rolls back atomically on mid-offload error."""
    from actuator.adapters.trl.fastpath import layer_stream as ls_mod

    model = _ToyCausalLM(num_layers=3, hidden=16, vocab=32)
    handle = install_layer_stream(model, offload_layers=2, device="cpu")
    ctrl = handle._controller
    assert ctrl is not None
    orig_slots = len(ctrl.slots)
    assert orig_slots >= 1

    def _boom(*args: object, **kwargs: object) -> dict[str, object]:
        raise MemoryError("simulated host RAM OOM mid-pause")

    monkeypatch.setattr(ls_mod, "offload_resident_gpu_state", _boom)
    with pytest.raises(MemoryError, match="simulated host RAM OOM"):
        handle.pause()

    assert handle.paused is False
    assert ctrl._pause_state is None
    assert len(ctrl.slots) == orig_slots
    out = model(torch.tensor([[1, 2, 3]]))
    assert torch.isfinite(out).all()
    uninstall_layer_stream(model)


def test_probe_norm_arithmetic_meta_does_not_poison_cache() -> None:
    """Seat 2 Nit 5: meta-device norm weight returns None without poisoning _PROBED_CLASSES."""
    from actuator.adapters.trl.fastpath.norm import _PROBED_CLASSES, _probe_norm_arithmetic

    class _CustomRMSNorm(nn.Module):
        def __init__(self, width: int, device: str = "cpu") -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(width, device=device, dtype=torch.float32))
            self.variance_epsilon = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
            return (xf * r * self.weight.float()).to(x.dtype)

    meta_mod = _CustomRMSNorm(16, device="meta")
    assert _probe_norm_arithmetic(meta_mod, "variance_epsilon") is None
    assert not any(k[0] is _CustomRMSNorm for k in _PROBED_CLASSES)

    real_mod = _CustomRMSNorm(16, device="cpu")
    res = _probe_norm_arithmetic(real_mod, "variance_epsilon")
    assert res == (0.0, False)


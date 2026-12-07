"""Tests for consumer GPU VRAM gating and Apple Silicon unified-memory fit checks in
:mod:`actuator.recipes.hardware`."""

from __future__ import annotations

from actuator.recipes import hardware, memory
from actuator.recipes.hardware import Machine

_LLAMA_8B_CFG = {
    "model_type": "llama",
    "vocab_size": 128256,
    "hidden_size": 4096,
    "num_hidden_layers": 32,
    "intermediate_size": 14336,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
}

_QWEN_7B_CFG = {
    "model_type": "qwen2",
    "vocab_size": 152064,
    "hidden_size": 3584,
    "num_hidden_layers": 28,
    "intermediate_size": 18944,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
}

_QWEN3_4B_CFG = {
    "model_type": "qwen3",
    "vocab_size": 151936,
    "hidden_size": 2560,
    "num_hidden_layers": 36,
    "intermediate_size": 9728,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
}

_FAKE_CATALOG = [
    {
        "id": "meta-llama/Llama-3.1-8B-Instruct",
        "revision": "rev8b",
        "parameters": 8_030_000_000,
        "hardware": ["cuda", "mps"],
    },
    {
        "id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "rev7b",
        "parameters": 7_615_616_512,
        "hardware": ["cuda", "mps"],
    },
    {
        "id": "Qwen/Qwen3-4B",
        "revision": "rev4b",
        "parameters": 4_022_000_000,
        "hardware": ["cuda", "mps"],
    },
]

_CONFIG_MAP = {
    "meta-llama/Llama-3.1-8B-Instruct@rev8b": _LLAMA_8B_CFG,
    "Qwen/Qwen2.5-7B-Instruct@rev7b": _QWEN_7B_CFG,
    "Qwen/Qwen3-4B@rev4b": _QWEN3_4B_CFG,
}


def _patch_catalog(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_listed", lambda: list(_FAKE_CATALOG))
    monkeypatch.setattr(memory, "read_config", lambda spec: dict(_CONFIG_MAP[spec]))
    monkeypatch.setattr(memory, "downloaded", lambda _spec: False)


def test_7b_and_8b_qlora_fit_on_8_to_16gb_consumer_gpus_by_default(monkeypatch) -> None:
    """Under default fast eval (strict_eval=False), 7B and 8B models fit with --low-memory
    (QLoRA) on 8 GiB, 12 GiB, 15 GiB, and 16 GiB consumer GPUs instead of being blocked by a
    mandatory 16-bit full-precision reload."""
    _patch_catalog(monkeypatch)
    for vram_gib in (8.0, 12.0, 15.0, 16.0):
        machine = Machine("cuda", (vram_gib,), ("GPU-0",), (vram_gib,))
        rows = {row["id"]: row for row in hardware.fits(machine)}
        assert rows["Qwen/Qwen2.5-7B-Instruct"]["fit"] == "fits_low_memory", (vram_gib, rows)
        assert rows["meta-llama/Llama-3.1-8B-Instruct"]["fit"] == "fits_low_memory", (vram_gib, rows)


def test_qlora_recipe_fits_directly_on_8gb_and_15gb_gpus(monkeypatch) -> None:
    """When a recipe already enables QLoRA (quantization: nf4 + 8-bit optim), 7B and 8B report
    fit=='fits' on 8 GiB and 15 GiB GPUs under default fast eval."""
    _patch_catalog(monkeypatch)
    doc = {
        "model": "meta-llama/Llama-3.1-8B-Instruct@rev8b",
        "quantization": "nf4",
        "lora": {"r": 16, "alpha": 16},
        "transform": {"kind": "sft", "dataset": "train.jsonl"},
        "training": {"max_length": 1024, "optim": "paged_adamw_8bit"},
        "preserve": [{"probe": "format-invariants", "setpoint": "no-regression"}],
        "budget": {"steps": 10},
        "report": "out/report",
        "run": {"id": "test-run", "seed": 1},
    }
    for vram_gib in (8.0, 15.0):
        machine = Machine("cuda", (vram_gib,), ("GPU-0",), (vram_gib,))
        rows = {row["id"]: row for row in hardware.fits(machine, doc)}
        assert rows["meta-llama/Llama-3.1-8B-Instruct"]["fit"] == "fits", (vram_gib, rows)
        assert rows["Qwen/Qwen2.5-7B-Instruct"]["fit"] == "fits", (vram_gib, rows)


def test_strict_eval_blocks_16bit_reload_overflow(monkeypatch) -> None:
    """With strict_eval=True (--eval strict), 8B on an 8 GiB or 12 GiB GPU reports too_big
    because standalone 16-bit full-precision reload exceeds card VRAM."""
    _patch_catalog(monkeypatch)
    machine = Machine("cuda", (12.0,), ("GPU-0",), (12.0,))
    rows = {row["id"]: row for row in hardware.fits(machine, strict_eval=True)}
    assert rows["meta-llama/Llama-3.1-8B-Instruct"]["fit"] == "too_big"
    assert "strict 16-bit evaluation" in rows["meta-llama/Llama-3.1-8B-Instruct"]["reason"]


def test_apple_silicon_estimates_unmeasured_models_via_mlx(monkeypatch) -> None:
    """On Apple Silicon (mps), models without stored peak_memory_gib are estimated generically
    via MLX unified-memory estimation instead of returning not_checked."""
    _patch_catalog(monkeypatch)
    mac_16gb = Machine("mps", (16.0,))
    rows = {row["id"]: row for row in hardware.fits(mac_16gb)}
    assert rows["Qwen/Qwen3-4B"]["fit"] in ("fits", "fits_low_memory"), rows["Qwen/Qwen3-4B"]
    assert rows["Qwen/Qwen3-4B"]["peak_gib"] is not None
    assert rows["meta-llama/Llama-3.1-8B-Instruct"]["fit"] in ("fits", "fits_low_memory", "too_big")
    assert rows["meta-llama/Llama-3.1-8B-Instruct"]["fit"] != "not_checked"


def test_vllm_fits_server_share_matches_default_and_override(monkeypatch) -> None:
    """In server/async mode, vllm_fits uses SERVER_VLLM_SHARE (0.80) by default and honors
    trainer_args.vllm_gpu_memory_utilization overrides (ignoring invalid bool/NaN values)."""
    from actuator.recipes import memory

    assert hardware.SERVER_VLLM_SHARE == 0.80
    monkeypatch.setattr(memory, "read_config", lambda _m: {"model_type": "qwen2"})
    monkeypatch.setattr(memory, "stored_quantization", lambda _c: None)
    monkeypatch.setattr(memory, "bitsandbytes_4bit", lambda _c, _q: False)
    # 20 GiB weights on a 24 GiB GPU: 0.80 * 24 = 19.2 GiB (too big), 0.90 * 24 = 21.6 GiB (fits).
    monkeypatch.setattr(memory, "weights", lambda _c, quantization=None: 20 * (1024**3))

    machine = Machine("cuda", (24.0, 24.0), ("GPU-0", "GPU-1"), (24.0, 24.0))
    base_doc = {
        "model": "test/model-20g",
        "training": {"use_vllm": True, "vllm_mode": "server"},
        "trainer_args": {},
    }
    why_default = hardware.vllm_fits(machine, base_doc, processes=1)
    assert why_default is not None and "0.8" in why_default

    override_doc = {**base_doc, "trainer_args": {"vllm_gpu_memory_utilization": 0.90}}
    assert hardware.vllm_fits(machine, override_doc, processes=1) is None

    # Invalid bool override must be ignored (falls back to 0.80, not treated as 1.0).
    bool_doc = {**base_doc, "trainer_args": {"vllm_gpu_memory_utilization": True}}
    why_bool = hardware.vllm_fits(machine, bool_doc, processes=1)
    assert why_bool is not None and "0.8" in why_bool

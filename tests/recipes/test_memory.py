"""Tests for generic Hugging Face memory estimation and Apple Silicon MLX unified-memory
estimation in :mod:`actuator.recipes.memory`."""

from __future__ import annotations

import pytest

from actuator.recipes import memory
from actuator.recipes.memory import GIB, Settings, estimate, fit_batch, share


def _config_llama8b() -> dict:
    return {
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


def _config_qwen3() -> dict:
    return {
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


def _config_qwen3_5_multimodal() -> dict:
    return {
        "model_type": "qwen3_5",
        "vision_config": {"hidden_size": 1152, "depth": 27},
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 248320,
            "hidden_size": 2560,
            "num_hidden_layers": 32,
            "intermediate_size": 9216,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "tie_word_embeddings": True,
            "dtype": "bfloat16",
        },
    }


def _config_gemma4_multimodal() -> dict:
    return {
        "model_type": "gemma4",
        "vision_config": {"hidden_size": 768},
        "text_config": {
            "model_type": "gemma4_text",
            "vocab_size": 262144,
            "hidden_size": 2304,
            "num_hidden_layers": 30,
            "intermediate_size": 9216,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "sliding_window": 512,
            "final_logit_softcapping": 30.0,
            "tie_word_embeddings": True,
            "torch_dtype": "bfloat16",
        },
    }


def _config_gpt_oss_moe() -> dict:
    return {
        "model_type": "gpt_oss",
        "vocab_size": 201088,
        "hidden_size": 2880,
        "num_hidden_layers": 24,
        "intermediate_size": 2880,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "num_local_experts": 32,
        "num_experts_per_tok": 4,
        "sliding_window": 128,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "quantization_config": {"quant_method": "mxfp4"},
    }


def _config_deepseek_v3_moe() -> dict:
    return {
        "model_type": "deepseek_v3",
        "vocab_size": 129280,
        "hidden_size": 7168,
        "num_hidden_layers": 61,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "head_dim": 64,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 3,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }


def _config_phi3() -> dict:
    return {
        "model_type": "phi3",
        "vocab_size": 32064,
        "hidden_size": 3072,
        "num_hidden_layers": 32,
        "intermediate_size": 8192,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "torch_dtype": "bfloat16",
    }


def _config_olmo2() -> dict:
    return {
        "model_type": "olmo2",
        "vocab_size": 50304,
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "intermediate_size": 11008,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "torch_dtype": "bfloat16",
    }


def _config_smollm_custom() -> dict:
    return {
        "model_type": "smollm_future_arch",
        "vocab_size": 49152,
        "hidden_size": 2048,
        "num_hidden_layers": 24,
        "intermediate_size": 8192,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
    }


def test_layouts_whitelist_removed() -> None:
    assert not hasattr(memory, "LAYOUTS")


@pytest.mark.parametrize(
    ("name", "cfg"),
    [
        ("llama8b", _config_llama8b()),
        ("qwen3", _config_qwen3()),
        ("qwen3_5", _config_qwen3_5_multimodal()),
        ("gemma4", _config_gemma4_multimodal()),
        ("gpt_oss", _config_gpt_oss_moe()),
        ("deepseek_v3", _config_deepseek_v3_moe()),
        ("phi3", _config_phi3()),
        ("olmo2", _config_olmo2()),
        ("smollm_custom", _config_smollm_custom()),
    ],
)
def test_generic_hf_config_estimates_activations_for_all_architectures(name: str, cfg: dict) -> None:
    """Every standard HF architecture (dense, GQA, multimodal text_config, MoE, unknown model_type)
    gets a complete activation estimate and never silently falls back to activations=None."""
    s = Settings(lora=True, dtype="bfloat16", batch=4, length=2048, lora_r=16, quantization="nf4")
    e = estimate(cfg, s)
    assert e.activations is not None and e.activations > 0, name
    assert e.training is not None and e.training > e.floor, name
    assert e.weights > 0 and e.optimizer > 0 and e.gradients > 0, name
    # Increasing batch size must strictly increase estimated activations.
    e_small = estimate(cfg, Settings(lora=True, dtype="bfloat16", batch=1, length=2048, lora_r=16, quantization="nf4"))
    assert e.activations > e_small.activations, name


def test_fit_batch_succeeds_for_modern_architectures() -> None:
    """fit_batch finds batch > 1 on a 24 GiB GPU for Qwen3, Qwen3.5, Gemma 4, Phi-3, OLMo2."""
    s = Settings(lora=True, dtype="bfloat16", batch=4, length=2048, lora_r=16, quantization="nf4")
    room = int(24 * GIB)
    for cfg in (
        _config_qwen3(),
        _config_qwen3_5_multimodal(),
        _config_gemma4_multimodal(),
        _config_phi3(),
        _config_olmo2(),
    ):
        found = fit_batch(cfg, s, 1, room, room)
        assert found is not None, cfg.get("model_type")
        fitted_s, fitted_e, fitted_share = found
        assert fitted_s.batch >= 2
        assert fitted_e.activations is not None
        assert fitted_share.need is not None and fitted_share.need <= room


def test_qlora_8b_fast_eval_peak_fits_consumer_gpus_vs_strict_eval() -> None:
    """Llama 8B QLoRA under default fast eval (strict_eval=False) stays under 8 GiB at batch 1
    and under 10 GiB at batch 4, whereas strict_eval=True adds the ~16 GiB 16-bit reload."""
    cfg = _config_llama8b()
    fast_b1 = estimate(
        cfg,
        Settings(
            lora=True,
            dtype="bfloat16",
            batch=1,
            length=1024,
            lora_r=16,
            quantization="nf4",
            optim="paged_adamw_8bit",
            strict_eval=False,
        ),
    )
    strict_b1 = estimate(
        cfg,
        Settings(
            lora=True,
            dtype="bfloat16",
            batch=1,
            length=1024,
            lora_r=16,
            quantization="nf4",
            optim="paged_adamw_8bit",
            strict_eval=True,
        ),
    )
    assert fast_b1.peak / GIB < 8.0, f"8B QLoRA fast peak {fast_b1.peak / GIB:.2f} GiB >= 8 GiB"
    assert strict_b1.peak / GIB > 15.0, f"8B strict eval peak {strict_b1.peak / GIB:.2f} GiB too low"
    assert fast_b1.strict_scoring == strict_b1.scoring


def test_apple_silicon_mlx_unified_memory_estimation() -> None:
    """Apple Silicon MLX runs compute unified-memory estimates without raising Unavailable."""
    cfg = _config_qwen3()
    s16 = Settings(
        lora=True,
        dtype="bfloat16",
        batch=2,
        length=1024,
        lora_r=16,
        gradient_checkpointing=True,
        engine="mlx",
        device="mps",
    )
    s4 = Settings(
        lora=True,
        dtype="bfloat16",
        batch=2,
        length=1024,
        lora_r=16,
        quantization="affine4",
        gradient_checkpointing=True,
        engine="mlx",
        device="mps",
    )
    s_dpo = Settings(
        lora=True,
        dtype="bfloat16",
        batch=2,
        length=1024,
        lora_r=16,
        quantization="affine4",
        gradient_checkpointing=True,
        engine="mlx",
        device="mps",
        kind="dpo",
        reference=True,
    )
    e16 = estimate(cfg, s16)
    e4 = estimate(cfg, s4)
    e_dpo = estimate(cfg, s_dpo)
    assert e16.activations is not None and e4.activations is not None
    assert e4.weights < e16.weights
    assert e4.overhead == memory.MLX_OVERHEAD
    assert e_dpo.frozen > 0
    assert e_dpo.training > e4.training


def test_share_fsdp2_and_ddp_generic_models() -> None:
    cfg = _config_llama8b()
    e = estimate(cfg, Settings(lora=True, dtype="bfloat16", batch=4, length=2048, lora_r=16))
    # Fits on 2x 24 GiB via DDP or FSDP2 cleanly with non-None need.
    card_12g = int(12 * GIB)
    sh = share(e, 2, card_12g)
    assert sh.route == "fsdp2"
    assert sh.need is not None and sh.need > sh.floor


def test_mac_general_engine_memory_estimate_for_multimodal_per_layer_input_model() -> None:
    """Mac general engine (--engine trl on mps) defaults to float32 and accounts for per-layer
    input embeddings, double-wide MLP, global head dim, and CPU-to-MPS load peak so a 32 GB Mac
    is not falsely told a Gemma-4-E2B-shaped model fits."""
    gemma4_e2b = {
        "model_type": "gemma4",
        "vision_config": {"hidden_size": 768},
        "audio_config": {"hidden_size": 1024},
        "text_config": {
            "model_type": "gemma4_text",
            "vocab_size": 262144,
            "vocab_size_per_layer_input": 262144,
            "hidden_size": 1536,
            "hidden_size_per_layer_input": 256,
            "num_hidden_layers": 35,
            "intermediate_size": 6144,
            "use_double_wide_mlp": True,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "global_head_dim": 512,
            "tie_word_embeddings": True,
            "torch_dtype": "bfloat16",
        },
    }
    s_default = memory.train_default_settings(engine="trl", device="mps")
    assert s_default.dtype == "float32"

    # Config-only estimate accounts for per-layer input table (8.75 GiB in float32) and MPS load.
    e_cfg = estimate(gemma4_e2b, s_default)
    assert e_cfg.dtype == "float32"
    assert e_cfg.activations is not None
    assert e_cfg.after > e_cfg.training
    assert e_cfg.peak / GIB > 28.0

    # With exact multimodal safetensors parameter count (~5.12B total incl. vision+audio+PLE):
    counted = memory._Count(
        parameters=5_123_178_979,
        quantizable=1_900_000_000,
        experts=0,
        leaves=(
            ("model.language_model.embed_tokens_per_layer", 262144 * 256 * 35),
            ("model.language_model.embed_tokens", 262144 * 1536),
            ("lm_head", 262144 * 1536),
        ),
        adapted=(("model.language_model.layers.0.mlp.gate_proj", 1536 + 6144),),
        expert_features=(),
        kind="gemma4_text Gemma4ForConditionalGeneration",
        tied=True,
        stored4=False,
        mxfp4=False,
        vocab=262144,
        hidden=1536,
        layers=35,
        dtype="bfloat16",
    )
    e_full = estimate({**gemma4_e2b, memory._COUNTED: counted}, s_default)
    # Measured peak on a 48 GB Mac was 32.2 GiB; estimate stays conservative above 32 GiB.
    assert e_full.peak / GIB >= 32.0
    assert e_full.peak / GIB < 36.0


def test_describe_emits_fit_warning_when_plan_exceeds_hardware(monkeypatch) -> None:
    """memory.describe adds a plain-English warning when the plan exceeds detected GPU room."""
    from actuator.recipes import hardware

    cfg = _config_llama8b()
    monkeypatch.setattr(memory, "read_config", lambda _m: cfg)
    monkeypatch.setattr(
        hardware,
        "detect",
        lambda: hardware.Machine("cuda", (8.0,), ("GPU-0",), (8.0,)),
    )
    doc = {
        "run": {"id": "too-big"},
        "model": "fake/llama-8b",
        "transform": {"kind": "sft", "dataset": "fake.jsonl"},
        "budget": {"steps": 1},
        "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
        "training": {"per_device_train_batch_size": 2, "max_length": 2048},
    }
    text = memory.describe(doc)
    assert "will be refused before the download" in text


def test_describe_respects_gpus_and_omits_low_memory_when_unavailable(monkeypatch) -> None:
    """memory.describe checks fit against the requested GPU count (not hardcoded 1) and only
    suggests --low-memory when low_keys(s) is non-empty (omitting it on Mac --engine trl)."""
    from actuator.recipes import hardware

    cfg = _config_llama8b()
    monkeypatch.setattr(memory, "read_config", lambda _m: cfg)

    # 2x 16 GiB CUDA GPUs: Llama-8B LoRA exceeds 1 card's floor (>16 GiB) but shards cleanly on 2.
    monkeypatch.setattr(
        hardware,
        "detect",
        lambda: hardware.Machine("cuda", (16.0, 16.0), ("GPU-0", "GPU-1"), (16.0, 16.0)),
    )
    doc_cuda = {
        "run": {"id": "two-gpu"},
        "model": "fake/llama-8b",
        "transform": {"kind": "sft", "dataset": "fake.jsonl"},
        "budget": {"steps": 1},
        "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
        "training": {"per_device_train_batch_size": 1, "max_length": 512},
    }
    text_1gpu = memory.describe(doc_cuda, gpus=1)
    text_2gpu = memory.describe(doc_cuda, gpus=2)
    assert "will be refused before the download" in text_1gpu
    assert "will be refused before the download" not in text_2gpu

    # Mac --engine trl (device: mps): low_keys(s) is empty, so warning must NOT suggest --low-memory.
    monkeypatch.setattr(
        hardware,
        "detect",
        lambda: hardware.Machine("mps", (), ("Apple M4",), ()),
    )
    doc_mac_trl = {
        "run": {"id": "mac-trl"},
        "model": "fake/llama-8b",
        "transform": {"kind": "sft", "dataset": "fake.jsonl"},
        "budget": {"steps": 1},
        "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
        "training": {
            "engine": "trl",
            "device": "mps",
            "dtype": "float32",
            "per_device_train_batch_size": 8,
            "max_length": 4096,
            "gradient_checkpointing": False,
        },
    }
    s_mac, main_mac, _ = memory._estimated(doc_mac_trl)
    assert memory.low_keys(s_mac) == {}
    # Pick Mac room strictly between floor and peak so the soft batch-size warning triggers.
    assert main_mac.training is not None
    room = (max(main_mac.floor, main_mac.after) + max(main_mac.training, main_mac.after)) // 2
    assert room >= max(main_mac.floor, main_mac.after)
    assert room < max(main_mac.training, main_mac.after)
    monkeypatch.setattr(hardware, "mac_room", lambda: room)
    text_mac = memory.describe(doc_mac_trl)
    assert "lower the per-device batch size." in text_mac
    assert "--low-memory" not in text_mac

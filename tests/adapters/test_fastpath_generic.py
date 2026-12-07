"""Unit tests for model-agnostic fastpath discovery, FSDP2 per-module activation, compute
capability 7.5 SDPA fallback, kernels DO_NOT_TRACK patch, Unsloth FastVisionModel, native MLX
evaluation, and install.sh."""

from __future__ import annotations

import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


# ---------------------------------------------------------------------------
# 1. Generic _find_layer_lists, blocklist & KV-sharing guard (compile.py)
# ---------------------------------------------------------------------------


def test_find_layer_lists_discovers_generic_architectures_and_skips_vision_towers() -> None:
    from actuator.adapters.trl.fastpath import compile as compiling

    class FakeVisionLayer(torch.nn.Module):
        def forward(self, x):
            return x

    class CustomArchDecoderLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(8, 8)

        def forward(self, x):
            return self.lin(x)

    class FakeMultimodalModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_tower = torch.nn.Module()
            self.vision_tower.layers = torch.nn.ModuleList([FakeVisionLayer(), FakeVisionLayer()])
            self.language_model = torch.nn.Module()
            self.language_model.embed_tokens = torch.nn.Embedding(16, 8)
            self.language_model.layers = torch.nn.ModuleList(
                [CustomArchDecoderLayer(), CustomArchDecoderLayer(), CustomArchDecoderLayer()]
            )

    model = FakeMultimodalModel()
    lists = compiling._find_layer_lists(model)
    assert len(lists) == 1
    assert lists[0] is model.language_model.layers


def test_find_layer_lists_works_across_real_hf_architectures() -> None:
    from transformers import (
        Olmo2Config,
        Olmo2ForCausalLM,
        Phi3Config,
        Phi3ForCausalLM,
        Qwen3Config,
        Qwen3ForCausalLM,
    )

    from actuator.adapters.trl.fastpath import compile as compiling

    shared = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
    }
    for cls, cfg in (
        (Qwen3ForCausalLM, Qwen3Config(**shared, head_dim=8)),
        (Phi3ForCausalLM, Phi3Config(**shared, pad_token_id=0)),
        (Olmo2ForCausalLM, Olmo2Config(**shared)),
    ):
        model = cls(cfg)
        lists = compiling._find_layer_lists(model)
        assert len(lists) == 1, cls.__name__
        assert len(lists[0]) == 2, cls.__name__


def test_compile_blocklists_gemma4_and_heterogeneous_gpt_oss() -> None:
    try:
        from transformers import (
            Gemma4ForCausalLM,
            Gemma4TextConfig,
            GptOssConfig,
            GptOssForCausalLM,
        )
    except ImportError:
        pytest.skip("installed transformers does not include Gemma4 / GptOss")

    from actuator.adapters.trl.fastpath import checkpoint
    from actuator.adapters.trl.fastpath import compile as compiling

    gemma_cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=8,
        layer_types=["sliding_attention", "full_attention"],
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=64,
        sliding_window=16,
        num_kv_shared_layers=1,
    )
    gemma = Gemma4ForCausalLM(gemma_cfg)
    assert checkpoint.uses_kv_sharing(gemma)
    report = compiling.install(
        gemma,
        packed_rows=False,
        packed_lengths=False,
        packing=False,
        batch_size=1,
        method="sft",
        liger_rotary=False,
    )
    assert not report["active"]
    assert "Gemma4TextDecoderLayer" in report["why_not"]

    gpt_cfg = GptOssConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=2,
        num_experts_per_tok=1,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=16,
    )
    gpt = GptOssForCausalLM(gpt_cfg)
    report_gpt = compiling.install(
        gpt,
        packed_rows=False,
        packed_lengths=False,
        packing=False,
        batch_size=2,
        method="sft",
        liger_rotary=False,
    )
    assert not report_gpt["active"]
    assert "GptOssDecoderLayer" in report_gpt["why_not"]


# ---------------------------------------------------------------------------
# 2. Trait-based fused_loss head discovery & softcapping (loss.py)
# ---------------------------------------------------------------------------


def test_loss_head_problem_is_trait_based_and_reads_softcap() -> None:
    from actuator.adapters.trl.fastpath import loss

    class FakeCausal(torch.nn.Module):
        def __init__(self, *, bias: bool = False, softcap: float | None = None, logit_scale: float | None = None) -> None:
            super().__init__()
            self.base_model = torch.nn.Identity()
            self.lm_head = torch.nn.Linear(16, 64, bias=bias)
            self.lm_head.weight.requires_grad_(False)
            self.config = SimpleNamespace(
                model_type="brand_new_family",
                final_logit_softcapping=softcap,
                logit_scale=logit_scale,
                get_text_config=lambda: self.config,
            )

        def get_output_embeddings(self):
            return self.lm_head

    # Any unknown model family passes structural checks up to the CUDA device check (no name gate!).
    m_plain = FakeCausal()
    problem = loss._head_problem(m_plain, "fallback")
    assert problem is not None and "CUDA" in problem
    assert "families" not in problem

    # Gemma-style final_logit_softcapping is extracted cleanly.
    m_gemma = FakeCausal(softcap=30.0)
    assert loss._softcap_of(m_gemma) == 30.0
    assert loss._softcap_of(m_plain) == 0.0

    # Biased head or non-unit logit_scale are rejected structurally.
    assert "bias" in (loss._head_problem(FakeCausal(bias=True), "fallback") or "")
    assert "logit_scale" in (loss._head_problem(FakeCausal(logit_scale=0.5), "fallback") or "")


# ---------------------------------------------------------------------------
# 3. Trait-based fused_norm discovery (norm.py)
# ---------------------------------------------------------------------------


def test_norm_discovers_hf_and_custom_rmsnorms_by_traits() -> None:
    try:
        from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3RMSNorm
        from transformers.models.gemma2.modeling_gemma2 import Gemma2RMSNorm
        from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
        from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRMSNorm
        from transformers.models.olmo2.modeling_olmo2 import Olmo2RMSNorm
        from transformers.models.phi3.modeling_phi3 import Phi3RMSNorm
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
    except ImportError:
        pytest.skip("installed transformers lacks Gemma4/GptOss/Qwen3.5 RMSNorm classes")

    from actuator.adapters.trl.fastpath import norm

    assert norm._classify_norm(Phi3RMSNorm(16)) == (0.0, True, "variance_epsilon")
    assert norm._classify_norm(DeepseekV3RMSNorm(16)) == (0.0, True, "variance_epsilon")
    assert norm._classify_norm(Olmo2RMSNorm(16)) == (0.0, False, "variance_epsilon")
    assert norm._classify_norm(GptOssRMSNorm(16)) == (0.0, False, "variance_epsilon")
    assert norm._classify_norm(Qwen3_5RMSNorm(16)) == (1.0, False, "eps")
    assert norm._classify_norm(Gemma2RMSNorm(16)) == (1.0, False, "eps")
    assert norm._classify_norm(Gemma4RMSNorm(16)) == (0.0, False, "eps")
    assert norm._classify_norm(Gemma4RMSNorm(16, with_scale=False)) is None

    # Generic custom RMSNorm outside transformers is classified via numerical trait probe.
    class CustomUnitOffsetRMSNorm(torch.nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            return (out * (1.0 + self.weight.float())).to(x.dtype)

    assert norm._classify_norm(CustomUnitOffsetRMSNorm(16)) == (1.0, False, "eps")

    # Biased LayerNorm and 2-input gated norms are rejected cleanly.
    assert norm._classify_norm(torch.nn.LayerNorm(16)) is None

    class GatedRMSNorm(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(dim))
            self.eps = 1e-6

        def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
            return x * gate

    assert norm._classify_norm(GatedRMSNorm(16)) is None


# ---------------------------------------------------------------------------
# 4. Trait-based FusedLoraLinear on non-whitelisted architecture (lora.py)
# ---------------------------------------------------------------------------


def test_lora_fuses_non_whitelisted_phi3_projections_generically() -> None:
    peft = pytest.importorskip("peft")
    from transformers import Phi3Config, Phi3ForCausalLM

    from actuator.adapters.trl.fastpath import lora

    cfg = Phi3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        pad_token_id=0,
    )
    base = Phi3ForCausalLM(cfg).double()
    model = peft.get_peft_model(
        base,
        peft.LoraConfig(r=4, lora_alpha=8, target_modules=["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]),
    )
    report = lora.install(model)
    assert report["active"], report
    assert report["projections"] == 4, report


# ---------------------------------------------------------------------------
# 5. FSDP2 per-module fastpath & compute capability 7.5 SDPA fallback
# ---------------------------------------------------------------------------


def test_fsdp2_keeps_per_module_fastpath_active(monkeypatch) -> None:
    from actuator.adapters.trl import appliance, fastpath
    from actuator.adapters.trl.fastpath import attention, norm

    monkeypatch.setattr(appliance, "launch_engine", lambda: "FSDP2")
    monkeypatch.setattr(attention, "sdpa_unavailable", lambda: None)
    monkeypatch.setattr(norm, "unavailable", lambda: None)
    monkeypatch.setattr(fastpath, "attention_model_problem", lambda *_a, **_k: None)

    recipe = SimpleNamespace(engine_args={}, model_args={}, model="local/model")
    for part in ("fused_lora", "fused_loss", "fused_norm", "fast_attention", "fast_qsa", "lean_step"):
        assert fastpath._why_not(recipe, part) is None, part
    for part in ("compile_layers", "fused_nf4"):
        reason = fastpath._why_not(recipe, part)
        assert reason is not None and "FSDP2" in reason, (part, reason)

    monkeypatch.setattr(appliance, "launch_engine", lambda: "DEEPSPEED")
    for part in (
        "fused_lora",
        "fused_loss",
        "fused_norm",
        "fast_attention",
        "fast_qsa",
        "lean_step",
        "compile_layers",
        "fused_nf4",
    ):
        assert fastpath._why_not(recipe, part) is not None


def test_turing_sm75_falls_back_cleanly_to_sdpa(monkeypatch) -> None:
    from actuator.adapters.trl import appliance, fastpath
    from actuator.adapters.trl.fastpath import attention

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i=0: (7, 5))
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: True)
    monkeypatch.setattr(appliance, "launch_engine", lambda: None)
    monkeypatch.setattr(fastpath, "attention_model_problem", lambda *_a, **_k: None)

    assert attention.sdpa_unavailable() is None
    varlen_reason = attention.unavailable()
    assert varlen_reason is not None and "sdpa" in varlen_reason.lower()
    if hasattr(torch.nn.attention, "varlen"):
        assert "7.5" in varlen_reason

    recipe = SimpleNamespace(engine_args={}, model_args={}, model="local/model")
    assert fastpath._why_not(recipe, "fast_attention") is None


# ---------------------------------------------------------------------------
# 6. loading.py DO_NOT_TRACK=1 kernels telemetry patch
# ---------------------------------------------------------------------------


def test_patch_kernels_telemetry_clears_empty_user_agent(monkeypatch) -> None:
    from actuator.adapters import loading

    fake_ku = types.ModuleType("kernels.utils")

    def fake_get_hf_api(user_agent=None):
        return SimpleNamespace(user_agent="" if user_agent is None else user_agent)

    fake_ku._get_hf_api = fake_get_hf_api
    monkeypatch.setitem(sys.modules, "kernels.utils", fake_ku)

    loading._patch_kernels_telemetry()
    api_empty = fake_ku._get_hf_api()
    assert api_empty.user_agent is None
    api_custom = fake_ku._get_hf_api("custom/1.0")
    assert api_custom.user_agent == "custom/1.0"


# ---------------------------------------------------------------------------
# 7. Unsloth FastVisionModel & modern version ergonomics (unsloth.py)
# ---------------------------------------------------------------------------


def test_unsloth_dispatches_to_fast_vision_model_for_multimodal(monkeypatch) -> None:
    from actuator.adapters.trl import appliance, methods, unsloth

    calls: list[tuple[str, dict]] = []

    class FakeFastLanguageModel:
        @staticmethod
        def from_pretrained(model_name=None, **kwargs):
            calls.append(("lang.from_pretrained", {"model_name": model_name, **kwargs}))
            return SimpleNamespace(name="lang"), None

        @staticmethod
        def get_peft_model(model, r=16, **kwargs):
            calls.append(("lang.get_peft_model", {"r": r, **kwargs}))
            return model

    class FakeFastVisionModel:
        @staticmethod
        def from_pretrained(model_name=None, **kwargs):
            calls.append(("vision.from_pretrained", {"model_name": model_name, **kwargs}))
            return SimpleNamespace(name="vision"), None

        @staticmethod
        def get_peft_model(
            model, r=16, finetune_vision_layers=True, finetune_language_layers=True, **kwargs
        ):
            calls.append(
                (
                    "vision.get_peft_model",
                    {
                        "r": r,
                        "finetune_vision_layers": finetune_vision_layers,
                        "finetune_language_layers": finetune_language_layers,
                        **kwargs,
                    },
                )
            )
            return model

        @staticmethod
        def for_training(model):
            calls.append(("vision.for_training", {}))

    fake_unsloth = types.ModuleType("unsloth")
    fake_unsloth.FastLanguageModel = FakeFastLanguageModel
    fake_unsloth.FastVisionModel = FakeFastVisionModel
    monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(appliance, "_stored_4bit", lambda _r: False)
    monkeypatch.setattr(appliance, "template_source", lambda _r: None)
    monkeypatch.setattr(methods, "lora_kwargs", lambda _r: {"r": 16, "lora_alpha": 16})

    recipe = SimpleNamespace(
        model="Qwen/Qwen2.5-VL-3B-Instruct@rev1",
        quantization="nf4",
        lora=SimpleNamespace(r=16, alpha=16, dropout=0.0, targets="all-linear"),
        lora_args={},
        model_args={},
        trainer_args={},
        engine_args={"finetune_vision_layers": False},
        run=SimpleNamespace(seed=42),
        transform=SimpleNamespace(kind="sft", dataset=None),
        trainer_settings=SimpleNamespace(
            engine="unsloth",
            use_vllm=False,
            gradient_checkpointing=True,
            padding_free=False,
            packing=False,
            max_length=1024,
            qat_scheme=None,
        ),
    )
    processor = SimpleNamespace(image_processor=object())
    assert unsloth.is_vision_run(recipe, processor)
    assert unsloth.engine_args_problem(recipe) is None or "finetune_vision_layers" in str(
        unsloth.engine_args_problem(recipe)
    )
    loaded = unsloth.load(recipe, processor, images=True)
    assert loaded.name == "vision"
    assert [name for name, _ in calls] == [
        "vision.from_pretrained",
        "vision.get_peft_model",
        "vision.for_training",
    ]
    assert calls[1][1]["finetune_vision_layers"] is False


def test_unsloth_unavailable_points_to_pip_extra_without_rm_rf(monkeypatch) -> None:
    import importlib.util

    from actuator.adapters.trl import unsloth

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    msg = unsloth.unsloth_unavailable()
    assert msg is not None
    assert "actuator-train[unsloth]" in msg
    assert "deleting actuator-env" not in msg
    assert "rm -rf" not in msg


# ---------------------------------------------------------------------------
# 8. Native MLX evaluation & ergonomics (adapters/mlx/)
# ---------------------------------------------------------------------------


def test_mlx_native_eval_scores_nll_margin_and_answers() -> None:
    from actuator.adapters.mlx.eval import score_plan_with_backend

    sft_plan = {
        "metric": "nll",
        "examples": 1,
        "max_new_tokens": 32,
        "rows": [
            {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]},
            {"prompt": "2+2=", "completion": "4"},
        ],
    }
    res = score_plan_with_backend(
        sft_plan,
        score_pair=lambda _p, _a, _r: (-4.0, 2),
        generate_text=lambda rows, _bound: ([f"ans-{i}" for i, _ in enumerate(rows)], [True] * len(rows)),
    )
    assert res["scorer"] == "mlx_native"
    assert res["values"] == [2.0, 2.0]
    assert res["answers"] == ["ans-0"]
    assert res["answers_eos"] == [True]

    dpo_plan = {
        "metric": "margin",
        "examples": 1,
        "max_new_tokens": 32,
        "rows": [{"prompt": "Q", "chosen": "good", "rejected": "bad"}],
    }
    res_dpo = score_plan_with_backend(
        dpo_plan,
        score_pair=lambda _p, ans, _r: (-1.0, 1) if ans == "good" else (-3.5, 1),
        generate_text=lambda rows, _bound: (["good" for _ in rows], [True] * len(rows)),
    )
    assert res_dpo["values"] == [2.5]
    assert res_dpo["scorer"] == "mlx_native"


def test_mlx_key_notes_maps_and_ignores_cleanly() -> None:
    from actuator.adapters.mlx import mlx_key_notes

    recipe = SimpleNamespace(
        trainer_settings=SimpleNamespace(
            optim="paged_adamw_8bit",
            lr_scheduler_type="cosine_with_restarts",
            use_liger_kernel=True,
            expandable_segments=True,
            activation_offloading=False,
            packing=False,
            padding_free=False,
            save_total_limit=2,
            report_to="none",
            enable_thinking=None,
            select_best=False,
            early_stopping_patience=None,
            chat_template=None,
        )
    )
    notes = mlx_key_notes(recipe)
    assert any("paged_adamw_8bit" in n for n in notes)
    assert any("cosine_with_restarts" in n for n in notes)
    assert any("use_liger_kernel" in n for n in notes)
    assert any("expandable_segments" in n for n in notes)


# ---------------------------------------------------------------------------
# 9. scripts/install.sh (CUDA 12 vLLM, ROCm route, incremental in-place updates)
# ---------------------------------------------------------------------------


def test_install_sh_syntax_and_inplace_update_dry_run(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    script = repo / "scripts" / "install.sh"
    syntax = subprocess.run(["sh", "-n", str(script)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    # Simulate an existing Actuator environment and verify in-place dry-run does NOT refuse it.
    env_dir = tmp_path / "actuator-env"
    (env_dir / "bin").mkdir(parents=True)
    (env_dir / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (env_dir / "bin" / "uv").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (env_dir / "bin" / "uv").chmod(0o755)
    (env_dir / "bin" / "python").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (env_dir / "bin" / "python").chmod(0o755)

    # Provide a tiny constraints file so dry-run works without needing uv.lock in tmp_path.
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("torch==2.13.0\n", encoding="utf-8")

    res = subprocess.run(
        [
            "sh",
            str(script),
            "--source",
            str(repo),
            "--constraints",
            str(constraints),
            "--dir",
            str(env_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert "updating existing Actuator environment" in res.stdout
    assert "reusing existing" in res.stdout

    # Check script text verifies CUDA 12 vLLM and ROCm index routing exist.
    body = script.read_text(encoding="utf-8")
    assert "wheels.vllm.ai/$TAG" in body
    assert "rocm6.3" in body
    assert "download.pytorch.org/whl/$TAG" in body
    assert "delete it" not in body
    assert shutil.which("sh") is not None

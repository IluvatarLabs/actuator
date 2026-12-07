"""Validated recipe schema, coherent defaults, catalog coverage, and shared contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from actuator.adapters.mlx import MLX_HARD_UNSUPPORTED
from actuator.recipes.catalog import fetch_catalog, list_catalog
from actuator.recipes.schema import (
    DEFAULT_DPO_BETA,
    DEFAULT_MAX_LENGTH,
    DEFAULT_SAVE_STEPS,
    DEFAULT_SAVE_TOTAL_LIMIT,
    FAST_PATH_PARTS,
    RecipeValidationError,
    default_save_steps,
    hub_source,
    load_recipe,
    parse_recipe,
)

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = ROOT / "recipes" / "catalog"

MINIMAL: dict[str, Any] = {
    "run": {"id": "t"},
    "model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
    "transform": {"kind": "sft", "dataset": "examples/data/tiny-sft.jsonl"},
    "budget": {"steps": 8},
    "report": "out/",
}


def recipe(**over: Any) -> dict[str, Any]:
    out = {k: (v.copy() if isinstance(v, (dict, list)) else v) for k, v in MINIMAL.items()}
    out.update(over)
    return out


# ---------------------------------------------------------------------------
# Shared Interface Contract & optional evaluation
# ---------------------------------------------------------------------------


def test_shared_contract_defaults_and_optional_preserve() -> None:
    r = parse_recipe(recipe(), source="<contract>")
    assert r.eval_mode == "fast"
    assert r.strict_gate is False
    assert r.export_mode == "adapter"
    assert r.canary is False
    assert r.judge is None
    assert r.control is None
    assert r.preserve == []
    assert r.control_config().is_active is False


def test_shared_contract_explicit_values_and_control_validation() -> None:
    r = parse_recipe(
        recipe(
            eval_mode="strict",
            strict_gate=True,
            export_mode="merged",
            canary=True,
            judge="judge:gpt-4o-mini",
            control={"safety": {"interlock": True, "zclip": True}},
            preserve=[{"probe": "format-invariants", "setpoint": "no-regression"}],
        ),
        source="<contract-explicit>",
    )
    assert r.eval_mode == "strict"
    assert r.strict_gate is True
    assert r.export_mode == "merged"
    assert r.canary is True
    assert r.judge == "judge:gpt-4o-mini"
    cfg = r.control_config()
    assert cfg.is_active is True
    assert cfg.safety is not None and cfg.safety.interlock is True and cfg.safety.zclip is True
    assert len(r.preserve) == 1


@pytest.mark.parametrize(
    ("declared", "kind", "attr", "value"),
    [
        ("no-regression", "no_regression", "alpha", 0.0),
        ("within 3% of baseline", "relative", "alpha", 0.03),
        ("within 3% of reference", "relative", "alpha", 0.03),
        ("within 0.5% of baseline", "relative", "alpha", 0.005),
        ({"kind": "absolute", "value": 1e-4}, "absolute", "value", 1e-4),
        ({"kind": "relative", "alpha": 0.1}, "relative", "alpha", 0.1),
    ],
)
def test_setpoint_grammar_parses_every_form(
    declared: Any, kind: str, attr: str, value: float
) -> None:
    r = parse_recipe(
        recipe(preserve=[{"probe": "format-invariants", "setpoint": declared}]), source="<t>"
    )
    sp = r.preserve[0].setpoint
    assert sp.kind == kind
    assert getattr(sp, attr) == pytest.approx(value)


# ---------------------------------------------------------------------------
# Hand-written YAML safety & coherent method-aware defaults
# ---------------------------------------------------------------------------


def test_handwritten_yaml_sft_lora_resolves_sane_defaults_not_unit_test_constants() -> None:
    r = parse_recipe(recipe(lora={}, budget={"steps": 200}), source="<sft-lora>")
    ts = r.trainer_settings
    assert r.lora is not None
    assert r.lora.r == 16
    assert r.lora.alpha == pytest.approx(16.0)
    assert r.lora.dropout == pytest.approx(0.0)
    assert r.lora.targets == "all-linear"
    # Never falls back to 64-token / 5e-4 unit-test constants!
    assert ts.max_length == DEFAULT_MAX_LENGTH == 2048
    assert ts.learning_rate == pytest.approx(2e-4)
    assert ts.per_device_train_batch_size * ts.gradient_accumulation_steps == 8
    assert ts.lr_scheduler_type == "cosine"
    assert ts.weight_decay == pytest.approx(0.01)
    assert ts.save_steps == DEFAULT_SAVE_STEPS == 50
    assert ts.save_total_limit == DEFAULT_SAVE_TOTAL_LIMIT == 2


def test_handwritten_yaml_dpo_lora_uses_safe_lr_and_beta() -> None:
    r = parse_recipe(
        recipe(
            transform={"kind": "dpo", "dataset": "examples/data/tiny-dpo.jsonl"},
            lora={},
            budget={"steps": 100},
        ),
        source="<dpo-lora>",
    )
    ts = r.trainer_settings
    assert ts.learning_rate == pytest.approx(1e-5)
    assert ts.beta == pytest.approx(DEFAULT_DPO_BETA)
    assert ts.max_length == 2048
    # Short run (< 200 steps) auto-scales save_steps to ~25% of budget
    assert ts.save_steps == default_save_steps(100) == 25
    assert ts.save_total_limit == 2


def test_handwritten_yaml_grpo_defaults_and_managed_env() -> None:
    r = parse_recipe(
        recipe(
            transform={"kind": "grpo", "environment": "env:python-exec"},
            lora={},
            budget={"steps": 50},
        ),
        source="<grpo-env>",
    )
    ts = r.trainer_settings
    assert ts.max_length == 2048
    assert ts.enable_thinking is False
    assert ts.learning_rate == pytest.approx(5e-6)


def test_explicit_save_steps_zero_disables_rolling_checkpoints() -> None:
    r = parse_recipe(recipe(training={"save_steps": 0}), source="<no-ckpt>")
    assert r.trainer_settings.save_steps is None


def test_mlx_hard_unsupported_rejected_while_mapped_keys_allowed() -> None:
    # Mapped/ignored CUDA keys like use_liger_kernel or optim stay valid on mlx
    ok = parse_recipe(
        recipe(
            lora={},
            training={"engine": "mlx", "use_liger_kernel": True, "optim": "paged_adamw_8bit"},
        ),
        source="<mlx-ok>",
    )
    assert ok.trainer_settings.engine == "mlx"

    # Truly CUDA-only keys in MLX_HARD_UNSUPPORTED (e.g. use_vllm) are refused
    assert "use_vllm" in MLX_HARD_UNSUPPORTED
    with pytest.raises(RecipeValidationError):
        parse_recipe(
            recipe(
                transform={
                    "kind": "grpo",
                    "dataset": "examples/data/tiny-grpo.jsonl",
                    "reward": "env:math-verify",
                },
                lora={},
                training={"engine": "mlx", "use_vllm": True},
            ),
            source="<mlx-vllm>",
        )


def test_hub_source_never_splits_existing_local_path(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    local = tmp_path / "models/run@2"
    local.mkdir()
    assert hub_source("models/run@2") == ("models/run@2", None)
    assert hub_source(str(local)) == (str(local), None)
    (tmp_path / "models/run").mkdir()
    assert hub_source("models/run@2") == ("models/run@2", None)
    assert hub_source("owner/repo@abc123") == ("owner/repo", "abc123")


# ---------------------------------------------------------------------------
# Catalog API & verification of all 34 production catalog YAML files
# ---------------------------------------------------------------------------


def test_catalog_lists_and_fetches_every_recipe(tmp_path: Path) -> None:
    entries = list_catalog()
    assert len(entries) == 34
    index_payload = json.loads((CATALOG_DIR / "index.json").read_text(encoding="utf-8"))
    assert index_payload["count"] == len(entries) == 34

    sft_entries = list_catalog("sft")
    assert len(sft_entries) == 12
    assert all(e["category"] == "sft" for e in sft_entries)

    # Fetch by exact ID and by unique stem
    resolved = fetch_catalog("sft/qwen3-4b-qlora")
    assert resolved.is_file()
    assert fetch_catalog("qwen3-4b-qlora") == resolved

    # Fetch with destination copy
    copied = fetch_catalog("sft/qwen3-4b-qlora", dest=tmp_path / "my-recipe.yaml")
    assert copied.is_file()
    assert copied.read_text() == resolved.read_text()

    # Copy into an existing directory keeps original filename
    into_dir = fetch_catalog("preference/dpo-qwen3-8b-qlora", dest=tmp_path)
    assert into_dir == (tmp_path / "dpo-qwen3-8b-qlora.yaml").resolve()
    assert into_dir.is_file()


def test_every_catalog_yaml_file_parses_cleanly() -> None:
    """Every Actuator recipe in recipes/catalog/ parses via load_recipe() AND satisfies strict
    runtime rules (real TRL config fields, PEFT LoraConfig args, GRPO group arithmetic, no
    invalid nf4+use_vllm combinations, valid Hub split specs), and every mergekit configuration
    (read by `actuator merge`) is valid YAML with its required keys."""
    from dataclasses import fields

    from actuator.adapters.trl.appliance import _config_class
    from actuator.adapters.trl.methods import group_size_problem, lora_args_problem
    from actuator.data.rows import hub_parts
    from actuator.recipes.schema import trainer_args_problem

    # Known broken Hub specs that lack a default `train` split, lack a default config,
    # do not exist on Hub, or have incompatible raw column layouts.
    broken_hub_specs = {
        "HuggingFaceH4/ultrafeedback_binarized",
        "openai/gsm8k",
        "HuggingFaceM4/DocVQA",
        "HuggingFaceM4/ChartQA",
    }

    entries = list_catalog()
    assert len(entries) == 34

    actuator_parsed = 0
    door_configs = 0
    for entry in entries:
        path = fetch_catalog(entry["id"])
        assert path.is_file(), f"missing catalog file for {entry['id']}"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(raw, dict), f"{entry['id']} did not parse as a YAML mapping"
        if entry["method"] == "merge":
            assert entry["category"] == "transform"
            assert "merge_method" in raw and "base_model" in raw and "dtype" in raw
            assert "slices" in raw or "models" in raw
            door_configs += 1
            continue

        parsed = load_recipe(path)
        ts = parsed.trainer_settings
        _ = parsed.control_config()
        actuator_parsed += 1

        # 0. Never reference removed/dead control keys (curriculum, adaptive_entropy, early_stop).
        raw_control = raw.get("control")
        if isinstance(raw_control, dict):
            dead_control_keys = set(raw_control) & {"curriculum", "adaptive_entropy", "early_stop"}
            assert not dead_control_keys, (
                f"{entry['id']} declares removed control keys: {sorted(dead_control_keys)}"
            )

        # 1. Verify Hub dataset string parses cleanly and does not use known-broken bare IDs.
        if parsed.transform.dataset:
            ds_spec = parsed.transform.dataset
            assert ds_spec not in broken_hub_specs, (
                f"{entry['id']} uses broken Hub spec {ds_spec!r}"
            )
            hub_parts(ds_spec)

        # 2. Verify every trainer_args key is a real field on the installed TRL config class
        #    (except standalone specialized trainers like qsa_indexer_4m which define their own keys).
        if parsed.trainer_args and entry["id"] != "distill/qwen4-4m-qsa-indexer":
            cfg_cls = _config_class(parsed)
            prob = trainer_args_problem(
                parsed, {f.name for f in fields(cfg_cls)}, config=cfg_cls.__name__
            )
            assert prob is None, f"{entry['id']} invalid trainer_args: {prob}"

        # 3. Verify lora_args against PEFT LoraConfig.
        lprob = lora_args_problem(parsed)
        assert lprob is None, f"{entry['id']} invalid lora_args: {lprob}"

        # 4. Never combine 4-bit nf4 quantization with use_vllm (refused in async/server and on
        # vLLM >= 0.28 without vllm-bnb-plugin).
        assert not (parsed.quantization == "nf4" and ts.use_vllm), (
            f"{entry['id']} combines quantization: nf4 with use_vllm: true (vllm_mode={ts.vllm_mode})"
        )

        # 5. Verify GRPO generation batch arithmetic for the recipe's training process count.
        gpus = int((raw.get("distributed") or {}).get("gpus") or 1)
        procs = max(1, gpus - 1) if ts.use_vllm and ts.vllm_mode in ("server", "async") else gpus
        gprob = group_size_problem(parsed, procs)
        assert gprob is None, f"{entry['id']} group_size_problem(procs={procs}): {gprob}"

    assert actuator_parsed == 32
    assert door_configs == 2


def test_schema_rejects_invalid_vllm_gpu_memory_utilization() -> None:
    base = {
        "model": "Qwen/Qwen3-4B",
        "lora": {"r": 16, "alpha": 32},
        "transform": {"kind": "grpo", "dataset": "d.jsonl", "reward": "json"},
        "training": {"use_vllm": True, "vllm_mode": "server"},
        "budget": {"steps": 10},
        "report": "runs/grpo",
    }
    for bad in (True, False, 0.0, -0.5, 1.2, float("nan"), float("inf"), "0.8"):
        doc = {**base, "trainer_args": {"vllm_gpu_memory_utilization": bad}}
        with pytest.raises(RecipeValidationError, match="vllm_gpu_memory_utilization"):
            parse_recipe(doc)

    valid = parse_recipe({**base, "trainer_args": {"vllm_gpu_memory_utilization": 0.75}})
    assert valid.trainer_args["vllm_gpu_memory_utilization"] == 0.75


def test_schema_engine_args_fast_qsa_toggle_validation() -> None:
    assert "fast_qsa" in FAST_PATH_PARTS

    r_default = parse_recipe(recipe(training={"engine": "actuator"}))
    assert r_default.engine_args.get("fast_qsa", True) is True

    r_on = parse_recipe(
        recipe(training={"engine": "actuator"}, engine_args={"fast_qsa": True})
    )
    assert r_on.engine_args["fast_qsa"] is True

    r_off = parse_recipe(
        recipe(training={"engine": "actuator"}, engine_args={"fast_qsa": False})
    )
    assert r_off.engine_args["fast_qsa"] is False

    for bad in ("true", "false", 1, 0, None, [True]):
        with pytest.raises(RecipeValidationError, match="fast_qsa"):
            parse_recipe(
                recipe(training={"engine": "actuator"}, engine_args={"fast_qsa": bad})
            )


def test_schema_open_dbsa_inference_only_and_section_validation() -> None:
    from types import SimpleNamespace

    from pydantic import ValidationError

    from actuator.adapters.trl.fastpath import open_dbsa_config_from_recipe
    from actuator.recipes.schema import OpenDBSASection

    # 1. OpenDBSASection parses preset shorthand and overrides cleanly for inference/eval configs
    sec_short = OpenDBSASection.model_validate("balanced")
    assert sec_short.enabled is True and sec_short.preset == "balanced"
    cfg_short = open_dbsa_config_from_recipe(SimpleNamespace(open_dbsa=sec_short))
    assert cfg_short.block_n == 64
    assert cfg_short.skip_first_n_attn_layers == 2
    assert cfg_short.top_p == pytest.approx(0.98)

    # 2. Explicit null overrides inherit preset defaults while top_p: null clears top_p
    sec_custom = OpenDBSASection.model_validate(
        {
            "preset": "balanced",
            "skip_first_n_attn_layers": 1,
            "top_p": None,
            "block_n": None,
            "top_k_blocks": 64,
            "cpu_offload": True,
            "min_sparse_len": 8192,
        }
    )
    assert "block_n" not in sec_custom.overrides_dict()
    assert sec_custom.overrides_dict()["top_p"] is None
    cfg_custom = open_dbsa_config_from_recipe(SimpleNamespace(open_dbsa=sec_custom))
    assert cfg_custom.block_n == 64
    assert cfg_custom.skip_first_n_attn_layers == 1
    assert cfg_custom.top_p is None
    assert cfg_custom.top_k_blocks == 64
    assert cfg_custom.cpu_offload is True
    assert cfg_custom.min_sparse_len == 8192

    # 3. Disabled open_dbsa block is accepted on training recipes and resolves to None
    r_off = parse_recipe(
        recipe(
            training={"engine": "actuator"},
            open_dbsa={"enabled": False, "preset": "equal8k_fast"},
        )
    )
    assert open_dbsa_config_from_recipe(r_off) is None

    # 4. Enabled open_dbsa is REFUSED on gradient-bearing training recipes (inference/eval only)
    for train_doc in (
        recipe(training={"engine": "actuator"}, open_dbsa="balanced"),
        recipe(training={"engine": "trl"}, open_dbsa={"preset": "recall_fine"}),
        recipe(
            lora={},
            transform={"kind": "grpo", "dataset": "d.jsonl", "reward": "verifier:multidoc"},
            training={"engine": "actuator"},
            open_dbsa="balanced",
        ),
    ):
        with pytest.raises(RecipeValidationError, match="inference and no-grad evaluation only"):
            parse_recipe(train_doc)

    # 5. Invalid presets, out-of-range top_p, bool-for-int, and unknown keys rejected
    for bad in (
        "unknown_preset",
        {"preset": "not_a_preset"},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"block_n": True},
        {"skip_first_n_attn_layers": -1},
        {"unknown_lever": 1},
    ):
        with pytest.raises(ValidationError):
            OpenDBSASection.model_validate(bad)


def test_schema_moe_long_context_toggles_and_named_cli_flags() -> None:
    import argparse

    from actuator.recipes import named

    r_moe = parse_recipe(
        recipe(
            lora={},
            training={
                "engine": "actuator",
                "experts_in_4bit": True,
                "moe_chunk_size": 16384,
                "ple_cpu_offload": True,
            },
        )
    )
    ts = r_moe.trainer_settings
    assert ts.experts_in_4bit is True
    assert ts.moe_chunk_size == 16384
    assert ts.ple_cpu_offload is True

    # experts_in_4bit requires lora and CUDA
    with pytest.raises(RecipeValidationError, match="lora"):
        parse_recipe(recipe(training={"experts_in_4bit": True}))
    with pytest.raises(RecipeValidationError, match="CUDA-only"):
        parse_recipe(
            recipe(lora={}, training={"experts_in_4bit": True, "device": "cpu", "dtype": "float32"})
        )
    with pytest.raises(RecipeValidationError, match="CUDA-only"):
        parse_recipe(
            recipe(lora={}, training={"ple_cpu_offload": True, "device": "cpu", "dtype": "float32"})
        )
    for bad_chunk in (-1, True, False, "16384x"):
        with pytest.raises(RecipeValidationError, match="moe_chunk_size"):
            parse_recipe(recipe(lora={}, training={"moe_chunk_size": bad_chunk}))

    # Inference-only open_dbsa is NOT offered as a training CLI flag; MoE toggles ARE
    assert "open_dbsa" not in named.KEYS
    parser = argparse.ArgumentParser()
    named.add_flags(parser)
    parsed = parser.parse_args(
        [
            "--experts-in-4bit",
            "--moe-chunk-size",
            "8192",
            "--ple-cpu-offload",
        ]
    )
    typed = named.typed(parsed)
    assert typed["training.experts_in_4bit"] is True
    assert typed["training.moe_chunk_size"] == 8192
    assert typed["training.ple_cpu_offload"] is True


def test_long_context_catalog_recipes_validate_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import fields

    from trl import GRPOConfig

    from actuator.adapters.trl import appliance as trl_appliance
    from actuator.adapters.trl.methods import vllm_weights_unavailable
    from actuator.probes.reward import spec_problem
    from actuator.recipes.schema import trainer_args_problem

    # rl/grpo-long-context-rlvr: runnable 2x 24 GB config, no dead distributed/curriculum blocks
    rl_path = fetch_catalog("rl/grpo-long-context-rlvr")
    rl_recipe = load_recipe(rl_path)
    assert rl_recipe.model == "Qwen/Qwen3.5-4B"
    assert rl_recipe.transform.kind == "grpo"
    assert rl_recipe.transform.dataset == "trl-lib/DeepMath-103K"
    assert rl_recipe.transform.reward == "verifier:multidoc"
    assert rl_recipe.distributed is None
    assert spec_problem(str(rl_recipe.transform.reward)) is None
    assert rl_recipe.trainer_settings.experts_in_4bit is None
    assert rl_recipe.trainer_settings.moe_chunk_size == 0
    assert rl_recipe.engine_args.get("fast_qsa") is True
    assert rl_recipe.trainer_args["loss_type"] == "dr_grpo"
    assert rl_recipe.trainer_args["epsilon"] == pytest.approx(0.2)
    assert rl_recipe.trainer_args["epsilon_high"] == pytest.approx(0.28)
    assert trainer_args_problem(
        rl_recipe, {f.name for f in fields(GRPOConfig)}, config="GRPOConfig"
    ) is None
    ctrl = rl_recipe.control_config()
    assert ctrl.adaptive_kl is not None
    assert ctrl.adaptive_kl.target == pytest.approx(0.02)
    assert not hasattr(ctrl, "curriculum")
    monkeypatch.setattr(trl_appliance, "_stored_4bit", lambda _r: False)
    assert vllm_weights_unavailable(rl_recipe) is None


def test_experts_in_4bit_vllm_refusal_memory_pricing_and_peft_exclude(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re
    from types import SimpleNamespace

    from actuator.adapters.trl import appliance as trl_appliance
    from actuator.adapters.trl.methods import (
        PARAMETRIZED,
        _merge_exclude_modules,
        vllm_weights_unavailable,
    )
    from actuator.recipes import hardware, memory

    # 1. experts_in_4bit: true + use_vllm: true is refused pre-download for colocate & async
    monkeypatch.setattr(trl_appliance, "_stored_4bit", lambda _r: False)
    for mode in ("colocate", "async"):
        r_vllm = parse_recipe(
            recipe(
                lora={},
                transform={"kind": "grpo", "dataset": "trl-lib/DeepMath-103K", "reward": "verifier:multidoc"},
                training={
                    "engine": "actuator",
                    "experts_in_4bit": True,
                    "use_vllm": True,
                    "vllm_mode": mode,
                },
            )
        )
        problem = vllm_weights_unavailable(r_vllm)
        assert problem is not None and "experts_in_4bit" in problem

    cuda_machine = hardware.Machine(kind="cuda", gpu_memory_gib=(96.0, 96.0))
    assert (
        hardware.vllm_fits(
            cuda_machine,
            {
                "model": "Qwen/Qwen3-30B-A3B",
                "training": {"experts_in_4bit": True, "use_vllm": True, "vllm_mode": "async"},
            },
        )
        is not None
    )

    # 2. Unsloth engine refuses experts_in_4bit: true and ple_cpu_offload: true
    with pytest.raises(RecipeValidationError, match="unsloth"):
        parse_recipe(recipe(lora={}, training={"engine": "unsloth", "experts_in_4bit": True}))
    with pytest.raises(RecipeValidationError, match="unsloth"):
        parse_recipe(recipe(lora={}, training={"engine": "unsloth", "ple_cpu_offload": True}))

    # 3. memory.estimate prices 4-bit MoE experts accurately on BF16 and QLoRA bases
    moe_cfg = {
        "vocab_size": 32000,
        "hidden_size": 2048,
        "num_hidden_layers": 24,
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "num_experts": 64,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 768,
        "torch_dtype": "bfloat16",
    }
    r_bf16 = parse_recipe(recipe(lora={}, training={"engine": "actuator"}))
    r_exp4 = parse_recipe(recipe(lora={}, training={"engine": "actuator", "experts_in_4bit": True}))
    r_nf4 = parse_recipe(recipe(quantization="nf4", lora={}, training={"engine": "actuator"}))
    r_nf4_noexp = parse_recipe(
        recipe(
            quantization="nf4",
            lora={},
            training={"engine": "actuator", "experts_in_4bit": False},
        )
    )
    e_bf16 = memory.estimate(moe_cfg, memory.settings_of(r_bf16))
    e_exp4 = memory.estimate(moe_cfg, memory.settings_of(r_exp4))
    e_nf4 = memory.estimate(moe_cfg, memory.settings_of(r_nf4))
    e_nf4_noexp = memory.estimate(moe_cfg, memory.settings_of(r_nf4_noexp))
    assert e_exp4.weights < e_bf16.weights * 0.5
    assert e_nf4.weights < e_exp4.weights < e_nf4_noexp.weights

    # 4. _merge_exclude_modules preserves user regex and suffix lists alongside PARAMETRIZED
    merged_list = _merge_exclude_modules(["lm_head", "embed_tokens"], PARAMETRIZED)
    assert re.fullmatch(merged_list, "lm_head")
    assert re.fullmatch(merged_list, "model.embed_tokens")
    assert re.fullmatch(merged_list, "model.layers.0.mlp.experts.parametrizations.gate_up_proj.original")
    assert not re.fullmatch(merged_list, "model.my_lm_head")
    assert not re.fullmatch(merged_list, "model.layers.0.self_attn.q_proj")

    merged_regex = _merge_exclude_modules(r".*\.router", PARAMETRIZED)
    assert re.fullmatch(merged_regex, "model.layers.0.mlp.router")
    assert re.fullmatch(merged_regex, "model.layers.0.mlp.experts.parametrizations.down_proj.original")
    assert not re.fullmatch(merged_regex, "model.layers.0.self_attn.v_proj")

    # 5. Mapping input to open_dbsa_config_from_recipe ignores non-top_p nulls
    from actuator.adapters.trl.fastpath import open_dbsa_config_from_recipe

    cfg_map = open_dbsa_config_from_recipe(
        SimpleNamespace(open_dbsa={"preset": "balanced", "block_n": None, "top_p": None})
    )
    assert cfg_map.block_n == 64 and cfg_map.top_p is None


def test_async_grpo_dr_grpo_dapo_and_live_adaptive_kl() -> None:
    torch = pytest.importorskip("torch")
    from collections import defaultdict
    from types import SimpleNamespace

    from actuator.adapters.trl.async_grpo import (
        AsyncAgenticGRPOTrainer,
        OffPolicyLossConfig,
        compute_off_policy_loss,
    )
    from actuator.control import ControlConfig, attach_control

    # 1. _default_async_config wires dr_grpo (no std scaling, asymmetric DAPO clip, max_completion_length)
    stub = SimpleNamespace(
        _rollout_environment=None,
        args=SimpleNamespace(
            vllm_server_base_url="http://127.0.0.1:8000",
            per_device_train_batch_size=1,
            steps_per_generation=4,
            chat_template_kwargs={"enable_thinking": True},
            vllm_max_model_length=32768,
            loss_type="dr_grpo",
            epsilon=0.2,
            epsilon_high=0.28,
            scale_rewards="group",
            vllm_importance_sampling_cap=8.0,
        ),
        accelerator=SimpleNamespace(num_processes=1),
        num_generations=4,
        max_completion_length=4096,
        temperature=1.0,
        top_p=1.0,
        top_k=None,
        min_p=0.0,
        repetition_penalty=1.0,
        beta=0.02,
    )
    cfg = AsyncAgenticGRPOTrainer._default_async_config(stub)
    assert cfg.scale_rewards == "none"
    assert cfg.off_policy_loss.loss_type == "dr_grpo"
    assert cfg.off_policy_loss.ratio_low == pytest.approx(0.8)
    assert cfg.off_policy_loss.ratio_high == pytest.approx(1.28)
    assert cfg.off_policy_loss.max_importance_ratio == pytest.approx(8.0)
    assert cfg.off_policy_loss.max_completion_length == 4096
    assert cfg.off_policy_loss.beta == pytest.approx(0.02)

    # 2. compute_off_policy_loss("dr_grpo") uses asymmetric clip + constant length denominator + KL
    t_lp = torch.tensor([[-1.0, -0.5, -0.2, -0.1]], requires_grad=True)
    i_lp = torch.tensor([[-1.0, -0.8, -0.2, -0.1]])  # ratio[1] = exp(0.3) ~= 1.35 > 1.28 -> clipped
    ref_lp = torch.tensor([[-1.2, -0.9, -0.4, -0.3]])
    adv = torch.tensor([1.0])
    mask = torch.tensor([[1, 1, 0, 0]])
    loss_dr, m_dr = compute_off_policy_loss(
        t_lp,
        i_lp,
        adv,
        mask,
        OffPolicyLossConfig(
            loss_type="dr_grpo",
            ratio_low=0.8,
            ratio_high=1.28,
            beta=0.05,
            max_completion_length=10,
        ),
        ref_logprobs=ref_lp,
    )
    assert m_dr["is_clipped"] == pytest.approx(0.5)
    assert m_dr["kl"] > 0.0
    loss_dr_0, _ = compute_off_policy_loss(
        t_lp,
        i_lp,
        adv,
        mask,
        OffPolicyLossConfig(
            loss_type="dr_grpo",
            ratio_low=0.8,
            ratio_high=1.28,
            beta=0.0,
            max_completion_length=10,
        ),
        ref_logprobs=ref_lp,
    )
    assert float(loss_dr.item()) > float(loss_dr_0.item())

    # 3. AdaptiveKLCallback reads "async/kl" and live self.beta takes effect inside _compute_loss
    trainer = AsyncAgenticGRPOTrainer.__new__(AsyncAgenticGRPOTrainer)
    trainer.async_config = cfg
    trainer.beta = 0.02
    trainer.model = SimpleNamespace(training=True)
    trainer.aux_loss_enabled = False
    trainer.aux_loss_coef = 0.0
    trainer.current_gradient_accumulation_steps = 1
    trainer.args = SimpleNamespace(steps_per_generation=1)
    trainer._metrics = {"train": defaultdict(list)}
    callbacks: list[object] = []
    trainer.add_callback = callbacks.append

    def _fake_logps(
        _model: object,
        _input_ids: torch.Tensor,
        _attention_mask: torch.Tensor,
        logits_to_keep: int,
        **_kw: object,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        return t_lp[:, :logits_to_keep], torch.full((1, logits_to_keep), 0.5), None

    trainer._get_per_token_logps_and_entropies = _fake_logps

    batch = {
        "prompt_ids": torch.tensor([[1, 2]]),
        "prompt_mask": torch.tensor([[1, 1]]),
        "completion_ids": torch.tensor([[3, 4, 0, 0]]),
        "completion_mask": mask,
        "sampling_per_token_logps": i_lp,
        "ref_per_token_logps": ref_lp,
        "advantages": adv,
    }
    loss_before = trainer._compute_loss(trainer.model, batch)
    assert trainer._metrics["train"]["async/kl"][-1] > 0.0

    # Attach AdaptiveKLCallback and feed high "async/kl" -> raises trainer.beta immediately
    ctrl_cfg = ControlConfig.from_dict(
        {
            "adaptive_kl": {
                "target": 0.02,
                "init_value": 0.02,
                "factor": 2.0,
                "min_value": 1e-4,
                "max_value": 0.5,
            }
        }
    )
    attach_control(trainer, ctrl_cfg)
    cb = callbacks[-1]
    cb.on_log(None, SimpleNamespace(global_step=1), None, logs={"async/kl": 0.2})
    assert trainer.beta == pytest.approx(0.04)
    assert trainer.async_config.off_policy_loss.beta == pytest.approx(0.04)

    # Even if only trainer.beta mutates directly, _compute_loss uses live self.beta
    trainer.beta = 0.25
    loss_after = trainer._compute_loss(trainer.model, batch)
    assert float(loss_after.item()) > float(loss_before.item())

    # 4. Collated batch WITH uniform token_weights=ones still uses Dr.GRPO constant denominator
    trainer.beta = 0.0
    trainer.async_config = AsyncAgenticGRPOTrainer._default_async_config(
        SimpleNamespace(**{**vars(stub), "max_completion_length": 10, "beta": 0.0})
    )
    batch_collated = {
        **batch,
        "token_weights": torch.ones_like(mask, dtype=torch.float32),
        "ref_per_token_logps": None,
    }
    loss_collated = trainer._compute_loss(trainer.model, batch_collated)
    # 2 active tokens out of max_completion_length=10 -> expected -(1.0*1.0 + 1.0*1.28) / 10 = -0.228
    assert float(loss_collated.item()) == pytest.approx(-0.228, abs=1e-4)


def test_fastpath_open_dbsa_and_chunked_moe_mlp_runtime() -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from torch import nn

    from actuator.adapters.trl import fastpath
    from actuator.adapters.trl.fastpath.moe import (
        ensure_ple_on_cpu,
        patch_chunked_moe_mlp,
        unpatch_chunked_moe_mlp,
    )

    # 1. moe_chunk_size and active fast_qsa make compile_layers stand aside cleanly
    r_chunk = parse_recipe(recipe(training={"engine": "actuator", "moe_chunk_size": 8192}))
    assert "moe_chunk_size" in (fastpath._why_not(r_chunk, "compile_layers") or "")

    r_plain = parse_recipe(recipe(training={"engine": "actuator"}))
    comp_rep = fastpath._install_part(
        "compile_layers",
        SimpleNamespace(model=nn.Linear(4, 4)),
        r_plain,
        {"fast_qsa": {"active": True, "modules": 4, "why_not": None}},
    )
    assert comp_rep["active"] is False and "fast_qsa" in (comp_rep["why_not"] or "")

    # 2. patch_chunked_moe_mlp handles tensor, non-contiguous 2D router logits, and 0-D aux loss
    class _ToyMoEBlock(nn.Module):
        def __init__(self, hidden: int = 16) -> None:
            super().__init__()
            self.gate = nn.Linear(hidden, 2, bias=False)
            self.experts = nn.Linear(hidden, hidden, bias=False)

        def forward(
            self, hidden_states: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            logits = self.gate(hidden_states)  # [B, S, 2]
            w = torch.softmax(logits, dim=-1)[..., :1]
            out = self.experts(hidden_states) * w
            # Non-contiguous 2D router tensor + 0-D scalar aux loss
            router_2d = logits.transpose(0, 1).transpose(0, 1).reshape(-1, 2)
            aux_loss = (logits**2).mean()
            return out, router_2d, aux_loss

    torch.manual_seed(0)
    block = _ToyMoEBlock(16)
    x_ref = torch.randn(2, 20, 16, requires_grad=True)
    y_ref, router_ref, aux_ref = block(x_ref)
    (y_ref.sum() + aux_ref).backward()
    grad_ref = x_ref.grad.detach().clone()
    w_grad_ref = block.experts.weight.grad.detach().clone()

    block.zero_grad()
    report = patch_chunked_moe_mlp(block, chunk_size=6)
    assert report == {"active": True, "modules": 1, "chunk_size": 6, "why_not": None}

    x_chk = x_ref.detach().clone().requires_grad_(True)
    y_chk, router_chk, aux_chk = block(x_chk)
    (y_chk.sum() + aux_chk).backward()
    assert torch.allclose(y_chk, y_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(router_chk, router_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(aux_chk, aux_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(x_chk.grad, grad_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(block.experts.weight.grad, w_grad_ref, atol=1e-6, rtol=1e-5)

    unpatched = unpatch_chunked_moe_mlp(block)
    assert unpatched == {"active": False, "restored": 1}
    assert "forward" not in block.__dict__

    # 3. ensure_ple_on_cpu handles nested PLE submodules & direct PLE buffers on ancestors
    class _NestedPLEModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ngram_embedding = nn.Sequential(nn.Embedding(16, 8))
            self.register_buffer("engram_embedding_idx", torch.arange(4))
            self.head = nn.Linear(8, 4)

    ple_model = _NestedPLEModel()
    offloaded = ensure_ple_on_cpu(ple_model)
    assert "ngram_embedding" in offloaded
    assert "engram_embedding_idx" in offloaded
    assert ple_model.ngram_embedding[0].weight.requires_grad is False
    assert ple_model.head.weight.requires_grad is True

    # Non-MoE model reports gracefully inactive
    plain = SimpleNamespace(named_modules=lambda: [("", nn.Linear(4, 4))])
    rep_plain = patch_chunked_moe_mlp(plain, chunk_size=8)
    assert rep_plain["active"] is False and rep_plain["modules"] == 0


def test_normalize_hub_dataset_handles_all_catalog_layouts() -> None:
    """_normalize_hub_dataset transforms Hub dataset layouts into TRL-compatible columns."""
    from datasets import Dataset

    from actuator.adapters.trl.appliance import _normalize_hub_dataset

    # 1. no_robots for SFT drops stray prompt column.
    no_robots = Dataset.from_list(
        [
            {
                "prompt": "Hi",
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                ],
                "category": "chat",
            }
        ]
    )
    sft_r = parse_recipe(recipe(), source="<sft>")
    norm_sft = _normalize_hub_dataset(sft_r, no_robots)
    assert "messages" in norm_sft.column_names and "prompt" not in norm_sft.column_names

    # 2. no_robots for GRPO drops stray messages column and keeps prompt.
    grpo_r = parse_recipe(
        recipe(
            transform={
                "kind": "grpo",
                "dataset": "HuggingFaceH4/no_robots",
                "reward": "env:format-follow",
            }
        ),
        source="<grpo>",
    )
    norm_grpo = _normalize_hub_dataset(grpo_r, no_robots)
    assert "prompt" in norm_grpo.column_names and "messages" not in norm_grpo.column_names

    # 3. Alpaca instruction/input/output converts to messages.
    alpaca = Dataset.from_list([{"instruction": "Add 2+2", "input": "", "output": "4"}])
    norm_alpaca = _normalize_hub_dataset(sft_r, alpaca)
    assert norm_alpaca.column_names == ["messages"]
    assert norm_alpaca[0]["messages"] == [
        {"role": "user", "content": "Add 2+2"},
        {"role": "assistant", "content": "4"},
    ]

    # 4. ShareGPT FineTome conversations converts human/gpt -> user/assistant messages.
    finetome = Dataset.from_list(
        [
            {
                "conversations": [
                    {"from": "human", "value": "Explain gravity"},
                    {"from": "gpt", "value": "Mass attracts mass."},
                ],
                "source": "demo",
            }
        ]
    )
    norm_ft = _normalize_hub_dataset(sft_r, finetome)
    assert "messages" in norm_ft.column_names and "conversations" not in norm_ft.column_names
    assert norm_ft[0]["messages"] == [
        {"role": "user", "content": "Explain gravity"},
        {"role": "assistant", "content": "Mass attracts mass."},
    ]

    # 5. Ultrafeedback / orpo-dpo-mix-40k drops redundant string prompt beside conversational chosen/rejected.
    dpo_r = parse_recipe(
        recipe(
            transform={
                "kind": "dpo",
                "dataset": "HuggingFaceH4/ultrafeedback_binarized/default/train_prefs",
            }
        ),
        source="<dpo>",
    )
    uf = Dataset.from_list(
        [
            {
                "prompt": "Hi",
                "chosen": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Good"},
                ],
                "rejected": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Bad"},
                ],
            }
        ]
    )
    norm_uf = _normalize_hub_dataset(dpo_r, uf)
    assert "prompt" not in norm_uf.column_names
    assert set(norm_uf.column_names) == {"chosen", "rejected"}


def test_all_12_notebooks_valid_json_ast_and_cli_flags() -> None:
    """Every notebook in notebooks/ is valid JSON + Python AST and every `actuator ...`
    CLI invocation parses cleanly through build_parser() + resolve_eval_flags()."""
    import ast
    import json

    from actuator.cli._main import build_parser, resolve_eval_flags

    parser = build_parser()
    nb_dir = ROOT / "notebooks"
    nbs = sorted(nb_dir.glob("*.ipynb"))
    assert len(nbs) == 12

    total_cmds = 0
    for nb_path in nbs:
        raw = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw)
        assert "cells" in nb and "nbformat" in nb

        for forbidden in (
            "verdict_samples.json",
            '"--goal", "dpo"',
            '"--goal", "grpo"',
            "HuggingFaceM4/ChartQA",
            "HuggingFaceM4/DocVQA",
            '"HuggingFaceH4/ultrafeedback_binarized"',
            '"openai/gsm8k"',
            'doc.get("gate")',
        ):
            assert forbidden not in raw, f"{nb_path.name} contains broken token {forbidden!r}"

        install_cell_idx: int | None = None
        first_torch_or_actuator_idx: int | None = None
        env_vars: dict[str, str] = {}
        loop_vars: dict[str, list[str]] = {}
        for cidx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            tree = ast.parse(src, filename=f"{nb_path.name}:cell_{cidx}")
            if install_cell_idx is None and "actuator-train" in src and "pip" in src:
                install_cell_idx = cidx
            if first_torch_or_actuator_idx is None:
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import) and any(
                        alias.name.split(".")[0] in ("torch", "actuator") for alias in node.names
                    ):
                        first_torch_or_actuator_idx = cidx
                        break
                    if (
                        isinstance(node, ast.ImportFrom)
                        and node.module
                        and node.module.split(".")[0] in ("torch", "actuator")
                    ):
                        first_torch_or_actuator_idx = cidx
                        break

            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                ):
                    tname = node.targets[0].id
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        env_vars[tname] = node.value.value
                    elif (
                        isinstance(node.value, ast.List)
                        and node.value.elts
                        and all(
                            isinstance(e, ast.Constant) and isinstance(e.value, str)
                            for e in node.value.elts
                        )
                    ):
                        loop_vars[tname] = [str(e.value) for e in node.value.elts]
                if (
                    isinstance(node, ast.For)
                    and isinstance(node.target, ast.Name)
                    and isinstance(node.iter, ast.Name)
                    and node.iter.id in loop_vars
                ):
                    env_vars[node.target.id] = loop_vars[node.iter.id][0]

            # Validate every list literal passed to run_cmd(...) or subprocess.run(...)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not node.args:
                    continue
                is_cmd_call = (
                    isinstance(node.func, ast.Name) and node.func.id == "run_cmd"
                ) or (
                    isinstance(node.func, ast.Attribute) and node.func.attr == "run"
                )
                if not is_cmd_call:
                    continue
                arg0 = node.args[0]
                if not isinstance(arg0, ast.List) or not arg0.elts:
                    continue
                first = arg0.elts[0]
                if not (isinstance(first, ast.Constant) and first.value == "actuator"):
                    continue
                argv: list[str] = []
                for elt in arg0.elts[1:]:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        argv.append(elt.value)
                    elif isinstance(elt, ast.Name) and elt.id in env_vars:
                        argv.append(env_vars[elt.id])
                    else:
                        argv.append("runs/placeholder")
                total_cmds += 1
                ns = parser.parse_args(argv)
                if argv and argv[0] in ("train", "run"):
                    resolve_eval_flags(ns)

        assert install_cell_idx is not None, f"{nb_path.name} is missing an install cell"
        if first_torch_or_actuator_idx is not None:
            assert install_cell_idx < first_torch_or_actuator_idx, (
                f"{nb_path.name} imports torch/actuator (cell {first_torch_or_actuator_idx}) "
                f"before install cell ({install_cell_idx})"
            )

    assert total_cmds >= 60


def test_refuse_unavailable_surfaces_gated_repo_instead_of_padding_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When AutoConfig.from_pretrained hits a gated/401 Hub error on a recipe with
    padding_free or use_liger_kernel, refuse_unavailable re-raises the Hub error cleanly
    (so plain_error formats it as a gated-repo refusal) instead of blaming padding_free."""
    import torch
    from huggingface_hub.errors import GatedRepoError
    from transformers import AutoConfig

    from actuator.adapters.trl.appliance import refuse_unavailable

    class _FakeResponse:
        status_code = 401
        request = None

        def __init__(self) -> None:
            self.headers: dict[str, str] = {}

    gated = GatedRepoError("401 Client Error: Gated repo", response=_FakeResponse())  # type: ignore[arg-type]

    def _raise_gated(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("You are trying to access a gated repo.") from gated

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(AutoConfig, "from_pretrained", staticmethod(_raise_gated))

    r = parse_recipe(
        recipe(
            model="meta-llama/Llama-3.2-3B-Instruct",
            lora={},
            training={"engine": "actuator", "padding_free": True, "device": "cuda", "dtype": "bfloat16"},
        ),
        source="<gated-padding-free>",
    )
    with pytest.raises(OSError) as exc_info:
        refuse_unavailable(r)
    assert isinstance(exc_info.value.__cause__, GatedRepoError)

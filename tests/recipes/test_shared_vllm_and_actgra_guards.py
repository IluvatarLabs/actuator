"""Zero-torch unit tests for shared-weight colocated vLLM LoRA and ActGRA compatibility guards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from actuator.errors import ActuatorRefusal
from actuator.recipes.compat import (
    CompatContext,
    check_recipe_compatibility,
    validate_recipe_compatibility,
)
from actuator.recipes.optimizers import (
    lora_shared_vllm_ineligible_reasons,
    resolve_effective_shared_lora_config,
    resolve_vllm_weight_sharing_auto,
    round_vllm_lora_rank,
    unsupported_shared_vllm_model_args,
)

_DENSE_CONFIG: dict[str, Any] = {
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": 2048,
    "num_hidden_layers": 24,
}


def _write_adapter_config(path: Path, cfg: dict[str, Any]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _grpo_doc(**overrides: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "lora": {"r": 16, "alpha": 32},
        "training": {
            "use_vllm": True,
            "vllm_mode": "colocate",
            "vllm_weight_sharing": "shared",
            "dtype": "bfloat16",
            "engine": "actuator",
        },
        "transform": {"kind": "grpo", "dataset": "train.jsonl"},
        "budget": {"steps": 10},
    }
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(doc.get(key), dict):
            doc[key] = {**doc[key], **val}
        else:
            doc[key] = val
    return doc


def _has_shared_incompat(doc: dict[str, Any]) -> tuple[bool, bool]:
    """Check both validate_recipe_compatibility() and check_recipe_compatibility()."""
    rep_a = validate_recipe_compatibility(doc, model_traits={"model_type": "qwen2"})
    a_hit = any(
        f.code == "vllm_weight_sharing_shared_incompatible" and f.state == "incompatible"
        for f in rep_a.findings
    )

    rep_b = check_recipe_compatibility(
        doc,
        context=CompatContext(model_traits={"model_type": "qwen2"}, num_processes=1),
    )
    b_hit = any(
        f.rule_id == "vllm_weight_sharing_shared_incompatible" and f.blocks_run
        for f in rep_b.findings
    )
    return a_hit, b_hit


def test_round_vllm_lora_rank_boundaries() -> None:
    assert round_vllm_lora_rank(1) == 1
    assert round_vllm_lora_rank(4) == 8
    assert round_vllm_lora_rank(16) == 16
    assert round_vllm_lora_rank(24) == 32
    assert round_vllm_lora_rank(512) == 512
    with pytest.raises(ValueError):
        round_vllm_lora_rank(0)
    with pytest.raises(ValueError):
        round_vllm_lora_rank(513)


def test_lora_shared_vllm_eligible_basic() -> None:
    doc = _grpo_doc()
    assert resolve_vllm_weight_sharing_auto(_DENSE_CONFIG, doc) == "shared"
    assert _has_shared_incompat(doc) == (False, False)


@pytest.mark.parametrize(
    "lora_args",
    [
        {"use_dora": True},
        {"modules_to_save": ["lm_head"]},
        {"bias": "lora_only"},
        {"rank_pattern": {"q_proj": 32}},
        {"alpha_pattern": {"q_proj": 64}},
        {"fan_in_fan_out": True},
        {"target_parameters": ["experts.gate_up_proj"]},
        {"layer_replication": [[0, 2], [1, 3]]},
        {"init_lora_weights": "pissa"},
        {"velora_config": {}},
        {"velora_config": {"enabled": True}},
        {"use_alora": True},
    ],
)
def test_lora_args_ineligible_caught_in_optimizers_and_both_compat_validators(
    lora_args: dict[str, Any],
) -> None:
    doc = _grpo_doc(lora_args=lora_args)
    assert resolve_vllm_weight_sharing_auto(_DENSE_CONFIG, doc) == "sleep"
    assert _has_shared_incompat(doc) == (True, True)


def test_default_peft_inactive_fields_stay_eligible() -> None:
    """PEFT 0.22 LoraConfig defaults megatron_core='megatron.core' and loftq_config={}."""
    doc = _grpo_doc(
        lora_args={
            "megatron_core": "megatron.core",
            "megatron_config": None,
            "loftq_config": {},
        }
    )
    assert resolve_vllm_weight_sharing_auto(_DENSE_CONFIG, doc) == "shared"
    assert _has_shared_incompat(doc) == (False, False)


def test_lora_bias_refused_in_shared_sleep_and_auto() -> None:
    doc = _grpo_doc(lora_args={"lora_bias": True})
    assert resolve_vllm_weight_sharing_auto(_DENSE_CONFIG, doc) == "none"
    assert _has_shared_incompat(doc) == (True, True)

    for sharing_mode in ("sleep", "auto", "none"):
        doc_mode = _grpo_doc(
            training={"vllm_weight_sharing": sharing_mode},
            lora_args={"lora_bias": True},
        )
        rep_a = validate_recipe_compatibility(doc_mode, model_traits={"model_type": "qwen2"})
        rep_b = check_recipe_compatibility(
            doc_mode,
            context=CompatContext(model_traits={"model_type": "qwen2"}, num_processes=1),
        )
        assert any(f.code == "colocated_vllm_config_incompatible" for f in rep_a.findings)
        assert any(
            f.rule_id == "colocated_vllm_config_incompatible" and f.blocks_run
            for f in rep_b.findings
        )


def test_init_adapter_path_local_config_validation(tmp_path: Path) -> None:
    good_dir = _write_adapter_config(
        tmp_path / "good_adapter",
        {
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
            "r": 32,
            "lora_alpha": 64,
            "target_modules": ["q_proj", "v_proj"],
            "bias": "none",
        },
    )
    doc_good = _grpo_doc(transform={"init_adapter_path": str(good_dir)})
    cfg_good, reasons_good = resolve_effective_shared_lora_config(
        doc_good["lora"], init_adapter_path=str(good_dir)
    )
    assert reasons_good == []
    assert cfg_good is not None and cfg_good["r"] == 32
    assert resolve_vllm_weight_sharing_auto(_DENSE_CONFIG, doc_good) == "shared"
    assert _has_shared_incompat(doc_good) == (False, False)

    bad_pattern_dir = _write_adapter_config(
        tmp_path / "alpha_pattern_adapter",
        {
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
            "r": 16,
            "lora_alpha": 16,
            "alpha_pattern": {"q_proj": 32},
            "bias": "none",
        },
    )
    doc_bad = _grpo_doc(transform={"init_adapter_path": str(bad_pattern_dir)})
    assert resolve_vllm_weight_sharing_auto(_DENSE_CONFIG, doc_bad) == "sleep"
    assert _has_shared_incompat(doc_bad) == (True, True)

    missing_doc = _grpo_doc(transform={"init_adapter_path": str(tmp_path / "missing")})
    assert resolve_vllm_weight_sharing_auto(_DENSE_CONFIG, missing_doc) == "sleep"
    assert _has_shared_incompat(missing_doc) == (True, True)


def test_uni_mopd_composed_rank_resolution_and_limit(tmp_path: Path) -> None:
    a1 = _write_adapter_config(
        tmp_path / "a1",
        {
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
            "r": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj"],
        },
    )
    a2 = _write_adapter_config(
        tmp_path / "a2",
        {
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
            "r": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj"],
        },
    )
    cfg_cat, reasons_cat = resolve_effective_shared_lora_config(
        {"r": 16},
        uni_mopd_adapters=(str(a1), str(a2)),
        uni_mopd_merge_method="cat",
    )
    assert reasons_cat == []
    assert cfg_cat is not None and cfg_cat["r"] == 32

    doc_cat = _grpo_doc(
        training={"distill_on_policy": True},
        transform={
            "kind": "distill",
            "dataset": "train.jsonl",
            "teacher_model": "Qwen/Qwen2.5-14B-Instruct",
            "uni_mopd_init_adapters": (str(a1), str(a2)),
            "uni_mopd_merge_method": "cat",
        },
    )
    assert resolve_vllm_weight_sharing_auto(_DENSE_CONFIG, doc_cat) == "shared"
    assert _has_shared_incompat(doc_cat) == (False, False)

    big1 = _write_adapter_config(
        tmp_path / "big1",
        {
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
            "r": 320,
            "lora_alpha": 320,
            "target_modules": ["q_proj"],
        },
    )
    big2 = _write_adapter_config(
        tmp_path / "big2",
        {
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
            "r": 320,
            "lora_alpha": 320,
            "target_modules": ["q_proj"],
        },
    )
    doc_over = _grpo_doc(
        training={"distill_on_policy": True},
        transform={
            "kind": "distill",
            "dataset": "train.jsonl",
            "teacher_model": "Qwen/Qwen2.5-14B-Instruct",
            "uni_mopd_init_adapters": (str(big1), str(big2)),
            "uni_mopd_merge_method": "cat",
        },
    )
    assert resolve_vllm_weight_sharing_auto(_DENSE_CONFIG, doc_over) == "sleep"
    assert _has_shared_incompat(doc_over) == (True, True)

    pat1 = _write_adapter_config(
        tmp_path / "pat1",
        {
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
            "r": 16,
            "lora_alpha": 16,
            "rank_pattern": {"q_proj": 320},
            "target_modules": ["q_proj", "v_proj"],
        },
    )
    pat2 = _write_adapter_config(
        tmp_path / "pat2",
        {
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
            "r": 16,
            "lora_alpha": 16,
            "rank_pattern": {"v_proj": 320},
            "target_modules": ["q_proj", "v_proj"],
        },
    )
    cfg_pat, reasons_pat = resolve_effective_shared_lora_config(
        {"r": 16},
        uni_mopd_adapters=(str(pat1), str(pat2)),
        uni_mopd_merge_method="cat",
    )
    assert reasons_pat == []
    assert cfg_pat is not None and cfg_pat["r"] == 336

    pat_overlap = _write_adapter_config(
        tmp_path / "pat_overlap",
        {
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
            "r": 16,
            "lora_alpha": 16,
            "rank_pattern": {"self_attn.q_proj": 320},
            "target_modules": ["q_proj", "v_proj"],
        },
    )
    cfg_ov, reasons_ov = resolve_effective_shared_lora_config(
        {"r": 16},
        uni_mopd_adapters=(str(pat1), str(pat_overlap)),
        uni_mopd_merge_method="cat",
    )
    assert cfg_ov is not None and cfg_ov["r"] == 640
    assert reasons_ov

    pat_narrow_low = _write_adapter_config(
        tmp_path / "pat_narrow_low",
        {
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
            "r": 256,
            "lora_alpha": 256,
            "rank_pattern": {"layers.0.self_attn.q_proj": 8},
            "target_modules": ["q_proj", "v_proj"],
        },
    )
    cfg_nl, reasons_nl = resolve_effective_shared_lora_config(
        {"r": 16},
        uni_mopd_adapters=(str(pat1), str(pat_narrow_low)),
        uni_mopd_merge_method="cat",
    )
    assert cfg_nl is not None and cfg_nl["r"] == 576
    assert reasons_nl


def test_model_args_overrides_refused_in_shared_sleep_and_auto() -> None:
    assert unsupported_shared_vllm_model_args({"trust_remote_code": True}) == []
    assert unsupported_shared_vllm_model_args({"attn_implementation": "sdpa"}) == []
    assert unsupported_shared_vllm_model_args(
        {"trust_remote_code": True, "rope_scaling": {"type": "yarn", "factor": 2.0}}
    ) == ["rope_scaling"]

    doc_ok = _grpo_doc(model_args={"trust_remote_code": True, "attn_implementation": "sdpa"})
    assert resolve_vllm_weight_sharing_auto(_DENSE_CONFIG, doc_ok) == "shared"
    assert _has_shared_incompat(doc_ok) == (False, False)

    doc_rope = _grpo_doc(model_args={"rope_scaling": {"type": "yarn", "factor": 2.0}})
    assert resolve_vllm_weight_sharing_auto(_DENSE_CONFIG, doc_rope) == "none"
    assert _has_shared_incompat(doc_rope) == (True, True)

    for sharing_mode in ("sleep", "auto", "none"):
        doc_rope_mode = _grpo_doc(
            training={"vllm_weight_sharing": sharing_mode},
            model_args={"rms_norm_eps": 0.01},
        )
        rep_a = validate_recipe_compatibility(doc_rope_mode, model_traits={"model_type": "qwen2"})
        rep_b = check_recipe_compatibility(
            doc_rope_mode,
            context=CompatContext(model_traits={"model_type": "qwen2"}, num_processes=1),
        )
        assert any(f.code == "colocated_vllm_config_incompatible" for f in rep_a.findings)
        assert any(
            f.rule_id == "colocated_vllm_config_incompatible" and f.blocks_run
            for f in rep_b.findings
        )


def test_actgra_ddp_allowed_and_fsdp2_refused() -> None:
    ddp_doc: dict[str, Any] = {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "training": {
            "optim": "actgra",
            "dtype": "bfloat16",
            "engine": "actuator",
            "gpus": 2,
        },
        "transform": {"kind": "sft", "dataset": "train.jsonl"},
        "budget": {"steps": 10},
    }
    rep_ddp = check_recipe_compatibility(
        ddp_doc,
        context=CompatContext(
            model_traits={"model_type": "qwen2"},
            num_processes=2,
            fsdp_enabled=False,
        ),
    )
    assert not any(
        f.rule_id == "custom_optim_distributed_or_offload_incompatible" for f in rep_ddp.findings
    )

    rep_fsdp = check_recipe_compatibility(
        ddp_doc,
        context=CompatContext(
            model_traits={"model_type": "qwen2"},
            num_processes=2,
            fsdp_enabled=True,
        ),
    )
    assert any(
        f.rule_id == "custom_optim_distributed_or_offload_incompatible" and f.blocks_run
        for f in rep_fsdp.findings
    )


def test_vllm_shared_normalize_lora_uses_unified_validator() -> None:
    from actuator.adapters.trl.vllm_shared import _normalize_shared_lora_config

    norm = _normalize_shared_lora_config({"r": 16, "lora_alpha": 32, "target_modules": ["q_proj"]})
    assert norm is not None
    assert norm["max_lora_rank"] == 16
    assert lora_shared_vllm_ineligible_reasons({"r": 16, "lora_bias": True})
    with pytest.raises(ActuatorRefusal):
        _normalize_shared_lora_config({"r": 16, "lora_bias": True})
    with pytest.raises(ActuatorRefusal):
        _normalize_shared_lora_config({"r": 16, "alpha_pattern": {"q_proj": 32}})


def test_memory_settings_skips_ref_model_for_full_weight_dpo_precompute() -> None:
    from actuator.recipes import memory
    from actuator.recipes.schema import ApplianceRecipe

    dpo_pre = ApplianceRecipe.model_validate(
        {
            "run": {"id": "dpo-pre"},
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "transform": {"kind": "dpo", "dataset": "train.jsonl"},
            "budget": {"steps": 10},
            "training": {"optim": "actgra"},
            "trainer_args": {"precompute_ref_log_probs": True},
        }
    )
    dpo_live = ApplianceRecipe.model_validate(
        {
            "run": {"id": "dpo-live"},
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "transform": {"kind": "dpo", "dataset": "train.jsonl"},
            "budget": {"steps": 10},
            "training": {"optim": "actgra"},
        }
    )
    assert memory.settings_of(dpo_pre, device="cuda", read_hub=False).reference is False
    assert memory.settings_of(dpo_live, device="cuda", read_hub=False).reference is True

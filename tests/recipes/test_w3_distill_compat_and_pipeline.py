"""Zero-torch tests for on-policy distillation (SDFT, SDPO, MOPD), TRSD, SKALD, Uni-MOPD,
Company Brain skill-card handoff, multi-server MOPD launcher, memory/hardware gating,
and 84-recipe catalog parity.
"""

from __future__ import annotations

import contextlib
import http.server
import json
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

from actuator.cli import launch
from actuator.errors import ActuatorRefusal
from actuator.recipes import hardware, memory, pipeline, sequence
from actuator.recipes.compat import (
    CompatContext,
    check_compatibility,
    check_recipe_compatibility,
)
from actuator.recipes.hardware import Machine
from actuator.recipes.schema import (
    RecipeValidationError,
    load_recipe_or_pipeline,
    parse_recipe,
    training_defaults,
)
from actuator.recipes.stages import (
    ALLOWED_STEP_CONFIG_KEYS,
    EXECUTABLE_BLOCK_KINDS,
    TRAINING_RECIPE_KINDS,
    UNSHIPPED_BLOCK_KINDS,
    PipelineRecipe,
    StepSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_ROOT = REPO_ROOT / "recipes" / "catalog"


def _incompat_codes(report: Any) -> set[str]:
    return {f.code for f in report.incompatible}


def _degraded_codes(report: Any) -> set[str]:
    return {f.code for f in report.degraded}


def _recipe_incompat_rules(report: Any) -> set[str]:
    return {f.rule_id for f in report.incompatible}


def _recipe_degraded_rules(report: Any) -> set[str]:
    return {f.rule_id for f in report.degraded}


def _base_recipe(**overrides: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "run": {"id": "test-run", "seed": 42},
        "model": "Qwen/Qwen3-4B",
        "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
        "transform": {"kind": "sft", "dataset": "data.jsonl"},
        "budget": {"steps": 10},
        "report": "runs/test-run/",
    }
    doc.update(overrides)
    return doc


def _write_mock_adapter(
    path: Path,
    *,
    base_model: str = "Qwen/Qwen3-4B",
    r: int = 16,
    lora_alpha: float = 16.0,
    acl_scope: str = "org",
    use_dora: bool = False,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "base_model_name_or_path": base_model,
        "r": r,
        "lora_alpha": lora_alpha,
        "target_modules": ["q_proj", "v_proj"],
        "use_dora": use_dora,
        "acl_scope": acl_scope,
    }
    (path / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Zero-torch import & stage registry promotion
# ---------------------------------------------------------------------------


def test_zero_torch_and_stage_promotion() -> None:
    import subprocess

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, actuator, actuator.recipes.compat, "
                "actuator.recipes._harness_compat, actuator.recipes.hardware; "
                "assert 'torch' not in sys.modules"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    for kind in ("sdft", "sdpo", "mopd"):
        assert kind not in UNSHIPPED_BLOCK_KINDS
        assert kind in EXECUTABLE_BLOCK_KINDS
        assert kind in TRAINING_RECIPE_KINDS
    assert EXECUTABLE_BLOCK_KINDS.isdisjoint(UNSHIPPED_BLOCK_KINDS)
    assert "distill_on_policy" not in ALLOWED_STEP_CONFIG_KEYS["sdpo"]
    assert "distill_on_policy" not in ALLOWED_STEP_CONFIG_KEYS["mopd"]
    assert "skill_cards_dir" in ALLOWED_STEP_CONFIG_KEYS["sdft"]
    assert "skald_skill_cards_dir" in ALLOWED_STEP_CONFIG_KEYS["sdft"]
    assert "use_teacher_server" in ALLOWED_STEP_CONFIG_KEYS["sdpo"]
    assert "teacher_server_urls" in ALLOWED_STEP_CONFIG_KEYS["mopd"]


# ---------------------------------------------------------------------------
# 2. Schema defaults, validators, and async MOPD isolation
# ---------------------------------------------------------------------------


def test_schema_defaults_and_validators() -> None:
    sdpo_defs = training_defaults("sdpo", lora=True)
    assert sdpo_defs["training.learning_rate"][0] == pytest.approx(5e-6)
    assert sdpo_defs["training.max_length"][0] == 1024
    assert sdpo_defs["trainer_args.num_generations"][0] == 4

    mopd_defs = training_defaults("mopd", lora=True)
    assert mopd_defs["training.learning_rate"][0] == pytest.approx(1e-6)
    assert mopd_defs["training.max_length"][0] == 1024
    assert mopd_defs["training.use_vllm"][0] is True
    assert mopd_defs["training.vllm_mode"][0] == "async"

    # MOPD parses cleanly and does NOT get GRPO's vllm_importance_sampling_mode injected.
    mopd_recipe = parse_recipe(
        _base_recipe(
            transform={
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_models": {"math": "Qwen/Qwen3-8B"},
                "temperature": 1.0,
            }
        )
    )
    assert mopd_recipe.trainer_settings.use_vllm is True
    assert mopd_recipe.trainer_settings.vllm_mode == "async"
    assert "vllm_importance_sampling_mode" not in mopd_recipe.trainer_args

    # bind_original_sources binds teacher:<tid> entries cleanly.
    bound = mopd_recipe.bind_original_sources(
        {
            "model": {
                "declared": "Qwen/Qwen3-4B",
                "effective": "Qwen/Qwen3-4B@rev1",
                "identity": "rev1",
                "kind": "hub",
            },
            "tokenizer": {
                "declared": "Qwen/Qwen3-4B",
                "effective": "Qwen/Qwen3-4B@rev1",
                "identity": "rev1",
                "kind": "hub",
            },
            "teacher:math": {
                "declared": "Qwen/Qwen3-8B",
                "effective": "Qwen/Qwen3-8B@rev2",
                "identity": "rev2",
                "kind": "hub",
            },
        }
    )
    assert bound.transform.teacher_models == {"math": "Qwen/Qwen3-8B@rev2"}

    # Off-policy distill refuses teacher_models.
    with pytest.raises(RecipeValidationError, match="teacher_models"):
        parse_recipe(
            _base_recipe(
                transform={
                    "kind": "distill",
                    "dataset": "data.jsonl",
                    "teacher_models": {"a": "Qwen/Qwen3-8B"},
                    "temperature": 2.0,
                },
                training={"distill_on_policy": False},
            )
        )

    # Invalid URL scheme in teacher_server_urls is rejected.
    with pytest.raises(RecipeValidationError, match="http://"):
        parse_recipe(
            _base_recipe(
                transform={
                    "kind": "mopd",
                    "dataset": "data.jsonl",
                    "teacher_server_urls": {"default": "ftp://127.0.0.1:8010"},
                }
            )
        )

    # SDPO refuses transform.harness and training.beta in schema.
    with pytest.raises(RecipeValidationError, match="harness"):
        parse_recipe(
            _base_recipe(
                transform={
                    "kind": "sdpo",
                    "environment": "env:math-verify",
                    "harness": "pi",
                }
            )
        )
    with pytest.raises(RecipeValidationError, match="beta"):
        parse_recipe(
            _base_recipe(
                transform={"kind": "sdpo", "environment": "env:math-verify"},
                training={"beta": 0.1},
            )
        )


# ---------------------------------------------------------------------------
# 3. All 12 pre-load compatibility rules (compat.py + _harness_compat.py)
# ---------------------------------------------------------------------------


def test_mopd_hardware_runtime_and_beta_advisory(monkeypatch: pytest.MonkeyPatch) -> None:
    mopd_recipe = parse_recipe(
        _base_recipe(
            transform={
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_models": {"default": "Qwen/Qwen3-8B"},
                "temperature": 1.0,
            },
            training={"use_vllm": True, "vllm_mode": "async", "beta": 1.0},
            trainer_args={"teacher_top_k": 8, "max_staleness": 4},
        )
    )
    mac_hw = Machine("mps", (64.0,))
    cpu_hw = Machine("cpu", ())
    one_gpu_hw = Machine("cuda", (24.0,), ("0",), (24.0,))
    two_gpu_hw = Machine("cuda", (24.0, 24.0), ("0", "1"), (24.0, 24.0))

    for bad_hw in (mac_hw, cpu_hw, one_gpu_hw):
        rep_single = check_recipe_compatibility(mopd_recipe, context=CompatContext(hardware=bad_hw))
        assert "mopd_requires_two_cuda_gpus" in _recipe_incompat_rules(rep_single)
        rep_pipe = check_compatibility(mopd_recipe, hardware=bad_hw)
        assert "multi_gpu_distill_requires_two_gpus" in _incompat_codes(rep_pipe)
        monkeypatch.setattr(hardware, "detect", lambda _hw=bad_hw: _hw)
        assert hardware.recipe_hardware_requirement(mopd_recipe) is not None
        assert hardware.hardware_recipe_refusal(mopd_recipe) is not None

    monkeypatch.setattr(hardware, "detect", lambda: two_gpu_hw)
    assert hardware.recipe_hardware_requirement(mopd_recipe) is None
    assert hardware.hardware_recipe_refusal(mopd_recipe) is None

    rep_2gpu = check_recipe_compatibility(mopd_recipe, context=CompatContext(hardware=two_gpu_hw))
    assert not rep_2gpu.incompatible
    assert "mopd_beta_support_advisory" in _recipe_degraded_rules(rep_2gpu)

    rep_2gpu_pipe = check_compatibility(mopd_recipe, hardware=two_gpu_hw)
    assert rep_2gpu_pipe.ok
    assert "mopd_beta_support_advisory" in _degraded_codes(rep_2gpu_pipe)

    # MOPD runtime requirements: max_staleness < 0 and use_liger_kernel: true refused.
    bad_mopd = parse_recipe(
        _base_recipe(
            transform={
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_models": {"default": "Qwen/Qwen3-8B"},
            },
            trainer_args={"max_staleness": -1, "use_liger_kernel": True},
        )
    )
    rep_rt = check_recipe_compatibility(bad_mopd, context=CompatContext(hardware=two_gpu_hw))
    assert "mopd_runtime_requirements" in _recipe_incompat_rules(rep_rt)
    rep_rt_pipe = check_compatibility(bad_mopd, hardware=two_gpu_hw)
    assert "mopd_runtime_requirements" in _incompat_codes(rep_rt_pipe)


def test_sdpo_preload_rules() -> None:
    # 1. SDPO without reward / env / feedback / SKALD -> refused.
    bare_sdpo = parse_recipe(
        _base_recipe(transform={"kind": "sdpo", "dataset": "data.jsonl"})
    )
    assert "sdpo_requires_reward_or_feedback" in _recipe_incompat_rules(
        check_recipe_compatibility(bare_sdpo)
    )
    assert "sdpo_requires_reward_or_feedback" in _incompat_codes(check_compatibility(bare_sdpo))

    # Valid with include_environment_feedback=True.
    fb_sdpo = parse_recipe(
        _base_recipe(
            transform={"kind": "sdpo", "dataset": "data.jsonl"},
            trainer_args={"include_environment_feedback": True},
        )
    )
    assert not check_recipe_compatibility(fb_sdpo).incompatible
    assert check_compatibility(fb_sdpo).ok

    # 2. SDPO + external harness in pipeline -> refused.
    sdpo_harness_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(StepSpec(id="s1", kind="sdpo", config={"harness": "pi", "reward": "env:math-verify"}),),
    )
    assert "sdpo_external_harness_not_supported" in _incompat_codes(
        check_compatibility(sdpo_harness_pipe)
    )

    # 3. SDPO EMA + modules_to_save / use_dora -> refused.
    for extra in ({"modules_to_save": ["lm_head"]}, {"use_dora": True}):
        ema_bad = parse_recipe(
            _base_recipe(
                transform={"kind": "sdpo", "environment": "env:math-verify", "teacher_model_kind": "ema"},
                lora_args=extra,
            )
        )
        assert "sdpo_ema_needs_plain_lora" in _recipe_incompat_rules(
            check_recipe_compatibility(ema_bad)
        )
        assert "sdpo_ema_needs_plain_lora" in _incompat_codes(check_compatibility(ema_bad))

    # 4. SDPO use_teacher_server invalid combos -> refused; valid combo -> passes.
    ts_bad = parse_recipe(
        _base_recipe(
            transform={"kind": "sdpo", "environment": "env:math-verify", "teacher_model_kind": "ema"},
            training={"use_vllm": True, "vllm_mode": "colocate"},
            trainer_args={
                "use_teacher_server": True,
                "distillation_weight": 0.5,
                "distillation_mode": "full_logits",
            },
        )
    )
    assert "sdpo_teacher_server_constraints" in _recipe_incompat_rules(
        check_recipe_compatibility(ts_bad)
    )
    assert "sdpo_teacher_server_constraints" in _incompat_codes(check_compatibility(ts_bad))

    ts_good = parse_recipe(
        _base_recipe(
            transform={"kind": "sdpo", "environment": "env:math-verify", "teacher_model_kind": "live"},
            training={"use_vllm": True, "vllm_mode": "server"},
            trainer_args={
                "use_teacher_server": True,
                "distillation_weight": 1.0,
                "distillation_mode": "topk_logits",
                "distillation_topk": 100,
            },
        )
    )
    assert not check_recipe_compatibility(ts_good).incompatible
    assert check_compatibility(ts_good).ok


def test_trsd_skald_unimopd_and_multiteacher_rules(tmp_path: Path) -> None:
    # TRSD on SFT and off-policy distill -> refused.
    sft_trsd = parse_recipe(
        _base_recipe(
            transform={"kind": "sft", "dataset": "data.jsonl", "trsd_trust_region": True}
        )
    )
    assert "trsd_requires_on_policy_distill" in _recipe_incompat_rules(
        check_recipe_compatibility(sft_trsd)
    )
    assert "trsd_requires_on_policy_distill" in _incompat_codes(check_compatibility(sft_trsd))

    off_distill_trsd = parse_recipe(
        _base_recipe(
            transform={
                "kind": "distill",
                "dataset": "data.jsonl",
                "teacher_model": "Qwen/Qwen3-8B",
                "temperature": 2.0,
                "trsd_trust_region": True,
            },
            training={"distill_on_policy": False},
        )
    )
    assert "trsd_requires_on_policy_distill" in _recipe_incompat_rules(
        check_recipe_compatibility(off_distill_trsd)
    )

    # TRSD Hellinger on SDPO (default sampled_token) -> refused; topk_logits -> allowed.
    sdpo_hellinger_bad = parse_recipe(
        _base_recipe(
            transform={
                "kind": "sdpo",
                "environment": "env:math-verify",
                "trsd_trust_region": True,
                "trsd_divergence": "hellinger",
            }
        )
    )
    assert "trsd_requires_on_policy_distill" in _recipe_incompat_rules(
        check_recipe_compatibility(sdpo_hellinger_bad)
    )
    assert "trsd_requires_on_policy_distill" in _incompat_codes(
        check_compatibility(sdpo_hellinger_bad)
    )

    sdpo_hellinger_ok = parse_recipe(
        _base_recipe(
            transform={
                "kind": "sdpo",
                "environment": "env:math-verify",
                "trsd_trust_region": True,
                "trsd_divergence": "hellinger",
            },
            trainer_args={"distillation_mode": "topk_logits", "distillation_topk": 100},
        )
    )
    assert not check_recipe_compatibility(sdpo_hellinger_ok).incompatible
    assert check_compatibility(sdpo_hellinger_ok).ok

    # SKALD on non-sdft/sdpo -> refused; advantage_gate on self_distill -> refused.
    sft_skald = parse_recipe(
        _base_recipe(
            transform={
                "kind": "sft",
                "dataset": "data.jsonl",
                "skald_enabled": True,
                "skald_skill_cards_dir": "cards/",
            }
        )
    )
    assert "skald_requires_self_distill_or_sdpo" in _recipe_incompat_rules(
        check_recipe_compatibility(sft_skald)
    )
    assert "skald_requires_self_distill_or_sdpo" in _incompat_codes(check_compatibility(sft_skald))

    sdft_adv = parse_recipe(
        _base_recipe(
            transform={
                "kind": "self_distill",
                "dataset": "data.jsonl",
                "skald_enabled": True,
                "skald_advantage_gate": True,
            }
        )
    )
    assert "skald_requires_self_distill_or_sdpo" in _recipe_incompat_rules(
        check_recipe_compatibility(sdft_adv)
    )

    # Uni-MOPD: <2 adapters, wrong kind, base mismatch, ACL widening on disk -> refused.
    uni_one = parse_recipe(
        _base_recipe(
            transform={
                "kind": "distill",
                "dataset": "data.jsonl",
                "teacher_model": "Qwen/Qwen3-8B",
                "temperature": 1.0,
                "uni_mopd_init_adapters": ("adapters/only_one",),
            },
            training={"distill_on_policy": True},
        )
    )
    assert "uni_mopd_adapter_compat" in _recipe_incompat_rules(check_recipe_compatibility(uni_one))
    assert "uni_mopd_adapter_compat" in _incompat_codes(check_compatibility(uni_one))

    a_good = _write_mock_adapter(tmp_path / "a_good", base_model="Qwen/Qwen3-4B", acl_scope="org")
    b_good = _write_mock_adapter(tmp_path / "b_good", base_model="Qwen/Qwen3-4B", acl_scope="org")
    b_wrong_base = _write_mock_adapter(
        tmp_path / "b_wrong_base", base_model="meta-llama/Llama-3.1-8B", acl_scope="org"
    )
    b_restricted = _write_mock_adapter(
        tmp_path / "b_restricted", base_model="Qwen/Qwen3-4B", acl_scope="tenant:secret"
    )

    uni_ok = parse_recipe(
        _base_recipe(
            transform={
                "kind": "distill",
                "dataset": "data.jsonl",
                "teacher_models": {"a": "Qwen/Qwen3-8B"},
                "temperature": 1.0,
                "uni_mopd_init_adapters": (str(a_good), str(b_good)),
                "uni_mopd_merge_method": "svd",
            },
            training={"distill_on_policy": True},
        )
    )
    assert not check_recipe_compatibility(uni_ok).incompatible
    assert check_compatibility(uni_ok).ok

    uni_mismatch = parse_recipe(
        _base_recipe(
            transform={
                "kind": "distill",
                "dataset": "data.jsonl",
                "teacher_models": {"a": "Qwen/Qwen3-8B"},
                "temperature": 1.0,
                "uni_mopd_init_adapters": (str(a_good), str(b_wrong_base)),
            },
            training={"distill_on_policy": True},
        )
    )
    assert "uni_mopd_adapter_compat" in _recipe_incompat_rules(
        check_recipe_compatibility(uni_mismatch)
    )

    uni_acl_widen = parse_recipe(
        _base_recipe(
            transform={
                "kind": "distill",
                "dataset": "data.jsonl",
                "teacher_models": {"a": "Qwen/Qwen3-8B"},
                "temperature": 1.0,
                "acl_scope": "org",
                "uni_mopd_init_adapters": (str(a_good), str(b_restricted)),
            },
            training={"distill_on_policy": True},
        )
    )
    assert "uni_mopd_adapter_compat" in _recipe_incompat_rules(
        check_recipe_compatibility(uni_acl_widen)
    )

    # Multi-teacher local on-policy distill + FSDP or VLM -> refused.
    mt_distill = parse_recipe(
        _base_recipe(
            transform={
                "kind": "distill",
                "dataset": "data.jsonl",
                "teacher_models": {"a": "Qwen/Qwen3-8B", "b": "Qwen/Qwen3-14B"},
                "temperature": 1.0,
            },
            training={"distill_on_policy": True},
        )
    )
    assert "distill_multi_teacher_constraints" in _recipe_incompat_rules(
        check_recipe_compatibility(mt_distill, context=CompatContext(fsdp_enabled=True))
    )
    assert "distill_multi_teacher_constraints" in _recipe_incompat_rules(
        check_recipe_compatibility(
            mt_distill, context=CompatContext(model_traits={"is_vlm": True})
        )
    )


# ---------------------------------------------------------------------------
# 4. Pipeline SDFT default (base vs ema) & $company_brain_skills handoff
# ---------------------------------------------------------------------------


def test_sdft_pipeline_default_base_vs_standalone_ema_and_company_brain_skills(
    tmp_path: Path,
) -> None:
    # Standalone self_distill leaves teacher_model_kind unset (TRL runtime default is "ema").
    standalone = parse_recipe(
        _base_recipe(transform={"kind": "self_distill", "dataset": "data.jsonl"})
    )
    assert standalone.transform.teacher_model_kind is None

    # Pipeline Stage-1 sdft compiles to self_distill with explicit teacher_model_kind="base"
    # and resolves $company_brain_skills (including auto-population with skald_enabled + $company_brain).
    pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        acl_scope="org:public",
        steps=(
            StepSpec(
                id="cb",
                kind="company_brain",
                config={
                    "source": "./examples/company_brain/sample-docs.jsonl",
                    "mode": "brightendata",
                    "target_acl_scope": "org:public",
                },
            ),
            StepSpec(
                id="s1",
                kind="sdft",
                config={
                    "dataset": "$company_brain",
                    "skald_enabled": True,
                    "steps": 10,
                },
            ),
        ),
    )
    assert check_compatibility(pipe, strict_unshipped=True).ok
    pipeline._validate_task_synth_placeholders(pipe)

    compiled = pipeline._compile_pipeline_step_recipe(
        pipe,
        pipe.steps[1],
        parent_out=tmp_path,
        company_brain_dataset_path=tmp_path / "rows.jsonl",
        company_brain_skill_cards_dir=tmp_path / "skill_cards",
    )
    assert compiled.transform.kind == "self_distill"
    assert compiled.transform.teacher_model_kind == "base"
    assert compiled.transform.dataset == str(tmp_path / "rows.jsonl")
    assert compiled.transform.skald_enabled is True
    assert compiled.transform.skald_skill_cards_dir == str(tmp_path / "skill_cards")

    # $company_brain_skills without prior company_brain step -> refused pre-spend!
    no_cb_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="s1",
                kind="sdft",
                config={
                    "dataset": "local.jsonl",
                    "skald_enabled": True,
                    "skill_cards_dir": "$company_brain_skills",
                    "steps": 10,
                },
            ),
        ),
    )
    assert "company_brain_skills_order" in _incompat_codes(check_compatibility(no_cb_pipe))
    with pytest.raises(ActuatorRefusal, match="company_brain_skills"):
        pipeline._validate_task_synth_placeholders(no_cb_pipe)

    # $company_brain_skills after company_brain(mode="vtr") -> refused pre-spend!
    vtr_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        acl_scope="org:public",
        steps=(
            StepSpec(
                id="cb",
                kind="company_brain",
                config={
                    "source": "./examples/company_brain/sample-docs.jsonl",
                    "mode": "vtr",
                    "target_acl_scope": "org:public",
                },
            ),
            StepSpec(
                id="s1",
                kind="sdft",
                config={
                    "dataset": "$company_brain",
                    "skald_enabled": True,
                    "skald_skill_cards_dir": "$company_brain_skills",
                    "steps": 10,
                },
            ),
        ),
    )
    assert "company_brain_skills_unavailable_in_vtr" in _incompat_codes(check_compatibility(vtr_pipe))
    with pytest.raises(ActuatorRefusal, match="vtr"):
        pipeline._validate_task_synth_placeholders(vtr_pipe)


# ---------------------------------------------------------------------------
# 5. Memory & Hardware accounting for SDPO, MOPD, and on-policy distill
# ---------------------------------------------------------------------------


def test_memory_formulas_for_sdpo_mopd_and_on_policy_distill() -> None:
    cfg = {
        "model_type": "qwen3",
        "hidden_size": 2560,
        "intermediate_size": 9728,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 151936,
        "torch_dtype": "bfloat16",
    }
    shape = memory._shape(cfg)
    s_sdpo = memory.Settings(lora=True, dtype="bfloat16", batch=2, length=1024, lora_r=16, kind="sdpo", on_policy=True)
    s_mopd = memory.Settings(lora=True, dtype="bfloat16", batch=2, length=1024, lora_r=16, kind="mopd", on_policy=True, teacher=0)
    s_op_distill = memory.Settings(lora=True, dtype="bfloat16", batch=2, length=1024, lora_r=16, kind="distill", on_policy=True)
    s_off_distill = memory.Settings(lora=True, dtype="bfloat16", batch=2, length=1024, lora_r=16, kind="distill", on_policy=False)

    _, _, loss_sdpo = memory._activation_terms(shape, s_sdpo, width=2, quantized=False)
    _, _, loss_mopd = memory._activation_terms(shape, s_mopd, width=2, quantized=False)
    _, _, loss_op = memory._activation_terms(shape, s_op_distill, width=2, quantized=False)
    _, _, loss_off = memory._activation_terms(shape, s_off_distill, width=2, quantized=False)

    assert loss_sdpo == memory.SELF_DISTILL_BYTES * (2 * 1024) * shape.vocab
    assert loss_mopd == 5 * memory.LOSS_CHUNK * shape.vocab * 4
    assert loss_op == 5 * memory.LOSS_CHUNK * shape.vocab * 4
    assert loss_off == memory.DISTILL_BYTES * (2 * 1024) * shape.vocab
    assert loss_mopd < loss_off


# ---------------------------------------------------------------------------
# 6. MOPD multi-server launcher (commands, GPU partition, probe, ExitStack)
# ---------------------------------------------------------------------------


def test_mopd_launch_commands_gpu_partition_probe_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mopd_lora = parse_recipe(
        _base_recipe(
            lora={"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            transform={
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_models": {"math": "Qwen/Qwen3-8B", "code": "Qwen/Qwen3-Coder-7B"},
                "temperature": 1.0,
            },
            training={"use_vllm": True, "vllm_mode": "async", "max_length": 1024},
            trainer_args={"max_staleness": 4},
        )
    )
    assert launch._generates_with_vllm(mopd_lora) is True
    assert launch._serves(mopd_lora) is True

    # Student server command (LoRA runtime hot-reload): --enable-lora, --max-loras >= 6, --max-lora-rank 16
    s_cmd, s_env, s_url = launch.build_mopd_student_server_command(
        mopd_lora, port=18001, gpu_memory_utilization=0.425, max_model_len=1024
    )
    assert s_url == "http://127.0.0.1:18001"
    assert "--enable-lora" in s_cmd
    assert int(s_cmd[s_cmd.index("--max-loras") + 1]) >= 6
    assert int(s_cmd[s_cmd.index("--max-lora-rank") + 1]) == 16
    assert s_cmd[s_cmd.index("--logprobs-mode") + 1] == "processed_logprobs"
    assert s_cmd[s_cmd.index("--max-logprobs") + 1] == "-1"
    assert s_env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "1"
    assert s_env["VLLM_SERVER_DEV_MODE"] == "1"

    # Full-weight student server command: NCCL weight transfer + VLLM_SERVER_DEV_MODE=1, no --enable-lora
    mopd_full = parse_recipe(
        _base_recipe(
            lora=None,
            transform={
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_model": "Qwen/Qwen3-8B",
            },
        )
    )
    sf_cmd, sf_env, _ = launch.build_mopd_student_server_command(
        mopd_full, port=18002, gpu_memory_utilization=0.425, max_model_len=1024
    )
    assert "--enable-lora" not in sf_cmd
    assert "--weight-transfer-config" in sf_cmd
    assert json.loads(sf_cmd[sf_cmd.index("--weight-transfer-config") + 1]) == {"backend": "nccl"}
    assert sf_env["VLLM_SERVER_DEV_MODE"] == "1"

    # Teacher server command: processed_logprobs, max-logprobs -1, max-model-len > student_max_len
    t_cmd, _, t_url = launch.build_mopd_teacher_server_command(
        "Qwen/Qwen3-8B", port=18010, student_max_model_len=1024, gpu_memory_utilization=0.425
    )
    assert t_url == "http://127.0.0.1:18010"
    assert t_cmd[t_cmd.index("--logprobs-mode") + 1] == "processed_logprobs"
    assert t_cmd[t_cmd.index("--max-logprobs") + 1] == "-1"
    assert int(t_cmd[t_cmd.index("--max-model-len") + 1]) > 1024
    with pytest.raises(ActuatorRefusal, match="loopback"):
        launch.build_mopd_teacher_server_command(
            "Qwen/Qwen3-8B",
            port=18010,
            student_max_model_len=1024,
            gpu_memory_utilization=0.425,
            host="0.0.0.0",
        )

    # GPU partitioning: 2 GPUs vs 4 GPUs
    plan_2 = launch.plan_mopd_gpu_partition(
        [("0", 96 << 30), ("1", 96 << 30)], trainer_gpus=1, teacher_ids=["math", "code"]
    )
    assert plan_2["train_cards"] == [("0", 96 << 30)]
    assert plan_2["student_card"] == "1"
    assert plan_2["teacher_cards"] == {"math": "1", "code": "1"}
    assert plan_2["student_gpu_util"] == pytest.approx(round(0.85 / 3, 3))

    plan_4 = launch.plan_mopd_gpu_partition(
        [("0", 96 << 30), ("1", 96 << 30), ("2", 96 << 30), ("3", 96 << 30)],
        trainer_gpus=1,
        teacher_ids=["math", "code"],
    )
    assert plan_4["train_cards"] == [("0", 96 << 30)]
    assert plan_4["student_card"] == "1"
    assert plan_4["teacher_cards"] == {"math": "2", "code": "3"}

    # External teacher URL pre-load probe (real loopback stdlib HTTPServer)
    state = {"max_model_len": 2048}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            elif self.path == "/v1/models":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                body = json.dumps({"data": [{"id": "Qwen/Qwen3-8B", "max_model_len": state["max_model_len"]}]})
                self.wfile.write(body.encode("utf-8"))
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, _fmt: str, *_args: Any) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        assert launch.probe_teacher_server_url(base_url, student_max_model_len=1024) == 2048
        state["max_model_len"] = 1024
        with pytest.raises(ActuatorRefusal, match="strictly greater"):
            launch.probe_teacher_server_url(base_url, student_max_model_len=1024)
    finally:
        srv.shutdown()
        srv.server_close()

    # ExitStack teardown: if 2nd server fails during startup, 1st server is cleanly torn down.
    started: list[str] = []
    stopped: list[str] = []

    @contextlib.contextmanager
    def _fake_spawn(cmd: Any, env: Any, url: str, card: str, *, role_label: str, plain: bool, log: Any = None) -> Any:
        started.append(role_label)
        if len(started) == 2:
            raise RuntimeError("simulated second teacher boot failure")
        try:
            yield url
        finally:
            stopped.append(role_label)

    monkeypatch.setattr(launch, "_spawn_managed_vllm", _fake_spawn)
    with (
        pytest.raises(RuntimeError, match="simulated second teacher boot failure"),
        launch._mopd_servers(
            mopd_lora, [("0", 96 << 30), ("1", 96 << 30)], 1, plain=True
        ),
    ):
        pass
    assert len(started) == 2
    assert stopped == [started[0]]


# ---------------------------------------------------------------------------
# 7. All 84 catalog recipes parse + index.json 1:1 parity
# ---------------------------------------------------------------------------


def test_all_catalog_recipes_validate_and_match_index() -> None:
    index_data = json.loads((CATALOG_ROOT / "index.json").read_text(encoding="utf-8"))
    assert index_data["count"] >= 101
    assert len(index_data["recipes"]) == index_data["count"]
    assert len(index_data["categories"]) == 12

    yaml_files = sorted(p.relative_to(CATALOG_ROOT).as_posix() for p in CATALOG_ROOT.rglob("*.yaml"))
    indexed_files = sorted(
        str(entry["path"]).removeprefix("recipes/catalog/") for entry in index_data["recipes"]
    )
    assert len(yaml_files) == index_data["count"]
    assert yaml_files == indexed_files

    two_gpu_hw = Machine("cuda", (48.0, 48.0), ("0", "1"), (48.0, 48.0))
    for rel_path in yaml_files:
        full_path = CATALOG_ROOT / rel_path
        raw_doc = yaml.safe_load(full_path.read_text(encoding="utf-8"))
        if sequence.is_pipeline_document(raw_doc):
            loaded = sequence.load_pipeline_recipe(full_path)
        else:
            loaded = load_recipe_or_pipeline(full_path)
        assert loaded is not None

    for rel_path in (
        "harness/company-brain-sdft-skald.yaml",
        "distill/sdpo-verifiable-math-1gpu.yaml",
        "distill/uni-mopd-local-1gpu.yaml",
        "distill/mopd-async-2gpu.yaml",
    ):
        loaded = load_recipe_or_pipeline(CATALOG_ROOT / rel_path)
        rep = check_compatibility(loaded, hardware=two_gpu_hw, strict_unshipped=True)
        assert rep.ok, f"{rel_path} failed compat: {[f.to_dict() for f in rep.incompatible]}"


# ---------------------------------------------------------------------------
# 8. On-policy distillation regression coverage
# ---------------------------------------------------------------------------


def test_w3_consolidated_fixes_compat_launcher_and_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import subprocess
    import time

    import actuator
    from actuator.data import rows as data_rows

    two_gpu_hw = Machine("cuda", (48.0, 48.0), ("0", "1"), (48.0, 48.0))

    # MOPD student max_model_len reserves prompt headroom when unset, honors explicit value.
    mopd_unset = parse_recipe(
        _base_recipe(
            transform={
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_models": {"default": "Qwen/Qwen3-8B"},
            },
            training={"use_vllm": True, "vllm_mode": "async", "max_length": 1024},
        )
    )
    assert launch._mopd_student_max_model_len(mopd_unset) == 4096

    mopd_long = parse_recipe(
        _base_recipe(
            transform={
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_models": {"default": "Qwen/Qwen3-8B"},
            },
            training={"use_vllm": True, "vllm_mode": "async", "max_length": 3072},
        )
    )
    assert launch._mopd_student_max_model_len(mopd_long) == 6144

    mopd_catalog = load_recipe_or_pipeline(CATALOG_ROOT / "distill/mopd-async-2gpu.yaml")
    assert mopd_catalog.trainer_args.get("vllm_max_model_length") == 4096
    assert launch._mopd_student_max_model_len(mopd_catalog) == 4096

    # uni-mopd-local-1gpu.yaml ships runnable single-teacher default for no_robots.
    uni_catalog = load_recipe_or_pipeline(CATALOG_ROOT / "distill/uni-mopd-local-1gpu.yaml")
    assert uni_catalog.transform.teacher_model == "Qwen/Qwen3-8B"
    assert uni_catalog.transform.teacher_models is None

    # company-brain-sdft-skald.yaml uses 10-row procedural-sops.jsonl (8 eligible -> >=6 train),
    # has batch 1x2=2, and drops unexecutable eval_heldout Step 3.
    cb_yaml = yaml.safe_load((CATALOG_ROOT / "harness/company-brain-sdft-skald.yaml").read_text(encoding="utf-8"))
    assert [s["id"] for s in cb_yaml["steps"]] == ["company_brain_split", "consolidate_sdft"]
    assert all(s["kind"] != "eval_heldout" for s in cb_yaml["steps"])
    assert cb_yaml["steps"][0]["config"]["source"] == "./examples/company_brain/procedural-sops.jsonl"
    assert cb_yaml["steps"][1]["recipe"]["training"]["per_device_train_batch_size"] == 1
    assert cb_yaml["steps"][1]["recipe"]["training"]["gradient_accumulation_steps"] == 2

    sops_path = REPO_ROOT / "examples/company_brain/procedural-sops.jsonl"
    assert sops_path.is_file()
    ing = actuator.company_brain_ingest(tmp_path / "cb-store", sops_path)
    assert ing["ingested"] == 10
    cons = actuator.company_brain_consolidate(
        tmp_path / "cb-store",
        tmp_path / "cb-out",
        mode="brightendata",
        target_acl_scope="org:public",
    )
    assert cons["eligible_doc_count"] == 8
    cons_rows_path = tmp_path / "cb-out" / "consolidation_rows.jsonl"
    validated = data_rows.validate(cons_rows_path, prefer="self_distill")
    parts = data_rows.split(
        validated.rows,
        shape=validated.shape,
        seed=42,
        dev=0.0,
        unseen=0.1,
    )
    assert len(parts["train"]) >= 6
    assert 1 <= len(parts["unseen"]) <= 2

    # Feedback-only SDPO requires distillation_weight == 1.0 pre-load.
    fb_sdpo_bad = parse_recipe(
        _base_recipe(
            transform={"kind": "sdpo", "dataset": "data.jsonl"},
            trainer_args={"include_environment_feedback": True, "distillation_weight": 0.5},
        )
    )
    assert "sdpo_feedback_only_requires_pure_distillation" in _recipe_incompat_rules(
        check_recipe_compatibility(fb_sdpo_bad)
    )
    assert "sdpo_feedback_only_requires_pure_distillation" in _incompat_codes(
        check_compatibility(fb_sdpo_bad)
    )

    # MOPD rank computation covers rank_pattern + uni_mopd svd/cat, and refuses quantization.
    with pytest.raises(RecipeValidationError, match="quantization"):
        parse_recipe(
            _base_recipe(
                quantization="nf4",
                transform={
                    "kind": "mopd",
                    "dataset": "data.jsonl",
                    "teacher_models": {"default": "Qwen/Qwen3-8B"},
                },
            )
        )
    mopd_quant_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="m1",
                kind="mopd",
                config={
                    "dataset": "data.jsonl",
                    "quantization": "nf4",
                    "teacher_models": {"default": "Qwen/Qwen3-8B"},
                },
            ),
        ),
    )
    assert "mopd_runtime_requirements" in _incompat_codes(
        check_compatibility(mopd_quant_pipe, hardware=two_gpu_hw)
    )

    mopd_rpat = parse_recipe(
        _base_recipe(
            lora={"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            lora_args={"rank_pattern": {"q_proj": 64}},
            transform={
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_models": {"default": "Qwen/Qwen3-8B"},
            },
        )
    )
    cmd_rp, _, _ = launch.build_mopd_student_server_command(
        mopd_rpat, port=18020, gpu_memory_utilization=0.4
    )
    assert int(cmd_rp[cmd_rp.index("--max-lora-rank") + 1]) == 64

    ad1 = _write_mock_adapter(tmp_path / "cat_a", r=16)
    ad2 = _write_mock_adapter(tmp_path / "cat_b", r=16)
    mopd_cat = parse_recipe(
        _base_recipe(
            lora={"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            transform={
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_models": {"default": "Qwen/Qwen3-8B"},
                "uni_mopd_init_adapters": (str(ad1), str(ad2)),
                "uni_mopd_merge_method": "cat",
            },
        )
    )
    cmd_cat, _, _ = launch.build_mopd_student_server_command(
        mopd_cat, port=18021, gpu_memory_utilization=0.4
    )
    assert int(cmd_cat[cmd_cat.index("--max-lora-rank") + 1]) == 32

    mopd_svd = parse_recipe(
        _base_recipe(
            lora={"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            transform={
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_models": {"default": "Qwen/Qwen3-8B"},
                "uni_mopd_init_adapters": (str(ad1), str(ad2)),
                "uni_mopd_merge_method": "svd",
                "uni_mopd_target_rank": 48,
            },
        )
    )
    cmd_svd, _, _ = launch.build_mopd_student_server_command(
        mopd_svd, port=18022, gpu_memory_utilization=0.4
    )
    assert int(cmd_svd[cmd_svd.index("--max-lora-rank") + 1]) == 64

    # probe_teacher_server_url blocks SSRF/metadata/bad-scheme and empty /v1/models.
    for bad_url in (
        "file:///etc/passwd",
        "http://169.254.169.254/latest/meta-data",
        "http://[fd00:ec2::254]/latest",
        "http://metadata.google.internal/computeMetadata/v1",
    ):
        with pytest.raises(ActuatorRefusal):
            launch.probe_teacher_server_url(bad_url, student_max_model_len=1024)

    models_payload: dict[str, Any] = {"data": []}

    class _BadModelsHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            elif self.path == "/v1/models":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(models_payload).encode("utf-8"))
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, _fmt: str, *_args: Any) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _BadModelsHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{port}"
        with pytest.raises(ActuatorRefusal, match="empty or invalid"):
            launch.probe_teacher_server_url(url, student_max_model_len=1024)
        models_payload["data"] = [{"id": "Qwen/Qwen3-8B"}]
        with pytest.raises(ActuatorRefusal, match="positive integer max_model_len"):
            launch.probe_teacher_server_url(url, student_max_model_len=1024)
        models_payload["data"] = [{"id": "Qwen/Qwen3-8B", "max_model_len": 0}]
        with pytest.raises(ActuatorRefusal, match="positive integer max_model_len"):
            launch.probe_teacher_server_url(url, student_max_model_len=1024)
    finally:
        srv.shutdown()
        srv.server_close()

    # ALLOWED_STEP_CONFIG_KEYS["sdpo"] drops teacher_model and beta.
    assert "teacher_model" not in ALLOWED_STEP_CONFIG_KEYS["sdpo"]
    assert "beta" not in ALLOWED_STEP_CONFIG_KEYS["sdpo"]

    # External student URL + teacher_models without teacher_server_urls refused;
    # external student URL + teacher_server_urls returns False cleanly.
    mopd_ext_bad = parse_recipe(
        _base_recipe(
            transform={
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_models": {"default": "Qwen/Qwen3-8B"},
            },
            trainer_args={"vllm_server_base_url": "http://127.0.0.1:9000"},
        )
    )
    with pytest.raises(ActuatorRefusal, match="teacher_server_urls"):
        launch._serves(mopd_ext_bad)
    assert "mopd_runtime_requirements" in _recipe_incompat_rules(
        check_recipe_compatibility(mopd_ext_bad, context=CompatContext(hardware=two_gpu_hw))
    )
    assert "mopd_runtime_requirements" in _incompat_codes(
        check_compatibility(mopd_ext_bad, hardware=two_gpu_hw)
    )

    mopd_ext_ok = parse_recipe(
        _base_recipe(
            transform={
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_server_urls": {"default": "http://127.0.0.1:9001"},
            },
            trainer_args={"vllm_server_base_url": "http://127.0.0.1:9000"},
        )
    )
    assert launch._serves(mopd_ext_ok) is False

    # Process-group teardown via _stop(..., process_group=True) terminates child worker too.
    if os.name == "posix":
        child_pid_file = tmp_path / "child.pid"
        helper_code = (
            "import subprocess, time, pathlib; "
            f"c = subprocess.Popen([{sys.executable!r}, '-c', 'import time; time.sleep(60)']); "
            f"pathlib.Path({str(child_pid_file)!r}).write_text(str(c.pid)); "
            "time.sleep(60)"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", helper_code],
            start_new_session=True,
        )
        deadline = time.monotonic() + 5.0
        while not child_pid_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child_pid_file.is_file()
        child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
        launch._stop(proc, timeout=5.0, process_group=True)
        # Wait briefly for kernel process-group reap.
        dead = False
        for _ in range(40):
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                dead = True
                break
            time.sleep(0.05)
        assert dead, f"Child worker PID {child_pid} survived process-group teardown"

    # TRSD divergence checks on chunked distill & mopd.
    distill_hellinger = parse_recipe(
        _base_recipe(
            transform={
                "kind": "distill",
                "dataset": "data.jsonl",
                "teacher_model": "Qwen/Qwen3-8B",
                "temperature": 1.0,
                "trsd_trust_region": True,
                "trsd_divergence": "hellinger",
            },
            training={"distill_on_policy": True, "beta": 1.0},
        )
    )
    assert "trsd_divergence_beta_conflict" in _recipe_incompat_rules(
        check_recipe_compatibility(distill_hellinger)
    )
    assert "trsd_divergence_beta_conflict" in _incompat_codes(check_compatibility(distill_hellinger))

    distill_fkl_beta1 = parse_recipe(
        _base_recipe(
            transform={
                "kind": "distill",
                "dataset": "data.jsonl",
                "teacher_model": "Qwen/Qwen3-8B",
                "temperature": 1.0,
                "trsd_trust_region": True,
                "trsd_divergence": "forward_kl",
            },
            training={"distill_on_policy": True, "beta": 1.0},
        )
    )
    assert "trsd_divergence_beta_conflict" in _recipe_incompat_rules(
        check_recipe_compatibility(distill_fkl_beta1)
    )

    mopd_rkl_explicit_beta0 = parse_recipe(
        _base_recipe(
            transform={
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_models": {"default": "Qwen/Qwen3-8B"},
                "trsd_trust_region": True,
                "trsd_divergence": "reverse_kl",
            },
            training={"use_vllm": True, "vllm_mode": "async", "beta": 0.0},
        )
    )
    assert "trsd_divergence_beta_conflict" in _recipe_incompat_rules(
        check_recipe_compatibility(mopd_rkl_explicit_beta0, context=CompatContext(hardware=two_gpu_hw))
    )

    # Implicit default trsd_divergence on mopd (beta=0.0) stays allowed cleanly.
    mopd_trsd_default = parse_recipe(
        _base_recipe(
            transform={
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_models": {"default": "Qwen/Qwen3-8B"},
                "trsd_trust_region": True,
            },
            training={"use_vllm": True, "vllm_mode": "async", "beta": 0.0},
        )
    )
    assert not check_recipe_compatibility(
        mopd_trsd_default, context=CompatContext(hardware=two_gpu_hw)
    ).incompatible

    # skald_tilt_init > 0 refused under sampled_token (SDPO default & explicit self_distill).
    sdpo_tilt_bad = parse_recipe(
        _base_recipe(
            transform={
                "kind": "sdpo",
                "environment": "env:math-verify",
                "skald_tilt_init": 0.5,
            }
        )
    )
    assert "skald_tilt_requires_logits" in _recipe_incompat_rules(
        check_recipe_compatibility(sdpo_tilt_bad)
    )
    assert "skald_tilt_requires_logits" in _incompat_codes(check_compatibility(sdpo_tilt_bad))

    sdpo_tilt_ok = parse_recipe(
        _base_recipe(
            transform={
                "kind": "sdpo",
                "environment": "env:math-verify",
                "skald_tilt_init": 0.5,
            },
            trainer_args={"distillation_mode": "topk_logits", "distillation_topk": 100},
        )
    )
    assert not check_recipe_compatibility(sdpo_tilt_ok).incompatible
    assert check_compatibility(sdpo_tilt_ok).ok

    sdft_tilt_bad = parse_recipe(
        _base_recipe(
            transform={
                "kind": "self_distill",
                "dataset": "data.jsonl",
                "skald_tilt_init": 0.5,
            },
            trainer_args={"distillation_mode": "sampled_token"},
        )
    )
    assert "skald_tilt_requires_logits" in _recipe_incompat_rules(
        check_recipe_compatibility(sdft_tilt_bad)
    )
    assert "skald_tilt_requires_logits" in _incompat_codes(check_compatibility(sdft_tilt_bad))

    # All-missing uni_mopd_init_adapters paths must be refused (never silently return []).
    uni_all_missing = parse_recipe(
        _base_recipe(
            transform={
                "kind": "distill",
                "dataset": "data.jsonl",
                "teacher_model": "Qwen/Qwen3-8B",
                "temperature": 1.0,
                "uni_mopd_init_adapters": (
                    str(tmp_path / "missing_a"),
                    str(tmp_path / "missing_b"),
                ),
            },
            training={"distill_on_policy": True},
        )
    )
    assert "uni_mopd_adapter_compat" in _recipe_incompat_rules(
        check_recipe_compatibility(uni_all_missing)
    )
    assert "uni_mopd_adapter_compat" in _incompat_codes(check_compatibility(uni_all_missing))


def test_mopd_external_and_partitioned_child_allowed_on_1gpu_and_sdpo_topk_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MOPD external/partitioned 1-GPU and SDPO top-k pre-load guards:
    1) Managed MOPD still refuses cuda:1gpu pre-load.
    2) MOPD with explicit external student+teacher URLs OR inside a launcher-partitioned
       training child (ACTUATOR_TRAINING_STAGE + ACTUATOR_VLLM_SERVER) passes on cuda:1gpu
       while still refusing cpu/mps and cuda:0gpu.
    3) SDPO with distillation_mode='topk_logits' and unset distillation_topk refuses pre-load.
    """
    hw_1gpu = Machine("cuda", (96.0,), ("0",), (96.0,))
    hw_0gpu = Machine("cuda", (), (), ())
    hw_cpu = Machine("cpu", ())
    hw_mps = Machine("mps", (64.0,))

    managed_mopd = parse_recipe(
        _base_recipe(
            model="Qwen/Qwen3-0.6B",
            transform={
                "kind": "mopd",
                "dataset": "example:tiny-sft",
                "teacher_model": "Qwen/Qwen3-0.6B",
            },
            training={"use_vllm": True, "vllm_mode": "async"},
        )
    )
    # 1) Managed MOPD on 1 GPU still refused!
    monkeypatch.delenv("ACTUATOR_TRAINING_STAGE", raising=False)
    monkeypatch.delenv("ACTUATOR_VLLM_SERVER", raising=False)
    rep_managed = check_recipe_compatibility(managed_mopd, context=CompatContext(hardware=hw_1gpu))
    assert "mopd_requires_two_cuda_gpus" in _recipe_incompat_rules(rep_managed)
    rep_managed_pipe = check_compatibility(managed_mopd, hardware=hw_1gpu)
    assert "multi_gpu_distill_requires_two_gpus" in _incompat_codes(rep_managed_pipe)

    # 2a) Partitioned launcher child on 1 visible GPU passes on cuda:1gpu, refuses cpu/mps/0gpu!
    monkeypatch.setenv("ACTUATOR_TRAINING_STAGE", "/tmp/fake-run")
    monkeypatch.setenv("ACTUATOR_VLLM_SERVER", "http://127.0.0.1:8000")
    rep_child = check_recipe_compatibility(managed_mopd, context=CompatContext(hardware=hw_1gpu))
    assert "mopd_requires_two_cuda_gpus" not in _recipe_incompat_rules(rep_child)
    rep_child_pipe = check_compatibility(managed_mopd, hardware=hw_1gpu)
    assert "multi_gpu_distill_requires_two_gpus" not in _incompat_codes(rep_child_pipe)
    monkeypatch.setattr(hardware, "detect", lambda: hw_1gpu)
    assert hardware.hardware_recipe_refusal(managed_mopd) is None
    for bad_hw in (hw_cpu, hw_mps, hw_0gpu):
        rep_bad = check_recipe_compatibility(managed_mopd, context=CompatContext(hardware=bad_hw))
        assert "mopd_requires_two_cuda_gpus" in _recipe_incompat_rules(rep_bad)

    # 2b) Explicit external student+teacher URLs pass on cuda:1gpu without env vars!
    monkeypatch.delenv("ACTUATOR_TRAINING_STAGE", raising=False)
    monkeypatch.delenv("ACTUATOR_VLLM_SERVER", raising=False)
    ext_mopd = parse_recipe(
        _base_recipe(
            model="Qwen/Qwen3-0.6B",
            transform={
                "kind": "mopd",
                "dataset": "example:tiny-sft",
                "teacher_server_urls": {"default": "http://127.0.0.1:8001"},
            },
            training={"use_vllm": True, "vllm_mode": "async"},
            trainer_args={"vllm_server_base_url": "http://127.0.0.1:8000"},
        )
    )
    rep_ext = check_recipe_compatibility(ext_mopd, context=CompatContext(hardware=hw_1gpu))
    assert "mopd_requires_two_cuda_gpus" not in _recipe_incompat_rules(rep_ext)
    rep_ext_pipe = check_compatibility(ext_mopd, hardware=hw_1gpu)
    assert "multi_gpu_distill_requires_two_gpus" not in _incompat_codes(rep_ext_pipe)
    monkeypatch.setattr(hardware, "detect", lambda: hw_1gpu)
    assert hardware.hardware_recipe_refusal(ext_mopd) is None
    for bad_hw in (hw_cpu, hw_mps, hw_0gpu):
        rep_bad = check_recipe_compatibility(ext_mopd, context=CompatContext(hardware=bad_hw))
        assert "mopd_requires_two_cuda_gpus" in _recipe_incompat_rules(rep_bad)

    # 3) SDPO topk_logits without distillation_topk refused pre-load!
    bad_sdpo = parse_recipe(
        _base_recipe(
            model="Qwen/Qwen3-0.6B",
            transform={"kind": "sdpo", "environment": "env:math-verify"},
            trainer_args={"distillation_mode": "topk_logits"},
        )
    )
    rep_sdpo = check_recipe_compatibility(bad_sdpo, context=CompatContext(hardware=hw_1gpu))
    assert "sdpo_topk_requires_distillation_topk" in _recipe_incompat_rules(rep_sdpo)
    rep_sdpo_pipe = check_compatibility(bad_sdpo, hardware=hw_1gpu)
    assert "sdpo_topk_requires_distillation_topk" in _incompat_codes(rep_sdpo_pipe)

    # 4) MOPD + trsd_trust_region: true + beta: 0.0 with OMITTED trsd_divergence must pass
    #    both compat layers (never false-positive on Pydantic's default 'reverse_kl'), while
    #    explicit trsd_divergence: 'reverse_kl' with beta: 0.0 is still refused!
    mopd_trsd_omitted = parse_recipe(
        _base_recipe(
            model="Qwen/Qwen3-0.6B",
            transform={
                "kind": "mopd",
                "dataset": "example:tiny-sft",
                "teacher_server_urls": {"default": "http://127.0.0.1:8001"},
                "trsd_trust_region": True,
                "trsd_epsilon": 0.5,
            },
            training={"use_vllm": True, "vllm_mode": "async", "beta": 0.0},
            trainer_args={"vllm_server_base_url": "http://127.0.0.1:8000"},
        )
    )
    assert "trsd_divergence_beta_conflict" not in _recipe_incompat_rules(
        check_recipe_compatibility(mopd_trsd_omitted, context=CompatContext(hardware=hw_1gpu))
    )
    assert "trsd_divergence_beta_conflict" not in _incompat_codes(
        check_compatibility(mopd_trsd_omitted, hardware=hw_1gpu)
    )
    mopd_trsd_explicit_conflict = parse_recipe(
        _base_recipe(
            model="Qwen/Qwen3-0.6B",
            transform={
                "kind": "mopd",
                "dataset": "example:tiny-sft",
                "teacher_server_urls": {"default": "http://127.0.0.1:8001"},
                "trsd_trust_region": True,
                "trsd_epsilon": 0.5,
                "trsd_divergence": "reverse_kl",
            },
            training={"use_vllm": True, "vllm_mode": "async", "beta": 0.0},
            trainer_args={"vllm_server_base_url": "http://127.0.0.1:8000"},
        )
    )
    assert "trsd_divergence_beta_conflict" in _recipe_incompat_rules(
        check_recipe_compatibility(
            mopd_trsd_explicit_conflict, context=CompatContext(hardware=hw_1gpu)
        )
    )
    assert "trsd_divergence_beta_conflict" in _incompat_codes(
        check_compatibility(mopd_trsd_explicit_conflict, hardware=hw_1gpu)
    )

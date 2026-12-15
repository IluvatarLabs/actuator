"""High-value pre-spend, security, ACL, and ordering refusal invariants for compat.py."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest

from actuator.recipes.compat import (
    check_adapter_composition,
    check_compatibility,
    check_harness_surface,
)
from actuator.recipes.hardware import Machine
from actuator.recipes.schema import (
    ApplianceRecipe,
    BudgetSection,
    ExportSection,
    LoRASettings,
    TrainingSettings,
    TransformSection,
)
from actuator.recipes.stages import (
    EXECUTABLE_BLOCK_KINDS,
    UNSHIPPED_BLOCK_KINDS,
    PipelineRecipe,
    StageArtifactRef,
    StepSpec,
)


def _codes(report) -> set[str]:
    return {f.code for f in report.findings}


def _incompat_codes(report) -> set[str]:
    return {f.code for f in report.incompatible}


def _degraded_codes(report) -> set[str]:
    return {f.code for f in report.degraded}


# ---------------------------------------------------------------------------
# 1. Zero-torch import purity & pure non-mutating checker contract
# ---------------------------------------------------------------------------


def test_compat_import_purity_zero_torch() -> None:
    repo_root = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": repo_root}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import actuator.recipes.compat as c; "
                "assert 'torch' not in sys.modules; "
                "assert 'transformers' not in sys.modules; "
                "assert 'peft' not in sys.modules; "
                "print('OK')"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert proc.stdout.strip() == "OK"


def test_check_compatibility_is_pure_and_accepts_all_recipe_types() -> None:
    raw_doc = {
        "model": "Qwen/Qwen3-4B",
        "quantization": "nf4",
        "lora": {"r": 16},
        "training": {"qat_scheme": "int4"},
        "transform": {"kind": "sft", "dataset": "train.jsonl"},
        "budget": {"steps": 10},
    }
    snapshot = copy.deepcopy(raw_doc)
    raw_report = check_compatibility(raw_doc)
    assert raw_doc == snapshot
    assert not raw_report.ok
    assert "qlora_with_qat" in _incompat_codes(raw_report)

    appliance = ApplianceRecipe(
        model="Qwen/Qwen3-4B",
        quantization="nf4",
        lora=LoRASettings(r=16),
        training=TrainingSettings(qat_scheme="int4"),
        transform=TransformSection(kind="sft", dataset="train.jsonl"),
        budget=BudgetSection(steps=10),
    )
    app_report = check_compatibility(appliance)
    assert not app_report.ok
    assert "qlora_with_qat" in _incompat_codes(app_report)

    pipeline = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        harness="pi",
        steps=(
            StepSpec(
                id="hygiene",
                kind="verifier_hygiene",
                config={"dataset": "harbor:org/tasks"},
            ),
            StepSpec(
                id="qualify",
                kind="qualify",
                config={"dataset": "harbor:org/tasks", "split_mode": "three_way"},
            ),
            StepSpec(id="train", kind="harness_adapter"),
            StepSpec(id="eval", kind="eval_harness"),
            StepSpec(id="pack", kind="bundle"),
        ),
    )
    pipe_report = check_compatibility(
        pipeline, hardware=Machine("cuda", (24.0, 24.0), ("GPU-0", "GPU-1"), (24.0, 24.0))
    )
    assert pipe_report.ok
    assert not pipe_report.incompatible


# ---------------------------------------------------------------------------
# 2. Unshipped block pre-load refusal
# ---------------------------------------------------------------------------


def test_unshipped_blocks_refused_by_default_and_disabled_ignored() -> None:
    for kind in ("capture", "qat", "rotate", "draft_head", "judge_group", "joint_evo2"):
        assert kind in UNSHIPPED_BLOCK_KINDS
        pipe = PipelineRecipe(model="Qwen/Qwen3-4B", steps=(StepSpec(id="s0", kind=kind),))
        rep = check_compatibility(pipe, strict_unshipped=True)
        assert not rep.ok
        assert "stage_not_available" in _incompat_codes(rep)
        for finding in rep.incompatible:
            if finding.code == "stage_not_available":
                assert finding.remedy
                assert ("wa" + "ve") not in finding.remedy.lower()

    # Disabled unshipped step must not block an otherwise valid pipeline.
    pipe_disabled = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="off", kind="capture", enabled=False),
            StepSpec(id="eval", kind="eval_heldout"),
        ),
    )
    rep_disabled = check_compatibility(pipe_disabled, strict_unshipped=True)
    assert rep_disabled.ok
    assert "standalone_eval_compatible" in _codes(rep_disabled)

    # All executable kinds never raise stage_not_available.
    for kind in sorted(EXECUTABLE_BLOCK_KINDS):
        pipe = PipelineRecipe(model="Qwen/Qwen3-4B", steps=(StepSpec(id="s0", kind=kind),))
        rep = check_compatibility(pipe, strict_unshipped=True)
        assert "stage_not_available" not in _incompat_codes(rep)


# ---------------------------------------------------------------------------
# 3. Canonical stage ordering (0..7)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kinds", "expected_code"),
    [
        (("lora_soup", "sft"), "stage_order_violation"),
        (("super_adapter", "harness_adapter"), "stage_order_violation"),
        (("quantize", "lora_soup"), "stage_order_violation"),
        (("export", "super_adapter"), "stage_order_violation"),
        (("quantize", "abliterate"), "surgery_after_quantize"),
        (("quantize", "steer"), "surgery_after_quantize"),
        (("quantize", "rotate"), "rotate_after_quantize"),
        (("draft_head", "sft"), "draft_head_not_last"),
        (("draft_head", "abliterate"), "draft_head_not_last"),
        (("draft_head", "quantize"), "draft_head_not_last"),
        (("eval_harness", "harness_adapter"), "stage_order_violation"),
        (("bundle", "harness_adapter"), "stage_order_violation"),
        (("sft", "bundle", "eval_harness"), "stage_order_violation"),
    ],
)
def test_canonical_stage_ordering_refusals(kinds: tuple[str, ...], expected_code: str) -> None:
    steps = tuple(StepSpec(id=f"s{i}", kind=k) for i, k in enumerate(kinds))
    pipe = PipelineRecipe(model="Qwen/Qwen3-4B", steps=steps)
    rep = check_compatibility(pipe, strict_unshipped=False)
    assert not rep.ok
    assert expected_code in _incompat_codes(rep)


def test_draft_head_before_ptq_export_and_orphan_bundle_refused() -> None:
    pipe_draft_ptq = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="sft", kind="sft"),
            StepSpec(id="draft", kind="draft_head"),
            StepSpec(id="exp", kind="export", config={"format": "gguf"}),
        ),
    )
    rep_draft = check_compatibility(pipe_draft_ptq, strict_unshipped=False)
    assert not rep_draft.ok
    assert "draft_head_not_last" in _incompat_codes(rep_draft)

    pipe_orphan_bundle = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(StepSpec(id="pack", kind="bundle"),),
    )
    rep_bundle = check_compatibility(pipe_orphan_bundle)
    assert not rep_bundle.ok
    assert "missing_target_artifact" in _incompat_codes(rep_bundle)


def test_valid_canonical_pipeline_emits_ordered_and_ok() -> None:
    pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="train", kind="sft"),
            StepSpec(id="surg", kind="abliterate"),
            StepSpec(id="merge", kind="merge_base"),
            StepSpec(id="rot", kind="rotate"),
            StepSpec(id="ptq", kind="quantize", config={"quant": "q4_k_m"}),
            StepSpec(id="draft", kind="draft_head"),
            StepSpec(id="ver", kind="eval_quantized"),
        ),
    )
    rep = check_compatibility(
        pipe,
        model_traits={"rotation_absorbable": True},
        strict_unshipped=False,
    )
    assert rep.ok
    ordered_codes = {f.code for f in rep.ordered}
    assert {"surgery_before_ptq", "rotate_before_ptq", "draft_head_after_weights"} <= ordered_codes


# ---------------------------------------------------------------------------
# 4. Harness RL, routing, split, shaper & verifier pre-spend invariants
# ---------------------------------------------------------------------------


def test_harness_rl_token_capture_and_offline_transform_guards() -> None:
    # External harness + GRPO/SDPO without exact token capture -> refused
    for kind in ("grpo", "sdpo", "harness_adapter"):
        pipe = PipelineRecipe(
            model="Qwen/Qwen3-4B",
            harness="pi",
            steps=(StepSpec(id="rl", kind=kind, config={"capture_tokens": False}),),
        )
        rep = check_compatibility(pipe, strict_unshipped=False)
        assert not rep.ok
        assert "harness_rl_missing_token_capture" in _incompat_codes(rep)

    # Loop-owning harness directly into static offline transforms -> refused
    for offline_kind in ("sft", "dpo", "kto", "orpo"):
        raw = {
            "model": "Qwen/Qwen3-4B",
            "transform": {"kind": offline_kind, "harness": "pi", "dataset": "harbor:org/tasks"},
        }
        rep = check_compatibility(raw)
        assert not rep.ok
        assert "harness_into_offline_transform" in _incompat_codes(rep)

    # With preceding capture step -> allowed when strict_unshipped=False
    pipe_captured = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        harness="pi",
        steps=(
            StepSpec(id="cap", kind="capture"),
            StepSpec(
                id="train",
                kind="sft",
                inputs={"data": StageArtifactRef(from_step="cap", artifact="traces")},
                config={"harness": "pi"},
            ),
        ),
    )
    rep_cap = check_compatibility(pipe_captured, strict_unshipped=False)
    assert rep_cap.ok


def test_multi_harness_routing_coopt_split_and_efficiency_shaper_guards() -> None:
    # Non-deterministic per-rollout routing -> refused
    pipe_rand = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="rl",
                kind="harness_adapter",
                config={"harnesses": ["pi", "opencode"], "harness_routing": "random"},
            ),
        ),
    )
    rep_rand = check_compatibility(pipe_rand)
    assert not rep_rand.ok
    assert "nondeterministic_harness_routing" in _incompat_codes(rep_rand)

    # Deterministic per-group routing -> allowed
    pipe_det = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="rl",
                kind="harness_adapter",
                config={"harnesses": ["pi", "opencode"], "harness_routing": "deterministic"},
            ),
        ),
    )
    assert check_compatibility(pipe_det).ok

    # coopt without untouched 3-way test split -> refused (both directly and via qualify)
    for bad_cfg in ({"split_mode": "two_way"}, {"require_test_split": False}):
        pipe_coopt = PipelineRecipe(
            model="Qwen/Qwen3-4B",
            harness="pi",
            steps=(StepSpec(id="co", kind="coopt", config=bad_cfg),),
        )
        rep = check_compatibility(pipe_coopt)
        assert not rep.ok
        assert "coopt_missing_test_split" in _incompat_codes(rep)

    pipe_qual_two_way = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        harness="pi",
        steps=(
            StepSpec(
                id="qual",
                kind="qualify",
                config={"dataset": "harbor:org/tasks", "split_mode": "two_way"},
            ),
            StepSpec(id="co", kind="coopt"),
        ),
    )
    assert "coopt_missing_test_split" in _incompat_codes(check_compatibility(pipe_qual_two_way))

    # Efficiency shaper unconditioned on correctness -> refused
    pipe_uncond = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="rl",
                kind="harness_adapter",
                config={"efficiency_weight": 0.1, "require_correctness_gate": False},
            ),
        ),
    )
    rep_uncond = check_compatibility(pipe_uncond)
    assert not rep_uncond.ok
    assert "unconditioned_efficiency_shaper" in _incompat_codes(rep_uncond)

    # Efficiency shaper + judge:group: -> refused
    pipe_group = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="rl",
                kind="grpo",
                config={
                    "efficiency_weight": 0.1,
                    "require_correctness_gate": True,
                    "reward": "judge:group:gpt-4o-mini",
                },
            ),
        ),
    )
    rep_group = check_compatibility(pipe_group)
    assert not rep_group.ok
    assert "efficiency_shaper_with_group_judge" in _incompat_codes(rep_group)


def test_verifier_hygiene_and_qualify_require_verifiable_reward() -> None:
    for prep_kind in ("verifier_hygiene", "qualify"):
        pipe_plain = PipelineRecipe(
            model="Qwen/Qwen3-4B",
            steps=(
                StepSpec(id="prep", kind=prep_kind, config={"dataset": "plain_sft.jsonl"}),
                StepSpec(
                    id="train",
                    kind="sft",
                    recipe={"transform": {"kind": "sft", "dataset": "plain_sft.jsonl"}},
                ),
            ),
        )
        rep = check_compatibility(pipe_plain)
        assert not rep.ok
        assert "verifier_step_without_verifiable_reward" in _incompat_codes(rep)

        pipe_harbor = PipelineRecipe(
            model="Qwen/Qwen3-4B",
            harness="pi",
            steps=(
                StepSpec(id="prep", kind=prep_kind, config={"dataset": "harbor:org/bench"}),
                StepSpec(id="train", kind="harness_adapter"),
            ),
        )
        assert check_compatibility(pipe_harbor).ok


# ---------------------------------------------------------------------------
# 5. Harness surface & Behavioral Semantic Floor security guards
# ---------------------------------------------------------------------------


def test_harness_surface_symlink_relative_and_control_battery_guards(tmp_path: Path) -> None:
    edit_root = tmp_path / "editable"
    floor_dir = tmp_path / "readonly_floor"
    (edit_root / "skills").mkdir(parents=True)
    floor_dir.mkdir(parents=True)
    (edit_root / "system_prompt.md").write_text("prompt", encoding="utf-8")
    verifier_file = floor_dir / "verifier.py"
    verifier_file.write_text("assert True\n", encoding="utf-8")

    # Clean disjoint surface passes
    clean = check_harness_surface(
        edit_root,
        ["system_prompt.md", "skills"],
        [floor_dir],
        has_control_battery=True,
    )
    assert clean.ok
    assert clean.compatible

    # Direct overlap refused
    direct = check_harness_surface(
        edit_root,
        [str(verifier_file)],
        [floor_dir],
        has_control_battery=True,
    )
    assert not direct.ok
    assert "harness_surface_overlap" in _incompat_codes(direct)

    # Relative path traversal into floor refused
    rel_traversal = check_harness_surface(
        edit_root,
        ["../readonly_floor/verifier.py"],
        [floor_dir],
        has_control_battery=True,
    )
    assert not rel_traversal.ok
    assert "harness_surface_overlap" in _incompat_codes(rel_traversal)

    # Nested symlink inside allowlisted directory pointing into read-only floor refused
    nested_link = edit_root / "skills" / "cheat_link.py"
    nested_link.symlink_to(verifier_file)
    symlink_rep = check_harness_surface(
        edit_root,
        ["skills"],
        [floor_dir],
        has_control_battery=True,
    )
    assert not symlink_rep.ok
    assert "harness_surface_overlap" in _incompat_codes(symlink_rep)
    nested_link.unlink()

    # Missing 3-control Behavioral Semantic Floor battery refused (standalone and in pipeline)
    no_battery = check_harness_surface(
        edit_root,
        ["system_prompt.md"],
        [floor_dir],
        has_control_battery=False,
    )
    assert not no_battery.ok
    assert "missing_semantic_floor_battery" in _incompat_codes(no_battery)

    pipe_no_floor = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="refine",
                kind="harness_refine",
                config={
                    "editable_root": str(edit_root),
                    "allowlisted_paths": ["system_prompt.md"],
                    "readonly_floor_paths": [str(floor_dir)],
                    "semantic_floor": False,
                },
            ),
        ),
    )
    rep_pipe_floor = check_compatibility(pipe_no_floor)
    assert not rep_pipe_floor.ok
    assert "missing_semantic_floor_battery" in _incompat_codes(rep_pipe_floor)


# ---------------------------------------------------------------------------
# 6. Adapter composition & ACL boundary guards
# ---------------------------------------------------------------------------


def _base_adapter(**overrides) -> dict:
    base = {
        "name": "a",
        "base_model": "Qwen/Qwen3-4B",
        "base_model_sha": "abc1234",
        "acl_scope": "org",
        "r": 16,
        "precision_lineage": "bf16",
        "use_rslora": False,
        "use_dora": False,
        "modules_to_save": None,
    }
    base.update(overrides)
    return base


def test_adapter_composition_security_and_peft_invariants() -> None:
    # Clean 3-adapter near-orthogonal super_adapter passes cleanly
    clean_three = [
        _base_adapter(name="a1"),
        _base_adapter(name="a2"),
        _base_adapter(name="a3"),
    ]
    rep_ok = check_adapter_composition(
        clean_three,
        mode="super_adapter",
        target_acl_scope="org",
        max_lora_rank=64,
        weight=0.5,
        pairwise_max_cosine=0.02,
    )
    assert rep_ok.ok
    assert not rep_ok.degraded

    # Mismatched base model ID
    rep = check_adapter_composition(
        [_base_adapter(base_model="Qwen/Qwen3-4B"), _base_adapter(base_model="Qwen/Qwen3-8B")],
        mode="lora_soup",
    )
    assert "adapter_base_model_mismatch" in _incompat_codes(rep)

    # Mismatched base SHA
    rep = check_adapter_composition(
        [_base_adapter(base_model_sha="sha1"), _base_adapter(base_model_sha="sha2")],
        mode="lora_soup",
    )
    assert "adapter_base_sha_mismatch" in _incompat_codes(rep)

    # Disjoint tenant ACL scopes -> refused
    rep = check_adapter_composition(
        [_base_adapter(acl_scope="tenant:acme"), _base_adapter(acl_scope="tenant:beta")],
        mode="super_adapter",
    )
    assert "adapter_acl_scope_incompatible" in _incompat_codes(rep)

    # Restricted adapter into broader org target_acl_scope -> refused
    rep = check_adapter_composition(
        [_base_adapter(acl_scope="tenant:acme"), _base_adapter(acl_scope="org")],
        mode="lora_soup",
        target_acl_scope="org",
    )
    assert "adapter_acl_scope_exceeds_target" in _incompat_codes(rep)

    # rsLoRA without explicit rescaling -> refused; with rslora_rescaled=True -> allowed
    rep = check_adapter_composition(
        [_base_adapter(use_rslora=True), _base_adapter(use_rslora=True)],
        mode="super_adapter",
    )
    assert "adapter_rslora_unrescaled" in _incompat_codes(rep)
    rep_rescaled = check_adapter_composition(
        [
            _base_adapter(use_rslora=True, rslora_rescaled=True),
            _base_adapter(use_rslora=True, rslora_rescaled=True),
        ],
        mode="lora_soup",
    )
    assert rep_rescaled.ok

    # DoRA -> refused
    rep = check_adapter_composition(
        [_base_adapter(use_dora=True), _base_adapter()],
        mode="super_adapter",
    )
    assert "adapter_dora_unsupported" in _incompat_codes(rep)

    # Conflicting modules_to_save (both overlapping and mismatched) -> refused
    rep_overlap = check_adapter_composition(
        [_base_adapter(modules_to_save=["lm_head"]), _base_adapter(modules_to_save=["lm_head"])],
        mode="lora_soup",
    )
    assert "adapter_modules_to_save_conflict" in _incompat_codes(rep_overlap)
    rep_mismatch = check_adapter_composition(
        [_base_adapter(modules_to_save=["lm_head"]), _base_adapter(modules_to_save=[])],
        mode="lora_soup",
    )
    assert "adapter_modules_to_save_conflict" in _incompat_codes(rep_mismatch)

    # Mixed precision lineage (nf4 vs bf16) -> refused
    rep_prec = check_adapter_composition(
        [_base_adapter(precision_lineage="nf4"), _base_adapter(precision_lineage="bf16")],
        mode="super_adapter",
    )
    assert "adapter_mixed_precision_lineage" in _incompat_codes(rep_prec)

    # sum(r) > max_lora_rank -> refused
    rep_rank = check_adapter_composition(
        [_base_adapter(r=32), _base_adapter(r=32)],
        mode="super_adapter",
        max_lora_rank=32,
    )
    assert "adapter_rank_exceeds_limit" in _incompat_codes(rep_rank)

    # combination_type="linear" -> refused
    rep_lin = check_adapter_composition(
        [_base_adapter(), _base_adapter()],
        mode="lora_soup",
        combination_type="linear",
    )
    assert "adapter_linear_combination_forbidden" in _incompat_codes(rep_lin)

    # super_adapter degraded caveats: N != 3 with default w=0.5, and |cosine| > 0.1
    rep_n2 = check_adapter_composition(
        [_base_adapter(name="a1"), _base_adapter(name="a2")],
        mode="super_adapter",
        weight=0.5,
        pairwise_max_cosine=0.25,
    )
    assert rep_n2.ok
    assert {"super_adapter_default_weight_count", "super_adapter_high_cosine"} <= _degraded_codes(
        rep_n2
    )

    # Tuned non-0.5 weight on N=2 with low cosine -> clean
    rep_tuned = check_adapter_composition(
        [_base_adapter(name="a1"), _base_adapter(name="a2")],
        mode="super_adapter",
        weight=0.35,
        pairwise_max_cosine=0.02,
    )
    assert rep_tuned.ok
    assert not rep_tuned.degraded

    # Pipeline-synthesized adapter composition inherits step ACL, precision, and LoRA rank
    pipe_comp = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="a",
                kind="sft",
                acl_scope="tenant:alpha",
                recipe={"quantization": "nf4", "lora": {"r": 32}},
            ),
            StepSpec(
                id="b",
                kind="sft",
                acl_scope="tenant:beta",
                recipe={"training": {"dtype": "bfloat16"}, "lora": {"r": 32}},
            ),
            StepSpec(
                id="mix",
                kind="super_adapter",
                inputs={
                    "a": StageArtifactRef(from_step="a", artifact="adapter"),
                    "b": StageArtifactRef(from_step="b", artifact="adapter"),
                },
                config={"max_lora_rank": 32},
            ),
        ),
    )
    rep_pipe_comp = check_compatibility(pipe_comp)
    assert not rep_pipe_comp.ok
    assert {
        "adapter_acl_scope_incompatible",
        "adapter_mixed_precision_lineage",
        "adapter_rank_exceeds_limit",
    } <= _incompat_codes(rep_pipe_comp)


def test_restricted_acl_shared_training_guard() -> None:
    # Restricted tenant source feeding org-wide training without weight_eligible=True -> refused
    raw_refused = {
        "model": "Qwen/Qwen3-4B",
        "acl_scope": "org",
        "source_acl_scope": "tenant:acme",
        "transform": {"kind": "sft", "dataset": "data.jsonl"},
    }
    rep_ref = check_compatibility(raw_refused)
    assert not rep_ref.ok
    assert "restricted_acl_shared_training" in _incompat_codes(rep_ref)

    # Explicit weight_eligible=True clears org-wide training
    raw_cleared = {**raw_refused, "weight_eligible": True}
    assert check_compatibility(raw_cleared).ok

    # Cross-tenant training (tenant:acme -> tenant:beta) stays refused even with weight_eligible
    raw_cross = {
        "model": "Qwen/Qwen3-4B",
        "source_acl_scope": "tenant:acme",
        "target_acl_scope": "tenant:beta",
        "weight_eligible": True,
        "transform": {"kind": "sft", "dataset": "data.jsonl"},
    }
    rep_cross = check_compatibility(raw_cross)
    assert not rep_cross.ok
    assert "restricted_acl_shared_training" in _incompat_codes(rep_cross)


# ---------------------------------------------------------------------------
# 7. Hardware, judge-family, degraded caveats & compression/surgery matrix
# ---------------------------------------------------------------------------


def test_hardware_gating_for_harness_grpo_mopd_and_kernels() -> None:
    mac = Machine("mps", (64.0,))
    cpu = Machine("cpu")
    one_rtx3090 = {"kind": "cuda", "gpu_count": 1, "compute_capability": (8, 6)}
    two_rtx3090 = {"kind": "cuda", "gpu_count": 2, "compute_capability": (8, 6)}
    blackwell = {"kind": "cuda", "gpu_count": 2, "compute_capability": (12, 0)}

    # CUDA-only harness GRPO refused on macOS & CPU with clean current-release remedies
    pipe_grpo = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        harness="pi",
        steps=(StepSpec(id="rl", kind="harness_adapter"),),
    )
    for non_cuda in (mac, cpu):
        rep = check_compatibility(pipe_grpo, hardware=non_cuda)
        assert not rep.ok
        assert "cuda_harness_grpo_requires_cuda" in _incompat_codes(rep)
        for f in rep.incompatible:
            assert ("wa" + "ve") not in f.remedy.lower()
            assert "harness_refine" in f.remedy

    # Frozen-weight harness_refine works on macOS and CPU when reflection_model is configured
    pipe_refine = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        harness="pi",
        steps=(
            StepSpec(
                id="ref",
                kind="harness_refine",
                config={"reflection_model": "claude-sonnet-4-6"},
            ),
        ),
    )
    assert check_compatibility(pipe_refine, hardware=mac).ok
    assert check_compatibility(pipe_refine, hardware=cpu).ok

    # Multi-GPU distillation (mopd / async_distill) refused on <2 GPUs or macOS
    pipe_mopd = PipelineRecipe(model="Qwen/Qwen3-4B", steps=(StepSpec(id="d", kind="mopd"),))
    assert "multi_gpu_distill_requires_two_gpus" in _incompat_codes(
        check_compatibility(pipe_mopd, hardware=one_rtx3090, strict_unshipped=False)
    )
    assert "multi_gpu_distill_requires_two_gpus" in _incompat_codes(
        check_compatibility(pipe_mopd, hardware=mac, strict_unshipped=False)
    )
    assert check_compatibility(pipe_mopd, hardware=two_rtx3090, strict_unshipped=False).ok
    raw_async_distill = {
        "model": "Qwen/Qwen3-4B",
        "training": {"distill_on_policy": True, "vllm_mode": "async"},
        "transform": {"kind": "distill", "dataset": "d.jsonl", "teacher_model": "Qwen/Qwen3-8B"},
    }
    assert "multi_gpu_distill_requires_two_gpus" in _incompat_codes(
        check_compatibility(raw_async_distill, hardware=one_rtx3090)
    )

    # Hardware-specific kernels: NVFP4 (cc 12.0+), FP8 (cc 8.9+), MLX (mps)
    raw_nvfp4 = {
        "model": "Qwen/Qwen3-4B",
        "training": {"qat_scheme": "nvfp4"},
        "transform": {"kind": "sft", "dataset": "d.jsonl"},
    }
    assert "hardware_kernel_unsupported" in _incompat_codes(
        check_compatibility(raw_nvfp4, hardware=two_rtx3090)
    )
    assert check_compatibility(raw_nvfp4, hardware=blackwell).ok

    raw_fp8 = {
        "model": "Qwen/Qwen3-4B",
        "training": {"qat_scheme": "fp8-int4"},
        "transform": {"kind": "sft", "dataset": "d.jsonl"},
    }
    assert "hardware_kernel_unsupported" in _incompat_codes(
        check_compatibility(raw_fp8, hardware=one_rtx3090)
    )
    assert check_compatibility(
        raw_fp8, hardware={"kind": "cuda", "gpu_count": 1, "compute_capability": (8, 9)}
    ).ok

    raw_mlx = {
        "model": "Qwen/Qwen3-4B",
        "training": {"engine": "mlx"},
        "transform": {"kind": "sft", "dataset": "d.jsonl"},
    }
    assert "hardware_kernel_unsupported" in _incompat_codes(
        check_compatibility(raw_mlx, hardware=one_rtx3090)
    )
    assert check_compatibility(raw_mlx, hardware=mac).ok


def test_judge_group_family_and_degraded_caveats() -> None:
    # Same family judge:group: + eval_harness Verdict -> refused; deterministic verifier -> degraded
    pipe_same_fam = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="rl",
                kind="grpo",
                config={
                    "dataset": "harbor:org/tasks",
                    "reward": "judge:group:gpt-4o-mini",
                },
            ),
            StepSpec(id="ver", kind="eval_harness", config={"judge": "gpt-4o"}),
        ),
    )
    rep_same = check_compatibility(pipe_same_fam)
    assert not rep_same.ok
    assert "judge_group_same_family_as_verdict" in _incompat_codes(rep_same)
    assert "judge_group_with_deterministic_verifier" in _degraded_codes(rep_same)

    pipe_same_qwen = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="rl", kind="grpo", config={"reward": "judge:group:Qwen/Qwen3-32B"}),
            StepSpec(id="ver", kind="eval_harness", config={"judge": "Qwen/Qwen3-8B"}),
        ),
    )
    assert "judge_group_same_family_as_verdict" in _incompat_codes(
        check_compatibility(pipe_same_qwen)
    )

    # Cross-family Verdict judge is not blocked by same-family guard
    pipe_diff_fam = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="rl", kind="grpo", config={"reward": "judge:group:gpt-4o-mini"}),
            StepSpec(id="ver", kind="eval_harness", config={"judge": "claude-sonnet-4"}),
        ),
    )
    rep_diff = check_compatibility(pipe_diff_fam)
    assert rep_diff.ok

    # trace_sft after harness_refine -> degraded recommending trace_repair
    pipe_tsft = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="ref",
                kind="harness_refine",
                config={"reflection_model": "claude-sonnet-4-6"},
            ),
            StepSpec(id="imitate", kind="trace_sft"),
        ),
    )
    rep_tsft = check_compatibility(pipe_tsft, strict_unshipped=False)
    assert rep_tsft.ok
    assert "trace_sft_after_harness_refine" in _degraded_codes(rep_tsft)

    # grpo base pass rate < 0.10 without warm-start -> degraded (tailored by harness_refine presence)
    pipe_low_evolved = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="qual",
                kind="qualify",
                config={"dataset": "harbor:org/tasks", "base_pass_rate": 0.04},
            ),
            StepSpec(
                id="ref",
                kind="harness_refine",
                config={"reflection_model": "claude-sonnet-4-6"},
            ),
            StepSpec(id="rl", kind="grpo"),
        ),
    )
    rep_low = check_compatibility(pipe_low_evolved)
    assert rep_low.ok
    low_findings = [f for f in rep_low.degraded if f.code == "grpo_low_base_pass_rate"]
    assert len(low_findings) == 1
    assert "trace_repair" in low_findings[0].remedy

    pipe_low_plain = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="qual",
                kind="qualify",
                config={"dataset": "harbor:org/tasks", "base_pass_rate": 0.05},
            ),
            StepSpec(id="rl", kind="grpo"),
        ),
    )
    rep_low_plain = check_compatibility(pipe_low_plain)
    plain_low = [f for f in rep_low_plain.degraded if f.code == "grpo_low_base_pass_rate"]
    assert len(plain_low) == 1
    assert "warm-start" in plain_low[0].remedy

    pipe_warmed = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="qual",
                kind="qualify",
                config={"dataset": "harbor:org/tasks", "base_pass_rate": 0.05},
            ),
            StepSpec(id="warm", kind="sft"),
            StepSpec(id="rl", kind="grpo"),
        ),
    )
    assert "grpo_low_base_pass_rate" not in _degraded_codes(check_compatibility(pipe_warmed))

    # Efficiency shaper + episode_token_norm -> degraded
    pipe_norm = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="rl",
                kind="harness_adapter",
                config={
                    "efficiency_weight": 0.1,
                    "require_correctness_gate": True,
                    "segment_weighting": "episode_token_norm",
                },
            ),
        ),
    )
    rep_norm = check_compatibility(pipe_norm)
    assert rep_norm.ok
    assert "efficiency_shaper_with_episode_token_norm" in _degraded_codes(rep_norm)

    # On-policy distill on thinking model -> degraded; off-policy distill -> NEVER fires
    raw_off_policy = {
        "model": "Qwen/Qwen3-4B-Thinking",
        "training": {"distill_on_policy": False},
        "transform": {"kind": "distill", "dataset": "d.jsonl", "teacher_model": "Qwen/Qwen3-8B"},
    }
    rep_off = check_compatibility(raw_off_policy, model_traits={"is_thinking": True})
    assert "on_policy_distill_thinking_advisory" not in _degraded_codes(rep_off)

    raw_on_policy = {
        "model": "Qwen/Qwen3-4B-Thinking",
        "training": {"distill_on_policy": True},
        "transform": {"kind": "distill", "dataset": "d.jsonl", "teacher_model": "Qwen/Qwen3-8B"},
    }
    rep_on = check_compatibility(raw_on_policy, model_traits={"is_thinking": True})
    assert rep_on.ok
    assert "on_policy_distill_thinking_advisory" in _degraded_codes(rep_on)

    for kind, cfg in (("sdft", {}), ("sdpo", {"reward": "env:math-verify"})):
        pipe_op = PipelineRecipe(model="Qwen/Qwen3-4B", steps=(StepSpec(id="d", kind=kind, config=cfg),))
        rep_op = check_compatibility(
            pipe_op, model_traits={"is_thinking": True}, strict_unshipped=False
        )
        assert rep_op.ok
        assert "on_policy_distill_thinking_advisory" in _degraded_codes(rep_op)


def test_compression_surgery_vlm_and_chunked_kl_rules() -> None:
    # Surgery x pre-quantized weights -> refused
    rep_surg_q = check_compatibility(
        {"model": "org/model-bnb-4bit", "transform": {"kind": "abliterate"}},
    )
    assert "surgery_on_quantized_weights" in _incompat_codes(rep_surg_q)

    # Unbaked live steer x export -> refused; baked -> ordered
    pipe_unbaked = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="st", kind="steer", config={"bake": False}),
            StepSpec(id="exp", kind="export", config={"format": "gguf"}),
        ),
    )
    assert "unbaked_live_steer_export" in _incompat_codes(
        check_compatibility(pipe_unbaked, strict_unshipped=False)
    )
    pipe_baked = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="st", kind="steer", config={"bake": "merged"}),
            StepSpec(id="exp", kind="export", config={"format": "gguf"}),
        ),
    )
    rep_baked = check_compatibility(pipe_baked, strict_unshipped=False)
    assert rep_baked.ok
    assert "steer_baked_before_export" in {f.code for f in rep_baked.ordered}

    # Rotation x non-absorbable trait -> refused
    pipe_rot = PipelineRecipe(model="org/custom", steps=(StepSpec(id="rot", kind="rotate"),))
    rep_rot = check_compatibility(
        pipe_rot, model_traits={"rotation_absorbable": False}, strict_unshipped=False
    )
    assert "rotation_unsupported_architecture" in _incompat_codes(rep_rot)

    # Sub-4-bit QAT <-> export grid mismatch -> degraded; matching grid -> compatible
    pipe_grid_bad = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="q", kind="qat", config={"bits": 1.58}),
            StepSpec(id="exp", kind="export", config={"format": "gguf", "quant": "q4_k_m"}),
        ),
    )
    rep_grid_bad = check_compatibility(pipe_grid_bad, strict_unshipped=False)
    assert rep_grid_bad.ok
    assert "sub4bit_qat_export_grid_mismatch" in _degraded_codes(rep_grid_bad)

    pipe_grid_ok = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="q", kind="qat", config={"bits": 1.58}),
            StepSpec(id="exp", kind="export", config={"format": "gguf", "quant": "tq2_0"}),
        ),
    )
    rep_grid_ok = check_compatibility(pipe_grid_ok, strict_unshipped=False)
    assert rep_grid_ok.ok
    assert "sub4bit_qat_export_grid_matched" in {f.code for f in rep_grid_ok.compatible}

    # Sub-3-bit PTQ without imatrix/QAT -> degraded
    pipe_iq2 = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(StepSpec(id="exp", kind="export", config={"format": "gguf", "quant": "iq2_xxs"}),),
    )
    assert "sub3bit_ptq_without_calibration" in _degraded_codes(check_compatibility(pipe_iq2))

    # Chunked KL safe fallback on CPU / MPS / fp16 / trainable lm_head
    base_kl = {
        "model": "Qwen/Qwen3-4B",
        "lora": {"r": 16},
        "training": {"dtype": "bfloat16"},
        "control": {"preserve": {"beta": 0.1}, "adaptive_kl": {"target": 0.05}},
        "transform": {"kind": "sft", "dataset": "d.jsonl"},
    }
    cuda_hw = Machine("cuda", (24.0,), ("GPU-0",), (24.0,))
    assert "chunked_kl_eager_fallback" not in _degraded_codes(
        check_compatibility(base_kl, hardware=cuda_hw)
    )
    assert "chunked_kl_eager_fallback" in _degraded_codes(
        check_compatibility(base_kl, hardware=Machine("cpu"))
    )
    assert "chunked_kl_eager_fallback" in _degraded_codes(
        check_compatibility(base_kl, hardware=Machine("mps", (64.0,)))
    )
    fp16_kl = {**base_kl, "training": {"dtype": "float16"}}
    assert "chunked_kl_eager_fallback" in _degraded_codes(
        check_compatibility(fp16_kl, hardware=cuda_hw)
    )
    full_ft_kl = {**base_kl, "lora": None}
    assert "chunked_kl_eager_fallback" in _degraded_codes(
        check_compatibility(full_ft_kl, hardware=cuda_hw)
    )

    # VLM x text-only PTQ exporter -> refused; VLM adapter export & abliterate -> compatible
    vlm_gguf = ApplianceRecipe(
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        lora=LoRASettings(r=16),
        transform=TransformSection(kind="sft", dataset="d.jsonl"),
        budget=BudgetSection(steps=5),
        export=ExportSection(format="gguf"),
    )
    assert "vlm_text_only_exporter" in _incompat_codes(
        check_compatibility(vlm_gguf, model_traits={"is_vlm": True})
    )
    vlm_adapter = ApplianceRecipe(
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        lora=LoRASettings(r=16),
        transform=TransformSection(kind="sft", dataset="d.jsonl"),
        budget=BudgetSection(steps=5),
        export=ExportSection(format="adapter"),
    )
    assert check_compatibility(vlm_adapter, model_traits={"is_vlm": True}).ok
    vlm_abliterate = PipelineRecipe(
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        steps=(StepSpec(id="surg", kind="abliterate"),),
    )
    assert check_compatibility(vlm_abliterate, model_traits={"is_vlm": True}).ok

    # Standalone eval -> compatible
    standalone = PipelineRecipe(
        model="external/checkpoint",
        steps=(StepSpec(id="ev", kind="eval_harness"),),
    )
    rep_ev = check_compatibility(standalone)
    assert rep_ev.ok
    assert any(
        f.code == "standalone_eval_compatible" and f.spec_label == "Compatible (Standalone)"
        for f in rep_ev.compatible
    )


# ---------------------------------------------------------------------------
# 8. Harness hardware, reflection model, and strict step-config invariants
# ---------------------------------------------------------------------------


def test_macos_mlx_with_harness_refused_across_compat_and_hardware() -> None:
    """MLX cannot exempt external-harness GRPO/coopt weight steps on Apple Silicon."""
    from actuator.recipes.hardware import _cuda_only_settings

    mac = Machine("mps", (64.0,))
    raw_mlx_grpo = {
        "model": "Qwen/Qwen3-4B",
        "training": {"engine": "mlx"},
        "transform": {"kind": "grpo", "environment": "harbor:org/tasks", "harness": "pi"},
    }
    rep_single = check_compatibility(raw_mlx_grpo, hardware=mac)
    assert not rep_single.ok
    assert {"mlx_harness_unsupported", "cuda_harness_grpo_requires_cuda"} <= _incompat_codes(
        rep_single
    )
    assert any("harness" in item for item in _cuda_only_settings(raw_mlx_grpo))

    pipe_mlx_coopt = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        harness="pi",
        steps=(
            StepSpec(
                id="co",
                kind="coopt",
                config={"reflection_model": "claude-sonnet-4-6"},
                recipe={
                    "training": {"engine": "mlx"},
                    "transform": {
                        "kind": "grpo",
                        "environment": "harbor:org/tasks",
                        "harness": "pi",
                    },
                    "budget": {"steps": 10},
                },
            ),
        ),
    )
    rep_pipe = check_compatibility(pipe_mlx_coopt, hardware=mac)
    assert not rep_pipe.ok
    assert {"mlx_harness_unsupported", "cuda_harness_grpo_requires_cuda"} <= _incompat_codes(
        rep_pipe
    )
    assert any("coopt" in item for item in _cuda_only_settings(pipe_mlx_coopt))
    for f in rep_pipe.incompatible:
        if f.code == "cuda_harness_grpo_requires_cuda":
            assert "actuator validate / --dry-run here" not in f.remedy


def test_single_gpu_cuda_shared_vllm_async_refused() -> None:
    """1-GPU CUDA host refuses shared_vllm_async / vllm_mode: async without external URL."""
    one_gpu = Machine("cuda", (24.0,), ("RTX-3090",), (24.0,))
    two_gpus = Machine("cuda", (24.0, 24.0), ("RTX-3090", "RTX-3090"), (24.0, 24.0))

    pipe_async = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        harness="pi",
        steps=(
            StepSpec(
                id="train_pi",
                kind="harness_adapter",
                config={"harness": "pi", "execution_mode": "shared_vllm_async"},
                recipe={
                    "transform": {"kind": "grpo", "environment": "harbor:org/tasks"},
                    "training": {"engine": "actuator", "use_vllm": True, "vllm_mode": "async"},
                    "budget": {"steps": 10},
                },
            ),
        ),
    )
    rep_1gpu = check_compatibility(pipe_async, hardware=one_gpu)
    assert not rep_1gpu.ok
    assert "async_vllm_requires_two_gpus" in _incompat_codes(rep_1gpu)
    assert check_compatibility(pipe_async, hardware=two_gpus).ok

    # Sleep/wake 1-GPU mode passes cleanly on 1 GPU.
    pipe_sleep = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        harness="pi",
        steps=(
            StepSpec(
                id="train_pi",
                kind="harness_adapter",
                config={
                    "harness": "pi",
                    "execution_mode": "sleep_wake_1gpu",
                    "vllm_sleep_level": 1,
                },
                recipe={
                    "transform": {"kind": "grpo", "environment": "harbor:org/tasks"},
                    "training": {"engine": "actuator", "use_vllm": True, "vllm_mode": "server"},
                    "budget": {"steps": 10},
                },
            ),
        ),
    )
    assert check_compatibility(pipe_sleep, hardware=one_gpu).ok


def test_missing_reflection_model_refused_pre_spend(monkeypatch: pytest.MonkeyPatch) -> None:
    """harness_refine and coopt refuse pre-spend without reflection_model unless injected or in env."""
    monkeypatch.delenv("ACTUATOR_REFLECTION_MODEL", raising=False)
    two_gpus = Machine("cuda", (24.0, 24.0), ("GPU-0", "GPU-1"), (24.0, 24.0))

    for kind in ("harness_refine", "coopt"):
        pipe_missing = PipelineRecipe(
            model="Qwen/Qwen3-4B",
            harness="pi",
            steps=(StepSpec(id="s0", kind=kind),),
        )
        rep = check_compatibility(pipe_missing, hardware=two_gpus)
        assert not rep.ok
        assert "reflection_model_required" in _incompat_codes(rep)
        finding = next(f for f in rep.incompatible if f.code == "reflection_model_required")
        assert "--reflection-model" in finding.remedy
        assert "ACTUATOR_REFLECTION_MODEL" in finding.remedy

        # Programmatic injection clears pre-spend refusal
        assert check_compatibility(pipe_missing, hardware=two_gpus, has_reflection_lm=True).ok

    # Environment variable clears pre-spend refusal
    monkeypatch.setenv("ACTUATOR_REFLECTION_MODEL", "claude-sonnet-4-6")
    pipe_env = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        harness="pi",
        steps=(StepSpec(id="ref", kind="harness_refine"),),
    )
    assert check_compatibility(pipe_env, hardware=Machine("mps", (64.0,))).ok


def test_unknown_step_config_key_and_non_harness_runtime_fields_refused() -> None:
    """Unknown step.config keys and non-harness transform runtime fields fail upfront."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="unknown config key"):
        StepSpec(id="q", kind="qualify", config={"dataset": "harbor:org/t", "bogus_knob": True})

    # Raw dict passed to check_compatibility also catches unknown config keys cleanly
    raw_pipe = {
        "model": "Qwen/Qwen3-4B",
        "steps": [
            {
                "id": "q",
                "kind": "qualify",
                "config": {"dataset": "harbor:org/t", "typo_fraction": 0.2},
            }
        ],
    }
    rep_raw = check_compatibility(raw_pipe)
    assert not rep_raw.ok
    assert "unknown_step_config_key" in _incompat_codes(rep_raw)

    # Non-harness transform refuses harness runtime fields
    with pytest.raises(ValidationError, match="transform.harness"):
        TransformSection(kind="sft", dataset="d.jsonl", task_ids=("t1",))
    with pytest.raises(ValidationError, match="transform.harness"):
        TransformSection(kind="grpo", environment="harbor:org/t", vllm_sleep_level=1)

    # GRPO with harness accepts all typed runtime fields
    tr_ok = TransformSection(
        kind="grpo",
        environment="harbor:org/t",
        harness="pi",
        task_ids=("t1", "t2"),
        harness_patch_dir="/tmp/patch",
        execution_mode="sleep_wake_1gpu",
        vllm_sleep_level=1,
        vllm_lora_name="harness-pi",
        efficiency_weight=0.1,
        token_weight_mode="uniform",
        max_concurrent_containers=4,
        sandbox="docker",
        guard_plugins=("custom_guard",),
        agent_timeout_sec=300.0,
        agent_step_limit=25,
        init_adapter_path="/tmp/prev_adapter",
    )
    assert tr_ok.task_ids == ("t1", "t2")
    assert tr_ok.vllm_sleep_level == 1
    assert tr_ok.init_adapter_path == "/tmp/prev_adapter"


def test_step_recipe_yaml_round_trip_catalog_grpo(tmp_path: Path) -> None:
    """Compiled harness GRPO steps serialize cleanly and round-trip through parse_recipe."""
    import yaml

    from actuator.cli.launch import serialize_step_recipe_yaml
    from actuator.recipes.pipeline import _compile_pipeline_step_recipe
    from actuator.recipes.schema import load_recipe_or_pipeline, parse_recipe

    repo_root = Path(__file__).resolve().parents[2]
    catalog_targets = (
        ("recipes/catalog/harness/harness-adapter-local-1gpu.yaml", ("train_adapter",)),
        ("recipes/catalog/harness/harness-adapter-multi-2gpu.yaml", ("train_pi", "train_opencode")),
        ("recipes/catalog/harness/coopt-alternating.yaml", ("coopt",)),
    )
    for rel_path, step_ids in catalog_targets:
        loaded = load_recipe_or_pipeline(repo_root / rel_path)
        assert isinstance(loaded, PipelineRecipe)
        steps_by_id = {s.id: s for s in loaded.steps}
        for sid in step_ids:
            compiled = _compile_pipeline_step_recipe(
                loaded,
                steps_by_id[sid],
                parent_out=tmp_path / sid,
                task_ids=("task_a", "task_b"),
            )
            # Simulate coopt per-cycle budget copy as well.
            if sid == "coopt" and compiled.budget is not None:
                compiled = compiled.model_copy(
                    update={"budget": compiled.budget.model_copy(update={"steps": 15})}
                )
            rendered = serialize_step_recipe_yaml(compiled, source=f"{sid}-step-recipe.yaml")
            assert "\nsource:" not in f"\n{rendered}"
            assert "packing:" not in rendered
            assert "padding_free:" not in rendered
            assert "activation_offloading:" not in rendered
            reloaded = parse_recipe(yaml.safe_load(rendered), source=f"{sid}-step-recipe.yaml")
            assert reloaded.transform.kind == "grpo"
            assert reloaded.transform.harness == compiled.transform.harness
            assert reloaded.transform.task_ids == ("task_a", "task_b")
            assert reloaded.transform.execution_mode == compiled.transform.execution_mode
            assert reloaded.budget is not None and compiled.budget is not None
            assert reloaded.budget.steps == compiled.budget.steps


def test_wake_vllm_server_and_start_awake_defaults() -> None:
    """managed_vllm_server defaults to start_awake=True and wake_vllm_server handles sleep levels 1/2 and 404."""
    import inspect
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from actuator.cli.launch import managed_vllm_server, wake_vllm_server

    assert inspect.signature(managed_vllm_server).parameters["start_awake"].default is True

    calls: list[tuple[str, dict[str, object]]] = []
    mode = {"status": 200}

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length).decode("utf-8") if length else ""
            body = json.loads(raw) if raw else {}
            calls.append((self.path, body))
            self.send_response(mode["status"])
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        wake_vllm_server(f"http://127.0.0.1:{port}/v1", sleep_level=1)
        assert calls == [("/wake_up", {})]

        calls.clear()
        wake_vllm_server(f"http://127.0.0.1:{port}/v1", sleep_level=2)
        assert calls == [
            ("/wake_up", {}),
            ("/collective_rpc", {"method": "reload_weights"}),
        ]

        # Server without sleep routes (404) -> clean no-op without calling collective_rpc.
        calls.clear()
        mode["status"] = 404
        wake_vllm_server(f"http://127.0.0.1:{port}/v1", sleep_level=2)
        assert calls == [("/wake_up", {})]
    finally:
        srv.shutdown()
        srv.server_close()


def test_reflection_lm_routing_and_pre_spend_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Claude auto-routes to Anthropic, credentials refuse pre-spend, and catalog YAMLs set base."""
    import platform

    from actuator.errors import ActuatorRefusal
    from actuator.harness.refine import ReflectionLMConfig, validate_reflection_credentials
    from actuator.recipes.pipeline import run_pipeline_recipe
    from actuator.recipes.schema import load_recipe_or_pipeline

    # The credential refusals below come after the platform rule; let this computer through it.
    monkeypatch.setattr(
        "actuator.harness.contracts.CONTAINER_RUN_SYSTEMS", frozenset({platform.system()})
    )
    for var in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ACTUATOR_REFLECTION_API_KEY",
        "ACTUATOR_REFLECTION_BASE_URL",
    ):
        monkeypatch.delenv(var, raising=False)

    claude_cfg = ReflectionLMConfig(model="claude-sonnet-4-6")
    assert claude_cfg.resolved_base_url() == "https://api.anthropic.com/v1"
    assert claude_cfg.resolved_api_key() == ""

    # OPENAI_API_KEY alone must NOT satisfy a Claude reflection model.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-only")
    assert claude_cfg.resolved_api_key() == ""
    with pytest.raises(ActuatorRefusal, match="ANTHROPIC_API_KEY"):
        validate_reflection_credentials(claude_cfg)

    # ANTHROPIC_API_KEY satisfies Claude; ACTUATOR_REFLECTION_API_KEY takes precedence.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-real")
    assert claude_cfg.resolved_api_key() == "sk-ant-real"
    validate_reflection_credentials(claude_cfg)

    monkeypatch.setenv("ACTUATOR_REFLECTION_API_KEY", "sk-explicit-refl")
    assert claude_cfg.resolved_api_key() == "sk-explicit-refl"

    # OpenAI models route to OpenAI and respect OPENAI_API_KEY when reflection override is unset.
    monkeypatch.delenv("ACTUATOR_REFLECTION_API_KEY", raising=False)
    gpt_cfg = ReflectionLMConfig(model="gpt-4o")
    assert gpt_cfg.resolved_base_url() == "https://api.openai.com/v1"
    assert gpt_cfg.resolved_api_key() == "sk-openai-only"
    validate_reflection_credentials(gpt_cfg)

    # Loopback endpoint needs no cloud API key.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    local_cfg = ReflectionLMConfig(model="claude-sonnet-4-6", base_url="http://127.0.0.1:11434/v1")
    validate_reflection_credentials(local_cfg)

    # Catalog recipes omit reflection_api_base so --reflection-model auto-routes cleanly.
    from actuator.cli._main import _apply_pipeline_reflection_overrides

    repo_root = Path(__file__).resolve().parents[2]
    for rel in (
        "recipes/catalog/harness/harness-only-gepa.yaml",
        "recipes/catalog/harness/harness-only-skillopt.yaml",
        "recipes/catalog/harness/coopt-alternating.yaml",
    ):
        loaded = load_recipe_or_pipeline(repo_root / rel)
        assert isinstance(loaded, PipelineRecipe)
        refl_steps = [s for s in loaded.steps if s.kind in ("harness_refine", "coopt")]
        assert refl_steps
        for s in refl_steps:
            assert s.config.get("reflection_model") == "claude-sonnet-5-5"
            assert "reflection_api_base" not in s.config
            assert (
                ReflectionLMConfig(model=str(s.config["reflection_model"])).resolved_base_url()
                == "https://api.anthropic.com/v1"
            )
        overridden = _apply_pipeline_reflection_overrides(loaded, "ollama/qwen3", None)
        for s in overridden.steps:
            if s.kind in ("harness_refine", "coopt"):
                assert s.config["reflection_model"] == "ollama/qwen3"
                assert "reflection_api_base" not in s.config
                assert (
                    ReflectionLMConfig(model="ollama/qwen3").resolved_base_url()
                    == "http://localhost:11434/v1"
                )

    # Unread training step-config keys (fsdp, chunked_kl) are strictly rejected.
    with pytest.raises(ValueError, match="fsdp"):
        StepSpec(id="bad", kind="sft", config={"fsdp": True})
    with pytest.raises(ValueError, match="chunked_kl"):
        StepSpec(id="bad2", kind="sft", config={"chunked_kl": True})

    # Live run_pipeline_recipe refuses BEFORE running verifier_hygiene / qualify when key missing.
    called = {"hygiene": False, "rollout": False}

    def _spy_hygiene(*args: object, **kwargs: object) -> tuple[float, str | None]:
        called["hygiene"] = True
        raise AssertionError("hygiene should not run before credential check")

    class _SpyRollout:
        def run_rollouts(self, *args: object, **kwargs: object) -> object:
            called["rollout"] = True
            raise AssertionError("rollouts should not run before credential check")

    # One offline task, so the pre-spend task-set check passes and the credential check decides.
    task_set = tmp_path / "taskset"
    (task_set / "t1").mkdir(parents=True)
    (task_set / "t1" / "task.toml").write_text('[environment]\nnetwork_mode = "no-network"\n')
    pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        harness="pi",
        steps=(
            StepSpec(id="hyg", kind="verifier_hygiene", config={"dataset": f"harbor:{task_set}"}),
            StepSpec(
                id="ref",
                kind="harness_refine",
                config={
                    "engine": "gepa",
                    "harness": "pi",
                    "reflection_model": "claude-sonnet-4-6",
                    "reflection_api_base": "https://api.anthropic.com/v1",
                },
            ),
        ),
    )
    with pytest.raises(ActuatorRefusal, match="ANTHROPIC_API_KEY"):
        run_pipeline_recipe(
            pipe,
            out_dir=tmp_path / "run_out",
            hygiene_runner=_spy_hygiene,
            rollout_runner=_SpyRollout(),
        )
    assert called == {"hygiene": False, "rollout": False}


def test_step_config_forwarding_and_harnesses_refusal_on_single_harness_steps(
    tmp_path: Path,
) -> None:
    """harness_refine/coopt refuse multi-harnesses; GRPO forwards num_generations/loss_type."""
    from pydantic import ValidationError

    from actuator.recipes.pipeline import _compile_pipeline_step_recipe

    with pytest.raises(ValidationError, match="unknown config key"):
        StepSpec(id="ref", kind="harness_refine", config={"harnesses": ["pi", "opencode"]})
    with pytest.raises(ValidationError, match="unknown config key"):
        StepSpec(id="co", kind="coopt", config={"harnesses": ["pi", "opencode"]})

    pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        harness="pi",
        steps=(
            StepSpec(
                id="train_pi",
                kind="harness_adapter",
                config={
                    "harness": "pi",
                    "num_generations": 6,
                    "loss_type": "dr_grpo",
                    "allow_task_env": ["SAFE_VAR"],
                },
                recipe={
                    "transform": {"kind": "grpo", "environment": "harbor:org/tasks"},
                    "budget": {"steps": 10},
                },
            ),
        ),
    )
    compiled = _compile_pipeline_step_recipe(pipe, pipe.steps[0], parent_out=tmp_path)
    assert compiled.trainer_args["num_generations"] == 6
    assert compiled.trainer_args["loss_type"] == "dr_grpo"
    assert compiled.transform.allow_task_env == ("SAFE_VAR",)


def test_coopt_weight_failure_raises_and_counts_real_rollouts(tmp_path: Path) -> None:
    """Failed co-opt weight phase raises FlowError loudly; valid phases count real rollouts."""
    from actuator.harness.contracts import (
        MDEEstimate,
        QualifiedTaskSplit,
        RolloutRequest,
        RolloutResult,
    )
    from actuator.recipes.pipeline import (
        EXIT_BLOCKED,
        EXIT_OK,
        FlowError,
        PipelineResult,
        _execute_coopt_step,
        _pool_multi_harness_splits,
    )

    # Create minimal valid Harbor task dirs for 3 families (train / dev / test)
    task_root = tmp_path / "tasks"
    tdirs: dict[str, Path] = {}
    for idx, tid in enumerate(("tr1", "dv1", "ts1")):
        d = task_root / tid
        (d / "tests").mkdir(parents=True)
        (d / "solution").mkdir(parents=True)
        (d / "task.toml").write_text(
            f'[verifier]\ntimeout_sec = 60.0\n\n[metadata]\nfamily = "f{idx + 1}"\n',
            encoding="utf-8",
        )
        (d / "tests" / "test.sh").write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\nexit 0\n", encoding="utf-8"
        )
        (d / "solution" / "solve.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        tdirs[tid] = d
    floor_paths = tuple(str(d / "tests") for d in tdirs.values())

    mde = MDEEstimate(
        n_test=1,
        k_attempts=1,
        estimated_task_sd=0.25,
        mde_95=0.49,
        recommended_k=3,
        sufficient_power=False,
        note="unit test",
    )
    split = QualifiedTaskSplit(
        dataset=str(task_root),
        harness_name="pi",
        base_model="Qwen/Qwen3-4B",
        train_ids=("tr1",),
        dev_ids=("dv1",),
        test_ids=("ts1",),
        all_fail_ids=(),
        all_pass_ids=(),
        family_map={"tr1": "f1", "dv1": "f2", "ts1": "f3"},
        median_passing_tool_calls={},
        split_digests={"train": "a", "dev": "b", "test": "c"},
        mde=mde,
        test_reads=0,
    )

    from actuator.harness.contracts import HarnessTarget

    target = HarnessTarget(name="pi", dataset=str(task_root), model="Qwen/Qwen3-4B")
    base_surface = tmp_path / "surface"
    base_surface.mkdir()
    (base_surface / "system_prompt.md").write_text("base prompt\n", encoding="utf-8")

    class _FakeRolloutRunner:
        def run_rollouts(self, reqs: list[RolloutRequest]) -> list[RolloutResult]:
            out: list[RolloutResult] = []
            for r in reqs:
                out.append(
                    RolloutResult(
                        task_id=r.task_id,
                        group_id=r.group_id,
                        attempt_idx=r.attempt_idx,
                        harness_name="pi",
                        ok=True,
                        reward=0.5,
                        correctness=0.5,
                        n_tool_calls=2,
                        output_tokens=20,
                    )
                )
            return out

    def _fake_hygiene(task_dir: Path, control: str) -> tuple[float, str | None]:
        return (1.0, None) if control == "reference" else (0.0, None)

    step = StepSpec(
        id="coopt",
        kind="coopt",
        config={
            "schedule": "alternating",
            "harness_engine": "gepa",
            "cycles": 1,
            "harness": "pi",
            "weight_steps_per_cycle": 5,
            "k_dev_attempts": 1,
            "k_test_attempts": 1,
            "baseline_noise_repeats": 1,
            "max_iterations": 1,
            "min_train_improvement": 0.01,
            "alpha": 0.05,
        },
        recipe={
            "lora": {"r": 8, "alpha": 8},
            "transform": {"kind": "grpo", "environment": f"harbor:{task_root}"},
            "budget": {"steps": 5},
            "trainer_args": {"num_generations": 4},
        },
    )
    loaded = PipelineRecipe(model="Qwen/Qwen3-4B", harness="pi", steps=(step,))

    # 1. Failed weight step MUST raise FlowError rather than masking failure as promoted adapter.
    def _failing_executor(recipe: object, *, out_dir: Path, **kwargs: object) -> PipelineResult:
        return PipelineResult(
            run_dir=out_dir,
            verdict="failed",
            receipt_path=None,
            artifact_path=None,
            exit_code=EXIT_BLOCKED,
            receipt=None,
        )

    with pytest.raises(FlowError, match="failed with exit code"):
        _execute_coopt_step(
            loaded=loaded,
            step=step,
            step_dir=tmp_path / "coopt_fail",
            split_in=split,
            tdirs=tdirs,
            runner=_FakeRolloutRunner(),
            target=target,
            effective_url="http://127.0.0.1:8000/v1",
            base_model_name="Qwen/Qwen3-4B",
            allowlisted=("system_prompt.md",),
            base_surface=base_surface,
            floor_paths=floor_paths,
            hygiene_runner=_fake_hygiene,
            guard_url=None,
            guard_server=None,
            proposer_fn=lambda *a, **kw: {"system_prompt.md": "base prompt\n"},
            reflection_lm_fn=None,
            reflection_model=None,
            reflection_api_base=None,
            step_executor=_failing_executor,
            shared_vllm_url=None,
            register_live_loras=False,
            gpus=None,
            verbose=False,
        )

    # 2. Successful weight step records real rollouts from grpo_health (never 0).
    def _ok_executor_health(recipe: object, *, out_dir: Path, **kwargs: object) -> PipelineResult:
        ad = out_dir / "export-adapter"
        ad.mkdir(parents=True, exist_ok=True)
        (ad / "adapter_config.json").write_text('{"r": 8}\n', encoding="utf-8")
        return PipelineResult(
            run_dir=out_dir,
            verdict="ok",
            receipt_path=None,
            artifact_path=ad,
            exit_code=EXIT_OK,
            receipt={
                "training": {
                    "reward": 0.75,
                    "grpo_health": {"cumulative": {"episodes": 48}},
                }
            },
        )

    report_ok, _, _ = _execute_coopt_step(
        loaded=loaded,
        step=step,
        step_dir=tmp_path / "coopt_ok",
        split_in=split,
        tdirs=tdirs,
        runner=_FakeRolloutRunner(),
        target=target,
        effective_url="http://127.0.0.1:8000/v1",
        base_model_name="Qwen/Qwen3-4B",
        allowlisted=("system_prompt.md",),
        base_surface=base_surface,
        floor_paths=floor_paths,
        hygiene_runner=_fake_hygiene,
        guard_url=None,
        guard_server=None,
        proposer_fn=lambda *a, **kw: {"system_prompt.md": "base prompt\n"},
        reflection_lm_fn=None,
        reflection_model=None,
        reflection_api_base=None,
        step_executor=_ok_executor_health,
        shared_vllm_url=None,
        register_live_loras=False,
        gpus=None,
        verbose=False,
    )
    weight_phases = [p for p in report_ok.phases if p.kind == "weight_step"]
    assert len(weight_phases) == 1
    assert weight_phases[0].rollouts_used == 48

    # 3. Fallback rollouts_used uses steps_run * num_generations when grpo_health absent.
    def _ok_executor_steps(recipe: object, *, out_dir: Path, **kwargs: object) -> PipelineResult:
        ad = out_dir / "export-adapter"
        ad.mkdir(parents=True, exist_ok=True)
        (ad / "adapter_config.json").write_text('{"r": 8}\n', encoding="utf-8")
        return PipelineResult(
            run_dir=out_dir,
            verdict="ok",
            receipt_path=None,
            artifact_path=ad,
            exit_code=EXIT_OK,
            receipt={"traded": {"steps_run": 5}},
        )

    report_steps, _, _ = _execute_coopt_step(
        loaded=loaded,
        step=step,
        step_dir=tmp_path / "coopt_steps",
        split_in=split,
        tdirs=tdirs,
        runner=_FakeRolloutRunner(),
        target=target,
        effective_url="http://127.0.0.1:8000/v1",
        base_model_name="Qwen/Qwen3-4B",
        allowlisted=("system_prompt.md",),
        base_surface=base_surface,
        floor_paths=floor_paths,
        hygiene_runner=_fake_hygiene,
        guard_url=None,
        guard_server=None,
        proposer_fn=lambda *a, **kw: {"system_prompt.md": "base prompt\n"},
        reflection_lm_fn=None,
        reflection_model=None,
        reflection_api_base=None,
        step_executor=_ok_executor_steps,
        shared_vllm_url=None,
        register_live_loras=False,
        gpus=None,
        verbose=False,
    )
    weight_phases_steps = [p for p in report_steps.phases if p.kind == "weight_step"]
    assert weight_phases_steps[0].rollouts_used == 20

    # 4. Multi-harness split pooling uses conservative max MDE from real per-harness splits.
    mde_pi = MDEEstimate(
        n_test=10,
        k_attempts=3,
        estimated_task_sd=0.22,
        mde_95=0.1364,
        recommended_k=5,
        sufficient_power=False,
        note="pi real mde",
    )
    mde_oc = MDEEstimate(
        n_test=10,
        k_attempts=3,
        estimated_task_sd=0.38,
        mde_95=0.2355,
        recommended_k=9,
        sufficient_power=False,
        note="opencode real mde",
    )
    split_pi = QualifiedTaskSplit(
        dataset=str(task_root),
        harness_name="pi",
        base_model="Qwen/Qwen3-4B",
        train_ids=("tr1",),
        dev_ids=("dv1",),
        test_ids=("ts1",),
        all_fail_ids=(),
        all_pass_ids=(),
        family_map={"tr1": "f1", "dv1": "f2", "ts1": "f3"},
        median_passing_tool_calls={"f1": 4.0},
        split_digests={"train": "a", "dev": "b", "test": "c"},
        mde=mde_pi,
    )
    split_oc = QualifiedTaskSplit(
        dataset=str(task_root),
        harness_name="opencode",
        base_model="Qwen/Qwen3-4B",
        train_ids=("tr1",),
        dev_ids=("dv1",),
        test_ids=("ts1",),
        all_fail_ids=(),
        all_pass_ids=(),
        family_map={"tr1": "f1", "dv1": "f2", "ts1": "f3"},
        median_passing_tool_calls={"f1": 6.0},
        split_digests={"train": "a", "dev": "b", "test": "c"},
        mde=mde_oc,
    )
    pooled = _pool_multi_harness_splits(
        {"pi": split_pi, "opencode": split_oc},
        dataset=str(task_root),
        base_model="Qwen/Qwen3-4B",
        k_attempts=4,
    )
    assert pooled.mde.mde_95 == pytest.approx(0.2355)
    assert pooled.mde.estimated_task_sd == pytest.approx(0.38)
    assert pooled.mde.recommended_k == 9
    assert pooled.mde.sufficient_power is False
    assert "conservative max across harnesses" in pooled.mde.note
    assert "opencode" in pooled.mde.note


def test_explain_exported_bundle_and_normal_run_dir(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``actuator explain`` verifies exported bundles via ``bundle_manifest.json`` without breaking run dirs."""
    import argparse
    import json

    from actuator.audit.evidence import digest_bytes, write_with_digest
    from actuator.audit.narrate import PLAIN_UNVERIFIED
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK, EXIT_REFUSED, _cmd_explain
    from actuator.eval.harness_verdict import write_harness_bundle

    def _make_receipt(
        run_dir: Path,
        *,
        blocks_export: bool = False,
        evidence_file: Path | None = None,
    ) -> Path:
        evidence = []
        if evidence_file is not None:
            raw_ev = b'{"ok": true}\n'
            write_with_digest(evidence_file, raw_ev)
            evidence.append(
                {
                    "claim": "the ship-gate verdict",
                    "artifacts": [
                        {
                            "path": evidence_file.name,
                            "sha256": digest_bytes(raw_ev),
                            "size_bytes": len(raw_ev),
                        }
                    ],
                }
            )
        doc = {
            "schema": "actuator.receipt/v1",
            "run": {
                "id": "demo-run",
                "model": "Qwen/Qwen3-1.7B",
                "transform": "sft",
                "dataset": "demo.jsonl",
                "backend": "trl",
                "seed": 42,
                "budget_steps": 10,
                "source": "demo.yaml",
            },
            "preserved": [],
            "traded": {
                "measured": False,
                "wall_clock_seconds": 12.5,
                "knobs": [],
                "verbs_applied": {},
                "steps_run": 10,
                "budget_steps": 10,
                "properties_missed": [],
                "properties_unmeasurable": [],
                "properties_regulated": [],
            },
            "ship_gate": {
                "status": "blocked" if blocks_export else "passed",
                "certified": not blocks_export,
                "blocks_export": blocks_export,
                "tolerance": 0.0,
                "checks": [],
                "reason": "gate blocked export" if blocks_export else "all checks passed",
            },
            "evidence": evidence,
            "sensors": [],
            "flow": [],
            "control": "omitted",
        }
        receipt_path = run_dir / "receipt.json"
        write_with_digest(
            receipt_path,
            (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
        return receipt_path

    def _explain_args(target: Path, **flags: bool) -> argparse.Namespace:
        return argparse.Namespace(
            run_dir=str(target),
            as_json=flags.get("as_json", False),
            as_md=flags.get("as_md", False),
            as_plain=flags.get("as_plain", False),
            verbose=flags.get("verbose", False),
        )

    run_dir = tmp_path / "run-ok"
    run_dir.mkdir()
    ev_file = run_dir / "final-measurements.json"
    receipt_path = _make_receipt(run_dir, blocks_export=False, evidence_file=ev_file)
    adapter_dir = run_dir / "export-adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        '{"base_model_name_or_path": "Qwen/Qwen3-1.7B", "r": 16}\n', encoding="utf-8"
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")

    export_out = tmp_path / "exported"
    bundle_dir = write_harness_bundle(
        export_out,
        adapter_dir=adapter_dir,
        harness_patch=None,
        verifiers_manifest={"suite": "unit"},
        verdict=None,
        receipt_path=receipt_path,
        acl_scope="org",
    )

    # Exported bundle explains cleanly in default, --plain, --md, and --json without run-dir siblings.
    assert _cmd_explain(_explain_args(bundle_dir)) == EXIT_OK
    default_out = capsys.readouterr().out
    assert "exported bundle" in default_out
    assert "Qwen/Qwen3-1.7B" in default_out
    assert "verified (" in default_out

    assert _cmd_explain(_explain_args(bundle_dir, as_plain=True)) == EXIT_OK
    plain_out = capsys.readouterr().out
    assert "access scope 'org'" in plain_out
    assert PLAIN_UNVERIFIED not in plain_out

    assert _cmd_explain(_explain_args(bundle_dir, as_md=True)) == EXIT_OK
    md_out = capsys.readouterr().out
    assert "# Exported bundle, explained" in md_out
    assert "## Evidence integrity" in md_out

    assert _cmd_explain(_explain_args(bundle_dir, as_json=True)) == EXIT_OK
    json_doc = json.loads(capsys.readouterr().out)
    assert json_doc["verified"] is True
    assert json_doc["acl_scope"] == "org"
    assert json_doc["has_adapter"] is True
    assert json_doc["has_receipt"] is True
    assert json_doc["verified_file_count"] == json_doc["file_count"] > 0
    assert json_doc["integrity_problems"] == []
    assert json_doc["model"] == "Qwen/Qwen3-1.7B"
    assert json_doc["ship_gate"]["status"] == "passed"

    # Pointing at export parent dir (no top-level receipt.json) also resolves <dir>/bundle/.
    assert _cmd_explain(_explain_args(export_out, as_json=True)) == EXIT_OK
    parent_doc = json.loads(capsys.readouterr().out)
    assert parent_doc["bundle_sha256"] == json_doc["bundle_sha256"]

    # Bundled receipt with ship_gate.blocks_export=True exits EXIT_BLOCKED (4) when verified clean.
    blocked_run = tmp_path / "run-blocked"
    blocked_run.mkdir()
    blocked_receipt = _make_receipt(blocked_run, blocks_export=True, evidence_file=None)
    blocked_bundle = write_harness_bundle(
        tmp_path / "exported-blocked",
        adapter_dir=adapter_dir,
        harness_patch=None,
        verifiers_manifest={"suite": "unit"},
        verdict=None,
        receipt_path=blocked_receipt,
        acl_scope="org",
    )
    assert _cmd_explain(_explain_args(blocked_bundle, as_json=True)) == EXIT_BLOCKED
    capsys.readouterr()

    # Tampering with any bundled file fails integrity with EXIT_REFUSED (2) + PLAIN_UNVERIFIED.
    (bundle_dir / "adapter" / "adapter_model.safetensors").write_bytes(b"tampered")
    assert _cmd_explain(_explain_args(bundle_dir, as_json=True)) == EXIT_REFUSED
    tampered_io = capsys.readouterr()
    tampered_doc = json.loads(tampered_io.out)
    assert tampered_doc["verified"] is False
    assert tampered_doc["integrity_problems"]
    assert tampered_doc["plain"][0] == PLAIN_UNVERIFIED
    assert "integrity check failed" in tampered_io.err

    # Normal run directory with BOTH top-level receipt.json AND a bundle/ subdir still verifies receipt.
    write_harness_bundle(
        run_dir,
        adapter_dir=adapter_dir,
        harness_patch=None,
        verifiers_manifest={"suite": "unit"},
        verdict=None,
        receipt_path=receipt_path,
        acl_scope="org",
    )
    assert _cmd_explain(_explain_args(run_dir)) == EXIT_OK
    capsys.readouterr()
    ev_file.write_text('{"ok": false}\n', encoding="utf-8")
    assert _cmd_explain(_explain_args(run_dir)) == EXIT_REFUSED
    run_err = capsys.readouterr().err
    assert "integrity check failed" in run_err


def test_vllm_tool_call_parser_and_managed_vllm_knobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Structural vLLM tool-call parser discovery, opt-out, and managed_vllm_server knobs."""
    import contextlib
    import json
    import platform
    import types

    # The pipeline runs below come after the platform and Docker runtime rules; let this computer through.
    monkeypatch.setattr(
        "actuator.harness.contracts.CONTAINER_RUN_SYSTEMS", frozenset({platform.system()})
    )
    monkeypatch.setattr("actuator.harness.contracts.container_runtime_refusal", lambda: None)

    from actuator.cli import launch
    from actuator.cli.launch import (
        _resolve_vllm_tool_call_parser,
        build_vllm_server_command,
        managed_vllm_server,
    )
    from actuator.errors import ActuatorRefusal
    from actuator.recipes.pipeline import run_pipeline_recipe
    from actuator.recipes.stages import parse_pipeline_recipe

    # Standard non-harness recipe stays unchanged (no auto-tool-choice flags).
    plain_recipe = types.SimpleNamespace(
        model="Qwen/Qwen3-4B",
        trainer_args={},
        trainer_settings=None,
        training=None,
        transform=types.SimpleNamespace(harness=None, harnesses=None),
        lora=None,
        lora_args={},
    )
    cmd_plain, _, _ = build_vllm_server_command(plain_recipe)
    assert "--enable-auto-tool-choice" not in cmd_plain
    assert "--tool-call-parser" not in cmd_plain

    # Structural template discovery across model families (zero network I/O).
    cases = [
        ("qwen3_xml_dir", "<tool_call><function=bash><parameter=cmd>", "qwen3_xml"),
        ("qwen3_coder_dir", "<function=bash><parameter=cmd>", "qwen3_coder"),
        ("hermes_dir", "<tool_call>{}</tool_call>", "hermes"),
        ("llama_dir", "<|python_tag|>call()", "llama3_json"),
        ("mistral_dir", "[TOOL_CALLS][]", "mistral"),
        ("deepseek_dir", "<\uff5ctool\u2581calls\u2581begin\uff5c>", "deepseek_v3"),
        ("fallback_dir", "plain chat template without tool tags", "hermes"),
    ]
    for dirname, tmpl, expected in cases:
        mdir = tmp_path / dirname
        mdir.mkdir()
        (mdir / "tokenizer_config.json").write_text(
            json.dumps({"chat_template": tmpl}), encoding="utf-8"
        )
        assert (
            _resolve_vllm_tool_call_parser(
                str(mdir), None, {}, enable_auto_tool_choice=True
            )
            == expected
        )

    # Harness recipe auto-enables tool choice; explicit override and opt-out are respected.
    qwen_xml_dir = tmp_path / "qwen3_xml_dir"
    harness_recipe = types.SimpleNamespace(
        model=str(qwen_xml_dir),
        trainer_args={},
        trainer_settings=None,
        training=None,
        transform=types.SimpleNamespace(harness="pi", harnesses=None),
        lora=None,
        lora_args={},
    )
    cmd_harness, _, _ = build_vllm_server_command(harness_recipe)
    assert "--enable-auto-tool-choice" in cmd_harness
    assert cmd_harness[cmd_harness.index("--tool-call-parser") + 1] == "qwen3_xml"

    for opt_out in (False, "none", "OFF", ""):
        harness_recipe.trainer_args = {"vllm_tool_call_parser": opt_out}
        cmd_off, _, _ = build_vllm_server_command(harness_recipe)
        assert "--enable-auto-tool-choice" not in cmd_off
        assert "--tool-call-parser" not in cmd_off

    harness_recipe.trainer_args = {"vllm_tool_call_parser": "mistral"}
    cmd_override, _, _ = build_vllm_server_command(harness_recipe)
    assert cmd_override[cmd_override.index("--tool-call-parser") + 1] == "mistral"

    # managed_vllm_server validates gpu_memory_utilization & forwards knobs + env fallback.
    for bad_util in (0.0, 0.99, -0.2):
        with (
            pytest.raises(ActuatorRefusal, match="gpu_memory_utilization"),
            managed_vllm_server(str(qwen_xml_dir), gpu_memory_utilization=bad_util),
        ):
            pass
    monkeypatch.setenv("ACTUATOR_VLLM_GPU_MEMORY_UTILIZATION", "not-a-float")
    with (
        pytest.raises(ActuatorRefusal, match="ACTUATOR_VLLM_GPU_MEMORY_UTILIZATION"),
        managed_vllm_server(str(qwen_xml_dir)),
    ):
        pass

    captured_cmds: list[list[str]] = []

    @contextlib.contextmanager
    def _fake_vllm_server(recipe, card, **kwargs):
        cmd, _, url = build_vllm_server_command(
            recipe,
            vllm_port=kwargs.get("vllm_port"),
            enable_lora=kwargs.get("enable_lora"),
            max_loras=kwargs.get("max_loras"),
            max_lora_rank=kwargs.get("max_lora_rank"),
            enable_sleep_mode=bool(kwargs.get("enable_sleep_mode")),
            enable_auto_tool_choice=kwargs.get("enable_auto_tool_choice"),
        )
        captured_cmds.append(cmd)
        yield url

    monkeypatch.setattr(launch, "_vllm_server", _fake_vllm_server)
    monkeypatch.setenv("ACTUATOR_VLLM_GPU_MEMORY_UTILIZATION", "0.45")
    with managed_vllm_server(
        str(qwen_xml_dir),
        gpu_index=0,
        max_model_len=8192,
        tool_call_parser="hermes",
    ) as url:
        assert url.startswith("http://127.0.0.1:")
    assert captured_cmds[-1][captured_cmds[-1].index("--gpu-memory-utilization") + 1] == "0.45"
    assert captured_cmds[-1][captured_cmds[-1].index("--max-model-len") + 1] == "8192"
    assert "--enable-auto-tool-choice" in captured_cmds[-1]
    assert captured_cmds[-1][captured_cmds[-1].index("--tool-call-parser") + 1] == "hermes"

    # Pipeline step config accepts vLLM + max_output_tokens keys and forwards them cleanly.
    task_root = tmp_path / "harbor_tasks"
    # Three task families, the fewest qualification can split into train / dev / test.
    for name in ("alpha-1", "beta-1", "gamma-1"):
        (task_root / name).mkdir(parents=True)
        (task_root / name / "task.toml").write_text(f'name = "{name}"\n', encoding="utf-8")
    pipe = parse_pipeline_recipe(
        {
            "run": {"id": "vllm-knobs-pipe", "seed": 7},
            "model": "Qwen/Qwen3-1.7B",
            "harness": "pi",
            "steps": [
                {
                    "id": "qual",
                    "kind": "qualify",
                    "config": {
                        "dataset": f"harbor:{task_root}",
                        "k_rollouts": 1,
                        "group_size": 1,
                        "vllm_gpu_memory_utilization": 0.5,
                        "vllm_max_model_length": 4096,
                        "vllm_tool_call_parser": "qwen3_xml",
                        "max_output_tokens": 1024,
                    },
                }
            ],
        }
    )
    seen_managed: list[dict[str, object]] = []
    seen_bridge: list[int] = []

    @contextlib.contextmanager
    def _spy_managed(model, **kw):
        seen_managed.append({"model": model, **kw})
        yield "http://127.0.0.1:18080"

    class _FakeBridge:
        def __init__(self, **kw):
            seen_bridge.append(int(kw.get("max_output_tokens", -1)))

        def run_rollouts(self, reqs):
            from actuator.harness.contracts import RolloutResult

            return [
                RolloutResult(
                    task_id=r.task_id,
                    group_id=r.group_id,
                    attempt_idx=r.attempt_idx,
                    harness_name=r.harness.name,
                    ok=True,
                    reward=0.5,
                    correctness=0.5,
                    n_tool_calls=1,
                    output_tokens=32,
                    wall_s=0.1,
                )
                for r in reqs
            ]

    monkeypatch.setattr(launch, "managed_vllm_server", _spy_managed)
    monkeypatch.setattr("actuator.recipes.pipeline._is_llm_endpoint_reachable", lambda _u: False)
    monkeypatch.setattr(
        "actuator.recipes.hardware.detect",
        lambda: types.SimpleNamespace(kind="cuda", gpu_memory_gib=[24.0]),
    )
    monkeypatch.setattr("actuator.adapters.trl.harbor_openenv.HarborOpenEnvBridge", _FakeBridge)
    monkeypatch.delenv("ACTUATOR_LLM_URL", raising=False)
    run_pipeline_recipe(pipe, out_dir=tmp_path / "pipe-out", overwrite=True)
    assert seen_managed and seen_managed[0]["gpu_memory_utilization"] == pytest.approx(0.5)
    assert seen_managed[0]["max_model_len"] == 4096
    assert seen_managed[0]["tool_call_parser"] == "qwen3_xml"
    assert seen_bridge == [1024]


def test_rc_fixes_qualify_coopt_lora_names_eval_run_dir_and_docker_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bugs #1, #2, #4, #5, #7: qualify defaults, eval run-dir resolution, disjoint coopt LoRA names, and pre-spend Docker refusal."""
    import json
    import platform
    import subprocess
    import types
    from typing import Any

    from actuator.errors import ActuatorRefusal
    from actuator.eval.cli import _resolve_harness_candidate, judge_in_harness
    from actuator.eval.harness_verdict import read_trained_reasoning, write_harness_bundle
    from actuator.harness.contracts import (
        DOCKER_UNAVAILABLE_CODE,
        MDEEstimate,
        QualifiedTaskSplit,
        RolloutResult,
        container_runtime_refusal,
    )
    from actuator.recipes.pipeline import _execute_coopt_step, run_pipeline_recipe
    from actuator.recipes.stages import parse_pipeline_recipe

    # 1. Bug #4: _resolve_harness_candidate resolves <pipeline_run_dir> via <run_dir>/bundle/bundle_manifest.json.
    run_dir = tmp_path / "pipe-run"
    run_dir.mkdir()
    src_adapter = tmp_path / "src-adapter"
    src_adapter.mkdir()
    (src_adapter / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")
    (src_adapter / "adapter_model.safetensors").write_bytes(b"weights")
    bundle_dir = write_harness_bundle(
        run_dir,
        adapter_dir=src_adapter,
        harness_patch=None,
        verifiers_manifest={"suite": "unit"},
        verdict=None,
        acl_scope="org",
        trained_reasoning={"effort": None, "thinking": False},
    )
    cand_run, patch_run = _resolve_harness_candidate(str(run_dir), base_model="Qwen/Qwen3-4B")
    cand_bun, patch_bun = _resolve_harness_candidate(str(bundle_dir), base_model="Qwen/Qwen3-4B")
    assert cand_run == cand_bun == str(bundle_dir / "adapter")
    assert patch_run == patch_bun is None
    assert read_trained_reasoning(run_dir) == {"effort": None, "thinking": False}

    # 2. Bug #5: _CooptStageRunner assigns distinct transform.vllm_lora_name per leg (cycle 1, cycle 2, matched arm).
    task_root = tmp_path / "coopt_tasks"
    for tid in ("alpha-1", "beta-1", "gamma-1"):
        td = task_root / tid
        (td / "tests").mkdir(parents=True)
        (td / "solution").mkdir(parents=True)
        (td / "task.toml").write_text(
            f'name = "{tid}"\n[verifier]\ntimeout_sec = 60.0\n[environment]\nnetwork_mode = "no-network"\n',
            encoding="utf-8",
        )
        (td / "tests" / "test.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        (td / "solution" / "solve.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    tdirs = {tid: task_root / tid for tid in ("alpha-1", "beta-1", "gamma-1")}
    coopt_step = StepSpec(
        id="coopt",
        kind="coopt",
        config={
            "schedule": "alternating",
            "harness_engine": "gepa",
            "harness": "pi",
            "cycles": 2,
            "weight_steps_per_cycle": 2,
            "run_matched_budget_arm": True,
            "k_test_attempts": 1,
            "k_dev_attempts": 1,
            "baseline_noise_repeats": 1,
            "max_iterations": 1,
        },
        recipe={
            "transform": {"kind": "grpo", "environment": f"harbor:{task_root}"},
            "budget": {"steps": 4},
            "training": {"engine": "actuator", "enable_thinking": False},
            "trainer_args": {"num_generations": 2},
            "lora": {"r": 8, "alpha": 8},
        },
    )
    loaded_coopt = PipelineRecipe(
        run={"id": "coopt-lora-uniq", "seed": 42},
        model="Qwen/Qwen3-4B",
        harness="pi",
        steps=(coopt_step,),
    )
    seen_lora_names: list[str] = []

    def _recording_executor(recipe: Any, *, out_dir: Path, **_kw: Any) -> Any:
        from actuator.recipes.pipeline import EXIT_OK, PipelineResult

        seen_lora_names.append(str(recipe.transform.vllm_lora_name or ""))
        ad = out_dir / "export-adapter"
        ad.mkdir(parents=True, exist_ok=True)
        (ad / "adapter_config.json").write_text('{"r": 8}\n', encoding="utf-8")
        return PipelineResult(
            run_dir=out_dir,
            verdict="ok",
            receipt_path=None,
            artifact_path=ad,
            exit_code=EXIT_OK,
            receipt={"training": {"reward": 0.5, "steps": 2}},
        )

    class _PassRunner:
        def run_rollouts(self, reqs: Any) -> list[RolloutResult]:
            return [
                RolloutResult(
                    task_id=r.task_id,
                    group_id=r.group_id,
                    attempt_idx=r.attempt_idx,
                    harness_name=r.harness.name,
                    ok=True,
                    reward=0.5,
                    correctness=0.5,
                    n_tool_calls=1,
                    output_tokens=10,
                    wall_s=0.1,
                )
                for r in reqs
            ]

    split = QualifiedTaskSplit(
        dataset=str(task_root),
        harness_name="pi",
        base_model="Qwen/Qwen3-4B",
        train_ids=("alpha-1",),
        dev_ids=("beta-1",),
        test_ids=("gamma-1",),
        all_fail_ids=(),
        all_pass_ids=(),
        family_map={"alpha-1": "alpha", "beta-1": "beta", "gamma-1": "gamma"},
        median_passing_tool_calls={},
        split_digests={"train": "a", "dev": "b", "test": "c"},
        mde=MDEEstimate(1, 1, 0.5, 0.5, 3, False, "unit"),
    )
    base_surface = tmp_path / "surface"
    base_surface.mkdir()
    (base_surface / "system_prompt.md").write_text("base\n", encoding="utf-8")
    floor_file = tmp_path / "floor.json"
    floor_file.write_text("{}\n", encoding="utf-8")
    from actuator.harness.contracts import HarnessTarget

    def _fake_hygiene(_task_dir: Path, mode: str, **_k: Any) -> tuple[float, str | None]:
        return (1.0, None) if mode == "reference" else (0.0, None)

    _execute_coopt_step(
        loaded=loaded_coopt,
        step=coopt_step,
        step_dir=tmp_path / "coopt-step-out",
        split_in=split,
        tdirs=tdirs,
        runner=_PassRunner(),
        target=HarnessTarget(name="pi", dataset=str(task_root)),
        effective_url="http://127.0.0.1:8000/v1",
        base_model_name="Qwen/Qwen3-4B",
        allowlisted=("system_prompt.md",),
        base_surface=base_surface,
        floor_paths=(str(floor_file),),
        hygiene_runner=_fake_hygiene,
        guard_url=None,
        guard_server=None,
        proposer_fn=lambda *_a, **_k: {"system_prompt.md": "base\n"},
        reflection_lm_fn=None,
        reflection_model=None,
        reflection_api_base=None,
        step_executor=_recording_executor,
        shared_vllm_url=None,
        register_live_loras=False,
        gpus=None,
        verbose=False,
    )
    assert len(seen_lora_names) == 3
    assert len(set(seen_lora_names)) == 3
    assert all(name.startswith("actuator-pi-") and len(name) <= 60 for name in seen_lora_names)

    # 3. Bug #7: container_runtime_refusal checks missing docker, down daemon, old version (<28), and >=28.
    monkeypatch.setattr(
        "actuator.harness.contracts.CONTAINER_RUN_SYSTEMS", frozenset({platform.system()})
    )
    monkeypatch.setattr("shutil.which", lambda _name: None)
    assert "not installed" in (container_runtime_refusal() or "")

    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/docker")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            ["docker"], 1, "", "permission denied while trying to connect"
        ),
    )
    assert "permission" in (container_runtime_refusal() or "").lower()

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(["docker"], 0, "27.5.1\n", ""),
    )
    assert "28.0 or newer" in (container_runtime_refusal() or "")

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(["docker"], 0, "29.0.2\n", ""),
    )
    assert container_runtime_refusal() is None

    # Pre-spend Docker refusal fires BEFORE fetching datasets in judge_in_harness and run_pipeline_recipe.
    monkeypatch.setattr("shutil.which", lambda _name: None)
    monkeypatch.setattr(
        "actuator.eval.cli._resolve_harbor_dataset",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("dataset fetch must not run")),
    )
    with pytest.raises(ActuatorRefusal) as eval_exc:
        judge_in_harness(
            "Qwen/Qwen3-4B",
            against="Qwen/Qwen3-4B",
            dataset=f"harbor:{task_root}",
            harness="pi",
            out=tmp_path / "eval-nodocker",
        )
    assert eval_exc.value.code == DOCKER_UNAVAILABLE_CODE

    pipe_docker = parse_pipeline_recipe(
        {
            "run": {"id": "nodocker-pipe", "seed": 1},
            "model": "Qwen/Qwen3-4B",
            "harness": "pi",
            "steps": [{"id": "hyg", "kind": "verifier_hygiene", "config": {"dataset": f"harbor:{task_root}"}}],
        }
    )
    with pytest.raises(ActuatorRefusal) as pipe_exc:
        run_pipeline_recipe(pipe_docker, out_dir=tmp_path / "pipe-nodocker", overwrite=True)
    assert pipe_exc.value.code == DOCKER_UNAVAILABLE_CODE

    # Mocked hygiene_runner-only pipeline with step_executor=None does NOT trigger live Docker check.
    hyg_only_res = run_pipeline_recipe(
        pipe_docker,
        out_dir=tmp_path / "pipe-mock-hyg",
        overwrite=True,
        hygiene_runner=_fake_hygiene,
    )
    assert hyg_only_res.exit_code == 0

    # Single-step ApplianceRecipe with transform.harness refuses pre-spend on Linux without Docker.
    from actuator.recipes.pipeline import run_pipeline
    from actuator.recipes.schema import parse_recipe

    single_harness = parse_recipe(
        {
            "run": {"id": "single-harness-nodocker", "seed": 1},
            "model": "Qwen/Qwen3-4B",
            "transform": {
                "kind": "grpo",
                "environment": f"harbor:{task_root}",
                "harness": "pi",
            },
            "budget": {"steps": 1},
            "eval": {"mode": "none"},
        }
    )
    monkeypatch.setattr(
        "actuator.recipes.hardware.detect",
        lambda: types.SimpleNamespace(kind="cuda", gpu_memory_gib=[24.0]),
    )
    monkeypatch.setattr("actuator.recipes.pipeline.refuse_unavailable_engine", lambda _r: None)
    with pytest.raises(ActuatorRefusal) as single_exc:
        run_pipeline(single_harness, out_dir=tmp_path / "single-nodocker", overwrite=True)
    assert single_exc.value.code == DOCKER_UNAVAILABLE_CODE

    # 4. Bug #1/#2 in pipeline: qualify auto-keeps all_fail for harness_refine, refuses cleanly on empty train_ids for harness_adapter.
    monkeypatch.setattr("actuator.harness.contracts.container_runtime_refusal", lambda: None)
    class _ZeroRunner:
        def run_rollouts(self, reqs: Any) -> list[RolloutResult]:
            return [
                RolloutResult(
                    task_id=r.task_id,
                    group_id=r.group_id,
                    attempt_idx=r.attempt_idx,
                    harness_name=r.harness.name,
                    ok=True,
                    reward=0.0,
                    correctness=0.0,
                    n_tool_calls=1,
                    output_tokens=10,
                    wall_s=0.1,
                )
                for r in reqs
            ]

    pipe_adapter_empty = parse_pipeline_recipe(
        {
            "run": {"id": "empty-adapter", "seed": 42},
            "model": "Qwen/Qwen3-4B",
            "harness": "pi",
            "steps": [
                {
                    "id": "qual",
                    "kind": "qualify",
                    "config": {"dataset": f"harbor:{task_root}", "k_attempts": 4},
                },
                {
                    "id": "train_adapter",
                    "kind": "harness_adapter",
                    "inputs": {"split": {"from_step": "qual", "artifact": "qualified_split"}},
                    "config": {"harness": "pi"},
                    "recipe": {
                        "transform": {"kind": "grpo", "environment": f"harbor:{task_root}"},
                        "budget": {"steps": 1},
                    },
                },
            ],
        }
    )
    monkeypatch.setattr(
        "actuator.recipes.hardware.detect",
        lambda: types.SimpleNamespace(kind="cuda", gpu_memory_gib=[24.0]),
    )
    with pytest.raises(ActuatorRefusal) as empty_exc:
        run_pipeline_recipe(
            pipe_adapter_empty,
            out_dir=tmp_path / "empty-adapter-out",
            overwrite=True,
            rollout_runner=_ZeroRunner(),
            step_executor=_recording_executor,
        )
    assert "failed_all=2" in str(empty_exc.value)
    assert "keep_all_fail" in str(empty_exc.value)

    # With downstream harness_refine, qualify auto-defaults keep_all_fail=True so 0/4 tasks stay in train/dev.
    pipe_refine_keep = parse_pipeline_recipe(
        {
            "run": {"id": "keep-refine", "seed": 42},
            "model": "Qwen/Qwen3-4B",
            "harness": "pi",
            "steps": [
                {
                    "id": "qual",
                    "kind": "qualify",
                    "config": {"dataset": f"harbor:{task_root}", "k_attempts": 4},
                },
                {
                    "id": "ref",
                    "kind": "harness_refine",
                    "inputs": {"split": {"from_step": "qual", "artifact": "qualified_split"}},
                    "config": {
                        "engine": "gepa",
                        "harness": "pi",
                        "weights_frozen": True,
                        "max_iterations": 1,
                        "rollout_budget": 10,
                        "k_dev_attempts": 1,
                        "baseline_noise_repeats": 1,
                    },
                },
            ],
        }
    )
    res_keep = run_pipeline_recipe(
        pipe_refine_keep,
        out_dir=tmp_path / "keep-refine-out",
        overwrite=True,
        rollout_runner=_ZeroRunner(),
        hygiene_runner=_fake_hygiene,
        proposer_fn=lambda *_a, **_k: {"system_prompt.md": "improved prompt\n"},
    )
    q_disk = json.loads(
        (res_keep.run_dir / "steps" / "qual" / "qualified_tasks.json").read_text(encoding="utf-8")
    )
    assert q_disk["train_ids"] and q_disk["dev_ids"]
    assert set(q_disk["all_fail_ids"]) == set(q_disk["train_ids"]) | set(q_disk["dev_ids"])


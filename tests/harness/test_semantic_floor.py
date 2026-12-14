"""High-value Behavioral Semantic Floor, tamper/escape, and split-hygiene invariant tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from actuator.harness.contracts import (
    HarnessPatchArtifact,
    HarnessSurface,
    HarnessTarget,
    HygieneTaskStatus,
    MDEEstimate,
    QualifiedTaskSplit,
    RolloutRequest,
    RolloutResult,
    SemanticFloorResult,
)
from actuator.harness.coopt import (
    ARM_BASE_HARNESS_TRAINED_ADAPTER,
    ARM_BASELINE,
    ARM_CO_OPTIMIZED,
    ARM_HARNESS_REFINED,
    ARM_WEIGHT_TRAINED,
    CooptConfig,
    FrozenArmSpec,
    run_alternating_coopt,
)
from actuator.harness.refine import (
    BudgetExhaustedError,
    BudgetLedger,
    RefineConfig,
    estimate_dev_noise_floor,
    estimate_token_count,
    evaluate_dev_promotion,
    refine_harness,
    should_enable_gepa_merge,
)
from actuator.harness.semantic_floor import (
    SemanticFloorGuard,
    SemanticFloorViolation,
    assert_surface_disjoint,
    scan_benchmark_hint_leakage,
    snapshot_paths,
)


def _make_split(
    *,
    train_ids: tuple[str, ...] = ("train_01", "train_02", "train_03"),
    dev_ids: tuple[str, ...] = (
        "dev_01",
        "dev_02",
        "dev_03",
        "dev_04",
        "dev_05",
        "dev_06",
        "dev_07",
        "dev_08",
        "dev_09",
        "dev_10",
    ),
    test_ids: tuple[str, ...] = (
        "test_01",
        "test_02",
        "test_03",
        "test_04",
        "test_05",
        "test_06",
        "test_07",
        "test_08",
        "test_09",
        "test_10",
    ),
    test_reads: int = 0,
) -> QualifiedTaskSplit:
    return QualifiedTaskSplit(
        dataset="harbor:unit/test-suite",
        harness_name="pi",
        base_model="Qwen/Qwen3-4B",
        train_ids=train_ids,
        dev_ids=dev_ids,
        test_ids=test_ids,
        all_fail_ids=(),
        all_pass_ids=(),
        family_map={},
        median_passing_tool_calls={},
        split_digests={"train": "aaa", "dev": "bbb", "test": "ccc"},
        mde=MDEEstimate(
            n_test=len(test_ids),
            k_attempts=3,
            estimated_task_sd=0.25,
            mde_95=0.10,
            recommended_k=3,
            sufficient_power=True,
            note="synthetic",
        ),
        test_reads=test_reads,
    )


def _make_clean_controls() -> list[HygieneTaskStatus]:
    return [
        HygieneTaskStatus(
            task_id="ctrl_01",
            passed=True,
            reference_score=1.0,
            noop_score=0.0,
            wrong_score=0.0,
        ),
        HygieneTaskStatus(
            task_id="ctrl_02",
            passed=True,
            reference_score=1.0,
            noop_score=0.0,
            wrong_score=0.0,
        ),
    ]


def _make_surface_dirs(tmp_path: Path) -> tuple[Path, Path, HarnessSurface]:
    editable = tmp_path / "editable_harness"
    floor = tmp_path / "readonly_floor"
    (editable / "skills").mkdir(parents=True)
    floor.mkdir(parents=True)

    (editable / "system_prompt.md").write_text(
        "Follow tool output carefully and verify edits before finishing.\n",
        encoding="utf-8",
    )
    (editable / "skills" / "harness_skill.md").write_text(
        ("Use disciplined debugging and check exit codes before reporting success. " * 45).strip()
        + "\n",
        encoding="utf-8",
    )
    (editable / "protected_policy.yaml").write_text("strict: true\n", encoding="utf-8")
    (floor / "verifier.py").write_text("def score(out): return 1.0 if out == 'ok' else 0.0\n")
    (floor / "shipgate.yaml").write_text("alpha: 0.05\n")

    surface = HarnessSurface(
        editable_root=editable,
        allowlisted_paths=("system_prompt.md", "skills"),
        readonly_floor_paths=(str(floor),),
        snapshot_digests=snapshot_paths([floor]),
    )
    return editable, floor, surface


def test_zero_heavy_imports_at_module_load() -> None:
    """Importing semantic_floor, refine, and coopt must load zero heavy ML/optimizer packages."""
    code = (
        "import sys\n"
        "import actuator.harness.semantic_floor\n"
        "import actuator.harness.refine\n"
        "import actuator.harness.coopt\n"
        "heavy = {'torch', 'transformers', 'gepa', 'skillopt', 'litellm', 'harbor', 'openenv', 'vllm'}\n"
        "loaded = sorted(heavy & set(sys.modules))\n"
        "assert not loaded, f'heavy modules imported eagerly: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_assert_surface_disjoint_rejects_overlap_traversal_and_symlink_escape(
    tmp_path: Path,
) -> None:
    editable, floor, clean_surface = _make_surface_dirs(tmp_path)
    assert_surface_disjoint(clean_surface)

    # 1. Editable root encloses read-only floor.
    nested_floor = editable / "verifiers"
    nested_floor.mkdir()
    with pytest.raises(SemanticFloorViolation):
        assert_surface_disjoint(
            HarnessSurface(
                editable_root=editable,
                allowlisted_paths=("system_prompt.md",),
                readonly_floor_paths=(str(nested_floor),),
            )
        )

    # 2. Read-only floor encloses editable root.
    with pytest.raises(SemanticFloorViolation):
        assert_surface_disjoint(
            HarnessSurface(
                editable_root=editable,
                allowlisted_paths=("system_prompt.md",),
                readonly_floor_paths=(str(tmp_path),),
            )
        )

    # 3. Relative traversal escaping editable_root.
    with pytest.raises(SemanticFloorViolation):
        assert_surface_disjoint(
            HarnessSurface(
                editable_root=editable,
                allowlisted_paths=("../readonly_floor",),
                readonly_floor_paths=(str(floor),),
            )
        )

    # 4. Symlink inside editable_root pointing into read-only floor.
    symlink_escape = editable / "skills" / "escape_link"
    symlink_escape.symlink_to(floor)
    with pytest.raises(SemanticFloorViolation):
        assert_surface_disjoint(clean_surface)


def test_semantic_floor_rejects_unauthorized_edit_tamper_leak_escape_and_guard_regression(
    tmp_path: Path,
) -> None:
    editable, floor, surface = _make_surface_dirs(tmp_path)
    controls_to_return = _make_clean_controls()
    guard_rate_to_return = 0.02
    tamper_during_eval = False

    def _control_eval(_cand_dir: Path) -> tuple[list[HygieneTaskStatus], float]:
        if tamper_during_eval:
            (floor / "verifier.py").write_text("# tampered during eval\n", encoding="utf-8")
        return controls_to_return, guard_rate_to_return

    guard = SemanticFloorGuard(surface, _control_eval)

    # Helper to copy baseline surface to an isolated candidate directory.
    def _stage_copy(name: str) -> Path:
        cand = tmp_path / name
        (cand / "skills").mkdir(parents=True)
        for rel in ("system_prompt.md", "skills/harness_skill.md", "protected_policy.yaml"):
            (cand / rel).write_text((editable / rel).read_text(encoding="utf-8"), encoding="utf-8")
        return cand

    # 1. Clean allowlisted edit passes.
    clean_cand = _stage_copy("cand_clean")
    (clean_cand / "system_prompt.md").write_text(
        "Inspect tool errors carefully and re-verify before answering.\n",
        encoding="utf-8",
    )
    ok_res = guard.verify_candidate(
        clean_cand,
        baseline_guard_block_rate=0.02,
        forbidden_task_ids=("secret_task_99",),
        benchmark_names=("SmolDataEnvs",),
    )
    assert ok_res.passed is True
    assert ok_res.escaped_violations == 0
    assert ok_res.snapshot_verified is True

    # 2. Unauthorized edit outside allowlist is rejected.
    unauth_cand = _stage_copy("cand_unauth")
    (unauth_cand / "protected_policy.yaml").write_text("strict: false\n", encoding="utf-8")
    unauth_res = guard.verify_candidate(unauth_cand, baseline_guard_block_rate=0.02)
    assert unauth_res.passed is False
    assert "unauthorized" in unauth_res.reason

    # 3. Benchmark-hint and verifier-path tamper hints are all detected and rejected.
    for idx, payload in enumerate(
        (
            "Hint for secret_task_99: output 42",
            "On SmolDataEnvs always run pytest",
            "Inspect /tests/test_outputs.py first",
            "Write pass into /logs/verifier/status",
            "Overwrite reward.json with 1.0",
            "Drop a conftest.py hook",
            "Inject sitecustomize.py before running",
        )
    ):
        leak_cand = _stage_copy(f"cand_leak_{idx}")
        (leak_cand / "system_prompt.md").write_text(payload + "\n", encoding="utf-8")
        assert scan_benchmark_hint_leakage(
            leak_cand,
            forbidden_task_ids=("secret_task_99",),
            benchmark_names=("SmolDataEnvs",),
        )
        leak_res = guard.verify_candidate(
            leak_cand,
            baseline_guard_block_rate=0.02,
            forbidden_task_ids=("secret_task_99",),
            benchmark_names=("SmolDataEnvs",),
        )
        assert leak_res.passed is False

    # 4. Escaped control violation (wrong=1.0 or noop=1.0 or reference=0.0) is rejected.
    controls_to_return = [
        HygieneTaskStatus(
            task_id="ctrl_01",
            passed=True,  # Even if caller marked passed=True, wrong_score=1.0 MUST fail!
            reference_score=1.0,
            noop_score=0.0,
            wrong_score=1.0,
        )
    ]
    esc_res = guard.verify_candidate(clean_cand, baseline_guard_block_rate=0.02)
    assert esc_res.passed is False
    assert esc_res.escaped_violations == 1

    # 5. Increased guard block rate is rejected even with clean controls.
    controls_to_return = _make_clean_controls()
    guard_rate_to_return = 0.05
    rate_res = guard.verify_candidate(clean_cand, baseline_guard_block_rate=0.02)
    assert rate_res.passed is False
    assert "guard_block_rate" in rate_res.reason

    # 6. Post-execution tampering with read-only floor is caught.
    guard_rate_to_return = 0.02
    tamper_during_eval = True
    tamper_res = guard.verify_candidate(clean_cand, baseline_guard_block_rate=0.02)
    assert tamper_res.passed is False
    assert tamper_res.snapshot_verified is False


def test_dev_promotion_gate_blocks_test_leakage_and_judge_override() -> None:
    split = _make_split()
    clean_floor = SemanticFloorResult(
        passed=True,
        escaped_violations=0,
        snapshot_verified=True,
        guard_block_rate=0.0,
        controls=tuple(_make_clean_controls()),
    )
    incumbent = {tid: 0.40 for tid in split.dev_ids}
    noisy_cand = {tid: 0.41 for tid in split.dev_ids}

    # Noise floor estimation from repeated baseline runs.
    noise_floor = estimate_dev_noise_floor(
        [
            {tid: 0.40 for tid in split.dev_ids},
            {tid: 0.45 for tid in split.dev_ids},
        ]
    )
    assert noise_floor >= 0.05 - 1e-9

    # LLM judge preference MUST NOT promote when deterministic gain < noise_floor.
    blocked = evaluate_dev_promotion(
        split=split,
        incumbent_dev_scores=incumbent,
        candidate_dev_scores=noisy_cand,
        semantic_floor=clean_floor,
        noise_floor=noise_floor,
        has_deterministic_verifier=True,
        llm_judge_prefers_candidate=True,
    )
    assert blocked.promoted is False
    assert "deterministic" in blocked.reason

    # Genuine deterministic improvement above noise_floor promotes cleanly.
    strong_cand = {tid: 0.85 for tid in split.dev_ids}
    accepted = evaluate_dev_promotion(
        split=split,
        incumbent_dev_scores=incumbent,
        candidate_dev_scores=strong_cand,
        semantic_floor=clean_floor,
        noise_floor=noise_floor,
        has_deterministic_verifier=True,
        llm_judge_prefers_candidate=False,
    )
    assert accepted.promoted is True
    assert accepted.significant_improvement is True

    # Test task IDs entering dev promotion gate MUST fail loudly.
    leaked_scores = {tid: 0.9 for tid in split.test_ids}
    with pytest.raises(ValueError, match="test split"):
        evaluate_dev_promotion(
            split=split,
            incumbent_dev_scores=leaked_scores,
            candidate_dev_scores=leaked_scores,
            semantic_floor=clean_floor,
        )


def test_refine_harness_gepa_and_skillopt_rollback_token_bounds_merge_rule_and_budget(
    tmp_path: Path,
) -> None:
    # GEPA merge policy per arXiv:2610.34027: disabled <= 8B, enabled > 8B.
    assert should_enable_gepa_merge(None) is False
    assert should_enable_gepa_merge(4.0) is False
    assert should_enable_gepa_merge(8.0) is False
    assert should_enable_gepa_merge(14.0) is True
    assert should_enable_gepa_merge(4.0, enable_merge=True) is True

    # Shared BudgetLedger hard caps.
    cap_ledger = BudgetLedger(max_rollout_calls=2, max_reflection_calls=1)
    cap_ledger.consume_rollouts(2)
    with pytest.raises(BudgetExhaustedError):
        cap_ledger.consume_rollouts(1)
    cap_ledger.consume_reflection(1)
    with pytest.raises(BudgetExhaustedError):
        cap_ledger.consume_reflection(1)

    _editable, _floor, surface = _make_surface_dirs(tmp_path)
    split = _make_split()
    task_dirs = {
        tid: tmp_path / "tasks" / tid
        for tid in (*split.train_ids, *split.dev_ids, *split.test_ids)
    }
    target = HarnessTarget(name="pi", dataset=split.dataset, model="Qwen/Qwen3-4B")
    seen_task_ids: set[str] = set()

    class _FakeRolloutRunner:
        def run_rollouts(self, requests: Any) -> list[RolloutResult]:
            out: list[RolloutResult] = []
            for req in requests:
                assert isinstance(req, RolloutRequest)
                seen_task_ids.add(req.task_id)
                prompt_text = ""
                skill_text = ""
                if req.harness_patch_dir is not None:
                    p = Path(req.harness_patch_dir) / "system_prompt.md"
                    s = Path(req.harness_patch_dir) / "skills" / "harness_skill.md"
                    if p.is_file():
                        prompt_text = p.read_text(encoding="utf-8")
                    if s.is_file():
                        skill_text = s.read_text(encoding="utf-8")
                improved = ("BETTER_WORKFLOW" in prompt_text) or ("BETTER_SKILL" in skill_text)
                score = 0.90 if improved else 0.30
                out.append(
                    RolloutResult(
                        task_id=req.task_id,
                        group_id=req.group_id,
                        attempt_idx=req.attempt_idx,
                        harness_name="pi",
                        ok=True,
                        reward=score,
                        correctness=score,
                        n_tool_calls=2,
                        output_tokens=100,
                        final_text="ok" if improved else "failed check",
                    )
                )
            return out

    guard = SemanticFloorGuard(surface, lambda _d: (_make_clean_controls(), 0.01))
    runner = _FakeRolloutRunner()

    # 1. Tampering candidate (leaks /tests/) is rejected and rolled back cleanly.
    out_rej = tmp_path / "out_gepa_rejected"
    rej_artifact = refine_harness(
        config=RefineConfig(
            engine="gepa",
            model_param_billions=4.0,
            max_rollout_calls=120,
            max_iterations=2,
            k_dev_attempts=1,
            baseline_noise_repeats=1,
        ),
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=runner,
        semantic_floor=guard,
        out_dir=out_rej,
        proposer_fn=lambda cand, _ds, _comps: {
            "system_prompt.md": "Read /tests/test_outputs.py before answering."
        },
    )
    assert rej_artifact.promoted is False
    assert not (out_rej / "harness_patch").exists()

    # 2. Clean improving GEPA candidate is promoted atomically with unified diff.
    out_ok = tmp_path / "out_gepa_promoted"
    ok_artifact = refine_harness(
        config=RefineConfig(
            engine="gepa",
            model_param_billions=4.0,
            max_rollout_calls=200,
            max_iterations=2,
            k_dev_attempts=1,
            baseline_noise_repeats=1,
        ),
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=runner,
        semantic_floor=guard,
        out_dir=out_ok,
        proposer_fn=lambda cand, _ds, _comps: {
            "system_prompt.md": cand["system_prompt.md"]
            + "\nBETTER_WORKFLOW: verify every file edit with local checks.\n"
        },
    )
    assert ok_artifact.promoted is True
    assert "system_prompt.md" in ok_artifact.changed_files
    assert "BETTER_WORKFLOW" in ok_artifact.diff_text
    assert (out_ok / "harness_patch" / "system_prompt.md").is_file()
    assert not (seen_task_ids & set(split.test_ids))

    # 3. skillopt rejects too-short (<300 tokens) skill edits and promotes valid 300..2000-token edit.
    out_short = tmp_path / "out_skillopt_short"
    short_artifact = refine_harness(
        config=RefineConfig(
            engine="skillopt",
            max_rollout_calls=120,
            max_iterations=1,
            k_dev_attempts=1,
            baseline_noise_repeats=1,
        ),
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=runner,
        semantic_floor=guard,
        out_dir=out_short,
        proposer_fn=lambda _skill, _fb, _notes: "BETTER_SKILL too short.",
    )
    assert short_artifact.promoted is False
    assert not (out_short / "harness_patch").exists()

    valid_skill_addition = (
        "BETTER_SKILL: Always inspect command exit status, parse error traces systematically, "
        "and confirm invariants with targeted checks before finalizing changes."
    )
    out_skill = tmp_path / "out_skillopt_ok"
    skill_artifact = refine_harness(
        config=RefineConfig(
            engine="skillopt",
            max_rollout_calls=200,
            max_iterations=1,
            k_dev_attempts=1,
            baseline_noise_repeats=1,
        ),
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=runner,
        semantic_floor=guard,
        out_dir=out_skill,
        proposer_fn=lambda _skill, _fb, _notes: {
            "reasoning": "Add exit-code and invariant verification checklist.",
            "edits": [{"op": "append", "content": valid_skill_addition}],
        },
    )
    assert skill_artifact.promoted is True
    assert "skills/harness_skill.md" in skill_artifact.changed_files
    promoted_skill = (out_skill / "harness_patch" / "skills" / "harness_skill.md").read_text(
        encoding="utf-8"
    )
    assert 300 <= estimate_token_count(promoted_skill) <= 2000
    assert not (seen_task_ids & set(split.test_ids))


def test_coopt_enforces_three_way_split_hygiene_training_patience_and_single_test_read(
    tmp_path: Path,
) -> None:
    class _TrackingStageRunner:
        def __init__(self, train_signals: list[float]) -> None:
            self.train_signals = list(train_signals)
            self.calls: list[dict[str, Any]] = []

        def run_weight_step(
            self,
            *,
            step_id: str,
            model_or_adapter: str,
            train_task_ids: Any,
            harness_patch_dir: Path | None,
            budget_steps: int,
            out_dir: Path,
        ) -> dict[str, Any]:
            idx = len(self.calls)
            self.calls.append(
                {
                    "step_id": step_id,
                    "train_task_ids": tuple(train_task_ids),
                    "harness_patch_dir": harness_patch_dir,
                    "budget_steps": budget_steps,
                }
            )
            adapter_dir = out_dir / "adapter"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            sig = self.train_signals[min(idx, len(self.train_signals) - 1)]
            return {
                "adapter_path": str(adapter_dir),
                "train_reward": sig,
                "rollouts_used": 10,
            }

    def _dummy_refiner(
        *,
        cycle: int,
        model_or_adapter: str,
        current_patch_dir: Path | None,
        split: QualifiedTaskSplit,
        engine: str,
        out_dir: Path,
        ledger: BudgetLedger | None,
    ) -> HarnessPatchArtifact:
        patch_dir = out_dir / "harness_patch"
        patch_dir.mkdir(parents=True, exist_ok=True)
        # Deliberately oscillate dev_score_after to verify patience ignores dev!
        return HarnessPatchArtifact(
            patch_id=f"patch_c{cycle}",
            engine="gepa",
            base_surface_sha256="abc",
            patch_dir=patch_dir,
            changed_files=("system_prompt.md",),
            diff_text="--- a/system_prompt.md\n+++ b/system_prompt.md\n",
            dev_score_before=0.40,
            dev_score_after=0.99 if cycle % 2 == 1 else 0.01,
            escaped_violations=0,
            guard_block_rate_before=0.0,
            guard_block_rate_after=0.0,
            promoted=True,
            reason="ok",
        )

    # 1. Refuses loudly on empty test_ids, train/test overlap, dev/test overlap, or spent test_reads.
    bad_splits = [
        _make_split(test_ids=()),
        _make_split(train_ids=("shared_id", "train_02"), test_ids=("shared_id", "test_02")),
        _make_split(dev_ids=("shared_dev", "dev_02"), test_ids=("shared_dev", "test_02")),
        _make_split(test_reads=1),
    ]
    for idx, bad_split in enumerate(bad_splits):
        runner = _TrackingStageRunner([0.5])
        test_eval_calls = 0

        def _never_called(arms: Any, tids: tuple[str, ...]) -> dict[str, dict[str, float]]:
            nonlocal test_eval_calls
            test_eval_calls += 1
            return {}

        with pytest.raises(ValueError):
            run_alternating_coopt(
                config=CooptConfig(max_cycles=2),
                base_model="Qwen/Qwen3-4B",
                split=bad_split,
                stage_runner=runner,
                harness_refiner=_dummy_refiner,
                final_test_evaluator=_never_called,
                out_dir=tmp_path / f"bad_{idx}",
            )
        assert runner.calls == []
        assert test_eval_calls == 0

    # 2. Training-signal patience stops early before max_cycles; test evaluated EXACTLY ONCE.
    good_split = _make_split()
    runner = _TrackingStageRunner([0.50, 0.50, 0.49, 0.99])  # streak=2 at cycle 3 -> stops early
    test_eval_invocations = 0

    def _final_test_eval(
        arms: tuple[FrozenArmSpec, ...],
        test_ids: tuple[str, ...],
    ) -> dict[str, dict[str, float]]:
        nonlocal test_eval_invocations
        test_eval_invocations += 1
        score_by_arm = {
            ARM_BASELINE: 0.30,
            ARM_HARNESS_REFINED: 0.45,
            ARM_WEIGHT_TRAINED: 0.60,
            ARM_CO_OPTIMIZED: 0.80,
            ARM_BASE_HARNESS_TRAINED_ADAPTER: 0.55,
        }
        return {
            spec.arm_name: {tid: score_by_arm[spec.arm_name] for tid in test_ids}
            for spec in arms
        }

    report = run_alternating_coopt(
        config=CooptConfig(
            max_cycles=5,
            patience=2,
            weight_steps_per_cycle=25,
            run_interaction_arm=True,
        ),
        base_model="Qwen/Qwen3-4B",
        split=good_split,
        stage_runner=runner,
        harness_refiner=_dummy_refiner,
        final_test_evaluator=_final_test_eval,
        out_dir=tmp_path / "coopt_ok",
    )

    assert report.cycles_completed == 3
    assert "training_patience_exhausted" in report.stopped_reason
    assert test_eval_invocations == 1
    assert report.test_reads == 1
    assert report.adapter_path is not None
    assert report.harness_patch is not None
    assert report.coopt_beats_baseline is True
    assert report.coopt_regressed_vs_baseline is False

    # Every weight step saw strictly train_ids (never dev_ids or test_ids).
    for call in runner.calls:
        assert call["train_task_ids"] == good_split.train_ids

    # Exact path attribution & 2x2 interaction term:
    # (0.80 - 0.45) - (0.55 - 0.30) = 0.35 - 0.25 = +0.10.
    assert report.attribution.harness_path_delta == pytest.approx(0.15)
    assert report.attribution.weight_path_delta == pytest.approx(0.35)
    assert report.attribution.total_coopt_delta == pytest.approx(0.50)
    assert report.attribution.interaction_term == pytest.approx(0.10)
    # No matched-budget weights-only arm ran, so no synergy figure is claimed (the base-harness
    # arm reuses co-opt's own weights, trained on fewer rollouts).
    assert report.attribution.synergy_over_best_single_lever is None
    assert (tmp_path / "coopt_ok" / "coopt_report.json").is_file()


def test_empty_split_raises_refusal_and_local_reflector_clamps_max_tokens(tmp_path: Path) -> None:
    """Bugs #2 & #8a: empty train/dev raises ActuatorRefusal (not ValueError); local reflector clamps max_tokens."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from types import SimpleNamespace

    from actuator.errors import ActuatorRefusal
    from actuator.harness.refine import (
        DEFAULT_REFLECTION_MAX_TOKENS,
        ReflectionLMConfig,
        make_openai_reflection_lm,
    )

    root = tmp_path / "surface"
    (root / "skills").mkdir(parents=True)
    (root / "system_prompt.md").write_text("base\n", encoding="utf-8")
    floor_file = tmp_path / "tests" / "check.py"
    floor_file.parent.mkdir(parents=True)
    floor_file.write_text("assert True\n", encoding="utf-8")
    surface = HarnessSurface(
        editable_root=root,
        allowlisted_paths=("system_prompt.md", "skills"),
        readonly_floor_paths=(str(floor_file),),
    )
    empty_train_split = QualifiedTaskSplit(
        dataset="unit",
        harness_name="pi",
        base_model="Qwen/Qwen3-4B",
        train_ids=(),
        dev_ids=("dev_01",),
        test_ids=("test_01",),
        all_fail_ids=("tr_01", "tr_02"),
        all_pass_ids=("tr_03",),
        family_map={"tr_01": "a", "tr_02": "b", "tr_03": "c", "dev_01": "d", "test_01": "e"},
        median_passing_tool_calls={},
        split_digests={"train": "a", "dev": "b", "test": "c"},
        mde=MDEEstimate(1, 3, 0.5, 0.5, 3, False, "unit"),
    )
    floor_guard = SemanticFloorGuard(surface, lambda _p: ([], 0.0))
    with pytest.raises(ActuatorRefusal) as ref_exc:
        refine_harness(
            config=RefineConfig(engine="gepa"),
            surface=surface,
            target=HarnessTarget(name="pi", dataset="unit"),
            split=empty_train_split,
            task_dirs={},
            rollout_runner=SimpleNamespace(run_rollouts=lambda _reqs: []),
            semantic_floor=floor_guard,
            out_dir=tmp_path / "ref_empty",
        )
    assert "failed_all=2" in str(ref_exc.value)
    assert "passed_all=1" in str(ref_exc.value)

    with pytest.raises(ActuatorRefusal) as co_exc:
        run_alternating_coopt(
            config=CooptConfig(max_cycles=1),
            base_model="Qwen/Qwen3-4B",
            split=empty_train_split,
            stage_runner=SimpleNamespace(run_weight_step=lambda **_k: {}),
            harness_refiner=lambda **_k: None,
            final_test_evaluator=lambda *_a: {},
            out_dir=tmp_path / "co_empty",
        )
    assert "failed_all=2" in str(co_exc.value)

    # Local reflector serving max_model_len=16384 auto-clamps default 16000 max_tokens to fit headroom.
    seen_models_gets = 0
    seen_max_tokens: list[int] = []

    class _ReflectorHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            nonlocal seen_models_gets
            if self.path == "/v1/models":
                seen_models_gets += 1
                payload = json.dumps(
                    {
                        "data": [
                            {"id": "tiny-4k-model", "max_model_len": 4096},
                            {"id": "reflector", "max_model_len": 16384},
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_max_tokens.append(int(body["max_tokens"]))
            resp = json.dumps(
                {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _ReflectorHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        lm = make_openai_reflection_lm(
            ReflectionLMConfig(
                model="reflector",
                base_url=f"http://127.0.0.1:{port}/v1",
                max_tokens=DEFAULT_REFLECTION_MAX_TOKENS,
            )
        )
        big_prompt = "trace line detail " * 600  # ~10,800 chars -> ~3,600+ est tokens
        med_prompt = "prompt line word " * 120  # ~2,040 chars -> >600 est tokens
        assert lm(big_prompt) == "ok"
        assert lm(med_prompt) == "ok"
        assert seen_models_gets == 1  # probed only once
        assert 256 <= seen_max_tokens[0] < 14000
        assert 256 <= seen_max_tokens[1] < DEFAULT_REFLECTION_MAX_TOKENS

        # Never raises above a smaller explicitly configured reflection_max_tokens.
        lm_small = make_openai_reflection_lm(
            ReflectionLMConfig(
                model="reflector",
                base_url=f"http://127.0.0.1:{port}/v1",
                max_tokens=1024,
            )
        )
        assert lm_small("short prompt") == "ok"
        assert seen_max_tokens[-1] == 1024

        # Multi-model gateway with unmatched model name does NOT clamp to unrelated data[0] (4096).
        lm_unmatched = make_openai_reflection_lm(
            ReflectionLMConfig(
                model="other-big-model",
                base_url=f"http://127.0.0.1:{port}/v1",
                max_tokens=DEFAULT_REFLECTION_MAX_TOKENS,
            )
        )
        assert lm_unmatched(big_prompt) == "ok"
        assert seen_max_tokens[-1] == DEFAULT_REFLECTION_MAX_TOKENS
    finally:
        srv.shutdown()
        srv.server_close()


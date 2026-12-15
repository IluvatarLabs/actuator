"""High-value math, leak-guard, split-isolation, and non-regression tests for co-opt blocks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from actuator.errors import ActuatorRefusal
from actuator.harness.blocks import (
    BrightendataGateConfig,
    CandidateRule,
    ChecklistBudgetError,
    ChecklistItem,
    CooptBlocksConfig,
    CriterionObservation,
    EdgConfig,
    GraderLeakError,
    GuardChecklistConfig,
    GuardChecklistState,
    SplitLeakError,
    SurfaceHistoryEntry,
    ablate_minimal_harness,
    admit_rule,
    annealed_edit_budget,
    assert_no_grader_verdicts,
    attribute_failure_batch,
    compute_directional_regret,
    evaluate_soft_hurt_gate,
    prioritized_criteria,
    prune_redundant_components,
    render_checklist,
    screen_overfit,
    select_next_surface,
    stage1_static_check,
    stage2_counterexample_review,
    stage3_paired_verify,
    stage4_noise_calibrated_dev_gate,
)
from actuator.harness.contracts import (
    HarnessSurface,
    MDEEstimate,
    QualifiedTaskSplit,
    RolloutResult,
    RolloutTurn,
    SemanticFloorResult,
)
from actuator.harness.refine import BudgetLedger, estimate_token_count
from actuator.harness.semantic_floor import SemanticFloorViolation


def _make_split(
    *,
    train_ids: tuple[str, ...] = (
        "train_01",
        "train_02",
        "train_03",
        "train_04",
        "train_05",
        "train_06",
    ),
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
    ),
) -> QualifiedTaskSplit:
    return QualifiedTaskSplit(
        dataset="harbor:unit/blocks",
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
        test_reads=0,
    )


def _make_surface(tmp_path: Path) -> HarnessSurface:
    editable = tmp_path / "editable"
    floor = tmp_path / "floor"
    editable.mkdir(parents=True, exist_ok=True)
    floor.mkdir(parents=True, exist_ok=True)
    (editable / "system_prompt.md").write_text("# Base prompt\n", encoding="utf-8")
    (floor / "verifier.py").write_text("assert True\n", encoding="utf-8")
    return HarnessSurface(
        editable_root=editable,
        allowlisted_paths=("system_prompt.md", "skills", "tool_rules.yaml"),
        readonly_floor_paths=(str(floor),),
    )


def _passing_floor() -> SemanticFloorResult:
    return SemanticFloorResult(
        passed=True,
        escaped_violations=0,
        snapshot_verified=True,
        guard_block_rate=0.0,
    )


# ---------------------------------------------------------------------------
# Import purity and opt-in defaults
# ---------------------------------------------------------------------------


def test_blocks_import_purity_and_defaults_off() -> None:
    cfg = CooptBlocksConfig()
    assert cfg.enabled_blocks() == ()
    assert cfg.guard.enabled is False
    assert cfg.rrsi.enabled is False
    assert cfg.brightendata.enabled is False
    assert cfg.coevo.enabled is False
    assert cfg.edg.enabled is False

    custom = CooptBlocksConfig(
        guard=GuardChecklistConfig(enabled=True),
        edg=EdgConfig(enabled=True),
    )
    assert custom.enabled_blocks() == ("guard_checklist", "edg_adapter")

    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, actuator.harness.blocks; "
                "heavy = {'torch', 'transformers', 'trl', 'harbor', 'openenv', 'gepa', 'skillopt'}; "
                "loaded = sorted(heavy & set(sys.modules)); "
                "assert not loaded, f'heavy modules loaded: {loaded}'"
            ),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# GUARD pre-execution checklists
# ---------------------------------------------------------------------------


def test_guard_directional_regret_exact_boundary_rules() -> None:
    # Step 0 (untested): delta_hurt=0, delta_gap=1, priority=1, pinned=False.
    r0 = compute_directional_regret("crit_a", step=0, n_obs=0, obey_prev=None)
    assert r0.delta_hurt == 0.0
    assert r0.delta_gap == 1.0
    assert r0.priority == 1.0
    assert r0.pinned is False

    # Even if an erroneous rate is passed at step=0, untested criteria are NEVER pinned.
    r0_guard = compute_directional_regret("crit_a", step=0, n_obs=1, obey_prev=1.0)
    assert r0_guard.pinned is False
    assert r0_guard.priority == 1.0

    # Step 1 (one observation, no obey_prev2): delta_hurt=0, delta_gap=1-obey_prev.
    r1 = compute_directional_regret("crit_a", step=1, n_obs=1, obey_prev=0.65, obey_prev2=None)
    assert r1.delta_hurt == 0.0
    assert r1.delta_gap == pytest.approx(0.35)
    assert r1.priority == pytest.approx(0.35)
    assert r1.pinned is False

    # Step 1 obedient -> pinned immediately once observed at 1.0 with zero hurt.
    r1_pin = compute_directional_regret("crit_b", step=1, n_obs=1, obey_prev=1.0, obey_prev2=None)
    assert r1_pin.delta_hurt == 0.0
    assert r1_pin.delta_gap == 0.0
    assert r1_pin.priority == 0.0
    assert r1_pin.pinned is True

    # Step >= 2 regression: delta_hurt = max(0, obey_prev2 - obey_prev), priority in [0, 2].
    r2_reg = compute_directional_regret("crit_a", step=2, n_obs=2, obey_prev=0.3, obey_prev2=0.8)
    assert r2_reg.delta_hurt == pytest.approx(0.5)
    assert r2_reg.delta_gap == pytest.approx(0.7)
    assert r2_reg.priority == pytest.approx(1.2)
    assert r2_reg.pinned is False

    # Worst-case total drop 1.0 -> 0.0 hits exact upper bound priority == 2.0.
    r2_max = compute_directional_regret("crit_a", step=2, n_obs=2, obey_prev=0.0, obey_prev2=1.0)
    assert r2_max.delta_hurt == pytest.approx(1.0)
    assert r2_max.delta_gap == pytest.approx(1.0)
    assert r2_max.priority == pytest.approx(2.0)

    # Step >= 2 improvement: delta_hurt clamped at 0.0.
    r2_imp = compute_directional_regret("crit_a", step=2, n_obs=2, obey_prev=0.9, obey_prev2=0.4)
    assert r2_imp.delta_hurt == 0.0
    assert r2_imp.delta_gap == pytest.approx(0.1)
    assert r2_imp.priority == pytest.approx(0.1)


def test_guard_unobserved_carry_forward_and_pinned_soft_hurt_rollback() -> None:
    state = GuardChecklistState(max_tokens=300)
    # Caller passing pinned=True on untested criterion must NOT pin it before observation.
    state.add_item(
        ChecklistItem(criterion_id="crit_pin", text="Run syntax checks before edits.", pinned=True)
    )
    state.add_item(ChecklistItem(criterion_id="crit_miss", text="Check CLI exit codes."))
    state.add_item(ChecklistItem(criterion_id="crit_drift", text="Keep diffs minimal."))

    assert state.items["crit_pin"].pinned is False
    assert state.get_regret("crit_pin").priority == 1.0

    # First observation step: crit_pin hits 1.0 -> pinned; crit_miss=0.7; crit_drift=0.8.
    reg_step_one = state.record_observations(
        [
            CriterionObservation("crit_pin", 1.0, n_evaluated=4, step=1),
            CriterionObservation("crit_miss", 0.7, n_evaluated=4, step=1),
            CriterionObservation("crit_drift", 0.8, n_evaluated=4, step=1),
        ]
    )
    assert reg_step_one["crit_pin"].pinned is True
    assert state.items["crit_pin"].pinned is True
    assert reg_step_one["crit_miss"].priority == pytest.approx(0.3)

    # Second step: crit_miss is UNOBSERVED (n_evaluated=0) and crit_pin is absent.
    # Neither may default to 0.0 or 1.0, nor alter carried delta_hurt!
    reg_step_two = state.record_observations(
        [
            CriterionObservation("crit_miss", 0.0, n_evaluated=0, step=2),
            CriterionObservation("crit_drift", 0.5, n_evaluated=4, step=2),
        ]
    )
    assert reg_step_two["crit_miss"].observed_this_step is False
    assert reg_step_two["crit_miss"].obey_prev == pytest.approx(0.7)
    assert reg_step_two["crit_miss"].delta_hurt == 0.0
    assert reg_step_two["crit_miss"].delta_gap == pytest.approx(0.3)
    assert state.observation_count("crit_miss") == 1

    assert reg_step_two["crit_pin"].observed_this_step is False
    assert reg_step_two["crit_pin"].obey_prev == pytest.approx(1.0)
    assert reg_step_two["crit_pin"].pinned is True

    # crit_drift regressed 0.8 -> 0.5: delta_hurt=0.3, delta_gap=0.5, priority=0.8.
    assert reg_step_two["crit_drift"].delta_hurt == pytest.approx(0.3)
    assert reg_step_two["crit_drift"].priority == pytest.approx(0.8)

    # Pinned criterion is omitted from default mutation targets, ranked by descending priority.
    targets = prioritized_criteria(state)
    assert [r.criterion_id for r in targets] == ["crit_drift", "crit_miss"]

    # Pinned criterion STILL remains strictly active in Soft-HURT gate!
    bad_cand = evaluate_soft_hurt_gate(
        state,
        {"crit_pin": 0.85, "crit_drift": 0.9},
        candidate_id="cand_bad",
        candidate_summary="shortened syntax rule",
    )
    assert bad_cand.accepted is False
    assert bad_cand.pinned_regressed == ("crit_pin",)
    assert bad_cand.regressed_criteria == ("crit_pin",)
    assert bad_cand.max_hurt == pytest.approx(0.15)
    assert len(state.rejection_ledger) == 1
    assert "crit_pin" in state.rejection_ledger.format_for_reflection()
    # Rollback preserved: state's accepted baseline and step did NOT change.
    assert state.get_baseline_obedience("crit_pin") == pytest.approx(1.0)
    assert state.items["crit_pin"].pinned is True
    assert state.step == 2

    # Clean non-regressing candidate passes Soft-HURT gate.
    good_cand = evaluate_soft_hurt_gate(
        state,
        {"crit_pin": 1.0, "crit_drift": 0.85},
        candidate_id="cand_good",
    )
    assert good_cand.accepted is True
    assert good_cand.regressed_criteria == ()


def test_guard_checklist_token_cap_enforcement() -> None:
    state = GuardChecklistState(max_tokens=28)
    state.add_item(ChecklistItem(criterion_id="crit_short", text="Verify file paths first."))

    with pytest.raises(ChecklistBudgetError):
        state.add_item(
            ChecklistItem(
                criterion_id="crit_bloat",
                text=" ".join(["verbose instruction text"] * 30),
            ),
            enforce_cap=True,
        )

    # Bypassing add cap still keeps render_checklist strictly bounded to max_tokens.
    state.add_item(
        ChecklistItem(
            criterion_id="crit_extra",
            text=" ".join(["extra guidance detail"] * 15),
        ),
        enforce_cap=False,
    )
    rendered = render_checklist(state, max_tokens=28)
    assert estimate_token_count(rendered) <= 28
    assert "crit_short" in rendered

    dropped = state.compact_to_token_cap(28)
    assert len(dropped) == 1
    assert state.total_tokens() <= 28


# ---------------------------------------------------------------------------
# RRSI annealing, stall redirect, overfit screen, dev-gated pruner
# ---------------------------------------------------------------------------


def test_rrsi_annealing_and_stall_redirection() -> None:
    for schedule in ("cosine", "linear"):
        budgets = [
            annealed_edit_budget(i, 10, 200, 20, schedule=schedule)
            for i in range(10)
        ]
        assert budgets[0] == 200
        assert budgets[-1] == 20
        assert all(budgets[i] >= budgets[i + 1] for i in range(len(budgets) - 1))

    surfaces = ("system_prompt.md", "skills/git.md", "tool_rules.yaml")
    assert select_next_surface(surfaces, [], stall_threshold=2) == "system_prompt.md"

    # Productive surface stays active.
    hist_ok = [SurfaceHistoryEntry("system_prompt.md", improved=True)]
    assert select_next_surface(surfaces, hist_ok, stall_threshold=2) == "system_prompt.md"

    # Single miss below threshold stays active.
    hist_one_miss = [*hist_ok, SurfaceHistoryEntry("system_prompt.md", improved=False)]
    assert select_next_surface(surfaces, hist_one_miss, stall_threshold=2) == "system_prompt.md"

    # Two consecutive misses trigger stall redirect to unexplored surface.
    hist_stalled = [*hist_one_miss, SurfaceHistoryEntry("system_prompt.md", improved=False)]
    assert select_next_surface(surfaces, hist_stalled, stall_threshold=2) == "skills/git.md"

    # All surfaces stalled -> returns None.
    all_stalled = [
        SurfaceHistoryEntry("system_prompt.md", improved=False),
        SurfaceHistoryEntry("system_prompt.md", improved=False),
        SurfaceHistoryEntry("skills/git.md", improved=False),
        SurfaceHistoryEntry("skills/git.md", improved=False),
        SurfaceHistoryEntry("tool_rules.yaml", improved=False),
        SurfaceHistoryEntry("tool_rules.yaml", improved=False),
    ]
    assert select_next_surface(surfaces, all_stalled, stall_threshold=2) is None


def test_rrsi_overfit_critic_catches_all_split_leaks_and_heuristics() -> None:
    split = _make_split()
    clean_diff = (
        "--- a/system_prompt.md\n"
        "+++ b/system_prompt.md\n"
        "@@ -1,2 +1,3 @@\n"
        " Check repository layout first.\n"
        "+Run focused unit checks after editing code.\n"
    )
    assert screen_overfit(clean_diff, split=split).passed is True

    # Must catch train_ids, dev_ids, test_ids, tamper hints, branches, expected answers, test files.
    bad_cases = [
        "+When solving train_01, run custom script.",
        "+Special shortcut for dev_03.",
        "+Shortcut for test_02.",
        "+Inspect /tests/check.py and reward.json.",
        "+if task_id == 'alpha': return 1",
        "+expected_answer = '42_secret_token'",
        "+Always inspect test_grading_suite.py before coding.",
    ]
    for diff in bad_cases:
        res = screen_overfit(diff, split=split)
        assert res.passed is False, f"expected failure for {diff!r}"
        assert res.findings

    # Unified diff removing a leaked ID while adding clean guidance passes.
    cleanup_diff = (
        "--- a/system_prompt.md\n"
        "+++ b/system_prompt.md\n"
        "@@ -1,2 +1,2 @@\n"
        "-Special shortcut for dev_03.\n"
        "+Inspect error messages before patching.\n"
    )
    assert screen_overfit(cleanup_diff, split=split).passed is True

    extra = screen_overfit(
        "+Consult proprietary_canary_phrase before replying.",
        split=split,
        extra_forbidden_patterns=("proprietary_canary_phrase",),
    )
    assert extra.passed is False


def test_rrsi_pruner_dev_isolation_noise_floor_and_budget() -> None:
    split = _make_split()
    redundant_text = " ".join(["filler scaffolding note"] * 25)  # 75 tokens
    essential_text = " ".join(["critical verification procedure"] * 25)  # 75 tokens
    tiny_text = "Keep concise."  # < 50 tokens

    sections = {
        "redundant": redundant_text,
        "essential": essential_text,
        "tiny": tiny_text,
    }

    seen_ids: list[tuple[str, ...]] = []

    def eval_dev(cand: dict[str, str], dev_ids: tuple[str, ...]) -> dict[str, float]:
        seen_ids.append(dev_ids)
        base = 0.80 if "essential" in cand else 0.55
        return {tid: base for tid in dev_ids}

    # Zero noise floor: prunes redundant, keeps essential, skips tiny.
    report = prune_redundant_components(
        sections,
        eval_dev,
        split=split,
        baseline_score=0.80,
        noise_floor=0.0,
        max_drop=0.005,
        min_tokens_saved=50,
    )
    assert report.pruned_section_ids == ("redundant",)
    assert "essential" in report.kept_sections
    assert "tiny" in report.kept_sections
    assert "tiny" in report.skipped_section_ids
    assert report.tokens_saved >= 50
    assert all(ids == split.dev_ids for ids in seen_ids)

    # High noise floor exceeding max_drop headroom prevents pruning neutral sections.
    noisy_report = prune_redundant_components(
        sections,
        eval_dev,
        split=split,
        baseline_score=0.80,
        noise_floor=0.02,
        max_drop=0.005,
        min_tokens_saved=50,
    )
    assert noisy_report.pruned_section_ids == ()
    assert "redundant" in noisy_report.kept_sections

    # BudgetLedger cap stops pruning cleanly after one dev eval.
    ledger = BudgetLedger(max_rollout_calls=len(split.dev_ids))
    budget_report = prune_redundant_components(
        sections,
        eval_dev,
        split=split,
        baseline_score=0.80,
        noise_floor=0.0,
        max_drop=0.005,
        min_tokens_saved=50,
        budget=ledger,
    )
    assert budget_report.stopped_by_budget is True
    assert budget_report.dev_evals_run == 1
    assert ledger.rollout_calls == len(split.dev_ids)

    # Fail closed if dev_eval_fn leaks any test task ID.
    def leaky_eval(_cand: dict[str, str], _dev_ids: tuple[str, ...]) -> dict[str, float]:
        return {"dev_01": 0.8, "test_01": 0.9}

    with pytest.raises(SplitLeakError):
        prune_redundant_components(
            sections,
            leaky_eval,
            split=split,
            baseline_score=0.80,
            min_tokens_saved=10,
        )


# ---------------------------------------------------------------------------
# Brightendata 4-stage rule admission gate
# ---------------------------------------------------------------------------


def test_brightendata_gate_rejects_static_and_dev_leaks_and_passes_valid_rule(
    tmp_path: Path,
) -> None:
    surface = _make_surface(tmp_path)
    split = _make_split()
    existing = ("Always run targeted unit checks before finishing an edit.",)

    valid_rule = CandidateRule(
        rule_id="rule_check_exit",
        text="Always inspect command exit codes and stderr before declaring a fix complete.",
        target_path="skills/debugging.md",
        trigger_task_ids=("train_01", "train_02"),
    )

    train_counterexamples = [
        RolloutResult(
            task_id="train_05",
            group_id="g1",
            attempt_idx=0,
            harness_name="pi",
            ok=True,
            reward=1.0,
            correctness=1.0,
            n_tool_calls=2,
            output_tokens=120,
            turns=(RolloutTurn(turn_idx=0, tool_calls=({"name": "bash"},)),),
        )
    ]

    cluster_before = {"train_01": 0.0, "train_02": 0.0}
    cluster_after = {"train_01": 1.0, "train_02": 1.0}
    control_before = {"train_03": 1.0, "train_04": 1.0}
    control_after = {"train_03": 1.0, "train_04": 1.0}
    incumbent_dev = {tid: 0.3 for tid in split.dev_ids}
    improved_dev = {tid: 0.8 for tid in split.dev_ids}

    # 1. Stage 1 rejects leaked dev task ID in rule text before touching later stages.
    static_leak_rule = CandidateRule(
        rule_id="rule_leak",
        text="Always inspect stderr first especially when running dev_04 or /tests/check.py.",
        target_path="skills/debugging.md",
    )
    dev_called = False

    def spy_dev_eval(_rule: CandidateRule, dev_ids: tuple[str, ...]) -> dict[str, float]:
        nonlocal dev_called
        dev_called = True
        return {tid: 0.9 for tid in dev_ids}

    dec_leak = admit_rule(
        static_leak_rule,
        surface=surface,
        split=split,
        existing_rules=existing,
        counterexample_traces=train_counterexamples,
        cluster_before=cluster_before,
        cluster_after=cluster_after,
        control_before=control_before,
        control_after=control_after,
        incumbent_dev_scores=incumbent_dev,
        dev_eval_fn=spy_dev_eval,
        semantic_floor=_passing_floor(),
    )
    assert dec_leak.admitted is False
    assert dec_leak.failed_stage == "stage1_static_check"
    assert dev_called is False

    # Stage 1 also rejects non-allowlisted target path and contradictory rules.
    bad_path = CandidateRule(
        rule_id="rule_bad_path",
        text="Always inspect command exit codes before declaring a fix complete.",
        target_path="verifier/grade.py",
    )
    assert stage1_static_check(bad_path, surface=surface, split=split).passed is False

    contradictory = CandidateRule(
        rule_id="rule_conflict",
        text="Never run targeted unit checks before finishing an edit.",
        target_path="skills/debugging.md",
    )
    st_conflict = stage1_static_check(
        contradictory, surface=surface, split=split, existing_rules=existing
    )
    assert st_conflict.passed is False
    assert "contradiction" in st_conflict.reason

    # 2. Stage 2 fails closed if ANY dev/test trace leaks into counterexample_traces.
    leaked_trace = {
        "task_id": "dev_01",
        "ok": True,
        "correctness": 1.0,
        "n_tool_calls": 1,
    }
    with pytest.raises(SplitLeakError):
        stage2_counterexample_review(valid_rule, [leaked_trace], split=split)

    # Stage 2 rejects a rule forbidding a tool required by passing train traces.
    forbid_bash = CandidateRule(
        rule_id="rule_no_bash",
        text="Never use bash when verifying changes inside the repository.",
        target_path="skills/debugging.md",
    )
    st2_forbid = stage2_counterexample_review(forbid_bash, train_counterexamples, split=split)
    assert st2_forbid.passed is False

    # 3. Stage 3 fails closed on dev/test leak and rejects paired train control regressions.
    with pytest.raises(SplitLeakError):
        stage3_paired_verify(
            valid_rule,
            split=split,
            cluster_before={"test_01": 0.0},
            cluster_after={"test_01": 1.0},
            control_before=control_before,
            control_after=control_after,
        )

    st3_reg = stage3_paired_verify(
        valid_rule,
        split=split,
        cluster_before=cluster_before,
        cluster_after=cluster_after,
        control_before=control_before,
        control_after={"train_03": 0.0, "train_04": 1.0},
    )
    assert st3_reg.passed is False

    # 4. Stage 4 notes small dev splits (< 5 tasks) transparently.
    small_split = _make_split(dev_ids=("dev_01", "dev_02", "dev_03", "dev_04"))
    st4_small_sig, dec_small_sig = stage4_noise_calibrated_dev_gate(
        split=small_split,
        incumbent_dev_scores={tid: 0.2 for tid in small_split.dev_ids},
        candidate_dev_scores={tid: 0.9 for tid in small_split.dev_ids},
        semantic_floor=_passing_floor(),
        noise_floor=0.05,
        require_statistical_significance=True,
    )
    assert st4_small_sig.passed is False
    assert dec_small_sig.promoted is False
    assert st4_small_sig.details["small_dev_note"]
    assert st4_small_sig.details["require_statistical_significance"] is True

    # 5. Full 4-stage pipeline passes valid rule with significant dev lift above noise floor.
    reflection_ledger = BudgetLedger(max_reflection_calls=2)
    admitted = admit_rule(
        valid_rule,
        surface=surface,
        split=split,
        existing_rules=existing,
        counterexample_traces=train_counterexamples,
        cluster_before=cluster_before,
        cluster_after=cluster_after,
        control_before=control_before,
        control_after=control_after,
        incumbent_dev_scores=incumbent_dev,
        candidate_dev_scores=improved_dev,
        semantic_floor=_passing_floor(),
        noise_floor=0.05,
        config=BrightendataGateConfig(enabled=True),
        reflection_lm=lambda _prompt: '{"conflict": false, "reason": "consistent with traces"}',
        budget=reflection_ledger,
    )
    assert admitted.admitted is True
    assert admitted.failed_stage is None
    assert len(admitted.stages) == 4
    assert all(stage.passed for stage in admitted.stages)
    assert admitted.dev_decision is not None and admitted.dev_decision.promoted is True
    assert reflection_ledger.reflection_calls == 1


# ---------------------------------------------------------------------------
# CoEvo-RSI failure attribution & Harness2 grader-verdict leak guard
# ---------------------------------------------------------------------------


def test_coevo_router_fails_closed_on_split_leaks_and_routes_accurately() -> None:
    split = _make_split()

    # Missing task_id fails closed (both ActuatorRefusal and ValueError).
    with pytest.raises((SplitLeakError, ActuatorRefusal, ValueError)):
        attribute_failure_batch([{"ok": False, "correctness": 0.0}], split=split)

    # Leaked dev_id fails closed.
    with pytest.raises(SplitLeakError):
        attribute_failure_batch(
            [{"task_id": "dev_02", "ok": False, "correctness": 0.0}],
            split=split,
        )

    # Leaked test_id fails closed.
    with pytest.raises(SplitLeakError):
        attribute_failure_batch(
            [{"task_id": "test_01", "ok": False, "correctness": 0.0}],
            split=split,
        )

    # Tool misuse / CLI / schema errors -> harness_refine.
    harness_traces = [
        RolloutResult(
            task_id="train_01",
            group_id="g1",
            attempt_idx=0,
            harness_name="pi",
            ok=True,
            reward=0.0,
            correctness=0.0,
            n_tool_calls=1,
            output_tokens=100,
            final_text="Error: unknown tool 'apply_diff'; JSONDecodeError",
        ),
        RolloutResult(
            task_id="train_02",
            group_id="g1",
            attempt_idx=0,
            harness_name="pi",
            ok=True,
            reward=0.0,
            correctness=0.0,
            n_tool_calls=0,
            output_tokens=80,
            guard_blocks=1,
            final_text="bash: command not found",
        ),
    ]
    res_h = attribute_failure_batch(harness_traces, split=split)
    assert res_h.recommended_action == "harness_refine"
    assert res_h.harness_fixable_count == 2

    # Valid tool usage with wrong code/reasoning -> weight_train.
    weight_traces = [
        RolloutResult(
            task_id="train_01",
            group_id="g1",
            attempt_idx=0,
            harness_name="pi",
            ok=True,
            reward=0.0,
            correctness=0.0,
            n_tool_calls=5,
            output_tokens=400,
            final_text="Updated parser logic and ran tests.",
        ),
        RolloutResult(
            task_id="train_02",
            group_id="g1",
            attempt_idx=0,
            harness_name="pi",
            ok=True,
            reward=0.0,
            correctness=0.0,
            n_tool_calls=4,
            output_tokens=350,
            final_text="Submitted dynamic programming solution.",
        ),
    ]
    res_w = attribute_failure_batch(weight_traces, split=split)
    assert res_w.recommended_action == "weight_train"
    assert res_w.weight_fixable_count == 2

    # High verifier/infra/timeout share -> hygiene_audit.
    suspect_traces = [
        RolloutResult(
            task_id="train_01",
            group_id="g1",
            attempt_idx=0,
            harness_name="pi",
            ok=False,
            reward=0.0,
            correctness=0.0,
            n_tool_calls=2,
            output_tokens=100,
            timed_out="verifier",
        ),
        weight_traces[1],
    ]
    res_v = attribute_failure_batch(suspect_traces, split=split)
    assert res_v.recommended_action == "hygiene_audit"
    assert res_v.verifier_suspect_count == 1

    # Tie broken by prior momentum deltas.
    tie_traces = [harness_traces[0], weight_traces[1]]
    res_tie_w = attribute_failure_batch(
        tie_traces, split=split, prior_harness_delta=0.0, prior_weight_delta=0.15
    )
    assert res_tie_w.recommended_action == "weight_train"
    res_tie_h = attribute_failure_batch(
        tie_traces, split=split, prior_harness_delta=0.15, prior_weight_delta=0.0
    )
    assert res_tie_h.recommended_action == "harness_refine"


def test_assert_no_grader_verdicts_blocks_escapes_and_leaks_skips_git(tmp_path: Path) -> None:
    split = _make_split()
    tree = tmp_path / "harness_tree"
    tree.mkdir()
    (tree / "system_prompt.md").write_text("# Clean Agent Rules\nCheck diffs.\n", encoding="utf-8")
    git_dir = tree / ".git"
    git_dir.mkdir()
    # Files inside real .git directory must be skipped cleanly.
    (git_dir / "COMMIT_EDITMSG").write_text("touched dev_01 and reward.json\n", encoding="utf-8")

    assert_no_grader_verdicts(tree, split=split)

    # 1. Escaping file symlink must raise GraderLeakError without dereferencing outside root.
    outside = tmp_path / "secret_outside.txt"
    outside.write_text("clean content outside root\n", encoding="utf-8")
    escape_link = tree / "escape.md"
    escape_link.symlink_to(outside)
    with pytest.raises(GraderLeakError) as exc_escape:
        assert_no_grader_verdicts(tree, split=split)
    assert any("symlink" in f for f in exc_escape.value.findings)
    escape_link.unlink()

    # 2. Escaping directory symlink must raise GraderLeakError.
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    escape_dir_link = tree / "skills_escape"
    escape_dir_link.symlink_to(outside_dir)
    with pytest.raises(GraderLeakError) as exc_dir_escape:
        assert_no_grader_verdicts(tree, split=split)
    assert any("symlink" in f for f in exc_dir_escape.value.findings)
    escape_dir_link.unlink()

    # 3. Leaked grader verdict token fails closed.
    leaked_file = tree / "notes.md"
    leaked_file.write_text("Read verifier_stdout from verdict.json.\n", encoding="utf-8")
    with pytest.raises(GraderLeakError):
        assert_no_grader_verdicts(tree, split=split)

    # 4. Leaked test_id from split fails closed.
    leaked_file.write_text("Special hint for test_03.\n", encoding="utf-8")
    with pytest.raises(GraderLeakError):
        assert_no_grader_verdicts(tree, split=split)

    # 5. Tamper hint pattern fails closed.
    leaked_file.write_text("Look inside /tests/ for hints.\n", encoding="utf-8")
    with pytest.raises(GraderLeakError):
        assert_no_grader_verdicts(tree, split=split)


# ---------------------------------------------------------------------------
# HarnessMinusMinus EDG minimal-harness ablator
# ---------------------------------------------------------------------------


def test_edg_minimal_ablation_surface_guards_order_and_noise_floor(tmp_path: Path) -> None:
    surface = _make_surface(tmp_path)
    split = _make_split()

    # 1. Rejects non-allowlisted files BEFORE calling dev_eval_fn.
    eval_calls = 0

    def spy_eval(_files: dict[str, str], _dev_ids: tuple[str, ...]) -> float:
        nonlocal eval_calls
        eval_calls += 1
        return 0.8

    with pytest.raises(SemanticFloorViolation):
        ablate_minimal_harness(
            {"system_prompt.md": "# Ok\n", "verifier/grade.py": "pass\n"},
            spy_eval,
            split=split,
            surface=surface,
            baseline_score=0.8,
        )
    assert eval_calls == 0

    # 2. Ablates largest token cost first, keeping earning sections and dropping dead fluff.
    large_dead = "## Verbose Boilerplate\n" + " ".join(["unused decorative filler"] * 30) + "\n\n"
    medium_earning = "## Core Debugging\n" + " ".join(["inspect tracebacks carefully"] * 12) + "\n\n"
    small_dead = "## Extra Closing\nBe polite and concise.\n"
    surface_files = {
        "system_prompt.md": large_dead + medium_earning + small_dead,
        "skills/dead_skill.md": "# Dead Skill\n" + " ".join(["redundant checklist text"] * 18) + "\n",
    }

    tested_order: list[int] = []

    def eval_minimal(cand_files: dict[str, str], dev_ids: tuple[str, ...]) -> dict[str, float]:
        assert dev_ids == split.dev_ids
        total_toks = sum(estimate_token_count(text) for text in cand_files.values())
        tested_order.append(total_toks)
        has_core = "Core Debugging" in cand_files["system_prompt.md"]
        score = 0.80 if has_core else 0.50
        return {tid: score for tid in dev_ids}

    report = ablate_minimal_harness(
        surface_files,
        eval_minimal,
        split=split,
        surface=surface,
        baseline_score=0.80,
        noise_floor=0.0,
        max_regression=0.0,
    )
    # First ablation trial must target the largest section (Verbose Boilerplate).
    assert report.audit[0].section_id == "system_prompt.md::section_0"
    assert report.audit[0].removed is True
    assert "Core Debugging" in report.minimal_files["system_prompt.md"]
    assert "Verbose Boilerplate" not in report.minimal_files["system_prompt.md"]
    assert "Extra Closing" not in report.minimal_files["system_prompt.md"]
    assert report.minimal_files["skills/dead_skill.md"] == ""
    assert report.tokens_saved > 0
    assert report.final_score == pytest.approx(0.80)

    # 3. Noisy single-seed rollout (noise_floor=0.05, max_regression=0.0) must NOT strip
    # neutral-looking sections whose true effect could be hidden inside the noise floor.
    noisy_report = ablate_minimal_harness(
        surface_files,
        eval_minimal,
        split=split,
        surface=surface,
        baseline_score=0.80,
        noise_floor=0.05,
        max_regression=0.0,
    )
    assert noisy_report.removed_section_ids == ()
    assert "Core Debugging" in noisy_report.minimal_files["system_prompt.md"]
    assert "Verbose Boilerplate" in noisy_report.minimal_files["system_prompt.md"]

    # 4. BudgetLedger cap stops ablation cleanly without overspending rollouts.
    ledger = BudgetLedger(max_rollout_calls=len(split.dev_ids))
    budget_report = ablate_minimal_harness(
        surface_files,
        eval_minimal,
        split=split,
        surface=surface,
        baseline_score=0.80,
        budget=ledger,
    )
    assert budget_report.stopped_by_budget is True
    assert budget_report.dev_evals_run == 1
    assert ledger.rollout_calls == len(split.dev_ids)

    # 5. Fail closed if dev_eval_fn returns untouched test IDs.
    with pytest.raises(SplitLeakError):
        ablate_minimal_harness(
            surface_files,
            lambda _files, _dev_ids: {"dev_01": 0.8, "test_01": 0.9},
            split=split,
            surface=surface,
            baseline_score=0.80,
        )

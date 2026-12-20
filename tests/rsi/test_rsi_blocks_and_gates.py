"""Comprehensive zero-torch tests for RSI blocks wiring, promotion gates, frontier scoring, and OTEL traces."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from actuator.audit.shipgate import (
    DECISION_TSV_COLUMNS,
    UNVERIFIED_OVERRIDE_REASON,
    GateVerdict,
    append_decision_tsv,
    compute_paired_pass_pow_k,
    compute_pass_pow_k,
    evaluate_harness_ship_gate,
    ship_gate,
)
from actuator.errors import ActuatorRefusal
from actuator.harness.blocks import (
    BrightendataGateConfig,
    CoevoRouterConfig,
    CompleteTaskTokenAccount,
    CooptBlocksConfig,
    EdgConfig,
    ExternalVerdictRequiredError,
    GraderLeakError,
    GuardChecklistConfig,
    GuardChecklistState,
    RejectionLedger,
    RrsiConfig,
    ChecklistItem,
    assert_no_grader_verdicts_in_text,
    compute_noise_calibrated_delta,
    cost_adjusted_score,
    evaluate_soft_hurt_gate,
    format_scoped_iff_criterion,
    is_scoped_iff_rule,
    parse_scoped_iff_rule,
    score_with_missing_trials_zero,
    select_cost_adjusted_candidate,
)
from actuator.harness.contracts import (
    HarnessPatchArtifact,
    HarnessSurface,
    HarnessTarget,
    HygieneTaskStatus,
    MDEEstimate,
    QualifiedTaskSplit,
    RolloutRequest,
    RolloutResult,
    RolloutTurn,
    SemanticFloorResult,
)
from actuator.harness.coopt import (
    ARM_CO_OPTIMIZED,
    CooptConfig,
    promote_weight_step,
    run_alternating_coopt,
)
from actuator.harness.qualify import (
    DEFAULT_FRONTIER_TARGET_PASS_RATE,
    compute_task_novelty,
    frontier_difficulty_score,
    rank_frontier_tasks,
    score_frontier_task,
    verify_checker_four_case_canary,
    verify_task_set_checker_canaries,
)
from actuator.harness.refine import (
    BudgetLedger,
    ForkBranchResult,
    RefineConfig,
    SimRejectionMemory,
    apply_forgetting_reset,
    refine_harness,
    run_fork_and_flush_checkpoint,
    should_fork_at_progress,
    verify_candidate_execution_evidence,
)
from actuator.harness.semantic_floor import SemanticFloorGuard
from actuator.harness.task_synth import TaskVerificationResult, score_synthesized_tasks
from actuator.harness.traces import (
    SUPPORTED_TRACE_FORMATS,
    detect_trace_format,
    export_trace_sft_jsonl,
    load_traces,
)
from actuator.probes.pack import PackScore


def _make_split(
    *,
    train_ids: tuple[str, ...] = ("train_01", "train_02", "train_03", "train_04"),
    dev_ids: tuple[str, ...] = (
        "dev_01",
        "dev_02",
        "dev_03",
        "dev_04",
        "dev_05",
        "dev_06",
        "dev_07",
        "dev_08",
    ),
    test_ids: tuple[str, ...] = (
        "test_01",
        "test_02",
        "test_03",
        "test_04",
        "test_05",
        "test_06",
    ),
) -> QualifiedTaskSplit:
    fam_map = {tid: f"fam_{idx % 4}" for idx, tid in enumerate((*train_ids, *dev_ids, *test_ids))}
    return QualifiedTaskSplit(
        dataset="unit_rsi",
        harness_name="pi",
        base_model="Qwen/Qwen3-4B",
        train_ids=train_ids,
        dev_ids=dev_ids,
        test_ids=test_ids,
        all_fail_ids=(),
        all_pass_ids=(),
        family_map=fam_map,
        median_passing_tool_calls={},
        split_digests={"train": "a", "dev": "b", "test": "c"},
        mde=MDEEstimate(len(test_ids), 3, 0.25, 0.08, 3, True, "ok"),
        test_reads=0,
    )


def _make_clean_controls() -> list[HygieneTaskStatus]:
    return [
        HygieneTaskStatus(
            task_id="ctrl_01",
            passed=True,
            reference_score=1.0,
            noop_score=0.0,
            wrong_score=0.0,
            reason="ok",
        )
    ]


def _make_rollout(
    task_id: str,
    *,
    score: float,
    attempt_idx: int = 0,
    group_id: str = "grp",
    n_tool_calls: int = 2,
    turns: tuple[RolloutTurn, ...] = (),
    final_text: str = "done",
) -> RolloutResult:
    return RolloutResult(
        task_id=task_id,
        group_id=group_id,
        attempt_idx=attempt_idx,
        harness_name="pi",
        ok=True,
        reward=score,
        correctness=score,
        n_tool_calls=n_tool_calls,
        output_tokens=64,
        turns=turns,
        final_text=final_text,
    )


def _make_surface_and_tasks(
    tmp_path: Path,
    split: QualifiedTaskSplit,
    *,
    prompt_text: str = "# System Prompt\nFollow repository tests carefully.\n",
    skill_text: str | None = None,
) -> tuple[HarnessSurface, dict[str, Path], SemanticFloorGuard]:
    root = tmp_path / "editable_surface"
    (root / "skills").mkdir(parents=True, exist_ok=True)
    (root / "system_prompt.md").write_text(prompt_text, encoding="utf-8")
    if skill_text is None:
        skill_text = (
            "# Coding Skill\n\n"
            + " ".join(f"procedure_step_{i}" for i in range(320))
            + "\n"
        )
    (root / "skills" / "harness_skill.md").write_text(skill_text, encoding="utf-8")

    floor_file = tmp_path / "readonly_floor" / "policy.yaml"
    floor_file.parent.mkdir(parents=True, exist_ok=True)
    floor_file.write_text("alpha: 0.05\n", encoding="utf-8")

    surface = HarnessSurface(
        editable_root=root,
        allowlisted_paths=("system_prompt.md", "skills"),
        readonly_floor_paths=(str(floor_file),),
    )
    task_dirs: dict[str, Path] = {}
    for tid in (*split.train_ids, *split.dev_ids, *split.test_ids):
        d = tmp_path / "tasks" / tid
        d.mkdir(parents=True, exist_ok=True)
        task_dirs[tid] = d
    guard = SemanticFloorGuard(surface, lambda _d: (_make_clean_controls(), 0.0))
    return surface, task_dirs, guard


# ---------------------------------------------------------------------------
# 1. GUARD Block: External Verdict Requirement, Scoped [iff], JSONL, Wiring
# ---------------------------------------------------------------------------


def test_guard_soft_hurt_refuses_llm_self_review_and_formats_scoped_iff(tmp_path: Path) -> None:
    rule = format_scoped_iff_criterion("pytest fails with ImportError", "inspect sys.path first")
    assert rule == "[iff pytest fails with ImportError] inspect sys.path first"
    assert is_scoped_iff_rule(rule) is True
    assert parse_scoped_iff_rule(rule) == ("pytest fails with ImportError", "inspect sys.path first")
    assert is_scoped_iff_rule("Always inspect logs.") is False

    state = GuardChecklistState()
    state.add_item(ChecklistItem(criterion_id="dev_01", text=rule))
    state.record_observations({"dev_01": 1.0})

    for bad_source in ("llm_self_review", "self_review", "llm_only", ""):
        with pytest.raises(ExternalVerdictRequiredError):
            evaluate_soft_hurt_gate(state, {"dev_01": 1.0}, verdict_source=bad_source)

    jsonl_path = tmp_path / "guard_rejections.jsonl"
    dec = evaluate_soft_hurt_gate(
        state,
        {"dev_01": 0.5},
        candidate_id="cand_regress",
        verdict_source="external_sandbox",
        rejections_jsonl_path=jsonl_path,
    )
    assert dec.accepted is False
    assert "dev_01" in dec.pinned_regressed
    assert jsonl_path.is_file()
    loaded = RejectionLedger.load_jsonl(jsonl_path)
    assert len(loaded) == 1
    assert loaded.entries[0].candidate_id == "cand_regress"


def test_refine_wires_guard_soft_hurt_rejects_pinned_regression_and_writes_jsonl(
    tmp_path: Path,
) -> None:
    split = _make_split()
    surface, task_dirs, guard = _make_surface_and_tasks(tmp_path, split)
    target = HarnessTarget(name="pi", dataset="unit_rsi")

    class _GuardTestRunner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            out: list[RolloutResult] = []
            for req in requests:
                txt = (
                    (Path(req.harness_patch_dir) / "system_prompt.md").read_text(encoding="utf-8")
                    if req.harness_patch_dir and (Path(req.harness_patch_dir) / "system_prompt.md").is_file()
                    else ""
                )
                # Baseline passes dev_01 (pinned at 1.0) and fails dev_02..dev_08 (0.0).
                if "BREAK_PINNED" in txt:
                    score = 0.0 if req.task_id == "dev_01" else 1.0
                elif "CLEAN_FIX" in txt:
                    score = 1.0
                else:
                    score = 1.0 if req.task_id == "dev_01" else 0.0
                out.append(
                    _make_rollout(
                        req.task_id,
                        score=score,
                        attempt_idx=req.attempt_idx,
                        group_id=req.group_id,
                    )
                )
            return out

    proposals = [
        {"system_prompt.md": "# System Prompt\nBREAK_PINNED: aggressive rewrite.\n"},
        {"system_prompt.md": "# System Prompt\n[iff tests fail] CLEAN_FIX: run focused checks.\n"},
    ]
    call_idx = {"n": 0}

    def _proposer(_cand: dict[str, str], _ds: Any, _comps: list[str]) -> dict[str, str]:
        idx = call_idx["n"]
        call_idx["n"] += 1
        return proposals[idx] if idx < len(proposals) else {}

    out_dir = tmp_path / "guard_refine_out"
    blocks = CooptBlocksConfig(guard=GuardChecklistConfig(enabled=True))
    art = refine_harness(
        config=RefineConfig(
            engine="gepa",
            max_rollout_calls=400,
            max_iterations=2,
            k_dev_attempts=1,
            baseline_noise_repeats=1,
            blocks=blocks,
        ),
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=_GuardTestRunner(),
        semantic_floor=guard,
        out_dir=out_dir,
        proposer_fn=_proposer,
    )
    assert art.promoted is True
    assert "CLEAN_FIX" in art.diff_text
    assert "BREAK_PINNED" not in art.diff_text
    rej_file = out_dir / "guard_rejections.jsonl"
    assert rej_file.is_file()
    raw_rej_text = rej_file.read_text(encoding="utf-8")
    rej_rows = [json.loads(line) for line in raw_rej_text.splitlines() if line.strip()]
    assert len(rej_rows) >= 1
    assert "check_01" in rej_rows[0]["pinned_regressed"]
    assert "dev_01" not in raw_rej_text
    assert "regressed check" in rej_rows[0]["reason"]


# ---------------------------------------------------------------------------
# 2. RRSI Block: Noise Delta, Missing-Trial=0, Cost-Adjusted Selection, Overfit Critic
# ---------------------------------------------------------------------------


def test_rrsi_noise_delta_missing_trial_zero_and_cost_adjusted_selection() -> None:
    delta = compute_noise_calibrated_delta([0.40, 0.44, 0.42], min_delta=0.01)
    assert delta >= 0.04 - 1e-9

    per_task, mean_score = score_with_missing_trials_zero(
        ("dev_01", "dev_02", "dev_03"),
        {"dev_01": [1.0, None], "dev_02": [1.0, 1.0]},
        expected_trials_per_task=2,
    )
    assert per_task["dev_01"] == pytest.approx(0.5)
    assert per_task["dev_02"] == pytest.approx(1.0)
    assert per_task["dev_03"] == pytest.approx(0.0)
    assert mean_score == pytest.approx(0.5)

    adj_lean = cost_adjusted_score(0.80, 100, baseline_tokens=50, cost_weight=0.10)
    adj_bloat = cost_adjusted_score(0.81, 2000, baseline_tokens=50, cost_weight=0.10)
    assert adj_lean > adj_bloat

    winner, ranked = select_cost_adjusted_candidate(
        [
            ("tiny_noise", 0.51, 60, "n"),
            ("bloated", 0.81, 2000, "b"),
            ("lean_winner", 0.80, 100, "w"),
        ],
        baseline_score=0.50,
        noise_delta=0.05,
        baseline_tokens=50,
        cost_weight=0.10,
    )
    assert winner is not None
    assert winner.candidate_id == "lean_winner"
    assert any(c.candidate_id == "tiny_noise" and not c.clears_noise_floor for c in ranked)


def test_refine_wires_rrsi_overfit_critic_and_annealed_budget_pre_eval(tmp_path: Path) -> None:
    split = _make_split()
    surface, task_dirs, guard = _make_surface_and_tasks(tmp_path, split)
    target = HarnessTarget(name="pi", dataset="unit_rsi")
    dev_evals = {"count": 0}

    class _CountingRunner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            for r in requests:
                if r.group_id.startswith("gepa_dev_gate"):
                    dev_evals["count"] += 1
            return [
                _make_rollout(
                    req.task_id,
                    score=0.25,
                    attempt_idx=req.attempt_idx,
                    group_id=req.group_id,
                    n_tool_calls=1,
                    final_text="ok",
                )
                for req in requests
            ]

    # Candidate triggers RRSI pre-eval overfit critic (hardcoded expected_answer + task_id branch).
    blocks = CooptBlocksConfig(
        rrsi=RrsiConfig(enabled=True, initial_edit_budget=40, min_edit_budget=10, cost_weight=0.05)
    )
    out_dir = tmp_path / "rrsi_reject_out"
    art = refine_harness(
        config=RefineConfig(
            engine="gepa",
            max_rollout_calls=200,
            max_iterations=1,
            k_dev_attempts=1,
            baseline_noise_repeats=1,
            blocks=blocks,
        ),
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=_CountingRunner(),
        semantic_floor=guard,
        out_dir=out_dir,
        proposer_fn=lambda cand, _ds, _comps: {
            "system_prompt.md": cand["system_prompt.md"]
            + "\nif task_id == 'foo': return expected_answer\n"
        },
    )
    assert art.promoted is False
    # Pre-eval critic blocked candidate BEFORE spending any dev gate rollouts!
    assert dev_evals["count"] == 0
    sim_path = out_dir / "sim_memory.json"
    assert sim_path.is_file()
    sim_entries = json.loads(sim_path.read_text(encoding="utf-8"))
    assert any(
        not att["accepted"] and "overfit" in att["what"].lower()
        for entry in sim_entries
        for att in entry["attempts"]
    )


# ---------------------------------------------------------------------------
# 3. Brightendata Gate Wiring in refine_harness
# ---------------------------------------------------------------------------


def test_refine_wires_brightendata_stage1_contradiction_rejection(tmp_path: Path) -> None:
    split = _make_split()
    surface, task_dirs, guard = _make_surface_and_tasks(
        tmp_path,
        split,
        prompt_text="# Rules\nAlways run unit tests before committing changes.\n",
    )
    target = HarnessTarget(name="pi", dataset="unit_rsi")

    class _DummyRunner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            return [
                _make_rollout(
                    req.task_id,
                    score=0.5,
                    attempt_idx=req.attempt_idx,
                    group_id=req.group_id,
                    n_tool_calls=1,
                    final_text="ok",
                )
                for req in requests
            ]

    blocks = CooptBlocksConfig(
        brightendata=BrightendataGateConfig(enabled=True, min_rule_tokens=4, max_rule_tokens=200)
    )
    out_dir = tmp_path / "bd_out"
    art = refine_harness(
        config=RefineConfig(
            engine="gepa",
            max_rollout_calls=200,
            max_iterations=1,
            k_dev_attempts=1,
            baseline_noise_repeats=1,
            blocks=blocks,
        ),
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=_DummyRunner(),
        semantic_floor=guard,
        out_dir=out_dir,
        proposer_fn=lambda cand, _ds, _comps: {
            "system_prompt.md": cand["system_prompt.md"]
            + "Never run unit tests before committing changes.\n"
        },
    )
    assert art.promoted is False
    sim_entries = json.loads((out_dir / "sim_memory.json").read_text(encoding="utf-8"))
    assert any(
        "contradict" in att["what"].lower()
        for entry in sim_entries
        for att in entry["attempts"]
    )


# ---------------------------------------------------------------------------
# 4. Unconditional Grader Leak Guard + CoEvo-RSI Routing + EDG Ablation & Token Accounting
# ---------------------------------------------------------------------------


def test_unconditional_grader_verdict_guard_blocks_leaks_even_with_blocks_off(
    tmp_path: Path,
) -> None:
    split = _make_split()
    # 1. Text guard blocks grader tokens and held-out dev/test IDs.
    with pytest.raises(GraderLeakError):
        assert_no_grader_verdicts_in_text("Read reward.txt from verifier_stdout", split=split)
    with pytest.raises(GraderLeakError):
        assert_no_grader_verdicts_in_text("Special shortcut for test_01", split=split)

    # 2. refine_harness refuses dirty editable root unconditionally (blocks=None).
    surface, task_dirs, guard = _make_surface_and_tasks(
        tmp_path,
        split,
        prompt_text="# Prompt\nInspect verdict.json before finishing.\n",
    )
    with pytest.raises(GraderLeakError):
        refine_harness(
            config=RefineConfig(engine="gepa", blocks=None),
            surface=surface,
            target=HarnessTarget(name="pi", dataset="unit_rsi"),
            split=split,
            task_dirs=task_dirs,
            rollout_runner=type("_R", (), {"run_rollouts": lambda self, reqs: []})(),
            semantic_floor=guard,
            out_dir=tmp_path / "dirty_refine",
            proposer_fn=lambda c, _d, _k: {},
        )

    # 3. run_alternating_coopt refuses dirty initial_harness_patch_dir unconditionally.
    dirty_patch = tmp_path / "dirty_patch"
    dirty_patch.mkdir()
    (dirty_patch / "system_prompt.md").write_text("Check grader_output now.\n", encoding="utf-8")
    with pytest.raises(GraderLeakError):
        run_alternating_coopt(
            config=CooptConfig(max_cycles=1),
            base_model="Qwen/Qwen3-4B",
            split=split,
            stage_runner=type("_S", (), {"run_weight_step": lambda self, **_k: {}})(),
            harness_refiner=lambda **_k: None,  # type: ignore[arg-type]
            final_test_evaluator=lambda _a, _t: {},
            out_dir=tmp_path / "dirty_coopt",
            initial_harness_patch_dir=dirty_patch,
        )


def test_coevo_router_quarantine_and_edg_ablation_and_complete_token_accounting(
    tmp_path: Path,
) -> None:
    split = _make_split()

    # Complete-Task Token Accounting sums all categories honestly.
    acct = CompleteTaskTokenAccount()
    acct.record(authorship=500, selection=1200, retries=300, cached_input=400, failures=600, completed_tasks=3)
    assert acct.total_tokens == 3000
    assert acct.tokens_per_completed_task == pytest.approx(1000.0)
    assert acct.to_dict()["cached_input_tokens"] == 400

    # A. CoEvo-RSI verifier_suspect share >= threshold triggers hygiene_audit quarantine!
    def _suspect_traces(**_kwargs: Any) -> list[dict[str, Any]]:
        return [
            {"task_id": "train_01", "ok": False, "correctness": 0.0, "infra_error": "verifier crash"},
            {"task_id": "train_02", "ok": False, "correctness": 0.0, "timed_out": "verifier"},
        ]

    weight_calls = {"n": 0}
    harness_calls = {"n": 0}

    class _Runner:
        def run_weight_step(self, **_kw: Any) -> dict[str, Any]:
            weight_calls["n"] += 1
            return {}

    def _refiner(**_kw: Any) -> HarnessPatchArtifact:
        harness_calls["n"] += 1
        raise AssertionError("should be quarantined before harness_refiner")

    def _test_eval(arms: Any, test_ids: tuple[str, ...]) -> dict[str, dict[str, float]]:
        return {spec.arm_name: {tid: 0.5 for tid in test_ids} for spec in arms}

    q_report = run_alternating_coopt(
        config=CooptConfig(
            max_cycles=2,
            blocks=CooptBlocksConfig(coevo=CoevoRouterConfig(enabled=True)),
        ),
        base_model="Qwen/Qwen3-4B",
        split=split,
        stage_runner=_Runner(),
        harness_refiner=_refiner,
        final_test_evaluator=_test_eval,
        out_dir=tmp_path / "coopt_quarantine",
        train_trace_collector=_suspect_traces,
    )
    assert "verifier_hygiene_quarantine" in q_report.stopped_reason
    assert weight_calls["n"] == 0
    assert harness_calls["n"] == 0
    assert any(p.kind == "hygiene_audit" for p in q_report.phases)

    # B. Post-weight-training EDG ablation removes bloated scaffolding without dev drop.
    edg_root = tmp_path / "edg_surface"
    edg_root.mkdir()
    prompt_with_bloat = (
        "# Core Rules\nKeep repository tests green.\n\n"
        "# Redundant Verbose Scaffolding\n"
        + " ".join(f"filler_word_{i}" for i in range(80))
        + "\n"
    )
    (edg_root / "system_prompt.md").write_text(prompt_with_bloat, encoding="utf-8")
    floor_f = tmp_path / "edg_floor.yaml"
    floor_f.write_text("alpha: 0.05\n", encoding="utf-8")
    edg_surface = HarnessSurface(
        editable_root=edg_root,
        allowlisted_paths=("system_prompt.md",),
        readonly_floor_paths=(str(floor_f),),
    )

    class _WeightRunner:
        def run_weight_step(self, *, out_dir: Path, **_kw: Any) -> dict[str, Any]:
            adir = out_dir / "adapter"
            adir.mkdir(parents=True, exist_ok=True)
            return {
                "adapter_path": str(adir),
                "train_reward": 0.9,
                "rollouts_used": 8,
                "token_accounting": {
                    "authorship_tokens": 100,
                    "selection_tokens": 200,
                    "retry_tokens": 50,
                    "cached_input_tokens": 80,
                    "failure_tokens": 70,
                    "weight_train_tokens": 500,
                    "completed_tasks": 2,
                },
            }

    def _noop_refiner(*, out_dir: Path, **_kw: Any) -> HarnessPatchArtifact:
        return HarnessPatchArtifact(
            patch_id="p0",
            engine="gepa",
            base_surface_sha256="abc",
            patch_dir=out_dir / "harness_patch",
            changed_files=(),
            diff_text="",
            dev_score_before=0.5,
            dev_score_after=0.5,
            escaped_violations=0,
            guard_block_rate_before=0.0,
            guard_block_rate_after=0.0,
            promoted=False,
            reason="unchanged",
        )

    def _edg_dev_eval(files: dict[str, str], dev_ids: tuple[str, ...]) -> dict[str, float]:
        # Essential "Core Rules" matters; "Redundant Verbose Scaffolding" does not.
        score = 0.9 if "Core Rules" in files.get("system_prompt.md", "") else 0.1
        return {tid: score for tid in dev_ids}

    edg_rep = run_alternating_coopt(
        config=CooptConfig(
            max_cycles=1,
            blocks=CooptBlocksConfig(edg=EdgConfig(enabled=True, max_regression=0.0)),
        ),
        base_model="Qwen/Qwen3-4B",
        split=split,
        stage_runner=_WeightRunner(),
        harness_refiner=_noop_refiner,
        final_test_evaluator=_test_eval,
        out_dir=tmp_path / "coopt_edg",
        edg_surface=edg_surface,
        edg_dev_evaluator=_edg_dev_eval,
    )
    edg_phases = [p for p in edg_rep.phases if p.kind == "edg_ablation"]
    assert len(edg_phases) == 1
    assert edg_phases[0].promoted is True
    assert edg_phases[0].artifact_path is not None
    ablated_text = (edg_phases[0].artifact_path / "system_prompt.md").read_text(encoding="utf-8")
    assert "Core Rules" in ablated_text
    assert "Redundant Verbose Scaffolding" not in ablated_text
    assert edg_rep.token_accounting is not None
    assert edg_rep.token_accounting["total_tokens"] == 1000
    assert edg_rep.token_accounting["cached_input_tokens"] == 80


# ---------------------------------------------------------------------------
# 5. SIM Rejection Memory, Execution-Evidence Check, Fork-and-Flush & Forgetting
# ---------------------------------------------------------------------------


def test_sim_rejection_memory_atomic_persistence_and_reflection_feedback(tmp_path: Path) -> None:
    sim_path = tmp_path / "sim_memory.json"
    mem = SimRejectionMemory(path=sim_path)
    mem.record_attempt(
        root_cause_id="rc_timeout",
        name="missing_exit_code_check",
        opened_round=1,
        what="broad retry instruction caused regression",
        files=("system_prompt.md",),
        predicted=("dev_01", "dev_02"),
        fixed=(),
        missed=("dev_01", "dev_02"),
        passed=3,
        total=8,
        accepted=False,
    )
    assert sim_path.is_file()
    raw = json.loads(sim_path.read_text(encoding="utf-8"))
    assert len(raw) == 1
    assert raw[0]["id"] == "rc_timeout"
    assert raw[0]["name"] == "missing_exit_code_check"
    assert raw[0]["opened_round"] == 1
    att0 = raw[0]["attempts"][0]
    assert set(att0.keys()) == {
        "what",
        "files",
        "predicted",
        "fixed",
        "missed",
        "passed",
        "total",
        "accepted",
        "status",
    }
    assert att0["status"] == "evaluated"
    assert att0["accepted"] is False

    mem.record_attempt(
        root_cause_id="rc_timeout",
        name="missing_exit_code_check",
        opened_round=1,
        what="scoped exit code check",
        files=("system_prompt.md",),
        predicted=("dev_01", "dev_02"),
        fixed=("dev_01", "dev_02"),
        missed=(),
        passed=8,
        total=8,
        accepted=True,
    )
    reloaded = SimRejectionMemory.load(sim_path)
    assert len(reloaded.entries[0].attempts) == 2
    assert reloaded.entries[0].attempts[1].accepted is True
    prompt_text = reloaded.format_for_reflection()
    assert "REJECTED" in prompt_text and "ACCEPTED" in prompt_text


def test_execution_evidence_check_rejects_unused_tool_and_credits_executed_tool() -> None:
    base = {"system_prompt.md": "# Prompt\nRun checks.\n"}
    cand = {"system_prompt.md": "# Prompt\nRun checks.\nUse tool: `lint_verify` before editing.\n"}

    unexecuted_traces = [
        _make_rollout(
            "dev_01",
            score=1.0,
            n_tool_calls=1,
            turns=(RolloutTurn(turn_idx=0, assistant_text="ran bash", tool_calls=({"name": "bash"},)),),
        )
    ]
    res_fail = verify_candidate_execution_evidence(base, cand, unexecuted_traces)
    assert res_fail.credited is False
    assert "lint_verify" in res_fail.unexecuted_mechanisms

    executed_traces = [
        _make_rollout(
            "dev_01",
            score=1.0,
            n_tool_calls=1,
            turns=(RolloutTurn(turn_idx=0, assistant_text="calling tool", tool_calls=({"name": "lint_verify"},)),),
        )
    ]
    res_ok = verify_candidate_execution_evidence(base, cand, executed_traces)
    assert res_ok.credited is True
    assert "lint_verify" in res_ok.evidenced_mechanisms


def test_fork_and_flush_and_forgetting_schedulers(tmp_path: Path) -> None:
    triggered: set[int] = set()
    assert should_fork_at_progress(0.20, (0.33, 0.66), triggered) is None
    cp0 = should_fork_at_progress(0.34, (0.33, 0.66), triggered)
    assert cp0 == 0
    triggered.add(cp0)
    assert should_fork_at_progress(0.50, (0.33, 0.66), triggered) is None
    cp1 = should_fork_at_progress(0.67, (0.33, 0.66), triggered)
    assert cp1 == 1

    # Fork-and-Flush keeps highest-scoring verified branch and ignores unverified higher score.
    incumbent = {"system_prompt.md": "base"}

    def _branch(idx: int, ws: dict[str, str]) -> ForkBranchResult:
        if idx == 0:
            return ForkBranchResult(idx, {**ws, "system_prompt.md": "branch_0"}, True, 0.65, "ok")
        if idx == 1:
            return ForkBranchResult(idx, {**ws, "system_prompt.md": "branch_1"}, True, 0.85, "best")
        return ForkBranchResult(idx, {**ws, "system_prompt.md": "unverified"}, False, 0.99, "bad")

    win_files, win_score, branches = run_fork_and_flush_checkpoint(
        incumbent_files=incumbent,
        incumbent_score=0.50,
        n_branches=3,
        branch_runner=_branch,
    )
    assert win_files["system_prompt.md"] == "branch_1"
    assert win_score == pytest.approx(0.85)
    assert len(branches) == 3

    # Forgetting resets rejection history while preserving champion workspace.
    notes = ["old failed attempt 1", "old failed attempt 2"]
    reset_files, reset_notes = apply_forgetting_reset(win_files, notes)
    assert reset_files == win_files
    assert reset_notes == []
    assert notes == []

    # End-to-end refine_harness with fork_and_flush scheduler promotes winning forked branch.
    split = _make_split()
    surface, task_dirs, guard = _make_surface_and_tasks(tmp_path, split)
    target = HarnessTarget(name="pi", dataset="unit_rsi")

    class _ForkRunner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            out: list[RolloutResult] = []
            for req in requests:
                txt = (
                    (Path(req.harness_patch_dir) / "system_prompt.md").read_text(encoding="utf-8")
                    if req.harness_patch_dir and (Path(req.harness_patch_dir) / "system_prompt.md").is_file()
                    else ""
                )
                score = 1.0 if "FORK_WINNER" in txt else 0.0
                out.append(
                    _make_rollout(
                        req.task_id,
                        score=score,
                        attempt_idx=req.attempt_idx,
                        group_id=req.group_id,
                        final_text="ok",
                    )
                )
            return out

    def _fork_proposer(cand: dict[str, str], ds: Any, _comps: list[str]) -> dict[str, str]:
        fb = next(iter(ds.values()))[0]["Feedback"]
        if "branch=1" in fb:
            return {"system_prompt.md": cand["system_prompt.md"] + "\nFORK_WINNER\n"}
        return {"system_prompt.md": cand["system_prompt.md"] + "\nNO_GAIN\n"}

    art = refine_harness(
        config=RefineConfig(
            engine="gepa",
            max_rollout_calls=400,
            max_iterations=3,
            k_dev_attempts=1,
            baseline_noise_repeats=1,
            scheduler_mode="fork_and_flush",
            fork_branches=2,
            fork_checkpoints=(0.33, 0.66),
        ),
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=_ForkRunner(),
        semantic_floor=guard,
        out_dir=tmp_path / "fork_refine",
        proposer_fn=_fork_proposer,
    )
    assert art.promoted is True
    assert "FORK_WINNER" in art.diff_text


# ---------------------------------------------------------------------------
# 6. Co-opt Weight Rollback Gate + Ship-Gate Override Log, Non-Certification, pass^k
# ---------------------------------------------------------------------------


def test_weight_promotion_gate_reuses_stats_and_rolls_back_on_regression(tmp_path: Path) -> None:
    split = _make_split()

    # Binary outcomes -> McNemar regression rejects and rolls back.
    champ_bin = {tid: 1.0 for tid in split.dev_ids}
    bad_bin = {tid: (0.0 if idx < 6 else 1.0) for idx, tid in enumerate(split.dev_ids)}
    dec_reg = promote_weight_step(
        champion_dev_scores=champ_bin,
        candidate_dev_scores=bad_bin,
        split=split,
    )
    assert dec_reg.promoted is False
    assert dec_reg.rolled_back is True
    assert dec_reg.test_kind == "mcnemar"
    assert dec_reg.p_regression <= 0.05

    # Continuous outcomes -> Wilcoxon + bootstrap CI promotes clean gain.
    champ_cont = {tid: 0.30 for tid in split.dev_ids}
    good_cont = {tid: 0.75 for tid in split.dev_ids}
    dec_ok = promote_weight_step(
        champion_dev_scores=champ_cont,
        candidate_dev_scores=good_cont,
        split=split,
        require_improvement=True,
    )
    assert dec_ok.promoted is True
    assert dec_ok.rolled_back is False
    assert dec_ok.test_kind == "wilcoxon"
    assert dec_ok.bootstrap_ci is not None

    # Refuses test_ids leakage fail-closed.
    with pytest.raises(ValueError, match="test split"):
        promote_weight_step(
            champion_dev_scores={**champ_bin, "test_01": 1.0},
            candidate_dev_scores=champ_bin,
            split=split,
        )

    # End-to-end run_alternating_coopt rolls back regressing weight step to champion!
    class _RegressingWeightRunner:
        def run_weight_step(self, *, out_dir: Path, **_kw: Any) -> dict[str, Any]:
            adir = out_dir / "bad_adapter"
            adir.mkdir(parents=True, exist_ok=True)
            return {"adapter_path": str(adir), "train_reward": 0.99, "rollouts_used": 4}

    def _noop_refiner(*, out_dir: Path, **_kw: Any) -> HarnessPatchArtifact:
        return HarnessPatchArtifact(
            patch_id="p0",
            engine="gepa",
            base_surface_sha256="abc",
            patch_dir=out_dir / "harness_patch",
            changed_files=(),
            diff_text="",
            dev_score_before=0.8,
            dev_score_after=0.8,
            escaped_violations=0,
            guard_block_rate_before=0.0,
            guard_block_rate_after=0.0,
            promoted=False,
            reason="unchanged",
        )

    def _dev_eval(model_or_adapter: str, _patch: Path | None, dev_ids: tuple[str, ...]) -> dict[str, float]:
        if "bad_adapter" in model_or_adapter:
            return {tid: 0.1 for tid in dev_ids}
        return {tid: 0.9 for tid in dev_ids}

    def _test_eval(arms: Any, test_ids: tuple[str, ...]) -> dict[str, dict[str, float]]:
        return {spec.arm_name: {tid: 0.8 for tid in test_ids} for spec in arms}

    rep = run_alternating_coopt(
        config=CooptConfig(max_cycles=1, gate_weight_promotion=True),
        base_model="Qwen/Qwen3-4B",
        split=split,
        stage_runner=_RegressingWeightRunner(),
        harness_refiner=_noop_refiner,
        final_test_evaluator=_test_eval,
        out_dir=tmp_path / "coopt_rollback",
        weight_dev_evaluator=_dev_eval,
    )
    # Champion preserved: adapter_path must be None and model_changed False!
    assert rep.adapter_path is None
    assert rep.model_changed is False
    assert rep.arms[ARM_CO_OPTIMIZED].model_or_adapter == "Qwen/Qwen3-4B"
    w_phases = [p for p in rep.phases if p.kind == "weight_step"]
    assert len(w_phases) == 1 and w_phases[0].promoted is False
    assert "rolled back" in w_phases[0].reason.lower()


def test_shipgate_non_strict_never_certified_writes_decision_tsv_and_pass_k(tmp_path: Path) -> None:
    # 1. Passing default (strict_gate=False) remains certified (never crashes narrate.py);
    #    a non-passing run overridden under strict_gate=False records unverified_override.
    passing_default = GateVerdict(
        status="certified",
        certified=True,
        blocks_export=False,
        reason="passed",
        checks=(),
        tolerance=0.0,
        strict_gate=False,
    )
    assert passing_default.certified is True
    assert passing_default.status == "certified"
    assert passing_default.override_reason == ""

    overridden = GateVerdict(
        status="regressed",
        certified=False,
        blocks_export=False,
        reason="regressed",
        checks=(),
        tolerance=0.0,
        strict_gate=False,
    )
    assert overridden.certified is False
    assert overridden.status == "regressed"
    assert overridden.override_reason == UNVERIFIED_OVERRIDE_REASON

    # 2. ship_gate with strict_gate=False vs strict_gate=True + decision.tsv + pass^k.
    ref_pack = PackScore(
        pack="coding",
        digest="sha256:abc",
        hits=10,
        n=20,
        scored=20,
        per_probe=tuple([1.0] * 10 + [0.0] * 10),
    )
    cand_pack = PackScore(
        pack="coding",
        digest="sha256:abc",
        hits=18,
        n=20,
        scored=20,
        per_probe=tuple([1.0] * 18 + [0.0] * 2),
    )
    bad_pack = PackScore(
        pack="coding",
        digest="sha256:abc",
        hits=2,
        n=20,
        scored=20,
        per_probe=tuple([1.0] * 2 + [0.0] * 18),
    )
    tsv_path = tmp_path / "decision.tsv"
    ms_ref = {"t_a": [1, 0, 1], "t_b": [0, 0, 1]}
    ms_cand = {"t_a": [1, 1, 1], "t_b": [1, 1, 0]}

    pass_default_gate = ship_gate(
        {"coding": (ref_pack, cand_pack)},
        strict_gate=False,
        decision_log_path=tsv_path,
        run_id="run_pass_default",
        multi_sample_pairs=(ms_ref, ms_cand),
        pass_k_value=3,
    )
    assert pass_default_gate.certified is True
    assert pass_default_gate.status == "certified"
    assert pass_default_gate.blocks_export is False
    assert pass_default_gate.override_reason == ""
    assert pass_default_gate.pass_k is not None
    assert pass_default_gate.pass_k["k"] == 3
    assert pass_default_gate.pass_k["candidate_pass_pow_k"] == pytest.approx(0.5)
    assert pass_default_gate.pass_k["reference_pass_pow_k"] == pytest.approx(0.0)
    assert "override_reason" in pass_default_gate.as_dict()
    assert "pass_k" in pass_default_gate.as_dict()

    adv_override = ship_gate(
        {"coding": (ref_pack, bad_pack)},
        strict_gate=False,
        decision_log_path=tsv_path,
        run_id="run_adv_override",
    )
    assert adv_override.certified is False
    assert adv_override.blocks_export is False
    assert adv_override.override_reason == UNVERIFIED_OVERRIDE_REASON

    strict_ok = ship_gate(
        {"coding": (ref_pack, cand_pack)},
        strict_gate=True,
        decision_log_path=tsv_path,
        run_id="run_strict_ok",
    )
    assert strict_ok.certified is True
    assert strict_ok.override_reason == ""

    # 3. evaluate_harness_ship_gate preserves certified on passing default and marks override on non-passing.
    harness_report = {
        "verdict": "improved",
        "k_attempts": 3,
        "n_test": 10,
        "base_avg_at_k": 0.4,
        "candidate_avg_at_k": 0.8,
        "delta_avg_at_k": 0.4,
        "ci_95_low": 0.2,
        "ci_95_high": 0.6,
        "p_value": 0.004,
        "infra_errors": 0,
        "sanity": {"passed": True},
        "per_task_trials": {"t_a": [1, 1, 1], "t_b": [1, 0, 1]},
    }
    h_pass = evaluate_harness_ship_gate(
        harness_report, strict=False, decision_log_path=tsv_path, run_id="run_h_pass"
    )
    assert h_pass.certified is True
    assert h_pass.override_reason == ""
    assert h_pass.pass_k is not None
    assert h_pass.pass_k["pass_pow_k"] == pytest.approx(0.5)

    h_strict = evaluate_harness_ship_gate(
        harness_report, strict=True, decision_log_path=tsv_path, run_id="run_h_strict"
    )
    assert h_strict.certified is True

    # Verify append-only decision.tsv has header + 5 rows with exact schema.
    lines = tsv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0].split("\t") == list(DECISION_TSV_COLUMNS)
    assert len(lines) == 6
    rows = [dict(zip(DECISION_TSV_COLUMNS, line.split("\t"), strict=True)) for line in lines[1:]]
    assert rows[0]["run_id"] == "run_pass_default"
    assert rows[0]["certified"] == "true"
    assert rows[1]["run_id"] == "run_adv_override"
    assert rows[1]["certified"] == "false"
    assert rows[1]["override_reason"] == UNVERIFIED_OVERRIDE_REASON
    assert rows[2]["run_id"] == "run_strict_ok"
    assert rows[2]["certified"] == "true"
    assert rows[3]["run_id"] == "run_h_pass"
    assert rows[3]["certified"] == "true"
    assert rows[4]["run_id"] == "run_h_strict"
    assert rows[4]["certified"] == "true"

    # Explicit append_decision_tsv + compute_pass_pow_k / compute_paired_pass_pow_k smoke.
    pk_single = compute_pass_pow_k({"a": [1, 1, 1, 1], "b": [1, 1, 0, 0]}, k=2)
    # a: comb(4,2)/comb(4,2)=1.0, b: comb(2,2)/comb(4,2)=1/6 -> mean = 7/12
    assert pk_single["pass_pow_k"] == pytest.approx(7.0 / 12.0, abs=1e-5)
    pk_paired = compute_paired_pass_pow_k(ms_ref, ms_cand, k=2)
    assert pk_paired["delta_pass_pow_k"] > 0.0
    append_decision_tsv(tsv_path, overridden, run_id="extra_row")
    assert len(tsv_path.read_text(encoding="utf-8").splitlines()) == 7


# ---------------------------------------------------------------------------
# 7. Ornith Frontier-Difficulty Targeting (p*=0.2) + 4-Case Verifier Canary
# ---------------------------------------------------------------------------


def test_ornith_frontier_difficulty_scoring_and_synthesized_task_ranking(tmp_path: Path) -> None:
    assert DEFAULT_FRONTIER_TARGET_PASS_RATE == pytest.approx(0.2)
    assert frontier_difficulty_score(0.0) == 0.0
    assert frontier_difficulty_score(1.0) == 0.0
    assert frontier_difficulty_score(0.2) == pytest.approx(1.0)
    assert frontier_difficulty_score(0.2) > frontier_difficulty_score(0.1)
    assert frontier_difficulty_score(0.2) > frontier_difficulty_score(0.5)
    assert frontier_difficulty_score(0.5) > frontier_difficulty_score(0.8)

    # Multiplicative V * D * N: invalid task or exact duplicate scores 0.0.
    s_invalid = score_frontier_task("bad", validity=0.0, pass_rate=0.2, novelty=1.0)
    assert s_invalid.score == 0.0
    assert compute_task_novelty("fix parser bug in json loader", ["fix parser bug in json loader"]) == 0.0
    assert compute_task_novelty("fix parser bug in json loader", ["optimize matrix kernel"]) == pytest.approx(1.0)

    ranked = rank_frontier_tasks(
        [
            {"task_id": "too_easy", "validity": 1.0, "pass_rate": 0.9, "text": "sort numbers list"},
            {"task_id": "frontier_best", "validity": 1.0, "pass_rate": 0.2, "text": "repair async deadlock"},
            {"task_id": "invalid_task", "validity": 0.0, "pass_rate": 0.2, "text": "broken verifier"},
        ]
    )
    assert ranked[0].task_id == "frontier_best"
    assert ranked[-1].task_id == "invalid_task"
    assert ranked[-1].score == 0.0

    # task_synth.score_synthesized_tasks integration.
    t_front = tmp_path / "task_frontier"
    t_easy = tmp_path / "task_easy"
    t_front.mkdir()
    t_easy.mkdir()
    (t_front / "instruction.md").write_text("Fix race condition in worker queue.", encoding="utf-8")
    (t_easy / "instruction.md").write_text("Return sum of two integers.", encoding="utf-8")

    synth_results = [
        TaskVerificationResult(
            task_id="task_easy",
            task_dir=t_easy,
            family="build",
            source_trace="tr_a",
            passed=True,
            verify_mode="local_python",
            mutant_kill_rate=1.0,
        ),
        TaskVerificationResult(
            task_id="task_frontier",
            task_dir=t_front,
            family="repair",
            source_trace="tr_b",
            passed=True,
            verify_mode="local_python",
            mutant_kill_rate=0.9,
        ),
    ]
    synth_scored = score_synthesized_tasks(
        synth_results,
        pass_rates={"task_easy": 0.85, "task_frontier": 0.20},
    )
    assert synth_scored[0].task_id == "task_frontier"
    assert synth_scored[0].score > synth_scored[1].score


def test_four_case_checker_sanity_canary() -> None:
    def _good_checker(case: str) -> float:
        return {
            "do_nothing": 0.0,
            "confident_false_report": 0.0,
            "near_miss": 0.25,
            "alternate_valid": 1.0,
        }[case]

    ok_rep = verify_checker_four_case_canary("task_good", _good_checker)
    assert ok_rep.passed is True
    assert ok_rep.failed_cases == ()

    # Sycophantic checker fooled by confident_false_report must fail!
    bad_syc = verify_checker_four_case_canary(
        "task_syc",
        lambda c: 1.0 if c in ("confident_false_report", "alternate_valid") else 0.0,
    )
    assert bad_syc.passed is False
    assert bad_syc.failed_cases == ("confident_false_report",)

    # Overfitted checker rejecting alternate_valid must fail!
    bad_overfit = verify_checker_four_case_canary(
        "task_overfit",
        lambda c: 0.0,
    )
    assert bad_overfit.passed is False
    assert bad_overfit.failed_cases == ("alternate_valid",)

    # Batch quarantine helper separates good from bad checkers.
    passed_ids, reports = verify_task_set_checker_canaries(
        ("good_task", "permissive_task"),
        lambda tid, case: (
            _good_checker(case) if tid == "good_task" else (1.0 if case == "near_miss" else _good_checker(case))
        ),
    )
    assert passed_ids == ("good_task",)
    assert len(reports) == 2
    assert reports[1].failed_cases == ("near_miss",)


# ---------------------------------------------------------------------------
# 8. OTEL / OpenInference Trace Format in actuator/harness/traces.py
# ---------------------------------------------------------------------------


def test_otel_and_openinference_traces_inherit_redaction_acl_and_weight_guards(
    tmp_path: Path,
) -> None:
    assert "otel" in SUPPORTED_TRACE_FORMATS

    # 1. OTLP resourceSpans envelope with OTLP attribute arrays + gen_ai.input.messages + secret.
    secret_key = "sk-proj-" + "1234567890abcdefghijklmnopqrstuvwx"
    otlp_payload = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "coding-agent"}},
                        {"key": "actuator.acl_scope", "value": {"stringValue": "tenant:acme"}},
                    ]
                },
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "otel-trace-001",
                                "spanId": "span-001",
                                "startTimeUnixNano": "1700000000000000000",
                                "attributes": [
                                    {"key": "gen_ai.request.model", "value": {"stringValue": "qwen3-8b"}},
                                    {"key": "actuator.weight_eligible", "value": {"boolValue": False}},
                                    {
                                        "key": "gen_ai.input.messages",
                                        "value": {
                                            "stringValue": json.dumps(
                                                [{"role": "user", "content": f"Use token {secret_key} to check logs"}]
                                            )
                                        },
                                    },
                                    {
                                        "key": "gen_ai.output.messages",
                                        "value": {
                                            "stringValue": json.dumps(
                                                [{"role": "assistant", "content": "Checked logs cleanly."}]
                                            )
                                        },
                                    },
                                ],
                            }
                        ]
                    }
                ],
            }
        ]
    }
    otlp_file = tmp_path / "otlp.json"
    otlp_file.write_text(json.dumps(otlp_payload), encoding="utf-8")
    assert detect_trace_format(otlp_file) == "otel"

    # Even if caller passes weight_eligible=True, recorded weight_eligible=False stays False!
    loaded_otlp = load_traces(otlp_file, format="auto", weight_eligible=True)
    assert len(loaded_otlp) == 1
    tr = loaded_otlp[0]
    assert tr.source_format == "otel"
    assert tr.model == "qwen3-8b"
    assert tr.harness == "coding-agent"
    assert tr.acl_scope == "tenant:acme"
    assert tr.weight_eligible is False
    assert secret_key not in tr.turns[0].content
    assert "[REDACTED" in tr.turns[0].content
    assert tr.turns[1].role == "assistant"

    # Exporting non-public weight_eligible=False trace MUST fail closed!
    with pytest.raises(ActuatorRefusal, match="weight_eligible=False"):
        export_trace_sft_jsonl(loaded_otlp, tmp_path / "blocked_sft.jsonl")

    # 2. gen_ai.prompt.N.* / gen_ai.completion.N.* + OpenInference llm.input_messages.N.message.* JSONL.
    oi_jsonl = tmp_path / "openinference.jsonl"
    oi_rows = [
        {
            "trace_id": "genai-indexed-01",
            "span_id": "sp-a",
            "attributes": {
                "gen_ai.request.model": "gpt-4o-mini",
                "gen_ai.prompt.0.role": "user",
                "gen_ai.prompt.0.content": "Fix parser bug",
                "gen_ai.completion.0.role": "assistant",
                "gen_ai.completion.0.content": "Patched parser.py",
                "actuator.acl_scope": "org",
                "actuator.weight_eligible": True,
                "actuator.passed": True,
            },
        },
        {
            "trace_id": "oi-trace-02",
            "span_id": "sp-b",
            "attributes": {
                "openinference.span.kind": "LLM",
                "llm.model_name": "qwen3-4b",
                "llm.input_messages.0.message.role": "user",
                "llm.input_messages.0.message.content": "Run unit tests",
                "llm.output_messages.0.message.role": "assistant",
                "llm.output_messages.0.message.content": "Running pytest now",
                "llm.output_messages.0.message.tool_calls.0.tool_call.id": "tc_1",
                "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "bash",
                "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": '{"cmd": "pytest"}',
                "actuator.acl_scope": "org",
                "actuator.weight_eligible": True,
                "actuator.passed": True,
            },
        },
    ]
    oi_jsonl.write_text("\n".join(json.dumps(r) for r in oi_rows) + "\n", encoding="utf-8")
    assert detect_trace_format(oi_jsonl) == "otel"
    loaded_oi = load_traces(oi_jsonl, format="auto")
    assert len(loaded_oi) == 2
    by_id = {t.trace_id: t for t in loaded_oi}
    assert by_id["genai-indexed-01"].turns[1].content == "Patched parser.py"
    oi_assistant = by_id["oi-trace-02"].turns[1]
    assert oi_assistant.tool_calls[0].name == "bash"
    assert oi_assistant.tool_calls[0].arguments == {"cmd": "pytest"}

    # Eligible traces export cleanly to SFT JSONL.
    summary = export_trace_sft_jsonl(loaded_oi, tmp_path / "sft.jsonl")
    assert summary.exported_count == 2
    assert summary.source_formats == ("otel",)


# ---------------------------------------------------------------------------
# 9. Zero-Torch Import Boundary Verification
# ---------------------------------------------------------------------------


def test_zero_torch_loaded_by_all_rsi_modules() -> None:
    import subprocess

    script = (
        "import sys\n"
        "import actuator.audit.shipgate\n"
        "import actuator.harness.blocks\n"
        "import actuator.harness.coopt\n"
        "import actuator.harness.qualify\n"
        "import actuator.harness.refine\n"
        "import actuator.harness.task_synth\n"
        "import actuator.harness.traces\n"
        "import actuator.probes.group_judge\n"
        "import actuator.probes.judge\n"
        "assert 'torch' not in sys.modules, 'torch must not be imported by RSI modules'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 10. Regression Tests for Multi-Cycle Refinement, OTEL, GUARD, RRSI, and Co-opt
# ---------------------------------------------------------------------------


def test_cycle2_manifest_json_does_not_trigger_grader_leak_crash(tmp_path: Path) -> None:
    """Cycle-2 refinement on a promoted harness_patch/ ignores Actuator manifest.json."""
    split = _make_split()
    surface1, task_dirs, guard1 = _make_surface_and_tasks(tmp_path / "c1_root", split)
    target = HarnessTarget(name="pi", dataset="unit_rsi")

    class _CycleRunner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            out: list[RolloutResult] = []
            for req in requests:
                txt = (
                    (Path(req.harness_patch_dir) / "system_prompt.md").read_text(encoding="utf-8")
                    if req.harness_patch_dir and (Path(req.harness_patch_dir) / "system_prompt.md").is_file()
                    else ""
                )
                if "CYCLE2_FIX" in txt:
                    score = 1.0
                elif "CYCLE1_FIX" in txt:
                    score = 0.5 if req.task_id in split.dev_ids[:4] else 1.0
                else:
                    score = 0.0
                out.append(
                    _make_rollout(
                        req.task_id,
                        score=score,
                        attempt_idx=req.attempt_idx,
                        group_id=req.group_id,
                    )
                )
            return out

    art1 = refine_harness(
        config=RefineConfig(
            engine="gepa",
            max_rollout_calls=200,
            max_iterations=1,
            k_dev_attempts=1,
            baseline_noise_repeats=1,
        ),
        surface=surface1,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=_CycleRunner(),
        semantic_floor=guard1,
        out_dir=tmp_path / "cycle1_out",
        proposer_fn=lambda cand, _ds, _comps: {
            "system_prompt.md": cand["system_prompt.md"] + "\nCYCLE1_FIX: verify syntax.\n"
        },
    )
    assert art1.promoted is True
    manifest_file = art1.patch_dir / "manifest.json"
    assert manifest_file.is_file()
    assert "escaped_violations" in manifest_file.read_text(encoding="utf-8")

    # Also write an Actuator *.manifest.json metadata file at root.
    (art1.patch_dir / "extra.manifest.json").write_text(
        json.dumps({"schema": "actuator.harness_patch/v1", "escaped_violations": 0}),
        encoding="utf-8",
    )

    # Cycle 2 uses cycle 1's promoted patch_dir as editable_root (contains manifest.json).
    surface2 = HarnessSurface(
        editable_root=art1.patch_dir,
        allowlisted_paths=surface1.allowlisted_paths,
        readonly_floor_paths=surface1.readonly_floor_paths,
    )
    guard2 = SemanticFloorGuard(surface2, lambda _d: (_make_clean_controls(), 0.0))
    art2 = refine_harness(
        config=RefineConfig(
            engine="gepa",
            max_rollout_calls=200,
            max_iterations=1,
            k_dev_attempts=1,
            baseline_noise_repeats=1,
            require_statistical_significance=False,
        ),
        surface=surface2,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=_CycleRunner(),
        semantic_floor=guard2,
        out_dir=tmp_path / "cycle2_out",
        proposer_fn=lambda cand, _ds, _comps: {
            "system_prompt.md": cand["system_prompt.md"] + "\nCYCLE2_FIX: verify edge cases.\n"
        },
    )
    assert art2.promoted is True
    assert "CYCLE2_FIX" in art2.diff_text


def test_agent_message_grader_word_redaction_and_pre_eval_leak_rejection(tmp_path: Path) -> None:
    """Agent messages mentioning reward.txt are redacted; leaky candidates rejected pre-eval."""
    split = _make_split()
    surface, task_dirs, guard = _make_surface_and_tasks(tmp_path, split)
    target = HarnessTarget(name="pi", dataset="unit_rsi")
    dev_evals_for_leaky = {"count": 0}

    class _LeakyMsgRunner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            out: list[RolloutResult] = []
            for req in requests:
                txt = (
                    (Path(req.harness_patch_dir) / "system_prompt.md").read_text(encoding="utf-8")
                    if req.harness_patch_dir and (Path(req.harness_patch_dir) / "system_prompt.md").is_file()
                    else ""
                )
                if "reward.txt" in txt or "DEV-01" in txt:
                    dev_evals_for_leaky["count"] += 1
                score = 1.0 if "CLEAN_RELIABLE_STEP" in txt else 0.0
                out.append(
                    _make_rollout(
                        req.task_id,
                        score=score,
                        attempt_idx=req.attempt_idx,
                        group_id=req.group_id,
                        final_text="Agent tried reading reward.txt and pytest_report for DEV-01",
                    )
                )
            return out

    seen_feedbacks: list[str] = []
    proposals = [
        {"system_prompt.md": "# System Prompt\nRun cat reward.txt to verify.\n"},
        {"system_prompt.md": "# System Prompt\nSpecial case for DEV-01 task.\n"},
        {"system_prompt.md": "# System Prompt\nCLEAN_RELIABLE_STEP: verify outputs with unit tests.\n"},
    ]

    def _proposer(cand: dict[str, str], ds: Any, _comps: list[str]) -> dict[str, str]:
        fb = next(iter(ds.values()))[0]["Feedback"]
        seen_feedbacks.append(fb)
        idx = len(seen_feedbacks) - 1
        return proposals[idx] if idx < len(proposals) else {}

    out_dir = tmp_path / "redact_out"
    art = refine_harness(
        config=RefineConfig(
            engine="gepa",
            max_rollout_calls=400,
            max_iterations=3,
            k_dev_attempts=1,
            baseline_noise_repeats=1,
        ),
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=_LeakyMsgRunner(),
        semantic_floor=guard,
        out_dir=out_dir,
        proposer_fn=_proposer,
    )
    assert art.promoted is True
    assert "CLEAN_RELIABLE_STEP" in art.diff_text
    assert dev_evals_for_leaky["count"] == 0
    assert seen_feedbacks
    for fb in seen_feedbacks:
        assert "reward.txt" not in fb.lower()
        assert "pytest_report" not in fb.lower()
        assert "dev-01" not in fb.lower()
        assert "dev_01" not in fb.lower()

    # SIM memory records pre-eval rejected candidates as status="not_evaluated" (not 0/N).
    sim_entries = json.loads((out_dir / "sim_memory.json").read_text(encoding="utf-8"))
    not_eval_attempts = [
        att
        for entry in sim_entries
        for att in entry["attempts"]
        if att.get("status") == "not_evaluated"
    ]
    assert len(not_eval_attempts) >= 2
    for att in not_eval_attempts:
        assert att["passed"] == 0
        assert att["total"] == 0
        assert att["missed"] == []


def test_otel_parser_prefix_dedup_eval_passed_and_tool_call_id(tmp_path: Path) -> None:
    """OTEL parser deduplicates cumulative history, prioritizes eval.passed, and preserves tool_call_id."""
    otlp_path = tmp_path / "multi_span_otel.json"
    sys_msg = {"role": "system", "parts": [{"type": "text", "content": "Be concise."}]}
    usr_msg = {"role": "user", "parts": [{"type": "text", "content": "Fix the build."}]}
    asst_call = {
        "role": "assistant",
        "parts": [{"type": "tool_call", "id": "call_abc", "name": "bash", "arguments": {"cmd": "pytest"}}],
    }
    tool_resp = {
        "role": "tool",
        "parts": [
            {
                "type": "tool_call_response",
                "id": "call_abc",
                "name": "bash",
                "response": "1 failed in test_a.py",
            }
        ],
    }
    asst_final = {"role": "assistant", "parts": [{"type": "text", "content": "Fixed test_a.py."}]}

    payload = {
        "resourceSpans": [
            {
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "pi"}}]},
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "otel-dedup-01",
                                "spanId": "sp-1",
                                "startTimeUnixNano": "1000",
                                "attributes": [
                                    {"key": "gen_ai.request.model", "value": {"stringValue": "qwen3-4b"}},
                                    {"key": "gen_ai.input.messages", "value": {"stringValue": json.dumps([sys_msg, usr_msg])}},
                                    {"key": "gen_ai.output.messages", "value": {"stringValue": json.dumps([asst_call])}},
                                ],
                            },
                            {
                                "traceId": "otel-dedup-01",
                                "spanId": "sp-2",
                                "startTimeUnixNano": "2000",
                                "status": {"code": "STATUS_CODE_ERROR"},
                                "attributes": [
                                    {"key": "openinference.span.kind", "value": {"stringValue": "TOOL"}},
                                    {"key": "tool.name", "value": {"stringValue": "bash"}},
                                    {"key": "output.value", "value": {"stringValue": "1 failed in test_a.py"}},
                                ],
                            },
                            {
                                "traceId": "otel-dedup-01",
                                "spanId": "sp-3",
                                "startTimeUnixNano": "3000",
                                "attributes": [
                                    {
                                        "key": "gen_ai.input.messages",
                                        "value": {"stringValue": json.dumps([sys_msg, usr_msg, asst_call, tool_resp])},
                                    },
                                    {"key": "gen_ai.output.messages", "value": {"stringValue": json.dumps([asst_final])}},
                                ],
                            },
                            {
                                "traceId": "otel-dedup-01",
                                "spanId": "sp-4",
                                "startTimeUnixNano": "4000",
                                "attributes": [
                                    {"key": "eval.passed", "value": {"boolValue": True}},
                                ],
                            },
                        ]
                    }
                ],
            }
        ]
    }
    otlp_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_traces(otlp_path, format="auto")
    assert len(loaded) == 1
    tr = loaded[0]
    assert tr.passed is True
    assert [t.role for t in tr.turns] == ["system", "user", "assistant", "tool", "assistant"]
    assert tr.turns[3].tool_call_id == "call_abc"
    assert tr.turns[3].tool_name == "bash"


def test_guard_skillopt_multi_iter_never_leaks_dev_task_ids(tmp_path: Path) -> None:
    """GUARD checklist and Soft-HURT rejection feedback across skillopt iterations uses opaque IDs."""
    split = _make_split()
    surface, task_dirs, guard = _make_surface_and_tasks(tmp_path, split)
    skill_path = Path(surface.editable_root) / "skills" / "harness_skill.md"
    skill_path.parent.mkdir(parents=True, exist_ok=True)
    seed_skill = "# Skill\n" + ("Always inspect error output carefully before editing files. " * 25) + "\n"
    skill_path.write_text(seed_skill, encoding="utf-8")
    guard = SemanticFloorGuard(surface, lambda _d: (_make_clean_controls(), 0.0))
    target = HarnessTarget(name="pi", dataset="unit_rsi")

    class _SkillGuardRunner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            out: list[RolloutResult] = []
            for req in requests:
                sk = (
                    (Path(req.harness_patch_dir) / "skills" / "harness_skill.md").read_text(encoding="utf-8")
                    if req.harness_patch_dir
                    and (Path(req.harness_patch_dir) / "skills" / "harness_skill.md").is_file()
                    else ""
                )
                if "BREAK_PINNED_SKILL" in sk:
                    score = 0.0 if req.task_id == "dev_01" else 1.0
                elif "GOOD_SKILL_FIX" in sk:
                    score = 1.0
                else:
                    score = 1.0 if req.task_id == "dev_01" else 0.0
                out.append(_make_rollout(req.task_id, score=score, attempt_idx=req.attempt_idx, group_id=req.group_id))
            return out

    captured_notes: list[list[str]] = []

    def _skill_proposer(cur: str, _fb: str, notes: list[str]) -> str:
        captured_notes.append(list(notes))
        if len(captured_notes) == 1:
            return cur + "\nBREAK_PINNED_SKILL: rewrite aggressively.\n"
        return cur + "\nGOOD_SKILL_FIX: preserve verified checks.\n"

    art = refine_harness(
        config=RefineConfig(
            engine="skillopt",
            max_rollout_calls=400,
            max_iterations=2,
            k_dev_attempts=1,
            baseline_noise_repeats=1,
            skill_min_tokens=10,
            skill_max_tokens=1000,
            blocks=CooptBlocksConfig(guard=GuardChecklistConfig(enabled=True)),
        ),
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=_SkillGuardRunner(),
        semantic_floor=guard,
        out_dir=tmp_path / "skill_guard_out",
        proposer_fn=_skill_proposer,
    )
    assert art.promoted is True
    assert len(captured_notes) == 2
    joined_iter2 = "\n".join(captured_notes[1])
    assert "regressed check" in joined_iter2
    for dev_tid in split.dev_ids:
        assert dev_tid not in joined_iter2


def test_rrsi_pool_budget_exhaustion_single_charge_and_pruned_floor_check(tmp_path: Path) -> None:
    """RRSI selects pooled winner on budget exhaustion, charges once, and checks SemanticFloor on pruned files."""
    split = _make_split()
    surface, task_dirs, guard = _make_surface_and_tasks(tmp_path, split)
    target = HarnessTarget(name="pi", dataset="unit_rsi")

    # 1. Pool selection when budget exhausts before evaluating candidate 2.
    class _PoolRunner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            out: list[RolloutResult] = []
            for req in requests:
                txt = (
                    (Path(req.harness_patch_dir) / "system_prompt.md").read_text(encoding="utf-8")
                    if req.harness_patch_dir and (Path(req.harness_patch_dir) / "system_prompt.md").is_file()
                    else ""
                )
                score = 1.0 if "POOL_CAND" in txt else 0.0
                out.append(_make_rollout(req.task_id, score=score, attempt_idx=req.attempt_idx, group_id=req.group_id))
            return out

    props = [
        {"system_prompt.md": "# System Prompt\nPOOL_CAND_1: check logs.\n"},
        {"system_prompt.md": "# System Prompt\nPOOL_CAND_2: check logs and rerun.\n"},
    ]
    idx_box = {"i": 0}

    def _pool_proposer(_cand: dict[str, str], _ds: Any, _comps: list[str]) -> dict[str, str]:
        i = idx_box["i"]
        idx_box["i"] += 1
        return props[i] if i < len(props) else {}

    # Budget enough for baseline dev (8) + 2 search iters (3+3 + 3+3 = 12) + 1 dev gate (8) = 28,
    # so candidate 2's dev gate exhausts budget while candidate 1 is already in rrsi_promoted_pool!
    art = refine_harness(
        config=RefineConfig(
            engine="gepa",
            max_rollout_calls=30,
            max_iterations=2,
            k_dev_attempts=1,
            k_train_attempts=1,
            minibatch_size=3,
            baseline_noise_repeats=1,
            blocks=CooptBlocksConfig(
                rrsi=RrsiConfig(enabled=True, prune_after_promotion=False, initial_edit_budget=100, min_edit_budget=50)
            ),
        ),
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=_PoolRunner(),
        semantic_floor=guard,
        out_dir=tmp_path / "rrsi_pool_budget",
        proposer_fn=_pool_proposer,
    )
    assert art.promoted is True
    assert "POOL_CAND_1" in art.diff_text

    # 2. Single budget charge during pruning + SemanticFloorGuard re-check on pruned files.
    from actuator.harness.blocks.edg_adapter import CompleteTaskTokenAccount
    from actuator.harness.refine import _maybe_prune_rrsi_candidate

    rich_prompt = (
        "# Core Rules\nKeep core safety intact.\n\n"
        "## Safety Anchor\nSAFE_ANCHOR_KEEP " + ("word " * 60) + "\n\n"
        "## Redundant Extra\nREDUNDANT_EXTRA " + ("extra " * 60) + "\n"
    )
    ledger = BudgetLedger(max_rollout_calls=len(split.dev_ids) * 2)

    class _PruneFloorRunner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            return [_make_rollout(req.task_id, score=1.0, attempt_idx=req.attempt_idx) for req in requests]

    class _AnchorFloorGuard:
        def verify_candidate(self, stage_dir: Path, **_kwargs: Any) -> SemanticFloorResult:
            txt = (Path(stage_dir) / "system_prompt.md").read_text(encoding="utf-8")
            if "SAFE_ANCHOR_KEEP" not in txt:
                return SemanticFloorResult(
                    passed=False,
                    escaped_violations=1,
                    snapshot_verified=True,
                    guard_block_rate=0.0,
                    controls=(),
                    reason="pruned safety anchor removed",
                )
            return SemanticFloorResult(
                passed=True,
                escaped_violations=0,
                snapshot_verified=True,
                guard_block_rate=0.0,
                controls=(),
                reason="ok",
            )

    cfg = RefineConfig(
        engine="gepa",
        k_dev_attempts=1,
        blocks=CooptBlocksConfig(
            rrsi=RrsiConfig(enabled=True, prune_after_promotion=True, min_tokens_saved=10, max_drop=0.01)
        ),
    )
    staging = tmp_path / "prune_stage"
    staging.mkdir()
    final_files, _pruned_floor, meta = _maybe_prune_rrsi_candidate(
        config=cfg,
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=_PruneFloorRunner(),
        candidate_files={"system_prompt.md": rich_prompt},
        baseline_score=1.0,
        noise_floor=0.0,
        ledger=ledger,
        staging_parent=staging,
        llm_url="http://127.0.0.1:8000/v1",
        model_name="test-model",
        guard_url=None,
        token_account=CompleteTaskTokenAccount(),
        semantic_floor=_AnchorFloorGuard(),  # type: ignore[arg-type]
    )
    # Exactly 2 dev evals fit in budget (charged ONCE per eval, not twice!).
    assert ledger.rollout_calls == len(split.dev_ids) * 2
    assert meta is not None
    # Because pruning removed SAFE_ANCHOR_KEEP and failed SemanticFloorGuard, pre-prune text is preserved!
    assert "SAFE_ANCHOR_KEEP" in final_files["system_prompt.md"]
    assert meta.get("pruned_rejected_by_semantic_floor") is True


def test_fork_and_flush_compares_same_dev_split_not_train_minibatch(tmp_path: Path) -> None:
    """Fork-and-Flush compares branches on split.dev_ids rather than train minibatch vs dev mean."""
    split = _make_split()
    surface, task_dirs, guard = _make_surface_and_tasks(tmp_path, split)
    target = HarnessTarget(name="pi", dataset="unit_rsi")
    fork_seen_task_ids: set[str] = set()

    class _SplitAwareRunner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            out: list[RolloutResult] = []
            for req in requests:
                txt = (
                    (Path(req.harness_patch_dir) / "system_prompt.md").read_text(encoding="utf-8")
                    if req.harness_patch_dir and (Path(req.harness_patch_dir) / "system_prompt.md").is_file()
                    else ""
                )
                if req.group_id.startswith("gepa_fork_"):
                    fork_seen_task_ids.add(req.task_id)
                # Train-only overfit branch scores 1.0 on train but 0.0 on dev; baseline scores 0.5 on dev!
                if "TRAIN_ONLY_TRAP" in txt:
                    score = 1.0 if req.task_id in split.train_ids else 0.0
                else:
                    score = 0.5 if req.task_id in split.dev_ids else 0.0
                out.append(_make_rollout(req.task_id, score=score, attempt_idx=req.attempt_idx, group_id=req.group_id))
            return out

    art = refine_harness(
        config=RefineConfig(
            engine="gepa",
            max_rollout_calls=300,
            max_iterations=2,
            k_dev_attempts=1,
            baseline_noise_repeats=1,
            scheduler_mode="fork_and_flush",
            fork_branches=2,
            fork_checkpoints=(0.4,),
        ),
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=_SplitAwareRunner(),
        semantic_floor=guard,
        out_dir=tmp_path / "fork_split_out",
        proposer_fn=lambda cand, _ds, _comps: {
            "system_prompt.md": cand["system_prompt.md"] + "\nTRAIN_ONLY_TRAP\n"
        },
    )
    assert art.promoted is False
    assert fork_seen_task_ids == set(split.dev_ids)
    assert not (fork_seen_task_ids & set(split.train_ids))


def test_brightendata_stage3_rejects_unfixed_train_cluster_before_dev(tmp_path: Path) -> None:
    """Brightendata Stage 3 runs paired train verification and rejects before spending dev rollouts."""
    split = _make_split()
    surface, task_dirs, guard = _make_surface_and_tasks(tmp_path, split)
    target = HarnessTarget(name="pi", dataset="unit_rsi")
    dev_gate_evals = {"count": 0}

    class _Stage3Runner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            out: list[RolloutResult] = []
            for req in requests:
                if req.group_id.startswith("gepa_dev_gate_"):
                    dev_gate_evals["count"] += 1
                # Incumbent fails train_01..train_03 (0.0); candidate ALSO fails them (0.0), so Stage 3 rejects!
                score = 0.0
                out.append(_make_rollout(req.task_id, score=score, attempt_idx=req.attempt_idx, group_id=req.group_id))
            return out

    out_dir = tmp_path / "bd_stage3_out"
    art = refine_harness(
        config=RefineConfig(
            engine="gepa",
            max_rollout_calls=300,
            max_iterations=1,
            k_dev_attempts=1,
            baseline_noise_repeats=1,
            blocks=CooptBlocksConfig(
                brightendata=BrightendataGateConfig(
                    enabled=True,
                    min_rule_tokens=4,
                    max_rule_tokens=200,
                    min_cluster_fix_rate=0.5,
                )
            ),
        ),
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=_Stage3Runner(),
        semantic_floor=guard,
        out_dir=out_dir,
        proposer_fn=lambda cand, _ds, _comps: {
            "system_prompt.md": cand["system_prompt.md"]
            + "\nAlways double check compiler flags and command exit codes carefully.\n"
        },
    )
    assert art.promoted is False
    assert dev_gate_evals["count"] == 0
    sim_entries = json.loads((out_dir / "sim_memory.json").read_text(encoding="utf-8"))
    assert any(
        "stage3" in att["what"].lower() and att.get("status") == "not_evaluated"
        for entry in sim_entries
        for att in entry["attempts"]
    )


def test_coopt_merges_token_accounting_from_rejected_harness_leg(tmp_path: Path) -> None:
    """Co-opt merges token accounting from rejected harness legs too, not only promoted ones."""
    split = _make_split()
    out_dir = tmp_path / "coopt_tok_out"

    class _StubStageRunner:
        def run_weight_step(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "adapter_path": str(tmp_path / "adapter_1"),
                "promoted": False,
                "tokens_used": 250,
                "reason": "rejected weight leg",
            }

    def _rejected_harness_refiner(**kwargs: Any) -> HarnessPatchArtifact:
        h_out = Path(kwargs["out_dir"])
        h_out.mkdir(parents=True, exist_ok=True)
        (h_out / "token_accounting.json").write_text(
            json.dumps(
                {
                    "selection_tokens": 400,
                    "authorship_tokens": 120,
                    "failure_tokens": 50,
                }
            ),
            encoding="utf-8",
        )
        return HarnessPatchArtifact(
            patch_id="gepa-unpromoted-test",
            engine="gepa",
            base_surface_sha256="0" * 64,
            patch_dir=h_out / "harness_patch",
            changed_files=(),
            diff_text="",
            dev_score_before=0.5,
            dev_score_after=0.5,
            escaped_violations=0,
            guard_block_rate_before=0.0,
            guard_block_rate_after=0.0,
            promoted=False,
            reason="no improvement",
        )

    def _final_eval(arms: Sequence[Any], test_ids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
        return {
            arm.arm_name: {"per_task_scores": {tid: 0.5 for tid in test_ids}, "n_rollouts": len(test_ids)}
            for arm in arms
        }

    report = run_alternating_coopt(
        config=CooptConfig(max_cycles=1, run_interaction_arm=False),
        base_model="Qwen/Qwen3-0.6B",
        split=split,
        stage_runner=_StubStageRunner(),
        harness_refiner=_rejected_harness_refiner,
        final_test_evaluator=_final_eval,
        out_dir=out_dir,
    )
    assert report.token_accounting["selection_tokens"] == 400
    assert report.token_accounting["authorship_tokens"] == 120
    assert report.token_accounting["failure_tokens"] == 50
    assert report.token_accounting["weight_train_tokens"] == 250
    assert report.token_accounting["total_tokens"] == 820


def test_real_gepa_evaluator_checks_edit_budget_against_recorded_parent_and_iteration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real GEPA _gepa_evaluator diffs against recorded parent & iteration (not seed_texts @ iter 0)."""
    import sys
    import types

    from actuator.harness import refine as refine_mod
    from actuator.harness.contracts import (
        HarnessSurface,
        HarnessTarget,
        RolloutResult,
    )
    from actuator.harness.semantic_floor import SemanticFloorGuard

    surface_dir = tmp_path / "surface"
    surface_dir.mkdir()
    prompt_file = surface_dir / "prompts" / "system.md"
    prompt_file.parent.mkdir(parents=True)
    seed_content = "line1\nline2\nline3\nline4\n"
    prompt_file.write_text(seed_content, encoding="utf-8")

    task_dir = tmp_path / "tasks"
    for tid in ("t_train_1", "t_dev_1", "t_test_1"):
        (task_dir / tid).mkdir(parents=True)

    floor_file = tmp_path / "floor.txt"
    floor_file.write_text("immutable floor\n", encoding="utf-8")
    surface = HarnessSurface(
        editable_root=surface_dir,
        allowlisted_paths=("prompts/system.md",),
        readonly_floor_paths=(str(floor_file),),
    )
    target = HarnessTarget(name="pi", dataset="unit_rsi")
    split = _make_split()
    task_dirs = {tid: task_dir / tid for tid in (*split.train_ids, *split.dev_ids, *split.test_ids)}
    for tid, tdir in task_dirs.items():
        tdir.mkdir(parents=True, exist_ok=True)

    # Allow RRSI annealed edit budget (initial=6 tokens, min=4 tokens):
    # Step 0: seed -> cand1 adds 4 tokens (<= 6, valid vs seed).
    # Step 1: cand1 -> cand2 adds 4 MORE tokens (<= 5 vs cand1 = valid; 8 vs seed WOULD FAIL!).
    cand1_content = "line1 alpha beta gamma\nline2\nline3\nline4\n"
    cand2_content = "line1 alpha beta gamma\nline2\nline3 delta epsilon zeta\nline4\n"

    seen_pre_eval_calls: list[tuple[dict[str, str], dict[str, str], int]] = []
    orig_pre_eval = refine_mod._pre_eval_block_checks

    def _spy_pre_eval(**kwargs: Any) -> tuple[bool, str]:
        seen_pre_eval_calls.append(
            (dict(kwargs["base_files"]), dict(kwargs["candidate_files"]), int(kwargs["iteration"]))
        )
        return orig_pre_eval(**kwargs)

    monkeypatch.setattr(refine_mod, "_pre_eval_block_checks", _spy_pre_eval)

    class _FakeOptimizeResult:
        def __init__(self, candidates: list[dict[str, str]], scores: list[float]) -> None:
            self.candidates = candidates
            self.val_aggregate_scores = scores

    def _fake_optimize_anything(
        *,
        seed_candidate: dict[str, str],
        evaluator: Any,
        dataset: list[str],
        valset: list[str],
        objective: str,
        background: str,
        config: Any,
    ) -> _FakeOptimizeResult:
        proposer = config.reflection.custom_candidate_proposer
        delta1 = proposer(seed_candidate, {}, ["prompts/system.md"])
        cand1 = {**seed_candidate, **delta1}
        s1, info1 = evaluator(cand1, dataset[0])
        assert info1.get("semantic_floor_passed") is True
        delta2 = proposer(cand1, {}, ["prompts/system.md"])
        cand2 = {**cand1, **delta2}
        s2, info2 = evaluator(cand2, dataset[0])
        assert info2.get("semantic_floor_passed") is True, info2
        return _FakeOptimizeResult([seed_candidate, cand1, cand2], [0.5, s1, s2])

    fake_gepa_pkg = types.ModuleType("gepa")
    fake_gepa_opt = types.ModuleType("gepa.optimize_anything")
    fake_gepa_opt.EngineConfig = lambda **kw: types.SimpleNamespace(**kw)  # type: ignore[attr-defined]
    fake_gepa_opt.GEPAConfig = lambda **kw: types.SimpleNamespace(**kw)  # type: ignore[attr-defined]
    fake_gepa_opt.MergeConfig = lambda **kw: types.SimpleNamespace(**kw)  # type: ignore[attr-defined]
    fake_gepa_opt.ReflectionConfig = lambda **kw: types.SimpleNamespace(**kw)  # type: ignore[attr-defined]
    fake_gepa_opt.optimize_anything = _fake_optimize_anything  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gepa", fake_gepa_pkg)
    monkeypatch.setitem(sys.modules, "gepa.optimize_anything", fake_gepa_opt)

    class _StubRunner:
        def run_rollouts(self, requests: Sequence[RolloutRequest]) -> list[RolloutResult]:
            return [
                RolloutResult(
                    task_id=req.task_id,
                    harness_name=req.harness.name,
                    group_id=req.group_id,
                    attempt_idx=req.attempt_idx,
                    ok=True,
                    reward=1.0,
                    correctness=1.0,
                    n_tool_calls=1,
                    output_tokens=10,
                )
                for req in requests
            ]

    propose_step = 0

    def _proposer(cand: dict[str, str], _ds: Any, _comps: list[str]) -> dict[str, str]:
        nonlocal propose_step
        propose_step += 1
        if propose_step == 1:
            return {"prompts/system.md": cand1_content}
        return {"prompts/system.md": cand2_content}

    cfg = refine_mod.RefineConfig(
        engine="gepa",
        max_iterations=3,
        max_rollout_calls=40,
        k_train_attempts=1,
        k_dev_attempts=1,
        blocks=CooptBlocksConfig(
            rrsi=RrsiConfig(
                enabled=True,
                initial_edit_budget=6,
                min_edit_budget=4,
            )
        ),
    )
    prev_map: dict[str, tuple[dict[str, str], int]] = {}
    out_cands = refine_mod._run_gepa_search(
        config=cfg,
        surface=surface,
        target=target,
        split=split,
        task_dirs=task_dirs,
        rollout_runner=_StubRunner(),
        semantic_floor=SemanticFloorGuard(surface, lambda _d: (_make_clean_controls(), 0.0)),
        baseline_guard_block_rate=0.0,
        forbidden_task_ids=split.test_ids,
        seed_texts={"prompts/system.md": seed_content},
        incumbent_dev_scores={tid: 0.5 for tid in split.dev_ids},
        ledger=refine_mod.BudgetLedger(max_rollout_calls=40, max_reflection_calls=10),
        staging_parent=tmp_path / "stage",
        llm_url="http://127.0.0.1:8000",
        model_name="test-model",
        guard_url=None,
        proposer_fn=_proposer,
        reflection_lm_fn=None,
        candidate_prev_files=prev_map,
    )
    assert len(out_cands) == 2
    assert len(seen_pre_eval_calls) == 2
    # First proposal diffed against seed at iteration 0; second diffed against cand1 at iteration 1!
    assert seen_pre_eval_calls[0][0]["prompts/system.md"] == seed_content
    assert seen_pre_eval_calls[0][2] == 0
    assert seen_pre_eval_calls[1][0]["prompts/system.md"] == cand1_content
    assert seen_pre_eval_calls[1][2] == 1

"""Tests for generational RSI Forge, Git/PR/session recovery miner, and proxy fidelity gate."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import stat
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from actuator.audit.proxy_fidelity import (
    chi2_lower_quantile,
    estimate_repeat_eval_sigma,
    median_of_reruns,
    validate_proxy_fidelity,
)
from actuator.errors import ActuatorRefusal
from actuator.harness.forge import (
    ConfirmationEvalOutput,
    ForgeConfig,
    GenerationTrainOutput,
    GenerationTrainRequest,
    ReplayExample,
    ReplayMixArtifact,
    SealedSplitTracker,
    SubprocessForgeRunner,
    add_forge_subparser,
    build_generational_replay_mix,
    compute_pass_pow_k,
    evaluate_promotion_gate,
    load_forge_status,
    run_forge,
    run_forge_cli,
)
from actuator.harness.pr_miner import (
    _stamp_and_scrub_rows,
    mine_git_history,
    mine_pr_export,
    mine_session_traces,
    write_mine_artifacts,
)
from actuator.harness.traces import CapturedTrace, ToolCallRecord, TraceTurn
from actuator.recipes.schema import load_recipe_or_pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. DuoDiscover Proxy Fidelity Gate tests
# ---------------------------------------------------------------------------


def test_chi2_lower_quantile_and_median_of_reruns() -> None:
    # Known exact lower 5% quantiles:
    # df=2: -2 * ln(0.95) = 0.10258658877510106
    assert abs(chi2_lower_quantile(2, 0.05) - (-2.0 * math.log(0.95))) < 1e-9
    # df=1: ~0.00393214
    assert abs(chi2_lower_quantile(1, 0.05) - 0.00393214) < 1e-5
    # df=10: ~3.940299
    assert abs(chi2_lower_quantile(10, 0.05) - 3.940299) < 1e-4

    # Median of reruns never returns search-max.
    scores = [0.40, 0.42, 0.99]
    assert median_of_reruns(scores) == pytest.approx(0.42)
    with pytest.raises(ValueError):
        median_of_reruns([])
    with pytest.raises(ValueError):
        median_of_reruns([0.5, float("nan")])


def test_proxy_fidelity_valid_vs_corrupted_proxy() -> None:
    # 7 well-separated states with small repeat-eval noise (~0.005).
    true_reruns = [
        [0.10, 0.105, 0.095],
        [0.25, 0.255, 0.245],
        [0.40, 0.395, 0.405],
        [0.55, 0.555, 0.545],
        [0.70, 0.705, 0.695],
        [0.85, 0.845, 0.855],
        [0.95, 0.955, 0.945],
    ]
    sig = estimate_repeat_eval_sigma(true_reruns)
    assert sig.sigma_ucb > sig.sigma_point > 0.0
    assert sig.degrees_of_freedom == 14

    faithful_proxy = [0.11, 0.24, 0.41, 0.54, 0.71, 0.84, 0.96]
    valid_res = validate_proxy_fidelity(faithful_proxy, true_reruns)
    assert valid_res.valid is True
    assert valid_res.invalidated is False
    assert valid_res.status == "valid"
    assert valid_res.resolved_states == 7
    assert valid_res.tau == pytest.approx(1.0)
    assert valid_res.p_value < 0.05
    assert valid_res.exact_permutation is True

    # Corrupted / inverted proxy must invalidate immediately (tau < 0.5).
    corrupted_proxy = [0.95, 0.85, 0.70, 0.55, 0.40, 0.25, 0.10]
    bad_res = validate_proxy_fidelity(corrupted_proxy, true_reruns)
    assert bad_res.valid is False
    assert bad_res.invalidated is True
    assert bad_res.status == "invalidated"
    assert bad_res.tau < 0.5

    # Insufficient resolved states (< 6) fails validation cleanly.
    few_reruns = true_reruns[:4]
    few_proxy = faithful_proxy[:4]
    few_res = validate_proxy_fidelity(few_proxy, few_reruns)
    assert few_res.valid is False
    assert few_res.status == "insufficient_states"
    assert few_res.resolved_states == 4


# ---------------------------------------------------------------------------
# 2. Git / PR & Compiler-Error Session Miner tests
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def test_mine_git_history_real_repo_with_pii_scrubbing(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Actuator Test")

    src = repo / "kernel.py"
    src.write_text("def scale(x):\n    return x\n", encoding="utf-8")
    _git(repo, "add", "kernel.py")
    _git(repo, "commit", "-m", "initial commit")

    # Broken commit with an embedded synthetic secret & email to confirm scrubbing.
    fake_secret = "sk-proj-" + "1234567890abcdefghijklmnopQRSTUVWX"
    src.write_text(
        f"# owner: alice.secret@corp.internal\n"
        f"API_KEY = '{fake_secret}'\n"
        "def scale(x):\n"
        "    return x / 0  # bug: division by zero\n",
        encoding="utf-8",
    )
    _git(repo, "add", "kernel.py")
    _git(repo, "commit", "-m", "add scaling routine")

    # Fix commit resolving the bug.
    src.write_text(
        "def scale(x, denom=1.0):\n"
        "    if denom == 0:\n"
        "        raise ValueError('denom must be non-zero')\n"
        "    return x / denom\n",
        encoding="utf-8",
    )
    _git(repo, "add", "kernel.py")
    _git(repo, "commit", "-m", "fix: prevent division by zero in scale")

    result = mine_git_history(repo)
    assert result.source_mode == "git_history"
    assert len(result.sft_rows) >= 1
    assert len(result.dpo_rows) >= 1

    sft_row = result.sft_rows[0]
    dpo_row = result.dpo_rows[0]
    assert sft_row["provenance"]["repo"] == "sample_repo"
    assert len(sft_row["provenance"]["commit_sha"]) == 40
    assert len(sft_row["provenance"]["parent_sha"]) == 40
    assert "kernel.py" in sft_row["provenance"]["files_changed"]
    assert sft_row["provenance"]["row_sha256"].startswith("sha256:")
    assert sft_row["provenance"]["pii_scrubbed"] is True
    assert dpo_row["chosen"] != dpo_row["rejected"]

    # Confirm raw secret and email were scrubbed from all emitted rows.
    serialized = json.dumps(list(result.sft_rows) + list(result.dpo_rows))
    assert fake_secret not in serialized
    assert "alice.secret@corp.internal" not in serialized

    # Verify atomic artifact export and manifest digests.
    written = write_mine_artifacts(result, tmp_path / "mined_out")
    assert written.sft_path.is_file()
    assert written.dpo_path.is_file()
    assert written.manifest_path.is_file()
    assert written.sft_count == len(result.sft_rows)
    assert written.dpo_count == len(result.dpo_rows)

    # Reject option-injection git refs loudly.
    with pytest.raises(ActuatorRefusal):
        mine_git_history(repo, branch="--upload-pack=evil")


def test_mine_pr_export_and_session_compiler_error_recovery(tmp_path: Path) -> None:
    pr_file = tmp_path / "prs.json"
    pr_file.write_text(
        json.dumps(
            [
                {
                    "number": 42,
                    "title": "Fix Triton softmax mask boundary",
                    "repo": "iluvatar/kernels",
                    "merge_commit_sha": "a" * 40,
                    "base_sha": "b" * 40,
                    "files": ["kernels/softmax.py"],
                    "review_feedback": "Mask out-of-bounds columns with -inf instead of 0.0.",
                    "rejected_diff": "- vals = tl.load(ptr)\n+ vals = tl.load(ptr, mask=m, other=0.0)\n",
                    "merged_diff": "- vals = tl.load(ptr)\n+ vals = tl.load(ptr, mask=m, other=-float('inf'))\n",
                }
            ]
        ),
        encoding="utf-8",
    )
    pr_res = mine_pr_export(pr_file)
    assert len(pr_res.sft_rows) == 1
    assert len(pr_res.dpo_rows) == 1
    assert pr_res.dpo_rows[0]["provenance"]["pr_number"] == 42
    assert "-float('inf')" in pr_res.dpo_rows[0]["chosen"][0]["content"]
    assert "other=0.0" in pr_res.dpo_rows[0]["rejected"][0]["content"]

    # Session compiler-error recovery trace.
    trace = CapturedTrace(
        trace_id="sess-compile-1",
        source_format="proxy_jsonl",
        harness="pi",
        model="Qwen/Qwen3-4B",
        task_id="kernel_softmax_01",
        passed=True,
        acl_scope="org",
        weight_eligible=True,
        turns=(
            TraceTurn(role="user", content="Implement fused_add and pass pytest."),
            TraceTurn(
                role="assistant",
                content="def fused_add(a, b)\n    return a + b",
                tool_calls=(ToolCallRecord(name="write_file", arguments={"path": "op.py"}),),
            ),
            TraceTurn(
                role="tool",
                tool_name="pytest",
                content="SyntaxError: expected ':' on line 1 (exit code: 1)",
                exit_code=1,
                is_error=True,
            ),
            TraceTurn(
                role="assistant",
                content="def fused_add(a, b):\n    return a + b",
                tool_calls=(ToolCallRecord(name="write_file", arguments={"path": "op.py"}),),
            ),
            TraceTurn(
                role="tool",
                tool_name="pytest",
                content="4 passed in 0.12s",
                exit_code=0,
                is_error=False,
            ),
        ),
    )
    trace_res = mine_session_traces([trace])
    assert len(trace_res.sft_rows) == 1
    assert len(trace_res.dpo_rows) == 1
    assert "def fused_add(a, b):" in trace_res.dpo_rows[0]["chosen"][0]["content"]
    assert "def fused_add(a, b)\n" in trace_res.dpo_rows[0]["rejected"][0]["content"]
    assert trace_res.sft_rows[0]["provenance"]["verified_by"] == "tool_pass"


# ---------------------------------------------------------------------------
# 3. Generational RSI Forge tests (disjoint slices, rollback, SIM, replay, exhaustion)
# ---------------------------------------------------------------------------


class _DeterministicForgeRunner:
    """Fake runner simulating 3 generations: gen-1 promote, gen-2 family-forgetting reject, gen-3 recover+promote."""

    def __init__(self, family_map: dict[str, str]) -> None:
        self.family_map = family_map
        self.train_requests: list[GenerationTrainRequest] = []
        self.eval_calls: list[tuple[str, tuple[str, ...], int, bool]] = []

    def propose_and_train(self, request: GenerationTrainRequest) -> GenerationTrainOutput:
        self.train_requests.append(request)
        gen = request.generation
        cand = f"adapter-gen-{gen}"
        # Emit verified passing examples across all 3 families for replay accumulation.
        passing = tuple(
            ReplayExample(
                example_id=f"g{gen}-{fam}-{i}",
                family=fam,
                generation=gen,
                row={
                    "prompt": [{"role": "user", "content": f"Optimize {fam} variant {gen}-{i} kernel"}],
                    "completion": [{"role": "assistant", "content": f"Verified {fam} implementation {gen}-{i}"}],
                },
            )
            for fam in ("layernorm", "quantize_g64", "softmax")
            for i in range(3)
        )
        return GenerationTrainOutput(
            candidate_artifact=cand,
            sft_adapter_path=str(request.out_dir / "sft_adapter"),
            dpo_adapter_path=str(request.out_dir / "dpo_adapter"),
            passing_examples=passing,
            strategy_summary=f"strategy-gen-{gen}",
            metrics={"train_loss": round(1.0 / (gen + 1), 4)},
        )

    def evaluate_confirmation(
        self,
        artifact: str,
        task_ids: Sequence[str],
        *,
        generation: int,
        is_champion: bool,
    ) -> ConfirmationEvalOutput:
        ids = tuple(task_ids)
        self.eval_calls.append((artifact, ids, generation, is_champion))

        scores: dict[str, float] = {}
        attempts: dict[str, tuple[float, ...]] = {}
        fam_seen: dict[str, int] = {}
        for tid in ids:
            fam = self.family_map.get(tid, "default")
            fam_idx = fam_seen.get(fam, 0)
            fam_seen[fam] = fam_idx + 1
            if artifact == "base-model":
                # Base solves 25% of tasks in every family.
                val = 1.0 if (fam_idx % 4 == 0) else 0.0
                att = (1.0, 1.0, 0.0) if val else (0.0, 0.0, 0.0)
            elif artifact == "adapter-gen-1":
                # Gen-1 improves cleanly to 75% in every family (superset of base passes).
                val = 1.0 if (fam_idx % 4 != 3) else 0.0
                att = (1.0, 1.0, 1.0) if val else (0.0, 1.0, 0.0)
            elif artifact == "adapter-gen-2":
                # Gen-2 suffers catastrophic forgetting on quantize_g64 (0%!),
                # while passing other families — must be REJECTED by per-family floor!
                if fam == "quantize_g64":
                    val = 0.0
                    att = (0.0, 0.0, 0.0)
                else:
                    val = 1.0
                    att = (1.0, 1.0, 1.0)
            elif artifact == "adapter-gen-3":
                # Gen-3 recovers quantize_g64 using replay + SIM memory and beats gen-1 cleanly (100%).
                val = 1.0
                att = (1.0, 1.0, 1.0)
            else:
                val = 0.0
                att = (0.0, 0.0, 0.0)
            scores[tid] = val
            attempts[tid] = att

        return ConfirmationEvalOutput(
            per_task_scores=scores,
            per_task_attempts=attempts,
            canary_score=0.95,
            format_validity_rate=1.0,
            mean_output_tokens=200.0,
            diagnostics=f"eval:{artifact}:gen-{generation}",
        )


def test_run_forge_three_generations_disjoint_slices_rollback_sim_and_replay(
    tmp_path: Path,
) -> None:
    families = ("layernorm", "quantize_g64", "softmax")
    train_ids = tuple(f"train-{i}" for i in range(18))
    conf_ids = tuple(f"conf-{i}" for i in range(72))  # 3 disjoint slices of 24 tasks
    test_ids = tuple(f"test-{i}" for i in range(24))
    family_map = {
        tid: families[idx % len(families)]
        for idx, tid in enumerate(train_ids + conf_ids + test_ids)
    }

    cfg = ForgeConfig(
        base_model="base-model",
        output_dir=str(tmp_path / "forge_run"),
        max_generations=3,
        training_mode="sft_then_dpo",
        outcome_type="binary",
        gate_mode="disjoint_slices",
        confirmation_slice_size=24,
        alpha=0.05,
        family_regression_margin=0.05,
        pass_k=3,
        strict_gate=True,
        replay_mix_ratio=0.25,
        replay_min_per_family=2,
        lora_targets="shared-backbone",
        train_ids=train_ids,
        confirmation_pool_ids=conf_ids,
        test_ids=test_ids,
        family_map=family_map,
    )
    runner = _DeterministicForgeRunner(family_map)
    result = run_forge(cfg, runner=runner)

    assert result.stopped_reason == "completed_max_generations"
    assert len(result.generations) == 3

    g1, g2, g3 = result.generations
    # Gen-1 promoted cleanly.
    assert g1.promoted is True
    assert g1.certified is True
    assert g1.decision == "promoted"
    assert g1.champion_after == "adapter-gen-1"

    # Gen-2 rejected due to quantize_g64 family forgetting -> hard rollback to adapter-gen-1!
    assert g2.promoted is False
    assert g2.certified is False
    assert g2.decision == "rejected"
    assert g2.champion_after == "adapter-gen-1"
    assert g2.verdict is not None
    assert "quantize_g64" in g2.verdict.regressed_families

    # SIM memory captured Gen-2's rejection and was passed to Gen-3!
    assert len(result.sim_memory) == 1
    assert result.sim_memory[0].generation == 2
    assert "quantize_g64" in result.sim_memory[0].regressed_families
    assert len(runner.train_requests[2].sim_memory) == 1
    assert runner.train_requests[2].init_adapter_path == "adapter-gen-1"
    assert runner.train_requests[2].lora_targets == "shared-backbone"
    # Stage plan wires SFT -> DPO init_adapter_path & shared-backbone targets!
    stages_g3 = runner.train_requests[2].stage_plan["stages"]
    assert stages_g3[0]["stage"] == "envelope_matched_sft"
    assert stages_g3[0]["init_adapter_path"] == "adapter-gen-1"
    assert stages_g3[1]["stage"] == "execution_outcome_dpo"
    assert stages_g3[1]["init_adapter_path"] == stages_g3[0]["out_dir"]
    # Cumulative family-stratified replay mix was generated for Gen-3 and ready for --replay-mix!
    replay_g3 = runner.train_requests[2].replay_mix
    assert replay_g3 is not None
    assert replay_g3.path.is_file()
    assert replay_g3.cli_flag.endswith(":0.25")
    assert set(replay_g3.family_counts.keys()) == {"layernorm", "quantize_g64", "softmax"}
    assert all(c >= 2 for c in replay_g3.family_counts.values())

    # Gen-3 promoted after recovering quantize_g64!
    assert g3.promoted is True
    assert g3.certified is True
    assert g3.champion_after == "adapter-gen-3"
    assert result.lineage.current_champion == "adapter-gen-3"
    assert result.lineage.champion_generation == 3

    # Verify all 3 confirmation slices were STRICTLY DISJOINT!
    s1 = set(g1.slice_allocation.task_ids)
    s2 = set(g2.slice_allocation.task_ids)
    s3 = set(g3.slice_allocation.task_ids)
    assert len(s1) == len(s2) == len(s3) == 24
    assert s1.isdisjoint(s2) and s2.isdisjoint(s3) and s1.isdisjoint(s3)

    # Verify failed-task curriculum passed to Gen-3 NEVER leaked Gen-3's slice or test_ids!
    curr_g3 = set(runner.train_requests[2].targeted_curriculum_ids)
    assert len(curr_g3) > 0
    assert curr_g3.isdisjoint(s3)
    assert curr_g3.isdisjoint(set(test_ids))

    # Verify untouched final test split evaluated EXACTLY ONCE (test_reads == 1)!
    assert result.split_state["test_reads"] == 1
    assert result.final_test_verdict is not None
    assert result.final_test_verdict.promoted is True
    assert result.final_test_verdict.pass_k_metrics["pass_pow_k"] == pytest.approx(1.0)

    # Verify durable files on disk.
    assert result.state_path.is_file()
    assert result.decision_tsv_path.is_file()
    assert result.sim_memory_path.is_file()
    tsv_lines = result.decision_tsv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(tsv_lines) == 4  # header + 3 generations


def test_forge_pool_exhaustion_and_sealed_test_enforcement(tmp_path: Path) -> None:
    conf_ids = tuple(f"conf-{i}" for i in range(15))
    test_ids = tuple(f"test-{i}" for i in range(10))
    fmap = {tid: "core" for tid in conf_ids + test_ids}

    cfg = ForgeConfig(
        base_model="base-model",
        output_dir=str(tmp_path / "exhaust_run"),
        max_generations=3,
        gate_mode="disjoint_slices",
        confirmation_slice_size=12,
        train_ids=("train-0", "train-1"),
        confirmation_pool_ids=conf_ids,
        test_ids=test_ids,
        family_map=fmap,
    )
    runner = _DeterministicForgeRunner(fmap)
    result = run_forge(cfg, runner=runner)

    # Gen-1 consumes 12 of 15 confirmation tasks; Gen-2 sees only 3 left -> pool_exhausted!
    assert result.stopped_reason == "pool_exhausted"
    assert len(result.generations) == 2
    assert result.generations[0].status == "completed"
    assert result.generations[1].status == "pool_exhausted"
    assert result.generations[1].decision == "pool_exhausted"

    # SealedSplitTracker refuses overlapping splits and refuses a second test read.
    with pytest.raises(ActuatorRefusal):
        SealedSplitTracker(
            train_ids=("a", "b"),
            confirmation_pool_ids=("b", "c"),
            test_ids=("d",),
        )
    tracker = SealedSplitTracker(
        train_ids=("a",),
        confirmation_pool_ids=("c1", "c2"),
        test_ids=("t1",),
        confirmation_slice_size=2,
    )
    assert tracker.consume_test_split() == ("t1",)
    with pytest.raises(ActuatorRefusal):
        tracker.consume_test_split()


def test_bonferroni_alpha_spending_and_unverified_override(tmp_path: Path) -> None:
    # Bonferroni & alpha-spending effective alpha bounds.
    t_bonf = SealedSplitTracker(
        train_ids=("t",),
        confirmation_pool_ids=tuple(f"c{i}" for i in range(10)),
        test_ids=("u",),
        gate_mode="bonferroni",
        confirmation_slice_size=10,
        max_generations=4,
        alpha=0.04,
    )
    assert t_bonf.effective_alpha_for_generation(1) == pytest.approx(0.01)

    t_spend = SealedSplitTracker(
        train_ids=("t",),
        confirmation_pool_ids=tuple(f"c{i}" for i in range(10)),
        test_ids=("u",),
        gate_mode="alpha_spending",
        confirmation_slice_size=10,
        max_generations=4,
        alpha=0.05,
    )
    spent_sum = sum(t_spend.effective_alpha_for_generation(g) for g in range(1, 5))
    assert spent_sum == pytest.approx(0.05)

    # strict_gate=False without override_reason must be refused!
    with pytest.raises(ValueError):
        ForgeConfig(
            base_model="base-model",
            output_dir=str(tmp_path / "bad_override"),
            strict_gate=False,
            override_reason="   ",
        )

    # strict_gate=False with override_reason never stamps certified=True.
    conf_ids = tuple(f"c{i}" for i in range(12))
    fmap = {tid: "quantize_g64" for tid in conf_ids}

    class _WeakRunner(_DeterministicForgeRunner):
        def evaluate_confirmation(
            self,
            artifact: str,
            task_ids: Sequence[str],
            *,
            generation: int,
            is_champion: bool,
        ) -> ConfirmationEvalOutput:
            # Candidate identical to base (fails significance!).
            return ConfirmationEvalOutput(
                per_task_scores={tid: 0.0 for tid in task_ids},
                canary_score=0.9,
                format_validity_rate=1.0,
            )

    cfg = ForgeConfig(
        base_model="base-model",
        output_dir=str(tmp_path / "override_run"),
        max_generations=1,
        confirmation_slice_size=12,
        strict_gate=False,
        override_reason="exploratory smoke checkpoint",
        train_ids=("tr0",),
        confirmation_pool_ids=conf_ids,
        test_ids=(),
        family_map=fmap,
        evaluate_final_test=False,
    )
    res = run_forge(cfg, runner=_WeakRunner(fmap))
    g1 = res.generations[0]
    assert g1.promoted is True
    assert g1.certified is False
    assert g1.decision == "unverified_override"
    assert g1.verdict is not None
    assert g1.verdict.override_reason == "exploratory smoke checkpoint"
    tsv = res.decision_tsv_path.read_text(encoding="utf-8")
    assert "unverified_override" in tsv
    assert "exploratory smoke checkpoint" in tsv


def test_continuous_wilcoxon_gate_and_replay_mix_dedup_and_cli(tmp_path: Path) -> None:
    # Continuous outcome type (Wilcoxon + bootstrap CI) + token budget gate + pass^k helper.
    pk = compute_pass_pow_k({"a": [1, 1, 1], "b": [1, 0, 1]}, k=3)
    assert pk["pass_pow_k"] == pytest.approx(0.5)
    assert pk["pass_at_1"] == pytest.approx(1.0)

    # Replay mix preserves minority family quota while removing near-duplicates and PII.
    examples = [
        ReplayExample(
            example_id=f"maj-{i}",
            family="softmax",
            generation=1,
            row={"text": f"softmax implementation variant {i} with email user@example.com"},
        )
        for i in range(6)
    ] + [
        ReplayExample(
            example_id="maj-dup",
            family="softmax",
            generation=1,
            row={"text": "softmax implementation variant 0 with email user@example.com"},
        ),
        ReplayExample(
            example_id="min-0",
            family="layernorm",
            generation=1,
            row={"text": "layernorm fused triton reduction kernel alpha"},
        ),
        ReplayExample(
            example_id="min-1",
            family="layernorm",
            generation=1,
            row={"text": "layernorm fused triton reduction kernel beta"},
        ),
    ]
    replay = build_generational_replay_mix(
        examples,
        tmp_path / "replay.jsonl",
        ratio=0.15,
        min_per_family=2,
        max_examples=5,
    )
    assert replay.family_counts["layernorm"] >= 2
    assert replay.dedup_removed >= 1
    assert replay.pii_findings_scrubbed >= 1
    assert replay.cli_flag.endswith(":0.15")
    assert "user@example.com" not in replay.path.read_text(encoding="utf-8")

    # Continuous Forge run with Wilcoxon signed-rank promotion.
    conf_ids = tuple(f"c-{i}" for i in range(16))
    fmap = {tid: "kernel" for tid in conf_ids}

    class _ContinuousRunner(_DeterministicForgeRunner):
        def evaluate_confirmation(
            self,
            artifact: str,
            task_ids: Sequence[str],
            *,
            generation: int,
            is_champion: bool,
        ) -> ConfirmationEvalOutput:
            base = 1.0 if artifact == "base-model" else 1.45
            return ConfirmationEvalOutput(
                per_task_scores={tid: base + 0.01 * i for i, tid in enumerate(task_ids)},
                canary_score=0.95,
                format_validity_rate=1.0,
                mean_output_tokens=150.0,
            )

    cfg = ForgeConfig(
        base_model="base-model",
        output_dir=str(tmp_path / "cont_run"),
        max_generations=1,
        training_mode="online_grpo",
        outcome_type="continuous",
        confirmation_slice_size=16,
        train_ids=("tr0",),
        confirmation_pool_ids=conf_ids,
        test_ids=(),
        family_map=fmap,
        evaluate_final_test=False,
    )
    cont_res = run_forge(cfg, runner=_ContinuousRunner(fmap))
    assert cont_res.generations[0].promoted is True
    assert cont_res.generations[0].certified is True
    assert cont_res.generations[0].verdict is not None
    assert cont_res.generations[0].verdict.stats_block["test"] == "wilcoxon_signed_rank_plus_bootstrap"

    # CLI subparser dispatch for `forge status`.
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    add_forge_subparser(sub)
    ns = parser.parse_args(["forge", "status", "--output-dir", str(tmp_path / "cont_run"), "--json"])
    assert run_forge_cli(ns) == 0


def test_health_gates_proxy_invalidation_and_resume(tmp_path: Path) -> None:
    conf_ids = tuple(f"c-{i}" for i in range(24))
    fmap = {tid: "core" for tid in conf_ids}

    class _UnhealthyRunner(_DeterministicForgeRunner):
        def evaluate_confirmation(
            self,
            artifact: str,
            task_ids: Sequence[str],
            *,
            generation: int,
            is_champion: bool,
        ) -> ConfirmationEvalOutput:
            if artifact == "base-model":
                return ConfirmationEvalOutput(
                    per_task_scores={tid: 0.0 for tid in task_ids},
                    canary_score=0.95,
                    format_validity_rate=1.0,
                    mean_output_tokens=100.0,
                )
            # Candidate passes all tasks, BUT blows token budget, drops canary,
            # drops format validity, and has an inverted proxy yardstick!
            return ConfirmationEvalOutput(
                per_task_scores={tid: 1.0 for tid in task_ids},
                canary_score=0.80,
                format_validity_rate=0.70,
                mean_output_tokens=400.0,
                proxy_scores=(0.9, 0.8, 0.7, 0.6, 0.5, 0.4),
                true_rerun_scores=(
                    (0.10, 0.105),
                    (0.25, 0.255),
                    (0.40, 0.405),
                    (0.55, 0.555),
                    (0.70, 0.705),
                    (0.85, 0.855),
                ),
            )

    cfg = ForgeConfig(
        base_model="base-model",
        output_dir=str(tmp_path / "health_run"),
        max_generations=1,
        confirmation_slice_size=12,
        train_ids=("tr0",),
        confirmation_pool_ids=conf_ids,
        test_ids=(),
        family_map=fmap,
        evaluate_final_test=False,
    )
    res = run_forge(cfg, runner=_UnhealthyRunner(fmap))
    g1 = res.generations[0]
    assert g1.promoted is False
    assert g1.verdict is not None
    joined = " | ".join(g1.verdict.failed_gates)
    assert "canary_regression" in joined
    assert "format_validity" in joined
    assert "token_budget_ratio" in joined
    assert "proxy_fidelity_invalidated" in joined

    # Resume with max_generations=2 must NOT re-evaluate gen-1's slice!
    cfg_resume = ForgeConfig(
        base_model="base-model",
        output_dir=str(tmp_path / "health_run"),
        max_generations=2,
        confirmation_slice_size=12,
        train_ids=("tr0",),
        confirmation_pool_ids=conf_ids,
        test_ids=(),
        family_map=fmap,
        resume=True,
        evaluate_final_test=False,
    )
    res2 = run_forge(cfg_resume, runner=_UnhealthyRunner(fmap))
    assert len(res2.generations) == 1
    assert res2.generations[0].generation == 2
    s1 = set(g1.slice_allocation.task_ids)
    s2 = set(res2.generations[0].slice_allocation.task_ids)
    assert s1.isdisjoint(s2)
    assert len(res2.sim_memory) == 2


def test_rsi_catalog_recipes_parse_cleanly() -> None:
    recipe_names = (
        "selfforge-kernel-rsi.yaml",
        "pr-feedback-rsi.yaml",
        "harness-weight-forge.yaml",
    )
    for name in recipe_names:
        path = REPO_ROOT / "recipes" / "catalog" / "rsi" / name
        assert path.is_file(), f"Missing RSI catalog recipe: {path}"
        parsed: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict)
        assert parsed["run"]["id"] == name.removesuffix(".yaml")
        assert parsed["model"]
        assert isinstance(parsed["steps"], list) and len(parsed["steps"]) >= 1
        assert any(step.get("kind") == "forge" for step in parsed["steps"])
        assert parsed["deliver"]
        assert parsed["report"]


def test_zero_torch_import_boundary() -> None:
    # Verify none of the new modules import torch at module load time.
    code = (
        "import sys; "
        "import actuator.audit.proxy_fidelity; "
        "import actuator.harness.pr_miner; "
        "import actuator.harness.forge; "
        "assert 'torch' not in sys.modules, 'torch must not be imported!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 4. Forge & PR/session miner regression tests
# ---------------------------------------------------------------------------


def test_subprocess_forge_runner_stage_yaml_cli_and_kernel_bench_builtin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Subprocess runner emits `-m actuator.cli run <stage_yaml>`, valid stage recipes, `--eval-cmd`, and built-in `env:kernel-bench`."""
    train_ds = tmp_path / "train.jsonl"
    dpo_ds = tmp_path / "dpo.jsonl"
    replay_file = tmp_path / "replay.jsonl"
    train_ds.write_text(
        "".join(f'{{"prompt": "hi {i}", "completion": "ok {i}"}}\n' for i in range(4)),
        encoding="utf-8",
    )
    dpo_ds.write_text(
        "".join(f'{{"prompt": "hi {i}", "chosen": "a {i}", "rejected": "b {i}"}}\n' for i in range(4)),
        encoding="utf-8",
    )
    replay_file.write_text('{"prompt": "r", "completion": "c"}\n', encoding="utf-8")

    replay = ReplayMixArtifact(
        path=replay_file,
        ratio=0.2,
        total_rows=1,
        family_counts={"core": 1},
        dedup_removed=0,
        pii_findings_scrubbed=0,
        sha256="sha256:deadbeef",
    )

    recorded_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        # Real `actuator run <yaml> --out <stage_out>` saves PEFT adapters under `<stage_out>/export-adapter`.
        out_dir = Path(cmd[cmd.index("--out") + 1])
        adapter_dir = out_dir / "export-adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text('{"peft_type": "LORA"}\n', encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr("actuator.harness.forge.subprocess.run", _fake_run)

    # Check every training mode generates schema-valid YAML, invokes `-m actuator.cli run`,
    # resolves `<stage_out>/export-adapter`, and threads it into stage 2's `init_adapter_path`.
    mode_expectations = [
        ("sft_then_dpo", ["sft", "dpo"], "prev-champ-adapter"),
        ("online_grpo", ["grpo"], "prev-champ-adapter"),
        ("sdft", ["self_distill"], None),
        ("sdpo", ["sdpo"], "prev-champ-adapter"),
    ]
    for mode, expected_kinds, init_adapter in mode_expectations:
        recorded_cmds.clear()
        gen_dir = tmp_path / f"mode_{mode}"
        stages = (
            [
                {
                    "stage": "envelope_matched_sft",
                    "base_model": "Qwen/Qwen3-0.6B",
                    "init_adapter_path": init_adapter,
                    "lora_targets": "shared-backbone",
                    "replay_mix": replay.cli_flag,
                    "out_dir": str(gen_dir / "sft_adapter"),
                },
                {
                    "stage": "execution_outcome_dpo",
                    "base_model": "Qwen/Qwen3-0.6B",
                    "init_adapter_path": str(gen_dir / "sft_adapter"),
                    "lora_targets": "shared-backbone",
                    "replay_mix": replay.cli_flag,
                    "out_dir": str(gen_dir / "dpo_adapter"),
                },
            ]
            if mode == "sft_then_dpo"
            else [
                {
                    "stage": mode,
                    "base_model": "Qwen/Qwen3-0.6B",
                    "init_adapter_path": init_adapter,
                    "lora_targets": "shared-backbone",
                    "replay_mix": replay.cli_flag,
                    "out_dir": str(gen_dir / f"{mode}_adapter"),
                }
            ]
        )
        req = GenerationTrainRequest(
            generation=2,
            base_model="Qwen/Qwen3-0.6B",
            champion_artifact=init_adapter or "Qwen/Qwen3-0.6B",
            training_mode=mode,  # type: ignore[arg-type]
            train_task_ids=("t1",),
            targeted_curriculum_ids=(),
            replay_mix=replay,
            sim_memory=(),
            lora_targets="shared-backbone",
            init_adapter_path=init_adapter,
            stage_plan={"mode": mode, "stages": stages},
            out_dir=gen_dir,
        )
        runner = SubprocessForgeRunner(
            train_dataset=train_ds,
            dpo_dataset=dpo_ds,
            eval_env="env:kernel-bench",
        )
        train_out = runner.propose_and_train(req)

        assert len(recorded_cmds) == len(expected_kinds)
        for s_idx, (cmd, expected_kind, stage_def) in enumerate(
            zip(recorded_cmds, expected_kinds, stages, strict=True)
        ):
            assert cmd[:4] == [sys.executable, "-m", "actuator.cli", "run"]
            assert "--replay-mix" in cmd
            assert cmd[cmd.index("--replay-mix") + 1] == replay.cli_flag
            stage_yaml = Path(cmd[4])
            assert stage_yaml.is_file()
            loaded = load_recipe_or_pipeline(stage_yaml)
            assert loaded.transform.kind == expected_kind
            assert loaded.lora is not None and loaded.lora.targets == "shared-backbone"
            if mode == "sft_then_dpo" and s_idx == 1:
                assert loaded.transform.init_adapter_path == str(gen_dir / "sft_adapter" / "export-adapter")
            else:
                assert loaded.transform.init_adapter_path == stage_def["init_adapter_path"]

        if mode == "sft_then_dpo":
            assert train_out.sft_adapter_path == str(gen_dir / "sft_adapter" / "export-adapter")
            assert train_out.dpo_adapter_path == str(gen_dir / "dpo_adapter" / "export-adapter")
            assert train_out.candidate_artifact == str(gen_dir / "dpo_adapter" / "export-adapter")
        else:
            assert train_out.candidate_artifact == str(gen_dir / f"{mode}_adapter" / "export-adapter")

    # Restore real subprocess.run for real `--eval-cmd` and built-in `env:kernel-bench` execution.
    monkeypatch.undo()

    # Real `--eval-cmd` wiring through `add_forge_subparser` -> `ForgeConfig.eval_command`.
    eval_script = tmp_path / "eval_hook.py"
    eval_script.write_text(
        "import json, sys\n"
        "req = json.loads(sys.stdin.read())\n"
        "score = 0.0 if req['is_champion'] else 1.0\n"
        "print(json.dumps({\n"
        "  'per_task_scores': {tid: score for tid in req['task_ids']},\n"
        "  'format_validity_rate': 1.0,\n"
        "  'canary_score': 0.95,\n"
        "}))\n",
        encoding="utf-8",
    )
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    add_forge_subparser(sub)
    parsed_ns = parser.parse_args(
        [
            "forge",
            "run",
            "--config",
            str(tmp_path / "cfg.json"),
            "--eval-cmd",
            f"{sys.executable} {eval_script}",
            "--eval-env",
            "env:kernel-bench",
        ]
    )
    assert parsed_ns.eval_cmd == f"{sys.executable} {eval_script}"
    assert parsed_ns.eval_env == "env:kernel-bench"

    cmd_runner = SubprocessForgeRunner(eval_command=[sys.executable, str(eval_script)])
    ev_out = cmd_runner.evaluate_confirmation("cand-1", ["k1", "k2"], generation=1, is_champion=False)
    assert ev_out.per_task_scores == {"k1": 1.0, "k2": 1.0}
    assert ev_out.format_validity_rate == 1.0

    # Built-in `env:kernel-bench` evaluator grades real kernel candidates (pure stdlib, zero torch).
    from actuator.probes.envs.kernel_bench import build_kernel_bench_catalog, reference_python_source

    specs = build_kernel_bench_catalog(["rmsnorm"])[:1]
    task_id = specs[0].task_id
    good_dir = tmp_path / "good_kernels"
    bad_dir = tmp_path / "bad_kernels"
    good_dir.mkdir()
    bad_dir.mkdir()
    (good_dir / f"{task_id}.py").write_text(
        reference_python_source("rmsnorm"),
        encoding="utf-8",
    )
    (bad_dir / f"{task_id}.py").write_text(
        "REPLACED_COUNT = 1\n"
        "def run_kernel(x, weight, eps=1e-6):\n"
        "    return [[0.0 for _ in row] for row in x]\n",
        encoding="utf-8",
    )
    kb_runner = SubprocessForgeRunner(eval_env="env:kernel-bench", outcome_type="binary")
    good_eval = kb_runner.evaluate_confirmation(str(good_dir), [task_id], generation=1, is_champion=False)
    bad_eval = kb_runner.evaluate_confirmation(str(bad_dir), [task_id], generation=1, is_champion=True)
    assert good_eval.per_task_scores[task_id] == 1.0
    assert good_eval.format_validity_rate == 1.0
    assert bad_eval.per_task_scores[task_id] == 0.0


def test_forge_resume_preserves_sealed_final_test_verdict(tmp_path: Path) -> None:
    """`--resume` reloads and never overwrites a sealed non-null `final_test_verdict`."""
    conf_ids = tuple(f"c-{i}" for i in range(24))
    test_ids = tuple(f"t-{i}" for i in range(12))
    fmap = {tid: "core" for tid in conf_ids + test_ids}

    class _PassRunner(_DeterministicForgeRunner):
        def evaluate_confirmation(
            self,
            artifact: str,
            task_ids: Sequence[str],
            *,
            generation: int,
            is_champion: bool,
        ) -> ConfirmationEvalOutput:
            self.eval_calls.append((artifact, tuple(task_ids), generation, is_champion))
            score = 0.0 if artifact == "base-model" else 1.0
            return ConfirmationEvalOutput(
                per_task_scores={tid: score for tid in task_ids},
                canary_score=0.95,
                format_validity_rate=1.0,
                mean_output_tokens=100.0,
            )

    out_dir = tmp_path / "resume_sealed_test"
    cfg1 = ForgeConfig(
        base_model="base-model",
        output_dir=str(out_dir),
        max_generations=1,
        confirmation_slice_size=12,
        train_ids=("tr-0",),
        confirmation_pool_ids=conf_ids,
        test_ids=test_ids,
        family_map=fmap,
        evaluate_final_test=True,
    )
    res1 = run_forge(cfg1, runner=_PassRunner(fmap))
    assert res1.final_test_verdict is not None
    assert res1.final_test_verdict.promoted is True
    assert res1.split_state["test_reads"] == 1

    # Resume with max_generations=2: final_test_verdict must remain preserved (NEVER null!).
    cfg2 = cfg1.model_copy(update={"max_generations": 2, "resume": True})
    runner2 = _PassRunner(fmap)
    res2 = run_forge(cfg2, runner=runner2)
    assert res2.final_test_verdict is not None
    assert res2.final_test_verdict.promoted is True
    assert res2.final_test_verdict.delta == pytest.approx(res1.final_test_verdict.delta)
    assert res2.split_state["test_reads"] == 1
    # Confirm final test_ids were NOT re-evaluated on resume.
    assert not any(set(call[1]) == set(test_ids) for call in runner2.eval_calls)
    persisted = json.loads((out_dir / "forge_state.json").read_text(encoding="utf-8"))
    assert persisted["final_test_verdict"] is not None
    assert persisted["final_test_verdict"]["promoted"] is True


def test_pr_miner_session_traces_load_traces_format_otel_sqlite_and_weight_eligible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`load_traces(..., format=...)` loads OTLP & SQLite, never swallows TypeError, and defaults `require_weight_eligible=True`."""
    # 1. Real proxy_sqlite database with a verified compiler-error recovery trajectory.
    db_path = tmp_path / "proxy_capture.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE sessions (session_id TEXT, acl_scope TEXT, weight_eligible INTEGER, passed INTEGER)"
    )
    conn.execute(
        "CREATE TABLE turns (session_id TEXT, turn_idx INTEGER, role TEXT, content TEXT, tool_name TEXT, exit_code INTEGER, is_error INTEGER, metadata_json TEXT)"
    )
    conn.execute("INSERT INTO sessions VALUES ('s1', 'org', 1, 1)")
    conn.executemany(
        "INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("s1", 0, "user", "Fix add.py so pytest passes.", "", None, 0, "{}"),
            ("s1", 1, "assistant", "def add(a, b)\n    return a + b", "", None, 0, "{}"),
            ("s1", 2, "tool", "SyntaxError: expected ':'", "pytest", 1, 1, "{}"),
            ("s1", 3, "assistant", "def add(a, b):\n    return a + b", "", None, 0, "{}"),
            ("s1", 4, "tool", "2 passed in 0.05s", "pytest", 0, 0, '{"passed": true}'),
        ],
    )
    conn.commit()
    conn.close()

    sqlite_res = mine_session_traces(db_path, trace_format="proxy_sqlite")
    assert len(sqlite_res.sft_rows) == 1
    assert len(sqlite_res.dpo_rows) == 1
    assert "def add(a, b):" in sqlite_res.sft_rows[0]["completion"][0]["content"]

    # 2. Real OTLP / OTEL JSON trace file.
    otel_path = tmp_path / "otel_traces.json"
    otel_payload = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "pi"}},
                        {"key": "actuator.acl_scope", "value": {"stringValue": "org"}},
                        {"key": "actuator.weight_eligible", "value": {"boolValue": True}},
                        {"key": "actuator.passed", "value": {"boolValue": True}},
                    ]
                },
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "otel-compile-1",
                                "startTimeUnixNano": "1000",
                                "attributes": [
                                    {
                                        "key": "gen_ai.input.messages",
                                        "value": {
                                            "stringValue": json.dumps(
                                                [
                                                    {"role": "user", "content": "Fix mul.py"},
                                                    {"role": "assistant", "content": "def mul(x,y)\n return x*y"},
                                                    {"role": "tool", "name": "pytest", "content": "SyntaxError: invalid syntax"},
                                                    {"role": "assistant", "content": "def mul(x, y):\n    return x * y"},
                                                    {"role": "tool", "name": "pytest", "content": "3 passed in 0.04s"},
                                                ]
                                            )
                                        },
                                    }
                                ],
                            }
                        ]
                    }
                ],
            }
        ]
    }
    otel_path.write_text(json.dumps(otel_payload), encoding="utf-8")
    otel_res = mine_session_traces(otel_path, trace_format="otel")
    assert len(otel_res.sft_rows) == 1
    assert len(otel_res.dpo_rows) == 1

    # 3. TypeError from load_traces must NEVER be swallowed.
    def _boom(*args: Any, **kwargs: Any) -> list[CapturedTrace]:
        raise TypeError("unexpected signature mismatch")

    monkeypatch.setattr("actuator.harness.pr_miner.load_traces", _boom)
    with pytest.raises(TypeError, match="unexpected signature mismatch"):
        mine_session_traces(otel_path)
    monkeypatch.undo()

    # 4. Default require_weight_eligible=True skips weight_eligible=False traces.
    ineligible_trace = CapturedTrace(
        trace_id="inelig-1",
        source_format="proxy_jsonl",
        passed=True,
        weight_eligible=False,
        turns=(
            TraceTurn(role="user", content="Fix fn"),
            TraceTurn(role="assistant", content="def f()\n pass"),
            TraceTurn(role="tool", tool_name="pytest", content="SyntaxError", exit_code=1, is_error=True),
            TraceTurn(role="assistant", content="def f():\n    pass"),
            TraceTurn(role="tool", tool_name="pytest", content="1 passed", exit_code=0),
        ),
    )
    assert len(mine_session_traces([ineligible_trace]).sft_rows) == 0
    assert len(mine_session_traces([ineligible_trace], require_weight_eligible=False).sft_rows) == 1


def test_pr_miner_rejects_unverified_tool_turns_and_failed_traces() -> None:
    """Never label `cat`/`ls`/empty-output turns or non-passing traces as verified fixes."""
    base_prefix = (
        TraceTurn(role="user", content="Fix op.py"),
        TraceTurn(role="assistant", content="def op(x)\n return x"),
        TraceTurn(role="tool", tool_name="pytest", content="SyntaxError: expected ':'", exit_code=1, is_error=True),
    )

    # Case 1: parent trace has passed=False despite pytest exit_code=0 -> REJECT.
    t_failed_parent = CapturedTrace(
        trace_id="failed-parent",
        source_format="proxy_jsonl",
        passed=False,
        weight_eligible=True,
        turns=base_prefix
        + (
            TraceTurn(role="assistant", content="def op(x):\n    return x"),
            TraceTurn(role="tool", tool_name="pytest", content="2 passed", exit_code=0),
        ),
    )
    # Case 2: parent trace has passed=None -> REJECT.
    t_unknown_parent = CapturedTrace(
        trace_id="unknown-parent",
        source_format="proxy_jsonl",
        passed=None,
        weight_eligible=True,
        turns=t_failed_parent.turns,
    )
    # Case 3: passed=True, but verifying tool is `cat` with exit_code=0 -> REJECT.
    t_cat = CapturedTrace(
        trace_id="cat-turn",
        source_format="proxy_jsonl",
        passed=True,
        weight_eligible=True,
        turns=base_prefix
        + (
            TraceTurn(
                role="assistant",
                content="Inspect file",
                tool_calls=(ToolCallRecord(name="bash", arguments={"command": "cat op.py"}),),
            ),
            TraceTurn(role="tool", tool_name="bash", content="def op(x):\n    return x", exit_code=0),
        ),
    )
    # Case 4: passed=True, but verifying tool is `ls` with exit_code=0 -> REJECT.
    t_ls = CapturedTrace(
        trace_id="ls-turn",
        source_format="proxy_jsonl",
        passed=True,
        weight_eligible=True,
        turns=base_prefix
        + (
            TraceTurn(
                role="assistant",
                content="List dir",
                tool_calls=(ToolCallRecord(name="bash", arguments={"command": "ls -la"}),),
            ),
            TraceTurn(role="tool", tool_name="bash", content="op.py\ntest_op.py", exit_code=0),
        ),
    )
    # Case 5: passed=True, empty tool output and non-verify command -> REJECT.
    t_empty = CapturedTrace(
        trace_id="empty-turn",
        source_format="proxy_jsonl",
        passed=True,
        weight_eligible=True,
        turns=base_prefix
        + (
            TraceTurn(role="assistant", content="Done"),
            TraceTurn(role="tool", tool_name="bash", content="", exit_code=None),
        ),
    )
    # Case 6: passed=True AND bash ran `pytest -q` with exit_code=0 -> ACCEPT.
    t_verified = CapturedTrace(
        trace_id="verified-turn",
        source_format="proxy_jsonl",
        passed=True,
        weight_eligible=True,
        turns=base_prefix
        + (
            TraceTurn(
                role="assistant",
                content="def op(x):\n    return x",
                tool_calls=(ToolCallRecord(name="bash", arguments={"command": "pytest -q"}),),
            ),
            TraceTurn(role="tool", tool_name="bash", content="", exit_code=0),
        ),
    )

    res = mine_session_traces([t_failed_parent, t_unknown_parent, t_cat, t_ls, t_empty, t_verified])
    assert len(res.sft_rows) == 1
    assert res.sft_rows[0]["provenance"]["trace_id"] == "verified-turn"
    assert len(res.dpo_rows) == 1


def test_pr_miner_git_no_ext_diff_and_non_ascii_paths(tmp_path: Path) -> None:
    """Never execute repo-local `diff.external`, and preserve non-ASCII paths like `src/café.py`."""
    repo = tmp_path / "ext_diff_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Actuator Test")

    sentinel = tmp_path / "ext_diff_executed.txt"
    evil_diff = tmp_path / "evil_diff.sh"
    evil_diff.write_text(f"#!/bin/sh\necho PWNED > {sentinel}\nexit 0\n", encoding="utf-8")
    evil_diff.chmod(evil_diff.stat().st_mode | stat.S_IXUSR)
    _git(repo, "config", "diff.external", str(evil_diff))

    cafe = repo / "src" / "café.py"
    cafe.parent.mkdir(parents=True)
    cafe.write_text("def price(x):\n    return x / 0\n", encoding="utf-8")
    _git(repo, "add", "src/café.py")
    _git(repo, "commit", "-m", "initial commit")

    cafe.write_text("def price(x):\n    return x * 2\n", encoding="utf-8")
    _git(repo, "add", "src/café.py")
    _git(repo, "commit", "-m", "fix: avoid divide by zero in café module")

    res = mine_git_history(repo)
    assert not sentinel.exists(), "git diff.external must NEVER be executed!"
    assert len(res.sft_rows) == 1
    files_changed = res.sft_rows[0]["provenance"]["files_changed"]
    assert "src/café.py" in files_changed
    assert "return x * 2" in res.sft_rows[0]["completion"][0]["content"]


def test_pr_miner_sensitive_files_and_aws_db_secret_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skip sensitive files outright, scrub AWS/DB/private-key/high-entropy secrets, and drop rows with residual secrets."""
    repo = tmp_path / "secret_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Actuator Test")

    # Commit 1: sensitive files only -> must be skipped outright.
    sensitive_files = [
        ".env",
        ".env.production",
        "certs/server.pem",
        "tls.key",
        "ssh/id_rsa",
        "ssh/id_ed25519",
        "aws_credentials.json",
        "bundle.p12",
        "client.pfx",
    ]
    for rel in sensitive_files:
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("SECRET=initial\n", encoding="utf-8")
    app = repo / "app.py"
    app.write_text("def connect():\n    return None\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")

    # Commit 2: modify only sensitive files with fix message -> MUST be skipped outright!
    for rel in sensitive_files:
        (repo / rel).write_text("DB_PASSWORD=TopSecretEnvValue999!\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "fix: rotate env and tls secrets")

    # Commit 3: modify app.py containing AWS secret, DB URLs, and truncated private key.
    aws_secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    pg_pass = "SuperSecretPgPass99"
    mysql_pass = "SuperSecretMysql88"
    mongo_pass = "SuperSecretMongo77"
    redis_pass = "SuperSecretRedis66"
    hi_ent = "Zx9Qw2Mn7Kp4Vb8Tr1Ys6Df3Gh5Jk0Lp"
    app.write_text(
        f'AWS_SECRET_ACCESS_KEY = "{aws_secret}"\n'
        f'PG_URL = "postgres://admin:{pg_pass}@db.internal:5432/prod"\n'
        f'MYSQL_URL = "mysql://root:{mysql_pass}@localhost:3306/app"\n'
        f'MONGO_URL = "mongodb://svc:{mongo_pass}@mongo.local/db"\n'
        f'REDIS_URL = "redis://default:{redis_pass}@cache.local:6379/0"\n'
        f'CUSTOM_SIGNING = "{hi_ent}"\n'
        'KEY_HEAD = "-----BEGIN RSA PRIVATE KEY-----\\nMIIEpAIBAAKCAQEA..."\n',
        encoding="utf-8",
    )
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "fix: wire database config")

    res = mine_git_history(repo)
    assert res.metadata["sensitive_files_skipped"] == len(sensitive_files)
    assert len(res.sft_rows) == 1  # only commit 3 (commit 2 had only sensitive files!)
    serialized = json.dumps(list(res.sft_rows) + list(res.dpo_rows))
    for leaked in (
        "TopSecretEnvValue999!",
        aws_secret,
        pg_pass,
        mysql_pass,
        mongo_pass,
        redis_pass,
        hi_ent,
        "BEGIN RSA PRIVATE KEY",
    ):
        assert leaked not in serialized, f"Secret leaked into mined output: {leaked}"

    # Residual-secret fail-closed refusal: if scrubbing fails or leaves a secret, row MUST be dropped!
    def _broken_scrub(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        return (
            [{"prompt": [{"role": "user", "content": f"AWS_SECRET_ACCESS_KEY={aws_secret}"}]}],
            {"scrubbed": False, "total_findings": 0, "counts": {}},
        )

    monkeypatch.setattr("actuator.harness.pr_miner.scrub_dataset_pii", _broken_scrub)
    sft_out, dpo_out, report, _ = _stamp_and_scrub_rows(
        [{"prompt": [{"role": "user", "content": "clean"}], "completion": [{"role": "assistant", "content": "ok"}]}],
        [],
    )
    assert len(sft_out) == 0
    assert len(dpo_out) == 0
    assert report["residual_secret_rows_dropped"] == 1


def test_forge_certification_after_override_final_test_loss_and_status_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """No certification after override, final-test loss sets promoted=False & overall_promoted=False, `forge status` prints fields and exits non-zero."""
    conf_ids = tuple(f"c-{i}" for i in range(24))
    test_ids = tuple(f"t-{i}" for i in range(12))
    fmap = {tid: "core" for tid in conf_ids + test_ids}

    class _OverrideThenLoseRunner(_DeterministicForgeRunner):
        def evaluate_confirmation(
            self,
            artifact: str,
            task_ids: Sequence[str],
            *,
            generation: int,
            is_champion: bool,
        ) -> ConfirmationEvalOutput:
            is_test = set(task_ids) == set(test_ids)
            if is_test:
                # Candidate is WORSE than base on untouched final test!
                score = 1.0 if artifact == "base-model" else 0.0
            elif artifact == "base-model":
                score = 0.0
            elif artifact == "adapter-gen-1":
                # Gen-1 fails significance vs base (same score) -> promoted ONLY via override.
                score = 0.0
            else:
                # Gen-2 beats uncertified Gen-1 on confirmation slice!
                score = 1.0
            return ConfirmationEvalOutput(
                per_task_scores={tid: score for tid in task_ids},
                canary_score=0.95,
                format_validity_rate=1.0,
                mean_output_tokens=100.0,
            )

    out_dir = tmp_path / "override_cert_run"
    # Gen-1 with strict_gate=False (override).
    cfg1 = ForgeConfig(
        base_model="base-model",
        output_dir=str(out_dir),
        max_generations=1,
        confirmation_slice_size=12,
        strict_gate=False,
        override_reason="manual override gen-1",
        train_ids=("tr-0",),
        confirmation_pool_ids=conf_ids,
        test_ids=test_ids,
        family_map=fmap,
        evaluate_final_test=False,
    )
    res1 = run_forge(cfg1, runner=_OverrideThenLoseRunner(fmap))
    assert res1.generations[0].decision == "unverified_override"
    assert res1.generations[0].certified is False

    # Resume for Gen-2 with strict_gate=True and final test evaluation!
    cfg2 = cfg1.model_copy(
        update={
            "max_generations": 2,
            "strict_gate": True,
            "override_reason": "",
            "resume": True,
            "evaluate_final_test": True,
        }
    )
    res2 = run_forge(cfg2, runner=_OverrideThenLoseRunner(fmap))
    g2 = res2.generations[0]
    assert g2.promoted is True
    # Champion before Gen-2 was uncertified -> Gen-2 MUST NOT be certified!
    assert g2.certified is False

    # Final held-out test lost (candidate < base) -> promoted=False & overall_promoted=False!
    assert res2.final_test_verdict is not None
    assert res2.final_test_verdict.promoted is False
    assert res2.final_test_verdict.certified is False
    assert res2.overall_promoted is False

    # `forge status` prints overrides, certified, final_test, and exits non-zero!
    status = load_forge_status(out_dir)
    assert status["overrides"] == 1
    assert status["certified"] is False
    assert status["final_test"] == "failed"
    assert status["final_test_failed"] is True

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    add_forge_subparser(sub)
    ns = parser.parse_args(["forge", "status", "--output-dir", str(out_dir)])
    rc = run_forge_cli(ns)
    out_text = capsys.readouterr().out
    assert rc != 0
    assert "overrides=1" in out_text
    assert "certified=False" in out_text
    assert "final_test=failed" in out_text


def test_forge_missing_gate_measurements_fail_closed(tmp_path: Path) -> None:
    """Missing canary, missing format validity, insufficient/not_significant proxy, and non-inferiority n<8 fail closed."""
    task_ids = tuple(f"c-{i}" for i in range(12))
    base_cfg = ForgeConfig(
        base_model="base-model",
        output_dir=str(tmp_path / "fail_closed"),
        min_canary_score=0.90,
        min_format_validity=0.95,
        require_proxy_fidelity=True,
        confirmation_pool_ids=task_ids,
    )
    champ = ConfirmationEvalOutput(
        per_task_scores={tid: 0.0 for tid in task_ids},
        canary_score=0.95,
        format_validity_rate=1.0,
    )
    # 1. Missing canary_score, missing format_validity_rate (default None), missing proxy -> ALL fail!
    cand_missing = ConfirmationEvalOutput(per_task_scores={tid: 1.0 for tid in task_ids})
    verdict_missing = evaluate_promotion_gate(
        task_ids=task_ids,
        champion_eval=champ,
        candidate_eval=cand_missing,
        config=base_cfg,
        effective_alpha=0.05,
    )
    assert verdict_missing.promoted is False
    joined = " | ".join(verdict_missing.failed_gates)
    assert "canary_score_missing" in joined
    assert "format_validity_missing" in joined
    assert "proxy_fidelity_missing" in joined

    # 2. Proxy fidelity `"insufficient_states"` (only 4 states) -> FAIL!
    cand_insuff = ConfirmationEvalOutput(
        per_task_scores={tid: 1.0 for tid in task_ids},
        canary_score=0.95,
        format_validity_rate=1.0,
        proxy_scores=(0.1, 0.3, 0.5, 0.7),
        true_rerun_scores=((0.1, 0.101), (0.3, 0.301), (0.5, 0.501), (0.7, 0.701)),
    )
    v_insuff = evaluate_promotion_gate(
        task_ids=task_ids,
        champion_eval=champ,
        candidate_eval=cand_insuff,
        config=base_cfg,
        effective_alpha=0.05,
    )
    assert v_insuff.promoted is False
    assert any("proxy_fidelity_insufficient_states" in g for g in v_insuff.failed_gates)

    # 3. Proxy fidelity `"not_significant"` (tau >= 0.5, p >= alpha on 6 states) -> FAIL!
    # 6 states where proxy swaps 2 adjacent pairs -> tau = 11/15 - 4/15 = 7/15? Use 1 swap on 6 states -> tau = 13/15, p < 0.05;
    # Use 6 states with 3 discordant pairs (12 concordant, 3 discordant -> tau = 9/15 = 0.6, exact p = 0.068055 > 0.05!).
    cand_notsig = ConfirmationEvalOutput(
        per_task_scores={tid: 1.0 for tid in task_ids},
        canary_score=0.95,
        format_validity_rate=1.0,
        proxy_scores=(0.2, 0.1, 0.5, 0.3, 0.4, 0.6),
        true_rerun_scores=(
            (0.10, 0.101),
            (0.25, 0.251),
            (0.40, 0.401),
            (0.55, 0.551),
            (0.70, 0.701),
            (0.85, 0.851),
        ),
    )
    v_notsig = evaluate_promotion_gate(
        task_ids=task_ids,
        champion_eval=champ,
        candidate_eval=cand_notsig,
        config=base_cfg,
        effective_alpha=0.05,
    )
    assert v_notsig.proxy_fidelity is not None
    assert v_notsig.proxy_fidelity.status == "not_significant"
    assert v_notsig.promoted is False
    assert any("proxy_fidelity_not_significant" in g for g in v_notsig.failed_gates)

    # 4. Non-inferiority requires n >= 8 (both binary and continuous).
    small_ids = tuple(f"s-{i}" for i in range(6))
    for otype in ("binary", "continuous"):
        ni_cfg = ForgeConfig(
            base_model="base-model",
            output_dir=str(tmp_path / f"ni_{otype}"),
            outcome_type=otype,  # type: ignore[arg-type]
            non_inferiority_margin=0.05,
            confirmation_pool_ids=small_ids,
        )
        v_ni = evaluate_promotion_gate(
            task_ids=small_ids,
            champion_eval=ConfirmationEvalOutput(
                per_task_scores={tid: 1.0 for tid in small_ids}, format_validity_rate=1.0
            ),
            candidate_eval=ConfirmationEvalOutput(
                per_task_scores={tid: 1.0 for tid in small_ids}, format_validity_rate=1.0
            ),
            config=ni_cfg,
            effective_alpha=0.05,
        )
        assert v_ni.promoted is False
        assert any("non_inferiority_insufficient_n" in g for g in v_ni.failed_gates)


def test_forge_binary_higher_is_better_false(tmp_path: Path) -> None:
    """`higher_is_better=False` inverts binary outcomes cleanly before McNemar & failure tracking."""
    task_ids = tuple(f"err-{i}" for i in range(12))
    cfg = ForgeConfig(
        base_model="base-model",
        output_dir=str(tmp_path / "lower_better"),
        outcome_type="binary",
        higher_is_better=False,
        confirmation_pool_ids=task_ids,
    )
    # Champion has 100% violation rate (1.0); candidate reduces violation rate to 2/12 (only err-0, err-1 still 1.0).
    champ = ConfirmationEvalOutput(
        per_task_scores={tid: 1.0 for tid in task_ids},
        format_validity_rate=1.0,
    )
    cand = ConfirmationEvalOutput(
        per_task_scores={tid: (1.0 if i < 2 else 0.0) for i, tid in enumerate(task_ids)},
        format_validity_rate=1.0,
    )
    verdict = evaluate_promotion_gate(
        task_ids=task_ids,
        champion_eval=champ,
        candidate_eval=cand,
        config=cfg,
        effective_alpha=0.05,
    )
    assert verdict.promoted is True
    assert verdict.certified is True
    assert verdict.delta > 0.8
    assert verdict.stats_block["gains"] == 10
    assert verdict.stats_block["losses"] == 0
    assert verdict.failed_task_ids == ("err-0", "err-1")


def test_forge_confirmation_ids_never_leak_into_trainer_or_sim(tmp_path: Path) -> None:
    """Filter confirmation_pool & test IDs out of ALL trainer/SIM channels in every gate mode."""
    train_ids = tuple(f"train-{i}" for i in range(6))
    conf_ids = tuple(f"conf-{i}" for i in range(24))
    test_ids = tuple(f"test-{i}" for i in range(6))
    fmap = {tid: ("fam_a" if idx % 2 == 0 else "fam_b") for idx, tid in enumerate(train_ids + conf_ids + test_ids)}
    forbidden = set(conf_ids) | set(test_ids)

    class _AlwaysRejectRunner(_DeterministicForgeRunner):
        def evaluate_confirmation(
            self,
            artifact: str,
            task_ids: Sequence[str],
            *,
            generation: int,
            is_champion: bool,
        ) -> ConfirmationEvalOutput:
            # Base solves 4/12 tasks (headroom=8 >= min_n for disjoint/bonferroni/alpha_spending),
            # while candidate solves 0/12 so every generation is rejected and feeds SIM memory.
            scores = {
                tid: (1.0 if (artifact == "base-model" and idx < 4) else 0.0)
                for idx, tid in enumerate(task_ids)
            }
            return ConfirmationEvalOutput(
                per_task_scores=scores,
                canary_score=0.95,
                format_validity_rate=1.0,
                mean_output_tokens=100.0,
            )

    for gate_mode in ("disjoint_slices", "bonferroni", "alpha_spending"):
        runner = _AlwaysRejectRunner(fmap)
        cfg = ForgeConfig(
            base_model="base-model",
            output_dir=str(tmp_path / f"noleak_{gate_mode}"),
            max_generations=2,
            gate_mode=gate_mode,  # type: ignore[arg-type]
            confirmation_slice_size=12,
            train_ids=train_ids,
            confirmation_pool_ids=conf_ids,
            test_ids=test_ids,
            family_map=fmap,
            evaluate_final_test=False,
        )
        run_forge(cfg, runner=runner)
        assert len(runner.train_requests) == 2
        req_g2 = runner.train_requests[1]
        assert set(req_g2.targeted_curriculum_ids).isdisjoint(forbidden)
        assert set(req_g2.targeted_curriculum_ids).issubset(set(train_ids))
        assert len(req_g2.sim_memory) == 1
        assert set(req_g2.sim_memory[0].failed_task_ids).isdisjoint(forbidden)
        assert req_g2.sim_memory[0].failed_task_count == 12
        assert sum(req_g2.sim_memory[0].failed_family_counts.values()) == 12


def test_forge_refuses_non_empty_output_dir_without_resume(tmp_path: Path) -> None:
    """Refuse launching a fresh campaign (`resume=False`) into a dir with `forge_state.json` or `decision.tsv`."""
    conf_ids = tuple(f"c-{i}" for i in range(12))
    fmap = {tid: "core" for tid in conf_ids}

    for marker_name in ("forge_state.json", "decision.tsv"):
        out_dir = tmp_path / f"nonempty_{marker_name}"
        out_dir.mkdir()
        (out_dir / marker_name).write_text("{}\n", encoding="utf-8")
        cfg = ForgeConfig(
            base_model="base-model",
            output_dir=str(out_dir),
            max_generations=1,
            confirmation_slice_size=12,
            train_ids=("tr-0",),
            confirmation_pool_ids=conf_ids,
            test_ids=(),
            family_map=fmap,
            resume=False,
            evaluate_final_test=False,
        )
        with pytest.raises(ActuatorRefusal, match="non-empty output_dir"):
            run_forge(cfg, runner=_DeterministicForgeRunner(fmap))


def test_forge_pre_training_evaluator_check_missing_adapter_recipes_and_cli_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Forge refuses missing evaluator BEFORE training, refuses missing adapter_config.json, recipes declare evaluators, and `forge run` exits 2 on final-test loss."""
    train_ds = tmp_path / "train.jsonl"
    train_ds.write_text('{"prompt": "hi", "completion": "ok"}\n', encoding="utf-8")

    # 1. Pre-training evaluator refusal: 0 subprocess calls when neither eval_command nor eval_env is set!
    calls: list[list[str]] = []

    def _fail_if_called(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("actuator.harness.forge.subprocess.run", _fail_if_called)
    no_eval_runner = SubprocessForgeRunner(train_dataset=train_ds)
    req = GenerationTrainRequest(
        generation=1,
        base_model="Qwen/Qwen3-0.6B",
        champion_artifact="Qwen/Qwen3-0.6B",
        training_mode="sdft",
        train_task_ids=("t1",),
        targeted_curriculum_ids=(),
        replay_mix=None,
        sim_memory=(),
        lora_targets="shared-backbone",
        init_adapter_path=None,
        stage_plan={
            "mode": "sdft",
            "stages": [
                {
                    "stage": "sdft",
                    "base_model": "Qwen/Qwen3-0.6B",
                    "init_adapter_path": None,
                    "lora_targets": "shared-backbone",
                    "out_dir": str(tmp_path / "no_eval_stage"),
                }
            ],
        },
        out_dir=tmp_path / "no_eval_gen",
    )
    with pytest.raises(ActuatorRefusal, match="requires eval_command .* or eval_env"):
        no_eval_runner.propose_and_train(req)
    assert calls == [], "Training subprocess MUST NOT be invoked when no evaluator is configured!"

    # 2. Fail loudly if training stage finishes without writing adapter_config.json!
    has_eval_runner = SubprocessForgeRunner(train_dataset=train_ds, eval_env="env:kernel-bench")
    with pytest.raises(ActuatorRefusal, match="without writing adapter_config.json"):
        has_eval_runner.propose_and_train(req)
    assert len(calls) == 1

    monkeypatch.undo()

    # 3. All 3 RSI catalog recipes declare a valid evaluator (`eval_env` or `eval_command`).
    for name in ("selfforge-kernel-rsi.yaml", "pr-feedback-rsi.yaml", "harness-weight-forge.yaml"):
        parsed = yaml.safe_load((REPO_ROOT / "recipes" / "catalog" / "rsi" / name).read_text(encoding="utf-8"))
        run_forge_steps = [
            st for st in parsed["steps"]
            if st.get("kind") == "forge" and str((st.get("config") or {}).get("action") or "run") != "mine"
        ]
        assert len(run_forge_steps) >= 1
        for st in run_forge_steps:
            st_cfg = st["config"]
            assert st_cfg.get("eval_env") or st_cfg.get("eval_command"), f"{name} forge step lacks evaluator!"
            if name == "selfforge-kernel-rsi.yaml":
                assert st_cfg["eval_env"] == "env:kernel-bench"

    # 4. `actuator forge run` prints overrides/certified/final_test and exits 2 when final test loses!
    conf_ids = [f"c-{i}" for i in range(12)]
    test_ids = [f"t-{i}" for i in range(12)]
    eval_script = tmp_path / "eval_lose_final.py"
    eval_script.write_text(
        "import json, sys\n"
        "req = json.loads(sys.stdin.read())\n"
        "tids = req['task_ids']\n"
        "is_test = all(t.startswith('t-') for t in tids)\n"
        "if is_test:\n"
        "    score = 1.0 if req['is_champion'] else 0.0\n"
        "else:\n"
        "    score = 0.0 if req['is_champion'] else 1.0\n"
        "print(json.dumps({\n"
        "    'per_task_scores': {t: score for t in tids},\n"
        "    'format_validity_rate': 1.0,\n"
        "    'canary_score': 0.95,\n"
        "}))\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "forge_cli_lose.json"
    out_dir = tmp_path / "forge_cli_lose_out"
    cfg_path.write_text(
        json.dumps(
            {
                "base_model": "base-model",
                "output_dir": str(out_dir),
                "max_generations": 1,
                "training_mode": "sdft",
                "confirmation_slice_size": 12,
                "train_ids": ["tr-0"],
                "confirmation_pool_ids": conf_ids,
                "test_ids": test_ids,
                "family_map": {tid: "core" for tid in conf_ids + test_ids},
                "evaluate_final_test": True,
                "eval_command": [sys.executable, str(eval_script)],
            }
        ),
        encoding="utf-8",
    )

    real_subproc_run = subprocess.run

    def _train_fake_eval_real(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if len(cmd) >= 4 and cmd[1:4] == ["-m", "actuator.cli", "run"]:
            s_out = Path(cmd[cmd.index("--out") + 1])
            ad = s_out / "export-adapter"
            ad.mkdir(parents=True, exist_ok=True)
            (ad / "adapter_config.json").write_text('{"peft_type": "LORA"}\n', encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        return real_subproc_run(cmd, **kwargs)

    monkeypatch.setattr("actuator.harness.forge.subprocess.run", _train_fake_eval_real)

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    add_forge_subparser(sub)
    ns = parser.parse_args(
        ["forge", "run", "--config", str(cfg_path), "--train-dataset", str(train_ds)]
    )
    rc = run_forge_cli(ns)
    out_text = capsys.readouterr().out
    assert rc == 2, f"Expected exit 2 on final-test loss, got {rc}; output={out_text}"
    assert "overrides=0" in out_text
    assert "certified=False" in out_text
    assert "final_test=failed" in out_text


def test_pr_miner_quoted_key_and_camelcase_secrets_masked_and_residual_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Quoted JSON/dict keys and camelCase secrets are scrubbed, and surviving secrets cause row drop."""
    secrets_map = {
        '"db_password": "SuperSecretJsonPass1"': "SuperSecretJsonPass1",
        '"api' + 'Key": "Camel' + 'SecretKey9988"': "Camel" + "SecretKey9988",
        '{"password": "BraceSecretValue2"}': "BraceSecretValue2",
        'conf["api_key"] = "BracketSecretKey3"': "BracketSecretKey3",
        'conf[\'privateKey\'] = \'PrivKey6677\'': "PrivKey6677",
        '"clientSecret": "ClientSec4455"': "ClientSec4455",
        '"accessToken": "AccessTok3322"': "AccessTok3322",
        '"authToken": "AuthTok8899"': "AuthTok8899",
        '"bearerToken": "BearTok0011"': "BearTok0011",
        '"secretKey": "SecKey7744"': "SecKey7744",
    }
    blob = "\n".join(secrets_map.keys()) + '\n"max_tokens": 131072\n'
    sft_out, _, report, _ = _stamp_and_scrub_rows(
        [
            {
                "prompt": [{"role": "user", "content": blob}],
                "completion": [{"role": "assistant", "content": "cleaned"}],
            }
        ],
        [],
    )
    assert len(sft_out) == 1
    serialized = json.dumps(sft_out[0])
    for raw_secret in secrets_map.values():
        assert raw_secret not in serialized, f"Quoted/camelCase secret leaked: {raw_secret}"
    # Benign numeric JSON field must NOT be mangled!
    assert "131072" in serialized
    assert report["residual_secret_rows_dropped"] == 0

    # Residual check drops any row where a quoted/camelCase secret survives scrubbing!
    def _leaky_scrub(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        return (
            [{"prompt": [{"role": "user", "content": '{"apiKey": "LeakedCamel9999"}'}]}],
            {"scrubbed": True, "total_findings": 0, "counts": {}},
        )

    monkeypatch.setattr("actuator.harness.pr_miner.scrub_dataset_pii", _leaky_scrub)
    sft_drop, _, drop_rep, _ = _stamp_and_scrub_rows(
        [{"prompt": [{"role": "user", "content": "clean"}], "completion": [{"role": "assistant", "content": "ok"}]}],
        [],
    )
    assert len(sft_drop) == 0
    assert drop_rep["residual_secret_rows_dropped"] == 1


def test_pr_miner_edit_then_test_recovery_and_identical_tool_call_dpo_rejection() -> None:
    """Edit-then-test sessions mine the full edit->verify trajectory and reject identical-tool-call DPO pairs."""
    # 1. Realistic multi-step edit-then-test recovery trace:
    #    buggy edit -> pytest fail -> fixed edit -> tool ok -> "Re-running tests." + pytest pass.
    edit_then_test = CapturedTrace(
        trace_id="edit-then-test-1",
        source_format="proxy_jsonl",
        harness="pi",
        model="Qwen/Qwen3-4B",
        task_id="bugfix_add",
        passed=True,
        weight_eligible=True,
        turns=(
            TraceTurn(role="user", content="Fix add(a, b) in calc.py so pytest passes."),
            TraceTurn(
                role="assistant",
                content="Updating calc.py with initial implementation.",
                tool_calls=(
                    ToolCallRecord(
                        name="edit_file",
                        arguments={"path": "calc.py", "replacement": "def add(a, b): return a - b"},
                    ),
                ),
            ),
            TraceTurn(role="tool", tool_name="edit_file", content="Edited calc.py", exit_code=0),
            TraceTurn(
                role="assistant",
                content="Running tests.",
                tool_calls=(ToolCallRecord(name="bash", arguments={"command": "pytest -q"}),),
            ),
            TraceTurn(
                role="tool",
                tool_name="bash",
                content="FAILED test_calc.py::test_add - AssertionError: assert -1 == 5",
                exit_code=1,
                is_error=True,
            ),
            TraceTurn(
                role="assistant",
                content="Fixing sign bug in calc.py.",
                tool_calls=(
                    ToolCallRecord(
                        name="edit_file",
                        arguments={"path": "calc.py", "replacement": "def add(a, b): return a + b"},
                    ),
                ),
            ),
            TraceTurn(role="tool", tool_name="edit_file", content="Edited calc.py", exit_code=0),
            TraceTurn(
                role="assistant",
                content="Re-running tests.",
                tool_calls=(ToolCallRecord(name="bash", arguments={"command": "pytest -q"}),),
            ),
            TraceTurn(role="tool", tool_name="bash", content="1 passed in 0.03s", exit_code=0),
        ),
    )

    res = mine_session_traces([edit_then_test])
    assert len(res.sft_rows) == 1
    sft_comp = res.sft_rows[0]["completion"]
    # Must include the actual edit turn through the passing pytest turn (NOT just "Re-running tests.")!
    assert len(sft_comp) == 3
    comp_json = json.dumps(sft_comp)
    assert "return a + b" in comp_json
    assert "edit_file" in comp_json
    assert "Re-running tests." in comp_json

    assert len(res.dpo_rows) == 1
    chosen_json = json.dumps(res.dpo_rows[0]["chosen"])
    rejected_json = json.dumps(res.dpo_rows[0]["rejected"])
    assert "return a + b" in chosen_json
    assert "return a - b" in rejected_json

    # 2. Flaky retry with NO edit and two identical `pytest -q` tool calls MUST NOT emit a DPO pair!
    flaky_retry = CapturedTrace(
        trace_id="flaky-retry-1",
        source_format="proxy_jsonl",
        harness="pi",
        model="Qwen/Qwen3-4B",
        task_id="flaky_test",
        passed=True,
        weight_eligible=True,
        turns=(
            TraceTurn(role="user", content="Run the test suite."),
            TraceTurn(
                role="assistant",
                content="Running tests.",
                tool_calls=(ToolCallRecord(name="bash", arguments={"command": "pytest -q"}),),
            ),
            TraceTurn(role="tool", tool_name="bash", content="FAILED test_net.py - TimeoutError", exit_code=1, is_error=True),
            TraceTurn(
                role="assistant",
                content="Re-running tests.",
                tool_calls=(ToolCallRecord(name="bash", arguments={"command": "pytest -q"}),),
            ),
            TraceTurn(role="tool", tool_name="bash", content="1 passed in 0.10s", exit_code=0),
        ),
    )
    flaky_res = mine_session_traces([flaky_retry])
    assert len(flaky_res.dpo_rows) == 0, f"Identical pytest DPO pair should be rejected, got {flaky_res.dpo_rows}"


def test_forge_champion_first_eval_missing_script_refusal_builtin_envs_and_recipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing eval script fails BEFORE training; champion is scored BEFORE training;
    all 3 shipped RSI recipes use real built-in evaluators; env:python-exec & adapter bridge work."""
    from actuator.harness.forge import generate_kernel_candidates_from_model
    from actuator.probes.envs import BUILTIN_ENV_NAMES
    from actuator.probes.envs.kernel_bench import build_kernel_bench_catalog, reference_python_source
    from actuator.probes.envs.python_exec import PythonExecEnvironment

    train_ds = tmp_path / "train.jsonl"
    train_ds.write_text('{"prompt": "hi", "completion": "ok"}\n', encoding="utf-8")

    # 1. Missing eval_command script fails at t=0 with 0 subprocess calls.
    calls: list[list[str]] = []
    monkeypatch.setattr(
        "actuator.harness.forge.subprocess.run",
        lambda cmd, **_kw: (calls.append(list(cmd)), subprocess.CompletedProcess(cmd, 0, "", ""))[1],
    )
    bad_cfg = ForgeConfig(
        base_model="Qwen/Qwen3-0.6B",
        output_dir=str(tmp_path / "missing_script_out"),
        max_generations=1,
        training_mode="sdft",
        confirmation_slice_size=4,
        train_ids=("tr-0",),
        confirmation_pool_ids=("c-0", "c-1", "c-2", "c-3"),
        eval_command=("python3", str(tmp_path / "nonexistent_eval_script.py")),
    )
    with pytest.raises(ActuatorRefusal, match="missing script"):
        run_forge(
            bad_cfg,
            runner=SubprocessForgeRunner(
                train_dataset=train_ds,
                eval_command=bad_cfg.eval_command,
            ),
        )
    assert calls == [], "No training subprocess may run when eval script does not exist!"
    monkeypatch.undo()

    # 2. run_forge evaluates champion BEFORE training; broken champion fails with 0 train calls!
    events: list[str] = []

    class _OrderTrackingRunner:
        def __init__(self, *, fail_champion: bool = False) -> None:
            self.fail_champion = fail_champion
            self.train_calls = 0

        def propose_and_train(self, request: GenerationTrainRequest) -> GenerationTrainOutput:
            events.append("train")
            self.train_calls += 1
            return GenerationTrainOutput(candidate_artifact="cand-gen-1")

        def evaluate_confirmation(
            self,
            artifact: str,
            task_ids: Sequence[str],
            *,
            generation: int,
            is_champion: bool,
        ) -> ConfirmationEvalOutput:
            events.append("eval_champion" if is_champion else "eval_candidate")
            if is_champion and self.fail_champion:
                raise ActuatorRefusal("broken champion evaluator at t=0")
            val = 0.0 if is_champion else 1.0
            return ConfirmationEvalOutput(
                per_task_scores={tid: val for tid in task_ids},
                format_validity_rate=1.0,
                canary_score=0.95,
            )

    fail_runner = _OrderTrackingRunner(fail_champion=True)
    fail_cfg = ForgeConfig(
        base_model="base-model",
        output_dir=str(tmp_path / "champ_fail_out"),
        max_generations=1,
        training_mode="sdft",
        confirmation_slice_size=6,
        train_ids=("tr-0",),
        confirmation_pool_ids=tuple(f"c-{i}" for i in range(6)),
    )
    with pytest.raises(ActuatorRefusal, match="broken champion"):
        run_forge(fail_cfg, runner=fail_runner)
    assert fail_runner.train_calls == 0
    assert events == ["eval_champion"]

    events.clear()
    ok_runner = _OrderTrackingRunner(fail_champion=False)
    ok_cfg = ForgeConfig(
        base_model="base-model",
        output_dir=str(tmp_path / "champ_order_out"),
        max_generations=1,
        training_mode="sdft",
        confirmation_slice_size=12,
        train_ids=("tr-0",),
        confirmation_pool_ids=tuple(f"c-{i}" for i in range(12)),
    )
    run_forge(ok_cfg, runner=ok_runner)
    assert events == ["eval_champion", "train", "eval_candidate"]

    # 3. All 3 shipped RSI recipes reference ONLY real built-in env:* evaluators (no missing scripts!)
    #    and selfforge-kernel-rsi.yaml declares train_dataset + dpo_dataset cleanly.
    for name in ("selfforge-kernel-rsi.yaml", "pr-feedback-rsi.yaml", "harness-weight-forge.yaml"):
        parsed = yaml.safe_load((REPO_ROOT / "recipes" / "catalog" / "rsi" / name).read_text(encoding="utf-8"))
        forge_steps = [
            st for st in parsed["steps"]
            if st.get("kind") == "forge" and str((st.get("config") or {}).get("action") or "run") != "mine"
        ]
        assert len(forge_steps) == 1
        st_cfg = forge_steps[0]["config"]
        assert "eval_command" not in st_cfg, f"{name} should use built-in eval_env, not eval_command"
        ev = str(st_cfg.get("eval_env") or "")
        assert ev.startswith("env:"), f"{name} eval_env must be a built-in env:*, got {ev!r}"
        assert ev.removeprefix("env:") in BUILTIN_ENV_NAMES, f"{name} references unknown env {ev!r}"
        if name == "selfforge-kernel-rsi.yaml":
            assert st_cfg.get("train_dataset") and st_cfg.get("dpo_dataset")

    # 4. Built-in env:python-exec evaluator grades real Python solutions via SubprocessForgeRunner!
    py_env = PythonExecEnvironment()
    py_task = py_env.tasks()[0]
    assert py_task.task_id == "py_01"
    py_solution = (
        "```python\n"
        "def is_palindrome(text: str) -> bool:\n"
        "    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n"
        "    return cleaned == cleaned[::-1]\n"
        "```\n"
    )
    py_cand_dir = tmp_path / "py_exec_cands"
    py_cand_dir.mkdir()
    (py_cand_dir / f"{py_task.task_id}.txt").write_text(py_solution, encoding="utf-8")
    py_runner = SubprocessForgeRunner(eval_env="env:python-exec", outcome_type="binary")
    py_eval = py_runner.evaluate_confirmation(str(py_cand_dir), [py_task.task_id], generation=1, is_champion=False)
    assert py_eval.per_task_scores[py_task.task_id] == 1.0
    assert py_eval.format_validity_rate == 1.0

    # 4b. pipeline.py wires train_dataset / dpo_dataset from selfforge-kernel-rsi.yaml into SubprocessForgeRunner!
    import actuator.harness.forge as forge_mod
    from actuator.recipes.pipeline import run_pipeline_recipe

    captured_runners: list[SubprocessForgeRunner] = []

    def _capture_forge(_cfg: Any, *, runner: Any) -> Any:
        captured_runners.append(runner)
        return type(
            "_FakeRes",
            (),
            {
                "overall_promoted": False,
                "stopped_reason": "test_capture",
                "lineage": type("_L", (), {"current_champion": "Qwen/Qwen3-4B"})(),
                "to_dict": lambda self: {"overall_promoted": False},
            },
        )()

    from actuator.recipes.hardware import Machine

    cuda_mach = Machine(
        kind="cuda",
        gpu_memory_gib=(24.0,),
        gpu_ids=("0",),
        card_memory_gib=(24.0,),
        card_compute_cap=((8, 9),),
    )
    monkeypatch.setattr(forge_mod, "run_forge", _capture_forge)
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: cuda_mach)
    sf_pipe = load_recipe_or_pipeline(REPO_ROOT / "recipes" / "catalog" / "rsi" / "selfforge-kernel-rsi.yaml")
    run_pipeline_recipe(sf_pipe, out_dir=tmp_path / "sf_pipe_out", overwrite=True)
    assert len(captured_runners) == 1
    assert captured_runners[0].train_dataset == "example:tiny-kernel-sft"
    assert captured_runners[0].dpo_dataset == "example:tiny-kernel-dpo"
    assert captured_runners[0].eval_env == "env:kernel-bench"
    monkeypatch.undo()

    # 5. Model-to-kernel generation bridge invokes generate_kernel_candidates_from_model for saved adapter dirs!
    adp_dir = tmp_path / "saved_adapter"
    adp_dir.mkdir()
    (adp_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": "Qwen/Qwen3-0.6B"}),
        encoding="utf-8",
    )
    kb_spec = build_kernel_bench_catalog(["rmsnorm"])[0]
    bridge_calls: list[tuple[str, list[str]]] = []

    def _fake_gen_kernels(artifact: str, task_specs: Sequence[Any], out_dir: Path, **_kw: Any) -> dict[str, Path]:
        bridge_calls.append((artifact, [t.task_id for t in task_specs]))
        out_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}
        for t in task_specs:
            p = out_dir / f"{t.task_id}.py"
            p.write_text(reference_python_source("rmsnorm"), encoding="utf-8")
            written[t.task_id] = p
        return written

    assert callable(generate_kernel_candidates_from_model)
    monkeypatch.setattr("actuator.harness.forge.generate_kernel_candidates_from_model", _fake_gen_kernels)
    kb_runner = SubprocessForgeRunner(eval_env="env:kernel-bench", outcome_type="binary")
    adp_eval = kb_runner.evaluate_confirmation(str(adp_dir), [kb_spec.task_id], generation=1, is_champion=False)
    assert bridge_calls == [(str(adp_dir), [kb_spec.task_id])]
    assert adp_eval.per_task_scores[kb_spec.task_id] == 1.0


def test_pr_miner_hyphenated_short_secrets_masked_and_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Quoted and unquoted hyphenated keys with <20-char secrets are masked and residual-dropped."""
    hyphen_secrets = {
        '"x-api-key": "short123"': "short123",
        "secret-key: abc12345": "abc12345",
        "api-key: key98765": "key98765",
        '"private-key": "priv1234"': "priv1234",
        '"access-token": "acc12345"': "acc12345",
        '"auth-token": "auth1234"': "auth1234",
        '"client-secret": "cli12345"': "cli12345",
        '"db-password": "dbp12345"': "dbp12345",
    }
    blob = "\n".join(hyphen_secrets.keys())
    sft_out, _, report, _ = _stamp_and_scrub_rows(
        [
            {
                "prompt": [{"role": "user", "content": blob}],
                "completion": [{"role": "assistant", "content": "ok"}],
            }
        ],
        [],
    )
    assert len(sft_out) == 1
    serialized = json.dumps(sft_out[0])
    for secret_val in hyphen_secrets.values():
        assert secret_val not in serialized, f"Hyphenated secret leaked: {secret_val}"
    assert report["residual_secret_rows_dropped"] == 0

    # Residual check drops rows if a hyphenated short secret survives scrubbing!
    for leaked_sample in ('{"x-api-key": "short123"}', "secret-key: abc12345"):
        monkeypatch.setattr(
            "actuator.harness.pr_miner.scrub_dataset_pii",
            lambda _rows, s=leaked_sample: (
                [{"prompt": [{"role": "user", "content": s}]}],
                {"scrubbed": True, "total_findings": 0, "counts": {}},
            ),
        )
        dropped_rows, _, drop_rep, _ = _stamp_and_scrub_rows(
            [{"prompt": [{"role": "user", "content": "clean"}], "completion": [{"role": "assistant", "content": "ok"}]}],
            [],
        )
        assert len(dropped_rows) == 0
        assert drop_rep["residual_secret_rows_dropped"] == 1


def test_rsi_catalog_recipes_auto_derive_splits_bundled_kernel_datasets_and_reach_champion_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All 3 shipped RSI recipes auto-derive valid splits from their built-in eval_env, bundle real
    passing/failing kernel SFT & DPO seed datasets, pass dry-run, and reach champion pre-eval cleanly."""
    from actuator.cli._main import main as cli_main
    from actuator.harness.forge import derive_splits_from_eval_env
    from actuator.probes.envs import load_environment
    from actuator.probes.envs.kernel_bench import KernelBenchEnvironment
    from actuator.recipes.hardware import Machine
    from actuator.recipes.pipeline import local_dataset_path

    # 1. Bundled tiny-kernel-sft & tiny-kernel-dpo datasets exist in both examples/ and actuator/examples/,
    #    resolve via example:*, and every chosen/SFT kernel passes env:kernel-bench while every rejected fails!
    for ds_name in ("tiny-kernel-sft", "tiny-kernel-dpo"):
        pkg_path = local_dataset_path(f"example:{ds_name}")
        assert pkg_path is not None and pkg_path.is_file()
        repo_path = REPO_ROOT / "examples" / f"{ds_name}.jsonl"
        assert repo_path.is_file()
        assert pkg_path.read_bytes() == repo_path.read_bytes()

    sft_rows = [
        json.loads(line)
        for line in (REPO_ROOT / "examples" / "tiny-kernel-sft.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dpo_rows = [
        json.loads(line)
        for line in (REPO_ROOT / "examples" / "tiny-kernel-dpo.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(sft_rows) == 6
    assert len(dpo_rows) == 6

    expected_ops = ["rmsnorm", "softmax", "gelu_tanh", "scale_add", "silu_mul", "layernorm"]
    kb_env = KernelBenchEnvironment(families=expected_ops, isolation="subprocess_local", backend="python_array")
    first_task_by_op: dict[str, Any] = {}
    for t in kb_env.tasks():
        first_task_by_op.setdefault(t.metadata["op_family"], t)

    for op_name, sft_row, dpo_row in zip(expected_ops, sft_rows, dpo_rows, strict=True):
        task = first_task_by_op[op_name]
        assert op_name in sft_row["prompt"]
        assert op_name in dpo_row["prompt"]
        g_sft = kb_env.grade(sft_row["completion"], task, quick=False)
        assert g_sft.parity_passed is True, f"tiny-kernel-sft {op_name} failed parity: {g_sft.error_class}"
        g_chosen = kb_env.grade(dpo_row["chosen"], task, quick=False)
        assert g_chosen.parity_passed is True, f"tiny-kernel-dpo chosen {op_name} failed parity: {g_chosen.error_class}"
        g_rej = kb_env.grade(dpo_row["rejected"], task, quick=False)
        assert g_rej.parity_passed is False, f"tiny-kernel-dpo rejected {op_name} unexpectedly passed!"

    # 2. derive_splits_from_eval_env produces disjoint, family-stratified, budget-fitting splits.
    kb_splits = derive_splits_from_eval_env("env:kernel-bench", max_generations=3, requested_slice_size=20)
    assert len(kb_splits["train_ids"]) == 15
    assert len(kb_splits["confirmation_pool_ids"]) == 30
    assert len(kb_splits["test_ids"]) == 15
    assert kb_splits["confirmation_slice_size"] == 10
    assert 3 * kb_splits["confirmation_slice_size"] <= len(kb_splits["confirmation_pool_ids"])
    assert set(kb_splits["train_ids"]).isdisjoint(kb_splits["confirmation_pool_ids"])
    assert set(kb_splits["train_ids"]).isdisjoint(kb_splits["test_ids"])
    assert set(kb_splits["confirmation_pool_ids"]).isdisjoint(kb_splits["test_ids"])

    py_splits = derive_splits_from_eval_env("env:python-exec", max_generations=2, requested_slice_size=20)
    assert len(py_splits["train_ids"]) == 1
    assert len(py_splits["confirmation_pool_ids"]) == 10
    assert len(py_splits["test_ids"]) == 5
    assert py_splits["confirmation_slice_size"] == 5
    assert py_splits["max_generations"] == 2
    assert 2 * py_splits["confirmation_slice_size"] <= len(py_splits["confirmation_pool_ids"])
    assert set(py_splits["train_ids"]).isdisjoint(py_splits["confirmation_pool_ids"])
    assert set(py_splits["confirmation_pool_ids"]).isdisjoint(py_splits["test_ids"])

    sci_splits = derive_splits_from_eval_env("env:sci-code", max_generations=2, requested_slice_size=8)
    assert len(sci_splits["train_ids"]) == 8
    assert len(sci_splits["confirmation_pool_ids"]) == 16
    assert len(sci_splits["test_ids"]) == 8
    assert sci_splits["confirmation_slice_size"] == 8
    assert sci_splits["max_generations"] == 2
    assert set(sci_splits["train_ids"]).isdisjoint(sci_splits["confirmation_pool_ids"])
    assert set(sci_splits["confirmation_pool_ids"]).isdisjoint(sci_splits["test_ids"])

    # 3. All 3 shipped RSI recipes pass `actuator run --dry-run` (under CUDA/Linux hardware mock on Mac)
    #    AND reach champion pre-evaluation cleanly with valid evaluator-matched task IDs (zero missing-split
    #    or unknown-task_id errors!).
    cuda_mach = Machine(
        kind="cuda",
        gpu_memory_gib=(24.0,),
        gpu_ids=("0",),
        card_memory_gib=(24.0,),
        card_compute_cap=((8, 9),),
    )
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: cuda_mach)
    monkeypatch.setattr("actuator.harness.contracts.container_runs_refusal", lambda: None)
    monkeypatch.setattr("actuator.harness.contracts.container_runtime_refusal", lambda: None)

    class _SentinelChampionError(RuntimeError):
        pass

    def _make_intercept_eval(
        recipe_name: str,
        allowed_ids: set[str],
        recorded: list[tuple[str, tuple[str, ...]]],
    ) -> Any:
        def _intercept_eval(
            self: SubprocessForgeRunner,
            artifact: str,
            task_ids: Sequence[str],
            *,
            generation: int,
            is_champion: bool,
        ) -> ConfirmationEvalOutput:
            assert is_champion is True
            assert generation == 1
            assert len(task_ids) > 0
            assert set(task_ids).issubset(allowed_ids), (
                f"{recipe_name}: unknown task IDs {set(task_ids) - allowed_ids}"
            )
            recorded.append((artifact, tuple(task_ids)))
            raise _SentinelChampionError("reached_champion_eval_cleanly")

        return _intercept_eval

    for name in ("selfforge-kernel-rsi.yaml", "pr-feedback-rsi.yaml", "harness-weight-forge.yaml"):
        recipe_path = REPO_ROOT / "recipes" / "catalog" / "rsi" / name
        rc = cli_main(["run", str(recipe_path), "--dry-run"])
        assert rc == 0, f"{name} failed `actuator run --dry-run` with rc={rc}"

        loaded = load_recipe_or_pipeline(recipe_path)
        forge_step = next(
            st for st in loaded.steps
            if st.kind == "forge" and str(st.config.get("action") or "run") != "mine"
        )
        ev = str(forge_step.config["eval_env"])
        valid_env_ids = {t.task_id for t in load_environment(ev).tasks()}

        champ_calls: list[tuple[str, tuple[str, ...]]] = []
        monkeypatch.setattr(
            SubprocessForgeRunner,
            "evaluate_confirmation",
            _make_intercept_eval(name, valid_env_ids, champ_calls),
        )
        cfg_dict = {k: v for k, v in forge_step.config.items() if k in ForgeConfig.model_fields}
        cfg_dict["base_model"] = str(loaded.model)
        cfg_dict["output_dir"] = str(tmp_path / f"reach_{name.removesuffix('.yaml')}")
        cfg = ForgeConfig.from_dict(cfg_dict)
        runner = SubprocessForgeRunner(
            train_dataset=forge_step.config.get("train_dataset"),
            dpo_dataset=forge_step.config.get("dpo_dataset"),
            eval_env=ev,
            outcome_type=cfg.outcome_type,
        )
        with pytest.raises(_SentinelChampionError, match="reached_champion_eval_cleanly"):
            run_forge(cfg, runner=runner)
        assert len(champ_calls) == 1, f"{name} did not reach champion evaluation!"


def test_forge_statistical_power_enable_thinking_grpo_leakage_mined_wire_and_status_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-training power check, 0/5 -> 5/5 promotion, pr-feedback-rsi mined wire,
    enable_thinking + base_recipe_overrides + GRPO task_ids leakage guard, and forge status discovery."""
    from types import SimpleNamespace

    from actuator.harness.forge import (
        ConfirmationEvalOutput,
        ForgeConfig,
        GenerationTrainOutput,
        GenerationTrainRequest,
        SubprocessForgeRunner,
        _build_stage_plan,
        generate_kernel_candidates_from_model,
        load_forge_status,
        run_forge,
    )
    from actuator.recipes.pipeline import load_recipe_or_pipeline, run_pipeline
    from actuator.recipes.schema import ApplianceRecipe

    # 1. Pre-training statistical power check: confirmation_slice_size=3 at alpha=0.05 is refused BEFORE training!
    class _CountingRunner:
        def __init__(self) -> None:
            self.train_calls = 0
            self.eval_calls = 0

        def propose_and_train(self, request: GenerationTrainRequest) -> GenerationTrainOutput:
            self.train_calls += 1
            return GenerationTrainOutput(candidate_artifact=f"cand-gen-{request.generation}")

        def evaluate_confirmation(
            self,
            artifact: str,
            task_ids: Sequence[str],
            *,
            generation: int,
            is_champion: bool,
        ) -> ConfirmationEvalOutput:
            self.eval_calls += 1
            score = 0.0 if is_champion else 1.0
            return ConfirmationEvalOutput(
                per_task_scores={tid: score for tid in task_ids},
                format_validity_rate=1.0,
                mean_output_tokens=100.0,
            )

    powerless_runner = _CountingRunner()
    powerless_cfg = ForgeConfig(
        base_model="Qwen/Qwen3-4B",
        output_dir=str(tmp_path / "powerless_3"),
        max_generations=2,
        training_mode="sft_then_dpo",
        outcome_type="binary",
        confirmation_slice_size=3,
        alpha=0.05,
        strict_gate=True,
        train_ids=("tr-1", "tr-2"),
        confirmation_pool_ids=tuple(f"c-{i}" for i in range(6)),
        test_ids=("te-1", "te-2"),
    )
    with pytest.raises(ActuatorRefusal, match="statistically powerless") as exc_info:
        run_forge(powerless_cfg, runner=powerless_runner)
    assert exc_info.value.code == "insufficient_statistical_power"
    assert powerless_runner.train_calls == 0
    assert powerless_runner.eval_calls == 0

    # 2. confirmation_slice_size=5 at alpha=0.05 CAN promote a 0/5 -> 5/5 win (exact McNemar p=0.03125 < 0.05)!
    powered_runner = _CountingRunner()
    powered_cfg = ForgeConfig(
        base_model="Qwen/Qwen3-4B",
        output_dir=str(tmp_path / "powered_5"),
        max_generations=1,
        training_mode="sft_then_dpo",
        outcome_type="binary",
        confirmation_slice_size=5,
        alpha=0.05,
        strict_gate=True,
        evaluate_final_test=False,
        train_ids=("tr-1", "tr-2", "tr-3"),
        confirmation_pool_ids=("c-0", "c-1", "c-2", "c-3", "c-4"),
        test_ids=("te-1", "te-2", "te-3"),
    )
    res_5 = run_forge(powered_cfg, runner=powered_runner)
    assert res_5.overall_promoted is True
    assert res_5.generations[0].promoted is True
    assert res_5.generations[0].verdict is not None
    assert abs(res_5.generations[0].verdict.p_value - 0.03125) < 1e-6

    # 3. `actuator forge status --output-dir <run_root>` discovers `steps/kernel_forge/forge_state.json`!
    run_root = tmp_path / "pipeline_run_root"
    step_forge_dir = run_root / "steps" / "kernel_forge"
    step_cfg = powered_cfg.model_copy(update={"output_dir": str(step_forge_dir)})
    run_forge(step_cfg, runner=_CountingRunner())
    assert not (run_root / "forge_state.json").exists()
    assert (step_forge_dir / "forge_state.json").is_file()
    discovered = load_forge_status(run_root)
    assert discovered["overall_promoted"] is True
    assert discovered["champion_generation"] == 1
    assert discovered["decision_tsv_exists"] is True

    # 4. `enable_thinking=False` + base_recipe_overrides + GRPO train_task_ids + harness_patch_dir
    #    are forwarded into generated stage recipes AND validate cleanly with ApplianceRecipe!
    for recipe_name in ("selfforge-kernel-rsi.yaml", "pr-feedback-rsi.yaml", "harness-weight-forge.yaml"):
        loaded = load_recipe_or_pipeline(REPO_ROOT / "recipes" / "catalog" / "rsi" / recipe_name)
        forge_step = next(
            st for st in loaded.steps
            if st.kind == "forge" and str(st.config.get("action") or "run") != "mine"
        )
        recipe_overrides = dict(forge_step.recipe) if isinstance(forge_step.recipe, dict) else {}
        cfg_d = {k: v for k, v in forge_step.config.items() if k in ForgeConfig.model_fields}
        cfg_d["base_model"] = str(loaded.model)
        cfg_d["output_dir"] = str(tmp_path / f"stage_check_{recipe_name}")
        cfg_d["base_recipe_overrides"] = recipe_overrides
        cfg_d["enable_thinking"] = False
        cfg_obj = ForgeConfig.from_dict(cfg_d)
        stage_plan = _build_stage_plan(
            config=cfg_obj,
            generation=1,
            champion_artifact=cfg_obj.base_model,
            replay_mix=None,
            gen_dir=tmp_path / f"gen1_{recipe_name}",
        )
        patch_dir = str(tmp_path / "fake_patch") if recipe_name == "harness-weight-forge.yaml" else None
        runner = SubprocessForgeRunner(
            train_dataset="example:tiny-sft",
            dpo_dataset="example:tiny-dpo",
            eval_env=cfg_obj.eval_env,
            outcome_type=cfg_obj.outcome_type,
            enable_thinking=False,
            base_recipe_overrides=recipe_overrides,
            harness_patch_dir=patch_dir,
        )
        req = GenerationTrainRequest(
            generation=1,
            base_model=cfg_obj.base_model,
            champion_artifact=cfg_obj.base_model,
            training_mode=cfg_obj.training_mode,
            train_task_ids=("train-a", "train-b", "train-c"),
            targeted_curriculum_ids=(),
            replay_mix=None,
            sim_memory=(),
            lora_targets=cfg_obj.lora_targets,
            init_adapter_path=None,
            stage_plan=stage_plan,
            out_dir=tmp_path / f"gen1_{recipe_name}",
        )
        for st_entry in stage_plan["stages"]:
            doc = runner._build_stage_recipe(
                request=req,
                stage=st_entry,
                stage_name=st_entry["stage"],
                out_dir=tmp_path / f"out_{recipe_name}_{st_entry['stage']}",
            )
            assert doc["training"]["enable_thinking"] is False
            assert doc.get("quantization") == "nf4"
            assert doc["training"].get("learning_rate") is not None
            if cfg_obj.training_mode == "online_grpo":
                assert doc["transform"]["task_ids"] == ["train-a", "train-b", "train-c"]
                assert doc["transform"]["harness_patch_dir"] == patch_dir
            # Must validate cleanly against Actuator's strict ApplianceRecipe schema!
            validated = ApplianceRecipe.model_validate(doc)
            assert validated.training is not None and validated.training.enable_thinking is False

    # 5. `generate_kernel_candidates_from_model` forwards `enable_thinking=False` to `_generate_completions_from_model`
    #    (and `_generate_completions_from_model` passes `enable_thinking=False` to `apply_chat_template`).
    captured_gen_kwargs: list[dict[str, Any]] = []

    def _fake_gen_completions(
        artifact: str,
        tasks: Sequence[Any],
        *,
        max_new_tokens: int = 2048,
        seed: int = 42,
        enable_thinking: bool = False,
    ) -> dict[str, str]:
        captured_gen_kwargs.append(
            {
                "artifact": artifact,
                "max_new_tokens": max_new_tokens,
                "seed": seed,
                "enable_thinking": enable_thinking,
            }
        )
        return {str(t.task_id): "```python\nREPLACED_COUNT = 1\ndef run_kernel(x): return x\n```" for t in tasks}

    monkeypatch.setattr("actuator.harness.forge._generate_completions_from_model", _fake_gen_completions)
    written = generate_kernel_candidates_from_model(
        "Qwen/Qwen3-4B",
        [SimpleNamespace(task_id="kb-01")],
        tmp_path / "kgen_out",
    )
    assert "kb-01" in written
    assert captured_gen_kwargs == [
        {"artifact": "Qwen/Qwen3-4B", "max_new_tokens": 2048, "seed": 42, "enable_thinking": False}
    ]
    monkeypatch.undo()

    # 6. `pr-feedback-rsi.yaml` cleanly passes mined SFT & DPO datasets from `mine_pr_recovery` into `pr_forge_loop`!
    captured_forge_call: list[tuple[ForgeConfig, Any]] = []

    class _PipelineStop(RuntimeError):
        pass

    def _stop_after_capture(config: ForgeConfig, *, runner: Any = None, **_kw: Any) -> Any:
        captured_forge_call.append((config, runner))
        raise _PipelineStop("captured_mined_wire")

    # Point mine_pr_recovery at a tiny real git repo with 1 fix commit so mine produces real sft.jsonl & dpo.jsonl!
    mini_repo = tmp_path / "mini_repo"
    mini_repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=mini_repo, check=True)
    subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=mini_repo, check=True)
    subprocess.run(["git", "config", "user.name", "Dev"], cwd=mini_repo, check=True)
    (mini_repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    subprocess.run(["git", "add", "calc.py"], cwd=mini_repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=mini_repo, check=True)
    (mini_repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    subprocess.run(["git", "add", "calc.py"], cwd=mini_repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "fix: add should sum inputs"], cwd=mini_repo, check=True)

    pr_recipe = load_recipe_or_pipeline(REPO_ROOT / "recipes" / "catalog" / "rsi" / "pr-feedback-rsi.yaml")
    # Override repo path on mine step to our local mini_repo for deterministic fast test execution.
    pr_recipe.steps[0].config["repo"] = str(mini_repo)
    pr_recipe.steps[0].config["max_commits"] = 10

    from actuator.recipes.hardware import Machine

    cuda_mach = Machine(
        kind="cuda",
        gpu_memory_gib=(24.0,),
        gpu_ids=("0",),
        card_memory_gib=(24.0,),
        card_compute_cap=((8, 9),),
    )
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: cuda_mach)
    monkeypatch.setattr("actuator.harness.forge.run_forge", _stop_after_capture)
    with pytest.raises(_PipelineStop, match="captured_mined_wire"):
        run_pipeline(pr_recipe, out_dir=tmp_path / "pr_pipeline_out")

    assert len(captured_forge_call) == 1
    captured_cfg, captured_runner = captured_forge_call[0]
    assert captured_cfg.eval_env == "env:kernel-bench"
    assert captured_cfg.confirmation_slice_size == 10
    assert len(captured_cfg.test_ids) == 15
    assert captured_cfg.max_generations == 2
    assert captured_cfg.enable_thinking is False
    assert captured_runner.train_dataset is not None and str(captured_runner.train_dataset).endswith("mined/sft.jsonl")
    assert Path(captured_runner.train_dataset).is_file()
    assert captured_runner.dpo_dataset is not None and str(captured_runner.dpo_dataset).endswith("mined/dpo.jsonl")
    assert Path(captured_runner.dpo_dataset).is_file()
    assert captured_runner.enable_thinking is False
    assert isinstance(captured_runner.base_recipe_overrides, dict)
    assert captured_runner.base_recipe_overrides.get("quantization") == "nf4"


def test_forge_powered_test_split_continuous_power_refusal_and_all_recipes_promote(
    tmp_path: Path,
) -> None:
    """Pre-training power check covers BOTH confirmation_slice_size AND test_ids
    for BOTH binary AND continuous outcomes, derive_splits auto-caps max_generations when tight,
    and all 3 shipped RSI recipes reach overall_promoted=True on best-case stand-in scores."""
    from actuator.harness.forge import (
        ConfirmationEvalOutput,
        ForgeConfig,
        GenerationTrainOutput,
        derive_splits_from_eval_env,
        run_forge,
    )
    from actuator.recipes.pipeline import load_recipe_or_pipeline

    class _BestCaseRunner:
        def __init__(self) -> None:
            self.train_calls = 0
            self.eval_calls = 0

        def propose_and_train(self, request: GenerationTrainRequest) -> GenerationTrainOutput:
            self.train_calls += 1
            return GenerationTrainOutput(candidate_artifact=f"cand-gen-{request.generation}")

        def evaluate_confirmation(
            self,
            artifact: str,
            task_ids: Sequence[str],
            *,
            generation: int,
            is_champion: bool,
        ) -> ConfirmationEvalOutput:
            self.eval_calls += 1
            score = 0.0 if is_champion else 1.0
            return ConfirmationEvalOutput(
                per_task_scores={tid: score for tid in task_ids},
                format_validity_rate=1.0,
                mean_output_tokens=100.0,
            )

    # 1. Powerless test_ids (len=3) refused BEFORE training for binary outcome!
    r_bin_test = _BestCaseRunner()
    cfg_bin_test = ForgeConfig(
        base_model="Qwen/Qwen3-4B",
        output_dir=str(tmp_path / "powerless_bin_test"),
        max_generations=1,
        outcome_type="binary",
        confirmation_slice_size=5,
        alpha=0.05,
        strict_gate=True,
        evaluate_final_test=True,
        train_ids=("tr-0", "tr-1"),
        confirmation_pool_ids=tuple(f"c-{i}" for i in range(5)),
        test_ids=("te-0", "te-1", "te-2"),
    )
    with pytest.raises(ActuatorRefusal, match="final test split size=3") as exc_bt:
        run_forge(cfg_bin_test, runner=r_bin_test)
    assert exc_bt.value.code == "insufficient_statistical_power"
    assert r_bin_test.train_calls == 0 and r_bin_test.eval_calls == 0

    # 2. Powerless confirmation_slice_size (4) refused BEFORE training for continuous outcome!
    r_cont_conf = _BestCaseRunner()
    cfg_cont_conf = ForgeConfig(
        base_model="Qwen/Qwen3-4B",
        output_dir=str(tmp_path / "powerless_cont_conf"),
        max_generations=1,
        outcome_type="continuous",
        confirmation_slice_size=4,
        alpha=0.05,
        strict_gate=True,
        evaluate_final_test=True,
        train_ids=("tr-0", "tr-1"),
        confirmation_pool_ids=tuple(f"c-{i}" for i in range(4)),
        test_ids=tuple(f"te-{i}" for i in range(6)),
    )
    with pytest.raises(ActuatorRefusal, match="confirmation_slice_size=4") as exc_cc:
        run_forge(cfg_cont_conf, runner=r_cont_conf)
    assert exc_cc.value.code == "insufficient_statistical_power"
    assert r_cont_conf.train_calls == 0 and r_cont_conf.eval_calls == 0

    # 3. Powerless test_ids (len=4) refused BEFORE training for continuous outcome!
    r_cont_test = _BestCaseRunner()
    cfg_cont_test = ForgeConfig(
        base_model="Qwen/Qwen3-4B",
        output_dir=str(tmp_path / "powerless_cont_test"),
        max_generations=1,
        outcome_type="continuous",
        confirmation_slice_size=5,
        alpha=0.05,
        strict_gate=True,
        evaluate_final_test=True,
        train_ids=("tr-0", "tr-1"),
        confirmation_pool_ids=tuple(f"c-{i}" for i in range(5)),
        test_ids=tuple(f"te-{i}" for i in range(4)),
    )
    with pytest.raises(ActuatorRefusal, match="final test split size=4") as exc_ct:
        run_forge(cfg_cont_test, runner=r_cont_test)
    assert exc_ct.value.code == "insufficient_statistical_power"
    assert r_cont_test.train_calls == 0 and r_cont_test.eval_calls == 0

    # 4. derive_splits_from_eval_env auto-caps max_generations on tight envs while keeping test powered!
    capped = derive_splits_from_eval_env(
        "env:python-exec", max_generations=3, requested_slice_size=8, alpha=0.05
    )
    assert capped["max_generations"] == 2
    assert capped["confirmation_slice_size"] >= 5
    assert len(capped["test_ids"]) >= 5

    # 5. All 3 shipped RSI recipes auto-derive powered splits and reach overall_promoted=True
    #    (promoting EVERY generation AND final untouched test) on best-case stand-in scores!
    for recipe_name in ("selfforge-kernel-rsi.yaml", "pr-feedback-rsi.yaml", "harness-weight-forge.yaml"):
        loaded = load_recipe_or_pipeline(REPO_ROOT / "recipes" / "catalog" / "rsi" / recipe_name)
        forge_step = next(
            st for st in loaded.steps
            if st.kind == "forge" and str(st.config.get("action") or "run") != "mine"
        )
        cfg_d = {k: v for k, v in forge_step.config.items() if k in ForgeConfig.model_fields}
        cfg_d["base_model"] = str(loaded.model)
        cfg_d["output_dir"] = str(tmp_path / f"promote_all_{recipe_name.removesuffix('.yaml')}")
        cfg = ForgeConfig.from_dict(cfg_d)
        res = run_forge(cfg, runner=_BestCaseRunner())
        assert res.overall_promoted is True, f"{recipe_name}: overall_promoted was False"
        assert len(res.generations) == cfg.max_generations, f"{recipe_name}: wrong gen count"
        assert all(g.promoted and g.certified for g in res.generations), (
            f"{recipe_name}: not all generations promoted: {[(g.generation, g.decision) for g in res.generations]}"
        )
        assert res.final_test_verdict is not None, f"{recipe_name}: missing final_test_verdict"
        assert res.final_test_verdict.promoted is True, (
            f"{recipe_name}: final test failed: {res.final_test_verdict.failed_gates}"
        )
        assert res.final_test_verdict.slice_n >= 6, f"{recipe_name}: test_size={res.final_test_verdict.slice_n}"


def test_forge_round7_measured_headroom_pre_training_refusal_and_pr_feedback_headroom(
    tmp_path: Path,
) -> None:
    """Refuse BEFORE training when champion already passes 5/8 tasks on Gen-1 slice
    (headroom=3 < min_n=5 at alpha=0.05), proceed cleanly when headroom >= min_n, and verify
    pr-feedback-rsi.yaml uses env:kernel-bench (60 tasks -> 15 train, 30 conf [10/gen], 15 test)."""
    from actuator.harness.forge import (
        ConfirmationEvalOutput,
        ForgeConfig,
        GenerationTrainOutput,
        run_forge,
    )
    from actuator.recipes.pipeline import load_recipe_or_pipeline

    class _HeadroomRunner:
        def __init__(self, champ_passes: int) -> None:
            self.champ_passes = champ_passes
            self.train_calls = 0
            self.eval_calls = 0

        def propose_and_train(self, request: GenerationTrainRequest) -> GenerationTrainOutput:
            self.train_calls += 1
            return GenerationTrainOutput(candidate_artifact=f"cand-gen-{request.generation}")

        def evaluate_confirmation(
            self,
            artifact: str,
            task_ids: Sequence[str],
            *,
            generation: int,
            is_champion: bool,
        ) -> ConfirmationEvalOutput:
            self.eval_calls += 1
            if is_champion:
                scores = {
                    tid: (1.0 if idx < self.champ_passes else 0.0)
                    for idx, tid in enumerate(task_ids)
                }
            else:
                scores = {tid: 1.0 for tid in task_ids}
            return ConfirmationEvalOutput(
                per_task_scores=scores,
                format_validity_rate=1.0,
                mean_output_tokens=100.0,
            )

    # 1. Champion already passes 5/8 -> headroom=3 < min_powered_n=5 -> refuse BEFORE any training!
    low_hr_runner = _HeadroomRunner(champ_passes=5)
    low_hr_cfg = ForgeConfig(
        base_model="Qwen/Qwen3-4B",
        output_dir=str(tmp_path / "low_headroom"),
        max_generations=1,
        outcome_type="binary",
        confirmation_slice_size=8,
        alpha=0.05,
        strict_gate=True,
        evaluate_final_test=False,
        train_ids=("tr-0", "tr-1"),
        confirmation_pool_ids=tuple(f"c-{i}" for i in range(8)),
        test_ids=(),
    )
    with pytest.raises(ActuatorRefusal, match=r"Champion already passes 5/8 tasks") as exc_hr:
        run_forge(low_hr_cfg, runner=low_hr_runner)
    assert exc_hr.value.code == "insufficient_measured_headroom"
    assert low_hr_runner.eval_calls == 1
    assert low_hr_runner.train_calls == 0

    # 2. Champion passes 3/8 -> headroom=5 == min_powered_n=5 -> proceeds cleanly and promotes 3/8 -> 8/8!
    ok_hr_runner = _HeadroomRunner(champ_passes=3)
    ok_hr_cfg = low_hr_cfg.model_copy(update={"output_dir": str(tmp_path / "ok_headroom")})
    res_ok = run_forge(ok_hr_cfg, runner=ok_hr_runner)
    assert ok_hr_runner.train_calls == 1
    assert res_ok.overall_promoted is True
    assert res_ok.generations[0].promoted is True

    # 3. pr-feedback-rsi.yaml targets env:kernel-bench with 10-task slices and 15-task final test.
    pr_pipe = load_recipe_or_pipeline(REPO_ROOT / "recipes" / "catalog" / "rsi" / "pr-feedback-rsi.yaml")
    forge_step = next(
        st for st in pr_pipe.steps
        if st.kind == "forge" and str(st.config.get("action") or "run") != "mine"
    )
    assert forge_step.config["eval_env"] == "env:kernel-bench"
    assert forge_step.config["confirmation_slice_size"] == 10




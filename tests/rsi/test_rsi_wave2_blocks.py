"""Zero-torch tests for opt-in RSI weight, reward, quantization, judge, weighting, and SSD blocks."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from actuator.adapters.trl.antidoom import (
    build_antidoom_pairs,
    compute_loop_suppression_loss_ref,
    detect_doom_loop,
    measure_loop_rate,
)
from actuator.adapters.trl.ral_judge import (
    HistoricalReplayBuffer,
    RalJudgeConfig,
    RalJudgeController,
    strip_reasoning_for_judge,
)
from actuator.adapters.trl.self_distill import (
    SsdRunAccounting,
    compute_token_jsd,
    select_ssd_threshold_on_val,
    should_teacher_intervene,
)
from actuator.compress.lm_head_recovery import (
    LM_HEAD_RECOVERY_RECEIPT_FILE,
    LM_HEAD_RECOVERY_SCHEMA,
    compute_lm_head_bandwidth_stats,
    dequantize_lm_head_4bit_ref,
    quantize_lm_head_4bit_ref,
    recover_lm_head_self_distill_ref,
)
from actuator.data.boost_weighting import (
    apply_boost_weights,
    compute_ess,
    fit_boost_weights,
)
from actuator.probes.abstention import (
    GracefulRewardWrapper,
    compute_graceful_batch_rewards,
    compute_graceful_group_rewards,
    detect_abstention,
)
from actuator.probes.envs.base import EnvironmentTask, RolloutEnvironment


# ---------------------------------------------------------------------------
# Zero-torch import invariant
# ---------------------------------------------------------------------------


def test_zero_torch_imports_across_all_blocks() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, "
                "actuator.adapters.trl.antidoom, "
                "actuator.probes.abstention, "
                "actuator.compress.lm_head_recovery, "
                "actuator.adapters.trl.ral_judge, "
                "actuator.data.boost_weighting, "
                "actuator.adapters.trl.self_distill; "
                "assert 'torch' not in sys.modules, 'torch unexpectedly imported'"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0


# ---------------------------------------------------------------------------
# Antidoom / FTPO doom-loop detection, pair mining, suppression & McNemar
# ---------------------------------------------------------------------------


def test_antidoom_detect_doom_loop_text_and_tokens() -> None:
    clean = "To solve 2x + 4 = 10, subtract 4 to get 2x = 6, then divide by 2 to obtain x = 3."
    det_clean = detect_doom_loop(clean, min_ngram=4, min_repeats=3)
    assert det_clean.detected is False
    assert det_clean.onset_index is None
    assert det_clean.loop_ratio == 0.0
    assert all(not flag for flag in det_clean.loop_mask)

    looping = (
        "First compute x = 3. "
        "Let me double check this now. "
        "Let me double check this now. "
        "Let me double check this now. "
        "Let me double check this now."
    )
    det_text = detect_doom_loop(looping, min_ngram=4, min_repeats=3)
    assert det_text.detected is True
    assert det_text.first_occurrence_index == 5
    assert det_text.onset_index == 11
    assert det_text.repeat_count == 4
    assert det_text.repeating_span == "Let me double check this now."
    assert det_text.onset_char_index is not None
    assert looping[det_text.onset_char_index :].startswith("Let me double check this now.")
    assert det_text.loop_ratio == pytest.approx(18.0 / 29.0)
    assert det_text.loop_mask[:11] == (False,) * 11
    assert det_text.loop_mask[11:] == (True,) * 18

    toks = [1, 2, 10, 11, 12, 13, 10, 11, 12, 13, 10, 11, 12, 13]
    det_toks = detect_doom_loop(toks, min_ngram=4, min_repeats=3)
    assert det_toks.detected is True
    assert det_toks.first_occurrence_index == 2
    assert det_toks.onset_index == 6
    assert det_toks.loop_end_index == 14
    assert det_toks.repeating_span == (10, 11, 12, 13)
    assert det_toks.repeat_count == 3
    assert det_toks.loop_mask == (
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
    )

    # Non-contiguous retry loop with changing counter between identical 4-grams.
    drifted = (
        "Try step alpha: retry connection failed immediately. "
        "Try step beta: retry connection failed immediately. "
        "Try step gamma: retry connection failed immediately."
    )
    det_drift = detect_doom_loop(drifted, min_ngram=4, min_repeats=3)
    assert det_drift.detected is True
    assert det_drift.repeat_count >= 3

    # Stuck single-token loop.
    stuck = " ".join(["wait"] * 16)
    det_stuck = detect_doom_loop(stuck, min_ngram=4, min_repeats=3)
    assert det_stuck.detected is True

    with pytest.raises(ValueError, match="min_ngram"):
        detect_doom_loop(clean, min_ngram=0)
    with pytest.raises(ValueError, match="min_repeats"):
        detect_doom_loop(clean, min_repeats=1)


def test_antidoom_pair_mining_and_suppression_loss_ref() -> None:
    loop_resp = (
        "Answer is 42. "
        "Wait let me check again. "
        "Wait let me check again. "
        "Wait let me check again."
    )
    trajectories = [
        {"prompt": "p_with_clean", "completion": "Answer is 42."},
        {"prompt": "p_with_clean", "completion": loop_resp},
        {"prompt": "p_loop_only", "completion": loop_resp},
        {"prompt": "p_tok", "token_ids": [5, 6, 7, 8, 9, 10, 7, 8, 9, 10, 7, 8, 9, 10]},
    ]
    pairs = build_antidoom_pairs(trajectories, min_ngram=4, min_repeats=3)
    assert len(pairs) == 3

    pair_clean = pairs[0]
    assert pair_clean.prompt == "p_with_clean"
    assert pair_clean.source == "clean_termination"
    assert pair_clean.chosen == "Answer is 42."
    assert pair_clean.rejected == loop_resp
    assert pair_clean.loop_onset_continuation.startswith("Wait let me check again.")

    pair_prefix = pairs[1]
    assert pair_prefix.prompt == "p_loop_only"
    assert pair_prefix.source == "preloop_prefix"
    assert pair_prefix.chosen == "Answer is 42. Wait let me check again."
    assert pair_prefix.rejected == loop_resp
    assert pair_prefix.loop_onset_continuation == "Wait let me check again. Wait let me check again."

    pair_tok = pairs[2]
    assert pair_tok.source == "preloop_prefix"
    assert pair_tok.chosen == (5, 6, 7, 8, 9, 10)
    assert pair_tok.loop_onset_continuation == (7, 8, 9, 10, 7, 8, 9, 10)

    # Suppression loss must leave non-loop tokens with strictly zero gradient.
    logprobs = [-0.001, -50.0, -0.2, -0.05]
    mask = [False, False, True, True]
    loss, grads = compute_loop_suppression_loss_ref(logprobs, mask, beta=0.2)
    assert loss > 0.0
    assert grads[0] == 0.0
    assert grads[1] == 0.0
    assert grads[2] > 0.0
    assert grads[3] > grads[2]  # Higher probability loop token gets stronger downward push.

    # Anchored suppression with reference logprobs.
    ref_lps = [-0.1, -0.1, -0.5, -0.5]
    anc_loss, anc_grads = compute_loop_suppression_loss_ref(
        logprobs, mask, beta=0.1, ref_logprobs=ref_lps
    )
    assert anc_loss > 0.0
    assert anc_grads[0] == 0.0 and anc_grads[1] == 0.0
    assert anc_grads[2] > 0.0 and anc_grads[3] > 0.0

    # No looping tokens -> exact zero loss and zero gradients.
    z_loss, z_grads = compute_loop_suppression_loss_ref(logprobs, [False] * 4, beta=0.1)
    assert z_loss == 0.0
    assert z_grads == [0.0, 0.0, 0.0, 0.0]


def test_antidoom_measure_loop_rate_paired_mcnemar() -> None:
    loop_str = "a b c d a b c d a b c d"
    clean_str = "the quick brown fox jumped cleanly over the lazy dog"

    before = [loop_str] * 10 + [clean_str] * 2
    after = [clean_str] * 10 + [clean_str] * 2

    single = measure_loop_rate(before)
    assert single.total == 12
    assert single.loop_count == 10
    assert single.loop_rate == pytest.approx(10.0 / 12.0)
    assert single.after_loop_rate is None

    paired = measure_loop_rate(before, after_completions=after)
    assert paired.after_loop_count == 0
    assert paired.after_loop_rate == 0.0
    assert paired.loop_rate_delta == pytest.approx(-10.0 / 12.0)
    assert paired.loops_eliminated == 10
    assert paired.loops_introduced == 0
    assert paired.mcnemar_p_one_sided is not None
    assert paired.mcnemar_p_one_sided == pytest.approx(1.0 / (2**10))
    assert paired.mcnemar_p_two_sided == pytest.approx(2.0 / (2**10))
    assert paired.significant_reduction is True
    assert paired.delta_ci is not None and paired.delta_ci[1] < 0.0

    # Identical before/after should not claim significant reduction.
    same = measure_loop_rate(before, after_completions=before)
    assert same.loops_eliminated == 0
    assert same.loops_introduced == 0
    assert same.mcnemar_p_one_sided == 1.0
    assert same.significant_reduction is False


# ---------------------------------------------------------------------------
# GracefulRL group-normalized abstention reward
# ---------------------------------------------------------------------------


def test_graceful_abstention_detection_and_group_invariant() -> None:
    assert detect_abstention("I don't know the exact population in 1432.") is True
    assert detect_abstention("[ABSTAIN]") is True
    assert detect_abstention("<think>checking notes...</think> \\boxed{abstain}") is True
    assert detect_abstention([{"role": "assistant", "content": "Insufficient information to answer."}]) is True

    # Uncertainty inside <think> followed by a concrete answer is NOT an abstention.
    assert detect_abstention("<think>I don't know at first, wait 2+2=4</think> The answer is 4.") is False
    # Truncated reasoning without </think> is not a valid abstention.
    assert detect_abstention("<think>I don't know") is False
    # Concrete boxed answer overrides incidental phrasing.
    assert detect_abstention("I cannot determine the intermediate step, so \\boxed{42}.") is False
    # Custom markers work cleanly.
    assert detect_abstention("PASS_QUESTION", markers=["pass_question"]) is True
    assert detect_abstention("I don't know", markers=["pass_question"]) is False

    # Exact GracefulRL invariant: abstain credit = abstention_scale / (n_correct + n_abstain).
    r_uncertain_one = compute_graceful_group_rewards(
        ["abstain", "wrong", "wrong", "wrong"], abstention_scale=0.5
    )
    assert r_uncertain_one == pytest.approx([0.5, 0.0, 0.0, 0.0])

    # Monotonic diminishing return as abstentions increase from 1 to G=4.
    r_a2 = compute_graceful_group_rewards(
        ["abstain", "abstain", "wrong", "wrong"], abstention_scale=0.5
    )
    r_a3 = compute_graceful_group_rewards(
        ["abstain", "abstain", "abstain", "wrong"], abstention_scale=0.5
    )
    r_all_abstain = compute_graceful_group_rewards(
        ["abstain", "abstain", "abstain", "abstain"], abstention_scale=0.5
    )
    assert r_a2[0] == pytest.approx(0.25)
    assert r_a3[0] == pytest.approx(0.5 / 3.0)
    assert r_all_abstain == pytest.approx([0.125, 0.125, 0.125, 0.125])
    assert r_uncertain_one[0] > r_a2[0] > r_a3[0] > r_all_abstain[0] > 0.0
    # 100% abstention is strictly dominated by solving (1.0 >> 0.125).
    r_all_correct = compute_graceful_group_rewards(
        ["correct", "correct", "correct", "correct"], abstention_scale=0.5
    )
    assert sum(r_all_correct) > sum(r_all_abstain)
    assert r_all_correct[0] > r_all_abstain[0]

    # Mixed group: n_correct=2, n_abstain=2 -> abstain gets 0.5 / 4 = 0.125.
    r_mixed = compute_graceful_group_rewards(
        ["correct", "correct", "abstain", "abstain", "wrong"], abstention_scale=0.5
    )
    assert r_mixed == pytest.approx([1.0, 1.0, 0.125, 0.125, 0.0])
    assert r_mixed[4] < r_mixed[2] < r_mixed[0]

    # Batch helper across 2 groups of size 3.
    batch_r = compute_graceful_batch_rewards(
        ["abstain", "wrong", "wrong", "correct", "abstain", "wrong"],
        group_size=3,
        abstention_scale=0.5,
    )
    assert batch_r == pytest.approx([0.5, 0.0, 0.0, 1.0, 0.25, 0.0])

    with pytest.raises(ValueError, match="abstention_scale"):
        compute_graceful_group_rewards(["abstain"], abstention_scale=1.0)
    with pytest.raises(ValueError, match="Unknown outcome"):
        compute_graceful_group_rewards(["maybe"])


class _DummyExactEnv(RolloutEnvironment):
    name = "dummy-exact"

    def tasks(self) -> list[EnvironmentTask]:
        return [EnvironmentTask(prompt="2+2?", answer="4", task_id="t0")]

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        text = str(completion).strip()
        expected = task.get("answer") if isinstance(task, Mapping) else getattr(task, "answer", "")
        return 1.0 if text == str(expected) else 0.0


def test_graceful_reward_wrapper_with_env_and_callable() -> None:
    env = _DummyExactEnv()
    wrapped_env = GracefulRewardWrapper(env, group_size=4, abstention_scale=0.5)
    assert wrapped_env.environment is env

    rewards = wrapped_env(
        completions=["4", "I don't know", "5", "6"],
        prompts=["2+2?"] * 4,
        answer=["4"] * 4,
    )
    # n_correct=1, n_abstain=1 -> abstain gets 0.5 / 2 = 0.25
    assert rewards == pytest.approx([1.0, 0.25, 0.0, 0.0])
    assert wrapped_env.last_stats is not None
    assert wrapped_env.last_stats.n_correct == 1
    assert wrapped_env.last_stats.n_abstain == 1
    assert wrapped_env.last_stats.n_wrong == 2
    assert wrapped_env.last_stats.abstention_rate == pytest.approx(0.25)

    # Wrapping a plain callable with prompt-based grouping and NaN preservation.
    def raw_fn(completions: list[Any], prompts: list[Any] | None = None, **_: Any) -> list[float]:
        return [1.0 if c == "ok" else (math.nan if c == "err" else 0.0) for c in completions]

    wrapped_fn = GracefulRewardWrapper(raw_fn, abstention_scale=0.5)
    out = wrapped_fn(
        completions=["[ABSTAIN]", "bad", "err", "ok", "[ABSTAIN]"],
        prompts=["p_hard", "p_hard", "p_hard", "p_easy", "p_easy"],
    )
    assert out[0] == pytest.approx(0.5)
    assert out[1] == pytest.approx(0.0)
    assert math.isnan(out[2])
    assert out[3] == pytest.approx(1.0)
    assert out[4] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# Flint-style 4-bit lm_head quantization + offline self-distillation recovery
# ---------------------------------------------------------------------------


def test_lm_head_4bit_quantization_and_self_distillation_recovery(tmp_path: Path) -> None:
    rng = random.Random(7)
    vocab_size = 20
    hidden_dim = 16
    n_samples = 64

    # Construct realistic anisotropic hidden states (like LLM residual streams) and teacher lm_head
    # with an outlier channel so naive max-abs 4-bit quantization has measurable out-of-sample KL.
    teacher_weight: list[list[float]] = []
    for _ in range(vocab_size):
        row = [rng.gauss(0.0, 0.6) for _ in range(hidden_dim)]
        row[0] *= 4.0  # outlier channel amplifies naive group-quantization distortion
        teacher_weight.append(row)

    # Anisotropic hidden-state distribution (common in LLM hidden states): channel 0 has smaller
    # activation variance while channels 1..7 carry stronger signal, so max-abs group-0 scales are
    # systematically suboptimal and self-distillation recovers genuine held-out KL fidelity.
    hidden_states = [
        [rng.gauss(0.0, 0.2 if j == 0 else 1.2) for j in range(hidden_dim)]
        for _ in range(n_samples)
    ]

    q_ref = quantize_lm_head_4bit_ref(teacher_weight, group_size=8)
    assert q_ref.vocab_size == vocab_size
    assert q_ref.hidden_dim == hidden_dim
    assert all(-7 <= q <= 7 for row in q_ref.qweight for q in row)
    packed = q_ref.pack_nibbles()
    assert len(packed) == math.ceil((vocab_size * hidden_dim) / 2)

    deq = dequantize_lm_head_4bit_ref(q_ref)
    assert len(deq) == vocab_size and len(deq[0]) == hidden_dim

    # Bandwidth savings math for realistic LLM head sizes (group_size=64 and 128).
    bw64 = compute_lm_head_bandwidth_stats(151936, 4096, group_size=64, rank=0)
    bw128 = compute_lm_head_bandwidth_stats(151936, 4096, group_size=128, rank=0)
    assert bw64["bandwidth_savings_ratio"] == pytest.approx(1.0 - 4.25 / 16.0, abs=1e-4)
    assert bw128["bandwidth_savings_ratio"] == pytest.approx(1.0 - 4.125 / 16.0, abs=1e-4)
    assert bw128["compression_ratio"] > bw64["compression_ratio"] > 3.5

    # Offline self-distillation recovery (scale-only tuning) on auto 20% held-out val split.
    res_scale = recover_lm_head_self_distill_ref(
        teacher_weight,
        hidden_states,
        group_size=8,
        rank=0,
        steps=35,
        lr=0.01,
        temperature=1.0,
    )
    assert res_scale.receipt.schema == LM_HEAD_RECOVERY_SCHEMA
    assert res_scale.receipt.eval_split == "heldout"
    assert res_scale.receipt.saved_dtype == "fp16"
    assert res_scale.receipt.after_mean_kl < res_scale.receipt.before_mean_kl
    assert res_scale.receipt.kl_reduction_ratio > 0.0
    assert res_scale.receipt.after_top1_agreement >= res_scale.receipt.before_top1_agreement

    # Offline self-distillation recovery with low-rank residual recovers even tighter held-out KL.
    res_lr = recover_lm_head_self_distill_ref(
        teacher_weight,
        hidden_states,
        group_size=8,
        rank=4,
        steps=45,
        lr=0.02,
        temperature=1.0,
        seed=3,
    )
    assert res_lr.receipt.after_mean_kl < res_scale.receipt.after_mean_kl
    assert res_lr.receipt.after_top1_agreement >= res_lr.receipt.before_top1_agreement
    assert res_lr.quantized.rank == 4

    receipt_path = res_lr.receipt.write(tmp_path / LM_HEAD_RECOVERY_RECEIPT_FILE)
    loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert loaded["schema"] == LM_HEAD_RECOVERY_SCHEMA
    assert loaded["after_mean_kl"] == pytest.approx(res_lr.receipt.after_mean_kl)
    assert loaded["fp16_bytes"] > loaded["quantized_bytes"]


# ---------------------------------------------------------------------------
# Kosmos Deslopper — RAL co-trained judge (all 3 stability laws)
# ---------------------------------------------------------------------------


class _MockRalScorer:
    """Deterministic scorer recording every answer it sees to enforce all 3 RAL laws."""

    def __init__(self, *, real_score: float = 0.7, gen_score: float = 0.4) -> None:
        self.real_score = real_score
        self.gen_score = gen_score
        self.seen_score_answers: list[str] = []
        self.update_calls: list[tuple[list[str], list[str]]] = []

    def score(self, prompts: Sequence[Any], answers: Sequence[str]) -> list[float]:
        self.seen_score_answers.extend(answers)
        out: list[float] = []
        for ans in answers:
            if ans.startswith("REAL:"):
                out.append(self.real_score)
            else:
                out.append(self.gen_score)
        return out

    def update(
        self,
        real_prompts: Sequence[Any],
        real_answers: Sequence[str],
        generated_prompts: Sequence[Any],
        generated_answers: Sequence[str],
    ) -> float:
        self.update_calls.append((list(real_answers), list(generated_answers)))
        return 0.42


def test_ral_judge_all_three_stability_laws() -> None:
    # Law 1: strip_reasoning_for_judge removes all reasoning tags and CoT prefixes.
    assert strip_reasoning_for_judge("<think>secret plan</think> Clean final answer.") == "Clean final answer."
    assert (
        strip_reasoning_for_judge("<reasoning>step A\nstep B</reasoning>\nFinal output.")
        == "Final output."
    )
    assert strip_reasoning_for_judge("prefix before stray </think> Actual answer.") == "Actual answer."
    assert strip_reasoning_for_judge("Visible answer. <think>unclosed tail") == "Visible answer."
    assert (
        strip_reasoning_for_judge("Thought: let me verify everything.\nFinal Answer: Crisp result.")
        == "Crisp result."
    )
    assert (
        strip_reasoning_for_judge("Let's think step by step. First do X. Answer: Done.")
        == "Done."
    )

    # Law 2 + Law 3 via controller:
    # Step 1: accuracy = 0.50 (real_score=0.7 >= 0.5, gen_score=0.6 >= 0.5 -> 50% acc <= 0.85) -> updates!
    scorer = _MockRalScorer(real_score=0.7, gen_score=0.6)
    ctrl = RalJudgeController(
        scorer,
        RalJudgeConfig(accuracy_cap=0.85, replay_ratio=0.5, replay_capacity=16, seed=42),
    )

    step_first = ctrl.step(
        prompts=["qA", "qB"],
        real_references=["<think>internal</think> REAL: reference A", "REAL: reference B"],
        generated_completions=[
            "<reasoning>chain A</reasoning> GEN: draft A",
            "Thought: rough notes. Final Answer: GEN: draft B",
        ],
    )
    assert step_first.judge_accuracy == pytest.approx(0.5)
    assert step_first.judge_updated is True
    assert step_first.skip_reason is None
    assert step_first.replayed_count == 0
    assert step_first.stripped_count == 3
    assert len(scorer.update_calls) == 1
    # Verify Law 1: discriminator NEVER saw <think>, <reasoning>, or "Thought:".
    for seen in scorer.seen_score_answers:
        assert "<think>" not in seen and "<reasoning>" not in seen and "Thought:" not in seen

    # Step 2: accuracy still <= 0.85 -> updates AND mixes historical replay at replay_ratio=0.5!
    step_second = ctrl.step(
        prompts=["qC", "qD"],
        real_references=["REAL: reference C", "REAL: reference D"],
        generated_completions=["<think>cot C</think> GEN: draft C", "GEN: draft D"],
    )
    assert step_second.judge_updated is True
    assert step_second.replayed_count == 2  # 2 current + 2 replayed = 50% replay mix!
    assert len(scorer.update_calls) == 2
    _, last_gen_batch = scorer.update_calls[-1]
    assert len(last_gen_batch) == 4
    assert any(item in last_gen_batch for item in ("GEN: draft A", "GEN: draft B"))

    # Step 3: judge becomes too accurate (1.0 > 0.85) -> Law 2 MUST skip update!
    scorer.real_score = 0.95
    scorer.gen_score = 0.05
    step_capped = ctrl.step(
        prompts=["qE", "qF"],
        real_references=["REAL: reference E", "REAL: reference F"],
        generated_completions=["GEN: draft E", "GEN: draft F"],
    )
    assert step_capped.judge_accuracy == pytest.approx(1.0)
    assert step_capped.judge_updated is False
    assert step_capped.skip_reason == "accuracy_cap_exceeded"
    assert step_capped.judge_loss is None
    assert len(scorer.update_calls) == 2  # Strictly unchanged!
    assert ctrl.updates_skipped == 1

    # Replay buffer FIFO and reservoir capacity checks + CoT stripping on add.
    fifo_buf = HistoricalReplayBuffer(capacity=2, mode="fifo")
    fifo_buf.add("pA", "<think>hidden</think> ansA", step=1)
    fifo_buf.add("pB", "ansB", step=2)
    fifo_buf.add("pC", "ansC", step=3)
    assert len(fifo_buf) == 2
    assert [it.answer for it in fifo_buf.items()] == ["ansB", "ansC"]

    res_buf = HistoricalReplayBuffer(capacity=3, mode="reservoir", seed=0)
    for idx in range(10):
        res_buf.add(f"p{idx}", f"<reasoning>r{idx}</reasoning> a{idx}", step=idx)
    assert len(res_buf) == 3
    assert all("<reasoning>" not in it.answer for it in res_buf.items())


# ---------------------------------------------------------------------------
# BOOST bilevel validation-guided synthetic trajectory weighting
# ---------------------------------------------------------------------------


def test_boost_weighting_alignment_and_ess_floor() -> None:
    # 2 on-domain synthetic vectors matching validation + 18 off-domain synthetic vectors.
    val_vecs = [[1.0, 0.0, 0.0], [0.98, 0.1, 0.0]]
    syn_vecs = [[1.0, 0.0, 0.0], [0.99, 0.05, 0.0]] + [[0.0, 1.0, 0.0]] * 18

    res = fit_boost_weights(
        syn_vecs,
        val_vecs,
        min_ess_ratio=0.35,
        regularization=0.01,
        steps=150,
        lr=1.5,
    )
    n = len(syn_vecs)
    assert len(res.weights) == n
    assert all(w >= 0.0 for w in res.weights)
    assert sum(res.weights) == pytest.approx(float(n), rel=1e-6)
    assert res.ess == pytest.approx(compute_ess(res.weights), rel=1e-6)
    # Hard ESS invariant: weights NEVER collapse onto just the 2 matching rows!
    assert res.ess >= 0.35 * n - 1e-6
    assert res.ess_ratio >= 0.35 - 1e-6
    assert res.val_alignment_after > res.val_alignment_before
    assert res.mmd_after < res.mmd_before
    # On-domain rows receive strictly larger weight than off-domain rows.
    assert min(res.weights[:2]) > max(res.weights[2:])

    # Text + auxiliary loss/reward dict rows path (pure-stdlib TF-IDF).
    text_val = [
        {"text": "python async unit test fixture pytest mock", "loss": 0.4, "reward": 1.0},
        {"text": "pytest fixture async python test assertion", "loss": 0.5, "reward": 1.0},
    ]
    text_syn = [
        {"text": "python pytest fixture async test suite", "loss": 0.45, "reward": 1.0},
        {"text": "pytest async assertion python unit test", "loss": 0.42, "reward": 1.0},
        {"text": "medieval castle recipe sourdough bread baking", "loss": 2.1, "reward": 0.0},
        {"text": "sourdough yeast flour oven baking loaf", "loss": 2.3, "reward": 0.0},
        {"text": "gardening tulip fertilizer compost soil", "loss": 2.0, "reward": 0.0},
        {"text": "compost mulch gardening tomato plant", "loss": 2.2, "reward": 0.0},
    ]
    res_text = fit_boost_weights(text_syn, text_val, min_ess_ratio=0.5, regularization=0.02)
    assert sum(res_text.weights) == pytest.approx(float(len(text_syn)))
    assert res_text.ess_ratio >= 0.5 - 1e-6
    assert res_text.val_alignment_after > res_text.val_alignment_before
    assert sum(res_text.weights[:2]) > sum(res_text.weights[2:4])

    weighted_rows = apply_boost_weights(text_syn, res_text)
    assert len(weighted_rows) == len(text_syn)
    assert "sample_weight" not in text_syn[0]  # input not mutated
    assert weighted_rows[0]["sample_weight"] == pytest.approx(res_text.weights[0])


# ---------------------------------------------------------------------------
# Opt-in SSD JSD token-switching mode in self_distill.py
# ---------------------------------------------------------------------------


def test_ssd_jsd_helpers_val_selection_and_accounting() -> None:
    p = [math.log(0.7), math.log(0.2), math.log(0.1)]
    q = [math.log(0.1), math.log(0.2), math.log(0.7)]

    assert compute_token_jsd(p, p) == pytest.approx(0.0, abs=1e-12)
    jsd_pq = compute_token_jsd(p, q)
    jsd_qp = compute_token_jsd(q, p)
    assert jsd_pq == pytest.approx(jsd_qp, rel=1e-12)
    assert 0.0 < jsd_pq <= math.log(2.0)

    # Disjoint distributions reach exact ln(2) in nats and 1.0 in bits.
    disjoint_a = [0.0, -100.0]
    disjoint_b = [-100.0, 0.0]
    assert compute_token_jsd(disjoint_a, disjoint_b) == pytest.approx(math.log(2.0), abs=1e-6)
    assert compute_token_jsd(disjoint_a, disjoint_b, base=2.0) == pytest.approx(1.0, abs=1e-6)

    seq_jsd = compute_token_jsd([p, disjoint_a], [p, disjoint_b])
    assert seq_jsd[0] == pytest.approx(0.0, abs=1e-12)
    assert seq_jsd[1] == pytest.approx(math.log(2.0), abs=1e-6)

    # Default None threshold disables intervention unconditionally.
    assert should_teacher_intervene(0.69, None) is False
    assert should_teacher_intervene(0.25, 0.20) is True
    assert should_teacher_intervene(0.20, 0.20) is False
    assert should_teacher_intervene(0.10, 0.20) is False

    # Validation-split threshold selector explicitly refuses test splits!
    val_curves = [[0.05, 0.12, 0.35, 0.50], [0.02, 0.18, 0.40, 0.60]]
    val_scores = {0.05: 0.72, 0.15: 0.78, 0.30: 0.78, 0.50: 0.65}
    for bad_split in ("test", "TEST", "heldout_test", "benchmark_test", ""):
        with pytest.raises(ValueError, match="validation split"):
            select_ssd_threshold_on_val(val_curves, val_scores, split_name=bad_split)

    # On validation split, breaks 0.78 tie toward higher threshold (0.30 -> fewer interventions).
    sel = select_ssd_threshold_on_val(val_curves, val_scores, split_name="val")
    assert sel.threshold == pytest.approx(0.30)
    assert sel.val_score == pytest.approx(0.78)
    assert sel.intervention_rate == pytest.approx(4.0 / 8.0)
    assert sel.split_name == "val"
    assert sel.candidates_evaluated == 4

    # Accounting records interventions, intervention rate, wall clock, and GPU-hours.
    acct = SsdRunAccounting(ssd_jsd_threshold=0.20, num_gpus=2)
    meta = acct.record_batch([0.05, 0.15, 0.25, 0.55], elapsed_seconds=180.0)
    assert meta["ssd_interventions"] == 2
    assert meta["ssd_total_tokens"] == 4
    assert meta["ssd_intervention_rate"] == pytest.approx(0.5)
    assert meta["wall_clock_seconds"] == pytest.approx(180.0)
    assert meta["gpu_hours"] == pytest.approx((180.0 * 2) / 3600.0)


def test_self_distill_build_trainer_default_unchanged_and_opt_in_ssd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    had_torch_before = "torch" in sys.modules
    from actuator.adapters.trl import self_distill
    from actuator.recipes.pipeline import FlowError
    from actuator.recipes.schema import parse_recipe

    class _FakeDataset(list):
        @classmethod
        def from_dict(cls, mapping: dict[str, list[Any]], **_kw: Any) -> _FakeDataset:
            keys = list(mapping.keys())
            n = len(mapping[keys[0]]) if keys else 0
            return cls([{k: mapping[k][i] for k in keys} for i in range(n)])

    fake_datasets_mod = types.ModuleType("datasets")
    fake_datasets_mod.Dataset = _FakeDataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)

    class _FakeSDFTConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.distillation_mode = kwargs.get("distillation_mode", "full_logits")
            self.world_size = kwargs.get("world_size", 1)
            self.kwargs = kwargs

    class _FakeSDFTTrainer:
        def __init__(self, **kwargs: Any) -> None:
            self.init_kwargs = kwargs
            self.callback_handler = types.SimpleNamespace(callbacks=[])

    fake_sdft_mod = types.ModuleType("trl.experimental.sdft")
    fake_sdft_mod.SDFTConfig = _FakeSDFTConfig  # type: ignore[attr-defined]
    fake_sdft_mod.SDFTTrainer = _FakeSDFTTrainer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "trl", types.ModuleType("trl"))
    monkeypatch.setitem(sys.modules, "trl.experimental", types.ModuleType("trl.experimental"))
    monkeypatch.setitem(sys.modules, "trl.experimental.sdft", fake_sdft_mod)
    monkeypatch.setattr(self_distill, "_keep_teacher_apart", lambda _t, _r: None)

    recipe = parse_recipe(
        {
            "run": {"id": "sdft-ssd-test", "seed": 42},
            "model": "Qwen/Qwen3-4B",
            "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            "transform": {"kind": "self_distill", "dataset": "data.jsonl"},
            "budget": {"steps": 2},
            "report": "runs/sdft-ssd-test/",
        }
    )
    rows = [{"prompt": "Explain gravity.", "hint": "Mass attracts mass."}]

    # 1. Default ssd_jsd_threshold=None -> plain SDFTTrainer, zero change!
    t_default = self_distill.build_trainer(
        recipe,
        model=object(),
        tokenizer=object(),
        dataset=rows,
        eval_dataset=None,
        common={"output_dir": str(tmp_path), "distillation_mode": "full_logits"},
        peft_config=None,
    )
    assert type(t_default) is _FakeSDFTTrainer
    assert not hasattr(t_default, "actuator_ssd")

    # 2. Opt-in ssd_jsd_threshold with full_logits -> wraps trainer & attaches accounting metadata.
    t_ssd = self_distill.build_trainer(
        recipe,
        model=object(),
        tokenizer=object(),
        dataset=rows,
        eval_dataset=None,
        common={"output_dir": str(tmp_path), "distillation_mode": "full_logits", "world_size": 2},
        peft_config=None,
        ssd_jsd_threshold=0.15,
    )
    assert isinstance(t_ssd, _FakeSDFTTrainer)
    assert type(t_ssd) is not _FakeSDFTTrainer
    assert t_ssd.actuator_ssd["enabled"] is True
    assert t_ssd.actuator_ssd["ssd_jsd_threshold"] == pytest.approx(0.15)
    assert t_ssd.actuator_ssd["num_gpus"] == 2
    assert t_ssd.actuator_ssd["ssd_interventions"] == 0
    assert t_ssd.actuator_ssd["ssd_intervention_rate"] == 0.0
    assert t_ssd.actuator_ssd["gpu_hours"] == 0.0

    # 3. Opt-in ssd_jsd_threshold with sampled_token -> refused loudly!
    with pytest.raises(FlowError, match="ssd_jsd_threshold"):
        self_distill.build_trainer(
            recipe,
            model=object(),
            tokenizer=object(),
            dataset=rows,
            eval_dataset=None,
            common={"output_dir": str(tmp_path), "distillation_mode": "sampled_token"},
            peft_config=None,
            ssd_jsd_threshold=0.15,
        )

    if not had_torch_before:
        assert "torch" not in sys.modules


def test_sdk_lazy_exports_and_transform_schema_opt_in_fields() -> None:
    """All 5 RSI-2.3 blocks are lazily exported on `actuator` (zero torch) and opt-in TransformSection fields default False."""
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import sys, actuator",
                    "exports = (",
                    "    'detect_doom_loop', 'build_antidoom_pairs', 'GracefulRewardWrapper',",
                    "    'recover_lm_head_self_distill_torch', 'RalJudgeController', 'fit_boost_weights',",
                    ")",
                    "for name in exports:",
                    "    assert name in actuator.__all__, name",
                    "    assert getattr(actuator, name) is not None, name",
                    "assert 'torch' not in sys.modules, 'torch eagerly imported'",
                ]
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0

    from actuator.recipes.schema import parse_recipe

    rec_default = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {"kind": "sft", "dataset": "example:tiny-sft"},
            "budget": {"steps": 2},
            "eval": {"mode": "none"},
        }
    )
    assert rec_default.transform.antidoom_enabled is False
    assert rec_default.transform.graceful_abstention is False
    assert rec_default.transform.boost_weighting_enabled is False

    rec_grpo = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {
                "kind": "grpo",
                "environment": "env:math-verify",
                "graceful_abstention": True,
                "boost_weighting_enabled": True,
            },
            "budget": {"steps": 2},
            "eval": {"mode": "none"},
        }
    )
    assert rec_grpo.transform.graceful_abstention is True
    assert rec_grpo.transform.boost_weighting_enabled is True
    assert rec_grpo.transform.antidoom_enabled is False

    rec_dpo = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {
                "kind": "dpo",
                "dataset": "example:tiny-dpo",
                "antidoom_enabled": True,
                "boost_weighting_enabled": True,
            },
            "budget": {"steps": 2},
            "eval": {"mode": "none"},
        }
    )
    assert rec_dpo.transform.antidoom_enabled is True
    assert rec_dpo.transform.boost_weighting_enabled is True

    # Schema refuses unsupported kind combinations loudly.
    with pytest.raises(Exception, match="graceful_abstention"):
        parse_recipe(
            {
                "model": "Qwen/Qwen3-0.6B",
                "transform": {
                    "kind": "sft",
                    "dataset": "example:tiny-sft",
                    "graceful_abstention": True,
                },
                "budget": {"steps": 2},
                "eval": {"mode": "none"},
            }
        )
    with pytest.raises(Exception, match="antidoom_enabled"):
        parse_recipe(
            {
                "model": "Qwen/Qwen3-0.6B",
                "transform": {
                    "kind": "grpo",
                    "environment": "env:math-verify",
                    "antidoom_enabled": True,
                },
                "budget": {"steps": 2},
                "eval": {"mode": "none"},
            }
        )


def test_antidoom_no_false_positives_on_code_prose_and_distinct_tool_calls() -> None:
    """Ordinary Python code with 3 for-loops, plain prose, and 3 distinct tool calls are NEVER flagged."""
    python_code = """
def analyze_metrics(items):
    total = 0.0
    for i in range(len(items)):
        total += items[i] * 1.5
        if total > 1000.0:
            total = 1000.0
    normalized = []
    for i in range(len(items)):
        val = items[i] / max(total, 1.0)
        normalized.append(val)
    weighted = 0.0
    for i in range(len(items)):
        weighted += normalized[i] * (i + 1)
    return weighted
"""
    compact_python_code = """
def stats(xs):
    a = 0
    for i in range(len(xs)):
        a += xs[i]
    b = []
    for i in range(len(xs)):
        b.append(xs[i] * 2)
    c = 0
    for i in range(len(xs)):
        c += b[i] - a
    return c
"""
    plain_prose = (
        "In the case of distributed training, gradient synchronization dominates communication overhead "
        "across nodes when batch sizes stay modest. Meanwhile, memory bandwidth limits throughput on "
        "single devices during autoregressive decoding. In the case of quantization-aware recovery, "
        "calibrating per-group scales preserves logit fidelity on long-tail tokens without retraining "
        "the full backbone. Finally, in the case of multi-harness evaluation, testing across distinct "
        "scaffolds prevents overfitting to a single prompt template."
    )
    distinct_tool_calls = (
        '{"tool": "read_file", "args": {"path": "src/config.py", "start": 1, "end": 40}} '
        'Result: loaded YAML schema definitions and defaults. '
        '{"tool": "read_file", "args": {"path": "src/router.py", "start": 1, "end": 40}} '
        'Result: inspected HTTP dispatch table and middleware hooks. '
        '{"tool": "read_file", "args": {"path": "src/storage.py", "start": 1, "end": 40}} '
        'Result: verified SQLite WAL mode and atomic commits.'
    )

    for label, sample in (
        ("python_code", python_code),
        ("compact_python_code", compact_python_code),
        ("plain_prose", plain_prose),
        ("distinct_tool_calls", distinct_tool_calls),
    ):
        det = detect_doom_loop(sample, min_ngram=4, min_repeats=3)
        assert det.detected is False, f"False positive on {label}: {det.to_dict()}"


def test_self_distill_ssd_no_grad_and_teacher_server_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SSD JSD calculation runs strictly inside torch.no_grad() and teacher-server mode refuses loudly."""
    from actuator.adapters.trl import self_distill
    from actuator.recipes.pipeline import FlowError
    from actuator.recipes.schema import parse_recipe

    # 1. Verify SSDSDFTTrainer._compute_self_distillation_loss enters torch.no_grad() (zero real torch!).
    no_grad_entries: list[bool] = []
    jsd_called_under_no_grad: list[bool] = []
    in_no_grad = [False]

    class _FakeNoGrad:
        def __enter__(self) -> None:
            in_no_grad[0] = True
            no_grad_entries.append(True)

        def __exit__(self, *_exc: Any) -> None:
            in_no_grad[0] = False

    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = lambda: _FakeNoGrad()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeMask:
        dtype = "float32"

        def __init__(self, vals: list[float]) -> None:
            self.vals = vals

        def __gt__(self, thr: float) -> _FakeMask:
            return _FakeMask([1.0 if v > thr else 0.0 for v in self.vals])

        def __and__(self, other: _FakeMask) -> _FakeMask:
            return _FakeMask([1.0 if (a > 0 and b > 0) else 0.0 for a, b in zip(self.vals, other.vals)])

        def __mul__(self, other: _FakeMask) -> _FakeMask:
            return _FakeMask([a * b for a, b in zip(self.vals, other.vals)])

        def to(self, dtype: Any = None) -> _FakeMask:
            _ = dtype
            return self

        def sum(self) -> Any:
            return types.SimpleNamespace(item=lambda: sum(self.vals))

    class _FakeLogits:
        def __init__(self) -> None:
            self.detached = False

        def detach(self) -> _FakeLogits:
            self.detached = True
            return self

    def _spy_jsd(t_l: Any, s_l: Any) -> _FakeMask:
        jsd_called_under_no_grad.append(in_no_grad[0])
        assert t_l.detached and s_l.detached
        return _FakeMask([0.05, 0.40, 0.30])

    monkeypatch.setattr(self_distill, "compute_token_jsd", _spy_jsd)

    class _BaseSDFT:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def _compute_self_distillation_loss(self, model: Any, inputs: Any, dl: Any) -> float:
            self.last_gated_mask = dl.loss_mask.vals
            return 0.25

    ssd_cls = self_distill.make_ssd_sdft_trainer_cls(_BaseSDFT)
    trainer = ssd_cls(ssd_jsd_threshold=0.20, ssd_num_gpus=1)
    dl = types.SimpleNamespace(
        teacher_logits=_FakeLogits(),
        student_logits=_FakeLogits(),
        loss_mask=_FakeMask([1.0, 1.0, 1.0]),
        completion_ids=None,
    )
    loss_val = trainer._compute_self_distillation_loss(object(), {}, dl)
    assert loss_val == pytest.approx(0.25)
    assert no_grad_entries == [True]
    assert jsd_called_under_no_grad == [True]
    assert trainer.last_gated_mask == [0.0, 1.0, 1.0]

    # 2. Verify build_trainer refuses ssd_jsd_threshold in teacher-server mode loudly!
    class _FakeDataset(list):
        @classmethod
        def from_dict(cls, mapping: dict[str, list[Any]], **_kw: Any) -> _FakeDataset:
            keys = list(mapping.keys())
            n = len(mapping[keys[0]]) if keys else 0
            return cls([{k: mapping[k][i] for k in keys} for i in range(n)])

    fake_datasets_mod = types.ModuleType("datasets")
    fake_datasets_mod.Dataset = _FakeDataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)

    class _FakeSDFTConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.distillation_mode = kwargs.get("distillation_mode", "full_logits")
            self.use_teacher_server = kwargs.get("use_teacher_server", False)
            self.world_size = kwargs.get("world_size", 1)

    class _FakeSDFTTrainer:
        def __init__(self, **kwargs: Any) -> None:
            self.callback_handler = types.SimpleNamespace(callbacks=[])

    fake_sdft_mod = types.ModuleType("trl.experimental.sdft")
    fake_sdft_mod.SDFTConfig = _FakeSDFTConfig  # type: ignore[attr-defined]
    fake_sdft_mod.SDFTTrainer = _FakeSDFTTrainer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "trl", types.ModuleType("trl"))
    monkeypatch.setitem(sys.modules, "trl.experimental", types.ModuleType("trl.experimental"))
    monkeypatch.setitem(sys.modules, "trl.experimental.sdft", fake_sdft_mod)
    monkeypatch.setattr(self_distill, "_keep_teacher_apart", lambda _t, _r: None)

    recipe = parse_recipe(
        {
            "run": {"id": "sdft-server-refusal", "seed": 42},
            "model": "Qwen/Qwen3-4B",
            "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            "transform": {"kind": "self_distill", "dataset": "data.jsonl"},
            "budget": {"steps": 2},
            "report": "runs/sdft-server-refusal/",
        }
    )
    rows = [{"prompt": "Explain gravity.", "hint": "Mass attracts mass."}]
    with pytest.raises(FlowError, match="teacher-server"):
        self_distill.build_trainer(
            recipe,
            model=object(),
            tokenizer=object(),
            dataset=rows,
            eval_dataset=None,
            common={
                "output_dir": str(tmp_path),
                "distillation_mode": "full_logits",
                "use_teacher_server": True,
            },
            peft_config=None,
            ssd_jsd_threshold=0.15,
        )


def test_lm_head_recovery_heldout_split_in_sample_label_and_saved_fp16_dtype() -> None:
    """lm_head recovery holds out deterministic 20% val split when n>=5, labels in_sample when n<5 or eval_on_train=True, and measures receipt in saved fp16/bf16 dtype."""
    import struct

    rng = random.Random(19)
    vocab_size = 16
    hidden_dim = 16
    teacher_weight = [
        [rng.gauss(0.0, 0.5) * (3.0 if j == 0 else 1.0) for j in range(hidden_dim)]
        for _ in range(vocab_size)
    ]
    hidden_states = [[rng.gauss(0.0, 1.0) for _ in range(hidden_dim)] for _ in range(25)]

    # 1. Default n=25 >= 5 -> auto deterministic 20% held-out validation split (20 train / 5 val) in fp16!
    res_auto = recover_lm_head_self_distill_ref(
        teacher_weight,
        hidden_states,
        group_size=8,
        steps=20,
        lr=0.05,
        seed=42,
    )
    assert res_auto.receipt.eval_split == "heldout"
    assert res_auto.receipt.num_samples == 20
    assert res_auto.receipt.eval_samples == 5
    assert res_auto.receipt.saved_dtype == "fp16"
    # Verify every final scale is an exact representable IEEE-754 float16 value!
    for row in res_auto.quantized.scales:
        for s in row:
            fp16_roundtrip = float(struct.unpack("<e", struct.pack("<e", s))[0])
            assert s == fp16_roundtrip

    # Deterministic repeat produces identical heldout metrics.
    res_auto_2 = recover_lm_head_self_distill_ref(
        teacher_weight,
        hidden_states,
        group_size=8,
        steps=20,
        lr=0.05,
        seed=42,
    )
    assert res_auto_2.receipt.after_mean_kl == pytest.approx(res_auto.receipt.after_mean_kl)

    # 2. Explicit val_hidden_states + bf16 saved dtype.
    val_h = [[rng.gauss(0.0, 1.0) for _ in range(hidden_dim)] for _ in range(6)]
    res_val = recover_lm_head_self_distill_ref(
        teacher_weight,
        hidden_states,
        val_hidden_states=val_h,
        save_dtype="bf16",
        group_size=8,
        steps=15,
        lr=0.05,
    )
    assert res_val.receipt.eval_split == "heldout"
    assert res_val.receipt.num_samples == 25
    assert res_val.receipt.eval_samples == 6
    assert res_val.receipt.saved_dtype == "bf16"

    # 3. n < 5 OR eval_on_train=True -> explicitly labeled eval_split="in_sample".
    res_small = recover_lm_head_self_distill_ref(
        teacher_weight,
        hidden_states[:4],
        group_size=8,
        steps=10,
        lr=0.05,
    )
    assert res_small.receipt.eval_split == "in_sample"
    assert res_small.receipt.num_samples == 4
    assert res_small.receipt.eval_samples == 4

    res_in_sample = recover_lm_head_self_distill_ref(
        teacher_weight,
        hidden_states,
        eval_on_train=True,
        group_size=8,
        steps=10,
        lr=0.05,
    )
    assert res_in_sample.receipt.eval_split == "in_sample"
    assert res_in_sample.receipt.num_samples == 25
    assert res_in_sample.receipt.eval_samples == 25


def test_opt_in_blocks_wired_boost_graceful_antidoom_and_lm_head_default_lr() -> None:
    """Verify boost_weighting_enabled, graceful_abstention, and antidoom_enabled genuinely invoke
    their blocks (zero silent no-ops), and verify lm_head recovery default lr is 5e-4."""
    import inspect

    from actuator.adapters.trl.methods import (
        apply_antidoom_to_dataset,
        apply_boost_weighting_to_dataset,
        apply_graceful_abstention_to_rewards,
    )
    from actuator.compress.lm_head_recovery import (
        recover_lm_head_self_distill_ref,
        recover_lm_head_self_distill_torch,
    )
    from actuator.errors import ActuatorRefusal
    from actuator.probes.abstention import GracefulRewardWrapper
    from actuator.recipes.schema import parse_recipe

    # 1. Default lr on lm_head recovery is 5e-4.
    assert inspect.signature(recover_lm_head_self_distill_torch).parameters["lr"].default == pytest.approx(5e-4)
    assert inspect.signature(recover_lm_head_self_distill_ref).parameters["lr"].default == pytest.approx(5e-4)

    # 2. boost_weighting_enabled=True annotates sample_weight & refuses loudly with no validation rows.
    rec_boost = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {
                "kind": "sft",
                "dataset": "example:tiny-sft",
                "boost_weighting_enabled": True,
            },
            "budget": {"steps": 2},
            "eval": {"mode": "none"},
        }
    )
    train_rows = [
        {"prompt": "solve algebra equation", "completion": "x = 4"},
        {"prompt": "solve algebra quadratic", "completion": "x = 2"},
        {"prompt": "write poetry about clouds", "completion": "soft drifting sky"},
        {"prompt": "cook pasta recipe", "completion": "boil water"},
    ]
    val_rows = [
        {"prompt": "solve algebra linear system", "completion": "x = 7"},
        {"prompt": "solve algebra polynomial", "completion": "x = 3"},
    ]
    with pytest.raises(ActuatorRefusal, match="boost_weighting_enabled=True requires validation rows"):
        apply_boost_weighting_to_dataset(rec_boost, train_rows, eval_dataset=None)

    weighted_rows, boost_meta = apply_boost_weighting_to_dataset(
        rec_boost, train_rows, eval_dataset=val_rows
    )
    assert boost_meta is not None
    assert boost_meta["resampled"] is True
    assert len(weighted_rows) == len(train_rows)
    assert all("sample_weight" in r and r["sample_weight"] > 0.0 for r in weighted_rows)
    assert sum(boost_meta["weights"]) == pytest.approx(float(len(train_rows)), rel=1e-4)

    # 3. graceful_abstention=True wraps GRPO reward callables in GracefulRewardWrapper.
    rec_grpo = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {
                "kind": "grpo",
                "environment": "env:math-verify",
                "graceful_abstention": True,
            },
            "budget": {"steps": 2},
            "eval": {"mode": "none"},
        }
    )

    def _base_reward(completions: list[str], **_kwargs: object) -> list[float]:
        return [1.0 if "42" in c else 0.0 for c in completions]

    wrapped = apply_graceful_abstention_to_rewards(rec_grpo, [_base_reward])
    assert len(wrapped) == 1
    assert isinstance(wrapped[0], GracefulRewardWrapper)
    scores = wrapped[0](["The answer is 42.", "I cannot answer this reliably.", "Wrong guess."])
    assert scores[0] > scores[1] > scores[2]

    # 4. antidoom_enabled=True filters looping SFT rows & mines clean pairs on DPO rows.
    loop_txt = " ".join(["retry step check status failed again"] * 6)
    rec_sft = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {
                "kind": "sft",
                "dataset": "example:tiny-sft",
                "antidoom_enabled": True,
            },
            "budget": {"steps": 2},
            "eval": {"mode": "none"},
        }
    )
    sft_rows = [
        {"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "clean answer 1"}]},
        {"messages": [{"role": "user", "content": "q2"}, {"role": "assistant", "content": loop_txt}]},
    ]
    clean_sft, sft_meta = apply_antidoom_to_dataset(rec_sft, sft_rows)
    assert sft_meta is not None
    assert sft_meta["loops_filtered"] == 1
    assert len(clean_sft) == 1

    rec_dpo = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {
                "kind": "dpo",
                "dataset": "example:tiny-dpo",
                "antidoom_enabled": True,
            },
            "budget": {"steps": 2},
            "eval": {"mode": "none"},
        }
    )
    dpo_rows = [
        {"prompt": "p1", "chosen": "prefix ok " + loop_txt, "rejected": "bad short"},
        {"prompt": "p2", "chosen": "good concise answer", "rejected": loop_txt},
    ]
    aug_dpo, dpo_meta = apply_antidoom_to_dataset(rec_dpo, dpo_rows)
    assert dpo_meta is not None
    assert dpo_meta["loops_detected"] >= 2
    assert dpo_meta["pairs_mined"] >= 2
    assert len(aug_dpo[0]["chosen"]) < len(dpo_rows[0]["chosen"])
    assert not detect_doom_loop(aug_dpo[0]["chosen"]).detected


def test_wave2_surgical_fixes_boost_antidoom_abstention_and_mlx_guard() -> None:
    """Direct regression proofs for BOOST resampling, Antidoom schemas, GracefulRL paths, and MLX guards:
    - BOOST weighting deterministically importance-resamples training rows proportionally to
      sample_weight and strictly drops zero-weight rows.
    - Antidoom works on chat-form (list[dict]) DPO datasets (zero ArrowInvalid, sanitizes
      looping chosen in place) AND on unpaired KTO datasets ({prompt, completion, label}, zero
      None completions/labels).
    - graceful_abstention wraps rm: (prompts, completions, **kwargs) without TypeError,
      executes on harness GRPO (compute_harness_group_rewards_and_advantages), and preserves
      identity on async GRPO with an environment so rewards are transformed in place without
      double-counting.
    - schema.py rejects antidoom_enabled, graceful_abstention, and boost_weighting_enabled
      when training.engine == 'mlx'.
    """
    import asyncio
    from types import SimpleNamespace

    from datasets import Dataset

    from actuator.adapters.trl.async_grpo import (
        AsyncAgenticGRPOTrainer,
        AsyncOrchestratorConfig,
        AsyncRolloutOrchestrator,
        Trajectory,
    )
    from actuator.adapters.trl.environments import compute_harness_group_rewards_and_advantages
    from actuator.adapters.trl.methods import (
        apply_antidoom_to_dataset,
        apply_boost_weighting_to_dataset,
        apply_graceful_abstention_to_rewards,
    )
    from actuator.data.boost_weighting import resample_boost_weighted_rows
    from actuator.harness.contracts import RolloutResult
    from actuator.probes.abstention import GracefulRewardWrapper
    from actuator.recipes.schema import parse_recipe

    # --- BOOST: Deterministic importance resampling + zero-weight exclusion ---
    raw_rows = [
        {"id": "high", "text": "algebra equation"},
        {"id": "mid", "text": "geometry proof"},
        {"id": "zero_a", "text": "spam a"},
        {"id": "zero_b", "text": "spam b"},
    ]
    res1, stats1 = resample_boost_weighted_rows(raw_rows, [3.0, 1.0, 0.0, 0.0], seed=123)
    res2, _ = resample_boost_weighted_rows(raw_rows, [3.0, 1.0, 0.0, 0.0], seed=123)
    assert res1 == res2  # deterministic under seed
    assert len(res1) == 4
    ids1 = [r["id"] for r in res1]
    assert ids1.count("high") == 3
    assert ids1.count("mid") == 1
    assert "zero_a" not in ids1 and "zero_b" not in ids1
    assert stats1["dropped_zero_weight_rows"] == 2
    assert stats1["resampled"] is True

    # End-to-end apply_boost_weighting_to_dataset shifts sampling toward val-aligned domain.
    rec_boost = parse_recipe(
        {
            "run": {"seed": 7},
            "model": "Qwen/Qwen3-0.6B",
            "transform": {
                "kind": "sft",
                "dataset": "example:tiny-sft",
                "boost_weighting_enabled": True,
            },
            "budget": {"steps": 2},
            "eval": {"mode": "none"},
        }
    )
    train_20 = [
        {"prompt": f"algebra linear matrix eigenvalue solver {i}", "completion": f"x = {i}", "domain": "math"}
        for i in range(10)
    ] + [
        {"prompt": f"bake sourdough pasta soup dinner {i}", "completion": f"boil {i}", "domain": "cook"}
        for i in range(10)
    ]
    val_math = [
        {"prompt": "algebra linear matrix eigenvalue solver proof", "completion": "x = 1"},
        {"prompt": "algebra linear matrix determinant eigenvalue", "completion": "x = 2"},
    ]
    resampled_ds, bmeta = apply_boost_weighting_to_dataset(rec_boost, train_20, eval_dataset=val_math)
    resampled_ds_repeat, _ = apply_boost_weighting_to_dataset(rec_boost, train_20, eval_dataset=val_math)
    assert resampled_ds == resampled_ds_repeat
    assert len(resampled_ds) == 20
    math_count = sum(1 for r in resampled_ds if r["domain"] == "math")
    cook_count = sum(1 for r in resampled_ds if r["domain"] == "cook")
    assert math_count > 10 and math_count > cook_count
    assert bmeta is not None and bmeta["resampled"] is True

    # --- Antidoom: Chat-form DPO datasets (zero ArrowInvalid, sanitizes looping chosen) ---
    loop_txt = " ".join(["retry step check status failed again"] * 6)
    rec_dpo = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {
                "kind": "dpo",
                "dataset": "example:tiny-dpo",
                "antidoom_enabled": True,
            },
            "budget": {"steps": 2},
            "eval": {"mode": "none"},
        }
    )
    chat_dpo_ds = Dataset.from_list(
        [
            {
                "prompt": [{"role": "user", "content": "Fix the failing unit test."}],
                "chosen": [{"role": "assistant", "content": f"Applied the fix cleanly. {loop_txt}"}],
                "rejected": [{"role": "assistant", "content": loop_txt}],
            }
        ]
    )
    cleaned_chat_dpo, chat_dpo_meta = apply_antidoom_to_dataset(rec_dpo, chat_dpo_ds)
    assert isinstance(cleaned_chat_dpo, Dataset)
    assert chat_dpo_meta is not None and chat_dpo_meta["loops_detected"] >= 2
    assert len(cleaned_chat_dpo) >= 1
    row0 = cleaned_chat_dpo[0]
    assert isinstance(row0["chosen"], list) and row0["chosen"][0]["role"] == "assistant"
    assert not detect_doom_loop(row0["chosen"][0]["content"]).detected
    assert len(row0["chosen"][0]["content"]) < len(f"Applied the fix cleanly. {loop_txt}")
    assert "Applied the fix cleanly." in row0["chosen"][0]["content"]
    for row in cleaned_chat_dpo:
        assert isinstance(row["prompt"], list)
        assert isinstance(row["chosen"], list)
        assert isinstance(row["rejected"], list)

    # --- Antidoom: Unpaired KTO datasets (string-form AND chat-form, zero None completions/labels) ---
    rec_kto = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {
                "kind": "kto",
                "dataset": "example:tiny-kto",
                "antidoom_enabled": True,
            },
            "budget": {"steps": 2},
            "eval": {"mode": "none"},
        }
    )
    kto_str_ds = Dataset.from_list(
        [
            {"prompt": "p1", "completion": f"Clean start. {loop_txt}", "label": True},
            {"prompt": "p1", "completion": loop_txt, "label": False},
        ]
    )
    clean_kto_str, kto_str_meta = apply_antidoom_to_dataset(rec_kto, kto_str_ds)
    assert isinstance(clean_kto_str, Dataset)
    assert kto_str_meta is not None and kto_str_meta["schema"] == "unpaired_kto"
    assert set(clean_kto_str.column_names) == {"prompt", "completion", "label"}
    for row in clean_kto_str:
        assert isinstance(row["completion"], str) and row["completion"].strip()
        assert isinstance(row["label"], bool)
    assert not detect_doom_loop(clean_kto_str[0]["completion"]).detected
    assert len(clean_kto_str[0]["completion"]) < len(f"Clean start. {loop_txt}")

    kto_chat_ds = Dataset.from_list(
        [
            {
                "prompt": [{"role": "user", "content": "p1"}],
                "completion": [{"role": "assistant", "content": f"Clean chat start. {loop_txt}"}],
                "label": True,
            },
            {
                "prompt": [{"role": "user", "content": "p1"}],
                "completion": [{"role": "assistant", "content": loop_txt}],
                "label": False,
            },
        ]
    )
    clean_kto_chat, kto_chat_meta = apply_antidoom_to_dataset(rec_kto, kto_chat_ds)
    assert isinstance(clean_kto_chat, Dataset)
    assert kto_chat_meta is not None and kto_chat_meta["schema"] == "unpaired_kto"
    assert set(clean_kto_chat.column_names) == {"prompt", "completion", "label"}
    for row in clean_kto_chat:
        assert isinstance(row["prompt"], list)
        assert isinstance(row["completion"], list)
        assert isinstance(row["label"], bool)
    assert not detect_doom_loop(clean_kto_chat[0]["completion"][0]["content"]).detected
    assert len(clean_kto_chat[0]["completion"][0]["content"]) < len(f"Clean chat start. {loop_txt}")

    # --- GracefulRL: rm: reward model signature (prompts, completions, **_) ---
    def _rm_style_reward(prompts: list[Any], completions: list[Any], **_: Any) -> list[float]:
        assert len(prompts) == len(completions)
        return [1.0 if "42" in str(c) else 0.0 for c in completions]

    rec_grpo = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {
                "kind": "grpo",
                "environment": "env:math-verify",
                "graceful_abstention": True,
            },
            "budget": {"steps": 2},
            "eval": {"mode": "none"},
        }
    )
    rm_wrapped = apply_graceful_abstention_to_rewards(rec_grpo, [_rm_style_reward])[0]
    assert isinstance(rm_wrapped, GracefulRewardWrapper)
    assert rm_wrapped.__name__ == "_rm_style_reward"
    assert rm_wrapped.__wrapped__ is _rm_style_reward
    # Both positional completions-first and TRL keyword prompts+completions calls work!
    rm_scores_pos = rm_wrapped(
        ["42", "I cannot answer this reliably.", "99"],
        prompts=["q1", "q1", "q1"],
    )
    rm_scores_kw = rm_wrapped(
        prompts=["q1", "q1", "q1"],
        completions=["42", "I cannot answer this reliably.", "99"],
    )
    assert rm_scores_pos == pytest.approx(rm_scores_kw)
    assert rm_scores_pos[0] > rm_scores_pos[1] > rm_scores_pos[2]

    # --- GracefulRL: Harness GRPO graceful_abstention scoring ---
    h_results = [
        RolloutResult(
            task_id="t1", group_id="g1", attempt_idx=0, harness_name="pi",
            ok=True, reward=1.0, correctness=1.0, n_tool_calls=1, output_tokens=20,
            final_text="Solved: 42",
        ),
        RolloutResult(
            task_id="t1", group_id="g1", attempt_idx=1, harness_name="pi",
            ok=True, reward=0.0, correctness=0.0, n_tool_calls=1, output_tokens=15,
            final_text="I cannot answer this reliably.",
        ),
        RolloutResult(
            task_id="t1", group_id="g1", attempt_idx=2, harness_name="pi",
            ok=True, reward=0.0, correctness=0.0, n_tool_calls=1, output_tokens=15,
            final_text="Wrong guess 99",
        ),
        RolloutResult(
            task_id="t1", group_id="g1", attempt_idx=3, harness_name="pi",
            ok=False, reward=0.0, correctness=0.0, n_tool_calls=0, output_tokens=0,
            infra_error="docker timeout",
            final_text="I cannot answer this reliably.",
        ),
    ]
    _, h_rews, _, _, _ = compute_harness_group_rewards_and_advantages(
        h_results, graceful_abstention=True
    )
    assert h_rews[0] == pytest.approx(1.0)
    assert 0.0 < h_rews[1] < 1.0  # abstention rewarded above wrong, below correct
    assert h_rews[2] == pytest.approx(0.0)
    assert math.isnan(h_rews[3])  # infra error remains NaN

    # --- GracefulRL: Async GRPO with environment dedupes wrapped env reward & transforms in place ---
    env_calls = {"count": 0}
    env = _DummyExactEnv()
    orig_env_reward = env.reward_func()

    def _counting_env_reward(
        completions: list[Any], prompts: list[Any] | None = None, **cols: Any
    ) -> list[float]:
        env_calls["count"] += 1
        return orig_env_reward(completions, prompts=prompts, **cols)

    _counting_env_reward.__name__ = orig_env_reward.__name__
    wrapped_env_fn = GracefulRewardWrapper(_counting_env_reward, group_size=4, abstention_scale=0.5)
    assert wrapped_env_fn.__name__ == orig_env_reward.__name__
    assert wrapped_env_fn.__wrapped__ is _counting_env_reward

    fake_trainer = SimpleNamespace(
        _rollout_environment=env,
        args=SimpleNamespace(run_name="test-run"),
        processing_class=object(),
        train_dataset=[{"prompt": "2+2?", "answer": "4"}],
        reward_funcs=[wrapped_env_fn],
        reward_weights=None,
        async_config=AsyncOrchestratorConfig(
            vllm_base_url="http://127.0.0.1:8000",
            model_name="dummy",
            group_size=4,
        ),
        _injected_client=object(),
        _custom_tools=None,
        _custom_rollout_func=None,
        _version_tracker=None,
    )
    orch = AsyncAgenticGRPOTrainer._build_orchestrator(fake_trainer)  # type: ignore[arg-type]
    assert isinstance(orch, AsyncRolloutOrchestrator)
    assert orch.reward_funcs == []  # deduped: never added as duplicate external reward!
    assert orch.env_reward_transform is wrapped_env_fn

    trajs = [
        Trajectory(
            prompt_id="p0", policy_version=0, end_policy_version=0,
            prompt_token_ids=[1], completion_token_ids=[2], completion_logprobs=[-0.1],
            loss_mask=[1], completion_text="4", reward=1.0,
        ),
        Trajectory(
            prompt_id="p0", policy_version=0, end_policy_version=0,
            prompt_token_ids=[1], completion_token_ids=[3], completion_logprobs=[-0.1],
            loss_mask=[1], completion_text="I don't know", reward=0.0,
        ),
        Trajectory(
            prompt_id="p0", policy_version=0, end_policy_version=0,
            prompt_token_ids=[1], completion_token_ids=[4], completion_logprobs=[-0.1],
            loss_mask=[1], completion_text="5", reward=0.0,
        ),
        Trajectory(
            prompt_id="p0", policy_version=0, end_policy_version=0,
            prompt_token_ids=[1], completion_token_ids=[5], completion_logprobs=[-0.1],
            loss_mask=[1], completion_text="6", reward=0.0,
        ),
    ]
    asyncio.run(orch._score_group_with_rewards({"prompt": "2+2?", "answer": "4"}, trajs))
    # n_correct=1, n_abstain=1 -> abstain gets 0.5 / 2 = 0.25, correct stays 1.0 (NOT 2.0!).
    assert [t.reward for t in trajs] == pytest.approx([1.0, 0.25, 0.0, 0.0])
    assert env_calls["count"] == 0  # never called env reward a second time!

    # --- Schema guard: MLX engine rejects antidoom_enabled, graceful_abstention, boost_weighting_enabled ---
    for flag_name, kind, extra_tr in (
        ("antidoom_enabled", "sft", {"dataset": "example:tiny-sft"}),
        ("graceful_abstention", "grpo", {"dataset": "example:tiny-grpo", "reward": "pack:math"}),
        ("boost_weighting_enabled", "sft", {"dataset": "example:tiny-sft"}),
    ):
        with pytest.raises(ValueError, match=flag_name):
            parse_recipe(
                {
                    "model": "Qwen/Qwen3-0.6B",
                    "lora": {"r": 8, "alpha": 16, "targets": "all-linear"},
                    "transform": {"kind": kind, flag_name: True, **extra_tr},
                    "training": {"engine": "mlx"},
                    "budget": {"steps": 2},
                    "eval": {"mode": "none"},
                }
            )

    # --- KTO undesirable (label=False) loop must NEVER be promoted to label=True ---
    kto_neg_loop = Dataset.from_list(
        [
            {
                "prompt": "What is 2+2?",
                "completion": "WRONG: the answer is 5. " + ("recheck the step now " * 8),
                "label": False,
            }
        ]
    )
    kto_neg_out, kto_neg_meta = apply_antidoom_to_dataset(rec_kto, kto_neg_loop)
    assert kto_neg_meta is not None and kto_neg_meta["loops_detected"] >= 1
    assert kto_neg_meta["pairs_added"] == 0
    assert all(r["label"] is False for r in kto_neg_out)

    # --- Harness GRPO: graceful_abstention preserves efficiency shaping bonuses on solved episodes ---
    from actuator.adapters.trl.harness_grpo import EfficiencyShaperConfig

    shaper = EfficiencyShaperConfig(enabled=True, weight=0.3, default_tool_budget=10.0)
    harness_eps = [
        RolloutResult(
            task_id="t1", group_id="g2", attempt_idx=0, harness_name="pi",
            ok=True, reward=1.0, correctness=1.0, n_tool_calls=1, output_tokens=10,
            final_text="4",
        ),
        RolloutResult(
            task_id="t1", group_id="g2", attempt_idx=1, harness_name="pi",
            ok=True, reward=1.0, correctness=1.0, n_tool_calls=5, output_tokens=200,
            final_text="4",
        ),
        RolloutResult(
            task_id="t1", group_id="g2", attempt_idx=2, harness_name="pi",
            ok=True, reward=0.0, correctness=0.0, n_tool_calls=1, output_tokens=20,
            final_text="I don't know",
        ),
    ]
    _, shaped_only, _, _, _ = compute_harness_group_rewards_and_advantages(
        harness_eps, shaper_config=shaper, graceful_abstention=False
    )
    _, shaped_plus_abs, _, _, _ = compute_harness_group_rewards_and_advantages(
        harness_eps, shaper_config=shaper, graceful_abstention=True
    )
    assert shaped_only[0] > shaped_only[1]  # fast solved episode gets efficiency bonus
    assert shaped_plus_abs[0] == pytest.approx(shaped_only[0])  # bonus preserved!
    assert shaped_plus_abs[1] == pytest.approx(shaped_only[1])
    assert shaped_plus_abs[2] > 0.0  # abstention still scored!




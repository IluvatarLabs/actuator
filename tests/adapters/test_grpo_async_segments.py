"""High-signal invariant tests for Segment-Wise GRPO."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("transformers")
pytest.importorskip("datasets")

from datasets import Dataset
from transformers import PreTrainedTokenizer, Qwen2Config, Qwen2ForCausalLM
from trl import GRPOConfig

from actuator.adapters.trl.async_grpo import (
    AdvRangeGate,
    AsyncAgenticGRPOTrainer,
    AsyncOrchestratorConfig,
    AsyncRolloutOrchestrator,
    AsyncVLLMInferenceClient,
    OffPolicyLossConfig,
    Trajectory,
    _collate_trajectories,
    _tokenize_observation,
    _tokenize_prompt,
    assign_segment_token_weights,
    compute_group_advantages,
    compute_off_policy_loss,
)
from actuator.probes.envs.base import EnvironmentTask, RolloutEnvironment, StepResult
from tests.adapters.test_grpo_async import (
    _make_vllm_choice,
    _MiniTokenizer,
    _MockVLLMServer,
)

# ---------------------------------------------------------------------------
# Minimal Qwen-style chat-template tokenizer (offline, deterministic)
# ---------------------------------------------------------------------------


class _QwenStyleChatTokenizer(PreTrainedTokenizer):
    """Offline byte tokenizer with explicit ChatML <|im_start|>/<|im_end|> special tokens."""

    IM_START = "<|im_start|>"
    IM_END = "<|im_end|>"

    def __init__(self) -> None:
        self._vocab = {
            "<pad>": 0,
            self.IM_END: 1,
            self.IM_START: 2,
            **{chr(i): i for i in range(3, 256)},
        }
        self._id_to_tok = {v: k for k, v in self._vocab.items()}
        super().__init__(
            pad_token="<pad>",
            eos_token=self.IM_END,
            additional_special_tokens=[self.IM_START],
            padding_side="left",
        )
        self.chat_template = "chatml"

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def _tokenize(self, text: str, **_: Any) -> list[str]:
        return [chr(min(255, max(3, b))) for b in text.encode("utf-8", errors="replace")]

    def _convert_token_to_id(self, token: str) -> int:
        return self._vocab.get(token, 3)

    def _convert_id_to_token(self, index: int) -> str:
        return self._id_to_tok.get(index, "?")

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return "".join(tokens)

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None) -> tuple[str]:
        path = Path(save_directory) / f"{filename_prefix or ''}vocab.json"
        path.write_text("{}", encoding="utf-8")
        return (str(path),)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        **_: Any,
    ) -> Any:
        parts = [f"{self.IM_START}{m['role']}\n{m['content']}{self.IM_END}\n" for m in messages]
        if add_generation_prompt:
            parts.append(f"{self.IM_START}assistant\n")
        rendered = "".join(parts)
        return self.encode(rendered, add_special_tokens=False) if tokenize else rendered


# ---------------------------------------------------------------------------
# 1. Context-reset multi-segment splitting, initial_messages, and safety caps
# ---------------------------------------------------------------------------


class _CompactingTestEnv(RolloutEnvironment):
    name = "test-compacting"
    multi_turn = True
    max_turns = 16

    def __init__(self, *, infinite_resets: bool = False) -> None:
        self.infinite_resets = infinite_resets
        self.scored_count = 0

    def tasks(self) -> list[EnvironmentTask]:
        return [EnvironmentTask(prompt="FALLBACK_PROMPT", task_id="seg_task")]

    def reset(self, task: Any) -> dict[str, Any]:
        return {
            "task": task,
            "step": 0,
            "initial_messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "CHUNK_0"},
            ],
        }

    def step(self, state: dict[str, Any], response: str, tool_calls: Any = None) -> StepResult:
        state["step"] += 1
        step_idx = state["step"]
        if self.infinite_resets:
            return StepResult(
                observation="",
                reward=0.0,
                done=False,
                info={
                    "turn_role": "compaction",
                    "context_reset": [
                        {"role": "system", "content": "SYS"},
                        {"role": "user", "content": f"LOOP_{step_idx}"},
                    ],
                },
            )
        if step_idx == 1:
            return StepResult(
                observation="CHECKPOINT_NOW",
                reward=0.0,
                done=False,
                info={"turn_role": "action", "observation_role": "user"},
            )
        if step_idx == 2:
            return StepResult(
                observation="",
                reward=0.0,
                done=False,
                info={
                    "turn_role": "compaction",
                    "context_reset": [
                        {"role": "system", "content": "SYS"},
                        {"role": "user", "content": f"HANDOFF:{response}|CHUNK_1"},
                    ],
                    "compaction_event": {"protocol": "eocc_checkpoint", "format_valid": True},
                },
            )
        reward = 1.0 if "GOOD_FINAL" in response else 0.0
        return StepResult(observation="", reward=reward, done=True, info={"turn_role": "action"})

    def score(self, state: dict[str, Any], completion: Any, task: Any = None) -> float:
        self.scored_count += 1
        return 0.25


def test_context_reset_splits_segments_with_exact_prefixes_and_safety_cap() -> None:
    tok = _QwenStyleChatTokenizer()
    env = _CompactingTestEnv()
    seen_prompts: list[list[int]] = []
    final_turn = {"n": 0}
    lock = threading.Lock()

    def _choice_with_eos(prompt_ids: list[int], text: str, lp: float) -> dict[str, Any]:
        tok_ids = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
        return {
            "prompt_token_ids": list(prompt_ids),
            "token_ids": tok_ids,
            "text": text,
            "finish_reason": "stop",
            "logprobs": {
                "tokens": [f"token_id:{t}" for t in tok_ids],
                "token_logprobs": [lp] * len(tok_ids),
            },
        }

    def responder(body: dict[str, Any], _seq: int) -> list[dict[str, Any]]:
        prompt_ids = list(body["prompt"])
        with lock:
            seen_prompts.append(prompt_ids)
        decoded = tok.decode(prompt_ids)
        # Verify initial_messages overrode row["prompt"] ("FALLBACK_PROMPT")!
        assert "FALLBACK_PROMPT" not in decoded
        if "HANDOFF:" in decoded:
            with lock:
                final_turn["n"] += 1
                idx = final_turn["n"]
            reply = "GOOD_FINAL" if idx % 2 == 0 else "BAD_FINAL"
            return [_choice_with_eos(prompt_ids, reply, -0.15)]
        if "CHECKPOINT_NOW" in decoded:
            return [_choice_with_eos(prompt_ids, "SUMMARY_ALPHA", -0.25)]
        return [_choice_with_eos(prompt_ids, "ACK_0", -0.35)]

    with _MockVLLMServer(responder) as server:
        cfg = AsyncOrchestratorConfig(
            vllm_base_url=server.base_url,
            group_size=2,
            groups_per_batch=1,
            max_turns=8,
            max_segment_tokens=512,
            max_turn_tokens=64,
            segment_credit_mode="episode_token_norm",
            compaction_token_weight=0.5,
        )
        orch = AsyncRolloutOrchestrator(
            config=cfg,
            tokenizer=tok,
            prompt_rows=[{"prompt": "FALLBACK_PROMPT", "task_id": "seg_task"}],
            environment=env,
        )
        batch = asyncio.run(orch.collect_batch())

    # 2 episodes x 2 segments = 4 trajectories; rollouts_completed counts 2 episodes.
    assert len(batch.trajectories) == 4
    assert orch.metrics.rollouts_completed == 2
    by_ep: dict[str, list[Trajectory]] = {}
    for traj in batch.trajectories:
        by_ep.setdefault(traj.episode_id, []).append(traj)
    assert len(by_ep) == 2

    expected_p0 = _tokenize_prompt(
        tok, [{"role": "system", "content": "SYS"}, {"role": "user", "content": "CHUNK_0"}]
    )
    expected_p1 = _tokenize_prompt(
        tok,
        [{"role": "system", "content": "SYS"}, {"role": "user", "content": "HANDOFF:SUMMARY_ALPHA|CHUNK_1"}],
    )
    for ep_segs in by_ep.values():
        ep_segs.sort(key=lambda t: t.segment_index)
        assert [s.segment_index for s in ep_segs] == [0, 1]
        assert all(s.num_segments == 2 for s in ep_segs)
        assert ep_segs[0].reward == ep_segs[1].reward
        assert ep_segs[0].advantage == pytest.approx(ep_segs[1].advantage)

        seg0, seg1 = ep_segs
        assert seg0.prompt_token_ids == expected_p0
        assert seg1.prompt_token_ids == expected_p1
        assert seg0.segment_role == "mixed"  # action turn + compaction turn
        assert seg1.segment_role == "action"
        assert seg0.token_roles is not None
        assert 1 in seg0.token_roles and 2 in seg0.token_roles and 0 in seg0.token_roles
        assert len(seg0.completion_token_ids) == len(seg0.completion_logprobs) == len(seg0.loss_mask)
        assert seg0.token_weights is not None and seg1.token_weights is not None
        # Zero prefix corruption: every vLLM turn prompt equals exact segment prompt or exact prefix!
        full_seg0 = seg0.prompt_token_ids + seg0.completion_token_ids
        assert expected_p0 in seen_prompts
        assert expected_p1 in seen_prompts
        # Turn 2 of seg0 conditioned on exact prefix of full_seg0 before SUMMARY_ALPHA tokens.
        summary_len = len(tok.encode("SUMMARY_ALPHA", add_special_tokens=False)) + 1
        assert full_seg0[:-summary_len] in seen_prompts

    # Verify max_segments_per_episode safety cap stops infinite compaction loops and scores.
    inf_env = _CompactingTestEnv(infinite_resets=True)
    with _MockVLLMServer(
        lambda body, _seq: [_choice_with_eos(body["prompt"], "LOOP_SUMMARY", -0.2)]
    ) as server:
        cfg = AsyncOrchestratorConfig(
            vllm_base_url=server.base_url,
            group_size=1,
            groups_per_batch=1,
            max_turns=10,
            max_segments_per_episode=3,
            adv_gate=AdvRangeGate(enabled=False),
        )
        orch = AsyncRolloutOrchestrator(
            config=cfg,
            tokenizer=tok,
            prompt_rows=[{"prompt": "FALLBACK_PROMPT"}],
            environment=inf_env,
        )
        ep_segs = asyncio.run(orch._run_single_episode({"prompt": "FALLBACK_PROMPT"}, "p", asyncio.Semaphore(1)))

    assert len(ep_segs) == 3
    assert all(s.num_segments == 3 and s.reward == 0.25 for s in ep_segs)
    assert inf_env.scored_count == 1


# ---------------------------------------------------------------------------
# 2. Episode-level advantages & AdvRangeGate invariance across unequal segments
# ---------------------------------------------------------------------------


def _seg(
    ep_id: str,
    seg_idx: int,
    num_segs: int,
    reward: float,
    *,
    n_act: int = 4,
    n_cmp: int = 0,
    n_obs: int = 0,
    error: str | None = None,
) -> Trajectory:
    c_ids = list(range(10, 10 + n_act + n_obs + n_cmp))
    lps = [-0.2] * n_act + [0.0] * n_obs + [-0.3] * n_cmp
    mask = [1] * n_act + [0] * n_obs + [1] * n_cmp
    roles = [1] * n_act + [0] * n_obs + [2] * n_cmp
    seg_role = "compaction" if (n_cmp and not n_act) else ("action" if (n_act and not n_cmp) else "mixed")
    return Trajectory(
        prompt_id="p0",
        policy_version=0,
        end_policy_version=0,
        prompt_token_ids=[1, 2],
        completion_token_ids=c_ids,
        completion_logprobs=lps,
        loss_mask=mask,
        completion_text="x",
        reward=reward,
        error=error,
        episode_id=ep_id,
        segment_index=seg_idx,
        num_segments=num_segs,
        segment_role=seg_role,  # type: ignore[arg-type]
        token_roles=roles,
    )


def test_episode_advantages_and_adv_range_gate_invariant_to_segment_counts() -> None:
    # Episode A has 1 segment (reward=1.0), Episode B has 4 segments (reward=0.0),
    # Episode C failed (excluded from baseline).
    ep_a = [_seg("epA", 0, 1, 1.0)]
    ep_b = [_seg("epB", i, 4, 0.0) for i in range(4)]
    ep_c = [_seg("epC", 0, 2, float("nan"), error="boom"), _seg("epC", 1, 2, float("nan"), error="boom")]
    group = ep_a + ep_b + ep_c

    advs = compute_group_advantages(group)
    # Strict 2-episode symmetry: mean=0.5, std=0.5 -> +1.0 vs -1.0 (NOT skewed by 4 segments!).
    assert advs[0] == pytest.approx(1.0, abs=1e-4)
    for idx in range(1, 5):
        assert advs[idx] == pytest.approx(-1.0, abs=1e-4)
    assert advs[5] == 0.0 and advs[6] == 0.0

    gate = AdvRangeGate(enabled=True)
    assert gate.admit(group) is True

    # Single episode split into 4 segments MUST be rejected as zero-variance!
    single_ep_4_segs = [_seg("only_ep", i, 4, 1.0) for i in range(4)]
    compute_group_advantages(single_ep_4_segs)
    assert all(t.advantage == 0.0 for t in single_ep_4_segs)
    assert gate.admit(single_ep_4_segs) is False


# ---------------------------------------------------------------------------
# 3. Credit assignment math & weighted off-policy loss equivalence
# ---------------------------------------------------------------------------


def test_assign_segment_token_weights_episode_norm_and_foldact_split() -> None:
    # Episode 1: 1 segment, 10 action tokens (+ 2 non-trainable obs tokens).
    # Episode 2: 2 segments, 30 action tokens + 10 compaction tokens (total 40 trainable).
    ep1 = _seg("e1", 0, 1, 1.0, n_act=10, n_obs=2, n_cmp=0)
    ep2_s0 = _seg("e2", 0, 2, 0.0, n_act=20, n_obs=2, n_cmp=10)
    ep2_s1 = _seg("e2", 1, 2, 0.0, n_act=10, n_obs=0, n_cmp=0)
    batch = [ep1, ep2_s0, ep2_s1]

    assign_segment_token_weights(batch, mode="episode_token_norm", compaction_weight=0.5)
    active_ws = [w for t in batch for w, m in zip(t.token_weights or [], t.loss_mask, strict=True) if m]
    inactive_ws = [w for t in batch for w, m in zip(t.token_weights or [], t.loss_mask, strict=True) if not m]
    assert sum(active_ws) / len(active_ws) == pytest.approx(1.0, abs=1e-6)
    assert all(w == 0.0 for w in inactive_ws)
    # Within ep2, compaction weight is exactly 0.5x action weight; ep1 action is 4.0x ep2 action (40/10).
    assert ep2_s0.token_weights is not None and ep1.token_weights is not None
    w_e1_act = ep1.token_weights[0]
    w_e2_act = ep2_s0.token_weights[0]
    w_e2_cmp = ep2_s0.token_weights[-1]
    assert w_e2_cmp / w_e2_act == pytest.approx(0.5, abs=1e-6)
    assert w_e1_act / w_e2_act == pytest.approx(4.0, abs=1e-6)

    # FoldAct split: ep2 compaction share == alpha (0.35), action share == 0.65;
    # single-role ep1 falls back to 1/N_e with equal total episode weight!
    assign_segment_token_weights(batch, mode="foldact_split", foldact_alpha=0.35)
    active_ws = [w for t in batch for w, m in zip(t.token_weights or [], t.loss_mask, strict=True) if m]
    assert sum(active_ws) / len(active_ws) == pytest.approx(1.0, abs=1e-6)
    ep1_sum = sum(ep1.token_weights or [])
    ep2_act_sum = sum(
        w
        for t in (ep2_s0, ep2_s1)
        for w, r in zip(t.token_weights or [], t.token_roles or [], strict=True)
        if r == 1
    )
    ep2_cmp_sum = sum(
        w
        for t in (ep2_s0, ep2_s1)
        for w, r in zip(t.token_weights or [], t.token_roles or [], strict=True)
        if r == 2
    )
    assert ep2_cmp_sum / (ep2_act_sum + ep2_cmp_sum) == pytest.approx(0.35, abs=1e-6)
    assert ep1_sum == pytest.approx(ep2_act_sum + ep2_cmp_sum, abs=1e-6)

    # Uniform resets token_weights to None.
    assign_segment_token_weights(batch, mode="uniform")
    assert all(t.token_weights is None for t in batch)


@pytest.mark.parametrize("loss_type", ["icepop", "ipo", "ppo", "cispo"])
def test_compute_off_policy_loss_uniform_weights_exact_equivalence_and_microbatch_scaling(
    loss_type: str,
) -> None:
    cfg = OffPolicyLossConfig(loss_type=loss_type, ratio_low=0.5, ratio_high=1.5, ipo_eps=0.2, beta=0.05)  # type: ignore[arg-type]
    i_lp = torch.tensor([[-0.5, -0.9, -0.6, -0.4], [-0.7, -0.8, -0.5, -0.3]])
    ref_lp = torch.tensor([[-0.6, -1.0, -0.7, -0.5], [-0.8, -0.9, -0.6, -0.4]])
    adv = torch.tensor([1.0, -1.0])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])

    t1 = torch.tensor([[-0.5, -1.0, -0.55, -0.4], [-0.65, -0.85, -0.5, -0.3]], requires_grad=True)
    t2 = t1.detach().clone().requires_grad_(True)
    loss_unw, _ = compute_off_policy_loss(t1, i_lp, adv, mask, cfg, ref_logprobs=ref_lp)
    loss_w1, _ = compute_off_policy_loss(
        t2, i_lp, adv, mask, cfg, ref_logprobs=ref_lp, token_weights=torch.ones_like(t2)
    )
    torch.testing.assert_close(loss_w1, loss_unw, rtol=1e-6, atol=1e-6)
    loss_unw.backward()
    loss_w1.backward()
    assert t1.grad is not None and t2.grad is not None
    torch.testing.assert_close(t2.grad, t1.grad, rtol=1e-6, atol=1e-6)

    # Verify non-uniform weights with B=1 microbatch weight_normalizer matches full-batch loss!
    cfg_no_kl = OffPolicyLossConfig(loss_type=loss_type, ratio_low=0.5, ratio_high=1.5, ipo_eps=0.2, beta=0.0)  # type: ignore[arg-type]
    weights = torch.tensor([[2.0, 2.0, 0.5, 0.0], [0.5, 0.5, 0.0, 0.0]])
    t_full = t1.detach().clone().requires_grad_(True)
    full_loss, _ = compute_off_policy_loss(t_full, i_lp, adv, mask, cfg_no_kl, token_weights=weights)
    full_loss.backward()

    total_w = (weights * mask).sum()
    t_mb = t1.detach().clone().requires_grad_(True)
    mb_losses = []
    for row_idx in range(2):
        mb_loss, _ = compute_off_policy_loss(
            t_mb[row_idx : row_idx + 1],
            i_lp[row_idx : row_idx + 1],
            adv[row_idx : row_idx + 1],
            mask[row_idx : row_idx + 1],
            cfg_no_kl,
            token_weights=weights[row_idx : row_idx + 1],
            weight_normalizer=total_w / 2.0,
        )
        mb_losses.append(mb_loss / 2.0)
    sum(mb_losses).backward()
    assert t_full.grad is not None and t_mb.grad is not None
    torch.testing.assert_close(t_mb.grad, t_full.grad, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Chat-turn observation tokenization (Qwen ChatML exact match + _MiniTokenizer fallback)
# ---------------------------------------------------------------------------


def test_tokenize_observation_chat_template_exact_and_plain_tokenizer_fallback() -> None:
    chat_tok = _QwenStyleChatTokenizer()
    msgs0 = [{"role": "system", "content": "S"}, {"role": "user", "content": "Hi"}]
    p0 = _tokenize_prompt(chat_tok, msgs0)
    asst_body = chat_tok.encode("Hello!", add_special_tokens=False)
    asst_with_eos = asst_body + [chat_tok.eos_token_id]

    # Case A: assistant ended with <|im_end|> -> deduplicated, exact match to full 2-turn template!
    obs_ids = _tokenize_observation(
        chat_tok,
        "OBS_NEXT",
        role="user",
        prev_token_ids=asst_with_eos,
        messages_before=msgs0 + [{"role": "assistant", "content": "Hello!"}],
    )
    full_expected = chat_tok.apply_chat_template(
        msgs0 + [{"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "OBS_NEXT"}],
        tokenize=True,
        add_generation_prompt=True,
    )
    assert p0 + asst_with_eos + obs_ids == full_expected

    # Case B: truncated assistant turn (missing <|im_end|>) -> <|im_end|> prepended to close cleanly!
    obs_ids_trunc = _tokenize_observation(
        chat_tok,
        "OBS_NEXT",
        role="user",
        prev_token_ids=asst_body,
        messages_before=msgs0 + [{"role": "assistant", "content": "Hello!"}],
    )
    assert obs_ids_trunc[0] == chat_tok.eos_token_id
    assert p0 + asst_body + obs_ids_trunc == full_expected

    # Case C: plain _MiniTokenizer (no chat_template) stays on exact \n{obs}\n path!
    mini = _MiniTokenizer()
    assert _tokenize_observation(mini, "PAYLOAD") == mini.encode("\nPAYLOAD\n", add_special_tokens=False)
    assert _tokenize_observation(
        mini, "PAYLOAD", role="user", prev_token_ids=[65], messages_before=msgs0
    ) == mini.encode("\nPAYLOAD\n", add_special_tokens=False)


# ---------------------------------------------------------------------------
# 5. set_model hot-swap, on_weight_sync hook, & B=1 segmented training step
# ---------------------------------------------------------------------------


def test_vllm_client_set_model_and_on_weight_sync_hook_with_pause() -> None:
    tok = _MiniTokenizer()
    seen_models: list[str] = []

    def responder(body: dict[str, Any], _seq: int) -> list[dict[str, Any]]:
        seen_models.append(str(body.get("model")))
        return [_make_vllm_choice(body["prompt"], "OK", tok)]

    with _MockVLLMServer(responder) as server:
        client = AsyncVLLMInferenceClient(server.base_url, tokenizer=tok)
        asyncio.run(client.generate([65, 66], max_tokens=4))
        assert seen_models[-1] == "mock-vllm-model"

        client.set_model("lora_step_4")
        assert client.model == "lora_step_4"
        asyncio.run(client.generate([65, 66], max_tokens=4))
        assert seen_models[-1] == "lora_step_4"

        # Verify on_weight_sync runs inside pause_for_weight_sync() even when vllm_generation is None!
        orch = AsyncRolloutOrchestrator(
            config=AsyncOrchestratorConfig(vllm_base_url=server.base_url, group_size=2),
            tokenizer=tok,
            prompt_rows=[{"prompt": "hi"}],
            inference_client=client,
        )
        sync_events: list[tuple[int, bool]] = []

        def on_sync(step: int) -> None:
            sync_events.append((step, orch._sync_pause_event.is_set()))
            client.set_model(f"lora_step_{step}")

        trainer = AsyncAgenticGRPOTrainer.__new__(AsyncAgenticGRPOTrainer)
        trainer.async_config = AsyncOrchestratorConfig(weight_sync_interval=2)
        trainer.state = SimpleNamespace(global_step=2)
        trainer._last_synced_step = 0
        trainer.vllm_generation = None
        trainer._on_weight_sync = on_sync
        trainer._orchestrator = orch
        trainer._pending_sync_future = None

        trainer._maybe_sync_weights_to_vllm()
        assert sync_events == [(2, False)]  # pause event was cleared during sync!
        assert orch._sync_pause_event.is_set() is True  # resumed after sync!
        assert orch.version_tracker.version == 2
        assert client.model == "lora_step_2"


def test_segmented_b1_trainer_step_with_zero_weight_shard_padding(tmp_path: Path) -> None:
    tok = _QwenStyleChatTokenizer()
    lm_cfg = Qwen2Config(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    model = Qwen2ForCausalLM(lm_cfg)
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    env = _CompactingTestEnv()
    ds = Dataset.from_list([{"prompt": "FALLBACK", "task_id": "t0"}] * 4)

    turn_n = {"n": 0}
    lock = threading.Lock()

    def _choice(prompt_ids: list[int], text: str) -> dict[str, Any]:
        tok_ids = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
        return {
            "prompt_token_ids": list(prompt_ids),
            "token_ids": tok_ids,
            "text": text,
            "finish_reason": "stop",
            "logprobs": {
                "tokens": [f"token_id:{t}" for t in tok_ids],
                "token_logprobs": [-5.545] * len(tok_ids),
            },
        }

    def responder(body: dict[str, Any], _seq: int) -> list[dict[str, Any]]:
        decoded = tok.decode(body["prompt"])
        if "HANDOFF:" in decoded:
            with lock:
                turn_n["n"] += 1
                idx = turn_n["n"]
            return [_choice(body["prompt"], "GOOD_FINAL" if idx % 2 == 0 else "BAD_FINAL")]
        if "CHECKPOINT_NOW" in decoded:
            return [_choice(body["prompt"], "SUM_1")]
        return [_choice(body["prompt"], "ACT_0")]

    # Collate check on token_weights tensor shape & default values.
    collated = _collate_trajectories([_seg("e", 0, 1, 1.0, n_act=3, n_obs=1)], pad_token_id=0, device=torch.device("cpu"))
    assert collated["token_weights"].tolist() == [[1.0, 1.0, 1.0, 0.0]]

    sync_steps: list[int] = []
    with _MockVLLMServer(responder) as server:
        # 2 episodes x 2 segments = 4 segments; steps_per_generation=6 -> padded to 6 with 2 zero-weight dummies!
        args = GRPOConfig(
            output_dir=str(tmp_path / "seg_out"),
            max_steps=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=6,
            steps_per_generation=6,
            num_generations=2,
            max_completion_length=64,
            learning_rate=1e-2,
            logging_steps=1,
            report_to=[],
            use_cpu=True,
            bf16=False,
            fp16=False,
            save_strategy="no",
            use_vllm=False,
        )
        async_cfg = AsyncOrchestratorConfig(
            vllm_base_url=server.base_url,
            group_size=2,
            groups_per_batch=1,
            max_turns=8,
            max_segment_tokens=256,
            max_turn_tokens=32,
            segment_credit_mode="foldact_split",
            foldact_compaction_alpha=0.35,
            off_policy_loss=OffPolicyLossConfig(loss_type="icepop", ratio_low=0.1, ratio_high=10.0),
        )
        trainer = AsyncAgenticGRPOTrainer(
            model=model,
            reward_funcs=[env.reward_func()],
            args=args,
            train_dataset=ds,
            processing_class=tok,
            async_config=async_cfg,
            rollout_environment=env,
            on_weight_sync=sync_steps.append,
        )
        trainer.train()

    assert trainer.state.global_step == 1
    assert any(not torch.equal(before[k], p.detach()) for k, p in model.named_parameters())
    assert all(torch.isfinite(p).all() for p in model.parameters())


# ---------------------------------------------------------------------------
# 6. Multi-segment B=1 enforcement, chunked ref pass, & gradient equivalence
# ---------------------------------------------------------------------------


class _SixSegmentEnv(RolloutEnvironment):
    """Emits 6 segments per episode with varying prompt lengths (forces chunk_size=3)."""

    name = "test-six-segments"
    multi_turn = True
    max_turns = 16

    def tasks(self) -> list[EnvironmentTask]:
        return [EnvironmentTask(prompt="P", task_id="six_seg")]

    def reset(self, task: Any) -> dict[str, Any]:
        return {
            "task": task,
            "seg": 0,
            "initial_messages": [{"role": "user", "content": "PART_ZERO"}],
        }

    def step(self, state: dict[str, Any], response: str, tool_calls: Any = None) -> StepResult:
        state["seg"] += 1
        seg = state["seg"]
        if seg < 6:
            # Distinct prompt lengths across segments to verify zero left-padding at B=1.
            pad_txt = "X" * (seg * 5)
            return StepResult(
                observation="",
                reward=0.0,
                done=False,
                info={
                    "turn_role": "compaction",
                    "context_reset": [{"role": "user", "content": f"PART_{seg}_{pad_txt}"}],
                },
            )
        reward = 1.0 if "WIN" in response else 0.0
        return StepResult(observation="", reward=reward, done=True, info={"turn_role": "action"})

    def score(self, state: dict[str, Any], completion: Any, task: Any = None) -> float:
        return 0.0


def test_multisegment_enforces_b1_zero_left_padding_and_gradient_equivalence(
    tmp_path: Path,
) -> None:
    tok = _QwenStyleChatTokenizer()
    torch.manual_seed(7)
    lm_cfg = Qwen2Config(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    model = Qwen2ForCausalLM(lm_cfg)
    ref_model = Qwen2ForCausalLM(lm_cfg)
    ref_model.load_state_dict(model.state_dict())

    seen_batch_sizes: list[int] = []
    seen_left_pad_flags: list[bool] = []

    def _record_forward_hook(
        _mod: Any, _args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        inp = kwargs.get("input_ids")
        attn = kwargs.get("attention_mask")
        if inp is not None:
            seen_batch_sizes.append(int(inp.size(0)))
        if attn is not None and attn.size(1) > 1:
            real = attn.bool()
            seen_left_pad_flags.append(bool((real[:, 1:] & ~real[:, :-1]).any().item()))

    h_pol = model.register_forward_pre_hook(_record_forward_hook, with_kwargs=True)
    h_ref = ref_model.register_forward_pre_hook(_record_forward_hook, with_kwargs=True)

    env = _SixSegmentEnv()
    ds = Dataset.from_list([{"prompt": "P", "task_id": "six_seg"}] * 4)
    final_cnt = {"n": 0}
    lock = threading.Lock()

    def _choice(prompt_ids: list[int], text: str) -> dict[str, Any]:
        tok_ids = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
        return {
            "prompt_token_ids": list(prompt_ids),
            "token_ids": tok_ids,
            "text": text,
            "finish_reason": "stop",
            "logprobs": {
                "tokens": [f"token_id:{t}" for t in tok_ids],
                "token_logprobs": [-5.545] * len(tok_ids),
            },
        }

    def responder(body: dict[str, Any], _seq: int) -> list[dict[str, Any]]:
        decoded = tok.decode(body["prompt"])
        if "PART_5_" in decoded:
            with lock:
                final_cnt["n"] += 1
                idx = final_cnt["n"]
            return [_choice(body["prompt"], "WIN_FINAL" if idx % 2 == 0 else "LOSE_FINAL")]
        return [_choice(body["prompt"], "HANDOFF")]

    try:
        with _MockVLLMServer(responder) as server:
            # 2 episodes x 6 segments = 12 segments; steps_per_generation=4 -> chunk_size=3!
            args = GRPOConfig(
                output_dir=str(tmp_path / "m1_out"),
                max_steps=1,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=4,
                steps_per_generation=4,
                num_generations=2,
                max_completion_length=32,
                learning_rate=1e-2,
                beta=0.0,
                logging_steps=1,
                report_to=[],
                use_cpu=True,
                bf16=False,
                fp16=False,
                save_strategy="no",
                use_vllm=False,
            )
            async_cfg = AsyncOrchestratorConfig(
                vllm_base_url=server.base_url,
                group_size=2,
                groups_per_batch=1,
                max_turns=12,
                max_segment_tokens=256,
                max_turn_tokens=32,
                max_segments_per_episode=8,
                segment_credit_mode="episode_token_norm",
                off_policy_loss=OffPolicyLossConfig(
                    loss_type="icepop", ratio_low=0.1, ratio_high=10.0, beta=0.05
                ),
            )
            trainer = AsyncAgenticGRPOTrainer(
                model=model,
                reward_funcs=[env.reward_func()],
                args=args,
                train_dataset=ds,
                processing_class=tok,
                async_config=async_cfg,
                rollout_environment=env,
            )
            trainer.beta = 0.05
            trainer.ref_model = ref_model
            trainer.train()
    finally:
        h_pol.remove()
        h_ref.remove()

    # 12 ref passes + 12 policy passes = 24 forward passes, EVERY SINGLE ONE at B=1, zero left-pad!
    assert len(seen_batch_sizes) == 24
    assert all(bs == 1 for bs in seen_batch_sizes), seen_batch_sizes
    assert not any(seen_left_pad_flags), seen_left_pad_flags

    # Direct gradient equivalence: B=1 sub-batching inside training_step == full B=3 microbatch
    # for BOTH weighted (episode_token_norm) and unweighted (uniform) paths with beta > 0!
    for use_custom_weights in (True, False):
        m_sub = Qwen2ForCausalLM(lm_cfg)
        m_sub.load_state_dict(ref_model.state_dict())
        m_full = Qwen2ForCausalLM(lm_cfg)
        m_full.load_state_dict(ref_model.state_dict())

        trajs = [
            Trajectory(
                prompt_id="p",
                policy_version=0,
                end_policy_version=0,
                prompt_token_ids=[2, 65, 66],
                completion_token_ids=[67, 68, 69, 1],
                completion_logprobs=[-5.5, -5.5, -5.5, -5.5],
                loss_mask=[1, 1, 1, 1],
                completion_text="CDE",
                reward=1.0,
                advantage=1.0,
                token_weights=[1.5, 1.5, 0.5, 0.5] if use_custom_weights else None,
            ),
            Trajectory(
                prompt_id="p",
                policy_version=0,
                end_policy_version=0,
                prompt_token_ids=[2, 65, 66, 67, 68, 69, 70],
                completion_token_ids=[71, 72, 1],
                completion_logprobs=[-5.5, -5.5, -5.5],
                loss_mask=[1, 1, 1],
                completion_text="GH",
                reward=0.0,
                advantage=-1.0,
                token_weights=[0.75, 0.75, 0.75] if use_custom_weights else None,
            ),
            Trajectory(
                prompt_id="p",
                policy_version=0,
                end_policy_version=0,
                prompt_token_ids=[2, 65],
                completion_token_ids=[73, 74, 75, 76, 1],
                completion_logprobs=[-5.5, -5.5, -5.5, -5.5, -5.5],
                loss_mask=[1, 1, 0, 1, 1],
                completion_text="IJKL",
                reward=0.5,
                advantage=0.25,
                token_weights=[1.0, 1.0, 0.0, 0.5, 0.5] if use_custom_weights else None,
            ),
        ]
        batch_t = _collate_trajectories(trajs, pad_token_id=0, device=torch.device("cpu"))
        batch_t["ref_per_token_logps"] = torch.full_like(batch_t["sampling_per_token_logps"], -5.4)
        if use_custom_weights:
            batch_t["batch_token_weight_sum"] = (
                batch_t["token_weights"] * (batch_t["completion_mask"] * batch_t["tool_mask"]).float()
            ).sum() * 4.0

        cfg_args = GRPOConfig(
            output_dir=str(tmp_path / f"eq_{use_custom_weights}"),
            max_steps=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            steps_per_generation=4,
            num_generations=2,
            max_completion_length=16,
            beta=0.0,
            report_to=[],
            use_cpu=True,
            bf16=False,
            fp16=False,
            save_strategy="no",
            use_vllm=False,
        )
        loss_cfg = OffPolicyLossConfig(
            loss_type="icepop", ratio_low=0.01, ratio_high=100.0, beta=0.05
        )
        t_sub = AsyncAgenticGRPOTrainer(
            model=m_sub,
            reward_funcs=[lambda completions, **_: [0.0 for _ in completions]],
            args=cfg_args,
            train_dataset=ds,
            processing_class=tok,
            async_config=AsyncOrchestratorConfig(off_policy_loss=loss_cfg),
        )
        t_sub.beta = 0.05
        t_full = AsyncAgenticGRPOTrainer(
            model=m_full,
            reward_funcs=[lambda completions, **_: [0.0 for _ in completions]],
            args=cfg_args,
            train_dataset=ds,
            processing_class=tok,
            async_config=AsyncOrchestratorConfig(off_policy_loss=loss_cfg),
        )
        t_full.beta = 0.05
        t_sub._prepare_inputs = lambda _inp, b=batch_t: b  # type: ignore[method-assign]
        t_sub.current_gradient_accumulation_steps = 4
        t_full.current_gradient_accumulation_steps = 4

        loss_sub = t_sub.training_step(m_sub, {}, None)
        loss_full = t_full._compute_loss(m_full, batch_t)
        loss_full.backward()

        torch.testing.assert_close(loss_sub, loss_full.detach(), rtol=1e-4, atol=1e-4)
        for (name, p_sub), (_, p_full) in zip(
            m_sub.named_parameters(), m_full.named_parameters(), strict=True
        ):
            assert p_sub.grad is not None and p_full.grad is not None, name
            torch.testing.assert_close(p_sub.grad, p_full.grad, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 7. pause_for_weight_sync drains in-flight generate() requests
# ---------------------------------------------------------------------------


def test_pause_for_weight_sync_drains_inflight_generate_calls() -> None:
    tok = _MiniTokenizer()
    started = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()
    events: list[str] = []
    call_num = {"n": 0}
    lock = threading.Lock()

    async def fake_generate(prompt_ids: list[int], **_: Any) -> list[Any]:
        with lock:
            call_num["n"] += 1
            idx = call_num["n"]
        if idx == 1:
            events.append("gen1_start")
            started.set()
            await asyncio.to_thread(release_first.wait, 5.0)
            events.append("gen1_end")
        else:
            events.append("gen2_start")
            second_started.set()
        from actuator.adapters.trl.async_grpo import GenerationOutput

        return [GenerationOutput(prompt_token_ids=prompt_ids, token_ids=[65], logprobs=[-0.1], text="A")]

    client = AsyncVLLMInferenceClient("http://127.0.0.1:0", tokenizer=tok, generate_fn=fake_generate)
    orch = AsyncRolloutOrchestrator(
        config=AsyncOrchestratorConfig(request_timeout=5.0),
        tokenizer=tok,
        prompt_rows=[{"prompt": "hi"}],
        inference_client=client,
    )

    entered_sync = threading.Event()
    release_sync = threading.Event()

    def _run_sync() -> None:
        with orch.pause_for_weight_sync():
            events.append("sync_enter")
            entered_sync.set()
            release_sync.wait(5.0)
            events.append("sync_exit")

    async def _drive() -> None:
        t1 = asyncio.create_task(orch._generate_guarded([65]))
        await asyncio.to_thread(started.wait, 5.0)

        sync_thread = threading.Thread(target=_run_sync)
        sync_thread.start()
        await asyncio.sleep(0.05)
        # Must NOT have entered sync while gen1 is still in flight!
        assert not entered_sync.is_set()

        # Launch a second guarded generate while paused; it must wait until sync exits!
        t2 = asyncio.create_task(orch._generate_guarded([65]))
        await asyncio.sleep(0.05)
        assert not second_started.is_set()

        # Finish gen1 -> sync now enters cleanly!
        release_first.set()
        await t1
        assert await asyncio.to_thread(entered_sync.wait, 5.0)
        assert not second_started.is_set()

        # Exit sync -> gen2 unblocks cleanly!
        release_sync.set()
        await asyncio.to_thread(sync_thread.join, 5.0)
        await t2

    asyncio.run(_drive())
    assert events == ["gen1_start", "gen1_end", "sync_enter", "sync_exit", "gen2_start"]


# ---------------------------------------------------------------------------
# 8. run_verdict._run_context_episode token-ID alignment & budget cap
# ---------------------------------------------------------------------------


def test_run_verdict_context_episode_token_id_stitching_and_budget_cap() -> None:
    compaction_env = pytest.importorskip("experiments.context_rl.compaction_env")
    run_verdict = pytest.importorskip("experiments.context_rl.run_verdict")
    tasks_mod = pytest.importorskip("experiments.context_rl.tasks")
    CompactingEnvironmentWrapper = compaction_env.CompactingEnvironmentWrapper
    CompactionConfig = compaction_env.CompactionConfig
    VLLMEvalClient = run_verdict.VLLMEvalClient
    _run_context_episode = run_verdict._run_context_episode
    parse_contextbench_row = tasks_mod.parse_contextbench_row

    tok = _QwenStyleChatTokenizer()
    task = parse_contextbench_row(
        {
            "task_id": "verdict-stitch-test",
            "family": "kv_store",
            "level": "basic",
            "seed": 42,
            "budget": 1024,
            "reserve": 256,
            "chunks": [
                {"index": 0, "header": "set 0", "body": "SET K00001 = VAL_ALPHA"},
                {"index": 1, "header": "get 0", "body": "GET K00001"},
            ],
            "gold": '{"queries": [{"qid": 0, "key": "K00001", "value": "VAL_ALPHA"}]}',
            "meta": "{}",
        }
    )
    budget = 1400
    seen_payloads: list[dict[str, Any]] = []

    def responder(body: dict[str, Any], seq: int) -> list[dict[str, Any]]:
        seen_payloads.append(dict(body))
        text = "Noted." if seq == 1 else "<answer>VAL_ALPHA</answer>"
        tok_ids = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
        return [
            {
                "prompt_token_ids": list(body["prompt"]),
                "token_ids": tok_ids,
                "text": text,
                "finish_reason": "stop",
            }
        ]

    env = CompactingEnvironmentWrapper(
        [task],
        CompactionConfig(
            protocol="eocc_checkpoint",
            template_mode="eval_seen",
            context_budget=budget,
            reserve_tokens=256,
        ),
        tokenizer=tok,
    )
    with _MockVLLMServer(responder) as server:
        client = VLLMEvalClient(server.base_url, "mock-model", tokenizer=tok)
        rec = asyncio.run(
            _run_context_episode(
                task,
                env,
                client,
                max_turn_tokens=1024,
                max_turns=8,
                sem=asyncio.Semaphore(1),
            )
        )

    assert rec["score"] == 1.0
    assert len(seen_payloads) == 2
    # Both requests used exact integer token IDs and respected budget cap!
    for req in seen_payloads:
        assert isinstance(req["prompt"], list) and all(isinstance(t, int) for t in req["prompt"])
        assert req["max_tokens"] == min(1024, budget - len(req["prompt"]))
    # Turn 2 prompt equals exact stitched prefix: turn1_prompt + turn1_gen + _tokenize_observation(...)
    turn1_ids = seen_payloads[0]["prompt"]
    turn1_gen = tok.encode("Noted.", add_special_tokens=False) + [tok.eos_token_id]
    assert seen_payloads[1]["prompt"][: len(turn1_ids) + len(turn1_gen)] == turn1_ids + turn1_gen

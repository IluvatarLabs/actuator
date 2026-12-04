"""Comprehensive tests for decoupled async agentic RL orchestrator, AdvRangeGate,
token-level trajectory stitching, bounded staleness, off-policy losses, and 1-GPU fast path."""

from __future__ import annotations

import asyncio
import http.server
import json
import socketserver
import threading
import time
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("transformers")
pytest.importorskip("datasets")

from datasets import Dataset  # noqa: E402
from transformers import PreTrainedTokenizer, Qwen2Config, Qwen2ForCausalLM  # noqa: E402
from trl import GRPOConfig  # noqa: E402

from actuator.adapters.trl.async_grpo import (  # noqa: E402
    ActuatorGRPOTrainer,
    AdvRangeGate,
    AsyncAgenticGRPOTrainer,
    AsyncOrchestratorConfig,
    AsyncRolloutOrchestrator,
    OffPolicyLossConfig,
    PolicyVersionTracker,
    PrefetchGRPOTrainer,
    Trajectory,
    TurnSegment,
    _collate_trajectories,
    _folded,
    compute_group_advantages,
    compute_off_policy_loss,
    min_fresh_version,
    stitch_trajectory,
)
from actuator.probes.envs.tool_call import ToolCallEnvironment  # noqa: E402

# ---------------------------------------------------------------------------
# Minimal deterministic whitespace/byte tokenizer (zero network download)
# ---------------------------------------------------------------------------


class _MiniTokenizer(PreTrainedTokenizer):
    """Tiny offline PreTrainedTokenizer subclass (ASCII byte vocab, zero network download)."""

    def __init__(self) -> None:
        self._vocab = {
            "<pad>": 0,
            "<eos>": 1,
            "<bos>": 2,
            **{chr(i): i for i in range(3, 256)},
        }
        self._id_to_tok = {v: k for k, v in self._vocab.items()}
        super().__init__(
            pad_token="<pad>",
            eos_token="<eos>",
            bos_token="<bos>",
            padding_side="left",
        )

    @property
    def vocab_size(self) -> int:
        return 256

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def _tokenize(self, text: str, **_: Any) -> list[str]:
        return [chr(min(255, max(3, b))) for b in text.encode("utf-8", errors="replace")] or [chr(3)]

    def _convert_token_to_id(self, token: str) -> int:
        return self._vocab.get(token, 3)

    def _convert_id_to_token(self, index: int) -> str:
        return self._id_to_tok.get(index, "?")

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return "".join(t for t in tokens if t not in ("<pad>", "<eos>", "<bos>"))

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None) -> tuple[str]:
        path = Path(save_directory) / f"{filename_prefix or ''}vocab.json"
        path.write_text(json.dumps(self._vocab), encoding="utf-8")
        return (str(path),)

    def apply_chat_template(
        self, messages: list[dict[str, Any]], tokenize: bool = True, **_: Any
    ) -> Any:
        rendered = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "
        return self.encode(rendered, add_special_tokens=True) if tokenize else rendered


# ---------------------------------------------------------------------------
# Local real-HTTP mock vLLM server speaking /v1/models and /v1/completions
# ---------------------------------------------------------------------------


class _MockVLLMServer:
    """Real local ThreadingHTTPServer speaking vLLM's /v1/completions token-ID contract."""

    def __init__(self, responder: Any) -> None:
        self._responder = responder
        self.calls: list[dict[str, Any]] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    payload = {"data": [{"id": "mock-vllm-model"}]}
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with parent._lock:
                    parent.calls.append(body)
                    seq = len(parent.calls)
                    parent.active += 1
                    parent.max_active = max(parent.max_active, parent.active)
                try:
                    choices = parent._responder(body, seq)
                finally:
                    with parent._lock:
                        parent.active -= 1
                raw = json.dumps({"choices": choices}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._server = _Server(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _MockVLLMServer:
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


def _make_vllm_choice(
    prompt_ids: list[int],
    text: str,
    tokenizer: _MiniTokenizer,
    *,
    logprob_val: float = -0.35,
) -> dict[str, Any]:
    tok_ids = tokenizer.encode(text, add_special_tokens=False)
    return {
        "prompt_token_ids": list(prompt_ids),
        "token_ids": tok_ids,
        "text": text,
        "finish_reason": "stop",
        "logprobs": {
            "tokens": [f"token_id:{t}" for t in tok_ids],
            "token_logprobs": [logprob_val] * len(tok_ids),
            "top_logprobs": [{f"token_id:{t}": logprob_val} for t in tok_ids],
        },
    }


# ---------------------------------------------------------------------------
# 1. Token-level trajectory stitching & loss masking (zero re-tokenization drift)
# ---------------------------------------------------------------------------


def test_stitch_trajectory_preserves_exact_tokens_logprobs_and_masks() -> None:
    segments = [
        TurnSegment(token_ids=[10, 11, 12], logprobs=[-0.1, -0.2, -0.3], loss_mask=[1, 1, 1], role="assistant"),
        TurnSegment(token_ids=[90, 91], logprobs=[0.0, 0.0], loss_mask=[0, 0], role="tool"),
        TurnSegment(token_ids=[20, 21], logprobs=[-0.4, -0.5], loss_mask=[1, 1], role="assistant"),
    ]
    c_ids, c_lps, mask = stitch_trajectory(segments)
    assert c_ids == [10, 11, 12, 90, 91, 20, 21]
    assert c_lps == pytest.approx([-0.1, -0.2, -0.3, 0.0, 0.0, -0.4, -0.5])
    assert mask == [1, 1, 1, 0, 0, 1, 1]


# ---------------------------------------------------------------------------
# 2. AdvRangeGate dynamic zero-variance oversampling over real HTTP mock vLLM
# ---------------------------------------------------------------------------


def test_adv_range_gate_rejects_zero_variance_and_oversamples() -> None:
    tok = _MiniTokenizer()
    call_counter = {"n": 0}

    def responder(body: dict[str, Any], _seq: int) -> list[dict[str, Any]]:
        call_counter["n"] += 1
        prompt_ids = body["prompt"]
        n = int(body.get("n", 1))
        # First 3 groups return identical answers -> zero variance -> MUST be rejected!
        # Group 4 returns mixed right/wrong -> non-zero advantage variance -> ADMITTED!
        if call_counter["n"] <= 3:
            return [_make_vllm_choice(prompt_ids, "WRONG", tok) for _ in range(n)]
        answers = ["RIGHT" if i % 2 == 0 else "WRONG" for i in range(n)]
        return [_make_vllm_choice(prompt_ids, ans, tok) for ans in answers]

    def reward_fn(completions: list[Any], **_: Any) -> list[float]:
        return [1.0 if "RIGHT" in str(c) else 0.0 for c in completions]

    rows = [{"prompt": f"Prompt {i}", "task_id": f"p{i}"} for i in range(8)]
    with _MockVLLMServer(responder) as server:
        cfg = AsyncOrchestratorConfig(
            vllm_base_url=server.base_url,
            group_size=4,
            groups_per_batch=1,
            max_concurrent_rollouts=8,
            max_oversample_factor=8,
            adv_gate=AdvRangeGate(reject_min=0.0, reject_max=0.0, enabled=True),
        )
        orch = AsyncRolloutOrchestrator(
            config=cfg,
            tokenizer=tok,
            prompt_rows=rows,
            reward_funcs=[reward_fn],
        )
        batch = asyncio.run(orch.collect_batch())

    assert len(batch.trajectories) == 4
    assert batch.rejected_zero_var == 3
    assert batch.oversample_groups == 4
    assert orch.adv_gate.groups_admitted == 1
    assert orch.adv_gate.groups_rejected_zero_var == 3
    # Every admitted rollout has non-zero advantage!
    assert all(abs(t.advantage) > 0.5 for t in batch.trajectories)


# ---------------------------------------------------------------------------
# 3. Concurrent multi-turn rollouts with ToolCallEnvironment over real HTTP
# ---------------------------------------------------------------------------


def test_async_orchestrator_concurrent_multiturn_tool_call_rollouts() -> None:
    tok = _MiniTokenizer()
    env = ToolCallEnvironment()
    task = env.tasks()[0]  # Atlas Cloud Pricing: 250 Standard GPU hours -> 600
    rows = [task.to_row()]

    def responder(body: dict[str, Any], _seq: int) -> list[dict[str, Any]]:
        prompt_ids = body["prompt"]
        decoded = tok.decode(prompt_ids)
        time.sleep(0.03)  # verify real asyncio concurrency
        if "<tool_response name=\"calculator\">" in decoded:
            # Half the rollouts give exact answer, half give wrong answer -> non-zero variance!
            reply = "The total is \\boxed{600}" if (_seq % 2 == 0) else "The total is \\boxed{999}"
            return [_make_vllm_choice(prompt_ids, reply, tok, logprob_val=-0.2)]
        if "<tool_response name=\"search\">" in decoded:
            reply = '<tool_call>{"name": "calculator", "arguments": {"expression": "250 * 2.40"}}</tool_call>'
            return [_make_vllm_choice(prompt_ids, reply, tok, logprob_val=-0.3)]
        reply = '<tool_call>{"name": "search", "arguments": {"query": "Atlas Cloud Pricing"}}</tool_call>'
        return [_make_vllm_choice(prompt_ids, reply, tok, logprob_val=-0.4)]

    with _MockVLLMServer(responder) as server:
        cfg = AsyncOrchestratorConfig(
            vllm_base_url=server.base_url,
            group_size=4,
            groups_per_batch=1,
            max_concurrent_rollouts=8,
            max_turns=6,
            adv_gate=AdvRangeGate(enabled=True),
        )
        orch = AsyncRolloutOrchestrator(
            config=cfg,
            tokenizer=tok,
            prompt_rows=rows,
            environment=env,
        )
        batch = asyncio.run(orch.collect_batch())

    assert server.max_active >= 2  # rollouts executed concurrently!
    assert len(batch.trajectories) == 4
    for traj in batch.trajectories:
        assert traj.num_turns == 3
        # Stitched trajectory has both assistant (mask=1) and tool observation (mask=0) tokens!
        assert any(m == 1 for m in traj.loss_mask)
        assert any(m == 0 for m in traj.loss_mask)
        # Exact 1:1 alignment between tokens, logprobs, and mask.
        assert len(traj.completion_token_ids) == len(traj.completion_logprobs) == len(traj.loss_mask)
        # Every tool-observation token has exact 0.0 logprob and mask=0.
        for lp, m in zip(traj.completion_logprobs, traj.loss_mask, strict=True):
            if m == 0:
                assert lp == 0.0
            else:
                assert lp < 0.0
    rewards = sorted(t.reward for t in batch.trajectories)
    assert rewards[0] < rewards[-1]  # mixed group admitted with signal!


# ---------------------------------------------------------------------------
# 4. Bounded staleness rejection (max_off_policy_steps hard sweep)
# ---------------------------------------------------------------------------


def test_bounded_staleness_sweeps_old_batches_and_serves_fresh() -> None:
    tok = _MiniTokenizer()
    tracker = PolicyVersionTracker(0)

    def responder(body: dict[str, Any], _seq: int) -> list[dict[str, Any]]:
        prompt_ids = body["prompt"]
        n = int(body.get("n", 1))
        return [
            _make_vllm_choice(prompt_ids, "GOOD" if i == 0 else "BAD", tok)
            for i in range(n)
        ]

    def reward_fn(completions: list[Any], **_: Any) -> list[float]:
        return [1.0 if "GOOD" in str(c) else 0.0 for c in completions]

    assert min_fresh_version(5, 2) == 3
    assert tracker.is_stale(0, max_off_policy_steps=1) is False

    with _MockVLLMServer(responder) as server:
        cfg = AsyncOrchestratorConfig(
            vllm_base_url=server.base_url,
            group_size=2,
            groups_per_batch=1,
            max_off_policy_steps=1,
            queue_maxsize=4,
        )
        orch = AsyncRolloutOrchestrator(
            config=cfg,
            tokenizer=tok,
            prompt_rows=[{"prompt": "hello"}],
            reward_funcs=[reward_fn],
            version_tracker=tracker,
        )
        with orch:
            # Wait briefly for v0 batch to land in the ready queue.
            deadline = time.monotonic() + 3.0
            while orch._ready_queue.empty() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert not orch._ready_queue.empty()

            # Advance policy version to 5 -> all v0 batches exceed max_off_policy_steps=1!
            orch.notify_policy_version(5)
            fresh = orch.take_batch(timeout=5.0)
            assert fresh.min_policy_version() >= 4  # guaranteed fresh!
            assert orch.metrics.snapshot()["groups_dropped_stale"] >= 1


# ---------------------------------------------------------------------------
# 5. Custom rollout_func & tools=[...] work without refusals
# ---------------------------------------------------------------------------


def test_custom_rollout_func_supported_in_async_orchestrator() -> None:
    tok = _MiniTokenizer()

    def my_rollout(prompts: list[Any], _orch: Any) -> dict[str, Any]:
        p_ids = [tok.encode(str(p)) for p in prompts]
        c_ids = [tok.encode("WIN" if i % 2 == 0 else "LOSE") for i in range(len(prompts))]
        lps = [[-0.25] * len(c) for c in c_ids]
        return {"prompt_ids": p_ids, "completion_ids": c_ids, "logprobs": lps}

    def reward_fn(completions: list[Any], **_: Any) -> list[float]:
        return [1.0 if "WIN" in str(c) else 0.0 for c in completions]

    cfg = AsyncOrchestratorConfig(group_size=4, groups_per_batch=1)
    orch = AsyncRolloutOrchestrator(
        config=cfg,
        tokenizer=tok,
        prompt_rows=[{"prompt": "Play"}],
        reward_funcs=[reward_fn],
        rollout_func=my_rollout,
    )
    batch = asyncio.run(orch.collect_batch())
    assert len(batch.trajectories) == 4
    assert sorted(t.reward for t in batch.trajectories) == [0.0, 0.0, 1.0, 1.0]


# ---------------------------------------------------------------------------
# 6. Off-policy clipped IS / IPO / IcePop / CISPO losses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("loss_type", ["icepop", "ipo", "ppo", "cispo"])
def test_off_policy_losses_finite_gradients_and_masking(loss_type: str) -> None:
    t_lp = torch.tensor([[-0.5, -1.0, -4.0, -0.4]], requires_grad=True)
    i_lp = torch.tensor([[-0.5, -0.9, -0.5, -0.4]])  # token 2 has huge drift (exp(-3.5) ~ 0.03)
    ref_lp = torch.tensor([[-0.6, -1.1, -0.6, -0.5]])
    adv = torch.tensor([1.0])
    mask = torch.tensor([[1, 1, 1, 0]])  # token 3 is tool observation -> masked out!

    cfg = OffPolicyLossConfig(
        loss_type=loss_type,  # type: ignore[arg-type]
        ratio_low=0.5,
        ratio_high=1.5,
        ipo_eps=0.2,
        beta=0.05,
    )
    loss, metrics = compute_off_policy_loss(t_lp, i_lp, adv, mask, cfg, ref_logprobs=ref_lp)
    assert torch.isfinite(loss)
    loss.backward()
    assert t_lp.grad is not None
    # Tool token (mask=0) MUST receive exact zero gradient!
    assert t_lp.grad[0, 3].item() == 0.0
    assert "kl" in metrics and metrics["kl"] >= 0.0

    if loss_type in ("icepop", "ipo"):
        # Token 2 (huge off-policy drift) was masked out!
        assert metrics["is_masked"] > 0.0


def test_off_policy_loss_all_masked_batch_keeps_autograd_anchor() -> None:
    t_lp = torch.tensor([[-1.0, -1.0]], requires_grad=True)
    i_lp = torch.tensor([[-1.0, -1.0]])
    adv = torch.tensor([1.0])
    empty_mask = torch.zeros_like(t_lp, dtype=torch.long)

    loss, metrics = compute_off_policy_loss(
        t_lp, i_lp, adv, empty_mask, OffPolicyLossConfig(loss_type="icepop")
    )
    assert loss.item() == 0.0
    assert metrics["is_masked"] == 1.0
    loss.backward()  # must succeed so DDP/FSDP2 all-reduce never hangs
    assert t_lp.grad is not None


# ---------------------------------------------------------------------------
# 7. Full AsyncAgenticGRPOTrainer training step with real tiny PyTorch LM + mock HTTP vLLM
# ---------------------------------------------------------------------------


def test_async_agentic_grpo_trainer_trains_tiny_lm_end_to_end(tmp_path: Path) -> None:
    tok = _MiniTokenizer()
    lm_cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.bos_token_id,
    )
    model = Qwen2ForCausalLM(lm_cfg)
    before = {k: v.detach().clone() for k, v in model.named_parameters()}

    def responder(body: dict[str, Any], _seq: int) -> list[dict[str, Any]]:
        prompt_ids = body["prompt"]
        n = int(body.get("n", 1))
        # Match the ~uniform 256-vocab initial LM logprob (-log(256) ~ -5.545) so ratios are ~1.0.
        return [
            _make_vllm_choice(
                prompt_ids,
                "YES_ANSWER" if i % 2 == 0 else "NO_ANSWER",
                tok,
                logprob_val=-5.545,
            )
            for i in range(n)
        ]

    def reward_fn(completions: list[Any], **_: Any) -> list[float]:
        return [1.0 if "YES" in str(c) else 0.0 for c in completions]

    ds = Dataset.from_list([{"prompt": f"Question {i}"} for i in range(8)])

    with _MockVLLMServer(responder) as server:
        args = GRPOConfig(
            output_dir=str(tmp_path / "out"),
            max_steps=2,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=1,
            num_generations=4,
            max_completion_length=16,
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
            group_size=4,
            groups_per_batch=1,
            max_off_policy_steps=2,
            max_completion_length=16,
            off_policy_loss=OffPolicyLossConfig(loss_type="icepop", ratio_low=0.2, ratio_high=5.0),
        )
        trainer = AsyncAgenticGRPOTrainer(
            model=model,
            reward_funcs=[reward_fn],
            args=args,
            train_dataset=ds,
            processing_class=tok,
            async_config=async_cfg,
        )
        assert isinstance(trainer, PrefetchGRPOTrainer)
        trainer.train()

    assert trainer.state.global_step == 2
    assert any(not torch.equal(before[k], p.detach()) for k, p in model.named_parameters())


def test_async_agentic_grpo_trainer_multiturn_environment_end_to_end(tmp_path: Path) -> None:
    tok = _MiniTokenizer()
    lm_cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.bos_token_id,
    )
    model = Qwen2ForCausalLM(lm_cfg)
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    env = ToolCallEnvironment()
    ds = Dataset.from_list([env.tasks()[0].to_row()] * 4)

    final_turn = {"n": 0}
    final_lock = threading.Lock()

    def responder(body: dict[str, Any], _seq: int) -> list[dict[str, Any]]:
        prompt_ids = body["prompt"]
        decoded = tok.decode(prompt_ids)
        if "<tool_response name=\"calculator\">" in decoded:
            with final_lock:
                final_turn["n"] += 1
                idx = final_turn["n"]
            ans = "\\boxed{600}" if idx % 2 == 0 else "\\boxed{123}"
            return [_make_vllm_choice(prompt_ids, ans, tok, logprob_val=-5.545)]
        if "<tool_response name=\"search\">" in decoded:
            return [
                _make_vllm_choice(
                    prompt_ids,
                    '<tool_call>{"name": "calculator", "arguments": {"expression": "250 * 2.40"}}</tool_call>',
                    tok,
                    logprob_val=-5.545,
                )
            ]
        return [
            _make_vllm_choice(
                prompt_ids,
                '<tool_call>{"name": "search", "arguments": {"query": "Atlas Cloud Pricing"}}</tool_call>',
                tok,
                logprob_val=-5.545,
            )
        ]

    with _MockVLLMServer(responder) as server:
        args = GRPOConfig(
            output_dir=str(tmp_path / "mt_out"),
            max_steps=1,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=1,
            num_generations=4,
            max_completion_length=512,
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
            group_size=4,
            groups_per_batch=1,
            max_turns=6,
            max_completion_length=512,
            off_policy_loss=OffPolicyLossConfig(loss_type="ipo", ipo_eps=0.25),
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
        trainer.train()

    assert trainer.state.global_step == 1
    assert any(not torch.equal(before[k], p.detach()) for k, p in model.named_parameters())


# ---------------------------------------------------------------------------
# 8. 1-GPU ActuatorGRPOTrainer fast path invariants preserved intact
# ---------------------------------------------------------------------------


def test_actuator_grpo_chunked_fp32_lora_fold_matches_exact_merge() -> None:
    torch.manual_seed(0)
    base = torch.nn.Linear(16, 24, bias=False).to(torch.bfloat16)
    base.weight.requires_grad_(False)
    lora_a = torch.nn.Linear(16, 4, bias=False)
    lora_b = torch.nn.Linear(4, 24, bias=False)

    class _FakeLora:
        base_layer = base
        lora_A = {"default": lora_a}
        lora_B = {"default": lora_b}
        scaling = {"default": 2.0}

    with torch.no_grad():
        [(name, folded)] = list(_folded([("layer.weight", _FakeLora())]))
    assert name == "layer.weight"
    with torch.no_grad():
        expected = (
            base.weight.float()
            + 2.0 * (lora_b.weight.to(torch.bfloat16).float() @ lora_a.weight.to(torch.bfloat16).float())
        ).to(torch.bfloat16)
    torch.testing.assert_close(folded, expected, rtol=0.0, atol=0.0)


def test_group_advantages_exclude_nan_and_collate_pads_cleanly() -> None:
    t0 = Trajectory("g", 0, 0, [1, 2], [10, 11], [-0.2, -0.3], [1, 1], "a", reward=1.0)
    t1 = Trajectory("g", 0, 0, [1, 2, 3], [12, 13, 14], [-0.1, 0.0, -0.4], [1, 0, 1], "b", reward=0.0)
    t2 = Trajectory("g", 0, 0, [1], [], [], [], "", reward=float("nan"), error="boom")
    advs = compute_group_advantages([t0, t1, t2])
    assert advs[0] > 0.0
    assert advs[1] < 0.0
    assert advs[2] == 0.0

    batch = _collate_trajectories([t0, t1], pad_token_id=0, device=torch.device("cpu"))
    assert batch["prompt_ids"].shape == (2, 3)
    assert batch["prompt_mask"].tolist() == [[0, 1, 1], [1, 1, 1]]  # left-padded
    assert batch["completion_ids"].shape == (2, 3)
    assert batch["tool_mask"].tolist() == [[1, 1, 0], [1, 0, 1]]
    assert ActuatorGRPOTrainer is not None

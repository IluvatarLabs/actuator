"""Tests for native Apple Silicon MLX harness-adapter RL and relative group LLM judging."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from actuator.adapters.mlx.harness_rl import (
    BaseReferenceContext,
    MLXHarnessGRPOTrainer,
    MLXHarnessRLConfig,
    MLXRolloutEpisode,
    apply_mlx_lora,
    broadcast_segment_advantages,
    chunked_sequence_logprobs,
    compute_group_advantages,
    detect_docker_vm_ram_gib,
    mac_room_with_docker,
)
from actuator.probes.group_judge import (
    GroupJudge,
    GroupJudgeConfig,
    build_group_permutations,
    check_group_judge_compatibility,
    group_judge_reward,
    parse_group_judge_spec,
    parse_group_scores,
)
from actuator.probes.judge import _HTTPErrorInfo

_HAS_MLX = (
    importlib.util.find_spec("mlx") is not None
    and importlib.util.find_spec("mlx_lm") is not None
)


def _local_qwen3_06b_snapshot() -> str | None:
    if not _HAS_MLX:
        return None
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True)
    except (OSError, ValueError, ImportError):
        return None


# ---------------------------------------------------------------------------
# 1. Import Purity (Zero Top-Level MLX / Torch / Litellm)
# ---------------------------------------------------------------------------


def test_import_purity_zero_heavy_deps() -> None:
    code = (
        "import sys\n"
        "import actuator.adapters.mlx.harness_rl\n"
        "import actuator.probes.group_judge\n"
        "bad = [m for m in ('mlx', 'mlx_lm', 'torch', 'litellm', 'numpy', 'pydantic') if m in sys.modules]\n"
        "assert not bad, f'unexpected top-level imports: {bad}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. Apple Silicon Docker VM Memory Accounting
# ---------------------------------------------------------------------------


def test_docker_vm_ram_detection_and_subtraction(tmp_path: Path) -> None:
    # Empty home -> 0.0 GiB detected.
    assert detect_docker_vm_ram_gib(home=tmp_path) == 0.0
    assert mac_room_with_docker(total_ram_gib=36.0, home=tmp_path) == pytest.approx(36.0)

    # Docker Desktop settings.json fallback (memoryMiB).
    dd_dir = tmp_path / "Library" / "Group Containers" / "group.com.docker"
    dd_dir.mkdir(parents=True)
    (dd_dir / "settings.json").write_text(json.dumps({"memoryMiB": 6144}), encoding="utf-8")
    assert detect_docker_vm_ram_gib(home=tmp_path) == pytest.approx(6.0)

    # Docker Desktop settings-store.json takes precedence (MemoryMiB).
    (dd_dir / "settings-store.json").write_text(json.dumps({"MemoryMiB": 8192}), encoding="utf-8")
    assert detect_docker_vm_ram_gib(home=tmp_path) == pytest.approx(8.0)
    assert mac_room_with_docker(total_ram_gib=36.0, home=tmp_path) == pytest.approx(28.0)

    # Active OrbStack socket wins over inactive Docker Desktop config.
    orb_cfg_dir = tmp_path / ".orbstack" / "config"
    orb_cfg_dir.mkdir(parents=True)
    (orb_cfg_dir / "docker.json").write_text(json.dumps({"memory_mib": 12288}), encoding="utf-8")
    orb_sock = tmp_path / ".orbstack" / "run" / "docker.sock"
    orb_sock.parent.mkdir(parents=True)
    orb_sock.write_text("", encoding="utf-8")
    assert detect_docker_vm_ram_gib(home=tmp_path, only_running=True) == pytest.approx(12.0)
    assert mac_room_with_docker(total_ram_gib=36.0, home=tmp_path) == pytest.approx(24.0)

    # Colima YAML detection (GiB and MiB).
    colima_home = tmp_path / "colima_home"
    colima_cfg = colima_home / ".colima" / "default" / "colima.yaml"
    colima_cfg.parent.mkdir(parents=True)
    colima_cfg.write_text("cpu: 4\nmemory: 10\ndisk: 60\n", encoding="utf-8")
    assert detect_docker_vm_ram_gib(home=colima_home) == pytest.approx(10.0)
    colima_cfg.write_text("memory: 4096MiB\n", encoding="utf-8")
    assert detect_docker_vm_ram_gib(home=colima_home) == pytest.approx(4.0)

    # Explicit subtraction clamps cleanly at 0.0 when VM exceeds available room.
    assert mac_room_with_docker(total_ram_gib=32.0, docker_vm_gib=8.0) == pytest.approx(24.0)
    assert mac_room_with_docker(total_ram_gib=8.0, docker_vm_gib=16.0) == 0.0


# ---------------------------------------------------------------------------
# 3. Efficiency-Shaped Group Advantages & Segment-Aware Broadcasting
# ---------------------------------------------------------------------------


def test_zero_correctness_spread_gate_disables_shaping() -> None:
    all_pass = [
        MLXRolloutEpisode(correctness=1.0, n_tool_calls=2),
        MLXRolloutEpisode(correctness=1.0, n_tool_calls=25),
        MLXRolloutEpisode(correctness=1.0, n_tool_calls=10),
    ]
    assert compute_group_advantages(
        all_pass, efficiency_weight=0.2, efficiency_budget_calls=30
    ) == [0.0, 0.0, 0.0]

    all_fail = [
        MLXRolloutEpisode(correctness=0.0, n_tool_calls=0),
        MLXRolloutEpisode(correctness=0.0, n_tool_calls=30),
    ]
    assert compute_group_advantages(
        all_fail, efficiency_weight=0.2, efficiency_budget_calls=30
    ) == [0.0, 0.0]


def test_success_gated_efficiency_shaper_and_modes() -> None:
    episodes = [
        MLXRolloutEpisode(correctness=1.0, n_tool_calls=3),   # fast pass: 1 + 0.2 * 0.9 = 1.18
        MLXRolloutEpisode(correctness=1.0, n_tool_calls=24),  # slow pass: 1 + 0.2 * 0.2 = 1.04
        MLXRolloutEpisode(correctness=0.0, n_tool_calls=0),   # fail: 0.0 (no brevity bonus)
        MLXRolloutEpisode(correctness=0.0, n_tool_calls=30),  # fail: 0.0
    ]
    adv_uniform = compute_group_advantages(
        episodes,
        efficiency_weight=0.2,
        efficiency_budget_calls=30,
        token_weight_mode="uniform",
    )
    assert adv_uniform[0] > adv_uniform[1] > 0.0
    assert adv_uniform[2] == pytest.approx(adv_uniform[3])
    assert adv_uniform[2] < 0.0
    assert sum(adv_uniform) == pytest.approx(0.0, abs=1e-7)

    # Dr. GRPO omits std normalization: A_i = r_i - mean(r).
    adv_dr = compute_group_advantages(
        episodes,
        efficiency_weight=0.2,
        efficiency_budget_calls=30,
        token_weight_mode="dr_grpo",
    )
    expected_r = [1.18, 1.04, 0.0, 0.0]
    mean_r = sum(expected_r) / len(expected_r)
    for got, r in zip(adv_dr, expected_r, strict=True):
        assert got == pytest.approx(r - mean_r, abs=1e-9)


def test_dressage_segment_broadcasting_and_prompt_equal_weights() -> None:
    # Logical episode ep-pass compacted into 3 segments (intermediate segments ungraded);
    # logical episode ep-fail has 1 segment. Baseline must be computed over 2 logical
    # episodes (not 4 rows) so ep-pass and ep-fail have exact symmetric advantages.
    segments = [
        MLXRolloutEpisode(
            episode_id="ep-pass", segment_idx=0, group_id="prompt-a", correctness=0.0
        ),
        MLXRolloutEpisode(
            episode_id="ep-pass", segment_idx=1, group_id="prompt-a", correctness=0.0
        ),
        MLXRolloutEpisode(
            episode_id="ep-pass", segment_idx=2, group_id="prompt-a", correctness=1.0
        ),
        MLXRolloutEpisode(
            episode_id="ep-fail", segment_idx=0, group_id="prompt-a", correctness=0.0
        ),
        MLXRolloutEpisode(
            episode_id="ep-err",
            segment_idx=0,
            group_id="prompt-a",
            correctness=1.0,
            ok=False,
            infra_error="container_oom",
        ),
    ]
    advs, weights = broadcast_segment_advantages(segments, token_weight_mode="dr_grpo")

    # Terminal segment outcome (1.0 vs 0.0 -> +0.5 vs -0.5) broadcast identically to all 3 segments.
    assert advs[0] == pytest.approx(0.5)
    assert advs[1] == pytest.approx(0.5)
    assert advs[2] == pytest.approx(0.5)
    assert advs[3] == pytest.approx(-0.5)
    assert advs[4] == 0.0

    # Prompt-equal denominator weights: ep-pass (3 segments) and ep-fail (1 segment) each sum to 0.5.
    assert weights[0] == pytest.approx(1.0 / 6.0)
    assert weights[1] == pytest.approx(1.0 / 6.0)
    assert weights[2] == pytest.approx(1.0 / 6.0)
    assert weights[3] == pytest.approx(0.5)
    assert weights[4] == 0.0
    assert sum(weights[:3]) == pytest.approx(weights[3])
    assert sum(weights) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. MLX Chunked Logprobs, Structural Dispatch & DoRA Refusal (Synthetic MLX)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_MLX, reason="mlx and mlx_lm not installed")
def test_mlx_chunked_logprobs_identity_softcap_and_grad_checkpoint() -> None:
    import mlx.core as mx
    from mlx import nn
    from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear

    mx.random.seed(7)

    class _Backbone(nn.Module):
        def __init__(self, vocab: int, dim: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, dim)
            self.layers = [nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)]

        def __call__(self, inputs: Any) -> Any:
            h = self.embed_tokens(inputs)
            for layer in self.layers:
                h = h + nn.silu(layer(h))
            return h

    class _NestedSoftcapModel(nn.Module):
        def __init__(self, vocab: int, dim: int, *, tied: bool, softcap: float | None) -> None:
            super().__init__()
            self.model = _Backbone(vocab, dim)
            self.tie_word_embeddings = tied
            self.final_logit_softcapping = softcap
            if not tied:
                self.lm_head = nn.Linear(dim, vocab, bias=False)

        def __call__(self, inputs: Any) -> Any:
            h = self.model(inputs)
            logits = self.model.embed_tokens.as_linear(h) if self.tie_word_embeddings else self.lm_head(h)
            if self.final_logit_softcapping is not None:
                logits = mx.tanh(logits / self.final_logit_softcapping) * self.final_logit_softcapping
            return logits

        @property
        def layers(self) -> list[Any]:
            return self.model.layers

    class _WrapperModel(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.language_model = inner

        def __call__(self, inputs: Any) -> Any:
            return self.language_model(inputs)

        @property
        def layers(self) -> list[Any]:
            return self.language_model.layers

    tokens = mx.array(
        [
            [3, 5, 7, 11, 13, 17, 19, 23, 29, 31],
            [2, 4, 6, 8, 10, 12, 14, 0, 0, 0],
        ],
        dtype=mx.int32,
    )
    prompt_lens = [3, 2]
    seq_lens = [10, 7]

    for tied, softcap in ((False, None), (True, 30.0)):
        inner = _NestedSoftcapModel(vocab=64, dim=16, tied=tied, softcap=softcap)
        model: nn.Module = _WrapperModel(inner) if tied else inner

        # Full unchunked ground truth logprobs.
        full_logits = model(tokens[:, :-1]).astype(mx.float32)
        full_log_z = mx.logsumexp(full_logits, axis=-1)
        full_chosen = mx.take_along_axis(full_logits, tokens[:, 1:][..., None], axis=-1).squeeze(-1)
        full_lp = full_chosen - full_log_z

        chunk_lp, mask = chunked_sequence_logprobs(
            model,
            tokens,
            prompt_lens,
            chunk_size=3,
            seq_lens=seq_lens,
            use_checkpoint=False,
        )
        mx.eval(full_lp, chunk_lp, mask)

        # Verify exact causal shift indices: [prompt_len - 1 : seq_len - 1].
        mask_py = mask.tolist()
        for row_idx, (p_len, s_len) in enumerate(zip(prompt_lens, seq_lens, strict=True)):
            expected_mask = [p_len - 1 <= t < s_len - 1 for t in range(tokens.shape[1] - 1)]
            assert mask_py[row_idx] == expected_mask

        masked_expected = mx.where(mask, full_lp, mx.array(0.0, dtype=mx.float32))
        max_diff = float(mx.max(mx.abs(chunk_lp - masked_expected)).item())
        assert max_diff < 1e-5

        # Verify autograd gradient equivalence through mx.checkpoint.
        model.freeze()
        inner.model.layers[1] = LoRALinear.from_base(inner.model.layers[1], r=4, scale=2.0, dropout=0.0)
        if tied:
            inner.model.embed_tokens = LoRAEmbedding.from_base(
                inner.model.embed_tokens, r=4, scale=2.0, dropout=0.0
            )
            inner.model.embed_tokens.lora_b = mx.random.normal(inner.model.embed_tokens.lora_b.shape) * 0.1
        inner.model.layers[1].lora_b = mx.random.normal(inner.model.layers[1].lora_b.shape) * 0.1

        def _full_loss(m: Any, _mask: Any = mask) -> Any:
            lg = m(tokens[:, :-1]).astype(mx.float32)
            lz = mx.logsumexp(lg, axis=-1)
            ch = mx.take_along_axis(lg, tokens[:, 1:][..., None], axis=-1).squeeze(-1)
            return ((ch - lz) * _mask.astype(mx.float32)).sum()

        def _chunk_loss(m: Any) -> Any:
            clp, cmask = chunked_sequence_logprobs(
                m, tokens, prompt_lens, chunk_size=3, seq_lens=seq_lens, use_checkpoint=True
            )
            return (clp * cmask.astype(mx.float32)).sum()

        v_full, g_full = nn.value_and_grad(model, _full_loss)(model)
        v_chunk, g_chunk = nn.value_and_grad(model, _chunk_loss)(model)
        mx.eval(v_full, g_full, v_chunk, g_chunk)
        assert abs(float(v_full.item()) - float(v_chunk.item())) < 1e-4

        from mlx.utils import tree_flatten

        g_full_flat = dict(tree_flatten(g_full))
        g_chunk_flat = dict(tree_flatten(g_chunk))
        assert set(g_full_flat.keys()) == set(g_chunk_flat.keys())
        for name, full_grad in g_full_flat.items():
            g_diff = float(mx.max(mx.abs(full_grad - g_chunk_flat[name])).item())
            assert g_diff < 1e-4, f"grad mismatch on {name}: {g_diff}"

        # Verify BaseReferenceContext disables LoRAEmbedding + LoRALinear and restores on error.
        if tied:
            orig_embed_scale = inner.model.embed_tokens.scale
            orig_lin_scale = inner.model.layers[1].scale
            with pytest.raises(RuntimeError, match="boom"), BaseReferenceContext(model):
                assert inner.model.embed_tokens.scale == 0.0
                assert inner.model.layers[1].scale == 0.0
                raise RuntimeError("boom")
            assert inner.model.embed_tokens.scale == orig_embed_scale
            assert inner.model.layers[1].scale == orig_lin_scale


@pytest.mark.skipif(not _HAS_MLX, reason="mlx and mlx_lm not installed")
def test_mlx_base_reference_refuses_dora_and_unresolvable_head() -> None:
    import mlx.core as mx
    from mlx import nn
    from mlx_lm.tuner.dora import DoRAEmbedding, DoRALinear

    class _DoRAModel(nn.Module):
        def __init__(self, use_embed: bool) -> None:
            super().__init__()
            if use_embed:
                self.emb = DoRAEmbedding.from_base(nn.Embedding(16, 8), r=2, scale=1.0, dropout=0.0)
            else:
                self.lin = DoRALinear.from_base(nn.Linear(8, 8, bias=False), r=2, scale=1.0, dropout=0.0)

    for use_embed in (False, True):
        m = _DoRAModel(use_embed=use_embed)
        with pytest.raises(ValueError, match="DoRA"), BaseReferenceContext(m):
            pass

    # Verify apply_mlx_lora clamps lora_layers cleanly to len(model.layers) and passes scale/dropout.
    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=False)

    class _TwoLayerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = [_Block(), _Block()]

    two_layer = _TwoLayerModel()
    clamped_layers, lora_params = apply_mlx_lora(
        two_layer,
        MLXHarnessRLConfig(model="synthetic", lora_rank=4, lora_alpha=12.0, lora_layers=16),
    )
    assert clamped_layers == 2
    assert lora_params == {"rank": 4, "scale": 3.0, "dropout": 0.0}
    from mlx_lm.tuner.lora import LoRALinear

    assert all(isinstance(block.proj, LoRALinear) for block in two_layer.layers)
    assert all(block.proj.scale == pytest.approx(3.0) for block in two_layer.layers)

    class _OpaqueModel(nn.Module):
        def __call__(self, x: Any) -> Any:
            return x

    with pytest.raises(RuntimeError, match="refusing to materialize full"):
        chunked_sequence_logprobs(
            _OpaqueModel(),
            mx.array([[1, 2, 3, 4]], dtype=mx.int32),
            [2],
            chunk_size=2,
            use_checkpoint=False,
        )


@pytest.mark.skipif(not _HAS_MLX, reason="mlx and mlx_lm not installed")
def test_mlx_trainer_dr_grpo_old_logprobs_and_zero_spread_skip(tmp_path: Path) -> None:
    import mlx.core as mx
    from mlx import nn

    mx.random.seed(11)

    class _Block(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.proj = nn.Linear(dim, dim, bias=False)

        def __call__(self, x: Any) -> Any:
            return x + nn.silu(self.proj(x))

    class _Inner(nn.Module):
        def __init__(self, vocab: int, dim: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, dim)
            self.layers = [_Block(dim), _Block(dim)]

        def __call__(self, inputs: Any) -> Any:
            h = self.embed_tokens(inputs)
            for layer in self.layers:
                h = layer(h)
            return h

    class _SmallLM(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 16) -> None:
            super().__init__()
            self.model = _Inner(vocab, dim)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        @property
        def layers(self) -> list[Any]:
            return self.model.layers

    cfg = MLXHarnessRLConfig(
        model="synthetic-small",
        lora_rank=4,
        lora_alpha=8.0,
        lora_layers=2,
        learning_rate=1e-3,
        kl_beta=0.04,
        clip_eps=0.2,
        logprob_chunk_size=3,
        token_weight_mode="dr_grpo",
        efficiency_weight=0.1,
        efficiency_budget_calls=20,
        max_seq_len=32,
        max_grad_norm=0.5,
        reasoning_effort="off",
    )
    trainer = MLXHarnessGRPOTrainer(_SmallLM(), cfg, apply_lora=True)

    # Zero-spread all-pass group skips update cleanly with 0.0 loss and grad_norm.
    uniform_group = [
        MLXRolloutEpisode(prompt_ids=(1, 2, 3), completion_ids=(4, 5, 6), correctness=1.0, n_tool_calls=2),
        MLXRolloutEpisode(prompt_ids=(1, 2, 3), completion_ids=(7, 8, 9), correctness=1.0, n_tool_calls=18),
    ]
    m_skip = trainer.train_step(uniform_group, out_dir=tmp_path)
    assert m_skip.skipped is True
    assert m_skip.loss == 0.0
    assert m_skip.grad_norm == 0.0

    # Verify MLXHarnessRLConfig quantization validation accepts supported modes and rejects CUDA-only modes.
    assert MLXHarnessRLConfig(model="synthetic", quantization=None).quantization is None
    assert MLXHarnessRLConfig(model="synthetic", quantization="none").quantization is None
    assert MLXHarnessRLConfig(model="synthetic", quantization="affine4").quantization == "affine4"
    assert MLXHarnessRLConfig(model="synthetic", quantization="4bit").quantization == "4bit"
    assert MLXHarnessRLConfig(model="synthetic", quantization="8bit").quantization == "8bit"
    with pytest.raises(ValueError, match="Unsupported MLX quantization"):
        MLXHarnessRLConfig(model="synthetic", quantization="nf4")
    with pytest.raises(ValueError, match="Unsupported MLX quantization"):
        MLXHarnessRLConfig(model="synthetic", quantization="fp8")

    # Zero-active-token batch (all completion tokens truncated by max_seq_len) skips without updating weights.
    from mlx.utils import tree_flatten

    before_params = {
        k: mx.array(v) for k, v in tree_flatten(trainer.model.trainable_parameters())
    }
    mx.eval(before_params)
    truncated_group = [
        MLXRolloutEpisode(
            prompt_ids=tuple(range(1, 35)),
            completion_ids=(10, 11, 12),
            correctness=1.0,
            episode_id="ep-trunc-win",
        ),
        MLXRolloutEpisode(
            prompt_ids=tuple(range(1, 35)),
            completion_ids=(13, 14, 15),
            correctness=0.0,
            episode_id="ep-trunc-lose",
        ),
    ]
    m_trunc = trainer.train_step(truncated_group, out_dir=tmp_path)
    assert m_trunc.skipped is True
    assert m_trunc.active_tokens == 0
    assert m_trunc.grad_norm == 0.0
    after_params = dict(tree_flatten(trainer.model.trainable_parameters()))
    mx.eval(after_params)
    for k, old_v in before_params.items():
        assert float(mx.max(mx.abs(after_params[k] - old_v)).item()) == 0.0

    # Mixed group with explicit stale old_logprobs triggers PPO clipping + dr_grpo loss.
    mixed_group = [
        MLXRolloutEpisode(
            prompt_ids=(1, 2, 3),
            completion_ids=(4, 5, 6, 7),
            old_logprobs=(-10.0, -10.0, -10.0, -10.0),
            correctness=1.0,
            n_tool_calls=4,
            episode_id="ep-win",
            segment_idx=0,
        ),
        MLXRolloutEpisode(
            prompt_ids=(1, 2, 3),
            completion_ids=(8, 9, 10),
            old_logprobs=(-10.0, -10.0, -10.0),
            correctness=0.0,
            n_tool_calls=12,
            episode_id="ep-lose",
            segment_idx=0,
        ),
    ]
    m_train = trainer.train_step(mixed_group, out_dir=tmp_path)
    assert m_train.skipped is False
    assert math.isfinite(m_train.loss)
    assert m_train.grad_norm > 0.0
    assert m_train.active_tokens == 7
    assert m_train.clip_frac > 0.0
    assert (tmp_path / "metrics.jsonl").is_file()


# ---------------------------------------------------------------------------
# 5. Real Apple Silicon MLX Live Proof on Locally Cached Qwen/Qwen3-0.6B
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    _local_qwen3_06b_snapshot() is None,
    reason="Locally cached Qwen/Qwen3-0.6B or MLX not available on this host",
)
def test_live_mlx_qwen3_06b_chunked_identity_reference_toggle_and_export(tmp_path: Path) -> None:
    import mlx.core as mx
    from mlx_lm.tuner.utils import load_adapters
    from mlx_lm.utils import load as mlx_load

    snapshot = _local_qwen3_06b_snapshot()
    assert snapshot is not None

    model, tokenizer = mlx_load(snapshot)

    prompt_a = tokenizer.encode("Write a Python function to sum a list of integers.")
    comp_a_good = tokenizer.encode("def sum_list(xs):\n    return sum(xs)\n")
    comp_a_bad = tokenizer.encode("I cannot help with that request right now.")
    prompt_b = tokenizer.encode("Explain why unit tests catch regressions.")
    comp_b_good = tokenizer.encode("Unit tests verify invariants quickly on every change.")
    comp_b_bad = tokenizer.encode("No answer provided.")

    # Pad into a 2-row verification batch with distinct prompt_lens and seq_lens.
    seq_a = prompt_a + comp_a_good
    seq_b = prompt_b + comp_b_good
    max_len = max(len(seq_a), len(seq_b))
    pad_id = tokenizer.eos_token_id or 0
    tokens = mx.array(
        [
            seq_a + [pad_id] * (max_len - len(seq_a)),
            seq_b + [pad_id] * (max_len - len(seq_b)),
        ],
        dtype=mx.int32,
    )
    prompt_lens = [len(prompt_a), len(prompt_b)]
    seq_lens = [len(seq_a), len(seq_b)]

    # Capture untouched original base model logits BEFORE attaching LoRA.
    orig_base_logits = model(tokens[:, :-1]).astype(mx.float32)
    orig_log_z = mx.logsumexp(orig_base_logits, axis=-1)
    orig_chosen = mx.take_along_axis(orig_base_logits, tokens[:, 1:][..., None], axis=-1).squeeze(-1)
    orig_full_lp = orig_chosen - orig_log_z
    mx.eval(orig_base_logits, orig_full_lp)

    # 1. Verify chunked_sequence_logprobs matches full unchunked model(tokens) to < 1e-4.
    chunk_lp, mask = chunked_sequence_logprobs(
        model,
        tokens,
        prompt_lens,
        chunk_size=7,
        seq_lens=seq_lens,
        use_checkpoint=False,
    )
    mx.eval(chunk_lp, mask)
    expected_masked = mx.where(mask, orig_full_lp, mx.array(0.0, dtype=mx.float32))
    chunk_max_diff = float(mx.max(mx.abs(chunk_lp - expected_masked)).item())
    assert chunk_max_diff < 1e-4, f"chunked logprob max diff {chunk_max_diff} >= 1e-4"

    # 2. Attach LoRA (clamping lora_layers cleanly) and run 2 real GRPO optimizer steps.
    cfg = MLXHarnessRLConfig(
        model="Qwen/Qwen3-0.6B",
        lora_rank=8,
        lora_alpha=16.0,
        lora_layers=4,
        learning_rate=5e-4,
        group_size=2,
        kl_beta=0.04,
        clip_eps=0.2,
        logprob_chunk_size=7,
        token_weight_mode="uniform",
        max_seq_len=256,
        max_grad_norm=1.0,
        seed=42,
        reasoning_effort="low",
    )
    trainer = MLXHarnessGRPOTrainer(
        model=model,
        config=cfg,
        tokenizer=tokenizer,
        apply_lora=True,
        pad_token_id=pad_id,
    )
    assert trainer.num_lora_layers == 4
    assert trainer.lora_parameters == {"rank": 8, "scale": 2.0, "dropout": 0.0}

    episodes_step_one = [
        MLXRolloutEpisode(
            prompt_ids=tuple(prompt_a),
            completion_ids=tuple(comp_a_good),
            correctness=1.0,
            group_id="group-a",
        ),
        MLXRolloutEpisode(
            prompt_ids=tuple(prompt_a),
            completion_ids=tuple(comp_a_bad),
            correctness=0.0,
            group_id="group-a",
        ),
    ]
    episodes_step_two = [
        MLXRolloutEpisode(
            prompt_ids=tuple(prompt_b),
            completion_ids=tuple(comp_b_good),
            correctness=1.0,
            group_id="group-b",
        ),
        MLXRolloutEpisode(
            prompt_ids=tuple(prompt_b),
            completion_ids=tuple(comp_b_bad),
            correctness=0.0,
            group_id="group-b",
        ),
    ]

    m_first = trainer.train_step(episodes_step_one)
    m_second = trainer.train_step(episodes_step_two)
    for m in (m_first, m_second):
        assert not m.skipped
        assert math.isfinite(m.loss)
        assert math.isfinite(m.grad_norm) and m.grad_norm > 0.0
        assert m.active_tokens > 0

    # Active LoRA weights MUST have moved away from the original base model.
    active_logits = trainer.model(tokens[:, :-1]).astype(mx.float32)
    mx.eval(active_logits)
    active_move = float(mx.max(mx.abs(active_logits - orig_base_logits)).item())
    assert active_move > 1e-4, f"LoRA weights did not move after 2 steps (diff={active_move})"

    # 3. Inside BaseReferenceContext, logits MUST match untouched original base to < 1e-6 (0.0!).
    with BaseReferenceContext(trainer.model):
        ref_logits = trainer.model(tokens[:, :-1]).astype(mx.float32)
        mx.eval(ref_logits)
    ref_diff = float(mx.max(mx.abs(ref_logits - orig_base_logits)).item())
    assert ref_diff < 1e-6, f"BaseReferenceContext deviated from base model by {ref_diff}"

    # Exiting BaseReferenceContext restores exact active LoRA outputs.
    restored_logits = trainer.model(tokens[:, :-1]).astype(mx.float32)
    mx.eval(restored_logits)
    assert float(mx.max(mx.abs(restored_logits - active_logits)).item()) == 0.0

    # 4. Adapter-only export writes small adapters.safetensors + adapter_config.json + metrics.jsonl.
    out_dir = trainer.save_adapter(tmp_path / "mlx_adapter")
    weights_file = out_dir / "adapters.safetensors"
    config_file = out_dir / "adapter_config.json"
    metrics_file = out_dir / "metrics.jsonl"
    assert weights_file.is_file()
    assert config_file.is_file()
    assert metrics_file.is_file()
    assert weights_file.stat().st_size < 20 * 1024 * 1024

    saved_cfg = json.loads(config_file.read_text(encoding="utf-8"))
    assert saved_cfg["fine_tune_type"] == "lora"
    assert saved_cfg["num_layers"] == 4
    assert saved_cfg["lora_parameters"] == {"rank": 8, "scale": 2.0, "dropout": 0.0}
    assert saved_cfg["trained_reasoning"] == {"effort": "low", "thinking": None}

    metric_lines = [
        json.loads(line)
        for line in metrics_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(metric_lines) == 2

    # Round-trip reload with mlx_lm.tuner.utils.load_adapters reproduces exact trained logits.
    fresh_model, _ = mlx_load(snapshot)
    load_adapters(fresh_model, str(out_dir))
    reloaded_logits = fresh_model(tokens[:, :-1]).astype(mx.float32)
    mx.eval(reloaded_logits)
    reload_diff = float(mx.max(mx.abs(reloaded_logits - active_logits)).item())
    assert reload_diff < 1e-5, f"Reloaded adapter diff {reload_diff}"


@pytest.mark.skipif(
    _local_qwen3_06b_snapshot() is None,
    reason="Locally cached Qwen/Qwen3-0.6B or MLX not available on this host",
)
def test_live_mlx_qwen3_06b_affine4_quantization_reference_zero_diff_and_local_env_rollout(
    tmp_path: Path,
) -> None:
    import mlx.core as mx
    from mlx import nn
    from mlx_lm.tuner.lora import LoRALinear

    from actuator.recipes.pipeline import EXIT_OK, run_pipeline_recipe
    from actuator.recipes.stages import PipelineRecipe, StepSpec

    snapshot = _local_qwen3_06b_snapshot()
    assert snapshot is not None

    # 1. Verify from_pretrained(..., quantization="affine4") quantizes linear layers before LoRA
    #    and BaseReferenceContext reproduces exact 0.0 diff against the quantized base after steps.
    cfg_q4 = MLXHarnessRLConfig(
        model="Qwen/Qwen3-0.6B",
        quantization="affine4",
        lora_rank=8,
        lora_alpha=16.0,
        lora_layers=4,
        learning_rate=5e-4,
        group_size=2,
        kl_beta=0.04,
        clip_eps=0.2,
        logprob_chunk_size=16,
        max_seq_len=256,
        reasoning_effort="off",
    )
    trainer_q4 = MLXHarnessGRPOTrainer.from_pretrained(cfg_q4, local_files_only=True)
    quant_linears = [
        mod
        for _name, mod in trainer_q4.model.named_modules()
        if isinstance(mod, nn.QuantizedLinear)
    ]
    wrapped_q4 = [
        mod
        for _name, mod in trainer_q4.model.named_modules()
        if isinstance(mod, LoRALinear) and isinstance(mod.linear, nn.QuantizedLinear)
    ]
    assert len(quant_linears) > 0, "Expected QuantizedLinear layers after affine4 quantization"
    assert len(wrapped_q4) > 0, "Expected LoRALinear wrapping QuantizedLinear layers"

    tok = trainer_q4.tokenizer
    p_ids = tok.encode("Compute 7 * 6.")
    c_win = tok.encode("The answer is 42.")
    c_lose = tok.encode("I do not know.")
    probe_seq = p_ids + c_win
    probe_tokens = mx.array([probe_seq], dtype=mx.int32)

    with BaseReferenceContext(trainer_q4.model):
        base_q4_logits = trainer_q4.model(probe_tokens[:, :-1]).astype(mx.float32)
        mx.eval(base_q4_logits)

    step_m = trainer_q4.train_step(
        [
            MLXRolloutEpisode(
                prompt_ids=tuple(p_ids),
                completion_ids=tuple(c_win),
                correctness=1.0,
                group_id="g-q4",
            ),
            MLXRolloutEpisode(
                prompt_ids=tuple(p_ids),
                completion_ids=tuple(c_lose),
                correctness=0.0,
                group_id="g-q4",
            ),
        ]
    )
    assert not step_m.skipped
    assert math.isfinite(step_m.loss) and step_m.grad_norm > 0.0

    active_q4_logits = trainer_q4.model(probe_tokens[:, :-1]).astype(mx.float32)
    mx.eval(active_q4_logits)
    assert float(mx.max(mx.abs(active_q4_logits - base_q4_logits)).item()) > 1e-4

    with BaseReferenceContext(trainer_q4.model):
        post_ref_logits = trainer_q4.model(probe_tokens[:, :-1]).astype(mx.float32)
        mx.eval(post_ref_logits)
    assert float(mx.max(mx.abs(post_ref_logits - base_q4_logits)).item()) == 0.0

    q4_out = trainer_q4.save_adapter(tmp_path / "q4_adapter")
    q4_meta = json.loads((q4_out / "adapter_config.json").read_text(encoding="utf-8"))
    assert q4_meta["quantization"] == "affine4"

    # 2. Live end-to-end local MLX pipeline step with env:tool-call (no pre-tokenized episodes!).
    env_pipe = PipelineRecipe(
        model="Qwen/Qwen3-0.6B",
        harness="pi",
        harness_versions={"pi": "0.85.1"},
        acl_scope="org",
        steps=(
            StepSpec(
                id="train_mlx_env",
                kind="harness_adapter",
                config={
                    "engine": "mlx",
                    "harness": "pi",
                    "lora_rank": 8,
                    "lora_alpha": 16,
                    "lora_layers": 2,
                    "group_size": 2,
                    "kl_beta": 0.04,
                    "logprob_chunk_size": 32,
                    "max_seq_len": 512,
                    "max_completion_tokens": 24,
                    "reasoning_effort": "off",
                    "local_files_only": True,
                },
                recipe={
                    "quantization": "affine4",
                    "lora": {"r": 8, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
                    "transform": {"kind": "grpo", "environment": "env:tool-call"},
                    "budget": {"steps": 1},
                    "training": {
                        "engine": "mlx",
                        "learning_rate": 1e-5,
                        "beta": 0.04,
                        "max_length": 512,
                        "enable_thinking": False,
                    },
                    "eval": {"mode": "none", "strict_gate": False},
                    "export": {"format": "adapter"},
                },
            ),
        ),
        deliver="train_mlx_env",
        report=str(tmp_path / "run_mlx_env"),
    )
    env_res = run_pipeline_recipe(
        env_pipe,
        out_dir=tmp_path / "run_mlx_env",
        overwrite=True,
    )
    assert env_res.exit_code == EXIT_OK
    adapter_dir = tmp_path / "run_mlx_env" / "export-adapter"
    assert (adapter_dir / "adapters.safetensors").is_file()
    cfg_written = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg_written["quantization"] == "affine4"
    assert cfg_written["acl_scope"] == "org"
    assert cfg_written["trained_reasoning"] == {"effort": None, "thinking": False}
    metrics_lines = [
        json.loads(line)
        for line in (adapter_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(metrics_lines) == 1


# ---------------------------------------------------------------------------
# 6. Relative Group Judge (Parsing, Position Debiasing, Failure Semantics, Compat)
# ---------------------------------------------------------------------------


def test_parse_group_judge_spec_variants() -> None:
    cfg_openai = parse_group_judge_spec("judge:group:gpt-4o-mini")
    assert cfg_openai.model == "gpt-4o-mini"
    assert cfg_openai.num_permutations == 2
    assert cfg_openai.max_tokens == 512

    cfg_ollama = parse_group_judge_spec("judge:group:ollama/llama3.1:8b?permutations=4&rubric=Be+brief")
    assert cfg_ollama.model == "llama3.1:8b"
    assert cfg_ollama.base_url == "http://localhost:11434/v1"
    assert cfg_ollama.api_key == "ollama"
    assert cfg_ollama.num_permutations == 4
    assert cfg_ollama.rubric == "Be brief"

    cfg_vllm = parse_group_judge_spec("judge:group:vllm/meta-llama/Llama-3.1-8B-Instruct")
    assert cfg_vllm.model == "meta-llama/Llama-3.1-8B-Instruct"
    assert cfg_vllm.base_url == "http://localhost:8000/v1"

    cfg_custom = parse_group_judge_spec(
        "judge:group:my-grader@http://127.0.0.1:9001/v1?permutations=3&max_tokens=768&timeout=15"
    )
    assert cfg_custom.model == "my-grader"
    assert cfg_custom.base_url == "http://127.0.0.1:9001/v1"
    assert cfg_custom.num_permutations == 3
    assert cfg_custom.max_tokens == 768
    assert cfg_custom.timeout == pytest.approx(15.0)

    with pytest.raises(ValueError, match="judge:group:"):
        parse_group_judge_spec("judge:gpt-4o-mini")
    with pytest.raises(ValueError, match="no model"):
        parse_group_judge_spec("judge:group:")
    with pytest.raises(ValueError, match=">= 2"):
        parse_group_judge_spec("judge:group:gpt-4o-mini?permutations=1")
    with pytest.raises(ValueError, match="does not support local CLI providers"):
        parse_group_judge_spec("judge:group:cli:claude")

    cfg_anth = parse_group_judge_spec(
        "judge:group:anthropic/claude-sonnet-4-5?permutations=2&mask_pii=true"
    )
    assert cfg_anth.provider_kind == "anthropic"
    assert cfg_anth.model == "claude-sonnet-4-5"
    assert cfg_anth.api_key_env == "ANTHROPIC_API_KEY"
    assert cfg_anth.raw_spec == "anthropic/claude-sonnet-4-5"
    assert cfg_anth.mask_pii is True


def test_group_judge_position_debiasing_cancels_linear_bias() -> None:
    # Construct 4 candidates with distinct intrinsic qualities.
    intrinsic = {
        "cand-alpha": 0.72,
        "cand-beta": 0.45,
        "cand-gamma": 0.60,
        "cand-delta": 0.55,
    }
    completions = list(intrinsic.keys())
    # Linear position bias (+0.10 per display slot centered at 1.5) is strong enough that a
    # single forward pass wrongly ranks cand-delta (0.55 + 0.15 = 0.70) above cand-alpha
    # (0.72 - 0.15 = 0.57)!
    slot_bias = (-0.15, -0.05, 0.05, 0.15)
    assert intrinsic["cand-alpha"] + slot_bias[0] < intrinsic["cand-delta"] + slot_bias[3]

    seen_orders: list[list[str]] = []

    def biased_transport(
        _url: str,
        payload: dict[str, Any],
        _headers: dict[str, str],
        _timeout: float,
    ) -> dict[str, Any]:
        user_msg = payload["messages"][-1]["content"]
        # Extract candidate names in displayed order.
        order: list[str] = []
        for line in user_msg.splitlines():
            stripped = line.strip()
            if stripped in intrinsic:
                order.append(stripped)
        assert len(order) == 4
        seen_orders.append(order)
        scores = [round(intrinsic[name] + slot_bias[slot], 6) for slot, name in enumerate(order)]
        return {
            "choices": [{"message": {"content": json.dumps({"scores": scores, "reason": "ok"})}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }

    # With num_permutations=2 (forward + reverse) and num_permutations=4 (two balanced pairs),
    # linear position bias cancels to exact 0.0 for every rollout.
    for n_perms in (2, 4):
        seen_orders.clear()
        judge = GroupJudge(
            GroupJudgeConfig(
                model="claude-sonnet-4-5",
                base_url="http://127.0.0.1:9999/v1",
                num_permutations=n_perms,
            ),
            transport=biased_transport,
        )
        res = judge.grade_group_sync(prompt="Solve task", completions=completions)
        assert res.ok
        assert len(seen_orders) == n_perms
        assert len(res.scores) == 4
        for idx, name in enumerate(completions):
            assert res.scores[idx] == pytest.approx(intrinsic[name], abs=1e-6)
        assert judge.accounting.calls == n_perms
        assert judge.accounting.succeeded == n_perms
        assert judge.accounting.total_tokens == 120 * n_perms

    # Permutations are deterministic for identical prompts.
    p_first = build_group_permutations(4, 4, seed_key="same prompt")
    p_second = build_group_permutations(4, 4, seed_key="same prompt")
    assert p_first == p_second
    assert p_first[0] == (0, 1, 2, 3)
    assert p_first[1] == (3, 2, 1, 0)


def test_group_judge_strict_failure_semantics_and_retries() -> None:
    # 1. Persistent HTTP 500 -> returns None / math.nan, never fabricates 0.0.
    def always_500(_url: str, _payload: Any, _headers: Any, _timeout: float) -> dict[str, Any]:
        raise _HTTPErrorInfo(500, "HTTP 500: server error")

    judge_fail = GroupJudge(
        GroupJudgeConfig(
            model="gpt-4o-mini",
            max_retries=1,
            retry_backoff=0.001,
            num_permutations=2,
        ),
        transport=always_500,
    )
    res_fail = judge_fail.grade_group_sync(prompt="q", completions=["a", "b", "c"])
    assert not res_fail.ok
    assert res_fail.scores == [None, None, None]
    assert judge_fail.accounting.failed == 2

    reward_fn = group_judge_reward(
        "judge:group:gpt-4o-mini?max_retries=0&permutations=2",
        transport=always_500,
    )
    out = reward_fn(completions=["a", "b"], prompts=["p", "p"])
    assert out == [None, None]

    reward_fn_nan = group_judge_reward(
        "judge:group:gpt-4o-mini?max_retries=0&permutations=2",
        transport=always_500,
        nan_on_error=True,
    )
    out_nan = reward_fn_nan(completions=["a", "b"], prompts=["p", "p"])
    assert len(out_nan) == 2
    assert all(isinstance(v, float) and math.isnan(v) for v in out_nan)

    # 2. Partial failure (perm 0 succeeds, perm 1 returns malformed JSON) -> strict failure (None/NaN).
    call_counter = {"n": 0}

    def half_bad(_url: str, _payload: Any, _headers: Any, _timeout: float) -> dict[str, Any]:
        call_counter["n"] += 1
        if call_counter["n"] == 1:
            return {"choices": [{"message": {"content": '{"scores": [0.9, 0.2]}'}}]}
        return {"choices": [{"message": {"content": "not valid json"}}]}

    judge_partial = GroupJudge(
        GroupJudgeConfig(model="gpt-4o-mini", max_retries=0, num_permutations=2),
        transport=half_bad,
    )
    res_partial = judge_partial.grade_group_sync(prompt="q", completions=["a", "b"])
    assert not res_partial.ok
    assert res_partial.scores == [None, None]
    assert judge_partial.accounting.parse_failed == 1

    # 3. Transient retryable HTTP 503 succeeds on retry.
    transient_state = {"calls": 0}

    def flaky_once(_url: str, _payload: Any, _headers: Any, _timeout: float) -> dict[str, Any]:
        transient_state["calls"] += 1
        if transient_state["calls"] == 1:
            raise _HTTPErrorInfo(503, "HTTP 503: busy")
        return {"choices": [{"message": {"content": "<think>compare</think>{\"scores\": [0.8, 0.4]}"}}]}

    judge_retry = GroupJudge(
        GroupJudgeConfig(
            model="gpt-4o-mini",
            max_retries=2,
            retry_backoff=0.001,
            num_permutations=2,
        ),
        transport=flaky_once,
    )
    res_retry = judge_retry.grade_group_sync(prompt="q", completions=["a", "b"])
    assert res_retry.ok
    assert res_retry.scores == [pytest.approx(0.6), pytest.approx(0.6)]
    assert judge_retry.accounting.retries == 1

    # 4. Parser strictness: wrong length, out-of-range, unclosed <think>, mapping form.
    assert parse_group_scores('{"scores": [0.5, 0.7]}', 3)[0] is None
    assert parse_group_scores('{"scores": [1.5, 0.2]}', 2)[0] is None
    assert parse_group_scores("<think>unfinished reasoning", 2)[0] is None
    assert parse_group_scores('{"scores": {"1": 0.9, "2": 0.3}}', 2)[0] == [0.9, 0.3]


def test_group_judge_reward_interleaved_prompts_preserve_order() -> None:
    def deterministic_transport(
        _url: str,
        payload: dict[str, Any],
        _headers: dict[str, str],
        _timeout: float,
    ) -> dict[str, Any]:
        content = payload["messages"][-1]["content"]
        # Assign 0.9 to completions containing "good", 0.1 to "bad".
        scores = []
        for block in content.split("### Candidate ")[1:]:
            scores.append(0.9 if "good" in block else 0.1)
        return {"choices": [{"message": {"content": json.dumps({"scores": scores})}}]}

    logged: dict[str, float] = {}
    reward_fn = group_judge_reward(
        "judge:group:claude-sonnet-4-5?permutations=2",
        transport=deterministic_transport,
    )
    prompts = ["p-a", "p-b", "p-a", "p-b"]
    completions = ["good-a", "bad-b", "bad-a", "good-b"]
    scores = reward_fn(
        completions=completions,
        prompts=prompts,
        log_metric=lambda k, v: logged.__setitem__(k, v),
    )
    assert scores == [pytest.approx(0.9), pytest.approx(0.1), pytest.approx(0.1), pytest.approx(0.9)]
    assert logged["group_judge/failed_frac"] == 0.0


def test_check_group_judge_compatibility_invariants() -> None:
    # 1. Efficiency shaper with judge:group: is incompatible.
    rep_eff = check_group_judge_compatibility(
        "judge:group:claude-sonnet-4-5?permutations=2",
        efficiency_weight=0.1,
    )
    assert not rep_eff.ok
    assert [f.code for f in rep_eff.incompatible] == ["efficiency_shaper_with_group_judge"]

    # 2. Same-family Verdict judge is incompatible (even with distracting ?query params).
    rep_verdict = check_group_judge_compatibility(
        "judge:group:vllm/openai/gpt-4o-mini@http://127.0.0.1:8000/v1?rubric=Compare+against+llama/claude&permutations=3",
        verdict_judge_model="judge:gpt-4o",
        policy_model="Qwen/Qwen3-4B",
    )
    assert not rep_verdict.ok
    assert [f.code for f in rep_verdict.incompatible] == ["judge_group_same_family_as_verdict"]

    # 3. Same-family Policy model is incompatible (prevents self-judging collapse).
    rep_policy = check_group_judge_compatibility(
        "judge:group:ollama:qwen3:32b?rubric=prefer+concise/direct&permutations=2",
        verdict_judge_model="judge:gpt-4o",
        policy_model="Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c",
    )
    assert not rep_policy.ok
    assert [f.code for f in rep_policy.incompatible] == ["judge_group_same_family_as_policy"]

    # 4. Deterministic verifier present emits degraded (overridable) advisory, still ok=True.
    rep_det = check_group_judge_compatibility(
        "judge:group:claude-sonnet-4-5?permutations=2",
        verdict_judge_model="judge:gpt-4o",
        policy_model="Qwen/Qwen3-4B",
        has_deterministic_verifier=True,
    )
    assert rep_det.ok
    assert [f.code for f in rep_det.degraded] == ["judge_group_with_deterministic_verifier"]
    assert rep_det.degraded[0].overridable is True

    # 5. Clean cross-family configuration has zero findings.
    rep_clean = check_group_judge_compatibility(
        "judge:group:claude-sonnet-4-5?permutations=2",
        efficiency_weight=0.0,
        verdict_judge_model="judge:gpt-4o",
        policy_model="Qwen/Qwen3-4B",
        has_deterministic_verifier=False,
    )
    assert rep_clean.ok
    assert len(rep_clean.findings) == 0


def test_group_judge_anthropic_dispatch_pii_masking_and_shared_semaphore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    import time

    from actuator.probes.reward import spec_problem

    # cli: specs are refused upfront via spec_problem.
    assert spec_problem("judge:group:cli:claude") is not None

    # Anthropic dispatch routes through complete_text_with_usage and masks PII/secrets.
    seen_calls: list[dict[str, Any]] = []

    def _fake_complete(
        parsed: Any,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: float = 120.0,
        mask_pii: bool = False,
        max_retries: int = 2,
    ) -> tuple[str, dict[str, int]]:
        seen_calls.append(
            {
                "kind": parsed.kind,
                "model": parsed.model,
                "prompt": prompt,
                "system_prompt": system_prompt,
                "mask_pii": mask_pii,
            }
        )
        return (
            json.dumps({"scores": [0.8, 0.3], "reason": "ok"}),
            {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
        )

    monkeypatch.setattr("actuator.probes.group_judge.complete_text_with_usage", _fake_complete)
    anth_judge = GroupJudge.from_spec(
        "judge:group:anthropic/claude-sonnet-4-5?permutations=2&mask_pii=true"
    )
    secret_email = "alice@example.com"
    res = anth_judge.grade_group_sync(
        prompt=f"Contact {secret_email} with the answer",
        completions=["answer one", "answer two"],
    )
    assert res.ok
    assert len(seen_calls) == 2
    assert all(c["kind"] == "anthropic" and c["model"] == "claude-sonnet-4-5" for c in seen_calls)
    assert all(c["mask_pii"] is True for c in seen_calls)
    assert all(secret_email not in c["prompt"] for c in seen_calls)

    # Shared semaphore bounds total concurrency across all concurrent groups.
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    def _slow_transport(
        _url: str,
        _payload: dict[str, Any],
        _headers: dict[str, str],
        _timeout: float,
    ) -> dict[str, Any]:
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            time.sleep(0.03)
            return {"choices": [{"message": {"content": '{"scores": [0.7, 0.4]}'}}]}
        finally:
            with lock:
                state["active"] -= 1

    bounded_judge = GroupJudge(
        GroupJudgeConfig(
            model="gpt-4o-mini",
            max_concurrency=2,
            num_permutations=2,
        ),
        transport=_slow_transport,
    )
    groups = [(f"prompt-{i}", ["a", "b"], None, None) for i in range(4)]
    results = bounded_judge.grade_groups_sync(groups)
    assert len(results) == 4
    assert all(r.ok for r in results)
    assert state["peak"] <= 2, f"Concurrency exceeded max_concurrency=2: peak={state['peak']}"


def test_measure_grade_skips_non_finite_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    if importlib.util.find_spec("trl") is None or importlib.util.find_spec("transformers") is None:
        pytest.skip("trl/transformers not installed")
    from actuator.adapters.trl.measure import grade

    def _flaky_reward(**_kwargs: Any) -> list[float | None]:
        return [0.8, math.nan, None, math.inf, -math.inf]

    monkeypatch.setattr(
        "actuator.probes.reward.reward_functions",
        lambda _reward, _rows: ([_flaky_reward], [1.0]),
    )
    plan = {
        "rows": [{"prompt": f"p{i}"} for i in range(5)],
        "shape": "prompt-only",
    }
    measured = {
        "completions": [f"c{i}" for i in range(5)],
        "completion_ids": [[1] for _ in range(5)],
    }
    totals = grade("fake-reward", plan, measured)
    assert totals == [pytest.approx(0.8), 0.0, 0.0, 0.0, 0.0]
    assert all(math.isfinite(v) for v in totals)

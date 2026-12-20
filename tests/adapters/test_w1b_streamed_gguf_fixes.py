"""Zero-torch tests for streamed packed-GGUF GRPO (multi-shard GGUF, VRAM planner, logprobs, CLI, stop_after_round)."""

from __future__ import annotations

import math
import os
import stat
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from actuator.adapters.trl.appliance import _output_dir
from actuator.adapters.trl.sequential_grpo import (
    LlamaServerRolloutBackend,
    _nvml_cuda_uuid,
    _query_pid_gpu_used_gib,
)
from actuator.cli._main import _apply_cli_overrides_to_recipe
from actuator.compress._gguf_io import (
    GGML_TYPE_BY_NAME,
    GGUF_VALUE_STRING,
    GGUF_VALUE_UNSIGNED_16,
    GGUF_VALUE_UNSIGNED_32,
    GGUFKVEntry,
    encode_kv_value,
    write_gguf_atomic,
)
from actuator.errors import ActuatorRefusal
from actuator.eval.quantized import (
    _LLAMA_SERVER_FLAGS_CACHE,
    build_llama_server_rollout_cmd,
    parse_llama_server_completion_logprobs,
    plan_llama_server_offload,
    resolve_complete_gguf_shards,
)
from actuator.recipes.schema import parse_recipe


def _write_min_gguf(
    path: Path,
    *,
    tensors: list[tuple[str, tuple[int, ...], int]],
    arch: str = "qwen3moe",
    block_count: int = 2,
    head_count: int = 32,
    head_count_kv: int = 8,
    key_length: int = 128,
    value_length: int = 128,
    embedding_length: int = 4096,
    split_count: int | None = None,
) -> Path:
    kv = [
        GGUFKVEntry("general.architecture", GGUF_VALUE_STRING, encode_kv_value(GGUF_VALUE_STRING, arch)),
        GGUFKVEntry(f"{arch}.block_count", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, block_count)),
        GGUFKVEntry(f"{arch}.attention.head_count", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, head_count)),
        GGUFKVEntry(f"{arch}.attention.head_count_kv", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, head_count_kv)),
        GGUFKVEntry(f"{arch}.attention.key_length", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, key_length)),
        GGUFKVEntry(f"{arch}.attention.value_length", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, value_length)),
        GGUFKVEntry(f"{arch}.embedding_length", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, embedding_length)),
    ]
    if split_count is not None:
        kv.append(
            GGUFKVEntry("split.count", GGUF_VALUE_UNSIGNED_16, encode_kv_value(GGUF_VALUE_UNSIGNED_16, split_count))
        )
    f32 = GGML_TYPE_BY_NAME["f32"].type_id
    t_specs = [(name, dims, f32, b"\x00" * nbytes) for name, dims, nbytes in tensors]
    write_gguf_atomic(path, version=3, kv_entries=kv, tensors=t_specs)
    return path


def _make_fake_llama_server(tmp_path: Path, name: str, help_text: str) -> Path:
    script = tmp_path / name
    script.write_text(f"#!/bin/sh\necho '{help_text}'\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    _LLAMA_SERVER_FLAGS_CACHE.pop(str(script), None)
    return script


def test_codex1_hub_multishard_symlinks_and_completeness(tmp_path: Path) -> None:
    blobs = tmp_path / "blobs"
    snap = tmp_path / "snapshots" / "rev123" / "Q4_K_M"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)

    b1 = _write_min_gguf(
        blobs / "sha256_aaaa1111",
        tensors=[("blk.0.attn_q.weight", (64, 64), 64 * 64 * 4)],
        block_count=2,
        split_count=2,
    )
    b2 = _write_min_gguf(
        blobs / "sha256_bbbb2222",
        tensors=[("blk.1.ffn_gate_exps.weight", (64, 64), 64 * 64 * 4)],
        block_count=2,
        split_count=2,
    )
    s1 = snap / "Model-00001-of-00002.gguf"
    s2 = snap / "Model-00002-of-00002.gguf"
    s1.symlink_to(b1)
    s2.symlink_to(b2)

    # Logical symlink paths preserve numbered shard names and discover BOTH shards.
    shards = resolve_complete_gguf_shards(s1)
    assert shards == (s1, s2)
    assert shards[0].name == "Model-00001-of-00002.gguf"

    plan = plan_llama_server_offload(s1, context=2048)
    assert plan["shard_count"] == 2
    assert plan["is_moe"] is True  # MoE tensor lives in shard 2!

    # Dereferenced hash blob with split.count=2 MUST fail loudly.
    with pytest.raises(ActuatorRefusal, match="split.count=2"):
        resolve_complete_gguf_shards(b1)

    # Missing numbered sibling MUST fail loudly everywhere.
    s2.unlink()
    with pytest.raises(ActuatorRefusal, match="missing shard"):
        resolve_complete_gguf_shards(s1)
    with pytest.raises(ActuatorRefusal, match="missing shard"):
        plan_llama_server_offload(s1, context=2048)


def test_codex2_and_codex20_stop_after_round_output_dir_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("actuator.adapters.trl.appliance.launched_processes", lambda _r: (1, 0))
    run_dir = tmp_path / "run"
    scratch = str(tmp_path / "scratch")
    gguf_file = _write_min_gguf(
        tmp_path / "toy.gguf",
        tensors=[("blk.0.attn_q.weight", (32, 32), 32 * 32 * 4)],
        block_count=1,
    )

    streamed_raw: dict[str, Any] = {
        "model": str(gguf_file),
        "budget": {"steps": 10},
        "transform": {
            "kind": "grpo",
            "dataset": str(tmp_path / "prompts.jsonl"),
            "reward": "exact_match",
        },
        "training": {
            "use_vllm": False,
            "offload_layers": "auto",
            "save_steps": 0,
            "stop_after_round": 1,
        },
    }
    streamed_recipe = parse_recipe(streamed_raw)
    # Explicit stop_after_round MUST keep <run>/checkpoints even when save_steps == 0!
    assert _output_dir(streamed_recipe, run_dir, scratch) == str(run_dir / "checkpoints")

    # Default save_steps=None on streamed packed-GGUF GRPO also keeps <run>/checkpoints.
    streamed_default = parse_recipe(
        {
            **streamed_raw,
            "training": {"use_vllm": False, "offload_layers": "auto"},
        }
    )
    assert _output_dir(streamed_default, run_dir, scratch) == str(run_dir / "checkpoints")

    # CLI _apply_cli_overrides_to_recipe accepts --stop-after-round on streamed packed-GGUF GRPO.
    cli_defaults: dict[str, Any] = {
        "eval_mode": None,
        "strict_gate": False,
        "export_mode": None,
        "canary": None,
        "judge": None,
        "control": None,
    }
    updated = _apply_cli_overrides_to_recipe(streamed_default, **cli_defaults, stop_after_round=2)
    assert updated.trainer_settings.stop_after_round == 2

    # Sequential vLLM with save_steps=0 + stop_after_round=1 also keeps <run>/checkpoints.
    seq_recipe = parse_recipe(
        {
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "budget": {"steps": 10},
            "transform": {
                "kind": "grpo",
                "dataset": str(tmp_path / "prompts.jsonl"),
                "reward": "exact_match",
            },
            "training": {
                "use_vllm": True,
                "vllm_mode": "sequential",
                "save_steps": 0,
                "stop_after_round": 1,
            },
        }
    )
    assert _output_dir(seq_recipe, run_dir, scratch) == str(run_dir / "checkpoints")

    # Non-streamed resident GGUF GRPO rejects --stop-after-round in CLI.
    resident_recipe = parse_recipe(
        {
            **streamed_raw,
            "training": {"use_vllm": False, "offload_layers": "none"},
        }
    )
    with pytest.raises(ActuatorRefusal, match="stop-after-round"):
        _apply_cli_overrides_to_recipe(resident_recipe, **cli_defaults, stop_after_round=1)


def test_codex16_vram_kv_no_artificial_cap_and_zero_free_bytes(tmp_path: Path) -> None:
    gguf = _write_min_gguf(
        tmp_path / "kv32.gguf",
        tensors=[("blk.0.attn_q.weight", (32, 32), 32 * 32 * 4)],
        arch="llama",
        block_count=32,
        head_count=32,
        head_count_kv=8,
        key_length=128,
        value_length=128,
    )
    # 32 layers * 32768 ctx * 8 kv_heads * 128 dim * 2 (K+V) * 2 bytes (F16) = 4.000 GiB exact!
    plan_f16 = plan_llama_server_offload(gguf, context=32768, vram_limit_gb=24.0)
    assert plan_f16["kv_est_gib"] == 4.0

    # Quantized KV scales down cleanly.
    plan_q4 = plan_llama_server_offload(gguf, context=32768, kv_quant="q4_0", vram_limit_gb=24.0)
    assert plan_q4["kv_est_gib"] < 1.3

    # Partial offload (joint per-layer KV + weights) fits cleanly on 5 GiB instead of falsely
    # rejecting when all-layers KV (4.0 GiB) exceeds remaining budget (5.0 - 0.6 - 1.25 = 3.15 GiB).
    plan_partial = plan_llama_server_offload(gguf, context=32768, vram_limit_gb=5.0)
    assert plan_partial["uses_cpu_offload"] is True
    assert 0 < plan_partial["ngl"] < 32
    assert plan_partial["kv_est_gib"] + plan_partial["est_gpu_weight_gib"] <= 3.16

    # Explicit cpu_moe=False forces all 32 layers + full 4.0 GiB KV onto GPU -> MUST refuse loudly.
    with pytest.raises(ActuatorRefusal, match="Insufficient GPU VRAM"):
        plan_llama_server_offload(gguf, context=32768, vram_limit_gb=5.0, cpu_moe=False)

    # Budget smaller than CUDA scratch + paused baseline MUST refuse loudly.
    with pytest.raises(ActuatorRefusal, match="Insufficient GPU VRAM"):
        plan_llama_server_offload(gguf, context=32768, vram_limit_gb=1.5)

    # Measured gpu_free_bytes == 0 MUST be honored as 0 free bytes (never treated as missing!).
    with pytest.raises(ActuatorRefusal, match="Insufficient GPU VRAM"):
        plan_llama_server_offload(gguf, context=2048, gpu_free_bytes=0)

    # Hybrid SSM/attention GGUF charges KV ONLY for attention layers (8/32 -> 1.0 GiB, not 4.0 GiB).
    hybrid_tensors = [
        (f"blk.{i}.{'attn_k' if (i + 1) % 4 == 0 else 'ssm_in'}.weight", (32, 32), 32 * 32 * 4)
        for i in range(32)
    ]
    hybrid_gguf = _write_min_gguf(
        tmp_path / "hybrid32.gguf",
        tensors=hybrid_tensors,
        arch="qwen35",
        block_count=32,
        head_count=32,
        head_count_kv=8,
        key_length=128,
        value_length=128,
    )
    plan_hybrid = plan_llama_server_offload(hybrid_gguf, context=32768, vram_limit_gb=24.0)
    assert plan_hybrid["total_attn_layers"] == 8
    assert plan_hybrid["kv_est_gib"] == 1.0


def test_codex17_nit1_nit3_gpu_pin_split_mode_uuid_and_ncpu_moe_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gguf = _write_min_gguf(
        tmp_path / "moe.gguf",
        tensors=[
            ("blk.0.attn_q.weight", (32, 32), 32 * 32 * 4),
            ("blk.0.ffn_gate_exps.weight", (32, 32), 32 * 32 * 4),
            ("blk.1.ffn_gate_exps.weight", (32, 32), 32 * 32 * 4),
        ],
        block_count=2,
    )
    full_bin = _make_fake_llama_server(
        tmp_path,
        "llama-server-full",
        "--no-webui -sm --split-mode --main-gpu --cpu-moe --n-cpu-moe --fit --load-mode",
    )
    cmd = build_llama_server_rollout_cmd(full_bin, gguf, port=18080, context=2048)
    assert "-sm" in cmd and cmd[cmd.index("-sm") + 1] == "none"
    assert "--main-gpu" in cmd and cmd[cmd.index("--main-gpu") + 1] == "0"

    # Nit 3: explicit integer cpu_moe (< n_layers) refuses cleanly if --n-cpu-moe is unsupported.
    old_bin = _make_fake_llama_server(tmp_path, "llama-server-old", "--no-webui --cpu-moe")
    with pytest.raises(ActuatorRefusal, match="--n-cpu-moe"):
        plan_llama_server_offload(gguf, cpu_moe=1, server_bin=old_bin)

    # Nit 1: NVML UUID uses uppercase "GPU-" prefix.
    assert _nvml_cuda_uuid("gpu-dead-beef") == "GPU-dead-beef"
    seen_uuids: list[bytes] = []
    fake_pynvml = types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByUUID=lambda b: (seen_uuids.append(b), "h")[1],
        nvmlDeviceGetHandleByIndex=lambda i: "h",
        nvmlDeviceGetComputeRunningProcesses=lambda h: [
            types.SimpleNamespace(pid=os.getpid(), usedGpuMemory=512 * 1024 * 1024)
        ],
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)
    gib = _query_pid_gpu_used_gib(os.getpid(), 0, gpu_uuid="gpu-1234-abcd")
    assert gib == pytest.approx(0.5)
    assert seen_uuids == [b"GPU-1234-abcd"]

    # Codex #17: LlamaServerRolloutBackend.start ALWAYS overwrites multi-GPU CUDA_VISIBLE_DEVICES.
    captured_env: dict[str, str] = {}

    class _AbortPopen:
        def __init__(self, cmd_arg, **kwargs):
            captured_env.update(kwargs.get("env") or {})
            raise RuntimeError("stop-after-env-capture")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr("actuator.eval.quantized.resolve_llama_server_bin", lambda **kw: full_bin)
    monkeypatch.setattr(
        "actuator.adapters.trl.sequential_grpo._query_gpu_mem_bytes_nvidia_smi",
        lambda **kw: None,
    )
    monkeypatch.setattr("actuator.adapters.trl.sequential_grpo.subprocess.Popen", _AbortPopen)

    backend = LlamaServerRolloutBackend(
        base_gguf=gguf,
        tokenizer=None,
        work_dir=tmp_path / "work",
        gpu_index=1,
        gpu_uuid="gpu-aaaa-bbbb",
    )
    with pytest.raises(RuntimeError, match="stop-after-env-capture"):
        backend.start(policy_path=None, is_lora=False, round_idx=1)
    assert captured_env["CUDA_VISIBLE_DEVICES"] == "GPU-aaaa-bbbb"


def test_codex18_strict_llama_server_logprobs() -> None:
    # Impossible prob <= 0 or > 1 + 1e-5 MUST raise (never fabricate math.log(1e-30)).
    for bad_prob in (0.0, -0.1, 1.001, float("nan"), float("inf")):
        with pytest.raises(RuntimeError, match="prob out of valid range"):
            parse_llama_server_completion_logprobs(
                {
                    "tokens": [42],
                    "completion_probabilities": [{"id": 42, "prob": bad_prob}],
                    "content": "x",
                    "stop_type": "eos",
                }
            )

    # Empty tokens MUST reject non-empty content or missing completion_probabilities.
    with pytest.raises(RuntimeError, match="non-empty 'content'"):
        parse_llama_server_completion_logprobs(
            {"tokens": [], "completion_probabilities": [], "content": "leaked", "stop_type": "eos"}
        )
    with pytest.raises(RuntimeError, match="omitted 'completion_probabilities'"):
        parse_llama_server_completion_logprobs({"tokens": [], "content": "", "stop_type": "eos"})

    # Clean empty response and valid sampled probs pass with exact math.log(prob).
    assert parse_llama_server_completion_logprobs(
        {"tokens": [], "completion_probabilities": [], "content": "", "stop_type": "eos"}
    ) == ([], [], "", "stop")
    tids, lps, text, finish = parse_llama_server_completion_logprobs(
        {
            "tokens": [7, 8],
            "completion_probabilities": [{"id": 7, "prob": 0.5}, {"id": 8, "prob": 0.25}],
            "content": "ok",
            "stop_type": "eos",
        }
    )
    assert tids == [7, 8]
    assert lps == [pytest.approx(math.log(0.5)), pytest.approx(math.log(0.25))]
    assert text == "ok"
    assert finish == "stop"


def test_codex13_eval_streamed_gguf_via_llama_server_routes_baseline_and_trained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.adapters.trl.appliance import _eval_streamed_gguf_via_llama_server
    from actuator.adapters.trl.sequential_grpo import TrainerPauseState
    from actuator.eval.runtime import RuntimeProfile

    events: list[tuple[str, Any]] = []

    class _FakeModel:
        def __init__(self) -> None:
            self.peft_config = {"default": object()}
            self.generation_config = types.SimpleNamespace(max_new_tokens=64)

        def generate(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Naive HF generate() must NEVER be called during streamed GGUF eval!")

        def save_pretrained(self, dest: str, **kwargs: Any) -> None:
            Path(dest).mkdir(parents=True, exist_ok=True)
            (Path(dest) / "adapter_config.json").write_text("{}", encoding="utf-8")
            events.append(("save_pretrained", Path(dest).name))

    class _FakeTok:
        def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
            return {"input_ids": [1, 2, 3]}

    class _FakeBackend:
        gpu_index = 0
        gpu_uuid = "gpu-0000"
        max_model_len = 2048
        seed = 42

        def start(
            self,
            *,
            policy_path: Path | None,
            is_lora: bool,
            round_idx: int,
            baseline_used_gib: float | None = None,
        ) -> None:
            events.append(("start", is_lora, policy_path is not None))

        def generate_eval_completion(
            self,
            prompt_token_ids: list[int],
            *,
            max_tokens: int,
            temperature: float = 0.0,
            seed: int | None = None,
            stop: tuple[str, ...] = (),
        ) -> tuple[list[int], str, bool]:
            events.append(("gen", temperature))
            return [9, 10], "4", True

        def stop(self) -> dict[str, Any]:
            events.append(("stop", True))
            return {"cleared": True, "verified": True, "leaked_pids": []}

    monkeypatch.setattr(
        "actuator.adapters.trl.sequential_grpo._resolve_model_exec_device",
        lambda m: "cpu",
    )
    monkeypatch.setattr(
        "actuator.adapters.trl.sequential_grpo.pause_trainer_for_rollout",
        lambda *a, **kw: (events.append(("pause", True)), TrainerPauseState(device="cpu", vram_after_pause_gib=0.5))[1],
    )
    monkeypatch.setattr(
        "actuator.adapters.trl.sequential_grpo.resume_trainer_after_rollout",
        lambda *a, **kw: events.append(("resume", True)),
    )

    trainer = types.SimpleNamespace(
        model=_FakeModel(),
        optimizer=None,
        ref_model=None,
        _pause_hook=None,
        _resume_hook=None,
    )
    reading = RuntimeProfile("5.0", "cuda", "bfloat16", 32, apply_chat_template=False, seed=42)
    heldout_plan = {
        "metric": "reward",
        "rows": [{"prompt": "2+2=", "answer": "4"}],
        "max_new_tokens": 16,
        "examples": 1,
        "samples": 1,
    }
    pack = types.SimpleNamespace(name="toy", prompts=("2+2=",))

    # Baseline: is_lora=False, zero HF generate() calls
    ho_base, packs_base = _eval_streamed_gguf_via_llama_server(
        trainer,
        _FakeTok(),
        _FakeBackend(),
        heldout_plan=heldout_plan,
        packs={"toy": pack},
        heldout_reward=lambda rows, comps: [1.0 if c == r["answer"] else 0.0 for r, c in zip(rows, comps, strict=True)],
        reading=reading,
        use_adapter=False,
        seed=42,
        run_dir=tmp_path,
        phase_tag="baseline",
    )
    assert ho_base.values == (1.0,)
    assert ho_base.answers == ("4",)
    assert ho_base.answers_eos == (True,)
    assert packs_base == {"toy": ["4"]}
    assert events == [
        ("pause", True),
        ("start", False, False),
        ("gen", 0.0),
        ("gen", 0.0),
        ("stop", True),
        ("resume", True),
    ]

    # Trained: exports PEFT adapter and launches with is_lora=True
    events.clear()
    ho_trained, _ = _eval_streamed_gguf_via_llama_server(
        trainer,
        _FakeTok(),
        _FakeBackend(),
        heldout_plan=heldout_plan,
        packs={},
        heldout_reward=lambda rows, comps: [1.0 for _ in comps],
        reading=reading,
        use_adapter=True,
        seed=42,
        run_dir=tmp_path,
        phase_tag="trained",
    )
    assert ho_trained.values == (1.0,)
    assert ("save_pretrained", "eval_lora") in events
    assert ("start", True, True) in events
    assert events[-2:] == [("stop", True), ("resume", True)]


def test_w1b_final_probe_no_answer_leak_optional_evals_and_pause_teardown_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression coverage for Probe answer isolation, optional evals, atomic pause rollback, and failed teardown uninstall."""
    from actuator.adapters.trl.appliance import (
        _eval_streamed_gguf_via_llama_server,
        discard_scratch,
    )
    from actuator.adapters.trl.fastpath.layer_stream import (
        _HANDLE_ATTR,
        LayerStreamHandle,
        _ResidentPauseController,
        uninstall_layer_stream,
    )
    from actuator.adapters.trl.sequential_grpo import TrainerPauseState, pause_trainer_for_rollout
    from actuator.eval.runtime import RuntimeProfile
    from actuator.probes.pack import Probe

    # 1. Probe dataclass MUST encode probe.text ONLY (never str(Probe) leaking answer/check).
    seen_texts: list[str] = []
    seen_chat_turns: list[Any] = []

    class _RecordingTok:
        chat_template = "chat-tpl"

        def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
            seen_texts.append(text)
            return {"input_ids": [1, 2, 3]}

        def apply_chat_template(self, turns: list[Any], **kwargs: Any) -> dict[str, list[int]]:
            seen_chat_turns.append(turns)
            return {"input_ids": [10, 11, 12]}

    class _StubBackend:
        gpu_index = 0
        gpu_uuid = "gpu-0000"
        max_model_len = 2048
        seed = 42

        def start(self, **kw: Any) -> None:
            pass

        def generate_eval_completion(self, prompt_ids: list[int], **kw: Any) -> tuple[list[int], str, bool]:
            return [9], "4", True

        def stop(self) -> dict[str, Any]:
            return {"cleared": True, "verified": True, "leaked_pids": []}

    monkeypatch.setattr("actuator.adapters.trl.sequential_grpo._resolve_model_exec_device", lambda m: "cpu")
    monkeypatch.setattr(
        "actuator.adapters.trl.sequential_grpo.pause_trainer_for_rollout",
        lambda *a, **kw: TrainerPauseState(device="cpu", vram_after_pause_gib=0.5),
    )
    monkeypatch.setattr("actuator.adapters.trl.sequential_grpo.resume_trainer_after_rollout", lambda *a, **kw: None)

    trainer = types.SimpleNamespace(
        model=types.SimpleNamespace(generation_config=types.SimpleNamespace(max_new_tokens=32)),
        optimizer=None,
        ref_model=None,
        _pause_hook=None,
        _resume_hook=None,
    )
    reading = RuntimeProfile("5.0", "cuda", "bfloat16", 32, apply_chat_template=False, seed=42)
    plain_pack = types.SimpleNamespace(
        name="math",
        chat=False,
        prompts=(Probe(id="p1", text="Compute 2+2.", answer="SECRET_ANSWER_4", check="json_schema"),),
    )
    chat_pack = types.SimpleNamespace(
        name="refusals",
        chat=True,
        prompts=(Probe(id="r1", text="Say hello safely.", answer="SECRET_REFUSAL", check="check_xyz"),),
    )
    extra_out: dict[str, tuple[list[str], list[bool]]] = {}
    _eval_streamed_gguf_via_llama_server(
        trainer,
        _RecordingTok(),
        _StubBackend(),
        heldout_plan=None,
        packs={"math": plain_pack, "refusals": chat_pack},
        heldout_reward=None,
        reading=reading,
        use_adapter=False,
        seed=42,
        run_dir=tmp_path,
        phase_tag="baseline",
        extra_prompt_groups={"general_canary": ([{"prompt": "Canary Q1"}], 64)},
        extra_outputs=extra_out,
    )
    assert seen_texts == ["Compute 2+2.", "Canary Q1"]
    assert all("SECRET_ANSWER_4" not in t and "json_schema" not in t and "Probe(" not in t for t in seen_texts)
    assert seen_chat_turns == [[{"role": "user", "content": "Say hello safely."}]]
    assert extra_out == {"general_canary": (["4"], [True])}

    # 2. Atomic pause rollback when CUDA cleanup/telemetry fails, and restore=False on uninstall/discard_scratch.
    restored_calls: list[str] = []

    class _FakeCuda:
        def __init__(self, *, fail_empty_cache: bool = False) -> None:
            self.fail_empty_cache = fail_empty_cache

        def is_available(self) -> bool:
            return True

        def synchronize(self, dev: Any = None) -> None:
            pass

        def empty_cache(self) -> None:
            if self.fail_empty_cache:
                raise RuntimeError("cuda cleanup boom")

        def ipc_collect(self) -> None:
            pass

    fake_torch_fail = types.SimpleNamespace(
        device=lambda d: types.SimpleNamespace(type="cuda"),
        cuda=_FakeCuda(fail_empty_cache=True),
        nn=types.SimpleNamespace(Module=object),
        Tensor=type("_T", (), {}),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_fail)
    monkeypatch.setitem(
        sys.modules,
        "actuator.adapters.trl.fastpath.checkpoint",
        types.SimpleNamespace(clear_staging=lambda: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "actuator.adapters.trl.fastpath.gguf_kernels",
        types.SimpleNamespace(clear_scratch_cache=lambda: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "actuator.adapters.trl.progress",
        types.SimpleNamespace(ROWS=types.SimpleNamespace(flush=lambda: None)),
    )
    monkeypatch.setattr(
        "actuator.adapters.trl.fastpath.layer_stream.offload_resident_gpu_state",
        lambda m, **kw: {"params": [("p",)], "buffers": [], "offloaded_bytes": 128},
    )
    monkeypatch.setattr(
        "actuator.adapters.trl.fastpath.layer_stream.restore_resident_gpu_state",
        lambda pstate, **kw: (restored_calls.append("restored"), 1)[1],
    )

    dummy_model = types.SimpleNamespace()
    ctrl = _ResidentPauseController(model=dummy_model, target_device="cuda:0")
    with pytest.raises(RuntimeError, match="cuda cleanup boom"):
        ctrl.pause()
    assert ctrl._paused is False
    assert ctrl._pause_state is None
    assert restored_calls == ["restored"]

    # Also verify pause_trainer_for_rollout rolls back when query_gpu_used_gib raises.
    fake_torch_ok = types.SimpleNamespace(
        device=lambda d: types.SimpleNamespace(type="cuda"),
        cuda=_FakeCuda(fail_empty_cache=False),
        nn=types.SimpleNamespace(Module=object),
        Tensor=type("_T", (), {}),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_ok)
    monkeypatch.setattr(
        "actuator.adapters.trl.sequential_grpo.query_gpu_used_gib",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("nvml telemetry boom")),
    )
    resumed_ls: list[bool] = []
    ls_stub = types.SimpleNamespace(
        active=True,
        pause=lambda: {"paused": True},
        resume=lambda: resumed_ls.append(True),
    )
    m_with_ls = types.SimpleNamespace(**{_HANDLE_ATTR: ls_stub})
    with pytest.raises(RuntimeError, match="nvml telemetry boom"):
        pause_trainer_for_rollout(m_with_ls, device=types.SimpleNamespace(type="cuda"))
    assert resumed_ls == [True]

    # uninstall_layer_stream(model, restore=False) / discard_scratch MUST NOT restore GPU weights.
    restored_calls.clear()
    ctrl_ok = _ResidentPauseController(model=dummy_model, target_device="cuda:0")
    ctrl_ok.pause()
    assert ctrl_ok._paused is True
    plan: Any = types.SimpleNamespace(active=False)
    handle = LayerStreamHandle(model=dummy_model, plan=plan, controller=ctrl_ok)
    setattr(dummy_model, _HANDLE_ATTR, handle)
    fake_trainer = types.SimpleNamespace(
        model=dummy_model,
        actuator_layer_stream=False,
        actuator_scratch_finalizer=lambda: None,
    )
    discard_scratch(fake_trainer)
    assert restored_calls == []
    assert ctrl_ok._paused is False
    assert getattr(dummy_model, _HANDLE_ATTR, None) is None

    # Explicit uninstall_layer_stream(model, restore=True) DOES restore paused weights.
    ctrl_restore = _ResidentPauseController(model=dummy_model, target_device="cuda:0")
    ctrl_restore.pause()
    setattr(dummy_model, _HANDLE_ATTR, LayerStreamHandle(model=dummy_model, plan=plan, controller=ctrl_restore))
    uninstall_layer_stream(dummy_model, restore=True)
    assert restored_calls == ["restored"]


def test_w1b_r3_cuda_rollback_drops_refs_before_empty_cache_and_bool_sliding_window_kv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression coverage for CUDA rollback ref-dropping before empty_cache and boolean sliding_window_pattern KV budgeting."""
    import gc
    import weakref

    from actuator.adapters.trl.fastpath.layer_stream import offload_resident_gpu_state
    from actuator.adapters.trl.sequential_grpo import pause_trainer_for_rollout
    from actuator.compress._gguf_io import GGUF_VALUE_ARRAY, GGUF_VALUE_BOOL
    from actuator.eval.quantized import _estimate_gguf_kv_cache_bytes_by_layer

    # 1. Original CUDA optimizer tensors MUST be collectable BEFORE empty_cache() & telemetry!
    class _FakeTensor:
        def __init__(self, device: str, tag: str, *, fail_on_cpu: bool = False) -> None:
            self.device = device
            self.tag = tag
            self.fail_on_cpu = fail_on_cpu

        @property
        def is_cuda(self) -> bool:
            return self.device.startswith("cuda")

        @property
        def is_meta(self) -> bool:
            return False

        def numel(self) -> int:
            return 16

        def element_size(self) -> int:
            return 4

        def detach(self) -> _FakeTensor:
            return self

        def to(self, target: Any, non_blocking: bool = False) -> _FakeTensor:
            if str(target) == "cpu" and self.fail_on_cpu:
                raise MemoryError("simulated host RAM OOM")
            return _FakeTensor(str(target), self.tag)

    alive_during_empty_cache: list[bool] = []
    alive_during_telemetry: list[bool] = []
    orig_ref_holder: list[weakref.ref[Any]] = []

    class _TrackingCuda:
        def is_available(self) -> bool:
            return True

        def synchronize(self, dev: Any = None) -> None:
            pass

        def empty_cache(self) -> None:
            gc.collect()
            alive_during_empty_cache.append(orig_ref_holder[0]() is not None)

        def ipc_collect(self) -> None:
            pass

    fake_torch = types.SimpleNamespace(
        Tensor=_FakeTensor,
        cuda=_TrackingCuda(),
        nn=types.SimpleNamespace(Module=object),
        device=lambda d: types.SimpleNamespace(type=str(d).split(":")[0]),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    def _check_telemetry(*args: Any, **kwargs: Any) -> tuple[float, float]:
        gc.collect()
        alive_during_telemetry.append(orig_ref_holder[0]() is not None)
        return 0.5, 24.0

    monkeypatch.setattr("actuator.adapters.trl.sequential_grpo.query_gpu_used_gib", _check_telemetry)

    opt_tensor = _FakeTensor("cuda:0", "exp_avg")
    orig_ref_holder.append(weakref.ref(opt_tensor))
    opt_state: dict[Any, Any] = {"p0": {"exp_avg": opt_tensor}}
    del opt_tensor
    fake_opt = types.SimpleNamespace(state=opt_state, zero_grad=lambda set_to_none=True: None)
    fake_model = types.SimpleNamespace(parameters=lambda: iter([]), to=lambda d: None)

    pstate = pause_trainer_for_rollout(
        fake_model, fake_opt, device=types.SimpleNamespace(type="cpu")
    )
    assert pstate.vram_after_pause_gib == 0.5
    # Original CUDA optimizer tensor was ALREADY garbage-collected before empty_cache & telemetry!
    assert alive_during_empty_cache == [False]
    assert alive_during_telemetry == [False]
    assert opt_state["p0"]["exp_avg"].device == "cpu"

    # Rollback on telemetry failure still restores CPU copy back onto original CUDA device!
    opt_tensor_rb = _FakeTensor("cuda:0", "exp_avg_rb")
    opt_state_rb: dict[Any, Any] = {"p0": {"exp_avg": opt_tensor_rb}}
    del opt_tensor_rb
    fake_opt_rb = types.SimpleNamespace(state=opt_state_rb, zero_grad=lambda set_to_none=True: None)
    monkeypatch.setattr(
        "actuator.adapters.trl.sequential_grpo.query_gpu_used_gib",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("telemetry failed")),
    )
    with pytest.raises(RuntimeError, match="telemetry failed"):
        pause_trainer_for_rollout(fake_model, fake_opt_rb, device=types.SimpleNamespace(type="cpu"))
    assert opt_state_rb["p0"]["exp_avg"].device == "cuda:0"

    # Also verify offload_resident_gpu_state drops CUDA refs immediately and rolls back via CPU copies!
    class _FakeParam:
        def __init__(self, data: _FakeTensor) -> None:
            self.data = data
            self.grad = None

        @property
        def is_cuda(self) -> bool:
            return self.data.is_cuda

        @property
        def is_meta(self) -> bool:
            return False

        @property
        def device(self) -> str:
            return self.data.device

        def numel(self) -> int:
            return self.data.numel()

    p1_data = _FakeTensor("cuda:0", "p1")
    p1_ref = weakref.ref(p1_data)
    p1 = _FakeParam(p1_data)
    del p1_data
    p2_fail = _FakeParam(_FakeTensor("cuda:0", "p2", fail_on_cpu=True))

    class _FakeMod:
        def __init__(self, params: list[tuple[str, Any]]) -> None:
            self._params = params
            self._buffers: dict[str, Any] = {}

        def modules(self) -> list[Any]:
            return [self]

        def named_parameters(self, recurse: bool = False) -> list[tuple[str, Any]]:
            return list(self._params)

    # Mid-offload failure on p2 rolls p1 cleanly back to cuda:0 (without ever retaining orig CUDA tensor).
    with pytest.raises(MemoryError, match="host RAM OOM"):
        offload_resident_gpu_state(_FakeMod([("p1", p1), ("p2", p2_fail)]))
    assert p1.device == "cuda:0"
    gc.collect()
    assert p1_ref() is None

    # 2. Honor Boolean sliding_window_pattern arrays & conservative hybrid fallback in KV budgeting!
    #    4-layer alternating model: layers 0, 2 are sliding_window=4096; layers 1, 3 are full context=32768!
    by_bool = _estimate_gguf_kv_cache_bytes_by_layer(
        n_layers=4,
        context=32768,
        parallel=1,
        kv_quant="f16",
        head_count=32,
        head_count_kv=8,
        key_length=128,
        value_length=128,
        embedding_length=4096,
        sliding_window=4096,
        sliding_window_pattern=[True, False, True, False],
    )
    # 1 layer * 8 heads * 256 (K+V) * 2 bytes = 4096 bytes/token
    assert by_bool[0] == 4096 * 4096
    assert by_bool[1] == 32768 * 4096
    assert by_bool[2] == 4096 * 4096
    assert by_bool[3] == 32768 * 4096

    #    End-to-end GGUF header with BOOL array sliding_window_pattern via plan_llama_server_offload!
    sw_gguf = tmp_path / "alt_bool_sw.gguf"
    arch = "gemma2"
    kv_entries = [
        GGUFKVEntry("general.architecture", GGUF_VALUE_STRING, encode_kv_value(GGUF_VALUE_STRING, arch)),
        GGUFKVEntry(f"{arch}.block_count", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, 4)),
        GGUFKVEntry(f"{arch}.attention.head_count", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, 32)),
        GGUFKVEntry(f"{arch}.attention.head_count_kv", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, 8)),
        GGUFKVEntry(f"{arch}.attention.key_length", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, 128)),
        GGUFKVEntry(f"{arch}.attention.value_length", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, 128)),
        GGUFKVEntry(f"{arch}.embedding_length", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, 4096)),
        GGUFKVEntry(f"{arch}.attention.sliding_window", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, 4096)),
        GGUFKVEntry(
            f"{arch}.attention.sliding_window_pattern",
            GGUF_VALUE_ARRAY,
            encode_kv_value(GGUF_VALUE_ARRAY, (GGUF_VALUE_BOOL, [True, False, True, False])),
        ),
    ]
    f32 = GGML_TYPE_BY_NAME["f32"].type_id
    write_gguf_atomic(
        sw_gguf,
        version=3,
        kv_entries=kv_entries,
        tensors=[(f"blk.{i}.attn_k.weight", (32, 32), f32, b"\x00" * (32 * 32 * 4)) for i in range(4)],
    )
    sw_plan = plan_llama_server_offload(sw_gguf, context=32768, vram_limit_gb=24.0)
    expected_gib = round(sum(by_bool.values()) / (1024**3), 3)
    assert sw_plan["kv_est_gib"] == expected_gib

    #    Integer stride sliding_window_pattern = 4: layers 0,1,2 -> 4096; layer 3 -> 32768.
    by_stride = _estimate_gguf_kv_cache_bytes_by_layer(
        n_layers=4,
        context=32768,
        parallel=1,
        kv_quant="f16",
        head_count=32,
        head_count_kv=8,
        key_length=128,
        value_length=128,
        embedding_length=4096,
        sliding_window=4096,
        sliding_window_pattern=4,
    )
    assert [by_stride[i] for i in range(4)] == [4096 * 4096, 4096 * 4096, 4096 * 4096, 32768 * 4096]

    #    Truncated boolean mask or unrecognized hybrid indicator -> conservatively charges FULL context on all layers!
    for unestablished in ([True, False], "alternating", True):
        by_cons = _estimate_gguf_kv_cache_bytes_by_layer(
            n_layers=4,
            context=32768,
            parallel=1,
            kv_quant="f16",
            head_count=32,
            head_count_kv=8,
            key_length=128,
            value_length=128,
            embedding_length=4096,
            sliding_window=4096,
            sliding_window_pattern=unestablished,
        )
        assert all(v == 32768 * 4096 for v in by_cons.values())

    #    Per-layer sliding_window list shorter than n_layers caps ONLY explicitly positive entries.
    by_short_sw = _estimate_gguf_kv_cache_bytes_by_layer(
        n_layers=4,
        context=32768,
        parallel=1,
        kv_quant="f16",
        head_count=32,
        head_count_kv=8,
        key_length=128,
        value_length=128,
        embedding_length=4096,
        sliding_window=[4096, 0],
    )
    assert [by_short_sw[i] for i in range(4)] == [4096 * 4096, 32768 * 4096, 32768 * 4096, 32768 * 4096]

    #    Bare scalar sliding_window WITHOUT an explicit per-layer mask/stride (e.g. Gemma2,
    #    whose GGUF converter emits only scalar sliding_window while alternating full & sliding layers)
    #    MUST conservatively charge FULL context on all layers!
    by_scalar_only = _estimate_gguf_kv_cache_bytes_by_layer(
        n_layers=4,
        context=32768,
        parallel=1,
        kv_quant="f16",
        head_count=32,
        head_count_kv=8,
        key_length=128,
        value_length=128,
        embedding_length=4096,
        sliding_window=4096,
        sliding_window_pattern=None,
    )
    assert all(v == 32768 * 4096 for v in by_scalar_only.values())

    gemma2_scalar_gguf = tmp_path / "gemma2_scalar_sw.gguf"
    gemma2_kv = [
        GGUFKVEntry("general.architecture", GGUF_VALUE_STRING, encode_kv_value(GGUF_VALUE_STRING, "gemma2")),
        GGUFKVEntry("gemma2.block_count", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, 4)),
        GGUFKVEntry("gemma2.attention.head_count", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, 32)),
        GGUFKVEntry("gemma2.attention.head_count_kv", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, 8)),
        GGUFKVEntry("gemma2.attention.key_length", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, 128)),
        GGUFKVEntry("gemma2.attention.value_length", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, 128)),
        GGUFKVEntry("gemma2.embedding_length", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, 4096)),
        GGUFKVEntry("gemma2.attention.sliding_window", GGUF_VALUE_UNSIGNED_32, encode_kv_value(GGUF_VALUE_UNSIGNED_32, 4096)),
    ]
    write_gguf_atomic(
        gemma2_scalar_gguf,
        version=3,
        kv_entries=gemma2_kv,
        tensors=[(f"blk.{i}.attn_k.weight", (32, 32), f32, b"\x00" * (32 * 32 * 4)) for i in range(4)],
    )
    gemma2_plan = plan_llama_server_offload(gemma2_scalar_gguf, context=32768, vram_limit_gb=24.0)
    assert gemma2_plan["kv_est_gib"] == round((4 * 32768 * 4096) / (1024**3), 3)

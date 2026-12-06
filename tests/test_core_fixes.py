"""Targeted regression tests for core pipeline, engine, RL, control, CLI, and SDK behaviors."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from actuator.errors import ActuatorRefusal


@pytest.fixture(autouse=True)
def _no_model_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every run's download phase fetches the model first; these runs train nothing."""
    from actuator.recipes import pipeline

    monkeypatch.setattr(pipeline, "download", lambda recipe, *, on_bytes=None: None)
    monkeypatch.setattr(pipeline, "_download_total", lambda recipe: 0)


# ---------------------------------------------------------------------------
# 1. Subprocess-launched runs: inside_launch routing, eval_mode=none, --judge
# ---------------------------------------------------------------------------


def test_inside_launch_routes_directly_to_run_recipe(monkeypatch: pytest.MonkeyPatch) -> None:
    from actuator.cli import _main, launch
    from actuator.recipes import flows

    monkeypatch.setattr(launch, "inside_launch", lambda: True)
    pipeline_called = False

    def fail_pipeline():
        nonlocal pipeline_called
        pipeline_called = True
        raise AssertionError("inside_launch must route to run_recipe, not run_pipeline")

    monkeypatch.setattr(launch, "_pipeline_runner", fail_pipeline)
    called_with: list[Any] = []
    monkeypatch.setattr(flows, "run_recipe", lambda a: (called_with.append(a), 0)[1])

    args = SimpleNamespace(recipe="demo.yaml", out="runs/demo")
    rc = _main._run(args, SimpleNamespace())
    assert rc == 0
    assert called_with == [args]
    assert not pipeline_called


def test_after_training_respects_eval_mode_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.recipes import pipeline
    from actuator.recipes.schema import parse_recipe

    data = tmp_path / "train.jsonl"
    data.write_text('{"text": "hello world"}\n', encoding="utf-8")
    recipe = parse_recipe(
        {
            "run": {"id": "no-eval-sub"},
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "transform": {"kind": "sft", "dataset": str(data)},
            "budget": {"steps": 2},
            "eval_mode": "none",
            "export_mode": "adapter",
            "preserve": [],
        }
    )

    run_dir = tmp_path / "run"
    adapter_dir = run_dir / pipeline.ADAPTER_DIR
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")
    (run_dir / pipeline.TRAINED_FILE).write_text(
        json.dumps(
            {
                "training": {"steps": 2, "engine": "actuator"},
                "staged": None,
                "merge": None,
                "stages": [
                    {
                        "name": "train (control omitted)",
                        "status": "completed",
                        "seconds": 0.5,
                        "detail": "2 steps",
                    }
                ],
                "control_summary": None,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        pipeline,
        "baseline",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("baseline must be skipped")),
    )
    monkeypatch.setattr(
        pipeline,
        "_final_measurement",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("_final_measurement must be skipped")
        ),
    )

    args = SimpleNamespace(eval_mode="none", no_eval=False, strict_gate=False, verbose=False)
    rc = pipeline.after_training(recipe, run_dir, args)
    assert rc == 0
    assert (run_dir / pipeline.EXPORT_ADAPTER_DIR / "adapter_config.json").is_file()
    receipt = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["eval_mode"] == "none"
    assert receipt["ship_gate"]["verdict"] == "not_evaluated"
    assert receipt["export"]["performed"] is True


def test_launch_run_argv_preserves_judge_and_parses_cleanly() -> None:
    from actuator.cli import _main, launch

    recipe = SimpleNamespace(
        report="runs/demo",
        eval_mode="strict",
        judge=None,
        export_mode="adapter",
    )
    args = SimpleNamespace(
        recipe="demo.yaml",
        out="runs/demo",
        new_run_id=None,
        eval_mode="strict",
        no_eval=False,
        verify_export=False,
        judge="openai/gpt-4o-mini",
        strict_gate=False,
        export_mode=None,
        canary=False,
        overwrite=False,
        verbose=False,
    )
    argv = launch._run_argv(args, recipe)
    assert "--judge" in argv
    assert argv[argv.index("--judge") + 1] == "openai/gpt-4o-mini"

    parsed = _main.build_parser().parse_args(argv)
    eval_mode, judge, _ = _main.resolve_eval_flags(parsed)
    assert eval_mode == "strict"
    assert judge == "openai/gpt-4o-mini"

    # When eval_mode is none, --judge is omitted.
    args_none = SimpleNamespace(**{**args.__dict__, "eval_mode": "none"})
    argv_none = launch._run_argv(args_none, recipe)
    assert "--judge" not in argv_none


def test_bind_handed_off_sources_handles_empty_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    from actuator.recipes import pipeline

    monkeypatch.setenv(pipeline.ORIGINAL_SOURCES_ENV, "{}")
    sentinel = SimpleNamespace(original_sources={})
    assert pipeline._bind_handed_off_sources(sentinel) is sentinel  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Apple Silicon MLX train_to_artifact unpacking & @revision resolution
# ---------------------------------------------------------------------------


def test_mlx_no_eval_and_training_stage_unpack_path_tuple(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import actuator.adapters.mlx as mlx_adapter
    from actuator.recipes import pipeline
    from actuator.recipes.schema import parse_recipe

    data = tmp_path / "train.jsonl"
    data.write_text('{"text": "hi"}\n', encoding="utf-8")
    recipe = parse_recipe(
        {
            "run": {"id": "mlx-unpack"},
            "model": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
            "transform": {"kind": "sft", "dataset": str(data)},
            "training": {"engine": "mlx"},
            "lora": {},
            "budget": {"steps": 2},
            "eval_mode": "none",
            "preserve": [],
        }
    )

    monkeypatch.setattr(mlx_adapter, "mlx_unavailable", lambda _r=None: None)
    monkeypatch.setattr(mlx_adapter, "mlx_key_notes", lambda _r: {})

    def fake_train(rec: Any, run_dir: Path, *, verbose: bool = False) -> tuple[Path, dict[str, Any]]:
        scored = run_dir / pipeline.SCORED_EXPORT
        scored.mkdir(parents=True, exist_ok=True)
        (scored / "config.json").write_text("{}", encoding="utf-8")
        return scored, {"steps": 2, "engine": "mlx"}

    monkeypatch.setattr(mlx_adapter, "train_to_artifact", fake_train)

    # Path A: _run_no_eval_pipeline
    out_no_eval = tmp_path / "out-no-eval"
    result = pipeline.run_pipeline(recipe, out_dir=out_no_eval, eval_mode="none")
    assert result.exit_code == 0
    assert result.verdict == "not_evaluated"
    assert (out_no_eval / "export-native" / "config.json").is_file()

    # Path B: _training_stage
    out_stage = tmp_path / "out-stage"
    out_stage.mkdir(parents=True)
    rc = pipeline._training_stage(recipe, SimpleNamespace(verbose=False), out_stage)
    assert rc == 0
    trained_doc = json.loads((out_stage / pipeline.TRAINED_FILE).read_text(encoding="utf-8"))
    assert trained_doc["training"]["engine"] == "mlx"
    assert trained_doc["staged"]["format"] == "backend-native"


def test_mlx_eval_resolves_pinned_revision_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.adapters.mlx import eval as mlx_eval
    from actuator.adapters.trl import methods

    resolved_dir = tmp_path / "cached-snap"
    resolved_dir.mkdir()
    seen_specs: list[str] = []

    def fake_pinned_snapshot(spec: str, weights: Any = ()) -> Path:
        seen_specs.append(spec)
        return resolved_dir

    monkeypatch.setattr(methods, "pinned_snapshot", fake_pinned_snapshot)

    assert mlx_eval._resolve_mlx_model("mlx-community/Qwen2.5-0.5B@abc123") == str(resolved_dir)
    assert seen_specs == ["mlx-community/Qwen2.5-0.5B@abc123"]

    # Existing local directory bypasses Hub resolution.
    local_dir = tmp_path / "local-model"
    local_dir.mkdir()
    assert mlx_eval._resolve_mlx_model(str(local_dir)) == str(local_dir)
    assert len(seen_specs) == 1


# ---------------------------------------------------------------------------
# 3. Managed RL environments (env:, vf:, harbor:) with dataset: None
# ---------------------------------------------------------------------------


def test_managed_env_dataset_none_images_and_conversations() -> None:
    from actuator.adapters.trl import appliance
    from actuator.recipes.schema import parse_recipe

    recipe = parse_recipe(
        {
            "run": {"id": "math-env"},
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "transform": {"kind": "grpo", "environment": "env:math-verify", "dataset": None},
            "budget": {"steps": 3},
            "preserve": [],
        }
    )
    assert appliance._images(recipe) is False
    appliance._refuse_untemplated_conversations(recipe)


def test_managed_env_cli_train_does_not_inject_fake_dataset_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.cli import _main
    from actuator.recipes import hardware, train as train_mod

    monkeypatch.setattr(
        hardware,
        "detect",
        lambda: hardware.Machine(
            kind="cuda",
            gpu_memory_gib=(24.0,),
            gpu_ids=("GPU-0",),
            card_memory_gib=(24.0,),
        ),
    )

    monkeypatch.setattr(_main, "_refuse_unavailable", lambda _r, **_: None)
    out_dir = tmp_path / "math-run"
    parser = _main.build_parser()
    args = parser.parse_args(
        [
            "train",
            "env:math-verify",
            "--model",
            "Qwen/Qwen2.5-0.5B-Instruct",
            "--steps",
            "3",
            "--eval",
            "fast",
            "--out",
            str(out_dir),
            "--dry-run",
        ]
    )
    rc = _main._train(args)
    assert rc == 0
    # Verify compile_train leaves transform.dataset unset (not out/data/train.jsonl).
    document, _comments, _local = train_mod.compile_train(
        args,
        mps_available=lambda: False,
        cuda_levers_unavailable=lambda **kw: None,
        vllm_unavailable=lambda _r=None: None,
    )
    assert document["transform"].get("dataset") is None
    assert document["transform"]["environment"] == "env:math-verify"


def test_managed_env_fast_pipeline_runs_without_split_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.adapters.trl import appliance
    from actuator.audit.shipgate import GateVerdict
    from actuator.recipes import pipeline
    from actuator.recipes.schema import parse_recipe

    recipe = parse_recipe(
        {
            "run": {"id": "proof-math-env"},
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "transform": {"kind": "grpo", "environment": "env:math-verify", "dataset": None},
            "budget": {"steps": 3},
            "eval_mode": "fast",
        }
    )

    # Validation must NOT refuse saying dataset (None) is not a training split. (A recipe that
    # declares the held-out check beside an environment alone is refused: it has no examples.)
    pipeline.validate_document(recipe)

    captured: dict[str, Any] = {}

    def fake_single_process(rec: Any, **kwargs: Any) -> dict[str, Any]:
        captured["dataset"] = rec.transform.dataset
        captured["heldout_plan"] = kwargs["heldout_plan"]
        out_dir = kwargs["run_dir"]
        gate = GateVerdict(
            status="not_applicable",
            certified=False,
            blocks_export=False,
            reason="no checks",
            checks=(),
            tolerance=0.05,
            verdict="not_applicable",
        )
        return {
            "training": {"steps": 3, "engine": "actuator"},
            "gate": gate,
            "export": {"performed": True, "formats": ["adapter"], "path": str(out_dir / "export-adapter")},
            "stages": [pipeline.StageRecord("train (native)", "completed", 0.2, "3 steps")],
            "control_summary": None,
            "numerics": {"device": "cuda", "dtype": "bfloat16"},
        }

    monkeypatch.setattr(appliance, "run_single_process", fake_single_process)
    result = pipeline.run_pipeline(recipe, out_dir=tmp_path / "env-run", eval_mode="fast")
    assert result.exit_code == 0
    assert result.verdict == "not_applicable"
    assert captured["dataset"] is None
    assert captured["heldout_plan"] is None
    assert result.receipt is not None
    assert "env:math-verify" in (result.receipt.get("data") or {}).get("split_advisory", "")


# ---------------------------------------------------------------------------
# 4. Multi-GPU Async Agentic RL (--vllm-mode async --gpus >= 2)
# ---------------------------------------------------------------------------


def test_multi_gpu_async_rl_allowed_in_launch_and_compile_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.cli import _main, launch
    from actuator.recipes import hardware, train as train_mod
    from actuator.recipes.schema import parse_recipe

    recipe = parse_recipe(
        {
            "run": {"id": "async-mgpu"},
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "transform": {"kind": "grpo", "environment": "env:math-verify"},
            "training": {"vllm_mode": "async", "use_vllm": True},
            "budget": {"steps": 4},
            "preserve": [],
        }
    )

    monkeypatch.setattr(launch, "_refuse_vllm", lambda _r: None)
    monkeypatch.setattr(launch, "_offload_problem", lambda _r, _c: None)
    monkeypatch.setattr(launch, "visible_gpus", lambda: [("0", 48000), ("1", 48000), ("2", 48000)])
    cards = launch.check(recipe, gpus=2)
    # 2 training ranks + 1 dedicated vLLM server GPU = 3 cards
    assert len(cards) == 3

    monkeypatch.setattr(
        hardware,
        "detect",
        lambda: hardware.Machine(
            kind="cuda",
            gpu_memory_gib=(24.0, 24.0, 24.0),
            gpu_ids=("GPU-0", "GPU-1", "GPU-2"),
            card_memory_gib=(24.0, 24.0, 24.0),
        ),
    )
    parser = _main.build_parser()
    args = parser.parse_args(
        [
            "train",
            "env:math-verify",
            "--model",
            "Qwen/Qwen2.5-0.5B-Instruct",
            "--vllm-mode",
            "async",
            "--gpus",
            "2",
            "--steps",
            "4",
            "--out",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    document, _comments, _local = train_mod.compile_train(
        args,
        mps_available=lambda: False,
        cuda_levers_unavailable=lambda **kw: None,
        vllm_unavailable=lambda _r=None: None,
    )
    assert document["training"]["vllm_mode"] == "async"
    assert args.gpus == 2


# ---------------------------------------------------------------------------
# 5. fastpath/norm.py post-norm safety & fp32-weight bf16 dtype probe
# ---------------------------------------------------------------------------


def test_norm_launches_in_place_restricted_to_known_pre_norm_families(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from actuator.adapters.trl.fastpath import norm as norm_mod

    class _FakeRMSNorm(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(16))
            self.variance_epsilon = 1e-6

        def forward(self, x: Any) -> Any:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon) * self.weight

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=80),
    )
    found = [(_FakeRMSNorm(), "input_layernorm", 0.0, True, "variance_epsilon")]

    # Known pre-norm families get in_place=True (index 7 of launch tuple)
    for fam in ("llama", "mistral", "qwen2", "qwen3"):
        launches = norm_mod._launches(found, model_family=fam)
        assert launches[0][7] is True, f"expected in_place=True for family={fam!r}"

    # Post-norm / unknown / generic architectures MUST get in_place=False
    for fam in ("olmo2", "olmo3", "gemma3", "custom_arch", None):
        launches = norm_mod._launches(found, model_family=fam)
        assert launches[0][7] is False, f"expected in_place=False for family={fam!r}"


def test_probe_norm_arithmetic_distinguishes_fp32_weight_output_dtype() -> None:
    torch = pytest.importorskip("torch")
    from actuator.adapters.trl.fastpath import norm as norm_mod

    class _Bf16PreservingNorm(torch.nn.Module):
        """fp32 weight, casts back to x.dtype (bf16) -> (0.0, False)."""

        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((16,), 1.5, dtype=torch.float32))
            self.variance_epsilon = 1e-6

        def forward(self, x: Any) -> Any:
            y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
            return (y * self.weight).to(x.dtype)

    class _Fp32PromotingNorm(torch.nn.Module):
        """fp32 weight, keeps fp32 output even for bf16 input -> (0.0, True)."""

        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((16,), 1.5, dtype=torch.float32))
            self.variance_epsilon = 1e-6

        def forward(self, x: Any) -> Any:
            y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
            return y * self.weight

    assert norm_mod._probe_norm_arithmetic(_Bf16PreservingNorm(), "variance_epsilon") == (0.0, False)
    assert norm_mod._probe_norm_arithmetic(_Fp32PromotingNorm(), "variance_epsilon") == (0.0, True)


# ---------------------------------------------------------------------------
# 6. --preserve-kl disables fused_loss and forces nll on engine="actuator" SFT
# ---------------------------------------------------------------------------


def test_preserve_kl_disables_fused_loss_and_forces_nll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from actuator.adapters.trl import appliance, fastpath
    from actuator.control.preserve import PreservationAnchor, PreservationAnchorConfig
    from actuator.recipes.schema import parse_recipe

    data = tmp_path / "train.jsonl"
    data.write_text('{"text": "hello world"}\n', encoding="utf-8")
    recipe = parse_recipe(
        {
            "run": {"id": "preserve-kl-sft"},
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "transform": {"kind": "sft", "dataset": str(data)},
            "training": {"engine": "actuator"},
            "budget": {"steps": 2},
            "control": {"preserve": {"kl_coef": 0.05}},
            "preserve": [],
        }
    )

    monkeypatch.setattr(appliance, "launch_engine", lambda: None)
    reason = fastpath._why_not(recipe, "fused_loss")
    assert reason == "disabled while preservation KL anchor computes logits"
    assert appliance._needs_preservation_logits(recipe) is True

    # Verify appliance._sft forces loss_type="nll" on actuator engine and disables Liger on trl.
    trl_mod = pytest.importorskip("trl")

    captured_args: list[Any] = []

    def fake_sft_trainer(**kw: Any) -> Any:
        captured_args.append(kw["args"])
        return SimpleNamespace(
            args=kw["args"],
            data_collator=None,
            padding_free=False,
        )

    monkeypatch.setattr(trl_mod, "SFTTrainer", fake_sft_trainer)
    monkeypatch.setattr(appliance, "_assistant_only_loss", lambda *a, **kw: False)
    monkeypatch.setattr(appliance, "appliance_device", lambda _r: "cpu")

    appliance._sft(recipe, SimpleNamespace(), SimpleNamespace(), [], str(tmp_path / "w1"), 2)
    assert captured_args[-1].loss_type == "nll"

    recipe_trl = parse_recipe(
        {
            "run": {"id": "preserve-kl-trl"},
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "transform": {"kind": "sft", "dataset": str(data)},
            "training": {"engine": "trl", "use_liger_kernel": True},
            "budget": {"steps": 2},
            "control": {"preserve": {"kl_coef": 0.05}},
            "preserve": [],
        }
    )
    appliance._sft(recipe_trl, SimpleNamespace(), SimpleNamespace(), [], str(tmp_path / "w2"), 2)
    assert captured_args[-1].loss_type == "nll"
    assert captured_args[-1].use_liger_kernel is False

    # Verify PreservationAnchor.wrap_compute_loss computes real KL even if orig pops labels.
    class _ToyAdapterModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = torch.nn.Linear(4, 5, bias=False)
            self.delta = torch.nn.Parameter(
                torch.arange(20, dtype=torch.float32).reshape(5, 4) * 0.2
            )
            self._disabled = False

        def disable_adapter(self):
            parent = self

            class _Ctx:
                def __enter__(self_inner):
                    parent._disabled = True

                def __exit__(self_inner, *exc):
                    parent._disabled = False

            return _Ctx()

        def forward(self, input_ids: Any, attention_mask: Any = None, use_cache: bool = False):
            emb = torch.nn.functional.one_hot(input_ids, num_classes=4).float()
            w = self.base.weight if self._disabled else (self.base.weight + self.delta)
            return SimpleNamespace(logits=emb @ w.t())

    model = _ToyAdapterModel()
    trainer = SimpleNamespace(
        state=SimpleNamespace(global_step=0),
        ref_model=None,
        accelerator=None,
        current_gradient_accumulation_steps=1,
        model_accepts_loss_kwargs=False,
        compute_loss_func=None,
    )

    def orig_compute_loss(m: Any, inputs: dict[str, Any], return_outputs: bool = False, num_items_in_batch: Any = None):
        inputs.pop("labels", None)  # mimics custom loss funcs popping labels
        outputs = m(input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"))
        loss = outputs.logits.pow(2).mean()
        return (loss, outputs) if return_outputs else loss

    trainer.compute_loss = orig_compute_loss
    anchor = PreservationAnchor(PreservationAnchorConfig(kl_coef=0.1))
    anchor.wrap_compute_loss(trainer)

    batch = {
        "input_ids": torch.tensor([[0, 1, 2, 3]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1]]),
        "labels": torch.tensor([[0, 1, 2, 3]]),
    }
    base_loss = orig_compute_loss(model, dict(batch))
    total_loss = trainer.compute_loss(model, dict(batch))
    assert anchor.steps_applied == 1
    assert anchor.last_penalty > 0.0
    assert float(total_loss.item()) > float(base_loss.item())


# ---------------------------------------------------------------------------
# 7. --replay-mix PATH:RATIO end-to-end wiring
# ---------------------------------------------------------------------------


def test_replay_mix_cli_refuses_missing_dataset_path() -> None:
    from actuator.cli import _main

    args = SimpleNamespace(
        preserve_kl=None,
        replay_mix="0.1",
        adaptive_kl=None,
    )
    with pytest.raises(ActuatorRefusal, match="PATH:RATIO"):
        _main.parse_control_flags(args)


def test_replay_mix_schema_and_appliance_dataset_wiring(tmp_path: Path) -> None:
    pytest.importorskip("datasets")
    from actuator.adapters.trl import appliance
    from actuator.control import ControlConfig
    from actuator.recipes.schema import normalize_control_dict, parse_recipe

    train_path = tmp_path / "train.jsonl"
    replay_path = tmp_path / "replay.jsonl"
    train_path.write_text(
        "\n".join(json.dumps({"text": f"train-{i}"}) for i in range(8)) + "\n",
        encoding="utf-8",
    )
    replay_path.write_text(
        "\n".join(json.dumps({"text": f"replay-{i}"}) for i in range(4)) + "\n",
        encoding="utf-8",
    )

    # Top-level replay_dataset + replay_ratio folds cleanly into preserve.
    normed = normalize_control_dict({"replay_dataset": str(replay_path), "replay_ratio": 0.2})
    assert normed["preserve"]["replay_dataset"] == str(replay_path)
    assert normed["preserve"]["replay_ratio"] == pytest.approx(0.2)

    ctrl = ControlConfig.from_dict(normed)
    assert ctrl.preserve is not None
    assert ctrl.preserve.replay_dataset == str(replay_path)
    assert ctrl.preserve.replay_ratio == pytest.approx(0.2)

    recipe = parse_recipe(
        {
            "run": {"id": "replay-wire"},
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "transform": {"kind": "sft", "dataset": str(train_path)},
            "budget": {"steps": 2},
            "control": {
                "preserve": {
                    "replay_dataset": str(replay_path),
                    "replay_ratio": 0.2,
                }
            },
            "preserve": [],
        }
    )
    ds = appliance.load_dataset_for(recipe)
    texts = [row["text"] for row in ds]
    # 8 train rows at 20% replay -> 2 replay rows added -> 10 total rows
    assert len(texts) == 10
    assert sum(1 for t in texts if t.startswith("replay-")) == 2
    assert sum(1 for t in texts if t.startswith("train-")) == 8


# ---------------------------------------------------------------------------
# 8. In-process fast eval QLoRA dtype cast & Harbor plan keys
# ---------------------------------------------------------------------------


def test_fused_completion_nll_casts_hidden_to_head_dtype_and_disables_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    torch = pytest.importorskip("torch")
    from actuator.adapters.trl import measure

    seen_use_cache: list[Any] = []
    seen_dtypes: list[tuple[Any, Any]] = []

    class _MixedDtypeBackbone(torch.nn.Module):
        def forward(self, input_ids: Any, attention_mask: Any = None, use_cache: bool = True):
            seen_use_cache.append(use_cache)
            bsz, seq = input_ids.shape
            hidden = torch.ones((bsz, seq, 8), dtype=torch.float32)
            return SimpleNamespace(last_hidden_state=hidden)

    head = torch.nn.Linear(8, 16, bias=False).to(torch.bfloat16)
    backbone = _MixedDtypeBackbone()

    def fake_liger_ce(
        inp: Any,
        weight: Any,
        target: Any,
        bias: Any = None,
        ignore_index: int = -100,
        reduction: str = "none",
    ) -> Any:
        seen_dtypes.append((inp.dtype, weight.dtype))
        assert inp.dtype == weight.dtype, "hidden must be cast to head.weight.dtype before matmul"
        logits = (inp @ weight.t()).float()
        return torch.nn.functional.cross_entropy(
            logits, target, ignore_index=ignore_index, reduction=reduction
        )

    fake_liger_root = types.ModuleType("liger_kernel")
    fake_liger_tr = types.ModuleType("liger_kernel.transformers")
    fake_liger_fn = types.ModuleType("liger_kernel.transformers.functional")
    fake_liger_fn.liger_fused_linear_cross_entropy = fake_liger_ce  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "liger_kernel", fake_liger_root)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers", fake_liger_tr)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers.functional", fake_liger_fn)
    monkeypatch.setattr(measure, "_fused_nll_parts", lambda _m: (backbone, head))
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())

    # Avoid real CUDA .to("cuda:0") while executing the exact _fused_completion_nll body.
    orig_padded = measure._padded

    def cpu_padded(examples: Any, batch_size: int, pad: int):
        for ids, attn, labels in orig_padded(examples, batch_size, pad):
            class _CpuPinned:
                def __init__(self, t: Any) -> None:
                    self._t = t

                def to(self, _dev: Any) -> Any:
                    return self._t

            yield _CpuPinned(ids), _CpuPinned(attn), labels

    monkeypatch.setattr(measure, "_padded", cpu_padded)
    examples = [([2, 3], [4, 5])]
    result = measure._fused_completion_nll(SimpleNamespace(), examples, 1, "cuda:0", pad=0)
    assert result is not None and len(result) == 1
    assert seen_use_cache == [False]
    assert seen_dtypes == [(torch.bfloat16, torch.bfloat16)]


def test_score_in_process_preserves_harbor_plan_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from actuator.adapters.trl import measure

    captured_plans: list[dict[str, Any]] = []

    def fake_heldout(model: Any, tok: Any, plan: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        captured_plans.append(dict(plan))
        return {"metric": plan["metric"], "values": [1.0], "answers": ["ok"]}

    monkeypatch.setattr(measure, "_heldout", fake_heldout)

    class _Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(use_cache=False)

    harbor_plan = {
        "metric": "task_reward",
        "tasks": ["task-alpha", "task-beta"],
        "settings": {"timeout": 30, "agent": "oracle"},
        "rows": [{"prompt": "solve"}],
    }
    measure.score_in_process(_Tiny(), SimpleNamespace(), heldout_rows=harbor_plan)
    assert len(captured_plans) == 1
    assert captured_plans[0]["tasks"] == ["task-alpha", "task-beta"]
    assert captured_plans[0]["settings"] == {"timeout": 30, "agent": "oracle"}
    assert captured_plans[0]["metric"] == "task_reward"


# ---------------------------------------------------------------------------
# 9. Python SDK actuator.train() & actuator.run() fixes
# ---------------------------------------------------------------------------


def test_sdk_find_artifact_detects_export_adapter_and_receipt_export_path(tmp_path: Path) -> None:
    import actuator

    run_dir = tmp_path / "run"
    adapter = run_dir / "export-adapter"
    adapter.mkdir(parents=True)
    assert actuator._find_artifact(run_dir) == adapter

    custom = tmp_path / "custom-export"
    custom.mkdir()
    receipt = {"export": {"performed": True, "path": str(custom)}}
    assert actuator._find_artifact(run_dir, receipt) == custom


def test_sdk_train_preserves_programmatic_control_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.cli import _main
    from actuator.control import ControlConfig, PreservationAnchorConfig
    from actuator.recipes import train as train_mod

    captured_control: list[Any] = []

    def fake_compile_train(args: Any, **kwargs: Any) -> Any:
        captured_control.append(args.control)
        raise SystemExit(0)

    monkeypatch.setattr(train_mod, "compile_train", fake_compile_train)

    prog_ctrl = ControlConfig(preserve=PreservationAnchorConfig(kl_coef=0.05))
    parser = _main.build_parser()
    args = parser.parse_args(
        ["train", "examples/data/tiny-sft.jsonl", "--out", str(tmp_path / "out"), "--dry-run"]
    )
    args.control = prog_ctrl
    with pytest.raises(SystemExit):
        _main._train(args)
    assert captured_control == [prog_ctrl]


def test_cmd_run_sets_args_claimed_on_single_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.cli import _main, launch

    data = tmp_path / "train.jsonl"
    data.write_text('{"text": "hi"}\n', encoding="utf-8")
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(
        json.dumps(
            {
                "run": {"id": "sdk-claim"},
                "model": "Qwen/Qwen2.5-0.5B-Instruct",
                "transform": {"kind": "sft", "dataset": str(data)},
                "budget": {"steps": 1},
                "eval_mode": "none",
                "preserve": [],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(launch, "inside_launch", lambda: False)
    monkeypatch.setattr(launch, "check", lambda *a, **kw: [])
    monkeypatch.setattr(launch, "pin_one_card", lambda **kw: None)
    monkeypatch.setattr(_main, "_run", lambda _a, _r: 0)

    out_dir = tmp_path / "out"
    parser = _main.build_parser()
    args = parser.parse_args(["run", str(recipe_path), "--out", str(out_dir)])
    rc = _main._cmd_run(args)
    assert rc == 0
    assert Path(args.claimed) == out_dir


# ---------------------------------------------------------------------------
# 10. Medium core fixes: async_grpo, control, walk_gradients, judge JSON
# ---------------------------------------------------------------------------


def test_async_grpo_empty_batch_fails_fast_with_refusal() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    from actuator.adapters.trl.async_grpo import (
        AsyncAgenticGRPOTrainer,
        AsyncOrchestratorConfig,
        OrchestratorMetrics,
        RolloutBatch,
        _collate_trajectories,
    )

    with pytest.raises(ActuatorRefusal, match="empty rollout batch"):
        _collate_trajectories([], pad_token_id=0, device=torch.device("cpu"))

    # Simulate _generate_and_score_completions receiving an empty RolloutBatch.
    trainer = AsyncAgenticGRPOTrainer.__new__(AsyncAgenticGRPOTrainer)
    trainer.model = SimpleNamespace(training=True)
    trainer.async_config = AsyncOrchestratorConfig(request_timeout=1.0)
    trainer.accelerator = SimpleNamespace(
        num_processes=1, process_index=0, is_main_process=True, device=torch.device("cpu")
    )
    trainer.state = SimpleNamespace(global_step=0)
    trainer._last_synced_step = -1
    metrics = OrchestratorMetrics()
    metrics.failure_causes["ConnectionRefusedError"] = 4
    trainer._orchestrator = SimpleNamespace(
        take_batch=lambda timeout=None: RolloutBatch(
            trajectories=[], policy_version=0, oversample_groups=2, dropped_stale=0
        ),
        metrics=metrics,
    )
    with pytest.raises(ActuatorRefusal, match="ConnectionRefusedError"):
        trainer._generate_and_score_completions([])


def test_async_grpo_single_turn_closes_episode_in_finally() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("trl")
    from actuator.adapters.trl.async_grpo import (
        AsyncOrchestratorConfig,
        AsyncRolloutOrchestrator,
        GenerationOutput,
    )

    closed_states: list[str] = []

    class _SingleTurnFailingEnv:
        name = "single-turn-fail"
        multi_turn = False

        def reset(self, row: Any) -> str:
            return "ep-state-1"

        def score(self, state: str, text: str, row: Any) -> float:
            raise RuntimeError("scorer boom")

        def close_episode(self, state: str) -> None:
            closed_states.append(state)

    class _FakeClient:
        async def generate(self, prompt_ids: Any, n: int = 1, **kwargs: Any) -> list[GenerationOutput]:
            return [
                GenerationOutput(
                    prompt_token_ids=list(prompt_ids),
                    token_ids=[10, 11],
                    logprobs=[-0.1, -0.2],
                    text="ok",
                )
                for _ in range(n)
            ]

    class _FakeTok:
        def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
            return {"input_ids": [1, 2, 3]}

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [1, 2, 3]

    orch = AsyncRolloutOrchestrator(
        config=AsyncOrchestratorConfig(group_size=2, groups_per_batch=1),
        tokenizer=_FakeTok(),
        prompt_rows=[{"prompt": "hi"}],
        inference_client=_FakeClient(),  # type: ignore[arg-type]
        environment=_SingleTurnFailingEnv(),  # type: ignore[arg-type]
    )
    sem = asyncio.Semaphore(4)
    group = asyncio.run(orch._run_group({"prompt": "hi"}, sem))
    assert len(group) == 2
    assert all(t.error and "scorer boom" in t.error for t in group)
    assert closed_states == ["ep-state-1", "ep-state-1"]


def test_async_grpo_non_blocking_weight_sync_joins_before_optimizer_step() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    from actuator.adapters.trl.async_grpo import (
        AsyncAgenticGRPOTrainer,
        AsyncOrchestratorConfig,
        _WeightSyncJoinCallback,
    )

    events: list[str] = []
    started = threading.Event()
    release = threading.Event()

    class _SlowGen:
        def sync_weights(self) -> None:
            started.set()
            release.wait(timeout=2.0)
            events.append("sync_done")

    trainer = AsyncAgenticGRPOTrainer.__new__(AsyncAgenticGRPOTrainer)
    trainer.async_config = AsyncOrchestratorConfig(
        weight_sync_interval=1, non_blocking_weight_sync=True
    )
    trainer.state = SimpleNamespace(global_step=1)
    trainer._last_synced_step = 0
    trainer.vllm_generation = _SlowGen()
    trainer.model = torch.nn.Linear(2, 2)
    trainer.accelerator = SimpleNamespace(num_processes=1, unwrap_model=lambda m: m)
    trainer.is_fsdp_enabled = False
    trainer.is_deepspeed_enabled = False
    trainer._orchestrator = None
    trainer._sync_executor = None
    trainer._pending_sync_future = None

    trainer._maybe_sync_weights_to_vllm()
    assert started.wait(timeout=2.0)
    assert trainer._pending_sync_future is not None

    cb = _WeightSyncJoinCallback(trainer)

    def _release_soon() -> None:
        time.sleep(0.05)
        release.set()

    t = threading.Thread(target=_release_soon, daemon=True)
    t.start()
    cb.on_pre_optimizer_step(None, None, None)
    events.append("optimizer_step")
    t.join(timeout=2.0)
    trainer.close_orchestrator()

    assert events == ["sync_done", "optimizer_step"]


def test_control_on_train_begin_pushes_restored_coefficients_and_attaches_for_preserve_only() -> None:
    from actuator.control import (
        AdaptiveControllerConfig,
        ControlConfig,
        PreservationAnchorConfig,
        attach_control,
    )

    # 1. Preserve-only config registers callback (for checkpoint state export/restore).
    callbacks: list[Any] = []
    trainer_p = SimpleNamespace(
        args=SimpleNamespace(restore_callback_states_from_checkpoint=False),
        compute_loss=lambda m, i, return_outputs=False, num_items_in_batch=None: (0.0, None),
        add_callback=callbacks.append,
    )
    session_p = attach_control(
        trainer_p,
        ControlConfig(preserve=PreservationAnchorConfig(kl_coef=0.05)),
    )
    assert session_p.callback is not None
    assert len(callbacks) == 1

    # 2. Restored adaptive_kl pushes beta coefficient onto trainer in on_train_begin.
    callbacks2: list[Any] = []
    trainer_rl = SimpleNamespace(
        beta=0.01,
        args=SimpleNamespace(restore_callback_states_from_checkpoint=False),
        add_callback=callbacks2.append,
    )
    session_rl = attach_control(
        trainer_rl,
        ControlConfig(
            adaptive_kl=AdaptiveControllerConfig(target=0.05, init_value=0.02),
        ),
    )
    assert session_rl.callback is not None
    # Simulate checkpoint restore with updated coefficient.
    session_rl.callback.control_state = {
        "adaptive_kl": {"value": 0.123, "steps": 10},
    }
    session_rl.callback.on_train_begin(None, None, None)
    assert trainer_rl.beta == pytest.approx(0.123)

    # 3. Restored adaptive_kl paired with preserve pushes kl_coef onto preserve.kl_coef.
    trainer_both = SimpleNamespace(
        args=SimpleNamespace(restore_callback_states_from_checkpoint=False),
        compute_loss=lambda m, i, return_outputs=False, num_items_in_batch=None: (0.0, None),
        add_callback=lambda _cb: None,
    )
    session_both = attach_control(
        trainer_both,
        ControlConfig(
            preserve=PreservationAnchorConfig(kl_coef=0.05),
            adaptive_kl=AdaptiveControllerConfig(target=0.1, init_value=0.05),
        ),
    )
    assert session_both.callback is not None and session_both.preserve is not None
    session_both.callback.control_state = {"adaptive_kl": {"value": 0.42, "steps": 5}}
    session_both.callback.on_train_begin(None, None, None)
    assert session_both.preserve.kl_coef == pytest.approx(0.42)


def test_walk_gradients_unwraps_full_tensor_before_stack() -> None:
    torch = pytest.importorskip("torch")
    from actuator.control.safety import walk_gradients

    class _FakeDTensor:
        """Minimal duck-typed DTensor returning a DTensor-like norm with full_tensor()."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.device = inner.device

        def detach(self) -> _FakeDTensor:
            return _FakeDTensor(self._inner.detach())

        def full_tensor(self) -> Any:
            return self._inner

    # Monkey-patch torch.linalg.vector_norm output behavior by mixing a plain tensor and a
    # subclass whose norm exposes full_tensor().
    class _NormWithFullTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: Any) -> _NormWithFullTensor:
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        def full_tensor(self) -> Any:
            return self.as_subclass(torch.Tensor)

    g1 = torch.tensor([3.0, 4.0])
    g2 = _NormWithFullTensor(torch.tensor([0.0, 12.0]))
    walk = walk_gradients(grads=[g1, g2])
    assert not walk.non_finite
    assert walk.n_tensors == 2
    assert walk.grad_norm == pytest.approx(13.0, rel=1e-5)


def test_judge_extract_json_dict_handles_nested_objects_and_stray_braces() -> None:
    from actuator.probes.judge import _extract_json_dict, parse_judge_score

    # Nested JSON dict inside prose
    nested = 'Evaluation: {"score": 0.85, "details": {"accuracy": 1.0, "style": 0.7}, "reason": "solid"}'
    obj = _extract_json_dict(nested)
    assert obj is not None
    assert obj["score"] == 0.85
    assert obj["details"]["accuracy"] == 1.0
    score, reason = parse_judge_score(nested)
    assert score == pytest.approx(0.85)
    assert reason == "solid"

    # Multiple top-level dicts -> returns the last one
    multi = 'Draft {"score": 0.2} Final {"score": 0.9, "meta": {"ok": true}}'
    obj2 = _extract_json_dict(multi)
    assert obj2 is not None
    assert obj2["score"] == 0.9

    # Stray unclosed braces before and after valid nested JSON
    stray = 'Note {broken {"score": 0.6, "sub": {"a": 1}} trailing {'
    obj3 = _extract_json_dict(stray)
    assert obj3 is not None
    assert obj3["score"] == 0.6
    assert obj3["sub"] == {"a": 1}

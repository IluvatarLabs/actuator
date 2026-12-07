"""``actuator train`` recipe compiler: read-only dry-run, coherent defaults, strict_eval, and specs."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from actuator.recipes import hardware, memory, pipeline
from actuator.recipes.schema import parse_recipe
from actuator.recipes.train import (
    DEFAULT_EVAL,
    RECIPE_FILENAME,
    compile_train,
    render_recipe,
    settings,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL = (
    "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
    "@4b10ebee6e13a2669155516652960f50984399fd"
)
TINY_SFT = ROOT / "actuator" / "examples" / "tiny-sft.jsonl"
TINY_DPO = ROOT / "examples" / "data" / "tiny-dpo.jsonl"


def _needs_hub_files(model: str) -> pytest.MarkDecorator:
    """Skip a test whose memory estimate reads ``model``'s configuration and tokenizer where they
    are not in the Hugging Face cache and ``HF_HUB_OFFLINE`` keeps the Hub off, as on a clean test
    runner."""
    import os

    offline = os.environ.get("HF_HUB_OFFLINE", "").strip().upper() in {"1", "ON", "YES", "TRUE"}
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        cached = False
    else:
        repo, _, revision = model.partition("@")
        cached = all(
            isinstance(try_to_load_from_cache(repo, name, revision=revision or None), str)
            for name in ("config.json", "tokenizer_config.json")
        )
    return pytest.mark.skipif(
        offline and not cached,
        reason=f"needs {model.partition('@')[0]}'s configuration and tokenizer, which are not in "
        f"this computer's Hugging Face cache, and HF_HUB_OFFLINE keeps the Hub off",
    )


def _args(out: Path, data: list[str] | None = None, **extra: Any) -> SimpleNamespace:
    base: dict[str, Any] = {
        "data": data if data is not None else [str(TINY_SFT)],
        "model": MODEL,
        "goal": "auto",
        "teacher": None,
        "reward": None,
        "eval": DEFAULT_EVAL,
        "recipes": [],
        "out": str(out),
        "gpus": 1,
        "dry_run": True,
        "columns": None,
        "mix_weights": None,
        "full_finetuning": False,
        "fsdp_offload": False,
        "dev": None,
        "unseen": None,
        "eval_mode": "fast",
        "strict_gate": False,
        "export_mode": "adapter",
        "canary": False,
        "judge": None,
        "environment": None,
        "verify_export": False,
        "no_eval": False,
    }
    base.update(extra)
    return SimpleNamespace(**base)


def _no_levers(**_kwargs: Any) -> None:
    return None


@_needs_hub_files(MODEL)
@pytest.mark.parametrize(
    ("rows", "distinct", "held"),
    [(29, 29, 0), (30, 30, 5), (45, 45, 5), (120, 40, 5), (128, 128, 13), (2500, 2500, 200)],
)
def test_train_and_a_recipe_hold_back_the_same_examples(
    tmp_path: Path, monkeypatch: Any, rows: int, distinct: int, held: int
) -> None:
    """One rule sizes the held-back part on every route (heldout.held_back), counted on distinct
    examples: a tenth, at least 5 and at most the 200 judged, none below 30. ``actuator train``
    once held back a tenth whatever the bounds (3 of 30, 250 of 2,500 with 50 never judged) and a
    recipe counted rows where the split cuts distinct examples (4 of 120 rows holding 40)."""
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Machine("cuda", (24.0,)))
    data = tmp_path / "data.jsonl"
    data.write_text(
        "".join(
            json.dumps({"prompt": f"Question {i % distinct}?", "completion": f"Answer {i % distinct}."})
            + "\n"
            for i in range(rows)
        ),
        encoding="utf-8",
    )
    counts: dict[str, int] = {}
    compile_train(
        _args(tmp_path / "out", [str(data)]),
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: None,
        split_counts=counts,
    )
    recipe = parse_recipe(
        {
            "model": MODEL,
            "transform": {"kind": "sft", "dataset": str(data)},
            "lora": {},
            "budget": {"steps": 1},
            "report": str(tmp_path / "run"),
        },
        source="<test>",
    )
    planned = pipeline.plan_held_out(recipe)
    assert counts.get("unseen", 0) == (planned.counts() or {}).get("unseen", 0) == held


def test_dry_run_is_strictly_read_only_and_yaml_parses_cleanly(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Machine("cuda", (24.0,)))
    out = tmp_path / "never-created"
    args = _args(out, dry_run=True)

    doc, comments, ds_path = compile_train(
        args,
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: None,
    )

    # ZERO files or directories created during --dry-run!
    assert not out.exists()
    assert doc["transform"]["dataset"] == str(TINY_SFT.resolve())
    assert ds_path == TINY_SFT.resolve()
    assert doc["eval_mode"] == "fast"
    assert doc["control"] == {"safety": {"interlock": True}}

    # Printed YAML parses cleanly through ApplianceRecipe
    rendered = render_recipe(doc, comments, path=out / RECIPE_FILENAME, written=False, split=False)
    assert "nothing was written" in rendered
    parsed = parse_recipe(doc, source="<dry-run>")
    assert parsed.trainer_settings.learning_rate == pytest.approx(2e-4)
    assert parsed.lora is not None and parsed.lora.r == 16 and parsed.lora.alpha == 16.0
    assert settings(doc, comments)


def test_presets_write_levers_only_where_available(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Machine("cuda", (24.0,)))

    def build(recipe_name: str, liger_err: str | None, flash_err: str | None = None) -> dict[str, Any]:
        args = _args(tmp_path / recipe_name, recipes=[recipe_name], dry_run=True)

        def levers(*, liger: bool, bitsandbytes: bool, model: str, padding_free: bool, engine: str | None):
            if liger:
                return liger_err
            if padding_free:
                return flash_err
            return None

        doc, _, _ = compile_train(
            args,
            mps_available=lambda: False,
            cuda_levers_unavailable=levers,
            vllm_unavailable=lambda: None,
        )
        return {**doc["training"], "quantization": doc.get("quantization")}

    fast = build("fast", None)
    assert (fast["use_liger_kernel"], fast["padding_free"]) == (True, True)
    assert "max_length" in fast

    no_flash = build("fast", None, "FlashAttention unavailable")
    assert "padding_free" not in no_flash and no_flash["use_liger_kernel"] is True

    low = build("low-memory", None)
    assert low["optim"] == "paged_adamw_8bit"
    assert low["quantization"] == "nf4"
    assert low["use_liger_kernel"] is True

    no_liger = build("low-memory", "unsupported model")
    assert "use_liger_kernel" not in no_liger
    assert no_liger["quantization"] == "nf4"


def test_dpo_defaults_use_1_epoch_balanced_and_2_epochs_best_at_1e5_lr(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Machine("cuda", (24.0,)))

    bal_doc, bal_comments, _ = compile_train(
        _args(tmp_path / "bal", data=[str(TINY_DPO)], recipes=["balanced"]),
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: None,
    )
    best_doc, _, _ = compile_train(
        _args(tmp_path / "best", data=[str(TINY_DPO)], recipes=["best"]),
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: None,
    )

    assert bal_doc["transform"]["kind"] == "dpo"
    assert bal_doc["training"]["learning_rate"] == pytest.approx(1e-5)
    assert bal_doc["training"]["beta"] == pytest.approx(0.1)
    # 1 epoch on balanced (15 steps on 115 train rows) vs 2 epochs on best (26 steps on 102
    # train rows with 10% dev holdout for select_best — never 3 epochs = 39 steps!)
    assert bal_doc["budget"]["steps"] == 15
    assert best_doc["budget"]["steps"] == 26
    assert any("1e-05" in c or "1e-5" in c for c in bal_comments)


def test_compile_train_supports_env_vf_and_judge_specs(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Machine("cuda", (24.0,)))

    # Built-in env: spec
    env_doc, _, _ = compile_train(
        _args(tmp_path / "env", data=["env:python-exec"]),
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: "vllm unavailable",
    )
    assert env_doc["transform"]["kind"] == "grpo"
    assert env_doc["transform"]["environment"] == "env:python-exec"
    assert "dataset" not in env_doc["transform"]
    assert env_doc["budget"]["steps"] == 50
    parsed_env = parse_recipe(env_doc, source="<env>")
    assert parsed_env.transform.environment == "env:python-exec"

    # Verifiers vf: spec
    vf_doc, _, _ = compile_train(
        _args(tmp_path / "vf", data=["vf:gsm8k"]),
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: "vllm unavailable",
    )
    assert vf_doc["transform"]["kind"] == "grpo"
    assert vf_doc["transform"]["environment"] == "vf:gsm8k"
    assert parse_recipe(vf_doc, source="<vf>").transform.environment == "vf:gsm8k"

    # Pairwise judge: via --eval judge:<model>
    judge_doc, _, _ = compile_train(
        _args(tmp_path / "judge", eval="judge:gpt-4o-mini"),
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: None,
    )
    assert judge_doc["judge"] == "judge:gpt-4o-mini"
    assert parse_recipe(judge_doc, source="<judge>").judge == "judge:gpt-4o-mini"


@_needs_hub_files(MODEL)
def test_compile_train_wires_strict_eval_to_hardware_and_memory(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Machine("cuda", (16.0,)))
    seen_default_model: list[bool] = []
    seen_settings_of: list[bool] = []

    orig_default = hardware.default_model
    orig_settings_of = memory.settings_of

    def spy_default(machine, document=None, *, processes=1, strict_eval=False):
        seen_default_model.append(strict_eval)
        return ({"id": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", "revision": "4b10ebee6e13a2669155516652960f50984399fd"}, "stub")

    def spy_settings(recipe, *, strict_eval=False):
        seen_settings_of.append(strict_eval)
        return orig_settings_of(recipe, strict_eval=strict_eval)

    monkeypatch.setattr(hardware, "default_model", spy_default)
    monkeypatch.setattr(memory, "settings_of", spy_settings)
    assert orig_default is not None

    # Default fast mode -> strict_eval=False
    compile_train(
        _args(tmp_path / "fast", model=None, eval_mode="fast"),
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: None,
    )
    assert seen_default_model and all(v is False for v in seen_default_model)
    assert seen_settings_of and all(v is False for v in seen_settings_of)

    seen_default_model.clear()
    seen_settings_of.clear()

    # Opt-in --verify-export -> strict_eval=True
    compile_train(
        _args(tmp_path / "strict", model=None, verify_export=True),
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: None,
    )
    assert seen_default_model and all(v is True for v in seen_default_model)
    assert seen_settings_of and all(v is True for v in seen_settings_of)


def test_compile_train_skips_split_below_30_rows_with_advisory(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Machine("cuda", (24.0,)))
    small = tmp_path / "tiny10.jsonl"
    small.write_text(
        "".join(json.dumps({"prompt": f"q{i}", "completion": f"a{i}"}) + "\n" for i in range(10)),
        encoding="utf-8",
    )
    notices: list[tuple[str, str]] = []
    doc, _, _ = compile_train(
        _args(tmp_path / "out", data=[str(small)], dry_run=False),
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: None,
        notices=notices,
    )
    assert doc["preserve"] == []
    assert doc["transform"]["dataset"] == str(small.resolve())
    assert any("30-row threshold" in note for note, _plain in notices)


@_needs_hub_files(MODEL)
def test_fit_two_gpus_enables_async_for_env_and_vf_but_not_harbor(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """--gpus 2 selects vllm_mode=async for env: and vf: environments, only keeping colocate
    for harbor: container task sets."""
    from actuator.recipes.train import _fit_two_gpus

    machine = hardware.Machine("cuda", (24.0, 24.0))
    monkeypatch.setattr(hardware, "detect", lambda: machine)

    # env:python-exec on 2 GPUs with vLLM available selects vllm_mode=async.
    env_doc, _, _ = compile_train(
        _args(tmp_path / "env2", data=["env:python-exec"], gpus=2),
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: None,
    )
    assert env_doc["transform"]["environment"] == "env:python-exec"
    assert env_doc["training"].get("use_vllm") is True
    assert env_doc["training"].get("vllm_mode") == "async"

    # vf:gsm8k on 2 GPUs with vLLM available selects vllm_mode=async.
    vf_doc, _, _ = compile_train(
        _args(tmp_path / "vf2", data=["vf:gsm8k"], gpus=2),
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: None,
    )
    assert vf_doc["transform"]["environment"] == "vf:gsm8k"
    assert vf_doc["training"].get("use_vllm") is True
    assert vf_doc["training"].get("vllm_mode") == "async"

    # harbor: container task sets still defer to colocate in _fit_two_gpus.
    harbor_doc: dict[str, Any] = {
        "run": {"id": "harbor-test", "seed": 42},
        "model": MODEL,
        "transform": {"kind": "grpo", "environment": "harbor:terminal-bench-sample"},
        "training": {
            "use_vllm": True,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 2,
        },
        "lora": {"r": 16, "alpha": 16},
    }
    comments: list[str] = []
    _fit_two_gpus(
        harbor_doc,
        comments,
        {},
        machine,
        2,
        kind="grpo",
        engine="actuator",
        offload=False,
        out=tmp_path / "harbor2",
    )
    assert harbor_doc["training"].get("vllm_mode") is None
    assert any("container task set" in c for c in comments)


def test_early_stop_with_no_eval_and_tiny_datasets_and_apple_silicon_fallback(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from actuator.adapters import mlx as mlx_adapter
    from actuator.errors import ActuatorRefusal
    from actuator.recipes.pipeline import validate_document

    monkeypatch.setattr(hardware, "detect", lambda: hardware.Machine("cuda", (24.0,)))

    rows_40 = tmp_path / "rows40.jsonl"
    rows_40.write_text(
        "".join(json.dumps({"prompt": f"q{i}", "completion": f"a{i}"}) + "\n" for i in range(40)),
        encoding="utf-8",
    )

    # 1. --early-stop with --no-eval refuses cleanly before writing anything.
    with pytest.raises(ActuatorRefusal, match="development split"):
        compile_train(
            _args(tmp_path / "no-eval", data=[str(rows_40)], no_eval=True, early_stop=True, dry_run=False),
            mps_available=lambda: False,
            cuda_levers_unavailable=_no_levers,
            vllm_unavailable=lambda: None,
        )
    assert not (tmp_path / "no-eval").exists()

    # 2. --early-stop with <10 rows refuses cleanly.
    rows_8 = tmp_path / "rows8.jsonl"
    rows_8.write_text(
        "".join(json.dumps({"prompt": f"q{i}", "completion": f"a{i}"}) + "\n" for i in range(8)),
        encoding="utf-8",
    )
    with pytest.raises(ActuatorRefusal, match="at least 10"):
        compile_train(
            _args(tmp_path / "tiny8", data=[str(rows_8)], early_stop=True, dry_run=False),
            mps_available=lambda: False,
            cuda_levers_unavailable=_no_levers,
            vllm_unavailable=lambda: None,
        )

    # 3. --early-stop on a 15-row dataset writes dev split and passes validate_document.
    rows_15 = tmp_path / "rows15.jsonl"
    rows_15.write_text(
        "".join(json.dumps({"prompt": f"q{i}", "completion": f"a{i}"}) + "\n" for i in range(15)),
        encoding="utf-8",
    )
    out_15 = tmp_path / "early15"
    doc_15, _, ds_15 = compile_train(
        _args(out_15, data=[str(rows_15)], early_stop=True, dry_run=False),
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: None,
    )
    assert ds_15 == out_15 / "data" / "train.jsonl"
    assert (out_15 / "data" / "dev.jsonl").is_file()
    assert doc_15["training"]["select_best"] is True
    assert doc_15["training"]["early_stopping_patience"] == 3
    parsed_15 = parse_recipe(doc_15, source="<early15>")
    validate_document(parsed_15)

    # 4. --early-stop on simulated Apple Silicon (no --engine) falls back from mlx to trl
    #    and passes parse_recipe; explicit --engine mlx --early-stop refuses cleanly.
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Machine("mps", (32.0,)))
    monkeypatch.setattr(mlx_adapter, "mlx_unavailable", lambda recipe=None: None)
    notices: list[tuple[str, str]] = []
    doc_mac, _, _ = compile_train(
        _args(tmp_path / "mac-early", data=[str(rows_40)], early_stop=True, dry_run=True),
        mps_available=lambda: True,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: "no vllm on mac",
        notices=notices,
    )
    assert doc_mac["training"]["engine"] == "trl"
    assert doc_mac["training"]["select_best"] is True
    assert doc_mac["training"]["early_stopping_patience"] == 3
    assert any("--early-stop" in note for note, _plain in notices)
    parsed_mac = parse_recipe(doc_mac, source="<mac-early>")
    assert parsed_mac.trainer_settings.engine == "trl"

    explicit_mlx_args = _args(
        tmp_path / "mac-mlx-refuse",
        data=[str(rows_40)],
        early_stop=True,
        dry_run=True,
        **{"training.engine": "mlx"},
    )
    with pytest.raises(ActuatorRefusal, match="--early-stop"):
        compile_train(
            explicit_mlx_args,
            mps_available=lambda: True,
            cuda_levers_unavailable=_no_levers,
            vllm_unavailable=lambda: "no vllm on mac",
        )


def test_unseen_floor_emits_plain_english_note(tmp_path: Path, monkeypatch) -> None:
    """When user-typed --unseen computes fewer than 5 rows and is raised to the 5-row floor,
    compile_train emits a plain-English note in comments and notices."""
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Machine("cpu"))
    data = tmp_path / "rows100.jsonl"
    data.write_text(
        "".join(json.dumps({"prompt": f"q{i}", "completion": f"a{i}"}) + "\n" for i in range(100)),
        encoding="utf-8",
    )
    notices: list[tuple[str, str]] = []
    split_counts: dict[str, int] = {}
    _doc, comments, _local = compile_train(
        _args(tmp_path / "out", data=[str(data)], unseen=0.01, dry_run=True),
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: "no vllm",
        notices=notices,
        split_counts=split_counts,
    )
    assert split_counts["unseen"] == 5
    assert any("--unseen 0.01" in cli and "5 are held back" in cli for cli, _plain in notices)
    assert any("below the 5 a verdict needs" in plain for _cli, plain in notices)
    assert any("unseen=5:" in line for line in comments)


def test_launch_check_refuses_unrunnable_model_before_recipe_write(
    tmp_path: Path, monkeypatch
) -> None:
    """launch.check runs check_before_download so dry-run and live train refuse an oversized model
    before writing or printing a recipe path."""
    from actuator.cli import _main, launch
    from actuator.recipes import memory

    giant_cfg = {
        "model_type": "llama",
        "vocab_size": 128256,
        "hidden_size": 8192,
        "num_hidden_layers": 80,
        "intermediate_size": 28672,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    monkeypatch.setattr(memory, "read_config", lambda _m: giant_cfg)
    monkeypatch.setattr(
        hardware,
        "detect",
        lambda: hardware.Machine("cuda", (8.0,), ("GPU-0",), (8.0,)),
    )
    monkeypatch.setattr(launch, "visible_gpus", lambda: [("GPU-0", 8 * memory.GIB)])
    monkeypatch.setattr(_main, "_refuse_unavailable", lambda *_a, **_kw: None)

    data = tmp_path / "rows.jsonl"
    data.write_text(
        "".join(json.dumps({"prompt": f"q{i}", "completion": f"a{i}"}) + "\n" for i in range(40)),
        encoding="utf-8",
    )
    out = tmp_path / "refused-run"
    # Dry run refuses cleanly rather than silently succeeding.
    code_dry = _main.main(
        [
            "train",
            str(data),
            "--model",
            "fake/giant-70b",
            "--out",
            str(out),
            "--dry-run",
        ]
    )
    assert code_dry == _main.EXIT_REFUSED
    assert not out.exists()

    # Live run refuses before writing recipe.yaml or naming it on stdout.
    out_live = tmp_path / "refused-live"
    code_live = _main.main(
        [
            "train",
            str(data),
            "--model",
            "fake/giant-70b",
            "--out",
            str(out_live),
        ]
    )
    assert code_live == _main.EXIT_REFUSED
    assert not (out_live / "recipe.yaml").exists()

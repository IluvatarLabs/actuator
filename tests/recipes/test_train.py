"""``actuator train`` recipe compiler: read-only dry-run, coherent defaults, strict_eval, and specs."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from actuator.recipes import hardware, memory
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
    notices: list[str] = []
    doc, _, _ = compile_train(
        _args(tmp_path / "out", data=[str(small)], dry_run=False),
        mps_available=lambda: False,
        cuda_levers_unavailable=_no_levers,
        vllm_unavailable=lambda: None,
        notices=notices,
    )
    assert doc["preserve"] == []
    assert doc["transform"]["dataset"] == str(small.resolve())
    assert any("30-row threshold" in note for note in notices)

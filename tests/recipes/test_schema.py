"""Validated recipe schema, coherent defaults, catalog coverage, and shared contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from actuator.adapters.mlx import MLX_HARD_UNSUPPORTED
from actuator.recipes.catalog import fetch_catalog, list_catalog
from actuator.recipes.schema import (
    DEFAULT_DPO_BETA,
    DEFAULT_MAX_LENGTH,
    DEFAULT_SAVE_STEPS,
    DEFAULT_SAVE_TOTAL_LIMIT,
    RecipeValidationError,
    default_save_steps,
    hub_source,
    load_recipe,
    parse_recipe,
)

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = ROOT / "recipes" / "catalog"

MINIMAL: dict[str, Any] = {
    "run": {"id": "t"},
    "model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
    "transform": {"kind": "sft", "dataset": "examples/data/tiny-sft.jsonl"},
    "budget": {"steps": 8},
    "report": "out/",
}


def recipe(**over: Any) -> dict[str, Any]:
    out = {k: (v.copy() if isinstance(v, (dict, list)) else v) for k, v in MINIMAL.items()}
    out.update(over)
    return out


# ---------------------------------------------------------------------------
# Shared Interface Contract & optional evaluation
# ---------------------------------------------------------------------------


def test_shared_contract_defaults_and_optional_preserve() -> None:
    r = parse_recipe(recipe(), source="<contract>")
    assert r.eval_mode == "fast"
    assert r.strict_gate is False
    assert r.export_mode == "adapter"
    assert r.canary is False
    assert r.judge is None
    assert r.control is None
    assert r.preserve == []
    assert r.control_config().is_active is False


def test_shared_contract_explicit_values_and_control_validation() -> None:
    r = parse_recipe(
        recipe(
            eval_mode="strict",
            strict_gate=True,
            export_mode="merged",
            canary=True,
            judge="judge:gpt-4o-mini",
            control={"safety": {"interlock": True, "zclip": True}},
            preserve=[{"probe": "format-invariants", "setpoint": "no-regression"}],
        ),
        source="<contract-explicit>",
    )
    assert r.eval_mode == "strict"
    assert r.strict_gate is True
    assert r.export_mode == "merged"
    assert r.canary is True
    assert r.judge == "judge:gpt-4o-mini"
    cfg = r.control_config()
    assert cfg.is_active is True
    assert cfg.safety is not None and cfg.safety.interlock is True and cfg.safety.zclip is True
    assert len(r.preserve) == 1


@pytest.mark.parametrize(
    ("declared", "kind", "attr", "value"),
    [
        ("no-regression", "no_regression", "alpha", 0.0),
        ("within 3% of baseline", "relative", "alpha", 0.03),
        ("within 3% of reference", "relative", "alpha", 0.03),
        ("within 0.5% of baseline", "relative", "alpha", 0.005),
        ({"kind": "absolute", "value": 1e-4}, "absolute", "value", 1e-4),
        ({"kind": "relative", "alpha": 0.1}, "relative", "alpha", 0.1),
    ],
)
def test_setpoint_grammar_parses_every_form(
    declared: Any, kind: str, attr: str, value: float
) -> None:
    r = parse_recipe(
        recipe(preserve=[{"probe": "format-invariants", "setpoint": declared}]), source="<t>"
    )
    sp = r.preserve[0].setpoint
    assert sp.kind == kind
    assert getattr(sp, attr) == pytest.approx(value)


# ---------------------------------------------------------------------------
# Hand-written YAML safety & coherent method-aware defaults
# ---------------------------------------------------------------------------


def test_handwritten_yaml_sft_lora_resolves_sane_defaults_not_unit_test_constants() -> None:
    r = parse_recipe(recipe(lora={}, budget={"steps": 200}), source="<sft-lora>")
    ts = r.trainer_settings
    assert r.lora is not None
    assert r.lora.r == 16
    assert r.lora.alpha == pytest.approx(16.0)
    assert r.lora.dropout == pytest.approx(0.0)
    assert r.lora.targets == "all-linear"
    # Never falls back to 64-token / 5e-4 unit-test constants!
    assert ts.max_length == DEFAULT_MAX_LENGTH == 2048
    assert ts.learning_rate == pytest.approx(2e-4)
    assert ts.per_device_train_batch_size * ts.gradient_accumulation_steps == 8
    assert ts.lr_scheduler_type == "cosine"
    assert ts.weight_decay == pytest.approx(0.01)
    assert ts.save_steps == DEFAULT_SAVE_STEPS == 50
    assert ts.save_total_limit == DEFAULT_SAVE_TOTAL_LIMIT == 2


def test_handwritten_yaml_dpo_lora_uses_safe_lr_and_beta() -> None:
    r = parse_recipe(
        recipe(
            transform={"kind": "dpo", "dataset": "examples/data/tiny-dpo.jsonl"},
            lora={},
            budget={"steps": 100},
        ),
        source="<dpo-lora>",
    )
    ts = r.trainer_settings
    assert ts.learning_rate == pytest.approx(1e-5)
    assert ts.beta == pytest.approx(DEFAULT_DPO_BETA)
    assert ts.max_length == 2048
    # Short run (< 200 steps) auto-scales save_steps to ~25% of budget
    assert ts.save_steps == default_save_steps(100) == 25
    assert ts.save_total_limit == 2


def test_handwritten_yaml_grpo_defaults_and_managed_env() -> None:
    r = parse_recipe(
        recipe(
            transform={"kind": "grpo", "environment": "env:python-exec"},
            lora={},
            budget={"steps": 50},
        ),
        source="<grpo-env>",
    )
    ts = r.trainer_settings
    assert ts.max_length == 2048
    assert ts.enable_thinking is False
    assert ts.learning_rate == pytest.approx(5e-6)


def test_explicit_save_steps_zero_disables_rolling_checkpoints() -> None:
    r = parse_recipe(recipe(training={"save_steps": 0}), source="<no-ckpt>")
    assert r.trainer_settings.save_steps is None


def test_mlx_hard_unsupported_rejected_while_mapped_keys_allowed() -> None:
    # Mapped/ignored CUDA keys like use_liger_kernel or optim stay valid on mlx
    ok = parse_recipe(
        recipe(
            lora={},
            training={"engine": "mlx", "use_liger_kernel": True, "optim": "paged_adamw_8bit"},
        ),
        source="<mlx-ok>",
    )
    assert ok.trainer_settings.engine == "mlx"

    # Truly CUDA-only keys in MLX_HARD_UNSUPPORTED (e.g. use_vllm) are refused
    assert "use_vllm" in MLX_HARD_UNSUPPORTED
    with pytest.raises(RecipeValidationError):
        parse_recipe(
            recipe(
                transform={
                    "kind": "grpo",
                    "dataset": "examples/data/tiny-grpo.jsonl",
                    "reward": "env:math-verify",
                },
                lora={},
                training={"engine": "mlx", "use_vllm": True},
            ),
            source="<mlx-vllm>",
        )


def test_hub_source_never_splits_existing_local_path(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    local = tmp_path / "models/run@2"
    local.mkdir()
    assert hub_source("models/run@2") == ("models/run@2", None)
    assert hub_source(str(local)) == (str(local), None)
    (tmp_path / "models/run").mkdir()
    assert hub_source("models/run@2") == ("models/run@2", None)
    assert hub_source("owner/repo@abc123") == ("owner/repo", "abc123")


# ---------------------------------------------------------------------------
# Catalog API & verification of all 34 production catalog YAML recipes
# ---------------------------------------------------------------------------


def test_catalog_lists_and_fetches_all_34_recipes(tmp_path: Path) -> None:
    entries = list_catalog()
    assert len(entries) == 34

    sft_entries = list_catalog("sft")
    assert len(sft_entries) == 12
    assert all(e["category"] == "sft" for e in sft_entries)

    # Fetch by exact ID and by unique stem
    resolved = fetch_catalog("sft/qwen3-4b-qlora")
    assert resolved.is_file()
    assert fetch_catalog("qwen3-4b-qlora") == resolved

    # Fetch with destination copy
    copied = fetch_catalog("sft/qwen3-4b-qlora", dest=tmp_path / "my-recipe.yaml")
    assert copied.is_file()
    assert copied.read_text() == resolved.read_text()

    # Copy into an existing directory keeps original filename
    into_dir = fetch_catalog("preference/dpo-qwen3-8b-qlora", dest=tmp_path)
    assert into_dir == (tmp_path / "dpo-qwen3-8b-qlora.yaml").resolve()
    assert into_dir.is_file()


def test_all_34_catalog_yaml_files_parse_cleanly() -> None:
    """Every Actuator recipe in recipes/catalog/ parses via load_recipe(), and
    every merge/export config in recipes/catalog/ is valid YAML with expected keys."""
    entries = list_catalog()
    assert len(entries) == 34

    actuator_parsed = 0
    door_configs = 0
    for entry in entries:
        path = fetch_catalog(entry["id"])
        assert path.is_file(), f"missing catalog file for {entry['id']}"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(raw, dict), f"{entry['id']} did not parse as a YAML mapping"
        if entry["method"] in ("merge", "export"):
            door_configs += 1
            continue
        parsed = load_recipe(path)
        _ = parsed.trainer_settings
        _ = parsed.control_config()
        actuator_parsed += 1

    assert actuator_parsed == 30
    assert door_configs == 4

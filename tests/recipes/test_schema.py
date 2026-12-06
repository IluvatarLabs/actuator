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
# Catalog API & verification of all 31 production catalog YAML files
# ---------------------------------------------------------------------------


def test_catalog_lists_and_fetches_every_recipe(tmp_path: Path) -> None:
    entries = list_catalog()
    assert len(entries) == 31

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


def test_every_catalog_yaml_file_parses_cleanly() -> None:
    """Every Actuator recipe in recipes/catalog/ parses via load_recipe() AND satisfies strict
    runtime rules (real TRL config fields, PEFT LoraConfig args, GRPO group arithmetic, no
    invalid nf4+use_vllm combinations, valid Hub split specs), and every mergekit configuration
    (read by `actuator merge`) is valid YAML with its required keys."""
    from dataclasses import fields

    from actuator.adapters.trl.appliance import _config_class
    from actuator.adapters.trl.methods import group_size_problem, lora_args_problem
    from actuator.data.rows import hub_parts
    from actuator.recipes.schema import trainer_args_problem

    # Known broken Hub specs that lack a default `train` split, lack a default config,
    # do not exist on Hub, or have incompatible raw column layouts.
    broken_hub_specs = {
        "HuggingFaceH4/ultrafeedback_binarized",
        "openai/gsm8k",
        "HuggingFaceM4/DocVQA",
        "HuggingFaceM4/ChartQA",
    }

    entries = list_catalog()
    assert len(entries) == 31

    actuator_parsed = 0
    door_configs = 0
    for entry in entries:
        path = fetch_catalog(entry["id"])
        assert path.is_file(), f"missing catalog file for {entry['id']}"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(raw, dict), f"{entry['id']} did not parse as a YAML mapping"
        if entry["method"] == "merge":
            assert entry["category"] == "transform"
            assert "merge_method" in raw and "base_model" in raw and "dtype" in raw
            assert "slices" in raw or "models" in raw
            door_configs += 1
            continue

        parsed = load_recipe(path)
        ts = parsed.trainer_settings
        _ = parsed.control_config()
        actuator_parsed += 1

        # 0. Never reference removed/dead control keys (curriculum, adaptive_entropy, early_stop).
        raw_control = raw.get("control")
        if isinstance(raw_control, dict):
            dead_control_keys = set(raw_control) & {"curriculum", "adaptive_entropy", "early_stop"}
            assert not dead_control_keys, (
                f"{entry['id']} declares removed control keys: {sorted(dead_control_keys)}"
            )

        # 1. Verify Hub dataset string parses cleanly and does not use known-broken bare IDs.
        if parsed.transform.dataset:
            ds_spec = parsed.transform.dataset
            assert ds_spec not in broken_hub_specs, (
                f"{entry['id']} uses broken Hub spec {ds_spec!r}"
            )
            hub_parts(ds_spec)

        # 2. Verify every trainer_args key is a real field on the installed TRL config class.
        if parsed.trainer_args:
            cfg_cls = _config_class(parsed)
            prob = trainer_args_problem(
                parsed, {f.name for f in fields(cfg_cls)}, config=cfg_cls.__name__
            )
            assert prob is None, f"{entry['id']} invalid trainer_args: {prob}"

        # 3. Verify lora_args against PEFT LoraConfig.
        lprob = lora_args_problem(parsed)
        assert lprob is None, f"{entry['id']} invalid lora_args: {lprob}"

        # 4. Never combine 4-bit nf4 quantization with use_vllm (refused in async/server and on
        # vLLM >= 0.28 without vllm-bnb-plugin).
        assert not (parsed.quantization == "nf4" and ts.use_vllm), (
            f"{entry['id']} combines quantization: nf4 with use_vllm: true (vllm_mode={ts.vllm_mode})"
        )

        # 5. Verify GRPO generation batch arithmetic for the recipe's training process count.
        gpus = int((raw.get("distributed") or {}).get("gpus") or 1)
        procs = max(1, gpus - 1) if ts.use_vllm and ts.vllm_mode in ("server", "async") else gpus
        gprob = group_size_problem(parsed, procs)
        assert gprob is None, f"{entry['id']} group_size_problem(procs={procs}): {gprob}"

    assert actuator_parsed == 29
    assert door_configs == 2


def test_normalize_hub_dataset_handles_all_catalog_layouts() -> None:
    """_normalize_hub_dataset transforms Hub dataset layouts into TRL-compatible columns."""
    from datasets import Dataset

    from actuator.adapters.trl.appliance import _normalize_hub_dataset

    # 1. no_robots for SFT drops stray prompt column.
    no_robots = Dataset.from_list(
        [
            {
                "prompt": "Hi",
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                ],
                "category": "chat",
            }
        ]
    )
    sft_r = parse_recipe(recipe(), source="<sft>")
    norm_sft = _normalize_hub_dataset(sft_r, no_robots)
    assert "messages" in norm_sft.column_names and "prompt" not in norm_sft.column_names

    # 2. no_robots for GRPO drops stray messages column and keeps prompt.
    grpo_r = parse_recipe(
        recipe(
            transform={
                "kind": "grpo",
                "dataset": "HuggingFaceH4/no_robots",
                "reward": "env:format-follow",
            }
        ),
        source="<grpo>",
    )
    norm_grpo = _normalize_hub_dataset(grpo_r, no_robots)
    assert "prompt" in norm_grpo.column_names and "messages" not in norm_grpo.column_names

    # 3. Alpaca instruction/input/output converts to messages.
    alpaca = Dataset.from_list([{"instruction": "Add 2+2", "input": "", "output": "4"}])
    norm_alpaca = _normalize_hub_dataset(sft_r, alpaca)
    assert norm_alpaca.column_names == ["messages"]
    assert norm_alpaca[0]["messages"] == [
        {"role": "user", "content": "Add 2+2"},
        {"role": "assistant", "content": "4"},
    ]

    # 4. ShareGPT FineTome conversations converts human/gpt -> user/assistant messages.
    finetome = Dataset.from_list(
        [
            {
                "conversations": [
                    {"from": "human", "value": "Explain gravity"},
                    {"from": "gpt", "value": "Mass attracts mass."},
                ],
                "source": "demo",
            }
        ]
    )
    norm_ft = _normalize_hub_dataset(sft_r, finetome)
    assert "messages" in norm_ft.column_names and "conversations" not in norm_ft.column_names
    assert norm_ft[0]["messages"] == [
        {"role": "user", "content": "Explain gravity"},
        {"role": "assistant", "content": "Mass attracts mass."},
    ]

    # 5. Ultrafeedback / orpo-dpo-mix-40k drops redundant string prompt beside conversational chosen/rejected.
    dpo_r = parse_recipe(
        recipe(
            transform={
                "kind": "dpo",
                "dataset": "HuggingFaceH4/ultrafeedback_binarized/default/train_prefs",
            }
        ),
        source="<dpo>",
    )
    uf = Dataset.from_list(
        [
            {
                "prompt": "Hi",
                "chosen": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Good"},
                ],
                "rejected": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Bad"},
                ],
            }
        ]
    )
    norm_uf = _normalize_hub_dataset(dpo_r, uf)
    assert "prompt" not in norm_uf.column_names
    assert set(norm_uf.column_names) == {"chosen", "rejected"}


def test_all_12_notebooks_valid_json_ast_and_cli_flags() -> None:
    """Every notebook in notebooks/ is valid JSON + Python AST and every `actuator ...`
    CLI invocation parses cleanly through build_parser() + resolve_eval_flags()."""
    import ast
    import json

    from actuator.cli._main import build_parser, resolve_eval_flags

    parser = build_parser()
    nb_dir = ROOT / "notebooks"
    nbs = sorted(nb_dir.glob("*.ipynb"))
    assert len(nbs) == 12

    total_cmds = 0
    for nb_path in nbs:
        raw = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw)
        assert "cells" in nb and "nbformat" in nb

        for forbidden in (
            "verdict_samples.json",
            '"--goal", "dpo"',
            '"--goal", "grpo"',
            "HuggingFaceM4/ChartQA",
            "HuggingFaceM4/DocVQA",
            '"HuggingFaceH4/ultrafeedback_binarized"',
            '"openai/gsm8k"',
            'doc.get("gate")',
        ):
            assert forbidden not in raw, f"{nb_path.name} contains broken token {forbidden!r}"

        install_cell_idx: int | None = None
        first_torch_or_actuator_idx: int | None = None
        env_vars: dict[str, str] = {}
        loop_vars: dict[str, list[str]] = {}
        for cidx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            tree = ast.parse(src, filename=f"{nb_path.name}:cell_{cidx}")
            if install_cell_idx is None and "actuator-train" in src and "pip" in src:
                install_cell_idx = cidx
            if first_torch_or_actuator_idx is None:
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import) and any(
                        alias.name.split(".")[0] in ("torch", "actuator") for alias in node.names
                    ):
                        first_torch_or_actuator_idx = cidx
                        break
                    if (
                        isinstance(node, ast.ImportFrom)
                        and node.module
                        and node.module.split(".")[0] in ("torch", "actuator")
                    ):
                        first_torch_or_actuator_idx = cidx
                        break

            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                ):
                    tname = node.targets[0].id
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        env_vars[tname] = node.value.value
                    elif (
                        isinstance(node.value, ast.List)
                        and node.value.elts
                        and all(
                            isinstance(e, ast.Constant) and isinstance(e.value, str)
                            for e in node.value.elts
                        )
                    ):
                        loop_vars[tname] = [str(e.value) for e in node.value.elts]
                if (
                    isinstance(node, ast.For)
                    and isinstance(node.target, ast.Name)
                    and isinstance(node.iter, ast.Name)
                    and node.iter.id in loop_vars
                ):
                    env_vars[node.target.id] = loop_vars[node.iter.id][0]

            # Validate every list literal passed to run_cmd(...) or subprocess.run(...)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not node.args:
                    continue
                is_cmd_call = (
                    isinstance(node.func, ast.Name) and node.func.id == "run_cmd"
                ) or (
                    isinstance(node.func, ast.Attribute) and node.func.attr == "run"
                )
                if not is_cmd_call:
                    continue
                arg0 = node.args[0]
                if not isinstance(arg0, ast.List) or not arg0.elts:
                    continue
                first = arg0.elts[0]
                if not (isinstance(first, ast.Constant) and first.value == "actuator"):
                    continue
                argv: list[str] = []
                for elt in arg0.elts[1:]:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        argv.append(elt.value)
                    elif isinstance(elt, ast.Name) and elt.id in env_vars:
                        argv.append(env_vars[elt.id])
                    else:
                        argv.append("runs/placeholder")
                total_cmds += 1
                ns = parser.parse_args(argv)
                if argv and argv[0] in ("train", "run"):
                    resolve_eval_flags(ns)

        assert install_cell_idx is not None, f"{nb_path.name} is missing an install cell"
        if first_torch_or_actuator_idx is not None:
            assert install_cell_idx < first_torch_or_actuator_idx, (
                f"{nb_path.name} imports torch/actuator (cell {first_torch_or_actuator_idx}) "
                f"before install cell ({install_cell_idx})"
            )

    assert total_cmds >= 60


def test_refuse_unavailable_surfaces_gated_repo_instead_of_padding_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When AutoConfig.from_pretrained hits a gated/401 Hub error on a recipe with
    padding_free or use_liger_kernel, refuse_unavailable re-raises the Hub error cleanly
    (so plain_error formats it as a gated-repo refusal) instead of blaming padding_free."""
    import torch
    from huggingface_hub.errors import GatedRepoError
    from transformers import AutoConfig

    from actuator.adapters.trl.appliance import refuse_unavailable

    class _FakeResponse:
        status_code = 401
        request = None

        def __init__(self) -> None:
            self.headers: dict[str, str] = {}

    gated = GatedRepoError("401 Client Error: Gated repo", response=_FakeResponse())  # type: ignore[arg-type]

    def _raise_gated(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("You are trying to access a gated repo.") from gated

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(AutoConfig, "from_pretrained", staticmethod(_raise_gated))

    r = parse_recipe(
        recipe(
            model="meta-llama/Llama-3.2-3B-Instruct",
            lora={},
            training={"engine": "actuator", "padding_free": True, "device": "cuda", "dtype": "bfloat16"},
        ),
        source="<gated-padding-free>",
    )
    with pytest.raises(OSError) as exc_info:
        refuse_unavailable(r)
    assert isinstance(exc_info.value.__cause__, GatedRepoError)

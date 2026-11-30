"""KTO, ORPO and GRPO through ``actuator run`` on their example recipes, and the
``training:``/``lora:`` blocks reaching TRL's trainer."""

from __future__ import annotations

from pathlib import Path

import pytest

from actuator.audit.receipt import read_receipt
from actuator.cli import main

pytestmark = pytest.mark.trl

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("kind", ["kto", "orpo", "grpo"])
def test_each_method_recipe_runs_and_exports_a_trained_model(kind, tmp_path) -> None:
    """Consumer: the user declaring ``transform.kind`` kto, orpo or grpo. Failures: a method
    that validates and then crashes (the exit and the receipt's method and steps); a GRPO
    reward that never varies (``training.reward_std``, TRL's own value, is 0, on the receipt
    a user reads; the weights check fails too, since nothing moves); a run that applies no
    update and exports the model it started from (the exported weights against the pinned
    base). Not proven here: that KTO's batches mix desirable and undesirable rows, or what
    the reward rewards."""
    import torch
    from transformers import AutoModelForCausalLM

    from actuator.recipes.schema import hub_source, load_recipe

    path = ROOT / "recipes" / "examples" / f"{kind}-tiny.yaml"
    assert main(["run", str(path), "--out", str(tmp_path)]) == 0
    receipt = read_receipt(tmp_path)
    recipe = load_recipe(path)
    assert receipt["run"]["transform"] == receipt["training"]["method"] == kind
    assert receipt["training"]["steps"] == recipe.budget.steps
    assert kind != "grpo" or receipt["training"]["reward_std"] > 0
    trained = AutoModelForCausalLM.from_pretrained(receipt["export"]["path"]).state_dict()
    source, revision = hub_source(recipe.model)
    base = AutoModelForCausalLM.from_pretrained(source, revision=revision).state_dict()
    assert any(not torch.equal(base[name], trained[name]) for name in base)


def test_declared_training_values_and_lora_reach_the_trainer(tmp_path, monkeypatch) -> None:
    """Consumer: the user declaring ``training:`` and ``lora:``. Failure: a declared rate
    the trainer does not use, or full fine-tuning where an adapter was declared."""
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from actuator.adapters.trl.appliance import load_dataset_for
    from actuator.adapters.trl.methods import build_method_trainer
    from actuator.recipes.schema import hub_source, parse_recipe

    monkeypatch.chdir(ROOT)
    document = yaml.safe_load((ROOT / "recipes/examples/kto-tiny.yaml").read_text())
    recipe = parse_recipe({**document, "training": {"learning_rate": 1e-3}, "lora": {"r": 8}})
    source, revision = hub_source(recipe.model)
    model = AutoModelForCausalLM.from_pretrained(source, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    trainer = build_method_trainer(
        recipe, model, tokenizer, load_dataset_for(recipe), str(tmp_path), 3
    )
    assert trainer.args.learning_rate == 1e-3
    assert trainer.model.peft_config["default"].r == 8

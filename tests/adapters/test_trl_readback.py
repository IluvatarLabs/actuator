"""Readback identity: a changed seed changes trainer_args_sha256."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.trl

MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def test_a_changed_seed_changes_the_arguments_digest() -> None:
    from actuator.adapters.trl.appliance import build_trainer
    from actuator.adapters.trl.readback import read_back
    from actuator.recipes.schema import parse_recipe

    def digest(seed: int) -> str:
        document = {
            "run": {"id": "readback", "seed": seed},
            "model": MODEL,
            "transform": {"kind": "sft", "dataset": "examples/data/tiny-sft.jsonl"},
            "budget": {"steps": 2},
            "training": {"device": "cpu", "dtype": "float32", "max_length": 64},
            "report": "out/readback/",
        }
        recipe = parse_recipe(document, source="<readback>")
        trainer, _tokenizer = build_trainer(recipe)
        return read_back(trainer, "sft")["trainer_args_sha256"]

    assert digest(0) != digest(1)

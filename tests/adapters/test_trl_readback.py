"""Consumer: a reader comparing two runs' receipts, for whom two runs of one recipe
digest equal. Failure: an identity that leaves out the training arguments, so two
different trainings read as one; a changed seed must change it."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.trl


def test_a_changed_seed_changes_the_arguments_digest() -> None:
    from actuator.adapters.trl.appliance import build_trainer
    from actuator.adapters.trl.readback import read_back
    from actuator.recipes.compile import compile_recipe
    from actuator.recipes.schema import parse_recipe

    def digest(seed: int) -> str:
        document = yaml.safe_load(Path("recipes/examples/guard-sft.yaml").read_text())
        document["run"]["seed"] = seed
        compiled = compile_recipe(parse_recipe(document, source="<readback>"))
        trainer, _tokenizer = build_trainer(compiled.recipe, compiled)
        return read_back(trainer, "sft")["trainer_args_sha256"]

    assert digest(0) != digest(1)

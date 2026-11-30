"""Consumer: a user scoring another tool's trained model the way Actuator scores its
own, and a user re-scoring a run whose recipe declared an ``evaluation:`` profile, with
that profile. Failure: the command scores the run's exported model differently from the
run (other bytes, rendering or decoding), so a comparison measures the evaluators
instead of the models."""

import json
from importlib.metadata import version
from pathlib import Path

import pytest
import yaml

from actuator.cli import main

pytestmark = pytest.mark.trl
ROOT = Path(__file__).resolve().parents[2]


def test_eval_reproduces_a_runs_completions_from_its_exported_artifact(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(ROOT)
    document = yaml.safe_load(Path("recipes/examples/guard-sft.yaml").read_text())
    profile = {
        "engine_version": version("transformers"),
        "device": "cpu",
        "dtype": "bfloat16",
        "max_new_tokens": 24,
        "apply_chat_template": False,
    }
    recipe, out = tmp_path / "recipe.yaml", tmp_path / "run"
    recipe.write_text(yaml.safe_dump({**document, "evaluation": profile}))
    assert main(["run", str(recipe), "--out", str(out)]) == 0
    capsys.readouterr()
    flags = ["--pack", "format-invariants", "--device", "cpu", "--dtype", "bfloat16", "--json"]
    assert main(["eval", str(out / "export-native"), *flags]) == 0
    report = json.loads(capsys.readouterr().out)
    final = json.loads((out / "final-completions.json").read_text())["format-invariants"]
    assert [row["completion"] for row in report["rows"]] == final

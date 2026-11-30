"""Real SFT → export → native evaluation; deliberately unmet test acceptance.

The tiny fixture has no extraction quality. This proves execution and rejection,
not a useful trained model or product pass criteria.
"""

import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import pytest
import yaml

from actuator.actuators.export import inspect_artifact
from actuator.audit.evidence import digest_file
from actuator.cli import main
from actuator.eval.runtime import RuntimeProfile

pytestmark = pytest.mark.trl


def test_workflow_trains_exports_evaluates_and_stops_dependent_stage(tmp_path):
    from huggingface_hub import snapshot_download

    root = Path(__file__).resolve().parents[2]
    model = snapshot_download(
        "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
        revision="4b10ebee6e13a2669155516652960f50984399fd", local_files_only=True,
    )
    data = root / "examples/data/tiny-sft.jsonl"
    recipe = tmp_path / "sft.yaml"
    recipe.write_text(yaml.safe_dump({
        "model": model, "transform": {"kind": "sft", "dataset": str(data)},
        "budget": {"steps": 2}, "preserve": [{"probe": "squad-json-mini", "setpoint": "no-regression"}],
        "guardrails": ["nan_halt"], "report": "unused",
        "sft": {"max_length": 64, "learning_rate": 1e-5, "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 1, "device": "cpu", "dtype": "float32"},
    }))
    workflow = {
        "version": 1, "id": "real-rejection", "report": str(tmp_path / "out"),
        "reference": {"model": {"path": model, "sha256": inspect_artifact(model).digest},
                      "tokenizer": {"path": model, "sha256": inspect_artifact(model).digest}},
        "data": [{"path": str(data), "sha256": digest_file(data)}],
        "runtime": asdict(RuntimeProfile(version("transformers"), "cpu", "float32", 2)),
        "acceptance": {"minimum_scores": {"squad-json-mini": 1.0},
                       "maximum_regressions": {"squad-json-mini": 0.0}},
        "budget_seconds": 120.0,
        "stages": [{"id": name, "recipe": {"path": str(recipe), "sha256": digest_file(recipe)},
                    "input": "original" if i == 0 else "previous", "require": ["preservation", "runtime"]}
                   for i, name in enumerate(("first", "dependent"))],
    }
    source = tmp_path / "workflow.yaml"
    source.write_text(yaml.safe_dump(workflow))
    assert main(["run-workflow", str(source)]) == 2
    out = tmp_path / "out"
    receipt = json.loads((out / "stages/first/receipt.json").read_text())
    assert receipt["contract"]["steps"] == 2
    assert receipt["contract"]["status"] == "completed"
    assert receipt["export"]["performed"]
    runtime = json.loads((out / "runtime/first.json").read_text())
    assert runtime["status"] == "completed", runtime["failures"]
    assert runtime["artifact"]["digest"] == receipt["export"]["digest"]
    assert len(runtime["rows"]) == 64
    qualification = json.loads((out / "qualification.json").read_text())
    assert qualification["status"] == "not_qualified"
    assert not (out / "stages/dependent").exists()
    assert not (out / "qualified.json").exists()
    assert digest_file(recipe) == workflow["stages"][0]["recipe"]["sha256"]
    # Existing output is never overwritten; a changed dataset refuses before work.
    assert main(["run-workflow", str(source)]) == 2
    first_receipt_hash = digest_file(out / "stages/first/receipt.json")
    workflow["report"] = str(tmp_path / "repeat")
    source.write_text(yaml.safe_dump(workflow))
    assert main(["run-workflow", str(source)]) == 2
    repeated = json.loads((tmp_path / "repeat/runtime/first.json").read_text())
    assert repeated["scores"] == runtime["scores"]
    assert repeated["status"] == "completed"
    repeated_verdict = json.loads((tmp_path / "repeat/qualification.json").read_text())
    assert repeated_verdict["reference_artifact"]["digest"] == workflow["reference"]["model"]["sha256"]
    assert digest_file(out / "stages/first/receipt.json") == first_receipt_hash
    # Control omitted: a stage with no contract is judged on its trainer's read-back.
    omitted = tmp_path / "omitted.yaml"
    omitted.write_text(yaml.safe_dump({**yaml.safe_load(recipe.read_text()), "guardrails": []}))
    workflow["stages"][0]["recipe"] = {"path": str(omitted), "sha256": digest_file(omitted)}
    workflow["report"] = str(tmp_path / "omitted")
    source.write_text(yaml.safe_dump(workflow))
    main(["run-workflow", str(source)])
    assert json.loads((tmp_path / "omitted/qualification.json").read_text())["status"] == "not_qualified"
    workflow["report"] = str(tmp_path / "changed")
    workflow["data"][0]["sha256"] = "sha256:" + "0" * 64
    source.write_text(yaml.safe_dump(workflow))
    assert main(["run-workflow", str(source)]) == 2
    assert not (tmp_path / "changed").exists()
    workflow["data"][0]["sha256"] = digest_file(data)
    pinned = tmp_path / "pinned-artifact"
    pinned.mkdir()
    (pinned / "weights").write_text("input that must remain untouched")
    workflow["reference"]["model"] = {"path": str(pinned), "sha256": inspect_artifact(pinned).digest}
    workflow["report"] = str(pinned / "run")
    source.write_text(yaml.safe_dump(workflow))
    assert main(["run-workflow", str(source)]) == 2
    assert not (pinned / "run").exists()
    workflow["reference"]["model"]["path"] = str(tmp_path / "absent-model")
    workflow["report"] = str(tmp_path / "changed")
    source.write_text(yaml.safe_dump(workflow))
    assert main(["run-workflow", str(source)]) == 2
    assert not (tmp_path / "changed").exists()

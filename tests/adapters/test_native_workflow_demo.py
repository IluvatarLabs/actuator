"""Actual native training, previous-artifact handoff and final model consumption.

The tiny random model is an installation fixture, not a capability result. This
single functional check covers the documented controller-omitted user journey.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.trl


def test_native_demo_hands_off_and_consumes_exact_artifact(tmp_path):
    from huggingface_hub import snapshot_download

    from actuator.actuators.export import inspect_artifact
    from actuator.cli import main

    root = Path(__file__).resolve().parents[2]
    demo = root / "examples/native_workflow_demo.py"
    model = snapshot_download(
        "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
        revision="4b10ebee6e13a2669155516652960f50984399fd", local_files_only=True,
    )
    prepared = tmp_path / "demo"
    subprocess.run([sys.executable, str(demo), "prepare", "--model", model,
                    "--output", str(prepared)], check=True, timeout=30)
    assert main(["run-workflow", str(prepared / "workflow.json")]) == 0
    out = prepared / "result"
    result = json.loads((out / "qualification.json").read_text())
    assert result["status"] == "qualified", result
    first, second = result["stages"]
    assert first["kind"] == second["kind"] == "native"
    assert first["control"] == second["control"] == "omitted"
    assert first["input"]["digest"] == inspect_artifact(model).digest
    # The second native trainer consumes first-stage bytes, while its evaluator
    # still compares to the original model. The final model differs from both inputs.
    first_result = json.loads((out / "stages/first/run-result.json").read_text())
    second_result = json.loads((out / "stages/second/run-result.json").read_text())
    assert second_result["input_model"] == first_result["artifact"]
    assert second_result["artifact"]["sha256"] != first_result["artifact"]["sha256"]
    evaluation = json.loads((out / "stages/second/eval-result.json").read_text())
    assert evaluation["reference"]["artifact"]["sha256"] == inspect_artifact(model).digest
    assert not list(out.rglob("audit.jsonl"))
    assert not list(out.rglob("receipt.json"))
    consumed = subprocess.run([sys.executable, str(demo), "consume", "--qualified",
                               str(out / "qualified.json")], check=True,
                              capture_output=True, text=True, timeout=45)
    response = json.loads(consumed.stdout.splitlines()[-1])
    assert response["artifact"]["digest"] == result["candidate_artifact"]["digest"]
    assert response["generated_tokens"] > 0

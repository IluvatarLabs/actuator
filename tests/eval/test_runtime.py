"""A runtime qualification cannot pass on changed bytes or absent measurements."""

from copy import deepcopy
from dataclasses import asdict

import pytest

from actuator.actuators.export import inspect_artifact
from actuator.eval.runtime import RuntimeAcceptance, RuntimeProfile, qualify_runtime
from actuator.probes import load_pack


@pytest.fixture
def measured(tmp_path):
    # Explicit report fixture for adjudication, not a simulated inference result.
    model = tmp_path / "model"
    model.mkdir()
    (model / "weights").write_text("original")
    artifact = inspect_artifact(model).as_dict()
    pack = load_pack("squad-json-mini")
    import json

    rows = [{"pack": pack.name, "id": p.id,
             "completion": json.dumps({"answer": json.loads(p.answer)[0]})}
            for p in pack.prompts]
    return {
        "status": "completed", "artifact": artifact, "tokenizer": artifact,
        "profile": asdict(RuntimeProfile("5.15.0", "cpu", "float32", 128)),
        "runtime": {"transformers": "5.15.0"}, "hardware": {"device": "cpu"},
        "rendering": {"chat_template": "template", "generation_config": {}},
        "packs": {pack.name: pack.as_dict()}, "rows": rows,
        "metrics": {"p95_request_seconds": 1.0, "peak_process_rss_bytes": 1000.0,
                    "peak_device_memory_bytes": None}, "failures": [],
    }


def test_original_reference_detects_cumulative_loss(measured):
    candidate = deepcopy(measured)
    candidate["rows"][0]["completion"] = '{"answer":"wrong"}'
    result = qualify_runtime(measured, candidate, RuntimeAcceptance(
        minimum_scores={"squad-json-mini": 0.5},
        maximum_regressions={"squad-json-mini": 0.0},
    ))
    assert result["status"] == "not_qualified"
    assert any(c["kind"] == "preservation" and c["status"] == "fail" for c in result["checks"])


def test_required_missing_device_peak_cannot_be_substituted_with_process_rss(measured):
    result = qualify_runtime(measured, measured, RuntimeAcceptance(
        minimum_scores={"squad-json-mini": 0.5},
        maximum_metrics={"peak_device_memory_bytes": 1e9},
    ))
    assert result["status"] == "indeterminate"


@pytest.mark.parametrize("change", [
    "profile", "artifact", "missing_reply", "extra_reply", "changed_workload", "load_failure",
])
def test_incomparable_or_incomplete_runtime_evidence_does_not_qualify(measured, change):
    candidate = deepcopy(measured)
    if change == "profile":
        candidate["profile"]["max_new_tokens"] = 2
    elif change == "artifact":
        from pathlib import Path

        (Path(candidate["artifact"]["path"]) / "weights").write_text("replaced")
    elif change == "missing_reply":
        candidate["rows"].pop()
    elif change == "extra_reply":
        candidate["rows"].append({"pack": "other", "id": "extra", "completion": "{}"})
    elif change == "changed_workload":
        extra = load_pack("format-invariants")
        candidate["packs"][extra.name] = extra.as_dict()
    else:
        candidate["status"] = "failed"
        candidate["failures"] = ["model failed to load"]
    assert qualify_runtime(measured, candidate, RuntimeAcceptance(
        minimum_scores={"squad-json-mini": 0.5},
    ))["status"] == "failed"


def test_different_tokenizer_bytes_cannot_qualify(measured, tmp_path):
    candidate = deepcopy(measured)
    tokenizer = tmp_path / "other-tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text("different normalization")
    candidate["tokenizer"] = inspect_artifact(tokenizer).as_dict()
    assert qualify_runtime(measured, candidate, RuntimeAcceptance(
        minimum_scores={"squad-json-mini": 0.5},
    ))["status"] == "failed"


def _flip_wrong(report, indices):
    """Make the listed row indices score 0 (a wrong-but-valid extraction)."""
    for i in indices:
        report["rows"][i]["completion"] = '{"answer":"wrong"}'


def test_underresolved_zero_tolerance_pass_is_unmeasured_with_the_power_reason(measured):
    # With churn present, a zero-tolerance point-pass is a fair
    # coin, not a preservation finding. Fold into indeterminate, never into
    # qualified.
    reference, candidate = deepcopy(measured), deepcopy(measured)
    _flip_wrong(reference, [0])               # candidate right at 0: 1 gain
    _flip_wrong(candidate, [1])               # reference right at 1: 1 loss
    result = qualify_runtime(reference, candidate, RuntimeAcceptance(
        minimum_scores={"squad-json-mini": 0.5},
        maximum_regressions={"squad-json-mini": 0.0},
    ))
    check = next(c for c in result["checks"] if c["kind"] == "preservation")
    assert check["status"] == "unmeasured"
    assert check["loss"] == pytest.approx(0.0)
    assert (check["gains"], check["losses"]) == (1, 1)
    assert check["bound_items"] == 0.0
    assert check["minimal_detectable_items"] is None
    assert "regression" in check["reason"] and "unmeasured" in check["reason"]
    assert result["status"] == "indeterminate"

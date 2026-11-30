"""Native qualifier statistics: the power rule on a change bound.

Host-supplied aggregate
metrics carry no statistics Actuator could honestly invent; when both arms carry
matching per-item vectors, the exact paired statistics attach additively. The one
test here: a point pass on a change bound narrower than the instrument can resolve
is indeterminate, with the power reason. The ``change_vs_input_*`` bounds and the
control report are tested through real workflow runs in ``test_native_workflow.py``.
"""

import pytest

from actuator.recipes import native
from actuator.recipes.native import (
    NativeMetricRule,
    qualify_native,
)

SHA = "sha256:" + "0" * 64


def _descriptor():
    return {"path": "model", "format": "dir", "sha256": SHA, "files": ["weights"]}


def _arm(metrics, per_item=None):
    arm = {
        "artifact": _descriptor(),
        "tokenizer": _descriptor(),
        "runtime": {"engine": "vllm"},
        "hardware": {"device": "cpu"},
        "rendering": {"chat_template": "t"},
        "metrics": metrics,
    }
    if per_item is not None:
        arm["per_item"] = per_item
    return arm


def _evaluation(reference, candidate):
    return native.NativeEvaluationResult.model_validate({
        "schema": "actuator.native-evaluation/v1",
        "status": "completed",
        "reference": reference,
        "candidate": candidate,
        "workload": [{"path": "eval.jsonl", "sha256": SHA}],
        "evidence": [{"path": "report.json", "sha256": SHA}],
    })


# --- The power rule on the native path ---------------------------------------


def _fraction_arms(n, *, hits, losses, gains, metric="accuracy"):
    """Two arms whose reported metric IS its own per-item mean.

    The host's two numbers state the units themselves, which is what lets the
    qualifier compare a declared bound with what the instrument can resolve
    without assuming anything about the metric.
    """
    assert losses <= hits and gains <= n - hits
    reference = [1] * hits + [0] * (n - hits)
    candidate = list(reference)
    for index in range(losses):
        candidate[index] = 0
    for index in range(hits, hits + gains):
        candidate[index] = 1
    return _evaluation(
        _arm({metric: sum(reference) / n}, per_item={metric: reference}),
        _arm({metric: sum(candidate) / n}, per_item={metric: candidate}),
    )


def test_an_underresolved_change_bound_is_indeterminate_with_the_power_reason():
    # A preservation bound: change_minimum -3.125pp on a 64-item
    # pack is 2 items, and at 5 changed items nothing under 5 is distinguishable
    # from churn. The point pass does not establish the bound.
    report = _fraction_arms(64, hits=40, losses=2, gains=3)
    result = qualify_native(
        report, {"accuracy": NativeMetricRule(change_minimum=-0.03125)}
    )
    check = next(c for c in result["checks"] if c["field"] == "change_minimum")
    assert check["status"] == "indeterminate"
    assert check["per_item"]["bound_items"] == pytest.approx(2.0)
    assert check["per_item"]["minimal_detectable_items"] == 5
    assert "2 of them against this bound" in check["reason"]
    assert "indeterminate with its power reason" in check["reason"]
    assert result["status"] == "indeterminate"

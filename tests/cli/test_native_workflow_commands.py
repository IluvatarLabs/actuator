"""The installed journey: run-workflow renders, explain verifies, templates ship.

Fixtures are hand-pinned completed native run/evaluation documents — no
subprocess, no ML stack — so these tests hold the CLI's rendering and exit
contracts, not the coordinator's admission logic (that proof lives in
``tests/recipes/test_native_workflow.py``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from actuator.actuators.export import inspect_artifact
from actuator.audit.evidence import digest_file
from actuator.cli._main import (
    EXIT_BLOCKED,
    EXIT_OK,
    EXIT_REFUSED,
    main,
)

_CONTEXT = {
    "runtime": {"name": "fixture-runtime", "version": "1"},
    "hardware": {"device": "cpu"},
    "rendering": {"policy": "fixture-v1"},
}


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _pin(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": digest_file(path)}


def _dir_pin(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": inspect_artifact(path).digest}


def _identity(path: Path) -> dict:
    artifact = inspect_artifact(path)
    return {
        "path": artifact.path,
        "format": artifact.format,
        "sha256": artifact.digest,
        "files": list(artifact.files),
    }


def _workflow(
    tmp_path: Path,
    *,
    with_evaluation: bool,
    artifact_kind: str = "deployment",
    change_minimum: float = 1.0,
) -> Path:
    model = tmp_path / "original-model"
    tokenizer = tmp_path / "original-tokenizer"
    artifact = tmp_path / "native-artifact"
    paired_tokenizer = tmp_path / "paired-tokenizer"
    for directory in (model, tokenizer, artifact, paired_tokenizer):
        directory.mkdir()
    (model / "weights.bin").write_bytes(b"original model\n")
    (tokenizer / "tokenizer.json").write_text('{"version": "original"}\n')
    (artifact / "weights.bin").write_bytes(b"native candidate\n")
    (paired_tokenizer / "tokenizer.json").write_text('{"version": "candidate"}\n')

    run_evidence = tmp_path / "train-summary.json"
    _write(run_evidence, {"status": "completed", "optimizer_steps": 1})
    run_result = tmp_path / "run-result.json"
    _write(
        run_result,
        {
            "schema": "actuator.native-run/v1",
            "status": "completed",
            "input_model": _identity(model),
            "input_tokenizer": _identity(tokenizer),
            "artifact_kind": artifact_kind,
            "artifact": _identity(artifact),
            "tokenizer": _identity(paired_tokenizer),
            "evidence": [_pin(run_evidence)],
            "resources": {"optimizer_steps": 1, "wall_seconds": 12.5},
            "reason": None,
        },
    )

    native: dict = {
        "host": "fixture-host",
        "run": {"result": _pin(run_result)},
        "config": [],
        "data": [],
    }
    if with_evaluation:
        workload = tmp_path / "workload.json"
        _write(workload, {"metric": "score", "scope": "cli fixture"})
        eval_evidence = tmp_path / "eval-evidence.json"
        _write(eval_evidence, {"score": {"reference": 1.0, "candidate": 2.0}})
        eval_result = tmp_path / "eval-result.json"
        _write(
            eval_result,
            {
                "schema": "actuator.native-evaluation/v1",
                "status": "completed",
                "reference": {
                    "artifact": _identity(model),
                    "tokenizer": _identity(tokenizer),
                    **_CONTEXT,
                    "metrics": {"score": 1.0},
                },
                "candidate": {
                    "artifact": _identity(artifact),
                    "tokenizer": _identity(paired_tokenizer),
                    **_CONTEXT,
                    "metrics": {"score": 2.0},
                },
                "workload": [_pin(workload)],
                "evidence": [_pin(eval_evidence)],
                "reason": None,
            },
        )
        native["evaluate"] = {
            "operation": {"result": _pin(eval_result)},
            "workload": [_pin(workload)],
            "acceptance": {"score": {"change_minimum": change_minimum}},
        }

    source = tmp_path / "workflow.json"
    _write(
        source,
        {
            "version": 1,
            "id": "cli-fixture",
            "report": "qualification",
            "budget_seconds": 86400.0,
            "reference": {"model": _dir_pin(model), "tokenizer": _dir_pin(tokenizer)},
            "data": [],
            "stages": [
                {
                    "id": "native-stage",
                    "input": "original",
                    "require": ["runtime"],
                    "native": native,
                }
            ],
        },
    )
    return source


def test_run_workflow_and_explain_exit_two_on_a_not_qualified_verdict(
    tmp_path, capsys
):
    """not_qualified keeps its refusal-family exit (2): the gate said no, and
    `&& deploy` must not proceed."""
    source = _workflow(tmp_path, with_evaluation=True, change_minimum=5.0)

    assert main(["run-workflow", str(source)]) == EXIT_BLOCKED
    out = capsys.readouterr().out
    assert "workflow cli-fixture: NOT_QUALIFIED" in out

    assert main(["explain", str(tmp_path / "qualification")]) == EXIT_BLOCKED
    assert "MISMATCH" not in capsys.readouterr().out


def test_explain_refuses_tampered_workflow_evidence(tmp_path, capsys):
    source = _workflow(tmp_path, with_evaluation=False)
    main(["run-workflow", str(source)])
    capsys.readouterr()
    (tmp_path / "train-summary.json").write_text('{"status": "rewritten"}\n')

    report = tmp_path / "qualification"
    assert main(["explain", str(report)]) == EXIT_REFUSED
    captured = capsys.readouterr()
    assert "MISMATCH" in captured.out
    assert "integrity" in captured.err

    # The machine format carries the same verdict: a --json consumer must not
    # receive a clean-looking document for a tampered run.
    assert main(["explain", str(report), "--json"]) == EXIT_REFUSED
    captured = capsys.readouterr()
    document = json.loads(captured.out)
    assert document["integrity_problems"], document
    assert "integrity_problems" in captured.err


def test_explain_verifies_the_whole_selection_document(tmp_path, capsys):
    """A swapped tokenizer in qualified.json — the field a deployment consumer
    loads — must be a MISMATCH, not exit 0."""
    source = _workflow(tmp_path, with_evaluation=True)
    main(["run-workflow", str(source)])
    capsys.readouterr()
    report = tmp_path / "qualification"
    qualified_path = report / "qualified.json"
    qualified = json.loads(qualified_path.read_text())

    swapped = dict(qualified)
    swapped["tokenizer"] = qualified["artifact"]
    qualified_path.write_text(json.dumps(swapped))
    assert main(["explain", str(report)]) == EXIT_REFUSED
    out = capsys.readouterr().out
    assert "MISMATCH" in out and "selection differs" in out

    # A selection that is valid JSON but not a document is equally unusable
    # and must say so, not silently skip verification.
    qualified_path.write_text("[]")
    assert main(["explain", str(report)]) == EXIT_REFUSED
    assert "not a selection document" in capsys.readouterr().out

    # An extra field would be consumed unverified; refuse until it is listed.
    padded = dict(qualified)
    padded["extra"] = {"anything": 1}
    qualified_path.write_text(json.dumps(padded))
    assert main(["explain", str(report)]) == EXIT_REFUSED
    assert "unverified fields" in capsys.readouterr().out

    # Restored byte-for-byte, the report explains clean again.
    qualified_path.write_text(json.dumps(qualified, indent=2, allow_nan=False) + "\n")
    assert main(["explain", str(report)]) == EXIT_OK

    # The plain register (the web app's `plain`): the same exit; the metric sentence
    # states the trained model's number first and the original's second; every number
    # stated is a number the stages recorded.
    assert main(["explain", str(report), "--plain"]) == EXIT_OK
    capsys.readouterr()
    assert main(["explain", str(report), "--json"]) == EXIT_OK
    document = json.loads(capsys.readouterr().out)
    stated = [[float(n) for n in re.findall(r"-?\d+\.?\d*", line)] for line in document["plain"]]
    metric = document["stages"][0]["runtime"]["metrics"]["score"]
    assert stated[0] == [metric["candidate"], metric["reference"]]
    assert {n for line in stated for n in line} <= set(_numbers_in(document["stages"]))


def _numbers_in(value) -> list[float]:
    if isinstance(value, dict):
        return [n for item in value.values() for n in _numbers_in(item)]
    if isinstance(value, list):
        return [n for item in value for n in _numbers_in(item)]
    return [float(value)] if type(value) in (int, float) else []

"""Functional proof for importing a completed host-native run.

The importer lives in the package and the installed CLI is the front door, so the
test drives ``main(["import-native-run", …])`` in-process (no ``PYTHONPATH``, no
copied helper): the run-result and workflow documents it writes pin the run's
inputs and artifact by digest, and ``run_workflow`` then admits the import with no
evaluator, no ML package imported and no AHC.
"""

from __future__ import annotations

import builtins
import json
from pathlib import Path

from actuator.actuators.export import inspect_artifact
from actuator.audit.evidence import EvidenceBundle, digest_file
from actuator.cli._main import EXIT_OK, main


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _inputs(tmp_path: Path) -> dict[str, Path]:
    model = tmp_path / "original-model"
    tokenizer = tmp_path / "original-tokenizer"
    artifact = tmp_path / "native-artifact"
    paired_tokenizer = tmp_path / "paired-tokenizer"
    for directory in (model, tokenizer, artifact, paired_tokenizer):
        directory.mkdir()
    (model / "weights.bin").write_bytes(b"original model\n")
    (tokenizer / "tokenizer.json").write_text('{"version": "original"}\n')
    (artifact / "weights.bin").write_bytes(b"native candidate\n")
    (paired_tokenizer / "tokenizer.json").write_text(
        '{"version": "candidate"}\n'
    )
    config = tmp_path / "native-config.json"
    data = tmp_path / "dataset-manifest.json"
    evidence = tmp_path / "train-summary.json"
    _write(config, {"optimizer": "host-owned", "steps": 1})
    _write(data, {"dataset": "fixture", "rows": 2})
    _write(evidence, {"status": "completed", "optimizer_steps": 1})
    return {
        "model": model,
        "tokenizer": tokenizer,
        "artifact": artifact,
        "paired_tokenizer": paired_tokenizer,
        "config": config,
        "data": data,
        "evidence": evidence,
    }


def _argv(paths: dict[str, Path], output: Path) -> list[str]:
    return [
        "import-native-run",
        "--host",
        "fixture-native-host",
        "--input-model",
        str(paths["model"]),
        "--input-tokenizer",
        str(paths["tokenizer"]),
        "--artifact",
        str(paths["artifact"]),
        "--artifact-kind",
        "deployment",
        "--tokenizer",
        str(paths["paired_tokenizer"]),
        "--config",
        str(paths["config"]),
        "--data",
        str(paths["data"]),
        "--evidence",
        str(paths["evidence"]),
        "--output",
        str(output),
        "--reason",
        "Imported from the host's completed fixture run.",
    ]


def test_imported_run_is_admitted_without_evaluator_ml_or_ahc(
    tmp_path, monkeypatch, capsys
):
    paths = _inputs(tmp_path)
    output = tmp_path / "intake"

    assert main(_argv(paths, output)) == EXIT_OK
    rendered = capsys.readouterr().out
    assert str(output / "run-result.json") in rendered
    assert str(output / "workflow.json") in rendered
    assert f"next: actuator run-workflow {output / 'workflow.json'}" in rendered

    run_result = json.loads((output / "run-result.json").read_text())
    workflow = json.loads((output / "workflow.json").read_text())
    original_model = inspect_artifact(paths["model"])
    original_tokenizer = inspect_artifact(paths["tokenizer"])
    candidate = inspect_artifact(paths["artifact"])
    candidate_tokenizer = inspect_artifact(paths["paired_tokenizer"])

    assert run_result["schema"] == "actuator.native-run/v1"
    assert run_result["status"] == "completed"
    assert run_result["artifact_kind"] == "deployment"
    # The GENERIC helper never parses host reports: resources stay {} even
    # though the packaged builder accepts them from project wrappers — a
    # wrapper parameter leaking into this path is the failure checked here.
    assert run_result["resources"] == {}
    assert run_result["reason"] == "Imported from the host's completed fixture run."
    assert run_result["input_model"]["sha256"] == original_model.digest
    assert run_result["input_tokenizer"]["sha256"] == original_tokenizer.digest
    assert run_result["artifact"]["sha256"] == candidate.digest
    assert run_result["tokenizer"]["sha256"] == candidate_tokenizer.digest
    assert run_result["evidence"] == [
        {
            "path": str(paths["evidence"].resolve()),
            "sha256": digest_file(paths["evidence"]),
        }
    ]
    assert workflow["reference"] == {
        "model": {"path": original_model.path, "sha256": original_model.digest},
        "tokenizer": {
            "path": original_tokenizer.path,
            "sha256": original_tokenizer.digest,
        },
    }
    assert workflow["budget_seconds"] == 86_400.0
    stage = workflow["stages"][0]
    assert stage["input"] == "original"
    assert stage["require"] == ["runtime"]
    assert stage["native"]["host"] == "fixture-native-host"
    assert "evaluate" not in stage["native"]
    assert stage["native"]["run"]["result"] == {
        "path": "run-result.json",
        "sha256": digest_file(output / "run-result.json"),
    }
    assert stage["native"]["config"] == [
        {
            "path": str(paths["config"].resolve()),
            "sha256": digest_file(paths["config"]),
        }
    ]
    assert stage["native"]["data"] == [
        {
            "path": str(paths["data"].resolve()),
            "sha256": digest_file(paths["data"]),
        }
    ]

    original_import = builtins.__import__

    def reject_ml(name, *args, **kwargs):
        if name.split(".", 1)[0] in {"datasets", "torch", "transformers", "trl"}:
            raise AssertionError(f"native intake imported ML package {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_ml)
    from actuator.recipes.workflow import run_workflow

    qualification = run_workflow(output / "workflow.json")

    assert qualification["status"] == "indeterminate", qualification
    assert qualification["candidate_artifact"] is None
    admitted = qualification["stages"][0]
    assert admitted["kind"] == "native"
    assert admitted["host"] == "fixture-native-host"
    assert admitted["control"] == "omitted"
    assert admitted["artifact_kind"] == "deployment"
    assert admitted["status"] == "indeterminate"
    assert admitted["artifact"]["digest"] == candidate.digest
    assert admitted["tokenizer"]["digest"] == candidate_tokenizer.digest
    assert "evaluation_process_exit" not in admitted
    report = output / "qualification"
    assert qualification["report"] == str(report)
    assert not (report / "qualified.json").exists()
    assert not list(report.rglob("receipt.json"))
    assert not list(report.rglob("audit.jsonl"))
    assert EvidenceBundle.from_dict(qualification["evidence"]).verify(report) == ()

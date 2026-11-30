"""``actuator lock``: pins as a compile step.

The named, reachable failures: a new user starting from a template gets
placeholder digests plus two different ``python -c`` one-liners per pin (a
hand-typo'd digest is indistinguishable from tampering at run time); and a
lock step that recomputed digests the operator had
already pinned would silently launder a byte change into a fresh identity.
Lock computes placeholders only; ``run-workflow`` verifies.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from actuator.actuators.export import inspect_artifact
from actuator.audit.evidence import digest_file
from actuator.cli._main import EXIT_INDETERMINATE, EXIT_OK, main
from actuator.recipes.lock import PLACEHOLDER_DIGEST, lock_workflow
from actuator.recipes.workflow import WorkflowSpec

BOGUS_DIGEST = "sha256:" + "a" * 64


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _identity(path: Path) -> dict:
    artifact = inspect_artifact(path)
    return {
        "path": artifact.path,
        "format": artifact.format,
        "sha256": artifact.digest,
        "files": list(artifact.files),
    }


def _template_shaped(tmp_path: Path, *, config_digest: str = PLACEHOLDER_DIGEST) -> Path:
    """A completed-run intake exactly as the shipped template teaches it:

    absolute directory pins for the reference block, a relative file pin for
    the run result, every digest a placeholder (except where a test pins one
    deliberately), comments' two-recipe distinction embodied by the shapes.
    """
    model = tmp_path / "original-model"
    tokenizer = tmp_path / "original-tokenizer"
    artifact = tmp_path / "candidate"
    for directory in (model, tokenizer, artifact):
        directory.mkdir()
    (model / "weights.bin").write_bytes(b"original model\n")
    (tokenizer / "tokenizer.json").write_text('{"version": "original"}\n')
    (artifact / "weights.bin").write_bytes(b"native candidate\n")

    evidence = tmp_path / "train-summary.json"
    _write_json(evidence, {"status": "completed"})
    config = tmp_path / "host-config.yaml"
    config.write_text("optimizer: fixture\n")
    _write_json(
        tmp_path / "run-result.json",
        {
            "schema": "actuator.native-run/v1",
            "status": "completed",
            "input_model": _identity(model),
            "input_tokenizer": _identity(tokenizer),
            "artifact_kind": "deployment",
            "artifact": _identity(artifact),
            "tokenizer": _identity(tokenizer),
            "evidence": [{"path": str(evidence), "sha256": digest_file(evidence)}],
            "resources": {"optimizer_steps": 1},
            "reason": "Completed native run admitted by lock fixture.",
        },
    )

    source = tmp_path / "workflow.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "id": "lock-fixture",
                "report": "qualification",
                "budget_seconds": 86400.0,
                "reference": {
                    "model": {"path": str(model), "sha256": PLACEHOLDER_DIGEST},
                    "tokenizer": {"path": str(tokenizer), "sha256": PLACEHOLDER_DIGEST},
                },
                "stages": [
                    {
                        "id": "imported-native-run",
                        "input": "original",
                        "require": ["runtime"],
                        "native": {
                            "host": "lock-fixture-host",
                            "run": {
                                "result": {
                                    "path": "run-result.json",
                                    "sha256": PLACEHOLDER_DIGEST,
                                }
                            },
                            "config": [
                                {"path": str(config), "sha256": config_digest}
                            ],
                        },
                    }
                ],
            },
            sort_keys=False,
        )
    )
    return source


def test_lock_resolves_placeholders_by_pin_kind_and_leaves_real_digests_alone(tmp_path):
    """Directory pins via inspect_artifact, file pins via digest_file — the
    two-recipe distinction the templates document — and a digest the operator
    already filled in (here deliberately wrong) is not recomputed: lock
    computes, run verifies."""
    source = _template_shaped(tmp_path, config_digest=BOGUS_DIGEST)

    locked = lock_workflow(source)
    document = yaml.safe_load(locked["text"])

    reference = document["reference"]
    assert reference["model"]["sha256"] == inspect_artifact(tmp_path / "original-model").digest
    assert (
        reference["tokenizer"]["sha256"]
        == inspect_artifact(tmp_path / "original-tokenizer").digest
    )
    run_pin = document["stages"][0]["native"]["run"]["result"]
    assert run_pin["sha256"] == digest_file(tmp_path / "run-result.json")
    # The directory digest is not a file digest of anything: the two recipes
    # genuinely differ, so using the wrong one is a run-time identity failure.
    assert reference["model"]["sha256"] != digest_file(tmp_path / "original-model/weights.bin")

    assert document["stages"][0]["native"]["config"][0]["sha256"] == BOGUS_DIGEST
    assert sorted(locked["resolved"]) == [
        "reference.model",
        "reference.tokenizer",
        "stages[0].native.run.result",
    ]
    assert locked["unchanged"] == ["stages[0].native.config[0]"]
    WorkflowSpec.model_validate(document)


def test_locked_template_document_runs_end_to_end(tmp_path, capsys):
    """The whole journey the lock step exists for: placeholder document →
    ``actuator lock`` → ``actuator run-workflow`` admits the completed run
    (indeterminate: admitted, evaluation pending — exit 4)."""
    source = _template_shaped(tmp_path)
    out = tmp_path / "workflow.locked.yaml"

    assert main(["lock", str(source), "--out", str(out)]) == EXIT_OK
    printed = capsys.readouterr().out
    assert f"wrote {out}" in printed
    assert "resolved 4 placeholder pin(s)" in printed
    assert f"actuator run-workflow {out}" in printed

    assert main(["run-workflow", str(out)]) == EXIT_INDETERMINATE
    rendered = capsys.readouterr().out
    assert "workflow lock-fixture: INDETERMINATE" in rendered
    qualification = json.loads((tmp_path / "qualification/qualification.json").read_text())
    assert qualification["status"] == "indeterminate"
    assert qualification["stages"][0]["control"] == "omitted"

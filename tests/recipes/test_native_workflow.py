"""Functional proof for host-native workflow admission and handoff."""

from __future__ import annotations

import argparse
import builtins
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from actuator.actuators.export import inspect_artifact
from actuator.audit.evidence import digest_file


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _pin(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": digest_file(path)}


def _identity(path: Path) -> dict:
    artifact = inspect_artifact(path)
    return {
        "path": artifact.path,
        "format": artifact.format,
        "sha256": artifact.digest,
        "files": list(artifact.files),
    }


def _fixture_run(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-model", type=Path, required=True)
    parser.add_argument("--input-tokenizer", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--artifact-kind", choices=("deployment", "checkpoint"), required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args(arguments)
    input_model = _identity(args.input_model)
    input_tokenizer = _identity(args.input_tokenizer)
    candidate = args.stage_dir / "candidate"
    shutil.copytree(args.input_model, candidate)
    with (candidate / "weights.txt").open("a") as stream:
        stream.write("native update\n")
    evidence = args.stage_dir / "native-run-evidence.json"
    _write(
        evidence,
        {
            "input_model": input_model,
            "input_tokenizer": input_tokenizer,
            "config": _pin(args.config),
        },
    )
    _write(
        args.result,
        {
            "schema": "actuator.native-run/v1",
            "status": "completed",
            "input_model": input_model,
            "input_tokenizer": input_tokenizer,
            "artifact_kind": args.artifact_kind,
            "artifact": _identity(candidate),
            # A host may intentionally retain an external tokenizer. Its exact
            # identity still travels with the output and every later stage.
            "tokenizer": input_tokenizer,
            "evidence": [_pin(evidence)],
            "resources": {"optimizer_steps": 1},
            "reason": None,
        },
    )


def _fixture_evaluate(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--reference-tokenizer", type=Path, required=True)
    parser.add_argument("--candidate-model", type=Path, required=True)
    parser.add_argument("--candidate-tokenizer", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args(arguments)
    reference = _identity(args.reference_model)
    candidate = _identity(args.candidate_model)
    reference_tokenizer = _identity(args.reference_tokenizer)
    candidate_tokenizer = _identity(args.candidate_tokenizer)
    score = (args.candidate_model / "weights.txt").read_text().count("native update")
    evidence = args.result.with_name("native-eval-evidence.json")
    _write(evidence, {"reference": reference, "candidate": candidate, "score": score})
    if os.environ.get("DELETE_RUN_EVIDENCE") == "1":
        args.result.with_name("native-run-evidence.json").unlink()
    context = {
        "runtime": {"name": "fixture-runtime", "version": "1"},
        "hardware": {"device": "cpu"},
        "rendering": {"policy": "fixture-v1"},
    }
    _write(
        args.result,
        {
            "schema": "actuator.native-evaluation/v1",
            "status": "completed",
            "reference": {
                "artifact": reference,
                "tokenizer": reference_tokenizer,
                **context,
                "metrics": {"updates": 0},
            },
            "candidate": {
                "artifact": candidate,
                "tokenizer": candidate_tokenizer,
                **context,
                "metrics": {"updates": score},
            },
            "workload": [_pin(args.workload)],
            "evidence": [_pin(evidence)],
            "reason": None,
        },
    )


def _host_main() -> None:
    action, *arguments = sys.argv[1:]
    if action == "fixture-run":
        _fixture_run(arguments)
    elif action == "fixture-evaluate":
        _fixture_evaluate(arguments)
    else:
        raise ValueError(f"unknown fixture action: {action}")


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    model = tmp_path / "original-model"
    tokenizer = tmp_path / "original-tokenizer"
    model.mkdir()
    tokenizer.mkdir()
    (model / "weights.txt").write_text("original\n")
    (tokenizer / "tokenizer.json").write_text("{}\n")
    config = tmp_path / "native-config.json"
    workload = tmp_path / "workload.json"
    _write(config, {"optimizer_steps": 1})
    _write(workload, {"metric": "updates", "scope": "protocol fixture"})
    return model, tokenizer, config, workload


def _command_stage(
    tmp_path: Path,
    *,
    stage_id: str,
    input_name: str,
    artifact_kind: str = "deployment",
    acceptance: dict | None = None,
) -> dict:
    entrypoint = Path(__file__).resolve()
    # The venv's own interpreter, unresolved: resolving its symlink leaves the venv for the base
    # interpreter, without the venv's packages (the native stage then fails on its imports).
    executable = sys.executable
    config = tmp_path / "native-config.json"
    workload = tmp_path / "workload.json"
    repository = str(Path(__file__).resolve().parents[2])
    pythonpath = os.pathsep.join(
        value for value in (repository, os.environ.get("PYTHONPATH")) if value
    )
    command = {
        "executable": executable,
        "entrypoint": _pin(entrypoint),
        "cwd": str(tmp_path),
        "env": {"PYTHONPATH": pythonpath},
    }
    return {
        "id": stage_id,
        "input": input_name,
        "require": ["runtime", "preservation"],
        "native": {
            "host": "fixture-host",
            "config": [_pin(config)],
            "data": [],
            "run": {
                "command": {
                    **command,
                    "argv": [
                        "fixture-run",
                        "--input-model",
                        "{input_model}",
                        "--input-tokenizer",
                        "{input_tokenizer}",
                        "--config",
                        str(config),
                        "--stage-dir",
                        "{stage_dir}",
                        "--artifact-kind",
                        artifact_kind,
                        "--result",
                        "{result}",
                    ],
                }
            },
            "evaluate": {
                "operation": {
                    "command": {
                        **command,
                        "argv": [
                            "fixture-evaluate",
                            "--reference-model",
                            "{reference_model}",
                            "--reference-tokenizer",
                            "{reference_tokenizer}",
                            "--candidate-model",
                            "{candidate_model}",
                            "--candidate-tokenizer",
                            "{candidate_tokenizer}",
                            "--workload",
                            str(workload),
                            "--result",
                            "{result}",
                        ],
                    }
                },
                "workload": [_pin(workload)],
                "acceptance": acceptance or {"updates": {"change_minimum": 1}},
            },
        },
    }


def _command_workflow(
    tmp_path: Path,
    *,
    first_kind: str = "deployment",
    first_acceptance: dict | None = None,
    second_acceptance: dict | None = None,
) -> Path:
    model, tokenizer, _config, _workload = _inputs(tmp_path)
    source = tmp_path / "workflow.json"
    _write(
        source,
        {
            "version": 1,
            "id": "native-command-fixture",
            "report": str(tmp_path / "result"),
            "reference": {
                "model": {"path": str(model), "sha256": inspect_artifact(model).digest},
                "tokenizer": {
                    "path": str(tokenizer),
                    "sha256": inspect_artifact(tokenizer).digest,
                },
            },
            "budget_seconds": 60.0,
            "stages": [
                _command_stage(
                    tmp_path,
                    stage_id="first",
                    input_name="original",
                    artifact_kind=first_kind,
                    acceptance=first_acceptance,
                ),
                _command_stage(
                    tmp_path,
                    stage_id="second",
                    input_name="previous",
                    acceptance=second_acceptance,
                ),
            ],
        },
    )
    return source


def _completed_workflow(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    model, tokenizer, _config, workload = _inputs(tmp_path)
    candidate = tmp_path / "completed-candidate"
    shutil.copytree(model, candidate)
    with (candidate / "weights.txt").open("a") as stream:
        stream.write("native update\n")
    run_evidence = tmp_path / "completed-run-evidence.json"
    eval_evidence = tmp_path / "completed-eval-evidence.json"
    _write(run_evidence, {"state": "completed"})
    _write(eval_evidence, {"reference": 0, "candidate": 1})
    input_model = _identity(model)
    input_tokenizer = _identity(tokenizer)
    output_model = _identity(candidate)
    run_result = tmp_path / "completed-run-result.json"
    _write(
        run_result,
        {
            "schema": "actuator.native-run/v1",
            "status": "completed",
            "input_model": input_model,
            "input_tokenizer": input_tokenizer,
            "artifact_kind": "deployment",
            "artifact": output_model,
            "tokenizer": input_tokenizer,
            "evidence": [_pin(run_evidence)],
            "resources": {"optimizer_steps": 1},
            "reason": None,
        },
    )
    context = {
        "runtime": {"name": "fixture-runtime"},
        "hardware": {"device": "cpu"},
        "rendering": {"policy": "fixture-v1"},
    }
    eval_result = tmp_path / "completed-eval-result.json"
    _write(
        eval_result,
        {
            "schema": "actuator.native-evaluation/v1",
            "status": "completed",
            "reference": {
                "artifact": input_model,
                "tokenizer": input_tokenizer,
                **context,
                "metrics": {"updates": 0},
            },
            "candidate": {
                "artifact": output_model,
                "tokenizer": input_tokenizer,
                **context,
                "metrics": {"updates": 1},
            },
            "workload": [_pin(workload)],
            "evidence": [_pin(eval_evidence)],
            "reason": None,
        },
    )
    source = tmp_path / "completed-workflow.json"
    _write(
        source,
        {
            "version": 1,
            "id": "completed-native-fixture",
            "report": str(tmp_path / "completed-result"),
            "reference": {
                "model": {"path": str(model), "sha256": inspect_artifact(model).digest},
                "tokenizer": {
                    "path": str(tokenizer),
                    "sha256": inspect_artifact(tokenizer).digest,
                },
            },
            "budget_seconds": 60.0,
            "stages": [
                {
                    "id": "completed",
                    "input": "original",
                    "require": ["runtime", "preservation"],
                    "native": {
                        "host": "existing-host",
                        "run": {"result": _pin(run_result)},
                        "evaluate": {
                            "operation": {"result": _pin(eval_result)},
                            "workload": [_pin(workload)],
                            "acceptance": {"updates": {"change_minimum": 1}},
                        },
                    },
                }
            ],
        },
    )
    return source, {
        "candidate": candidate,
        "run_evidence": run_evidence,
        "run_result": run_result,
        "eval_result": eval_result,
        "tokenizer": tokenizer,
    }


def test_native_commands_handoff_previous_and_keep_original_evaluation(
    tmp_path, monkeypatch
):
    from actuator.recipes.workflow import run_workflow

    source = _command_workflow(tmp_path)
    original_import = builtins.__import__

    def reject_ml(name, *args, **kwargs):
        if name.split(".", 1)[0] in {"datasets", "torch", "transformers", "trl"}:
            raise AssertionError(f"native coordinator imported ML package {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_ml)
    result = run_workflow(source)

    assert result["status"] == "qualified", result
    first, second = result["stages"]
    assert first["kind"] == second["kind"] == "native"
    assert first["control"] == second["control"] == "omitted"
    output = tmp_path / "result"
    first_run = json.loads((output / "stages/first/run-result.json").read_text())
    second_run = json.loads((output / "stages/second/run-result.json").read_text())
    second_eval = json.loads((output / "stages/second/eval-result.json").read_text())
    assert second_run["input_model"] == first_run["artifact"]
    assert second_run["input_tokenizer"] == first_run["tokenizer"]
    assert second_eval["reference"]["artifact"]["sha256"] == result["reference_artifact"]["digest"]
    assert second_eval["candidate"]["artifact"] == second_run["artifact"]
    qualified = json.loads((output / "qualified.json").read_text())
    assert qualified["artifact"] == result["candidate_artifact"]
    assert qualified["tokenizer"] == result["candidate_tokenizer"]
    assert not list(output.rglob("receipt.json"))
    assert not list(output.rglob("audit.jsonl"))


# ---------------------------------------------------------------------------
# `change_vs_input_*`: without a producer — `qualify_native` accepting
# `input_metrics` and the coordinator passing none — every such check would render
# indeterminate forever. The two proofs
# below are real two-stage `run_workflow` runs, because the claim under test is
# a claim about the handoff, not about the qualifier.
#
# The fixture's `updates` metric counts "native update" lines in the artifact, so
# on this workflow: the original model = 0, stage `first` candidate = 1, stage
# `second` candidate = 2. A `change_vs_input` bound of exactly 1 on `second`
# therefore discriminates all three possible wirings — 1 (the prior stage's real
# metric) passes, 2 (the original model's metric, the wrong baseline) fails the
# maximum, and None renders indeterminate.
# ---------------------------------------------------------------------------

_VS_INPUT_ACCEPTANCE = {
    "updates": {
        "change_minimum": 1,
        "change_vs_input_minimum": 1,
        "change_vs_input_maximum": 1,
    }
}


def test_change_vs_input_qualifies_on_the_prior_stages_recorded_metrics(tmp_path):
    from actuator.recipes.workflow import run_workflow

    source = _command_workflow(tmp_path, second_acceptance=_VS_INPUT_ACCEPTANCE)

    result = run_workflow(source)

    assert result["status"] == "qualified", result
    first, second = result["stages"]
    # What the prior stage recorded for the artifact it handed forward...
    assert first["runtime"]["metrics"]["updates"]["candidate"] == 1
    # ...is what the input-relative bounds were measured against.
    checks = {
        check["field"]: check for check in second["runtime"]["checks"]
    }
    assert checks["change_vs_input_minimum"]["value"] == 1
    assert checks["change_vs_input_maximum"]["value"] == 1
    assert checks["change_vs_input_minimum"]["status"] == "qualified"
    assert checks["change_vs_input_maximum"]["status"] == "qualified"
    # The floor anchored on the original model is unchanged and still measured
    # against the original, not the input: a stage-over-stage bound binds BESIDE
    # the floor, never instead.
    assert checks["change_minimum"]["value"] == 2


@pytest.mark.parametrize("changed", ["candidate", "run_evidence"])
def test_changed_native_artifact_or_evidence_cannot_qualify(tmp_path, changed):
    from actuator.recipes.workflow import run_workflow

    source, paths = _completed_workflow(tmp_path)
    target = paths[changed]
    if target.is_dir():
        (target / "weights.txt").write_text("replaced\n")
    else:
        target.write_text("replaced\n")

    result = run_workflow(source)

    assert result["status"] == "failed"
    assert not (tmp_path / "completed-result/qualified.json").exists()


def test_checkpoint_skips_deployment_evaluation_and_next_stage(tmp_path):
    from actuator.recipes.workflow import run_workflow

    source = _command_workflow(tmp_path, first_kind="checkpoint")
    result = run_workflow(source)

    assert result["status"] == "indeterminate", result
    assert result["candidate_artifact"] is None
    assert result["stages"][0]["artifact_kind"] == "checkpoint"
    assert result["stages"][0]["status"] == "indeterminate"
    output = tmp_path / "result"
    assert not (output / "qualified.json").exists()
    assert not (output / "stages/first/eval-result.json").exists()
    assert not (output / "stages/second").exists()


# ---------------------------------------------------------------------------
# Control attachment: a host whose run had an AHC controller attached declares
# it on its own run result (`control`, in actuator.native-run/v1); the
# coordinator VERIFIES the declared hash-chained audit log — its stance toward
# every other host artifact — and records the mode. It constructs no session.
# These are real run-result documents through the real parse, not stubs.
#
# Verifying the chain is not verifying the claim. `read_audit_log`
# recomputes the chain over ARBITRARY JSON objects, so the declared mode is
# cross-checked against the log's own decision records. The logs below are
# therefore written with the contract's OWN writer, record and write-provenance
# types; the field combinations are the ones the host produces: applied writes are
# `(record.mode=active, write.mode=active, suppressed_by=None)`, a deadband hold
# at the active rung is `(active, active, 'deadband')`, and a write a
# withholding rung refused is `(shadow, shadow, 'shadow')` — the rung's own
# cause, from `host._mode_cause`.
# ---------------------------------------------------------------------------

#: The cause the host stamps on a write it did not apply, by the rung that
#: withheld it (`actuator/contract/host.py::_mode_cause`, and `deadband` from
#: `stage_write` for a write the active rung admitted but the band held).
_WITHHELD_CAUSE = {"shadow": "shadow", "guard": "guard_mode", "active": "deadband"}


def _control_audit_log(
    path: Path, *, mode: str = "shadow", applied: bool = False, rows: int = 3
) -> None:
    """Write a real AHC audit log: chained rows of real decision records."""
    from actuator.contract.knobs import WriteProvenance
    from actuator.contract.records import AuditLog, DecisionRecord, JsonlWriter

    log = AuditLog("fixture-run", writer=JsonlWriter(path))
    for step in range(rows):
        write = WriteProvenance(
            knob="anchor.lambda",
            controller="anchor_pi",
            current=0.4,
            requested=0.5,
            slewed=0.5,
            clamped=0.5,
            applied=0.5 if applied else 0.4,
            suppressed_by=None if applied else _WITHHELD_CAUSE[mode],
            phase="ramp",
            mode="active" if (applied or mode == "active") else "shadow",
        )
        log.append(
            DecisionRecord(
                run_id="fixture-run",
                branch_id="main",
                step_decided=step,
                controller_id="anchor_pi",
                controller_version="1.0",
                mode=mode,
                writes=(write,),
                cause="fixture: drift above setpoint",
            )
        )
    log.close()


def _declare_control(
    source: Path,
    run_result: Path,
    *,
    mode: str,
    audit_log: Path,
    controller_state: Path | None = None,
    audit_log_sha256: str | None = None,
) -> None:
    """Write the host's control declaration into its run result and re-pin it."""
    declared = json.loads(run_result.read_text())
    declared["control"] = {
        "mode": mode,
        "audit_log": {
            "path": str(audit_log),
            "sha256": audit_log_sha256 or digest_file(audit_log),
        },
    }
    if controller_state is not None:
        declared["control"]["controller_state"] = _pin(controller_state)
    _write(run_result, declared)
    document = json.loads(source.read_text())
    document["stages"][0]["native"]["run"]["result"] = _pin(run_result)
    _write(source, document)


@pytest.mark.parametrize("declared", ["shadow", "guard"])
def test_a_withholding_mode_declared_over_applied_writes_is_refused(
    tmp_path, declared
):
    """The dangerous inverse of an overstated claim: a host that applied active writes
    declaring `shadow` understates its own intervention, and `guard` — "verbs
    live, writes shadowed" — understates it identically. ``examples/contract_run.py``
    is the reachable case: its PI, declared `shadow`, is promoted mid-run and
    applies writes."""
    from actuator.recipes.workflow import run_workflow

    source, paths = _completed_workflow(tmp_path)
    audit_log = tmp_path / "host-audit.jsonl"
    _control_audit_log(audit_log, mode="active", applied=True)
    _declare_control(
        source, paths["run_result"], mode=declared, audit_log=audit_log
    )

    result = run_workflow(source)

    assert result["status"] == "failed", result
    assert "understates the intervention" in result["reason"]
    assert "anchor_pi->anchor.lambda" in result["reason"]
    assert not (tmp_path / "completed-result/qualified.json").exists()


if __name__ == "__main__":
    _host_main()

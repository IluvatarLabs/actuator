"""Pin a completed native run into an Actuator workflow without rerunning it.

The host keeps ownership of training, checkpoints, exports, and evaluation. This
module only inspects operator-supplied local paths and writes the existing strict
native result and workflow documents. The generated workflow has no evaluator,
so running it admits the evidence with an indeterminate qualification outcome.

This is the packaged form of ``examples/import_native_run.py``: the
CLI's ``import-native-run`` and the example are both thin
callers, so an installed wheel needs no copied helper. Operator errors raise
:class:`ActuatorRefusal` and keep the flag spelling (``--artifact``, ``--output``)
because every caller exposes exactly those flags.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from pydantic import ValidationError

from actuator.actuators.export import ExportArtifact, ExportRefused, inspect_artifact
from actuator.audit.evidence import digest_bytes, digest_file
from actuator.errors import ActuatorRefusal
from actuator.recipes.native import (
    ArtifactDescriptor,
    NativeOperation,
    NativeRunResult,
    NativeStage,
    PinnedPath,
)
from actuator.recipes.workflow import (
    OriginalReference,
    WorkflowSpec,
    WorkflowStage,
)

__all__ = [
    "ARTIFACT_KINDS",
    "INTAKE_VERIFICATION_BUDGET_SECONDS",
    "import_native_run",
]

# Imported evidence may include large artifact trees on slower storage. This is
# only a wall-clock ceiling for Actuator's later identity verification; the
# generated workflow starts no trainer, evaluator, serving process, or remote job.
INTAKE_VERIFICATION_BUDGET_SECONDS = 86_400.0

ARTIFACT_KINDS: tuple[str, ...] = ("deployment", "checkpoint")


def _document(value) -> str:
    return (
        json.dumps(
            value.model_dump(mode="json", by_alias=True, exclude_none=True),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def _descriptor(artifact: ExportArtifact) -> ArtifactDescriptor:
    return ArtifactDescriptor(
        path=artifact.path,
        format=artifact.format,
        sha256=artifact.digest,
        files=artifact.files,
    )


def _inspect(
    value: str | Path,
    *,
    option: str,
    cache: dict[Path, ArtifactDescriptor],
) -> ArtifactDescriptor:
    path = Path(value).expanduser().resolve()
    if path not in cache:
        try:
            cache[path] = _descriptor(inspect_artifact(path))
        except (ExportRefused, OSError, ValueError) as exc:
            raise ActuatorRefusal(
                f"{option} path does not identify a non-empty file or directory: "
                f"{path}: {exc}"
            ) from exc
    return cache[path]


def _pin_files(
    values: Iterable[str | Path],
    *,
    option: str,
    cache: dict[Path, str],
) -> tuple[PinnedPath, ...]:
    pins = []
    for value in values:
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise ActuatorRefusal(
                f"{option} path does not exist or is not a file: {path}"
            )
        if path not in cache:
            cache[path] = digest_file(path)
        pins.append(PinnedPath(path=str(path), sha256=cache[path]))
    return tuple(pins)


def _build(
    *,
    host: str,
    input_model: str | Path,
    input_tokenizer: str | Path,
    artifact: str | Path,
    artifact_kind: str,
    tokenizer: str | Path,
    config: Iterable[str | Path],
    data: Iterable[str | Path],
    evidence: Iterable[str | Path],
    output: str | Path,
    reason: str,
    budget_seconds: float,
    resources: Mapping[str, int | float | None] | None = None,
) -> tuple[Path, str, str]:
    host = host.strip()
    reason = reason.strip()
    if not host:
        raise ActuatorRefusal("--host must contain a non-whitespace value")
    if not reason:
        raise ActuatorRefusal("--reason must contain a non-whitespace value")
    if artifact_kind not in ARTIFACT_KINDS:
        raise ActuatorRefusal(
            f"--artifact-kind must be one of {', '.join(ARTIFACT_KINDS)}: "
            f"got {artifact_kind!r}"
        )
    evidence = tuple(evidence)
    if not evidence:
        raise ActuatorRefusal("--evidence requires at least one pinned file")
    try:
        budget = float(budget_seconds)
    except (TypeError, ValueError) as exc:
        raise ActuatorRefusal(f"--budget-seconds must be a number: {exc}") from exc
    if not budget > 0:
        raise ActuatorRefusal("--budget-seconds must be a positive number")

    resolved_output = Path(output).expanduser().resolve()
    if resolved_output.exists() or resolved_output.is_symlink():
        raise ActuatorRefusal(f"--output must name a new directory: {resolved_output}")

    artifact_cache: dict[Path, ArtifactDescriptor] = {}
    input_model_descriptor = _inspect(
        input_model, option="--input-model", cache=artifact_cache
    )
    input_tokenizer_descriptor = _inspect(
        input_tokenizer, option="--input-tokenizer", cache=artifact_cache
    )
    artifact_descriptor = _inspect(artifact, option="--artifact", cache=artifact_cache)
    tokenizer_descriptor = _inspect(tokenizer, option="--tokenizer", cache=artifact_cache)
    artifact_path = Path(artifact_descriptor.path)
    input_model_path = Path(input_model_descriptor.path)
    if (
        artifact_path == input_model_path
        or artifact_path in input_model_path.parents
        or input_model_path in artifact_path.parents
    ):
        raise ActuatorRefusal("--artifact cannot overlap --input-model")
    for label, descriptor in (
        ("--input-model", input_model_descriptor),
        ("--input-tokenizer", input_tokenizer_descriptor),
        ("--artifact", artifact_descriptor),
        ("--tokenizer", tokenizer_descriptor),
    ):
        source = Path(descriptor.path)
        if source.is_dir() and (resolved_output == source or source in resolved_output.parents):
            raise ActuatorRefusal(
                f"--output cannot be inside the {label} artifact: {source}"
            )

    file_cache: dict[Path, str] = {}
    config_pins = _pin_files(config, option="--config", cache=file_cache)
    data_pins = _pin_files(data, option="--data", cache=file_cache)
    evidence_pins = _pin_files(evidence, option="--evidence", cache=file_cache)

    # The models enforce contracts the guards above cannot cheaply restate
    # (e.g. allow_inf_nan=False rejects --budget-seconds inf). Their
    # ValidationError is an operator finding, so it must render as a refusal.
    try:
        return _documents(
            host=host,
            reason=reason,
            artifact_kind=artifact_kind,
            budget=budget,
            resolved_output=resolved_output,
            input_model=input_model_descriptor,
            input_tokenizer=input_tokenizer_descriptor,
            artifact=artifact_descriptor,
            tokenizer=tokenizer_descriptor,
            config=config_pins,
            data=data_pins,
            evidence=evidence_pins,
            resources=dict(resources or {}),
        )
    except ValidationError as exc:
        raise ActuatorRefusal(str(exc)) from exc


def _documents(
    *,
    host: str,
    reason: str,
    artifact_kind: str,
    budget: float,
    resolved_output: Path,
    input_model: ArtifactDescriptor,
    input_tokenizer: ArtifactDescriptor,
    artifact: ArtifactDescriptor,
    tokenizer: ArtifactDescriptor,
    config: tuple[PinnedPath, ...],
    data: tuple[PinnedPath, ...],
    evidence: tuple[PinnedPath, ...],
    resources: dict[str, int | float | None],
) -> tuple[Path, str, str]:
    run = NativeRunResult(
        schema="actuator.native-run/v1",
        status="completed",
        input_model=input_model,
        input_tokenizer=input_tokenizer,
        artifact_kind=artifact_kind,
        artifact=artifact,
        tokenizer=tokenizer,
        evidence=evidence,
        # The GENERIC helper always passes {} (parsing arbitrary host reports
        # would make a byte-identity helper an implicit report parser — see
        # docs/native-workflows.md). A project wrapper that binds NAMED fields
        # from a format it declares passes them here.
        resources=resources,
        reason=reason,
    )
    run_text = _document(run)
    workflow = WorkflowSpec(
        version=1,
        id="imported-native-run",
        report="qualification",
        reference=OriginalReference(
            model=PinnedPath(path=input_model.path, sha256=input_model.sha256),
            tokenizer=PinnedPath(
                path=input_tokenizer.path, sha256=input_tokenizer.sha256
            ),
        ),
        data=(),
        budget_seconds=budget,
        stages=(
            WorkflowStage(
                id="imported-native-run",
                input="original",
                require=("runtime",),
                native=NativeStage(
                    host=host,
                    run=NativeOperation(
                        result=PinnedPath(
                            path="run-result.json",
                            sha256=digest_bytes(run_text.encode()),
                        )
                    ),
                    config=config,
                    data=data,
                ),
            ),
        ),
    )
    return resolved_output, run_text, _document(workflow)


def import_native_run(
    *,
    host: str,
    input_model: str | Path,
    input_tokenizer: str | Path,
    artifact: str | Path,
    artifact_kind: str,
    tokenizer: str | Path,
    config: Iterable[str | Path] = (),
    data: Iterable[str | Path] = (),
    evidence: Iterable[str | Path],
    output: str | Path,
    reason: str,
    budget_seconds: float = INTAKE_VERIFICATION_BUDGET_SECONDS,
    resources: Mapping[str, int | float | None] | None = None,
) -> dict[str, str]:
    """Pin a completed native run and write its admission workflow atomically.

    Returns the written document paths, ``{"run_result": …, "workflow": …}``.
    The output directory appears only complete: documents are staged in a
    sibling temporary directory and renamed into place, so an interrupted
    import leaves no half-written intake to be mistaken for a finished one.
    """
    resolved_output, run_text, workflow_text = _build(
        host=host,
        input_model=input_model,
        input_tokenizer=input_tokenizer,
        artifact=artifact,
        artifact_kind=artifact_kind,
        tokenizer=tokenizer,
        config=config,
        data=data,
        evidence=evidence,
        output=output,
        reason=reason,
        budget_seconds=budget_seconds,
        resources=resources,
    )
    try:
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".actuator-native-import-", dir=resolved_output.parent
        ) as temporary:
            staged = Path(temporary) / resolved_output.name
            staged.mkdir()
            (staged / "run-result.json").write_text(run_text)
            (staged / "workflow.json").write_text(workflow_text)
            if resolved_output.exists() or resolved_output.is_symlink():
                raise ActuatorRefusal(
                    f"--output appeared during import: {resolved_output}"
                )
            staged.rename(resolved_output)
    except OSError as exc:
        raise ActuatorRefusal(f"could not write the intake: {exc}") from exc
    return {
        "run_result": str(resolved_output / "run-result.json"),
        "workflow": str(resolved_output / "workflow.json"),
    }

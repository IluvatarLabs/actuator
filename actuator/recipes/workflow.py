"""Sequential recipe or host-native stages with original-reference evaluation.

The existing CLI owns recipe training. Native hosts own their commands, trainers,
optimizers, checkpoints, serving, and evaluators. This coordinator verifies the
declared bytes and applies frozen acceptance without manufacturing AHC records.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, replace
from pathlib import Path
from typing import IO, Any, Literal

import tomllib
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from actuator.actuators.export import ExportRefused, inspect_artifact
from actuator.audit.evidence import (
    Artifact,
    EvidenceBundle,
    digest_file,
    digest_problems,
    write_with_digest,
)
from actuator.audit.provenance import config_digest
from actuator.audit.receipt import read_receipt, verify_receipt
from actuator.contract.records import DecisionRecord, read_audit_log
from actuator.errors import ActuatorRefusal
from actuator.eval.runtime import RuntimeAcceptance, RuntimeProfile, qualify_runtime
from actuator.eval.spec import is_pack
from actuator.probes import load_pack
from actuator.recipes.flows import validate_document
from actuator.recipes.native import (
    NativeEvaluationResult,
    NativeOperation,
    NativeRunResult,
    NativeStage,
    PinnedPath,
    qualify_native,
    read_native_evaluation,
    read_native_run,
    resolve_path,
    verify_artifact,
    verify_pin,
)
from actuator.recipes.schema import load_recipe, parse_recipe

STOP_GRACE_SECONDS = 10.0
"""A process the workflow started, stopped (:func:`_run_stage_process`): SIGTERM to its process
group, this long to exit, then SIGKILL to the group (the search driver's stop,
``search/driver.py``)."""


class _Document(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class OriginalReference(_Document):
    model: PinnedPath
    tokenizer: PinnedPath


class WorkflowStage(_Document):
    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")
    recipe: PinnedPath | None = None
    native: NativeStage | None = None
    input: Literal["original", "previous"]
    require: tuple[Literal["preservation", "certified", "runtime"], ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_kind(self):
        if (self.recipe is None) == (self.native is None):
            raise ValueError("workflow stage requires exactly one of recipe or native")
        if self.native is not None:
            if "certified" in self.require:
                raise ValueError("native stages cannot claim certified AHC evidence")
            if "runtime" not in self.require:
                raise ValueError("native stages require host runtime evaluation")
            if self.native.evaluate is not None and "preservation" in self.require:
                rules = self.native.evaluate.acceptance.values()
                if not any(
                    rule.change_minimum is not None or rule.change_maximum is not None
                    for rule in rules
                ):
                    raise ValueError(
                        "native preservation requires an original-reference change bound"
                    )
        return self


class WorkflowSpec(_Document):
    version: Literal[1]
    id: str = Field(min_length=1)
    report: str = Field(min_length=1)
    reference: OriginalReference
    data: tuple[PinnedPath, ...] = ()
    runtime: RuntimeProfile | None = None
    acceptance: RuntimeAcceptance | None = None
    budget_seconds: float = Field(gt=0, strict=True)
    stages: tuple[WorkflowStage, ...] = Field(min_length=1)

    @field_validator("runtime", "acceptance", mode="before")
    @classmethod
    def _native_contracts(cls, value, info):
        if value is None:
            return None
        contract = RuntimeProfile if info.field_name == "runtime" else RuntimeAcceptance
        try:
            built = value if isinstance(value, contract) else contract(**value)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc
        if contract is RuntimeProfile and built.batch_only:
            raise ValueError(
                "runtime: is the profile the workflow's own evaluation runs on, so it names "
                "engine_version, device, dtype and max_new_tokens; batch_size alone belongs in a "
                "stage recipe's evaluation:, where it sets that stage's measurement batch"
            )
        return built

    @model_validator(mode="after")
    def _sequence(self):
        if len({s.id for s in self.stages}) != len(self.stages):
            raise ValueError("stage ids must be unique")
        if self.stages[0].input != "original":
            raise ValueError("the first stage must use the original reference")
        has_recipe = any(stage.recipe is not None for stage in self.stages)
        if has_recipe and (self.runtime is None or self.acceptance is None):
            raise ValueError("recipe stages require workflow runtime and acceptance")
        if not has_recipe and (self.runtime is not None or self.acceptance is not None):
            raise ValueError("native-only workflows use the native evaluator acceptance")
        if has_recipe and not self.data:
            raise ValueError("recipe stages require pinned workflow data")
        if has_recipe and not self.acceptance.maximum_regressions:
            raise ValueError("workflow acceptance must name preserved probes and tolerances")
        return self


def _write(path: Path, document: dict) -> None:
    """Write a JSON document staged and renamed into place, so a concurrent reader
    (``actuator serve``'s ``documents``) finds no file or the whole one."""
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    os.replace(staged, path)


def _stage_status(receipt: dict, required: tuple[str, ...]) -> str:
    contract = receipt["contract"]
    if contract is None:  # control omitted: the trainer's own read-back
        training = receipt.get("training") or {}
        completed = training.get("steps") is not None and training["steps"] == training.get("max_steps")
    else:
        completed = contract["status"] == "completed" and contract["steps"] == contract["budget"]
    if not completed:
        return "failed"
    if receipt["ship_gate"]["blocks_export"]:
        return "not_qualified"
    if not receipt["export"]["performed"]:
        return "failed"
    states = []
    if "preservation" in required:
        met = [p["met"] for p in receipt["preserved"]]
        states.append("not_qualified" if False in met else
                      "indeterminate" if not met or None in met else "qualified")
    if "certified" in required:
        states.append("qualified" if receipt["ship_gate"]["certified"] else "indeterminate")
    return _worst(states)


def _worst(states) -> str:
    return next((s for s in ("failed", "not_qualified", "indeterminate") if s in states), "qualified")


def _same_artifact(left, right) -> bool:
    return (
        left.path == right.path
        and left.format == right.format
        and left.digest == right.digest
        and left.files == right.files
    )


def _paths_overlap(left: str | Path, right: str | Path) -> bool:
    a, b = Path(left).resolve(), Path(right).resolve()
    return a == b or a in b.parents or b in a.parents


def _descriptor_matches(descriptor, artifact, *, base: Path) -> bool:
    return (
        str(resolve_path(descriptor.path, base=base)) == artifact.path
        and descriptor.format == artifact.format
        and descriptor.sha256 == artifact.digest
        and descriptor.files == artifact.files
    )


def _decision_records(rows: Sequence[Mapping[str, Any]]) -> list[DecisionRecord]:
    """The rows the contract's own vocabulary reads as AHC decision records.

    ``read_audit_log`` recomputes the hash chain over *arbitrary* JSON objects,
    so chain integrity alone says nothing about control: a host
    could pin a perfectly chained file of notes and have the coordinator record
    ``control active``. The recognizer is therefore the contract's own parser —
    :meth:`DecisionRecord.from_dict` — rather than a hand-rolled key list, so
    the shape this coordinator accepts is by construction the shape the AHC
    writes.
    """
    records: list[DecisionRecord] = []
    for row in rows:
        if row.get("type") != "decision":
            continue
        try:
            records.append(DecisionRecord.from_dict(row))
        except (KeyError, TypeError, ValueError):
            continue
    return records


def _applied_writes(records: Sequence[DecisionRecord]) -> list[tuple[str, str]]:
    """The writes that reached the plant, by the contract's own distinction.

    ``KnobRegistry.stage`` (``actuator/contract/knobs.py``) routes a staged
    write to the apply barrier iff ``mode == "active" and suppressed_by is
    None``; every other write is shadowed, and the host stamps the withholding
    cause onto it (``actuator/contract/host.py``: ``_mode_cause`` for a rung,
    ``deadband``/``cooldown``/``patience``/``not_owner`` for the rest). That one
    predicate is the applied-versus-shadowed distinction the record vocabulary
    carries, and this reads it rather than restating it.
    """
    return [
        (record.controller_id, write.knob)
        for record in records
        for write in record.writes
        if write.mode == "active" and write.suppressed_by is None
    ]


def _verify_control_mode(
    stage_id: str, declared: str, rows: Sequence[Mapping[str, Any]]
) -> None:
    """Cross-check a declared control mode against the log's own decisions.

    A *declared* capability claim would otherwise be recorded in the same shape
    as the qualification's verified facts and printed with no qualifier. The
    claim is checked here against the record vocabulary, so what the document
    prints is what the log supports:

    * **every mode needs at least one recognizable decision record.** A control
      claim needs decision records; a hash-chained file of arbitrary objects
      attests to its own integrity and to nothing about control.
    * **``active`` needs at least one applied write.** Write authority is live
      only at that rung (``ControllerBinding.writes_live``), so a log with no
      applied write cannot support the strongest declaration on the ladder.
    * **``shadow`` and ``guard`` refuse over ANY applied write.** Both rungs
      withhold writes by construction (``guard`` is "verbs live, writes shadowed"
      in ``actuator.contract.host``'s ``_effect_allowed``), so an applied write means some
      controller stood at ACTIVE and the declaration *understates* the
      intervention, the dangerous inverse. ``examples/contract_run.py`` is
      exactly this case: its PI, declared ``shadow``, is promoted mid-run and
      applies writes.

    ``guard`` carries no obligation beyond decisions being present. Its own
    actuation channel is verbs, and the vocabulary records every emitted verb in
    ``DecisionRecord.verbs`` with no per-verb live/shadow flag (``suppressed_by``
    is record-wide and is set only when *no* verb went live), so a guard-specific
    verb rule would be reading a distinction the record does not carry.
    """
    records = _decision_records(rows)
    if not records:
        raise RuntimeError(
            f"stage {stage_id} declares control mode {declared!r}, but its pinned "
            f"audit log holds no decision record this contract can read "
            f"({len(rows)} row(s) read): a control claim needs decision records. "
            f"The log must carry AHC decision rows (type 'decision' with "
            f"'run_id', 'branch_id', 'step_decided' and the 'controller'/"
            f"'decision' blocks — actuator.contract.records.DecisionRecord); a "
            f"hash-chained file of arbitrary JSON objects verifies its own "
            f"integrity and states nothing about control."
        )
    applied = _applied_writes(records)
    if declared == "active" and not applied:
        raise RuntimeError(
            f"stage {stage_id} declares control mode 'active', but none of the "
            f"{len(records)} decision record(s) in its audit log carries an "
            f"applied write (a write is applied when its 'mode' is 'active' and "
            f"its 'suppressed_by' is null — the contract's own applied-versus-"
            f"shadowed distinction). Write authority is live only at the active "
            f"rung, so this log cannot support an active claim: declare the mode "
            f"the run actually reached, or pin the log that holds its writes."
        )
    if declared != "active" and applied:
        knobs = ", ".join(
            sorted({f"{controller}->{knob}" for controller, knob in applied})
        )
        raise RuntimeError(
            f"stage {stage_id} declares control mode {declared!r}, but its audit "
            f"log holds {len(applied)} applied write(s) ({knobs}). Both 'shadow' "
            f"and 'guard' withhold writes by construction, so an applied write "
            f"means a controller stood at 'active' and the declaration "
            f"understates the intervention. Declare 'active', or pin the log of "
            f"the run that actually withheld its writes."
        )


def _run_stage_process(
    command: Sequence[str],
    *,
    log: IO[str],
    timeout: float,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Run one process the workflow starts, a recipe stage's ``actuator run`` or a native
    stage's command, and return its exit code. It runs in a process group of its own; on the
    budget (``timeout``) or any interruption (a ``BaseException``: Ctrl-C, or the cancel's
    SIGTERM that ``launch.stops_on_sigterm`` raises), the group is sent SIGTERM, given
    :data:`STOP_GRACE_SECONDS`, then sent SIGKILL. The budget then raises
    ``subprocess.TimeoutExpired``, as ``subprocess.run(timeout=)`` does.

    The group, not the first process alone: ``actuator run`` trains in a child process (the
    training stage), and a native command may be a launcher whose workers stop only on its
    SIGTERM (torch elastic's agent starts each worker in a session of its own). A SIGKILL to the
    first process alone, ``subprocess.run``'s answer to a timeout or an exception, leaves them
    running. An ``actuator run`` on several GPUs starts its launcher in a session of its own and
    stops it itself on the SIGTERM (``cli/launch.py`` ``_call``), so that launcher can outlive
    this group by up to 30 s while it stops its workers. This is the search driver's rule for its trials (``search/driver.py`` ``_cli_runner``)
    and the Job API's for its jobs (``server/jobs.py`` ``_stop``)."""
    process = subprocess.Popen(
        list(command), cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        return process.wait(timeout=timeout)
    finally:
        if process.poll() is None:  # out of the workflow's budget, or interrupted
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=STOP_GRACE_SECONDS)
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run_workflow(source: str | Path, *, report: str | Path | None = None) -> dict:
    """Run an explicitly bound workflow once in a new output directory.

    Fresh runs are repeatable; resuming unfinished training is host-owned.
    The coordinator deliberately provides no implicit retry or resume command.
    ``report``, when given, is that directory instead of the spec's ``report:``
    (``actuator serve`` chooses every job's report directory); the recorded
    qualification says where it was written either way.
    """
    started = time.monotonic()
    source = Path(source).resolve()
    base = source.parent

    def path(value: str) -> Path:
        return (base / value).resolve()

    def verify(pin: PinnedPath, *, directory=False):
        target = path(pin.path)
        if not target.exists():
            # Without this, a typo'd pin surfaces as the exporter's "the
            # converter produced no artifact at …" — blaming a component the
            # operator never invoked. This is the first error a template user
            # can hit, so it names the actual condition.
            raise ActuatorRefusal(f"workflow input does not exist: {target}")
        artifact = inspect_artifact(target) if directory else None
        actual = artifact.digest if artifact is not None else digest_file(target)
        if actual != pin.sha256:
            raise ActuatorRefusal(f"input identity changed: {target}")
        return artifact if artifact is not None else target

    def native_pins(stage: NativeStage) -> tuple[PinnedPath, ...]:
        pins = [*stage.config, *stage.data]
        operations = [stage.run]
        if stage.evaluate is not None:
            pins.extend(stage.evaluate.workload)
            operations.append(stage.evaluate.operation)
        for operation in operations:
            if operation.result is not None:
                pins.append(operation.result)
            else:
                assert operation.command is not None
                pins.append(operation.command.entrypoint)
        return tuple(pins)

    def preflight_operation(
        operation: NativeOperation, *, required: tuple[str, ...]
    ) -> None:
        if operation.result is not None:
            verify(operation.result)
            return
        command = operation.command
        assert command is not None
        executable = Path(command.executable).expanduser()
        if not executable.is_absolute() or not executable.exists():
            raise ActuatorRefusal(
                "native command executable must be an existing absolute path"
            )
        cwd = path(command.cwd)
        if not cwd.is_dir():
            raise ActuatorRefusal(f"native command cwd is not a directory: {cwd}")
        verify(command.entrypoint)
        absent = [name for name in required if "{" + name + "}" not in command.argv]
        if absent:
            raise ActuatorRefusal(
                "native command argv is missing exact placeholders: " + ", ".join(absent)
            )

    try:
        spec = WorkflowSpec.model_validate(yaml.safe_load(source.read_text()))
        intake = spec.stages[0].native if len(spec.stages) == 1 else None
        completed_intake = (
            intake is not None
            and intake.run.result is not None
            and intake.evaluate is None
        )
        model = verify(spec.reference.model, directory=True)
        tokenizer = (
            model
            if spec.reference.tokenizer == spec.reference.model
            else verify(spec.reference.tokenizer, directory=True)
        )
        data = {verify(pin) for pin in spec.data}
        names = (
            dict.fromkeys(
                (*spec.acceptance.minimum_scores, *spec.acceptance.maximum_regressions)
            )
            if spec.acceptance is not None
            else {}
        )
        # The workflow measures its acceptance's probe packs again on each stage's export; a
        # stage's heldout or lm-eval:<task> gate is judged by the stage's own receipt
        # (`require: [preservation]`), never measured here.
        foreign = [name for name in names if not is_pack(name)]
        if foreign:
            raise ActuatorRefusal(
                f"workflow acceptance names {', '.join(foreign)}, which the workflow does not "
                f"measure again: its acceptance holds probe packs, and a stage's heldout or "
                f"lm-eval:<task> gate is judged by that stage's own receipt (require: "
                f"[preservation]). Take {', '.join(foreign)} out of acceptance"
            )
        packs = {name: load_pack(name) for name in names}
        recipes: dict[str, dict] = {}
        declared_inputs = [Path(model.path), Path(tokenizer.path), *data]
        for stage in spec.stages:
            if stage.native is not None:
                native = stage.native
                for pin in native_pins(native):
                    declared_inputs.append(verify(pin))
                preflight_operation(
                    native.run, required=("input_model", "input_tokenizer", "result")
                )
                if native.run.result is not None:
                    result_path = path(native.run.result.path)
                    supplied = read_native_run(result_path)
                    declared_inputs.extend(
                        resolve_path(item.path, base=result_path.parent)
                        for item in (
                            supplied.input_model, supplied.input_tokenizer,
                            supplied.artifact, supplied.tokenizer,
                        )
                        if item is not None
                    )
                if native.evaluate is not None:
                    preflight_operation(
                        native.evaluate.operation,
                        required=(
                            "reference_model",
                            "reference_tokenizer",
                            "candidate_model",
                            "candidate_tokenizer",
                            "result",
                        ),
                    )
                    if native.evaluate.operation.result is not None:
                        result_path = path(native.evaluate.operation.result.path)
                        supplied_eval = read_native_evaluation(result_path)
                        declared_inputs.extend(
                            resolve_path(item.path, base=result_path.parent)
                            for arm in (supplied_eval.reference, supplied_eval.candidate)
                            for item in (arm.artifact, arm.tokenizer)
                        )
                continue
            assert stage.recipe is not None
            recipe = load_recipe(verify(stage.recipe))
            # When recipe stages widen beyond
            # local TRL SFT, delete this kind/backend whitelist and
            # delegate capability refusal to validate_document — the recipe
            # compiler already owns it — keeping only the
            # workflow-specific constraints below (device/dtype match, pinned
            # dataset, probe coverage). Never grow a second whitelist here.
            if recipe.transform.kind != "sft" or recipe.transform.backend != "trl":
                raise ActuatorRefusal(
                    f"stage {stage.id} declares a {recipe.transform.kind}/"
                    f"{recipe.transform.backend} recipe; a workflow runs a recipe stage only as "
                    "local TRL SFT (transform.kind: sft, transform.backend: trl). Run other "
                    "recipe kinds directly with "
                    "`actuator run`, or wrap the trainer as a native stage "
                    "(`actuator workflow-template native-command`)."
                )
            # A declared lane (training.device/dtype, sft: also accepted) must equal the
            # workflow's runtime device and dtype, so the stage trains where the workflow
            # evaluates; an undeclared one, every recipe
            # `actuator train` writes off Apple Silicon's MPS lane (CUDA, the CPU, the mlx
            # engine), trains by the appliance's own rule, as `actuator run` trains it.
            lane = recipe.trainer_settings
            assert spec.runtime is not None and spec.acceptance is not None
            declared = (lane.device, lane.dtype)
            if lane.device is not None and declared != (spec.runtime.device, spec.runtime.dtype):
                raise ActuatorRefusal(
                    "a recipe stage that declares training.device trains on the workflow's "
                    "runtime device and dtype: its training.device and training.dtype must equal "
                    "runtime.device and runtime.dtype"
                )
            if Path(recipe.transform.dataset).resolve() not in data:
                raise ActuatorRefusal("every stage dataset must be a pinned local data input")
            # Preserve the recipe's declared probe packs; require cumulative bounds for each, so
            # a stage cannot introduce an untracked preservation claim. Its heldout and
            # lm-eval:<task> gates are its own receipt's (above).
            stage_packs = {e.probe for e in recipe.preserve if is_pack(e.probe)}
            if not stage_packs <= set(spec.acceptance.maximum_regressions):
                raise ActuatorRefusal("workflow acceptance must cover every stage preservation probe")
            # The stage measures with the workflow's profile; `evaluation:` with batch_size,
            # samples or vllm alone (eval/runtime.py's batch-only profile, each a knob of how one
            # measurement is taken) is that profile with the stage's knobs, unless the workflow
            # names others.
            evaluation = spec.runtime
            staged = recipe.evaluation
            unset = {"batch_size": None, "samples": 1, "vllm": False}
            knobs = (
                {key: getattr(staged, key) for key in unset if getattr(staged, key) != unset[key]}
                if staged is not None and staged.batch_only
                else None
            )
            if knobs is not None and all(
                getattr(spec.runtime, key) in (unset[key], value) for key, value in knobs.items()
            ):
                evaluation = replace(spec.runtime, **knobs)
            elif staged is not None and staged != spec.runtime:
                raise ActuatorRefusal("stage evaluation conflicts with the workflow runtime profile")
            recipe_path = path(stage.recipe.path)
            material = (tomllib.loads(recipe_path.read_text()) if recipe_path.suffix == ".toml"
                        else yaml.safe_load(recipe_path.read_text()))
            material["run"] = recipe.run.model_dump(mode="json")
            material.update(model=model.path, tokenizer=tokenizer.path, evaluation=asdict(evaluation))
            material["transform"]["dataset"] = str(Path(recipe.transform.dataset).resolve())
            parsed = parse_recipe(material)
            # An earlier stage may yet write its checkpoint: the stage's own run checks it.
            if parsed.training is not None:
                fresh = parsed.training.model_copy(update={"resume_from_checkpoint": None})
                parsed = parsed.model_copy(update={"training": fresh})
            _compiled, preflight = validate_document(parsed)
            if not preflight.ok:
                raise ActuatorRefusal(f"stage {stage.id} preflight refused: {preflight}")
            recipes[stage.id] = material
            declared_inputs.append(recipe_path)
        if spec.runtime is not None and set(spec.runtime.grammar_schemas) - set(packs):
            raise ActuatorRefusal("runtime grammar names an undeclared workload")
        output = Path(report).resolve() if report is not None else path(spec.report)
        if output.exists():
            raise ActuatorRefusal(f"workflow output already exists: {output}")
        if any(target.is_dir() and _paths_overlap(target, output) for target in declared_inputs):
            raise ActuatorRefusal("workflow output cannot overlap a pinned input artifact")
    except (ValidationError, OSError, ValueError, TypeError, yaml.YAMLError, ExportRefused) as exc:
        raise ActuatorRefusal(str(exc)) from exc

    def remaining():
        seconds = spec.budget_seconds - (time.monotonic() - started)
        if seconds <= 0:
            raise TimeoutError("workflow wall-clock budget exhausted")
        return seconds

    output.mkdir(parents=True, exist_ok=False)
    (output / "runtime").mkdir()
    (output / "recipes").mkdir()
    (output / "stages").mkdir()
    manifest = {"schema": "actuator.workflow.v1", "spec": spec.model_dump(mode="json"),
                "source": str(source), "source_sha256": digest_file(source),
                "spec_digest": config_digest(spec.model_dump(mode="json")),
                "reference": model.as_dict(), "tokenizer": tokenizer.as_dict(),
                "packs": {name: pack.as_dict() for name, pack in packs.items()}}
    _write(output / "workflow.json", manifest)
    result = {"schema": "actuator.workflow-qualification.v1", "id": spec.id,
              "status": "failed", "stages": [], "spec_digest": manifest["spec_digest"],
              # Where this run writes its record. One key on the existing result
              # object, not a parallel summary document: the CLI cannot answer
              # "where is my report" without it.
              "report": str(output),
              "reference_artifact": model.as_dict(), "candidate_artifact": None}
    evidence = [output / "workflow.json"]
    try:
        reference = None
        evaluate_transformers = None
        if recipes:
            from actuator.adapters.inference.transformers import evaluate_transformers

            assert spec.runtime is not None
            reference = evaluate_transformers(
                model, tokenizer, packs, spec.runtime, timeout=remaining()
            )
            _write(output / "runtime/reference.json", reference)
            evidence.append(output / "runtime/reference.json")
            if reference["status"] != "completed":
                raise RuntimeError(f"reference runtime failed: {reference['failures']}")
        previous = model
        previous_tokenizer = tokenizer
        # The metrics the previous stage's evaluator recorded for the artifact it
        # handed forward. They travel with `previous`
        # because they describe exactly those bytes: a `change_vs_input_*` bound
        # is a claim about this stage's input, and the only honest source for it
        # is the evaluation of the artifact that became that input.
        previous_metrics: dict[str, float | int | None] | None = None
        for index, stage in enumerate(spec.stages):
            input_model = model if stage.input == "original" else previous
            input_tokenizer = tokenizer if stage.input == "original" else previous_tokenizer
            stage_metrics: dict[str, float | int | None] | None = None
            # A sole completed-result intake invokes no native process or evaluator.
            # Its startup scan is this admission boundary; repeated scans add no
            # operation boundary and do not create an atomic directory snapshot.
            if not completed_intake:
                for pin in spec.data:
                    verify(pin)
                verify(spec.reference.model, directory=True)
                verify(spec.reference.tokenizer, directory=True)
                if inspect_artifact(input_model.path).digest != input_model.digest:
                    raise RuntimeError("stage input artifact changed")
            run_dir = output / "stages" / stage.id
            if stage.recipe is not None:
                verify(stage.recipe)
                material = recipes[stage.id]
                material["model"], material["tokenizer"] = (
                    input_model.path,
                    input_tokenizer.path,
                )
                material["report"] = str(run_dir)
                material["run"]["id"] = stage.id
                materialized = output / "recipes" / f"{stage.id}.yaml"
                materialized.write_text(yaml.safe_dump(material, sort_keys=False))
                evidence.append(materialized)
                log_path = output / f"{stage.id}.log"
                with log_path.open("w") as log:
                    returncode = _run_stage_process(
                        [sys.executable, "-m", "actuator.cli", "run", str(materialized), "--no-cache"],
                        log=log,
                        timeout=remaining(),
                    )
                evidence.append(log_path)
                receipt_path = run_dir / "receipt.json"
                if not receipt_path.exists():
                    raise RuntimeError(
                        f"stage {stage.id} exited {returncode} without a receipt; "
                        f"see {stage.id}.log"
                    )
                receipt = read_receipt(run_dir)
                evidence.append(receipt_path)
                problems = verify_receipt(run_dir, receipt)[1]  # the one verifier `explain` uses
                if problems:
                    raise RuntimeError(f"stage record does not verify: {problems}")
                status = _stage_status(receipt, stage.require)
                record = {
                    "id": stage.id,
                    "kind": "recipe",
                    "input": input_model.as_dict(),
                    "status": status,
                    "receipt": str(receipt_path),
                    "receipt_sha256": digest_file(receipt_path),
                    "required": list(stage.require),
                    "process_exit": returncode,
                }
                result["stages"].append(record)
                if returncode not in (0, 2):
                    raise RuntimeError(
                        f"stage {stage.id} process failed: {returncode}"
                    )
                if status == "failed" or not receipt["export"]["performed"]:
                    result["status"] = status
                    break
                exported = receipt["export"]
                candidate = inspect_artifact(exported["path"])
                if (
                    candidate.digest != exported["digest"]
                    or list(candidate.files) != exported["files"]
                ):
                    raise RuntimeError("exported artifact identity changed")
                assert (
                    evaluate_transformers is not None
                    and reference is not None
                    and spec.runtime is not None
                    and spec.acceptance is not None
                )
                measured = evaluate_transformers(
                    candidate,
                    input_tokenizer,
                    packs,
                    spec.runtime,
                    timeout=remaining(),
                )
                runtime_path = output / "runtime" / f"{stage.id}.json"
                _write(runtime_path, measured)
                evidence.append(runtime_path)
                verdict = qualify_runtime(reference, measured, spec.acceptance)
                record["runtime"] = verdict
                result["candidate_artifact"] = candidate.as_dict()
                result["candidate_tokenizer"] = input_tokenizer.as_dict()
                runtime_required = (
                    "runtime" in stage.require or index == len(spec.stages) - 1
                )
                record["runtime_required"] = runtime_required
                runtime_status = (
                    verdict["status"]
                    if runtime_required or verdict["status"] == "failed"
                    else "qualified"
                )
                result["status"] = record["status"] = _worst(
                    [status, runtime_status]
                )
                candidate_tokenizer = input_tokenizer
            else:
                assert stage.native is not None
                native = stage.native
                run_dir.mkdir(parents=False, exist_ok=False)

                # These helpers run synchronously in this iteration; neither escapes it.
                def verify_stage_pins() -> None:
                    for pin in native_pins(native):  # noqa: B023
                        verify(pin)

                def acquire(
                    operation: NativeOperation,
                    *,
                    result_name: str,
                    log_name: str,
                    values: dict[str, str],
                ) -> tuple[Path, int | None]:
                    if operation.result is not None:
                        result_path = verify(operation.result)
                        evidence.append(result_path)
                        return result_path, None
                    command = operation.command
                    assert command is not None
                    result_path = run_dir / result_name  # noqa: B023
                    if result_path.exists():
                        raise RuntimeError(
                            f"fresh native command result already exists: {result_path}"
                        )
                    entrypoint = verify(command.entrypoint)
                    substitutions = {**values, "result": str(result_path)}
                    argv = [
                        substitutions.get(argument[1:-1], argument)
                        if argument.startswith("{") and argument.endswith("}")
                        else argument
                        for argument in command.argv
                    ]
                    log_path = run_dir / log_name  # noqa: B023
                    with log_path.open("x") as log:
                        returncode = _run_stage_process(
                            [command.executable, str(entrypoint), *argv],
                            cwd=path(command.cwd),
                            env={**os.environ, **command.env},
                            log=log,
                            timeout=remaining(),
                        )
                    evidence.append(log_path)
                    verify(command.entrypoint)
                    if not result_path.is_file():
                        raise RuntimeError(
                            f"native command exited {returncode} without {result_name}"
                        )
                    evidence.append(result_path)
                    return result_path, returncode

                verify_stage_pins()
                values = {
                    "input_model": input_model.path,
                    "input_tokenizer": input_tokenizer.path,
                    "reference_model": model.path,
                    "reference_tokenizer": tokenizer.path,
                    "stage_dir": str(run_dir),
                }
                run_result_path, run_exit = acquire(
                    native.run,
                    result_name="run-result.json",
                    log_name="run.log",
                    values=values,
                )
                if run_exit not in (None, 0):
                    raise RuntimeError(f"native stage {stage.id} process failed: {run_exit}")
                run_result: NativeRunResult = read_native_run(run_result_path)
                run_base = run_result_path.parent
                # A host whose run had an AHC controller attached declares
                # it on the run result (actuator.native-run/v1 `control`: the
                # mode, the pinned audit log and, optionally, the pinned
                # controller state); the coordinator VERIFIES the declared
                # hash-chained audit log — its stance toward every other host
                # artifact — and records the mode. It constructs no session and
                # runs no control law. Verifying the chain is not
                # verifying the claim, so the declared mode is cross-checked
                # against the log's own decision records before it is recorded
                # (`_verify_control_mode`). An absent declaration records
                # "omitted".
                control = run_result.control
                control_pins: tuple[PinnedPath, ...] = ()
                if control is not None:
                    control_pins = tuple(
                        pin
                        for pin in (control.audit_log, control.controller_state)
                        if pin is not None
                    )
                for pin in (*run_result.evidence, *control_pins):
                    evidence.append(verify_pin(pin, base=run_base))
                if control is not None:
                    attachment = read_audit_log(
                        resolve_path(control.audit_log.path, base=run_base)
                    )
                    chain = attachment.chain
                    if chain.status != "verified" or chain.problems:
                        raise RuntimeError(
                            f"stage {stage.id} control audit chain is "
                            f"{chain.status}: {chain.problems}"
                        )
                    # Integrity first, then substance: a log whose bytes or
                    # chain cannot be trusted has nothing to cross-check.
                    _verify_control_mode(stage.id, control.mode, attachment.rows)
                control_mode = control.mode if control is not None else "omitted"
                if completed_intake:
                    if not _descriptor_matches(
                        run_result.input_model, input_model, base=run_base
                    ) or not _descriptor_matches(
                        run_result.input_tokenizer, input_tokenizer, base=run_base
                    ):
                        raise RuntimeError("native run input differs from verified input")
                    run_input, run_input_tokenizer = input_model, input_tokenizer
                else:
                    run_input = verify_artifact(run_result.input_model, base=run_base)
                    run_input_tokenizer = verify_artifact(
                        run_result.input_tokenizer, base=run_base
                    )
                if not _same_artifact(run_input, input_model):
                    raise RuntimeError("native run input differs from selected stage input")
                if not _same_artifact(run_input_tokenizer, input_tokenizer):
                    raise RuntimeError(
                        "native run tokenizer differs from selected stage tokenizer"
                    )
                if run_result.status == "failed":
                    record = {
                        "id": stage.id,
                        "kind": "native",
                        "host": native.host,
                        "control": control_mode,
                        "input": input_model.as_dict(),
                        "status": "failed",
                        "required": list(stage.require),
                        "run_result": str(run_result_path),
                        "run_result_sha256": digest_file(run_result_path),
                        "process_exit": run_exit,
                        "reason": run_result.reason,
                    }
                    result["stages"].append(record)
                    result.update(status="failed", reason=run_result.reason)
                    verify_stage_pins()
                    if not completed_intake and (not _same_artifact(
                        verify_artifact(run_result.input_model, base=run_base), input_model
                    ) or not _same_artifact(
                        verify_artifact(run_result.input_tokenizer, base=run_base),
                        input_tokenizer,
                    )):
                        raise RuntimeError("native input changed during failed run")
                    for pin in (*run_result.evidence, *control_pins):
                        verify_pin(pin, base=run_base)
                    break
                assert run_result.artifact is not None and run_result.tokenizer is not None
                candidate = verify_artifact(run_result.artifact, base=run_base)
                candidate_tokenizer = None
                if completed_intake:
                    candidate_tokenizer = next(
                        (verified for verified in (tokenizer, model, candidate)
                         if _descriptor_matches(
                             run_result.tokenizer, verified, base=run_base
                         )),
                        None,
                    )
                if candidate_tokenizer is None:
                    candidate_tokenizer = verify_artifact(
                        run_result.tokenizer, base=run_base
                    )
                if _paths_overlap(candidate.path, input_model.path):
                    raise RuntimeError("native output artifact overlaps its input artifact")
                if not completed_intake:
                    verify(spec.reference.model, directory=True)
                    verify(spec.reference.tokenizer, directory=True)
                    if not _same_artifact(
                        verify_artifact(run_result.input_model, base=run_base), input_model
                    ):
                        raise RuntimeError("native run input changed during execution")
                    if not _same_artifact(
                        verify_artifact(run_result.input_tokenizer, base=run_base),
                        input_tokenizer,
                    ):
                        raise RuntimeError("native run tokenizer changed during execution")

                if run_result.artifact_kind == "checkpoint" or native.evaluate is None:
                    reason = (
                        "resumable checkpoint admitted; deployment qualification is indeterminate"
                        if run_result.artifact_kind == "checkpoint"
                        else "native evaluator not provided; deployment qualification is indeterminate"
                    )
                    record = {
                        "id": stage.id,
                        "kind": "native",
                        "host": native.host,
                        "control": control_mode,
                        "input": input_model.as_dict(),
                        "input_tokenizer": input_tokenizer.as_dict(),
                        "artifact_kind": run_result.artifact_kind,
                        "artifact": candidate.as_dict(),
                        "tokenizer": candidate_tokenizer.as_dict(),
                        "resources": dict(run_result.resources),
                        "status": "indeterminate",
                        "required": list(stage.require),
                        "run_result": str(run_result_path),
                        "run_result_sha256": digest_file(run_result_path),
                        "process_exit": run_exit,
                        "runtime": {
                            "status": "indeterminate",
                            "checks": [],
                            "reason": reason,
                        },
                        "reason": reason,
                    }
                    result["stages"].append(record)
                    result.update(status="indeterminate", reason=reason)
                    verify_stage_pins()
                    if not completed_intake:
                        if not _same_artifact(
                            verify_artifact(run_result.input_model, base=run_base),
                            input_model,
                        ) or not _same_artifact(
                            verify_artifact(run_result.input_tokenizer, base=run_base),
                            input_tokenizer,
                        ):
                            raise RuntimeError("native input changed after completed run admission")
                        verify_artifact(run_result.artifact, base=run_base)
                        verify_artifact(run_result.tokenizer, base=run_base)
                    for pin in (*run_result.evidence, *control_pins):
                        verify_pin(pin, base=run_base)
                    break

                assert native.evaluate is not None
                values.update(
                    candidate_model=candidate.path,
                    candidate_tokenizer=candidate_tokenizer.path,
                )
                eval_result_path, eval_exit = acquire(
                    native.evaluate.operation,
                    result_name="eval-result.json",
                    log_name="eval.log",
                    values=values,
                )
                if eval_exit not in (None, 0):
                    raise RuntimeError(
                        f"native evaluator for {stage.id} failed: {eval_exit}"
                    )
                evaluation: NativeEvaluationResult = read_native_evaluation(
                    eval_result_path
                )
                eval_base = eval_result_path.parent
                for pin in evaluation.evidence:
                    evidence.append(verify_pin(pin, base=eval_base))
                expected_workload = tuple(
                    (str(verify(pin)), pin.sha256) for pin in native.evaluate.workload
                )
                observed_workload = tuple(
                    (str(verify_pin(pin, base=eval_base)), pin.sha256)
                    for pin in evaluation.workload
                )
                if observed_workload != expected_workload:
                    raise RuntimeError(
                        "native evaluator workload differs from frozen workflow inputs"
                    )
                eval_reference = verify_artifact(
                    evaluation.reference.artifact, base=eval_base
                )
                eval_reference_tokenizer = verify_artifact(
                    evaluation.reference.tokenizer, base=eval_base
                )
                eval_candidate = verify_artifact(
                    evaluation.candidate.artifact, base=eval_base
                )
                eval_candidate_tokenizer = verify_artifact(
                    evaluation.candidate.tokenizer, base=eval_base
                )
                if not _same_artifact(eval_reference, model):
                    raise RuntimeError("native evaluator reference is not the original model")
                if not _same_artifact(eval_reference_tokenizer, tokenizer):
                    raise RuntimeError(
                        "native evaluator reference tokenizer is not the original tokenizer"
                    )
                if not _same_artifact(eval_candidate, candidate):
                    raise RuntimeError(
                        "native evaluator candidate differs from the stage output"
                    )
                if not _same_artifact(eval_candidate_tokenizer, candidate_tokenizer):
                    raise RuntimeError(
                        "native evaluator candidate tokenizer differs from the stage output"
                    )
                # `change_vs_input_*` bounds measure candidate against THIS
                # stage's input; without a producer for them they would render
                # indeterminate forever. Supplied
                # only for a stage that declares `input: previous`, whose input
                # artifact IS the previous stage's verified candidate
                # (`_same_artifact(eval_candidate, candidate)` above, then
                # `previous = candidate` below). A stage reading `input:
                # original` is anchored on the original model — the `change_*` bounds already
                # measure that — and handing it the previous stage's numbers
                # would compare against a model that is not its input, so it
                # keeps None and the qualifier renders indeterminate
                # with its own reason. The first stage, and any previous stage that
                # recorded no metrics (a recipe stage records probe scores, not
                # native metrics), are the same None case.
                input_metrics = previous_metrics if stage.input == "previous" else None
                verdict = qualify_native(
                    evaluation,
                    native.evaluate.acceptance,
                    input_metrics=input_metrics,
                )
                stage_metrics = dict(evaluation.candidate.metrics)
                context_matches = all(
                    getattr(evaluation.reference, field)
                    == getattr(evaluation.candidate, field)
                    for field in ("runtime", "hardware", "rendering")
                )
                if not context_matches and verdict["status"] != "failed":
                    verdict["status"] = "indeterminate"
                    verdict["context_reason"] = (
                        "reference and candidate runtime/hardware/rendering differ"
                    )
                record = {
                    "id": stage.id,
                    "kind": "native",
                    "host": native.host,
                    "control": control_mode,
                    "input": input_model.as_dict(),
                    "input_tokenizer": input_tokenizer.as_dict(),
                    "artifact_kind": run_result.artifact_kind,
                    "artifact": candidate.as_dict(),
                    "tokenizer": candidate_tokenizer.as_dict(),
                    "resources": dict(run_result.resources),
                    "status": verdict["status"],
                    "required": list(stage.require),
                    "run_result": str(run_result_path),
                    "run_result_sha256": digest_file(run_result_path),
                    "evaluation_result": str(eval_result_path),
                    "evaluation_result_sha256": digest_file(eval_result_path),
                    "process_exit": run_exit,
                    "evaluation_process_exit": eval_exit,
                    "runtime": verdict,
                }
                result["stages"].append(record)
                result["candidate_artifact"] = candidate.as_dict()
                result["candidate_tokenizer"] = candidate_tokenizer.as_dict()
                result["status"] = record["status"]
                verify_stage_pins()
                if not _same_artifact(
                    verify_artifact(run_result.input_model, base=run_base), input_model
                ) or not _same_artifact(
                    verify_artifact(run_result.input_tokenizer, base=run_base),
                    input_tokenizer,
                ):
                    raise RuntimeError("native input changed before stage completion")
                verify_artifact(run_result.artifact, base=run_base)
                verify_artifact(run_result.tokenizer, base=run_base)
                for pin in (*run_result.evidence, *control_pins):
                    verify_pin(pin, base=run_base)
                for pin in evaluation.evidence:
                    verify_pin(pin, base=eval_base)
                for pin in evaluation.workload:
                    verify_pin(pin, base=eval_base)
            for pin in spec.data:
                verify(pin)
            if stage.recipe is not None:
                verify(stage.recipe)
            remaining()
            if result["status"] != "qualified":
                break
            previous = candidate
            previous_tokenizer = candidate_tokenizer
            previous_metrics = stage_metrics
        for pin in spec.data:
            verify(pin)
        if digest_file(source) != manifest["source_sha256"]:
            raise RuntimeError("workflow source changed during execution")
        remaining()
    except (OSError, RuntimeError, ValueError, ActuatorRefusal, subprocess.TimeoutExpired) as exc:
        result.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    result["elapsed_seconds"] = time.monotonic() - started
    artifacts = []
    evidence_gaps = []
    for evidence_path in dict.fromkeys(evidence):
        try:
            artifacts.append(Artifact.of(evidence_path, root=output))
        except OSError as exc:
            evidence_gaps.append(f"{evidence_path}: {type(exc).__name__}: {exc}")
    if evidence_gaps:
        result.update(
            status="failed",
            reason="workflow evidence missing or unreadable",
            evidence_gaps=evidence_gaps,
        )
    result["evidence"] = EvidenceBundle(
        claim="workflow qualification", artifacts=tuple(artifacts)
    ).as_dict()
    # Digested beside it, as a receipt is: nothing else covers a qualification that
    # is not `qualified` (`qualified.json` binds only a qualified one).
    payload = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    write_with_digest(output / "qualification.json", payload)
    if result["status"] == "qualified":
        _write(output / "qualified.json", {
            "artifact": result["candidate_artifact"],
            "tokenizer": result.get("candidate_tokenizer", tokenizer.as_dict()),
            "qualification_sha256": digest_file(output / "qualification.json"),
        })
    return result


# Every non-passing status either qualifier can emit. qualify_native says
# not_qualified/indeterminate (native.py); qualify_runtime says fail/unmeasured
# (eval/runtime.py); stage records say failed. A state missing from this set
# (say "unmeasured") would make recipe-stage unknowns silently vanish from the
# "unmet or unknown" section; the producers' vocabularies are the source of
# this set.
_UNMET_CHECK_STATES = frozenset(
    {"not_qualified", "indeterminate", "fail", "failed", "unmeasured"}
)


def _short_digest(digest) -> str:
    # A path is a location, not an identity (docs/native-workflows.md: bytes at
    # a path may later change); the digest is the identity, so the identity
    # lines carry it. Twelve hex characters are for the reader —
    # the full value stays in the document.
    if not digest:
        return "digest unrecorded"
    text = str(digest)
    return text[: len("sha256:") + 12] + "…" if text.startswith("sha256:") else text


#: Every statistic key the two verdict producers emit, with the fragment each
#: renders as. ``qualify_runtime`` attaches them flat on the check
#: (``eval/runtime.py``: ``paired_verdict_statistics`` plus the resolvability
#: pair ``bound_items``/``minimal_detectable_items``); ``qualify_native``
#: attaches a block under ``per_item`` (``recipes/native.py``), which is the
#: same paired set plus ``n``, or — for a ``candidate_*`` bound, which is
#: absolute and takes no resolvability demotion — the Wilson block
#: ``hits``/``fraction``/``candidate_ci``. All of it is printed, so the receipt
#: can say *marginal*, not certain, on the one surface the operator reads.
#: A key a producer adds and this table omits is worse than silence: the reader
#: would see a statistics group and assume it is the whole of what was measured.
_STATISTIC_FRAGMENTS: tuple[tuple[str, str], ...] = (
    ("n", "n {}"),
    ("hits", "hits {}"),
    ("fraction", "rate {}"),
    ("candidate_ci", "rate CI {}"),
    ("gains", "gains {}"),
    ("losses", "losses {}"),
    ("discordant", "discordant {}"),
    ("p_one_sided", "p(one-sided) {}"),
    ("p_two_sided", "p(two-sided) {}"),
    ("delta_ci", "delta CI {}"),
    ("alpha", "alpha {}"),
    ("bound_items", "bound {} items"),
    ("minimal_detectable_items", "minimal detectable {} items"),
)


def _statistic(value: Any) -> str:
    """Format one recorded statistic without assuming its type.

    ``explain`` renders a document that may have been hand-edited or written by
    a later schema, so a statistic that is not the number it should be must
    still print rather than raise a formatting error inside the renderer (never
    coerce document content unguarded). Four
    significant digits keep an exact McNemar p such as 0.06542968750000001
    readable without rounding a small one to zero. A recorded ``None`` prints as
    ``none``, because the renderer's contract is to show exactly what the check
    carries and interpreting an absent resolution limit is the producer's job —
    ``eval/runtime.py`` writes that prose into ``reason``.
    """
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return f"[{_statistic(value[0])}, {_statistic(value[1])}]"
    if value is None:
        return "none"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    return f"{value:.4g}"


def _check_label(check: dict) -> str:
    """Name a check unambiguously: two bounds on one metric are two checks."""
    name = check.get("metric") or check.get("name") or check.get("kind") or "check"
    discriminator = check.get("field") or (check.get("kind") if check.get("name") else None)
    return f"{name} ({discriminator})" if discriminator else str(name)


def _render_check(check: dict) -> str:
    """Render exactly the keys a check carries; fabricate nothing.

    Not every check has a ``value`` and a bound; that is the native shape
    only: qualify_runtime's preservation checks carry ``loss``,
    its full_kl check carries neither bound nor value, and inventing
    ``value None vs maximum None`` misreports both.

    The recorded paired statistics render in one bracketed group after the
    bound and before the prose reason, so a *failing* check shows its exact p
    and confidence interval beside the number that failed.
    """
    parts = []
    for key in ("value", "loss"):
        if key in check:
            parts.append(f"{key} {check.get(key)}")
    if "bound" in check:
        parts.append(f"vs bound {check.get('bound')}")
    for bound_kind in ("minimum", "maximum"):
        if bound_kind in check:
            parts.append(f"vs {bound_kind} {check.get(bound_kind)}")
    # One check never carries both shapes: the native qualifier nests its block
    # under `per_item` (its CI is in per-item fraction units, not the host
    # metric's), the runtime qualifier attaches its keys flat.
    statistics = check.get("per_item")
    if not isinstance(statistics, dict):
        statistics = check
    fragments = [
        fragment.format(_statistic(statistics[key]))
        for key, fragment in _STATISTIC_FRAGMENTS
        if key in statistics
    ]
    if fragments:
        parts.append("[" + ", ".join(fragments) + "]")
    if check.get("reason"):
        parts.append(f"({check['reason']})")
    detail = " ".join(parts) if parts else "no recorded measurement"
    return f"      {_check_label(check)}: {detail} — {check.get('status')}"


def _stage_unmet(stage: dict) -> list[str]:
    """What is unmet or unknown about one stage, in the order the exact rendering
    prints it: checks in an unmet state, the verdict's own reasons, the stage's
    reason, else its non-qualified status. One definition for both registers."""
    verdict = stage.get("runtime") or {}
    unmet = [
        f"{_check_label(dict(check))}: {check.get('status')}"
        for check in verdict.get("checks") or ()
        if str(check.get("status")) in _UNMET_CHECK_STATES
    ]
    for key in ("reason", "context_reason"):
        if verdict.get(key):
            unmet.append(str(verdict[key]))
    if stage.get("reason") and str(stage["reason"]) not in unmet:
        unmet.append(str(stage["reason"]))
    if not unmet and stage.get("status") not in (None, "qualified"):
        unmet.append(f"stage status {stage.get('status')}")
    return unmet


def render_workflow_result(result: dict) -> list[str]:
    """Render a workflow qualification document for a terminal reader.

    A pure function of the document ``run_workflow`` returns and writes to
    ``qualification.json``. ``run-workflow`` and ``explain`` share it, so the
    two surfaces cannot drift. It answers, in order:
    what happened, where the record is, what each stage produced and measured
    against the original model, what is unmet or unknown, and how to consume a
    qualified selection.
    """
    status = str(result.get("status", "unknown"))
    lines = [f"workflow {result.get('id', '?')}: {status.upper()}"]
    if result.get("report"):
        lines.append(f"  report       {result['report']}")
    if result.get("reason"):
        lines.append(f"  reason       {result['reason']}")
    for stage in result.get("stages", ()):
        host = f", host {stage['host']}" if stage.get("host") else ""
        lines.append(
            f"  stage {stage.get('id')} ({stage.get('kind')}{host}): {stage.get('status')}"
        )
        if stage.get("control"):
            lines.append(f"    control       {stage['control']}")
        if stage.get("artifact_kind"):
            lines.append(f"    artifact_kind {stage['artifact_kind']}")
        artifact = stage.get("artifact")
        if artifact:
            lines.append(
                f"    artifact      {artifact.get('path')} "
                f"({artifact.get('format')}, {len(artifact.get('files') or ())} files, "
                f"{_short_digest(artifact.get('digest'))})"
            )
        stage_tokenizer = stage.get("tokenizer")
        if stage_tokenizer:
            lines.append(
                f"    tokenizer     {stage_tokenizer.get('path')} "
                f"({_short_digest(stage_tokenizer.get('digest'))})"
            )
        # Every stage kind records where its detail lives; print it, so a
        # blocked recipe stage is one `actuator explain <path>` away instead of
        # two bare lines.
        for key, label in (
            ("receipt", "receipt"),
            ("run_result", "run result"),
            ("evaluation_result", "evaluation"),
        ):
            if stage.get(key):
                lines.append(f"    {label:<13} {stage[key]}")
        resources = stage.get("resources") or {}
        if resources:
            rendered = ", ".join(f"{key}={resources[key]}" for key in sorted(resources))
            lines.append(f"    resources     {rendered}")
        verdict = stage.get("runtime") or {}
        metrics = verdict.get("metrics") or {}
        if metrics:
            lines.append("    metrics (the original model -> candidate):")
            for name in sorted(metrics):
                value = metrics[name] or {}
                lines.append(
                    f"      {name}: {value.get('reference')} -> {value.get('candidate')}"
                )
        checks = verdict.get("checks") or ()
        if checks:
            lines.append("    acceptance checks:")
            lines.extend(_render_check(dict(check)) for check in checks)
        unmet = _stage_unmet(stage)
        if unmet:
            lines.append("    unmet or unknown:")
            lines.extend(f"      - {item}" for item in unmet)
    if status == "qualified" and result.get("report"):
        qualified_path = Path(result["report"]) / "qualified.json"
        lines.append(f"  selection    {qualified_path}")
        lines.append(
            "  consume      qualified.json binds this qualification by "
            "qualification_sha256; load exactly the artifact and tokenizer it "
            'names (docs/native-workflows.md, "Consume a qualified selection")'
        )
    else:
        detail = f" — {result['reason']}" if result.get("reason") else ""
        lines.append(f"  selection    none (status {status}{detail})")
    if status == "failed":
        completed = [
            stage.get("id")
            for stage in result.get("stages", ())
            if stage.get("status") == "qualified"
        ]
        if completed:
            # Completed-result admission IS the resume mechanism.
            # One rendered line naming the convention; deliberately no retry
            # or resume engine (workflow.py run_workflow docstring).
            lines.append(
                f"  recover      stage {completed[-1]} completed and verified: "
                "admit its result via `result:` pins and rerun the remaining "
                "stages — completed-result admission is the resume mechanism"
            )
    return lines


#: A check's recorded state in plain words, both qualifiers' vocabularies.
_PLAIN_CHECK_STATES = {
    "qualified": "met",
    "pass": "met",
    "not_qualified": "missed",
    "fail": "missed",
    "failed": "missed",
    "indeterminate": "not measurable",
    "unmeasured": "not measurable",
}


def render_workflow_plain(result: dict) -> list[str]:
    """The qualification in plain sentences: what each stage
    measured on the trained and the original model, each bounded check, the verdict
    with what is unmet or unknown in the exact rendering's own words
    (:func:`_stage_unmet`), and the recorded cost. Every number is a value the
    document holds. ``actuator explain --plain`` prints it; ``--json`` carries it as
    ``plain``."""
    out: list[str] = []
    unmet: list[str] = [str(result["reason"])] if result.get("reason") else []
    costs: list[str] = []
    for stage in result.get("stages", ()):
        sid = stage.get("id")
        verdict = stage.get("runtime") or {}
        for name, value in sorted((verdict.get("metrics") or {}).items()):
            value = value or {}
            out.append(
                f"In stage {sid}, {name} measured {value.get('candidate')} on the trained "
                f"model and {value.get('reference')} on the original model."
            )
        for check in verdict.get("checks") or ():
            measured = next((key for key in ("value", "loss") if key in check), None)
            bound = next((key for key in ("bound", "minimum", "maximum") if key in check), None)
            if measured is None or bound is None:
                continue
            state = str(check.get("status"))
            out.append(
                f"In stage {sid}, {_check_label(dict(check))} was {check[measured]}"
                f"{' (a loss)' if measured == 'loss' else ''} against a {bound} of "
                f"{check[bound]}: {_PLAIN_CHECK_STATES.get(state, state)}."
            )
        unmet += [item for item in _stage_unmet(stage) if item not in unmet]
        resources = stage.get("resources") or {}
        if resources:
            costs.append(
                f"stage {sid}: " + ", ".join(f"{key} {resources[key]}" for key in sorted(resources))
            )
    why = "; ".join(unmet) or "no reason was recorded"
    out.append(
        {
            "qualified": "The workflow qualified: every bound it set was met, so its final "
            "model is the one to use (qualified.json names it).",
            "not_qualified": f"The workflow did not qualify, so its final model must not be "
            f"used: {why}.",
            "indeterminate": f"The workflow has no verdict yet: {why}.",
        }.get(str(result.get("status")), f"The workflow failed: {why}.")
    )
    out.append(
        "Recorded cost: " + "; ".join(costs) + "." if costs else "No stage recorded what it cost."
    )
    return out


def explain_workflow_dir(run_dir: str | Path) -> tuple[list[str], dict]:
    """Verify and render an existing workflow qualification directory.

    Mirrors the receipt contract deliberately:
    integrity failures render as ``MISMATCH`` lines AND travel in the returned
    document under ``integrity_problems`` — the receipt brief carries its
    mismatches inside the JSON, and a machine format that hides the verdict
    the human format shows is two contracts pretending to be one.
    ``integrity_problems`` and the resolved ``report`` are
    computed at read time and never written to disk. ``report`` is assigned,
    not defaulted: the directory being explained *is* the report location,
    and for a moved report the recorded absolute path is the stale one.
    The document below the top level is operator data, so any
    malformed shape is a refusal, never an internal error.
    """
    directory = Path(run_dir).resolve()
    qualification_path = directory / "qualification.json"
    if not qualification_path.is_file():
        raise ActuatorRefusal(f"no workflow qualification found: {qualification_path}")
    try:
        result = json.loads(qualification_path.read_text())
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"unreadable workflow qualification: {qualification_path}: {exc}"
        ) from exc
    if not isinstance(result, dict):
        raise ActuatorRefusal(
            f"workflow qualification is not a document: {qualification_path}"
        )
    try:
        result["report"] = str(directory)

        problems: list[str] = []
        verified = 0
        raw_evidence = result.get("evidence")
        if raw_evidence:
            try:
                bundle = EvidenceBundle.from_dict(raw_evidence)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                problems.append(f"evidence bundle unreadable: {exc}")
            else:
                problems.extend(bundle.verify(directory))
                verified = len(bundle.artifacts) + (1 if bundle.run_record else 0)
        if not raw_evidence or (not problems and verified == 0):
            # "No bundle" and "an empty bundle" are one operator-visible fact:
            # this document records nothing verifiable. Only positive
            # verification may render the reassuring line.
            problems.append("qualification records no verifiable evidence")
        problems.extend(digest_problems(qualification_path))

        qualified_path = directory / "qualified.json"
        if qualified_path.is_file():
            qualified = None
            try:
                qualified = json.loads(qualified_path.read_text())
            except (OSError, ValueError) as exc:
                problems.append(f"qualified.json unreadable: {exc}")
            if isinstance(qualified, dict):
                # The selection is verified whole, not field by field: a future
                # field added to qualified.json must fail here until it is
                # listed, instead of silently escaping verification (a tokenizer
                # left out of the comparison would escape it).
                recorded = {
                    "artifact": result.get("candidate_artifact"),
                    "tokenizer": result.get("candidate_tokenizer"),
                }
                selection = {
                    key: qualified.get(key) for key in ("artifact", "tokenizer")
                }
                if qualified.get("qualification_sha256") != digest_file(
                    qualification_path
                ):
                    problems.append(
                        "qualified.json does not bind this qualification.json"
                    )
                elif selection != recorded:
                    problems.append(
                        "qualified.json selection differs from the qualification's "
                        "recorded candidate artifact/tokenizer"
                    )
                unexpected = set(qualified) - {
                    "artifact",
                    "tokenizer",
                    "qualification_sha256",
                }
                if unexpected:
                    problems.append(
                        "qualified.json carries unverified fields: "
                        + ", ".join(sorted(unexpected))
                    )
            elif qualified is not None:
                problems.append("qualified.json is not a selection document")
        elif result.get("status") == "qualified":
            problems.append("status is qualified but qualified.json is missing")

        result["integrity_problems"] = problems
        lines = render_workflow_result(result)
    except ActuatorRefusal:
        raise
    except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
        # Everything below the top level is operator (possibly adversary) data;
        # a malformed document is their finding to act on, not our defect
        # (actuator/errors.py: wrap at the boundary that owns the operation).
        raise ActuatorRefusal(
            f"malformed workflow qualification: {qualification_path}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if problems:
        lines.extend(f"  MISMATCH {problem}" for problem in problems)
    else:
        lines.append(
            f"  evidence     {verified} artifact(s) verified against recorded digests"
        )
    return lines, result

"""Resolve a workflow document's placeholder pins into real digests.

``actuator lock`` computes the pins of a workflow written from a template:
pins-as-identity is the workflow contract, and every other path (the packaged
importer and the demo's prepare step) computes its pins by tool too. This is
the manifest→lockfile convention every package manager uses, and the lock
output IS a :class:`~actuator.recipes.workflow.WorkflowSpec` document — no
new format.

Locking is a compile step, not a verification step: it computes digests for
placeholder pins only, leaves every already-pinned digest byte-for-byte
untouched, and checks nothing it did not compute. ``run-workflow`` owns
verification; a wrong digest an operator pinned by hand must fail *there*,
as an identity mismatch, never be silently "fixed" here.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import ValidationError

from actuator.actuators.export import ExportRefused, inspect_artifact
from actuator.audit.evidence import digest_file
from actuator.errors import ActuatorRefusal
from actuator.recipes.workflow import WorkflowSpec

__all__ = ["PLACEHOLDER_DIGEST", "lock_workflow"]

PLACEHOLDER_DIGEST = "sha256:" + "0" * 64
"""The template placeholder: pattern-valid, matched by no real bytes."""


def lock_workflow(source: str | Path) -> dict:
    """Lock one workflow document; return its text and what was resolved.

    ``{"text": …, "resolved": [pin locations], "unchanged": [pin locations]}``.

    The two digest recipes are exactly the two ``run_workflow`` verifies with
    — that equivalence is the whole point of a lock step. Directory pins (the
    ``reference`` block) resolve via ``inspect_artifact``; every other pin is
    a single file via ``digest_file``. Relative pin paths resolve against the
    source document's directory, the same rule ``run-workflow`` applies to
    the document it is given. A named path that does not exist is a refusal
    naming the pin and the resolved path.
    """
    source = Path(source).resolve()
    base = source.parent
    try:
        raw = yaml.safe_load(source.read_text())
    except OSError as exc:
        raise ActuatorRefusal(
            f"workflow document is not readable: {source}: {exc}"
        ) from exc
    except yaml.YAMLError as exc:
        raise ActuatorRefusal(
            f"workflow document is not valid YAML/JSON: {source}: {exc}"
        ) from exc
    try:
        spec = WorkflowSpec.model_validate(raw)
    except ValidationError as exc:
        raise ActuatorRefusal(str(exc)) from exc

    document = spec.model_dump(mode="json", exclude_none=True)
    resolved: list[str] = []
    unchanged: list[str] = []

    def fill(container, key, location: str, *, directory: bool = False) -> None:
        pin = container[key]
        if pin["sha256"] != PLACEHOLDER_DIGEST:
            unchanged.append(location)
            return
        target = (base / pin["path"]).resolve()
        if not target.exists():
            raise ActuatorRefusal(
                f"{location} pins a path that does not exist: {target} — lock "
                "computes digests from the named bytes; fix the path, then "
                "rerun `actuator lock`"
            )
        try:
            pin["sha256"] = (
                inspect_artifact(target).digest if directory else digest_file(target)
            )
        except (ExportRefused, OSError, ValueError) as exc:
            kind = (
                "a model/tokenizer directory artifact"
                if directory
                else "a single file"
            )
            raise ActuatorRefusal(
                f"{location} must pin {kind}: {target}: {exc}"
            ) from exc
        resolved.append(location)

    def fill_operation(operation: dict, location: str) -> None:
        if "result" in operation:
            fill(operation, "result", f"{location}.result")
        else:
            fill(operation["command"], "entrypoint", f"{location}.command.entrypoint")

    fill(document["reference"], "model", "reference.model", directory=True)
    fill(document["reference"], "tokenizer", "reference.tokenizer", directory=True)
    for index in range(len(document.get("data", ()))):
        fill(document["data"], index, f"data[{index}]")
    for number, stage in enumerate(document["stages"]):
        where = f"stages[{number}]"
        if "recipe" in stage:
            fill(stage, "recipe", f"{where}.recipe")
        native = stage.get("native")
        if native is None:
            continue
        fill_operation(native["run"], f"{where}.native.run")
        for index in range(len(native.get("config", ()))):
            fill(native["config"], index, f"{where}.native.config[{index}]")
        for index in range(len(native.get("data", ()))):
            fill(native["data"], index, f"{where}.native.data[{index}]")
        evaluate = native.get("evaluate")
        if evaluate is None:
            continue
        fill_operation(evaluate["operation"], f"{where}.native.evaluate.operation")
        for index in range(len(evaluate["workload"])):
            fill(evaluate["workload"], index, f"{where}.native.evaluate.workload[{index}]")

    # The locked document must be admissible by construction; a lock that
    # emitted something run-workflow refuses to parse would be a third format.
    WorkflowSpec.model_validate(document)
    text = (
        json.dumps(document, indent=2, allow_nan=False) + "\n"
        if source.suffix == ".json"
        else yaml.safe_dump(document, sort_keys=False)
    )
    return {"text": text, "resolved": resolved, "unchanged": unchanged}

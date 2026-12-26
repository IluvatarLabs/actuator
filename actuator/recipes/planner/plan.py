# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Iluvatar Labs

"""Unified validation/planning answer shared by CLI, SDK, and Studio."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from actuator.errors import ActuatorRefusal, as_refusal, refusal_record
from actuator.recipes import compat, stages
from actuator.recipes.contracts import CompatFinding, CompatReport, refuse
from actuator.recipes.hardware import detect
from actuator.recipes.planner.roundtrip import (
    COMMENTS_POLICY,
    extract_leading_comments,
    extract_pipeline_doc,
    reorder_pipeline_doc,
    serialize_pipeline_yaml,
)
from actuator.recipes.stages import CANONICAL_STAGE_INDEX

_EMPTY = dict.fromkeys(
    (
        "summary",
        "refused",
        "compat_state",
        "compatibility",
        "stages",
        "steps",
        "readiness",
        "pipeline",
        "suggested_order",
        "stage_indices",
        "source_yaml",
    )
)


def _validation_result(*, ok: bool, **known: Any) -> dict[str, Any]:
    return {"ok": ok, "valid": ok, "errors": [], "warnings": [], "issues": [], **_EMPTY, **known}


def _refused(exc: Exception, **known: Any) -> dict[str, Any]:
    refused = as_refusal(exc) or ActuatorRefusal(f"{type(exc).__name__}: {exc}")
    found = list(refused.facts.get("findings") or ())
    base = {
        "errors": [f["message"] for f in found] or [str(refused)],
        "issues": found,
        "refused": refusal_record(refused),
        "compat_state": "incompatible",
    }
    return _validation_result(ok=False, **(base | known))


def _unread(exc: Exception, steps: Any) -> list[CompatFinding]:
    read = getattr(exc, "errors", None)
    if not callable(read):
        return []
    errors = read()
    items = steps if isinstance(steps, list) else []
    out: list[CompatFinding] = []
    for err in errors:
        if err.get("type") == "too_short" and len(errors) > 1:
            continue
        place = tuple(err.get("loc") or ())
        msg = str(err.get("msg") or "Invalid step configuration.").strip()
        msg = msg.removeprefix("Value error, ").strip()
        at = place[1] if len(place) > 1 and place[0] == "steps" else None
        is_step = isinstance(at, int) and 0 <= at < len(items)
        where = ".".join(map(str, place[2:] if is_step else place))
        text = f"{where}: {msg}" if where and where not in msg else msg
        if is_step:
            said = items[at] if isinstance(items[at], Mapping) else {}
            finding = refuse("invalid_step_spec", text, "Correct that setting of this step.")
            blk = str(said.get("kind") or "step")
            sid = str(said.get("id") or f"step_{at + 1}")
            out.append(replace(finding, block=blk, stage_ids=(sid,)))
        else:
            out.append(refuse("invalid_pipeline_spec", text, "Correct that setting of the recipe."))
    return out


def plan_pipeline_document(
    parsed: Mapping[str, Any], *, source_label: str = "<recipe.yaml>", raw_yaml: str = ""
) -> dict[str, Any]:
    """Validate a ``steps:`` pipeline and suggest canonical ordering when needed."""
    shown = extract_pipeline_doc(parsed)
    on = [s for s in shown["steps"] if s["enabled"]]
    kinds = [s["kind"] for s in on]
    places = {
        s["id"]: int(CANONICAL_STAGE_INDEX[s["kind"]])
        for s in shown["steps"]
        if s["id"] and s["kind"] in CANONICAL_STAGE_INDEX
    }
    known: dict[str, Any] = {
        "steps": kinds,
        "pipeline": shown,
        "stage_indices": places,
        "fixed_yaml": None,
        "comments_policy": COMMENTS_POLICY,
    }
    try:
        pipe = stages.parse_pipeline_recipe(parsed, source=source_label)
    except Exception as exc:
        report = CompatReport(tuple(_unread(exc, parsed.get("steps"))))
        found = report.to_dict()
        return _refused(
            exc,
            errors=[f.message for f in report.findings] or [str(as_refusal(exc) or exc)],
            issues=found["findings"],
            compatibility=found if report.findings else None,
            **known,
        )
    platform = stages.agent_tasks_refusal(pipe)
    unplayable = []
    if platform is not None:
        agent_steps = stages.agent_task_steps(pipe)
        why = "Run agent-task container steps on Linux with Docker Engine 28.0 or newer."
        finding = refuse(stages.AGENT_TASKS_PLATFORM_CODE, str(platform), why)
        sids = tuple(s.id for s in agent_steps)
        unplayable.append(replace(finding, block=agent_steps[0].kind, stage_ids=sids))
    checked = compat.check(
        pipe, machine=detect(), draft=True, looks_up=platform is None, read_hub=True
    )
    order = list(checked.canonical_order)
    final = replace(checked, findings=(*checked.findings, *unplayable))
    report = final.to_dict()
    known.update(compat_state=final.state, issues=report["findings"], compatibility=report)
    if order and order != [s["id"] for s in on]:
        reordered = reorder_pipeline_doc(shown, order)
        header = extract_leading_comments(raw_yaml)
        known["suggested_order"] = order
        known["fixed_yaml"] = serialize_pipeline_yaml(reordered, leading_comments=header)
    if final.ok:
        summary = {
            "model": pipe.model,
            "method": "pipeline",
            "steps": kinds,
            "keys": sorted(parsed),
        }
        return _validation_result(ok=True, summary=summary, **known)
    first = checked.blocking[0] if checked.blocking else None
    refused = ActuatorRefusal(first.message, code=first.code) if first else platform
    return _refused(refused, errors=[f.message for f in final.blocking], **known)


def validate_stages_document(
    parsed: Mapping[str, Any],
    *,
    raise_on_incompatible: bool = False,
    source_yaml: str | None = None,
    allow_hub: bool = False,
    require_data: bool = False,
    export_anyway: bool = False,
) -> dict[str, Any]:
    """Validate a linear ``stages:`` document as a ``steps:`` pipeline."""
    known: dict[str, Any] = {"compat_state": "incompatible", "source_yaml": source_yaml}
    listed = [s for s in parsed.get("stages") or () if isinstance(s, Mapping)]
    try:
        named = stages.load_pipeline_document(parsed)
        report = compat.check(
            named,
            machine=detect(),
            can_reflect=True,
            draft=not require_data,
            export_anyway=export_anyway,
            read_hub=allow_hub,
        )
        shown = []
        for i, s in enumerate(listed, start=1):
            k = s.get("kind")
            row: dict[str, Any] = {"index": i, "kind": k}
            if k == "export":
                row["runtime"] = s.get("runtime")
                row["label"] = f"export:{s.get('runtime')}"
            else:
                row["label"] = str(k or "")
            shown.append(row)
        known.update(
            compat_state=report.state,
            stages=shown,
            issues=[f.to_dict() for f in report.findings],
            warnings=[f"[{f.block}] {f.message}" for f in report.notes],
        )
        report.raise_if_incompatible()
    except ActuatorRefusal as exc:
        facts = {**exc.facts, **known, "valid": False}
        refused = ActuatorRefusal(
            str(exc), code=exc.code or "refused", facts=facts, remedies=exc.remedies
        )
        if raise_on_incompatible:
            raise refused from None
        return _refused(refused, errors=[str(exc)], **known)
    summary = {
        "kind": "pipeline",
        "name": named.name,
        "model": named.model,
        "method": "pipeline",
        "stages": [s["label"] for s in shown],
        "keys": sorted(map(str, parsed)),
    }
    return _validation_result(ok=True, summary=summary, **known)


def validate_recipe_mapping(
    parsed: Mapping[str, Any],
    *,
    source_label: str = "<recipe.yaml>",
    raw_yaml: str = "",
    stages_opts: Mapping[str, Any] | None = None,
    extra_warnings_fn: Callable[[Any], Sequence[str]] | None = None,
    source_yaml: str | None = None,
) -> dict[str, Any]:
    if stages.is_stages_pipeline_document(parsed):
        return validate_stages_document(parsed, source_yaml=source_yaml, **(stages_opts or {}))
    if stages.is_pipeline_document(parsed):
        out = plan_pipeline_document(parsed, source_label=source_label, raw_yaml=raw_yaml)
        return {**out, "source_yaml": source_yaml}
    try:
        from actuator.recipes import pipeline
        from actuator.recipes.schema import parse_recipe

        recipe, checked = pipeline.validate_document(
            parse_recipe(dict(parsed), source=source_label)
        )
        found = checked.compatibility
        told = [f["message"] for f in found["findings"]]
        extra = extra_warnings_fn(recipe) if extra_warnings_fn else ()
        warnings = [
            str(w) for w in (*checked.warnings, *extra) if not any(t in str(w) for t in told)
        ]
        summary = {
            "model": recipe.model or parsed.get("model"),
            "method": recipe.transform.kind,
            "keys": sorted(map(str, parsed)),
        }
        return _validation_result(
            ok=True,
            warnings=warnings,
            summary=summary,
            compat_state=found["state"],
            compatibility=found,
            issues=found["findings"],
            source_yaml=source_yaml,
        )
    except Exception as exc:
        return _refused(exc, source_yaml=source_yaml)

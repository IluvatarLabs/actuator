# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Iluvatar Labs

"""Unified Core Planner Response combining extraction, pre-parse ordering, schema, and compat."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, as_refusal, refusal_record
from actuator.recipes import compat
from actuator.recipes.hardware import detect
from actuator.recipes.planner.order import (
    FIXABLE_ORDER_CODES,
    VERIFIED_ORDER_CODES,
    analyze_pipeline_order,
)
from actuator.recipes.planner.roundtrip import (
    COMMENTS_POLICY,
    extract_leading_comments,
    extract_pipeline_doc,
    normalize_steps_enabled,
    reorder_pipeline_doc,
    serialize_pipeline_yaml,
    step_enabled,
)
from actuator.recipes.stages import (
    CANONICAL_STAGE_INDEX,
    TRAINING_RECIPE_KINDS,
    CompatFinding,
    CompatReport,
    StageArtifactRef,
    StepSpec,
    parse_pipeline_recipe,
)


def _clean_pydantic_message(raw_msg: str) -> str:
    msg = raw_msg.strip()
    return msg[len("Value error, ") :].strip() if msg.startswith("Value error, ") else msg


def pydantic_error_findings(exc: Exception, raw_steps: Any) -> list[CompatFinding]:
    """Convert a Pydantic ``ValidationError`` on a ``steps:`` pipeline into per-step findings."""
    errors_fn = getattr(exc, "errors", None)
    if not callable(errors_fn):
        return []
    steps_list = raw_steps if isinstance(raw_steps, list) else []
    out: list[CompatFinding] = []
    for err in errors_fn():
        if not isinstance(err, Mapping):
            continue
        loc = tuple(err.get("loc") or ())
        msg = _clean_pydantic_message(str(err.get("msg") or "Invalid step configuration."))
        if (
            len(loc) >= 2
            and loc[0] == "steps"
            and isinstance(loc[1], int)
            and 0 <= loc[1] < len(steps_list)
        ):
            raw_step = steps_list[loc[1]]
            sid = (
                str(raw_step.get("id") or f"step_{loc[1] + 1}")
                if isinstance(raw_step, Mapping)
                else f"step_{loc[1] + 1}"
            )
            skind = str(raw_step.get("kind") or "step") if isinstance(raw_step, Mapping) else "step"
            sub = ".".join(str(p) for p in loc[2:])
            detail = f"{sub}: {msg}" if sub and sub not in msg else msg
            out.append(
                CompatFinding(
                    level="incompatible",
                    code="invalid_step_spec",
                    block_a=skind,
                    block_b="schema",
                    stage_ids=(sid,),
                    message=detail,
                    remedy="Fix the invalid field or config key on this step.",
                )
            )
        else:
            fp = ".".join(str(p) for p in loc)
            detail = f"{fp}: {msg}" if fp and fp not in msg else msg
            out.append(
                CompatFinding(
                    level="incompatible",
                    code="invalid_pipeline_spec",
                    block_a="pipeline",
                    block_b="schema",
                    stage_ids=(),
                    message=detail,
                    remedy="Fix the invalid pipeline setting.",
                )
            )
    return out


def dry_compile_training_steps(pipe: Any) -> list[CompatFinding]:
    """Dry-compile enabled training steps with pure Pydantic validation (zero torch)."""
    from actuator.recipes.pipeline.validate import (
        _compile_pipeline_step_recipe,
        _step_uses_acl_filter_placeholder,
        _step_uses_company_brain_placeholder,
        _step_uses_company_brain_skills_placeholder,
        _step_uses_task_synth_placeholder,
    )

    findings: list[CompatFinding] = []
    parent_out = Path(pipe.report)
    seen_ts = seen_acl = seen_cb = False
    for step in pipe.enabled_steps():
        if step.kind == "task_synth":
            seen_ts = True
            continue
        if step.kind == "acl_filter":
            seen_acl = True
            continue
        if step.kind == "company_brain":
            seen_cb = True
            continue
        is_trace_sft = step.kind == "trace_sft" and bool(step.recipe)
        if step.kind not in TRAINING_RECIPE_KINDS and step.kind != "coopt" and not is_trace_sft:
            continue

        target = step
        if is_trace_sft:
            has_up = any(
                isinstance(r, StageArtifactRef) and r.artifact == "traces"
                for r in step.inputs.values()
            )
            has_cfg = bool(step.config.get("traces") or step.config.get("source"))
            body = dict(step.recipe or {})
            tr = dict(body.get("transform") or {})
            tr.setdefault("kind", "sft")
            if (has_up or has_cfg) and not tr.get("dataset"):
                tr["dataset"] = "upstream-traces"
            body["transform"] = tr
            target = step.model_copy(update={"recipe": body})

        try:
            _compile_pipeline_step_recipe(
                pipe,
                target,
                parent_out=parent_out,
                synthesized_tasks_dir=Path("__task_synth__")
                if (seen_ts and _step_uses_task_synth_placeholder(step))
                else None,
                acl_filtered_path=Path("__acl_filter__")
                if (seen_acl and _step_uses_acl_filter_placeholder(step))
                else None,
                company_brain_dataset_path=Path("__company_brain__")
                if (seen_cb and _step_uses_company_brain_placeholder(step))
                else None,
                company_brain_skill_cards_dir=Path("__company_brain_skills__")
                if (seen_cb and _step_uses_company_brain_skills_placeholder(step))
                else None,
            )
        except Exception as exc:
            errors_fn = getattr(exc, "errors", None)
            if callable(errors_fn):
                for err in errors_fn():
                    if not isinstance(err, Mapping):
                        continue
                    loc_s = ".".join(str(p) for p in (err.get("loc") or ()))
                    msg = _clean_pydantic_message(str(err.get("msg") or "Invalid step recipe."))
                    detail = f"{loc_s}: {msg}" if loc_s and loc_s not in msg else msg
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="invalid_step_recipe",
                            block_a=step.kind,
                            block_b="recipe",
                            stage_ids=(step.id,),
                            message=f"Step {step.id!r} ({step.kind}): {detail}",
                            remedy=(
                                "Fill in the required dataset, environment, reward, model, "
                                "or budget settings for this block."
                            ),
                        )
                    )
            else:
                refused_exc = as_refusal(exc)
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="invalid_step_recipe",
                        block_a=step.kind,
                        block_b="recipe",
                        stage_ids=(step.id,),
                        message=f"Step {step.id!r} ({step.kind}): {refused_exc or exc}",
                        remedy=(
                            "Fill in the required dataset, environment, reward, model, or "
                            "budget settings for this block."
                        ),
                    )
                )
    return findings


def _merge_planner_findings(
    schema_findings: list[CompatFinding],
    order_info: Mapping[str, Any],
    compat_report: Any,
    extra_findings: Sequence[CompatFinding],
) -> tuple[list[CompatFinding], list[str] | None, bool]:
    order_findings: list[CompatFinding] = list(order_info["findings"])
    fwd_pairs: set[tuple[str, str]] = order_info["forward_pairs"]
    rep_ph: set[tuple[str, str]] = order_info["replaced_placeholder_keys"]
    cand_order: list[str] | None = order_info["candidate_order"]
    sug_order: list[str] | None = order_info["suggested_order"]

    emitted_merge = {f.stage_ids for f in order_findings if f.code == "merge_base_missing_adapter"}
    emitted_exp = {
        f.stage_ids[-1]
        for f in order_findings
        if f.code in ("export_format_source_mismatch", "unmerged_adapter_before_stage45")
        and f.stage_ids
    }
    emitted_acl = {f.stage_ids for f in order_findings if f.code == "acl_scope_leak"}

    merged: list[CompatFinding] = [*schema_findings, *order_findings]
    has_stage_block = False
    for finding in compat_report.findings:
        if finding.code == "merge_base_missing_adapter" and finding.stage_ids in emitted_merge:
            continue
        if finding.code == "acl_scope_leak" and finding.stage_ids in emitted_acl:
            continue
        if (
            finding.block_a == "export"
            and finding.code in ("incompatible_step_input", "unmerged_adapter_before_stage45")
            and finding.stage_ids
            and finding.stage_ids[-1] in emitted_exp
        ):
            continue
        if finding.stage_ids and (finding.stage_ids[0], finding.code) in rep_ph:
            continue
        if (
            finding.code == "stage_order_violation"
            and len(finding.stage_ids) >= 2
            and (finding.stage_ids[0], finding.stage_ids[1]) in fwd_pairs
        ):
            continue
        if finding.code in FIXABLE_ORDER_CODES and cand_order is not None:
            has_stage_block = True
            sug_order = cand_order
            merged.append(
                CompatFinding(
                    level="ordered",
                    code=finding.code,
                    block_a=finding.block_a,
                    block_b=finding.block_b,
                    stage_ids=finding.stage_ids,
                    message=finding.message,
                    remedy=finding.remedy or "Click Fix Order Automatically.",
                    overridable=finding.overridable,
                    spec_label=finding.spec_label or "Ordered",
                )
            )
            continue
        merged.append(finding)

    if not any(f.level == "ordered" and f.code not in VERIFIED_ORDER_CODES for f in merged):
        sug_order = None
    merged.extend(extra_findings)
    return merged, sug_order, has_stage_block


def plan_pipeline_document(
    parsed_yaml: Mapping[str, Any],
    *,
    source_label: str = "<recipe.yaml>",
    raw_yaml: str = "",
    hardware_info: Any = None,
    check_task_sets: bool = True,
    extra_findings: Sequence[CompatFinding] = (),
    platform_refusal: ActuatorRefusal | None = None,
) -> dict[str, Any]:
    """Compute the full Core Planner Response for a ``steps:`` pipeline mapping."""
    normalized = normalize_steps_enabled(parsed_yaml)
    pipeline_struct = extract_pipeline_doc(parsed_yaml)
    stage_indices = {
        s["id"]: int(CANONICAL_STAGE_INDEX[s["kind"]])
        for s in pipeline_struct["steps"]
        if s.get("id") and s.get("kind") in CANONICAL_STAGE_INDEX
    }
    order_info = analyze_pipeline_order(parsed_yaml)
    has_fwd = bool(order_info["has_forward_ref"])
    has_ph = bool(order_info["has_placeholder_inversion"])
    has_cycle = bool(order_info["has_cycle"])
    has_unk = bool(order_info["has_unknown_ref"])

    pipe: Any = None
    schema_findings: list[CompatFinding] = []
    if not (has_fwd or has_cycle or has_unk):
        try:
            pipe = parse_pipeline_recipe(parsed_yaml, source=source_label)
        except Exception as exc:
            refused_exc = as_refusal(exc) or ActuatorRefusal(str(exc))
            err_f = pydantic_error_findings(exc, parsed_yaml.get("steps"))
            compat_err = (
                {**CompatReport(findings=tuple(err_f)).to_dict(), "ok": False} if err_f else None
            )
            return {
                "ok": False,
                "valid": False,
                "errors": [f.message for f in err_f] if err_f else [str(refused_exc)],
                "warnings": [],
                "summary": None,
                "refused": refusal_record(refused_exc),
                "compatibility": compat_err,
                "pipeline": pipeline_struct,
                "suggested_order": order_info["suggested_order"],
                "fixed_yaml": None,
                "stage_indices": stage_indices,
                "comments_policy": COMMENTS_POLICY,
            }
        schema_findings.extend(dry_compile_training_steps(pipe))
    else:
        for raw_step in parsed_yaml.get("steps") or ():
            if not isinstance(raw_step, Mapping):
                continue
            try:
                StepSpec.model_validate(raw_step)
            except Exception as exc:
                schema_findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="invalid_step_spec",
                        block_a=str(raw_step.get("kind") or "step"),
                        block_b="schema",
                        stage_ids=(str(raw_step.get("id") or "<step>"),),
                        message=str(exc),
                        remedy="Fix the invalid field or config key on this step.",
                    )
                )

    report = compat.check_compatibility(
        pipe if pipe is not None else normalized,
        hardware=hardware_info if hardware_info is not None else detect(),
        check_task_sets=check_task_sets,
    )
    merged, suggested_order, has_stage_block = _merge_planner_findings(
        schema_findings, order_info, report, extra_findings
    )
    final_report = CompatReport(findings=tuple(merged))
    compat_dict = final_report.to_dict()

    blocking_order = has_fwd or has_ph or has_stage_block
    is_valid = (
        final_report.ok
        and platform_refusal is None
        and not blocking_order
        and not has_cycle
        and not has_unk
    )
    compat_dict["ok"] = is_valid

    fixed_yaml: str | None = None
    if suggested_order:
        reordered = reorder_pipeline_doc(pipeline_struct, suggested_order)
        fixed_yaml = serialize_pipeline_yaml(
            reordered, leading_comments=extract_leading_comments(raw_yaml)
        )

    if not is_valid:
        errs = [f.message for f in final_report.incompatible]
        if blocking_order:
            block_codes = (
                "forward_step_reference",
                "task_synth_order",
                "acl_filter_order",
                "company_brain_order",
                "company_brain_skills_order",
                *FIXABLE_ORDER_CODES,
            )
            errs.extend(f.message for f in final_report.ordered if f.code in block_codes)
        if not errs:
            errs = (
                [str(platform_refusal)]
                if platform_refusal is not None
                else ["Compatibility check failed."]
            )
        primary = (
            platform_refusal
            if platform_refusal is not None
            and len(final_report.incompatible) <= 1
            and errs[0] == str(platform_refusal)
            else ActuatorRefusal(
                errs[0],
                code=(
                    platform_refusal.code
                    if (platform_refusal is not None and errs[0] == str(platform_refusal))
                    else "refused"
                ),
            )
        )
        return {
            "ok": False,
            "valid": False,
            "errors": errs,
            "warnings": [],
            "summary": None,
            "refused": refusal_record(primary),
            "compatibility": compat_dict,
            "pipeline": pipeline_struct,
            "suggested_order": suggested_order,
            "fixed_yaml": fixed_yaml,
            "stage_indices": stage_indices,
            "comments_policy": COMMENTS_POLICY,
        }

    return {
        "ok": True,
        "valid": True,
        "errors": [],
        "warnings": [],
        "summary": {
            "model": pipe.model if pipe is not None else pipeline_struct["model"],
            "method": "pipeline",
            "steps": [s.kind for s in pipe.enabled_steps()]
            if pipe is not None
            else [s["kind"] for s in pipeline_struct["steps"] if step_enabled(s)],
            "keys": sorted(parsed_yaml.keys()),
        },
        "refused": None,
        "compatibility": compat_dict,
        "pipeline": pipeline_struct,
        "suggested_order": suggested_order,
        "fixed_yaml": fixed_yaml,
        "stage_indices": stage_indices,
        "comments_policy": COMMENTS_POLICY,
    }

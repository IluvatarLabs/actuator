# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Catalog recipe metadata enrichment and in-process single/stages/steps validation helpers."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, as_refusal, refusal_record
from actuator.recipes.planner import extract_pipeline_doc, plan_pipeline_document, step_enabled
from actuator.server.routes import MAX_VALIDATE_SOURCE_YAML_BYTES, host_for_machine
from actuator.server.routes._recipes_preview import _merge_compat_reports, _shown_compatibility


def _pipeline_hardware_note(report: Any, recipe: Any, machine: Any) -> str | None:
    if not report.ok:
        blocking = [i for i in report.issues if i.state == "incompatible"]
        for issue in blocking:
            if issue.block == "export-mlx" or "Apple Silicon" in issue.message:
                return "Needs an Apple silicon Mac"
            if issue.code == "sm_unsupported" and machine.kind == "cuda":
                req_sm = issue.facts.get("required_sm") or issue.facts.get("min_sm")
                if (
                    (isinstance(req_sm, int) and req_sm >= 100)
                    or "SM 100" in issue.message
                    or "SM100" in issue.message
                ):
                    return "Needs an NVIDIA Blackwell GPU (SM100+)"
                return "Needs a newer NVIDIA graphics card"
            if (
                issue.code in ("sm_unsupported", "engine_unavailable")
                and any(t in issue.message for t in ("NVIDIA", "CUDA", "SM "))
                or issue.block == "export-torchao"
            ):
                return "Needs an NVIDIA graphics card"
        if blocking:
            return blocking[0].message
    if machine.kind != "cuda" and any(
        (st.get("kind") in ("export", "eval") and st.get("runtime") == "vllm")
        or st.get("kind") == "recover"
        for st in (recipe.get("stages") or () if isinstance(recipe, Mapping) else ())
        if isinstance(st, Mapping)
    ):
        return "Needs an NVIDIA graphics card"
    return None


def _catalog_hardware_info(yaml_path: str | None) -> tuple[bool, str | None]:
    if not yaml_path:
        return True, None
    import yaml

    from actuator.recipes import compat, hardware, stages
    from actuator.recipes.hardware import recipe_hardware_requirement
    from actuator.recipes.stages import (
        agent_tasks_refusal,
        is_pipeline_document,
        parse_pipeline_recipe,
    )
    from actuator.server.readiness import normalize_steps_enabled

    try:
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return True, None
    if not isinstance(raw, dict):
        return True, None
    if stages.is_stages_pipeline_document(raw):
        machine = hardware.detect()
        hos, harch = host_for_machine(machine)
        note = _pipeline_hardware_note(
            compat.validate_sequence(
                raw, machine=machine, allow_hub=False, host_os=hos, host_arch=harch
            ),
            raw,
            machine,
        )
        return (note is None), note
    if is_pipeline_document(raw):
        norm = normalize_steps_enabled(raw)
        if agent_tasks_refusal(norm) is not None:
            return False, "Needs a Linux computer with Docker"
        machine = hardware.detect()
        target: Any = norm
        with suppress(Exception):
            target = parse_pipeline_recipe(raw, source=yaml_path)
        report = compat.check_compatibility(target, hardware=machine)
        if not report.ok:
            cuda_codes = {
                "cuda_harness_grpo_requires_cuda",
                "hardware_kernel_unsupported",
                "multi_gpu_distill_requires_two_gpus",
            }
            if machine.kind != "cuda" and any(f.code in cuda_codes for f in report.incompatible):
                return False, "Needs an NVIDIA graphics card"
            return False, report.incompatible[0].message.rstrip(
                "."
            ) or "Not compatible with this computer's hardware"
        for step in raw.get("steps") or ():
            if (
                isinstance(step, dict)
                and step_enabled(step)
                and isinstance(step.get("recipe"), dict)
            ):
                note = recipe_hardware_requirement(step["recipe"])
                if note is not None:
                    return False, note
        return True, None
    note = recipe_hardware_requirement(raw)
    return (note is None), note


def _catalog_steps(yaml_path: str | None) -> dict[str, Any] | None:
    if not yaml_path:
        return None
    import yaml

    from actuator.recipes import stages

    try:
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    if (
        not isinstance(raw, Mapping)
        or stages.is_stages_pipeline_document(raw)
        or not isinstance(raw.get("steps"), list)
    ):
        return None
    return extract_pipeline_doc(raw)


def _catalog_stages(yaml_path: str | None) -> list[dict[str, Any]] | None:
    if not yaml_path:
        return None
    import yaml

    from actuator.recipes import stages

    try:
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    if not stages.is_stages_pipeline_document(raw) or not isinstance(raw.get("stages"), list):
        return None
    return [
        {"kind": str(s.get("kind") or ""), "config": {k: v for k, v in s.items() if k != "kind"}}
        for s in raw["stages"]
        if isinstance(s, dict)
    ]


def _catalog_defaults(yaml_path: str | None) -> dict[str, Any]:
    if not yaml_path:
        return {}
    import yaml

    try:
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    tf = raw.get("transform")
    if isinstance(tf, dict):
        for k in ("dataset", "environment", "reward"):
            if isinstance(tf.get(k), str) and tf[k].strip():
                out[k] = tf[k].strip()
        if "environment" in out:
            out.setdefault("dataset", out["environment"])
        emb = tf.get("embed")
        if isinstance(emb, dict):
            if isinstance(emb.get("loss"), str) and emb["loss"].strip():
                out["embed_loss"] = emb["loss"].strip()
            if isinstance(emb.get("matryoshka_dims"), list) and emb["matryoshka_dims"]:
                out["matryoshka_dims"] = ",".join(
                    str(int(d)) for d in emb["matryoshka_dims"] if isinstance(d, int)
                )
            if isinstance(emb.get("mini_batch_size"), int):
                out["embed_mini_batch"] = int(emb["mini_batch_size"])
    lora = raw.get("lora")
    if isinstance(lora, dict):
        if isinstance(lora.get("r"), int):
            out["lora_r"] = int(lora["r"])
        if isinstance(lora.get("alpha"), int):
            out["lora_alpha"] = int(lora["alpha"])
    if isinstance(raw.get("quantization"), str) and raw["quantization"].strip():
        out["quantization"] = raw["quantization"].strip()
    return out


def _harness_preset(yaml_path: str | None) -> dict[str, Any] | None:
    if not yaml_path:
        return None
    import yaml

    from actuator.server.readiness import frozen_pipeline

    try:
        doc = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("steps"), list):
        return None
    steps = [s for s in doc["steps"] if isinstance(s, dict) and step_enabled(s)]
    kinds = [str(s.get("kind") or "") for s in steps]
    if kinds.count("harness_adapter") > 1 or {"super_adapter", "lora_soup"} & set(kinds):
        return None
    cfg = lambda s: s.get("config") if isinstance(s.get("config"), dict) else {}
    preset: dict[str, Any] = {"coopt": None, "harness_opt": None, "reflection_model": None}
    if "coopt" in kinds:
        s = steps[kinds.index("coopt")]
        preset.update(
            coopt="alternating",
            harness_opt=str(cfg(s).get("harness_engine") or "gepa"),
            reflection_model=cfg(s).get("reflection_model"),
        )
    elif "harness_refine" in kinds:
        s = steps[kinds.index("harness_refine")]
        preset.update(
            harness_opt=str(cfg(s).get("engine") or "gepa"),
            reflection_model=cfg(s).get("reflection_model"),
        )
    elif "harness_adapter" not in kinds:
        return None
    ds = next((cfg(s)["dataset"] for s in steps if isinstance(cfg(s).get("dataset"), str)), None)
    har = doc.get("harness") or next(
        (cfg(s)["harness"] for s in steps if isinstance(cfg(s).get("harness"), str)), None
    )
    if not isinstance(ds, str) or not isinstance(har, str):
        return None
    preset.update(
        harness=har,
        source_hub=ds,
        guard=any(cfg(s).get("guard") is True for s in steps),
        model=doc.get("model") if isinstance(doc.get("model"), str) else None,
    )
    if not isinstance(preset["reflection_model"], str):
        preset["reflection_model"] = (
            doc.get("reflection_model") if isinstance(doc.get("reflection_model"), str) else None
        )
    preset["exact"] = preset["harness_opt"] is not None and frozen_pipeline(doc)
    return preset


def _with_reflection(doc: dict[str, Any], model: Any, base: Any) -> dict[str, Any]:
    rm = model.strip() if isinstance(model, str) and model.strip() else None
    rb = base.strip() if isinstance(base, str) and base.strip() else None
    if not (rm or rb) or not isinstance(doc.get("steps"), list):
        return doc
    steps = []
    for s in doc["steps"]:
        if isinstance(s, dict) and s.get("kind") in (
            "harness_refine",
            "coopt",
            "trace_repair",
            "skillopt_sleep",
        ):
            c = dict(s.get("config") or {}) if isinstance(s.get("config") or {}, dict) else {}
            if rm:
                c["reflection_model"] = rm
                if not rb:
                    c.pop("reflection_api_base", None)
            if rb:
                c["reflection_api_base"] = rb
            s = {**s, "config": c}
        steps.append(s)
    return {**doc, "steps": steps}


def _is_catalog_recipe_path(path: Path) -> bool:
    from actuator.recipes.catalog import catalog_root

    try:
        return path.resolve(strict=True).is_relative_to(catalog_root().resolve(strict=True))
    except (ActuatorRefusal, OSError):
        return False


def _validate_stages_doc(
    parsed: dict[str, Any], body: dict[str, Any], bounded_yaml: str | None
) -> dict[str, Any]:
    from actuator.recipes import compat, hardware, stages

    as_run = any(k in body for k in ("model", "data", "eval_data"))
    overrides: dict[str, Any] = {}
    if as_run:
        from actuator.server.jobs import resolve_examples

        given = {k: body.get(k) for k in ("model", "data", "eval_data")}
        resolve_examples(given)
        for k, field in (
            ("model", "model"),
            ("data", "calibration_data"),
            ("eval_data", "eval_data"),
        ):
            val = given.get(k)
            if val is not None and not isinstance(val, str):
                raise ActuatorRefusal(f"{k} must be a path or identifier string")
            if isinstance(val, str) and val.strip():
                overrides[field] = val.strip()
    eff = {**parsed, **overrides} if overrides else parsed
    try:
        pr = stages.load_pipeline_document(eff)
    except ActuatorRefusal as exc:
        raise ActuatorRefusal(
            str(exc),
            code=exc.code or "refused",
            facts={**exc.facts, "valid": False, "compat_state": "incompatible"},
            remedies=exc.remedies,
        ) from None
    export_anyway = body.get("export_anyway")
    if export_anyway is not None and not isinstance(export_anyway, bool):
        raise ActuatorRefusal("export_anyway must be true or false")
    machine = hardware.detect()
    hos, harch = host_for_machine(machine)
    report = compat.validate_sequence(
        eff,
        machine=machine,
        allow_hub=as_run,
        host_os=hos,
        host_arch=harch,
        require_data=as_run,
        export_anyway=bool(export_anyway),
    )
    stages_list = [
        {
            "index": i,
            "kind": s.get("kind"),
            **({"runtime": s.get("runtime")} if s.get("kind") == "export" else {}),
            "label": f"export:{s.get('runtime')}"
            if s.get("kind") == "export"
            else str(s.get("kind") or ""),
        }
        for i, s in enumerate(eff.get("stages") or (), start=1)
        if isinstance(s, Mapping)
    ]
    issues = [i.as_dict() for i in report.issues]
    if not report.ok:
        try:
            report.raise_if_incompatible()
        except ActuatorRefusal as exc:
            raise ActuatorRefusal(
                str(exc),
                code=exc.code or "refused",
                facts={
                    **exc.facts,
                    "valid": False,
                    "compat_state": report.state,
                    "stages": stages_list,
                    "issues": issues,
                    **({"source_yaml": bounded_yaml} if bounded_yaml is not None else {}),
                },
                remedies=exc.remedies,
            ) from None
    return {
        "ok": True,
        "valid": True,
        "errors": [],
        "warnings": [f"[{i.block}] {i.message}" for i in report.issues if i.state == "degraded"],
        "compat_state": report.state,
        "issues": issues,
        "stages": stages_list,
        "summary": {
            "kind": "pipeline",
            "name": pr.name,
            "model": pr.model,
            "method": "pipeline",
            "stages": [s["label"] for s in stages_list],
            "keys": sorted(parsed.keys()),
        },
        "refused": None,
        "source_yaml": bounded_yaml,
    }


def _validate_single_doc(
    parsed: dict[str, Any], source_label: str, bounded_yaml: str | None
) -> dict[str, Any]:
    from actuator.cli._main import PROCESSOR_NOTE, _processor_note
    from actuator.recipes import compat, hardware
    from actuator.recipes.hardware import detect, hardware_recipe_refusal
    from actuator.recipes.pipeline import _compat_advisory_lines, validate_document
    from actuator.recipes.schema import parse_recipe

    warnings: list[str] = []
    recipe = parse_recipe(parsed, source=source_label)
    compat_r = compat.check_compatibility(recipe, hardware=detect())
    compat_d = compat_r.to_dict()
    _, report = validate_document(recipe)
    if report is not None and hasattr(report, "warnings"):
        warnings.extend(str(w) for w in getattr(report, "warnings", ()))
    found = (getattr(report, "compatibility", None) or {}).get("findings") or []
    said_init = [
        t for f in found for t in (f.get("message"), f.get("plain")) if isinstance(t, str) and t
    ]
    warnings = [w for w in warnings if not any(t in w for t in said_init)]
    if report is not None and not getattr(report, "ok", True):
        errs = [str(e) for e in getattr(report, "errors", ())] or ["Validation failed."]
        return {
            "ok": False,
            "valid": False,
            "errors": errs,
            "warnings": warnings,
            "summary": None,
            "refused": refusal_record(ActuatorRefusal(errs[0])),
            "compatibility": compat_d,
            "source_yaml": bounded_yaml,
        }
    hw_ref = hardware_recipe_refusal(recipe)
    if hw_ref is not None:
        return {
            "ok": False,
            "valid": False,
            "errors": [str(hw_ref)],
            "warnings": warnings,
            "summary": None,
            "refused": refusal_record(hw_ref),
            "compatibility": compat_d,
            "source_yaml": bounded_yaml,
        }
    if not compat_r.ok:
        errs = [f.message for f in compat_r.incompatible]
        return {
            "ok": False,
            "valid": False,
            "errors": errs,
            "warnings": warnings,
            "summary": None,
            "refused": refusal_record(ActuatorRefusal(errs[0])),
            "compatibility": compat_d,
            "source_yaml": bounded_yaml,
        }

    warnings.extend(n for n in _processor_note(recipe) if n != PROCESSOR_NOTE)
    said = {*(f.message for f in compat_r.findings), *_compat_advisory_lines(compat_r)}
    val_rc = getattr(compat, "validate_recipe_compatibility", None)
    rc_dict = None
    if callable(val_rc):
        rc_rep = val_rc(
            recipe,
            host_kind=hardware.detect().kind,
            allow_custom_runtime=bool(
                getattr(getattr(recipe, "export", None), "allow_custom_runtime", False)
            ),
        )
        said.update(f.message for f in rc_rep.findings)
        rc_dict = rc_rep.as_dict()
    merged = _merge_compat_reports(compat_d, rc_dict)
    shown = _shown_compatibility(recipe)
    if merged is not None:
        seen_m = {
            str(i.get("message") or "") for i in merged.get("findings", ()) if isinstance(i, dict)
        }
        mf = list(merged.get("findings", ()))
        for item in shown.get("findings", ()):
            msg = str(item.get("message") or "")
            if msg not in seen_m:
                mf.append(item)
                if msg:
                    seen_m.add(msg)
        merged = {**merged, "findings": mf}
        said.update(seen_m)
    else:
        merged = shown
    raw_tf = parsed.get("transform")
    return {
        "ok": True,
        "valid": True,
        "errors": [],
        "warnings": [w for w in warnings if w not in said],
        "summary": {
            "model": getattr(recipe, "model", None) or parsed.get("model"),
            "method": getattr(getattr(recipe, "transform", None), "kind", None)
            or (raw_tf.get("kind") if isinstance(raw_tf, dict) else None),
            "keys": sorted(parsed.keys()),
        },
        "refused": None,
        "compatibility": merged,
        "source_yaml": bounded_yaml,
    }


def validate_in_process(body: dict[str, Any]) -> dict[str, Any]:
    """Validate single-stage, linear ``stages:``, or ``steps:`` YAML via Core planner."""
    import yaml

    from actuator.recipes import stages
    from actuator.recipes.stages import (
        AGENT_TASKS_PLATFORM_CODE,
        CompatFinding,
        agent_tasks_refusal,
    )
    from actuator.server.readiness import (
        _is_container_task_step,
        normalize_steps_enabled,
        pipeline_needs,
        readiness,
    )

    st = body.get("source_text")
    sp = body.get("source_path")
    cid = body.get("recipe")
    if sum(x is not None for x in (st, sp, cid)) != 1:
        raise ActuatorRefusal("give exactly one of source_text, source_path or recipe to validate")
    if cid is not None:
        from actuator.server.jobs import _validate_pipeline_recipe_source

        sp = _validate_pipeline_recipe_source(cid)
    res_sp: Path | None = None
    if sp is not None:
        p = Path(str(sp)).expanduser()
        if not p.is_file():
            raise ActuatorRefusal(f"source_path {sp!r} is not a file this server can read")
        raw_text = p.read_text(encoding="utf-8")
        res_sp = p
        src_label = str(p.resolve())
    else:
        if not isinstance(st, str):
            raise ActuatorRefusal("source_text must be a YAML string")
        raw_text = st
        src_label = "<recipe.yaml>"

    try:
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        if res_sp is not None and not _is_catalog_recipe_path(res_sp):
            mark = getattr(exc, "problem_mark", None)
            msg = (
                "Invalid YAML syntax"
                f"{f' at line {mark.line + 1}, column {mark.column + 1}' if mark else ''}."
            )
        else:
            msg = f"Invalid YAML syntax: {exc}"
        raise ActuatorRefusal(msg, code="refused", facts={"valid": False, "error": msg}) from None

    if not isinstance(parsed, dict):
        msg = "Recipe YAML must be a mapping (key: value object) at the top level."
        return {
            "ok": False,
            "valid": False,
            "errors": [msg],
            "warnings": [],
            "summary": None,
            "refused": refusal_record(ActuatorRefusal(msg)),
            "compatibility": None,
            "readiness": None,
            "pipeline": None,
            "suggested_order": None,
            "stage_indices": None,
            "source_yaml": None,
        }

    bounded_yaml = (
        raw_text
        if (
            res_sp is not None
            and _is_catalog_recipe_path(res_sp)
            and len(raw_text.encode("utf-8")) <= MAX_VALIDATE_SOURCE_YAML_BYTES
        )
        else None
    )
    if stages.is_stages_pipeline_document(parsed):
        out = _validate_stages_doc(parsed, body, bounded_yaml)
    elif stages.is_pipeline_document(parsed):
        with_refl = _with_reflection(
            parsed, body.get("reflection_model"), body.get("reflection_api_base")
        )
        norm = normalize_steps_enabled(with_refl)
        ready = readiness(pipeline_needs(norm))
        plat_ref = agent_tasks_refusal(norm)
        extra: list[CompatFinding] = []
        if plat_ref is not None:
            top_h = with_refl.get("harness")
            c_steps = [
                s
                for s in (with_refl.get("steps") or ())
                if isinstance(s, Mapping)
                and step_enabled(s)
                and _is_container_task_step(s, top_harness=top_h)
            ]
            extra.append(
                CompatFinding(
                    level="incompatible",
                    code=AGENT_TASKS_PLATFORM_CODE,
                    block_a=str(c_steps[0].get("kind") or "agent_tasks")
                    if c_steps
                    else "agent_tasks",
                    block_b="platform",
                    stage_ids=tuple(
                        str(s.get("id") or "") for s in c_steps if str(s.get("id") or "")
                    ),
                    message=str(plat_ref),
                    remedy=(
                        "Run agent-task container steps on Linux with Docker Engine 28.0 or newer."
                    ),
                )
            )
        out = plan_pipeline_document(
            with_refl,
            source_label=src_label,
            raw_yaml=raw_text,
            check_task_sets=(plat_ref is None),
            extra_findings=extra,
            platform_refusal=plat_ref,
        )
        out["readiness"] = ready
        out["source_yaml"] = bounded_yaml
    else:
        try:
            out = _validate_single_doc(parsed, src_label, bounded_yaml)
        except ActuatorRefusal as exc:
            out = {
                "ok": False,
                "valid": False,
                "errors": [str(exc)],
                "warnings": [],
                "summary": None,
                "refused": refusal_record(exc),
                "compatibility": None,
                "source_yaml": bounded_yaml,
            }
        except Exception as exc:
            ref = as_refusal(exc) or ActuatorRefusal(f"{type(exc).__name__}: {exc}")
            out = {
                "ok": False,
                "valid": False,
                "errors": [str(ref)],
                "warnings": [],
                "summary": None,
                "refused": refusal_record(ref),
                "compatibility": None,
                "source_yaml": bounded_yaml,
            }

    for k in ("readiness", "pipeline", "suggested_order", "stage_indices", "source_yaml"):
        out.setdefault(k, None)
    return out

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Pipeline (``steps:`` & linear ``stages:``), harness patch/bundle, conversion, and job summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from actuator.server.summary._pipeline_convert import (
    CHECKS as CHECKS,
    CONVERT_CHECKPOINTS as CONVERT_CHECKPOINTS,
    CONVERT_CHECKS as CONVERT_CHECKS,
    CONVERT_PROGRESS as CONVERT_PROGRESS,
    GATES as GATES,
    OPTIONAL_KERNELS as OPTIONAL_KERNELS,
    OWN_REPORTS as OWN_REPORTS,
    _blocks as _blocks,
    _check_passed as _check_passed,
    _convert_args as _convert_args,
    _convert_blocked as _convert_blocked,
    _convert_ended as _convert_ended,
    _convert_plan as _convert_plan,
    _convert_saved as _convert_saved,
    _convert_where as _convert_where,
    _epoch as _epoch,
    _json_cache as _json_cache,
    _kernels_here as _kernels_here,
    _read_json as _read_json,
    _summarize_convert,
    convert_gates as convert_gates,
    convert_outcome,
    convert_place as convert_place,
    convert_resumable as convert_resumable,
)
from actuator.server.summary._pipeline_harness import (
    _LINK_REPARSE_TAGS as _LINK_REPARSE_TAGS,
    _UNSEALED_PATCH_REASON as _UNSEALED_PATCH_REASON,
    _check_patch_manifests as _check_patch_manifests,
    _check_patch_receipt_evidence as _check_patch_receipt_evidence,
    _collect_bundle_files as _collect_bundle_files,
    _dir_size_bytes as _dir_size_bytes,
    _inspect_harness_patch_dir as _inspect_harness_patch_dir,
    _is_symlink_stat as _is_symlink_stat,
    _read_bounded_text as _read_bounded_text,
    _reasoning_pair as _reasoning_pair,
    _reasoning_warning as _reasoning_warning,
    _resolve_patch_meta_diff as _resolve_patch_meta_diff,
    _scan_harness_patch_files as _scan_harness_patch_files,
    _sha256_regular_file as _sha256_regular_file,
    _trained_reasoning as _trained_reasoning,
    harness_artifact_info,
    verify_harness_patch_dir as verify_harness_patch_dir,
)
from actuator.server.summary._verdict import (
    METRICS,
    PHASES,
    PIPELINE_STEPS_FILE,
    _attach_coopt_attribution,
    _harness_outcome,
    _has_diff_file,
    _pipeline_receipt,
    _read_json_file,
    _step_of,
    artifact,
    ended,
    progress,
    resume_from,
    stopped_at,
    verified,
)

QUANTIZED = "quantized.json"
_LOADABLE = ("hf-16bit", "peft-adapter")
_STAGE_STATES = {"started": "running", "done": "done", "failed": "failed"}


def pipeline_steps(
    report: Path, facts: dict[str, Any] | None = None
) -> list[dict[str, Any]] | None:
    """Ordered step execution summaries for a multi-step ``steps:`` pipeline run, or ``None``."""
    if facts is not None and facts.get("ok") is False:
        return None
    if facts is not None and isinstance(facts.get("pipeline_steps"), list):
        return facts["pipeline_steps"]
    steps_file = report / PIPELINE_STEPS_FILE
    if steps_file.is_file():
        raw = _read_json_file(steps_file)
        items_src = (
            raw if isinstance(raw, list) else (raw.get("steps") if isinstance(raw, dict) else None)
        )
        if isinstance(items_src, list):
            items = [dict(item) for item in items_src if isinstance(item, dict)]
            if items:
                return items
    steps_dir = report / "steps"
    if not steps_dir.is_dir():
        return None
    discovered: list[tuple[float, dict[str, Any]]] = []
    for entry in steps_dir.iterdir():
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        result_file = entry / "step_result.json"
        if result_file.is_file():
            raw = _read_json_file(result_file)
            if isinstance(raw, dict):
                discovered.append((result_file.stat().st_mtime, dict(raw)))
                continue
        receipt_file = entry / "receipt.json"
        if receipt_file.is_file():
            raw = _read_json_file(receipt_file)
            kind = (
                (raw.get("run") or {}).get("transform") if isinstance(raw, dict) else None
            ) or "step"
            discovered.append(
                (
                    receipt_file.stat().st_mtime,
                    {
                        "step_id": entry.name,
                        "kind": str(kind),
                        "status": "ok",
                        "artifact_kind": None,
                        "artifact_path": None,
                        "receipt_path": str(receipt_file),
                        "metrics": {},
                        "elapsed_s": 0.0,
                    },
                )
            )
        elif (entry / METRICS).is_file() or (entry / PHASES).is_file():
            discovered.append(
                (
                    entry.stat().st_mtime,
                    {
                        "step_id": entry.name,
                        "kind": "step",
                        "status": "running",
                        "artifact_kind": None,
                        "artifact_path": None,
                        "receipt_path": None,
                        "metrics": {},
                        "elapsed_s": 0.0,
                    },
                )
            )
    if not discovered:
        return None
    discovered.sort(key=lambda pair: pair[0])
    return [item for _, item in discovered]


def completed_pipeline_steps(report: Path) -> list[dict[str, Any]]:
    done: list[dict[str, Any]] = []
    for step in pipeline_steps(report) or ():
        if step.get("status") == "ok" or (
            isinstance(rp := step.get("receipt_path"), str) and Path(rp).is_file()
        ):
            done.append(step)
    return done


def _inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
    except (OSError, ValueError):
        return False
    return True


def pipeline_model(report: Path) -> tuple[Path, bool] | None:
    """Resolve the loadable model checkpoint kept by a completed ``stages:`` pipeline."""
    document = _pipeline_receipt(report)
    if document is None:
        return None
    facts = verified(report)
    if (not facts) or (not facts.get("ok")):
        return None

    def loadable(raw: Any) -> Path | None:
        if not isinstance(raw, str) or not raw:
            return None
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = report / candidate
        if candidate.is_dir() and (
            (candidate / "config.json").is_file() or (candidate / "adapter_config.json").is_file()
        ):
            return candidate
        return None

    final = loadable(document.get("final_artifact"))
    if final is not None and document.get("final_artifact_kind") in _LOADABLE:
        return final, False
    reference = loadable(document.get("reference_16bit"))
    if reference is not None and _inside(reference, report):
        return reference, False
    return None


def pipeline_artifact(report: Path) -> dict[str, Any] | None:
    """Resolve a completed pipeline's ``final_artifact`` path, kind, and byte size."""
    facts = verified(report)
    if not facts or not facts.get("ok"):
        return None
    raw: Any = None
    kind: Any = None
    document = _pipeline_receipt(report)
    if document is not None:
        raw = document.get("final_artifact")
        kind = document.get("final_artifact_kind")
    else:
        rec = _read_json_file(report / "receipt.json")
        if isinstance(rec, dict) and isinstance(rec.get("pipeline_steps"), list):
            exp = rec.get("export") if isinstance(rec.get("export"), dict) else {}
            cand_kind = rec.get("artifact_kind") or exp.get("mode")
            if (
                exp.get("performed")
                and not exp.get("blocked")
                and cand_kind not in ("bundle", "harness_patch")
            ):
                raw = exp.get("path")
                kind = cand_kind
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = report / path
    try:
        if path.is_file():
            size = path.stat().st_size
        elif path.is_dir():
            size = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
        else:
            return None
    except OSError:
        return None
    return {"path": str(path), "kind": kind if isinstance(kind, str) else None, "size_bytes": size}


def _phase_states(report: Path) -> dict[str, str]:
    from actuator.data.jsonl import iter_jsonl_lines

    states: dict[str, str] = {}
    try:
        lines = list(
            iter_jsonl_lines((report / PHASES).read_text(encoding="utf-8", errors="replace"))
        )
    except OSError:
        return states
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("phase"), str):
            states[row["phase"]] = str(row.get("state") or "")
    return states


def _stage_receipt(stage_dir: Path) -> dict[str, Any]:
    from actuator.audit.evidence import digest_problems

    path = stage_dir / "stage_receipt.json"
    if not path.is_file() or digest_problems(path):
        return {}
    doc = _read_json_file(path)
    return doc if isinstance(doc, dict) else {}


def _steps_plan(report: Path, document: dict[str, Any], *, running: bool) -> dict[str, Any]:
    from actuator.server.readiness import step_enabled

    rec = _read_json_file(report / "receipt.json")
    rec_doc = rec if isinstance(rec, dict) else {}
    live_steps = (
        rec_doc.get("pipeline_steps")
        if isinstance(rec_doc.get("pipeline_steps"), list)
        else (pipeline_steps(report) or [])
    )
    by_id = {
        str(s.get("step_id")): s for s in live_steps if isinstance(s, dict) and s.get("step_id")
    }
    resumed_ids = {
        str(s.get("name"))
        for s in (rec_doc.get("stages") or ())
        if isinstance(s, dict) and s.get("status") == "resumed"
    }
    state_map = {
        "ok": "done",
        "running": "running" if running else "stopped",
        "failed": "failed",
        "stopped": "stopped",
        "skipped": "stopped",
        "resumed": "resumed",
    }
    stages: list[dict[str, Any]] = []
    for step in document["steps"]:
        if not isinstance(step, dict) or not step_enabled(step):
            continue
        index = len(stages) + 1
        kind = str(step.get("kind") or "")
        stage_id = str(step.get("id") or f"{index:02d}-{kind}")
        record = by_id.get(stage_id, {})
        state = (
            "resumed"
            if stage_id in resumed_ids
            else state_map.get(str(record.get("status") or "").strip().lower(), "waiting")
        )
        output = record.get("artifact_path")
        stages.append(
            {
                "index": index,
                "stage_id": stage_id,
                "kind": kind,
                "config": dict(step["config"]) if isinstance(step.get("config"), dict) else {},
                "state": state,
                "output_artifact": output if isinstance(output, str) else None,
                "artifact_kind": record.get("artifact_kind"),
            }
        )
    exp = rec_doc.get("export") if isinstance(rec_doc.get("export"), dict) else {}
    run_meta = document.get("run") if isinstance(document.get("run"), dict) else {}
    return {
        "name": document.get("name") or run_meta.get("id"),
        "model": document.get("model"),
        "calibration_data": document.get("calibration_data"),
        "eval_data": document.get("eval_data"),
        "stages": stages,
        "final_artifact": exp.get("path")
        if exp.get("performed")
        else rec_doc.get("final_artifact"),
        "final_artifact_kind": rec_doc.get("artifact_kind")
        or exp.get("mode")
        or rec_doc.get("final_artifact_kind"),
    }


def pipeline_plan(report: Path, *, running: bool) -> dict[str, Any] | None:
    """Planned stages from ``pipeline.yaml`` / ``steps_pipeline.yaml`` with live/sealed states."""
    import yaml

    written = next(
        (report / n for n in ("pipeline.yaml", "steps_pipeline.yaml") if (report / n).is_file()),
        None,
    )
    if written is None:
        return None
    try:
        document = yaml.safe_load(written.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(document, dict):
        return None
    if isinstance(document.get("steps"), list):
        return _steps_plan(report, document, running=running)
    if not isinstance(document.get("stages"), list):
        return None
    states = _phase_states(report)
    receipt = _pipeline_receipt(report) or {}
    sealed = {
        str(s.get("stage_id")): s for s in (receipt.get("stages") or ()) if isinstance(s, dict)
    }
    stages: list[dict[str, Any]] = []
    for index, stage in enumerate(document["stages"], start=1):
        if not isinstance(stage, dict):
            continue
        kind = str(stage.get("kind") or "")
        stage_id = f"{index:02d}-{kind}"
        record = sealed.get(stage_id) or _stage_receipt(report / stage_id)
        state = _STAGE_STATES.get(states.get(stage_id, ""), "waiting")
        if record.get("status") == "resumed":
            state = "resumed"
        elif record:
            state = "done"
        elif state == "running" and not running:
            state = "stopped"
        output = record.get("output_artifact")
        stages.append(
            {
                "index": index,
                "stage_id": stage_id,
                "kind": kind,
                "config": {k: v for k, v in stage.items() if k != "kind"},
                "state": state,
                "output_artifact": output if isinstance(output, str) else None,
                "artifact_kind": record.get("artifact_kind"),
            }
        )
    return {
        "name": document.get("name"),
        "model": document.get("model"),
        "calibration_data": document.get("calibration_data"),
        "eval_data": document.get("eval_data"),
        "stages": stages,
        "final_artifact": receipt.get("final_artifact"),
        "final_artifact_kind": receipt.get("final_artifact_kind"),
    }


def _stage_quantized_path(report: Path, stage_id: str, output_artifact: Any) -> Path | None:
    direct = report / stage_id / QUANTIZED
    if direct.is_file():
        return direct
    if isinstance(output_artifact, str) and output_artifact:
        made = Path(output_artifact).expanduser()
        if not made.is_absolute():
            made = report / made
        candidate = made if made.name == QUANTIZED else made / QUANTIZED
        if candidate.is_file():
            return candidate
    return None


def _is_pipeline_dir(report: Path) -> bool:
    return (
        any(
            (report / n).is_file()
            for n in (PIPELINE_STEPS_FILE, "pipeline.yaml", "steps_pipeline.yaml")
        )
        or (report / "steps").is_dir()
        or any(p.is_dir() for p in report.glob("[0-9][0-9]-*"))
    )


def _verified_parent_receipt(
    report: Path, *, running: bool | None = None
) -> tuple[bool, dict[str, Any] | None]:
    if not (report / "receipt.json").is_file():
        if not _is_pipeline_dir(report):
            return True, None
        if running is False or (report / "refused.txt").is_file():
            return False, None
        if running is True:
            return True, None
        steps = pipeline_steps(report)
        if steps:
            return any(
                str(s.get("status") or "").strip().lower() in ("running", "pending") for s in steps
            ), None
        return any(st == "started" for st in _phase_states(report).values()), None
    pdoc = _pipeline_receipt(report)
    if pdoc is not None:
        from actuator.cli._main import verify_pipeline_receipt

        return (False, None) if verify_pipeline_receipt(report, pdoc) else (True, pdoc)
    from actuator.audit.receipt import read_receipt, verify_receipt

    try:
        doc = read_receipt(report)
        return (False, None) if verify_receipt(report, doc)[1] else (True, doc)
    except Exception:
        return False, None


def quantized(report: Path, *, running: bool | None = None) -> dict[str, Any] | None:
    """Read and digest-check ``quantized.json`` from ``report`` or its latest pipeline stage."""
    from actuator.audit.evidence import digest_problems

    ok, parent = _verified_parent_receipt(report, running=running)
    if not ok:
        return None
    found: tuple[Path, str | None] | None = (
        (report / QUANTIZED, None) if (report / QUANTIZED).is_file() else None
    )
    if found is None and parent is not None and parent.get("schema") == "actuator.pipeline/v1":
        for stage in reversed(parent.get("stages") or ()):
            if isinstance(stage, dict) and isinstance(stage.get("stage_id"), str):
                candidate = _stage_quantized_path(
                    report, stage["stage_id"], stage.get("output_artifact")
                )
                if (candidate) is not None:
                    found = (candidate, stage["stage_id"])
                    break
    if found is None:
        steps = (
            parent["pipeline_steps"]
            if isinstance(parent, dict) and isinstance(parent.get("pipeline_steps"), list)
            else pipeline_steps(report)
        )
        if steps:
            for step in reversed(steps):
                sid = step.get("step_id")
                if isinstance(sid, str):
                    candidate = _stage_quantized_path(
                        report, f"steps/{sid}", step.get("artifact_path")
                    )
                    if (candidate) is not None:
                        found = (candidate, sid)
                        break
    if found is None:
        for stage_dir in sorted(
            (p for p in report.glob("[0-9][0-9]-*") if p.is_dir()), reverse=True
        ):
            rec = _stage_receipt(stage_dir)
            candidate = _stage_quantized_path(report, stage_dir.name, rec.get("output_artifact"))
            if (candidate) is not None:
                found = (candidate, stage_dir.name)
                break
    if found is None:
        return None
    path, stage = found
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"integrity_problems": [f"{path.name}: unreadable ({exc})"], "stage": stage}
    if not isinstance(document, dict):
        return {"integrity_problems": [f"{path.name}: holds no object"], "stage": stage}
    return {**document, "integrity_problems": digest_problems(path), "stage": stage}


def kept(job: dict[str, Any]) -> tuple[Path, bool] | None:
    """Resolve ``(folder, held)`` for the model a finished job kept, or ``None``."""
    if job.get("status") != "finished":
        return None
    from actuator.actuators.quantize import kept_model

    report = Path(job["report"])
    kind = job.get("kind")
    if kind == "convert":
        found = kept_model(report)
        if found is None:
            return None
        outcome, _, _ = convert_outcome(report, job=job)
        return (found[0], outcome != "passed")
    if kind == "steer":
        found = kept_model(report)
        if found is not None:
            return found[0], False
        for sub_name, marker in (("merged", "config.json"), ("adapter", "adapter_config.json")):
            if ((sub := report / sub_name) / marker).is_file():
                return sub, False
        for steer_dir in (report, report / "steering"):
            if (steer_dir / "steering.safetensors").is_file() and (
                steer_dir / "steering.json"
            ).is_file():
                return steer_dir, False
        return None
    if kind == "abliterate":
        found = kept_model(report)
        if found is not None and found[1] and (found[0] / "surgery.json").is_file():
            if not (report / "receipt.json").is_file():
                return found[0], False
            doc = _read_json_file(report / "receipt.json")
            exported = (doc.get("export") if isinstance(doc, dict) else None) or {}
            if exported.get("blocked") is False and not exported.get("path"):
                return found[0], False
        return found
    if kind in ("compress-rotate", "compress-prune", "compress-recover"):
        if (report / "config.json").is_file() or (report / "adapter_config.json").is_file():
            return report, False
        return kept_model(report)
    if kind in ("pipeline", "resume") and _pipeline_receipt(report) is not None:
        return pipeline_model(report)
    if kind != "search":
        found = kept_model(report)
        if found is not None:
            return found
        bundle_adapter = report / "bundle" / "adapter"
        if (bundle_adapter / "adapter_config.json").is_file():
            doc = _read_json_file(report / "receipt.json")
            held = bool(
                isinstance(doc, dict)
                and (
                    (doc.get("ship_gate") or {}).get("blocks_export")
                    or (doc.get("export") or {}).get("blocked")
                )
            )
            return bundle_adapter, held
        return None
    try:
        document = json.loads((report / "search.json").read_text(encoding="utf-8"))
        chosen = ((document.get("chosen") or {}).get("artifact") or {}).get("path")
    except (OSError, ValueError, AttributeError):
        return None
    folder = report / chosen if isinstance(chosen, str) and chosen else None
    found = kept_model(folder.parent) if folder is not None and folder.is_dir() else None
    return found if found is not None and found[0].name == folder.name else None


def _delivery_artifact(
    report: Path,
    kind: str | None,
    how: str | None,
    *,
    facts: dict[str, Any] | None,
    h_info: dict[str, Any] | None,
    art_kind: str | None,
) -> dict[str, Any] | None:
    if kind == "export" and how == "completed":
        return artifact(report)
    if how not in ("completed", "stopped"):
        return None
    if kind in ("pipeline", "resume"):
        made = pipeline_artifact(report)
        if made is not None:
            return {"path": made["path"], "size_bytes": made["size_bytes"]}
    if not (facts and facts.get("ok") is True and h_info and h_info.get("verified") is True):
        return None
    bundle_dir = report / "bundle"
    patch_dir = report / "harness_patch"
    has_bundle = bundle_dir.exists() and not bundle_dir.is_symlink()
    has_patch = patch_dir.exists() and not patch_dir.is_symlink()
    if not (art_kind in ("bundle", "harness_patch") or has_bundle or has_patch):
        return None
    use_bundle = has_bundle and (
        art_kind == "bundle" or (bundle_dir / "bundle_manifest.json").exists() or not has_patch
    )
    target = bundle_dir if use_bundle else (patch_dir if has_patch else None)
    if target is None:
        return None
    try:
        size = sum(
            p.stat().st_size for p in target.rglob("*") if p.is_file() and not p.is_symlink()
        )
    except OSError:
        return None
    return {"path": str(target), "size_bytes": size}


def _resolve_harness_fields(
    report: Path, how: str | None, facts: dict[str, Any] | None, has_model: bool
) -> tuple[
    str | None,
    dict[str, Any] | None,
    dict[str, str] | None,
    int | None,
    str | None,
    dict[str, Any] | None,
]:
    outcome = facts["outcome"] if facts else None
    if facts is not None and facts.get("ok") is False:
        return outcome, None, None, None, None, None
    hv = facts.get("harness_verdict") if facts else None
    split_digests = facts.get("split_digests") if facts else None
    test_reads = facts.get("test_reads") if facts else None
    artifact_kind = facts.get("artifact_kind") if facts else None
    h_info: dict[str, Any] | None = None
    if how not in ("completed", "stopped"):
        return outcome, hv, split_digests, test_reads, artifact_kind, h_info

    h_info = harness_artifact_info(
        report,
        verified_ok=True if facts and facts.get("ok") else None,
        has_model=has_model,
        receipt_artifact_kind=artifact_kind,
    )
    if h_info is not None and h_info.get("verified") is False:
        return "unverified", None, None, None, artifact_kind or h_info.get("kind"), h_info
    if hv is None and (report / "bundle" / "verdict.json").is_file():
        raw_v = _read_json_file(report / "bundle" / "verdict.json")
        if isinstance(raw_v, dict):
            hv = _attach_coopt_attribution(report, dict(raw_v))
    if (split_digests is None) and (isinstance(hv, dict)):
        raw_d = hv.get("split_digests")
        if (isinstance(raw_d, dict)) and (raw_d):
            split_digests = {str(k): str(v) for k, v in raw_d.items()}
    if (test_reads is None) and (isinstance(hv, dict)):
        raw_r = hv.get("test_reads")
        if (isinstance(raw_r, int)) and (not isinstance(raw_r, bool)):
            test_reads = raw_r
    if outcome is None and hv is not None:
        outcome = _harness_outcome(hv)
    if artifact_kind is None:
        artifact_kind = h_info["kind"] if h_info is not None else ("model" if has_model else None)
    return outcome, hv, split_digests, test_reads, artifact_kind, h_info


def summarize(job: dict[str, Any], refusal_file: Path) -> dict[str, Any]:
    """Summarize ``job`` with outcome, progress, resumability, model, harness, and artifact info."""
    if job.get("kind") == "convert":
        return _summarize_convert(job, refusal_file)
    from actuator.actuators.quantize import is_adapter

    report = Path(job["report"])
    how = ended(job, refusal_file)
    facts = verified(report) if job.get("status") == "finished" else None
    model = kept(job) if how in ("completed", "stopped") else None
    has_model = model is not None
    checkpoint = resume_from(job)
    outcome, hv, split_digests, test_reads, artifact_kind, h_info = _resolve_harness_fields(
        report, how, facts, has_model
    )
    if (
        facts is None
        and job.get("status") == "finished"
        and how in ("completed", "stopped")
        and (job.get("kind") in ("pipeline", "resume") or _is_pipeline_dir(report))
    ):
        outcome = "unverified"

    shown: dict[str, Any] = {
        **job,
        "outcome": outcome,
        "ended": how,
        "counts": facts["counts"] if facts else None,
        "progress": progress(report) if job.get("status") == "running" else None,
        "resumable": checkpoint is not None,
        "resume_step": _step_of(checkpoint),
        "stopped_at": stopped_at(report) if how in ("failed", "stopped") else None,
        "model": has_model,
        "model_adapter": model is not None and is_adapter(model[0]),
        "has_diff": _has_diff_file(report),
        "pipeline_steps": pipeline_steps(report, facts),
        "harness_verdict": hv,
        "split_digests": split_digests,
        "test_reads": test_reads,
        "artifact_kind": artifact_kind,
    }
    if facts:
        for key in (
            "safety_audit",
            "behavioral_audit",
            "rl_integrity",
            "epistemic",
            "redteam",
            "surgery",
            "training_summary",
        ):
            if facts.get(key) is not None:
                shown[key] = facts[key]
    resolved_artifact = _delivery_artifact(
        report, job.get("kind"), how, facts=facts, h_info=h_info, art_kind=artifact_kind
    )
    if (resolved_artifact) is not None:
        shown["artifact"] = resolved_artifact
    return shown

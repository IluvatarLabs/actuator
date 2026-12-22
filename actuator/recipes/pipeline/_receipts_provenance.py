"""Step provenance fingerprinting, canonical run paths, evidence staging, and saved options."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.audit.evidence import digest_file, digest_problems
from actuator.errors import ActuatorRefusal
from actuator.recipes.pipeline._receipts_gates import _read_json_mapping
from actuator.recipes.pipeline.types import _compute_artifact_digest, _walk_local_input_paths
from actuator.recipes.stages import (
    PipelineRecipe,
    StepExecutionResult,
    StepSpec,
    parse_step_input_ref,
    validate_acl_scope,
)

_PIPELINE_OPTIONS_FILE = "pipeline_options.json"
_PERSISTED_RUN_OPTIONS = (
    "strict_gate",
    "export_anyway",
    "gpus",
    "export_mode",
    "calibration_data",
    "eval_data",
    "reflection_model",
    "reflection_api_base",
    "llm_url",
    "guard_url",
)
_MAX_LOCAL_HASH_BYTES = 50 * 1024 * 1024
_PROVENANCE_CTX_PATH_KEYS = frozenset(
    {
        "behavioral_baseline",
        "reference_16bit",
        "pre_prune_reference",
        "latest_16bit_model_path",
        "latest_quantized_artifact",
    }
)


def _canonicalize_run_path(
    raw: Any, run_dir: Path | None, resume_from: Path | None, known: Mapping[str, str] | None = None
) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    p = Path(text).expanduser()
    if not p.exists():
        return text
    try:
        pr = p.resolve()
    except OSError:
        return text
    if known:
        mapped = known.get(str(pr))
        if mapped:
            return mapped
    for root in (run_dir, resume_from):
        if root is not None:
            with contextlib.suppress(OSError):
                rr = root.expanduser().resolve()
                if pr.is_relative_to(rr):
                    return f"run://{pr.relative_to(rr).as_posix()}"
    return str(pr)


def _canonicalize_pctx_paths(
    pctx: Mapping[str, Any] | None,
    run_dir: Path | None,
    resume_from: Path | None,
    known: Mapping[str, str] | None = None,
) -> dict[str, str]:
    out = dict(known or {})
    if not isinstance(pctx, Mapping):
        return out
    for k in _PROVENANCE_CTX_PATH_KEYS:
        v = pctx.get(k)
        if (not v) or (not isinstance(v, (str, Path))):
            continue
        p = Path(str(v)).expanduser()
        if not p.exists():
            continue
        with contextlib.suppress(OSError):
            pr = p.resolve()
            canon = _canonicalize_run_path(pr, run_dir, resume_from, out)
            if (canon) and canon.startswith("run://"):
                out[str(pr)] = canon
    return out


def _step_provenance_entry(
    *,
    cfg_sha: str,
    art_kind: str | None,
    art_path: Any,
    art_digest: str | None,
    step_digests: Mapping[str, Any],
    acl: str,
    run_dir: Path | None,
    resume_from: Path | None,
    canonical_art_path: str | None = None,
) -> dict[str, Any]:
    return {
        "step_config_sha256": cfg_sha,
        "artifact_kind": art_kind,
        "artifact_path": canonical_art_path
        or _canonicalize_run_path(art_path, run_dir, resume_from),
        "artifact_digest": art_digest,
        "step_artifact_digests": {str(k): str(v) for k, v in step_digests.items()},
        "acl_scope": acl,
    }


def _fingerprint_resolved_path(
    res: Path, *, generated_roots: Sequence[Path] = ()
) -> dict[str, Any] | None:
    try:
        if any(res.is_relative_to(gr) for gr in generated_roots):
            return None
        if res.is_file():
            st = res.stat()
            return (
                {"kind": "file", "path": str(res), "size": st.st_size, "sha256": digest_file(res)}
                if st.st_size <= _MAX_LOCAL_HASH_BYTES
                else {
                    "kind": "file_stat",
                    "path": str(res),
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                }
            )
        if res.is_dir():
            files = sorted(p for p in res.rglob("*") if p.is_file())
            if len(files) <= 2000 and sum(p.stat().st_size for p in files) <= _MAX_LOCAL_HASH_BYTES:
                return {
                    "kind": "dir",
                    "path": str(res),
                    "digest": _compute_artifact_digest(str(res), res),
                }
            return {
                "kind": "dir_stat",
                "path": str(res),
                "entries": [
                    [p.relative_to(res).as_posix(), p.stat().st_size, p.stat().st_mtime_ns]
                    for p in files
                ],
            }
    except OSError:
        return None
    return None


def _resolved_endpoint_identity(
    state: Any, step: StepSpec, *, guard_enabled: bool | None = None
) -> dict[str, Any]:
    explicit_llm = str(
        getattr(state, "llm_url", None)
        or step.config.get("llm_url")
        or os.environ.get("ACTUATOR_LLM_URL")
        or ""
    ).strip()
    llm_id = explicit_llm or ("managed_vllm" if getattr(state, "managed_vllm_base", None) else None)
    explicit_guard = str(getattr(state, "guard_url", None) or "").strip()
    g_on = bool(step.config.get("guard")) if guard_enabled is None else bool(guard_enabled)
    live_guard = bool(getattr(state, "live_guard_eligible", True))
    guard_id = explicit_guard or (
        ("managed_guard" if live_guard else "guard_disabled_injected_runner") if g_on else None
    )
    return {"llm_url": llm_id, "guard_url": guard_id, "live_guard_eligible": live_guard}


def is_verified_unchanged_coopt_patch(state: Any, raw_ref: Any) -> bool:
    parsed = parse_step_input_ref(raw_ref, known_step_ids={s.id for s in state.enabled_steps})
    if parsed is None or parsed[0] != "step":
        return False
    _, from_step, raw_art = parsed
    art = str(raw_art or "").strip().lower().replace("-", "_")
    if art and art != "harness_patch":
        return False
    if not any(
        r.step_id == from_step and r.kind == "coopt" and r.status == "ok"
        for r in state.step_results
    ):
        return False
    metas = getattr(state, "coopt_eval_metas", None)
    meta = (
        metas.get(from_step)
        if (isinstance(metas, Mapping) and from_step in metas)
        else state.coopt_eval_meta
    )
    if (
        not isinstance(meta, Mapping)
        or str(meta.get("producer_step_id") or "") != from_step
        or meta.get("harness_patch_dir") is not None
    ):
        return False
    reps = getattr(state, "coopt_reports_by_step", None)
    rep = (
        reps[from_step]
        if (isinstance(reps, Mapping) and from_step in reps)
        else (
            state.latest_coopt_report
            if str((state.coopt_eval_meta or {}).get("producer_step_id") or "") == from_step
            else None
        )
    )
    return rep is None or (
        not bool(getattr(rep, "harness_changed", False))
        and (rep.harness_patch is None or not getattr(rep.harness_patch, "promoted", True))
    )


def _collect_local_input_fingerprints(
    step: StepSpec,
    pipeline: PipelineRecipe | None,
    *,
    eff_cal: Any,
    eff_eval: Any,
    run_roots: Sequence[Path],
) -> dict[str, Any]:
    out = {}
    seen = set()
    sources = [
        *([] if pipeline is None else [("pipeline.model", pipeline.model, False, False)]),
        ("effective.calibration_data", eff_cal, False, False),
        ("effective.eval_data", eff_eval, False, False),
        ("step.inputs", step.inputs, False, False),
        ("step.config", step.config, step.kind == "mergekit", True),
        *([("step.recipe", step.recipe, False, True)] if isinstance(step.recipe, Mapping) else []),
    ]
    for label, raw, parse_yaml, allow_skip in sources:
        for lbl, res in _walk_local_input_paths(
            label, raw, parse_yaml=parse_yaml, allow_skip=allow_skip, seen_yaml=seen
        ):
            fp = _fingerprint_resolved_path(res, generated_roots=run_roots)
            if fp is not None:
                out[lbl] = fp
    return out


def _step_config_digest(
    step: StepSpec, pipeline: PipelineRecipe | None = None, *, state: Any = None
) -> str:
    raw_acl = (
        step.config.get("target_acl_scope")
        or step.config.get("output_acl_scope")
        or (pipeline.effective_acl_scope(step) if pipeline is not None else step.acl_scope)
    )
    eff_cal = (
        state.calibration_data
        if (state is not None and state.calibration_data is not None)
        else (pipeline.calibration_data if pipeline is not None else None)
    )
    eff_eval = (
        state.eval_data
        if (state is not None and state.eval_data is not None)
        else (pipeline.eval_data if pipeline is not None else None)
    )
    run_dir, resume_from = (
        (getattr(state, "run_dir", None), getattr(state, "resume_from", None))
        if state is not None
        else (None, None)
    )
    run_roots = tuple(r.expanduser().resolve() for r in (run_dir, resume_from) if r is not None)
    gen_roots = (
        tuple((rr / "steps" / s.id).resolve() for rr in run_roots for s in pipeline.steps)
        if pipeline is not None
        else tuple((rr / "steps").resolve() for rr in run_roots)
    )
    payload: dict[str, Any] = {
        "id": step.id,
        "kind": step.kind,
        "inputs": step.model_dump(mode="json")["inputs"],
        "config": step.config,
        "recipe": step.recipe,
        "acl_scope": validate_acl_scope(str(raw_acl)) if raw_acl else None,
        "calibration_data": eff_cal,
        "eval_data": eff_eval,
        "local_inputs": _collect_local_input_fingerprints(
            step, pipeline, eff_cal=eff_cal, eff_eval=eff_eval, run_roots=gen_roots
        ),
    }
    if pipeline is not None:
        payload["pipeline"] = {
            "model": pipeline.model,
            "seed": pipeline.run.seed,
            "harness": pipeline.harness,
            "harness_versions": dict(pipeline.harness_versions),
            "acl_scope": pipeline.acl_scope,
        }
    if state is not None:
        known_paths = getattr(state, "canonical_run_paths", None)
        payload["runtime"] = {
            "gpus": state.gpus,
            "export_mode": state.export_mode,
            "strict_gate": bool(state.strict_gate),
            "export_anyway": bool(state.export_anyway),
            "reflection_model": state.reflection_model,
            "reflection_api_base": state.reflection_api_base,
            **_resolved_endpoint_identity(state, step),
        }
        payload["upstream_chain"] = dict(state.step_provenance_chain)
        payload["pipeline_context"] = {
            k: (
                _canonicalize_run_path(v, run_dir, resume_from, known_paths)
                if k in _PROVENANCE_CTX_PATH_KEYS
                else v
            )
            for k, v in state.pipeline_ctx.to_provenance_dict().items()
        }
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
    )


def _serialize_coopt_rollouts(
    rollouts: Mapping[str, Sequence[Any]],
) -> dict[str, list[dict[str, Any]]]:
    return {
        str(arm): [
            {
                **r.to_dict(),
                "final_text": str(getattr(r, "final_text", "") or ""),
                "turns": [
                    {
                        "turn_idx": int(t.turn_idx),
                        "tool_calls": [
                            dict(tc) for tc in (t.tool_calls or ()) if isinstance(tc, Mapping)
                        ],
                        "assistant_text": str(t.assistant_text or ""),
                        "compacted": bool(t.compacted),
                        "guard_blocked": bool(t.guard_blocked),
                    }
                    for t in (getattr(r, "turns", ()) or ())
                ],
            }
            for r in outs
        ]
        for arm, outs in rollouts.items()
    }


def _build_coopt_eval_state(state: Any) -> dict[str, Any] | None:
    if state.coopt_test_rollouts is None or not isinstance(state.coopt_eval_meta, Mapping):
        return None
    return {
        **dict(state.coopt_eval_meta),
        "k": state.coopt_test_k,
        "effort": state.coopt_test_effort,
        "rollouts": _serialize_coopt_rollouts(state.coopt_test_rollouts),
    }


def _stage_file_into_step(path: Path, dst_run_res: Path, resume_res: Path) -> Path:
    if not path.is_file():
        return path
    try:
        pr = path.expanduser().resolve()
    except OSError:
        return path
    if not pr.is_relative_to(resume_res):
        return path
    dst = dst_run_res / pr.relative_to(resume_res)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or (
        dst.resolve() != pr
        and (dst.stat().st_size, dst.stat().st_mtime_ns)
        != (pr.stat().st_size, pr.stat().st_mtime_ns)
    ):
        shutil.copy2(pr, dst)
    sha_file = pr.with_name(pr.name + ".sha256")
    if sha_file.is_file():
        dst_sha = dst.with_name(dst.name + ".sha256")
        if not dst_sha.exists():
            shutil.copy2(sha_file, dst_sha)
    return dst


def _stage_resumed_step_evidence(
    res: StepExecutionResult, rs: Mapping[str, Any], src_dir: Path, dst_sd: Path, resume_root: Path
) -> tuple[StepExecutionResult, dict[str, Any]]:
    _ = src_dir
    dst_run_res = dst_sd.parent.parent.expanduser().resolve()
    resume_res = resume_root.expanduser().resolve()
    canon_map = (
        dict(rs.get("canonical_run_paths") or {})
        if isinstance(rs.get("canonical_run_paths"), Mapping)
        else {}
    )

    def stage(p: Path) -> Path:
        dst = _stage_file_into_step(p, dst_run_res, resume_res)
        with contextlib.suppress(OSError):
            pr = p.expanduser().resolve()
            dr = dst.expanduser().resolve()
            if pr != dr:
                c = canon_map.get(str(pr)) or _canonicalize_run_path(
                    pr, None, resume_res, canon_map
                )
                if c and (c.startswith("run://")):
                    canon_map[str(dr)] = c
        return dst

    stage_map = lambda m: {
        str(k): (str(stage(Path(str(v)))) if (v and Path(str(v)).is_file()) else v)
        for k, v in m.items()
    }
    new_art = (
        stage(res.artifact_path)
        if (res.artifact_path is not None and res.artifact_path.is_file())
        else res.artifact_path
    )
    new_rec = (
        stage(res.receipt_path)
        if (res.receipt_path is not None and res.receipt_path.is_file())
        else res.receipt_path
    )
    new_metrics = {
        **res.metrics,
        **(
            {"measurement_files": stage_map(res.metrics["measurement_files"])}
            if isinstance(res.metrics.get("measurement_files"), Mapping)
            else {}
        ),
    }
    new_rs = {
        **rs,
        **{
            k: stage_map(rs[k])
            for k in ("step_artifacts", "eval_measurement_files")
            if isinstance(rs.get(k), Mapping)
        },
    }
    pctx = rs.get("pipeline_context")
    if isinstance(pctx, Mapping):
        new_rs["pipeline_context"] = {
            k: (
                str(stage(Path(str(v))))
                if (k in _PROVENANCE_CTX_PATH_KEYS and v and Path(str(v)).is_file())
                else v
            )
            for k, v in pctx.items()
        }
    promo = rs.get("promoted_eval_outcome")
    if isinstance(promo, Mapping):
        p_copy = {
            **promo,
            **(
                {"verdict_path": str(stage(Path(str(promo["verdict_path"]))))}
                if promo.get("verdict_path") and Path(str(promo["verdict_path"])).is_file()
                else {}
            ),
        }
        pm = p_copy.get("metadata")
        if isinstance(pm, Mapping):
            pm_mf = pm.get("measurement_files")
            if isinstance(pm_mf, Mapping):
                p_copy["metadata"] = {**pm, "measurement_files": stage_map(pm_mf)}
        new_rs["promoted_eval_outcome"] = p_copy
    if canon_map:
        new_rs["canonical_run_paths"] = canon_map
    return replace(res, artifact_path=new_art, receipt_path=new_rec, metrics=new_metrics), new_rs


def load_effective_pipeline_options(resume_root: Path) -> dict[str, Any]:
    op = resume_root / _PIPELINE_OPTIONS_FILE
    if not op.is_file():
        return {}
    if not op.with_name(op.name + ".sha256").is_file() or digest_problems(op):
        raise ActuatorRefusal(
            f"Saved pipeline options in {op} failed integrity verification. Nothing was run.",
            code="refused",
        )
    doc = _read_json_mapping(op)
    if not isinstance(doc, Mapping):
        raise ActuatorRefusal(
            f"Could not read saved pipeline options JSON object in {op}.", code="refused"
        )
    return dict(doc)

"""Pipeline preflight checks, managed vLLM boot, run-dir preparation, and resume restoration."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.audit.evidence import write_with_digest
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_bytes
from actuator.recipes.pipeline.receipts import (
    _PERSISTED_RUN_OPTIONS,
    _PIPELINE_OPTIONS_FILE,
    _apply_typed_step_state,
    _canonicalize_pctx_paths,
    _canonicalize_run_path,
    _stage_resumed_step_evidence,
    _step_provenance_entry,
    _verify_completed_step,
)
from actuator.recipes.pipeline.types import (
    _SPECIALIST_BUNDLE_KINDS,
    PHASES_FILE,
    PIPELINE_RECIPE_FILE,
    PIPELINE_SCHEMA,
    REFUSED_FILE,
    RUN_ARTIFACTS,
    FlowError,
    StageRecord,
    _paths_overlap,
    claim_run_dir,
    refuse_overwrite_input_overlap,
)
from actuator.recipes.pipeline.vllm_client import (
    _is_llm_endpoint_reachable,
    _listed_model_ids,
    _normalize_vllm_base_url,
    _refuse_wrong_served_model,
    _resolve_reflection_lm_config,
    _served_models,
    _serves_model,
)
from actuator.recipes.stages import (
    TRAINING_RECIPE_KINDS,
    PipelineRecipe,
    StepExecutionResult,
    StepSpec,
    load_pipeline_document,
    parse_step_input_ref,
    runs_agent_tasks,
)

_PIPELINE_STEPS_FILE = "pipeline_steps.json"
_STOP_SENTINEL = ".stop"
_ROLLOUT_STEP_KINDS = frozenset({"qualify", "harness_refine", "coopt", "eval_harness"})
_PIPELINE_RECIPE_FILES = (PIPELINE_RECIPE_FILE, "steps_pipeline.yaml")


def _check_docker_preflight(
    loaded: PipelineRecipe, enabled_steps: Sequence[StepSpec], opts: Mapping[str, Any]
) -> None:
    if (
        opts.get("dry_run")
        or not runs_agent_tasks(loaded)
        or opts.get("rollout_runner") is not None
    ):
        return
    hyg = opts.get("hygiene_runner")
    step_exec = opts.get("step_executor")
    needs_containers = any(
        (s.kind == "verifier_hygiene" and hyg is None)
        or (
            s.kind == "task_synth"
            and str(s.config.get("verify_mode", "static")).strip().lower() == "docker"
            and hyg is None
        )
        or s.kind in _ROLLOUT_STEP_KINDS
        or (
            s.kind in ("lora_soup", "super_adapter") and s.config.get("tune_weights_on_dev") is True
        )
        or (
            step_exec is None
            and (
                s.kind == "harness_adapter"
                or (
                    s.kind == "grpo"
                    and bool(
                        s.config.get("harness")
                        or s.config.get("harnesses")
                        or ((s.recipe or {}).get("transform") or {}).get("harness")
                        or ((s.recipe or {}).get("transform") or {}).get("harnesses")
                        or loaded.harness
                    )
                )
            )
        )
        for s in enabled_steps
    )
    if not needs_containers:
        return
    from actuator.harness.contracts import (
        DOCKER_UNAVAILABLE_CODE,
        container_runs_refusal,
        container_runtime_refusal,
    )

    if container_runs_refusal() is None:
        reason = container_runtime_refusal()
        if reason is not None:
            raise ActuatorRefusal(f"{reason} Nothing was run.", code=DOCKER_UNAVAILABLE_CODE)


def _check_reflection_preflight(enabled_steps: Sequence[StepSpec], opts: Mapping[str, Any]) -> None:
    if opts.get("proposer_fn") is not None or opts.get("reflection_lm_fn") is not None:
        return
    from actuator.harness.refine import validate_reflection_credentials

    for s in enabled_steps:
        if s.kind in ("harness_refine", "coopt", "skillopt_sleep") or (
            s.kind == "trace_repair" and opts.get("rewriter_fn") is None
        ):
            cfg = _resolve_reflection_lm_config(
                s.config,
                reflection_model=opts.get("reflection_model"),
                reflection_api_base=opts.get("reflection_api_base"),
            )
            if cfg is not None:
                validate_reflection_credentials(cfg)


def _check_merge_base_before_coopt(enabled_steps: Sequence[StepSpec]) -> None:
    seen_mb: str | None = None
    for s in enabled_steps:
        if s.kind == "merge_base":
            seen_mb = s.id
        elif s.kind == "coopt" and seen_mb is not None:
            raise ActuatorRefusal(
                f"Step {s.id!r} (coopt) cannot follow `merge_base` ({seen_mb!r}) in the same pipeline: "
                "the managed rollout server binds its base model once before the step loop. Finish the merge step first, then run `coopt` directly on the merged checkpoint.",
                code="merge_base_before_coopt",
                facts={"merge_base_step": seen_mb, "coopt_step": s.id},
            )


def _setup_managed_vllm(
    stack: contextlib.ExitStack,
    loaded: PipelineRecipe,
    enabled_steps: Sequence[StepSpec],
    opts: Mapping[str, Any],
) -> str | None:
    rollout_runner = opts.get("rollout_runner")
    step_exec = opts.get("step_executor")
    needs_rollout = rollout_runner is None and any(
        s.kind in _ROLLOUT_STEP_KINDS
        or (
            s.kind in ("lora_soup", "super_adapter") and s.config.get("tune_weights_on_dev") is True
        )
        for s in enabled_steps
    )
    has_shared = step_exec is None and any(
        s.kind != "mopd"
        and (s.kind in TRAINING_RECIPE_KINDS or s.kind == "coopt")
        and (
            str(s.config.get("execution_mode") or "").strip().lower() == "shared_vllm_async"
            or str(((s.recipe or {}).get("training") or {}).get("vllm_mode") or "").strip().lower()
            == "async"
        )
        for s in enabled_steps
    )
    has_sleep = step_exec is None and any(
        (s.kind in TRAINING_RECIPE_KINDS or s.kind == "coopt")
        and str(s.config.get("execution_mode") or "").strip().lower() == "sleep_wake_1gpu"
        for s in enabled_steps
    )
    if not (needs_rollout or has_shared):
        return None
    rollout_models = list(
        dict.fromkeys(
            n
            for s in enabled_steps
            if s.kind in _ROLLOUT_STEP_KINDS or s.kind in ("lora_soup", "super_adapter")
            for n in [str(s.config.get("model") or loaded.model or "").strip()]
            if n
        )
    )
    explicit = (
        opts.get("llm_url")
        or next(
            (str(s.config["llm_url"]).strip() for s in enabled_steps if s.config.get("llm_url")), ""
        )
        or os.environ.get("ACTUATOR_LLM_URL", "").strip()
    )
    if explicit:
        if needs_rollout and not _is_llm_endpoint_reachable(explicit):
            raise ActuatorRefusal(
                (
                    f"Configured LLM endpoint {explicit!r} is not reachable. Start your "
                    "OpenAI-compatible inference server before running this pipeline. "
                    "Nothing was run."
                )
            )
        if needs_rollout:
            _refuse_wrong_served_model(explicit, rollout_models)
        return None
    known_sids = {s.id for s in enabled_steps}
    serves_adapters = any(
        s.kind in TRAINING_RECIPE_KINDS
        or s.kind in ("coopt", "lora_soup", "super_adapter")
        or bool(s.config.get("adapters"))
        or any(
            k.startswith("adapter")
            or (
                (p := parse_step_input_ref(r, known_step_ids=known_sids)) is not None
                and p[0] == "step"
                and p[2] == "adapter"
            )
            for k, r in s.inputs.items()
        )
        for s in enabled_steps
    )
    default_url = "http://127.0.0.1:8000"
    entries = _served_models(default_url) if needs_rollout and not has_shared else None
    serves = entries is not None and all(_serves_model(entries, n) for n in rollout_models)
    if serves and not serves_adapters:
        print(
            (
                f"[actuator] Using the model server already running at {default_url}: it "
                f"serves {', '.join(rollout_models)}."
            ),
            file=sys.stderr,
            flush=True,
        )
        return None
    unusable = (
        ""
        if entries is None
        else (
            (
                f"A model server answers at {default_url}, but it serves "
                f"{_listed_model_ids(entries)}, not "
                f"{', '.join(rollout_models) or 'the run model'}. "
            )
            if not serves
            else (
                f"The model server at {default_url} serves {', '.join(rollout_models)}, but "
                "this run loads a trained adapter into it. "
            )
        )
    )
    from actuator.cli import launch
    from actuator.recipes.hardware import detect

    managed_ctx = getattr(launch, "managed_vllm_server", None)
    if callable(managed_ctx) and detect().kind == "cuda" and bool(loaded.model):
        return _boot_managed_vllm(
            stack,
            managed_ctx,
            loaded,
            enabled_steps,
            has_sleep=has_sleep,
            has_shared=has_shared,
            unusable=unusable,
        )
    if needs_rollout:
        raise ActuatorRefusal(
            (unusable or f"No OpenAI-compatible model server answers at {default_url}/v1. ")
            + (
                "Actuator starts its own vLLM server only on an NVIDIA graphics card. Start "
                f"a server serving {', '.join(rollout_models) or 'the model'} on port 8000, "
                "or set ACTUATOR_LLM_URL. Nothing was run."
            )
        )
    return None


def _boot_managed_vllm(
    stack: contextlib.ExitStack,
    managed_ctx: Any,
    loaded: PipelineRecipe,
    enabled_steps: Sequence[StepSpec],
    *,
    has_sleep: bool,
    has_shared: bool,
    unusable: str,
) -> str:
    def _first(key: str) -> Any:
        for s in enabled_steps:
            if s.config.get(key) is not None:
                return s.config[key]
            targs = (s.recipe or {}).get("trainer_args")
            if isinstance(targs, Mapping) and targs.get(key) is not None:
                return targs[key]
        return getattr(loaded, key, None)

    max_rank = max(
        (
            int(s.config.get("max_lora_rank") or 0)
            for s in enabled_steps
            if s.config.get("max_lora_rank") is not None
        ),
        default=64,
    )
    kw: dict[str, Any] = {
        "enable_lora": True,
        "max_loras": 6,
        "max_lora_rank": max(64, max_rank),
        "enable_sleep_mode": bool(has_sleep and not has_shared),
        "start_awake": True,
        "gpu_index": None,
        "port": 0,
    }
    u = _first("vllm_gpu_memory_utilization")
    if u is not None:
        kw["gpu_memory_utilization"] = u if isinstance(u, bool) else float(u)
    ml = _first("vllm_max_model_length")
    if ml is not None:
        kw["max_model_len"] = ml if isinstance(ml, bool) else int(ml)
    p = _first("vllm_tool_call_parser")
    if p is not None:
        kw["tool_call_parser"] = "none" if p is False else str(p)
    try:
        return _normalize_vllm_base_url(stack.enter_context(managed_ctx(str(loaded.model), **kw)))
    except Exception as exc:
        raise ActuatorRefusal(
            (
                f"{unusable}Starting a vLLM server for this run failed: {exc}. Free the "
                "graphics card or set ACTUATOR_LLM_URL. Nothing was run."
            )
        ) from exc


def pipeline_run_is_finished(run_dir: Path) -> bool:
    rf = run_dir / "receipt.json"
    if not rf.is_file():
        return False
    try:
        doc = json.loads(rf.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(doc, Mapping):
        return False
    if doc.get("schema") == PIPELINE_SCHEMA and doc.get("completed_at"):
        return True
    psteps = doc.get("pipeline_steps")
    if isinstance(psteps, list) and psteps:
        gate_st = str((doc.get("ship_gate") or {}).get("status") or "").strip().lower()
        return gate_st not in ("stopped", "failed") and all(
            isinstance(s, Mapping) and s.get("status") == "ok" for s in psteps
        )
    return True


def _save_effective_pipeline_recipe(
    loaded: PipelineRecipe,
    run_dir: Path,
    run_options: Mapping[str, Any] | None = None,
    *,
    write_recipe: bool = True,
) -> None:
    if write_recipe:
        import yaml

        dumped = loaded.model_dump(mode="json", exclude_none=True)
        dumped.pop("source", None)
        atomic_write_bytes(
            run_dir / PIPELINE_RECIPE_FILE,
            yaml.safe_dump(dumped, sort_keys=False).encode("utf-8"),
            mode=0o644,
        )
    if run_options is not None:
        persisted = {
            "strict_gate": bool(run_options.get("strict_gate", False)),
            "export_anyway": bool(run_options.get("export_anyway", False)),
            **{
                k: (
                    os.fsdecode(run_options[k])
                    if isinstance(run_options[k], os.PathLike)
                    else run_options[k]
                )
                for k in _PERSISTED_RUN_OPTIONS
                if k not in ("strict_gate", "export_anyway") and run_options.get(k) is not None
            },
        }
        write_with_digest(
            run_dir / _PIPELINE_OPTIONS_FILE,
            (json.dumps(persisted, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )


def _restore_step_artifact_state(
    state: Any,
    step: StepSpec,
    res: StepExecutionResult,
    rs: Mapping[str, Any],
    *,
    src_dir: Path,
    acl: str,
) -> None:
    if step.kind == "coopt":
        ad_p = state.artifacts.get((step.id, "adapter"))
        if ad_p is not None and Path(ad_p).is_dir():
            state.record_weight_artifact(
                step, Path(ad_p), "adapter", acl_scope=acl, training_run_dir=src_dir
            )
        return
    if not (res.artifact_kind and res.artifact_path is not None):
        return
    state.artifacts[(step.id, str(res.artifact_kind))] = res.artifact_path
    orig = Path(str(rs["originating_run_dir"])) if rs.get("originating_run_dir") else None
    if res.artifact_kind in ("adapter", "merged", "lora_gguf"):
        state.record_weight_artifact(
            step,
            res.artifact_path,
            str(res.artifact_kind),
            acl_scope=acl,
            training_run_dir=orig,
            retained_peft=Path(str(rs["peft_adapter_path"]))
            if rs.get("peft_adapter_path")
            else None,
        )
    elif res.artifact_kind in ("gguf", "vllm", "mlx", "torchao"):
        state.record_quantized_artifact(
            step,
            res.artifact_path,
            str(res.artifact_kind),
            runtime=rs.get("quantized_runtime") or str(res.artifact_kind),
            seq_kind=rs.get("quantized_seq_kind"),
            source_16bit=rs.get("source_reference_16bit") or state.pipeline_ctx.reference_16bit,
            calibration_data=rs.get("calibration_data"),
            training_run_dir=orig,
            acl_scope=acl,
        )
    elif res.artifact_kind in _SPECIALIST_BUNDLE_KINDS:
        state.record_specialist_artifact(
            step,
            res.artifact_path,
            str(res.artifact_kind),
            acl_scope=acl,
            originating_run_dir=orig,
            receipt_path=res.receipt_path,
        )
    elif res.artifact_kind == "acl_filtered_dataset":
        state.acl_filtered_path = res.artifact_path
        state.latest_acl_filter_acl = acl
    elif res.artifact_kind == "company_brain_dataset":
        state.company_brain_dataset_path = res.artifact_path
        state.latest_company_brain_acl = acl
        if rs.get("company_brain_skill_cards_dir"):
            state.company_brain_skill_cards_dir = Path(str(rs["company_brain_skill_cards_dir"]))
    elif res.artifact_kind == "synthesized_tasks":
        state.synthesized_tasks_dir = res.artifact_path
    elif res.artifact_kind == "verdict" and step.kind in (
        "eval_safety",
        "eval_epistemic",
        "eval_quantized",
    ):
        state.objects[(step.id, "verdict")] = state.latest_eval_verdict_dict = dict(res.metrics)
        state.latest_eval_verdict_path = res.artifact_path
        state.latest_eval_verdict_step_id = step.id
        mf_raw = (
            rs.get("eval_measurement_files")
            if isinstance(rs.get("eval_measurement_files"), Mapping)
            else (
                res.metrics.get("measurement_files")
                if isinstance(res.metrics.get("measurement_files"), Mapping)
                else {}
            )
        )
        state.latest_eval_measurement_files = {
            str(k): Path(str(v)) for k, v in mf_raw.items() if v and Path(str(v)).is_file()
        }
        promo = (
            dict(rs["promoted_eval_outcome"])
            if isinstance(rs.get("promoted_eval_outcome"), Mapping)
            else {
                "step_id": step.id,
                "kind": step.kind,
                "verdict_path": str(res.artifact_path),
                "metadata": dict(res.metrics),
                "strict_gate": bool(state.strict_gate or step.config.get("strict_gate", False)),
                "strict_gate_error": None,
            }
        )
        promo["strict_gate"] = bool(state.strict_gate or promo.get("strict_gate", False))
        if rs.get("artifact_digest") and not promo.get("verdict_digest"):
            promo["verdict_digest"] = str(rs["artifact_digest"])
        if isinstance(rs.get("eval_measurement_digests"), Mapping) and not promo.get(
            "eval_measurement_digests"
        ):
            promo["eval_measurement_digests"] = {
                str(k): str(v) for k, v in rs["eval_measurement_digests"].items()
            }
        state.promoted_eval_outcomes.append(promo)


def _restore_resumed_prefix(state: Any, resume_root: Path) -> int:
    prefix = 0
    is_disjoint = state.run_dir.expanduser().resolve() != resume_root.expanduser().resolve()
    for idx, step in enumerate(state.enabled_steps):
        verified = _verify_completed_step(
            step,
            idx,
            resume_root,
            export_anyway=state.export_anyway,
            pipeline=state.pipeline,
            state=state,
        )
        if (verified) is None:
            break
        res, rs, src_dir, typed = verified
        raw_crp = rs.get("canonical_run_paths")
        if isinstance(raw_crp, Mapping):
            state.canonical_run_paths.update({str(k): str(v) for k, v in raw_crp.items()})
        state.canonical_run_paths.update(
            _canonicalize_pctx_paths(
                rs.get("pipeline_context"),
                state.run_dir,
                state.resume_from,
                state.canonical_run_paths,
            )
        )
        canon_art = rs.get("canonical_artifact_path") or _canonicalize_run_path(
            res.artifact_path, state.run_dir, state.resume_from, state.canonical_run_paths
        )
        dst_sd = state.run_dir / "steps" / step.id
        if is_disjoint:
            dst_sd.mkdir(parents=True, exist_ok=True)
            res, rs = _stage_resumed_step_evidence(res, rs, src_dir, dst_sd, resume_root)
            staged_crp = rs.get("canonical_run_paths")
            if isinstance(staged_crp, Mapping):
                state.canonical_run_paths.update({str(k): str(v) for k, v in staged_crp.items()})
        state.step_results.append(res)
        state.live_steps_state[idx] = res.to_dict()
        state.stage_records.append(
            StageRecord(step.id, "resumed", 0.0, f"resumed from {src_dir.name}")
        )
        acl = str(rs["acl_scope"])
        state.step_acl_scopes[step.id] = acl
        for ak, ap_raw in (
            rs.get("step_artifacts") if isinstance(rs.get("step_artifacts"), Mapping) else {}
        ).items():
            if ap_raw:
                state.artifacts[(step.id, str(ak))] = Path(str(ap_raw))
        for ok, ov in (
            rs.get("secondary_objects") if isinstance(rs.get("secondary_objects"), Mapping) else {}
        ).items():
            if isinstance(ov, Mapping):
                state.objects[(step.id, str(ok))] = dict(ov)
        tr_r = rs.get("trained_reasoning")
        if isinstance(tr_r, Mapping):
            state.trained_reasoning_by_step[step.id] = dict(tr_r)
        sd = rs.get("split_digests")
        if isinstance(sd, Mapping):
            state.split_digests.update({str(k): str(v) for k, v in sd.items()})
        if rs.get("test_reads") is not None:
            state.test_reads = max(state.test_reads, int(rs["test_reads"]))
        cbp = rs.get("company_brain_provenance")
        if isinstance(cbp, Mapping):
            state.has_company_brain_provenance = True
            state.company_brain_provenance.update(dict(cbp))
        vt = rs.get("vocab_trim")
        if isinstance(vt, Mapping):
            state.pipeline_ctx.vocab_trim = dict(vt)
        vk = rs.get("vocab_trim_keep_ids")
        if isinstance(vk, list):
            state.pipeline_ctx.vocab_trim_keep_ids = [int(x) for x in vk]
        pctx = rs.get("pipeline_context")
        if isinstance(pctx, Mapping):
            for fld in (
                "behavioral_baseline",
                "pre_prune_reference",
                "reference_16bit",
                "latest_quantized_format",
                "latest_quantized_runtime",
            ):
                if pctx.get(fld):
                    setattr(state.pipeline_ctx, fld, str(pctx[fld]))
            for pfld in ("latest_16bit_model_path", "latest_quantized_artifact"):
                if pctx.get(pfld) and Path(str(pctx[pfld])).exists():
                    setattr(state.pipeline_ctx, pfld, Path(str(pctx[pfld])))
        _restore_step_artifact_state(state, step, res, rs, src_dir=src_dir, acl=acl)
        _apply_typed_step_state(state, step, typed)
        state.step_provenance_chain[step.id] = _step_provenance_entry(
            cfg_sha=str(rs["step_config_sha256"]),
            art_kind=res.artifact_kind,
            art_path=res.artifact_path,
            art_digest=rs.get("artifact_digest"),
            step_digests=rs.get("step_artifact_digests")
            if isinstance(rs.get("step_artifact_digests"), Mapping)
            else {},
            acl=acl,
            run_dir=state.run_dir,
            resume_from=state.resume_from,
            canonical_art_path=canon_art,
        )
        if is_disjoint:
            write_with_digest(
                dst_sd / "step_result.json",
                (
                    json.dumps(
                        {
                            **res.to_dict(),
                            "resume_state": {
                                **rs,
                                "canonical_artifact_path": canon_art,
                                **(
                                    {"canonical_run_paths": dict(state.canonical_run_paths)}
                                    if state.canonical_run_paths
                                    else {}
                                ),
                            },
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n"
                ).encode("utf-8"),
            )
        prefix += 1
    state.resumed_prefix_len = prefix
    return prefix


def _clean_pipeline_dir(run_dir: Path) -> None:
    for item in (
        "steps",
        _PIPELINE_STEPS_FILE,
        _PIPELINE_OPTIONS_FILE,
        f"{_PIPELINE_OPTIONS_FILE}.sha256",
        *_PIPELINE_RECIPE_FILES,
        "spend.json",
        _STOP_SENTINEL,
    ):
        vic = run_dir / item
        shutil.rmtree(vic) if (vic.is_dir() and not vic.is_symlink()) else vic.unlink(
            missing_ok=True
        )


def _prepare_pipeline_run_dir(
    loaded: PipelineRecipe,
    target_root: Path,
    planned_dir: Path,
    *,
    new_run_id: str | None,
    overwrite: bool,
    resume: bool,
    resume_root: Path,
    run_options: Mapping[str, Any] | None = None,
) -> Path:
    if resume:
        if pipeline_run_is_finished(resume_root):
            raise ActuatorRefusal(
                (
                    f"The pipeline in {resume_root} already finished ("
                    f"{resume_root / 'receipt.json'} is written), so there is nothing to "
                    "resume. Pass overwrite=True on a fresh run to start over. Nothing was "
                    "run."
                )
            )
        for name in _PIPELINE_RECIPE_FILES:
            pf = resume_root / name
            if pf.is_file():
                prior = load_pipeline_document(pf)
                if prior.model and loaded.model and prior.model != loaded.model:
                    p1 = Path(prior.model).expanduser()
                    p2 = Path(loaded.model).expanduser()
                    if not (p1.exists() and p2.exists() and p1.resolve() == p2.resolve()):
                        raise ActuatorRefusal(
                            (
                                f"Cannot resume pipeline in {resume_root}: saved {name} "
                                f"targets {prior.model!r}, requested {loaded.model!r}."
                            ),
                            code="compat_conflict",
                        )
                break
        overlap = _paths_overlap(planned_dir, resume_root)
        if overlap == "is the same path as":
            if overwrite:
                raise ActuatorRefusal(
                    "Cannot combine resume=True and overwrite=True on the same directory.",
                    code="compat_conflict",
                )
            if new_run_id is not None and (
                new_run_id in ("", ".", "..") or "/" in new_run_id or "\\" in new_run_id
            ):
                raise FlowError(f"--new-run-id {new_run_id!r} must be a single directory name.")
            planned_dir.mkdir(parents=True, exist_ok=True)
            (planned_dir / REFUSED_FILE).unlink(missing_ok=True)
            (planned_dir / _STOP_SENTINEL).unlink(missing_ok=True)
            _save_effective_pipeline_recipe(
                loaded,
                planned_dir,
                run_options=run_options,
                write_recipe=not any((planned_dir / n).is_file() for n in _PIPELINE_RECIPE_FILES),
            )
            return planned_dir
        if overlap is not None:
            raise ActuatorRefusal(
                (
                    f"Cannot resume from {resume_root} into {planned_dir}: destination "
                    f"{overlap} resume source. Choose a disjoint --out directory. Nothing was "
                    "deleted."
                ),
                code="refused",
                facts={
                    "out": str(planned_dir.expanduser().resolve()),
                    "resume_from": str(resume_root.expanduser().resolve()),
                },
            )
        if planned_dir.exists():
            if not planned_dir.is_dir():
                raise ActuatorRefusal(
                    (
                        f"Cannot resume into {planned_dir}: destination exists and is a file, "
                        "not a directory. Nothing was written."
                    ),
                    code="refused",
                )
            if any(planned_dir.iterdir()) and not overwrite:
                raise ActuatorRefusal(
                    (
                        "Refusing to resume into non-empty destination directory "
                        f"{planned_dir}; pass overwrite=True or choose an empty --out "
                        "directory. Nothing was written."
                    ),
                    code="refused",
                )
    if not resume and not overwrite:
        if new_run_id is not None and (
            new_run_id in ("", ".", "..") or "/" in new_run_id or "\\" in new_run_id
        ):
            raise FlowError(
                (
                    f"--new-run-id {new_run_id!r} must be a single directory name with no "
                    "path separators or parent references."
                )
            )
        if planned_dir.exists():
            if not planned_dir.is_dir():
                raise ActuatorRefusal(
                    (
                        f"Cannot start pipeline in {planned_dir}: destination exists and is "
                        "not a directory. Nothing was written."
                    ),
                    code="refused",
                )
            markers = (
                "steps",
                _PIPELINE_STEPS_FILE,
                _PIPELINE_OPTIONS_FILE,
                *_PIPELINE_RECIPE_FILES,
                PHASES_FILE,
                "spend.json",
                "checkpoints",
                "step_provenance.json",
                *RUN_ARTIFACTS,
            )
            occupied = list(dict.fromkeys(n for n in markers if (planned_dir / n).exists()))
            if occupied:
                raise ActuatorRefusal(
                    (
                        "Refusing to start a fresh pipeline in occupied run directory "
                        f"{planned_dir} ({', '.join(occupied)}). Pass resume=True to "
                        "continue, overwrite=True to replace, or choose a separate --out "
                        "directory. Nothing was written."
                    ),
                    code="refused",
                    facts={"out": str(planned_dir), "existing": occupied},
                )
    if overwrite:
        refuse_overwrite_input_overlap(planned_dir, loaded)
    run_dir = claim_run_dir(target_root, new_run_id=new_run_id, overwrite=overwrite)
    if overwrite:
        _clean_pipeline_dir(run_dir)
    if resume:
        src_sp = resume_root / "spend.json"
        if src_sp.is_file():
            shutil.copy2(src_sp, run_dir / "spend.json")
        else:
            (run_dir / "spend.json").unlink(missing_ok=True)
    (run_dir / PHASES_FILE).write_text("", encoding="utf-8")
    _save_effective_pipeline_recipe(loaded, run_dir, run_options=run_options)
    return run_dir

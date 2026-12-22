"""Unified ``steps:`` pipeline execution state, managed rollout server setup, and step dispatch."""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.audit.evidence import write_with_digest
from actuator.recipes.contracts import get_block_executor
from actuator.recipes.pipeline._runtime_finalize import _bind_harness_pins, _finalize_pipeline_run
from actuator.recipes.pipeline._runtime_resolve import (
    _BARE_STEP_ARTIFACT_ORDER as _BARE_STEP_ARTIFACT_ORDER,
    _StepResolveMixin,
)
from actuator.recipes.pipeline._runtime_setup import (
    _PIPELINE_STEPS_FILE,
    _STOP_SENTINEL,
    _check_docker_preflight,
    _check_merge_base_before_coopt,
    _check_reflection_preflight,
    _prepare_pipeline_run_dir,
    _restore_resumed_prefix,
    _setup_managed_vllm,
    pipeline_run_is_finished as pipeline_run_is_finished,
)
from actuator.recipes.pipeline.receipts import (
    _PERSISTED_RUN_OPTIONS,
    _build_coopt_eval_state,
    _canonicalize_pctx_paths,
    _canonicalize_run_path,
    _eval_measurement_resume_fields,
    _evaluate_promoted_eval_gate,
    _pipeline_training_effort,
    _step_config_digest,
    _step_provenance_entry,
    load_effective_pipeline_options,
)
from actuator.recipes.pipeline.single_run import (
    _pipeline_budget_proxy,
    _pipeline_spend_scope,
    _say,
    run_pipeline,
)
from actuator.recipes.pipeline.types import (
    _STEP_FORMAT_TO_SEQ_KIND,
    EXIT_OK,
    ArtifactRecord,
    FlowError,
    PipelineContext,
    PipelineResult,
    StageRecord,
    _compute_artifact_digest,
    _phase,
    _write_json_atomic,
)
from actuator.recipes.pipeline.validate import validate_document
from actuator.recipes.schema import ApplianceRecipe, load_recipe_or_pipeline
from actuator.recipes.stages import (
    PipelineRecipe,
    StepExecutionResult,
    StepSpec,
    validate_acl_scope,
)

_PASSTHROUGH_STATE_OPTS = (
    "gpus",
    "export_mode",
    "rollout_runner",
    "hygiene_runner",
    "reflection_lm_fn",
    "proposer_fn",
    "continuation_verifier",
    "rewriter_fn",
    "semantic_floor_guard",
    "dev_evaluator",
    "mlx_episodes",
    "reflection_model",
    "reflection_api_base",
    "llm_url",
    "guard_url",
    "step_executor",
)
_RUNTIME_OPTIONS = frozenset(
    {
        "out_dir",
        "overwrite",
        "resume",
        "resume_from",
        "dry_run",
        "verbose",
        "new_run_id",
        "strict_gate",
        "export_anyway",
        "calibration_data",
        "eval_data",
        *_PASSTHROUGH_STATE_OPTS,
    }
)


@dataclass
class StepRunState(_StepResolveMixin):
    """Shared mutable execution state passed to every modular block executor."""

    pipeline: PipelineRecipe
    enabled_steps: list[StepSpec]
    run_dir: Path
    verbose: bool = False
    strict_gate: bool = False
    gpus: int | None = None
    export_mode: str | None = None
    export_anyway: bool = False
    calibration_data: str | None = None
    eval_data: str | None = None
    rollout_runner: Any | None = None
    hygiene_runner: Any | None = None
    reflection_lm_fn: Any | None = None
    proposer_fn: Any | None = None
    continuation_verifier: Any | None = None
    rewriter_fn: Any | None = None
    semantic_floor_guard: Any | None = None
    dev_evaluator: Any | None = None
    mlx_episodes: Any | None = None
    reflection_model: str | None = None
    reflection_api_base: str | None = None
    llm_url: str | None = None
    guard_url: str | None = None
    step_executor: Callable[..., PipelineResult] | None = None
    managed_vllm_base: str | None = None
    pipeline_sleep_level: int = 1
    register_live_loras: bool = False
    live_guard_eligible: bool = True
    pipeline_effort: str | None = None
    has_qualify_step: bool = False
    step_idx: int = 0
    step_t0: float = 0.0
    stop_pipeline: bool = False
    resuming: bool = False
    resume_from: Path | None = None
    resumed_prefix_len: int = 0
    live_steps_state: list[dict[str, Any]] = field(default_factory=list)
    step_results: list[StepExecutionResult] = field(default_factory=list)
    stage_records: list[StageRecord] = field(default_factory=list)
    artifacts: dict[tuple[str, str], Path | None] = field(default_factory=dict)
    objects: dict[tuple[str, str], Any] = field(default_factory=dict)
    task_dirs_cache: dict[str, dict[str, Path]] = field(default_factory=dict)
    pipeline_ctx: PipelineContext = field(default_factory=PipelineContext)
    synthesized_tasks_dir: Path | None = None
    acl_filtered_path: Path | None = None
    company_brain_dataset_path: Path | None = None
    company_brain_skill_cards_dir: Path | None = None
    company_brain_provenance: dict[str, Any] = field(
        default_factory=lambda: {
            "source_doc_shas": [],
            "mode": None,
            "target_acl_scope": None,
            "store_dir": None,
            "out_dir": None,
            "manifest_paths": [],
        }
    )
    has_company_brain_provenance: bool = False
    hygiene_report: Any | None = None
    split_obj: Any | None = None
    latest_adapter_path: Path | None = None
    latest_model_artifact: tuple[Path, str] | None = None
    latest_cartridge_path: Path | None = None
    latest_specialist_artifact: tuple[Path, str] | None = None
    step_acl_scopes: dict[str, str] = field(default_factory=dict)
    latest_model_acl: str | None = None
    latest_16bit_acl: str | None = None
    latest_adapter_acl: str | None = None
    latest_acl_filter_acl: str | None = None
    latest_company_brain_acl: str | None = None
    latest_specialist_acl: str | None = None
    promoted_eval_outcomes: list[dict[str, Any]] = field(default_factory=list)
    latest_eval_verdict_dict: dict[str, Any] | None = None
    latest_eval_verdict_path: Path | None = None
    latest_eval_verdict_step_id: str | None = None
    latest_eval_measurement_files: dict[str, Path] = field(default_factory=dict)
    latest_harness_patch: Any | None = None
    latest_verdict: Any | None = None
    latest_coopt_report: Any | None = None
    coopt_test_rollouts: dict[str, list[Any]] | None = None
    coopt_test_k: int | None = None
    coopt_test_effort: str | None = None
    coopt_eval_meta: dict[str, Any] | None = None
    coopt_eval_metas: dict[str, dict[str, Any]] = field(default_factory=dict)
    coopt_reports_by_step: dict[str, Any] = field(default_factory=dict)
    coopt_test_rollouts_by_step: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    split_digests: dict[str, str] = field(default_factory=dict)
    test_reads: int = 0
    trained_reasoning_by_step: dict[str, dict[str, Any]] = field(default_factory=dict)
    served_by_vllm: dict[str, bool] = field(default_factory=dict)
    rollout_concurrency: dict[str, int] = field(default_factory=dict)
    bridges_used: list[Any] = field(default_factory=list)
    harnesses_used: set[str] = field(default_factory=set)
    step_provenance_chain: dict[str, dict[str, Any]] = field(default_factory=dict)
    canonical_run_paths: dict[str, str] = field(default_factory=dict)
    active_step_config_sha256: dict[str, str] = field(default_factory=dict)

    def prev_step_ids(self) -> set[str]:
        return {s.id for s in self.enabled_steps[: self.step_idx]}

    def record_step_running(self, idx: int, step: StepSpec, step_dir: Path) -> None:
        cfg_sha = _step_config_digest(step, self.pipeline, state=self)
        self.active_step_config_sha256[step.id] = cfg_sha
        eff_acl = str(
            step.config.get("target_acl_scope")
            or step.config.get("output_acl_scope")
            or self.pipeline.effective_acl_scope(step)
        )
        entry = {
            "step_id": step.id,
            "kind": step.kind,
            "status": "running",
            "artifact_kind": None,
            "artifact_path": None,
            "receipt_path": None,
            "metrics": {},
            "elapsed_s": 0.0,
            "step_config_sha256": cfg_sha,
            "acl_scope": eff_acl,
        }
        self.live_steps_state[idx] = entry
        (step_dir / "step_result.json.sha256").unlink(missing_ok=True)
        _write_json_atomic(step_dir / "step_result.json", entry)
        _write_json_atomic(self.run_dir / _PIPELINE_STEPS_FILE, self.live_steps_state)
        _phase(self.run_dir, step.kind, "started")

    def record_step_done(
        self, idx: int, res: StepExecutionResult, step_dir: Path, *, emit_phase: bool = True
    ) -> None:
        self.step_results.append(res)
        payload = res.to_dict()
        self.live_steps_state[idx] = payload
        step_obj = self.enabled_steps[idx]
        cfg_sha = self.active_step_config_sha256.get(step_obj.id) or _step_config_digest(
            step_obj, self.pipeline, state=self
        )
        if res.status == "ok":
            if res.artifact_kind and res.artifact_path is not None and res.kind != "coopt":
                self.artifacts.setdefault(
                    (res.step_id, str(res.artifact_kind)), Path(res.artifact_path)
                )
            rec = self.pipeline_ctx.lookup_artifact(
                step_id=res.step_id, kind=res.artifact_kind, path=res.artifact_path
            )
            step_arts = {
                str(ak): str(ap)
                for (sid, ak), ap in self.artifacts.items()
                if sid == res.step_id and ap is not None
            }
            step_digests = {
                ak: d
                for ak, ap in step_arts.items()
                if (d := _compute_artifact_digest(ap, step_dir)) is not None
            }
            sec_objs = {
                str(ok): dict(ov)
                for (sid, ok), ov in self.objects.items()
                if sid == res.step_id and isinstance(ov, Mapping)
            }
            hp_obj = self.objects.get((res.step_id, "harness_patch"))
            hv_obj = self.objects.get((res.step_id, "verdict"))
            promo_ref = next(
                (
                    e
                    for e in reversed(self.promoted_eval_outcomes)
                    if e.get("step_id") == res.step_id
                ),
                None,
            )
            coopt_eval = _build_coopt_eval_state(self) if res.kind == "coopt" else None
            art_digest = (
                _compute_artifact_digest(str(res.artifact_path), step_dir)
                if res.artifact_path
                else None
            )
            em_fields = _eval_measurement_resume_fields(
                step_dir,
                latest_mf=(
                    self.latest_eval_measurement_files
                    if self.latest_eval_verdict_step_id == res.step_id
                    else None
                ),
                metrics=res.metrics,
                promo=promo_ref,
            )
            if promo_ref is not None:
                if art_digest and not promo_ref.get("verdict_digest"):
                    promo_ref["verdict_digest"] = art_digest
                if isinstance(
                    em_fields.get("eval_measurement_digests"), Mapping
                ) and not promo_ref.get("eval_measurement_digests"):
                    promo_ref["eval_measurement_digests"] = dict(
                        em_fields["eval_measurement_digests"]
                    )
            promo = dict(promo_ref) if promo_ref is not None else None
            step_acl = validate_acl_scope(
                str(
                    self.step_acl_scopes.get(res.step_id)
                    or step_obj.config.get("target_acl_scope")
                    or step_obj.config.get("output_acl_scope")
                    or self.pipeline.effective_acl_scope(step_obj)
                )
            )
            pctx_dict = self.pipeline_ctx.to_provenance_dict()
            self.canonical_run_paths.update(
                _canonicalize_pctx_paths(
                    pctx_dict, self.run_dir, self.resume_from, self.canonical_run_paths
                )
            )
            canon_art = _canonicalize_run_path(
                res.artifact_path, self.run_dir, self.resume_from, self.canonical_run_paths
            )
            rstate = {
                "step_config_sha256": cfg_sha,
                "artifact_digest": art_digest,
                "canonical_artifact_path": canon_art,
                "acl_scope": step_acl,
                "pipeline_context": pctx_dict,
                **(
                    {"canonical_run_paths": dict(self.canonical_run_paths)}
                    if self.canonical_run_paths
                    else {}
                ),
                "step_artifacts": step_arts,
                "step_artifact_digests": step_digests,
                "test_reads": int(self.test_reads),
                **({"secondary_objects": sec_objs} if sec_objs else {}),
                **({"split_digests": dict(self.split_digests)} if self.split_digests else {}),
                **(
                    {"trained_reasoning": dict(self.trained_reasoning_by_step[res.step_id])}
                    if res.step_id in self.trained_reasoning_by_step
                    else {}
                ),
                **em_fields,
                **({"promoted_eval_outcome": promo} if promo is not None else {}),
                **(
                    {"harness_patch_meta": hp_obj.to_dict()}
                    if hp_obj is not None and hasattr(hp_obj, "to_dict")
                    else {}
                ),
                **(
                    {"harness_verdict_meta": hv_obj.to_dict()}
                    if res.kind == "eval_harness"
                    and hv_obj is not None
                    and hasattr(hv_obj, "to_dict")
                    else {}
                ),
                **({"coopt_eval_state": coopt_eval} if coopt_eval is not None else {}),
                **(
                    {"company_brain_provenance": dict(self.company_brain_provenance)}
                    if self.has_company_brain_provenance
                    else {}
                ),
                **(
                    {"vocab_trim": dict(self.pipeline_ctx.vocab_trim)}
                    if self.pipeline_ctx.vocab_trim
                    else {}
                ),
                **(
                    {"vocab_trim_keep_ids": list(self.pipeline_ctx.vocab_trim_keep_ids)}
                    if self.pipeline_ctx.vocab_trim_keep_ids
                    else {}
                ),
                **(
                    {"originating_run_dir": str(rec.originating_run_dir)}
                    if rec and rec.originating_run_dir
                    else {}
                ),
                **(
                    {"peft_adapter_path": str(rec.peft_adapter_path)}
                    if rec and rec.peft_adapter_path
                    else {}
                ),
                **(
                    {"source_reference_16bit": rec.source_reference_16bit}
                    if rec and rec.source_reference_16bit
                    else {}
                ),
                **(
                    {"calibration_data": rec.calibration_data}
                    if rec and rec.calibration_data
                    else {}
                ),
                **(
                    {
                        "quantized_runtime": rec.quantized_runtime,
                        "quantized_seq_kind": rec.quantized_seq_kind,
                    }
                    if rec and rec.quantized_runtime
                    else {}
                ),
                **(
                    {"company_brain_skill_cards_dir": str(self.company_brain_skill_cards_dir)}
                    if res.kind == "company_brain" and self.company_brain_skill_cards_dir
                    else {}
                ),
            }
            write_with_digest(
                step_dir / "step_result.json",
                (
                    json.dumps({**payload, "resume_state": rstate}, indent=2, sort_keys=True) + "\n"
                ).encode("utf-8"),
            )
            self.step_provenance_chain[step_obj.id] = _step_provenance_entry(
                cfg_sha=cfg_sha,
                art_kind=res.artifact_kind,
                art_path=res.artifact_path,
                art_digest=art_digest,
                step_digests=step_digests,
                acl=step_acl,
                run_dir=self.run_dir,
                resume_from=self.resume_from,
                canonical_art_path=canon_art,
            )
        else:
            (step_dir / "step_result.json.sha256").unlink(missing_ok=True)
            _write_json_atomic(
                step_dir / "step_result.json",
                {
                    **payload,
                    "step_config_sha256": cfg_sha,
                    "acl_scope": self.step_acl_scopes.get(res.step_id)
                    or str(
                        step_obj.config.get("target_acl_scope")
                        or step_obj.config.get("output_acl_scope")
                        or self.pipeline.effective_acl_scope(step_obj)
                    ),
                },
            )
        _write_json_atomic(self.run_dir / _PIPELINE_STEPS_FILE, self.live_steps_state)
        if emit_phase:
            _phase(self.run_dir, res.kind, "done")

    def complete_step(self, step: StepSpec, step_dir: Path, **opts: Any) -> None:
        elapsed = float(opts.get("elapsed_s", time.perf_counter() - self.step_t0))
        res = StepExecutionResult(
            step_id=step.id,
            kind=step.kind,
            status=opts.get("status", "ok"),
            artifact_kind=opts.get("artifact_kind"),
            artifact_path=opts.get("artifact_path"),
            receipt_path=opts.get("receipt_path"),
            metrics=dict(opts.get("metrics") or {}),
            elapsed_s=elapsed,
            error=opts.get("error"),
        )
        self.record_step_done(
            self.step_idx, res, step_dir, emit_phase=bool(opts.get("emit_phase", True))
        )
        self.stage_records.append(
            StageRecord(
                step.id,
                str(opts.get("stage_status", res.status)),
                elapsed,
                str(opts.get("detail", step.kind)),
            )
        )

    def fail_and_skip_remaining(
        self,
        step: StepSpec,
        step_dir: Path,
        *,
        error: str,
        skip_reason: str | None = None,
        **opts: Any,
    ) -> None:
        self.complete_step(
            step,
            step_dir,
            status="failed",
            stage_status=opts.pop("stage_status", "failed"),
            error=error,
            detail=opts.pop("detail", error),
            **opts,
        )
        reason = skip_reason or f"Skipped because prior step {step.id!r} failed."
        for rem_idx in range(self.step_idx + 1, len(self.enabled_steps)):
            rem = self.enabled_steps[rem_idx]
            rem_dir = self.run_dir / "steps" / rem.id
            rem_dir.mkdir(parents=True, exist_ok=True)
            self.record_step_done(
                rem_idx,
                StepExecutionResult(step_id=rem.id, kind=rem.kind, status="skipped", error=reason),
                rem_dir,
                emit_phase=False,
            )
            self.stage_records.append(
                StageRecord(rem.id, "skipped", 0.0, f"skipped after {step.id} failed")
            )
        self.stop_pipeline = True

    def record_weight_artifact(
        self,
        step: StepSpec,
        path: Path,
        kind: str,
        *,
        acl_scope: str | None,
        training_run_dir: Path | None = None,
        originating_run_known: bool = True,
        retained_peft: Path | None = None,
    ) -> None:
        self.artifacts[(step.id, kind)] = path
        if acl_scope:
            self.step_acl_scopes[step.id] = self.latest_model_acl = acl_scope
        self.latest_model_artifact = (path, kind)
        if kind == "adapter":
            self.latest_adapter_path = path
            if acl_scope:
                self.latest_adapter_acl = acl_scope
            self.pipeline_ctx.record_adapter(
                path,
                step_id=step.id,
                training_run_dir=training_run_dir,
                originating_run_known=originating_run_known,
                acl_scope=acl_scope,
            )
        elif kind == "lora_gguf":
            self.latest_adapter_path = retained_peft
            if retained_peft is not None:
                self.artifacts[(step.id, "adapter")] = retained_peft
                if acl_scope:
                    self.latest_adapter_acl = acl_scope
            self.pipeline_ctx.record_lora_gguf(
                path,
                step_id=step.id,
                peft_adapter_path=retained_peft,
                training_run_dir=training_run_dir,
                originating_run_known=originating_run_known,
                acl_scope=acl_scope,
            )
        elif kind == "merged":
            self.latest_adapter_path = None
            if acl_scope:
                self.latest_16bit_acl = acl_scope
                self.latest_adapter_acl = None
            self.pipeline_ctx.record_16bit(
                path,
                step_id=step.id,
                training_run_dir=training_run_dir,
                originating_run_known=originating_run_known,
                acl_scope=acl_scope,
            )

    def record_quantized_artifact(self, step: StepSpec, path: Path, fmt: str, **opts: Any) -> None:
        self.artifacts[(step.id, fmt)] = path
        self.latest_adapter_path = None
        self.latest_model_artifact = (path, fmt)
        acl_scope = opts.get("acl_scope")
        if acl_scope:
            self.latest_model_acl, self.latest_adapter_acl, self.step_acl_scopes[step.id] = (
                acl_scope,
                None,
                acl_scope,
            )
        self.pipeline_ctx.record_quantized(
            path,
            step_id=step.id,
            fmt=fmt,
            runtime=str(opts.get("runtime") or fmt),
            seq_kind=str(opts.get("seq_kind") or _STEP_FORMAT_TO_SEQ_KIND.get(fmt, fmt)),
            source_reference_16bit=str(opts.get("source_16bit") or ""),
            calibration_data=opts.get("calibration_data"),
            training_run_dir=opts.get("training_run_dir"),
            originating_run_known=bool(opts.get("originating_run_known", True)),
            acl_scope=acl_scope,
        )

    def record_specialist_artifact(
        self, step: StepSpec, path: Path, kind: str, **opts: Any
    ) -> None:
        acl_scope = opts.get("acl_scope")
        if opts.get("stamp_acl") and acl_scope:
            self.stamp_specialist_acl(path, acl_scope, opts.get("receipt_path"))
        self.artifacts[(step.id, kind)] = self.artifacts[(step.id, "bundle")] = path
        self.latest_specialist_artifact = (path, kind)
        if kind == "cartridge_bundle":
            self.latest_cartridge_path = path
        if acl_scope:
            self.latest_specialist_acl = self.step_acl_scopes[step.id] = acl_scope
        self.pipeline_ctx.register_artifact(
            ArtifactRecord(
                path=path,
                kind=kind,
                step_id=step.id,
                originating_run_dir=opts.get("originating_run_dir"),
                originating_run_known=bool(opts.get("originating_run_known", True)),
                acl_scope=acl_scope,
            ),
            set_active=False,
        )

    def record_eval_verdict(
        self,
        step: StepSpec,
        step_dir: Path,
        *,
        verdict_path: Path,
        metadata: dict[str, Any],
        measurement_files: Mapping[str, Path],
        strict_gate: bool,
        strict_err: str | None = None,
    ) -> None:
        self.artifacts[(step.id, "verdict")] = verdict_path
        self.objects[(step.id, "verdict")] = self.latest_eval_verdict_dict = metadata
        if strict_err is None:
            self.latest_eval_verdict_path = verdict_path
            self.latest_eval_verdict_step_id = step.id
            self.latest_eval_measurement_files = {
                str(k): Path(v) for k, v in measurement_files.items() if Path(v).is_file()
            }
        all_mf = {
            **(
                dict(metadata["measurement_files"])
                if isinstance(metadata.get("measurement_files"), Mapping)
                else {}
            ),
            **{str(k): str(v) for k, v in measurement_files.items()},
        }
        mf_digests = {
            str(k): d
            for k, p in all_mf.items()
            if p and (d := _compute_artifact_digest(str(p), step_dir)) is not None
        }
        entry = {
            "step_id": step.id,
            "kind": step.kind,
            "verdict_path": str(verdict_path),
            "verdict_digest": _compute_artifact_digest(str(verdict_path), step_dir),
            "eval_measurement_digests": mf_digests,
            "metadata": metadata,
            "strict_gate": strict_gate,
            "strict_gate_error": strict_err,
        }
        self.promoted_eval_outcomes.append(entry)
        fail_err = strict_err or (
            sg.reason
            if (
                strict_gate
                and (
                    sg := _evaluate_promoted_eval_gate([entry], strict_gate=True, base_gate=None)
                ).blocks_export
            )
            else None
        )
        if fail_err is not None:
            self.fail_and_skip_remaining(
                step,
                step_dir,
                error=fail_err,
                artifact_kind="verdict",
                artifact_path=verdict_path,
                metrics=metadata,
                skip_reason=f"Skipped because strict-gate step {step.id!r} failed.",
            )
            return
        self.complete_step(
            step,
            step_dir,
            artifact_kind="verdict",
            artifact_path=verdict_path,
            metrics=metadata,
            detail=str(verdict_path),
        )


def run_pipeline_recipe(pipeline: PipelineRecipe | str | Path, **options: Any) -> PipelineResult:
    """Execute a unified multi-step ``steps:`` :class:`PipelineRecipe` via lazy registered blocks."""
    bad = sorted(set(options) - _RUNTIME_OPTIONS)
    if bad:
        raise TypeError(
            f"run_pipeline_recipe() got unexpected keyword argument(s): {', '.join(bad)}"
        )
    options = {k: (os.fsdecode(v) if isinstance(v, os.PathLike) else v) for k, v in options.items()}
    loaded = load_recipe_or_pipeline(pipeline) if isinstance(pipeline, (str, Path)) else pipeline
    if isinstance(loaded, ApplianceRecipe):
        return run_pipeline(
            loaded,
            out_dir=options.get("out_dir"),
            overwrite=bool(options.get("overwrite", False)),
            dry_run=bool(options.get("dry_run", False)),
            verbose=bool(options.get("verbose", False)),
            new_run_id=options.get("new_run_id"),
            export_mode=options.get("export_mode"),
        )
    dry_run = bool(options.get("dry_run", False))
    verbose = bool(options.get("verbose", False))
    target_root = (
        Path(options["out_dir"]) if options.get("out_dir") is not None else Path(loaded.report)
    )
    planned_dir = target_root / options["new_run_id"] if options.get("new_run_id") else target_root
    resume = bool(options.get("resume", False))
    overwrite = bool(options.get("overwrite", False))
    resume_root = (
        Path(options["resume_from"])
        if (resume and options.get("resume_from") is not None)
        else planned_dir
    )
    eff_opts = dict(options)
    if resume and not dry_run:
        saved_opts = load_effective_pipeline_options(resume_root)
        for bk in ("strict_gate", "export_anyway"):
            eff_opts[bk] = bool(eff_opts.get(bk) or saved_opts.get(bk, False))
        for ok in _PERSISTED_RUN_OPTIONS:
            if (
                ok not in ("strict_gate", "export_anyway")
                and eff_opts.get(ok) is None
                and saved_opts.get(ok) is not None
            ):
                eff_opts[ok] = saved_opts[ok]
    enabled_steps = list(loaded.enabled_steps())
    if not dry_run:
        from actuator.cli.launch import ensure_persistent_compile_caches

        ensure_persistent_compile_caches()
    _check_docker_preflight(loaded, enabled_steps, eff_opts)
    has_refl = bool(
        eff_opts.get("proposer_fn") is not None
        or eff_opts.get("reflection_lm_fn") is not None
        or str(eff_opts.get("reflection_model") or "").strip()
    )
    _, val_report = validate_document(
        loaded,
        processes=eff_opts.get("gpus"),
        has_reflection_lm=has_refl,
        export_mode=eff_opts.get("export_mode"),
    )
    for warn in val_report.warnings:
        _say(verbose, f"advisory: {warn}")
    if dry_run:
        return PipelineResult(
            run_dir=planned_dir,
            verdict="dry_run",
            receipt_path=None,
            artifact_path=None,
            exit_code=EXIT_OK,
            receipt=None,
        )
    _check_reflection_preflight(enabled_steps, eff_opts)
    _check_merge_base_before_coopt(enabled_steps)

    from actuator.recipes.blocks import register_builtin_blocks

    register_builtin_blocks()
    with contextlib.ExitStack() as stack:
        _bind_harness_pins(stack, loaded)
        managed_vllm = _setup_managed_vllm(stack, loaded, enabled_steps, eff_opts)
        run_dir = _prepare_pipeline_run_dir(
            loaded,
            target_root,
            planned_dir,
            new_run_id=eff_opts.get("new_run_id"),
            overwrite=overwrite,
            resume=resume,
            resume_root=resume_root,
            run_options=eff_opts,
        )
        spend_ledger = stack.enter_context(
            _pipeline_spend_scope(_pipeline_budget_proxy(loaded, enabled_steps), run_dir)
        )
        state = StepRunState(
            pipeline=loaded,
            enabled_steps=enabled_steps,
            run_dir=run_dir,
            verbose=verbose,
            strict_gate=bool(eff_opts.get("strict_gate", False)),
            export_anyway=bool(eff_opts.get("export_anyway", False)),
            calibration_data=eff_opts.get("calibration_data") or loaded.calibration_data,
            eval_data=eff_opts.get("eval_data") or loaded.eval_data,
            managed_vllm_base=managed_vllm,
            resuming=resume,
            resume_from=resume_root if resume else None,
            pipeline_sleep_level=max(
                (int(s.config.get("vllm_sleep_level") or 1) for s in enabled_steps), default=1
            ),
            register_live_loras=bool(
                managed_vllm is not None or eff_opts.get("rollout_runner") is None
            ),
            live_guard_eligible=bool(eff_opts.get("rollout_runner") is None),
            pipeline_effort=_pipeline_training_effort(loaded, enabled_steps, run_dir),
            has_qualify_step=any(s.kind == "qualify" for s in enabled_steps),
            pipeline_ctx=PipelineContext(
                behavioral_baseline=None,
                reference_16bit=loaded.model,
                latest_active_kind="16bit" if loaded.model else None,
            ),
            live_steps_state=[
                {
                    "step_id": s.id,
                    "kind": s.kind,
                    "status": "pending",
                    "artifact_kind": None,
                    "artifact_path": None,
                    "receipt_path": None,
                    "metrics": {},
                    "elapsed_s": 0.0,
                }
                for s in enabled_steps
            ],
            **{k: eff_opts.get(k) for k in _PASSTHROUGH_STATE_OPTS},
        )
        if resume:
            _restore_resumed_prefix(state, resume_root)
        _write_json_atomic(run_dir / _PIPELINE_STEPS_FILE, state.live_steps_state)
        started_all = time.perf_counter()
        _run_step_loop(state)
        return _finalize_pipeline_run(loaded, state, started_all, spend_ledger)


def _run_step_loop(state: StepRunState) -> None:
    for idx, step in enumerate(state.enabled_steps):
        if idx < state.resumed_prefix_len:
            continue
        if (state.run_dir / _STOP_SENTINEL).exists():
            for rem_idx in range(idx, len(state.enabled_steps)):
                rem = state.enabled_steps[rem_idx]
                (rem_dir := state.run_dir / "steps" / rem.id).mkdir(parents=True, exist_ok=True)
                state.record_step_done(
                    rem_idx,
                    StepExecutionResult(
                        step_id=rem.id,
                        kind=rem.kind,
                        status="stopped",
                        error="Stopped at step boundary as requested.",
                    ),
                    rem_dir,
                    emit_phase=False,
                )
                state.stage_records.append(StageRecord(rem.id, "stopped", 0.0, "stop requested"))
            break
        (step_dir := state.run_dir / "steps" / step.id).mkdir(parents=True, exist_ok=True)
        state.step_idx = idx
        state.step_t0 = time.perf_counter()
        state.record_step_running(idx, step, step_dir)
        _say(state.verbose, f"step {step.id} ({step.kind}) starting")
        try:
            executor = get_block_executor(step.kind)
        except KeyError as exc:
            raise FlowError(
                f"Unsupported pipeline step kind {step.kind!r} on step {step.id!r}."
            ) from exc
        executor(state, step, step_dir)
        if state.stop_pipeline:
            break

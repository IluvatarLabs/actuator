"""Training block executors (all Stage-1 training kinds, shared-vLLM launch, and native MLX harness RL)."""

from __future__ import annotations

import contextlib
import json
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

from actuator.audit.evidence import digest_problems, write_with_digest
from actuator.errors import ActuatorRefusal
from actuator.recipes.blocks._train_step_mlx import (
    _check_acl_and_elig_batch as _check_acl_and_elig_batch,
    _collect_local_mlx_env_episodes as _collect_local_mlx_env_episodes,
    _enforce_mlx_split_hygiene as _enforce_mlx_split_hygiene,
    _format_mlx_prompt_ids as _format_mlx_prompt_ids,
    _load_mlx_batches as _load_mlx_batches,
    _load_mlx_rollout_episodes as _load_mlx_rollout_episodes,
    _resolve_mlx_harness_setup as _resolve_mlx_harness_setup,
    _run_mlx_harness_adapter,
)
from actuator.recipes.pipeline.receipts import _step_config_digest
from actuator.recipes.pipeline.runtime import StepRunState
from actuator.recipes.pipeline.single_run import run_pipeline
from actuator.recipes.pipeline.types import (
    _SPECIALIST_BUNDLE_KINDS,
    EXIT_OK,
    EXPORT_ADAPTER_DIR,
    RUN_ARTIFACTS,
    FlowError,
    PipelineResult,
    _extract_pinned_base_ref,
    _inspect_saved_weight_artifact_kind,
    checkpoint_problem,
)
from actuator.recipes.pipeline.validate import _compile_pipeline_step_recipe
from actuator.recipes.pipeline.vllm_client import (
    _normalize_vllm_base_url,
    _release_cuda_cache_if_loaded,
    _sleep_vllm_server,
    _wake_vllm_server,
)
from actuator.recipes.schema import ApplianceRecipe
from actuator.recipes.stages import StepSpec, is_local_mlx_harness_step


def execute_training_step(
    compiled: ApplianceRecipe,
    step_dir: Path,
    *,
    step_executor: Callable[..., PipelineResult] | None,
    shared_vllm_url: str | None,
    gpus: int | None,
    verbose: bool,
    overwrite: bool = False,
) -> PipelineResult:
    """Run one compiled training step, routing dedicated/async/sleep-wake vLLM through ``cli/launch.py``."""
    if step_executor is not None:
        return step_executor(compiled, out_dir=step_dir, overwrite=overwrite, verbose=verbose)
    from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server

    ts = compiled.trainer_settings
    tf = compiled.transform
    is_sleep = tf.execution_mode == "sleep_wake_1gpu"
    sleep_lvl = int(tf.vllm_sleep_level or 1)
    needs_launch = (
        is_dedicated_vllm_server(ts.vllm_mode, use_vllm=True)
        or tf.execution_mode in ("shared_vllm_async", "sleep_wake_1gpu")
        or bool(ts.use_vllm and (tf.harness or tf.harnesses))
    )
    if shared_vllm_url and is_sleep:
        _sleep_vllm_server(shared_vllm_url, sleep_level=sleep_lvl)
    try:
        if needs_launch:
            return _run_launched_training(
                compiled,
                step_dir,
                shared_vllm_url=shared_vllm_url,
                gpus=gpus,
                verbose=verbose,
                overwrite=overwrite,
            )
        return run_pipeline(compiled, out_dir=step_dir, overwrite=overwrite, verbose=verbose)
    finally:
        if shared_vllm_url and is_sleep:
            _release_cuda_cache_if_loaded()
            _wake_vllm_server(shared_vllm_url, sleep_level=sleep_lvl)


def _run_launched_training(
    compiled: ApplianceRecipe,
    step_dir: Path,
    *,
    shared_vllm_url: str | None,
    gpus: int | None,
    verbose: bool,
    overwrite: bool = False,
) -> PipelineResult:
    from actuator.cli import launch

    run_launch = getattr(launch, "run_training_step_with_launch", None)
    if callable(run_launch):
        rc = int(
            run_launch(
                compiled,
                step_dir,
                gpus=gpus,
                shared_vllm_url=_normalize_vllm_base_url(shared_vllm_url)
                if shared_vllm_url
                else None,
                overwrite=overwrite,
            )
        )
        rfile = step_dir / "receipt.json"
        rec_doc: dict[str, Any] | None = None
        if rfile.is_file():
            with contextlib.suppress(OSError, ValueError):
                loaded = json.loads(rfile.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    rec_doc = loaded
        art: Path | None = None
        if (
            isinstance(rec_doc, Mapping)
            and isinstance(rec_doc.get("export"), Mapping)
            and rec_doc["export"].get("path")
        ):
            cand = Path(str(rec_doc["export"]["path"]))
            if cand.exists():
                art = cand
        if art is None:
            for name in (EXPORT_ADAPTER_DIR, "export-native", "adapter", "model"):
                cand = step_dir / name
                if cand.is_dir():
                    art = cand
                    break
        verdict = (
            str((rec_doc.get("ship_gate") or {}).get("verdict") or "ok")
            if isinstance(rec_doc, Mapping)
            else ("ok" if rc == EXIT_OK else "failed")
        )
        return PipelineResult(
            run_dir=step_dir,
            verdict=verdict,
            receipt_path=rfile if rfile.is_file() else None,
            artifact_path=art,
            exit_code=rc,
            receipt=rec_doc,
        )
    if shared_vllm_url:
        prev = os.environ.get("ACTUATOR_VLLM_SERVER")
        os.environ["ACTUATOR_VLLM_SERVER"] = _normalize_vllm_base_url(shared_vllm_url)
        try:
            return run_pipeline(compiled, out_dir=step_dir, overwrite=overwrite, verbose=verbose)
        finally:
            if prev is None:
                os.environ.pop("ACTUATOR_VLLM_SERVER", None)
            else:
                os.environ["ACTUATOR_VLLM_SERVER"] = prev
    return run_pipeline(compiled, out_dir=step_dir, overwrite=overwrite, verbose=verbose)


def finalize_weight_training_artifact(
    compiled: ApplianceRecipe, step: StepSpec, step_dir: Path, sub: PipelineResult
) -> tuple[Path | None, Literal["adapter", "merged", "lora_gguf"], Path | None]:
    """Classify on-disk artifact, preserve retained PEFT adapter for ``lora_gguf``, and enforce ``export_mode: merged``."""
    art = sub.artifact_path
    kind = _inspect_saved_weight_artifact_kind(
        art,
        fallback_is_adapter=(compiled.lora is not None and compiled.export_mode == "adapter"),
        export_mode=compiled.export_mode,
    )
    if kind == "lora_gguf":
        retained: Path | None = None
        exp = sub.receipt.get("export") if isinstance(sub.receipt, Mapping) else None
        if (
            isinstance(exp, Mapping)
            and exp.get("adapter_path")
            and (c := Path(str(exp["adapter_path"]))).is_dir()
            and (c / "adapter_config.json").is_file()
        ):
            retained = c
        else:
            c = step_dir / EXPORT_ADAPTER_DIR
            if c.is_dir() and (c / "adapter_config.json").is_file():
                retained = c
        return art, "lora_gguf", retained
    wants_merged = (
        compiled.export_mode == "merged"
        or str(step.config.get("export_mode") or "").strip().lower() == "merged"
    )
    if (
        sub.exit_code == EXIT_OK
        and art is not None
        and wants_merged
        and kind == "adapter"
        and art.is_dir()
        and (art / "adapter_config.json").is_file()
    ):
        if (art / "actuator_gguf_base.json").is_file():
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} ({step.kind}) requested export_mode='merged' on "
                    f"packed-GGUF LoRA adapter {art}."
                ),
                code="compat_conflict",
                facts={"step_id": step.id},
            )
        from actuator.actuators import quantize

        checked = quantize.run_adapter(art, export_anyway=True)
        run_m, src_ad = (checked[0], checked[1]) if checked is not None else (None, art)
        merged = quantize.merged(run_m, src_ad, step_dir / "export-native")
        if _inspect_saved_weight_artifact_kind(merged, fallback_is_adapter=False) != "merged":
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} ({step.kind}) merge produced {merged} without valid "
                    "16-bit weights."
                ),
                code="compat_conflict",
                facts={"step_id": step.id},
            )
        return merged, "merged", None
    return art, kind, (art if kind == "adapter" else None)


_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def _allocate_isolated_exec_dir(step_dir: Path) -> Path:
    if any(
        (step_dir / n).exists()
        for n in (
            *RUN_ARTIFACTS,
            "checkpoints",
            "step_provenance.json",
            "mlx-adapter",
            EXPORT_ADAPTER_DIR,
        )
    ) or any(step_dir.glob("resume-*")):
        n = 1
        while (exec_dir := step_dir / f"resume-{n}").exists():
            n += 1
        exec_dir.mkdir(parents=True, exist_ok=True)
        return exec_dir
    return step_dir


def _read_verified_step_provenance(base: Path) -> tuple[str | None, str | None]:
    prov = base / "step_provenance.json"
    if (
        not prov.is_file()
        or not prov.with_name(prov.name + ".sha256").is_file()
        or digest_problems(prov)
    ):
        return None, None
    try:
        doc = json.loads(prov.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(doc, Mapping):
        return None, None
    return (
        doc["step_config_sha256"] if isinstance(doc.get("step_config_sha256"), str) else None
    ), (doc["acl_scope"] if isinstance(doc.get("acl_scope"), str) else None)


def _prepare_resumed_training_dir(
    state: StepRunState, step: StepSpec, step_dir: Path, compiled: ApplianceRecipe, *, eff_acl: str
) -> tuple[ApplianceRecipe, Path]:
    cur_sha = state.active_step_config_sha256.get(step.id) or _step_config_digest(
        step, state.pipeline, state=state
    )
    if state.resuming and compiled.trainer_settings.resume_from_checkpoint is None:
        roots = [step_dir] + (
            [state.resume_from / "steps" / step.id] if state.resume_from is not None else []
        )
        seen: set[Path] = set()
        candidates: list[tuple[int, float, Path]] = []
        for root in roots:
            for base in [root, *root.glob("resume-*")]:
                ck_dir = base / "checkpoints"
                if not ck_dir.is_dir():
                    continue
                rck = ck_dir.resolve()
                if rck in seen:
                    continue
                seen.add(rck)
                p_sha, p_acl = _read_verified_step_provenance(base)
                if p_sha != cur_sha or p_acl != eff_acl:
                    continue
                for c in ck_dir.iterdir():
                    m = _CKPT_RE.match(c.name)
                    if m and c.is_dir() and checkpoint_problem(c) is None:
                        candidates.append((int(m.group(1)), c.stat().st_mtime, c))
        if candidates:
            from actuator.recipes.schema import TrainingSettings

            best = max(candidates, key=lambda item: (item[0], item[1]))[2]
            tr_s = compiled.training
            compiled = compiled.model_copy(
                update={
                    "training": tr_s.model_copy(
                        update={"resume_from_checkpoint": str(best.resolve())}
                    )
                    if tr_s is not None
                    else TrainingSettings(resume_from_checkpoint=str(best.resolve()))
                }
            )
    exec_dir = _allocate_isolated_exec_dir(step_dir)
    write_with_digest(
        exec_dir / "step_provenance.json",
        (
            json.dumps(
                {"step_config_sha256": cur_sha, "acl_scope": eff_acl}, indent=2, sort_keys=True
            )
            + "\n"
        ).encode("utf-8"),
    )
    return compiled, exec_dir


def run_training_block(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    if (
        step.kind == "harness_adapter"
        and is_local_mlx_harness_step(step, top_harness=state.pipeline.harness)
        and state.step_executor is None
    ):
        _run_mlx_harness_adapter(state, step, step_dir)
        return
    from actuator.harness.contracts import QualifiedTaskSplit

    split_ref = state.resolve_split_input(step)
    if step.kind == "harness_adapter" and state.has_qualify_step and split_ref is None:
        raise FlowError(
            (
                f"Step {step.id!r} (harness_adapter) must declare a qualified_split input "
                "when qualify exists."
            )
        )
    if isinstance(split_ref, Path) and split_ref.is_file():
        split_ref = QualifiedTaskSplit.from_dict(json.loads(split_ref.read_text(encoding="utf-8")))
    train_ids: tuple[str, ...] | None = None
    if split_ref is not None and hasattr(split_ref, "train_ids"):
        train_ids = tuple(split_ref.train_ids)
        if not train_ids:
            from actuator.harness.contracts import empty_split_refusal

            raise empty_split_refusal(
                split_ref, what=f"step {step.id!r} ({step.kind})", missing="train_ids"
            )
    patch_in = state.resolve_patch_input(step)
    patch_dir = (
        Path(patch_in.patch_dir)
        if (
            patch_in is not None
            and hasattr(patch_in, "patch_dir")
            and getattr(patch_in, "promoted", True)
            and Path(patch_in.patch_dir).is_dir()
        )
        else (patch_in if isinstance(patch_in, Path) and patch_in.is_dir() else None)
    )
    prev_ids = state.prev_step_ids()
    state.assert_training_inputs_consumed(step, prev_ids)
    init_ad = state.resolve_artifact_path(step, "adapter", "adapter")
    ds_in = state.resolve_step_dataset_input(step, prev_ids)
    m_ov, used_ext = state.resolve_training_model_override(step)
    acls = state.collect_input_acl_sources(step, prev_ids)
    if not used_ext and m_ov is not None and state.latest_16bit_acl:
        acls.append(("latest_16bit", state.latest_16bit_acl))
    eff_acl = state.enforce_consumed_acls(
        step,
        str(
            step.config.get("target_acl_scope")
            or step.config.get("output_acl_scope")
            or state.pipeline.effective_acl_scope(step)
        ),
        acls,
    )
    compiled = _compile_pipeline_step_recipe(
        state.pipeline,
        step,
        parent_out=state.run_dir,
        task_ids=train_ids,
        harness_patch_dir=patch_dir,
        init_adapter_path=str(init_ad) if init_ad else None,
        model_override=m_ov,
        dataset_override=ds_in,
        synthesized_tasks_dir=state.synthesized_tasks_dir,
        acl_filtered_path=state.acl_filtered_path,
        company_brain_dataset_path=state.company_brain_dataset_path,
        company_brain_skill_cards_dir=state.company_brain_skill_cards_dir,
    )
    tf_kind = compiled.transform.kind
    rev = (
        str(compiled.model_args.get("revision"))
        if isinstance(compiled.model_args, Mapping) and compiled.model_args.get("revision")
        else None
    )
    if tf_kind not in ("cartridge", "decision", "router", "reward_head"):
        state.pipeline_ctx.capture_initial_baseline(compiled.model, revision=rev)
    if tf_kind == "grpo" and (compiled.transform.harness or compiled.transform.harnesses):
        from actuator.harness.contracts import harness_training_reasoning_effort, reasoning_setting

        state.trained_reasoning_by_step[step.id] = reasoning_setting(
            harness_training_reasoning_effort(compiled)
        )
    compiled, exec_dir = _prepare_resumed_training_dir(
        state, step, step_dir, compiled, eff_acl=eff_acl
    )
    step_gpus = int(step.config["gpus"]) if step.config.get("gpus") is not None else state.gpus
    sub = execute_training_step(
        compiled,
        exec_dir,
        step_executor=state.step_executor,
        shared_vllm_url=state.managed_vllm_base,
        gpus=step_gpus,
        verbose=state.verbose,
        overwrite=False,
    )
    final_p = sub.artifact_path
    retained = None
    if tf_kind in ("cartridge", "decision", "router", "reward_head"):
        art_kind: Any = f"{tf_kind}_bundle"
    else:
        final_p, art_kind, retained = finalize_weight_training_artifact(
            compiled, step, exec_dir, sub
        )
        state.pipeline_ctx.pin_initial_baseline(
            _extract_pinned_base_ref(
                adapter_dir=retained,
                receipt=sub.receipt,
                fallback_model=compiled.model,
                fallback_revision=rev,
            )
        )
    if sub.exit_code == EXIT_OK and final_p is not None:
        if art_kind in _SPECIALIST_BUNDLE_KINDS:
            state.record_specialist_artifact(
                step,
                final_p,
                str(art_kind),
                acl_scope=eff_acl,
                originating_run_dir=exec_dir,
                receipt_path=sub.receipt_path,
                stamp_acl=True,
            )
        else:
            state.record_weight_artifact(
                step,
                final_p,
                str(art_kind),
                acl_scope=eff_acl,
                training_run_dir=exec_dir,
                retained_peft=retained,
            )
    tr_blk = sub.receipt.get("training") if isinstance(sub.receipt, Mapping) else None
    steps_done = tr_blk.get("steps_completed") if isinstance(tr_blk, Mapping) else None
    metrics = {
        "verdict": sub.verdict,
        "exit_code": sub.exit_code,
        **({"steps_completed": steps_done} if steps_done is not None else {}),
    }
    if sub.exit_code != EXIT_OK:
        state.fail_and_skip_remaining(
            step,
            step_dir,
            error=f"Training step {step.id!r} exited with code {sub.exit_code}.",
            artifact_kind=art_kind,
            artifact_path=final_p,
            receipt_path=sub.receipt_path,
            metrics=metrics,
            stage_status=sub.verdict,
        )
        return
    state.complete_step(
        step,
        step_dir,
        artifact_kind=art_kind,
        artifact_path=final_p,
        receipt_path=sub.receipt_path,
        metrics=metrics,
        stage_status=sub.verdict,
    )

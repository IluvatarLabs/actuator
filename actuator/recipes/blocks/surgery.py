"""Directional weight surgery block: unified abliterate (actuator, spellbreaker, heretic)."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.recipes.blocks.train_step import execute_training_step
from actuator.recipes.compat.rules_compose import compile_abliterate_surgery_settings
from actuator.recipes.pipeline.runtime import StepRunState
from actuator.recipes.pipeline.types import (
    _STEP_FORMAT_TO_SEQ_KIND,
    EXIT_OK,
    _extract_pinned_base_ref,
)
from actuator.recipes.pipeline.validate import _compile_pipeline_step_recipe
from actuator.recipes.stages import StepSpec, parse_step_input_ref

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HERETIC_RESERVED_PARAMS = frozenset({"model", "save_directory", "output_dir", "out_dir"})


def _resolve_surgery_source(
    state: StepRunState, step: StepSpec, prev_ids: set[str]
) -> tuple[str | None, str, Path | str | None, Path | None, tuple[str, str] | None]:
    """Resolve source artifact in exact precedence order without letting stale 16-bit shadow active adapters."""
    ab_adapter = state.resolve_artifact_path(step, "adapter", "adapter")
    model_keys = [
        (k, ref)
        for k, ref in step.inputs.items()
        if str(k).strip().lower().replace("-", "_") in ("model", "merged")
        or (
            (p := parse_step_input_ref(ref, known_step_ids=prev_ids)) is not None
            and p[0] == "step"
            and str(p[2] or "").strip().lower().replace("-", "_") == "merged"
        )
    ]
    if len(model_keys) > 1:
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (abliterate) declares multiple model inputs ("
                f"{sorted(k for k, _ in model_keys)})."
            ),
            code="unconsumed_step_input",
            facts={"step_id": step.id},
        )
    explicit_model = (
        Path(
            state.resolve_parsed_ref(
                step,
                model_keys[0][0],
                model_keys[0][1],
                prefer_objects=False,
                expected_artifact="merged",
            )
        )
        if model_keys
        else None
    )
    cfg_m = step.config.get("model")
    rec_m = step.recipe.get("model") if isinstance(step.recipe, Mapping) else None
    if ab_adapter is not None:
        rec = state.pipeline_ctx.lookup_artifact(path=ab_adapter)
        origin = (
            rec.originating_run_dir
            if (rec and rec.originating_run_known)
            else (ab_adapter.parent if (ab_adapter.parent / "receipt.json").is_file() else None)
        )
        return str(ab_adapter), "peft-adapter", None, origin, None
    if explicit_model is not None:
        rec = state.pipeline_ctx.lookup_artifact(path=explicit_model)
        return (
            str(explicit_model),
            "hf-16bit",
            explicit_model,
            (rec.originating_run_dir if (rec and rec.originating_run_known) else None),
            None,
        )
    if (isinstance(cfg_m, str) and cfg_m.strip()) or (isinstance(rec_m, str) and rec_m.strip()):
        return str(cfg_m or rec_m).strip(), "hf-16bit", None, None, None
    act = state.pipeline_ctx.active_weight
    if act is not None:
        if act.kind in _STEP_FORMAT_TO_SEQ_KIND:
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} (abliterate) cannot run on quantized artifact "
                    f"{act.path} ({act.kind})."
                ),
                code="surgery_after_quantize",
                facts={"step_id": step.id, "active_kind": act.kind},
            )
        origin = act.originating_run_dir if act.originating_run_known else None
        if act.kind == "adapter":
            acl_src = (
                ("active_adapter", act.acl_scope)
                if act.acl_scope
                else (
                    ("latest_adapter", state.latest_adapter_acl)
                    if state.latest_adapter_acl
                    else None
                )
            )
            return str(act.path), "peft-adapter", None, origin, acl_src
        if act.kind == "lora_gguf":
            if act.peft_adapter_path is None or not act.peft_adapter_path.is_dir():
                raise ActuatorRefusal(
                    (
                        f"Step {step.id!r} (abliterate) cannot run on GGUF LoRA {act.path} "
                        "without a retained PEFT adapter."
                    ),
                    code="compat_conflict",
                    facts={"step_id": step.id},
                )
            return (
                str(act.peft_adapter_path),
                "peft-adapter",
                None,
                origin,
                (("active_adapter", act.acl_scope) if act.acl_scope else None),
            )
        acl_src = (
            ("active_16bit", act.acl_scope)
            if act.acl_scope
            else (("latest_16bit", state.latest_16bit_acl) if state.latest_16bit_acl else None)
        )
        return str(act.path), "hf-16bit", act.path, origin, acl_src
    return None, "hf-16bit", None, None, None


def _run_heretic_surgery(
    model_path: Path, step_dir: Path, params: Mapping[str, Any]
) -> tuple[Path, dict[str, Any]]:
    env_overrides: dict[str, str] = {}
    for k, v in params.items():
        ks = str(k)
        if not _ENV_KEY_RE.fullmatch(ks):
            raise ActuatorRefusal(
                f"Invalid surgery param name {ks!r}: must be a valid identifier.",
                code="compat_conflict",
                facts={"param": ks},
            )
        if ks.lower() in _HERETIC_RESERVED_PARAMS:
            raise ActuatorRefusal(
                (
                    f"Surgery param {ks!r} cannot be overridden because Actuator manages save "
                    "settings."
                ),
                code="compat_conflict",
                facts={"param": ks},
            )
        env_overrides[f"HERETIC_{ks.upper()}"] = (
            json.dumps(v) if isinstance(v, (bool, list, dict)) else str(v)
        )
    from actuator.doors import heretic

    prev = {k: os.environ.get(k) for k in env_overrides}
    try:
        os.environ.update(env_overrides)
        saved = Path(heretic.abliterate(str(model_path), step_dir))
    finally:
        for k, p in prev.items():
            if p is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = p
    return saved, {"method": "heretic", **({"params": dict(params)} if params else {})}


def _execute_local_surgery(
    src_art: str,
    src_kind: str,
    step: StepSpec,
    step_dir: Path,
    *,
    compiled_surg: Mapping[str, Any],
    surg_cfg: Any,
    data_spec: str | None,
    export_anyway: bool,
) -> tuple[Path, Literal["adapter", "merged"], dict[str, Any]]:
    from actuator.actuators import quantize

    method = str(compiled_surg["method"]).strip().lower()
    if method not in ("actuator", "spellbreaker", "heretic"):
        raise ActuatorRefusal(
            (
                f"Unsupported surgery method {method!r}; supported methods are 'actuator', "
                "'spellbreaker', and 'heretic'."
            ),
            code="unsupported_stage",
            facts={"method": method},
        )
    model_path = quantize.resolve_model_source(src_art, export_anyway=export_anyway)
    if src_kind == "peft-adapter":
        run_d = model_path.parent if (model_path.parent / "receipt.json").is_file() else None
        model_path = quantize.merged(run_d, model_path, step_dir / "pre-surgery-merged")
    if method == "heretic":
        saved, meta = _run_heretic_surgery(model_path, step_dir, step.config.get("params") or {})
        return saved, "merged", meta
    from actuator.surgery.run import run_abliterate

    ab_mode = str(compiled_surg["mode"])
    ab_output: Literal["adapter", "merged"] = (
        "adapter" if compiled_surg["output"] == "adapter" else "merged"
    )
    opt = lambda k, default=None: (
        step.config[k]
        if k in step.config
        else (getattr(surg_cfg, k, default) if surg_cfg is not None else default)
    )
    summary = run_abliterate(
        model_path,
        step_dir,
        engine="actuator",
        method="spellbreaker" if method == "spellbreaker" else "orthogonal",
        mode=ab_mode,
        output=ab_output,
        trials=int(surg_cfg.trials)
        if (surg_cfg is not None and compiled_surg["explicit_trials"])
        else None,
        rank=int(surg_cfg.rank)
        if (surg_cfg is not None and compiled_surg["explicit_rank"])
        else None,
        heal=bool(opt("heal", False)),
        heal_steps=int(opt("heal_steps", 30)),
        steps=opt("steps"),
        lr=opt("lr"),
        var_keep=opt("var_keep"),
        ipo_tau=opt("ipo_tau"),
        dpo_beta=opt("dpo_beta"),
        dpop_weight=opt("dpop_weight"),
        lambda_kl=opt("lambda_kl"),
        ans_window=opt("ans_window"),
        data=data_spec,
        topic_pos=opt("topic_pos"),
        topic_neg=opt("topic_neg"),
        protect=opt("protect"),
        eval_topic=opt("eval_topic"),
        topic_scorer=opt("topic_scorer"),
    )
    saved = Path(str(summary.get("artifact") or step_dir))
    meta = {
        "method": method,
        "mode": ab_mode,
        "output": ab_output,
        "heal": bool(opt("heal", False)),
        "gate_behavior": bool(opt("gate_behavior", False)),
        **(
            {"topic_objective": summary["topic_objective"]}
            if summary.get("topic_objective")
            else {}
        ),
    }
    return saved, ab_output, meta


def run_abliterate_step(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    prev_ids = state.prev_step_ids()
    state.assert_training_inputs_consumed(step, prev_ids)
    dataset_in = state.resolve_step_dataset_input(step, prev_ids)
    src_art, src_kind, model_ov, origin_run, implicit_acl = _resolve_surgery_source(
        state, step, prev_ids
    )
    eff_acl_raw = str(
        step.config.get("target_acl_scope")
        or step.config.get("output_acl_scope")
        or state.pipeline.effective_acl_scope(step)
    )
    consumed_acls = state.collect_input_acl_sources(step, prev_ids)
    if implicit_acl is not None:
        consumed_acls.append(implicit_acl)
    eff_acl = state.enforce_consumed_acls(step, eff_acl_raw, consumed_acls)
    compiled_surg = compile_abliterate_surgery_settings(step.id, step.config, step.recipe)
    compiled_ab = _compile_pipeline_step_recipe(
        state.pipeline,
        step,
        parent_out=state.run_dir,
        init_adapter_path=str(src_art) if (src_kind == "peft-adapter" and src_art) else None,
        model_override=model_ov,
        dataset_override=dataset_in,
        synthesized_tasks_dir=state.synthesized_tasks_dir,
        acl_filtered_path=state.acl_filtered_path,
        company_brain_dataset_path=state.company_brain_dataset_path,
        company_brain_skill_cards_dir=state.company_brain_skill_cards_dir,
    )
    rev = (
        str(compiled_ab.model_args.get("revision"))
        if isinstance(compiled_ab.model_args, Mapping) and compiled_ab.model_args.get("revision")
        else None
    )
    state.pipeline_ctx.capture_initial_baseline(compiled_ab.model, revision=rev)
    ab_method = str(compiled_surg["method"])
    ab_mode = str(compiled_surg["mode"])
    ab_output: Literal["adapter", "merged"] = (
        "adapter" if compiled_surg["output"] == "adapter" else "merged"
    )

    if state.step_executor is not None:
        sub = execute_training_step(
            compiled_ab,
            step_dir,
            step_executor=state.step_executor,
            shared_vllm_url=None,
            gpus=state.gpus,
            verbose=state.verbose,
        )
        final_p = sub.artifact_path
        art_kind: Literal["adapter", "merged"] = (
            "adapter"
            if (
                ab_output == "adapter"
                or (
                    final_p is not None
                    and final_p.is_dir()
                    and (final_p / "adapter_config.json").is_file()
                )
            )
            else "merged"
        )
        state.pipeline_ctx.pin_initial_baseline(
            _extract_pinned_base_ref(
                adapter_dir=final_p if art_kind == "adapter" else None,
                receipt=sub.receipt,
                fallback_model=compiled_ab.model,
                fallback_revision=rev,
            )
        )
        metrics: dict[str, Any] = {
            "verdict": sub.verdict,
            "exit_code": sub.exit_code,
            "method": ab_method,
            "mode": ab_mode,
            "output": ab_output,
        }
        if sub.exit_code != EXIT_OK:
            state.fail_and_skip_remaining(
                step,
                step_dir,
                error=f"Surgery step {step.id!r} exited with code {sub.exit_code}.",
                artifact_kind=art_kind,
                artifact_path=final_p,
                receipt_path=sub.receipt_path,
                metrics=metrics,
                stage_status=sub.verdict,
            )
            return
        if final_p is not None:
            state.record_weight_artifact(
                step, final_p, art_kind, acl_scope=eff_acl, training_run_dir=origin_run
            )
        state.complete_step(
            step,
            step_dir,
            artifact_kind=art_kind,
            artifact_path=final_p,
            receipt_path=sub.receipt_path,
            metrics=metrics,
            stage_status=sub.verdict,
        )
        return

    final_p, art_kind, metrics = _execute_local_surgery(
        src_art or compiled_ab.model,
        src_kind if src_art else "hf-16bit",
        step,
        step_dir,
        compiled_surg=compiled_surg,
        surg_cfg=compiled_ab.transform.surgery or compiled_surg["section"],
        data_spec=compiled_ab.transform.dataset,
        export_anyway=state.export_anyway,
    )
    state.record_weight_artifact(
        step, final_p, art_kind, acl_scope=eff_acl, training_run_dir=origin_run
    )
    state.complete_step(
        step, step_dir, artifact_kind=art_kind, artifact_path=final_p, metrics=metrics
    )

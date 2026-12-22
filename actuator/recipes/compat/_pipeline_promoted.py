"""Promoted stage contracts, hardware kernels, chunked KL, QAT/PTQ, adapter synthesis, and task-set checks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.compat._pipeline_promoted_checks import (
    _check_chunked_kl_fallback as _check_chunked_kl_fallback,
    _check_hardware_kernels as _check_hardware_kernels,
    _check_harness_task_sets as _check_harness_task_sets,
    _check_sub4bit_qat_and_ptq as _check_sub4bit_qat_and_ptq,
    _synthesize_pipeline_adapters as _synthesize_pipeline_adapters,
)
from actuator.recipes.compat._pipeline_promoted_stages import (
    _check_eval_and_export_step,
    _check_quantize_step,
    _check_rotate_prune_step,
)
from actuator.recipes.compat.rules_compose import compile_abliterate_surgery_settings
from actuator.recipes.compat.rules_pipeline import (
    _COMPOSITION_KINDS,
    _PTQ_EXPORT_FORMATS,
    _TRAINING_KINDS,
    _add_hf,
    _merge_base_has_adapter_source,
    _PipelineView,
    _predict_step_outputs_before,
    _step_emits_merged_16bit,
    _step_has_ptq_export,
    _step_modifies_weights,
    _step_sources,
    _StepView,
)
from actuator.recipes.compat.traits import (
    _as_float,
    _as_mapping,
    _first_present,
    _normalize_model_traits,
)
from actuator.recipes.contracts import HarnessCompatFinding
from actuator.recipes.stages import canonical_stage_number, parse_step_input_ref


def _check_promoted_stage_contracts(
    enabled_steps: Sequence[_StepView],
    pipeline: _PipelineView,
    model_traits: Mapping[str, Any] | None,
    findings: list[HarnessCompatFinding],
) -> None:
    """Validate 16-bit provenance, Stage 3-5/7 promoted block contracts, and export disambiguation."""
    base_traits = _normalize_model_traits(model_traits, pipeline.model)
    st: dict[str, Any] = {
        "weight_state": "quantized" if base_traits.is_quantized else "16bit",
        "last_adapter": None,
        "emitted_state": {},
        "step_outputs": {},
        "step_model": {},
        "latest_16bit": pipeline.model,
        "known_ids": {s.step_id for s in enabled_steps},
        "has_any_quantize": any(
            s.kind == "quantize" or _step_has_ptq_export(s) for s in enabled_steps
        ),
    }
    for idx, step in enumerate(enabled_steps):
        prior = enabled_steps[:idx]
        _, prior_out = _predict_step_outputs_before(
            prior,
            initial_state="quantized" if base_traits.is_quantized else "16bit",
            pipeline_model=pipeline.model,
        )
        st["step_outputs"].update(prior_out)
        in_model = _resolve_input_model_ref(step, st)
        s_model = str(
            in_model
            or step.config.get("model")
            or step.recipe_body.get("model")
            or st["latest_16bit"]
            or pipeline.model
            or ""
        ).strip()
        if s_model:
            st["step_model"][step.step_id] = s_model
        traits = _normalize_model_traits(model_traits, s_model or pipeline.model)
        if step.inputs and step.kind != "merge_base":
            _check_explicit_step_inputs(step, prior, st["step_outputs"], findings)
        if step.kind == "merge_base":
            _check_merge_base_step(step, prior, pipeline, s_model, st, findings)
            continue
        if (
            step.kind in ("convert", "rotate", "prune_moe", "quantize")
            and st["weight_state"] == "adapter"
            and not _has_explicit_16bit_input(step, st)
        ):
            la = st["last_adapter"]
            src_id, src_kind = (
                (la.step_id, la.kind) if la is not None else (step.step_id, "adapter")
            )
            _add_hf(
                findings,
                "incompatible",
                "unmerged_adapter_before_stage45",
                step.kind,
                src_kind,
                (
                    f"Stage {canonical_stage_number(step.kind)} `{step.kind}` ("
                    f"{step.step_id!r}) requires 16-bit HF weights, but upstream step "
                    f"{src_id!r} ({src_kind}) emits an unmerged LoRA adapter."
                ),
                remedy=(
                    f"Insert a `merge_base` step before `{step.kind}`, or set `export_mode: "
                    f"merged` on `{src_id}`."
                ),
                stage_ids=(src_id, step.step_id) if src_id != step.step_id else (step.step_id,),
                spec_label="Ordered",
            )
        if step.kind == "convert":
            _check_convert_step(step, traits, s_model, st, findings)
            continue
        if step.kind in ("rotate", "prune_moe"):
            _check_rotate_prune_step(step, traits, s_model, st, findings)
            continue
        if step.kind == "quantize":
            _check_quantize_step(step, pipeline, traits, s_model, st, findings)
            continue
        if step.kind == "recover_eora":
            _check_recover_eora_step(step, traits, s_model, st, findings)
            continue
        if step.kind in ("eval_safety", "eval_epistemic", "eval_quantized", "export"):
            _check_eval_and_export_step(step, prior, pipeline, traits, s_model, st, findings)
            continue
        _check_train_abliterate_qat_step(step, s_model, st, findings)


def _resolve_input_model_ref(step: _StepView, st: Mapping[str, Any]) -> str | None:
    for key, ref in step.inputs.items():
        parsed = parse_step_input_ref(ref, known_step_ids=st["known_ids"])
        if parsed is None:
            continue
        kn = str(key).strip().lower().replace("-", "_")
        if parsed[0] == "path" and kn in ("model", "merged", "source", "input"):
            return str(parsed[1])
        if (
            parsed[0] == "step"
            and (
                kn in ("model", "merged")
                or str(parsed[2] or "").strip().lower().replace("-", "_") == "merged"
            )
            and parsed[1] in st["step_model"]
        ):
            return st["step_model"][parsed[1]]
    return None


def _has_explicit_16bit_input(step: _StepView, st: Mapping[str, Any]) -> bool:
    if step.config.get("model"):
        return True
    for key, ref in step.inputs.items():
        parsed = parse_step_input_ref(ref, known_step_ids=st["known_ids"])
        if parsed is None:
            continue
        kn = str(key).strip().lower().replace("-", "_")
        if parsed[0] == "path" and kn in ("model", "merged", "source", "input"):
            return True
        if parsed[0] == "step":
            _, fid, art = parsed
            an = str(art or "").strip().lower().replace("-", "_")
            if kn in ("model", "merged", "source", "input") or an == "merged":
                em = st["step_outputs"].get(fid)
                if (em is not None and (not an or an == "merged") and "merged" in em) or (
                    em is None and (an == "merged" or st["emitted_state"].get(fid) == "16bit")
                ):
                    return True
    return False


def _check_explicit_step_inputs(
    step: _StepView,
    prior: Sequence[_StepView],
    step_outputs: Mapping[str, frozenset[str]],
    findings: list[HarnessCompatFinding],
) -> None:
    prior_ids = {p.step_id for p in prior}
    comp_data = {
        "qualified_split",
        "acl_filtered_dataset",
        "company_brain_dataset",
        "synthesized_tasks",
        "traces",
    }
    for in_k, ref in step.inputs.items():
        parsed = parse_step_input_ref(ref, known_step_ids=prior_ids)
        if parsed is None or parsed[0] != "step" or parsed[1] not in step_outputs:
            continue
        _, fid, ref_art = parsed
        em = step_outputs[fid]
        kn = str(in_k).strip().lower().replace("-", "_")
        an = str(ref_art or "").strip().lower().replace("-", "_")
        if an and an not in em:
            code = (
                "unmerged_adapter_before_stage45"
                if (
                    step.kind in ("rotate", "prune_moe", "quantize")
                    and (an in ("adapter", "lora_gguf") or bool(em & {"adapter", "lora_gguf"}))
                )
                else "incompatible_step_input"
            )
            _add_hf(
                findings,
                "incompatible",
                code,
                step.kind or "step",
                f"inputs.{in_k}",
                (
                    f"Step {step.step_id!r} ({step.kind}) input {in_k!r} requests artifact "
                    f"{an!r} from step {fid!r}, whose effective outputs are {sorted(em)}."
                ),
                remedy=f"Reference an artifact actually emitted by {fid!r} ({sorted(em)}).",
                stage_ids=(fid, step.step_id),
            )
            continue
        eff = frozenset({an}) if an else em
        if (
            step.kind in ("rotate", "prune_moe", "quantize")
            and kn in ("model", "merged", "source", "input")
            and "merged" not in eff
        ):
            code = (
                "unmerged_adapter_before_stage45"
                if bool(eff & {"adapter", "lora_gguf"})
                else "incompatible_step_input"
            )
            _add_hf(
                findings,
                "incompatible",
                code,
                step.kind,
                f"inputs.{in_k}",
                (
                    f"Stage {canonical_stage_number(step.kind)} `{step.kind}` ("
                    f"{step.step_id!r}) input {in_k!r} references step {fid!r}, whose "
                    f"selected output is {sorted(eff)} (16-bit 'merged' weights required)."
                ),
                remedy=(
                    f"Insert a `merge_base` step after {fid!r} or wire a 16-bit merged checkpoint."
                ),
                stage_ids=(fid, step.step_id),
                spec_label="Ordered",
            )
        elif step.kind in _COMPOSITION_KINDS:
            if (
                kn in ("qualified_split", "split") or an == "qualified_split"
            ) and "qualified_split" not in eff:
                _add_hf(
                    findings,
                    "incompatible",
                    "incompatible_step_input",
                    step.kind,
                    f"inputs.{in_k}",
                    (
                        f"Step {step.step_id!r} ({step.kind}) split input {in_k!r} requires a "
                        f"'qualified_split', but step {fid!r} emits {sorted(eff)}."
                    ),
                    remedy="Wire a `qualify` step into the split input.",
                    stage_ids=(fid, step.step_id),
                )
            elif kn in ("dataset", "data") and not (eff & comp_data):
                _add_hf(
                    findings,
                    "incompatible",
                    "incompatible_step_input",
                    step.kind,
                    f"inputs.{in_k}",
                    (
                        f"Step {step.step_id!r} ({step.kind}) dataset input {in_k!r} "
                        f"references step {fid!r}, whose selected output is {sorted(eff)}."
                    ),
                    remedy="Wire a dataset or `qualify` step into this input.",
                    stage_ids=(fid, step.step_id),
                )
            elif (
                kn not in ("qualified_split", "split", "dataset", "data")
                and an != "qualified_split"
                and "adapter" not in eff
            ):
                _add_hf(
                    findings,
                    "incompatible",
                    "incompatible_step_input",
                    step.kind,
                    f"inputs.{in_k}",
                    (
                        f"Step {step.step_id!r} ({step.kind}) input {in_k!r} requires a LoRA "
                        f"adapter, but step {fid!r} emits {sorted(eff)}."
                    ),
                    remedy=f"Wire an adapter-producing step into `{step.kind}`.",
                    stage_ids=(fid, step.step_id),
                )
        elif step.kind in (_TRAINING_KINDS | {"abliterate"}):
            if kn == "adapter" and "adapter" not in eff:
                _add_hf(
                    findings,
                    "incompatible",
                    "incompatible_step_input",
                    step.kind,
                    f"inputs.{in_k}",
                    (
                        f"Step {step.step_id!r} ({step.kind}) input `adapter` references step "
                        f"{fid!r}, whose selected output is {sorted(eff)} (not 'adapter')."
                    ),
                    remedy="Wire an adapter producer or use `inputs.merged`.",
                    stage_ids=(fid, step.step_id),
                )
            elif kn in ("model", "merged") and "merged" not in eff:
                _add_hf(
                    findings,
                    "incompatible",
                    "incompatible_step_input",
                    step.kind,
                    f"inputs.{in_k}",
                    (
                        f"Step {step.step_id!r} ({step.kind}) input {in_k!r} requires 16-bit "
                        f"'merged' weights, but step {fid!r} emits {sorted(eff)}."
                    ),
                    remedy=f"Insert `merge_base` after {fid!r} or wire via `inputs.adapter`.",
                    stage_ids=(fid, step.step_id),
                )
        elif (
            step.kind == "eval_quantized"
            and kn not in ("data", "dataset")
            and not (eff & _PTQ_EXPORT_FORMATS)
        ):
            _add_hf(
                findings,
                "incompatible",
                "eval_quantized_missing_quantize",
                "eval_quantized",
                f"inputs.{in_k}",
                (
                    f"`eval_quantized` ({step.step_id!r}) input {in_k!r} references step "
                    f"{fid!r}, whose selected output is {sorted(eff)} (expected a quantized "
                    "artifact)."
                ),
                remedy="Wire a Stage 5 `quantize` step into `eval_quantized`.",
                stage_ids=(fid, step.step_id),
            )


def _check_merge_base_step(
    step: _StepView,
    prior: Sequence[_StepView],
    pipeline: _PipelineView,
    s_model: str,
    st: dict[str, Any],
    findings: list[HarnessCompatFinding],
) -> None:
    if not _merge_base_has_adapter_source(
        step,
        prior,
        active_weight_state=st["weight_state"],
        step_outputs=st["step_outputs"],
        pipeline_model=pipeline.model,
    ):
        _add_hf(
            findings,
            "incompatible",
            "merge_base_missing_adapter",
            "merge_base",
            "pipeline",
            (
                f"`merge_base` ({step.step_id!r}) requires an active upstream LoRA adapter or "
                f"explicit adapter input (active state is {st['weight_state']!r})."
            ),
            remedy=(
                "Ensure an unmerged adapter is active before `merge_base` or pass `inputs.adapter`."
            ),
            stage_ids=(step.step_id,),
        )
    rm = step.config.get("method") or step.config.get("mode")
    if rm is not None and str(rm).strip().lower() not in ("", "adapter"):
        _add_hf(
            findings,
            "incompatible",
            "merge_base_invalid_method",
            "merge_base",
            f"method:{rm}",
            f"`merge_base` ({step.step_id!r}) only supports `method: adapter` (got {rm!r}).",
            remedy="Set `method: adapter` or use `mergekit`.",
            stage_ids=(step.step_id,),
        )
    st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
        "16bit",
        None,
        "16bit",
    )
    if s_model:
        st["latest_16bit"] = s_model


def _check_convert_step(
    step: _StepView,
    traits: Any,
    s_model: str,
    st: dict[str, Any],
    findings: list[HarnessCompatFinding],
) -> None:
    if traits.is_quantized or st["weight_state"] == "quantized":
        _add_hf(
            findings,
            "incompatible",
            "convert_on_quantized_weights",
            "convert",
            "quantized",
            (
                f"`convert` ({step.step_id!r}) requires 16-bit dense weights and cannot run "
                "on quantized weights."
            ),
            remedy="Place `convert` before `quantize`.",
            stage_ids=(step.step_id,),
            spec_label="Ordered",
        )
    if traits.is_moe is True:
        _add_hf(
            findings,
            "incompatible",
            "convert_requires_dense",
            "convert",
            "model_traits",
            f"`convert` ({step.step_id!r}) supports dense transformers only, not MoE models.",
            remedy="Use a dense transformer or remove `convert`.",
            stage_ids=(step.step_id,),
        )
    st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
        "16bit",
        None,
        "16bit",
    )
    if s_model:
        st["latest_16bit"] = s_model


def _check_recover_eora_step(
    step: _StepView,
    traits: Any,
    s_model: str,
    st: dict[str, Any],
    findings: list[HarnessCompatFinding],
) -> None:
    if (
        not st["has_any_quantize"]
        and not step.inputs
        and not step.config.get("model")
        and not traits.is_quantized
    ):
        _add_hf(
            findings,
            "incompatible",
            "eora_missing_quantized",
            "recover_eora",
            "pipeline",
            (
                f"`recover_eora` ({step.step_id!r}) requires an upstream vLLM `quantize` step "
                "or explicit quantized input."
            ),
            remedy="Place `quantize` (format: vllm) before `recover_eora`.",
            stage_ids=(step.step_id,),
        )
    if traits.is_moe is True:
        _add_hf(
            findings,
            "incompatible",
            "eora_requires_dense",
            "recover_eora",
            "model_traits",
            f"`recover_eora` ({step.step_id!r}) is gated to dense models and refuses MoE models.",
            remedy="Use `recover_eora` on dense models only.",
            stage_ids=(step.step_id,),
        )
    st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id], st["has_eora"] = (
        "adapter",
        step,
        "adapter",
        True,
    )


def _check_train_abliterate_qat_step(
    step: _StepView, s_model: str, st: dict[str, Any], findings: list[HarnessCompatFinding]
) -> None:
    body = step.recipe_body
    if step.kind == "qat":
        raw_sch = step.config.get("qat_scheme") or _as_mapping(body.get("training")).get(
            "qat_scheme"
        )
        raw_b = step.config.get("bits")
        b_valid = False
        if raw_b is not None:
            bv = (
                float("nan")
                if isinstance(raw_b, bool)
                else (_as_float(raw_b) if _as_float(raw_b) is not None else float("nan"))
            )
            if math.isfinite(bv) and any(
                math.isclose(bv, t, abs_tol=0.05) for t in (1.58, 2.0, 4.0)
            ):
                b_valid = True
            else:
                _add_hf(
                    findings,
                    "incompatible",
                    "qat_invalid_bits",
                    "qat",
                    "bits",
                    (
                        f"`qat` ({step.step_id!r}) unsupported bits={raw_b!r}; supported "
                        "numeric shorthands are 1.58, 2, or 4."
                    ),
                    remedy="Set `qat_scheme` or `bits` in {1.58, 2, 4}.",
                    stage_ids=(step.step_id,),
                )
        if (
            not raw_sch
            and not b_valid
            and raw_b is None
            and (
                body
                or step.config.get("dataset")
                or step.config.get("steps") is not None
                or step.config.get("epochs") is not None
                or step.config.get("budget") is not None
            )
        ):
            _add_hf(
                findings,
                "incompatible",
                "qat_missing_scheme",
                "qat",
                "qat_scheme",
                f"`qat` ({step.step_id!r}) requires `qat_scheme` or numeric `bits` in {{1.58, 2, 4}}.",
                remedy="Set `qat_scheme` or `bits` on the `qat` step.",
                stage_ids=(step.step_id,),
            )
    if step.kind in _TRAINING_KINDS:
        if step.kind == "trace_repair":
            st["emitted_state"][step.step_id] = "traces"
        elif step.kind != "coopt" or _step_modifies_weights(step):
            if _step_emits_merged_16bit(step, step_model=s_model):
                st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
                    "16bit",
                    None,
                    "16bit",
                )
                if s_model:
                    st["latest_16bit"] = s_model
            else:
                st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
                    "adapter",
                    step,
                    "adapter",
                )
    elif step.kind == "abliterate":
        try:
            compiled = compile_abliterate_surgery_settings(step.step_id, step.config, body)
        except ActuatorRefusal as exc:
            _add_hf(
                findings,
                "incompatible",
                str(exc.code or "abliterate_invalid_config"),
                "abliterate",
                "surgery",
                str(exc),
                remedy="Check abliterate `mode`, `tool`/`method`, and `output`/`export_mode`.",
                stage_ids=(step.step_id,),
            )
            compiled = None
        if (compiled is not None and compiled["output"] != "adapter") or (
            compiled is None and _step_emits_merged_16bit(step, step_model=s_model)
        ):
            st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
                "16bit",
                None,
                "16bit",
            )
            if s_model:
                st["latest_16bit"] = s_model
        else:
            st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
                "adapter",
                step,
                "adapter",
            )
    elif step.kind in _COMPOSITION_KINDS:
        st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
            "adapter",
            step,
            "adapter",
        )
    elif step.kind == "mergekit":
        st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
            "16bit",
            None,
            "16bit",
        )
        if s_model:
            st["latest_16bit"] = s_model


def _check_shared_backbone_and_init_adapter(
    step: _StepView, pipeline: _PipelineView, findings: list[HarnessCompatFinding]
) -> None:
    from actuator.recipes.memory import is_shared_backbone_targets
    from actuator.recipes.schema import INIT_ADAPTER_ALLOWED_KINDS

    body = step.recipe_body
    tf = _as_mapping(step.recipe_body.get("transform"))
    tr = _as_mapping(step.recipe_body.get("training"))
    lora_cfg = _as_mapping(body.get("lora") if "lora" in body else step.config.get("lora"))
    sources = _step_sources(step, pipeline)
    engine = str(_first_present(sources, ("engine",))[1] or "").strip().lower()
    moe_r = str(_first_present(sources, ("moe_router",))[1] or "").strip().lower()
    targets = (
        lora_cfg.get("targets")
        if lora_cfg.get("targets") is not None
        else _first_present(sources, ("lora_targets",))[1]
    )
    if is_shared_backbone_targets(targets):
        if engine in ("unsloth", "mlx"):
            _add_hf(
                findings,
                "incompatible",
                f"shared_backbone_{engine}_unsupported",
                "lora.targets:shared-backbone",
                f"engine:{engine}",
                f"lora.targets: 'shared-backbone' is not supported on training.engine: {engine}.",
                remedy="Use training.engine: actuator or trl.",
                stage_ids=(step.step_id,),
            )
        if moe_r == "train":
            _add_hf(
                findings,
                "incompatible",
                "shared_backbone_moe_router_conflict",
                "lora.targets:shared-backbone",
                "moe_router:train",
                (
                    "lora.targets: 'shared-backbone' freezes MoE routers and cannot combine "
                    "with training.moe_router: train."
                ),
                remedy="Remove training.moe_router: train.",
                stage_ids=(step.step_id,),
            )
    init_ad = (
        step.config.get("init_adapter_path")
        if step.config.get("init_adapter_path") is not None
        else (
            tf.get("init_adapter_path")
            if tf.get("init_adapter_path") is not None
            else _first_present(sources, ("init_adapter_path",))[1]
        )
    )
    tmk = (
        step.config.get("teacher_model_kind")
        if step.config.get("teacher_model_kind") is not None
        else tf.get("teacher_model_kind")
    )
    if isinstance(tmk, str) and tmk.strip().lower() == "init_adapter" and not init_ad:
        _add_hf(
            findings,
            "incompatible",
            "teacher_init_adapter_missing_path",
            "teacher_model_kind:init_adapter",
            "init_adapter_path",
            (
                "transform.teacher_model_kind: 'init_adapter' requires "
                "transform.init_adapter_path to be set."
            ),
            remedy="Set transform.init_adapter_path or use teacher_model_kind: ema.",
            stage_ids=(step.step_id,),
        )
    if init_ad:
        if step.kind and step.kind not in INIT_ADAPTER_ALLOWED_KINDS:
            _add_hf(
                findings,
                "incompatible",
                "init_adapter_kind_unsupported",
                step.kind,
                "init_adapter_path",
                f"transform.init_adapter_path is not supported on {step.kind!r}.",
                remedy="Remove init_adapter_path or run on a supported LoRA stage.",
                stage_ids=(step.step_id,),
            )
        if engine in ("unsloth", "mlx"):
            _add_hf(
                findings,
                "incompatible",
                f"init_adapter_{engine}_unsupported",
                "init_adapter_path",
                f"engine:{engine}",
                f"transform.init_adapter_path is not supported on training.engine: {engine}.",
                remedy="Use training.engine: actuator or trl.",
                stage_ids=(step.step_id,),
            )
        if (
            ("lora" in body and body.get("lora") is None)
            or step.config.get("lora") is False
            or tr.get("full_finetuning") is True
        ):
            _add_hf(
                findings,
                "incompatible",
                "init_adapter_requires_lora",
                "init_adapter_path",
                "full_finetuning",
                (
                    "transform.init_adapter_path continues an existing PEFT LoRA adapter and "
                    "cannot run with LoRA disabled."
                ),
                remedy="Enable a lora: block matching the Stage-1 adapter.",
                stage_ids=(step.step_id,),
            )

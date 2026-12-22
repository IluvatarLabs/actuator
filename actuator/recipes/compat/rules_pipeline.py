"""Multi-step pipeline normalization, artifact prediction, canonical ordering, input validation, and harness surface guard."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from actuator.recipes.compat._rules_pipeline_helpers import (
    _ACL_FILTER_PLACEHOLDER as _ACL_FILTER_PLACEHOLDER,
    _ADAPTER_CAPABLE_KINDS as _ADAPTER_CAPABLE_KINDS,
    _ALWAYS_WEIGHT_MODIFYING_KINDS as _ALWAYS_WEIGHT_MODIFYING_KINDS,
    _COMPANY_BRAIN_CLASSIFICATIONS as _COMPANY_BRAIN_CLASSIFICATIONS,
    _COMPANY_BRAIN_MODES as _COMPANY_BRAIN_MODES,
    _COMPANY_BRAIN_PLACEHOLDER as _COMPANY_BRAIN_PLACEHOLDER,
    _COMPANY_BRAIN_SKILLS_PLACEHOLDER as _COMPANY_BRAIN_SKILLS_PLACEHOLDER,
    _COMPOSITION_KINDS as _COMPOSITION_KINDS,
    _DYNAMIC_DATASET_PLACEHOLDERS as _DYNAMIC_DATASET_PLACEHOLDERS,
    _HARNESS_OPT_KINDS as _HARNESS_OPT_KINDS,
    _MANAGED_VERIFIABLE_PREFIXES as _MANAGED_VERIFIABLE_PREFIXES,
    _NONDETERMINISTIC_ROUTING_MODES as _NONDETERMINISTIC_ROUTING_MODES,
    _OFFLINE_TRANSFORMS as _OFFLINE_TRANSFORMS,
    _ON_POLICY_DISTILL_KINDS as _ON_POLICY_DISTILL_KINDS,
    _ON_POLICY_RL_KINDS as _ON_POLICY_RL_KINDS,
    _PTQ_EXPORT_FORMATS,
    _SOFT_PROMPT_COMPOSITION_KINDS as _SOFT_PROMPT_COMPOSITION_KINDS,
    _SPECIALIST_TRAINING_KINDS,
    _SURGERY_KINDS as _SURGERY_KINDS,
    _TASK_SYNTH_PLACEHOLDER as _TASK_SYNTH_PLACEHOLDER,
    _TRAINING_KINDS,
    _TWO_WAY_SPLIT_MODES as _TWO_WAY_SPLIT_MODES,
    _VERIFICATION_KINDS as _VERIFICATION_KINDS,
    _VERIFIER_PREP_KINDS as _VERIFIER_PREP_KINDS,
    _WARM_START_KINDS as _WARM_START_KINDS,
    _WEIGHT_REBASE_FOLLOWERS as _WEIGHT_REBASE_FOLLOWERS,
    _add_hf,
    _all_declared_export_formats as _all_declared_export_formats,
    _effective_step_acl as _effective_step_acl,
    _efficiency_shaper_active as _efficiency_shaper_active,
    _export_format_of as _export_format_of,
    _extract_group_judge_model as _extract_group_judge_model,
    _extract_verdict_judges as _extract_verdict_judges,
    _find_group_judge_in_reward as _find_group_judge_in_reward,
    _has_verifiable_reward_in_step as _has_verifiable_reward_in_step,
    _hf as _hf,
    _normalize_recipe as _normalize_recipe,
    _pipeline_has_deterministic_verifier as _pipeline_has_deterministic_verifier,
    _PipelineView,
    _ref_consumes_cartridge as _ref_consumes_cartridge,
    _step_bits as _step_bits,
    _step_company_brain_uri as _step_company_brain_uri,
    _step_emits_merged_16bit as _step_emits_merged_16bit,
    _step_explicit_harness as _step_explicit_harness,
    _step_harnesses as _step_harnesses,
    _step_has_ptq_export as _step_has_ptq_export,
    _step_model as _step_model,
    _step_modifies_weights as _step_modifies_weights,
    _step_produces_cartridge as _step_produces_cartridge,
    _step_quant_spec as _step_quant_spec,
    _step_sources as _step_sources,
    _step_uses_company_brain_skills_placeholder as _step_uses_company_brain_skills_placeholder,
    _step_uses_placeholder as _step_uses_placeholder,
    _StepView,
)
from actuator.recipes.compat._rules_pipeline_order import (
    _STATIC_STEP_OUTPUTS as _STATIC_STEP_OUTPUTS,
    _advance_export_output as _advance_export_output,
    _check_canonical_ordering as _check_canonical_ordering,
    _merge_base_has_adapter_source as _merge_base_has_adapter_source,
    _predict_step_outputs_before as _predict_step_outputs_before,
)
from actuator.recipes.compat.rules_compose import (
    _dedupe_findings,
    _is_same_or_within,
    _paths_overlap,
)
from actuator.recipes.contracts import HarnessCompatFinding, HarnessCompatReport
from actuator.recipes.stages import is_local_mlx_harness_step, parse_step_input_ref

_STEP_INPUT_SPECS: dict[str, tuple[frozenset[str], frozenset[str], frozenset[str], str]] = {
    "merge_base": (
        frozenset({"adapter", "model", "source", "input"}),
        frozenset({"adapter"}),
        frozenset(),
        "Use `inputs.adapter` (or `model`/`source`) to select the adapter to merge.",
    ),
    "convert": (
        frozenset({"model", "merged", "source", "input", "dataset", "data"}),
        frozenset({"merged"}),
        frozenset({"dataset", "data"}),
        "Wire the 16-bit dense checkpoint via `inputs.model`.",
    ),
    "rotate": (
        frozenset({"model", "merged", "source", "input"}),
        frozenset({"merged"}),
        frozenset(),
        "Wire the 16-bit checkpoint via `inputs.model` (rotate does not consume datasets).",
    ),
    "prune_moe": (
        frozenset({"model", "merged", "source", "input", "calibration_data", "dataset", "data"}),
        frozenset({"merged"}),
        frozenset({"calibration_data", "dataset", "data"}),
        "Wire the 16-bit checkpoint via `inputs.model`.",
    ),
    "quantize": (
        frozenset({"model", "merged", "source", "input", "calibration_data", "dataset", "data"}),
        frozenset({"merged"}),
        frozenset({"calibration_data", "dataset", "data"}),
        "Wire the 16-bit checkpoint via `inputs.model`.",
    ),
    "recover_eora": (
        frozenset(
            {"model", "vllm", "quantized", "source", "input", "calibration_data", "dataset", "data"}
        ),
        frozenset({"vllm"}),
        frozenset({"calibration_data", "dataset", "data"}),
        "Wire the vLLM compressed-tensors checkpoint via `inputs.model` or `inputs.vllm`.",
    ),
    "eval_safety": (
        frozenset({"model", "merged", "adapter", "source", "input", "data", "dataset"}),
        frozenset({"merged", "adapter"}),
        frozenset({"data", "dataset"}),
        "Wire the evaluated checkpoint via `inputs.model` or `inputs.adapter`.",
    ),
    "eval_epistemic": (
        frozenset({"model", "merged", "adapter", "source", "input", "data", "dataset"}),
        frozenset({"merged", "adapter"}),
        frozenset({"data", "dataset"}),
        "Wire the evaluated checkpoint via `inputs.model` or `inputs.adapter`.",
    ),
    "eval_quantized": (
        frozenset(
            {
                "model",
                "gguf",
                "vllm",
                "mlx",
                "torchao",
                "quantized",
                "source",
                "input",
                "data",
                "dataset",
            }
        ),
        _PTQ_EXPORT_FORMATS,
        frozenset({"data", "dataset"}),
        "Wire the quantized artifact via `inputs.model` or `inputs.gguf`.",
    ),
}
_TRAIN_IN_KEYS = frozenset(
    {
        "model",
        "merged",
        "adapter",
        "dataset",
        "data",
        "traces",
        "split",
        "qualified_split",
        "harness_patch",
        "patch",
    }
)
_TRAIN_IN_ARTS = frozenset(
    {
        "merged",
        "adapter",
        "acl_filtered_dataset",
        "company_brain_dataset",
        "synthesized_tasks",
        "traces",
        "qualified_split",
        "harness_patch",
    }
)
_MLX_H_KEYS = frozenset(
    {"model", "merged", "dataset", "data", "traces", "split", "qualified_split"}
)
_MLX_H_ARTS = frozenset(
    {
        "merged",
        "acl_filtered_dataset",
        "company_brain_dataset",
        "synthesized_tasks",
        "traces",
        "qualified_split",
    }
)
_ABLIT_KEYS = frozenset({"model", "merged", "adapter", "dataset", "data"})


def check_harness_surface(
    editable_root: str | os.PathLike[str],
    allowlisted_paths: Sequence[str | os.PathLike[str]],
    readonly_floor_paths: Sequence[str | os.PathLike[str]],
    *,
    has_control_battery: bool = True,
) -> HarnessCompatReport:
    """Verify zero path overlap between editable harness artifacts and read-only floor paths."""
    findings: list[HarnessCompatFinding] = []
    if not has_control_battery:
        _add_hf(
            findings,
            "incompatible",
            "missing_semantic_floor_battery",
            "harness_refine",
            "semantic_floor",
            (
                "Harness optimization requires the 3-control Behavioral Semantic Floor "
                "battery on every candidate iteration."
            ),
            remedy="Enable has_control_battery: true before running harness refinement or co-opt.",
        )
    root_raw = Path(editable_root).expanduser()
    root_res = root_raw.resolve(strict=False)
    floors: list[tuple[str, Path]] = []
    for raw_f in readonly_floor_paths:
        ft = os.fspath(raw_f)
        fp = Path(ft).expanduser()
        if fp.is_absolute():
            floors.append((ft, fp.resolve(strict=False)))
        else:
            rel_u = (root_raw / fp).resolve(strict=False)
            floors.append((ft, rel_u))
            cwd_r = fp.resolve(strict=False)
            if cwd_r != rel_u and fp.exists():
                floors.append((ft, cwd_r))

    def _chk(disp: str, target: Path, *, inside_root: bool, via_link: bool = False) -> None:
        overlapped = False
        note = " via symlink" if via_link else ""
        for ft, fp in floors:
            if _paths_overlap(target, fp):
                overlapped = True
                _add_hf(
                    findings,
                    "incompatible",
                    "harness_surface_overlap",
                    "harness_refine",
                    "readonly_floor",
                    (
                        f"Editable harness path {disp!r} resolves{note} to {str(target)!r}, "
                        f"which overlaps read-only floor path {ft!r} ({str(fp)!r})."
                    ),
                    remedy=(
                        "Keep evaluator, verifier, Ship-Gate, and guard files in a disjoint "
                        "read-only directory outside the allowlist."
                    ),
                )
        if inside_root and not overlapped and not _is_same_or_within(target, root_res):
            _add_hf(
                findings,
                "incompatible",
                "harness_surface_escape",
                "harness_refine",
                "editable_root",
                (
                    f"Allowlisted path {disp!r} resolves{note} to {str(target)!r}, escaping "
                    f"editable_root {str(root_res)!r}."
                ),
                remedy="Confine all allowlisted harness paths strictly inside editable_root.",
            )

    if not allowlisted_paths and floors:
        _chk(str(editable_root), root_res, inside_root=False)
    for raw_a in allowlisted_paths:
        at = os.fspath(raw_a)
        ap = Path(at).expanduser()
        is_rel = not ap.is_absolute()
        cand = (root_raw / ap) if is_rel else ap
        res = cand.resolve(strict=False)
        is_link = cand.is_symlink()
        _chk(at, res, inside_root=is_rel or is_link, via_link=is_link)
        if res.is_dir():
            for dp, dnames, fnames in os.walk(res, followlinks=False):
                cdir = Path(dp)
                for name in (*dnames, *fnames):
                    ep = cdir / name
                    if ep.is_symlink():
                        _chk(str(ep), ep.resolve(strict=False), inside_root=True, via_link=True)
    if not findings:
        _add_hf(
            findings,
            "compatible",
            "harness_surface_clean",
            "harness_refine",
            "semantic_floor",
            (
                "Editable harness surface is disjoint from all read-only floor paths with "
                "the 3-control Behavioral Semantic Floor enabled."
            ),
        )
    return HarnessCompatReport(findings=_dedupe_findings(findings))


def _check_step_input_declarations(
    enabled_steps: Sequence[_StepView],
    findings: list[HarnessCompatFinding],
    *,
    pipeline: _PipelineView | None = None,
) -> None:
    """Verify every declared ``step.inputs`` entry is valid, resolvable, and consumed by its step role."""
    seen: set[str] = set()
    for step in enabled_steps:
        if step.inputs:
            _validate_single_step_inputs(step, seen, pipeline, findings)
        seen.add(step.step_id)


def _validate_single_step_inputs(
    step: _StepView,
    seen: set[str],
    pipeline: _PipelineView | None,
    findings: list[HarnessCompatFinding],
) -> None:
    prim = 0
    data_n = 0
    roles: dict[str, list[str]] = {"model": [], "dataset": [], "split": [], "harness_patch": []}
    is_mlx_h = step.kind == "harness_adapter" and is_local_mlx_harness_step(
        {"kind": step.kind, "config": step.config, "recipe": step.recipe_body},
        top_harness=(pipeline.harness if pipeline else None),
    )
    for in_key, ref in step.inputs.items():
        parsed = parse_step_input_ref(ref, known_step_ids=seen)
        if parsed is None:
            _add_hf(
                findings,
                "incompatible",
                "invalid_step_input",
                step.kind or "step",
                f"inputs.{in_key}",
                f"Step {step.step_id!r} ({step.kind}) has invalid input {in_key!r}: {ref!r}.",
                remedy="Pass a valid `$step`, `$step.artifact`, StageArtifactRef, or local path.",
                stage_ids=(step.step_id,),
            )
            continue
        if parsed[0] == "step" and parsed[1] not in seen:
            _add_hf(
                findings,
                "incompatible",
                "unresolved_step_input",
                step.kind or "step",
                f"inputs.{in_key}",
                (
                    f"Step {step.step_id!r} ({step.kind}) input {in_key!r} references "
                    f"unknown, disabled, or forward step {parsed[1]!r}."
                ),
                remedy="Reference an enabled preceding step ID.",
                stage_ids=(step.step_id,),
            )
            continue
        kn = str(in_key).strip().lower().replace("-", "_")
        an = str(parsed[2] or "").strip().lower().replace("-", "_") if parsed[0] == "step" else ""
        spec = _STEP_INPUT_SPECS.get(step.kind)
        if spec:
            allowed_k, allowed_a, data_k, rem = spec
            if kn in data_k:
                data_n += 1
                if data_n > 1:
                    _add_hf(
                        findings,
                        "incompatible",
                        "unconsumed_step_input",
                        step.kind,
                        "inputs",
                        (
                            f"Step {step.step_id!r} ({step.kind}) declares multiple "
                            f"dataset/calibration inputs ({sorted(step.inputs)})."
                        ),
                        remedy="Provide a single dataset/calibration input.",
                        stage_ids=(step.step_id,),
                    )
            elif kn not in allowed_k and an not in allowed_a:
                _add_hf(
                    findings,
                    "incompatible",
                    "unconsumed_step_input",
                    step.kind,
                    f"inputs.{in_key}",
                    (
                        f"Step {step.step_id!r} ({step.kind}) declares unconsumed input key "
                        f"{in_key!r}; expected one of {sorted(allowed_k)}."
                    ),
                    remedy=rem,
                    stage_ids=(step.step_id,),
                )
            else:
                prim += 1
                if prim > 1:
                    _add_hf(
                        findings,
                        "incompatible",
                        "unconsumed_step_input",
                        step.kind,
                        "inputs",
                        (
                            f"Step {step.step_id!r} ({step.kind}) accepts only one primary "
                            f"input, got {prim}."
                        ),
                        remedy="Declare a single primary input.",
                        stage_ids=(step.step_id,),
                    )
        elif step.kind == "export":
            prim += 1
            if prim > 1:
                _add_hf(
                    findings,
                    "incompatible",
                    "unconsumed_step_input",
                    "export",
                    "inputs",
                    (
                        f"Step {step.step_id!r} (export) accepts a single input artifact, got "
                        f"{len(step.inputs)} ({sorted(step.inputs)})."
                    ),
                    remedy=(
                        "Use `bundle` to package multiple artifacts, or pass one input to `export`."
                    ),
                    stage_ids=(step.step_id,),
                )
        elif step.kind == "abliterate":
            if kn not in _ABLIT_KEYS and an not in (
                "merged",
                "adapter",
                "acl_filtered_dataset",
                "company_brain_dataset",
            ):
                _add_hf(
                    findings,
                    "incompatible",
                    "unconsumed_step_input",
                    "abliterate",
                    f"inputs.{in_key}",
                    (
                        f"Step {step.step_id!r} (abliterate) declares unconsumed input key "
                        f"{in_key!r}; accepted keys are {sorted(_ABLIT_KEYS)}."
                    ),
                    remedy=(
                        "Wire weights via `inputs.model`/`inputs.merged`/`inputs.adapter` or "
                        "data via `inputs.dataset`."
                    ),
                    stage_ids=(step.step_id,),
                )
            elif kn in ("model", "merged") or an == "merged":
                roles["model"].append(in_key)
            elif kn in ("dataset", "data") or an in (
                "acl_filtered_dataset",
                "company_brain_dataset",
            ):
                roles["dataset"].append(in_key)
        elif step.kind in (_TRAINING_KINDS | _SPECIALIST_TRAINING_KINDS):
            if is_mlx_h and (
                kn in ("adapter", "harness_patch", "patch") or an in ("adapter", "harness_patch")
            ):
                _add_hf(
                    findings,
                    "incompatible",
                    "unconsumed_step_input",
                    "harness_adapter",
                    f"inputs.{in_key}",
                    (
                        f"Step {step.step_id!r} (harness_adapter, engine=mlx) does not "
                        f"consume input {in_key!r}: native MLX harness_adapter always "
                        "initializes fresh LoRA weights."
                    ),
                    remedy=(
                        "Merge any upstream adapter first with `merge_base` and wire "
                        "`inputs.merged`, or run CUDA `harness_adapter`."
                    ),
                    stage_ids=(step.step_id,),
                )
            elif is_mlx_h and kn not in _MLX_H_KEYS and an not in _MLX_H_ARTS:
                _add_hf(
                    findings,
                    "incompatible",
                    "unconsumed_step_input",
                    step.kind,
                    f"inputs.{in_key}",
                    (
                        f"Step {step.step_id!r} (harness_adapter, engine=mlx) declares "
                        f"unconsumed input key {in_key!r}; accepted keys are "
                        f"{sorted(_MLX_H_KEYS)}."
                    ),
                    remedy=(
                        "Use one of `model`, `merged`, `dataset`, `traces`, `split`, or "
                        "`qualified_split`."
                    ),
                    stage_ids=(step.step_id,),
                )
            elif not is_mlx_h and kn not in _TRAIN_IN_KEYS and an not in _TRAIN_IN_ARTS:
                _add_hf(
                    findings,
                    "incompatible",
                    "unconsumed_step_input",
                    step.kind,
                    f"inputs.{in_key}",
                    (
                        f"Step {step.step_id!r} ({step.kind}) declares unconsumed input key "
                        f"{in_key!r}; accepted keys are {sorted(_TRAIN_IN_KEYS)}."
                    ),
                    remedy=(
                        "Rename the input key to its role (e.g. `model`, `adapter`, "
                        "`dataset`, `split`, `harness_patch`)."
                    ),
                    stage_ids=(step.step_id,),
                )
            else:
                if kn in ("model", "merged") or an == "merged":
                    roles["model"].append(in_key)
                elif kn in ("dataset", "data") or an in (
                    "acl_filtered_dataset",
                    "company_brain_dataset",
                    "synthesized_tasks",
                ):
                    roles["dataset"].append(in_key)
                elif kn in ("split", "qualified_split") or an == "qualified_split":
                    roles["split"].append(in_key)
                elif kn in ("harness_patch", "patch") or an == "harness_patch":
                    roles["harness_patch"].append(in_key)
    for r_lbl, ks in roles.items():
        if len(ks) > 1:
            _add_hf(
                findings,
                "incompatible",
                "unconsumed_step_input",
                step.kind or "step",
                "inputs",
                (
                    f"Step {step.step_id!r} ({step.kind}) declares multiple {r_lbl} inputs ("
                    f"{sorted(ks)}); provide at most one."
                ),
                remedy=f"Keep a single {r_lbl} input key on step {step.step_id!r}.",
                stage_ids=(step.step_id,),
            )

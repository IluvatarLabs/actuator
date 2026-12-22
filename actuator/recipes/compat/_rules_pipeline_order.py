"""Pipeline artifact-output prediction, merge-base provenance, and canonical stage ordering."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from actuator.recipes.compat._artifacts import _select_bare_export_artifact
from actuator.recipes.compat._rules_pipeline_helpers import (
    _COMPOSITION_KINDS,
    _HARNESS_OPT_KINDS,
    _PTQ_EXPORT_FORMATS,
    _SOFT_PROMPT_COMPOSITION_KINDS,
    _SURGERY_KINDS,
    _TRAINING_KINDS,
    _VERIFICATION_KINDS,
    _WEIGHT_REBASE_FOLLOWERS,
    _add_hf,
    _step_emits_merged_16bit,
    _step_has_ptq_export,
    _step_modifies_weights,
    _StepView,
)
from actuator.recipes.compat.traits import _as_mapping
from actuator.recipes.contracts import HarnessCompatFinding
from actuator.recipes.stages import (
    CANONICAL_STAGE_INDEX,
    canonical_stage_number,
    parse_step_input_ref,
)

_STATIC_STEP_OUTPUTS: dict[str, frozenset[str]] = {
    "acl_filter": frozenset({"acl_filtered_dataset"}),
    "company_brain": frozenset({"company_brain_dataset"}),
    "task_synth": frozenset({"synthesized_tasks"}),
    "verifier_hygiene": frozenset({"quarantine_report"}),
    "qualify": frozenset({"qualified_split"}),
    "trace_ingest": frozenset({"traces"}),
    "trace_repair": frozenset({"traces"}),
    "harness_refine": frozenset({"harness_patch"}),
    "skillopt_sleep": frozenset({"harness_patch"}),
    "cartridge": frozenset({"cartridge_bundle", "bundle"}),
    "soft_prompt_compose": frozenset({"cartridge_bundle", "bundle", "soft_prompt_compose"}),
    "decision": frozenset({"decision_bundle", "bundle"}),
    "router": frozenset({"router_bundle", "bundle"}),
    "reward_head": frozenset({"reward_head_bundle", "bundle"}),
    "bundle": frozenset({"bundle"}),
}
_BUNDLE_PRODUCERS: frozenset[str] = (
    _TRAINING_KINDS
    | _HARNESS_OPT_KINDS
    | _SURGERY_KINDS
    | _COMPOSITION_KINDS
    | _SOFT_PROMPT_COMPOSITION_KINDS
    | {
        "decision",
        "router",
        "cartridge",
        "reward_head",
        "kernel_opt",
        "merge_base",
        "mergekit",
        "convert",
        "rotate",
        "prune_moe",
        "quantize",
        "recover_eora",
        "export",
    }
)


def _predict_step_outputs_before(
    prior_steps: Sequence[_StepView],
    *,
    initial_state: str = "16bit",
    pipeline_model: str | None = None,
) -> tuple[str, dict[str, frozenset[str]]]:
    """Simulate active weight state and each preceding step's effective output artifact contract."""
    state = initial_state
    latest_16bit = pipeline_model
    outputs: dict[str, frozenset[str]] = {}
    seen: set[str] = set()
    for prev in prior_steps:
        body = prev.recipe_body
        exp_mode = (
            str(
                prev.config.get("export_mode")
                or body.get("export_mode")
                or _as_mapping(body.get("export")).get("format")
                or ""
            )
            .strip()
            .lower()
        )
        s_model = (
            str(
                prev.config.get("model")
                or body.get("model")
                or latest_16bit
                or pipeline_model
                or ""
            ).strip()
            or None
        )
        if prev.kind in _STATIC_STEP_OUTPUTS:
            outputs[prev.step_id] = _STATIC_STEP_OUTPUTS[prev.kind]
        elif prev.kind == "kernel_opt":
            outputs[prev.step_id] = frozenset(
                {"serving_kit"}
                if str(prev.config.get("action") or "").strip().lower() == "export-kit"
                else {"report"}
            )
        elif prev.kind in ("merge_base", "mergekit", "convert", "rotate", "prune_moe"):
            state, outputs[prev.step_id] = "16bit", frozenset({"merged"})
            if s_model:
                latest_16bit = s_model
        elif prev.kind == "quantize":
            state, outputs[prev.step_id] = (
                "quantized",
                frozenset({str(prev.config.get("format") or "gguf").strip().lower()}),
            )
        elif prev.kind == "recover_eora":
            state, outputs[prev.step_id] = "adapter", frozenset({"adapter"})
        elif prev.kind == "export":
            state, latest_16bit = _advance_export_output(
                prev, state, latest_16bit, s_model, outputs, seen
            )
        elif prev.kind == "abliterate":
            if _step_emits_merged_16bit(prev, step_model=s_model):
                state, outputs[prev.step_id] = "16bit", frozenset({"merged"})
                if s_model:
                    latest_16bit = s_model
            else:
                state, outputs[prev.step_id] = "adapter", frozenset({"adapter"})
        elif prev.kind in _COMPOSITION_KINDS:
            state, outputs[prev.step_id] = "adapter", frozenset({"adapter", "composition_manifest"})
        elif prev.kind in _TRAINING_KINDS:
            if prev.kind == "coopt":
                if _step_modifies_weights(prev):
                    state, outputs[prev.step_id] = (
                        "adapter",
                        frozenset({"adapter", "harness_patch", "bundle"}),
                    )
                else:
                    outputs[prev.step_id] = frozenset({"harness_patch"})
            elif exp_mode == "lora-gguf":
                state, outputs[prev.step_id] = "adapter", frozenset({"lora_gguf", "adapter"})
            elif _step_emits_merged_16bit(prev, step_model=s_model):
                state, outputs[prev.step_id] = "16bit", frozenset({"merged"})
                if s_model:
                    latest_16bit = s_model
            else:
                state, outputs[prev.step_id] = "adapter", frozenset({"adapter"})
        elif prev.kind in _VERIFICATION_KINDS:
            outputs[prev.step_id] = frozenset({"verdict"})
        seen.add(prev.step_id)
    return state, outputs


def _advance_export_output(
    prev: _StepView,
    state: str,
    latest_16bit: str | None,
    s_model: str | None,
    outputs: dict[str, frozenset[str]],
    seen: set[str],
) -> tuple[str, str | None]:
    exp_fmt = str(prev.config.get("format") or "").strip().lower()
    if exp_fmt in _PTQ_EXPORT_FORMATS:
        outputs[prev.step_id] = frozenset({exp_fmt})
        return "quantized", latest_16bit
    if exp_fmt == "merged":
        outputs[prev.step_id] = frozenset({"merged"})
        return "16bit", (s_model or latest_16bit)
    if exp_fmt == "adapter":
        outputs[prev.step_id] = frozenset({"adapter"})
        return "adapter", latest_16bit
    if exp_fmt in ("bundle", "cartridge_bundle"):
        outputs[prev.step_id] = frozenset({exp_fmt, "bundle"})
        return state, latest_16bit
    inherited: frozenset[str] | None = None
    for ref in prev.inputs.values():
        parsed = parse_step_input_ref(ref, known_step_ids=seen)
        if parsed is not None and parsed[0] == "step":
            _, from_id, ref_art = parsed
            art_n = str(ref_art or "").strip().lower().replace("-", "_")
            if art_n:
                inherited = frozenset({art_n})
            elif from_id in outputs:
                sel = _select_bare_export_artifact(outputs[from_id])
                inherited = (
                    frozenset({"lora_gguf", "adapter"})
                    if (sel == "lora_gguf" and "adapter" in outputs[from_id])
                    else (frozenset({sel}) if sel else outputs[from_id])
                )
            break
    if inherited is None:
        inherited = frozenset(
            {
                "adapter"
                if state == "adapter"
                else (
                    "merged" if state == "16bit" else ("gguf" if state == "quantized" else "bundle")
                )
            }
        )
    outputs[prev.step_id] = inherited
    if "merged" in inherited and "adapter" not in inherited:
        return "16bit", latest_16bit
    if "adapter" in inherited or "lora_gguf" in inherited:
        return "adapter", latest_16bit
    if inherited & _PTQ_EXPORT_FORMATS:
        return "quantized", latest_16bit
    return state, latest_16bit


def _merge_base_has_adapter_source(
    step: _StepView,
    prior_steps: Sequence[_StepView],
    *,
    active_weight_state: str | None = None,
    step_outputs: Mapping[str, frozenset[str]] | None = None,
    pipeline_model: str | None = None,
) -> bool:
    if active_weight_state is not None and step_outputs is not None:
        sim_state = active_weight_state
        sim_out = step_outputs
    else:
        sim_state, sim_out = _predict_step_outputs_before(
            prior_steps, pipeline_model=pipeline_model
        )
        if active_weight_state is not None:
            sim_state = active_weight_state
    if step.inputs:
        known = {p.step_id for p in prior_steps}
        valid = False
        saw = False
        for ref in step.inputs.values():
            parsed = parse_step_input_ref(ref, known_step_ids=known)
            if parsed is None:
                continue
            saw = True
            if parsed[0] == "path":
                cp = Path(str(parsed[1])).expanduser()
                if (
                    cp.is_dir()
                    and (cp / "config.json").is_file()
                    and not (cp / "adapter_config.json").is_file()
                ):
                    return False
                valid = True
            else:
                _, from_id, ref_art = parsed
                if from_id not in sim_out:
                    valid = True
                    continue
                em = sim_out[from_id]
                art_n = str(ref_art or "").strip().lower().replace("-", "_")
                if (art_n and (art_n != "adapter" or "adapter" not in em)) or (
                    not art_n and "adapter" not in em
                ):
                    return False
                valid = True
        return valid if saw else True
    if step.config.get("model"):
        cm = Path(str(step.config["model"])).expanduser()
        return not (
            cm.is_dir()
            and (cm / "config.json").is_file()
            and not (cm / "adapter_config.json").is_file()
        )
    return sim_state == "adapter"


def _check_ordering_pair_violation(
    sa: _StepView,
    st_a: int,
    sb: _StepView,
    st_b: int,
    prior_known: Sequence[tuple[int, _StepView, int]],
    pipeline_model: str | None,
    findings: list[HarnessCompatFinding],
) -> None:
    ids = (sa.step_id, sb.step_id)
    if st_a <= st_b:
        if sa.kind == "bundle" and sb.kind in (_VERIFICATION_KINDS | {"export"}):
            _add_hf(
                findings,
                "incompatible",
                "stage_order_violation",
                "bundle",
                sb.kind,
                (
                    f"Delivery step 'bundle' ({sa.step_id!r}) cannot precede {sb.kind!r} ("
                    f"{sb.step_id!r})."
                ),
                remedy=f"Place 'bundle' after {sb.kind}.",
                stage_ids=ids,
                spec_label="Ordered",
            )
        elif (
            sa.kind == "eval_quantized"
            and sb.kind == "export"
            and _step_has_ptq_export(sb)
            and not any(s.kind == "quantize" for _, s, _ in prior_known)
        ):
            _add_hf(
                findings,
                "incompatible",
                "stage_order_violation",
                "eval_quantized",
                "export",
                (
                    f"Quantized evaluation ({sa.step_id!r}) appears before PTQ export ("
                    f"{sb.step_id!r})."
                ),
                remedy="Place eval_quantized after the quantized export step.",
                stage_ids=ids,
                spec_label="Ordered",
            )
        return
    if sa.kind == "merge_base" and sb.kind == "coopt":
        _add_hf(
            findings,
            "incompatible",
            "merge_base_before_coopt",
            "merge_base",
            "coopt",
            (
                f"`merge_base` ({sa.step_id!r}) cannot precede `coopt` ({sb.step_id!r}) in "
                "one pipeline."
            ),
            remedy=(
                "Finish `merge_base` in its own pipeline, then run `coopt` on the merged "
                "checkpoint."
            ),
            stage_ids=ids,
            spec_label="Ordered",
        )
        return
    if (
        sa.kind == "merge_base"
        and sb.kind in _WEIGHT_REBASE_FOLLOWERS
        and _merge_base_has_adapter_source(
            sa, [s for _, s, _ in prior_known], pipeline_model=pipeline_model
        )
    ):
        return
    if sb.kind in _SURGERY_KINDS and (sa.kind == "quantize" or _step_has_ptq_export(sa)):
        _add_hf(
            findings,
            "incompatible",
            "surgery_after_quantize",
            sb.kind,
            sa.kind,
            (
                f"Directional surgery ({sb.kind!r}, step {sb.step_id!r}) cannot run after "
                f"{sa.kind!r} ({sa.step_id!r})."
            ),
            remedy=f"Place {sb.kind} before {sa.kind}.",
            stage_ids=ids,
            spec_label="Ordered",
        )
    elif sb.kind == "rotate" and (sa.kind == "quantize" or _step_has_ptq_export(sa)):
        _add_hf(
            findings,
            "incompatible",
            "rotate_after_quantize",
            "rotate",
            sa.kind,
            (
                f"Offline weight rotation ({sb.step_id!r}) cannot run after {sa.kind!r} ("
                f"{sa.step_id!r})."
            ),
            remedy=f"Place rotate (stage 4) ahead of {sa.kind}.",
            stage_ids=ids,
            spec_label="Ordered + Trait-Checked",
        )
    elif sa.kind in (_COMPOSITION_KINDS | _SOFT_PROMPT_COMPOSITION_KINDS) and st_b < 3:
        _add_hf(
            findings,
            "incompatible",
            "stage_order_violation",
            sa.kind,
            sb.kind,
            f"Composition ({sa.kind!r}, stage {st_a}) cannot precede {sb.kind!r} (stage {st_b}).",
            remedy=f"Run {sb.kind} before {sa.kind}.",
            stage_ids=ids,
            spec_label="Ordered",
        )
    elif sb.kind in (_COMPOSITION_KINDS | _SOFT_PROMPT_COMPOSITION_KINDS) and st_a > 3:
        _add_hf(
            findings,
            "incompatible",
            "stage_order_violation",
            sb.kind,
            sa.kind,
            (
                f"Adapter composition ({sb.kind!r}, stage {st_b}) cannot run after {sa.kind!r}"
                f" (stage {st_a})."
            ),
            remedy=f"Compose adapters with {sb.kind} at stage 3 before {sa.kind}.",
            stage_ids=ids,
            spec_label="Ordered",
        )
    elif sa.kind in (_VERIFICATION_KINDS | {"bundle", "export"}) and st_b < 7:
        _add_hf(
            findings,
            "incompatible",
            "stage_order_violation",
            sa.kind,
            sb.kind,
            (
                f"Verification/delivery step {sa.kind!r} ({sa.step_id!r}, stage {st_a}) "
                f"appears before {sb.kind!r} ({sb.step_id!r}, stage {st_b})."
            ),
            remedy=f"Place {sa.kind} at stage 7 after {sb.kind}.",
            stage_ids=ids,
            spec_label="Ordered",
        )
    else:
        _add_hf(
            findings,
            "incompatible",
            "stage_order_violation",
            sa.kind,
            sb.kind,
            (
                f"Out-of-order pipeline steps: {sa.kind!r} ({sa.step_id!r}, stage {st_a}) "
                f"precedes {sb.kind!r} ({sb.step_id!r}, stage {st_b})."
            ),
            remedy=f"Reorder steps ({sb.kind} at stage {st_b} before {sa.kind} at stage {st_a}).",
            stage_ids=ids,
            spec_label="Ordered",
        )


def _check_ordering_verified_pairs(
    known: Sequence[tuple[int, _StepView, int]],
    pipeline_model: str | None,
    findings: list[HarnessCompatFinding],
) -> None:
    for pa, (_, sa, _) in enumerate(known):
        for _, sb, _ in known[pa + 1 :]:
            ids = (sa.step_id, sb.step_id)
            if sa.kind in _SURGERY_KINDS and (sb.kind == "quantize" or _step_has_ptq_export(sb)):
                _add_hf(
                    findings,
                    "ordered",
                    "surgery_before_ptq",
                    sa.kind,
                    sb.kind,
                    f"Canonical order verified: {sa.kind} runs on 16-bit weights before {sb.kind}.",
                    stage_ids=ids,
                    spec_label="Ordered",
                )
            elif sa.kind == "convert" and sb.kind in ("rotate", "prune_moe", "quantize", "export"):
                _add_hf(
                    findings,
                    "ordered",
                    f"ordered_convert_before_{sb.kind}",
                    "convert",
                    sb.kind,
                    (
                        f"Canonical order verified: architecture conversion ({sa.step_id!r}) "
                        f"precedes {sb.kind} on 16-bit weights."
                    ),
                    stage_ids=ids,
                    spec_label="Ordered",
                )
            elif sa.kind == "quantize" and sb.kind == "recover_eora":
                _add_hf(
                    findings,
                    "ordered",
                    "ordered_eora_after_quantize",
                    "quantize",
                    "recover_eora",
                    (
                        f"Canonical order verified: EoRA recovery ({sb.step_id!r}) runs after "
                        f"quantization ({sa.step_id!r})."
                    ),
                    stage_ids=ids,
                    spec_label="Ordered",
                )
            elif sa.kind == "rotate" and (sb.kind == "quantize" or _step_has_ptq_export(sb)):
                _add_hf(
                    findings,
                    "ordered",
                    "rotate_before_ptq",
                    "rotate",
                    sb.kind,
                    (
                        f"Canonical order verified: offline weight rotation precedes {sb.kind}"
                        " on 16-bit weights."
                    ),
                    stage_ids=ids,
                    spec_label="Ordered + Trait-Checked",
                )
            elif sa.kind == "prune_moe" and (sb.kind == "quantize" or _step_has_ptq_export(sb)):
                _add_hf(
                    findings,
                    "ordered",
                    "prune_before_ptq",
                    "prune_moe",
                    sb.kind,
                    (
                        f"Canonical order verified: MoE expert pruning ({sa.step_id!r}) "
                        f"precedes {sb.kind} on 16-bit weights."
                    ),
                    stage_ids=ids,
                    spec_label="Ordered",
                )
            elif (
                sa.kind == "merge_base"
                and sb.kind in _WEIGHT_REBASE_FOLLOWERS
                and _merge_base_has_adapter_source(
                    sa, [s for _, s, _ in known[:pa]], pipeline_model=pipeline_model
                )
            ):
                _add_hf(
                    findings,
                    "ordered",
                    "merge_base_intermediate_barrier",
                    "merge_base",
                    sb.kind,
                    (
                        "Intermediate 16-bit re-base barrier verified: `merge_base` ("
                        f"{sa.step_id!r}) folds upstream adapter weights before {sb.kind!r} ("
                        f"{sb.step_id!r})."
                    ),
                    stage_ids=ids,
                    spec_label="Ordered",
                )


def _check_canonical_ordering(
    enabled_steps: Sequence[_StepView],
    findings: list[HarnessCompatFinding],
    *,
    pipeline_model: str | None = None,
) -> None:
    """Validate canonical 0..7 stage order and emit ordered/incompatible findings."""
    known: list[tuple[int, _StepView, int]] = []
    for idx, step in enumerate(enabled_steps):
        if step.kind not in CANONICAL_STAGE_INDEX:
            _add_hf(
                findings,
                "incompatible",
                "unknown_block_kind",
                step.kind or "<empty>",
                "pipeline",
                f"Unknown pipeline block kind {step.kind!r} on step {step.step_id!r}.",
                remedy="Use a recognized block kind from actuator.recipes.stages.BlockKind.",
                stage_ids=(step.step_id,),
            )
        else:
            known.append((idx, step, canonical_stage_number(step.kind)))
    if not known:
        return
    for pa, (_, sa, st_a) in enumerate(known):
        for pb in range(pa + 1, len(known)):
            _, sb, st_b = known[pb]
            _check_ordering_pair_violation(sa, st_a, sb, st_b, known[:pa], pipeline_model, findings)
    for pos, (_, step, _) in enumerate(known):
        if (
            step.kind == "bundle"
            and not ({s.kind for _, s, _ in known[:pos]} & _BUNDLE_PRODUCERS)
            and not (
                step.inputs
                or any(
                    step.config.get(k)
                    for k in ("adapter", "harness_patch", "artifact", "model_path")
                )
            )
        ):
            _add_hf(
                findings,
                "incompatible",
                "missing_target_artifact",
                "bundle",
                "pipeline",
                (
                    f"Delivery step 'bundle' ({step.step_id!r}) has no preceding producer "
                    "step or external artifact input."
                ),
                remedy="Add a training, harness_refine, coopt, or export step before bundle.",
                stage_ids=(step.step_id,),
                spec_label="Ordered",
            )
    _check_ordering_verified_pairs(known, pipeline_model, findings)

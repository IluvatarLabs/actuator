# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Iluvatar Labs

"""Pre-parse pipeline step contract simulation and artifact/evaluator consistency checks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from actuator.recipes.compat._artifacts import _select_bare_export_artifact
from actuator.recipes.compat.rules_pipeline import (
    _ADAPTER_CAPABLE_KINDS,
    _predict_step_outputs_before,
    _step_emits_merged_16bit,
    _StepView,
)
from actuator.recipes.optimizers import get_custom_optimizer
from actuator.recipes.stages import CompatFinding, parse_step_input_ref, validate_acl_scope

_WEIGHT_INPUT_KEYS: frozenset[str] = frozenset(
    {
        "model",
        "adapter",
        "lora_gguf",
        "merged",
        "gguf",
        "vllm",
        "mlx",
        "torchao",
        "model_path",
    }
)
_WEIGHT_ARTIFACT_KINDS: frozenset[str] = frozenset(
    {
        "adapter",
        "lora_gguf",
        "merged",
        "gguf",
        "vllm",
        "mlx",
        "torchao",
    }
)
_WEIGHT_PRODUCING_KINDS: frozenset[str] = frozenset(
    {
        "sft",
        "dpo",
        "kto",
        "orpo",
        "grpo",
        "reward",
        "distill",
        "qat",
        "circuit_breaker",
        "harness_adapter",
        "coopt",
        "trace_sft",
        "joint_evo2",
        "sdft",
        "sdpo",
        "mopd",
        "abliterate",
        "steer",
        "heal",
        "lora_soup",
        "super_adapter",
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
_WEIGHT_CONSUMING_KINDS: frozenset[str] = _WEIGHT_PRODUCING_KINDS | frozenset(
    {
        "eval_heldout",
        "eval_harness",
        "eval_safety",
        "eval_epistemic",
        "eval_quantized",
        "diff",
        "bundle",
    }
)
_BUNDLE_PAYLOAD_KINDS: frozenset[str] = frozenset(
    {
        "adapter",
        "lora_gguf",
        "harness_patch",
        "merged",
        "gguf",
        "vllm",
        "mlx",
        "torchao",
        "serving_kit",
        "decision_bundle",
        "router_bundle",
        "reward_head_bundle",
        "cartridge_bundle",
    }
)
_QUANTIZED_FORMATS: frozenset[str] = frozenset({"gguf", "vllm", "mlx", "torchao"})
_SPECIALIST_BUNDLE_KIND: dict[str, str] = {
    "decision": "decision_bundle",
    "router": "router_bundle",
    "cartridge": "cartridge_bundle",
    "reward_head": "reward_head_bundle",
}
_EVALUATOR_KINDS: frozenset[str] = frozenset(
    {"eval_harness", "eval_safety", "eval_epistemic", "eval_quantized"}
)


def _mapping(obj: Any) -> Mapping[str, Any]:
    return obj if isinstance(obj, Mapping) else {}


def _effective_export_mode(cfg: Mapping[str, Any], body: Mapping[str, Any]) -> str:
    exp = _mapping(body.get("export"))
    return (
        str(cfg.get("export_mode") or body.get("export_mode") or exp.get("format") or "")
        .strip()
        .lower()
    )


def _resolve_ref(
    ref: Any, *, enabled_ids: set[str], all_ids: set[str]
) -> tuple[str, Any, str] | None:
    parsed = parse_step_input_ref(ref, known_step_ids=enabled_ids)
    if parsed is not None and parsed[0] == "step":
        dep_id = str(parsed[1] or "").strip()
        return (
            parsed
            if (dep_id and dep_id in enabled_ids)
            else parse_step_input_ref(ref, known_step_ids=all_ids)
        )
    return parsed


def _effective_acl(
    step: Mapping[str, Any], cfg: Mapping[str, Any], body: Mapping[str, Any], pipe_acl: str | None
) -> str:
    raw = (
        cfg.get("target_acl_scope")
        or cfg.get("output_acl_scope")
        or body.get("target_acl_scope")
        or body.get("output_acl_scope")
        or step.get("acl_scope")
        or body.get("acl_scope")
        or pipe_acl
        or "org"
    )
    try:
        return validate_acl_scope(str(raw))
    except ValueError:
        return "org"


def _resolve_export_step(
    sid: str,
    view: _StepView,
    state: dict[str, Any],
    enabled_ids: set[str],
    all_ids: set[str],
) -> tuple[frozenset[str], list[CompatFinding]]:
    src_arts: frozenset[str] = frozenset()
    src_id: str | None = None
    src_ext = src_def = has_exp = False
    for ref in view.inputs.values():
        if ref is None or str(ref).strip() == "":
            continue
        has_exp = True
        parsed = _resolve_ref(ref, enabled_ids=enabled_ids, all_ids=all_ids)
        if parsed is None:
            src_def = True
            break
        if parsed[0] == "path":
            src_ext = True
            break
        dep_id = str(parsed[1] or "").strip()
        art_n = str(parsed[2] or "").strip().lower().replace("-", "_")
        if dep_id not in state["seen"]:
            src_def = True
            break
        src_id = dep_id
        dep_outs = state["step_artifacts"].get(dep_id, frozenset())
        if art_n:
            src_arts = frozenset({art_n}) if art_n in dep_outs else frozenset()
        else:
            sel = _select_bare_export_artifact(dep_outs)
            src_arts = (
                frozenset({"lora_gguf", "adapter"})
                if (sel == "lora_gguf" and "adapter" in dep_outs)
                else (frozenset({sel}) if sel else dep_outs)
            )
        break
    if not has_exp:
        if view.config.get("bundle") or view.config.get("input"):
            src_ext = True
        elif state["active_model_art"]:
            src_arts = frozenset({state["active_model_art"]})
            src_id = state["active_model_step"]
        elif state["active_specialist_art"]:
            src_arts = frozenset({state["active_specialist_art"]})
            src_id = state["active_specialist_step"]
        elif state["active_cartridge_step"]:
            src_arts = frozenset({"cartridge_bundle"})
            src_id = state["active_cartridge_step"]

    fmt = str(view.config.get("format") or "").strip().lower()
    findings: list[CompatFinding] = []
    stage_ids = (src_id, sid) if src_id else (sid,)
    got = ", ".join(sorted(src_arts))
    if fmt == "adapter":
        arts = frozenset({"adapter"})
        if not src_ext and not src_def and src_arts and "adapter" not in src_arts:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="export_format_source_mismatch",
                    block_a="export",
                    block_b="format:adapter",
                    stage_ids=stage_ids,
                    message=(
                        f"Stage 7 `export` ({sid!r}, format='adapter') requires an upstream "
                        f"LoRA adapter, got {got!r}."
                    ),
                    remedy=(
                        "Set `export` format to 'passthrough' or 'merged', or wire a LoRA "
                        "adapter input."
                    ),
                )
            )
    elif fmt == "merged":
        arts = frozenset({"merged"})
        if (
            not src_ext
            and not src_def
            and src_arts
            and not (src_arts & {"merged", "adapter", "lora_gguf"})
        ):
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="export_format_source_mismatch",
                    block_a="export",
                    block_b="format:merged",
                    stage_ids=stage_ids,
                    message=(
                        f"Stage 7 `export` ({sid!r}, format='merged') requires 16-bit merged "
                        f"weights or an adapter, got {got!r}."
                    ),
                    remedy="Set `export` format to 'passthrough' or wire a 16-bit/adapter step.",
                )
            )
    elif fmt in _QUANTIZED_FORMATS:
        arts = frozenset({fmt})
        if not src_ext and not src_def and src_arts and "merged" not in src_arts:
            code = (
                "unmerged_adapter_before_stage45"
                if (src_arts & {"adapter", "lora_gguf"})
                else "export_format_source_mismatch"
            )
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code=code,
                    block_a="export",
                    block_b=f"format:{fmt}",
                    stage_ids=stage_ids,
                    message=(
                        f"Stage 7 `export` ({sid!r}, format={fmt!r}) requires 16-bit merged "
                        f"weights, got {got!r}."
                    ),
                    remedy=(
                        "Insert `merge_base` before PTQ export, or use Stage 5 `quantize` + "
                        "`export` (`format: passthrough`)."
                    ),
                )
            )
        if src_id and "merged" in src_arts:
            state["quantize_source_16bit"][sid] = state["passthrough_origin"].get(src_id, src_id)
    elif fmt in ("bundle", "cartridge_bundle"):
        arts = frozenset({fmt, "bundle"})
    else:
        arts = src_arts
        if src_id and src_id in state["quantize_source_16bit"]:
            state["quantize_source_16bit"][sid] = state["quantize_source_16bit"][src_id]
    if src_id and (fmt != "merged" or "merged" in src_arts):
        state["passthrough_origin"][sid] = state["passthrough_origin"].get(src_id, src_id)
    return arts, findings


def _simulate_contracts(
    enabled_steps: list[Mapping[str, Any]],
    *,
    pipeline_model: str | None,
    pipeline_acl: str | None,
    enabled_ids: set[str],
    all_ids: set[str],
) -> dict[str, Any]:
    views = [
        _StepView(
            step_id=str(s.get("id") or "").strip(),
            kind=str(s.get("kind") or "").strip(),
            enabled=True,
            inputs=dict(_mapping(s.get("inputs"))),
            config=dict(_mapping(s.get("config"))),
            recipe_body=dict(_mapping(s.get("recipe"))),
            acl_scope=str(s["acl_scope"]) if s.get("acl_scope") is not None else None,
        )
        for s in enabled_steps
    ]
    _, core_outputs = _predict_step_outputs_before(views, pipeline_model=pipeline_model)
    st: dict[str, Any] = {
        "step_artifacts": {},
        "step_output_kind": {},
        "step_bundle_artifacts": {},
        "implicit_bundle_producers": set(),
        "passthrough_origin": {},
        "quantize_source_16bit": {},
        "active_weight_before": {},
        "active_quant_before": {},
        "active_specialist_before": {},
        "active_patch_before": {},
        "produced_acl": {},
        "export_findings": [],
        "seen": set(),
        "active_model_art": None,
        "active_model_step": None,
        "active_quant_step": None,
        "active_16bit_step": None,
        "active_specialist_art": None,
        "active_specialist_step": None,
        "active_cartridge_step": None,
        "active_patch_step": None,
        "latest_16bit_model": pipeline_model,
    }
    for step, view in zip(enabled_steps, views):
        sid = view.step_id
        kind = view.kind
        cfg = view.config
        body = view.recipe_body
        step_model = (
            str(
                cfg.get("model")
                or body.get("model")
                or st["latest_16bit_model"]
                or pipeline_model
                or ""
            ).strip()
            or None
        )
        st["active_weight_before"][sid] = st["active_model_step"]
        st["active_quant_before"][sid] = st["active_quant_step"]
        st["active_specialist_before"][sid] = st["active_specialist_step"]
        st["active_patch_before"][sid] = st["active_patch_step"]
        st["passthrough_origin"][sid] = sid
        arts = core_outputs.get(sid, frozenset())

        if (
            kind in _ADAPTER_CAPABLE_KINDS
            and kind not in ("circuit_breaker", "abliterate", "coopt", "harness_adapter")
            and "adapter" in arts
        ):
            exp_mode = _effective_export_mode(cfg, body)
            if exp_mode != "lora-gguf":
                tr_sec = _mapping(body.get("training"))
                opt = tr_sec.get("optim") or cfg.get("optim")
                opt_spec = get_custom_optimizer(opt) if isinstance(opt, str) else None
                lora_v = body.get("lora") if "lora" in body else cfg.get("lora")
                has_lora = (
                    lora_v not in (None, False)
                    or cfg.get("lora_rank") is not None
                    or cfg.get("lora_alpha") is not None
                )
                extra_exec = bool(
                    cfg.get("max_steps") is not None
                    or cfg.get("teacher_model")
                    or cfg.get("teacher_models")
                    or cfg.get("traces")
                    or cfg.get("source")
                )
                if (
                    (not exp_mode and opt_spec and opt_spec.default_export_mode == "merged")
                    or (not has_lora and (kind in ("qat", "trace_sft") or extra_exec))
                    or _step_emits_merged_16bit(view, step_model=step_model)
                ):
                    arts = frozenset({"merged"})
        elif kind == "export":
            arts, exp_f = _resolve_export_step(sid, view, st, enabled_ids, all_ids)
            st["export_findings"].extend(exp_f)
        elif kind == "quantize":
            q_src = next(
                (
                    str(p[1])
                    for ref in view.inputs.values()
                    if (p := _resolve_ref(ref, enabled_ids=enabled_ids, all_ids=all_ids))
                    and p[0] == "step"
                    and p[1] in st["seen"]
                ),
                None if cfg.get("model") else st["active_16bit_step"],
            )
            if q_src:
                st["quantize_source_16bit"][sid] = st["passthrough_origin"].get(q_src, q_src)

        st["step_artifacts"][sid] = arts
        q_arts = arts & _QUANTIZED_FORMATS
        out_k = (
            "quantized"
            if (q_arts or ("lora_gguf" in arts and "adapter" not in arts))
            else ("adapter" if "adapter" in arts else ("merged" if "merged" in arts else "other"))
        )
        st["step_output_kind"][sid] = out_k
        b_arts = frozenset(arts & _BUNDLE_PAYLOAD_KINDS)
        st["step_bundle_artifacts"][sid] = b_arts
        acl_val = _effective_acl(step, cfg, body, pipeline_acl)

        if kind in _SPECIALIST_BUNDLE_KIND or kind == "soft_prompt_compose":
            sp_art = _SPECIALIST_BUNDLE_KIND.get(kind, "cartridge_bundle")
            st["implicit_bundle_producers"].add(sid)
            st["active_specialist_art"], st["active_specialist_step"] = sp_art, sid
            if sp_art == "cartridge_bundle":
                st["active_cartridge_step"] = sid
            st["produced_acl"][sid] = (kind, acl_val)
        elif out_k in ("adapter", "merged", "quantized"):
            st["implicit_bundle_producers"].add(sid)
            st["active_model_step"] = sid
            if q_arts:
                st["active_model_art"], st["active_quant_step"] = sorted(q_arts)[0], sid
            elif "lora_gguf" in arts:
                st["active_model_art"], st["active_quant_step"] = "lora_gguf", sid
            elif "merged" in arts:
                st["active_model_art"], st["active_16bit_step"] = "merged", sid
                if step_model:
                    st["latest_16bit_model"] = step_model
            else:
                st["active_model_art"] = "adapter"
            st["produced_acl"][sid] = (kind, acl_val)
        elif kind == "export" and (b_arts & set(_SPECIALIST_BUNDLE_KIND.values())):
            sp_e = sorted(b_arts & set(_SPECIALIST_BUNDLE_KIND.values()))[0]
            st["implicit_bundle_producers"].add(sid)
            st["active_specialist_art"], st["active_specialist_step"] = sp_e, sid
            if sp_e == "cartridge_bundle":
                st["active_cartridge_step"] = sid
            st["produced_acl"][sid] = (kind, acl_val)
        if "harness_patch" in arts:
            st["active_patch_step"] = sid
            st["produced_acl"].setdefault(sid, (kind, acl_val))
        st["seen"].add(sid)
    return st


def _check_merge_and_trace(
    enabled_ids: list[str],
    step_by_id: dict[str, Mapping[str, Any]],
    kind_by_id: dict[str, str],
    sim: dict[str, Any],
    enabled_set: set[str],
    all_set: set[str],
) -> list[CompatFinding]:
    findings: list[CompatFinding] = []
    active_adapter: str | None = None
    for idx, sid in enumerate(enabled_ids):
        step = step_by_id[sid]
        kind = kind_by_id[sid]
        cfg = _mapping(step.get("config"))
        inputs = _mapping(step.get("inputs"))
        if kind == "merge_base":
            preceding = set(enabled_ids[:idx])
            has_ok = bool(isinstance(cfg.get("model"), str) and cfg["model"].strip())
            if not has_ok:
                refs = [inputs[k] for k in ("adapter", "model") if inputs.get(k) not in (None, "")]
                if not refs:
                    has_ok = active_adapter is not None
                for raw_ref in refs:
                    p = _resolve_ref(raw_ref, enabled_ids=enabled_set, all_ids=all_set)
                    if p is None:
                        continue
                    if p[0] == "path" or str(p[1]) not in preceding:
                        has_ok = True
                        break
                    art = str(p[2] or "").strip().lower()
                    if (not art or art == "adapter") and "adapter" in sim["step_artifacts"].get(
                        str(p[1]), frozenset()
                    ):
                        has_ok = True
                        break
            if not has_ok:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="merge_base_missing_adapter",
                        block_a="merge_base",
                        block_b="pipeline",
                        stage_ids=(sid,),
                        message=(
                            f"`merge_base` ({sid!r}) has no upstream LoRA adapter or explicit "
                            "adapter/model input to merge."
                        ),
                        remedy=(
                            "Place a LoRA adapter step before `merge_base`, provide "
                            "`inputs.adapter` / `config.model`, or remove `merge_base`."
                        ),
                    )
                )
        if kind == "trace_sft":
            body = _mapping(step.get("recipe"))
            tr = _mapping(body.get("transform"))
            wired = any(
                (str(k).strip().lower() == "traces")
                or (
                    (p := _resolve_ref(v, enabled_ids=enabled_set, all_ids=all_set))
                    and p[0] == "step"
                    and str(p[2]).strip().lower() == "traces"
                )
                for k, v in inputs.items()
                if v not in (None, "")
            )
            explicit = [
                f"config.{k}"
                for k in ("traces", "source", "dataset")
                if isinstance(cfg.get(k), str) and cfg[k].strip()
            ]
            if isinstance(tr.get("dataset"), str) and tr["dataset"].strip():
                explicit.append("recipe.transform.dataset")
            if wired and explicit:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="conflicting_trace_source",
                        block_a="trace_sft",
                        block_b="inputs.traces",
                        stage_ids=(sid,),
                        message=(
                            f"Step {sid!r} (trace_sft) declares both wired `inputs.traces` "
                            f"and explicit {', '.join(explicit)}."
                        ),
                        remedy=(
                            "Remove `inputs.traces` to use the explicit path, or clear the "
                            "explicit config path."
                        ),
                    )
                )
        if "adapter" in sim["step_artifacts"].get(sid, frozenset()):
            active_adapter = sid
        elif sim["step_output_kind"][sid] in ("merged", "quantized"):
            active_adapter = None
    return findings


def _check_evaluators(
    enabled_ids: list[str],
    step_by_id: dict[str, Mapping[str, Any]],
    kind_by_id: dict[str, str],
    sim: dict[str, Any],
    enabled_set: set[str],
    all_set: set[str],
) -> tuple[list[CompatFinding], dict[str, dict[str, Any]]]:
    findings: list[CompatFinding] = []
    info: dict[str, dict[str, Any]] = {}
    for idx, sid in enumerate(enabled_ids):
        ev_kind = kind_by_id[sid]
        if ev_kind not in _EVALUATOR_KINDS:
            continue
        step = step_by_id[sid]
        inputs = _mapping(step.get("inputs"))
        cfg = _mapping(step.get("config"))
        preceding = set(enabled_ids[:idx])
        if ev_kind == "eval_harness":
            w_step = p_step = None
            ext = has_cand = False
            for in_k, raw_ref in inputs.items():
                if raw_ref in (None, ""):
                    continue
                kn = str(in_k).strip().lower().replace("-", "_")
                p = _resolve_ref(raw_ref, enabled_ids=enabled_set, all_ids=all_set)
                if p is None:
                    continue
                if p[0] == "path":
                    if kn in ("adapter", "harness_patch"):
                        has_cand = ext = True
                    continue
                dep = str(p[1] or "").strip()
                art = str(p[2] or "").strip().lower().replace("-", "_")
                is_a = kn == "adapter" or art == "adapter"
                is_p = kn == "harness_patch" or art == "harness_patch"
                is_co = (
                    not art
                    and kn not in ("split", "qualified_split")
                    and dep in preceding
                    and kind_by_id.get(dep) == "coopt"
                )
                if not (is_a or is_p or is_co):
                    continue
                has_cand = True
                if dep not in preceding:
                    continue
                dep_arts = sim["step_artifacts"].get(dep, frozenset())
                if is_p:
                    if "harness_patch" not in dep_arts:
                        findings.append(
                            CompatFinding(
                                level="incompatible",
                                code="unavailable_harness_patch",
                                block_a="eval_harness",
                                block_b=kind_by_id.get(dep, "step"),
                                stage_ids=(sid, dep),
                                message=(
                                    f"`eval_harness` ({sid!r}) requests `harness_patch` from "
                                    f"{dep!r}, which does not produce one."
                                ),
                                remedy=(
                                    "Use `harness_refine` or `coopt`, or remove "
                                    f"`harness_patch` from {sid!r}."
                                ),
                            )
                        )
                    else:
                        p_step = dep
                if is_a:
                    if "adapter" not in dep_arts:
                        findings.append(
                            CompatFinding(
                                level="incompatible",
                                code="eval_harness_invalid_candidate",
                                block_a="eval_harness",
                                block_b=kind_by_id.get(dep, "step"),
                                stage_ids=(sid, dep),
                                message=(
                                    f"`eval_harness` ({sid!r}) requests `adapter` from {dep!r}"
                                    ", which does not produce one."
                                ),
                                remedy=(
                                    "Point `eval_harness` `inputs.adapter` at an "
                                    "adapter-producing step."
                                ),
                            )
                        )
                    else:
                        w_step = dep
                if is_co:
                    w_step = dep if "adapter" in dep_arts else w_step
                    p_step = dep if "harness_patch" in dep_arts else p_step
            if not has_cand:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="eval_harness_missing_candidate",
                        block_a="eval_harness",
                        block_b="pipeline",
                        stage_ids=(sid,),
                        message=(
                            f"`eval_harness` ({sid!r}) has no candidate `adapter` or "
                            "`harness_patch` wired in `inputs`."
                        ),
                        remedy=(
                            "Wire `inputs.adapter` and/or `inputs.harness_patch` from an "
                            "enabled upstream step."
                        ),
                    )
                )
            info[sid] = {
                "kind": ev_kind,
                "weight_origin": sim["passthrough_origin"].get(w_step, w_step) if w_step else None,
                "patch_step": p_step,
                "external": ext,
            }
        else:
            skip_keys = {"data", "dataset", "reference", "reference_16bit"}
            w_step = None
            ext = False
            for in_k, raw_ref in inputs.items():
                if (
                    raw_ref in (None, "")
                    or str(in_k).strip().lower().replace("-", "_") in skip_keys
                ):
                    continue
                p = _resolve_ref(raw_ref, enabled_ids=enabled_set, all_ids=all_set)
                if p is None:
                    continue
                if p[0] == "path":
                    ext = True
                    break
                if str(p[1]) in preceding:
                    w_step = str(p[1])
                    break
            if w_step is None and not ext:
                if isinstance(cfg.get("model"), str) and cfg["model"].strip():
                    ext = True
                elif ev_kind == "eval_quantized":
                    w_step = sim["active_quant_before"].get(sid) or sim["active_weight_before"].get(
                        sid
                    )
                else:
                    w_step = sim["active_weight_before"].get(sid)
            info[sid] = {
                "kind": ev_kind,
                "weight_origin": sim["passthrough_origin"].get(w_step, w_step) if w_step else None,
                "patch_step": None,
                "external": ext,
            }
    return findings, info

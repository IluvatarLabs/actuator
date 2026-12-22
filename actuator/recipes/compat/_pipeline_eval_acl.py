"""Pipeline ACL scope propagation, company-brain validation, and qualify-split initialization."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from actuator.recipes.compat._artifacts import (
    _is_local_specialist_bundle_dir,
    _read_local_artifact_acl_scope,
)
from actuator.recipes.compat.rules_compose import _is_restricted_acl, acl_allows_target
from actuator.recipes.compat.rules_pipeline import (
    _ACL_FILTER_PLACEHOLDER,
    _COMPANY_BRAIN_CLASSIFICATIONS,
    _COMPANY_BRAIN_MODES,
    _COMPANY_BRAIN_PLACEHOLDER,
    _COMPOSITION_KINDS,
    _SOFT_PROMPT_COMPOSITION_KINDS,
    _SPECIALIST_TRAINING_KINDS,
    _TRAINING_KINDS,
    _TWO_WAY_SPLIT_MODES,
    _add_hf,
    _effective_step_acl,
    _PipelineView,
    _step_company_brain_uri,
    _step_emits_merged_16bit,
    _step_uses_placeholder,
    _StepView,
)
from actuator.recipes.compat.traits import _as_float, _as_mapping
from actuator.recipes.contracts import HarnessCompatFinding
from actuator.recipes.stages import parse_step_input_ref, validate_acl_scope


def _init_pipeline_acl_and_qualify(
    pipeline: _PipelineView, enabled: Sequence[_StepView], findings: list[HarnessCompatFinding]
) -> dict[str, Any]:
    restricted_srcs: list[tuple[str, str, bool]] = []
    produced_acl: dict[str, tuple[str, str]] = {}
    qual_pr: float | None = None
    qual_split_errs: list[tuple[str, str]] = []
    for s in enabled:
        s_acl = _effective_step_acl(s, pipeline)
        if s_acl is not None:
            try:
                s_acl = validate_acl_scope(s_acl)
            except ValueError as exc:
                _add_hf(
                    findings,
                    "incompatible",
                    "invalid_acl_scope",
                    s.kind or "step",
                    "acl_scope",
                    f"Step {s.step_id!r}: {exc}",
                    remedy="Use 'public', 'org', or '<namespace>:<id>'.",
                    stage_ids=(s.step_id,),
                )
                s_acl = None
        if s.kind in ("company_brain", "acl_filter"):
            rp = s.config.get("target_acl_scope") or s.config.get("source_acl_scope") or s_acl
            if (rp) is not None:
                try:
                    produced_acl[s.step_id] = (s.kind, validate_acl_scope(str(rp)))
                except ValueError:
                    pass
        if (
            s.kind in ("company_brain", "acl_filter", "capture", "qualify")
            and s_acl
            and _is_restricted_acl(s_acl)
        ):
            restricted_srcs.append(
                (s.step_id, s_acl, bool(s.config.get("weight_eligible") is True))
            )
        if s.kind == "qualify":
            pr = _as_float(
                s.config["base_pass_rate"]
                if s.config.get("base_pass_rate") is not None
                else s.config.get("qualify_pass_rate")
            )
            if (pr) is not None:
                qual_pr = pr
            sm = str(s.config.get("split_mode") or "").strip().lower()
            if sm in _TWO_WAY_SPLIT_MODES or s.config.get("require_test_split") is False:
                qual_split_errs.append((s.step_id, sm or "require_test_split=False"))
            sv = s.config.get("splits")
            if (
                isinstance(sv, Sequence)
                and not isinstance(sv, (str, bytes))
                and (len(sv) < 3 or "test" not in {str(x).strip().lower() for x in sv})
            ):
                qual_split_errs.append((s.step_id, f"splits={list(sv)!r}"))
    return {
        "restricted_srcs": restricted_srcs,
        "produced_acl": produced_acl,
        "latest_16bit": None,
        "latest_adapter": None,
        "qual_pr": qual_pr,
        "qual_split_errs": qual_split_errs,
    }


def _check_company_brain_step(step: _StepView, findings: list[HarnessCompatFinding]) -> None:
    raw_mode = (
        step.config["mode"]
        if ("mode" in step.config and step.config["mode"] is not None)
        else "brightendata"
    )
    cb_mode = raw_mode.strip().lower() if isinstance(raw_mode, str) else ""
    if cb_mode not in _COMPANY_BRAIN_MODES:
        allowed = ", ".join(repr(m) for m in sorted(_COMPANY_BRAIN_MODES))
        _add_hf(
            findings,
            "incompatible",
            "invalid_company_brain_mode",
            step.kind,
            "mode",
            (
                f"Step {step.step_id!r} ({step.kind}) set unsupported mode {raw_mode!r}; "
                f"expected {allowed}."
            ),
            remedy="Use mode='brightendata'.",
            stage_ids=(step.step_id,),
        )
    for ak in ("source_acl_scope", "target_acl_scope"):
        rv = step.config.get(ak)
        if rv is not None:
            try:
                validate_acl_scope(str(rv))
            except ValueError as exc:
                _add_hf(
                    findings,
                    "incompatible",
                    "invalid_acl_scope",
                    step.kind,
                    ak,
                    f"Step {step.step_id!r}: {exc}",
                    remedy="Use 'public', 'org', 'tenant:<id>', or 'group:<id>'.",
                    stage_ids=(step.step_id,),
                )
    if step.kind == "company_brain":
        raw_cls = step.config.get("classification")
        cls_n = str(raw_cls).strip().lower() if raw_cls is not None else None
        if cls_n is not None and cls_n not in _COMPANY_BRAIN_CLASSIFICATIONS:
            _add_hf(
                findings,
                "incompatible",
                "invalid_company_brain_classification",
                "company_brain",
                "classification",
                f"Step {step.step_id!r} set unsupported classification {raw_cls!r}.",
                remedy="Use 'volatile', 'restricted', 'workflow', or 'procedure'.",
                stage_ids=(step.step_id,),
            )
        if (
            cb_mode == "brightendata"
            and cls_n in ("volatile", "restricted")
            and step.config.get("weight_eligible") is True
        ):
            _add_hf(
                findings,
                "incompatible",
                "volatile_not_weight_eligible",
                "company_brain",
                "weight_eligible",
                (
                    f"Step {step.step_id!r} (mode='brightendata') cannot mark classification="
                    f"{cls_n!r} as weight_eligible=true."
                ),
                remedy=(
                    "Remove weight_eligible: true or classify cleared SOPs as "
                    "'workflow'/'procedure'."
                ),
                stage_ids=(step.step_id,),
            )


def _safe_acl(
    raw: Any, block_a: str, block_b: str, step_id: str, findings: list[HarnessCompatFinding]
) -> str | None:
    if raw is None:
        return None
    try:
        return validate_acl_scope(str(raw))
    except ValueError as exc:
        _add_hf(
            findings,
            "incompatible",
            "invalid_acl_scope",
            block_a,
            block_b,
            str(exc),
            remedy="Use 'public', 'org', 'tenant:<id>', or 'group:<id>'.",
            stage_ids=(step_id,),
        )
        return None


def _check_step_acl_flow(
    step: _StepView,
    prior: Sequence[_StepView],
    pipeline: _PipelineView,
    s_model: str | None,
    acl_state: dict[str, Any],
    findings: list[HarnessCompatFinding],
) -> None:
    produced = acl_state["produced_acl"]
    prior_ids = {p.step_id for p in prior}
    if step.kind in (_TRAINING_KINDS | _SPECIALIST_TRAINING_KINDS):
        _check_training_step_acl(step, prior, prior_ids, pipeline, s_model, acl_state, findings)
    elif step.kind in (
        _COMPOSITION_KINDS
        | _SOFT_PROMPT_COMPOSITION_KINDS
        | {"merge_base", "mergekit", "rotate", "prune_moe", "quantize", "abliterate"}
    ):
        raw_eff = (
            step.config.get("target_acl_scope")
            or step.config.get("output_acl_scope")
            or _effective_step_acl(step, pipeline)
            or "org"
        )
        try:
            eff = validate_acl_scope(str(raw_eff))
        except ValueError:
            eff = "org"
        up: list[tuple[str, str, str]] = []
        exp_w = bool(step.config.get("model"))
        for k, ref in step.inputs.items():
            pr = parse_step_input_ref(ref, known_step_ids=prior_ids)
            if pr is None:
                continue
            kn = str(k).strip().lower().replace("-", "_")
            if kn not in ("calibration_data", "dataset", "data"):
                exp_w = True
            if pr[0] == "step" and pr[1] in produced:
                up.append((pr[1], produced[pr[1]][0], produced[pr[1]][1]))
            elif pr[0] == "path":
                ls = _read_local_artifact_acl_scope(pr[1])
                if ls:
                    up.append((str(pr[1]), kn, ls))
                elif step.kind == "soft_prompt_compose":
                    up.append((str(pr[1]), kn, "restricted:unknown"))
        if step.kind == "soft_prompt_compose":
            rb = step.config.get("bundles")
            if (isinstance(rb, Sequence)) and (not isinstance(rb, (str, bytes))):
                exp_w = True
                for bi, bp in enumerate(rb):
                    if isinstance(bp, (str, Path)) and str(bp).strip():
                        up.append(
                            (
                                str(bp),
                                f"config.bundles[{bi}]",
                                _read_local_artifact_acl_scope(bp) or "restricted:unknown",
                            )
                        )
        if step.kind in _COMPOSITION_KINDS:
            ra = step.config.get("adapters")
            if (isinstance(ra, Sequence)) and (not isinstance(ra, (str, bytes))):
                exp_w = True
                for ai, ap in enumerate(ra):
                    if (isinstance(ap, (str, Path))) and (str(ap).strip()):
                        asc = _read_local_artifact_acl_scope(ap)
                        if asc:
                            up.append((str(ap), f"config.adapters[{ai}]", asc))
        if not exp_w:
            if step.kind == "merge_base" and acl_state["latest_adapter"]:
                up.append(acl_state["latest_adapter"])
            elif step.kind == "abliterate" and (
                acl_state["latest_adapter"] or acl_state["latest_16bit"]
            ):
                up.append(acl_state["latest_adapter"] or acl_state["latest_16bit"])
            elif (
                step.kind in ("rotate", "prune_moe", "quantize", "mergekit")
                and acl_state["latest_16bit"]
            ):
                up.append(acl_state["latest_16bit"])
            if not up:
                for prev in reversed(prior):
                    if prev.step_id in produced and prev.kind not in (
                        "company_brain",
                        "acl_filter",
                    ):
                        up.append(
                            (prev.step_id, produced[prev.step_id][0], produced[prev.step_id][1])
                        )
                        break
        for pid, pk, ps in up:
            if not acl_allows_target(ps, eff):
                _add_hf(
                    findings,
                    "incompatible",
                    "acl_scope_leak",
                    pk,
                    step.kind,
                    (
                        f"Step {step.step_id!r} ({step.kind}, acl_scope={eff!r}) consumes {pk}"
                        f" output at narrower/incompatible ACL scope {ps!r} (from {pid!r})."
                    ),
                    remedy=f"Scope step {step.step_id!r} to acl_scope={ps!r}.",
                    stage_ids=(pid, step.step_id) if pid in produced else (step.step_id,),
                )
        produced[step.step_id] = (step.kind, eff)
        if step.kind in ("merge_base", "mergekit", "rotate", "prune_moe") or (
            step.kind == "abliterate" and _step_emits_merged_16bit(step, step_model=s_model)
        ):
            acl_state["latest_16bit"], acl_state["latest_adapter"] = (
                (step.step_id, step.kind, eff),
                None,
            )
        elif step.kind == "quantize":
            acl_state["latest_adapter"] = None
        elif step.kind in _COMPOSITION_KINDS or (
            step.kind == "abliterate" and not _step_emits_merged_16bit(step, step_model=s_model)
        ):
            acl_state["latest_adapter"] = (step.step_id, step.kind, eff)
    elif step.kind in ("bundle", "export"):
        dest = _safe_acl(
            step.config.get("acl_scope") or _effective_step_acl(step, pipeline) or "org",
            step.kind,
            "acl_scope",
            step.step_id,
            findings,
        )
        if dest is None:
            return
        srcs: list[tuple[str, str, str]] = []
        for k, ref in step.inputs.items():
            pr = parse_step_input_ref(ref, known_step_ids=prior_ids)
            if pr is None:
                continue
            if pr[0] == "step" and pr[1] in produced:
                srcs.append((pr[1], produced[pr[1]][0], produced[pr[1]][1]))
            elif pr[0] == "path":
                ls = _read_local_artifact_acl_scope(pr[1])
                if ls:
                    srcs.append((str(pr[1]), str(k), ls))
                elif (
                    step.kind == "bundle"
                    or step.acl_scope is not None
                    or step.config.get("acl_scope") is not None
                    or dest in ("public", "public:public")
                ) and (
                    _is_local_specialist_bundle_dir(pr[1])
                    or str(k).strip().lower()
                    in (
                        "decision_bundle",
                        "router_bundle",
                        "cartridge_bundle",
                        "reward_head_bundle",
                    )
                ):
                    srcs.append((str(pr[1]), str(k), "restricted:unknown"))
        if not srcs and not step.inputs:
            for prev in reversed(prior):
                if prev.step_id in produced and prev.kind not in ("company_brain", "acl_filter"):
                    srcs.append(
                        (prev.step_id, produced[prev.step_id][0], produced[prev.step_id][1])
                    )
                    break
        seen_lk: set[tuple[str, str]] = set()
        for pid, pk, ps in srcs:
            if not acl_allows_target(ps, dest) and (pid, ps) not in seen_lk:
                seen_lk.add((pid, ps))
                _add_hf(
                    findings,
                    "incompatible",
                    "acl_scope_leak",
                    pk,
                    step.kind,
                    (
                        f"Delivery step {step.step_id!r} ({step.kind}, acl_scope={dest!r}) "
                        f"cannot package {pk} artifact from {pid!r} scoped to {ps!r}."
                    ),
                    remedy=f"Scope {step.step_id!r} to acl_scope={ps!r}.",
                    stage_ids=(pid, step.step_id) if pid in produced else (step.step_id,),
                )
        produced[step.step_id] = (step.kind, dest)


def _collect_training_consumed_acls(
    step: _StepView,
    prior: Sequence[_StepView],
    prior_ids: set[str],
    cb_uri: str | None,
    from_cb: bool,
    acl_state: dict[str, Any],
) -> list[tuple[str, str, str]]:
    body = step.recipe_body
    produced = acl_state["produced_acl"]
    last_cb = next(
        (
            (p.step_id, produced[p.step_id][0], produced[p.step_id][1])
            for p in reversed(prior)
            if p.step_id in produced and p.kind == "company_brain"
        ),
        None,
    )
    last_af = next(
        (
            (p.step_id, produced[p.step_id][0], produced[p.step_id][1])
            for p in reversed(prior)
            if p.step_id in produced and p.kind == "acl_filter"
        ),
        None,
    )
    consumed: list[tuple[str, str, str]] = []
    if _step_uses_placeholder(step, _COMPANY_BRAIN_PLACEHOLDER) and last_cb:
        consumed.append(last_cb)
    if _step_uses_placeholder(step, _ACL_FILTER_PLACEHOLDER) and last_af:
        consumed.append(last_af)
    if from_cb:
        if last_cb:
            consumed.append(last_cb)
        if cb_uri:
            sfx = cb_uri.split(":", 1)[1].strip()
            if sfx:
                try:
                    consumed.append((cb_uri, "company_brain", validate_acl_scope(sfx)))
                except ValueError:
                    pass
    exp_m_in = False
    for k, ref in step.inputs.items():
        pr = parse_step_input_ref(ref, known_step_ids=prior_ids)
        if pr is None:
            continue
        kn = str(k).strip().lower().replace("-", "_")
        if pr[0] == "step":
            if (
                kn in ("model", "merged")
                or str(pr[2] or "").strip().lower().replace("-", "_") == "merged"
            ):
                exp_m_in = True
            if pr[1] in produced:
                consumed.append((pr[1], produced[pr[1]][0], produced[pr[1]][1]))
        else:
            if kn in ("model", "merged"):
                exp_m_in = True
            ls = _read_local_artifact_acl_scope(pr[1])
            if ls:
                consumed.append((str(pr[1]), kn, ls))
    if (
        not exp_m_in
        and not (
            (isinstance(step.config.get("model"), str) and step.config["model"].strip())
            or (isinstance(body.get("model"), str) and body["model"].strip())
        )
        and acl_state["latest_16bit"]
    ):
        consumed.append(acl_state["latest_16bit"])
    return consumed


def _check_training_step_acl(
    step: _StepView,
    prior: Sequence[_StepView],
    prior_ids: set[str],
    pipeline: _PipelineView,
    s_model: str | None,
    acl_state: dict[str, Any],
    findings: list[HarnessCompatFinding],
) -> None:
    body = step.recipe_body
    tf = _as_mapping(step.recipe_body.get("transform"))
    produced = acl_state["produced_acl"]
    try:
        step_acl = (
            validate_acl_scope(_effective_step_acl(step, pipeline))
            if _effective_step_acl(step, pipeline) is not None
            else None
        )
    except ValueError:
        step_acl = None
    src_acl = _safe_acl(
        step.config.get("source_acl_scope")
        or step.config.get("data_acl_scope")
        or step.config.get("dataset_acl_scope")
        or body.get("source_acl_scope")
        or body.get("data_acl_scope")
        or body.get("dataset_acl_scope"),
        step.kind,
        "source_acl_scope",
        step.step_id,
        findings,
    )
    tgt_acl = _safe_acl(
        step.config.get("target_acl_scope")
        or step.config.get("output_acl_scope")
        or body.get("target_acl_scope")
        or body.get("output_acl_scope"),
        step.kind,
        "target_acl_scope",
        step.step_id,
        findings,
    )
    w_elig = bool(
        step.config.get("weight_eligible") is True
        or body.get("weight_eligible") is True
        or tf.get("weight_eligible") is True
    )
    shared = bool(
        step.config.get("shared_adapter") is True
        or step.config.get("shared") is True
        or body.get("shared_adapter") is True
        or body.get("shared") is True
    )
    cb_uri = _step_company_brain_uri(step)
    from_cb = (
        str(step.config.get("dataset") or tf.get("dataset") or "")
        .strip()
        .lower()
        .startswith("company_brain:")
        or cb_uri is not None
    )
    try:
        pipe_acl = (
            validate_acl_scope(pipeline.acl_scope) if pipeline.acl_scope is not None else None
        )
    except ValueError:
        pipe_acl = None
    eff_t = tgt_acl or ("org" if shared else (step_acl or pipe_acl or "org"))
    consumed = _collect_training_consumed_acls(step, prior, prior_ids, cb_uri, from_cb, acl_state)
    seen_lk: set[tuple[str, str]] = set()
    for pid, pk, ps in consumed:
        if not acl_allows_target(ps, eff_t) and (pid, ps) not in seen_lk:
            seen_lk.add((pid, ps))
            _add_hf(
                findings,
                "incompatible",
                "acl_scope_leak",
                pk,
                step.kind,
                (
                    f"Step {step.step_id!r} ({step.kind}, target acl_scope={eff_t!r}) "
                    f"consumes {pk} output produced at narrower/incompatible ACL scope {ps!r} "
                    f"(from {pid!r})."
                ),
                remedy=f"Scope step {step.step_id!r} to acl_scope={ps!r}.",
                stage_ids=(pid, step.step_id) if pid in produced else (step.step_id,),
            )
    if (
        src_acl is not None
        and _is_restricted_acl(src_acl)
        and not acl_allows_target(src_acl, eff_t)
        and (_is_restricted_acl(eff_t) or not w_elig)
    ):
        _add_hf(
            findings,
            "incompatible",
            "restricted_acl_shared_training",
            step.kind,
            "acl_scope",
            (
                f"Restricted source acl_scope {src_acl!r} cannot train an artifact scoped to "
                f"{eff_t!r}."
            ),
            remedy=(
                f"Train a dedicated artifact scoped to {src_acl!r} or set weight_eligible: true."
            ),
            stage_ids=(step.step_id,),
        )
    if (
        step_acl is not None
        and _is_restricted_acl(step_acl)
        and not w_elig
        and (
            (tgt_acl is not None and not acl_allows_target(step_acl, tgt_acl)) or shared or from_cb
        )
    ):
        _add_hf(
            findings,
            "incompatible",
            "restricted_acl_shared_training",
            step.kind,
            "acl_scope",
            (
                f"Training step {step.step_id!r} uses restricted acl_scope {step_acl!r} for "
                "shared/company_brain training without weight_eligible: true."
            ),
            remedy="Keep restricted facts in retrieval or authorize with weight_eligible: true.",
            stage_ids=(step.step_id,),
        )
    for sid, ssc, sel in acl_state["restricted_srcs"]:
        if not acl_allows_target(ssc, eff_t) and (_is_restricted_acl(eff_t) or not (w_elig or sel)):
            _add_hf(
                findings,
                "incompatible",
                "restricted_acl_shared_training",
                step.kind,
                "acl_scope",
                (
                    f"Restricted source step {sid!r} ({ssc!r}) cannot train step "
                    f"{step.step_id!r} ({eff_t!r}) without weight_eligible: true."
                ),
                remedy=f"Scope the step to {ssc!r} or clear weight_eligible: true.",
                stage_ids=(sid, step.step_id),
            )
    produced[step.step_id] = (step.kind, eff_t)
    if step.kind not in _SPECIALIST_TRAINING_KINDS:
        if _step_emits_merged_16bit(step, step_model=s_model):
            acl_state["latest_16bit"], acl_state["latest_adapter"] = (
                (step.step_id, step.kind, eff_t),
                None,
            )
        else:
            acl_state["latest_adapter"] = (step.step_id, step.kind, eff_t)

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Iluvatar Labs

"""Pre-parse pipeline step contract simulation, dependency analysis, and Kahn ``Fix Order`` planner.

Runs cleanly on raw YAML mappings BEFORE ``PipelineRecipe._validate_graph`` raises on
forward references or cycles, deriving all step-output semantics directly from Core's
``actuator.recipes.compat`` and ``actuator.recipes.stages``.
"""

from __future__ import annotations

import heapq
from collections.abc import Mapping
from typing import Any

from actuator.recipes.compat.rules_pipeline import _WEIGHT_REBASE_FOLLOWERS
from actuator.recipes.planner._order_contracts import (
    _BUNDLE_PAYLOAD_KINDS,
    _EVALUATOR_KINDS,
    _SPECIALIST_BUNDLE_KIND,
    _WEIGHT_ARTIFACT_KINDS,
    _WEIGHT_CONSUMING_KINDS,
    _WEIGHT_INPUT_KEYS,
    _check_evaluators,
    _check_merge_and_trace,
    _mapping,
    _resolve_ref,
    _simulate_contracts,
)
from actuator.recipes.planner.roundtrip import step_enabled
from actuator.recipes.stages import (
    CANONICAL_STAGE_INDEX,
    CompatFinding,
    acl_allows_target,
    validate_acl_scope,
)

INTRA_STAGE_ORDER_RANK: dict[str, int] = {
    "task_synth": 0,
    "acl_filter": 1,
    "company_brain": 1,
    "verifier_hygiene": 2,
    "qualify": 3,
    "trace_repair": 10,
    "trace_sft": 20,
    "convert": 5,
    "rotate": 10,
    "prune_moe": 20,
    "eval_harness": 10,
    "eval_safety": 12,
    "eval_epistemic": 12,
    "eval_quantized": 13,
    "export": 20,
    "bundle": 90,
}
VERIFIED_ORDER_CODES: frozenset[str] = frozenset(
    {
        "surgery_before_ptq",
        "rotate_before_ptq",
        "prune_before_ptq",
        "merge_base_intermediate_barrier",
        "steer_baked_before_export",
    }
)
FIXABLE_ORDER_CODES: frozenset[str] = frozenset(
    {
        "stage_order_violation",
        "surgery_after_quantize",
        "rotate_after_quantize",
    }
)

_SUBORDER_PAIRS: tuple[tuple[str, str], ...] = (
    ("task_synth", "verifier_hygiene"),
    ("task_synth", "qualify"),
    ("verifier_hygiene", "qualify"),
    ("trace_repair", "trace_sft"),
    ("eval_harness", "bundle"),
    ("eval_safety", "bundle"),
    ("eval_epistemic", "bundle"),
    ("eval_quantized", "bundle"),
    ("export", "bundle"),
)


def _step_uses_placeholder(step: Mapping[str, Any], token: str) -> bool:
    cfg = _mapping(step.get("config"))
    body = _mapping(step.get("recipe"))
    tr = _mapping(body.get("transform"))
    return any(
        isinstance(src.get(k), str) and src[k].strip() == token
        for src in (cfg, tr, body)
        for k in ("environment", "dataset", "source", "tasks", "input", "rollouts")
    )


def _step_uses_cb_skills(step: Mapping[str, Any]) -> bool:
    cfg = _mapping(step.get("config"))
    body = _mapping(step.get("recipe"))
    tr = _mapping(body.get("transform"))
    for src in (cfg, tr, body):
        for k in ("skald_skill_cards_dir", "skill_cards_dir"):
            if isinstance(src.get(k), str) and src[k].strip() == "$company_brain_skills":
                return True
    skald_on = bool(cfg.get("skald_enabled") or tr.get("skald_enabled"))
    explicit = (
        cfg.get("skald_skill_cards_dir")
        or cfg.get("skill_cards_dir")
        or tr.get("skald_skill_cards_dir")
    )
    return skald_on and not explicit and _step_uses_placeholder(step, "$company_brain")


def _check_one_bundle(
    idx: int,
    sid: str,
    step: Mapping[str, Any],
    enabled_ids: list[str],
    kind_by_id: dict[str, str],
    sim: dict[str, Any],
    eval_info: dict[str, dict[str, Any]],
    pipe_acl: str | None,
    enabled_set: set[str],
    all_set: set[str],
) -> list[CompatFinding]:
    findings: list[CompatFinding] = []
    inputs = _mapping(step.get("inputs"))
    cfg = _mapping(step.get("config"))
    preceding = set(enabled_ids[:idx])
    later = set(enabled_ids[idx + 1 :])
    weight_prods = {
        s
        for s in enabled_ids
        if sim["step_output_kind"].get(s) in ("adapter", "merged", "quantized")
    }
    payloads: list[tuple[str, Any]] = []
    verdict_ids: list[str] = []
    for k, ref in inputs.items():
        if ref in (None, ""):
            continue
        kn = str(k).strip().lower().replace("-", "_")
        p = _resolve_ref(ref, enabled_ids=enabled_set, all_ids=all_set)
        if p and p[0] == "step":
            dep = str(p[1] or "").strip()
            raw_art = str(p[2] or "").strip().lower().replace("-", "_")
            eff = raw_art or (kn if kn in (_BUNDLE_PAYLOAD_KINDS | {"verdict"}) else "")
            if eff == "verdict":
                if dep in preceding:
                    if (
                        "verdict" in sim["step_artifacts"].get(dep, frozenset())
                        or kind_by_id.get(dep) in _EVALUATOR_KINDS
                    ):
                        verdict_ids.append(dep)
                    else:
                        findings.append(
                            CompatFinding(
                                level="incompatible",
                                code="bundle_invalid_artifact_input",
                                block_a="bundle",
                                block_b=kind_by_id.get(dep, "step"),
                                stage_ids=(sid, dep),
                                message=(
                                    f"`bundle` ({sid!r}) requests 'verdict' from {dep!r}, "
                                    "which does not produce one."
                                ),
                                remedy=f"Point `bundle.inputs.{k}` at an evaluator step.",
                            )
                        )
                continue
        elif p and p[0] == "path" and kn == "verdict":
            continue
        payloads.append((kn, ref))

    del_w: list[str] = []
    del_sp: list[str] = []
    del_p: list[str] = []
    ext_w = False
    if payloads:
        has_ok = deferred = bad_emitted = False
        for kn, ref in payloads:
            p = _resolve_ref(ref, enabled_ids=enabled_set, all_ids=all_set)
            if p is None:
                bad_emitted = True
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="bundle_invalid_artifact_input",
                        block_a="bundle",
                        block_b="pipeline",
                        stage_ids=(sid,),
                        message=(
                            f"`bundle` ({sid!r}) input {kn!r} is not a valid artifact reference."
                        ),
                        remedy=(
                            "Wire a compatible model, adapter, specialist bundle, "
                            "harness_patch, or serving_kit artifact."
                        ),
                    )
                )
                continue
            if p[0] == "path":
                if kn in (_BUNDLE_PAYLOAD_KINDS | {"model", "model_path"}):
                    has_ok = True
                    ext_w = ext_w or (kn in _WEIGHT_INPUT_KEYS)
                else:
                    bad_emitted = True
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="bundle_invalid_artifact_input",
                            block_a="bundle",
                            block_b="pipeline",
                            stage_ids=(sid,),
                            message=(
                                f"`bundle` ({sid!r}) input {kn!r} is not a supported bundle "
                                "payload kind."
                            ),
                            remedy=(
                                "Use adapter, merged, gguf, vllm, mlx, torchao, serving_kit, "
                                "harness_patch, or a specialist bundle key."
                            ),
                        )
                    )
                continue
            dep = str(p[1] or "").strip()
            raw_art = str(p[2] or "").strip().lower().replace("-", "_")
            art = raw_art or (kn if kn in _BUNDLE_PAYLOAD_KINDS else "")
            if dep not in enabled_set:
                deferred = True
                continue
            dep_arts = sim["step_bundle_artifacts"].get(dep, frozenset())
            matches = (
                (art in _BUNDLE_PAYLOAD_KINDS and art in dep_arts)
                if art
                else bool(dep_arts & _BUNDLE_PAYLOAD_KINDS)
            )
            if not matches:
                bad_emitted = True
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="bundle_invalid_artifact_input",
                        block_a="bundle",
                        block_b=kind_by_id.get(dep, "step"),
                        stage_ids=(sid, dep),
                        message=(
                            f"`bundle` ({sid!r}) requests {art or kn or 'payload'!r} from "
                            f"{dep!r}, which does not produce that artifact."
                        ),
                        remedy=f"Wire an artifact that {dep!r} actually produces.",
                    )
                )
            elif dep in preceding:
                has_ok = True
                res_art = art or next((a for a in dep_arts if a in _WEIGHT_ARTIFACT_KINDS), "")
                if res_art in _WEIGHT_ARTIFACT_KINDS or (
                    kn in _WEIGHT_INPUT_KEYS and dep in weight_prods
                ):
                    del_w.append(dep)
                elif res_art in _SPECIALIST_BUNDLE_KIND.values() or (
                    not res_art and bool(dep_arts & set(_SPECIALIST_BUNDLE_KIND.values()))
                ):
                    del_sp.append(dep)
                if res_art == "harness_patch" or kn == "harness_patch":
                    del_p.append(dep)
            else:
                deferred = True
        if not has_ok and not deferred and not bad_emitted:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="bundle_no_packageable_artifact",
                    block_a="bundle",
                    block_b="pipeline",
                    stage_ids=(sid,),
                    message=f"`bundle` ({sid!r}) has no packageable deliverable payload.",
                    remedy=(
                        "Wire a compatible model, adapter, specialist bundle, harness_patch, "
                        "or serving_kit input."
                    ),
                )
            )
    else:
        has_before = any(pid in sim["implicit_bundle_producers"] for pid in preceding)
        has_later = any(lid in sim["implicit_bundle_producers"] for lid in later)
        if not has_before and not has_later:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="bundle_no_packageable_artifact",
                    block_a="bundle",
                    block_b="pipeline",
                    stage_ids=(sid,),
                    message=f"`bundle` ({sid!r}) has no packageable upstream artifact to deliver.",
                    remedy=(
                        "Add a weight, specialist, harness_patch, or serving_kit step before "
                        "`bundle`, or wire an explicit input."
                    ),
                )
            )
        elif has_before:
            imp_prod = (
                sim["active_specialist_before"].get(sid)
                or sim["active_weight_before"].get(sid)
                or sim["active_patch_before"].get(sid)
            )
            if sim["active_specialist_before"].get(sid):
                del_sp.append(imp_prod)
            elif sim["active_weight_before"].get(sid):
                del_w.append(imp_prod)
            elif imp_prod:
                del_p.append(imp_prod)
            if imp_prod and imp_prod in sim["produced_acl"]:
                raw_dst = cfg.get("acl_scope") or step.get("acl_scope") or pipe_acl or "org"
                try:
                    dst_acl = validate_acl_scope(str(raw_dst))
                except ValueError:
                    dst_acl = None
                if dst_acl is not None:
                    pk, ps = sim["produced_acl"][imp_prod]
                    if not acl_allows_target(ps, dst_acl):
                        findings.append(
                            CompatFinding(
                                level="incompatible",
                                code="acl_scope_leak",
                                block_a=pk,
                                block_b="bundle",
                                stage_ids=(imp_prod, sid),
                                message=(
                                    f"Delivery step {sid!r} (acl_scope={dst_acl!r}) cannot "
                                    f"package {pk} artifact from {imp_prod!r} scoped to {ps!r}"
                                    "."
                                ),
                                remedy=f"Scope {sid!r} (or the pipeline) to acl_scope={ps!r}.",
                            )
                        )

    paired = list(dict.fromkeys(verdict_ids))
    if not paired:
        prec_h = [pid for pid in enabled_ids[:idx] if kind_by_id[pid] == "eval_harness"]
        prec_o = [
            pid
            for pid in enabled_ids[:idx]
            if kind_by_id[pid] in ("eval_safety", "eval_epistemic", "eval_quantized")
        ]
        paired = [prec_h[-1]] if prec_h else ([prec_o[-1]] if prec_o else [])
    if paired and not ext_w:
        for ev_id in paired:
            ev = eval_info.get(ev_id)
            if not ev or ev.get("external"):
                continue
            ev_k = str(ev["kind"])
            ev_w = ev.get("weight_origin")
            ev_p = ev.get("patch_step")
            if del_sp and not del_w and ev_w is not None:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="bundle_evaluated_artifact_mismatch",
                        block_a="bundle",
                        block_b=ev_k,
                        stage_ids=(sid, ev_id),
                        message=(
                            f"`bundle` ({sid!r}) implicitly delivers specialist {del_sp[0]!r}"
                            f", differing from weights ({ev_w!r}) evaluated by {ev_id!r}."
                        ),
                        remedy=(
                            f"Explicitly wire evaluated weights from {ev_w!r} in `{sid}.inputs`."
                        ),
                    )
                )
            if del_w:
                bad_w = [
                    d
                    for d in del_w
                    if ev_w is None
                    or (
                        sim["passthrough_origin"].get(d, d) != ev_w
                        and not (
                            ev_k == "eval_safety" and sim["quantize_source_16bit"].get(d) == ev_w
                        )
                    )
                ]
                if bad_w:
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="bundle_evaluated_artifact_mismatch",
                            block_a="bundle",
                            block_b=ev_k,
                            stage_ids=(sid, ev_id),
                            message=(
                                f"`bundle` ({sid!r}) delivers weights from {', '.join(bad_w)}"
                                f", differing from artifact ({ev_w!r}) evaluated by {ev_id!r}."
                            ),
                            remedy=(
                                f"Align `{sid}.inputs` with {ev_id!r} or re-evaluate the "
                                "delivered weights."
                            ),
                        )
                    )
            if ev_k == "eval_harness" and ev_p and del_p and ev_p not in del_p:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="bundle_evaluated_artifact_mismatch",
                        block_a="bundle",
                        block_b=ev_k,
                        stage_ids=(sid, ev_id),
                        message=(
                            f"`bundle` ({sid!r}) delivers harness_patch {', '.join(del_p)}, "
                            f"differing from {ev_p!r} evaluated by {ev_id!r}."
                        ),
                        remedy=f"Package harness_patch {ev_p!r} evaluated by {ev_id!r}.",
                    )
                )
    return findings


def _step_has_explicit_weight(
    step: Mapping[str, Any], enabled_set: set[str], all_set: set[str], weight_prods: set[str]
) -> bool:
    cfg = _mapping(step.get("config"))
    body = _mapping(step.get("recipe"))
    if (isinstance(cfg.get("model"), str) and cfg["model"].strip()) or (
        isinstance(body.get("model"), str) and body["model"].strip()
    ):
        return True
    for in_k, ref in _mapping(step.get("inputs")).items():
        p = _resolve_ref(ref, enabled_ids=enabled_set, all_ids=all_set)
        if p is None:
            continue
        if str(in_k).strip().lower().replace("-", "_") in _WEIGHT_INPUT_KEYS:
            return True
        if p[0] == "step":
            art = str(p[2] or "").strip().lower().replace("-", "_")
            if art in _WEIGHT_ARTIFACT_KINDS or (not art and str(p[1]) in weight_prods):
                return True
    return False


def _reinsert_disabled(
    sorted_enabled: list[str],
    all_ids: list[str],
    step_by_id: dict[str, Mapping[str, Any]],
    enabled_set: set[str],
    all_set: set[str],
) -> list[str]:
    orig_pos = {sid: i for i, sid in enumerate(all_ids)}
    disabled = [sid for sid in all_ids if sid not in enabled_set]
    if not disabled:
        return list(sorted_enabled)
    disabled_set = set(disabled)
    deps: dict[str, set[str]] = {sid: set() for sid in all_ids}
    cons: dict[str, set[str]] = {sid: set() for sid in all_ids}
    for sid in all_ids:
        for ref in _mapping(step_by_id[sid].get("inputs")).values():
            p = _resolve_ref(ref, enabled_ids=enabled_set, all_ids=all_set)
            if p and p[0] == "step":
                dep = str(p[1] or "").strip()
                if dep in all_set and dep != sid:
                    deps[sid].add(dep)
                    cons[dep].add(sid)
    d_adj: dict[str, set[str]] = {d: set() for d in disabled}
    d_in: dict[str, int] = dict.fromkeys(disabled, 0)
    for d in disabled:
        for dep in deps[d]:
            if dep in disabled_set and d not in d_adj[dep]:
                d_adj[dep].add(d)
                d_in[d] += 1
    heap = [(orig_pos[d], d) for d in disabled if d_in[d] == 0]
    heapq.heapify(heap)
    ordered_d: list[str] = []
    while heap:
        _, cur = heapq.heappop(heap)
        ordered_d.append(cur)
        for nxt in d_adj[cur]:
            d_in[nxt] -= 1
            if d_in[nxt] == 0:
                heapq.heappush(heap, (orig_pos[nxt], nxt))
    ordered_d.extend(d for d in disabled if d not in set(ordered_d))

    order = list(sorted_enabled)
    placed_d: set[str] = set()
    for did in ordered_d:
        min_i = max((order.index(dep) + 1 for dep in deps[did] if dep in order), default=0)
        max_i = min((order.index(c) for c in cons[did] if c in order), default=len(order))
        after_prev = max(
            (i + 1 for i, x in enumerate(order) if x in placed_d and orig_pos[x] < orig_pos[did]),
            default=0,
        )
        desired = max(min(orig_pos[did], len(order)), after_prev)
        ins = max(min_i, min(desired, max_i)) if min_i <= max_i else min_i
        order.insert(ins, did)
        placed_d.add(did)
    return order


def _can_reach(adj: dict[str, set[str]], src: str, dst: str) -> bool:
    if src == dst:
        return True
    seen = {src}
    stack = [src]
    while stack:
        node = stack.pop()
        for nxt in adj.get(node, ()):
            if nxt == dst:
                return True
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return False


def _add_structural_edges(
    enabled_ids: list[str],
    step_by_id: dict[str, Mapping[str, Any]],
    kind_by_id: dict[str, str],
    sim: dict[str, Any],
    producers: dict[str, list[str]],
    adj: dict[str, set[str]],
    indeg: dict[str, int],
    enabled_set: set[str],
    all_set: set[str],
) -> None:
    def _edge(u: str, v: str) -> None:
        if u in adj and v in adj and v not in adj[u]:
            adj[u].add(v)
            indeg[v] += 1

    for ek, lk in _SUBORDER_PAIRS:
        for u in producers.get(ek, ()):
            for v in producers.get(lk, ()):
                if u != v:
                    _edge(u, v)

    for m_idx, mid in enumerate(enabled_ids):
        if kind_by_id[mid] != "merge_base":
            continue
        m_step = step_by_id[mid]
        m_in = _mapping(m_step.get("inputs"))
        m_cfg = _mapping(m_step.get("config"))
        has_exp = any(
            _resolve_ref(v, enabled_ids=enabled_set, all_ids=all_set) is not None
            for k, v in m_in.items()
            if str(k).strip().lower() in ("adapter", "model")
        ) or bool(isinstance(m_cfg.get("model"), str) and m_cfg["model"].strip())
        prior = [u for u in enabled_ids[:m_idx] if sim["step_output_kind"].get(u) == "adapter"]
        later = [
            v
            for v in enabled_ids[m_idx + 1 :]
            if CANONICAL_STAGE_INDEX.get(kind_by_id[v]) in (1, 2)
            and kind_by_id[v] in _WEIGHT_REBASE_FOLLOWERS
        ]
        if (prior or has_exp) and later:
            for u in prior:
                if not _can_reach(adj, mid, u):
                    _edge(u, mid)
            for v in later:
                if not _can_reach(adj, v, mid):
                    _edge(mid, v)

    weight_prods = {
        s
        for s in enabled_ids
        if sim["step_output_kind"].get(s) in ("adapter", "merged", "quantized")
    }
    sub_set = set(_SUBORDER_PAIRS)
    for v_idx, vid in enumerate(enabled_ids):
        vk = kind_by_id[vid]
        if vk not in _WEIGHT_CONSUMING_KINDS or _step_has_explicit_weight(
            step_by_id[vid], enabled_set, all_set, weight_prods
        ):
            continue
        v_stage = int(CANONICAL_STAGE_INDEX.get(vk, 99))
        for u_idx in range(v_idx - 1, -1, -1):
            uid = enabled_ids[u_idx]
            uk = kind_by_id[uid]
            if (
                uid in weight_prods
                and int(CANONICAL_STAGE_INDEX.get(uk, 99)) <= v_stage
                and (vk, uk) not in sub_set
                and not _can_reach(adj, vid, uid)
            ):
                _edge(uid, vid)


def _empty_order_result() -> dict[str, Any]:
    return {
        "findings": [],
        "has_forward_ref": False,
        "has_placeholder_inversion": False,
        "has_cycle": False,
        "has_unknown_ref": False,
        "suggested_order": None,
        "candidate_order": None,
        "forward_pairs": set(),
        "replaced_placeholder_keys": set(),
    }


def analyze_pipeline_order(parsed_yaml: Mapping[str, Any]) -> dict[str, Any]:
    """Analyze ``steps:`` ordering, references, and artifact contracts prior to strict graph parse."""
    raw_steps = parsed_yaml.get("steps")
    if not isinstance(raw_steps, list):
        return _empty_order_result()
    step_dicts = [s for s in raw_steps if isinstance(s, Mapping)]
    all_ids = [str(s.get("id") or "").strip() for s in step_dicts]
    if not all_ids or any(not sid for sid in all_ids) or len(set(all_ids)) != len(all_ids):
        return _empty_order_result()

    pipe_model = (
        str(parsed_yaml.get("model")).strip()
        if isinstance(parsed_yaml.get("model"), str) and parsed_yaml["model"].strip()
        else None
    )
    pipe_acl = (
        str(parsed_yaml.get("acl_scope")).strip()
        if isinstance(parsed_yaml.get("acl_scope"), str) and parsed_yaml["acl_scope"].strip()
        else None
    )
    all_set = set(all_ids)
    step_by_id = {str(s.get("id") or "").strip(): s for s in step_dicts}
    enabled_steps = [s for s in step_dicts if step_enabled(s)]
    enabled_ids = [str(s.get("id") or "").strip() for s in enabled_steps]
    enabled_set = set(enabled_ids)
    pos_by_id = {sid: i for i, sid in enumerate(enabled_ids)}
    kind_by_id = {
        str(s.get("id") or "").strip(): str(s.get("kind") or "").strip() for s in enabled_steps
    }

    sim = _simulate_contracts(
        enabled_steps,
        pipeline_model=pipe_model,
        pipeline_acl=pipe_acl,
        enabled_ids=enabled_set,
        all_ids=all_set,
    )
    adj: dict[str, set[str]] = {sid: set() for sid in enabled_ids}
    indeg: dict[str, int] = dict.fromkeys(enabled_ids, 0)
    findings: list[CompatFinding] = list(sim["export_findings"])
    has_fwd = has_ph = has_unk = False
    fwd_pairs: set[tuple[str, str]] = set()
    rep_ph: set[tuple[str, str]] = set()

    for step in enabled_steps:
        sid = str(step.get("id") or "").strip()
        sk = kind_by_id[sid] or "step"
        for ref in _mapping(step.get("inputs")).values():
            p = _resolve_ref(ref, enabled_ids=enabled_set, all_ids=all_set)
            if not p or p[0] != "step" or not str(p[1] or "").strip():
                continue
            dep = str(p[1]).strip()
            if dep not in all_set:
                has_unk = True
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="unknown_step_reference",
                        block_a=sk,
                        block_b="pipeline",
                        stage_ids=(sid,),
                        message=f"Step {sid!r} ({sk}) references unknown step {dep!r}.",
                        remedy="Point from_step at an existing step ID in this pipeline.",
                    )
                )
            elif dep not in pos_by_id:
                has_unk = True
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="disabled_step_reference",
                        block_a=sk,
                        block_b="pipeline",
                        stage_ids=(sid, dep),
                        message=f"Step {sid!r} ({sk}) references disabled step {dep!r}.",
                        remedy=f"Enable step {dep!r} or remove the reference from {sid!r}.",
                    )
                )
            else:
                if sid not in adj[dep]:
                    adj[dep].add(sid)
                    indeg[sid] += 1
                if pos_by_id[dep] > pos_by_id[sid]:
                    has_fwd = True
                    fwd_pairs.add((sid, dep))
                    dk = kind_by_id[dep] or "step"
                    findings.append(
                        CompatFinding(
                            level="ordered",
                            code="forward_step_reference",
                            block_a=sk,
                            block_b=dk,
                            stage_ids=(sid, dep),
                            message=(
                                f"Step {sid!r} ({sk}) references {dep!r} ({dk}), which is "
                                "placed below it."
                            ),
                            remedy=(
                                f"Move {dep!r} ahead of {sid!r}, or click Fix Order Automatically."
                            ),
                            spec_label="Ordered",
                        )
                    )

    findings.extend(
        _check_merge_and_trace(enabled_ids, step_by_id, kind_by_id, sim, enabled_set, all_set)
    )
    ev_findings, ev_info = _check_evaluators(
        enabled_ids, step_by_id, kind_by_id, sim, enabled_set, all_set
    )
    findings.extend(ev_findings)
    for idx, sid in enumerate(enabled_ids):
        if kind_by_id[sid] == "bundle":
            findings.extend(
                _check_one_bundle(
                    idx,
                    sid,
                    step_by_id[sid],
                    enabled_ids,
                    kind_by_id,
                    sim,
                    ev_info,
                    pipe_acl,
                    enabled_set,
                    all_set,
                )
            )

    producers: dict[str, list[str]] = {}
    for sid in enabled_ids:
        producers.setdefault(kind_by_id[sid], []).append(sid)
    for step in enabled_steps:
        sid = str(step.get("id") or "").strip()
        sk = kind_by_id[str(step.get("id") or "").strip()] or "step"
        for tok, pk, code, pred in (
            (
                "$task_synth",
                "task_synth",
                "task_synth_order",
                lambda s: _step_uses_placeholder(s, "$task_synth"),
            ),
            (
                "$acl_filter",
                "acl_filter",
                "acl_filter_order",
                lambda s: _step_uses_placeholder(s, "$acl_filter"),
            ),
            (
                "$company_brain",
                "company_brain",
                "company_brain_order",
                lambda s: _step_uses_placeholder(s, "$company_brain"),
            ),
            (
                "$company_brain_skills",
                "company_brain",
                "company_brain_skills_order",
                _step_uses_cb_skills,
            ),
        ):
            if not pred(step):
                continue
            pids = [pid for pid in producers.get(pk, ()) if pid != sid]
            if not pids:
                continue
            for pid in pids:
                if sid not in adj[pid]:
                    adj[pid].add(sid)
                    indeg[sid] += 1
            if not any(pos_by_id[pid] < pos_by_id[sid] for pid in pids):
                has_ph = True
                rep_ph.add((sid, code))
                findings.append(
                    CompatFinding(
                        level="ordered",
                        code=code,
                        block_a=sk,
                        block_b=pk,
                        stage_ids=(sid, pids[0]),
                        message=(
                            f"Step {sid!r} ({sk}) consumes {tok!r}, produced by {pids[0]!r} ("
                            f"{pk}) placed below it."
                        ),
                        remedy=(
                            f"Move {pids[0]!r} ahead of {sid!r}, or click Fix Order Automatically."
                        ),
                        spec_label="Ordered",
                    )
                )

    _add_structural_edges(
        enabled_ids, step_by_id, kind_by_id, sim, producers, adj, indeg, enabled_set, all_set
    )

    def _hkey(sid: str) -> tuple[int, int, int, str]:
        k = kind_by_id[sid]
        return (
            int(CANONICAL_STAGE_INDEX.get(k, 99)),
            int(INTRA_STAGE_ORDER_RANK.get(k, 50)),
            pos_by_id[sid],
            sid,
        )

    heap = [_hkey(sid) for sid in enabled_ids if indeg[sid] == 0]
    heapq.heapify(heap)
    sorted_en: list[str] = []
    while heap:
        _, _, _, cur = heapq.heappop(heap)
        sorted_en.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, _hkey(nxt))

    has_cycle = len(sorted_en) < len(enabled_ids)
    cand_order: list[str] | None = None
    sug_order: list[str] | None = None
    if has_cycle:
        rem = tuple(sid for sid in enabled_ids if sid not in set(sorted_en))
        findings = [f for f in findings if f.code != "forward_step_reference"]
        findings.append(
            CompatFinding(
                level="incompatible",
                code="step_dependency_cycle",
                block_a=kind_by_id[rem[0]] or "step",
                block_b=kind_by_id[rem[-1]] or "step",
                stage_ids=rem,
                message=f"Circular step dependency detected among: {', '.join(rem)}.",
                remedy=(
                    "Remove one of the circular from_step references so steps form an "
                    "acyclic order."
                ),
            )
        )
    else:
        covered = set(fwd_pairs) | {
            (f.stage_ids[0], f.stage_ids[1]) for f in findings if len(f.stage_ids) >= 2
        }
        for ek, lk in _SUBORDER_PAIRS:
            for u in producers.get(ek, ()):
                for v in producers.get(lk, ()):
                    if pos_by_id[u] > pos_by_id[v] and (v, u) not in covered:
                        findings.append(
                            CompatFinding(
                                level="ordered",
                                code="stage_suborder",
                                block_a=lk,
                                block_b=ek,
                                stage_ids=(v, u),
                                message=(
                                    f"Step {v!r} ({lk}) is placed before {u!r} ({ek}); {ek} "
                                    "should run first."
                                ),
                                remedy=(
                                    f"Move {u!r} ahead of {v!r}, or click Fix Order Automatically."
                                ),
                                spec_label="Ordered",
                            )
                        )
        if sorted_en != enabled_ids:
            cand_order = _reinsert_disabled(sorted_en, all_ids, step_by_id, enabled_set, all_set)
            if any(f.level == "ordered" for f in findings):
                sug_order = cand_order

    return {
        "findings": findings,
        "has_forward_ref": has_fwd,
        "has_placeholder_inversion": has_ph,
        "has_cycle": has_cycle,
        "has_unknown_ref": has_unk,
        "suggested_order": sug_order,
        "candidate_order": cand_order,
        "forward_pairs": fwd_pairs,
        "replaced_placeholder_keys": rep_ph,
    }

"""Completed-step resume verification and typed harness/coopt state deserialization."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.audit.evidence import digest_problems
from actuator.recipes.pipeline._receipts_gates import _read_json_mapping
from actuator.recipes.pipeline._receipts_provenance import _step_config_digest
from actuator.recipes.pipeline.types import _compute_artifact_digest
from actuator.recipes.stages import (
    PipelineRecipe,
    StepExecutionResult,
    StepSpec,
    validate_acl_scope,
)


def _load_hygiene_report(path: Path | None) -> Any | None:
    doc = _read_json_mapping(path)
    if (
        doc is None
        or not isinstance(doc.get("dataset"), str)
        or not isinstance(doc.get("passed_task_ids"), list)
        or not isinstance(doc.get("quarantined"), list)
    ):
        return None
    from actuator.harness.contracts import HygieneReport, HygieneTaskStatus

    try:
        mk = lambda q: HygieneTaskStatus(
            task_id=str(q["task_id"]),
            passed=bool(q.get("passed", False)),
            reference_score=q.get("reference_score"),
            noop_score=q.get("noop_score"),
            wrong_score=q.get("wrong_score"),
            reason=str(q.get("reason") or ""),
            reference_available=bool(q.get("reference_available", True)),
            alt_valid_score=q.get("alt_valid_score"),
            alt_valid_available=bool(q.get("alt_valid_available", False)),
        )
        return HygieneReport(
            dataset=doc["dataset"],
            passed_task_ids=tuple(str(x) for x in doc["passed_task_ids"]),
            quarantined=tuple(mk(q) for q in doc["quarantined"] if isinstance(q, Mapping)),
            checked_at=str(doc.get("checked_at") or ""),
            reference_unavailable_ids=tuple(
                str(x) for x in (doc.get("reference_unavailable_ids") or ())
            ),
            checks_total=int(doc.get("checks_total", 0)),
            checks_cached=int(doc.get("checks_cached", 0)),
            max_concurrent_containers=int(doc.get("max_concurrent_containers", 1)),
            unchecked=tuple(mk(u) for u in (doc.get("unchecked") or ()) if isinstance(u, Mapping)),
            checks_infra_failed=int(doc.get("checks_infra_failed", 0)),
        )
    except (ValueError, KeyError, TypeError):
        return None


def _load_harness_patch(hp: Any) -> Any | None:
    if not isinstance(hp, Mapping):
        return None
    from actuator.harness.contracts import HarnessPatchArtifact

    try:
        pdir = Path(str(hp["patch_dir"]))
        if not pdir.is_dir():
            return None
        return HarnessPatchArtifact(
            patch_id=str(hp["patch_id"]),
            engine="skillopt" if hp.get("engine") == "skillopt" else "gepa",
            base_surface_sha256=str(hp["base_surface_sha256"]),
            patch_dir=pdir,
            changed_files=tuple(str(x) for x in (hp.get("changed_files") or ())),
            diff_text=str(hp.get("diff_text") or ""),
            dev_score_before=float(hp.get("dev_score_before", 0.0)),
            dev_score_after=float(hp.get("dev_score_after", 0.0)),
            escaped_violations=int(hp.get("escaped_violations", 0)),
            guard_block_rate_before=float(hp.get("guard_block_rate_before", 0.0)),
            guard_block_rate_after=float(hp.get("guard_block_rate_after", 0.0)),
            promoted=bool(hp.get("promoted", False)),
            reason=str(hp.get("reason") or ""),
            per_task_scores_before=dict(hp.get("per_task_scores_before") or {}),
            per_task_scores_after=dict(hp.get("per_task_scores_after") or {}),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _parse_coopt_rollouts(raw_rollouts: Mapping[str, Any]) -> dict[str, list[Any]] | None:
    from actuator.harness.contracts import RolloutResult, RolloutTurn

    parsed: dict[str, list[Any]] = {}
    for arm, items in raw_rollouts.items():
        if not isinstance(items, list):
            return None
        arm_list: list[Any] = []
        for r in items:
            if not isinstance(r, Mapping):
                return None
            raw_turns = r.get("turns")
            if not isinstance(raw_turns, list):
                return None
            if "n_turns" in r and (
                isinstance(r["n_turns"], bool) or len(raw_turns) != int(r["n_turns"])
            ):
                return None
            turns: list[RolloutTurn] = []
            for t in raw_turns:
                if (
                    not isinstance(t, Mapping)
                    or "turn_idx" not in t
                    or isinstance(t["turn_idx"], bool)
                ):
                    return None
                raw_tcs = t.get("tool_calls") or ()
                if not isinstance(raw_tcs, (list, tuple)) or any(
                    not isinstance(tc, Mapping) for tc in raw_tcs
                ):
                    return None
                turns.append(
                    RolloutTurn(
                        turn_idx=int(t["turn_idx"]),
                        tool_calls=tuple(dict(tc) for tc in raw_tcs),
                        assistant_text=str(t.get("assistant_text") or ""),
                        compacted=bool(t.get("compacted", False)),
                        guard_blocked=bool(t.get("guard_blocked", False)),
                    )
                )
            arm_list.append(
                RolloutResult(
                    task_id=str(r["task_id"]),
                    group_id=str(r["group_id"]),
                    attempt_idx=int(r["attempt_idx"]),
                    harness_name=str(r["harness_name"]),
                    ok=bool(r["ok"]),
                    reward=float(r["reward"]),
                    correctness=float(r["correctness"]),
                    n_tool_calls=int(r["n_tool_calls"]),
                    output_tokens=int(r["output_tokens"]),
                    reasoning_tokens=int(r.get("reasoning_tokens", 0)),
                    wall_s=float(r.get("wall_s", 0.0)),
                    turns=tuple(turns),
                    infra_error=r.get("infra_error"),
                    guard_blocks=int(r.get("guard_blocks", 0)),
                    compaction_count=int(r.get("compaction_count", 0)),
                    turn_mismatch=int(r.get("turn_mismatch", 0)),
                    final_text=str(r.get("final_text") or ""),
                    atif_path=Path(str(r["atif_path"])) if r.get("atif_path") else None,
                    timed_out=r.get("timed_out"),
                )
            )
        parsed[str(arm)] = arm_list
    return parsed


def _parse_coopt_eval_meta(
    ev_st: Mapping[str, Any], rollouts: Mapping[str, Any]
) -> dict[str, Any] | None:
    if not (
        isinstance(ev_st.get("producer_step_id"), str)
        and ev_st["producer_step_id"].strip()
        and isinstance(ev_st.get("dataset"), str)
        and isinstance(ev_st.get("split_digests"), Mapping)
        and isinstance(ev_st.get("test_ids"), list)
        and all(isinstance(x, str) for x in ev_st["test_ids"])
        and isinstance(ev_st.get("harness_name"), str)
        and ev_st["harness_name"].strip()
        and isinstance(ev_st.get("guard"), bool)
        and isinstance(ev_st.get("base_model"), str)
        and ev_st["base_model"].strip()
        and isinstance(ev_st.get("arm_specs"), Mapping)
        and ev_st["arm_specs"]
        and isinstance(ev_st.get("target_fingerprint"), Mapping)
        and ev_st["target_fingerprint"]
    ):
        return None
    arm_specs: dict[str, dict[str, str | None]] = {}
    for arm_name, spec in ev_st["arm_specs"].items():
        if (
            not isinstance(spec, Mapping)
            or "model_or_adapter" not in spec
            or "harness_patch_dir" not in spec
        ):
            return None
        arm_specs[str(arm_name)] = {
            "model_or_adapter": str(spec["model_or_adapter"])
            if spec["model_or_adapter"] is not None
            else None,
            "harness_patch_dir": str(spec["harness_patch_dir"])
            if spec["harness_patch_dir"] is not None
            else None,
        }
    if any(arm not in arm_specs for arm in rollouts):
        return None
    return {
        "producer_step_id": ev_st["producer_step_id"].strip(),
        "dataset": ev_st["dataset"],
        "harness_name": ev_st["harness_name"].strip(),
        "split_digests": {str(k): str(v) for k, v in ev_st["split_digests"].items()},
        "test_ids": list(ev_st["test_ids"]),
        "guard": bool(ev_st["guard"]),
        "guard_plugins": [str(x) for x in (ev_st.get("guard_plugins") or ())],
        "base_model": ev_st["base_model"].strip(),
        "k": int(ev_st["k"]),
        "effort": ev_st.get("effort"),
        "adapter_path": str(ev_st["adapter_path"])
        if ev_st.get("adapter_path") is not None
        else None,
        "harness_patch_dir": str(ev_st["harness_patch_dir"])
        if ev_st.get("harness_patch_dir") is not None
        else None,
        "arm_specs": arm_specs,
        "target_fingerprint": dict(ev_st["target_fingerprint"]),
    }


def _load_coopt_state(art_p: Path | None, rs: Mapping[str, Any]) -> dict[str, Any] | None:
    if art_p is None or not art_p.is_file():
        return None
    from actuator.harness.coopt import (
        CooptArmMetrics,
        CooptInteractionAttribution,
        CooptPhaseRecord,
        CooptReport,
    )

    try:
        doc = _read_json_mapping(art_p)
        if doc is None:
            return None
        ev_st = rs.get("coopt_eval_state")
        if (
            not isinstance(doc.get("arms"), Mapping)
            or not isinstance(doc.get("attribution"), Mapping)
            or not isinstance(ev_st, Mapping)
            or not isinstance(ev_st.get("rollouts"), Mapping)
            or ev_st.get("k") is None
            or isinstance(ev_st.get("k"), bool)
        ):
            return None
        sa_map = rs.get("step_artifacts") if isinstance(rs.get("step_artifacts"), Mapping) else {}
        ad_path = Path(str(doc["adapter_path"])) if doc.get("adapter_path") else None
        if ad_path is not None and (
            not ad_path.is_dir()
            or not sa_map.get("adapter")
            or Path(str(sa_map["adapter"])).resolve() != ad_path.resolve()
        ):
            return None
        patch = (
            _load_harness_patch(doc.get("harness_patch"))
            if doc.get("harness_patch") is not None
            else None
        )
        if doc.get("harness_patch") is not None and patch is None:
            return None
        arms = {
            str(n): CooptArmMetrics(
                arm_name=str(a["arm_name"]),
                model_or_adapter=str(a["model_or_adapter"]),
                harness_patch_dir=Path(str(a["harness_patch_dir"]))
                if a.get("harness_patch_dir")
                else None,
                mean_avg_at_k=float(a["mean_avg_at_k"]),
                per_task_scores={
                    str(k): float(v) for k, v in (a.get("per_task_scores") or {}).items()
                },
                extra=dict(a.get("extra") or {}),
            )
            for n, a in doc["arms"].items()
        }
        phases = tuple(
            CooptPhaseRecord(
                cycle=int(p["cycle"]),
                kind=p["kind"],
                train_signal=p.get("train_signal"),
                promoted=bool(p["promoted"]),
                artifact_path=Path(str(p["artifact_path"])) if p.get("artifact_path") else None,
                rollouts_used=int(p.get("rollouts_used", 0)),
                reason=str(p.get("reason") or ""),
            )
            for p in (doc.get("phases") or ())
        )
        at = doc["attribution"]
        attr = CooptInteractionAttribution(
            baseline_score=float(at["baseline_score"]),
            harness_refined_score=float(at["harness_refined_score"]),
            weight_trained_score=float(at["weight_trained_score"]),
            co_optimized_score=float(at["co_optimized_score"]),
            base_harness_trained_adapter_score=at.get("base_harness_trained_adapter_score"),
            matched_budget_weights_score=at.get("matched_budget_weights_score"),
            harness_path_delta=float(at["harness_path_delta"]),
            weight_path_delta=float(at["weight_path_delta"]),
            coopt_over_weight_trained_delta=float(at["coopt_over_weight_trained_delta"]),
            total_coopt_delta=float(at["total_coopt_delta"]),
            interaction_term=at.get("interaction_term"),
            synergy_over_best_single_lever=at.get("synergy_over_best_single_lever"),
            harness_changed=at.get("harness_changed"),
            model_changed=at.get("model_changed"),
            excluded_task_ids=tuple(str(x) for x in (at.get("excluded_task_ids") or ())),
        )
        report = CooptReport(
            schedule=str(doc["schedule"]),
            cycles_completed=int(doc["cycles_completed"]),
            stopped_reason=str(doc["stopped_reason"]),
            arms=arms,
            phases=phases,
            attribution=attr,
            paired_vs_baseline=dict(doc.get("paired_vs_baseline") or {}),
            coopt_beats_baseline=bool(doc["coopt_beats_baseline"]),
            coopt_regressed_vs_baseline=bool(doc["coopt_regressed_vs_baseline"]),
            adapter_path=ad_path,
            harness_patch=patch,
            test_reads=int(doc.get("test_reads", 1)),
            split_digests=dict(doc.get("split_digests") or {}),
            harness_changed=bool(doc.get("harness_changed", False)),
            model_changed=bool(doc.get("model_changed", False)),
            excluded_task_ids=tuple(str(x) for x in (doc.get("excluded_task_ids") or ())),
            matched_budget=dict(doc["matched_budget"])
            if isinstance(doc.get("matched_budget"), Mapping)
            else None,
            blocks_summary=dict(doc.get("blocks_summary") or {}),
            token_accounting=dict(doc["token_accounting"])
            if isinstance(doc.get("token_accounting"), Mapping)
            else None,
        )
        rollouts = _parse_coopt_rollouts(ev_st["rollouts"])
        if rollouts is None:
            return None
        meta = _parse_coopt_eval_meta(ev_st, rollouts)
        if meta is None:
            return None
        return {
            "coopt_report": report,
            "coopt_test_rollouts": rollouts,
            "coopt_test_k": int(ev_st["k"]),
            "coopt_test_effort": ev_st.get("effort"),
            "coopt_eval_meta": meta,
            **({"harness_patch": patch} if patch is not None else {}),
        }
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _load_typed_step_state(
    step: StepSpec, res: StepExecutionResult, rs: Mapping[str, Any]
) -> dict[str, Any] | None:
    if step.kind == "verifier_hygiene":
        return (
            {"hygiene_report": rep}
            if (rep := _load_hygiene_report(res.artifact_path)) is not None
            else None
        )
    if step.kind == "qualify":
        qdoc = _read_json_mapping(res.artifact_path)
        if qdoc is None:
            return None
        from actuator.harness.contracts import QualifiedTaskSplit

        try:
            return {"qualified_split": QualifiedTaskSplit.from_dict(dict(qdoc))}
        except (ValueError, KeyError, TypeError):
            return None
    if step.kind == "harness_refine" or (
        step.kind == "skillopt_sleep"
        and (rs.get("harness_patch_meta") is not None or res.artifact_kind == "harness_patch")
    ):
        return (
            {"harness_patch": p}
            if (p := _load_harness_patch(rs.get("harness_patch_meta"))) is not None
            else None
        )
    if step.kind == "coopt":
        return _load_coopt_state(res.artifact_path, rs)
    if step.kind == "eval_harness":
        hv = (
            rs.get("harness_verdict_meta")
            if isinstance(rs.get("harness_verdict_meta"), Mapping)
            else _read_json_mapping(res.artifact_path)
        )
        if not isinstance(hv, Mapping) or "primary_metric" not in hv:
            return None
        from actuator.harness.contracts import HarnessVerdictReport

        try:
            return {
                "verdict": HarnessVerdictReport(
                    primary_metric="avg@k",
                    k_attempts=int(hv["k_attempts"]),
                    n_test=int(hv["n_test"]),
                    unique_task_ids=int(hv["unique_task_ids"]),
                    infra_errors=int(hv["infra_errors"]),
                    base_avg_at_k=float(hv["base_avg_at_k"]),
                    candidate_avg_at_k=float(hv["candidate_avg_at_k"]),
                    delta_avg_at_k=float(hv["delta_avg_at_k"]),
                    ci_95_low=float(hv["ci_95_low"]),
                    ci_95_high=float(hv["ci_95_high"]),
                    p_value=None if hv.get("p_value") is None else float(hv["p_value"]),
                    verdict=hv["verdict"],
                    descriptive_metrics=dict(hv.get("descriptive_metrics") or {}),
                    efficiency=dict(hv.get("efficiency") or {}),
                    effort_frontier=dict(hv["effort_frontier"])
                    if isinstance(hv.get("effort_frontier"), Mapping)
                    else None,
                    sanity=dict(hv.get("sanity") or {}),
                    split_digests=dict(hv.get("split_digests") or {}),
                    test_reads=int(hv.get("test_reads", 1)),
                    trained_reasoning=dict(
                        hv.get("trained_reasoning") or {"effort": None, "thinking": None}
                    ),
                    evaluated_reasoning=dict(
                        hv.get("evaluated_reasoning") or {"effort": None, "thinking": None}
                    ),
                    reasoning_warning=hv.get("reasoning_warning"),
                )
            }
        except (KeyError, TypeError, ValueError):
            return None
    return {}


def _eval_measurement_resume_fields(
    step_dir: Path,
    *,
    latest_mf: Mapping[str, Any] | None,
    metrics: Mapping[str, Any] | None,
    promo: Mapping[str, Any] | None,
) -> dict[str, Any]:
    merged: dict[str, str] = {}
    p_meta = promo.get("metadata") if isinstance(promo, Mapping) else None
    for src in (
        latest_mf,
        metrics.get("measurement_files") if isinstance(metrics, Mapping) else None,
        p_meta.get("measurement_files") if isinstance(p_meta, Mapping) else None,
    ):
        if isinstance(src, Mapping):
            merged.update(
                {str(k): str(v) for k, v in src.items() if v is not None and str(v).strip()}
            )
    if not merged:
        return {}
    return {
        "eval_measurement_files": merged,
        "eval_measurement_digests": {
            k: d
            for k, p in merged.items()
            if (d := _compute_artifact_digest(p, step_dir)) is not None
        },
    }


def _verify_eval_measurements(
    doc: Mapping[str, Any], rs: Mapping[str, Any], step_dir: Path
) -> bool:
    mf_digests = (
        rs.get("eval_measurement_digests")
        if isinstance(rs.get("eval_measurement_digests"), Mapping)
        else {}
    )
    promo = rs.get("promoted_eval_outcome")
    p_meta = promo.get("metadata") if isinstance(promo, Mapping) else None
    for src in (
        rs.get("eval_measurement_files"),
        doc.get("metrics", {}).get("measurement_files")
        if isinstance(doc.get("metrics"), Mapping)
        else None,
        p_meta.get("measurement_files") if isinstance(p_meta, Mapping) else None,
    ):
        if not isinstance(src, Mapping):
            continue
        for mk, mp_raw in src.items():
            if not mp_raw or not str(mp_raw).strip():
                return False
            mp = Path(str(mp_raw))
            if not (mp.is_file() or (not mp.is_absolute() and (step_dir / mp).is_file())):
                return False
            exp = mf_digests.get(str(mk))
            if (not exp) or (_compute_artifact_digest(str(mp_raw), step_dir) != exp):
                return False
    return True


def _verify_completed_step(
    step: StepSpec,
    idx: int,
    resume_root: Path,
    *,
    export_anyway: bool,
    pipeline: PipelineRecipe | None = None,
    state: Any = None,
) -> tuple[StepExecutionResult, dict[str, Any], Path, dict[str, Any]] | None:
    from actuator.actuators.quantize import is_hub_repo_id

    _ = (idx, export_anyway)
    sr = resume_root / "steps" / step.id / "step_result.json"
    if not sr.is_file() or not sr.with_name(sr.name + ".sha256").is_file() or digest_problems(sr):
        return None
    doc = _read_json_mapping(sr)
    if (
        (doc is None)
        or (doc.get("status") != "ok")
        or (doc.get("step_id") != step.id)
        or (doc.get("kind") != step.kind)
    ):
        return None
    raw_rs = doc.get("resume_state")
    if not isinstance(raw_rs, Mapping):
        return None
    rs = dict(raw_rs)
    if (
        rs.get("step_config_sha256") != _step_config_digest(step, pipeline, state=state)
        or not isinstance(rs.get("acl_scope"), str)
        or not rs["acl_scope"].strip()
    ):
        return None
    try:
        rs["acl_scope"] = validate_acl_scope(rs["acl_scope"])
    except ValueError:
        return None
    art_raw = doc.get("artifact_path")
    art_p = Path(str(art_raw)) if art_raw else None
    if (
        art_raw
        and not is_hub_repo_id(str(art_raw))
        and (
            art_p is None
            or not art_p.exists()
            or not rs.get("artifact_digest")
            or _compute_artifact_digest(str(art_raw), sr.parent) != rs["artifact_digest"]
        )
    ):
        return None
    sa_map = rs.get("step_artifacts") if isinstance(rs.get("step_artifacts"), Mapping) else {}
    sd_map = (
        rs.get("step_artifact_digests")
        if isinstance(rs.get("step_artifact_digests"), Mapping)
        else {}
    )
    for ak, ap_raw in sa_map.items():
        if (
            ap_raw
            and not is_hub_repo_id(str(ap_raw))
            and (
                not Path(str(ap_raw)).exists()
                or not sd_map.get(ak)
                or _compute_artifact_digest(str(ap_raw), sr.parent) != sd_map[ak]
            )
        ):
            return None
    if not _verify_eval_measurements(doc, rs, sr.parent):
        return None
    rec_raw = doc.get("receipt_path")
    res = StepExecutionResult(
        step_id=step.id,
        kind=step.kind,
        status="ok",
        artifact_kind=doc.get("artifact_kind"),
        artifact_path=art_p,
        receipt_path=Path(str(rec_raw)) if rec_raw else None,
        metrics=dict(doc.get("metrics") or {}),
        elapsed_s=float(doc.get("elapsed_s") or 0.0),
    )
    typed = _load_typed_step_state(step, res, rs)
    if typed is None:
        return None
    return res, rs, sr.parent, typed


def _apply_typed_step_state(state: Any, step: StepSpec, typed: Mapping[str, Any]) -> None:
    hyg = typed.get("hygiene_report")
    if hyg is not None:
        state.hygiene_report = state.objects[(step.id, "quarantine_report")] = hyg
    split = typed.get("qualified_split")
    if split is not None:
        state.split_obj = state.objects[(step.id, "qualified_split")] = split
        state.split_digests = dict(split.split_digests)
        state.test_reads = max(state.test_reads, int(split.test_reads))
    patch = typed.get("harness_patch")
    if patch is not None:
        state.objects[(step.id, "harness_patch")] = patch
        if patch.promoted or step.kind != "skillopt_sleep":
            state.latest_harness_patch = patch
    coopt = typed.get("coopt_report")
    if coopt is not None:
        state.latest_coopt_report = coopt
        if isinstance(getattr(state, "coopt_reports_by_step", None), dict):
            state.coopt_reports_by_step[step.id] = coopt
        state.coopt_test_rollouts = typed.get("coopt_test_rollouts")
        if state.coopt_test_rollouts is not None and isinstance(
            getattr(state, "coopt_test_rollouts_by_step", None), dict
        ):
            state.coopt_test_rollouts_by_step[step.id] = state.coopt_test_rollouts
        state.coopt_test_k = typed.get("coopt_test_k")
        state.coopt_test_effort = typed.get("coopt_test_effort")
        state.coopt_eval_meta = typed.get("coopt_eval_meta")
        if isinstance(state.coopt_eval_meta, Mapping) and isinstance(
            getattr(state, "coopt_eval_metas", None), dict
        ):
            state.coopt_eval_metas[step.id] = dict(state.coopt_eval_meta)
        state.test_reads = max(state.test_reads, int(coopt.test_reads))
    verdict = typed.get("verdict")
    if verdict is not None:
        state.latest_verdict = state.objects[(step.id, "verdict")] = verdict

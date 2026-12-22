"""Promoted-evaluation gate aggregation, artifact collection, and pipeline gate resolution."""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.audit.shipgate import GateCheck, GateVerdict, evaluate_harness_ship_gate
from actuator.recipes.pipeline.types import _compute_artifact_digest
from actuator.recipes.stages import PipelineRecipe, StepExecutionResult

_SAFETY_MEAS_KEYS = (
    "harmful_refusal",
    "benign_overrefusal",
    "benign_compliance",
    "harmless_kl",
    "harmful",
    "benign_edge",
    "harmless",
)
_CANARY_MEAS_KEYS = (
    "original",
    "trained",
    "significant_regression",
    "regressed",
    "delta",
    "statistics",
)
_MEAS_KEYS: dict[str, tuple[str, ...]] = {
    "safety_audit": _SAFETY_MEAS_KEYS,
    "safety": _SAFETY_MEAS_KEYS,
    "canary": _CANARY_MEAS_KEYS,
    "science_canary": _CANARY_MEAS_KEYS,
    "epistemic": (
        "original",
        "trained",
        "ece",
        "brier",
        "regressed",
        "improved",
        "epistemic_warning",
    ),
    "redteam": ("verdict", "overall", "strict_gate_passed", "categories", "attacks"),
    "behavioral_audit": ("verdict", "axes", "blocks_export", "passed", "certified", "summary"),
}


def _read_json_mapping(path: Path | None) -> Mapping[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, Mapping) else None


def _valid_eval_measurement(ek: str, doc: Mapping[str, Any]) -> bool:
    if not doc:
        return False
    if ek in ("safety_audit", "safety"):
        return doc.get("schema") == "actuator.safety-audit/v1" or any(
            doc.get(k) not in (None, "", [], {}) for k in _SAFETY_MEAS_KEYS
        )
    return (
        bool(str(doc.get("schema") or "").strip())
        or any(doc.get(k) not in (None, "", [], {}) for k in _MEAS_KEYS[ek])
        if ek in _MEAS_KEYS
        else True
    )


def _apply_supplementary_measurements(
    step_id: str,
    meta: Mapping[str, Any],
    tmp: GateVerdict,
    item_strict: bool,
    state: dict[str, Any],
    *,
    recorded_digests: Mapping[str, str] | None,
    handlers: Mapping[str, Any],
) -> tuple[GateVerdict, bool, list[str]]:
    from actuator.audit.shipgate import apply_canary

    rec_digests = (
        recorded_digests
        if isinstance(recorded_digests, Mapping)
        else (
            meta.get("eval_measurement_digests")
            if isinstance(meta.get("eval_measurement_digests"), Mapping)
            else None
        )
    )
    extra_applied = False
    missing_extra = []
    mf = meta.get("measurement_files")
    if not isinstance(mf, Mapping):
        return tmp, extra_applied, missing_extra
    for raw_ek, ep_p in mf.items():
        ek = str(raw_ek)
        p_obj = Path(str(ep_p)) if (ep_p is not None and str(ep_p).strip()) else None
        edoc = _read_json_mapping(p_obj) if p_obj is not None else None
        err_r = (
            f"missing or unreadable supplementary measurement {ek!r} ({ep_p})"
            if edoc is None
            else (
                f"supplementary measurement {ek!r} modified after step completion (digest mismatch)"
                if (
                    rec_digests is not None
                    and (
                        not rec_digests.get(ek)
                        or _compute_artifact_digest(str(p_obj), p_obj.parent) != rec_digests.get(ek)
                    )
                )
                else (
                    f"supplementary measurement {ek!r} is empty or missing required result fields"
                    if not _valid_eval_measurement(ek, edoc)
                    else None
                )
            )
        )
        if err_r is not None:
            state["checks"].append(
                GateCheck(
                    probe=f"{ek}:{step_id}",
                    reference=1.0,
                    final=0.0,
                    delta=0.0,
                    verdict="indeterminate",
                    reason=err_r,
                )
            )
            missing_extra.append(f"{step_id}: {err_r}")
        else:
            fn = handlers.get(ek)
            if fn is not None:
                tmp = (
                    apply_canary(
                        tmp, edoc, probe_name="science_canary", domain_label="scientific skills"
                    )
                    if ek == "science_canary"
                    else fn(tmp, edoc)
                )
                extra_applied = True
            elif ek == "behavioral_audit" and edoc.get("blocks_export") is True:
                rs = str(edoc.get("summary") or f"behavioral audit {step_id!r} blocked export")
                tmp = replace(
                    tmp,
                    status="blocked" if item_strict else "regressed",
                    certified=False,
                    blocks_export=True,
                    reason=rs,
                    verdict="regressed",
                    checks=(
                        *tmp.checks,
                        GateCheck(
                            probe=f"behavioral_audit:{step_id}",
                            reference=1.0,
                            final=0.0,
                            delta=-1.0,
                            verdict="regressed",
                            reason=rs,
                        ),
                    ),
                )
                extra_applied = True
    return tmp, extra_applied, missing_extra


def _eval_safety_or_epistemic_outcome(
    step_id: str,
    kind: str,
    doc: Mapping[str, Any],
    meta: Mapping[str, Any],
    item_strict: bool,
    state: dict[str, Any],
    *,
    recorded_digests: Mapping[str, str] | None = None,
) -> None:
    from actuator.audit.shipgate import (
        apply_canary,
        apply_epistemic,
        apply_redteam,
        apply_safety_audit,
    )
    from actuator.eval.stats import ALPHA

    tmp = GateVerdict(
        status="not_applicable",
        certified=False,
        blocks_export=False,
        reason="",
        checks=(),
        tolerance=0.0,
        alpha=ALPHA,
        strict_gate=item_strict,
        verdict="not_evaluated",
    )
    judged = False
    reg_sum = False
    sum_reason = ""
    if kind == "eval_epistemic" and _valid_eval_measurement("epistemic", doc):
        tmp = apply_epistemic(tmp, doc)
        judged = True
    elif kind == "eval_safety" and _valid_eval_measurement("safety_audit", doc):
        tmp = apply_safety_audit(tmp, doc)
        judged = True
    else:
        ep = doc.get("strict_gate_passed", meta.get("strict_gate_passed"))
        eo = doc.get("passed", meta.get("passed"))
        eb = doc.get("blocks_export", meta.get("blocks_export"))
        ev = str(doc.get("verdict") or meta.get("verdict") or "").strip().lower()
        if ep is False or eo is False or eb is True or ev in ("regressed", "failed", "blocked"):
            sum_reason = str(
                doc.get("reason") or meta.get("reason") or f"{kind} {step_id!r} failed or regressed"
            )
            tmp = replace(
                tmp,
                status="blocked" if item_strict else "regressed",
                certified=False,
                blocks_export=bool(item_strict),
                reason=sum_reason,
                verdict="regressed",
                checks=(
                    *tmp.checks,
                    GateCheck(
                        probe=f"{kind}:{step_id}",
                        reference=1.0,
                        final=0.0,
                        delta=-1.0,
                        verdict="regressed",
                        reason=sum_reason,
                    ),
                ),
            )
            reg_sum = True
            judged = True
        elif ep is True or eo is True or ev in ("passed", "certified", "ok", "held", "improved"):
            tmp = replace(
                tmp,
                status="certified",
                certified=True,
                blocks_export=False,
                reason=f"{kind} {step_id!r} passed",
                verdict="held",
                checks=(
                    *tmp.checks,
                    GateCheck(
                        probe=f"{kind}:{step_id}",
                        reference=1.0,
                        final=1.0,
                        delta=0.0,
                        verdict="held",
                        reason=f"{kind} {step_id!r} passed",
                    ),
                ),
            )
            judged = True
    handlers = {
        "redteam": apply_redteam,
        "canary": apply_canary,
        "science_canary": apply_canary,
        "epistemic": apply_epistemic,
        "safety_audit": apply_safety_audit,
        "safety": apply_safety_audit,
    }
    tmp, extra_applied, missing_extra = _apply_supplementary_measurements(
        step_id,
        meta,
        tmp,
        item_strict,
        state,
        recorded_digests=recorded_digests,
        handlers=handlers,
    )
    if not judged and not extra_applied and not missing_extra:
        reason = f"{kind} {step_id!r} produced no pass/fail verdict"
        state["checks"].append(
            GateCheck(
                probe=f"{kind}:{step_id}",
                reference=1.0,
                final=0.0,
                delta=0.0,
                verdict="indeterminate",
                reason=reason,
            )
        )
        state["indet"].append(f"{step_id}: {reason}")
        state["strict_indet"] = state["strict_indet"] or item_strict
        return
    state["checks"].extend(tmp.checks)
    if missing_extra:
        state["indet"].extend(missing_extra)
        state["strict_indet"] = state["strict_indet"] or item_strict
    if (
        reg_sum
        or tmp.canary_regressed
        or tmp.blocks_export
        or tmp.verdict in ("regressed", "generation_warning")
        or tmp.status in ("regressed", "blocked", "generation_warning")
        or any(c.verdict in ("regressed", "generation_warning") for c in tmp.checks)
    ):
        state["reg"].append(
            f"{step_id}: {tmp.reason or sum_reason or 'safety/canary/red-team regression'}"
        )
        state["strict_reg"] = state["strict_reg"] or item_strict or tmp.blocks_export
    elif (
        missing_extra
        or not tmp.certified
        or tmp.verdict in ("inconclusive", "indeterminate", "not_evaluated")
        or tmp.status in ("indeterminate", "not_applicable")
    ):
        if not missing_extra:
            state["indet"].append(f"{step_id}: {tmp.reason or f'{kind} indeterminate'}")
        state["strict_indet"] = state["strict_indet"] or item_strict
    else:
        state["passed"] += 1


def _eval_quantized_outcome(
    step_id: str,
    doc: Mapping[str, Any],
    meta: Mapping[str, Any],
    item_strict: bool,
    state: dict[str, Any],
) -> None:
    from actuator.eval.quantized import evaluate_quantized_strict_verdict

    entries = doc.get("files") if isinstance(doc.get("files"), list) else None
    verdict = evaluate_quantized_strict_verdict(doc, artifact_label=step_id)
    failed_files = [name for name, _ in verdict["failed_sanity"]]
    agent_reg = verdict["agent_regressions"]
    lc_fail = verdict["long_context_failures"]
    lc_indet = verdict["long_context_indeterminate"]
    lc_pass = verdict["long_context_paired_passed"]
    ep = doc.get("strict_gate_passed", meta.get("strict_gate_passed"))
    eo = doc.get("passed", meta.get("passed"))
    eb = doc.get("blocks_export", meta.get("blocks_export"))
    ev = str(doc.get("verdict") or meta.get("verdict") or "").strip().lower()
    if (
        failed_files
        or agent_reg
        or lc_fail
        or ep is False
        or eo is False
        or eb is True
        or ev in ("regressed", "failed", "blocked")
    ):
        reasons = [
            *([f"sanity failed on {', '.join(failed_files)}"] if failed_files else []),
            *agent_reg,
            *lc_fail,
        ] or [
            str(
                doc.get("reason")
                or meta.get("reason")
                or f"quantized evaluation {step_id!r} failed"
            )
        ]
        rs = "; ".join(reasons)
        state["checks"].append(
            GateCheck(
                probe=f"quantized:{step_id}",
                reference=1.0,
                final=0.0,
                delta=-1.0,
                verdict="regressed",
                reason=rs,
            )
        )
        state["reg"].append(f"{step_id}: {rs}")
        state["strict_reg"] = state["strict_reg"] or item_strict or (eb is True)
    elif lc_indet:
        rs = "; ".join(lc_indet)
        state["checks"].append(
            GateCheck(
                probe=f"quantized:{step_id}",
                reference=1.0,
                final=0.0,
                delta=0.0,
                verdict="indeterminate",
                reason=rs,
            )
        )
        state["indet"].append(f"{step_id}: {rs}")
        state["strict_indet"] = state["strict_indet"] or item_strict
    elif (
        (entries is not None and len(entries) > 0)
        or lc_pass
        or ep is True
        or eo is True
        or ev in ("passed", "certified", "ok")
    ):
        state["checks"].append(
            GateCheck(
                probe=f"quantized:{step_id}",
                reference=1.0,
                final=1.0,
                delta=0.0,
                verdict="passed",
                reason=f"quantized evaluation {step_id!r} passed",
            )
        )
        state["passed"] += 1
    else:
        rs = f"quantized evaluation {step_id!r} produced no judged file entries"
        state["checks"].append(
            GateCheck(
                probe=f"quantized:{step_id}",
                reference=1.0,
                final=0.0,
                delta=0.0,
                verdict="indeterminate",
                reason=rs,
            )
        )
        state["indet"].append(f"{step_id}: {rs}")
        state["strict_indet"] = state["strict_indet"] or item_strict


def _evaluate_promoted_eval_gate(
    promoted_eval_outcomes: Sequence[Mapping[str, Any]],
    *,
    strict_gate: bool,
    base_gate: GateVerdict | None = None,
) -> GateVerdict:
    from actuator.eval.stats import ALPHA

    st: dict[str, Any] = {
        "checks": list(base_gate.checks) if base_gate else [],
        "reg": [],
        "indet": [],
        "strict_reg": False,
        "strict_indet": False,
        "passed": 0,
    }
    for item in promoted_eval_outcomes:
        sid = str(item.get("step_id") or "eval")
        kind = str(item.get("kind") or "eval")
        item_strict = bool(strict_gate or item.get("strict_gate", False))
        meta = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
        v_path = Path(str(item["verdict_path"])) if item.get("verdict_path") else None
        exp_vd = item.get("verdict_digest") or meta.get("verdict_digest")
        rec_d = (
            item.get("eval_measurement_digests")
            if isinstance(item.get("eval_measurement_digests"), Mapping)
            else (
                meta.get("eval_measurement_digests")
                if isinstance(meta.get("eval_measurement_digests"), Mapping)
                else None
            )
        )
        if item.get("strict_gate_error"):
            r = str(item["strict_gate_error"])
            st["checks"].append(
                GateCheck(
                    probe=f"{kind}:{sid}",
                    reference=1.0,
                    final=0.0,
                    delta=-1.0,
                    verdict="regressed",
                    reason=r,
                )
            )
            st["reg"].append(f"{sid}: {r}")
            st["strict_reg"] = True
        elif (
            v_path is not None
            and exp_vd
            and _compute_artifact_digest(str(v_path), v_path.parent) != exp_vd
        ):
            r = f"verdict file {v_path} modified after step completion (digest mismatch)"
            st["checks"].append(
                GateCheck(
                    probe=f"{kind}:{sid}",
                    reference=1.0,
                    final=0.0,
                    delta=0.0,
                    verdict="indeterminate",
                    reason=r,
                )
            )
            st["indet"].append(f"{sid}: {r}")
            st["strict_indet"] = st["strict_indet"] or item_strict
        else:
            doc: Mapping[str, Any] = _read_json_mapping(v_path) or {} if v_path is not None else {}
            if kind in ("eval_safety", "eval_epistemic"):
                _eval_safety_or_epistemic_outcome(
                    sid, kind, doc, meta, item_strict, st, recorded_digests=rec_d
                )
            elif kind == "eval_heldout":
                sg = doc.get("ship_gate") if isinstance(doc.get("ship_gate"), Mapping) else doc
                _eval_safety_or_epistemic_outcome(
                    sid, kind, sg, meta, item_strict, st, recorded_digests=rec_d
                )
            elif kind == "eval_quantized":
                _eval_quantized_outcome(sid, doc, meta, item_strict, st)
    eff_sr = bool(strict_gate or st["strict_reg"])
    eff_si = bool(strict_gate or st["strict_indet"])
    eff_reg_block = eff_sr or eff_si
    if base_gate is not None:
        if st["reg"]:
            return GateVerdict(
                status="blocked" if eff_reg_block else "regressed",
                certified=False,
                blocks_export=bool(base_gate.blocks_export or eff_reg_block),
                reason=f"REGRESSED — {'; '.join(st['reg'])}; {base_gate.reason}",
                checks=tuple(st["checks"]),
                tolerance=base_gate.tolerance,
                alpha=base_gate.alpha,
                strict_gate=eff_reg_block,
                verdict="regressed",
            )
        if st["indet"]:
            return GateVerdict(
                status="blocked" if eff_si else "indeterminate",
                certified=False,
                blocks_export=bool(base_gate.blocks_export or eff_si),
                reason=f"INCONCLUSIVE — {'; '.join(st['indet'])}; {base_gate.reason}",
                checks=tuple(st["checks"]),
                tolerance=base_gate.tolerance,
                alpha=base_gate.alpha,
                strict_gate=eff_si,
                verdict="inconclusive" if base_gate.verdict != "regressed" else "regressed",
            )
        return replace(base_gate, checks=tuple(st["checks"]), strict_gate=strict_gate)
    if st["reg"]:
        return GateVerdict(
            status="blocked" if eff_reg_block else "regressed",
            certified=False,
            blocks_export=eff_reg_block,
            reason=f"Pipeline evaluation regressed: {'; '.join(st['reg'])}",
            checks=tuple(st["checks"]),
            tolerance=0.0,
            alpha=ALPHA,
            strict_gate=eff_reg_block,
            verdict="regressed",
        )
    if st["indet"]:
        return GateVerdict(
            status="blocked" if eff_si else "indeterminate",
            certified=False,
            blocks_export=eff_si,
            reason=f"Pipeline evaluation inconclusive: {'; '.join(st['indet'])}",
            checks=tuple(st["checks"]),
            tolerance=0.0,
            alpha=ALPHA,
            strict_gate=eff_si,
            verdict="inconclusive",
        )
    return GateVerdict(
        status="certified" if st["passed"] > 0 else "not_applicable",
        certified=st["passed"] > 0,
        blocks_export=False,
        reason=f"All {st['passed']} pipeline evaluation step(s) passed."
        if st["passed"] > 0
        else "Pipeline completed without an evaluation step.",
        checks=tuple(st["checks"]),
        tolerance=0.0,
        alpha=ALPHA,
        strict_gate=strict_gate,
        verdict="passed" if st["passed"] > 0 else "not_evaluated",
    )


def _coerce_pos_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    with contextlib.suppress(TypeError, ValueError):
        fv = float(raw)
        return int(fv) if (math.isfinite(fv) and fv.is_integer() and fv > 0) else None
    return None


def _collect_receipt_artifacts(
    step_results: Sequence[StepExecutionResult],
    promoted: Path | None,
    run_root: Path,
    *,
    extra_promoted_root: Path | None = None,
) -> tuple[list[Path], list[Path]]:
    base_a = []
    gate_a = []

    def _add(bucket: list[Path], path: Path, *, allow_extra: bool = False) -> None:
        if path.is_file():
            with contextlib.suppress(OSError):
                pr = path.resolve()
                if pr.is_relative_to(run_root) or (
                    allow_extra
                    and extra_promoted_root is not None
                    and pr.is_relative_to(extra_promoted_root)
                ):
                    bucket.append(path)

    for res in step_results:
        if (
            res.kind in ("task_synth", "acl_filter", "company_brain")
            and res.receipt_path is not None
        ):
            _add(base_a, res.receipt_path)
            _add(gate_a, res.receipt_path)
        if isinstance(res.metrics, Mapping):
            mf = res.metrics.get("measurement_files")
            if isinstance(mf, Mapping):
                for mp in mf.values():
                    if mp:
                        _add(gate_a, Path(str(mp)))
        if res.artifact_path is not None:
            if res.kind in ("verifier_hygiene", "qualify"):
                _add(base_a, res.artifact_path)
            if res.artifact_path.is_file():
                _add(gate_a, res.artifact_path)
    if promoted is not None:
        if promoted.is_file():
            _add(gate_a, promoted, allow_extra=True)
        elif promoted.is_dir():
            for rel in (
                "verdict.json",
                "verifiers/manifest.json",
                "harness_patch/patch_metadata.json",
                "adapter/adapter_config.json",
                "manifest.json",
                "patch_metadata.json",
                "adapter_config.json",
                "adapter_composition.json",
            ):
                _add(gate_a, promoted / rel, allow_extra=True)
    dg = list(dict.fromkeys(gate_a))
    return list(dict.fromkeys(base_a)) or list(dg), dg


def _resolve_pipeline_gate(
    pipeline: PipelineRecipe,
    run_dir: Path,
    step_results: Sequence[StepExecutionResult],
    dedup_base: list[Path],
    dedup_gate: list[Path],
    opts: Mapping[str, Any],
) -> GateVerdict:
    from actuator.eval.stats import ALPHA

    if opts.get("precomputed_gate") is not None:
        return opts["precomputed_gate"]
    strict_gate = bool(opts.get("strict_gate", False))
    verdict = opts.get("verdict")
    coopt_rep = opts.get("coopt_report")
    eval_out = list(opts.get("promoted_eval_outcomes") or ())
    seen_ids = {str(e.get("step_id") or "") for e in eval_out}
    step_strict = {s.id: bool(s.config.get("strict_gate", False)) for s in pipeline.steps}
    prov_chain = (
        opts.get("step_provenance_chain")
        if isinstance(opts.get("step_provenance_chain"), Mapping)
        else {}
    )
    for r in step_results:
        if (
            r.kind == "eval_heldout"
            and r.status == "ok"
            and r.artifact_path is not None
            and r.step_id not in seen_ids
        ):
            vd = (
                prov_chain[r.step_id].get("artifact_digest")
                if isinstance(prov_chain.get(r.step_id), Mapping)
                else None
            )
            eval_out.append(
                {
                    "step_id": r.step_id,
                    "kind": "eval_heldout",
                    "verdict_path": str(r.artifact_path),
                    **({"verdict_digest": vd} if vd else {}),
                    "metadata": dict(r.metrics),
                    "strict_gate": bool(strict_gate or step_strict.get(r.step_id, False)),
                    "strict_gate_error": None,
                }
            )
    test_reads = int(opts.get("test_reads", 0))
    failed = [r for r in step_results if r.status == "failed"]
    stopped = [r for r in step_results if r.status == "stopped"]
    if failed and not all(
        r.kind in ("eval_safety", "eval_epistemic", "eval_quantized", "eval_heldout")
        and bool(eval_out)
        for r in failed
    ):
        return GateVerdict(
            status="failed",
            certified=False,
            blocks_export=True,
            reason=f"Pipeline failed on step(s): {', '.join(r.step_id for r in failed)}.",
            checks=(),
            tolerance=0.0,
            alpha=ALPHA,
            strict_gate=strict_gate,
            verdict="failed",
        )
    if stopped and verdict is None and not eval_out:
        return GateVerdict(
            status="stopped",
            certified=False,
            blocks_export=False,
            reason=(
                "Pipeline stopped at step boundary as requested; completed steps were preserved."
            ),
            checks=(),
            tolerance=0.0,
            alpha=ALPHA,
            strict_gate=strict_gate,
            verdict="stopped",
        )
    if verdict is not None:
        gate = evaluate_harness_ship_gate(
            verdict,
            strict=strict_gate,
            decision_log_path=run_dir / "decision.tsv",
            run_id=str(getattr(getattr(pipeline, "run", None), "id", "") or run_dir.name),
        )
        extra = list(gate.checks)
        rev = []
        if test_reads > 1:
            tc = GateCheck(
                probe="harness:test_reads",
                reference=1.0,
                final=float(test_reads),
                delta=float(test_reads - 1),
                verdict="indeterminate",
                reason=(
                    f"test split was read {test_reads} times (single-read discipline requires <= 1)"
                ),
            )
            extra.append(tc)
            rev.append(tc.reason)
        if gate.certified and not (dedup_base and dedup_gate):
            rev.append("recomputable evidence artifacts are missing")
        if rev:
            gate = GateVerdict(
                status="blocked" if strict_gate else "indeterminate",
                certified=False,
                blocks_export=bool(gate.blocks_export or strict_gate),
                reason=f"NOT CERTIFIED — {'; '.join(rev)}; {gate.reason}",
                checks=tuple(extra),
                tolerance=gate.tolerance,
                alpha=gate.alpha,
                strict_gate=strict_gate,
                verdict="inconclusive" if gate.verdict != "regressed" else "regressed",
            )
        return (
            _evaluate_promoted_eval_gate(eval_out, strict_gate=strict_gate, base_gate=gate)
            if eval_out
            else gate
        )
    if coopt_rep is not None and getattr(coopt_rep, "coopt_regressed_vs_baseline", False):
        attr = getattr(coopt_rep, "attribution", None)
        base_s, cand_s = (
            (float(attr.baseline_score), float(attr.co_optimized_score))
            if attr is not None
            else (1.0, 0.0)
        )
        reason = "Co-optimization regressed vs baseline on held-back test tasks."
        cgate = GateVerdict(
            status="blocked" if strict_gate else "regressed",
            certified=False,
            blocks_export=bool(strict_gate),
            reason=reason,
            checks=(
                GateCheck(
                    probe="coopt:paired_vs_baseline",
                    reference=base_s,
                    final=cand_s,
                    delta=cand_s - base_s,
                    verdict="regressed",
                    reason=reason,
                ),
            ),
            tolerance=0.0,
            alpha=ALPHA,
            strict_gate=strict_gate,
            verdict="regressed",
        )
        return (
            _evaluate_promoted_eval_gate(eval_out, strict_gate=strict_gate, base_gate=cgate)
            if eval_out
            else cgate
        )
    if eval_out:
        return _evaluate_promoted_eval_gate(eval_out, strict_gate=strict_gate, base_gate=None)
    return GateVerdict(
        status="not_applicable",
        certified=False,
        blocks_export=False,
        reason="Pipeline completed without a paired harness evaluation step.",
        checks=(),
        tolerance=0.0,
        alpha=ALPHA,
        strict_gate=strict_gate,
        verdict="not_evaluated",
    )

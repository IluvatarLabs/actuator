"""Pipeline delivery target resolution, gate input selection, and parent receipt finalization."""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.audit.receipt import write_receipt
from actuator.recipes.pipeline._runtime_resolve import _BARE_STEP_ARTIFACT_ORDER
from actuator.recipes.pipeline.receipts import (
    _attach_receipt_to_bundle,
    _build_pipeline_receipt,
    _canonicalize_run_path,
    _collect_receipt_artifacts,
    _harness_runtime_record,
    _promote_pipeline_delivery,
    _resolve_pipeline_gate,
)
from actuator.recipes.pipeline.single_run import _restore_env
from actuator.recipes.pipeline.types import FlowError, PipelineResult
from actuator.recipes.stages import (
    PipelineRecipe,
    StepExecutionResult,
    StepSpec,
    parse_step_input_ref,
)

_MODEL_ARTIFACT_KINDS = frozenset(
    {
        "adapter",
        "merged",
        "gguf",
        "mlx",
        "vllm",
        "torchao",
        "compressed_tensors",
        "lora_gguf",
        "cartridge_bundle",
        "decision_bundle",
        "router_bundle",
        "reward_head_bundle",
    }
)


def _resolve_delivery_result(
    loaded: PipelineRecipe, state: Any
) -> tuple[StepSpec, StepExecutionResult | None, str | None]:
    delivery, art_hint = loaded.delivery_target()
    delivery_res = next((r for r in state.step_results if r.step_id == delivery.id), None)
    aborted = any(r.status in ("failed", "stopped") for r in state.step_results)
    if delivery_res is None:
        if loaded.deliver is not None:
            if not aborted:
                raise FlowError(f"Delivery target {delivery.id!r} produced no step result.")
            return delivery, None, art_hint
        ok = [r for r in state.step_results if r.status == "ok"]
        return delivery, ok[-1] if ok else None, art_hint
    if art_hint == "model":
        if (
            delivery.kind != "coopt"
            and delivery_res.artifact_kind in _MODEL_ARTIFACT_KINDS
            and delivery_res.artifact_path is not None
        ):
            return delivery, delivery_res, art_hint
        for cand_k in _BARE_STEP_ARTIFACT_ORDER:
            if cand_k in _MODEL_ARTIFACT_KINDS:
                cand_p = state.artifacts.get((delivery.id, cand_k))
                if cand_p is not None:
                    return (
                        delivery,
                        replace(delivery_res, artifact_kind=cand_k, artifact_path=Path(cand_p)),
                        cand_k,
                    )
        if not aborted:
            raise FlowError(
                (
                    f"Delivery target {delivery.id!r} does not produce a model artifact for "
                    f"deliver='...model' (got {delivery_res.artifact_kind!r})."
                )
            )
        return delivery, None, art_hint
    if art_hint:
        resolved = state.resolve_parsed_ref(
            delivery,
            "deliver",
            f"${delivery.id}.{art_hint}",
            prefer_objects=False,
            expected_artifact=art_hint,
            strict=not aborted,
        )
        if resolved is None:
            return delivery, None, art_hint
        delivery_res = replace(delivery_res, artifact_kind=art_hint, artifact_path=Path(resolved))
    return delivery, delivery_res, art_hint


def _delivered_gate_inputs(
    loaded: PipelineRecipe,
    delivery: StepSpec,
    delivery_res: StepExecutionResult | None,
    state: Any,
) -> tuple[Any | None, Any | None]:
    from actuator.audit.shipgate import evaluate_harness_ship_gate

    by_id = {s.id: s for s in loaded.steps}
    res_by_id = {r.step_id: r for r in state.step_results}
    known = set(by_id)
    _norm = lambda raw: _canonicalize_run_path(
        raw, state.run_dir, state.resume_from, state.canonical_run_paths
    )
    _anc = lambda st: (
        lambda s, q: (
            [
                s.add(p[1]) or q.append(by_id[p[1]])
                for cur in iter(lambda: q.pop(0) if q else None, None)
                for r in cur.inputs.values()
                if (p := parse_step_input_ref(r, known_step_ids=known)) is not None
                and p[0] == "step"
                and p[1] in by_id
                and p[1] not in s
            ]
            and False
            or s
        )
    )({st.id}, [st])
    seen = _anc(delivery)
    coopt_ids = [sid for sid in seen if sid in state.coopt_reports_by_step]
    reps = [state.coopt_reports_by_step[sid] for sid in coopt_ids] or (
        [state.latest_coopt_report] if state.latest_coopt_report is not None else []
    )
    coopt_rep = next(
        (r for r in reps if getattr(r, "coopt_regressed_vs_baseline", False)),
        reps[-1] if reps else None,
    )
    dm = set()
    dp = set()
    if (
        delivery_res is not None
        and isinstance(delivery_res.metrics, Mapping)
        and (
            "delivered_models" in delivery_res.metrics
            or "delivered_patches" in delivery_res.metrics
        )
    ):
        dm = {x for v in (delivery_res.metrics.get("delivered_models") or ()) if (x := _norm(v))}
        dp = {x for v in (delivery_res.metrics.get("delivered_patches") or ()) if (x := _norm(v))}
    elif delivery.kind == "coopt" and (
        delivery_res is None or delivery_res.artifact_kind not in ("adapter", "harness_patch")
    ):
        dm = {x for x in (_norm(state.artifacts.get((delivery.id, "adapter"))),) if x}
        dp = {x for x in (_norm(state.artifacts.get((delivery.id, "harness_patch"))),) if x}
    else:
        if (
            (delivery_res is not None)
            and (delivery_res.artifact_path is not None)
            and (delivery_res.artifact_kind in (_MODEL_ARTIFACT_KINDS | {"harness_patch"}))
        ):
            ap = _norm(delivery_res.artifact_path)
            if ap is not None:
                (dp if delivery_res.artifact_kind == "harness_patch" else dm).add(ap)
    target_pair = (
        (next(iter(dm), None), next(iter(dp), None))
        if ((dm or dp) and len(dm) <= 1 and len(dp) <= 1)
        else None
    )
    ev_steps = [
        s for s in loaded.steps if s.kind == "eval_harness" and (s.id, "verdict") in state.objects
    ]
    exact_ids = [
        s.id
        for s in ev_steps
        if target_pair is not None
        and (er := res_by_id.get(s.id)) is not None
        and isinstance(er.metrics, Mapping)
        and "evaluated_model" in er.metrics
        and (_norm(er.metrics.get("evaluated_model")), _norm(er.metrics.get("evaluated_patch_dir")))
        == target_pair
    ]
    rel_ids = [
        s.id
        for s in ev_steps
        if (s.id in exact_ids or s.id in seen or (coopt_ids and (_anc(s) & set(coopt_ids))))
    ]
    scored = [
        (
            eid,
            state.objects[(eid, "verdict")],
            evaluate_harness_ship_gate(state.objects[(eid, "verdict")], strict=True),
        )
        for eid in rel_ids
    ]
    blk = next((v for _, v, g in scored if g.blocks_export), None)
    if blk is not None:
        return blk, coopt_rep
    if exact_ids:
        ex = [(v, g) for eid, v, g in scored if eid in exact_ids]
        return next((v for v, g in ex if not g.certified), ex[-1][0]), coopt_rep
    if dm or dp or (coopt_ids and getattr(coopt_rep, "coopt_regressed_vs_baseline", False)):
        return None, coopt_rep
    if scored:
        return next((v for _, v, g in scored if not g.certified), scored[-1][1]), coopt_rep
    return (None if coopt_ids else state.latest_verdict), coopt_rep


def _finalize_pipeline_run(
    loaded: PipelineRecipe, state: Any, started_all: float, spend_ledger: Any
) -> PipelineResult:
    delivery, delivery_res, art_hint = _resolve_delivery_result(loaded, state)
    del_verdict, coopt_rep = _delivered_gate_inputs(loaded, delivery, delivery_res, state)
    failed = [r for r in state.step_results if r.status == "failed"]
    stopped = [r for r in state.step_results if r.status == "stopped"]
    pre_art = (
        delivery_res.artifact_path
        if (delivery_res is not None and delivery_res.status == "ok")
        else None
    )
    pre_base, pre_gate_arts = _collect_receipt_artifacts(
        state.step_results,
        pre_art,
        state.run_dir.resolve(),
        extra_promoted_root=(
            state.resume_from.expanduser().resolve() if state.resume_from is not None else None
        ),
    )
    gate = _resolve_pipeline_gate(
        loaded,
        state.run_dir,
        state.step_results,
        pre_base,
        pre_gate_arts,
        {
            "strict_gate": state.strict_gate,
            "verdict": del_verdict,
            "coopt_report": coopt_rep,
            "test_reads": state.test_reads,
            "promoted_eval_outcomes": state.promoted_eval_outcomes,
            "step_provenance_chain": state.step_provenance_chain,
        },
    )
    promoted_artifact, artifact_kind = (
        (
            None,
            art_hint
            or (
                str(delivery_res.artifact_kind)
                if delivery_res and delivery_res.artifact_kind
                else "bundle"
            ),
        )
        if (failed or stopped or gate.blocks_export)
        else _promote_pipeline_delivery(delivery, delivery_res, state.run_dir)
    )
    eff_acl = (
        state.step_acl_scopes.get(delivery.id)
        or (
            delivery_res.metrics.get("acl_scope")
            if delivery_res and isinstance(delivery_res.metrics, Mapping)
            else None
        )
        or loaded.effective_acl_scope(delivery)
    )
    delivered_reasoning = state.trained_reasoning_by_step.get(delivery.id) or (
        getattr(del_verdict, "trained_reasoning", None) if del_verdict is not None else None
    )
    receipt_doc, exit_code = _build_pipeline_receipt(
        pipeline=loaded,
        run_dir=state.run_dir,
        step_results=state.step_results,
        stage_records=state.stage_records,
        promoted_artifact=promoted_artifact,
        artifact_kind=artifact_kind,
        split_digests=state.split_digests,
        test_reads=state.test_reads,
        verdict=del_verdict,
        coopt_report=coopt_rep,
        wall_seconds=time.perf_counter() - started_all,
        strict_gate=state.strict_gate,
        trained_reasoning=delivered_reasoning,
        harness_runtime=_harness_runtime_record(loaded, state.harnesses_used, state.bridges_used),
        company_brain=state.company_brain_provenance
        if state.has_company_brain_provenance
        else None,
        promoted_eval_outcomes=state.promoted_eval_outcomes,
        effective_acl_scope=str(eff_acl) if eff_acl else None,
        precomputed_gate=gate,
    )
    receipt_doc["pipeline_context"] = state.pipeline_ctx.to_provenance_dict()
    if spend_ledger is not None:
        receipt_doc["spend"] = spend_ledger.snapshot()
    receipt_path = write_receipt(state.run_dir, receipt_doc)
    if promoted_artifact is not None and (promoted_artifact / "bundle_manifest.json").is_file():
        _attach_receipt_to_bundle(promoted_artifact, receipt_path)
    return PipelineResult(
        run_dir=state.run_dir,
        verdict=str(receipt_doc["ship_gate"]["verdict"]),
        receipt_path=receipt_path,
        artifact_path=promoted_artifact,
        exit_code=exit_code,
        receipt=receipt_doc,
    )


def _bind_harness_pins(stack: contextlib.ExitStack, loaded: PipelineRecipe) -> None:
    if not loaded.harness_versions:
        return
    from actuator.harness.contracts import HARNESS_VERSIONS_ENV

    prev = os.environ.get(HARNESS_VERSIONS_ENV)
    merged = {}
    if prev:
        with contextlib.suppress(json.JSONDecodeError, TypeError, ValueError):
            merged.update({str(k): str(v) for k, v in dict(json.loads(prev)).items()})
    merged.update(loaded.harness_versions)
    os.environ[HARNESS_VERSIONS_ENV] = json.dumps(merged, sort_keys=True)
    stack.callback(_restore_env, HARNESS_VERSIONS_ENV, prev)

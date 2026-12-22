"""Quantized evaluation block: ``eval_quantized`` target resolution, strict gating, and runner."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.quantized._metrics import evaluate_quantized_strict_verdict
from actuator.recipes.blocks.transform import _norm_model_ref, _pre_prune_lineage
from actuator.recipes.pipeline.runtime import StepRunState
from actuator.recipes.pipeline.types import (
    _STEP_FORMAT_TO_SEQ_KIND,
    FlowError,
    _write_json_atomic,
)
from actuator.recipes.stages import StepSpec, parse_step_input_ref

_QEVAL_ALLOWED_KEYS = frozenset(
    {"model", "gguf", "vllm", "mlx", "torchao", "quantized", "source", "input"}
)


def _resolve_quantized_eval_target(
    state: StepRunState, step: StepSpec, prev_ids: set[str]
) -> tuple[str, str | None, str | None, bool, str | None]:
    q_target: str | None = None
    q_seq_kind: str | None = None
    sel_step_id: str | None = None
    is_ext = False
    adapter_for_eval: str | None = None
    for in_k, ref in step.inputs.items():
        p = parse_step_input_ref(ref, known_step_ids=prev_ids)
        if p is None:
            raise FlowError(
                f"Step {step.id!r} (eval_quantized) input {in_k!r} is invalid: {ref!r}."
            )
        kn = str(in_k).strip().lower().replace("-", "_")
        if kn in ("data", "dataset"):
            continue
        if kn == "adapter" or (
            p[0] == "step" and str(p[2] or "").strip().lower().replace("-", "_") == "adapter"
        ):
            if adapter_for_eval is not None:
                raise ActuatorRefusal(
                    f"Step {step.id!r} (eval_quantized) accepts only one adapter input.",
                    code="unconsumed_step_input",
                )
            adapter_for_eval = str(
                state.resolve_parsed_ref(
                    step, in_k, ref, prefer_objects=False, expected_artifact="adapter"
                )
            )
            continue
        if p[0] == "step":
            _, fid, ra = p
            an = ra.lower().replace("-", "_") if ra else ""
            if kn not in _QEVAL_ALLOWED_KEYS and an not in _STEP_FORMAT_TO_SEQ_KIND:
                raise ActuatorRefusal(
                    f"Step {step.id!r} (eval_quantized) declares unconsumed input key {in_k!r}.",
                    code="unconsumed_step_input",
                    facts={"step_id": step.id, "input": in_k},
                )
            if q_target is not None:
                raise ActuatorRefusal(
                    f"Step {step.id!r} (eval_quantized) accepts only one quantized artifact input.",
                    code="unconsumed_step_input",
                )
            if an in _STEP_FORMAT_TO_SEQ_KIND:
                res = state.artifacts.get((fid, an))
                if res is None:
                    raise FlowError(
                        (
                            f"Step {step.id!r} (eval_quantized) references unresolved "
                            f"artifact {an!r} from {fid!r}."
                        )
                    )
                q_target = str(res)
                q_seq_kind = _STEP_FORMAT_TO_SEQ_KIND[an]
                sel_step_id = fid
            elif not an:
                for fmt, sk in _STEP_FORMAT_TO_SEQ_KIND.items():
                    if (fid, fmt) in state.artifacts:
                        q_target = str(state.artifacts[(fid, fmt)])
                        q_seq_kind = sk
                        sel_step_id = fid
                        break
                if q_target is None:
                    raise FlowError(
                        (
                            f"Step {step.id!r} (eval_quantized) references unresolved "
                            f"quantized artifact from {fid!r}."
                        )
                    )
            else:
                raise ActuatorRefusal(
                    (
                        f"Step {step.id!r} (eval_quantized) input {in_k!r} references "
                        f"non-quantized artifact {an!r}."
                    ),
                    code="eval_quantized_missing_quantize",
                )
        else:
            if kn not in _QEVAL_ALLOWED_KEYS or q_target is not None:
                raise ActuatorRefusal(
                    f"Step {step.id!r} (eval_quantized) invalid literal input {in_k!r}.",
                    code="unconsumed_step_input",
                )
            q_target = str(p[1])
            is_ext = True
    if q_target is None and step.config.get("model"):
        q_target = str(step.config["model"])
        is_ext = True
    if adapter_for_eval is None:
        raw_ad = step.config.get("adapter")
        if raw_ad is not None:
            if not isinstance(raw_ad, str) or not raw_ad.strip():
                raise ActuatorRefusal(
                    (
                        f"Step {step.id!r} (eval_quantized): adapter must be a non-empty string "
                        f"path, got {raw_ad!r}."
                    ),
                    code="compat_conflict",
                )
            ad_txt = raw_ad.strip()
            adapter_for_eval = (
                str(
                    state.resolve_parsed_ref(
                        step, "adapter", ad_txt, prefer_objects=False, expected_artifact="adapter"
                    )
                )
                if ad_txt.startswith("$")
                else ad_txt
            )
    if q_target is None and state.pipeline_ctx.latest_quantized_artifact is not None:
        q_target = str(state.pipeline_ctx.latest_quantized_artifact)
        q_seq_kind = state.pipeline_ctx.latest_quantized_seq_kind
        # Unwrap active EoRA adapter produced by a preceding recover_eora step.
        if (
            adapter_for_eval is None
            and state.pipeline_ctx.active_weight is not None
            and state.pipeline_ctx.active_weight.kind == "adapter"
        ):
            rec_step = next(
                (
                    s
                    for s in reversed(state.enabled_steps[: state.step_idx])
                    if s.id == state.pipeline_ctx.active_weight.step_id
                ),
                None,
            )
            if rec_step is not None and rec_step.kind == "recover_eora":
                adapter_for_eval = str(state.pipeline_ctx.active_weight.path)
    if q_target is None:
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (eval_quantized) requires an upstream `quantize` artifact "
                "or explicit quantized model input."
            ),
            code="eval_quantized_missing_quantize",
        )
    return q_target, q_seq_kind, sel_step_id, is_ext, adapter_for_eval


def _check_quantized_strict_gate(
    doc: Mapping[str, Any],
    *,
    run_kld: bool,
    long_context: bool,
    step_dir: Path,
    agent_eval: bool = False,
) -> str | None:
    verdict = evaluate_quantized_strict_verdict(
        doc, run_kld=run_kld, require_long_context=long_context, require_agent_eval=agent_eval
    )
    return (
        None
        if verdict["passed"]
        else (
            f"Strict gate failed on quantized evaluation: {'; '.join(verdict['reasons'])} "
            f"(see {step_dir / 'quantized.json'})."
        )
    )


def _resolve_eval_cpu_moe(
    state: StepRunState,
    step: StepSpec,
    sel_id: str | None,
    q_prov: Any,
    q_target: str,
    is_ext: bool,
) -> str | int | None:
    raw = step.config.get("cpu_moe")
    if raw is None and not is_ext:
        up_id = sel_id or (q_prov.step_id if q_prov else None)
        up_step = next(
            (
                p
                for p in reversed(state.enabled_steps[: state.step_idx])
                if (up_id and p.id == up_id) or (not up_id and p.kind == "quantize")
            ),
            None,
        )
        if up_step is not None and (up_cfg := up_step.config.get("cpu_moe")) is not None:
            raw = up_cfg
        else:
            res_id = up_id or (up_step.id if up_step is not None else None)
            up_res = next(
                (
                    r
                    for r in reversed(state.step_results)
                    if res_id and r.step_id == res_id and isinstance(r.metrics, Mapping)
                ),
                None,
            )
            if up_res is not None and (
                up_res.metrics.get("resolved_cpu_moe") is not None
                or up_res.metrics.get("cpu_moe") is not None
            ):
                raw = "auto"
            else:
                qp = Path(q_target).expanduser()
                mf = (qp.parent if qp.is_file() else qp) / "allocation-mask.json"
                if mf.is_file():
                    try:
                        doc = json.loads(mf.read_text(encoding="utf-8"))
                        ml = doc.get("cpu_moe_layers") if isinstance(doc, Mapping) else None
                        raw = (
                            "auto"
                            if isinstance(ml, int) and not isinstance(ml, bool) and ml > 0
                            else None
                        )
                    except (OSError, ValueError):
                        raw = None
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    if isinstance(raw, str) and raw.strip().lower() == "auto":
        return "auto"
    raise ActuatorRefusal(
        (
            f"Step {step.id!r} (eval_quantized): cpu_moe must be 'auto' or a non-negative "
            f"integer, got {raw!r}."
        ),
        code="compat_conflict",
    )


def _resolve_quantized_eval_reference(
    state: StepRunState,
    step: StepSpec,
    q_prov: Any,
    *,
    sel_id: str | None = None,
    q_target: str | None = None,
) -> tuple[str, str | None]:
    explicit = str(step.config.get("against") or "").strip()
    if explicit:
        return explicit, None
    step_pre, path_pre = _pre_prune_lineage(state)
    src_16 = (
        str(q_prov.source_reference_16bit).strip()
        if (q_prov and q_prov.source_reference_16bit)
        else ""
    )
    if src_16:
        hit = (
            path_pre.get(_norm_model_ref(src_16))
            or (step_pre.get(sel_id) if sel_id else None)
            or (step_pre.get(q_prov.step_id) if q_prov and q_prov.step_id else None)
        )
        return (hit, hit) if hit else (src_16, None)
    hit = (step_pre.get(sel_id) if sel_id else None) or (
        path_pre.get(_norm_model_ref(q_target)) if q_target else None
    )
    if hit:
        return hit, hit
    base_ref = str(state.pipeline_ctx.reference_16bit or state.pipeline.model or "").strip()
    if base_ref:
        hit = path_pre.get(_norm_model_ref(base_ref))
        if hit:
            return hit, hit
    if (not step_pre) and (not path_pre):
        pre = str(state.pipeline_ctx.pre_prune_reference or "").strip()
        if pre:
            return pre, pre
    return base_ref, None


def run_eval_quantized(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.actuators import quantize
    from actuator.eval.quantized import CONTEXT, judge_artifact

    prev_ids = state.prev_step_ids()
    q_target, q_seq_kind, sel_id, is_ext, adapter_eval = _resolve_quantized_eval_target(
        state, step, prev_ids
    )
    q_prov = state.pipeline_ctx.lookup_quantized_provenance(step_id=sel_id, artifact_path=q_target)
    raw_rt = str(step.config.get("runtime") or step.config.get("format") or "auto").strip().lower()
    if q_seq_kind is None:
        q_seq_kind = (
            (q_prov.seq_kind if q_prov else None)
            or _STEP_FORMAT_TO_SEQ_KIND.get(raw_rt)
            or (
                "gguf"
                if q_target.lower().endswith(".gguf")
                else state.pipeline_ctx.latest_quantized_seq_kind or "gguf"
            )
        )
    ds_in = state.resolve_step_dataset_input(step, prev_ids)
    eval_data = state.resolve_data_file_spec(
        str(ds_in)
        if ds_in
        else (step.config.get("data") or step.config.get("dataset") or state.eval_data),
        step_id=step.id,
        field_name="data",
    )
    q_ref_16, eff_pre_prune = _resolve_quantized_eval_reference(
        state, step, q_prov, sel_id=sel_id, q_target=q_target
    )
    if not q_ref_16:
        raise ActuatorRefusal(f"Step {step.id!r} (eval_quantized) needs a 16-bit reference model.")
    q_run = (
        (Path(q_prov.training_run_dir) if q_prov.training_run_dir else None)
        if (q_prov and q_prov.originating_run_dir_known)
        else (None if is_ext else state.pipeline_ctx.latest_training_run_dir)
    )
    wants_lc = bool(
        step.config.get("long_context", False)
        or step.config.get("long_context_lengths") is not None
        or step.config.get("needles_per_length") is not None
    )
    wants_agent = bool(
        step.config.get("agent_eval", False) or step.config.get("agent_envs") is not None
    )
    eff_strict = bool(state.strict_gate or step.config.get("strict_gate", False))
    raw_ctx = step.config.get("context")
    if isinstance(raw_ctx, bool):
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (eval_quantized): context must be a positive integer, got "
                f"{raw_ctx!r}."
            ),
            code="compat_conflict",
        )
    eval_ctx = CONTEXT if raw_ctx is None else int(raw_ctx)
    cpu_moe = _resolve_eval_cpu_moe(state, step, sel_id, q_prov, q_target, is_ext)
    j_kw: dict[str, Any] = {
        "reference_path": quantize.resolve_model_source(
            q_ref_16, export_anyway=state.export_anyway
        ),
        "out_dir": step_dir,
        "runtime": raw_rt,
        "run_dir": q_run,
        "data_file": eval_data,
        "calibration_file": q_prov.calibration_data if q_prov else None,
        "kv_quant": step.config.get("kv_quant"),
        "context": eval_ctx,
        "cpu_moe": cpu_moe,
        "run_kld": True,
        "long_context": wants_lc,
        "agent_eval": wants_agent,
        **(
            {"long_context_lengths": step.config["long_context_lengths"]}
            if step.config.get("long_context_lengths") is not None
            else {}
        ),
        **(
            {"needles_per_length": int(step.config["needles_per_length"])}
            if step.config.get("needles_per_length") is not None
            else {}
        ),
        **(
            {"agent_envs": step.config["agent_envs"]}
            if step.config.get("agent_envs") is not None
            else {}
        ),
        **(
            {"max_agent_tasks": int(step.config["max_agent_tasks"])}
            if step.config.get("max_agent_tasks") is not None
            else {}
        ),
        **({"adapter_path": adapter_eval} if adapter_eval is not None else {}),
        **(
            {"vocab_trim": state.pipeline_ctx.vocab_trim}
            if state.pipeline_ctx.vocab_trim is not None
            else {}
        ),
        **(
            {"kept_token_ids": state.pipeline_ctx.vocab_trim_keep_ids}
            if state.pipeline_ctx.vocab_trim_keep_ids is not None
            else {}
        ),
    }
    doc = judge_artifact(
        quantize.resolve_model_source(q_target, export_anyway=state.export_anyway), **j_kw
    )
    q_file = step_dir / "quantized.json"
    if not q_file.is_file():
        _write_json_atomic(q_file, dict(doc))
    strict_err = (
        _check_quantized_strict_gate(
            doc, run_kld=True, long_context=wants_lc, step_dir=step_dir, agent_eval=wants_agent
        )
        if eff_strict
        else None
    )
    meta = {
        "kind": "eval_quantized",
        "against": q_ref_16,
        "reference_16bit": state.pipeline_ctx.reference_16bit,
        "pre_prune_reference": eff_pre_prune,
        "behavioral_baseline": state.pipeline_ctx.behavioral_baseline,
        "runtime": doc.get("runtime", raw_rt),
        "quantized_file": str(q_file),
        **({"adapter_path": adapter_eval} if adapter_eval is not None else {}),
    }
    state.record_eval_verdict(
        step,
        step_dir,
        verdict_path=q_file,
        metadata=meta,
        measurement_files={"quantized": q_file},
        strict_gate=eff_strict,
        strict_err=strict_err,
    )

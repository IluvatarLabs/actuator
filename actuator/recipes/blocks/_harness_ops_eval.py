"""Agent harness evaluation block (``eval_harness``) and shared split/guard/fingerprint helpers."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.pipeline.receipts import (
    _resolved_endpoint_identity,
    is_verified_unchanged_coopt_patch,
)
from actuator.recipes.pipeline.runtime import StepRunState
from actuator.recipes.pipeline.types import FlowError, _write_json_atomic
from actuator.recipes.pipeline.vllm_client import (
    _registered_model_name,
    _scoped_guard_proxy,
    _wake_vllm_server,
)
from actuator.recipes.stages import StepSpec, parse_step_input_ref


def _resolve_nonempty_split(state: StepRunState, step: StepSpec, *, need_dev: bool = False) -> Any:
    from actuator.harness.contracts import QualifiedTaskSplit, empty_split_refusal

    split_in = state.resolve_split_input(step) or state.split_obj
    if isinstance(split_in, Path) and split_in.is_file():
        split_in = QualifiedTaskSplit.from_dict(json.loads(split_in.read_text(encoding="utf-8")))
    if split_in is None:
        raise FlowError(f"Step {step.id!r} ({step.kind}) requires a qualified_split input.")
    if need_dev and not split_in.train_ids:
        raise empty_split_refusal(
            split_in, what=f"step {step.id!r} ({step.kind})", missing="train_ids"
        )
    if need_dev and not split_in.dev_ids:
        raise empty_split_refusal(
            split_in, what=f"step {step.id!r} ({step.kind})", missing="dev_ids"
        )
    return split_in


def _parse_guard_plugins(step: StepSpec) -> tuple[str, ...]:
    raw = step.config.get("guard_plugins") or ()
    return (
        tuple(p.strip() for p in raw.split(",") if p.strip())
        if isinstance(raw, str)
        else tuple(str(p) for p in raw)
    )


def _step_input_refs(step: StepSpec, known_ids: set[str]) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for in_k, raw in step.inputs.items():
        p = parse_step_input_ref(raw, known_step_ids=known_ids)
        if p is not None and p[0] == "step":
            out.append((in_k, p[1], p[2]))
    return out


def _referenced_coopt_step(state: StepRunState, step: StepSpec) -> StepSpec | None:
    by_id = {s.id: s for s in state.pipeline.steps}
    cids = [
        fid
        for _, fid, _ in _step_input_refs(step, set(by_id))
        if (st := by_id.get(fid)) is not None and st.kind == "coopt"
    ]
    return by_id[cids[0]] if (cids and len(set(cids)) == 1) else None


def _effective_eval_guard(state: StepRunState, step: StepSpec) -> tuple[bool, tuple[str, ...]]:
    coopt_st = _referenced_coopt_step(state, step)
    guard_on = (
        bool(step.config.get("guard"))
        if "guard" in step.config
        else bool(coopt_st.config.get("guard"))
        if (coopt_st is not None and "guard" in coopt_st.config)
        else False
    )
    if "guard_plugins" in step.config:
        return guard_on, _parse_guard_plugins(step)
    if guard_on and coopt_st is not None and "guard_plugins" in coopt_st.config:
        return guard_on, _parse_guard_plugins(coopt_st)
    return guard_on, ()


def _eval_runtime_fingerprint(
    target: Any, step: StepSpec, state: StepRunState, *, guard: bool, guard_plugins: Sequence[str]
) -> dict[str, Any]:
    fp = asdict(target)
    fp["allow_task_env"] = list(fp.get("allow_task_env") or ())
    fp["agent_timeout_sec"], fp["agent_step_limit"] = (
        float(fp["agent_timeout_sec"]),
        int(fp["agent_step_limit"]),
    )
    fp["guard"], fp["guard_plugins"], fp["seed"] = (
        bool(guard),
        [str(p) for p in guard_plugins],
        int(state.pipeline.run.seed),
    )
    for key, conv in (
        ("max_output_tokens", int),
        ("max_tokens", int),
        ("temperature", float),
        ("max_concurrent_containers", int),
    ):
        fp[key] = conv(step.config[key]) if step.config.get(key) is not None else None
    fp.update(_resolved_endpoint_identity(state, step, guard_enabled=guard))
    return fp


def _norm_eval_ref(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return str(p.resolve()) if (p := Path(text).expanduser()).exists() else text


def _resolve_eval_candidate(
    state: StepRunState, step: StepSpec, targets: Sequence[Any]
) -> tuple[str, str, Path | None]:
    base_model = str(step.config.get("model") or state.pipeline.model or targets[0].model or "base")
    refs = [
        (k, fid, str(art or "").strip().lower().replace("-", "_"))
        for k, fid, art in _step_input_refs(step, {s.id for s in state.enabled_steps})
    ]
    ad_decl = "adapter" in step.inputs or any(art == "adapter" for _, _, art in refs)
    ad_in = state.resolve_artifact_path(step, "adapter", "adapter")
    if ad_decl and ad_in is None:
        raise FlowError(
            f"Step {step.id!r} (eval_harness) declared an adapter input that resolved to None."
        )
    patch_keys = list(
        dict.fromkeys(
            [
                *(
                    k
                    for k in step.inputs
                    if str(k).strip().lower().replace("-", "_") in ("harness_patch", "patch")
                ),
                *(k for k, _, art in refs if art == "harness_patch"),
            ]
        )
    )
    if len(patch_keys) > 1:
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (eval_harness) declares multiple patch inputs ("
                f"{sorted(patch_keys)})."
            ),
            code="unconsumed_step_input",
            facts={"step_id": step.id},
        )
    patch_key = patch_keys[0] if patch_keys else None
    patch_dir: Path | None = None
    if patch_key is not None:
        raw_patch = step.inputs[patch_key]
        p_in = state.resolve_parsed_ref(
            step,
            patch_key,
            raw_patch,
            prefer_objects=True,
            expected_artifact="harness_patch",
            strict=False,
        )
        if p_in is None:
            if not is_verified_unchanged_coopt_patch(state, raw_patch):
                raise FlowError(
                    (
                        f"Step {step.id!r} (eval_harness) input {patch_key!r} did not resolve "
                        f"to a usable harness_patch ({raw_patch!r})."
                    )
                )
        elif hasattr(p_in, "patch_dir"):
            if getattr(p_in, "promoted", True):
                cand = Path(p_in.patch_dir).expanduser()
                if not cand.is_dir():
                    raise FlowError(
                        (
                            f"Step {step.id!r} (eval_harness) input {patch_key!r} patch_dir "
                            f"does not exist or is not a directory: {cand}."
                        )
                    )
                patch_dir = cand
        else:
            if isinstance(p_in, (str, Path)) and (cand := Path(p_in).expanduser()).is_dir():
                patch_dir = cand
            else:
                raise FlowError(
                    (
                        f"Step {step.id!r} (eval_harness) input {patch_key!r} must resolve to an "
                        f"existing harness_patch directory, got {p_in!r}."
                    )
                )
    return base_model, (str(ad_in) if ad_in is not None else base_model), patch_dir


def _match_cached_coopt_arm(
    state: StepRunState,
    step: StepSpec,
    split_in: Any,
    *,
    targets: Sequence[Any],
    eff_mode: str,
    k_attempts: int,
    eval_effort: str | None,
    base_model: str,
    cand_ref: str,
    patch_dir: Path | None,
) -> tuple[str, Mapping[str, list[Any]]] | None:
    from actuator.harness.coopt import ARM_BASELINE, ARM_CO_OPTIMIZED

    coopt_st = _referenced_coopt_step(state, step)
    if len(targets) != 1 or eff_mode != "off" or coopt_st is None:
        return None
    meta = state.coopt_eval_metas.get(coopt_st.id) or (
        state.coopt_eval_meta
        if isinstance(state.coopt_eval_meta, Mapping)
        and str(state.coopt_eval_meta.get("producer_step_id") or "") == coopt_st.id
        else None
    )
    rollouts = state.coopt_test_rollouts_by_step.get(coopt_st.id) or (
        state.coopt_test_rollouts
        if isinstance(state.coopt_eval_meta, Mapping)
        and str(state.coopt_eval_meta.get("producer_step_id") or "") == coopt_st.id
        else None
    )
    if (
        not isinstance(meta, Mapping)
        or rollouts is None
        or ARM_BASELINE not in rollouts
        or not isinstance(meta.get("target_fingerprint"), Mapping)
    ):
        return None
    guard_on, guard_plugins = _effective_eval_guard(state, step)
    cur_fp = _eval_runtime_fingerprint(
        targets[0], step, state, guard=guard_on, guard_plugins=guard_plugins
    )
    checks = (
        meta.get("k") == k_attempts,
        meta.get("effort") == eval_effort,
        {str(k): str(v) for k, v in (split_in.split_digests or {}).items()}
        == dict(meta.get("split_digests") or {}),
        [str(t) for t in split_in.test_ids] == list(meta.get("test_ids") or ()),
        (_norm_eval_ref(base_model) or str(base_model)) == str(meta.get("base_model") or ""),
        cur_fp == dict(meta["target_fingerprint"]),
    )
    if not all(checks):
        return None
    req_model = _norm_eval_ref(cand_ref) or str(cand_ref)
    req_patch = _norm_eval_ref(patch_dir)
    arm_specs = meta.get("arm_specs") if isinstance(meta.get("arm_specs"), Mapping) else {}
    for arm_name in (ARM_CO_OPTIMIZED, *(a for a in arm_specs if a != ARM_CO_OPTIMIZED)):
        if (arm_name != ARM_BASELINE) and (arm_name in rollouts):
            spec = arm_specs.get(arm_name)
            if (
                (isinstance(spec, Mapping))
                and (spec.get("model_or_adapter") == req_model)
                and (spec.get("harness_patch_dir") == req_patch)
            ):
                return str(arm_name), rollouts
    return None


def _run_harness_eval_rollouts(
    state: StepRunState,
    step: StepSpec,
    step_dir: Path,
    split_in: Any,
    *,
    targets: list[Any],
    k_attempts: int,
    effort_mode: str,
    eval_alpha: float,
    cand_trained: Any,
    eval_reasoning: Any,
) -> Any:
    from actuator.eval.harness_verdict import evaluate_harness_verdict
    from actuator.harness.contracts import RolloutRequest

    if state.managed_vllm_base is not None:
        _wake_vllm_server(state.managed_vllm_base, sleep_level=state.pipeline_sleep_level)
    tdirs = state.get_task_dirs(split_in.dataset)
    runner = state.runner_for(step, step_dir, [tdirs[t] for t in split_in.test_ids if t in tdirs])
    eff_url = state.llm_url_for(step)
    base_model, cand_ref, patch_dir = _resolve_eval_candidate(state, step, targets)
    guard_on, guard_plugins = _effective_eval_guard(state, step)
    pooled_b = []
    pooled_c = []
    per_h = {}
    effort_arms: dict[str, list[Any]] | None = {} if effort_mode == "on" else None
    with (
        _scoped_guard_proxy(
            eff_url,
            enabled=guard_on,
            explicit_guard_url=state.guard_url,
            live=state.live_guard_eligible,
            plugins=guard_plugins,
        ) as (g_url, _),
        _registered_model_name(
            eff_url, cand_ref, register_live=state.register_live_loras, prefix="eval-cand"
        ) as served,
    ):
        for h_i, ht in enumerate(targets):
            b_reqs = [
                RolloutRequest(
                    task_id=tid,
                    task_dir=tdirs[tid],
                    harness=ht,
                    llm_url=eff_url,
                    model_name=base_model,
                    group_id=f"eval_base:{ht.name}:{tid}",
                    attempt_idx=att,
                    harness_patch_dir=None,
                    guard_url=g_url,
                    seed=state.pipeline.run.seed + 50021 + h_i * 10007 + t_i * 101 + att,
                    capture_tokens=False,
                )
                for t_i, tid in enumerate(split_in.test_ids)
                for att in range(k_attempts)
            ]
            c_reqs = [
                RolloutRequest(
                    task_id=tid,
                    task_dir=tdirs[tid],
                    harness=ht,
                    llm_url=eff_url,
                    model_name=served,
                    group_id=f"eval_cand:{ht.name}:{tid}",
                    attempt_idx=att,
                    harness_patch_dir=patch_dir,
                    guard_url=g_url,
                    seed=state.pipeline.run.seed + 50021 + h_i * 10007 + t_i * 101 + att,
                    capture_tokens=False,
                )
                for t_i, tid in enumerate(split_in.test_ids)
                for att in range(k_attempts)
            ]
            hb = list(runner.run_rollouts(b_reqs))
            hc = list(runner.run_rollouts(c_reqs))
            if effort_arms is not None:
                for e_i, eff in enumerate(("low", "medium", "high")):
                    et = replace(ht, reasoning_effort=eff)
                    eb = list(
                        runner.run_rollouts(
                            [
                                RolloutRequest(
                                    task_id=tid,
                                    task_dir=tdirs[tid],
                                    harness=et,
                                    llm_url=eff_url,
                                    model_name=base_model,
                                    group_id=f"eval_base_{eff}:{ht.name}:{tid}",
                                    attempt_idx=att,
                                    harness_patch_dir=None,
                                    guard_url=g_url,
                                    seed=state.pipeline.run.seed
                                    + 70001
                                    + e_i * 1009
                                    + h_i * 10007
                                    + t_i * 101
                                    + att,
                                    capture_tokens=False,
                                )
                                for t_i, tid in enumerate(split_in.test_ids)
                                for att in range(k_attempts)
                            ]
                        )
                    )
                    ec = list(
                        runner.run_rollouts(
                            [
                                RolloutRequest(
                                    task_id=tid,
                                    task_dir=tdirs[tid],
                                    harness=et,
                                    llm_url=eff_url,
                                    model_name=served,
                                    group_id=f"eval_cand_{eff}:{ht.name}:{tid}",
                                    attempt_idx=att,
                                    harness_patch_dir=patch_dir,
                                    guard_url=g_url,
                                    seed=state.pipeline.run.seed
                                    + 70001
                                    + e_i * 1009
                                    + h_i * 10007
                                    + t_i * 101
                                    + att,
                                    capture_tokens=False,
                                )
                                for t_i, tid in enumerate(split_in.test_ids)
                                for att in range(k_attempts)
                            ]
                        )
                    )
                    if len(targets) > 1:
                        eb = [replace(r, task_id=f"{ht.name}::{r.task_id}") for r in eb]
                        ec = [replace(r, task_id=f"{ht.name}::{r.task_id}") for r in ec]
                    effort_arms.setdefault(f"base_{eff}", []).extend(eb)
                    effort_arms.setdefault(f"candidate_{eff}", []).extend(ec)
            if len(targets) == 1:
                pooled_b = hb
                pooled_c = hc
            else:
                per_h[ht.name] = evaluate_harness_verdict(
                    hb,
                    hc,
                    k_attempts=k_attempts,
                    expected_n=len(split_in.test_ids),
                    split_digests=split_in.split_digests,
                    test_reads=state.test_reads + 1,
                    alpha=eval_alpha,
                    trained_reasoning=cand_trained,
                    evaluated_reasoning=eval_reasoning,
                )
                pooled_b.extend(replace(r, task_id=f"{ht.name}::{r.task_id}") for r in hb)
                pooled_c.extend(replace(r, task_id=f"{ht.name}::{r.task_id}") for r in hc)
    state.test_reads += 1
    verdict = evaluate_harness_verdict(
        pooled_b,
        pooled_c,
        k_attempts=k_attempts,
        expected_n=len(targets) * len(split_in.test_ids),
        split_digests=split_in.split_digests,
        test_reads=state.test_reads,
        effort_frontier_arms=effort_arms,
        alpha=eval_alpha,
        trained_reasoning=cand_trained,
        evaluated_reasoning=eval_reasoning,
    )
    if per_h:
        verdict = replace(
            verdict,
            descriptive_metrics={
                **verdict.descriptive_metrics,
                "harnesses": [t.name for t in targets],
                "per_harness": {n: v.to_dict() for n, v in per_h.items()},
            },
        )
        _write_json_atomic(
            step_dir / "verdicts_by_harness.json", {n: v.to_dict() for n, v in per_h.items()}
        )
    return verdict


def run_eval_harness(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.eval.harness_verdict import evaluate_harness_verdict
    from actuator.eval.stats import ALPHA
    from actuator.harness.contracts import (
        reasoning_control,
        reasoning_effort_for,
        reasoning_setting,
    )
    from actuator.harness.coopt import ARM_BASELINE

    split_in = _resolve_nonempty_split(state, step, need_dev=False)
    k_attempts = int(step.config.get("k_attempts", 3))
    eval_alpha = float(step.config.get("alpha", ALPHA))
    raw_eff = step.config.get("effort_frontier", "off")
    eff_mode = (
        ("on" if raw_eff else "off")
        if isinstance(raw_eff, bool)
        else str(raw_eff or "off").strip().lower()
    )
    if eff_mode not in ("off", "on"):
        raise FlowError(
            (
                f"Step {step.id!r} (eval_harness) has invalid effort_frontier={raw_eff!r}; "
                "expected 'off' or 'on'."
            )
        )
    cand_trained = state.adapter_inputs_reasoning(step)
    eval_effort = (
        reasoning_control(step.config.get("reasoning_effort"))
        if "reasoning_effort" in step.config
        else reasoning_effort_for(cand_trained)
    )
    eval_reasoning = reasoning_setting(eval_effort)
    targets = state.harness_targets_for(step, split_in.dataset, reasoning_effort=eval_effort)
    base_model, cand_ref, patch_dir = _resolve_eval_candidate(state, step, targets)
    matched = _match_cached_coopt_arm(
        state,
        step,
        split_in,
        targets=targets,
        eff_mode=eff_mode,
        k_attempts=k_attempts,
        eval_effort=eval_effort,
        base_model=base_model,
        cand_ref=cand_ref,
        patch_dir=patch_dir,
    )
    if matched is not None:
        matched_arm, cached_rollouts = matched
        verdict = evaluate_harness_verdict(
            cached_rollouts[ARM_BASELINE],
            cached_rollouts[matched_arm],
            k_attempts=k_attempts,
            expected_n=len(split_in.test_ids),
            split_digests=split_in.split_digests,
            test_reads=max(1, state.test_reads),
            alpha=eval_alpha,
            trained_reasoning=cand_trained,
            evaluated_reasoning=eval_reasoning,
        )
    else:
        verdict = _run_harness_eval_rollouts(
            state,
            step,
            step_dir,
            split_in,
            targets=targets,
            k_attempts=k_attempts,
            effort_mode=eff_mode,
            eval_alpha=eval_alpha,
            cand_trained=cand_trained,
            eval_reasoning=eval_reasoning,
        )
    coopt_st = _referenced_coopt_step(state, step)
    coopt_rep = (
        state.coopt_reports_by_step.get(coopt_st.id) if coopt_st is not None else None
    ) or (
        state.latest_coopt_report
        if coopt_st is not None
        and str((state.coopt_eval_meta or {}).get("producer_step_id") or "") == coopt_st.id
        else None
    )
    if step.config.get("report_attribution") is True and coopt_rep is not None:
        verdict = replace(
            verdict,
            descriptive_metrics={
                **verdict.descriptive_metrics,
                "attribution": coopt_rep.attribution.to_dict(),
            },
        )
    v_path = step_dir / "verdict.json"
    _write_json_atomic(v_path, verdict.to_dict())
    state.latest_verdict = verdict
    if cand_trained is not None:
        state.trained_reasoning_by_step[step.id] = cand_trained
    state.artifacts[(step.id, "verdict")] = v_path
    state.objects[(step.id, "verdict")] = verdict
    state.complete_step(
        step,
        step_dir,
        artifact_kind="verdict",
        artifact_path=v_path,
        metrics={
            **verdict.to_dict(),
            "max_concurrent_containers": state.rollout_concurrency.get(step.id),
            "evaluated_model": None
            if cand_ref == base_model
            else (_norm_eval_ref(cand_ref) or str(cand_ref)),
            "evaluated_patch_dir": _norm_eval_ref(patch_dir),
        },
        stage_status=verdict.verdict,
        detail=f"avg@{k_attempts}: {verdict.base_avg_at_k:.3f} -> {verdict.candidate_avg_at_k:.3f}",
    )

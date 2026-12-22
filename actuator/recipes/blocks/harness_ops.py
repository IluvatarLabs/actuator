"""Agent harness optimization and evaluation blocks: harness_refine, coopt, eval_harness."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.blocks._harness_ops_eval import (
    _effective_eval_guard as _effective_eval_guard,
    _eval_runtime_fingerprint,
    _match_cached_coopt_arm as _match_cached_coopt_arm,
    _norm_eval_ref,
    _parse_guard_plugins,
    _referenced_coopt_step as _referenced_coopt_step,
    _resolve_eval_candidate as _resolve_eval_candidate,
    _resolve_nonempty_split,
    _run_harness_eval_rollouts as _run_harness_eval_rollouts,
    _step_input_refs as _step_input_refs,
    run_eval_harness as run_eval_harness,
)
from actuator.recipes.blocks.train_step import execute_training_step
from actuator.recipes.pipeline.runtime import StepRunState
from actuator.recipes.pipeline.types import EXIT_OK, FlowError, _write_json_atomic
from actuator.recipes.pipeline.validate import _compile_pipeline_step_recipe
from actuator.recipes.pipeline.vllm_client import (
    _LORA_NAME_RE,
    _bootstrap_editable_surface,
    _build_floor_guard_for_step,
    _cfg_opt_pos_int,
    _cfg_pos_float,
    _cfg_pos_int,
    _is_local_lora_adapter_dir,
    _registered_model_name,
    _release_cuda_cache_if_loaded,
    _resolve_reflection_lm_config,
    _scoped_guard_proxy,
    _unload_lora_prefix,
    _wake_vllm_server,
)
from actuator.recipes.stages import StepSpec


def _build_editable_and_floor(
    step: StepSpec, step_dir: Path, split_in: Any, tdirs: Mapping[str, Path]
) -> tuple[tuple[str, ...], Path, tuple[str, ...]]:
    from actuator.harness.contracts import DEFAULT_EDITABLE_ALLOWLIST

    allow = tuple(
        step.config.get("editable_paths")
        or step.config.get("allowlisted_paths")
        or DEFAULT_EDITABLE_ALLOWLIST
    )
    root = (
        Path(str(step.config["editable_root"])).expanduser().resolve()
        if step.config.get("editable_root")
        else _bootstrap_editable_surface(step_dir, allow)
    )
    if step.config.get("readonly_floor_paths"):
        return allow, root, tuple(str(p) for p in step.config["readonly_floor_paths"])
    floor_split = step_dir / "floor_split.json"
    _write_json_atomic(floor_split, split_in.to_dict())
    ver_dirs = [
        str((tdirs[tid] / "tests") if (tdirs[tid] / "tests").is_dir() else tdirs[tid])
        for tid in (*split_in.train_ids, *split_in.dev_ids, *split_in.test_ids)
        if tid in tdirs
    ]
    return allow, root, tuple(dict.fromkeys([str(floor_split), *ver_dirs]))


def _make_refine_config(
    step: StepSpec,
    state: StepRunState,
    *,
    engine: str,
    budget_key: str,
    default_budget: int,
    default_iters: int,
    seed: int,
    alpha: float | None = None,
) -> Any:
    from actuator.harness.refine import (
        DEFAULT_SKILL_MAX_TOKENS,
        DEFAULT_SKILL_MIN_TOKENS,
        RefineConfig,
    )

    raw_b = step.config.get("model_param_billions")
    kw: dict[str, Any] = {
        "engine": "skillopt" if engine == "skillopt" else "gepa",
        "model_param_billions": float(raw_b) if raw_b is not None else None,
        "enable_gepa_merge": step.config.get("enable_merge"),
        "max_rollout_calls": _cfg_pos_int(step.config, budget_key, default_budget),
        "max_reflection_calls": _cfg_pos_int(step.config, "max_reflection_calls", 20),
        "max_wall_seconds": _cfg_pos_float(step.config, "max_wall_seconds", 1800.0),
        "max_iterations": _cfg_pos_int(step.config, "max_iterations", default_iters),
        "k_dev_attempts": _cfg_pos_int(step.config, "k_dev_attempts", 3),
        "k_train_attempts": _cfg_pos_int(step.config, "k_train_attempts", 1),
        "baseline_noise_repeats": _cfg_pos_int(step.config, "baseline_noise_repeats", 2),
        "max_dev_tasks": _cfg_opt_pos_int(step.config, "max_dev_tasks"),
        "min_noise_floor": float(step.config.get("min_noise_floor", 0.0)),
        "skill_min_tokens": int(step.config.get("skill_min_tokens", DEFAULT_SKILL_MIN_TOKENS)),
        "skill_max_tokens": int(step.config.get("skill_token_budget", DEFAULT_SKILL_MAX_TOKENS)),
        "seed": seed,
        "reflection_lm": _resolve_reflection_lm_config(
            step.config,
            reflection_model=state.reflection_model,
            reflection_api_base=state.reflection_api_base,
        ),
        "require_statistical_significance": bool(
            step.config.get("require_statistical_significance", True)
        ),
        "require_execution_evidence": bool(step.config.get("require_execution_evidence", False)),
        "scheduler_mode": str(step.config.get("scheduler_mode") or "standard"),
        "fork_branches": int(step.config.get("fork_branches", 2)),
        "fork_checkpoints": tuple(
            float(x) for x in (step.config.get("fork_checkpoints") or (0.33, 0.66))
        ),
    }
    if alpha is not None:
        kw["alpha"] = alpha
    return RefineConfig(**kw)


def run_harness_refine(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.harness.contracts import HarnessSurface
    from actuator.harness.refine import refine_harness

    split_in = _resolve_nonempty_split(state, step, need_dev=True)
    tdirs = state.get_task_dirs(split_in.dataset)
    allow, ed_root, floor_paths = _build_editable_and_floor(step, step_dir, split_in, tdirs)
    surface = HarnessSurface(
        editable_root=ed_root, allowlisted_paths=allow, readonly_floor_paths=floor_paths
    )
    bkey = (
        "rollout_budget" if step.config.get("rollout_budget") is not None else "max_rollout_calls"
    )
    r_cfg = _make_refine_config(
        step,
        state,
        engine=str(step.config.get("engine") or "gepa"),
        budget_key=bkey,
        default_budget=120,
        default_iters=6,
        seed=state.pipeline.run.seed,
    )
    target = state.harness_targets_for(
        step, split_in.dataset, reasoning_effort=state.pipeline_effort
    )[0]
    runner = state.runner_for(
        step, step_dir, [tdirs[t] for t in (*split_in.train_ids, *split_in.dev_ids) if t in tdirs]
    )
    eff_url = state.llm_url_for(step)
    model_name = str(state.pipeline.model or target.model or "")
    if state.managed_vllm_base is not None:
        _wake_vllm_server(state.managed_vllm_base, sleep_level=state.pipeline_sleep_level)
    with _scoped_guard_proxy(
        eff_url,
        enabled=bool(step.config.get("guard")),
        explicit_guard_url=state.guard_url,
        live=state.live_guard_eligible,
        plugins=_parse_guard_plugins(step),
    ) as (g_url, g_srv):
        floor = _build_floor_guard_for_step(
            surface=surface,
            task_dirs=tdirs,
            split=split_in,
            hygiene_runner=state.hygiene_runner,
            rollout_runner=runner,
            target=target,
            llm_url=eff_url,
            model_name=model_name,
            guard_url=g_url,
            guard_server=g_srv,
            seed=state.pipeline.run.seed,
        )
        patch = refine_harness(
            config=r_cfg,
            surface=surface,
            target=target,
            split=split_in,
            task_dirs=tdirs,
            rollout_runner=runner,
            semantic_floor=floor,
            out_dir=step_dir,
            llm_url=eff_url,
            model_name=model_name,
            guard_url=g_url,
            proposer_fn=state.proposer_fn,
            reflection_lm_fn=state.reflection_lm_fn,
        )
    state.latest_harness_patch = patch
    state.artifacts[(step.id, "harness_patch")] = patch.patch_dir
    state.objects[(step.id, "harness_patch")] = patch
    state.complete_step(
        step,
        step_dir,
        artifact_kind="harness_patch",
        artifact_path=patch.patch_dir,
        metrics={
            **patch.to_dict(),
            "max_concurrent_containers": state.rollout_concurrency.get(step.id),
            "reasoning_effort": state.pipeline_effort,
        },
        stage_status="promoted" if patch.promoted else "unchanged",
        detail=patch.reason,
    )


def _coopt_rollouts_from_receipt(
    res: Any, phase_recipe: Any, step: StepSpec, budget_steps: int
) -> tuple[float | None, int]:
    train_sig = None
    rollouts_used = 0
    n_gen = max(
        1,
        int(
            phase_recipe.trainer_args.get("num_generations")
            or step.config.get("num_generations")
            or 4
        ),
    )
    if isinstance(res.receipt, Mapping):
        tr = (
            res.receipt.get("training")
            if isinstance(res.receipt.get("training"), Mapping)
            else None
        )
        if tr is not None:
            rw = tr.get("reward")
            if (
                (isinstance(rw, (int, float)))
                and (not isinstance(rw, bool))
                and (math.isfinite(float(rw)))
            ):
                train_sig = float(rw)
        gh = (tr.get("grpo_health") if tr else None) or res.receipt.get("grpo_health")
        if isinstance(gh, Mapping):
            raw_tot = (
                gh.get("total_rollouts")
                if gh.get("total_rollouts") is not None
                else (gh.get("cumulative") or {}).get("episodes")
                if isinstance(gh.get("cumulative"), Mapping)
                else None
            )
            if (
                isinstance(raw_tot, (int, float))
                and not isinstance(raw_tot, bool)
                and int(raw_tot) > 0
            ):
                rollouts_used = int(raw_tot)
        if rollouts_used <= 0:
            traded = (
                res.receipt.get("traded") if isinstance(res.receipt.get("traded"), Mapping) else {}
            )
            steps_run = next(
                (
                    int(v)
                    for v in (
                        traded.get("steps_run"),
                        tr.get("steps") if tr else None,
                        tr.get("global_step") if tr else None,
                    )
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and int(v) > 0
                ),
                max(1, int(budget_steps)),
            )
            rollouts_used = steps_run * n_gen
    else:
        rollouts_used = max(1, int(budget_steps)) * n_gen
    return train_sig, rollouts_used


def _execute_coopt_step(
    state: StepRunState, step: StepSpec, step_dir: Path, ctx: Mapping[str, Any]
) -> tuple[Any, dict[str, list[Any]], int]:
    from actuator.eval.harness_verdict import arm_efficiency
    from actuator.eval.stats import ALPHA
    from actuator.harness.contracts import HarnessSurface, RolloutRequest
    from actuator.harness.coopt import CooptConfig, run_alternating_coopt
    from actuator.harness.refine import (
        BudgetLedger,
        check_infra_failures,
        is_scored_rollout,
        refine_harness,
    )

    loaded = state.pipeline
    split_in = ctx["split_in"]
    tdirs = ctx["tdirs"]
    runner = ctx["runner"]
    target = ctx["target"]
    eff_url = ctx["effective_url"]
    sleep_lvl = int(step.config.get("vllm_sleep_level") or 1)
    step_alpha = float(step.config.get("alpha", ALPHA))
    captured: dict[str, list[Any]] = {}
    k_test = int(step.config.get("k_test_attempts", 3))
    dev_counter = [0]

    class _StageRunner:
        def run_weight_step(
            self,
            *,
            step_id: str,
            model_or_adapter: str,
            train_task_ids: Sequence[str],
            harness_patch_dir: Path | None,
            budget_steps: int,
            out_dir: Path,
        ) -> dict[str, Any]:
            if not train_task_ids:
                raise FlowError(f"Co-opt weight step {step_id!r} received empty train_task_ids.")
            init_ad = _is_local_lora_adapter_dir(model_or_adapter)
            h_slug = (
                _LORA_NAME_RE.sub("-", str(target.name or "harness")).strip("-")[:14] or "harness"
            )
            l_slug = _LORA_NAME_RE.sub("-", str(step_id or "leg")).strip("-")[:20] or "leg"
            lora_name = (
                f"actuator-{h_slug}-{l_slug}-"
                f"{hashlib.sha256(f'{loaded.run.id}:{step_id}'.encode()).hexdigest()[:6]}"
            )
            raw_ds = str(target.dataset or "").strip()
            synth_d = (
                Path(raw_ds.removeprefix("local:").strip())
                if raw_ds.startswith("local:")
                else (
                    Path(raw_ds.removeprefix("harbor:").strip())
                    if raw_ds.startswith("harbor:")
                    and Path(raw_ds.removeprefix("harbor:").strip()).is_dir()
                    else None
                )
            )
            phase_r = _compile_pipeline_step_recipe(
                loaded,
                step,
                parent_out=out_dir,
                task_ids=tuple(train_task_ids),
                harness_patch_dir=harness_patch_dir,
                init_adapter_path=str(init_ad) if init_ad else None,
                model_override=ctx["model_override"],
                run_id_override=f"{loaded.run.id}-{step_id}",
                vllm_lora_name_override=lora_name,
                synthesized_tasks_dir=synth_d,
            )
            phase_r = phase_r.model_copy(
                update={
                    "budget": phase_r.budget.model_copy(update={"steps": budget_steps})
                    if phase_r.budget
                    else phase_r.budget
                }
            )
            p_sleep = int(phase_r.transform.vllm_sleep_level or sleep_lvl)
            try:
                res = execute_training_step(
                    phase_r,
                    out_dir,
                    step_executor=state.step_executor,
                    shared_vllm_url=state.managed_vllm_base,
                    gpus=state.gpus,
                    verbose=state.verbose,
                )
            finally:
                if state.step_executor is None and state.managed_vllm_base:
                    _release_cuda_cache_if_loaded()
                    _wake_vllm_server(state.managed_vllm_base, sleep_level=p_sleep)
                    _unload_lora_prefix(state.managed_vllm_base, f"{lora_name}-v")
            if (
                res.exit_code != EXIT_OK
                or res.artifact_path is None
                or not Path(res.artifact_path).exists()
            ):
                raise FlowError(
                    (
                        f"Co-opt weight step {step_id!r} failed (rc={res.exit_code}, artifact="
                        f"{res.artifact_path!r})."
                    )
                )
            sig, rollouts = _coopt_rollouts_from_receipt(res, phase_r, step, budget_steps)
            return {
                "adapter_path": str(res.artifact_path),
                "train_signal": sig,
                "rollouts_used": rollouts,
                "reason": res.verdict,
            }

    def _refiner(
        *,
        cycle: int,
        model_or_adapter: str,
        current_patch_dir: Path | None,
        split: Any,
        engine: str,
        out_dir: Path,
        ledger: Any,
    ) -> Any:
        if state.managed_vllm_base:
            _wake_vllm_server(state.managed_vllm_base, sleep_level=sleep_lvl)
        surf = HarnessSurface(
            editable_root=current_patch_dir
            if (current_patch_dir and current_patch_dir.is_dir())
            else ctx["base_surface"],
            allowlisted_paths=ctx["allowlisted"],
            readonly_floor_paths=ctx["floor_paths"],
        )
        bkey = next(
            (
                k
                for k in ("harness_rollout_budget_per_cycle", "rollout_budget", "max_rollout_calls")
                if step.config.get(k) is not None
            ),
            "harness_rollout_budget_per_cycle",
        )
        r_cfg = _make_refine_config(
            step,
            state,
            engine=engine,
            budget_key=bkey,
            default_budget=80,
            default_iters=4,
            seed=loaded.run.seed + cycle * 101,
            alpha=step_alpha,
        )
        c_ledger = BudgetLedger(
            max_rollout_calls=r_cfg.max_rollout_calls,
            max_reflection_calls=r_cfg.max_reflection_calls,
            max_wall_seconds=r_cfg.max_wall_seconds,
        )
        try:
            with _registered_model_name(
                eff_url,
                model_or_adapter,
                register_live=state.register_live_loras,
                prefix=f"coopt-c{cycle}",
            ) as served:
                floor = _build_floor_guard_for_step(
                    surface=surf,
                    task_dirs=tdirs,
                    split=split,
                    hygiene_runner=state.hygiene_runner,
                    rollout_runner=runner,
                    target=target,
                    llm_url=eff_url,
                    model_name=served,
                    guard_url=ctx["guard_url"],
                    guard_server=ctx["guard_server"],
                    seed=loaded.run.seed + cycle * 101,
                )
                return refine_harness(
                    config=r_cfg,
                    surface=surf,
                    target=target,
                    split=split,
                    task_dirs=tdirs,
                    rollout_runner=runner,
                    semantic_floor=floor,
                    out_dir=out_dir,
                    llm_url=eff_url,
                    model_name=served,
                    guard_url=ctx["guard_url"],
                    ledger=c_ledger,
                    proposer_fn=state.proposer_fn,
                    reflection_lm_fn=state.reflection_lm_fn,
                )
        finally:
            if ledger is not None and c_ledger.rollout_calls:
                ledger.consume_rollouts(c_ledger.rollout_calls)

    def _per_task_means(outcomes: Sequence[Any]) -> dict[str, float]:
        per_t: dict[str, list[float]] = {}
        for r in outcomes:
            if is_scored_rollout(r):
                per_t.setdefault(r.task_id, []).append(float(r.correctness))
        return {tid: math.fsum(v) / len(v) for tid, v in per_t.items()}

    def _final_eval(
        frozen_arms: Sequence[Any], test_ids: tuple[str, ...]
    ) -> dict[str, dict[str, Any]]:
        if state.managed_vllm_base:
            _wake_vllm_server(state.managed_vllm_base, sleep_level=sleep_lvl)
        scores = {}
        scored_as = {}
        for a_i, arm in enumerate(frozen_arms):
            skey = (
                str(arm.model_or_adapter),
                str(Path(arm.harness_patch_dir).resolve()) if arm.harness_patch_dir else None,
            )
            twin = scored_as.get(skey)
            if twin is not None:
                captured[arm.arm_name], scores[arm.arm_name] = (
                    captured[twin],
                    {**scores[twin], "same_as": twin},
                )
                continue
            with _registered_model_name(
                eff_url,
                arm.model_or_adapter,
                register_live=state.register_live_loras,
                prefix=f"coopt-arm{a_i}",
            ) as served:
                reqs = [
                    RolloutRequest(
                        task_id=tid,
                        task_dir=tdirs[tid],
                        harness=target,
                        llm_url=eff_url,
                        model_name=served,
                        group_id=f"coopt_test:{arm.arm_name}:{tid}",
                        attempt_idx=att,
                        harness_patch_dir=arm.harness_patch_dir,
                        guard_url=ctx["guard_url"],
                        seed=loaded.run.seed + a_i * 10007 + t_i * 101 + att,
                        capture_tokens=False,
                    )
                    for t_i, tid in enumerate(test_ids)
                    for att in range(k_test)
                ]
                outcomes = list(runner.run_rollouts(reqs))
            check_infra_failures(
                outcomes, what=f"scoring the {arm.arm_name} version on the held-back tasks"
            )
            captured[arm.arm_name] = outcomes
            per_t = _per_task_means(outcomes)
            eff = arm_efficiency(outcomes)
            scores[arm.arm_name] = {
                "per_task_scores": per_t,
                "n_rollouts": len(outcomes),
                "infra_errors": int(eff["n_unscored"]),
                "unscored_task_ids": sorted(set(test_ids) - set(per_t)),
                "efficiency": eff,
            }
            scored_as[skey] = arm.arm_name
        return scores

    def _dev_eval(
        model_or_ad: str, patch_dir: Path | None, dev_ids: tuple[str, ...]
    ) -> dict[str, float]:
        dev_counter[0] += 1
        c = dev_counter[0]
        if state.managed_vllm_base:
            _wake_vllm_server(state.managed_vllm_base, sleep_level=sleep_lvl)
        k_dev = max(1, int(step.config.get("k_dev_attempts", 3)))
        with _registered_model_name(
            eff_url, model_or_ad, register_live=state.register_live_loras, prefix=f"coopt-wdev-{c}"
        ) as served:
            reqs = [
                RolloutRequest(
                    task_id=tid,
                    task_dir=tdirs[tid],
                    harness=target,
                    llm_url=eff_url,
                    model_name=served,
                    group_id=f"coopt_wdev:{c}:{tid}",
                    attempt_idx=att,
                    harness_patch_dir=patch_dir,
                    guard_url=ctx["guard_url"],
                    seed=loaded.run.seed + c * 10007 + t_i * 101 + att,
                    capture_tokens=False,
                )
                for t_i, tid in enumerate(dev_ids)
                for att in range(k_dev)
            ]
            outcomes = list(runner.run_rollouts(reqs))
        check_infra_failures(outcomes, what="evaluating co-opt weight candidate on tuning tasks")
        return _per_task_means(outcomes)

    w_steps = int(step.config.get("weight_steps_per_cycle", 50))
    if "patience" in step.config:
        patience = int(step.config["patience"])
    elif "switch_patience_steps" in step.config:
        sw = int(step.config["switch_patience_steps"])
        if sw <= 0:
            raise FlowError(
                f"Step {step.id!r} (coopt) requires switch_patience_steps > 0, got {sw}."
            )
        patience = max(1, math.ceil(sw / max(1, w_steps)))
    else:
        patience = 2
    c_cfg = CooptConfig(
        schedule=step.config.get("schedule", "alternating"),
        max_cycles=int(step.config.get("cycles", step.config.get("max_cycles", 2))),
        harness_engine="skillopt"
        if str(step.config.get("harness_engine") or "gepa") == "skillopt"
        else "gepa",
        patience=patience,
        weight_steps_per_cycle=w_steps,
        run_interaction_arm=bool(
            step.config.get(
                "evaluate_interaction_grid", step.config.get("run_interaction_arm", True)
            )
        ),
        run_matched_budget_arm=bool(step.config.get("run_matched_budget_arm", False)),
        min_train_improvement=float(step.config.get("min_train_improvement", 1e-4)),
        alpha=step_alpha,
        gate_weight_promotion=bool(step.config.get("gate_weight_promotion", False)),
        weight_promotion_noise_floor=float(step.config.get("weight_promotion_noise_floor", 0.0)),
        weight_promotion_require_improvement=bool(
            step.config.get("weight_promotion_require_improvement", False)
        ),
    )
    report = run_alternating_coopt(
        config=c_cfg,
        base_model=ctx["base_model_name"],
        split=split_in,
        stage_runner=_StageRunner(),
        harness_refiner=_refiner,
        final_test_evaluator=_final_eval,
        out_dir=step_dir,
        ledger=BudgetLedger(),
        weight_dev_evaluator=_dev_eval if c_cfg.gate_weight_promotion else None,
    )
    return report, captured, k_test


def run_coopt(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.harness.contracts import harness_training_reasoning_effort, reasoning_setting

    split_in = _resolve_nonempty_split(state, step, need_dev=True)
    tdirs = state.get_task_dirs(split_in.dataset)
    runner = state.runner_for(step, step_dir, list(tdirs.values()))
    raw_ds = str(split_in.dataset or "").strip()
    synth_d = state.synthesized_tasks_dir or (
        Path(raw_ds.removeprefix("local:").strip())
        if raw_ds.startswith("local:")
        else (
            Path(raw_ds.removeprefix("harbor:").strip())
            if raw_ds.startswith("harbor:")
            and Path(raw_ds.removeprefix("harbor:").strip()).is_dir()
            else None
        )
    )
    m_ov, _ = state.resolve_training_model_override(step)
    if (
        m_ov is not None
        and state.pipeline_ctx.latest_16bit_model_path is not None
        and Path(str(m_ov)) == state.pipeline_ctx.latest_16bit_model_path
    ):
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (coopt) cannot rebase onto an intermediate merged "
                "checkpoint inside one pipeline."
            ),
            code="merge_base_before_coopt",
            facts={"coopt_step": step.id},
        )
    effort = (
        harness_training_reasoning_effort(
            _compile_pipeline_step_recipe(
                state.pipeline,
                step,
                parent_out=state.run_dir,
                model_override=m_ov,
                synthesized_tasks_dir=synth_d,
            )
        )
        if step.recipe
        else None
    )
    state.trained_reasoning_by_step[step.id] = reasoning_setting(effort)
    target = state.harness_targets_for(step, split_in.dataset, reasoning_effort=effort)[0]
    eff_url = state.llm_url_for(step)
    base_model = str(
        m_ov
        or step.config.get("model")
        or (step.recipe.get("model") if isinstance(step.recipe, Mapping) else None)
        or state.pipeline.model
        or target.model
        or "base"
    )
    state.pipeline_ctx.capture_initial_baseline(base_model)
    allow, base_surf, floor_paths = _build_editable_and_floor(step, step_dir, split_in, tdirs)
    if state.managed_vllm_base is not None:
        _wake_vllm_server(state.managed_vllm_base, sleep_level=state.pipeline_sleep_level)
    guard_on = bool(step.config.get("guard"))
    guard_plugins = _parse_guard_plugins(step)
    with _scoped_guard_proxy(
        eff_url,
        enabled=guard_on,
        explicit_guard_url=state.guard_url,
        live=state.live_guard_eligible,
        plugins=guard_plugins,
    ) as (g_url, g_srv):
        report, arm_rollouts, k_test = _execute_coopt_step(
            state,
            step,
            step_dir,
            {
                "split_in": split_in,
                "tdirs": tdirs,
                "runner": runner,
                "target": target,
                "effective_url": eff_url,
                "base_model_name": base_model,
                "allowlisted": allow,
                "base_surface": base_surf,
                "floor_paths": floor_paths,
                "guard_url": g_url,
                "guard_server": g_srv,
                "model_override": m_ov,
            },
        )
    state.latest_coopt_report = report
    state.coopt_test_rollouts = arm_rollouts
    state.coopt_test_k = k_test
    state.coopt_test_effort = effort
    state.coopt_reports_by_step[step.id], state.coopt_test_rollouts_by_step[step.id] = (
        report,
        arm_rollouts,
    )
    state.coopt_eval_meta = {
        "producer_step_id": step.id,
        "dataset": str(split_in.dataset),
        "harness_name": str(target.name),
        "split_digests": {str(k): str(v) for k, v in (split_in.split_digests or {}).items()},
        "test_ids": [str(t) for t in split_in.test_ids],
        "guard": guard_on,
        "guard_plugins": list(guard_plugins),
        "base_model": _norm_eval_ref(base_model) or str(base_model),
        "k": int(k_test),
        "effort": effort,
        "adapter_path": _norm_eval_ref(report.adapter_path),
        "harness_patch_dir": _norm_eval_ref(report.harness_patch.patch_dir)
        if (report.harness_patch is not None and getattr(report.harness_patch, "promoted", True))
        else None,
        "arm_specs": {
            str(n): {
                "model_or_adapter": _norm_eval_ref(a.model_or_adapter),
                "harness_patch_dir": _norm_eval_ref(a.harness_patch_dir),
            }
            for n, a in report.arms.items()
        },
        "target_fingerprint": _eval_runtime_fingerprint(
            target, step, state, guard=guard_on, guard_plugins=guard_plugins
        ),
    }
    state.coopt_eval_metas[step.id] = state.coopt_eval_meta
    state.test_reads += max(0, int(report.test_reads))
    eff_acl = str(
        step.config.get("target_acl_scope")
        or step.config.get("output_acl_scope")
        or state.pipeline.effective_acl_scope(step)
    )
    if report.adapter_path is not None:
        state.record_weight_artifact(
            step, report.adapter_path, "adapter", acl_scope=eff_acl, training_run_dir=step_dir
        )
    if report.harness_patch is not None:
        state.latest_harness_patch = report.harness_patch
        state.artifacts[(step.id, "harness_patch")] = report.harness_patch.patch_dir
        state.objects[(step.id, "harness_patch")] = report.harness_patch
    state.complete_step(
        step,
        step_dir,
        artifact_kind="bundle" if (report.adapter_path and report.harness_patch) else "adapter",
        artifact_path=step_dir / "coopt_report.json",
        metrics={
            **report.attribution.to_dict(),
            "max_concurrent_containers": state.rollout_concurrency.get(step.id),
        },
        detail=f"{report.cycles_completed} cycle(s), {report.stopped_reason}",
    )

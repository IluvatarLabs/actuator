"""Unified GEPA and online SkillOpt search loops and shared candidate-evaluation helpers."""

from __future__ import annotations

import collections
import importlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from actuator.errors import ActuatorRefusal, install_command
from actuator.harness._refine_runtime import (
    _UNSCORED_RETRIES,
    BudgetExhaustedError,
    DevPromotionDecision,
    IsolatedCandidateWorkspace,
    RolloutInfraFailure,
    _apply_skill_proposal,
    _candidate_digest,
    _extract_json_fallback,
    _infra_cause,
    _load_skillopt_primitives,
    apply_forgetting_reset,
    estimate_token_count,
    evaluate_dev_promotion,
    should_enable_gepa_merge,
    should_fork_at_progress,
    verify_candidate_execution_evidence,
)
from actuator.harness._refine_search_helpers import (
    _build_guarded_reflection_lm,
    _build_skillopt_prompt,
    _check_candidate_grader_leaks,
    _check_floor_cached,
    _closest_parent_candidate,
    _eval_tasks_ctx,
    _format_rollout_feedback,
    _gepa_offline_fork as _gepa_offline_fork,
    _record_rollout_token_usage,
    _record_sim_dev_outcome,
    _run_gepa_offline,
    _sanitize_proposal as _sanitize_proposal,
    _SearchContext,
    _skillopt_fork_checkpoint,
    _validate_skill_path,
)
from actuator.harness.contracts import RolloutResult, SemanticFloorResult
from actuator.harness.semantic_floor import SemanticFloorViolation, is_path_allowlisted


def _run_gepa_search_ctx(
    ctx: _SearchContext,
    *,
    collected_train_traces: list[RolloutResult] | None = None,
    candidate_prev_files: dict[str, tuple[dict[str, str], int]] | None = None,
) -> list[dict[str, str]]:
    """Run GEPA candidate search lazily via ``gepa.optimize_anything`` (zero ``litellm``)."""
    from actuator.harness.grader_guards import (
        GraderLeakError,
        assert_no_grader_verdicts_in_text,
        redact_grader_verdict_tokens,
    )

    floor_cache: dict[str, SemanticFloorResult] = {}
    train_sink = collected_train_traces if collected_train_traces is not None else []
    prev_sink = candidate_prev_files if candidate_prev_files is not None else {}
    try:
        gepa_mod = importlib.import_module("gepa.optimize_anything")
    except ModuleNotFoundError:
        if ctx.proposer_fn is None:
            raise ActuatorRefusal(
                (
                    "GEPA harness refinement requires the optional 'optimize' add-on. "
                    f"Install it with: {install_command('optimize')}"
                ),
                code="addon_missing",
                facts={"addon": "optimize", "engine": "gepa"},
                remedies=({"command": install_command("optimize")},),
            )
        return _run_gepa_offline(
            ctx, floor_cache=floor_cache, train_trace_sink=train_sink, prev_files_sink=prev_sink
        )

    reserve_dev = len(ctx.split.dev_ids) * ctx.config.k_dev_attempts
    rem_r = ctx.ledger.remaining_rollouts()
    if ctx.ledger.exhausted() or (
        rem_r is not None and rem_r < reserve_dev + ctx.config.k_train_attempts
    ):
        return []

    fatal: list[BaseException] = []
    lm_callable = _build_guarded_reflection_lm(
        ctx, context_label="gepa_reflection_prompt", fatal=fatal, allow_unused=True
    )
    allowed_ids = set(ctx.split.train_ids) | set(ctx.split.dev_ids)
    train_ids_set = set(ctx.split.train_ids)
    test_ids_set = set(ctx.split.test_ids)
    seen_cands = [dict(ctx.seed_texts)]
    seen_digs = {_candidate_digest(ctx.seed_texts)}
    state = {"prop_iter": 0, "eval_n": 0}

    wrapped_proposer = None
    if ctx.proposer_fn is not None:
        raw_prop = ctx.proposer_fn

        def _wrapped_proposer(
            candidate: dict[str, str],
            reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
            components_to_update: list[str],
        ) -> dict[str, str]:
            if fatal:
                raise fatal[0]
            try:
                assert_no_grader_verdicts_in_text(
                    json.dumps(reflective_dataset, default=str),
                    split=ctx.split,
                    context="gepa_proposer_dataset",
                )
            except GraderLeakError as exc:
                fatal.append(exc)
                raise
            ctx.ledger.consume_reflection(1)
            proposed = raw_prop(candidate, reflective_dataset, components_to_update)
            if not isinstance(proposed, Mapping):
                return {}
            out: dict[str, str] = {}
            for k, v in proposed.items():
                if not is_path_allowlisted(k, ctx.surface.allowlisted_paths):
                    raise SemanticFloorViolation(
                        f"GEPA proposer attempted to edit non-allowlisted file {k!r}."
                    )
                out[k] = str(v)
            if out:
                child = {**candidate, **out}
                cdig = _candidate_digest(child)
                if cdig not in prev_sink:
                    prev_sink[cdig] = (dict(candidate), state["prop_iter"])
                    state["prop_iter"] += 1
            return out

        wrapped_proposer = _wrapped_proposer

    def _gepa_evaluator(candidate: dict[str, str], example: Any) -> tuple[float, dict[str, Any]]:
        tid = str(example)
        if tid in test_ids_set or tid not in allowed_ids:
            raise ValueError(f"GEPA evaluator refused out-of-split task_id={tid!r}")
        if fatal:
            return 0.0, {"Feedback": "stopped: the run failed"}
        if candidate == ctx.seed_texts and tid in ctx.incumbent_dev_scores:
            return float(ctx.incumbent_dev_scores[tid]), {
                "Feedback": "baseline cached dev score",
                "semantic_floor_passed": True,
            }
        if ctx.ledger.exhausted():
            return 0.0, {"Feedback": "budget exhausted or reserved for final dev gate"}
        r = ctx.ledger.remaining_rollouts()
        if r is not None and r < reserve_dev + ctx.config.k_train_attempts:
            return 0.0, {"Feedback": "budget exhausted or reserved for final dev gate"}
        cdig = _candidate_digest(candidate)
        if candidate != ctx.seed_texts:
            ok, reason = _check_candidate_grader_leaks(candidate, split=ctx.split)
            if not ok:
                return 0.0, {
                    "Feedback": redact_grader_verdict_tokens(reason, split=ctx.split),
                    "semantic_floor_passed": False,
                }
            if cdig not in prev_sink:
                prev_sink[cdig] = (
                    _closest_parent_candidate(seen_cands, ctx.seed_texts, candidate),
                    state["prop_iter"],
                )
                state["prop_iter"] += 1
        fl = _check_floor_cached(ctx, candidate, floor_cache)
        if not fl.passed:
            return 0.0, {
                "Feedback": (
                    "Rejected by Behavioral Semantic Floor: "
                    f"{redact_grader_verdict_tokens(fl.reason, split=ctx.split)}"
                ),
                "semantic_floor_passed": False,
            }
        if cdig not in seen_digs:
            seen_digs.add(cdig)
            seen_cands.append(dict(candidate))

        tries: list[RolloutResult] = []
        for retry in range(1 + _UNSCORED_RETRIES):
            if retry > 0:
                r = ctx.ledger.remaining_rollouts()
                if r is not None and r < reserve_dev + ctx.config.k_train_attempts:
                    return 0.0, {"Feedback": "reserved remaining rollout budget for final dev gate"}
            state["eval_n"] += 1
            try:
                with IsolatedCandidateWorkspace(
                    ctx.surface, candidate, staging_parent=ctx.staging_parent
                ) as stg:
                    scores, results = _eval_tasks_ctx(
                        ctx,
                        [tid],
                        k_attempts=ctx.config.k_train_attempts,
                        harness_patch_dir=stg,
                        seed_base=ctx.config.seed + state["eval_n"] * 97,
                        group_prefix=f"gepa_eval_{state['eval_n']}",
                        what="trying harness changes",
                    )
            except BudgetExhaustedError as exc:
                return 0.0, {"Feedback": f"budget exhausted: {exc}"}
            except RolloutInfraFailure as exc:
                fatal.append(exc)
                return 0.0, {"Feedback": "stopped: too many rollouts failed on this computer"}
            tries.extend(results)
            if ctx.token_account is not None:
                _record_rollout_token_usage(ctx.token_account, results, category="selection")
            if tid in train_ids_set and candidate == ctx.seed_texts:
                train_sink.extend(results)
            if tid in scores:
                return scores[tid], {
                    "Feedback": _format_rollout_feedback(results, split=ctx.split),
                    "semantic_floor_passed": True,
                }
        causes = collections.Counter(_infra_cause(r.infra_error or "no score") for r in tries)
        fatal.append(
            RolloutInfraFailure(
                (
                    f"Task {tid} could not be scored on this computer in {len(tries)} tries ("
                    f"{'; '.join(c for c, _ in causes.most_common(2))}). Fix the cause and "
                    "run again."
                ),
                code="refused",
                facts={"task_id": tid, "tries": len(tries)},
            )
        )
        return 0.0, {"Feedback": "stopped: a task could not be scored on this computer"}

    def _stopper(_state: Any) -> bool:
        rem = ctx.ledger.remaining_rollouts()
        return (
            bool(fatal)
            or ctx.ledger.exhausted()
            or (rem is not None and rem < reserve_dev + ctx.config.k_train_attempts)
        )

    max_calls = (
        max(1, (rem_r - reserve_dev) // max(1, ctx.config.k_train_attempts))
        if rem_r is not None
        else max(1, ctx.config.max_rollout_calls)
    )
    use_merge = should_enable_gepa_merge(
        ctx.config.model_param_billions, ctx.config.enable_gepa_merge
    )
    gepa_cfg = gepa_mod.GEPAConfig(
        engine=gepa_mod.EngineConfig(
            max_metric_calls=max_calls,
            max_candidate_proposals=ctx.config.max_iterations,
            parallel=False,
            seed=ctx.config.seed,
            raise_on_exception=False,
            display_progress_bar=False,
            use_cloudpickle=False,
        ),
        reflection=gepa_mod.ReflectionConfig(
            reflection_minibatch_size=min(ctx.config.minibatch_size, len(ctx.split.train_ids)),
            reflection_lm=lm_callable,
            custom_candidate_proposer=wrapped_proposer,
        ),
        merge=gepa_mod.MergeConfig() if use_merge else None,
        stop_callbacks=[_stopper],
    )
    gepa_res = gepa_mod.optimize_anything(
        seed_candidate=dict(ctx.seed_texts),
        evaluator=_gepa_evaluator,
        dataset=list(ctx.split.train_ids),
        valset=list(ctx.split.dev_ids),
        objective=ctx.config.objective,
        background=ctx.config.background,
        config=gepa_cfg,
    )
    if fatal:
        raise fatal[0]

    gepa_parents = getattr(gepa_res, "parents", None)
    scored: list[tuple[float, dict[str, str]]] = []
    for idx, cand in enumerate(gepa_res.candidates):
        if not isinstance(cand, dict) or cand == ctx.seed_texts:
            continue
        if isinstance(gepa_parents, Sequence) and idx < len(gepa_parents):
            rp = gepa_parents[idx]
            p_idx = (
                next(
                    (p for p in rp if isinstance(p, int) and 0 <= p < len(gepa_res.candidates)),
                    None,
                )
                if isinstance(rp, Sequence)
                else (rp if isinstance(rp, int) and 0 <= rp < len(gepa_res.candidates) else None)
            )
            if p_idx is not None and isinstance(gepa_res.candidates[p_idx], dict):
                cdig = _candidate_digest(cand)
                prev_sink[cdig] = (
                    dict(gepa_res.candidates[p_idx]),
                    prev_sink[cdig][1] if cdig in prev_sink else max(0, idx - 1),
                )
        scored.append(
            (
                float(gepa_res.val_aggregate_scores[idx])
                if idx < len(gepa_res.val_aggregate_scores)
                else 0.0,
                dict(cand),
            )
        )
    scored.sort(key=lambda item: item[0], reverse=True)
    return [c for _, c in scored]


def _run_skillopt_search_ctx(
    ctx: _SearchContext,
) -> tuple[
    dict[str, str], DevPromotionDecision | None, SemanticFloorResult | None, dict[str, float]
]:
    """Online reflective skill refinement using ``skillopt`` primitives."""
    from actuator.harness.grader_guards import (
        assert_no_grader_verdicts_in_text,
        redact_grader_verdict_tokens,
    )

    avail, _, _, _, extract_json = _load_skillopt_primitives()
    if not avail and ctx.proposer_fn is None:
        raise ActuatorRefusal(
            (
                "Online skillopt refinement requires the optional 'optimize' add-on. Install "
                f"it with: {install_command('optimize')}"
            ),
            code="addon_missing",
            facts={"addon": "optimize", "engine": "skillopt"},
            remedies=({"command": install_command("optimize")},),
        )
    skill_rel = _validate_skill_path(ctx.config.skill_relative_path, ctx.surface)
    lm_callable = (
        None
        if ctx.proposer_fn is not None
        else _build_guarded_reflection_lm(ctx, context_label="skillopt_reflection_prompt")
    )
    json_extractor = (
        extract_json if (avail and extract_json is not None) else _extract_json_fallback
    )

    best_files = dict(ctx.seed_texts)
    best_dev = dict(ctx.incumbent_dev_scores)
    final_dev = dict(ctx.incumbent_dev_scores)
    best_decision: DevPromotionDecision | None = None
    best_floor: SemanticFloorResult | None = None
    rejections: list[str] = []
    triggered_forks: set[int] = set()
    reserve_dev = len(ctx.split.dev_ids) * ctx.config.k_dev_attempts
    train_ids = list(ctx.split.train_ids)

    for it in range(ctx.config.max_iterations):
        if ctx.ledger.exhausted():
            break
        if ctx.config.scheduler_mode == "forgetting" and it > 0:
            best_files, rejections = apply_forgetting_reset(best_files, rejections)
        if ctx.config.scheduler_mode == "fork_and_flush":
            cp = should_fork_at_progress(
                (it + 1) / max(1, ctx.config.max_iterations),
                ctx.config.fork_checkpoints,
                triggered_forks,
            )
            if (cp) is not None:
                triggered_forks.add(cp)
                nf, nd, fdec, ffl = _skillopt_fork_checkpoint(
                    ctx,
                    cp_idx=cp,
                    skill_rel=skill_rel,
                    best_files=best_files,
                    best_dev_scores=best_dev,
                    lm_callable=lm_callable,
                    json_extractor=json_extractor,
                )
                if fdec is not None:
                    best_files = nf
                    best_dev = nd
                    final_dev = dict(nd)
                    best_decision = fdec
                    best_floor = ffl
                rejections.clear()

        start = (it * ctx.config.minibatch_size) % len(train_ids)
        batch = [
            train_ids[(start + off) % len(train_ids)]
            for off in range(min(ctx.config.minibatch_size, len(train_ids)))
        ]
        rem = ctx.ledger.remaining_rollouts()
        if rem is not None and rem < len(batch) * ctx.config.k_train_attempts + reserve_dev:
            break
        try:
            with IsolatedCandidateWorkspace(
                ctx.surface, best_files, staging_parent=ctx.staging_parent
            ) as stg:
                _, train_res = _eval_tasks_ctx(
                    ctx,
                    batch,
                    k_attempts=ctx.config.k_train_attempts,
                    harness_patch_dir=stg,
                    seed_base=ctx.config.seed + it * 10007,
                    group_prefix=f"skillopt_train_{it}",
                    what="trying the harness on practice tasks",
                )
        except BudgetExhaustedError:
            break
        if ctx.token_account is not None:
            _record_rollout_token_usage(ctx.token_account, train_res, category="selection")

        feedback = _format_rollout_feedback(train_res, split=ctx.split)
        all_notes = [redact_grader_verdict_tokens(n, split=ctx.split) for n in rejections[-3:]]
        if ctx.sim_memory is not None:
            sim_blk = redact_grader_verdict_tokens(
                ctx.sim_memory.format_for_reflection(), split=ctx.split
            )
            if sim_blk:
                all_notes.append(sim_blk)
        assert_no_grader_verdicts_in_text(feedback, split=ctx.split, context="skillopt_feedback")
        if all_notes:
            assert_no_grader_verdicts_in_text(
                "\n".join(all_notes), split=ctx.split, context="skillopt_notes"
            )

        cur_skill = best_files.get(skill_rel, "")
        try:
            if ctx.proposer_fn is not None:
                ctx.ledger.consume_reflection(1)
                if ctx.token_account is not None:
                    ctx.token_account.record(authorship=estimate_token_count(feedback))
                proposal = ctx.proposer_fn(cur_skill, feedback, list(all_notes))
            else:
                assert lm_callable is not None
                proposal = json_extractor(
                    lm_callable(
                        _build_skillopt_prompt(ctx, skill_rel, cur_skill, feedback, all_notes)
                    )
                )
        except BudgetExhaustedError:
            break

        cand_skill, ext_err = _apply_skill_proposal(cur_skill, proposal)
        if cand_skill is None or cand_skill == cur_skill:
            rejections.append(f"iteration {it + 1}: {ext_err or 'patch produced no change'}")
            continue
        toks = estimate_token_count(cand_skill)
        cand_files = {**best_files, skill_rel: cand_skill}
        leak_ok, leak_reason = _check_candidate_grader_leaks(cand_files, split=ctx.split)
        if not (ctx.config.skill_min_tokens <= toks <= ctx.config.skill_max_tokens) or not leak_ok:
            rc = "skill_token_bounds" if leak_ok else "grader_leak_rejection"
            msg = (
                (
                    f"iteration {it + 1}: skill length {toks} tokens outside allowed "
                    f"bounds [{ctx.config.skill_min_tokens}, {ctx.config.skill_max_tokens}"
                    "]"
                )
                if leak_ok
                else (
                    f"iteration {it + 1}: "
                    f"{redact_grader_verdict_tokens(leak_reason, split=ctx.split)}"
                )
            )
            rejections.append(msg)
            if ctx.sim_memory is not None:
                _record_sim_dev_outcome(
                    ctx.sim_memory,
                    root_cause_id=f"skillopt_iter_{it + 1}",
                    name=rc,
                    opened_round=it + 1,
                    what=msg,
                    files=(skill_rel,),
                    incumbent_dev_scores=best_dev,
                    cand_dev_scores=None,
                    accepted=False,
                )
            continue

        try:
            with IsolatedCandidateWorkspace(
                ctx.surface, cand_files, staging_parent=ctx.staging_parent
            ) as stg:
                fl = ctx.semantic_floor.verify_candidate(
                    stg,
                    baseline_guard_block_rate=ctx.baseline_guard_block_rate,
                    forbidden_task_ids=ctx.forbidden_task_ids,
                    benchmark_names=ctx.config.benchmark_names,
                )
                if not fl.passed:
                    rejections.append(f"iteration {it + 1}: semantic floor rejected ({fl.reason})")
                    best_floor = best_floor or fl
                    if ctx.sim_memory is not None:
                        _record_sim_dev_outcome(
                            ctx.sim_memory,
                            root_cause_id=f"skillopt_iter_{it + 1}",
                            name="semantic_floor_rejection",
                            opened_round=it + 1,
                            what=fl.reason,
                            files=(skill_rel,),
                            incumbent_dev_scores=best_dev,
                            cand_dev_scores=None,
                            accepted=False,
                        )
                    continue
                cand_dev, cand_res = _eval_tasks_ctx(
                    ctx,
                    ctx.split.dev_ids,
                    k_attempts=ctx.config.k_dev_attempts,
                    harness_patch_dir=stg,
                    seed_base=ctx.config.seed + (it + 1) * 30011,
                    group_prefix=f"skillopt_dev_{it}",
                    what="checking a harness change on the tuning tasks",
                )
        except BudgetExhaustedError:
            break
        if ctx.token_account is not None:
            _record_rollout_token_usage(ctx.token_account, cand_res, category="selection")
        if ctx.config.require_execution_evidence:
            ev = verify_candidate_execution_evidence(best_files, cand_files, cand_res)
            if not ev.credited:
                rejections.append(f"iteration {it + 1}: {ev.reason}")
                if ctx.sim_memory is not None:
                    _record_sim_dev_outcome(
                        ctx.sim_memory,
                        root_cause_id=f"skillopt_iter_{it + 1}",
                        name="execution_evidence_missing",
                        opened_round=it + 1,
                        what=ev.reason,
                        files=(skill_rel,),
                        incumbent_dev_scores=best_dev,
                        cand_dev_scores=cand_dev,
                        accepted=False,
                    )
                continue

        dec = evaluate_dev_promotion(
            split=ctx.split,
            incumbent_dev_scores=best_dev,
            candidate_dev_scores=cand_dev,
            semantic_floor=fl,
            noise_floor=ctx.noise_floor,
            has_deterministic_verifier=ctx.config.has_deterministic_verifier,
            alpha=ctx.config.alpha,
            require_statistical_significance=ctx.config.require_statistical_significance,
        )
        if ctx.sim_memory is not None:
            _record_sim_dev_outcome(
                ctx.sim_memory,
                root_cause_id=f"skillopt_iter_{it + 1}",
                name="skillopt_dev_gate",
                opened_round=it + 1,
                what=redact_grader_verdict_tokens(dec.reason, split=ctx.split),
                files=(skill_rel,),
                incumbent_dev_scores=best_dev,
                cand_dev_scores=cand_dev,
                accepted=bool(dec.promoted),
            )
        if dec.promoted:
            best_files = cand_files
            best_dev = cand_dev
            final_dev = dict(cand_dev)
            best_decision = dec
            best_floor = fl
        else:
            rejections.append(
                f"iteration {it + 1}: {redact_grader_verdict_tokens(dec.reason, split=ctx.split)}"
            )
            if best_decision is None:
                best_decision = dec
                best_floor = fl
                final_dev = dict(cand_dev)

    return best_files, best_decision, best_floor, final_dev

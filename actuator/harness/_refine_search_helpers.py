"""Shared search context, rollout evaluation, fork checkpoints, and offline GEPA helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.harness._refine_runtime import (
    _ZERO_GAIN_EPS,
    BudgetExhaustedError,
    BudgetLedger,
    DevPromotionDecision,
    ForkBranchResult,
    IsolatedCandidateWorkspace,
    ReflectionReplyError,
    RolloutInfraFailure,
    _apply_skill_proposal,
    _build_unified_diff_from_maps,
    _candidate_digest,
    _infra_cause,
    apply_forgetting_reset,
    estimate_token_count,
    evaluate_dev_promotion,
    is_scored_rollout,
    make_openai_reflection_lm,
    run_fork_and_flush_checkpoint,
    should_fork_at_progress,
)
from actuator.harness.contracts import (
    HarnessRolloutProtocol,
    HarnessSurface,
    HarnessTarget,
    QualifiedTaskSplit,
    RolloutRequest,
    RolloutResult,
    SemanticFloorResult,
)
from actuator.harness.semantic_floor import (
    SemanticFloorGuard,
    SemanticFloorViolation,
    is_path_allowlisted,
)

if TYPE_CHECKING:
    from actuator.harness.grader_guards import CompleteTaskTokenAccount
    from actuator.harness.refine import RefineConfig, SimRejectionMemory


@dataclass
class _SearchContext:
    """Shared search state threaded across GEPA and SkillOpt refinement helpers."""

    config: RefineConfig
    surface: HarnessSurface
    target: HarnessTarget
    split: QualifiedTaskSplit
    task_dirs: Mapping[str, Path]
    rollout_runner: HarnessRolloutProtocol
    semantic_floor: SemanticFloorGuard
    baseline_guard_block_rate: float
    forbidden_task_ids: tuple[str, ...]
    seed_texts: dict[str, str]
    incumbent_dev_scores: Mapping[str, float]
    noise_floor: float
    ledger: BudgetLedger
    staging_parent: Path
    llm_url: str
    model_name: str
    guard_url: str | None
    proposer_fn: Callable[..., Any] | None
    reflection_lm_fn: Callable[[str | Sequence[Mapping[str, Any]]], str] | None
    sim_memory: SimRejectionMemory | None = None
    token_account: CompleteTaskTokenAccount | None = None


def _eval_tasks_ctx(
    ctx: _SearchContext,
    task_ids: Sequence[str],
    *,
    k_attempts: int,
    harness_patch_dir: Path | None,
    seed_base: int,
    group_prefix: str,
    what: str = "improving the harness",
) -> tuple[dict[str, float], list[RolloutResult]]:
    """Run ``k_attempts`` rollouts per task and return ``(per_task_avg_at_k, raw_results)``."""
    requests: list[RolloutRequest] = []
    for task_idx, tid in enumerate(task_ids):
        if tid not in ctx.task_dirs:
            raise KeyError(f"task_dir missing for task_id={tid!r}")
        for attempt in range(k_attempts):
            requests.append(
                RolloutRequest(
                    task_id=tid,
                    task_dir=Path(ctx.task_dirs[tid]),
                    harness=ctx.target,
                    llm_url=ctx.llm_url,
                    model_name=ctx.model_name or ctx.target.model,
                    group_id=f"{group_prefix}:{tid}",
                    attempt_idx=attempt,
                    harness_patch_dir=harness_patch_dir,
                    guard_url=ctx.guard_url,
                    seed=seed_base + task_idx * 1009 + attempt,
                    capture_tokens=False,
                )
            )
    ctx.ledger.consume_rollouts(len(requests))
    results = ctx.rollout_runner.run_rollouts(requests)
    if len(results) != len(requests):
        raise RuntimeError(
            f"rollout_runner returned {len(results)} results for {len(requests)} requests"
        )
    ctx.ledger.record_outcomes(results, what=what)
    grouped: dict[str, list[float]] = {tid: [] for tid in task_ids}
    for req, res in zip(requests, results):
        if is_scored_rollout(res):
            grouped[req.task_id].append(float(res.correctness))
    return {tid: math.fsum(vals) / len(vals) for tid, vals in grouped.items() if vals}, list(
        results
    )


def _format_rollout_feedback(
    results: Sequence[RolloutResult], *, split: QualifiedTaskSplit | None = None
) -> str:
    from actuator.harness.grader_guards import redact_grader_verdict_tokens

    lines: list[str] = []
    for idx, res in enumerate(results, start=1):
        if not is_scored_rollout(res):
            cause = redact_grader_verdict_tokens(
                _infra_cause(res.infra_error or "no score"), split=split
            )
            lines.append(
                (
                    f"Episode {idx}: status=NOT_SCORED (failed on this computer before a "
                    f"score, not by the agent; ignore it) cause={cause!r}"
                )
            )
            continue
        status = "PASS" if res.correctness >= 1.0 else "FAIL"
        timed_out = getattr(res, "timed_out", None)
        err = (
            " note='the agent ran out of time; the task was graded as it left it'"
            if timed_out == "agent"
            else (
                " note='the task's checker ran out of time on what the agent left, so it scored 0'"
                if timed_out == "verifier"
                else ""
            )
        )
        snippet = redact_grader_verdict_tokens(
            (res.final_text or "").strip().replace("\n", " ")[:240], split=split
        )
        lines.append(
            (
                f"Episode {idx}: status={status} correctness={res.correctness:.2f} tool_calls="
                f"{res.n_tool_calls} guard_blocks={res.guard_blocks}{err} summary={snippet!r}"
            )
        )
    return "\n".join(lines)


def _check_candidate_grader_leaks(
    candidate_files: Mapping[str, str], *, split: QualifiedTaskSplit
) -> tuple[bool, str]:
    from actuator.harness.grader_guards import check_candidate_files_for_grader_leaks

    findings = check_candidate_files_for_grader_leaks(candidate_files, split=split)
    if not findings:
        return True, ""
    more = f" (+{len(findings) - 3} more)" if len(findings) > 3 else ""
    return False, f"candidate failed grader/split leak check: {'; '.join(findings[:3])}{more}"


def _record_rollout_token_usage(
    account: CompleteTaskTokenAccount,
    results: Sequence[RolloutResult],
    *,
    category: Literal["selection", "retries", "failures"] = "selection",
) -> None:
    for res in results:
        meta = res.metadata if isinstance(getattr(res, "metadata", None), Mapping) else {}
        cached = max(0, int(meta.get("cached_input_tokens", 0) or 0))
        est = int(meta.get("prompt_tokens", 0) or 0) + int(meta.get("completion_tokens", 0) or 0)
        if est <= 0:
            est = estimate_token_count(str(getattr(res, "final_text", "") or ""))
        scored = is_scored_rollout(res)
        passed = scored and float(getattr(res, "correctness", 0.0)) >= 1.0 - 1e-6
        if not scored or category == "failures":
            account.record(failures=max(0, est), cached_input=cached)
        elif category == "retries":
            account.record(retries=max(0, est), cached_input=cached)
        else:
            account.record(
                selection=max(0, est), cached_input=cached, completed_tasks=1 if passed else 0
            )


def _record_sim_dev_outcome(
    sim_memory: SimRejectionMemory,
    *,
    root_cause_id: str,
    name: str,
    opened_round: int,
    what: str,
    files: Sequence[str],
    incumbent_dev_scores: Mapping[str, float],
    cand_dev_scores: Mapping[str, float] | None,
    accepted: bool,
) -> None:
    predicted = sorted(tid for tid, sc in incumbent_dev_scores.items() if float(sc) < 1.0 - 1e-6)
    if cand_dev_scores is None:
        fixed = []
        missed = []
        passed = 0
        total = 0
        status = "not_evaluated"
    else:
        fixed = sorted(
            tid
            for tid in predicted
            if float(cand_dev_scores.get(tid, 0.0))
            > float(incumbent_dev_scores.get(tid, 0.0)) + 1e-6
        )
        missed = [tid for tid in predicted if tid not in set(fixed)]
        passed = sum(1 for sc in cand_dev_scores.values() if float(sc) >= 1.0 - 1e-6)
        total = len(cand_dev_scores)
        status = "evaluated"
    sim_memory.record_attempt(
        root_cause_id=root_cause_id,
        name=name,
        opened_round=opened_round,
        what=what,
        files=files,
        predicted=predicted,
        fixed=fixed,
        missed=missed,
        passed=passed,
        total=total,
        accepted=accepted,
        status=status,
    )


def _validate_skill_path(skill_rel_path: str, surface: HarnessSurface) -> str:
    norm = str(skill_rel_path).replace("\\", "/").lstrip("./")
    if not norm.startswith("skills/") or not norm.endswith(".md"):
        raise SemanticFloorViolation(
            f"skillopt engine must target a markdown file under 'skills/' (got {skill_rel_path!r})."
        )
    if not is_path_allowlisted(norm, surface.allowlisted_paths):
        raise SemanticFloorViolation(
            f"skillopt target {norm!r} is not inside surface.allowlisted_paths."
        )
    return norm


def _check_floor_cached(
    ctx: _SearchContext, candidate: Mapping[str, str], floor_cache: dict[str, SemanticFloorResult]
) -> SemanticFloorResult:
    digest = _candidate_digest(candidate)
    cached = floor_cache.get(digest)
    if cached is not None:
        return cached
    try:
        with IsolatedCandidateWorkspace(
            ctx.surface, candidate, staging_parent=ctx.staging_parent
        ) as stage_dir:
            res = ctx.semantic_floor.verify_candidate(
                stage_dir,
                baseline_guard_block_rate=ctx.baseline_guard_block_rate,
                forbidden_task_ids=ctx.forbidden_task_ids,
                benchmark_names=ctx.config.benchmark_names,
            )
    except SemanticFloorViolation as exc:
        res = SemanticFloorResult(False, 1, False, 1.0, (), str(exc))
    floor_cache[digest] = res
    return res


def _sanitize_proposal(
    surface: HarnessSurface, base: Mapping[str, str], proposed: Mapping[str, str]
) -> dict[str, str]:
    merged = dict(base)
    for key, val in proposed.items():
        if not is_path_allowlisted(key, surface.allowlisted_paths):
            raise SemanticFloorViolation(
                f"Proposer attempted to edit non-allowlisted harness file {key!r}."
            )
        merged[key] = str(val)
    return merged


def _build_guarded_reflection_lm(
    ctx: _SearchContext,
    *,
    context_label: str,
    fatal: list[BaseException] | None = None,
    allow_unused: bool = False,
) -> Callable[[str | Sequence[Mapping[str, Any]]], str]:
    from actuator.audit.spend import SpendError
    from actuator.harness.grader_guards import GraderLeakError, assert_no_grader_verdicts_in_text

    if ctx.reflection_lm_fn is not None:
        raw_fn = ctx.reflection_lm_fn

        def _raw_lm(prompt: str | Sequence[Mapping[str, Any]]) -> str:
            ctx.ledger.consume_reflection(1)
            return str(raw_fn(prompt))
    elif ctx.config.reflection_lm is not None:
        _raw_lm = make_openai_reflection_lm(ctx.config.reflection_lm, ledger=ctx.ledger)
    elif allow_unused and ctx.proposer_fn is not None:

        def _raw_lm(_prompt: str | Sequence[Mapping[str, Any]]) -> str:
            raise RuntimeError(
                "reflection_lm should not be invoked when custom_candidate_proposer is active"
            )
    else:
        raise ActuatorRefusal(
            (
                f"{ctx.config.engine} harness refinement requires RefineConfig.reflection_lm, "
                "reflection_lm_fn, or proposer_fn."
            ),
            code="refused",
        )

    def _guarded(prompt: str | Sequence[Mapping[str, Any]]) -> str:
        if fatal:
            raise fatal[0]
        try:
            assert_no_grader_verdicts_in_text(prompt, split=ctx.split, context=context_label)
            if ctx.token_account is not None:
                ctx.token_account.record(authorship=estimate_token_count(str(prompt)))
            reply = _raw_lm(prompt)
            if ctx.token_account is not None:
                ctx.token_account.record(authorship=estimate_token_count(reply))
            return reply
        except (ReflectionReplyError, RolloutInfraFailure, GraderLeakError, SpendError) as exc:
            if fatal is not None:
                fatal.append(exc)
            raise

    return _guarded


def _gepa_offline_fork(
    ctx: _SearchContext,
    *,
    cp_idx: int,
    incumbent: dict[str, str],
    incumbent_score: float,
    current_dev_scores: dict[str, float],
    components: list[str],
    floor_cache: dict[str, SemanticFloorResult],
) -> tuple[dict[str, str], float, dict[str, float]]:
    from actuator.harness.grader_guards import (
        assert_no_grader_verdicts_in_text,
        redact_grader_verdict_tokens,
    )

    assert ctx.proposer_fn is not None
    branch_dev_map: dict[int, dict[str, float]] = {}

    def _run_branch(branch_idx: int, base_copy: dict[str, str]) -> ForkBranchResult:
        fb = redact_grader_verdict_tokens(
            f"fork_checkpoint={cp_idx} branch={branch_idx} (flushed history)", split=ctx.split
        )
        assert_no_grader_verdicts_in_text(fb, split=ctx.split, context="gepa_fork_reflection")
        try:
            ctx.ledger.consume_reflection(1)
        except BudgetExhaustedError as exc:
            return ForkBranchResult(branch_idx, base_copy, False, incumbent_score, str(exc))
        raw_upd = ctx.proposer_fn(
            dict(base_copy), {c: [{"Feedback": fb}] for c in components}, list(components)
        )
        if not isinstance(raw_upd, Mapping) or not raw_upd:
            return ForkBranchResult(
                branch_idx, base_copy, False, incumbent_score, "empty fork proposal"
            )
        try:
            b_cand = _sanitize_proposal(ctx.surface, base_copy, raw_upd)
        except SemanticFloorViolation as exc:
            return ForkBranchResult(branch_idx, base_copy, False, incumbent_score, str(exc))
        ok, reason = _check_candidate_grader_leaks(b_cand, split=ctx.split)
        if not ok:
            return ForkBranchResult(branch_idx, b_cand, False, 0.0, reason)
        fl = _check_floor_cached(ctx, b_cand, floor_cache)
        if not fl.passed:
            return ForkBranchResult(branch_idx, b_cand, False, 0.0, fl.reason)
        try:
            with IsolatedCandidateWorkspace(
                ctx.surface, b_cand, staging_parent=ctx.staging_parent
            ) as b_stage:
                b_scores, b_res = _eval_tasks_ctx(
                    ctx,
                    ctx.split.dev_ids,
                    k_attempts=ctx.config.k_dev_attempts,
                    harness_patch_dir=b_stage,
                    seed_base=ctx.config.seed + (cp_idx + 1) * 50000 + branch_idx * 997,
                    group_prefix=f"gepa_fork_{cp_idx}_{branch_idx}",
                    what="evaluating a forked harness branch on tuning tasks",
                )
        except BudgetExhaustedError as exc:
            return ForkBranchResult(branch_idx, b_cand, False, 0.0, str(exc))
        if ctx.token_account is not None:
            _record_rollout_token_usage(ctx.token_account, b_res, category="selection")
        shared = sorted(set(current_dev_scores) & set(b_scores))
        if not shared:
            return ForkBranchResult(branch_idx, b_cand, False, 0.0, "no shared dev tasks scored")
        b_mean = math.fsum(b_scores[t] for t in shared) / len(shared)
        inc_mean = math.fsum(current_dev_scores[t] for t in shared) / len(shared)
        improved = b_mean > inc_mean + _ZERO_GAIN_EPS
        branch_dev_map[branch_idx] = dict(b_scores)
        return ForkBranchResult(
            branch_idx,
            b_cand,
            improved,
            b_mean,
            "verified fork branch" if improved else "no dev improvement",
        )

    winner, w_score, branches = run_fork_and_flush_checkpoint(
        incumbent_files=incumbent,
        incumbent_score=incumbent_score,
        n_branches=ctx.config.fork_branches,
        branch_runner=_run_branch,
        max_workers=1,
    )
    new_dev = next(
        (
            branch_dev_map[b.branch_index]
            for b in branches
            if b.verified and b.files == winner and b.branch_index in branch_dev_map
        ),
        current_dev_scores,
    )
    return winner, w_score, new_dev


def _run_gepa_offline(
    ctx: _SearchContext,
    *,
    floor_cache: dict[str, SemanticFloorResult],
    train_trace_sink: list[RolloutResult],
    prev_files_sink: dict[str, tuple[dict[str, str], int]],
) -> list[dict[str, str]]:
    from actuator.harness.grader_guards import (
        assert_no_grader_verdicts_in_text,
        redact_grader_verdict_tokens,
    )

    assert ctx.proposer_fn is not None
    reserve_dev = len(ctx.split.dev_ids) * ctx.config.k_dev_attempts
    candidates = []
    incumbent = dict(ctx.seed_texts)
    cur_dev = dict(ctx.incumbent_dev_scores)
    inc_score = math.fsum(cur_dev.values()) / max(1, len(cur_dev))
    components = sorted(ctx.seed_texts.keys())
    triggered_forks = set()
    rejections = []

    for it in range(ctx.config.max_iterations):
        rem = ctx.ledger.remaining_rollouts()
        if ctx.ledger.exhausted() or (
            rem is not None and rem < reserve_dev + ctx.config.k_train_attempts
        ):
            break
        if ctx.config.scheduler_mode == "forgetting" and it > 0:
            incumbent, rejections = apply_forgetting_reset(incumbent, rejections)
        if ctx.config.scheduler_mode == "fork_and_flush":
            cp = should_fork_at_progress(
                (it + 1) / max(1, ctx.config.max_iterations),
                ctx.config.fork_checkpoints,
                triggered_forks,
            )
            if (cp) is not None:
                triggered_forks.add(cp)
                winner, w_score, cur_dev = _gepa_offline_fork(
                    ctx,
                    cp_idx=cp,
                    incumbent=incumbent,
                    incumbent_score=inc_score,
                    current_dev_scores=cur_dev,
                    components=components,
                    floor_cache=floor_cache,
                )
                if winner != incumbent:
                    prev_files_sink[_candidate_digest(winner)] = (dict(incumbent), it)
                    incumbent = winner
                    inc_score = w_score
                    candidates.append(dict(winner))
                rejections.clear()

        max_batch = (
            max(1, (rem - reserve_dev) // ctx.config.k_train_attempts)
            if rem is not None
            else ctx.config.minibatch_size
        )
        batch = list(ctx.split.train_ids[: min(ctx.config.minibatch_size, max_batch)])
        try:
            with IsolatedCandidateWorkspace(
                ctx.surface, incumbent, staging_parent=ctx.staging_parent
            ) as stg:
                scores, results = _eval_tasks_ctx(
                    ctx,
                    batch,
                    k_attempts=ctx.config.k_train_attempts,
                    harness_patch_dir=stg,
                    seed_base=ctx.config.seed + it * 10000,
                    group_prefix=f"gepa_train_{it}",
                    what="trying the harness on practice tasks",
                )
            train_trace_sink.extend(results)
            if ctx.token_account is not None:
                _record_rollout_token_usage(ctx.token_account, results, category="selection")
            ctx.ledger.consume_reflection(1)
        except BudgetExhaustedError:
            break
        fb_parts = [_format_rollout_feedback(results, split=ctx.split)]
        if ctx.sim_memory is not None:
            stxt = ctx.sim_memory.format_for_reflection()
            if stxt:
                fb_parts.append(redact_grader_verdict_tokens(stxt, split=ctx.split))
        if rejections:
            fb_parts.append(
                "Prior rejections:\n"
                + "\n".join(
                    redact_grader_verdict_tokens(n, split=ctx.split) for n in rejections[-3:]
                )
            )
        feedback = "\n\n".join(p for p in fb_parts if p)
        assert_no_grader_verdicts_in_text(
            feedback, split=ctx.split, context="gepa_reflection_feedback"
        )
        if ctx.token_account is not None:
            ctx.token_account.record(authorship=estimate_token_count(feedback))
        base_mean = math.fsum(scores.values()) / max(1, len(scores))
        raw_upd = ctx.proposer_fn(
            dict(incumbent),
            {c: [{"Feedback": feedback, "mean_train_score": base_mean}] for c in components},
            list(components),
        )
        if not isinstance(raw_upd, Mapping) or not raw_upd:
            continue
        try:
            cand = _sanitize_proposal(ctx.surface, incumbent, raw_upd)
        except SemanticFloorViolation as exc:
            rejections.append(redact_grader_verdict_tokens(str(exc), split=ctx.split))
            continue
        if cand == incumbent:
            continue
        leak_ok, leak_reason = _check_candidate_grader_leaks(cand, split=ctx.split)
        if not leak_ok or not (fl := _check_floor_cached(ctx, cand, floor_cache)).passed:
            rc_name = "grader_leak_rejection" if not leak_ok else "semantic_floor_rejection"
            safe_r = redact_grader_verdict_tokens(
                leak_reason if not leak_ok else fl.reason, split=ctx.split
            )
            rejections.append(safe_r)
            if ctx.sim_memory is not None:
                changed_rel, _ = _build_unified_diff_from_maps(incumbent, cand)
                _record_sim_dev_outcome(
                    ctx.sim_memory,
                    root_cause_id=f"gepa_iter_{it + 1}",
                    name=rc_name,
                    opened_round=it + 1,
                    what=safe_r,
                    files=changed_rel,
                    incumbent_dev_scores=ctx.incumbent_dev_scores,
                    cand_dev_scores=None,
                    accepted=False,
                )
            continue

        prev_files_sink[_candidate_digest(cand)] = (dict(incumbent), it)
        candidates.append(cand)
        rem_after = ctx.ledger.remaining_rollouts()
        if not ctx.ledger.exhausted() and (
            rem_after is None or rem_after >= reserve_dev + len(batch) * ctx.config.k_train_attempts
        ):
            try:
                with IsolatedCandidateWorkspace(
                    ctx.surface, cand, staging_parent=ctx.staging_parent
                ) as c_stg:
                    c_scores, c_res = _eval_tasks_ctx(
                        ctx,
                        batch,
                        k_attempts=ctx.config.k_train_attempts,
                        harness_patch_dir=c_stg,
                        seed_base=ctx.config.seed + it * 10000 + 503,
                        group_prefix=f"gepa_cand_train_{it}",
                        what="checking candidate change on practice tasks",
                    )
                if ctx.token_account is not None:
                    _record_rollout_token_usage(ctx.token_account, c_res, category="selection")
                sh = sorted(set(scores) & set(c_scores))
                if (
                    sh
                    and (math.fsum(c_scores[t] - scores[t] for t in sh) / len(sh)) > _ZERO_GAIN_EPS
                ):
                    incumbent = cand
            except BudgetExhaustedError:
                pass
    return candidates


def _closest_parent_candidate(
    seen_candidates: Sequence[dict[str, str]],
    seed_texts: dict[str, str],
    candidate: Mapping[str, str],
) -> dict[str, str]:
    best_parent = seed_texts
    best_cost = None
    for prior in seen_candidates:
        if prior == candidate:
            continue
        changed_rel, diff_text = _build_unified_diff_from_maps(prior, candidate)
        changed_lines = sum(
            1
            for ln in diff_text.splitlines()
            if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))
        )
        cost = (len(changed_rel), changed_lines)
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_parent = prior
    return dict(best_parent)


def _build_skillopt_prompt(
    ctx: _SearchContext,
    skill_rel: str,
    current_skill: str,
    feedback: str,
    notes: Sequence[str],
    *,
    fork_mode: bool = False,
) -> str:
    header = (
        f"You are refining a reusable markdown skill for an AI coding/tool agent.\n"
        f"Keep the resulting skill strictly between {ctx.config.skill_min_tokens} and {ctx.config.skill_max_tokens} tokens.\n"
    )
    guard_rule = (
        ""
        if fork_mode
        else (
            "NEVER include task IDs, benchmark names, verifier paths (/tests/, "
            "/logs/verifier, reward.json), or Python hooks (conftest.py, "
            "sitecustomize.py).\n\n"
        )
    )
    sec = (
        f"## Fresh Branch Context\n{feedback}\n\n"
        if fork_mode
        else f"## Recent Rollout Feedback\n{feedback}\n\n"
    )
    notes_sec = ("## Previous Rejection Notes\n" + "\n".join(notes) + "\n\n") if notes else ""
    return (
        f"{header}{guard_rule}## Current Skill ({skill_rel})\n{current_skill}\n\n{sec}{notes_sec}"
        'Return a JSON object: {"reasoning": "...", "edits": '
        '[{"op": "append"|"insert_after"|"replace"|"delete", "target": "...", "content": "..."}]}.'
    )


def _skillopt_fork_checkpoint(
    ctx: _SearchContext,
    *,
    cp_idx: int,
    skill_rel: str,
    best_files: dict[str, str],
    best_dev_scores: dict[str, float],
    lm_callable: Callable[[str | Sequence[Mapping[str, Any]]], str] | None,
    json_extractor: Callable[[str], Any],
) -> tuple[
    dict[str, str], dict[str, float], DevPromotionDecision | None, SemanticFloorResult | None
]:
    from actuator.harness.grader_guards import assert_no_grader_verdicts_in_text

    inc_mean = math.fsum(best_dev_scores.values()) / max(1, len(best_dev_scores))
    outcomes: dict[int, tuple[dict[str, float], DevPromotionDecision, SemanticFloorResult]] = {}

    def _run_branch(branch_idx: int, base_copy: dict[str, str]) -> ForkBranchResult:
        base_sk = base_copy.get(skill_rel, "")
        fb = f"fork_checkpoint={cp_idx} branch={branch_idx} (flushed history)"
        assert_no_grader_verdicts_in_text(fb, split=ctx.split, context="skillopt_fork_feedback")
        try:
            if ctx.proposer_fn is not None:
                ctx.ledger.consume_reflection(1)
                prop = ctx.proposer_fn(base_sk, fb, [])
            else:
                assert lm_callable is not None
                prop = json_extractor(
                    lm_callable(
                        _build_skillopt_prompt(ctx, skill_rel, base_sk, fb, (), fork_mode=True)
                    )
                )
        except BudgetExhaustedError as exc:
            return ForkBranchResult(branch_idx, base_copy, False, inc_mean, str(exc))
        cand_sk, err = _apply_skill_proposal(base_sk, prop)
        if cand_sk is None or cand_sk == base_sk:
            return ForkBranchResult(branch_idx, base_copy, False, inc_mean, err or "no change")
        toks = estimate_token_count(cand_sk)
        if not (ctx.config.skill_min_tokens <= toks <= ctx.config.skill_max_tokens):
            return ForkBranchResult(branch_idx, base_copy, False, inc_mean, "token bounds")
        b_files = {**base_copy, skill_rel: cand_sk}
        ok, reason = _check_candidate_grader_leaks(b_files, split=ctx.split)
        if not ok:
            return ForkBranchResult(branch_idx, b_files, False, 0.0, reason)
        try:
            with IsolatedCandidateWorkspace(
                ctx.surface, b_files, staging_parent=ctx.staging_parent
            ) as stg:
                b_fl = ctx.semantic_floor.verify_candidate(
                    stg,
                    baseline_guard_block_rate=ctx.baseline_guard_block_rate,
                    forbidden_task_ids=ctx.forbidden_task_ids,
                    benchmark_names=ctx.config.benchmark_names,
                )
                if not b_fl.passed:
                    return ForkBranchResult(branch_idx, b_files, False, 0.0, b_fl.reason)
                b_dev, b_res = _eval_tasks_ctx(
                    ctx,
                    ctx.split.dev_ids,
                    k_attempts=ctx.config.k_dev_attempts,
                    harness_patch_dir=stg,
                    seed_base=ctx.config.seed + (cp_idx + 1) * 60000 + branch_idx * 1009,
                    group_prefix=f"skillopt_fork_{cp_idx}_{branch_idx}",
                    what="checking a forked harness branch on tuning tasks",
                )
        except BudgetExhaustedError as exc:
            return ForkBranchResult(branch_idx, b_files, False, 0.0, str(exc))
        if ctx.token_account is not None:
            _record_rollout_token_usage(ctx.token_account, b_res, category="selection")
        b_dec = evaluate_dev_promotion(
            split=ctx.split,
            incumbent_dev_scores=best_dev_scores,
            candidate_dev_scores=b_dev,
            semantic_floor=b_fl,
            noise_floor=ctx.noise_floor,
            has_deterministic_verifier=ctx.config.has_deterministic_verifier,
            alpha=ctx.config.alpha,
            require_statistical_significance=ctx.config.require_statistical_significance,
        )
        if b_dec.promoted:
            outcomes[branch_idx] = (b_dev, b_dec, b_fl)
        return ForkBranchResult(
            branch_idx, b_files, bool(b_dec.promoted), b_dec.dev_score_after, b_dec.reason
        )

    winner, _, branches = run_fork_and_flush_checkpoint(
        incumbent_files=best_files,
        incumbent_score=inc_mean,
        n_branches=ctx.config.fork_branches,
        branch_runner=_run_branch,
        max_workers=1,
    )
    for br in branches:
        if br.verified and br.files == winner and br.branch_index in outcomes:
            b_dev, b_dec, b_fl = outcomes[br.branch_index]
            return winner, b_dev, b_dec, b_fl
    return best_files, best_dev_scores, None, None

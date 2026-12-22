"""Lean harness refinement engines behind one unified dev gate and budget ledger.

Supports two opt-in refinement engines (``gepa`` and online ``skillopt``) sharing
one :class:`BudgetLedger`, one Behavioral Semantic Floor, one ``dev``-split paired
acceptance gate (:func:`evaluate_dev_promotion`), isolated staging with automatic
rollback on rejection, and zero heavy imports at module import time.
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.eval.stats import ALPHA, significant_regression
from actuator.harness._refine_runtime import (
    _TEXT_SUFFIXES,
    DEFAULT_REFLECTION_MAX_TOKENS,
    DEFAULT_SKILL_MAX_TOKENS,
    DEFAULT_SKILL_MIN_TOKENS,
    GEPA_MERGE_MIN_BILLIONS,
    MAX_INFRA_FAILURE_SHARE,
    BudgetExhaustedError,
    BudgetLedger,
    DevPromotionDecision,
    ExecutionEvidenceResult,
    ForkBranchResult,
    IsolatedCandidateWorkspace,
    ReflectionLMConfig,
    ReflectionReplyError,
    RolloutInfraFailure,
    _apply_skill_edits_fallback,
    _apply_skill_proposal,
    _atomic_promote_patch,
    _build_unified_diff,
    _build_unified_diff_from_maps,
    _candidate_digest,
    _extract_json_fallback,
    _load_allowlisted_texts,
    _write_token_accounting,
    apply_forgetting_reset,
    check_infra_failures,
    estimate_dev_noise_floor,
    estimate_token_count,
    evaluate_dev_promotion,
    infra_failure_refusal,
    is_scored_rollout,
    make_openai_reflection_lm,
    run_fork_and_flush_checkpoint,
    should_enable_gepa_merge,
    should_fork_at_progress,
    validate_reflection_credentials,
    verify_candidate_execution_evidence,
)
from actuator.harness._refine_search import (
    _SearchContext,
    _check_candidate_grader_leaks,
    _eval_tasks_ctx,
    _record_rollout_token_usage,
    _record_sim_dev_outcome,
    _run_gepa_search_ctx,
    _run_skillopt_search_ctx,
)
from actuator.harness.contracts import (
    HarnessPatchArtifact,
    HarnessRolloutProtocol,
    HarnessSurface,
    HarnessTarget,
    QualifiedTaskSplit,
    RolloutResult,
    SemanticFloorResult,
    empty_split_refusal,
)
from actuator.harness.semantic_floor import (
    SemanticFloorGuard,
    SemanticFloorViolation,
    assert_surface_disjoint,
    digest_manifest,
)
from actuator.io.atomic import atomic_write_json

__all__ = [
    "DEFAULT_REFLECTION_MAX_TOKENS",
    "DEFAULT_SKILL_MAX_TOKENS",
    "DEFAULT_SKILL_MIN_TOKENS",
    "GEPA_MERGE_MIN_BILLIONS",
    "MAX_INFRA_FAILURE_SHARE",
    "BudgetExhaustedError",
    "BudgetLedger",
    "DevPromotionDecision",
    "ExecutionEvidenceResult",
    "ForkBranchResult",
    "IsolatedCandidateWorkspace",
    "RefineConfig",
    "ReflectionLMConfig",
    "ReflectionReplyError",
    "RolloutInfraFailure",
    "SimAttemptRecord",
    "SimRejectionMemory",
    "SimRootCauseEntry",
    "apply_forgetting_reset",
    "check_infra_failures",
    "estimate_dev_noise_floor",
    "estimate_token_count",
    "evaluate_dev_promotion",
    "infra_failure_refusal",
    "is_scored_rollout",
    "make_openai_reflection_lm",
    "refine_harness",
    "run_fork_and_flush_checkpoint",
    "should_enable_gepa_merge",
    "should_fork_at_progress",
    "validate_reflection_credentials",
    "verify_candidate_execution_evidence",
]

_SHARED_EXPORTS = (
    _TEXT_SUFFIXES,
    _apply_skill_edits_fallback,
    _apply_skill_proposal,
    _extract_json_fallback,
)


@dataclass(frozen=True)
class SimAttemptRecord:
    """One recorded candidate attempt under a SIM root-cause entry."""

    what: str
    files: tuple[str, ...]
    predicted: tuple[str, ...]
    fixed: tuple[str, ...]
    missed: tuple[str, ...]
    passed: int
    total: int
    accepted: bool
    status: str = "evaluated"

    def to_dict(self) -> dict[str, Any]:
        return {
            "what": self.what,
            "files": list(self.files),
            "predicted": list(self.predicted),
            "fixed": list(self.fixed),
            "missed": list(self.missed),
            "passed": int(self.passed),
            "total": int(self.total),
            "accepted": bool(self.accepted),
            "status": str(self.status),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SimAttemptRecord:
        return cls(
            what=str(raw.get("what") or ""),
            files=tuple(str(f) for f in (raw.get("files") or ())),
            predicted=tuple(str(p) for p in (raw.get("predicted") or ())),
            fixed=tuple(str(f) for f in (raw.get("fixed") or ())),
            missed=tuple(str(m) for m in (raw.get("missed") or ())),
            passed=int(raw.get("passed", 0) or 0),
            total=int(raw.get("total", 0) or 0),
            accepted=bool(raw.get("accepted", False)),
            status=str(raw.get("status") or "evaluated"),
        )


@dataclass
class SimRootCauseEntry:
    """One root-cause hypothesis tracked across refinement rounds in ``sim_memory.json``."""

    id: str
    name: str
    opened_round: int
    attempts: list[SimAttemptRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "opened_round": int(self.opened_round),
            "attempts": [a.to_dict() for a in self.attempts],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SimRootCauseEntry:
        return cls(
            id=str(raw.get("id") or ""),
            name=str(raw.get("name") or ""),
            opened_round=int(raw.get("opened_round", 0) or 0),
            attempts=[
                SimAttemptRecord.from_dict(it)
                for it in (raw.get("attempts") or ())
                if isinstance(it, Mapping)
            ],
        )


class SimRejectionMemory:
    """Persistent SIM root-cause rejection ledger written atomically to ``sim_memory.json``."""

    def __init__(
        self,
        path: Path | None = None,
        entries: Sequence[SimRootCauseEntry] = (),
        *,
        resume: bool = True,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.entries: list[SimRootCauseEntry] = list(entries)
        self._lock = threading.Lock()
        if resume and self.path is not None and self.path.is_file() and not self.entries:
            self.entries = self.load(self.path).entries
        elif not resume and self.path is not None and self.path.is_file():
            self.path.unlink(missing_ok=True)

    def record_attempt(
        self,
        *,
        root_cause_id: str,
        name: str,
        opened_round: int,
        what: str,
        files: Sequence[str],
        predicted: Sequence[str],
        fixed: Sequence[str],
        missed: Sequence[str],
        passed: int,
        total: int,
        accepted: bool,
        status: str = "evaluated",
    ) -> SimRootCauseEntry:
        cid = str(root_cause_id).strip() or f"rc_{len(self.entries) + 1}"
        attempt = SimAttemptRecord(
            what=str(what),
            files=tuple(str(f) for f in files),
            predicted=tuple(str(p) for p in predicted),
            fixed=tuple(str(f) for f in fixed),
            missed=tuple(str(m) for m in missed),
            passed=int(passed),
            total=int(total),
            accepted=bool(accepted),
            status=str(status or "evaluated"),
        )
        with self._lock:
            target = next((e for e in self.entries if e.id == cid), None)
            if target is None:
                target = SimRootCauseEntry(
                    id=cid,
                    name=str(name).strip() or cid,
                    opened_round=int(opened_round),
                    attempts=[],
                )
                self.entries.append(target)
            target.attempts.append(attempt)
            if self.path is not None:
                atomic_write_json(self.path, [e.to_dict() for e in self.entries], sort_keys=True)
            return target

    def update_attempt_accepted(
        self, root_cause_id: str, accepted: bool, *, what_suffix: str = ""
    ) -> bool:
        cid = str(root_cause_id).strip()
        with self._lock:
            target = next((e for e in self.entries if e.id == cid), None)
            if target is None or not target.attempts:
                return False
            prev = target.attempts[-1]
            target.attempts[-1] = dataclasses.replace(
                prev,
                what=f"{prev.what}; {what_suffix}" if what_suffix else prev.what,
                accepted=bool(accepted),
            )
            if self.path is not None:
                atomic_write_json(self.path, [e.to_dict() for e in self.entries], sort_keys=True)
            return True

    def save(self, path: Path | None = None) -> Path:
        dest = Path(path) if path is not None else self.path
        if dest is None:
            raise ValueError("SimRejectionMemory.save requires a target path")
        with self._lock:
            atomic_write_json(dest, [e.to_dict() for e in self.entries], sort_keys=True)
        return dest

    @classmethod
    def load(cls, path: Path) -> SimRejectionMemory:
        src = Path(path)
        if not src.is_file():
            return cls(path=src)
        raw = json.loads(src.read_text(encoding="utf-8"))
        rows = raw.get("entries", []) if isinstance(raw, Mapping) else raw
        return cls(
            path=src,
            entries=[
                SimRootCauseEntry.from_dict(it) for it in (rows or ()) if isinstance(it, Mapping)
            ],
        )

    def to_list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [e.to_dict() for e in self.entries]

    def format_for_reflection(self, limit: int = 8) -> str:
        with self._lock:
            snapshot = list(self.entries[-max(0, int(limit)) :]) if limit > 0 else []
        if not snapshot:
            return ""
        lines = ["SIM root-cause ledger (do not repeat falsified hypotheses):"]
        for entry in snapshot:
            for att in entry.attempts[-3:]:
                lbl = "ACCEPTED" if att.accepted else "REJECTED"
                files_str = ", ".join(att.files) or "none"
                if att.status == "not_evaluated":
                    lines.append(
                        (
                            f"- [{lbl} / not_evaluated] {entry.id} ({entry.name}, opened="
                            f"{entry.opened_round}): {att.what} | files=[{files_str}]"
                        )
                    )
                else:
                    lines.append(
                        (
                            f"- [{lbl}] {entry.id} ({entry.name}, opened={entry.opened_round}"
                            f"): {att.what} | files=[{files_str}] | passed={att.passed}/"
                            f"{att.total} fixed={len(att.fixed)} missed={len(att.missed)}"
                        )
                    )
        return "\n".join(lines)


@dataclass(frozen=True)
class RefineConfig:
    """Configuration for ``gepa`` or online ``skillopt`` harness refinement."""

    engine: Literal["gepa", "skillopt"] = "gepa"
    model_param_billions: float | None = None
    enable_gepa_merge: bool | None = None
    max_rollout_calls: int = 200
    max_reflection_calls: int = 20
    max_wall_seconds: float = 1800.0
    k_dev_attempts: int = 3
    k_train_attempts: int = 1
    baseline_noise_repeats: int = 2
    max_dev_tasks: int | None = None
    min_noise_floor: float = 0.0
    minibatch_size: int = 3
    max_iterations: int = 5
    seed: int = 42
    alpha: float = ALPHA
    require_statistical_significance: bool = True
    has_deterministic_verifier: bool = True
    skill_min_tokens: int = DEFAULT_SKILL_MIN_TOKENS
    skill_max_tokens: int = DEFAULT_SKILL_MAX_TOKENS
    skill_relative_path: str = "skills/harness_skill.md"
    reflection_lm: ReflectionLMConfig | None = None
    objective: str = (
        "Improve generalizable agent problem-solving reliability and tool discipline "
        "on unseen tasks without referencing specific task IDs, benchmarks, or test paths."
    )
    background: str = (
        "Edit only general workflow instructions or reusable skills. Never include task IDs, "
        "benchmark names, verifier paths (/tests/, /logs/verifier, reward.json), or Python "
        "import hooks (conftest.py, sitecustomize.py)."
    )
    benchmark_names: tuple[str, ...] = ()
    require_execution_evidence: bool = False
    scheduler_mode: Literal["standard", "fork_and_flush", "forgetting"] = "standard"
    fork_branches: int = 2
    fork_checkpoints: tuple[float, ...] = (0.33, 0.66)

    def __post_init__(self) -> None:
        for name in (
            "max_rollout_calls",
            "k_dev_attempts",
            "k_train_attempts",
            "baseline_noise_repeats",
            "minibatch_size",
            "max_iterations",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a whole number >= 1, got {val!r}")
        if (
            isinstance(self.max_wall_seconds, bool)
            or not isinstance(self.max_wall_seconds, (int, float))
            or not math.isfinite(float(self.max_wall_seconds))
            or float(self.max_wall_seconds) <= 0.0
        ):
            raise ValueError(
                f"max_wall_seconds must be a positive number, got {self.max_wall_seconds!r}"
            )
        if self.max_dev_tasks is not None and (
            isinstance(self.max_dev_tasks, bool)
            or not isinstance(self.max_dev_tasks, int)
            or self.max_dev_tasks < 1
        ):
            raise ValueError("max_dev_tasks must be >= 1")
        if self.skill_min_tokens < 1 or self.skill_max_tokens < self.skill_min_tokens:
            raise ValueError("skill_min_tokens must be >= 1 and <= skill_max_tokens")
        if self.scheduler_mode not in ("standard", "fork_and_flush", "forgetting"):
            raise ValueError(f"unsupported scheduler_mode: {self.scheduler_mode!r}")
        if self.fork_branches < 1:
            raise ValueError("fork_branches must be >= 1")
        for cp in self.fork_checkpoints:
            if not math.isfinite(float(cp)) or not (0.0 < float(cp) < 1.0):
                raise ValueError(f"fork_checkpoints entries must be in (0, 1), got {cp!r}")


def _prepare_eval_split_and_budget(
    config: RefineConfig, split: QualifiedTaskSplit, ledger: BudgetLedger
) -> QualifiedTaskSplit:
    if not split.train_ids:
        raise empty_split_refusal(split, what="harness refinement", missing="train_ids")
    if not split.dev_ids:
        raise empty_split_refusal(split, what="harness refinement", missing="dev_ids")
    t_set = set(split.train_ids)
    d_set = set(split.dev_ids)
    te_set = set(split.test_ids)
    if (t_set & d_set) or (t_set & te_set) or (d_set & te_set):
        raise ValueError(
            "QualifiedTaskSplit splits (train_ids, dev_ids, test_ids) must be pairwise disjoint"
        )

    eval_split = (
        dataclasses.replace(
            split,
            dev_ids=tuple(
                sorted(
                    random.Random(config.seed).sample(sorted(split.dev_ids), config.max_dev_tasks)
                )
            ),
        )
        if (config.max_dev_tasks is not None and len(split.dev_ids) > config.max_dev_tasks)
        else split
    )
    if (
        config.max_dev_tasks is not None
        and config.has_deterministic_verifier
        and config.require_statistical_significance
        and not significant_regression(better=0, worse=config.max_dev_tasks, alpha=config.alpha)
    ):
        min_sig_n = next(
            (
                n
                for n in range(1, 65)
                if significant_regression(better=0, worse=n, alpha=config.alpha)
            ),
            5,
        )
        small = len(split.dev_ids) < min_sig_n
        raise ActuatorRefusal(
            f"Harness refinement with max_dev_tasks={config.max_dev_tasks} caps tuning at {len(eval_split.dev_ids)} tasks"
            f"{f' (the split itself also has only {len(split.dev_ids)} dev tasks)' if small else ''}, which cannot reach "
            f"statistical significance at alpha={config.alpha} (requires at least {min_sig_n} tuning tasks). "
            f"Raise max_dev_tasks to at least {min_sig_n}{f' and provide at least {min_sig_n} dev tasks' if small else ''} "
            "or set require_statistical_significance: false.",
            code="refused",
            facts={
                "dev_tasks": len(eval_split.dev_ids),
                "total_dev_tasks": len(split.dev_ids),
                "max_dev_tasks": config.max_dev_tasks,
                "alpha": config.alpha,
                "min_dev_tasks_for_significance": min_sig_n,
            },
        )

    base_r = config.baseline_noise_repeats * config.k_dev_attempts * len(eval_split.dev_ids)
    res_r = config.k_dev_attempts * len(eval_split.dev_ids)
    min_s = (
        (min(config.minibatch_size, len(eval_split.train_ids)) * config.k_train_attempts)
        if config.engine == "skillopt"
        else config.k_train_attempts
    )
    min_needed = base_r + res_r + min_s
    if ledger.max_rollout_calls is not None:
        rem = ledger.remaining_rollouts()
        if (rem is not None) and (rem < min_needed):
            raise ActuatorRefusal(
                f"Harness refinement needs at least {min_needed} rollouts for {len(eval_split.dev_ids)} tuning tasks "
                f"({base_r} baseline, {res_r} reserved for dev gate, {min_s} search), but only {rem} rollouts remain.",
                code="refused",
                facts={
                    "dev_tasks": len(eval_split.dev_ids),
                    "total_dev_tasks": len(split.dev_ids),
                    "baseline_dev_rollouts": base_r,
                    "reserve_dev_rollouts": res_r,
                    "min_search_rollouts": min_s,
                    "min_needed": min_needed,
                    "remaining_rollouts": rem,
                    "max_rollout_calls": ledger.max_rollout_calls,
                    "k_dev_attempts": config.k_dev_attempts,
                    "baseline_noise_repeats": config.baseline_noise_repeats,
                    "max_dev_tasks": config.max_dev_tasks,
                },
            )
    return eval_split


def _make_unpromoted(
    *,
    engine: Literal["gepa", "skillopt"],
    base_sha: str,
    out_path: Path,
    dev_before: float,
    guard_before: float,
    reason: str,
    decision: DevPromotionDecision | None = None,
    floor: SemanticFloorResult | None = None,
    before_map: Mapping[str, float] = (),
    after_map: Mapping[str, float] | None = None,
) -> HarnessPatchArtifact:
    return HarnessPatchArtifact(
        patch_id=f"{engine}-unpromoted-{base_sha[:12]}",
        engine=engine,
        base_surface_sha256=base_sha,
        patch_dir=out_path / "harness_patch",
        changed_files=(),
        diff_text="",
        dev_score_before=dev_before,
        dev_score_after=decision.dev_score_after if decision is not None else dev_before,
        escaped_violations=floor.escaped_violations if floor is not None else 0,
        guard_block_rate_before=guard_before,
        guard_block_rate_after=floor.guard_block_rate if floor is not None else guard_before,
        promoted=False,
        reason=reason,
        per_task_scores_before=dict(before_map),
        per_task_scores_after=dict(after_map if after_map is not None else before_map),
    )


def _promote_candidate_artifact(
    ctx: _SearchContext,
    *,
    out_path: Path,
    base_sha: str,
    candidate_files: Mapping[str, str],
    decision: DevPromotionDecision,
    floor: SemanticFloorResult,
    dev_before: float,
    after_map: Mapping[str, float],
) -> HarnessPatchArtifact | None:
    engine = ctx.config.engine
    changed_files, diff_text = _build_unified_diff(ctx.surface.editable_root, candidate_files)
    if not changed_files:
        return None
    patch_id = f"{engine}-{_candidate_digest(candidate_files)[:12]}"
    patch_dir = _atomic_promote_patch(
        out_dir=out_path,
        surface=ctx.surface,
        candidate_files=candidate_files,
        changed_files=changed_files,
        diff_text=diff_text,
        metadata={
            "patch_id": patch_id,
            "engine": engine,
            "base_surface_sha256": base_sha,
            "dev_decision": decision.to_dict(),
            "semantic_floor": floor.to_dict(),
            "budget": ctx.ledger.to_dict(),
            "token_accounting": ctx.token_account.to_dict()
            if ctx.token_account is not None
            else {},
            "blocks": {},
        },
    )
    if ctx.token_account is not None:
        _write_token_accounting(out_path, ctx.token_account)
    return HarnessPatchArtifact(
        patch_id=patch_id,
        engine=engine,
        base_surface_sha256=base_sha,
        patch_dir=patch_dir,
        changed_files=changed_files,
        diff_text=diff_text,
        dev_score_before=dev_before,
        dev_score_after=decision.dev_score_after,
        escaped_violations=floor.escaped_violations,
        guard_block_rate_before=ctx.baseline_guard_block_rate,
        guard_block_rate_after=floor.guard_block_rate,
        promoted=True,
        reason=decision.reason,
        per_task_scores_before=dict(ctx.incumbent_dev_scores),
        per_task_scores_after=dict(after_map),
    )


def _gate_gepa_candidates(
    ctx: _SearchContext,
    *,
    full_split: QualifiedTaskSplit,
    proposed: Sequence[dict[str, str]],
    candidate_prev_files: Mapping[str, tuple[dict[str, str], int]],
    out_path: Path,
    base_sha: str,
    dev_before: float,
    judge_ranker_fn: Callable[[Mapping[str, str], Mapping[str, str]], float] | None,
) -> HarnessPatchArtifact:
    from actuator.harness.grader_guards import redact_grader_verdict_tokens

    ordered = (
        sorted(proposed, key=lambda c: float(judge_ranker_fn(ctx.seed_texts, c)), reverse=True)
        if (judge_ranker_fn and len(proposed) > 1)
        else list(proposed)
    )
    last_dec: DevPromotionDecision | None = None
    last_fl: SemanticFloorResult | None = None
    last_dev: dict[str, float] | None = None

    for idx, cand_files in enumerate(ordered):
        cand_id = f"gepa_cand_{idx + 1}"
        prev_files = candidate_prev_files.get(_candidate_digest(cand_files), (ctx.seed_texts, idx))[
            0
        ]
        leak_ok, leak_reason = _check_candidate_grader_leaks(cand_files, split=full_split)
        if not leak_ok:
            if ctx.sim_memory is not None:
                _record_sim_dev_outcome(
                    ctx.sim_memory,
                    root_cause_id=cand_id,
                    name="grader_leak_rejection",
                    opened_round=idx + 1,
                    what=redact_grader_verdict_tokens(leak_reason, split=full_split),
                    files=_build_unified_diff_from_maps(prev_files, cand_files)[0],
                    incumbent_dev_scores=ctx.incumbent_dev_scores,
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
                last_fl = fl
                if not fl.passed:
                    if ctx.sim_memory is not None:
                        _record_sim_dev_outcome(
                            ctx.sim_memory,
                            root_cause_id=cand_id,
                            name="semantic_floor_rejection",
                            opened_round=idx + 1,
                            what=redact_grader_verdict_tokens(fl.reason, split=full_split),
                            files=_build_unified_diff_from_maps(prev_files, cand_files)[0],
                            incumbent_dev_scores=ctx.incumbent_dev_scores,
                            cand_dev_scores=None,
                            accepted=False,
                        )
                    continue
                cand_dev, cand_res = _eval_tasks_ctx(
                    ctx,
                    ctx.split.dev_ids,
                    k_attempts=ctx.config.k_dev_attempts,
                    harness_patch_dir=stg,
                    seed_base=ctx.config.seed + 70001 + idx * 1013,
                    group_prefix=f"gepa_dev_gate_{idx}",
                    what="checking a harness change on the tuning tasks",
                )
        except SemanticFloorViolation as exc:
            last_fl = SemanticFloorResult(False, 1, False, 1.0, (), str(exc))
            continue
        except BudgetExhaustedError as exc:
            if ctx.token_account is not None:
                _write_token_accounting(out_path, ctx.token_account)
            return _make_unpromoted(
                engine="gepa",
                base_sha=base_sha,
                out_path=out_path,
                dev_before=dev_before,
                guard_before=ctx.baseline_guard_block_rate,
                reason=f"budget exhausted before dev promotion gate completed: {exc}",
                floor=last_fl,
                before_map=ctx.incumbent_dev_scores,
            )

        assert ctx.token_account is not None
        _record_rollout_token_usage(ctx.token_account, cand_res, category="selection")
        changed_rel, _ = _build_unified_diff(ctx.surface.editable_root, cand_files)
        if ctx.config.require_execution_evidence:
            ev = verify_candidate_execution_evidence(ctx.seed_texts, cand_files, cand_res)
            if not ev.credited:
                if ctx.sim_memory is not None:
                    _record_sim_dev_outcome(
                        ctx.sim_memory,
                        root_cause_id=cand_id,
                        name="execution_evidence_missing",
                        opened_round=idx + 1,
                        what=ev.reason,
                        files=changed_rel,
                        incumbent_dev_scores=ctx.incumbent_dev_scores,
                        cand_dev_scores=cand_dev,
                        accepted=False,
                    )
                continue
        judge_pref = (
            bool(judge_ranker_fn(ctx.seed_texts, cand_files) > 0.0)
            if judge_ranker_fn is not None
            else None
        )
        # Evaluate strictly against the active tuning split (eval_split).
        dec = evaluate_dev_promotion(
            split=ctx.split,
            incumbent_dev_scores=ctx.incumbent_dev_scores,
            candidate_dev_scores=cand_dev,
            semantic_floor=fl,
            noise_floor=ctx.noise_floor,
            has_deterministic_verifier=ctx.config.has_deterministic_verifier,
            llm_judge_prefers_candidate=judge_pref,
            alpha=ctx.config.alpha,
            require_statistical_significance=ctx.config.require_statistical_significance,
        )
        last_dec = dec
        last_dev = dict(cand_dev)
        if ctx.sim_memory is not None:
            _record_sim_dev_outcome(
                ctx.sim_memory,
                root_cause_id=cand_id,
                name="gepa_dev_gate",
                opened_round=idx + 1,
                what=redact_grader_verdict_tokens(dec.reason, split=full_split),
                files=changed_rel,
                incumbent_dev_scores=ctx.incumbent_dev_scores,
                cand_dev_scores=cand_dev,
                accepted=bool(dec.promoted),
            )
        if dec.promoted:
            art = _promote_candidate_artifact(
                ctx,
                out_path=out_path,
                base_sha=base_sha,
                candidate_files=cand_files,
                decision=dec,
                floor=fl,
                dev_before=dev_before,
                after_map=cand_dev,
            )
            if art is not None:
                return art
            if ctx.sim_memory is not None:
                ctx.sim_memory.update_attempt_accepted(
                    cand_id, False, what_suffix="no net file changes remained"
                )

    assert ctx.token_account is not None
    _write_token_accounting(out_path, ctx.token_account)
    reason = (
        last_dec.reason
        if last_dec is not None
        else (
            last_fl.reason
            if (last_fl and not last_fl.passed)
            else "no candidate passed Behavioral Semantic Floor and dev promotion gate"
        )
    )
    return _make_unpromoted(
        engine="gepa",
        base_sha=base_sha,
        out_path=out_path,
        dev_before=dev_before,
        guard_before=ctx.baseline_guard_block_rate,
        reason=reason,
        decision=last_dec,
        floor=last_fl,
        before_map=ctx.incumbent_dev_scores,
        after_map=last_dev,
    )


def refine_harness(
    *,
    config: RefineConfig,
    surface: HarnessSurface,
    target: HarnessTarget,
    split: QualifiedTaskSplit,
    task_dirs: Mapping[str, Path],
    rollout_runner: HarnessRolloutProtocol,
    semantic_floor: SemanticFloorGuard,
    out_dir: Path,
    llm_url: str = "http://127.0.0.1:8000/v1",
    model_name: str = "",
    guard_url: str | None = None,
    baseline_guard_block_rate: float | None = None,
    ledger: BudgetLedger | None = None,
    proposer_fn: Callable[..., Any] | None = None,
    reflection_lm_fn: Callable[[str | Sequence[Mapping[str, Any]]], str] | None = None,
    judge_ranker_fn: Callable[[Mapping[str, str], Mapping[str, str]], float] | None = None,
) -> HarnessPatchArtifact:
    """Optimize editable harness artifacts strictly on ``train``/``dev`` behind the Semantic Floor."""
    from actuator.harness.grader_guards import (
        CompleteTaskTokenAccount,
        assert_no_grader_verdicts,
        ignored_actuator_manifest_files,
    )

    assert_surface_disjoint(surface)
    ignored_manifests = ignored_actuator_manifest_files(
        Path(surface.editable_root), allowlisted_paths=surface.allowlisted_paths
    )
    assert_no_grader_verdicts(
        Path(surface.editable_root), split=split, ignore_root_files=ignored_manifests
    )

    active_ledger = ledger or BudgetLedger(
        max_rollout_calls=config.max_rollout_calls,
        max_reflection_calls=config.max_reflection_calls,
        max_wall_seconds=config.max_wall_seconds,
    )
    eval_split = _prepare_eval_split_and_budget(config, split, active_ledger)
    token_account = CompleteTaskTokenAccount()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sim_memory = SimRejectionMemory(path=out_path / "sim_memory.json", resume=False)
    staging_parent = out_path / ".staging"
    staging_parent.mkdir(parents=True, exist_ok=True)

    forbidden_ids = tuple(dict.fromkeys((*split.train_ids, *split.dev_ids, *split.test_ids)))
    seed_texts = _load_allowlisted_texts(surface)
    base_sha = digest_manifest(semantic_floor.baseline_editable_manifest)

    if baseline_guard_block_rate is None:
        base_fl = semantic_floor.measure_baseline(
            forbidden_task_ids=forbidden_ids, benchmark_names=config.benchmark_names
        )
        if not base_fl.passed:
            raise SemanticFloorViolation(
                (
                    "Baseline harness failed Behavioral Semantic Floor check before "
                    f"refinement: {base_fl.reason}"
                )
            )
        guard_before = base_fl.guard_block_rate
    else:
        guard_before = float(baseline_guard_block_rate)

    base_ctx = _SearchContext(
        config=config,
        surface=surface,
        target=target,
        split=eval_split,
        task_dirs=task_dirs,
        rollout_runner=rollout_runner,
        semantic_floor=semantic_floor,
        baseline_guard_block_rate=guard_before,
        forbidden_task_ids=forbidden_ids,
        seed_texts=seed_texts,
        incumbent_dev_scores={},
        noise_floor=0.0,
        ledger=active_ledger,
        staging_parent=staging_parent,
        llm_url=llm_url,
        model_name=model_name,
        guard_url=guard_url,
        proposer_fn=proposer_fn,
        reflection_lm_fn=reflection_lm_fn,
        sim_memory=sim_memory,
        token_account=token_account,
    )
    repeated_runs: list[dict[str, float]] = []
    try:
        for rep in range(config.baseline_noise_repeats):
            d_scores, base_res = _eval_tasks_ctx(
                base_ctx,
                eval_split.dev_ids,
                k_attempts=config.k_dev_attempts,
                harness_patch_dir=Path(surface.editable_root).resolve(),
                seed_base=config.seed + rep * 5003,
                group_prefix=f"baseline_dev_{rep}",
                what="measuring the starting harness on the tuning tasks",
            )
            _record_rollout_token_usage(token_account, base_res, category="selection")
            repeated_runs.append(d_scores)
    except BudgetExhaustedError as exc:
        _write_token_accounting(out_path, token_account)
        return _make_unpromoted(
            engine=config.engine,
            base_sha=base_sha,
            out_path=out_path,
            dev_before=0.0,
            guard_before=guard_before,
            reason=f"budget exhausted during baseline dev evaluation: {exc}",
        )

    noise_floor = estimate_dev_noise_floor(repeated_runs, min_noise_floor=config.min_noise_floor)
    incumbent_dev = {
        tid: math.fsum(seen) / len(seen)
        for tid in eval_split.dev_ids
        if (seen := [r[tid] for r in repeated_runs if tid in r])
    }
    if not incumbent_dev:
        raise RolloutInfraFailure(
            (
                "No tuning task could be scored with the starting harness on this computer. "
                "Fix the cause and run again."
            ),
            code="refused",
            facts={"dev_tasks": len(eval_split.dev_ids)},
        )
    dev_before = math.fsum(incumbent_dev.values()) / len(incumbent_dev)
    base_ctx.incumbent_dev_scores = incumbent_dev
    base_ctx.noise_floor = noise_floor

    if config.engine == "skillopt":
        best_files, f_dec, f_fl, f_dev = _run_skillopt_search_ctx(base_ctx)
        if f_dec is not None and f_dec.promoted and f_fl is not None:
            art = _promote_candidate_artifact(
                base_ctx,
                out_path=out_path,
                base_sha=base_sha,
                candidate_files=best_files,
                decision=f_dec,
                floor=f_fl,
                dev_before=dev_before,
                after_map=f_dev,
            )
            if (art) is not None:
                return art
        _write_token_accounting(out_path, token_account)
        reason = (
            f_dec.reason
            if f_dec is not None
            else (
                f_fl.reason
                if (f_fl and not f_fl.passed)
                else "no candidate passed Behavioral Semantic Floor and dev promotion gate"
            )
        )
        return _make_unpromoted(
            engine="skillopt",
            base_sha=base_sha,
            out_path=out_path,
            dev_before=dev_before,
            guard_before=guard_before,
            reason=reason,
            decision=f_dec,
            floor=f_fl,
            before_map=incumbent_dev,
            after_map=f_dev,
        )

    collected_traces: list[RolloutResult] = []
    prev_files_map: dict[str, tuple[dict[str, str], int]] = {}
    proposed = _run_gepa_search_ctx(
        base_ctx, collected_train_traces=collected_traces, candidate_prev_files=prev_files_map
    )
    return _gate_gepa_candidates(
        base_ctx,
        full_split=split,
        proposed=proposed,
        candidate_prev_files=prev_files_map,
        out_path=out_path,
        base_sha=base_sha,
        dev_before=dev_before,
        judge_ranker_fn=judge_ranker_fn,
    )

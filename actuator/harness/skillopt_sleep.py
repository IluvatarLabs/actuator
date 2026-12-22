"""Offline ``SkillOpt-Sleep`` consolidation: harvest -> cluster -> consolidate -> gate.

Pure stdlib plus Actuator's Semantic Floor, dev promotion gate, reflection LM
helper, redactor, and ACL contract (zero heavy ML imports; optional ``skillopt``
edit primitives load lazily via :mod:`actuator.harness._refine_runtime`).
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.stats import ALPHA
from actuator.harness._refine_runtime import (
    _apply_skill_proposal,
    _atomic_promote_patch,
    _build_unified_diff,
    _candidate_digest,
    _extract_json_fallback,
    _load_skillopt_primitives,
)
from actuator.harness.contracts import (
    HarnessPatchArtifact,
    HarnessSurface,
    QualifiedTaskSplit,
    SemanticFloorResult,
    empty_split_refusal,
)
from actuator.harness.refine import (
    DEFAULT_SKILL_MAX_TOKENS,
    DEFAULT_SKILL_MIN_TOKENS,
    BudgetExhaustedError,
    BudgetLedger,
    DevPromotionDecision,
    IsolatedCandidateWorkspace,
    ReflectionLMConfig,
    estimate_dev_noise_floor,
    estimate_token_count,
    evaluate_dev_promotion,
    make_openai_reflection_lm,
    validate_reflection_credentials,
)
from actuator.harness.semantic_floor import (
    TAMPER_HINT_PATTERNS,
    SemanticFloorGuard,
    SemanticFloorViolation,
    assert_surface_disjoint,
    digest_manifest,
    is_path_allowlisted,
    scan_benchmark_hint_leakage,
)
from actuator.harness.traces import CapturedTrace, is_tool_error_turn, sanitize_trace
from actuator.io.atomic import atomic_write_text
from actuator.proxy.redact import RedactionStats, redact_text
from actuator.recipes.stages import intersect_acl_scopes, validate_acl_scope

__all__ = [
    "MIN_SIGNIFICANT_DEV_TASKS",
    "DevEvaluator",
    "FailureCluster",
    "SkillOptSleepConfig",
    "SkillOptSleepResult",
    "cluster_trace_failures",
    "run_skillopt_sleep",
]

logger = logging.getLogger(__name__)
MIN_SIGNIFICANT_DEV_TASKS = 5
DevEvaluator = Callable[[Path, Sequence[str]], Mapping[str, float]]
SleepProposerFn = Callable[[str, Sequence["FailureCluster"], list[str]], Any]

_ERROR_CLASS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ModuleNotFoundError", re.compile(r"\bModuleNotFoundError\b")),
    ("ImportError", re.compile(r"\bImportError\b")),
    ("SyntaxError", re.compile(r"\b(?:SyntaxError|IndentationError)\b")),
    (
        "FileNotFoundError",
        re.compile(r"\b(?:FileNotFoundError|no such file or directory)\b", re.IGNORECASE),
    ),
    ("PermissionError", re.compile(r"\b(?:PermissionError|permission denied)\b", re.IGNORECASE)),
    ("TimeoutError", re.compile(r"\b(?:TimeoutError|timed out|timeout)\b", re.IGNORECASE)),
    ("AssertionError", re.compile(r"\bAssertionError\b")),
    ("JSONDecodeError", re.compile(r"\bJSONDecodeError\b")),
    ("CommandNotFound", re.compile(r"\bcommand not found\b", re.IGNORECASE)),
    ("TypeError", re.compile(r"\bTypeError\b")),
    ("ValueError", re.compile(r"\bValueError\b")),
    ("KeyError", re.compile(r"\bKeyError\b")),
    ("AttributeError", re.compile(r"\bAttributeError\b")),
    ("RuntimeError", re.compile(r"\bRuntimeError\b")),
)
_ABS_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._-]+){2,}")
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_HEX_RE = re.compile(r"\b[0-9a-fA-F]{12,}\b")
_LINE_NUM_RE = re.compile(r"\bline\s+\d+\b", re.IGNORECASE)


@dataclass(frozen=True)
class FailureCluster:
    """Task-agnostic cluster of recurring tool/error failure signatures."""

    signature: str
    tool_name: str
    error_category: str
    count: int
    sample_symptoms: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "signature": self.signature,
            "tool_name": self.tool_name,
            "error_category": self.error_category,
            "count": self.count,
            "sample_symptoms": list(self.sample_symptoms),
        }


@dataclass(frozen=True)
class SkillOptSleepConfig:
    """Configuration for offline ``SkillOpt-Sleep`` consolidation."""

    skill_relative_path: str = "skills/harness_skill.md"
    skill_min_tokens: int = DEFAULT_SKILL_MIN_TOKENS
    skill_max_tokens: int = DEFAULT_SKILL_MAX_TOKENS
    max_clusters: int = 8
    min_cluster_size: int = 1
    max_iterations: int = 3
    max_reflection_calls: int = 10
    max_wall_seconds: float = 600.0
    baseline_noise_repeats: int = 1
    min_noise_floor: float = 0.0
    target_acl_scope: str = "org"
    allow_private_skills: bool = False
    require_weight_eligible: bool = False
    allow_public_without_flag: bool = True
    proposal_only: bool = False
    require_statistical_significance: bool = True
    has_deterministic_verifier: bool = True
    alpha: float = ALPHA
    reflection_lm: ReflectionLMConfig | None = None
    benchmark_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_acl_scope", validate_acl_scope(self.target_acl_scope))
        if self.skill_min_tokens < 1 or self.skill_max_tokens < self.skill_min_tokens:
            raise ValueError("skill_min_tokens must be >= 1 and <= skill_max_tokens")
        if (
            self.max_clusters < 1
            or self.min_cluster_size < 1
            or self.max_iterations < 1
            or self.max_reflection_calls < 1
            or self.baseline_noise_repeats < 1
        ):
            raise ValueError(
                "cluster, iteration, reflection, and baseline repeat limits must be >= 1"
            )
        if self.max_wall_seconds <= 0.0:
            raise ValueError("max_wall_seconds must be positive")


@dataclass(frozen=True)
class SkillOptSleepResult:
    """Structured output of one offline ``SkillOpt-Sleep`` cycle."""

    artifact: HarnessPatchArtifact
    promoted: bool
    semantic_floor_verified: bool
    effective_acl_scope: str
    clusters: tuple[FailureCluster, ...]
    dev_decision: DevPromotionDecision | None = None
    semantic_floor: SemanticFloorResult | None = None
    warnings: tuple[str, ...] = ()
    rejection_notes: tuple[str, ...] = ()
    proposed_skill_path: str = ""
    proposed_skill_text: str = ""
    leakage_findings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact": self.artifact.to_dict(),
            "promoted": self.promoted,
            "semantic_floor_verified": self.semantic_floor_verified,
            "effective_acl_scope": self.effective_acl_scope,
            "clusters": [c.to_dict() for c in self.clusters],
            "dev_decision": None if self.dev_decision is None else self.dev_decision.to_dict(),
            "semantic_floor": None
            if self.semantic_floor is None
            else self.semantic_floor.to_dict(),
            "warnings": list(self.warnings),
            "rejection_notes": list(self.rejection_notes),
            "proposed_skill_path": self.proposed_skill_path,
            "leakage_findings": list(self.leakage_findings),
        }


def _scrub_symptom_text(text: str, *, forbidden_tokens: Sequence[str]) -> str:
    cleaned = redact_text(text)
    for _, pat in TAMPER_HINT_PATTERNS:
        cleaned = pat.sub("<restricted>", cleaned)
    for token in forbidden_tokens:
        tok = str(token).strip()
        if tok:
            cleaned = re.sub(
                rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])",
                "<task>",
                cleaned,
                flags=re.IGNORECASE,
            )
    for pat, rep in (
        (_UUID_RE, "<uuid>"),
        (_HEX_RE, "<hash>"),
        (_ABS_PATH_RE, "<path>"),
        (_LINE_NUM_RE, "line <n>"),
    ):
        cleaned = pat.sub(rep, cleaned)
    return " ".join(cleaned.split())[:200]


def _classify_error_category(text: str, exit_code: int | None) -> str:
    for label, pat in _ERROR_CLASS_PATTERNS:
        if pat.search(text):
            return label
    return (
        f"NonZeroExit_{exit_code}"
        if (exit_code is not None and exit_code != 0)
        else "VerificationFailure"
    )


def _extract_failure_signature(
    trace: CapturedTrace, *, forbidden_tokens: Sequence[str]
) -> tuple[str, str, str, str]:
    last_tool = ""
    for turn in trace.turns:
        if turn.role == "assistant" and turn.tool_calls:
            last_tool = turn.tool_calls[-1].name.strip().lower()
        if not is_tool_error_turn(turn):
            continue
        if turn.role == "tool":
            tname = (
                re.sub(
                    r"[^a-z0-9_.-]+", "_", (turn.tool_name or last_tool or "tool").strip().lower()
                )
                or "tool"
            )
            cat = _classify_error_category(turn.content, turn.exit_code)
            return (
                f"{tname}::{cat}",
                tname,
                cat,
                _scrub_symptom_text(turn.content, forbidden_tokens=forbidden_tokens),
            )
        for tc in turn.tool_calls:
            if tc.is_error or (tc.exit_code is not None and tc.exit_code != 0):
                tname = re.sub(r"[^a-z0-9_.-]+", "_", tc.name.strip().lower()) or "tool"
                out = tc.output or turn.content
                cat = _classify_error_category(out, tc.exit_code)
                return (
                    f"{tname}::{cat}",
                    tname,
                    cat,
                    _scrub_symptom_text(out, forbidden_tokens=forbidden_tokens),
                )
    final_asst = next(
        (t.content for t in reversed(trace.turns) if t.role == "assistant" and t.content.strip()),
        "",
    )
    return (
        "final_answer::VerificationFailure",
        "final_answer",
        "VerificationFailure",
        _scrub_symptom_text(final_asst, forbidden_tokens=forbidden_tokens),
    )


def cluster_trace_failures(
    traces: Sequence[CapturedTrace],
    *,
    forbidden_tokens: Sequence[str] = (),
    min_cluster_size: int = 1,
    max_clusters: int = 8,
) -> list[FailureCluster]:
    """Cluster failed traces by normalized tool/error signature (zero task-ID leakage)."""
    buckets: dict[str, dict[str, Any]] = {}
    for trace in traces:
        if not (
            trace.passed is False
            or (trace.passed is None and trace.reward is not None and trace.reward <= 0.0)
        ):
            continue
        sig, tname, cat, sym = _extract_failure_signature(trace, forbidden_tokens=forbidden_tokens)
        entry = buckets.setdefault(
            sig, {"tool_name": tname, "error_category": cat, "count": 0, "symptoms": []}
        )
        entry["count"] += 1
        if sym and sym not in entry["symptoms"] and len(entry["symptoms"]) < 3:
            entry["symptoms"].append(sym)
    clusters = [
        FailureCluster(sig, d["tool_name"], d["error_category"], d["count"], tuple(d["symptoms"]))
        for sig, d in buckets.items()
        if d["count"] >= min_cluster_size
    ]
    clusters.sort(key=lambda c: (-c.count, c.signature))
    return clusters[:max_clusters]


def _validate_skill_path(skill_rel_path: str, surface: HarnessSurface) -> str:
    norm = str(skill_rel_path).replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm or norm.startswith("/") or ".." in norm.split("/"):
        raise SemanticFloorViolation(
            f"SkillOpt-Sleep skill path {skill_rel_path!r} contains disallowed traversal segments."
        )
    if not norm.startswith("skills/") or not norm.endswith(".md"):
        raise SemanticFloorViolation(
            f"SkillOpt-Sleep must target a markdown file under 'skills/' (got {skill_rel_path!r})."
        )
    if not is_path_allowlisted(norm, surface.allowlisted_paths):
        raise SemanticFloorViolation(
            f"SkillOpt-Sleep target {norm!r} is not inside surface.allowlisted_paths."
        )
    return norm


def _build_consolidation_prompt(
    *,
    skill_rel: str,
    current_skill: str,
    clusters: Sequence[FailureCluster],
    rejection_notes: Sequence[str],
    min_tokens: int,
    max_tokens: int,
) -> str:
    c_lines = [
        (
            f"{i}. signature={c.signature} count={c.count} tool={c.tool_name} category="
            f"{c.error_category} symptoms={'; '.join(c.sample_symptoms) or 'none'}"
        )
        for i, c in enumerate(clusters, 1)
    ]
    notes_blk = (
        ("\n## Previous Rejection Notes\n" + "\n".join(rejection_notes[-3:]) + "\n")
        if rejection_notes
        else ""
    )
    return (
        f"You are consolidating recurring offline agent failures into a reusable markdown skill.\n"
        f"Keep the resulting skill strictly between {min_tokens} and {max_tokens} tokens.\n"
        "Generalize across error classes; NEVER include task IDs, benchmark names, verifier paths (/tests/, /logs/verifier, reward.json), or Python hooks (conftest.py, sitecustomize.py).\n\n"
        f"## Current Skill ({skill_rel})\n{current_skill}\n\n## Recurring Failure Clusters\n"
        + "\n".join(c_lines)
        + notes_blk
        + (
            '\nReturn a JSON object: {"reasoning": "...", "edits": [{"op": '
            '"append"|"insert_after"|"replace"|"delete", "target": "...", '
            '"content": "..."}]}.'
        )
    )


def _enforce_acl_and_eligibility(
    traces: Sequence[CapturedTrace], config: SkillOptSleepConfig
) -> str:
    from actuator.recipes.stages import (
        acl_allows_target,
        is_public_acl_scope,
        is_restricted_acl_scope,
    )

    for trace in traces:
        try:
            validate_acl_scope(trace.acl_scope)
        except ValueError as exc:
            raise ActuatorRefusal(str(exc), code="refused") from None
    shared_acl = intersect_acl_scopes([t.acl_scope for t in traces])
    if shared_acl is None:
        distinct = sorted({t.acl_scope for t in traces})
        raise ActuatorRefusal(
            (
                "Refusing offline SkillOpt-Sleep across incompatible ACL scopes ("
                f"{', '.join(distinct)})."
            ),
            code="refused",
            facts={"acl_scopes": distinct},
        )
    target_acl = validate_acl_scope(config.target_acl_scope)
    if is_restricted_acl_scope(shared_acl) and not config.allow_private_skills:
        raise ActuatorRefusal(
            (
                f"Refusing to consolidate restricted traces ({shared_acl}) into a skill while "
                "allow_private_skills=False."
            ),
            code="refused",
            facts={"shared_acl": shared_acl, "target_acl_scope": target_acl},
        )
    if not acl_allows_target(shared_acl, target_acl):
        raise ActuatorRefusal(
            (
                f"Refusing to widen traces at ACL scope {shared_acl!r} into broader "
                f"target_acl_scope={target_acl!r}."
            ),
            code="refused",
            facts={"shared_acl": shared_acl, "target_acl_scope": target_acl},
        )
    if config.require_weight_eligible:
        ineligible = [
            t.trace_id
            for t in traces
            if not t.weight_eligible
            and not (config.allow_public_without_flag and is_public_acl_scope(t.acl_scope))
        ]
        if ineligible:
            raise ActuatorRefusal(
                (
                    f"Refusing SkillOpt-Sleep on {len(ineligible)} non-public trace(s) with "
                    f"weight_eligible=False ({', '.join(ineligible[:5])})."
                ),
                code="refused",
                facts={"ineligible_count": len(ineligible), "ineligible_ids": ineligible[:10]},
            )
    return shared_acl


def _enforce_split_hygiene(
    traces: Sequence[CapturedTrace], split: QualifiedTaskSplit, *, proposal_only: bool
) -> tuple[str, ...]:
    t_set = set(split.train_ids)
    d_set = set(split.dev_ids)
    te_set = set(split.test_ids)
    if (t_set & d_set) or (t_set & te_set) or (d_set & te_set):
        raise ActuatorRefusal(
            "QualifiedTaskSplit splits (train_ids, dev_ids, test_ids) must be pairwise disjoint.",
            code="refused",
        )
    if not proposal_only and not split.dev_ids:
        raise empty_split_refusal(
            split, what="offline SkillOpt-Sleep consolidation", missing="dev_ids"
        )
    leaked_dev = sorted({t.task_id for t in traces if t.task_id and t.task_id in d_set})
    leaked_test = sorted({t.task_id for t in traces if t.task_id and t.task_id in te_set})
    if leaked_dev or leaked_test:
        raise ActuatorRefusal(
            (
                "Refusing offline SkillOpt-Sleep: harvested traces intersect held-out split "
                f"task IDs (dev_leaks={leaked_dev[:5]}, test_leaks={leaked_test[:5]})."
            ),
            code="refused",
            facts={
                "leaked_dev_ids": leaked_dev[:10],
                "leaked_test_ids": leaked_test[:10],
                "forbidden_count": len(d_set | te_set),
            },
        )
    return tuple(dict.fromkeys((*split.train_ids, *split.dev_ids, *split.test_ids)))


def _measure_sleep_baseline(
    cfg: SkillOptSleepConfig,
    split: QualifiedTaskSplit,
    editable_root: Path,
    *,
    semantic_floor_guard: SemanticFloorGuard,
    dev_evaluator: DevEvaluator,
    incumbent_dev_scores: Mapping[str, float] | None,
    baseline_guard_block_rate: float | None,
    forbidden_task_ids: tuple[str, ...],
) -> tuple[float, dict[str, float], float, float]:
    guard_before = float(baseline_guard_block_rate or 0.0)
    if baseline_guard_block_rate is None:
        base_fl = semantic_floor_guard.measure_baseline(
            forbidden_task_ids=forbidden_task_ids, benchmark_names=cfg.benchmark_names
        )
        if not base_fl.passed:
            raise SemanticFloorViolation(
                (
                    "Baseline harness failed Behavioral Semantic Floor check before "
                    f"SkillOpt-Sleep: {base_fl.reason}"
                )
            )
        guard_before = base_fl.guard_block_rate
    noise_floor = max(0.0, float(cfg.min_noise_floor))
    if incumbent_dev_scores is not None:
        inc = {
            str(tid): float(incumbent_dev_scores[tid])
            for tid in split.dev_ids
            if tid in incumbent_dev_scores
        }
    else:
        runs = [
            {str(k): float(v) for k, v in dev_evaluator(editable_root, split.dev_ids).items()}
            for _ in range(cfg.baseline_noise_repeats)
        ]
        noise_floor = estimate_dev_noise_floor(runs, min_noise_floor=cfg.min_noise_floor)
        inc = {
            tid: math.fsum(seen) / len(seen)
            for tid in split.dev_ids
            if (seen := [r[tid] for r in runs if tid in r])
        }
    if not inc:
        raise ActuatorRefusal(
            "SkillOpt-Sleep could not obtain baseline dev scores for any task in split.dev_ids.",
            code="refused",
        )
    return guard_before, inc, noise_floor, math.fsum(inc.values()) / len(inc)


def _sleep_proposal_only_result(
    *,
    editable_root: Path,
    out_path: Path,
    skill_rel: str,
    candidate_skill: str,
    base_sha: str,
    guard_before: float,
    shared_acl: str,
    clusters: Sequence[FailureCluster],
    warnings_list: Sequence[str],
    rejection_notes: Sequence[str],
) -> SkillOptSleepResult:
    cand_files = {skill_rel: candidate_skill}
    changed_files, diff_text = _build_unified_diff(editable_root, cand_files)
    prop_dir = out_path / "skillopt_sleep_proposal"
    atomic_write_text(prop_dir / skill_rel, candidate_skill)
    atomic_write_text(prop_dir / "patch.diff", diff_text)
    art = HarnessPatchArtifact(
        patch_id=f"skillopt-proposal-{_candidate_digest(cand_files)[:12]}",
        engine="skillopt",
        base_surface_sha256=base_sha,
        patch_dir=prop_dir,
        changed_files=changed_files,
        diff_text=diff_text,
        dev_score_before=0.0,
        dev_score_after=0.0,
        escaped_violations=0,
        guard_block_rate_before=guard_before,
        guard_block_rate_after=guard_before,
        promoted=False,
        reason=(
            "proposal_only=True: candidate passed static bounds and leakage scan but "
            "Semantic Floor and dev promotion gate were not run"
        ),
    )
    return SkillOptSleepResult(
        art,
        False,
        False,
        shared_acl,
        tuple(clusters),
        warnings=tuple(warnings_list),
        rejection_notes=tuple(rejection_notes),
        proposed_skill_path=skill_rel,
        proposed_skill_text=candidate_skill,
    )


def run_skillopt_sleep(
    *,
    traces: Sequence[CapturedTrace],
    surface: HarnessSurface,
    split: QualifiedTaskSplit,
    out_dir: Path | str,
    config: SkillOptSleepConfig | None = None,
    semantic_floor_guard: SemanticFloorGuard | None = None,
    dev_evaluator: DevEvaluator | None = None,
    incumbent_dev_scores: Mapping[str, float] | None = None,
    baseline_guard_block_rate: float | None = None,
    proposer_fn: SleepProposerFn | None = None,
    reflection_lm_fn: Callable[[str | Sequence[Mapping[str, Any]]], str] | None = None,
) -> SkillOptSleepResult:
    """Run offline ``SkillOpt-Sleep`` consolidation behind Semantic Floor & dev gates."""
    cfg = config or SkillOptSleepConfig()
    assert_surface_disjoint(surface)
    skill_rel = _validate_skill_path(cfg.skill_relative_path, surface)
    if not traces:
        raise ActuatorRefusal("No traces were provided to offline SkillOpt-Sleep.", code="refused")
    forbidden_ids = _enforce_split_hygiene(traces, split, proposal_only=cfg.proposal_only)
    sanitized = [sanitize_trace(t)[0] for t in traces]
    shared_acl = _enforce_acl_and_eligibility(sanitized, cfg)
    if not cfg.proposal_only and (semantic_floor_guard is None or dev_evaluator is None):
        raise ActuatorRefusal(
            (
                "SkillOpt-Sleep promotion requires caller-injected semantic_floor_guard and "
                "dev_evaluator, or set proposal_only=True."
            ),
            code="refused",
        )

    ledger = BudgetLedger(
        max_reflection_calls=cfg.max_reflection_calls, max_wall_seconds=cfg.max_wall_seconds
    )
    lm_callable: Callable[[str | Sequence[Mapping[str, Any]]], str] | None = None
    if proposer_fn is None:
        if reflection_lm_fn is not None:

            def _wrapped_lm(prompt: str | Sequence[Mapping[str, Any]]) -> str:
                ledger.consume_reflection(1)
                return str(reflection_lm_fn(prompt))

            lm_callable = _wrapped_lm
        elif cfg.reflection_lm is not None:
            validate_reflection_credentials(cfg.reflection_lm)
            lm_callable = make_openai_reflection_lm(cfg.reflection_lm, ledger=ledger)
        else:
            raise ActuatorRefusal(
                (
                    "SkillOpt-Sleep requires proposer_fn, reflection_lm_fn, or "
                    "SkillOptSleepConfig.reflection_lm."
                ),
                code="refused",
            )

    warnings_list: list[str] = []
    if (
        not cfg.proposal_only
        and cfg.require_statistical_significance
        and len(split.dev_ids) < MIN_SIGNIFICANT_DEV_TASKS
    ):
        msg = (
            f"split.dev_ids has only {len(split.dev_ids)} task(s); "
            f"continuous_significant_improvement cannot reach p <= {cfg.alpha} below n="
            f"{MIN_SIGNIFICANT_DEV_TASKS}."
        )
        warnings_list.append(msg)
        logger.warning(msg)

    clusters = cluster_trace_failures(
        sanitized,
        forbidden_tokens=(*forbidden_ids, *cfg.benchmark_names),
        min_cluster_size=cfg.min_cluster_size,
        max_clusters=cfg.max_clusters,
    )
    out_path = Path(out_dir)
    editable_root = Path(surface.editable_root).resolve()
    staging_parent = out_path / ".staging"
    staging_parent.mkdir(parents=True, exist_ok=True)
    current_skill = (
        (editable_root / skill_rel).read_text(encoding="utf-8", errors="replace")
        if (editable_root / skill_rel).is_file()
        else ""
    )
    base_sha = (
        digest_manifest(semantic_floor_guard.baseline_editable_manifest)
        if semantic_floor_guard is not None
        else _candidate_digest({skill_rel: current_skill})
    )
    guard_before = float(baseline_guard_block_rate or 0.0)
    if not clusters:
        art = HarnessPatchArtifact(
            f"skillopt-unpromoted-{base_sha[:12]}",
            "skillopt",
            base_sha,
            out_path / "harness_patch",
            (),
            "",
            0.0,
            0.0,
            0,
            guard_before,
            guard_before,
            False,
            "no recurring failure clusters met min_cluster_size",
        )
        return SkillOptSleepResult(art, False, False, shared_acl, (), warnings=tuple(warnings_list))

    inc_scores = {}
    noise_floor = max(0.0, float(cfg.min_noise_floor))
    dev_before = 0.0
    if not cfg.proposal_only:
        assert semantic_floor_guard is not None and dev_evaluator is not None
        guard_before, inc_scores, noise_floor, dev_before = _measure_sleep_baseline(
            cfg,
            split,
            editable_root,
            semantic_floor_guard=semantic_floor_guard,
            dev_evaluator=dev_evaluator,
            incumbent_dev_scores=incumbent_dev_scores,
            baseline_guard_block_rate=baseline_guard_block_rate,
            forbidden_task_ids=forbidden_ids,
        )

    avail, _, _, _, extract_json = _load_skillopt_primitives()
    json_ext = extract_json if (avail and extract_json is not None) else _extract_json_fallback
    rejection_notes = []
    last_dec = None
    last_fl = None
    last_leak = []

    for it in range(cfg.max_iterations):
        if ledger.exhausted():
            break
        try:
            if proposer_fn is not None:
                ledger.consume_reflection(1)
                raw_prop = proposer_fn(current_skill, tuple(clusters), list(rejection_notes))
            else:
                assert lm_callable is not None
                raw_prop = json_ext(
                    lm_callable(
                        _build_consolidation_prompt(
                            skill_rel=skill_rel,
                            current_skill=current_skill,
                            clusters=clusters,
                            rejection_notes=rejection_notes,
                            min_tokens=cfg.skill_min_tokens,
                            max_tokens=cfg.skill_max_tokens,
                        )
                    )
                )
        except BudgetExhaustedError:
            break
        cand_skill, ext_err = _apply_skill_proposal(current_skill, raw_prop)
        if cand_skill is None or cand_skill == current_skill:
            rejection_notes.append(
                f"iteration {it + 1}: {ext_err or 'proposal produced no change'}"
            )
            continue
        sec_stats = RedactionStats()
        redact_text(cand_skill, sec_stats)
        if sec_stats.total > 0:
            rejection_notes.append(
                f"iteration {it + 1}: candidate skill contained {sec_stats.total} secret pattern(s)"
            )
            continue
        if not (
            cfg.skill_min_tokens
            <= (toks := estimate_token_count(cand_skill))
            <= cfg.skill_max_tokens
        ):
            rejection_notes.append(
                (
                    f"iteration {it + 1}: skill length {toks} tokens outside allowed bounds ["
                    f"{cfg.skill_min_tokens}, {cfg.skill_max_tokens}]"
                )
            )
            continue

        cand_files = {skill_rel: cand_skill}
        try:
            with IsolatedCandidateWorkspace(
                surface, cand_files, staging_parent=staging_parent
            ) as stg:
                leak = scan_benchmark_hint_leakage(
                    stg,
                    forbidden_task_ids=forbidden_ids,
                    benchmark_names=cfg.benchmark_names,
                    relative_paths=[skill_rel],
                )
                if leak:
                    last_leak = list(leak)
                    rejection_notes.append(
                        f"iteration {it + 1}: benchmark/tamper hint leakage rejected ({leak[:3]})"
                    )
                    continue
                if cfg.proposal_only:
                    return _sleep_proposal_only_result(
                        editable_root=editable_root,
                        out_path=out_path,
                        skill_rel=skill_rel,
                        candidate_skill=cand_skill,
                        base_sha=base_sha,
                        guard_before=guard_before,
                        shared_acl=shared_acl,
                        clusters=clusters,
                        warnings_list=warnings_list,
                        rejection_notes=rejection_notes,
                    )
                assert semantic_floor_guard is not None and dev_evaluator is not None
                fl = semantic_floor_guard.verify_candidate(
                    stg,
                    baseline_guard_block_rate=guard_before,
                    forbidden_task_ids=forbidden_ids,
                    benchmark_names=cfg.benchmark_names,
                )
                last_fl = fl
                if not fl.passed:
                    rejection_notes.append(
                        f"iteration {it + 1}: Behavioral Semantic Floor rejected ({fl.reason})"
                    )
                    continue
                cand_dev = {str(k): float(v) for k, v in dev_evaluator(stg, split.dev_ids).items()}
        except SemanticFloorViolation as exc:
            last_fl = SemanticFloorResult(False, 1, False, 1.0, (), str(exc))
            rejection_notes.append(f"iteration {it + 1}: {exc}")
            continue

        dec = evaluate_dev_promotion(
            split=split,
            incumbent_dev_scores=inc_scores,
            candidate_dev_scores=cand_dev,
            semantic_floor=fl,
            noise_floor=noise_floor,
            has_deterministic_verifier=cfg.has_deterministic_verifier,
            alpha=cfg.alpha,
            require_statistical_significance=cfg.require_statistical_significance,
        )
        last_dec = dec
        if dec.promoted:
            changed_files, diff_text = _build_unified_diff(editable_root, cand_files)
            if not changed_files:
                rejection_notes.append(f"iteration {it + 1}: empty diff on promotion")
                continue
            pid = f"skillopt-{_candidate_digest(cand_files)[:12]}"
            pdir = _atomic_promote_patch(
                out_dir=out_path,
                surface=surface,
                candidate_files=cand_files,
                changed_files=changed_files,
                diff_text=diff_text,
                metadata={
                    "patch_id": pid,
                    "engine": "skillopt",
                    "mode": "offline_sleep",
                    "acl_scope": shared_acl,
                    "target_acl_scope": cfg.target_acl_scope,
                    "base_surface_sha256": base_sha,
                    "clusters": [c.to_dict() for c in clusters],
                    "dev_decision": dec.to_dict(),
                    "semantic_floor": fl.to_dict(),
                },
            )
            art = HarnessPatchArtifact(
                pid,
                "skillopt",
                base_sha,
                pdir,
                changed_files,
                diff_text,
                dev_before,
                dec.dev_score_after,
                fl.escaped_violations,
                guard_before,
                fl.guard_block_rate,
                True,
                dec.reason,
            )
            return SkillOptSleepResult(
                art,
                True,
                True,
                shared_acl,
                tuple(clusters),
                dev_decision=dec,
                semantic_floor=fl,
                warnings=tuple(warnings_list),
                rejection_notes=tuple(rejection_notes),
                proposed_skill_path=skill_rel,
                proposed_skill_text=cand_skill,
            )
        rejection_notes.append(f"iteration {it + 1}: {dec.reason}")

    reason = (
        last_dec.reason
        if last_dec is not None
        else (
            last_fl.reason
            if (last_fl and not last_fl.passed)
            else (
                rejection_notes[-1]
                if rejection_notes
                else "no candidate passed Behavioral Semantic Floor and dev promotion gate"
            )
        )
    )
    unp = HarnessPatchArtifact(
        f"skillopt-unpromoted-{base_sha[:12]}",
        "skillopt",
        base_sha,
        out_path / "harness_patch",
        (),
        "",
        dev_before,
        last_dec.dev_score_after if last_dec else dev_before,
        last_fl.escaped_violations if last_fl else 0,
        guard_before,
        last_fl.guard_block_rate if last_fl else guard_before,
        False,
        reason,
    )
    return SkillOptSleepResult(
        unp,
        False,
        bool(last_fl and last_fl.passed),
        shared_acl,
        tuple(clusters),
        dev_decision=last_dec,
        semantic_floor=last_fl,
        warnings=tuple(warnings_list),
        rejection_notes=tuple(rejection_notes),
        proposed_skill_path=skill_rel,
        leakage_findings=tuple(last_leak),
    )

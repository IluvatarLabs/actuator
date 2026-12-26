"""Offline SkillOpt-Sleep: group past failures, write one skill about them, and gate it on dev."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from pydantic import AfterValidator
from pydantic.dataclasses import dataclass as checked

from actuator.errors import ActuatorRefusal
from actuator.harness import _refine_runtime as runtime, contracts, traces as trace_files
from actuator.harness.grader_guards import TAMPER_RULES, name_rules
from actuator.harness.semantic_floor import SemanticFloorGuard, assert_surface_disjoint
from actuator.harness._traces_records import CapturedTrace, is_tool_error_turn
from actuator.proxy.redact import redact_text
from actuator.recipes.schema.fields import option
from actuator.recipes.stages import acl_allows_target, is_restricted_acl_scope, validate_acl_scope

logger = logging.getLogger(__name__)
MIN_SIGNIFICANT_DEV_TASKS = 5
_PURPOSE = (
    "You are consolidating recurring offline agent failures into a reusable markdown skill that "
    "generalizes across error classes."
)
_ERROR_NAME = re.compile(r"\b[A-Za-z_]\w*(?:Error|Exception)\b")
_ERROR_WORDS = {
    "no such file or directory": "FileNotFoundError",
    "permission denied": "PermissionError",
    "timed out": "TimeoutError",
    "timeout": "TimeoutError",
    "command not found": "CommandNotFound",
}
_ONE_OFFS = [
    ("<uuid>", re.compile(r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", re.I)),
    ("<hash>", re.compile(r"\b[0-9a-f]{12,}\b", re.I)),
    ("<path>", re.compile(r"(?:/[a-z0-9._-]+){2,}", re.I)),
    ("line <n>", re.compile(r"\bline\s+\d+\b", re.I)),
]


@dataclass(frozen=True)
class FailureCluster(contracts.JsonRecord):
    signature: str
    tool_name: str
    error_category: str
    count: int
    sample_symptoms: tuple[str, ...] = ()


@checked(frozen=True)
class SkillOptSleepConfig(runtime.SkillSearchConfig):
    max_clusters: Annotated[contracts.Count, option("Kinds of failure it learns from.")] = 8
    min_cluster_size: Annotated[contracts.Count, option("Failures that make a kind.")] = 1
    max_iterations: Annotated[contracts.Count, option("Rounds of the search.")] = 3
    max_reflection_calls: Annotated[
        contracts.Count, option("Times it may ask the stronger model.")
    ] = 10
    max_wall_seconds: Annotated[contracts.Seconds, option("Seconds it may take.")] = 600.0
    baseline_noise_repeats: Annotated[
        contracts.Count, option("Times the program is measured as it is.")
    ] = 1
    target_acl_scope: Annotated[
        str, AfterValidator(validate_acl_scope), option("Who may read the skill.")
    ] = "org"
    allow_private_skills: Annotated[bool, option("Learn from runs that few may read.")] = False
    require_weight_eligible: Annotated[bool, option("Use only runs that may be trained on.")] = (
        False
    )
    allow_public_without_flag: Annotated[bool, option("Use public runs that do not say so.")] = True
    proposal_only: Annotated[bool, option("Propose, and change nothing.")] = False
    has_deterministic_verifier: Annotated[
        bool, option("The dev tasks are graded by a fixed check.")
    ] = True


@dataclass(frozen=True)
class SkillOptSleepResult(contracts.JsonRecord):
    artifact: contracts.HarnessPatchArtifact
    promoted: bool
    semantic_floor_verified: bool
    effective_acl_scope: str
    clusters: tuple[FailureCluster, ...]
    dev_decision: runtime.DevPromotionDecision | None = None
    semantic_floor: contracts.SemanticFloorResult | None = None
    warnings: tuple[str, ...] = ()
    rejection_notes: tuple[str, ...] = ()
    proposed_skill_path: str = ""
    proposed_skill_text: str = contracts.unsaved(default="")
    leakage_findings: tuple[str, ...] = ()
    skipped_unknown_outcome_count: int = 0


def _first_failure(trace: CapturedTrace) -> tuple[str, str, int | None]:
    last_tool = ""
    for turn in trace.turns:
        if turn.tool_calls:
            last_tool = turn.tool_calls[-1].name
        if turn.role == "tool" and is_tool_error_turn(turn):
            return turn.tool_name or last_tool, turn.content, turn.exit_code
        for call in turn.tool_calls:
            if call.is_error or call.exit_code:
                return call.name, call.output or turn.content, call.exit_code
    said = [t.content for t in trace.turns if t.role == "assistant" and t.content.strip()]
    return "final_answer", said[-1] if said else "", None


def _cluster_failures(
    traces: Sequence[CapturedTrace], config: SkillOptSleepConfig, task_ids: Sequence[str]
) -> list[FailureCluster]:
    hidden = [("<restricted>", rule) for _, rule in TAMPER_RULES]
    hidden += [
        ("<task>", rule) for _, rule in name_rules("task", (*task_ids, *config.benchmark_names))
    ]
    hidden += _ONE_OFFS
    groups: dict[tuple[str, str], list[str]] = {}
    for trace in (t for t in traces if t.passed is False):
        tool, output, exit_code = _first_failure(trace)
        tool = re.sub(r"[^a-z0-9_.-]+", "_", tool.strip().lower()) or "tool"
        named = _ERROR_NAME.findall(output)
        said = (k for w, k in _ERROR_WORDS.items() if w in output.lower())
        kind = named[-1] if named else next(said, exit_code and f"NonZeroExit_{exit_code}")
        kind = "VerificationFailure" if tool == "final_answer" or not kind else kind
        symptom = redact_text(output)
        for shown, rule in hidden:
            symptom = rule.sub(shown, symptom)
        groups.setdefault((tool, kind), []).append(" ".join(symptom.split())[:200])
    clusters = [
        FailureCluster(f"{t}::{k}", t, k, len(seen), tuple(dict.fromkeys(filter(None, seen)))[:3])
        for (t, k), seen in groups.items()
        if len(seen) >= config.min_cluster_size
    ]
    return sorted(clusters, key=lambda c: (-c.count, c.signature))[: config.max_clusters]


def _prepare_sleep_traces(
    traces: Sequence[CapturedTrace],
    split: contracts.QualifiedTaskSplit,
    config: SkillOptSleepConfig,
    judged: bool,
) -> tuple[list[CapturedTrace], str, int, list[str]]:
    if not traces:
        raise ActuatorRefusal("No traces were provided to offline SkillOpt-Sleep.")
    contracts.check_split(
        split, "offline SkillOpt-Sleep consolidation", *(["dev_ids"] if judged else [])
    )
    tasks = {t.task_id for t in traces}
    dev = sorted(tasks & set(split.dev_ids))
    test = sorted(tasks & set(split.test_ids))
    if dev or test:
        raise ActuatorRefusal(
            "Refusing offline SkillOpt-Sleep: harvested traces intersect held-out split task IDs "
            f"(dev_leaks={dev[:5]}, test_leaks={test[:5]})."
        )
    cleaned = [trace_files.sanitize_trace(t)[0] for t in traces]
    need = config.require_weight_eligible
    pub = config.allow_public_without_flag
    shared = trace_files.shared_trace_scope(cleaned, "offline SkillOpt-Sleep", need, pub)
    if is_restricted_acl_scope(shared) and not config.allow_private_skills:
        raise ActuatorRefusal(
            f"Refusing to consolidate restricted traces ({shared}) into a skill while "
            "allow_private_skills=False."
        )
    if not acl_allows_target(shared, config.target_acl_scope):
        raise ActuatorRefusal(
            f"Refusing to widen traces at ACL scope {shared!r} into broader "
            f"target_acl_scope={config.target_acl_scope!r}."
        )
    unknown = sum(t.passed is None for t in cleaned)
    warnings: list[str] = []
    if unknown:
        warnings.append(
            f"{unknown} of {len(cleaned)} captured trace(s) had unknown outcome (neither "
            "passed nor failed) and were skipped during failure clustering; label or grade them "
            "with passed/reward to include them."
        )
    if (
        judged
        and len(split.dev_ids) < MIN_SIGNIFICANT_DEV_TASKS
        and config.require_statistical_significance
    ):
        warnings.append(
            f"split.dev_ids has only {len(split.dev_ids)} task(s); "
            f"continuous_significant_improvement cannot reach p <= {config.alpha} below "
            f"n={MIN_SIGNIFICANT_DEV_TASKS}."
        )
    for msg in warnings:
        logger.warning(msg)
    return cleaned, shared, unknown, warnings


def run_skillopt_sleep(
    *,
    traces: Sequence[CapturedTrace],
    surface: contracts.HarnessSurface,
    split: contracts.QualifiedTaskSplit,
    out_dir: Path | str,
    config: SkillOptSleepConfig | None = None,
    semantic_floor_guard: SemanticFloorGuard | None = None,
    dev_evaluator: Callable[[Path, Sequence[str]], Mapping[str, float]] | None = None,
    incumbent_dev_scores: Mapping[str, float] | None = None,
    baseline_guard_block_rate: float | None = None,
    proposer_fn: Callable[[str, Sequence[FailureCluster], list[str]], Any] | None = None,
    reflection_lm_fn: runtime.ReflectionLM | None = None,
) -> SkillOptSleepResult:
    """Turn recurring failures in old traces into one skill, gated on dev (or proposal_only)."""
    config = config or SkillOptSleepConfig()
    assert_surface_disjoint(surface)
    judged = not config.proposal_only
    if judged and (semantic_floor_guard is None or dev_evaluator is None):
        raise ActuatorRefusal(
            "SkillOpt-Sleep promotion requires caller-injected semantic_floor_guard and "
            "dev_evaluator, or set proposal_only=True."
        )
    ids = (*split.train_ids, *split.dev_ids, *split.test_ids)
    rate = baseline_guard_block_rate
    gate = runtime.CandidateGate(
        surface, semantic_floor_guard, split, ids, config, Path(out_dir), "SkillOpt-Sleep", rate
    )
    traces, shared, unknown, warnings = _prepare_sleep_traces(traces, split, config, judged)
    ledger = runtime.BudgetLedger(None, config.max_reflection_calls, config.max_wall_seconds)
    ask = None
    if proposer_fn is None:
        ask = runtime.reflection_model(
            "SkillOpt-Sleep", config.reflection_lm, reflection_lm_fn, ledger
        )
    editor = runtime.SkillEditor(gate, ledger, _PURPOSE, proposer_fn, ask)
    start = {editor.path: runtime.read_surface_texts(surface).get(editor.path, "")}
    clusters = _cluster_failures(traces, config, ids)
    writer = runtime.PatchWriter(gate, "skillopt")

    def score_dev(patch: Path) -> tuple[Mapping[str, float], tuple[()]]:
        return dev_evaluator(patch, split.dev_ids), ()

    noise_floor = config.min_noise_floor
    if judged and clusters:
        gate.baseline_block_rate()
        root = Path(surface.editable_root).resolve()
        given = incumbent_dev_scores is not None
        runs = (
            [incumbent_dev_scores]
            if given
            else [score_dev(root)[0] for _ in range(config.baseline_noise_repeats)]
        )
        empty = ActuatorRefusal(
            "SkillOpt-Sleep could not obtain baseline dev scores for any task in split.dev_ids."
        )
        writer.dev_before, noise_floor = runtime.measure_baseline_dev(
            runs, split.dev_ids, minimum=noise_floor, estimate_noise=not given, empty_error=empty
        )
    shown = "\n".join(
        f"{n}. signature={c.signature} count={c.count} tool={c.tool_name} "
        f"category={c.error_category} symptoms={'; '.join(c.sample_symptoms) or 'none'}"
        for n, c in enumerate(clusters, 1)
    )
    notes: list[str] = []
    leaks: tuple[str, ...] = ()
    outcome: runtime.GateOutcome | None = None
    artifact: contracts.HarnessPatchArtifact | None = None
    proposed = ""

    def attempt(index: int) -> bool:
        nonlocal leaks, outcome, artifact, proposed
        try:
            files = editor.propose(start, "Recurring Failure Clusters", clusters, shown, notes)
        except runtime.ProposalRejected as exc:
            leaks = exc.findings or leaks
            notes.append(f"iteration {index + 1}: {exc}")
            return False
        if not judged:
            artifact = writer.propose(files, "skillopt_sleep_proposal")
        else:
            outcome = gate.check(files, writer.dev_before, score_dev, noise_floor=noise_floor)
            if not outcome.promoted:
                held = "" if outcome.floor.passed else "Behavioral Semantic Floor rejected: "
                notes.append(f"iteration {index + 1}: {held}{outcome.reason}")
                return False
            access = {"acl_scope": shared, "target_acl_scope": config.target_acl_scope}
            seen = [c.to_dict() for c in clusters]
            artifact = writer.publish(files, outcome, mode="offline_sleep", clusters=seen, **access)
        proposed = files[editor.path]
        return True

    if clusters:
        runtime.run_rounds(attempt, rounds=config.max_iterations, ledger=ledger)
    if artifact is None:
        reason = "no recurring failure clusters met min_cluster_size"
        if clusters:
            reason = (
                outcome.reason if outcome else (notes[-1] if notes else "no candidate was proposed")
            )
        elif unknown:
            reason = (
                f"{reason} ({unknown} of {len(traces)} trace(s) had unknown outcome; "
                "label or grade them before running SkillOpt-Sleep)"
            )
        artifact = writer.unpromoted(outcome, reason)
    return SkillOptSleepResult(
        artifact,
        promoted=artifact.promoted,
        semantic_floor_verified=outcome is not None and outcome.floor.passed,
        effective_acl_scope=shared,
        clusters=tuple(clusters),
        dev_decision=outcome.decision if outcome else None,
        semantic_floor=outcome.floor if outcome else None,
        warnings=tuple(warnings),
        rejection_notes=tuple(notes),
        proposed_skill_path=editor.path,
        proposed_skill_text=proposed,
        leakage_findings=() if proposed else leaks,
        skipped_unknown_outcome_count=unknown,
    )

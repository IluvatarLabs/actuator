"""Brightendata 4-stage rule admission gate for modular harness optimization.

Implements the pure-stdlib 4-stage verification pipeline inspired by
Brightendata (``arXiv:2611.15268``), composed directly on top of Actuator's
Behavioral Semantic Floor and unified ``dev`` promotion gate:

1. :func:`stage1_static_check`: enforces token bounds, surface disjointness,
   allowlisted target path, zero task-ID/tamper leakage across ALL
   ``train | dev | test`` IDs, and non-contradiction against existing rules.
2. :func:`stage2_counterexample_review`: checks the candidate rule against
   **train-only** passing/counterexample traces (failing closed on any
   ``dev_ids | test_ids`` intersection) via a deterministic check plus an
   optional reflection LM review.
3. :func:`stage3_paired_verify`: verifies on **train-only** paired evaluations
   that the candidate rule fixes the triggering failure cluster without
   regressing paired train controls.
4. :func:`stage4_noise_calibrated_dev_gate`: invokes
   :func:`evaluate_dev_promotion` on ``split.dev_ids`` with
   :class:`SemanticFloorResult`, explicit ``noise_floor``, transparent
   ``require_statistical_significance``, and small-``dev`` power diagnostics
   when ``len(split.dev_ids) < 5``.

This block is opt-in and OFF by default (:attr:`BrightendataGateConfig.enabled`).
"""

from __future__ import annotations

import json
import math
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.eval.stats import ALPHA
from actuator.harness.blocks.coevo_router import (
    SplitLeakError,
    _assert_train_only_traces,
)
from actuator.harness.contracts import (
    HarnessSurface,
    QualifiedTaskSplit,
    RolloutResult,
    SemanticFloorResult,
)
from actuator.harness.refine import (
    BudgetExhaustedError,
    BudgetLedger,
    DevPromotionDecision,
    estimate_token_count,
    evaluate_dev_promotion,
)
from actuator.harness.semantic_floor import (
    SemanticFloorViolation,
    assert_surface_disjoint,
    is_path_allowlisted,
    scan_benchmark_hint_leakage,
)

__all__ = [
    "SMALL_DEV_WARNING_THRESHOLD",
    "BrightendataGateConfig",
    "CandidateRule",
    "RuleAdmissionDecision",
    "StageCheckResult",
    "admit_rule",
    "stage1_static_check",
    "stage2_counterexample_review",
    "stage3_paired_verify",
    "stage4_noise_calibrated_dev_gate",
]

SMALL_DEV_WARNING_THRESHOLD = 5
_EPS = 1e-9

_NEGATIVE_DIRECTIVE_RE = re.compile(
    r"\b(?:never|do\s+not|don't|must\s+not|avoid|forbid|disable|prohibit)\s+([^.;!\n]{2,120})",
    re.IGNORECASE,
)
_POSITIVE_DIRECTIVE_RE = re.compile(
    r"(?:\b(?:always|must|prefer|enable|require|ensure\s+you)\s+([^.;!\n]{2,120}))"
    r"|(?:^(?:[-*]\s+)?(?:use|run|call|keep|include|verify)\s+([^.;!\n]{2,120}))",
    re.IGNORECASE | re.MULTILINE,
)
_FORBID_TOOL_RE = re.compile(
    r"\b(?:never|do\s+not|don't|avoid|forbid|prohibit)\s+(?:use|call|run|invoke|execute)\s+"
    r"`?([A-Za-z0-9_.-]+)`?",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "for",
        "of",
        "in",
        "on",
        "at",
        "by",
        "with",
        "from",
        "and",
        "or",
        "that",
        "this",
        "it",
        "be",
        "is",
        "are",
        "you",
        "your",
        "any",
        "all",
    }
)


@dataclass(frozen=True)
class BrightendataGateConfig:
    """Opt-in configuration for the Brightendata 4-stage rule admission gate (OFF by default)."""

    enabled: bool = False
    min_rule_tokens: int = 8
    max_rule_tokens: int = 400
    min_cluster_fix_rate: float = 0.5
    max_control_regression: float = 0.0
    noise_floor: float = 0.0
    require_statistical_significance: bool = True
    alpha: float = ALPHA

    def __post_init__(self) -> None:
        if self.min_rule_tokens < 1 or self.max_rule_tokens < self.min_rule_tokens:
            raise ValueError("max_rule_tokens must be >= min_rule_tokens >= 1")
        if not math.isfinite(self.min_cluster_fix_rate) or not (
            0.0 < self.min_cluster_fix_rate <= 1.0
        ):
            raise ValueError("min_cluster_fix_rate must be in (0.0, 1.0]")
        if not math.isfinite(self.max_control_regression) or self.max_control_regression < 0.0:
            raise ValueError("max_control_regression must be finite and non-negative")
        if not math.isfinite(self.noise_floor) or self.noise_floor < 0.0:
            raise ValueError("noise_floor must be finite and non-negative")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0.0, 1.0)")


@dataclass(frozen=True)
class CandidateRule:
    """One candidate harness rule submitted to the 4-stage admission pipeline."""

    rule_id: str
    text: str
    target_path: str
    trigger_task_ids: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not str(self.rule_id).strip():
            raise ValueError("rule_id must be non-empty")
        if not str(self.target_path).strip():
            raise ValueError("target_path must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "text": self.text,
            "target_path": self.target_path,
            "trigger_task_ids": list(self.trigger_task_ids),
            "tags": list(self.tags),
            "tokens": estimate_token_count(self.text),
        }


@dataclass(frozen=True)
class StageCheckResult:
    """Outcome of a single stage in the Brightendata 4-stage admission gate."""

    stage: str
    passed: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "passed": self.passed,
            "reason": self.reason,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class RuleAdmissionDecision:
    """Final admission verdict from :func:`admit_rule` across all executed stages."""

    admitted: bool
    rule_id: str
    failed_stage: str | None
    stages: tuple[StageCheckResult, ...]
    dev_decision: DevPromotionDecision | None = None
    reason: str = ""
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "rule_id": self.rule_id,
            "failed_stage": self.failed_stage,
            "stages": [stage.to_dict() for stage in self.stages],
            "dev_decision": self.dev_decision.to_dict() if self.dev_decision else None,
            "reason": self.reason,
            "notes": list(self.notes),
        }


def _normalize_clause_tokens(clause: str) -> frozenset[str]:
    words = [w for w in _WORD_RE.findall(clause.lower()) if w not in _STOPWORDS and len(w) > 1]
    return frozenset(words)


def _extract_directives(text: str) -> list[tuple[int, frozenset[str], str]]:
    """Extract ``(polarity, content_tokens, raw_clause)`` tuples from rule prose."""
    directives: list[tuple[int, frozenset[str], str]] = []
    # Match negative directives first so "must not X" is not misread as positive "must X".
    neg_spans: list[tuple[int, int]] = []
    for match in _NEGATIVE_DIRECTIVE_RE.finditer(text):
        neg_spans.append(match.span())
        tokens = _normalize_clause_tokens(match.group(1))
        if tokens:
            directives.append((-1, tokens, match.group(0).strip()))
    for match in _POSITIVE_DIRECTIVE_RE.finditer(text):
        start, end = match.span()
        if any(ns <= start < ne or ns < end <= ne for ns, ne in neg_spans):
            continue
        clause = match.group(1) if match.group(1) is not None else (match.group(2) or "")
        if clause.lower().startswith("not "):
            continue
        tokens = _normalize_clause_tokens(clause)
        if tokens:
            directives.append((1, tokens, match.group(0).strip()))
    return directives


def _detect_rule_contradiction(
    candidate_text: str,
    existing_texts: Sequence[str],
) -> str | None:
    norm_cand = " ".join(candidate_text.lower().split())
    cand_directives = _extract_directives(candidate_text)

    for idx, existing in enumerate(existing_texts):
        norm_exist = " ".join(existing.lower().split())
        if norm_cand == norm_exist:
            return f"candidate duplicates existing rule at index {idx}"
        exist_directives = _extract_directives(existing)
        for c_pol, c_toks, c_raw in cand_directives:
            for e_pol, e_toks, e_raw in exist_directives:
                if c_pol == e_pol:
                    continue
                inter = c_toks & e_toks
                if not inter:
                    continue
                union = c_toks | e_toks
                jaccard = len(inter) / len(union)
                overlap_min = len(inter) / min(len(c_toks), len(e_toks))
                if jaccard >= 0.5 or (len(inter) >= 2 and overlap_min >= 0.75):
                    return (
                        f"contradicts existing rule at index {idx}: "
                        f"{c_raw!r} conflicts with {e_raw!r}"
                    )
    return None


def _normalize_relative_target(raw_path: str) -> str | None:
    cleaned = str(raw_path).strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.rstrip("/")
    if not cleaned or cleaned.startswith("/"):
        return None
    parts = cleaned.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    return cleaned


def stage1_static_check(
    candidate: CandidateRule,
    *,
    surface: HarnessSurface,
    split: QualifiedTaskSplit,
    existing_rules: Sequence[CandidateRule | str] = (),
    min_tokens: int = 8,
    max_tokens: int = 400,
    benchmark_names: Sequence[str] = (),
    contradiction_checker: Callable[[str, Sequence[str]], str | None] | None = None,
) -> StageCheckResult:
    """Stage 1: token bounds, surface/allowlist safety, leakage scan, and non-contradiction."""
    if not isinstance(split, QualifiedTaskSplit):
        raise TypeError("split must be a QualifiedTaskSplit instance")
    if min_tokens < 1 or max_tokens < min_tokens:
        raise ValueError("max_tokens must be >= min_tokens >= 1")

    reasons: list[str] = []
    details: dict[str, Any] = {}

    # 1. Surface disjointness against read-only Behavioral Semantic Floor.
    try:
        assert_surface_disjoint(surface)
    except SemanticFloorViolation as exc:
        reasons.append(f"surface disjointness violation: {exc}")
        details["semantic_floor_error"] = str(exc)

    # 2. Target path must stay strictly inside surface.allowlisted_paths.
    rel_target = _normalize_relative_target(candidate.target_path)
    if rel_target is None:
        reasons.append(
            f"target_path {candidate.target_path!r} must be a relative path without traversal"
        )
    else:
        try:
            allowed = is_path_allowlisted(rel_target, surface.allowlisted_paths)
        except SemanticFloorViolation as exc:
            allowed = False
            reasons.append(f"invalid allowlist configuration: {exc}")
        if not allowed:
            reasons.append(
                f"target_path {rel_target!r} is outside surface.allowlisted_paths "
                f"{list(surface.allowlisted_paths)}"
            )
        details["target_path"] = rel_target

    # 3. Token length bounds.
    tokens = estimate_token_count(candidate.text)
    details["tokens"] = tokens
    if tokens < min_tokens or tokens > max_tokens:
        reasons.append(
            f"rule token count {tokens} outside allowed bounds [{min_tokens}, {max_tokens}]"
        )

    # 4. Scan across ALL train | dev | test task IDs + TAMPER_HINT_PATTERNS.
    all_ids = tuple(sorted(set(split.train_ids) | set(split.dev_ids) | set(split.test_ids)))
    with tempfile.TemporaryDirectory(prefix="actuator_bd_stage1_") as tmp_dir:
        rule_file = Path(tmp_dir) / "candidate_rule.md"
        rule_file.write_text(candidate.text, encoding="utf-8")
        leakage = scan_benchmark_hint_leakage(
            rule_file,
            forbidden_task_ids=all_ids,
            benchmark_names=benchmark_names,
        )
    if leakage:
        reasons.append(f"benchmark/task/tamper leakage detected: {leakage[:4]}")
        details["leakage"] = leakage

    # 5. Non-contradiction against existing rules.
    existing_texts = [
        rule.text if isinstance(rule, CandidateRule) else str(rule)
        for rule in existing_rules
    ]
    contradiction = _detect_rule_contradiction(candidate.text, existing_texts)
    if contradiction is None and contradiction_checker is not None:
        contradiction = contradiction_checker(candidate.text, existing_texts)
    if contradiction is not None:
        reasons.append(f"rule contradiction: {contradiction}")
        details["contradiction"] = contradiction

    if reasons:
        return StageCheckResult(
            stage="stage1_static_check",
            passed=False,
            reason="; ".join(reasons),
            details=details,
        )
    return StageCheckResult(
        stage="stage1_static_check",
        passed=True,
        reason="static check passed (bounds, allowlist, zero leakage, non-contradictory)",
        details=details,
    )


def _default_counterexample_check(
    candidate: CandidateRule,
    traces: Sequence[RolloutResult | Mapping[str, Any]],
) -> tuple[bool, str]:
    """Deterministic check: reject rules forbidding tools relied upon by passing train traces."""
    forbidden_tools = {m.group(1).strip().lower() for m in _FORBID_TOOL_RE.finditer(candidate.text)}
    if not forbidden_tools:
        return True, "no forbidden tool conflicts in train counterexamples"

    used_in_passing: dict[str, list[str]] = {}
    for trace in traces:
        if isinstance(trace, Mapping):
            tid = str(trace.get("task_id", ""))
            ok = bool(trace.get("ok", True))
            corr = float(trace.get("correctness", trace.get("reward", 0.0)))
            turns = trace.get("turns", ()) or ()
            extra_tools = trace.get("tools_used", ()) or ()
        else:
            tid = trace.task_id
            ok = trace.ok
            corr = float(trace.correctness)
            turns = trace.turns
            extra_tools = ()

        if not ok or not math.isfinite(corr) or corr < 1.0 - _EPS:
            continue

        trace_tools: set[str] = {str(t).strip().lower() for t in extra_tools if str(t).strip()}
        for turn in turns:
            calls = (
                turn.get("tool_calls", ())
                if isinstance(turn, Mapping)
                else getattr(turn, "tool_calls", ())
            ) or ()
            for call in calls:
                if isinstance(call, Mapping):
                    name = call.get("name") or call.get("tool") or ""
                    if isinstance(name, str) and name.strip():
                        trace_tools.add(name.strip().lower())

        conflicts = forbidden_tools & trace_tools
        for tool in sorted(conflicts):
            used_in_passing.setdefault(tool, []).append(tid)

    if used_in_passing:
        summary = ", ".join(
            f"{tool} (used in passing train tasks {sorted(set(tids))[:3]})"
            for tool, tids in sorted(used_in_passing.items())
        )
        return False, f"candidate rule forbids tool(s) required by passing train traces: {summary}"
    return True, "no forbidden tool conflicts in train counterexamples"


def _parse_reflection_verdict(raw_reply: str) -> tuple[bool, str]:
    text = str(raw_reply or "").strip()
    if not text:
        return False, "reflection review returned an empty reply (fail closed)"
    if text.startswith("{"):
        try:
            payload = json.loads(text)
            if isinstance(payload, Mapping) and "conflict" in payload:
                conflict = bool(payload["conflict"])
                reason = str(payload.get("reason") or "").strip()
                if conflict:
                    return False, f"reflection review flagged conflict: {reason or 'unspecified'}"
                return True, f"reflection review passed: {reason or 'no conflict'}"
        except json.JSONDecodeError:
            pass
    upper = text.upper()
    first_token = upper.split(None, 1)[0].strip(":,.;")
    if first_token in ("PASS", "OK", "APPROVE", "APPROVED", "ACCEPT", "ACCEPTED"):
        return True, f"reflection review passed: {text[:200]}"
    if first_token in ("FAIL", "REJECT", "REJECTED", "CONFLICT", "BLOCK"):
        return False, f"reflection review rejected candidate: {text[:200]}"
    return False, f"reflection review returned ambiguous verdict (fail closed): {text[:160]}"


def stage2_counterexample_review(
    candidate: CandidateRule,
    counterexample_traces: Sequence[RolloutResult | Mapping[str, Any]],
    *,
    split: QualifiedTaskSplit,
    deterministic_check: (
        Callable[[CandidateRule, Sequence[RolloutResult | Mapping[str, Any]]], tuple[bool, str]]
        | None
    ) = None,
    reflection_lm: Callable[[str], str] | None = None,
    budget: BudgetLedger | None = None,
) -> StageCheckResult:
    """Stage 2: check candidate rule against **train-only** counterexample traces.

    Raises :class:`SplitLeakError` fail-closed if ANY trace or
    ``candidate.trigger_task_ids`` intersects ``split.dev_ids | split.test_ids``
    or lies outside ``split.train_ids``.
    """
    dev_or_test = set(split.dev_ids) | set(split.test_ids)
    leaked_triggers = sorted(set(candidate.trigger_task_ids) & dev_or_test)
    if leaked_triggers:
        raise SplitLeakError(
            f"Split hygiene violation in stage2_counterexample_review: candidate.trigger_task_ids "
            f"contains dev/test IDs ({leaked_triggers[:5]}).",
            code="refused",
            facts={"leaked_trigger_ids": leaked_triggers[:5]},
        )
    if split.train_ids and candidate.trigger_task_ids:
        unknown_triggers = sorted(set(candidate.trigger_task_ids) - set(split.train_ids))
        if unknown_triggers:
            raise SplitLeakError(
                f"Split hygiene violation in stage2_counterexample_review: "
                f"candidate.trigger_task_ids contains IDs outside split.train_ids "
                f"({unknown_triggers[:5]}).",
                code="refused",
                facts={"unknown_trigger_ids": unknown_triggers[:5]},
            )

    trace_ids = _assert_train_only_traces(
        counterexample_traces,
        split,
        context="stage2_counterexample_review",
    )

    checker = deterministic_check if deterministic_check is not None else _default_counterexample_check
    det_ok, det_reason = checker(candidate, counterexample_traces)
    details: dict[str, Any] = {
        "n_train_counterexamples": len(trace_ids),
        "deterministic_passed": bool(det_ok),
        "deterministic_reason": det_reason,
    }
    if not det_ok:
        return StageCheckResult(
            stage="stage2_counterexample_review",
            passed=False,
            reason=f"counterexample review failed: {det_reason}",
            details=details,
        )

    if reflection_lm is not None:
        if budget is not None:
            try:
                budget.consume_reflection(1)
            except BudgetExhaustedError as exc:
                details["reflection_skipped_budget"] = str(exc)
                return StageCheckResult(
                    stage="stage2_counterexample_review",
                    passed=False,
                    reason=f"counterexample reflection review blocked by budget: {exc}",
                    details=details,
                )
        summaries: list[str] = []
        for idx, trace in enumerate(counterexample_traces[:8]):
            tid = trace_ids[idx]
            corr = (
                trace.get("correctness", trace.get("reward", 0.0))
                if isinstance(trace, Mapping)
                else trace.correctness
            )
            n_calls = (
                trace.get("n_tool_calls", 0)
                if isinstance(trace, Mapping)
                else trace.n_tool_calls
            )
            summaries.append(f"- train_trace[{idx}] (correctness={corr}, tool_calls={n_calls}, id={tid})")
        prompt = (
            "Review whether the candidate harness rule conflicts with these passing training "
            "traces. Reply with JSON {\"conflict\": true|false, \"reason\": \"...\"}.\n\n"
            f"Candidate rule ({candidate.rule_id}):\n{candidate.text}\n\n"
            "Training counterexamples:\n" + ("\n".join(summaries) if summaries else "- none")
        )
        raw_reply = reflection_lm(prompt)
        ref_ok, ref_reason = _parse_reflection_verdict(raw_reply)
        details["reflection_passed"] = ref_ok
        details["reflection_reason"] = ref_reason
        if not ref_ok:
            return StageCheckResult(
                stage="stage2_counterexample_review",
                passed=False,
                reason=ref_reason,
                details=details,
            )

    return StageCheckResult(
        stage="stage2_counterexample_review",
        passed=True,
        reason=f"counterexample review passed on {len(trace_ids)} train-only trace(s)",
        details=details,
    )


def _assert_train_only_score_map(
    scores: Mapping[str, float],
    *,
    split: QualifiedTaskSplit,
    name: str,
) -> dict[str, float]:
    dev_set = set(split.dev_ids)
    test_set = set(split.test_ids)
    train_set = set(split.train_ids)
    keys = set(scores.keys())

    leaked_test = sorted(keys & test_set)
    if leaked_test:
        raise SplitLeakError(
            f"Split hygiene violation in stage3_paired_verify: {name} contains untouched test IDs "
            f"({leaked_test[:5]}).",
            code="refused",
            facts={"name": name, "leaked_test_ids": leaked_test[:5]},
        )
    leaked_dev = sorted(keys & dev_set)
    if leaked_dev:
        raise SplitLeakError(
            f"Split hygiene violation in stage3_paired_verify: {name} contains dev IDs "
            f"({leaked_dev[:5]}); stage 3 must evaluate train-only tasks.",
            code="refused",
            facts={"name": name, "leaked_dev_ids": leaked_dev[:5]},
        )
    extra = sorted(keys - train_set)
    if extra:
        raise SplitLeakError(
            f"Split hygiene violation in stage3_paired_verify: {name} contains task IDs outside "
            f"split.train_ids ({extra[:5]}).",
            code="refused",
            facts={"name": name, "extra_ids": extra[:5]},
        )

    cleaned: dict[str, float] = {}
    for tid, val in scores.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(f"{name}[{tid!r}] must be a finite float, got {val!r}")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"{name}[{tid!r}] must be finite, got {val!r}")
        cleaned[str(tid)] = fval
    return cleaned


def stage3_paired_verify(
    candidate: CandidateRule,
    *,
    split: QualifiedTaskSplit,
    cluster_before: Mapping[str, float],
    cluster_after: Mapping[str, float],
    control_before: Mapping[str, float],
    control_after: Mapping[str, float],
    min_cluster_fix_rate: float = 0.5,
    max_control_regression: float = 0.0,
) -> StageCheckResult:
    """Stage 3: verify the rule fixes the train-only failure cluster without hurting train controls."""
    if not isinstance(split, QualifiedTaskSplit):
        raise TypeError("split must be a QualifiedTaskSplit instance")
    if not math.isfinite(min_cluster_fix_rate) or not (0.0 < min_cluster_fix_rate <= 1.0):
        raise ValueError("min_cluster_fix_rate must be in (0.0, 1.0]")
    if not math.isfinite(max_control_regression) or max_control_regression < 0.0:
        raise ValueError("max_control_regression must be finite and non-negative")

    c_before = _assert_train_only_score_map(cluster_before, split=split, name="cluster_before")
    c_after = _assert_train_only_score_map(cluster_after, split=split, name="cluster_after")
    ctrl_before = _assert_train_only_score_map(control_before, split=split, name="control_before")
    ctrl_after = _assert_train_only_score_map(control_after, split=split, name="control_after")

    if set(c_before) != set(c_after):
        raise ValueError(
            "stage3_paired_verify requires identical task keys in cluster_before and cluster_after"
        )
    if set(ctrl_before) != set(ctrl_after):
        raise ValueError(
            "stage3_paired_verify requires identical task keys in control_before and control_after"
        )
    if not c_before:
        return StageCheckResult(
            stage="stage3_paired_verify",
            passed=False,
            reason="paired train verification requires at least one triggering cluster task",
            details={"rule_id": candidate.rule_id, "n_cluster": 0},
        )

    cluster_ids = sorted(c_before)
    cluster_fixed = [tid for tid in cluster_ids if c_after[tid] > c_before[tid] + _EPS]
    cluster_regressed = [tid for tid in cluster_ids if c_after[tid] < c_before[tid] - _EPS]
    fix_rate = len(cluster_fixed) / len(cluster_ids)
    cluster_mean_delta = (
        math.fsum(c_after[tid] - c_before[tid] for tid in cluster_ids) / len(cluster_ids)
    )

    control_ids = sorted(ctrl_before)
    control_regressed = [
        tid
        for tid in control_ids
        if (ctrl_before[tid] - ctrl_after[tid]) > max_control_regression + _EPS
    ]
    max_ctrl_drop = max(
        (max(0.0, ctrl_before[tid] - ctrl_after[tid]) for tid in control_ids),
        default=0.0,
    )
    control_mean_delta = (
        math.fsum(ctrl_after[tid] - ctrl_before[tid] for tid in control_ids) / len(control_ids)
        if control_ids
        else 0.0
    )

    details: dict[str, Any] = {
        "rule_id": candidate.rule_id,
        "n_cluster": len(cluster_ids),
        "n_cluster_fixed": len(cluster_fixed),
        "cluster_fix_rate": round(fix_rate, 4),
        "cluster_mean_delta": round(cluster_mean_delta, 4),
        "cluster_regressed": cluster_regressed,
        "n_controls": len(control_ids),
        "control_regressed": control_regressed,
        "max_control_drop": round(max_ctrl_drop, 4),
        "control_mean_delta": round(control_mean_delta, 4),
    }

    reasons: list[str] = []
    if not cluster_fixed or fix_rate < min_cluster_fix_rate - _EPS or cluster_mean_delta <= _EPS:
        reasons.append(
            f"triggering train cluster insufficiently fixed "
            f"(fixed={len(cluster_fixed)}/{len(cluster_ids)}, "
            f"rate={fix_rate:.2f} < {min_cluster_fix_rate:.2f}, "
            f"mean_delta={cluster_mean_delta:+.4f})"
        )
    if cluster_regressed:
        reasons.append(f"triggering train cluster regressed on {cluster_regressed}")
    if control_regressed or (-control_mean_delta > max_control_regression + _EPS):
        reasons.append(
            f"paired train controls regressed on {control_regressed} "
            f"(max_drop={max_ctrl_drop:.4f} > {max_control_regression:.4f})"
        )

    if reasons:
        return StageCheckResult(
            stage="stage3_paired_verify",
            passed=False,
            reason="; ".join(reasons),
            details=details,
        )
    return StageCheckResult(
        stage="stage3_paired_verify",
        passed=True,
        reason=(
            f"paired train verification passed: fixed {len(cluster_fixed)}/{len(cluster_ids)} "
            f"cluster tasks with 0 control regressions across {len(control_ids)} control(s)"
        ),
        details=details,
    )


def stage4_noise_calibrated_dev_gate(
    *,
    split: QualifiedTaskSplit,
    incumbent_dev_scores: Mapping[str, float],
    candidate_dev_scores: Mapping[str, float],
    semantic_floor: SemanticFloorResult,
    noise_floor: float = 0.0,
    has_deterministic_verifier: bool = True,
    llm_judge_prefers_candidate: bool | None = None,
    alpha: float = ALPHA,
    require_statistical_significance: bool = True,
) -> tuple[StageCheckResult, DevPromotionDecision]:
    """Stage 4: invoke Actuator's unified ``dev`` promotion gate with noise calibration."""
    decision = evaluate_dev_promotion(
        split=split,
        incumbent_dev_scores=incumbent_dev_scores,
        candidate_dev_scores=candidate_dev_scores,
        semantic_floor=semantic_floor,
        noise_floor=noise_floor,
        has_deterministic_verifier=has_deterministic_verifier,
        llm_judge_prefers_candidate=llm_judge_prefers_candidate,
        alpha=alpha,
        require_statistical_significance=require_statistical_significance,
    )
    n_dev = len(split.dev_ids)
    small_dev_note = ""
    if n_dev < SMALL_DEV_WARNING_THRESHOLD:
        small_dev_note = (
            f"dev split has only {n_dev} task(s) (< {SMALL_DEV_WARNING_THRESHOLD}); exact paired "
            f"tests cannot reach significance at alpha={alpha} below 5 discordant items"
        )
    details: dict[str, Any] = {
        "require_statistical_significance": bool(require_statistical_significance),
        "noise_floor": float(decision.noise_floor),
        "n_dev": n_dev,
        "n_dev_compared": int(decision.statistics.get("n_dev_compared", 0)),
        "small_dev_note": small_dev_note,
        "dev_decision": decision.to_dict(),
    }
    reason = decision.reason
    if small_dev_note and not decision.promoted:
        reason = f"{reason} ({small_dev_note})"
    stage_result = StageCheckResult(
        stage="stage4_noise_calibrated_dev_gate",
        passed=decision.promoted,
        reason=reason,
        details=details,
    )
    return stage_result, decision


def admit_rule(
    candidate: CandidateRule,
    *,
    surface: HarnessSurface,
    split: QualifiedTaskSplit,
    existing_rules: Sequence[CandidateRule | str] = (),
    counterexample_traces: Sequence[RolloutResult | Mapping[str, Any]] = (),
    cluster_before: Mapping[str, float],
    cluster_after: Mapping[str, float],
    control_before: Mapping[str, float],
    control_after: Mapping[str, float],
    incumbent_dev_scores: Mapping[str, float],
    candidate_dev_scores: Mapping[str, float] | None = None,
    dev_eval_fn: Callable[[CandidateRule, tuple[str, ...]], Mapping[str, float]] | None = None,
    semantic_floor: SemanticFloorResult | Callable[[CandidateRule], SemanticFloorResult] | None = None,
    noise_floor: float = 0.0,
    config: BrightendataGateConfig | None = None,
    require_statistical_significance: bool | None = None,
    has_deterministic_verifier: bool = True,
    llm_judge_prefers_candidate: bool | None = None,
    deterministic_counterexample_check: (
        Callable[[CandidateRule, Sequence[RolloutResult | Mapping[str, Any]]], tuple[bool, str]]
        | None
    ) = None,
    reflection_lm: Callable[[str], str] | None = None,
    contradiction_checker: Callable[[str, Sequence[str]], str | None] | None = None,
    benchmark_names: Sequence[str] = (),
    budget: BudgetLedger | None = None,
) -> RuleAdmissionDecision:
    """Run Brightendata's 4-stage rule admission pipeline, short-circuiting fail-closed.

    Stages 1-3 execute strictly without touching ``split.dev_ids`` or
    ``split.test_ids``; Stage 4 runs only if Stages 1-3 all pass.
    """
    cfg = config or BrightendataGateConfig()
    eff_require_sig = (
        cfg.require_statistical_significance
        if require_statistical_significance is None
        else bool(require_statistical_significance)
    )
    eff_noise_floor = max(float(noise_floor), float(cfg.noise_floor))

    stages: list[StageCheckResult] = []
    notes: list[str] = []

    # Stage 1: static bounds, allowlist, full-split leakage scan, non-contradiction.
    st1 = stage1_static_check(
        candidate,
        surface=surface,
        split=split,
        existing_rules=existing_rules,
        min_tokens=cfg.min_rule_tokens,
        max_tokens=cfg.max_rule_tokens,
        benchmark_names=benchmark_names,
        contradiction_checker=contradiction_checker,
    )
    stages.append(st1)
    if not st1.passed:
        return RuleAdmissionDecision(
            admitted=False,
            rule_id=candidate.rule_id,
            failed_stage=st1.stage,
            stages=tuple(stages),
            dev_decision=None,
            reason=st1.reason,
            notes=tuple(notes),
        )

    # Stage 2: train-only counterexample review (raises SplitLeakError on dev/test leak).
    st2 = stage2_counterexample_review(
        candidate,
        counterexample_traces,
        split=split,
        deterministic_check=deterministic_counterexample_check,
        reflection_lm=reflection_lm,
        budget=budget,
    )
    stages.append(st2)
    if not st2.passed:
        return RuleAdmissionDecision(
            admitted=False,
            rule_id=candidate.rule_id,
            failed_stage=st2.stage,
            stages=tuple(stages),
            dev_decision=None,
            reason=st2.reason,
            notes=tuple(notes),
        )

    # Stage 3: train-only paired failure-cluster fix and control non-regression check.
    st3 = stage3_paired_verify(
        candidate,
        split=split,
        cluster_before=cluster_before,
        cluster_after=cluster_after,
        control_before=control_before,
        control_after=control_after,
        min_cluster_fix_rate=cfg.min_cluster_fix_rate,
        max_control_regression=cfg.max_control_regression,
    )
    stages.append(st3)
    if not st3.passed:
        return RuleAdmissionDecision(
            admitted=False,
            rule_id=candidate.rule_id,
            failed_stage=st3.stage,
            stages=tuple(stages),
            dev_decision=None,
            reason=st3.reason,
            notes=tuple(notes),
        )

    # Stage 4: noise-calibrated dev promotion gate via evaluate_dev_promotion.
    cand_dev = candidate_dev_scores
    if cand_dev is None:
        if dev_eval_fn is None:
            raise ValueError(
                "admit_rule requires either candidate_dev_scores or dev_eval_fn for Stage 4"
            )
        if budget is not None:
            try:
                budget.consume_rollouts(len(split.dev_ids))
            except BudgetExhaustedError as exc:
                st4_budget = StageCheckResult(
                    stage="stage4_noise_calibrated_dev_gate",
                    passed=False,
                    reason=f"dev gate blocked by budget: {exc}",
                    details={"budget_exhausted": True},
                )
                stages.append(st4_budget)
                return RuleAdmissionDecision(
                    admitted=False,
                    rule_id=candidate.rule_id,
                    failed_stage=st4_budget.stage,
                    stages=tuple(stages),
                    dev_decision=None,
                    reason=st4_budget.reason,
                    notes=tuple(notes),
                )
        cand_dev = dev_eval_fn(candidate, tuple(split.dev_ids))

    if semantic_floor is None:
        raise ValueError("admit_rule requires semantic_floor (or callable) for Stage 4")
    floor_result = semantic_floor(candidate) if callable(semantic_floor) else semantic_floor

    st4, dev_decision = stage4_noise_calibrated_dev_gate(
        split=split,
        incumbent_dev_scores=incumbent_dev_scores,
        candidate_dev_scores=cand_dev,
        semantic_floor=floor_result,
        noise_floor=eff_noise_floor,
        has_deterministic_verifier=has_deterministic_verifier,
        llm_judge_prefers_candidate=llm_judge_prefers_candidate,
        alpha=cfg.alpha,
        require_statistical_significance=eff_require_sig,
    )
    stages.append(st4)
    if st4.details.get("small_dev_note"):
        notes.append(str(st4.details["small_dev_note"]))

    return RuleAdmissionDecision(
        admitted=st4.passed,
        rule_id=candidate.rule_id,
        failed_stage=None if st4.passed else st4.stage,
        stages=tuple(stages),
        dev_decision=dev_decision,
        reason=st4.reason,
        notes=tuple(notes),
    )

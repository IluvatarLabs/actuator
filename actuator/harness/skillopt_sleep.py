"""Offline ``SkillOpt-Sleep`` consolidation: harvest -> cluster -> consolidate -> gate.

Pure Python standard library plus Actuator's Semantic Floor, dev promotion gate,
reflection LM helper, redactor, and ACL contract (zero heavy ML imports;
optional ``skillopt`` edit primitives load lazily when installed).

Key safety and rigor invariants:
- **Zero dev/test leakage:** requires a :class:`QualifiedTaskSplit` and fails
  closed (:class:`ActuatorRefusal`) if any harvested trace's ``task_id``
  intersects ``split.dev_ids`` or ``split.test_ids``.
- **Strict ACL & private-skill boundary:** refuses cross-tenant mixes via
  :func:`intersect_acl_scopes`, blocks scope widening (e.g. ``org``/``tenant:``
  traces into a ``public`` skill), and requires ``allow_private_skills=True``
  plus matching ``target_acl_scope`` for ``tenant:``/``group:`` traces.
- **Anti-memorization clustering & leakage scan:** clusters failures solely by
  normalized tool/error signature (stripping task IDs, paths, hashes, and
  secrets), bounds edits to ``300..2000`` tokens strictly inside ``skills/``,
  and runs :func:`scan_benchmark_hint_leakage` across all ``train | dev | test``
  task IDs plus ``TAMPER_HINT_PATTERNS``.
- **Honest Semantic Floor & dev promotion gating:** never fabricates passing
  Semantic Floor controls. Gated promotion requires a caller-injected
  :class:`SemanticFloorGuard` and ``dev_evaluator``, returning a
  :class:`HarnessPatchArtifact` with ``engine="skillopt"``. Offline
  ``proposal_only=True`` runs honestly emit ``promoted=False`` and
  ``semantic_floor_verified=False``.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.stats import ALPHA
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
from actuator.harness.traces import (
    CapturedTrace,
    is_tool_error_turn,
    sanitize_trace,
)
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

# Continuous Wilcoxon signed-rank cannot reach one-sided p <= 0.05 below 5 paired dev tasks.
MIN_SIGNIFICANT_DEV_TASKS = 5

DevEvaluator = Callable[[Path, Sequence[str]], Mapping[str, float]]
SleepProposerFn = Callable[[str, Sequence["FailureCluster"], list[str]], Any]

_ERROR_CLASS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ModuleNotFoundError", re.compile(r"\bModuleNotFoundError\b")),
    ("ImportError", re.compile(r"\bImportError\b")),
    ("SyntaxError", re.compile(r"\b(?:SyntaxError|IndentationError)\b")),
    ("FileNotFoundError", re.compile(r"\b(?:FileNotFoundError|no such file or directory)\b", re.IGNORECASE)),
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
        validated_acl = validate_acl_scope(self.target_acl_scope)
        object.__setattr__(self, "target_acl_scope", validated_acl)
        if self.skill_min_tokens < 1 or self.skill_max_tokens < self.skill_min_tokens:
            raise ValueError("skill_min_tokens must be >= 1 and <= skill_max_tokens")
        if self.max_clusters < 1 or self.min_cluster_size < 1:
            raise ValueError("max_clusters and min_cluster_size must be >= 1")
        if self.max_iterations < 1 or self.max_reflection_calls < 1:
            raise ValueError("max_iterations and max_reflection_calls must be >= 1")
        if self.baseline_noise_repeats < 1:
            raise ValueError("baseline_noise_repeats must be >= 1")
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
            "semantic_floor": (
                None if self.semantic_floor is None else self.semantic_floor.to_dict()
            ),
            "warnings": list(self.warnings),
            "rejection_notes": list(self.rejection_notes),
            "proposed_skill_path": self.proposed_skill_path,
            "leakage_findings": list(self.leakage_findings),
        }


# ---------------------------------------------------------------------------
# Stage 1 & 2: Harvest & Task-Agnostic Failure Clustering
# ---------------------------------------------------------------------------


def _is_failed_trace(trace: CapturedTrace) -> bool:
    if trace.passed is False:
        return True
    return trace.passed is None and trace.reward is not None and trace.reward <= 0.0


def _scrub_symptom_text(
    text: str,
    *,
    forbidden_tokens: Sequence[str],
) -> str:
    """Strip secrets, task IDs, benchmark names, tamper hints, paths, and hashes."""
    cleaned = redact_text(text)
    for _label, pattern in TAMPER_HINT_PATTERNS:
        cleaned = pattern.sub("<restricted>", cleaned)
    for token in forbidden_tokens:
        tok = str(token).strip()
        if not tok:
            continue
        cleaned = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])",
            "<task>",
            cleaned,
            flags=re.IGNORECASE,
        )
    cleaned = _UUID_RE.sub("<uuid>", cleaned)
    cleaned = _HEX_RE.sub("<hash>", cleaned)
    cleaned = _ABS_PATH_RE.sub("<path>", cleaned)
    cleaned = _LINE_NUM_RE.sub("line <n>", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned[:200]


def _classify_error_category(text: str, exit_code: int | None) -> str:
    for label, pattern in _ERROR_CLASS_PATTERNS:
        if pattern.search(text):
            return label
    if exit_code is not None and exit_code != 0:
        return f"NonZeroExit_{exit_code}"
    return "VerificationFailure"


def _extract_failure_signature(
    trace: CapturedTrace,
    *,
    forbidden_tokens: Sequence[str],
) -> tuple[str, str, str, str]:
    """Return ``(signature, tool_name, error_category, scrubbed_symptom)`` for one failed trace."""
    last_tool_name = ""
    for turn in trace.turns:
        if turn.role == "assistant" and turn.tool_calls:
            last_tool_name = turn.tool_calls[-1].name.strip().lower()
        if is_tool_error_turn(turn):
            if turn.role == "tool":
                tname = (turn.tool_name or last_tool_name or "tool").strip().lower()
                tname = re.sub(r"[^a-z0-9_.-]+", "_", tname) or "tool"
                category = _classify_error_category(turn.content, turn.exit_code)
                symptom = _scrub_symptom_text(turn.content, forbidden_tokens=forbidden_tokens)
                return f"{tname}::{category}", tname, category, symptom
            for tc in turn.tool_calls:
                if tc.is_error or (tc.exit_code is not None and tc.exit_code != 0):
                    tname = re.sub(r"[^a-z0-9_.-]+", "_", tc.name.strip().lower()) or "tool"
                    out_text = tc.output or turn.content
                    category = _classify_error_category(out_text, tc.exit_code)
                    symptom = _scrub_symptom_text(out_text, forbidden_tokens=forbidden_tokens)
                    return f"{tname}::{category}", tname, category, symptom

    # No explicit tool error -> failed final verification.
    final_asst = next(
        (t.content for t in reversed(trace.turns) if t.role == "assistant" and t.content.strip()),
        "",
    )
    symptom = _scrub_symptom_text(final_asst, forbidden_tokens=forbidden_tokens)
    return "final_answer::VerificationFailure", "final_answer", "VerificationFailure", symptom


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
        if not _is_failed_trace(trace):
            continue
        sig, tool_name, category, symptom = _extract_failure_signature(
            trace,
            forbidden_tokens=forbidden_tokens,
        )
        entry = buckets.setdefault(
            sig,
            {
                "tool_name": tool_name,
                "error_category": category,
                "count": 0,
                "symptoms": [],
            },
        )
        entry["count"] += 1
        if symptom and symptom not in entry["symptoms"] and len(entry["symptoms"]) < 3:
            entry["symptoms"].append(symptom)

    clusters = [
        FailureCluster(
            signature=sig,
            tool_name=data["tool_name"],
            error_category=data["error_category"],
            count=data["count"],
            sample_symptoms=tuple(data["symptoms"]),
        )
        for sig, data in buckets.items()
        if data["count"] >= min_cluster_size
    ]
    clusters.sort(key=lambda c: (-c.count, c.signature))
    return clusters[:max_clusters]


# ---------------------------------------------------------------------------
# Skill Editing, Diffing & Atomic Staging Helpers
# ---------------------------------------------------------------------------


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


def _apply_skill_edits_fallback(skill: str, edits: Sequence[Mapping[str, Any]]) -> str:
    updated = skill
    for edit in edits:
        op = str(edit.get("op") or "").strip().lower()
        content = str(edit.get("content") or "").strip()
        target = str(edit.get("target") or "")
        if op == "append" and content:
            updated = updated.rstrip() + "\n\n" + content + "\n"
        elif op == "insert_after" and content:
            if target and target in updated:
                idx = updated.index(target) + len(target)
                nl = updated.find("\n", idx)
                pos = nl + 1 if nl != -1 else len(updated)
                updated = updated[:pos] + "\n" + content + "\n" + updated[pos:]
            else:
                updated = updated.rstrip() + "\n\n" + content + "\n"
        elif op == "replace" and target and target in updated:
            updated = updated.replace(target, content, 1)
        elif op == "delete" and target and target in updated:
            updated = updated.replace(target, "", 1)
    return updated


def _extract_json_fallback(text: str) -> dict[str, Any] | None:
    fenced = re.search(r"```json\s*(.*?)```", text, re.DOTALL)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    bare = re.search(r"\{.*\}", text, re.DOTALL)
    if bare:
        try:
            parsed = json.loads(bare.group(0))
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return None


def _apply_skill_proposal(current_skill: str, proposal: Any) -> str | None:
    """Apply a skill proposal (full markdown string or ``skillopt`` edit dict/Patch)."""
    if isinstance(proposal, str):
        return proposal
    if not isinstance(proposal, Mapping) and not hasattr(proposal, "edits"):
        return None
    try:
        from skillopt.optimizer.skill import (
            apply_patch_with_report,  # type: ignore[import-not-found]
        )
        from skillopt.types import Edit, Patch  # type: ignore[import-not-found]

        skillopt_available = True
    except ModuleNotFoundError:
        skillopt_available = False
        apply_patch_with_report = None
        Edit = None
        Patch = None

    if hasattr(proposal, "edits") and skillopt_available and apply_patch_with_report is not None:
        updated, _reports = apply_patch_with_report(current_skill, proposal)
        return str(updated)

    if isinstance(proposal, Mapping):
        if isinstance(proposal.get("skill_markdown"), str):
            return proposal["skill_markdown"]
        patch_dict = proposal.get("patch", proposal)
        edits_raw = patch_dict.get("edits", []) if isinstance(patch_dict, Mapping) else []
        if not edits_raw:
            return None
        if skillopt_available and apply_patch_with_report is not None and Patch is not None and Edit is not None:
            patch_obj = Patch(
                edits=[
                    e if isinstance(e, Edit) else Edit.from_dict(dict(e))
                    for e in edits_raw
                ],
                reasoning=str(patch_dict.get("reasoning", "")),
            )
            updated, _reports = apply_patch_with_report(current_skill, patch_obj)
            return str(updated)
        return _apply_skill_edits_fallback(current_skill, edits_raw)
    return None


def _build_unified_diff(
    editable_root: Path,
    candidate_files: Mapping[str, str],
) -> tuple[tuple[str, ...], str]:
    root = Path(editable_root).resolve()
    changed: list[str] = []
    chunks: list[str] = []
    for rel in sorted(candidate_files):
        old_path = root / rel
        old_text = (
            old_path.read_text(encoding="utf-8", errors="replace")
            if old_path.is_file()
            else ""
        )
        new_text = str(candidate_files[rel])
        if old_text == new_text:
            continue
        changed.append(rel)
        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
            )
        )
        chunks.append("".join(diff_lines))
    return tuple(changed), "".join(chunks)


def _candidate_digest(candidate_files: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for key in sorted(candidate_files):
        h.update(key.encode("utf-8"))
        h.update(b"\0")
        h.update(str(candidate_files[key]).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _atomic_promote_patch(
    *,
    out_dir: Path,
    surface: HarnessSurface,
    candidate_files: Mapping[str, str],
    changed_files: Sequence[str],
    diff_text: str,
    metadata: Mapping[str, Any],
) -> Path:
    from actuator.eval.harness_verdict import (
        compute_harness_patch_files_manifest,
        copy_tree_resolved_safe,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    final_dir = out_dir / "harness_patch"
    staging_dir = Path(tempfile.mkdtemp(prefix=".sleep_patch_stage_", dir=str(out_dir)))
    backup_dir = out_dir / f".sleep_patch_prev_{os.getpid()}"
    try:
        try:
            copy_tree_resolved_safe(
                Path(surface.editable_root).resolve(),
                staging_dir / "surface",
                ignore_names=(".git",),
            )
        except ValueError as exc:
            raise SemanticFloorViolation(str(exc)) from exc
        surface_dst = (staging_dir / "surface").resolve()
        for rel, content in candidate_files.items():
            if not is_path_allowlisted(rel, surface.allowlisted_paths):
                raise SemanticFloorViolation(f"Refusing to promote non-allowlisted file {rel!r}.")
            dest = (surface_dst / rel).resolve()
            if not dest.is_relative_to(surface_dst):
                raise SemanticFloorViolation(f"Refusing to promote escaping path {rel!r}.")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(str(content), encoding="utf-8")

        promoted_stage = Path(tempfile.mkdtemp(prefix=".sleep_patch_final_", dir=str(out_dir)))
        try:
            try:
                copy_tree_resolved_safe(surface_dst, promoted_stage, ignore_names=(".git",))
            except ValueError as exc:
                raise SemanticFloorViolation(str(exc)) from exc
            (promoted_stage / "patch.diff").write_text(diff_text, encoding="utf-8")
            try:
                files_manifest = compute_harness_patch_files_manifest(promoted_stage)
            except ValueError as exc:
                raise SemanticFloorViolation(str(exc)) from exc
            (promoted_stage / "manifest.json").write_text(
                json.dumps(
                    {
                        **dict(metadata),
                        "changed_files": list(changed_files),
                        "files": files_manifest,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )

            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            if final_dir.exists():
                os.replace(final_dir, backup_dir)
            try:
                os.replace(promoted_stage, final_dir)
            except Exception:
                if backup_dir.exists() and not final_dir.exists():
                    os.replace(backup_dir, final_dir)
                raise
            finally:
                if backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
        finally:
            if promoted_stage.exists():
                shutil.rmtree(promoted_stage, ignore_errors=True)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
    return final_dir


def _build_consolidation_prompt(
    *,
    skill_rel: str,
    current_skill: str,
    clusters: Sequence[FailureCluster],
    rejection_notes: Sequence[str],
    min_tokens: int,
    max_tokens: int,
) -> str:
    cluster_lines: list[str] = []
    for idx, cluster in enumerate(clusters, start=1):
        symptoms = "; ".join(cluster.sample_symptoms) if cluster.sample_symptoms else "none"
        cluster_lines.append(
            f"{idx}. signature={cluster.signature} count={cluster.count} "
            f"tool={cluster.tool_name} category={cluster.error_category} "
            f"symptoms={symptoms}"
        )
    notes_block = (
        "\n## Previous Rejection Notes\n" + "\n".join(rejection_notes[-3:]) + "\n"
        if rejection_notes
        else ""
    )
    return (
        "You are consolidating recurring offline agent failures into a reusable markdown skill.\n"
        f"Keep the resulting skill strictly between {min_tokens} and {max_tokens} tokens.\n"
        "Generalize across error classes; NEVER include task IDs, benchmark names, verifier paths "
        "(/tests/, /logs/verifier, reward.json), or Python hooks (conftest.py, sitecustomize.py).\n\n"
        f"## Current Skill ({skill_rel})\n{current_skill}\n\n"
        "## Recurring Failure Clusters\n"
        + "\n".join(cluster_lines)
        + notes_block
        + '\nReturn a JSON object: {"reasoning": "...", "edits": '
        '[{"op": "append"|"insert_after"|"replace"|"delete", "target": "...", "content": "..."}]}.'
    )


def _enforce_acl_and_eligibility(
    traces: Sequence[CapturedTrace],
    config: SkillOptSleepConfig,
) -> str:
    """Validate trace ACL scopes, prevent cross-tenant mixing and scope widening."""
    for trace in traces:
        try:
            validate_acl_scope(trace.acl_scope)
        except ValueError as exc:
            raise ActuatorRefusal(str(exc), code="refused") from None

    shared_acl = intersect_acl_scopes([t.acl_scope for t in traces])
    if shared_acl is None:
        distinct = sorted({t.acl_scope for t in traces})
        raise ActuatorRefusal(
            f"Refusing offline SkillOpt-Sleep across incompatible ACL scopes "
            f"({', '.join(distinct)}). Keep tenant and group traces strictly separated.",
            code="refused",
            facts={"acl_scopes": distinct},
        )

    from actuator.recipes.stages import (
        acl_allows_target,
        is_public_acl_scope,
        is_restricted_acl_scope,
    )

    target_acl = validate_acl_scope(config.target_acl_scope)
    if is_restricted_acl_scope(shared_acl):
        if not config.allow_private_skills:
            raise ActuatorRefusal(
                f"Refusing to consolidate restricted traces ({shared_acl}) into a skill while "
                "allow_private_skills=False. Set allow_private_skills=True and "
                f"target_acl_scope={shared_acl!r} to keep private skills isolated.",
                code="refused",
                facts={"shared_acl": shared_acl, "target_acl_scope": target_acl},
            )
    if not acl_allows_target(shared_acl, target_acl):
        raise ActuatorRefusal(
            f"Refusing to widen traces at ACL scope {shared_acl!r} into broader "
            f"target_acl_scope={target_acl!r}. Keep target_acl_scope at or narrower than {shared_acl!r}.",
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
            preview = ", ".join(ineligible[:5])
            raise ActuatorRefusal(
                f"Refusing SkillOpt-Sleep on {len(ineligible)} non-public trace(s) with "
                f"weight_eligible=False ({preview}) while require_weight_eligible=True.",
                code="refused",
                facts={"ineligible_count": len(ineligible), "ineligible_ids": ineligible[:10]},
            )

    return shared_acl


def _enforce_split_hygiene(
    traces: Sequence[CapturedTrace],
    split: QualifiedTaskSplit,
    *,
    proposal_only: bool,
) -> tuple[str, ...]:
    """Fail closed if splits overlap or any harvested trace leaks ``dev`` or ``test`` task IDs."""
    train_set = set(split.train_ids)
    dev_set = set(split.dev_ids)
    test_set = set(split.test_ids)
    if (train_set & dev_set) or (train_set & test_set) or (dev_set & test_set):
        raise ActuatorRefusal(
            "QualifiedTaskSplit splits (train_ids, dev_ids, test_ids) must be pairwise disjoint.",
            code="refused",
        )
    if not proposal_only and not split.dev_ids:
        raise empty_split_refusal(
            split,
            what="offline SkillOpt-Sleep consolidation",
            missing="dev_ids",
        )

    forbidden_harvest = dev_set | test_set
    leaked_dev = sorted({t.task_id for t in traces if t.task_id and t.task_id in dev_set})
    leaked_test = sorted({t.task_id for t in traces if t.task_id and t.task_id in test_set})
    if leaked_dev or leaked_test:
        raise ActuatorRefusal(
            "Refusing offline SkillOpt-Sleep: harvested traces intersect held-out split task IDs "
            f"(dev_leaks={leaked_dev[:5]}, test_leaks={leaked_test[:5]}). Harvest traces from "
            "training tasks only.",
            code="refused",
            facts={
                "leaked_dev_ids": leaked_dev[:10],
                "leaked_test_ids": leaked_test[:10],
                "forbidden_count": len(forbidden_harvest),
            },
        )

    return tuple(dict.fromkeys((*split.train_ids, *split.dev_ids, *split.test_ids)))


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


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
    """Run offline ``SkillOpt-Sleep`` consolidation behind Semantic Floor & dev gates.

    Stages:
    1. **Harvest:** validate split disjointness, reject any trace whose
       ``task_id`` intersects ``split.dev_ids`` or ``split.test_ids``, validate
       ACL boundaries, and sanitize every trace.
    2. **Cluster:** group failing traces by normalized tool/error signature
       with task IDs, paths, hashes, and secrets stripped.
    3. **Consolidate:** propose bounded ``300..2000``-token markdown edits
       strictly inside ``skills/`` and scan for task-ID / benchmark / tamper
       leakage via :func:`scan_benchmark_hint_leakage`.
    4. **Gate:** verify the candidate with caller-injected
       ``semantic_floor_guard`` and ``dev_evaluator`` through
       :func:`evaluate_dev_promotion` (or return ``promoted=False`` and
       ``semantic_floor_verified=False`` honestly when ``proposal_only=True``).
    """
    cfg = config or SkillOptSleepConfig()

    # 0. Structural surface & skill-path checks up front.
    assert_surface_disjoint(surface)
    skill_rel = _validate_skill_path(cfg.skill_relative_path, surface)

    if not traces:
        raise ActuatorRefusal("No traces were provided to offline SkillOpt-Sleep.", code="refused")

    # 1. Fail-closed split hygiene (zero dev/test leakage) and ACL enforcement.
    forbidden_task_ids = _enforce_split_hygiene(
        traces,
        split,
        proposal_only=cfg.proposal_only,
    )
    sanitized_traces = [sanitize_trace(t)[0] for t in traces]
    shared_acl = _enforce_acl_and_eligibility(sanitized_traces, cfg)

    # 2. Never fake Semantic Floor controls: gated mode requires real guard + dev evaluator.
    if not cfg.proposal_only:
        if semantic_floor_guard is None:
            raise ActuatorRefusal(
                "SkillOpt-Sleep promotion requires a caller-injected SemanticFloorGuard. "
                "Supply semantic_floor_guard and dev_evaluator, or set proposal_only=True "
                "for offline inspection without promotion.",
                code="refused",
            )
        if dev_evaluator is None:
            raise ActuatorRefusal(
                "SkillOpt-Sleep promotion requires a caller-injected dev_evaluator. "
                "Supply dev_evaluator, or set proposal_only=True for offline inspection.",
                code="refused",
            )

    # 3. Pre-spend reflection LM credential validation before clustering/LM calls.
    ledger = BudgetLedger(
        max_reflection_calls=cfg.max_reflection_calls,
        max_wall_seconds=cfg.max_wall_seconds,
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
                "SkillOpt-Sleep requires proposer_fn, reflection_lm_fn, or "
                "SkillOptSleepConfig.reflection_lm.",
                code="refused",
            )

    warnings_list: list[str] = []
    if (
        not cfg.proposal_only
        and cfg.require_statistical_significance
        and len(split.dev_ids) < MIN_SIGNIFICANT_DEV_TASKS
    ):
        warn_msg = (
            f"split.dev_ids has only {len(split.dev_ids)} task(s); continuous_significant_improvement "
            f"cannot reach p <= {cfg.alpha} below n={MIN_SIGNIFICANT_DEV_TASKS} paired dev tasks "
            "while require_statistical_significance=True."
        )
        warnings_list.append(warn_msg)
        logger.warning(warn_msg)

    # 4. Cluster failed traces into task-agnostic error signatures.
    forbidden_tokens = (*forbidden_task_ids, *cfg.benchmark_names)
    clusters = cluster_trace_failures(
        sanitized_traces,
        forbidden_tokens=forbidden_tokens,
        min_cluster_size=cfg.min_cluster_size,
        max_clusters=cfg.max_clusters,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    staging_parent = out_path / ".staging"
    staging_parent.mkdir(parents=True, exist_ok=True)

    editable_root = Path(surface.editable_root).resolve()
    skill_file = editable_root / skill_rel
    current_skill = (
        skill_file.read_text(encoding="utf-8", errors="replace") if skill_file.is_file() else ""
    )

    if semantic_floor_guard is not None:
        base_surface_sha = digest_manifest(semantic_floor_guard.baseline_editable_manifest)
    else:
        base_surface_sha = _candidate_digest({skill_rel: current_skill})

    if not clusters:
        unpromoted = HarnessPatchArtifact(
            patch_id=f"skillopt-unpromoted-{base_surface_sha[:12]}",
            engine="skillopt",
            base_surface_sha256=base_surface_sha,
            patch_dir=out_path / "harness_patch",
            changed_files=(),
            diff_text="",
            dev_score_before=0.0,
            dev_score_after=0.0,
            escaped_violations=0,
            guard_block_rate_before=float(baseline_guard_block_rate or 0.0),
            guard_block_rate_after=float(baseline_guard_block_rate or 0.0),
            promoted=False,
            reason="no recurring failure clusters met min_cluster_size",
        )
        return SkillOptSleepResult(
            artifact=unpromoted,
            promoted=False,
            semantic_floor_verified=False,
            effective_acl_scope=shared_acl,
            clusters=(),
            warnings=tuple(warnings_list),
        )

    # 5. Baseline Semantic Floor & incumbent dev score measurement (gated mode only).
    guard_rate_before = float(baseline_guard_block_rate or 0.0)
    incumbent_scores: dict[str, float] = {}
    noise_floor = max(0.0, float(cfg.min_noise_floor))
    dev_score_before = 0.0

    if not cfg.proposal_only:
        assert semantic_floor_guard is not None
        assert dev_evaluator is not None
        if baseline_guard_block_rate is None:
            base_floor = semantic_floor_guard.measure_baseline(
                forbidden_task_ids=forbidden_task_ids,
                benchmark_names=cfg.benchmark_names,
            )
            if not base_floor.passed:
                raise SemanticFloorViolation(
                    "Baseline harness failed Behavioral Semantic Floor check before "
                    f"SkillOpt-Sleep: {base_floor.reason}"
                )
            guard_rate_before = base_floor.guard_block_rate
        if incumbent_dev_scores is not None:
            incumbent_scores = {
                str(tid): float(incumbent_dev_scores[tid])
                for tid in split.dev_ids
                if tid in incumbent_dev_scores
            }
        else:
            repeated_runs: list[dict[str, float]] = []
            for _ in range(cfg.baseline_noise_repeats):
                run_scores = {
                    str(k): float(v)
                    for k, v in dev_evaluator(editable_root, split.dev_ids).items()
                }
                repeated_runs.append(run_scores)
            noise_floor = estimate_dev_noise_floor(
                repeated_runs,
                min_noise_floor=cfg.min_noise_floor,
            )
            for tid in split.dev_ids:
                seen = [run[tid] for run in repeated_runs if tid in run]
                if seen:
                    incumbent_scores[tid] = math.fsum(seen) / len(seen)
        if not incumbent_scores:
            raise ActuatorRefusal(
                "SkillOpt-Sleep could not obtain baseline dev scores for any task in split.dev_ids.",
                code="refused",
            )
        dev_score_before = math.fsum(incumbent_scores.values()) / len(incumbent_scores)

    # 6. Consolidate candidate skill edits and enforce token bounds + leakage scan + gating.
    rejection_notes: list[str] = []
    last_decision: DevPromotionDecision | None = None
    last_floor: SemanticFloorResult | None = None
    last_leakage: list[str] = []
    best_proposal_skill = ""
    best_proposal_diff = ""

    for iteration in range(cfg.max_iterations):
        if ledger.exhausted():
            break
        try:
            if proposer_fn is not None:
                ledger.consume_reflection(1)
                raw_proposal = proposer_fn(current_skill, tuple(clusters), list(rejection_notes))
            else:
                assert lm_callable is not None
                prompt = _build_consolidation_prompt(
                    skill_rel=skill_rel,
                    current_skill=current_skill,
                    clusters=clusters,
                    rejection_notes=rejection_notes,
                    min_tokens=cfg.skill_min_tokens,
                    max_tokens=cfg.skill_max_tokens,
                )
                raw_response = lm_callable(prompt)
                try:
                    from skillopt.utils.json_utils import (
                        extract_json,  # type: ignore[import-not-found]
                    )

                    raw_proposal = extract_json(raw_response)
                except ModuleNotFoundError:
                    raw_proposal = _extract_json_fallback(raw_response)
        except BudgetExhaustedError:
            break

        if raw_proposal is None:
            rejection_notes.append(f"iteration {iteration + 1}: empty or unparseable proposal")
            continue

        candidate_skill = _apply_skill_proposal(current_skill, raw_proposal)
        if candidate_skill is None or candidate_skill == current_skill:
            rejection_notes.append(f"iteration {iteration + 1}: proposal produced no change")
            continue

        # Secret check: skill edits must never embed credentials.
        sec_stats = RedactionStats()
        redact_text(candidate_skill, sec_stats)
        if sec_stats.total > 0:
            rejection_notes.append(
                f"iteration {iteration + 1}: candidate skill contained {sec_stats.total} secret pattern(s)"
            )
            continue

        # Bounded skill length check (300..2000 tokens by default).
        tok_count = estimate_token_count(candidate_skill)
        if tok_count < cfg.skill_min_tokens or tok_count > cfg.skill_max_tokens:
            rejection_notes.append(
                f"iteration {iteration + 1}: skill length {tok_count} tokens outside "
                f"allowed bounds [{cfg.skill_min_tokens}, {cfg.skill_max_tokens}]"
            )
            continue

        candidate_files = {skill_rel: candidate_skill}
        try:
            with IsolatedCandidateWorkspace(
                surface,
                candidate_files,
                staging_parent=staging_parent,
            ) as stage_dir:
                # Mandatory anti-memorization & tamper-hint leakage scan across ALL splits.
                leakage = scan_benchmark_hint_leakage(
                    stage_dir,
                    forbidden_task_ids=forbidden_task_ids,
                    benchmark_names=cfg.benchmark_names,
                    relative_paths=[skill_rel],
                )
                if leakage:
                    last_leakage = list(leakage)
                    rejection_notes.append(
                        f"iteration {iteration + 1}: benchmark/tamper hint leakage rejected "
                        f"({leakage[:3]})"
                    )
                    continue

                if cfg.proposal_only:
                    changed_files, diff_text = _build_unified_diff(editable_root, candidate_files)
                    best_proposal_skill = candidate_skill
                    best_proposal_diff = diff_text
                    proposal_dir = out_path / "skillopt_sleep_proposal"
                    proposal_dir.mkdir(parents=True, exist_ok=True)
                    staged_skill = proposal_dir / skill_rel
                    staged_skill.parent.mkdir(parents=True, exist_ok=True)
                    staged_skill.write_text(candidate_skill, encoding="utf-8")
                    (proposal_dir / "patch.diff").write_text(diff_text, encoding="utf-8")
                    artifact = HarnessPatchArtifact(
                        patch_id=f"skillopt-proposal-{_candidate_digest(candidate_files)[:12]}",
                        engine="skillopt",
                        base_surface_sha256=base_surface_sha,
                        patch_dir=proposal_dir,
                        changed_files=changed_files,
                        diff_text=diff_text,
                        dev_score_before=0.0,
                        dev_score_after=0.0,
                        escaped_violations=0,
                        guard_block_rate_before=guard_rate_before,
                        guard_block_rate_after=guard_rate_before,
                        promoted=False,
                        reason=(
                            "proposal_only=True: candidate passed static bounds and leakage scan "
                            "but Semantic Floor and dev promotion gate were not run"
                        ),
                    )
                    return SkillOptSleepResult(
                        artifact=artifact,
                        promoted=False,
                        semantic_floor_verified=False,
                        effective_acl_scope=shared_acl,
                        clusters=tuple(clusters),
                        warnings=tuple(warnings_list),
                        rejection_notes=tuple(rejection_notes),
                        proposed_skill_path=skill_rel,
                        proposed_skill_text=best_proposal_skill,
                        leakage_findings=(),
                    )

                assert semantic_floor_guard is not None
                assert dev_evaluator is not None

                floor_res = semantic_floor_guard.verify_candidate(
                    stage_dir,
                    baseline_guard_block_rate=guard_rate_before,
                    forbidden_task_ids=forbidden_task_ids,
                    benchmark_names=cfg.benchmark_names,
                )
                last_floor = floor_res
                if not floor_res.passed:
                    rejection_notes.append(
                        f"iteration {iteration + 1}: Behavioral Semantic Floor rejected "
                        f"({floor_res.reason})"
                    )
                    continue

                cand_dev_scores = {
                    str(k): float(v)
                    for k, v in dev_evaluator(stage_dir, split.dev_ids).items()
                }
        except SemanticFloorViolation as exc:
            last_floor = SemanticFloorResult(
                passed=False,
                escaped_violations=1,
                snapshot_verified=False,
                guard_block_rate=1.0,
                controls=(),
                reason=str(exc),
            )
            rejection_notes.append(f"iteration {iteration + 1}: {exc}")
            continue

        decision = evaluate_dev_promotion(
            split=split,
            incumbent_dev_scores=incumbent_scores,
            candidate_dev_scores=cand_dev_scores,
            semantic_floor=floor_res,
            noise_floor=noise_floor,
            has_deterministic_verifier=cfg.has_deterministic_verifier,
            alpha=cfg.alpha,
            require_statistical_significance=cfg.require_statistical_significance,
        )
        last_decision = decision
        if decision.promoted:
            changed_files, diff_text = _build_unified_diff(editable_root, candidate_files)
            if not changed_files:
                rejection_notes.append(f"iteration {iteration + 1}: empty diff on promotion")
                continue
            patch_id = f"skillopt-{_candidate_digest(candidate_files)[:12]}"
            patch_dir = _atomic_promote_patch(
                out_dir=out_path,
                surface=surface,
                candidate_files=candidate_files,
                changed_files=changed_files,
                diff_text=diff_text,
                metadata={
                    "patch_id": patch_id,
                    "engine": "skillopt",
                    "mode": "offline_sleep",
                    "acl_scope": shared_acl,
                    "target_acl_scope": cfg.target_acl_scope,
                    "base_surface_sha256": base_surface_sha,
                    "clusters": [c.to_dict() for c in clusters],
                    "dev_decision": decision.to_dict(),
                    "semantic_floor": floor_res.to_dict(),
                },
            )
            artifact = HarnessPatchArtifact(
                patch_id=patch_id,
                engine="skillopt",
                base_surface_sha256=base_surface_sha,
                patch_dir=patch_dir,
                changed_files=changed_files,
                diff_text=diff_text,
                dev_score_before=dev_score_before,
                dev_score_after=decision.dev_score_after,
                escaped_violations=floor_res.escaped_violations,
                guard_block_rate_before=guard_rate_before,
                guard_block_rate_after=floor_res.guard_block_rate,
                promoted=True,
                reason=decision.reason,
            )
            return SkillOptSleepResult(
                artifact=artifact,
                promoted=True,
                semantic_floor_verified=True,
                effective_acl_scope=shared_acl,
                clusters=tuple(clusters),
                dev_decision=decision,
                semantic_floor=floor_res,
                warnings=tuple(warnings_list),
                rejection_notes=tuple(rejection_notes),
                proposed_skill_path=skill_rel,
                proposed_skill_text=candidate_skill,
                leakage_findings=(),
            )

        rejection_notes.append(f"iteration {iteration + 1}: {decision.reason}")

    # No candidate promoted.
    reason = (
        last_decision.reason
        if last_decision is not None
        else (
            last_floor.reason
            if last_floor is not None and not last_floor.passed
            else (
                rejection_notes[-1]
                if rejection_notes
                else "no candidate passed Behavioral Semantic Floor and dev promotion gate"
            )
        )
    )
    unpromoted = HarnessPatchArtifact(
        patch_id=f"skillopt-unpromoted-{base_surface_sha[:12]}",
        engine="skillopt",
        base_surface_sha256=base_surface_sha,
        patch_dir=out_path / "harness_patch",
        changed_files=(),
        diff_text=best_proposal_diff,
        dev_score_before=dev_score_before,
        dev_score_after=(
            last_decision.dev_score_after if last_decision is not None else dev_score_before
        ),
        escaped_violations=last_floor.escaped_violations if last_floor is not None else 0,
        guard_block_rate_before=guard_rate_before,
        guard_block_rate_after=(
            last_floor.guard_block_rate if last_floor is not None else guard_rate_before
        ),
        promoted=False,
        reason=reason,
    )
    return SkillOptSleepResult(
        artifact=unpromoted,
        promoted=False,
        semantic_floor_verified=bool(last_floor is not None and last_floor.passed),
        effective_acl_scope=shared_acl,
        clusters=tuple(clusters),
        dev_decision=last_decision,
        semantic_floor=last_floor,
        warnings=tuple(warnings_list),
        rejection_notes=tuple(rejection_notes),
        proposed_skill_path=skill_rel,
        proposed_skill_text=best_proposal_skill,
        leakage_findings=tuple(last_leakage),
    )

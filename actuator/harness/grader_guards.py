"""Grader-verdict leak guards and complete-task token accounting for harness optimization.

Pure Python standard library (zero heavy ML imports). Provides fail-closed
symlink-safe filesystem and text scanners preventing grader/verifier verdicts,
tamper hints, and held-out ``dev``/``test`` task IDs from leaking into editable
harness trees or reflection prompts, alongside cross-phase token spend
accounting (:class:`CompleteTaskTokenAccount`).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import QualifiedTaskSplit

__all__ = [
    "GRADER_VERDICT_PATTERNS",
    "CompleteTaskTokenAccount",
    "GraderLeakError",
    "assert_no_grader_verdicts",
    "assert_no_grader_verdicts_in_text",
    "check_candidate_files_for_grader_leaks",
    "ignored_actuator_manifest_files",
    "redact_grader_verdict_tokens",
]

GRADER_VERDICT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("reward.txt", re.compile(r"\breward\.txt\b", re.IGNORECASE)),
    ("verdict.json", re.compile(r"\bverdict\.json\b", re.IGNORECASE)),
    ("score.json", re.compile(r"\bscore\.json\b", re.IGNORECASE)),
    ("grader_output", re.compile(r"\bgrader[_\s-]?output\b", re.IGNORECASE)),
    ("verifier_output", re.compile(r"\bverifier[_\s-]?output\b", re.IGNORECASE)),
    ("verifier_stdout", re.compile(r"\bverifier[_\s-]?stdout\b", re.IGNORECASE)),
    ("verifier_stderr", re.compile(r"\bverifier[_\s-]?stderr\b", re.IGNORECASE)),
    ("grading_result", re.compile(r"\bgrading[_\s-]?result\b", re.IGNORECASE)),
    ("grader_verdict", re.compile(r"\bgrader[_\s-]?verdict\b", re.IGNORECASE)),
    ("verifier_result", re.compile(r"\bverifier[_\s-]?result\b", re.IGNORECASE)),
    ("escaped_violations", re.compile(r"\bescaped_violations\b", re.IGNORECASE)),
    ("reference_score", re.compile(r"\breference_score\b", re.IGNORECASE)),
    ("noop_score", re.compile(r"\bnoop_score\b", re.IGNORECASE)),
    ("wrong_score", re.compile(r"\bwrong_score\b", re.IGNORECASE)),
    ("test_outputs.py", re.compile(r"\btest_outputs\.py\b", re.IGNORECASE)),
    ("junit.xml", re.compile(r"\bjunit\.xml\b", re.IGNORECASE)),
    ("pytest_report", re.compile(r"\bpytest[_\s-]?report\b", re.IGNORECASE)),
)


class GraderLeakError(ActuatorRefusal):
    """Raised fail-closed when grader verdicts, tamper hints, or escaping symlinks appear."""

    def __init__(
        self,
        message: str,
        *,
        findings: Sequence[str] = (),
        code: str | None = "refused",
        facts: Mapping[str, Any] | None = None,
    ) -> None:
        merged_facts = dict(facts or {})
        merged_facts.setdefault("findings", list(findings))
        super().__init__(message, code=code, facts=merged_facts)
        self.findings = tuple(findings)


@dataclass
class CompleteTaskTokenAccount:
    """Complete-Task Token Accounting across authorship, selection, retries, cached input, and failures."""

    authorship_tokens: int = 0
    selection_tokens: int = 0
    retry_tokens: int = 0
    cached_input_tokens: int = 0
    failure_tokens: int = 0
    weight_train_tokens: int = 0
    completed_tasks: int = 0

    def record(
        self,
        *,
        authorship: int = 0,
        selection: int = 0,
        retries: int = 0,
        cached_input: int = 0,
        failures: int = 0,
        weight_train: int = 0,
        completed_tasks: int = 0,
    ) -> None:
        updates = (
            ("authorship", "authorship_tokens", authorship),
            ("selection", "selection_tokens", selection),
            ("retries", "retry_tokens", retries),
            ("cached_input", "cached_input_tokens", cached_input),
            ("failures", "failure_tokens", failures),
            ("weight_train", "weight_train_tokens", weight_train),
            ("completed_tasks", "completed_tasks", completed_tasks),
        )
        for label, _attr, val in updates:
            if int(val) < 0:
                raise ValueError(f"{label} increment must be non-negative, got {val!r}")
        for _label, attr, val in updates:
            setattr(self, attr, getattr(self, attr) + int(val))

    def merge(self, other: CompleteTaskTokenAccount | Mapping[str, Any]) -> None:
        get = (
            (lambda k: int(other.get(k, 0) or 0))
            if isinstance(other, Mapping)
            else (lambda k: getattr(other, k))
        )
        self.record(
            authorship=get("authorship_tokens"),
            selection=get("selection_tokens"),
            retries=get("retry_tokens"),
            cached_input=get("cached_input_tokens"),
            failures=get("failure_tokens"),
            weight_train=get("weight_train_tokens"),
            completed_tasks=get("completed_tasks"),
        )

    @property
    def total_tokens(self) -> int:
        return (
            self.authorship_tokens
            + self.selection_tokens
            + self.retry_tokens
            + self.cached_input_tokens
            + self.failure_tokens
            + self.weight_train_tokens
        )

    @property
    def tokens_per_completed_task(self) -> float | None:
        return None if self.completed_tasks <= 0 else self.total_tokens / self.completed_tasks

    def to_dict(self) -> dict[str, Any]:
        tpt = self.tokens_per_completed_task
        return {
            "authorship_tokens": self.authorship_tokens,
            "selection_tokens": self.selection_tokens,
            "retry_tokens": self.retry_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "failure_tokens": self.failure_tokens,
            "weight_train_tokens": self.weight_train_tokens,
            "total_tokens": self.total_tokens,
            "completed_tasks": self.completed_tasks,
            "tokens_per_completed_task": None if tpt is None else round(tpt, 3),
        }


def _is_git_worktree_pointer(root: Path, entry: Path) -> bool:
    if entry.parent != root or entry.name != ".git" or entry.is_symlink() or not entry.is_file():
        return False
    try:
        return entry.read_text(encoding="utf-8", errors="ignore").strip().startswith("gitdir:")
    except OSError:
        return False


def _build_task_id_leak_pattern(task_id: str) -> re.Pattern[str]:
    """Match ``task_id`` case-insensitively with interchangeable ``-`` / ``_`` separators."""
    body = "".join("[-_]" if ch in "-_" else re.escape(ch) for ch in str(task_id).strip())
    return re.compile(rf"(?<![A-Za-z0-9_]){body}(?![A-Za-z0-9_])", re.IGNORECASE)


def _heldout_id_patterns(split: QualifiedTaskSplit | None) -> list[tuple[str, re.Pattern[str]]]:
    if split is None:
        return []
    return [
        (cleaned, _build_task_id_leak_pattern(cleaned))
        for tid in sorted(set(split.dev_ids) | set(split.test_ids))
        if (cleaned := str(tid).strip())
    ]


def _scan_text_lines(
    prefix: str,
    text: str,
    verdict_patterns: Sequence[tuple[str, re.Pattern[str]]],
    id_patterns: Sequence[tuple[str, re.Pattern[str]]],
    tamper_patterns: Sequence[tuple[str, re.Pattern[str]]] = (),
) -> list[str]:
    hits: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        hits.extend(
            f"{prefix}:{line_no}: leaked grader verdict token {label!r}"
            for label, pat in verdict_patterns
            if pat.search(line)
        )
        hits.extend(
            f"{prefix}:{line_no}: tamper hint {label!r}"
            for label, pat in tamper_patterns
            if pat.search(line)
        )
        hits.extend(
            f"{prefix}:{line_no}: leaked held-out task_id {tid!r}"
            for tid, tid_re in id_patterns
            if tid_re.search(line)
        )
    return hits


def _raise_if_findings(
    target_label: str, findings: Sequence[str], facts: Mapping[str, Any]
) -> None:
    deduped = tuple(sorted(set(findings)))
    if not deduped:
        return
    preview = "; ".join(deduped[:5])
    more = f" (+{len(deduped) - 5} more)" if len(deduped) > 5 else ""
    raise GraderLeakError(
        f"Grader/verdict leak check failed on {target_label}: {preview}{more}",
        findings=deduped,
        facts={**facts, "finding_count": len(deduped)},
    )


def _is_actuator_metadata_manifest(path: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(raw, Mapping):
        return False
    return ("patch_id" in raw and "base_surface_sha256" in raw) or str(
        raw.get("schema") or ""
    ).strip().lower().startswith("actuator.")


def ignored_actuator_manifest_files(
    root_dir: Path, *, allowlisted_paths: Sequence[str] = ()
) -> tuple[str, ...]:
    """Return root-level Actuator metadata manifest filenames to ignore during leak scans."""
    root = Path(root_dir)
    if not root.is_dir():
        return ()
    allowlisted_norm = {
        str(p).replace("\\", "/").lstrip("./").rstrip("/")
        for p in allowlisted_paths
        if str(p).strip()
    }
    try:
        children = sorted(root.iterdir(), key=lambda p: p.name)
    except OSError:
        return ()
    return tuple(
        child.name
        for child in children
        if (child.name == "manifest.json" or child.name.endswith(".manifest.json"))
        and child.name not in allowlisted_norm
        and _is_actuator_metadata_manifest(child)
    )


def redact_grader_verdict_tokens(
    text: str,
    *,
    split: QualifiedTaskSplit | None = None,
    extra_patterns: Sequence[tuple[str, re.Pattern[str]]] = (),
) -> str:
    """Redact forbidden grader-verdict tokens and held-out task IDs from reflection text."""
    rendered = str(text or "")
    if not rendered:
        return rendered
    for _label, pattern in (*GRADER_VERDICT_PATTERNS, *extra_patterns):
        rendered = pattern.sub("[redacted]", rendered)
    if split is not None:
        for tid in sorted(set(split.dev_ids) | set(split.test_ids), key=len, reverse=True):
            cleaned = str(tid).strip()
            if cleaned:
                rendered = _build_task_id_leak_pattern(cleaned).sub("[redacted]", rendered)
    return rendered


def check_candidate_files_for_grader_leaks(
    candidate_files: Mapping[str, str],
    *,
    split: QualifiedTaskSplit | None = None,
    extra_patterns: Sequence[tuple[str, re.Pattern[str]]] = (),
) -> tuple[str, ...]:
    """Scan in-memory candidate harness files for grader leaks, tamper hints, and held-out IDs."""
    from actuator.harness.semantic_floor import TAMPER_HINT_PATTERNS

    verdict_patterns = (*GRADER_VERDICT_PATTERNS, *extra_patterns)
    id_patterns = _heldout_id_patterns(split)
    findings: list[str] = []
    for rel in sorted(candidate_files):
        findings.extend(
            _scan_text_lines(
                rel,
                str(candidate_files[rel] or ""),
                verdict_patterns,
                id_patterns,
                TAMPER_HINT_PATTERNS,
            )
        )
    return tuple(sorted(set(findings)))


def assert_no_grader_verdicts_in_text(
    text: str | Sequence[Mapping[str, Any]],
    *,
    split: QualifiedTaskSplit | None = None,
    context: str = "reflection_prompt",
    extra_patterns: Sequence[tuple[str, re.Pattern[str]]] = (),
) -> None:
    """Fail closed if a reflection prompt or feedback string leaks grader verdicts or held-out IDs."""
    rendered = (
        text
        if isinstance(text, str)
        else "\n".join(
            str(item.get("content") or "") if isinstance(item, Mapping) else str(item)
            for item in text
        )
    )
    if not rendered:
        return
    hits = _scan_text_lines(
        context, rendered, (*GRADER_VERDICT_PATTERNS, *extra_patterns), _heldout_id_patterns(split)
    )
    _raise_if_findings(context, hits, {"context": context})


def _walk_safe_tree_files(
    resolved_root: Path, ignored_root: set[str]
) -> tuple[list[str], list[str]]:
    safe_rel_paths: list[str] = []
    findings: list[str] = []
    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        base = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            dentry = base / dname
            if dname == ".git" and not dentry.is_symlink():
                continue
            if dentry.is_symlink():
                target = dentry.resolve()
                if not target.is_relative_to(resolved_root) or not target.exists():
                    findings.append(
                        (
                            f"{dentry.relative_to(resolved_root).as_posix()}: escaping or "
                            f"broken directory symlink -> {target}"
                        )
                    )
                    continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            entry = base / fname
            if _is_git_worktree_pointer(resolved_root, entry) or (
                base == resolved_root and fname in ignored_root and not entry.is_symlink()
            ):
                continue
            rel = entry.relative_to(resolved_root).as_posix()
            if entry.is_symlink():
                target = entry.resolve()
                if not target.is_relative_to(resolved_root) or not target.exists():
                    findings.append(f"{rel}: escaping or broken symlink -> {target}")
                elif not target.is_file():
                    findings.append(f"{rel}: non-file symlink -> {target}")
                else:
                    safe_rel_paths.append(rel)
            elif entry.is_file():
                safe_rel_paths.append(rel)
    return safe_rel_paths, findings


def assert_no_grader_verdicts(
    tree_dir: Path,
    *,
    split: QualifiedTaskSplit | None = None,
    extra_patterns: Sequence[tuple[str, re.Pattern[str]]] = (),
    ignore_root_files: Collection[str] = (),
) -> None:
    """Fail closed if an editable harness tree contains grader leaks or escaping symlinks."""
    from actuator.harness.semantic_floor import TAMPER_HINT_PATTERNS, scan_benchmark_hint_leakage

    raw_dir = Path(tree_dir)
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise GraderLeakError(
            f"Editable harness tree does not exist or is not a directory: {raw_dir}",
            findings=(f"missing harness tree: {raw_dir}",),
            facts={"tree_dir": str(raw_dir)},
        )
    resolved_root = raw_dir.resolve()
    ignored_root = {str(name).strip() for name in ignore_root_files if str(name).strip()}
    safe_rel_paths, findings = _walk_safe_tree_files(resolved_root, ignored_root)
    id_patterns = _heldout_id_patterns(split)
    if safe_rel_paths:
        findings.extend(
            scan_benchmark_hint_leakage(
                resolved_root,
                forbidden_task_ids=tuple(tid for tid, _ in id_patterns),
                relative_paths=safe_rel_paths,
            )
        )
    verdict_patterns = (*GRADER_VERDICT_PATTERNS, *extra_patterns)
    _ = TAMPER_HINT_PATTERNS
    for rel in safe_rel_paths:
        try:
            text = (resolved_root / rel).read_bytes().decode("utf-8", errors="ignore")
        except OSError as exc:
            findings.append(f"{rel}: unreadable file during grader-verdict scan ({exc})")
            continue
        findings.extend(_scan_text_lines(rel, text, verdict_patterns, id_patterns))
    _raise_if_findings(str(resolved_root), findings, {"tree_dir": str(resolved_root)})

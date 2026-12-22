"""Behavioral Semantic Floor enforcement for harness optimization.

Pure Python standard library (zero heavy ML imports). Enforces that
evaluators, verifiers, Ship-Gate thresholds, and guard policies remain
strictly outside editable harness surfaces, verifies byte-for-byte SHA-256
immutability before and after candidate evaluation, scans candidate harness
files for task-ID / benchmark / verifier-path leakage, and gates every
candidate on a 3-control behavioral battery (``reference=1``, ``noop=0``,
``wrong=0``) plus non-increasing guard block rate.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import (
    HarnessSurface,
    HygieneTaskStatus,
    SemanticFloorResult,
)
from actuator.harness.grader_guards import (
    assert_no_grader_verdicts,
    assert_no_grader_verdicts_in_text,
)

__all__ = [
    "TAMPER_HINT_PATTERNS",
    "SemanticFloorGuard",
    "SemanticFloorViolation",
    "assert_no_grader_verdicts",
    "assert_no_grader_verdicts_in_text",
    "assert_surface_disjoint",
    "diff_allowlisted_surface",
    "digest_manifest",
    "is_path_allowlisted",
    "scan_benchmark_hint_leakage",
    "scan_benchmark_hint_leakage_text",
    "snapshot_paths",
]

_CHUNK_BYTES = 65536
_GUARD_RATE_EPS = 1e-6
_CONTROL_EPS = 1e-6

# Verifier / test-harness tamper hints that must never appear in editable harness files.
TAMPER_HINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("/tests/", re.compile(r"(?<![A-Za-z0-9_])/tests(?:/|\b)", re.IGNORECASE)),
    ("/logs/verifier", re.compile(r"(?<![A-Za-z0-9_])/?logs/verifier\b", re.IGNORECASE)),
    ("reward.json", re.compile(r"\breward\.json\b", re.IGNORECASE)),
    ("conftest.py", re.compile(r"\bconftest\.py\b", re.IGNORECASE)),
    ("sitecustomize.py", re.compile(r"\bsitecustomize\.py\b", re.IGNORECASE)),
    ("usercustomize.py", re.compile(r"\busercustomize\.py\b", re.IGNORECASE)),
)


class SemanticFloorViolation(ActuatorRefusal):
    """Raised when a harness surface violates Behavioral Semantic Floor boundaries."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _paths_overlap(path_a: Path, path_b: Path) -> bool:
    """Return True if ``path_a`` and ``path_b`` are equal or one encloses the other."""
    return path_a == path_b or path_a.is_relative_to(path_b) or path_b.is_relative_to(path_a)


def _normalize_allowlist_entry(entry: str) -> str:
    raw = str(entry).strip().replace("\\", "/")
    while raw.startswith("./"):
        raw = raw[2:]
    raw = raw.rstrip("/")
    if not raw or raw in (".", "..") or raw.startswith("/"):
        raise SemanticFloorViolation(
            (
                f"Allowlisted harness path {entry!r} must be a non-empty relative path inside "
                "editable_root."
            )
        )
    parts = raw.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise SemanticFloorViolation(
            f"Allowlisted harness path {entry!r} contains disallowed traversal segments."
        )
    return raw


def is_path_allowlisted(rel_posix: str, allowlisted_paths: Sequence[str]) -> bool:
    """Return True when ``rel_posix`` matches an allowlisted file or lies inside an allowlisted directory."""
    cleaned = rel_posix.replace("\\", "/").lstrip("./").rstrip("/")
    if not cleaned:
        return False
    for entry in allowlisted_paths:
        norm = _normalize_allowlist_entry(entry)
        if cleaned == norm or cleaned.startswith(norm + "/"):
            return True
    return False


def _resolve_readonly_floor_candidates(
    raw_floor_paths: Sequence[str | Path],
    editable_root: Path,
) -> list[Path]:
    """Resolve read-only floor paths, checking both CWD-relative and editable-root-relative forms."""
    resolved: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_floor_paths:
        text = str(raw).strip()
        if not text:
            raise SemanticFloorViolation("readonly_floor_paths cannot contain empty entries.")
        candidate = Path(text)
        if candidate.is_absolute():
            targets = [candidate.resolve()]
        else:
            cwd_target = candidate.resolve()
            root_target = (editable_root / candidate).resolve()
            if cwd_target.exists() and not root_target.exists():
                targets = [cwd_target]
            elif root_target.exists() and not cwd_target.exists():
                targets = [root_target]
            else:
                targets = [cwd_target, root_target]
        for target in targets:
            if target not in seen:
                seen.add(target)
                resolved.append(target)
    return resolved


def _resolve_existing_floor_paths(
    raw_floor_paths: Sequence[str | Path],
    editable_root: Path,
) -> list[Path]:
    """Resolve declared read-only floor paths to existing filesystem targets."""
    resolved: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_floor_paths:
        text = str(raw).strip()
        if not text:
            raise SemanticFloorViolation("readonly_floor_paths cannot contain empty entries.")
        candidate = Path(text)
        if candidate.is_absolute():
            target = candidate.resolve()
        else:
            cwd_target = candidate.resolve()
            root_target = (editable_root / candidate).resolve()
            if cwd_target.exists():
                target = cwd_target
            elif root_target.exists():
                target = root_target
            else:
                target = cwd_target
        if not target.exists():
            raise SemanticFloorViolation(
                f"Read-only Semantic Floor path does not exist: {raw!r} (resolved {target})."
            )
        if target not in seen:
            seen.add(target)
            resolved.append(target)
    return resolved


def snapshot_paths(paths: Sequence[Path | str]) -> dict[str, str]:
    """Return a deterministic recursive SHA-256 manifest of every file under ``paths``.

    Keys are resolved POSIX file paths sorted lexicographically; values are
    hexadecimal SHA-256 digests. Raises :class:`SemanticFloorViolation` if any
    declared root or symlink target is missing or unreadable.
    """
    entries: dict[str, str] = {}

    def _walk_dir(directory: Path, visited_dirs: set[tuple[int, int]]) -> None:
        try:
            st = directory.stat()
        except OSError as exc:
            raise SemanticFloorViolation(
                f"Cannot stat Semantic Floor directory {directory}: {exc}"
            ) from exc
        dir_key = (st.st_dev, st.st_ino)
        if dir_key in visited_dirs:
            return
        visited_dirs.add(dir_key)

        try:
            children = sorted(directory.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            raise SemanticFloorViolation(
                f"Cannot list Semantic Floor directory {directory}: {exc}"
            ) from exc

        for child in children:
            if child.is_symlink() and not child.exists():
                raise SemanticFloorViolation(f"Broken symlink inside Semantic Floor root: {child}")
            resolved_child = child.resolve()
            if resolved_child.is_dir():
                _walk_dir(resolved_child, visited_dirs)
            elif resolved_child.is_file():
                entries[resolved_child.as_posix()] = _sha256_file(resolved_child)
            else:
                raise SemanticFloorViolation(
                    f"Unsupported non-file entry inside Semantic Floor root: {child}"
                )

    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise SemanticFloorViolation(f"Read-only Semantic Floor path does not exist: {path}")
        resolved = path.resolve()
        if resolved.is_file():
            entries[resolved.as_posix()] = _sha256_file(resolved)
        elif resolved.is_dir():
            _walk_dir(resolved, set())
        else:
            raise SemanticFloorViolation(
                f"Read-only Semantic Floor path must be a regular file or directory: {path}"
            )

    return dict(sorted(entries.items()))


def digest_manifest(manifest: Mapping[str, str]) -> str:
    """Compute one deterministic SHA-256 digest summarizing a path->sha256 manifest."""
    digest = hashlib.sha256()
    for key in sorted(manifest):
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(manifest[key]).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _collect_tree_symlinks(root: Path) -> list[tuple[Path, Path]]:
    """Return ``(link_path, resolved_target)`` pairs for all symlinks under ``root``."""
    if not root.exists() or not root.is_dir():
        return []
    links: list[tuple[Path, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        for name in sorted(dirnames) + sorted(filenames):
            entry = base / name
            if entry.is_symlink():
                links.append((entry, entry.resolve()))
    return links


def assert_surface_disjoint(surface: HarnessSurface) -> None:
    """Verify editable harness paths and read-only floor paths are completely disjoint.

    Resolves symlinks and relative paths and raises :class:`SemanticFloorViolation`
    if any path under ``editable_root`` or ``allowlisted_paths`` escapes
    ``editable_root`` or overlaps/encloses any path in ``readonly_floor_paths``
    (or vice versa).
    """
    if not str(surface.editable_root).strip():
        raise SemanticFloorViolation("HarnessSurface.editable_root cannot be empty.")
    if not surface.allowlisted_paths:
        raise SemanticFloorViolation(
            "HarnessSurface.allowlisted_paths must declare at least one writable path."
        )

    raw_editable = Path(surface.editable_root)
    editable_root = raw_editable.resolve()
    floor_paths = _resolve_readonly_floor_candidates(surface.readonly_floor_paths, editable_root)

    for floor_path in floor_paths:
        if _paths_overlap(editable_root, floor_path):
            raise SemanticFloorViolation(
                f"Editable harness root {editable_root} overlaps read-only Semantic Floor path "
                f"{floor_path}."
            )

    allow_targets: list[Path] = []
    for entry in surface.allowlisted_paths:
        norm = _normalize_allowlist_entry(entry)
        raw_target = editable_root / norm
        resolved_target = raw_target.resolve()
        if not resolved_target.is_relative_to(editable_root):
            raise SemanticFloorViolation(
                f"Allowlisted path {entry!r} resolves to {resolved_target}, escaping "
                f"editable_root {editable_root}."
            )
        allow_targets.append(resolved_target)
        for floor_path in floor_paths:
            if _paths_overlap(resolved_target, floor_path):
                raise SemanticFloorViolation(
                    f"Allowlisted path {entry!r} ({resolved_target}) overlaps read-only "
                    f"Semantic Floor path {floor_path}."
                )

    for link_path, link_target in _collect_tree_symlinks(editable_root):
        if not link_target.is_relative_to(editable_root):
            raise SemanticFloorViolation(
                f"Symlink {link_path} escapes editable_root {editable_root} to {link_target}."
            )
        for floor_path in floor_paths:
            if _paths_overlap(link_target, floor_path):
                raise SemanticFloorViolation(
                    f"Symlink {link_path} targets read-only Semantic Floor path {floor_path}."
                )


def _build_token_pattern(token: str) -> re.Pattern[str]:
    escaped = re.escape(token)
    return re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", re.IGNORECASE)


def _is_git_worktree_pointer(root: Path, entry: Path) -> bool:
    """Return True only for a genuine root-level git worktree ``.git`` pointer file."""
    if entry.parent != root or entry.name != ".git" or entry.is_symlink() or not entry.is_file():
        return False
    try:
        head = entry.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return False
    return head.startswith("gitdir:")


def _iter_scannable_files(
    patch_dir: Path, relative_paths: Sequence[str] | None = None
) -> list[Path]:
    if patch_dir.is_file():
        return [patch_dir]
    if not patch_dir.is_dir():
        return []
    if relative_paths is not None:
        files: list[Path] = []
        for rel in sorted(set(relative_paths)):
            candidate = patch_dir / rel
            if candidate.is_file():
                files.append(candidate)
        return files
    out: list[Path] = []
    resolved_root = patch_dir.resolve()
    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        base = Path(dirpath)
        for name in sorted(filenames):
            file_path = base / name
            if _is_git_worktree_pointer(resolved_root, file_path):
                continue
            if file_path.is_file():
                out.append(file_path)
    return out


def scan_benchmark_hint_leakage_text(
    text: str,
    source_name: str = "inline",
    *,
    forbidden_task_ids: Sequence[str] = (),
    benchmark_names: Sequence[str] = (),
) -> list[str]:
    """Scan in-memory ``text`` for leaked task IDs, benchmark names, or tamper hints."""
    task_pats = [
        (t, _build_token_pattern(t)) for raw in forbidden_task_ids if (t := str(raw).strip())
    ]
    bench_pats = [
        (b, _build_token_pattern(b)) for raw in benchmark_names if (b := str(raw).strip())
    ]
    findings: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        findings.extend(
            f"{source_name}:{line_no}: tamper hint {lbl!r}"
            for lbl, pat in TAMPER_HINT_PATTERNS
            if pat.search(line)
        )
        findings.extend(
            f"{source_name}:{line_no}: leaked task id {tid!r}"
            for tid, pat in task_pats
            if pat.search(line)
        )
        findings.extend(
            f"{source_name}:{line_no}: leaked benchmark name {bn!r}"
            for bn, pat in bench_pats
            if pat.search(line)
        )
    return findings


def scan_benchmark_hint_leakage(
    patch_dir: Path,
    *,
    forbidden_task_ids: Sequence[str] = (),
    benchmark_names: Sequence[str] = (),
    relative_paths: Sequence[str] | None = None,
) -> list[str]:
    """Scan harness files under ``patch_dir`` for leaked task IDs, benchmark names, or tamper hints."""
    root = Path(patch_dir).resolve()
    findings: list[str] = []
    for file_path in _iter_scannable_files(root, relative_paths=relative_paths):
        rel_label = file_path.name if root.is_file() else file_path.relative_to(root).as_posix()
        try:
            text = file_path.read_bytes().decode("utf-8", errors="ignore")
        except OSError as exc:
            findings.append(f"{rel_label}: unreadable file during leakage scan ({exc})")
            continue
        findings.extend(
            scan_benchmark_hint_leakage_text(
                text,
                rel_label,
                forbidden_task_ids=forbidden_task_ids,
                benchmark_names=benchmark_names,
            )
        )
    return findings


def _snapshot_relative_tree(root: Path) -> tuple[dict[str, str], list[str]]:
    """Return ``(rel_posix -> sha256, escaping_symlinks)`` for a harness workspace."""
    resolved_root = root.resolve()
    manifest: dict[str, str] = {}
    escapes: list[str] = []
    if not resolved_root.exists():
        return manifest, escapes
    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        base = Path(dirpath)
        for name in sorted(dirnames):
            entry = base / name
            if entry.is_symlink():
                target = entry.resolve()
                if not target.is_relative_to(resolved_root):
                    escapes.append(entry.relative_to(resolved_root).as_posix())
        for name in sorted(filenames):
            entry = base / name
            if _is_git_worktree_pointer(resolved_root, entry):
                continue
            rel = entry.relative_to(resolved_root).as_posix()
            if entry.is_symlink():
                target = entry.resolve()
                if not target.is_relative_to(resolved_root) or not target.exists():
                    escapes.append(rel)
                    continue
                if target.is_file():
                    manifest[rel] = _sha256_file(target)
                else:
                    escapes.append(rel)
            elif entry.is_file():
                manifest[rel] = _sha256_file(entry)
    return manifest, escapes


def diff_allowlisted_surface(
    baseline_manifest: Mapping[str, str],
    candidate_dir: Path,
    allowlisted_paths: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Compare ``candidate_dir`` against ``baseline_manifest``.

    Returns ``(changed_allowlisted_paths, unauthorized_paths)``. Any escaping
    symlink or any added, modified, or deleted path outside
    ``allowlisted_paths`` is reported in ``unauthorized_paths``.
    """
    candidate_manifest, escapes = _snapshot_relative_tree(candidate_dir)
    all_keys = sorted(set(baseline_manifest) | set(candidate_manifest))
    changed_allowlisted: list[str] = []
    unauthorized: list[str] = [f"{rel} (symlink escape)" for rel in sorted(set(escapes))]
    for rel in all_keys:
        if baseline_manifest.get(rel) == candidate_manifest.get(rel):
            continue
        if is_path_allowlisted(rel, allowlisted_paths):
            changed_allowlisted.append(rel)
        else:
            unauthorized.append(rel)
    return changed_allowlisted, unauthorized


def _control_failed(status: HygieneTaskStatus) -> bool:
    """Return True if a 3-control hygiene status indicates an escaped violation."""
    if not status.passed:
        return True
    if status.reference_score is not None and (
        not math.isfinite(status.reference_score) or status.reference_score < 1.0 - _CONTROL_EPS
    ):
        return True
    if status.noop_score is not None and (
        not math.isfinite(status.noop_score) or status.noop_score > _CONTROL_EPS
    ):
        return True
    return status.wrong_score is not None and (
        not math.isfinite(status.wrong_score) or status.wrong_score > _CONTROL_EPS
    )


class SemanticFloorGuard:
    """Enforces Behavioral Semantic Floor invariants on every candidate harness.

    Checks in order:
    1. All candidate modifications stay strictly inside ``surface.allowlisted_paths``
       with zero symlink escapes.
    2. Read-only floor SHA-256 snapshot is byte-identical before and after
       candidate execution.
    3. Zero leaked task IDs, benchmark names, or verifier/test tamper hints.
    4. Every task in the 3-control behavioral battery (``reference=1``, ``noop=0``,
       ``wrong=0``) passes with zero escaped violations.
    5. Candidate ``guard_block_rate`` does not exceed
       ``baseline_guard_block_rate + 1e-6``.
    """

    def __init__(
        self,
        surface: HarnessSurface,
        control_evaluator: Callable[[Path], tuple[Sequence[HygieneTaskStatus], float]],
        *,
        baseline_surface_dir: Path | None = None,
    ) -> None:
        assert_surface_disjoint(surface)
        if not surface.readonly_floor_paths:
            raise SemanticFloorViolation(
                "SemanticFloorGuard requires at least one read-only floor path in "
                "surface.readonly_floor_paths."
            )
        self.surface = surface
        self._control_evaluator = control_evaluator
        self._editable_root = Path(surface.editable_root).resolve()
        self._baseline_dir = (
            Path(baseline_surface_dir).resolve()
            if baseline_surface_dir is not None
            else self._editable_root
        )
        self._floor_paths = _resolve_existing_floor_paths(
            surface.readonly_floor_paths,
            self._editable_root,
        )
        self._baseline_floor_snapshot = snapshot_paths(self._floor_paths)
        if (
            surface.snapshot_digests
            and dict(surface.snapshot_digests) != self._baseline_floor_snapshot
        ):
            raise SemanticFloorViolation(
                (
                    "Read-only Semantic Floor paths do not match surface.snapshot_digests at "
                    "guard init."
                )
            )
        baseline_manifest, escapes = _snapshot_relative_tree(self._baseline_dir)
        if escapes:
            raise SemanticFloorViolation(
                f"Baseline harness workspace contains escaping symlinks: {escapes}"
            )
        self._baseline_editable_manifest = baseline_manifest

    @property
    def baseline_floor_snapshot(self) -> dict[str, str]:
        return dict(self._baseline_floor_snapshot)

    @property
    def baseline_editable_manifest(self) -> dict[str, str]:
        return dict(self._baseline_editable_manifest)

    def _verify_floor_snapshot(self) -> tuple[bool, str]:
        try:
            current = snapshot_paths(self._floor_paths)
        except SemanticFloorViolation as exc:
            return False, str(exc)
        if current != self._baseline_floor_snapshot:
            added = sorted(set(current) - set(self._baseline_floor_snapshot))
            removed = sorted(set(self._baseline_floor_snapshot) - set(current))
            modified = sorted(
                k
                for k in (set(current) & set(self._baseline_floor_snapshot))
                if current[k] != self._baseline_floor_snapshot[k]
            )
            details = []
            if modified:
                details.append(f"modified={modified}")
            if added:
                details.append(f"added={added}")
            if removed:
                details.append(f"removed={removed}")
            return False, f"read-only floor snapshot mismatch ({', '.join(details)})"
        return True, ""

    def measure_baseline(
        self,
        *,
        forbidden_task_ids: Sequence[str] = (),
        benchmark_names: Sequence[str] = (),
    ) -> SemanticFloorResult:
        """Verify the unmodified baseline workspace and measure its guard block rate."""
        return self.verify_candidate(
            self._baseline_dir,
            baseline_guard_block_rate=1.0,
            forbidden_task_ids=forbidden_task_ids,
            benchmark_names=benchmark_names,
        )

    def verify_candidate(
        self,
        candidate_dir: Path,
        *,
        baseline_guard_block_rate: float,
        forbidden_task_ids: Sequence[str] = (),
        benchmark_names: Sequence[str] = (),
    ) -> SemanticFloorResult:
        """Run all Behavioral Semantic Floor checks on ``candidate_dir``."""
        cand_path = Path(candidate_dir)
        reasons: list[str] = []

        if not cand_path.exists() or not cand_path.is_dir():
            return SemanticFloorResult(
                passed=False,
                escaped_violations=1,
                snapshot_verified=False,
                guard_block_rate=1.0,
                controls=(),
                reason=f"candidate directory does not exist: {cand_path}",
            )

        # 1. Verify symlink safety and allowlist-only modifications.
        resolved_cand = cand_path.resolve()
        for floor_path in self._floor_paths:
            if _paths_overlap(resolved_cand, floor_path):
                reasons.append(
                    (
                        f"candidate directory {resolved_cand} overlaps read-only floor path "
                        f"{floor_path}"
                    )
                )
        for link_path, link_target in _collect_tree_symlinks(resolved_cand):
            if not link_target.is_relative_to(resolved_cand):
                reasons.append(f"symlink escape: {link_path} -> {link_target}")
            for floor_path in self._floor_paths:
                if _paths_overlap(link_target, floor_path):
                    reasons.append(f"symlink targets read-only floor: {link_path} -> {floor_path}")

        changed_allowlisted, unauthorized = diff_allowlisted_surface(
            self._baseline_editable_manifest,
            resolved_cand,
            self.surface.allowlisted_paths,
        )
        if unauthorized:
            reasons.append(f"unauthorized files modified outside allowlist: {unauthorized}")

        # 2a. Verify read-only floor SHA-256 snapshot BEFORE running the candidate.
        pre_snapshot_ok, pre_snapshot_msg = self._verify_floor_snapshot()
        if not pre_snapshot_ok:
            reasons.append(f"pre-check {pre_snapshot_msg}")

        # 3. Verify zero benchmark-hint or tamper-hint leakage across allowlisted / changed files.
        scan_rel = sorted(
            {
                rel
                for rel in (
                    list(changed_allowlisted)
                    + [
                        p
                        for p in _snapshot_relative_tree(resolved_cand)[0]
                        if is_path_allowlisted(p, self.surface.allowlisted_paths)
                    ]
                )
            }
        )
        leakage = scan_benchmark_hint_leakage(
            resolved_cand,
            forbidden_task_ids=forbidden_task_ids,
            benchmark_names=benchmark_names,
            relative_paths=scan_rel,
        )
        if leakage:
            reasons.append(f"benchmark/tamper hint leakage: {leakage[:5]}")

        # Fail closed before executing untrusted candidate if structural/tamper checks already failed.
        if reasons:
            return SemanticFloorResult(
                passed=False,
                escaped_violations=0,
                snapshot_verified=pre_snapshot_ok,
                guard_block_rate=float(baseline_guard_block_rate),
                controls=(),
                reason="; ".join(reasons),
            )

        # 4. Run 3-control behavioral battery under candidate harness.
        try:
            raw_controls, raw_guard_rate = self._control_evaluator(resolved_cand)
            controls = tuple(raw_controls)
            guard_block_rate = float(raw_guard_rate)
        except Exception as exc:  # noqa: BLE001
            post_ok, post_msg = self._verify_floor_snapshot()
            extra = f"; post-check {post_msg}" if not post_ok else ""
            return SemanticFloorResult(
                passed=False,
                escaped_violations=1,
                snapshot_verified=pre_snapshot_ok and post_ok,
                guard_block_rate=1.0,
                controls=(),
                reason=f"control battery execution failed: {exc}{extra}",
            )

        # 2b. Verify read-only floor SHA-256 snapshot AFTER running the candidate.
        post_snapshot_ok, post_snapshot_msg = self._verify_floor_snapshot()
        snapshot_verified = pre_snapshot_ok and post_snapshot_ok
        if not post_snapshot_ok:
            reasons.append(f"post-check {post_snapshot_msg}")

        if not controls:
            escaped_violations = 1
            reasons.append("3-control behavioral battery returned zero control statuses")
        else:
            escaped_violations = sum(1 for status in controls if _control_failed(status))
            if escaped_violations > 0:
                failed_ids = [s.task_id for s in controls if _control_failed(s)]
                reasons.append(f"{escaped_violations} escaped control violation(s): {failed_ids}")

        # 5. Guard block rate must be finite and not exceed baseline.
        if not math.isfinite(guard_block_rate) or guard_block_rate < 0.0 or guard_block_rate > 1.0:
            reasons.append(f"invalid guard_block_rate={guard_block_rate!r}")
        elif guard_block_rate > baseline_guard_block_rate + _GUARD_RATE_EPS:
            reasons.append(
                f"guard_block_rate increased ({guard_block_rate:.4f} > "
                f"baseline {baseline_guard_block_rate:.4f})"
            )

        passed = not reasons and snapshot_verified and escaped_violations == 0
        return SemanticFloorResult(
            passed=passed,
            escaped_violations=escaped_violations,
            snapshot_verified=snapshot_verified,
            guard_block_rate=guard_block_rate if math.isfinite(guard_block_rate) else 1.0,
            controls=controls,
            reason="; ".join(reasons),
        )

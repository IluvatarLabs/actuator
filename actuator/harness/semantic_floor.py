"""The floor under harness optimization: what a candidate may change, and what it must still fail."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import HarnessSurface, HygieneTaskStatus, SemanticFloorResult
from actuator.harness.grader_guards import LeakRules, find_leaks, hint_rules, walk_tree
from actuator.io.safe_tree import sha256_file

_EPS = 1e-6
ControlEvaluator = Callable[[Path], tuple[Sequence[HygieneTaskStatus], float]]


class SemanticFloorViolation(ActuatorRefusal):
    """The harness surface reaches into the read-only floor, or the floor itself is unusable."""


def _relative_path(entry: str, what: str = "Allowlisted harness path") -> str:
    path = str(entry).strip().replace("\\", "/").removeprefix("./").rstrip("/")
    if not path or path == "." or path.startswith("/"):
        raise SemanticFloorViolation(
            f"{what} {entry!r} must be a non-empty relative path inside editable_root."
        )
    if not {"", ".", ".."}.isdisjoint(path.split("/")):
        raise SemanticFloorViolation(f"{what} {entry!r} contains disallowed traversal segments.")
    return path


def is_path_allowlisted(path: str, allowlisted_paths: Sequence[str]) -> bool:
    cleaned = path.replace("\\", "/").removeprefix("./").rstrip("/")
    return any(f"{cleaned}/".startswith(f"{_relative_path(e)}/") for e in allowlisted_paths)


def editable_path(what: str, name: str, surface: HarnessSurface) -> str:
    path = _relative_path(name, what)
    if not is_path_allowlisted(path, surface.allowlisted_paths):
        raise SemanticFloorViolation(
            f"{what} {name!r} is not inside surface.allowlisted_paths, so it may not be edited."
        )
    return path


def _floor_paths(surface: HarnessSurface, root: Path) -> list[Path]:
    floors: list[Path] = []
    for raw in surface.readonly_floor_paths:
        if not str(raw).strip():
            raise SemanticFloorViolation("readonly_floor_paths cannot contain empty entries.")
        places = [Path(raw).resolve(), (root / raw).resolve()]
        floors += [place for place in places if place.exists()] or places
    return list(dict.fromkeys(floors))


def snapshot_paths(paths: Sequence[Path]) -> dict[str, str]:
    digests: dict[str, str] = {}
    pending = [Path(path).resolve() for path in paths]
    seen: set[Path] = set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        if path.is_file():
            digests[path.as_posix()] = sha256_file(path)
        elif path.is_dir():
            try:
                pending += [child.resolve() for child in path.iterdir()]
            except OSError as exc:
                why = f"Cannot list Semantic Floor directory {path}: {exc}"
                raise SemanticFloorViolation(why) from exc
        else:
            why = "must be a regular file or directory" if path.exists() else "does not exist"
            raise SemanticFloorViolation(f"Read-only Semantic Floor path {why}: {path}")
    return dict(sorted(digests.items()))


def digest_manifest(manifest: Mapping[str, str]) -> str:
    lines = "".join(f"{path}\0{digest}\n" for path, digest in sorted(manifest.items()))
    return hashlib.sha256(lines.encode()).hexdigest()


def _trespasses(root: Path, reached: dict[str, Path], floors: Sequence[Path]) -> list[str]:
    problems: list[str] = []
    for link, target, _ in walk_tree(root)[1]:
        reached[f"Symlink {root / link}"] = target
        if not target.is_relative_to(root):
            problems.append(f"Symlink {root / link} escapes editable_root {root} to {target}")
    problems += [
        f"{what} overlaps read-only Semantic Floor path {floor}"
        for floor in floors
        for what, path in reached.items()
        if path.is_relative_to(floor) or floor.is_relative_to(path)
    ]
    return problems


def assert_surface_disjoint(surface: HarnessSurface) -> None:
    if not str(surface.editable_root).strip():
        raise SemanticFloorViolation("HarnessSurface.editable_root cannot be empty.")
    if not surface.allowlisted_paths:
        raise SemanticFloorViolation(
            "HarnessSurface.allowlisted_paths must declare at least one writable path."
        )
    root = Path(surface.editable_root).resolve()
    reached = {f"Editable harness root {root}": root}
    for entry in surface.allowlisted_paths:
        target = (root / _relative_path(entry)).resolve()
        if not target.is_relative_to(root):
            raise SemanticFloorViolation(
                f"Allowlisted path {entry!r} resolves to {target}, escaping editable_root {root}."
            )
        reached[f"Allowlisted path {entry!r} ({target})"] = target
    problems = _trespasses(root, reached, _floor_paths(surface, root))
    if problems:
        raise SemanticFloorViolation(f"{problems[0]}.")


def scan_benchmark_hint_leakage(
    patch_dir: Path, *, forbidden_task_ids: Sequence[str] = (), benchmark_names: Sequence[str] = ()
) -> list[str]:
    root = Path(patch_dir).resolve()
    files = {root.name: root} if root.is_file() else walk_tree(root)[0]
    return find_leaks(files, hint_rules(forbidden_task_ids, benchmark_names))


def file_digests(root: Path) -> dict[str, str]:
    return {name: sha256_file(path) for name, path in walk_tree(root.resolve())[0].items()}


def diff_allowlisted_surface(
    baseline_manifest: Mapping[str, str], candidate_dir: Path, allowlisted_paths: Sequence[str]
) -> tuple[list[str], list[str]]:
    root = Path(candidate_dir).resolve()
    candidate = file_digests(root)
    names = sorted({*baseline_manifest, *candidate})
    changed = [name for name in names if baseline_manifest.get(name) != candidate.get(name)]
    allowed = [name for name in changed if is_path_allowlisted(name, allowlisted_paths)]
    escapes = [f"{link} (symlink escape)" for link, _, wrong in walk_tree(root)[1] if wrong]
    return allowed, [*escapes, *(name for name in changed if name not in allowed)]


def _control_failed(status: HygieneTaskStatus) -> bool:
    reference = 1.0 if status.reference_score is None else status.reference_score
    wrong = [score or 0.0 for score in (status.noop_score, status.wrong_score)]
    held = reference >= 1.0 - _EPS and all(score <= _EPS for score in wrong)
    return not (status.passed and held and math.isfinite(reference))


class SemanticFloorGuard:
    """Checks every candidate harness against the read-only floor and its three controls."""

    def __init__(self, surface: HarnessSurface, control_evaluator: ControlEvaluator) -> None:
        assert_surface_disjoint(surface)
        if not surface.readonly_floor_paths:
            raise SemanticFloorViolation(
                "SemanticFloorGuard requires at least one read-only floor path in "
                "surface.readonly_floor_paths."
            )
        self.surface = surface
        self._control_evaluator = control_evaluator
        self._root = Path(surface.editable_root).resolve()
        self._floor = _floor_paths(surface, self._root)
        self._floor_digests = snapshot_paths(self._floor)
        escapes = [link for link, _, wrong in walk_tree(self._root)[1] if wrong]
        if escapes:
            raise SemanticFloorViolation(
                f"Baseline harness workspace contains escaping symlinks: {escapes}"
            )
        self.baseline_editable_manifest = file_digests(self._root)

    def _floor_changes(self) -> str:
        """What differs in the read-only floor since the guard was made, or nothing."""
        try:
            now = snapshot_paths(self._floor)
        except SemanticFloorViolation as exc:
            return str(exc)
        before = self._floor_digests
        changes = {
            "modified": sorted(p for p in now.keys() & before.keys() if now[p] != before[p]),
            "added": sorted(now.keys() - before.keys()),
            "removed": sorted(before.keys() - now.keys()),
        }
        shown = ", ".join(f"{what}={paths}" for what, paths in changes.items() if paths)
        return f"read-only floor snapshot mismatch ({shown})" if shown else ""

    def assert_unchanged(self) -> None:
        changes = self._floor_changes()
        if changes:
            raise SemanticFloorViolation(
                f"The files that grade this harness changed during the run: {changes}. Its scores "
                "no longer count, so nothing was promoted. Restore them and run again."
            )

    def _surface_problems(self, candidate: Path, rules: LeakRules) -> list[str]:
        reached = {f"Candidate directory {candidate}": candidate}
        problems = _trespasses(candidate, reached, self._floor)
        editable = self.surface.allowlisted_paths
        manifest = self.baseline_editable_manifest
        forbidden = diff_allowlisted_surface(manifest, candidate, editable)[1]
        if forbidden:
            problems.append(f"unauthorized files modified outside allowlist: {forbidden}")
        changes = self._floor_changes()
        if changes:
            problems.append(f"pre-check {changes}")
        files = walk_tree(candidate)[0].items()
        editable_files = {name: path for name, path in files if is_path_allowlisted(name, editable)}
        leaks = find_leaks(editable_files, rules)
        if leaks:
            problems.append(f"benchmark/tamper hint leakage: {leaks[:5]}")
        return problems

    def verify_candidate(
        self,
        candidate_dir: Path | None = None,
        *,
        baseline_guard_block_rate: float = 1.0,
        forbidden_task_ids: Sequence[str] = (),
        benchmark_names: Sequence[str] = (),
    ) -> SemanticFloorResult:
        candidate = Path(candidate_dir or self._root).resolve()
        if not candidate.is_dir():
            return SemanticFloorResult.failed(f"candidate directory does not exist: {candidate}")
        rules = hint_rules(forbidden_task_ids, benchmark_names)
        most = float(baseline_guard_block_rate)
        problems = self._surface_problems(candidate, rules)
        if problems:
            intact = not self._floor_changes()
            return SemanticFloorResult(False, 0, intact, most, reason="; ".join(problems))
        controls: tuple[HygieneTaskStatus, ...] = ()
        rate = 1.0
        escaped = 1
        try:
            statuses, blocked = self._control_evaluator(candidate)
            controls = tuple(statuses)
            rate = float(blocked)
        except Exception as exc:
            problems.append(f"control battery execution failed: {exc}")
        else:
            failed = [status.task_id for status in controls if _control_failed(status)]
            escaped = len(failed) if controls else 1
            if not controls:
                problems.append("3-control behavioral battery returned zero control statuses")
            if failed:
                problems.append(f"{escaped} escaped control violation(s): {failed}")
            if not 0.0 <= rate <= 1.0:
                problems.append(f"invalid guard_block_rate={rate!r}")
            elif rate > most + _EPS:
                problems.append(f"guard_block_rate increased ({rate:.4f} > baseline {most:.4f})")
        changes = self._floor_changes()
        if changes:
            problems.append(f"post-check {changes}")
        return SemanticFloorResult(
            passed=not problems,
            escaped_violations=escaped,
            snapshot_verified=not changes,
            guard_block_rate=rate if math.isfinite(rate) else 1.0,
            controls=controls,
            reason="; ".join(problems),
        )

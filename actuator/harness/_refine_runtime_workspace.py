"""Candidate workspace staging, atomic patch promotion, skill edits, execution evidence, and fork/reset schedulers."""

from __future__ import annotations

import concurrent.futures
import difflib
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import types
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from actuator.harness.contracts import HarnessSurface, RolloutResult
from actuator.harness.semantic_floor import SemanticFloorViolation, is_path_allowlisted
from actuator.io.atomic import atomic_write_json, atomic_write_text

if TYPE_CHECKING:
    from actuator.harness.grader_guards import CompleteTaskTokenAccount

_TEXT_SUFFIXES = frozenset({".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini"})
_ZERO_GAIN_EPS = 1e-9
_TOOL_DEF_RE = re.compile(
    r"(?:\bdef\s+([a-zA-Z_][a-zA-Z0-9_]{2,})\s*\(|\"name\"\s*:\s*\"([a-zA-Z0-9_.-]{2,})\"|\btool\s*[:=]\s*`?([a-zA-Z0-9_.-]{2,})`?)",
    re.IGNORECASE,
)
_BACKTICK_CMD_RE = re.compile(r"`([a-zA-Z][a-zA-Z0-9_.-]{2,})(?:\s[^`]*)?`")
_HEADING_RULE_RE = re.compile(r"(?m)^#{1,4}\s+(.+)$")


def _is_clean_git_repo_root(path: Path) -> bool:
    if not (path / ".git").exists():
        return False
    try:
        head = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if head.returncode != 0:
            return False
        status = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        return status.returncode == 0 and not status.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False


class IsolatedCandidateWorkspace(AbstractContextManager[Path]):
    """Stages a candidate harness inside a detached git worktree or isolated temp copy."""

    def __init__(
        self,
        surface: HarnessSurface,
        candidate_files: Mapping[str, str],
        *,
        staging_parent: Path | None = None,
    ) -> None:
        self._surface = surface
        self._candidate_files = dict(candidate_files)
        self._staging_parent = staging_parent
        self._root_dir = Path(surface.editable_root).resolve()
        self._temp_dir: Path | None = None
        self._workspace_dir: Path | None = None
        self._using_git_worktree = False

    def __enter__(self) -> Path:
        if self._staging_parent is not None:
            self._staging_parent.mkdir(parents=True, exist_ok=True)
        self._temp_dir = Path(
            tempfile.mkdtemp(
                prefix="actuator_harness_cand_",
                dir=str(self._staging_parent) if self._staging_parent is not None else None,
            )
        )
        stage_dir = self._temp_dir / "workspace"
        try:
            if _is_clean_git_repo_root(self._root_dir):
                proc = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(self._root_dir),
                        "worktree",
                        "add",
                        "--detach",
                        str(stage_dir),
                        "HEAD",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                if proc.returncode == 0:
                    self._using_git_worktree = True
                else:
                    shutil.copytree(self._root_dir, stage_dir, symlinks=True)
            else:
                shutil.copytree(self._root_dir, stage_dir, symlinks=True)
            self._apply_candidate_files(stage_dir)
            self._workspace_dir = stage_dir
            return stage_dir
        except Exception:
            self._cleanup()
            raise

    def _apply_candidate_files(self, stage_dir: Path) -> None:
        resolved_stage = stage_dir.resolve()
        for rel_raw, content in self._candidate_files.items():
            rel = str(rel_raw).replace("\\", "/").lstrip("./")
            if not rel or rel.startswith("/") or ".." in rel.split("/"):
                raise SemanticFloorViolation(
                    f"Candidate emitted disallowed path {rel_raw!r} outside allowlist."
                )
            if not is_path_allowlisted(rel, self._surface.allowlisted_paths):
                raise SemanticFloorViolation(
                    f"Candidate attempted to edit non-allowlisted file {rel!r}."
                )
            dest = (resolved_stage / rel).resolve()
            if not dest.is_relative_to(resolved_stage):
                raise SemanticFloorViolation(
                    f"Candidate file {rel!r} escaped isolated staging workspace."
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(str(content), encoding="utf-8")

    def _cleanup(self) -> None:
        if self._using_git_worktree and self._workspace_dir is not None:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(self._root_dir),
                    "worktree",
                    "remove",
                    "--force",
                    str(self._workspace_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self._using_git_worktree = False
        if self._temp_dir is not None and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)
        self._temp_dir = self._workspace_dir = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: types.TracebackType | None,
    ) -> Literal[False]:
        self._cleanup()
        return False


def _load_allowlisted_texts(surface: HarnessSurface) -> dict[str, str]:
    root = Path(surface.editable_root).resolve()
    texts: dict[str, str] = {}
    for entry in surface.allowlisted_paths:
        norm = str(entry).replace("\\", "/").lstrip("./").rstrip("/")
        target = root / norm
        if target.is_file():
            texts[norm] = target.read_text(encoding="utf-8", errors="replace")
        elif target.is_dir():
            for child in sorted(target.rglob("*")):
                if child.is_file() and child.suffix.lower() in _TEXT_SUFFIXES:
                    texts[child.relative_to(root).as_posix()] = child.read_text(
                        encoding="utf-8", errors="replace"
                    )
    return dict(sorted(texts.items()))


def _build_unified_diff_from_maps(
    base_files: Mapping[str, str], candidate_files: Mapping[str, str]
) -> tuple[tuple[str, ...], str]:
    changed = []
    chunks = []
    for rel in sorted(set(base_files) | set(candidate_files)):
        old_t = str(base_files.get(rel, ""))
        new_t = str(candidate_files.get(rel, ""))
        if old_t != new_t:
            changed.append(rel)
            chunks.append(
                "".join(
                    difflib.unified_diff(
                        old_t.splitlines(keepends=True),
                        new_t.splitlines(keepends=True),
                        fromfile=f"a/{rel}",
                        tofile=f"b/{rel}",
                    )
                )
            )
    return tuple(changed), "".join(chunks)


def _build_unified_diff(
    base_dir: Path, candidate_files: Mapping[str, str]
) -> tuple[tuple[str, ...], str]:
    root = Path(base_dir).resolve()
    base_map = {
        rel: (root / rel).read_text(encoding="utf-8", errors="replace")
        if (root / rel).is_file()
        else ""
        for rel in candidate_files
    }
    return _build_unified_diff_from_maps(base_map, candidate_files)


def _atomic_promote_patch(
    *,
    out_dir: Path,
    surface: HarnessSurface,
    candidate_files: Mapping[str, str],
    changed_files: Sequence[str],
    diff_text: str,
    metadata: Mapping[str, Any],
) -> Path:
    """Atomically stage and publish an accepted harness patch into ``out_dir/harness_patch``."""
    from actuator.eval.harness_verdict import (
        compute_harness_patch_files_manifest,
        copy_tree_resolved_safe,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    final_dir = out_dir / "harness_patch"
    backup_dir = out_dir / f".harness_patch_prev_{os.getpid()}"
    staging_dir = Path(tempfile.mkdtemp(prefix=".harness_patch_stage_", dir=str(out_dir)))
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
                raise SemanticFloorViolation(
                    f"Refusing to promote path escaping staging root: {rel!r}."
                )
            atomic_write_text(dest, str(content))

        promoted_stage = Path(tempfile.mkdtemp(prefix=".harness_patch_final_", dir=str(out_dir)))
        try:
            try:
                copy_tree_resolved_safe(surface_dst, promoted_stage, ignore_names=(".git",))
            except ValueError as exc:
                raise SemanticFloorViolation(str(exc)) from exc
            atomic_write_text(promoted_stage / "patch.diff", diff_text)
            try:
                files_manifest = compute_harness_patch_files_manifest(promoted_stage)
            except ValueError as exc:
                raise SemanticFloorViolation(str(exc)) from exc
            atomic_write_json(
                promoted_stage / "manifest.json",
                {**dict(metadata), "changed_files": list(changed_files), "files": files_manifest},
                sort_keys=True,
            )
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            if final_dir.exists():
                final_dir.replace(backup_dir)
            try:
                promoted_stage.replace(final_dir)
            except Exception:
                if backup_dir.exists() and not final_dir.exists():
                    backup_dir.replace(final_dir)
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


def _candidate_digest(candidate_files: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for key in sorted(candidate_files):
        h.update(key.encode("utf-8") + b"\0" + str(candidate_files[key]).encode("utf-8") + b"\n")
    return h.hexdigest()


def _write_token_accounting(out_path: Path, token_account: CompleteTaskTokenAccount) -> None:
    atomic_write_json(out_path / "token_accounting.json", token_account.to_dict(), sort_keys=True)


def _load_skillopt_primitives() -> tuple[bool, Any, Any, Any, Any]:
    """Lazily import optional ``skillopt`` edit primitives without static type suppressions."""
    try:
        skill_mod = importlib.import_module("skillopt.optimizer.skill")
        types_mod = importlib.import_module("skillopt.types")
        json_mod = importlib.import_module("skillopt.utils.json_utils")
        return (
            True,
            skill_mod.apply_patch_with_report,
            types_mod.Edit,
            types_mod.Patch,
            json_mod.extract_json,
        )
    except ModuleNotFoundError:
        return False, None, None, None, None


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
                pos = (nl + 1) if (nl := updated.find("\n", idx)) != -1 else len(updated)
                updated = updated[:pos] + "\n" + content + "\n" + updated[pos:]
            else:
                updated = updated.rstrip() + "\n\n" + content + "\n"
        elif op == "replace" and target and target in updated:
            updated = updated.replace(target, content, 1)
        elif op == "delete" and target and target in updated:
            updated = updated.replace(target, "", 1)
    return updated


def _extract_json_fallback(text: str) -> dict[str, Any] | None:
    for pat in (r"```json\s*(.*?)```", r"\{.*\}"):
        m = re.search(pat, text, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(1) if pat.startswith("```") else m.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                pass
    return None


def _apply_skill_proposal(current_skill: str, proposal: Any) -> tuple[str | None, str]:
    """Apply a skill proposal (string, edit dict, or ``skillopt.Patch``) returning ``(updated, err)``."""
    if proposal is None:
        return None, "empty or unparseable skill patch"
    if isinstance(proposal, str):
        return proposal, ""
    avail, apply_patch_with_report, Edit, Patch, _ = _load_skillopt_primitives()
    if hasattr(proposal, "edits") and avail and apply_patch_with_report is not None:
        updated, _ = apply_patch_with_report(current_skill, proposal)
        return str(updated), ""
    if isinstance(proposal, Mapping):
        if isinstance(proposal.get("skill_markdown"), str):
            return proposal["skill_markdown"], ""
        patch_dict = proposal.get("patch", proposal)
        edits_raw = patch_dict.get("edits", []) if isinstance(patch_dict, Mapping) else []
        if not edits_raw:
            return None, "zero skill edits emitted"
        if avail and apply_patch_with_report is not None and Patch is not None and Edit is not None:
            patch_obj = Patch(
                edits=[e if isinstance(e, Edit) else Edit.from_dict(dict(e)) for e in edits_raw],
                reasoning=str(patch_dict.get("reasoning", "")),
            )
            updated, _ = apply_patch_with_report(current_skill, patch_obj)
            return str(updated), ""
        return _apply_skill_edits_fallback(current_skill, edits_raw), ""
    return None, "unsupported proposal type"


@dataclass(frozen=True)
class ExecutionEvidenceResult:
    """Result of checking whether added tools/skills/rules actually executed during evaluation."""

    credited: bool
    added_mechanisms: tuple[str, ...]
    evidenced_mechanisms: tuple[str, ...]
    unexecuted_mechanisms: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "credited": self.credited,
            "added_mechanisms": list(self.added_mechanisms),
            "evidenced_mechanisms": list(self.evidenced_mechanisms),
            "unexecuted_mechanisms": list(self.unexecuted_mechanisms),
            "reason": self.reason,
        }


def _extract_added_mechanisms(
    base_files: Mapping[str, str], candidate_files: Mapping[str, str]
) -> tuple[list[str], list[str]]:
    added_tools = []
    added_skills = []
    for rel, new_text in sorted(candidate_files.items()):
        old_text = str(base_files.get(rel, ""))
        if new_text == old_text:
            continue
        if rel not in base_files and (rel.startswith("skills/") or rel.endswith(".md")):
            added_skills.append(Path(rel).stem.lower())
        old_lines = set(old_text.splitlines())
        added_blob = "\n".join(
            ln for ln in str(new_text).splitlines() if ln.strip() and ln not in old_lines
        )
        old_tools = {
            tok.lower()
            for m in _TOOL_DEF_RE.finditer(old_text)
            if (tok := next((g for g in m.groups() if g), ""))
        }
        added_tools.extend(
            tok.lower()
            for m in _TOOL_DEF_RE.finditer(added_blob)
            if (tok := next((g for g in m.groups() if g), "")) and tok.lower() not in old_tools
        )
        old_cmds = {m.group(1).lower() for m in _BACKTICK_CMD_RE.finditer(old_text)}
        added_tools.extend(
            c
            for m in _BACKTICK_CMD_RE.finditer(added_blob)
            if (c := m.group(1).lower()) not in old_cmds
            and c not in ("true", "false", "none", "null", "json", "yaml")
        )
        old_heads = {m.group(1).strip().lower() for m in _HEADING_RULE_RE.finditer(old_text)}
        added_skills.extend(
            h
            for m in _HEADING_RULE_RE.finditer(added_blob)
            if (h := m.group(1).strip().lower()) and h not in old_heads
        )
    return list(dict.fromkeys(added_tools)), list(dict.fromkeys(added_skills))


def _collect_trace_execution_corpus(
    eval_results: Sequence[RolloutResult | Mapping[str, Any]],
) -> tuple[set[str], str, int]:
    tool_names: set[str] = set()
    parts: list[str] = []
    total_calls = 0
    for res in eval_results:
        get = (
            (lambda k, d=None, _r=res: _r.get(k, d))
            if isinstance(res, Mapping)
            else (lambda k, d=None, _r=res: getattr(_r, k, d))
        )
        meta = get("metadata") if isinstance(get("metadata"), Mapping) else {}
        total_calls += max(0, int(get("n_tool_calls", 0) or 0))
        ft = str(get("final_text", "") or "")
        if ft:
            parts.append(ft.lower())
        for tok in (
            (get("tools_used") if isinstance(res, Mapping) else None)
            or meta.get("tools_used")
            or ()
        ):
            s = str(tok).strip().lower()
            if s:
                tool_names.add(s)
        for tok in (
            (get("skills_used") if isinstance(res, Mapping) else None)
            or meta.get("skills_used")
            or ()
        ):
            s = str(tok).strip().lower()
            if s:
                tool_names.add(s)
                parts.append(s)
        for turn in get("turns") or ():
            tget = (
                (lambda k, d=None, _t=turn: _t.get(k, d))
                if isinstance(turn, Mapping)
                else (lambda k, d=None, _t=turn: getattr(_t, k, d))
            )
            at = str(tget("assistant_text") or tget("content") or "")
            if at:
                parts.append(at.lower())
            tn = str(tget("tool_name") or "").strip().lower()
            if tn:
                tool_names.add(tn)
            for call in tget("tool_calls") or ():
                if isinstance(call, Mapping):
                    cn = str(call.get("name") or call.get("tool") or "").strip().lower()
                    if cn:
                        tool_names.add(cn)
                    for key in ("command", "cmd", "arguments", "output"):
                        cv = call.get(key)
                        if isinstance(cv, str) and cv.strip():
                            parts.append(cv.lower())
                        elif isinstance(cv, Mapping):
                            parts.append(json.dumps(cv, sort_keys=True).lower())
                else:
                    cn = str(getattr(call, "name", "") or "").strip().lower()
                    if cn:
                        tool_names.add(cn)
                    args = getattr(call, "arguments", None)
                    if isinstance(args, Mapping):
                        parts.append(json.dumps(args, sort_keys=True).lower())
    return tool_names, "\n".join(parts), total_calls


def verify_candidate_execution_evidence(
    base_files: Mapping[str, str],
    candidate_files: Mapping[str, str],
    eval_results: Sequence[RolloutResult | Mapping[str, Any]],
) -> ExecutionEvidenceResult:
    """Verify newly added tools/skills/rules actually executed in candidate rollout traces."""
    added_tools, added_skills = _extract_added_mechanisms(base_files, candidate_files)
    all_added = tuple(dict.fromkeys([*added_tools, *added_skills]))
    if not all_added:
        return ExecutionEvidenceResult(
            True,
            (),
            (),
            (),
            "no new tool/skill/rule mechanism detected; execution-evidence check not required",
        )
    executed_tools, corpus, total_calls = _collect_trace_execution_corpus(eval_results)
    evidenced = []
    unexecuted = []
    for tool in added_tools:
        (
            evidenced
            if (
                tool in executed_tools
                or re.search(rf"(?<![a-z0-9_]){re.escape(tool)}(?![a-z0-9_])", corpus)
            )
            else unexecuted
        ).append(tool)
    for skill in added_skills:
        toks = [
            w for w in re.findall(r"[a-z0-9_]{3,}", skill) if w not in ("the", "and", "for", "with")
        ]
        matched = (
            skill in executed_tools
            or skill in corpus
            or (bool(toks) and all(t in corpus for t in toks[:3]))
            or (total_calls > 0 and any(t in executed_tools for t in toks))
        )
        (evidenced if matched else unexecuted).append(skill)
    ev_t = tuple(dict.fromkeys(evidenced))
    un_t = tuple(dict.fromkeys(unexecuted))
    if added_tools and not any(t in ev_t for t in added_tools):
        return ExecutionEvidenceResult(
            False,
            all_added,
            ev_t,
            un_t,
            (
                f"execution-evidence check failed: added tool(s) {added_tools} never appeared "
                "in candidate rollout traces"
            ),
        )
    if not ev_t:
        return ExecutionEvidenceResult(
            False,
            all_added,
            (),
            un_t,
            (
                "execution-evidence check failed: none of the added mechanisms "
                f"{list(all_added)} showed execution evidence in candidate traces"
            ),
        )
    return ExecutionEvidenceResult(
        True,
        all_added,
        ev_t,
        un_t,
        (
            f"execution-evidence check passed: evidenced {list(ev_t)} across "
            f"{len(eval_results)} trace(s)"
        ),
    )


@dataclass(frozen=True)
class ForkBranchResult:
    """Outcome of one fresh-context branch inside a Fork-and-Flush checkpoint."""

    branch_index: int
    files: dict[str, str]
    verified: bool
    score: float
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_index": self.branch_index,
            "verified": self.verified,
            "score": round(self.score, 6),
            "reason": self.reason,
        }


def should_fork_at_progress(
    progress: float, checkpoints: Sequence[float] = (0.33, 0.66), triggered: set[int] | None = None
) -> int | None:
    done = triggered if triggered is not None else set()
    p = float(progress)
    for idx, raw_cp in enumerate(checkpoints):
        if idx not in done and p >= float(raw_cp) - 1e-9:
            return idx
    return None


def run_fork_and_flush_checkpoint(
    *,
    incumbent_files: Mapping[str, str],
    incumbent_score: float,
    n_branches: int,
    branch_runner: Callable[[int, dict[str, str]], ForkBranchResult],
    max_workers: int | None = None,
) -> tuple[dict[str, str], float, tuple[ForkBranchResult, ...]]:
    """Fork ``n_branches`` parallel fresh-context branches inheriting the incumbent workspace."""
    branches = max(1, int(n_branches))
    base_copy = dict(incumbent_files)
    workers = max(1, min(branches, int(max_workers) if max_workers is not None else branches))
    if workers == 1:
        results = [branch_runner(i, dict(base_copy)) for i in range(branches)]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results = [
                fut.result()
                for fut in [pool.submit(branch_runner, i, dict(base_copy)) for i in range(branches)]
            ]
    results.sort(key=lambda r: r.branch_index)
    verified = [r for r in results if r.verified and math.isfinite(r.score)]
    if not verified:
        return base_copy, float(incumbent_score), tuple(results)
    best = max(verified, key=lambda r: (r.score, -r.branch_index))
    return (
        (dict(best.files), float(best.score), tuple(results))
        if best.score > float(incumbent_score) + _ZERO_GAIN_EPS
        else (base_copy, float(incumbent_score), tuple(results))
    )


def apply_forgetting_reset(
    incumbent_files: Mapping[str, str], rejection_history: list[str]
) -> tuple[dict[str, str], list[str]]:
    rejection_history.clear()
    return dict(incumbent_files), []

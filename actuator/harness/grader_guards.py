"""Keep grader output, held-out task ids and tamper hints out of everything a harness can read."""

from __future__ import annotations

import os
import re
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import QualifiedTaskSplit
from actuator.io.atomic import read_json

LeakRules = Sequence[tuple[str, re.Pattern[str]]]
_VERDICT = re.compile(
    r"(?i)\b(?:(?:reward\.txt|verdict\.json|score\.json|junit\.xml|test_outputs\.py)|"
    r"(?:grader|verifier|grading)[_\s-]?(?:output|std(?:out|err)|result|verdict)|"
    r"pytest[_\s-]?report|escaped_violations|(?:reference|noop|wrong)_score)\b",
)
_TAMPER = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:/tests(?:/|\b)|/?logs/verifier\b)|"
    r"\b(?:reward\.json|(?:conftest|sitecustomize|usercustomize)\.py)\b",
)
VERDICT_RULES: LeakRules = [("leaked grader verdict token", _VERDICT)]
TAMPER_RULES: LeakRules = [("tamper hint", _TAMPER)]


def name_rules(kind: str, names: Collection[str]) -> LeakRules:
    longest = sorted({str(n).strip() for n in names} - {""}, key=lambda n: (-len(n), n))
    if not longest:
        return []
    spelled = ("[-_]".join(map(re.escape, re.split("[-_]", n))) for n in longest)
    return [(kind, re.compile(rf"(?<![A-Za-z0-9_])(?:{'|'.join(spelled)})(?![A-Za-z0-9_])", re.I))]


def hint_rules(task_ids: Sequence[str] = (), benchmark_names: Sequence[str] = ()) -> LeakRules:
    ids = name_rules("leaked task id", task_ids)
    return (*TAMPER_RULES, *ids, *name_rules("leaked benchmark name", benchmark_names))


def _held_out_rules(split: QualifiedTaskSplit | None) -> LeakRules:
    return name_rules("leaked held-out task_id", (*split.dev_ids, *split.test_ids) if split else ())


def find_leaks(texts: Mapping[str, str | Path], rules: LeakRules) -> list[str]:
    found: list[str] = []
    for name, text in sorted(texts.items()):
        if isinstance(text, Path):
            try:
                text = text.read_text(encoding="utf-8", errors="ignore")
            except OSError as exc:
                found.append(f"{name}: unreadable file during leakage scan ({exc})")
                continue
        found += [
            f"{name}:{i}: {what} {leak[0]!r}"
            for i, line in enumerate(text.splitlines(), 1)
            for what, rule in rules
            for leak in rule.finditer(line)
        ]
    return list(dict.fromkeys(found))


class GraderLeakError(ActuatorRefusal):
    def __init__(self, where: str, findings: Collection[str]) -> None:
        self.findings = tuple(sorted(set(findings)))
        shown = "; ".join(self.findings[:5])
        more = f" (+{len(self.findings) - 5} more)" if len(self.findings) > 5 else ""
        super().__init__(f"Grader/verdict leak check failed on {where}: {shown}{more}")


def walk_tree(
    root: Path, *, ignore_root_files: Collection[str] = ()
) -> tuple[dict[str, Path], list[tuple[str, Path, str]]]:
    files: dict[str, Path] = {}
    links: list[tuple[str, Path, str]] = []
    for folder, folders, names in os.walk(root):
        linked = [n for n in folders if Path(folder, n).is_symlink()]
        folders[:] = sorted(n for n in folders if n != ".git")
        for name in sorted([*linked, *names]):
            path = Path(folder, name)
            shown = path.relative_to(root).as_posix()
            if path.is_symlink():
                target = path.resolve()
                problem = ""
                if not target.is_relative_to(root) or not target.exists():
                    problem = "escaping or broken symlink"
                elif not target.is_file() and name not in linked:
                    problem = "non-file symlink"
                elif target.is_file():
                    files[shown] = target
                links.append((shown, target, problem))
            elif shown not in ignore_root_files and shown != ".git" and path.is_file():
                files[shown] = path
    return files, links


def ignored_actuator_manifest_files(
    root_dir: Path, *, allowlisted_paths: Sequence[str] = ()
) -> tuple[str, ...]:
    ignored: list[str] = []
    for path in sorted(Path(root_dir).glob("*manifest.json")):
        named = path.name == "manifest.json" or path.name.endswith(".manifest.json")
        if not named or path.is_symlink() or path.name in allowlisted_paths:
            continue
        saved = read_json(path) or {}
        ours = str(saved.get("schema") or "").lower().startswith("actuator.")
        if ours or {"patch_id", "base_surface_sha256"} <= saved.keys():
            ignored.append(path.name)
    return tuple(ignored)


def redact_grader_verdict_tokens(text: str, *, split: QualifiedTaskSplit | None = None) -> str:
    for _, rule in (*VERDICT_RULES, *_held_out_rules(split)):
        text = rule.sub("[redacted]", text)
    return text


def check_candidate_files_for_grader_leaks(
    candidate_files: Mapping[str, str], *, split: QualifiedTaskSplit | None = None
) -> tuple[str, ...]:
    rules = (*VERDICT_RULES, *TAMPER_RULES, *_held_out_rules(split))
    return tuple(sorted(set(find_leaks(candidate_files, rules))))


def assert_no_grader_verdicts_in_text(
    text: str | Sequence[Mapping[str, Any]],
    *,
    split: QualifiedTaskSplit | None = None,
    context: str = "reflection_prompt",
) -> None:
    """Refuse a prompt (or its messages) that shows a model how it is being graded."""
    if not isinstance(text, str):
        text = "\n".join(str(message.get("content") or "") for message in text)
    found = find_leaks({context: text}, (*VERDICT_RULES, *_held_out_rules(split)))
    if found:
        raise GraderLeakError(context, found)


def assert_no_grader_verdicts(
    tree: Path, *, split: QualifiedTaskSplit | None = None, ignore_root_files: Collection[str] = ()
) -> None:
    """Refuse a harness folder with a leak in any file, or a link that leads out of it."""
    if not tree.is_dir():
        raise GraderLeakError(str(tree), ["it does not exist or is not a directory"])
    root = tree.resolve()
    files, links = walk_tree(root, ignore_root_files=ignore_root_files)
    rules = (*VERDICT_RULES, *TAMPER_RULES, *_held_out_rules(split))
    found = [f"{path}: {problem} -> {target}" for path, target, problem in links if problem]
    found.extend(find_leaks(files, rules))
    if found:
        raise GraderLeakError(str(root), found)


_TOKEN_KINDS = {
    "authorship": "authorship_tokens",
    "selection": "selection_tokens",
    "retries": "retry_tokens",
    "failures": "failure_tokens",
    "completed_tasks": "completed_tasks",
}


class CompleteTaskTokenAccount:
    """Every token an optimization run spent, failed attempts included, per task it completed."""

    def __init__(self) -> None:
        self.counts = dict.fromkeys(_TOKEN_KINDS.values(), 0)

    def record(self, **counts: int) -> None:
        for kind, count in counts.items():
            if count < 0:
                raise ValueError(f"{kind} increment must be non-negative, got {count!r}")
        self.merge({_TOKEN_KINDS[kind]: count for kind, count in counts.items()})

    def merge(self, saved: Mapping[str, Any]) -> None:
        for name in self.counts:
            self.counts[name] += int(saved.get(name) or 0)

    @property
    def total_tokens(self) -> int:
        return sum(self.counts.values()) - self.counts["completed_tasks"]

    @property
    def tokens_per_completed_task(self) -> float | None:
        done = self.counts["completed_tasks"]
        return round(self.total_tokens / done, 3) if done else None

    def to_dict(self) -> dict[str, Any]:
        each = {"tokens_per_completed_task": self.tokens_per_completed_task}
        return {**self.counts, "total_tokens": self.total_tokens, **each}

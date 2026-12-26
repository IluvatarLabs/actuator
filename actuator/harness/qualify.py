"""Split a task set by family into train, dev and test, and find which tasks a model can learn from.

The split comes first. Only train and dev tasks are then run; the test tasks are never run, scored
or filtered, so an evaluation on them stays honest.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.harness import contracts
from actuator.harness._refine_runtime import (
    first_error_line,
    format_rollout_causes,
    infra_cause,
    is_scored_rollout,
)
from actuator.io.atomic import atomic_write_json, read_json
from actuator.proxy.dialects import as_map, json_object

MIN_SPLIT_FAMILIES = 3
_TARGET_MDE = 0.10
_SPLITS = ("train", "dev", "test")
_FOLDER_NAMES = "directory_prefix"
_METADATA_FIELDS = ("family", "task_family", "category", "domain", "repo", "suite")
_FAMILY_FIELDS = (*(f"metadata.{name}" for name in _METADATA_FIELDS), "family", "category")
# Set by a task's author to say which tasks are related, so never overruled by a finer grouping
# that would put related tasks in both train and test. The other fields are often the same for
# every task, and are skipped when they cannot split the set.
_AUTHOR_FIELDS = ("metadata.family", "metadata.task_family", "family")
_ID_SUFFIX = re.compile(r"(?:[-_.]?(?:v?\d+|task\d*|case\d*|issue[-_]?\d*|[0-9a-f]{6,}))+$")
_LAST_PART = re.compile(r"[-_][^-_]+$")


def infer_task_families(task_dirs: Sequence[Path]) -> tuple[dict[str, str], str]:
    """Each task's family, and the one field of their task.toml (or folder names) that gave it."""
    configs = {Path(p).name: contracts.read_task_toml(p) for p in task_dirs}
    by_folder: dict[str, str] = {}
    for name in configs:
        low = name.strip().lower()
        for pat in (_ID_SUFFIX, _LAST_PART):
            shared = pat.sub("", low).rstrip("-_.")
            if shared and shared != low:
                low = shared
                break
        by_folder[name] = low
    for field in _FAMILY_FIELDS:
        sec, _, key = field.rpartition(".")
        given: dict[str, str] = {}
        for n, c in configs.items():
            v = as_map(c.get(sec) if sec else c).get(key)
            given[n] = v.strip().lower() if isinstance(v, str) else ""
        if not any(given.values()):
            continue
        families = {n: fam or by_folder[n] for n, fam in given.items()}
        if field in _AUTHOR_FIELDS or len(set(families.values())) >= MIN_SPLIT_FAMILIES:
            return families, field
    return by_folder, _FOLDER_NAMES


def describe_family_key(key: str) -> str:
    if key == _FOLDER_NAMES:
        return "the shared start of their folder names"
    section, _, field = key.rpartition(".")
    named = f"[{section}] {field}" if section else key
    return f"the {named} field of their task.toml"


def _split_by_family(
    families: Mapping[str, str], *, seed: int, shares: tuple[float, float]
) -> dict[str, tuple[str, ...]]:
    """Put whole families into train, dev and test, close to ``shares`` and never empty."""
    if min(shares) <= 0 or sum(shares) >= 1:
        raise ValueError(
            f"invalid split fractions train_frac={shares[0]}, dev_frac={shares[1]}; "
            "each must be > 0 and train_frac + dev_frac must be < 1.0"
        )
    members = defaultdict(list)
    for task in sorted(families):
        members[families[task]].append(task)
    if not members:
        return dict.fromkeys(_SPLITS, ())
    if len(members) < MIN_SPLIT_FAMILIES:
        raise ActuatorRefusal(
            f"These {len(families)} tasks form only {len(members)} task "
            f"famil{'y' if len(members) == 1 else 'ies'}, so they cannot be split into separate "
            "train, dev, and untouched test sets without the same family landing in two of "
            f"them. At least {MIN_SPLIT_FAMILIES} families are needed. Use a task set with more "
            "varied tasks, or label each task's family in task.toml ([metadata] family = ...).",
            code="too_few_task_families",
            facts={"n_tasks": len(families), "n_families": len(members)},
        )

    def shuffled(family: str) -> tuple[str, str]:
        return hashlib.sha256(f"{seed}:{family}".encode()).hexdigest(), family

    # Computed in this order because rounding decides ties, and a seed must keep giving its split.
    wanted = [len(families) * share for share in (*shares, 1.0 - shares[0] - shares[1])]
    room = dict(zip(_SPLITS, wanted, strict=True))
    split = {name: [] for name in _SPLITS}
    for left, family in zip(range(len(members), 0, -1), sorted(members, key=shuffled), strict=True):
        tasks = members[family]
        empty = [name for name in _SPLITS if not split[name]]
        open_to = empty if left == len(empty) else _SPLITS
        fullness = {name: (len(split[name]) + len(tasks)) / room[name] for name in open_to}
        split[min(fullness, key=fullness.__getitem__)] += tasks
    return {name: tuple(sorted(tasks)) for name, tasks in split.items()}


def compute_split_digest(task_ids: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(task_ids), separators=(",", ":")).encode()).hexdigest()


def _difficulty(
    passed: int, ran: int, group: int, min_mixed_prob: float
) -> Literal["mixed", "all_fail", "all_pass"]:
    if 0 < passed < ran:
        return "mixed"
    if ran < group:
        same = math.prod((passed + 0.5 + n) / (ran + 1 + n) for n in range(group))
        other = math.prod((ran - passed + 0.5 + n) / (ran + 1 + n) for n in range(group))
        if 1 - same - other >= min_mixed_prob:
            return "mixed"
    return "all_pass" if passed else "all_fail"


def estimate_mde(
    task_pass_rates: Sequence[float], *, n_test: int, k_attempts: int = 3
) -> contracts.MDEEstimate:
    """The smallest change in pass rate a test of this size can show at 95% confidence."""
    tries = max(1, k_attempts)
    if n_test <= 0:
        note = "No untouched test tasks available; evaluation cannot be powered."
        return contracts.MDEEstimate(0, tries, 0.5, 1.0, max(3, tries), False, note)
    between = statistics.stdev(task_pass_rates) if len(task_pass_rates) > 1 else 0.0
    # Tasks that all pass or all fail say nothing about luck within a task: assume the most.
    luck = sum(rate * (1 - rate) for rate in task_pass_rates) / max(1, len(task_pass_rates)) or 0.25
    spread = max(between, math.sqrt(luck / tries))
    mde = 1.96 * spread / math.sqrt(n_test)
    wanted = f"{_TARGET_MDE * 100:.0f} pts"
    if mde <= _TARGET_MDE:
        advised = max(3, tries)
        note = (
            f"Powered to detect >= {mde * 100:.1f} pts at 95% confidence "
            f"(N_test={n_test}, k={tries}, target<={wanted})."
        )
    else:
        advised = min(16, max(tries + 2, math.ceil(1.96**2 * luck / (n_test * _TARGET_MDE**2))))
        advice = f"; increase evaluation attempts to k>={advised}."
        if spread == between and 1.96 * between / math.sqrt(n_test) > _TARGET_MDE:
            advice = (
                f" due to small N_test={n_test} and between-task variance; increase N_test and "
                f"use k>={advised}."
            )
        note = f"Underpowered (MDE={mde * 100:.1f} pts > {wanted}){advice}"
    return contracts.MDEEstimate(n_test, tries, spread, mde, advised, mde <= _TARGET_MDE, note)


def _trace_error(saved: Any) -> str:
    body = as_map(saved).get("body")
    payload = as_map(json_object(body) if isinstance(body, str) else body)
    excs = payload.get("harbor_exceptions")
    return first_error_line(
        payload.get("error") or (excs[0] if isinstance(excs, list) and excs else "")
    )


def extract_trace_dir_causes(traces_dir: Path, task_ids: Sequence[str] = ()) -> tuple[str, ...]:
    if not traces_dir.is_dir():
        return ()
    wanted = set(task_ids)
    counts: Counter[str] = Counter()
    for path in sorted(traces_dir.glob("*.json")):
        saved = as_map(read_json(path))
        tid = str(as_map(saved.get("metadata")).get("task_id") or "")
        if wanted and tid and tid not in wanted:
            continue
        cause = _trace_error(saved)
        if cause:
            counts[cause] += 1
    return format_rollout_causes(counts, limit=5)


def _tally_rollouts(
    tried: Sequence[str],
    played: Sequence[Any],
    families: Mapping[str, str],
    group_size: int,
    min_mixed_prob: float,
) -> tuple[dict[str, list[str]], list[float], dict[str, list[int]], tuple[str, ...]]:
    scored = defaultdict(list)
    causes = Counter()
    for r in played:
        if is_scored_rollout(r):
            scored[r.task_id].append(r)
        else:
            p = None if getattr(r, "infra_error", None) else getattr(r, "atif_path", None)
            raw = _trace_error(read_json(Path(p))) if p and Path(p).is_file() else ""
            causes[raw or infra_cause(r)] += 1
    found = defaultdict(list)
    rates = []
    calls = defaultdict(list)
    for task in sorted(tried):
        results = scored[task]
        if not results:
            found["unscored"].append(task)
            continue
        passed = [r.n_tool_calls for r in results if r.correctness >= 1 - 1e-6]
        rates.append(len(passed) / len(results))
        calls[families[task]] += passed
        found[_difficulty(len(passed), len(results), max(2, group_size), min_mixed_prob)].append(
            task
        )
    return found, rates, calls, format_rollout_causes(causes, limit=5) if found["unscored"] else ()


def qualify_tasks(
    task_dirs: Sequence[Path],
    *,
    harness: contracts.HarnessTarget,
    base_model: str,
    rollout_runner: Any,
    llm_url: str,
    k_rollouts: int = 8,
    group_size: int = 8,
    eval_k_attempts: int = 3,
    seed: int = 42,
    train_frac: float = 0.60,
    dev_frac: float = 0.20,
    min_mixed_prob: float = 0.25,
    keep_all_fail: bool = False,
    out_dir: Path | None = None,
) -> contracts.QualifiedTaskSplit:
    """Split tasks by family and keep train/dev tasks the model can learn from."""
    sizes = {"k_rollouts": k_rollouts, "group_size": group_size, "eval_k_attempts": eval_k_attempts}
    for name, val in sizes.items():
        if val < 1:
            raise ValueError(f"{name} must be >= 1, got {val}")
    folders = {Path(p).name: Path(p) for p in task_dirs}
    if len(folders) != len(task_dirs):
        dup = next(n for n, c in Counter(Path(p).name for p in task_dirs).items() if c > 1)
        raise ValueError(f"duplicate task directory name {dup!r}")
    families, family_key = infer_task_families(list(folders.values()))
    split = _split_by_family(families, seed=seed, shares=(train_frac, dev_frac))
    tried = (*split["train"], *split["dev"])
    served = {"harness": harness, "llm_url": llm_url, "model_name": base_model}
    todo = {t: folders[t] for t in tried}
    played = contracts.play(
        rollout_runner, todo, "qualify", attempts=k_rollouts, seed=seed, **served
    )
    found, rates, calls, infra_causes = _tally_rollouts(
        tried, played, families, group_size, min_mixed_prob
    )
    kept = {*found["mixed"], *(found["all_fail"] if keep_all_fail else ())}
    for name in ("train", "dev"):
        split[name] = tuple(t for t in split[name] if t in kept)
    qualified = contracts.QualifiedTaskSplit(
        dataset=harness.dataset,
        harness_name=harness.name,
        base_model=base_model,
        **{f"{name}_ids": tasks for name, tasks in split.items()},
        all_fail_ids=tuple(found["all_fail"]),
        all_pass_ids=tuple(found["all_pass"]),
        family_map=dict(sorted(families.items())),
        median_passing_tool_calls={
            f: float(statistics.median(u)) for f, u in sorted(calls.items()) if u
        },
        split_digests={name: compute_split_digest(tasks) for name, tasks in split.items()},
        mde=estimate_mde(rates, n_test=len(split["test"]), k_attempts=eval_k_attempts),
        family_key=family_key,
        mixed_ids=tuple(found["mixed"]),
        infra_failed_ids=tuple(found["unscored"]),
        infra_failure_causes=infra_causes,
    )
    if out_dir is not None:
        atomic_write_json(Path(out_dir) / "qualified_tasks.json", qualified.to_dict(), mode=0o600)
    return qualified

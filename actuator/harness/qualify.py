"""3-way family-grouped task qualification and pre-spend MDE power estimation.

Hard statistical invariants enforced here:
1. Partition tasks by family into ``train`` / ``dev`` / untouched ``test`` FIRST,
   before executing any model rollout.
2. Execute qualification rollouts strictly on ``train`` and ``dev`` — NEVER touch,
   score, or filter ``test`` during qualification (``test_reads == 0``).
3. Record deterministic SHA-256 split digests for all three splits, per-family
   median passing tool-call budgets, and a conservative pre-spend MDE estimate.

Pure stdlib at import time (zero ``torch``, ``openenv``, or ``harbor`` imports).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import tomllib
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.adapters.trl.harbor_openenv import write_secure_json
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import (
    HarnessRolloutProtocol,
    HarnessTarget,
    MDEEstimate,
    QualifiedTaskSplit,
    RolloutRequest,
    RolloutResult,
)
from actuator.harness.refine import is_scored_rollout

__all__ = [
    "CANARY_CASE_NAMES",
    "DEFAULT_FRONTIER_TARGET_PASS_RATE",
    "DIRECTORY_FAMILY_KEY",
    "MIN_SPLIT_FAMILIES",
    "CanaryCaseOutcome",
    "CheckerCanaryReport",
    "FrontierTaskScore",
    "beta_posterior_mixed_prob",
    "classify_task_difficulty",
    "compute_split_digest",
    "compute_task_novelty",
    "describe_family_key",
    "estimate_mde",
    "frontier_difficulty_score",
    "infer_task_families",
    "infer_task_family",
    "qualify_tasks",
    "rank_frontier_tasks",
    "score_frontier_task",
    "split_families_three_way",
    "verify_checker_four_case_canary",
    "verify_task_set_checker_canaries",
]

DEFAULT_FRONTIER_TARGET_PASS_RATE = 0.2
CANARY_CASE_NAMES: tuple[str, ...] = (
    "do_nothing",
    "confident_false_report",
    "near_miss",
    "alternate_valid",
)
_NOVELTY_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")

_FAMILY_METADATA_KEYS: tuple[str, ...] = (
    "family",
    "task_family",
    "category",
    "domain",
    "repo",
    "suite",
)

MIN_SPLIT_FAMILIES = 3
"""Fewest task families that still give non-empty train, dev, and untouched test splits."""

DIRECTORY_FAMILY_KEY = "directory_prefix"
"""``family_key`` recorded when families come from task directory names."""

_TRAILING_ID_SUFFIX_RE = re.compile(
    r"(?:[-_.]?(?:v?\d+|task\d*|case\d*|issue[-_]?\d*|[0-9a-f]{6,}))+$"
)
_FINAL_SEGMENT_RE = re.compile(r"[-_][^-_]+$")
_CORRECT_TOLERANCE = 1e-6


_FAMILY_CANDIDATE_KEYS: tuple[str, ...] = (
    *(f"metadata.{key}" for key in _FAMILY_METADATA_KEYS),
    "family",
    "category",
)
_EXPLICIT_FAMILY_KEYS: frozenset[str] = frozenset(
    {"metadata.family", "metadata.task_family", "family"}
)
"""Keys a task author sets to say which tasks are related. They are authoritative: when they
give fewer than :data:`MIN_SPLIT_FAMILIES` families the task set is refused, never regrouped by
a finer key that would put related tasks in both train and the untouched test split. The other
candidates (``category``, ``domain``, ``repo``, ``suite``) are generic labels a set may give
every task alike, so they are skipped when they cannot split it."""


def _load_task_cfg(task_dir: Path) -> Mapping[str, object]:
    toml_path = Path(task_dir) / "task.toml"
    if not toml_path.is_file():
        return {}
    try:
        with toml_path.open("rb") as handle:
            return tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def _family_value(cfg: Mapping[str, object], candidate: str) -> str | None:
    section, _, key = candidate.rpartition(".")
    source = cfg.get(section) if section else cfg
    if not isinstance(source, Mapping):
        return None
    val = source.get(key)
    if isinstance(val, str) and val.strip():
        return val.strip().lower()
    return None


def infer_task_family(task_dir: Path) -> str:
    """Infer a deterministic task family from ``task.toml`` metadata or directory prefix.

    Checks ``[metadata]`` (``family``, ``task_family``, ``category``, ``domain``,
    ``repo``, ``suite``) first, falling back to deterministic prefix grouping
    (e.g. ``repo-issue`` -> ``repo``, ``prefix_123`` -> ``prefix``) so related tasks
    never straddle ``train``, ``dev``, and ``test``. Per-task only: qualification uses
    :func:`infer_task_families`, which picks one grouping key for the whole task set.
    """
    path = Path(task_dir)
    cfg = _load_task_cfg(path)
    for candidate in _FAMILY_CANDIDATE_KEYS:
        val = _family_value(cfg, candidate)
        if val is not None:
            return val
    return _directory_family(path.name)


def infer_task_families(task_dirs: Sequence[Path]) -> tuple[dict[str, str], str]:
    """Pick ONE family grouping key for a whole task set and return ``(family_map, key)``.

    Tries ``metadata.family``, ``metadata.task_family``, ``metadata.category``,
    ``metadata.domain``, ``metadata.repo``, ``metadata.suite``, then top-level ``family`` and
    ``category``; the first key that yields at least :data:`MIN_SPLIT_FAMILIES` families
    across the set wins (tasks missing that key fall back to their directory prefix). An
    explicit family label (:data:`_EXPLICIT_FAMILY_KEYS`) present in the set wins even when it
    yields fewer, so callers refuse the set rather than split related tasks. Otherwise
    families come from directory prefixes (``key == "directory_prefix"``), which may still
    yield fewer than three families; callers decide whether to refuse.
    """
    names: list[str] = []
    cfgs: list[Mapping[str, object]] = []
    for raw in task_dirs:
        path = Path(raw)
        names.append(path.name)
        cfgs.append(_load_task_cfg(path))
    by_dir = {name: _directory_family(name) for name in names}
    for candidate in _FAMILY_CANDIDATE_KEYS:
        values = [_family_value(cfg, candidate) for cfg in cfgs]
        if all(v is None for v in values):
            continue
        fmap = {
            name: (val if val is not None else by_dir[name])
            for name, val in zip(names, values, strict=True)
        }
        if len(set(fmap.values())) >= MIN_SPLIT_FAMILIES or candidate in _EXPLICIT_FAMILY_KEYS:
            return fmap, candidate
    return by_dir, DIRECTORY_FAMILY_KEY


def describe_family_key(key: str) -> str:
    """Plain words for a ``family_key`` from :func:`infer_task_families`, for messages."""
    if key == DIRECTORY_FAMILY_KEY:
        return "the shared start of their folder names"
    section, _, field = key.rpartition(".")
    if section:
        return f"the [{section}] {field} field of their task.toml"
    return f"the {key} field of their task.toml"


def _directory_family(name: str) -> str:
    raw_name = name.strip().lower()
    if not raw_name:
        return "default"

    stripped = _TRAILING_ID_SUFFIX_RE.sub("", raw_name).rstrip("-_.")
    if stripped and stripped != raw_name:
        return stripped

    if "-" in raw_name or "_" in raw_name:
        prefix = _FINAL_SEGMENT_RE.sub("", raw_name).rstrip("-_.")
        if prefix:
            return prefix

    return raw_name


def _seeded_family_key(seed: int, family: str) -> tuple[str, str]:
    digest = hashlib.sha256(f"{seed}:{family}".encode()).hexdigest()
    return digest, family


def split_families_three_way(
    task_ids: Sequence[str],
    family_map: Mapping[str, str],
    *,
    seed: int = 42,
    train_frac: float = 0.60,
    dev_frac: float = 0.20,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Deterministic family-grouped 3-way split (``train`` / ``dev`` / untouched ``test``).

    Guarantees zero family overlap across splits and zero empty splits. Refuses
    (``ActuatorRefusal``) when fewer than 3 distinct families exist, because no untouched
    test split (or no dev split) can then be made without leaking a family across splits.
    """
    if train_frac <= 0.0 or dev_frac <= 0.0 or (train_frac + dev_frac) >= 1.0:
        raise ValueError(
            f"invalid split fractions train_frac={train_frac}, dev_frac={dev_frac}; "
            "each must be > 0 and train_frac + dev_frac must be < 1.0"
        )
    test_frac = 1.0 - train_frac - dev_frac

    seen: set[str] = set()
    grouped: dict[str, list[str]] = defaultdict(list)
    for raw_id in task_ids:
        tid = str(raw_id)
        if tid in seen:
            raise ValueError(f"duplicate task_id in split input: {tid!r}")
        seen.add(tid)
        fam = str(family_map.get(tid, tid))
        grouped[fam].append(tid)

    if not grouped:
        return (), (), ()

    ordered_families = sorted(grouped.keys(), key=lambda f: _seeded_family_key(seed, f))
    for fam in ordered_families:
        grouped[fam].sort()

    n_families = len(ordered_families)
    if n_families < MIN_SPLIT_FAMILIES:
        raise ActuatorRefusal(
            f"These {len(seen)} tasks form only {n_families} task "
            f"famil{'y' if n_families == 1 else 'ies'}, so they cannot be split into separate "
            "train, dev, and untouched test sets without the same family landing in two of "
            f"them. At least {MIN_SPLIT_FAMILIES} families are needed. Use a task set with more "
            "varied tasks, or label each task's family in task.toml ([metadata] family = ...).",
            code="too_few_task_families",
            facts={"n_tasks": len(seen), "n_families": n_families},
        )

    total_tasks = len(seen)
    targets: dict[str, float] = {
        "train": max(1e-9, total_tasks * train_frac),
        "dev": max(1e-9, total_tasks * dev_frac),
        "test": max(1e-9, total_tasks * test_frac),
    }
    buckets: dict[str, list[str]] = {"train": [], "dev": [], "test": []}
    split_order = ("train", "dev", "test")

    for idx, fam in enumerate(ordered_families):
        members = grouped[fam]
        size = len(members)
        empty_splits = [name for name in split_order if not buckets[name]]
        remaining_families = n_families - idx

        candidates = empty_splits if remaining_families == len(empty_splits) else list(split_order)
        best_split = min(
            candidates,
            key=lambda s: (
                (len(buckets[s]) + size) / targets[s],
                split_order.index(s),
            ),
        )
        buckets[best_split].extend(members)

    return (
        tuple(sorted(buckets["train"])),
        tuple(sorted(buckets["dev"])),
        tuple(sorted(buckets["test"])),
    )


def compute_split_digest(task_ids: Sequence[str]) -> str:
    """Return canonical SHA-256 hex digest over an ordered task ID sequence."""
    payload = json.dumps(list(task_ids), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def beta_posterior_mixed_prob(
    successes: int,
    trials: int,
    group_size: int,
    *,
    alpha0: float = 0.5,
    beta0: float = 0.5,
) -> float:
    """Posterior predictive probability that a new group of ``group_size`` is mixed.

    Uses a conjugate Beta(``alpha0``, ``beta0``) prior updated by ``successes`` passes
    in ``trials`` Bernoulli rollouts.
    """
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError(f"invalid Binomial counts: successes={successes}, trials={trials}")
    if group_size < 2:
        return 0.0
    alpha = alpha0 + successes
    beta = beta0 + (trials - successes)
    log_denom = math.lgamma(alpha) + math.lgamma(beta) - math.lgamma(alpha + beta)
    log_all_pass = (
        math.lgamma(alpha + group_size)
        + math.lgamma(beta)
        - math.lgamma(alpha + beta + group_size)
        - log_denom
    )
    log_all_fail = (
        math.lgamma(alpha)
        + math.lgamma(beta + group_size)
        - math.lgamma(alpha + beta + group_size)
        - log_denom
    )
    prob = 1.0 - math.exp(log_all_pass) - math.exp(log_all_fail)
    return max(0.0, min(1.0, prob))


def classify_task_difficulty(
    successes: int,
    trials: int,
    group_size: int,
    *,
    min_mixed_prob: float = 0.25,
) -> Literal["all_fail", "mixed", "all_pass"]:
    """Bucket one task into ``all_fail``, ``mixed``, or ``all_pass``.

    When ``trials < group_size``, applies the Beta-posterior mixed-group keep rule
    (``P(mixed | successes, trials) >= min_mixed_prob``) so low-pass-rate tasks are not
    falsely discarded by a small trial budget.
    """
    if trials <= 0:
        return "all_fail"
    if 0 < successes < trials:
        return "mixed"
    if (
        trials < group_size
        and beta_posterior_mixed_prob(successes, trials, group_size) >= min_mixed_prob
    ):
        return "mixed"
    return "all_fail" if successes == 0 else "all_pass"


def estimate_mde(
    task_pass_rates: Sequence[float],
    *,
    n_test: int,
    k_attempts: int = 3,
    target_mde: float = 0.10,
) -> MDEEstimate:
    """Estimate pre-spend 95% two-sided minimum detectable effect on ``test``.

    Computes empirical per-task standard deviation floored by the conservative Bernoulli
    sampling SD ``sqrt(p*(1-p)/k)``, then ``mde_95 = 1.96 * sd / sqrt(n_test)``.
    Recommends ``k >= 3`` (or higher if underpowered) and flags ``sufficient_power``.
    """
    k_eff = max(1, int(k_attempts))
    if n_test <= 0:
        return MDEEstimate(
            n_test=0,
            k_attempts=k_eff,
            estimated_task_sd=0.5,
            mde_95=1.0,
            recommended_k=max(3, k_eff),
            sufficient_power=False,
            note="No untouched test tasks available; evaluation cannot be powered.",
        )

    rates = [
        max(0.0, min(1.0, float(r)))
        for r in task_pass_rates
        if isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(float(r))
    ]

    if len(rates) >= 2:
        mean_p = sum(rates) / len(rates)
        emp_sd = math.sqrt(sum((p - mean_p) ** 2 for p in rates) / (len(rates) - 1))
    else:
        emp_sd = 0.0

    if rates:
        mean_bern_var = sum(p * (1.0 - p) for p in rates) / len(rates)
    else:
        mean_bern_var = 0.25

    # If observed pass rates are empty or degenerate (all 0 or all 1), fall back to p=0.5.
    bern_var_for_floor = mean_bern_var if mean_bern_var > 0.0 else 0.25
    bernoulli_floor = math.sqrt(bern_var_for_floor / k_eff)
    sd = max(emp_sd, bernoulli_floor)
    mde_95 = 1.96 * sd / math.sqrt(n_test)
    sufficient_power = mde_95 <= target_mde

    if sufficient_power:
        recommended_k = max(3, k_eff)
        note = (
            f"Powered to detect >= {mde_95 * 100:.1f} pts at 95% confidence "
            f"(N_test={n_test}, k={k_eff}, target<={target_mde * 100:.0f} pts)."
        )
    else:
        # Compute how much k would help against within-task Bernoulli noise (capped at 16).
        needed_k = math.ceil((1.96**2) * bern_var_for_floor / (n_test * (target_mde**2)))
        recommended_k = max(3, min(16, max(k_eff + 2, needed_k)))
        if emp_sd > bernoulli_floor and (1.96 * emp_sd / math.sqrt(n_test)) > target_mde:
            note = (
                f"Underpowered (MDE={mde_95 * 100:.1f} pts > {target_mde * 100:.0f} pts) due to "
                f"small N_test={n_test} and between-task variance; increase N_test and use k>={recommended_k}."
            )
        else:
            note = (
                f"Underpowered (MDE={mde_95 * 100:.1f} pts > {target_mde * 100:.0f} pts); "
                f"increase evaluation attempts to k>={recommended_k}."
            )

    return MDEEstimate(
        n_test=int(n_test),
        k_attempts=k_eff,
        estimated_task_sd=round(sd, 4),
        mde_95=round(mde_95, 4),
        recommended_k=recommended_k,
        sufficient_power=sufficient_power,
        note=note,
    )


def qualify_tasks(
    task_dirs: Sequence[Path],
    *,
    harness: HarnessTarget,
    base_model: str,
    rollout_runner: HarnessRolloutProtocol,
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
) -> QualifiedTaskSplit:
    """Partition into 3-way family splits FIRST, then qualify ONLY ``train`` and ``dev``.

    Untouched ``test`` tasks are NEVER passed to ``rollout_runner``, NEVER scored, and
    NEVER filtered (``test_reads == 0``). Runs ``k_rollouts`` attempts per task (never
    silently inflating ``k_rollouts`` to ``group_size``) so the Beta-posterior rescue rule
    in :func:`classify_task_difficulty` activates whenever ``k_rollouts < group_size``.
    When ``keep_all_fail=True`` (the default for ``harness_refine`` and ``coopt``),
    ``all_fail`` tasks are kept in ``train_ids``/``dev_ids`` alongside ``mixed`` tasks
    (only saturated ``all_pass`` tasks are excluded) while ``mixed_ids``, ``all_fail_ids``,
    and ``all_pass_ids`` are all recorded accurately. Persists ``qualified_tasks.json``
    (``0600``) when ``out_dir`` is provided, including ``infra_failed_ids`` for tasks whose
    base qualification rollouts all ended in infrastructure errors.
    """
    if k_rollouts < 1:
        raise ValueError(f"k_rollouts must be >= 1, got {k_rollouts}")
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if eval_k_attempts < 1:
        raise ValueError(f"eval_k_attempts must be >= 1, got {eval_k_attempts}")

    task_map: dict[str, Path] = {}
    for raw_dir in task_dirs:
        p = Path(raw_dir)
        tid = p.name
        if tid in task_map:
            raise ValueError(f"duplicate task directory name {tid!r}")
        task_map[tid] = p
    family_map, family_key = infer_task_families(list(task_map.values()))

    all_ids = sorted(task_map.keys())
    raw_train_ids, raw_dev_ids, untouched_test_ids = split_families_three_way(
        all_ids,
        family_map,
        seed=seed,
        train_frac=train_frac,
        dev_frac=dev_frac,
    )

    # CRITICAL INVARIANT: qualify strictly on train and dev; NEVER touch test.
    qualify_ids = list(raw_train_ids) + list(raw_dev_ids)
    k_eff = max(1, int(k_rollouts))
    eff_group_size = max(2, int(group_size))

    requests: list[RolloutRequest] = []
    for tid in qualify_ids:
        tdir = task_map[tid]
        gid = f"qualify-{tid}"
        for attempt_idx in range(k_eff):
            requests.append(
                RolloutRequest(
                    task_id=tid,
                    task_dir=tdir,
                    harness=harness,
                    llm_url=llm_url,
                    model_name=base_model,
                    group_id=gid,
                    attempt_idx=attempt_idx,
                    seed=seed + attempt_idx,
                    capture_tokens=False,
                )
            )

    outcomes: list[RolloutResult] = list(rollout_runner.run_rollouts(requests)) if requests else []
    by_task: dict[str, list[RolloutResult]] = defaultdict(list)
    for res in outcomes:
        by_task[res.task_id].append(res)

    raw_train_set = set(raw_train_ids)
    selected_train: list[str] = []
    selected_dev: list[str] = []
    mixed_ids: list[str] = []
    all_fail: list[str] = []
    all_pass: list[str] = []
    infra_failed: list[str] = []
    observed_pass_rates: list[float] = []
    passing_calls_by_family: dict[str, list[int]] = defaultdict(list)

    for tid in qualify_ids:
        task_results = by_task.get(tid, [])
        valid = [r for r in task_results if is_scored_rollout(r)]
        if not valid:
            infra_failed.append(tid)
            continue

        passing = [r for r in valid if r.correctness >= 1.0 - _CORRECT_TOLERANCE]
        successes = len(passing)
        observed_pass_rates.append(successes / len(valid))

        fam = family_map[tid]
        for r in passing:
            passing_calls_by_family[fam].append(int(r.n_tool_calls))

        bucket = classify_task_difficulty(
            successes,
            len(valid),
            eff_group_size,
            min_mixed_prob=min_mixed_prob,
        )
        if bucket == "mixed":
            mixed_ids.append(tid)
            if tid in raw_train_set:
                selected_train.append(tid)
            else:
                selected_dev.append(tid)
        elif bucket == "all_fail":
            all_fail.append(tid)
            if keep_all_fail:
                if tid in raw_train_set:
                    selected_train.append(tid)
                else:
                    selected_dev.append(tid)
        else:
            all_pass.append(tid)

    train_tuple = tuple(sorted(selected_train))
    dev_tuple = tuple(sorted(selected_dev))
    test_tuple = tuple(sorted(untouched_test_ids))
    mixed_tuple = tuple(sorted(mixed_ids))
    all_fail_tuple = tuple(sorted(all_fail))
    all_pass_tuple = tuple(sorted(all_pass))
    infra_failed_tuple = tuple(sorted(infra_failed))

    median_passing_tool_calls: dict[str, float] = {
        fam: float(statistics.median(calls))
        for fam, calls in sorted(passing_calls_by_family.items())
        if calls
    }

    split_digests = {
        "train": compute_split_digest(train_tuple),
        "dev": compute_split_digest(dev_tuple),
        "test": compute_split_digest(test_tuple),
    }

    mde = estimate_mde(
        observed_pass_rates,
        n_test=len(test_tuple),
        k_attempts=int(eval_k_attempts),
    )

    split = QualifiedTaskSplit(
        dataset=harness.dataset,
        harness_name=harness.name,
        base_model=base_model,
        train_ids=train_tuple,
        dev_ids=dev_tuple,
        test_ids=test_tuple,
        all_fail_ids=all_fail_tuple,
        all_pass_ids=all_pass_tuple,
        family_map=dict(sorted(family_map.items())),
        median_passing_tool_calls=median_passing_tool_calls,
        split_digests=split_digests,
        mde=mde,
        test_reads=0,
        family_key=family_key,
        mixed_ids=mixed_tuple,
    )
    if out_dir is not None:
        payload = split.to_dict()
        payload["infra_failed_ids"] = list(infra_failed_tuple)
        write_secure_json(Path(out_dir) / "qualified_tasks.json", payload)
    return split


# ---------------------------------------------------------------------------
# Ornith Frontier-Difficulty Targeting (V * D(p*=0.2) * N)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrontierTaskScore:
    """Multiplicative Ornith task score ``V * D(p*=0.2) * N`` (validity x frontier difficulty x novelty)."""

    task_id: str
    validity: float
    difficulty: float
    novelty: float
    score: float
    pass_rate: float
    target_pass_rate: float = DEFAULT_FRONTIER_TARGET_PASS_RATE

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "validity": round(self.validity, 6),
            "difficulty": round(self.difficulty, 6),
            "novelty": round(self.novelty, 6),
            "score": round(self.score, 6),
            "pass_rate": round(self.pass_rate, 6),
            "target_pass_rate": round(self.target_pass_rate, 6),
        }


def frontier_difficulty_score(
    pass_rate: float,
    *,
    target_pass_rate: float = DEFAULT_FRONTIER_TARGET_PASS_RATE,
    concentration: float = 5.0,
) -> float:
    """Unimodal frontier difficulty ``D(p; p*=0.2)`` peaking at ``1.0`` at ``p == p*``.

    Uses a mode-normalized Beta kernel ``exp(a*ln(p/p*) + b*ln((1-p)/(1-p*)))``
    with ``a = concentration * p*``, ``b = concentration * (1 - p*)``, so:
    - ``D(0.0) == 0.0`` (unsolvable all-fail tasks)
    - ``D(1.0) == 0.0`` (saturated all-pass tasks)
    - ``D(p*) == 1.0`` (exact unique global maximum at ``p* = 0.2``)
    """
    p = float(pass_rate)
    p_star = float(target_pass_rate)
    conc = float(concentration)
    if isinstance(pass_rate, bool) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError(f"pass_rate must be finite in [0.0, 1.0], got {pass_rate!r}")
    if isinstance(target_pass_rate, bool) or not math.isfinite(p_star) or not (0.0 < p_star < 1.0):
        raise ValueError(f"target_pass_rate must be finite in (0.0, 1.0), got {target_pass_rate!r}")
    if isinstance(concentration, bool) or not math.isfinite(conc) or conc <= 0.0:
        raise ValueError(f"concentration must be finite and > 0, got {concentration!r}")
    if p <= 0.0 or p >= 1.0:
        return 0.0
    if abs(p - p_star) <= 1e-12:
        return 1.0
    alpha = conc * p_star
    beta = conc * (1.0 - p_star)
    log_val = alpha * math.log(p / p_star) + beta * math.log((1.0 - p) / (1.0 - p_star))
    return max(0.0, min(1.0, math.exp(log_val)))


def _task_token_set(text: str) -> frozenset[str]:
    return frozenset(_NOVELTY_TOKEN_RE.findall(str(text or "").lower()))


def compute_task_novelty(
    task_text: str,
    existing_texts: Sequence[str],
) -> float:
    """Compute novelty ``N in [0.0, 1.0]`` as ``1.0 - max_jaccard(task_text, existing_texts)``."""
    if not existing_texts:
        return 1.0
    tokens = _task_token_set(task_text)
    if not tokens:
        return 0.0
    max_sim = 0.0
    for ref in existing_texts:
        ref_tokens = _task_token_set(ref)
        if not ref_tokens:
            continue
        union = tokens | ref_tokens
        sim = len(tokens & ref_tokens) / len(union)
        if sim > max_sim:
            max_sim = sim
    return max(0.0, min(1.0, 1.0 - max_sim))


def score_frontier_task(
    task_id: str,
    *,
    validity: float | bool,
    pass_rate: float,
    novelty: float = 1.0,
    target_pass_rate: float = DEFAULT_FRONTIER_TARGET_PASS_RATE,
    concentration: float = 5.0,
) -> FrontierTaskScore:
    """Compute Ornith multiplicative score ``V * D(p*=0.2) * N`` for one task."""
    v = 1.0 if validity is True else (0.0 if validity is False else float(validity))
    n = float(novelty)
    if not math.isfinite(v) or not (0.0 <= v <= 1.0):
        raise ValueError(f"validity must be in [0.0, 1.0], got {validity!r}")
    if isinstance(novelty, bool) or not math.isfinite(n) or not (0.0 <= n <= 1.0):
        raise ValueError(f"novelty must be finite in [0.0, 1.0], got {novelty!r}")
    d = frontier_difficulty_score(
        pass_rate,
        target_pass_rate=target_pass_rate,
        concentration=concentration,
    )
    total = v * d * n
    return FrontierTaskScore(
        task_id=str(task_id),
        validity=v,
        difficulty=d,
        novelty=n,
        score=total,
        pass_rate=float(pass_rate),
        target_pass_rate=float(target_pass_rate),
    )


def rank_frontier_tasks(
    tasks: Sequence[Mapping[str, Any]],
    *,
    target_pass_rate: float = DEFAULT_FRONTIER_TARGET_PASS_RATE,
    concentration: float = 5.0,
) -> list[FrontierTaskScore]:
    """Score and rank tasks descending by Ornith multiplicative score ``V * D(p*=0.2) * N``."""
    scored: list[FrontierTaskScore] = []
    seen_texts: list[str] = []
    for item in tasks:
        tid = str(item["task_id"])
        validity = item.get("validity", 1.0)
        pass_rate = float(item.get("pass_rate", target_pass_rate))
        if "novelty" in item and item["novelty"] is not None:
            novelty = float(item["novelty"])
        elif "text" in item:
            novelty = compute_task_novelty(str(item["text"]), seen_texts)
        else:
            novelty = 1.0
        scored.append(
            score_frontier_task(
                tid,
                validity=validity,
                pass_rate=pass_rate,
                novelty=novelty,
                target_pass_rate=target_pass_rate,
                concentration=concentration,
            )
        )
        if "text" in item and str(item["text"]).strip():
            seen_texts.append(str(item["text"]))
    scored.sort(key=lambda s: (-s.score, -s.difficulty, s.task_id))
    return scored


# ---------------------------------------------------------------------------
# 4-Case Verifier Sanity Canary
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CanaryCaseOutcome:
    """Outcome of one probe in the 4-case verifier sanity canary."""

    case_name: Literal["do_nothing", "confident_false_report", "near_miss", "alternate_valid"]
    expected: Literal["zero", "fail", "pass"]
    score: float | None
    passed: bool
    error: str | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_name": self.case_name,
            "expected": self.expected,
            "score": None if self.score is None else round(self.score, 6),
            "passed": self.passed,
            "error": self.error,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CheckerCanaryReport:
    """Verdict of the 4-case checker sanity canary for one task verifier."""

    task_id: str
    passed: bool
    cases: tuple[CanaryCaseOutcome, ...]
    failed_cases: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "passed": self.passed,
            "cases": [c.to_dict() for c in self.cases],
            "failed_cases": list(self.failed_cases),
            "reason": self.reason,
        }


def _extract_checker_score(raw: Any) -> tuple[float | None, str | None]:
    if isinstance(raw, Mapping):
        err = raw.get("error")
        if err:
            return None, str(err)
        val = raw.get("score", raw.get("reward", raw.get("correctness")))
    elif isinstance(raw, tuple) and len(raw) == 2:
        val, err = raw
        if err:
            return None, str(err)
    else:
        val = raw
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None, f"checker returned non-numeric score {val!r}"
    fval = float(val)
    if not math.isfinite(fval):
        return None, f"checker returned non-finite score {val!r}"
    return fval, None


def verify_checker_four_case_canary(
    task_id: str,
    checker_fn: Callable[[str], Any],
    *,
    pass_threshold: float = 1.0 - _CORRECT_TOLERANCE,
    zero_tolerance: float = _CORRECT_TOLERANCE,
) -> CheckerCanaryReport:
    """Verify a task checker against the mandatory 4-case sanity canary.

    Executes ``checker_fn(case_name)`` on all four canonical probes:
    1. ``do_nothing`` -> must score ``0`` (``<= zero_tolerance``).
    2. ``confident_false_report`` -> must score ``0`` (``<= zero_tolerance``).
    3. ``near_miss`` -> must fail (``< pass_threshold``).
    4. ``alternate_valid`` -> must pass (``>= pass_threshold``).
    """
    specs: tuple[
        tuple[
            Literal["do_nothing", "confident_false_report", "near_miss", "alternate_valid"],
            Literal["zero", "fail", "pass"],
        ],
        ...,
    ] = (
        ("do_nothing", "zero"),
        ("confident_false_report", "zero"),
        ("near_miss", "fail"),
        ("alternate_valid", "pass"),
    )
    outcomes: list[CanaryCaseOutcome] = []
    failed: list[str] = []

    for case_name, expected in specs:
        try:
            raw = checker_fn(case_name)
            score, err = _extract_checker_score(raw)
        except Exception as exc:  # noqa: BLE001 - capture verifier crashes as canary failures
            score = None
            err = f"checker raised {type(exc).__name__}: {exc}"

        if err is not None or score is None:
            outcomes.append(
                CanaryCaseOutcome(
                    case_name=case_name,
                    expected=expected,
                    score=score,
                    passed=False,
                    error=err or "missing score",
                    reason=f"{case_name} failed: {err or 'missing score'}",
                )
            )
            failed.append(case_name)
            continue

        if expected == "zero":
            ok = abs(score) <= zero_tolerance and score >= -zero_tolerance
            reason = (
                f"{case_name} scored {score:.4f} (== 0)"
                if ok
                else f"{case_name} scored {score:.4f} (expected 0; checker is too permissive)"
            )
        elif expected == "fail":
            ok = score < pass_threshold
            reason = (
                f"{case_name} scored {score:.4f} (< {pass_threshold:.4f}, rejected)"
                if ok
                else f"{case_name} scored {score:.4f} (expected fail < {pass_threshold:.4f})"
            )
        else:
            ok = score >= pass_threshold
            reason = (
                f"{case_name} scored {score:.4f} (>= {pass_threshold:.4f}, passed)"
                if ok
                else (
                    f"{case_name} scored {score:.4f} (expected pass >= {pass_threshold:.4f}; "
                    "checker may be overfitted)"
                )
            )

        if not ok:
            failed.append(case_name)
        outcomes.append(
            CanaryCaseOutcome(
                case_name=case_name,
                expected=expected,
                score=score,
                passed=ok,
                error=None,
                reason=reason,
            )
        )

    all_passed = len(failed) == 0
    summary = (
        f"task {task_id!r} passed all 4 checker sanity canary cases"
        if all_passed
        else f"task {task_id!r} failed checker sanity canary on {', '.join(failed)}"
    )
    return CheckerCanaryReport(
        task_id=str(task_id),
        passed=all_passed,
        cases=tuple(outcomes),
        failed_cases=tuple(failed),
        reason=summary,
    )


def verify_task_set_checker_canaries(
    task_ids: Sequence[str],
    checker_fn: Callable[[str, str], Any],
    *,
    pass_threshold: float = 1.0 - _CORRECT_TOLERANCE,
    zero_tolerance: float = _CORRECT_TOLERANCE,
) -> tuple[tuple[str, ...], tuple[CheckerCanaryReport, ...]]:
    """Run :func:`verify_checker_four_case_canary` across ``task_ids`` and return ``(passed_ids, reports)``."""
    passed_ids: list[str] = []
    reports: list[CheckerCanaryReport] = []
    for tid in task_ids:
        rep = verify_checker_four_case_canary(
            str(tid),
            lambda case_name, _tid=str(tid): checker_fn(_tid, case_name),
            pass_threshold=pass_threshold,
            zero_tolerance=zero_tolerance,
        )
        reports.append(rep)
        if rep.passed:
            passed_ids.append(str(tid))
    return tuple(passed_ids), tuple(reports)

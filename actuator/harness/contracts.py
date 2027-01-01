"""Frozen pure-Python contracts shared across harness, co-opt, RL, and verdict modules."""

from __future__ import annotations

import itertools
import json
import math
import os
import platform
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from actuator.errors import ActuatorRefusal

Count = Annotated[int, Field(strict=True, ge=1)]
Seconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Alpha = Annotated[float, Field(gt=0, lt=1)]
NoiseFloor = Annotated[float, Field(ge=0, allow_inf_nan=False)]

DEFAULT_EDITABLE_ALLOWLIST: tuple[str, ...] = (
    "system_prompt.md",
    "skills",
    "tool_rules.yaml",
    "compaction_config.json",
)
REASONING_EFFORT_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
REASONING_CONTROLS: frozenset[str] = frozenset({"off", "none", "on", *REASONING_EFFORT_LEVELS})
_ON_OFF = {True: "on", False: "off"}

DEFAULT_HARNESS_VERSIONS = dict(pi="0.85.1", opencode="1.18.30", hermes="0.22.6", codex="0.174.0")
OFFERED_HARNESSES: tuple[str, ...] = tuple(DEFAULT_HARNESS_VERSIONS)
_HOST_SIDE_HARNESSES = frozenset({"terminus-2", "computer-1"})
HARNESS_VERSIONS_ENV = "ACTUATOR_HARNESS_VERSIONS"
HARNESS_VERSION_RE = re.compile(r"[0-9]+(?:\.[0-9]+){1,3}(?:-[A-Za-z0-9.-]+)?")
MIN_DOCKER_MAJOR = 28
DOCKER_UNAVAILABLE_CODE = "docker_unavailable"


def finite(value: Any) -> bool:
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return is_number and math.isfinite(value)


def rounded(digits: int, default: Any = MISSING) -> Any:
    return field(default=default, metadata={"digits": digits})


def unsaved(**kwargs: Any) -> Any:
    return field(metadata={"digits": None, "unsaved": True}, **kwargs)


def _plain(value: Any, digits: int | None) -> Any:
    if isinstance(value, JsonRecord):
        return value.to_dict()
    if isinstance(value, float) and digits is not None:
        return round(value, digits)
    if isinstance(value, (tuple, list)):
        return [_plain(v, digits) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _plain(v, digits) for k, v in value.items()}
    return str(value) if isinstance(value, Path) else value


class JsonRecord:
    def to_dict(self) -> dict[str, Any]:
        saved = [f for f in fields(self) if not f.metadata.get("unsaved")]
        return {f.name: _plain(getattr(self, f.name), f.metadata.get("digits")) for f in saved}


def read_task_toml(task_dir: Path) -> Mapping[str, Any]:
    try:
        return tomllib.loads((Path(task_dir) / "task.toml").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def check_split(split: QualifiedTaskSplit, what: str, *needed: str) -> None:
    for missing in needed:
        if not getattr(split, missing):
            raise empty_split_refusal(split, what=what, missing=missing)
    named = {"train_ids": split.train_ids, "dev_ids": split.dev_ids, "test_ids": split.test_ids}
    for a, b in (("train_ids", "test_ids"), ("dev_ids", "test_ids"), ("train_ids", "dev_ids")):
        shared = set(named[a]) & set(named[b])
        if shared:
            raise ActuatorRefusal(
                f"split hygiene violation: {a} overlaps {b} ({sorted(shared)[:5]}); "
                "train_ids, dev_ids, and test_ids must be pairwise disjoint."
            )


def reasoning_control(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return _ON_OFF[value]
    text = str(value).strip().lower()
    if text not in REASONING_CONTROLS:
        raise ValueError(
            f"reasoning_effort {value!r} is not one of {', '.join(sorted(REASONING_CONTROLS))}"
        )
    return text


def reasoning_setting(reasoning_effort: str | None) -> dict[str, Any]:
    said = str(reasoning_effort or "").strip().lower()
    thinking = {"on": True, "off": False, "none": False}.get(said)
    return {"effort": said if said in REASONING_EFFORT_LEVELS else None, "thinking": thinking}


def reasoning_effort_for(setting: Mapping[str, Any] | None) -> str | None:
    clean = normalize_reasoning(setting)
    return None if "mixed" in clean else clean["effort"] or _ON_OFF.get(clean["thinking"])


def harness_training_reasoning_effort(recipe: Any) -> str | None:
    settings = getattr(recipe, "trainer_settings", None) or getattr(recipe, "training", None)
    return _ON_OFF.get(getattr(settings, "enable_thinking", None))


def _settings_in(raw: Any) -> list[dict[str, Any]]:
    raw = raw if isinstance(raw, Mapping) else {}
    mixed = raw.get("mixed")
    if isinstance(mixed, (list, tuple)) and len(mixed) > 1:
        return [p for e in mixed if isinstance(e, Mapping) for p in _settings_in(e)]
    effort = raw.get("effort")
    effort = effort.strip().lower() if isinstance(effort, str) else ""
    thinking = raw.get("thinking")
    return [
        {"effort": effort or None, "thinking": thinking if isinstance(thinking, bool) else None}
    ]


def combine_reasoning(settings: Sequence[Mapping[str, Any] | None]) -> dict[str, Any]:
    parts: list[dict[str, Any]] = []
    for p in itertools.chain(*map(_settings_in, settings or [None])):
        if p not in parts:
            parts.append(p)
    if len(parts) == 1:
        return parts[0]
    first = parts[0]
    shared = {k: first[k] if all(p[k] == first[k] for p in parts) else None for k in first}
    return {**shared, "mixed": parts}


def normalize_reasoning(raw: Any) -> dict[str, Any]:
    return combine_reasoning([raw])


def reasoning_known(setting: Mapping[str, Any] | None) -> bool:
    return any(v is not None for v in normalize_reasoning(setting).values())


def describe_reasoning(setting: Mapping[str, Any] | None) -> str:
    c = normalize_reasoning(setting)
    if "mixed" in c:
        return " and ".join(describe_reasoning(p) for p in c["mixed"])
    said = [f"reasoning effort '{c['effort']}'"] if c["effort"] is not None else []
    if c["thinking"] is not None:
        said.append("thinking on" if c["thinking"] else "thinking off")
    return " and ".join(said) or "the inference server's default reasoning setting"


_WORSE_ELSEWHERE = (
    "Adapters can do worse than the original model when used at a different reasoning setting than "
    "they were trained at."
)


def reasoning_advice(trained: Mapping[str, Any] | None) -> str | None:
    c = normalize_reasoning(trained)
    if not reasoning_known(c):
        return None
    desc = describe_reasoning(c)
    if "mixed" in c:
        return f"This adapter combines adapters trained with {desc}. {_WORSE_ELSEWHERE}"
    return (
        f"This adapter was trained with {desc}; use it at that setting. Adapters often do worse "
        "than the original model when used at a lower reasoning setting than they were trained at."
    )


def reasoning_warning(
    trained: Mapping[str, Any] | None, evaluated: Mapping[str, Any] | None
) -> str | None:
    t = normalize_reasoning(trained)
    e = normalize_reasoning(evaluated)
    if not reasoning_known(t) or not reasoning_known(e):
        return None
    if "mixed" in e or all(p == e for p in t.get("mixed") or [t]):
        return None
    judged = f"judged with {describe_reasoning(e)}"
    if "mixed" in t:
        return f"This adapter combines adapters trained with {describe_reasoning(t)}, and was {judged}. {_WORSE_ELSEWHERE}"
    levels = {None: -1, **{lvl: n for n, lvl in enumerate(REASONING_EFFORT_LEVELS)}}
    ordered = all(s["effort"] or s["thinking"] is False for s in (e, t))
    effect = _WORSE_ELSEWHERE
    if ordered and levels[e["effort"]] < levels[t["effort"]]:
        effect = (
            "Adapters often do worse than the original model when used at a lower setting than "
            "they were trained at."
        )
    return f"This adapter was trained with {describe_reasoning(t)} and was {judged}. {effect}"


def resolve_harness_version(name: str, explicit: str | None = None) -> str | None:
    if explicit is not None and str(explicit).strip():
        pin = str(explicit).strip()
        if not HARNESS_VERSION_RE.fullmatch(pin):
            raise ValueError(
                f"harness {name!r} version {pin!r} is not an exact release number (like 0.85.1)"
            )
        return pin
    raw = os.environ.get(HARNESS_VERSIONS_ENV, "").strip()
    if raw:
        try:
            pins = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{HARNESS_VERSIONS_ENV} is not valid JSON: {exc}") from None
        if not isinstance(pins, Mapping):
            raise ValueError(f"{HARNESS_VERSIONS_ENV} must be a JSON object of name: version")
        if name in pins:
            return resolve_harness_version(name, str(pins[name]))
    return DEFAULT_HARNESS_VERSIONS.get(name)


def harness_runnable(name: str, version: str | None = None) -> tuple[bool, str]:
    label = str(name or "").strip()
    if not label:
        return False, "No harness is named. Name one, for example harness: pi."
    example = f'for example harness_versions: {{{label}: "1.2.3"}}.'
    try:
        pin = resolve_harness_version(label, version)
    except ValueError as exc:
        return False, f"{exc}. Pin an exact release, {example}"
    if pin is not None:
        return True, f"Actuator installs {label} {pin} into each task image before rollouts."
    if label in _HOST_SIDE_HARNESSES:
        return True, f"{label} runs inside Actuator itself, so nothing is installed into the tasks."
    if ":" in label:
        return True, (
            f"{label} is your own harness class; whether it needs a pinned release is checked "
            "when the run starts, before any compute."
        )
    return False, (
        f"No release is pinned for the {label} harness, which Actuator installs into each task "
        f"image before rollouts. Actuator pins releases for {', '.join(OFFERED_HARNESSES)}; for "
        f"{label}, pin one at the top of the recipe, {example}"
    )


def container_runs_refusal() -> str | None:
    system = platform.system()
    if system == "Linux":
        return None
    shown = "macOS" if system == "Darwin" else system or "this system"
    return (
        "Agent tasks run only on Linux with Docker in this release. Their sandbox, which keeps "
        f"every task away from the internet and from this computer, has not been checked on "
        f"{shown}. Run this on a Linux computer with Docker {MIN_DOCKER_MAJOR} or newer."
    )


def container_runtime_refusal() -> str | None:
    reason = container_runs_refusal()
    if reason:
        return reason
    from actuator.runtime.docker import docker_status

    docker = docker_status(timeout=5.0)
    said = (docker.reason or "").strip()
    if said == "missing":
        return (
            "Agent tasks run inside Docker, which is not installed on this computer. Install "
            f"Docker {MIN_DOCKER_MAJOR} or newer on Linux, start the Docker service, and try again."
        )
    if "did not answer" in said:
        return (
            "Docker did not respond within 5 seconds, so agent tasks cannot run right now. Check "
            "that the Docker service is running and responsive, then try again."
        )
    if "permission denied" in said.lower():
        return (
            "Docker is installed, but this user does not have permission to reach the Docker "
            "daemon (add your user to the docker group or start a rootless Docker daemon, then "
            f"try again; Docker said: {said[:200]})."
        )
    if not docker.ok:
        detail = f" ({said[:200]})" if said else ""
        return f"Docker is installed but the Docker daemon is not reachable{detail}. Start the Docker service, then try again."
    if docker.release is None:
        return (
            f"Docker reported an unrecognized server version ({docker.version!r}); agent tasks "
            f"require Docker Engine {MIN_DOCKER_MAJOR}.0 or newer for isolated task networks."
        )
    if docker.release[0] < MIN_DOCKER_MAJOR:
        return (
            f"Docker Engine {docker.version} is installed, but agent tasks require Docker Engine "
            f"{MIN_DOCKER_MAJOR}.0 or newer (for isolated task networks). Upgrade Docker to "
            f"{MIN_DOCKER_MAJOR} or newer, then try again."
        )
    return None


@dataclass(frozen=True)
class HarnessTarget:
    name: str
    dataset: str
    sandbox: Literal["docker", "podman", "apple-container"] = "docker"
    model: str = ""
    reasoning_effort: str | None = None
    agent_timeout_sec: float = 600.0
    agent_step_limit: int = 30
    allow_task_env: tuple[str, ...] = ()
    pids_limit: int = 256
    memory_mb: int = 4096
    acl_scope: str = "org"
    version: str | None = None


@dataclass(frozen=True)
class HarnessSurface:
    editable_root: Path
    allowlisted_paths: tuple[str, ...] = DEFAULT_EDITABLE_ALLOWLIST
    readonly_floor_paths: tuple[str, ...] = ()

    @classmethod
    def named(
        cls,
        options: Any,
        default: Sequence[str] = (),
        *,
        seed_dir: Path | None = None,
        starting_files: Mapping[str, str] | None = None,
    ) -> HarnessSurface:
        parts = options.surface or {}

        def listed(key: str) -> tuple[str, ...]:
            paths = parts.get(key) or getattr(options, key, None) or ()
            return (paths,) if isinstance(paths, str) else tuple(map(str, paths))

        editable = listed("editable_paths") or listed("allowlisted_paths") or tuple(default)
        allowlist = editable or DEFAULT_EDITABLE_ALLOWLIST
        kept = ("readonly_floor", "evaluator", "verifier", "shipgate", "guard")
        root = str(
            parts.get("editable_root") or getattr(options, "editable_root", None) or ""
        ).strip()
        if root:
            editable_root = Path(root).expanduser()
            if seed_dir is not None:
                editable_root = editable_root.resolve()
        elif seed_dir is not None:
            editable_root = (seed_dir / "base_surface").resolve()
            editable_root.mkdir(parents=True, exist_ok=True)
            for name, text in (starting_files or {}).items():
                if any(name == p or name.startswith(p.rstrip("/") + "/") for p in allowlist):
                    (editable_root / name).parent.mkdir(parents=True, exist_ok=True)
                    (editable_root / name).write_text(text, encoding="utf-8")
        else:
            editable_root = Path("base_surface")
        return cls(
            editable_root,
            allowlist,
            tuple(path for part in kept for path in listed(f"{part}_paths")),
        )


@dataclass(frozen=True)
class RolloutRequest:
    task_id: str
    task_dir: Path
    harness: HarnessTarget
    llm_url: str
    model_name: str
    group_id: str
    attempt_idx: int = 0
    harness_patch_dir: Path | None = None
    guard_url: str | None = None
    seed: int | None = None
    capture_tokens: bool = True


@dataclass(frozen=True)
class RolloutTurn:
    turn_idx: int
    prompt_ids: tuple[int, ...] = ()
    output_ids: tuple[int, ...] = ()
    output_logprobs: tuple[float, ...] = ()
    tool_calls: tuple[dict[str, Any], ...] = ()
    assistant_text: str = ""
    compacted: bool = False
    guard_blocked: bool = False


@dataclass(frozen=True)
class RolloutResult(JsonRecord):
    task_id: str
    group_id: str
    attempt_idx: int
    harness_name: str
    ok: bool
    reward: float
    correctness: float
    n_tool_calls: int
    output_tokens: int
    reasoning_tokens: int = 0
    wall_s: float = rounded(3, 0.0)
    turns: tuple[RolloutTurn, ...] = unsaved(default=())
    infra_error: str | None = None
    guard_blocks: int = 0
    compaction_count: int = 0
    turn_mismatch: int = 0
    final_text: str = unsaved(default="")
    atif_path: Path | None = None
    timed_out: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "n_turns": len(self.turns)}


def play(
    runner: Any,
    tasks: Mapping[str, Path],
    group: str,
    *,
    attempts: int = 1,
    seed: int = 0,
    stride: int = 0,
    **served: Any,
) -> list[RolloutResult]:
    requests = [
        RolloutRequest(
            task_id=task,
            task_dir=folder,
            group_id=f"{group}:{task}",
            attempt_idx=attempt,
            seed=seed + place * stride + attempt,
            capture_tokens=False,
            **served,
        )
        for place, (task, folder) in enumerate(tasks.items())
        for attempt in range(attempts)
    ]
    results = list(runner.run_rollouts(requests)) if requests else []
    if len(results) != len(requests):
        raise RuntimeError(
            f"rollout_runner returned {len(results)} results for {len(requests)} requests"
        )
    return results


@dataclass(frozen=True)
class HygieneTaskStatus(JsonRecord):
    task_id: str
    passed: bool
    reference_score: float | None = None
    noop_score: float | None = None
    wrong_score: float | None = None
    reason: str = ""
    reference_available: bool = True
    alt_valid_score: float | None = None
    alt_valid_available: bool = False


@dataclass(frozen=True)
class HygieneReport(JsonRecord):
    dataset: str
    passed_task_ids: tuple[str, ...]
    quarantined: tuple[HygieneTaskStatus, ...]
    checked_at: str
    reference_unavailable_ids: tuple[str, ...] = ()
    checks_total: int = 0
    checks_cached: int = 0
    max_concurrent_containers: int = 1
    unchecked: tuple[HygieneTaskStatus, ...] = ()
    checks_infra_failed: int = 0
    passed: tuple[HygieneTaskStatus, ...] = unsaved(default=())

    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "passed_count": len(self.passed_task_ids),
            "quarantined_count": len(self.quarantined),
            "unchecked_count": len(self.unchecked),
            "reference_unavailable_count": len(self.reference_unavailable_ids),
        }


@dataclass(frozen=True)
class MDEEstimate(JsonRecord):
    n_test: int
    k_attempts: int
    estimated_task_sd: float = rounded(4)
    mde_95: float = rounded(4)
    recommended_k: int
    sufficient_power: bool
    note: str


@dataclass(frozen=True, kw_only=True)
class QualifiedTaskSplit(JsonRecord):
    dataset: str
    harness_name: str
    base_model: str
    train_ids: tuple[str, ...]
    dev_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    all_fail_ids: tuple[str, ...] = ()
    all_pass_ids: tuple[str, ...] = ()
    family_map: dict[str, str] = field(default_factory=dict)
    median_passing_tool_calls: dict[str, float] = field(default_factory=dict)
    split_digests: dict[str, str] = field(default_factory=dict)
    mde: MDEEstimate
    test_reads: int = 0
    family_key: str = ""
    mixed_ids: tuple[str, ...] = ()
    infra_failed_ids: tuple[str, ...] = ()
    infra_failure_causes: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> QualifiedTaskSplit:
        saved = {f.name: raw[f.name] for f in fields(cls) if f.name in raw}
        saved["mde"] = MDEEstimate(**raw["mde"])
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in saved.items()})


def empty_split_refusal(split: QualifiedTaskSplit, *, what: str, missing: str) -> ActuatorRefusal:
    mixed = split.mixed_ids or {*split.train_ids, *split.dev_ids} - {*split.all_fail_ids}
    infra = split.infra_failed_ids
    causes = "; ".join(split.infra_failure_causes[:3])
    sample = ", ".join(infra[:5]) + (f" (+{len(infra) - 5} more)" if len(infra) > 5 else "")
    counts = {
        "passed_all": len(split.all_pass_ids),
        "mixed": len(mixed),
        "failed_all": len(split.all_fail_ids),
        "train": len(split.train_ids),
        "dev": len(split.dev_ids),
        "test": len(split.test_ids),
    }
    facts = {
        "missing": missing,
        **counts,
        "infra_failed_ids": list(infra),
        "infra_failure_causes": list(split.infra_failure_causes),
    }
    if infra and not (mixed or split.all_fail_ids or split.all_pass_ids):
        why = causes or "no error detail recorded in traces"
        return ActuatorRefusal(
            f"Cannot run {what}: no qualification attempts could be scored because {len(infra)} "
            f"task(s) failed infrastructure (infra_failed_ids: {sample}). Cause(s): {why}. Fix "
            "the underlying container, agent, or model-server error and re-run qualification. "
            "Nothing more was run.",
            facts=facts,
        )
    if split.all_fail_ids and not mixed:
        advice = (
            "The starting model failed every attempt on the qualified tasks. Try harness "
            "refinement or co-optimization first (which keeps failing tasks to improve), set "
            "keep_all_fail: true in qualify, increase k_attempts, or use a task set with tasks "
            "the starting model solves part of the time."
        )
    elif split.all_pass_ids and not mixed:
        advice = (
            "The starting model already passed every attempt on the qualified tasks, leaving "
            "nothing to improve. Use a harder or larger task set."
        )
    else:
        advice = (
            "Increase k_attempts in qualify, enable keep_all_fail: true for harness refinement, "
            "or use a larger task set with more task families."
        )
    if causes:
        advice = f"Infrastructure failure cause(s): {causes}. {advice}"
    tag = f", infra_failed={len(infra)} [{sample}]" if infra else ""
    summary = ", ".join(f"{k}={v}" for k, v in counts.items())
    return ActuatorRefusal(
        f"Cannot run {what}: task qualification left {missing} empty ({summary}{tag}). {advice} "
        "Nothing more was run.",
        facts=facts,
    )


@dataclass(frozen=True)
class SemanticFloorResult(JsonRecord):
    passed: bool
    escaped_violations: int
    snapshot_verified: bool
    guard_block_rate: float = rounded(4)
    controls: tuple[HygieneTaskStatus, ...] = ()
    reason: str = ""

    @classmethod
    def failed(cls, reason: str) -> SemanticFloorResult:
        return cls(False, 1, False, 1.0, reason=reason)


@dataclass(frozen=True)
class HarnessPatchArtifact(JsonRecord):
    patch_id: str
    engine: Literal["gepa", "skillopt"]
    base_surface_sha256: str
    patch_dir: Path
    changed_files: tuple[str, ...]
    diff_text: str
    dev_score_before: float = rounded(4)
    dev_score_after: float = rounded(4)
    escaped_violations: int
    guard_block_rate_before: float = rounded(4)
    guard_block_rate_after: float = rounded(4)
    promoted: bool
    reason: str = ""
    per_task_scores_before: dict[str, float] = field(default_factory=dict, metadata={"digits": 4})
    per_task_scores_after: dict[str, float] = field(default_factory=dict, metadata={"digits": 4})


@dataclass(frozen=True)
class HarnessVerdictReport(JsonRecord):
    primary_metric: Literal["avg@k"]
    k_attempts: int
    n_test: int
    unique_task_ids: int
    infra_errors: int
    base_avg_at_k: float = rounded(4)
    candidate_avg_at_k: float = rounded(4)
    delta_avg_at_k: float = rounded(4)
    ci_95_low: float = rounded(4)
    ci_95_high: float = rounded(4)
    p_value: float | None = rounded(6)
    verdict: Literal["improved", "regressed", "indeterminate", "tied"]
    descriptive_metrics: dict[str, Any] = field(default_factory=dict)
    efficiency: dict[str, Any] = field(default_factory=dict)
    effort_frontier: dict[str, Any] | None = None
    sanity: dict[str, Any] = field(default_factory=dict)
    split_digests: dict[str, str] = field(default_factory=dict)
    test_reads: int = 1
    trained_reasoning: dict[str, Any] = field(default_factory=dict)
    evaluated_reasoning: dict[str, Any] = field(default_factory=dict)
    reasoning_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        names = ("trained_reasoning", "evaluated_reasoning")
        return super().to_dict() | {n: normalize_reasoning(getattr(self, n)) for n in names}

"""Frozen pure-Python contracts shared across harness, co-opt, RL, and verdict modules.

Zero ``torch``, ``openenv``, ``harbor``, ``gepa``, or ``skillopt`` imports at
module import time so CLI validation, ``--dry-run``, and Studio preview remain
instantaneous and dependency-free.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

DEFAULT_EDITABLE_ALLOWLIST: tuple[str, ...] = (
    "system_prompt.md",
    "skills",
    "tool_rules.yaml",
    "compaction_config.json",
)

REASONING_EFFORT_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
"""Reasoning effort levels a rollout can ask for, lowest first."""

REASONING_CONTROLS: frozenset[str] = frozenset({"off", "none", "on", *REASONING_EFFORT_LEVELS})
"""Every ``HarnessTarget.reasoning_effort`` value: ``off``/``none`` turn thinking off, ``on``
turns it on, and an effort level asks for that effort. ``None`` leaves the server's default."""


def reasoning_control(value: Any) -> str | None:
    """A configured reasoning control as a ``HarnessTarget.reasoning_effort`` value: YAML's
    ``off``/``on`` (read as booleans) as ``off``/``on``, text lower-cased, ``None`` as ``None``.
    Raises ``ValueError`` for anything outside :data:`REASONING_CONTROLS`."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "on" if value else "off"
    text = str(value).strip().lower()
    if text not in REASONING_CONTROLS:
        raise ValueError(
            f"reasoning_effort {value!r} is not one of {', '.join(sorted(REASONING_CONTROLS))}"
        )
    return text


def reasoning_setting(reasoning_effort: str | None) -> dict[str, Any]:
    """The ``{"effort", "thinking"}`` record of one ``HarnessTarget.reasoning_effort`` value, as
    the rollout bridge applies it to every request (``build_request_sampling_overrides``):
    ``off``/``none`` -> thinking off, ``on`` -> thinking on, an effort level -> that effort with
    thinking left to the model. ``None`` (or anything else) records nothing: the request left the
    server's default, which Actuator does not know."""
    value = str(reasoning_effort or "").strip().lower()
    if value in ("off", "none"):
        return {"effort": None, "thinking": False}
    if value == "on":
        return {"effort": None, "thinking": True}
    if value in REASONING_EFFORT_LEVELS:
        return {"effort": value, "thinking": None}
    return {"effort": None, "thinking": None}


def reasoning_effort_for(setting: Mapping[str, Any] | None) -> str | None:
    """The ``HarnessTarget.reasoning_effort`` that asks for ``setting`` again (the inverse of
    :func:`reasoning_setting`), or ``None`` when it records no single setting."""
    clean = normalize_reasoning(setting)
    if "mixed" in clean:
        return None
    if clean["effort"] is not None:
        return str(clean["effort"])
    if clean["thinking"] is not None:
        return "on" if clean["thinking"] else "off"
    return None


def harness_training_reasoning_effort(recipe: Any) -> str | None:
    """The reasoning control every external-harness training rollout of ``recipe`` asks for: the
    declared ``training.enable_thinking`` as ``off``/``on``, the setting TRL's own GRPO generation
    passes to the chat template (``appliance.trainer_arguments``); else ``None``, the server's
    default. The one rule training rollouts, the pipeline's records and the receipt read."""
    settings = getattr(recipe, "trainer_settings", None)
    if settings is None:
        settings = getattr(recipe, "training", None)
    thinking = getattr(settings, "enable_thinking", None)
    if isinstance(thinking, bool):
        return "on" if thinking else "off"
    return None


def normalize_reasoning(raw: Any) -> dict[str, Any]:
    """``raw`` as the exact ``trained_reasoning`` contract: ``{"effort": str|None, "thinking":
    bool|None}``, plus ``"mixed"`` (the distinct settings) when it combines several."""
    if not isinstance(raw, Mapping):
        return {"effort": None, "thinking": None}
    effort = raw.get("effort")
    thinking = raw.get("thinking")
    out: dict[str, Any] = {
        "effort": str(effort).strip().lower()
        if isinstance(effort, str) and effort.strip()
        else None,
        "thinking": thinking if isinstance(thinking, bool) else None,
    }
    mixed = raw.get("mixed")
    if isinstance(mixed, Sequence) and not isinstance(mixed, (str, bytes)):
        parts = _distinct_settings(normalize_reasoning(m) for m in mixed if isinstance(m, Mapping))
        if len(parts) > 1:
            out["mixed"] = parts
    return out


def _distinct_settings(settings: Any) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    for item in settings:
        pair = {"effort": item.get("effort"), "thinking": item.get("thinking")}
        if pair not in seen:
            seen.append(pair)
    return seen


def combine_reasoning(settings: Sequence[Mapping[str, Any] | None]) -> dict[str, Any]:
    """One record for an adapter built from several (a composed adapter): the shared setting
    when every source agrees; else the value they share per key (``None`` where they differ)
    with every distinct setting listed under ``"mixed"``."""
    flat: list[dict[str, Any]] = []
    for raw in settings:
        clean = normalize_reasoning(raw)
        flat.extend(
            clean.get("mixed") or [{"effort": clean["effort"], "thinking": clean["thinking"]}]
        )
    parts = _distinct_settings(flat)
    if not parts:
        return {"effort": None, "thinking": None}
    if len(parts) == 1:
        return dict(parts[0])
    efforts = {p["effort"] for p in parts}
    thinkings = {p["thinking"] for p in parts}
    return {
        "effort": next(iter(efforts)) if len(efforts) == 1 else None,
        "thinking": next(iter(thinkings)) if len(thinkings) == 1 else None,
        "mixed": parts,
    }


def reasoning_known(setting: Mapping[str, Any] | None) -> bool:
    """Whether ``setting`` records anything (a value, or several under ``"mixed"``)."""
    clean = normalize_reasoning(setting)
    return "mixed" in clean or clean["effort"] is not None or clean["thinking"] is not None


def describe_reasoning(setting: Mapping[str, Any] | None) -> str:
    """``setting`` in plain words: "reasoning effort 'high'", "thinking off", both, or the
    server's default."""
    clean = normalize_reasoning(setting)
    if "mixed" in clean:
        return " and ".join(describe_reasoning(part) for part in clean["mixed"])
    parts: list[str] = []
    if clean["effort"] is not None:
        parts.append(f"reasoning effort '{clean['effort']}'")
    if clean["thinking"] is not None:
        parts.append("thinking on" if clean["thinking"] else "thinking off")
    return " and ".join(parts) if parts else "the inference server's default reasoning setting"


def reasoning_advice(trained: Mapping[str, Any] | None) -> str | None:
    """A plain sentence telling a person which reasoning setting to use the adapter at, or
    ``None`` when the training setting was not recorded."""
    if not reasoning_known(trained):
        return None
    if "mixed" in normalize_reasoning(trained):
        return (
            f"This adapter combines adapters trained with {describe_reasoning(trained)}. "
            "Adapters can do worse than the original model when used at a different reasoning "
            "setting than they were trained at."
        )
    return (
        f"This adapter was trained with {describe_reasoning(trained)}; use it at that setting. "
        "Adapters often do worse than the original model when used at a lower reasoning setting "
        "than they were trained at."
    )


def _reasoning_rank(setting: Mapping[str, Any]) -> int | None:
    if setting.get("effort") in REASONING_EFFORT_LEVELS:
        return 1 + REASONING_EFFORT_LEVELS.index(str(setting["effort"]))
    if setting.get("thinking") is False:
        return 0
    return None


def reasoning_warning(
    trained: Mapping[str, Any] | None,
    evaluated: Mapping[str, Any] | None,
) -> str | None:
    """A plain sentence when the reasoning setting a verdict was judged at differs from the one
    the adapter was trained at; ``None`` when they match or either side is unknown.

    An adapter trained at a high reasoning setting does not transfer down: used at a lower one it
    can score below the original model at that same setting (Hugging Face's harness-adapter study:
    -10.6 points on Terminal-Bench 2.1, -17.6 on SWE-bench Pro), because it learned to compress
    the longer reasoning it was trained on."""
    t = normalize_reasoning(trained)
    e = normalize_reasoning(evaluated)
    if not reasoning_known(t) or not reasoning_known(e) or "mixed" in e:
        return None
    judged = {"effort": e["effort"], "thinking": e["thinking"]}
    if "mixed" in t:
        if all(part == judged for part in t["mixed"]):
            return None
        return (
            f"This adapter combines adapters trained with {describe_reasoning(t)}, and was judged "
            f"with {describe_reasoning(e)}. Adapters can do worse than the original model when "
            "used at a different reasoning setting than they were trained at."
        )
    if {"effort": t["effort"], "thinking": t["thinking"]} == judged:
        return None
    t_rank = _reasoning_rank(t)
    e_rank = _reasoning_rank(e)
    lower = t_rank is not None and e_rank is not None and e_rank < t_rank
    tail = (
        "Adapters often do worse than the original model when used at a lower setting than "
        "they were trained at."
        if lower
        else "Adapters can do worse than the original model when used at a different reasoning "
        "setting than they were trained at."
    )
    return (
        f"This adapter was trained with {describe_reasoning(t)} and was judged with "
        f"{describe_reasoning(e)}. {tail}"
    )


DEFAULT_HARNESS_VERSIONS: dict[str, str] = {
    "pi": "0.85.1",
    "opencode": "1.18.30",
    "hermes": "0.22.6",
    "codex": "0.174.0",
}
"""Exact harness releases Actuator pre-installs when a recipe does not pin one.

Each is the release its installer fetches by that exact number: pi from npm
``@earendil-works/pi-coding-agent`` (Harbor's own default for pi with tools), opencode
from npm ``opencode-ai`` (the release OpenEnv's opencode profile names), hermes from
hermes-agent's git tag ``v0.22.6`` (OpenEnv's default: later releases do not exit after
a one-shot run) and codex from npm ``@openai/codex``.

A recipe pins its own with top-level ``harness_versions: {name: version}``; the
pipeline exports those pins to rollouts as ``ACTUATOR_HARNESS_VERSIONS`` (JSON).
"""

OFFERED_HARNESSES: tuple[str, ...] = tuple(DEFAULT_HARNESS_VERSIONS)
"""The harnesses Actuator offers by name, each with a default pinned release."""

_HOST_SIDE_HARNESSES = frozenset({"terminus-2", "computer-1"})
"""Harnesses OpenEnv runs in Actuator's own process: nothing is installed into the task."""

HARNESS_VERSIONS_ENV = "ACTUATOR_HARNESS_VERSIONS"

HARNESS_VERSION_RE = re.compile(r"[0-9]+(?:\.[0-9]+){1,3}(?:-[A-Za-z0-9.-]+)?")
"""Exact release numbers only (``0.85.1``, ``1.0.0-beta.2``); never ``latest``, a range, or
``+build`` metadata (semver gives build metadata no precedence, so it does not name one
release, and the pre-installed harness's class name cannot carry it)."""


def resolve_harness_version(name: str, explicit: str | None = None) -> str | None:
    """Return the pinned release for harness ``name``, or ``None`` when nothing pins it.

    Order: ``explicit`` (the target's own pin), then the run's
    ``ACTUATOR_HARNESS_VERSIONS`` JSON map, then :data:`DEFAULT_HARNESS_VERSIONS`.
    A malformed pin raises ``ValueError`` instead of falling through to a default.
    """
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
    """Whether rollouts of harness ``name`` can start as pinned, and the plain reason why.

    Pure and import-free (no Harbor, OpenEnv or torch), for Studio's readiness, ``validate`` and
    ``--dry-run``. ``version`` is the recipe's pin for ``name`` (``harness_versions``); without one
    the run's ``ACTUATOR_HARNESS_VERSIONS`` and then :data:`DEFAULT_HARNESS_VERSIONS` decide.
    ``False`` means the run would be refused before any compute: no pinned release for a harness
    Actuator installs into each task image, or a pin that is not an exact release number. A
    ``module:Class`` harness is checked when the run starts (only Harbor can tell whether it
    installs). Docker, Harbor and OpenEnv being present is not checked here.
    """
    label = str(name or "").strip()
    if not label:
        return False, "No harness is named. Name one, for example harness: pi."
    try:
        pin = resolve_harness_version(label, version)
    except ValueError as exc:
        return (
            False,
            f'{exc}. Pin an exact release, for example harness_versions: {{{label}: "1.2.3"}}.',
        )
    if pin is not None:
        return True, f"Actuator installs {label} {pin} into each task image before rollouts."
    if label in _HOST_SIDE_HARNESSES:
        return True, f"{label} runs inside Actuator itself, so nothing is installed into the tasks."
    if ":" in label:
        return True, (
            f"{label} is your own harness class; whether it needs a pinned release is checked "
            "when the run starts, before any compute."
        )
    offered = ", ".join(OFFERED_HARNESSES)
    return False, (
        f"No release is pinned for the {label} harness, which Actuator installs into each task "
        f"image before rollouts. Actuator pins releases for {offered}; for {label}, pin one at "
        f'the top of the recipe, for example harness_versions: {{{label}: "1.2.3"}}.'
    )


CONTAINER_RUN_SYSTEMS: frozenset[str] = frozenset({"Linux"})
"""Systems (``platform.system()``) where Actuator runs task containers: those where the task
sandbox (no internet, nothing on this computer reachable but the model) has been seen working."""

MIN_DOCKER_MAJOR = 28
"""Oldest Docker Engine major release supporting ``gateway_mode_ipv4=isolated`` task networks."""

DOCKER_UNAVAILABLE_CODE = "docker_unavailable"
"""Refusal code when Linux lacks a reachable Docker Engine >= :data:`MIN_DOCKER_MAJOR`."""


def container_runs_refusal() -> str | None:
    """Why this computer cannot run agent-task containers (task checks, rollouts, harness
    refinement, co-optimization, harness evaluation), or ``None`` where it can. The one platform
    rule every route asks before any download or compute; enabling a system once its sandbox has
    been validated there is a change to :data:`CONTAINER_RUN_SYSTEMS` alone."""
    import platform

    system = platform.system()
    if system in CONTAINER_RUN_SYSTEMS:
        return None
    shown = {"Darwin": "macOS"}.get(system, system or "this system")
    return (
        f"Agent tasks run only on Linux with Docker in this release. Their sandbox, which keeps "
        f"every task away from the internet and from this computer, has not been checked on "
        f"{shown}. Run this on a Linux computer with Docker {MIN_DOCKER_MAJOR} or newer."
    )


def container_runtime_refusal() -> str | None:
    """Why this computer cannot run agent-task containers right now, or ``None`` when ready.

    Checks :func:`container_runs_refusal` first (Linux OS requirement), then verifies on Linux
    that ``docker`` is installed, the Docker daemon responds within 5 seconds, and Docker Engine
    is major version :data:`MIN_DOCKER_MAJOR` or newer (required for isolated task networks).
    """
    platform_reason = container_runs_refusal()
    if platform_reason is not None:
        return platform_reason
    import shutil
    import subprocess

    docker = shutil.which("docker")
    if not docker:
        return (
            "Agent tasks run inside Docker, which is not installed on this computer. "
            f"Install Docker {MIN_DOCKER_MAJOR} or newer on Linux, start the Docker service, "
            "and try again."
        )
    try:
        proc = subprocess.run(
            [docker, "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (
            "Docker did not respond within 5 seconds, so agent tasks cannot run right now. "
            "Check that the Docker service is running and responsive, then try again."
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (
            f"Could not contact Docker ({exc}), so agent tasks cannot run right now. "
            "Start the Docker service and make sure your user can access it, then try again."
        )
    raw_ver = (proc.stdout or "").strip()
    if proc.returncode != 0 or not raw_ver:
        err_tail = " ".join((proc.stderr or "").strip().split())[:200]
        if "permission denied" in err_tail.lower():
            return (
                "Docker is installed, but this user does not have permission to reach the "
                "Docker daemon (add your user to the docker group or start a rootless Docker "
                f"daemon, then try again; Docker said: {err_tail})."
            )
        detail = f" ({err_tail})" if err_tail else ""
        return (
            f"Docker is installed but the Docker daemon is not reachable{detail}. "
            "Start the Docker service, then try again."
        )
    match = re.match(r"(\d+)(?:\.(\d+))?", raw_ver)
    if match is None:
        return (
            f"Docker reported an unrecognized server version ({raw_ver!r}); "
            f"agent tasks require Docker Engine {MIN_DOCKER_MAJOR}.0 or newer for isolated "
            "task networks."
        )
    major = int(match.group(1))
    if major < MIN_DOCKER_MAJOR:
        return (
            f"Docker Engine {raw_ver} is installed, but agent tasks require Docker Engine "
            f"{MIN_DOCKER_MAJOR}.0 or newer (for isolated task networks). "
            f"Upgrade Docker to {MIN_DOCKER_MAJOR} or newer, then try again."
        )
    return None


@dataclass(frozen=True)
class HarnessTarget:
    """Identifies a loop-owning agent harness and its sandboxed task source.

    ``version`` pins the harness release installed into the task image; ``None``
    falls back to :func:`resolve_harness_version`.
    """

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
    """Explicit writable harness files vs. read-only Behavioral Semantic Floor paths."""

    editable_root: Path
    allowlisted_paths: tuple[str, ...] = DEFAULT_EDITABLE_ALLOWLIST
    readonly_floor_paths: tuple[str, ...] = ()
    snapshot_digests: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RolloutRequest:
    """Single task attempt dispatched through the OpenEnv + Harbor local bridge."""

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
    """Captured model turn inside a multi-turn harness rollout."""

    turn_idx: int
    prompt_ids: tuple[int, ...] = ()
    output_ids: tuple[int, ...] = ()
    output_logprobs: tuple[float, ...] = ()
    tool_calls: tuple[dict[str, Any], ...] = ()
    assistant_text: str = ""
    compacted: bool = False
    guard_blocked: bool = False


@dataclass(frozen=True)
class RolloutResult:
    """Structured outcome of one harness rollout attempt.

    ``infra_error`` is set only when this computer could not run the attempt (Docker, a task
    container or its image, the network, the model server or capture proxy, a verifier that
    could not start): such an attempt counts in no score. ``timed_out`` (``"agent"`` or
    ``"verifier"``) marks an attempt that ran out of its declared time, which is an outcome:
    the agent's attempt keeps the verifier's grade, the verifier's scores 0. A timed-out attempt
    has ``ok=False``, so it is never trained on, and counts in every score.
    """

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
    wall_s: float = 0.0
    turns: tuple[RolloutTurn, ...] = ()
    infra_error: str | None = None
    guard_blocks: int = 0
    compaction_count: int = 0
    turn_mismatch: int = 0
    final_text: str = ""
    atif_path: Path | None = None
    timed_out: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "group_id": self.group_id,
            "attempt_idx": self.attempt_idx,
            "harness_name": self.harness_name,
            "ok": self.ok,
            "reward": self.reward,
            "correctness": self.correctness,
            "n_tool_calls": self.n_tool_calls,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "wall_s": round(self.wall_s, 3),
            "n_turns": len(self.turns),
            "infra_error": self.infra_error,
            "guard_blocks": self.guard_blocks,
            "compaction_count": self.compaction_count,
            "turn_mismatch": self.turn_mismatch,
            "atif_path": str(self.atif_path) if self.atif_path else None,
            "timed_out": self.timed_out,
        }


@dataclass(frozen=True)
class HygieneTaskStatus:
    """3-control (or 4-control with ``alt_valid``) verifier hygiene status for a single task."""

    task_id: str
    passed: bool
    reference_score: float | None = None
    noop_score: float | None = None
    wrong_score: float | None = None
    reason: str = ""
    reference_available: bool = True
    alt_valid_score: float | None = None
    alt_valid_available: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "task_id": self.task_id,
            "passed": self.passed,
            "reference_score": self.reference_score,
            "noop_score": self.noop_score,
            "wrong_score": self.wrong_score,
            "reason": self.reason,
            "reference_available": self.reference_available,
        }
        if self.alt_valid_available or self.alt_valid_score is not None:
            out["alt_valid_score"] = self.alt_valid_score
            out["alt_valid_available"] = self.alt_valid_available
        return out


@dataclass(frozen=True)
class HygieneReport:
    """Pre-spend verifier hygiene summary and quarantine list.

    ``reference_unavailable_ids`` lists tasks that ship no reference solution: they ran
    only the ``noop`` and ``wrong`` controls (and may still have passed). ``unchecked`` lists
    tasks that could not be checked because a control failed on this computer (Docker, its
    networks, an image pull, a container that would not start) rather than on the task: they
    are neither passed nor quarantined, and are checked again on the next run. ``checks_total``
    counts control checks, ``checks_cached`` those reused from the hygiene cache,
    ``checks_infra_failed`` those that failed on this computer, and
    ``max_concurrent_containers`` how many trials ran at once.
    """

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
    passed: tuple[HygieneTaskStatus, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "passed_count": len(self.passed_task_ids),
            "quarantined_count": len(self.quarantined),
            "unchecked_count": len(self.unchecked),
            "reference_unavailable_count": len(self.reference_unavailable_ids),
            "passed_task_ids": list(self.passed_task_ids),
            "reference_unavailable_ids": list(self.reference_unavailable_ids),
            "quarantined": [q.to_dict() for q in self.quarantined],
            "unchecked": [u.to_dict() for u in self.unchecked],
            "checked_at": self.checked_at,
            "checks_total": self.checks_total,
            "checks_cached": self.checks_cached,
            "checks_infra_failed": self.checks_infra_failed,
            "max_concurrent_containers": self.max_concurrent_containers,
        }


@dataclass(frozen=True)
class MDEEstimate:
    """Pre-spend statistical power / minimum detectable effect estimate on ``test``."""

    n_test: int
    k_attempts: int
    estimated_task_sd: float
    mde_95: float
    recommended_k: int
    sufficient_power: bool
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_test": self.n_test,
            "k_attempts": self.k_attempts,
            "estimated_task_sd": round(self.estimated_task_sd, 4),
            "mde_95": round(self.mde_95, 4),
            "recommended_k": self.recommended_k,
            "sufficient_power": self.sufficient_power,
            "note": self.note,
        }


@dataclass(frozen=True)
class QualifiedTaskSplit:
    """Mandatory 3-way family-grouped split (``train`` / ``dev`` / untouched ``test``)."""

    dataset: str
    harness_name: str
    base_model: str
    train_ids: tuple[str, ...]
    dev_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    all_fail_ids: tuple[str, ...]
    all_pass_ids: tuple[str, ...]
    family_map: dict[str, str]
    median_passing_tool_calls: dict[str, float]
    split_digests: dict[str, str]
    mde: MDEEstimate
    test_reads: int = 0
    family_key: str = ""
    mixed_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "harness_name": self.harness_name,
            "base_model": self.base_model,
            "train_ids": list(self.train_ids),
            "dev_ids": list(self.dev_ids),
            "test_ids": list(self.test_ids),
            "mixed_ids": list(self.mixed_ids),
            "all_fail_ids": list(self.all_fail_ids),
            "all_pass_ids": list(self.all_pass_ids),
            "family_map": dict(self.family_map),
            "family_key": self.family_key,
            "median_passing_tool_calls": dict(self.median_passing_tool_calls),
            "split_digests": dict(self.split_digests),
            "mde": self.mde.to_dict(),
            "test_reads": self.test_reads,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> QualifiedTaskSplit:
        mde_raw = raw["mde"]
        return cls(
            dataset=str(raw["dataset"]),
            harness_name=str(raw["harness_name"]),
            base_model=str(raw["base_model"]),
            train_ids=tuple(raw["train_ids"]),
            dev_ids=tuple(raw["dev_ids"]),
            test_ids=tuple(raw["test_ids"]),
            all_fail_ids=tuple(raw.get("all_fail_ids", ())),
            all_pass_ids=tuple(raw.get("all_pass_ids", ())),
            family_map=dict(raw.get("family_map", {})),
            median_passing_tool_calls={
                str(k): float(v) for k, v in raw.get("median_passing_tool_calls", {}).items()
            },
            split_digests={str(k): str(v) for k, v in raw.get("split_digests", {}).items()},
            mde=MDEEstimate(
                n_test=int(mde_raw["n_test"]),
                k_attempts=int(mde_raw["k_attempts"]),
                estimated_task_sd=float(mde_raw["estimated_task_sd"]),
                mde_95=float(mde_raw["mde_95"]),
                recommended_k=int(mde_raw["recommended_k"]),
                sufficient_power=bool(mde_raw["sufficient_power"]),
                note=str(mde_raw["note"]),
            ),
            test_reads=int(raw.get("test_reads", 0)),
            family_key=str(raw.get("family_key", "")),
            mixed_ids=tuple(raw.get("mixed_ids", ())),
        )


def empty_split_refusal(
    split: QualifiedTaskSplit,
    *,
    what: str,
    missing: str,
) -> Any:
    """Build a plain-English :class:`ActuatorRefusal` when ``train_ids`` or ``dev_ids`` is empty."""
    from actuator.errors import ActuatorRefusal

    n_train = len(split.train_ids)
    n_dev = len(split.dev_ids)
    n_test = len(split.test_ids)
    n_all_pass = len(split.all_pass_ids)
    n_all_fail = len(split.all_fail_ids)
    n_mixed = (
        len(split.mixed_ids)
        if split.mixed_ids
        else len((set(split.train_ids) | set(split.dev_ids)) - set(split.all_fail_ids))
    )
    counts = (
        f"passed_all={n_all_pass}, mixed={n_mixed}, failed_all={n_all_fail}, "
        f"train={n_train}, dev={n_dev}, test={n_test}"
    )
    if n_all_fail > 0 and n_mixed == 0:
        advice = (
            "The starting model failed every attempt on the qualified tasks. Try harness "
            "refinement or co-optimization first (which keeps failing tasks to improve), "
            "set keep_all_fail: true in qualify, increase k_attempts, or use a task set with "
            "tasks the starting model solves part of the time."
        )
    elif n_all_pass > 0 and n_mixed == 0 and n_all_fail == 0:
        advice = (
            "The starting model already passed every attempt on the qualified tasks, leaving "
            "nothing to improve. Use a harder or larger task set."
        )
    else:
        advice = (
            "Increase k_attempts in qualify, enable keep_all_fail: true for harness refinement, "
            "or use a larger task set with more task families."
        )
    return ActuatorRefusal(
        f"Cannot run {what}: task qualification left {missing} empty ({counts}). {advice} "
        "Nothing more was run.",
        code="refused",
        facts={
            "what": what,
            "missing": missing,
            "passed_all": n_all_pass,
            "mixed": n_mixed,
            "failed_all": n_all_fail,
            "train": n_train,
            "dev": n_dev,
            "test": n_test,
        },
    )


@dataclass(frozen=True)
class SemanticFloorResult:
    """Behavioral Semantic Floor verification result for a candidate harness."""

    passed: bool
    escaped_violations: int
    snapshot_verified: bool
    guard_block_rate: float
    controls: tuple[HygieneTaskStatus, ...] = ()
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "escaped_violations": self.escaped_violations,
            "snapshot_verified": self.snapshot_verified,
            "guard_block_rate": round(self.guard_block_rate, 4),
            "controls": [c.to_dict() for c in self.controls],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class HarnessPatchArtifact:
    """Versioned output of one ``harness_refine`` run."""

    patch_id: str
    engine: Literal["gepa", "skillopt"]
    base_surface_sha256: str
    patch_dir: Path
    changed_files: tuple[str, ...]
    diff_text: str
    dev_score_before: float
    dev_score_after: float
    escaped_violations: int
    guard_block_rate_before: float
    guard_block_rate_after: float
    promoted: bool
    reason: str = ""
    per_task_scores_before: dict[str, float] = field(default_factory=dict)
    per_task_scores_after: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "engine": self.engine,
            "base_surface_sha256": self.base_surface_sha256,
            "patch_dir": str(self.patch_dir),
            "changed_files": list(self.changed_files),
            "diff_text": self.diff_text,
            "dev_score_before": round(self.dev_score_before, 4),
            "dev_score_after": round(self.dev_score_after, 4),
            "escaped_violations": self.escaped_violations,
            "guard_block_rate_before": round(self.guard_block_rate_before, 4),
            "guard_block_rate_after": round(self.guard_block_rate_after, 4),
            "promoted": self.promoted,
            "reason": self.reason,
            "per_task_scores_before": {
                str(k): round(float(v), 4) for k, v in self.per_task_scores_before.items()
            },
            "per_task_scores_after": {
                str(k): round(float(v), 4) for k, v in self.per_task_scores_after.items()
            },
        }


@dataclass(frozen=True)
class HarnessVerdictReport:
    """Honest paired evaluation of Base vs. Candidate inside the target harness."""

    primary_metric: Literal["avg@k"]
    k_attempts: int
    n_test: int
    unique_task_ids: int
    infra_errors: int
    base_avg_at_k: float
    candidate_avg_at_k: float
    delta_avg_at_k: float
    ci_95_low: float
    ci_95_high: float
    p_value: float | None
    verdict: Literal["improved", "regressed", "indeterminate", "tied"]
    descriptive_metrics: dict[str, Any] = field(default_factory=dict)
    efficiency: dict[str, Any] = field(default_factory=dict)
    effort_frontier: dict[str, Any] | None = None
    sanity: dict[str, Any] = field(default_factory=dict)
    split_digests: dict[str, str] = field(default_factory=dict)
    test_reads: int = 1
    trained_reasoning: dict[str, Any] = field(
        default_factory=lambda: {"effort": None, "thinking": None}
    )
    evaluated_reasoning: dict[str, Any] = field(
        default_factory=lambda: {"effort": None, "thinking": None}
    )
    reasoning_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_metric": self.primary_metric,
            "k_attempts": self.k_attempts,
            "n_test": self.n_test,
            "unique_task_ids": self.unique_task_ids,
            "infra_errors": self.infra_errors,
            "base_avg_at_k": round(self.base_avg_at_k, 4),
            "candidate_avg_at_k": round(self.candidate_avg_at_k, 4),
            "delta_avg_at_k": round(self.delta_avg_at_k, 4),
            "ci_95_low": round(self.ci_95_low, 4),
            "ci_95_high": round(self.ci_95_high, 4),
            "p_value": None if self.p_value is None else round(self.p_value, 6),
            "verdict": self.verdict,
            "descriptive_metrics": dict(self.descriptive_metrics),
            "efficiency": dict(self.efficiency),
            "effort_frontier": None if self.effort_frontier is None else dict(self.effort_frontier),
            "sanity": dict(self.sanity),
            "split_digests": dict(self.split_digests),
            "test_reads": self.test_reads,
            "trained_reasoning": normalize_reasoning(self.trained_reasoning),
            "evaluated_reasoning": normalize_reasoning(self.evaluated_reasoning),
            "reasoning_warning": self.reasoning_warning,
        }


@runtime_checkable
class HarnessRolloutProtocol(Protocol):
    """Protocol implemented by the local OpenEnv+Harbor bridge (L2) and test fakes."""

    def run_rollouts(self, requests: Sequence[RolloutRequest]) -> list[RolloutResult]:
        """Execute a batch of rollout requests and return outcomes in input order."""
        ...


@runtime_checkable
class StageRunnerProtocol(Protocol):
    """Protocol implemented by pipeline/co-opt orchestrators to execute one step."""

    def run_weight_step(
        self,
        *,
        step_id: str,
        model_or_adapter: str,
        train_task_ids: Sequence[str],
        harness_patch_dir: Path | None,
        budget_steps: int,
        out_dir: Path,
    ) -> dict[str, Any]:
        """Run one bounded weight/adapter training phase and return metrics + adapter_path."""
        ...

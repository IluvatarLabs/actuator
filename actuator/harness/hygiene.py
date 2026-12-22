"""Pre-spend 3-control verifier hygiene and quarantine for Harbor and verifiable task sets.

Validates every task before GPU or reflection spend:
1. Static audit: ``task.toml`` schema/timeout margins, ``tests/`` presence, portable
   ``PATH`` hygiene in shell scripts, and pre-start Docker compose/sandbox security.
2. Three-control verification battery:
   - ``reference`` (oracle solution) must score ``>= 1.0 - 1e-6``
   - ``noop`` (do-nothing agent) must score ``<= 1e-6``
   - ``wrong`` (known-wrong canary) must score ``<= 1e-6``

   A task that ships no reference solution (``solution/solve.sh``) runs only ``noop`` and
   ``wrong``: its reference control is recorded as unavailable rather than failed, so a
   leaky verifier is still quarantined while a verifier that always fails is left for
   qualification's all-fail filter.

Controls run on a native Harbor local-Docker 3-control runner (or an injected ``runner``
callable for deterministic tests and Behavioral Semantic Floor reuse). A task's own
``openenv.validation`` contract is not used: its runner would start the task's containers
under the task's own network settings, not under the ones rollouts use.

The native runner starts up to ``max_concurrent_containers`` control trials at once in one
event loop (Harbor's own concurrency model; the default follows Docker's CPU and memory
limits). Every trial runs exactly as harness rollouts do (:mod:`actuator.adapters.trl.harbor_openenv`):
from a copy of its task whose network settings are replaced by Actuator's (Harbor's egress
control, ``no-network`` for the container's start, the control's agent phase and the
verifier), with the same container hardening, on ONE shared Docker network per batch. So a task
that passes only with internet access is quarantined here, not passed. Results are reused from
the content-addressed cache in :mod:`actuator.harness.hygiene_cache`, keyed also by those
conditions (:data:`actuator.adapters.trl.harbor_openenv.ISOLATION_POLICY`), so a rerun over
unchanged tasks and images is instant. Every quarantine reason carries the tail of the
verifier's output, so a person can tell a task that needs the network from a wrong reference
solution. A control that fails on this computer rather than on the task (Docker, its networks,
an image pull, a container that would not start) never quarantines the task: it is reported as
unchecked and checked again on the next run.

Pure stdlib at import time (zero ``torch``, ``openenv``, or ``harbor`` imports).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.adapters.trl.harbor_openenv import (
    ISOLATION_POLICY,
    HarborPolicyUnavailable,
    SandboxSecurityError,
    _refuse_container_runs,
    build_hardened_compose_overlay,
    cleanup_run_containers,
    create_run_network,
    ensure_network_isolation_probe,
    sanitize_compose_and_task,
    stage_isolated_task,
    stage_trials_dir,
    stop_cleanly_on_sigterm,
    verify_trial_network_policy,
    write_secure_json,
)
from actuator.errors import ActuatorRefusal
from actuator.harness import hygiene_cache
from actuator.harness.contracts import HarnessTarget, HygieneReport, HygieneTaskStatus
from actuator.harness.hygiene_cache import OUTPUT_TAIL_CHARS, SCORE_TOLERANCE, ControlResult
from actuator.harness.task_sets import task_internet_reason

__all__ = [
    "CONTROL_NAMES",
    "EXTENDED_CONTROL_NAMES",
    "SCORE_TOLERANCE",
    "audit_task_static",
    "default_max_concurrent_containers",
    "evaluate_control_scores",
    "run_verifier_hygiene",
    "task_has_alt_valid",
    "task_has_reference",
]

CONTROL_NAMES: tuple[str, str, str] = ("reference", "noop", "wrong")
EXTENDED_CONTROL_NAMES: tuple[str, str, str, str] = ("reference", "noop", "wrong", "alt_valid")

ControlRunner = Callable[[Path, str], tuple[float | None, str | None]]

_PATH_ASSIGN_RE = re.compile(r"^\s*(?:export\s+)?PATH\s*=\s*(.+)$")
_NON_PORTABLE_PATH_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"/[U]sers/[^/\s\"']+"), "hardcoded macOS user home path"),
    (re.compile(r"/opt/homebrew/"), "hardcoded macOS /opt/homebrew path"),
    (re.compile(r"[A-Za-z]:\\\\"), "hardcoded Windows drive path"),
    (
        re.compile(r"/[h]ome/[^/\s\"']+/(?:miniconda|anaconda|micromamba|venv|\.pyenv)\b"),
        "hardcoded developer home environment path",
    ),
)

_WRONG_CANARY_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail
mkdir -p /tmp
printf 'actuator-wrong-canary-sentinel\\n' > /tmp/.actuator_wrong_canary
exit 0
"""
# The wrong canary is Actuator's own script, so its content is part of that control's
# cache key; reference and noop run Harbor's oracle and nop agents (keyed by Harbor version).
_CONTROL_IMPL: dict[str, str] = {
    "reference": "harbor-oracle",
    "noop": "harbor-nop",
    "wrong": "canary-" + hashlib.sha256(_WRONG_CANARY_SCRIPT.encode("utf-8")).hexdigest()[:16],
    "alt_valid": "alt-solve-sh",
}
_MAX_DEFAULT_CONCURRENCY = 16
_DEFAULT_TRIAL_MEMORY_MB = 2048
_PROGRESS_EVERY_S = 30.0
_CONTAINER_LIMITS = HarnessTarget(name="verifier-hygiene", dataset="")
"""Hygiene trials get the container limits harness rollouts get by default
(:class:`~actuator.harness.contracts.HarnessTarget`), so a reference that needs more is
quarantined here rather than failing every rollout."""
_TRANSIENT_EXIT_CODES: frozenset[int] = frozenset({124, 137, 143})
"""Exit codes of a reference or canary script that a busy computer can cause (a ``timeout``,
or the script killed, as the kernel does when memory runs out): such a failing score is used
for this run but never cached, so the next run checks the task again."""
_CONTENT_IDS: dict[str, str] = {}
# Harbor trial failures that are evidence about the task itself: its own code (the reference or
# canary solution, or its verifier) ran past the time the task declares, or its verifier wrote no
# usable reward. Every other failure (Docker, its networks, an image pull or build, a container
# or healthcheck that did not come up, Harbor's own errors) is this computer's: the control then
# says nothing about the task, which is neither passed nor quarantined but checked again later.
_TASK_ERROR_TYPES: frozenset[str] = frozenset(
    {
        "AgentTimeoutError",
        "VerifierTimeoutError",
        "RewardFileNotFoundError",
        "RewardFileEmptyError",
        "VerifierOutputParseError",
    }
)
_CONTROL_LABELS: dict[str, str] = {
    "reference": "reference control",
    "noop": "noop control",
    "wrong": "wrong canary",
    "alt_valid": "alternative valid solution",
}
_OVERLAY_NAME = "actuator-hardening-hygiene.json"  # cli.launch finds a killed run's by this name


def _check_shell_portability(script_path: Path, rel_label: str) -> list[str]:
    issues: list[str] = []
    try:
        content = script_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return [f"{rel_label}: unreadable script ({exc})"]

    for line_no, raw_line in enumerate(content.splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for pat, desc in _NON_PORTABLE_PATH_PATTERNS:
            if pat.search(stripped):
                issues.append(f"{rel_label}:{line_no}: {desc}")
        match = _PATH_ASSIGN_RE.match(stripped)
        if match:
            rhs = match.group(1).strip().strip("\"'")
            preserves_path = "$PATH" in rhs or "${PATH}" in rhs
            has_std_bins = "/usr/bin" in rhs and "/bin" in rhs
            if not preserves_path and not has_std_bins:
                issues.append(
                    (
                        f"{rel_label}:{line_no}: overwrites PATH without preserving $PATH or "
                        "standard /usr/bin:/bin"
                    )
                )
    return issues


def audit_task_static(
    task_dir: Path,
    *,
    allow_task_env: Sequence[str] = (),
    min_timeout_sec: float = 10.0,
) -> list[str]:
    """Run static hygiene and sandbox security checks on a single Harbor task directory."""
    root = Path(task_dir)
    if not root.is_dir():
        return [f"task directory missing or not a directory: {root}"]

    issues: list[str] = []

    toml_path = root / "task.toml"
    if not toml_path.is_file():
        issues.append("missing task.toml")
        task_cfg: Mapping[str, Any] = {}
    else:
        try:
            with toml_path.open("rb") as handle:
                task_cfg = tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            issues.append(f"invalid task.toml ({exc})")
            task_cfg = {}

    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        issues.append("missing tests/ directory")
    else:
        test_files = [
            p for p in sorted(tests_dir.rglob("*")) if p.is_file() and not p.name.startswith(".")
        ]
        if not test_files:
            issues.append("tests/ directory contains no verifier test files")
        elif (tests_dir / "test.sh").is_file() and (tests_dir / "test.sh").stat().st_size == 0:
            issues.append("tests/test.sh is empty")

    # Check timeout margins declared in task.toml.
    verifier_sec = task_cfg.get("verifier")
    if isinstance(verifier_sec, Mapping) and "timeout_sec" in verifier_sec:
        raw_t = verifier_sec["timeout_sec"]
        if (
            isinstance(raw_t, bool)
            or not isinstance(raw_t, (int, float))
            or not math.isfinite(float(raw_t))
            or float(raw_t) < min_timeout_sec
        ):
            issues.append(
                f"verifier timeout_sec={raw_t!r} is below minimum margin ({min_timeout_sec}s)"
            )

    agent_sec = task_cfg.get("agent")
    if isinstance(agent_sec, Mapping) and "timeout_sec" in agent_sec:
        raw_at = agent_sec["timeout_sec"]
        if (
            isinstance(raw_at, bool)
            or not isinstance(raw_at, (int, float))
            or not math.isfinite(float(raw_at))
            or float(raw_at) <= 0.0
        ):
            issues.append(f"agent timeout_sec={raw_at!r} must be a positive finite number")

    # Check shell scripts for hardcoded non-portable PATH assumptions.
    scripts_to_check: list[Path] = []
    if tests_dir.is_dir():
        scripts_to_check.extend(sorted(tests_dir.glob("*.sh")))
    solve_sh = root / "solution" / "solve.sh"
    if solve_sh.is_file():
        scripts_to_check.append(solve_sh)
    alt_solve_sh = root / "solution" / "alt_solve.sh"
    if alt_solve_sh.is_file():
        scripts_to_check.append(alt_solve_sh)
    for script in scripts_to_check:
        issues.extend(_check_shell_portability(script, script.relative_to(root).as_posix()))

    # A task that declares internet access is left out: every trial runs with no network.
    internet = task_internet_reason(task_cfg)
    if internet is not None:
        issues.append(
            f"declares internet access ({internet}); harness rollouts run every task with no "
            "internet access, so it is left out"
        )

    # Enforce sandbox/compose security audit on every task pre-spend.
    issues.extend(sanitize_compose_and_task(root, allow_task_env=allow_task_env))
    return issues


def evaluate_control_scores(
    reference_score: float | None,
    noop_score: float | None,
    wrong_score: float | None,
    *,
    ref_error: str | None = None,
    noop_error: str | None = None,
    wrong_error: str | None = None,
    reference_available: bool = True,
    alt_valid_score: float | None = None,
    alt_valid_error: str | None = None,
    alt_valid_available: bool = False,
    output_tails: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Evaluate control scores against strict pass/quarantine thresholds.

    With ``reference_available=False`` the reference control is skipped (the task ships no
    reference solution); ``noop`` and ``wrong`` are still enforced. With
    ``alt_valid_available=True``, the 4th control (``alt_valid``) is also required to score
    ``>= 1.0 - SCORE_TOLERANCE``. ``output_tails`` maps a control name to the tail of its
    verifier output, appended to that control's failure.
    """
    controls: dict[str, tuple[float | None, str | None]] = {
        "reference": (reference_score, ref_error),
        "noop": (noop_score, noop_error),
        "wrong": (wrong_score, wrong_error),
    }
    if alt_valid_available:
        controls["alt_valid"] = (alt_valid_score, alt_valid_error)
    failures: list[str] = []
    for control, (score, error) in controls.items():
        if control == "reference" and not reference_available:
            continue
        message = _control_failure(control, score, error, (output_tails or {}).get(control))
        if message:
            failures.append(message)
    return len(failures) == 0, "; ".join(failures)


def _control_failure(
    control: str, score: float | None, error: str | None, tail: str | None = None
) -> str | None:
    """Why one control's result fails the task (``None`` when it passes), with the output tail."""
    label = _CONTROL_LABELS[control]
    if error:
        message = f"{label} error: {error}"
    elif score is None or not math.isfinite(score):
        message = f"{label} returned invalid score {score!r}"
    elif control in ("reference", "alt_valid") and score < 1.0 - SCORE_TOLERANCE:
        message = f"{label} scored {score:.4f} (expected >= 1.0)"
    elif control not in ("reference", "alt_valid") and score > SCORE_TOLERANCE:
        message = f"{label} scored {score:.4f} (expected <= 0.0)"
    else:
        return None
    tail = str(tail or "").strip()
    return f"{message} [verifier output tail: {tail}]" if tail else message


def task_has_reference(task_dir: Path) -> bool:
    """Whether a Harbor task ships a reference solution (``solution/solve.sh``)."""
    return (Path(task_dir) / "solution" / "solve.sh").is_file()


def task_has_alt_valid(task_dir: Path) -> bool:
    """Whether a Harbor task ships an alternative valid solution (``solution/alt_solve.sh``)."""
    return (Path(task_dir) / "solution" / "alt_solve.sh").is_file()


def _run_async(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _extract_scalar_reward(verifier_result: Any) -> tuple[float | None, str | None]:
    rewards = dict(getattr(verifier_result, "rewards", None) or {}) if verifier_result else {}
    if not rewards:
        return None, "verifier produced no reward"
    if "reward" in rewards:
        val = rewards["reward"]
    elif len(rewards) == 1:
        val = next(iter(rewards.values()))
    else:
        return None, f"ambiguous multi-key verifier rewards {sorted(rewards)}"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None, f"non-numeric verifier reward {val!r}"
    if not math.isfinite(num):
        return None, f"non-finite verifier reward {val!r}"
    return num, None


def _controls_for(has_reference: bool, *, has_alt_valid: bool = False) -> tuple[str, ...]:
    base: tuple[str, ...] = CONTROL_NAMES if has_reference else ("noop", "wrong")
    if has_alt_valid:
        return (*base, "alt_valid")
    return base


def _load_task_cfg(task_dir: Path) -> Mapping[str, Any]:
    try:
        with (Path(task_dir) / "task.toml").open("rb") as handle:
            cfg = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    return cfg if isinstance(cfg, Mapping) else {}


def _docker_capacity() -> tuple[int, int]:
    """(CPUs, memory bytes) Docker can use (its VM's limits on Docker Desktop), else the host's."""
    docker = shutil.which("docker")
    if docker is not None:
        try:
            proc = subprocess.run(
                [docker, "info", "--format", "{{.NCPU}} {{.MemTotal}}"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            ncpu_s, mem_s = proc.stdout.split()
            if proc.returncode == 0 and int(ncpu_s) > 0 and int(mem_s) > 0:
                return int(ncpu_s), int(mem_s)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    ncpu = os.cpu_count() or 1
    try:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, AttributeError):
        mem = 4 * 1024**3
    return ncpu, int(mem)


def default_max_concurrent_containers(task_dirs: Sequence[Path]) -> int:
    """How many control trials to run at once on this machine.

    A quarter of Docker's CPUs and half its memory, divided by the largest per-task request in
    ``[environment] cpus`` / ``memory_mb`` (1 CPU and 2 GiB when a task declares none), capped
    at 16 so the Docker daemon and everything else on the machine keep headroom. All trials of
    a batch share one Docker network, so the number of networks Docker can still create does
    not limit it.
    """
    ncpu, mem_bytes = _docker_capacity()
    cpus_per = 1.0
    mem_mb_per = float(_DEFAULT_TRIAL_MEMORY_MB)
    for task_dir in task_dirs:
        env = _load_task_cfg(task_dir).get("environment")
        if not isinstance(env, Mapping):
            continue
        cpus = env.get("cpus")
        mem_mb = env.get("memory_mb")
        if isinstance(cpus, (int, float)) and not isinstance(cpus, bool) and cpus > 0:
            cpus_per = max(cpus_per, float(cpus))
        if isinstance(mem_mb, (int, float)) and not isinstance(mem_mb, bool) and mem_mb > 0:
            mem_mb_per = max(mem_mb_per, float(mem_mb))
    by_cpu = int(ncpu // (4 * cpus_per))
    by_mem = int((mem_bytes * 0.5) // (mem_mb_per * 1024 * 1024))
    return max(1, min(by_cpu, by_mem, _MAX_DEFAULT_CONCURRENCY))


def _verifier_output_tail(trial_dir: Path) -> str:
    """The last ``OUTPUT_TAIL_CHARS`` of the verifier's text output (``test-stdout.txt`` first,
    then any other ``.txt``/``.out``/``.log`` file such as a ``pytest.out``)."""
    vdir = Path(trial_dir) / "verifier"
    if not vdir.is_dir():
        return ""
    files = sorted(
        (
            p
            for p in vdir.iterdir()
            if p.is_file() and p.suffix in {".txt", ".out", ".log"} and p.name not in {"reward.txt"}
        ),
        key=lambda p: (p.name != "test-stdout.txt", p.name),
    )
    parts: list[str] = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if text:
            parts.append(f"[{path.name}] {text}")
    return "\n".join(parts)[-OUTPUT_TAIL_CHARS:]


def _image_content_identity(ref: str) -> str | None:
    """A digest of what an image runs that is the same on every machine, or None if absent.

    Docker's image ID is not portable: its classic image store reports the image's config
    digest and its containerd image store (Docker Desktop's default) the registry's manifest
    digest, so a cache key built from the ID on one machine never matches the other. This
    hashes what both stores report alike: the ordered layer digests (``RootFS.Layers``), the
    settings that change how a container runs (environment, entrypoint, command, working
    directory, user), and the platform. Found identities are kept for the life of the process,
    like :func:`actuator.adapters.trl.harbor_prebake._ensure_pulled` keeps image IDs.
    """
    cached = _CONTENT_IDS.get(ref)
    if cached is not None:
        return cached
    docker = shutil.which("docker")
    if docker is None:
        return None
    proc = subprocess.run(
        [docker, "image", "inspect", ref],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        return None
    try:
        info = json.loads(proc.stdout)[0]
        layers = list(info["RootFS"]["Layers"])
    except (ValueError, LookupError, TypeError):
        return None
    if not layers:
        return None
    config = info.get("Config") if isinstance(info.get("Config"), Mapping) else {}
    payload = {
        "layers": layers,
        "env": sorted(config.get("Env") or []),
        "entrypoint": config.get("Entrypoint"),
        "cmd": config.get("Cmd"),
        "workdir": config.get("WorkingDir") or "",
        "user": config.get("User") or "",
        "platform": [info.get("Os"), info.get("Architecture"), info.get("Variant") or ""],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    identity = "content:" + hashlib.sha256(blob).hexdigest()
    _CONTENT_IDS[ref] = identity
    return identity


def _task_image_identity(task_dir: Path) -> str | None:
    """Content identity of the image a control trial for this task starts from, or None.

    A task naming ``[environment] docker_image`` runs that image (pulled once if missing); a
    task built from its own Dockerfile runs the image Harbor tags ``hb__<environment hash>``
    (None before its first build). Either way the identity is
    :func:`_image_content_identity`, so a result cached on one machine (or shipped as a seed)
    matches on another that runs the same image.
    """
    from actuator.adapters.trl.harbor_prebake import HarnessImageError, _ensure_pulled

    env = _load_task_cfg(task_dir).get("environment")
    docker_image = env.get("docker_image") if isinstance(env, Mapping) else None
    try:
        if isinstance(docker_image, str) and docker_image.strip():
            ref = docker_image.strip()
            _ensure_pulled(ref)
            return _image_content_identity(ref)
        from harbor.environments.definition import environment_content_hash
        from harbor.environments.docker.docker import _sanitize_docker_image_name

        env_hash = environment_content_hash(Path(task_dir) / "environment", docker_image=None)
        return _image_content_identity(_sanitize_docker_image_name(f"hb__{env_hash}"))
    except (HarnessImageError, ImportError, OSError, subprocess.SubprocessError):
        return None


def _prepare_trial(
    task_dir: Path, control: str, staged: Path, trial_name: str, overlay: Path
) -> tuple[Any | None, str | None]:
    """Build the Harbor ``TrialConfig`` for one control (``reference`` | ``noop`` | ``wrong`` | ``alt_valid``).

    ``task_dir`` is the task's isolated copy (:func:`stage_isolated_task`); ``overlay`` is the
    batch's Compose overlay (container hardening and the shared network).
    """
    from harbor.models.trial.config import (
        AgentConfig,
        EnvironmentConfig,
        TaskConfig,
        TrialConfig,
        VerifierConfig,
    )

    effective_task_dir = Path(task_dir)
    if control == "reference":
        if not task_has_reference(effective_task_dir):
            return None, "task has no reference solution (solution/solve.sh)"
        agent_name = "oracle"
    elif control == "noop":
        agent_name = "nop"
    elif control == "wrong":
        dst = staged / "wrong" / trial_name / effective_task_dir.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(effective_task_dir, dst, symlinks=False)
        sol_dir = dst / "solution"
        sol_dir.mkdir(parents=True, exist_ok=True)
        solve_path = sol_dir / "solve.sh"
        solve_path.write_text(_WRONG_CANARY_SCRIPT, encoding="utf-8")
        os.chmod(solve_path, 0o700)
        effective_task_dir = dst
        agent_name = "oracle"
    elif control == "alt_valid":
        if not task_has_alt_valid(effective_task_dir):
            return None, "task has no alternative valid solution (solution/alt_solve.sh)"
        dst = staged / "alt_valid" / trial_name / effective_task_dir.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(effective_task_dir, dst, symlinks=False)
        sol_dir = dst / "solution"
        sol_dir.mkdir(parents=True, exist_ok=True)
        solve_path = sol_dir / "solve.sh"
        shutil.copyfile(sol_dir / "alt_solve.sh", solve_path)
        os.chmod(solve_path, 0o700)
        effective_task_dir = dst
        agent_name = "oracle"
    else:
        return None, f"unknown hygiene control {control!r}"
    return (
        TrialConfig(
            task=TaskConfig(path=effective_task_dir),
            agent=AgentConfig(name=agent_name),
            environment=EnvironmentConfig(
                type="docker",
                delete=True,
                kwargs={"extra_docker_compose": [str(overlay)]},
                override_memory_mb=int(_CONTAINER_LIMITS.memory_mb),
            ),
            verifier=VerifierConfig(),
            trial_name=trial_name,
            trials_dir=staged,
        ),
        None,
    )


def _script_exit_code(trial_dir: Path) -> int | None:
    """The exit code Harbor's oracle agent recorded for a failing reference or canary script."""
    try:
        return int((Path(trial_dir) / "agent" / "exit-code.txt").read_text().strip())
    except (OSError, ValueError):
        return None


async def _run_trial(
    task_dir: Path, control: str, staged: Path, trial_name: str, overlay: Path
) -> ControlResult:
    from harbor.trial.trial import Trial

    trial_dir = staged / trial_name
    trial: Any = None
    try:
        config, error = _prepare_trial(task_dir, control, staged, trial_name, overlay)
        if config is None:
            return ControlResult(score=None, error=error, infra=True)
        trial = await Trial.create(config)
        try:
            verify_trial_network_policy(trial)
        except HarborPolicyUnavailable:
            # This computer's Harbor cannot apply the policy at all: no task can be checked
            # here, so the batch stops rather than set every task aside.
            raise
        except SandboxSecurityError as exc:
            # This task's settings defeat the forced policy: never run it (the task's own fault).
            return ControlResult(score=None, error=str(exc))
        trial_result = await trial.run()
        tail = _verifier_output_tail(trial_dir)
        exc_info = getattr(trial_result, "exception_info", None)
        if exc_info is not None:
            etype = str(getattr(exc_info, "exception_type", "") or "TrialError")
            emsg = str(getattr(exc_info, "exception_message", "") or "")
            message, infra = _trial_error(etype, emsg)
            return ControlResult(score=None, error=message, output_tail=tail, infra=infra)
        # The verifier ran: a missing or unusable reward is the task's own failure.
        score, error = _extract_scalar_reward(getattr(trial_result, "verifier_result", None))
        code = _script_exit_code(trial_dir) if control != "noop" else None
        return ControlResult(
            score=score,
            error=error,
            output_tail=tail,
            transient=code in _TRANSIENT_EXIT_CODES,
        )
    except HarborPolicyUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - a failure to run the control, never a task verdict
        message, infra = _trial_error(type(exc).__name__, str(exc))
        return ControlResult(score=None, error=message, infra=infra)
    finally:
        if trial is not None:
            _close_trial_log(trial)
        shutil.rmtree(trial_dir, ignore_errors=True)


def _close_trial_log(trial: Any) -> None:
    """Close the log file Harbor opened for a trial that will not run (``Trial.run`` closes it
    otherwise)."""
    close = getattr(trial, "_close_logger_handler", None)
    if callable(close):
        with contextlib.suppress(Exception):
            close()


def _trial_error(etype: str, message: str) -> tuple[str, bool]:
    """A short error line, and whether the failure is this computer's (``True``) or the task's.

    Harbor's compose failures lead with the whole command line, so keep what follows it (return
    code and Docker's own words). Only :data:`_TASK_ERROR_TYPES` are the task's.
    """
    cut = message.find("Return code:")
    detail = message[cut:] if cut >= 0 else message
    return f"{etype}: {' '.join(detail.split())[:500]}", etype not in _TASK_ERROR_TYPES


def _clear_harbor_build_locks() -> None:
    """Clear Harbor 0.25's class-level ``DockerEnvironment._image_build_locks``.

    Harbor 0.25 caches ``asyncio.Lock`` objects by environment name without keying by event loop,
    so a second ``asyncio.run()`` batch in the same process (for example, mutant verification after
    4-control hygiene) raises ``RuntimeError: ... is bound to a different event loop``.
    """
    if importlib.util.find_spec("harbor") is None:
        return
    try:
        from harbor.environments.docker.docker import DockerEnvironment
    except Exception:
        return
    locks = getattr(DockerEnvironment, "_image_build_locks", None)
    if isinstance(locks, dict):
        locks.clear()


def _run_native_batch(
    jobs: Sequence[tuple[int, Path, str]],
    *,
    max_concurrent: int,
    on_result: Callable[[int, str, ControlResult], None],
) -> None:
    """Run every ``(task index, task dir, control)`` trial, at most ``max_concurrent`` at once.

    Each task is copied once into the batch's staging folder with Actuator's network policy
    forced (:func:`stage_isolated_task`), and every trial runs with the batch's one Compose
    overlay (rollouts' container hardening, and the batch's one shared Docker network, created
    here). Every container and network the batch made is removed on the way out, on errors,
    Ctrl-C and SIGTERM (a cancelled job) too.
    """
    if not jobs:
        return
    ensure_network_isolation_probe()

    run_id = f"hyg-{secrets.token_hex(6)}"
    staged = stage_trials_dir(run_id)

    async def _all(isolated: Mapping[Path, Path | str], overlay: Path) -> None:
        gate = asyncio.Semaphore(max_concurrent)

        async def _one(n: int, idx: int, task_dir: Path, control: str) -> None:
            async with gate:
                copy = isolated[task_dir]
                if isinstance(copy, str):
                    # The task could not be copied with the forced policy: never run it.
                    result = ControlResult(score=None, error=copy)
                else:
                    result = await _run_trial(
                        copy, control, staged, f"{run_id}-{n:05d}-{control}", overlay
                    )
            on_result(idx, control, result)

        await asyncio.gather(
            *(_one(n, idx, task_dir, control) for n, (idx, task_dir, control) in enumerate(jobs))
        )

    with stop_cleanly_on_sigterm():
        try:
            isolated: dict[Path, Path | str] = {}
            for n, task_dir in enumerate(dict.fromkeys(task_dir for _, task_dir, _ in jobs)):
                try:
                    isolated[task_dir] = stage_isolated_task(
                        task_dir, staged / "tasks" / f"{n:05d}" / task_dir.name
                    )
                except SandboxSecurityError as exc:
                    isolated[task_dir] = str(exc)
            network = create_run_network(run_id)
            overlay = staged / _OVERLAY_NAME
            write_secure_json(
                overlay,
                build_hardened_compose_overlay(
                    _CONTAINER_LIMITS, run_id=run_id, run_network=network
                ),
            )
            _clear_harbor_build_locks()
            _run_async(_all(isolated, overlay))
        finally:
            _clear_harbor_build_locks()
            cleanup_run_containers(run_id, staged)
            shutil.rmtree(staged, ignore_errors=True)


def _run_native_controls(
    tasks: Sequence[Path],
    jobs: Sequence[tuple[int, str]],
    results: dict[tuple[int, str], ControlResult],
    *,
    max_concurrent: int,
    use_cache: bool,
) -> int:
    """Fill ``results`` for ``jobs`` from the cache or by running trials; returns cache hits.

    ``use_cache=False`` is a recheck: every control runs again and its fresh result replaces
    the saved one, so a later run sees the new result."""
    harbor_version = "missing"
    if importlib.util.find_spec("harbor") is not None:
        try:
            harbor_version = importlib.metadata.version("harbor")
        except importlib.metadata.PackageNotFoundError:
            pass
    can_store = harbor_version != "missing" and shutil.which("docker") is not None
    can_reuse = use_cache and can_store

    digests: dict[int, str] = {}
    identities: dict[int, str | None] = {}

    def _key(idx: int, control: str, identity: str) -> str:
        if idx not in digests:
            digests[idx] = hygiene_cache.task_digest(tasks[idx])
        return hygiene_cache.control_key(
            task_digest=digests[idx],
            image_id=identity,
            harbor_version=harbor_version,
            control=control,
            control_impl=_CONTROL_IMPL[control],
            policy=ISOLATION_POLICY,
        )

    pending: list[tuple[int, Path, str]] = []
    keyed: dict[tuple[int, str], tuple[str, str]] = {}
    hits = 0
    for idx, control in jobs:
        if can_store:
            if idx not in identities:
                identities[idx] = _task_image_identity(tasks[idx])
            identity = identities[idx]
            if identity is not None:
                key = _key(idx, control, identity)
                hit = hygiene_cache.lookup(key) if can_reuse else None
                if hit is not None:
                    results[(idx, control)] = hit
                    hits += 1
                    continue
                keyed[(idx, control)] = (key, identity)
        pending.append((idx, tasks[idx], control))

    total = len(pending)
    done = 0
    last_print = 0.0
    if pending:
        print(
            f"actuator: verifier hygiene: running {total} control checks, up to "
            f"{max_concurrent} at a time"
            + (f" ({hits} reused from the hygiene cache)" if hits else ""),
            file=sys.stderr,
            flush=True,
        )
    started = time.monotonic()

    def _on_result(idx: int, control: str, result: ControlResult) -> None:
        nonlocal done, last_print
        results[(idx, control)] = result
        done += 1
        # Errors and failures a busy computer can cause are used for this run only.
        if can_store and result.error is None and not result.transient:
            entry = keyed.get((idx, control))
            if entry is None:
                identity = _task_image_identity(tasks[idx])
                entry = (_key(idx, control, identity), identity) if identity else None
            if entry is not None:
                hygiene_cache.store(
                    entry[0],
                    result,
                    task_id=tasks[idx].name,
                    control=control,
                    image_id=entry[1],
                    harbor_version=harbor_version,
                )
        now = time.monotonic()
        if done == total or now - last_print >= _PROGRESS_EVERY_S:
            last_print = now
            print(
                f"actuator: verifier hygiene: {done}/{total} control checks done "
                f"({now - started:.0f}s)",
                file=sys.stderr,
                flush=True,
            )

    _run_native_batch(pending, max_concurrent=max_concurrent, on_result=_on_result)
    return hits


def run_verifier_hygiene(
    task_dirs: Sequence[Path],
    *,
    dataset: str,
    runner: ControlRunner | None = None,
    out_dir: Path | None = None,
    allow_task_env: Sequence[str] = (),
    min_timeout_sec: float = 10.0,
    max_concurrent_containers: int | None = None,
    use_cache: bool = True,
    include_alt_valid: bool = False,
) -> HygieneReport:
    """Run static + control verifier hygiene across ``task_dirs`` and quarantine failures.

    Tasks without a reference solution run only the ``noop`` and ``wrong`` controls and
    are listed in ``HygieneReport.reference_unavailable_ids``. When ``include_alt_valid=True``
    and a task ships ``solution/alt_solve.sh``, the 4th control (``alt_valid``) is also run
    and required to score ``>= 1.0 - SCORE_TOLERANCE``. A task is quarantined only on
    evidence about the task (a control's score, its verifier's missing reward, or its own code
    running past its declared time); a control that failed on this computer (Docker, networks,
    image pulls, containers that would not start) leaves the task in ``unchecked``, neither
    passed nor quarantined, and is never cached, so the next run checks it again. The native
    Harbor runner runs up to ``max_concurrent_containers`` trials at once (default:
    :func:`default_max_concurrent_containers`) and reuses scored results from
    :mod:`actuator.harness.hygiene_cache`; ``use_cache=False`` (a step's ``cache: false``) runs
    every check again and saves the fresh results over the old ones. A score a busy computer
    can cause (the reference killed or timed out) is used but never saved. A task that declares
    internet access is quarantined without running. An injected ``runner`` runs sequentially, is
    never cached, and its errors count as the task's. Writes ``quarantined.json`` with ``0600``
    permissions under ``out_dir`` when supplied.
    """
    tasks = [Path(raw) for raw in task_dirs]
    if max_concurrent_containers is not None and (
        isinstance(max_concurrent_containers, bool)
        or not isinstance(max_concurrent_containers, int)
        or max_concurrent_containers < 1
    ):
        raise ActuatorRefusal(
            f"verifier_hygiene max_concurrent_containers must be a whole number of at least 1, "
            f"got {max_concurrent_containers!r}. Nothing was run.",
            code="invalid_config",
        )

    has_reference = [task_has_reference(t) for t in tasks]
    has_alt_valid = [bool(include_alt_valid and task_has_alt_valid(t)) for t in tasks]
    static_issues = [
        audit_task_static(t, allow_task_env=allow_task_env, min_timeout_sec=min_timeout_sec)
        for t in tasks
    ]
    checkable = [idx for idx in range(len(tasks)) if not static_issues[idx]]

    results: dict[tuple[int, str], ControlResult] = {}
    concurrency = 1
    hits = 0
    if runner is not None:
        for idx in checkable:
            for ctrl in _controls_for(has_reference[idx], has_alt_valid=has_alt_valid[idx]):
                score, error = runner(tasks[idx], ctrl)
                results[(idx, ctrl)] = ControlResult(score=score, error=error)
    else:
        native_jobs = [
            (idx, ctrl)
            for idx in checkable
            for ctrl in _controls_for(has_reference[idx], has_alt_valid=has_alt_valid[idx])
        ]
        if native_jobs:
            missing = None
            if shutil.which("docker") is None:
                missing = "the docker command is not installed or not on PATH"
            elif importlib.util.find_spec("harbor") is None:
                missing = (
                    "the harbor package is not installed (pip install 'actuator-train[harbor]')"
                )
            if missing is not None:
                raise ActuatorRefusal(
                    f"Verifier hygiene runs each task's checks in Docker, but {missing}. "
                    "No task was checked or set aside.",
                    code="hygiene_unavailable",
                )
            # The one platform rule, before any task image is pulled or container started.
            _refuse_container_runs()
            concurrency = max_concurrent_containers or default_max_concurrent_containers(
                [tasks[idx] for idx in dict.fromkeys(idx for idx, _ in native_jobs)]
            )
            hits = _run_native_controls(
                tasks, native_jobs, results, max_concurrent=concurrency, use_cache=use_cache
            )

    passed_ids: list[str] = []
    passed_statuses: list[HygieneTaskStatus] = []
    quarantined: list[HygieneTaskStatus] = []
    unchecked: list[HygieneTaskStatus] = []
    reference_unavailable: list[str] = []
    for idx, task_dir in enumerate(tasks):
        task_id = task_dir.name
        if not has_reference[idx]:
            reference_unavailable.append(task_id)
        if static_issues[idx]:
            quarantined.append(
                HygieneTaskStatus(
                    task_id=task_id,
                    passed=False,
                    reason="static audit failed: " + "; ".join(static_issues[idx]),
                    reference_available=has_reference[idx],
                    alt_valid_available=has_alt_valid[idx],
                )
            )
            continue
        not_run = ControlResult(score=None, error="the check did not run", infra=True)
        res = {
            c: results.get((idx, c), not_run)
            for c in _controls_for(has_reference[idx], has_alt_valid=has_alt_valid[idx])
        }
        failures = [
            msg
            for c, r in res.items()
            if not r.infra and (msg := _control_failure(c, r.score, r.error, r.output_tail))
        ]
        host = [f"{_CONTROL_LABELS[c]}: {r.error}" for c, r in res.items() if r.infra]
        status = HygieneTaskStatus(
            task_id=task_id,
            passed=False,
            reference_score=res["reference"].score if "reference" in res else None,
            noop_score=res["noop"].score,
            wrong_score=res["wrong"].score,
            reason="",
            reference_available=has_reference[idx],
            alt_valid_score=res["alt_valid"].score if "alt_valid" in res else None,
            alt_valid_available=has_alt_valid[idx],
        )
        if failures:
            reason = "; ".join(failures)
            if host:
                reason += "; not checked on this computer: " + "; ".join(host)
            quarantined.append(replace(status, reason=reason))
        elif host:
            unchecked.append(
                replace(status, reason="could not be checked on this computer: " + "; ".join(host))
            )
        else:
            passed_ids.append(task_id)
            passed_statuses.append(replace(status, passed=True))

    report = HygieneReport(
        dataset=dataset,
        passed_task_ids=tuple(passed_ids),
        quarantined=tuple(quarantined),
        checked_at=datetime.now(UTC).isoformat(),
        reference_unavailable_ids=tuple(reference_unavailable),
        checks_total=len(results),
        checks_cached=hits,
        max_concurrent_containers=concurrency,
        unchecked=tuple(unchecked),
        checks_infra_failed=sum(1 for r in results.values() if r.infra),
        passed=tuple(passed_statuses),
    )
    if out_dir is not None:
        write_secure_json(Path(out_dir) / "quarantined.json", report.to_dict())
    return report

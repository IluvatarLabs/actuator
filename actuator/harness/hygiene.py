"""Check every task's own verifier before anything is spent on it, and set the faulty ones aside.

It must score its reference solution 1, and doing nothing or something useless 0. Each control is a
Harbor trial in local Docker with no network; ``hygiene_seeds/`` holds the preset task set's scores."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import gzip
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
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.adapters.trl._grpo_shared import run_async
from actuator.adapters.trl import harbor_openenv as harbor
from actuator.errors import ActuatorRefusal
from actuator.harness._traces_records import as_number
from actuator.harness import contracts
from actuator.harness.task_sets import cache_folder, task_internet_reason
from actuator.io.atomic import atomic_write_json, read_json
from actuator.proxy.dialects import as_map
from actuator.recipes.hardware import host_memory
from actuator.runtime import docker
from actuator.runtime._process import stops_on_sigterm

SCORE_TOLERANCE = 1e-6
_SEEDS = Path(__file__).with_name("hygiene_seeds")
_ENTRY_SCHEMA = "actuator.hygiene-control/v2"
_SEED_SCHEMA = "actuator.hygiene-seed/v2"
_MOST_AT_ONCE = 16
_TRIAL_MEMORY_MB = 2048
_PROGRESS_SECONDS = 30.0
_OUTPUT_TAIL_CHARS = 1200
# The limits a rollout gets by default, so a reference that needs more fails here first.
_CONTAINER_LIMITS = contracts.HarnessTarget(name="verifier-hygiene", dataset="")
_OVERLAY_NAME = "actuator-hardening-hygiene.json"  # runtime.launch finds a killed run's
# A timeout, or a script the kernel killed: a busy computer can cause it, so it is never cached.
_BUSY_EXIT_CODES = (124, 137, 143)
# The only Harbor errors that say something about the task. Every other one is this computer's.
_TASK_ERRORS = re.compile(
    "(?:Agent|Verifier)TimeoutError|RewardFile(?:NotFound|Empty)Error|VerifierOutputParseError"
)
_PATH_ASSIGNMENT = re.compile(r"^(?:export\s+)?PATH\s*=\s*(.+)$")
_NOT_PORTABLE = (
    (re.compile(r"/[U]sers/[^/\s\"']+"), "hardcoded macOS user home path"),
    (re.compile(r"/opt/homebrew/"), "hardcoded macOS /opt/homebrew path"),
    (re.compile(r"[A-Za-z]:\\\\"), "hardcoded Windows drive path"),
    (
        re.compile(r"/[h]ome/[^/\s\"']+/(?:miniconda|anaconda|micromamba|venv|\.pyenv)\b"),
        "hardcoded developer home environment path",
    ),
)
_WRONG_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail
mkdir -p /tmp
printf 'actuator-wrong-canary-sentinel\\n' > /tmp/.actuator_wrong_canary
exit 0
"""
_WRONG_VERSION = f"canary-{hashlib.sha256(_WRONG_SCRIPT.encode()).hexdigest()[:16]}"
# Each control: what reports call it, whether it must pass, and its version, for the cache.
CONTROLS = {
    "reference": ("reference control", True, "harbor-oracle"),
    "noop": ("noop control", False, "harbor-nop"),
    "wrong": ("wrong canary", False, _WRONG_VERSION),
    "alt_valid": ("alternative valid solution", True, "alt-solve-sh"),
}
SOLUTIONS = {"reference": "solution/solve.sh", "alt_valid": "solution/alt_solve.sh"}

ControlRunner = Callable[[Path, str], tuple[float | None, str | None]]
Job = tuple[Path, str]


@dataclass(frozen=True)
class ControlResult:
    score: float | None = None
    error: str | None = None
    output_tail: str = ""
    infra: bool = False
    transient: bool = False


def _script_issues(script: Path, name: str) -> list[str]:
    try:
        lines = script.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return [f"{name}: unreadable script ({exc})"]
    issues: list[str] = []
    for number, line in enumerate(map(str.strip, lines), 1):
        if line.startswith("#"):
            continue
        issues += [f"{name}:{number}: {what}" for rule, what in _NOT_PORTABLE if rule.search(line)]
        path = _PATH_ASSIGNMENT.match(line)
        if path and not re.search(r"\$PATH|\$\{PATH\}|/usr/bin.*/bin|/bin.*/usr/bin", path[1]):
            why = "overwrites PATH without preserving $PATH or standard /usr/bin:/bin"
            issues.append(f"{name}:{number}: {why}")
    return issues


def audit_task_static(
    task_dir: Path, *, allow_task_env: Sequence[str] = (), min_timeout_sec: float = 10.0
) -> list[str]:
    if not task_dir.is_dir():
        return [f"task directory missing or not a directory: {task_dir}"]
    issues: list[str] = []
    config: Mapping[str, Any] = {}
    try:
        config = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    except FileNotFoundError:
        issues.append("missing task.toml")
    except (OSError, ValueError) as exc:
        issues.append(f"invalid task.toml ({exc})")
    tests = task_dir / "tests"
    if not tests.is_dir():
        issues.append("missing tests/ directory")
    elif not any(path.is_file() and path.name[0] != "." for path in tests.rglob("*")):
        issues.append("tests/ directory contains no verifier test files")
    elif (tests / "test.sh").is_file() and not (tests / "test.sh").stat().st_size:
        issues.append("tests/test.sh is empty")
    limit = as_map(config.get("verifier")).get("timeout_sec", min_timeout_sec)
    if not contracts.finite(limit) or limit < min_timeout_sec:
        least = f"minimum margin ({min_timeout_sec}s)"
        issues.append(f"verifier timeout_sec={limit!r} is below {least}")
    limit = as_map(config.get("agent")).get("timeout_sec", 1)
    if not contracts.finite(limit) or limit <= 0:
        issues.append(f"agent timeout_sec={limit!r} must be a positive finite number")
    for script in (*sorted(tests.glob("*.sh")), *(task_dir / name for name in SOLUTIONS.values())):
        if script.is_file():
            issues += _script_issues(script, script.relative_to(task_dir).as_posix())
    internet = task_internet_reason(config)
    if internet:
        issues.append(
            f"declares internet access ({internet}); harness rollouts run every task with no "
            "internet access, so it is left out"
        )
    return issues + harbor.sanitize_compose_and_task(task_dir, allow_task_env=allow_task_env)


def default_max_concurrent_containers(task_dirs: Sequence[Path]) -> int:
    told = docker.docker("info", "--format", "{{.NCPU}} {{.MemTotal}}", timeout=30)
    limits = told.stdout.split() if told is not None and told.returncode == 0 else []
    if len(limits) != 2 or not all(limit.isdigit() and int(limit) for limit in limits):
        # Docker did not say, so go by this computer.
        limits = [os.cpu_count() or 1, host_memory() or 0]
    asked = [as_map(contracts.read_task_toml(task).get("environment")) for task in task_dirs]

    def most(name: str, least: float) -> float:
        return max([least, *(task[name] for task in asked if contracts.finite(task.get(name)))])

    by_cpu = int(limits[0]) // (4 * most("cpus", 1.0))
    by_memory = int(limits[1]) / 2 // (most("memory_mb", _TRIAL_MEMORY_MB) * 1024**2)
    return max(1, min(int(by_cpu), int(by_memory), _MOST_AT_ONCE))


@functools.cache
def _image_content(image: str) -> str:
    info = as_map(docker.inspect("image", image, timeout=60))
    layers = as_map(info.get("RootFS")).get("Layers")
    if not layers:
        raise LookupError(image)
    cfg = as_map(info.get("Config"))
    runs = {
        "layers": list(layers),
        "env": sorted(cfg.get("Env") or []),
        "entrypoint": cfg.get("Entrypoint"),
        "cmd": cfg.get("Cmd"),
        "workdir": cfg.get("WorkingDir") or "",
        "user": cfg.get("User") or "",
        "platform": [info.get("Os"), info.get("Architecture"), info.get("Variant") or ""],
    }
    text = json.dumps(runs, sort_keys=True, separators=(",", ":"))
    return "content:" + hashlib.sha256(text.encode()).hexdigest()


def _task_image(task: Path) -> str | None:
    from actuator.adapters.trl.harbor_prebake import HarnessImageError, _ensure_pulled

    image = as_map(contracts.read_task_toml(task).get("environment")).get("docker_image")
    try:
        if isinstance(image, str) and image.strip():
            image = image.strip()
            _ensure_pulled(image)
        else:
            from harbor.environments.definition import environment_content_hash
            from harbor.environments.docker.docker import _sanitize_docker_image_name

            built = environment_content_hash(task / "environment", docker_image=None)
            image = _sanitize_docker_image_name(f"hb__{built}")
        return _image_content(image)
    except (HarnessImageError, ImportError, LookupError, OSError, subprocess.SubprocessError):
        return None


@functools.cache
def _seeds() -> dict[str, Any]:
    entries: dict[str, Any] = {}
    for path in sorted(_SEEDS.glob("*.json.gz")):
        pack = json.loads(gzip.decompress(path.read_bytes()))
        if pack["schema"] == _SEED_SCHEMA:
            entries.update(pack["entries"])
    return entries


class _ScoreCache:
    def __init__(self) -> None:
        self._harbor = importlib.metadata.version("harbor")
        self._images: dict[Path, str | None] = {}
        self._digests: dict[Path, str] = {}

    def _file(self, job: Job) -> Path | None:
        task, control = job
        if self._images[task] is None:
            return None
        if task not in self._digests:
            digest = hashlib.sha256()
            for path in sorted(p for p in task.rglob("*") if p.is_file()):
                digest.update(path.relative_to(task).as_posix().encode() + b"\0")
                digest.update(hashlib.sha256(path.read_bytes()).digest())
            self._digests[task] = digest.hexdigest()
        parts = {
            "schema": _ENTRY_SCHEMA,
            "task": self._digests[task],
            "image": self._images[task],
            "harbor": self._harbor,
            "control": control,
            "impl": CONTROLS[control][2],
            "policy": harbor.ISOLATION_POLICY,
        }
        key = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
        return cache_folder("hygiene") / key[:2] / f"{key}.json"

    def find(self, job: Job) -> ControlResult | None:
        if job[0] not in self._images:
            self._images[job[0]] = _task_image(job[0])
        path = self._file(job)
        if not path:
            return None
        saved = read_json(path) or {}
        if saved.get("schema") != _ENTRY_SCHEMA:
            saved = _seeds().get(path.stem) or {}
        if not contracts.finite(saved.get("score")):
            return None
        return ControlResult(float(saved["score"]), output_tail=saved.get("output_tail") or "")

    def keep(self, job: Job, result: ControlResult) -> None:
        if result.error or result.transient or result.score is None:
            return
        self._images[job[0]] = self._images.get(job[0]) or _task_image(job[0])
        path = self._file(job)
        if path:
            entry = {
                "schema": _ENTRY_SCHEMA,
                "score": result.score,
                "output_tail": result.output_tail,
            }
            atomic_write_json(path, entry, mode=0o600, dir_mode=0o700, sort_keys=True)


def _trial_failed(kind: str, message: str, tail: str = "") -> ControlResult:
    message = message[max(0, message.find("Return code:")) :]
    why = f"{kind}: {' '.join(message.split())[:500]}"
    return ControlResult(error=why, output_tail=tail, infra=not _TASK_ERRORS.fullmatch(kind))


async def _run_trial(task: Path, control: str, staged: Path, name: str) -> ControlResult:
    from harbor.models.trial import config as trials
    from harbor.trial.trial import Trial

    trial_dir = staged / name
    trial: Any = None
    try:
        run_task = task
        if control in ("wrong", "alt_valid"):
            run_task = staged / "variants" / name / control / task.name
            shutil.copytree(task, run_task)
            sol = run_task / SOLUTIONS["reference"]
            sol.parent.mkdir(exist_ok=True)
            if control == "wrong":
                sol.write_text(_WRONG_SCRIPT, encoding="utf-8")
            else:
                shutil.copyfile(run_task / SOLUTIONS["alt_valid"], sol)
            sol.chmod(0o700)
        config = trials.TrialConfig(
            task=trials.TaskConfig(path=run_task),
            agent=trials.AgentConfig(name="nop" if control == "noop" else "oracle"),
            environment=trials.EnvironmentConfig(
                type="docker",
                delete=True,
                kwargs={"extra_docker_compose": [str(staged / _OVERLAY_NAME)]},
                override_memory_mb=_CONTAINER_LIMITS.memory_mb,
            ),
            verifier=trials.VerifierConfig(),
            trial_name=name,
            trials_dir=staged,
        )
        with harbor.scrub_host_llm_env():
            trial = await Trial.create(config)
            harbor.verify_trial_network_policy(trial)
            ran = await trial.run()
        logs = [
            p
            for p in (trial_dir / "verifier").glob("*.*")
            if p.suffix in (".txt", ".out", ".log") and p.name != "reward.txt"
        ]
        parts: list[str] = []
        for path in sorted(logs, key=lambda p: (p.name != "test-stdout.txt", p.name)):
            with contextlib.suppress(OSError):
                text = path.read_text(encoding="utf-8", errors="replace").strip()
                parts += [f"[{path.name}] {text}"] if text else []
        tail = "\n".join(parts)[-_OUTPUT_TAIL_CHARS:]
        if ran.exception_info is not None:
            failed = ran.exception_info
            return _trial_failed(failed.exception_type, failed.exception_message, tail)
        rewards = dict(getattr(ran.verifier_result, "rewards", None) or {})
        score: float | None = None
        error: str | None = None
        if not rewards:
            error = "verifier produced no reward"
        elif "reward" not in rewards and len(rewards) > 1:
            error = f"ambiguous multi-key verifier rewards {sorted(rewards)}"
        else:
            given = rewards.get("reward", next(iter(rewards.values())))
            num = as_number(given)
            if contracts.finite(num):
                score = num
            else:
                error = (
                    f"{'non-numeric' if num is None else 'non-finite'} verifier reward {given!r}"
                )
        busy = False
        with contextlib.suppress(OSError, ValueError):
            code = int((trial_dir / "agent" / "exit-code.txt").read_text())
            busy = control != "noop" and code in _BUSY_EXIT_CODES
        return ControlResult(score, error, tail, transient=busy)
    except harbor.HarborPolicyUnavailable:
        raise
    except harbor.SandboxSecurityError as exc:
        return ControlResult(error=str(exc))
    except Exception as exc:
        return _trial_failed(type(exc).__name__, str(exc))
    finally:
        close = getattr(trial, "_close_logger_handler", None)
        if close:
            close()
        shutil.rmtree(trial_dir, ignore_errors=True)


def run_control_trials(
    jobs: Sequence[Job],
    *,
    max_concurrent: int,
    on_result: Callable[[Job, ControlResult], None] = lambda _job, _result: None,
) -> dict[Job, ControlResult]:
    from harbor.environments.docker.docker import DockerEnvironment

    results = {}
    if not jobs:
        return results
    harbor.ensure_network_isolation_probe()
    run_id = f"hyg-{secrets.token_hex(6)}"
    staged = harbor.stage_trials_dir(run_id)
    isolated = {}

    async def run_all() -> None:
        slots = asyncio.Semaphore(max_concurrent)

        async def run_one(number: int, job: Job) -> None:
            copy = isolated[job[0]]
            async with slots:
                if isinstance(copy, str):
                    results[job] = ControlResult(error=copy)
                else:
                    name = f"{run_id}-{number:05d}-{job[1]}"
                    results[job] = await _run_trial(copy, job[1], staged, name)
            on_result(job, results[job])

        await asyncio.gather(*(run_one(n, job) for n, job in enumerate(jobs)))

    with stops_on_sigterm():
        try:
            for number, task in enumerate(dict.fromkeys(task for task, _ in jobs)):
                try:
                    copy = staged / "tasks" / f"{number:05d}" / task.name
                    isolated[task] = harbor.stage_isolated_task(task, copy)
                except harbor.SandboxSecurityError as exc:
                    isolated[task] = str(exc)
            network = harbor.create_run_network(run_id)
            overlay = harbor.build_hardened_compose_overlay(
                _CONTAINER_LIMITS, run_id=run_id, run_network=network
            )
            atomic_write_json(staged / _OVERLAY_NAME, overlay, mode=0o600)
            getattr(DockerEnvironment, "_image_build_locks", {}).clear()
            run_async(run_all())
        finally:
            getattr(DockerEnvironment, "_image_build_locks", {}).clear()
            harbor.cleanup_run_containers(run_id, staged)
            shutil.rmtree(staged, ignore_errors=True)
    return results


def _score_in_docker(
    jobs: Sequence[Job], *, max_concurrent: int, use_cache: bool
) -> tuple[dict[Job, ControlResult], int]:
    cache = _ScoreCache()
    known: dict[Job, ControlResult] = {}
    if use_cache:
        for job in jobs:
            found = cache.find(job)
            if found is not None:
                known[job] = found
    to_run = [job for job in jobs if job not in known]
    started = time.monotonic()
    said_at = -math.inf
    done = 0

    def say(message: str) -> None:
        print(f"actuator: verifier hygiene: {message}", file=sys.stderr, flush=True)

    def on_result(job: Job, result: ControlResult) -> None:
        nonlocal said_at, done
        cache.keep(job, result)
        now = time.monotonic()
        done += 1
        if done == len(to_run) or now - said_at >= _PROGRESS_SECONDS:
            said_at = now
            say(f"{done}/{len(to_run)} control checks done ({now - started:.0f}s)")

    if to_run:
        reused = f" ({len(known)} reused from the hygiene cache)" if known else ""
        say(f"running {len(to_run)} control checks, up to {max_concurrent} at a time{reused}")
    ran = run_control_trials(to_run, max_concurrent=max_concurrent, on_result=on_result)
    return {**known, **ran}, len(known)


def _judge(issues: Sequence[str], results: Mapping[str, ControlResult]) -> tuple[str, str]:
    if issues:
        return "quarantined", "static audit failed: " + "; ".join(issues)
    failed: list[str] = []
    not_run: list[str] = []
    for name, result in results.items():
        label, must_pass, _ = CONTROLS[name]
        score = result.score
        tail = result.output_tail.strip()
        if result.infra:
            not_run.append(f"{label}: {result.error}")
            continue
        if result.error:
            why = f"error: {result.error}"
        elif not contracts.finite(score):
            why = f"returned invalid score {score!r}"
        elif must_pass and score < 1 - SCORE_TOLERANCE:
            why = f"scored {score:.4f} (expected >= 1.0)"
        elif not must_pass and score > SCORE_TOLERANCE:
            why = f"scored {score:.4f} (expected <= 0.0)"
        else:
            continue
        shown = f" [verifier output tail: {tail}]" if tail else ""
        failed.append(f"{label} {why}{shown}")
    unknown = f"checked on this computer: {'; '.join(not_run)}"
    if failed:
        return "quarantined", "; ".join([*failed, *([f"not {unknown}"] if not_run else [])])
    return ("unchecked", f"could not be {unknown}") if not_run else ("passed", "")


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
) -> contracts.HygieneReport:
    """Sort tasks into passed, quarantined, and those this computer could not check."""
    most = max_concurrent_containers
    if most is not None and (isinstance(most, bool) or not isinstance(most, int) or most < 1):
        raise ActuatorRefusal(
            "verifier_hygiene max_concurrent_containers must be a whole number of at least 1, "
            f"got {most!r}. Nothing was run.",
            code="invalid_config",
        )
    tasks = [Path(path) for path in task_dirs]
    issues = {}
    controls = {}
    for task in tasks:
        issues[task] = audit_task_static(
            task, allow_task_env=allow_task_env, min_timeout_sec=min_timeout_sec
        )
        has = {name: (task / file).is_file() for name, file in SOLUTIONS.items()}
        has["alt_valid"] = has["alt_valid"] and include_alt_valid
        controls[task] = tuple(name for name in CONTROLS if has.get(name, True))
    jobs = [(task, name) for task in tasks if not issues[task] for name in controls[task]]
    at_once = 1
    reused = 0
    if jobs and runner is None:
        missing = ""
        if shutil.which("docker") is None:
            missing = "the docker command is not installed or not on PATH"
        elif importlib.util.find_spec("harbor") is None:
            missing = "the harbor package is not installed (pip install 'actuator-train[harbor]')"
        if missing:
            raise ActuatorRefusal(
                f"Verifier hygiene runs each task's checks in Docker, but {missing}. No task was "
                "checked or set aside.",
                code="hygiene_unavailable",
            )
        harbor._refuse_container_runs()
        at_once = most or default_max_concurrent_containers(list(dict(jobs)))
        results, reused = _score_in_docker(jobs, max_concurrent=at_once, use_cache=use_cache)
    else:
        results = {job: ControlResult(*runner(*job)) for job in jobs}
    groups = {"passed": [], "quarantined": [], "unchecked": []}
    for task in tasks:
        found = {name: results[task, name] for name in controls[task] if not issues[task]}
        group, reason = _judge(issues[task], found)
        groups[group].append(
            contracts.HygieneTaskStatus(
                task_id=task.name,
                passed=group == "passed",
                reason=reason,
                reference_available="reference" in controls[task],
                alt_valid_available="alt_valid" in controls[task],
                **{f"{name}_score": result.score for name, result in found.items()},
            )
        )
    report = contracts.HygieneReport(
        dataset=dataset,
        passed_task_ids=tuple(status.task_id for status in groups["passed"]),
        checked_at=datetime.now(UTC).isoformat(),
        reference_unavailable_ids=tuple(
            task.name for task in tasks if "reference" not in controls[task]
        ),
        checks_total=len(results),
        checks_cached=reused,
        max_concurrent_containers=at_once,
        checks_infra_failed=sum(result.infra for result in results.values()),
        **{name: tuple(statuses) for name, statuses in groups.items()},
    )
    if out_dir is not None:
        atomic_write_json(Path(out_dir) / "quarantined.json", report.to_dict(), mode=0o600)
    return report

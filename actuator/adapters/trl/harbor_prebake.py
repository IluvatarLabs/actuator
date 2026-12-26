"""Task images with an agent harness installed ahead of time, so that rollouts run offline."""

from __future__ import annotations

import asyncio
import difflib
import functools
import hashlib
import importlib.metadata
import json
import logging
import re
import secrets
import shutil
import sys
import threading
import tomllib
from pathlib import Path
from typing import Any, NamedTuple

from actuator.adapters.trl._grpo_shared import run_async
from actuator.adapters.trl._harbor_sandbox import (
    TASK_CAP_DROP,
    _refuse_container_runs,
    cleanup_run_containers,
    docker_said,
    ensure_network_isolation_probe,
    environment_links,
    scrub_host_llm_env,
    stage_trials_dir,
    write_secure_json,
)
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import HARNESS_VERSION_RE
from actuator.io.safe_tree import sha256_file
from actuator.runtime.docker import inspect as docker_inspect

logger = logging.getLogger(__name__)
IMAGE_REPOSITORY = "actuator-harness"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
_RELEASE = re.compile(r"[0-9]+(?:\.[0-9]+)+(?:[-+][A-Za-z0-9.-]+)?")
_SYSTEM_HOSTS = (
    "deb.debian.org",
    "security.debian.org",
    "archive.ubuntu.com",
    "*.archive.ubuntu.com",
    "security.ubuntu.com",
    "ports.ubuntu.com",
    "dl-cdn.alpinelinux.org",
    "github.com",
    "codeload.github.com",
    "raw.githubusercontent.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
)
_NODE_HOSTS = ("nodejs.org", "registry.npmjs.org")
_PYTHON_HOSTS = ("pypi.org", "files.pythonhosted.org", "astral.sh")
_LANGUAGE_HOSTS = {
    "pi": _NODE_HOSTS,
    "opencode": _NODE_HOSTS,
    "codex": _NODE_HOSTS,
    "hermes": _PYTHON_HOSTS,
}
_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}
_checked: set[str] = set()  # the images this process built or tested


class HarnessImageError(ActuatorRefusal):
    """A harness could not be pre-installed into, or verified in, a task image."""


class HarnessImage(NamedTuple):
    harness: str
    version: str
    image: str
    base_image: str
    base_image_id: str
    agent_class: str
    built: bool

    def to_dict(self) -> dict[str, Any]:
        return {**self._asdict(), "built_this_run": self.built}


class _TaskImage(NamedTuple):
    """What a task's container starts from: an image, or the ``environment/`` it is built from."""

    name: str
    id: str
    build: Path | None
    workdir: str | None
    user: str | None


def bake_hosts(harness: str) -> tuple[str, ...]:
    """The hosts an install may reach."""
    return (*_SYSTEM_HOSTS, *_LANGUAGE_HOSTS.get(harness, (*_NODE_HOSTS, *_PYTHON_HOSTS)))


def harness_install_class(harness: str) -> tuple[type, str] | None:
    """The Harbor agent that installs ``harness`` in a container; ``None`` if it runs outside one."""
    from harbor.agents.factory import AgentFactory
    from harbor.agents.installed.base import BaseInstalledAgent
    from harbor.models.agent.name import AgentName
    from harbor.utils.import_path import import_class
    from openenv.harbor import seams

    try:
        seam = seams.get(harness)
        if seam.host_side:
            return None
        if seam.import_path:
            agent = import_class(seam.import_path, label="agent")
        else:
            agent = AgentFactory.get_agent_class(AgentName(harness))
    except (KeyError, ValueError):
        close = difflib.get_close_matches(harness, seams.SEAMS, n=1)
        hint = f" Did you mean {close[0]!r}?" if close else ""
        why = f"Actuator knows no agent harness called {harness!r}.{hint}"
        raise HarnessImageError(why) from None
    if not (isinstance(agent, type) and issubclass(agent, BaseInstalledAgent)):
        return None
    return agent, seam.import_path or harness


def prebaked_harness_name(harness: str, version: str) -> str:
    """The import path Harbor loads the already installed harness from (see ``__getattr__``)."""
    if not (_NAME.fullmatch(harness) and HARNESS_VERSION_RE.fullmatch(version)):
        raise HarnessImageError(f"invalid harness/version ({harness!r}, {version!r})")
    return f"{__name__}:Prebaked__{harness}__{version}"


def _version_seen(agent: Any, printed: str, version: str) -> tuple[bool, str]:
    """Whether a harness's version command printed ``version``, and the release it printed."""
    printed = printed.strip()
    try:
        parsed = str(agent.parse_version(printed)).strip() if printed else ""
    except Exception as exc:  # each harness parses its own output, and any of them may fail
        logger.debug("%s could not parse its version: %s", type(agent).__name__, exc)
        parsed = ""
    releases = _RELEASE.findall(printed)
    seen = parsed or (releases[-1] if releases else printed[:80])
    return parsed == version or version in releases, seen


@functools.cache
def _agent_class(name: str, harness: str, version: str, installs: bool) -> type:
    """``harness`` pinned to ``version``: one that installs it, or one that finds it installed."""
    found = harness_install_class(harness)
    if found is None:
        raise AttributeError(f"{harness!r} does not install into a container")
    base = found[0]

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        base.__init__(self, *args, **{**kwargs, "version": version})

    async def check(self: Any, environment: Any) -> None:
        if installs:
            await base.setup(self, environment)
        command = self.get_version_command()
        if not command:
            raise RuntimeError(f"Harness {harness!r} has no version command.")
        done = await environment.exec(command=command)
        right, seen = _version_seen(self, done.stdout or "", version)
        if done.return_code != 0 or not right:
            raise RuntimeError(
                f"Harness {harness} {version} not ready (saw {seen or 'nothing'!r})."
            )

    step = "setup" if installs else "install"
    return type(name, (base,), {"__init__": __init__, "__module__": __name__, step: check})


def __getattr__(name: str) -> type:
    kind, _, pinned = name.partition("__")
    harness, _, version = pinned.rpartition("__")
    if kind not in ("Prebaked", "Bake") or not harness:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return _agent_class(name, harness, version, kind == "Bake")


def _docker(what: str, *args: str, timeout: float) -> str:
    """What ``docker *args`` printed; refused with ``what`` failed when it did not work."""
    done, said = docker_said(*args, timeout=timeout)
    if not done:
        raise HarnessImageError(f"{what}: {said[-400:]}")
    return said


def _image_id(ref: str) -> str | None:
    if shutil.which("docker") is None:
        raise HarnessImageError("Docker is not on PATH.")
    return (docker_inspect("image", ref) or {}).get("Id") or None


@functools.cache
def _ensure_pulled(ref: str) -> str:
    """The ID of image ``ref``, pulled if this machine does not hold it."""
    found = _image_id(ref)
    if found is None:
        print(f"actuator: pulling task image {ref} ...", file=sys.stderr)
        _docker(f"Could not pull {ref!r}", "pull", ref, timeout=3600)
        found = _image_id(ref)
    if found is None:
        raise HarnessImageError(f"Could not pull {ref!r}.")
    return found


def _task_image(task_dir: Path) -> _TaskImage:
    try:
        config = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise HarnessImageError(f"Cannot read task.toml: {exc}") from None
    environment = config.get("environment") or {}
    if str(environment.get("os") or "linux").strip().lower() != "linux":
        raise HarnessImageError(f"Task {task_dir.name!r} requires Linux container.")
    workdir = str(environment.get("workdir") or "") or None
    asked = (config.get("agent") or {}).get("user")
    user = None if asked is None else str(asked).strip() or None
    image = str(environment.get("docker_image") or "").strip()
    if image:
        return _TaskImage(image, _ensure_pulled(image), None, workdir, user)
    folder = task_dir / "environment"
    if not (folder / "Dockerfile").is_file():
        raise HarnessImageError(f"Task {task_dir.name!r} has no docker_image or Dockerfile.")
    if environment_links(task_dir):
        raise HarnessImageError("Task environment/ holds symlinks.")
    tree = hashlib.sha256()
    for file in sorted(path for path in folder.rglob("*") if path.is_file()):
        tree.update(f"{file.relative_to(folder).as_posix()}\0{sha256_file(file)}\n".encode())
    digest = tree.hexdigest()
    return _TaskImage(f"dockerfile:{digest[:16]}", f"tree:{digest}", folder, workdir, user)


def _trial_config(
    harness: str, version: str, *, bake: str, key: str, work: Path, base: _TaskImage, env: dict
) -> Any:
    import toml
    from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, TrialConfig
    from openenv.harbor import seams

    task = work / "task" / "actuator-harness-install"
    (task / "tests").mkdir(parents=True)
    (task / "environment").mkdir()
    environment = {
        "os": "linux",
        "network_mode": "allowlist",
        "allowed_hosts": list(bake_hosts(harness)),
    }
    if base.workdir:
        environment["workdir"] = base.workdir
    if base.build is None:
        environment["docker_image"] = base.name
    else:
        shutil.copytree(base.build, task / "environment", dirs_exist_ok=True)
    cfg = {"environment": environment, **({"agent": {"user": base.user}} if base.user else {})}
    (task / "task.toml").write_text(toml.dumps(cfg), encoding="utf-8")
    (task / "instruction.md").write_text("Install harness.\n", encoding="utf-8")
    (task / "tests" / "test.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    labels = {"actuator.run_id": bake}
    main = {
        "cap_drop": list(TASK_CAP_DROP),
        "security_opt": ["no-new-privileges:true"],
        "pids_limit": 4096,
        "mem_limit": "8192m",
        "memswap_limit": "8192m",
        "labels": {**labels, "actuator.harness_bake": key},
    }
    overlay = write_secure_json(
        work / "actuator-hardening-bake.json",
        {"services": {"main": main}, "networks": {"default": {"labels": labels}}},
    )
    model, kwargs, agent_env, _ = seams.get(harness).resolve(
        base_url="http://127.0.0.1:9", session="actuator-bake", model="actuator-bake"
    )
    kwargs.pop("version", None)
    installer = f"{__name__}:Bake__{harness}__{version}"
    return TrialConfig(
        task=TaskConfig(path=task),
        agent=AgentConfig(
            name=installer,
            import_path=installer,
            model_name=model,
            kwargs=kwargs,
            env=agent_env,
            override_setup_timeout_sec=1500.0,
        ),
        environment=EnvironmentConfig(
            type="docker",
            delete=False,
            kwargs={
                "keep_containers": True,
                "extra_docker_compose": [str(overlay)],
                "persistent_env": dict(env),
            },
        ),
        install_only=True,
        trial_name=bake,
        trials_dir=work / "trials",
    )


def _bake(
    harness: str, version: str, *, base: _TaskImage, tag: str, key: str, env: dict[str, str]
) -> None:
    """Install ``harness`` in a container on ``base`` and save that container as ``tag``."""
    from harbor.models.task.config import NetworkMode, normalize_allowed_hosts
    from harbor.trial.trial import Trial

    _refuse_container_runs()
    ensure_network_isolation_probe()
    bake = f"bake-{secrets.token_hex(6)}"
    work = stage_trials_dir(bake)
    try:
        config = _trial_config(harness, version, bake=bake, key=key, work=work, base=base, env=env)
        hosts = bake_hosts(harness)

        async def run_install() -> Any:
            with scrub_host_llm_env():
                trial = await Trial.create(config)
                able = trial.agent_environment.capabilities
                policy = trial.agent_environment.network_policy
                if not (
                    able.disable_internet
                    and able.network_allowlist
                    and policy.network_mode == NetworkMode.ALLOWLIST
                    and sorted(policy.allowed_hosts) == sorted(normalize_allowed_hosts(list(hosts)))
                ):
                    raise HarnessImageError(
                        f"Refused bake with non-allowlist network plan: {policy}."
                    )
                return await trial.run()

        done = run_async(asyncio.wait_for(run_install(), 1800.0))
        if done.exception_info is not None:
            said = done.exception_info.exception_message
            raise HarnessImageError(f"Installing {harness} {version} failed: {said[-600:]}")
        ours = ["--filter", f"label=actuator.run_id={bake}"]
        main = ["--filter", "label=com.docker.compose.service=main"]
        listed = _docker("Listing bake containers failed", "ps", "-aq", *ours, *main, timeout=30)
        containers = listed.split()
        if len(containers) != 1:
            raise HarnessImageError(
                f"Expected 1 bake container for {tag}, found {len(containers)}."
            )
        labels = {
            "harness": harness,
            "harness_version": version,
            "base_image": base.name,
            "base_image_id": base.id,
            "harness_image_key": key,
        }
        # The image outlives the bake, whose cleanup removes every image of its compose project.
        changes = ["--change", "LABEL com.docker.compose.project="]
        for name, value in labels.items():
            changes += ["--change", f"LABEL actuator.{name}={value}"]
        _docker(f"Saving {tag} failed", "commit", *changes, containers[0], tag, timeout=1800)
    finally:
        cleanup_run_containers(bake, work)
        shutil.rmtree(work, ignore_errors=True)


def _test_offline(agent: type, version: str, tag: str, base: _TaskImage) -> None:
    """Refuse an image in which the harness does not start without a network."""
    unbuilt = agent.__new__(agent)  # its version command needs nothing its constructor sets up
    try:
        command = agent.get_version_command(unbuilt)
    except AttributeError as exc:
        logger.debug("Skipping the offline version check of %s: %s", tag, exc)
        return
    if not command:
        return
    confined = ["--network", "none", "--cap-drop", "ALL"]
    confined += ["--security-opt", "no-new-privileges:true"]
    if base.user:
        confined += ["--user", base.user]
    if base.workdir:
        confined += ["--workdir", base.workdir]
    started = ["run", "--rm", *confined, "--entrypoint", "bash", tag, "-c", command]
    said = _docker(f"Image {tag} failed", *started, timeout=300)
    right, seen = _version_seen(unbuilt, said, version)
    if not right:
        raise HarnessImageError(f"Image {tag} failed {version} check (saw {seen!r}).")


def ensure_harness_image(
    task_dir: Path, harness: str, version: str, *, container_env: dict[str, str]
) -> HarnessImage | None:
    """The task's image with ``harness`` installed, built once per task image and release."""
    found = harness_install_class(harness)
    if found is None:
        return None
    agent, agent_name = found
    prebaked_harness_name(harness, version)  # refuses names that cannot be loaded back
    base = _task_image(Path(task_dir))
    identity = {
        "schema": "actuator.harness-image/v1",
        "base_image_id": base.id,
        "harness": harness,
        "version": version,
        "agent_class": agent_name,
        "harbor": importlib.metadata.version("harbor"),
        "openenv": importlib.metadata.version("openenv"),
        "workdir": base.workdir,
        "agent_user": base.user,
        "env": dict(sorted(container_env.items())),
    }
    text = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    key = hashlib.sha256(text.encode()).hexdigest()
    tag = f"{IMAGE_REPOSITORY}/{harness.lower()}:{key[:24]}"
    with _guard:
        lock = _locks.setdefault(key, threading.Lock())
    built = False
    with lock:
        if key not in _checked:
            built = _image_id(tag) is None
            if built:
                _bake(harness, version, base=base, tag=tag, key=key, env=container_env)
            info = docker_inspect("image", tag) or {}
            labels = (info.get("Config") or {}).get("Labels") or {}
            if labels.get("actuator.harness_image_key") != key:
                raise HarnessImageError(f"Docker image {tag} was not built by Actuator.")
            _test_offline(agent, version, tag, base)
            _checked.add(key)
    return HarnessImage(harness, version, tag, base.name, base.id, agent_name, built)

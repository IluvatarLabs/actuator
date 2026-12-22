"""Pre-installed harness images for Harbor rollouts in containers with no internet access.

Harbor installs an agent harness (``pi``, ``opencode``, ``hermes``, ...) inside each task
container when the trial starts (``BaseInstalledAgent.setup`` -> ``install()``: an nvm
Node install plus ``npm install -g``). Rollout containers have no internet: their network
reaches only the batch's relay to the model (``harbor_openenv.create_run_network``), and
Harbor's egress control is forced to match (``harbor_openenv.isolated_task_config``), so that
install cannot work there.

Instead, for each distinct (task image, harness, pinned version) Actuator installs the
harness ONCE, using the very ``install()`` the rollout's agent class would have run
(Harbor's own, or OpenEnv's install fix for that harness), and commits the result as a
content-addressed image ``actuator-harness/<harness>:<key>``. Later runs reuse it. Because
this one-time install must fetch the harness itself, it runs on a bridged network under
Harbor's host-name allowlist (:data:`BAKE_HOSTS`: the Linux distributions' package mirrors,
GitHub, and Node's or Python's package registries — unlike rollouts, which run on an internal
isolated-gateway network with no host address and no internet), with the same container
hardening as rollouts (:data:`~actuator.adapters.trl.harbor_openenv.TASK_CAP_DROP`,
``no-new-privileges``) and larger pids and memory limits for the install. Rollouts then
start from that image, and the agent's install step only verifies that the pinned release
answers its version command, failing in plain English if not.

The agent classes live here and are created on first lookup (PEP 562 ``__getattr__``), so
OpenEnv's ``--harness module:Class`` route and Harbor's ``import_path`` both resolve them:

* ``Prebaked__<harness>__<version>``: the harness's own class with install = verify only.
* ``Bake__<harness>__<version>``: the harness's own class whose setup runs only Harbor's
  base setup (``install()``), then verifies the version. Used to build the image.

Importing this module imports nothing heavy; Harbor and OpenEnv load on first use.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import importlib.metadata
import json
import re
import secrets
import shutil
import subprocess
import sys
import threading
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "BAKE_HOSTS",
    "IMAGE_REPOSITORY",
    "HarnessImage",
    "HarnessImageError",
    "bake_hosts",
    "ensure_harness_image",
    "harness_install_class",
    "prebaked_harness_name",
]

IMAGE_REPOSITORY = "actuator-harness"
_ROLLOUT_PREFIX = "Prebaked__"
_BAKE_PREFIX = "Bake__"
_SAFE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
_VERSION_TOKEN_RE = re.compile(r"[0-9]+(?:\.[0-9]+)+(?:[-+][A-Za-z0-9.-]+)?")
_BAKE_TIMEOUT_S = 1800.0
# Harbor's default agent setup budget (360 s) is for a rollout's install step; a bake runs the
# whole install once (opencode's apt nodejs + npm alone ran past 360 s on a busy host), so it gets
# most of the bake's budget, leaving time to start the container and save the image.
_BAKE_SETUP_TIMEOUT_S = 1500.0
_KEY_SCHEMA = "actuator.harness-image/v1"

# Hosts the pinned harnesses' installers contact (Harbor 0.25 ``agents/installed/*.py`` and
# OpenEnv 0.16 ``harbor/install_fixes.py``), read from their install commands and checked by a
# real install of each into the default task set's image:
# * every installer first runs ``ensure_system_dependencies`` (apt-get / apk) against the
#   image's own package mirrors: Debian's and Ubuntu's, and Alpine's;
# * pi, opencode and codex install Node with nvm (GitHub for nvm itself, nodejs.org for Node)
#   and the harness from the npm registry;
# * hermes runs hermes-agent's install script from GitHub, which installs uv (astral.sh and
#   GitHub release downloads), clones hermes-agent and installs its Python packages from PyPI.
_DISTRO_HOSTS: tuple[str, ...] = (
    "deb.debian.org",
    "security.debian.org",
    "archive.ubuntu.com",
    "*.archive.ubuntu.com",
    "security.ubuntu.com",
    "ports.ubuntu.com",
    "dl-cdn.alpinelinux.org",
)
_GITHUB_HOSTS: tuple[str, ...] = (
    "github.com",
    "codeload.github.com",
    "raw.githubusercontent.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
)
_NODE_HOSTS: tuple[str, ...] = ("nodejs.org", "registry.npmjs.org")
_PYTHON_HOSTS: tuple[str, ...] = ("pypi.org", "files.pythonhosted.org", "astral.sh")
BAKE_HOSTS: dict[str, tuple[str, ...]] = {
    "pi": (*_DISTRO_HOSTS, *_GITHUB_HOSTS, *_NODE_HOSTS),
    "opencode": (*_DISTRO_HOSTS, *_GITHUB_HOSTS, *_NODE_HOSTS),
    "codex": (*_DISTRO_HOSTS, *_GITHUB_HOSTS, *_NODE_HOSTS),
    "hermes": (*_DISTRO_HOSTS, *_GITHUB_HOSTS, *_PYTHON_HOSTS),
}
"""The only hosts a harness install container may reach, per harness (others: all of them)."""

_BAKE_PIDS_LIMIT = 4096
_BAKE_MEMORY_MB = 8192


def bake_hosts(harness: str) -> tuple[str, ...]:
    """The hosts ``harness``'s one-time install may reach (:data:`BAKE_HOSTS`)."""
    found = BAKE_HOSTS.get(harness)
    if found is not None:
        return found
    return tuple(dict.fromkeys((*_DISTRO_HOSTS, *_GITHUB_HOSTS, *_NODE_HOSTS, *_PYTHON_HOSTS)))


_CLASS_CACHE: dict[str, type] = {}
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_VERIFIED: set[str] = set()
_REBUILT: set[str] = set()
_PULLED: dict[str, str] = {}


class HarnessImageError(ActuatorRefusal):
    """A harness could not be pre-installed into, or verified in, a task image."""


@dataclass(frozen=True)
class HarnessImage:
    """One pre-installed harness image, as recorded in the run receipt."""

    harness: str
    version: str
    image: str
    base_image: str
    base_image_id: str
    agent_class: str
    built: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "harness": self.harness,
            "version": self.version,
            "image": self.image,
            "base_image": self.base_image,
            "base_image_id": self.base_image_id,
            "agent_class": self.agent_class,
            "built_this_run": self.built,
        }


# ---------------------------------------------------------------------------
# Agent classes (resolved by import path; created on first lookup)
# ---------------------------------------------------------------------------


def harness_install_class(harness: str) -> tuple[type, str] | None:
    """``(agent class, its import path or name)`` when ``harness`` installs into the sandbox.

    ``None`` for host-side agents (``terminus-2``) that run in this process and install
    nothing into the task container.
    """
    from harbor.agents.installed.base import BaseInstalledAgent
    from openenv.harbor import seams

    seam = seams.get(harness)
    if seam.host_side:
        return None
    if seam.import_path:
        from harbor.utils.import_path import import_class

        cls = import_class(seam.import_path, label="agent")
        ref = seam.import_path
    else:
        from harbor.agents.factory import AgentFactory
        from harbor.models.agent.name import AgentName

        cls = AgentFactory.get_agent_class(AgentName(harness))
        ref = harness
    if not (isinstance(cls, type) and issubclass(cls, BaseInstalledAgent)):
        return None
    return cls, ref


def _check_name(kind: str, value: str) -> str:
    from actuator.harness.contracts import HARNESS_VERSION_RE

    pattern = HARNESS_VERSION_RE if kind == "version" else _SAFE_NAME_RE
    if not pattern.fullmatch(value):
        raise HarnessImageError(f"harness {kind} {value!r} has characters Actuator cannot use")
    return value


def prebaked_harness_name(harness: str, version: str) -> str:
    """The ``module:Class`` harness OpenEnv runs instead of ``harness`` on a pre-installed image."""
    _check_name("name", harness)
    _check_name("version", version)
    return f"{__name__}:{_ROLLOUT_PREFIX}{harness}__{version}"


def _bake_agent_ref(harness: str, version: str) -> str:
    return f"{__name__}:{_BAKE_PREFIX}{harness}__{version}"


def _installed_version_matches(agent: Any, stdout: str, version: str) -> tuple[bool, str]:
    text = (stdout or "").strip()
    if not text:
        return False, ""
    try:
        parsed = str(agent.parse_version(text)).strip()
    except Exception:  # noqa: BLE001 - fall back to scanning the raw output
        parsed = ""
    if parsed == version:
        return True, parsed
    tokens = _VERSION_TOKEN_RE.findall(text)
    return version in tokens, parsed or (tokens[-1] if tokens else text[:80])


async def _verify_installed(agent: Any, environment: Any, harness: str, version: str) -> None:
    command = agent.get_version_command()
    if not command:
        raise RuntimeError(
            f"Actuator cannot check that the {harness} harness is installed: Harbor's "
            f"{type(agent).__mro__[1].__name__} agent has no version command."
        )
    result = await environment.exec(command=command)
    stdout = str(getattr(result, "stdout", "") or "")
    ok, seen = _installed_version_matches(agent, stdout, version)
    if getattr(result, "return_code", 1) != 0 or not ok:
        found = f"it reports {seen!r}" if seen else "it is not installed"
        raise RuntimeError(
            f"The {harness} harness {version} is not ready in this task container ({found}). "
            "Actuator installs harnesses into a copy of the task image before rollouts, because "
            "rollout containers have no internet access; that copy is missing or was changed. "
            f"Delete it (docker image rm the {IMAGE_REPOSITORY}/{harness} images) and run again "
            "to rebuild it."
        )


def _make_rollout_class(harness: str, version: str, attr: str) -> type:
    found = harness_install_class(harness)
    if found is None:
        raise AttributeError(f"{harness!r} does not install into the task container")
    base, _ = found

    async def install(self: Any, environment: Any) -> None:
        await _verify_installed(self, environment, harness, version)

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        kwargs["version"] = version
        base.__init__(self, *args, **kwargs)

    return type(
        attr,
        (base,),
        {"__init__": __init__, "install": install, "__module__": __name__, "__qualname__": attr},
    )


def _make_bake_class(harness: str, version: str, attr: str) -> type:
    from harbor.agents.installed.base import BaseInstalledAgent

    found = harness_install_class(harness)
    if found is None:
        raise AttributeError(f"{harness!r} does not install into the task container")
    base, _ = found

    async def setup(self: Any, environment: Any) -> None:
        # Harbor's base setup only: create /installed-agent and run this harness's install().
        # Post-install configuration (OpenEnv's InterceptPi writes the model endpoint) belongs
        # to the rollout, not to a shared image.
        await BaseInstalledAgent.setup(self, environment)
        await _verify_installed(self, environment, harness, version)

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        kwargs["version"] = version
        base.__init__(self, *args, **kwargs)

    return type(
        attr,
        (base,),
        {"__init__": __init__, "setup": setup, "__module__": __name__, "__qualname__": attr},
    )


def __getattr__(name: str) -> type:
    for prefix, factory in (
        (_ROLLOUT_PREFIX, _make_rollout_class),
        (_BAKE_PREFIX, _make_bake_class),
    ):
        if not name.startswith(prefix):
            continue
        harness, sep, version = name[len(prefix) :].rpartition("__")
        if not (sep and harness and version):
            break
        cls = _CLASS_CACHE.get(name)
        if cls is None:
            cls = factory(harness, version, name)
            _CLASS_CACHE[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Docker helpers
# ---------------------------------------------------------------------------


def _docker() -> str:
    exe = shutil.which("docker")
    if exe is None:
        raise HarnessImageError(
            "Docker is not installed or not on PATH, so harness rollouts cannot run. Install "
            "Docker Engine 28 or newer on Linux and start it."
        )
    return exe


def _run(args: Sequence[str], *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(args), capture_output=True, text=True, timeout=timeout, check=False)


def _image_id(ref: str) -> str | None:
    proc = _run([_docker(), "image", "inspect", "--format", "{{.Id}}", ref], timeout=60)
    out = proc.stdout.strip()
    return out if proc.returncode == 0 and out else None


def _image_labels(ref: str) -> dict[str, str]:
    proc = _run(
        [_docker(), "image", "inspect", "--format", "{{json .Config.Labels}}", ref], timeout=60
    )
    if proc.returncode != 0:
        return {}
    try:
        labels = json.loads(proc.stdout.strip() or "{}")
    except json.JSONDecodeError:
        return {}
    return {str(k): str(v) for k, v in (labels or {}).items()}


def _ensure_pulled(ref: str) -> str:
    cached = _PULLED.get(ref)
    if cached:
        return cached
    found = _image_id(ref)
    if found:
        _PULLED[ref] = found
        return found
    print(f"actuator: pulling task image {ref} (one time) ...", file=sys.stderr)
    proc = _run([_docker(), "pull", ref], timeout=3600)
    if proc.returncode != 0:
        raise HarnessImageError(
            f"Could not pull the task image {ref!r}: {(proc.stderr or proc.stdout).strip()[-400:]}"
        )
    found = _image_id(ref)
    if not found:
        raise HarnessImageError(f"Pulled {ref!r} but Docker cannot find it afterwards.")
    _PULLED[ref] = found
    return found


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _dist_version(dist: str) -> str:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return "missing"


def _lock_for(key: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


def _run_coroutine(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


# ---------------------------------------------------------------------------
# Task image identity and the bake
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _TaskImage:
    base_image: str
    base_image_id: str
    environment_dir: Path | None
    workdir: str | None
    agent_user: str | None


def _task_image(task_dir: Path) -> _TaskImage:
    cfg_path = task_dir / "task.toml"
    try:
        with cfg_path.open("rb") as handle:
            cfg = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise HarnessImageError(f"Cannot read {cfg_path}: {exc}") from None
    env = cfg.get("environment") if isinstance(cfg.get("environment"), Mapping) else {}
    agent = cfg.get("agent") if isinstance(cfg.get("agent"), Mapping) else {}
    if str(env.get("os") or "linux").strip().lower() != "linux":
        raise HarnessImageError(
            f"Task {task_dir.name!r} runs a {env.get('os')!r} container; harness rollouts "
            "support Linux task containers only."
        )
    workdir = str(env["workdir"]) if env.get("workdir") else None
    user = agent.get("user")
    agent_user = str(user) if user is not None and str(user).strip() else None
    image = str(env.get("docker_image") or "").strip()
    if image:
        return _TaskImage(image, _ensure_pulled(image), None, workdir, agent_user)
    env_dir = task_dir / "environment"
    if not (env_dir / "Dockerfile").is_file():
        raise HarnessImageError(
            f"Task {task_dir.name!r} names no docker_image and has no environment/Dockerfile, "
            "so there is no task image to install the harness into."
        )
    digest = _tree_digest(env_dir)
    return _TaskImage(f"dockerfile:{digest[:16]}", f"tree:{digest}", env_dir, workdir, agent_user)


def _image_key(
    task_image: _TaskImage,
    harness: str,
    version: str,
    agent_ref: str,
    container_env: Mapping[str, str],
) -> str:
    payload = {
        "schema": _KEY_SCHEMA,
        "base_image_id": task_image.base_image_id,
        "harness": harness,
        "version": version,
        "agent_class": agent_ref,
        "harbor": _dist_version("harbor"),
        "openenv": _dist_version("openenv"),
        "workdir": task_image.workdir,
        "agent_user": task_image.agent_user,
        "env": dict(sorted(container_env.items())),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _write_bake_task(root: Path, task_image: _TaskImage, hosts: Sequence[str]) -> Path:
    task_dir = root / "actuator-harness-install"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "environment").mkdir(parents=True)
    env: dict[str, Any] = {
        "os": "linux",
        # Harbor's egress control from the container's start: the installer's hosts only.
        "network_mode": "allowlist",
        "allowed_hosts": list(hosts),
    }
    if task_image.environment_dir is None:
        env["docker_image"] = task_image.base_image
    else:
        from actuator.adapters.trl.harbor_openenv import environment_links

        links = environment_links(task_image.environment_dir.parent)
        if links:
            raise HarnessImageError(
                f"The task's environment/ folder holds links ({', '.join(links[:3])}); the copy "
                "the harness is installed from would replace them by what they point to. "
                "Nothing was installed."
            )
        shutil.copytree(task_image.environment_dir, task_dir / "environment", dirs_exist_ok=True)
    if task_image.workdir:
        env["workdir"] = task_image.workdir
    cfg: dict[str, Any] = {"environment": env}
    if task_image.agent_user:
        cfg["agent"] = {"user": task_image.agent_user}

    import toml

    (task_dir / "task.toml").write_text(toml.dumps(cfg), encoding="utf-8")
    (task_dir / "instruction.md").write_text("Install the agent harness.\n", encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    return task_dir


def _check_bake_network(trial: Any, hosts: Sequence[str]) -> None:
    """Refuse the install trial unless Harbor will run it under egress control with ``hosts``."""
    from harbor.models.task.config import NetworkMode, normalize_allowed_hosts

    env = trial.agent_environment
    policy = env.network_policy
    caps = env.capabilities
    if not (
        caps.disable_internet
        and caps.network_allowlist
        and policy.network_mode == NetworkMode.ALLOWLIST
        and sorted(policy.allowed_hosts) == sorted(normalize_allowed_hosts(list(hosts)))
    ):
        raise HarnessImageError(
            "Refused to install a harness in a container Docker would not limit to the "
            f"installer's hosts (Harbor's plan: {policy}; egress control active: "
            f"{bool(caps.disable_internet)}). Nothing was installed."
        )


def _bake(
    *,
    harness: str,
    version: str,
    task_image: _TaskImage,
    tag: str,
    key: str,
    container_env: Mapping[str, str],
) -> None:
    from harbor.models.trial.config import (
        AgentConfig,
        EnvironmentConfig,
        TaskConfig,
        TrialConfig,
    )
    from harbor.trial.trial import Trial
    from openenv.harbor import seams

    from actuator.adapters.trl.harbor_openenv import (
        TASK_CAP_DROP,
        _refuse_container_runs,
        cleanup_run_containers,
        ensure_network_isolation_probe,
        stage_trials_dir,
        write_secure_json,
    )

    _refuse_container_runs()
    docker = _docker()
    hosts = bake_hosts(harness)
    ensure_network_isolation_probe()
    bake_id = f"bake-{secrets.token_hex(6)}"
    work = stage_trials_dir(bake_id)
    try:
        task_dir = _write_bake_task(work / "task", task_image, hosts)
        overlay = (
            work / "actuator-hardening-bake.json"
        )  # cli.launch finds a killed bake by this name
        mem_spec = f"{_BAKE_MEMORY_MB}m"
        write_secure_json(
            overlay,
            {
                "services": {
                    "main": {
                        "cap_drop": list(TASK_CAP_DROP),
                        "security_opt": ["no-new-privileges:true"],
                        "pids_limit": _BAKE_PIDS_LIMIT,
                        "mem_limit": mem_spec,
                        "memswap_limit": mem_spec,
                        "labels": {"actuator.run_id": bake_id, "actuator.harness_bake": key},
                    }
                },
                "networks": {"default": {"labels": {"actuator.run_id": bake_id}}},
            },
        )
        seam = seams.get(harness)
        model_name, agent_kwargs, agent_env, _ = seam.resolve(
            base_url="http://127.0.0.1:9", session="actuator-bake", model="actuator-bake"
        )
        agent_kwargs = {k: v for k, v in agent_kwargs.items() if k != "version"}
        bake_ref = _bake_agent_ref(harness, version)
        config = TrialConfig(
            task=TaskConfig(path=task_dir),
            agent=AgentConfig(
                name=bake_ref,
                import_path=bake_ref,
                model_name=model_name,
                kwargs=agent_kwargs,
                env=agent_env,
                override_setup_timeout_sec=_BAKE_SETUP_TIMEOUT_S,
            ),
            environment=EnvironmentConfig(
                type="docker",
                delete=False,
                kwargs={
                    "keep_containers": True,
                    "extra_docker_compose": [str(overlay)],
                    "persistent_env": dict(container_env),
                },
            ),
            install_only=True,
            trial_name=bake_id,
            trials_dir=work / "trials",
        )

        async def _go() -> Any:
            trial = await Trial.create(config)
            _check_bake_network(trial, hosts)
            return await trial.run()

        result = _run_coroutine(asyncio.wait_for(_go(), timeout=_BAKE_TIMEOUT_S))
        info = getattr(result, "exception_info", None)
        if info is not None:
            message = str(getattr(info, "exception_message", "") or "").strip()
            raise HarnessImageError(
                f"Installing the {harness} harness {version} into {task_image.base_image} failed "
                f"({getattr(info, 'exception_type', 'error')}: {message[-600:]}). The install "
                f"container may reach only these hosts: {', '.join(hosts)}; this step needs "
                "Docker containers on this computer to reach them."
            )
        listed = _run(
            [
                docker,
                "ps",
                "--all",
                "--quiet",
                "--filter",
                f"label=actuator.run_id={bake_id}",
                "--filter",
                "label=com.docker.compose.service=main",
            ],
            timeout=30,
        )
        cids = [c for c in listed.stdout.split() if c]
        if len(cids) != 1:
            raise HarnessImageError(
                f"Installed the {harness} harness but found {len(cids)} install containers "
                f"(expected 1) to save as {tag}."
            )
        changes = [
            f"LABEL actuator.harness={harness}",
            f"LABEL actuator.harness_version={version}",
            f"LABEL actuator.base_image={task_image.base_image}",
            f"LABEL actuator.base_image_id={task_image.base_image_id}",
            f"LABEL actuator.harness_image_key={key}",
        ]
        commit = [docker, "commit"]
        for change in changes:
            commit.extend(["--change", change])
        committed = _run([*commit, cids[0], tag], timeout=1800)
        if committed.returncode != 0:
            raise HarnessImageError(
                f"Saving the installed {harness} harness as {tag} failed: "
                f"{(committed.stderr or committed.stdout).strip()[-400:]}"
            )
    finally:
        _remove_bake_containers(docker, bake_id, work)
        cleanup_run_containers(bake_id)
        shutil.rmtree(work, ignore_errors=True)


def _remove_bake_containers(docker: str, bake_id: str, work: Path) -> None:
    """Remove every container the install trial made (its ``main`` and Harbor's egress-control
    container), then :func:`cleanup_run_containers` removes its network (labelled
    ``actuator.run_id=<bake_id>`` by the overlay).

    A container counts when it carries the bake's label or when Compose made it from a file in
    the bake's own folder ``work`` (``com.docker.compose.project.config_files``, which names the
    bake's overlay): a bake that fails before ``main`` exists leaves only Harbor's egress-control
    container, which carries no Actuator label. Never ``docker compose down --rmi local``: run
    without the project's files it removes every image labelled with the project, and ``docker
    commit`` copies the install container's Compose labels onto the harness image it just saved
    (seen on Docker 29 / Compose 2.40)."""
    listed = _run(
        [
            docker,
            "ps",
            "--all",
            "--format",
            (
                '{{.ID}}\t{{.Label "actuator.run_id"}}\t{{.Label "com.docker.compose.project"}}\t'
                '{{.Label "com.docker.compose.project.config_files"}}'
            ),
        ],
        timeout=30,
    )
    roots = {str(Path(work)), str(Path(work).resolve())}
    projects: set[str] = set()
    orphan_cids: list[str] = []
    for line in listed.stdout.splitlines():
        cid, run_label, project, files = (line.split("\t") + ["", "", "", ""])[:4]
        made_here = any(
            f.strip() == root or f.strip().startswith(root + "/")
            for f in files.split(",")
            for root in roots
        )
        if cid.strip() and (run_label.strip() == bake_id or made_here):
            if project.strip():
                projects.add(project.strip())
            else:
                orphan_cids.append(cid.strip())
    if orphan_cids:
        _run([docker, "rm", "--force", "--volumes", *orphan_cids], timeout=120)
    for project in sorted(projects):
        ids = _run(
            [
                docker,
                "ps",
                "--all",
                "--quiet",
                "--filter",
                f"label=com.docker.compose.project={project}",
            ],
            timeout=30,
        ).stdout.split()
        if ids:
            _run([docker, "rm", "--force", "--volumes", *ids], timeout=120)
        nets = _run(
            [
                docker,
                "network",
                "ls",
                "--quiet",
                "--filter",
                f"label=com.docker.compose.project={project}",
            ],
            timeout=30,
        ).stdout.split()
        if nets:
            _run([docker, "network", "rm", *nets], timeout=60)


def _verify_image(tag: str, harness: str, version: str, task_image: _TaskImage) -> None:
    """Run the harness's version command in a fresh no-network container of ``tag``."""
    found = harness_install_class(harness)
    if found is None:
        return
    cls, _ = found
    probe = cls.__new__(cls)
    try:
        command = cls.get_version_command(probe)
    except Exception:  # noqa: BLE001 - a command that needs a built agent is checked per rollout
        return
    if not command:
        return
    args = [
        _docker(),
        "run",
        "--rm",
        "--network",
        "none",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--entrypoint",
        "bash",
    ]
    if task_image.agent_user:
        args.extend(["--user", task_image.agent_user])
    if task_image.workdir:
        args.extend(["--workdir", task_image.workdir])
    proc = _run([*args, tag, "-c", command], timeout=300)
    ok, seen = _installed_version_matches(probe, proc.stdout, version)
    if proc.returncode != 0 or not ok:
        raise HarnessImageError(
            f"The pre-installed image {tag} does not run the {harness} harness {version} "
            f"(version check printed {seen or (proc.stderr or '').strip()[-200:]!r}). Delete it "
            f"with `docker image rm {tag}` and run again to rebuild it."
        )


def ensure_harness_image(
    task_dir: Path,
    harness: str,
    version: str,
    *,
    container_env: Mapping[str, str],
    rebuild: bool = False,
) -> HarnessImage | None:
    """Return the pre-installed image for ``task_dir``'s image + ``harness`` ``version``.

    Builds it once when missing (the install container reaching only :func:`bake_hosts`), then
    verifies it in a container with no network.
    ``rebuild`` builds it again even if it exists, once per image per process (many tasks
    share one task image). ``None`` when ``harness`` runs host-side and installs nothing into
    the container.
    """
    found = harness_install_class(harness)
    if found is None:
        return None
    _, agent_ref = found
    _check_name("name", harness)
    _check_name("version", version)
    task_image = _task_image(Path(task_dir))
    key = _image_key(task_image, harness, version, agent_ref, container_env)
    tag = f"{IMAGE_REPOSITORY}/{harness.lower()}:{key[:24]}"
    with _lock_for(key):
        rebuild = rebuild and key not in _REBUILT
        built = False
        if key in _VERIFIED and not rebuild:
            pass
        elif rebuild or _image_id(tag) is None:
            print(
                f"actuator: installing the {harness} harness {version} into "
                f"{task_image.base_image} once (reaching only its installer's hosts); later runs "
                f"reuse {tag} ...",
                file=sys.stderr,
            )
            _VERIFIED.discard(key)
            _bake(
                harness=harness,
                version=version,
                task_image=task_image,
                tag=tag,
                key=key,
                container_env=container_env,
            )
            built = True
            _REBUILT.add(key)
        else:
            labels = _image_labels(tag)
            if labels.get("actuator.harness_image_key") != key:
                raise HarnessImageError(
                    f"Docker image {tag} exists but was not made by Actuator for this harness "
                    f"and task image. Delete it with `docker image rm {tag}` and run again."
                )
            print(
                f"actuator: reusing the pre-installed {harness} harness {version} image {tag}",
                file=sys.stderr,
            )
        if key not in _VERIFIED:
            _verify_image(tag, harness, version, task_image)
            _VERIFIED.add(key)
    return HarnessImage(
        harness=harness,
        version=version,
        image=tag,
        base_image=task_image.base_image,
        base_image_id=task_image.base_image_id,
        agent_class=agent_ref,
        built=built,
    )

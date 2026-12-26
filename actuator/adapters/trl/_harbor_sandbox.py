"""What a Harbor task may ask of Docker, and the network, relay and mounts its containers get."""

from __future__ import annotations

import json
import os
import posixpath
import random
import re
import shutil
import tempfile
import threading
import time
import tomllib
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import HarnessTarget, container_runs_refusal
from actuator.io.atomic import atomic_write_json
from actuator.io.safe_tree import check_regular_dir, check_regular_file
from actuator.runtime.docker import docker, docker_status, inspect as docker_inspect

ISOLATION_POLICY = "actuator.task-isolation/2"
TASK_CAP_DROP = ("MKNOD", "NET_RAW", "SETPCAP", "SYS_CHROOT")
RELAY_IMAGE = (
    "gogost/gost:3.2.7-nightly.20260602"
    "@sha256:afc0137758ab4ce399d47a299f9abbacbf522b52a17e59cbb4b4e7a1a66e9196"
)
_RESERVED_ENV = frozenset(
    {
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ACTUATOR_HARNESS_PATCH_DIR",
        "ACTUATOR_SYSTEM_PROMPT_FILE",
        "ACTUATOR_SKILLS_DIR",
        "ACTUATOR_TOOL_RULES_FILE",
        "ACTUATOR_COMPACTION_CONFIG_FILE",
    }
)
_HOST_LLM_ENV_RE = re.compile(
    r"^(?:(?:OPENAI|ANTHROPIC|OPENROUTER|AZURE_OPENAI|LLM|VIBE)_(?:BASE_URL|API_BASE|API_KEY|"
    r"ENDPOINT)|(?:GEMINI|GOOGLE|MISTRAL|DEEPSEEK|XAI|GROQ|TOGETHER|FIREWORKS|COHERE|MSWEA)_API_KEY"
    r"|GOOGLE_GEMINI_BASE_URL|HF_TOKEN|HUGGING_FACE_HUB_TOKEN)$"
)
_SCRUB_LAYER: ContextVar[tuple[frozenset[str], dict[str, str]] | None] = ContextVar(
    "actuator_harbor_scrub_env", default=None
)
_SCRUB_LOCK = threading.Lock()


class _ScrubbedEnviron(MutableMapping[str, str]):
    def __init__(self, base: MutableMapping[str, str]) -> None:
        self._base = base

    def _target(self, key: object) -> MutableMapping[str, str]:
        layer = _SCRUB_LAYER.get()
        if layer and isinstance(key, str) and key not in layer[0] and _HOST_LLM_ENV_RE.match(key):
            return layer[1]
        return self._base

    def copy(self) -> dict[str, str]:
        layer = _SCRUB_LAYER.get()
        if layer is None:
            return dict(self._base)
        return {
            k: v for k, v in self._base.items() if k in layer[0] or not _HOST_LLM_ENV_RE.match(k)
        } | layer[1]

    def __getitem__(self, key: str) -> str:
        return self._target(key)[key]

    def __setitem__(self, key: str, value: str) -> None:
        self._target(key)[key] = value

    def __delitem__(self, key: str) -> None:
        del self._target(key)[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.copy())

    def __len__(self) -> int:
        return len(self.copy())


@contextmanager
def scrub_host_llm_env(keep: Sequence[str] = ()) -> Iterator[None]:
    """Hide host LLM endpoint/key env vars from Harbor agents while preserving parent env."""
    with _SCRUB_LOCK:
        env = os.environ
        if not isinstance(env, _ScrubbedEnviron):
            if hasattr(env, "_base"):
                if not isinstance(env._base, _ScrubbedEnviron):
                    env._base = _ScrubbedEnviron(env._base)
            else:
                setattr(os, "environ", _ScrubbedEnviron(env))
    prev = _SCRUB_LAYER.get()
    allowed = (prev[0] if prev else frozenset()) | (frozenset(keep) - _RESERVED_ENV)
    token = _SCRUB_LAYER.set((allowed, dict(prev[1]) if prev else {}))
    try:
        yield
    finally:
        _SCRUB_LAYER.reset(token)


_PATCH_MOUNT = "/actuator/harness_patch"
RELAY_ALIAS = "actuator-relay"
_RELAY_PORT = 8080
RELAY_SOCKET = "capture.sock"
_GW_OPT = "com.docker.network.bridge.gateway_mode_ipv4"
_SAFE_IDENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_MAX_LABEL = 100
_DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}\Z")
_FORBID_EXACT = frozenset(
    {
        "/",
        "/etc",
        "/proc",
        "/sys",
        "/dev",
        "/root",
        "/var",
        "/var/run",
        "/var/run/docker.sock",
        "/run/docker.sock",
        "/home",
        "/Users",
    }
)
_FORBID_SEGS = ("docker.sock", "podman.sock", ".ssh", ".aws", ".kube", ".gnupg", ".docker")
_SEC_OPTS = frozenset({"no-new-privileges", "no-new-privileges:true", "no-new-privileges=true"})
_ALLOWED_TOP = frozenset({"services", "volumes", "version", "name"})
_ALLOWED_SVC = frozenset(
    {
        "command",
        "cpu_shares",
        "cpus",
        "cpuset",
        "entrypoint",
        "env_file",
        "environment",
        "expose",
        "healthcheck",
        "hostname",
        "init",
        "labels",
        "mem_limit",
        "mem_reservation",
        "memswap_limit",
        "oom_score_adj",
        "pids_limit",
        "platform",
        "read_only",
        "security_opt",
        "shm_size",
        "stdin_open",
        "stop_grace_period",
        "stop_signal",
        "tmpfs",
        "tty",
        "ulimits",
        "user",
        "volumes",
        "working_dir",
    }
)
CONTAINER_ENV = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": "/root",
    "LANG": "C.UTF-8",
    "TERM": "xterm-256color",
}
_NO_NETWORK = "no-network"
_NETWORK_KEYS = ("network_mode", "allowed_hosts", "allow_internet")
_ENV_REF = re.compile(r"\$\{([A-Za-z_]\w*)(?:[:?+-][^}]*)?\}|(?<!\$)\$([A-Za-z_]\w*)")
_ENV_NAME = re.compile(r"\$\{([A-Za-z_]\w*)|(?<!\$)\$([A-Za-z_]\w*)")


def ensure_secure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path, 0o700)
    return path


def write_secure_json(path: Path, payload: Any) -> Path:
    return atomic_write_json(
        Path(path), payload, indent=2, mode=0o600, sort_keys=True, ensure_ascii=True, dir_mode=0o700
    )


class SandboxSecurityError(ActuatorRefusal):
    """A task or a run that would give a container more than its sandbox allows."""

    def __init__(
        self, message: str, *, violations: Sequence[str] = (), task_dir: Path | None = None
    ) -> None:
        self.violations = tuple(violations)
        self.task_dir = task_dir
        super().__init__(message, code="refused", facts={"violations": list(self.violations)})


class HarborPolicyUnavailable(ActuatorRefusal):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="harbor_network_policy_unavailable")


def _refuse_container_runs() -> None:
    reason = container_runs_refusal()
    if reason:
        raise ActuatorRefusal(f"{reason} Nothing was run.", code="container_runs_unsupported")


def docker_said(*args: str, timeout: float = 60.0) -> tuple[bool, str]:
    """Whether ``docker *args`` worked, and what it printed."""
    done = docker(*args, timeout=timeout)
    if done is None:
        return False, "Docker is not on PATH or did not answer."
    return done.returncode == 0, ((done.returncode and done.stderr) or done.stdout or "").strip()


def _env_refs(text: str) -> set[str]:
    return {braced or plain for braced, plain in _ENV_NAME.findall(text)}


def environment_links(task_dir: Path) -> list[str]:
    root = Path(task_dir)
    folder = root / "environment"
    if folder.is_symlink():
        return ["environment"]
    return sorted(p.relative_to(root).as_posix() for p in folder.rglob("*") if p.is_symlink())


class _ComposeAudit:
    """The checks on one task's Compose file; ``hits`` collects what it may not do."""

    def __init__(self, file: Path, task: Path, allowed: set[str]) -> None:
        self.file = file
        self.folder = file.parent.resolve()
        self.task = task.resolve()
        self.name = file.relative_to(task).as_posix()
        self.allowed = allowed
        self.named: set[str] = set()
        self.hits: list[str] = []

    def hit(self, message: str) -> None:
        self.hits.append(f"{self.name}: {message}")

    def run(self) -> list[str]:
        import yaml

        if self.file.is_symlink() and not self.file.resolve().is_relative_to(self.task):
            self.hit("links outside task folder")
            return self.hits
        try:
            doc = yaml.safe_load(self.file.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            self.hit(f"invalid YAML ({exc})")
            return self.hits
        if doc is None:
            return self.hits
        if not isinstance(doc, dict):
            self.hit("compose root must be mapping")
            return self.hits
        for key in map(str, doc):
            if key not in _ALLOWED_TOP and not key.startswith("x-"):
                self.hit(f"top-level {key!r} not allowed")
        leaked = _env_refs(json.dumps(doc, default=str, ensure_ascii=False)) - self.allowed
        if leaked:
            self.hit(f"interpolates host env {sorted(leaked)}")
        volumes = self._typed(doc, "volumes", dict, "a mapping") or {}
        self.named = set(map(str, volumes))
        for name, options in volumes.items():
            if options not in (None, {}):
                self.hit(f"volume {str(name)!r} sets disallowed options")
        for name, service in (self._typed(doc, "services", dict, "a mapping") or {}).items():
            if str(name) != "main":
                self.hit(f"adds service {str(name)!r}")
            elif isinstance(service, dict):
                self._service(service)
            else:
                self.hit("service 'main' must be mapping")
        return self.hits

    def _typed(self, table: Mapping[str, Any], key: str, kinds: Any, wanted: str) -> Any:
        value = table.get(key)
        if value is None or isinstance(value, kinds):
            return value
        self.hit(f"{key!r} must be {wanted}")
        return None

    def _service(self, service: dict[str, Any]) -> None:
        self.hits += _long_labels(f"{self.name}: service 'main'", service)
        for key, value in service.items():
            if key in ("image", "build"):
                self.hit(f"sets {key}; use task.toml or environment/Dockerfile")
            elif key not in _ALLOWED_SVC and not str(key).startswith("x-"):
                self.hit(f"disallowed {key}: {value!r}")
        for option in self._typed(service, "security_opt", list, "a list") or ():
            if "".join(str(option).split()).lower() not in _SEC_OPTS:
                self.hit(f"disallowed security_opt {option!r}")
        env = self._typed(service, "environment", (dict, list), "a mapping or a list") or ()
        if isinstance(env, dict):
            env = [str(k) if v is None else f"{k}={v}" for k, v in env.items()]
        for item in map(str, env):
            name = item.partition("=")[0].strip()
            if "=" not in item or name in _RESERVED_ENV:  # without a value Docker reads the host's
                self.hit(f"disallowed environment {name!r}")
        for volume in self._typed(service, "volumes", list, "a list") or ():
            self._volume(volume)
        files = self._typed(service, "env_file", (str, dict, list), "a file or list of files")
        for item in files if isinstance(files, list) else [files]:
            path = item.get("path") if isinstance(item, dict) else item
            if isinstance(path, str) and path:
                self._env_file(path)
            elif item:
                self.hit("env_file entries must name files")

    def _env_file(self, path: str) -> None:
        file = (self.folder / path).resolve()
        hidden = any(file.is_relative_to(self.task / part) for part in ("solution", "tests"))
        if hidden or not file.is_relative_to(self.task):
            self.hit(f"env_file {path!r} outside environment")
            return
        try:
            lines = file.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            self.hit(f"env_file {path!r} cannot be read ({exc})")
            return
        for line in (re.sub(r"^export\s+", "", raw.strip()) for raw in lines):
            name, equals, _ = line.partition("=")
            undeclared = sorted(_env_refs(line) - self.allowed)
            if not line or line.startswith("#"):
                continue
            if not equals or name.strip() in _RESERVED_ENV:
                self.hit(f"env_file {path!r} disallowed {name.strip()!r}")
            elif undeclared:
                self.hit(f"env_file {path!r} interpolates {undeclared}")

    def _volume(self, volume: Any) -> None:
        if isinstance(volume, str):
            parts = volume.split(":")
            source = parts[0].strip() if len(parts) > 1 else ""
            target = parts[1 if len(parts) > 1 else 0].strip()
            kind = ""
        elif isinstance(volume, dict):
            kind = str(volume.get("type") or "bind").strip().lower()
            if kind not in ("bind", "volume", "tmpfs"):
                self.hit(f"disallowed {kind!r} mount")
                return
            source = str(volume.get("source") or "").strip()
            target = str(volume.get("target") or "").strip()
        else:
            self.hit(f"unsupported volume {volume!r}")
            return
        inside = posixpath.normpath(target.replace("\\", "/")) if target else ""
        where = (self.folder / source).resolve()
        reads_tests = source[:1] in (".", "/") and where.is_relative_to(self.task / "tests")
        if inside == "/tests" or inside.startswith("/tests/") or reads_tests:
            self.hit(f"pre-mounts /tests ({source!r} -> {target!r})")
        named = source in self.named and _SAFE_IDENT.fullmatch(source)
        if not source or kind == "tmpfs" or (kind != "bind" and named):
            return
        if (
            source[0] == "~"
            or posixpath.normpath(source) in _FORBID_EXACT
            or any(part in source.lower() for part in _FORBID_SEGS)
        ):
            self.hit(f"bind-mounts forbidden host path {source!r}")
            return
        for part in ("solution", "tests"):
            held = self.task / part
            if where.is_relative_to(held) or held.is_relative_to(where):
                self.hit(f"bind-mounts {source!r}, holding task {part}/")
                return
        self.hit(f"bind-mounts host path {source!r}")


def _long_labels(where: str, table: Mapping[str, Any]) -> list[str]:
    """Docker rejects the whole network rule set when one image label passes the limit."""
    labels = table.get("labels") or ()
    if isinstance(labels, dict):
        labels = [f"{k}={v}" for k, v in labels.items()]
    image = _DIGEST_RE.sub("", str(table.get("docker_image") or "").strip())
    named = [("image label", image), ("container_name", str(table.get("container_name") or ""))]
    named += [("label", str(label)) for label in labels]
    return [
        f"{where}: {what} exceeds {_MAX_LABEL} chars"
        for what, text in named
        if len(text) > _MAX_LABEL
    ]


def _audit_task_toml(file: Path, allowed: set[str]) -> list[str]:
    try:
        config = tomllib.loads(file.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return [f"task.toml: invalid TOML ({exc})"]
    hits: list[str] = []
    steps = config.get("steps")
    for part in (config, *(steps if isinstance(steps, list) else ())):
        for name in ("environment", "verifier", "agent"):
            section = part.get(name)
            if not isinstance(section, dict):
                continue
            nested = section.get("environment")
            if name == "verifier" and nested is not None:
                hits.append("task.toml: separate [verifier.environment] not allowed")
            for table in (section, nested if isinstance(nested, dict) else {}):
                hits += _long_labels("task.toml", table)
                env = table.get("env")
                for key, value in env.items() if isinstance(env, dict) else ():
                    if key in _RESERVED_ENV:
                        hits.append(f"task.toml: sets reserved {key!r}")
                    undeclared = sorted(_env_refs(str(value)) - allowed)
                    if undeclared:
                        hits.append(f"task.toml: {key!r} interpolates undeclared {undeclared}")
    return hits


def sanitize_compose_and_task(task_dir: Path, *, allow_task_env: Sequence[str] = ()) -> list[str]:
    """What ``task_dir``'s links, ``task.toml`` and Compose files ask for that is not allowed."""
    root = Path(task_dir)
    if not root.is_dir():
        return [f"task directory missing: {root}"]
    allowed = set(allow_task_env)
    hits = [f"{link}: link inside environment/" for link in environment_links(root)]
    for item in sorted(root.rglob("*")):
        if item.is_symlink() and not item.resolve().is_relative_to(root.resolve()):
            hits.append(f"{item.relative_to(root).as_posix()}: symlink escapes task dir")
    if (root / "task.toml").is_file():
        hits += _audit_task_toml(root / "task.toml", allowed)
    for name in ("docker-compose.yaml", "docker-compose.yml"):
        file = root / "environment" / name
        if file.is_file() or file.is_symlink():
            hits += _ComposeAudit(file, root, allowed).run()
    return hits


def assert_task_sandbox_safe(task_dir: Path, *, allow_task_env: Sequence[str] = ()) -> None:
    hits = sanitize_compose_and_task(task_dir, allow_task_env=allow_task_env)
    if hits:
        message = f"Sandbox audit rejected {Path(task_dir).name!r}: {'; '.join(hits)}"
        raise SandboxSecurityError(message, violations=hits, task_dir=Path(task_dir))


def read_harness_patch(patch_dir: Path | str) -> tuple[Path, str]:
    """A harness candidate's folder, checked, and the instructions it adds to every prompt."""
    folder = Path(patch_dir)
    if not folder.is_dir():
        raise ActuatorRefusal(f"Invalid harness patch dir: {folder}")
    root = folder.resolve()
    names = ("system_prompt.md", "tool_rules.yaml", "compaction_config.json")
    files = [folder / name for name in names if (folder / name).exists()]
    skills = folder / "skills"
    if skills.exists():
        if check_regular_dir(skills, within_root=root)[1]:
            raise ActuatorRefusal(f"Invalid skills dir: {skills}")
        files += [p for p in sorted(skills.rglob("*.md")) if p.is_file()]
    if not files:
        raise ActuatorRefusal(f"Harness patch dir {folder} has no allowlisted files.")
    texts = {}
    for file in files:
        if check_regular_file(file, within_root=root)[1]:
            raise ActuatorRefusal(f"Invalid patch file: {file}")
        try:
            texts[file.relative_to(folder).as_posix()] = file.read_text(encoding="utf-8").strip()
        except (OSError, ValueError) as exc:
            raise ActuatorRefusal(f"Unreadable patch file {file}: {exc}") from exc
    try:
        config = json.loads(texts.pop("compaction_config.json", "{}"))
    except ValueError as exc:
        raise ActuatorRefusal(f"{folder}/compaction_config.json: {exc}") from exc
    if not isinstance(config, dict):
        raise ActuatorRefusal(f"{folder}/compaction_config.json must be a JSON object.")
    parts = [texts.pop("system_prompt.md", ""), texts.pop("tool_rules.yaml", "")]
    rules = f"## Tool Rules\n{parts[1]}" if parts[1] else ""
    said = [f"## Skill ({name})\n{text}" for name, text in texts.items() if text]
    return root, "\n\n".join(part for part in (parts[0], *said, rules) if part)


def discover_harbor_tasks(dataset_dir: Path) -> list[Path]:
    """The task folders (those with a ``task.toml``) of a dataset, at most four levels down."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise (NotADirectoryError if root.exists() else FileNotFoundError)(
            f"Invalid Harbor dir: {root}"
        )

    def is_task(folder: Path) -> bool:
        file = folder / "task.toml"
        return file.is_file() and not file.is_symlink()

    def folders(parent: Path) -> list[Path]:
        return [
            child
            for child in parent.iterdir()
            if child.is_dir() and not child.is_symlink() and not child.name.startswith(".")
        ]

    tasks = root / "tasks"
    base = tasks if tasks.is_dir() and not tasks.is_symlink() else root
    level = folders(base)
    found = [folder for folder in level if is_task(folder)]
    if not found and base == root and is_task(root):
        return [root]
    if not found:
        for _ in range(3):
            level = [child for folder in level if not is_task(folder) for child in folders(folder)]
            found += [folder for folder in level if is_task(folder)]
    return sorted(found, key=lambda folder: (folder.name, folder.relative_to(root).as_posix()))


def _offline(section: Any, *, declare: bool = True) -> None:
    """Take a ``task.toml`` section's own network settings away; ``declare`` it offline."""
    if isinstance(section, dict):
        for key in _NETWORK_KEYS:
            section.pop(key, None)
        if declare:
            section["network_mode"] = _NO_NETWORK


def stage_isolated_task(task_dir: Path, dest: Path, *, docker_image: str | None = None) -> Path:
    """Copy a task to ``dest`` with every network off, on ``docker_image`` when one is given."""
    source = Path(task_dir)
    links = environment_links(source)
    if links:
        raise SandboxSecurityError(
            f"Task {source.name!r} has symlinks in environment/.",
            violations=links,
            task_dir=source,
        )
    try:
        config = tomllib.loads((source / "task.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SandboxSecurityError(
            f"Cannot read task.toml: {exc}", violations=(str(exc),), task_dir=source
        ) from None
    for name in ("environment", "agent", "verifier"):
        section = config.setdefault(name, {})
        if not isinstance(section, dict):
            raise SandboxSecurityError(f"task.toml [{name}] not a table", violations=(name,))
        _offline(section)
    _offline(config["verifier"].get("environment"))
    steps = config.get("steps")
    for step in steps if isinstance(steps, list) else ():
        _offline(step.get("agent"), declare=False)
        _offline(step.get("verifier"), declare=False)
        if isinstance(step.get("verifier"), dict):
            _offline(step["verifier"].get("environment"))
    if docker_image is not None:
        config["environment"]["docker_image"] = docker_image
    import toml

    text = toml.dumps(config)
    if tomllib.loads(text) != config:
        raise SandboxSecurityError(
            "task.toml does not survive the network-policy rewrite.", violations=("task.toml",)
        )
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(source, dest, symlinks=False)
        (dest / "task.toml").write_text(text, encoding="utf-8")
    except BaseException:  # the next attempt would take what is there for the whole task
        shutil.rmtree(dest, ignore_errors=True)
        raise
    return dest


def verify_trial_network_policy(trial: Any, *, agent_hosts: Sequence[str] = ()) -> None:
    """Refuse ``trial`` unless Harbor plans to isolate it from everything but ``agent_hosts``."""
    from harbor.models.task.config import NetworkMode

    plan_for = getattr(trial, "_network_plan", None)
    able = trial.agent_environment.capabilities
    if not callable(plan_for) or not (
        able.disable_internet and able.network_allowlist and able.dynamic_network_policy
    ):
        raise HarborPolicyUnavailable("Harbor egress control or _network_plan unavailable.")
    wanted = sorted(agent_hosts)
    offline = NetworkMode.NO_NETWORK
    bad: list[str] = []
    for step in getattr(trial.task.config, "steps", None) or [None]:
        plan = plan_for(step)
        closed = (plan.agent_env_baseline, plan.verifier_phase, plan.verifier_env_baseline)
        if any(phase is not None and phase.network_mode != offline for phase in closed):
            bad.append(f"non-isolated baseline/verifier: {plan}")
        phase = plan.agent_phase
        listed = phase.network_mode == NetworkMode.ALLOWLIST
        if not (
            (listed and sorted(phase.allowed_hosts) == wanted)
            if wanted
            else phase.network_mode == offline
        ):
            bad.append(f"agent phase {phase}")
    if bad:
        raise SandboxSecurityError(
            f"Refused non-isolated network plan: {'; '.join(bad)}", violations=bad
        )


def build_container_env(
    target: HarnessTarget,
    *,
    proxy_url: str,
    traj_token: str,
    host_env: Mapping[str, str] | None = None,
    task_env: Mapping[str, str] | None = None,
    harness_patch_dir: Path | str | None = None,
) -> dict[str, str]:
    """Everything a task container's environment holds: no host variable gets in undeclared."""
    if not proxy_url.startswith(("http://", "https://")) or not re.fullmatch(r"\S+", traj_token):
        raise SandboxSecurityError("invalid proxy_url or traj_token", violations=("invalid creds",))
    allowed = set(target.allow_task_env)
    safe = allowed | set(CONTAINER_ENV)
    host = os.environ if host_env is None else host_env
    hits = [f"reserved {name!r}" for name in sorted(allowed & _RESERVED_ENV)]
    if _env_refs(proxy_url) or _env_refs(traj_token):
        hits.append("unexpanded ref in proxy_url or traj_token")
    env = {
        **CONTAINER_ENV,
        "OPENAI_BASE_URL": proxy_url,
        "OPENAI_API_KEY": traj_token,
        "ANTHROPIC_BASE_URL": proxy_url,
        "ANTHROPIC_API_KEY": traj_token,
    }
    if harness_patch_dir is not None:
        env.update(
            ACTUATOR_HARNESS_PATCH_DIR=_PATCH_MOUNT,
            ACTUATOR_SYSTEM_PROMPT_FILE=f"{_PATCH_MOUNT}/system_prompt.md",
            ACTUATOR_SKILLS_DIR=f"{_PATCH_MOUNT}/skills",
            ACTUATOR_TOOL_RULES_FILE=f"{_PATCH_MOUNT}/tool_rules.yaml",
        )
        if (Path(harness_patch_dir) / "compaction_config.json").is_file():
            env["ACTUATOR_COMPACTION_CONFIG_FILE"] = f"{_PATCH_MOUNT}/compaction_config.json"
    for name in sorted(allowed - _RESERVED_ENV):
        if name in host:
            env[name] = str(host[name])
            if _env_refs(env[name]) - safe:
                hits.append(f"undeclared ref in {name!r}")
    known = {**CONTAINER_ENV, **host}
    for name, value in (task_env or {}).items():
        refs = _env_refs(str(value))
        unset = sorted(refs - set(known))
        if name in _RESERVED_ENV or name not in allowed or refs - safe:
            hits.append(f"disallowed task_env {name!r}")
        elif unset:
            hits.append(f"task_env {name!r} references {unset}, which is not set")
        else:
            env[name] = _ENV_REF.sub(lambda ref: str(known[ref[1] or ref[2]]), str(value))
    if hits:
        raise SandboxSecurityError(
            f"Refused unsafe container env: {'; '.join(hits)}", violations=hits
        )
    return env


def build_hardened_compose_overlay(
    target: HarnessTarget,
    *,
    run_id: str,
    run_network: str,
    harness_patch_dir: Path | str | None = None,
) -> dict[str, Any]:
    """The Compose file laid over a task's own: limits, dropped privileges, the run's network."""
    if (
        run_network.lower() in ("host", "none", "bridge")
        or not _SAFE_IDENT.fullmatch(run_network)
        or not _SAFE_IDENT.fullmatch(run_id)
    ):
        raise SandboxSecurityError(
            f"unsafe network/run_id ({run_network!r}, {run_id!r})", violations=("unsafe network",)
        )
    if target.pids_limit < 1 or target.memory_mb < 64:
        raise ValueError("invalid pids_limit or memory_mb")
    main: dict[str, Any] = {
        "cap_drop": list(TASK_CAP_DROP),
        "security_opt": ["no-new-privileges:true"],
        "pids_limit": int(target.pids_limit),
        "mem_limit": f"{int(target.memory_mb)}m",
        "memswap_limit": f"{int(target.memory_mb)}m",
        "stop_signal": "SIGKILL",  # it only sleeps, and Docker waits 10 s for it to end by itself
        "labels": {"actuator.run_id": run_id},
    }
    if harness_patch_dir is not None:
        main["volumes"] = [f"{Path(harness_patch_dir).resolve()}:{_PATCH_MOUNT}:ro"]
    network = {"name": run_network, "external": True}
    return {"services": {"main": main}, "networks": {"default": network}}


def create_run_network(run_id: str, *, wait_s: float = 1800.0) -> str:
    """An internal Docker network without a gateway; waits while Docker is out of addresses."""
    _refuse_container_runs()
    if not _SAFE_IDENT.fullmatch(run_id):
        raise SandboxSecurityError(f"invalid run_id {run_id!r}", violations=(run_id,))
    status = docker_status(timeout=30.0)
    if status.reason == "missing":
        raise ActuatorRefusal("Docker is not on PATH.", code="docker_unavailable")
    if status.release is None or status.release < (28, 0):
        raise ActuatorRefusal("Agent tasks need Docker Engine 28.0+.", code="docker_too_old")
    name = f"actuator-{run_id}"
    isolated = ["--driver", "bridge", "--internal", "--ipv6=false", "--opt", f"{_GW_OPT}=isolated"]
    label = ["--label", f"actuator.run_id={run_id}"]
    end = time.monotonic() + wait_s
    while True:
        made, said = docker_said("network", "create", *isolated, *label, name)
        if made:
            break
        full = "predefined address pools" in said or "non-overlapping" in said
        if not full or time.monotonic() >= end:
            raise ActuatorRefusal(
                f"Docker network create failed: {said[-300:]}", code="docker_network_unavailable"
            )
        time.sleep(random.uniform(5.0, 15.0))
    info = docker_inspect("network", name) or {}
    ranges = (info.get("IPAM") or {}).get("Config") or []
    if not (
        info.get("Internal") is True
        and (info.get("Options") or {}).get(_GW_OPT) == "isolated"
        and not any(entry.get("Gateway") for entry in ranges)
        and not info.get("EnableIPv6")
    ):
        docker("network", "rm", name)
        raise ActuatorRefusal(
            f"Docker network {name} is not isolated.", code="docker_network_unavailable"
        )
    return name


def start_relay(run_id: str, network: str, sock: Path) -> str:
    """Start the container that carries the run's network to the capture guard's socket."""
    _refuse_container_runs()
    if not (_SAFE_IDENT.fullmatch(run_id) and _SAFE_IDENT.fullmatch(network)):
        raise SandboxSecurityError("invalid relay args", violations=("invalid relay args",))
    if docker_inspect("image", RELAY_IMAGE) is None:
        pulled, said = docker_said("pull", "--quiet", RELAY_IMAGE, timeout=900)
        if not pulled:
            raise ActuatorRefusal(
                f"Could not pull relay image {RELAY_IMAGE}: {said[-300:]}", code="relay_unavailable"
            )
    place = ["--label", f"actuator.run_id={run_id}", "--network", network]
    user = ["--user", f"{os.getuid()}:{os.getgid()}"]
    locked = ["--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true"]
    confined = [*place, *user, *locked]
    named = ["--name", f"actuator-relay-{run_id}", "--network-alias", RELAY_ALIAS]
    limits = ["--pids-limit", "64", "--memory", "64m", "--memory-swap", "64m"]
    mount = ["--volume", f"{sock.parent}:/relay:ro"]
    route = ["-L", f"tcp://:{_RELAY_PORT}", "-F", f"unix:///relay/{sock.name}"]
    relay = ["run", "--detach", *named, *confined, *limits, *mount, RELAY_IMAGE, *route]
    started, said = docker_said(*relay, timeout=120)
    if not started:
        raise ActuatorRefusal(
            f"Capture relay start failed: {said[-300:]}", code="relay_unavailable"
        )
    url = f"http://{RELAY_ALIAS}:{_RELAY_PORT}"
    limits = ["--pids-limit", "16", "--memory", "32m"]
    asks = ["-q", "-O", "/dev/null", "-T", "5"]
    wget = ["--entrypoint", "wget", RELAY_IMAGE, *asks, f"{url}/healthz"]
    probe = ["run", "--rm", *confined, *limits, *wget]
    for _ in range(10):
        if docker_said(*probe)[0]:
            return url
        time.sleep(1.0)
    raise ActuatorRefusal(
        "Task containers could not reach capture relay.", code="relay_unavailable"
    )


def ensure_network_isolation_probe(attempts: int = 3) -> None:
    """Ask Harbor whether this kernel can filter container traffic; it caches one failed answer."""
    try:
        from harbor.environments.docker.docker import DockerEnvironment

        probe = DockerEnvironment.__dict__["_egress_control_kernel_support"].__func__
    except (ImportError, KeyError, AttributeError):
        return
    for _ in range(attempts):
        if probe(DockerEnvironment):
            return
        probe.cache_clear()
    raise ActuatorRefusal(
        "Docker did not show that it can keep a container off the network, and an agent must not "
        "reach it. If this machine is very busy, run this again when it is quieter; if not, its "
        "kernel cannot filter container traffic (nftables).",
        code="docker_network_isolation_unavailable",
    )


def stage_trials_dir(run_id: str) -> Path:
    """A new folder only this user can read, under ``ACTUATOR_TASKS_PARENT`` when that is set."""
    declared = os.environ.get("ACTUATOR_TASKS_PARENT")
    base = ensure_secure_dir(Path(declared)) if declared else None
    return Path(tempfile.mkdtemp(prefix=f"actuator-tasks-{run_id[:16]}-", dir=base))


def cleanup_run_containers(run_id: str, trials_dir: Path | None = None) -> None:
    """Remove the containers and networks labelled with ``run_id`` or started from ``trials_dir``."""
    from actuator.runtime.launch import remove_task_containers

    remove_task_containers(trials_dir, run_id=run_id)

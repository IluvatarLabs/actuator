"""Hardened Docker/Harbor sandbox security, static auditing, network isolation, and task staging.

Pure stdlib at module import time (lazy ``yaml``, ``toml``, and ``harbor`` imports only
when compose auditing or live Harbor trial staging executes).
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.trl._harbor_sandbox_audit import (
    ALLOWED_PATCH_FILES,
    MAX_IMAGE_LABEL_LEN,
    MINIMAL_CONTAINER_ENV_KEYS,
    RESERVED_PATCH_ENV_KEYS,
    RESERVED_PROXY_ENV_KEYS,
    HarborPolicyUnavailable,
    SandboxSecurityError,
    _ALLOWED_COMPOSE_TOP_KEYS as _ALLOWED_COMPOSE_TOP_KEYS,
    _ALLOWED_MAIN_SERVICE_KEYS as _ALLOWED_MAIN_SERVICE_KEYS,
    _ALLOWED_SECURITY_OPTS as _ALLOWED_SECURITY_OPTS,
    _CONTAINER_PATCH_MOUNT,
    _DIGEST_SUFFIX_RE as _DIGEST_SUFFIX_RE,
    _ENV_INTERPOLATION_RE as _ENV_INTERPOLATION_RE,
    _FORBIDDEN_HOST_MOUNT_EXACT as _FORBIDDEN_HOST_MOUNT_EXACT,
    _FORBIDDEN_HOST_MOUNT_SEGMENTS as _FORBIDDEN_HOST_MOUNT_SEGMENTS,
    _RESERVED_ENV_KEYS,
    _SIMPLE_ENV_VAR_RE as _SIMPLE_ENV_VAR_RE,
    _TASK_COMPOSE_NAMES as _TASK_COMPOSE_NAMES,
    _assert_safe_patch_target as _assert_safe_patch_target,
    _audit_compose_environment as _audit_compose_environment,
    _audit_env_file as _audit_env_file,
    _audit_main_service as _audit_main_service,
    _audit_task_compose as _audit_task_compose,
    _audit_task_toml as _audit_task_toml,
    _audit_volume_mount as _audit_volume_mount,
    _check_image_and_label_lengths as _check_image_and_label_lengths,
    _collect_allowlisted_patch_files,
    _compose_strings as _compose_strings,
    _extract_env_refs,
    _is_tests_mount as _is_tests_mount,
    assert_task_sandbox_safe,
    ensure_secure_dir,
    environment_links,
    sanitize_compose_and_task,
    validate_harness_patch_dir,
    write_secure_json,
    write_secure_text,
)
from actuator.adapters.trl._harbor_sandbox_docker import (
    ISOLATION_POLICY,
    RELAY_IMAGE,
    TASK_CAP_DROP,
    _INTERNAL_HEALTH_HEADER as _INTERNAL_HEALTH_HEADER,
    _ISOLATED_GATEWAY_OPTION as _ISOLATED_GATEWAY_OPTION,
    _MIN_DOCKER as _MIN_DOCKER,
    _POOL_EXHAUSTED_MARKERS as _POOL_EXHAUSTED_MARKERS,
    _POOL_RETRY_S as _POOL_RETRY_S,
    _RELAY_ALIAS as _RELAY_ALIAS,
    _RELAY_PORT as _RELAY_PORT,
    _RELAY_SOCKET as _RELAY_SOCKET,
    _SAFE_DOCKER_IDENT_RE as _SAFE_DOCKER_IDENT_RE,
    _TASKS_PARENT_ENV as _TASKS_PARENT_ENV,
    _docker_server_version as _docker_server_version,
    _ensure_relay_image as _ensure_relay_image,
    _network_is_isolated as _network_is_isolated,
    _refuse_container_runs as _refuse_container_runs,
    build_hardened_compose_overlay,
    cleanup_run_containers,
    create_run_network,
    ensure_network_isolation_probe,
    stage_trials_dir,
    start_capture_relay,
    stop_capture_relay,
    stop_cleanly_on_sigterm,
)
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import HarnessTarget

__all__ = [
    "ALLOWED_PATCH_FILES",
    "ISOLATION_POLICY",
    "MAX_IMAGE_LABEL_LEN",
    "MINIMAL_CONTAINER_ENV_KEYS",
    "RELAY_IMAGE",
    "RESERVED_PATCH_ENV_KEYS",
    "RESERVED_PROXY_ENV_KEYS",
    "TASK_CAP_DROP",
    "HarborPolicyUnavailable",
    "SandboxSecurityError",
    "assert_task_sandbox_safe",
    "build_container_env",
    "build_hardened_compose_overlay",
    "build_request_sampling_overrides",
    "cleanup_run_containers",
    "create_run_network",
    "discover_harbor_tasks",
    "ensure_network_isolation_probe",
    "ensure_secure_dir",
    "environment_links",
    "isolated_task_config",
    "load_harness_patch_overlay",
    "sanitize_compose_and_task",
    "stage_isolated_task",
    "stage_trials_dir",
    "start_capture_relay",
    "stop_capture_relay",
    "stop_cleanly_on_sigterm",
    "validate_harness_patch_dir",
    "verify_trial_network_policy",
    "write_secure_json",
    "write_secure_text",
]

_VALID_REASONING_EFFORTS: frozenset[str] = frozenset(
    {"off", "none", "on", "low", "medium", "high", "xhigh"}
)
_DEFAULT_CONTAINER_ENV: dict[str, str] = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": "/root",
    "LANG": "C.UTF-8",
    "TERM": "xterm-256color",
}
_NO_NETWORK = "no-network"
_NETWORK_POLICY_KEYS: tuple[str, ...] = ("network_mode", "allowed_hosts", "allow_internet")
_MAX_DISCOVERY_DEPTH = 4


def discover_harbor_tasks(dataset_dir: Path) -> list[Path]:
    """Discover Harbor task directories containing ``task.toml`` using pure stdlib."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Harbor dataset directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Harbor dataset path is not a directory: {root}")
    resolved_root = root.resolve()
    search_base = (
        root / "tasks" if (root / "tasks").is_dir() and not (root / "tasks").is_symlink() else root
    )

    def _safe_dir(p: Path) -> bool:
        if p.name.startswith(".") or p.is_symlink() or not p.is_dir():
            return False
        try:
            return p.resolve().is_relative_to(resolved_root)
        except OSError:
            return False

    direct = [
        c
        for c in sorted(search_base.iterdir(), key=lambda p: p.name)
        if _safe_dir(c) and (c / "task.toml").is_file() and not (c / "task.toml").is_symlink()
    ]
    if direct:
        return sorted(direct, key=lambda p: (p.name, p.relative_to(root).as_posix()))
    if (
        search_base == root
        and (root / "task.toml").is_file()
        and not (root / "task.toml").is_symlink()
    ):
        return [root]

    found: list[Path] = []

    def _walk(folder: Path, depth: int) -> None:
        for child in sorted(folder.iterdir(), key=lambda p: p.name):
            if not _safe_dir(child):
                continue
            if (child / "task.toml").is_file() and not (child / "task.toml").is_symlink():
                found.append(child)
            elif depth < _MAX_DISCOVERY_DEPTH:
                _walk(child, depth + 1)

    _walk(search_base, 1)
    return sorted(found, key=lambda p: (p.name, p.relative_to(root).as_posix()))


def load_harness_patch_overlay(patch_dir: Path | str) -> str:
    """Load ``system_prompt.md``, ``skills/*.md``, and ``tool_rules.yaml`` into one overlay block."""
    resolved = validate_harness_patch_dir(patch_dir)
    found = _collect_allowlisted_patch_files(resolved)
    sections: list[str] = []
    if found["system_prompt"] is not None:
        text = found["system_prompt"].read_text(encoding="utf-8").strip()
        if text:
            sections.append(text)
    for skill_path in found["skills"]:
        skill_text = skill_path.read_text(encoding="utf-8").strip()
        if skill_text:
            sections.append(
                f"## Skill ({skill_path.relative_to(resolved).as_posix()})\n{skill_text}"
            )
    if found["tool_rules"] is not None:
        rules_text = found["tool_rules"].read_text(encoding="utf-8").strip()
        if rules_text:
            sections.append(f"## Tool Rules\n{rules_text}")
    return "\n\n".join(sections)


def build_request_sampling_overrides(
    *, seed: int | None = None, reasoning_effort: str | None = None
) -> dict[str, Any]:
    """Build per-trajectory request overrides for ``seed`` and ``reasoning_effort``."""
    overrides: dict[str, Any] = {}
    if seed is not None:
        overrides["seed"] = int(seed)
    if reasoning_effort is not None and str(reasoning_effort).strip():
        eff = str(reasoning_effort).strip().lower()
        if eff not in _VALID_REASONING_EFFORTS:
            raise ActuatorRefusal(
                (
                    f"Unsupported reasoning_effort {reasoning_effort!r}; expected one of "
                    f"{', '.join(sorted(_VALID_REASONING_EFFORTS))}."
                ),
                code="refused",
                facts={"reasoning_effort": reasoning_effort},
            )
        if eff in ("off", "none"):
            overrides["chat_template_kwargs"] = {"enable_thinking": False}
        elif eff == "on":
            overrides["chat_template_kwargs"] = {"enable_thinking": True}
        else:
            overrides["reasoning_effort"] = eff
    return overrides


def isolated_task_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Rewrite a parsed ``task.toml`` so every phase uses ``no-network``."""
    out = copy.deepcopy(dict(cfg))

    def _clean(table: Any) -> dict[str, Any] | None:
        if not isinstance(table, dict):
            return None
        for key in _NETWORK_POLICY_KEYS:
            table.pop(key, None)
        return table

    for name in ("environment", "agent", "verifier"):
        section = out.setdefault(name, {})
        if not isinstance(section, dict):
            raise SandboxSecurityError(
                f"task.toml [{name}] is not a table",
                violations=(f"task.toml [{name}] is not a table",),
            )
        _clean(section)
        section["network_mode"] = _NO_NETWORK
    verifier_env = _clean(out["verifier"].get("environment"))
    if verifier_env is not None:
        verifier_env["network_mode"] = _NO_NETWORK
    for step in out.get("steps") if isinstance(out.get("steps"), list) else ():
        if isinstance(step, dict):
            _clean(step.get("agent"))
            sv = _clean(step.get("verifier"))
            if sv is not None:
                se = _clean(sv.get("environment"))
                if se is not None:
                    se["network_mode"] = _NO_NETWORK
    return out


def stage_isolated_task(task_dir: Path, dest: Path, *, docker_image: str | None = None) -> Path:
    """Copy ``task_dir`` to ``dest`` with :func:`isolated_task_config` written into ``task.toml``."""
    src = Path(task_dir)
    out = Path(dest)
    links = environment_links(src)
    if links:
        raise SandboxSecurityError(
            f"Task {src.name!r} has links inside environment/ ({', '.join(links[:3])}).",
            violations=tuple(f"environment/ link: {ln}" for ln in links),
            task_dir=src,
        )
    try:
        with (src / "task.toml").open("rb") as handle:
            cfg = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SandboxSecurityError(
            f"Cannot read {src / 'task.toml'}: {exc}",
            violations=(f"unreadable task.toml: {exc}",),
            task_dir=src,
        ) from None
    forced = isolated_task_config(cfg)
    if docker_image is not None:
        forced["environment"]["docker_image"] = docker_image
    import toml

    text = toml.dumps(forced)
    if json.loads(json.dumps(tomllib.loads(text), default=str, sort_keys=True)) != json.loads(
        json.dumps(forced, default=str, sort_keys=True)
    ):
        raise SandboxSecurityError(
            f"Could not rewrite {src / 'task.toml'} with Actuator's network policy.",
            violations=("task.toml does not survive the network-policy rewrite",),
            task_dir=src,
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, out, symlinks=False)
    (out / "task.toml").write_text(text, encoding="utf-8")
    return out


def verify_trial_network_policy(trial: Any, *, agent_hosts: Sequence[str] = ()) -> None:
    """Refuse a Harbor trial unless its effective network plan matches Actuator's isolation policy."""
    from harbor.models.task.config import NetworkMode

    plan_for = getattr(trial, "_network_plan", None)
    if not callable(plan_for):
        raise HarborPolicyUnavailable(
            (
                "This Harbor release does not expose _network_plan; install harbor 0.25. "
                "Nothing was run."
            )
        )
    caps = trial.agent_environment.capabilities
    if not (caps.disable_internet and caps.network_allowlist and caps.dynamic_network_policy):
        raise HarborPolicyUnavailable(
            "Harbor's egress control is not active on this computer. Nothing was run."
        )
    wanted = sorted(str(h).strip().lower().rstrip(".") for h in agent_hosts if str(h).strip())
    problems: list[str] = []
    for step in list(getattr(trial.task.config, "steps", None) or ()) or [None]:
        where = "the task" if step is None else f"step {step.name!r}"
        plan = plan_for(step)
        if plan.agent_env_baseline.network_mode != NetworkMode.NO_NETWORK:
            problems.append(f"{where}: the container starts with {plan.agent_env_baseline}")
        phase = plan.agent_phase
        if wanted:
            if phase.network_mode != NetworkMode.ALLOWLIST or sorted(phase.allowed_hosts) != wanted:
                problems.append(f"{where}: the agent phase allows {phase} instead of {wanted}")
        elif phase.network_mode != NetworkMode.NO_NETWORK:
            problems.append(f"{where}: the agent phase allows {phase} instead of no network")
        if plan.verifier_phase.network_mode != NetworkMode.NO_NETWORK:
            problems.append(f"{where}: the verifier phase allows {plan.verifier_phase}")
        sep = plan.verifier_env_baseline
        if (sep) is not None and sep.network_mode != NetworkMode.NO_NETWORK:
            problems.append(f"{where}: the separate verifier container starts with {sep}")
    if problems:
        raise SandboxSecurityError(
            "Refused task container with non-isolated network plan: " + "; ".join(problems),
            violations=problems,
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
    """Build the minimal allowlisted container environment with scoped proxy credentials."""
    if not isinstance(proxy_url, str) or not proxy_url.startswith(("http://", "https://")):
        raise SandboxSecurityError(
            f"invalid proxy_url {proxy_url!r}", violations=(f"invalid proxy_url: {proxy_url!r}",)
        )
    if not isinstance(traj_token, str) or not traj_token or any(ch.isspace() for ch in traj_token):
        raise SandboxSecurityError(
            "traj_token must be non-empty without whitespace",
            violations=("missing or malformed traj_token",),
        )

    allowed_extra = tuple(target.allow_task_env)
    allowed_set = set(allowed_extra)
    safe_refs = allowed_set | set(MINIMAL_CONTAINER_ENV_KEYS)
    violations: list[str] = [
        f"allow_task_env cannot override managed key {k!r}"
        for k in allowed_extra
        if k in _RESERVED_ENV_KEYS
    ]
    for fname, val in (("proxy_url", proxy_url), ("traj_token", traj_token)):
        refs = _extract_env_refs(val)
        if refs:
            violations.append(f"{fname} contains unexpanded env reference(s): {sorted(refs)}")

    source_env: Mapping[str, str] = os.environ if host_env is None else host_env
    env: dict[str, str] = {
        **_DEFAULT_CONTAINER_ENV,
        "OPENAI_BASE_URL": proxy_url,
        "OPENAI_API_KEY": traj_token,
        "ANTHROPIC_BASE_URL": proxy_url,
        "ANTHROPIC_API_KEY": traj_token,
    }
    if harness_patch_dir is not None:
        resolved_patch = validate_harness_patch_dir(harness_patch_dir)
        env.update(
            {
                "ACTUATOR_HARNESS_PATCH_DIR": _CONTAINER_PATCH_MOUNT,
                "ACTUATOR_SYSTEM_PROMPT_FILE": f"{_CONTAINER_PATCH_MOUNT}/system_prompt.md",
                "ACTUATOR_SKILLS_DIR": f"{_CONTAINER_PATCH_MOUNT}/skills",
                "ACTUATOR_TOOL_RULES_FILE": f"{_CONTAINER_PATCH_MOUNT}/tool_rules.yaml",
            }
        )
        if (resolved_patch / "compaction_config.json").is_file():
            env["ACTUATOR_COMPACTION_CONFIG_FILE"] = (
                f"{_CONTAINER_PATCH_MOUNT}/compaction_config.json"
            )

    for key in allowed_extra:
        if key not in _RESERVED_ENV_KEYS and key in source_env:
            val = str(source_env[key])
            leaked = _extract_env_refs(val) - safe_refs
            if leaked:
                violations.append(
                    f"env var {key!r} contains undeclared interpolation {sorted(leaked)}"
                )
            else:
                env[key] = val

    for key, raw_val in (task_env or {}).items():
        if key in _RESERVED_ENV_KEYS:
            violations.append(f"task env cannot override managed key {key!r}")
            continue
        text = str(raw_val)
        refs = _extract_env_refs(text)
        undeclared = sorted(refs - safe_refs)
        if undeclared:
            violations.append(
                f"task env {key!r} references undeclared host env var(s): {undeclared}"
            )
            continue
        if refs:
            expanded = text
            for ref in refs:
                if ref in source_env or ref in _DEFAULT_CONTAINER_ENV:
                    rep = str(source_env[ref]) if ref in source_env else _DEFAULT_CONTAINER_ENV[ref]
                    expanded = re.sub(
                        rf"\$\{{{re.escape(ref)}(?:[:-][^}}]*)?\}}|\${re.escape(ref)}\b",
                        lambda _m, v=rep: v,
                        expanded,
                    )
                else:
                    violations.append(
                        f"task env {key!r} references allowed var {ref!r} which is not set"
                    )
            if key in allowed_set:
                env[key] = expanded
        elif key in allowed_set:
            env[key] = text
        else:
            violations.append(f"task env key {key!r} is not in allow_task_env")

    if violations:
        raise SandboxSecurityError(
            "Refused unsafe container environment: " + "; ".join(violations), violations=violations
        )
    return env

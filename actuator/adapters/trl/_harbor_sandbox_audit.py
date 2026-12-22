"""Sandbox security exceptions, secure file I/O, patch validation, and static task auditing."""

from __future__ import annotations

import json
import os
import posixpath
import re
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_text as _io_atomic_write_text

MINIMAL_CONTAINER_ENV_KEYS: tuple[str, ...] = ("PATH", "HOME", "LANG", "TERM")
RESERVED_PROXY_ENV_KEYS: frozenset[str] = frozenset(
    {"OPENAI_BASE_URL", "OPENAI_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY"}
)
RESERVED_PATCH_ENV_KEYS: frozenset[str] = frozenset(
    {
        "ACTUATOR_HARNESS_PATCH_DIR",
        "ACTUATOR_SYSTEM_PROMPT_FILE",
        "ACTUATOR_SKILLS_DIR",
        "ACTUATOR_TOOL_RULES_FILE",
        "ACTUATOR_COMPACTION_CONFIG_FILE",
    }
)
_RESERVED_ENV_KEYS: frozenset[str] = RESERVED_PROXY_ENV_KEYS | RESERVED_PATCH_ENV_KEYS
ALLOWED_PATCH_FILES: tuple[str, ...] = (
    "system_prompt.md",
    "skills",
    "tool_rules.yaml",
    "compaction_config.json",
)
_CONTAINER_PATCH_MOUNT = "/actuator/harness_patch"
MAX_IMAGE_LABEL_LEN: int = 100

_ENV_INTERPOLATION_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?:[:?+-][^}]*)?\}")
_SIMPLE_ENV_VAR_RE = re.compile(r"(?<!\$)\$([A-Za-z_][A-Za-z0-9_]*)")
_DIGEST_SUFFIX_RE = re.compile(r"@sha256:[0-9a-f]{64}\Z")

_FORBIDDEN_HOST_MOUNT_EXACT: frozenset[str] = frozenset(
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
_FORBIDDEN_HOST_MOUNT_SEGMENTS: tuple[str, ...] = (
    "docker.sock",
    "podman.sock",
    ".ssh",
    ".aws",
    ".kube",
    ".gnupg",
    ".docker",
)
_ALLOWED_SECURITY_OPTS: frozenset[str] = frozenset(
    {"no-new-privileges", "no-new-privileges:true", "no-new-privileges=true"}
)
_TASK_COMPOSE_NAMES: tuple[str, ...] = ("docker-compose.yaml", "docker-compose.yml")
_ALLOWED_COMPOSE_TOP_KEYS: frozenset[str] = frozenset({"services", "volumes", "version", "name"})
_ALLOWED_MAIN_SERVICE_KEYS: frozenset[str] = frozenset(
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


class SandboxSecurityError(ActuatorRefusal):
    """Raised when a task sandbox, compose file, proxy setting, or env fails security checks."""

    def __init__(
        self, message: str, *, violations: Sequence[str] = (), task_dir: Path | None = None
    ) -> None:
        self.violations = tuple(violations)
        self.task_dir = task_dir
        facts: dict[str, Any] = {"violations": list(self.violations)}
        if task_dir is not None:
            facts["task_dir"] = str(task_dir)
        super().__init__(message, code="refused", facts=facts)


class HarborPolicyUnavailable(ActuatorRefusal):
    """Raised when this computer's Harbor cannot apply Actuator's network isolation policy."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="harbor_network_policy_unavailable")


def ensure_secure_dir(path: Path) -> Path:
    """Create ``path`` if absent and enforce ``0700`` owner-only directory permissions."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(target, 0o700)
    return target


def write_secure_text(path: Path, text: str) -> Path:
    """Write ``text`` atomically with ``0700`` parent directory and ``0600`` file mode."""
    target = Path(path)
    ensure_secure_dir(target.parent)
    return _io_atomic_write_text(target, text, mode=0o600, dir_mode=0o700)


def write_secure_json(path: Path, payload: Any) -> Path:
    """Serialize JSON atomically with ``0700`` parent directory and ``0600`` file mode."""
    return write_secure_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _assert_safe_patch_target(candidate: Path, resolved_root: Path, patch_root: Path) -> Path:
    if candidate.is_symlink():
        try:
            resolved = candidate.resolve()
        except OSError as exc:
            raise ActuatorRefusal(
                f"Harness patch contains unreadable symlink: {candidate}",
                code="refused",
                facts={"harness_patch_dir": str(patch_root)},
            ) from exc
        if not resolved.is_relative_to(resolved_root):
            raise ActuatorRefusal(
                f"Harness patch symlink escapes patch directory: {candidate}",
                code="refused",
                facts={"harness_patch_dir": str(patch_root)},
            )
    return candidate


def _collect_allowlisted_patch_files(patch_root: Path) -> dict[str, Any]:
    resolved_root = patch_root.resolve()
    found: dict[str, Any] = {
        "system_prompt": None,
        "skills": [],
        "tool_rules": None,
        "compaction_config": None,
    }
    for key, fname in (
        ("system_prompt", "system_prompt.md"),
        ("tool_rules", "tool_rules.yaml"),
        ("compaction_config", "compaction_config.json"),
    ):
        cand = patch_root / fname
        if cand.exists():
            if not cand.is_file():
                raise ActuatorRefusal(
                    f"Harness patch {fname!r} is not a regular file: {cand}",
                    code="refused",
                    facts={"harness_patch_dir": str(patch_root)},
                )
            found[key] = _assert_safe_patch_target(cand, resolved_root, patch_root)
    skills_dir = patch_root / "skills"
    if skills_dir.exists():
        _assert_safe_patch_target(skills_dir, resolved_root, patch_root)
        if not skills_dir.is_dir():
            raise ActuatorRefusal(
                f"Harness patch 'skills' must be a directory: {skills_dir}",
                code="refused",
                facts={"harness_patch_dir": str(patch_root)},
            )
        found["skills"] = [
            _assert_safe_patch_target(p, resolved_root, patch_root)
            for p in sorted(skills_dir.rglob("*.md"))
            if p.is_file()
        ]
    return found


def validate_harness_patch_dir(patch_dir: Path | str) -> Path:
    """Validate that ``patch_dir`` exists and contains readable allowlisted harness files."""
    target = Path(patch_dir)
    if not target.exists():
        raise ActuatorRefusal(
            f"Harness patch directory does not exist: {target}",
            code="refused",
            facts={"harness_patch_dir": str(target)},
        )
    if not target.is_dir():
        raise ActuatorRefusal(
            f"Harness patch path is not a directory: {target}",
            code="refused",
            facts={"harness_patch_dir": str(target)},
        )
    found = _collect_allowlisted_patch_files(target)
    all_files = [
        f
        for f in (found["system_prompt"], found["tool_rules"], found["compaction_config"])
        if f is not None
    ] + found["skills"]
    if not all_files:
        raise ActuatorRefusal(
            f"Harness patch directory {target} contains no allowlisted harness files.",
            code="refused",
            facts={"harness_patch_dir": str(target), "allowlist": list(ALLOWED_PATCH_FILES)},
        )
    for fp in all_files:
        try:
            content = fp.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ActuatorRefusal(
                f"Harness patch file is unreadable ({fp}): {exc}",
                code="refused",
                facts={"harness_patch_dir": str(target), "file": str(fp)},
            ) from exc
        if fp.name == "compaction_config.json":
            try:
                parsed = json.loads(content)
            except ValueError as exc:
                raise ActuatorRefusal(
                    f"Harness patch compaction_config.json is not valid JSON ({fp}): {exc}",
                    code="refused",
                    facts={"harness_patch_dir": str(target), "file": str(fp)},
                ) from exc
            if not isinstance(parsed, dict):
                raise ActuatorRefusal(
                    f"Harness patch compaction_config.json must be a JSON object ({fp}).",
                    code="refused",
                    facts={"harness_patch_dir": str(target), "file": str(fp)},
                )
    return target.resolve()


def environment_links(task_dir: Path) -> list[str]:
    """Return every symlink inside ``task_dir/environment`` relative to ``task_dir``."""
    root = Path(task_dir)
    env_dir = root / "environment"
    if not env_dir.is_dir() or env_dir.is_symlink():
        return ["environment"] if env_dir.is_symlink() else []
    return sorted(p.relative_to(root).as_posix() for p in env_dir.rglob("*") if p.is_symlink())


def _extract_env_refs(value: str) -> set[str]:
    return set(_ENV_INTERPOLATION_RE.findall(value)) | set(_SIMPLE_ENV_VAR_RE.findall(value))


def _is_tests_mount(source: str, target: str, compose_dir: Path, task_root: Path) -> bool:
    norm_target = posixpath.normpath(target.strip().replace("\\", "/")) if target.strip() else ""
    if norm_target == "/tests" or norm_target.startswith("/tests/"):
        return True
    if source and not _extract_env_refs(source) and source.strip().startswith((".", "/")):
        src_clean = source.strip()
        cand = (
            Path(src_clean).resolve()
            if src_clean.startswith("/")
            else (compose_dir / src_clean).resolve()
        )
        tests_dir = (task_root / "tests").resolve()
        return cand == tests_dir or cand.is_relative_to(tests_dir)
    return False


def _audit_volume_mount(
    entry: Any,
    *,
    rel_file: str,
    svc_name: str,
    compose_dir: Path,
    task_root: Path,
    named_volumes: set[str],
) -> list[str]:
    violations: list[str] = []
    source = ""
    target = ""
    is_bind = False
    if isinstance(entry, str):
        parts = entry.split(":")
        if len(parts) == 1:
            target = parts[0].strip()
        else:
            source = parts[0].strip()
            target = parts[1].strip()
            is_bind = (
                source.startswith(("/", ".", "~", "$"))
                or "/" in source
                or "\\" in source
                or source not in named_volumes
            )
    elif isinstance(entry, Mapping):
        mtype = str(entry.get("type") or "bind").strip().lower()
        source = str(entry.get("source") or "").strip()
        target = str(entry.get("target") or "").strip()
        if mtype not in {"bind", "volume", "tmpfs"}:
            return [f"{rel_file}: service {svc_name!r} uses disallowed {mtype!r} mount"]
        is_bind = mtype == "bind" or (
            bool(source) and source not in named_volumes and mtype != "tmpfs"
        )
    else:
        return [f"{rel_file}: service {svc_name!r} has unsupported volume entry {entry!r}"]

    if _is_tests_mount(source, target, compose_dir, task_root):
        violations.append(
            (
                f"{rel_file}: service {svc_name!r} pre-mounts /tests ({source!r} -> {target!r}"
                ") during agent rollout"
            )
        )
    if not is_bind or not source:
        return violations
    if _extract_env_refs(source):
        return [
            *violations,
            (
                f"{rel_file}: service {svc_name!r} uses host env interpolation in bind mount "
                f"{source!r}"
            ),
        ]
    if "\\" in source:
        return [
            *violations,
            f"{rel_file}: service {svc_name!r} uses non-POSIX host bind mount {source!r}",
        ]
    if (
        source.startswith("~")
        or posixpath.normpath(source) in _FORBIDDEN_HOST_MOUNT_EXACT
        or any(s in source.lower() for s in _FORBIDDEN_HOST_MOUNT_SEGMENTS)
    ):
        return [
            *violations,
            f"{rel_file}: service {svc_name!r} bind-mounts forbidden host path {source!r}",
        ]
    resolved = (
        Path(source).expanduser().resolve()
        if source.startswith("/")
        else (compose_dir / source).resolve()
    )
    for part in ("solution", "tests"):
        guarded = (task_root / part).resolve()
        if (
            resolved == guarded
            or resolved.is_relative_to(guarded)
            or guarded.is_relative_to(resolved)
        ):
            return [
                *violations,
                f"{rel_file}: service {svc_name!r} bind-mounts {source!r}, holding task {part}/",
            ]
    return [*violations, f"{rel_file}: service {svc_name!r} bind-mounts host path {source!r}"]


def _check_image_and_label_lengths(
    *, location: str, image_ref: Any = None, labels: Any = None, container_name: Any = None
) -> list[str]:
    violations: list[str] = []
    if (
        image_ref is not None
        and len(_DIGEST_SUFFIX_RE.sub("", str(image_ref).strip())) > MAX_IMAGE_LABEL_LEN
    ):
        violations.append(
            f"{location}: container image label length exceeds {MAX_IMAGE_LABEL_LEN} chars"
        )
    if container_name is not None and len(str(container_name).strip()) > MAX_IMAGE_LABEL_LEN:
        violations.append(f"{location}: container_name length exceeds {MAX_IMAGE_LABEL_LEN} chars")
    if isinstance(labels, Mapping):
        for k, v in labels.items():
            if len(str(k)) > MAX_IMAGE_LABEL_LEN or len(f"{k}={v}") > MAX_IMAGE_LABEL_LEN:
                violations.append(
                    (
                        f"{location}: container label {str(k)!r} length exceeds "
                        f"{MAX_IMAGE_LABEL_LEN} chars"
                    )
                )
    elif isinstance(labels, list):
        violations.extend(
            f"{location}: container label length exceeds {MAX_IMAGE_LABEL_LEN} chars"
            for item in labels
            if len(str(item)) > MAX_IMAGE_LABEL_LEN
        )
    return violations


def _compose_strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, Mapping):
        for k, v in node.items():
            yield str(k)
            yield from _compose_strings(v)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _compose_strings(item)


def _audit_compose_environment(rel: str, block: Any) -> list[str]:
    if block is None:
        return []
    if isinstance(block, Mapping):
        items = [(str(k).strip(), v is not None) for k, v in block.items()]
    elif isinstance(block, (list, tuple)):
        items = [(str(it).split("=", 1)[0].strip(), "=" in str(it)) for it in block]
    else:
        return [f"{rel}: service 'main' environment must be a mapping or a list"]
    out: list[str] = []
    for key, has_val in items:
        if not has_val:
            out.append(
                f"{rel}: service 'main' environment passes {key!r} from host without a value"
            )
        elif key in _RESERVED_ENV_KEYS:
            out.append(f"{rel}: service 'main' environment sets {key!r}, which Actuator sets")
    return out


def _audit_env_file(rel: str, shown: str, path: Path, *, allowed_env: set[str]) -> list[str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        return [f"{rel}: service 'main' env_file {shown!r} cannot be read ({exc})"]
    out: list[str] = []
    for raw_line in lines:
        text = raw_line.strip()
        if not text or text.startswith("#"):
            continue
        text = re.sub(r"^export\s+", "", text)
        key = text.split("=", 1)[0].strip()
        if "=" not in text:
            out.append(f"{rel}: env_file {shown!r} passes {key!r} from host without a value")
        elif key in _RESERVED_ENV_KEYS:
            out.append(f"{rel}: env_file {shown!r} sets {key!r}, which Actuator sets")
        else:
            undeclared = sorted(_extract_env_refs(text) - allowed_env)
            if undeclared:
                out.append(f"{rel}: env_file {shown!r} interpolates host env var(s) {undeclared}")
    return out


def _audit_main_service(
    rel: str,
    svc: Mapping[str, Any],
    compose_dir: Path,
    task_root: Path,
    named_volumes: set[str],
    allowed_env: set[str],
) -> list[str]:
    violations: list[str] = []
    for key in svc:
        key_s = str(key)
        if key_s in ("image", "build"):
            violations.append(
                (
                    f"{rel}: service 'main' sets {key_s}: {svc.get(key)!r}; use task.toml "
                    "docker_image or environment/Dockerfile"
                )
            )
        elif key_s not in _ALLOWED_MAIN_SERVICE_KEYS and not key_s.startswith("x-"):
            violations.append(f"{rel}: service 'main' sets disallowed {key_s}: {svc.get(key)!r}")
    sec_opts = svc.get("security_opt")
    if sec_opts is not None and not isinstance(sec_opts, (list, tuple)):
        violations.append(f"{rel}: service 'main' security_opt must be a list")
    for opt in sec_opts if isinstance(sec_opts, (list, tuple)) else ():
        if "".join(str(opt).split()).lower() not in _ALLOWED_SECURITY_OPTS:
            violations.append(f"{rel}: service 'main' sets disallowed security_opt {opt!r}")
    violations.extend(_audit_compose_environment(rel, svc.get("environment")))
    for vol in svc.get("volumes") if isinstance(svc.get("volumes"), (list, tuple)) else ():
        violations.extend(
            _audit_volume_mount(
                vol,
                rel_file=rel,
                svc_name="main",
                compose_dir=compose_dir,
                task_root=task_root,
                named_volumes=named_volumes,
            )
        )
    env_file = svc.get("env_file")
    if env_file is not None:
        files = (
            [env_file]
            if isinstance(env_file, (str, Mapping))
            else (list(env_file) if isinstance(env_file, (list, tuple)) else None)
        )
        if files is None:
            violations.append(f"{rel}: service 'main' env_file must name a file or list of files")
        else:
            for ef in files:
                if not isinstance(ef, (str, Mapping)):
                    violations.append(f"{rel}: service 'main' env_file entries must name files")
                    continue
                ef_path = ef.get("path") if isinstance(ef, Mapping) else ef
                if not ef_path:
                    continue
                resolved_ef = (compose_dir / str(ef_path)).resolve()
                if not resolved_ef.is_relative_to(task_root) or any(
                    resolved_ef.is_relative_to((task_root / p).resolve())
                    for p in ("solution", "tests")
                ):
                    violations.append(
                        (
                            f"{rel}: service 'main' reads env_file {ef_path!r} outside "
                            "environment or inside solution/tests"
                        )
                    )
                else:
                    violations.extend(
                        _audit_env_file(rel, str(ef_path), resolved_ef, allowed_env=allowed_env)
                    )
    violations.extend(
        _check_image_and_label_lengths(
            location=f"{rel}: service 'main'",
            image_ref=svc.get("image"),
            labels=svc.get("labels"),
            container_name=svc.get("container_name"),
        )
    )
    return violations


def _audit_task_compose(
    compose_path: Path, *, root: Path, task_root: Path, allowed_env: set[str]
) -> list[str]:
    import yaml

    rel = compose_path.relative_to(root).as_posix()
    if compose_path.is_symlink() and not compose_path.resolve().is_relative_to(task_root):
        return [f"{rel}: links outside the task folder"]
    try:
        doc = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return [f"{rel}: failed to parse compose YAML ({exc})"]
    if doc is None:
        return []
    if not isinstance(doc, Mapping):
        return [f"{rel}: compose root must be a YAML mapping"]

    violations = [
        f"{rel}: top-level {str(k)!r} is not allowed"
        for k in doc
        if str(k) not in _ALLOWED_COMPOSE_TOP_KEYS and not str(k).startswith("x-")
    ]
    leaked = sorted(
        {ref for t in _compose_strings(doc) for ref in _extract_env_refs(t)} - allowed_env
    )
    if leaked:
        violations.append(f"{rel}: interpolates host env var(s) {leaked}")

    named_volumes: set[str] = set()
    top_vols = doc.get("volumes")
    if isinstance(top_vols, Mapping):
        for vname, vcfg in top_vols.items():
            named_volumes.add(str(vname))
            if vcfg is not None and not (isinstance(vcfg, Mapping) and not vcfg):
                violations.append(f"{rel}: volume {str(vname)!r} sets disallowed options")
    elif top_vols is not None:
        violations.append(f"{rel}: 'volumes' must be a YAML mapping")

    services = doc.get("services")
    if services is None:
        return violations
    if not isinstance(services, Mapping):
        return [*violations, f"{rel}: 'services' must be a YAML mapping"]
    for raw_name, svc in services.items():
        svc_name = str(raw_name)
        if svc_name != "main":
            violations.append(f"{rel}: adds service {svc_name!r}; Actuator runs only 'main'")
        elif not isinstance(svc, Mapping):
            violations.append(f"{rel}: service 'main' must be a YAML mapping")
        else:
            violations.extend(
                _audit_main_service(
                    rel, svc, compose_path.parent.resolve(), task_root, named_volumes, allowed_env
                )
            )
    return violations


def _audit_task_toml(toml_path: Path, allowed_env: set[str]) -> list[str]:
    violations: list[str] = []
    try:
        with toml_path.open("rb") as handle:
            task_cfg = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return [f"task.toml: failed to parse TOML ({exc})"]

    def _audit_env_map(loc: str, env_map: Any) -> None:
        if not isinstance(env_map, Mapping):
            return
        for key, raw_val in env_map.items():
            if str(key) in _RESERVED_ENV_KEYS:
                violations.append(f"task.toml [{loc}]: sets {str(key)!r}, which Actuator sets")
            undeclared = sorted(_extract_env_refs(str(raw_val)) - allowed_env)
            if undeclared:
                violations.append(
                    (
                        f"task.toml [{loc}]: {key!r} interpolates undeclared host env var(s) "
                        f"{undeclared}"
                    )
                )

    env_sec = task_cfg.get("environment")
    if isinstance(env_sec, Mapping):
        violations.extend(
            _check_image_and_label_lengths(
                location="task.toml [environment]",
                image_ref=env_sec.get("docker_image"),
                labels=env_sec.get("labels"),
            )
        )
    steps = task_cfg.get("steps")
    separate = (
        isinstance(vs := task_cfg.get("verifier"), Mapping) and vs.get("environment") is not None
    ) or (
        isinstance(steps, list)
        and any(
            isinstance(s, Mapping)
            and isinstance(s.get("verifier"), Mapping)
            and s["verifier"].get("environment") is not None
            for s in steps
        )
    )
    if separate:
        violations.append(
            "task.toml: separate verifier container ([verifier.environment]) is not allowed"
        )
    for sec_name in ("environment", "verifier", "agent"):
        sec = task_cfg.get(sec_name)
        if isinstance(sec, Mapping):
            _audit_env_map(f"{sec_name}.env", sec.get("env"))
            nested = sec.get("environment")
            if isinstance(nested, Mapping):
                violations.extend(
                    _check_image_and_label_lengths(
                        location=f"task.toml [{sec_name}.environment]",
                        image_ref=nested.get("docker_image"),
                        labels=nested.get("labels"),
                    )
                )
                _audit_env_map(f"{sec_name}.environment.env", nested.get("env"))
    for idx, step in enumerate(steps if isinstance(steps, list) else ()):
        if isinstance(step, Mapping):
            for sec_name in ("environment", "verifier", "agent"):
                sec = step.get(sec_name)
                if isinstance(sec, Mapping):
                    _audit_env_map(f"steps[{idx}].{sec_name}.env", sec.get("env"))
    return violations


def sanitize_compose_and_task(task_dir: Path, *, allow_task_env: Sequence[str] = ()) -> list[str]:
    """Static pre-start security audit of ``task.toml`` and the task's own Compose file."""
    root = Path(task_dir)
    if not root.is_dir():
        return [f"task directory does not exist: {root}"]
    task_root = root.resolve()
    allowed_env = set(allow_task_env)
    violations = []
    for item in sorted(root.rglob("*")):
        if item.is_symlink():
            try:
                resolved_item = item.resolve()
            except OSError:
                violations.append(
                    f"{item.relative_to(root).as_posix()}: unreadable symlink inside task dir"
                )
                continue
            if not resolved_item.is_relative_to(task_root):
                violations.append(
                    (
                        f"{item.relative_to(root).as_posix()}: symlink escapes task directory "
                        f"({resolved_item})"
                    )
                )
    violations.extend(f"{ln}: a link inside environment/" for ln in environment_links(root))
    toml_path = root / "task.toml"
    if toml_path.is_file():
        violations.extend(_audit_task_toml(toml_path, allowed_env))
    env_dir = root / "environment"
    for name in _TASK_COMPOSE_NAMES:
        cp = env_dir / name
        if cp.is_file() or cp.is_symlink():
            violations.extend(
                _audit_task_compose(cp, root=root, task_root=task_root, allowed_env=allowed_env)
            )
    return violations


def assert_task_sandbox_safe(task_dir: Path, *, allow_task_env: Sequence[str] = ()) -> None:
    """Audit ``task_dir`` and raise :class:`SandboxSecurityError` on any violation."""
    violations = sanitize_compose_and_task(task_dir, allow_task_env=allow_task_env)
    if violations:
        raise SandboxSecurityError(
            (
                f"Sandbox security audit rejected task {Path(task_dir).name!r} ("
                f"{len(violations)} violation(s)): "
            )
            + "; ".join(violations),
            violations=violations,
            task_dir=Path(task_dir),
        )

"""A user's own agent program, run on ``task.md`` tasks in bubblewrap and scored by their tests."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import yaml

from actuator.io.frontmatter import split_front_matter
from actuator.io.safe_tree import is_symlink_stat, sha256_file
from actuator.net.redact import redact_text
from actuator.probes.envs.base import EnvironmentTask, RolloutEnvironment
from actuator.recipes.schema import ApplianceRecipe
from actuator.recipes.schema.transform import validate_agent_pass_env
from actuator.runtime._process import GroupRun, run_group

logger = logging.getLogger(__name__)
_EXAMPLE_TASKS = "example:agent-tasks"
_SYSTEM_FOLDERS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc")
_FRESH = ["--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
_SANDBOX_HOME = "/tmp/actuator-home"
_SYSTEM_PATH = ("/usr/local/sbin", "/usr/local/bin", "/usr/sbin", "/usr/bin", "/sbin", "/bin")
_SAFE_ENV = ("LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ")
_TILDE = re.compile(r"(^|[\s;|&=])~(?=/)")
_HOME_REF = re.compile(r"(?<!\\)\$(?:\{HOME\b|HOME\b)")
_SHELL_OPS = frozenset({";", "&&", "||", "|", "&"})
_NEEDS_IMAGE = re.compile(r"^\s*(RUN|COPY|ADD)\b", re.IGNORECASE | re.MULTILINE)
_SECTION = re.compile(
    r"^##\s+(prompt|role:[A-Za-z0-9_.-]+|scene:[A-Za-z0-9_.-]+|user-persona)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_SHELL_WORDS = frozenset({"cd", "exec", "export", "set", ".", "source", "env"})
_HOOK_NAMES = frozenset({"conftest.py", "sitecustomize.py", "usercustomize.py", "pytest.ini"})
_AGENT_LIMIT_S = 600.0
_CHECK_LIMIT_S = 60.0
_TRIAL_LIMIT_S = 15.0
_TRIAL_GUARD_ENV = "_ACTUATOR_AGENT_TRIAL_OK"


class AgentTask(NamedTuple):
    task_id: str
    instruction: str
    folder: Path
    agent_limit: float | None
    check_limit: float
    script: Path | None  # the test.sh that scores the workspace


class AgentEpisode(NamedTuple):
    reward: float  # NaN where the check gave none
    changed_bytes: int  # what the agent added, changed or deleted in its workspace
    unscored: str | None  # why there is no reward


def _seconds(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value > 0 else None


def _read_task(file: Path) -> AgentTask:
    about, body = split_front_matter(file.read_text(encoding="utf-8"))
    if not isinstance(about, dict):
        raise ValueError(f"{file}: invalid YAML frontmatter")
    folder = file.parent.resolve()
    agent = about.get("agent") if isinstance(about.get("agent"), dict) else {}
    verifier = about.get("verifier") if isinstance(about.get("verifier"), dict) else {}
    limits = (about.get("timeout_sec"), about.get("timeout"), agent.get("timeout_sec"))
    named = (about.get("task_id"), about.get("id"), about.get("name"))
    fallback = folder.name if file.name.lower() == "task.md" else file.stem
    checks = next((d for d in (folder / "verifier", folder / "tests") if d.is_dir()), None)
    script = checks / "test.sh" if checks else None
    agent_limit = next((_seconds(limit) for limit in limits if _seconds(limit) is not None), None)
    parts = _SECTION.split(body)
    named_parts = {name.lower(): text for name, text in zip(parts[1::2], parts[2::2])}
    return AgentTask(
        task_id=next((str(name).strip() for name in named if name), fallback),
        instruction=named_parts.get("prompt", parts[0]).strip(),
        folder=folder,
        agent_limit=agent_limit,
        check_limit=_seconds(verifier.get("timeout_sec")) or _CHECK_LIMIT_S,
        script=script if script and script.is_file() else None,
    )


def load_agent_tasks(tasks: str) -> list[AgentTask]:
    """The tasks of a folder (hidden folders left out), or of one ``task.md``."""
    if tasks.strip() == _EXAMPLE_TASKS:
        root = Path(__file__).resolve().parents[2] / "examples" / "agent-tasks"
    else:
        root = Path(tasks).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Task directory not found: {root}")
    if root.is_file():
        return [_read_task(root)]
    return [
        _read_task(file)
        for file in sorted(root.rglob("task.md"))
        if not any(part.startswith(".") for part in file.relative_to(root).parts)
    ]


def _binds(paths: Sequence[str]) -> list[str]:
    args: list[str] = []
    for path in paths:
        if os.path.islink(path):
            args += ["--symlink", os.readlink(path), path]
        elif os.path.isdir(path):
            args += ["--ro-bind", path, path]
    return args


def _bwrap_path() -> str | None:
    """Resolve bubblewrap from absolute host ``PATH`` entries so relative paths never hijack it."""
    abs_path = os.pathsep.join(
        entry for entry in os.environ.get("PATH", "").split(os.pathsep) if os.path.isabs(entry)
    )
    found = shutil.which("bwrap", path=abs_path) if abs_path else None
    return os.path.abspath(found) if found else None


def _env_symlink_problem(given: Path) -> str | None:
    """Refuse task ``environment/`` trees with symlinks that escape the task folder."""
    if not given.exists() and not given.is_symlink():
        return None
    if given.is_symlink() or not given.is_dir():
        return f"environment/ cannot be a symlink ({given})"
    root = given.resolve()
    for dirpath, dirnames, filenames in os.walk(given, followlinks=False):
        for name in (*dirnames, *filenames):
            item = Path(dirpath) / name
            if not is_symlink_stat(os.lstat(item)):
                continue
            rel = item.relative_to(given).as_posix()
            try:
                target = item.resolve(strict=True)
            except (OSError, RuntimeError):
                return f"environment/ has dangling or cyclic symlink {rel!r}"
            if not target.is_relative_to(root):
                return f"environment/ symlink escapes task folder: {rel!r}"
            if target.is_dir() and item.parent.resolve().is_relative_to(target):
                return f"environment/ symlink links back to a folder that contains it: {rel!r}"
    return None


def _safe_resolve(path: Path) -> Path | None:
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return None


def _forbidden_roots() -> set[Path]:
    home = Path.home()
    roots = {Path("/"), Path("/root"), Path("/home"), home, *home.parents}
    for base in (Path("/home"), home):
        resolved = _safe_resolve(base)
        if resolved is not None:
            roots.add(resolved)
            roots.update(resolved.parents)
    return roots


def _resolve_folders(folders: Sequence[str]) -> list[Path]:
    bad = _forbidden_roots()
    out: list[Path] = []
    for raw in folders:
        expanded = Path(raw).expanduser().absolute()
        resolved = _safe_resolve(expanded)
        if resolved is None:
            raise ValueError(f"transform.external_agent.folders: cannot resolve {raw!r}.")
        if expanded in bad or resolved in bad:
            raise ValueError(f"transform.external_agent.folders: cannot mount {raw!r}.")
        if not resolved.is_dir():
            raise ValueError(f"transform.external_agent.folders: {raw!r} is not a folder.")
        if expanded not in out:
            out.append(expanded)
    return out


def _expand_tilde(command: str) -> str:
    if _HOME_REF.search(command):
        raise ValueError("transform.external_agent.command uses $HOME; use ~/... or the full path.")
    home = shlex.quote(str(Path.home()))
    return _TILDE.sub(lambda m: f"{m.group(1)}{home}", command)


def _step_symlink(path: Path) -> tuple[Path | None, Path | None]:
    """Resolve at most one symlink along ``path``, resolving prefixes before ``..``."""
    cur = Path(path.anchor or "/")
    parts = path.parts[1:] if path.anchor else path.parts
    changed = False
    for idx, part in enumerate(parts):
        if part in ("", "."):
            changed = True
            continue
        if part == "..":
            cur = cur.parent
            changed = True
            continue
        nxt = cur / part
        if nxt.is_symlink():
            raw = os.readlink(nxt)
            tail = tuple(p for p in Path(raw).parts if p not in ("", "/"))
            rest = parts[idx + 1 :]
            if os.path.isabs(raw):
                return Path("/").joinpath(*tail, *rest), nxt
            return cur.joinpath(*tail, *rest), nxt
        cur = nxt
    return (cur if changed else None), None


def _symlink_hops(path: Path) -> list[Path]:
    """Return ``path`` and each clean single-hop symlink expansion along its components."""
    hops: list[Path] = []
    seen: set[Path] = set()
    cur = path
    for _ in range(40):
        if cur in seen:
            break
        seen.add(cur)
        if ".." not in cur.parts and cur not in hops:
            hops.append(cur)
        nxt, sym = _step_symlink(cur)
        if sym is not None and ".." not in sym.parts and sym not in hops:
            hops.append(sym)
        if nxt is None:
            break
        cur = nxt
    return hops


def _mount_folder(path: Path, skip_parent: set[Path]) -> Path:
    folder = path if path.is_dir() else path.parent
    if folder.name == "bin" and folder.parent not in skip_parent:
        return folder.parent
    return folder


def _shebang_interpreter(path: Path, search_path: str) -> Path | None:
    if not path.is_file() or not os.access(path, os.X_OK):
        return None
    try:
        with path.open("rb") as stream:
            head = stream.read(256)
    except OSError:
        return None
    if not head.startswith(b"#!"):
        return None
    line = head.splitlines()[0][2:].decode("utf-8", errors="ignore").strip()
    parts = line.split()
    if not parts:
        return None
    interp = parts[0]
    if Path(interp).name == "env":
        prog = next((tok for tok in parts[1:] if not tok.startswith("-") and "=" not in tok), None)
        if not prog:
            return None
        found = shutil.which(prog, path=search_path)
        return Path(found) if found else None
    return Path(interp) if os.path.isabs(interp) else None


def _venv_deps(path: Path, seen_venvs: set[Path]) -> list[Path]:
    """Collect a Python venv's base ``home`` directory and PEP 610 editable source folders."""
    if path.parent.name != "bin":
        return []
    venv = path.parent.parent
    cfg = venv / "pyvenv.cfg"
    if venv in seen_venvs or not cfg.is_file():
        return []
    seen_venvs.add(venv)
    extras: list[Path] = []
    try:
        for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
            key, sep, val = line.partition("=")
            if sep and key.strip().lower() == "home":
                home_dir = Path(val.strip())
                if home_dir.is_absolute() and home_dir.exists():
                    extras.append(home_dir)
                break
    except OSError:
        pass
    for meta in sorted(venv.glob("lib/python*/site-packages/*.dist-info/direct_url.json")):
        try:
            info = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(info, dict):
            continue
        dir_info = info.get("dir_info")
        url = info.get("url")
        if isinstance(dir_info, dict) and dir_info.get("editable") is True and isinstance(url, str):
            parsed = urllib.parse.urlparse(url)
            if parsed.scheme == "file" and parsed.path:
                src = Path(urllib.parse.unquote(parsed.path))
                if src.exists():
                    extras.append(src)
    return extras


def _collect_runtime_paths(roots: Sequence[Path], extra_search_path: str = "") -> list[Path]:
    """Follow symlinks one hop at a time, plus ``#!`` interpreters and Python venv deps."""
    queue: deque[Path] = deque(roots)
    seen: set[Path] = set()
    seen_venvs: set[Path] = set()
    bin_dirs: list[str] = []
    out: list[Path] = []
    while queue:
        cur = queue.popleft()
        if cur in seen:
            continue
        seen.add(cur)
        try:
            if ".." not in cur.parts:
                out.append(cur)
                if cur.parent.name == "bin" and str(cur.parent) not in bin_dirs:
                    bin_dirs.append(str(cur.parent))
                for dep in _venv_deps(cur, seen_venvs):
                    if dep not in seen:
                        queue.append(dep)
            nxt, sym = _step_symlink(cur)
            if sym is not None and ".." not in sym.parts and sym not in seen:
                queue.append(sym)
            if nxt is not None:
                if nxt not in seen and (".." in nxt.parts or nxt.exists() or nxt.is_symlink()):
                    queue.append(nxt)
                continue
            if ".." in cur.parts:
                continue
            search = os.pathsep.join(
                dict.fromkeys([*bin_dirs, extra_search_path, _program_path()])
            ).strip(os.pathsep)
            interp = _shebang_interpreter(cur, search)
            if interp is not None and interp not in seen:
                queue.append(interp)
        except (OSError, RuntimeError):
            continue
    return out


def _agent_binds(folders: Sequence[Path] = ()) -> list[str]:
    sys_dirs = [Path(p) for p in _SYSTEM_FOLDERS if os.path.isdir(p) and not os.path.islink(p)]
    bad = _forbidden_roots()
    skip_parent = bad | {Path.home() / ".local", Path.home().resolve() / ".local"}
    own_py = [_mount_folder(p, skip_parent) for p in _symlink_hops(Path(sys.executable))]
    raw = [
        *(
            Path(p)
            for p in (sys.prefix, sys.exec_prefix, sys.base_prefix, sys.base_exec_prefix)
            if p
        ),
        *own_py,
        Path(__file__).resolve().parents[2],
        *folders,
    ]
    dirs = sorted(
        {
            cand
            for f in raw
            for cand in _symlink_hops(f)
            if cand.is_dir()
            and cand not in bad
            and not any(cand == s or s in cand.parents for s in sys_dirs)
        },
        key=lambda p: (len(p.parts), str(p)),
    )
    args = [*_binds(_SYSTEM_FOLDERS), *_FRESH]
    for folder in dirs:
        if not any(p in folder.parents for p in dirs):
            args += ["--ro-bind", str(folder), str(folder)]
    resolv = Path("/etc/resolv.conf")
    if resolv.is_symlink():
        target = _safe_resolve(resolv)
        if target is not None and target.is_file() and str(target).startswith("/run/"):
            args += ["--ro-bind", str(target), str(target)]
    return args


def _sandbox_path(folders: Sequence[Path] = ()) -> str:
    host = {
        os.path.abspath(entry) for entry in os.environ.get("PATH", "").split(os.pathsep) if entry
    }
    extra: list[str] = []
    for f in folders:
        for p in (f / "bin", f):
            if not p.is_dir():
                continue
            resolved = _safe_resolve(p)
            if (
                p.name == "bin"
                or str(p) in host
                or (resolved is not None and str(resolved) in host)
            ):
                extra.append(str(p))
    return os.pathsep.join(dict.fromkeys([str(Path(sys.executable).parent), *extra, *_SYSTEM_PATH]))


def _agent_env(
    task: AgentTask,
    *,
    base_url: str,
    api_key: str,
    model: str,
    folders: Sequence[Path] = (),
    pass_env: Sequence[str] = (),
) -> dict[str, str]:
    env = {k: os.environ[k] for k in _SAFE_ENV if k in os.environ}
    env.setdefault("LANG", "C.UTF-8")
    for key in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
        val = os.environ.get(key)
        if val and val.startswith(("/etc/", "/usr/")):
            env[key] = val
    env.update(
        {
            name: os.environ[name]
            for name in pass_env
            if name in os.environ and name != _TRIAL_GUARD_ENV
        }
    )
    pkg = Path(__file__).resolve().parents[2]
    roots = [Path(p).resolve() for p in (sys.prefix, sys.base_prefix, "/usr") if p]
    if not any(pkg == r or r in pkg.parents for r in roots):
        env.setdefault("PYTHONPATH", str(pkg.parent))
    env.update(
        PATH=_sandbox_path(folders),
        HOME=_SANDBOX_HOME,
        TMPDIR="/tmp",
        OPENAI_BASE_URL=base_url,
        OPENAI_API_BASE=base_url,
        OPENAI_API_KEY=api_key,
        ACTUATOR_MODEL=model,
        ACTUATOR_TASK=task.instruction,
        PYTHONUNBUFFERED="1",
        PYTHONNOUSERSITE="1",
    )
    return env


def _command_checks(command: str) -> tuple[list[str], list[str]]:
    try:
        lex = shlex.shlex(command, posix=True, punctuation_chars=";&|<>")
        lex.whitespace_split = True
        lex.commenters = ""
        tokens = list(lex)
    except ValueError as exc:
        raise ValueError(
            f"transform.external_agent.command cannot be read as a shell command ({exc})."
        ) from None
    programs: list[str] = []
    paths: list[str] = []
    at_cmd = True
    for tok in tokens:
        if tok in _SHELL_OPS:
            at_cmd = True
            continue
        if at_cmd:
            if tok == "env" or ("=" in tok and not tok.startswith("=")):
                continue
            at_cmd = False
            if tok not in _SHELL_WORDS and not tok.startswith(("/app/", "./")):
                programs.append(tok)
        rhs = tok.split("=", 1)[1] if tok.startswith("-") and "=" in tok else tok
        if (
            rhs.startswith("/")
            and not rhs.startswith(("/app/", "/dev/", "/proc/", "/sys/", "/tmp/"))
            and Path(rhs).exists()
            and rhs not in paths
        ):
            paths.append(rhs)
    return programs, paths


def _files(root: Path) -> dict[str, tuple[int, str]]:
    return {
        path.relative_to(root).as_posix(): (path.stat().st_size, sha256_file(path))
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.is_symlink()
    }


def _scrub_planted_hooks(app: Path, before: Mapping[str, tuple[int, str]]) -> list[str]:
    """Delete the hooks the agent added or changed, so that the check does not run them."""
    now = _files(app)
    removed = []
    for path in sorted(app.rglob("*")):
        rel = path.relative_to(app).as_posix()
        planted = path.is_symlink() or (rel in now and now[rel] != before.get(rel))
        *folders, name = rel.split("/")
        in_hooks = any(pair == (".git", "hooks") for pair in zip(folders, folders[1:]))
        auto = (
            name in _HOOK_NAMES
            or name.endswith(".pth")
            or (in_hooks and not name.endswith(".sample"))
        )
        if not planted or not auto:
            continue
        try:
            try:
                path.unlink()
            except PermissionError:
                path.parent.chmod(path.parent.stat().st_mode | 0o200)
                path.unlink()
            removed.append(rel)
        except OSError as exc:
            logger.debug("Hook unlink failed for %s: %s", rel, exc)
    return removed


def _program_path() -> str:
    return f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"


def _hidden_values(pass_env: Sequence[str]) -> tuple[str, ...]:
    vals = {
        os.environ[name]
        for name in pass_env
        if name in os.environ and len(os.environ[name]) >= 4 and os.environ[name].strip()
    }
    return tuple(sorted(vals, key=len, reverse=True))


def _last_line(raw: str | bytes | Path, *, hide: Sequence[str] = ()) -> str:
    """Last non-empty output line, redacted of secrets, for failure diagnostics."""
    if isinstance(raw, Path):
        if not raw.is_file():
            return ""
        try:
            with raw.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                pos = max(0, stream.tell() - 8192)
                stream.seek(pos)
                data = stream.read()
                if pos > 0:
                    _, sep, data = data.partition(b"\n")
                    if not sep:
                        return ""
                text = data.decode("utf-8", errors="replace")
        except OSError:
            return ""
    elif isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw or "")
    for secret in sorted((s for s in hide if len(s) >= 4 and s.strip()), key=len, reverse=True):
        text = text.replace(secret, "[hidden]")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    clean = redact_text(lines[-1], home_replacement="~")[0]
    return f": {clean[:240]}"


def _agent_notice(text: str) -> None:
    stream = sys.stderr
    if getattr(stream, "name", None) == os.devnull and sys.__stderr__ is not None:
        stream = sys.__stderr__
    print(text, file=stream, flush=True)


def _trial_key(command: str, folders: Sequence[Path], pass_env: Sequence[str]) -> str:
    payload = json.dumps([command, [str(f) for f in folders], list(pass_env)]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def agent_trial_env(recipe: ApplianceRecipe) -> dict[str, str]:
    """Env guard passed to child training workers so a verified agent trial does not repeat."""
    agent = recipe.transform.external_agent
    if agent is None:
        return {}
    return {
        _TRIAL_GUARD_ENV: _trial_key(
            _expand_tilde(agent.command), _resolve_folders(agent.folders), agent.pass_env
        )
    }


def external_agent_unavailable(recipe: ApplianceRecipe, *, try_start: bool = True) -> str | None:
    agent = recipe.transform.external_agent
    if agent is None:
        return None
    try:
        tasks = load_agent_tasks(agent.tasks)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return f"transform.external_agent.tasks: {exc}."
    if not tasks:
        return f"No task.md under {agent.tasks}."
    for task in tasks:
        if not task.instruction:
            return f"Task {task.task_id!r} has no instruction."
        if task.script is None:
            return f"Task {task.task_id!r} has no verifier/test.sh."
        image = task.folder / "environment" / "Dockerfile"
        if image.is_file() and _NEEDS_IMAGE.search(image.read_text(encoding="utf-8")):
            return f"Task {task.task_id!r} requires Docker; use harbor:<folder>."
        sym = _env_symlink_problem(task.folder / "environment")
        if sym is not None:
            return f"Task {task.task_id!r}: {sym}."
    try:
        validate_agent_pass_env(agent.pass_env)
        folders = _resolve_folders(agent.folders)
        expanded = _expand_tilde(agent.command)
        programs, paths = _command_checks(expanded)
    except ValueError as exc:
        return str(exc)
    bwrap = _bwrap_path()
    if not sys.platform.startswith("linux") or bwrap is None:
        return "External agents require Linux with bubblewrap (bwrap)."
    sys_dirs = [Path(p) for p in _SYSTEM_FOLDERS if os.path.isdir(p) and not os.path.islink(p)]
    sandbox_path = _sandbox_path(folders)
    host_search = f"{sandbox_path}{os.pathsep}{_program_path()}"
    host_roots: list[Path] = []
    for prog in programs:
        hit = shutil.which(prog, path=host_search)
        if hit is not None:
            host_roots.append(Path(hit))
    host_roots.extend(Path(p) for p in paths)
    for folder in folders:
        if (folder / "pyvenv.cfg").is_file():
            for name in ("python", "python3"):
                cand = folder / "bin" / name
                if cand.exists() or cand.is_symlink():
                    host_roots.append(cand)
    runtime_paths = _collect_runtime_paths(host_roots, extra_search_path=sandbox_path)
    check_files = list(
        dict.fromkeys(
            [
                *paths,
                *(
                    str(p)
                    for p in runtime_paths
                    if not any(p == s or s in p.parents for s in sys_dirs)
                ),
            ]
        )
    )
    check_sh = (
        'for p in "$@"; do case "$p" in '
        'P:*) command -v "${p#P:}" >/dev/null 2>&1 || printf "P:%s\\n" "${p#P:}";; '
        'F:*) [ -e "${p#F:}" ] || printf "F:%s\\n" "${p#F:}";; '
        "esac; done"
    )
    items = [*(f"P:{p}" for p in programs), *(f"F:{p}" for p in check_files)]
    probe = subprocess.run(
        [
            bwrap,
            *_agent_binds(folders),
            "--unshare-pid",
            "--die-with-parent",
            "/bin/sh",
            "-c",
            check_sh,
            "_",
            *items,
        ],
        capture_output=True,
        text=True,
        env={"PATH": sandbox_path, "HOME": _SANDBOX_HOME, "LANG": "C.UTF-8"},
        timeout=60,
        check=False,
    )
    if probe.returncode != 0:
        return f"bubblewrap cannot start a sandbox here{_last_line(probe.stderr)}."
    needed: list[Path] = []
    for line in probe.stdout.splitlines():
        if line.startswith("P:"):
            prog = line[2:]
            hit = shutil.which(prog, path=host_search)
            if hit is None:
                return f"transform.external_agent.command: {prog!r} not found."
            needed.append(Path(hit))
        elif line.startswith("F:"):
            needed.append(Path(line[2:]))
    if needed:
        bad = _forbidden_roots()
        skip_parent = bad | {Path.home() / ".local", Path.home().resolve() / ".local"}
        chosen: list[Path] = []
        for path in needed:
            folder = _mount_folder(path, skip_parent)
            if any(folder == s or s in folder.parents for s in sys_dirs):
                continue
            if folder in bad:
                return (
                    f"transform.external_agent.command: {path} lives directly in {folder}, "
                    "which cannot be mounted; move it into a subfolder and list that in folders."
                )
            if folder not in chosen:
                chosen.append(folder)
        pruned = [f for f in chosen if not any(p in f.parents for p in chosen)]
        sym_targets = {
            target
            for f in pruned
            if f.is_symlink()
            for target in (_safe_resolve(f),)
            if target is not None
        }
        final = [f for f in pruned if f.is_symlink() or f not in sym_targets]
        current = [str(f) for f in folders]
        suggested = list(dict.fromkeys([*current, *(str(f) for f in final)]))
        if suggested == current:
            return (
                f"transform.external_agent.command: {needed[0]} is not accessible inside the "
                "sandbox (check for a broken symlink or missing target)."
            )
        return (
            "transform.external_agent.command needs host folders not mounted in the sandbox.\n"
            f"Add to transform.external_agent:\n  folders: {json.dumps(suggested)}"
        )
    if not try_start or os.environ.get(_TRIAL_GUARD_ENV) == _trial_key(
        expanded, folders, agent.pass_env
    ):
        return None
    _agent_notice(
        "Starting your agent once to check that it runs here; it gets the variables in pass_env"
    )
    root = Path(tempfile.mkdtemp(prefix="actuator-agent-check-"))
    try:
        _stage_app(tasks[0], root)
        trial = _run_in_sandbox(
            expanded,
            tasks[0],
            root,
            base_url="http://127.0.0.1:1/v1",
            api_key="dummy",
            model="preflight",
            folders=folders,
            pass_env=agent.pass_env,
            timeout=min(agent.timeout or _TRIAL_LIMIT_S, _TRIAL_LIMIT_S),
        )
        hide = _hidden_values(agent.pass_env)
        if not trial.timed_out and trial.returncode in (126, 127):
            tail = _last_line(root / "agent.log", hide=hide)
            return (
                "transform.external_agent.command failed its trial start with exit code "
                f"{trial.returncode}{tail}. Add the folder containing the missing program or "
                "file to transform.external_agent.folders. Variables set in your shell are not "
                "passed on; list the ones your agent needs in `pass_env:`. "
                "Training was not started."
            )
        if not trial.timed_out and trial.returncode != 0:
            tail = _last_line(root / "agent.log", hide=hide)
            _agent_notice(
                f"Your agent started and ended with code {trial.returncode}{tail}. "
                "That is fine if it only missed the model; otherwise fix it before you train. "
                "Variables set in your shell are not passed on; list the ones your agent needs "
                "in `pass_env:`."
            )
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return None


def _stage_app(task: AgentTask, root: Path) -> Path:
    """Populate ``root / app`` from a validated task's ``environment/`` folder."""
    app = root / "app"
    given = task.folder / "environment"
    if given.is_dir():
        shutil.copytree(given, app, ignore=shutil.ignore_patterns("Dockerfile"))
    else:
        app.mkdir()
    return app


def _logged(argv: list[str], log: Path, *, timeout: float, env: Mapping[str, str]) -> GroupRun:
    """Run ``argv`` beside its log, and end every process it started once it is over."""
    with log.open("wb") as stream:
        return run_group(
            argv, timeout=timeout, stdout=stream, env=env, cwd=log.parent, label="External agent"
        )


def _run_in_sandbox(
    command: str,
    task: AgentTask,
    root: Path,
    *,
    base_url: str,
    api_key: str,
    model: str,
    folders: Sequence[Path],
    pass_env: Sequence[str],
    timeout: float,
) -> GroupRun:
    home = root / "home"
    home.mkdir(exist_ok=True)
    env = _agent_env(
        task,
        base_url=base_url,
        api_key=api_key,
        model=model,
        folders=folders,
        pass_env=pass_env,
    )
    bwrap = _bwrap_path()
    if bwrap is None:
        raise RuntimeError("External agents require bubblewrap (bwrap) on host PATH.")
    writable = ["--bind", str(root / "app"), "/app", "--bind", str(home), _SANDBOX_HOME]
    confined = ["--unshare-pid", "--die-with-parent", "--chdir", "/app"]
    argv = [bwrap, *_agent_binds(folders), *writable, *confined, "/bin/sh", "-c", command]
    return _logged(argv, root / "agent.log", timeout=timeout, env=env)


class ExternalAgentEnvironment(RolloutEnvironment):
    name = "external-agent"
    title = "Your agent on task.md tasks"
    multi_turn = True
    runs_agent = True

    def __init__(
        self,
        tasks: str,
        command: str,
        *,
        timeout: float | None = None,
        folders: Sequence[str] = (),
        pass_env: Sequence[str] = (),
    ) -> None:
        self.folders = _resolve_folders(folders)
        self.pass_env = validate_agent_pass_env(tuple(pass_env))
        self.command = _expand_tilde(command)
        self.timeout = timeout
        self.specs = {task.task_id: task for task in load_agent_tasks(tasks)}
        self.description = f"{len(self.specs)} task.md tasks from {tasks}"

    def tasks(self) -> list[EnvironmentTask]:
        return [EnvironmentTask(t.instruction, task_id=t.task_id) for t in self.specs.values()]

    def score(self, state: Any, completion: Any, task: Any = None) -> float:
        return math.nan  # only the workspace an episode leaves behind can be scored

    def run_episode(
        self, row: Mapping[str, Any], *, episode_id: str, base_url: str, api_key: str, model: str
    ) -> AgentEpisode:
        task = self.specs[str(row["task_id"])]
        root = Path(tempfile.mkdtemp(prefix=f"actuator-agent-{episode_id}-"))
        try:
            given = task.folder / "environment"
            sym = _env_symlink_problem(given)
            if sym is not None:
                return AgentEpisode(math.nan, 0, sym)
            app = _stage_app(task, root)
            before = _files(app)
            ran = self._run_agent(task, root, base_url=base_url, api_key=api_key, model=model)
            after = _files(app)
            changed = [name for name in {*before, *after} if before.get(name) != after.get(name)]
            size = sum(max(files.get(n, (0,))[0] for files in (before, after)) for n in changed)
            if ran.returncode != 0 and not ran.timed_out:
                tail = _last_line(root / "agent.log", hide=_hidden_values(self.pass_env))
                return AgentEpisode(
                    math.nan, size, f"agent exited with code {ran.returncode}{tail}"
                )
            scrubbed = self._scrub_planted_hooks(app, before)
            if scrubbed:
                logger.warning("Scrubbed planted hooks: %s", ", ".join(scrubbed))
            reward, why = self._check(task, app, root)
            return AgentEpisode(reward, size, why)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    _scrub_planted_hooks = staticmethod(_scrub_planted_hooks)

    def _run_agent(
        self, task: AgentTask, root: Path, *, base_url: str, api_key: str, model: str
    ) -> GroupRun:
        limit = self.timeout or task.agent_limit or _AGENT_LIMIT_S
        return _run_in_sandbox(
            self.command,
            task,
            root,
            base_url=base_url,
            api_key=api_key,
            model=model,
            folders=self.folders,
            pass_env=self.pass_env,
            timeout=limit,
        )

    @staticmethod
    def _check(task: AgentTask, app: Path, root: Path) -> tuple[float, str | None]:
        """Run the task's ``test.sh`` without a network; it writes the reward to a file."""
        if task.script is None:
            return math.nan, f"task {task.task_id!r} has no verifier/test.sh"
        bwrap = _bwrap_path()
        if bwrap is None:
            return math.nan, "bubblewrap (bwrap) not found on host PATH"
        logs = root / "logs"
        (logs / "verifier").mkdir(parents=True)
        first = task.script.read_text(encoding="utf-8", errors="replace").partition("\n")[0]
        interpreter = first[2:].split() if first.startswith("#!") else []
        checks = str(task.script.parent)
        confined = ["--unshare-all", "--die-with-parent", "--new-session"]
        writable = ["--bind", str(app), "/app", "--bind", str(logs), "/logs"]
        readable = ["--ro-bind", checks, "/verifier", "--ro-bind", checks, "/tests"]
        command = ["--chdir", "/app", *(interpreter or ["/bin/sh"]), "/verifier/test.sh"]
        binds = [*_binds(_SYSTEM_FOLDERS), *_FRESH, *writable, *readable]
        argv = [bwrap, *confined, *binds, *command]
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": "/tmp",
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
        ran = _logged(argv, root / "check.log", timeout=task.check_limit, env=env)
        if ran.timed_out:
            return math.nan, f"check timed out after {task.check_limit:g}s"
        try:
            reward = float((logs / "verifier" / "reward.txt").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return math.nan, "check wrote no number to /logs/verifier/reward.txt"
        if not math.isfinite(reward):
            return math.nan, f"check wrote non-finite {reward}"
        return reward, None

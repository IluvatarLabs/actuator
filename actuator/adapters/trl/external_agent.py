"""A user's own agent program, run on ``task.md`` tasks in bubblewrap and scored by their tests."""

from __future__ import annotations

import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import yaml

from actuator.io.frontmatter import split_front_matter
from actuator.io.safe_tree import sha256_file
from actuator.probes.envs.base import EnvironmentTask, RolloutEnvironment
from actuator.recipes.schema import ApplianceRecipe
from actuator.runtime._process import GroupRun, run_group

logger = logging.getLogger(__name__)
_EXAMPLE_TASKS = "example:agent-tasks"
_SYSTEM_FOLDERS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc")
_FRESH = ["--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
_NEEDS_IMAGE = re.compile(r"^\s*(RUN|COPY|ADD)\b", re.IGNORECASE | re.MULTILINE)
_SECTION = re.compile(
    r"^##\s+(prompt|role:[A-Za-z0-9_.-]+|scene:[A-Za-z0-9_.-]+|user-persona)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_SHELL_WORDS = frozenset({"cd", "exec", "export", "set", ".", "source", "env"})
_HOOK_NAMES = frozenset({"conftest.py", "sitecustomize.py", "usercustomize.py", "pytest.ini"})
_AGENT_LIMIT_S = 600.0
_CHECK_LIMIT_S = 60.0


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


def _host_binds() -> list[str]:
    ours = ("proc", "dev", "tmp", "app")
    return _binds([f"/{name}" for name in sorted(os.listdir("/")) if name not in ours])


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


def external_agent_unavailable(recipe: ApplianceRecipe) -> str | None:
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
    if not sys.platform.startswith("linux") or shutil.which("bwrap") is None:
        return "External agents require Linux with bubblewrap (bwrap)."
    probe = ["bwrap", *_host_binds(), *_FRESH, "--unshare-pid", "--die-with-parent", "true"]
    if subprocess.run(probe, capture_output=True, timeout=60).returncode != 0:
        return "bubblewrap cannot start a sandbox here."
    program = (shlex.split(agent.command) or [""])[0]
    looked_up = program and "=" not in program and program not in _SHELL_WORDS
    if looked_up and shutil.which(program, path=_program_path()) is None:
        return f"transform.external_agent.command: {program!r} not found."
    return None


def _logged(argv: list[str], log: Path, *, timeout: float, env: Mapping[str, str]) -> GroupRun:
    """Run ``argv`` beside its log, and end every process it started once it is over."""
    with log.open("wb") as stream:
        return run_group(
            argv, timeout=timeout, stdout=stream, env=env, cwd=log.parent, label="External agent"
        )


class ExternalAgentEnvironment(RolloutEnvironment):
    name = "external-agent"
    title = "Your agent on task.md tasks"
    multi_turn = True
    runs_agent = True

    def __init__(self, tasks: str, command: str, *, timeout: float | None = None) -> None:
        self.command = command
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
            app = root / "app"
            given = task.folder / "environment"
            if given.is_dir():
                shutil.copytree(given, app, ignore=shutil.ignore_patterns("Dockerfile"))
            else:
                app.mkdir()
            before = _files(app)
            ran = self._run_agent(task, root, base_url=base_url, api_key=api_key, model=model)
            after = _files(app)
            changed = [name for name in {*before, *after} if before.get(name) != after.get(name)]
            size = sum(max(files.get(n, (0,))[0] for files in (before, after)) for n in changed)
            if ran.returncode != 0 and not ran.timed_out:
                return AgentEpisode(math.nan, size, f"agent exited with code {ran.returncode}")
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
        home = root / "home"
        home.mkdir()
        env = {
            **os.environ,
            "PATH": _program_path(),
            "HOME": str(home),
            "OPENAI_BASE_URL": base_url,
            "OPENAI_API_BASE": base_url,
            "OPENAI_API_KEY": api_key,
            "ACTUATOR_MODEL": model,
            "ACTUATOR_TASK": task.instruction,
            "PYTHONUNBUFFERED": "1",
        }
        writable = ["--bind", str(root / "app"), "/app", "--bind", str(home), str(home)]
        confined = ["--unshare-pid", "--die-with-parent", "--chdir", "/app"]
        command = ["/bin/sh", "-c", self.command]
        argv = ["bwrap", *_host_binds(), *_FRESH, *writable, *confined, *command]
        limit = self.timeout or task.agent_limit or _AGENT_LIMIT_S
        return _logged(argv, root / "agent.log", timeout=limit, env=env)

    @staticmethod
    def _check(task: AgentTask, app: Path, root: Path) -> tuple[float, str | None]:
        """Run the task's ``test.sh`` without a network; it writes the reward to a file."""
        if task.script is None:
            return math.nan, f"task {task.task_id!r} has no verifier/test.sh"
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
        argv = ["bwrap", *confined, *binds, *command]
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

"""Bubblewrap-sandboxed external agent environment on BenchFlow ``task.md`` tasks."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.probes.envs.base import EnvironmentTask, RolloutEnvironment
from actuator.recipes.schema import ApplianceRecipe

logger = logging.getLogger(__name__)
AGENT_TASKS_EXAMPLE = "example:agent-tasks"
_AGENT_TIMEOUT_S = 600.0
_CHECK_TIMEOUT_S = 60.0
_SYSTEM_DIRS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc")
_IMAGE_SETUP = re.compile(r"^\s*(RUN|COPY|ADD)\b", re.IGNORECASE | re.MULTILINE)
_SHELL_WORDS = frozenset({"cd", "exec", "export", "set", ".", "source", "env"})
_HOOK_FILENAMES = frozenset({"conftest.py", "sitecustomize.py", "usercustomize.py", "pytest.ini"})


def agent_tasks_folder(tasks: str) -> Path:
    """Resolve ``transform.external_agent.tasks`` (supporting ``example:agent-tasks``)."""
    if tasks.strip() == AGENT_TASKS_EXAMPLE:
        return Path(__file__).resolve().parents[2] / "examples" / "agent-tasks"
    return Path(tasks).expanduser()


def _check_script(spec: Any) -> Path | None:
    script = spec.verifier_dir / "test.sh" if spec.verifier_dir is not None else None
    return script if script is not None and script.is_file() else None


def _interpreter(script: Path) -> list[str]:
    first = script.read_text(encoding="utf-8", errors="replace").split("\n", 1)[0]
    words = first[2:].split() if first.startswith("#!") else []
    return words or ["/bin/sh"]


def _system_binds() -> list[str]:
    args: list[str] = []
    for folder in _SYSTEM_DIRS:
        path = Path(folder)
        if path.is_symlink():
            args += ["--symlink", os.readlink(folder), folder]
        elif path.is_dir():
            args += ["--ro-bind", folder, folder]
    return args


def _host_binds() -> list[str]:
    args: list[str] = []
    for entry in sorted(os.listdir("/")):
        if entry in ("proc", "dev", "tmp", "app"):
            continue
        path = f"/{entry}"
        if os.path.islink(path):
            args += ["--symlink", os.readlink(path), path]
        elif os.path.isdir(path):
            args += ["--ro-bind", path, path]
    return args


def _files(root: Path) -> dict[str, tuple[int, str]]:
    """Every file under ``root`` by relative POSIX path: ``(size, sha256)``."""
    out: dict[str, tuple[int, str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            data = path.read_bytes()
            out[path.relative_to(root).as_posix()] = (len(data), hashlib.sha256(data).hexdigest())
    return out


def _changed_bytes(
    before: Mapping[str, tuple[int, str]], after: Mapping[str, tuple[int, str]]
) -> int:
    return sum(
        max(old[0] if old else 0, new[0] if new else 0)
        for name in set(before) | set(after)
        if (old := before.get(name)) != (new := after.get(name))
    )


def _is_hook_path(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    name = parts[-1]
    if name in _HOOK_FILENAMES or name.endswith(".pth"):
        return True
    if not name.endswith(".sample"):
        for idx in range(len(parts) - 2):
            if parts[idx] == ".git" and parts[idx + 1] == "hooks":
                return True
    return False


def _scrub_planted_hooks(app: Path, before: Mapping[str, tuple[int, str]]) -> list[str]:
    """Delete agent-created or agent-modified hook files under ``app`` before verification."""
    scrubbed: list[str] = []
    for path in sorted(app.rglob("*")):
        is_link = path.is_symlink()
        if not is_link and not path.is_file():
            continue
        rel = path.relative_to(app).as_posix()
        if not _is_hook_path(rel):
            continue
        if not is_link:
            try:
                data = path.read_bytes()
            except OSError:
                continue
            if before.get(rel) == (len(data), hashlib.sha256(data).hexdigest()):
                continue
        try:
            path.unlink()
            scrubbed.append(rel)
        except PermissionError:
            try:
                path.parent.chmod(path.parent.stat().st_mode | 0o200)
                path.unlink()
                scrubbed.append(rel)
            except OSError as exc:
                logger.debug("Could not remove planted hook %s after chmod: %s", rel, exc)
        except OSError as exc:
            logger.debug("Could not remove planted hook %s: %s", rel, exc)
    return scrubbed


def _last_line(text: str) -> str:
    lines = text.strip().splitlines()
    return f": {lines[-1][:300]}" if lines else ""


def external_agent_unavailable(recipe: ApplianceRecipe) -> str | None:
    """Return a plain-English reason ``transform.external_agent`` cannot run here, or ``None``."""
    agent = recipe.transform.external_agent
    if agent is None:
        return None
    from actuator.adapters.trl.tito_proxy import load_task_md_dir

    folder = agent_tasks_folder(agent.tasks)
    try:
        specs = load_task_md_dir(folder)
    except (OSError, ValueError) as exc:
        return f"transform.external_agent.tasks: {exc}."
    if not specs:
        return f"transform.external_agent.tasks: there is no task.md under {folder}."
    for spec in specs:
        if _check_script(spec) is None:
            return (
                f"The task {spec.task_id!r} ({spec.task_dir}) has no verifier/test.sh, the "
                "check that scores it."
            )
        dockerfile = spec.task_dir / "environment" / "Dockerfile"
        if dockerfile.is_file() and _IMAGE_SETUP.search(dockerfile.read_text(encoding="utf-8")):
            return (
                f"The task {spec.task_id!r} sets up its own container image (RUN, COPY or ADD "
                "in environment/Dockerfile); train container tasks with "
                "transform.environment: harbor:<folder>."
            )
    if not sys.platform.startswith("linux"):
        return (
            "An external agent trains on Linux: it runs in a bubblewrap sandbox beside the "
            "run's vLLM server."
        )
    if shutil.which("bwrap") is None:
        return (
            "An external agent runs in a bubblewrap sandbox, and bwrap is not installed here "
            "(for example: apt install bubblewrap)."
        )
    probe = subprocess.run(
        [
            "bwrap",
            *_host_binds(),
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--unshare-pid",
            "--die-with-parent",
            "true",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if probe.returncode != 0:
        return f"bubblewrap cannot start a sandbox on this computer{_last_line(probe.stderr)}."
    try:
        words = shlex.split(agent.command)
    except ValueError as exc:
        return f"transform.external_agent.command cannot be read as a shell command ({exc})."
    program = words[0] if words else ""
    beside_python = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"
    if (
        program
        and "=" not in program
        and program not in _SHELL_WORDS
        and shutil.which(program, path=beside_python) is None
    ):
        return (
            f"transform.external_agent.command: {program!r} is not found on this computer "
            "(looked on PATH and beside this Python)."
        )
    return None


class ExternalAgentEnvironment(RolloutEnvironment):
    """An agent program trained on BenchFlow ``task.md`` tasks (``transform.external_agent``)."""

    name = "external-agent"
    title = "Your agent on task.md tasks"
    multi_turn = True
    runs_agent = True

    def __init__(self, tasks: str, command: str, *, timeout: float | None = None) -> None:
        from actuator.adapters.trl.tito_proxy import load_task_md_dir

        self.command = command
        self.timeout = timeout
        self.folder = agent_tasks_folder(tasks)
        self.specs = load_task_md_dir(self.folder)
        self._by_id = {spec.task_id: spec for spec in self.specs}
        self.description = f"{len(self.specs)} task.md tasks from {self.folder}, run by: {command}"

    def tasks(self) -> list[EnvironmentTask]:
        return [
            EnvironmentTask(prompt=spec.instruction, task_id=spec.task_id) for spec in self.specs
        ]

    def dataset_rows(self) -> list[dict[str, Any]]:
        return [
            {"prompt": [{"role": "user", "content": spec.instruction}], "task_id": spec.task_id}
            for spec in self.specs
        ]

    def score(self, state: Any, completion: Any, task: Any = None) -> float:
        return math.nan

    def run_episode(
        self, row: Mapping[str, Any], *, episode_id: str, base_url: str, api_key: str, model: str
    ) -> tuple[float, dict[str, Any]]:
        from actuator.adapters.trl.tito_proxy import run_agent_command

        spec = self._by_id[str(row["task_id"])]
        timeout = self.timeout or spec.timeout_sec or _AGENT_TIMEOUT_S
        root = Path(tempfile.mkdtemp(prefix=f"actuator-agent-{episode_id}-"))
        try:
            app = root / "app"
            home = root / "home"
            source = spec.task_dir / "environment"
            if source.is_dir():
                shutil.copytree(source, app, ignore=shutil.ignore_patterns("Dockerfile"))
            else:
                app.mkdir()
            home.mkdir()
            before = _files(app)
            env = {
                **os.environ,
                "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}",
                "HOME": str(home),
                "OPENAI_BASE_URL": base_url,
                "OPENAI_API_BASE": base_url,
                "OPENAI_API_KEY": api_key,
                "ACTUATOR_MODEL": model,
                "ACTUATOR_TASK": spec.instruction,
                "PYTHONUNBUFFERED": "1",
            }
            sandbox = [
                "bwrap",
                *_host_binds(),
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--bind",
                str(app),
                "/app",
                "--bind",
                str(home),
                str(home),
                "--unshare-pid",
                "--die-with-parent",
                "--chdir",
                "/app",
            ]
            agent = run_agent_command(
                [*sandbox, "/bin/sh", "-c", self.command],
                timeout_s=timeout,
                env=env,
                cwd=root,
                log_path=root / "agent.log",
            )
            info: dict[str, Any] = {
                "agent_seconds": round(float(agent["duration_s"]), 1),
                "agent_timed_out": bool(agent["timed_out"]),
                "diff_bytes": _changed_bytes(before, _files(app)),
            }
            if agent["timed_out"]:
                logger.warning(
                    (
                        "Agent episode %s ran past its %g s and was stopped; its task's "
                        "check scores what it left."
                    ),
                    episode_id,
                    timeout,
                )
            elif not agent["ok"]:
                why = f"the agent exited with code {agent['returncode']}"
                info.update(
                    cause="AgentFailed",
                    unscored=why + _last_line(agent["output_tail"]),
                    error=why + _last_line(agent["output_tail"]),
                )
                return math.nan, info
            scrubbed = self._scrub_planted_hooks(app, before)
            if scrubbed:
                info["scrubbed_hooks"] = scrubbed
                logger.warning(
                    "Scrubbed %d agent-planted hook file(s) before check on episode %s: %s",
                    len(scrubbed),
                    episode_id,
                    ", ".join(scrubbed),
                )
            reward, why = self._check(spec, app, root)
            if why is not None:
                info.update(cause="NoReward", unscored=why, error=why)
            return reward, info
        finally:
            shutil.rmtree(root, ignore_errors=True)

    @staticmethod
    def _scrub_planted_hooks(app: Path, before: Mapping[str, tuple[int, str]]) -> list[str]:
        return _scrub_planted_hooks(app, before)

    @staticmethod
    def _check(spec: Any, app: Path, root: Path) -> tuple[float, str | None]:
        from actuator.adapters.trl.tito_proxy import run_agent_command

        script = _check_script(spec)
        if script is None:
            return math.nan, f"the task {spec.task_id!r} has no verifier/test.sh"
        raw_t = spec.verifier.get("timeout_sec")
        timeout = (
            float(raw_t)
            if (isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool) and raw_t > 0)
            else _CHECK_TIMEOUT_S
        )
        logs = root / "logs"
        (logs / "verifier").mkdir(parents=True)
        checks = str(spec.verifier_dir)
        argv = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            *_system_binds(),
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--bind",
            str(app),
            "/app",
            "--bind",
            str(logs),
            "/logs",
            "--ro-bind",
            checks,
            "/verifier",
            "--ro-bind",
            checks,
            "/tests",
            "--chdir",
            "/app",
            *_interpreter(script),
            f"/verifier/{script.name}",
        ]
        result = run_agent_command(
            argv,
            timeout_s=timeout,
            env={
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": "/tmp",
                "LANG": "C.UTF-8",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
            },
            cwd=root,
            log_path=root / "check.log",
        )
        if result["timed_out"]:
            return math.nan, f"the task's check ran past its {timeout:g} s"
        try:
            value = float((logs / "verifier" / "reward.txt").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return (
                math.nan,
                "the task's check wrote no number to /logs/verifier/reward.txt"
                + _last_line(result["output_tail"]),
            )
        if not math.isfinite(value):
            return math.nan, f"the task's check wrote {value} to /logs/verifier/reward.txt"
        return value, None

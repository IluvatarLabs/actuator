"""Native Harbor integration for Actuator (zero ``trl.experimental.harbor`` dependency).

Provides :class:`HarborSpec`, :class:`HarborEnv`, and :class:`HarborBashEnv` directly
over the ``harbor`` package (``harbor>=0.25.0``). All ``harbor``, ``datasets``, and
``huggingface_hub`` imports happen lazily inside runtime methods so importing this
module requires only the Python standard library and never imports ``torch``.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import concurrent.futures
import functools
import importlib
import importlib.util
import json
import logging
import math
import os
import shlex
import shutil
import tempfile
import threading
import tomllib
import uuid
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = ["AGENTS", "HarborBashEnv", "HarborEnv", "HarborSpec"]

logger = logging.getLogger(__name__)

_UNSCORED_SENTINEL = object()
_MAX_EXEC_OUTPUT_CHARS = 8000
_HOOK_SCRUB_TIMEOUT_S = 15

_CONTAINER_HOOK_SCRIPT = """\
import base64, glob, hashlib, json, os, sys, sysconfig

NAMES = {"conftest.py", "sitecustomize.py", "usercustomize.py", "pytest.ini"}

def digest(path):
    if os.path.islink(path):
        try:
            return "symlink:" + os.readlink(path)
        except OSError:
            return "symlink:?"
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        try:
            st = os.lstat(path)
            return f"stat:{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            return "unreadable"

def is_git_hook(root, name):
    return (
        not name.endswith(".sample")
        and os.path.basename(root) == "hooks"
        and os.path.basename(os.path.dirname(root)) == ".git"
    )

def collect():
    found = {}
    for base in ("/app", "/workdir"):
        if not os.path.isdir(base):
            continue
        for root, dirs, files in os.walk(base, followlinks=False):
            if os.path.basename(root) == ".git":
                dirs[:] = [d for d in dirs if d == "hooks"]
            for name in files:
                if name in NAMES or name.endswith(".pth") or is_git_hook(root, name):
                    p = os.path.join(root, name)
                    found[p] = digest(p)
    site_dirs = []
    try:
        paths = sysconfig.get_paths()
        for key in ("purelib", "platlib"):
            val = paths.get(key)
            if val:
                site_dirs.append(val)
    except Exception:
        pass
    try:
        user_lib = sysconfig.get_path("purelib", "posix_user")
        if user_lib:
            site_dirs.append(user_lib)
    except Exception:
        pass
    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        site_dirs.extend(glob.glob(os.path.join(venv, "lib", "python*", "site-packages")))
    for pattern in (
        "/usr/lib/python*/dist-packages",
        "/usr/lib/python*/site-packages",
        "/usr/local/lib/python*/dist-packages",
        "/usr/local/lib/python*/site-packages",
        "/opt/*/lib/python*/site-packages",
        "/root/.local/lib/python*/site-packages",
        os.path.join(os.sep, "home", "*", ".local", "lib", "python*", "site-packages"),
    ):
        site_dirs.extend(glob.glob(pattern))
    seen = set()
    for sdir in site_dirs:
        if not sdir or not os.path.isdir(sdir):
            continue
        real = os.path.realpath(sdir)
        if real in seen:
            continue
        seen.add(real)
        try:
            entries = list(os.scandir(real))
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            if not (name in NAMES or name.endswith(".pth")):
                continue
            if entry.is_symlink() or entry.is_file(follow_symlinks=False):
                found[entry.path] = digest(entry.path)
    return found

mode = sys.argv[1]
current = collect()
if mode == "snapshot":
    print(json.dumps(current))
elif mode == "scrub":
    baseline = json.loads(base64.b64decode(sys.argv[2]).decode("utf-8"))
    removed = []
    for path, sig in sorted(current.items()):
        if baseline.get(path) != sig:
            try:
                os.unlink(path)
                removed.append(path)
            except PermissionError:
                try:
                    parent = os.path.dirname(path)
                    os.chmod(parent, os.stat(parent).st_mode | 0o200)
                    os.unlink(path)
                    removed.append(path)
                except OSError:
                    pass
            except OSError:
                pass
    print(json.dumps(removed))
"""


def _container_hook_command(mode: str, baseline: Mapping[str, str] | None = None) -> str:
    """Build a single container shell command to snapshot or scrub hook files using ``-S -I``
    so planted ``sitecustomize.py`` / ``*.pth`` files cannot execute during the scrub itself."""
    args = [shlex.quote(mode)]
    if baseline is not None:
        encoded = base64.b64encode(json.dumps(baseline).encode("utf-8")).decode("ascii")
        args.append(shlex.quote(encoded))
    script = shlex.quote(_CONTAINER_HOOK_SCRIPT)
    return (
        'PY=$(command -v python3 || command -v python || true); '
        f'if [ -n "$PY" ]; then "$PY" -S -I -c {script} {" ".join(args)}; fi'
    )

_CONTAINER_INPUT_DIR = "/".join(("", "home", "user", "input"))
_BASH_PROMPT_SUFFIX = (
    "\n\nYou have a single `bash` tool to run shell commands inside the task container "
    f"and receive combined stdout and stderr. Task inputs live under {_CONTAINER_INPUT_DIR}/. "
    "Write your final answer to /workdir/answer.txt using the `bash` tool (for example, "
    '`echo -n "<value>" > /workdir/answer.txt`). Writing the answer only in text does not '
    "submit it; only the file counts."
)


class _LocalTaskTable:
    """Minimal tabular fallback when ``datasets`` is not installed in the current environment."""

    def __init__(self, columns: dict[str, list[Any]]) -> None:
        self._columns = columns
        self.column_names = list(columns)
        self._length = len(next(iter(columns.values()), ()))

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, key: str | int) -> Any:
        if isinstance(key, str):
            return list(self._columns[key])
        return {col: values[key] for col, values in self._columns.items()}

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for idx in range(self._length):
            yield self[idx]

    def to_list(self) -> list[dict[str, Any]]:
        return list(self)


def _harbor_outcome_reward(
    *,
    environments: Sequence[Any] | None = None,
    environment_reward: Sequence[float] | None = None,
    **_kwargs: Any,
) -> list[float]:
    """Read the per-rollout scalar verifier reward from live Harbor envs or pre-recorded values."""
    if environment_reward is not None:
        return [float(score) for score in environment_reward]
    return [float(env.reward) for env in (environments or ())]


def _read_task_metadata(task_dir: Path) -> dict[str, Any]:
    """Read optional metadata fields from a task's ``task.toml`` if present and valid."""
    toml_path = task_dir / "task.toml"
    try:
        parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - malformed or missing metadata stays non-fatal
        return {}
    meta = parsed.get("metadata")
    if not isinstance(meta, Mapping):
        return {}
    return {
        "gold_answer": meta.get("gold_answer"),
        "reward_mode": meta.get("reward_mode_initial"),
        "difficulty_level": meta.get("difficulty_level"),
        "kaggle_dataset": meta.get("kaggle_dataset_name"),
    }


def _resolve_agent_class(agent: str | type[HarborEnv]) -> type[HarborEnv]:
    """Resolve an agent selector (built-in name, ``module:Class``, ``file.py:Class``, or subclass)."""
    if isinstance(agent, type):
        cls: Any = agent
    elif agent in AGENTS:
        cls = AGENTS[agent]
    elif ":" in agent:
        target, _, attr = agent.rpartition(":")
        if target.endswith(".py") or os.path.sep in target:
            mod_spec = importlib.util.spec_from_file_location(Path(target).stem, target)
            if mod_spec is None or mod_spec.loader is None:
                raise ImportError(f"Cannot load Harbor agent module from {target!r}")
            module = importlib.util.module_from_spec(mod_spec)
            mod_spec.loader.exec_module(module)
        else:
            module = importlib.import_module(target)
        cls = getattr(module, attr)
    else:
        raise ValueError(
            f"Unknown Harbor agent {agent!r}; expected one of {sorted(AGENTS)}, "
            f"'pkg.module:Class', 'path/to/file.py:Class', or a HarborEnv subclass."
        )
    if not (isinstance(cls, type) and issubclass(cls, HarborEnv)):
        raise TypeError(f"Harbor agent {agent!r} must resolve to a HarborEnv subclass, got {cls!r}")
    return cls


class HarborEnv:
    """Synchronous Harbor container environment driven by a dedicated daemon event loop.

    Each instance owns a background asyncio loop thread because Harbor's async container
    clients bind to the loop on which they are created. Every Harbor coroutine executes
    through :meth:`_run`, allowing callers to distinguish Harbor container/verifier errors
    from host-side failures cleanly.
    """

    PROMPT_SUFFIX: str = ""

    def __init__(self, environment_type: str = "docker") -> None:
        self._environment_type = environment_type
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(
            target=self._loop.run_forever,
            name="actuator-harbor-loop",
            daemon=True,
        )
        self._loop_thread.start()
        self._env: Any = None
        self._task: Any = None
        self._paths: Any = None
        self._reward: Any = _UNSCORED_SENTINEL
        self._hook_snapshot: dict[str, str] | None = None
        self._scrubbed_hooks: list[str] = []
        self._closed = False
        _LIVE_ENVS.add(self)

    _OUTER_GRACE_S = 120.0
    """How much longer than a step's own Harbor timeout the caller waits for the loop to answer
    (a wedged container backend must not hang training forever)."""

    def _run(self, coro: Any, *, timeout_s: float | None = None) -> Any:
        """Execute ``coro`` on this environment's dedicated event loop and return its result,
        waiting at most ``timeout_s`` plus a grace when given."""
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        limit = None if timeout_s is None else float(timeout_s) + self._OUTER_GRACE_S
        try:
            return future.result(timeout=limit)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise TimeoutError(
                f"The task's container did not answer within {limit:.0f} seconds."
            ) from exc

    def reset(self, task_dir: str | None = None, **_kwargs: Any) -> str:
        """Start the container for ``task_dir`` and return the task instruction."""
        if task_dir is None:
            raise ValueError("HarborEnv.reset requires `task_dir` from the task dataset row.")
        instruction = self._run(self._start(task_dir), timeout_s=self._build_timeout(task_dir))
        self._reward = _UNSCORED_SENTINEL
        return f"{instruction}{self.PROMPT_SUFFIX}"

    def _exec(self, command: str, timeout: int = 180) -> str:
        """Run ``command`` inside the active task container and return combined output."""
        if self._env is None:
            raise RuntimeError("Harbor container is not active; call reset(task_dir) first.")
        result = self._run(self._env.exec(command, timeout_sec=timeout), timeout_s=timeout)
        combined = (result.stdout or "") + (result.stderr or "")
        if len(combined) > _MAX_EXEC_OUTPUT_CHARS:
            combined = combined[:_MAX_EXEC_OUTPUT_CHARS] + "\n... [truncated]"
        return combined or f"(empty output, rc={result.return_code})"

    @property
    def reward(self) -> float:
        """Lazily run the task's Harbor verifier once and return its scalar reward; NaN (not
        scored) when no container is running or the verifier recorded no reward."""
        if self._env is None:
            return math.nan
        if self._reward is _UNSCORED_SENTINEL:
            timeout = float(self._task.config.verifier.timeout_sec) if self._task else None
            self._reward = self._run(self._verify(), timeout_s=timeout)
        return float(self._reward)

    @staticmethod
    def _build_timeout(task_dir: str) -> float | None:
        """The task's own limit on starting its container (``[environment] build_timeout_sec``,
        600 s by default), as Harbor's trial applies it."""
        try:
            from harbor.models.task.task import Task

            return float(Task(task_dir=Path(task_dir)).config.environment.build_timeout_sec)
        except Exception:  # noqa: BLE001 - an unreadable task fails in _start, where it is said
            return None

    async def _start(self, task_dir: str) -> str:
        from harbor.environments.factory import EnvironmentFactory
        from harbor.models.task.task import Task
        from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
        from harbor.models.trial.paths import TrialPaths

        from harbor.trial.errors import EnvironmentStartTimeoutError

        await self._stop()
        self._task = Task(task_dir=Path(task_dir))
        trial_dir = Path(tempfile.mkdtemp(prefix="actuator_harbor_"))
        self._paths = TrialPaths(trial_dir=trial_dir)
        self._paths.mkdir()

        self._env = EnvironmentFactory.create_environment_from_config(
            config=TrialEnvironmentConfig(type=self._environment_type),
            environment_dir=self._task.paths.environment_dir,
            environment_name=self._task.short_name,
            session_id=uuid.uuid4().hex,
            trial_paths=self._paths,
            task_env_config=self._task.config.environment,
        )
        build_timeout = float(self._task.config.environment.build_timeout_sec)
        try:  # Harbor's trial bounds the start the same way (trial.py, _start_agent_environment)
            await asyncio.wait_for(self._env.start(force_build=False), timeout=build_timeout)
        except TimeoutError as exc:
            raise EnvironmentStartTimeoutError(
                f"Environment start timed out after {build_timeout} seconds"
            ) from exc
        await self._stage_dockerfile_copies()
        await self._env.run_healthcheck()
        await self._env.exec(f"mkdir -p /workdir {_CONTAINER_INPUT_DIR}")
        await self._setup()
        self._scrubbed_hooks = []
        self._hook_snapshot = await self._snapshot_hooks()
        return str(self._task.instruction)

    async def _stage_dockerfile_copies(self) -> None:
        """Ensure plain ``COPY <src> <dst>`` files exist in remote sandbox backends that skip them."""
        if self._task is None or self._env is None:
            return
        dockerfile = self._task.paths.environment_dir / "Dockerfile"
        if not dockerfile.is_file():
            return
        for raw_line in dockerfile.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line.upper().startswith("COPY ") or "--from" in line:
                continue
            tokens = [tok for tok in line[5:].split() if not tok.startswith("--")]
            if len(tokens) < 2:
                continue
            *sources, destination = tokens
            for src in sources:
                local_path = self._task.paths.environment_dir / src
                if not local_path.is_file():
                    continue
                remote_path = (
                    destination
                    if len(sources) == 1 and not destination.endswith("/")
                    else destination.rstrip("/") + "/" + Path(src).name
                )
                parent_dir = remote_path.rsplit("/", 1)[0] or "/"
                staged = f"/tmp/{uuid.uuid4().hex}"
                await self._env.upload_file(local_path, staged)
                await self._env.exec(
                    f"mkdir -p {shlex.quote(parent_dir)} && mv {shlex.quote(staged)} {shlex.quote(remote_path)}",
                    user="root",
                )

    async def _setup(self) -> None:
        """Optional hook for subclasses to prepare the running task container."""

    async def _exec_hook_cmd(self, command: str) -> Any | None:
        """Run a bounded hook snapshot/scrub command, preferring root and falling back cleanly."""
        if self._env is None:
            return None
        try:
            result = await asyncio.wait_for(
                self._env.exec(command, timeout_sec=_HOOK_SCRUB_TIMEOUT_S, user="root"),
                timeout=_HOOK_SCRUB_TIMEOUT_S + 5.0,
            )
            if getattr(result, "return_code", 0) == 0:
                return result
        except Exception:  # noqa: BLE001 - root user may be unavailable on some backends
            pass
        try:
            result = await asyncio.wait_for(
                self._env.exec(command, timeout_sec=_HOOK_SCRUB_TIMEOUT_S),
                timeout=_HOOK_SCRUB_TIMEOUT_S + 5.0,
            )
            if getattr(result, "return_code", 0) == 0:
                return result
        except Exception:  # noqa: BLE001 - tolerate minimal/unusual containers without breaking runs
            pass
        return None

    async def _snapshot_hooks(self) -> dict[str, str] | None:
        """Record pre-existing hook files inside ``/app``, ``/workdir``, and ``site-packages``."""
        result = await self._exec_hook_cmd(_container_hook_command("snapshot"))
        if result is None:
            return None
        raw = (getattr(result, "stdout", None) or "").strip()
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(parsed, dict):
            return None
        return {str(k): str(v) for k, v in parsed.items()}

    async def _scrub_hooks(self) -> list[str]:
        """Remove newly created or modified hook files before running the container verifier."""
        if self._hook_snapshot is None:
            return []
        result = await self._exec_hook_cmd(_container_hook_command("scrub", self._hook_snapshot))
        if result is None:
            return []
        raw = (getattr(result, "stdout", None) or "").strip()
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
        except ValueError:
            return []
        if not isinstance(parsed, list):
            return []
        removed = [str(p) for p in parsed]
        if removed:
            self._scrubbed_hooks = removed
            logger.warning(
                "Scrubbed %d agent-planted hook file(s) inside Harbor container before verify: %s",
                len(removed),
                ", ".join(removed),
            )
        return removed

    async def _verify(self) -> float:
        from harbor.models.trial.paths import EnvironmentPaths
        from harbor.trial.errors import VerifierTimeoutError
        from harbor.verifier.verifier import Verifier

        env_paths = EnvironmentPaths.for_os(self._env.os)
        await self._env.empty_dirs([env_paths.verifier_dir], chmod=True)
        await self._scrub_hooks()
        verifier = Verifier(
            task=self._task,
            trial_paths=self._paths,
            environment=self._env,
            override_env=self._task.config.verifier.env or None,
        )
        timeout = float(self._task.config.verifier.timeout_sec)
        try:  # as Harbor's trial runs it (trial.py, _verify_with_timeout)
            result = await asyncio.wait_for(verifier.verify(), timeout=timeout)
        except TimeoutError as exc:
            raise VerifierTimeoutError(
                f"Verifier execution timed out after {timeout} seconds"
            ) from exc
        rewards = result.rewards or {}
        if "reward" in rewards:
            return float(rewards["reward"])
        if rewards:
            return float(next(iter(rewards.values())))
        return math.nan

    async def _stop(self) -> None:
        try:
            if self._env is not None:
                env = self._env
                self._env = None
                await env.stop(delete=True)
        finally:
            self._hook_snapshot = None
            self._scrubbed_hooks = []
            if self._paths is not None:
                trial_dir = getattr(self._paths, "trial_dir", None)
                if trial_dir is not None:
                    shutil.rmtree(trial_dir, ignore_errors=True)
                self._paths = None

    # Private: TRL offers every public method of an environment to the model as a tool
    # (grpo_trainer.py lists the class's functions not starting with "_"), and a model that
    # called close would end its own episode's container.
    def _close(self) -> None:
        """Stop any running container and shut down this environment's event loop."""
        if self._closed:
            return
        self._closed = True
        try:
            if not self._loop.is_closed():
                self._run(self._stop(), timeout_s=60.0)
        except Exception:  # noqa: BLE001 - best-effort container teardown
            pass
        finally:
            if not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._loop_thread.join(timeout=2.0)
                if not self._loop.is_closed() and not self._loop.is_running():
                    self._loop.close()

    def __del__(self) -> None:
        try:
            self._close()
        except Exception:  # noqa: BLE001 - never raise from finalizer
            pass


_LIVE_ENVS: weakref.WeakSet[HarborEnv] = weakref.WeakSet()
"""Every environment not yet closed, so a process that trains through the Python API and ends
early (an error, or Ctrl-C in the caller's own program) stops their containers when it exits: an
episode's own close never runs then, and a container left behind keeps running until someone
removes it by hand. The command line ends on Ctrl-C and SIGTERM without exit handlers and removes
a run's task containers itself (``cli/launch._playing_here`` and ``after_playing``)."""


@atexit.register
def _close_live_envs() -> None:
    for env in list(_LIVE_ENVS):
        env._close()


class HarborBashEnv(HarborEnv):
    """Single-tool Harbor bash environment exposing ``bash(command, timeout=180)``."""

    PROMPT_SUFFIX = _BASH_PROMPT_SUFFIX

    def bash(self, command: str, timeout: int = 180) -> str:
        """Run a shell command inside the task container and return combined stdout and stderr.

        Args:
            command: The shell command to run inside the container.
            timeout: Maximum execution time in seconds before aborting the command.

        Returns:
            Combined stdout and stderr output from the command.
        """
        return self._exec(command, timeout=timeout)


AGENTS: dict[str, type[HarborEnv]] = {"bash": HarborBashEnv}


class HarborSpec:
    """Task suite specification bridging a Harbor task directory into GRPO trainers.

    Exposes ``.train_dataset``, ``.environment_factory``, and ``.reward_funcs`` directly
    over ``harbor>=0.25.0`` with zero ``trl.experimental.harbor`` dependency.
    """

    def __init__(
        self,
        dataset: str,
        *,
        agent: str | type[HarborEnv] = "bash",
        environment_type: str = "docker",
        num_tasks: int | None = None,
        indices: list[int] | None = None,
        include_metadata: bool = True,
    ) -> None:
        if num_tasks is not None and indices is not None:
            raise ValueError("Provide num_tasks or indices, not both.")
        self._dataset = str(dataset)
        self._environment_type = environment_type
        self._num_tasks = num_tasks
        self._indices = list(indices) if indices is not None else None
        self._include_metadata = include_metadata
        self._env_cls = _resolve_agent_class(agent)

    @functools.cached_property
    def _task_dirs(self) -> list[Path]:
        local = Path(self._dataset)
        if (local / "tasks").is_dir():
            root = local / "tasks"
        elif local.is_dir() and any(local.glob("*/task.toml")):
            root = local
        else:
            from huggingface_hub import snapshot_download

            downloaded = Path(
                snapshot_download(self._dataset, repo_type="dataset", allow_patterns=["tasks/**"])
            )
            root = downloaded / "tasks"

        dirs = sorted(cfg.parent for cfg in root.glob("*/task.toml"))
        if self._indices is not None:
            dirs = [dirs[i] for i in self._indices]
        elif self._num_tasks is not None:
            dirs = dirs[: self._num_tasks]
        if not dirs:
            raise ValueError(f"No tasks (dir with task.toml) found under {root}")
        return dirs

    @functools.cached_property
    def train_dataset(self) -> Any:
        """Dataset of Harbor task rows (``datasets.Dataset`` when installed, else table view)."""
        dirs = self._task_dirs
        columns: dict[str, list[Any]] = {
            "prompt": [[{"role": "user", "content": ""}] for _ in dirs],
            "task_dir": [str(task_dir) for task_dir in dirs],
            "task_index": (
                list(self._indices) if self._indices is not None else list(range(len(dirs)))
            ),
        }
        if self._include_metadata:
            metas = [_read_task_metadata(task_dir) for task_dir in dirs]
            for key in ("gold_answer", "reward_mode", "difficulty_level", "kaggle_dataset"):
                columns[key] = [meta.get(key) for meta in metas]
        try:
            from datasets import Dataset
        except ImportError:
            return _LocalTaskTable(columns)
        return Dataset.from_dict(columns)

    @functools.cached_property
    def environment_factory(self) -> Callable[[], HarborEnv]:
        """Picklable zero-argument factory constructing a fresh :class:`HarborEnv`."""
        return functools.partial(self._env_cls, environment_type=self._environment_type)

    @property
    def reward_funcs(self) -> Callable[..., list[float]]:
        """Outcome reward callable reading each rollout's Harbor verifier score."""
        return _harbor_outcome_reward

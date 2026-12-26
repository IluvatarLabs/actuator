"""Harbor tasks as a training environment: container lifecycle, hooks, and task scoring."""

from __future__ import annotations

import asyncio
import atexit
import base64
import functools
import importlib.util
import json
import logging
import math
import re
import shlex
import shutil
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.trl._methods_rewards import TrainingEnvironment, call_tools, tools_schema
from actuator.errors import ActuatorRefusal
from actuator.probes.envs.base import EnvironmentTask, StepResult, task_row
from actuator.recipes.schema import HARBOR

logger = logging.getLogger(__name__)
_GRACE_S = 120.0  # what docker gets beyond a step's own limit
_INPUT_DIR = "/".join(("", "home", "user", "input"))
_LIVE: weakref.WeakSet[Any] = weakref.WeakSet()
_CONTAINER_HOOK_SCRIPT = (
    "import base64,glob,hashlib,json,os,sys,sysconfig\n"
    'N={"conftest.py","sitecustomize.py","usercustomize.py","pytest.ini"}\n'
    "def dig(p):\n"
    " try: return ('symlink:'+os.readlink(p)) if os.path.islink(p) else hashlib.sha256(open(p,'rb').read()).hexdigest()\n"
    " except OSError: return 'unreadable'\n"
    "def rm(p):\n"
    " try: os.unlink(p); return True\n"
    " except PermissionError:\n"
    "  try: os.chmod(os.path.dirname(p),os.stat(os.path.dirname(p)).st_mode|0o200); os.unlink(p); return True\n"
    "  except OSError: return False\n"
    " except OSError: return False\n"
    "out={}\n"
    "for b in {'/app','/workdir','/workspace',os.getcwd()}-{'/'}:\n"
    " for r,ds,fs in (os.walk(b,followlinks=False) if os.path.isdir(b) else ()):\n"
    "  if os.path.basename(r)=='.git': ds[:]=[d for d in ds if d=='hooks']\n"
    "  gh=os.path.basename(r)=='hooks' and os.path.basename(os.path.dirname(r))=='.git'\n"
    "  for f in fs:\n"
    "   if f in N or f.endswith('.pth') or (gh and not f.endswith('.sample')): p=os.path.join(r,f); out[p]=dig(p)\n"
    "sd=[v for k in ('purelib','platlib') if (v:=sysconfig.get_paths().get(k))]\n"
    "for pat in ('/usr/lib/python*/*-packages','/usr/local/lib/python*/*-packages','/opt/*/lib/python*/site-packages','/root/.local/lib/python*/site-packages',os.path.join(os.sep,'home','*','.local/lib/python*/site-packages')): sd+=glob.glob(pat)\n"
    "for d in {os.path.realpath(x) for x in sd if x and os.path.isdir(x)}:\n"
    " for e in (os.scandir(d) if os.access(d,os.R_OK) else ()):\n"
    "  if (e.name in N or e.name.endswith('.pth')) and (e.is_symlink() or e.is_file(follow_symlinks=False)): out[e.path]=dig(e.path)\n"
    "print(json.dumps(out if sys.argv[1]=='snapshot' else [p for p,s in sorted(out.items()) if json.loads(base64.b64decode(sys.argv[2])).get(p)!=s and rm(p)]))"
)


def _container_hook_command(mode: str, baseline: dict[str, str] | None = None) -> str:
    argument = ""
    if baseline is not None:
        encoded = base64.b64encode(json.dumps(baseline).encode()).decode("ascii")
        argument = f" {shlex.quote(encoded)}"
    return (
        'PY=$(command -v python3 || command -v python || true); if [ -n "$PY" ]; then '
        f'"$PY" -S -I -c {shlex.quote(_CONTAINER_HOOK_SCRIPT)} {shlex.quote(mode)}{argument}; fi'
    )


async def run_hook(container: Any, mode: str, baseline: dict[str, str] | None = None) -> Any:
    """What the files a verifier's Python or git would run are, by path (``snapshot``), or those
    planted since ``baseline``, once deleted (``scrub``). Run as root where the image allows it."""
    command = _container_hook_command(mode, baseline)
    for user in ({"user": "root"}, {}):
        try:
            done = await asyncio.wait_for(
                container.exec(command, timeout_sec=15, **user), timeout=20.0
            )
            if done.return_code == 0 and (done.stdout or "").strip():
                return json.loads(done.stdout)
        except Exception as exc:
            logger.debug("Harbor hook skipped: %s", exc)
    return None


def _close_all() -> None:
    for env in list(_LIVE):
        env._close()


@functools.cache
def _harbor_bash_env_cls() -> type:
    """Build TRL's ``HarborBashEnv`` subclass lazily so importing ``harbor_native`` stays light."""
    from harbor.models.task.task import Task
    from harbor.models.trial.error_policy import FailureCause, policy_for
    from harbor.trial.errors import EnvironmentStartTimeoutError, VerifierTimeoutError
    from trl.experimental import harbor as trl_harbor

    class HarborBashEnv(trl_harbor.HarborBashEnv):
        """TRL's container environment with time limits, hook scrubbing, and trial cleanup."""

        PROMPT_SUFFIX = (
            f"\n\nUse `bash` in the container (inputs in {_INPUT_DIR}/). "
            "Write your answer to /workdir/answer.txt."
        )

        def __init__(self) -> None:
            super().__init__()
            self.failure: Exception | None = None
            self.failed = ""
            self._limit_s = 0.0
            self._hooks: dict[str, str] | None = None
            _LIVE.add(self)

        def _run(self, work: Any) -> Any:
            limit = self._limit_s + _GRACE_S
            pending = asyncio.run_coroutine_threadsafe(work, self._loop)
            try:
                return pending.result(timeout=limit)
            except TimeoutError as exc:
                if pending.done():
                    raise
                pending.cancel()
                raise TimeoutError(f"Container timed out after {limit:.0f}s.") from exc

        def reset(self, task_dir: str | None = None, **_row: Any) -> str:
            if task_dir is None:
                raise ValueError("HarborBashEnv.reset requires task_dir.")
            self.failure = None
            self.failed = ""
            try:
                wants = Task(task_dir=Path(task_dir)).config.environment
                hc = wants.healthcheck
                extra = (
                    0.0
                    if hc is None
                    else hc.start_period_sec + hc.retries * (hc.timeout_sec + hc.interval_sec)
                )
                self._limit_s = float(wants.build_timeout_sec + extra)
                return super().reset(task_dir)
            except Exception as exc:
                self._fail(exc, Path(task_dir).name, "started")
                return f"{self.failed} There is nothing to do."

        @property
        def reward(self) -> float:
            if self._env is not None and self.failure is None:
                self._limit_s = float(self._task.config.verifier.timeout_sec)
                try:
                    return super().reward
                except Exception as exc:
                    self._fail(exc, self._task.task_dir.name, "scored")
            known = self.failure is None and isinstance(self._reward, float)
            return self._reward if known else math.nan

        def bash(self, command: str, timeout: int = 180) -> str:
            """Run a shell command inside the task container.

            Args:
                command: The shell command to run.
                timeout: Seconds to wait for it.
            """
            if self._env is None:
                raise RuntimeError("Harbor container not active; call reset() first.")
            self._limit_s = float(timeout)
            return self._exec(command, timeout=timeout)

        def _fail(self, exc: Exception, task: str, stage: str) -> None:
            self.failure = exc
            unset = re.fullmatch(
                r"Environment variable '([^']+)' not found in host environment", str(exc).strip()
            )
            if unset:
                self.failed = (
                    f"Task {task} needs the environment variable {unset[1]}, which is not set."
                )
            elif policy_for(type(exc).__name__).cause is FailureCause.VERIFIER_FAILED:
                self.failed = f"Task {task}'s verifier gave no reward; check it."
            else:
                self.failed = (
                    f"Task {task} could not be {stage} ({type(exc).__name__}); check Docker."
                )
            logger.debug("Harbor task %s could not be %s", task, stage, exc_info=exc)
            self._remove()

        async def _start(self, task_dir: str) -> str:
            try:
                return await asyncio.wait_for(super()._start(task_dir), timeout=self._limit_s)
            except TimeoutError as exc:
                raise EnvironmentStartTimeoutError(
                    f"Start timed out after {self._limit_s}s"
                ) from exc

        async def _upload_build_files(self) -> None:
            """Nothing: docker's build copies them, and may have removed them on purpose."""

        async def _setup(self) -> None:
            atexit.unregister(_close_all)
            atexit.register(_close_all)
            self._hooks = await run_hook(self._env, "snapshot")

        async def _verify(self) -> float:
            if self._hooks is not None:
                planted = await run_hook(self._env, "scrub", self._hooks)
                if planted:
                    logger.warning("Scrubbed planted hooks: %s", ", ".join(planted))
            try:
                reward = await asyncio.wait_for(super()._verify(), timeout=self._limit_s)
            except TimeoutError as exc:
                raise VerifierTimeoutError(f"Verifier timed out after {self._limit_s}s") from exc
            told = self._paths.reward_json_path
            empty = told.is_file() and not json.loads(told.read_text(encoding="utf-8"))
            return math.nan if empty else reward

        async def _stop(self) -> None:
            paths = self._paths
            self._paths = None
            try:
                await super()._stop()
            finally:
                if paths is not None:
                    shutil.rmtree(paths.trial_dir, ignore_errors=True)

        def _remove(self) -> None:
            self._limit_s = 0.0
            try:
                self._run(self._stop())
            except Exception as exc:
                logger.debug("Harbor container stop failed: %s", exc)

        def _close(self) -> None:
            if self._loop.is_closed():
                return
            self._remove()
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._loop_thread.join(timeout=2.0)
            if not self._loop_thread.is_alive():
                self._loop.close()

        __del__ = _close

    return HarborBashEnv


class HarborSpec(TrainingEnvironment):
    """A folder or Hub dataset of Harbor tasks: all of them, or those a ``split`` lists."""

    name = "harbor"
    multi_turn = True
    max_turns = 8

    def __init__(self, dataset: str, *, split: Sequence[Mapping[str, Any]] | None = None) -> None:
        super().__init__()
        self.dataset = dataset
        self.split = split
        self.description = f"Harbor task set ({dataset})"

    def _listed(self, names: Sequence[str]) -> list[int]:
        """Where the split's tasks are now: by name, or by position in a split without names."""
        places = []
        for row in self.split or ():
            at = int(row["task_index"])
            name = row.get("task")
            if name is not None and names[at : at + 1] != [name]:
                at = names.index(name) if names.count(name) == 1 else len(names)
            if at >= len(names):
                raise ActuatorRefusal(
                    f"The split lists the task {name or at!r}, which {self.dataset} no longer "
                    "holds under that name. Split the task set again. Nothing was run."
                )
            places.append(at)
        return places

    @functools.cached_property
    def rows(self) -> list[dict[str, Any]]:
        """Each task's folder, and its place in the whole set."""
        from actuator.harness.task_sets import task_folders

        folders = task_folders(self.dataset)
        every = range(len(folders))
        places = every if self.split is None else self._listed([f.name for f in folders])
        return [{"task_index": at, "task_dir": str(folders[at])} for at in places]

    @functools.cached_property
    def train_dataset(self) -> Any:
        from trl.experimental.harbor import HarborSpec as TrlTasks

        tasks = TrlTasks(self.dataset, indices=[row["task_index"] for row in self.rows])
        tasks._task_dirs = [Path(row["task_dir"]) for row in self.rows]
        return tasks.train_dataset

    @functools.cached_property
    def environment_factory(self) -> type:
        return _harbor_bash_env_cls()

    @functools.cached_property
    def tools_schema(self) -> list[dict[str, Any]]:
        return tools_schema(self.environment_factory)

    def trl_environment_factory(self) -> type:
        return self.environment_factory

    def tasks(self) -> list[EnvironmentTask]:
        return [
            EnvironmentTask(
                [{"role": "user", "content": ""}], metadata=row, task_id=str(row["task_index"])
            )
            for row in self.rows
        ]

    def reset(self, task: EnvironmentTask | Mapping[str, Any]) -> dict[str, Any]:
        env = self.environment_factory()
        said = env.reset(task_row(task).get("task_dir"))
        messages = [{"role": "user", "content": said}]
        return {"env": env, "task": task, "initial_messages": messages, "turns": 0}

    def step(self, state: dict[str, Any], response: str, tool_calls: Any = None) -> StepResult:
        state["turns"] += 1
        if state["env"].failure is not None:
            return StepResult("", math.nan, True)
        if not tool_calls or state["turns"] >= self.max_turns:
            return StepResult("", self.score(state, response), True)
        results = call_tools(state["env"], tool_calls)
        said = "\n".join(result.content for result in results)
        return StepResult(said, 0.0, False, tool_results=results)

    def score(self, state: Any, completion: Any, task: Any = None) -> float:
        return self._reward_of(state["env"])

    def close_episode(self, state: Any) -> None:
        state["env"]._close()

    def _reward_of(self, env: Any) -> float:
        reward = env.reward
        if env.failure is not None:
            self.causes[type(env.failure).__name__] += 1
            self.advice = env.failed
        return reward

    def scores(
        self,
        completions: Sequence[Any],
        *,
        environments: Sequence[Any] = (),
        environment_reward: Sequence[float | None] | None = None,
        **columns: Any,
    ) -> list[float]:
        if environment_reward is not None:  # played, and scored, in TRL's rollout process
            return [math.nan if value is None else float(value) for value in environment_reward]
        return [self._reward_of(env) for env in environments]


def load_harbor_environment(spec: str, **kwargs: Any) -> HarborSpec:
    if importlib.util.find_spec("harbor") is None:
        raise ActuatorRefusal("Harbor task sets require the `harbor` package.")
    return HarborSpec(spec.removeprefix(HARBOR).strip(), **kwargs)

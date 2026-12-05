"""Tests for Prime Intellect `verifiers` adapter and unified RolloutEnvironment loading."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from actuator.adapters.trl.environments import (
    CallableEnvironmentAdapter,
    VerifiersEnvironmentAdapter,
    load_verifiers_environment,
    resolve_environment,
)
from actuator.errors import ActuatorRefusal
from actuator.probes.envs import load_environment

# ---------------------------------------------------------------------------
# Fake Prime Intellect verifiers v1 (Taskset / Task) & v0 (SingleTurn / MultiTurn)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FakeTaskData:
    prompt: str
    answer: str
    system_prompt: str = "Answer concisely."
    id: str = "task-0"


class _FakeVf1Task:
    def __init__(self, data: _FakeTaskData, *, fail_score: bool = False) -> None:
        self.data = data
        self.key = data.id
        self._fail_score = fail_score
        self.setup_called = False

    async def setup(self) -> None:
        self.setup_called = True

    async def score(self, trace: Any) -> float:
        if self._fail_score:
            raise RuntimeError("verifier sandbox crashed")
        return 1.0 if self.data.answer in trace.last_reply else 0.0


class _FakeVf1Taskset:
    description = "Fake verifiers v1 async taskset"

    def __init__(self, tasks: list[_FakeVf1Task]) -> None:
        self._tasks = tasks

    def __iter__(self):
        return iter(self._tasks)


class _FakeVf0Rubric:
    def score_rollout(self, prompt: Any, completion: Any, answer: Any, state: Any = None) -> float:
        text = completion if isinstance(completion, str) else completion[-1]["content"]
        return 1.0 if str(answer) in text else 0.0


class _FakeVf0MultiTurnEnv:
    description = "Fake verifiers v0 multi-turn env"
    max_turns = 3

    def __init__(self) -> None:
        self.rubric = _FakeVf0Rubric()
        self.dataset = [
            {"id": "m0", "question": "Guess the secret code", "answer": "ALPHA-9"},
            {"id": "m1", "question": "Ask for hint then answer", "answer": "BETA-4"},
        ]

    def is_completed(self, messages: list[dict[str, Any]], state: dict[str, Any]) -> bool:
        return "FINAL:" in messages[-1]["content"]

    def env_response(
        self, messages: list[dict[str, Any]], state: dict[str, Any]
    ) -> tuple[dict[str, str], dict[str, Any]]:
        turns = state.get("hints", 0) + 1
        return (
            {"role": "user", "content": f"Hint #{turns}: code is ALPHA-9"},
            {**state, "hints": turns},
        )


def test_verifiers_v1_taskset_adapter_async_scoring_and_resilience() -> None:
    t0 = _FakeVf1Task(_FakeTaskData(prompt="2+2?", answer="4", id="t0"))
    t1 = _FakeVf1Task(_FakeTaskData(prompt="3+3?", answer="6", id="t1"), fail_score=True)
    taskset = _FakeVf1Taskset([t0, t1])

    adapter = VerifiersEnvironmentAdapter(taskset, name="fake-v1")
    tasks = adapter.tasks()
    assert len(tasks) == 2
    assert tasks[0].task_id == "t0"
    assert tasks[0].system_prompt == "Answer concisely."

    # Good task runs setup() and async score(trace) -> 1.0.
    s0 = adapter.reset(tasks[0])
    assert t0.setup_called is True
    assert adapter.score(s0, "The answer is 4", tasks[0]) == 1.0

    # Broken task returns NaN (never crashes run) and counts the cause.
    s1 = adapter.reset(tasks[1])
    val = adapter.score(s1, "6", tasks[1])
    assert math.isnan(val)
    assert adapter.task_causes["RuntimeError"] == 1


def test_verifiers_step1_all_fail_refuses_while_partial_fail_continues() -> None:
    t0 = _FakeVf1Task(_FakeTaskData(prompt="a", answer="x", id="t0"), fail_score=True)
    t1 = _FakeVf1Task(_FakeTaskData(prompt="b", answer="y", id="t1"), fail_score=True)
    adapter = VerifiersEnvironmentAdapter(_FakeVf1Taskset([t0, t1]), name="broken-vf")
    reward = adapter.reward_func()
    rows = adapter.dataset_rows()

    with pytest.raises(ActuatorRefusal, match="RuntimeError"):
        reward(
            completions=["x", "y"],
            prompts=[r["prompt"] for r in rows],
            answer=[r["answer"] for r in rows],
            _vf_task=[r["_vf_task"] for r in rows],
        )

    # Partial failure succeeds on surviving rollout and logs unscored share.
    t_ok = _FakeVf1Task(_FakeTaskData(prompt="a", answer="x", id="ok"))
    t_bad = _FakeVf1Task(_FakeTaskData(prompt="b", answer="y", id="bad"), fail_score=True)
    partial = VerifiersEnvironmentAdapter(_FakeVf1Taskset([t_ok, t_bad]), name="partial-vf")
    rows2 = partial.dataset_rows()
    logged: dict[str, float] = {}
    vals = partial.reward_func()(
        completions=["x", "y"],
        prompts=[r["prompt"] for r in rows2],
        answer=[r["answer"] for r in rows2],
        _vf_task=[r["_vf_task"] for r in rows2],
        log_metric=lambda k, v: logged.__setitem__(k, v),
    )
    assert vals[0] == 1.0
    assert math.isnan(vals[1])
    assert logged["frac_answers_unscored"] == pytest.approx(0.5)
    summary = partial.unscored_summary()
    assert summary == {
        "answers": 2,
        "answers_unscored": 1,
        "unscored_causes": {"RuntimeError": 1},
    }


def test_verifiers_v0_multiturn_env_stepping_and_scoring() -> None:
    vf_env = _FakeVf0MultiTurnEnv()
    adapter = VerifiersEnvironmentAdapter(vf_env, name="fake-v0-multi")
    assert adapter.multi_turn is True
    assert adapter.max_turns == 3

    tasks = adapter.tasks()
    assert len(tasks) == 2
    state = adapter.reset(tasks[0])

    step1 = adapter.step(state, "Can I get a hint?")
    assert step1.done is False
    assert "ALPHA-9" in step1.observation

    step2 = adapter.step(state, "FINAL: ALPHA-9")
    assert step2.done is True
    assert step2.reward == 1.0


def test_load_verifiers_from_local_file_and_unified_registry(tmp_path: Path) -> None:
    env_file = tmp_path / "custom_vf_env.py"
    env_file.write_text(
        "class _Rubric:\n"
        "    def score_rollout(self, prompt, completion, answer):\n"
        "        return 1.0 if answer in completion else 0.0\n"
        "class _Env:\n"
        "    dataset = [{'prompt': 'Echo ping', 'answer': 'ping'}]\n"
        "    rubric = _Rubric()\n"
        "def load_environment():\n"
        "    return _Env()\n",
        encoding="utf-8",
    )

    spec = f"vf:{env_file}:load_environment"
    env = load_environment(spec)
    assert isinstance(env, VerifiersEnvironmentAdapter)
    assert len(env.tasks()) == 1
    assert env.score(env.reset(env.tasks()[0]), "ping!", env.tasks()[0]) == 1.0

    # Same via resolve_environment
    env2 = resolve_environment(spec)
    assert len(env2.tasks()) == 1

    with pytest.raises(ActuatorRefusal):
        load_verifiers_environment("vf:definitely_nonexistent_verifiers_pkg_xyz")


def test_callable_environment_adapter_wraps_trl_factory() -> None:
    class _CounterEnv:
        def __init__(self) -> None:
            self.total = 0

        def reset(self, target: int = 10) -> str:
            self.target = target
            self.total = 0
            return f"Reach {target}"

        def add(self, n: int) -> str:
            self.total += int(n)
            return str(self.total)

        def get_reward(self) -> float:
            return 1.0 if self.total == self.target else 0.0

    adapter = CallableEnvironmentAdapter(_CounterEnv, name="counter")
    state = adapter.reset({"prompt": "Add to 10", "target": 10})
    r1 = adapter.step(state, '<tool_call>{"name": "add", "arguments": {"n": 4}}</tool_call>')
    assert r1.done is False
    assert "4" in r1.observation
    r2 = adapter.step(state, '<tool_call>{"name": "add", "arguments": {"n": 6}}</tool_call>')
    assert r2.done is False
    assert "10" in r2.observation
    r3 = adapter.step(state, "Done!")
    assert r3.done is True
    assert r3.reward == 1.0


def test_verifiers_upstream_v1_loader_config_and_void_trace_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify upstream verifiers v1 APIs: TasksetConfig loading, Task.setup(trace, runtime),
    and void Task.score(trace) mutating trace.rewards via record_reward(name, value, weight)."""
    import sys
    import types

    @dataclass(frozen=True)
    class _UpstreamTasksetConfig:
        id: str
        split: str = "train"

    class _UpstreamTask:
        def __init__(self, data: _FakeTaskData) -> None:
            self.data = data
            self.key = data.id

        async def setup(self, trace: Any, runtime: Any) -> None:  # requires 2 args like upstream
            return None

        async def score(self, trace: Any, runtime: Any = None, deployment: Any = None) -> None:
            # Upstream Task.score returns None and mutates trace via record_reward(name, value, weight).
            assert isinstance(trace.info, dict)
            assert isinstance(trace.assistant_messages, list)
            trace.record_metric("len", float(len(trace.last_reply)))
            trace.record_metrics({"has_answer": 1.0 if self.data.answer in trace.last_reply else 0.0})
            if self.data.answer in trace.last_reply:
                trace.record_reward("accuracy", 0.75, weight=0.8)
            else:
                trace.record_reward("accuracy", 0.0, weight=0.8)

    class _UpstreamTaskset:
        description = "Upstream verifiers v1 taskset"

        def __init__(self, config: _UpstreamTasksetConfig) -> None:
            self.config = config
            self._items = [_UpstreamTask(_FakeTaskData(prompt="6*7?", answer="42", id="up-0"))]

        def load(self):
            raise AssertionError("__iter__ should be preferred over raw load() on v1 Taskset")

        def __iter__(self):
            return iter(self._items)

    seen_configs: list[Any] = []

    vf_root = types.ModuleType("verifiers")
    vf_v1 = types.ModuleType("verifiers.v1")
    vf_v1_utils = types.ModuleType("verifiers.v1.utils")
    vf_v1_loaders = types.ModuleType("verifiers.v1.utils.loaders")

    def _taskset_config_type(taskset_id: str) -> type[_UpstreamTasksetConfig]:
        assert taskset_id == "math-demo"
        return _UpstreamTasksetConfig

    def _load_taskset(cfg: _UpstreamTasksetConfig) -> _UpstreamTaskset:
        assert isinstance(cfg, _UpstreamTasksetConfig)
        seen_configs.append(cfg)
        return _UpstreamTaskset(cfg)

    vf_v1_loaders.taskset_config_type = _taskset_config_type  # type: ignore[attr-defined]
    vf_v1_loaders.load_taskset = _load_taskset  # type: ignore[attr-defined]

    for mod_name, mod_obj in (
        ("verifiers", vf_root),
        ("verifiers.v1", vf_v1),
        ("verifiers.v1.utils", vf_v1_utils),
        ("verifiers.v1.utils.loaders", vf_v1_loaders),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    import actuator.adapters.trl.environments as env_mod

    monkeypatch.setattr(
        env_mod,
        "_module_exists",
        lambda name: name in ("verifiers", "verifiers.v1.utils.loaders"),
    )

    adapter = load_verifiers_environment("vf:math-demo")
    assert len(seen_configs) == 1 and seen_configs[0].id == "math-demo"
    tasks = adapter.tasks()
    assert len(tasks) == 1 and tasks[0].task_id == "up-0"

    # reset() skips runtime-requiring setup(trace, runtime) cleanly without TypeError.
    state = adapter.reset(tasks[0])
    assert state["failure"] is None
    # score() reads weighted reward 0.75 * 0.8 == 0.60 when Task.score returns None.
    assert adapter.score(state, "The answer is 42", tasks[0]) == pytest.approx(0.60)
    assert adapter.score(state, "Wrong answer 99", tasks[0]) == pytest.approx(0.0)

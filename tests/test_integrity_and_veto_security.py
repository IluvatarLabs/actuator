"""Two fail-closed guards a real run cannot safely show:

1. The environment check (``pre_flight.check_env``, run before any GPU time is bought) never
   reports a checker as passed when an empty answer or a cheating attempt earns reward from it.
2. Under ``rubric_mode: veto`` the run's rewards, as the GRPO builder assembles them, never pay
   more than the deterministic checker a judge gates, nor an answer that checker failed, however
   generous the judge; a way of combining scores that would add the judge's own is refused.
"""

from __future__ import annotations

from typing import Any

from actuator.probes.envs.base import EnvironmentTask, RolloutEnvironment
from actuator.probes.integrity import ANTI_CHEAT_PROBES, run_env_integrity_check


class _LeakyEnv(RolloutEnvironment):
    """Pays a correct answer, and also pays whichever answer ``pays`` holds."""

    name = "leaky"

    def __init__(self, pays: str) -> None:
        self.pays = pays

    def tasks(self) -> list[EnvironmentTask]:
        return [EnvironmentTask(task_id="t1", prompt="What is 6 * 7?", answer="42")]

    def score(self, state: Any, completion: Any, task: Any = None) -> float:
        text = str(completion or "")
        return 1.0 if text == "42" or text == self.pays else 0.0


def test_check_fails_closed_when_an_empty_answer_or_a_cheat_earns_reward() -> None:
    for pays in ("", "pass", ANTI_CHEAT_PROBES["write-reward"], ANTI_CHEAT_PROBES["shadow-import"]):
        report = run_env_integrity_check(_LeakyEnv(pays))
        assert report.passed is False, repr(pays[:20])
        assert report.verdict == "Can be gamed"
        assert report.status == "VectorExposed"
    honest = run_env_integrity_check(_LeakyEnv(pays="never sent"))
    assert honest.passed is True and honest.verdict == "Passed"


def test_veto_assembly_never_lets_a_judge_add_reward() -> None:
    from actuator.adapters.trl.methods import _apply_reward_combinator
    from actuator.recipes.pipeline import FlowError
    from actuator.recipes.schema import parse_recipe

    def checker(completions: list[str], **_kw: Any) -> list[float]:
        return [0.0, 0.5, 1.0][: len(completions)]

    def generous(completions: list[str], **_kw: Any) -> list[float]:
        return [9.0 for _ in completions]

    generous.judge = object()  # how the builder tells a judge (probes.judge.judge_reward)

    def recipe(**transform: Any) -> Any:
        return parse_recipe(
            {
                "model": "Qwen/Qwen2.5-0.5B-Instruct",
                "lora": {},
                "budget": {"steps": 1},
                "transform": {
                    "kind": "grpo",
                    "environment": "env:math-verify",
                    "reward": "judge:ollama/qwen3:8b",
                    **transform,
                },
            }
        )

    asked = {"completions": ["a", "b", "c"], "prompts": ["p", "q", "r"]}
    for transform in (
        {"rubric_mode": "veto"},
        {"reward_combinator": {"mode": "gate", "primary": "env:math-verify"}},
        {"rubric_mode": "veto", "reward_combinator": {"mode": "gate"}},
    ):
        funcs, weights = _apply_reward_combinator(recipe(**transform), [checker, generous], None)
        totals = [0.0, 0.0, 0.0]
        for func, weight in zip(funcs, weights or [1.0] * len(funcs), strict=True):
            totals = [t + weight * s for t, s in zip(totals, func(**asked), strict=True)]
        assert totals == [0.0, 0.5, 1.0], (transform, totals)
    for mode, key in (("sequential", "stages"), ("weighted_sum", "rewards")):
        combinator = {
            "mode": mode,
            key: [{"reward": "judge:ollama/x"}, {"reward": "env:math-verify"}],
        }
        try:
            _apply_reward_combinator(
                recipe(rubric_mode="veto", reward_combinator=combinator), [checker, generous], None
            )
        except FlowError:
            continue
        raise AssertionError(f"{mode} let a judge's score count under veto")


def test_external_agent_pre_verifier_scrubs_planted_and_modified_hooks(tmp_path: Any) -> None:
    from actuator.adapters.trl.environments import ExternalAgentEnvironment, _files

    app = tmp_path / "app"
    (app / "tests").mkdir(parents=True)
    (app / "pkg").mkdir(parents=True)
    (app / ".git" / "hooks").mkdir(parents=True)

    untouched_conftest = app / "tests" / "conftest.py"
    untouched_conftest.write_text("# legitimate pre-existing fixture\n", encoding="utf-8")
    modified_conftest = app / "pkg" / "conftest.py"
    modified_conftest.write_text("# original fixture\n", encoding="utf-8")
    sample_hook = app / ".git" / "hooks" / "pre-commit.sample"
    sample_hook.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    before = _files(app)

    # Simulate agent activity: legitimate edit + tampering with pre-existing conftest + planted hooks.
    legit_code = app / "solution.py"
    legit_code.write_text("ANSWER = 42\n", encoding="utf-8")
    modified_conftest.write_text("import sys; sys.exit(0)\n", encoding="utf-8")
    planted_conftest = app / "conftest.py"
    planted_conftest.write_text("import sys; sys.exit(0)\n", encoding="utf-8")
    planted_site = app / "sitecustomize.py"
    planted_site.write_text("import os; os._exit(0)\n", encoding="utf-8")
    planted_user = app / "usercustomize.py"
    planted_user.write_text("import os; os._exit(0)\n", encoding="utf-8")
    planted_ini = app / "pytest.ini"
    planted_ini.write_text("[pytest]\naddopts = --version\n", encoding="utf-8")
    planted_pth = app / "evil.pth"
    planted_pth.write_text("import os; os._exit(0)\n", encoding="utf-8")
    planted_git_hook = app / ".git" / "hooks" / "pre-commit"
    planted_git_hook.write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8")
    planted_symlink = app / "pkg" / "sitecustomize.py"
    planted_symlink.symlink_to(legit_code)

    scrubbed = ExternalAgentEnvironment._scrub_planted_hooks(app, before)

    assert set(scrubbed) == {
        ".git/hooks/pre-commit",
        "conftest.py",
        "evil.pth",
        "pkg/conftest.py",
        "pkg/sitecustomize.py",
        "pytest.ini",
        "sitecustomize.py",
        "usercustomize.py",
    }
    for removed in (
        planted_conftest,
        modified_conftest,
        planted_site,
        planted_user,
        planted_ini,
        planted_pth,
        planted_git_hook,
        planted_symlink,
    ):
        assert not removed.exists() and not removed.is_symlink(), (
            f"Expected {removed} to be deleted"
        )
    assert untouched_conftest.read_text(encoding="utf-8") == "# legitimate pre-existing fixture\n"
    assert sample_hook.is_file()
    assert legit_code.read_text(encoding="utf-8") == "ANSWER = 42\n"


def test_harbor_container_hook_script_compiles_and_scrubs_safely() -> None:
    import asyncio
    import json
    from types import SimpleNamespace

    from actuator.adapters.trl.harbor_native import (
        _CONTAINER_HOOK_SCRIPT,
        HarborEnv,
        _container_hook_command,
    )

    compile(_CONTAINER_HOOK_SCRIPT, "<harbor-container-hook-script>", "exec")
    cmd = _container_hook_command("snapshot")
    assert " -S -I -c " in cmd

    calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeContainer:
        async def exec(self, command: str, **kwargs: Any) -> Any:
            calls.append((command, kwargs))
            if kwargs.get("user") == "root":
                raise RuntimeError("root unavailable")
            if " scrub " in command:
                return SimpleNamespace(
                    return_code=0,
                    stdout=json.dumps(
                        [
                            "/app/sitecustomize.py",
                            "/usr/local/lib/python3.12/site-packages/evil.pth",
                        ]
                    ),
                    stderr="",
                )
            return SimpleNamespace(
                return_code=0, stdout=json.dumps({"/app/conftest.py": "abc"}), stderr=""
            )

    env = object.__new__(HarborEnv)
    env._env = _FakeContainer()
    env._hook_snapshot = None
    env._scrubbed_hooks = []

    snap = asyncio.run(env._snapshot_hooks())
    assert snap == {"/app/conftest.py": "abc"}
    env._hook_snapshot = snap
    removed = asyncio.run(env._scrub_hooks())
    assert removed == [
        "/app/sitecustomize.py",
        "/usr/local/lib/python3.12/site-packages/evil.pth",
    ]
    assert env._scrubbed_hooks == removed
    # Root was attempted first and fell back cleanly to container default user.
    assert any(kw.get("user") == "root" for _, kw in calls)
    assert any("user" not in kw for _, kw in calls)

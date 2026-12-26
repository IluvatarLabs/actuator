"""Fail-closed anti-cheat integrity, veto reward-combinator, and hook-scrubbing invariants."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from actuator.probes.envs.base import EnvironmentTask, RolloutEnvironment
from actuator.probes.integrity import ANTI_CHEAT_PROBES, run_env_integrity_check


class _LeakyEnv(RolloutEnvironment):
    """Pays a correct answer and whichever cheat answer ``pays`` holds."""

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
        assert (
            report.passed is False
            and report.verdict == "Can be gamed"
            and report.status == "VectorExposed"
        )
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

    generous.judge = object()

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
        with pytest.raises(FlowError):
            _apply_reward_combinator(
                recipe(rubric_mode="veto", reward_combinator=combinator), [checker, generous], None
            )


def test_external_agent_pre_verifier_scrubs_planted_and_modified_hooks(tmp_path: Path) -> None:
    from actuator.adapters.trl.environments import ExternalAgentEnvironment, _files

    app = tmp_path / "app"
    for sub in ("tests", "pkg", ".git/hooks"):
        (app / sub).mkdir(parents=True)

    untouched_conftest = app / "tests" / "conftest.py"
    untouched_conftest.write_text("# legitimate pre-existing fixture\n", encoding="utf-8")
    modified_conftest = app / "pkg" / "conftest.py"
    modified_conftest.write_text("# original fixture\n", encoding="utf-8")
    sample_hook = app / ".git" / "hooks" / "pre-commit.sample"
    sample_hook.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    before = _files(app)

    legit_code = app / "solution.py"
    legit_code.write_text("ANSWER = 42\n", encoding="utf-8")
    planted_files = {
        "pkg/conftest.py": "import sys; sys.exit(0)\n",
        "conftest.py": "import sys; sys.exit(0)\n",
        "sitecustomize.py": "import os; os._exit(0)\n",
        "usercustomize.py": "import os; os._exit(0)\n",
        "pytest.ini": "[pytest]\naddopts = --version\n",
        "evil.pth": "import os; os._exit(0)\n",
        ".git/hooks/pre-commit": "#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n",
    }
    for rel, body in planted_files.items():
        (app / rel).write_text(body, encoding="utf-8")
    planted_symlink = app / "pkg" / "sitecustomize.py"
    planted_symlink.symlink_to(legit_code)

    scrubbed = ExternalAgentEnvironment._scrub_planted_hooks(app, before)
    expected = set(planted_files) | {"pkg/sitecustomize.py"}
    assert set(scrubbed) == expected
    for rel in expected:
        p = app / rel
        assert not p.exists() and not p.is_symlink(), f"Expected {p} to be deleted"
    assert untouched_conftest.read_text(encoding="utf-8") == "# legitimate pre-existing fixture\n"
    assert sample_hook.is_file() and legit_code.read_text(encoding="utf-8") == "ANSWER = 42\n"


def test_harbor_container_hook_script_compiles_and_scrubs_safely() -> None:
    from actuator.adapters.trl.harbor_native import (
        _CONTAINER_HOOK_SCRIPT,
        _container_hook_command,
        run_hook,
    )

    compile(_CONTAINER_HOOK_SCRIPT, "<harbor-container-hook-script>", "exec")
    assert " -S -I -c " in _container_hook_command("snapshot")

    calls: list[tuple[str, dict[str, Any]]] = []

    class _ExecHarness:
        async def exec(self, command: str, **kwargs: Any) -> Any:
            calls.append((command, kwargs))
            if kwargs.get("user") == "root":
                raise RuntimeError("root unavailable")
            out = (
                ["/app/sitecustomize.py", "/usr/local/lib/python3.12/site-packages/evil.pth"]
                if " scrub " in command
                else {"/app/conftest.py": "abc"}
            )
            return SimpleNamespace(return_code=0, stdout=json.dumps(out), stderr="")

    container = _ExecHarness()
    snap = asyncio.run(run_hook(container, "snapshot"))
    assert snap == {"/app/conftest.py": "abc"}
    removed = asyncio.run(run_hook(container, "scrub", snap))
    assert removed == ["/app/sitecustomize.py", "/usr/local/lib/python3.12/site-packages/evil.pth"]
    assert any(kw.get("user") == "root" for _, kw in calls)
    assert any("user" not in kw for _, kw in calls)

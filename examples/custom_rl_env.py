#!/usr/bin/env python3
"""Author a custom RL environment and TRL-compatible reward function for GRPO.

Subclasses :class:`actuator.probes.envs.RolloutEnvironment` so the same
environment drives both 1-GPU colocated GRPO and multi-GPU decoupled async RL,
and also exposes :func:`json_answer_reward` for direct CLI use:

    actuator train my-prompts.jsonl \\
      --reward examples/custom_rl_env.py:json_answer_reward

(prompt-only rows and a reward make the run GRPO; there is no ``--goal grpo``).

Run directly to verify the custom environment and list Actuator's built-in
starter environments (zero torch / zero GPU needed):

    python examples/custom_rl_env.py
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from actuator.probes.envs import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    list_environments,
    load_environment,
    register_environment,
    strip_think_block,
)


class ExactJsonMathEnvironment(RolloutEnvironment):
    """Single-turn verifiable environment requiring ``{"answer": <number>}`` JSON."""

    name = "exact-json-math"
    description = "Verify exact numeric answers wrapped in a strict JSON object."
    multi_turn = False
    max_turns = 1

    def tasks(self) -> list[EnvironmentTask]:
        system = 'Respond with a single JSON object of the form {"answer": <number>}.'
        return [
            EnvironmentTask(
                task_id="arith-1",
                system_prompt=system,
                prompt="Compute 17 * 24.",
                answer=408,
            ),
            EnvironmentTask(
                task_id="arith-2",
                system_prompt=system,
                prompt="Compute (125 - 37) / 4.",
                answer=22,
            ),
            EnvironmentTask(
                task_id="arith-3",
                system_prompt=system,
                prompt="A box holds 12 items. How many items are in 9 boxes?",
                answer=108,
            ),
        ]

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        raw = completion_text(completion)
        cleaned = strip_think_block(raw)
        if cleaned is None:
            # Truncated <think> block with no closing </think> tag.
            return 0.0
        try:
            payload = json.loads(cleaned)
        except ValueError:
            return 0.0
        if not isinstance(payload, dict) or "answer" not in payload:
            return 0.0

        expected = (
            task.answer
            if isinstance(task, EnvironmentTask)
            else task.get("answer")
            if isinstance(task, Mapping)
            else None
        )
        if expected is None:
            return 0.0
        try:
            return 1.0 if abs(float(payload["answer"]) - float(expected)) < 1e-6 else 0.0
        except (TypeError, ValueError):
            return 0.0


def json_answer_reward(completions: list[Any], **kwargs: Any) -> list[float]:
    """Standalone GRPO reward callable usable as ``examples/custom_rl_env.py:json_answer_reward``."""
    return ExactJsonMathEnvironment().reward_func()(completions, **kwargs)


def main() -> int:
    register_environment("exact-json-math", ExactJsonMathEnvironment)
    env = load_environment("env:exact-json-math")

    tasks = env.tasks()
    sample_completions = [
        '{"answer": 408}',
        '<think>125 - 37 = 88; 88 / 4 = 22.</think>\n{"answer": 22}',
        "<think>unfinished reasoning without closing tag",
    ]
    rewards = json_answer_reward(
        sample_completions,
        answer=[task.answer for task in tasks],
    )

    print(f"Custom environment: env:{env.name} ({len(tasks)} tasks)")
    for task, completion, reward in zip(tasks, sample_completions, rewards, strict=True):
        print(f"  {task.task_id}: reward={reward:.1f}  completion={completion!r}")

    print("\nRegistered environments (built-in + custom):")
    for meta in list_environments():
        print(f"  {meta['spec']:<24s} tasks={meta['num_tasks']:<3d}  {meta['description']}")

    assert rewards == [1.0, 1.0, 0.0], f"unexpected rewards: {rewards}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Unified protocol and base types for zero-config RL environments.

Every Actuator RL environment — built-in starter environments, ``verifiers`` adapters,
Harbor container task sets, and custom user environments — implements
:class:`RolloutEnvironment`. That lets both single-GPU colocated GRPO and the decoupled
asynchronous rollout orchestrator drive single-turn and multi-turn episodes identically.

Stdlib-only so ``actuator.probes`` stays importable with zero ML dependencies.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

__all__ = [
    "REFERENCE_COLUMNS",
    "ROW_META_JSON_COL",
    "EnvironmentTask",
    "RolloutEnvironment",
    "StepResult",
    "ToolCall",
    "ToolResult",
    "completion_text",
    "given_reference",
    "strip_think_block",
    "task_row",
]

ROW_META_JSON_COL = "_actuator_row_json"

REFERENCE_COLUMNS: tuple[str, ...] = (
    "oracle",
    "oracle_solution",
    "reference_solution",
    "solution",
    "reference",
)
"""The columns a task may carry a complete correct answer in, read in this order
(:func:`given_reference`)."""
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


@dataclass(frozen=True)
class EnvironmentTask:
    """One task instance served by a :class:`RolloutEnvironment`."""

    prompt: str | list[dict[str, Any]]
    answer: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    task_id: str = ""
    system_prompt: str | None = None

    def to_messages(self) -> list[dict[str, Any]]:
        """Render the task's initial conversation messages."""
        messages: list[dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        if isinstance(self.prompt, str):
            messages.append({"role": "user", "content": self.prompt})
        else:
            for msg in self.prompt:
                messages.append(dict(msg))
        return messages

    def to_row(self) -> dict[str, Any]:
        """Convert to a dataset row dictionary suitable for GRPO trainers."""
        row: dict[str, Any] = {
            "prompt": self.to_messages(),
            "task_id": self.task_id,
        }
        if self.answer is not None:
            row["answer"] = self.answer
        for key, value in self.metadata.items():
            if key not in row:
                row[key] = value
        return row


@dataclass
class ToolCall:
    """One structured tool invocation parsed from an assistant turn."""

    name: str
    arguments: dict[str, Any]
    call_id: str = ""


@dataclass
class ToolResult:
    """Result returned by executing one :class:`ToolCall`."""

    call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass
class StepResult:
    """Outcome of advancing an environment by one assistant turn."""

    observation: str = ""
    reward: float = 0.0
    done: bool = True
    tool_results: list[ToolResult] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)


def completion_text(completion: Any) -> str:
    """Extract the assistant's text content from a string or TRL message list."""
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Sequence) and completion:
        # Prefer the last assistant message when given a multi-turn trajectory.
        for item in reversed(completion):
            if isinstance(item, Mapping) and item.get("role") == "assistant":
                content = item.get("content", "")
                if isinstance(content, str):
                    return content
        last = completion[-1]
        if isinstance(last, Mapping):
            content = last.get("content", "")
            return content if isinstance(content, str) else str(content)
    return str(completion)


def strip_think_block(text: str) -> str | None:
    """Strip ``<think>...</think>`` reasoning blocks.

    Returns ``None`` if a ``<think>`` tag was opened without a matching ``</think>``
    closing tag (truncated reasoning — treated as unscorable/zero rather than leaking
    partial thoughts as a final answer).
    """
    if not text:
        return ""
    if _THINK_OPEN in text and _THINK_CLOSE not in text:
        return None
    if _THINK_CLOSE in text:
        return text.rsplit(_THINK_CLOSE, 1)[-1].strip()
    return text.strip()


def task_row(task: EnvironmentTask | Mapping[str, Any]) -> dict[str, Any]:
    """``task`` as the dataset row training scores it by: an :class:`EnvironmentTask` as
    :meth:`EnvironmentTask.to_row` writes it (its metadata as columns, its system prompt as the
    first message), a row as a copy of itself."""
    if isinstance(task, EnvironmentTask):
        return task.to_row()
    return dict(task)


def given_reference(row: Mapping[str, Any]) -> str | None:
    """The complete correct answer a row carries in one of :data:`REFERENCE_COLUMNS` (at the top
    level, or under ``metadata``); ``None`` when it carries none."""
    sources: list[Mapping[str, Any]] = [row]
    if isinstance(row.get("metadata"), Mapping):
        sources.append(row["metadata"])
    for source in sources:
        for key in REFERENCE_COLUMNS:
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return None


def _system_text(row: Mapping[str, Any]) -> str:
    """A row's system prompt: its ``system_prompt`` column, else the system turns of its
    ``prompt`` (or ``messages``); empty when it has none."""
    raw = row.get("system_prompt")
    if isinstance(raw, str) and raw.strip():
        return raw
    turns = row.get("prompt") if "prompt" in row else row.get("messages")
    if not isinstance(turns, list):
        return ""
    return "\n".join(
        str(turn.get("content"))
        for turn in turns
        if isinstance(turn, Mapping)
        and turn.get("role") == "system"
        and isinstance(turn.get("content"), str)
    )


def extract_fenced_block(text: str, languages: Sequence[str] = ()) -> str | None:
    """Return the content of the last fenced code block matching ``languages`` (or any)."""
    pattern = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
    matches = list(pattern.finditer(text))
    if not matches:
        return None
    wanted = {lang.lower() for lang in languages}
    if wanted:
        for match in reversed(matches):
            if match.group(1).strip().lower() in wanted:
                return match.group(2).strip()
    return matches[-1].group(2).strip()


class RolloutEnvironment(ABC):
    """Unified interface for single-turn and multi-turn RL environments."""

    name: str = ""
    title: str = ""
    """The environment's name in plain words, as a screen shows it; ``name`` where empty."""
    description: str = ""
    multi_turn: bool = False
    max_turns: int = 1
    tools_schema: ClassVar[list[dict[str, Any]]] = []

    @abstractmethod
    def tasks(self) -> list[EnvironmentTask]:
        """Return the environment's starter/loaded tasks."""

    def dataset_rows(self) -> list[dict[str, Any]]:
        """Return dataset rows ready for ``GRPOTrainer`` or ``AsyncRolloutOrchestrator``."""
        return [task.to_row() for task in self.tasks()]

    def reset(self, task: EnvironmentTask | Mapping[str, Any]) -> Any:
        """Initialize per-episode mutable state for ``task``."""
        if isinstance(task, EnvironmentTask):
            return {"task": task, "turns": 0, "history": []}
        return {"task": task, "turns": 0, "history": []}

    def step(
        self,
        state: Any,
        response: str,
        tool_calls: Sequence[ToolCall] | None = None,
    ) -> StepResult:
        """Advance one turn. Single-turn environments finish immediately and score."""
        task = state["task"] if isinstance(state, Mapping) else state
        reward = self.score(state, response, task)
        return StepResult(observation="", reward=reward, done=True)

    @abstractmethod
    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        """Return a scalar reward in ``[0.0, 1.0]`` (or ``math.nan`` if unscorable)."""

    def close_episode(self, state: Any) -> None:
        """Optional cleanup hook invoked when an episode ends or is cancelled."""

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> str | list[str] | None:
        """A correct answer to ``task`` in this environment's own format, which it must score
        at full marks: one completion, or, for an episode of several turns, the assistant's
        turns in order, played through :meth:`reset` and :meth:`step` until the episode ends.
        ``None`` when the task carries no correct answer to give.

        This default gives the complete answer the task carries in one of
        :data:`REFERENCE_COLUMNS`, else its ``answer`` when that is text and the task has no
        ``tests`` (in ``\\boxed{}`` when the system prompt asks for it). An environment whose
        ``answer`` is not an answer (a schema, a list of constraints, tests) or that needs a
        particular form overrides this."""
        row = task_row(task)
        given = given_reference(row)
        if given is not None:
            return given
        answer = row.get("answer")
        if "tests" in row or not isinstance(answer, str) or not answer.strip():
            return None
        if "\\boxed{" in _system_text(row) and "\\boxed{" not in answer:
            return f"\\boxed{{{answer}}}"
        return answer

    def reward_func(self) -> Callable[..., list[float]]:
        """Return a TRL-compatible reward callable scoring a batch of completions."""
        env = self

        def reward(
            completions: list[Any],
            prompts: list[Any] | None = None,
            **columns: Any,
        ) -> list[float]:
            count = len(completions)
            meta_col = columns.get(ROW_META_JSON_COL)
            scores: list[float] = []
            for idx in range(count):
                row: dict[str, Any] = {}
                if (
                    isinstance(meta_col, Sequence)
                    and not isinstance(meta_col, (str, bytes))
                    and idx < len(meta_col)
                ):
                    raw_meta = meta_col[idx]
                    if isinstance(raw_meta, str) and raw_meta:
                        try:
                            parsed = json.loads(raw_meta)
                        except (TypeError, ValueError):
                            parsed = None
                        if isinstance(parsed, Mapping):
                            row.update(parsed)
                if prompts is not None and idx < len(prompts) and prompts[idx] is not None:
                    row["prompt"] = prompts[idx]
                for key, values in columns.items():
                    if key == ROW_META_JSON_COL:
                        continue
                    if (
                        isinstance(values, Sequence)
                        and not isinstance(values, (str, bytes))
                        and idx < len(values)
                    ):
                        val = values[idx]
                        if val is not None and key not in row:
                            row[key] = val
                state = env.reset(row)
                try:
                    scores.append(float(env.score(state, completions[idx], row)))
                finally:
                    env.close_episode(state)
            return scores

        reward.__name__ = f"env_{self.name.replace('-', '_')}"
        return reward

    def trl_environment_factory(self) -> Callable[[], Any] | None:
        """Optional TRL ``GRPOTrainer(environment_factory=...)`` class/factory for tools."""
        return None

"""Unified protocol and base types for zero-config RL environments (pure stdlib)."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from actuator.text.thinking import split_thinking

__all__ = [
    "REFERENCE_COLUMNS",
    "ROW_META_JSON_COL",
    "EnvironmentTask",
    "RolloutEnvironment",
    "StepResult",
    "ToolCall",
    "ToolResult",
    "completion_text",
    "extract_fenced_block",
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


@dataclass(frozen=True)
class EnvironmentTask:
    """One task instance served by a :class:`RolloutEnvironment`."""

    prompt: str | list[dict[str, Any]]
    answer: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    task_id: str = ""
    system_prompt: str | None = None

    def to_messages(self) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = (
            [{"role": "system", "content": self.system_prompt}] if self.system_prompt else []
        )
        if isinstance(self.prompt, str):
            messages.append({"role": "user", "content": self.prompt})
        else:
            messages.extend(dict(msg) for msg in self.prompt)
        return messages

    def to_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {"prompt": self.to_messages(), "task_id": self.task_id}
        if self.answer is not None:
            row["answer"] = self.answer
        for key, value in self.metadata.items():
            row.setdefault(key, value)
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
        for item in reversed(completion):
            if (
                isinstance(item, Mapping)
                and item.get("role") == "assistant"
                and isinstance(item.get("content"), str)
            ):
                return item["content"]
        last = completion[-1]
        if isinstance(last, Mapping):
            content = last.get("content", "")
            return content if isinstance(content, str) else str(content)
    return str(completion)


def strip_think_block(text: str) -> str | None:
    """Strip reasoning blocks via :func:`actuator.text.thinking.split_thinking`; ``None`` if unclosed."""
    if not text:
        return ""
    _, answer, unclosed = split_thinking(text)
    return None if unclosed else answer


def task_row(task: EnvironmentTask | Mapping[str, Any]) -> dict[str, Any]:
    """Return ``task`` normalized as a dataset row dict."""
    return task.to_row() if isinstance(task, EnvironmentTask) else dict(task)


def given_reference(row: Mapping[str, Any]) -> str | None:
    """Return the first non-empty reference string in :data:`REFERENCE_COLUMNS`, or ``None``."""
    sources: list[Mapping[str, Any]] = [row] + (
        [row["metadata"]] if isinstance(row.get("metadata"), Mapping) else []
    )
    for source in sources:
        for key in REFERENCE_COLUMNS:
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return None


def _system_text(row: Mapping[str, Any]) -> str:
    raw = row.get("system_prompt")
    if isinstance(raw, str) and raw.strip():
        return raw
    turns = row.get("prompt") if "prompt" in row else row.get("messages")
    if not isinstance(turns, list):
        return ""
    return "\n".join(
        str(t.get("content"))
        for t in turns
        if isinstance(t, Mapping)
        and t.get("role") == "system"
        and isinstance(t.get("content"), str)
    )


def extract_fenced_block(text: str, languages: Sequence[str] = ()) -> str | None:
    """Return the content of the last fenced code block matching ``languages`` (or any)."""
    matches = list(re.finditer(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", text, re.DOTALL))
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
    description: str = ""
    multi_turn: bool = False
    max_turns: int = 1
    tools_schema: ClassVar[list[dict[str, Any]]] = []

    @abstractmethod
    def tasks(self) -> list[EnvironmentTask]:
        """Return the environment's starter/loaded tasks."""

    def dataset_rows(self) -> list[dict[str, Any]]:
        return [task.to_row() for task in self.tasks()]

    def reset(self, task: EnvironmentTask | Mapping[str, Any]) -> Any:
        return {"task": task, "turns": 0, "history": []}

    def step(
        self, state: Any, response: str, tool_calls: Sequence[ToolCall] | None = None
    ) -> StepResult:
        task = state["task"] if isinstance(state, Mapping) else state
        return StepResult(observation="", reward=self.score(state, response, task), done=True)

    @abstractmethod
    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        """Return a scalar reward in ``[0.0, 1.0]`` (or ``math.nan`` if unscorable)."""

    def close_episode(self, state: Any) -> None:
        """Optional cleanup hook invoked when an episode ends or is cancelled."""

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> str | list[str] | None:
        """Return a correct reference answer for ``task`` in this environment's format, or ``None``."""
        row = task_row(task)
        given = given_reference(row)
        if given is not None:
            return given
        answer = row.get("answer")
        if "tests" in row or not isinstance(answer, str) or not answer.strip():
            return None
        return (
            f"\\boxed{{{answer}}}"
            if ("\\boxed{" in _system_text(row) and "\\boxed{" not in answer)
            else answer
        )

    def reward_func(self) -> Callable[..., list[float]]:
        """Return a TRL-compatible reward callable scoring a batch of completions."""
        env = self

        def reward(
            completions: list[Any], prompts: list[Any] | None = None, **columns: Any
        ) -> list[float]:
            meta_col = columns.get(ROW_META_JSON_COL)
            scores: list[float] = []
            for idx in range(len(completions)):
                row: dict[str, Any] = {}
                if (
                    isinstance(meta_col, Sequence)
                    and not isinstance(meta_col, (str, bytes))
                    and idx < len(meta_col)
                    and isinstance(meta_col[idx], str)
                    and meta_col[idx]
                ):
                    try:
                        parsed = json.loads(meta_col[idx])
                        if isinstance(parsed, Mapping):
                            row.update(parsed)
                    except (TypeError, ValueError):
                        pass
                if prompts is not None and idx < len(prompts) and prompts[idx] is not None:
                    row["prompt"] = prompts[idx]
                for key, values in columns.items():
                    if (
                        key != ROW_META_JSON_COL
                        and isinstance(values, Sequence)
                        and not isinstance(values, (str, bytes))
                        and idx < len(values)
                        and values[idx] is not None
                    ):
                        row.setdefault(key, values[idx])
                state = env.reset(row)
                try:
                    scores.append(float(env.score(state, completions[idx], row)))
                finally:
                    env.close_episode(state)
            return scores

        reward.__name__ = f"env_{self.name.replace('-', '_')}"
        return reward

    def trl_environment_factory(self) -> Callable[[], Any] | None:
        return None

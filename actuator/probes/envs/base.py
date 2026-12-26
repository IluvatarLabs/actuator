"""Unified protocol and base types for zero-config RL environments (pure stdlib)."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from actuator.errors import ActuatorRefusal, install_command
from actuator.probes.packs._loader import load_env_pack
from actuator.text.thinking import split_thinking

ROW_META_JSON_COL = "_actuator_row_json"
REFERENCE_COLUMNS = ("oracle", "oracle_solution", "reference_solution", "solution", "reference")


def _as_messages(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, str):
        return [{"role": "user", "content": raw}]
    return [dict(m) for m in raw]


@dataclass(frozen=True)
class EnvironmentTask:
    prompt: str | list[dict[str, Any]]
    answer: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    task_id: str = ""
    system_prompt: str | None = None

    def to_messages(self) -> list[dict[str, Any]]:
        prefix = [{"role": "system", "content": self.system_prompt}] if self.system_prompt else []
        return prefix + _as_messages(self.prompt)

    def to_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {"prompt": self.to_messages(), "task_id": self.task_id}
        if self.answer is not None:
            row["answer"] = self.answer
        for k, v in self.metadata.items():
            row.setdefault(k, v)
        return row


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    call_id: str = ""


@dataclass
class ToolResult:
    call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass
class StepResult:
    observation: str = ""
    reward: float = 0.0
    done: bool = True
    tool_results: list[ToolResult] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)


def require_science_addon(env_name: str, package: str, purpose: str) -> ActuatorRefusal:
    command = install_command("science")
    return ActuatorRefusal(
        f"env:{env_name} requires {package} for {purpose}, which is not installed here: "
        f"install Science Verifiers from the app, or run {command}.",
        code="addon_missing",
        facts={"addon": "science", "missing": package},
        remedies=({"addon": "science"}, {"command": command}),
    )


def completion_text(completion: Any) -> str:
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Sequence) and completion:
        for item in reversed(completion):
            if isinstance(item, Mapping) and item.get("role") == "assistant":
                content = item.get("content")
                if isinstance(content, str):
                    return content
        last = completion[-1]
        if isinstance(last, Mapping):
            content = last.get("content", "")
            return content if isinstance(content, str) else str(content)
    return str(completion)


def strip_think_block(text: str) -> str | None:
    if not text:
        return ""
    _, answer, unclosed = split_thinking(text)
    return None if unclosed else answer


def task_of(state: Any, task: EnvironmentTask | Mapping[str, Any] | None) -> Any:
    return task if task is not None else (state.get("task") if isinstance(state, Mapping) else None)


def task_row(task: EnvironmentTask | Mapping[str, Any]) -> dict[str, Any]:
    return task.to_row() if isinstance(task, EnvironmentTask) else dict(task)


def decode_json_spec(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError, RecursionError):
        return None


def task_fields(target: Any, *, answer_fallback: str | None = None) -> dict[str, Any]:
    if isinstance(target, EnvironmentTask):
        out = {**target.metadata, "prompt": target.prompt}
        if target.task_id:
            out.setdefault("task_id", target.task_id)
        if target.answer is not None:
            out["answer"] = target.answer
        return out
    if not isinstance(target, Mapping):
        return {}
    nested = target.get("metadata")
    out = {**(dict(nested) if isinstance(nested, Mapping) else {}), **dict(target)}
    raw_meta = target.get(ROW_META_JSON_COL)
    meta = decode_json_spec(raw_meta) if raw_meta else None
    if isinstance(meta, Mapping):
        out.update(meta)
    if answer_fallback and out.get("answer") is None and out.get(answer_fallback) is not None:
        out["answer"] = out[answer_fallback]
    return out


def extract_row_spec(target: Any, key: str) -> tuple[Any, str | None]:
    fields = task_fields(target)
    return next(
        ((fields[k], k) for k in (key, "answer") if fields.get(k) is not None), (None, None)
    )


def validate_json_spec_rows(
    env_name: str,
    rows: Iterable[Any],
    *,
    key: str,
    missing_hint: str,
    validator: Callable[[Any], str | None],
    invalid_fmt: str,
) -> str | None:
    label = f"env:{env_name}"
    for number, row in enumerate(rows, start=1):
        if not isinstance(row, (EnvironmentTask, Mapping)):
            return f"{label} row {number} must be a mapping, got {type(row).__name__}"
        spec, field_name = extract_row_spec(row, key)
        if spec is None:
            return f"{label} scores each row against {missing_hint}, and row {number} has none"
        if isinstance(spec, str):
            try:
                spec = json.loads(spec)
            except (ValueError, RecursionError) as exc:
                return f"{label} row {number} has invalid JSON in {field_name!r}: {exc}"
        problem = validator(spec)
        if problem is not None:
            return invalid_fmt.format(label=label, number=number, problem=problem)
    return None


def given_reference(row: Mapping[str, Any]) -> str | None:
    nested = row.get("metadata")
    for src in (row, nested) if isinstance(nested, Mapping) else (row,):
        for key in REFERENCE_COLUMNS:
            val = src.get(key)
            if isinstance(val, str) and val.strip():
                return val
    return None


def extract_fenced_block(text: str, languages: Sequence[str] = ()) -> str | None:
    matches = list(re.finditer(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", text, re.DOTALL))
    if not matches:
        return None
    wanted = {lang.lower() for lang in languages}
    if wanted:
        for m in reversed(matches):
            if m.group(1).strip().lower() in wanted:
                return m.group(2).strip()
    return matches[-1].group(2).strip()


class RolloutEnvironment(ABC):
    name: str = ""
    title: str = ""
    description: str = ""
    multi_turn: bool = False
    max_turns: int = 1
    tools_schema: ClassVar[list[dict[str, Any]]] = []

    def _system_prompt(self) -> Any:
        return load_env_pack("system_prompts").get(self.name)

    def _task(self, prompt: Any, answer: Any, task_id: Any, **metadata: Any) -> EnvironmentTask:
        return EnvironmentTask(prompt, answer, metadata, str(task_id), self._system_prompt())

    @abstractmethod
    def tasks(self) -> list[EnvironmentTask]:
        pass

    def dataset_rows(self) -> list[dict[str, Any]]:
        return [t.to_row() for t in self.tasks()]

    def reset(self, task: EnvironmentTask | Mapping[str, Any]) -> Any:
        return {"task": task, "turns": 0, "history": []}

    def step(
        self, state: Any, response: str, tool_calls: Sequence[ToolCall] | None = None
    ) -> StepResult:
        task = state["task"] if isinstance(state, Mapping) else state
        return StepResult(reward=self.score(state, response, task), done=True)

    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        return self.grade_answer(completion_text(completion), task_of(state, task))

    def grade_answer(self, text: str, target: Any) -> float:
        raise NotImplementedError

    def close_episode(self, state: Any) -> None:
        pass

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> str | list[str] | None:
        row = task_row(task)
        given = given_reference(row)
        if given is not None:
            return given
        ans = row.get("answer")
        if "tests" in row or not isinstance(ans, str) or not ans.strip():
            return None
        sys_txt = row.get("system_prompt")
        if not isinstance(sys_txt, str) or not sys_txt.strip():
            turns = row.get("prompt") if "prompt" in row else row.get("messages")
            sys_txt = "\n".join(
                str(t["content"])
                for t in (turns if isinstance(turns, list) else ())
                if isinstance(t, Mapping)
                and t.get("role") == "system"
                and isinstance(t.get("content"), str)
            )
        return f"\\boxed{{{ans}}}" if "\\boxed{" in sys_txt and "\\boxed{" not in ans else ans

    def reward_func(self) -> Callable[..., list[float]]:
        def reward(
            completions: list[Any], prompts: list[Any] | None = None, **columns: Any
        ) -> list[float]:
            meta_col = columns.get(ROW_META_JSON_COL)
            has_meta = isinstance(meta_col, Sequence) and not isinstance(meta_col, (str, bytes))
            seq_cols = {
                k: v
                for k, v in columns.items()
                if k != ROW_META_JSON_COL
                and isinstance(v, Sequence)
                and not isinstance(v, (str, bytes))
            }
            scores: list[float] = []
            for idx, completion in enumerate(completions):
                parsed = (
                    decode_json_spec(meta_col[idx])
                    if has_meta and idx < len(meta_col) and meta_col[idx]
                    else None
                )
                row: dict[str, Any] = dict(parsed) if isinstance(parsed, Mapping) else {}
                if prompts is not None and idx < len(prompts) and prompts[idx] is not None:
                    row["prompt"] = prompts[idx]
                for key, vals in seq_cols.items():
                    if idx < len(vals) and vals[idx] is not None:
                        row.setdefault(key, vals[idx])
                state = self.reset(row)
                try:
                    scores.append(float(self.score(state, completion, row)))
                finally:
                    self.close_episode(state)
            return scores

        reward.__name__ = f"env_{self.name.replace('-', '_')}"
        return reward

    def trl_environment_factory(self) -> Callable[[], Any] | None:
        return None


def play_task(
    env: RolloutEnvironment,
    task: EnvironmentTask,
    reply: Callable[[list[dict[str, Any]]], str | None],
) -> tuple[float, int]:
    state = env.reset(task)
    results = 0
    text = ""
    try:
        opening = state.get("initial_messages") if isinstance(state, Mapping) else None
        messages = _as_messages(opening or task.to_messages())
        for _ in range(max(1, env.max_turns) if env.multi_turn else 1):
            said = reply(messages)
            if said is None:
                break
            text = said
            step = env.step(state, text)
            results += len(step.tool_results)
            if step.done:
                return float(step.reward), results
            messages.append({"role": "assistant", "content": text})
            info = step.info or {}
            if info.get("context_reset"):
                messages = _as_messages(info["context_reset"])
            elif step.observation:
                role = str(info.get("observation_role") or "user")
                messages.append({"role": role, "content": step.observation})
        return float(env.score(state, text, task)), results
    finally:
        env.close_episode(state)

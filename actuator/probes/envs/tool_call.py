"""Built-in ``tool-call`` multi-turn RL environment (calculator, search, per-episode KV store)."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from actuator.probes.envs._core_envs import (
    FUNCTIONS,
    OPERATORS,
    answers_math,
    evaluate,
    gold_answer,
    math_equivalent,
)
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    StepResult,
    ToolCall,
    ToolResult,
    completion_text,
    strip_think_block,
    task_fields,
    task_of,
    task_row,
)
from actuator.probes.packs._loader import load_env_pack

_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_CALC_OPS = {**OPERATORS, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
_CALC_FNS = {
    **FUNCTIONS,
    "log": math.log,
    "log10": math.log10,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
    "min": min,
    "max": max,
}


def safe_calculate(expression: str) -> str:
    expr = (expression or "").strip().replace("^", "**")
    if not expr or len(expr) > 200:
        return "Error: invalid expression"
    try:
        val = evaluate(ast.parse(expr, mode="eval"), operators=_CALC_OPS, functions=_CALC_FNS)
    except (SyntaxError, ValueError, TypeError, ArithmeticError, MemoryError, RecursionError) as e:
        return f"Error: {e}"
    if not math.isfinite(val):
        return "Error: non-finite result"
    return str(int(val)) if val.is_integer() else f"{val:.10g}"


def _search(query: str, documents: Sequence[Mapping[str, str]]) -> str:
    asked = set(re.findall(r"[a-z0-9]+", query.lower()))
    if not asked:
        return "No results."
    ranked = sorted(
        (
            -len(asked & set(re.findall(r"[a-z0-9]+", f"{d['title']} {d['text']}".lower()))),
            d["id"],
            d,
        )
        for d in documents
    )
    hits = [f"[{d['title']}] {d['text']}" for shared, _, d in ranked[:2] if shared]
    return "\n".join(hits) or "No matching documents found."


def _store(kv: dict[str, str], action: str, key: str, value: str) -> str:
    if action == "set":
        if not key:
            return "Error: key is required for set"
        kv[key] = value
        return f"Stored {key}={value}"
    if action == "get":
        return kv.get(key, f"Key {key!r} not found")
    if action == "delete":
        return f"Key {key!r} not found" if kv.pop(key, None) is None else f"Deleted {key}"
    if action == "list":
        return json.dumps(dict(sorted(kv.items())))
    return f"Error: unknown kv_store action {action!r}"


def parse_tool_calls(text: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for i, match in enumerate(_TOOL_CALL.finditer(strip_think_block(text) or "")):
        try:
            call = json.loads(match[1])
        except ValueError:
            continue
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            continue
        args = call.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        calls.append(
            ToolCall(
                call["name"].strip(),
                args if isinstance(args, dict) else {},
                str(call.get("id") or f"call_{i}"),
            )
        )
    return calls


class ToolCallEnvironment(RolloutEnvironment):
    name = "tool-call"
    title = "Tool Calling"
    description = "Multi-turn tool-calling environment (calculator, search, per-episode KV store)."
    multi_turn = True
    max_turns = 6
    tools_schema = load_env_pack("tool_call")["tools_schema"]

    def __init__(
        self, *, max_turns: int = 6, corpus: Sequence[Mapping[str, str]] | None = None
    ) -> None:
        self.max_turns = max_turns
        self._corpus = load_env_pack("tool_call")["knowledge_corpus"] if corpus is None else corpus

    def tasks(self) -> list[EnvironmentTask]:
        return [
            self._task(p, a, tid, required_tools=list(tools), expected_kv=dict(kv))
            for tid, p, a, tools, kv in load_env_pack("tool_call")["starter_tasks"]
        ]

    def reset(self, task: EnvironmentTask | Mapping[str, Any]) -> dict[str, Any]:
        return {
            "task": task,
            "kv": {},
            "tools_used": [],
            "valid_tool_calls": 0,
            "invalid_tool_calls": 0,
            "turns": 0,
        }

    def _run_tool(self, state: dict[str, Any], call: ToolCall) -> ToolResult:
        given = {k: str(v) for k, v in call.arguments.items()}
        if call.name == "calculator":
            said = safe_calculate(given.get("expression", ""))
            failed = said.startswith("Error:")
        elif call.name == "search":
            said = _search(given.get("query", ""), self._corpus)
            failed = False
        elif call.name == "kv_store":
            action = given.get("action", "").lower().strip()
            said = _store(state["kv"], action, given.get("key", ""), given.get("value", ""))
            failed = said.startswith("Error:") and action != "get"
        else:
            said = f"Error: unknown tool {call.name!r}"
            failed = True
        state["invalid_tool_calls" if failed else "valid_tool_calls"] += 1
        if not failed:
            state["tools_used"].append(call.name)
        return ToolResult(call.call_id, call.name, said, failed)

    def step(
        self, state: dict[str, Any], response: str, tool_calls: Sequence[ToolCall] | None = None
    ) -> StepResult:
        state["turns"] += 1
        calls = tool_calls or parse_tool_calls(response)
        done = not calls or state["turns"] >= self.max_turns
        results = [] if done else [self._run_tool(state, c) for c in calls]
        obs = "\n".join(
            f'<tool_response name="{r.name}">{r.content}</tool_response>' for r in results
        )
        reward = self.score(state, response, state.get("task")) if done else 0.0
        return StepResult(
            obs,
            reward,
            done,
            results,
            {"tools_used": list(state["tools_used"]), "turns": state["turns"]},
        )

    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        fields = task_fields(task_of(state, task))
        played = state if isinstance(state, Mapping) else {}
        needed = [t for t in fields.get("required_tools") or () if t is not None]
        used = played.get("tools_used", ())
        if needed:
            tools = sum(t in used for t in needed) / len(needed)
        else:
            tools = float(not isinstance(state, Mapping) or state.get("valid_tool_calls", 0) > 0)
        gold = fields.get("answer")
        right = gold is not None and answers_math(completion_text(completion), str(gold), tol=1e-4)
        wanted = {k: v for k, v in (fields.get("expected_kv") or {}).items() if v is not None}
        if not wanted:
            return round(0.20 * tools + 0.80 * right, 6)
        kv = played.get("kv", {})
        stored = sum(
            str(kv[k]).strip() == str(v).strip() or math_equivalent(str(kv[k]), str(v))
            for k, v in wanted.items()
            if k in kv
        )
        return round(0.15 * tools + 0.15 * (stored / len(wanted)) + 0.70 * right, 6)

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> list[str] | None:
        row = task_row(task)
        if row.get("answer") is None or not str(row["answer"]).strip():
            return None
        answer = gold_answer(str(row["answer"]))
        kv = {k: v for k, v in (row.get("expected_kv") or {}).items() if v is not None}
        prompt = row.get("prompt")
        if isinstance(prompt, str):
            query = prompt
        else:
            query = "\n".join(
                t["content"]
                for t in prompt or ()
                if isinstance(t, Mapping)
                and t.get("role") == "user"
                and isinstance(t.get("content"), str)
            )
        calc_expr = answer if not safe_calculate(answer).startswith("Error:") else "0"
        usual = {"search": {"query": query}, "calculator": {"expression": calc_expr}}
        tools = dict.fromkeys(str(t) for t in row.get("required_tools") or () if t is not None)
        if "kv_store" in tools and not kv:
            kv = {"answer": answer}
        calls = [(n, usual.get(n, {})) for n in tools if n != "kv_store"] + [
            ("kv_store", {"action": "set", "key": str(k), "value": str(v)}) for k, v in kv.items()
        ]
        blocks = [
            json.dumps({"name": n, "arguments": a})
            for n, a in (calls or [("calculator", usual["calculator"])])
        ]
        return ["\n".join(f"<tool_call>{b}</tool_call>" for b in blocks), f"\\boxed{{{answer}}}"]

    def trl_environment_factory(self) -> Callable[[], Any]:
        parent = self

        class _TRLToolCallEnv:
            def __init__(self) -> None:
                self._state: dict[str, Any] = parent.reset({})

            def _call(self, tool: str, **arguments: str) -> str:
                return parent._run_tool(self._state, ToolCall(tool, arguments)).content

            def reset(self, **kwargs: Any) -> str:
                self._state = parent.reset(kwargs)
                return str(kwargs.get("prompt", ""))

            def calculator(self, expression: str) -> str:
                """Evaluate an arithmetic expression.

                Args:
                    expression: Arithmetic expression.
                """
                return self._call("calculator", expression=expression)

            def search(self, query: str) -> str:
                """Search the local reference corpus for facts.

                Args:
                    query: Search keywords.
                """
                return self._call("search", query=query)

            def kv_store(self, action: str, key: str = "", value: str = "") -> str:
                """Read or write the episode key-value scratchpad.

                Args:
                    action: get|set|delete|list
                    key: key name
                    value: value
                """
                return self._call("kv_store", action=action, key=key, value=value)

            def get_reward(self, completion: Any = "") -> float:
                return parent.score(self._state, completion, self._state.get("task"))

        return _TRLToolCallEnv

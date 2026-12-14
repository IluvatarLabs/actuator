"""Built-in ``tool-call`` multi-turn RL environment (calculator, search, KV store).

Tests accurate multi-turn tool calling against three deterministic mock tools:
- ``calculator(expression: str)`` — safe AST arithmetic and basic math functions
- ``search(query: str)`` — token-overlap search over a deterministic task knowledge base
- ``kv_store(action: str, key: str, value: str = "")`` — per-episode scratchpad KV store

Supports both structured OpenAI-style ``tool_calls`` and inline ``<tool_call>{...}</tool_call>``
tags, and exposes a TRL-compatible ``environment_factory`` for single-GPU ``GRPOTrainer``
as well as the unified :class:`RolloutEnvironment` multi-turn step loop for the decoupled
asynchronous orchestrator.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    StepResult,
    ToolCall,
    ToolResult,
    completion_text,
    strip_think_block,
    task_row,
)
from actuator.probes.envs.math_verify import extract_math_answer, gold_answer, math_equivalent

__all__ = [
    "ToolCallEnvironment",
    "parse_tool_calls",
    "safe_calculate",
]

_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_CALC_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_CALC_UNARY: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_CALC_FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "log": math.log,
    "log10": math.log10,
    "floor": math.floor,
    "ceil": math.ceil,
    "min": min,
    "max": max,
}

_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate an arithmetic expression (supports +, -, *, /, **, sqrt, round, abs, min, max).",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression to evaluate."}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the local reference corpus for facts relevant to a query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keywords."}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kv_store",
            "description": "Read or write the episode's key-value scratchpad (action: get, set, delete, list).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["get", "set", "delete", "list"],
                        "description": "Operation to perform.",
                    },
                    "key": {"type": "string", "description": "Key name (unused for list)."},
                    "value": {"type": "string", "description": "Value to store when action is set."},
                },
                "required": ["action"],
            },
        },
    },
]

_KNOWLEDGE_CORPUS: tuple[dict[str, str], ...] = (
    {
        "id": "doc_atlas",
        "title": "Atlas Cloud Pricing",
        "text": "Atlas Cloud bills GPU hours at $2.40 per hour for Standard nodes and $4.75 per hour for Ultra nodes. Enterprise discount is 15% on monthly totals above $1000.",
    },
    {
        "id": "doc_orbit",
        "title": "Orbital Shuttle Specs",
        "text": "The Horizon shuttle payload capacity is 18500 kg. Fuel burn per orbit is 420 kg and each mission runs 14 orbits.",
    },
    {
        "id": "doc_harvest",
        "title": "Cedar Valley Orchard",
        "text": "Cedar Valley harvests 340 crates of apples per hectare across 12 hectares. Each crate weighs 18 kg and sells wholesale for $27.",
    },
    {
        "id": "doc_rail",
        "title": "Nordic Express Schedule",
        "text": "The Nordic Express runs 640 km from Bergen to Malmo at an average cruise speed of 160 km/h with three 10-minute station stops.",
    },
    {
        "id": "doc_solar",
        "title": "Helios Solar Farm",
        "text": "Helios Solar Farm has 480 panels rated at 425 watts each. Peak effective generation lasts 5.5 hours per day.",
    },
    {
        "id": "doc_coffee",
        "title": "Roastery Inventory",
        "text": "Bluebird Roastery roasts 28 kg of Ethiopian beans and 45 kg of Colombian beans daily. Roasting causes an 18% weight loss.",
    },
    {
        "id": "doc_server",
        "title": "Cluster Power Budget",
        "text": "Each inference rack holds 8 servers drawing 650 watts each plus 1400 watts for cooling. Electricity costs $0.14 per kWh.",
    },
    {
        "id": "doc_bridge",
        "title": "Bayfront Bridge Tolls",
        "text": "Bayfront Bridge charges $6.50 for cars and $19.00 for trucks. Daily weekday traffic averages 1240 cars and 310 trucks.",
    },
)


def safe_calculate(expression: str) -> str:
    """Safely evaluate an arithmetic expression without ``eval``."""
    expr = (expression or "").strip().replace("^", "**")
    if not expr or len(expr) > 200:
        return "Error: invalid expression"

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return math.pi
            if node.id == "e":
                return math.e
            raise ValueError(f"unknown name {node.id}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _CALC_UNARY:
            return float(_CALC_UNARY[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _CALC_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return float(_CALC_BINOPS[type(node.op)](left, right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _CALC_FUNCS.get(node.func.id)
            if fn is None or node.keywords:
                raise ValueError(f"unsupported function {node.func.id}")
            args = [_eval(arg) for arg in node.args]
            return float(fn(*args))
        raise ValueError("unsupported syntax")

    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval(tree)
        if not math.isfinite(result):
            return "Error: non-finite result"
        if result.is_integer():
            return str(int(result))
        return f"{result:.10g}"
    except Exception as exc:  # noqa: BLE001
        return f"Error: {exc}"


def _search_corpus(query: str, corpus: Sequence[Mapping[str, str]], top_k: int = 2) -> str:
    tokens = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
    if not tokens:
        return "No results."
    scored: list[tuple[int, Mapping[str, str]]] = []
    for doc in corpus:
        haystack = set(re.findall(r"[a-z0-9]+", f"{doc['title']} {doc['text']}".lower()))
        overlap = len(tokens & haystack)
        if overlap > 0:
            scored.append((overlap, doc))
    scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    if not scored:
        return "No matching documents found."
    return "\n".join(f"[{doc['title']}] {doc['text']}" for _, doc in scored[:top_k])


def _prompt_text(row: Mapping[str, Any]) -> str:
    """The user's words in a row's ``prompt``: the text itself, or its user turns joined."""
    prompt = row.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return "\n".join(
            str(turn["content"])
            for turn in prompt
            if isinstance(turn, Mapping) and turn.get("role") == "user" and isinstance(turn.get("content"), str)
        )
    return ""


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Parse ``<tool_call>{"name": ..., "arguments": ...}</tool_call>`` invocations from text."""
    cleaned = strip_think_block(text)
    if cleaned is None or not cleaned:
        return []
    calls: list[ToolCall] = []
    for idx, match in enumerate(_TOOL_TAG_RE.finditer(cleaned)):
        try:
            payload = json.loads(match.group(1))
        except ValueError:
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("name"), str):
            continue
        raw_args = payload.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except ValueError:
                raw_args = {}
        if not isinstance(raw_args, dict):
            raw_args = {}
        calls.append(
            ToolCall(
                name=payload["name"].strip(),
                arguments=raw_args,
                call_id=str(payload.get("id") or f"call_{idx}"),
            )
        )
    return calls


_SYSTEM_PROMPT = (
    "You have access to three tools: calculator(expression), search(query), and "
    "kv_store(action, key, value). Invoke a tool by emitting "
    '<tool_call>{"name": "<tool>", "arguments": {...}}</tool_call>. '
    "When you have the final answer, reply without tool calls and put your final answer in \\boxed{...}."
)

_STARTER_TOOL_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "tool_01",
        "prompt": "Look up Atlas Cloud Pricing and compute the cost of running 250 Standard GPU hours.",
        "answer": "600",
        "required_tools": ["search", "calculator"],
    },
    {
        "task_id": "tool_02",
        "prompt": "Look up Atlas Cloud Pricing. How much does 300 Ultra GPU hours cost after any applicable enterprise discount?",
        "answer": "1211.25",
        "required_tools": ["search", "calculator"],
    },
    {
        "task_id": "tool_03",
        "prompt": "Find the Horizon shuttle mission specs and compute total fuel burned across one full mission in kg.",
        "answer": "5880",
        "required_tools": ["search", "calculator"],
    },
    {
        "task_id": "tool_04",
        "prompt": "Find the Cedar Valley Orchard harvest details. What is the total wholesale revenue (in dollars) for all hectares?",
        "answer": "110160",
        "required_tools": ["search", "calculator"],
    },
    {
        "task_id": "tool_05",
        "prompt": "Look up the Nordic Express Schedule. What is the total travel time in minutes from Bergen to Malmo including station stops?",
        "answer": "270",
        "required_tools": ["search", "calculator"],
    },
    {
        "task_id": "tool_06",
        "prompt": "Look up Helios Solar Farm. How many kilowatt-hours (kWh) does the farm produce in one day?",
        "answer": "1122",
        "required_tools": ["search", "calculator"],
    },
    {
        "task_id": "tool_07",
        "prompt": "Check Bluebird Roastery Inventory. How many total kg of roasted beans remain each day after roasting weight loss?",
        "answer": "59.86",
        "required_tools": ["search", "calculator"],
    },
    {
        "task_id": "tool_08",
        "prompt": "Look up Cluster Power Budget. What is the total power draw of one rack in kilowatts (kW)?",
        "answer": "6.6",
        "required_tools": ["search", "calculator"],
    },
    {
        "task_id": "tool_09",
        "prompt": "Look up Bayfront Bridge Tolls. What is the total daily weekday toll revenue in dollars?",
        "answer": "13950",
        "required_tools": ["search", "calculator"],
    },
    {
        "task_id": "tool_10",
        "prompt": "Use the calculator to compute (17 * 29) + (43 * 19), save the result in kv_store under key 'subtotal', then return subtotal * 2.",
        "answer": "2620",
        "required_tools": ["calculator", "kv_store"],
        "expected_kv": {"subtotal": "1310"},
    },
    {
        "task_id": "tool_11",
        "prompt": "Store 'alpha'='48' and 'beta'='36' in kv_store, retrieve them, and compute sqrt(alpha**2 + beta**2) with the calculator.",
        "answer": "60",
        "required_tools": ["kv_store", "calculator"],
        "expected_kv": {"alpha": "48", "beta": "36"},
    },
    {
        "task_id": "tool_12",
        "prompt": "Search for Cedar Valley Orchard and store the total weight of harvested apples in kg under kv_store key 'total_kg'. Return that weight.",
        "answer": "73440",
        "required_tools": ["search", "calculator", "kv_store"],
        "expected_kv": {"total_kg": "73440"},
    },
    {
        "task_id": "tool_13",
        "prompt": "Look up Cluster Power Budget and compute the 24-hour electricity cost in dollars for one rack.",
        "answer": "22.176",
        "required_tools": ["search", "calculator"],
    },
    {
        "task_id": "tool_14",
        "prompt": "Look up Horizon shuttle specs. If fuel counts against payload capacity, how many kg remain after subtracting full-mission fuel burn?",
        "answer": "12620",
        "required_tools": ["search", "calculator"],
    },
    {
        "task_id": "tool_15",
        "prompt": "Use the calculator to compute 2**15 - 3**8 and store the value in kv_store under key 'diff'. Return the value.",
        "answer": "26207",
        "required_tools": ["calculator", "kv_store"],
        "expected_kv": {"diff": "26207"},
    },
    {
        "task_id": "tool_16",
        "prompt": "Search for Helios Solar Farm and Atlas Cloud Pricing. How many Standard GPU hours could 10 days of Helios Solar energy buy if electricity earned $0.12 per kWh?",
        "answer": "561",
        "required_tools": ["search", "calculator"],
    },
)


class ToolCallEnvironment(RolloutEnvironment):
    """Multi-turn calculator / search / KV-store mock tool RL environment."""

    name = "tool-call"
    title = "Tool Calling"
    description = "Multi-turn tool-calling environment (calculator, search, per-episode KV store)."
    multi_turn = True
    max_turns = 6
    tools_schema = _TOOLS_SCHEMA

    def __init__(
        self,
        *,
        max_turns: int = 6,
        corpus: Sequence[Mapping[str, str]] | None = None,
    ) -> None:
        self.max_turns = max_turns
        self._corpus = tuple(corpus) if corpus is not None else _KNOWLEDGE_CORPUS

    def tasks(self) -> list[EnvironmentTask]:
        return [
            EnvironmentTask(
                task_id=row["task_id"],
                prompt=row["prompt"],
                answer=row["answer"],
                metadata={
                    "required_tools": list(row.get("required_tools", [])),
                    "expected_kv": dict(row.get("expected_kv", {})),
                },
                system_prompt=_SYSTEM_PROMPT,
            )
            for row in _STARTER_TOOL_TASKS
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

    def _execute_tool(self, state: dict[str, Any], call: ToolCall) -> ToolResult:
        name = call.name
        args = call.arguments
        if name == "calculator":
            expr = str(args.get("expression", ""))
            out = safe_calculate(expr)
            is_err = out.startswith("Error:")
        elif name == "search":
            query = str(args.get("query", ""))
            out = _search_corpus(query, self._corpus)
            is_err = False
        elif name == "kv_store":
            action = str(args.get("action", "")).lower().strip()
            key = str(args.get("key", ""))
            value = str(args.get("value", ""))
            store: dict[str, str] = state["kv"]
            is_err = False
            if action == "set":
                if not key:
                    out, is_err = "Error: key is required for set", True
                else:
                    store[key] = value
                    out = f"Stored {key}={value}"
            elif action == "get":
                out = store.get(key, f"Key {key!r} not found")
            elif action == "delete":
                removed = store.pop(key, None)
                out = f"Deleted {key}" if removed is not None else f"Key {key!r} not found"
            elif action == "list":
                out = json.dumps(dict(sorted(store.items())))
            else:
                out, is_err = f"Error: unknown kv_store action {action!r}", True
        else:
            out = f"Error: unknown tool {name!r}"
            is_err = True

        if is_err:
            state["invalid_tool_calls"] += 1
        else:
            state["valid_tool_calls"] += 1
            state["tools_used"].append(name)
        return ToolResult(call_id=call.call_id, name=name, content=out, is_error=is_err)

    def step(
        self,
        state: dict[str, Any],
        response: str,
        tool_calls: Sequence[ToolCall] | None = None,
    ) -> StepResult:
        state["turns"] += 1
        calls = list(tool_calls) if tool_calls else parse_tool_calls(response)
        if not calls or state["turns"] >= self.max_turns:
            reward = self.score(state, response, state.get("task"))
            return StepResult(
                observation="",
                reward=reward,
                done=True,
                info={"tools_used": list(state["tools_used"]), "turns": state["turns"]},
            )
        results = [self._execute_tool(state, call) for call in calls]
        obs_lines = [f"<tool_response name=\"{res.name}\">{res.content}</tool_response>" for res in results]
        return StepResult(
            observation="\n".join(obs_lines),
            reward=0.0,
            done=False,
            tool_results=results,
            info={"tools_used": list(state["tools_used"]), "turns": state["turns"]},
        )

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        text = completion_text(completion)
        target = task if task is not None else (state.get("task") if isinstance(state, Mapping) else None)
        if isinstance(target, EnvironmentTask):
            gold = target.answer
            required_tools = list(target.metadata.get("required_tools", []))
            expected_kv = dict(target.metadata.get("expected_kv", {}))
        elif isinstance(target, Mapping):
            gold = target.get("answer")
            required_tools = list(target.get("required_tools") or [])
            expected_kv = dict(target.get("expected_kv") or {})
        else:
            gold, required_tools, expected_kv = None, [], {}
        # A dataset holds expected_kv as one struct column, filling keys absent from a row with
        # None (other rows' keys); those are not this task's entries.
        expected_kv = {k: v for k, v in expected_kv.items() if v is not None}
        required_tools = [t for t in required_tools if t is not None]

        used = set(state.get("tools_used", [])) if isinstance(state, Mapping) else set()
        kv = state.get("kv", {}) if isinstance(state, Mapping) else {}

        # Tool accuracy credit (0.2) + KV side-effect credit (0.1 if applicable) + final answer (0.7/0.8).
        if required_tools:
            tool_frac = sum(1 for t in required_tools if t in used) / len(required_tools)
        else:
            tool_frac = 1.0 if (not isinstance(state, Mapping) or state.get("valid_tool_calls", 0) > 0) else 0.0

        predicted = extract_math_answer(text)
        answer_ok = 1.0 if (gold is not None and math_equivalent(predicted, str(gold), tol=1e-4)) else 0.0

        if expected_kv:
            kv_ok = sum(
                1
                for k, expected_v in expected_kv.items()
                if k in kv and (str(kv[k]).strip() == str(expected_v).strip() or math_equivalent(str(kv[k]), str(expected_v)))
            ) / len(expected_kv)
            return round(0.15 * tool_frac + 0.15 * kv_ok + 0.70 * answer_ok, 6)
        return round(0.20 * tool_frac + 0.80 * answer_ok, 6)

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> list[str] | None:
        """A correct episode for ``task``, built from what the task itself declares and written
        in this environment's ``<tool_call>`` form: a first turn calling each of its
        ``required_tools`` once (``search`` with the task's prompt, ``calculator`` with the gold
        answer, ``kv_store`` setting each ``expected_kv`` entry; a valid ``calculator`` call
        when it names no tool, since :meth:`score` then asks for one), then a final turn with
        the answer in ``\\boxed{}``. ``None`` when the task has no gold answer."""
        row = task_row(task)
        gold = row.get("answer")
        if gold is None or not str(gold).strip():
            return None
        answer = gold_answer(str(gold))
        expected_kv = {k: v for k, v in dict(row.get("expected_kv") or {}).items() if v is not None}
        expression = answer if not safe_calculate(answer).startswith("Error:") else "0"
        calls: list[dict[str, Any]] = []
        tools = (str(tool) for tool in row.get("required_tools") or () if tool is not None)
        for name in dict.fromkeys(tools):
            if name == "search":
                calls.append({"name": "search", "arguments": {"query": _prompt_text(row)}})
            elif name == "calculator":
                calls.append({"name": "calculator", "arguments": {"expression": expression}})
            elif name == "kv_store" and not expected_kv:
                calls.append(
                    {"name": "kv_store", "arguments": {"action": "set", "key": "answer", "value": answer}}
                )
            elif name != "kv_store":
                calls.append({"name": name, "arguments": {}})  # a tool this environment lacks
        for key, value in expected_kv.items():
            calls.append(
                {"name": "kv_store", "arguments": {"action": "set", "key": str(key), "value": str(value)}}
            )
        if not calls:
            calls.append({"name": "calculator", "arguments": {"expression": expression}})
        first = "\n".join(f"<tool_call>{json.dumps(call)}</tool_call>" for call in calls)
        return [first, f"\\boxed{{{answer}}}"]

    def trl_environment_factory(self) -> Callable[[], Any]:
        """Return a TRL ``GRPOTrainer(environment_factory=...)`` compatible class."""
        parent = self

        class _TRLToolCallEnv:
            def __init__(self) -> None:
                self._state: dict[str, Any] = parent.reset({})

            def reset(self, **kwargs: Any) -> str:
                self._state = parent.reset(kwargs)
                return str(kwargs.get("prompt", ""))

            def calculator(self, expression: str) -> str:
                """Evaluate an arithmetic expression.

                Args:
                    expression: Arithmetic expression such as '12 * 34 + sqrt(16)'.
                """
                res = parent._execute_tool(
                    self._state, ToolCall(name="calculator", arguments={"expression": expression})
                )
                return res.content

            def search(self, query: str) -> str:
                """Search the local reference corpus for facts.

                Args:
                    query: Search keywords.
                """
                res = parent._execute_tool(
                    self._state, ToolCall(name="search", arguments={"query": query})
                )
                return res.content

            def kv_store(self, action: str, key: str = "", value: str = "") -> str:
                """Read or write the episode key-value scratchpad.

                Args:
                    action: One of 'get', 'set', 'delete', or 'list'.
                    key: Key name to read, write, or delete.
                    value: String value to write when action is 'set'.
                """
                res = parent._execute_tool(
                    self._state,
                    ToolCall(
                        name="kv_store",
                        arguments={"action": action, "key": key, "value": value},
                    ),
                )
                return res.content

            def get_reward(self, completion: Any = "") -> float:
                return parent.score(self._state, completion, self._state.get("task"))

        return _TRLToolCallEnv

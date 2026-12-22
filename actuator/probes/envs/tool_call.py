"""Built-in ``tool-call`` multi-turn RL environment (calculator, search, per-episode KV store)."""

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

__all__ = ["ToolCallEnvironment", "parse_tool_calls", "safe_calculate"]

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
_CALC_UNARY: dict[type[ast.unaryop], Any] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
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
            "description": (
                "Evaluate an arithmetic expression (supports +, -, *, /, **, sqrt, round, "
                "abs, min, max)."
            ),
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
                "properties": {"query": {"type": "string", "description": "Search keywords."}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kv_store",
            "description": (
                "Read or write the episode's key-value scratchpad (action: get, set, delete, list)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["get", "set", "delete", "list"],
                        "description": "Operation to perform.",
                    },
                    "key": {"type": "string", "description": "Key name (unused for list)."},
                    "value": {
                        "type": "string",
                        "description": "Value to store when action is set.",
                    },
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
        "text": (
            "Atlas Cloud bills GPU hours at $2.40 per hour for Standard nodes and $4.75 per "
            "hour for Ultra nodes. Enterprise discount is 15% on monthly totals above $1000."
        ),
    },
    {
        "id": "doc_orbit",
        "title": "Orbital Shuttle Specs",
        "text": (
            "The Horizon shuttle payload capacity is 18500 kg. Fuel burn per orbit is 420 kg "
            "and each mission runs 14 orbits."
        ),
    },
    {
        "id": "doc_harvest",
        "title": "Cedar Valley Orchard",
        "text": (
            "Cedar Valley harvests 340 crates of apples per hectare across 12 hectares. Each "
            "crate weighs 18 kg and sells wholesale for $27."
        ),
    },
    {
        "id": "doc_rail",
        "title": "Nordic Express Schedule",
        "text": (
            "The Nordic Express runs 640 km from Bergen to Malmo at an average cruise speed "
            "of 160 km/h with three 10-minute station stops."
        ),
    },
    {
        "id": "doc_solar",
        "title": "Helios Solar Farm",
        "text": (
            "Helios Solar Farm has 480 panels rated at 425 watts each. Peak effective "
            "generation lasts 5.5 hours per day."
        ),
    },
    {
        "id": "doc_coffee",
        "title": "Roastery Inventory",
        "text": (
            "Bluebird Roastery roasts 28 kg of Ethiopian beans and 45 kg of Colombian beans "
            "daily. Roasting causes an 18% weight loss."
        ),
    },
    {
        "id": "doc_server",
        "title": "Cluster Power Budget",
        "text": (
            "Each inference rack holds 8 servers drawing 650 watts each plus 1400 watts for "
            "cooling. Electricity costs $0.14 per kWh."
        ),
    },
    {
        "id": "doc_bridge",
        "title": "Bayfront Bridge Tolls",
        "text": (
            "Bayfront Bridge charges $6.50 for cars and $19.00 for trucks. Daily weekday "
            "traffic averages 1240 cars and 310 trucks."
        ),
    },
)


def safe_calculate(expression: str) -> str:
    """Safely evaluate an arithmetic expression via AST without ``eval``."""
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
            return float(fn(*(_eval(arg) for arg in node.args)))
        raise ValueError("unsupported syntax")

    try:
        result = _eval(ast.parse(expr, mode="eval"))
        if not math.isfinite(result):
            return "Error: non-finite result"
        return str(int(result)) if result.is_integer() else f"{result:.10g}"
    except (
        SyntaxError,
        ValueError,
        TypeError,
        ZeroDivisionError,
        OverflowError,
        ArithmeticError,
        MemoryError,
        RecursionError,
    ) as exc:
        return f"Error: {exc}"


def _search_corpus(query: str, corpus: Sequence[Mapping[str, str]], top_k: int = 2) -> str:
    tokens = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
    if not tokens:
        return "No results."
    scored = [
        (overlap, doc)
        for doc in corpus
        if (
            overlap := len(
                tokens & set(re.findall(r"[a-z0-9]+", f"{doc['title']} {doc['text']}".lower()))
            )
        )
        > 0
    ]
    scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    return (
        "\n".join(f"[{doc['title']}] {doc['text']}" for _, doc in scored[:top_k])
        if scored
        else "No matching documents found."
    )


def _prompt_text(row: Mapping[str, Any]) -> str:
    prompt = row.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return "\n".join(
            str(t["content"])
            for t in prompt
            if isinstance(t, Mapping)
            and t.get("role") == "user"
            and isinstance(t.get("content"), str)
        )
    return ""


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Parse ``<tool_call>{"name": ..., "arguments": ...}</tool_call>`` invocations from text."""
    cleaned = strip_think_block(text)
    if not cleaned:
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
        calls.append(
            ToolCall(
                name=payload["name"].strip(),
                arguments=raw_args if isinstance(raw_args, dict) else {},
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

_STARTER_TOOL_TASKS: tuple[tuple[str, str, str, list[str], dict[str, str]], ...] = (
    (
        "tool_01",
        "Look up Atlas Cloud Pricing and compute the cost of running 250 Standard GPU hours.",
        "600",
        ["search", "calculator"],
        {},
    ),
    (
        "tool_02",
        (
            "Look up Atlas Cloud Pricing. How much does 300 Ultra GPU hours cost after any "
            "applicable enterprise discount?"
        ),
        "1211.25",
        ["search", "calculator"],
        {},
    ),
    (
        "tool_03",
        (
            "Find the Horizon shuttle mission specs and compute total fuel burned across one "
            "full mission in kg."
        ),
        "5880",
        ["search", "calculator"],
        {},
    ),
    (
        "tool_04",
        (
            "Find the Cedar Valley Orchard harvest details. What is the total wholesale "
            "revenue (in dollars) for all hectares?"
        ),
        "110160",
        ["search", "calculator"],
        {},
    ),
    (
        "tool_05",
        (
            "Look up the Nordic Express Schedule. What is the total travel time in minutes "
            "from Bergen to Malmo including station stops?"
        ),
        "270",
        ["search", "calculator"],
        {},
    ),
    (
        "tool_06",
        (
            "Look up Helios Solar Farm. How many kilowatt-hours (kWh) does the farm produce "
            "in one day?"
        ),
        "1122",
        ["search", "calculator"],
        {},
    ),
    (
        "tool_07",
        (
            "Check Bluebird Roastery Inventory. How many total kg of roasted beans remain "
            "each day after roasting weight loss?"
        ),
        "59.86",
        ["search", "calculator"],
        {},
    ),
    (
        "tool_08",
        "Look up Cluster Power Budget. What is the total power draw of one rack in kilowatts (kW)?",
        "6.6",
        ["search", "calculator"],
        {},
    ),
    (
        "tool_09",
        "Look up Bayfront Bridge Tolls. What is the total daily weekday toll revenue in dollars?",
        "13950",
        ["search", "calculator"],
        {},
    ),
    (
        "tool_10",
        (
            "Use the calculator to compute (17 * 29) + (43 * 19), save the result in "
            "kv_store under key 'subtotal', then return subtotal * 2."
        ),
        "2620",
        ["calculator", "kv_store"],
        {"subtotal": "1310"},
    ),
    (
        "tool_11",
        (
            "Store 'alpha'='48' and 'beta'='36' in kv_store, retrieve them, and compute "
            "sqrt(alpha**2 + beta**2) with the calculator."
        ),
        "60",
        ["kv_store", "calculator"],
        {"alpha": "48", "beta": "36"},
    ),
    (
        "tool_12",
        (
            "Search for Cedar Valley Orchard and store the total weight of harvested apples "
            "in kg under kv_store key 'total_kg'. Return that weight."
        ),
        "73440",
        ["search", "calculator", "kv_store"],
        {"total_kg": "73440"},
    ),
    (
        "tool_13",
        (
            "Look up Cluster Power Budget and compute the 24-hour electricity cost in "
            "dollars for one rack."
        ),
        "22.176",
        ["search", "calculator"],
        {},
    ),
    (
        "tool_14",
        (
            "Look up Horizon shuttle specs. If fuel counts against payload capacity, how "
            "many kg remain after subtracting full-mission fuel burn?"
        ),
        "12620",
        ["search", "calculator"],
        {},
    ),
    (
        "tool_15",
        (
            "Use the calculator to compute 2**15 - 3**8 and store the value in kv_store "
            "under key 'diff'. Return the value."
        ),
        "26207",
        ["calculator", "kv_store"],
        {"diff": "26207"},
    ),
    (
        "tool_16",
        (
            "Search for Helios Solar Farm and Atlas Cloud Pricing. How many Standard GPU "
            "hours could 10 days of Helios Solar energy buy if electricity earned $0.12 per "
            "kWh?"
        ),
        "561",
        ["search", "calculator"],
        {},
    ),
)


class ToolCallEnvironment(RolloutEnvironment):
    """Multi-turn calculator / search / KV-store tool RL environment."""

    name = "tool-call"
    title = "Tool Calling"
    description = "Multi-turn tool-calling environment (calculator, search, per-episode KV store)."
    multi_turn = True
    max_turns = 6
    tools_schema = _TOOLS_SCHEMA

    def __init__(
        self, *, max_turns: int = 6, corpus: Sequence[Mapping[str, str]] | None = None
    ) -> None:
        self.max_turns = max_turns
        self._corpus = tuple(corpus) if corpus is not None else _KNOWLEDGE_CORPUS

    def tasks(self) -> list[EnvironmentTask]:
        return [
            EnvironmentTask(
                task_id=tid,
                prompt=prompt,
                answer=answer,
                metadata={"required_tools": list(req), "expected_kv": dict(kv)},
                system_prompt=_SYSTEM_PROMPT,
            )
            for tid, prompt, answer, req, kv in _STARTER_TOOL_TASKS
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
        is_err = False
        if name == "calculator":
            out = safe_calculate(str(args.get("expression", "")))
            is_err = out.startswith("Error:")
        elif name == "search":
            out = _search_corpus(str(args.get("query", "")), self._corpus)
        elif name == "kv_store":
            action = str(args.get("action", "")).lower().strip()
            key = str(args.get("key", ""))
            value = str(args.get("value", ""))
            store: dict[str, str] = state["kv"]
            if action == "set":
                if not key:
                    out = "Error: key is required for set"
                    is_err = True
                else:
                    store[key] = value
                    out = f"Stored {key}={value}"
            elif action == "get":
                out = store.get(key, f"Key {key!r} not found")
            elif action == "delete":
                out = (
                    f"Deleted {key}"
                    if store.pop(key, None) is not None
                    else f"Key {key!r} not found"
                )
            elif action == "list":
                out = json.dumps(dict(sorted(store.items())))
            else:
                out = f"Error: unknown kv_store action {action!r}"
                is_err = True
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
        self, state: dict[str, Any], response: str, tool_calls: Sequence[ToolCall] | None = None
    ) -> StepResult:
        state["turns"] += 1
        calls = list(tool_calls) if tool_calls else parse_tool_calls(response)
        if not calls or state["turns"] >= self.max_turns:
            return StepResult(
                observation="",
                reward=self.score(state, response, state.get("task")),
                done=True,
                info={"tools_used": list(state["tools_used"]), "turns": state["turns"]},
            )
        results = [self._execute_tool(state, call) for call in calls]
        obs = "\n".join(
            f'<tool_response name="{r.name}">{r.content}</tool_response>' for r in results
        )
        return StepResult(
            observation=obs,
            reward=0.0,
            done=False,
            tool_results=results,
            info={"tools_used": list(state["tools_used"]), "turns": state["turns"]},
        )

    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        text = completion_text(completion)
        target = (
            task
            if task is not None
            else (state.get("task") if isinstance(state, Mapping) else None)
        )
        if isinstance(target, EnvironmentTask):
            gold = target.answer
            req_tools = list(target.metadata.get("required_tools", []))
            exp_kv = dict(target.metadata.get("expected_kv", {}))
        elif isinstance(target, Mapping):
            gold = target.get("answer")
            req_tools = list(target.get("required_tools") or [])
            exp_kv = dict(target.get("expected_kv") or {})
        else:
            gold = None
            req_tools = []
            exp_kv = {}
        exp_kv = {k: v for k, v in exp_kv.items() if v is not None}
        req_tools = [t for t in req_tools if t is not None]

        used = set(state.get("tools_used", [])) if isinstance(state, Mapping) else set()
        kv = state.get("kv", {}) if isinstance(state, Mapping) else {}
        if req_tools:
            tool_frac = sum(1 for t in req_tools if t in used) / len(req_tools)
        else:
            tool_frac = (
                1.0
                if (not isinstance(state, Mapping) or state.get("valid_tool_calls", 0) > 0)
                else 0.0
            )
        answer_ok = (
            1.0
            if (
                gold is not None and math_equivalent(extract_math_answer(text), str(gold), tol=1e-4)
            )
            else 0.0
        )
        if exp_kv:
            kv_ok = sum(
                1
                for k, ev in exp_kv.items()
                if k in kv
                and (str(kv[k]).strip() == str(ev).strip() or math_equivalent(str(kv[k]), str(ev)))
            ) / len(exp_kv)
            return round(0.15 * tool_frac + 0.15 * kv_ok + 0.70 * answer_ok, 6)
        return round(0.20 * tool_frac + 0.80 * answer_ok, 6)

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> list[str] | None:
        row = task_row(task)
        gold = row.get("answer")
        if gold is None or not str(gold).strip():
            return None
        answer = gold_answer(str(gold))
        expected_kv = {k: v for k, v in dict(row.get("expected_kv") or {}).items() if v is not None}
        expression = answer if not safe_calculate(answer).startswith("Error:") else "0"
        calls: list[dict[str, Any]] = []
        for name in dict.fromkeys(str(t) for t in row.get("required_tools") or () if t is not None):
            if name == "search":
                calls.append({"name": "search", "arguments": {"query": _prompt_text(row)}})
            elif name == "calculator":
                calls.append({"name": "calculator", "arguments": {"expression": expression}})
            elif name == "kv_store" and not expected_kv:
                calls.append(
                    {
                        "name": "kv_store",
                        "arguments": {"action": "set", "key": "answer", "value": answer},
                    }
                )
            elif name != "kv_store":
                calls.append({"name": name, "arguments": {}})
        for key, value in expected_kv.items():
            calls.append(
                {
                    "name": "kv_store",
                    "arguments": {"action": "set", "key": str(key), "value": str(value)},
                }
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
                """Evaluate an arithmetic expression. Args: expression: Arithmetic expression."""
                return parent._execute_tool(
                    self._state, ToolCall(name="calculator", arguments={"expression": expression})
                ).content

            def search(self, query: str) -> str:
                """Search the local reference corpus for facts. Args: query: Search keywords."""
                return parent._execute_tool(
                    self._state, ToolCall(name="search", arguments={"query": query})
                ).content

            def kv_store(self, action: str, key: str = "", value: str = "") -> str:
                """Read or write the episode key-value scratchpad. Args: action: get|set|delete|list; key: key name; value: value."""
                return parent._execute_tool(
                    self._state,
                    ToolCall(
                        name="kv_store", arguments={"action": action, "key": key, "value": value}
                    ),
                ).content

            def get_reward(self, completion: Any = "") -> float:
                return parent.score(self._state, completion, self._state.get("task"))

        return _TRLToolCallEnv

"""The columns datasets come with, and how a row in each of those formats is read into one shape."""

from __future__ import annotations

import functools
import itertools
import json
import math
import os
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.data.rows.types import _IMAGE_COLUMNS, _SHAREGPT_ROLES, SHAPES, DataRefusal

_CONVERSATION = ("messages", "conversations", "chat_template_kwargs")
_TRL_KEYS = frozenset(
    {
        "prompt",
        "completion",
        "chosen",
        "rejected",
        "label",
        "text",
        "assistant_masks",
        "input_ids",
        "attention_mask",
        "labels",
        "completion_mask",
        "seq_lengths",
        "ref_chosen_logps",
        "ref_rejected_logps",
        "ref_logps",
        "ref_KL_logps",
        *_CONVERSATION,
        *_IMAGE_COLUMNS,
    }
)
_SET_BY_TRAINING = frozenset(
    {
        "tokenize",
        "add_generation_prompt",
        "tools",
        "return_tensors",
        "return_dict",
        "chat_template",
        "continue_final_message",
        "return_assistant_tokens_mask",
    }
)
_PER_ROW_KINDS = ("sft", "dpo", "kto", "orpo", "simpo", "reward", "distill")


def supports_per_row_chat_template_kwargs(
    kind: str, *, engine: str | None = None, distill_on_policy: bool = False
) -> bool:
    named = kind.strip().lower().replace("-", "_")
    if (engine or "").strip().lower() == "mlx" or (named == "distill" and distill_on_policy):
        return False
    return named in _PER_ROW_KINDS


def _usable_settings(raw: Any) -> tuple[dict[str, Any], str]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw or "{}")
        except ValueError as exc:
            return {}, f"is not valid JSON: {exc}"
    if raw is not None and not isinstance(raw, Mapping):
        return {}, f"must be a JSON object, got {type(raw).__name__}"
    given = {str(key): value for key, value in (raw or {}).items() if value is not None}
    reserved = sorted(_SET_BY_TRAINING & given.keys())
    usable = {key: value for key, value in given.items() if key not in _SET_BY_TRAINING}
    if reserved:
        names = ", ".join(map(repr, reserved))
        return usable, f"sets reserved template argument(s) {names}, which training sets itself"
    return usable, ""


def clean_chat_template_kwargs(raw: Any) -> dict[str, Any]:
    return _usable_settings(raw)[0]


def _template_settings(raw: Any, where: str) -> dict[str, Any]:
    settings, problem = _usable_settings(raw)
    if problem:
        raise DataRefusal(
            f"{where}'s chat_template_kwargs {problem}", code="invalid_chat_template_kwargs"
        )
    return settings


def validate_chat_template_kwargs_rows(
    rows: Sequence[Mapping[str, Any]], *, source: Path | str = "<dataset>"
) -> bool:
    given = (r.get("chat_template_kwargs") if isinstance(r, Mapping) else None for r in rows)
    keys = [sorted(_template_settings(raw, f"{source}: row {i}")) for i, raw in enumerate(given, 1)]
    first = next((i for i, found in enumerate(keys) if found), None)
    if first is None:
        return False
    other = next((i for i, found in enumerate(keys) if found != keys[first]), None)
    if other is not None:
        there = f"sets {keys[other]}" if keys[other] else "omits chat_template_kwargs"
        raise DataRefusal(
            f"{source}: row {first + 1} sets chat_template_kwargs keys {keys[first]}, and row "
            f"{other + 1} {there}. Every row must set the same keys, or the ones a row lacks reach "
            "its template as null",
            code="invalid_chat_template_kwargs",
        )
    return True


_LABEL = r"^\s*(?:[#>*\-]+\s*)?(?:\*\*|__)?(?:{})(?:\s*\d+)?(?:\*\*|__)?\s*:\s*(?:\*\*|__)?\s*(.*)$"
_QUESTION = re.compile(_LABEL.format("Q|Question"), re.IGNORECASE)
_ANSWER = re.compile(_LABEL.format("A|Answer"), re.IGNORECASE)
_HEADING = re.compile(r"^\s*#{1,6}\s+\S")


def parse_qa_text(text: str) -> list[dict[str, str]]:
    pairs: list[tuple[list[str], list[str]]] = []
    answering = False
    lines = [line.rstrip() for line in text.split("\n")]
    for line in lines:
        asked = _QUESTION.match(line)
        if asked:
            pairs.append(([asked[1]], []))
            answering = False
            continue
        if not pairs:
            if line and not _HEADING.match(line):
                return []
            continue
        said = None if answering else _ANSWER.match(line)
        if said:
            pairs[-1][1].append(said[1])
            answering = True
        else:
            pairs[-1][answering].append(line)
    rows = [
        {"prompt": q, "completion": a}
        for q, a in (("\n".join(qs).strip(), "\n".join(ans).strip()) for qs, ans in pairs)
        if q and a
    ]
    if len(rows) == 1:
        answer = rows[0]["completion"].split("\n")
        after_gap = sum(map(bool, answer[answer.index("") :])) if "" in answer else 0
        headed = any(_HEADING.match(line) for _, said in pairs for line in said[1:])
        if headed or (after_gap >= 4 and after_gap > sum(map(bool, lines)) / 2):
            return []
    return rows


_QUESTIONS_AND_ANSWERS = (
    ("question", "answer"),
    ("query", "response"),
    ("instruction", "output"),
    ("input", "output"),
    ("user", "assistant"),
    ("prompt", "response"),
    ("question", "response"),
    ("query", "answer"),
    ("instruction", "response"),
    ("human", "assistant"),
    ("input", "target"),
    ("source", "target"),
)
_PREFERENCES = (
    ("chosen", "rejected"),
    ("chosen_response", "rejected_response"),
    ("accepted", "rejected"),
    ("preferred", "dispreferred"),
    ("better", "worse"),
    ("good_response", "bad_response"),
)
_PROMPTS = ("prompt", "question", "query", "instruction", "input", "user")
_ANSWERING = re.compile(
    r"\b(?:human|user)\W*:.*\bassistant\W*:|\[/INST\]|<start_of_turn>model"
    r"|<\|(?:im_start\|>|start_header_id\|>)?assistant",
    re.IGNORECASE | re.DOTALL,
)


def _renames(
    columns: Collection[str], pairs: Sequence[tuple[str, str]], targets: tuple[str, str]
) -> dict[str, str]:
    lower = {column.strip().lower(): column for column in columns}
    named = {**lower, **{name: name for name in lower if name in columns}}
    for pair in pairs:
        found = [named.get(name) for name in pair]
        renamed = {c: t for c, t in zip(found, targets, strict=True) if c != t}
        if None in found or any(target in columns for target in renamed.values()):
            continue
        if targets[0] == "chosen" and "prompt" not in columns:
            prompt = next(
                (named[n] for n in _PROMPTS if n in named and named[n] not in found), None
            )
            if prompt:
                renamed[prompt] = "prompt"
        return renamed
    return {}


def inferred_columns(columns: Collection[str], prefer: str | None) -> dict[str, str]:
    native = [found.name for found in _fitting(frozenset(columns))]
    if "preference" in native and prefer in (None, "grpo", *SHAPES["preference"]):
        return _renames(columns, _PREFERENCES[:1], ("chosen", "rejected"))
    if native and (native != ["prompt-only"] or prefer == "grpo"):
        return {}
    answers = _renames(columns, _QUESTIONS_AND_ANSWERS, ("prompt", "completion"))
    if prefer == "grpo":
        answers = {column: name for column, name in answers.items() if name == "prompt"}
    preferences = _renames(columns, _PREFERENCES, ("chosen", "rejected"))
    return answers or preferences if prefer in ("sft", "distill") else preferences or answers


def usual_names(row: Mapping[str, Any], inferred: Mapping[str, str]) -> dict[str, Any]:
    named = {inferred.get(column, column): value for column, value in row.items()}
    asked, *answers = map(named.get, ("prompt", "chosen", "rejected"))
    if asked and "prompt" in inferred.values() and all(isinstance(a, str) for a in answers):
        shared = os.path.commonprefix(answers)
        repeated = rf"(?:^|[:\n])\s*{re.escape(str(asked).strip())}"
        if _ANSWERING.search(shared) or re.search(repeated, shared):
            del named["prompt"]
    return named


def parse_columns(text: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for pair in text.split(","):
        source, _, target = (part.strip() for part in pair.partition("="))
        if not source or not target:
            raise DataRefusal(
                f"--columns {text!r}: write YOUR_COLUMN=NAME, separated by commas, such as "
                "question=prompt,answer=completion"
            )
        if source in mapping:
            raise DataRefusal(f"--columns {text!r}: {source!r} is named twice")
        mapping[source] = target
    return mapping


_ANSWERS = {
    "prompt-completion": ("completion",),
    "preference": ("chosen", "rejected"),
    "unpaired-preference": ("completion",),
    "prompt-only": (),
}


def is_chat(turns: Any) -> bool:
    return (
        isinstance(turns, list)
        and bool(turns)
        and all(isinstance(t, dict) and "role" in t for t in turns)
    )


def _prompt(row: Mapping[str, Any]) -> dict[str, Any]:
    prompt = row["prompt"]
    ctx = row.get("input")
    return {"prompt": f"{prompt}\n\n{ctx}" if isinstance(prompt, str) and ctx else prompt}


def conversational(row: dict[str, Any], shape: str) -> dict[str, Any]:
    if shape in ("text", "messages", "tasks"):
        return row
    if shape not in _ANSWERS:
        raise DataRefusal(
            f"System prompts do not apply to {shape} rows. For embedding and reranker training, "
            "use --query-prefix and --document-prefix."
        )
    out = dict(row)
    for key in ("prompt", *_ANSWERS[shape]):
        if isinstance(row.get(key), str):
            out[key] = [{"role": "user" if key == "prompt" else "assistant", "content": row[key]}]
    return out


def after_system(system: Any, turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not system or [turn.get("role") for turn in turns[:1]] == ["system"]:
        return turns
    return [{"role": "system", "content": system}, *turns]


def _prompt_in_answers(row: Mapping[str, Any]) -> bool:
    if not isinstance(row.get("prompt"), str):
        return row.get("prompt") is None
    chosen = row["chosen"]
    turns = chosen if isinstance(chosen, list) and is_chat(chosen[:1]) else []
    before = itertools.takewhile(lambda turn: turn.get("role") != "assistant", turns)
    return any(turn.get("role") == "user" for turn in before)


def _preference(row: Mapping[str, Any], where: str) -> dict[str, Any]:
    chosen = row["chosen"]
    rejected = row["rejected"]
    if not _prompt_in_answers(row):
        return {**_prompt(row), "chosen": chosen, "rejected": rejected}
    shared = min(len(chosen), len(rejected))
    cut = next((i for i in range(shared) if chosen[i] != rejected[i]), None)
    if cut is None:
        cut = max(shared - 1, 0)
    elif cut and chosen[cut - 1] == " ":
        cut -= 1
    return {"prompt": chosen[:cut], "chosen": chosen[cut:], "rejected": rejected[cut:]}


def _unpaired(row: Mapping[str, Any], where: str) -> dict[str, Any]:
    label = {"true": True, "false": False}.get(str(row["label"]).lower())
    if label is None:
        raise DataRefusal(f"{where}'s label is {row['label']!r}, not true/false")
    return {**_prompt(row), "completion": row["completion"], "label": label}


def _decision(row: Mapping[str, Any], where: str) -> dict[str, Any]:
    expected = row["expected_output"]
    if not isinstance(expected, Mapping) or not expected:
        raise DataRefusal(f"{where}'s expected_output must map question names to labels")
    extras = {k: row[k] for k in _DECISION_EXTRAS if row.get(k) is not None}
    return {"state": row["state"], "expected_output": dict(expected), **extras}


def _router(row: Mapping[str, Any], where: str) -> dict[str, Any]:
    if not isinstance(row["scores"], Mapping):
        raise DataRefusal(f"{where}'s scores must map rubric or model names to numbers")
    if "messages" in row and not is_chat(row["messages"]):
        raise DataRefusal(f"{where}'s messages is not a list of turns with a role and content")
    asked = {"messages": row["messages"]} if "messages" in row else _prompt(row)
    extras = {k: row[k] for k in _ROUTER_EXTRAS if row.get(k) is not None}
    return {**asked, "scores": dict(row["scores"]), **extras}


def _looks_routed(row: Mapping[str, Any]) -> bool:
    scores = row.get("scores")
    values = scores.values() if isinstance(scores, Mapping) else ()
    numbers = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if not numbers:
        return False
    about = row["metadata"] if isinstance(row.get("metadata"), Mapping) else {}
    group, routing = (
        about.get(name) if row.get(name) is None else row[name] for name in ("group_id", "routing")
    )
    grouped = bool(group.strip()) if isinstance(group, str) else group is not None
    model = about.get("model") or row.get("model")
    named = isinstance(model, str) and bool(model.strip())
    costs = isinstance(row.get("costs"), Mapping) and row["costs"]
    return bool(grouped or costs or routing) or (len(numbers) >= 2 and not named)


def _parsed(text: Any, what: str) -> Any:
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except ValueError as exc:
        raise DataRefusal(f"{what} is not JSON: {exc}") from None


def _sharegpt(row: Mapping[str, Any], where: str) -> dict[str, Any]:
    def convert(turn: Any) -> dict[str, Any]:
        speaker = str(turn.get("from")).strip().lower() if isinstance(turn, dict) else None
        if speaker == "function_call":
            calls = _parsed(turn.get("value"), f"{where}'s a function_call turn")
            calls = calls if isinstance(calls, list) else [calls]
            if not all(isinstance(c, dict) and "name" in c for c in calls):
                raise DataRefusal(
                    f"{where}'s function_call turn is not a call; write it as "
                    '{"name": ..., "arguments": {...}}'
                )
            return {
                "role": "assistant",
                "tool_calls": [{"type": "function", "function": c} for c in calls],
            }
        if speaker not in _SHAREGPT_ROLES:
            known = sorted([*_SHAREGPT_ROLES, "function_call"])
            raise DataRefusal(f"{where} has a turn whose 'from' is not one of {known}: {turn!r}")
        return {"role": _SHAREGPT_ROLES[speaker], "content": turn.get("value")}

    said = row["conversations"]
    turns = after_system(
        row.get("system"), list(said) if is_chat(said) else [convert(t) for t in said]
    )
    if not row.get("tools"):
        return {"messages": turns}
    tools = _parsed(row["tools"], f"{where}'s tools")
    if not (isinstance(tools, list) and all(isinstance(t, dict) for t in tools)):
        raise DataRefusal(f"{where}'s tools is not a list of tool descriptions")
    wrapped = [
        t
        if t.get("type") == "function" and "function" in t
        else {"type": "function", "function": t}
        for t in tools
    ]
    return {"messages": turns, "tools": wrapped}


def _alpaca(row: Mapping[str, Any], where: str) -> dict[str, Any]:
    said = [{"role": "system", "content": row["system"]}] if row.get("system") else []
    for pair in row.get("history") or ():
        if not (isinstance(pair, list | tuple) and len(pair) == 2):
            raise DataRefusal(f"{where}'s history holds {pair!r}, not a [question, answer] pair")
        said += [{"role": "user", "content": pair[0]}, {"role": "assistant", "content": pair[1]}]
    ctx = row.get("input")
    asked = f"{row['instruction']}\n\n{ctx}" if ctx else row["instruction"]
    return {
        "messages": [
            *said,
            {"role": "user", "content": asked},
            {"role": "assistant", "content": row["output"]},
        ]
    }


def _retrieval(row: Mapping[str, Any], where: str) -> dict[str, Any]:
    asked = row["query"] if "query" in row else row["anchor"]
    out: dict[str, Any] = {"query": str(asked), "positive": str(row["positive"])}
    if row.get("negative") is not None:
        out["negative"] = str(row["negative"])
    many = row.get("negatives")
    if many is not None:
        out["negatives"] = list(many) if isinstance(many, (list, tuple)) else [str(many)]
    return out


def _scored(row: Mapping[str, Any], where: str) -> dict[str, Any]:
    given = row["label"] if row.get("label") is not None else row["score"]
    try:
        label = float(given)
    except (TypeError, ValueError):
        raise DataRefusal(f"{where}'s label/score is {given!r}, expected a finite number") from None
    if not math.isfinite(label):
        raise DataRefusal(f"{where}'s label/score must be finite, got {given!r}")
    query = row["query"] if "query" in row else row["sentence1"]
    document = row["document"] if "document" in row else row["sentence2"]
    return {"query": str(query), "document": str(document), "label": label}


@dataclass(frozen=True)
class Format:
    name: str
    shape: str
    needs: tuple[str, ...]
    also: tuple[str, ...]
    read: Callable[[Mapping[str, Any], str], dict[str, Any]]


_DECISION_EXTRAS = ("questions", "session_id", "metadata")
_ROUTER_EXTRAS = ("metadata", "metrics", "costs", "group_id", "session_id", "routing")
_NEGATIVES = ("negative", "negatives")
_ASKED = ("input", "tools")
FORMATS = (
    Format("preference", "preference", ("chosen", "rejected"), ("prompt", *_ASKED), _preference),
    Format("unpaired", "unpaired-preference", ("prompt", "completion", "label"), _ASKED, _unpaired),
    Format("decision", "decision", ("state", "expected_output"), _DECISION_EXTRAS, _decision),
    Format("router", "router-traces", ("messages", "scores"), _ROUTER_EXTRAS, _router),
    Format("router-prompt", "router-traces", ("prompt", "scores"), _ROUTER_EXTRAS, _router),
    Format("chat", "messages", ("messages",), ("tools",), lambda r, _: {"messages": r["messages"]}),
    Format("sharegpt", "messages", ("conversations",), ("system", "tools"), _sharegpt),
    Format(
        "dolly",
        "messages",
        ("instruction", "context", "response"),
        (),
        lambda r, _: {
            "messages": [
                {
                    "role": "user",
                    "content": f"{r['instruction']}\n\n{r['context']}"
                    if r["context"]
                    else r["instruction"],
                },
                {"role": "assistant", "content": r["response"]},
            ]
        },
    ),
    Format(
        "alpaca", "messages", ("instruction", "output"), ("input", "system", "history"), _alpaca
    ),
    Format(
        "prompt-completion",
        "prompt-completion",
        ("prompt", "completion"),
        _ASKED,
        lambda r, _: {**_prompt(r), "completion": r["completion"]},
    ),
    Format("prompt-only", "prompt-only", ("prompt",), ("input",), lambda r, _: _prompt(r)),
    Format("query", "retrieval-pairs", ("query", "positive"), _NEGATIVES, _retrieval),
    Format("anchor", "retrieval-pairs", ("anchor", "positive"), _NEGATIVES, _retrieval),
    Format("document-label", "scored-pairs", ("query", "document", "label"), ("score",), _scored),
    Format("document-score", "scored-pairs", ("query", "document", "score"), ("label",), _scored),
    Format(
        "sentence-score", "scored-pairs", ("sentence1", "sentence2", "score"), ("label",), _scored
    ),
    Format(
        "sentence-label", "scored-pairs", ("sentence1", "sentence2", "label"), ("score",), _scored
    ),
    Format("text", "text", ("text",), (), lambda r, _: {"text": r["text"]}),
)
_EXTRA_TARGETS = (
    "chat_template_kwargs",
    "answer",
    "check",
    "solution",
    "hint",
    "reference",
    "demonstration",
    *_IMAGE_COLUMNS,
)
TARGETS = tuple(
    dict.fromkeys(
        [
            *(c for f in FORMATS for c in (*f.needs, *f.also) if c not in ("costs", "routing")),
            *_EXTRA_TARGETS,
        ]
    )
)
_NOT_TEXT = frozenset(
    {"label", "tools", "history", "expected_output", "questions", "scores", "metadata", "metrics"}
    | {*_CONVERSATION, *_IMAGE_COLUMNS}
)
HOW_TO_NAME = (
    "for example --columns YOUR_PROMPT_COLUMN=prompt,YOUR_ANSWER_COLUMN=completion (your column "
    f"names on the left, and on the right one of {', '.join(TARGETS)}, or the column's own name; "
    "the mapping reads exactly the columns it names)"
)


def check_targets(columns: Mapping[str, str], path: Path | str) -> None:
    unknown = sorted(t for s, t in columns.items() if t not in (*TARGETS, s))
    if unknown:
        raise DataRefusal(
            f"{path}: {', '.join(unknown)} is not a name a column can take ({', '.join(TARGETS)})"
        )
    odd = sorted(f"{s}={t}" for s, t in columns.items() if "+" in s and t in _NOT_TEXT)
    if odd:
        raise DataRefusal(
            f"{path}: {', '.join(odd)} joins columns into a field that is not text; join them into "
            "one that is, such as prompt or completion"
        )
    targets = list(columns.values())
    twice = sorted({t for t in targets if targets.count(t) > 1})
    if twice:
        raise DataRefusal(f"{path}: two of your columns are named {', '.join(twice)}")


@functools.lru_cache(maxsize=256)
def _fitting(columns: frozenset[str]) -> tuple[Format, ...]:
    return tuple(found for found in FORMATS if columns.issuperset(found.needs))


def read_row(
    row: Mapping[str, Any], prefer: str | None, origin: Mapping[str, str], where: str
) -> tuple[str, dict[str, Any], set[str]]:
    fits = [
        found
        for found in _fitting(frozenset(row))
        if found.shape != "router-traces" or prefer == "router" or _looks_routed(row)
    ]
    if not fits:
        columns = sorted(origin[name] for name in row)
        raise DataRefusal(
            f"{where} has the columns {', '.join(columns)}, and Actuator cannot tell which holds "
            f"what. Name them with --columns, {HOW_TO_NAME}",
            columns=columns,
        )
    best = next((found for found in fits if prefer in SHAPES[found.shape]), fits[0])
    if best.name == "chat" and not is_chat(row["messages"]):
        turns = row["messages"]
        shared = (
            isinstance(turns, list)
            and bool(turns)
            and all(isinstance(t, dict) and {"from", "value"} <= t.keys() for t in turns)
        )
        col = origin["messages"]
        hint = (
            f" Its turns of from and value are ShareGPT's: read that column as ShareGPT with "
            f"--columns {col}=conversations"
            if shared
            else ""
        )
        raise DataRefusal(
            f"{where}'s {col} is not a list of turns with a role and content (TRL's chat form).{hint}"
        )
    out = best.read(row, where)
    if best.shape in _ANSWERS and any(isinstance(v, list) and is_chat(v[:1]) for v in out.values()):
        out = conversational(out, best.shape)
    used = {
        n for n in (*best.needs, *best.also, "chat_template_kwargs", *_IMAGE_COLUMNS) if n in row
    }
    if best.name == "preference" and _prompt_in_answers(row):
        used -= {"prompt", "input"}
    elif best.name != "alpaca" and not isinstance(row.get("prompt"), str):
        used.discard("input")
    if (
        best.name == "preference"
        and "prompt" in used
        and origin["prompt"] != "prompt"
        and "system" in row
    ):
        out = conversational(out, best.shape)
        out["prompt"] = after_system(row["system"], out["prompt"])
        used.add("system")
    if "tools" in used and row["tools"]:
        out.setdefault("tools", row["tools"])
    settings = _template_settings(row.get("chat_template_kwargs"), where)
    if settings:
        out["chat_template_kwargs"] = settings
    kept = used | out.keys() | _TRL_KEYS
    return best.shape, {**out, **{k: v for k, v in row.items() if k not in kept}}, used

"""Row format recognition, TRL normalization, chat_template_kwargs checks, validate, and preview."""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.data.rows.media import (
    _image,
    _image_entries,
    _image_sources,
    _imageless,
    _iter_raw,
    _joined_columns,
    _marked,
    _paired,
    _parts,
    _placed,
    _plain,
    _read,
    images_digest,
)
from actuator.data.rows.types import (
    _ANSWERS,
    _FORMATS,
    _IMAGE_COLUMNS,
    _SHAREGPT_ROLES,
    _TOOL_CALL,
    _TRL_KEYS,
    GOAL_KINDS,
    PER_ROW_CHAT_TEMPLATE_KWARGS_KINDS,
    RESERVED_CHAT_TEMPLATE_KWARGS,
    SHAPES,
    SPLIT_SCHEMA,
    TARGETS,
    DataRefusal,
    Validated,
    _checked_columns,
    auto_map_columns,
)

_CANONICAL_TRL_KEYS = (
    frozenset(("prompt", "completion")),
    frozenset(("prompt", "chosen", "rejected")),
    frozenset(("prompt", "completion", "label")),
    frozenset(("messages",)),
    frozenset(("text",)),
    frozenset(("prompt",)),
)


def _split_record(path: Path) -> dict[str, Any] | None:
    record = path.parent / "split.json"
    if path.name not in ("train.jsonl", "dev.jsonl", "unseen.jsonl") or not record.is_file():
        return None
    try:
        written = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(written, dict) or written.get("schema") != SPLIT_SCHEMA:
        return None
    return written if written.get("shape") in SHAPES else None


def split_parts(dataset: str | Path) -> dict[str, Path] | None:
    """Return ``train`` / ``dev`` / ``unseen`` paths beside a split's ``train.jsonl``, or ``None``."""
    path = Path(str(dataset)).expanduser()
    if path.name != "train.jsonl" or _split_record(path) is None:
        return None
    parts = {name: path.parent / f"{name}.jsonl" for name in ("train", "dev", "unseen")}
    if not parts["dev"].is_file():
        del parts["dev"]
    return parts if parts["train"].is_file() and parts["unseen"].is_file() else None


def supports_per_row_chat_template_kwargs(
    kind: str, *, engine: str | None = None, distill_on_policy: bool = False
) -> bool:
    """Return True iff training consumes per-row ``chat_template_kwargs`` for ``(kind, engine)``."""
    if str(engine or "").strip().lower() == "mlx":
        return False
    norm = str(kind or "").strip().lower().replace("-", "_")
    return (
        False
        if (norm == "distill" and distill_on_policy)
        else (norm in PER_ROW_CHAT_TEMPLATE_KWARGS_KINDS)
    )


def clean_chat_template_kwargs(raw: Any) -> dict[str, Any]:
    """Normalize a row's ``chat_template_kwargs`` with ``None`` values and reserved keys stripped."""
    if raw is None or raw == "":
        return {}
    parsed: Any = raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
    if isinstance(parsed, Mapping):
        return {
            str(k): v
            for k, v in parsed.items()
            if v is not None and str(k) not in RESERVED_CHAT_TEMPLATE_KWARGS
        }
    return {}


def _parse_chat_template_kwargs(raw: Any, path: Path, number: int) -> dict[str, Any] | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise DataRefusal(
                f"{path}: row {number}'s chat_template_kwargs is not valid JSON: {exc}",
                code="invalid_chat_template_kwargs",
            ) from None
        if not isinstance(parsed, Mapping):
            raise DataRefusal(
                (
                    f"{path}: row {number}'s chat_template_kwargs must be a JSON object, got "
                    f"{type(parsed).__name__}"
                ),
                code="invalid_chat_template_kwargs",
            )
    elif isinstance(raw, Mapping):
        parsed = raw
    else:
        raise DataRefusal(
            (
                f"{path}: row {number}'s chat_template_kwargs must be an object/mapping, got "
                f"{type(raw).__name__}"
            ),
            code="invalid_chat_template_kwargs",
        )
    reserved = sorted({str(k) for k in parsed} & RESERVED_CHAT_TEMPLATE_KWARGS)
    if reserved:
        raise DataRefusal(
            f"{path}: row {number}'s chat_template_kwargs sets reserved template argument(s) "
            f"{', '.join(repr(k) for k in reserved)}, which Actuator/TRL owns "
            f"(reserved: {', '.join(sorted(RESERVED_CHAT_TEMPLATE_KWARGS))})",
            code="invalid_chat_template_kwargs",
        )
    cleaned = {str(k): v for k, v in parsed.items() if v is not None}
    return cleaned or None


def validate_chat_template_kwargs_rows(
    rows: Sequence[Mapping[str, Any]], *, source: Path | str = "<dataset>"
) -> bool:
    """Validate per-row ``chat_template_kwargs`` key uniformity across a dataset."""
    src_path = Path(str(source))
    present: list[tuple[int, frozenset[str]]] = []
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping) or "chat_template_kwargs" not in row:
            continue
        raw_val = row.get("chat_template_kwargs")
        if raw_val in (None, "", {}):
            continue
        parsed = _parse_chat_template_kwargs(raw_val, src_path, idx)
        if parsed:
            present.append((idx, frozenset(parsed.keys())))
    if not present:
        return False
    first_idx, expected_keys = present[0]
    if len(present) < len(rows):
        present_indices = {idx for idx, _ in present}
        missing_idx = next(idx for idx in range(1, len(rows) + 1) if idx not in present_indices)
        raise DataRefusal(
            f"{source}: row {first_idx} sets chat_template_kwargs keys {sorted(expected_keys)}, "
            f"but row {missing_idx} omits chat_template_kwargs — every row in a dataset using "
            "chat_template_kwargs must declare the exact same set of keys so PyArrow struct "
            "null-padding cannot inject None values into chat templates",
            code="invalid_chat_template_kwargs",
        )
    for idx, row_keys in present[1:]:
        if row_keys != expected_keys:
            details = [
                *(
                    ["missing " + str(sorted(expected_keys - row_keys))]
                    if expected_keys - row_keys
                    else []
                ),
                *(
                    ["extra " + str(sorted(row_keys - expected_keys))]
                    if row_keys - expected_keys
                    else []
                ),
            ]
            raise DataRefusal(
                f"{source}: row {idx}'s chat_template_kwargs keys {sorted(row_keys)} do not match "
                f"row {first_idx}'s keys {sorted(expected_keys)} ({', '.join(details)}) — every "
                "row must declare the exact same set of chat_template_kwargs keys so PyArrow "
                "struct null-padding cannot inject None values into chat templates",
                code="invalid_chat_template_kwargs",
            )
    return True


def _looks_like_router_trace_row(row: Mapping[str, Any]) -> bool:
    scores = row.get("scores")
    if not isinstance(scores, Mapping) or not scores:
        return False
    numeric = [
        v
        for v in scores.values()
        if isinstance(v, (int, float, bool)) and (isinstance(v, bool) or math.isfinite(float(v)))
    ]
    if not numeric:
        return False
    meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    raw_gid = row.get("group_id") if row.get("group_id") is not None else meta.get("group_id")
    raw_routing = row.get("routing") if row.get("routing") is not None else meta.get("routing")
    if (
        (raw_gid is not None and (not isinstance(raw_gid, str) or bool(raw_gid.strip())))
        or (isinstance(row.get("costs"), Mapping) and bool(row.get("costs")))
        or (
            raw_routing is not None
            and (not isinstance(raw_routing, (str, Mapping, Sequence)) or bool(raw_routing))
        )
    ):
        return True
    row_model = meta.get("model") or row.get("model")
    return not (isinstance(row_model, str) and bool(row_model.strip())) and len(numeric) >= 2


def _role_turns(turns: Any) -> bool:
    return (
        isinstance(turns, list)
        and bool(turns)
        and all(isinstance(t, dict) and "role" in t for t in turns)
    )


def _joined(prompt: Any, context: Any) -> Any:
    return f"{prompt}\n\n{context}" if context else prompt


def _prompt(row: dict[str, Any]) -> Any:
    prompt = row["prompt"]
    return _joined(prompt, row.get("input")) if isinstance(prompt, str) else prompt


def _conversational(value: Any) -> bool:
    return (
        bool(value)
        and isinstance(value, list)
        and isinstance(value[0], dict)
        and ("role" in value[0])
    )


def _extract_prompt(chosen: Any, rejected: Any) -> dict[str, Any]:
    shared = min(len(chosen), len(rejected))
    first = next((at for at in range(shared) if chosen[at] != rejected[at]), None)
    cut = (
        max(shared - 1, 0) if first is None else (first - 1 if chosen[first - 1] == " " else first)
    )
    return {"prompt": chosen[:cut], "chosen": chosen[cut:], "rejected": rejected[cut:]}


def _json(text: Any, path: Path, number: int, what: str) -> Any:
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except ValueError as exc:
        raise DataRefusal(f"{path}: row {number}'s {what} is not JSON: {exc}") from None


def _sharegpt_turn(turn: Any, path: Path, number: int) -> dict[str, Any]:
    tag = turn.get("from") if isinstance(turn, dict) else None
    if tag == _TOOL_CALL:
        calls = _json(turn.get("value"), path, number, "a function_call turn")
        calls = calls if isinstance(calls, list) else [calls]
        if not all(isinstance(c, dict) and "name" in c for c in calls):
            raise DataRefusal(
                f"{path}: row {number}'s function_call turn is not a call: write it as "
                '{"name": ..., "arguments": {...}}, as LLaMA-Factory\'s sharegpt does'
            )
        return {
            "role": "assistant",
            "tool_calls": [{"type": "function", "function": c} for c in calls],
        }
    role = _SHAREGPT_ROLES.get(tag)
    if role is None:
        raise DataRefusal(
            f"{path}: row {number} has a turn whose 'from' is not one of "
            f"{sorted([*_SHAREGPT_ROLES, _TOOL_CALL])}: {turn!r}"
        )
    return {"role": role, "content": turn.get("value")}


def _sharegpt(row: dict[str, Any], path: Path, number: int) -> dict[str, Any]:
    conversations = row["conversations"]
    turns = (
        list(conversations)
        if _role_turns(conversations)
        else [_sharegpt_turn(t, path, number) for t in conversations]
    )
    if row.get("system") and not (turns and turns[0]["role"] == "system"):
        turns.insert(0, {"role": "system", "content": row["system"]})
    out: dict[str, Any] = {"messages": turns}
    tools = row.get("tools")
    if tools:
        tools = _json(tools, path, number, "tools") if isinstance(tools, str) else tools
        if not (isinstance(tools, list) and all(isinstance(t, dict) for t in tools)):
            raise DataRefusal(f"{path}: row {number}'s tools is not a list of tool descriptions")
        out["tools"] = [
            t
            if t.get("type") == "function" and "function" in t
            else {"type": "function", "function": t}
            for t in tools
        ]
    return out


def _unknown(
    row: dict[str, Any],
    origin: Mapping[str, str],
    path: Path,
    number: int,
    source: Mapping[str, Any] | None,
) -> DataRefusal:
    names = (
        f"your column names on the left, and on the right one of {', '.join(TARGETS)}, or the "
        "column's own name; the mapping reads exactly the columns it names"
    )
    found = sorted(origin[k] for k in row)
    if source is not None:
        lacking = sorted(
            col
            for col in origin.values()
            if not any(n in source for n in _parts(col, list(source)))
        )
        if lacking:
            return DataRefusal(
                (
                    f"{path}: row {number} has no column {', '.join(lacking)} (its columns: "
                    f"{', '.join(sorted(source))})"
                )
            )
        named = ", ".join(f"{origin[k]} as {k}" if origin[k] != k else k for k in sorted(row))
        return DataRefusal(
            f"{path}: row {number}: --columns reads only {named}, and those make no format Actuator reads "
            "(each needs its own fields, for example prompt and completion, or messages). Name every column to "
            f"read, for example --columns YOUR_PROMPT_COLUMN=prompt,YOUR_ANSWER_COLUMN=completion ({names})",
            columns=found,
        )
    return DataRefusal(
        f"{path}: row {number} has the columns {', '.join(found)}, and Actuator cannot tell which holds what. "
        f"Name them with --columns, for example --columns YOUR_PROMPT_COLUMN=prompt,YOUR_ANSWER_COLUMN=completion ({names})",
        columns=found,
    )


def _map_format_body(
    name: str,
    row: dict[str, Any],
    read: set[str],
    path: Path,
    number: int,
    origin: Mapping[str, str],
) -> dict[str, Any]:
    if name == "decision":
        exp = row["expected_output"]
        if not isinstance(exp, Mapping) or not exp:
            raise DataRefusal(
                (
                    f"{path}: row {number}'s expected_output must be a non-empty object "
                    "mapping question names to labels"
                )
            )
        return {
            "state": row["state"],
            "expected_output": dict(exp),
            **{
                k: row[k] for k in ("questions", "session_id", "metadata") if row.get(k) is not None
            },
        }
    if name in ("router-traces", "router-traces-prompt"):
        scores = row["scores"]
        if not isinstance(scores, Mapping):
            raise DataRefusal(
                (
                    f"{path}: row {number}'s scores must be an object mapping rubric or model "
                    "names to numeric scores"
                )
            )
        if name == "router-traces":
            if not _role_turns(row["messages"]):
                raise DataRefusal(
                    (
                        f"{path}: row {number}'s messages is not a list of turns with a role "
                        "and content"
                    )
                )
            base: dict[str, Any] = {"messages": row["messages"], "scores": dict(scores)}
        else:
            base = {"prompt": _prompt(row), "scores": dict(scores)}
        return {
            **base,
            **{
                k: row[k]
                for k in ("metadata", "metrics", "costs", "group_id", "session_id", "routing")
                if row.get(k) is not None
            },
        }
    if name == "preference":
        if "prompt" in read and _conversational(row["prompt"]) != _conversational(row["chosen"]):
            read -= {"prompt", "input"}
        return (
            {"prompt": _prompt(row), "chosen": row["chosen"], "rejected": row["rejected"]}
            if "prompt" in read
            else _extract_prompt(row["chosen"], row["rejected"])
        )
    if name == "unpaired preference":
        label = row["label"]
        if isinstance(label, str) and label.lower() in ("true", "false"):
            label = label.lower() == "true"
        if not isinstance(label, bool):
            raise DataRefusal(f"{path}: row {number}'s label is {row['label']!r}, not true/false")
        return {"prompt": _prompt(row), "completion": row["completion"], "label": label}
    if name == "chat messages":
        turns = row["messages"]
        if not _role_turns(turns):
            col = origin["messages"]
            sg = (
                isinstance(turns, list)
                and bool(turns)
                and all(isinstance(t, dict) and {"from", "value"} <= set(t) for t in turns)
            )
            raise DataRefusal(
                (
                    f"{path}: row {number}'s {col} is not a list of turns with a role and "
                    "content (TRL's chat form)."
                )
                + (
                    (
                        " Its turns of from and value are ShareGPT's: read that column as "
                        f"ShareGPT with --columns {col}=conversations"
                    )
                    if sg
                    else ""
                )
            )
        return {"messages": turns, **({"tools": row["tools"]} if "tools" in row else {})}
    if name == "sharegpt":
        return _sharegpt(row, path, number)
    if name == "dolly":
        return {
            "messages": [
                {"role": "user", "content": _joined(row["instruction"], row["context"])},
                {"role": "assistant", "content": row["response"]},
            ]
        }
    if name == "alpaca":
        turns = [{"role": "system", "content": row["system"]}] if row.get("system") else []
        for pair in row.get("history") or ():
            if not (isinstance(pair, list | tuple) and len(pair) == 2):
                raise DataRefusal(
                    (
                        f"{path}: row {number}'s history holds {pair!r}; each earlier turn is "
                        "a [question, answer] pair"
                    )
                )
            turns.extend(
                ({"role": "user", "content": pair[0]}, {"role": "assistant", "content": pair[1]})
            )
        turns.extend(
            (
                {"role": "user", "content": _joined(row["instruction"], row.get("input"))},
                {"role": "assistant", "content": row["output"]},
            )
        )
        return {"messages": turns}
    if name == "prompt-completion":
        return {"prompt": _prompt(row), "completion": row["completion"]}
    if name == "prompt-only":
        return {"prompt": _prompt(row)}
    if name in ("retrieval-pairs", "anchor-positive"):
        out = {
            "query": str(row["query"] if "query" in row else row["anchor"]),
            "positive": str(row["positive"]),
        }
        if row.get("negative") is not None:
            out["negative"] = str(row["negative"])
        if row.get("negatives") is not None:
            neg = row["negatives"]
            out["negatives"] = list(neg) if isinstance(neg, (list, tuple)) else [str(neg)]
        return out
    if name in (
        "scored-query-doc",
        "scored-query-doc-score",
        "scored-sentences",
        "scored-sentences-label",
    ):
        q_val = row["query"] if "query" in row else row["sentence1"]
        d_val = row["document"] if "document" in row else row["sentence2"]
        raw_lbl = row["label"] if row.get("label") is not None else row["score"]
        try:
            lbl = float(raw_lbl)
        except (TypeError, ValueError):
            raise DataRefusal(
                f"{path}: row {number}'s label/score is {raw_lbl!r}, expected a finite number"
            ) from None
        if not math.isfinite(lbl):
            raise DataRefusal(f"{path}: row {number}'s label/score must be finite, got {raw_lbl!r}")
        return {"query": str(q_val), "document": str(d_val), "label": lbl}
    return {"text": row["text"]}


def _map(
    row: dict[str, Any],
    path: Path,
    number: int,
    prefer: str | None,
    origin: Mapping[str, str],
    source: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any], set[str]]:
    keys = set(row)
    found = [
        entry
        for entry in _FORMATS
        if entry[2] <= keys
        and (entry[1] != "router-traces" or prefer == "router" or _looks_like_router_trace_row(row))
    ]
    if not found:
        raise _unknown(row, origin, path, number, source)
    trains = [entry for entry in found if prefer in SHAPES[entry[1]]] if prefer else []
    name, shape, needed, also = trains[0] if trains else found[0]
    read = set(needed | (also & keys))
    out = _map_format_body(name, row, read, path, number, origin)
    if needed & {"prompt", "chosen"} and not ("prompt" in read and isinstance(row["prompt"], str)):
        read.discard("input")
    if "tools" in read and "tools" not in out:
        out["tools"] = row["tools"]
    if "chat_template_kwargs" in row:
        read.add("chat_template_kwargs")
        parsed_ctk = _parse_chat_template_kwargs(row["chat_template_kwargs"], path, number)
        if parsed_ctk:
            out["chat_template_kwargs"] = parsed_ctk
    rides = {k: v for k, v in row.items() if k not in read and k not in out and k not in _TRL_KEYS}
    return shape, {**out, **rides}, read


def conversational(row: dict[str, Any], shape: str) -> dict[str, Any]:
    """Convert text prompt/answers of ``row`` into TRL's conversational turn form."""
    if shape in ("text", "messages", "tasks"):
        return row
    if shape in ("retrieval-pairs", "scored-pairs"):
        raise DataRefusal(
            (
                f"System prompts do not apply to {shape} rows (embedding/reranker datasets "
                "use --query-prefix / --document-prefix instead)."
            )
        )
    if shape in ("decision", "router-traces"):
        raise DataRefusal(
            (
                f"System prompts do not apply to {shape} rows (specialist workflows format "
                "their own question or routing prompts directly)."
            )
        )
    if shape not in _ANSWERS:
        raise ValueError(f"{shape!r} is not one of the data step's shapes ({', '.join(SHAPES)})")
    out = dict(row)
    if isinstance(row.get("prompt"), str):
        out["prompt"] = [{"role": "user", "content": row["prompt"]}]
    for key in _ANSWERS[shape]:
        if isinstance(row.get(key), str):
            out[key] = [{"role": "assistant", "content": row[key]}]
    return out


def with_system_prompt(rows: Validated, text: str) -> Validated:
    """Prepend ``text`` as the system turn on every row that does not already declare one."""
    if rows.shape == "text":
        raise DataRefusal(
            (
                f"{rows.path}: holds plain text, which has no turns for a system prompt to "
                "frame; give prompts with answers or conversations, or leave out the system "
                "prompt"
            )
        )
    if rows.shape == "tasks":
        raise DataRefusal(
            (
                f"{rows.path}: is a task set, whose instructions are its tasks' own, so there "
                "are no turns here for a system prompt to frame; leave out the system prompt"
            )
        )
    field_name = "messages" if rows.shape == "messages" else "prompt"
    system = {"role": "system", "content": text}
    out = []
    for row in rows.rows:
        row = conversational(row, rows.shape)
        turns = list(row[field_name])
        if not (turns and turns[0].get("role") == "system"):
            turns.insert(0, system)
        out.append({**row, field_name: turns})
    return replace(rows, rows=out)


def prompted(rows: Validated) -> Validated:
    """Ensure rows carry a ``prompt`` column for on-policy distillation."""
    if rows.shape in ("prompt-completion", "prompt-only"):
        return rows
    if rows.shape != "messages":
        raise DataRefusal(
            (
                f"{rows.path}: holds {rows.shape} rows, and distillation on the student's own "
                "answers needs a prompt in each example for the student to answer; give "
                "prompts (with or without answers) or conversations"
            )
        )
    out = []
    for number, row in enumerate(rows.rows, start=1):
        turns = list(row["messages"])
        last = next(
            (i for i in range(len(turns) - 1, -1, -1) if turns[i].get("role") == "assistant"), None
        )
        if not last:
            raise DataRefusal(
                (
                    f"{rows.path}: example {number} has no assistant reply after a question, "
                    "so there is nothing for the student to answer; every conversation needs "
                    "at least one question and its reply"
                )
            )
        out.append(
            {
                **{k: v for k, v in row.items() if k != "messages"},
                "prompt": turns[:last],
                "completion": [turns[last]],
            }
        )
    return replace(rows, shape="prompt-completion", rows=out)


def _validated(
    path: Path,
    digest: str,
    raw: list[Any],
    kind: str | None,
    columns: Mapping[str, str] | None,
    prefer: str | None = None,
    *,
    base: Path | None = None,
) -> Validated:
    if not raw:
        raise DataRefusal(f"{path}: contains no rows")
    rename = _checked_columns(columns or {}, path)
    found = list(dict.fromkeys(k for r in raw if isinstance(r, dict) for k in r))
    auto_mapped: dict[str, str] = {}
    parts: dict[str, list[str]] = {}
    if rename:
        parts = {src: _parts(src, found) for src in rename}
        missing = [n for src in rename for n in parts[src] if n not in found]
        if missing:
            raise DataRefusal(
                f"{path}: has no column {', '.join(missing)} (its columns: {', '.join(found)})"
            )
    else:
        native = [e for e in _FORMATS if e[2] <= set(found)]
        eff = prefer or kind
        if not native or (len(native) == 1 and native[0][0] == "prompt-only" and eff != "grpo"):
            auto_mapped = auto_map_columns(found, prefer=eff)

    shape = None
    rows = []
    unused = {}
    fields = {}
    pictured = {}
    digests: list[tuple[str, ...]] = []
    for number, row in enumerate(raw, start=1):
        if not isinstance(row, dict):
            raise DataRefusal(f"{path}: row {number} is not a record of named fields")
        row = _plain(row)
        if rename:
            order = list(row)
            present = sorted(
                ((s, ns) for s, ns in parts.items() if any(n in row for n in ns)),
                key=lambda it: min(order.index(n) for n in it[1] if n in row),
            )
            read = {rename[s]: _joined_columns(row, ns, path, number, s) for s, ns in present}
            origin = {dst: src for src, dst in rename.items()}
        elif auto_mapped:
            read = {auto_mapped.get(k, k): v for k, v in row.items()}
            origin = {auto_mapped.get(k, k): k for k in row}
        else:
            read = row
            origin = {k: k for k in row}

        blank: set[str] = set()
        if "tools" in read and not read["tools"]:
            blank.add(origin["tools"])
            read = {k: v for k, v in read.items() if k != "tools"}
        if "chat_template_kwargs" in read and read["chat_template_kwargs"] in (None, "", {}):
            blank.add(origin["chat_template_kwargs"])
            read = {k: v for k, v in read.items() if k != "chat_template_kwargs"}

        row_shape, mapped, used = _map(
            read, path, number, prefer or kind, origin, row if rename else None
        )
        fields.update((t, origin[t]) for t in read if t in used)
        taken = {n for t in used for n in parts.get(origin[t], [origin[t]])} | blank
        unused.update(dict.fromkeys(k for k in row if k not in taken))
        if shape is not None and row_shape != shape:
            raise DataRefusal(
                (
                    f"{path}: row {number} is {row_shape} and the rows before it are {shape}; "
                    "one file trains one method, so split the file"
                )
            )
        shape = row_shape
        entries = _image_entries(read, path, number)
        pictured.update((k, origin[k]) for k in _IMAGE_COLUMNS if k in read)
        if entries:
            _placed(mapped, row_shape, len(entries), path, number)
            files = [_image(e, base, path, number, at) for at, e in enumerate(entries, 1)]
            mapped["images"] = [f for f, _ in files]
            digests.append(tuple(sha for _, sha in files))
        else:
            digests.append(())
        rows.append(mapped)

    validate_chat_template_kwargs_rows(rows, source=path)
    pictures = sum(1 for d in digests if d)
    if pictures and shape == "text" and not _marked(rows, digests, path):
        shape = "prompt-completion"
        rows = [_paired(r, len(shas)) for r, shas in zip(rows, digests, strict=True)]
        for number, (mapped, shas) in enumerate(zip(rows, digests, strict=True), start=1):
            if shas:
                _placed(mapped, shape, len(shas), path, number)
    if pictures:
        rows = [conversational(r, shape) for r in rows]
        for number, mapped in enumerate(rows, start=1):
            if "images" not in mapped:
                _placed(mapped, shape, 0, path, number)
                mapped["images"] = []
        fields.update(pictured)
        unused = {k: None for k in unused if k not in pictured.values()}
    if kind is not None and kind not in SHAPES[shape]:
        unread = f"; not trained on: {', '.join(unused)}" if unused else ""
        raise DataRefusal(
            (
                f"{path}: its rows are {shape}, which {list(SHAPES[shape])} train on, not "
                f"{kind!r}{unread}. Name the columns to read with --columns"
            )
        )
    return Validated(
        path,
        digest,
        shape,
        rows,
        tuple(unused),
        fields,
        images=pictures,
        content=images_digest(digests) if pictures else None,
        digests=tuple(digests) if pictures else (),
        auto_mapped=auto_mapped,
    )


def validate(
    path: str | Path,
    kind: str | None = None,
    *,
    columns: Mapping[str, str] | None = None,
    prefer: str | None = None,
    check_quality: bool = True,
) -> Validated:
    """Read, validate, and normalize a dataset file or written split part."""
    path = Path(path)
    keys = _image_sources(columns)
    digest, raw = _read(path, keys)
    record = _split_record(path) if not columns else None
    if record is None:
        rows = _validated(path, digest, raw, kind, columns, prefer, base=path.parent)
        result = (
            replace(rows, tables=((path.resolve(), keys),))
            if (rows.images and path.suffix.lower() == ".parquet")
            else rows
        )
    else:
        shape = record["shape"]
        if not raw and record.get(path.stem) == []:
            raise DataRefusal(
                (
                    f"{path}: holds no examples, since the run that wrote this split held "
                    "none back for it; name a file that holds examples"
                )
            )
        if not all(isinstance(r, dict) for r in raw) or not raw:
            raise DataRefusal(f"{path}: a split part whose rows are not the records it wrote")
        if kind is not None and kind not in SHAPES[shape]:
            raise DataRefusal(
                f"{path}: its rows are {shape}, which {list(SHAPES[shape])} train on, not {kind!r}"
            )
        result = Validated(
            Path(record["source"]["path"]) if shape == "tasks" else path,
            digest,
            shape,
            raw,
            tuple(record.get("unused_columns", ())),
            images=record.get("images", 0),
            tasks=record.get("tasks"),
            content=record.get("content"),
            digests=tuple(tuple(Path(f).stem for f in r.get("images") or ()) for r in raw)
            if record.get("images")
            else (),
        )
    if check_quality and result.rows:
        from actuator.data.quality import quality_report

        result = replace(
            result,
            quality=quality_report(result.rows, check_near_duplicates=len(result.rows) <= 5000),
        )
    return result


def rows_as_trained(path: str | Path, kind: str | None) -> tuple[list[Any], bool]:
    """Return ``(rows, has_images)`` cached by ``(path, mtime, size, kind)``."""
    stat = Path(path).stat()
    return _rows_as_trained(str(path), stat.st_mtime_ns, stat.st_size, kind)


@functools.lru_cache(maxsize=1)
def _rows_as_trained(
    file: str, _changed: int, _size: int, kind: str | None
) -> tuple[list[Any], bool]:
    from actuator.eval.heldout import MIN_SPLIT_ROWS

    path = Path(file)
    try:
        read = validate(path, prefer=kind)
    except DataRefusal as exc:
        if exc.code == "invalid_chat_template_kwargs":
            raise
        raw = _read(path, frozenset())[1]
        if not raw:
            raise
        return raw, any(isinstance(r, dict) and ({"image", "images"} & r.keys()) for r in raw)
    if read.tables:
        raise DataRefusal(
            f"{path}: holds its images inside the file, and a run reads such images from the split it writes "
            f"to hold examples back for its check. Train with the check (leave out --no-eval) on {MIN_SPLIT_ROWS} "
            "or more examples, or give each image as an image file's path"
        )
    return read.rows, read.images > 0


def iter_rows_as_trained(path: str | Path, kind: str | None) -> Iterator[Any]:
    """Stream rows lazily in the form ``kind`` trains, matching :func:`rows_as_trained`."""
    target = Path(path)
    if _split_record(target) is not None:
        try:
            with target.open("r", encoding="utf-8-sig", newline="\n") as stream:
                for raw_line in stream:
                    line = raw_line.rstrip("\r\n")
                    if line.strip():
                        yield json.loads(line)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise DataRefusal(f"{target}: cannot be read as JSON Lines: {exc}") from None
        return
    for number, row in enumerate(_iter_raw(target), start=1):
        if not isinstance(row, dict):
            yield row
            continue
        if (
            row.keys() in _CANONICAL_TRL_KEYS
            and ("label" not in row or isinstance(row["label"], bool))
            and ("messages" not in row or _role_turns(row["messages"]))
            and (
                "chosen" not in row
                or _conversational(row["prompt"]) == _conversational(row["chosen"])
            )
        ):
            yield row
            continue
        try:
            rkeys = list(row)
            native = [e for e in _FORMATS if e[2] <= set(rkeys)]
            inferred = (
                auto_map_columns(rkeys, prefer=kind)
                if (
                    not native
                    or (len(native) == 1 and native[0][0] == "prompt-only" and kind != "grpo")
                )
                else {}
            )
            read_row = {inferred.get(k, k): v for k, v in row.items()} if inferred else row
            origin = {inferred.get(k, k): k for k in row} if inferred else {k: k for k in row}
            _, mapped, _ = _map(read_row, target, number, kind, origin)
            for col in _IMAGE_COLUMNS:
                if row.get(col) not in (None, "", []):
                    mapped[col] = row[col]
            yield mapped
        except DataRefusal:
            yield row


def preview(
    source: str | Path,
    *,
    columns: Mapping[str, str] | None = None,
    n: int = 5,
    method: str | None = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Preview what training would read from ``source`` (local file or Hub dataset)."""
    from actuator.data.rows.hub import hub_rows
    from actuator.recipes.pipeline import local_dataset_path

    keys = _image_sources(columns)
    local = local_dataset_path(str(source))
    path, (digest, raw) = (
        (Path(str(source)), hub_rows(str(source), columns=columns))
        if local is None
        else (local, _read(local, keys))
    )
    found = list(dict.fromkeys(k for r in raw if isinstance(r, dict) for k in r))
    count = max(n, 0)
    try:
        prefer = None if method in (None, "auto") else GOAL_KINDS.get(method, method)
        rows = _validated(
            path, digest, raw, None, columns, prefer, base=None if local is None else local.parent
        )
    except DataRefusal as exc:
        if not exc.columns:
            raise
        return {
            "shape": None,
            "methods": [],
            "columns": found,
            "rows": len(raw),
            "sample": [_imageless(_plain(r), keys) for r in raw[:count]],
            "read": {},
            "unused_columns": found,
            "images": sum(
                isinstance(r, dict) and any(r.get(k) not in (None, "", []) for k in keys)
                for r in raw
            ),
        }
    sample = rows.rows[:count]
    if tokenizer is not None:
        from actuator.adapters.trl.preview import masked_tokens

        sample = [masked_tokens(r, rows.shape, tokenizer, prefer) for r in sample]
    return {
        "shape": rows.shape,
        "methods": list(rows.methods),
        "columns": found,
        "rows": len(rows.rows),
        "sample": [_imageless(r, keys) for r in sample],
        "read": dict(rows.read),
        "unused_columns": list(rows.unused_columns),
        "images": rows.images,
        **({"auto_mapped": dict(rows.auto_mapped)} if rows.auto_mapped else {}),
    }

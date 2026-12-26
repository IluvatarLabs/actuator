# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Iluvatar Labs

"""Lossless YAML round-trip editing for ``steps:`` pipelines."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

import yaml

from actuator.errors import ActuatorRefusal

COMMENTS_POLICY = "leading_header_preserved"
_OFF = frozenset({"0", "false", "f", "n", "no", "off"})
_STEP_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}")
_KEY_ORDER = (
    "name",
    "run",
    "model",
    "budget",
    "calibration_data",
    "eval_data",
    "harness",
    "harness_versions",
    "acl_scope",
    "deliver",
    "report",
)
_EMPTY = {"candidates": [], "thresholds": {}, "pricing": {}}


def step_enabled(step_or_value: Any) -> bool:
    said = step_or_value.get("enabled") if isinstance(step_or_value, Mapping) else step_or_value
    if isinstance(said, str):
        return said.strip().lower() not in _OFF
    return not (isinstance(said, (int, float)) and said == 0)


def _named(step: Any) -> str:
    return str(step.get("id") or "").strip() if isinstance(step, Mapping) else ""


def extract_leading_comments(source: str) -> str:
    header = re.match(r"(?:[ \t]*(?:#.*)?(?:\n|$))*", source or "").group(0).rstrip()
    return f"{header}\n" if header else ""


def _map(raw: Mapping[str, Any], key: str) -> dict[str, Any]:
    val = raw.get(key)
    return dict(val) if isinstance(val, Mapping) else {}


def _text(raw: Mapping[str, Any], key: str) -> str:
    val = raw.get(key)
    return val.strip() if isinstance(val, str) else ""


def extract_pipeline_doc(raw: Mapping[str, Any]) -> dict[str, Any]:
    steps = raw.get("steps") if isinstance(raw.get("steps"), list) else ()
    out: dict[str, Any] = {
        "model": raw.get("model") if isinstance(raw.get("model"), str) else None,
        "harness": raw.get("harness") if isinstance(raw.get("harness"), str) else None,
        "harness_versions": {str(k): str(v) for k, v in _map(raw, "harness_versions").items()},
        "acl_scope": str(raw.get("acl_scope") or "org"),
        "deliver": raw.get("deliver") if isinstance(raw.get("deliver"), (str, Mapping)) else None,
        "steps": [
            {
                "id": str(s.get("id") or ""),
                "kind": str(s.get("kind") or ""),
                "enabled": step_enabled(s),
                "inputs": _map(s, "inputs"),
                "config": _map(s, "config"),
                **({"recipe": _map(s, "recipe")} if isinstance(s.get("recipe"), Mapping) else {}),
                **({"allow_degraded": True} if s.get("allow_degraded") is True else {}),
                **({"acl_scope": _text(s, "acl_scope")} if _text(s, "acl_scope") else {}),
            }
            for s in steps
            if isinstance(s, Mapping)
        ],
    }
    for key in ("run", "budget"):
        found = _map(raw, key)
        if found:
            out[key] = found
    report = _text(raw, "report")
    if report:
        out["report"] = report
    known = (*out, "run", "budget", "report")
    out.update({str(k): v for k, v in raw.items() if k not in known and v is not None})
    return copy.deepcopy(out)


class _PlainDumper(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


def _step_for_yaml(step: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"id": str(step.get("id") or ""), "kind": str(step.get("kind") or "")}
    if not step_enabled(step):
        out["enabled"] = False
    scope = _text(step, "acl_scope")
    if scope:
        out["acl_scope"] = scope
    if step.get("allow_degraded") is True:
        out["allow_degraded"] = True
    for name in ("inputs", "config"):
        kept = {
            str(k): v
            for k, v in _map(step, name).items()
            if v not in (None, "") and (name, v) != ("config", _EMPTY.get(k))
        }
        if kept:
            out[name] = kept
    recipe = _map(step, "recipe")
    if recipe:
        out["recipe"] = recipe
    return out


def serialize_pipeline_yaml(doc: Mapping[str, Any], *, leading_comments: str = "") -> str:
    kept = {k: v for k, v in doc.items() if v not in (None, "") and k not in ("steps", "source")}
    for key in ("harness_versions", "run", "budget"):
        if not kept.get(key, True):
            del kept[key]
    ordered = {k: kept.pop(k) for k in _KEY_ORDER if k in kept}
    ordered.update({str(k): v for k, v in kept.items()})
    steps = doc.get("steps") if isinstance(doc.get("steps"), list) else ()
    ordered["steps"] = [_step_for_yaml(s) for s in steps if isinstance(s, Mapping)]
    dumped = yaml.dump(ordered, Dumper=_PlainDumper, sort_keys=False, allow_unicode=True, width=120)
    return leading_comments + dumped


def _repoint(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if text.startswith(f"${old}"):
            rest, dot, artifact = text.removeprefix(f"${old}").partition(".")
            if not rest:
                return f"${new}{dot}{artifact}"
        return value
    if isinstance(value, list):
        return [_repoint(item, old, new) for item in value]
    if isinstance(value, Mapping):
        return {
            k: new
            if k == "from_step" and isinstance(v, str) and v.strip() == old
            else _repoint(v, old, new)
            for k, v in value.items()
        }
    return value


def rename_step(doc: dict[str, Any], old: str, new: str) -> dict[str, Any]:
    if not old or not new:
        raise ActuatorRefusal("Both old_id and new_id must be non-empty.")
    if not _STEP_ID.fullmatch(new):
        raise ActuatorRefusal(
            f"Step id {new!r} must start with a letter or digit and use only letters, digits, '.', '_', '-'."
        )
    names = {_named(step) for step in doc["steps"]}
    if old == new:
        return doc
    if old not in names:
        raise ActuatorRefusal(f"Step {old!r} not found in pipeline.")
    if new in names:
        raise ActuatorRefusal(f"Step id {new!r} already exists in pipeline.")
    for step in doc["steps"]:
        if _named(step) == old:
            step["id"] = new
        for name in ("inputs", "config", "recipe"):
            if step.get(name) is not None:
                step[name] = _repoint(step[name], old, new)
    deliver = doc.get("deliver")
    is_exact = isinstance(deliver, str) and deliver.strip() == old
    doc["deliver"] = new if is_exact else _repoint(deliver, old, new)
    return doc


def reorder_pipeline_doc(doc: Mapping[str, Any], order: Sequence[str]) -> dict[str, Any]:
    place = {name.strip(): at for at, name in reversed(list(enumerate(order)))}
    return {**doc, "steps": sorted(doc["steps"], key=lambda s: place.get(_named(s), len(order)))}


def _apply_op(doc: dict[str, Any], name: str, op: Mapping[str, Any]) -> dict[str, Any]:
    sid = _named(op)
    if name == "fix_order":
        from actuator.recipes.compat import check
        from actuator.recipes.stages import parse_pipeline_recipe

        order = check(parse_pipeline_recipe(doc), looks_up=False).canonical_order
        return reorder_pipeline_doc(doc, order) if order else doc
    if name == "reorder":
        if not isinstance(op.get("order"), list):
            raise ActuatorRefusal("reorder operation requires an 'order' list of step IDs.")
        return reorder_pipeline_doc(doc, [str(x) for x in op["order"]])
    if name == "set_top_level":
        if not isinstance(op.get("fields"), Mapping):
            raise ActuatorRefusal("set_top_level requires a 'fields' mapping.")
        fields = {str(k): v for k, v in op["fields"].items()}
        return {k: v for k, v in (doc | fields).items() if k not in fields or v is not None}
    if name == "add_step":
        if not isinstance(op.get("step"), Mapping):
            raise ActuatorRefusal("add_step requires a 'step' mapping.")
        step = dict(op["step"])
        steps = doc["steps"]
        base = str(step.get("id") or step.get("kind") or "").strip()
        cleaned = (
            re.sub(r"^[^a-zA-Z0-9]+", "", re.sub(r"[^a-zA-Z0-9._-]", "_", base))[:56] or "step"
        )
        names = {_named(s) for s in steps}
        for i in range(1, len(names) + 2):
            cand = cleaned if i == 1 else f"{cleaned}_{i}"
            if cand not in names:
                step["id"] = cand
                break
        at = op.get("index")
        steps.insert(at if isinstance(at, int) and 0 <= at <= len(steps) else len(steps), step)
        return doc
    if name == "update_step":
        if not sid or not isinstance(op.get("step"), Mapping):
            raise ActuatorRefusal("update_step requires 'id' and 'step' mapping.")
        return {**doc, "steps": [dict(op["step"]) if _named(s) == sid else s for s in doc["steps"]]}
    if name == "remove_step":
        return {**doc, "steps": [s for s in doc["steps"] if _named(s) != sid]}
    if name == "toggle_step":
        for step in doc["steps"]:
            if _named(step) == sid:
                step["enabled"] = bool(op.get("enabled", True))
        return doc
    if name == "rename_step":
        return rename_step(doc, _text(op, "old_id"), _text(op, "new_id"))
    raise ActuatorRefusal(f"Unsupported planner operation: {name!r}.")


def apply_pipeline_edits(
    source_yaml: str | None = None,
    *,
    doc: Mapping[str, Any] | None = None,
    operations: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    source = source_yaml if isinstance(source_yaml, str) else ""
    try:
        parsed = yaml.safe_load(source)
    except yaml.YAMLError as exc:
        if doc is None:
            raise ActuatorRefusal(f"Invalid YAML syntax: {exc}") from None
        parsed = None
    if doc is not None:
        items = parsed.items() if isinstance(parsed, Mapping) else ()
        working = {**{str(k): v for k, v in items if v is not None}, **extract_pipeline_doc(doc)}
    elif not source.strip():
        raise ActuatorRefusal("Provide source_yaml or doc for planner edits.")
    elif not isinstance(parsed, Mapping):
        raise ActuatorRefusal("Pipeline YAML must be a top-level mapping.")
    else:
        working = extract_pipeline_doc(parsed)
    for op in operations or ():
        if isinstance(op, Mapping):
            working = _apply_op(working, _text(op, "op").lower(), copy.deepcopy(op))
    return {
        "yaml": serialize_pipeline_yaml(working, leading_comments=extract_leading_comments(source)),
        "pipeline": extract_pipeline_doc(working),
        "comments_policy": COMMENTS_POLICY,
    }

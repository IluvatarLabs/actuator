# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Iluvatar Labs

"""Lossless full-document YAML round-trip, ``Fix Order``, and ``$id.artifact`` rename helpers.

Preserves every top-level key (critically ``budget.max_cost_usd``, ``run``, ``model``,
``deliver``, ``calibration_data``, ``eval_data``, ``report``), disabled steps
(``enabled: false``), explicit-vs-omitted step keys, and leading YAML header comments.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import yaml

from actuator.errors import ActuatorRefusal

COMMENTS_POLICY = "leading_header_preserved"

_FALSEY_BOOL_STRINGS: frozenset[str] = frozenset({"0", "false", "f", "n", "no", "off"})
_STEP_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_STEP_ID_BAD_CHAR = re.compile(r"[^a-zA-Z0-9._-]")
_TOP_KEY_ORDER: tuple[str, ...] = (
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
_OMIT_EMPTY_ARRAYS: frozenset[str] = frozenset({"candidates"})
_OMIT_EMPTY_OBJECTS: frozenset[str] = frozenset({"thresholds", "pricing"})


def step_enabled(step_or_val: Any) -> bool:
    """Normalize a raw step mapping (or raw ``enabled`` value) matching Pydantic v2 coercion."""
    raw = step_or_val.get("enabled", True) if isinstance(step_or_val, Mapping) else step_or_val
    if raw is None:
        return True
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw == 0:
        return False
    return not (isinstance(raw, str) and raw.strip().lower() in _FALSEY_BOOL_STRINGS)


def normalize_steps_enabled(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of ``doc`` with every step's ``enabled`` normalized to bool."""
    raw_steps = doc.get("steps")
    if not isinstance(raw_steps, list):
        return dict(doc)
    return {
        **doc,
        "steps": [
            ({**s, "enabled": step_enabled(s)} if isinstance(s, Mapping) else s) for s in raw_steps
        ],
    }


def unique_step_id(base: str, existing: Iterable[str]) -> str:
    """Generate a valid unique step ID matching ``^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$``."""
    taken = set(existing)
    cleaned = (
        re.sub(r"^[^a-zA-Z0-9]+", "", _STEP_ID_BAD_CHAR.sub("_", str(base or "").strip()))[:56]
        or "step"
    )
    if cleaned not in taken:
        return cleaned
    for idx in range(2, 10000):
        cand = f"{cleaned}_{idx}"
        if cand not in taken:
            return cand
    raise ActuatorRefusal(f"Could not allocate unique step id from {base!r}.")


def extract_leading_comments(raw_yaml: str) -> str:
    """Capture leading ``#`` comment lines and adjacent blank lines before the first YAML key."""
    if not isinstance(raw_yaml, str) or not raw_yaml:
        return ""
    header: list[str] = []
    saw_comment = False
    for line in raw_yaml.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            header.append(line)
            saw_comment = True
        elif not stripped:
            header.append(line)
        else:
            break
    if not saw_comment:
        return ""
    while header and not header[-1].strip():
        header.pop()
    return "\n".join(header) + "\n"


def extract_pipeline_doc(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Extract structured ``steps:`` pipeline payload preserving the full source document."""
    steps_out: list[dict[str, Any]] = []
    raw_steps = raw.get("steps")
    if isinstance(raw_steps, list):
        for item in raw_steps:
            if not isinstance(item, Mapping):
                continue
            step_dict: dict[str, Any] = {
                "id": str(item.get("id") or ""),
                "kind": str(item.get("kind") or ""),
                "enabled": step_enabled(item),
                "inputs": copy.deepcopy(dict(item["inputs"]))
                if isinstance(item.get("inputs"), Mapping)
                else {},
                "config": copy.deepcopy(dict(item["config"]))
                if isinstance(item.get("config"), Mapping)
                else {},
            }
            if isinstance(item.get("recipe"), Mapping):
                step_dict["recipe"] = copy.deepcopy(dict(item["recipe"]))
            if item.get("allow_degraded") is True:
                step_dict["allow_degraded"] = True
            if isinstance(item.get("acl_scope"), str) and item["acl_scope"].strip():
                step_dict["acl_scope"] = item["acl_scope"].strip()
            steps_out.append(step_dict)

    raw_hv = raw.get("harness_versions")
    harness_versions = (
        {str(k): str(v) for k, v in raw_hv.items()}
        if isinstance(raw_hv, Mapping) and raw_hv
        else {}
    )
    deliver_val = raw.get("deliver")
    if isinstance(deliver_val, Mapping):
        deliver_out: Any = copy.deepcopy(dict(deliver_val))
    elif isinstance(deliver_val, str):
        deliver_out = deliver_val
    else:
        deliver_out = None

    out: dict[str, Any] = {
        "model": raw.get("model") if isinstance(raw.get("model"), str) else None,
        "harness": raw.get("harness") if isinstance(raw.get("harness"), str) else None,
        "harness_versions": harness_versions,
        "acl_scope": str(raw.get("acl_scope") or "org"),
        "deliver": deliver_out,
        "steps": steps_out,
    }
    raw_run = raw.get("run")
    raw_report = raw.get("report")
    raw_budget = raw.get("budget")
    if isinstance(raw_run, Mapping) and raw_run:
        out["run"] = copy.deepcopy(dict(raw_run))
    if isinstance(raw_report, str) and raw_report.strip():
        out["report"] = raw_report.strip()
    elif isinstance(raw_report, Mapping) and raw_report:
        out["report"] = copy.deepcopy(dict(raw_report))
    if isinstance(raw_budget, Mapping) and raw_budget:
        out["budget"] = copy.deepcopy(dict(raw_budget))

    handled = {
        "steps",
        "model",
        "harness",
        "harness_versions",
        "acl_scope",
        "deliver",
        "run",
        "report",
        "budget",
    }
    for key, val in raw.items():
        if key not in handled and val is not None:
            out[str(key)] = copy.deepcopy(val)
    return out


def _clean_step_for_dump(step: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"id": str(step.get("id") or ""), "kind": str(step.get("kind") or "")}
    if step.get("enabled") is False or not step_enabled(step):
        out["enabled"] = False
    if isinstance(step.get("acl_scope"), str) and step["acl_scope"].strip():
        out["acl_scope"] = step["acl_scope"].strip()
    if step.get("allow_degraded") is True:
        out["allow_degraded"] = True
    raw_inputs = step.get("inputs")
    if isinstance(raw_inputs, Mapping):
        cleaned_in = {
            str(k): copy.deepcopy(v) for k, v in raw_inputs.items() if v is not None and v != ""
        }
        if cleaned_in:
            out["inputs"] = cleaned_in
    raw_cfg = step.get("config")
    if isinstance(raw_cfg, Mapping):
        cleaned_cfg: dict[str, Any] = {}
        for k, v in raw_cfg.items():
            if v is None or v == "":
                continue
            if isinstance(v, list) and not v and k in _OMIT_EMPTY_ARRAYS:
                continue
            if isinstance(v, Mapping) and not v and k in _OMIT_EMPTY_OBJECTS:
                continue
            cleaned_cfg[str(k)] = copy.deepcopy(v)
        if cleaned_cfg:
            out["config"] = cleaned_cfg
    raw_recipe = step.get("recipe")
    if isinstance(raw_recipe, Mapping) and raw_recipe:
        out["recipe"] = copy.deepcopy(dict(raw_recipe))
    return out


def serialize_pipeline_yaml(doc: Mapping[str, Any], *, leading_comments: str = "") -> str:
    """Serialize a structured ``steps:`` document deterministically, preserving full top-level state."""
    ordered: dict[str, Any] = {}
    for key in _TOP_KEY_ORDER:
        val = doc.get(key)
        if val is None or val == "":
            continue
        if key == "harness_versions" and isinstance(val, Mapping) and not val:
            continue
        if key in ("run", "budget") and isinstance(val, Mapping) and not val:
            continue
        ordered[key] = copy.deepcopy(val)
    seen = set(_TOP_KEY_ORDER) | {"steps", "source"}
    for key, val in doc.items():
        if key not in seen and val is not None and val != "":
            ordered[str(key)] = copy.deepcopy(val)
    raw_steps = doc.get("steps")
    ordered["steps"] = [
        _clean_step_for_dump(s)
        for s in (raw_steps if isinstance(raw_steps, list) else [])
        if isinstance(s, Mapping)
    ]
    dumped = yaml.safe_dump(ordered, sort_keys=False, allow_unicode=True, width=120)
    prefix = leading_comments if leading_comments else ""
    if prefix and not prefix.endswith("\n"):
        prefix += "\n"
    return f"{prefix}{dumped}"


def _rewrite_ref_string(value: str, old_id: str, new_id: str) -> str:
    stripped = value.strip()
    if stripped == f"${old_id}":
        return f"${new_id}"
    prefix = f"${old_id}."
    if stripped.startswith(prefix):
        return f"${new_id}.{stripped[len(prefix) :]}"
    return value


def _rewrite_refs_recursive(obj: Any, old_id: str, new_id: str) -> Any:
    if isinstance(obj, str):
        return _rewrite_ref_string(obj, old_id, new_id)
    if isinstance(obj, list):
        return [_rewrite_refs_recursive(item, old_id, new_id) for item in obj]
    if isinstance(obj, Mapping):
        updated: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "from_step" and isinstance(v, str) and v.strip() == old_id:
                updated[k] = new_id
            else:
                updated[k] = _rewrite_refs_recursive(v, old_id, new_id)
        return updated
    return obj


def rename_step_id(doc: Mapping[str, Any], old_id: str, new_id: str) -> dict[str, Any]:
    """Rename a step ID and deterministically rewrite every ``$id[.artifact]`` and ``deliver`` ref."""
    old_clean = str(old_id or "").strip()
    new_clean = str(new_id or "").strip()
    if not old_clean or not new_clean:
        raise ActuatorRefusal("Both old_id and new_id must be non-empty.")
    if not _STEP_ID_RE.fullmatch(new_clean):
        raise ActuatorRefusal(
            (
                f"Step id {new_clean!r} must start with a letter or digit and use only "
                "letters, digits, '.', '_', '-'."
            )
        )
    out = copy.deepcopy(dict(doc))
    steps = out.get("steps")
    if not isinstance(steps, list):
        raise ActuatorRefusal("Pipeline document has no 'steps' list.")
    if old_clean == new_clean:
        return out
    existing_ids = {str(s.get("id") or "").strip() for s in steps if isinstance(s, Mapping)}
    if old_clean not in existing_ids:
        raise ActuatorRefusal(f"Step {old_clean!r} not found in pipeline.")
    if new_clean in existing_ids:
        raise ActuatorRefusal(f"Step id {new_clean!r} already exists in pipeline.")

    new_steps: list[Any] = []
    for step in steps:
        if not isinstance(step, Mapping):
            new_steps.append(step)
            continue
        item = dict(step)
        if str(item.get("id") or "").strip() == old_clean:
            item["id"] = new_clean
        for sec in ("inputs", "config", "recipe"):
            if sec in item and item[sec] is not None:
                item[sec] = _rewrite_refs_recursive(item[sec], old_clean, new_clean)
        new_steps.append(item)
    out["steps"] = new_steps

    deliver = out.get("deliver")
    if isinstance(deliver, str):
        d_clean = deliver.strip()
        if d_clean == old_clean:
            out["deliver"] = new_clean
        else:
            out["deliver"] = _rewrite_ref_string(deliver, old_clean, new_clean)
    elif isinstance(deliver, Mapping):
        out["deliver"] = _rewrite_refs_recursive(deliver, old_clean, new_clean)
    return out


def reorder_pipeline_doc(doc: Mapping[str, Any], new_order: Sequence[str]) -> dict[str, Any]:
    """Reorder ``doc['steps']`` according to ``new_order``, preserving all other keys & disabled steps."""
    out = copy.deepcopy(dict(doc))
    steps = out.get("steps")
    if not isinstance(steps, list):
        return out
    by_id = {str(s.get("id") or "").strip(): s for s in steps if isinstance(s, Mapping)}
    ordered: list[Any] = []
    seen: set[str] = set()
    for sid in new_order:
        key = str(sid or "").strip()
        if key in by_id and key not in seen:
            ordered.append(by_id[key])
            seen.add(key)
    for step in steps:
        sid = str(step.get("id") or "").strip() if isinstance(step, Mapping) else ""
        if not sid or sid not in seen:
            ordered.append(step)
            if sid:
                seen.add(sid)
    out["steps"] = ordered
    return out


def _apply_one_operation(doc: dict[str, Any], op: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(op.get("op") or "").strip().lower()
    if kind == "rename_step":
        return rename_step_id(doc, str(op.get("old_id") or ""), str(op.get("new_id") or ""))
    if kind == "reorder":
        order = op.get("order")
        if not isinstance(order, list):
            raise ActuatorRefusal("reorder operation requires an 'order' list of step IDs.")
        return reorder_pipeline_doc(doc, [str(x) for x in order])
    if kind == "fix_order":
        from actuator.recipes.planner.order import analyze_pipeline_order

        info = analyze_pipeline_order(doc)
        target_order = info.get("suggested_order") or info.get("candidate_order")
        return reorder_pipeline_doc(doc, target_order) if target_order else doc
    if kind == "set_top_level":
        fields = op.get("fields")
        if not isinstance(fields, Mapping):
            raise ActuatorRefusal("set_top_level requires a 'fields' mapping.")
        for k, v in fields.items():
            if v is None:
                doc.pop(str(k), None)
            else:
                doc[str(k)] = copy.deepcopy(v)
        return doc
    steps = list(doc.get("steps") or [])
    if kind == "add_step":
        step = op.get("step")
        if not isinstance(step, Mapping):
            raise ActuatorRefusal("add_step requires a 'step' mapping.")
        step_copy = copy.deepcopy(dict(step))
        existing = [str(s.get("id") or "") for s in steps if isinstance(s, Mapping)]
        step_copy["id"] = unique_step_id(
            str(step_copy.get("id") or step_copy.get("kind") or "step"), existing
        )
        idx = op.get("index")
        if isinstance(idx, int) and 0 <= idx <= len(steps):
            steps.insert(idx, step_copy)
        else:
            steps.append(step_copy)
        doc["steps"] = steps
        return doc
    if kind == "update_step":
        sid = str(op.get("id") or "").strip()
        patch = op.get("step")
        if not sid or not isinstance(patch, Mapping):
            raise ActuatorRefusal("update_step requires 'id' and 'step' mapping.")
        doc["steps"] = [
            copy.deepcopy(dict(patch))
            if (isinstance(s, Mapping) and str(s.get("id") or "").strip() == sid)
            else s
            for s in steps
        ]
        return doc
    if kind == "remove_step":
        sid = str(op.get("id") or "").strip()
        doc["steps"] = [
            s
            for s in steps
            if not (isinstance(s, Mapping) and str(s.get("id") or "").strip() == sid)
        ]
        return doc
    if kind == "toggle_step":
        sid = str(op.get("id") or "").strip()
        enabled = bool(op.get("enabled", True))
        for s in steps:
            if isinstance(s, Mapping) and str(s.get("id") or "").strip() == sid:
                s["enabled"] = enabled
        doc["steps"] = steps
        return doc
    raise ActuatorRefusal(f"Unsupported planner operation: {kind!r}.")


def apply_pipeline_edits(
    source_yaml: str | None = None,
    *,
    doc: Mapping[str, Any] | None = None,
    operations: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Apply lossless visual/order/rename edits to raw YAML or a structured doc and serialize back."""
    comments = extract_leading_comments(source_yaml) if isinstance(source_yaml, str) else ""
    if doc is not None:
        base_doc: dict[str, Any] = extract_pipeline_doc(doc)
        if isinstance(source_yaml, str) and source_yaml.strip():
            try:
                parsed_src = yaml.safe_load(source_yaml)
            except yaml.YAMLError:
                parsed_src = None
            if isinstance(parsed_src, Mapping):
                # Preserve top-level keys from raw source YAML (especially budget.max_cost_usd) unless explicitly set in doc.
                for key, val in parsed_src.items():
                    if key != "steps" and key not in base_doc and val is not None:
                        base_doc[str(key)] = copy.deepcopy(val)
    elif isinstance(source_yaml, str) and source_yaml.strip():
        try:
            parsed = yaml.safe_load(source_yaml)
        except yaml.YAMLError as exc:
            raise ActuatorRefusal(f"Invalid YAML syntax: {exc}") from None
        if not isinstance(parsed, Mapping):
            raise ActuatorRefusal("Pipeline YAML must be a top-level mapping.")
        base_doc = extract_pipeline_doc(parsed)
    else:
        raise ActuatorRefusal("Provide source_yaml or doc for planner edits.")

    working = base_doc
    for op in operations or ():
        if isinstance(op, Mapping):
            working = _apply_one_operation(working, op)

    yaml_text = serialize_pipeline_yaml(working, leading_comments=comments)
    return {
        "yaml": yaml_text,
        "pipeline": extract_pipeline_doc(working),
        "comments_policy": COMMENTS_POLICY,
    }

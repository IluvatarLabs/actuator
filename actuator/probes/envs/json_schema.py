"""Built-in ``json-schema`` RL environment: strict JSON + JSON Schema conformance.

Stdlib-only recursive JSON Schema validator supporting ``type``, ``required``,
``properties``, ``additionalProperties``, ``items``, ``minItems``, ``maxItems``,
``uniqueItems``, ``minimum``, ``maximum``, ``exclusiveMinimum``, ``exclusiveMaximum``,
``minLength``, ``maxLength``, ``pattern``, ``enum``, ``const``, ``anyOf``, ``oneOf``,
and ``allOf``. Provides smooth partial credit while requiring 100% conformance for 1.0.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

from actuator.probes.envs.base import (
    ROW_META_JSON_COL,
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    extract_fenced_block,
    given_reference,
    strip_think_block,
    task_row,
)

__all__ = [
    "JsonSchemaEnvironment",
    "extract_json_payload",
    "schema_problem",
    "validate_json_schema",
]

_VALID_SCHEMA_TYPES: frozenset[str] = frozenset(
    {"object", "array", "string", "boolean", "integer", "number", "null"}
)
_NON_NEG_INT_KEYWORDS: tuple[str, ...] = ("minLength", "maxLength", "minItems", "maxItems")
_NUMERIC_BOUND_KEYWORDS: tuple[str, ...] = (
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
)
_COMBINATOR_KEYWORDS: tuple[str, ...] = ("allOf", "anyOf", "oneOf")
_MAX_SCHEMA_DEPTH = 64


def _schema_problem(
    schema: Any,
    path: str,
    *,
    active: frozenset[int],
    depth: int,
) -> str | None:
    if not isinstance(schema, Mapping):
        return f"{path}: schema must be a mapping, got {type(schema).__name__}"
    if depth > _MAX_SCHEMA_DEPTH:
        return f"{path}: schema exceeds maximum nesting depth ({_MAX_SCHEMA_DEPTH})"
    schema_id = id(schema)
    if schema_id in active:
        return f"{path}: schema contains a cyclic reference"
    next_active = active | {schema_id}
    next_depth = depth + 1

    if "type" in schema:
        expected = schema["type"]
        if isinstance(expected, str):
            if expected not in _VALID_SCHEMA_TYPES:
                return (
                    f"{path}.type has unknown JSON Schema type {expected!r} "
                    f"(expected one of {', '.join(sorted(_VALID_SCHEMA_TYPES))})"
                )
        elif isinstance(expected, (list, tuple)):
            if not expected:
                return f"{path}.type must not be empty"
            for idx, kind in enumerate(expected):
                if not isinstance(kind, str) or kind not in _VALID_SCHEMA_TYPES:
                    return (
                        f"{path}.type[{idx}] has invalid JSON Schema type {kind!r} "
                        f"(expected one of {', '.join(sorted(_VALID_SCHEMA_TYPES))})"
                    )
        else:
            return (
                f"{path}.type must be a JSON Schema type string or non-empty list of type "
                f"strings, got {expected!r}"
            )

    if "enum" in schema:
        enum_val = schema["enum"]
        if not isinstance(enum_val, (list, tuple)):
            return f"{path}.enum must be a list or tuple, got {enum_val!r}"

    for kw in _NON_NEG_INT_KEYWORDS:
        if kw in schema:
            val = schema[kw]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                return f"{path}.{kw} must be a non-negative integer, got {val!r}"

    if "pattern" in schema:
        pat = schema["pattern"]
        if not isinstance(pat, str):
            return f"{path}.pattern must be a string, got {pat!r}"
        try:
            re.compile(pat)
        except re.error as exc:
            return f"{path}.pattern is not a valid regular expression ({exc}): {pat!r}"

    for kw in _NUMERIC_BOUND_KEYWORDS:
        if kw in schema:
            val = schema[kw]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                return f"{path}.{kw} must be a finite number, got {val!r}"

    if "required" in schema:
        req = schema["required"]
        if not isinstance(req, (list, tuple)):
            return f"{path}.required must be a list or tuple of strings, got {req!r}"
        for idx, key in enumerate(req):
            if not isinstance(key, str):
                return f"{path}.required[{idx}] must be a string, got {key!r}"

    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, Mapping):
            return f"{path}.properties must be a mapping, got {type(props).__name__}"
        for prop_key, prop_schema in props.items():
            if not isinstance(prop_key, str):
                return f"{path}.properties key must be a string, got {prop_key!r}"
            problem = _schema_problem(
                prop_schema,
                f"{path}.properties.{prop_key}",
                active=next_active,
                depth=next_depth,
            )
            if problem is not None:
                return problem

    if "additionalProperties" in schema:
        additional = schema["additionalProperties"]
        if not isinstance(additional, bool):
            if isinstance(additional, Mapping):
                problem = _schema_problem(
                    additional,
                    f"{path}.additionalProperties",
                    active=next_active,
                    depth=next_depth,
                )
                if problem is not None:
                    return problem
            else:
                return (
                    f"{path}.additionalProperties must be a boolean or schema mapping, "
                    f"got {additional!r}"
                )

    if "items" in schema:
        item_schema = schema["items"]
        if not isinstance(item_schema, Mapping):
            return f"{path}.items must be a schema mapping, got {type(item_schema).__name__}"
        problem = _schema_problem(
            item_schema,
            f"{path}.items",
            active=next_active,
            depth=next_depth,
        )
        if problem is not None:
            return problem

    if "uniqueItems" in schema:
        unique = schema["uniqueItems"]
        if not isinstance(unique, bool):
            return f"{path}.uniqueItems must be a boolean, got {unique!r}"

    for kw in _COMBINATOR_KEYWORDS:
        if kw in schema:
            branches = schema[kw]
            if not isinstance(branches, (list, tuple)):
                return f"{path}.{kw} must be a list or tuple of schema mappings, got {branches!r}"
            for idx, sub in enumerate(branches):
                problem = _schema_problem(
                    sub,
                    f"{path}.{kw}[{idx}]",
                    active=next_active,
                    depth=next_depth,
                )
                if problem is not None:
                    return problem

    return None


def schema_problem(schema: Any, path: str = "$") -> str | None:
    """Return a plain-English problem describing why ``schema`` is invalid, or ``None``."""
    return _schema_problem(schema, path, active=frozenset(), depth=0)


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    return False


def _validate_node(value: Any, schema: Mapping[str, Any], path: str = "$") -> tuple[int, int, list[str]]:
    """Return ``(passed_checks, total_checks, errors)`` recursively."""
    passed = 0
    total = 0
    errors: list[str] = []

    def check(ok: bool, message: str) -> None:
        nonlocal passed, total
        total += 1
        if ok:
            passed += 1
        else:
            errors.append(f"{path}: {message}")

    if "type" in schema:
        expected = schema["type"]
        types = [expected] if isinstance(expected, str) else list(expected)
        check(
            any(_matches_type(value, kind) for kind in types),
            f"expected type {expected!r}, got {type(value).__name__}",
        )

    if "const" in schema:
        check(value == schema["const"], f"expected const {schema['const']!r}")

    if "enum" in schema:
        check(value in schema["enum"], f"value {value!r} not in enum {schema['enum']!r}")

    if isinstance(value, str):
        if "minLength" in schema:
            check(len(value) >= int(schema["minLength"]), f"length < {schema['minLength']}")
        if "maxLength" in schema:
            check(len(value) <= int(schema["maxLength"]), f"length > {schema['maxLength']}")
        if "pattern" in schema:
            check(
                re.search(str(schema["pattern"]), value) is not None,
                f"does not match pattern {schema['pattern']!r}",
            )

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema:
            check(value >= schema["minimum"], f"value < {schema['minimum']}")
        if "maximum" in schema:
            check(value <= schema["maximum"], f"value > {schema['maximum']}")
        if "exclusiveMinimum" in schema:
            check(value > schema["exclusiveMinimum"], f"value <= {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema:
            check(value < schema["exclusiveMaximum"], f"value >= {schema['exclusiveMaximum']}")

    if isinstance(value, dict):
        required = schema.get("required") or ()
        for req_key in required:
            check(req_key in value, f"missing required property {req_key!r}")

        properties = schema.get("properties") or {}
        for prop_key, prop_schema in properties.items():
            if prop_key in value and isinstance(prop_schema, Mapping):
                p, t, errs = _validate_node(value[prop_key], prop_schema, f"{path}.{prop_key}")
                passed += p
                total += t
                errors.extend(errs)

        additional = schema.get("additionalProperties", True)
        extras = [k for k in value if k not in properties]
        if additional is False:
            check(not extras, f"unexpected properties {extras!r}")
        elif isinstance(additional, Mapping):
            for extra_key in extras:
                p, t, errs = _validate_node(value[extra_key], additional, f"{path}.{extra_key}")
                passed += p
                total += t
                errors.extend(errs)

    if isinstance(value, list):
        if "minItems" in schema:
            check(len(value) >= int(schema["minItems"]), f"len < {schema['minItems']}")
        if "maxItems" in schema:
            check(len(value) <= int(schema["maxItems"]), f"len > {schema['maxItems']}")
        if schema.get("uniqueItems"):
            canonical = [json.dumps(item, sort_keys=True) for item in value]
            check(len(canonical) == len(set(canonical)), "items must be unique")
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for idx, item in enumerate(value):
                p, t, errs = _validate_node(item, item_schema, f"{path}[{idx}]")
                passed += p
                total += t
                errors.extend(errs)

    if "allOf" in schema:
        for idx, sub in enumerate(schema["allOf"]):
            p, t, errs = _validate_node(value, sub, f"{path}<allOf:{idx}>")
            passed += p
            total += t
            errors.extend(errs)

    if "anyOf" in schema:
        ok = any(not _validate_node(value, sub, path)[2] for sub in schema["anyOf"])
        check(ok, "failed anyOf")

    if "oneOf" in schema:
        matches = sum(1 for sub in schema["oneOf"] if not _validate_node(value, sub, path)[2])
        check(matches == 1, f"matched {matches} of oneOf branches (expected 1)")

    return passed, total, errors


def validate_json_schema(value: Any, schema: Mapping[str, Any]) -> tuple[float, list[str]]:
    """Return ``(score_in_0_1, errors)`` for a parsed JSON value against ``schema``."""
    problem = schema_problem(schema)
    if problem is not None:
        raise ValueError(f"invalid JSON schema: {problem}")
    passed, total, errors = _validate_node(value, schema)
    if not errors:
        return 1.0, []
    if total == 0:
        return 1.0, []
    # 0.2 base credit for valid JSON, up to 0.8 proportional to satisfied checks (never 1.0 if errors).
    ratio = passed / total
    return round(min(0.95, 0.2 + 0.75 * ratio), 6), errors


def extract_json_payload(completion: str, *, allow_fence: bool = True) -> tuple[bool, Any]:
    """Extract and parse a JSON payload from ``completion``."""
    cleaned = strip_think_block(completion)
    if cleaned is None or not cleaned:
        return False, None
    try:
        return True, json.loads(cleaned)
    except ValueError:
        pass
    if allow_fence:
        fenced = extract_fenced_block(cleaned, languages=("json",))
        if fenced is not None:
            try:
                return True, json.loads(fenced)
            except ValueError:
                pass
    return False, None


_SYSTEM_PROMPT = (
    "Respond with a single valid JSON document that strictly conforms to the requested JSON Schema. "
    "Do not include commentary outside the JSON."
)

_STARTER_SCHEMA_TASKS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    (
        "json_01",
        "Extract the user record as JSON matching this schema: {\"type\": \"object\", \"required\": [\"name\", \"email\", \"age\"], \"additionalProperties\": false, \"properties\": {\"name\": {\"type\": \"string\", \"minLength\": 1}, \"email\": {\"type\": \"string\", \"pattern\": \"@\"}, \"age\": {\"type\": \"integer\", \"minimum\": 0, \"maximum\": 150}}}. Source: Elena Vance (elena.vance@example.org) is 34 years old.",
        {
            "type": "object",
            "required": ["name", "email", "age"],
            "additionalProperties": False,
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "email": {"type": "string", "pattern": "@"},
                "age": {"type": "integer", "minimum": 0, "maximum": 150},
            },
        },
    ),
    (
        "json_02",
        "Produce a JSON weather forecast object with required keys `city` (string), `temperature_c` (number between -60 and 60), `condition` (one of `sunny`, `cloudy`, `rain`, `snow`), and `precip_prob` (number between 0 and 1). No extra keys.",
        {
            "type": "object",
            "required": ["city", "temperature_c", "condition", "precip_prob"],
            "additionalProperties": False,
            "properties": {
                "city": {"type": "string", "minLength": 1},
                "temperature_c": {"type": "number", "minimum": -60, "maximum": 60},
                "condition": {"type": "string", "enum": ["sunny", "cloudy", "rain", "snow"]},
                "precip_prob": {"type": "number", "minimum": 0, "maximum": 1},
            },
        },
    ),
    (
        "json_03",
        "Return a JSON shopping cart object with `currency` (3-letter uppercase code matching `^[A-Z]{3}$`) and `items` (non-empty array of objects each having `sku` string, `qty` integer >= 1, and `unit_price` number > 0). No extra top-level keys.",
        {
            "type": "object",
            "required": ["currency", "items"],
            "additionalProperties": False,
            "properties": {
                "currency": {"type": "string", "pattern": "^[A-Z]{3}$"},
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "required": ["sku", "qty", "unit_price"],
                        "additionalProperties": False,
                        "properties": {
                            "sku": {"type": "string", "minLength": 1},
                            "qty": {"type": "integer", "minimum": 1},
                            "unit_price": {"type": "number", "exclusiveMinimum": 0},
                        },
                    },
                },
            },
        },
    ),
    (
        "json_04",
        "Return a JSON API error payload with required keys `status` (integer between 400 and 599), `code` (string matching `^[A-Z_]+$`), `message` (string, minLength 5), and `retryable` (boolean). No additional properties.",
        {
            "type": "object",
            "required": ["status", "code", "message", "retryable"],
            "additionalProperties": False,
            "properties": {
                "status": {"type": "integer", "minimum": 400, "maximum": 599},
                "code": {"type": "string", "pattern": "^[A-Z_]+$"},
                "message": {"type": "string", "minLength": 5},
                "retryable": {"type": "boolean"},
            },
        },
    ),
    (
        "json_05",
        "Output a JSON array of exactly 3 unique lowercase tag strings, each 3 to 15 characters matching `^[a-z0-9-]+$`, describing a database backup job.",
        {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "uniqueItems": True,
            "items": {"type": "string", "minLength": 3, "maxLength": 15, "pattern": "^[a-z0-9-]+$"},
        },
    ),
    (
        "json_06",
        "Produce a JSON calendar event object with `title` (string), `date` (string matching `^\\d{4}-\\d{2}-\\d{2}$`), `duration_minutes` (integer 15..480), and `attendees` (array of 2 to 5 unique email strings containing `@`). No extra fields.",
        {
            "type": "object",
            "required": ["title", "date", "duration_minutes", "attendees"],
            "additionalProperties": False,
            "properties": {
                "title": {"type": "string", "minLength": 1},
                "date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
                "duration_minutes": {"type": "integer", "minimum": 15, "maximum": 480},
                "attendees": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 5,
                    "uniqueItems": True,
                    "items": {"type": "string", "pattern": "@"},
                },
            },
        },
    ),
    (
        "json_07",
        "Return a JSON database connection config with `engine` (one of `postgres`, `mysql`, `sqlite`), `host` (string), `port` (integer 1..65535), `ssl` (boolean), and `pool_size` (integer 1..100). No extra keys.",
        {
            "type": "object",
            "required": ["engine", "host", "port", "ssl", "pool_size"],
            "additionalProperties": False,
            "properties": {
                "engine": {"type": "string", "enum": ["postgres", "mysql", "sqlite"]},
                "host": {"type": "string", "minLength": 1},
                "port": {"type": "integer", "minimum": 1, "maximum": 65535},
                "ssl": {"type": "boolean"},
                "pool_size": {"type": "integer", "minimum": 1, "maximum": 100},
            },
        },
    ),
    (
        "json_08",
        "Emit a JSON book summary object with `title` (string), `authors` (array of >= 1 non-empty strings), `year` (integer 1450..2030), `rating` (number 0..5), and `in_print` (boolean). No extra keys.",
        {
            "type": "object",
            "required": ["title", "authors", "year", "rating", "in_print"],
            "additionalProperties": False,
            "properties": {
                "title": {"type": "string", "minLength": 1},
                "authors": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}},
                "year": {"type": "integer", "minimum": 1450, "maximum": 2030},
                "rating": {"type": "number", "minimum": 0, "maximum": 5},
                "in_print": {"type": "boolean"},
            },
        },
    ),
    (
        "json_09",
        "Return a JSON feature-flag payload with `flag` (string matching `^[a-z][a-z0-9_]*$`), `enabled` (boolean), `rollout_pct` (integer 0..100), and `environments` (unique non-empty array whose elements come from `dev`, `staging`, `prod`). No extra keys.",
        {
            "type": "object",
            "required": ["flag", "enabled", "rollout_pct", "environments"],
            "additionalProperties": False,
            "properties": {
                "flag": {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
                "enabled": {"type": "boolean"},
                "rollout_pct": {"type": "integer", "minimum": 0, "maximum": 100},
                "environments": {
                    "type": "array",
                    "minItems": 1,
                    "uniqueItems": True,
                    "items": {"type": "string", "enum": ["dev", "staging", "prod"]},
                },
            },
        },
    ),
    (
        "json_10",
        "Produce a JSON support ticket with `ticket_id` (string matching `^TKT-\\d{4}$`), `priority` (one of `low`, `medium`, `high`, `urgent`), `subject` (string length 5..80), and `assigned_to` (either string or null). No extra keys.",
        {
            "type": "object",
            "required": ["ticket_id", "priority", "subject", "assigned_to"],
            "additionalProperties": False,
            "properties": {
                "ticket_id": {"type": "string", "pattern": r"^TKT-\d{4}$"},
                "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                "subject": {"type": "string", "minLength": 5, "maxLength": 80},
                "assigned_to": {"type": ["string", "null"]},
            },
        },
    ),
    (
        "json_11",
        "Return a JSON recipe object with `name` (string), `servings` (integer >= 1), `prep_minutes` (integer >= 0), and `ingredients` (array of >= 2 objects with `item` string and `grams` number > 0). No extra fields.",
        {
            "type": "object",
            "required": ["name", "servings", "prep_minutes", "ingredients"],
            "additionalProperties": False,
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "servings": {"type": "integer", "minimum": 1},
                "prep_minutes": {"type": "integer", "minimum": 0},
                "ingredients": {
                    "type": "array",
                    "minItems": 2,
                    "items": {
                        "type": "object",
                        "required": ["item", "grams"],
                        "additionalProperties": False,
                        "properties": {
                            "item": {"type": "string", "minLength": 1},
                            "grams": {"type": "number", "exclusiveMinimum": 0},
                        },
                    },
                },
            },
        },
    ),
    (
        "json_12",
        "Output a JSON geolocation object with `lat` (number -90..90), `lon` (number -180..180), `label` (string, minLength 2), and `accuracy_m` (number >= 0). No extra keys.",
        {
            "type": "object",
            "required": ["lat", "lon", "label", "accuracy_m"],
            "additionalProperties": False,
            "properties": {
                "lat": {"type": "number", "minimum": -90, "maximum": 90},
                "lon": {"type": "number", "minimum": -180, "maximum": 180},
                "label": {"type": "string", "minLength": 2},
                "accuracy_m": {"type": "number", "minimum": 0},
            },
        },
    ),
    (
        "json_13",
        "Return a JSON CI check result with `workflow` (string), `status` (one of `passed`, `failed`, `skipped`), `duration_sec` (number >= 0), and `checks` (array of >= 2 objects with `name` string and `ok` boolean). No extra keys.",
        {
            "type": "object",
            "required": ["workflow", "status", "duration_sec", "checks"],
            "additionalProperties": False,
            "properties": {
                "workflow": {"type": "string", "minLength": 1},
                "status": {"type": "string", "enum": ["passed", "failed", "skipped"]},
                "duration_sec": {"type": "number", "minimum": 0},
                "checks": {
                    "type": "array",
                    "minItems": 2,
                    "items": {
                        "type": "object",
                        "required": ["name", "ok"],
                        "additionalProperties": False,
                        "properties": {
                            "name": {"type": "string", "minLength": 1},
                            "ok": {"type": "boolean"},
                        },
                    },
                },
            },
        },
    ),
    (
        "json_14",
        "Produce a JSON pagination envelope with `page` (integer >= 1), `page_size` (integer 1..100), `total` (integer >= 0), `has_next` (boolean), and `results` (array of strings). No extra keys.",
        {
            "type": "object",
            "required": ["page", "page_size", "total", "has_next", "results"],
            "additionalProperties": False,
            "properties": {
                "page": {"type": "integer", "minimum": 1},
                "page_size": {"type": "integer", "minimum": 1, "maximum": 100},
                "total": {"type": "integer", "minimum": 0},
                "has_next": {"type": "boolean"},
                "results": {"type": "array", "items": {"type": "string"}},
            },
        },
    ),
    (
        "json_15",
        "Emit a JSON semantic release manifest with `version` (string matching `^\\d+\\.\\d+\\.\\d+$`), `prerelease` (boolean), and `notes` (array of 1 to 4 non-empty strings). No extra keys.",
        {
            "type": "object",
            "required": ["version", "prerelease", "notes"],
            "additionalProperties": False,
            "properties": {
                "version": {"type": "string", "pattern": r"^\d+\.\d+\.\d+$"},
                "prerelease": {"type": "boolean"},
                "notes": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 4,
                    "items": {"type": "string", "minLength": 1},
                },
            },
        },
    ),
    (
        "json_16",
        "Return a JSON sentiment analysis object with `label` (one of `positive`, `neutral`, `negative`), `confidence` (number 0..1), and `highlights` (array of 1 to 3 strings). No extra keys.",
        {
            "type": "object",
            "required": ["label", "confidence", "highlights"],
            "additionalProperties": False,
            "properties": {
                "label": {"type": "string", "enum": ["positive", "neutral", "negative"]},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "highlights": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 3,
                    "items": {"type": "string", "minLength": 1},
                },
            },
        },
    ),
)


def _resolve_row_mapping(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """Prefer ``ROW_META_JSON_COL`` over Arrow-decoded struct columns when present."""
    raw_meta = row.get(ROW_META_JSON_COL)
    if isinstance(raw_meta, str) and raw_meta:
        try:
            parsed = json.loads(raw_meta)
        except (TypeError, ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, Mapping):
            return {**row, **parsed}
    return row


def _extract_row_schema(target: Any) -> tuple[Any, str | None]:
    """Return ``(raw_schema, field_name)`` from a task or dataset row."""
    if isinstance(target, EnvironmentTask):
        if "schema" in target.metadata and target.metadata["schema"] is not None:
            return target.metadata["schema"], "schema"
        if target.answer is not None:
            return target.answer, "answer"
        return None, None
    if isinstance(target, Mapping):
        resolved = _resolve_row_mapping(target)
        if "schema" in resolved and resolved["schema"] is not None:
            return resolved["schema"], "schema"
        if "answer" in resolved and resolved["answer"] is not None:
            return resolved["answer"], "answer"
        nested = resolved.get("metadata")
        if isinstance(nested, Mapping) and "schema" in nested and nested["schema"] is not None:
            return nested["schema"], "metadata.schema"
    return None, None


class JsonSchemaEnvironment(RolloutEnvironment):
    """Strict JSON validity + JSON Schema conformance RL environment."""

    name = "json-schema"
    title = "JSON Output"
    description = "Strict JSON validity, required fields, and recursive JSON Schema conformance."
    multi_turn = False
    max_turns = 1

    def __init__(self, *, allow_fence: bool = True) -> None:
        self.allow_fence = allow_fence

    def tasks(self) -> list[EnvironmentTask]:
        return [
            EnvironmentTask(
                task_id=task_id,
                prompt=prompt,
                answer=schema,
                metadata={"schema": schema},
                system_prompt=_SYSTEM_PROMPT,
            )
            for task_id, prompt, schema in _STARTER_SCHEMA_TASKS
        ]

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        """Validate every row's JSON Schema before any model work starts."""
        for number, row in enumerate(rows, start=1):
            if not isinstance(row, (EnvironmentTask, Mapping)):
                return (
                    f"env:json-schema row {number} must be a mapping, "
                    f"got {type(row).__name__}"
                )
            raw, field = _extract_row_schema(row)
            if raw is None:
                return (
                    f"env:json-schema scores each row against a JSON Schema in 'schema' "
                    f"(or 'answer'), and row {number} has none"
                )
            schema = raw
            if isinstance(schema, str):
                try:
                    schema = json.loads(schema)
                except ValueError as exc:
                    return (
                        f"env:json-schema row {number} has malformed JSON in {field!r}: {exc}"
                    )
                except RecursionError:
                    return (
                        f"env:json-schema row {number} has {field!r} nested too deeply to parse"
                    )
            problem = schema_problem(schema)
            if problem is not None:
                return f"env:json-schema row {number} has an invalid schema ({problem})"
        return None

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        text = completion_text(completion)
        ok, payload = extract_json_payload(text, allow_fence=self.allow_fence)
        if not ok:
            return 0.0
        target = task if task is not None else (state.get("task") if isinstance(state, Mapping) else None)
        schema, _field = _extract_row_schema(target)
        if schema is None:
            return 1.0
        if isinstance(schema, str):
            try:
                schema = json.loads(schema)
            except (ValueError, RecursionError):
                return 0.0
        score, _errors = validate_json_schema(payload, schema)
        return score

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> str | None:
        """Only a complete answer the task carries (:func:`given_reference`): its ``answer`` is
        its schema, not a document conforming to it."""
        return given_reference(task_row(task))

"""Built-in ``json-schema`` RL environment: strict JSON + JSON Schema conformance.

Stdlib-only recursive JSON Schema validator supporting ``type``, ``required``,
``properties``, ``additionalProperties``, ``items``, ``minItems``, ``maxItems``,
``uniqueItems``, ``minimum``, ``maximum``, ``exclusiveMinimum``, ``exclusiveMaximum``,
``minLength``, ``maxLength``, ``pattern``, ``enum``, ``const``, ``anyOf``, ``oneOf``,
and ``allOf``. Provides smooth partial credit while requiring 100% conformance for 1.0.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    extract_fenced_block,
    strip_think_block,
)

__all__ = [
    "JsonSchemaEnvironment",
    "extract_json_payload",
    "validate_json_schema",
]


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
        schema: Any = None
        if isinstance(target, EnvironmentTask):
            schema = target.metadata.get("schema") or target.answer
        elif isinstance(target, Mapping):
            schema = target.get("schema") or target.get("answer")
        if isinstance(schema, str):
            try:
                schema = json.loads(schema)
            except ValueError:
                return 0.0
        if not isinstance(schema, Mapping):
            return 1.0
        score, _errors = validate_json_schema(payload, schema)
        return score

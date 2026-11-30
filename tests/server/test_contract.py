"""The Job API v0's live answers against its contract, ``docs/api/job-api-v0.yaml``.

``check`` is the one comparison: this module drives the routes that need no job through it,
and ``test_job_api.py`` drives the job list with jobs in it and the per-job routes."""

from __future__ import annotations

from typing import Any

import yaml

from .test_job_api import ROOT, call, serving

CONTRACT = yaml.safe_load((ROOT / "docs" / "api" / "job-api-v0.yaml").read_text())
KINDS = {"object": dict, "array": list, "string": str, "integer": int, "number": (int, float),
         "boolean": bool, "null": type(None)}


def _resolve(node: dict) -> dict:
    """``node``, or the part of the contract its ``$ref`` (``#/components/...``) names."""
    while "$ref" in node:
        ref, node = node["$ref"], CONTRACT
        for part in ref.removeprefix("#/").split("/"):
            node = node[part]
    return node


def _is(value: Any, kind: str) -> bool:
    return isinstance(value, KINDS[kind]) and (kind == "boolean" or not isinstance(value, bool))


def _drift(value: Any, schema: dict, where: str) -> list[str]:
    """Where ``value`` departs from ``schema``: its kind, enum, keys and items, as deep as the
    contract states them."""
    schema = _resolve(schema)
    kinds = schema.get("type", [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if kinds and not any(_is(value, kind) for kind in kinds):
        return [f"{where} is {type(value).__name__}, documented as {' or '.join(kinds)}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{where} is {value!r}, documented as one of {schema['enum']}"]
    problems = []
    if isinstance(value, dict):
        known = schema.get("properties", {})
        problems += [f"{where}.{key} is missing" for key in schema.get("required", ())
                     if key not in value]
        if schema.get("additionalProperties") is False:
            problems += [f"{where}.{key} is not documented" for key in value if key not in known]
        for key, sub in known.items():
            if key in value:
                problems += _drift(value[key], sub, f"{where}.{key}")
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            problems += _drift(item, schema["items"], f"{where}[{index}]")
    return problems


def check(method: str, route: str, status: int, answer: tuple[int, Any]) -> Any:
    """``answer``, a live ``(status, body)`` from ``call``, must be the contract's ``status``
    response of ``method route``; the body is returned for the caller's own assertions."""
    live, body = answer
    responses = CONTRACT["paths"][route][method.lower()]["responses"]
    assert live == status and str(status) in responses, (
        f"{method} {route} answered {live} {body!r}; expected {status}, documented "
        f"{list(responses)}"
    )
    response = _resolve(responses[str(status)])  # inline, or a `$ref` to components/responses
    problems = _drift(body, response["content"]["application/json"]["schema"], "body")
    assert not problems, f"{method} {route} {status}: " + "; ".join(problems)
    return body


def test_the_routes_that_need_no_job_answer_as_the_contract_states(tmp_path, monkeypatch):
    """Consumers: the web app (``actuator/ui/static/app.js``) and any client written from the
    contract. Failure: a route answering with another status, or with a key added, dropped,
    renamed or of another kind than the contract states (the error envelope included), so a
    client built from the contract misreads the live server; a deliberate change to the API is
    an edit of the contract."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # the memory route fetches no config.json
    with serving(tmp_path / "jobs") as api:
        for route in ("/v0/version", "/v0/jobs", "/v0/models", "/v0/models/memory", "/v0/recipes"):
            check("GET", route, 200, call(api, route))
        check("GET", "/v0/jobs/{id}", 404, call(api, "/v0/jobs/none"))
        check("POST", "/v0/jobs", 400, call(api, "/v0/jobs", {"kind": "none"}))  # unknown kind
        turn = {"artifact": str(tmp_path), "messages": [{"role": "user", "content": "Hi"}]}
        check("POST", "/v0/chat", 400, call(api, "/v0/chat", turn))  # not a model directory

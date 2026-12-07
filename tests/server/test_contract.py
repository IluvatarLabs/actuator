# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Verify the committed OpenAPI specification (``docs/api/job-api-v0.yaml``) matches FastAPI."""

from __future__ import annotations

from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from actuator.server.api import create_app
from actuator.server.jobs import JobStore

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = yaml.safe_load((ROOT / "docs" / "api" / "job-api-v0.yaml").read_text(encoding="utf-8"))
TOKEN = "contract-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def test_committed_openapi_yaml_matches_live_fastapi_routes(tmp_path):
    store = JobStore(tmp_path / "jobs")
    try:
        app = create_app(store, token=TOKEN, allow_test_hosts=True)
        live = app.openapi()

        committed_paths = {
            (path, method.lower())
            for path, ops in CONTRACT["paths"].items()
            for method in ops
            if method.lower() in ("get", "post", "put", "patch", "delete")
        }
        live_paths = {
            (path, method.lower())
            for path, ops in live["paths"].items()
            for method in ops
            if method.lower() in ("get", "post", "put", "patch", "delete")
        }
        assert committed_paths == live_paths, (
            f"OpenAPI contract drift! Only in YAML: {committed_paths - live_paths}; "
            f"Only in FastAPI: {live_paths - committed_paths}"
        )
        assert CONTRACT["components"]["securitySchemes"] == live["components"]["securitySchemes"]
        assert CONTRACT["components"]["securitySchemes"] == {
            "bearerAuth": {"type": "http", "scheme": "bearer"},
            "cookieAuth": {"type": "apiKey", "in": "cookie", "name": "actuator-token-8765"},
        }
        assert CONTRACT["servers"] == live["servers"]
        assert CONTRACT["servers"] == [
            {
                "url": "http://127.0.0.1:8765",
                "description": "Local Actuator server (loopback default)",
            }
        ]
        assert CONTRACT["security"] == live["security"]
        assert CONTRACT["security"] == [{"bearerAuth": []}, {"cookieAuth": []}]
        client = TestClient(app)
        resp = client.get("/v0/openapi.json", headers=AUTH)
        assert resp.status_code == 200
        served = resp.json()
        assert served["components"]["securitySchemes"] == CONTRACT["components"]["securitySchemes"]
        assert served["servers"] == CONTRACT["servers"]
        assert served["security"] == CONTRACT["security"]
    finally:
        store.close()


def test_core_contract_routes_respond_cleanly(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    store = JobStore(tmp_path / "jobs")
    try:
        client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))
        for route in (
            "/v0/version",
            "/v0/jobs",
            "/v0/projects",
            "/v0/models",
            "/v0/recipes",
            "/v0/addons",
            "/v0/uploads",
            "/v0/local-models",
        ):
            resp = client.get(route, headers=AUTH)
            assert resp.status_code == 200, f"GET {route} returned {resp.status_code}: {resp.text}"

        assert client.get("/v0/models/memory", headers=AUTH).status_code == 404
        assert client.get("/v0/jobs/missing", headers=AUTH).status_code == 404
        assert client.post("/v0/jobs", json={"kind": "unknown"}, headers=AUTH).status_code == 400
        assert (
            client.post(
                "/v0/chat",
                json={"artifact": str(tmp_path), "messages": [{"role": "user", "content": "Hi"}]},
                headers=AUTH,
            ).status_code
            == 400
        )
    finally:
        store.close()

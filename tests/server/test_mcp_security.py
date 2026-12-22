# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""``POST /mcp`` on the real server (``create_app``): who may reach it, and what an assistant that
reaches it may never do (change settings, unlock refusal removal, touch the Hugging Face sign-in,
delete), since the server holds the person's key and token and can run code."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from fastapi.testclient import TestClient

from actuator.server.api import create_app
from actuator.server.jobs import JobStore

TOKEN = "mcp-security-test-secret-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
LOOPBACK = "http://127.0.0.1:8765"
PEER = ("127.0.0.1", 50000)


@pytest.fixture(autouse=True)
def _own_home(tmp_path, monkeypatch):
    """Settings live under the home folder: each test gets its own, with nothing switched on."""
    for k, sub in (
        ("HOME", "home"),
        ("USERPROFILE", "home"),
        ("XDG_DATA_HOME", "home/data"),
        ("XDG_CONFIG_HOME", "home/cfg"),
        ("LOCALAPPDATA", "home/local"),
        ("APPDATA", "home/roam"),
    ):
        monkeypatch.setenv(k, str(tmp_path / sub))
    for name in ("ACTUATOR_ALLOW_MCP", "ACTUATOR_ALLOW_ABLITERATION"):
        monkeypatch.delenv(name, raising=False)


@contextmanager
def _client(
    tmp_path, *, enable_mcp: bool = True, allow_remote: bool = False, peer=PEER
) -> Iterator[TestClient]:
    store = JobStore(tmp_path / "jobs")
    try:
        app = create_app(
            store, token=TOKEN, port=8765, enable_mcp=enable_mcp, allow_remote=allow_remote
        )
        yield TestClient(app, base_url=LOOPBACK, client=peer)
    finally:
        store.close()


def _rpc(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"jsonrpc": "2.0", "id": 1, "method": method}
    if params is not None:
        payload["params"] = params
    return payload


def _call(
    client: TestClient, method: str, path: str, body: dict[str, Any] | None = None
) -> dict[str, Any]:
    arguments: dict[str, Any] = {"method": method, "path": path}
    if body is not None:
        arguments["body"] = body
    resp = client.post(
        "/mcp",
        json=_rpc("tools/call", {"name": "call_actuator_api", "arguments": arguments}),
        headers=AUTH,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["result"]


def test_only_this_computer_with_the_key_reaches_mcp(tmp_path) -> None:
    with _client(tmp_path) as client:
        assert client.post("/mcp", json=_rpc("ping")).status_code == 401
        assert (
            client.post(
                "/mcp", json=_rpc("ping"), headers={"Authorization": "Bearer wrong"}
            ).status_code
            == 401
        )
        # The key in the address or the page's cookie never stands in for the bearer key.
        assert client.post(f"/mcp?token={TOKEN}", json=_rpc("ping")).status_code == 401
        assert (
            client.post(
                "/mcp", json=_rpc("ping"), headers={"Cookie": f"actuator-token-8765={TOKEN}"}
            ).status_code
            == 401
        )
        # A web page (any Origin but the server's own), another name for this computer (DNS
        # rebinding) and a malformed Host or Origin are refused with the key, never a server error.
        for headers in (
            {"Origin": "https://evil.example"},
            {"Origin": "null"},
            {"Origin": "http://[bad"},
            {"Host": "evil.example:8765"},
            {"Host": ""},
            {"Host": "[bad"},
            {"Host": "127.0.0.1:abc"},
            {"Host": "[::1]:99999"},
        ):
            resp = client.post("/mcp", json=_rpc("ping"), headers={**AUTH, **headers})
            assert resp.status_code == 403, (headers, resp.status_code, resp.text)
        assert client.post("/mcp", json=_rpc("ping"), headers=AUTH).json()["result"] == {}

    # Another computer, even claiming to be this one, with the key.
    with _client(tmp_path, peer=("198.51.100.10", 50000)) as remote:
        resp = remote.post(
            "/mcp", json=_rpc("ping"), headers={**AUTH, "X-Forwarded-For": "127.0.0.1"}
        )
        assert resp.status_code == 403

    # Switched off: not there, with the key, from this computer.
    with _client(tmp_path, enable_mcp=False) as off:
        assert off.post("/mcp", json=_rpc("ping"), headers=AUTH).status_code == 404


def test_mcp_config_never_holds_the_key(tmp_path) -> None:
    for enable_mcp in (False, True):
        with _client(tmp_path, enable_mcp=enable_mcp) as client:
            resp = client.get("/v0/mcp/config", headers=AUTH)
            assert resp.status_code == 200
            assert TOKEN not in resp.text
            assert resp.json()["enabled"] is enable_mcp


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "/v0/settings", {"allow_abliteration": True}),
        ("PATCH", "/v0/settings", {"allow_abliteration": True}),
        ("POST", "/v0/settings", {"allow_mcp": False}),
        ("POST", "/v0/hub/token", {"token": "hf_x"}),
        ("DELETE", "/v0/hub/token", None),
        ("GET", "/v0/hub/token", None),
        ("DELETE", "/v0/jobs/abc", None),
        ("DELETE", "/v0/uploads/abc", None),
        ("POST", "/v0/cache/delete", {"repo_ids": ["x/y"]}),
        ("POST", "/v0/addons/heretic/install", None),
        ("POST", "/v0/projects/rename", {"name": "a", "to": "b"}),
    ],
)
def test_an_assistant_cannot_change_settings_sign_in_or_delete(
    tmp_path, method, path, body
) -> None:
    with _client(tmp_path) as client:
        result = _call(client, method, path, body)
        assert result["isError"] is True
        shown = client.get("/v0/settings", headers=AUTH).json()
        assert shown["allow_abliteration"]["value"] is False


@pytest.mark.parametrize(
    "bad_path",
    [
        "/mcp",
        "/v0/../mcp",
        "/v0/%2e%2e/mcp",
        "/v0/%252e%252e/mcp",
        "http://169.254.169.254/",
        "//169.254.169.254/v0/version",
        "/v0/version\\..\\mcp",
        "/v0/events",
        "/v0/jobs/abc/stream",
        "/",
    ],
)
def test_call_actuator_api_refuses_traversal_ssrf_and_streams(tmp_path, bad_path: str) -> None:
    with _client(tmp_path) as client:
        assert _call(client, "GET", bad_path)["isError"] is True

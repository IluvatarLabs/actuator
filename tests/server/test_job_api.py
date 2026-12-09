# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""What the job server must never do: answer a caller without its key or from another site,
print its key where the app keeps its log, or delete a folder a removal did not ask for."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from actuator.server.api import create_app
from actuator.server.jobs import Job, JobStore

TOKEN = "job-api-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
EPOCH_TS = "1999-01-01T00:00:00Z"
LOOPBACK = "http://127.0.0.1:8765"


def test_only_a_caller_with_the_key_and_on_this_computer_reaches_the_server(tmp_path):
    """The server can run code and delete runs, so a web page the person visits must not reach
    it: not without the key, not by a name that is not this computer (DNS rebinding), not with a
    change sent from another site (CSRF), and not by riding the key's cookie from another site."""
    store = JobStore(tmp_path / "jobs")
    try:
        local = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)

        unauth = local.get("/v0/version")
        assert unauth.status_code == 401
        assert unauth.headers.get("x-frame-options") == "DENY"
        assert "default-src 'self'" in unauth.headers.get("content-security-policy", "")

        # The first visit trades the key for a cookie scripts cannot read.
        first = local.get(f"/?token={TOKEN}", follow_redirects=False)
        assert first.status_code == 303
        cookie_hdr = first.headers.get("set-cookie", "")
        assert "HttpOnly" in cookie_hdr and "SameSite=Lax" in cookie_hdr
        cookie = {"Cookie": f"actuator-token-8765={TOKEN}"}
        assert local.get("/v0/version", headers=cookie).status_code == 200

        # A name that is not this computer is refused, even with the key.
        assert (
            local.get("/v0/version", headers={**AUTH, "Host": "evil.example:8765"}).status_code
            == 403
        )
        # A change sent from another site is refused, even with the key.
        assert (
            local.post(
                "/v0/validate",
                json={"source_text": "a: 1"},
                headers={**AUTH, "Origin": "https://evil.example"},
            ).status_code
            == 403
        )
        # The cookie alone works only from the server's own page.
        for origin in ("https://evil.example", "null"):
            assert local.get("/v0/version", headers={**cookie, "Origin": origin}).status_code == 401
        assert local.get("/v0/version", headers={**cookie, "Origin": LOOPBACK}).status_code == 200

        # Opened to the network (--allow-remote): the key is still required, a browser on another
        # site is never told it may send credentials, and the cookie never stands in for the key.
        remote = TestClient(
            create_app(store, token=TOKEN, port=8765, allow_remote=True),
            base_url="http://gpu-box.lan:8765",
        )
        assert remote.get("/v0/version").status_code == 401
        assert remote.get("/v0/version", headers=AUTH).status_code == 200
        preflight = remote.options("/v0/validate", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-credentials" not in preflight.headers
        desktop = remote.options("/v0/validate", headers={"Origin": "tauri://localhost"})
        assert desktop.headers.get("access-control-allow-credentials") == "true"
        forged = remote.post(
            "/v0/validate",
            json={"source_text": "foo: bar"},
            headers={"Origin": "https://evil.example", "Authorization": "Bearer wrong", **cookie},
        )
        assert forged.status_code == 403
        assert "access-control-allow-credentials" not in forged.headers
        riding = remote.get("/v0/version", headers={"Origin": "https://evil.example", **cookie})
        assert riding.status_code == 401
        legit = remote.post(
            "/v0/validate",
            json={"source_text": "foo: bar"},
            headers={"Origin": "https://studio.example", **AUTH},
        )
        assert legit.status_code == 200
        assert "access-control-allow-credentials" not in legit.headers

        # Local reverse proxy (e.g. Google Colab kernel.proxyPort): loopback peer + allow_remote
        # allows X-Forwarded-Host to match Origin for cookie-authenticated GET/POST requests,
        # while still refusing mismatched Origins, non-loopback peers, and allow_remote=False.
        colab_host = "abc.colab.googleusercontent.com"
        colab_origin = f"https://{colab_host}"
        proxy_remote = TestClient(
            create_app(store, token=TOKEN, port=8765, allow_remote=True),
            base_url=LOOPBACK,
            client=("127.0.0.1", 50000),
        )
        assert (
            proxy_remote.post(
                "/v0/validate",
                json={"source_text": "foo: bar"},
                headers={
                    "Host": "127.0.0.1:8765",
                    "X-Forwarded-Host": f"{colab_host}, internal.proxy",
                    "Origin": colab_origin,
                    **cookie,
                },
            ).status_code
            == 200
        )
        assert (
            proxy_remote.get(
                "/v0/version",
                headers={
                    "Host": "127.0.0.1:8765",
                    "X-Forwarded-Host": colab_host,
                    "Origin": colab_origin,
                    **cookie,
                },
            ).status_code
            == 200
        )
        assert (
            proxy_remote.post(
                "/v0/validate",
                json={"source_text": "foo: bar"},
                headers={
                    "Host": "127.0.0.1:8765",
                    "X-Forwarded-Host": colab_host,
                    "Origin": "https://evil.example",
                    **cookie,
                },
            ).status_code
            == 403
        )
        # Non-loopback peer cannot spoof X-Forwarded-Host even with allow_remote=True.
        non_loopback_remote = TestClient(
            create_app(store, token=TOKEN, port=8765, allow_remote=True),
            base_url=LOOPBACK,
            client=("198.51.100.10", 50000),
        )
        assert (
            non_loopback_remote.post(
                "/v0/validate",
                json={"source_text": "foo: bar"},
                headers={
                    "Host": "127.0.0.1:8765",
                    "X-Forwarded-Host": colab_host,
                    "Origin": colab_origin,
                    **cookie,
                },
            ).status_code
            == 403
        )
        # With allow_remote=False, X-Forwarded-Host is ignored even from loopback.
        proxy_local = TestClient(
            create_app(store, token=TOKEN, port=8765, allow_remote=False),
            base_url=LOOPBACK,
            client=("127.0.0.1", 50000),
        )
        assert (
            proxy_local.post(
                "/v0/validate",
                json={"source_text": "foo: bar"},
                headers={
                    "Host": "127.0.0.1:8765",
                    "X-Forwarded-Host": colab_host,
                    "Origin": colab_origin,
                    **cookie,
                },
            ).status_code
            == 403
        )
        assert (
            proxy_local.get(
                "/v0/version",
                headers={
                    "Host": "127.0.0.1:8765",
                    "X-Forwarded-Host": colab_host,
                    "Origin": colab_origin,
                    **cookie,
                },
            ).status_code
            == 401
        )
    finally:
        store.close()


def test_the_apps_server_never_writes_its_key_into_its_output(tmp_path):
    """The desktop app keeps the server's output in a log file, and people attach log files to
    bug reports: a server the app starts never prints the address that carries its key, nor does
    one it starts on a folder already served (which is refused, so two servers never write one
    folder's records). Started from a terminal, it still prints it."""
    env = {**os.environ, "HOME": str(tmp_path / "home"), "XDG_DATA_HOME": str(tmp_path / "data")}
    app = {**env, "ACTUATOR_DESKTOP_MANAGED": "1"}

    def serve(environ: dict[str, str]) -> tuple[subprocess.Popen[str], int]:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        command = [
            sys.executable,
            "-m",
            "actuator.cli",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--root",
            str(tmp_path / "jobs"),
            "--token",
            TOKEN,
        ]
        process = subprocess.Popen(
            command, env=environ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        return process, port

    first, port = serve(app)
    try:
        answered = False
        deadline = time.monotonic() + 60.0
        while not answered and time.monotonic() < deadline and first.poll() is None:
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v0/version", headers=AUTH)
                with urllib.request.urlopen(req, timeout=2):
                    answered = True
            except OSError:
                time.sleep(0.1)
        assert answered, "the app's server did not start"
        second = serve(app)[0].communicate(timeout=60)[0]
        terminal = serve(env)[0].communicate(timeout=60)[0]
    finally:
        first.terminate()
        output = first.communicate(timeout=10)[0]
    assert "is already serving" in second, second
    for shown in (output, second):
        assert TOKEN not in shown, shown
    assert f"?token={TOKEN}" in terminal, terminal


def test_removing_a_run_removes_what_was_made_from_it_and_nothing_else(tmp_path):
    """A removal deletes folders, so what it selects is data loss where it is wrong: a run goes
    with its exports, pushes and judgings (named by ``job``, or by the model's path as the app's
    exports name it, and what was made from those), never with another run's, never with a run
    made from it, and a report folder outside the root stays with every file in it."""
    root, elsewhere = tmp_path / "jobs", tmp_path / "elsewhere"
    ids: dict[str, str] = {}

    def record(name, kind, *, job=None, model=None, again_from=None, out=None) -> Path:
        ids[name] = str(uuid.uuid4())
        report = out / ids[name] if out is not None else root / ids[name] / "report"
        (report / "export-adapter").mkdir(parents=True)
        (root / ids[name]).mkdir(parents=True, exist_ok=True)
        made = Job(
            ids[name],
            kind,
            str(report),
            str(model) if model is not None else "data.jsonl",
            [],
            EPOCH_TS,
            status="finished",
            exit_code=0,
            started_at=EPOCH_TS,
            finished_at=EPOCH_TS,
            again_from=ids[again_from] if again_from else None,
            request={"kind": kind, **({"job": ids[job]} if job else {})},
        )
        (root / ids[name] / "job.json").write_text(json.dumps(made.summary()), encoding="utf-8")
        return report / "export-adapter"

    run = record("run", "train")
    record("export", "export", model=run)  # the app's export names the model, not the job
    merged = record("merged", "export", job="run", model=run)
    record("gguf_of_merged", "export", model=merged)
    record("judged", "eval", job="run", model=run)
    record("pushed", "push", job="run", model=run)
    other = record("other", "train")
    record("other_export", "export", model=other)
    again = record("again", "train", again_from="run")
    record("again_export", "export", model=again)
    record("resumed", "resume", job="run", model=run.parent)
    record("orphan", "export", model=root / str(uuid.uuid4()) / "report" / "export-adapter")
    outer = record("outer", "train", out=elsewhere)
    inner = record("inner", "train", out=outer.parent / "inner")  # a report folder in another's
    record("inner_export", "export", model=inner)
    gone = {ids[name] for name in ("run", "export", "merged", "gguf_of_merged", "judged", "pushed")}

    store = JobStore(root)
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)

        def listed() -> set[str]:
            return {job["id"] for job in client.get("/v0/jobs", headers=AUTH).json()["jobs"]}

        assert client.delete(f"/v0/jobs/{ids['run']}", headers=AUTH).status_code == 204
        assert listed() == set(ids.values()) - gone
        assert not any((root / i).exists() for i in gone)
        assert all((root / i / "job.json").is_file() for i in set(ids.values()) - gone)
        assert not list(root.glob(".removing-*"))

        # One export alone, then a run whose report folder holds another run's report folder.
        assert client.delete(f"/v0/jobs/{ids['other_export']}", headers=AUTH).status_code == 204
        assert client.delete(f"/v0/jobs/{ids['outer']}", headers=AUTH).status_code == 204
        left = {"other", "again", "again_export", "resumed", "orphan", "inner", "inner_export"}
        assert listed() == {ids[name] for name in left}
        assert all((root / ids[name] / "job.json").is_file() for name in left)
        assert outer.is_dir() and inner.is_dir()
    finally:
        store.close()


def test_symlinked_uploads_root_and_entry_never_touch_the_target(tmp_path):
    """A linked ``.uploads`` folder, or a linked upload in it, is refused: the folder it points to
    is never listed as uploads, written into, or deleted."""
    victim = tmp_path / "victim"
    victim.mkdir()
    precious = victim / "keep.txt"
    precious.write_text("do not delete\n", encoding="utf-8")

    # Case A: .uploads itself is a link.
    root_a = tmp_path / "jobs-a"
    root_a.mkdir()
    (root_a / ".uploads").symlink_to(victim)
    store_a = JobStore(root_a)
    try:
        client = TestClient(create_app(store_a, token=TOKEN, port=8765), base_url=LOOPBACK)
        assert client.get("/v0/uploads", headers=AUTH).status_code == 400
        resp = client.post(
            "/v0/uploads",
            files={"file": ("rows.jsonl", b'{"prompt":"a","completion":"b"}\n')},
            headers=AUTH,
        )
        assert resp.status_code == 400
        assert sorted(p.name for p in victim.iterdir()) == ["keep.txt"]
        assert precious.read_text(encoding="utf-8") == "do not delete\n"
    finally:
        store_a.close()

    # Case B: .uploads/<id> is a link to the folder.
    root_b = tmp_path / "jobs-b"
    uploads_b = root_b / ".uploads"
    uploads_b.mkdir(parents=True)
    link_id = str(uuid.uuid4())
    (uploads_b / link_id).symlink_to(victim)
    store_b = JobStore(root_b)
    try:
        client = TestClient(create_app(store_b, token=TOKEN, port=8765), base_url=LOOPBACK)
        assert client.get("/v0/uploads", headers=AUTH).json()["uploads"] == []
        assert client.delete(f"/v0/uploads/{link_id}", headers=AUTH).status_code == 400
        assert (uploads_b / link_id).is_symlink()
        assert precious.read_text(encoding="utf-8") == "do not delete\n"
    finally:
        store_b.close()


def test_abliteration_is_locked_server_side_until_enabled_in_settings(tmp_path, monkeypatch):
    """Refusal removal (abliteration) and its heretic add-on must be refused server-side while
    ``allow_abliteration`` is off, and unlock immediately without a server restart once enabled."""
    from actuator.server import settings as server_settings
    from actuator.server.addons import AddonManager

    monkeypatch.delenv("ACTUATOR_ALLOW_ABLITERATION", raising=False)
    monkeypatch.setattr(server_settings, "path", lambda: tmp_path / "settings.json")
    monkeypatch.setattr(server_settings, "_started", None)

    store = JobStore(tmp_path / "jobs")
    addons = AddonManager(store.events, command_builder=lambda _spec: [sys.executable, "-c", "pass"])
    try:
        client = TestClient(
            create_app(store, token=TOKEN, port=8765, addon_manager=addons),
            base_url=LOOPBACK,
        )

        # Locked by default (no restart flag, no pending state).
        initial = client.get("/v0/settings", headers=AUTH)
        assert initial.status_code == 200
        abl = initial.json()["allow_abliteration"]
        assert abl == {
            "value": False,
            "saved": None,
            "set_by": None,
            "missing": False,
            "pending": False,
        }

        refused_job = client.post(
            "/v0/jobs",
            json={"kind": "abliterate", "model": "Qwen/Qwen3-0.6B"},
            headers=AUTH,
        )
        assert refused_job.status_code == 400
        assert refused_job.json()["error"]["code"] == "abliteration_locked"

        heretic = next(
            a for a in client.get("/v0/addons", headers=AUTH).json()["addons"] if a["name"] == "heretic"
        )
        assert heretic["locked"] is True
        assert heretic["locked_reason"]
        assert heretic["available"] is True

        refused_addon = client.post("/v0/addons/heretic/install", headers=AUTH)
        assert refused_addon.status_code == 400
        assert refused_addon.json()["error"]["code"] == "addon_locked"

        # Non-boolean values are refused cleanly.
        bad_type = client.post("/v0/settings", json={"allow_abliteration": "yes"}, headers=AUTH)
        assert bad_type.status_code == 400

        # Enabling takes effect immediately (pending=False) and unlocks both endpoints.
        enabled = client.post("/v0/settings", json={"allow_abliteration": True}, headers=AUTH)
        assert enabled.status_code == 200
        assert enabled.json()["allow_abliteration"]["value"] is True
        assert enabled.json()["allow_abliteration"]["saved"] is True
        assert enabled.json()["allow_abliteration"]["pending"] is False

        heretic_open = next(
            a for a in client.get("/v0/addons", headers=AUTH).json()["addons"] if a["name"] == "heretic"
        )
        assert heretic_open["locked"] is False
        assert heretic_open["locked_reason"] is None

        addon_ok = client.post("/v0/addons/heretic/install", headers=AUTH)
        assert addon_ok.status_code == 200

        # Job submission passes the lock check (may still hit engine check if uninstalled, never lock).
        monkeypatch.setattr("actuator.server.jobs.refuse_unequipped", lambda *_a, **_kw: None)
        monkeypatch.setattr(store, "_run", lambda _job: None)
        job_ok = client.post(
            "/v0/jobs",
            json={"kind": "abliterate", "model": "Qwen/Qwen3-0.6B"},
            headers=AUTH,
        )
        assert job_ok.status_code == 201

        # Turning off re-locks immediately without restart.
        disabled = client.post("/v0/settings", json={"allow_abliteration": False}, headers=AUTH)
        assert disabled.status_code == 200
        assert disabled.json()["allow_abliteration"]["value"] is False
        assert disabled.json()["allow_abliteration"]["pending"] is False

        assert (
            client.post(
                "/v0/jobs",
                json={"kind": "abliterate", "model": "Qwen/Qwen3-0.6B"},
                headers=AUTH,
            ).json()["error"]["code"]
            == "abliteration_locked"
        )
        assert (
            client.post("/v0/addons/heretic/install", headers=AUTH).json()["error"]["code"]
            == "addon_locked"
        )
    finally:
        store.close()

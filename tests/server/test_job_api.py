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
    env = {
        **os.environ,
        "HOME": str(tmp_path / "home"),
        "USERPROFILE": str(tmp_path / "home"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "LOCALAPPDATA": str(tmp_path / "local"),
        "APPDATA": str(tmp_path / "roaming"),
    }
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
    from actuator.server.addons import AddonManager

    monkeypatch.delenv("ACTUATOR_ALLOW_ABLITERATION", raising=False)
    for var, sub in (
        ("HOME", "home"),
        ("USERPROFILE", "home"),
        ("XDG_DATA_HOME", "data"),
        ("XDG_CONFIG_HOME", "config"),
        ("LOCALAPPDATA", "local"),
        ("APPDATA", "roaming"),
    ):
        monkeypatch.setenv(var, str(tmp_path / sub))

    store = JobStore(tmp_path / "jobs")
    addons = AddonManager(
        store.events, command_builder=lambda _spec: [sys.executable, "-c", "pass"]
    )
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
            a
            for a in client.get("/v0/addons", headers=AUTH).json()["addons"]
            if a["name"] == "heretic"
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
            a
            for a in client.get("/v0/addons", headers=AUTH).json()["addons"]
            if a["name"] == "heretic"
        )
        assert heretic_open["locked"] is False
        assert heretic_open["locked_reason"] is None

        addon_ok = client.post("/v0/addons/heretic/install", headers=AUTH)
        assert addon_ok.status_code == 200

        # Job submission clears the lock check (fails later on missing model, never abliteration_locked).
        unlocked_job = client.post("/v0/jobs", json={"kind": "abliterate"}, headers=AUTH)
        assert unlocked_job.status_code == 400
        assert unlocked_job.json()["error"]["code"] != "abliteration_locked"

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


def _finished_export(root: Path, fill) -> tuple[str, Path]:
    """A finished export's record in ``root``, its report folder filled by ``fill(report)``."""
    job_id = str(uuid.uuid4())
    report = root / job_id / "report"
    (root / job_id).mkdir(parents=True)
    fill(report)
    made = Job(
        job_id,
        "export",
        str(report),
        str(root / "model"),
        [],
        EPOCH_TS,
        status="finished",
        exit_code=0,
        started_at=EPOCH_TS,
        finished_at=EPOCH_TS,
        request={"kind": "export", "format": "adapter"},
    )
    (root / job_id / "job.json").write_text(json.dumps(made.summary()), encoding="utf-8")
    return job_id, report


def _adapter(report: Path) -> None:
    report.mkdir()
    (report / "adapter_model.safetensors").write_bytes(b"weights")


def test_an_exports_files_leave_only_with_the_key_or_a_ticket_for_that_download_once(
    tmp_path,
):
    """A download sends model weights to whoever asks, so it needs the key (header or cookie) or
    a ticket the app made with the key: for that one export, used once, within its time, and
    for its download alone."""
    from actuator.server import download

    root = tmp_path / "jobs"
    first, _ = _finished_export(root, _adapter)
    second, _ = _finished_export(root, _adapter)
    store = JobStore(root)
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
        at = f"/v0/jobs/{first}/artifact"

        assert client.get(at).status_code == 401
        assert client.post(f"{at}/ticket").status_code == 401
        assert client.get(at, params={"ticket": "made-up"}).status_code == 401
        assert client.get(at, headers=AUTH).status_code == 200

        ticket = client.post(f"{at}/ticket", headers=AUTH).json()["ticket"]
        # Another export's download, or another route of this one, does not take it.
        assert (
            client.get(f"/v0/jobs/{second}/artifact", params={"ticket": ticket}).status_code == 401
        )
        assert client.get(f"/v0/jobs/{first}/log", params={"ticket": ticket}).status_code == 401
        assert client.get(at, params={"ticket": ticket}).status_code == 200
        assert client.get(at, params={"ticket": ticket}).status_code == 401  # used

        expired = download.Tickets()
        expired.seconds = 0.0
        late = expired.issue(first)
        assert not expired.take(late, first)  # expired
    finally:
        store.close()


def test_a_download_never_follows_a_link_out_of_the_exports_folder(tmp_path):
    """A link in an export's folder, the folder itself a link, or its one GGUF file a link, is
    refused, and nothing of what it points to is sent."""
    secret = tmp_path / "secret.txt"
    secret.write_text("private key material\n", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "adapter_model.safetensors").write_text("not this export's\n", encoding="utf-8")

    def linked_inside(report: Path) -> None:
        _adapter(report)
        (report / "notes.txt").symlink_to(secret)

    def linked_folder(report: Path) -> None:
        report.symlink_to(elsewhere, target_is_directory=True)

    def linked_gguf(report: Path) -> None:
        report.mkdir()
        (report / "model.gguf").symlink_to(secret)

    def broken_gguf(report: Path) -> None:
        report.mkdir()
        (report / "model.gguf").symlink_to(tmp_path / "does-not-exist.gguf")

    root = tmp_path / "jobs"
    made = [_finished_export(root, fill)[0] for fill in (linked_inside, linked_folder, linked_gguf)]
    broken_id = _finished_export(root, broken_gguf)[0]
    store = JobStore(root)
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
        listing = client.get("/v0/jobs", headers=AUTH)
        assert listing.status_code == 200
        for job_id in made:
            at = f"/v0/jobs/{job_id}/artifact"
            refused = client.get(at, headers=AUTH)
            assert refused.status_code == 400, (job_id, refused.status_code)
            assert b"private key material" not in refused.content
            assert b"not this export" not in refused.content
            assert client.post(f"{at}/ticket", headers=AUTH).status_code == 400
        assert client.get(f"/v0/jobs/{broken_id}/artifact", headers=AUTH).status_code == 404
        assert client.post(f"/v0/jobs/{broken_id}/artifact/ticket", headers=AUTH).status_code == 404
        assert secret.read_text(encoding="utf-8") == "private key material\n"
    finally:
        store.close()


def test_preview_source_text_refusal_never_leaks_temp_paths(tmp_path: Path) -> None:
    """Preview error messages scrub server temp directories (including symlinked macOS /private)."""
    from actuator.server.api import _sanitize_preview_source_text

    preview_dir = tmp_path / "actuator-preview-xyz"
    preview_dir.mkdir()
    src_file = preview_dir / "source.jsonl"
    src_file.write_text('{"prompt":"hi","response":"hello"}\n', encoding="utf-8")
    resolved_msg = f"Refused: {src_file.resolve()} is not a Harbor directory"
    sanitized = _sanitize_preview_source_text(
        resolved_msg,
        source=str(src_file),
        folder=preview_dir,
        display_source="my_rows.jsonl",
    )
    assert sanitized == "Refused: my_rows.jsonl is not a Harbor directory"
    assert "/private" not in sanitized

    store = JobStore(tmp_path / "jobs")
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
        resp = client.post(
            "/v0/train/preview",
            json={
                "source_text": "not-valid-json\n",
                "source_name": "pasted_sample.jsonl",
                "model": "Qwen/Qwen3-1.7B",
            },
            headers=AUTH,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["refused"] is not None
        msg = body["refused"]["message"]
        assert "actuator-preview-" not in msg
        assert "/var/folders" not in msg
        assert "/private" not in msg
    finally:
        store.close()


def test_verify_harness_patch_dir_blocks_symlink_sibling_tamper_and_unsealed_zip(
    tmp_path: Path,
) -> None:
    """Harness patch verification rejects symlinks, sibling hijacks, SHA-256 tamper, and unsealed zips."""
    from types import SimpleNamespace

    from actuator.audit._shipgate_core import GateVerdict
    from actuator.audit.evidence import bundle_for
    from actuator.audit.receipt import build_receipt, write_receipt
    from actuator.harness._refine_runtime import _atomic_promote_patch
    from actuator.harness.contracts import HarnessSurface
    from actuator.server.summary import harness_artifact_info, verify_harness_patch_dir

    editable = tmp_path / "editable"
    (editable / "skills").mkdir(parents=True)
    (editable / "system_prompt.md").write_text("Base prompt.\n", encoding="utf-8")
    (editable / "skills" / "real.md").write_text("# Skill\n", encoding="utf-8")
    os.symlink("real.md", editable / "skills" / "alias.md")

    def _seal(run_dir: Path, art: Path) -> None:
        proxy = SimpleNamespace(
            run=SimpleNamespace(id="p1", seed=42),
            model="org/tiny",
            transform=SimpleNamespace(
                kind="pipeline:harness_refine",
                dataset="harbor:demo",
                backend="pipeline",
                reward=None,
                tools=None,
                environment="harbor:demo",
            ),
        )
        gate = GateVerdict(
            status="passed",
            certified=True,
            blocks_export=False,
            reason="ok",
            checks=(),
            tolerance=0.0,
            alpha=0.05,
            strict_gate=False,
            verdict="improved",
        )
        ev1 = bundle_for(
            "the untouched model's measurement",
            root=run_dir,
            artifacts=[art],
            comparison={"test_reads": 1},
        )
        ev2 = bundle_for(
            "the ship-gate verdict",
            root=run_dir,
            artifacts=[art],
            comparison={"status": "passed", "artifact_kind": "harness_patch"},
        )
        write_receipt(
            run_dir,
            build_receipt(
                recipe=proxy,
                config={"steps": [{"id": "r", "kind": "harness_refine"}]},
                outcomes=(),
                gate=gate,
                stages=[],
                evidence=(ev1, ev2),
                export={"performed": True, "blocked": False, "mode": "harness_patch"},
                artifact_kind="harness_patch",
            ),
        )

    run_dir = tmp_path / "jobs" / "promoted"
    promoted = _atomic_promote_patch(
        out_dir=run_dir,
        surface=HarnessSurface(
            editable_root=editable, allowlisted_paths=("system_prompt.md", "skills")
        ),
        candidate_files={"system_prompt.md": "Improved prompt.\n"},
        changed_files=("system_prompt.md",),
        diff_text="--- a/system_prompt.md\n+++ b/system_prompt.md\n+Improved prompt.\n",
        metadata={"patch_id": "p1", "engine": "gepa"},
    )
    assert not (promoted / "skills" / "alias.md").is_symlink()
    _seal(run_dir, promoted / "manifest.json")
    assert verify_harness_patch_dir(run_dir, promoted)[0] is True

    (promoted / "system_prompt.md").write_text("Tampered!\n", encoding="utf-8")
    assert verify_harness_patch_dir(run_dir, promoted)[0] is False
    (promoted / "system_prompt.md").write_text("Improved prompt.\n", encoding="utf-8")

    (secret := tmp_path / "host_secret.txt").write_text("secret\n", encoding="utf-8")
    (promoted / "leak.txt").symlink_to(secret)
    assert verify_harness_patch_dir(run_dir, promoted)[0] is False
    (promoted / "leak.txt").unlink()
    (sibling_dir := tmp_path / "jobs" / "sibling_patch").mkdir(parents=True)
    (sibling_dir / "patch.diff").write_text("x\n", encoding="utf-8")
    assert verify_harness_patch_dir(run_dir, sibling_dir)[0] is False

    (sib_meta := promoted / "patch_metadata.json").write_text(
        json.dumps({"engine": "hijacked", "dev_score_after": 0.99}), encoding="utf-8"
    )
    assert verify_harness_patch_dir(run_dir, promoted)[0] is False
    info = harness_artifact_info(run_dir, verified_ok=True, receipt_artifact_kind="harness_patch")
    assert info is not None and info["verified"] is False and info["engine"] == "gepa"
    sib_meta.unlink()

    # Unsealed patch with valid receipt (not sealing harness_patch files) blocked by verify & /artifact zip download.
    jobs_root, jid = tmp_path / "unsealed_jobs", str(uuid.uuid4())
    rep = jobs_root / jid / "report"
    (unsealed := rep / "harness_patch").mkdir(parents=True)
    (unsealed / "patch.diff").write_text("+edit\n", encoding="utf-8")
    (marker := rep / "marker.txt").write_text("ok\n", encoding="utf-8")
    _seal(rep, marker)
    assert verify_harness_patch_dir(rep, unsealed)[0] is False
    made = Job(
        jid,
        "recipe",
        str(rep),
        "",
        [],
        EPOCH_TS,
        status="finished",
        exit_code=0,
        started_at=EPOCH_TS,
        finished_at=EPOCH_TS,
        request={"kind": "recipe"},
    )
    (jobs_root / jid / "job.json").write_text(json.dumps(made.summary()), encoding="utf-8")
    store = JobStore(jobs_root)
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
        resp = client.get(f"/v0/jobs/{jid}/artifact", headers=AUTH)
        assert resp.status_code == 400 and resp.json()["refusal"]["code"] == "bundle_unverified"
    finally:
        store.close()


def test_validate_source_yaml_catalog_confinement_and_secret_ini_redaction(tmp_path: Path) -> None:
    """/v0/validate returns source_yaml ONLY for built-in catalog files and redacts non-catalog parse errors."""
    store = JobStore(tmp_path / "jobs")
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
        cat_file = Path("recipes/catalog/sft/qwen3-4b-qlora.yaml")
        r_cat = client.post("/v0/validate", json={"source_path": str(cat_file)}, headers=AUTH)
        assert r_cat.status_code == 200 and r_cat.json()["source_yaml"] == cat_file.read_text(
            encoding="utf-8"
        )

        (secret_plain := tmp_path / "secret.txt").write_text(
            "SECRET_API_KEY=sk-top-secret-12345\n", encoding="utf-8"
        )
        r_plain = client.post("/v0/validate", json={"source_path": str(secret_plain)}, headers=AUTH)
        assert r_plain.json()["source_yaml"] is None and "sk-top-secret-12345" not in r_plain.text

        (ext_yaml := tmp_path / "external.yaml").write_text(
            "model: Qwen/Qwen3-4B\nsteps:\n  - id: b\n    kind: company_brain\n", encoding="utf-8"
        )
        assert (
            client.post("/v0/validate", json={"source_path": str(ext_yaml)}, headers=AUTH).json()[
                "source_yaml"
            ]
            is None
        )

        (secret_ini := tmp_path / "aws_creds.ini").write_text(
            "[default]\naws_access_key_id = AKIASECRETKEYVALUE:bad:yaml\n", encoding="utf-8"
        )
        r_ini = client.post("/v0/validate", json={"source_path": str(secret_ini)}, headers=AUTH)
        assert r_ini.status_code == 400 and "AKIASECRETKEYVALUE" not in r_ini.text
    finally:
        store.close()

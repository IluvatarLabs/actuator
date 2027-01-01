# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""What the job server must never do: answer a caller without its key or from another site,
print its key where the app keeps its log, or delete a folder a removal did not ask for."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from actuator.server.api import create_app
from actuator.server.jobs import JobStore

TOKEN = "job-api-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
LOOPBACK = "http://127.0.0.1:8765"


def _mk_client(
    store: JobStore,
    *,
    allow_remote: bool = False,
    base_url: str = LOOPBACK,
    peer: tuple[str, int] | None = None,
    token: str | None = TOKEN,
    public_hosts: tuple[str, ...] | None = None,
) -> TestClient:
    app = create_app(
        store, token=token, port=8765, allow_remote=allow_remote, public_hosts=public_hosts
    )
    kw: dict[str, Any] = {"base_url": base_url}
    if peer is not None:
        kw["client"] = peer
    return TestClient(app, **kw)


@contextmanager
def _api(root: Path, **kw: Any) -> Iterator[TestClient]:
    store = JobStore(root)
    try:
        yield _mk_client(store, **kw)
    finally:
        store.close()


def _val(client: TestClient, headers: dict[str, str]) -> Any:
    return client.post("/v0/validate", json={"source_text": "foo: bar"}, headers=headers)


def _ver(client: TestClient, headers: dict[str, str] | None = None) -> int:
    return client.get("/v0/version", headers=headers or {}).status_code


def test_only_a_caller_with_the_key_and_on_this_computer_reaches_the_server(tmp_path: Path) -> None:
    """Reject missing key, DNS rebinding, cross-site CSRF, cookie riding, and forged proxy headers."""
    store = JobStore(tmp_path / "jobs")
    try:
        local = _mk_client(store)
        unauth = local.get("/v0/version")
        assert unauth.status_code == 401 and unauth.headers.get("x-frame-options") == "DENY"
        assert "default-src 'self'" in unauth.headers.get("content-security-policy", "")

        first = local.get(f"/?token={TOKEN}", follow_redirects=False)
        cookie_hdr = first.headers.get("set-cookie", "")
        assert (
            first.status_code == 303 and "HttpOnly" in cookie_hdr and "SameSite=Lax" in cookie_hdr
        )
        cookie = {"Cookie": f"actuator-token-8765={TOKEN}"}
        assert _ver(local, cookie) == 200
        assert _ver(local, {**AUTH, "Host": "evil.example:8765"}) == 403
        assert _val(local, {**AUTH, "Origin": "https://evil.example"}).status_code == 403
        for origin in ("https://evil.example", "null"):
            assert _ver(local, {**cookie, "Origin": origin}) == 401
        assert _ver(local, {**cookie, "Origin": LOOPBACK}) == 200

        remote = _mk_client(store, allow_remote=True, base_url="http://gpu-box.lan:8765")
        assert _ver(remote) == 401 and _ver(remote, AUTH) == 200
        bad_opt = remote.options("/v0/validate", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-credentials" not in bad_opt.headers
        desk_opt = remote.options("/v0/validate", headers={"Origin": "tauri://localhost"})
        assert desk_opt.headers.get("access-control-allow-credentials") == "true"
        forged = _val(
            remote, {"Origin": "https://evil.example", "Authorization": "Bearer wrong", **cookie}
        )
        assert (
            forged.status_code == 403 and "access-control-allow-credentials" not in forged.headers
        )
        assert _ver(remote, {"Origin": "https://evil.example", **cookie}) == 401
        legit = _val(remote, {"Origin": "https://studio.example", **AUTH})
        assert legit.status_code == 200 and "access-control-allow-credentials" not in legit.headers

        colab_host = "abc.colab.googleusercontent.com"
        colab = {
            "Host": "127.0.0.1:8765",
            "X-Forwarded-Host": colab_host,
            "Origin": f"https://{colab_host}",
            **cookie,
        }
        proxy_remote = _mk_client(store, allow_remote=True, peer=("127.0.0.1", 50000))
        chained = {**colab, "X-Forwarded-Host": f"{colab_host}, internal.proxy"}
        assert _val(proxy_remote, chained).status_code == 200 and _ver(proxy_remote, colab) == 200
        assert _val(proxy_remote, {**colab, "Origin": "https://evil.example"}).status_code == 403

        non_loopback = _mk_client(store, allow_remote=True, peer=("198.51.100.10", 50000))
        assert _val(non_loopback, colab).status_code == 403

        proxy_local = _mk_client(store, allow_remote=False, peer=("127.0.0.1", 50000))
        assert _val(proxy_local, colab).status_code == 403 and _ver(proxy_local, colab) == 401
    finally:
        store.close()


def test_the_apps_server_never_writes_its_key_into_its_output(
    tmp_path: Path, isolate_home: None
) -> None:
    """Desktop-managed servers never log their bearer token; terminal servers still print it."""
    env = dict(os.environ)
    app_env = {**env, "ACTUATOR_DESKTOP_MANAGED": "1"}

    def serve(environ: dict[str, str]) -> tuple[subprocess.Popen[str], int]:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        base = [sys.executable, "-m", "actuator.cli", "serve", "--host", "127.0.0.1"]
        cmd = [*base, "--port", str(port), "--root", str(tmp_path / "jobs"), "--token", TOKEN]
        return subprocess.Popen(
            cmd, env=environ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ), port

    first, port = serve(app_env)
    try:
        answered = False
        deadline = time.monotonic() + 60.0
        probe_req = urllib.request.Request(f"http://127.0.0.1:{port}/v0/version", headers=AUTH)
        while not answered and time.monotonic() < deadline and first.poll() is None:
            try:
                with urllib.request.urlopen(probe_req, timeout=2):
                    answered = True
            except OSError:
                time.sleep(0.1)
        assert answered, "the app's server did not start"
        second = serve(app_env)[0].communicate(timeout=60)[0]
        terminal = serve(env)[0].communicate(timeout=60)[0]
    finally:
        first.terminate()
        output = first.communicate(timeout=10)[0]
    assert "is already serving" in second, second
    assert TOKEN not in output and TOKEN not in second and f"?token={TOKEN}" in terminal


def test_removing_a_run_removes_what_was_made_from_it_and_nothing_else(
    tmp_path: Path, write_job_record: Any
) -> None:
    """Deleting a run removes only its own exports/pushes/evals and never touches external folders."""
    root = tmp_path / "jobs"
    elsewhere = tmp_path / "elsewhere"
    ids: dict[str, str] = {}

    def record(
        name: str,
        kind: str,
        *,
        job: str | None = None,
        model: Any = None,
        again_from: str | None = None,
        out: Path | None = None,
    ) -> Path:
        jid = str(uuid.uuid4())
        ids[name] = jid
        report = out / jid if out is not None else root / jid / "report"
        (report / "export-adapter").mkdir(parents=True)
        src = str(model) if model is not None else "data.jsonl"
        req = {"kind": kind, **({"job": ids[job]} if job else {})}
        again_id = ids[again_from] if again_from else None
        write_job_record(
            root, kind, job_id=jid, report=report, source=src, again_from=again_id, request=req
        )
        return report / "export-adapter"

    run = record("run", "train")
    record("export", "export", model=run)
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
    inner = record("inner", "train", out=outer.parent / "inner")
    record("inner_export", "export", model=inner)
    gone = {ids[name] for name in ("run", "export", "merged", "gguf_of_merged", "judged", "pushed")}

    with _api(root) as client:

        def listed() -> set[str]:
            return {job["id"] for job in client.get("/v0/jobs", headers=AUTH).json()["jobs"]}

        assert client.delete(f"/v0/jobs/{ids['run']}", headers=AUTH).status_code == 204
        assert listed() == set(ids.values()) - gone
        assert not any((root / i).exists() for i in gone)
        assert all((root / i / "job.json").is_file() for i in set(ids.values()) - gone)
        assert not list(root.glob(".removing-*"))

        assert client.delete(f"/v0/jobs/{ids['other_export']}", headers=AUTH).status_code == 204
        assert client.delete(f"/v0/jobs/{ids['outer']}", headers=AUTH).status_code == 204
        left = {"other", "again", "again_export", "resumed", "orphan", "inner", "inner_export"}
        assert listed() == {ids[name] for name in left}
        assert all((root / ids[name] / "job.json").is_file() for name in left)
        assert outer.is_dir() and inner.is_dir()


def test_symlinked_uploads_root_and_entry_never_touch_the_target(tmp_path: Path) -> None:
    """Symlinked ``.uploads`` roots or entries are refused without touching their target."""
    victim = tmp_path / "victim"
    victim.mkdir()
    precious = victim / "keep.txt"
    precious.write_text("do not delete\n", encoding="utf-8")

    root_a = tmp_path / "jobs-a"
    root_a.mkdir()
    (root_a / ".uploads").symlink_to(victim)
    with _api(root_a) as client:
        assert client.get("/v0/uploads", headers=AUTH).status_code == 400
        resp = client.post(
            "/v0/uploads",
            files={"file": ("rows.jsonl", b'{"prompt":"a","completion":"b"}\n')},
            headers=AUTH,
        )
        assert resp.status_code == 400
        assert sorted(p.name for p in victim.iterdir()) == ["keep.txt"]
        assert precious.read_text(encoding="utf-8") == "do not delete\n"

    root_b = tmp_path / "jobs-b"
    uploads_b = root_b / ".uploads"
    uploads_b.mkdir(parents=True)
    link_id = str(uuid.uuid4())
    (uploads_b / link_id).symlink_to(victim)
    with _api(root_b) as client:
        assert client.get("/v0/uploads", headers=AUTH).json()["uploads"] == []
        assert client.delete(f"/v0/uploads/{link_id}", headers=AUTH).status_code == 400
        assert (uploads_b / link_id).is_symlink() and precious.read_text(
            encoding="utf-8"
        ) == "do not delete\n"


def test_abliteration_is_locked_server_side_until_enabled_in_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolate_home: None
) -> None:
    """Abliteration and its heretic add-on stay locked server-side until enabled in settings."""
    monkeypatch.delenv("ACTUATOR_ALLOW_ABLITERATION", raising=False)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/uv").symlink_to(shutil.which("true"))  # the add-on's install does nothing
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    with _api(tmp_path / "jobs") as client:

        def post(path: str, payload: Any = None) -> Any:
            return client.post(path, json=payload, headers=AUTH)

        def _heretic() -> dict[str, Any]:
            addons = client.get("/v0/addons", headers=AUTH).json()["addons"]
            return next(a for a in addons if a["name"] == "heretic")

        initial = client.get("/v0/settings", headers=AUTH)
        assert initial.status_code == 200 and initial.json()["allow_abliteration"] == {
            "value": False,
            "saved": None,
            "set_by": None,
            "missing": False,
            "pending": False,
        }

        abl_job = {"kind": "abliterate", "model": "Qwen/Qwen3-0.6B"}
        r_job = post("/v0/jobs", abl_job)
        assert r_job.status_code == 400 and r_job.json()["error"]["code"] == "abliteration_locked"
        heretic = _heretic()
        assert heretic["locked"] is True and heretic["locked_reason"] and heretic["available"]
        r_addon = post("/v0/addons/heretic/install")
        assert r_addon.status_code == 400 and r_addon.json()["error"]["code"] == "addon_locked"
        assert post("/v0/settings", {"allow_abliteration": "yes"}).status_code == 400

        enabled = post("/v0/settings", {"allow_abliteration": True})
        e_abl = enabled.json()["allow_abliteration"]
        assert enabled.status_code == 200 and e_abl["value"] is True
        assert e_abl["saved"] is True and e_abl["pending"] is False
        heretic_open = _heretic()
        assert heretic_open["locked"] is False and heretic_open["locked_reason"] is None
        assert post("/v0/addons/heretic/install").status_code == 200
        unlocked = post("/v0/jobs", {"kind": "abliterate"})
        assert (
            unlocked.status_code == 400
            and unlocked.json()["error"]["code"] != "abliteration_locked"
        )

        disabled = post("/v0/settings", {"allow_abliteration": False})
        d_abl = disabled.json()["allow_abliteration"]
        assert disabled.status_code == 200 and d_abl["value"] is False and d_abl["pending"] is False
        assert post("/v0/jobs", abl_job).json()["error"]["code"] == "abliteration_locked"
        assert post("/v0/addons/heretic/install").json()["error"]["code"] == "addon_locked"


def _finished_export(write_job_record: Any, root: Path, fill: Any) -> tuple[str, Path]:
    jid, report = write_job_record(
        root, "export", source=str(root / "model"), request={"kind": "export", "format": "adapter"}
    )
    fill(report)
    return jid, report


def _adapter(report: Path) -> None:
    report.mkdir()
    (report / "adapter_model.safetensors").write_bytes(b"weights")


def test_an_exports_files_leave_only_with_the_key_or_a_ticket_for_that_download_once(
    tmp_path: Path, write_job_record: Any
) -> None:
    """Downloads require auth or a single-use, job-scoped, unexpired ticket."""
    from actuator.server import download

    root = tmp_path / "jobs"
    first, _ = _finished_export(write_job_record, root, _adapter)
    second, _ = _finished_export(write_job_record, root, _adapter)
    with _api(root) as client:
        at = f"/v0/jobs/{first}/artifact"
        assert client.get(at).status_code == 401 and client.post(f"{at}/ticket").status_code == 401
        assert client.get(at, params={"ticket": "made-up"}).status_code == 401
        assert client.get(at, headers=AUTH).status_code == 200

        ticket = client.post(f"{at}/ticket", headers=AUTH).json()["ticket"]
        assert (
            client.get(f"/v0/jobs/{second}/artifact", params={"ticket": ticket}).status_code == 401
        )
        assert client.get(f"/v0/jobs/{first}/log", params={"ticket": ticket}).status_code == 401
        assert client.get(at, params={"ticket": ticket}).status_code == 200
        assert client.get(at, params={"ticket": ticket}).status_code == 401

        expired = download.Tickets()
        expired.seconds = 0.0
        assert not expired.take(expired.issue(first), first)


def test_a_download_never_follows_a_link_out_of_the_exports_folder(
    tmp_path: Path, write_job_record: Any
) -> None:
    """Symlinks in or as an export folder or GGUF file are refused without leaking targets."""
    secret = tmp_path / "secret.txt"
    secret.write_text("private key material\n", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "adapter_model.safetensors").write_text("not this export's\n", encoding="utf-8")

    def linked_inside(rep: Path) -> None:
        _adapter(rep)
        (rep / "notes.txt").symlink_to(secret)

    def linked_folder(rep: Path) -> None:
        rep.symlink_to(elsewhere, target_is_directory=True)

    def linked_gguf(rep: Path) -> None:
        rep.mkdir()
        (rep / "model.gguf").symlink_to(secret)

    def broken_gguf(rep: Path) -> None:
        rep.mkdir()
        (rep / "model.gguf").symlink_to(tmp_path / "does-not-exist.gguf")

    root = tmp_path / "jobs"
    made = [
        _finished_export(write_job_record, root, fn)[0]
        for fn in (linked_inside, linked_folder, linked_gguf)
    ]
    broken_id, _ = _finished_export(write_job_record, root, broken_gguf)
    with _api(root) as client:
        assert client.get("/v0/jobs", headers=AUTH).status_code == 200
        for job_id in made:
            at = f"/v0/jobs/{job_id}/artifact"
            refused = client.get(at, headers=AUTH)
            assert refused.status_code == 400 and b"private key material" not in refused.content
            assert b"not this export" not in refused.content
            assert client.post(f"{at}/ticket", headers=AUTH).status_code == 400
        assert client.get(f"/v0/jobs/{broken_id}/artifact", headers=AUTH).status_code == 404
        assert client.post(f"/v0/jobs/{broken_id}/artifact/ticket", headers=AUTH).status_code == 404
        assert secret.read_text(encoding="utf-8") == "private key material\n"


def test_preview_source_text_refusal_never_leaks_temp_paths(tmp_path: Path) -> None:
    """Preview error messages scrub server temp directories (including symlinked macOS /private)."""
    from actuator.server.api import _sanitize_preview_source_text

    preview_dir = tmp_path / "actuator-preview-xyz"
    preview_dir.mkdir()
    src_file = preview_dir / "source.jsonl"
    src_file.write_text('{"prompt":"hi","response":"hello"}\n', encoding="utf-8")
    sanitized = _sanitize_preview_source_text(
        f"Refused: {src_file.resolve()} is not a Harbor directory",
        source=str(src_file),
        folder=preview_dir,
        display_source="my_rows.jsonl",
    )
    assert (
        sanitized == "Refused: my_rows.jsonl is not a Harbor directory"
        and "/private" not in sanitized
    )

    with _api(tmp_path / "jobs") as client:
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
        msg = resp.json()["refused"]["message"]
        assert (
            "actuator-preview-" not in msg and "/var/folders" not in msg and "/private" not in msg
        )


def test_verify_harness_patch_dir_blocks_symlink_sibling_tamper_and_unsealed_zip(
    tmp_path: Path, write_job_record: Any
) -> None:
    """Harness patch verification rejects symlinks, sibling hijacks, SHA-256 tamper, and unsealed zips."""
    from actuator.audit.shipgate import GateVerdict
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
        tr_kw = {
            "kind": "pipeline:harness_refine",
            "dataset": "harbor:demo",
            "backend": "pipeline",
            "reward": None,
            "tools": None,
            "environment": "harbor:demo",
        }
        proxy = SimpleNamespace(
            run=SimpleNamespace(id="p1", seed=42),
            model="org/tiny",
            transform=SimpleNamespace(**tr_kw),
        )
        gate = GateVerdict("passed", True, False, "ok", (), 0.0, 0.05, False, verdict="improved")
        c1 = {"test_reads": 1}
        c2 = {"status": "passed", "artifact_kind": "harness_patch"}
        ev = (
            bundle_for(
                "the untouched model's measurement", root=run_dir, artifacts=[art], comparison=c1
            ),
            bundle_for("the ship-gate verdict", root=run_dir, artifacts=[art], comparison=c2),
        )
        cfg = {"steps": [{"id": "r", "kind": "harness_refine"}]}
        exp = {"performed": True, "blocked": False, "mode": "harness_patch"}
        rec = build_receipt(
            recipe=proxy,
            config=cfg,
            outcomes=(),
            gate=gate,
            stages=[],
            evidence=ev,
            export=exp,
            artifact_kind="harness_patch",
        )
        write_receipt(run_dir, rec)

    run_dir = tmp_path / "jobs" / "promoted"
    surface = HarnessSurface(
        editable_root=editable, allowlisted_paths=("system_prompt.md", "skills")
    )
    diff = "--- a/system_prompt.md\n+++ b/system_prompt.md\n+Improved prompt.\n"
    meta = {"patch_id": "p1", "engine": "gepa"}
    cand = {"system_prompt.md": "Improved prompt.\n"}
    promoted = _atomic_promote_patch(
        out_dir=run_dir,
        surface=surface,
        candidate_files=cand,
        changed_files=("system_prompt.md",),
        diff_text=diff,
        metadata=meta,
    )
    assert not (promoted / "skills" / "alias.md").is_symlink()
    _seal(run_dir, promoted / "manifest.json")
    assert verify_harness_patch_dir(run_dir, promoted)[0] is True

    (promoted / "system_prompt.md").write_text("Tampered!\n", encoding="utf-8")
    assert verify_harness_patch_dir(run_dir, promoted)[0] is False
    (promoted / "system_prompt.md").write_text("Improved prompt.\n", encoding="utf-8")

    secret = tmp_path / "host_secret.txt"
    secret.write_text("secret\n", encoding="utf-8")
    (promoted / "leak.txt").symlink_to(secret)
    assert verify_harness_patch_dir(run_dir, promoted)[0] is False
    (promoted / "leak.txt").unlink()
    sibling_dir = tmp_path / "jobs" / "sibling_patch"
    sibling_dir.mkdir(parents=True)
    (sibling_dir / "patch.diff").write_text("x\n", encoding="utf-8")
    assert verify_harness_patch_dir(run_dir, sibling_dir)[0] is False

    sib_meta = promoted / "patch_metadata.json"
    sib_meta.write_text(
        json.dumps({"engine": "hijacked", "dev_score_after": 0.99}), encoding="utf-8"
    )
    assert verify_harness_patch_dir(run_dir, promoted)[0] is False
    info = harness_artifact_info(run_dir, verified_ok=True, receipt_artifact_kind="harness_patch")
    assert info is not None and info["verified"] is False and info["engine"] == "gepa"
    sib_meta.unlink()

    jobs_root = tmp_path / "unsealed_jobs"
    jid, rep = write_job_record(jobs_root, "recipe", source="", request={"kind": "recipe"})
    unsealed = rep / "harness_patch"
    unsealed.mkdir(parents=True)
    (unsealed / "patch.diff").write_text("+edit\n", encoding="utf-8")
    marker = rep / "marker.txt"
    marker.write_text("ok\n", encoding="utf-8")
    _seal(rep, marker)
    assert verify_harness_patch_dir(rep, unsealed)[0] is False
    with _api(jobs_root) as client:
        resp = client.get(f"/v0/jobs/{jid}/artifact", headers=AUTH)
        assert resp.status_code == 400 and resp.json()["refusal"]["code"] == "bundle_unverified"


def test_validate_source_yaml_catalog_confinement_and_secret_ini_redaction(tmp_path: Path) -> None:
    """/v0/validate returns source_yaml ONLY for built-in catalog files and redacts non-catalog parse errors."""
    with _api(tmp_path / "jobs") as client:

        def val(path: Path) -> Any:
            return client.post("/v0/validate", json={"source_path": str(path)}, headers=AUTH)

        cat_file = Path("recipes/catalog/sft/qwen3-4b-qlora.yaml")
        r_cat = val(cat_file)
        assert r_cat.status_code == 200 and r_cat.json()["source_yaml"] == cat_file.read_text(
            "utf-8"
        )

        secret_plain = tmp_path / "secret.txt"
        secret_plain.write_text("SECRET_API_KEY=sk-top-secret-12345\n", encoding="utf-8")
        r_plain = val(secret_plain)
        assert r_plain.json()["source_yaml"] is None and "sk-top-secret-12345" not in r_plain.text

        ext_yaml = tmp_path / "external.yaml"
        ext_yaml.write_text(
            "model: Qwen/Qwen3-4B\nsteps:\n  - id: b\n    kind: company_brain\n", "utf-8"
        )
        assert val(ext_yaml).json()["source_yaml"] is None

        secret_ini = tmp_path / "aws_creds.ini"
        secret_ini.write_text(
            "[default]\naws_access_key_id = AKIASECRETKEYVALUE:bad:yaml\n", "utf-8"
        )
        r_ini = val(secret_ini)
        assert r_ini.status_code == 400 and "AKIASECRETKEYVALUE" not in r_ini.text


def test_public_host_proxy_health_whitespace_token_and_sse_keepalive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject whitespace tokens, enforce HTTPS-only public_hosts & Secure cookies, guard /v0/health, and emit SSE keepalives."""
    from actuator.server import chat as server_chat, routes_jobs
    from actuator.server.jobs import Job
    from actuator.server.web import event_stream

    store = JobStore(tmp_path / "jobs")
    try:
        ws = _mk_client(store, token="   ")
        assert ws.app.state.ctx.token.strip() and len(ws.app.state.ctx.token) >= 32
        assert ws.get("/?token=%20%20%20", follow_redirects=False).status_code == 401
        assert ws.get("/v0/events?token=%20%20%20").status_code == 401
        assert ws.get("/v0/jobs/x/stream?token=%20%20%20").status_code == 401
        assert _ver(ws, {"Authorization": "Bearer    "}) == 401

        pub = "pod123-8765.proxy.runpod.net"
        monkeypatch.setenv("ACTUATOR_PUBLIC_HOST", f"https://{pub}/")
        cookie = {"Cookie": f"actuator-token-8765={TOKEN}"}
        bridge = _mk_client(store, allow_remote=True, peer=("172.17.0.1", 50000))
        hdr = {"Host": "127.0.0.1:8765", "Origin": f"https://{pub}", **cookie}
        assert _val(bridge, hdr).status_code == 200 and _ver(bridge, hdr) == 200
        assert _val(bridge, {**hdr, "Host": f"{pub}:8765"}).status_code == 200
        assert _val(bridge, {**hdr, "Origin": f"http://{pub}"}).status_code == 403
        assert _ver(bridge, {**hdr, "Origin": f"http://{pub}"}) == 401
        assert _val(bridge, {"Host": pub, "Origin": f"http://{pub}", **cookie}).status_code == 403
        assert _val(bridge, {**hdr, "Origin": "https://evil.example"}).status_code == 403

        ext = _mk_client(store, allow_remote=True, peer=("198.51.100.10", 50000))
        xfh = {"X-Forwarded-Host": "evil.org", "Origin": "https://evil.org"}
        assert _val(ext, {"Host": "127.0.0.1:8765", **xfh, **cookie}).status_code == 403

        def _login(hdrs: dict[str, str]) -> Any:
            return bridge.get(f"/?token={TOKEN}", headers=hdrs, follow_redirects=False)

        https_c = _login({"Host": "127.0.0.1:8765", "X-Forwarded-Proto": "https"})
        assert https_c.status_code == 303 and "Secure" in https_c.headers.get("set-cookie", "")
        ssh_c = _login({"Host": "127.0.0.1:8765"})
        assert ssh_c.status_code == 303 and "Secure" not in ssh_c.headers.get("set-cookie", "")

        local = _mk_client(store, allow_remote=False)
        assert _val(local, hdr).status_code == 403
        h_ok = local.get("/v0/health")
        assert h_ok.status_code == 200 and h_ok.json() == {"status": "ok"}
        assert local.get("/v0/health", headers={"Host": "evil.example:8765"}).status_code == 403
        assert bridge.get("/v0/health").status_code == 200
        local.app.state.ctx.stopping.trigger()
        h_stop = local.get("/v0/health")
        assert h_stop.status_code == 503 and h_stop.json() == {"status": "stopping"}

        ctx = bridge.app.state.ctx
        ctx.keepalive_seconds = 0.05

        async def _stay() -> bool:
            return False

        async def _drain(resp: Any) -> list[bytes]:
            return [chunk async for chunk in resp.body_iterator]

        req = SimpleNamespace(is_disconnected=_stay)

        def _slow() -> Iterator[tuple[str, dict[str, Any]]]:
            time.sleep(0.15)
            yield "done", {"message": {"role": "assistant", "content": "ok"}}

        chat_sse = event_stream(server_chat._sent(ctx, _slow(), threading.Event(), req))
        assert b": keepalive\n\n" in asyncio.run(_drain(chat_sse))

        rep = tmp_path / "stream-job"
        rep.mkdir()
        row = Job(
            "j1", "train", str(rep), "x", [], "1999-01-01T00:00:00Z", status="running"
        ).summary()
        calls = [0]

        def _get(_jid: str) -> dict[str, Any]:
            calls[0] += 1
            done = calls[0] >= 3
            return {
                **row,
                "status": "finished" if done else "running",
                "exit_code": 0 if done else None,
            }

        s = SimpleNamespace(
            get=_get, log_path=lambda _: rep / "log", refusal_path=lambda _: rep / "r"
        )
        jctx = SimpleNamespace(store=s, stopping=ctx.stopping, keepalive_seconds=0.05)
        assert b": keepalive\n\n" in asyncio.run(_drain(routes_jobs.stream_job(jctx, row, req)))
    finally:
        store.close()

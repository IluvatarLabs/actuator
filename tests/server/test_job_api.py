"""Comprehensive tests for the FastAPI + SSE Job API, uploads, Compare Chat, add-ons, and resilient JobStore."""

from __future__ import annotations

import json
import math
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from actuator.audit.receipt import RECEIPT_SCHEMA
from actuator.server.addons import AddonManager
from actuator.server.api import JobAPIServer, create_app
from actuator.server.chat import ChatSessionManager, _LoadedModel
from actuator.server.jobs import Job, JobStore, tail_file

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "job-api-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
EPOCH_TS = "1999-01-01T00:00:00Z"


@contextmanager
def serving(
    root: Path,
    *,
    allow_remote: bool = False,
    chat_manager: ChatSessionManager | None = None,
):
    store = JobStore(root)
    server = JobAPIServer(
        ("127.0.0.1", 0),
        store,
        token=TOKEN,
        allow_remote=allow_remote,
        chat_manager=chat_manager,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    # Wait briefly until uvicorn starts accepting requests
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(f"{base}/v0/version", headers=AUTH)
            with urllib.request.urlopen(req, timeout=2):
                break
        except Exception:
            time.sleep(0.05)
    try:
        yield base
    finally:
        server.shutdown()
        thread.join(timeout=5.0)
        store.close()
        server.server_close()


def _not_json(constant: str):
    raise ValueError(f"{constant} is not JSON; a browser's JSON.parse rejects it")


def call(base: str, path: str, body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    headers = {**AUTH}
    if data is not None:
        headers["Content-Type"] = "application/json"
    try:
        request = urllib.request.Request(base + path, data, headers=headers)
        response = urllib.request.urlopen(request, timeout=120)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        raw = response.read()
        is_json = response.headers.get_content_type() == "application/json"
        return response.status, json.loads(raw, parse_constant=_not_json) if is_json else raw


def finished(base: str, job_id: str) -> dict:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        job = call(base, f"/v0/jobs/{job_id}")[1]
        if job["status"] == "finished":
            return job
        time.sleep(0.25)
    pytest.fail(f"job {job_id} did not finish within 180 s")


def parse_sse(text: str) -> list[tuple[str, Any]]:
    events: list[tuple[str, Any]] = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block or block.startswith(":"):
            continue
        name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            raw = "\n".join(data_lines)
            try:
                events.append((name, json.loads(raw)))
            except ValueError:
                events.append((name, raw))
    return events


class _Ollama(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"message": {"role": "assistant", "content": "ok"}}).encode())

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _FakeAdapterSession:
    """In-memory stand-in for a warm PEFT LoRA model verifying 0-second adapter toggling."""

    def __init__(self, artifact: str, base_model: str | None) -> None:
        self.artifact = artifact
        self.is_adapter = True
        self.base_model = base_model
        self.adapter_calls: list[bool] = []
        self.closed = False

    def stream_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        use_adapter: bool = True,
        **_kwargs: Any,
    ):
        self.adapter_calls.append(use_adapter)
        last = messages[-1]["content"]
        prefix = "ADAPTED:" if use_adapter else "BASE:"
        for tok in [prefix, " ", str(last)]:
            yield tok

    def close(self) -> None:
        self.closed = True


def _make_recorded_job(
    root: Path,
    job_id: str,
    report: Path,
    *,
    kind: str = "recipe",
    status: str = "finished",
    started_at: str | None = EPOCH_TS,
    exit_code: int | None = 0,
    project: str | None = None,
) -> None:
    job = Job(
        job_id,
        kind,
        str(report),
        "r.yaml",
        [],
        EPOCH_TS,
        status=status,
        exit_code=exit_code,
        started_at=started_at,
        finished_at=EPOCH_TS if status == "finished" else None,
        project=project,
    )
    (root / job_id).mkdir(parents=True, exist_ok=True)
    (root / job_id / "job.json").write_text(json.dumps(job.summary()), encoding="utf-8")


# ------------------------------------------------------------------ 1. Core HTTP + NaN + Catalog
def test_live_http_server_page_nan_receipt_and_catalog(tmp_path):
    report, root = tmp_path / "report", tmp_path / "jobs"
    report.mkdir()
    gone = {"claim": "c", "artifacts": [{"path": "gone.json", "sha256": "-", "size_bytes": 0}]}
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "contract": {"grad_clip": {"last_raw_norm": math.nan}},
        "evidence": [gone, {"artifacts": []}],
    }
    (report / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    _make_recorded_job(root, "recorded", report, status="finished", started_at=EPOCH_TS)
    _make_recorded_job(root, "lost", tmp_path / "no", status="running", started_at=EPOCH_TS)
    _make_recorded_job(
        root, "unstarted", root / "unstarted" / "report", status="finished", started_at=None
    )

    with serving(root) as api:
        models = json.loads((ROOT / "actuator" / "ui" / "models.json").read_text(encoding="utf-8"))
        # Zero competitor branding in curated catalog
        assert all(not entry["id"].startswith("unsloth/") for entry in models["models"])
        listed = call(api, "/v0/models")[1]
        assert listed["models"] == models["models"] and len(models["models"]) >= 10

        status, page = call(api, "/")
        assert status == 200 and b"Actuator Studio" in page

        documents = call(api, "/v0/jobs/recorded/documents")[1]
        assert documents["receipt"]["contract"]["grad_clip"]["last_raw_norm"] is None
        assert any("gone.json" in p for p in documents["receipt"]["integrity_problems"])
        assert set(call(api, "/v0/jobs/unstarted/documents")[1].values()) == {None}

        jobs = {j["id"]: j for j in call(api, "/v0/jobs")[1]["jobs"]}
        assert "lost" not in jobs["recorded"]
        assert [jobs["lost"][k] for k in ("status", "exit_code", "lost")] == ["finished", None, True]
        assert call(api, "/v0/jobs/lost/explain")[1]["exit_code"] == 2

        # Export & generate isolated subprocess jobs still execute end-to-end cleanly
        model, stub = tmp_path / "model", tmp_path / "convert.py"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        stub.write_text(
            "import struct, sys\n"
            "out = sys.argv[sys.argv.index('--outfile') + 1]\n"
            "open(out, 'wb').write(b'GGUF' + struct.pack('<IQQ', 3, 1, 0))\n",
            encoding="utf-8",
        )
        export_req = {"kind": "export", "artifact": str(model), "converter": str(stub), "quant": "f16"}
        exported = finished(api, call(api, "/v0/jobs", export_req)[1]["id"])
        assert (Path(exported["report"]) / "model.gguf").read_bytes()[:4] == b"GGUF"

        with HTTPServer(("127.0.0.1", 0), _Ollama) as ollama:
            threading.Thread(target=ollama.serve_forever, daemon=True).start()
            spec = (
                f"backend: ollama\nmodel: stub\nendpoint: http://127.0.0.1:{ollama.server_address[1]}\n"
                "prompts: [a, b]\nmax_new_tokens: 8\n"
            )
            generated = finished(
                api, call(api, "/v0/jobs", {"kind": "generate", "source_text": spec})[1]["id"]
            )
            ollama.shutdown()
        rows = (Path(generated["report"]) / "generated.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(r)["provenance"]["prompt_index"] for r in rows] == [0, 1]


# ------------------------------------------------------------------ 2. Resilient JobStore Quarantine
def test_resilient_jobstore_quarantines_corrupt_records_instead_of_crashing(tmp_path):
    root = tmp_path / "jobs"
    _make_recorded_job(root, "healthy-job", tmp_path / "r1", project="Alpha")
    # Corrupt truncated JSON
    bad1 = root / "corrupt-json"
    bad1.mkdir(parents=True)
    (bad1 / "job.json").write_text("{truncated json", encoding="utf-8")
    # Corrupt missing required keys
    bad2 = root / "corrupt-schema"
    bad2.mkdir(parents=True)
    (bad2 / "job.json").write_text(json.dumps({"id": "corrupt-schema"}), encoding="utf-8")

    store = JobStore(root)
    try:
        assert [j["id"] for j in store.jobs()] == ["healthy-job"]
        assert len(store.quarantined) == 2
        assert (root / "corrupt").is_dir()
        quarantined_dirs = list((root / "corrupt").iterdir())
        assert len(quarantined_dirs) == 2
        assert not bad1.exists() and not bad2.exists()

        app = create_app(store, token=TOKEN, allow_test_hosts=True)
        client = TestClient(app)
        resp = client.get("/v0/jobs", headers=AUTH)
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["jobs"]) == 1
        assert len(body["quarantined"]) == 2
    finally:
        store.close()


# ------------------------------------------------------------------ 3. Projects & Atomic Rename
def test_projects_listing_and_atomic_rename(tmp_path):
    root = tmp_path / "jobs"
    _make_recorded_job(root, "job-a", tmp_path / "ra", kind="train", project="Support Bot")
    _make_recorded_job(root, "job-b", tmp_path / "rb", kind="train", project="Support Bot")
    _make_recorded_job(root, "job-c", tmp_path / "rc", kind="train", project="SQL Agent")

    store = JobStore(root)
    try:
        client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))
        projects = client.get("/v0/projects", headers=AUTH).json()["projects"]
        by_name = {p["name"]: p for p in projects}
        assert set(by_name) == {"Support Bot", "SQL Agent"}
        assert by_name["Support Bot"]["run_count"] == 2

        renamed = client.post(
            "/v0/projects/rename",
            json={"name": "Support Bot", "to": "Helpdesk Assistant"},
            headers=AUTH,
        )
        assert renamed.status_code == 200
        assert renamed.json() == {"name": "Helpdesk Assistant", "previous": "Support Bot", "count": 2}

        # Conflict when target project name already exists
        conflict = client.post(
            "/v0/projects/rename",
            json={"name": "Helpdesk Assistant", "to": "SQL Agent"},
            headers=AUTH,
        )
        assert conflict.status_code == 400
    finally:
        store.close()


# ------------------------------------------------------------------ 4. In-Process Fast Endpoints
def test_in_process_preview_validate_doctor_explain_spawn_zero_subprocesses(tmp_path, monkeypatch):
    root = tmp_path / "jobs"
    report = tmp_path / "report"
    report.mkdir()
    _make_recorded_job(root, "exp-job", report)

    store = JobStore(root)
    try:
        client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))

        # Validate invalid YAML in-process
        bad_val = client.post("/v0/validate", json={"source_text": "not: [valid"}, headers=AUTH)
        assert bad_val.status_code == 200
        assert bad_val.json()["ok"] is False

        # Validate missing required fields in-process
        bad_schema = client.post("/v0/validate", json={"source_text": "foo: bar\n"}, headers=AUTH)
        assert bad_schema.status_code == 200
        assert bad_schema.json()["ok"] is False

        # Validate a valid recipe and verify summary populates real model & method fields
        valid_data = tmp_path / "valid_train.jsonl"
        valid_data.write_text('{"prompt": "hi", "completion": "hello"}\n', encoding="utf-8")
        valid_yaml = (
            "model: Qwen/Qwen3-4B\n"
            "transform:\n"
            "  kind: sft\n"
            f"  dataset: {valid_data}\n"
            "budget:\n"
            "  steps: 10\n"
        )
        ok_val = client.post("/v0/validate", json={"source_text": valid_yaml}, headers=AUTH)
        assert ok_val.status_code == 200
        ok_body = ok_val.json()
        assert ok_body["ok"] is True and ok_body["valid"] is True
        assert ok_body["summary"]["model"] == "Qwen/Qwen3-4B"
        assert ok_body["summary"]["method"] == "sft"

        # Doctor runs in-process (cached) and includes addons & quarantined_jobs
        doc = client.get("/v0/doctor", headers=AUTH)
        assert doc.status_code == 200
        doc_body = doc.json()
        assert "device" in doc_body and "addons" in doc_body and "quarantined_jobs" in doc_body

        # Recipes & local-models run in-process
        assert client.get("/v0/recipes", headers=AUTH).status_code == 200
        assert "ollama" in client.get("/v0/local-models", headers=AUTH).json()

        # Prove explain & train/preview NEVER spawn subprocess.Popen
        def _forbid_popen(*_args, **_kwargs):
            raise AssertionError("Interactive route must execute in-process, not spawn a subprocess")

        monkeypatch.setattr(subprocess, "Popen", _forbid_popen)

        # In-process explain on missing receipt returns exit_code=2 cleanly
        explained = client.get("/v0/jobs/exp-job/explain", headers=AUTH)
        assert explained.status_code == 200
        assert explained.json()["exit_code"] == 2

        # In-process train preview returns clean runnable YAML + copyable CLI command
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        data_file = tmp_path / "rows.jsonl"
        data_file.write_text(
            "\n".join(
                json.dumps({"prompt": f"Question {i}", "completion": f"Answer {i}"})
                for i in range(12)
            )
            + "\n",
            encoding="utf-8",
        )
        prev = client.post(
            "/v0/train/preview",
            json={"source_path": str(data_file), "mode": "fast"},
            headers=AUTH,
        )
        assert prev.status_code == 200
        prev_body = prev.json()
        assert prev_body["command"].startswith("actuator train ")
        assert prev_body["out"] is None
    finally:
        store.close()


# ------------------------------------------------------------------ 5. Multipart Binary Uploads
def test_multipart_uploads_parquet_pdf_and_limits(tmp_path):
    root = tmp_path / "jobs"
    store = JobStore(root)
    try:
        app = create_app(store, token=TOKEN, allow_test_hosts=True, max_upload_bytes=1024)
        client = TestClient(app)

        # Binary .parquet file with standard Parquet magic header/footer bytes preserved intact
        magic = b"PAR" + b"1"
        parquet_bytes = magic + b"\x00\x01\x02binary-payload\xff\xfe" + magic
        resp = client.post(
            "/v0/uploads",
            files={"file": ("train_data.parquet", parquet_bytes, "application/octet-stream")},
            data={"project": "Parquet Demo"},
            headers=AUTH,
        )
        assert resp.status_code == 201
        meta = resp.json()
        assert meta["filename"] == "train_data.parquet"
        assert meta["kind"] == "dataset"
        assert meta["size_bytes"] == len(parquet_bytes)
        assert Path(meta["path"]).read_bytes() == parquet_bytes

        # Document upload (.pdf)
        pdf_resp = client.post(
            "/v0/uploads",
            files={"file": ("manual.pdf", b"%PDF-1.7\nhello", "application/pdf")},
            headers=AUTH,
        )
        assert pdf_resp.status_code == 201
        assert pdf_resp.json()["kind"] == "document"

        # JSONL upload feeds straight into /v0/data/preview
        jsonl_bytes = b'{"prompt":"hi","completion":"hello"}\n{"prompt":"bye","completion":"later"}\n'
        jresp = client.post(
            "/v0/uploads",
            files={"file": ("qa.jsonl", jsonl_bytes, "application/jsonl")},
            headers=AUTH,
        )
        assert jresp.status_code == 201
        preview = client.post(
            "/v0/data/preview",
            json={"source": jresp.json()["path"]},
            headers=AUTH,
        )
        assert preview.status_code == 200
        assert preview.json()["rows"] == 2

        # List & delete uploads
        listed = client.get("/v0/uploads", headers=AUTH).json()["uploads"]
        assert len(listed) == 3
        del_resp = client.delete(f"/v0/uploads/{meta['id']}", headers=AUTH)
        assert del_resp.status_code == 204
        assert not Path(meta["path"]).exists()

        # Unsupported extension -> 400
        bad_ext = client.post(
            "/v0/uploads",
            files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
            headers=AUTH,
        )
        assert bad_ext.status_code == 400

        # Oversized file -> 413 and cleaned up
        too_big = client.post(
            "/v0/uploads",
            files={"file": ("big.jsonl", b"a" * 2048, "application/jsonl")},
            headers=AUTH,
        )
        assert too_big.status_code == 413
    finally:
        store.close()


# ------------------------------------------------------------------ 6. SSE Streaming & Byte-Offset Tailing
def test_sse_job_stream_incremental_tailing(tmp_path):
    root = tmp_path / "jobs"
    report = tmp_path / "report"
    report.mkdir()
    _make_recorded_job(root, "stream-job", report, kind="train", status="finished")

    log_file = root / "stream-job" / "stdout.log"
    log_file.write_text("line one\nline two\n", encoding="utf-8")
    (report / "metrics.jsonl").write_text(
        json.dumps({"step": 1, "max_steps": 10, "loss": 2.4})
        + "\n"
        + json.dumps({"step": 2, "max_steps": 10, "loss": 1.9})
        + "\n",
        encoding="utf-8",
    )
    (report / "phases.jsonl").write_text(
        json.dumps({"phase": "train", "state": "done"}) + "\n", encoding="utf-8"
    )

    # Direct unit test of O(delta) byte-offset tailing
    c1, off1 = tail_file(log_file, 0)
    assert c1 == b"line one\nline two\n"
    c2, off2 = tail_file(log_file, off1)
    assert c2 == b"" and off2 == off1
    with open(log_file, "ab") as fh:
        fh.write(b"line three\n")
    c3, off3 = tail_file(log_file, off2)
    assert c3 == b"line three\n" and off3 > off2

    store = JobStore(root)
    try:
        client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))
        resp = client.get("/v0/jobs/stream-job/stream", headers=AUTH)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = parse_sse(resp.text)
        names = [e[0] for e in events]
        assert "status" in names and "log" in names and "metric" in names and "phase" in names
        assert names[-1] == "done"
        metric_events = [data for name, data in events if name == "metric"]
        assert len(metric_events) == 2
        assert metric_events[-1]["progress"] == pytest.approx(0.2)
    finally:
        store.close()


# ------------------------------------------------------------------ 7. 0s Adapter-Toggled Compare Chat
def test_warm_adapter_toggled_compare_chat_and_regressed_run_access(tmp_path):
    root = tmp_path / "jobs"
    report = tmp_path / "regressed-run"
    adapter_dir = report / "adapter"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3-4B"}), encoding="utf-8"
    )
    # Mark this run as REGRESSED in its receipt — chat MUST STILL BE ALLOWED!
    (report / "receipt.json").write_text(
        json.dumps(
            {
                "schema": RECEIPT_SCHEMA,
                "export": {"path": str(adapter_dir)},
                "ship_gate": {"status": "regressed", "blocks_export": True},
            }
        ),
        encoding="utf-8",
    )
    _make_recorded_job(root, "regressed-id", report, kind="train", status="finished")

    load_count = 0
    sessions: list[_FakeAdapterSession] = []

    def _loader(artifact: str, *, base_model: str | None = None):
        nonlocal load_count
        load_count += 1
        sess = _FakeAdapterSession(artifact, base_model)
        sessions.append(sess)
        return sess

    store = JobStore(root)
    try:
        chat_mgr = ChatSessionManager(store.admission_lock, store.has_active_jobs, loader=_loader)
        client = TestClient(
            create_app(store, token=TOKEN, allow_test_hosts=True, chat_manager=chat_mgr)
        )

        # Inspect via job_id (even though ship_gate marked it regressed!)
        info = client.get("/v0/chat?job_id=regressed-id", headers=AUTH)
        assert info.status_code == 200
        assert info.json()["is_adapter"] is True
        assert info.json()["base_model"] == "Qwen/Qwen3-4B"

        # Turn 1: Streaming single chat loads the model ONCE
        s1 = client.post(
            "/v0/chat/stream",
            json={"job_id": "regressed-id", "messages": [{"role": "user", "content": "Hello"}]},
            headers=AUTH,
        )
        assert s1.status_code == 200
        ev1 = parse_sse(s1.text)
        done1 = next(data for name, data in ev1 if name == "done")
        assert done1["message"]["content"] == "ADAPTED: Hello"
        assert load_count == 1

        # Turn 2: Streaming Compare Chat reuses THE SAME warm session — 0 reloads!
        s2 = client.post(
            "/v0/chat/compare/stream",
            json={"job_id": "regressed-id", "messages": [{"role": "user", "content": "Compare me"}]},
            headers=AUTH,
        )
        assert s2.status_code == 200
        ev2 = parse_sse(s2.text)
        meta2 = next(data for name, data in ev2 if name == "meta")
        done2 = next(data for name, data in ev2 if name == "done")
        assert meta2["instant_toggle"] is True
        assert meta2["mode"] == "adapter_toggle"
        assert done2["original_reply"] == "BASE: Compare me"
        assert done2["message"]["content"] == "ADAPTED: Compare me"
        assert load_count == 1  # Still loaded ONLY ONCE!
        assert sessions[0].adapter_calls == [True, False, True]

        # Explicit VRAM unload frees warm model cleanly
        unload = client.post("/v0/chat/unload", headers=AUTH)
        assert unload.status_code == 200 and unload.json()["unloaded"] is True
        assert sessions[0].closed is True
    finally:
        store.close()


# ------------------------------------------------------------------ 8. 1-Click Add-On Installer
def test_addons_listing_and_sse_install(tmp_path):
    root = tmp_path / "jobs"
    store = JobStore(root)
    try:
        # Mock installer command so no network or env mutation occurs during tests
        mgr = AddonManager(
            store.events,
            command_builder=lambda spec: [
                sys.executable,
                "-c",
                f"print('downloading {spec.name}'); print('installed {spec.name}')",
            ],
        )
        client = TestClient(
            create_app(store, token=TOKEN, allow_test_hosts=True, addon_manager=mgr)
        )

        listed = client.get("/v0/addons", headers=AUTH)
        assert listed.status_code == 200
        names = {a["name"] for a in listed.json()["addons"]}
        assert {"documents", "merge", "heretic", "vllm-export", "unsloth", "rl", "track"} <= names

        # Unknown add-on refused with 400
        assert client.post("/v0/addons/nonexistent/install", headers=AUTH).status_code == 400

        # Pick an add-on not currently installed (or heretic) to test background SSE install
        target = next(
            (a["name"] for a in listed.json()["addons"] if not a["installed"]),
            "heretic",
        )
        started = client.post(f"/v0/addons/{target}/install", headers=AUTH)
        assert started.status_code == 200
        stream = client.get(f"/v0/addons/{target}/stream", headers=AUTH)
        assert stream.status_code == 200
        events = parse_sse(stream.text)
        assert any(name == "done" and data["status"] == "installed" for name, data in events)
    finally:
        store.close()


# ------------------------------------------------------------------ 9. Security & Remote Attach
def test_security_token_cookie_host_origin_and_remote_attach(tmp_path):
    root = tmp_path / "jobs"
    store = JobStore(root)
    try:
        app = create_app(store, token=TOKEN, port=8765, allow_remote=False, allow_test_hosts=True)
        client = TestClient(app)

        # Unauthenticated -> 401 with WWW-Authenticate: Bearer
        unauth = client.get("/v0/version")
        assert unauth.status_code == 401
        assert unauth.headers.get("www-authenticate") == "Bearer"
        assert unauth.headers.get("x-frame-options") == "DENY"
        assert "default-src 'self'" in unauth.headers.get("content-security-policy", "")

        # First-visit token exchange sets HttpOnly SameSite=Lax cookie and redirects to /
        first = client.get(f"/?token={TOKEN}", follow_redirects=False)
        assert first.status_code == 303
        cookie_hdr = first.headers.get("set-cookie", "")
        assert "HttpOnly" in cookie_hdr and "SameSite=Lax" in cookie_hdr

        # Cookie works on API routes afterwards
        with_cookie = client.get("/v0/version", headers={"Cookie": f"actuator-token-8765={TOKEN}"})
        assert with_cookie.status_code == 200

        # Non-loopback Host refused on loopback-only server
        bad_host = client.get("/v0/version", headers={**AUTH, "Host": "evil.example:8765"})
        assert bad_host.status_code == 403

        # Cross-origin state-changing request refused
        bad_origin = client.post(
            "/v0/validate",
            json={"source_text": "a: 1"},
            headers={**AUTH, "Origin": "https://evil.example"},
        )
        assert bad_origin.status_code == 403

        # Opt-in remote attach allows remote Host WITH Bearer token, still enforces 401 without token
        remote_app = create_app(
            store, token=TOKEN, port=8765, allow_remote=True, allow_test_hosts=True
        )
        remote_client = TestClient(remote_app)
        assert (
            remote_client.get("/v0/version", headers={"Host": "gpu-box.lan:8765"}).status_code == 401
        )
        assert (
            remote_client.get("/v0/version", headers={**AUTH, "Host": "gpu-box.lan:8765"}).status_code
            == 200
        )
    finally:
        store.close()


# ------------------------------------------------------------------ 10. Cache Delete Deadlock Regression
def test_cache_delete_with_warm_chat_does_not_deadlock(tmp_path, monkeypatch):
    root = tmp_path / "jobs"
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3-4B"}), encoding="utf-8"
    )

    sessions: list[_FakeAdapterSession] = []

    def _loader(artifact: str, *, base_model: str | None = None):
        sess = _FakeAdapterSession(artifact, base_model)
        sessions.append(sess)
        return sess

    deleted_revisions: list[str] = []

    class _FakeStrategy:
        def execute(self) -> None:
            return None

    class _FakeCacheInfo:
        def __init__(self, repos):
            self.repos = repos
            self.size_on_disk = sum(r.size_on_disk for r in repos)

        def delete_revisions(self, *revs: str) -> _FakeStrategy:
            deleted_revisions.extend(revs)
            self.repos = []
            self.size_on_disk = 0
            return _FakeStrategy()

    fake_rev = SimpleNamespace(commit_hash="deadbeef", last_modified=1.0)
    fake_repo = SimpleNamespace(
        repo_type="model",
        repo_id="Qwen/Qwen3-4B",
        size_on_disk=1234,
        revisions=[fake_rev],
    )
    fake_info = _FakeCacheInfo([fake_repo])

    class _FakeHub:
        CacheNotFound = FileNotFoundError

        @staticmethod
        def scan_cache_dir():
            return fake_info

    import actuator.recipes.memory as memory_mod
    import actuator.server.api as api_mod

    monkeypatch.setattr(api_mod, "_hub", lambda: _FakeHub)
    monkeypatch.setattr(memory_mod, "downloaded", lambda _spec: True)

    store = JobStore(root)
    try:
        chat_mgr = ChatSessionManager(store.admission_lock, store.has_active_jobs, loader=_loader)
        client = TestClient(
            create_app(store, token=TOKEN, allow_test_hosts=True, chat_manager=chat_mgr)
        )

        # Warm up a chat session first
        warm = client.post(
            "/v0/chat",
            json={"artifact": str(adapter_dir), "messages": [{"role": "user", "content": "Hi"}]},
            headers=AUTH,
        )
        assert warm.status_code == 200
        assert chat_mgr.warm_artifact is not None
        assert len(sessions) == 1 and not sessions[0].closed

        # Deleting the cached model must unload warm chat cleanly without self-deadlocking
        result_box: dict[str, Any] = {}

        def _invoke_delete() -> None:
            result_box["resp"] = client.post(
                "/v0/cache/delete",
                json={"id": "Qwen/Qwen3-4B"},
                headers=AUTH,
            )

        t = threading.Thread(target=_invoke_delete, daemon=True)
        t.start()
        t.join(timeout=5.0)
        assert not t.is_alive(), "POST /v0/cache/delete deadlocked on store.admission_lock!"
        assert result_box["resp"].status_code == 200
        assert deleted_revisions == ["deadbeef"]
        assert sessions[0].closed is True
        assert chat_mgr.warm_artifact is None

        # Also prove RLock re-entrancy directly if chat.unload() is called under admission_lock
        with store.admission_lock:
            assert chat_mgr.unload() is False
    finally:
        store.close()


# ------------------------------------------------------------------ 11. CORS / Bearer / Test-Host Security Hardening
def test_security_blocks_cors_credential_reflection_fake_bearer_cross_origin_cookie_and_test_hosts(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("ACTUATOR_TEST_HOSTS", raising=False)
    root = tmp_path / "jobs"
    store = JobStore(root)
    try:
        # 1. Production default (allow_test_hosts=False): Host: testserver / testclient rejected!
        prod_app = create_app(store, token=TOKEN, port=8765, allow_remote=False)
        prod_client = TestClient(prod_app)
        assert prod_client.get("/v0/version", headers=AUTH).status_code == 403
        assert (
            prod_client.get("/v0/version", headers={**AUTH, "Host": "testclient"}).status_code
            == 403
        )
        # Real loopback Host still works cleanly
        loopback_client = TestClient(prod_app, base_url="http://127.0.0.1:8765")
        assert loopback_client.get("/v0/version", headers=AUTH).status_code == 200

        # ACTUATOR_TEST_HOSTS=1 enables testserver/testclient explicitly
        monkeypatch.setenv("ACTUATOR_TEST_HOSTS", "1")
        env_client = TestClient(create_app(store, token=TOKEN, port=8765, allow_remote=False))
        assert env_client.get("/v0/version", headers=AUTH).status_code == 200
        monkeypatch.delenv("ACTUATOR_TEST_HOSTS", raising=False)

        # 2. Cross-origin cookie fallback is disallowed on BOTH loopback and remote servers
        cookie_hdr = {"Cookie": f"actuator-token-8765={TOKEN}"}
        assert (
            loopback_client.get(
                "/v0/version",
                headers={**cookie_hdr, "Origin": "https://evil.example"},
            ).status_code
            == 401
        )
        assert (
            loopback_client.get(
                "/v0/version",
                headers={**cookie_hdr, "Origin": "null"},
            ).status_code
            == 401
        )
        # Same-origin cookie still works cleanly
        assert (
            loopback_client.get(
                "/v0/version",
                headers={**cookie_hdr, "Origin": "http://127.0.0.1:8765"},
            ).status_code
            == 200
        )

        # 3. Remote attach (--allow-remote): never reflect Access-Control-Allow-Credentials for
        #    non-Tauri origins, reject prefix-only Bearer + cookie CSRF, and disallow cross-origin cookies.
        remote_app = create_app(
            store, token=TOKEN, port=8765, allow_remote=True, allow_test_hosts=True
        )
        remote_client = TestClient(remote_app)

        # Preflight from non-Tauri origin must NOT send Access-Control-Allow-Credentials
        preflight = remote_client.options(
            "/v0/validate",
            headers={"Origin": "https://evil.example", "Host": "gpu-box.lan:8765"},
        )
        assert preflight.status_code == 204
        assert preflight.headers.get("access-control-allow-origin") == "https://evil.example"
        assert "access-control-allow-credentials" not in preflight.headers

        # Tauri desktop origin still receives Access-Control-Allow-Credentials: true
        tauri_preflight = remote_client.options(
            "/v0/validate",
            headers={"Origin": "tauri://localhost", "Host": "gpu-box.lan:8765"},
        )
        assert tauri_preflight.status_code == 204
        assert tauri_preflight.headers.get("access-control-allow-origin") == "tauri://localhost"
        assert tauri_preflight.headers.get("access-control-allow-credentials") == "true"

        # Prefix-only Bearer ("Bearer wrong") + valid Cookie on cross-origin POST -> 403!
        forged_post = remote_client.post(
            "/v0/validate",
            json={"source_text": "foo: bar"},
            headers={
                "Host": "gpu-box.lan:8765",
                "Origin": "https://evil.example",
                "Authorization": "Bearer wrong-token",
                **cookie_hdr,
            },
        )
        assert forged_post.status_code == 403
        assert "access-control-allow-credentials" not in forged_post.headers

        # Cross-origin GET with valid Cookie only -> 401 (cookie fallback disabled cross-origin)
        xorigin_cookie_get = remote_client.get(
            "/v0/version",
            headers={
                "Host": "gpu-box.lan:8765",
                "Origin": "https://evil.example",
                **cookie_hdr,
            },
        )
        assert xorigin_cookie_get.status_code == 401
        assert "access-control-allow-credentials" not in xorigin_cookie_get.headers

        # Legitimate remote client with real Bearer token succeeds (without credentials header)
        legit_post = remote_client.post(
            "/v0/validate",
            json={"source_text": "foo: bar"},
            headers={
                "Host": "gpu-box.lan:8765",
                "Origin": "https://studio.example",
                **AUTH,
            },
        )
        assert legit_post.status_code == 200
        assert legit_post.headers.get("access-control-allow-origin") == "https://studio.example"
        assert "access-control-allow-credentials" not in legit_post.headers
    finally:
        store.close()


# ------------------------------------------------------------------ 12. Chat GeneratorExit & SSE Disconnect Cancellation
def test_chat_generator_exit_preserves_warm_model_and_sse_disconnect_aborts_generation(tmp_path):
    root = tmp_path / "jobs"
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3-4B"}), encoding="utf-8"
    )

    # Part A: GeneratorExit on stream_reply and stream_compare must NOT unload warm model or raise
    store = JobStore(root)
    try:
        sessions: list[_FakeAdapterSession] = []

        def _loader(artifact: str, *, base_model: str | None = None):
            sess = _FakeAdapterSession(artifact, base_model)
            sessions.append(sess)
            return sess

        chat_mgr = ChatSessionManager(store.admission_lock, store.has_active_jobs, loader=_loader)
        gen = chat_mgr.stream_reply(str(adapter_dir), [{"role": "user", "content": "Hello"}])
        assert next(gen)["event"] == "meta"
        assert next(gen)["event"] == "delta"
        gen.close()  # triggers GeneratorExit inside stream_reply!

        assert sessions[0].closed is False
        assert chat_mgr.warm_artifact is not None

        # Verify admission_lock was released (another thread can acquire it immediately)
        acquired = threading.Event()

        def _check_lock() -> None:
            if store.admission_lock.acquire(timeout=1.0):
                acquired.set()
                store.admission_lock.release()

        t = threading.Thread(target=_check_lock)
        t.start()
        t.join(timeout=2.0)
        assert acquired.is_set(), "admission_lock remained held after GeneratorExit on stream_reply"

        # Same check for stream_compare
        cmp_gen = chat_mgr.stream_compare(str(adapter_dir), [{"role": "user", "content": "Compare"}])
        assert next(cmp_gen)["event"] == "meta"
        assert next(cmp_gen)["event"] == "delta"
        cmp_gen.close()
        assert sessions[0].closed is False
        assert chat_mgr.warm_artifact is not None

        acquired.clear()
        t2 = threading.Thread(target=_check_lock)
        t2.start()
        t2.join(timeout=2.0)
        assert acquired.is_set(), "admission_lock remained held after GeneratorExit on stream_compare"
    finally:
        store.close()

    # Part B: _LoadedModel.stream_tokens wires StoppingCriteria and aborts on cancel_event
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    class _FakeTokenizer:
        def apply_chat_template(self, messages, **_kwargs):
            return messages[-1]["content"]

        def __call__(self, _prompt, return_tensors=None):
            return {"input_ids": torch.tensor([[1, 2]])}

        def decode(self, token_ids, **_kwargs):
            return " ".join(f"t{int(x)}" for x in token_ids) + " "

    steps_run = 0

    class _FakeModel:
        device = None

        def generate(self, **kwargs):
            nonlocal steps_run
            streamer = kwargs["streamer"]
            stopping = kwargs["stopping_criteria"]
            input_ids = kwargs["input_ids"]
            # Emit prompt first (TextIteratorStreamer skips prompt), then stream tokens
            streamer.put(input_ids)
            for idx in range(50):
                steps_run += 1
                tok = torch.tensor([[10 + idx]])
                streamer.put(tok)
                time.sleep(0.01)
                if bool(stopping(input_ids, None).any()):
                    break
            streamer.end()

    loaded = _LoadedModel(
        key=str(adapter_dir),
        artifact=str(adapter_dir),
        is_adapter=False,
        base_model=None,
        model=_FakeModel(),
        tokenizer=_FakeTokenizer(),
    )
    cancel_ev = threading.Event()
    received: list[str] = []
    for chunk in loaded.stream_tokens([{"role": "user", "content": "go"}], cancel_event=cancel_ev):
        received.append(chunk)
        if len(received) == 2:
            cancel_ev.set()
    assert len(received) <= 3
    assert steps_run < 15, f"StoppingCriteria did not abort generation early (ran {steps_run} steps)"

    # Part C: Real SSE disconnect over live JobAPIServer triggers cancel_event & releases lock
    first_chunk_sent = threading.Event()
    cancelled_in_session = threading.Event()
    live_sessions: list[Any] = []

    class _SlowStreamingSession:
        def __init__(self, artifact: str, base_model: str | None) -> None:
            self.artifact = artifact
            self.is_adapter = True
            self.base_model = base_model
            self.closed = False

        def stream_tokens(self, _messages, *, cancel_event: threading.Event | None = None, **_kw):
            try:
                yield "first"
                first_chunk_sent.set()
                if cancel_event is not None and cancel_event.wait(timeout=5.0):
                    cancelled_in_session.set()
            finally:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled_in_session.set()

        def close(self) -> None:
            self.closed = True

    root_live = tmp_path / "jobs-live"
    live_store = JobStore(root_live)
    live_chat = ChatSessionManager(
        live_store.admission_lock,
        live_store.has_active_jobs,
        loader=lambda art, *, base_model=None: live_sessions.append(
            _SlowStreamingSession(art, base_model)
        )
        or live_sessions[-1],
    )
    server = JobAPIServer(("127.0.0.1", 0), live_store, token=TOKEN, chat_manager=live_chat)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    host, port = server.server_address
    base = f"http://{host}:{port}"
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{base}/v0/version", headers=AUTH), timeout=2):
                break
        except Exception:
            time.sleep(0.05)
    try:
        payload = json.dumps(
            {"artifact": str(adapter_dir), "messages": [{"role": "user", "content": "Stream"}]}
        ).encode("utf-8")
        raw_req = (
            f"POST /v0/chat/stream HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Authorization: Bearer {TOKEN}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8") + payload
        sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        try:
            sock.sendall(raw_req)
            buf = b""
            while b"first" not in buf:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
            assert b"first" in buf
        finally:
            # Disconnect client abruptly mid-stream!
            sock.close()

        assert first_chunk_sent.is_set()
        assert cancelled_in_session.wait(timeout=3.0), "SSE disconnect did not cancel generation!"
        assert live_sessions[0].closed is False, "SSE disconnect must not unload the warm model"

        # Lock is released promptly so another request succeeds immediately
        status, body = call(base, "/v0/chat/unload", {})
        assert status == 200 and body["unloaded"] is True
    finally:
        server.shutdown()
        srv_thread.join(timeout=5.0)
        live_store.close()
        server.server_close()

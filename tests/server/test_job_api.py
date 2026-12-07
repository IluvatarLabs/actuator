# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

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
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from actuator.audit.receipt import RECEIPT_SCHEMA
from actuator.errors import ActuatorRefusal
from actuator.recipes.pipeline import ADAPTER_DIR, EXPORT_ADAPTER_DIR, SCORED_EXPORT
from actuator.server.addons import AddonManager
from actuator.server.api import JobAPIServer, create_app
from actuator.server.chat import ChatSessionManager, _LoadedModel
from actuator.server.jobs import Job, JobStore, tail_file

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "job-api-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
EPOCH_TS = "1999-01-01T00:00:00Z"


def _id(name: str) -> str:
    """A job id for a record written here, as the server makes them: a canonical UUID (it sets
    aside a record with any other id), the same for the same name."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"actuator-test:{name}"))


def _needs_hub_files(model: str) -> pytest.MarkDecorator:
    """Skip a test whose chat reads ``model``'s configuration and tokenizer (through an adapter's
    original, ``inference.chat.thinking_of``) where they are not in the Hugging Face cache and
    ``HF_HUB_OFFLINE`` keeps the Hub off, as on a clean test runner."""
    import os

    offline = os.environ.get("HF_HUB_OFFLINE", "").strip().upper() in {"1", "ON", "YES", "TRUE"}
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        cached = False
    else:
        cached = all(
            isinstance(try_to_load_from_cache(model, name), str)
            for name in ("config.json", "tokenizer_config.json")
        )
    return pytest.mark.skipif(
        offline and not cached,
        reason=f"needs {model}'s configuration and tokenizer, which are not in this computer's "
        f"Hugging Face cache, and HF_HUB_OFFLINE keeps the Hub off",
    )


_QWEN3_4B = _needs_hub_files("Qwen/Qwen3-4B")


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
        except OSError:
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
    job_id = _id(job_id)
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
        root, "unstarted", root / _id("unstarted") / "report", status="finished", started_at=None
    )

    with serving(root) as api:
        models = json.loads((ROOT / "actuator" / "ui" / "models.json").read_text(encoding="utf-8"))
        # Zero competitor branding in curated catalog
        assert all(not entry["id"].startswith("unsloth/") for entry in models["models"])
        listed = call(api, "/v0/models")[1]
        assert listed["models"] == models["models"] and len(models["models"]) >= 10

        status, page = call(api, "/")
        assert status == 200 and b"Actuator Studio" in page

        documents = call(api, f"/v0/jobs/{_id('recorded')}/documents")[1]
        assert documents["receipt"]["contract"]["grad_clip"]["last_raw_norm"] is None
        assert any("gone.json" in p for p in documents["receipt"]["integrity_problems"])
        assert set(call(api, f"/v0/jobs/{_id('unstarted')}/documents")[1].values()) == {None}

        jobs = {j["id"]: j for j in call(api, "/v0/jobs")[1]["jobs"]}
        assert "lost" not in jobs[_id("recorded")]
        assert [jobs[_id("lost")][k] for k in ("status", "exit_code", "lost")] == ["finished", None, True]
        assert call(api, f"/v0/jobs/{_id('lost')}/explain")[1]["exit_code"] == 2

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
        assert [j["id"] for j in store.jobs()] == [_id("healthy-job")]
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
        explained = client.get(f"/v0/jobs/{_id('exp-job')}/explain", headers=AUTH)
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

    log_file = root / _id("stream-job") / "stdout.log"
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
        resp = client.get(f"/v0/jobs/{_id('stream-job')}/stream", headers=AUTH)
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
@_QWEN3_4B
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
        info = client.get(f"/v0/chat?job_id={_id('regressed-id')}", headers=AUTH)
        assert info.status_code == 200
        assert info.json()["is_adapter"] is True
        assert info.json()["base_model"] == "Qwen/Qwen3-4B"

        # Turn 1: Streaming single chat loads the model ONCE
        s1 = client.post(
            "/v0/chat/stream",
            json={"job_id": _id("regressed-id"), "messages": [{"role": "user", "content": "Hello"}]},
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
            json={"job_id": _id("regressed-id"), "messages": [{"role": "user", "content": "Compare me"}]},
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
            download_size=lambda: None,  # the engine's size asks the package index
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
@_QWEN3_4B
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
@_QWEN3_4B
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
    two_received = threading.Event()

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
                if idx == 1:
                    # Wait deterministically until the consumer reads 2 chunks and sets cancel_ev;
                    # if StoppingCriteria ignores cancel_ev, the remaining 48 steps still run.
                    two_received.wait(timeout=2.0)
                else:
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
            two_received.set()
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
                first_chunk_sent.set()
                yield "first"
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
        except OSError:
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


# ------------------------------------------------------------------ Every way out of a run
# What each engine's run keeps, as its writer names it in the receipt's export block: the TRL
# engine's default LoRA run, the adapter alone (`appliance._save_single_process_artifact`,
# `pipeline._after_training`: `export.path`), and a held one, the adapter it trained
# (`flows.ADAPTER_DIR`: `export.kept`); the mlx engine's run and a merged one, the whole model
# (`pipeline.export_stage`: `export-native`), and a held one, the weights it scored
# (`flows.SCORED_EXPORT`: `export.kept`).
@pytest.mark.parametrize(
    ("folder", "files", "held"),
    [
        (EXPORT_ADAPTER_DIR, ("adapter_config.json", "adapter_model.safetensors"), False),
        (ADAPTER_DIR, ("adapter_config.json", "adapter_model.safetensors"), True),
        ("export-native", ("config.json", "model.safetensors"), False),
        (SCORED_EXPORT, ("config.json", "model.safetensors"), True),
    ],
)
def test_every_way_out_of_a_run_resolves_to_the_model_it_kept_and_obeys_its_gate(
    tmp_path, monkeypatch, folder, files, held
):
    """Each way out the server offers for a run (every export option, a push, Judge on Another
    Test) is accepted and names the model the run's writer kept, the command shown is the one
    that runs, and a model its gate held back leaves only with ``export_anyway``. A record
    edited after the run then offers nothing: a person never exports on a record that lies."""
    import shlex

    from actuator.actuators.export import inspect_artifact
    from actuator.actuators.hub import _what
    from actuator.audit.receipt import write_receipt
    from actuator.errors import ActuatorRefusal

    monkeypatch.setattr(JobStore, "_run", lambda self, job: None)  # looked at, never run
    # As where the engine add-on is installed with llama.cpp's tools, so every way out is asked:
    # the GGUF files everywhere, and MLX on a Mac (exports.export_options).
    monkeypatch.setattr("actuator.engine.tools_installed", lambda: True)
    monkeypatch.setattr("actuator.engine.tools_missing", lambda: False)
    monkeypatch.setattr("actuator.engine.unavailable", lambda *_a, **_k: None)
    root, report = tmp_path / "jobs", tmp_path / "report"
    model = report / folder
    model.mkdir(parents=True)
    for name in files:
        (model / name).write_text("{}" if name.endswith(".json") else "weights", encoding="utf-8")
    identity = inspect_artifact(model).as_dict()
    exported = (
        {"performed": False, "blocked": True, "formats": [], "kept": identity}
        if held
        else {**identity, "performed": True, "blocked": False, "formats": ["adapter"]}
    )
    heldout = {"n": 40, "better": 30, "worse": 2, "ties": 8, "verdict": "improved"}
    write_receipt(report, {
        "schema": RECEIPT_SCHEMA, "run": {"model": "owner/original@0123abc"}, "heldout": heldout,
        "ship_gate": {"reason": "a check regressed"}, "evidence": [], "export": exported,
    })
    _make_recorded_job(root, "run", report, kind="train")

    # Push finds the same model, and a held one only when the person says so.
    assert _what(report, export_anyway=held)[::2] == (model, held)
    if held:
        with pytest.raises(ActuatorRefusal, match="export-anyway"):
            _what(report)

    with serving(root) as api:
        options = call(api, f"/v0/jobs/{_id('run')}/export/options")[1]
        assert options["state"] == ("held" if held else "ready")
        ways = [*options["main"], *options["more"]]
        assert ways
        for way in ways:
            asked = {**way["request"], **({"export_anyway": True} if held else {})}
            status, job = call(api, "/v0/jobs", asked)
            assert status == 201, (way["id"], job)
            assert job["command"][job["command"].index("export") + 1 :].count(str(model)) == 1
            # The line shown is the line that runs, Export Anyway's on a held run.
            ran = job["command"][3 : job["command"].index("--out")]
            assert shlex.split(way["command"])[1:] == ran, way["id"]
            assert ("--export-anyway" in ran) == held

        pushed = call(api, "/v0/jobs", {"kind": "push", "job": _id("run"), "repo": "me/model",
                                         "export_anyway": held})
        assert pushed[0] == 201 and str(model) in pushed[1]["command"]
        assert ("--export-anyway" in pushed[1]["command"]) == held
        judged = call(api, "/v0/jobs", {"kind": "eval", "job": _id("run"), "eval": ["format-invariants"]})
        assert judged[0] == 201 and str(model) in judged[1]["command"]
        assert "--against=owner/original@0123abc" in judged[1]["command"]

        written = (report / "receipt.json").read_text(encoding="utf-8")
        (report / "receipt.json").write_text(
            written.replace('"worse": 2', '"worse": 0'), encoding="utf-8"
        )
        listed = call(api, f"/v0/jobs/{_id('run')}")[1]
        assert (listed["outcome"], listed["counts"]) == ("unverified", None)
        options = call(api, f"/v0/jobs/{_id('run')}/export/options")[1]
        assert (options["state"], options["main"], options["more"]) == ("unverified", [], [])


# ------------------------------------------------------------------ A run without the engine
def test_a_run_without_the_training_engine_is_refused_with_the_add_on_before_any_process(
    tmp_path, monkeypatch
):
    """Without torch and TRL (or mlx-lm) a training job must not start a process that crashes:
    it is refused at once, naming the engine add-on that fixes it, and no job is left behind."""
    import importlib.util

    real = importlib.util.find_spec
    hidden = {"torch", "trl", "mlx_lm"}
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args, **kwargs: None if name in hidden else real(name, *args, **kwargs),
    )
    rows = '{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}\n'
    body = {"kind": "train", "source_text": rows * 8, "source_name": "rows.jsonl"}
    with serving(tmp_path / "jobs") as api:
        status, refused = call(api, "/v0/jobs", body)
        assert status == 400 and refused["error"]["code"] == "engine_missing"
        assert {"addon": "engine"} in refused["refusal"]["remedies"]
        status, preview = call(api, "/v0/train/preview", body)
        assert status == 200 and preview["refused"]["code"] == "engine_missing"
        assert preview["plan"]["engine_installed"] is False
        assert call(api, "/v0/jobs")[1]["jobs"] == []
    assert [path.name for path in (tmp_path / "jobs").iterdir() if path.is_dir()] == []


# ------------------------------------------------------------------ A record that cannot be read
def test_a_record_that_cannot_be_read_is_unverified_and_its_run_still_opens(tmp_path):
    """A run whose record is not even JSON must read as unverified, and its Results must still
    open, saying why, rather than fail to load."""
    root, report = tmp_path / "jobs", tmp_path / "report"
    report.mkdir()
    (report / "receipt.json").write_text("{not valid json", encoding="utf-8")
    _make_recorded_job(root, "run", report, kind="train")

    with serving(root) as api:
        job = call(api, f"/v0/jobs/{_id('run')}")[1]
        assert (job["outcome"], job["counts"]) == ("unverified", None)
        status, documents = call(api, f"/v0/jobs/{_id('run')}/documents")
        assert status == 200
        assert "unreadable" in documents["receipt"]["integrity_problems"][0]


# ------------------------------------------------------------------ A warning from the gate alone
def test_a_gate_warning_without_a_held_back_comparison_reads_as_a_generation_warning(tmp_path):
    """When the gate saw answers that do not end properly but there is no held-back comparison,
    the run must still carry the warning, not read as a run with no outcome."""
    from actuator.audit.receipt import write_receipt

    root, report = tmp_path / "jobs", tmp_path / "report"
    gate = {"status": "generation_warning", "alpha": 0.05, "blocks_export": False}
    write_receipt(report, {"schema": RECEIPT_SCHEMA, "ship_gate": gate, "evidence": []})
    _make_recorded_job(root, "run", report, kind="train")

    with serving(root) as api:
        assert call(api, f"/v0/jobs/{_id('run')}")[1]["outcome"] == "generation_warning"


# ------------------------------------------------------------------ Stopping with a page open
@pytest.mark.skipif(sys.platform == "win32", reason="the stop signal is POSIX's")
def test_an_open_event_stream_ends_at_once_when_the_server_is_stopped(tmp_path):
    """Quitting the app (which stops ``actuator serve`` with SIGTERM) or Ctrl-C with a page open
    must not wait out the one-second limit that cuts a request still open: the page's event
    stream ends as soon as the server is told to stop."""
    import os
    import signal

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {**os.environ, "HOME": str(tmp_path / "home"), "XDG_DATA_HOME": str(tmp_path / "data")}
    command = [sys.executable, "-m", "actuator.cli", "serve", "--host", "127.0.0.1", "--port",
               str(port), "--root", str(tmp_path / "jobs"), "--token", TOKEN]
    server = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    sock = None
    try:
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline and server.poll() is None:
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v0/version", headers=AUTH)
                with urllib.request.urlopen(req, timeout=2):
                    break
            except OSError:
                time.sleep(0.1)
        sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        sock.sendall(
            f"GET /v0/events HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Authorization: Bearer {TOKEN}\r\n\r\n".encode()
        )
        seen = b""
        while b"event: connected" not in seen:
            chunk = sock.recv(65536)
            if not chunk:
                break
            seen += chunk
        assert b"event: connected" in seen

        started = time.monotonic()
        server.send_signal(signal.SIGTERM)
        while sock.recv(65536):
            pass
        assert time.monotonic() - started < 1.0
        output = server.communicate(timeout=5.0)[0].decode(errors="replace")
        assert server.returncode == 0, output
        assert "Traceback" not in output, output
    finally:
        if sock is not None:
            sock.close()
        if server.poll() is None:
            server.kill()
            server.wait()


def test_the_apps_server_never_writes_its_key_into_its_output(tmp_path):
    """The desktop app keeps the server's output in a log file, and people attach log files to
    bug reports: a server the app starts never prints the address that carries its key, nor does
    one it starts on a folder already served. Started from a terminal, it still prints it."""
    import os

    env = {**os.environ, "HOME": str(tmp_path / "home"), "XDG_DATA_HOME": str(tmp_path / "data")}
    app = {**env, "ACTUATOR_DESKTOP_MANAGED": "1"}

    def serve(environ: dict[str, str]) -> tuple[subprocess.Popen[str], int]:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        command = [sys.executable, "-m", "actuator.cli", "serve", "--host", "127.0.0.1", "--port",
                   str(port), "--root", str(tmp_path / "jobs"), "--token", TOKEN]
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
    assert "Ctrl-C stops" in output, output
    assert "is already serving" in second, second
    for shown in (output, second):
        assert TOKEN not in shown, shown
    assert f"?token={TOKEN}" in terminal, terminal


# ------------------------------------------------------------------ One folder, one server
def test_two_servers_never_share_one_actuator_folder(tmp_path):
    """A second server on the same folder would start jobs and write the same records as the
    first: it is refused while the first holds the folder, and allowed once the first stops."""
    from actuator.server.jobs import RootInUse

    first = JobStore(tmp_path / "jobs")
    try:
        with pytest.raises(RootInUse):
            JobStore(tmp_path / "jobs")
    finally:
        first.close()
    JobStore(tmp_path / "jobs").close()


# ------------------------------------------------------------------ Removing a run
def test_removing_a_run_removes_what_was_made_from_it_and_nothing_else(tmp_path, monkeypatch):
    """A removal deletes folders, so what it selects is data loss where it is wrong: a run goes
    with its exports, pushes and judgings (named by ``job``, or by the model's path as the app's
    exports name it, and what was made from those), never with another run's, never with a run
    made from it, and nothing goes while a job runs."""
    import uuid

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
        client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))
        published: list[tuple[str, dict[str, Any]]] = []
        monkeypatch.setattr(store.events, "publish", lambda kind, body: published.append((kind, body)))

        def listed() -> set[str]:
            return {job["id"] for job in client.get("/v0/jobs", headers=AUTH).json()["jobs"]}

        # Deleting a running job itself or a run with an active child/dependent is refused (409).
        store._jobs[ids["other"]].status = "running"
        assert client.delete(f"/v0/jobs/{ids['other']}", headers=AUTH).status_code == 409
        store._jobs[ids["judged"]].status = "running"
        assert client.delete(f"/v0/jobs/{ids['run']}", headers=AUTH).status_code == 409
        store._jobs[ids["judged"]].status = "finished"
        store._jobs[ids["resumed"]].status = "running"
        assert client.delete(f"/v0/jobs/{ids['run']}", headers=AUTH).status_code == 409
        store._jobs[ids["resumed"]].status = "finished"
        assert listed() == set(ids.values()) and all((root / i).is_dir() for i in ids.values())

        # Deleting a finished run while an unrelated run is running succeeds (204).
        assert client.delete(f"/v0/jobs/{ids['run']}", headers=AUTH).status_code == 204
        assert listed() == set(ids.values()) - gone
        assert not any((root / i).exists() for i in gone)
        assert all((root / i / "job.json").is_file() for i in set(ids.values()) - gone)
        assert store._jobs[ids["other"]].status == "running"
        assert not list(root.glob(".removing-*"))
        assert sorted(body["id"] for kind, body in published if kind == "job.removed") == sorted(gone)
        projects = client.get("/v0/projects", headers=AUTH).json()["projects"]
        assert {i for project in projects for i in project["job_ids"]} == listed()
        store._jobs[ids["other"]].status = "finished"

        # One export alone, then a run whose report folder holds another run's report folder.
        assert client.delete(f"/v0/jobs/{ids['other_export']}", headers=AUTH).status_code == 204
        assert client.delete(f"/v0/jobs/{ids['outer']}", headers=AUTH).status_code == 204
        left = {"other", "again", "again_export", "resumed", "orphan", "inner", "inner_export"}
        assert listed() == {ids[name] for name in left}
        assert all((root / ids[name] / "job.json").is_file() for name in left)
    finally:
        store.close()


def test_train_preview_nonblocking_on_stalled_and_refused_hub_and_shutdown_fast(
    tmp_path, monkeypatch
):
    """POST /v0/train/preview must return within ~2s on a stalled Hub, fail fast on a refused
    port (never a 23s retry loop), and never hold server shutdown open."""
    from actuator.server import api as api_mod

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf-cache"))
    monkeypatch.setattr(api_mod, "_HUB_TIMEOUTS_CONFIGURED", False)
    monkeypatch.setattr(api_mod, "HUB_META_TIMEOUT", 1.5)
    monkeypatch.setattr(api_mod, "PREVIEW_WAIT", 0.5)

    # 1. Stalled TCP server: accepts socket and holds it open without responding.
    release = threading.Event()
    accepted = threading.Event()
    stall_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    stall_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    stall_sock.bind(("127.0.0.1", 0))
    stall_sock.listen(5)
    stall_port = stall_sock.getsockname()[1]
    held_conns: list[socket.socket] = []

    def _stall_accept() -> None:
        stall_sock.settimeout(0.2)
        while not release.is_set():
            try:
                conn, _ = stall_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            held_conns.append(conn)
            accepted.set()
        for conn in held_conns:
            conn.close()
        stall_sock.close()

    stall_thread = threading.Thread(target=_stall_accept, daemon=True)
    stall_thread.start()

    store = JobStore(tmp_path / "jobs-stall")
    server = JobAPIServer(("127.0.0.1", 0), store, token=TOKEN)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    host, port = server.server_address
    base = f"http://{host}:{port}"
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(
                urllib.request.Request(f"{base}/v0/version", headers=AUTH), timeout=2
            ):
                break
        except OSError:
            time.sleep(0.05)

    try:
        monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{stall_port}")
        t0 = time.monotonic()
        status, body = call(
            base,
            "/v0/train/preview",
            {"source_hub": "example:tiny-sft", "model": "example-org/stalled-preview-model"},
        )
        elapsed = time.monotonic() - t0
        assert status == 200
        assert elapsed < 2.0, f"Stalled Hub preview blocked for {elapsed:.2f}s"
        assert body["plan"] is None and body["refused"] is None
        assert "actuator train" in (body["command"] or "")
        assert accepted.wait(timeout=1.0)

        # Server shutdown must not hang waiting on the still-stalled Hub daemon thread.
        t_shut = time.monotonic()
        server.shutdown()
        srv_thread.join(timeout=3.0)
        shut_elapsed = time.monotonic() - t_shut
        assert not srv_thread.is_alive(), "Server thread hung during shutdown"
        assert shut_elapsed < 2.5, f"Server shutdown took {shut_elapsed:.2f}s"
    finally:
        release.set()
        stall_thread.join(timeout=2.0)
        store.close()
        server.server_close()

    # 2. Refused localhost port: single bounded probe fails immediately (never 23s backoff).
    closed_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    closed_sock.bind(("127.0.0.1", 0))
    refused_port = closed_sock.getsockname()[1]
    closed_sock.close()
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{refused_port}")

    store2 = JobStore(tmp_path / "jobs-refused")
    try:
        client = TestClient(create_app(store2, token=TOKEN, allow_test_hosts=True))
        t0 = time.monotonic()
        resp = client.post(
            "/v0/train/preview",
            json={"source_hub": "example:tiny-sft", "model": "example-org/refused-preview-model"},
            headers=AUTH,
        )
        elapsed = time.monotonic() - t0
        assert resp.status_code == 200
        assert elapsed < 2.5, f"Refused Hub preview blocked for {elapsed:.2f}s"
        data = resp.json()
        assert data["refused"] is not None
        assert data["refused"]["code"] == "hub_unreachable"
    finally:
        store2.close()


def test_duplicate_late_stop_appends_note_only_once(tmp_path):
    """Repeated Stop and Keep clicks after training ended write the note at most once."""
    root = tmp_path / "jobs"
    ident = _id("late-stop")
    report = root / ident / "report"
    report.mkdir(parents=True)
    (report / "metrics.jsonl").write_text(
        json.dumps({"step": 1, "max_steps": 1, "loss": 0.5}) + "\n",
        encoding="utf-8",
    )
    (report / "phases.jsonl").write_text(
        json.dumps({"phase": "train", "state": "done"})
        + "\n"
        + json.dumps({"phase": "measure_trained", "state": "started"})
        + "\n",
        encoding="utf-8",
    )
    job = Job(
        ident,
        "train",
        str(report),
        "data.jsonl",
        [sys.executable, "-m", "actuator.cli", "train"],
        EPOCH_TS,
        status="running",
        started_at=EPOCH_TS,
    )
    (root / ident / "job.json").write_text(json.dumps(job.summary()), encoding="utf-8")
    (root / ident / "stdout.log").write_text("step 1\n", encoding="utf-8")

    store = JobStore(root)
    try:
        store._jobs[ident].status = "running"
        client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))
        for _ in range(3):
            resp = client.post(f"/v0/jobs/{ident}/stop", headers=AUTH)
            assert resp.status_code == 200
            assert not resp.json().get("stop_requested")
        log_text = (root / ident / "stdout.log").read_text(encoding="utf-8")
        assert log_text.count("Stop and Keep came after training had ended") == 1
    finally:
        store.close()


def test_project_rename_never_reuses_deleted_run_numbers(tmp_path):
    """Renaming a project into a name whose earlier runs were deleted preserves the target's
    high-water mark and bumps moved runs past deleted run numbers."""
    root = tmp_path / "jobs"

    def seed_run(name: str, project: str, run_number: int) -> str:
        jid = _id(name)
        report = root / jid / "report"
        report.mkdir(parents=True)
        made = Job(
            jid,
            "train",
            str(report),
            "data.jsonl",
            [],
            EPOCH_TS,
            project=project,
            status="finished",
            exit_code=0,
            started_at=EPOCH_TS,
            finished_at=EPOCH_TS,
            run_number=run_number,
        )
        (root / jid / "job.json").write_text(json.dumps(made.summary()), encoding="utf-8")
        return jid

    a1 = seed_run("a1", "Alpha", 1)
    a2 = seed_run("a2", "Alpha", 2)
    a3 = seed_run("a3", "Alpha", 3)
    b1 = seed_run("b1", "Beta", 1)
    b2 = seed_run("b2", "Beta", 2)

    store = JobStore(root)
    try:
        client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))
        for jid in (a1, a2, a3):
            assert client.delete(f"/v0/jobs/{jid}", headers=AUTH).status_code == 204

        resp = client.post(
            "/v0/projects/rename", json={"name": "Beta", "to": "Alpha"}, headers=AUTH
        )
        assert resp.status_code == 200
        moved = {j["id"]: j["run_number"] for j in client.get("/v0/jobs", headers=AUTH).json()["jobs"]}
        assert moved[b1] == 4
        assert moved[b2] == 5
    finally:
        store.close()

    # Reloading from disk preserves bumped numbers and high-water marks (Run 6 would be next).
    store2 = JobStore(root)
    try:
        assert store2.get(b1)["run_number"] == 4
        assert store2.get(b2)["run_number"] == 5
        assert store2._numbers["Alpha"] == 5
        assert store2._numbers["Beta"] == 2
    finally:
        store2.close()


def test_symlinked_uploads_root_and_entry_return_400_without_touching_target(tmp_path):
    """A symlinked .uploads folder or upload entry must return 400 (never 500) and never delete
    the symlink target."""
    victim = tmp_path / "victim"
    victim.mkdir()
    precious = victim / "keep.txt"
    precious.write_text("do not delete\n", encoding="utf-8")

    # Case A: .uploads itself is a symlink
    root_a = tmp_path / "jobs-a"
    root_a.mkdir()
    (root_a / ".uploads").symlink_to(victim)
    store_a = JobStore(root_a)
    try:
        client = TestClient(create_app(store_a, token=TOKEN, allow_test_hosts=True))
        assert client.get("/v0/uploads", headers=AUTH).status_code == 400
        resp = client.post(
            "/v0/uploads",
            files={"file": ("rows.jsonl", b'{"prompt":"a","completion":"b"}\n')},
            headers=AUTH,
        )
        assert resp.status_code == 400
        assert precious.read_text(encoding="utf-8") == "do not delete\n"
    finally:
        store_a.close()

    # Case B: .uploads/<id> is a symlink pointing to victim
    root_b = tmp_path / "jobs-b"
    uploads_b = root_b / ".uploads"
    uploads_b.mkdir(parents=True)
    link_id = str(uuid.uuid4())
    (uploads_b / link_id).symlink_to(victim)
    store_b = JobStore(root_b)
    try:
        client = TestClient(create_app(store_b, token=TOKEN, allow_test_hosts=True))
        listed = client.get("/v0/uploads", headers=AUTH)
        assert listed.status_code == 200
        assert listed.json()["uploads"] == []
        deleted = client.delete(f"/v0/uploads/{link_id}", headers=AUTH)
        assert deleted.status_code == 400
        assert (uploads_b / link_id).is_symlink()
        assert precious.read_text(encoding="utf-8") == "do not delete\n"
    finally:
        store_b.close()


@_QWEN3_4B
def test_compare_chat_base_failure_keeps_finished_trained_reply(tmp_path):
    """When sequential Compare Chat finishes the trained side and the base side fails, the stream
    emits side_done for trained before error with side='base'."""
    root = tmp_path / "jobs"
    trained_dir = tmp_path / "merged"
    trained_dir.mkdir()
    (trained_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")

    class _SeqSession:
        def __init__(self, artifact: str) -> None:
            self.artifact = artifact
            self.is_adapter = False
            self.base_model = None
            self.closed = False

        def stream_tokens(self, _messages, **_kw):
            yield "trained "
            yield "reply"

        def close(self) -> None:
            self.closed = True

    def _loader(artifact: str, *, base_model: str | None = None):
        if Path(artifact).resolve() == base_dir.resolve():
            raise RuntimeError("base model failed to load")
        return _SeqSession(artifact)

    store = JobStore(root)
    try:
        mgr = ChatSessionManager(store.admission_lock, store.has_active_jobs, loader=_loader)
        events = list(
            mgr.stream_compare(
                str(trained_dir),
                [{"role": "user", "content": "Hello"}],
                compare_model=str(base_dir),
            )
        )
        side_done = [e for e in events if e["event"] == "side_done"]
        errors = [e for e in events if e["event"] == "error"]
        assert len(side_done) == 1
        assert side_done[0]["data"]["side"] == "trained"
        assert side_done[0]["data"]["content"] == "trained reply"
        assert len(errors) == 1
        assert errors[0]["data"]["side"] == "base"
    finally:
        store.close()


def test_progress_clears_eta_and_reports_phase_after_training_ends(tmp_path):
    """Once training finishes and final scoring starts, progress clears eta_seconds and reports
    the active phase so the UI never sticks on 'under a minute left'."""
    from actuator.server import summary

    report = tmp_path / "report"
    report.mkdir()
    (report / "metrics.jsonl").write_text(
        json.dumps({"step": 20, "max_steps": 20, "loss": 0.42, "eta_s": 12.0}) + "\n",
        encoding="utf-8",
    )
    (report / "metrics.jsonl").write_text(
        json.dumps({"step": 1, "max_steps": 1, "loss": 0.5}) + "\n",
        encoding="utf-8",
    )
    (report / "phases.jsonl").write_text(
        json.dumps({"phase": "train", "state": "started"}) + "\n",
        encoding="utf-8",
    )
    mid = summary.progress(report)
    assert mid is not None
    assert mid["phase"] == "train"
    assert mid["eta_seconds"] is None  # step == max_steps clears stale eta

    (report / "metrics.jsonl").write_text(
        json.dumps({"step": 10, "max_steps": 20, "loss": 0.65, "eta_s": 25.0}) + "\n",
        encoding="utf-8",
    )
    during = summary.progress(report)
    assert during is not None
    assert during["phase"] == "train"
    assert during["eta_seconds"] == 25.0

    (report / "metrics.jsonl").write_text(
        json.dumps({"step": 1, "max_steps": 1, "loss": 0.5}) + "\n",
        encoding="utf-8",
    )
    (report / "phases.jsonl").write_text(
        json.dumps({"phase": "train", "state": "done"})
        + "\n"
        + json.dumps({"phase": "measure_trained", "state": "started"})
        + "\n",
        encoding="utf-8",
    )
    scoring = summary.progress(report)
    assert scoring is not None
    assert scoring["phase"] == "measure_trained"
    assert scoring["eta_seconds"] is None


def test_delete_refuses_while_active_merge_recipe_tilde_dotdot_or_overrides_depend_on_run(
    tmp_path, monkeypatch
):
    """DELETE /v0/jobs/{id} must refuse (409) when another active job references the run via
    merge/recipe/generate YAML (or unreadable active YAML), ~/... or .. paths, or nested
    overrides dicts; once those active jobs finish or use unrelated inputs, DELETE succeeds."""
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "jobs"

    def seed_job(
        name: str,
        kind: str,
        *,
        status: str = "finished",
        source: str = "data.jsonl",
        request: dict[str, Any] | None = None,
        command: list[str] | None = None,
    ) -> tuple[str, Path]:
        jid = _id(name)
        report = root / jid / "report"
        (report / "export-adapter").mkdir(parents=True)
        made = Job(
            jid,
            kind,
            str(report),
            source,
            command or [],
            EPOCH_TS,
            status=status,
            exit_code=0 if status == "finished" else None,
            started_at=EPOCH_TS,
            finished_at=EPOCH_TS if status == "finished" else None,
            request={"kind": kind, **(request or {})},
        )
        (root / jid / "job.json").write_text(json.dumps(made.summary()), encoding="utf-8")
        return jid, report / "export-adapter"

    run_id, run_adapter = seed_job("dep-run", "train")
    unrelated_id, _ = seed_job("dep-other", "train")

    # 1. Active merge job whose saved source.yaml references the finished run's adapter.
    merge_id = _id("dep-merge")
    merge_yaml = root / merge_id / "source.yaml"
    merge_yaml.parent.mkdir(parents=True)
    merge_yaml.write_text(
        f"merge_method: linear\nmodels:\n  - model: {run_adapter}\n    parameters:\n      weight: 0.5\n",
        encoding="utf-8",
    )
    seed_job("dep-merge", "merge", source=str(merge_yaml))

    # 2. Active recipe job whose source_path YAML references the finished run via relative "../".
    recipe_yaml = root / "external-recipe.yaml"
    recipe_yaml.write_text(
        f"model: ./{run_id}/report/export-adapter\ndata:\n  train_path: data.jsonl\n",
        encoding="utf-8",
    )
    recipe_id, _ = seed_job(
        "dep-recipe", "recipe", source=str(recipe_yaml), request={"source_path": str(recipe_yaml)}
    )

    # 3. Active merge job with unparseable YAML (conservatively treated as dependent).
    bad_yaml_id = _id("dep-bad-yaml")
    bad_yaml = root / bad_yaml_id / "source.yaml"
    bad_yaml.parent.mkdir(parents=True)
    bad_yaml.write_text("models: [unclosed\n", encoding="utf-8")
    seed_job("dep-bad-yaml", "merge", source=str(bad_yaml))

    # 4. Active train job referencing the finished run via ~/... and .. path traversal.
    tilde_adapter = f"~/jobs/{run_id}/report/export-adapter"
    tilde_id, _ = seed_job("dep-tilde", "train", request={"model": tilde_adapter})
    dotdot_adapter = f"{root}/sibling/../{run_id}/report/export-adapter"
    dotdot_id, _ = seed_job("dep-dotdot", "train", request={"model": dotdot_adapter})

    # 5. Active train job referencing the finished run inside nested request["overrides"] dict.
    overrides_id, _ = seed_job(
        "dep-overrides",
        "train",
        request={"overrides": {"model": str(run_adapter), "nested": {"extra": "ok"}}},
    )

    # 6. Active merge job with valid YAML referencing only an unrelated model.
    clean_merge_id = _id("dep-clean-merge")
    clean_yaml = root / clean_merge_id / "source.yaml"
    clean_yaml.parent.mkdir(parents=True)
    clean_yaml.write_text(
        "merge_method: linear\nmodels:\n  - model: Qwen/Qwen3-4B\n    parameters:\n      weight: 1.0\n",
        encoding="utf-8",
    )
    seed_job("dep-clean-merge", "merge", source=str(clean_yaml))

    store = JobStore(root)
    try:
        client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))
        for active_id in (merge_id, recipe_id, bad_yaml_id, tilde_id, dotdot_id, overrides_id):
            store._jobs[active_id].status = "running"
            resp = client.delete(f"/v0/jobs/{run_id}", headers=AUTH)
            assert resp.status_code == 409, f"expected 409 while {active_id} active, got {resp.status_code}"
            store._jobs[active_id].status = "finished"

        # Valid active merge referencing only an unrelated model does not block deleting run_id.
        store._jobs[clean_merge_id].status = "running"
        assert client.delete(f"/v0/jobs/{run_id}", headers=AUTH).status_code == 204
        assert not (root / run_id).exists()
        assert (root / unrelated_id).is_dir()
        store._jobs[clean_merge_id].status = "finished"
    finally:
        store.close()


def test_create_rechecks_referenced_run_under_admission_lock_against_concurrent_delete(
    tmp_path, monkeypatch
):
    """If a finished run is deleted after JobStore.create validates it and before create acquires
    admission_lock, create must refuse cleanly rather than admitting a job on deleted files."""
    from actuator.server import jobs as jobs_mod

    root = tmp_path / "jobs"
    run_id = _id("toctou-run")
    report = root / run_id / "report"
    adapter = report / "export-adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3-0.6B"}), encoding="utf-8"
    )
    (report / "receipt.json").write_text(
        json.dumps({"schema": "actuator.receipt/v1", "export": {"path": str(adapter)}}),
        encoding="utf-8",
    )
    made = Job(
        run_id,
        "train",
        str(report),
        "data.jsonl",
        [],
        EPOCH_TS,
        status="finished",
        exit_code=0,
        started_at=EPOCH_TS,
        finished_at=EPOCH_TS,
    )
    (root / run_id / "job.json").write_text(json.dumps(made.summary()), encoding="utf-8")

    store = JobStore(root)
    try:
        before_dirs = {p.name for p in root.iterdir() if p.is_dir()}
        monkeypatch.setattr(jobs_mod, "refuse_unequipped", lambda *_a, **_k: store.remove(run_id))
        monkeypatch.setattr(
            store, "run_model", lambda jid: (
                (adapter, False) if jid in store._jobs else (_ for _ in ()).throw(
                    ActuatorRefusal(f"no job {jid}", code="no_model")
                )
            )
        )
        with pytest.raises(ActuatorRefusal, match=f"no job {run_id}"):
            store.create({"kind": "export", "job": run_id, "format": "adapter"})
        assert run_id not in store._jobs
        # No new job admitted and no orphan directory left behind.
        assert list(store._jobs) == []
        after_dirs = {p.name for p in root.iterdir() if p.is_dir()}
        assert after_dirs == before_dirs - {run_id}
    finally:
        store.close()


def test_hub_token_and_cache_delete_clear_cached_model_meta_and_publish_models_changed(
    tmp_path, monkeypatch
):
    """A cached gated_model refusal in POST /v0/train/preview must clear immediately on
    POST /v0/hub/token (and DELETE /v0/hub/token and POST /v0/cache/delete), publishing
    models.changed each time."""
    from actuator.errors import refusal_record
    from actuator.server import api as api_mod

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    signed_in = [False]
    meta_calls = [0]

    def _fake_learn_meta(key: tuple[str, bool]) -> dict[str, Any]:
        meta_calls[0] += 1
        if not signed_in[0]:
            exc = ActuatorRefusal(
                f"{key[0]} is a gated model; sign in with a Hugging Face token.",
                code="gated_model",
            )
            return {"ok": False, "retry": False, "refusal": refusal_record(exc)}
        return {"ok": True, "retry": False, "refusal": None}

    def _fake_login(token: Any) -> dict[str, Any]:
        assert token == "hf_valid_token"
        signed_in[0] = True
        return {"saved": True, "name": "tester"}

    def _fake_logout() -> None:
        signed_in[0] = False

    def _fake_preview_prepare(_body: dict[str, Any]) -> tuple[str, None]:
        return "actuator train --data example:tiny-sft --model gated-org/secret-model", None

    def _fake_preview_in_process(_body: dict[str, Any]) -> dict[str, Any]:
        return {
            "recipe": "model: gated-org/secret-model\n",
            "settings": [],
            "split": None,
            "command": "actuator train --data example:tiny-sft --model gated-org/secret-model",
            "out": None,
            "estimate": None,
            "refused": None,
            "plan": {
                "engine": "trl",
                "engine_installed": True,
                "steps": 10,
                "quant_4bit": None,
                "notes": [],
            },
        }

    class _FakeStrategy:
        def execute(self) -> None:
            pass

    class _FakeCacheInfo:
        repos = [
            SimpleNamespace(
                repo_type="model",
                repo_id="gated-org/secret-model",
                revisions=[SimpleNamespace(commit_hash="abc123")],
            )
        ]

        def delete_revisions(self, *_revs: str) -> _FakeStrategy:
            return _FakeStrategy()

    monkeypatch.setattr(api_mod, "_learn_model_meta", _fake_learn_meta)
    monkeypatch.setattr(api_mod, "_hub_login", _fake_login)
    monkeypatch.setattr(api_mod, "_hub_logout", _fake_logout)
    monkeypatch.setattr(api_mod, "_preview_prepare", _fake_preview_prepare)
    monkeypatch.setattr(api_mod, "_train_preview_in_process", _fake_preview_in_process)
    monkeypatch.setattr(
        api_mod, "_hub", lambda: SimpleNamespace(scan_cache_dir=lambda: _FakeCacheInfo())
    )
    monkeypatch.setattr(api_mod, "_cache", lambda _root: {"cache": "", "size_bytes": 0, "models": [], "disks": {}})

    store = JobStore(tmp_path / "jobs")
    try:
        published: list[str] = []
        orig_publish = store.events.publish
        monkeypatch.setattr(
            store.events,
            "publish",
            lambda kind, body: (published.append(kind), orig_publish(kind, body)),
        )
        client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))
        req = {"source_hub": "example:tiny-sft", "model": "gated-org/secret-model"}

        # 1. Signed out: gated_model refusal is learned and cached.
        r1 = client.post("/v0/train/preview", json=req, headers=AUTH)
        assert r1.status_code == 200
        assert r1.json()["refused"]["code"] == "gated_model"
        assert meta_calls[0] == 1

        # Second call serves the cached refusal without re-probing.
        r2 = client.post("/v0/train/preview", json=req, headers=AUTH)
        assert r2.status_code == 200
        assert r2.json()["refused"]["code"] == "gated_model"
        assert meta_calls[0] == 1

        # 2. POST /v0/hub/token clears model_meta + listed and publishes models.changed.
        published.clear()
        tok = client.post("/v0/hub/token", json={"token": "hf_valid_token"}, headers=AUTH)
        assert tok.status_code == 200
        assert "models.changed" in published

        # Immediately re-probes Hub and succeeds (no stale gated_model refusal).
        r3 = client.post("/v0/train/preview", json=req, headers=AUTH)
        assert r3.status_code == 200
        assert r3.json()["refused"] is None
        assert r3.json()["plan"]["engine_installed"] is True
        assert meta_calls[0] == 2

        # 3. DELETE /v0/hub/token clears caches and publishes models.changed.
        published.clear()
        out = client.delete("/v0/hub/token", headers=AUTH)
        assert out.status_code == 204
        assert "models.changed" in published
        r4 = client.post("/v0/train/preview", json=req, headers=AUTH)
        assert r4.status_code == 200
        assert r4.json()["refused"]["code"] == "gated_model"
        assert meta_calls[0] == 3

        # 4. POST /v0/cache/delete clears caches and publishes models.changed.
        signed_in[0] = True
        published.clear()
        cdel = client.post(
            "/v0/cache/delete", json={"id": "gated-org/secret-model"}, headers=AUTH
        )
        assert cdel.status_code == 200
        assert "models.changed" in published
        r5 = client.post("/v0/train/preview", json=req, headers=AUTH)
        assert r5.status_code == 200
        assert r5.json()["refused"] is None
        assert meta_calls[0] == 4
    finally:
        store.close()

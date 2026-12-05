"""Regression tests for desktop backend, receipt verification, SSE shutdown, and server fixes."""

from __future__ import annotations

import builtins
import json
import socket
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from actuator.audit.evidence import Artifact, EvidenceBundle
from actuator.audit.receipt import RECEIPT_SCHEMA, write_receipt
from actuator.errors import ActuatorRefusal, refusal_record
from actuator.server import cli as serve_cli
from actuator.server.api import JobAPIServer, create_app
from actuator.server.jobs import Job, JobStore, RootInUse, job_request

TOKEN = "desktop-fixes-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
EPOCH_TS = "2026-12-04T00:00:00Z"


def _record_job(
    root: Path,
    job_id: str,
    report: Path,
    *,
    kind: str = "train",
    status: str = "finished",
    project: str = "Demo Project",
) -> None:
    job = Job(
        job_id,
        kind,
        str(report),
        "train.jsonl",
        [],
        EPOCH_TS,
        status=status,
        exit_code=0 if status == "finished" else None,
        started_at=EPOCH_TS,
        finished_at=EPOCH_TS if status == "finished" else None,
        project=project,
    )
    (root / job_id).mkdir(parents=True, exist_ok=True)
    (root / job_id / "job.json").write_text(json.dumps(job.summary()), encoding="utf-8")


def _write_signed_receipt(
    report: Path,
    *,
    heldout: dict[str, Any],
    ship_gate: dict[str, Any] | None = None,
) -> Path:
    report.mkdir(parents=True, exist_ok=True)
    ev_file = report / "heldout.json"
    ev_file.write_text(json.dumps({"scores": [1.0, 0.5]}), encoding="utf-8")
    bundle = EvidenceBundle(
        claim="heldout",
        artifacts=(Artifact.of(ev_file, root=report),),
    )
    doc: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "heldout": heldout,
        "ship_gate": ship_gate or {"status": "certified", "alpha": 0.05, "blocks_export": False},
        "evidence": [bundle.as_dict()],
    }
    return write_receipt(report, doc)


# ------------------------------------------------------------------ 1. Receipt Verification (2.2)
def test_tampered_and_corrupt_receipts_return_unverified_everywhere(tmp_path):
    root = tmp_path / "jobs"

    # A. Clean, cryptographically verified improved receipt
    valid_report = tmp_path / "valid-report"
    _write_signed_receipt(
        valid_report,
        heldout={
            "metric": "nll",
            "n": 20,
            "better": 18,
            "worse": 1,
            "ties": 1,
            "p_value": 0.0001,
            "delta": 0.42,
            "mean_delta": 0.42,
            "verdict": "improved",
            "generation_sanity": {
                "n_examples": 4,
                "eos_rate_base": 1.0,
                "eos_rate_trained": 1.0,
                "loop_count_base": 0,
                "loop_count_trained": 0,
                "empty_count_base": 0,
                "empty_count_trained": 0,
                "garbage_count_base": 0,
                "garbage_count_trained": 0,
                "passed": True,
                "warnings": [],
            },
        },
    )
    _record_job(root, "valid-job", valid_report, project="Verified Project")

    # B. Receipt tampered after signing (digest mismatch!)
    tampered_report = tmp_path / "tampered-report"
    tampered_path = _write_signed_receipt(
        tampered_report,
        heldout={
            "metric": "nll",
            "n": 20,
            "better": 18,
            "worse": 1,
            "ties": 1,
            "p_value": 0.0001,
            "delta": 0.42,
            "verdict": "improved",
        },
    )
    raw = json.loads(tampered_path.read_text(encoding="utf-8"))
    raw["heldout"]["better"] = 20
    tampered_path.write_text(json.dumps(raw), encoding="utf-8")
    _record_job(root, "tampered-job", tampered_report, project="Tampered Project")

    # C. Evidence artifact modified after signing
    artifact_tampered = tmp_path / "artifact-tampered"
    _write_signed_receipt(
        artifact_tampered,
        heldout={
            "metric": "nll",
            "n": 20,
            "better": 19,
            "worse": 0,
            "ties": 1,
            "p_value": 0.0001,
            "delta": 0.5,
            "verdict": "improved",
        },
    )
    (artifact_tampered / "heldout.json").write_text('{"tampered": true}', encoding="utf-8")
    _record_job(root, "artifact-tampered-job", artifact_tampered, project="Artifact Tampered")

    # D. Corrupt unparseable receipt JSON
    corrupt_report = tmp_path / "corrupt-report"
    corrupt_report.mkdir(parents=True)
    (corrupt_report / "receipt.json").write_text("{not valid json", encoding="utf-8")
    _record_job(root, "corrupt-job", corrupt_report, project="Corrupt Project")

    store = JobStore(root)
    try:
        client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))

        # /v0/jobs
        jobs = {j["id"]: j for j in client.get("/v0/jobs", headers=AUTH).json()["jobs"]}
        assert jobs["valid-job"]["verified"] is True
        assert jobs["valid-job"]["outcome"] == "better"
        assert jobs["valid-job"]["heldout"]["better"] == 18
        assert jobs["valid-job"]["heldout"]["worse"] == 1
        assert jobs["valid-job"]["heldout"]["same"] == 1
        assert jobs["valid-job"]["heldout"]["total"] == 20
        assert jobs["valid-job"]["generation_sanity"]["passed"] is True

        for bad_id in ("tampered-job", "artifact-tampered-job", "corrupt-job"):
            assert jobs[bad_id]["outcome"] == "unverified", f"{bad_id} must be unverified in /v0/jobs"
            assert jobs[bad_id]["verified"] is False
            assert "heldout" not in jobs[bad_id]
            assert jobs[bad_id]["integrity_problems"]

            # /v0/jobs/{id}
            single = client.get(f"/v0/jobs/{bad_id}", headers=AUTH).json()
            assert single["outcome"] == "unverified"
            assert single["verified"] is False
            assert "heldout" not in single

            # /v0/jobs/{id}/documents
            docs = client.get(f"/v0/jobs/{bad_id}/documents", headers=AUTH).json()
            assert docs["verified"] is False
            assert docs["outcome"] == "unverified"
            assert docs["receipt"]["verified"] is False
            assert docs["receipt"]["integrity_problems"]

            # /v0/jobs/{id}/stream
            stream_resp = client.get(f"/v0/jobs/{bad_id}/stream", headers=AUTH)
            assert stream_resp.status_code == 200
            assert '"outcome": "unverified"' in stream_resp.text
            assert '"verified": false' in stream_resp.text

        # /v0/projects
        projects = {
            p["name"]: p for p in client.get("/v0/projects", headers=AUTH).json()["projects"]
        }
        assert projects["Verified Project"]["latest_outcome"] == "better"
        assert projects["Verified Project"]["latest_verified"] is True
        assert projects["Tampered Project"]["latest_outcome"] == "unverified"
        assert projects["Tampered Project"]["latest_verified"] is False
        assert projects["Artifact Tampered"]["latest_outcome"] == "unverified"
        assert projects["Corrupt Project"]["latest_outcome"] == "unverified"
    finally:
        store.close()


# ------------------------------------------------------------------ 2. Generation Warning (2.3)
def test_generation_warning_outcome_and_sanity_fields_surface_cleanly(tmp_path):
    root = tmp_path / "jobs"
    report = tmp_path / "looping-report"
    _write_signed_receipt(
        report,
        heldout={
            "metric": "nll",
            "n": 20,
            "better": 18,
            "worse": 1,
            "ties": 1,
            "p_value": 0.0001,
            "delta": 0.35,
            "verdict": "generation_warning",
            "generation_sanity": {
                "n_examples": 5,
                "eos_rate_base": 1.0,
                "eos_rate_trained": 0.4,
                "loop_count_base": 0,
                "loop_count_trained": 3,
                "empty_count_base": 0,
                "empty_count_trained": 0,
                "garbage_count_base": 0,
                "garbage_count_trained": 0,
                "passed": False,
                "warnings": ["3 of 5 trained replies entered a repetition loop"],
            },
        },
        ship_gate={"status": "generation_warning", "alpha": 0.05, "blocks_export": False},
    )
    _record_job(root, "loop-job", report, project="Looping Project")

    store = JobStore(root)
    try:
        client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))
        job = client.get("/v0/jobs/loop-job", headers=AUTH).json()
        assert job["verified"] is True
        assert job["outcome"] == "generation_warning"
        assert job["heldout"]["better"] == 18
        assert job["heldout"]["worse"] == 1
        assert job["heldout"]["same"] == 1
        assert job["heldout"]["total"] == 20
        assert job["generation_sanity"]["passed"] is False
        assert job["generation_sanity"]["loop_count_trained"] == 3
        assert job["generation_sanity"]["eos_rate_trained"] == 0.4
        assert job["generation_sanity"]["warnings"] == [
            "3 of 5 trained replies entered a repetition loop"
        ]

        projects = {
            p["name"]: p for p in client.get("/v0/projects", headers=AUTH).json()["projects"]
        }
        assert projects["Looping Project"]["latest_outcome"] == "generation_warning"
        assert projects["Looping Project"]["latest_verified"] is True
    finally:
        store.close()


# ------------------------------------------------------------------ 3. Engine Add-ons (1.1)
def test_addons_include_training_engines_mlx_cuda_trl(tmp_path):
    store = JobStore(tmp_path / "jobs")
    try:
        client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))
        addons = {a["name"]: a for a in client.get("/v0/addons", headers=AUTH).json()["addons"]}
        assert {"mlx", "cuda", "trl"} <= set(addons)
        assert addons["mlx"]["category"] == "Engines"
        assert "mlx-lm" in addons["mlx"]["packages"]
        assert "mlx-lm-lora" in addons["mlx"]["packages"]
        assert addons["cuda"]["category"] == "Engines"
        assert {"torch", "transformers", "trl", "peft", "bitsandbytes", "datasets"} <= set(
            addons["cuda"]["packages"]
        )
        assert addons["trl"]["category"] == "Engines"
        assert {"torch", "transformers", "trl", "peft", "datasets"} <= set(addons["trl"]["packages"])
    finally:
        store.close()


# ------------------------------------------------------------------ 4. Missing-torch Refusal (1.1)
def test_refuse_unavailable_raises_clean_refusal_when_torch_missing(monkeypatch):
    from actuator.adapters.trl.appliance import refuse_unavailable

    real_import = builtins.__import__

    def _no_torch(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_torch)
    dummy_recipe = SimpleNamespace()
    with pytest.raises(ActuatorRefusal) as exc_info:
        refuse_unavailable(dummy_recipe)  # type: ignore[arg-type]
    msg = str(exc_info.value)
    assert "torch" in msg
    assert "actuator-train[" in msg
    rec = refusal_record(exc_info.value)
    assert rec["code"] == "refused"
    assert rec["remedies"]


# ------------------------------------------------------------------ 5. Clean Fast SSE Shutdown (5.3)
def test_sse_stream_exits_cleanly_and_fast_on_server_shutdown(tmp_path):
    store = JobStore(tmp_path / "jobs")
    server = JobAPIServer(("127.0.0.1", 0), store, token=TOKEN)
    # Must NOT impose a 1s global timeout that cuts off normal in-flight HTTP requests.
    assert server._uvicorn.config.timeout_graceful_shutdown is None

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base = f"http://{host}:{port}"

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(
                urllib.request.Request(f"{base}/v0/version", headers=AUTH), timeout=2
            ):
                break
        except Exception:
            time.sleep(0.05)

    sock = socket.create_connection((host, port), timeout=5.0)
    try:
        req = (
            f"GET /v0/events HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Authorization: Bearer {TOKEN}\r\n"
            f"Accept: text/event-stream\r\n\r\n"
        ).encode("utf-8")
        sock.sendall(req)
        sock.settimeout(3.0)
        buf = b""
        while b"event: connected" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
        assert b"event: connected" in buf

        # Trigger shutdown WHILE the SSE client connection is open!
        t0 = time.monotonic()
        server.shutdown()
        thread.join(timeout=3.0)
        elapsed = time.monotonic() - t0
        assert not thread.is_alive(), "server hung with open SSE stream"
        assert elapsed < 1.0, f"expected fast SSE shutdown (<1s), took {elapsed:.2f}s"

        # Client receives clean EOF after SSE generator exits.
        sock.settimeout(1.0)
        remaining = sock.recv(4096)
        assert remaining == b"" or remaining == b"0\r\n\r\n"
    finally:
        sock.close()
        store.close()
        server.server_close()


# ------------------------------------------------------------------ 6. Stale Lockfile Recovery (5.1)
def test_stale_runtime_files_and_lockfile_recovery(tmp_path, monkeypatch):
    rt_dir = tmp_path / "runtime"
    rt_dir.mkdir(mode=0o700)
    jobs_root = (tmp_path / "jobs").resolve()

    dead_json = rt_dir / "serve-999999.json"
    dead_html = rt_dir / "serve-999999-open.html"
    corrupt_json = rt_dir / "serve-bad.json"
    dead_json.write_text(
        json.dumps({"pid": 999999, "url": "http://127.0.0.1:8765/", "token": "t", "root": str(jobs_root)}),
        encoding="utf-8",
    )
    dead_html.write_text("<html></html>", encoding="utf-8")
    corrupt_json.write_text("{corrupt", encoding="utf-8")

    monkeypatch.setattr(serve_cli, "runtime_dir", lambda: rt_dir)
    assert serve_cli._running(jobs_root) is None
    assert not dead_json.exists()
    assert not dead_html.exists()
    assert not corrupt_json.exists()

    # JobStore acquires lock, refuses duplicate while open, and re-acquires cleanly after close.
    store1 = JobStore(jobs_root)
    try:
        lock_text = (jobs_root / ".serve.lock").read_text(encoding="utf-8").strip()
        assert lock_text.isdecimal()
        with pytest.raises(RootInUse):
            JobStore(jobs_root)
    finally:
        store1.close()

    store2 = JobStore(jobs_root)
    store2.close()


# ------------------------------------------------------------------ 6b. Real Subprocess SIGTERM & Secret Hygiene
def test_desktop_managed_serve_sigterm_exits_fast_cleans_runtime_and_hides_token(tmp_path):
    import os
    import signal
    import subprocess
    import sys

    jobs_root = tmp_path / "jobs"
    # Pick a free loopback port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    secret_token = "super-secret-desktop-managed-token-xyz"
    env = {
        **os.environ,
        "ACTUATOR_SERVER_TOKEN": secret_token,
        "ACTUATOR_DESKTOP_MANAGED": "1",
        "PYTHONUNBUFFERED": "1",
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "actuator.cli",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--root",
            str(jobs_root),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    sock = None
    try:
        # Wait until live server answers /v0/version
        deadline = time.monotonic() + 10.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v0/version",
                    headers={"Authorization": f"Bearer {secret_token}"},
                )
                with urllib.request.urlopen(req, timeout=1):
                    ready = True
                    break
            except Exception:
                time.sleep(0.05)
        assert ready, f"serve subprocess failed to start: {proc.stdout.read() if proc.stdout else ''}"

        # Verify runtime info file exists and has 0600 mode on POSIX
        rt_dir = serve_cli.runtime_dir()
        info_file = rt_dir / f"serve-{proc.pid}.json"
        opener_file = rt_dir / f"serve-{proc.pid}-open.html"
        assert info_file.is_file()
        assert opener_file.is_file()
        if os.name == "posix":
            assert (info_file.stat().st_mode & 0o777) == 0o600

        # Open a live SSE /v0/events connection and leave it open during SIGTERM!
        sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        sock.sendall(
            (
                f"GET /v0/events HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Authorization: Bearer {secret_token}\r\n"
                f"Accept: text/event-stream\r\n\r\n"
            ).encode("utf-8")
        )
        sock.settimeout(3.0)
        buf = b""
        while b"event: connected" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
        assert b"event: connected" in buf

        # Send SIGTERM while SSE stream is open: must exit cleanly & fast with zero leftovers!
        t0 = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=4.0)
        elapsed = time.monotonic() - t0

        assert proc.returncode == 0, f"expected clean exit 0, got {proc.returncode}:\n{out}"
        assert elapsed < 2.0, f"expected fast graceful SIGTERM exit (<2s), took {elapsed:.2f}s"
        assert "Traceback" not in out, f"unexpected traceback on graceful shutdown:\n{out}"
        assert secret_token not in out, f"secret token leaked into desktop server log:\n{out}"
        assert not info_file.exists(), "serve-<pid>.json was not cleaned up on graceful SIGTERM"
        assert not opener_file.exists(), "serve-<pid>-open.html was not cleaned up on graceful SIGTERM"
    finally:
        if sock is not None:
            sock.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3.0)


# ------------------------------------------------------------------ 7. Documents-to-Examples (3.4)
def test_generate_documents_accepts_count_defaults_max_new_tokens_and_rejects_unknown(tmp_path):
    doc_file = tmp_path / "guide.txt"
    doc_file.write_text("Actuator trains open models cleanly on local hardware.\n", encoding="utf-8")
    folder = tmp_path / "job"
    folder.mkdir()

    # Way 1: YAML source_text with count and omitted max_new_tokens (as Studio sends)
    src1, text1, flags1 = job_request(
        "generate",
        {
            "kind": "generate",
            "documents": str(doc_file),
            "source_text": "backend: ollama\nmodel: qwen3:4b\ncount: 25\n",
        },
        folder,
    )
    assert src1 == str(folder / "source.yaml")
    assert text1 is not None
    parsed1 = yaml.safe_load(text1)
    assert parsed1["max_new_tokens"] == 512
    assert "count" not in parsed1
    assert "--documents" in flags1

    # Way 2: Direct structured JSON fields with max_examples alias and no source_text
    src2, text2, flags2 = job_request(
        "generate",
        {
            "kind": "generate",
            "documents": str(doc_file),
            "backend": "ollama",
            "model": "qwen3:4b",
            "max_examples": 15,
        },
        folder,
    )
    assert src2 == str(folder / "source.yaml")
    parsed2 = yaml.safe_load(text2 or "")
    assert parsed2["model"] == "qwen3:4b"
    assert parsed2["max_new_tokens"] == 512
    assert "--documents" in flags2

    # Unknown YAML key is still strictly refused
    with pytest.raises(ActuatorRefusal, match="Unknown generation spec key"):
        job_request(
            "generate",
            {
                "kind": "generate",
                "documents": str(doc_file),
                "source_text": "backend: ollama\nmodel: qwen3:4b\nbogus_key: 123\n",
            },
            folder,
        )

    # Unknown top-level body key is strictly refused
    with pytest.raises(ActuatorRefusal, match="Unknown generate field"):
        job_request(
            "generate",
            {
                "kind": "generate",
                "documents": str(doc_file),
                "model": "qwen3:4b",
                "totally_bogus": True,
            },
            folder,
        )

    # End-to-end live generate job against stub Ollama server (omitting max_new_tokens,
    # using count alias) works cleanly!
    class _QAStub(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            payload = json.dumps(
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            [{"question": "What does Actuator do?", "answer": "Trains open models."}]
                        ),
                    }
                }
            ).encode("utf-8")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    store = JobStore(tmp_path / "jobs")
    try:
        client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))
        with HTTPServer(("127.0.0.1", 0), _QAStub) as ollama:
            threading.Thread(target=ollama.serve_forever, daemon=True).start()
            endpoint = f"http://127.0.0.1:{ollama.server_address[1]}"
            # Prompt-mode generate omitting max_new_tokens defaults cleanly to 512.
            created = client.post(
                "/v0/jobs",
                json={
                    "kind": "generate",
                    "source_text": (
                        f"backend: ollama\nmodel: stub\nendpoint: {endpoint}\n"
                        "prompts: [Explain Actuator]\ncount: 5\n"
                    ),
                },
                headers=AUTH,
            )
            assert created.status_code == 201, created.text
            job_id = created.json()["id"]
            deadline = time.monotonic() + 60.0
            final = None
            while time.monotonic() < deadline:
                cur = client.get(f"/v0/jobs/{job_id}", headers=AUTH).json()
                if cur["status"] == "finished":
                    final = cur
                    break
                time.sleep(0.2)
            assert final is not None and final["exit_code"] == 0, final
            out_rows = (
                (Path(final["report"]) / "generated.jsonl").read_text(encoding="utf-8").splitlines()
            )
            assert len(out_rows) == 1

            # Also verify --documents end-to-end when markitdown ([documents] extra) is installed.
            import importlib.util

            if importlib.util.find_spec("markitdown") is not None:
                doc_created = client.post(
                    "/v0/jobs",
                    json={
                        "kind": "generate",
                        "documents": str(doc_file),
                        "source_text": (
                            f"backend: ollama\nmodel: stub\nendpoint: {endpoint}\ncount: 5\n"
                        ),
                    },
                    headers=AUTH,
                )
                assert doc_created.status_code == 201, doc_created.text
                doc_job_id = doc_created.json()["id"]
                doc_final = None
                deadline = time.monotonic() + 60.0
                while time.monotonic() < deadline:
                    cur = client.get(f"/v0/jobs/{doc_job_id}", headers=AUTH).json()
                    if cur["status"] == "finished":
                        doc_final = cur
                        break
                    time.sleep(0.2)
                assert doc_final is not None and doc_final["exit_code"] == 0, doc_final
                doc_rows = (
                    (Path(doc_final["report"]) / "generated.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                )
                assert len(doc_rows) >= 1
            ollama.shutdown()
    finally:
        store.close()


# ------------------------------------------------------------------ 8. Preview & Validate Round-Trip
def test_train_preview_and_validate_roundtrip_overrides_and_control(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    data_file = tmp_path / "train.jsonl"
    data_file.write_text(
        "\n".join(
            json.dumps({"prompt": f"Question {i}", "completion": f"Answer {i}"})
            for i in range(40)
        )
        + "\n",
        encoding="utf-8",
    )
    replay_file = tmp_path / "replay.jsonl"
    replay_file.write_text(
        json.dumps({"prompt": "General Q", "completion": "General A"}) + "\n",
        encoding="utf-8",
    )

    store = JobStore(tmp_path / "jobs")
    try:
        client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))
        prev = client.post(
            "/v0/train/preview",
            json={
                "source_path": str(data_file),
                "mode": "fast",
                "overrides": {
                    "lora.r": 16,
                    "lora.alpha": 32,
                    "training.per_device_train_batch_size": 2,
                    "training.save_steps": 50,
                },
                "control": {
                    "preserve_kl": 0.1,
                    "adaptive_kl": 0.15,
                    "replay_mix": f"{replay_file}:0.1",
                    "safety": True,
                    "early_stop": True,
                },
            },
            headers=AUTH,
        )
        assert prev.status_code == 200, prev.text
        body = prev.json()
        assert body["refused"] is None, body["refused"]
        recipe_yaml = body["recipe"]
        assert isinstance(recipe_yaml, str) and recipe_yaml.strip()
        parsed = yaml.safe_load(recipe_yaml)
        assert parsed["lora"]["r"] == 16
        assert parsed["lora"]["alpha"] == 32
        assert parsed["training"]["per_device_train_batch_size"] == 2
        assert parsed["training"]["save_steps"] == 50
        assert parsed["control"]["preserve"]["kl_coef"] == pytest.approx(0.1)
        assert parsed["control"]["preserve"]["replay_ratio"] == pytest.approx(0.1)
        assert parsed["control"]["adaptive_kl"]["target"] == pytest.approx(0.15)
        assert parsed["training"]["select_best"] is True
        assert parsed["training"]["early_stopping_patience"] == 3

        # Preview YAML with select_best=true rightly needs a split dataset when fed to /v0/validate
        # directly; disabling select_best (or splitting data first) validates cleanly end-to-end.
        parsed_nosplit = dict(parsed)
        parsed_nosplit["training"] = {
            k: v
            for k, v in parsed["training"].items()
            if k not in ("select_best", "early_stopping_patience")
        }
        validated = client.post(
            "/v0/validate",
            json={"source_text": yaml.safe_dump(parsed_nosplit, sort_keys=False)},
            headers=AUTH,
        )
        assert validated.status_code == 200
        assert validated.json()["ok"] is True, validated.json()

        # Also validate quantization override accepts canonical nf4 / affine4 cleanly in job_request
        folder = tmp_path / "qcheck"
        folder.mkdir()
        _, _, q_flags = job_request(
            "train",
            {"source_path": str(data_file), "overrides": {"quantization": "nf4"}},
            folder,
        )
        assert any(f.startswith("--quant") and "nf4" in f for f in q_flags), q_flags
    finally:
        store.close()

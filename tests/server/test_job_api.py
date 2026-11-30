"""The Job API v0, driven over HTTP as the web app drives it."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from actuator.audit.evidence import digest_file
from actuator.audit.receipt import RECEIPT_SCHEMA, read_receipt
from actuator.server.api import JobAPIServer
from actuator.server.jobs import Job, JobStore

ROOT = Path(__file__).resolve().parents[2]
MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5@4b10ebee6e13a2669155516652960f50984399fd"
TOKEN = "job-api-test-token"  # every route needs the server's token (Jupyter Server's scheme)


@contextmanager
def serving(root: Path):
    store = JobStore(root)
    server = JobAPIServer(("127.0.0.1", 0), store, token=TOKEN)
    server.daemon_threads = False  # server_close() joins the handler threads: none outlives the test
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        store.close()
        server.server_close()


def _not_json(constant: str):
    raise ValueError(f"{constant} is not JSON; a browser's JSON.parse rejects it")


def call(base: str, path: str, body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()  # data makes it a POST
    try:
        token = {"Authorization": f"Bearer {TOKEN}"}
        request = urllib.request.Request(base + path, data, headers=token)
        response = urllib.request.urlopen(request, timeout=120)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        raw = response.read()
        is_json = response.headers.get_content_type() == "application/json"
        return response.status, json.loads(raw, parse_constant=_not_json) if is_json else raw


def finished(base: str, job_id: str) -> dict:
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        job = call(base, f"/v0/jobs/{job_id}")[1]
        if job["status"] == "finished":
            return job
        time.sleep(0.5)
    pytest.fail(f"job {job_id} did not finish within 300 s")


class _Ollama(BaseHTTPRequestHandler):  # a local model's /api/chat answer (no Ollama here)
    def do_POST(self) -> None:  # HTTP/1.0: the reply ends where the connection closes
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"message": {"role": "assistant", "content": "ok"}}).encode())


def test_the_web_app_gets_its_page_and_strict_json_for_a_receipt_with_nan(tmp_path):
    """The web app. Failures: no answer or no page at ``/``; a real receipt's bare
    ``NaN`` sent as JSON a browser rejects, so the report can never be shown; a
    receipt whose evidence no longer verifies, or cannot be read, served without
    its integrity problems or not at all; a job a dead server left running listed
    as running forever; a job that never ran answered with anything but null
    documents; a workflow job reporting into its own ``report:``, which another
    run can write; a pasted CSV saved for a train job as JSON lines, so it is refused
    as not JSON; asking ``explain`` about a job with no report yet answered
    as a defect (3); a model list that is not the committed measurements; an
    export job whose report does not hold the converter's output; and a generate job
    with a pasted spec whose report does not hold the local model's rows, each with
    its provenance; and a job list departing from ``docs/api/job-api-v0.yaml``."""
    from .test_contract import check  # here, since test_contract imports this module
    report, root = tmp_path / "report", tmp_path / "jobs"
    report.mkdir()
    gone = {"claim": "c", "artifacts": [{"path": "gone.json", "sha256": "-", "size_bytes": 0}]}
    receipt = {"schema": RECEIPT_SCHEMA, "contract": {"grad_clip": {"last_raw_norm": math.nan}},
               "evidence": [gone, {"artifacts": []}]}  # the second entry has no claim
    (report / "receipt.json").write_text(json.dumps(receipt))  # bare NaN, as receipts are written
    began = "2026-10-09T00:00:01Z"
    for job_id, at, status, started_at in (("recorded", report, "finished", began),
                                           ("lost", tmp_path / "no", "running", began),
                                           ("unstarted", root / "unstarted" / "report", "finished", None)):
        job = Job(job_id, "recipe", str(at), "r.yaml", [], "2026-10-09T00:00:00Z", status,
                  started_at=started_at)
        (root / job_id).mkdir(parents=True)
        (root / job_id / "job.json").write_text(json.dumps(job.summary()))  # as a restart finds it
    with serving(root) as api:
        models = json.loads((ROOT / "actuator" / "ui" / "models.json").read_text())
        # The committed list, beside this machine and the default train picks for it.
        listed = call(api, "/v0/models")[1]
        assert listed["models"] == models["models"] and models["models"]  # as committed
        status, page = call(api, "/")
        assert status == 200 and page
        documents = call(api, "/v0/jobs/recorded/documents")[1]
        assert documents["receipt"]["contract"]["grad_clip"]["last_raw_norm"] is None
        assert any("gone.json" in problem for problem in documents["receipt"]["integrity_problems"])
        assert any("unreadable" in problem for problem in documents["receipt"]["integrity_problems"])
        assert set(call(api, "/v0/jobs/unstarted/documents")[1].values()) == {None}  # never written
        jobs = {j["id"]: j for j in check("GET", "/v0/jobs", 200, call(api, "/v0/jobs"))["jobs"]}
        assert "lost" not in jobs["recorded"]
        assert [jobs["lost"][key] for key in ("status", "exit_code", "lost")] == ["finished", None, True]
        assert call(api, "/v0/jobs/lost/explain")[1]["exit_code"] == 2
        flow = call(api, "/v0/jobs", {"kind": "workflow", "source_text": "report: elsewhere\n"})[1]
        server_chosen = str(root / flow["id"] / "report")  # not the workflow's own `report:`
        assert flow["command"][-2:] == ["--report", flow["report"]] == ["--report", server_chosen]
        csv = call(api, "/v0/jobs", {"kind": "train", "source_text": "prompt,completion\na,b\nc,d\n",
                                     "source_name": "examples.csv"})[1]
        assert str(root / csv["id"] / "source.csv") in csv["command"]  # read as CSV, not as JSON lines
        model, stub = tmp_path / "model", tmp_path / "convert.py"  # a stand-in llama.cpp converter
        model.mkdir()
        (model / "config.json").write_text("{}")
        stub.write_text("import struct, sys\nout = sys.argv[sys.argv.index('--outfile') + 1]\n"
                        "open(out, 'wb').write(b'GGUF' + struct.pack('<IQQ', 3, 1, 0))\n")
        # f16: the converter's own output; q4_k_m, the default, needs a real llama-quantize.
        request = {"kind": "export", "artifact": str(model), "converter": str(stub),
                   "quant": "f16", "out": None}
        exported = finished(api, call(api, "/v0/jobs", request)[1]["id"])
        assert (Path(exported["report"]) / "model.gguf").read_bytes()[:4] == b"GGUF"
        with HTTPServer(("127.0.0.1", 0), _Ollama) as ollama:
            threading.Thread(target=ollama.serve_forever, daemon=True).start()
            spec = (f"backend: ollama\nmodel: stub\nendpoint: http://127.0.0.1:{ollama.server_address[1]}"
                    "\nprompts: [a, b]\nmax_new_tokens: 8\n")
            request = {"kind": "generate", "source_text": spec, "out": None}
            generated = finished(api, call(api, "/v0/jobs", request)[1]["id"])
            ollama.shutdown()
        rows = (Path(generated["report"]) / "generated.jsonl").read_text().splitlines()
        assert [json.loads(row)["provenance"]["prompt_index"] for row in rows] == [0, 1]


@pytest.mark.trl
def test_jobs_report_their_own_runs_a_train_job_trains_and_a_chat_turn_answers(
    tmp_path, monkeypatch
):
    """Consumer: the web app. Failures: a job that ran but whose exit code,
    documents, events or explanation the API misreports, or whose receipt names
    another recipe file; a second job run beside the first past ``--max-jobs``;
    a second job on the same ``out`` refused, or served the first run's
    documents; the web app's "press train" with pasted rows and a mode not run
    as ``actuator train`` asked; a chat turn on a run's export
    not answered with the CLI's own reply; and a job route, the job list or
    a chat answer departing from ``docs/api/job-api-v0.yaml``, the contract the web
    app and any other client are written against."""
    from .test_contract import check  # here, since test_contract imports this module

    monkeypatch.chdir(ROOT)  # the recipe's dataset path is relative to the working directory
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with serving(tmp_path / "jobs") as api:
        out = tmp_path / "report"
        recipe = str(ROOT / "recipes" / "examples" / "guard-sft.yaml")
        request = {"kind": "recipe", "source_path": recipe, "out": str(out)}
        first = check("POST", "/v0/jobs", 201, call(api, "/v0/jobs", request))
        second = check("POST", "/v0/jobs", 201, call(api, "/v0/jobs", request))

        first = finished(api, first["id"])
        job = f"/v0/jobs/{first['id']}"
        assert first["exit_code"] == 0
        check("GET", "/v0/jobs/{id}", 200, call(api, job))
        check("POST", "/v0/jobs/{id}/cancel", 200, call(api, f"{job}/cancel", {}))
        known = call(api, "/v0/version")[1]["documents"]
        documents = check("GET", "/v0/jobs/{id}/documents", 200, call(api, f"{job}/documents"))
        receipt = documents["receipt"]
        assert "ship_gate" in receipt and receipt["schema"] in known
        assert receipt["provenance"]["recipe_sha256"] == digest_file(recipe)
        events = check("GET", "/v0/jobs/{id}/events", 200, call(api, f"{job}/events?after=0"))
        assert events["events"]
        assert call(api, f"{job}/events?after={events['next']}")[1]["events"] == []
        explained = check("GET", "/v0/jobs/{id}/explain", 200, call(api, f"{job}/explain"))
        assert explained["exit_code"] == 0 and explained["lines"]
        assert explained["document"]["schema"] in known
        assert check("GET", "/v0/jobs/{id}/log", 200, call(api, f"{job}/log"))["lines"]

        second = finished(api, second["id"])
        assert second["exit_code"] == 0
        assert second["started_at"] >= first["finished_at"]  # --max-jobs 1: it waited its turn
        assert [j["report"] for j in (first, second)] == [str(out / j["id"]) for j in (first, second)]
        own = call(api, f"/v0/jobs/{second['id']}/documents")[1]["receipt"]
        recorded = [Path(r["contract"]["audit_path"]).parent for r in (receipt, own)]
        assert recorded == [Path(first["report"]), Path(second["report"])]  # each run's own receipt
        listed = check("GET", "/v0/jobs", 200, call(api, "/v0/jobs"))["jobs"]
        assert [j["id"] for j in listed] == [second["id"], first["id"]]

        rows = (ROOT / "examples" / "data" / "tiny-sft.jsonl").read_text()
        request = {"kind": "train", "source_text": rows, "model": MODEL, "mode": "fast", "out": None}
        trained = finished(api, call(api, "/v0/jobs", request)[1]["id"])
        assert call(api, f"/v0/jobs/{trained['id']}/documents")[1]["receipt"]["run"]["budget_steps"] == 20
        assert trained["exit_code"] == 0
        turn = {"artifact": receipt["export"]["path"], "messages": [{"role": "user", "content": "Hi"}]}
        check("POST", "/v0/chat", 200, call(api, "/v0/chat", turn))


@pytest.mark.trl
def test_a_named_recipe_and_its_overrides_compose_one_recipe_through_either_door(
    tmp_path, monkeypatch
):
    """Consumer: every user of either door, the web form's train job and
    ``actuator train``. Failure: the two doors composing different recipes from one named
    recipe and the same typed keys (a key dropped, sent as the wrong flag or read back as
    another value on the way through the Job API), so a run started from the page is not the
    run its command line describes, or a receipt that does not record the composition."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    rows = str(ROOT / "examples" / "data" / "tiny-sft.jsonl")
    overrides = {"budget.steps": 2, "training.learning_rate": 1e-4,
                 "training.gradient_checkpointing": False}
    with serving(tmp_path / "jobs") as api:
        request = {"kind": "train", "source_path": rows, "model": MODEL, "recipe": "fast",
                   "overrides": overrides, "out": str(tmp_path / "out")}
        web = finished(api, call(api, "/v0/jobs", request)[1]["id"])
    assert web["exit_code"] == 0
    report = Path(web["report"])
    moved = report.rename(tmp_path / "web")  # the CLI writes the same report directory
    cli = ["train", "--model", MODEL, "--data", rows, "--recipe", "fast", "--steps", "2",
           "--learning-rate", "1e-4", "--no-gradient-checkpointing", "--out", str(report)]
    subprocess.run([sys.executable, "-m", "actuator.cli", *cli], check=True)  # one process a run
    assert (moved / "recipe.yaml").read_bytes() == (report / "recipe.yaml").read_bytes()
    composed = {"names": ["fast"], "overrides": overrides, "chosen": {}}  # SFT rows: no key chosen
    assert read_receipt(report)["run"]["named_recipes"] == composed

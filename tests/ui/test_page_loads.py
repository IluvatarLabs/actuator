"""The web app over the real Job API, used by the non-technical user.

Failures observed: the guided flow posting a ``train`` job with another
model, other examples (a chosen file's text not byte for byte or without the name that says
its format, a file that is not UTF-8 sent decoded lossily, a finished generation's rows not
as its file, or a generation that did not finish offered at all), or another length than the
user chose; an evaluation screen that shows nothing about the model (the gate's
verdict, the plain-language sentences and the explanation the ``explain`` route carries); a
good verdict on a record whose integrity check fails; a blank screen on a document the app
does not know. The server is ``actuator serve``'s own
``JobAPIServer`` over a root holding finished jobs the way a restarted server finds them
(``<root>/<id>/job.json``).
"""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

import pytest

from actuator.server.api import JobAPIServer
from actuator.server.jobs import JobStore

sync_api = pytest.importorskip("playwright.sync_api")

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "docs" / "samples" / "guard-sft"
TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5@4b10ebee6e13a2669155516652960f50984399fd"
UNSUPPORTED = "This report type is not supported by this version of the app"


def _finished(root: Path, job_id: str, kind: str, report: Path, exit_code: int = 0) -> None:
    (root / job_id).mkdir(parents=True)
    summary = {"id": job_id, "kind": kind, "status": "finished", "exit_code": exit_code,
               "cancelled": False, "report": str(report), "source": str(report / "recipe.yaml"),
               "command": [], "created_at": "2026-10-10T00:00:00Z",
               "started_at": "2026-10-10T00:00:01Z", "finished_at": "2026-10-10T00:00:02Z"}
    (root / job_id / "job.json").write_text(json.dumps(summary))


@pytest.mark.skipif(
    not SAMPLE.is_dir(), reason="the sample run this test serves to the page is not part of this tree"
)
def test_the_guided_flow_posts_the_users_choices_and_the_evaluation_screen_shows_the_receipt(
    tmp_path, monkeypatch
):
    # The model list asks for each model's memory estimate; offline, it reads the Hugging
    # Face cache only, so this test never touches the network.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    examples = REPO / "examples" / "data" / "tiny-sft.jsonl"
    latin1 = tmp_path / "latin1.jsonl"
    latin1.write_bytes('{"text": "a café sits by the door."}\n'.encode("latin-1"))  # not UTF-8
    clean = shutil.copytree(SAMPLE, tmp_path / "clean")
    tampered = shutil.copytree(SAMPLE, tmp_path / "tampered")
    with (tampered / "final-completions.json").open("ab") as evidence:
        evidence.write(b"\n")  # one byte after the run: the digest the receipt records for it no longer matches
    unknown = tmp_path / "unknown"
    unknown.mkdir()  # the workflow reader serves any schema; the receipt reader refuses one
    (unknown / "qualification.json").write_text(json.dumps({"schema": "actuator.unknown/v9"}))
    root = tmp_path / "jobs"
    jobs = {"clean": clean, "tampered": tampered, "unknown": unknown, "made": root / "made"}
    for job_id, report in jobs.items():
        _finished(root, job_id, {"unknown": "workflow", "made": "generate"}.get(job_id, "recipe"), report)
    (root / "made" / "generated.jsonl").write_text('{"text": "a"}\n')  # finished: the .partial was renamed
    _finished(root, "partial", "generate", root / "partial", exit_code=2)  # stopped midway: not a dataset
    gate = json.loads((clean / "receipt.json").read_text())["ship_gate"]["status"]

    with sync_api.sync_playwright() as playwright:
        if not Path(playwright.chromium.executable_path).exists():
            pytest.skip("playwright's chromium is not installed: python -m playwright install chromium")
        browser = playwright.chromium.launch()
        store = JobStore(root)
        server = JobAPIServer(("127.0.0.1", 0), store)
        server.daemon_threads = False  # server_close() joins the handler threads before the interpreter exits
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            page = browser.new_page()
            # The token's first visit sets the login cookie that the page's own requests and
            # page.request carry from then on; New Model is the guided flow.
            page.goto(f"{base}/?token={server.token}")
            page.goto(f"{base}/#/new")
            # A file, documents, a Hub dataset, a model writing them, a paste; and, used before,
            # the finished generation (not the stopped one).
            sync_api.expect(page.locator("input[name=from]")).to_have_count(6)
            page.check("input[name=from][value=file]")
            page.set_input_files("#rows-file", str(latin1))
            # Stopped: a file the page cannot send byte for byte is never read or sent.
            sync_api.expect(page.locator(".problem", has_text="not UTF-8")).to_be_visible()
            sync_api.expect(page.locator("button[type=submit]")).to_be_disabled()
            page.set_input_files("#rows-file", str(examples))
            page.click("button[type=submit]")  # Next, once the data preview has read them
            # The fixture is no list entry: "Another model", under this step's Customize.
            page.click("details.customize summary >> visible=true")
            page.fill("#other-model", TINY)
            page.click("button[type=submit]")
            with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/v0/jobs")) as post:
                page.click("button[type=submit]")  # Start Training, at the preselected length
            assert post.value.request.post_data_json == {"kind": "train", "source_text": examples.read_text(), "source_name": examples.name,
                                                         "model": TINY, "goal": "auto", "mode": "balanced", "out": None}
            assert post.value.status == 201
            page.request.post(f"{base}/v0/jobs/{post.value.json()['id']}/cancel")  # the fast tier loads no model
            page.goto(f"{base}/#/new")
            page.check(f"input[name=from][value='path:{jobs['made'] / 'generated.jsonl'}']")
            page.click("button[type=submit]")
            page.check("input[name=model]:not([value=other]) >> nth=0")
            page.click("button[type=submit]")
            with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/v0/jobs")) as post:
                page.click("button[type=submit]")  # its one row leaves a split empty: train refuses before any model loads
            assert (post.value.request.post_data_json["source_path"], post.value.status) == (str(jobs["made"] / "generated.jsonl"), 201)

            page.click("a[data-nav=runs]")  # every run, from the sidebar
            for job_id in jobs:
                sync_api.expect(page.locator(f"a[href='#/runs/{job_id}']")).to_be_visible()
            page.click("a[href='#/runs/clean']")  # a finished run opens on its result
            report = page.locator("#report")
            sync_api.expect(report.locator(".verdict-word")).to_have_text(gate)
            explained = page.request.get(f"{base}/v0/jobs/clean/explain").json()
            sync_api.expect(page.locator(".plain p")).to_have_text(explained["document"]["plain"])
            page.goto(f"{base}/#/runs/clean/details")
            sync_api.expect(page.locator("pre.explain")).to_have_text("\n".join(explained["lines"]))

            page.goto(f"{base}/#/runs/tampered")
            sync_api.expect(report.locator(".verdict-word")).to_have_text("record does not verify")
            sync_api.expect(report.locator(".tone-good")).to_have_count(0)

            page.goto(f"{base}/#/runs/unknown")
            sync_api.expect(report).to_contain_text(UNSUPPORTED)
            sync_api.expect(report).to_contain_text("actuator.unknown/v9")
            sync_api.expect(report.locator(".verdict")).to_have_count(0)  # nothing summarised
        finally:
            browser.close()
            server.shutdown()
            store.close()
            server.server_close()

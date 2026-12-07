# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""The screens against seeded real records.

Runs are seeded with the product's own record writers (`actuator.eval.heldout.block`,
`actuator.audit.receipt.write_receipt`) and served by the real `JobAPIServer`; each screen is
then checked against what its record says: an improved run, a regressed run, a model whose
answers never end, a tampered record, a failed run and a refused run.
"""

from __future__ import annotations

import json
import math
import platform
import shutil
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "docs" / "samples" / "guard-sft"
PROMPTS = [
    "How do I reset my password?",
    "My order arrived damaged, what now?",
    "Can I change the shipping address after ordering?",
    "Do you ship to Canada?",
    "How long do refunds take?",
]


def _job(root: Path, job_id: str, report: Path, project: str, *, created: str, exit_code=0,
         status="finished", request=None, kind="train") -> None:
    (root / job_id).mkdir(parents=True, exist_ok=True)
    summary = {
        "id": job_id, "kind": kind, "project": project, "status": status,
        "exit_code": exit_code, "cancelled": False, "report": str(report),
        "source": str(report / "source.jsonl"), "command": ["actuator", kind],
        "request": request or {"model": "Qwen/Qwen3-4B", "source_name": "support.jsonl"},
        "created_at": created, "started_at": created,
        "finished_at": None if status != "finished" else created,
    }
    (root / job_id / "job.json").write_text(json.dumps(summary), encoding="utf-8")
    (root / job_id / "stdout.log").write_text("loading the model\nstep 1\n", encoding="utf-8")


def _receipt(dst: Path, *, better: int, worse: int, ties: int, verdict: str, endless=False) -> dict:
    from actuator.audit.receipt import read_receipt, write_receipt
    from actuator.eval.heldout import HeldoutScore, block, examples

    shutil.copytree(SAMPLE, dst)
    doc = read_receipt(dst)
    n = better + worse + ties
    original = [2.0 + (i % 7) * 0.1 for i in range(n)]
    trained = [
        v - 0.4 if i < better else v + 0.3 if i < better + worse else v
        for i, v in enumerate(original)
    ]
    answers_o = tuple(f"The original's answer to: {p}" for p in PROMPTS)
    answers_t = tuple(("Sure! " * 40) if endless else f"Your model's answer to: {p}" for p in PROMPTS)
    o = HeldoutScore(metric="nll", values=tuple(original), answers=answers_o)
    t = HeldoutScore(metric="nll", values=tuple(trained), answers=answers_t)
    rows = [{"prompt": p, "completion": "The expected answer."} for p in PROMPTS]
    held = block(o, t, verdict=verdict, shown=examples(rows, o, t))
    doc["heldout"] = held
    write_receipt(dst, doc)
    with (dst / "metrics.jsonl").open("w", encoding="utf-8") as fh:
        for step in range(1, 41):
            row = {"step": step, "max_steps": 40, "loss": 2.2 * math.exp(-step / 15) + 0.4,
                   "learning_rate": 2e-4 * (1 - step / 40), "grad_norm": 1 + 0.3 * math.sin(step)}
            if step % 10 == 0:
                row["eval_loss"] = 2.0 * math.exp(-step / 20) + 0.6
            fh.write(json.dumps(row) + "\n")
    return held


def seed(root: Path, reports: Path) -> dict[str, dict]:
    """Seed `root` (the server's jobs folder) with one run of each shape; return their blocks."""
    for folder in (root, reports):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
    blocks = {}
    blocks["improved"] = _receipt(reports / "improved", better=31, worse=6, ties=3, verdict="held")
    _job(root, "11111111-1111-4111-8111-111111111111", reports / "improved", "Support Replies",
         created="2026-12-03T18:00:00+00:00")
    blocks["regressed"] = _receipt(reports / "regressed", better=5, worse=28, ties=7, verdict="regressed")
    _job(root, "22222222-2222-4222-8222-222222222222", reports / "regressed", "Support Replies",
         created="2026-12-03T19:00:00+00:00")
    blocks["endless"] = _receipt(reports / "endless", better=30, worse=4, ties=6,
                                 verdict="generation_warning", endless=True)
    _job(root, "33333333-3333-4333-8333-333333333333", reports / "endless", "Clinical Notes",
         created="2026-12-03T17:00:00+00:00")
    blocks["tampered"] = _receipt(reports / "tampered", better=31, worse=6, ties=3, verdict="held")
    with (reports / "tampered" / "final-completions.json").open("ab") as fh:
        fh.write(b"\n")
    _job(root, "44444444-4444-4444-8444-444444444444", reports / "tampered", "Tampered Record",
         created="2026-12-03T16:00:00+00:00")
    (reports / "failed").mkdir()
    _job(root, "55555555-5555-4555-8555-555555555555", reports / "failed", "Failed Run",
         created="2026-12-03T15:00:00+00:00", exit_code=1)
    (reports / "refused").mkdir()
    refused_id = "66666666-6666-4666-8666-666666666666"
    _job(root, refused_id, reports / "refused", "Refused Run", created="2026-12-03T14:00:00+00:00",
         exit_code=2)
    (root / refused_id / "refusal.json").write_text(json.dumps({
        "schema": "actuator.refusal/v1", "code": "out_of_memory",
        "message": "Training this model needs about 31 GB and this computer has 24 GB.",
        "remedies": [{"recipe": "low-memory"}, {"choose": "model"}],
    }), encoding="utf-8")
    return blocks


def test_screens_show_each_record_truthfully(tmp_path, monkeypatch):
    import pytest

    sync_api = pytest.importorskip("playwright.sync_api")
    from actuator.server.api import JobAPIServer
    from actuator.server.jobs import JobStore

    if not SAMPLE.is_dir():
        pytest.skip("the sample run the seeded records copy is not in this tree")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    root = tmp_path / "jobs"
    blocks = seed(root, tmp_path / "reports")
    expect = sync_api.expect

    with sync_api.sync_playwright() as playwright:
        if not Path(playwright.chromium.executable_path).exists():
            pytest.skip("playwright chromium is not installed: python -m playwright install chromium")
        browser = playwright.chromium.launch()
        store = JobStore(root)
        server = JobAPIServer(("127.0.0.1", 0), store)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        errors: list[str] = []
        try:
            page = browser.new_context(viewport={"width": 1320, "height": 840}).new_page()
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.goto(f"{base}/?token={server.token}", wait_until="domcontentloaded")
            sidebar = page.locator(".sidebar")

            def open_run(project: str, run: str) -> None:
                sidebar.locator(".sb-project", has_text=project).first.click()
                sidebar.locator(".sb-run", has_text=run).first.click()

            # The improved run: the record's own counts, in the sidebar, the overview and the verdict.
            improved = blocks["improved"]
            n, better, same, worse = improved["n"], improved["better"], improved["ties"], improved["worse"]
            open_run("Support Replies", "Run 1")
            verdict = page.locator(".verdict")
            expect(verdict.locator(".verdict-headline")).to_have_text("Better at your examples")
            expect(verdict.locator(".tally")).to_contain_text(f"{better} better")
            expect(verdict.locator(".tally")).to_contain_text(f"{same} same")
            expect(verdict.locator(".tally")).to_contain_text(f"{worse} worse")
            expect(verdict.locator(".tick.is-better")).to_have_count(better)
            expect(verdict.locator(".tick.is-worse")).to_have_count(worse)
            expect(sidebar.locator(".sb-run", has_text="Run 1")).to_contain_text(f"{better}/{n}")
            # Run 1 has no earlier run to compare against, and regressed Run 2 shows "Worse" (not 5/40).
            expect(page.locator(".view-foot button", has_text="Compare with")).to_have_count(0)
            expect(sidebar.locator(".sb-run", has_text="Run 2")).to_contain_text("Worse")
            expect(sidebar.locator(".sb-run", has_text="Run 2")).not_to_contain_text(
                f"{blocks['regressed']['better']}/{blocks['regressed']['n']}"
            )
            # Run 2 does offer comparing with earlier Run 1.
            sidebar.locator(".sb-run", has_text="Run 2").first.click()
            expect(page.locator(".view-foot button", has_text="Compare with Run 1")).to_be_visible()

            # The project's table reads the same counts for both runs.
            sidebar.locator(".sb-project", has_text="Support Replies").first.click()
            table = page.locator(".runs-table")
            expect(table.locator("tr", has_text="Run 1")).to_contain_text(str(better))
            regressed = blocks["regressed"]
            expect(table.locator("tr", has_text="Run 2")).to_contain_text("Worse")
            expect(table.locator("tr", has_text="Run 2")).to_contain_text(str(regressed["worse"]))

            # A model whose answers repeat is never shown as fine: the headline says which check
            # failed on how many answers (from the record), its counts are not called better, no
            # answer with a problem is tagged by its score, and the list shows no bare count.
            endless = blocks["endless"]
            sanity = endless["generation_sanity"]
            open_run("Clinical Notes", "Run 1")
            expect(page.locator(".verdict-headline")).to_have_text(
                f"{sanity['loop_count_trained']} of its {sanity['n_examples']} test answers "
                "repeated themselves over and over"
            )
            expect(page.locator(".verdict .tone-good")).to_have_count(0)
            expect(page.locator(".verdict .tally")).not_to_contain_text("better")
            expect(page.locator(".example .badge", has_text="Repeats itself")).to_have_count(sanity["loop_count_trained"])
            expect(page.locator(".example .badge", has_text="Better")).to_have_count(0)
            expect(sidebar.locator(".sb-run", has_text="Run 1")).not_to_contain_text(f"{endless['better']}/{endless['n']}")

            # A tampered record: "Record does not verify" everywhere, and no figure from it.
            open_run("Tampered Record", "Run 1")
            expect(page.locator(".verdict-headline")).to_have_text("Record does not verify")
            expect(page.locator(".verdict .tally")).to_have_count(0)
            expect(page.locator(".verdict .tick")).to_have_count(0)
            expect(page.locator(".canvas").get_by_text(f"{improved['better']} better")).to_have_count(0)
            expect(sidebar.locator(".sb-project", has_text="Tampered Record")).to_contain_text("Does not verify")
            expect(page.locator(".tone-good")).to_have_count(0)

            # A failed run: no full bar, no "Ready", no way to chat or export, and console lines
            # stay tucked inside a collapsed details disclosure rather than dumped open.
            open_run("Failed Run", "Run 1")
            expect(page.locator(".verdict-headline")).to_have_text("Failed")
            details = page.locator(".verdict details", has_text="Last lines printed")
            expect(details).to_have_count(1)
            expect(details).not_to_have_attribute("open", "")
            for stage in ("Chat", "Export"):
                expect(page.locator(".stage-tab", has_text=stage)).to_be_disabled()
            page.locator(".stage-tab", has_text="Training").click()
            expect(page.locator(".progress-fill.is-complete")).to_have_count(0)

            # A refused run: the core's sentence and its remedy.
            open_run("Refused Run", "Run 1")
            expect(page.locator(".verdict-headline")).to_have_text("Refused before it started")
            expect(page.locator(".refusal")).to_contain_text("needs about 31 GB")
            expect(page.locator(".refusal button", has_text="Use Low Memory")).to_be_visible()

            # Setup Advanced filters Training engine choices by platform (no unsloth on macOS,
            # no mlx on Linux).
            sidebar.locator("button", has_text="New Training Run").first.click()
            page.locator("button[role='tab'], button[role='radio']", has_text="Advanced").first.click()
            engine_select = page.locator("select[aria-label='Training engine']")
            expect(engine_select).to_be_visible()
            option_values = engine_select.locator("option").evaluate_all(
                "els => els.map(e => e.value)"
            )
            if sys.platform == "darwin":
                assert "unsloth" not in option_values, option_values
                if platform.machine().lower() in ("arm64", "aarch64"):
                    assert "mlx" in option_values, option_values
                else:
                    assert "mlx" not in option_values, option_values
            elif sys.platform.startswith("linux"):
                assert "mlx" not in option_values, option_values

            # Settings explains server-configured paths in plain English (never raw "Set by --root").
            sidebar.locator("button", has_text="Settings").first.click()
            expect(page.locator(".canvas")).not_to_contain_text("Set by --root")

            assert errors == [], errors
        finally:
            browser.close()
            server.shutdown()
            store.close()
            server.server_close()


def test_the_package_holds_exactly_one_built_page():
    """The page shipped is the one index.html loads: one script and one stylesheet, both named
    in it, and no second script or stylesheet beside them."""
    static = REPO / "actuator" / "ui" / "static"
    scripts = sorted(path.name for path in (static / "assets").glob("index-*.js"))
    styles = sorted(path.name for path in (static / "assets").glob("index-*.css"))
    assert len(scripts) == 1 and len(styles) == 1, (scripts, styles)
    page = (static / "index.html").read_text(encoding="utf-8")
    assert scripts[0] in page and styles[0] in page


if __name__ == "__main__":
    # Seed a folder for looking at the screens by hand: python tests/ui/test_screens.py ROOT REPORTS
    print(json.dumps({k: {f: v[f] for f in ("n", "better", "worse", "ties")}
                      for k, v in seed(Path(sys.argv[1]), Path(sys.argv[2])).items()}))

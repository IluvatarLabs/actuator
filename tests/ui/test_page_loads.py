"""End-to-end verification of the v2 Studio UI and backend payload contracts.

Covers:
1. Real FastAPI JobAPIServer payload-validation integration tests (no browser required):
   - QLoRA (`quantization: "nf4"` passes, invalid `"4bit"` is refused).
   - Inspector overrides (`lora.r`, `lora.alpha`, `training.per_device_train_batch_size`,
     rolling checkpoints disabled via `training.save_steps: 0` + `save_total_limit: null`).
   - Closed-loop controls (`preserve_kl`, `adaptive_kl`, `early_stop`, `control`).
   - Distill (`goal: "distill"`, `teacher`) and RL (`source_hub: "env:math-verify"`).
   - Compiled recipe YAML passes `/v0/validate`.
   - Documents-to-examples YAML passes `load_generate_spec` + `job_request("generate", ...)`.
   - Export omits `--export-anyway` by default and includes it only on explicit override.
   - Built static bundle exists and contains zero removed mockup or broken-IPC tokens.
2. End-to-end Playwright Chromium verification over the real JobAPIServer:
   - Setup guided flow (Try Sample loads >=36 rows, sticky Run Preview shows real compiled
     steps, QLoRA + LoRA rank + Closed-Loop controls pass `/v0/train/preview` and post a
     schema-valid `POST /v0/jobs` payload, Distill & RL inputs appear dynamically).
   - Real held-out counts (`better`/`ties`/`worse`) render accurately across Verdict, Project
     Overview, and Compare Runs (never `0 better · N same · 0 worse`), with signed mean delta
     units and directional p-value (never `1.0000` under `"Improved"`).
   - `generation_warning` renders amber warning banner and real EOS/loop stats across Sidebar,
     Verdict, and Export (never "Run completed", "Checked", or "Ready to ship").
   - Failed/crashed runs render `Failed` badge, `0%` progress (never `100%`), no Resume button
     without checkpoints, and disabled Export (never "Ready to ship").
   - Tampered/unverified receipts show ZERO green badges across Sidebar, Overview, Verdict,
     and Export, suppress untrusted delta/p-value numbers, and gate export behind override.
   - Unknown report schemas display an explicit unsupported-report warning with no verdict.
   - Chat renders formatted Markdown safely (XSS-safe), persists across tab switches, and
     supports New Chat.
   - Command Palette clamps arrow navigation, and all Library views load with zero page or
     console errors.
"""

from __future__ import annotations

import json
import shutil
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from actuator.audit.receipt import RECEIPT_SCHEMA, write_receipt
from actuator.recipes.data import load_generate_spec
from actuator.server.api import JobAPIServer
from actuator.server.jobs import JobStore, job_request

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "docs" / "samples" / "guard-sft"
STATIC_DIR = REPO / "actuator" / "ui" / "static"
UNSUPPORTED = "This report type is not supported by this version of the app"


def _http_json(
    url: str,
    token: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": f"Bearer {token}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", "replace")
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = {"error": raw}
        return err.code, parsed


def _finished(
    root: Path,
    job_id: str,
    kind: str,
    report: Path,
    *,
    project: str,
    exit_code: int = 0,
    cancelled: bool = False,
    request: dict[str, Any] | None = None,
) -> None:
    (root / job_id).mkdir(parents=True, exist_ok=True)
    summary = {
        "id": job_id,
        "kind": kind,
        "project": project,
        "status": "finished",
        "exit_code": exit_code,
        "cancelled": cancelled,
        "report": str(report),
        "source": str(report / "recipe.yaml"),
        "command": ["actuator", "train"],
        "request": request or {"model": "Qwen/Qwen3-4B", "mode": "balanced"},
        "created_at": "2026-12-03T18:00:00Z",
        "started_at": "2026-12-03T18:00:01Z",
        "finished_at": "2026-12-03T18:00:05Z",
    }
    (root / job_id / "job.json").write_text(json.dumps(summary), encoding="utf-8")


def _sample_sft_rows(count: int = 36) -> str:
    return "\n".join(
        json.dumps(
            {
                "prompt": f"Support question number {i}: how do I configure feature {i}?",
                "completion": f"Open Settings, select module {i}, and save your configuration.",
            }
        )
        for i in range(1, count + 1)
    ) + "\n"


def _write_sft_receipt(
    run_dir: Path,
    *,
    better: int,
    ties: int,
    worse: int,
    verdict: str = "improved",
    mean_raw_delta: float = -0.342,
    p_value: float = 0.9999,
    wilcoxon: dict[str, float] | None = None,
    generation_sanity: dict[str, Any] | None = None,
    ship_gate: dict[str, Any] | None = None,
    model: str = "Qwen/Qwen3-4B",
) -> None:
    n = better + ties + worse
    heldout: dict[str, Any] = {
        "metric": "nll",
        "n": n,
        "better": better,
        "ties": ties,
        "worse": worse,
        "delta": (better - worse) / max(1, n),
        "mean_delta": -mean_raw_delta,
        "mean_raw_delta": mean_raw_delta,
        "p_value": p_value,
        "verdict": verdict,
    }
    if wilcoxon is not None:
        heldout["wilcoxon"] = wilcoxon
    if generation_sanity is not None:
        heldout["generation_sanity"] = generation_sanity
    doc: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "model": model,
        "task": "sft",
        "heldout": heldout,
        "ship_gate": ship_gate or {"status": "advisory", "blocks_export": False},
        "control": None,
        "setpoints": [],
        "evidence": [],
    }
    write_receipt(run_dir, doc)


# ---------------------------------------------------------------------------
# 1. Real Backend Payload & Static Bundle Integration Tests
# ---------------------------------------------------------------------------


def test_studio_payloads_pass_real_backend_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    root = tmp_path / "jobs"
    store = JobStore(root)
    server = JobAPIServer(("127.0.0.1", 0), store)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    rows = _sample_sft_rows(36)
    sample_file = tmp_path / "sample.jsonl"
    sample_file.write_text(rows, encoding="utf-8")

    try:
        # A. Inspector overrides + rolling checkpoints off + closed-loop controls pass preview
        train_payload = {
            "kind": "train",
            "model": "Qwen/Qwen3-4B",
            "mode": "balanced",
            "source_path": str(sample_file),
            "overrides": {
                "lora.r": 32,
                "lora.alpha": 64,
                "training.per_device_train_batch_size": 4,
                "training.learning_rate": 0.0001,
                "training.save_steps": 0,
                "training.save_total_limit": None,
            },
            "preserve_kl": 0.1,
            "adaptive_kl": 0.15,
            "early_stop": True,
            "control": {
                "preserve_kl": 0.1,
                "adaptive_kl": 0.15,
                "early_stop": True,
                "safety": False,
            },
        }
        status, preview = _http_json(
            f"{base}/v0/train/preview", server.token, method="POST", body=train_payload
        )
        assert status == 200, preview
        assert preview.get("refused") is None, preview
        assert isinstance(preview.get("recipe"), str) and "lora:" in preview["recipe"]
        import yaml

        parsed_preview = yaml.safe_load(preview["recipe"])
        assert parsed_preview["training"]["select_best"] is True
        assert parsed_preview["training"]["early_stopping_patience"] == 3

        # Compiled recipe YAML (without select_best, which requires a split dataset) passes /v0/validate
        parsed_nosplit = dict(parsed_preview)
        parsed_nosplit["training"] = {
            k: v
            for k, v in parsed_preview["training"].items()
            if k not in ("select_best", "early_stopping_patience")
        }
        val_status, val_res = _http_json(
            f"{base}/v0/validate",
            server.token,
            method="POST",
            body={"source_text": yaml.safe_dump(parsed_nosplit, sort_keys=False)},
        )
        assert val_status == 200, val_res
        assert val_res.get("ok") is True and val_res.get("errors") == [], val_res

        # QLoRA schema validation: canonical "nf4" (CUDA) & "affine4" (MLX) pass; "4bit" fails
        nf4_yaml = (
            "model: Qwen/Qwen3-4B\n"
            "quantization: nf4\n"
            "transform:\n"
            "  kind: sft\n"
            f"  dataset: {sample_file}\n"
            "budget:\n  steps: 20\n"
            "lora:\n  r: 16\n  alpha: 32\n"
            "training:\n  engine: actuator\n"
        )
        nf4_status, nf4_val = _http_json(
            f"{base}/v0/validate", server.token, method="POST", body={"source_text": nf4_yaml}
        )
        assert nf4_status == 200 and nf4_val.get("ok") is True, nf4_val

        affine4_yaml = (
            "model: Qwen/Qwen3-4B\n"
            "quantization: affine4\n"
            "transform:\n"
            "  kind: sft\n"
            f"  dataset: {sample_file}\n"
            "budget:\n  steps: 20\n"
            "lora:\n  r: 16\n  alpha: 32\n"
            "training:\n  engine: mlx\n"
        )
        aff_status, aff_val = _http_json(
            f"{base}/v0/validate", server.token, method="POST", body={"source_text": affine4_yaml}
        )
        assert aff_status == 200 and aff_val.get("ok") is True, aff_val

        # Regression guard: invalid "4bit" quantization IS refused by backend
        bad_status, bad_preview = _http_json(
            f"{base}/v0/train/preview",
            server.token,
            method="POST",
            body={
                "kind": "train",
                "model": "Qwen/Qwen3-4B",
                "mode": "balanced",
                "source_text": rows,
                "overrides": {"quantization": "4bit"},
            },
        )
        assert bad_status == 400 or bad_preview.get("refused") is not None, bad_preview

        # B. Distill with teacher model passes preview
        distill_status, distill_preview = _http_json(
            f"{base}/v0/train/preview",
            server.token,
            method="POST",
            body={
                "kind": "train",
                "model": "Qwen/Qwen3-4B",
                "mode": "balanced",
                "goal": "distill",
                "teacher": "Qwen/Qwen3-4B",
                "source_text": rows,
            },
        )
        assert distill_status == 200, distill_preview
        assert distill_preview.get("refused") is None, distill_preview

        # C. RL (GRPO) via built-in managed environment passes preview
        rl_status, rl_preview = _http_json(
            f"{base}/v0/train/preview",
            server.token,
            method="POST",
            body={
                "kind": "train",
                "model": "Qwen/Qwen3-4B",
                "mode": "balanced",
                "source_hub": "env:math-verify",
            },
        )
        assert rl_status == 200, rl_preview
        assert rl_preview.get("refused") is None, rl_preview

        # D. Documents-to-examples YAML matches GenerateSpec and job_request("generate", ...)
        doc_file = tmp_path / "manual.md"
        doc_file.write_text("# Setup Guide\nReset the device by holding power for 5s.\n")
        gen_yaml = (
            'backend: ollama\n'
            'model: "qwen3:8b"\n'
            'endpoint: "http://127.0.0.1:11434"\n'
            'samples: 2\n'
            'max_new_tokens: 1024\n'
        )
        spec_path = tmp_path / "generate.yaml"
        spec_path.write_text(gen_yaml, encoding="utf-8")
        parsed_spec = load_generate_spec(spec_path)
        assert parsed_spec.backend == "ollama"
        assert parsed_spec.max_new_tokens == 1024
        assert parsed_spec.samples == 2

        import yaml

        src, text, flags = job_request(
            "generate",
            {"kind": "generate", "documents": str(doc_file), "source_text": gen_yaml},
            tmp_path / "gen-job",
        )
        assert src is not None
        parsed_gen = yaml.safe_load(text)
        for key, val in yaml.safe_load(gen_yaml).items():
            assert parsed_gen[key] == val
        assert "--documents" in flags and str(doc_file) in flags

        # E. Export does NOT include --export-anyway by default, only when explicitly set
        artifact_dir = tmp_path / "artifact"
        artifact_dir.mkdir()
        _, _, default_exp_flags = job_request(
            "export",
            {"kind": "export", "format": "gguf", "artifact": str(artifact_dir), "quant": "q4_k_m"},
            tmp_path / "exp-default",
        )
        assert "--export-anyway" not in default_exp_flags
        _, _, override_exp_flags = job_request(
            "export",
            {
                "kind": "export",
                "format": "gguf",
                "artifact": str(artifact_dir),
                "quant": "q4_k_m",
                "export_anyway": True,
            },
            tmp_path / "exp-override",
        )
        assert "--export-anyway" in override_exp_flags
    finally:
        server.shutdown()
        store.close()
        server.server_close()


def test_built_static_bundle_is_clean_and_fresh():
    index_html = STATIC_DIR / "index.html"
    assert index_html.is_file(), "Run `npm run build` in actuator/ui/web to build static assets"
    assets_dir = STATIC_DIR / "assets"
    js_files = sorted(assets_dir.glob("index-*.js"))
    css_files = sorted(assets_dir.glob("index-*.css"))
    assert len(js_files) == 1, f"Expected 1 hashed JS bundle, found: {js_files}"
    assert len(css_files) == 1, f"Expected 1 hashed CSS bundle, found: {css_files}"
    html = index_html.read_text(encoding="utf-8")
    assert js_files[0].name in html
    assert css_files[0].name in html

    bundle_text = js_files[0].read_text(encoding="utf-8")
    for forbidden in (
        "start_window_drag",
        "toggle_window_maximize",
        "MLX / Auto",
        "~200 steps",
        "~4m 20s",
        "Held-out loss",
    ):
        assert forbidden not in bundle_text, f"Stale mockup/IPC string found in bundle: {forbidden}"


# ---------------------------------------------------------------------------
# 2. End-to-End Playwright Browser Verification
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not SAMPLE.is_dir(),
    reason="the sample run this test serves to the page is not part of this tree",
)
def test_v2_studio_guided_flow_integrity_invariants_and_surfaces(tmp_path, monkeypatch):
    sync_api = pytest.importorskip("playwright.sync_api")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    # Fixture A: Clean certified guard run
    clean = shutil.copytree(SAMPLE, tmp_path / "clean")

    # Fixture B: Genuine improved SFT run (+ second run for Compare Runs)
    improved_dir = tmp_path / "improved-1"
    _write_sft_receipt(
        improved_dir,
        better=31,
        ties=5,
        worse=4,
        verdict="improved",
        mean_raw_delta=-0.342,
        p_value=0.9999,
        wilcoxon={"p_improvement": 0.00012, "p_regression": 0.9999, "p_two_sided": 0.00024},
        generation_sanity={
            "n_examples": 8,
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
        ship_gate={"status": "advisory", "blocks_export": False},
    )
    improved_dir_2 = tmp_path / "improved-2"
    _write_sft_receipt(
        improved_dir_2,
        better=22,
        ties=10,
        worse=8,
        verdict="improved",
        mean_raw_delta=-0.185,
        p_value=0.994,
        wilcoxon={"p_improvement": 0.006, "p_regression": 0.994, "p_two_sided": 0.012},
        ship_gate={"status": "advisory", "blocks_export": False},
    )

    # Fixture C: Looping / generation_warning run
    looping_dir = tmp_path / "looping"
    _write_sft_receipt(
        looping_dir,
        better=18,
        ties=4,
        worse=2,
        verdict="generation_warning",
        mean_raw_delta=-0.21,
        p_value=0.99,
        generation_sanity={
            "n_examples": 8,
            "eos_rate_base": 1.0,
            "eos_rate_trained": 0.25,
            "loop_count_base": 0,
            "loop_count_trained": 5,
            "empty_count_base": 0,
            "empty_count_trained": 1,
            "garbage_count_base": 0,
            "garbage_count_trained": 0,
            "passed": False,
            "warnings": [
                "Repetition loops on 5/8 trained generations (eos rate dropped from 100% to 25%)."
            ],
        },
        ship_gate={"status": "generation_warning", "blocks_export": True},
    )

    # Fixture D: Failed run with exit_code=1, no receipt, no checkpoint
    failed_dir = tmp_path / "failed"
    failed_dir.mkdir()
    (failed_dir / "metrics.jsonl").write_text("", encoding="utf-8")

    # Fixture E: Tampered guard run + Tampered SFT run (modified after signing)
    tampered_guard = shutil.copytree(SAMPLE, tmp_path / "tampered-guard")
    with (tampered_guard / "final-completions.json").open("ab") as evidence:
        evidence.write(b"\n")

    tampered_sft = tmp_path / "tampered-sft"
    _write_sft_receipt(
        tampered_sft,
        better=35,
        ties=3,
        worse=2,
        verdict="improved",
        mean_raw_delta=-0.456,
        p_value=0.9999,
        wilcoxon={"p_improvement": 0.0001, "p_regression": 0.9999, "p_two_sided": 0.0002},
    )
    # Tamper receipt bytes after digest was written
    with (tampered_sft / "receipt.json").open("ab") as rf:
        rf.write(b" ")

    # Fixture F: Unknown schema
    unknown = tmp_path / "unknown"
    unknown.mkdir()
    (unknown / "qualification.json").write_text(
        json.dumps({"schema": "actuator.unknown/v9"}), encoding="utf-8"
    )

    root = tmp_path / "jobs"
    _finished(root, "clean", "recipe", clean, project="Clean Guard")
    _finished(
        root,
        "improved-2",
        "train",
        improved_dir_2,
        project="Improved SFT",
        request={"model": "Qwen/Qwen3-4B", "mode": "fast"},
    )
    _finished(
        root,
        "improved-1",
        "train",
        improved_dir,
        project="Improved SFT",
        request={"model": "Qwen/Qwen3-4B", "mode": "balanced", "overrides": {"lora.r": 32}},
    )
    _finished(root, "looping", "train", looping_dir, project="Looping Run")
    _finished(root, "failed", "train", failed_dir, project="Failed Run", exit_code=1)
    _finished(root, "tampered-guard", "recipe", tampered_guard, project="Tampered Guard")
    _finished(root, "tampered-sft", "train", tampered_sft, project="Tampered SFT")
    _finished(root, "unknown", "workflow", unknown, project="Unknown Schema")

    with sync_api.sync_playwright() as playwright:
        if not Path(playwright.chromium.executable_path).exists():
            pytest.skip("playwright chromium is not installed: python -m playwright install chromium")

        browser = playwright.chromium.launch()
        store = JobStore(root)
        server = JobAPIServer(("127.0.0.1", 0), store)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        page_errors: list[str] = []
        console_errors: list[str] = []
        bad_responses: list[tuple[int, str, str]] = []

        try:
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on(
                "response",
                lambda r: bad_responses.append((r.status, r.request.method, r.url))
                if r.status >= 400
                else None,
            )

            # 1. Token login mounts Studio shell cleanly with zero overflow
            page.goto(f"{base}/?token={server.token}", wait_until="domcontentloaded")
            sync_api.expect(page.get_by_role("heading", name="Setup Training")).to_be_visible()
            sync_api.expect(page.locator(".nav-row-btn", has_text="Clean Guard")).to_be_visible()
            assert not page.evaluate(
                "document.documentElement.scrollWidth > window.innerWidth + 1"
            )

            # Run Preview is genuinely sticky and has zero hardcoded mockup constants
            assert (
                page.locator(".run-summary").evaluate("el => getComputedStyle(el).position")
                == "sticky"
            )
            setup_text = page.locator(".workspace-page").inner_text()
            assert "~200 steps" not in setup_text
            assert "~4m 20s" not in setup_text
            assert "MLX / Auto" not in setup_text

            # 2. Try Sample loads >=36 rows and enables both topbar & preview Start buttons
            preview_start = page.locator(".rs-start-btn")
            toolbar_start = page.locator(".toolbar-start-btn")
            sync_api.expect(preview_start).to_be_disabled()
            sync_api.expect(toolbar_start).to_be_disabled()
            page.get_by_role("button", name="Try Sample").click()
            sync_api.expect(page.locator(".data-well").first).to_contain_text("36")
            sync_api.expect(preview_start).to_be_enabled()
            sync_api.expect(toolbar_start).to_be_enabled()

            # Distill & RL (GRPO) goal controls expose Teacher Model and RL Environment/Reward
            goal_select = page.locator(".data-well").nth(2).locator("select")
            goal_select.select_option("distill")
            sync_api.expect(
                page.get_by_role("heading", name="Distillation Teacher Model")
            ).to_be_visible()
            goal_select.select_option("grpo")
            sync_api.expect(
                page.get_by_role("heading", name="RL (GRPO) Environment & Reward")
            ).to_be_visible()
            goal_select.select_option("auto")

            # Advanced + QLoRA sends canonical quantization ("nf4" or "affine4", never "4bit")
            page.get_by_role("button", name="Advanced", exact=True).click()
            sync_api.expect(page.get_by_text("Learning rate")).to_be_visible()
            adapt_select = page.locator("label.field", has_text="Adaptation").locator("select")
            with page.expect_response(
                lambda r: r.request.method == "POST" and r.url.endswith("/v0/train/preview")
            ) as qlora_prev:
                adapt_select.select_option("qlora")
            qlora_req = qlora_prev.value.request.post_data_json
            assert qlora_req["overrides"]["quantization"] in ("nf4", "affine4")
            assert qlora_req["overrides"]["quantization"] != "4bit"
            if qlora_prev.value.json().get("refused") is not None:
                # Hardware refusal (e.g. nf4 on MPS without MLX) is visibly surfaced, never swallowed
                sync_api.expect(page.locator(".rs-inline-error")).to_be_visible()
                adapt_select.select_option("lora")

            # LoRA rank + Inspector Closed-Loop Controls compile cleanly and submit HTTP 201
            page.locator("label.field", has_text="LoRA rank").locator("input").fill("32")
            page.locator(".cap-pill", has_text="Inspector").click()
            sync_api.expect(page.get_by_role("tab", name="Recipe")).to_be_visible()
            page.locator("label.toggle-row", has_text="Adaptive KL").locator("input").check()
            page.locator("label.toggle-row", has_text="Plateau Early-Stop").locator(
                "input"
            ).check()
            # Preview settles with zero error banner
            sync_api.expect(page.locator(".rs-inline-error")).to_have_count(0)
            sync_api.expect(preview_start).to_be_enabled()
            page.get_by_label("Hide Inspector").click()

            with page.expect_response(
                lambda r: r.request.method == "POST" and r.url.endswith("/v0/jobs")
            ) as post:
                preview_start.click()
            assert post.value.status == 201
            payload = post.value.request.post_data_json
            assert payload["kind"] == "train"
            assert len(payload["source_text"].strip().splitlines()) >= 36
            assert payload["overrides"]["lora.r"] == 32
            assert payload["preserve_kl"] == 0.1
            assert payload["adaptive_kl"] == 0.15
            assert payload["early_stop"] is True
            created_id = post.value.json()["id"]
            page.request.post(f"{base}/v0/jobs/{created_id}/cancel")

            def open_project_overview(project_name: str) -> None:
                item = page.locator(".nav-list > li").filter(has_text=project_name)
                item.locator(".nav-row-btn").click()

            def open_project_run(project_name: str, run_label: str = "Run 1") -> None:
                item = page.locator(".nav-list > li").filter(has_text=project_name)
                item.locator(".nav-row-btn").click()
                item.locator(".child-row", has_text=run_label).first.click()

            # 3. Clean certified guard run
            open_project_run("Clean Guard")
            sync_api.expect(page.locator(".verdict-headline")).to_have_text(
                "Certified on declared invariants"
            )
            sync_api.expect(page.locator(".verdict-stats")).to_contain_text("Certified")

            # 4. Improved SFT: real better/ties/worse counts + directional delta + honest p-value
            open_project_overview("Improved SFT")
            sync_api.expect(page.locator(".workspace-page")).to_contain_text("31 better")
            sync_api.expect(page.locator(".workspace-page")).to_contain_text("5 same")
            sync_api.expect(page.locator(".workspace-page")).to_contain_text("4 worse")
            # Compare Runs also displays real better/same/worse counts
            page.get_by_role("button", name="Compare Runs").click()
            sync_api.expect(page.locator("table.data-table").first).to_contain_text("31")
            sync_api.expect(page.locator("table.data-table").first).to_contain_text("4")
            page.get_by_role("button", name="Back to Project").click()

            # Open Run 2 (latest = improved-1 with 31/5/4)
            open_project_run("Improved SFT", "Run 2")
            sync_api.expect(page.locator(".ticks-meta")).to_contain_text("31 better")
            sync_api.expect(page.locator(".ticks-meta")).to_contain_text("5 same")
            sync_api.expect(page.locator(".ticks-meta")).to_contain_text("4 worse")
            sync_api.expect(page.locator(".verdict-stats")).to_contain_text("-0.342 nats")
            sync_api.expect(page.locator(".verdict-stats")).to_contain_text("lower loss = better")
            sync_api.expect(page.locator(".verdict-stats")).to_contain_text("0.0001")
            assert "1.0000" not in page.locator(".verdict-stats").inner_text()

            # Export on Improved SFT: honest badge, 5 curated quant pills + accordion
            page.locator(".stage-btn", has_text="Export").click()
            sync_api.expect(page.locator(".section-kicker").first).to_contain_text(
                "Improved · Ready to ship"
            )
            assert page.locator(".workspace-page > .quant-pills .q-pill").count() == 5
            sync_api.expect(page.locator("details.quant-accordion")).to_be_visible()

            # 5. Looping / generation_warning run: amber warning, real EOS/loop stats, gated export
            open_project_run("Looping Run")
            sync_api.expect(page.locator(".verdict-headline")).to_contain_text("Generation warning")
            sync_api.expect(page.locator(".banner-warn")).to_contain_text("Repetition loops")
            sync_api.expect(page.locator(".verdict-stats")).to_contain_text("25%")
            sync_api.expect(page.locator(".verdict-stats")).to_contain_text("5/8 loops")
            sync_api.expect(page.locator(".workspace-page .verdict-mark-good")).to_have_count(0)

            page.locator(".stage-btn", has_text="Export").click()
            sync_api.expect(page.locator(".section-kicker").first).to_contain_text(
                "Generation warning"
            )
            assert "Ready to ship" not in page.locator(".workspace-page").inner_text()
            export_btn = page.get_by_role("button", name="Export & Add to Ollama")
            sync_api.expect(export_btn).to_be_disabled()
            page.locator(".override-box input[type='checkbox']").check()
            sync_api.expect(export_btn).to_be_enabled()

            # 6. Failed run: Failed status, 0% progress, no Resume button, disabled Export
            open_project_run("Failed Run")
            sync_api.expect(page.locator(".verdict-headline")).to_contain_text("Run failed")
            assert "Weights are saved and ready" not in page.locator(".workspace-page").inner_text()
            page.locator(".stage-btn", has_text="Training").click()
            sync_api.expect(page.locator(".pill-bad", has_text="Failed")).to_be_visible()
            progress_width = page.locator(".progress-fill").evaluate("el => el.style.width")
            assert progress_width == "0%", f"Failed run should not show 100%, got {progress_width}"
            sync_api.expect(page.get_by_role("button", name="Resume")).to_have_count(0)
            page.locator(".stage-btn", has_text="Export").click()
            sync_api.expect(page.locator(".section-kicker").first).to_contain_text("Run failed")
            sync_api.expect(page.get_by_role("button", name="Export & Add to Ollama")).to_be_disabled()

            # 7. Tampered SFT & Guard receipts: ZERO green badges, untrusted stats suppressed
            open_project_run("Tampered SFT")
            sync_api.expect(page.locator(".verdict-headline")).to_have_text(
                "Record does not verify"
            )
            sync_api.expect(page.locator(".banner-bad")).to_contain_text("Integrity mismatch")
            sync_api.expect(page.locator(".workspace-page .verdict-mark-good")).to_have_count(0)
            sync_api.expect(page.locator(".workspace-page .tone-good")).to_have_count(0)
            sync_api.expect(page.locator(".workspace-page .pill-good")).to_have_count(0)
            verdict_text = page.locator(".workspace-page").inner_text()
            assert "-0.456" not in verdict_text
            assert "35 better" not in verdict_text
            page.locator(".stage-btn", has_text="Export").click()
            sync_api.expect(page.locator(".section-kicker").first).to_contain_text(
                "Unverified receipt"
            )
            sync_api.expect(page.get_by_role("button", name="Export & Add to Ollama")).to_be_disabled()

            open_project_run("Tampered Guard")
            sync_api.expect(page.locator(".verdict-headline")).to_have_text(
                "Record does not verify"
            )
            sync_api.expect(page.locator(".workspace-page .verdict-mark-good")).to_have_count(0)

            # 8. Unknown report schema displays explicit unsupported warning with no verdict
            open_project_run("Unknown Schema")
            sync_api.expect(page.locator(".workspace-page")).to_contain_text(UNSUPPORTED)
            sync_api.expect(page.locator(".workspace-page")).to_contain_text("actuator.unknown/v9")
            sync_api.expect(page.locator(".verdict-headline")).to_have_count(0)

            # 9. Chat: XSS-safe Markdown rendering + persistence across tab switches + New Chat
            open_project_run("Improved SFT", "Run 2")

            def _mock_chat_info(route):
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "artifact": str(improved_dir),
                            "is_adapter": True,
                            "base_model": "Qwen/Qwen3-4B",
                            "thinking": {"offered": False, "trained": None},
                            "warm": True,
                        }
                    ),
                )

            def _mock_chat_stream(route):
                md_reply = (
                    "Here is a **bold item** with `inline_code`.\n\n"
                    "- step one\n"
                    "- step two\n\n"
                    "```python\nprint('hello')\n```\n\n"
                    "<script>window.__xss=1</script>"
                )
                sse = (
                    f"event: delta\ndata: {json.dumps({'delta': md_reply})}\n\n"
                    f"event: done\ndata: {json.dumps({'tokens_per_second': 42.5})}\n\n"
                )
                route.fulfill(status=200, content_type="text/event-stream", body=sse)

            page.route("**/v0/chat?*", _mock_chat_info)
            page.route("**/v0/chat/stream", _mock_chat_stream)
            page.locator(".stage-btn", has_text="Chat").click()
            sync_api.expect(page.locator(".composer-card")).to_be_visible()
            page.locator(".composer-input").fill("Show me a formatted example")
            page.locator(".comp-send").click()

            sync_api.expect(page.locator(".md-body strong")).to_have_text("bold item")
            sync_api.expect(page.locator(".md-body .md-inline-code")).to_have_text("inline_code")
            sync_api.expect(page.locator(".md-body ul.md-ul li")).to_have_count(2)
            sync_api.expect(page.locator(".md-body pre.md-code-pre")).to_contain_text(
                "print('hello')"
            )
            assert "**bold item**" not in page.locator(".asst-prose").inner_text()
            assert page.evaluate("window.__xss === undefined") is True

            # Switch away to Verdict and back to Chat -> message MUST persist
            page.locator(".stage-btn", has_text="Verdict").click()
            sync_api.expect(page.locator(".verdict-headline")).to_be_visible()
            page.locator(".stage-btn", has_text="Chat").click()
            sync_api.expect(page.locator(".md-body strong")).to_have_text("bold item")
            page.locator(".chat-topbar").get_by_role("button", name="New Chat").click()
            sync_api.expect(page.locator(".chat-empty-hero")).to_be_visible()
            page.unroute("**/v0/chat?*")
            page.unroute("**/v0/chat/stream")

            # 10. Command Palette keyboard clamping + Library surfaces mount cleanly
            page.get_by_label("Open command palette").click()
            sync_api.expect(page.locator(".palette-card")).to_be_visible()
            for _ in range(25):
                page.keyboard.press("ArrowDown")
            sync_api.expect(page.locator(".palette-item.is-selected")).to_have_count(1)
            page.keyboard.press("Escape")

            page.locator(".sb-row", has_text="Starting Models").click()
            sync_api.expect(page.get_by_role("heading", name="Starting Models")).to_be_visible()
            page.locator(".sb-row", has_text="Add-ons").click()
            sync_api.expect(page.get_by_role("heading", name="Add-ons")).to_be_visible()
            page.locator(".sb-row", has_text="Hardware & Remote").click()
            sync_api.expect(page.get_by_role("heading", name="Hardware & Remote")).to_be_visible()

            assert page_errors == [], f"Unexpected browser page errors: {page_errors}"
            assert console_errors == [], (
                f"Unexpected browser console errors: {console_errors} (responses={bad_responses})"
            )
        finally:
            browser.close()
            server.shutdown()
            store.close()
            server.server_close()

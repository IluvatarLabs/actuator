# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Server tests for compression pipelines: Ollama guard, validate export_anyway, recipe->pipeline
normalization, pipeline explain + resumed eval verdicts, DELETE in_use guard, and vllm-export
preflight."""

from __future__ import annotations

import importlib.util
import json
import struct
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

TOKEN = "compress-server-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
LOOPBACK = "http://127.0.0.1:8765"


def test_dynamic_gguf_checks_the_ollama_name_it_will_write(monkeypatch: Any) -> None:
    """A GGUF export sized to fit (``target_vram``) names no quant, so the check that refuses to
    overwrite a model Ollama already has must look for the name the export will write, the
    default quant's, never an empty or 16-bit one it would not touch."""
    from actuator import engine
    from actuator.actuators import quantize
    from actuator.server.jobs import refuse_unequipped

    monkeypatch.setattr(engine, "unavailable", lambda _which=None: None)
    monkeypatch.setattr(engine, "tools_missing", lambda: False)
    monkeypatch.setattr(quantize, "refuse_without_ollama", lambda: None)
    checked: list[list[str]] = []

    def taken(names: list[str], replace: bool = False) -> None:
        checked.append(list(names))

    def names_for(name: str, types: Any) -> list[str]:
        return [f"{name}:{kind}" for kind in types]

    monkeypatch.setattr(quantize, "refuse_taken_ollama", taken)
    monkeypatch.setattr(quantize, "ollama_names", names_for)
    refuse_unequipped("export", {"gguf": True, "target_vram": "8GB", "ollama": "mine"}, None)
    assert checked == [[f"mine:{quantize.GGUF_DEFAULT}"]]


def test_validate_accepts_boolean_export_anyway_and_forwards_it(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """POST /v0/validate refuses non-bool export_anyway and forwards boolean export_anyway to
    compat.validate_sequence so held runs can be validated for Make It Anyway."""
    from actuator.recipes import compat
    from actuator.server.api import create_app
    from actuator.server.jobs import JobStore

    seen: list[bool] = []
    real_validate = compat.validate_sequence

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(bool(kwargs.get("export_anyway")))
        return real_validate(*args, **kwargs)

    monkeypatch.setattr(compat, "validate_sequence", spy)

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}),
        encoding="utf-8",
    )
    yaml_text = f"name: tiny\nmodel: {model_dir}\nstages:\n  - kind: export\n    runtime: gguf\n    quant: q4_k_m\n"

    store = JobStore(tmp_path / "jobs")
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
        bad = client.post(
            "/v0/validate",
            json={"source_text": yaml_text, "export_anyway": "yes"},
            headers=AUTH,
        )
        assert bad.status_code == 400
        assert not seen

        ok = client.post(
            "/v0/validate",
            json={"source_text": yaml_text, "export_anyway": True},
            headers=AUTH,
        )
        assert ok.status_code == 200
        assert ok.json()["ok"] is True
        assert seen == [True]
    finally:
        store.close()


def test_recipe_kind_with_pipeline_yaml_normalizes_to_pipeline(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Submitting a pipeline YAML under kind='recipe' normalizes the created job to
    kind='pipeline' (and request['kind']='pipeline') before preflight and scheduling."""
    from actuator import engine
    from actuator.server.jobs import JobStore

    monkeypatch.setattr(engine, "unavailable", lambda _which=None: None)
    monkeypatch.setattr(engine, "tools_missing", lambda: False)

    yaml_text = (
        "name: shrunk\n"
        "model: Qwen/Qwen3-0.6B\n"
        "stages:\n"
        "  - kind: export\n"
        "    runtime: gguf\n"
        "    quant: q4_k_m\n"
    )
    store = JobStore(tmp_path / "jobs")
    # Prevent actual subprocess execution while testing admission & normalization.
    monkeypatch.setattr(store, "_run", lambda _job: None)
    try:
        shown = store.create({"kind": "recipe", "source_text": yaml_text, "project": "demo"})
        assert shown["kind"] == "pipeline"
        assert shown["request"]["kind"] == "pipeline"
    finally:
        store.close()


def test_pipeline_explain_and_summary_quantized_follow_resumed_eval_stage(tmp_path: Path) -> None:
    """GET /v0/jobs/{id}/explain delegates to _render_pipeline_plain + pipeline_verdicts, and
    summary.quantized(report) follows a resumed eval stage's output_artifact/quantized.json."""
    from actuator.audit.evidence import digest_file, write_with_digest
    from actuator.server import summary
    from actuator.server.api import create_app
    from actuator.server.jobs import Job, JobStore

    earlier_eval = tmp_path / "earlier" / "02-eval"
    earlier_eval.mkdir(parents=True)
    quant_doc = {
        "schema": "actuator.quantized/v1",
        "runtime": "gguf",
        "rows": 8,
        "context": 512,
        "files": [
            {
                "file": "model-q4_k_m.gguf",
                "type": "q4_k_m",
                "kld_mean": 0.0123,
                "kld_stderr": 0.0011,
                "top_token_agreement": 0.92,
                "generated_tokens_per_second": 48.5,
                "measured_on": {"backends": "CPU", "device": "test-cpu"},
            }
        ],
    }
    quant_file = earlier_eval / "quantized.json"
    write_with_digest(quant_file, json.dumps(quant_doc).encode())

    store = JobStore(tmp_path / "jobs")
    try:
        job_id = str(uuid.uuid4())
        report = store.root / job_id / "report"
        stage_dir = report / "02-eval"
        stage_dir.mkdir(parents=True)
        stage_receipt = stage_dir / "stage_receipt.json"
        write_with_digest(
            stage_receipt,
            json.dumps(
                {
                    "stage_id": "02-eval",
                    "kind": "eval",
                    "status": "resumed",
                    "output_artifact": str(earlier_eval),
                    "artifact_kind": "eval-report",
                }
            ).encode(),
        )
        stage_sha = digest_file(stage_receipt)
        receipt = {
            "schema": "actuator.pipeline/v1",
            "name": "resumed-shrink",
            "model": "Qwen/Qwen3-0.6B",
            "final_artifact": str(earlier_eval),
            "final_artifact_kind": "eval-report",
            "stages": [
                {
                    "stage_id": "02-eval",
                    "kind": "eval",
                    "status": "resumed",
                    "output_artifact": str(earlier_eval),
                    "artifact_kind": "eval-report",
                    "receipt_path": "02-eval/stage_receipt.json",
                    "receipt_sha256": stage_sha,
                }
            ],
        }
        receipt_path = report / "receipt.json"
        write_with_digest(receipt_path, json.dumps(receipt).encode())

        # summary.quantized must locate the resumed stage's quantized.json with clean digest.
        found_q = summary.quantized(report)
        assert found_q is not None
        assert found_q["stage"] == "02-eval"
        assert found_q["integrity_problems"] == []
        assert found_q["files"][0]["kld_mean"] == pytest.approx(0.0123)

        job = Job(
            id=job_id,
            kind="resume",
            report=str(report),
            source="",
            command=["python", "-m", "actuator.cli", "resume"],
            created_at="2026-12-10T00:00:00Z",
            status="finished",
            exit_code=0,
        )
        store._jobs[job_id] = job
        store._mirror(job)

        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
        resp = client.get(f"/v0/jobs/{job_id}/explain", headers=AUTH)
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["exit_code"] == 0
        assert any("Stage 02-eval (eval): resumed" in line for line in payload["lines"])
        assert any("verdict 02-eval: model-q4_k_m.gguf" in line and "KLD 0.0123" in line for line in payload["lines"])
        assert payload["document"]["verdicts"][0]["measured_on"] == "CPU"
    finally:
        store.close()


def test_delete_refuses_in_use_when_resumed_pipeline_keeps_artifact_inside(tmp_path: Path) -> None:
    """DELETE /v0/jobs/{id} refuses with HTTP 400 and code='in_use' when a finished resumed
    pipeline's final artifact lives inside the job folder being deleted."""
    from actuator.audit.evidence import write_with_digest
    from actuator.server.api import create_app
    from actuator.server.jobs import Job, JobStore

    store = JobStore(tmp_path / "jobs")
    try:
        first_id = str(uuid.uuid4())
        second_id = str(uuid.uuid4())
        first_report = store.root / first_id / "report"
        kept_artifact = first_report / "01-export" / "model.gguf"
        kept_artifact.parent.mkdir(parents=True)
        kept_artifact.write_bytes(b"GGUF")

        second_report = store.root / second_id / "report"
        second_report.mkdir(parents=True)
        receipt_path = second_report / "receipt.json"
        write_with_digest(
            receipt_path,
            json.dumps(
                {
                    "schema": "actuator.pipeline/v1",
                    "name": "resumed",
                    "model": "Qwen/Qwen3-0.6B",
                    "final_artifact": str(kept_artifact),
                    "final_artifact_kind": "gguf",
                    "stages": [],
                }
            ).encode(),
        )

        j1 = Job(
            id=first_id,
            kind="pipeline",
            report=str(first_report),
            source="",
            command=["python", "-m", "actuator.cli", "run"],
            created_at="2026-12-10T00:00:00Z",
            status="finished",
            exit_code=1,
            run_number=1,
        )
        j2 = Job(
            id=second_id,
            kind="resume",
            report=str(second_report),
            source=str(first_report),
            command=["python", "-m", "actuator.cli", "resume"],
            created_at="2026-12-10T00:01:00Z",
            status="finished",
            exit_code=0,
            run_number=2,
        )
        store._jobs[first_id] = j1
        store._jobs[second_id] = j2
        store._mirror(j1)
        store._mirror(j2)

        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
        resp = client.delete(f"/v0/jobs/{first_id}", headers=AUTH)
        assert resp.status_code == 400
        body = resp.json()
        assert body["refusal"]["code"] == "in_use"
        assert body["refusal"]["facts"]["job"] == second_id
        assert kept_artifact.is_file()
    finally:
        store.close()


def test_vllm_export_preflight_and_fp8_kv_require_vllm(tmp_path: Path, monkeypatch: Any) -> None:
    """vllm-export is preflighted for export:vllm, pipeline (rotate/prune/export:vllm), and resume;
    and refuse_unchecked_vllm(require_vllm=True) requires vllm itself when kv_quant=='fp8'."""
    from actuator import engine
    from actuator.errors import ActuatorRefusal
    from actuator.server import addons
    from actuator.server.jobs import (
        Job,
        JobStore,
        refuse_unchecked_vllm,
        refuse_unequipped,
    )

    monkeypatch.setattr(engine, "unavailable", lambda _which=None: None)
    monkeypatch.setattr(addons, "ready_beside", lambda _spec: False)

    # 1. export --vllm refused before starting when vllm-export is missing
    with pytest.raises(ActuatorRefusal) as exc_export:
        refuse_unequipped("export", {"vllm": "W4A16"}, None)
    assert exc_export.value.code == "addon_missing"
    assert exc_export.value.facts["addon"] == "vllm-export"

    # 2. pipeline with rotate/prune/export:vllm refused before starting
    store = JobStore(tmp_path / "jobs")
    try:
        pipeline_yaml = (
            "name: vllm-pipe\n"
            "model: Qwen/Qwen3-0.6B\n"
            "stages:\n"
            "  - kind: rotate\n"
            "  - kind: export\n"
            "    runtime: vllm\n"
            "    scheme: W4A16\n"
        )
        with pytest.raises(ActuatorRefusal) as exc_pipe:
            store.create({"kind": "pipeline", "source_text": pipeline_yaml})
        assert exc_pipe.value.code == "addon_missing"
        assert exc_pipe.value.facts["addon"] == "vllm-export"

        # 3. resume of a stopped pipeline needing llm-compressor is also preflighted
        prev_id = str(uuid.uuid4())
        prev_report = store.root / prev_id / "report"
        prev_report.mkdir(parents=True)
        (prev_report / "pipeline.yaml").write_text(pipeline_yaml, encoding="utf-8")
        prev_job = Job(
            id=prev_id,
            kind="pipeline",
            report=str(prev_report),
            source="",
            command=["python", "-m", "actuator.cli", "run"],
            created_at="2026-12-10T00:00:00Z",
            status="finished",
            exit_code=1,
        )
        store._jobs[prev_id] = prev_job
        with pytest.raises(ActuatorRefusal) as exc_resume:
            store._resumed(prev_id)
        assert exc_resume.value.code == "addon_missing"
        assert exc_resume.value.facts["addon"] == "vllm-export"
    finally:
        store.close()

    # 4. kv_quant == "fp8" requires vllm itself, not merely compressed_tensors
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "compressed_tensors" else None,
    )
    refuse_unchecked_vllm(require_vllm=False)  # compressed_tensors suffices without fp8 KV
    with pytest.raises(ActuatorRefusal) as exc_fp8:
        refuse_unchecked_vllm(require_vllm=True)
    assert exc_fp8.value.code == "addon_missing"
    assert exc_fp8.value.facts["addon"] == "vllm"


def test_gguf_size_caps_absurd_safetensors_header(tmp_path: Path) -> None:
    """gguf_size.tensors refuses headers larger than 100 MiB instead of allocating them."""
    from actuator.server import gguf_size

    bad = tmp_path / "model.safetensors"
    bad.write_bytes(struct.pack("<Q", 200 * 1024 * 1024))
    assert gguf_size.tensors(tmp_path) is None

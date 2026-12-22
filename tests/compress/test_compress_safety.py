"""Compression & pipeline data-loss, digest-tamper, Ollama-collision, in-use, and OOM guards."""

from __future__ import annotations

import json
import os
import stat
import struct
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from actuator.actuators import _mlx_compress, quantize
from actuator.audit.evidence import digest_file, write_with_digest
from actuator.cli import _main as cli_main
from actuator.errors import ActuatorRefusal
from actuator.recipes.pipeline import refuse_overwrite_input_overlap, run_pipeline_recipe
from actuator.recipes.stages import load_pipeline_document
from actuator.server import gguf_size
from actuator.server.api import create_app
from actuator.server.jobs import Job, JobStore, refuse_unequipped

TOKEN = "compress-safety-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
LOOPBACK = "http://127.0.0.1:8765"


def test_overwrite_validates_before_deleting_out_and_refuses_input_overlap(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    model = root / "model"
    model.mkdir(parents=True)
    (model / "config.json").write_text(
        json.dumps({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}), encoding="utf-8"
    )
    weights = model / "weights.txt"
    weights.write_text("precious-weights", encoding="utf-8")
    cal = root / "cal.jsonl"
    cal.write_text('{"text": "hello"}\n', encoding="utf-8")
    out_dir = tmp_path / "existing-out"
    out_dir.mkdir()
    sentinel = out_dir / "important.txt"
    sentinel.write_text("keep-me", encoding="utf-8")

    # (a) Invalid ordering (rotate after quantized export) fails validation BEFORE deleting --out.
    bad_pipe = tmp_path / "bad.yaml"
    bad_pipe.write_text(
        f"model: {model}\nsteps:\n  - id: q\n    kind: quantize\n    config:\n      format: gguf\n      quant: q4_k_m\n  - id: r\n    kind: rotate\n",
        encoding="utf-8",
    )
    with pytest.raises(ActuatorRefusal):
        run_pipeline_recipe(bad_pipe, out_dir=out_dir, overwrite=True)
    assert sentinel.read_text(encoding="utf-8") == "keep-me"

    # (b) --overwrite refuses overlapping model / dataset / ancestor / child paths before deleting anything.
    good_pipe = root / "pipe.yaml"
    good_pipe.write_text(
        f"model: {model}\ncalibration_data: {cal}\nsteps:\n  - id: q\n    kind: quantize\n    config:\n      format: gguf\n      quant: q4_k_m\n",
        encoding="utf-8",
    )
    loaded = load_pipeline_document(good_pipe)
    for bad_out in (root, model, model / "nested", cal.parent):
        with pytest.raises(ActuatorRefusal):
            refuse_overwrite_input_overlap(bad_out, loaded, recipe_path=good_pipe)
    assert (
        weights.read_text(encoding="utf-8") == "precious-weights"
        and good_pipe.is_file()
        and cal.is_file()
    )


def test_explain_and_receipt_verify_detect_tampered_quantized_json(tmp_path: Path) -> None:
    out_dir = tmp_path / "pipeline-run"
    eval_dir = out_dir / "02-eval"
    eval_dir.mkdir(parents=True)
    q_path = eval_dir / "quantized.json"
    q_doc = {
        "runtime": "gguf",
        "files": [{"file": "model.gguf", "kld_mean": 0.02, "sanity": {"passed": True}}],
    }
    write_with_digest(q_path, (json.dumps(q_doc, indent=2) + "\n").encode("utf-8"))
    q_sha = digest_file(q_path)
    stage_rec = eval_dir / "receipt.json"
    write_with_digest(
        stage_rec,
        json.dumps(
            {
                "stage_id": "02-eval",
                "kind": "eval",
                "quantized_sha256": q_sha,
                "metadata": {"quantized_file": str(q_path)},
            }
        ).encode("utf-8"),
    )
    doc = {
        "schema": "actuator.pipeline/v1",
        "name": "tamper-test",
        "model": "Qwen/Qwen3-0.6B",
        "stages": [
            {
                "stage_id": "02-eval",
                "kind": "eval",
                "receipt_path": "02-eval/receipt.json",
                "receipt_sha256": digest_file(stage_rec),
                "quantized_sha256": q_sha,
                "output_artifact": str(eval_dir),
            }
        ],
    }
    write_with_digest(out_dir / "receipt.json", (json.dumps(doc, indent=2) + "\n").encode("utf-8"))
    assert cli_main.verify_pipeline_receipt(out_dir, doc) == []
    assert cli_main.main(["explain", str(out_dir)]) == cli_main.EXIT_OK

    q_doc["files"][0]["kld_mean"] = 0.0001
    q_path.write_text(json.dumps(q_doc, indent=2) + "\n", encoding="utf-8")
    assert any("quantized.json" in p for p in cli_main.verify_pipeline_receipt(out_dir, doc))
    assert cli_main.main(["explain", str(out_dir)]) == cli_main.EXIT_REFUSED


def test_dynamic_gguf_ollama_collision_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ollama = bin_dir / "ollama"
    ollama.write_text(
        "#!/bin/sh\nprintf 'NAME\\tID\\nmine:latest\\tabc1\\nmulti:q4_k_m\\tabc2\\n'\n",
        encoding="utf-8",
    )
    ollama.chmod(ollama.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    conv = tmp_path / "convert_hf_to_gguf.py"
    conv.write_text("# converter\n", encoding="utf-8")

    with pytest.raises(ActuatorRefusal) as exc_dyn:
        refuse_unequipped(
            "export",
            {"gguf": True, "target_vram": "8GB", "ollama": "mine", "converter": str(conv)},
            None,
        )
    assert exc_dyn.value.code == "ollama_name_taken" and exc_dyn.value.facts["names"] == ["mine"]

    multi_names = quantize.ollama_names("multi", ["q4_k_m", "q8_0"])
    with pytest.raises(ActuatorRefusal) as exc_multi:
        quantize.refuse_taken_ollama(multi_names, replace=False)
    assert exc_multi.value.code == "ollama_name_taken"
    quantize.refuse_taken_ollama(multi_names, replace=True)
    with pytest.raises(ActuatorRefusal) as exc_bad:
        quantize.ollama_names("bad name!", ["q4_k_m"])
    assert exc_bad.value.code == "ollama_name_invalid"


def test_jobstore_remove_refuses_in_use_resumed_pipeline_and_safetensors_header_cap(
    tmp_path: Path,
) -> None:
    root = tmp_path / "jobs"
    first_id, second_id = str(uuid.uuid4()), str(uuid.uuid4())
    first_rep, second_rep = root / first_id / "report", root / second_id / "report"
    kept = first_rep / "01-export" / "model.gguf"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"GGUF")
    second_rep.mkdir(parents=True)
    write_with_digest(
        second_rep / "receipt.json",
        json.dumps(
            {
                "schema": "actuator.pipeline/v1",
                "name": "resumed",
                "model": "Qwen/Qwen3-0.6B",
                "final_artifact": str(kept),
                "final_artifact_kind": "gguf",
                "stages": [],
            }
        ).encode("utf-8"),
    )
    for j in (
        Job(
            first_id,
            "pipeline",
            str(first_rep),
            "",
            [],
            "2026-12-10T00:00:00Z",
            status="finished",
            exit_code=1,
            run_number=1,
        ),
        Job(
            second_id,
            "resume",
            str(second_rep),
            str(first_rep),
            [],
            "2026-12-10T00:01:00Z",
            status="finished",
            exit_code=0,
            run_number=2,
        ),
    ):
        (root / j.id / "job.json").write_text(json.dumps(j.summary()), encoding="utf-8")

    store = JobStore(root)
    try:
        with pytest.raises(ActuatorRefusal) as exc_inuse:
            store.remove(first_id)
        assert exc_inuse.value.code == "in_use" and exc_inuse.value.facts["job"] == second_id
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
        resp = client.delete(f"/v0/jobs/{first_id}", headers=AUTH)
        assert (
            resp.status_code == 400
            and resp.json()["refusal"]["code"] == "in_use"
            and kept.is_file()
        )
    finally:
        store.close()

    st_dir = tmp_path / "bad_st"
    st_dir.mkdir()
    (st_dir / "model.safetensors").write_bytes(struct.pack("<Q", 200 * 1024 * 1024) + b"{}")
    assert gguf_size.tensors(st_dir) is None
    try:
        res_mlx = _mlx_compress._read_safetensors_headers(st_dir)
    except (ValueError, ActuatorRefusal):
        res_mlx = (0, {})
    assert res_mlx == (0, {})

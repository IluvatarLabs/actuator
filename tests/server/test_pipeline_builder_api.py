# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Server, security, validation, and download contract tests for the modular pipeline builder API."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import types
import uuid
import zipfile
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from actuator.audit.evidence import bundle_for
from actuator.audit.receipt import build_receipt, write_receipt
from actuator.audit.shipgate import GateVerdict
from actuator.eval.harness_verdict import verify_harness_bundle, write_harness_bundle
from actuator.harness.contracts import HarnessPatchArtifact
from actuator.recipes.hardware import Machine
from actuator.recipes.stages import (
    EXECUTABLE_BLOCK_KINDS,
    UNSHIPPED_BLOCK_KINDS,
    parse_pipeline_recipe,
    validate_step_config,
)
from actuator.server import readiness as server_readiness
from actuator.server import settings as server_settings
from actuator.server.api import _catalog_hardware_info, create_app
from actuator.server.jobs import (
    Job,
    JobStore,
    _doc_requests_vocab_trim,
    _pipeline_uses_abliteration,
    engine_needed,
)
from actuator.server.summary import harness_artifact_info

TOKEN = "pipeline-builder-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
LOOPBACK = "http://127.0.0.1:8765"
EPOCH_TS = "2026-01-01T00:00:00Z"


def _isolate_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "home" / "data"))
    monkeypatch.setattr(server_settings, "_started", None)
    server_settings.apply(None)


def _register_finished_job(
    root: Path,
    *,
    kind: str,
    report_dir: Path,
    status: str = "finished",
    exit_code: int | None = 0,
) -> str:
    job_id = str(uuid.uuid4())
    job_folder = root / job_id
    job_folder.mkdir(parents=True, exist_ok=True)
    job = Job(
        id=job_id,
        kind=kind,
        report=str(report_dir),
        source=str(report_dir / "recipe.yaml"),
        command=["actuator", "run", "pipeline.yaml"],
        created_at=EPOCH_TS,
        status=status,
        exit_code=exit_code,
        started_at=EPOCH_TS,
        finished_at=EPOCH_TS if status == "finished" else None,
        project="Demo",
        request={"kind": kind},
    )
    (job_folder / "job.json").write_text(json.dumps(job.summary()), encoding="utf-8")
    return job_id


def _recipe_proxy(run_id: str, kind: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        run=types.SimpleNamespace(id=run_id, seed=42),
        model="org/tiny-model",
        transform=types.SimpleNamespace(
            kind=f"pipeline:{kind}",
            dataset="harbor:demo",
            backend="pipeline",
            reward=None,
            tools=None,
            environment="harbor:demo",
        ),
        budget=types.SimpleNamespace(steps=10),
        compute="local",
        source="<pipeline>",
        named_recipes=None,
        preserve=(),
        evaluation=None,
        objective_leverage=None,
        original_sources={},
        source_sha256=None,
    )


def _make_verified_bundle_run(
    run_dir: Path,
    *,
    blocks_export: bool = False,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = run_dir / "src_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": "org/tiny-model"}),
        encoding="utf-8",
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake-adapter-bytes")

    src_patch = run_dir / "src_patch"
    src_patch.mkdir(parents=True, exist_ok=True)
    (src_patch / "system_prompt.md").write_text("Follow instructions carefully.\n", encoding="utf-8")
    patch = HarnessPatchArtifact(
        patch_id="patch-1",
        engine="gepa",
        base_surface_sha256="a" * 64,
        patch_dir=src_patch,
        changed_files=("system_prompt.md",),
        diff_text="--- a/system_prompt.md\n+++ b/system_prompt.md\n+Follow instructions carefully.\n",
        dev_score_before=0.5,
        dev_score_after=0.75,
        escaped_violations=0,
        guard_block_rate_before=0.0,
        guard_block_rate_after=0.0,
        promoted=True,
    )
    bundle_dir = write_harness_bundle(
        run_dir,
        adapter_dir=adapter_dir,
        harness_patch=patch,
        verifiers_manifest={"tasks": ["t1"]},
        verdict=None,
        acl_scope="org",
    )
    gate = GateVerdict(
        status="blocked" if blocks_export else "passed",
        certified=not blocks_export,
        blocks_export=blocks_export,
        reason="Held back by check." if blocks_export else "Verified delivery bundle.",
        checks=(),
        tolerance=0.0,
        alpha=0.05,
        strict_gate=blocks_export,
        verdict="blocked" if blocks_export else "improved",
    )
    ev_base = bundle_for(
        "the untouched model's measurement",
        root=run_dir,
        artifacts=[bundle_dir / "verifiers" / "manifest.json"],
        comparison={"test_reads": 1},
    )
    ev_gate = bundle_for(
        "the ship-gate verdict",
        root=run_dir,
        artifacts=[bundle_dir / "verifiers" / "manifest.json"],
        comparison={"status": gate.status, "artifact_kind": "bundle"},
    )
    receipt = build_receipt(
        recipe=_recipe_proxy("bundle-run", "bundle"),
        config={"steps": [{"id": "bundle", "kind": "bundle"}]},
        outcomes=(),
        gate=gate,
        stages=[],
        evidence=(ev_base, ev_gate),
        export={"performed": not blocks_export, "blocked": blocks_export, "mode": "bundle"},
        artifact_kind="bundle",
    )
    write_receipt(run_dir, receipt)
    return bundle_dir


def _make_verified_patch_run(run_dir: Path, *, blocks_export: bool = False) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    patch_dir = run_dir / "harness_patch"
    patch_dir.mkdir(parents=True, exist_ok=True)
    (patch_dir / "skills").mkdir(parents=True, exist_ok=True)
    (patch_dir / "skills" / "tip.md").write_text("# Tip\nCheck logs first.\n", encoding="utf-8")
    (patch_dir / "patch.diff").write_text(
        "--- /dev/null\n+++ b/skills/tip.md\n+# Tip\n+Check logs first.\n",
        encoding="utf-8",
    )
    (patch_dir / "patch_metadata.json").write_text(
        json.dumps(
            {
                "patch_id": "patch-only-1",
                "engine": "skillopt",
                "changed_files": ["skills/tip.md"],
                "dev_score_before": 0.4,
                "dev_score_after": 0.65,
                "promoted": True,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    gate = GateVerdict(
        status="blocked" if blocks_export else "passed",
        certified=not blocks_export,
        blocks_export=blocks_export,
        reason="Held back." if blocks_export else "Verified patch.",
        checks=(),
        tolerance=0.0,
        alpha=0.05,
        strict_gate=blocks_export,
        verdict="blocked" if blocks_export else "improved",
    )
    ev_base = bundle_for(
        "the untouched model's measurement",
        root=run_dir,
        artifacts=[patch_dir / "patch_metadata.json"],
        comparison={"test_reads": 1},
    )
    ev_gate = bundle_for(
        "the ship-gate verdict",
        root=run_dir,
        artifacts=[
            patch_dir / "patch_metadata.json",
            patch_dir / "patch.diff",
            patch_dir / "skills" / "tip.md",
        ],
        comparison={"status": gate.status, "artifact_kind": "harness_patch"},
    )
    receipt = build_receipt(
        recipe=_recipe_proxy("patch-run", "harness_refine"),
        config={"steps": [{"id": "refine", "kind": "harness_refine"}]},
        outcomes=(),
        gate=gate,
        stages=[],
        evidence=(ev_base, ev_gate),
        export={
            "performed": not blocks_export,
            "blocked": blocks_export,
            "mode": "harness_patch",
        },
        artifact_kind="harness_patch",
    )
    write_receipt(run_dir, receipt)
    return patch_dir


# ---------------------------------------------------------------------------
# 1. GET /v0/pipeline/blocks & GET /v0/recipes
# ---------------------------------------------------------------------------


def test_pipeline_blocks_palette_and_recipes_hydration(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs")
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)

        resp = client.get("/v0/pipeline/blocks", headers=AUTH)
        assert resp.status_code == 200
        payload = resp.json()
        blocks = payload["blocks"]
        stages = payload["stages"]

        expected_kinds = EXECUTABLE_BLOCK_KINDS - {"eval_heldout", "merge_base", "mergekit"}
        got_kinds = {b["kind"] for b in blocks}
        assert len(blocks) == len(expected_kinds)
        assert len(blocks) >= 29
        assert got_kinds == expected_kinds
        assert not (got_kinds & {"eval_heldout", "merge_base", "mergekit"})
        assert not (got_kinds & set(UNSHIPPED_BLOCK_KINDS))
        assert [s["index"] for s in stages] == [0, 1, 2, 3, 7]

        required_fields = {
            "kind",
            "label",
            "description",
            "stage_index",
            "stage_label",
            "allowed_config_keys",
            "default_config",
            "requires_recipe",
            "requires_expert_abliteration",
            "requires_linux_docker",
            "requires_cuda_gpus",
            "inputs_hint",
            "outputs_hint",
        }
        by_kind = {b["kind"]: b for b in blocks}
        for block in blocks:
            assert required_fields <= set(block)
            assert validate_step_config(block["kind"], block["default_config"]) == ()
        assert by_kind["abliterate"]["requires_expert_abliteration"] is True
        assert by_kind["sft"]["requires_expert_abliteration"] is False
        assert by_kind["sft"]["requires_recipe"] is True
        assert by_kind["company_brain"]["requires_recipe"] is False
        assert by_kind["mopd"]["requires_cuda_gpus"] == 2

        # GET /v0/recipes hydrates `steps` for all 17 modular steps: catalog recipes (12 harness + 1 distill + 4 RSI).
        rec_resp = client.get("/v0/recipes", headers=AUTH)
        assert rec_resp.status_code == 200
        catalog = rec_resp.json()["catalog"]
        hydrated = [item for item in catalog if "steps" in item]
        assert len(hydrated) == 17
        by_id = {item["id"]: item for item in catalog}
        sdft_item = by_id["harness/company-brain-sdft-skald"]
        assert sdft_item["steps"]["model"] == "Qwen/Qwen3-4B"
        assert sdft_item["steps"]["acl_scope"] == "org:public"
        assert [s["kind"] for s in sdft_item["steps"]["steps"]] == ["company_brain", "sdft"]
        assert "recipe" in sdft_item["steps"]["steps"][1]
        assert sdft_item["steps"]["steps"][1]["inputs"]["dataset"]["from_step"] == "company_brain_split"

        # Single-stage and linear stages: recipes do NOT get a `steps` hydration field.
        for item in catalog:
            if "stages" in item:
                assert "steps" not in item
    finally:
        store.close()


def test_catalog_hardware_info_handles_multi_gpu_distill_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_catalog_hardware_info maps ``multi_gpu_distill_requires_two_gpus`` cleanly on non-CUDA hosts."""
    mopd_yaml = tmp_path / "mopd.yaml"
    mopd_yaml.write_text(
        yaml.safe_dump(
            {
                "model": "Qwen/Qwen3-4B",
                "steps": [
                    {
                        "id": "distill_multi",
                        "kind": "mopd",
                        "config": {
                            "dataset": "example:tiny-sft",
                            "teacher_models": ["org/t1", "org/t2"],
                        },
                        "recipe": {"transform": {"kind": "distill", "dataset": "example:tiny-sft"}},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "actuator.recipes.hardware.detect",
        lambda: Machine(kind="cpu"),
    )
    available, note = _catalog_hardware_info(str(mopd_yaml))
    assert available is False
    assert note == "Needs an NVIDIA graphics card"


# ---------------------------------------------------------------------------
# 2. POST /v0/validate: ordering, cycles, placeholders, macOS compatibility & readiness
# ---------------------------------------------------------------------------


def test_validate_forward_ref_placeholders_cycles_and_macos_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs")
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)

        # 2a. Forward from_step reference + macOS platform refusal STILL returns compatibility,
        # readiness, pipeline, stage_indices, and topological suggested_order.
        monkeypatch.setattr(
            "actuator.harness.contracts.container_runs_refusal",
            lambda: "Agent tasks run inside Docker containers on Linux.",
        )
        monkeypatch.setattr(
            "actuator.recipes.hardware.detect",
            lambda: Machine(kind="mps", gpu_memory_gib=(32.0,)),
        )
        forward_yaml = yaml.safe_dump(
            {
                "model": "Qwen/Qwen3-4B",
                "acl_scope": "org",
                "steps": [
                    {
                        "id": "compose_super",
                        "kind": "super_adapter",
                        "inputs": {
                            "adapter_a": {"from_step": "train_pi", "artifact": "adapter"},
                            "adapter_b": {"from_step": "train_opencode", "artifact": "adapter"},
                        },
                        "config": {"method": "linear"},
                    },
                    {
                        "id": "train_pi",
                        "kind": "harness_adapter",
                        "config": {"harness": "pi", "sandbox": "docker"},
                        "recipe": {
                            "transform": {"kind": "grpo", "environment": "harbor:demo"},
                        },
                    },
                    {
                        "id": "train_opencode",
                        "kind": "harness_adapter",
                        "config": {"harness": "opencode", "sandbox": "docker"},
                        "recipe": {
                            "transform": {"kind": "grpo", "environment": "harbor:demo"},
                        },
                    },
                ],
                "deliver": "compose_super",
            },
            sort_keys=False,
        )
        r_fwd = client.post("/v0/validate", json={"source_text": forward_yaml}, headers=AUTH)
        assert r_fwd.status_code == 200
        d_fwd = r_fwd.json()
        assert d_fwd["ok"] is False
        assert d_fwd["suggested_order"] == ["train_pi", "train_opencode", "compose_super"]
        assert d_fwd["stage_indices"] == {
            "compose_super": 3,
            "train_pi": 1,
            "train_opencode": 1,
        }
        assert d_fwd["pipeline"]["model"] == "Qwen/Qwen3-4B"
        assert [s["id"] for s in d_fwd["pipeline"]["steps"]] == [
            "compose_super",
            "train_pi",
            "train_opencode",
        ]
        assert "recipe" in d_fwd["pipeline"]["steps"][1]
        assert d_fwd["readiness"] is not None
        assert d_fwd["readiness"][0]["code"] == "agent_tasks_need_linux"
        assert d_fwd["compatibility"] is not None
        findings = d_fwd["compatibility"]["findings"]
        ordered_refs = [f for f in findings if f["level"] == "ordered" and f["code"] == "forward_step_reference"]
        assert len(ordered_refs) == 2
        assert {tuple(f["stage_ids"]) for f in ordered_refs} == {
            ("compose_super", "train_pi"),
            ("compose_super", "train_opencode"),
        }
        platform_findings = [f for f in findings if f["code"] == "agent_tasks_need_linux"]
        assert len(platform_findings) == 1
        assert set(platform_findings[0]["stage_ids"]) == {"train_pi", "train_opencode"}

        # 2b. Placeholder inversion ($company_brain + $company_brain_skills placed before company_brain).
        monkeypatch.setattr("actuator.harness.contracts.container_runs_refusal", lambda: None)
        monkeypatch.setattr(
            "actuator.recipes.hardware.detect",
            lambda: Machine(
                kind="cuda",
                gpu_memory_gib=(24.0,),
                gpu_ids=("GPU-0",),
                card_memory_gib=(24.0,),
            ),
        )
        placeholder_yaml = yaml.safe_dump(
            {
                "model": "Qwen/Qwen3-4B",
                "acl_scope": "org:public",
                "steps": [
                    {
                        "id": "consolidate_sdft",
                        "kind": "sdft",
                        "config": {
                            "dataset": "$company_brain",
                            "teacher_model_kind": "base",
                            "skald_enabled": True,
                            "skald_skill_cards_dir": "$company_brain_skills",
                        },
                        "recipe": {
                            "transform": {
                                "kind": "self_distill",
                                "dataset": "$company_brain",
                                "skald_enabled": True,
                                "skald_skill_cards_dir": "$company_brain_skills",
                            }
                        },
                    },
                    {
                        "id": "brain_split",
                        "kind": "company_brain",
                        "config": {
                            "source": "./examples/company_brain/sample-docs.jsonl",
                            "mode": "brightendata",
                            "target_acl_scope": "org:public",
                        },
                    },
                ],
            },
            sort_keys=False,
        )
        r_ph = client.post("/v0/validate", json={"source_text": placeholder_yaml}, headers=AUTH)
        assert r_ph.status_code == 200
        d_ph = r_ph.json()
        assert d_ph["ok"] is False
        assert d_ph["suggested_order"] == ["brain_split", "consolidate_sdft"]
        ph_ordered = [
            f
            for f in d_ph["compatibility"]["findings"]
            if f["level"] == "ordered" and f["code"] in ("company_brain_order", "company_brain_skills_order")
        ]
        assert len(ph_ordered) == 2
        assert all(f["stage_ids"] == ["consolidate_sdft", "brain_split"] for f in ph_ordered)

        # 2c. Stage-0 (task_synth -> verifier_hygiene -> qualify), Stage-1 (trace_repair -> trace_sft),
        # and Stage-7 (export -> bundle) topological ordering.
        stage_mix_yaml = yaml.safe_dump(
            {
                "model": "Qwen/Qwen3-4B",
                "steps": [
                    {"id": "pack", "kind": "bundle", "config": {"format": "bundle"}},
                    {"id": "exp", "kind": "export", "config": {"format": "adapter"}},
                    {"id": "tsft", "kind": "trace_sft", "config": {"traces": "t.jsonl"}},
                    {"id": "trep", "kind": "trace_repair", "config": {"traces": "t.jsonl"}},
                    {"id": "synth", "kind": "task_synth", "config": {"traces": "t.jsonl", "verify_mode": "static"}},
                ],
            },
            sort_keys=False,
        )
        r_mix = client.post("/v0/validate", json={"source_text": stage_mix_yaml}, headers=AUTH)
        assert r_mix.status_code == 200
        assert r_mix.json()["suggested_order"] == ["synth", "trep", "tsft", "exp", "pack"]

        # 2d. Cycle detection refuses with suggested_order=None and step_dependency_cycle.
        cycle_yaml = yaml.safe_dump(
            {
                "model": "Qwen/Qwen3-4B",
                "steps": [
                    {
                        "id": "step_a",
                        "kind": "trace_sft",
                        "inputs": {"traces": {"from_step": "step_b", "artifact": "traces"}},
                        "config": {},
                    },
                    {
                        "id": "step_b",
                        "kind": "trace_repair",
                        "inputs": {"traces": {"from_step": "step_a", "artifact": "traces"}},
                        "config": {"traces": "t.jsonl"},
                    },
                ],
            },
            sort_keys=False,
        )
        r_cyc = client.post("/v0/validate", json={"source_text": cycle_yaml}, headers=AUTH)
        assert r_cyc.status_code == 200
        d_cyc = r_cyc.json()
        assert d_cyc["ok"] is False
        assert d_cyc["suggested_order"] is None
        assert any(f["code"] == "step_dependency_cycle" for f in d_cyc["compatibility"]["findings"])

        # 2f. When compatibility fails on Linux (not report.ok), readiness is STILL populated!
        monkeypatch.setattr("actuator.harness.contracts.container_runs_refusal", lambda: None)
        monkeypatch.setattr(
            "actuator.recipes.hardware.detect",
            lambda: Machine(kind="cpu"),
        )
        cuda_harness_yaml = yaml.safe_dump(
            {
                "model": "Qwen/Qwen3-4B",
                "harness": "pi",
                "steps": [
                    {
                        "id": "train_pi",
                        "kind": "harness_adapter",
                        "config": {"harness": "pi", "sandbox": "docker"},
                        "recipe": {
                            "transform": {"kind": "grpo", "environment": "harbor:demo"},
                        },
                    }
                ],
            },
            sort_keys=False,
        )
        r_fail_ready = client.post(
            "/v0/validate", json={"source_text": cuda_harness_yaml}, headers=AUTH
        )
        assert r_fail_ready.status_code == 200
        d_fail_ready = r_fail_ready.json()
        assert d_fail_ready["ok"] is False
        assert d_fail_ready["compatibility"] is not None
        assert d_fail_ready["readiness"] is not None

        # 2e. Valid CPU-only recipe validates green with suggested_order=None and pipeline hydrated.
        valid_yaml = Path("recipes/catalog/harness/company-brain-safe-split.yaml").read_text(encoding="utf-8")
        r_ok = client.post("/v0/validate", json={"source_text": valid_yaml}, headers=AUTH)
        assert r_ok.status_code == 200
        d_ok = r_ok.json()
        assert d_ok["ok"] is True
        assert d_ok["suggested_order"] is None
        assert d_ok["stage_indices"] == {"company_brain_split": 0}
        assert d_ok["pipeline"]["steps"][0]["kind"] == "company_brain"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. POST /v0/train/preview preserves synthesized recipe YAML on macOS / pre-engine
# ---------------------------------------------------------------------------


def test_train_preview_preserves_agent_tasks_recipe_on_macos_and_pre_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs")
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
        body = {
            "source_hub": "harbor:harness-hub/termgrade-train-harbor",
            "harness": "pi",
            "coopt": "alternating",
            "harness_opt": "gepa",
            "model": "Qwen/Qwen3-4B",
            "reflection_model": "ollama/qwen3:8b",
        }

        # Case A: macOS / non-Linux platform refusal.
        monkeypatch.setattr(
            "actuator.harness.contracts.container_runs_refusal",
            lambda: "Agent tasks run inside Docker containers on Linux.",
        )
        resp_mac = client.post("/v0/train/preview", json=body, headers=AUTH)
        assert resp_mac.status_code == 200
        data_mac = resp_mac.json()
        assert data_mac["refused"] is not None
        assert isinstance(data_mac["recipe"], str) and "steps:" in data_mac["recipe"]
        parsed_mac = parse_pipeline_recipe(yaml.safe_load(data_mac["recipe"]))
        assert [s.kind for s in parsed_mac.enabled_steps()] == [
            "verifier_hygiene",
            "qualify",
            "coopt",
            "eval_harness",
            "bundle",
        ]

        # Case B: Linux with missing training engine.
        from actuator.errors import ActuatorRefusal

        monkeypatch.setattr("actuator.harness.contracts.container_runs_refusal", lambda: None)
        monkeypatch.setattr(
            "actuator.engine.unavailable",
            lambda _eng=None: ActuatorRefusal("Training engine missing.", code="engine_missing"),
        )
        resp_noeng = client.post("/v0/train/preview", json=body, headers=AUTH)
        assert resp_noeng.status_code == 200
        data_noeng = resp_noeng.json()
        assert data_noeng["refused"] is not None
        assert isinstance(data_noeng["recipe"], str) and "steps:" in data_noeng["recipe"]
        parsed_noeng = parse_pipeline_recipe(yaml.safe_load(data_noeng["recipe"]))
        assert parsed_noeng.harness == "pi"
        # Case C: Linux CPU-only host hitting hardware_recipe_refusal with engine installed.
        monkeypatch.setattr("actuator.engine.unavailable", lambda _eng=None: None)
        monkeypatch.setattr(
            "actuator.recipes.hardware.detect",
            lambda: Machine(kind="cpu"),
        )
        resp_hw = client.post("/v0/train/preview", json=body, headers=AUTH)
        assert resp_hw.status_code == 200
        data_hw = resp_hw.json()
        hw_blocked = data_hw["refused"] is not None or (
            isinstance(data_hw.get("compatibility"), dict)
            and data_hw["compatibility"].get("ok") is False
        )
        assert hw_blocked, data_hw
        assert isinstance(data_hw["recipe"], str) and "steps:" in data_hw["recipe"]
        parsed_hw = parse_pipeline_recipe(yaml.safe_load(data_hw["recipe"]))
        assert parsed_hw.harness == "pi"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. readiness.py & jobs.py (MLX, CPU-only, offline reflection, expert locks)
# ---------------------------------------------------------------------------


def test_readiness_mlx_cpu_and_offline_reflection(monkeypatch: pytest.MonkeyPatch) -> None:
    # 4a. Apple Silicon MLX harness adapter needs NO Docker / Linux container readiness.
    mlx_doc = yaml.safe_load(
        Path("recipes/catalog/harness/mlx-harness-adapter-mac.yaml").read_text(encoding="utf-8")
    )
    assert server_readiness.pipeline_needs(mlx_doc) is None
    assert server_readiness.readiness(server_readiness.pipeline_needs(mlx_doc)) is None

    # 4b. CPU-only company_brain & static task_synth are frozen and need NO readiness checks.
    brain_doc = yaml.safe_load(
        Path("recipes/catalog/harness/company-brain-safe-split.yaml").read_text(encoding="utf-8")
    )
    synth_doc = yaml.safe_load(
        Path("recipes/catalog/harness/trace-to-tasks-synth.yaml").read_text(encoding="utf-8")
    )
    assert server_readiness.frozen_pipeline(brain_doc) is True
    assert server_readiness.frozen_pipeline(synth_doc) is True
    assert server_readiness.pipeline_needs(brain_doc) is None
    assert server_readiness.pipeline_needs(synth_doc) is None

    # 4c. task_synth with verify_mode=docker IS Docker-gated; super_adapter tune_weights_on_dev too.
    synth_docker = {
        "steps": [{"id": "s", "kind": "task_synth", "config": {"traces": "t.jsonl", "verify_mode": "docker"}}]
    }
    needs_docker = server_readiness.pipeline_needs(synth_docker)
    assert needs_docker is not None
    assert needs_docker.tasks is True and needs_docker.docker is True

    soup_tuned = {
        "steps": [{"id": "mix", "kind": "super_adapter", "config": {"tune_weights_on_dev": True}}]
    }
    needs_soup = server_readiness.pipeline_needs(soup_tuned)
    assert needs_soup is not None and needs_soup.tasks is True and needs_soup.docker is True

    # 4d. Offline skillopt_sleep & trace_repair check reflection creds WITHOUT triggering Linux/Docker!
    monkeypatch.setattr(
        "actuator.harness.contracts.container_runs_refusal",
        lambda: "Agent tasks run inside Docker containers on Linux.",
    )
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ACTUATOR_REFLECTION_MODEL", raising=False)

    sleep_doc = yaml.safe_load(
        Path("recipes/catalog/harness/sleep-skillopt-offline.yaml").read_text(encoding="utf-8")
    )
    sleep_needs = server_readiness.pipeline_needs(sleep_doc)
    assert sleep_needs is not None
    assert sleep_needs.tasks is False and sleep_needs.docker is False
    assert sleep_needs.frozen is True
    items_missing_key = server_readiness.readiness(sleep_needs)
    assert items_missing_key is not None
    assert [i["code"] for i in items_missing_key] == ["reflection_key_missing"]

    # Local Ollama reflection model needs no API key -> ready [] even on macOS!
    sleep_ollama = {
        "steps": [
            {
                "id": "sleep",
                "kind": "skillopt_sleep",
                "config": {"traces": "t.jsonl", "reflection_model": "ollama/qwen3:8b"},
            }
        ]
    }
    assert server_readiness.readiness(server_readiness.pipeline_needs(sleep_ollama)) == []

    # trace_repair + trace_sft (non-frozen, non-container) checks reflection creds on macOS too!
    repair_doc = yaml.safe_load(
        Path("recipes/catalog/harness/proxy-trace-repair.yaml").read_text(encoding="utf-8")
    )
    repair_needs = server_readiness.pipeline_needs(repair_doc)
    assert repair_needs is not None
    assert repair_needs.tasks is False and repair_needs.docker is False
    assert repair_needs.frozen is False
    repair_items = server_readiness.readiness(repair_needs)
    assert repair_items is not None
    assert [i["code"] for i in repair_items] == ["reflection_key_missing"]


def test_jobs_per_step_engine_needed_and_expert_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_settings(tmp_path, monkeypatch)

    # 4e. Per-step engine_needed("recipe", ...)
    brain_text = Path("recipes/catalog/harness/company-brain-safe-split.yaml").read_text(encoding="utf-8")
    sleep_text = Path("recipes/catalog/harness/sleep-skillopt-offline.yaml").read_text(encoding="utf-8")
    synth_text = Path("recipes/catalog/harness/trace-to-tasks-synth.yaml").read_text(encoding="utf-8")
    mlx_text = Path("recipes/catalog/harness/mlx-harness-adapter-mac.yaml").read_text(encoding="utf-8")
    sdft_text = Path("recipes/catalog/harness/company-brain-sdft-skald.yaml").read_text(encoding="utf-8")

    assert engine_needed("recipe", {}, brain_text) == (False, None)
    assert engine_needed("recipe", {}, sleep_text) == (False, None)
    assert engine_needed("recipe", {}, synth_text) == (False, None)
    assert engine_needed("recipe", {}, mlx_text) == (True, "mlx")
    assert engine_needed("recipe", {}, sdft_text) == (True, "trl")

    # 4f. Expert-lock security parity on steps: pipelines (abliterate & trim_vocab).
    ablit_yaml = yaml.safe_dump(
        {
            "model": "Qwen/Qwen3-4B",
            "steps": [{"id": "surg", "kind": "abliterate", "config": {}}],
        }
    )
    vocab_recipe_yaml = yaml.safe_dump(
        {
            "model": "Qwen/Qwen3-4B",
            "steps": [
                {
                    "id": "train_sft",
                    "kind": "sft",
                    "recipe": {
                        "transform": {"kind": "sft", "dataset": "example:tiny-sft"},
                        "export": {"trim_vocab": "english"},
                    },
                }
            ],
        }
    )
    vocab_cfg_yaml = yaml.safe_dump(
        {
            "model": "Qwen/Qwen3-4B",
            "steps": [{"id": "exp", "kind": "export", "config": {"trim_vocab": True}}],
        }
    )

    assert _pipeline_uses_abliteration(None, ablit_yaml) is True
    assert _doc_requests_vocab_trim(yaml.safe_load(vocab_recipe_yaml)) is True
    assert _doc_requests_vocab_trim(yaml.safe_load(vocab_cfg_yaml)) is True

    store = JobStore(tmp_path / "jobs")
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
        r_ablit = client.post(
            "/v0/jobs",
            json={"kind": "recipe", "source_text": ablit_yaml},
            headers=AUTH,
        )
        assert r_ablit.status_code == 400
        assert r_ablit.json()["error"]["code"] == "abliteration_locked"

        for bad_vocab in (vocab_recipe_yaml, vocab_cfg_yaml):
            r_vocab = client.post(
                "/v0/jobs",
                json={"kind": "recipe", "source_text": bad_vocab},
                headers=AUTH,
            )
            assert r_vocab.status_code == 400
            assert r_vocab.json()["error"]["code"] == "vocab_trim_locked"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 5. verify_harness_bundle security hardening
# ---------------------------------------------------------------------------


def test_verify_harness_bundle_rejects_traversal_symlinks_and_extra_files(tmp_path: Path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret-data\n", encoding="utf-8")

    # 5a. Baseline valid bundle passes.
    valid_run = tmp_path / "valid_run"
    bundle_dir = _make_verified_bundle_run(valid_run)
    ok, problems = verify_harness_bundle(bundle_dir)
    assert ok is True and problems == []

    # 5b. Extra unmanifested file inside bundle is rejected.
    extra_file = bundle_dir / "sneaky_extra.txt"
    extra_file.write_text("unmanifested\n", encoding="utf-8")
    ok_extra, probs_extra = verify_harness_bundle(bundle_dir)
    assert ok_extra is False
    assert any("Unmanifested extra file" in p for p in probs_extra)
    extra_file.unlink()
    assert verify_harness_bundle(bundle_dir)[0] is True

    # 5c. Symlink inside bundle (even if recorded in manifest with matching sha256!) is rejected.
    sym_run = tmp_path / "sym_run"
    sym_bundle = _make_verified_bundle_run(sym_run)
    sym_path = sym_bundle / "verifiers" / "linked.txt"
    os.symlink(outside, sym_path)
    manifest_path = sym_bundle / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["verifiers/linked.txt"] = {
        "sha256": hashlib.sha256(outside.read_bytes()).hexdigest(),
        "bytes": outside.stat().st_size,
    }
    manifest["bundle_sha256"] = hashlib.sha256(
        json.dumps(manifest["files"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    ok_sym, probs_sym = verify_harness_bundle(sym_bundle)
    assert ok_sym is False
    assert any("Symlink" in p for p in probs_sym)

    # 5d. Manifest path with `..` traversal is rejected.
    trav_run = tmp_path / "trav_run"
    trav_bundle = _make_verified_bundle_run(trav_run)
    t_manifest_path = trav_bundle / "bundle_manifest.json"
    t_manifest = json.loads(t_manifest_path.read_text(encoding="utf-8"))
    t_manifest["files"]["../secret.txt"] = {
        "sha256": hashlib.sha256(outside.read_bytes()).hexdigest(),
        "bytes": outside.stat().st_size,
    }
    t_manifest["bundle_sha256"] = hashlib.sha256(
        json.dumps(t_manifest["files"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    t_manifest_path.write_text(json.dumps(t_manifest, indent=2, sort_keys=True), encoding="utf-8")
    ok_trav, probs_trav = verify_harness_bundle(trav_bundle)
    assert ok_trav is False
    assert any("Path traversal" in p for p in probs_trav)

    # 5e. Manifest path with absolute path is rejected.
    abs_run = tmp_path / "abs_run"
    abs_bundle = _make_verified_bundle_run(abs_run)
    a_manifest_path = abs_bundle / "bundle_manifest.json"
    a_manifest = json.loads(a_manifest_path.read_text(encoding="utf-8"))
    a_manifest["files"][str(outside)] = {
        "sha256": hashlib.sha256(outside.read_bytes()).hexdigest(),
        "bytes": outside.stat().st_size,
    }
    a_manifest["bundle_sha256"] = hashlib.sha256(
        json.dumps(a_manifest["files"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    a_manifest_path.write_text(json.dumps(a_manifest, indent=2, sort_keys=True), encoding="utf-8")
    ok_abs, probs_abs = verify_harness_bundle(abs_bundle)
    assert ok_abs is False
    assert any("Absolute path" in p for p in probs_abs)
    # 5f. Symlink parent directory inside bundle is rejected.
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "payload.txt").write_text("escaped\n", encoding="utf-8")
    pdir_run = tmp_path / "pdir_run"
    pdir_bundle = _make_verified_bundle_run(pdir_run)
    os.symlink(outside_dir, pdir_bundle / "linked_dir", target_is_directory=True)
    p_manifest_path = pdir_bundle / "bundle_manifest.json"
    p_manifest = json.loads(p_manifest_path.read_text(encoding="utf-8"))
    p_manifest["files"]["linked_dir/payload.txt"] = {
        "sha256": hashlib.sha256((outside_dir / "payload.txt").read_bytes()).hexdigest(),
        "bytes": (outside_dir / "payload.txt").stat().st_size,
    }
    p_manifest["bundle_sha256"] = hashlib.sha256(
        json.dumps(p_manifest["files"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    p_manifest_path.write_text(json.dumps(p_manifest, indent=2, sort_keys=True), encoding="utf-8")
    ok_pdir, probs_pdir = verify_harness_bundle(pdir_bundle)
    assert ok_pdir is False
    assert any("Symlink" in p for p in probs_pdir)


# ---------------------------------------------------------------------------
# 6. Verified Bundle & Harness-Patch .zip download + files manifest exposure
# ---------------------------------------------------------------------------


def test_verified_bundle_and_patch_download_and_tamper_refusal(tmp_path: Path) -> None:
    jobs_root = tmp_path / "jobs"

    # 6a. Verified bundle run.
    bundle_report = jobs_root / "run-bundle-ok"
    _make_verified_bundle_run(bundle_report)
    id_bundle_ok = _register_finished_job(jobs_root, kind="recipe", report_dir=bundle_report)

    # 6b. Verified standalone harness_patch run.
    patch_report = jobs_root / "run-patch-ok"
    _make_verified_patch_run(patch_report)
    id_patch_ok = _register_finished_job(jobs_root, kind="recipe", report_dir=patch_report)

    # 6c. Held-back (ship_gate.blocks_export=True) bundle run.
    held_report = jobs_root / "run-bundle-held"
    _make_verified_bundle_run(held_report, blocks_export=True)
    id_bundle_held = _register_finished_job(jobs_root, kind="recipe", report_dir=held_report)

    # 6d. Tampered bundle run (extra unmanifested file added after sealing).
    tampered_report = jobs_root / "run-bundle-tampered"
    tampered_bundle = _make_verified_bundle_run(tampered_report)
    (tampered_bundle / "injected.bin").write_bytes(b"evil")
    id_bundle_tampered = _register_finished_job(jobs_root, kind="recipe", report_dir=tampered_report)

    # 6e. Tampered receipt run (receipt.json modified without matching digest).
    bad_receipt_report = jobs_root / "run-bad-receipt"
    _make_verified_bundle_run(bad_receipt_report)
    (bad_receipt_report / "receipt.json").write_text('{"tampered": true}\n', encoding="utf-8")
    id_bad_receipt = _register_finished_job(jobs_root, kind="recipe", report_dir=bad_receipt_report)

    # 6f. Tampered standalone harness_patch (evidence file mutated after sealing).
    bad_patch_report = jobs_root / "run-bad-patch"
    bad_patch_dir = _make_verified_patch_run(bad_patch_report)
    (bad_patch_dir / "skills" / "tip.md").write_text("# Tampered!\n", encoding="utf-8")
    id_bad_patch = _register_finished_job(jobs_root, kind="recipe", report_dir=bad_patch_report)

    # 6g. Standalone harness_patch containing a symlink is refused with HTTP 400.
    sym_patch_report = jobs_root / "run-sym-patch"
    sym_patch_dir = _make_verified_patch_run(sym_patch_report)
    secret_outside = tmp_path / "outside-secret.txt"
    secret_outside.write_text("do-not-leak\n", encoding="utf-8")
    os.symlink(secret_outside, sym_patch_dir / "escape.txt")
    id_sym_patch = _register_finished_job(jobs_root, kind="recipe", report_dir=sym_patch_report)

    # Verify harness_artifact_info exposes sorted `files` for both bundle and harness_patch.
    info_b = harness_artifact_info(bundle_report, verified_ok=True, receipt_artifact_kind="bundle")
    assert info_b is not None and info_b["verified"] is True
    paths_b = [f["path"] for f in info_b["files"]]
    assert paths_b == sorted(paths_b)
    assert "adapter/adapter_config.json" in paths_b
    assert "harness_patch/patch.diff" in paths_b
    assert all(len(f["sha256"]) == 64 and f["size_bytes"] >= 0 for f in info_b["files"])

    info_p = harness_artifact_info(
        patch_report, verified_ok=True, receipt_artifact_kind="harness_patch"
    )
    assert info_p is not None and info_p["verified"] is True
    paths_p = [f["path"] for f in info_p["files"]]
    assert paths_p == sorted(paths_p)
    assert "skills/tip.md" in paths_p

    store = JobStore(jobs_root)
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)

        # Export options endpoint surfaces `harness_artifact.files`.
        opt_resp = client.get(f"/v0/jobs/{id_bundle_ok}/export/options", headers=AUTH)
        assert opt_resp.status_code == 200
        opt_data = opt_resp.json()
        assert opt_data["state"] == "ready"
        assert opt_data["harness_artifact"]["files"] == info_b["files"]

        # Verified bundle ticket + single-use zip download.
        t_resp = client.post(f"/v0/jobs/{id_bundle_ok}/artifact/ticket", headers=AUTH)
        assert t_resp.status_code == 200
        t_data = t_resp.json()
        assert t_data["name"] == f"{id_bundle_ok}-bundle.zip"
        dl_resp = client.get(t_data["url"])
        assert dl_resp.status_code == 200
        assert dl_resp.headers["content-type"] == "application/zip"
        assert f'filename="{id_bundle_ok}-bundle.zip"' in dl_resp.headers["content-disposition"]
        with zipfile.ZipFile(io.BytesIO(dl_resp.content)) as zf:
            names = set(zf.namelist())
            assert f"{id_bundle_ok}-bundle/bundle_manifest.json" in names
            assert f"{id_bundle_ok}-bundle/adapter/adapter_config.json" in names
            assert f"{id_bundle_ok}-bundle/harness_patch/patch.diff" in names
        # Ticket is single-use.
        assert client.get(t_data["url"]).status_code == 401

        # Verified standalone harness_patch ticket + zip download.
        tp_resp = client.post(f"/v0/jobs/{id_patch_ok}/artifact/ticket", headers=AUTH)
        assert tp_resp.status_code == 200
        tp_data = tp_resp.json()
        assert tp_data["name"] == f"{id_patch_ok}-harness-patch.zip"
        dlp_resp = client.get(tp_data["url"])
        assert dlp_resp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(dlp_resp.content)) as zf:
            assert f"{id_patch_ok}-harness-patch/skills/tip.md" in set(zf.namelist())

        # Held-back, tampered bundle, tampered receipt, tampered patch, and symlink patch ALL refuse with HTTP 400!
        for refused_id in (
            id_bundle_held,
            id_bundle_tampered,
            id_bad_receipt,
            id_bad_patch,
            id_sym_patch,
        ):
            r_t = client.post(f"/v0/jobs/{refused_id}/artifact/ticket", headers=AUTH)
            assert r_t.status_code == 400, (refused_id, r_t.status_code, r_t.text)
            r_g = client.get(f"/v0/jobs/{refused_id}/artifact", headers=AUTH)
            assert r_g.status_code == 400, (refused_id, r_g.status_code, r_g.text)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 7. SSE streams detect pipeline_steps changes & OpenAPI contract parity
# ---------------------------------------------------------------------------


def test_sse_streams_detect_pipeline_steps_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both ``/v0/events`` and ``/v0/jobs/{id}/stream`` emit updates when ``pipeline_steps`` moves
    even while ``progress`` stays unchanged."""
    from actuator.server import api as server_api

    monkeypatch.setattr(server_api, "PROGRESS_SECONDS", 0.05)

    jobs_root = tmp_path / "jobs"
    run_dir = jobs_root / "run-live"
    run_dir.mkdir(parents=True, exist_ok=True)
    steps_file = run_dir / "pipeline_steps.json"
    steps_file.write_text(
        json.dumps([{"step_id": "s1", "kind": "company_brain", "status": "running"}]),
        encoding="utf-8",
    )
    store = JobStore(jobs_root)
    try:
        live_job = Job(
            id="job-live",
            kind="recipe",
            report=str(run_dir),
            source=str(run_dir / "recipe.yaml"),
            command=["actuator", "run", "pipeline.yaml"],
            created_at=EPOCH_TS,
            status="running",
            exit_code=None,
            started_at=EPOCH_TS,
            finished_at=None,
            project="Demo",
            request={"kind": "recipe"},
        )
        with store._lock:
            store._jobs["job-live"] = live_job
        app = create_app(store, token=TOKEN, port=8765)

        class _FakeRequest:
            def __init__(self) -> None:
                self._disconnect = False

            async def is_disconnected(self) -> bool:
                return self._disconnect

        async def _exercise_both_streams() -> None:
            # 7a. Exercise `/v0/events` generator directly.
            events_route = next(r for r in app.routes if getattr(r, "path", None) == "/v0/events")
            req_global = _FakeRequest()
            resp_global = await events_route.endpoint(req_global)
            gen_global = resp_global.body_iterator
            first_chunk = await asyncio.wait_for(gen_global.__anext__(), timeout=2.0)
            assert b"event: connected" in first_chunk

            # Mutate pipeline_steps.json without changing progress!
            steps_file.write_text(
                json.dumps(
                    [
                        {"step_id": "s1", "kind": "company_brain", "status": "ok"},
                        {"step_id": "s2", "kind": "sdft", "status": "running"},
                    ]
                ),
                encoding="utf-8",
            )
            update_chunk = await asyncio.wait_for(gen_global.__anext__(), timeout=2.0)
            assert b"event: job.updated" in update_chunk
            assert b'"step_id": "s2"' in update_chunk
            req_global._disconnect = True
            await gen_global.aclose()

            # 7b. Exercise `/v0/jobs/{job_id}/stream` generator directly.
            job_route = next(
                r for r in app.routes if getattr(r, "path", None) == "/v0/jobs/{job_id}/stream"
            )
            req_job = _FakeRequest()
            resp_job = await job_route.endpoint("job-live", req_job, 0)
            gen_job = resp_job.body_iterator
            first_status = await asyncio.wait_for(gen_job.__anext__(), timeout=2.0)
            assert b"event: status" in first_status

            steps_file.write_text(
                json.dumps(
                    [
                        {"step_id": "s1", "kind": "company_brain", "status": "ok"},
                        {"step_id": "s2", "kind": "sdft", "status": "ok"},
                    ]
                ),
                encoding="utf-8",
            )
            second_status = await asyncio.wait_for(gen_job.__anext__(), timeout=2.0)
            assert b"event: status" in second_status
            assert b'"status": "ok"' in second_status
            req_job._disconnect = True
            await gen_job.aclose()

        asyncio.run(_exercise_both_streams())
    finally:
        store.close()


def test_openapi_yaml_contract_in_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tomllib

    import actuator

    pyproject_ver = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    assert isinstance(pyproject_ver, str) and pyproject_ver
    monkeypatch.setattr(actuator, "version", lambda: pyproject_ver)

    doc = yaml.safe_load(Path("docs/api/job-api-v0.yaml").read_text(encoding="utf-8"))
    store = JobStore(tmp_path / "jobs")
    try:
        live_schema = create_app(store, token=TOKEN, port=8765).openapi()
    finally:
        store.close()
    assert doc == live_schema
    assert doc["info"]["version"] == pyproject_ver
    assert "/v0/pipeline/blocks" in doc["paths"]
    step_enum = doc["components"]["schemas"]["PipelineStep"]["properties"]["status"]["enum"]
    assert "pending" in step_enum
    ha_props = doc["components"]["schemas"]["HarnessArtifact"]["properties"]
    assert {"files", "verified", "archive_sealed", "integrity_problems"} <= set(ha_props)
    hv_props = doc["components"]["schemas"]["HarnessVerdict"]["properties"]
    assert {"effort_frontier", "descriptive_metrics"} <= set(hv_props)
    val_props = doc["components"]["schemas"]["ValidateResponse"]["properties"]
    assert "source_yaml" in val_props


# ---------------------------------------------------------------------------
# 8. Consolidated Pipeline Validation, Security, Integrity, and Resume Tests
# ---------------------------------------------------------------------------


def test_training_step_compile_defaults_and_validate_dry_compile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_compile_pipeline_step_recipe defaults transform.kind for all TRAINING_RECIPE_KINDS
    and POST /v0/validate dry-compiles training steps so missing dataset/reward/budget emit
    per-step incompatible findings while valid placeholder pipelines stay green."""
    from actuator.recipes.pipeline import _compile_pipeline_step_recipe

    monkeypatch.setattr("actuator.harness.contracts.container_runs_refusal", lambda: None)
    monkeypatch.setattr(
        "actuator.recipes.hardware.detect",
        lambda: Machine(
            kind="cuda",
            gpu_memory_gib=(24.0,),
            gpu_ids=("GPU-0",),
            card_memory_gib=(24.0,),
        ),
    )

    # 8a. _compile_pipeline_step_recipe defaults transform.kind even when transform is omitted.
    pipe_sft = parse_pipeline_recipe(
        {
            "model": "Qwen/Qwen3-4B",
            "steps": [
                {
                    "id": "sft_no_transform",
                    "kind": "sft",
                    "config": {"dataset": "example:tiny-sft"},
                    "recipe": {"budget": {"steps": 10}},
                },
                {
                    "id": "dpo_no_transform",
                    "kind": "dpo",
                    "config": {"dataset": "example:tiny-sft"},
                    "recipe": {"budget": {"steps": 10}},
                },
                {
                    "id": "grpo_no_recipe",
                    "kind": "grpo",
                    "config": {"dataset": "env:math-verify", "steps": 10},
                },
                {
                    "id": "ablit_no_recipe",
                    "kind": "abliterate",
                    "config": {},
                },
            ],
        }
    )
    compiled_kinds = [
        _compile_pipeline_step_recipe(pipe_sft, s, parent_out=tmp_path).transform.kind
        for s in pipe_sft.enabled_steps()
    ]
    assert compiled_kinds == ["sft", "dpo", "grpo", "abliterate"]

    store = JobStore(tmp_path / "jobs")
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)

        # 8b. Adding an sft step without dataset/budget fails dry-compile per-step BEFORE Start!
        incomplete_sft = yaml.safe_dump(
            {
                "model": "Qwen/Qwen3-4B",
                "steps": [{"id": "train_sft", "kind": "sft", "config": {}}],
            }
        )
        r_bad = client.post("/v0/validate", json={"source_text": incomplete_sft}, headers=AUTH)
        assert r_bad.status_code == 200
        d_bad = r_bad.json()
        assert d_bad["ok"] is False
        recipe_findings = [
            f
            for f in d_bad["compatibility"]["findings"]
            if f["code"] == "invalid_step_recipe" and f["stage_ids"] == ["train_sft"]
        ]
        assert len(recipe_findings) >= 1

        # 8c. Valid company_brain -> sft using $company_brain validates GREEN!
        valid_cb_sft = yaml.safe_dump(
            {
                "model": "Qwen/Qwen3-4B",
                "acl_scope": "org:public",
                "steps": [
                    {
                        "id": "brain",
                        "kind": "company_brain",
                        "config": {
                            "source": "./examples/company_brain/sample-docs.jsonl",
                            "mode": "brightendata",
                            "target_acl_scope": "org:public",
                        },
                    },
                    {
                        "id": "train_sft",
                        "kind": "sft",
                        "config": {"dataset": "$company_brain"},
                        "recipe": {"transform": {"kind": "sft"}, "budget": {"steps": 10}},
                    },
                ],
            },
            sort_keys=False,
        )
        r_ok = client.post("/v0/validate", json={"source_text": valid_cb_sft}, headers=AUTH)
        assert r_ok.status_code == 200
        assert r_ok.json()["ok"] is True

        # 8d. Every shipped catalog steps: recipe has ZERO invalid_step_recipe findings.
        for cat_path in sorted(Path("recipes/catalog/harness").glob("*.yaml")):
            r_cat = client.post(
                "/v0/validate", json={"source_path": str(cat_path)}, headers=AUTH
            )
            assert r_cat.status_code == 200, cat_path
            d_cat = r_cat.json()
            assert d_cat["source_yaml"] == cat_path.read_text(encoding="utf-8")
            bad_compile = [
                f
                for f in (d_cat.get("compatibility") or {}).get("findings", ())
                if f["code"] == "invalid_step_recipe"
            ]
            assert bad_compile == [], (cat_path.name, bad_compile)
    finally:
        store.close()


def test_harness_patch_promotion_per_file_sha256_symlink_and_unsealed_refusal(
    tmp_path: Path,
) -> None:
    """Promoted harness_patch resolves safe in-root symlinks, refuses escaping symlinks,
    records per-file SHA-256 digests in manifest.json, detects post-run edits and extra
    unmanifested files, and refuses unsealed patches that lack per-file digests."""
    from actuator.harness.contracts import HarnessSurface
    from actuator.harness.refine import SemanticFloorViolation, _atomic_promote_patch
    from actuator.harness.skillopt_sleep import _atomic_promote_patch as _promote_sleep_patch
    from actuator.server.summary import verify_harness_patch_dir

    # 8a. Safe in-surface symlink is dereferenced to a regular file; manifest.json seals all files.
    editable = tmp_path / "editable_ok"
    (editable / "skills").mkdir(parents=True)
    (editable / "system_prompt.md").write_text("Base prompt.\n", encoding="utf-8")
    (editable / "skills" / "real.md").write_text("# Real skill\n", encoding="utf-8")
    os.symlink("real.md", editable / "skills" / "alias.md")

    surface = HarnessSurface(
        editable_root=editable,
        allowlisted_paths=("system_prompt.md", "skills"),
    )
    run_dir = tmp_path / "jobs" / "promoted-run"
    promoted = _atomic_promote_patch(
        out_dir=run_dir,
        surface=surface,
        candidate_files={"system_prompt.md": "Improved prompt.\n"},
        changed_files=("system_prompt.md",),
        diff_text="--- a/system_prompt.md\n+++ b/system_prompt.md\n+Improved prompt.\n",
        metadata={"patch_id": "p1", "engine": "gepa"},
    )
    assert not (promoted / "skills" / "alias.md").is_symlink()
    assert (promoted / "skills" / "alias.md").is_file()
    manifest = json.loads((promoted / "manifest.json").read_text(encoding="utf-8"))
    assert {"patch.diff", "skills/alias.md", "skills/real.md", "system_prompt.md"} == set(
        manifest["files"]
    )

    # Seal ONLY harness_patch/manifest.json in receipt.json (matching run_pipeline_recipe).
    gate = GateVerdict(
        status="passed",
        certified=True,
        blocks_export=False,
        reason="Passed.",
        checks=(),
        tolerance=0.0,
        alpha=0.05,
        strict_gate=False,
        verdict="improved",
    )
    ev_base = bundle_for(
        "the untouched model's measurement",
        root=run_dir,
        artifacts=[promoted / "manifest.json"],
        comparison={"test_reads": 1},
    )
    ev = bundle_for(
        "the ship-gate verdict",
        root=run_dir,
        artifacts=[promoted / "manifest.json"],
        comparison={"status": "passed", "artifact_kind": "harness_patch"},
    )
    write_receipt(
        run_dir,
        build_receipt(
            recipe=_recipe_proxy("p1", "harness_refine"),
            config={"steps": [{"id": "refine", "kind": "harness_refine"}]},
            outcomes=(),
            gate=gate,
            stages=[],
            evidence=(ev_base, ev),
            export={"performed": True, "blocked": False, "mode": "harness_patch"},
            artifact_kind="harness_patch",
        ),
    )

    ok_clean, probs_clean, files_clean = verify_harness_patch_dir(run_dir, promoted)
    assert ok_clean is True and probs_clean == []
    assert any(f["path"] == "system_prompt.md" for f in files_clean)

    # Mutating system_prompt.md after promotion MUST fail verification!
    (promoted / "system_prompt.md").write_text("Tampered prompt!\n", encoding="utf-8")
    ok_tamper, probs_tamper, _ = verify_harness_patch_dir(run_dir, promoted)
    assert ok_tamper is False
    assert any("SHA256 mismatch" in p and "system_prompt.md" in p for p in probs_tamper)
    (promoted / "system_prompt.md").write_text("Improved prompt.\n", encoding="utf-8")
    assert verify_harness_patch_dir(run_dir, promoted)[0] is True

    # Dropping an extra unmanifested file MUST fail verification!
    extra = promoted / "unmanifested.txt"
    extra.write_text("sneaky\n", encoding="utf-8")
    ok_extra, probs_extra, _ = verify_harness_patch_dir(run_dir, promoted)
    assert ok_extra is False
    assert any("Unmanifested extra file" in p and "unmanifested.txt" in p for p in probs_extra)
    extra.unlink()

    # Dropping an unsealed sibling patch_metadata.json beside sealed manifest.json MUST fail
    # verification, refuse download 400, and never hijack engine/dev_score_after!
    sibling_meta = promoted / "patch_metadata.json"
    sibling_meta.write_text(
        json.dumps({"engine": "hijacked", "dev_score_after": 0.99}),
        encoding="utf-8",
    )
    ok_sib, probs_sib, _ = verify_harness_patch_dir(run_dir, promoted)
    assert ok_sib is False
    assert any("Unmanifested extra file" in p and "patch_metadata.json" in p for p in probs_sib)
    info_sib = harness_artifact_info(run_dir, verified_ok=True, receipt_artifact_kind="harness_patch")
    assert info_sib is not None
    assert info_sib["verified"] is False
    assert info_sib["engine"] == "gepa"
    assert info_sib["dev_score_after"] is None
    sib_jobs_root = tmp_path / "sibling_jobs"
    sib_id = _register_finished_job(sib_jobs_root, kind="recipe", report_dir=run_dir)
    sib_store = JobStore(sib_jobs_root)
    try:
        sib_client = TestClient(create_app(sib_store, token=TOKEN, port=8765), base_url=LOOPBACK)
        assert sib_client.post(f"/v0/jobs/{sib_id}/artifact/ticket", headers=AUTH).status_code == 400
    finally:
        sib_store.close()
    sibling_meta.unlink()
    assert verify_harness_patch_dir(run_dir, promoted)[0] is True

    # 8b. _promote_sleep_patch also records per-file digests and rejects escaping symlinks.
    sleep_run = tmp_path / "jobs" / "sleep-run"
    sleep_promoted = _promote_sleep_patch(
        out_dir=sleep_run,
        surface=surface,
        candidate_files={"skills/real.md": "# Updated skill\n"},
        changed_files=("skills/real.md",),
        diff_text="--- a/skills/real.md\n+++ b/skills/real.md\n+# Updated skill\n",
        metadata={"patch_id": "s1", "engine": "skillopt"},
    )
    sleep_manifest = json.loads((sleep_promoted / "manifest.json").read_text(encoding="utf-8"))
    assert "skills/real.md" in sleep_manifest["files"] and "patch.diff" in sleep_manifest["files"]

    outside_secret = tmp_path / "secret.txt"
    outside_secret.write_text("do-not-copy\n", encoding="utf-8")
    bad_editable = tmp_path / "editable_escape"
    bad_editable.mkdir()
    os.symlink(outside_secret, bad_editable / "escape.md")
    with pytest.raises(SemanticFloorViolation, match="escapes editable root"):
        _atomic_promote_patch(
            out_dir=tmp_path / "escape_out",
            surface=HarnessSurface(editable_root=bad_editable, allowlisted_paths=("escape.md",)),
            candidate_files={},
            changed_files=(),
            diff_text="",
            metadata={},
        )

    # 8c. Older harness_patch without per-file SHA-256 digests stays visible (verified=True,
    # archive_sealed=False, preserves outcome/verdict/diff, empty sha256 on files) while .zip
    # archive download is refused with HTTP 400!
    jobs_root = tmp_path / "unsealed_jobs"
    older_run = jobs_root / "unsealed-patch"
    older_patch = older_run / "harness_patch"
    older_patch.mkdir(parents=True)
    (older_patch / "system_prompt.md").write_text("Unsealed prompt.\n", encoding="utf-8")
    (older_patch / "patch.diff").write_text("+Unsealed prompt.\n", encoding="utf-8")
    (older_patch / "manifest.json").write_text(
        json.dumps({"patch_id": "unsealed", "engine": "gepa", "changed_files": ["system_prompt.md"]}),
        encoding="utf-8",
    )
    ev_old_base = bundle_for(
        "the untouched model's measurement",
        root=older_run,
        artifacts=[older_patch / "manifest.json"],
        comparison={"test_reads": 1},
    )
    ev_old = bundle_for(
        "the ship-gate verdict",
        root=older_run,
        artifacts=[older_patch / "manifest.json"],
        comparison={"status": "passed", "artifact_kind": "harness_patch"},
    )
    sample_verdict = {
        "primary_metric": "avg@1",
        "k_attempts": 1,
        "n_test": 10,
        "unique_task_ids": 10,
        "infra_errors": 0,
        "base_avg_at_k": 0.4,
        "candidate_avg_at_k": 0.8,
        "delta_avg_at_k": 0.4,
        "ci_95_low": 0.1,
        "ci_95_high": 0.7,
        "p_value": 0.01,
        "verdict": "improved",
        "test_reads": 1,
    }
    write_receipt(
        older_run,
        build_receipt(
            recipe=_recipe_proxy("unsealed", "harness_refine"),
            config={"steps": [{"id": "refine", "kind": "harness_refine"}]},
            outcomes=(),
            gate=gate,
            stages=[],
            evidence=(ev_old_base, ev_old),
            export={"performed": True, "blocked": False, "mode": "harness_patch"},
            artifact_kind="harness_patch",
            harness_verdict=sample_verdict,
        ),
    )
    older_id = _register_finished_job(jobs_root, kind="recipe", report_dir=older_run)
    store = JobStore(jobs_root)
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
        job_doc = client.get(f"/v0/jobs/{older_id}", headers=AUTH).json()
        assert job_doc["outcome"] != "unverified"
        assert job_doc["harness_verdict"] is not None
        assert job_doc["harness_verdict"]["verdict"] == "improved"

        opt = client.get(f"/v0/jobs/{older_id}/export/options", headers=AUTH).json()
        assert opt["state"] == "ready"
        art = opt["harness_artifact"]
        assert art["verified"] is True
        assert art["archive_sealed"] is False
        assert art["integrity_problems"] == []
        assert art["diff_text"] == "+Unsealed prompt.\n"
        assert len(art["files"]) >= 2
        assert all(f["sha256"] == "" for f in art["files"])

        t_unsealed = client.post(f"/v0/jobs/{older_id}/artifact/ticket", headers=AUTH)
        assert t_unsealed.status_code == 400
        assert "without per-file SHA-256 digests" in t_unsealed.text
        g_unsealed = client.get(f"/v0/jobs/{older_id}/artifact", headers=AUTH)
        assert g_unsealed.status_code == 400
    finally:
        store.close()


def test_advisory_regressed_allows_download_and_tampered_bundle_stays_reachable(
    tmp_path: Path,
) -> None:
    """Advisory regression (status=regressed, blocks_export=False) allows export/options AND .zip
    download; strict regression blocks both; symlinked or manifest-less bundle/ is detected by
    summary.py, keeps artifact_kind set, returns harness_artifact with verified=False and
    integrity_problems, and refuses download with HTTP 400."""
    jobs_root = tmp_path / "jobs"

    # Advisory regressed bundle run.
    adv_run = jobs_root / "advisory-regressed"
    _make_verified_bundle_run(adv_run, blocks_export=False)
    rec_path = adv_run / "receipt.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    rec["ship_gate"]["status"] = "regressed"
    rec["ship_gate"]["blocks_export"] = False
    rec["export"]["blocked"] = False
    # Re-write receipt cleanly with matching evidence via build_receipt.
    adv_gate = GateVerdict(
        status="regressed",
        certified=False,
        blocks_export=False,
        reason="Advisory regression — export proceeds.",
        checks=(),
        tolerance=0.0,
        alpha=0.05,
        strict_gate=False,
        verdict="regressed",
    )
    adv_ev = bundle_for(
        "the ship-gate verdict",
        root=adv_run,
        artifacts=[adv_run / "bundle" / "verifiers" / "manifest.json"],
        comparison={"status": "regressed", "artifact_kind": "bundle"},
    )
    write_receipt(
        adv_run,
        build_receipt(
            recipe=_recipe_proxy("adv-reg", "bundle"),
            config={"steps": [{"id": "bundle", "kind": "bundle"}]},
            outcomes=(),
            gate=adv_gate,
            stages=[],
            evidence=(adv_ev,),
            export={"performed": True, "blocked": False, "mode": "bundle"},
            artifact_kind="bundle",
        ),
    )
    adv_id = _register_finished_job(jobs_root, kind="recipe", report_dir=adv_run)

    # Manifest-less bundle/ run.
    noman_run = jobs_root / "no-manifest-bundle"
    noman_bundle = _make_verified_bundle_run(noman_run)
    (noman_bundle / "bundle_manifest.json").unlink()
    noman_id = _register_finished_job(jobs_root, kind="recipe", report_dir=noman_run)

    # Symlinked bundle/ run.
    sym_run = jobs_root / "symlink-bundle"
    sym_bundle = _make_verified_bundle_run(sym_run)
    moved_bundle = tmp_path / "outside_bundle"
    sym_bundle.rename(moved_bundle)
    os.symlink(moved_bundle, sym_bundle, target_is_directory=True)
    sym_id = _register_finished_job(jobs_root, kind="recipe", report_dir=sym_run)

    store = JobStore(jobs_root)
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)

        # Advisory regressed allows BOTH export/options and .zip download!
        adv_opt = client.get(f"/v0/jobs/{adv_id}/export/options", headers=AUTH)
        assert adv_opt.status_code == 200
        assert adv_opt.json()["state"] == "ready"
        assert adv_opt.json()["harness_artifact"]["verified"] is True
        adv_ticket = client.post(f"/v0/jobs/{adv_id}/artifact/ticket", headers=AUTH)
        assert adv_ticket.status_code == 200
        adv_dl = client.get(adv_ticket.json()["url"])
        assert adv_dl.status_code == 200 and adv_dl.headers["content-type"] == "application/zip"

        # Manifest-less and symlinked bundles BOTH report unverified + expose harness_artifact +
        # keep artifact_kind populated on JobSummary + refuse download with HTTP 400!
        for tampered_id in (noman_id, sym_id):
            job_sum = client.get(f"/v0/jobs/{tampered_id}", headers=AUTH).json()
            assert job_sum["outcome"] == "unverified"
            assert job_sum["artifact_kind"] == "bundle"

            t_opt = client.get(f"/v0/jobs/{tampered_id}/export/options", headers=AUTH).json()
            assert t_opt["state"] == "unverified"
            assert t_opt["harness_artifact"] is not None
            assert t_opt["harness_artifact"]["verified"] is False
            assert len(t_opt["harness_artifact"]["integrity_problems"]) >= 1

            assert client.post(f"/v0/jobs/{tampered_id}/artifact/ticket", headers=AUTH).status_code == 400
    finally:
        store.close()


def test_block_defaults_valid_suggested_order_null_run_report_and_schema_findings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify valid defaults for acl_filter/lora_soup/super_adapter, suggested_order=None on
    already-valid pipelines, preserved run:/report: keys, per-step invalid_step_spec findings on
    schema errors, bounded source_yaml return, and recipe.toml lock enforcement on resume."""
    monkeypatch.setattr("actuator.harness.contracts.container_runs_refusal", lambda: None)
    monkeypatch.setattr(
        "actuator.recipes.hardware.detect",
        lambda: Machine(
            kind="cuda",
            gpu_memory_gib=(24.0,),
            gpu_ids=("GPU-0",),
            card_memory_gib=(24.0,),
        ),
    )

    store = JobStore(tmp_path / "jobs")
    try:
        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)

        # 1. Valid backend defaults for acl_filter, lora_soup, super_adapter.
        blocks = {b["kind"]: b for b in client.get("/v0/pipeline/blocks", headers=AUTH).json()["blocks"]}
        assert blocks["acl_filter"]["default_config"] == {"target_acl_scope": "org", "mode": "brightendata"}
        assert blocks["lora_soup"]["default_config"] == {"method": "cat"}
        assert "linear" not in blocks["lora_soup"]["description"].lower()
        assert blocks["super_adapter"]["default_config"] == {"method": "cat", "tune_weights_on_dev": False}

        for kind in ("acl_filter", "lora_soup", "super_adapter"):
            y = yaml.safe_dump(
                {
                    "model": "Qwen/Qwen3-4B",
                    "steps": [{"id": f"my_{kind}", "kind": kind, "config": blocks[kind]["default_config"]}],
                }
            )
            res = client.post("/v0/validate", json={"source_text": y}, headers=AUTH).json()
            assert res["ok"] is True, (kind, res)

        # 2. Already-valid pipelines return suggested_order=None!
        for valid_steps in (
            [
                {"id": "brain", "kind": "company_brain", "config": {"mode": "brightendata", "target_acl_scope": "org:public"}},
                {"id": "synth", "kind": "task_synth", "config": {"traces": "t.jsonl", "verify_mode": "static"}},
            ],
            [
                {"id": "train_sft", "kind": "sft", "config": {"dataset": "example:tiny-sft"}, "recipe": {"transform": {"kind": "sft"}, "budget": {"steps": 10}}},
                {"id": "repair", "kind": "trace_repair", "config": {"traces": "t.jsonl"}},
            ],
            [
                {"id": "exp", "kind": "export", "config": {"format": "adapter"}},
                {"id": "ev", "kind": "eval_harness", "config": {"harness": "pi", "sandbox": "docker"}},
                {"id": "pack", "kind": "bundle", "config": {"format": "bundle"}},
            ],
        ):
            doc_y = yaml.safe_dump({"model": "Qwen/Qwen3-4B", "steps": valid_steps}, sort_keys=False)
            d_val = client.post("/v0/validate", json={"source_text": doc_y}, headers=AUTH).json()
            assert d_val["suggested_order"] is None, (valid_steps, d_val["suggested_order"])

        # 3. Preserves run: (id, seed) and report: string in pipeline payload.
        with_run_report = yaml.safe_dump(
            {
                "run": {"id": "custom-id", "seed": 7},
                "model": "Qwen/Qwen3-4B",
                "acl_scope": "org:public",
                "report": "runs/custom-out/",
                "steps": [
                    {"id": "brain", "kind": "company_brain", "config": {"mode": "brightendata", "target_acl_scope": "org:public"}}
                ],
            },
            sort_keys=False,
        )
        d_rr = client.post("/v0/validate", json={"source_text": with_run_report}, headers=AUTH).json()
        assert d_rr["ok"] is True
        assert d_rr["pipeline"]["run"] == {"id": "custom-id", "seed": 7}
        assert d_rr["pipeline"]["report"] == "runs/custom-out/"

        # 4. Schema ValidationError on steps: emits per-step invalid_step_spec findings!
        bad_schema = yaml.safe_dump(
            {
                "model": "Qwen/Qwen3-4B",
                "steps": [
                    {"id": "bad_acl", "kind": "acl_filter", "config": {"unknown_key_xyz": True}}
                ],
            }
        )
        d_sch = client.post("/v0/validate", json={"source_text": bad_schema}, headers=AUTH).json()
        assert d_sch["ok"] is False
        assert d_sch["compatibility"] is not None
        spec_findings = [
            f
            for f in d_sch["compatibility"]["findings"]
            if f["code"] == "invalid_step_spec" and f["stage_ids"] == ["bad_acl"]
        ]
        assert len(spec_findings) >= 1

        # 5. Built-in catalog source_path returns bounded source_yaml, while ANY path outside
        # the built-in recipe catalog (non-mapping secret OR YAML mapping) returns source_yaml=None!
        for cat_rel in (
            Path("recipes/catalog/sft/qwen3-4b-qlora.yaml"),
            Path("recipes/catalog/harness/company-brain-safe-split.yaml"),
        ):
            if cat_rel.is_file():
                d_cat = client.post(
                    "/v0/validate", json={"source_path": str(cat_rel)}, headers=AUTH
                ).json()
                assert d_cat["source_yaml"] == cat_rel.read_text(encoding="utf-8")

        secret_plain = tmp_path / "secret_env.txt"
        secret_plain.write_text("SECRET_API_KEY=sk-top-secret-12345\n", encoding="utf-8")
        d_sec_plain = client.post(
            "/v0/validate", json={"source_path": str(secret_plain)}, headers=AUTH
        ).json()
        assert d_sec_plain["source_yaml"] is None
        assert "sk-top-secret-12345" not in json.dumps(d_sec_plain)

        secret_yaml = tmp_path / "external_recipe.yaml"
        secret_yaml.write_text(
            "model: Qwen/Qwen3-4B\nsteps:\n  - id: b\n    kind: company_brain\n",
            encoding="utf-8",
        )
        d_sec_yaml = client.post(
            "/v0/validate", json={"source_path": str(secret_yaml)}, headers=AUTH
        ).json()
        assert d_sec_yaml["source_yaml"] is None

        # Non-catalog YAML syntax error must not echo raw secret lines (e.g. INI credentials).
        secret_ini = tmp_path / "aws_creds.ini"
        secret_ini.write_text(
            "[default]\naws_access_key_id = AKIASECRETKEYVALUE:bad:yaml\n",
            encoding="utf-8",
        )
        r_ini = client.post("/v0/validate", json={"source_path": str(secret_ini)}, headers=AUTH)
        assert r_ini.status_code == 400
        assert "AKIASECRETKEYVALUE" not in r_ini.text

        # Pasted recipe job (`<store.root>/<job_id>/source.yaml`) stays readable via job-scoped
        # `/v0/jobs/{id}/documents` even when `report` lives in a custom `out` directory, and
        # decoy `report.parent/source.yaml` outside the store is never read.
        pasted_dir = tmp_path / "jobs_pasted"
        custom_out = tmp_path / "custom_out"
        pasted_report = custom_out / "pasted-report"
        pasted_report.mkdir(parents=True, exist_ok=True)
        (custom_out / "source.yaml").write_text("SECRET_DECOY_OUT_DIR=1\n", encoding="utf-8")
        pasted_text = "# user comment\nmodel: Qwen/Qwen3-4B\ntransform:\n  kind: sft\n"
        pasted_job_id = _register_finished_job(
            pasted_dir, kind="recipe", report_dir=pasted_report, status="finished", exit_code=0
        )
        (pasted_dir / pasted_job_id / "source.yaml").write_text(pasted_text, encoding="utf-8")
        store_p = JobStore(pasted_dir)
        try:
            client_p = TestClient(create_app(store_p, token=TOKEN, port=8765), base_url=LOOPBACK)
            r_docs = client_p.get(f"/v0/jobs/{pasted_job_id}/documents", headers=AUTH)
            assert r_docs.status_code == 200
            assert r_docs.json()["recipe"] == pasted_text
            assert "SECRET_DECOY_OUT_DIR" not in r_docs.text
        finally:
            store_p.close()

        # 6. Resume enforces abliteration & vocab-trim locks on recipe.toml!
        _isolate_settings(tmp_path, monkeypatch)
        toml_jobs_root = tmp_path / "jobs_toml"
        toml_run = toml_jobs_root / "toml-ablit"
        toml_run.mkdir(parents=True, exist_ok=True)
        (toml_run / "recipe.toml").write_text(
            'model = "Qwen/Qwen3-4B"\n[transform]\nkind = "abliterate"\n',
            encoding="utf-8",
        )
        toml_job_id = _register_finished_job(
            toml_jobs_root, kind="train", report_dir=toml_run, status="finished", exit_code=1
        )
        monkeypatch.setattr("actuator.cli._main.resume_point", lambda _r: toml_run / "ckpt")
        store2 = JobStore(toml_jobs_root)
        try:
            client2 = TestClient(create_app(store2, token=TOKEN, port=8765), base_url=LOOPBACK)
            r_res = client2.post(
                "/v0/jobs",
                json={"kind": "resume", "job": toml_job_id},
                headers=AUTH,
            )
            assert r_res.status_code == 400
            assert r_res.json()["error"]["code"] == "abliteration_locked"
        finally:
            store2.close()
    finally:
        store.close()

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Tests for Studio Vibe-Corpus, Trace-Corpus ephemeral credential handoff, and specialist describe drafting."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from actuator.recipes.data import ConceptDataSpec
from actuator.server import settings as server_settings
from actuator.server.api import create_app
from actuator.server.describe import draft_vibe_recipe
from actuator.server.jobs import JobStore

TOKEN = "corpus-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
LOOPBACK = "http://127.0.0.1:8765"


def _isolate_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "home" / "data"))
    monkeypatch.setattr(server_settings, "_started", None)
    server_settings.apply(None)


def _make_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[JobStore, TestClient]:
    _isolate_settings(tmp_path, monkeypatch)
    store = JobStore(tmp_path / "jobs")
    client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
    return store, client


def test_vibe_draft_deterministic_and_chat_refinement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /v0/corpus/vibe-draft builds a valid ConceptDataSpec + 0-token plan offline and honors chat refinements."""
    store, client = _make_client(tmp_path, monkeypatch)
    try:
        resp = client.post(
            "/v0/corpus/vibe-draft",
            json={
                "topic": "Customer billing support Q&A",
                "good_criteria": "Accurate, polite, never invent invoice numbers.",
                "examples": [
                    {"input": "Where is invoice #42?", "output": "I cannot see your account; please share the billing email."}
                ],
                "method": "sft",
                "target_rows": 40,
                "heldout_rows": 10,
                "provider": "ollama/qwen3:8b",
            },
            headers=AUTH,
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["draft_source"] == "deterministic"
        assert data["plan"]["counts"] == {"heldout": 10, "train": 40, "total": 50}
        assert data["plan"]["heldout_first"] is True
        spec_doc = yaml.safe_load(data["spec_yaml"])
        spec = ConceptDataSpec(**spec_doc)
        assert spec.count == 40
        assert spec.heldout_count == 10
        assert spec.method == "sft"

        # Multi-turn chat refinement: add edge cases + abstention + strict JSON
        refined_resp = client.post(
            "/v0/corpus/vibe-draft",
            json={
                "topic": "Customer billing support Q&A",
                "chat_history": [
                    {"role": "user", "content": "Add edge cases and include abstention examples with strict JSON"}
                ],
                "method": "sft",
                "target_rows": 30,
                "heldout_rows": 5,
            },
            headers=AUTH,
        )
        assert refined_resp.status_code == 200, refined_resp.text
        refined = refined_resp.json()
        refined_spec = ConceptDataSpec(**yaml.safe_load(refined["spec_yaml"]))
        axis_names = {a.name for a in refined_spec.axes}
        col_names = {c.name for c in refined_spec.columns}
        assert "edge_case" in axis_names
        assert "answerability" in axis_names
        assert "json_valid" in col_names
        assert "edge_case" in refined["assistant_reply"] or "abstention" in refined["assistant_reply"]

        # Decision and router are refused cleanly on vibe-draft and directed to Production Traces.
        for specialist_method in ("decision", "router"):
            sp_resp = client.post(
                "/v0/corpus/vibe-draft",
                json={"topic": f"Test {specialist_method} corpus", "method": specialist_method},
                headers=AUTH,
            )
            assert sp_resp.status_code == 400, sp_resp.text
            assert "production traces" in sp_resp.text.lower() or "/v0/corpus/pull" in sp_resp.text.lower()
    finally:
        store.close()


def test_corpus_preview_mocked_provider_writes_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /v0/corpus/preview generates rows via preview_concept_dataset without writing files."""
    store, client = _make_client(tmp_path, monkeypatch)
    try:
        draft_resp = client.post(
            "/v0/corpus/vibe-draft",
            json={"topic": "SQL query generation", "target_rows": 10, "heldout_rows": 5},
            headers=AUTH,
        )
        assert draft_resp.status_code == 200
        spec_yaml = draft_resp.json()["spec_yaml"]

        counter = {"n": 0}

        def _fake_complete_text(
            provider_spec: str,
            prompt: str,
            **kwargs: Any,
        ) -> str:
            counter["n"] += 1
            if "User request:" in prompt:
                return f"SELECT id, total FROM orders WHERE id = {counter['n']};"
            return f"Write a SQL query to fetch order #{counter['n']}."

        monkeypatch.setattr("actuator.eval.providers.complete_text", _fake_complete_text)

        before_entries = set(tmp_path.rglob("*"))
        prev_resp = client.post(
            "/v0/corpus/preview",
            json={"spec_yaml": spec_yaml, "count": 3},
            headers=AUTH,
        )
        assert prev_resp.status_code == 200, prev_resp.text
        body = prev_resp.json()
        assert body["requested_preview"] == 3
        assert body["generated"] == 3
        assert len(body["rows"]) == 3
        assert "provider_egress_notice" in body
        assert body["estimated_full_calls"] == 30
        after_entries = set(tmp_path.rglob("*"))
        assert after_entries == before_entries

        # Count out of bounds refused cleanly
        bad_resp = client.post(
            "/v0/corpus/preview",
            json={"spec_yaml": spec_yaml, "count": 25},
            headers=AUTH,
        )
        assert bad_resp.status_code == 400
    finally:
        store.close()


def test_corpus_build_writes_concept_yaml_and_exposes_project_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /v0/corpus/build validates spec_yaml, writes concept.yaml, and exposes train/heldout in /v0/projects."""
    store, client = _make_client(tmp_path, monkeypatch)
    try:
        draft_resp = client.post(
            "/v0/corpus/vibe-draft",
            json={"topic": "Invoice parser", "target_rows": 6, "heldout_rows": 2},
            headers=AUTH,
        )
        spec_yaml = draft_resp.json()["spec_yaml"]

        real_popen = subprocess.Popen

        class _FakeProc:
            def __init__(self, out_dir: Path) -> None:
                self.pid = 999_991
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "train.jsonl").write_text('{"prompt":"p1","completion":"c1"}\n', encoding="utf-8")
                (out_dir / "heldout.jsonl").write_text('{"prompt":"h1","completion":"hc1"}\n', encoding="utf-8")

            def wait(self) -> int:
                return 0

        captured_cmds: list[list[str]] = []

        def _fake_popen(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
            if isinstance(cmd, list) and "actuator.server.runner" in cmd:
                captured_cmds.append(list(cmd))
                out_idx = cmd.index("--out") + 1
                return _FakeProc(Path(cmd[out_idx]))
            return real_popen(cmd, *args, **kwargs)

        monkeypatch.setattr(subprocess, "Popen", _fake_popen)

        build_resp = client.post(
            "/v0/corpus/build",
            json={"spec_yaml": spec_yaml, "project": "Invoice Project", "name": "invoice-parser"},
            headers=AUTH,
        )
        assert build_resp.status_code == 201, build_resp.text
        created = build_resp.json()
        job_id = created["id"]
        assert created["kind"] == "corpus-build"
        assert (store.root / job_id / "concept.yaml").is_file()

        # Wait for executor thread to finish _FakeProc
        job_obj = store._jobs[job_id]
        assert job_obj.future is not None
        job_obj.future.result(timeout=10)

        assert captured_cmds
        cmd = captured_cmds[0]
        assert "data" in cmd and "build" in cmd and "--json" in cmd
        assert str(store.root / job_id / "concept.yaml") in cmd
        assert str(store.root / job_id / "corpus") in cmd

        proj_resp = client.get("/v0/projects", headers=AUTH)
        assert proj_resp.status_code == 200
        projs = {p["name"]: p for p in proj_resp.json()["projects"]}
        assert "Invoice Project" in projs
        example_paths = {Path(ex["path"]).name for ex in projs["Invoice Project"]["examples"]}
        assert "train.jsonl" in example_paths
        assert "heldout.jsonl" in example_paths
    finally:
        store.close()


def test_corpus_pull_ephemeral_credentials_never_persist_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /v0/corpus/pull strips ALL credentials before job.json, passes 0600 temp file via env, and cleans up."""
    store, client = _make_client(tmp_path, monkeypatch)
    try:
        secret_sitrep = "sitrep-super-secret-987654321"
        secret_api = "api-key-super-secret-abcdef123"
        secret_hdr = "-".join(("hdr", "test", "val", "987654"))

        real_popen = subprocess.Popen
        observed: dict[str, Any] = {}

        class _FakeProc:
            def __init__(self, env: dict[str, str], cmd: list[str]) -> None:
                self.pid = 999_992
                cred_path_str = env.get("ACTUATOR_CREDENTIAL_FILE")
                observed["ephemeral_flag"] = env.get("ACTUATOR_CREDENTIAL_EPHEMERAL")
                observed["cred_path"] = cred_path_str
                observed["cmd"] = list(cmd)
                assert cred_path_str is not None
                cred_path = Path(cred_path_str)
                assert cred_path.is_file()
                if os.name == "posix":
                    observed["file_mode"] = stat.S_IMODE(cred_path.stat().st_mode)
                    observed["dir_mode"] = stat.S_IMODE(cred_path.parent.stat().st_mode)
                observed["creds_payload"] = json.loads(cred_path.read_text(encoding="utf-8"))

            def wait(self) -> int:
                return 0

        def _fake_popen(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
            if isinstance(cmd, list) and "actuator.server.runner" in cmd:
                return _FakeProc(dict(kwargs.get("env") or {}), list(cmd))
            return real_popen(cmd, *args, **kwargs)

        monkeypatch.setattr(subprocess, "Popen", _fake_popen)

        resp = client.post(
            "/v0/corpus/pull",
            json={
                "source": "sitrep",
                "shape": "decision",
                "host": "http://localhost:7487",
                "project": "Support Guardrail",
                "provider_project": "prod-bot",
                "model": "gpt-4o",
                "tag": ["escalated", "v2"],
                "feedback": "thumbs_up",
                "limit": 50,
                "sitrep_token": secret_sitrep,
                "api_key": secret_api,
                "auth_headers": {"X-Custom-Secret": secret_hdr},
            },
            headers=AUTH,
        )
        assert resp.status_code == 201, resp.text
        created = resp.json()
        job_id = created["id"]

        # Wait for worker execution & finally cleanup
        job_obj = store._jobs[job_id]
        assert job_obj.future is not None
        job_obj.future.result(timeout=10)

        # 1. Zero secret bytes in HTTP response, job summary, CLI argv, or job.json on disk
        raw_response_text = resp.text
        raw_job_json = (store.root / job_id / "job.json").read_text(encoding="utf-8")
        get_resp = client.get(f"/v0/jobs/{job_id}", headers=AUTH)
        assert get_resp.status_code == 200
        raw_get_text = get_resp.text
        cmd_text = " ".join(observed["cmd"])

        for secret in (secret_sitrep, secret_api, secret_hdr):
            assert secret not in raw_response_text
            assert secret not in raw_job_json
            assert secret not in raw_get_text
            assert secret not in cmd_text

        job_doc = json.loads(raw_job_json)
        req_keys = set((job_doc.get("request") or {}).keys())
        assert req_keys.isdisjoint(
            {"token", "sitrep_token", "api_key", "secret_key", "public_key", "personal_api_key", "credentials", "auth_headers"}
        )

        # 2. Ephemeral credential file was 0600 in 0700 dir with exact creds and ACTUATOR_CREDENTIAL_EPHEMERAL=1
        assert observed["ephemeral_flag"] == "1"
        if os.name == "posix":
            assert observed["file_mode"] == 0o600
            assert observed["dir_mode"] == 0o700
        assert observed["creds_payload"]["sitrep_token"] == secret_sitrep
        assert observed["creds_payload"]["api_key"] == secret_api
        assert observed["creds_payload"]["auth_headers"]["X-Custom-Secret"] == secret_hdr

        # 3. Temp credential file and directory were completely cleaned up after worker exit
        cred_file = Path(observed["cred_path"])
        assert not cred_file.exists()
        assert not cred_file.parent.exists()
        assert job_obj.ephemeral_credentials is None

        # 4. Also verify cleanup on spawn failure (OSError)
        created_paths: list[Path] = []
        from actuator.server import corpus as server_corpus

        orig_write = server_corpus.write_ephemeral_credentials_file

        def _spy_write(creds: dict[str, Any]) -> tuple[Path, Path]:
            cdir, cfile = orig_write(creds)
            created_paths.extend([cdir, cfile])
            return cdir, cfile

        monkeypatch.setattr(server_corpus, "write_ephemeral_credentials_file", _spy_write)

        def _failing_popen(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
            if isinstance(cmd, list) and "actuator.server.runner" in cmd:
                raise OSError("boom while spawning with sk-lf-secret-2222")
            return real_popen(cmd, *args, **kwargs)

        monkeypatch.setattr(subprocess, "Popen", _failing_popen)

        fail_resp = client.post(
            "/v0/jobs",
            json={
                "kind": "corpus-pull",
                "source": "langfuse",
                "shape": "router",
                "public_key": "pk-lf-secret-1111",
                "secret_key": "sk-lf-secret-2222",
            },
            headers=AUTH,
        )
        assert fail_resp.status_code == 201, fail_resp.text
        fail_id = fail_resp.json()["id"]
        store._jobs[fail_id].future.result(timeout=10)  # type: ignore[union-attr]

        assert len(created_paths) == 2
        assert not created_paths[1].exists()
        assert not created_paths[0].exists()
        fail_job_json = (store.root / fail_id / "job.json").read_text(encoding="utf-8")
        assert "pk-lf-secret-1111" not in fail_job_json
        assert "sk-lf-secret-2222" not in fail_job_json
        fail_log = (store.root / fail_id / "stdout.log").read_text(encoding="utf-8")
        assert "sk-lf-secret-2222" not in fail_log
        assert "[REDACTED]" in fail_log
    finally:
        store.close()


def test_describe_drafts_decision_and_router_recipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """describe.py recognizes decision (classifier/guardrail/prompt-injection/ticket-triage) and router hints."""
    _isolate_settings(tmp_path, monkeypatch)

    decision_cases = [
        "Build a prompt-injection guardrail classifier for user prompts",
        "Ticket triage classifier for customer support queues",
    ]
    for goal in decision_cases:
        drafted = draft_vibe_recipe({"goal_text": goal, "data_source": "generate"})
        assert drafted["valid"] is True, drafted["errors"]
        parsed = yaml.safe_load(drafted["recipe_yaml"])
        assert parsed["transform"]["kind"] == "decision"
        assert drafted["setup_draft"]["goal"] == "decision"
        assert drafted["data_plan"] is not None
        assert drafted["data_plan"]["method"] == "decision"

    router_cases = [
        "Train a model routing policy that picks the cheapest model with minimal quality drop",
        "Cost-quality LLM router between small and frontier models",
    ]
    for goal in router_cases:
        drafted = draft_vibe_recipe({"goal_text": goal, "data_source": "generate"})
        assert drafted["valid"] is True, drafted["errors"]
        parsed = yaml.safe_load(drafted["recipe_yaml"])
        assert parsed["transform"]["kind"] == "router"
        assert drafted["setup_draft"]["goal"] == "router"
        assert drafted["data_plan"] is not None
        assert drafted["data_plan"]["method"] == "router"

    # Existing SFT / circuit_breaker behavior preserved
    sft_draft = draft_vibe_recipe({"goal_text": "Summarize legal contracts into bullet points"})
    assert sft_draft["valid"] is True
    assert yaml.safe_load(sft_draft["recipe_yaml"])["transform"]["kind"] == "sft"

    cb_draft = draft_vibe_recipe({"goal_text": "Apply a circuit breaker to refuse harmful jailbreak attempts"})
    assert cb_draft["valid"] is True
    assert yaml.safe_load(cb_draft["recipe_yaml"])["transform"]["kind"] == "circuit_breaker"


def test_corpus_pull_validation_allowlist_urls_private_lan_and_scoped_stripping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /v0/corpus/pull and POST /v0/jobs share normalization, allowlist fields, reject query/frag/creds URLs,
    plumb allow_private_lan, and keep strip_pull_credentials strictly scoped to corpus-pull."""
    store, client = _make_client(tmp_path, monkeypatch)
    try:
        # 1) Reject embedded creds, ?query, and #fragment on BOTH /v0/corpus/pull and /v0/jobs
        for endpoint in ("/v0/corpus/pull", "/v0/jobs"):
            for bad_payload in (
                {"kind": "corpus-pull", "source": "sitrep", "host": "http://user:pass@127.0.0.1:7487"},
                {"kind": "corpus-pull", "source": "sitrep", "host": "http://127.0.0.1:7487?api_key=leak"},
                {"kind": "corpus-pull", "source": "sitrep", "host": "http://127.0.0.1:7487#frag"},
                {"kind": "corpus-pull", "source": "sitrep://user:pass@127.0.0.1:7487"},
                {"kind": "corpus-pull", "source": "sitrep://127.0.0.1:7487?token=leak"},
                {"kind": "corpus-pull", "source": "sitrep://127.0.0.1:7487#frag"},
            ):
                r = client.post(endpoint, json=bad_payload, headers=AUTH)
                assert r.status_code == 400, (endpoint, bad_payload, r.text)

            # 2) Allowlist rejects unknown secret-like fields without echoing their values
            for bad_key in ("authorization", "password", "access_token", "secret", "headers"):
                secret_val = f"never-echo-{bad_key}-99999"
                r = client.post(
                    endpoint,
                    json={"kind": "corpus-pull", "source": "sitrep", bad_key: secret_val},
                    headers=AUTH,
                )
                assert r.status_code == 400, (endpoint, bad_key, r.text)
                assert r.json()["error"]["code"] == "setting_unknown"
                assert secret_val not in r.text

        # 3) allow_private_lan plumbs through to --allow-private-lan on worker CLI argv
        real_popen = subprocess.Popen
        captured: list[list[str]] = []

        class _FakeProc:
            def __init__(self, cmd: list[str]) -> None:
                self.pid = 999_993
                captured.append(list(cmd))

            def wait(self) -> int:
                return 0

        def _fake_popen(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
            if isinstance(cmd, list) and "actuator.server.runner" in cmd:
                return _FakeProc(cmd)
            return real_popen(cmd, *args, **kwargs)

        monkeypatch.setattr(subprocess, "Popen", _fake_popen)

        ok_resp = client.post(
            "/v0/corpus/pull",
            json={
                "source": "sitrep",
                "host": "http://10.20.30.50:7487",
                "allow_private_lan": True,
                "allow_insecure_http": True,
                "sitrep_token": "lan-secret-token",
            },
            headers=AUTH,
        )
        assert ok_resp.status_code == 201, ok_resp.text
        job_id = ok_resp.json()["id"]
        store._jobs[job_id].future.result(timeout=10)  # type: ignore[union-attr]
        assert captured
        assert "--allow-private-lan" in captured[0]
        assert "--allow-insecure-http" in captured[0]
        assert "lan-secret-token" not in " ".join(captured[0])

        # 4) strip_pull_credentials is scoped strictly to kind == "corpus-pull"
        # A non-corpus-pull job with a key named "token" must NOT have it silently stripped;
        # option_argv should see it and refuse with setting_unknown.
        train_resp = client.post(
            "/v0/jobs",
            json={
                "kind": "train",
                "source_text": '{"prompt":"a","completion":"b"}\n',
                "token": "not-stripped-on-train",
            },
            headers=AUTH,
        )
        assert train_resp.status_code == 400
        assert train_resp.json()["error"]["code"] == "setting_unknown"
        assert "token" in train_resp.json()["refusal"]["facts"]["settings"]
    finally:
        store.close()

"""Integration tests for Two-Layer Company Brain (CLI, lazy SDK, PipelineRecipe, Compat, Catalog)."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import actuator
from actuator.cli._main import MORE_COMMANDS, PRIMARY_COMMANDS
from actuator.cli._main import main as cli_main
from actuator.errors import ActuatorRefusal
from actuator.recipes.catalog import catalog_root, fetch_catalog, list_catalog
from actuator.recipes.compat import check_compatibility
from actuator.recipes.pipeline import (
    EXIT_OK,
    FlowError,
    PipelineResult,
    run_pipeline_recipe,
    validate_document,
)
from actuator.recipes.schema import load_recipe_or_pipeline
from actuator.recipes.stages import (
    EXECUTABLE_BLOCK_KINDS,
    UNSHIPPED_BLOCK_KINDS,
    PipelineRecipe,
    StepSpec,
    intersect_acl_scopes,
    runs_agent_tasks,
    validate_acl_scope,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAMPLE_DOCS = _REPO_ROOT / "examples" / "company_brain" / "sample-docs.jsonl"


def test_company_brain_stage_contract_and_cli_surface() -> None:
    assert "acl_filter" in EXECUTABLE_BLOCK_KINDS
    assert "company_brain" in EXECUTABLE_BLOCK_KINDS
    assert "acl_filter" not in UNSHIPPED_BLOCK_KINDS
    assert "company_brain" not in UNSHIPPED_BLOCK_KINDS

    assert len(PRIMARY_COMMANDS) == 10
    assert any(name == "company-brain" for name, _ in MORE_COMMANDS)

    pipe = PipelineRecipe(
        steps=(
            StepSpec(
                id="acl",
                kind="acl_filter",
                config={"dataset": str(_SAMPLE_DOCS), "target_acl_scope": "org:public"},
            ),
            StepSpec(
                id="brain",
                kind="company_brain",
                config={"source": "$acl_filter", "mode": "brightendata", "target_acl_scope": "org:public"},
            ),
        )
    )
    assert runs_agent_tasks(pipe) is False


def test_lazy_zero_torch_sdk_exports(tmp_path: Path) -> None:
    store_dir = tmp_path / "sdk-store"
    out_dir = tmp_path / "sdk-out"
    script = (
        "import sys, actuator\n"
        "assert 'torch' not in sys.modules\n"
        "for name in ('company_brain_ingest', 'company_brain_query', "
        "'company_brain_consolidate', 'company_brain_revoke'):\n"
        "    assert name in actuator.__all__, name\n"
        f"ing = actuator.company_brain_ingest({str(store_dir)!r}, {str(_SAMPLE_DOCS)!r})\n"
        "assert ing['ingested'] == 4\n"
        f"q = actuator.company_brain_query({str(store_dir)!r}, 'deployment checklist', "
        "principal_id='eng-user', allowed_scopes=['org:public'])\n"
        "assert len(q.retrieved_doc_shas) >= 1\n"
        f"cons = actuator.company_brain_consolidate({str(store_dir)!r}, {str(out_dir)!r}, "
        "mode='brightendata', target_acl_scope='org:public')\n"
        "assert cons['eligible_doc_count'] == 2\n"
        f"rev = actuator.company_brain_revoke({str(store_dir)!r}, cons['source_doc_shas'][0], "
        f"runs_dir={str(out_dir)!r}, reason='sdk test')\n"
        "assert rev['doc_sha'] == cons['source_doc_shas'][0]\n"
        "assert rev['remaining_active_docs'] == 3\n"
        "assert 'torch' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_cli_company_brain_end_to_end_acl_vtr_and_revoke(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store_dir = tmp_path / "store"
    cons_out = tmp_path / "consolidated"
    vtr_out = tmp_path / "vtr-preview"

    # 1. Ingest sample docs
    rc = cli_main(
        [
            "company-brain",
            "ingest",
            str(_SAMPLE_DOCS),
            "--store",
            str(store_dir),
            "--json",
        ]
    )
    assert rc == 0
    ing_payload = json.loads(capsys.readouterr().out)
    assert ing_payload["ingested"] == 4

    # 2. Status
    rc = cli_main(["company-brain", "status", "--store", str(store_dir), "--json"])
    assert rc == 0
    st_payload = json.loads(capsys.readouterr().out)
    assert st_payload["active"] == 4
    assert st_payload["revoked"] == 0

    # 3. Cross-tenant ACL isolation on query: org:public principal cannot see team:finance
    rc = cli_main(
        [
            "company-brain",
            "query",
            "fourth quarter revenue forecast ARR",
            "--store",
            str(store_dir),
            "--principal",
            "alice",
            "--scopes",
            "org:public",
            "--json",
        ]
    )
    assert rc == 0
    alice_q = json.loads(capsys.readouterr().out)
    assert all(hit["acl_scope"] != "team:finance" for hit in alice_q["hits"])
    assert "18.4 million" not in alice_q["framed_context"]

    # Authorized finance principal retrieves team:finance and gets an isolated KV prefix key
    rc = cli_main(
        [
            "company-brain",
            "query",
            "fourth quarter revenue forecast ARR",
            "--store",
            str(store_dir),
            "--principal",
            "finance-analyst",
            "--scopes",
            "org:public,team:finance",
            "--json",
        ]
    )
    assert rc == 0
    fin_q = json.loads(capsys.readouterr().out)
    assert any(hit["acl_scope"] == "team:finance" for hit in fin_q["hits"])
    assert fin_q["kv_prefix_key"] != alice_q["kv_prefix_key"]

    # 4. vtr --dry-run surfaces ~100M-token write cost and writes nothing to disk
    rc = cli_main(
        [
            "company-brain",
            "consolidate",
            "--store",
            str(store_dir),
            "--out",
            str(vtr_out),
            "--mode",
            "vtr",
            "--target-acl-scope",
            "org:public",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    vtr_plan = json.loads(capsys.readouterr().out)
    assert vtr_plan["dry_run"] is True
    assert vtr_plan["estimated_write_tokens"] == 100_000_000
    assert vtr_plan["vtr_warning"]
    assert not vtr_out.exists()

    # 5. brightendata consolidate writes strictly the 2 cleared org:public workflow/procedure docs
    rc = cli_main(
        [
            "company-brain",
            "consolidate",
            "--store",
            str(store_dir),
            "--out",
            str(cons_out),
            "--mode",
            "brightendata",
            "--target-acl-scope",
            "org:public",
            "--json",
        ]
    )
    assert rc == 0
    cons_payload = json.loads(capsys.readouterr().out)
    assert cons_payload["eligible_doc_count"] == 2
    assert cons_payload["excluded_doc_count"] == 2
    rows_path = Path(cons_payload["rows_path"])
    manifest_path = Path(cons_payload["manifest_path"])
    assert rows_path.is_file()
    assert manifest_path.is_file()
    exported_rows = [
        json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(exported_rows) == 2
    assert {r["classification"] for r in exported_rows} == {"workflow", "procedure"}
    assert all(r["acl_scope"] == "org:public" and r["weight_eligible"] is True for r in exported_rows)

    # 6. Revoke one consolidated doc -> invalidates consolidation_manifest.json and emits rebuild command
    target_sha = cons_payload["source_doc_shas"][0]
    rc = cli_main(
        [
            "company-brain",
            "revoke",
            target_sha,
            "--store",
            str(store_dir),
            "--runs-dir",
            str(cons_out),
            "--reason",
            "policy retired",
            "--json",
        ]
    )
    assert rc == 0
    rev_payload = json.loads(capsys.readouterr().out)
    assert rev_payload["doc_sha"] == target_sha
    assert rev_payload["remaining_active_docs"] == 3
    assert str(manifest_path.resolve()) in [
        str(Path(p).resolve()) for p in rev_payload["invalidated_manifests"]
    ]
    updated_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert updated_manifest["status"] == "revoked_pending_rebuild"

    # Verify the generated rebuild command (with --acl-scope) executes cleanly via CLI
    rebuild_plan = json.loads(Path(rev_payload["rebuild_plan_path"]).read_text(encoding="utf-8"))
    assert rebuild_plan["rebuild_command"]
    rebuild_argv = shlex.split(rebuild_plan["rebuild_command"])
    assert rebuild_argv[0] == "actuator"
    rc = cli_main([*rebuild_argv[1:], "--json"])
    assert rc == 0
    rebuilt = json.loads(capsys.readouterr().out)
    assert rebuilt["eligible_doc_count"] == 1
    assert target_sha not in rebuilt["source_doc_shas"]


def test_starter_recipe_dry_run_and_live_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_REPO_ROOT)
    recipe_path = fetch_catalog("harness/company-brain-safe-split")
    loaded = load_recipe_or_pipeline(recipe_path)
    assert isinstance(loaded, PipelineRecipe)

    dry_out = tmp_path / "dry-run-out"
    dry_res = run_pipeline_recipe(loaded, out_dir=dry_out, dry_run=True)
    assert dry_res.exit_code == EXIT_OK
    assert dry_res.verdict == "dry_run"
    assert not dry_out.exists()

    live_out = tmp_path / "live-run-out"
    live_res = run_pipeline_recipe(loaded, out_dir=live_out, overwrite=True)
    assert live_res.exit_code == EXIT_OK
    assert live_res.receipt_path is not None and live_res.receipt_path.is_file()
    assert live_res.artifact_path is not None and live_res.artifact_path.is_file()
    rows = [
        json.loads(line)
        for line in live_res.artifact_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    assert {r["classification"] for r in rows} == {"workflow", "procedure"}

    # Receipt evidence hashes consolidation_manifest.json
    receipt = json.loads(live_res.receipt_path.read_text(encoding="utf-8"))
    hashed_files: list[str] = []
    for bundle in receipt.get("evidence") or []:
        for entry in bundle.get("artifacts") or []:
            if isinstance(entry, dict) and entry.get("path"):
                hashed_files.append(str(entry["path"]))
            elif isinstance(entry, str):
                hashed_files.append(entry)
    assert any("consolidation_manifest.json" in p for p in hashed_files)


def test_pipeline_handoff_acl_filter_and_company_brain_to_sft(tmp_path: Path) -> None:
    captured_datasets: list[Path] = []

    def _fake_train(compiled: Any, *, out_dir: Path, **_kw: Any) -> PipelineResult:
        ds = Path(str(compiled.transform.dataset))
        captured_datasets.append(ds)
        assert ds.is_file()
        lines = [json.loads(ln) for ln in ds.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 2
        adapter_dir = out_dir / "export-adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text('{"r": 8}\n', encoding="utf-8")
        return PipelineResult(
            run_dir=out_dir,
            verdict="improved",
            receipt_path=None,
            artifact_path=adapter_dir,
            exit_code=EXIT_OK,
            receipt=None,
        )

    # 1. company_brain -> sft via $company_brain
    pipe_cb = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="brain",
                kind="company_brain",
                config={
                    "source": str(_SAMPLE_DOCS),
                    "mode": "brightendata",
                    "target_acl_scope": "org:public",
                },
            ),
            StepSpec(
                id="train_sft",
                kind="sft",
                config={"dataset": "$company_brain"},
                recipe={
                    "transform": {"kind": "sft", "dataset": "$company_brain"},
                    "budget": {"steps": 1},
                    "training": {"device": "cpu", "dtype": "float32"},
                },
            ),
        ),
        deliver="train_sft",
    )
    _, val_report = validate_document(pipe_cb)
    assert val_report.ok
    res_cb = run_pipeline_recipe(
        pipe_cb, out_dir=tmp_path / "run-cb", overwrite=True, step_executor=_fake_train
    )
    assert res_cb.exit_code == EXIT_OK
    assert len(captured_datasets) == 1

    # 2. acl_filter -> sft via $acl_filter
    pipe_acl = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="filter_acl",
                kind="acl_filter",
                config={
                    "dataset": str(_SAMPLE_DOCS),
                    "target_acl_scope": "org:public",
                    "mode": "brightendata",
                    "weight_eligible": True,
                },
            ),
            StepSpec(
                id="train_sft",
                kind="sft",
                config={"dataset": "$acl_filter"},
                recipe={
                    "transform": {"kind": "sft", "dataset": "$acl_filter"},
                    "budget": {"steps": 1},
                    "training": {"device": "cpu", "dtype": "float32"},
                },
            ),
        ),
        deliver="train_sft",
    )
    _, val_acl = validate_document(pipe_acl)
    assert val_acl.ok
    res_acl = run_pipeline_recipe(
        pipe_acl, out_dir=tmp_path / "run-acl", overwrite=True, step_executor=_fake_train
    )
    assert res_acl.exit_code == EXIT_OK
    assert len(captured_datasets) == 2

    # 3. acl_filter keeping 0 rows with a downstream consumer fails loudly with FlowError
    empty_docs = tmp_path / "only-restricted.jsonl"
    empty_docs.write_text(
        json.dumps(
            {
                "doc_id": "sec-only",
                "title": "Restricted Note",
                "content": "Strictly internal.",
                "acl_scope": "team:finance",
                "classification": "restricted",
                "weight_eligible": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pipe_zero = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="filter_acl",
                kind="acl_filter",
                config={"dataset": str(empty_docs), "target_acl_scope": "org:public"},
            ),
            StepSpec(
                id="train_sft",
                kind="sft",
                config={"dataset": "$acl_filter"},
                recipe={
                    "transform": {"kind": "sft", "dataset": "$acl_filter"},
                    "budget": {"steps": 1},
                    "training": {"device": "cpu", "dtype": "float32"},
                },
            ),
        ),
    )
    with pytest.raises(FlowError, match="kept 0 rows"):
        run_pipeline_recipe(
            pipe_zero, out_dir=tmp_path / "run-zero", overwrite=True, step_executor=_fake_train
        )


def test_compat_rules_ordering_safety_and_vtr_advisory() -> None:
    # Missing preceding company_brain -> incompatible (company_brain_order)
    missing_cb = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="train_sft",
                kind="sft",
                config={"dataset": "$company_brain"},
                recipe={"transform": {"kind": "sft", "dataset": "$company_brain"}},
            ),
        ),
    )
    rep_missing_cb = actuator.check_compatibility(missing_cb, strict_unshipped=True)
    assert not rep_missing_cb.ok
    assert "company_brain_order" in {f.code for f in rep_missing_cb.incompatible}

    # Disabled preceding company_brain -> incompatible (company_brain_order)
    disabled_cb = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="brain",
                kind="company_brain",
                enabled=False,
                config={"source": str(_SAMPLE_DOCS)},
            ),
            StepSpec(
                id="train_sft",
                kind="sft",
                config={"dataset": "$company_brain"},
                recipe={"transform": {"kind": "sft", "dataset": "$company_brain"}},
            ),
        ),
    )
    rep_disabled_cb = actuator.check_compatibility(disabled_cb, strict_unshipped=True)
    assert not rep_disabled_cb.ok
    assert "company_brain_order" in {f.code for f in rep_disabled_cb.incompatible}

    # Missing preceding acl_filter -> incompatible (acl_filter_order)
    missing_acl = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="train_sft",
                kind="sft",
                config={"dataset": "$acl_filter"},
                recipe={"transform": {"kind": "sft", "dataset": "$acl_filter"}},
            ),
        ),
    )
    rep_missing_acl = actuator.check_compatibility(missing_acl, strict_unshipped=True)
    assert not rep_missing_acl.ok
    assert "acl_filter_order" in {f.code for f in rep_missing_acl.incompatible}

    # brightendata + volatile/restricted + weight_eligible=True -> refused (volatile_not_weight_eligible)
    for bad_cls in ("volatile", "restricted"):
        bad_pipe = PipelineRecipe(
            steps=(
                StepSpec(
                    id="brain",
                    kind="company_brain",
                    config={
                        "source": str(_SAMPLE_DOCS),
                        "mode": "brightendata",
                        "classification": bad_cls,
                        "weight_eligible": True,
                    },
                ),
            )
        )
        rep_bad = check_compatibility(bad_pipe, strict_unshipped=True)
        assert not rep_bad.ok
        assert "volatile_not_weight_eligible" in {f.code for f in rep_bad.incompatible}

    # vtr mode -> ok=True with degraded write-cost advisory
    vtr_pipe = PipelineRecipe(
        steps=(
            StepSpec(
                id="brain_vtr",
                kind="company_brain",
                config={
                    "source": str(_SAMPLE_DOCS),
                    "mode": "vtr",
                    "target_acl_scope": "org:public",
                },
            ),
        )
    )
    rep_vtr = check_compatibility(vtr_pipe, strict_unshipped=True)
    assert rep_vtr.ok
    degraded_codes = {f.code for f in rep_vtr.degraded}
    assert "company_brain_vtr_write_cost" in degraded_codes
    vtr_finding = next(f for f in rep_vtr.degraded if f.code == "company_brain_vtr_write_cost")
    assert "100,000,000" in vtr_finding.message
    assert "revoke" in vtr_finding.message


def test_catalog_73_recipe_parity_and_company_brain_entry() -> None:
    root = catalog_root()
    index_data = json.loads((root / "index.json").read_text(encoding="utf-8"))
    assert index_data["count"] >= 73
    assert len(index_data["categories"]) >= 9
    assert len(index_data["recipes"]) == index_data["count"]

    yaml_files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.yaml"))
    indexed_paths = sorted(
        str(entry["path"]).removeprefix("recipes/catalog/") for entry in index_data["recipes"]
    )
    assert yaml_files == indexed_paths

    harness_entries = list_catalog(category="harness")
    assert len(harness_entries) >= 7
    assert any(entry["id"] == "harness/company-brain-safe-split" for entry in harness_entries)

    recipe_path = fetch_catalog("harness/company-brain-safe-split")
    assert recipe_path.is_file()
    loaded = load_recipe_or_pipeline(recipe_path)
    report = check_compatibility(loaded, strict_unshipped=True)
    assert report.ok


def test_compat_refuses_acl_scope_leak_from_company_brain_and_acl_filter() -> None:
    # 1. company_brain(target_acl_scope="team:finance") -> sft($company_brain) in org pipeline -> refused
    leak_cb = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        acl_scope="org",
        steps=(
            StepSpec(
                id="brain",
                kind="company_brain",
                config={
                    "source": str(_SAMPLE_DOCS),
                    "mode": "brightendata",
                    "target_acl_scope": "team:finance",
                    "weight_eligible": True,
                },
            ),
            StepSpec(
                id="train_sft",
                kind="sft",
                config={"dataset": "$company_brain", "weight_eligible": True},
                recipe={"transform": {"kind": "sft", "dataset": "$company_brain"}},
            ),
        ),
    )
    rep_leak_cb = check_compatibility(leak_cb, strict_unshipped=True)
    assert not rep_leak_cb.ok
    assert "acl_scope_leak" in {f.code for f in rep_leak_cb.incompatible}

    # 2. acl_filter(target_acl_scope="tenant:acme") -> sft($acl_filter) in org pipeline -> refused
    leak_acl = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        acl_scope="org",
        steps=(
            StepSpec(
                id="filter_acl",
                kind="acl_filter",
                config={
                    "dataset": str(_SAMPLE_DOCS),
                    "target_acl_scope": "tenant:acme",
                },
            ),
            StepSpec(
                id="train_sft",
                kind="sft",
                config={"dataset": "$acl_filter"},
                recipe={"transform": {"kind": "sft", "dataset": "$acl_filter"}},
            ),
        ),
    )
    rep_leak_acl = check_compatibility(leak_acl, strict_unshipped=True)
    assert not rep_leak_acl.ok
    assert "acl_scope_leak" in {f.code for f in rep_leak_acl.incompatible}

    # 3. Cross-team leak: team:finance -> team:legal -> refused
    cross_team = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        acl_scope="org",
        steps=(
            StepSpec(
                id="brain",
                kind="company_brain",
                config={
                    "source": str(_SAMPLE_DOCS),
                    "target_acl_scope": "team:finance",
                },
            ),
            StepSpec(
                id="train_sft",
                kind="sft",
                acl_scope="team:legal",
                config={"dataset": "$company_brain"},
                recipe={"transform": {"kind": "sft", "dataset": "$company_brain"}},
            ),
        ),
    )
    rep_cross = check_compatibility(cross_team, strict_unshipped=True)
    assert not rep_cross.ok
    assert "acl_scope_leak" in {f.code for f in rep_cross.incompatible}

    # 4. org:public producer -> public pipeline training step -> refused
    org_to_public = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        acl_scope="public",
        steps=(
            StepSpec(
                id="brain",
                kind="company_brain",
                config={
                    "source": str(_SAMPLE_DOCS),
                    "target_acl_scope": "org:public",
                },
            ),
            StepSpec(
                id="train_sft",
                kind="sft",
                config={"dataset": "$company_brain"},
                recipe={"transform": {"kind": "sft", "dataset": "$company_brain"}},
            ),
        ),
    )
    rep_org_pub = check_compatibility(org_to_public, strict_unshipped=True)
    assert not rep_org_pub.ok
    assert "acl_scope_leak" in {f.code for f in rep_org_pub.incompatible}

    # 5. Matching restricted scope (team:finance -> team:finance) -> allowed
    matched = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        acl_scope="org",
        steps=(
            StepSpec(
                id="brain",
                kind="company_brain",
                config={
                    "source": str(_SAMPLE_DOCS),
                    "target_acl_scope": "team:finance",
                },
            ),
            StepSpec(
                id="train_sft",
                kind="sft",
                acl_scope="team:finance",
                config={"dataset": "$company_brain"},
                recipe={"transform": {"kind": "sft", "dataset": "$company_brain"}},
            ),
        ),
    )
    rep_matched = check_compatibility(matched, strict_unshipped=True)
    assert rep_matched.ok


def test_public_pipeline_never_exports_org_public_rows(tmp_path: Path) -> None:
    # 1. Sample docs only have org:public & team:finance -> public pipeline must export 0 org:public rows
    pipe_only_org = PipelineRecipe(
        acl_scope="public",
        steps=(
            StepSpec(
                id="brain_pub",
                kind="company_brain",
                config={
                    "source": str(_SAMPLE_DOCS),
                    "mode": "brightendata",
                },
            ),
        ),
        deliver="brain_pub",
    )
    with pytest.raises(ActuatorRefusal) as exc_info:
        run_pipeline_recipe(pipe_only_org, out_dir=tmp_path / "run-pub-empty", overwrite=True)
    assert exc_info.value.code == "no_eligible_documents"

    # 2. Mixed corpus with org:public + public:public -> public pipeline exports strictly public:public
    mixed_docs = tmp_path / "mixed-public-org.jsonl"
    mixed_docs.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "doc_id": "internal-sop",
                        "title": "Internal Org Workflow",
                        "content": "Internal-only procedure.",
                        "acl_scope": "org:public",
                        "classification": "workflow",
                        "weight_eligible": True,
                    }
                ),
                json.dumps(
                    {
                        "doc_id": "public-guide",
                        "title": "Public Open Guide",
                        "content": "Publicly publishable procedure.",
                        "acl_scope": "public:public",
                        "classification": "workflow",
                        "weight_eligible": True,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pipe_mixed = PipelineRecipe(
        acl_scope="public",
        steps=(
            StepSpec(
                id="brain_pub",
                kind="company_brain",
                config={
                    "source": str(mixed_docs),
                    "mode": "brightendata",
                },
            ),
        ),
        deliver="brain_pub",
    )
    res_mixed = run_pipeline_recipe(pipe_mixed, out_dir=tmp_path / "run-pub-mixed", overwrite=True)
    assert res_mixed.exit_code == EXIT_OK
    assert res_mixed.artifact_path is not None
    rows = [
        json.loads(line)
        for line in res_mixed.artifact_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["doc_id"] == "public-guide"
    assert rows[0]["acl_scope"] == "public:public"

    # 3. acl_filter in public pipeline also isolates public:public from org:public
    pipe_acl_pub = PipelineRecipe(
        acl_scope="public",
        steps=(
            StepSpec(
                id="filter_pub",
                kind="acl_filter",
                config={"dataset": str(mixed_docs), "mode": "brightendata"},
            ),
        ),
        deliver="filter_pub",
    )
    res_acl_pub = run_pipeline_recipe(pipe_acl_pub, out_dir=tmp_path / "run-acl-pub", overwrite=True)
    assert res_acl_pub.exit_code == EXIT_OK
    assert res_acl_pub.artifact_path is not None
    acl_rows = [
        json.loads(line)
        for line in res_acl_pub.artifact_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(acl_rows) == 1
    assert acl_rows[0]["doc_id"] == "public-guide"
    assert acl_rows[0]["acl_scope"] == "public:public"


def test_starter_recipe_receipt_provenance_revoke_and_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(_REPO_ROOT)
    recipe_path = fetch_catalog("harness/company-brain-safe-split")
    loaded = load_recipe_or_pipeline(recipe_path)
    assert isinstance(loaded, PipelineRecipe)

    run_dir = tmp_path / "live-revoke-run"
    live_res = run_pipeline_recipe(loaded, out_dir=run_dir, overwrite=True)
    assert live_res.exit_code == EXIT_OK
    assert live_res.receipt_path is not None and live_res.receipt_path.is_file()

    receipt = json.loads(live_res.receipt_path.read_text(encoding="utf-8"))
    cb_meta = receipt.get("company_brain")
    assert isinstance(cb_meta, dict)
    assert len(cb_meta["source_doc_shas"]) == 2
    assert cb_meta["mode"] == "brightendata"
    assert cb_meta["target_acl_scope"] == "org:public"
    assert cb_meta["store_dir"]
    assert cb_meta["out_dir"]
    assert len(cb_meta["manifest_paths"]) == 1

    # Step metrics in pipeline_steps also carry source_doc_shas and store/out metadata
    step_metrics = receipt["pipeline_steps"][0]["metrics"]
    assert step_metrics["source_doc_shas"] == cb_meta["source_doc_shas"]
    assert step_metrics["store_dir"] == cb_meta["store_dir"]
    assert step_metrics["out_dir"] == cb_meta["out_dir"]

    # Revoke one consolidated doc against run_dir -> invalidates BOTH manifest and receipt.json
    target_sha = cb_meta["source_doc_shas"][0]
    rev = actuator.company_brain_revoke(
        cb_meta["store_dir"],
        target_sha,
        runs_dir=run_dir,
        reason="pipeline provenance revocation test",
    )
    assert len(rev["invalidated_manifests"]) == 1
    assert len(rev["invalidated_receipts"]) == 1
    assert str(live_res.receipt_path.resolve()) in [
        str(Path(p).resolve()) for p in rev["invalidated_receipts"]
    ]

    revoked_receipt = json.loads(live_res.receipt_path.read_text(encoding="utf-8"))
    assert revoked_receipt["status"] == "revoked_pending_rebuild"
    assert target_sha in revoked_receipt["revoked_doc_shas"]

    manifest_path = Path(cb_meta["manifest_paths"][0])
    revoked_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert revoked_manifest["status"] == "revoked_pending_rebuild"

    # Execute generated rebuild command via CLI -> exit 0 and revoked doc excluded
    rebuild_plan = json.loads(Path(rev["rebuild_plan_path"]).read_text(encoding="utf-8"))
    rebuild_cmd = rebuild_plan["rebuild_command"]
    assert rebuild_cmd
    argv = shlex.split(rebuild_cmd)
    assert argv[0] == "actuator"
    rc = cli_main([*argv[1:], "--json"])
    assert rc == 0
    rebuilt = json.loads(capsys.readouterr().out)
    assert rebuilt["eligible_doc_count"] == 1
    assert target_sha not in rebuilt["source_doc_shas"]


def test_acl_scope_validation_alignment_and_source_acl_scope_wiring(tmp_path: Path) -> None:
    # stages.validate_acl_scope aligns with company_brain.acl.validate_acl_scope + bare public/org
    for good in ("public", "public:public", "org", "org:public", "tenant:acme/ml", "dept:finance"):
        assert validate_acl_scope(good) == good

    for bad in (
        "tenant:..",
        "tenant:acme..beta",
        "tenant:/acme",
        "tenant:acme/",
        "tenant:acme//ml",
        "tenant:*",
        "bad scope",
        "",
    ):
        with pytest.raises(ValueError):
            validate_acl_scope(bad)

    assert intersect_acl_scopes(["public", "public:public"]) == "public"
    assert intersect_acl_scopes(["public:public", "org:public"]) == "org:public"
    assert intersect_acl_scopes(["tenant:acme/ml", "dept:finance"]) is None

    # company_brain with bare source_acl_scope="org" succeeds in BOTH dry_run=True and live run
    plain_docs = tmp_path / "plain-sop.jsonl"
    plain_docs.write_text(
        json.dumps(
            {
                "doc_id": "sop-no-scope",
                "title": "Org Release SOP",
                "content": "Run full checks before tagging.",
                "classification": "workflow",
                "weight_eligible": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pipe_cb_src = PipelineRecipe(
        acl_scope="org",
        steps=(
            StepSpec(
                id="brain_src",
                kind="company_brain",
                config={
                    "source": str(plain_docs),
                    "source_acl_scope": "org",
                    "target_acl_scope": "org:public",
                    "mode": "brightendata",
                },
            ),
        ),
        deliver="brain_src",
    )
    dry_res = run_pipeline_recipe(pipe_cb_src, out_dir=tmp_path / "src-dry", dry_run=True)
    assert dry_res.exit_code == EXIT_OK
    assert dry_res.verdict == "dry_run"

    live_res = run_pipeline_recipe(pipe_cb_src, out_dir=tmp_path / "src-live", overwrite=True)
    assert live_res.exit_code == EXIT_OK
    assert live_res.artifact_path is not None
    rows = [
        json.loads(line)
        for line in live_res.artifact_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["acl_scope"] == "org:public"

    # acl_filter enforces source_acl_scope (matching keeps rows; mismatched drops all rows)
    pipe_acl_match = PipelineRecipe(
        acl_scope="org",
        steps=(
            StepSpec(
                id="filter_match",
                kind="acl_filter",
                config={
                    "dataset": str(_SAMPLE_DOCS),
                    "source_acl_scope": "org",
                    "target_acl_scope": "org:public",
                    "mode": "brightendata",
                },
            ),
        ),
        deliver="filter_match",
    )
    res_match = run_pipeline_recipe(pipe_acl_match, out_dir=tmp_path / "acl-match", overwrite=True)
    assert res_match.exit_code == EXIT_OK
    assert res_match.receipt is not None
    assert res_match.receipt["pipeline_steps"][0]["metrics"]["kept"] == 2

    pipe_acl_mismatch = PipelineRecipe(
        acl_scope="org",
        steps=(
            StepSpec(
                id="filter_mismatch",
                kind="acl_filter",
                config={
                    "dataset": str(_SAMPLE_DOCS),
                    "source_acl_scope": "team:finance",
                    "target_acl_scope": "org:public",
                    "mode": "brightendata",
                },
            ),
        ),
        deliver="filter_mismatch",
    )
    res_mismatch = run_pipeline_recipe(
        pipe_acl_mismatch, out_dir=tmp_path / "acl-mismatch", overwrite=True
    )
    assert res_mismatch.exit_code == EXIT_OK
    assert res_mismatch.receipt is not None
    assert res_mismatch.receipt["pipeline_steps"][0]["metrics"]["kept"] == 0
    assert res_mismatch.receipt["pipeline_steps"][0]["metrics"]["dropped"] == 4


def test_cli_status_refuses_missing_store_without_creating_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_store = tmp_path / "does-not-exist" / "brain-store"
    assert not missing_store.exists()

    rc = cli_main(["company-brain", "status", "--store", str(missing_store), "--json"])
    assert rc == 2
    assert not missing_store.exists()
    assert not (missing_store / "brain.sqlite3").exists()
    _ = capsys.readouterr()

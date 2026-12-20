"""End-to-end RSI, kernel optimization, planning, and specialist integration tests.

Verifies CLI wiring, lazy SDK exports (zero torch), SpendLedger / CooptBlocksConfig
wiring, zero-merge ``init_adapter_path`` forwarding across all ``INIT_ADAPTER_ALLOWED_KINDS``,
specialist manifest verification for ``cartridge`` & ``reward_head``, ``--plan`` / ``--preview``
/ ``--exclude-datasets-of``, and 97/97 catalog recipe parity & validation.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from actuator.adapters.specialist.policy import BUNDLE_MANIFEST_SCHEMA, sha256_file, verify_bundle_manifest
from actuator.audit.spend import active_spend_ledger
from actuator.cli._main import main as cli_main
from actuator.data.corpus import pull_trace_corpus
from actuator.recipes import compat, sequence
from actuator.recipes.pipeline import (
    _compile_pipeline_step_recipe,
    _parse_coopt_blocks_config,
    _pipeline_spend_scope,
)
from actuator.recipes.schema import (
    INIT_ADAPTER_ALLOWED_KINDS,
    ApplianceRecipe,
    load_recipe_or_pipeline,
    parse_recipe,
)
from actuator.recipes.stages import parse_pipeline_recipe

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_ROOT = REPO_ROOT / "recipes" / "catalog"


def _run_py_zero_torch(code: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_zero_torch_sdk_and_cli_help_surfaces() -> None:
    """All new CLI help surfaces and lazy SDK exports stay 100% zero-torch."""
    script = """
import sys
import actuator
import actuator.kernels
import actuator.probes.envs
from actuator.cli._main import build_parser

envs = actuator.probes.envs.list_environments()
env_names = {e["name"] if isinstance(e, dict) else str(e) for e in envs}
assert "kernel-bench" in env_names

for attr in (
    "run_forge",
    "plan_recipe",
    "export_kernel_kit",
    "load_cartridge_prefix",
    "open_reward_head",
):
    obj = getattr(actuator, attr)
    assert callable(obj), f"{attr} is not callable"

parser = build_parser()
top_help = parser.format_help()
assert "forge" in top_help
assert "kernel-opt" in top_help

for argv in (
    ["--help"],
    ["forge", "--help"],
    ["kernel-opt", "--help"],
    ["export", "--help"],
    ["corpus", "inspect", "--help"],
    ["train", "--help"],
):
    try:
        parser.parse_args(argv)
    except SystemExit as exc:
        assert exc.code == 0, (argv, exc.code)

assert "torch" not in sys.modules, "torch imported eagerly!"
"""
    proc = _run_py_zero_torch(script)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_cli_train_plan_budget_lr_mode_and_exclude_datasets_of(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``actuator train --plan --json`` exercises RunPlan, cost caps, lr_mode, and decontamination."""
    train_file = tmp_path / "train.jsonl"
    eval_file = tmp_path / "eval_heldout.jsonl"

    rows = [
        {
            "task_id": f"task-{i}",
            "repo": "acme/eval-secret" if i < 2 else "acme/clean-repo",
            "messages": [
                {"role": "user", "content": f"Fix issue {i} in handler.py"},
                {"role": "assistant", "content": f"Patched handler {i}."},
            ],
        }
        for i in range(16)
    ]
    train_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    eval_file.write_text(
        json.dumps({"task_id": "task-0", "repo": "acme/eval-secret"}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "should-not-exist"
    rc = cli_main(
        [
            "train",
            str(train_file),
            "--model",
            "Qwen/Qwen3-0.6B",
            "--steps",
            "10",
            "--plan",
            "--json",
            "--max-cost-usd",
            "25.0",
            "--gpu-hourly-usd",
            "2.5",
            "--lr-mode",
            "auto",
            "--exclude-datasets-of",
            str(eval_file),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert not out_dir.exists(), "--plan must remain strictly read-only"

    payload = json.loads(capsys.readouterr().out)
    assert payload["refused"] is None
    assert "run_plan" in payload
    rp = payload["run_plan"]
    assert rp["ok"] is True
    assert rp["lr_mode"] == "auto"
    assert rp["cost"]["max_cost_usd"] == 25.0
    assert rp["cost"]["gpu_hourly_usd"] == 2.5

    # Decontamination removed the 2 acme/eval-secret rows (16 -> 14 total rows split across train/unseen)
    split = payload["split"]
    assert split is not None
    assert sum(split.values()) == 14

    # Recipe YAML recorded budget cost fields and lr_mode
    recipe_doc = yaml.safe_load(payload["recipe"])
    assert recipe_doc["budget"]["max_cost_usd"] == 25.0
    assert recipe_doc["budget"]["gpu_hourly_usd"] == 2.5
    assert recipe_doc["training"]["lr_mode"] == "auto"


def test_cli_corpus_inspect_preview_text_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``actuator corpus inspect --preview N`` prints zero-weight token & span previews."""
    src_traces = tmp_path / "raw_traces.jsonl"
    src_traces.write_text(
        "\n".join(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": f"Explain rule {i} concisely."},
                        {"role": "assistant", "content": f"Rule {i} enforces deterministic checks."},
                    ]
                }
            )
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    corpus_dir = tmp_path / "corpus_out"
    pull_trace_corpus(str(src_traces), out_dir=corpus_dir, shape="sft")

    rc_text = cli_main(["corpus", "inspect", str(corpus_dir), "--preview", "2"])
    assert rc_text == 0
    text_out = capsys.readouterr().out
    assert "preview:" in text_out
    assert "row 1:" in text_out
    assert "row 2:" in text_out
    assert "est. tokens" in text_out

    rc_json = cli_main(["corpus", "inspect", str(corpus_dir), "--preview", "2", "--json"])
    assert rc_json == 0
    json_out = json.loads(capsys.readouterr().out)
    assert len(json_out["preview"]) == 2
    assert json_out["preview"][0]["estimated_tokens"] > 0


def test_cli_export_kernel_kit_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``actuator export <run_dir> --kernel-kit --out <dest>`` packages a SHA-256 verified kit."""
    run_dir = tmp_path / "kopt_run"
    kernels_dir = run_dir / "kernels"
    kernels_dir.mkdir(parents=True)
    import hashlib

    kernel_src = "def rmsnorm(x): return x\n"
    (kernels_dir / "rmsnorm.py").write_text(kernel_src, encoding="utf-8")
    (run_dir / "kernel_opt_result.json").write_text(
        json.dumps(
            {
                "model_id": "Qwen/Qwen3-8B",
                "gpu_arch": "sm_90",
                "optimization_class": "parity_preserving",
                "verification_receipts": [
                    {
                        "op_family": "rmsnorm",
                        "kernel_sha256": hashlib.sha256(kernel_src.encode("utf-8")).hexdigest(),
                        "status": "PASS",
                        "correct": True,
                        "verdict": "PASS",
                        "all_stages_passed": True,
                        "speedup_vs_baseline": 1.35,
                        "physical_floor_ok": True,
                        "timing": {"median_us": 42.0, "baseline_us": 56.7},
                    }
                ],
                "parity": {
                    "mode": "within_dtype_tol",
                    "dtype": "bf16",
                    "num_prompts": 8,
                    "matched_prompts": 8,
                    "atol": 0.02,
                    "rtol": 0.02,
                    "top1_agreement": 0.995,
                },
            }
        ),
        encoding="utf-8",
    )

    dest = tmp_path / "exported_kit"
    rc = cli_main(["export", str(run_dir), "--kernel-kit", "--out", str(dest)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "serving-kit" in out
    assert (dest / "serving-kit" / "manifest.json").is_file()


def test_pipeline_forwards_init_adapter_across_all_allowed_kinds(tmp_path: Path) -> None:
    """``_compile_pipeline_step_recipe`` forwards ``init_adapter_path``,
    ``allow_init_adapter_mismatch``, and ``teacher_model_kind='init_adapter'``
    for every supported stage kind (not just harness GRPO).
    """
    stage1_adapter = tmp_path / "stage1_adapter"
    stage1_adapter.mkdir()

    # Check every pipeline-compilable kind in INIT_ADAPTER_ALLOWED_KINDS
    pipeline_cases: list[tuple[str, str, dict[str, Any]]] = [
        ("sft", "sft", {"dataset": "train.jsonl"}),
        ("dpo", "dpo", {"dataset": "prefs.jsonl"}),
        ("kto", "kto", {"dataset": "kto.jsonl"}),
        ("orpo", "orpo", {"dataset": "prefs.jsonl"}),
        ("grpo", "grpo", {"environment": "env:kernel-bench"}),
        ("sdft", "self_distill", {"dataset": "sdft.jsonl", "teacher_model_kind": "init_adapter"}),
        ("sdpo", "sdpo", {"environment": "env:kernel-bench", "teacher_model_kind": "init_adapter"}),
        ("trace_sft", "sft", {"dataset": "traces.jsonl"}),
    ]

    for step_kind, expected_tf_kind, extra_cfg in pipeline_cases:
        pipe = parse_pipeline_recipe(
            {
                "model": "Qwen/Qwen3-4B",
                "steps": [
                    {
                        "id": f"step_{step_kind}",
                        "kind": step_kind,
                        "config": {
                            "allow_init_adapter_mismatch": True,
                            **extra_cfg,
                        },
                        "recipe": {
                            "lora": {"r": 16, "alpha": 16, "targets": "shared-backbone"},
                            "budget": {"steps": 10},
                        },
                    }
                ],
            }
        )
        compiled = _compile_pipeline_step_recipe(
            pipe,
            pipe.steps[0],
            parent_out=tmp_path / "run",
            init_adapter_path=stage1_adapter,
        )
        assert compiled.transform.kind == expected_tf_kind
        assert compiled.transform.init_adapter_path == str(stage1_adapter)
        assert compiled.transform.allow_init_adapter_mismatch is True
        if extra_cfg.get("teacher_model_kind") == "init_adapter":
            assert compiled.transform.teacher_model_kind == "init_adapter"

    assert {"sft", "dpo", "simpo", "kto", "orpo", "grpo", "self_distill", "sdft", "sdpo"} <= set(
        INIT_ADAPTER_ALLOWED_KINDS
    )


def test_spend_scope_and_coopt_blocks_and_specialist_manifest(tmp_path: Path) -> None:
    """SpendLedger scope, CooptBlocksConfig parser, and cartridge/reward_head manifest checks."""
    # 1. SpendLedger bound via _pipeline_spend_scope
    rec = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {"kind": "sft", "dataset": "train.jsonl"},
            "budget": {"steps": 5, "max_cost_usd": 10.0, "gpu_hourly_usd": 3.6},
            "eval": {"mode": "none"},
        }
    )
    run_dir = tmp_path / "spend_run"
    run_dir.mkdir()
    assert active_spend_ledger() is None
    with _pipeline_spend_scope(rec, run_dir) as ledger:
        assert ledger is not None
        assert active_spend_ledger() is ledger
        assert ledger.max_cost_usd == 10.0
    assert active_spend_ledger() is None
    assert (run_dir / "spend.json").is_file()

    # 2. CooptBlocksConfig parser
    blocks = _parse_coopt_blocks_config(
        {
            "guard": {"enabled": True, "max_checklist_tokens": 256},
            "rrsi": True,
            "edg": {"enabled": True, "max_regression": 0.01},
        }
    )
    assert blocks is not None
    assert blocks.guard.enabled is True
    assert blocks.guard.max_checklist_tokens == 256
    assert blocks.rrsi.enabled is True
    assert blocks.edg.enabled is True
    assert set(blocks.enabled_blocks()) == {"guard_checklist", "rrsi_pruner", "edg_adapter"}

    # 3. verify_bundle_manifest accepts cartridge and reward_head
    for kind, cfg_name, head_name in (
        ("cartridge", "cartridge_config.json", "cartridge.safetensors"),
        ("reward_head", "reward_head_config.json", "reward_head.safetensors"),
    ):
        bdir = tmp_path / f"bundle_{kind}"
        bdir.mkdir()
        (bdir / cfg_name).write_text(json.dumps({"kind": kind}), encoding="utf-8")
        (bdir / head_name).write_bytes(b"stub-weights")
        manifest = {
            "schema": BUNDLE_MANIFEST_SCHEMA,
            "kind": kind,
            "config_file": cfg_name,
            "head_file": head_name,
            "eval_report_file": None,
            "files": {
                cfg_name: sha256_file(bdir / cfg_name),
                head_name: sha256_file(bdir / head_name),
            },
            "split_manifest_sha256": "0" * 64,
            "base_model": "Qwen/Qwen3-0.6B",
        }
        (bdir / "bundle_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        verified = verify_bundle_manifest(bdir, expected_kind=kind)
        assert verified["kind"] == kind


def test_all_catalog_recipes_validate_and_match_index() -> None:
    """Every catalog recipe across 12 categories validates cleanly and matches index.json."""
    index_data = json.loads((CATALOG_ROOT / "index.json").read_text(encoding="utf-8"))
    assert index_data["count"] >= 101
    assert len(index_data["recipes"]) == index_data["count"]
    assert set(index_data["categories"]) >= {"rsi", "kernels", "distill", "preference"}

    yaml_files = sorted(p.relative_to(CATALOG_ROOT).as_posix() for p in CATALOG_ROOT.rglob("*.yaml"))
    indexed_files = sorted(
        str(entry["path"]).removeprefix("recipes/catalog/") for entry in index_data["recipes"]
    )
    assert len(yaml_files) == index_data["count"]
    assert yaml_files == indexed_files

    for rel_path in yaml_files:
        full_path = CATALOG_ROOT / rel_path
        raw_doc = yaml.safe_load(full_path.read_text(encoding="utf-8"))
        if sequence.is_pipeline_document(raw_doc):
            loaded_seq = sequence.load_pipeline_recipe(full_path)
            assert loaded_seq is not None
            if rel_path == "kernels/kernel-opt-triton.yaml":
                rep = compat.validate_sequence(loaded_seq)
                assert rep.ok, f"{rel_path} failed sequence compat: {rep.issues}"
        else:
            loaded = load_recipe_or_pipeline(full_path)
            assert loaded is not None
            if rel_path in (
                "distill/context-cartridge.yaml",
                "preference/reward-specialist.yaml",
                "kernels/kernel-bench-rl.yaml",
            ):
                assert isinstance(loaded, ApplianceRecipe)
                rep = compat.validate_recipe_compatibility(loaded)
                assert rep.ok, f"{rel_path} failed compat: {rep.findings}"


def test_kernel_opt_failure_stops_pipeline_and_skips_remaining_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a kernel_opt step returns non-zero, remaining steps are marked skipped."""
    import actuator.kernels.cli as kcli
    from actuator.recipes.pipeline import run_pipeline_recipe

    monkeypatch.setattr(kcli, "run_kernel_opt_cli", lambda _args: 1)

    pipe = parse_pipeline_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "steps": [
                {
                    "id": "kopt_step",
                    "kind": "kernel_opt",
                    "config": {"model": "Qwen/Qwen3-0.6B"},
                },
                {
                    "id": "export_after",
                    "kind": "export",
                    "inputs": {"adapter": "kopt_step"},
                    "config": {},
                },
            ],
        }
    )
    res = run_pipeline_recipe(pipe, out_dir=tmp_path / "kopt_fail_run", overwrite=True)
    assert res.verdict == "failed"
    assert res.exit_code != 0
    step_map = {s["step_id"]: s for s in res.receipt["pipeline_steps"]}
    assert step_map["kopt_step"]["status"] == "failed"
    assert step_map["export_after"]["status"] == "skipped"


def test_spend_scope_nested_reuse_non_masking_and_reflection_metering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nested _pipeline_spend_scope reuses outer ledger, preserves inner exceptions, and reflection LM meters spend."""
    import os
    import urllib.request

    from actuator.audit.spend import SpendLedger, SpendLimitExceededError, use_spend_ledger
    from actuator.harness.refine import ReflectionLMConfig, make_openai_reflection_lm

    rec = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {"kind": "sft", "dataset": "train.jsonl"},
            "budget": {"steps": 5, "max_cost_usd": 5.0, "gpu_hourly_usd": 3.6},
            "eval": {"mode": "none"},
        }
    )
    outer_dir = tmp_path / "outer_spend"
    inner_dir = tmp_path / "inner_spend"
    outer_dir.mkdir()
    inner_dir.mkdir()

    # 1. Nested _pipeline_spend_scope reuses outer ledger and sets ACTUATOR_SPEND_LEDGER_PATH.
    with _pipeline_spend_scope(rec, outer_dir) as outer_ledger:
        assert outer_ledger is not None
        assert os.environ.get("ACTUATOR_SPEND_LEDGER_PATH") == str(outer_dir / "spend.json")
        with _pipeline_spend_scope(rec, inner_dir) as inner_ledger:
            assert inner_ledger is outer_ledger
    assert "ACTUATOR_SPEND_LEDGER_PATH" not in os.environ
    assert (outer_dir / "spend.json").is_file()

    # 2. Inner exception is never masked by finally even with tiny cap; spend.json still written.
    tight_rec = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {"kind": "sft", "dataset": "train.jsonl"},
            "budget": {"steps": 5, "max_cost_usd": 0.000001, "gpu_hourly_usd": 360000.0},
            "eval": {"mode": "none"},
        }
    )
    err_dir = tmp_path / "err_spend"
    err_dir.mkdir()
    with pytest.raises(RuntimeError, match="sentinel_inner_failure"):
        with _pipeline_spend_scope(tight_rec, err_dir):
            raise RuntimeError("sentinel_inner_failure")
    assert (err_dir / "spend.json").is_file()

    # 3. make_openai_reflection_lm meters paid calls against active_spend_ledger().
    class _FakeResp:
        status = 200

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [{"message": {"content": "clean reply"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
                }
            ).encode("utf-8")

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _FakeResp())
    lm = make_openai_reflection_lm(
        ReflectionLMConfig(
            model="gpt-4o-mini",
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            max_tokens=1000,
        )
    )
    ledger_ok = SpendLedger(max_cost_usd=1.0)
    with use_spend_ledger(ledger_ok):
        assert lm("hello") == "clean reply"
    assert ledger_ok.api_usd > 0.0
    assert ledger_ok.snapshot()["calls"] == 1

    ledger_tiny = SpendLedger(max_cost_usd=0.000001)
    with use_spend_ledger(ledger_tiny):
        with pytest.raises(SpendLimitExceededError):
            lm("hello")


def test_stages_accepts_scheduler_mode_and_forge_eval_command() -> None:
    """stages.py accepts scheduler_mode on harness_refine/coopt and eval_command/eval_env on forge."""
    pipe = parse_pipeline_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "steps": [
                {
                    "id": "refine_step",
                    "kind": "harness_refine",
                    "config": {
                        "engine": "gepa",
                        "scheduler_mode": "fork_and_flush",
                        "fork_branches": 2,
                        "fork_checkpoints": [0.33, 0.66],
                        "require_execution_evidence": True,
                    },
                },
                {
                    "id": "forge_step",
                    "kind": "forge",
                    "config": {
                        "eval_command": ["python3", "eval.py"],
                        "eval_env": "env:kernel-bench",
                    },
                },
            ],
        }
    )
    assert len(pipe.steps) == 2
    assert pipe.steps[0].config["scheduler_mode"] == "fork_and_flush"
    assert pipe.steps[1].config["eval_command"] == ["python3", "eval.py"]
    assert pipe.steps[1].config["eval_env"] == "env:kernel-bench"


def test_spend_scope_cross_process_cap_no_gpu_double_count_and_shared_pipeline_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Proves:
    (a) Child process $4 + parent $8 breaches $10 cap & final spend.json includes child spend;
    (b) Two pipeline steps share ONE $10 cap via run_pipeline_recipe;
    (c) GPU seconds are NOT double-counted between SpendLimitTrainerCallback and scope exit;
    (d) _resolve_auto_lr_recipe honors training.lr_mode: auto for actuator run.
    """
    import os
    import time

    from actuator.adapters.trl.appliance import _spend_limit_callback
    from actuator.audit.spend import (
        SPEND_LEDGER_PATH_ENV,
        ModelPrice,
        SpendLimitExceededError,
        active_spend_ledger,
    )
    from actuator.recipes.pipeline import _resolve_auto_lr_recipe, run_pipeline_recipe

    # (a) Child $4 + parent $8 breaches $10 cap & final spend.json includes child spend!
    rec_10 = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {"kind": "sft", "dataset": "train.jsonl"},
            "budget": {"steps": 5, "max_cost_usd": 10.0, "gpu_hourly_usd": 3.60},
            "eval": {"mode": "none"},
        }
    )
    run_a = tmp_path / "run_child_parent"
    run_a.mkdir()
    child_script = (
        "from actuator.audit.spend import active_spend_ledger\n"
        "led = active_spend_ledger()\n"
        "assert led is not None\n"
        # gpt-4o output is $10/1M -> 400k output tokens = $4.00
        "cost = led.reserve_and_record('gpt-4o', input_tokens=0, output_tokens=400_000)\n"
        "assert abs(cost - 4.0) < 1e-6, cost\n"
    )
    with pytest.raises(SpendLimitExceededError):
        with _pipeline_spend_scope(rec_10, run_a) as parent_ledger:
            assert parent_ledger is not None
            assert parent_ledger.ledger_path == run_a / "spend.json"
            proc = subprocess.run(
                [sys.executable, "-c", child_script],
                cwd=str(REPO_ROOT),
                env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, proc.stderr or proc.stdout
            # Parent attempts $8.00 -> $4.00 (child) + $8.00 (parent) = $12.00 > $10.00 -> MUST breach!
            parent_ledger.reserve_and_record("gpt-4o", input_tokens=0, output_tokens=800_000)

    saved_a = json.loads((run_a / "spend.json").read_text(encoding="utf-8"))
    assert saved_a["api_usd"] == pytest.approx(4.0, abs=1e-4)
    assert saved_a["stopped_budget"] is True

    # (b) Two pipeline steps share ONE $10 cap in run_pipeline_recipe!
    step_ledgers: list[Any] = []

    def _mock_step_executor(step_recipe: Any, *, out_dir: Path, **_kw: Any) -> Any:
        from actuator.recipes.pipeline import PipelineResult

        led = active_spend_ledger()
        assert led is not None
        step_ledgers.append(led)
        # Each step spends $6 -> step 1 succeeds ($6 <= $10), step 2 ($6 + $6 = $12 > $10) breaches!
        led.reserve_and_record("gpt-4o", input_tokens=0, output_tokens=600_000)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "adapter").mkdir(exist_ok=True)
        return PipelineResult(
            run_dir=out_dir,
            verdict="improved",
            receipt_path=None,
            artifact_path=out_dir / "adapter",
            exit_code=0,
            receipt={"ship_gate": {"verdict": "improved"}},
        )

    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]})
        + "\n",
        encoding="utf-8",
    )
    pipe_two = parse_pipeline_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "budget": {"max_cost_usd": 10.0},
            "steps": [
                {
                    "id": "step_one",
                    "kind": "sft",
                    "recipe": {
                        "transform": {"kind": "sft", "dataset": str(train_jsonl)},
                        "budget": {"steps": 2},
                        "eval": {"mode": "none"},
                    },
                },
                {
                    "id": "step_two",
                    "kind": "sft",
                    "recipe": {
                        "transform": {"kind": "sft", "dataset": str(train_jsonl)},
                        "budget": {"steps": 2},
                        "eval": {"mode": "none"},
                    },
                },
            ],
        }
    )
    run_b = tmp_path / "run_two_steps"
    with pytest.raises(SpendLimitExceededError):
        run_pipeline_recipe(pipe_two, out_dir=run_b, overwrite=True, step_executor=_mock_step_executor)
    assert len(step_ledgers) == 2
    assert step_ledgers[0] is step_ledgers[1]
    saved_b = json.loads((run_b / "spend.json").read_text(encoding="utf-8"))
    assert saved_b["api_usd"] == pytest.approx(6.0, abs=1e-4)
    assert saved_b["stopped_budget"] is True

    # (c) GPU seconds are NOT double-counted between SpendLimitTrainerCallback and scope exit!
    rec_gpu = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {"kind": "sft", "dataset": "train.jsonl"},
            "budget": {"steps": 5, "max_cost_usd": 100.0, "gpu_hourly_usd": 3600.0},
            "eval": {"mode": "none"},
        }
    )
    run_c = tmp_path / "run_gpu_no_double"
    run_c.mkdir()
    with _pipeline_spend_scope(rec_gpu, run_c) as gpu_ledger:
        assert gpu_ledger is not None
        cb = _spend_limit_callback(gpu_ledger, num_processes=1)
        ctrl = types.SimpleNamespace(should_training_stop=False)
        st = types.SimpleNamespace(is_world_process_zero=True)
        cb.on_train_begin(None, st, ctrl)
        # Simulate 10.0s of callback-metered GPU time while scope wall-clock is tiny (< 1s)
        cb._last_ts = time.monotonic() - 10.0
        cb.on_step_end(None, st, ctrl)
        after_cb_s = gpu_ledger.gpu_seconds
        assert after_cb_s >= 9.9
    saved_c = json.loads((run_c / "spend.json").read_text(encoding="utf-8"))
    # Must equal callback's ~10.0s, NOT ~10.0s + scope elapsed double-count!
    assert saved_c["gpu_seconds"] == pytest.approx(after_cb_s, abs=0.05)

    # (d) _resolve_auto_lr_recipe resolves training.learning_rate when training.lr_mode == "auto"
    auto_rec_default_bs = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            "transform": {"kind": "sft", "dataset": "train.jsonl"},
            "budget": {"steps": 5},
            "training": {"lr_mode": "auto"},
            "eval": {"mode": "none"},
        }
    )
    resolved_default = _resolve_auto_lr_recipe(auto_rec_default_bs, gpus=1)
    assert resolved_default.training is not None
    assert resolved_default.training.learning_rate == pytest.approx(2.0e-4)

    # With 4 GPUs (eff_batch = 8 * 4 = 32 -> 2x sqrt scale -> 4.0e-4)
    resolved_4gpu = _resolve_auto_lr_recipe(auto_rec_default_bs, gpus=4)
    assert resolved_4gpu.training is not None
    assert resolved_4gpu.training.learning_rate == pytest.approx(4.0e-4)

    # Explicit learning_rate is NEVER overwritten even when lr_mode == "auto"
    explicit_rec = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {"kind": "sft", "dataset": "train.jsonl"},
            "budget": {"steps": 5},
            "training": {"lr_mode": "auto", "learning_rate": 7.5e-5},
            "eval": {"mode": "none"},
        }
    )
    assert _resolve_auto_lr_recipe(explicit_rec, gpus=4).training.learning_rate == pytest.approx(7.5e-5)

    # Keep unused imports referenced cleanly
    assert SPEND_LEDGER_PATH_ENV and ModelPrice


def test_forge_pipeline_step_eval_env_string_and_unpromoted_fails_and_kernel_opt_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forge pipeline step passes eval_env as str, marks failed & skips remaining when
    overall_promoted=False; kernel_opt refuses dead verifier/proposer keys and forwards real inputs."""
    import actuator.harness.forge as forge_mod
    import actuator.kernels.cli as kcli
    from pydantic import ValidationError
    from actuator.recipes.pipeline import run_pipeline_recipe

    captured_cfg: list[Any] = []
    captured_runner: list[Any] = []

    def _fake_run_forge(cfg: Any, *, runner: Any) -> Any:
        captured_cfg.append(cfg)
        captured_runner.append(runner)
        return types.SimpleNamespace(
            overall_promoted=False,
            stopped_reason="no_verified_promotion",
            lineage=types.SimpleNamespace(current_champion="Qwen/Qwen3-0.6B"),
            to_dict=lambda: {"overall_promoted": False, "stopped_reason": "no_verified_promotion"},
        )

    monkeypatch.setattr(forge_mod, "run_forge", _fake_run_forge)

    pipe_forge = parse_pipeline_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "steps": [
                {
                    "id": "forge_run",
                    "kind": "forge",
                    "config": {
                        "eval_env": "env:kernel-bench",
                        "max_generations": 1,
                    },
                },
                {
                    "id": "export_after",
                    "kind": "export",
                    "inputs": {"adapter": "forge_run"},
                    "config": {},
                },
            ],
        }
    )
    res_forge = run_pipeline_recipe(pipe_forge, out_dir=tmp_path / "forge_fail", overwrite=True)
    assert len(captured_cfg) == 1
    assert captured_cfg[0].eval_env == "env:kernel-bench"
    assert captured_runner[0].eval_env == "env:kernel-bench"
    assert res_forge.verdict == "failed"
    assert res_forge.exit_code != 0
    step_map = {s["step_id"]: s for s in res_forge.receipt["pipeline_steps"]}
    assert step_map["forge_run"]["status"] == "failed"
    assert step_map["export_after"]["status"] == "skipped"

    # kernel_opt refuses dead unconsumed verifier/proposer keys
    for dead_key in ("verifier", "proposer"):
        with pytest.raises(ValidationError, match=dead_key):
            parse_pipeline_recipe(
                {
                    "model": "Qwen/Qwen3-0.6B",
                    "steps": [
                        {
                            "id": "kopt_bad",
                            "kind": "kernel_opt",
                            "config": {dead_key: "dead_value"},
                        }
                    ],
                }
            )

    # kernel_opt forwards events_json / candidates_dir cleanly to run_kernel_opt_cli
    seen_kargs: list[Any] = []
    monkeypatch.setattr(kcli, "run_kernel_opt_cli", lambda a: (seen_kargs.append(a), 0)[1])
    pipe_kopt = parse_pipeline_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "steps": [
                {
                    "id": "kopt_prof",
                    "kind": "kernel_opt",
                    "config": {
                        "events_json": str(tmp_path / "events.json"),
                        "hidden_size": 2048,
                    },
                },
                {
                    "id": "kopt_bench",
                    "kind": "kernel_opt",
                    "config": {
                        "action": "bench",
                        "candidates_dir": str(tmp_path / "cands"),
                        "target_families": ["rmsnorm", "softmax"],
                    },
                },
            ],
        }
    )
    res_kopt = run_pipeline_recipe(pipe_kopt, out_dir=tmp_path / "kopt_ok", overwrite=True)
    assert res_kopt.exit_code == 0
    assert seen_kargs[0].kernel_opt_action == "profile"
    assert seen_kargs[0].events_json == str(tmp_path / "events.json")
    assert seen_kargs[0].hidden_size == 2048
    assert seen_kargs[1].kernel_opt_action == "bench"
    assert seen_kargs[1].candidates_dir == str(tmp_path / "cands")
    assert seen_kargs[1].families == "rmsnorm,softmax"


def test_launch_relaunch_opens_spend_scope_across_reference_train_and_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cli/launch._relaunch opens a shared spend scope wrapping measure_reference, launched child
    training (propagating ACTUATOR_SPEND_LEDGER_PATH), and after_training."""
    import os

    from actuator.audit.spend import SPEND_LEDGER_PATH_ENV, active_spend_ledger
    from actuator.cli import launch

    run_dir = tmp_path / "launched_run"
    run_dir.mkdir()
    rec = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {"kind": "sft", "dataset": "train.jsonl"},
            "budget": {"steps": 2, "max_cost_usd": 10.0, "gpu_hourly_usd": 3.6},
            "eval": {"mode": "strict"},
        }
    )

    events: list[tuple[str, Any]] = []

    fake_pipe = types.SimpleNamespace(
        _pipeline_spend_scope=_pipeline_spend_scope,
        RUN_ARTIFACTS=(),
        REFUSED_FILE="refused.txt",
        PHASES_FILE="phases.log",
        TRAINING_STAGE_ENV="ACTUATOR_TRAINING_STAGE",
        SPLIT_ENV="ACTUATOR_SPLIT",
        PROGRESS_FILE="metrics.jsonl",
        SCORED_EXPORT="export-native.scoring",
        _ADVISED=[],
        ChildFailed=RuntimeError,
        claim_run_dir=lambda *_a, **_kw: run_dir,
        plan_held_out=lambda _r: None,
        write_held_out=lambda r, _h, _d, processes=1: (r, None),
        reference_was_cached=lambda: False,
        measure_reference=lambda r, *_a, **_kw: (
            events.append(("measure_reference", active_spend_ledger())),
            active_spend_ledger().reserve_and_record("gpt-4o", 0, 100_000),  # $1.00
            r,
        )[2],
        after_training=lambda *_a, **_kw: (
            events.append(("after_training", active_spend_ledger())),
            active_spend_ledger().reserve_and_record("gpt-4o", 0, 200_000),  # $2.00
            0,
        )[2],
    )
    # _relaunch imports `from actuator.recipes import pipeline` locally; patch its functions directly
    import actuator.recipes.pipeline as real_pipe

    monkeypatch.setattr(real_pipe, "claim_run_dir", fake_pipe.claim_run_dir)
    monkeypatch.setattr(real_pipe, "plan_held_out", fake_pipe.plan_held_out)
    monkeypatch.setattr(real_pipe, "write_held_out", fake_pipe.write_held_out)
    monkeypatch.setattr(real_pipe, "reference_was_cached", fake_pipe.reference_was_cached)
    monkeypatch.setattr(real_pipe, "measure_reference", fake_pipe.measure_reference)
    monkeypatch.setattr(real_pipe, "after_training", fake_pipe.after_training)
    monkeypatch.setattr(launch, "pin_one_card", lambda **_kw: None)
    monkeypatch.setattr(launch, "check", lambda *_a, **_kw: [("0", 24.0)])
    monkeypatch.setattr(launch, "check_before_download", lambda *_a, **_kw: None)
    monkeypatch.setattr(launch, "_refuse_before_spending", lambda *_a, **_kw: None)
    monkeypatch.setattr(launch, "_plan_run", lambda *_a, **_kw: None)
    monkeypatch.setattr(launch, "_run_argv", lambda *_a, **_kw: ["run", "r.yaml"])
    monkeypatch.setattr(launch, "playing", lambda: {})
    monkeypatch.setattr(launch, "after_playing", lambda: None)
    import actuator.cli.live as cli_live

    monkeypatch.setattr(cli_live, "progress", lambda *_a, **_kw: None)
    monkeypatch.setattr(launch, "_exit_code", lambda code, *_a, **_kw: code)

    def _fake_call(_cmd: Any, *, env: dict[str, str], **_kw: Any) -> int:
        events.append(("train_env_path", env.get(SPEND_LEDGER_PATH_ENV)))
        # Simulate child writing $3.00 to the shared spend ledger file
        assert env.get(SPEND_LEDGER_PATH_ENV) == str(run_dir / "spend.json")
        led = active_spend_ledger()
        assert led is not None
        led.reserve_and_record("gpt-4o", 0, 300_000)  # $3.00
        return 0

    monkeypatch.setattr(launch, "_call", _fake_call)
    args = types.SimpleNamespace(
        recipe="r.yaml",
        out=str(run_dir),
        overwrite=False,
        new_run_id=None,
        gpus=1,
        verbose=False,
        no_cache=True,
        strict_gate=False,
        verify_export=False,
        no_eval=False,
    )
    rc = launch._relaunch(args, rec)
    assert rc == 0
    assert [e[0] for e in events] == ["measure_reference", "train_env_path", "after_training"]
    assert events[0][1] is events[2][1]
    assert events[1][1] == str(run_dir / "spend.json")
    assert SPEND_LEDGER_PATH_ENV not in os.environ
    saved = json.loads((run_dir / "spend.json").read_text(encoding="utf-8"))
    assert saved["api_usd"] == pytest.approx(6.0, abs=1e-4)

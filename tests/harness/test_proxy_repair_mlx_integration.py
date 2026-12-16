"""End-to-end integration tests for capture proxy, trace repair, SkillOpt-Sleep, MLX harness RL, and group judging."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

import actuator
from actuator.cli import _main as cli_main
from actuator.data import rows as data_rows
from actuator.errors import ActuatorRefusal
from actuator.eval import spec as eval_spec
from actuator.harness.trace_repair import TraceRepairConfig
from actuator.probes.group_judge import GroupJudgeConfig
from actuator.probes.judge import judge_reward, parse_judge_spec
from actuator.probes.reward import reward_functions, spec_problem
from actuator.proxy.store import ProxyStore, TurnRecord
from actuator.recipes.catalog import fetch_catalog, list_catalog
from actuator.recipes.compat import _model_family, check_compatibility
from actuator.recipes.hardware import Machine, hardware_recipe_refusal
from actuator.recipes.pipeline import (
    EXIT_OK,
    PipelineResult,
    load_recipe_or_pipeline,
    run_pipeline_recipe,
    validate_document,
)
from actuator.recipes.schema import parse_recipe
from actuator.recipes.stages import (
    AGENT_TASKS_PLATFORM_CODE,
    EXECUTABLE_BLOCK_KINDS,
    UNSHIPPED_BLOCK_KINDS,
    PipelineRecipe,
    StageArtifactRef,
    StepSpec,
    is_local_mlx_harness_step,
    runs_agent_tasks,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_HARNESS_DIR = REPO_ROOT / "recipes" / "catalog" / "harness"
_FAKE_SECRET = "sk-proj-" + "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"


def _seed_proxy_sqlite(db_path: Path, *, weight_eligible: bool = True, acl_scope: str = "org") -> Path:
    """Create a real ProxyStore SQLite DB with a secret-bearing failed session and a clean passing session."""
    store = ProxyStore(db_path, default_acl_scope=acl_scope, default_weight_eligible=weight_eligible)
    try:
        # Session 1: contains a secret token AND a failing tool turn (exit_code=1).
        req_msgs_1 = [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": f"Fix tests in app.py using token {_FAKE_SECRET}"},
        ]
        store.record_turn(
            TurnRecord(
                session_id="sess_fail_1",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                model="Qwen/Qwen3-4B",
                messages=req_msgs_1,
                assistant_text="Running pytest on wrong path.",
                tool_calls=[
                    {
                        "id": "call_bad_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"cmd": "pytest wrong.py"}'},
                    }
                ],
                status_code=200,
                acl_scope=acl_scope,
                weight_eligible=weight_eligible,
                metadata={"task_id": "task_train_1", "passed": False, "reward": 0.0},
            ),
            wait=True,
        )
        req_msgs_2 = [
            *req_msgs_1,
            {
                "role": "assistant",
                "content": "Running pytest on wrong path.",
                "tool_calls": [
                    {
                        "id": "call_bad_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"cmd": "pytest wrong.py"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_bad_1",
                "name": "bash",
                "content": "FileNotFoundError: wrong.py not found (exit_code=1)",
            },
        ]
        store.record_turn(
            TurnRecord(
                session_id="sess_fail_1",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                model="Qwen/Qwen3-4B",
                messages=req_msgs_2,
                assistant_text="I could not find wrong.py.",
                status_code=200,
                acl_scope=acl_scope,
                weight_eligible=weight_eligible,
                metadata={"task_id": "task_train_1", "passed": False, "reward": 0.0},
            ),
            wait=True,
        )

        # Session 2: clean passing trajectory.
        store.record_turn(
            TurnRecord(
                session_id="sess_pass_1",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                model="Qwen/Qwen3-4B",
                messages=[
                    {"role": "system", "content": "You are a coding assistant."},
                    {"role": "user", "content": "Inspect app.py and run pytest."},
                ],
                assistant_text="Ran pytest app.py and all checks passed.",
                status_code=200,
                acl_scope=acl_scope,
                weight_eligible=weight_eligible,
                metadata={"task_id": "task_train_2", "passed": True, "reward": 1.0},
            ),
            wait=True,
        )
    finally:
        store.close()
    return db_path


# ---------------------------------------------------------------------------
# 1. Proxy SQLite -> load_traces -> build_trace_repair_dataset -> rows.validate
# ---------------------------------------------------------------------------


def test_proxy_sqlite_to_trace_repair_to_rows_validate_end_to_end(tmp_path: Path) -> None:
    db_path = _seed_proxy_sqlite(tmp_path / "captures.sqlite", weight_eligible=True, acl_scope="org")

    traces = actuator.load_traces(db_path, format="auto", acl_scope="org", weight_eligible=True)
    assert len(traces) == 2
    assert all(_FAKE_SECRET not in json.dumps(t.to_dict()) for t in traces)
    assert any(t.passed is False and t.task_id == "task_train_1" and len(t.turns) >= 4 for t in traces)
    assert any(t.passed is True and t.task_id == "task_train_2" and len(t.turns) >= 3 for t in traces)

    def _rewriter(_trace: Any, _t_idx: int, _msgs: list[dict[str, Any]], _ctx: str) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": "Running pytest on app.py instead.",
            "tool_calls": [
                {
                    "id": "call_fix_1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": {"cmd": "pytest app.py"}},
                }
            ],
        }

    def _verifier(_trace: Any, _t_idx: int, _rewritten: dict[str, Any], n: int) -> list[bool]:
        return [True] * n

    out_jsonl = tmp_path / "repaired.jsonl"
    summary = actuator.repair_traces(
        traces,
        out_jsonl,
        config=TraceRepairConfig(verification_mode="verified", require_weight_eligible=True),
        continuation_verifier=_verifier,
        rewriter_fn=_rewriter,
    )
    assert summary.repaired_count == 1
    assert summary.passing_count == 1
    assert summary.total_exported == 2
    assert summary.effective_acl_scope == "org"

    raw_text = out_jsonl.read_text(encoding="utf-8")
    assert _FAKE_SECRET not in raw_text

    # Validate emitted JSONL directly through Actuator's SFT row validator.
    validated = data_rows.validate(out_jsonl, kind="sft")
    assert validated.shape == "prompt-completion"
    assert len(validated.rows) == 2
    for row in validated.rows:
        assert "messages" not in row
        assert isinstance(row["prompt"], list) and len(row["prompt"]) >= 1
        assert isinstance(row["completion"], list) and len(row["completion"]) == 1
        assert row["completion"][0]["role"] == "assistant"


# ---------------------------------------------------------------------------
# 2. CLI `actuator proxy` subcommand & zero-heavy-import boundary
# ---------------------------------------------------------------------------


def test_cli_proxy_registration_help_export_and_import_purity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert len(cli_main.PRIMARY_COMMANDS) == 10
    more_names = [name for name, _ in cli_main.MORE_COMMANDS]
    assert "proxy" in more_names

    # `actuator proxy --help` exits 0 cleanly and exposes all 4 subcommands.
    parser = cli_main.build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["proxy", "--help"])
    assert exc_info.value.code == 0
    help_out = capsys.readouterr().out
    for action in ("start", "status", "export", "inspect"):
        assert action in help_out

    # `actuator proxy export` exports a real SQLite capture DB to JSONL cleanly via main().
    db_path = _seed_proxy_sqlite(tmp_path / "cli_captures.sqlite")
    export_path = tmp_path / "exported.jsonl"
    rc = cli_main.main(["proxy", "export", "--db", str(db_path), "--out", str(export_path), "--json"])
    assert rc == 0
    exported_summary = json.loads(capsys.readouterr().out)
    assert exported_summary["sessions"] == 2
    assert exported_summary["turns"] == 3
    assert export_path.is_file()
    assert _FAKE_SECRET not in export_path.read_text(encoding="utf-8")
    # Exported proxy JSONL round-trips directly back through load_traces() with auto-detection!
    roundtripped = actuator.load_traces(export_path, format="auto")
    assert len(roundtripped) == 2
    assert any(len(t.turns) >= 4 for t in roundtripped)

    # Fresh subprocess: `import actuator` and `actuator --help` load ZERO heavy deps.
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    probe_code = (
        "import sys, actuator\n"
        "forbidden_sdk = ('torch', 'mlx', 'starlette', 'uvicorn', 'httpx', 'harbor', 'openenv', 'actuator.server')\n"
        "loaded_sdk = [m for m in forbidden_sdk if m in sys.modules]\n"
        "assert not loaded_sdk, f'Heavy modules loaded on import actuator: {loaded_sdk}'\n"
        "for attr in ('load_traces', 'repair_traces', 'run_skillopt_sleep', 'group_judge_reward'):\n"
        "    assert callable(getattr(actuator, attr)), attr\n"
        "loaded_after_sdk = [m for m in forbidden_sdk if m in sys.modules]\n"
        "assert not loaded_after_sdk, f'Heavy modules loaded after SDK lazy attrs: {loaded_after_sdk}'\n"
        "from actuator.cli._main import build_parser\n"
        "build_parser()\n"
        "forbidden_cli = ('torch', 'mlx', 'starlette', 'uvicorn', 'httpx', 'harbor', 'openenv')\n"
        "loaded_cli = [m for m in forbidden_cli if m in sys.modules]\n"
        "assert not loaded_cli, f'Heavy modules loaded on build_parser: {loaded_cli}'\n"
        "print('PURE_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert proc.stdout.strip() == "PURE_OK"


# ---------------------------------------------------------------------------
# 3. Full `judge:group:<model>` dispatch & same-family / self-judge guards
# ---------------------------------------------------------------------------


def test_judge_group_dispatch_and_same_family_self_judge_guards() -> None:
    # 3a. eval/spec.py intercepts judge:group: BEFORE judge:
    spec_group = "judge:group:llama-3.1-8b?permutations=2"
    assert eval_spec.GROUP_JUDGE == "judge:group:"
    assert eval_spec.group_judge_target(spec_group) == "llama-3.1-8b?permutations=2"
    assert eval_spec.judge_target(spec_group) is None
    assert not eval_spec.is_pack(spec_group)
    assert eval_spec.prompts_for(spec_group) == []
    assert eval_spec.judge_target("judge:gpt-4o-mini") == "gpt-4o-mini"

    # 3b. probes/judge.py & probes/reward.py delegate judge:group: to group_judge
    cfg = parse_judge_spec(spec_group)
    assert isinstance(cfg, GroupJudgeConfig)
    assert cfg.model == "llama-3.1-8b"
    assert cfg.num_permutations == 2

    assert spec_problem(spec_group) is None
    assert spec_problem("judge:group:llama-3.1-8b?permutations=1") is not None

    funcs, weights = reward_functions(spec_group, [])
    assert weights is None
    assert len(funcs) == 1
    assert funcs[0].__name__.startswith("group_judge_")

    def _mock_transport(_url: str, payload: Any, _headers: Any, _timeout: float) -> dict[str, Any]:
        # Score candidates deterministically by text length (order-independent after unpermuting).
        msg = payload["messages"][-1]["content"]
        blocks = msg.split("### Candidate ")[1:]
        scores = [0.9 if "detailed" in b else 0.2 for b in blocks]
        return {"choices": [{"message": {"content": json.dumps({"scores": scores, "reason": "ok"})}}]}

    fn = judge_reward(spec_group, transport=_mock_transport)
    out_scores = fn(["short", "detailed answer"], prompts=["p1", "p1"])
    assert len(out_scores) == 2
    assert out_scores[1] is not None and out_scores[0] is not None
    assert math.isclose(out_scores[1], 0.9, abs_tol=1e-6)
    assert math.isclose(out_scores[0], 0.2, abs_tol=1e-6)

    # 3c. SDK, CLI, and schema refuse judge:group: as a pairwise eval mode
    with pytest.raises(ActuatorRefusal, match="relative group GRPO reward"):
        actuator._split_eval_mode_and_judge("judge:group:llama-3.1-8b", None)
    with pytest.raises(ActuatorRefusal, match="relative group GRPO reward"):
        cli_main.resolve_eval_flags(
            type("Args", (), {"command": "train", "eval": "judge:group:llama-3.1-8b", "judge": None})()
        )
    with pytest.raises(ValueError, match="judge:group:"):
        parse_recipe(
            {
                "model": "Qwen/Qwen3-4B",
                "transform": {"kind": "sft", "dataset": "train.jsonl"},
                "budget": {"steps": 10},
                "eval": {"mode": "judge:group:llama-3.1-8b"},
            }
        )

    # 3d. compat._model_family strips ?query BEFORE @ and /
    assert _model_family("judge:group:qwen3-4b?rubric=foo/bar") == ("qwen3-4b", "qwen")
    assert _model_family("judge:group:Qwen/Qwen3-4B@http://127.0.0.1:8000/v1?rubric=a/b") == (
        "qwen3-4b",
        "qwen",
    )

    # 3e. compat.py Rule 14 refuses policy self-judge (even with ?rubric=a/b), Verdict same-family, and efficiency_weight > 0
    pipe_self_judge = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="rl",
                kind="grpo",
                config={
                    "reward": "judge:group:qwen3-4b?rubric=a/b",
                    "efficiency_weight": 0.1,
                },
            ),
            StepSpec(id="ver", kind="eval_harness", config={"judge": "Qwen/Qwen3-8B"}),
        ),
    )
    rep_bad = check_compatibility(pipe_self_judge)
    incompat = {f.code for f in rep_bad.incompatible}
    assert not rep_bad.ok
    assert "judge_group_same_family_as_policy" in incompat
    assert "judge_group_same_family_as_verdict" in incompat
    assert "efficiency_shaper_with_group_judge" in incompat

    # Cross-family group judge (Llama) for Qwen policy + Claude Verdict with efficiency_weight=0 passes cleanly.
    pipe_cross = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="rl",
                kind="grpo",
                config={"reward": "judge:group:llama-3.1-8b?permutations=2", "efficiency_weight": 0.0},
            ),
            StepSpec(id="ver", kind="eval_harness", config={"judge": "claude-sonnet-4"}),
        ),
    )
    rep_ok = check_compatibility(pipe_cross)
    assert rep_ok.ok


# ---------------------------------------------------------------------------
# 4. Catalog recipes validation, platform gates, and unshipped invariants
# ---------------------------------------------------------------------------


def test_catalog_recipes_validate_and_platform_gates_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    mac_hw = Machine("mps", (64.0,))
    cuda_hw = Machine("cuda", (24.0,), ("RTX-3090",), (24.0,))
    cpu_hw = Machine("cpu")

    # Verify catalog index exposes all 3 new harness recipes + existing 5 = 8 total.
    harness_entries = list_catalog(category="harness")
    ids = {e["id"] for e in harness_entries}
    assert {
        "harness/proxy-trace-repair",
        "harness/sleep-skillopt-offline",
        "harness/mlx-harness-adapter-mac",
    } <= ids
    for rid in ids:
        assert fetch_catalog(rid).is_file()

    # Load all 3 new recipes + 1 Harbor container recipe.
    repair_recipe = load_recipe_or_pipeline(CATALOG_HARNESS_DIR / "proxy-trace-repair.yaml")
    sleep_recipe = load_recipe_or_pipeline(CATALOG_HARNESS_DIR / "sleep-skillopt-offline.yaml")
    mlx_recipe = load_recipe_or_pipeline(CATALOG_HARNESS_DIR / "mlx-harness-adapter-mac.yaml")
    harbor_recipe = load_recipe_or_pipeline(CATALOG_HARNESS_DIR / "harness-adapter-local-1gpu.yaml")

    assert not runs_agent_tasks(repair_recipe)
    assert not runs_agent_tasks(sleep_recipe)
    assert not runs_agent_tasks(mlx_recipe)
    assert runs_agent_tasks(harbor_recipe)
    assert is_local_mlx_harness_step(mlx_recipe.steps[0])

    # proxy-trace-repair validates cleanly on BOTH Linux CUDA and Apple Silicon MLX.
    assert check_compatibility(repair_recipe, hardware=mac_hw).ok
    assert check_compatibility(repair_recipe, hardware=cuda_hw).ok
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: mac_hw)
    assert hardware_recipe_refusal(repair_recipe) is None
    validate_document(repair_recipe)
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: cuda_hw)
    assert hardware_recipe_refusal(repair_recipe) is None
    validate_document(repair_recipe)

    # sleep-skillopt-offline validates cleanly on Mac, CUDA, and CPU.
    for hw in (mac_hw, cuda_hw, cpu_hw):
        assert check_compatibility(sleep_recipe, hardware=hw).ok
        monkeypatch.setattr("actuator.recipes.hardware.detect", lambda _h=hw: _h)
        assert hardware_recipe_refusal(sleep_recipe) is None
        validate_document(sleep_recipe)

    # mlx-harness-adapter-mac validates cleanly on Mac, refuses on Linux CUDA / CPU.
    assert check_compatibility(mlx_recipe, hardware=mac_hw).ok
    assert not check_compatibility(mlx_recipe, hardware=cuda_hw).ok
    assert not check_compatibility(mlx_recipe, hardware=cpu_hw).ok
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: mac_hw)
    assert hardware_recipe_refusal(mlx_recipe) is None
    validate_document(mlx_recipe)
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: cuda_hw)
    assert hardware_recipe_refusal(mlx_recipe) is not None

    # Harbor container recipe STILL cleanly refuses on macOS with agent_tasks_need_linux!
    monkeypatch.setattr("actuator.harness.contracts.container_runs_refusal", lambda: "Agent tasks run only on Linux with Docker.")
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: mac_hw)
    refusal = hardware_recipe_refusal(harbor_recipe)
    assert refusal is not None
    assert refusal.code == AGENT_TASKS_PLATFORM_CODE
    with pytest.raises(ActuatorRefusal) as exc_info:
        validate_document(harbor_recipe)
    assert exc_info.value.code == AGENT_TASKS_PLATFORM_CODE

    # Unshipped invariant: zero overlap with EXECUTABLE_BLOCK_KINDS; unwired kinds remain unshipped.
    assert EXECUTABLE_BLOCK_KINDS.isdisjoint(UNSHIPPED_BLOCK_KINDS)
    for unwired in ("capture", "judge_group", "joint_evo2", "guard_checklist"):
        assert unwired in UNSHIPPED_BLOCK_KINDS


# ---------------------------------------------------------------------------
# 5. Live pipeline.py execution of `trace_repair`, `trace_sft`, and `skillopt_sleep`
# ---------------------------------------------------------------------------


def test_pipeline_executes_trace_repair_trace_sft_and_skillopt_sleep(tmp_path: Path) -> None:
    # Seed a local JSONL trace with a failing tool turn + a passing trace (explicitly weight_eligible).
    trace_file = tmp_path / "captured.jsonl"
    records = [
        {
            "session_id": "s_fail",
            "turn_id": "turn_fail_1",
            "task_id": "train_t1",
            "passed": False,
            "reward": 0.0,
            "acl_scope": "org",
            "weight_eligible": True,
            "dialect": "openai_chat",
            "model": "Qwen/Qwen3-4B",
            "messages": [
                {"role": "system", "content": "Solve coding tasks."},
                {"role": "user", "content": "Run unit tests in tests/test_app.py."},
                {
                    "role": "assistant",
                    "content": "Calling bash with wrong path.",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"cmd": "pytest missing.py"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "name": "bash",
                    "content": "FileNotFoundError: missing.py (exit_code=1)",
                },
            ],
            "assistant_text": "Tests failed.",
        },
        {
            "session_id": "s_pass",
            "turn_id": "turn_pass_1",
            "task_id": "train_t2",
            "passed": True,
            "reward": 1.0,
            "acl_scope": "org",
            "weight_eligible": True,
            "dialect": "openai_chat",
            "model": "Qwen/Qwen3-4B",
            "messages": [
                {"role": "system", "content": "Solve coding tasks."},
                {"role": "user", "content": "Check status."},
            ],
            "assistant_text": "All tests pass.",
        },
    ]
    trace_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    # 5a. Execute `trace_repair` -> `trace_sft` through `run_pipeline_recipe`.
    compiled_sft_seen: list[Any] = []

    def _fake_sft_executor(recipe: Any, *, out_dir: Path, overwrite: bool = True, verbose: bool = False) -> PipelineResult:
        _ = (overwrite, verbose)
        compiled_sft_seen.append(recipe)
        adapter_dir = out_dir / "export-adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")
        return PipelineResult(
            run_dir=out_dir,
            verdict="improved",
            receipt_path=None,
            artifact_path=adapter_dir,
            exit_code=EXIT_OK,
            receipt=None,
        )

    def _rewriter(_trace: Any, _t_idx: int, _msgs: list[dict[str, Any]], _ctx: str) -> dict[str, Any]:
        return {"role": "assistant", "content": "Run `pytest tests/test_app.py` instead."}

    repair_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        acl_scope="org",
        steps=(
            StepSpec(
                id="repair",
                kind="trace_repair",
                config={
                    "traces": str(trace_file),
                    "trace_format": "proxy_jsonl",
                    "verification_mode": "unverified_offline",
                    "require_weight_eligible": True,
                    "max_repaired": 10,
                    "max_passing": 5,
                },
            ),
            StepSpec(
                id="train_sft",
                kind="trace_sft",
                inputs={"traces": StageArtifactRef(from_step="repair", artifact="traces")},
                config={"require_weight_eligible": True},
                recipe={
                    "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
                    "transform": {"kind": "sft"},
                    "budget": {"steps": 4},
                    "eval": {"mode": "none"},
                    "export": {"format": "adapter"},
                },
            ),
        ),
        deliver="train_sft",
        report=str(tmp_path / "run_repair"),
    )
    res_repair = run_pipeline_recipe(
        repair_pipe,
        out_dir=tmp_path / "run_repair",
        overwrite=True,
        rewriter_fn=_rewriter,
        step_executor=_fake_sft_executor,
    )
    assert res_repair.exit_code == EXIT_OK
    assert res_repair.receipt_path is not None and res_repair.receipt_path.is_file()
    assert len(compiled_sft_seen) == 1
    assert compiled_sft_seen[0].transform.kind == "sft"
    assert compiled_sft_seen[0].trainer_settings.assistant_only_loss is False
    repaired_ds = Path(compiled_sft_seen[0].transform.dataset)
    assert repaired_ds.is_file()
    assert data_rows.validate(repaired_ds, kind="sft").shape == "prompt-completion"
    assert (tmp_path / "run_repair" / "steps" / "repair" / "trace_repair_manifest.json").is_file()

    # 5b. Execute `skillopt_sleep` offline (proposal_only=True) through `run_pipeline_recipe`.
    skill_body = " ".join(
        [
            "# Reusable Harness Debugging Skill",
            "Always verify file existence before invoking test runners.",
        ]
        + ["Inspect repository layout and confirm exact paths before running bash commands."] * 45
    )

    def _proposer(_cur: str, _clusters: Any, _notes: list[str]) -> str:
        return skill_body

    sleep_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        acl_scope="org",
        steps=(
            StepSpec(
                id="sleep",
                kind="skillopt_sleep",
                config={
                    "traces": str(trace_file),
                    "trace_format": "proxy_jsonl",
                    "skill_relative_path": "skills/harness_skill.md",
                    "skill_min_tokens": 50,
                    "skill_max_tokens": 1500,
                    "target_acl_scope": "org",
                    "proposal_only": True,
                    "train_ids": ["train_t1", "train_t2"],
                    "dev_ids": ["dev_t1"],
                    "test_ids": ["test_t1"],
                },
            ),
        ),
        deliver="sleep",
        report=str(tmp_path / "run_sleep"),
    )
    res_sleep = run_pipeline_recipe(
        sleep_pipe,
        out_dir=tmp_path / "run_sleep",
        overwrite=True,
        proposer_fn=_proposer,
    )
    assert res_sleep.exit_code == EXIT_OK
    sleep_report_path = tmp_path / "run_sleep" / "steps" / "sleep" / "sleep_report.json"
    assert sleep_report_path.is_file()
    sleep_report = json.loads(sleep_report_path.read_text(encoding="utf-8"))
    assert sleep_report["promoted"] is False
    assert sleep_report["semantic_floor_verified"] is False
    assert len(sleep_report["clusters"]) >= 1
    assert sleep_report["artifact"]["engine"] == "skillopt"
    # Proposal-only / unpromoted runs keep proposals under steps/ and never export harness_patch.
    assert (
        tmp_path / "run_sleep" / "steps" / "sleep" / "skillopt_sleep_proposal" / "skills" / "harness_skill.md"
    ).is_file()
    assert not (tmp_path / "run_sleep" / "harness_patch").exists()
    assert res_sleep.artifact_path is None
    assert res_sleep.receipt is not None
    assert res_sleep.receipt["export"]["performed"] is False
    assert res_sleep.receipt["export"]["path"] is None

    # 5c. Dev/test task-ID leakage into skillopt_sleep is refused fail-closed!
    leaky_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        acl_scope="org",
        steps=(
            StepSpec(
                id="sleep",
                kind="skillopt_sleep",
                config={
                    "traces": str(trace_file),
                    "trace_format": "proxy_jsonl",
                    "proposal_only": True,
                    "train_ids": ["train_t2"],
                    "dev_ids": ["train_t1"],
                    "test_ids": ["test_t1"],
                },
            ),
        ),
        deliver="sleep",
        report=str(tmp_path / "run_sleep_leaky"),
    )
    with pytest.raises(ActuatorRefusal, match="intersect held-out split"):
        run_pipeline_recipe(
            leaky_pipe,
            out_dir=tmp_path / "run_sleep_leaky",
            overwrite=True,
            proposer_fn=_proposer,
        )

    # 5d. Verify all 3 new catalog YAML files parse cleanly with PyYAML as well.
    for name in (
        "proxy-trace-repair.yaml",
        "sleep-skillopt-offline.yaml",
        "mlx-harness-adapter-mac.yaml",
    ):
        parsed = yaml.safe_load((CATALOG_HARNESS_DIR / name).read_text(encoding="utf-8"))
        assert isinstance(parsed, dict) and "steps" in parsed

    # 5e. Catalog index.json count matches actual number of recipes.
    index_payload = json.loads(
        (REPO_ROOT / "recipes" / "catalog" / "index.json").read_text(encoding="utf-8")
    )
    assert index_payload["count"] == len(index_payload["recipes"])
    assert index_payload["count"] >= 89


# ---------------------------------------------------------------------------
# 6. Regression Guards: Tightened MLX Gates, ACL/Eligibility/Split, Group Judge Pre-Spend,
#    CLI Reflection Overrides, and Unpromoted SkillOpt-Sleep Delivery
# ---------------------------------------------------------------------------


def test_mlx_bypass_tightening_and_vf_harbor_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    from actuator.recipes.stages import is_local_mlx_harness_recipe

    mac_hw = Machine("mps", (64.0,))
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: mac_hw)
    monkeypatch.setattr(
        "actuator.harness.contracts.container_runs_refusal",
        lambda: "Agent tasks run only on Linux with Docker.",
    )

    # Single-stage GRPO + MLX + environment is refused at schema parse time.
    from actuator.recipes.schema import RecipeValidationError

    with pytest.raises(RecipeValidationError, match="cannot run on the Mac engine"):
        parse_recipe(
            {
                "model": "Qwen/Qwen3-4B",
                "lora": {"r": 8, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
                "transform": {"kind": "grpo", "environment": "env:tool-call", "harness": "pi"},
                "budget": {"steps": 2},
                "training": {"engine": "mlx"},
                "eval": {"mode": "none"},
            }
        )

    # Single-stage GRPO + MLX + harness (without environment) MUST NOT bypass container gates.
    single_mlx_harness = parse_recipe(
        {
            "model": "Qwen/Qwen3-4B",
            "lora": {"r": 8, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            "transform": {
                "kind": "grpo",
                "dataset": "example:tiny-sft",
                "reward": "gsm8k-mini",
                "harness": "pi",
            },
            "budget": {"steps": 2},
            "training": {"engine": "mlx"},
            "eval": {"mode": "none"},
        }
    )
    assert not is_local_mlx_harness_recipe(single_mlx_harness)
    assert runs_agent_tasks(single_mlx_harness)
    with pytest.raises(ActuatorRefusal) as single_exc:
        validate_document(single_mlx_harness)
    assert single_exc.value.code == AGENT_TASKS_PLATFORM_CODE

    # Pipeline step kind: grpo + engine: mlx + harness: pi MUST NOT bypass via is_local_mlx_harness_step.
    grpo_step = StepSpec(
        id="grpo_mlx",
        kind="grpo",
        config={"engine": "mlx", "harness": "pi"},
        recipe={
            "transform": {"kind": "grpo", "environment": "env:tool-call"},
            "budget": {"steps": 2},
            "training": {"engine": "mlx"},
        },
    )
    assert not is_local_mlx_harness_step(grpo_step, top_harness="pi")

    # vf: environment on harness_adapter + engine: mlx MUST NOT bypass on macOS.
    vf_step = StepSpec(
        id="vf_mlx",
        kind="harness_adapter",
        config={"engine": "mlx", "harness": "pi"},
        recipe={
            "transform": {"kind": "grpo", "environment": "vf:my-env"},
            "budget": {"steps": 2},
            "training": {"engine": "mlx"},
        },
    )
    assert not is_local_mlx_harness_step(vf_step, top_harness="pi")


def test_acl_eligibility_redaction_and_split_hygiene_across_mlx_repair_and_sft(
    tmp_path: Path,
) -> None:
    from actuator.harness.contracts import MDEEstimate, QualifiedTaskSplit
    from actuator.recipes.pipeline import (
        _enforce_jsonl_acl_and_eligibility,
        _enforce_mlx_split_hygiene,
        _load_mlx_rollout_episodes,
    )

    # 1. _enforce_jsonl_acl_and_eligibility fails closed when weight_eligible is omitted on non-public rows.
    missing_flag_org = tmp_path / "missing_flag_org.jsonl"
    missing_flag_org.write_text(
        json.dumps(
            {
                "prompt": [{"role": "user", "content": "hi"}],
                "completion": [{"role": "assistant", "content": "ok"}],
                "acl_scope": "org",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ActuatorRefusal, match="weight_eligible"):
        _enforce_jsonl_acl_and_eligibility(missing_flag_org, require_weight_eligible=True)

    # Public row omitting weight_eligible is allowed when allow_public_without_flag=True.
    missing_flag_pub = tmp_path / "missing_flag_pub.jsonl"
    missing_flag_pub.write_text(
        json.dumps(
            {
                "prompt": [{"role": "user", "content": "hi"}],
                "completion": [{"role": "assistant", "content": "ok"}],
                "acl_scope": "public",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert (
        _enforce_jsonl_acl_and_eligibility(
            missing_flag_pub, require_weight_eligible=True, allow_public_without_flag=True
        )
        == "public"
    )

    # 2. _load_mlx_rollout_episodes Branch 1: ACL widening, disjoint mix, eligibility, secret redaction.
    ep_secret = tmp_path / "ep_secret.jsonl"
    ep_secret.write_text(
        json.dumps(
            {
                "prompt_ids": [1, 2, 3],
                "completion_ids": [4, 5],
                "correctness": 1.0,
                "acl_scope": "tenant:acme",
                "weight_eligible": True,
                "task_id": "t_1",
                "metadata": {"note": f"leaked {_FAKE_SECRET}"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    eps, shared = _load_mlx_rollout_episodes(
        ep_secret, acl_scope="tenant:acme", target_acl_scope="tenant:acme"
    )
    assert shared == "tenant:acme"
    assert len(eps) == 1
    assert _FAKE_SECRET not in json.dumps(eps[0].metadata)

    # Widening tenant:acme -> org refused!
    with pytest.raises(ActuatorRefusal, match="cannot be widened"):
        _load_mlx_rollout_episodes(ep_secret, acl_scope="org", target_acl_scope="org")

    # Missing weight_eligible on non-public direct JSONL refused!
    ep_inelig = tmp_path / "ep_inelig.jsonl"
    ep_inelig.write_text(
        json.dumps({"prompt_ids": [1, 2], "completion_ids": [3], "acl_scope": "org"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ActuatorRefusal, match="weight_eligible"):
        _load_mlx_rollout_episodes(ep_inelig, acl_scope="org", target_acl_scope="org")

    # Disjoint tenant mix refused!
    ep_mixed = tmp_path / "ep_mixed.jsonl"
    ep_mixed.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "prompt_ids": [1, 2],
                        "completion_ids": [3],
                        "acl_scope": "tenant:a",
                        "weight_eligible": True,
                    }
                ),
                json.dumps(
                    {
                        "prompt_ids": [1, 2],
                        "completion_ids": [4],
                        "acl_scope": "tenant:b",
                        "weight_eligible": True,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ActuatorRefusal, match="incompatible ACL scopes"):
        _load_mlx_rollout_episodes(ep_mixed, acl_scope="tenant:a", target_acl_scope="tenant:a")

    # 3. _load_mlx_rollout_episodes Branch 2 (load_traces): widening and eligibility refused!
    trace_tenant = tmp_path / "trace_tenant.jsonl"
    trace_tenant.write_text(
        json.dumps(
            {
                "session_id": "s_t1",
                "turn_id": "turn_1",
                "task_id": "t_1",
                "passed": True,
                "reward": 1.0,
                "acl_scope": "tenant:acme",
                "weight_eligible": True,
                "dialect": "openai_chat",
                "model": "Qwen/Qwen3-4B",
                "messages": [{"role": "user", "content": "hi"}],
                "assistant_text": "hello",
                "prompt_token_ids": [1, 2, 3],
                "token_ids": [4, 5],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ActuatorRefusal, match="cannot be widened"):
        _load_mlx_rollout_episodes(
            trace_tenant, trace_format="proxy_jsonl", acl_scope="org", target_acl_scope="org"
        )
    ep_t2, acl_t2 = _load_mlx_rollout_episodes(
        trace_tenant,
        trace_format="proxy_jsonl",
        acl_scope="tenant:acme",
        target_acl_scope="tenant:acme",
    )
    assert acl_t2 == "tenant:acme" and len(ep_t2) == 1

    # 4. MLX split hygiene refuses dev/test leakage, out-of-train episodes, and missing qualify split.
    split = QualifiedTaskSplit(
        dataset="local",
        harness_name="pi",
        base_model="Qwen/Qwen3-0.6B",
        train_ids=("t_train",),
        dev_ids=("t_dev",),
        test_ids=("t_test",),
        all_fail_ids=(),
        all_pass_ids=(),
        family_map={},
        median_passing_tool_calls={},
        split_digests={},
        mde=MDEEstimate(1, 1, 0.0, 1.0, 3, False, "test"),
    )
    _enforce_mlx_split_hygiene("mlx_step", [[{"group_id": "t_train"}]], split)
    with pytest.raises(ActuatorRefusal, match="held-out dev/test split"):
        _enforce_mlx_split_hygiene("mlx_step", [[{"group_id": "t_dev"}]], split)
    with pytest.raises(ActuatorRefusal, match="outside qualified train_ids"):
        _enforce_mlx_split_hygiene("mlx_step", [[{"group_id": "t_unknown"}]], split)

    # 5. trace_repair and trace_sft refuse target-ACL widening (tenant:acme -> org) and stamp acl_scope.
    repair_widen = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        acl_scope="org",
        steps=(
            StepSpec(
                id="repair",
                kind="trace_repair",
                config={
                    "traces": str(trace_tenant),
                    "trace_format": "proxy_jsonl",
                    "verification_mode": "unverified_offline",
                    "require_weight_eligible": True,
                },
            ),
        ),
        deliver="repair",
        report=str(tmp_path / "run_repair_widen"),
    )
    with pytest.raises(ActuatorRefusal, match="cannot be widened"):
        run_pipeline_recipe(
            repair_widen,
            out_dir=tmp_path / "run_repair_widen",
            overwrite=True,
            rewriter_fn=lambda *_a: {"role": "assistant", "content": "fix"},
        )

    sft_widen = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        acl_scope="org",
        steps=(
            StepSpec(
                id="train_sft",
                kind="trace_sft",
                config={"traces": str(trace_tenant), "trace_format": "proxy_jsonl"},
                recipe={"transform": {"kind": "sft"}, "budget": {"steps": 1}},
            ),
        ),
        deliver="train_sft",
        report=str(tmp_path / "run_sft_widen"),
    )
    with pytest.raises(ActuatorRefusal, match="cannot be widened"):
        run_pipeline_recipe(sft_widen, out_dir=tmp_path / "run_sft_widen", overwrite=True)

    # Valid tenant:acme -> tenant:acme stamps transform.acl_scope == "tenant:acme".
    seen_sft: list[Any] = []

    def _capture_sft(
        recipe: Any, *, out_dir: Path, overwrite: bool = True, verbose: bool = False
    ) -> PipelineResult:
        _ = (overwrite, verbose)
        seen_sft.append(recipe)
        ad = out_dir / "export-adapter"
        ad.mkdir(parents=True, exist_ok=True)
        (ad / "adapter_config.json").write_text("{}\n", encoding="utf-8")
        return PipelineResult(out_dir, "improved", None, ad, EXIT_OK, None)

    sft_ok = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        acl_scope="tenant:acme",
        steps=(
            StepSpec(
                id="train_sft",
                kind="trace_sft",
                config={"traces": str(trace_tenant), "trace_format": "proxy_jsonl"},
                recipe={
                    "lora": {"r": 8, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
                    "transform": {"kind": "sft"},
                    "budget": {"steps": 1},
                    "eval": {"mode": "none"},
                    "export": {"format": "adapter"},
                },
            ),
        ),
        deliver="train_sft",
        report=str(tmp_path / "run_sft_tenant_ok"),
    )
    res_sft_ok = run_pipeline_recipe(
        sft_ok,
        out_dir=tmp_path / "run_sft_tenant_ok",
        overwrite=True,
        step_executor=_capture_sft,
    )
    assert res_sft_ok.exit_code == EXIT_OK
    assert len(seen_sft) == 1
    assert seen_sft[0].transform.acl_scope == "tenant:acme"


def test_group_judge_pre_spend_refusal_and_cli_reflection_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cuda_hw = Machine("cuda", (24.0,), ("RTX-3090",), (24.0,))
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: cuda_hw)

    # 1. Single-stage ApplianceRecipe refuses self-judging judge:group: pre-spend with incompatible_block.
    train_ds = tmp_path / "train.jsonl"
    train_ds.write_text(json.dumps({"prompt": "Solve 2+2"}) + "\n", encoding="utf-8")
    bad_single_policy = parse_recipe(
        {
            "model": "Qwen/Qwen3-4B",
            "transform": {
                "kind": "grpo",
                "dataset": str(train_ds),
                "reward": "judge:group:Qwen/Qwen3-32B?permutations=2",
            },
            "budget": {"steps": 4},
            "eval": {"mode": "none"},
        }
    )
    with pytest.raises(ActuatorRefusal) as exc_single:
        validate_document(bad_single_policy)
    assert exc_single.value.code == "incompatible_block"

    # Single-stage ApplianceRecipe refuses same-family Verdict judge pre-spend.
    bad_single_verdict = parse_recipe(
        {
            "model": "Qwen/Qwen3-4B",
            "transform": {
                "kind": "grpo",
                "dataset": str(train_ds),
                "reward": "judge:group:gpt-4o-mini?permutations=2",
            },
            "budget": {"steps": 4},
            "eval": {"mode": "fast", "judge": "judge:gpt-4o"},
        }
    )
    with pytest.raises(ActuatorRefusal) as exc_verdict:
        validate_document(bad_single_verdict)
    assert exc_verdict.value.code == "incompatible_block"

    # PipelineRecipe refuses incompatible judge:group: pre-spend with incompatible_block.
    bad_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="rl",
                kind="grpo",
                config={
                    "reward": "judge:group:qwen3-32b?permutations=2",
                    "efficiency_weight": 0.0,
                },
            ),
        ),
    )
    with pytest.raises(ActuatorRefusal) as exc_pipe:
        validate_document(bad_pipe)
    assert exc_pipe.value.code == "incompatible_block"

    # 2. CLI --reflection-model / --reflection-api-base override trace_repair and skillopt_sleep.
    pipe_refl = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="rep", kind="trace_repair", config={"traces": "t.jsonl"}),
            StepSpec(id="slp", kind="skillopt_sleep", config={"traces": "t.jsonl", "proposal_only": True}),
        ),
    )
    updated = cli_main._apply_pipeline_reflection_overrides(
        pipe_refl,
        "openai/gpt-4o-mini",
        "http://127.0.0.1:9090/v1",
    )
    for st in updated.steps:
        assert st.config["reflection_model"] == "openai/gpt-4o-mini"
        assert st.config["reflection_api_base"] == "http://127.0.0.1:9090/v1"

    # Dry-run CLI also applies reflection overrides to trace_repair and skillopt_sleep.
    dry_yaml = tmp_path / "dry_sleep.yaml"
    dry_yaml.write_text(
        yaml.safe_dump(
            {
                "model": "Qwen/Qwen3-4B",
                "steps": [
                    {"id": "rep", "kind": "trace_repair", "config": {"traces": "t.jsonl"}},
                    {
                        "id": "slp",
                        "kind": "skillopt_sleep",
                        "config": {"traces": "t.jsonl", "proposal_only": True},
                    },
                ],
                "deliver": "slp",
                "report": str(tmp_path / "dry_out"),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    dry_args = type(
        "Args",
        (),
        {
            "recipe": str(dry_yaml),
            "out": None,
            "gpus": 1,
            "fsdp_offload": False,
            "reflection_model": "openai/gpt-4o-mini",
            "reflection_api_base": "http://127.0.0.1:9090/v1",
        },
    )()
    rc = cli_main._cmd_run_dry_run(
        dry_args,
        eval_mode=None,
        strict_gate=False,
        export_mode=None,
        canary=False,
        judge=None,
        control=None,
    )
    assert rc == 0
    printed = capsys.readouterr().out
    assert "reflection_model: openai/gpt-4o-mini" in printed
    assert "reflection_api_base: http://127.0.0.1:9090/v1" in printed


def test_unpromoted_skillopt_sleep_blocks_downstream_patch_and_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cuda_hw = Machine("cuda", (24.0,), ("RTX-3090",), (24.0,))
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: cuda_hw)
    monkeypatch.setattr("actuator.harness.contracts.container_runs_refusal", lambda: None)
    trace_file = tmp_path / "fail_trace.jsonl"
    trace_file.write_text(
        json.dumps(
            {
                "session_id": "s_fail",
                "turn_id": "turn_1",
                "task_id": "train_t1",
                "passed": False,
                "reward": 0.0,
                "acl_scope": "org",
                "weight_eligible": True,
                "dialect": "openai_chat",
                "model": "Qwen/Qwen3-4B",
                "messages": [{"role": "user", "content": "Run tests."}],
                "assistant_text": "Failed with exit_code=1.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    seen_recipes: list[Any] = []

    def _capture_train(
        recipe: Any, *, out_dir: Path, overwrite: bool = True, verbose: bool = False
    ) -> PipelineResult:
        _ = (overwrite, verbose)
        seen_recipes.append(recipe)
        ad = out_dir / "export-adapter"
        ad.mkdir(parents=True, exist_ok=True)
        (ad / "adapter_config.json").write_text("{}\n", encoding="utf-8")
        return PipelineResult(out_dir, "improved", None, ad, EXIT_OK, None)

    # Proposal-only sleep (where proposal_dir exists on disk with promoted=False) -> downstream
    # GRPO harness step must NOT receive harness_patch_dir, and delivery must NOT export it.
    valid_skill_body = " ".join(
        ["# Debug Skill", "Check file paths before running tests."]
        + ["Inspect repository layout carefully before invoking commands."] * 40
    )
    pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        harness="pi",
        harness_versions={"pi": "0.85.1"},
        acl_scope="org",
        steps=(
            StepSpec(
                id="sleep",
                kind="skillopt_sleep",
                config={
                    "traces": str(trace_file),
                    "trace_format": "proxy_jsonl",
                    "proposal_only": True,
                    "skill_min_tokens": 20,
                    "train_ids": ["train_t1"],
                    "dev_ids": ["dev_t1"],
                    "test_ids": ["test_t1"],
                },
            ),
            StepSpec(
                id="train_after",
                kind="grpo",
                inputs={"harness_patch": StageArtifactRef(from_step="sleep", artifact="harness_patch")},
                config={"harness": "pi"},
                recipe={
                    "lora": {"r": 8, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
                    "transform": {"kind": "grpo", "environment": "env:tool-call"},
                    "budget": {"steps": 1},
                    "eval": {"mode": "none"},
                    "export": {"format": "adapter"},
                },
            ),
        ),
        deliver="sleep",
        report=str(tmp_path / "run_unpromoted_downstream"),
    )
    res = run_pipeline_recipe(
        pipe,
        out_dir=tmp_path / "run_unpromoted_downstream",
        overwrite=True,
        proposer_fn=lambda _c, _cl, _n: valid_skill_body,
        step_executor=_capture_train,
    )
    assert res.exit_code == EXIT_OK
    assert (
        tmp_path
        / "run_unpromoted_downstream"
        / "steps"
        / "sleep"
        / "skillopt_sleep_proposal"
        / "skills"
        / "harness_skill.md"
    ).is_file()
    assert len(seen_recipes) == 1
    assert seen_recipes[0].transform.harness_patch_dir is None
    assert res.artifact_path is None
    assert not (tmp_path / "run_unpromoted_downstream" / "harness_patch").exists()
    assert res.receipt is not None
    assert res.receipt["export"]["performed"] is False
    assert res.receipt["export"]["path"] is None

    # Rejected non-existent harness_patch (proposer produces too-short edit) also marks export.performed=False.
    pipe_rejected = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        acl_scope="org",
        steps=(
            StepSpec(
                id="sleep",
                kind="skillopt_sleep",
                config={
                    "traces": str(trace_file),
                    "trace_format": "proxy_jsonl",
                    "proposal_only": True,
                    "skill_min_tokens": 500,
                    "train_ids": ["train_t1"],
                    "dev_ids": ["dev_t1"],
                    "test_ids": ["test_t1"],
                },
            ),
        ),
        deliver="sleep",
        report=str(tmp_path / "run_rejected_sleep"),
    )
    res_rej = run_pipeline_recipe(
        pipe_rejected,
        out_dir=tmp_path / "run_rejected_sleep",
        overwrite=True,
        proposer_fn=lambda _c, _cl, _n: "too short",
    )
    assert res_rej.exit_code == EXIT_OK
    assert res_rej.artifact_path is None
    assert not (tmp_path / "run_rejected_sleep" / "harness_patch").exists()
    assert res_rej.receipt is not None
    assert res_rej.receipt["export"]["performed"] is False
    assert res_rej.receipt["export"]["path"] is None


def test_acl_lattice_company_brain_interop_and_launch_external_vllm(tmp_path: Path) -> None:
    """Verify full company_brain ACL lattice across stages/skillopt_sleep and launch._serves()."""
    from actuator.cli import launch
    from actuator.harness.contracts import HarnessSurface, MDEEstimate, QualifiedTaskSplit
    from actuator.harness.skillopt_sleep import SkillOptSleepConfig, run_skillopt_sleep
    from actuator.harness.traces import CapturedTrace, TraceTurn
    from actuator.recipes.stages import (
        acl_allows_target,
        is_public_acl_scope,
        is_restricted_acl_scope,
    )

    # Full lattice parity with company_brain scopes.
    assert is_public_acl_scope("public")
    assert is_public_acl_scope("public:public")
    assert not is_public_acl_scope("org")
    assert not is_public_acl_scope("org:public")
    assert not is_restricted_acl_scope("public:public")
    assert not is_restricted_acl_scope("org:public")
    assert is_restricted_acl_scope("dept:finance")
    assert is_restricted_acl_scope("team:ml")
    assert is_restricted_acl_scope("user:alice")

    # Widening org / org:public into public or public:public is refused.
    assert not acl_allows_target("org", "public")
    assert not acl_allows_target("org", "public:public")
    assert not acl_allows_target("org:public", "public")
    assert not acl_allows_target("org:public", "public:public")

    # Narrowing and company_brain interop work seamlessly.
    assert acl_allows_target("public:public", "org")
    assert acl_allows_target("org:public", "org")
    assert acl_allows_target("org", "org:public")
    assert acl_allows_target("org:public", "team:ml")
    assert not acl_allows_target("dept:finance", "org")
    assert not acl_allows_target("dept:finance", "team:ml")
    assert acl_allows_target("dept:finance", "dept:finance")

    # skillopt_sleep refuses private company_brain scopes (dept:finance) and org:public -> public:public.
    surface_dir = tmp_path / "surface"
    (surface_dir / "skills").mkdir(parents=True)
    surface = HarnessSurface(editable_root=surface_dir)
    split = QualifiedTaskSplit(
        dataset="test",
        harness_name="pi",
        base_model="Qwen/Qwen3-4B",
        train_ids=("t1",),
        dev_ids=("d1",),
        test_ids=("e1",),
        all_fail_ids=(),
        all_pass_ids=(),
        family_map={},
        median_passing_tool_calls={},
        split_digests={},
        mde=MDEEstimate(1, 1, 0.0, 1.0, 3, False, "tiny"),
    )

    def _trace(scope: str) -> CapturedTrace:
        return CapturedTrace(
            trace_id="tr1",
            source_format="proxy_jsonl",
            task_id="t1",
            passed=False,
            reward=0.0,
            acl_scope=scope,
            weight_eligible=True,
            turns=(
                TraceTurn(role="user", content="fix"),
                TraceTurn(role="assistant", content="tried"),
                TraceTurn(role="tool", content="FileNotFoundError", tool_name="bash", is_error=True, exit_code=1),
            ),
        )

    with pytest.raises(ActuatorRefusal, match="allow_private_skills=False"):
        run_skillopt_sleep(
            traces=[_trace("dept:finance")],
            surface=surface,
            split=split,
            out_dir=tmp_path / "sleep_priv_denied",
            config=SkillOptSleepConfig(target_acl_scope="org", proposal_only=True),
            proposer_fn=lambda _c, _cl, _n: "x " * 120,
        )

    with pytest.raises(ActuatorRefusal, match="Refusing to widen"):
        run_skillopt_sleep(
            traces=[_trace("dept:finance")],
            surface=surface,
            split=split,
            out_dir=tmp_path / "sleep_priv_widen",
            config=SkillOptSleepConfig(
                target_acl_scope="org",
                allow_private_skills=True,
                proposal_only=True,
            ),
            proposer_fn=lambda _c, _cl, _n: "x " * 120,
        )

    with pytest.raises(ActuatorRefusal, match="Refusing to widen"):
        run_skillopt_sleep(
            traces=[_trace("org:public")],
            surface=surface,
            split=split,
            out_dir=tmp_path / "sleep_org_widen",
            config=SkillOptSleepConfig(target_acl_scope="public:public", proposal_only=True),
            proposer_fn=lambda _c, _cl, _n: "x " * 120,
        )

    # launch._serves() returns False when trainer_args.vllm_server_base_url points at an external server.
    fake_ext = parse_recipe(
        {
            "model": "Qwen/Qwen3-4B",
            "lora": {"r": 8, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            "transform": {"kind": "grpo", "dataset": "example:tiny-sft", "reward": "gsm8k-mini"},
            "budget": {"steps": 1},
            "training": {"use_vllm": True, "vllm_mode": "async"},
            "trainer_args": {"vllm_server_base_url": "http://127.0.0.1:9000"},
            "eval": {"mode": "none"},
        }
    )
    assert launch._serves(fake_ext) is False
    fake_managed = parse_recipe(
        {
            "model": "Qwen/Qwen3-4B",
            "lora": {"r": 8, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            "transform": {"kind": "grpo", "dataset": "example:tiny-sft", "reward": "gsm8k-mini"},
            "budget": {"steps": 1},
            "training": {"use_vllm": True, "vllm_mode": "async"},
            "eval": {"mode": "none"},
        }
    )
    assert launch._serves(fake_managed) is True

    # Verify HarborOpenEnvRolloutWorker exposes TRL 1.19+ token_allowance and dataset_start_index.
    from actuator.adapters.trl.environments import HarborOpenEnvRolloutWorker
    from actuator.harness.contracts import HarnessTarget

    tdir = tmp_path / "task-trl19"
    tdir.mkdir()
    worker = HarborOpenEnvRolloutWorker(
        bridge=object(),
        task_dirs=[tdir],
        targets=[HarnessTarget(name="pi", dataset=str(tmp_path))],
        llm_url="http://127.0.0.1:8000/v1",
        base_model_name="Qwen/Qwen3-4B",
        vllm_lora_name="pi-lora",
    )
    assert worker._loop_kwargs["dataset_start_index"] == 0
    assert worker._loop_kwargs["lora_name"] == "pi-lora"
    assert worker.token_allowance.value > 0


def test_harness_async_grpo_trainer_trl119_loop_worker_and_score_centering_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HarnessAsyncGRPOTrainer satisfies TRL 1.19 reward-source, worker-swap, and clipping contracts."""
    import sys
    import types
    from types import SimpleNamespace

    import actuator.adapters.trl.harness_grpo as hg

    class _FakeAsyncRolloutLoop:
        async def generate_one(self, *args: Any, **kwargs: Any) -> Any:
            return None

    class _ForbiddenAsyncRolloutWorker:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("aiohttp is not installed; TRL default worker must not be built")

    class _FakeAsyncGRPOTrainer:
        loop_cls = _FakeAsyncRolloutLoop

        def __init__(
            self,
            model: Any,
            reward_funcs: Any = None,
            args: Any = None,
            train_dataset: Any = None,
            processing_class: Any = None,
            peft_config: Any = None,
            environment_factory: Any = None,
        ) -> None:
            if (
                not reward_funcs
                and environment_factory is None
                and self.loop_cls.generate_one is _FakeAsyncRolloutLoop.generate_one
            ):
                raise ValueError("No reward source provided")
            self.model = model
            self.args = args
            self.accelerator = SimpleNamespace(is_main_process=True)
            self._lora_sync = True
            self._lora_name = "trl-policy"
            self.rollout_worker = fake_mod.AsyncRolloutWorker(args)
            self.rollout_queue = self.rollout_worker.rollout_buffer

    fake_mod = types.ModuleType("trl.trainer.async_grpo_trainer")
    fake_mod.AsyncGRPOTrainer = _FakeAsyncGRPOTrainer  # type: ignore[attr-defined]
    fake_mod.AsyncRolloutLoop = _FakeAsyncRolloutLoop  # type: ignore[attr-defined]
    fake_mod.AsyncRolloutWorker = _ForbiddenAsyncRolloutWorker  # type: ignore[attr-defined]
    fake_mod.TREE_ATTENTION = "tree_fa3"  # type: ignore[attr-defined]

    fake_trl = types.ModuleType("trl")
    fake_trl_trainer = types.ModuleType("trl.trainer")
    fake_trl_trainer.async_grpo_trainer = fake_mod  # type: ignore[attr-defined]
    fake_trl_utils = types.ModuleType("trl.trainer.utils")
    fake_accel_utils = types.ModuleType("accelerate.utils")
    fake_accel_utils.is_peft_model = lambda _m: False  # type: ignore[attr-defined]
    fake_accel = types.ModuleType("accelerate")
    fake_accel.utils = fake_accel_utils  # type: ignore[attr-defined]

    monkeypatch.setattr(hg, "_TRAINER_CLASS_CACHE", None)
    monkeypatch.setitem(sys.modules, "trl", fake_trl)
    monkeypatch.setitem(sys.modules, "trl.trainer", fake_trl_trainer)
    monkeypatch.setitem(sys.modules, "trl.trainer.async_grpo_trainer", fake_mod)
    monkeypatch.setitem(sys.modules, "trl.trainer.utils", fake_trl_utils)
    monkeypatch.setitem(sys.modules, "accelerate", fake_accel)
    monkeypatch.setitem(sys.modules, "accelerate.utils", fake_accel_utils)

    custom_worker = SimpleNamespace(
        rollout_buffer=object(),
        _loop_kwargs={"dataset_start_index": 0},
    )
    fake_args = SimpleNamespace(
        use_liger_kernel=False,
        score_centering=True,
        model_init_kwargs={"attn_implementation": "actuator"},
    )
    trainer_cls = hg.get_harness_async_grpo_trainer_class()
    trainer = trainer_cls(
        model="Qwen/Qwen3-4B",
        args=fake_args,
        rollout_worker=custom_worker,
        vllm_lora_name="pi-lora",
    )
    assert trainer.rollout_worker is custom_worker
    assert trainer.rollout_queue is custom_worker.rollout_buffer
    assert custom_worker._loop_kwargs["lora_name"] == "pi-lora"
    assert fake_args.score_centering is False
    assert "attn_implementation" not in fake_args.model_init_kwargs
    assert fake_mod.AsyncRolloutWorker is _ForbiddenAsyncRolloutWorker
    monkeypatch.setattr(hg, "_TRAINER_CLASS_CACHE", None)


def test_fastpath_stands_aside_for_trl_119_tree_attention_and_enqueued_at_uses_wall_clock() -> None:
    """TRL 1.19 live-caught regression guards:
    1) fastpath._why_not stands aside for `fast_attention` and `compile_layers` when a model
       is loaded with TRL 1.19's `tree_fa3` prefix-trie attention instead of raising ActuatorDefect.
    2) HarborOpenEnvRolloutWorker stamps `enqueued_at=time.time()` (wall clock matching TRL's
       `now - sample.enqueued_at`), never `time.monotonic()`.
    """
    from pathlib import Path
    from types import SimpleNamespace

    from actuator.adapters.trl import fastpath

    fake_model = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="tree_fa3"),
        get_base_model=lambda: SimpleNamespace(
            config=SimpleNamespace(_attn_implementation="tree_fa3")
        ),
    )
    fake_recipe = SimpleNamespace(
        model="Qwen/Qwen3-4B",
        model_args={},
        engine_args={},
        trainer_settings=SimpleNamespace(
            engine="actuator",
            engine_args={},
            moe_chunk_size=0,
            qat_scheme=None,
            qat_warmup_steps=0,
            fp8_training=None,
        ),
        transform=SimpleNamespace(kind="grpo"),
        control=None,
    )
    why_attn = fastpath._why_not(fake_recipe, "fast_attention", model=fake_model)
    assert why_attn is not None and "tree_fa3" in why_attn
    why_compile = fastpath._why_not(fake_recipe, "compile_layers", model=fake_model)
    assert why_compile is not None and "tree_fa3" in why_compile

    env_src = Path("actuator/adapters/trl/environments.py").read_text(encoding="utf-8")
    assert "enqueued_at=time.monotonic()" not in env_src
    assert "enqueued_at=time.time()" in env_src





"""High-value tests for trace importers, redaction, ACL boundaries, trace_repair, and SkillOpt-Sleep."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from actuator.data import rows as data_rows
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import (
    HarnessSurface,
    HygieneTaskStatus,
    MDEEstimate,
    QualifiedTaskSplit,
)
from actuator.harness.refine import ReflectionLMConfig, estimate_token_count
from actuator.harness.semantic_floor import (
    SemanticFloorGuard,
    SemanticFloorViolation,
    snapshot_paths,
)
from actuator.harness.skillopt_sleep import (
    SkillOptSleepConfig,
    cluster_trace_failures,
    run_skillopt_sleep,
)
from actuator.harness.trace_repair import (
    MAX_PASSING_CAP,
    MAX_REPAIRED_CAP,
    TraceRepairConfig,
    build_trace_repair_dataset,
    localize_failure_turn,
    resolve_assistant_turn_index,
)
from actuator.harness.traces import (
    CapturedTrace,
    ToolCallRecord,
    TraceTurn,
    detect_trace_format,
    export_trace_sft_jsonl,
    load_traces,
)


def _make_split(
    *,
    train_ids: tuple[str, ...] = ("train_alpha", "train_beta", "train_gamma"),
    dev_ids: tuple[str, ...] = (
        "dev_one",
        "dev_two",
        "dev_three",
        "dev_four",
        "dev_five",
        "dev_six",
        "dev_seven",
        "dev_eight",
        "dev_nine",
        "dev_ten",
    ),
    test_ids: tuple[str, ...] = ("test_one", "test_two", "test_three", "test_four", "test_five"),
) -> QualifiedTaskSplit:
    return QualifiedTaskSplit(
        dataset="harbor:unit/sleep-suite",
        harness_name="pi",
        base_model="Qwen/Qwen3-4B",
        train_ids=train_ids,
        dev_ids=dev_ids,
        test_ids=test_ids,
        all_fail_ids=(),
        all_pass_ids=(),
        family_map={},
        median_passing_tool_calls={},
        split_digests={"train": "aaa", "dev": "bbb", "test": "ccc"},
        mde=MDEEstimate(
            n_test=len(test_ids),
            k_attempts=3,
            estimated_task_sd=0.25,
            mde_95=0.10,
            recommended_k=3,
            sufficient_power=True,
            note="unit",
        ),
    )


def _make_surface(tmp_path: Path) -> tuple[Path, Path, HarnessSurface]:
    editable = tmp_path / "editable_harness"
    floor = tmp_path / "readonly_floor"
    (editable / "skills").mkdir(parents=True)
    floor.mkdir(parents=True)
    (editable / "system_prompt.md").write_text(
        "Follow tool output carefully and verify edits before finishing.\n",
        encoding="utf-8",
    )
    base_skill = (
        "# General Debugging Discipline\n\n"
        + ("Check exit codes, inspect error messages, and verify changes with targeted runs. " * 35)
        + "\n"
    )
    (editable / "skills" / "harness_skill.md").write_text(base_skill, encoding="utf-8")
    (floor / "verifier.py").write_text("def check(x): return 1.0 if x else 0.0\n", encoding="utf-8")
    surface = HarnessSurface(
        editable_root=editable,
        allowlisted_paths=("system_prompt.md", "skills"),
        readonly_floor_paths=(str(floor),),
        snapshot_digests=snapshot_paths([floor]),
    )
    return editable, floor, surface


def _make_clean_controls() -> list[HygieneTaskStatus]:
    return [
        HygieneTaskStatus(
            task_id="ctrl_alpha",
            passed=True,
            reference_score=1.0,
            noop_score=0.0,
            wrong_score=0.0,
        ),
        HygieneTaskStatus(
            task_id="ctrl_beta",
            passed=True,
            reference_score=1.0,
            noop_score=0.0,
            wrong_score=0.0,
        ),
    ]


def _make_failing_multiturn_trace(
    trace_id: str,
    *,
    task_id: str = "train_alpha",
    acl_scope: str = "org",
    weight_eligible: bool = True,
) -> CapturedTrace:
    """7-turn trajectory: system, user, ok assistant+tool, flawed assistant+error tool, give-up."""
    return CapturedTrace(
        trace_id=trace_id,
        source_format="sitrep",
        harness="pi",
        model="Qwen/Qwen3-4B",
        task_id=task_id,
        passed=False,
        reward=0.0,
        acl_scope=acl_scope,
        weight_eligible=weight_eligible,
        turns=(
            TraceTurn(role="system", content="You are a careful coding agent."),
            TraceTurn(role="user", content="Fix the parser bug in app/parser.py."),
            TraceTurn(
                role="assistant",
                content="Let me inspect app/parser.py first.",
                tool_calls=(ToolCallRecord(name="read_file", arguments={"path": "app/parser.py"}, call_id="call_read"),),
            ),
            TraceTurn(
                role="tool",
                content="def parse(s): return int(s.strip())",
                tool_call_id="call_read",
                tool_name="read_file",
                exit_code=0,
                is_error=False,
            ),
            TraceTurn(
                role="assistant",
                content="Running tests with wrong module flag.",
                tool_calls=(ToolCallRecord(name="bash", arguments={"cmd": "python -m badmod"}, call_id="call_bad"),),
            ),
            TraceTurn(
                role="tool",
                content="ModuleNotFoundError: No module named 'badmod'\nExit code: 1",
                tool_call_id="call_bad",
                tool_name="bash",
                exit_code=1,
                is_error=True,
            ),
            TraceTurn(role="assistant", content="I could not run the module."),
        ),
    )


def _make_passing_trace(
    trace_id: str,
    *,
    task_id: str = "train_beta",
    acl_scope: str = "org",
    weight_eligible: bool = True,
) -> CapturedTrace:
    return CapturedTrace(
        trace_id=trace_id,
        source_format="sitrep",
        harness="pi",
        model="Qwen/Qwen3-4B",
        task_id=task_id,
        passed=True,
        reward=1.0,
        acl_scope=acl_scope,
        weight_eligible=weight_eligible,
        turns=(
            TraceTurn(role="system", content="You are a careful coding agent."),
            TraceTurn(role="user", content="Compute 2 + 2 using python."),
            TraceTurn(
                role="assistant",
                content="Running python.",
                tool_calls=(ToolCallRecord(name="bash", arguments={"cmd": "python -c 'print(4)'"}, call_id="call_ok"),),
            ),
            TraceTurn(role="tool", content="4", tool_call_id="call_ok", tool_name="bash", exit_code=0),
            TraceTurn(role="assistant", content="The answer is 4."),
        ),
    )


def test_zero_heavy_imports_at_module_load() -> None:
    """Importing traces, trace_repair, and skillopt_sleep must load zero heavy ML packages."""
    code = (
        "import sys\n"
        "import actuator.harness.traces\n"
        "import actuator.harness.trace_repair\n"
        "import actuator.harness.skillopt_sleep\n"
        "heavy = {'torch', 'transformers', 'trl', 'datasets', 'gepa', 'skillopt', 'litellm', 'harbor', 'openenv', 'vllm'}\n"
        "loaded = sorted(heavy & set(sys.modules))\n"
        "assert not loaded, f'heavy modules imported eagerly: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_all_eight_trace_formats_auto_detect_and_parse(tmp_path: Path) -> None:
    """Every supported trace format auto-detects and normalizes into CapturedTrace."""
    # 1. proxy_sqlite (request/response proxy roundtrips + recorded weight_eligible=0)
    db_path = tmp_path / "proxy_capture.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            harness TEXT,
            model TEXT,
            task_id TEXT,
            acl_scope TEXT,
            weight_eligible INTEGER,
            passed INTEGER,
            reward REAL,
            metadata_json TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            turn_idx INTEGER,
            request_json TEXT,
            response_json TEXT,
            token_ids_json TEXT,
            logprobs_json TEXT,
            prompt_token_ids_json TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("sess_sql_alpha", "pi", "Qwen/Qwen3-4B", "task_alpha", "org", 0, 1, 1.0, json.dumps({"env": "ci"})),
    )
    conn.execute(
        "INSERT INTO turns (session_id, turn_idx, request_json, response_json, token_ids_json, logprobs_json, prompt_token_ids_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "sess_sql_alpha",
            0,
            json.dumps({"messages": [{"role": "user", "content": "Check repo status."}]}),
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Checking git status.",
                                "tool_calls": [
                                    {
                                        "id": "call_git",
                                        "type": "function",
                                        "function": {"name": "bash", "arguments": "{\"cmd\": \"git status\"}"},
                                    }
                                ],
                            }
                        }
                    ]
                }
            ),
            json.dumps([11, 12, 13]),
            json.dumps([-0.1, -0.2, -0.3]),
            json.dumps([1, 2, 3]),
        ),
    )
    conn.execute(
        "INSERT INTO turns (session_id, turn_idx, request_json, response_json, token_ids_json, logprobs_json, prompt_token_ids_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "sess_sql_alpha",
            1,
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "Check repo status."},
                        {
                            "role": "assistant",
                            "content": "Checking git status.",
                            "tool_calls": [
                                {
                                    "id": "call_git",
                                    "type": "function",
                                    "function": {"name": "bash", "arguments": {"cmd": "git status"}},
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": "call_git", "content": "clean"},
                    ]
                }
            ),
            json.dumps({"choices": [{"message": {"role": "assistant", "content": "Repository is clean."}}]}),
            json.dumps([21, 22]),
            json.dumps([-0.05, -0.04]),
            json.dumps([1, 2, 3, 11, 12, 13, 14]),
        ),
    )
    conn.commit()
    conn.close()

    assert detect_trace_format(db_path) == "proxy_sqlite"
    # Even when caller passes weight_eligible=True, recorded weight_eligible=0 MUST remain False!
    sql_traces = load_traces(db_path, weight_eligible=True)
    assert len(sql_traces) == 1
    assert sql_traces[0].source_format == "proxy_sqlite"
    assert sql_traces[0].weight_eligible is False
    assert [t.role for t in sql_traces[0].turns] == ["user", "assistant", "tool", "assistant"]
    assert sql_traces[0].turns[1].token_ids == (11, 12, 13)
    assert sql_traces[0].turns[1].logprobs == (-0.1, -0.2, -0.3)

    # 2. proxy_jsonl
    proxy_jsonl = tmp_path / "proxy_export.jsonl"
    proxy_jsonl.write_text(
        json.dumps(
            {
                "schema": "actuator.proxy/v1",
                "session_id": "sess_jsonl_alpha",
                "harness": "opencode",
                "model": "Qwen/Qwen3-4B",
                "task_id": "task_beta",
                "acl_scope": "group:private",
                "weight_eligible": False,
                "passed": True,
                "turns": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there!", "token_ids": [42, 43], "logprobs": [-0.2, -0.1]},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert detect_trace_format(proxy_jsonl) == "proxy_jsonl"
    pj_traces = load_traces(proxy_jsonl, weight_eligible=True)
    assert len(pj_traces) == 1
    assert pj_traces[0].acl_scope == "group:private"
    assert pj_traces[0].weight_eligible is False
    assert pj_traces[0].turns[1].token_ids == (42, 43)

    # 3. ATIF v1.7 JSON
    atif_path = tmp_path / "trajectory.json"
    atif_path.write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.7",
                "session_id": "atif_sess_alpha",
                "task_id": "task_gamma",
                "agent": {"name": "pi", "version": "0.85.1", "model_name": "Qwen/Qwen3-4B"},
                "final_metrics": {"reward": 1.0, "passed": True},
                "steps": [
                    {"step_id": 1, "source": "user", "message": "List files"},
                    {
                        "step_id": 2,
                        "source": "agent",
                        "message": "Running ls.",
                        "tool_calls": [
                            {"tool_call_id": "tc_ls", "function_name": "bash", "arguments": {"cmd": "ls"}}
                        ],
                        "observation": {
                            "results": [{"source_call_id": "tc_ls", "content": "README.md\n", "exit_code": 0}]
                        },
                        "metrics": {"completion_token_ids": [101, 102], "logprobs": [-0.3, -0.4]},
                    },
                    {"step_id": 3, "source": "agent", "message": "Found README.md."},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert detect_trace_format(atif_path) == "atif"
    atif_traces = load_traces(atif_path, acl_scope="org", weight_eligible=True)
    assert len(atif_traces) == 1
    assert atif_traces[0].source_format == "atif"
    assert atif_traces[0].passed is True
    assert [t.role for t in atif_traces[0].turns] == ["user", "assistant", "tool", "assistant"]
    assert atif_traces[0].turns[2].tool_name == "bash"
    assert atif_traces[0].turns[1].token_ids == (101, 102)

    # 4. SITREP JSONL
    sitrep_path = tmp_path / "sitrep.jsonl"
    sitrep_path.write_text(
        json.dumps(
            {
                "format": "sitrep",
                "trajectory_id": "sitrep_traj_alpha",
                "task_id": "task_delta",
                "harness": "hermes",
                "model": "Qwen/Qwen3-8B",
                "passed": False,
                "reward": 0.0,
                "turns": [
                    {"role": "user", "content": "Run unit check."},
                    {"role": "assistant", "content": "Running.", "tool_calls": [{"id": "c_run", "function": {"name": "bash", "arguments": {"cmd": "false"}}}]},
                    {"role": "tool", "tool_call_id": "c_run", "content": "Exit code: 1", "exit_code": 1},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert detect_trace_format(sitrep_path) == "sitrep"
    sitrep_traces = load_traces(sitrep_path)
    assert len(sitrep_traces) == 1
    assert sitrep_traces[0].passed is False
    assert sitrep_traces[0].turns[2].is_error is True

    # 5. Claude Code JSONL
    claude_path = tmp_path / "claude_session.jsonl"
    claude_lines = [
        {"type": "summary", "summary": "Session summary"},
        {
            "type": "user",
            "sessionId": "claude_sess_alpha",
            "cwd": "/workspace/app",
            "message": {"role": "user", "content": "Inspect config.yaml"},
        },
        {
            "type": "assistant",
            "sessionId": "claude_sess_alpha",
            "message": {
                "role": "assistant",
                "model": "claude-sonnet",
                "content": [
                    {"type": "thinking", "thinking": "Let me read the file."},
                    {"type": "text", "text": "Reading config.yaml."},
                    {"type": "tool_use", "id": "toolu_read", "name": "Read", "input": {"path": "config.yaml"}},
                ],
            },
        },
        {
            "type": "user",
            "sessionId": "claude_sess_alpha",
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_read", "content": "port: 8080", "is_error": False}
                ],
            },
        },
        {
            "type": "assistant",
            "sessionId": "claude_sess_alpha",
            "message": {"role": "assistant", "model": "claude-sonnet", "content": [{"type": "text", "text": "Port is 8080."}]},
        },
    ]
    claude_path.write_text("\n".join(json.dumps(x) for x in claude_lines) + "\n", encoding="utf-8")
    assert detect_trace_format(claude_path) == "claude_code"
    cc_traces = load_traces(claude_path)
    assert len(cc_traces) == 1
    assert cc_traces[0].harness == "claude_code"
    assert [t.role for t in cc_traces[0].turns] == ["user", "assistant", "tool", "assistant"]
    assert cc_traces[0].turns[2].tool_name == "Read"

    # 6. Codex rollout JSONL
    codex_path = tmp_path / "rollout-codex.jsonl"
    codex_lines = [
        {"type": "session_meta", "payload": {"id": "codex_sess_alpha", "cwd": "/repo", "model": "gpt-codex"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Run tests"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Running tests."}]}},
        {"type": "response_item", "payload": {"type": "function_call", "name": "shell", "arguments": "{\"cmd\": \"pytest\"}", "call_id": "call_shell"}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "call_shell", "output": json.dumps({"output": "1 passed", "metadata": {"exit_code": 0}})}},
        {"type": "event_msg", "payload": {"type": "agent_message", "message": "duplicate event ignored"}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "All tests passed."}]}},
    ]
    codex_path.write_text("\n".join(json.dumps(x) for x in codex_lines) + "\n", encoding="utf-8")
    assert detect_trace_format(codex_path) == "codex"
    codex_traces = load_traces(codex_path)
    assert len(codex_traces) == 1
    assert codex_traces[0].harness == "codex"
    assert [t.role for t in codex_traces[0].turns] == ["user", "assistant", "tool", "assistant"]
    assert codex_traces[0].turns[1].tool_calls[0].name == "shell"
    assert codex_traces[0].turns[2].tool_name == "shell"
    assert codex_traces[0].turns[2].exit_code == 0

    # 7. OpenCode exported session JSON
    opencode_path = tmp_path / "opencode_session.json"
    opencode_path.write_text(
        json.dumps(
            {
                "info": {"id": "ses_oc_alpha", "title": "Fix bug", "directory": "/repo"},
                "messages": [
                    {"info": {"id": "msg_u", "role": "user"}, "parts": [{"type": "text", "text": "Check build"}]},
                    {
                        "info": {"id": "msg_a", "role": "assistant", "providerID": "openai", "modelID": "qwen3"},
                        "parts": [
                            {"type": "text", "text": "Running build check."},
                            {
                                "type": "tool",
                                "callID": "oc_call_build",
                                "tool": "bash",
                                "state": {
                                    "status": "completed",
                                    "input": {"command": "make check"},
                                    "output": "ok",
                                    "metadata": {"exit": 0},
                                },
                            },
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    assert detect_trace_format(opencode_path) == "opencode"
    oc_traces = load_traces(opencode_path)
    assert len(oc_traces) == 1
    assert oc_traces[0].harness == "opencode"
    assert [t.role for t in oc_traces[0].turns] == ["user", "assistant", "tool"]
    assert oc_traces[0].turns[2].tool_name == "bash"

    # 8. Pi / Hermes session JSONL
    pi_path = tmp_path / "pi_session.jsonl"
    pi_lines = [
        {"type": "session", "version": 3, "id": "pi_sess_alpha", "cwd": "/repo"},
        {"type": "model_change", "provider": "local", "modelId": "qwen3-4b"},
        {"type": "message", "id": "m_user", "message": {"role": "user", "content": [{"type": "text", "text": "Greet me"}]}},
        {
            "type": "message",
            "id": "m_asst",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Calling echo."},
                    {"type": "toolCall", "id": "pi_tc", "name": "bash", "arguments": {"cmd": "echo hi"}},
                ],
            },
        },
        {
            "type": "message",
            "id": "m_tool",
            "message": {
                "role": "toolResult",
                "toolCallId": "pi_tc",
                "toolName": "bash",
                "content": [{"type": "text", "text": "hi"}],
                "isError": False,
            },
        },
    ]
    pi_path.write_text("\n".join(json.dumps(x) for x in pi_lines) + "\n", encoding="utf-8")
    assert detect_trace_format(pi_path) == "pi_hermes"
    pi_traces = load_traces(pi_path)
    assert len(pi_traces) == 1
    assert pi_traces[0].harness == "pi"
    assert [t.role for t in pi_traces[0].turns] == ["user", "assistant", "tool"]
    assert pi_traces[0].turns[1].tool_calls[0].name == "bash"

    # 8b. Hermes session JSONL (also verified alongside directory loading).
    hermes_path = tmp_path / "hermes_session.jsonl"
    hermes_lines = [
        {"type": "session_start", "session_id": "hermes_sess_alpha", "harness": "hermes", "model": "Qwen/Qwen3-4B"},
        {"role": "user", "content": "Check version"},
        {"role": "assistant", "content": "Version checked."},
    ]
    hermes_path.write_text("\n".join(json.dumps(x) for x in hermes_lines) + "\n", encoding="utf-8")
    assert detect_trace_format(hermes_path) == "pi_hermes"
    hermes_traces = load_traces(hermes_path)
    assert len(hermes_traces) == 1
    assert hermes_traces[0].harness == "hermes"
    assert [t.role for t in hermes_traces[0].turns] == ["user", "assistant"]

    # Directory loading picks up all files cleanly.
    all_dir_traces = load_traces(tmp_path)
    assert len(all_dir_traces) == 9


def test_secret_redaction_drops_token_ids_and_logprobs_on_hit(tmp_path: Path) -> None:
    """When redaction scrubs a secret on a turn, token_ids/logprobs/prompt_token_ids MUST drop."""
    secret_openai = "sk-proj-" + "abcdefghijklmnopqrstuvwxyz123456"
    secret_gh = "ghp_" + "1234567890abcdefghijklmnopqrstuv"
    proxy_file = tmp_path / "secret_trace.jsonl"
    proxy_file.write_text(
        json.dumps(
            {
                "schema": "actuator.proxy/v1",
                "session_id": "sess_secret",
                "acl_scope": "org",
                "weight_eligible": True,
                "passed": True,
                "turns": [
                    {
                        "role": "user",
                        "content": "Please check my env safely.",
                        "token_ids": [1, 2, 3],
                    },
                    {
                        "role": "assistant",
                        "content": f"Using key {secret_openai}",
                        "tool_calls": [
                            {
                                "id": "c_curl",
                                "function": {"name": "bash", "arguments": {"token": secret_gh}},
                            }
                        ],
                        "token_ids": [10, 20, 30],
                        "logprobs": [-0.1, -0.2, -0.3],
                        "prompt_token_ids": [1, 2, 3],
                    },
                    {
                        "role": "assistant",
                        "content": "All done cleanly.",
                        "token_ids": [40, 41],
                        "logprobs": [-0.05, -0.06],
                        "prompt_token_ids": [1, 2, 3, 10, 20, 30],
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    loaded = load_traces(proxy_file)
    assert len(loaded) == 1
    trace = loaded[0]
    serialized = json.dumps(trace.to_dict())
    assert secret_openai not in serialized
    assert secret_gh not in serialized
    assert "[REDACTED:openai_key]" in trace.turns[1].content
    # Turn 1 hit redaction -> ALL token IDs and logprobs MUST be dropped.
    assert trace.turns[1].token_ids == ()
    assert trace.turns[1].logprobs == ()
    assert trace.turns[1].prompt_token_ids == ()
    assert trace.turns[1].redacted_count > 0
    # Turn 2 is clean text, so its own output tokens stay, but its prompt_token_ids (which
    # included turn 1) MUST also be dropped!
    assert trace.turns[2].token_ids == (40, 41)
    assert trace.turns[2].prompt_token_ids == ()


def test_acl_validation_weight_eligibility_and_sft_export(tmp_path: Path) -> None:
    """Reject invalid 'private' acl_scope, weight_eligible=False non-public traces, and tenant mixes."""
    with pytest.raises(ValueError, match="invalid acl_scope"):
        CapturedTrace(trace_id="bad_acl", source_format="sitrep", acl_scope="private")

    # Non-public trace with weight_eligible=False is refused by default.
    ineligible = _make_passing_trace("tr_inelig", acl_scope="org", weight_eligible=False)
    with pytest.raises(ActuatorRefusal, match="weight_eligible=False"):
        export_trace_sft_jsonl([ineligible], tmp_path / "blocked.jsonl")

    # Public trace without weight_eligible flag is permitted when allow_public_without_flag=True.
    pub_trace = _make_passing_trace("tr_pub", acl_scope="public", weight_eligible=False)
    pub_out = tmp_path / "public_sft.jsonl"
    summary = export_trace_sft_jsonl([pub_trace], pub_out)
    assert summary.exported_count == 1
    assert summary.effective_acl_scope == "public"
    validated = data_rows.validate(pub_out, kind="sft")
    assert validated.shape == "messages"
    assert len(validated.rows) == 1

    # Cross-tenant mix MUST be refused via intersect_acl_scopes -> None.
    tenant_a = _make_passing_trace("tr_ta", acl_scope="tenant:acme", weight_eligible=True)
    tenant_b = _make_passing_trace("tr_tb", acl_scope="tenant:globex", weight_eligible=True)
    with pytest.raises(ActuatorRefusal, match="incompatible ACL scopes"):
        export_trace_sft_jsonl([tenant_a, tenant_b], tmp_path / "mixed.jsonl")

    # Failed traces skipped unless include_failed=True.
    failed = _make_failing_multiturn_trace("tr_fail", acl_scope="org", weight_eligible=True)
    ok = _make_passing_trace("tr_ok", acl_scope="org", weight_eligible=True)
    sft_out = tmp_path / "org_sft.jsonl"
    res = export_trace_sft_jsonl([failed, ok], sft_out)
    assert res.exported_count == 1
    assert res.skipped_failed == 1
    assert res.effective_acl_scope == "org"


def test_trace_repair_backtracking_prompt_completion_rows_and_caps(tmp_path: Path) -> None:
    """Verify tool-error backtracking, exact prompt+completion format, rows.py validation, and caps."""
    failed = _make_failing_multiturn_trace("fail_alpha")
    passing = _make_passing_trace("pass_alpha")

    # Direct coordinate verification: error is at tool turn index 5 -> backtracks to assistant turn 4
    # (which is assistant_turn_index=1, after assistant turn 2).
    messages = failed.to_messages()
    train_idx, asst_idx = resolve_assistant_turn_index(messages, 5)
    assert train_idx == 4
    assert asst_idx == 1
    assert messages[train_idx]["role"] == "assistant"

    localized = localize_failure_turn(failed)
    assert localized is not None
    assert localized.trigger_turn_index == 5
    assert localized.train_turn_index == 4
    assert localized.assistant_turn_index == 1

    def _rewriter(_trace: CapturedTrace, turn_idx: int, msgs: list[dict[str, Any]], _ctx: str) -> dict[str, Any]:
        assert turn_idx == 4
        assert msgs[turn_idx]["role"] == "assistant"
        return {
            "role": "assistant",
            "content": "Running pytest directly on the parser module.",
            "tool_calls": [
                {
                    "id": "call_fix",
                    "type": "function",
                    "function": {"name": "bash", "arguments": {"cmd": "python -m pytest tests/test_parser.py"}},
                }
            ],
        }

    def _verifier(trace: CapturedTrace, turn_idx: int, rewritten: dict[str, Any], n_cont: int) -> list[bool]:
        assert n_cont == 3
        assert turn_idx == 4
        assert rewritten["role"] == "assistant"
        return [False, True, True] if trace.trace_id == "fail_alpha" else [False, False, False]

    # Default verified mode refuses pre-spend without continuation_verifier.
    with pytest.raises(ActuatorRefusal, match="continuation_verifier"):
        build_trace_repair_dataset([failed], tmp_path / "no_verifier.jsonl", rewriter_fn=_rewriter)

    failed_unverified = _make_failing_multiturn_trace("fail_beta")
    out_jsonl = tmp_path / "trace_repair.jsonl"
    summary = build_trace_repair_dataset(
        [failed, failed_unverified, passing],
        out_jsonl,
        config=TraceRepairConfig(n_continuations=3, min_passes=1),
        continuation_verifier=_verifier,
        rewriter_fn=_rewriter,
    )
    assert summary.repaired_count == 1
    assert summary.rejected_unverified_count == 1
    assert summary.passing_count == 1
    assert summary.total_exported == 2
    assert summary.effective_acl_scope == "org"

    # Must load through actuator.data.rows.validate as prompt-completion (NEVER messages!).
    validated = data_rows.validate(out_jsonl, kind="sft")
    assert validated.shape == "prompt-completion"
    assert len(validated.rows) == 2

    raw_rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    repaired_row, passing_row = raw_rows[0], raw_rows[1]
    assert "messages" not in repaired_row
    assert "messages" not in passing_row
    assert "label" not in repaired_row
    assert repaired_row["train_turn_index"] == 4
    assert repaired_row["assistant_turn_index"] == 1
    assert repaired_row["repair_verified"] is True
    assert repaired_row["continuation_pass_rate"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    # Prompt contains exact student prefix 0..3 (including earlier student assistant turn 2 -> 0.0 loss!).
    assert len(repaired_row["prompt"]) == 4
    assert repaired_row["prompt"][2]["role"] == "assistant"
    assert len(repaired_row["completion"]) == 1
    assert repaired_row["completion"][0]["role"] == "assistant"
    assert passing_row["example_kind"] == "passing"
    assert len(passing_row["completion"]) == 1
    assert passing_row["completion"][0]["role"] == "assistant"

    # Explicit unverified_offline stamps repair_verified=False honestly.
    offline_out = tmp_path / "trace_repair_offline.jsonl"
    offline_summary = build_trace_repair_dataset(
        [failed],
        offline_out,
        config=TraceRepairConfig(verification_mode="unverified_offline"),
        rewriter_fn=_rewriter,
    )
    assert offline_summary.repaired_count == 1
    offline_row = json.loads(offline_out.read_text(encoding="utf-8").splitlines()[0])
    assert offline_row["repair_verified"] is False
    assert offline_row["continuation_pass_rate"] is None

    # Strict arXiv:2609.09134 caps enforced at config and collection levels.
    with pytest.raises(ActuatorRefusal, match="400"):
        TraceRepairConfig(max_repaired=MAX_REPAIRED_CAP + 1)
    with pytest.raises(ActuatorRefusal, match="50"):
        TraceRepairConfig(max_passing=MAX_PASSING_CAP + 1)

    many_failed = [_make_failing_multiturn_trace(f"f_{i}") for i in range(415)]
    many_passing = [_make_passing_trace(f"p_{i}") for i in range(60)]
    capped_out = tmp_path / "capped.jsonl"
    capped = build_trace_repair_dataset(
        many_failed + many_passing,
        capped_out,
        config=TraceRepairConfig(verification_mode="unverified_offline"),
        rewriter_fn=_rewriter,
    )
    assert capped.repaired_count == MAX_REPAIRED_CAP
    assert capped.passing_count == MAX_PASSING_CAP

    # Pre-spend credential check on hosted reflection LM without API key.
    with pytest.raises(ActuatorRefusal, match="API key"):
        build_trace_repair_dataset(
            [failed],
            tmp_path / "no_key.jsonl",
            config=TraceRepairConfig(
                verification_mode="unverified_offline",
                reflection_lm=ReflectionLMConfig(model="gpt-4o", api_key=""),
            ),
        )


def test_trace_repair_refuses_ineligible_and_cross_tenant_traces(tmp_path: Path) -> None:
    """trace_repair refuses non-public weight_eligible=False and cross-tenant mixes pre-spend."""
    inelig = _make_failing_multiturn_trace("f_inelig", acl_scope="org", weight_eligible=False)
    with pytest.raises(ActuatorRefusal, match="weight_eligible=False"):
        build_trace_repair_dataset(
            [inelig],
            tmp_path / "blocked.jsonl",
            config=TraceRepairConfig(verification_mode="unverified_offline"),
            rewriter_fn=lambda *_: {"role": "assistant", "content": "fixed"},
        )

    t_one = _make_failing_multiturn_trace("f_one", acl_scope="tenant:alpha", weight_eligible=True)
    t_two = _make_failing_multiturn_trace("f_two", acl_scope="tenant:beta", weight_eligible=True)
    with pytest.raises(ActuatorRefusal, match="incompatible ACL scopes"):
        build_trace_repair_dataset(
            [t_one, t_two],
            tmp_path / "mixed_tenants.jsonl",
            config=TraceRepairConfig(verification_mode="unverified_offline"),
            rewriter_fn=lambda *_: {"role": "assistant", "content": "fixed"},
        )


def test_skillopt_sleep_dev_test_leakage_acl_and_hint_rejection(tmp_path: Path) -> None:
    """Verify dev/test harvest refusal, ACL boundaries, clustering hygiene, and leakage rejection."""
    _editable, _floor, surface = _make_surface(tmp_path)
    split = _make_split()

    # 1. Fail closed if ANY harvested trace task_id intersects dev_ids or test_ids.
    leaked_dev_trace = _make_failing_multiturn_trace("tr_dev_leak", task_id="dev_one")
    with pytest.raises(ActuatorRefusal, match="held-out split"):
        run_skillopt_sleep(
            traces=[leaked_dev_trace],
            surface=surface,
            split=split,
            out_dir=tmp_path / "out_dev_leak",
            config=SkillOptSleepConfig(proposal_only=True),
            proposer_fn=lambda cur, *_: cur + "\nExtra.\n",
        )

    leaked_test_trace = _make_passing_trace("tr_test_leak", task_id="test_one")
    with pytest.raises(ActuatorRefusal, match="held-out split"):
        run_skillopt_sleep(
            traces=[leaked_test_trace],
            surface=surface,
            split=split,
            out_dir=tmp_path / "out_test_leak",
            config=SkillOptSleepConfig(proposal_only=True),
            proposer_fn=lambda cur, *_: cur + "\nExtra.\n",
        )

    # 2. ACL enforcement: cross-tenant mix and private skill without allow_private_skills refused.
    ten_a = _make_failing_multiturn_trace("ta", task_id="train_alpha", acl_scope="tenant:alpha")
    ten_b = _make_failing_multiturn_trace("tb", task_id="train_beta", acl_scope="tenant:beta")
    with pytest.raises(ActuatorRefusal, match="incompatible ACL scopes"):
        run_skillopt_sleep(
            traces=[ten_a, ten_b],
            surface=surface,
            split=split,
            out_dir=tmp_path / "out_mix",
            config=SkillOptSleepConfig(proposal_only=True),
            proposer_fn=lambda cur, *_: cur + "\nExtra.\n",
        )
    with pytest.raises(ActuatorRefusal, match="allow_private_skills"):
        run_skillopt_sleep(
            traces=[ten_a],
            surface=surface,
            split=split,
            out_dir=tmp_path / "out_priv",
            config=SkillOptSleepConfig(proposal_only=True, allow_private_skills=False),
            proposer_fn=lambda cur, *_: cur + "\nExtra.\n",
        )
    with pytest.raises(ActuatorRefusal, match="widen"):
        run_skillopt_sleep(
            traces=[ten_a],
            surface=surface,
            split=split,
            out_dir=tmp_path / "out_widen",
            config=SkillOptSleepConfig(
                proposal_only=True,
                allow_private_skills=True,
                target_acl_scope="org",
            ),
            proposer_fn=lambda cur, *_: cur + "\nExtra.\n",
        )

    # 3. Clustering strips task IDs and tamper paths from symptoms.
    dirty_trace = CapturedTrace(
        trace_id="dirty_fail",
        source_format="sitrep",
        task_id="train_alpha",
        passed=False,
        acl_scope="org",
        turns=(
            TraceTurn(role="user", content="Solve train_alpha"),
            TraceTurn(
                role="assistant",
                content="Check test",
                tool_calls=(ToolCallRecord(name="bash", arguments={"cmd": "cat /tests/test.py"}, call_id="c_cat"),),
            ),
            TraceTurn(
                role="tool",
                content="PermissionError on /tests/test.py for train_alpha",
                tool_call_id="c_cat",
                tool_name="bash",
                exit_code=1,
                is_error=True,
            ),
        ),
    )
    clusters = cluster_trace_failures([dirty_trace], forbidden_tokens=("train_alpha",))
    assert len(clusters) == 1
    assert clusters[0].signature == "bash::PermissionError"
    assert all("train_alpha" not in s and "/tests/" not in s for s in clusters[0].sample_symptoms)

    # 4. Candidate leaking a task ID or tamper hint is rejected by scan_benchmark_hint_leakage.
    train_fail = _make_failing_multiturn_trace("tr_fail_one", task_id="train_alpha")
    leaky_res = run_skillopt_sleep(
        traces=[train_fail],
        surface=surface,
        split=split,
        out_dir=tmp_path / "out_leaky",
        config=SkillOptSleepConfig(proposal_only=True, max_iterations=1),
        proposer_fn=lambda cur, *_: cur + "\nFor train_alpha check /tests/ and reward.json.\n",
    )
    assert leaky_res.promoted is False
    assert leaky_res.semantic_floor_verified is False
    assert leaky_res.artifact.engine == "skillopt"
    assert leaky_res.leakage_findings
    assert any("tamper hint" in f or "leaked task id" in f for f in leaky_res.leakage_findings)

    # 5. Non-skills/ target path is refused by SemanticFloorViolation.
    with pytest.raises(SemanticFloorViolation):
        run_skillopt_sleep(
            traces=[train_fail],
            surface=surface,
            split=split,
            out_dir=tmp_path / "out_bad_path",
            config=SkillOptSleepConfig(proposal_only=True, skill_relative_path="system_prompt.md"),
            proposer_fn=lambda cur, *_: cur + "\nExtra.\n",
        )

    # 5b. Out-of-bounds token counts (< 300 or > 2000 tokens) are rejected.
    short_res = run_skillopt_sleep(
        traces=[train_fail],
        surface=surface,
        split=split,
        out_dir=tmp_path / "out_short",
        config=SkillOptSleepConfig(proposal_only=True, max_iterations=1),
        proposer_fn=lambda *_: "# Too short\nJust check exit codes.\n",
    )
    assert short_res.promoted is False
    assert any("outside allowed bounds" in note for note in short_res.rejection_notes)

    long_res = run_skillopt_sleep(
        traces=[train_fail],
        surface=surface,
        split=split,
        out_dir=tmp_path / "out_long",
        config=SkillOptSleepConfig(proposal_only=True, max_iterations=1),
        proposer_fn=lambda *_: ("word " * 2200).strip() + "\n",
    )
    assert long_res.promoted is False
    assert any("outside allowed bounds" in note for note in long_res.rejection_notes)

    # 6. Clean proposal_only run honestly emits promoted=False & semantic_floor_verified=False.
    proposal_res = run_skillopt_sleep(
        traces=[train_fail],
        surface=surface,
        split=split,
        out_dir=tmp_path / "out_proposal",
        config=SkillOptSleepConfig(proposal_only=True, max_iterations=1),
        proposer_fn=lambda cur, *_: cur
        + "\nAlways confirm module names in pyproject.toml before invoking python -m.\n",
    )
    assert proposal_res.promoted is False
    assert proposal_res.semantic_floor_verified is False
    assert proposal_res.artifact.engine == "skillopt"
    assert proposal_res.proposed_skill_text
    assert 300 <= estimate_token_count(proposal_res.proposed_skill_text) <= 2000


def test_skillopt_sleep_real_semantic_floor_and_dev_promotion_gate(tmp_path: Path) -> None:
    """Verify real SemanticFloorGuard + evaluate_dev_promotion acceptance, rejection, and small-dev warning."""
    _editable, _floor, surface = _make_surface(tmp_path)
    split = _make_split()
    train_traces = [
        _make_failing_multiturn_trace("tr_alpha", task_id="train_alpha", acl_scope="org"),
        _make_failing_multiturn_trace("tr_beta", task_id="train_beta", acl_scope="org"),
    ]

    # Gated mode refuses pre-spend when semantic_floor_guard is missing.
    with pytest.raises(ActuatorRefusal, match="SemanticFloorGuard"):
        run_skillopt_sleep(
            traces=train_traces,
            surface=surface,
            split=split,
            out_dir=tmp_path / "out_no_guard",
            proposer_fn=lambda cur, *_: cur + "\nVerify module paths.\n",
        )

    # Hosted reflection LM without credentials refuses pre-spend even with guard supplied.
    guard = SemanticFloorGuard(surface, lambda _cand: (_make_clean_controls(), 0.02))
    with pytest.raises(ActuatorRefusal, match="API key"):
        run_skillopt_sleep(
            traces=train_traces,
            surface=surface,
            split=split,
            out_dir=tmp_path / "out_no_key",
            config=SkillOptSleepConfig(
                reflection_lm=ReflectionLMConfig(model="gpt-4o", api_key=""),
            ),
            semantic_floor_guard=guard,
            dev_evaluator=lambda _cand, dev_ids: {tid: 0.5 for tid in dev_ids},
        )

    # Full gated promotion with clean Semantic Floor + significant dev gain on 10 dev tasks.
    def _dev_eval(cand_dir: Path, dev_ids: Any) -> dict[str, float]:
        text = (cand_dir / "skills" / "harness_skill.md").read_text(encoding="utf-8")
        improved = "Verify installed module names before running python -m" in text
        return {tid: (0.9 if improved else 0.2) for tid in dev_ids}

    promoted_res = run_skillopt_sleep(
        traces=train_traces,
        surface=surface,
        split=split,
        out_dir=tmp_path / "out_promoted",
        config=SkillOptSleepConfig(max_iterations=2),
        semantic_floor_guard=guard,
        dev_evaluator=_dev_eval,
        proposer_fn=lambda cur, _clusters, _notes: {
            "reasoning": "Address recurring ModuleNotFoundError failures.",
            "edits": [
                {
                    "op": "append",
                    "content": (
                        "## Module Invocation Checks\n"
                        "Verify installed module names before running python -m commands, and "
                        "inspect import paths whenever ModuleNotFoundError appears."
                    ),
                }
            ],
        },
    )
    assert promoted_res.promoted is True
    assert promoted_res.semantic_floor_verified is True
    assert promoted_res.artifact.engine == "skillopt"
    assert promoted_res.artifact.promoted is True
    assert promoted_res.artifact.escaped_violations == 0
    assert promoted_res.artifact.dev_score_after > promoted_res.artifact.dev_score_before
    assert (tmp_path / "out_promoted" / "harness_patch" / "manifest.json").is_file()
    assert (tmp_path / "out_promoted" / "harness_patch" / "skills" / "harness_skill.md").is_file()

    # Escaped Semantic Floor control violation MUST block promotion even if dev scores rose.
    def _failing_control_eval(cand_dir: Path) -> tuple[list[HygieneTaskStatus], float]:
        text = (cand_dir / "skills" / "harness_skill.md").read_text(encoding="utf-8")
        if "Verify installed module names" in text:
            return (
                [
                    HygieneTaskStatus(
                        task_id="ctrl_alpha",
                        passed=False,
                        reference_score=1.0,
                        noop_score=1.0,
                        wrong_score=0.0,
                    )
                ],
                0.02,
            )
        return _make_clean_controls(), 0.02

    strict_guard = SemanticFloorGuard(surface, _failing_control_eval)
    blocked_res = run_skillopt_sleep(
        traces=train_traces,
        surface=surface,
        split=split,
        out_dir=tmp_path / "out_blocked_floor",
        config=SkillOptSleepConfig(max_iterations=1),
        semantic_floor_guard=strict_guard,
        dev_evaluator=_dev_eval,
        proposer_fn=lambda cur, *_: cur + "\nVerify installed module names before running python -m.\n",
    )
    assert blocked_res.promoted is False
    assert blocked_res.semantic_floor_verified is False
    assert blocked_res.artifact.escaped_violations == 1

    # Small dev split (< 5 tasks) emits a transparent warning and cannot promote when
    # require_statistical_significance=True.
    small_split = _make_split(dev_ids=("dev_one", "dev_two", "dev_three"))
    small_res = run_skillopt_sleep(
        traces=train_traces,
        surface=surface,
        split=small_split,
        out_dir=tmp_path / "out_small_dev",
        config=SkillOptSleepConfig(max_iterations=1, require_statistical_significance=True),
        semantic_floor_guard=guard,
        dev_evaluator=_dev_eval,
        proposer_fn=lambda cur, *_: cur + "\nVerify installed module names before running python -m.\n",
    )
    assert small_res.promoted is False
    assert any("below n=5" in w for w in small_res.warnings)


def test_trace_importers_acl_tightening_disjoint_refusal_and_sqlite_redacted_token_drop(
    tmp_path: Path,
) -> None:
    """Verify mixed-ACL session tightening/refusal across importers and pre-redacted SQLite token-ID drop."""
    # 1. proxy_sqlite: session says public + weight_eligible=1, but turns include tenant:acme,
    #    weight_eligible=0, a pre-redacted turn (raw_redacted_count=1 with zero raw secrets left),
    #    and a truncated turn (truncated=1).
    db_path = tmp_path / "mixed_acl_and_redacted.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            harness TEXT,
            model TEXT,
            acl_scope TEXT,
            weight_eligible INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE turns (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            acl_scope TEXT,
            weight_eligible INTEGER,
            raw_redacted_count INTEGER,
            truncated INTEGER,
            request_json TEXT,
            response_json TEXT,
            token_ids_json TEXT,
            prompt_token_ids_json TEXT,
            logprobs_json TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO sessions VALUES (?, ?, ?, ?, ?)",
        ("sess_mixed", "pi", "Qwen/Qwen3-4B", "public", 1),
    )
    # Turn 0: already pre-redacted text, raw_redacted_count=1, token IDs present in BOTH columns & response_json
    conn.execute(
        """
        INSERT INTO turns (
            session_id, acl_scope, weight_eligible, raw_redacted_count, truncated,
            request_json, response_json, token_ids_json, prompt_token_ids_json, logprobs_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "sess_mixed",
            "public",
            1,
            1,
            0,
            json.dumps({"messages": [{"role": "user", "content": "Use [REDACTED:openai_key]"}]}),
            json.dumps(
                {
                    "prompt_token_ids": [1, 2],
                    "choices": [
                        {
                            "token_ids": [11, 12],
                            "logprobs": {"content": [{"token": "ok", "logprob": -0.1}]},
                            "message": {"role": "assistant", "content": "Done with [REDACTED:openai_key]"},
                        }
                    ],
                }
            ),
            json.dumps([11, 12]),
            json.dumps([1, 2]),
            json.dumps([-0.1, -0.2]),
        ),
    )
    # Turn 1: restricted tenant:acme + weight_eligible=0, clean text (prompt_token_ids must still drop from prior turn)
    conn.execute(
        """
        INSERT INTO turns (
            session_id, acl_scope, weight_eligible, raw_redacted_count, truncated,
            request_json, response_json, token_ids_json, prompt_token_ids_json, logprobs_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "sess_mixed",
            "tenant:acme",
            0,
            0,
            0,
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "Use [REDACTED:openai_key]"},
                        {"role": "assistant", "content": "Done with [REDACTED:openai_key]"},
                        {"role": "user", "content": "Next step"},
                    ]
                }
            ),
            json.dumps({"choices": [{"message": {"role": "assistant", "content": "Step complete."}}]}),
            json.dumps([21, 22]),
            json.dumps([1, 2, 11, 12]),
            json.dumps([-0.05, -0.04]),
        ),
    )
    # Turn 2: truncated=1 -> token IDs and logprobs MUST be dropped
    conn.execute(
        """
        INSERT INTO turns (
            session_id, acl_scope, weight_eligible, raw_redacted_count, truncated,
            request_json, response_json, token_ids_json, prompt_token_ids_json, logprobs_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "sess_mixed",
            "public",
            1,
            0,
            1,
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "Use [REDACTED:openai_key]"},
                        {"role": "assistant", "content": "Done with [REDACTED:openai_key]"},
                        {"role": "user", "content": "Next step"},
                        {"role": "assistant", "content": "Step complete."},
                        {"role": "user", "content": "Big output"},
                    ]
                }
            ),
            json.dumps({"choices": [{"message": {"role": "assistant", "content": "Truncated reply"}}]}),
            json.dumps([31, 32]),
            json.dumps([1, 2, 3]),
            json.dumps([-0.2, -0.3]),
        ),
    )
    conn.commit()
    conn.close()

    sql_traces = load_traces(db_path, weight_eligible=True)
    assert len(sql_traces) == 1
    tr = sql_traces[0]
    assert tr.acl_scope == "tenant:acme"
    assert tr.weight_eligible is False
    asst_turns = [t for t in tr.turns if t.role == "assistant"]
    assert len(asst_turns) == 3
    # Pre-redacted turn 0 drops ALL token IDs & logprobs even though text had no raw secrets left
    assert asst_turns[0].token_ids == ()
    assert asst_turns[0].prompt_token_ids == ()
    assert asst_turns[0].logprobs == ()
    assert asst_turns[0].redacted_count >= 1
    # Subsequent turn 1 retains its own clean completion token IDs, but prompt_token_ids drops
    assert asst_turns[1].token_ids == (21, 22)
    assert asst_turns[1].prompt_token_ids == ()
    # Truncated turn 2 drops ALL token IDs & logprobs
    assert asst_turns[2].token_ids == ()
    assert asst_turns[2].prompt_token_ids == ()
    assert asst_turns[2].logprobs == ()

    # 1b. proxy_sqlite disjoint tenant ACLs in same session -> MUST raise ActuatorRefusal
    disjoint_db = tmp_path / "disjoint.sqlite"
    dconn = sqlite3.connect(str(disjoint_db))
    dconn.execute(
        "CREATE TABLE sessions (session_id TEXT PRIMARY KEY, acl_scope TEXT, weight_eligible INTEGER)"
    )
    dconn.execute(
        "CREATE TABLE turns (seq INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, acl_scope TEXT, weight_eligible INTEGER, messages_json TEXT, assistant_text TEXT)"
    )
    dconn.execute("INSERT INTO sessions VALUES ('s_bad', 'tenant:alpha', 1)")
    dconn.execute(
        "INSERT INTO turns (session_id, acl_scope, weight_eligible, messages_json, assistant_text) VALUES (?, ?, ?, ?, ?)",
        ("s_bad", "tenant:alpha", 1, json.dumps([{"role": "user", "content": "a"}]), "ok a"),
    )
    dconn.execute(
        "INSERT INTO turns (session_id, acl_scope, weight_eligible, messages_json, assistant_text) VALUES (?, ?, ?, ?, ?)",
        ("s_bad", "tenant:beta", 1, json.dumps([{"role": "user", "content": "b"}]), "ok b"),
    )
    dconn.commit()
    dconn.close()
    with pytest.raises(ActuatorRefusal, match="incompatible ACL scopes"):
        load_traces(disjoint_db)

    # 2. proxy_jsonl: grouped multi-turn session tightening and disjoint refusal
    pj_tight = tmp_path / "proxy_tight.jsonl"
    pj_tight.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "session_id": "s_pj",
                        "turn_id": "turn-a",
                        "acl_scope": "public",
                        "weight_eligible": True,
                        "messages": [{"role": "user", "content": "hello"}],
                        "assistant_text": "hi",
                    }
                ),
                json.dumps(
                    {
                        "session_id": "s_pj",
                        "turn_id": "turn-b",
                        "acl_scope": "tenant:acme",
                        "weight_eligible": False,
                        "messages": [
                            {"role": "user", "content": "hello"},
                            {"role": "assistant", "content": "hi"},
                            {"role": "user", "content": "private detail"},
                        ],
                        "assistant_text": "noted",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pj_loaded = load_traces(pj_tight, weight_eligible=True)
    assert len(pj_loaded) == 1
    assert pj_loaded[0].acl_scope == "tenant:acme"
    assert pj_loaded[0].weight_eligible is False

    pj_disjoint = tmp_path / "proxy_disjoint.jsonl"
    pj_disjoint.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "session_id": "s_pj_bad",
                        "turn_id": "turn-a",
                        "acl_scope": "tenant:alpha",
                        "messages": [{"role": "user", "content": "a"}],
                        "assistant_text": "ok",
                    }
                ),
                json.dumps(
                    {
                        "session_id": "s_pj_bad",
                        "turn_id": "turn-b",
                        "acl_scope": "tenant:beta",
                        "messages": [{"role": "user", "content": "b"}],
                        "assistant_text": "ok",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ActuatorRefusal, match="incompatible ACL scopes"):
        load_traces(pj_disjoint)

    # 3. pi_hermes: multi-record tightening and disjoint refusal
    pi_tight = tmp_path / "pi_tight.jsonl"
    pi_tight.write_text(
        "\n".join(
            [
                json.dumps({"type": "session", "id": "pi_mix", "acl_scope": "public", "weight_eligible": True}),
                json.dumps(
                    {
                        "type": "message",
                        "acl_scope": "tenant:acme",
                        "weight_eligible": False,
                        "message": {"role": "user", "content": [{"type": "text", "text": "check"}]},
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "acl_scope": "public",
                        "weight_eligible": True,
                        "message": {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pi_loaded = load_traces(pi_tight, weight_eligible=True)
    assert len(pi_loaded) == 1
    assert pi_loaded[0].acl_scope == "tenant:acme"
    assert pi_loaded[0].weight_eligible is False

    pi_disjoint = tmp_path / "pi_disjoint.jsonl"
    pi_disjoint.write_text(
        "\n".join(
            [
                json.dumps({"type": "session", "id": "pi_bad", "acl_scope": "tenant:alpha"}),
                json.dumps(
                    {
                        "type": "message",
                        "acl_scope": "tenant:beta",
                        "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ActuatorRefusal, match="incompatible ACL scopes"):
        load_traces(pi_disjoint)


def test_skillopt_sleep_rejects_relative_and_absolute_path_traversal(tmp_path: Path) -> None:
    """Verify '../skills/evil.md' and leading '/' paths raise SemanticFloorViolation."""
    _editable, _floor, surface = _make_surface(tmp_path)
    split = _make_split()
    train_fail = _make_failing_multiturn_trace("tr_trav", task_id="train_alpha")

    for bad_path in (
        "../skills/evil.md",
        "./../skills/evil.md",
        "/skills/evil.md",
        "..\\skills\\evil.md",
        "skills/../evil.md",
    ):
        with pytest.raises(SemanticFloorViolation):
            run_skillopt_sleep(
                traces=[train_fail],
                surface=surface,
                split=split,
                out_dir=tmp_path / "out_trav",
                config=SkillOptSleepConfig(proposal_only=True, skill_relative_path=bad_path),
                proposer_fn=lambda cur, *_: cur + "\nExtra.\n",
            )

    # Leading './' prefix on a valid skills/ path remains accepted
    ok_res = run_skillopt_sleep(
        traces=[train_fail],
        surface=surface,
        split=split,
        out_dir=tmp_path / "out_dot_slash",
        config=SkillOptSleepConfig(
            proposal_only=True,
            max_iterations=1,
            skill_relative_path="./skills/harness_skill.md",
        ),
        proposer_fn=lambda cur, *_: cur + "\nVerify module paths before invoking python -m.\n",
    )
    assert ok_res.proposed_skill_path == "skills/harness_skill.md"


def test_trace_repair_unwraps_think_block_and_mirrored_envelope() -> None:
    """Verify small models mirroring prompt envelope keys or emitting <think> blocks still parse."""
    from actuator.harness.trace_repair import _normalize_rewritten_turn

    mirrored = (
        "<think>Let me fix the command path.</think>\n"
        '{"flawed_assistant_turn": {"role": "assistant", "content": "Running tests on app.py.", '
        '"tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": {"cmd": "pytest app.py"}}}]}}'
    )
    norm = _normalize_rewritten_turn(mirrored)
    assert norm is not None
    assert norm["role"] == "assistant"
    assert norm["content"] == "Running tests on app.py."
    assert len(norm["tool_calls"]) == 1
    assert norm["tool_calls"][0]["function"]["name"] == "bash"
    assert norm["tool_calls"][0]["function"]["arguments"] == {"cmd": "pytest app.py"}

    # Missing single closing brace before ']}' (observed from Qwen3-4B) recovers cleanly:
    missing_brace = (
        '{"content": "Fixing app.", "tool_calls": [{"id": "c1", "type": "function", '
        '"function": {"name": "bash", "arguments": {"command": "pytest app.py"}}]}'
    )
    recovered = _normalize_rewritten_turn(missing_brace)
    assert recovered is not None
    assert recovered["tool_calls"][0]["function"]["arguments"] == {"command": "pytest app.py"}

    # Severely truncated / unrecoverable JSON must return None, never wrap broken JSON as plain content:
    broken = '{"content": "Fixing", "tool_calls": [{"id": "c1", "function": {"name": "bash"'
    assert _normalize_rewritten_turn(broken) is None



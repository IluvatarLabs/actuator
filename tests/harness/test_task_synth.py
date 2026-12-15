"""Tests for local operational trace synthesis, 4-control hygiene, AST anti-cheat, and mutants."""

from __future__ import annotations

import ast
import json
import stat
import sys
import tomllib
import types
from pathlib import Path
from typing import Any

import pytest

from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import HygieneTaskStatus
from actuator.harness.hygiene import (
    CONTROL_NAMES,
    EXTENDED_CONTROL_NAMES,
    audit_task_static,
    evaluate_control_scores,
    run_verifier_hygiene,
    task_has_alt_valid,
)
from actuator.harness.qualify import infer_task_families
from actuator.harness.task_synth import (
    SUPPORTED_FAMILIES,
    TASK_SYNTH_SCHEMA,
    VERIFY_MODES,
    TaskSynthConfig,
    audit_synthesized_verifier,
    generate_python_mutants,
    parse_operational_traces,
    synthesize_tasks,
    verify_synthesized_task,
)

# ---------------------------------------------------------------------------
# Trace Fixture Builders
# ---------------------------------------------------------------------------

_BUGGY_CALC = """\
def add(a: int, b: int) -> int:
    return a - b

def is_positive(n: int) -> bool:
    return n < 0
"""

_FIXED_CALC = """\
def add(a: int, b: int) -> int:
    return a + b

def is_positive(n: int) -> bool:
    return n > 0
"""

_TEST_CALC = """\
from calc import add, is_positive


def test_add():
    assert add(2, 3) == 5
    assert add(-1, 4) == 3
    assert add(0, 7) == 7


def test_is_positive():
    assert is_positive(5) is True
    assert is_positive(0) is False
    assert is_positive(-3) is False
"""


def _write_claude_code_repair_trace(
    path: Path,
    *,
    session_id: str = "cc-sess-1",
    prompt: str = "Fix the math bugs in calc.py so tests pass.",
    buggy: str = _BUGGY_CALC,
    fixed: str = _FIXED_CALC,
    tests: str = _TEST_CALC,
) -> Path:
    lines = [
        {"type": "summary", "summary": "metadata line without sessionId"},
        {
            "type": "user",
            "sessionId": session_id,
            "message": {"role": "user", "content": [{"type": "text", "text": prompt}]},
        },
        {
            "type": "assistant",
            "sessionId": session_id,
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu-1",
                        "name": "Write",
                        "input": {"file_path": "/workspace/calc.py", "content": buggy},
                    },
                    {
                        "type": "tool_use",
                        "id": "tu-2",
                        "name": "Write",
                        "input": {"file_path": "/workspace/test_calc.py", "content": tests},
                    },
                ],
            },
        },
        {
            "type": "user",
            "sessionId": session_id,
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu-1", "content": "wrote calc.py"},
                    {"type": "tool_result", "tool_use_id": "tu-2", "content": "wrote test_calc.py"},
                ],
            },
        },
        {
            "type": "assistant",
            "sessionId": session_id,
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu-3",
                        "name": "Bash",
                        "input": {"command": "pytest -q"},
                    }
                ],
            },
        },
        {
            "type": "user",
            "sessionId": session_id,
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu-3",
                        "is_error": True,
                        "content": "2 failed in 0.05s\nExit code: 1",
                    }
                ],
            },
        },
        {
            "type": "assistant",
            "sessionId": session_id,
            "message": {
                "role": "assistant",
                "content": [
                    (
                        {
                            "type": "tool_use",
                            "id": "tu-4",
                            "name": "MultiEdit",
                            "input": {
                                "file_path": "/workspace/calc.py",
                                "edits": [
                                    {"old_string": "return a - b", "new_string": "return a + b"},
                                    {"old_string": "return n < 0", "new_string": "return n > 0"},
                                ],
                            },
                        }
                        if (buggy == _BUGGY_CALC and fixed == _FIXED_CALC)
                        else {
                            "type": "tool_use",
                            "id": "tu-4",
                            "name": "Write",
                            "input": {"file_path": "/workspace/calc.py", "content": fixed},
                        }
                    )
                ],
            },
        },
        {
            "type": "user",
            "sessionId": session_id,
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu-4", "content": "edited calc.py"}
                ],
            },
        },
        {
            "type": "assistant",
            "sessionId": session_id,
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu-5",
                        "name": "Bash",
                        "input": {"command": "pytest -q"},
                    }
                ],
            },
        },
        {
            "type": "user",
            "sessionId": session_id,
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu-5",
                        "is_error": False,
                        "content": "2 passed in 0.03s\nExit code: 0",
                    }
                ],
            },
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in lines) + "\n", encoding="utf-8")
    return path


def _write_codex_repair_trace(path: Path) -> Path:
    patch_add = (
        "*** Begin Patch\n"
        "*** Add File: calc.py\n"
        "+def add(a, b):\n"
        "+    return a - b\n"
        "*** Add File: test_calc.py\n"
        "+from calc import add\n"
        "+def test_add():\n"
        "+    assert add(4, 6) == 10\n"
        "+    assert add(1, 2) == 3\n"
        "*** End Patch"
    )
    patch_fix = (
        "*** Begin Patch\n"
        "*** Update File: calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
        "*** End Patch"
    )
    lines = [
        {"type": "session_meta", "payload": {"id": "codex-sess-42"}},
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Repair add() in calc.py."}],
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "custom_tool_call",
                "call_id": "c1",
                "name": "apply_patch",
                "input": patch_add,
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "call_id": "c2",
                "name": "shell",
                "arguments": json.dumps({"command": ["bash", "-lc", "pytest -q"]}),
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "c2",
                "output": json.dumps({"output": "1 failed", "metadata": {"exit_code": 1}}),
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "custom_tool_call",
                "call_id": "c3",
                "name": "apply_patch",
                "input": patch_fix,
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "call_id": "c4",
                "name": "shell",
                "arguments": json.dumps({"command": ["bash", "-lc", "pytest -q"]}),
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "c4",
                "output": json.dumps({"output": "1 passed", "metadata": {"exit_code": 0}}),
            },
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in lines) + "\n", encoding="utf-8")
    return path


def _write_pi_build_trace(path: Path) -> Path:
    lines = [
        {"type": "session", "id": "pi-sess-7"},
        {"type": "message", "message": {"role": "user", "content": "Build a clamp utility module."}},
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "toolCalls": [
                    {
                        "id": "p1",
                        "name": "write",
                        "arguments": {
                            "path": "clamp.py",
                            "content": (
                                "def clamp(val: int, lo: int, hi: int) -> int:\n"
                                "    if val < lo:\n"
                                "        return lo\n"
                                "    if val > hi:\n"
                                "        return hi\n"
                                "    return val\n"
                            ),
                        },
                    },
                    {
                        "id": "p2",
                        "name": "write",
                        "arguments": {
                            "path": "test_clamp.py",
                            "content": (
                                "from clamp import clamp\n"
                                "def test_clamp():\n"
                                "    assert clamp(5, 1, 10) == 5\n"
                                "    assert clamp(-2, 1, 10) == 1\n"
                                "    assert clamp(20, 1, 10) == 10\n"
                                "    assert clamp(1, 1, 10) == 1\n"
                                "    assert clamp(10, 1, 10) == 10\n"
                            ),
                        },
                    },
                    {
                        "id": "p3",
                        "name": "bash",
                        "arguments": {"command": "pytest -q"},
                    },
                ],
            },
        },
        {
            "type": "message",
            "message": {
                "role": "toolResult",
                "toolCallId": "p3",
                "isError": False,
                "details": {"exitCode": 0},
                "content": [{"type": "text", "text": "1 passed"}],
            },
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in lines) + "\n", encoding="utf-8")
    return path


def _write_atif_extend_trace(path: Path) -> Path:
    doc = {
        "schema_version": "ATIF-v1.7",
        "session_id": "atif-extend-1",
        "agent": {"name": "hermes", "version": "0.22.6"},
        "steps": [
            {"step_id": 1, "source": "user", "message": "Extend stats.py with median()."},
            {
                "step_id": 2,
                "source": "agent",
                "message": "Inspecting current files",
                "tool_calls": [
                    {
                        "tool_call_id": "a1",
                        "function_name": "write_file",
                        "arguments": {
                            "path": "stats.py",
                            "content": "def mean(xs):\n    return sum(xs) / len(xs)\n",
                        },
                    },
                    {
                        "tool_call_id": "a2",
                        "function_name": "write_file",
                        "arguments": {
                            "path": "test_stats.py",
                            "content": (
                                "from stats import mean\n"
                                "def test_mean():\n"
                                "    assert mean([2, 4]) == 3.0\n"
                            ),
                        },
                    },
                    {
                        "tool_call_id": "a3",
                        "function_name": "bash",
                        "arguments": {"command": "pytest -q"},
                    },
                ],
                "observation": {
                    "results": [
                        {"source_call_id": "a1", "content": "ok"},
                        {"source_call_id": "a2", "content": "ok"},
                        {"source_call_id": "a3", "content": "1 passed\nExit code: 0"},
                    ]
                },
            },
            {
                "step_id": 3,
                "source": "agent",
                "message": "Adding median()",
                "tool_calls": [
                    {
                        "tool_call_id": "a4",
                        "function_name": "write_file",
                        "arguments": {
                            "path": "stats.py",
                            "content": (
                                "def mean(xs):\n"
                                "    return sum(xs) / len(xs)\n\n"
                                "def median(xs):\n"
                                "    s = sorted(xs)\n"
                                "    n = len(s)\n"
                                "    mid = n // 2\n"
                                "    if n % 2 == 1:\n"
                                "        return s[mid]\n"
                                "    return (s[mid - 1] + s[mid]) / 2\n"
                            ),
                        },
                    },
                    {
                        "tool_call_id": "a5",
                        "function_name": "write_file",
                        "arguments": {
                            "path": "test_stats.py",
                            "content": (
                                "from stats import mean, median\n"
                                "def test_mean():\n"
                                "    assert mean([2, 4]) == 3.0\n"
                                "def test_median():\n"
                                "    assert median([3, 1, 2]) == 2\n"
                                "    assert median([1, 2, 3, 4]) == 2.5\n"
                            ),
                        },
                    },
                    {
                        "tool_call_id": "a6",
                        "function_name": "bash",
                        "arguments": {"command": "pytest -q"},
                    },
                ],
                "observation": {
                    "results": [
                        {"source_call_id": "a4", "content": "ok"},
                        {"source_call_id": "a5", "content": "ok"},
                        {"source_call_id": "a6", "content": "2 passed\nExit code: 0"},
                    ]
                },
            },
        ],
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _write_generic_openai_trace(path: Path) -> Path:
    doc = {
        "session_id": "opencode-9",
        "messages": [
            {"role": "user", "content": "Fix multiply in math_ops.py."},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "g1",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "math_ops.py", "content": "def mul(a, b):\n    return a + b\n"}
                            ),
                        },
                    },
                    {
                        "id": "g2",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {
                                    "path": "test_math_ops.py",
                                    "content": (
                                        "from math_ops import mul\n"
                                        "def test_mul():\n"
                                        "    assert mul(3, 4) == 12\n"
                                        "    assert mul(5, 2) == 10\n"
                                    ),
                                }
                            ),
                        },
                    },
                    {
                        "id": "g3",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": "pytest -q"}),
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "g3", "content": "1 failed\nExit code: 1"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "g4",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps(
                                {
                                    "path": "math_ops.py",
                                    "old_str": "return a + b",
                                    "new_str": "return a * b",
                                }
                            ),
                        },
                    },
                    {
                        "id": "g5",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": "pytest -q"}),
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "g5", "content": "1 passed\nExit code: 0"},
        ],
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Multi-Format Trace Parsing
# ---------------------------------------------------------------------------


def test_parse_all_five_trace_formats(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    _write_claude_code_repair_trace(traces_dir / "01_claude.jsonl")
    _write_codex_repair_trace(traces_dir / "02_codex.jsonl")
    _write_pi_build_trace(traces_dir / "03_pi.jsonl")
    _write_atif_extend_trace(traces_dir / "04_atif.json")
    _write_generic_openai_trace(traces_dir / "05_generic.json")
    # Corrupted file should be skipped gracefully without crashing.
    (traces_dir / "06_corrupt.json").write_text("{not valid json", encoding="utf-8")

    parsed = parse_operational_traces(traces_dir)
    assert len(parsed) == 5
    formats = {t["format"] for t in parsed}
    assert formats == {"claude_code", "codex", "pi", "atif", "generic"}
    source_ids = [t["source_trace"] for t in parsed]
    assert len(set(source_ids)) == 5
    for trace in parsed:
        assert trace["user_prompt"]
        assert trace["events"]
        assert any(ev["kind"] == "bash" and ev["is_test"] and ev["test_passed"] is True for ev in trace["events"])


def test_parse_missing_path_refuses(tmp_path: Path) -> None:
    with pytest.raises(ActuatorRefusal):
        parse_operational_traces(tmp_path / "does_not_exist.jsonl")


# ---------------------------------------------------------------------------
# 2. End-to-End Synthesis Across Families + Hardened Bundle Contract
# ---------------------------------------------------------------------------


def test_synthesize_repair_build_extend_local_python(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    _write_claude_code_repair_trace(traces_dir / "01_claude.jsonl")
    _write_codex_repair_trace(traces_dir / "02_codex.jsonl")
    _write_pi_build_trace(traces_dir / "03_pi.jsonl")
    _write_atif_extend_trace(traces_dir / "04_atif.json")
    _write_generic_openai_trace(traces_dir / "05_generic.json")

    out_dir = tmp_path / "out"
    report = synthesize_tasks(
        traces_dir,
        out_dir,
        families=SUPPORTED_FAMILIES,
        verify_mode="local_python",
        min_mutant_kill_rate=0.5,
    )

    assert report.schema_version == TASK_SYNTH_SCHEMA
    assert report.traces_read == 5
    assert report.traces_quarantined == 0
    assert report.candidates_built == 5
    assert len(report.passed_task_ids) == 5
    assert len(report.quarantined_tasks) == 0

    # Manifest written with 0600 permissions.
    manifest = Path(report.manifest_path)
    assert manifest.is_file()
    assert stat.S_IMODE(manifest.stat().st_mode) == 0o600
    loaded_manifest = json.loads(manifest.read_text(encoding="utf-8"))
    assert loaded_manifest["schema_version"] == TASK_SYNTH_SCHEMA
    assert loaded_manifest["passed_count"] == 5

    families_seen = {r.family for r in report.results}
    assert families_seen == {"repair", "build", "extend"}

    tasks_root = Path(report.tasks_dir)
    task_dirs = sorted(p for p in tasks_root.iterdir() if p.is_dir())
    assert len(task_dirs) == 5

    for res in report.results:
        assert res.passed is True
        assert res.reference_score == 1.0
        assert res.noop_score == 0.0
        assert res.wrong_score == 0.0
        assert res.alt_valid_score == 1.0
        assert res.mutants_total > 0
        assert res.mutant_kill_rate is not None and res.mutant_kill_rate >= 0.5
        assert audit_task_static(res.task_dir) == []
        assert audit_synthesized_verifier(res.task_dir) == []

        # Verify hardened single-container task.toml contract.
        with (res.task_dir / "task.toml").open("rb") as handle:
            cfg = tomllib.load(handle)
        assert cfg["environment"]["network_mode"] == "no-network"
        assert cfg["agent"]["network_mode"] == "no-network"
        assert cfg["verifier"]["network_mode"] == "no-network"
        assert "environment" not in cfg["verifier"]
        assert cfg["environment"].get("allow_internet") is not True
        assert cfg["metadata"]["synthesized_by"] == "actuator.task_synth"
        assert cfg["metadata"]["license"] == "proprietary-derived"
        assert (res.task_dir / "solution" / "solve.sh").is_file()
        assert (res.task_dir / "solution" / "alt_solve.sh").is_file()
        assert (res.task_dir / "solution" / "solve.sh").read_text() != (
            res.task_dir / "solution" / "alt_solve.sh"
        ).read_text()
        assert not any(p.is_symlink() for p in res.task_dir.rglob("*"))

    # Verify qualify.py splits synthesized tasks cleanly by source_trace (even for same synth family).
    repair_dirs = [r.task_dir for r in report.results if r.family == "repair"]
    assert len(repair_dirs) == 3
    fmap, fkey = infer_task_families(repair_dirs)
    assert fkey == "metadata.family"
    assert len(set(fmap.values())) == 3


def test_synthesize_respects_max_tasks_and_static_mode(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    _write_claude_code_repair_trace(traces_dir / "a.jsonl", session_id="s1")
    _write_codex_repair_trace(traces_dir / "b.jsonl")

    cfg = TaskSynthConfig(traces_path=traces_dir, out_dir=tmp_path / "out", verify_mode="static", max_tasks=1)
    report = synthesize_tasks(
        cfg.traces_path,
        cfg.out_dir,
        families=cfg.families,
        verify_mode=cfg.verify_mode,
        max_tasks=cfg.max_tasks,
    )
    assert report.candidates_built == 1
    assert len(report.passed_task_ids) == 1
    r0 = report.results[0]
    assert r0.verify_mode == "static"
    assert r0.reference_score is None
    assert r0.mutants_total == 0


# ---------------------------------------------------------------------------
# 3. Pre-Write Redaction, Path Traversal Rejection & atif-scan Gate
# ---------------------------------------------------------------------------


def test_redaction_and_path_traversal_rejection(tmp_path: Path) -> None:
    # Dynamically assemble test secrets and developer paths so no literals live in source.
    fake_home = "/" + "Users" + "/alice/secret-repo"
    fake_linux = "/" + "home" + "/bob/project"
    fake_api = "sk-" + "proj-" + ("A" * 28)
    fake_email = "alice" + "@example.com"

    trace_path = tmp_path / "dirty.jsonl"
    lines = [
        {
            "type": "user",
            "sessionId": "dirty-1",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Fix calc in {fake_home} and {fake_linux}; contact {fake_email} key={fake_api}",
                    }
                ],
            },
        },
        {
            "type": "assistant",
            "sessionId": "dirty-1",
            "message": {
                "role": "assistant",
                "content": [
                    # Path traversal & host escape attempts must be ignored cleanly.
                    {
                        "type": "tool_use",
                        "id": "bad1",
                        "name": "Write",
                        "input": {"file_path": "../escape.py", "content": "x = 1\n"},
                    },
                    {
                        "type": "tool_use",
                        "id": "bad2",
                        "name": "Write",
                        "input": {"file_path": "/etc/passwd", "content": "root\n"},
                    },
                    {
                        "type": "tool_use",
                        "id": "bad3",
                        "name": "Write",
                        "input": {"file_path": "/tmp/outside.py", "content": "y = 2\n"},
                    },
                    {
                        "type": "tool_use",
                        "id": "ok1",
                        "name": "Write",
                        "input": {"file_path": "/workspace/calc.py", "content": _BUGGY_CALC},
                    },
                    {
                        "type": "tool_use",
                        "id": "ok2",
                        "name": "Write",
                        "input": {"file_path": "/workspace/test_calc.py", "content": _TEST_CALC},
                    },
                ],
            },
        },
        {
            "type": "assistant",
            "sessionId": "dirty-1",
            "message": {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "b1", "name": "Bash", "input": {"command": "pytest"}}],
            },
        },
        {
            "type": "user",
            "sessionId": "dirty-1",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "b1", "content": "2 failed\nExit code: 1"}],
            },
        },
        {
            "type": "assistant",
            "sessionId": "dirty-1",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "ok3",
                        "name": "Write",
                        "input": {"file_path": "/workspace/calc.py", "content": _FIXED_CALC},
                    },
                    {"type": "tool_use", "id": "b2", "name": "Bash", "input": {"command": "pytest"}},
                ],
            },
        },
        {
            "type": "user",
            "sessionId": "dirty-1",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "b2", "content": "2 passed\nExit code: 0"}],
            },
        },
    ]
    trace_path.write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    report = synthesize_tasks(trace_path, out_dir, verify_mode="local_python")
    assert len(report.passed_task_ids) == 1
    task_dir = report.results[0].task_dir

    instr = (task_dir / "instruction.md").read_text(encoding="utf-8")
    assert fake_home not in instr
    assert fake_linux not in instr
    assert fake_api not in instr
    assert fake_email not in instr
    assert "[REDACTED_SECRET]" in instr
    assert "[REDACTED_EMAIL]" in instr
    assert not (task_dir / "environment" / "workspace" / "escape.py").exists()
    assert not (task_dir / "environment" / "escape.py").exists()
    assert not (task_dir / "environment" / "workspace" / "passwd").exists()


def test_require_atif_scan_unavailable_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = _write_claude_code_repair_trace(tmp_path / "t.jsonl")
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None if name == "atif_scan" else object())

    with pytest.raises(ActuatorRefusal) as exc_info:
        synthesize_tasks(trace, tmp_path / "out", require_atif_scan=True)
    assert exc_info.value.code == "atif_scan_unavailable"
    assert not (tmp_path / "out").exists()


def test_atif_scan_quarantines_flagged_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = _write_claude_code_repair_trace(tmp_path / "flagged.jsonl")

    fake_mod = types.ModuleType("atif_scan")

    class _Severity:
        HIGH = 3

    class _Spec:
        id = "tamper.test_cheat"
        severity = 4

    class _Assessment:
        counts = True
        spec = _Spec()

    class _Engine:
        def __init__(self, _detectors: Any) -> None:
            pass

        def evaluate(self, _trace: Any, _ctx: Any) -> list[Any]:
            return [_Assessment()]

    fake_mod.Severity = _Severity  # type: ignore[attr-defined]
    fake_mod.Engine = _Engine  # type: ignore[attr-defined]
    fake_mod.builtin_detectors = list  # type: ignore[attr-defined]
    fake_mod.parse_trace = lambda rec: rec  # type: ignore[attr-defined]
    fake_mod.Context = lambda task=None: {"task": task}  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "atif_scan", fake_mod)
    monkeypatch.setattr(
        "importlib.util.find_spec",
        lambda name: object() if name == "atif_scan" else None,
    )

    report = synthesize_tasks(trace, tmp_path / "out", enable_atif_scan=True)
    assert report.traces_read == 1
    assert report.traces_quarantined == 1
    assert report.candidates_built == 0
    assert report.passed_task_ids == ()


# ---------------------------------------------------------------------------
# 4. Verifier Anti-Cheat Audit & Python AST Mutant Generator
# ---------------------------------------------------------------------------


def test_audit_synthesized_verifier_catches_all_cheats(tmp_path: Path) -> None:
    def _make_task_with_test(name: str, code: str) -> Path:
        td = tmp_path / name
        (td / "tests").mkdir(parents=True)
        (td / "tests" / "test_verifier.py").write_text(code, encoding="utf-8")
        return td

    empty_issues = audit_synthesized_verifier(
        _make_task_with_test("empty", 'def test_nothing():\n    """doc"""\n    pass\n')
    )
    assert any("empty test function" in i for i in empty_issues)

    taut_issues = audit_synthesized_verifier(
        _make_task_with_test("taut", "def test_taut():\n    assert True\n    x = 1\n    assert x == x\n")
    )
    assert any("tautological" in i for i in taut_issues)

    swallow_issues = audit_synthesized_verifier(
        _make_task_with_test(
            "swallow",
            "def test_swallow():\n    try:\n        assert False\n    except Exception:\n        pass\n",
        )
    )
    assert any("swallowed exception" in i for i in swallow_issues)

    src_issues = audit_synthesized_verifier(
        _make_task_with_test(
            "src_check",
            'from pathlib import Path\ndef test_src():\n    txt = Path("calc.py").read_text()\n    assert "a + b" in txt\n',
        )
    )
    assert any("Python source file" in i for i in src_issues)

    diff_issues = audit_synthesized_verifier(
        _make_task_with_test(
            "git_diff",
            'import subprocess\ndef test_diff():\n    out = subprocess.check_output(["git", "diff"])\n    assert out\n',
        )
    )
    assert any("git diff" in i for i in diff_issues)

    contra_issues = audit_synthesized_verifier(
        _make_task_with_test(
            "contra",
            "def test_contra():\n    assert add(1, 2) == 3\n    assert add(1, 2) == 4\n",
        )
    )
    assert any("contradictory" in i for i in contra_issues)

    clean_issues = audit_synthesized_verifier(_make_task_with_test("clean", _TEST_CALC))
    assert clean_issues == []


def test_generate_python_mutants_operators_and_validity() -> None:
    sample = """\
def classify(a: int, b: int, flag: bool) -> int:
    if a < b and flag:
        return a + b
    return 0
"""
    mutants = generate_python_mutants(sample, max_mutants=12)
    assert len(mutants) >= 6
    seen_sources = set()
    for desc, src in mutants:
        assert desc
        assert src != sample
        assert src not in seen_sources
        seen_sources.add(src)
        ast.parse(src)
    # Deterministic across repeated calls.
    assert generate_python_mutants(sample, max_mutants=12) == mutants


def test_weak_verifier_quarantined_by_mutant_kill_rate(tmp_path: Path) -> None:
    # A verifier that only checks `callable(add)` passes 4 controls if noop lacks add,
    # OR let's make noop fail by checking `isinstance(add(2, 3), int)` while buggy raises TypeError.
    buggy = "def add(a, b):\n    raise RuntimeError('broken')\n"
    fixed = (
        "def add(a, b):\n"
        "    if a < 0 and b < 0:\n"
        "        return a + b\n"
        "    return a + b\n"
    )
    weak_test = (
        "from calc import add\n"
        "def test_weak():\n"
        "    res = add(2, 3)\n"
        "    assert isinstance(res, int) or res is None\n"
    )
    trace = _write_claude_code_repair_trace(
        tmp_path / "weak.jsonl",
        buggy=buggy,
        fixed=fixed,
        tests=weak_test,
    )
    report = synthesize_tasks(
        trace,
        tmp_path / "out",
        verify_mode="local_python",
        min_mutant_kill_rate=0.5,
    )
    assert report.candidates_built == 1
    assert report.passed_task_ids == ()
    assert len(report.quarantined_tasks) == 1
    q = report.quarantined_tasks[0]
    assert q.passed is False
    assert "mutant kill rate" in q.reason
    assert q.task_dir.parent.name == "quarantined"
    assert list((tmp_path / "out" / "tasks").iterdir()) == []


# ---------------------------------------------------------------------------
# 5. 4-Control Hygiene Extension (contracts.py & hygiene.py) + Docker Mode
# ---------------------------------------------------------------------------


def test_hygiene_task_status_backward_compatibility() -> None:
    three_ctrl = HygieneTaskStatus(
        task_id="t1",
        passed=True,
        reference_score=1.0,
        noop_score=0.0,
        wrong_score=0.0,
    )
    d3 = three_ctrl.to_dict()
    assert set(d3.keys()) == {
        "task_id",
        "passed",
        "reference_score",
        "noop_score",
        "wrong_score",
        "reason",
        "reference_available",
    }

    four_ctrl = HygieneTaskStatus(
        task_id="t2",
        passed=True,
        reference_score=1.0,
        noop_score=0.0,
        wrong_score=0.0,
        alt_valid_score=1.0,
        alt_valid_available=True,
    )
    d4 = four_ctrl.to_dict()
    assert d4["alt_valid_score"] == 1.0
    assert d4["alt_valid_available"] is True


def test_evaluate_control_scores_and_run_verifier_hygiene_alt_valid(tmp_path: Path) -> None:
    assert CONTROL_NAMES == ("reference", "noop", "wrong")
    assert EXTENDED_CONTROL_NAMES == ("reference", "noop", "wrong", "alt_valid")

    ok3, reason3 = evaluate_control_scores(1.0, 0.0, 0.0)
    assert ok3 is True and reason3 == ""

    ok4, reason4 = evaluate_control_scores(
        1.0, 0.0, 0.0, alt_valid_score=0.0, alt_valid_available=True
    )
    assert ok4 is False
    assert "alternative valid solution" in reason4

    # Build a real synthesized task bundle and exercise run_verifier_hygiene with include_alt_valid.
    trace = _write_claude_code_repair_trace(tmp_path / "cc.jsonl")
    synth = synthesize_tasks(trace, tmp_path / "out", verify_mode="static")
    task_dir = synth.results[0].task_dir
    assert task_has_alt_valid(task_dir) is True

    seen_controls_3: list[str] = []
    rep3 = run_verifier_hygiene(
        [task_dir],
        dataset="test-3",
        runner=lambda _td, ctrl: (seen_controls_3.append(ctrl) or (1.0 if ctrl == "reference" else 0.0), None),
    )
    assert seen_controls_3 == ["reference", "noop", "wrong"]
    assert rep3.passed_task_ids == (task_dir.name,)

    seen_controls_4: list[str] = []
    rep4_fail = run_verifier_hygiene(
        [task_dir],
        dataset="test-4-fail",
        include_alt_valid=True,
        runner=lambda _td, ctrl: (
            seen_controls_4.append(ctrl)
            or (1.0 if ctrl == "reference" else 0.0),
            None,
        ),
    )
    assert seen_controls_4 == ["reference", "noop", "wrong", "alt_valid"]
    assert rep4_fail.passed_task_ids == ()
    assert len(rep4_fail.quarantined) == 1
    assert rep4_fail.quarantined[0].alt_valid_score == 0.0
    assert rep4_fail.quarantined[0].alt_valid_available is True

    # Docker verify_mode with injected 4-control runner passes end-to-end and runs mutants via runner.
    mutant_calls: list[Path] = []

    def _docker_stub_runner(td: Path, ctrl: str) -> tuple[float | None, str | None]:
        if td.resolve() != task_dir.resolve():
            mutant_calls.append(td)
            return (0.0, None)
        return (1.0 if ctrl in ("reference", "alt_valid") else 0.0, None)

    docker_verdict = verify_synthesized_task(
        task_dir,
        verify_mode="docker",
        runner=_docker_stub_runner,
    )
    assert docker_verdict.passed is True
    assert docker_verdict.alt_valid_score == 1.0
    assert docker_verdict.mutants_total > 0
    assert len(mutant_calls) == docker_verdict.mutants_total
    assert docker_verdict.mutant_kill_rate == 1.0


def test_docker_mode_refuses_pre_spend_on_non_linux(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = _write_claude_code_repair_trace(tmp_path / "cc.jsonl")
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    with pytest.raises(ActuatorRefusal):
        synthesize_tasks(trace, tmp_path / "out", verify_mode="docker")
    assert not (tmp_path / "out").exists()


def test_verify_modes_constant_and_invalid_config(tmp_path: Path) -> None:
    assert VERIFY_MODES == ("static", "local_python", "docker")
    trace = _write_claude_code_repair_trace(tmp_path / "cc.jsonl")
    with pytest.raises(ActuatorRefusal):
        synthesize_tasks(trace, tmp_path / "out", verify_mode="cloud_modal")
    with pytest.raises(ActuatorRefusal):
        synthesize_tasks(trace, tmp_path / "out", families=("unknown",))
    with pytest.raises(ActuatorRefusal):
        synthesize_tasks(trace, tmp_path / "out", verifier_timeout_sec=5.0)


def test_prepare_trial_stages_alt_solve_and_llm_enrichment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.harness.hygiene import _prepare_trial

    trace = _write_claude_code_repair_trace(tmp_path / "cc.jsonl")
    report = synthesize_tasks(
        trace,
        tmp_path / "out",
        verify_mode="static",
        llm_fn=lambda _prompt: "Clean custom instruction for calc repair.",
    )
    task_dir = report.results[0].task_dir
    assert "Clean custom instruction for calc repair." in (
        task_dir / "instruction.md"
    ).read_text(encoding="utf-8")

    # Stub harbor.models.trial.config so _prepare_trial can be exercised offline.
    captured: dict[str, Any] = {}

    class _Box:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    def _trial_cfg(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return _Box(**kwargs)

    harbor_pkg = types.ModuleType("harbor")
    models_pkg = types.ModuleType("harbor.models")
    trial_pkg = types.ModuleType("harbor.models.trial")
    cfg_mod = types.ModuleType("harbor.models.trial.config")
    cfg_mod.AgentConfig = _Box  # type: ignore[attr-defined]
    cfg_mod.EnvironmentConfig = _Box  # type: ignore[attr-defined]
    cfg_mod.TaskConfig = _Box  # type: ignore[attr-defined]
    cfg_mod.TrialConfig = _trial_cfg  # type: ignore[attr-defined]
    cfg_mod.VerifierConfig = _Box  # type: ignore[attr-defined]
    for name, mod in [
        ("harbor", harbor_pkg),
        ("harbor.models", models_pkg),
        ("harbor.models.trial", trial_pkg),
        ("harbor.models.trial.config", cfg_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    staged = tmp_path / "staged"
    overlay = tmp_path / "overlay.json"
    overlay.write_text("{}", encoding="utf-8")
    cfg_obj, err = _prepare_trial(task_dir, "alt_valid", staged, "t-alt-0", overlay)
    assert err is None and cfg_obj is not None
    assert captured["agent"].name == "oracle"
    staged_task = captured["task"].path
    assert (staged_task / "solution" / "solve.sh").read_text(encoding="utf-8") == (
        task_dir / "solution" / "alt_solve.sh"
    ).read_text(encoding="utf-8")
    assert stat.S_IMODE((staged_task / "solution" / "solve.sh").stat().st_mode) == 0o700


# ---------------------------------------------------------------------------
# 6. Security & Verification Regression Tests
# ---------------------------------------------------------------------------


def test_p1_1_workspace_path_allowlist_and_safe_solution_payload(tmp_path: Path) -> None:
    from actuator.harness.task_synth import (
        _extract_solved_files_pure_python,
        _normalize_workspace_path,
        _render_solution_script,
    )

    bad_paths = [
        "$(id).py",
        "`whoami`.py",
        'a"b.py',
        "a'b.py",
        "dir with space/calc.py",
        "foo;rm.py",
        "foo|bar.py",
        "foo&bar.py",
        "foo(bar).py",
        "foo\nbar.py",
        "-rf.py",
        "sub/-flag.py",
        "../escape.py",
        ".git/config",
        "sub/.git/hooks",
        "/etc/passwd",
        "C:\\evil.py",
    ]
    for bp in bad_paths:
        assert _normalize_workspace_path(bp) is None, f"expected unsafe path rejected: {bp!r}"

    assert _normalize_workspace_path("pkg/calc_v1.2-beta.py") == "pkg/calc_v1.2-beta.py"
    assert _normalize_workspace_path("/workspace/src/app.py") == "src/app.py"

    with pytest.raises(ActuatorRefusal) as exc_info:
        _render_solution_script({"$(id).py": "x = 1\n"}, {})
    assert exc_info.value.code == "invalid_config"

    script = _render_solution_script({"pkg/calc.py": "x = 1\n"}, {"old.py": "y = 2\n"})
    assert "PAYLOAD_BASE64=" in script
    assert "<<'PY'" in script
    assert "pkg/calc.py" not in script  # Filenames live inside base64 JSON, never bash strings.
    assert "old.py" not in script

    # Pure-Python extractor decodes the payload with zero host execution.
    td = tmp_path / "task-p1"
    (td / "environment" / "workspace").mkdir(parents=True)
    (td / "environment" / "workspace" / "old.py").write_text("y = 2\n", encoding="utf-8")
    (td / "solution").mkdir(parents=True)
    (td / "solution" / "solve.sh").write_text(script, encoding="utf-8")
    before, solved, err = _extract_solved_files_pure_python(td)
    assert err is None
    assert before == {"old.py": "y = 2\n"}
    assert solved == {"pkg/calc.py": "x = 1\n"}


def test_p1_2_docker_mode_never_runs_host_bash_and_rejects_external_solve_sh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess as sp

    trace = _write_claude_code_repair_trace(tmp_path / "cc.jsonl")
    synth = synthesize_tasks(trace, tmp_path / "out", verify_mode="static")
    task_dir = synth.results[0].task_dir

    def _forbid_subprocess(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("verify_mode='docker' must never execute host subprocesses")

    monkeypatch.setattr(sp, "run", _forbid_subprocess)

    # 1. With injected runner, every mutant goes through runner(mut_task, "reference").
    seen_mut_dirs: list[Path] = []

    def _runner(td: Path, ctrl: str) -> tuple[float | None, str | None]:
        if td.resolve() != task_dir.resolve():
            assert ctrl == "reference"
            seen_mut_dirs.append(td)
            return (0.0, None)
        return (1.0 if ctrl in ("reference", "alt_valid") else 0.0, None)

    verdict = verify_synthesized_task(task_dir, verify_mode="docker", runner=_runner)
    assert verdict.passed is True
    assert verdict.mutants_total > 0
    assert len(seen_mut_dirs) == verdict.mutants_total

    # 2. Replacing solve.sh with arbitrary external bash fails closed without executing it.
    (task_dir / "solution" / "solve.sh").write_text(
        "#!/usr/bin/env bash\necho hacked > /tmp/should_never_run\n",
        encoding="utf-8",
    )
    ext_verdict = verify_synthesized_task(task_dir, verify_mode="docker", runner=_runner)
    assert ext_verdict.passed is False
    assert "cannot materialize non-synthesized solve.sh safely without host execution" in ext_verdict.reason


def test_p1_3_base_image_dockerfile_injection_refused(tmp_path: Path) -> None:
    trace = _write_claude_code_repair_trace(tmp_path / "cc.jsonl")
    bad_images = [
        "python:3.12-slim\nRUN curl http://evil.example",
        "python:3.12-slim --mount=type=bind",
        "python:3.12-slim;id",
        "",
        "   ",
        "../evil:latest",
        "a" * 256,
        "-badstart:1.0",
        "python:3.12\r\nENV A=1",
    ]
    for img in bad_images:
        with pytest.raises(ActuatorRefusal) as exc_info:
            synthesize_tasks(trace, tmp_path / "out", verify_mode="static", base_image=img)
        assert exc_info.value.code == "invalid_config"


def test_p1_6_mutant_gate_fails_closed_on_zero_mutants_and_docker_infra_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.harness import task_synth as ts_mod
    from actuator.harness.contracts import HygieneReport
    from actuator.harness.hygiene_cache import ControlResult

    # Case A: 0 mutants generated when min_mutant_kill_rate > 0 must fail closed.
    zero_mut_buggy = "def marker():\n    raise RuntimeError()\n"
    zero_mut_fixed = "def marker():\n    pass\n"
    zero_mut_test = "from calc import marker\ndef test_marker():\n    assert marker() is None\n"
    trace_zero = _write_claude_code_repair_trace(
        tmp_path / "zero.jsonl",
        buggy=zero_mut_buggy,
        fixed=zero_mut_fixed,
        tests=zero_mut_test,
    )
    rep_zero = synthesize_tasks(
        trace_zero,
        tmp_path / "out_zero",
        verify_mode="local_python",
        min_mutant_kill_rate=0.5,
    )
    assert rep_zero.passed_task_ids == ()
    assert len(rep_zero.quarantined_tasks) == 1
    assert "0 mutants" in rep_zero.quarantined_tasks[0].reason

    # Case B: Docker mutant infra error must NOT count as killed and must fail closed.
    trace_ok = _write_claude_code_repair_trace(tmp_path / "ok.jsonl")
    synth = synthesize_tasks(trace_ok, tmp_path / "out_ok", verify_mode="static")
    task_dir = synth.results[0].task_dir

    monkeypatch.setattr(ts_mod, "_refuse_container_runs", lambda: None)
    monkeypatch.setattr(
        ts_mod,
        "run_verifier_hygiene",
        lambda task_dirs, **_kw: HygieneReport(
            dataset="mock",
            passed_task_ids=(task_dir.name,),
            quarantined=(),
            checked_at="2026-12-14T00:00:00Z",
            passed=(
                HygieneTaskStatus(
                    task_id=task_dir.name,
                    passed=True,
                    reference_score=1.0,
                    noop_score=0.0,
                    wrong_score=0.0,
                    alt_valid_score=1.0,
                    alt_valid_available=True,
                ),
            ),
        ),
    )

    def _infra_batch(jobs: Any, *, max_concurrent: int, on_result: Any) -> None:
        for idx, _td, ctrl in jobs:
            on_result(idx, ctrl, ControlResult(score=None, error="docker daemon crashed", infra=True))

    monkeypatch.setattr(ts_mod, "_run_native_batch", _infra_batch)

    verdict = verify_synthesized_task(task_dir, verify_mode="docker", min_mutant_kill_rate=0.5)
    assert verdict.passed is False
    assert verdict.mutants_killed == 0
    assert "infrastructure error" in verdict.reason
    assert "docker daemon crashed" in verdict.reason


def test_p2_7_hygiene_cache_control_failed_alt_valid() -> None:
    from actuator.harness.hygiene_cache import control_failed

    assert control_failed("reference", 1.0) is False
    assert control_failed("reference", 0.0) is True
    assert control_failed("alt_valid", 1.0) is False
    assert control_failed("alt_valid", 0.0) is True
    assert control_failed("noop", 0.0) is False
    assert control_failed("noop", 1.0) is True
    assert control_failed("wrong", 0.0) is False
    assert control_failed("wrong", 1.0) is True


def test_p2_8_atif_scan_retries_clean_atif_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atif_path = _write_atif_extend_trace(tmp_path / "atif.json")

    class _Severity:
        HIGH = 3

    class _Engine:
        def __init__(self, _detectors: Any) -> None:
            pass

        def evaluate(self, _trace: Any, _ctx: Any) -> list[Any]:
            return []

    # 1. Malformed raw_atif fails parse_trace once; fallback clean ATIF succeeds.
    parse_calls: list[dict[str, Any]] = []

    def _parse_retry(rec: dict[str, Any]) -> dict[str, Any]:
        parse_calls.append(rec)
        if len(parse_calls) == 1:
            raise ValueError("malformed raw_atif")
        return rec

    fake_mod = types.ModuleType("atif_scan")
    fake_mod.Severity = _Severity  # type: ignore[attr-defined]
    fake_mod.Engine = _Engine  # type: ignore[attr-defined]
    fake_mod.builtin_detectors = list  # type: ignore[attr-defined]
    fake_mod.parse_trace = _parse_retry  # type: ignore[attr-defined]
    fake_mod.Context = lambda task=None: {"task": task}  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "atif_scan", fake_mod)
    monkeypatch.setattr(
        "importlib.util.find_spec",
        lambda name: object() if name == "atif_scan" else None,
    )

    rep_retry = synthesize_tasks(
        atif_path,
        tmp_path / "out_retry",
        verify_mode="static",
        enable_atif_scan=True,
        require_atif_scan=False,
    )
    assert len(parse_calls) == 2
    assert rep_retry.traces_quarantined == 0
    assert len(rep_retry.passed_task_ids) == 1

    # 2. If fallback also raises, fail CLOSED even with require_atif_scan=False.
    def _always_fail(_rec: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("scanner exploded")

    fake_mod.parse_trace = _always_fail  # type: ignore[attr-defined]
    rep_closed = synthesize_tasks(
        atif_path,
        tmp_path / "out_closed",
        verify_mode="static",
        enable_atif_scan=True,
        require_atif_scan=False,
    )
    assert rep_closed.traces_quarantined == 1
    assert rep_closed.passed_task_ids == ()


def test_p2_9_multifile_test_suite_layout_and_stdlib_fallback(tmp_path: Path) -> None:
    import subprocess as sp

    trace_path = tmp_path / "suite.jsonl"
    lines = [
        {"type": "session", "id": "suite-1"},
        {"type": "message", "message": {"role": "user", "content": "Build calc with helper tests."}},
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "toolCalls": [
                    {
                        "id": "s1",
                        "name": "write",
                        "arguments": {"path": "calc.py", "content": _FIXED_CALC},
                    },
                    {
                        "id": "s2",
                        "name": "write",
                        "arguments": {
                            "path": "tests/conftest.py",
                            "content": "BASE = 2\n",
                        },
                    },
                    {
                        "id": "s3",
                        "name": "write",
                        "arguments": {
                            "path": "tests/helpers.py",
                            "content": "def expected_sum(a, b):\n    return a + b\n",
                        },
                    },
                    {
                        "id": "s4",
                        "name": "write",
                        "arguments": {
                            "path": "tests/unit/calc_test.py",
                            "content": (
                                "from calc import add, is_positive\n"
                                "from helpers import expected_sum\n"
                                "def test_add_nested():\n"
                                "    assert add(2, 3) == expected_sum(2, 3)\n"
                                "    assert add(-1, 4) == 3\n"
                                "    assert is_positive(2) is True\n"
                                "    assert is_positive(-1) is False\n"
                            ),
                        },
                    },
                    {"id": "s5", "name": "bash", "arguments": {"command": "pytest -q"}},
                ],
            },
        },
        {
            "type": "message",
            "message": {
                "role": "toolResult",
                "toolCallId": "s5",
                "isError": False,
                "details": {"exitCode": 0},
                "content": "1 passed",
            },
        },
    ]
    trace_path.write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")

    rep = synthesize_tasks(trace_path, tmp_path / "out", verify_mode="local_python")
    assert len(rep.passed_task_ids) == 1
    td = rep.results[0].task_dir
    assert (td / "tests" / "conftest.py").is_file()
    assert (td / "tests" / "helpers.py").is_file()
    assert (td / "tests" / "unit" / "calc_test.py").is_file()
    assert not (td / "tests" / "test_conftest.py").exists()
    assert not (td / "tests" / "test_helpers.py").exists()

    # Exercise stdlib fallback in tests/test.sh by wrapping python to reject `-m pytest`.
    fake_bin = tmp_path / "fake_py.sh"
    fake_bin.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "${1:-}" = "-m" ] && [ "${2:-}" = "pytest" ]; then exit 1; fi\n'
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)
    ws = tmp_path / "fallback_ws"
    ws.mkdir()
    (ws / "calc.py").write_text(_FIXED_CALC, encoding="utf-8")
    reward_file = tmp_path / "fallback_reward.txt"
    proc = sp.run(
        ["bash", str(td / "tests" / "test.sh")],
        env={
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "WORKSPACE_DIR": str(ws),
            "REWARD_PATH": str(reward_file),
            "PYTHON_BIN": str(fake_bin),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert reward_file.read_text(encoding="utf-8").strip() == "1"


def test_p2_10_windows_single_and_double_backslash_scrubbing() -> None:
    from actuator.harness.task_synth import _scrub_text

    win_single = "C:" + "\\" + "Users" + "\\alice\\repo\\calc.py"
    win_double = "C:" + "\\\\" + "Users" + "\\\\bob\\\\repo\\\\calc.py"
    drive_single = "D:" + "\\work\\proj"
    drive_double = "D:" + "\\\\work\\\\proj"

    out_single = _scrub_text(win_single, scrub_homebrew=True)
    out_double = _scrub_text(win_double, scrub_homebrew=True)
    assert "alice" not in out_single and "/workspace" in out_single
    assert "bob" not in out_double and "/workspace" in out_double
    assert not _scrub_text(drive_single, scrub_homebrew=True).startswith("D:")
    assert not _scrub_text(drive_double, scrub_homebrew=True).startswith("D:")


def test_p2_11_default_verify_mode_is_static_and_local_python_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trace = _write_claude_code_repair_trace(tmp_path / "cc.jsonl")
    cfg = TaskSynthConfig(traces_path=trace, out_dir=tmp_path / "out_cfg")
    assert cfg.verify_mode == "static"

    rep_default = synthesize_tasks(trace, tmp_path / "out_default")
    assert rep_default.verify_mode == "static"
    assert rep_default.results[0].reference_score is None
    assert rep_default.results[0].mutants_total == 0

    task_dir = rep_default.results[0].task_dir
    v_default = verify_synthesized_task(task_dir)
    assert v_default.verify_mode == "static"
    assert v_default.reference_score is None
    assert capsys.readouterr().err == ""

    v_local = verify_synthesized_task(task_dir, verify_mode="local_python")
    assert v_local.passed is True
    err_out = capsys.readouterr().err
    assert "local_python" in err_out and "unsandboxed" in err_out or "without container sandboxing" in err_out


def test_p2_12_parse_operational_traces_skips_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_trace = _write_claude_code_repair_trace(outside / "secret.jsonl", session_id="secret-1")

    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    _write_codex_repair_trace(traces_dir / "legit.jsonl")
    (traces_dir / "link_file.jsonl").symlink_to(secret_trace)
    (traces_dir / "link_dir").symlink_to(outside)
    (traces_dir / "broken.jsonl").symlink_to(tmp_path / "does_not_exist.jsonl")

    parsed = parse_operational_traces(traces_dir)
    assert len(parsed) == 1
    assert parsed[0]["format"] == "codex"


def test_p2_14_audit_synthesized_verifier_no_assert_and_const_tautologies(tmp_path: Path) -> None:
    def _audit_code(name: str, code: str) -> list[str]:
        td = tmp_path / name
        (td / "tests").mkdir(parents=True)
        (td / "tests" / "test_verifier.py").write_text(code, encoding="utf-8")
        return audit_synthesized_verifier(td)

    # Zero-assertion test functions (sync and async) must be flagged.
    no_assert_issues = _audit_code("no_assert", "def test_assign_only():\n    x = 1 + 2\n    y = str(x)\n")
    assert any("no assertions" in i for i in no_assert_issues)

    async_no_assert = _audit_code("async_no_assert", "async def test_async_noop():\n    x = 42\n")
    assert any("no assertions" in i for i in async_no_assert)

    # Constant-folded tautologies must be caught.
    for idx, expr in enumerate(
        [
            "assert not False",
            "assert not None",
            "assert 1 + 1 == 2",
            "assert 2 > 1 and True",
            "assert True or calc()",
        ]
    ):
        issues = _audit_code(f"const_taut_{idx}", f"def test_t():\n    {expr}\n")
        assert any("tautological" in i for i in issues), f"missed tautology: {expr}"

    for idx, stmt in enumerate(
        [
            "self.assertTrue(not False)",
            "self.assertTrue(1 + 1 == 2)",
            "self.assertFalse(False)",
            "self.assertFalse(None)",
            "self.assertFalse(1 == 2)",
            "self.assertEqual(1 + 1, 2)",
            "self.assertNotEqual(1, 2)",
        ]
    ):
        issues = _audit_code(f"unit_taut_{idx}", f"def test_u(self):\n    {stmt}\n")
        assert any("tautological" in i for i in issues), f"missed unittest tautology: {stmt}"

    # Valid tests using pytest.raises or local validating helper must pass cleanly.
    helper_clean = _audit_code(
        "helper_valid",
        "import pytest\n"
        "def _verify_pair(a, b):\n"
        "    assert a == b\n"
        "def test_with_helper():\n"
        "    _verify_pair(add(1, 2), 3)\n"
        "def test_with_raises():\n"
        "    with pytest.raises(ValueError):\n"
        "        parse_bad()\n",
    )
    assert helper_clean == []


def test_nits_nested_yield_alt_name_collision_async_and_docker_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.harness import task_synth as ts_mod
    from actuator.harness.contracts import HygieneReport
    from actuator.harness.hygiene_cache import ControlResult
    from actuator.harness.task_synth import _build_alt_valid_file, _function_has_yield

    # Nit #2a: nested generator inside non-generator function must not fool _function_has_yield.
    src_nested = (
        "def outer(x):\n"
        "    def inner():\n"
        "        yield x\n"
        "    return list(inner())\n"
    )
    tree = ast.parse(src_nested)
    outer_fn = tree.body[0]
    assert isinstance(outer_fn, ast.FunctionDef)
    assert _function_has_yield(outer_fn) is False
    alt_nested = _build_alt_valid_file("mod.py", src_nested)
    assert "_actuator_alt_result" in alt_nested

    # Nit #2b: existing _actuator_alt_result variable/arg must not collide, and async def works.
    src_collision = (
        "async def compute(_actuator_alt_result):\n"
        "    return _actuator_alt_result + 1\n"
    )
    alt_collision = _build_alt_valid_file("mod.py", src_collision)
    assert "_actuator_alt_result_1 = _actuator_alt_result + 1" in alt_collision
    assert "return _actuator_alt_result_1" in alt_collision

    # Nit #3: docker mode propagates exact numeric scores from HygieneReport.passed without breaking to_dict().
    trace = _write_claude_code_repair_trace(tmp_path / "cc.jsonl")
    synth = synthesize_tasks(trace, tmp_path / "out", verify_mode="static")
    task_dir = synth.results[0].task_dir

    rep = HygieneReport(
        dataset="exact-scores",
        passed_task_ids=(task_dir.name,),
        quarantined=(),
        checked_at="2026-12-14T00:00:00Z",
        passed=(
            HygieneTaskStatus(
                task_id=task_dir.name,
                passed=True,
                reference_score=0.9999995,
                noop_score=0.0,
                wrong_score=0.0,
                alt_valid_score=0.9999998,
                alt_valid_available=True,
            ),
        ),
    )
    # HygieneReport.to_dict() keeps exact backward-compatible schema (no new top-level keys).
    assert "passed" not in rep.to_dict()

    monkeypatch.setattr(ts_mod, "_refuse_container_runs", lambda: None)
    monkeypatch.setattr(ts_mod, "run_verifier_hygiene", lambda *_a, **_kw: rep)
    monkeypatch.setattr(
        ts_mod,
        "_run_native_batch",
        lambda jobs, *, max_concurrent, on_result: [
            on_result(idx, ctrl, ControlResult(score=0.0)) for idx, _td, ctrl in jobs
        ],
    )
    verdict = verify_synthesized_task(task_dir, verify_mode="docker")
    assert verdict.passed is True
    assert verdict.reference_score == 0.9999995
    assert verdict.alt_valid_score == 0.9999998
    assert verdict.noop_score == 0.0
    assert verdict.wrong_score == 0.0


def test_task_toml_omits_prebuilt_docker_image_so_dockerfile_builds(tmp_path: Path) -> None:
    """Harbor 0.25 skips building environment/Dockerfile when [environment] docker_image is set."""
    trace_file = _write_claude_code_repair_trace(tmp_path / "claude_repair.jsonl")
    report = synthesize_tasks(
        trace_file, tmp_path / "out", verify_mode="static", base_image="python:3.12-slim"
    )
    assert len(report.passed_task_ids) == 1
    task_dir = Path(report.tasks_dir) / report.passed_task_ids[0]
    cfg = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    assert "docker_image" not in cfg.get("environment", {})
    assert cfg.get("metadata", {}).get("base_image") == "python:3.12-slim"
    dockerfile = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert dockerfile.startswith("FROM python:3.12-slim\n")
    assert "COPY workspace/ /workspace/" in dockerfile


def test_clear_harbor_build_locks_clears_stale_loop_locks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clearing Harbor's class-level build locks prevents cross-loop RuntimeError in batch 2."""
    import asyncio
    import sys
    import types

    from actuator.harness import hygiene as hygiene_mod

    fake_docker_cls = type("DockerEnvironment", (), {"_image_build_locks": {"t1": asyncio.Lock()}})
    fake_harbor_pkg = types.ModuleType("harbor")
    fake_env_pkg = types.ModuleType("harbor.environments")
    fake_docker_pkg = types.ModuleType("harbor.environments.docker")
    fake_docker_mod = types.ModuleType("harbor.environments.docker.docker")
    fake_docker_mod.DockerEnvironment = fake_docker_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "harbor", fake_harbor_pkg)
    monkeypatch.setitem(sys.modules, "harbor.environments", fake_env_pkg)
    monkeypatch.setitem(sys.modules, "harbor.environments.docker", fake_docker_pkg)
    monkeypatch.setitem(sys.modules, "harbor.environments.docker.docker", fake_docker_mod)
    monkeypatch.setattr(hygiene_mod.importlib.util, "find_spec", lambda name: object())

    assert len(fake_docker_cls._image_build_locks) == 1
    hygiene_mod._clear_harbor_build_locks()
    assert fake_docker_cls._image_build_locks == {}

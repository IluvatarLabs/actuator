"""Focused invariant tests for local multi-agent swarm rollouts, own-turn masking,
collaboration/silence/anchoring evaluation, and CLI dispatch."""

from __future__ import annotations

import argparse
import http.server
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from actuator.audit.evidence import digest_file
from actuator.audit.receipt import read_receipt, verify_receipt
from actuator.data.rows import DataRefusal
from actuator.data.traces import convert_swarm_traces, import_swarm_traces
from actuator.errors import ActuatorRefusal
from actuator.eval import cli as eval_cli
from actuator.eval.swarm_eval import (
    compare_swarm_runs,
    evaluate_swarm_rollouts,
    load_swarm_rollouts,
    run_swarm_eval,
)
from actuator.harness.swarm_board import (
    CallableSwarmBackend,
    OpenAICompatSwarmBackend,
    SwarmRolloutConfig,
    extract_mentions,
    load_swarm_tasks,
    parse_swarm_action,
    run_swarm_rollouts,
)


def test_zero_top_level_torch_import() -> None:
    """Importing swarm_board, swarm_eval, and traces must never import torch."""
    code = (
        "import sys, actuator.harness.swarm_board, actuator.eval.swarm_eval, "
        "actuator.data.traces; assert 'torch' not in sys.modules; print('ZERO_TORCH_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in proc.stdout


def test_parse_swarm_action_tags_json_and_think_isolation() -> None:
    """Action parser ignores tags inside <think>, parses post/wait/final and @mentions."""
    think_wrapped = (
        "<think>Maybe I should <post>leak thought</post> or <final>999</final></think>\n"
        "<post>Hey @Agent B, 7*3 + 5*2 = 31 so change is 19.</post>\n"
        "<final>\\boxed{19}</final>"
    )
    parsed = parse_swarm_action(think_wrapped)
    assert parsed.posts == ("Hey @Agent B, 7*3 + 5*2 = 31 so change is 19.",)
    assert parsed.final_answer == "\\boxed{19}"
    assert parsed.explicit_final is True
    assert parsed.waited is False
    assert extract_mentions(parsed.posts[0], ["Agent A", "Agent B", "Agent C"]) == ["Agent B"]

    waited = parse_swarm_action("<wait/>")
    assert waited.waited is True
    assert waited.posts == ()
    assert waited.final_answer is None

    json_post = parse_swarm_action('{"action": "post", "message": "Checked x=11", "final": "11"}')
    assert json_post.posts == ("Checked x=11",)
    assert json_post.final_answer == "11"
    assert json_post.explicit_final is True


def test_swarm_rollouts_math_and_fallback_final(tmp_path: Path) -> None:
    """Shared board rollout runs multiple turns, enforces role alternation, and handles fallback final."""

    def scripted_peer(messages: list[dict[str, str]], **_: Any) -> str:
        sys_text = messages[0]["content"]
        turns_so_far = sum(1 for m in messages if m["role"] == "assistant")
        if "You are Agent A." in sys_text:
            if turns_so_far == 0:
                return "<post>I computed 7*3 + 5*2 = 31, so 50 - 31 = 19.</post>"
            return "<post>@Agent B confirmed, submitting 19.</post><final>\\boxed{19}</final>"
        if "You are Agent B." in sys_text:
            if turns_so_far == 0:
                return "<post>@Agent A I checked 50 - 31 = 19 too.</post><final>\\boxed{19}</final>"
            return "<wait/>"
        if "You are Agent C." in sys_text:
            # Never emits explicit <final> -> fallback on last turn must still score.
            return "After double-checking, the change is \\boxed{19}."
        return "<wait/>"

    cfg = SwarmRolloutConfig(k_agents=4, max_rounds=2, temperature=0.0, seed=7)
    summary = run_swarm_rollouts(
        "env:math-verify",
        tmp_path / "rollouts_out",
        backend=CallableSwarmBackend(scripted_peer),
        config=cfg,
        max_tasks=1,
    )

    rollouts_path = Path(summary["rollouts_path"])
    assert rollouts_path.is_file()
    assert summary["rollouts_sha256"] == digest_file(rollouts_path)

    rows = load_swarm_rollouts(rollouts_path)
    assert len(rows) == 1
    rec = rows[0]
    assert rec["mode"] == "team"
    assert rec["k_agents"] == 4
    assert len(rec["board"]) == 3
    assert rec["team_any_pass"] is True
    assert rec["team_majority_pass"] is True
    assert rec["team_accuracy"] == pytest.approx(0.75)
    assert rec["silent_agents"] == 2  # Agent C never posted, Agent D only waited

    by_id = {a["agent_id"]: a for a in rec["agents"]}
    assert by_id["Agent A"]["explicit_final"] is True
    assert by_id["Agent A"]["passed"] is True
    assert by_id["Agent C"]["explicit_final"] is False
    assert by_id["Agent C"]["passed"] is True
    assert by_id["Agent D"]["silent"] is True
    assert by_id["Agent D"]["passed"] is False

    # Every agent's history strictly alternates user/assistant after system.
    for agent in rec["agents"]:
        roles = [m["role"] for m in agent["messages"]]
        assert roles[0] == "system"
        for idx, role in enumerate(roles[1:]):
            expected = "user" if idx % 2 == 0 else "assistant"
            assert role == expected, f"{agent['agent_id']} broke alternation: {roles}"


def test_load_swarm_tasks_jsonl_unicode_separators_and_python_exec(tmp_path: Path) -> None:
    """JSONL loader preserves U+2028 inside JSON strings and scores env:python-exec tasks."""
    tasks_file = tmp_path / "py_tasks.jsonl"
    row = {
        "task_id": "py_add_unicode",
        "prompt": "Write add(a, b)\u2028that returns a + b.",
        "tests": ["assert add(2, 3) == 5", "assert add(-1, 4) == 3"],
        "env_name": "env:python-exec",
    }
    tasks_file.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    tasks, _env = load_swarm_tasks(tasks_file)
    assert len(tasks) == 1
    assert "\u2028" in tasks[0]["prompt"]

    def solver(messages: list[dict[str, str]], **_: Any) -> str:
        if "You are Agent A." in messages[0]["content"]:
            return "<post>def add(a, b): return a + b</post><final>```python\ndef add(a, b):\n    return a + b\n```</final>"
        return "<post>@Agent A verified add(2,3)==5</post><final>```python\ndef add(a, b):\n    return a + b\n```</final>"

    summary = run_swarm_rollouts(
        tasks_file,
        tmp_path / "py_out",
        backend=CallableSwarmBackend(solver),
        config=SwarmRolloutConfig(k_agents=2, max_rounds=1, env_name="env:python-exec"),
    )
    assert summary["metrics"]["team_accuracy"] == pytest.approx(1.0)


def test_convert_and_import_swarm_traces_strict_own_turn_masking(tmp_path: Path) -> None:
    """Swarm trace import enforces strict own-turn loss masking, collaboration filtering, PII scrub, and task_id grouping."""
    # Transcript 1: collaborative & winning, with an injected foreign-speaker assistant turn + secret + silent peer.
    winning_collab = {
        "task_id": "math_01",
        "env_name": "env:math-verify",
        "board": [
            {"round": 1, "agent_id": "Agent A", "text": "Total cost is 31."},
            {"round": 1, "agent_id": "Agent B", "text": "Confirmed, 50 - 31 = 19."},
        ],
        "agents": [
            {
                "agent_id": "Agent A",
                "passed": True,
                "score": 1.0,
                "posted_count": 1,
                "silent": False,
                "messages": [
                    {"role": "system", "content": "You are Agent A."},
                    {"role": "user", "content": "Problem text with email alice@example.com"},
                    {"role": "assistant", "content": "<post>Total cost is 31.</post>"},
                    # Adversarial malformed teammate message tagged as assistant -> must NOT stay assistant!
                    {
                        "role": "assistant",
                        "agent_id": "Agent B",
                        "content": "Confirmed, 50 - 31 = 19.",
                    },
                    {
                        "role": "user",
                        "content": "[Shared Board Updates — Turn 2 of 2]\nAgent B: Confirmed, 50 - 31 = 19.",
                    },
                    {"role": "assistant", "content": "<final>\\boxed{19}</final>"},
                ],
            },
            {
                "agent_id": "Agent B",
                "passed": True,
                "score": 1.0,
                "posted_count": 1,
                "silent": False,
                "messages": [
                    {"role": "system", "content": "You are Agent B."},
                    {"role": "user", "content": "Problem text"},
                    {"role": "assistant", "content": "<post>Confirmed, 50 - 31 = 19.</post><final>\\boxed{19}</final>"},
                ],
            },
            {
                # Passing but silent agent must be excluded so model never learns silent behavior.
                "agent_id": "Agent C",
                "passed": True,
                "score": 1.0,
                "posted_count": 0,
                "silent": True,
                "messages": [
                    {"role": "user", "content": "Problem text"},
                    {"role": "assistant", "content": "<wait/><final>\\boxed{19}</final>"},
                ],
            },
        ],
    }
    # Transcript 2: passing but non-collaborative (only 1 active agent / 1 post) -> dropped_silent.
    non_collab = {
        "task_id": "math_02",
        "env_name": "env:math-verify",
        "board": [{"round": 1, "agent_id": "Agent A", "text": "Only me."}],
        "agents": [
            {
                "agent_id": "Agent A",
                "passed": True,
                "score": 1.0,
                "posted_count": 1,
                "silent": False,
                "messages": [
                    {"role": "user", "content": "Q2"},
                    {"role": "assistant", "content": "<post>Only me.</post><final>5</final>"},
                ],
            }
        ],
    }
    # Transcript 3: failed -> dropped_failed.
    failed = {
        "task_id": "math_03",
        "env_name": "env:math-verify",
        "board": [
            {"round": 1, "agent_id": "Agent A", "text": "Guess 1"},
            {"round": 1, "agent_id": "Agent B", "text": "Guess 2"},
        ],
        "agents": [
            {
                "agent_id": "Agent A",
                "passed": False,
                "score": 0.0,
                "posted_count": 1,
                "silent": False,
                "messages": [
                    {"role": "user", "content": "Q3"},
                    {"role": "assistant", "content": "<final>0</final>"},
                ],
            }
        ],
    }

    rollouts_path = tmp_path / "rollouts.jsonl"
    rollouts_path.write_text(
        "".join(json.dumps(r) + "\n" for r in (winning_collab, non_collab, failed)),
        encoding="utf-8",
    )
    out_jsonl = tmp_path / "swarm_sft.jsonl"
    summary = import_swarm_traces(rollouts_path, out_jsonl)

    assert summary["total_transcripts"] == 3
    assert summary["kept"] == 2  # Agent A and Agent B only; Agent C was silent
    assert summary["dropped_failed"] == 1
    assert summary["dropped_silent"] == 1
    assert summary["pii_counts"]["email"] >= 1
    assert summary["sha256"] == digest_file(out_jsonl)

    emitted = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(emitted) == 2
    assert {r["task_id"] for r in emitted} == {"math_01"}

    row_a = next(r for r in emitted if r["provenance"]["agent_id"] == "Agent A")
    # Secret/PII redacted
    assert "alice@example.com" not in json.dumps(row_a)
    # Zero teammate messages appear in role=="assistant"
    assistant_contents = [m["content"] for m in row_a["messages"] if m["role"] == "assistant"]
    assert all("Confirmed, 50 - 31 = 19." not in c for c in assistant_contents)
    assert all(not c.startswith("[Shared Board Updates") for c in assistant_contents)
    assert len(assistant_contents) >= 1

    # drop_leaked=True drops the row containing PII
    rows_no_leak, leak_summary = convert_swarm_traces([winning_collab], drop_leaked=True)
    assert leak_summary["dropped_leaked"] == 1
    assert len(rows_no_leak) == 1


def test_import_swarm_traces_refuses_when_zero_kept(tmp_path: Path) -> None:
    empty_fail = tmp_path / "rollouts.jsonl"
    empty_fail.write_text(
        json.dumps({"task_id": "t_fail", "board": [], "agents": [{"agent_id": "Agent A", "passed": False, "score": 0.0, "posted_count": 0, "messages": []}]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(DataRefusal):
        import_swarm_traces(empty_fail, tmp_path / "out.jsonl")


def test_anchoring_detector_distinguishes_blind_echo_from_critique() -> None:
    """Anchoring counts peers echoing first poster's wrong answer without critique markers."""
    rollout = {
        "task_id": "anchor_case",
        "env_name": "env:math-verify",
        "k_agents": 4,
        "board": [
            {"round": 1, "agent_id": "Agent A", "text": "I get \\boxed{42}.", "mentions": [], "extracted_answer": "42"},
            {"round": 2, "agent_id": "Agent B", "text": "@Agent A looks right, 42.", "mentions": ["Agent A"], "extracted_answer": "42"},
            {"round": 2, "agent_id": "Agent C", "text": "@Agent A wait, let me double-check that step.", "mentions": ["Agent A"], "extracted_answer": "42"},
            {"round": 2, "agent_id": "Agent D", "text": "@Agent A I disagree, the sum is \\boxed{19}.", "mentions": ["Agent A"], "extracted_answer": "19"},
        ],
        "agents": [
            {"agent_id": "Agent A", "passed": False, "score": 0.0, "posted_count": 1, "final_answer": "\\boxed{42}", "completion_tokens": 50, "messages": [{"role": "assistant", "content": "<post>I get \\boxed{42}.</post><final>\\boxed{42}</final>"}]},
            {"agent_id": "Agent B", "passed": False, "score": 0.0, "posted_count": 1, "final_answer": "\\boxed{42}", "completion_tokens": 40, "messages": [{"role": "assistant", "content": "<post>@Agent A looks right, 42.</post><final>\\boxed{42}</final>"}]},
            {"agent_id": "Agent C", "passed": False, "score": 0.0, "posted_count": 1, "final_answer": "\\boxed{42}", "completion_tokens": 60, "messages": [{"role": "assistant", "content": "<post>@Agent A wait, let me double-check that step.</post><final>\\boxed{42}</final>"}]},
            {"agent_id": "Agent D", "passed": True, "score": 1.0, "posted_count": 1, "final_answer": "\\boxed{19}", "completion_tokens": 55, "messages": [{"role": "assistant", "content": "<post>@Agent A I disagree, the sum is \\boxed{19}.</post><final>\\boxed{19}</final>"}]},
        ],
    }
    metrics = evaluate_swarm_rollouts([rollout])
    assert metrics["anchoring_opportunities"] == 3  # B, C, D after wrong first poster A
    assert metrics["anchored_agents"] == 1  # Only Agent B echoed blindly without critique
    assert metrics["anchoring_rate"] == pytest.approx(1.0 / 3.0)
    assert metrics["peer_response_rate"] == pytest.approx(1.0)  # All 3 non-first posts mention Agent A


def _make_synthetic_rollouts(
    n_tasks: int, *, pass_counts: list[int], silent_counts: list[int], solo_passes: list[bool]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    team_rows: list[dict[str, Any]] = []
    solo_rows: list[dict[str, Any]] = []
    for idx in range(n_tasks):
        tid = f"task_{idx:03d}"
        p_cnt = pass_counts[idx]
        s_cnt = silent_counts[idx]
        agents = []
        board = []
        for a_idx in range(4):
            aid = f"Agent {chr(ord('A') + a_idx)}"
            passed = a_idx < p_cnt
            silent = a_idx < s_cnt
            posted = 0 if silent else 1
            if posted:
                board.append({"round": 1, "agent_id": aid, "text": f"Check by {aid}", "mentions": []})
            agents.append(
                {
                    "agent_id": aid,
                    "passed": passed,
                    "score": 1.0 if passed else 0.0,
                    "posted_count": posted,
                    "silent": silent,
                    "final_answer": "\\boxed{1}" if passed else "\\boxed{0}",
                    "completion_tokens": 80,
                    "messages": [{"role": "assistant", "content": "done"}],
                }
            )
        team_rows.append(
            {
                "task_id": tid,
                "env_name": "env:math-verify",
                "k_agents": 4,
                "board": board,
                "agents": agents,
                "team_accuracy": p_cnt / 4.0,
                "team_any_pass": p_cnt > 0,
                "team_majority_pass": p_cnt > 2,
                "silent_agents": s_cnt,
                "critical_path_tokens": 80,
            }
        )
        solo_rows.append(
            {
                "task_id": tid,
                "env_name": "env:math-verify",
                "k_agents": 1,
                "board": [],
                "agents": [
                    {
                        "agent_id": "Agent A",
                        "passed": solo_passes[idx],
                        "score": 1.0 if solo_passes[idx] else 0.0,
                        "posted_count": 0,
                        "silent": True,
                        "completion_tokens": 200,
                    }
                ],
                "team_any_pass": solo_passes[idx],
                "critical_path_tokens": 200,
            }
        )
    return team_rows, solo_rows


def test_compare_swarm_runs_blocks_improved_on_silence_collapse() -> None:
    """Solo-SFT silence collapse MUST block 'improved' even when accuracy increases."""
    base_team, base_solo = _make_synthetic_rollouts(
        10,
        pass_counts=[2] * 10,
        silent_counts=[0] * 10,
        solo_passes=[False] * 5 + [True] * 5,
    )
    # Trained accuracy jumps from 50% -> 75%, BUT silent agents collapse from 0% -> 75%!
    collapsed_team, collapsed_solo = _make_synthetic_rollouts(
        10,
        pass_counts=[3] * 10,
        silent_counts=[3] * 10,
        solo_passes=[False] * 3 + [True] * 7,
    )
    base_m = evaluate_swarm_rollouts(base_team, solo_rollouts=base_solo)
    collapsed_m = evaluate_swarm_rollouts(collapsed_team, solo_rollouts=collapsed_solo)

    comp = compare_swarm_runs(base_m, collapsed_m)
    assert comp["silence_regressed"] is True
    assert comp["verdict"] == "regressed"
    assert comp["verdict"] != "improved"

    # Healthy Swarm-SFT: accuracy rises 50% -> 100% and silence stays 0%.
    healthy_team, healthy_solo = _make_synthetic_rollouts(
        10,
        pass_counts=[4] * 10,
        silent_counts=[0] * 10,
        solo_passes=[False] * 4 + [True] * 6,
    )
    healthy_m = evaluate_swarm_rollouts(healthy_team, solo_rollouts=healthy_solo)
    healthy_comp = compare_swarm_runs(base_m, healthy_m)
    assert healthy_comp["silence_regressed"] is False
    assert healthy_comp["verdict"] == "improved"
    assert healthy_comp["team_accuracy_delta"] == pytest.approx(0.5)
    assert healthy_comp["teaming_gain_delta"] is not None
    assert healthy_m["critical_path_token_ratio"] == pytest.approx(80.0 / 200.0)


def test_run_swarm_eval_writes_verdict_and_verifiable_receipt(tmp_path: Path) -> None:
    """run_swarm_eval writes swarm_verdict.json + digest and a verified receipt.json."""
    out_dir = tmp_path / "swarm_eval_run"
    answers = ["19", "\\frac{5}{4}", "11", "300", "129.6", "820"]

    def make_backend(correct_all: bool) -> CallableSwarmBackend:
        def fn(messages: list[dict[str, str]], **_: Any) -> str:
            prompt = messages[1]["content"]
            gold = "0"
            if "croissants" in prompt:
                gold = answers[0]
            elif "\\frac{3}{4}" in prompt:
                gold = answers[1]
            elif "5x - 14" in prompt:
                gold = answers[2]
            elif "210 miles" in prompt:
                gold = answers[3]
            elif "$160" in prompt:
                gold = answers[4]
            elif "1 to 40" in prompt:
                gold = answers[5]
            ans = gold if correct_all else "99999"
            return f"<post>Checked result: \\boxed{{{ans}}}</post><final>\\boxed{{{ans}}}</final>"

        return CallableSwarmBackend(fn)

    doc = run_swarm_eval(
        "trained-local",
        "env:math-verify",
        out_dir,
        against="base-local",
        k_agents=2,
        max_rounds=1,
        max_tasks=6,
        include_solo=True,
        backend=make_backend(True),
        base_backend=make_backend(False),
    )

    assert doc["verdict"] == "improved"
    assert doc["silence_regressed"] is False
    assert Path(doc["verdict_path"]).is_file()
    assert Path(doc["verdict_path"] + ".sha256").is_file()
    assert Path(doc["receipt_path"]).is_file()

    receipt = read_receipt(out_dir)
    assert receipt["ship_gate"]["certified"] is True
    _lines, problems = verify_receipt(out_dir, receipt)
    assert problems == []


def test_openai_compat_backend_ssrf_and_live_cli_dispatch(tmp_path: Path) -> None:
    """OpenAICompatSwarmBackend blocks cloud metadata SSRF and drives --eval swarm live on loopback."""
    with pytest.raises(DataRefusal):
        OpenAICompatSwarmBackend("http://169.254.169.254/latest/meta-data", model="test")

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _raw = self.rfile.read(length)
            body = {
                "choices": [
                    {
                        "message": {
                            "content": "<post>50 - 31 = 19</post><final>\\boxed{19}</final>"
                        }
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 18},
            }
            payload = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        parser = argparse.ArgumentParser()
        eval_cli.add_arguments(parser)
        out_dir = tmp_path / "cli_swarm"
        args = parser.parse_args(
            [
                "local-test-model",
                "--eval",
                "swarm",
                "--data",
                "env:math-verify",
                "--out",
                str(out_dir),
                "--swarm-agents",
                "2",
                "--swarm-rounds",
                "1",
                "--swarm-no-solo",
                "--swarm-max-tasks",
                "1",
                "--swarm-llm-url",
                f"http://127.0.0.1:{port}/v1",
                "--json",
            ]
        )
        rc = eval_cli._run_eval(args)
        assert rc == 0
        verdict = json.loads((out_dir / "swarm_verdict.json").read_text(encoding="utf-8"))
        assert verdict["trained"]["team_accuracy"] == pytest.approx(1.0)
        cli_receipt = read_receipt(out_dir)
        _lines, cli_problems = verify_receipt(out_dir, cli_receipt)
        assert cli_problems == []

        # Guard: swarm flags without --eval swarm are refused.
        bad_args = parser.parse_args(
            ["local-test-model", "--eval", "heldout", "--swarm-agents", "4"]
        )
        with pytest.raises(ActuatorRefusal):
            eval_cli._run_eval(bad_args)

        # Guard: mixing --eval swarm with --eval quantized is refused.
        mix_args = parser.parse_args(
            ["local-test-model", "--eval", "swarm,quantized", "--out", str(tmp_path / "mix")]
        )
        with pytest.raises(ActuatorRefusal):
            eval_cli._run_eval(mix_args)

        # Guard: swarm flags with --harness are refused before dispatching --harness.
        harness_swarm_args = parser.parse_args(
            [
                "local-test-model",
                "--harness",
                "codex",
                "--eval",
                "harbor:demo/repo",
                "--swarm-agents",
                "4",
            ]
        )
        with pytest.raises(ActuatorRefusal, match="--swarm-agents"):
            eval_cli._run_eval(harness_swarm_args)
    finally:
        server.shutdown()
        server.server_close()


def test_disjoint_split_and_static_leakage_refusal(tmp_path: Path) -> None:
    """split_swarm_tasks_disjoint, load_swarm_tasks(split=...), and compat preflight prevent leakage."""
    from actuator.harness.swarm_board import split_swarm_tasks_disjoint
    from actuator.recipes._harness_compat import check_compatibility
    from actuator.recipes.schema import load_recipe_or_pipeline
    from actuator.recipes.stages import PipelineRecipe, StepSpec

    tasks_all, _ = load_swarm_tasks("env:math-verify")
    tr_s, ev_s = split_swarm_tasks_disjoint(tasks_all, eval_fraction=0.3, seed=42)
    tr_ids = {t["task_id"] for t in tr_s}
    ev_ids = {t["task_id"] for t in ev_s}
    assert tr_ids and ev_ids
    assert tr_ids.isdisjoint(ev_ids)

    loaded_tr, _ = load_swarm_tasks("env:math-verify", split="train", eval_fraction=0.3, seed=42)
    loaded_ev, _ = load_swarm_tasks("env:math-verify", split="eval", eval_fraction=0.3, seed=42)
    assert {t["task_id"] for t in loaded_tr} == tr_ids
    assert {t["task_id"] for t in loaded_ev} == ev_ids

    with pytest.raises(ActuatorRefusal, match="Invalid swarm task split"):
        load_swarm_tasks("env:math-verify", split="test")

    # Static compat refuses overlapping rollout + eval_swarm on same source without disjoint splits.
    leaky = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="rollout", kind="swarm_rollout", config={"tasks": "env:math-verify", "max_tasks": 5}),
            StepSpec(id="ev", kind="eval_swarm", config={"tasks": "env:math-verify", "max_tasks": 5}),
        ),
    )
    rep_leaky = check_compatibility(leaky)
    assert not rep_leaky.ok
    assert any(f.code == "swarm_eval_train_leakage" for f in rep_leaky.incompatible)

    # Shipped catalog recipe passes compat cleanly with disjoint split: train / split: eval.
    repo_root = Path(__file__).resolve().parents[2]
    catalog_recipe = load_recipe_or_pipeline(
        repo_root / "recipes/catalog/harness/local-swarm-self-distill.yaml"
    )
    rep_ok = check_compatibility(catalog_recipe)
    assert rep_ok.ok, f"Catalog swarm recipe failed compat: {rep_ok.incompatible}"


def test_adapter_plus_llm_url_refusal_and_no_base_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """build_swarm_backend refuses llm_url+adapter_path; run_swarm_eval never falls back base to llm_url."""
    from actuator.eval import swarm_eval as swarm_eval_mod
    from actuator.harness.swarm_board import build_swarm_backend

    with pytest.raises(ActuatorRefusal, match="llm_url and adapter_path"):
        build_swarm_backend(
            "Qwen/Qwen3-4B",
            adapter_path=str(tmp_path / "lora"),
            llm_url="http://127.0.0.1:8000/v1",
        )

    calls: list[dict[str, Any]] = []

    def fake_build(model: Any, **kwargs: Any) -> CallableSwarmBackend:
        calls.append({"model": str(model), **kwargs})
        return CallableSwarmBackend(
            lambda msgs, **_: "<post>19</post><final>\\boxed{19}</final>"
        )

    monkeypatch.setattr(swarm_eval_mod, "build_swarm_backend", fake_build)
    run_swarm_eval(
        "candidate-model",
        "env:math-verify",
        tmp_path / "eval_no_fallback",
        against="base-model",
        llm_url="http://127.0.0.1:8000/v1",
        base_llm_url=None,
        k_agents=2,
        max_rounds=1,
        max_tasks=1,
        include_solo=False,
    )
    assert len(calls) == 2
    assert calls[0]["model"] == "candidate-model"
    assert calls[0]["llm_url"] == "http://127.0.0.1:8000/v1"
    assert calls[1]["model"] == "base-model"
    assert calls[1]["llm_url"] is None


def test_round1_simultaneous_peers_not_anchored_or_peer_responding() -> None:
    """Round-1 simultaneous independent peers must yield 0 anchoring opportunities and 0 peer responses."""
    simultaneous = {
        "task_id": "r1_sim",
        "env_name": "env:math-verify",
        "k_agents": 3,
        "board": [
            {"round": 1, "agent_id": "Agent A", "text": "I get \\boxed{42}.", "mentions": [], "extracted_answer": "42"},
            {"round": 1, "agent_id": "Agent B", "text": "I agree the answer is \\boxed{42}.", "mentions": ["Agent A"], "extracted_answer": "42"},
            {"round": 1, "agent_id": "Agent C", "text": "My answer is \\boxed{42}.", "mentions": [], "extracted_answer": "42"},
        ],
        "agents": [
            {"agent_id": "Agent A", "passed": False, "score": 0.0, "posted_count": 1, "rounds_used": 1, "final_answer": "\\boxed{42}", "completion_tokens": 30},
            {"agent_id": "Agent B", "passed": False, "score": 0.0, "posted_count": 1, "rounds_used": 1, "final_answer": "\\boxed{42}", "completion_tokens": 30},
            {"agent_id": "Agent C", "passed": False, "score": 0.0, "posted_count": 1, "rounds_used": 1, "final_answer": "\\boxed{42}", "completion_tokens": 30},
        ],
    }
    m = evaluate_swarm_rollouts([simultaneous])
    assert m["anchoring_opportunities"] == 0
    assert m["anchored_agents"] == 0
    assert m["anchoring_rate"] == 0.0
    assert m["non_first_board_posts"] == 0
    assert m["peer_responses"] == 0
    assert m["peer_response_rate"] == 0.0


def test_trim_generated_tokens_when_pad_equals_eos() -> None:
    """Batched right-padding with pad_id == eos_id trims at first EOS for exact token count."""
    from actuator.harness.swarm_board import _trim_generated_tokens

    # Single vs batched when pad_id == eos_id == 2
    single = _trim_generated_tokens([10, 11, 12, 2], pad_id=2, eos_id=2)
    batched = _trim_generated_tokens([10, 11, 12, 2, 2, 2, 2], pad_id=2, eos_id=2)
    assert single == [10, 11, 12, 2]
    assert batched == single
    assert len(batched) == 4

    # Multi-EOS list where pad_id equals one of the EOS IDs
    multi = _trim_generated_tokens([10, 11, 151645, 151645, 151645], pad_id=151645, eos_id=[151643, 151645])
    assert multi == [10, 11, 151645]

    # Distinct pad_id != eos_id without EOS
    distinct = _trim_generated_tokens([10, 11, 0, 0], pad_id=0, eos_id=2)
    assert distinct == [10, 11]


def test_block_plaintext_http_to_public_ips() -> None:
    """OpenAICompatSwarmBackend refuses plaintext http:// to public IPs with or without allow_private_lan."""
    with pytest.raises(ActuatorRefusal, match="plaintext http://"):
        OpenAICompatSwarmBackend("http://93.184.216.34:8000/v1", model="test")

    with pytest.raises(ActuatorRefusal, match="plaintext http://"):
        OpenAICompatSwarmBackend(
            "http://93.184.216.34:8000/v1",
            model="test",
            api_key="sk-secret",
            allow_private_lan=True,
        )

    # Private RFC1918 LAN is allowed ONLY when allow_private_lan=True.
    with pytest.raises(DataRefusal):
        OpenAICompatSwarmBackend("http://10.0.0.5:8000/v1", model="test", allow_private_lan=False)
    lan_backend = OpenAICompatSwarmBackend("http://10.0.0.5:8000/v1", model="test", allow_private_lan=True)
    assert lan_backend.model == "test"


def test_eval_swarm_strict_gate_halts_downstream_and_updates_parent_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """eval_swarm strict_gate halts downstream steps, populates parent receipt, and runtime refuses overlap."""
    import actuator.eval.swarm_eval as swarm_eval_mod
    import actuator.harness.swarm_board as swarm_board_mod
    from actuator.recipes.pipeline import FlowError, run_pipeline
    from actuator.recipes.stages import PipelineRecipe, StepSpec

    def fake_rollouts(tasks_source: Any, out_dir: Any, **kwargs: Any) -> dict[str, Any]:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        rf = out_p / "rollouts.jsonl"
        rf.write_text(json.dumps({"task_id": "t_train_1", "agents": [], "board": []}) + "\n", encoding="utf-8")
        return {
            "rollouts_path": str(rf),
            "task_ids": ["t_train_1"],
            "metrics": {"n_tasks": 1, "team_accuracy": 0.5, "silent_agent_rate": 0.0, "anchoring_rate": 0.0},
        }

    def fake_eval_regressed(model_path: Any, tasks_source: Any, out_dir: Any, **kwargs: Any) -> dict[str, Any]:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        vp = out_p / "swarm_verdict.json"
        rp = out_p / "receipt.json"
        vp.write_text(json.dumps({"verdict": "regressed"}) + "\n", encoding="utf-8")
        rp.write_text(json.dumps({"ship_gate": {"verdict": "regressed"}}) + "\n", encoding="utf-8")
        return {
            "verdict": "regressed",
            "silence_regressed": True,
            "reason": "Silent-agent collapse detected",
            "verdict_path": str(vp),
            "receipt_path": str(rp),
            "trained": {
                "team_accuracy": 0.4,
                "silent_agent_rate": 0.75,
                "anchoring_rate": 0.0,
                "per_task": [{"task_id": "t_eval_1"}],
            },
            "ship_gate": {
                "status": "blocked",
                "certified": False,
                "blocks_export": True,
                "verdict": "regressed",
                "reason": "Silent-agent collapse detected",
                "strict_gate": True,
                "checks": [
                    {
                        "probe": "swarm:team_accuracy",
                        "reference": 0.6,
                        "final": 0.4,
                        "delta": -0.2,
                        "verdict": "regressed",
                        "reason": "regressed",
                    },
                    {
                        "probe": "swarm:silent_agent_rate",
                        "reference": 0.0,
                        "final": 0.75,
                        "delta": 0.75,
                        "verdict": "regressed",
                        "reason": "silence collapse",
                    },
                ],
            },
        }

    def fake_load_tasks(source: Any, **kwargs: Any) -> tuple[list[dict[str, Any]], Any]:
        split = kwargs.get("split")
        if split == "eval":
            return [{"task_id": "t_eval_1", "prompt": "q"}], None
        return [{"task_id": "t_train_1", "prompt": "q"}], None

    monkeypatch.setattr(swarm_board_mod, "run_swarm_rollouts", fake_rollouts)
    monkeypatch.setattr(swarm_board_mod, "load_swarm_tasks", fake_load_tasks)
    monkeypatch.setattr(swarm_eval_mod, "run_swarm_eval", fake_eval_regressed)

    fake_adapter = tmp_path / "fake_adapter"
    fake_adapter.mkdir()
    (fake_adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3-4B"}), encoding="utf-8"
    )

    pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="rollout",
                kind="swarm_rollout",
                config={"tasks": "env:math-verify", "split": "train", "eval_fraction": 0.3},
            ),
            StepSpec(
                id="ev",
                kind="eval_swarm",
                config={
                    "tasks": "env:math-verify",
                    "split": "eval",
                    "eval_fraction": 0.3,
                    "strict_gate": True,
                },
            ),
            StepSpec(
                id="pack",
                kind="bundle",
                config={"format": "bundle", "adapter": str(fake_adapter)},
            ),
        ),
        deliver="rollout",
        report=str(tmp_path / "pipe_blocked"),
    )
    res = run_pipeline(pipe, out_dir=tmp_path / "pipe_blocked", overwrite=True)
    assert res.exit_code == 2
    assert res.verdict == "regressed"
    assert res.receipt["ship_gate"]["status"] == "blocked"
    assert res.receipt["ship_gate"]["blocks_export"] is True
    assert len(res.receipt["ship_gate"]["checks"]) == 2
    step_statuses = {s["step_id"]: s["status"] for s in res.receipt["pipeline_steps"]}
    assert step_statuses["ev"] == "failed"
    assert step_statuses["pack"] == "skipped"
    assert not (tmp_path / "pipe_blocked" / "steps" / "pack" / "bundle_manifest.json").exists()

    # Non-blocked improved verdict populates parent receipt.json (never 'not_evaluated')
    def fake_eval_improved(model_path: Any, tasks_source: Any, out_dir: Any, **kwargs: Any) -> dict[str, Any]:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        vp = out_p / "swarm_verdict.json"
        rp = out_p / "receipt.json"
        vp.write_text(json.dumps({"verdict": "improved"}) + "\n", encoding="utf-8")
        rp.write_text(json.dumps({"ship_gate": {"verdict": "improved"}}) + "\n", encoding="utf-8")
        return {
            "verdict": "improved",
            "silence_regressed": False,
            "reason": "Team@4 improved",
            "verdict_path": str(vp),
            "receipt_path": str(rp),
            "trained": {
                "team_accuracy": 0.9,
                "silent_agent_rate": 0.0,
                "anchoring_rate": 0.0,
                "per_task": [{"task_id": "t_eval_1"}],
            },
            "ship_gate": {
                "status": "certified",
                "certified": True,
                "blocks_export": False,
                "verdict": "improved",
                "reason": "Team@4 improved",
                "strict_gate": True,
                "checks": [
                    {
                        "probe": "swarm:team_accuracy",
                        "reference": 0.5,
                        "final": 0.9,
                        "delta": 0.4,
                        "verdict": "held",
                        "reason": "improved",
                        "improved": True,
                    },
                    {
                        "probe": "swarm:silent_agent_rate",
                        "reference": 0.0,
                        "final": 0.0,
                        "delta": 0.0,
                        "verdict": "held",
                        "reason": "held",
                    },
                ],
            },
        }

    monkeypatch.setattr(swarm_eval_mod, "run_swarm_eval", fake_eval_improved)
    pipe_ok = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="rollout",
                kind="swarm_rollout",
                config={"tasks": "env:math-verify", "split": "train", "eval_fraction": 0.3},
            ),
            StepSpec(
                id="ev",
                kind="eval_swarm",
                config={
                    "tasks": "env:math-verify",
                    "split": "eval",
                    "eval_fraction": 0.3,
                    "strict_gate": True,
                },
            ),
        ),
        deliver="rollout",
        report=str(tmp_path / "pipe_ok"),
    )
    res_ok = run_pipeline(pipe_ok, out_dir=tmp_path / "pipe_ok", overwrite=True)
    assert res_ok.exit_code == 0
    assert res_ok.verdict == "improved"
    assert res_ok.receipt["ship_gate"]["certified"] is True
    assert res_ok.receipt["ship_gate"]["verdict"] == "improved"
    assert len(res_ok.receipt["ship_gate"]["checks"]) == 2

    # Runtime overlap refusal when eval returns a task_id seen in swarm_rollout
    def fake_eval_overlap(model_path: Any, tasks_source: Any, out_dir: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "verdict": "held",
            "silence_regressed": False,
            "trained": {"per_task": [{"task_id": "t_train_1"}]},
        }

    monkeypatch.setattr(swarm_eval_mod, "run_swarm_eval", fake_eval_overlap)
    with pytest.raises(FlowError, match="train-on-test leakage"):
        run_pipeline(pipe_ok, out_dir=tmp_path / "pipe_overlap", overwrite=True)


def test_traces_name_speaker_merge_and_require_pass() -> None:
    """Demotes foreign 'name' assistant turns, merges consecutive user turns, supports require_pass=False."""
    rec = {
        "task_id": "t_p2",
        "board": [
            {"round": 1, "agent_id": "Agent A", "text": "Part 1"},
            {"round": 1, "agent_id": "Agent B", "text": "Part 2"},
        ],
        "agents": [
            {
                "agent_id": "Agent A",
                "passed": False,
                "score": 0.25,
                "posted_count": 1,
                "silent": False,
                "messages": [
                    {"role": "system", "content": "You are Agent A."},
                    {"role": "user", "content": "Solve X"},
                    {"role": "assistant", "content": "<post>Part 1</post>"},
                    {"role": "assistant", "name": "Agent B", "content": "Hidden peer note"},
                    {"role": "user", "content": "[Shared Board Updates — Turn 2 of 2]\nAgent B: Part 2"},
                    {"role": "assistant", "content": "<final>10</final>"},
                ],
            },
            {
                "agent_id": "Agent B",
                "passed": False,
                "score": 0.25,
                "posted_count": 1,
                "silent": False,
                "messages": [
                    {"role": "user", "content": "Solve X"},
                    {"role": "assistant", "content": "<post>Part 2</post><final>10</final>"},
                ],
            },
        ],
    }
    rows_strict, sum_strict = convert_swarm_traces([rec], require_pass=True)
    assert rows_strict == []
    assert sum_strict["dropped_failed"] == 1

    rows_relaxed, sum_relaxed = convert_swarm_traces([rec], require_pass=False)
    assert len(rows_relaxed) == 2
    assert sum_relaxed["require_pass"] is False
    row_a = next(r for r in rows_relaxed if r["provenance"]["agent_id"] == "Agent A")
    assert row_a["provenance"]["passed"] is False
    roles = [m["role"] for m in row_a["messages"]]
    # Strictly alternating user/assistant after system (no consecutive user turns!)
    assert roles == ["system", "user", "assistant", "user", "assistant"]
    assert "Hidden peer note" in row_a["messages"][3]["content"]


def test_eval_stats_small_sample_matched_anchoring_dual_gate_and_solo_silence(tmp_path: Path) -> None:
    """Small-n silence guard, matched anchoring, dual gate regression, and solo silent=0."""
    # n=4 < 5 does not false-positive silence_regressed on bootstrap-only clause
    b4, _ = _make_synthetic_rollouts(4, pass_counts=[2] * 4, silent_counts=[0] * 4, solo_passes=[False] * 4)
    t4, _ = _make_synthetic_rollouts(4, pass_counts=[2] * 4, silent_counts=[3] * 4, solo_passes=[False] * 4)
    comp4 = compare_swarm_runs(evaluate_swarm_rollouts(b4), evaluate_swarm_rollouts(t4))
    assert comp4["silence_regressed"] is False

    # Anchoring aggregate & delta are computed strictly over matched task_ids
    base_metrics_unmatched = {
        "anchoring_rate": 0.99,  # unmatched outlier must be ignored
        "per_task": [
            {"task_id": "m1", "k_agents": 3, "team_accuracy": 0.5, "team_any_pass": True, "team_majority_pass": False, "silent_agent_rate": 0.0, "anchored_agents": 1, "anchoring_opportunities": 2, "anchoring_rate": 0.5},
            {"task_id": "unmatched_b", "k_agents": 3, "team_accuracy": 0.0, "team_any_pass": False, "team_majority_pass": False, "silent_agent_rate": 0.0, "anchored_agents": 2, "anchoring_opportunities": 2, "anchoring_rate": 1.0},
        ],
    }
    tr_metrics_unmatched = {
        "anchoring_rate": 0.01,  # unmatched outlier must be ignored
        "per_task": [
            {"task_id": "m1", "k_agents": 3, "team_accuracy": 0.5, "team_any_pass": True, "team_majority_pass": False, "silent_agent_rate": 0.0, "anchored_agents": 0, "anchoring_opportunities": 2, "anchoring_rate": 0.0},
        ],
    }
    comp_anchor = compare_swarm_runs(base_metrics_unmatched, tr_metrics_unmatched)
    assert comp_anchor["base_anchoring_rate"] == pytest.approx(0.5)
    assert comp_anchor["trained_anchoring_rate"] == pytest.approx(0.0)
    assert comp_anchor["anchoring_rate_delta"] == pytest.approx(-0.5)
    assert comp_anchor["anchoring_rate_ci"] == pytest.approx([-0.5, -0.5])

    # Simultaneous silence + accuracy regression marks BOTH gate checks 'regressed'
    from actuator.eval.swarm_eval import _build_swarm_gate

    b10, _ = _make_synthetic_rollouts(10, pass_counts=[4] * 10, silent_counts=[0] * 10, solo_passes=[True] * 10)
    t10, _ = _make_synthetic_rollouts(10, pass_counts=[1] * 10, silent_counts=[3] * 10, solo_passes=[False] * 10)
    comp10 = compare_swarm_runs(evaluate_swarm_rollouts(b10), evaluate_swarm_rollouts(t10))
    assert comp10["silence_regressed"] is True
    assert comp10["team_accuracy_regressed"] is True
    gate, _ = _build_swarm_gate(comp10, evaluate_swarm_rollouts(t10), strict_gate=True)
    checks_by_probe = {c.probe: c for c in gate.checks}
    assert checks_by_probe["swarm:team_accuracy"].verdict == "regressed"
    assert checks_by_probe["swarm:silent_agent_rate"].verdict == "regressed"

    # Solo rollout does not count agent as silent
    solo_cfg = SwarmRolloutConfig(k_agents=1, max_rounds=1, solo=True, temperature=0.0, seed=1)
    solo_rec = run_swarm_rollouts(
        "env:math-verify",
        tmp_path / "test_solo_silent_check",
        backend=CallableSwarmBackend(lambda msgs, **_: "<final>\\boxed{19}</final>"),
        config=solo_cfg,
        max_tasks=1,
    )
    solo_rows = load_swarm_rollouts(solo_rec["rollouts_path"])
    assert solo_rows[0]["agents"][0]["silent"] is False
    assert solo_rec["metrics"]["silent_agent_rate"] == 0.0
    assert solo_rec["metrics"]["silent_eligible_agents"] == 0

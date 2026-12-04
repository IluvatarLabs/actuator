"""Unit and local-HTTP integration tests for LLM-as-a-judge rewards."""

from __future__ import annotations

import http.server
import json
import socketserver
import threading
import time
from typing import Any

import pytest

from actuator.probes.judge import (
    JudgeConfig,
    LLMJudge,
    judge_reward,
    parse_judge_score,
    parse_judge_spec,
    render_rubric_prompt,
)
from actuator.probes.reward import reward_functions, spec_problem


def test_parse_judge_spec_variants() -> None:
    cfg_openai = parse_judge_spec("judge:gpt-4o-mini")
    assert cfg_openai.model == "gpt-4o-mini"
    assert cfg_openai.mode == "score"

    cfg_ollama = parse_judge_spec("judge:ollama/qwen3:8b")
    assert cfg_ollama.model == "qwen3:8b"
    assert "11434" in cfg_ollama.base_url
    assert cfg_ollama.api_key == "ollama"

    cfg_vllm = parse_judge_spec("judge:vllm/Qwen/Qwen2.5-7B-Instruct")
    assert cfg_vllm.model == "Qwen/Qwen2.5-7B-Instruct"
    assert "8000" in cfg_vllm.base_url

    cfg_custom = parse_judge_spec(
        "judge:local-judge@http://127.0.0.1:9999/v1?mode=binary&timeout=15&max_concurrency=4&max_retries=2"
    )
    assert cfg_custom.model == "local-judge"
    assert cfg_custom.base_url == "http://127.0.0.1:9999/v1"
    assert cfg_custom.mode == "binary"
    assert cfg_custom.timeout == 15.0
    assert cfg_custom.max_concurrency == 4
    assert cfg_custom.max_retries == 2

    with pytest.raises(ValueError):
        parse_judge_spec("judge:")
    with pytest.raises(ValueError):
        parse_judge_spec("judge:gpt-4o-mini?mode=invalid")


def test_render_rubric_prompt_safe_single_pass_substitution() -> None:
    # Literal JSON braces survive intact; {answer} inside prompt does NOT expand!
    template = 'Grade {prompt} vs {answer}. Reply {"score": 0.0}.'
    rendered = render_rubric_prompt(
        template,
        {"prompt": "What is literal {answer}?", "answer": "SECRET_GOLD"},
    )
    assert rendered == 'Grade What is literal {answer}? vs SECRET_GOLD. Reply {"score": 0.0}.'


@pytest.mark.parametrize(
    ("text", "mode", "expected"),
    [
        ('{"score": 0.85, "reason": "mostly right"}', "score", 0.85),
        ('```json\n{"score": 1.0, "reason": "exact"}\n```', "score", 1.0),
        ("Reasoning...\nFINAL SCORE: 8/10", "score", 0.8),
        ("Score: 75%", "score", 0.75),
        ("\\boxed{0.6}", "score", 0.6),
        ("<think>thinking</think>\n{\"score\": 0.9}", "score", 0.9),
        ("<think>truncated without close", "score", None),
        ("Unstructured gibberish with no score", "score", None),
        ('{"verdict": "YES", "reason": "correct"}', "binary", 1.0),
        ('{"pass": false}', "binary", 0.0),
        ("Explanation...\nFINAL VERDICT: PASS", "binary", 1.0),
        ("FINAL JUDGMENT: NO", "binary", 0.0),
        ("maybe", "binary", None),
    ],
)
def test_parse_judge_score_formats(text: str, mode: str, expected: float | None) -> None:
    score, _reason = parse_judge_score(text, mode=mode)  # type: ignore[arg-type]
    if expected is None:
        assert score is None
    else:
        assert score == pytest.approx(expected)


class _MockJudgeServer:
    """Real local ThreadingHTTPServer speaking OpenAI /v1/chat/completions."""

    def __init__(self, handler_fn: Any) -> None:
        self._handler_fn = handler_fn
        self.requests: list[dict[str, Any]] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with parent._lock:
                    parent.requests.append(body)
                    parent.active += 1
                    parent.max_active = max(parent.max_active, parent.active)
                try:
                    status, payload = parent._handler_fn(body, len(parent.requests))
                finally:
                    with parent._lock:
                        parent.active -= 1
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._server = _Server(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _MockJudgeServer:
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


def test_llm_judge_concurrent_batch_retries_and_accounting() -> None:
    attempts_for_flaky = {"count": 0}

    def handle(body: dict[str, Any], _seq: int) -> tuple[int, dict[str, Any]]:
        content = body["messages"][-1]["content"]
        time.sleep(0.05)  # allow concurrent overlap
        if "FLAKY_ITEM" in content:
            attempts_for_flaky["count"] += 1
            if attempts_for_flaky["count"] == 1:
                return 429, {"error": {"message": "rate limit"}}
        if "UNPARSEABLE_ITEM" in content:
            reply = "I cannot decide."
        elif "GOOD_ITEM" in content:
            reply = '{"score": 0.9, "reason": "accurate"}'
        else:
            reply = '{"score": 0.2, "reason": "weak"}'
        return 200, {
            "choices": [{"message": {"role": "assistant", "content": reply}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
        }

    with _MockJudgeServer(handle) as server:
        cfg = JudgeConfig(
            model="test-judge",
            base_url=server.base_url,
            api_key="test-key",
            max_concurrency=4,
            max_retries=2,
            retry_backoff=0.01,
            prompt_cost_per_million=1.0,
            completion_cost_per_million=2.0,
        )
        judge = LLMJudge(cfg)
        results = judge.grade_batch_sync(
            prompts=["p1", "p2", "p3", "p4"],
            completions=["GOOD_ITEM", "FLAKY_ITEM", "UNPARSEABLE_ITEM", "BAD_ITEM"],
        )

        assert server.max_active >= 2  # genuine concurrent async batching
        assert results[0].score == pytest.approx(0.9)
        assert results[1].score == pytest.approx(0.2)
        assert results[1].retries == 1
        assert results[2].score is None  # strict: unparseable -> None, not 0.0
        assert results[3].score == pytest.approx(0.2)

        # Accounting records tokens even on the unparseable call!
        snap = judge.accounting.snapshot()
        assert snap["calls"] == 4
        assert snap["succeeded"] == 3
        assert snap["failed"] == 1
        assert snap["parse_failed"] == 1
        assert snap["retries"] == 1
        assert snap["total_tokens"] == 240
        assert snap["estimated_cost_usd"] > 0.0


def test_llm_judge_does_not_retry_permanent_401() -> None:
    calls = {"n": 0}

    def handle(_body: dict[str, Any], _seq: int) -> tuple[int, dict[str, Any]]:
        calls["n"] += 1
        return 401, {"error": {"message": "unauthorized"}}

    with _MockJudgeServer(handle) as server:
        judge = LLMJudge(
            JudgeConfig(
                model="test-judge",
                base_url=server.base_url,
                max_retries=3,
                retry_backoff=0.01,
            )
        )
        res = judge.grade_batch_sync(["p"], ["c"])
        assert res[0].score is None
        assert calls["n"] == 1  # no retries on 401


def test_reward_py_judge_integration_and_weighted_query() -> None:
    def handle(body: dict[str, Any], _seq: int) -> tuple[int, dict[str, Any]]:
        text = body["messages"][-1]["content"]
        verdict = "YES" if "PASS_SIGNAL" in text else "NO"
        return 200, {
            "choices": [{"message": {"role": "assistant", "content": f'{{"verdict": "{verdict}"}}'}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
        }

    with _MockJudgeServer(handle) as server:
        spec = f"judge:mock@{server.base_url}?mode=binary&weight=0.7,env:math-verify=0.3"
        assert spec_problem(spec) is None

        funcs, weights = reward_functions(spec, [])
        assert len(funcs) == 2
        assert weights == [0.7, 0.3]

        logged: dict[str, float] = {}
        scores = funcs[0](
            prompts=["Question one", "Question two"],
            completions=["PASS_SIGNAL answer", "FAIL_SIGNAL answer"],
            log_metric=lambda k, v: logged.__setitem__(k, v),
        )
        assert scores == [1.0, 0.0]
        assert logged["judge/failed_frac"] == 0.0
        assert logged["judge/total_tokens"] == 50.0

        # Direct judge_reward helper works cleanly too.
        fn = judge_reward(f"judge:mock@{server.base_url}?mode=binary")
        assert fn(prompts=["Q"], completions=["PASS_SIGNAL"]) == [1.0]

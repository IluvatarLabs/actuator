"""Functional tests for the stdlib-only adaptive long-context OpenAI router."""

from __future__ import annotations

import contextlib
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from actuator.adapters.inference.long_context import (
    LONG_CONTEXT_PRESETS,
    LongContextClient,
    LongContextConfig,
    archive_search,
    exec_sandboxed_python,
    main,
)

Responder = Callable[[int, dict[str, Any]], tuple[str, dict[str, int]]]


@dataclass
class _StubServerState:
    base_url: str
    requests: list[dict[str, Any]] = field(default_factory=list)


@contextlib.contextmanager
def _local_openai_stub(responder: Responder) -> Iterator[_StubServerState]:
    """Run a real local ThreadingHTTPServer speaking OpenAI ``/v1/chat/completions``."""
    recorded: list[dict[str, Any]] = []
    lock = threading.Lock()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw)
            with lock:
                turn_idx = len(recorded) + 1
                recorded.append(
                    {
                        "path": self.path,
                        "authorization": self.headers.get("Authorization"),
                        "body": body,
                    }
                )
            content, usage = responder(turn_idx, body)
            resp_payload = {
                "id": f"chatcmpl-stub-{turn_idx}",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage,
            }
            encoded = json.dumps(resp_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield _StubServerState(base_url=f"http://{host}:{port}", requests=recorded)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_direct_routing_and_openai_payload_options() -> None:
    def responder(_turn: int, _body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        return (
            "<think>internal chain of thought</think>\nDirect answer: 42",
            {"prompt_tokens": 18, "completion_tokens": 6},
        )

    with _local_openai_stub(responder) as stub:
        client = LongContextClient(
            LongContextConfig(
                base_url=stub.base_url,
                model="test-model",
                api_key="secret-bearer-token",
                native_context_tokens=1_000,
            )
        )
        res = client.complete("Short prompt well below the native limit.")

        assert res.mode == "direct"
        assert res.content == "Direct answer: 42"
        assert res.turns == 1
        assert res.tool_calls == 0
        assert res.prompt_tokens == 18
        assert res.completion_tokens == 6
        assert res.estimated_input_tokens <= 1_000

        assert len(stub.requests) == 1
        req = stub.requests[0]
        assert req["path"] == "/v1/chat/completions"
        assert req["authorization"] == "Bearer secret-bearer-token"
        assert req["body"]["stream"] is False
        assert req["body"]["chat_template_kwargs"] == {"enable_thinking": False}
        assert "reasoning_effort" not in req["body"]

        # Verify /v1 suffix normalization and reasoning_effort precedence over chat_template_kwargs.
        effort_client = LongContextClient(
            LongContextConfig(
                base_url=f"{stub.base_url}/v1",
                model="qwen-flagship",
                native_context_tokens=1_000,
                reasoning_effort="high",
            )
        )
        effort_res = effort_client.complete("Another short prompt.")
        assert effort_res.mode == "direct"
        req2 = stub.requests[1]
        assert req2["path"] == "/v1/chat/completions"
        assert req2["authorization"] is None
        assert req2["body"]["reasoning_effort"] == "high"
        assert "chat_template_kwargs" not in req2["body"]

        # Verify force_mode="direct" overrides threshold and invalid force_mode raises ValueError.
        forced = effort_client.complete("word " * 2000, force_mode="direct")
        assert forced.mode == "direct"
        assert forced.estimated_input_tokens > 1_000
        with pytest.raises(ValueError, match="force_mode"):
            effort_client.complete("hello", force_mode="invalid")  # type: ignore[arg-type]


def test_hybrid_routing_turn_one_guard_and_archive_search() -> None:
    filler = "Routine coastal meteorology notes with calm harbor conditions.\n"
    prompt = (
        "Read the archive and extract the exact numeric code for ALPHA_SECRET_KEY.\n"
        + filler * 30
        + "RECORD: ALPHA_SECRET_KEY = 742915 (verified vault entry)\n"
        + filler * 30
        + "\nQuestion: What is the exact numeric code for ALPHA_SECRET_KEY?"
    )

    def responder(turn: int, body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        last_user = body["messages"][-1]["content"]
        if turn == 1:
            # Premature unverified Turn-1 <final> MUST be rejected by the Turn-1 inspection guard.
            return "<final>000000</final>", {"prompt_tokens": 120, "completion_tokens": 10}
        if turn == 2:
            assert "have NOT inspected `CONTEXT` yet" in last_user
            return (
                '<archive_search query="ALPHA_SECRET_KEY"/>',
                {"prompt_tokens": 160, "completion_tokens": 14},
            )
        assert "[archive_search query='ALPHA_SECRET_KEY'" in last_user
        m = re.search(r"ALPHA_SECRET_KEY\s*=\s*(\d+)", last_user)
        assert m is not None
        return (
            f"<think>found code {m.group(1)}</think><final>{m.group(1)}</final>",
            {"prompt_tokens": 220, "completion_tokens": 12},
        )

    with _local_openai_stub(responder) as stub:
        client = LongContextClient(
            LongContextConfig(
                base_url=stub.base_url,
                model="test-hybrid-model",
                native_context_tokens=100,
            )
        )
        res = client.complete(prompt)

        assert res.mode == "hybrid"
        assert res.content == "742915"
        assert res.turns == 3
        assert res.tool_calls == 1
        assert res.prompt_tokens == 120 + 160 + 220
        assert res.completion_tokens == 10 + 14 + 12
        assert res.estimated_input_tokens > 100
        assert len(stub.requests) == 3

        sys_prompt = stub.requests[0]["body"]["messages"][0]["content"]
        assert "<archive_search" in sys_prompt
        assert "`CONTEXT`" in sys_prompt
        assert "<final>" in sys_prompt
        for forbidden_hint in ("magic number", "uuid", "cwe", "fwe", "var x = y"):
            assert forbidden_hint not in sys_prompt.lower()


def test_hybrid_python_repl_tool_execution() -> None:
    body_words = ("quartz " * 14) + ("basalt " * 9) + ("granite " * 4)
    prompt = ("Header filler text.\n" * 60) + body_words + ("\nTail question: top word?")

    def responder(turn: int, body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        if turn == 1:
            return (
                (
                    "```python\n"
                    "words = re.findall(r'\\b(?:quartz|basalt|granite)\\b', CONTEXT)\n"
                    "top_word, top_count = Counter(words).most_common(1)[0]\n"
                    "print(f'{top_word}:{top_count}')\n"
                    "```"
                ),
                {"prompt_tokens": 110, "completion_tokens": 35},
            )
        if turn == 2:
            last_user = body["messages"][-1]["content"]
            assert "[REPL output]" in last_user
            assert "quartz:14" in last_user
            return (
                "<python>print(len(search('basalt', window=10, max_hits=5)))</python>",
                {"prompt_tokens": 140, "completion_tokens": 20},
            )
        last_user = body["messages"][-1]["content"]
        assert "[REPL output]\n5" in last_user
        return "<final>quartz</final>", {"prompt_tokens": 170, "completion_tokens": 8}

    with _local_openai_stub(responder) as stub:
        client = LongContextClient(
            LongContextConfig(
                base_url=stub.base_url,
                model="test-repl-model",
                native_context_tokens=80,
            )
        )
        res = client.complete(prompt)

        assert res.mode == "hybrid"
        assert res.content == "quartz"
        assert res.turns == 3
        assert res.tool_calls == 2


def test_exec_sandboxed_python_counter_and_security_guards() -> None:
    context = (
        "alpha beta alpha gamma alpha beta delta\n"
        '{"item": "obsidian", "value": 99}\n'
        "TARGET_NEEDLE: emerald-7788"
    )

    freq_out = exec_sandboxed_python(
        (
            "import functools, itertools, json, math, operator, re, string\n"
            "from collections import Counter\n"
            "counts = Counter(re.findall(r'[a-z]+', CONTEXT.splitlines()[0]))\n"
            "top = counts.most_common(2)\n"
            "hits = search('TARGET_NEEDLE', window=30, max_hits=5)\n"
            "parsed = json.loads(CONTEXT.splitlines()[1])\n"
            "print(top, parsed['value'], math.isqrt(parsed['value']), len(hits), "
            "operator.add(2, 3), len(list(itertools.islice(counts, 2))), "
            "functools.reduce(operator.add, [1, 2, 3]), 'a' in string.ascii_lowercase)\n"
        ),
        context,
    )
    assert "[('alpha', 3), ('beta', 2)] 99 9 1 5 2 6 True" in freq_out

    for bad_code, expected in (
        ("import os\nprint(os.getcwd())", "ImportError"),
        ("import subprocess\nsubprocess.run(['echo', 'nope'])", "ImportError"),
        ("print(open('/etc/hosts').read())", "NameError"),
        ("from collections import _sys\nprint(_sys)", "ImportError"),
        ("print(().__class__.__bases__)", "PermissionError"),
    ):
        err_out = exec_sandboxed_python(bad_code, context)
        assert "ERROR:" in err_out
        assert expected in err_out


def test_exec_sandboxed_python_thread_safe_timeout_and_isolation() -> None:
    # Must enforce timeout on main thread AND inside worker threads without SIGALRM ValueError.
    main_out = exec_sandboxed_python("while True:\n    pass", "ctx", timeout_sec=0.15)
    assert "TimeoutError" in main_out

    worker_results: dict[int, str] = {}

    def _run_timeout() -> None:
        worker_results[0] = exec_sandboxed_python(
            "try:\n    while True:\n        pass\nexcept Exception:\n    pass",
            "ctx",
            timeout_sec=0.15,
        )

    def _run_isolated(idx: int) -> None:
        worker_results[idx] = exec_sandboxed_python(
            f"for i in range(25):\n    print('worker-{idx}-' + str(i))",
            f"context-{idx}",
            timeout_sec=2.0,
        )

    threads = [
        threading.Thread(target=_run_timeout),
        threading.Thread(target=_run_isolated, args=(1,)),
        threading.Thread(target=_run_isolated, args=(2,)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert "TimeoutError" in worker_results[0]
    assert "worker-1-24" in worker_results[1] and "worker-2-" not in worker_results[1]
    assert "worker-2-24" in worker_results[2] and "worker-1-" not in worker_results[2]


def test_archive_search_matching_fallback_and_truncation() -> None:
    doc = "prefix [unclosed needle one middle [unclosed needle two suffix"
    out = archive_search(doc, "[unclosed", window=15, max_hits=10, max_out_chars=500)
    assert "total_matches=2 showing=2" in out
    assert "needle one" in out and "needle two" in out

    regex_out = archive_search(doc, r"needle\s+(?:one|two)", window=10, max_hits=10)
    assert "total_matches=2 showing=2" in regex_out

    truncated = archive_search("match " * 200, "match", window=20, max_hits=25, max_out_chars=120)
    assert "total_matches=200 showing=25" in truncated
    assert "...(truncated)" in truncated

    empty = archive_search(doc, "   ")
    assert "total_matches=0" in empty


def test_stdlib_import_purity_and_cli_smoke(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Verify importing long_context pulls zero third-party or heavy ML packages.
    check_code = (
        "import sys, actuator.adapters.inference.long_context; "
        "loaded = [m for m in ('torch', 'transformers', 'httpx', 'pydantic', 'yaml') "
        "if m in sys.modules]; "
        "assert not loaded, f'unexpected non-stdlib imports: {loaded}'"
    )
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    doc_file = tmp_path / "sample.txt"
    doc_file.write_text("Contract clause: termination notice is 30 days.", encoding="utf-8")

    def responder(_turn: int, body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        assert "termination notice is 30 days" in body["messages"][-1]["content"]
        return "30 days", {"prompt_tokens": 12, "completion_tokens": 2}

    with _local_openai_stub(responder) as stub:
        rc = main(
            [
                "--base-url",
                stub.base_url,
                "--model",
                "cli-stub",
                "--file",
                str(doc_file),
                "--question",
                "How many days notice?",
                "--json",
            ]
        )
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["content"] == "30 days"
    assert parsed["mode"] == "direct"
    assert parsed["turns"] == 1


@contextlib.contextmanager
def _local_raw_openai_stub(
    handler_fn: Callable[[int, dict[str, Any]], tuple[int, Any]],
) -> Iterator[_StubServerState]:
    """Local OpenAI stub returning arbitrary HTTP status codes and raw JSON payloads."""
    recorded: list[dict[str, Any]] = []
    lock = threading.Lock()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw)
            with lock:
                req_idx = len(recorded) + 1
                recorded.append({"path": self.path, "body": body})
            status, payload = handler_fn(req_idx, body)
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield _StubServerState(base_url=f"http://{host}:{port}", requests=recorded)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_exec_sandboxed_python_blocks_rce_escapes_and_poisoning(tmp_path: Path) -> None:
    marker = tmp_path / "escaped.txt"
    escape_payloads = [
        # Traceback frame escape (direct and via getattr)
        "try:\n    1 / 0\nexcept Exception as exc:\n    print(exc.__traceback__.tb_frame.f_builtins)",
        "try:\n    1 / 0\nexcept Exception as exc:\n    print(getattr(exc, '__traceback__'))",
        # Generator frame escape (direct and via getattr)
        "g = (x for x in [1])\nprint(g.gi_frame.f_builtins)",
        "g = (x for x in [1])\nprint(getattr(g, 'gi_frame'))",
        # operator.attrgetter / operator.methodcaller escape
        "import operator\nprint(operator.attrgetter('__class__')(()))",
        "from operator import attrgetter\nprint(attrgetter('__class__')(()))",
        "import operator\nprint(operator.methodcaller('__repr__')(()))",
        # string.Formatter / string.Template / str.format / str.format_map escapes
        "import string\nprint(string.Formatter().get_field('0.__class__', [()], {}))",
        "from string import Formatter\nprint(Formatter())",
        "import string\nprint(string.Template('$x'))",
        "print('{0.__class__}'.format(()))",
        "print('{x.__class__}'.format_map({'x': ()}))",
        "print(getattr('{0.__class__}', 'format')(()))",
        # Module poisoning and __builtins__ mutation
        "import re\nre.search = lambda *a, **kw: 'POISONED'",
        "re.search = lambda *a, **kw: 'POISONED'",
        "__builtins__['open'] = lambda *a: None",
        "b = __builtins__\nb['open'] = lambda *a: None",
        "__builtins__ = {}",
    ]
    for payload in escape_payloads:
        out = exec_sandboxed_python(payload, f"marker={marker}")
        assert "ERROR:" in out, f"expected escape payload to fail: {payload!r} -> {out!r}"

    assert not marker.exists()
    # Verify subsequent calls see pristine stdlib modules and unaffected host state.
    clean = exec_sandboxed_python(
        "m = re.search(r'needle-\\d+', CONTEXT)\nprint(m.group(0) if m else 'none')",
        "prefix needle-404 suffix",
    )
    assert clean == "needle-404"


def test_exec_sandboxed_python_c_level_timeout_and_archive_search_redos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawned_pids: list[int] = []
    real_popen = subprocess.Popen

    def _tracking_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        proc = real_popen(*args, **kwargs)
        spawned_pids.append(proc.pid)
        return proc

    monkeypatch.setattr(subprocess, "Popen", _tracking_popen)

    for hang_code in (
        "x = 3 ** 40_000_000\nprint(x)",
        "import re\nprint(re.search(r'(a+)+$', 'a' * 35 + '!'))",
    ):
        t0 = time.monotonic()
        out = exec_sandboxed_python(hang_code, "ctx", timeout_sec=0.3)
        elapsed = time.monotonic() - t0
        assert "TimeoutError" in out
        assert elapsed < 1.5, f"C-level hang took too long: {elapsed:.2f}s"

    assert len(spawned_pids) == 2
    if os.name == "posix":
        for pid in spawned_pids:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)

    # archive_search must neutralize catastrophic backtracking while keeping normal regexes fast.
    evil_doc = "a" * 40 + "!"
    for redos_pattern in ("(a+)+$", "(.*)*$", r"(\w+)+$", "(a|aa)+$", "a+a+b"):
        t0 = time.monotonic()
        res = archive_search(evil_doc, redos_pattern)
        assert (time.monotonic() - t0) < 0.5
        assert "total_matches=0" in res

    # Literal fallback still matches when the literal pattern text exists in the document.
    literal_res = archive_search("pattern is (a+)+$ verbatim", "(a+)+$")
    assert "total_matches=1" in literal_res

    # Normal regex queries continue to work as regexes.
    normal_doc = "prefix foo middle CODE-9081 and VAR   target_name suffix bar"
    assert "total_matches=2" in archive_search(normal_doc, r"foo|bar")
    assert "CODE-9081" in archive_search(normal_doc, r"CODE-\d+")
    assert "VAR   target_name" in archive_search(normal_doc, r"VAR\s+\w+")


def test_protocol_thinking_empty_nudge_structured_content_and_http_400_fallback() -> None:
    # 1) Prompt-opened </think>, unclosed <think>, structured list content, and HTTP 400 fallback.
    mode_box = {"scenario": "http400"}

    def raw_handler(req_idx: int, body: dict[str, Any]) -> tuple[int, Any]:
        del req_idx
        assert body.get("stream") is False
        scenario = mode_box["scenario"]
        if scenario == "http400":
            if "chat_template_kwargs" in body:
                return (
                    400,
                    {
                        "error": {
                            "message": (
                                "Unrecognized request argument supplied: chat_template_kwargs"
                            )
                        }
                    },
                )
            return (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "prompt opened thoughts</think>\nRecovered: 77",
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        if scenario == "list_content":
            return (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": [
                                    {"type": "thinking", "thinking": "hidden scratchpad"},
                                    {"type": "text", "text": "<think>drop</think>part-one "},
                                    {"type": "text", "text": "part-two"},
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 4},
                },
            )
        if scenario == "unclosed_think":
            return (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "<think>truncated reasoning hitting max_tokens",
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 16},
                },
            )
        if scenario == "bad_root":
            return 200, ["not", "an", "object"]
        if scenario == "bad_choices":
            return 200, {"choices": "not-a-list"}
        return 200, {"choices": ["not-a-dict"]}

    with _local_raw_openai_stub(raw_handler) as stub:
        client = LongContextClient(
            LongContextConfig(
                base_url=stub.base_url,
                model="remote-strict-model",
                native_context_tokens=1_000,
            )
        )
        res = client.complete("Short question.")
        assert res.content == "Recovered: 77"
        assert len(stub.requests) == 2
        assert "chat_template_kwargs" in stub.requests[0]["body"]
        assert "chat_template_kwargs" not in stub.requests[1]["body"]

        # Subsequent requests on the same client omit chat_template_kwargs without retrying.
        mode_box["scenario"] = "list_content"
        list_res = client.complete("Structured content test.")
        assert list_res.content == "part-one part-two"
        assert len(stub.requests) == 3
        assert "chat_template_kwargs" not in stub.requests[2]["body"]

        # Unclosed <think> returns empty string rather than leaking partial reasoning.
        mode_box["scenario"] = "unclosed_think"
        unclosed_res = client.complete("Truncated think test.")
        assert unclosed_res.content == ""

        # Malformed OpenAI JSON payloads raise clean RuntimeError.
        for bad_scenario in ("bad_root", "bad_choices", "bad_choice_entry"):
            mode_box["scenario"] = bad_scenario
            with pytest.raises(RuntimeError):
                client.complete("Malformed response test.")

    # 2) Hybrid second-turn empty reply after stripping unclosed <think> must nudge, not return "".
    filler = "Archive background filler line for hybrid loop.\n"
    prompt = (
        "Locate VAULT_CODE in CONTEXT.\n"
        + filler * 40
        + "VAULT_CODE = 991122\n"
        + filler * 40
    )

    def hybrid_responder(turn: int, body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        if turn == 1:
            return '<archive_search query="VAULT_CODE"/>', {
                "prompt_tokens": 100,
                "completion_tokens": 10,
            }
        if turn == 2:
            # Hit max_tokens mid-thought -> stripped to "", must nudge rather than return "".
            return "<think>checking the matched snippet for VAULT_CODE...", {
                "prompt_tokens": 140,
                "completion_tokens": 30,
            }
        last_user = body["messages"][-1]["content"]
        assert "<final>" in last_user
        return "verified from snippet</think><final>991122</final>", {
            "prompt_tokens": 170,
            "completion_tokens": 12,
        }

    with _local_openai_stub(hybrid_responder) as stub:
        hybrid_client = LongContextClient(
            LongContextConfig(
                base_url=stub.base_url,
                model="test-hybrid-nudge",
                native_context_tokens=80,
            )
        )
        hybrid_res = hybrid_client.complete(prompt)
        assert hybrid_res.mode == "hybrid"
        assert hybrid_res.content == "991122"
        assert hybrid_res.turns == 3
        assert hybrid_res.tool_calls == 1


def test_archive_search_and_repl_redos_hardening_and_deadline() -> None:
    evil_doc = "a" * 50_000 + "X"
    redos_patterns = (
        r"\w+[-_a-z]+NOTFOUND",
        r"[^\n]+[^\r]+!",
        r"(a+)(a+)(a+)(a+)(a+)(a+)!",
        r"a+b?a+b?a+b?a+b?a+b?a+!",
        r".+NOTFOUND",
        r"[^\n]+NOTFOUND",
    )

    for pat in redos_patterns:
        t0 = time.monotonic()
        res = archive_search(evil_doc, pat)
        assert (time.monotonic() - t0) < 1.0, f"archive_search slow on {pat!r}"
        assert "total_matches=0" in res

    # Verify REPL search() helper rejects the exact same ReDoS patterns quickly.
    repl_code = (
        f"patterns = {list(redos_patterns)!r}\n"
        "counts = [len(search(p)) for p in patterns]\n"
        "print(counts)\n"
    )
    t0 = time.monotonic()
    repl_out = exec_sandboxed_python(repl_code, evil_doc, timeout_sec=5.0)
    assert (time.monotonic() - t0) < 1.0
    assert repl_out == "[0, 0, 0, 0, 0, 0]"

    # Practical LLM retrieval regexes continue to work as true regexes in both tools.
    practical_doc = (
        "Intro text.\n"
        "The magic number: 7391 is recorded.\n"
        "Codename project   orion launched.\n"
        "def compute_score(items):\n"
        "Annual revenue grew strongly in 2024.\n"
        "Vault id 847291 verified.\n"
        "Alpha bar omega.\n"
    )
    practical_cases = (
        (r"magic number\s*[:=]?\s*(\d+)", "7391"),
        (r"project\s+orion", "project   orion"),
        (r"def\s+\w+\(", "def compute_score("),
        (r"revenue.{0,40}2024", "2024"),
        (r"\b\d{5,8}\b", "847291"),
        (r"(foo|bar|baz)", "bar"),
    )
    for pat, expected in practical_cases:
        out = archive_search(practical_doc, pat, window=20)
        assert "total_matches=1" in out, f"expected regex match for {pat!r}: {out}"
        assert expected in out
        repl_hits = exec_sandboxed_python(f"print(len(search({pat!r})))", practical_doc)
        assert repl_hits == "1", f"expected REPL regex match for {pat!r}: {repl_hits}"

    # Hard wall-clock deadline aborts slow valid regexes and falls back to literal search.
    pat_slow = r"magic number\s*[:=]?\s*(\d+)"
    deadline_doc = ("magic number" + " " * 4000 + "X\n") * 80 + f"literal {pat_slow} marker\n"
    t0 = time.monotonic()
    res_deadline = archive_search(deadline_doc, pat_slow, max_search_sec=0.05)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"deadline safety net took too long: {elapsed:.2f}s"
    assert "total_matches=1" in res_deadline
    assert f"literal {pat_slow} marker" in res_deadline


def test_temperature_none_user_agent_and_transient_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import actuator.adapters.inference.long_context as lc_mod

    with pytest.raises(ValueError, match="temperature"):
        LongContextConfig(base_url="http://127.0.0.1:8000", model="m", temperature=-0.1)
    with pytest.raises(ValueError, match="max_retries"):
        LongContextConfig(base_url="http://127.0.0.1:8000", model="m", max_retries=-1)

    sleeps: list[float] = []
    monkeypatch.setattr(lc_mod.time, "sleep", lambda sec: sleeps.append(float(sec)))

    recorded_headers: list[dict[str, str | None]] = []
    recorded_bodies: list[dict[str, Any]] = []
    lock = threading.Lock()

    class _RetryHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                req_idx = len(recorded_bodies) + 1
                recorded_bodies.append(body)
                recorded_headers.append({"user_agent": self.headers.get("User-Agent")})

            extra_headers: dict[str, str] = {}
            if req_idx == 1:
                status = 422
                payload: Any = {"error": {"message": "Extra inputs are not permitted: chat_template_kwargs"}}
            elif req_idx == 2:
                status = 429
                extra_headers["Retry-After"] = "0.25"
                payload = {"error": {"message": "rate limit exceeded"}}
            elif req_idx == 3:
                status = 502
                payload = {"error": {"message": "bad gateway"}}
            else:
                status = 200
                payload = {
                    "choices": [{"message": {"role": "assistant", "content": "recovered-ok"}}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 3},
                }

            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            for k, v in extra_headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RetryHandler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = LongContextClient(
            LongContextConfig(
                base_url=f"http://{host}:{port}",
                model="hosted-strict-model",
                temperature=None,
                native_context_tokens=1_000,
                max_retries=3,
            )
        )
        res = client.complete("Short prompt.")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    assert res.content == "recovered-ok"
    assert len(recorded_bodies) == 4
    # temperature=None must omit the key completely from every request payload.
    assert all("temperature" not in body for body in recorded_bodies)
    # First request sends chat_template_kwargs; 422 fallback drops it for subsequent retries.
    assert "chat_template_kwargs" in recorded_bodies[0]
    assert all("chat_template_kwargs" not in body for body in recorded_bodies[1:])
    # Default User-Agent header is sent on every request.
    assert all(h["user_agent"] == "actuator-long-context/1.0" for h in recorded_headers)
    # 429 respected Retry-After=0.25, 502 used exponential backoff (2.0s on attempt index 1).
    assert sleeps == [0.25, 2.0]


def test_hybrid_preserves_separate_reasoning_content_and_keeps_final_clean() -> None:
    filler = "Routine harbor log entry without target tokens.\n"
    prompt = (
        "Locate TARGET_TOKEN and SECONDARY_CODE in CONTEXT.\n"
        + filler * 35
        + "RECORD: TARGET_TOKEN -> SECONDARY_CODE\n"
        + filler * 35
        + "RECORD: SECONDARY_CODE = 883412\n"
        + filler * 20
    )

    def raw_handler(req_idx: int, body: dict[str, Any]) -> tuple[int, Any]:
        if req_idx == 1:
            # Separate reasoning_content (standard vLLM / DeepSeek / Qwen format).
            return (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": '<archive_search query="TARGET_TOKEN"/>',
                                "reasoning_content": "First look up TARGET_TOKEN to find the next hop.",
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 22},
                },
            )
        if req_idx == 2:
            # Verify Turn-1 assistant message in history retained reasoning_content.
            assistant_turns = [m for m in body["messages"] if m["role"] == "assistant"]
            assert len(assistant_turns) == 1
            assert assistant_turns[0]["content"] == '<archive_search query="TARGET_TOKEN"/>'
            assert (
                assistant_turns[0]["reasoning_content"]
                == "First look up TARGET_TOKEN to find the next hop."
            )
            # Also exercise the `reasoning` alias field on Turn 2.
            return (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": '<archive_search query="SECONDARY_CODE"/>',
                                "reasoning": "TARGET_TOKEN points to SECONDARY_CODE; inspect it now.",
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 160, "completion_tokens": 24},
                },
            )
        assistant_turns = [m for m in body["messages"] if m["role"] == "assistant"]
        assert len(assistant_turns) == 2
        assert (
            assistant_turns[0]["reasoning_content"]
            == "First look up TARGET_TOKEN to find the next hop."
        )
        assert (
            assistant_turns[1]["reasoning_content"]
            == "TARGET_TOKEN points to SECONDARY_CODE; inspect it now."
        )
        return (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<final>883412</final>",
                            "reasoning_content": "Confirmed SECONDARY_CODE is 883412.",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 210, "completion_tokens": 15},
            },
        )

    with _local_raw_openai_stub(raw_handler) as stub:
        client = LongContextClient(
            LongContextConfig(
                base_url=stub.base_url,
                model="reasoning-model",
                native_context_tokens=80,
                top_p=0.95,
            )
        )
        res = client.complete(prompt)

        assert res.mode == "hybrid"
        assert res.content == "883412"
        assert "Confirmed SECONDARY_CODE" not in res.content
        assert res.turns == 3
        assert res.tool_calls == 2
        assert all(req["body"]["top_p"] == 0.95 for req in stub.requests)

    with pytest.raises(ValueError, match="top_p"):
        LongContextConfig(base_url="http://127.0.0.1:8000", model="m", top_p=0.0)
    with pytest.raises(ValueError, match="top_p"):
        LongContextConfig(base_url="http://127.0.0.1:8000", model="m", top_p=1.5)


def test_hybrid_preserves_inline_think_in_history_while_stripping_final_and_tools() -> None:
    filler = "Routine telemetry archive background line.\n"
    prompt = (
        "Find BEACON_KEY in CONTEXT.\n"
        + filler * 40
        + "ENTRY: BEACON_KEY = 551904\n"
        + filler * 40
    )

    def responder(turn: int, body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        if turn == 1:
            # Inline <think> mentions a fake search inside reasoning; only the real tool outside runs.
            return (
                '<think>Do not run <archive_search query="DECOY_KEY"/> yet; search BEACON_KEY.</think>\n'
                '<archive_search query="BEACON_KEY"/>',
                {"prompt_tokens": 110, "completion_tokens": 30},
            )
        if turn == 2:
            assistant_turns = [m for m in body["messages"] if m["role"] == "assistant"]
            assert len(assistant_turns) == 1
            assert "<think>Do not run" in assistant_turns[0]["content"]
            assert '<archive_search query="BEACON_KEY"/>' in assistant_turns[0]["content"]
            assert "reasoning_content" not in assistant_turns[0]
            last_user = body["messages"][-1]["content"]
            assert "DECOY_KEY" not in last_user
            assert "551904" in last_user
            return (
                "<think>Tool output confirms BEACON_KEY is 551904.</think>\n<final>551904</final>",
                {"prompt_tokens": 180, "completion_tokens": 20},
            )
        return (
            "<think>Direct inline reasoning.</think>\nClean reply",
            {"prompt_tokens": 12, "completion_tokens": 5},
        )

    with _local_openai_stub(responder) as stub:
        client = LongContextClient(
            LongContextConfig(
                base_url=stub.base_url,
                model="inline-think-model",
                native_context_tokens=80,
            )
        )
        res = client.complete(prompt)

        assert res.mode == "hybrid"
        assert res.content == "551904"
        assert "<think>" not in res.content
        assert res.turns == 2
        assert res.tool_calls == 1
        assert "top_p" not in stub.requests[0]["body"]

        # Verify _chat_completion_with_reasoning exposes inline thinking and _chat_completion stays compatible.
        content, reasoning, usage = client._chat_completion_with_reasoning(
            [{"role": "user", "content": "ping"}], max_tokens=64
        )
        assert content == "Clean reply"
        assert reasoning == "Direct inline reasoning."
        assert usage == {"prompt_tokens": 12, "completion_tokens": 5}

        compat_content, compat_usage = client._chat_completion(
            [{"role": "user", "content": "ping2"}], max_tokens=64
        )
        assert compat_content == "Clean reply"
        assert compat_usage == {"prompt_tokens": 12, "completion_tokens": 5}


def test_tool_call_xml_and_json_parsing_and_malformed_guard() -> None:
    filler = "Routine quarterly operations summary paragraph.\n"
    prompt = (
        "Compute the sum of all ITEM_VAL entries and append FINAL_TAG.\n"
        + filler * 30
        + "QUARTERLY_LEDGER: ITEM_VAL=120, ITEM_VAL=180, ITEM_VAL=150\n"
        + filler * 30
        + "METADATA: FINAL_TAG=VERIFIED\n"
        + filler * 20
    )

    def responder(turn: int, body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        last_user = body["messages"][-1]["content"]
        if turn == 1:
            return (
                '<tool_call><function=archive_search query="QUARTERLY_LEDGER"/></tool_call>',
                {"prompt_tokens": 100, "completion_tokens": 18},
            )
        if turn == 2:
            assert "ITEM_VAL=120" in last_user
            return (
                (
                    "<tool_call>\n"
                    "<function=python>\n"
                    "<parameter=code>\n"
                    "  vals = [int(x) for x in re.findall(r'ITEM_VAL=(\\d+)', CONTEXT)]\n"
                    "  if len(vals) > 0 and vals[0] < 200:\n"
                    "      print(sum(vals))\n"
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                {"prompt_tokens": 150, "completion_tokens": 42},
            )
        if turn == 3:
            assert "[REPL output]\n450" in last_user
            # Unrecognized <tool_call> must NEVER be mistaken for a final answer.
            return (
                "<tool_call><function=unknown_tool><parameter=x>1</parameter></function></tool_call>",
                {"prompt_tokens": 180, "completion_tokens": 20},
            )
        if turn == 4:
            assert "could not be parsed" in last_user
            return (
                "<tool_call><function=archive_search><parameter=query>FINAL_TAG</parameter></function></tool_call>",
                {"prompt_tokens": 210, "completion_tokens": 20},
            )
        assert "FINAL_TAG=VERIFIED" in last_user
        return "<final>450-VERIFIED</final>", {"prompt_tokens": 240, "completion_tokens": 10}

    with _local_openai_stub(responder) as stub:
        client = LongContextClient(
            LongContextConfig(
                base_url=stub.base_url,
                model="xml-tool-model",
                native_context_tokens=80,
                max_turns=8,
            )
        )
        res = client.ask(prompt, mode="hybrid")

        assert res.mode == "hybrid"
        assert res.content == "450-VERIFIED"
        assert res.answer == "450-VERIFIED"
        assert res.turns == 5
        assert res.tool_calls == 3
        assert res.python_calls == 1

    # Also verify JSON <tool_call> format executes cleanly.
    def json_responder(turn: int, body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        if turn == 1:
            return (
                '<tool_call>{"name": "python", "arguments": {"code": "print(6 * 7)"}}</tool_call>',
                {"prompt_tokens": 80, "completion_tokens": 15},
            )
        assert "[PYTHON STDOUT]\n42" in body["messages"][-1]["content"]
        return "<final>42</final>", {"prompt_tokens": 110, "completion_tokens": 6}

    with _local_openai_stub(json_responder) as stub:
        client = LongContextClient(LongContextConfig(base_url=stub.base_url, model="json-tool-model"))
        res_json = client.ask("What is 6 * 7?", mode="native_repl")
        assert res_json.mode == "native_repl"
        assert res_json.answer == "42"
        assert res_json.turns == 2
        assert res_json.python_calls == 1


def test_max_turns_final_synthesis_prevents_raw_code_and_tool_call_leak() -> None:
    filler = "Archive background ledger line.\n"
    prompt = "Calculate 350 * 2.\n" + filler * 40 + "BASE=100; DELTA=250\n" + filler * 40

    # 1) Hybrid loop exhausting max_turns=2 on a <python> block triggers one final synthesis turn.
    def hybrid_limit_responder(turn: int, body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        last_user = body["messages"][-1]["content"]
        if turn == 1:
            return "<python>print(100 + 250)</python>", {"prompt_tokens": 90, "completion_tokens": 12}
        if turn == 2:
            assert "[REPL output]\n350" in last_user
            return "<python>print(350 * 2)</python>", {"prompt_tokens": 120, "completion_tokens": 12}
        # Turn 3 is the mandatory post-limit synthesis turn.
        assert "[REPL output]\n700" in last_user
        assert "You have reached the tool limit. Do NOT output code or tool calls." in last_user
        assert "<final>...</final>" in last_user
        return "<final>700</final>", {"prompt_tokens": 160, "completion_tokens": 8}

    with _local_openai_stub(hybrid_limit_responder) as stub:
        client = LongContextClient(
            LongContextConfig(
                base_url=stub.base_url,
                model="limit-hybrid-model",
                native_context_tokens=80,
                max_turns=2,
            )
        )
        res = client.complete(prompt)
        assert res.mode == "hybrid"
        assert res.content == "700"
        assert res.answer == "700"
        assert "<python>" not in res.content
        assert res.turns == 3
        assert res.python_calls == 2
        assert res.tool_calls == 2
        assert res.prompt_tokens == 90 + 120 + 160
        assert res.completion_tokens == 12 + 12 + 8

    # 2) native_repl exhausting max_turns=1 on a <tool_call> triggers synthesis turn;
    #    even if synthesis turn appends stray <python>, raw code is stripped and never leaked.
    def native_limit_responder(turn: int, body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        last_user = body["messages"][-1]["content"]
        if turn == 1:
            return (
                "<tool_call><function=python><parameter=code>print(19 + 23)</parameter></function></tool_call>",
                {"prompt_tokens": 75, "completion_tokens": 20},
            )
        assert "[PYTHON STDOUT]\n42" in last_user
        assert "You have reached the tool limit. Do NOT output code or tool calls." in last_user
        return "42\n<python>print(42)</python>", {"prompt_tokens": 115, "completion_tokens": 14}

    with _local_openai_stub(native_limit_responder) as stub:
        client = LongContextClient(
            LongContextConfig(base_url=stub.base_url, model="limit-native-model")
        )
        res_nr = client.ask("Add 19 and 23.", mode="native_repl", max_turns=1)
        assert res_nr.mode == "native_repl"
        assert res_nr.answer == "42"
        assert "<python>" not in res_nr.answer
        assert "<tool_call>" not in res_nr.answer
        assert res_nr.turns == 2
        assert res_nr.python_calls == 1


def test_native_repl_direct_answer_and_optional_python_with_reasoning_continuity() -> None:
    full_doc_prompt = (
        "BEGIN INPUT DOCUMENTS\n\n"
        "BEGIN DOCUMENT 1:\n"
        "Quarterly Report: FirstQuarter=80.0 million (1996-03-31), SecondQuarter=100.0 million (1996-06-30).\n"
        "END DOCUMENT 1\n\n"
        "END INPUT DOCUMENTS\n\n"
        "START QUESTION\n\n"
        "What was the percentage revenue growth from FirstQuarter to SecondQuarter, and how many days elapsed?\n\n"
        "END QUESTION\n"
    )

    # (i) Immediate direct answers (plain prose and <final> tagged) succeed in 1 turn with 0 tool calls.
    replies = iter(
        [
            ("25.0% growth over 91 days.", {"prompt_tokens": 95, "completion_tokens": 9}),
            ("<final>25.0% over 91 days</final>", {"prompt_tokens": 95, "completion_tokens": 11}),
        ]
    )

    def direct_responder(_turn: int, _body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        return next(replies)

    with _local_openai_stub(direct_responder) as stub:
        client = LongContextClient(LongContextConfig(base_url=stub.base_url, model="native-direct"))
        res_plain = client.ask(full_doc_prompt, mode="native_repl")
        assert res_plain.mode == "native_repl"
        assert res_plain.turns == 1
        assert res_plain.python_calls == 0
        assert res_plain.tool_calls == 0
        assert res_plain.content == "25.0% growth over 91 days."
        assert res_plain.answer == "25.0% growth over 91 days."
        assert res_plain.prompt_tokens == 95
        assert res_plain.completion_tokens == 9
        # Full verbatim document + question must be sent on Turn 1.
        req0_msgs = stub.requests[0]["body"]["messages"]
        assert req0_msgs[0]["role"] == "system"
        assert "CONTEXT" in req0_msgs[0]["content"]
        assert "<final>" in req0_msgs[0]["content"]
        assert req0_msgs[1]["role"] == "user"
        assert req0_msgs[1]["content"] == full_doc_prompt

        res_tagged = client.ask(full_doc_prompt, mode="native_repl")
        assert res_tagged.mode == "native_repl"
        assert res_tagged.turns == 1
        assert res_tagged.python_calls == 0
        assert res_tagged.answer == "25.0% over 91 days"
        assert "<final>" not in res_tagged.answer

    # (ii) Optional Python arithmetic + date diff executes against CONTEXT, preserves reasoning_content,
    #      and returns verified final answer in 2 turns.
    def repl_raw_handler(req_idx: int, body: dict[str, Any]) -> tuple[int, Any]:
        if req_idx == 1:
            return (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "Compute exact FirstQuarter->SecondQuarter growth and calendar day span in Python.",
                                "content": (
                                    "```python\n"
                                    "import re\n"
                                    "from datetime import date\n"
                                    "nums = [float(x) for x in re.findall(r'(?:First|Second)Quarter=([0-9.]+)', CONTEXT)]\n"
                                    "pct = (nums[1] - nums[0]) / nums[0] * 100\n"
                                    "days = (date(1996, 6, 30) - date(1996, 3, 31)).days\n"
                                    "print(f'{pct:.1f}% over {days} days')\n"
                                    "```"
                                ),
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 110, "completion_tokens": 55},
                },
            )
        assistant_turns = [m for m in body["messages"] if m["role"] == "assistant"]
        assert len(assistant_turns) == 1
        assert (
            assistant_turns[0]["reasoning_content"]
            == "Compute exact FirstQuarter->SecondQuarter growth and calendar day span in Python."
        )
        last_user = body["messages"][-1]["content"]
        assert "[PYTHON STDOUT]" in last_user
        assert "25.0% over 91 days" in last_user
        return (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Python confirmed 25.0% over 91 days.",
                            "content": "<final>25.0% over 91 days</final>",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 190, "completion_tokens": 18},
            },
        )

    with _local_raw_openai_stub(repl_raw_handler) as stub:
        client = LongContextClient(LongContextConfig(base_url=stub.base_url, model="native-repl-model"))
        res_repl = client.ask(full_doc_prompt, mode="native_repl")

        assert res_repl.mode == "native_repl"
        assert res_repl.turns == 2
        assert res_repl.python_calls == 1
        assert res_repl.tool_calls == 1
        assert res_repl.content == "25.0% over 91 days"
        assert res_repl.answer == "25.0% over 91 days"
        assert res_repl.prompt_tokens == 110 + 190
        assert res_repl.completion_tokens == 55 + 18

        # Backward-compatible force_hybrid parameter and validation checks on ask().
        with pytest.raises(ValueError, match="Unsupported mode"):
            client.ask("hi", mode="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="force_hybrid"):
            client.ask("hi", mode="direct", force_hybrid=True)

    # Verify force_hybrid=True forces hybrid mode even for short prompts.
    def force_hybrid_responder(turn: int, _body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        if turn == 1:
            return '<archive_search query="NEEDLE"/>', {"prompt_tokens": 60, "completion_tokens": 10}
        return "<final>FOUND</final>", {"prompt_tokens": 80, "completion_tokens": 6}

    with _local_openai_stub(force_hybrid_responder) as stub:
        client = LongContextClient(
            LongContextConfig(
                base_url=stub.base_url,
                model="force-hybrid-model",
                native_context_tokens=100_000,
            )
        )
        res_fh = client.ask("Short doc containing NEEDLE=FOUND.", force_hybrid=True)
        assert res_fh.mode == "hybrid"
        assert res_fh.answer == "FOUND"
        assert res_fh.tool_calls == 1
        assert res_fh.python_calls == 0


def test_sandbox_blocks_calendar_functools_type_escapes_and_supports_datetime() -> None:
    # Security regressions: exact PoCs for calendar.global_enum, functools.update_wrapper,
    # 3-arg type(type(1)) class factory, time.sleep, _strptime leak, and __builtins__ mutation.
    escape_payloads = (
        "import calendar\nprint(calendar.global_enum)",
        "from calendar import global_enum\nprint(global_enum)",
        "import calendar\nprint(calendar.different_locale)",
        "import functools, calendar\n"
        "def f(): pass\n"
        "functools.update_wrapper(f, calendar.isleap, assigned=(), updated=('__globals__',))\n"
        "print(f)",
        "from functools import wraps\nprint(wraps)",
        "print(type(type(1))('Evil', (object,), {}))",
        "import collections.abc\nprint(type(collections.abc.Mapping)('Evil', (object,), {}))",
        "print(type('Evil', (object,), {}))",
        "import time\ntime.sleep(0.1)",
        "import time\ntime.tzset()",
        "from _strptime import _strptime_datetime\nprint(_strptime_datetime)",
        "import _strptime\nprint(_strptime._strptime_datetime)",
        "dict.update(__builtins__, {'open': lambda *a: None})",
        "__builtins__.open = lambda *a: None",
    )
    for payload in escape_payloads:
        out = exec_sandboxed_python(payload, "ctx")
        assert "ERROR:" in out, f"expected escape payload to fail: {payload!r} -> {out!r}"

    # Verify datetime.strptime, strftime, f-string format, date.today(), calendar, and type checks work.
    dt_out = exec_sandboxed_python(
        (
            "from datetime import date, datetime\n"
            "import calendar, functools\n"
            "dt = datetime.strptime('1996-06-30', '%Y-%m-%d')\n"
            "d = dt.date()\n"
            "print(d.strftime('%Y-%m-%d'), f'{d:%Y-%m-%d}', date.today().year >= 1996, "
            "calendar.isleap(1996), functools.reduce(lambda a, b: a + b, [1, 2, 3]), "
            "type(1) is int, isinstance(int, type), isinstance(1, type))\n"
        ),
        "ctx",
    )
    assert dt_out == "1996-06-30 1996-06-30 True True 6 True True False"


def test_extract_tool_calls_nested_literals_inline_prose_and_empty_search() -> None:
    doc = "Logs: <tool_call>alpha</tool_call> and <tool_call>beta</tool_call>."

    # 1) Python block containing <tool_call> regex literal must execute intact (not dropped).
    def nested_responder(turn: int, body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        if turn == 1:
            return (
                '```python\nprint(re.findall(r"<tool_call>(.*?)</tool_call>", CONTEXT))\n```',
                {"prompt_tokens": 60, "completion_tokens": 25},
            )
        last_user = body["messages"][-1]["content"]
        assert "[PYTHON STDOUT]" in last_user
        assert "['alpha', 'beta']" in last_user
        return "<final>alpha, beta</final>", {"prompt_tokens": 90, "completion_tokens": 8}

    with _local_openai_stub(nested_responder) as stub:
        client = LongContextClient(LongContextConfig(base_url=stub.base_url, model="nested-model"))
        res = client.ask(doc, mode="native_repl")
        assert res.turns == 2
        assert res.python_calls == 1
        assert res.answer == "alpha, beta"

    # 2) Inline prose mentioning ```python``` without newline is NOT treated as raw tool markup.
    def inline_prose_responder(_turn: int, _body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        return "No ```python``` needed; revenue is $14.2M", {
            "prompt_tokens": 40,
            "completion_tokens": 12,
        }

    with _local_openai_stub(inline_prose_responder) as stub:
        client = LongContextClient(LongContextConfig(base_url=stub.base_url, model="prose-model"))
        res_prose = client.ask("What is revenue?", mode="native_repl")
        assert res_prose.turns == 1
        assert res_prose.python_calls == 0
        assert res_prose.answer == "No ```python``` needed; revenue is $14.2M"

    # 3) Empty/malformed <archive_search query=""/> or <archive_search/> strips cleanly without
    #    wiping valid text that follows it during post-limit synthesis.
    def empty_search_responder(turn: int, _body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        if turn == 1:
            return "<python>print(14.2)</python>", {"prompt_tokens": 40, "completion_tokens": 10}
        return '<archive_search query=""/> <archive_search/> Revenue is $14.2M', {
            "prompt_tokens": 60,
            "completion_tokens": 14,
        }

    with _local_openai_stub(empty_search_responder) as stub:
        client = LongContextClient(LongContextConfig(base_url=stub.base_url, model="empty-search"))
        res_clean = client.ask("What is revenue?", mode="native_repl", max_turns=1)
        assert res_clean.turns == 2
        assert res_clean.answer == "Revenue is $14.2M"


def test_cli_native_repl_respects_explicit_max_turns_above_four(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def multi_turn_responder(turn: int, _body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        if turn < 6:
            return f"<python>print({turn})</python>", {"prompt_tokens": 30, "completion_tokens": 10}
        return "<final>done-on-turn-6</final>", {"prompt_tokens": 50, "completion_tokens": 8}

    with _local_openai_stub(multi_turn_responder) as stub:
        rc = main(
            [
                "--base-url",
                stub.base_url,
                "--model",
                "cli-native-repl",
                "--prompt",
                "Run 5 steps then answer.",
                "--force-mode",
                "native_repl",
                "--max-turns",
                "6",
                "--json",
            ]
        )
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["mode"] == "native_repl"
    assert parsed["turns"] == 6
    assert parsed["python_calls"] == 5
    assert parsed["content"] == "done-on-turn-6"


def test_long_context_config_presets_overrides_and_routing() -> None:
    assert LongContextConfig.preset_names() == ("direct", "native_repl", "hybrid")
    assert tuple(LONG_CONTEXT_PRESETS) == LongContextConfig.preset_names()

    cfg_direct = LongContextConfig.preset("direct", base_url="http://127.0.0.1:8000", model="m")
    assert cfg_direct.mode == "direct"
    assert cfg_direct.max_turns == 1

    cfg_repl = LongContextConfig.preset("native_repl", "http://127.0.0.1:8000", "m")
    assert cfg_repl.mode == "native_repl"
    assert cfg_repl.max_turns == 4

    cfg_hybrid = LongContextConfig.preset(
        "hybrid", base_url="http://127.0.0.1:8000", model="m", max_turns=10, temperature=0.2
    )
    assert cfg_hybrid.mode == "hybrid"
    assert cfg_hybrid.max_turns == 10
    assert cfg_hybrid.temperature == pytest.approx(0.2)
    assert LONG_CONTEXT_PRESETS["hybrid"]["max_turns"] == 8

    # Preset registry (outer and inner mappings) must be immutable.
    with pytest.raises(TypeError):
        LONG_CONTEXT_PRESETS["custom"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        LONG_CONTEXT_PRESETS["hybrid"]["max_turns"] = 99  # type: ignore[index]

    # Validation errors on unknown preset, unknown override, missing required args, invalid mode.
    with pytest.raises(ValueError, match="direct.*native_repl.*hybrid"):
        LongContextConfig.preset("unknown_preset")
    with pytest.raises(ValueError, match="Unknown LongContextConfig preset"):
        LongContextConfig.preset("")
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        LongContextConfig.preset("direct", base_url="http://127.0.0.1:8000", model="m", bogus=1)
    with pytest.raises(TypeError, match="missing required argument"):
        LongContextConfig.preset("direct")
    with pytest.raises(ValueError, match="Unsupported mode"):
        LongContextConfig(base_url="http://127.0.0.1:8000", model="m", mode="bad")  # type: ignore[arg-type]

    # End-to-end preset routing: direct stays direct over native_context_tokens; hybrid stays
    # hybrid on short prompts; native_repl honors overridden max_turns > 4.
    def direct_responder(_turn: int, _body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        return "single-pass", {"prompt_tokens": 20, "completion_tokens": 4}

    with _local_openai_stub(direct_responder) as stub:
        client = LongContextClient(
            LongContextConfig.preset(
                "direct", base_url=stub.base_url, model="m-direct", native_context_tokens=10
            )
        )
        res = client.complete("word " * 200)
        assert res.mode == "direct"
        assert res.turns == 1
        assert res.tool_calls == 0
        assert res.answer == "single-pass"

    def hybrid_responder(turn: int, _body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        if turn == 1:
            return '<archive_search query="CODE"/>', {"prompt_tokens": 30, "completion_tokens": 8}
        return "<final>991</final>", {"prompt_tokens": 45, "completion_tokens": 5}

    with _local_openai_stub(hybrid_responder) as stub:
        client = LongContextClient(
            LongContextConfig.preset(
                "hybrid", base_url=stub.base_url, model="m-hybrid", native_context_tokens=100_000
            )
        )
        res = client.ask("Tiny doc with CODE=991.", question="What is CODE?")
        assert res.mode == "hybrid"
        assert res.tool_calls == 1
        assert res.answer == "991"

    # Explicit mode="auto" on ask() and force_mode="auto" on complete() override a hybrid preset
    # and route a short prompt through the direct single-pass path.
    with _local_openai_stub(direct_responder) as stub:
        hybrid_cfg = LongContextConfig.preset(
            "hybrid", base_url=stub.base_url, model="m-hybrid-auto", native_context_tokens=100_000
        )
        client = LongContextClient(hybrid_cfg)

        res_auto_ask = client.ask("Tiny short doc.", question="Reply?", mode="auto")
        assert res_auto_ask.mode == "direct"
        assert res_auto_ask.turns == 1
        assert res_auto_ask.tool_calls == 0
        assert res_auto_ask.answer == "single-pass"

        res_auto_complete = client.complete("Tiny short doc.", force_mode="auto")
        assert res_auto_complete.mode == "direct"
        assert res_auto_complete.turns == 1
        assert res_auto_complete.tool_calls == 0
        assert res_auto_complete.answer == "single-pass"

    def repl_turns_responder(turn: int, _body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        if turn < 6:
            return f"<python>print({turn})</python>", {"prompt_tokens": 25, "completion_tokens": 8}
        return "<final>turn-6-ok</final>", {"prompt_tokens": 40, "completion_tokens": 6}

    with _local_openai_stub(repl_turns_responder) as stub:
        client = LongContextClient(
            LongContextConfig.preset(
                "native_repl", base_url=stub.base_url, model="m-repl", max_turns=6
            )
        )
        res = client.ask("Run 5 Python turns then finalize.")
        assert res.mode == "native_repl"
        assert res.turns == 6
        assert res.python_calls == 5
        assert res.answer == "turn-6-ok"


def test_separate_context_text_preserves_prompt_across_hybrid_direct_and_native_repl() -> None:
    """Passing prompt and context_text separately must never drop the task/question or context."""
    huge_doc = ("Background archival record alpha beta gamma.\n" * 600) + "VAULT_SECRET=774411\n" + (
        "Trailing appendix ledger line.\n" * 400
    )
    question = "What is the exact VAULT_SECRET value?"

    # 1. Auto/hybrid mode: auto-routing counts context_text tokens, includes TASK/QUESTION in Turn 1,
    #    and loads context_text into CONTEXT for archive_search.
    def hybrid_responder(turn: int, body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        if turn == 1:
            user_msg = body["messages"][1]["content"]
            assert question in user_msg, f"prompt dropped from hybrid Turn 1: {user_msg}"
            assert "VAULT_SECRET=774411" not in user_msg
            return '<archive_search query="VAULT_SECRET"/>', {"prompt_tokens": 120, "completion_tokens": 12}
        tool_out = body["messages"][-1]["content"]
        assert "VAULT_SECRET=774411" in tool_out
        return "<final>774411</final>", {"prompt_tokens": 180, "completion_tokens": 8}

    with _local_openai_stub(hybrid_responder) as stub:
        client = LongContextClient(
            LongContextConfig(
                base_url=stub.base_url,
                model="test-separate-ctx",
                native_context_tokens=500,
                max_turns=3,
            )
        )
        res = client.complete(question, context_text=huge_doc)
        assert res.mode == "hybrid"
        assert res.answer == "774411"
        assert res.tool_calls == 1
        assert res.estimated_input_tokens > 500

    # 2. Combined prompt + doc-only context_text: extracts only the task suffix without duplicating doc.
    combined = f"{huge_doc}\n\nQuestion: {question}"
    with _local_openai_stub(hybrid_responder) as stub:
        client = LongContextClient(
            LongContextConfig(
                base_url=stub.base_url,
                model="test-combined-ctx",
                native_context_tokens=500,
                max_turns=3,
            )
        )
        res = client.complete(combined, context_text=huge_doc)
        assert res.mode == "hybrid"
        assert res.answer == "774411"

    # 3. Direct & native_repl modes also preserve both separate context_text and prompt.
    short_doc = "Project memo: CODEWORD=8822."
    seen_direct: list[str] = []

    def direct_responder(_turn: int, body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        seen_direct.append(body["messages"][-1]["content"])
        return "8822", {"prompt_tokens": 20, "completion_tokens": 4}

    with _local_openai_stub(direct_responder) as stub:
        client = LongContextClient(
            LongContextConfig(base_url=stub.base_url, model="test-direct-ctx", native_context_tokens=10_000)
        )
        res_d = client.complete("What is CODEWORD?", context_text=short_doc)
        assert res_d.mode == "direct"
        assert short_doc in seen_direct[-1] and "What is CODEWORD?" in seen_direct[-1]

        res_r = client.complete("What is CODEWORD?", force_mode="native_repl", context_text=short_doc)
        assert res_r.mode == "native_repl"
        assert short_doc in seen_direct[-1] and "What is CODEWORD?" in seen_direct[-1]


def test_per_turn_tool_call_cap_enforced_in_hybrid_and_native_repl() -> None:
    """A single assistant turn emitting 20 tool calls executes only max_tool_calls_per_turn and appends cap notice."""
    for bad_cap in (0, -3, True, False):
        with pytest.raises(ValueError, match="max_tool_calls_per_turn"):
            LongContextConfig(
                base_url="http://127.0.0.1:8000",
                model="cap-test",
                max_tool_calls_per_turn=bad_cap,  # type: ignore[arg-type]
            )

    doc_lines = [f"ENTRY TERM_{i:02d} = VAL_{i:02d}" for i in range(20)]
    doc = ("Background archival filler line.\n" * 60) + "\n".join(doc_lines) + "\n"
    burst_calls = "\n".join(f'<archive_search query="TERM_{i:02d}"/>' for i in range(20))

    seen_feedback_hybrid: list[str] = []

    def hybrid_responder(turn: int, body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        if turn == 1:
            return burst_calls, {"prompt_tokens": 100, "completion_tokens": 80}
        feedback = body["messages"][-1]["content"]
        seen_feedback_hybrid.append(feedback)
        return "<final>VAL_00</final>", {"prompt_tokens": 200, "completion_tokens": 10}

    with _local_openai_stub(hybrid_responder) as stub:
        # Default max_tool_calls_per_turn=16
        client = LongContextClient(
            LongContextConfig(
                base_url=stub.base_url,
                model="cap-hybrid",
                native_context_tokens=50,
            )
        )
        assert client.config.max_tool_calls_per_turn == 16
        res = client.complete(doc)

        assert res.mode == "hybrid"
        assert res.answer == "VAL_00"
        assert res.turns == 2
        assert res.tool_calls == 16
        assert len(seen_feedback_hybrid) == 1
        fb = seen_feedback_hybrid[0]
        assert "[Tool cap: executed first 16 of 20 tool calls in this turn]" in fb
        for i in range(16):
            assert f"query='TERM_{i:02d}'" in fb
        for i in range(16, 20):
            assert f"query='TERM_{i:02d}'" not in fb

    # Custom cap in native_repl mode (e.g. cap=3 over 20 calls)
    seen_feedback_repl: list[str] = []

    def repl_responder(turn: int, body: dict[str, Any]) -> tuple[str, dict[str, int]]:
        if turn == 1:
            return burst_calls, {"prompt_tokens": 100, "completion_tokens": 80}
        feedback = body["messages"][-1]["content"]
        seen_feedback_repl.append(feedback)
        return "<final>VAL_02</final>", {"prompt_tokens": 180, "completion_tokens": 10}

    with _local_openai_stub(repl_responder) as stub:
        client = LongContextClient(
            LongContextConfig(
                base_url=stub.base_url,
                model="cap-repl",
                mode="native_repl",
                max_tool_calls_per_turn=3,
            )
        )
        res_repl = client.complete(doc)

        assert res_repl.mode == "native_repl"
        assert res_repl.answer == "VAL_02"
        assert res_repl.turns == 2
        assert res_repl.tool_calls == 3
        assert len(seen_feedback_repl) == 1
        fb_repl = seen_feedback_repl[0]
        assert "[Tool cap: executed first 3 of 20 tool calls in this turn]" in fb_repl
        for i in range(3):
            assert f"query='TERM_{i:02d}'" in fb_repl
        for i in range(3, 20):
            assert f"query='TERM_{i:02d}'" not in fb_repl




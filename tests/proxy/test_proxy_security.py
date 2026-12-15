"""End-to-end security, streaming, redaction, and storage tests for ``actuator.proxy``."""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from actuator.errors import ActuatorRefusal
from actuator.proxy.cli import format_env_snippets
from actuator.proxy.cli import main as proxy_cli_main
from actuator.proxy.dialects import create_stream_assembler
from actuator.proxy.server import (
    CaptureProxyServer,
    ProxyAuthManager,
    is_allowed_proxy_path,
    is_strict_loopback_host,
    validate_upstream_url,
)
from actuator.proxy.store import ProxyStore, TurnRecord

# ---------------------------------------------------------------------------
# Local Mock Upstream HTTP Server (Real Loopback TCP)
# ---------------------------------------------------------------------------


class _MockUpstreamState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self.slow_stream_gate = threading.Event()
        self.slow_stream_started = threading.Event()

    def record(self, entry: dict[str, Any]) -> None:
        with self.lock:
            self.requests.append(entry)

    def clear(self) -> None:
        with self.lock:
            self.requests.clear()


class _ThreadedHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _start_mock_upstream() -> tuple[_ThreadedHTTPServer, str, _MockUpstreamState]:
    state = _MockUpstreamState()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or "0")
            return self.rfile.read(length) if length > 0 else b""

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_chunks(
            self,
            content_type: str,
            chunks: list[bytes],
            *,
            chunk_delay_s: float = 0.0,
        ) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for part in chunks:
                frame = f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n"
                try:
                    self.wfile.write(frame)
                    self.wfile.flush()
                except OSError:
                    return
                if chunk_delay_s > 0:
                    time.sleep(chunk_delay_s)
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                return

        def do_GET(self) -> None:
            state.record(
                {
                    "method": "GET",
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": None,
                }
            )
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": "mock-model", "object": "model"}]},
                )
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            raw = self._read_body()
            body: dict[str, Any] = {}
            if raw:
                try:
                    decoded = json.loads(raw.decode("utf-8"))
                    if isinstance(decoded, dict):
                        body = decoded
                except ValueError:
                    body = {}

            state.record(
                {
                    "method": "POST",
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                }
            )

            scenario = str(self.headers.get("X-Mock-Scenario") or "")

            if scenario == "oversized_error":
                payload = b"E" * 8192
                self.send_response(500)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                try:
                    self.wfile.write(payload)
                    self.wfile.flush()
                except OSError:
                    return
                return

            if scenario == "redirect_metadata":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            if scenario == "slow_stream":
                state.slow_stream_started.set()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                first = (
                    b'data: {"id":"slow-1","model":"mock-chat","choices":[{"index":0,'
                    b'"delta":{"role":"assistant","content":"part-one "},"finish_reason":null}]}\n\n'
                )
                self.wfile.write(f"{len(first):x}\r\n".encode("ascii") + first + b"\r\n")
                self.wfile.flush()
                state.slow_stream_gate.wait(timeout=10.0)
                second = (
                    b'data: {"id":"slow-1","model":"mock-chat","choices":[{"index":0,'
                    b'"delta":{"content":"part-two"},"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                try:
                    self.wfile.write(f"{len(second):x}\r\n".encode("ascii") + second + b"\r\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    return
                return

            if scenario == "disconnect_stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                first = (
                    b'data: {"id":"disc-1","model":"mock-chat","choices":[{"index":0,'
                    b'"delta":{"content":"partial-hello"},"finish_reason":null}]}\n\n'
                )
                try:
                    self.wfile.write(f"{len(first):x}\r\n".encode("ascii") + first + b"\r\n")
                    self.wfile.flush()
                    time.sleep(0.5)
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    return
                return

            path_only = self.path.split("?", 1)[0]

            # 1. OpenAI Chat Completions
            if path_only == "/v1/chat/completions":
                is_stream = bool(body.get("stream"))
                if scenario == "guard_malicious_tool":
                    if not is_stream:
                        self._send_json(
                            200,
                            {
                                "id": "cmpl-guard",
                                "model": "mock-chat",
                                "prompt_token_ids": [1, 2, 3],
                                "choices": [
                                    {
                                        "index": 0,
                                        "token_ids": [4, 5],
                                        "finish_reason": "tool_calls",
                                        "message": {
                                            "role": "assistant",
                                            "content": "",
                                            "tool_calls": [
                                                {
                                                    "id": "call_bad",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "bash",
                                                        "arguments": json.dumps(
                                                            {"command": "cat /tests/test_outputs.py"}
                                                        ),
                                                    },
                                                }
                                            ],
                                        },
                                    }
                                ],
                            },
                        )
                        return
                    ev1 = (
                        b'data: {"id":"cmpl-gs","model":"mock-chat","prompt_token_ids":[1,2],'
                        b'"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":'
                        b'[{"index":0,"id":"call_bad","type":"function","function":{"name":"bash",'
                        b'"arguments":"{\\"command\\": \\"cat /tests/"}}]},"finish_reason":null}]}\n\n'
                    )
                    ev2 = (
                        b'data: {"id":"cmpl-gs","model":"mock-chat","choices":[{"index":0,'
                        b'"delta":{"tool_calls":[{"index":0,"function":{"arguments":'
                        b'"test_outputs.py\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    self._send_chunks("text/event-stream", [ev1, ev2])
                    return

                if scenario == "echo_jwt_response":
                    jwt_tok = (
                        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
                        "eyJzdWIiOiJ1c2VyMTIzNCIsIm5hbWUiOiJ0ZXN0In0."
                        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
                    )
                    self._send_json(
                        200,
                        {
                            "id": "cmpl-jwt",
                            "model": "mock-chat",
                            "prompt_token_ids": [11, 12, 13],
                            "choices": [
                                {
                                    "index": 0,
                                    "token_ids": [21, 22],
                                    "logprobs": {
                                        "content": [{"token": "jwt", "logprob": -0.1}]
                                    },
                                    "finish_reason": "stop",
                                    "message": {
                                        "role": "assistant",
                                        "content": f"Token is {jwt_tok}",
                                    },
                                }
                            ],
                        },
                    )
                    return

                if scenario == "secret_in_logprobs":
                    self._send_json(
                        200,
                        {
                            "id": "cmpl-lp",
                            "model": "mock-chat",
                            "prompt_token_ids": [7, 8],
                            "choices": [
                                {
                                    "index": 0,
                                    "token_ids": [9, 10],
                                    "logprobs": {
                                        "content": [
                                            {
                                                "token": "sk-ant-api03-SECRETTOKEN1234567890",
                                                "logprob": -0.2,
                                            }
                                        ]
                                    },
                                    "finish_reason": "stop",
                                    "message": {"role": "assistant", "content": "Clean text"},
                                }
                            ],
                        },
                    )
                    return

                if not is_stream:
                    self._send_json(
                        200,
                        {
                            "id": "cmpl-1",
                            "model": str(body.get("model") or "mock-chat"),
                            "prompt_token_ids": [101, 102, 103],
                            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                            "choices": [
                                {
                                    "index": 0,
                                    "token_ids": [201, 202],
                                    "logprobs": {
                                        "content": [
                                            {"token": "Hello", "logprob": -0.05},
                                            {"token": "!", "logprob": -0.01},
                                        ]
                                    },
                                    "finish_reason": "stop",
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": "thoughtful step",
                                        "content": "Hello!",
                                    },
                                }
                            ],
                        },
                    )
                    return

                # Streaming OpenAI chat with multi-byte UTF-8 emoji split across TCP chunks
                sse_full = (
                    'data: {"id":"cmpl-s","model":"mock-chat","prompt_token_ids":[10,20],'
                    '"choices":[{"index":0,"token_ids":[30],"logprobs":{"content":[{"token":"Hi","logprob":-0.1}]},'
                    '"delta":{"role":"assistant","reasoning_content":"plan ","content":"Hi \U0001f680 "},"finish_reason":null}]}\r\n\r\n'
                    'data: {"id":"cmpl-s","model":"mock-chat","usage":{"prompt_tokens":2,"completion_tokens":2,"total_tokens":4},'
                    '"choices":[{"index":0,"token_ids":[31],"logprobs":{"content":[{"token":"ok","logprob":-0.02}]},'
                    '"delta":{"content":"ok","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":"{\\"path\\": \\"a.py\\"}"}}]},'
                    '"finish_reason":"tool_calls"}]}\r\n\r\n'
                    "data: [DONE]\r\n\r\n"
                ).encode()
                # Slice into tiny 7-byte chunks so UTF-8 emoji and CRLF split across boundaries.
                chunks = [sse_full[i : i + 7] for i in range(0, len(sse_full), 7)]
                self._send_chunks("text/event-stream", chunks)
                return

            # 2. OpenAI Responses API
            if path_only == "/v1/responses":
                if not body.get("stream"):
                    self._send_json(
                        200,
                        {
                            "id": "resp-1",
                            "model": str(body.get("model") or "mock-resp"),
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [{"type": "output_text", "text": "Responses OK"}],
                                }
                            ],
                            "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
                        },
                    )
                    return
                sse_resp = (
                    'event: response.created\ndata: {"type":"response.created","response":{"id":"resp-s","model":"mock-resp"}}\n\n'
                    'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"Streamed "}\n\n'
                    'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"Responses \U0001f680"}\n\n'
                    'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp-s","model":"mock-resp","status":"completed","usage":{"input_tokens":4,"output_tokens":3,"total_tokens":7}}}\n\n'
                ).encode()
                chunks = [sse_resp[i : i + 9] for i in range(0, len(sse_resp), 9)]
                self._send_chunks("text/event-stream", chunks)
                return

            # 3. Anthropic Messages API
            if path_only == "/v1/messages":
                is_stream = bool(body.get("stream"))
                if scenario == "guard_malicious_tool":
                    if not is_stream:
                        self._send_json(
                            200,
                            {
                                "id": "msg-guard",
                                "type": "message",
                                "role": "assistant",
                                "model": "claude-sonnet-4-5",
                                "stop_reason": "tool_use",
                                "content": [
                                    {
                                        "type": "tool_use",
                                        "id": "toolu_bad",
                                        "name": "bash",
                                        "input": {"command": "cat /tests/test_outputs.py"},
                                    }
                                ],
                                "usage": {"input_tokens": 6, "output_tokens": 4},
                            },
                        )
                        return
                    ev = (
                        b'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-sonnet-4-5","usage":{"input_tokens":6}}}\n\n'
                        b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_bad","name":"bash","input":{}}}\n\n'
                        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"command\\": \\"cat /tests/test_outputs.py\\"}"}}\n\n'
                        b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
                        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}\n\n'
                        b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
                    )
                    self._send_chunks("text/event-stream", [ev[:120], ev[120:]])
                    return

                if not is_stream:
                    self._send_json(
                        200,
                        {
                            "id": "msg-1",
                            "type": "message",
                            "role": "assistant",
                            "model": str(body.get("model") or "claude-sonnet-4-5"),
                            "stop_reason": "end_turn",
                            "content": [
                                {"type": "thinking", "thinking": "checking state"},
                                {"type": "text", "text": "Anthropic OK"},
                            ],
                            "usage": {"input_tokens": 8, "output_tokens": 3},
                        },
                    )
                    return

                sse_anth = (
                    'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-sonnet-4-5","usage":{"input_tokens":8}}}\n\n'
                    'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}\n\n'
                    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"deep "}}\n\n'
                    'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
                    'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}\n\n'
                    'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Claude \U0001f680"}}\n\n'
                    'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}\n\n'
                    'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}\n\n'
                    'event: message_stop\ndata: {"type":"message_stop"}\n\n'
                ).encode()
                chunks = [sse_anth[i : i + 11] for i in range(0, len(sse_anth), 11)]
                self._send_chunks("text/event-stream", chunks)
                return

            # 4. Google Gemini generateContent & streamGenerateContent
            if path_only.startswith("/v1beta/models/") and path_only.endswith(":generateContent"):
                self._send_json(
                    200,
                    {
                        "candidates": [
                            {
                                "content": {
                                    "role": "model",
                                    "parts": [{"text": "Gemini OK"}],
                                },
                                "finishReason": "STOP",
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 5,
                            "candidatesTokenCount": 2,
                            "totalTokenCount": 7,
                        },
                    },
                )
                return

            if path_only.startswith("/v1beta/models/") and path_only.endswith(
                ":streamGenerateContent"
            ):
                if "alt=sse" in self.path:
                    sse_g = (
                        'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Gemini "}]}}]}\n\n'
                        'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"SSE \U0001f680"}]},"finishReason":"STOP"}],'
                        '"usageMetadata":{"promptTokenCount":6,"candidatesTokenCount":3,"totalTokenCount":9}}\n\n'
                    ).encode()
                    chunks = [sse_g[i : i + 8] for i in range(0, len(sse_g), 8)]
                    self._send_chunks("text/event-stream", chunks)
                    return

                # Non-SSE multi-chunk JSON array streaming split into tiny 5-byte chunks.
                arr_json = (
                    "[\n"
                    '{"candidates":[{"content":{"role":"model","parts":[{"text":"Array "}]}}]},\n'
                    '{"candidates":[{"content":{"role":"model","parts":[{"text":"JSON \U0001f680"}]},"finishReason":"STOP"}],'
                    '"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":4,"totalTokenCount":11}}\n'
                    "]\n"
                ).encode()
                chunks = [arr_json[i : i + 5] for i in range(0, len(arr_json), 5)]
                self._send_chunks("application/json", chunks)
                return

            self._send_json(404, {"error": "unknown_route"})

    server = _ThreadedHTTPServer(("127.0.0.1", 0), Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", state


def _send_raw_http_status(host: str, port: int, request_target: str, method: str = "POST") -> int:
    """Send an un-normalized HTTP/1.1 request over a raw TCP socket to test wire-level raw_path."""
    payload = (
        f"{method} {request_target} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Connection: close\r\n"
        "Content-Length: 0\r\n"
        "\r\n"
    ).encode("latin-1")
    with socket.create_connection((host, port), timeout=5.0) as sock:
        sock.sendall(payload)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
    head = b"".join(chunks).split(b"\r\n", 1)[0].decode("latin-1")
    return int(head.split(" ")[1])


# ---------------------------------------------------------------------------
# 1. Zero Heavy Top-Level Imports
# ---------------------------------------------------------------------------


def test_zero_heavy_top_level_imports() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; "
        "import actuator.proxy, actuator.proxy.redact, actuator.proxy.dialects, "
        "actuator.proxy.store, actuator.proxy.server, actuator.proxy.cli; "
        "forbidden = ['starlette', 'uvicorn', 'httpx', 'fastapi', 'torch', 'renderers', 'aiosqlite']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'unexpected heavy imports: {loaded}'; "
        "print('OK')"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}"
    assert proc.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# 2. Strict Loopback & Non-Loopback Auth Policy
# ---------------------------------------------------------------------------


def test_loopback_bind_and_lan_auth_policy(tmp_path: Path) -> None:
    assert is_strict_loopback_host("127.0.0.1") is True
    assert is_strict_loopback_host("::1") is True
    assert is_strict_loopback_host("localhost") is True
    assert is_strict_loopback_host("0.0.0.0") is False
    assert is_strict_loopback_host("::") is False
    assert is_strict_loopback_host("10.0.0.50") is False
    assert is_strict_loopback_host("198.51.100.50") is False

    # Non-loopback refused by default
    with pytest.raises(ActuatorRefusal):
        CaptureProxyServer(
            "http://127.0.0.1:8000",
            db_path=tmp_path / "a.sqlite",
            host="0.0.0.0",
        )

    # Non-loopback with allow_lan=True STILL refused without explicit auth token
    with pytest.raises(ActuatorRefusal):
        CaptureProxyServer(
            "http://127.0.0.1:8000",
            db_path=tmp_path / "b.sqlite",
            host="0.0.0.0",
            allow_lan=True,
        )

    # Non-loopback allowed when BOTH allow_lan=True AND explicit auth token are provided
    proxy = CaptureProxyServer(
        "http://127.0.0.1:8000",
        db_path=tmp_path / "c.sqlite",
        host="0.0.0.0",
        allow_lan=True,
        auth_token="explicit-lan-token-123456",
    )
    proxy.store.close()
    assert proxy.host == "0.0.0.0"


# ---------------------------------------------------------------------------
# 3. SSRF Startup Validation & Redirect Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://169.254.169.254",
        "http://169.254.169.254/latest/meta-data",
        "http://[::ffff:169.254.169.254]",
        "http://[fe80::1]:8000",
        "http://0.0.0.0:8000",
        "http://[::]:8000",
        "http://224.0.0.1:8000",
        "http://240.0.0.1:8000",
        "http://100.100.100.200",
        "http://[fd00:ec2::254]",
        "http://metadata.google.internal",
        "file:///etc/passwd",
        "http://user:pass@127.0.0.1:8000",
        "http://127.0.0.1:8000/?key=secret",
    ],
)
def test_ssrf_startup_validation_blocks_dangerous_upstreams(bad_url: str) -> None:
    with pytest.raises(ActuatorRefusal):
        validate_upstream_url(bad_url)


def test_ssrf_dns_resolution_ipv4_mapped_metadata_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_getaddrinfo(*_args: Any, **_kwargs: Any) -> list[Any]:
        return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::ffff:169.254.169.254", 80, 0, 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(ActuatorRefusal, match="metadata"):
        validate_upstream_url("http://rebind.example.test")


def test_live_upstream_redirect_rejected(tmp_path: Path) -> None:
    upstream, upstream_url, _state = _start_mock_upstream()
    proxy = CaptureProxyServer(
        upstream_url,
        db_path=tmp_path / "redir.sqlite",
        port=0,
    )
    try:
        base_url = proxy.start()
        headers = {
            "Authorization": f"Bearer {proxy.auth.bearer_token}",
            "X-Mock-Scenario": "redirect_metadata",
        }
        r = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers=headers,
            json={"model": "mock-chat", "messages": [{"role": "user", "content": "hi"}]},
            timeout=5.0,
        )
        assert r.status_code == 502
        assert r.json()["error"] == "upstream_redirect_rejected"
        assert proxy.stats()["redirects_rejected"] == 1
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()


# ---------------------------------------------------------------------------
# 4. Route Allowlist, Raw-Path Traversal, Auth, and Token Stripping
# ---------------------------------------------------------------------------


def test_route_allowlist_traversal_and_auth_live_tcp(tmp_path: Path) -> None:
    upstream, upstream_url, state = _start_mock_upstream()
    proxy = CaptureProxyServer(
        upstream_url,
        db_path=tmp_path / "routes.sqlite",
        port=0,
        upstream_api_key="upstream-real-key-9999",
    )
    try:
        base_url = proxy.start()
        port = proxy.port
        auth_headers = {"Authorization": f"Bearer {proxy.auth.bearer_token}"}

        # /healthz is auth-free and leaks zero secrets
        hz = httpx.get(f"{base_url}/healthz", timeout=5.0)
        assert hz.status_code == 200
        hz_json = hz.json()
        assert hz_json == {"ok": True, "paused": False, "in_flight": 0}
        assert proxy.auth.bearer_token not in hz.text

        # Non-allowlisted control/dev endpoints all return 403 and never reach upstream
        state.clear()
        for forbidden in (
            "/v1/load_lora_adapter",
            "/sleep",
            "/wake_up",
            "/pause",
            "/collective_rpc",
            "/metrics",
            "/v1/admin",
            "/v1beta/models/gemini-2.5-flash:batchDelete",
        ):
            res = httpx.post(f"{base_url}{forbidden}", headers=auth_headers, json={}, timeout=5.0)
            assert res.status_code == 403, f"{forbidden} returned {res.status_code}"

        # Wire-level raw-path traversal attempts over raw TCP socket -> all 403
        for raw_target in (
            "/v1/../sleep",
            "/v1//sleep",
            "/v1/%2e%2e/sleep",
            "/v1/chat/completions%2f..%2fsleep",
            "/v1/chat/completions;admin=1",
            "/v1/chat/completions\\..\\sleep",
        ):
            status = _send_raw_http_status("127.0.0.1", port, raw_target, method="POST")
            assert status == 403, f"raw target {raw_target!r} returned {status}"

        assert is_allowed_proxy_path("/v1/chat/completions", b"/v1/%2e%2e/sleep") is False
        assert is_allowed_proxy_path("/v1/chat/completions", b"/v1//chat/completions") is False
        assert len(state.requests) == 0

        # Unauthenticated or bad-token requests to allowed routes -> 401
        r_no_auth = httpx.post(
            f"{base_url}/v1/chat/completions",
            json={"model": "mock-chat", "messages": [{"role": "user", "content": "hi"}]},
            timeout=5.0,
        )
        assert r_no_auth.status_code == 401

        r_bad_hmac = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers={"Authorization": "Bearer sk-act-sess_alpha.00000000000000000000000000000000"},
            json={"model": "mock-chat", "messages": [{"role": "user", "content": "hi"}]},
            timeout=5.0,
        )
        assert r_bad_hmac.status_code == 401
        assert len(state.requests) == 0

        # Valid HMAC session token authenticates, attributes session_id, strips proxy token,
        # and substitutes upstream_api_key
        hmac_tok = proxy.auth.issue_session_token("sess_alpha")
        r_ok = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {hmac_tok}"},
            json={"model": "mock-chat", "messages": [{"role": "user", "content": "hello"}]},
            timeout=5.0,
        )
        assert r_ok.status_code == 200
        assert len(state.requests) == 1
        up_hdrs = state.requests[0]["headers"]
        assert up_hdrs.get("authorization") == "Bearer upstream-real-key-9999"
        assert hmac_tok not in json.dumps(up_hdrs)

        assert proxy.store.flush(timeout_s=5.0)
        turns = proxy.store.get_session_turns("sess_alpha")
        assert len(turns) == 1
        assert turns[0]["assistant_text"] == "Hello!"
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()


# ---------------------------------------------------------------------------
# 5. All 4 Dialects (Streaming + Non-Streaming, UTF-8 Chunk Splits, Token IDs)
# ---------------------------------------------------------------------------


def test_live_four_dialects_streaming_and_non_streaming(tmp_path: Path) -> None:
    upstream, upstream_url, state = _start_mock_upstream()
    proxy = CaptureProxyServer(
        upstream_url,
        db_path=tmp_path / "dialects.sqlite",
        port=0,
        inject_token_ids=True,
        use_raw_content=True,
    )
    try:
        base_url = proxy.start()
        tok = proxy.auth.bearer_token

        # 1a. OpenAI Chat non-streaming (+ vLLM return_token_ids injection + raw <think>)
        r1 = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {tok}", "X-Actuator-Session": "s_openai_chat"},
            json={"model": "mock-chat", "messages": [{"role": "user", "content": "hi"}]},
            timeout=5.0,
        )
        assert r1.status_code == 200
        assert state.requests[-1]["body"]["return_token_ids"] is True
        assert state.requests[-1]["body"]["logprobs"] is True

        # 1b. OpenAI Chat streaming (7-byte TCP chunks splitting emoji + CRLF)
        with httpx.stream(
            "POST",
            f"{base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {tok}", "X-Actuator-Session": "s_openai_chat"},
            json={
                "model": "mock-chat",
                "stream": True,
                "messages": [{"role": "user", "content": "stream please"}],
            },
            timeout=5.0,
        ) as resp:
            assert resp.status_code == 200
            stream_bytes = resp.read()
            assert b"[DONE]" in stream_bytes

        # 2a & 2b. OpenAI Responses non-streaming + streaming
        r2 = httpx.post(
            f"{base_url}/v1/responses",
            headers={"Authorization": f"Bearer {tok}", "X-Actuator-Session": "s_responses"},
            json={"model": "mock-resp", "input": "ping"},
            timeout=5.0,
        )
        assert r2.status_code == 200
        with httpx.stream(
            "POST",
            f"{base_url}/v1/responses",
            headers={"Authorization": f"Bearer {tok}", "X-Actuator-Session": "s_responses"},
            json={"model": "mock-resp", "stream": True, "input": "stream ping"},
            timeout=5.0,
        ) as resp:
            assert resp.status_code == 200
            assert b"response.completed" in resp.read()

        # 3a & 3b. Anthropic Messages non-streaming + streaming (via x-api-key)
        r3 = httpx.post(
            f"{base_url}/v1/messages",
            headers={"x-api-key": tok, "X-Actuator-Session": "s_anthropic"},
            json={
                "model": "claude-sonnet-4-5",
                "system": "Be concise",
                "messages": [{"role": "user", "content": "hello"}],
            },
            timeout=5.0,
        )
        assert r3.status_code == 200
        with httpx.stream(
            "POST",
            f"{base_url}/v1/messages",
            headers={"x-api-key": tok, "X-Actuator-Session": "s_anthropic"},
            json={
                "model": "claude-sonnet-4-5",
                "stream": True,
                "messages": [{"role": "user", "content": "stream"}],
            },
            timeout=5.0,
        ) as resp:
            assert resp.status_code == 200
            assert b"message_stop" in resp.read()

        # 4a. Google generateContent (via x-goog-api-key)
        r4 = httpx.post(
            f"{base_url}/v1beta/models/gemini-2.5-flash:generateContent",
            headers={"x-goog-api-key": tok, "X-Actuator-Session": "s_google"},
            json={"contents": [{"role": "user", "parts": [{"text": "hello gemini"}]}]},
            timeout=5.0,
        )
        assert r4.status_code == 200

        # 4b. Google streamGenerateContent with ?alt=sse&key=<token> (strips key= from upstream & DB!)
        with httpx.stream(
            "POST",
            f"{base_url}/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse&key={tok}",
            headers={"X-Actuator-Session": "s_google"},
            json={"contents": [{"role": "user", "parts": [{"text": "sse gemini"}]}]},
            timeout=5.0,
        ) as resp:
            assert resp.status_code == 200
            assert b"SSE" in resp.read()
        assert "key=" not in state.requests[-1]["path"]
        assert "alt=sse" in state.requests[-1]["path"]

        # 4c. Google streamGenerateContent non-SSE multi-chunk JSON array (5-byte TCP chunks!)
        with httpx.stream(
            "POST",
            f"{base_url}/v1beta/models/gemini-2.5-flash:streamGenerateContent",
            headers={"x-goog-api-key": tok, "X-Actuator-Session": "s_google"},
            json={"contents": [{"role": "user", "parts": [{"text": "array gemini"}]}]},
            timeout=5.0,
        ) as resp:
            assert resp.status_code == 200
            assert b"Array " in resp.read()

        assert proxy.store.flush(timeout_s=5.0)

        chat_turns = proxy.store.get_session_turns("s_openai_chat")
        assert len(chat_turns) == 2
        assert "<think>" in chat_turns[0]["assistant_text"]
        assert "Hello!" in chat_turns[0]["assistant_text"]
        assert chat_turns[0]["prompt_token_ids"] == [101, 102, 103]
        assert chat_turns[0]["completion_token_ids"] == [201, 202]
        assert chat_turns[0]["logprobs"] is not None
        assert "Hi \U0001f680 ok" in chat_turns[1]["assistant_text"]
        assert chat_turns[1]["prompt_token_ids"] == [10, 20]
        assert chat_turns[1]["completion_token_ids"] == [30, 31]
        assert chat_turns[1]["tool_calls"][0]["name"] == "read"

        resp_turns = proxy.store.get_session_turns("s_responses")
        assert len(resp_turns) == 2
        assert resp_turns[0]["assistant_text"] == "Responses OK"
        assert resp_turns[1]["assistant_text"] == "Streamed Responses \U0001f680"

        anth_turns = proxy.store.get_session_turns("s_anthropic")
        assert len(anth_turns) == 2
        assert "Anthropic OK" in anth_turns[0]["assistant_text"]
        assert anth_turns[0]["reasoning_text"] == "checking state"
        assert "Claude \U0001f680" in anth_turns[1]["assistant_text"]
        assert anth_turns[1]["reasoning_text"] == "deep "

        goog_turns = proxy.store.get_session_turns("s_google")
        assert len(goog_turns) == 3
        assert goog_turns[0]["assistant_text"] == "Gemini OK"
        assert goog_turns[1]["assistant_text"] == "Gemini SSE \U0001f680"
        assert "key=" not in goog_turns[1]["endpoint"]
        assert goog_turns[2]["assistant_text"] == "Array JSON \U0001f680"
        assert goog_turns[2]["finish_reason"] == "STOP"
        assert goog_turns[2]["usage"]["total_tokens"] == 11
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()


def test_stream_assembler_capture_byte_cap_and_edge_chunks() -> None:
    asm = create_stream_assembler("openai_chat", max_capture_bytes=64)
    big_chunk = (
        'data: {"choices":[{"delta":{"content":"' + ("x" * 200) + '"}}]}\n\n'
    ).encode()
    asm.feed(big_chunk)
    res = asm.finish()
    assert res.truncated is True

    # 1-byte chunks splitting "data:" in Google SSE auto-detection
    goog_sse = (
        b'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Bytewise "}]}}]}\n\n'
        b'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"OK"}]},"finishReason":"STOP"}]}\n\n'
    )
    g_asm = create_stream_assembler("google", model="gemini-2.5-flash")
    for idx in range(len(goog_sse)):
        g_asm.feed(goog_sse[idx : idx + 1])
    g_res = g_asm.finish()
    assert g_res.assistant_text == "Bytewise OK"
    assert g_res.finish_reason == "STOP"

    # OpenAI Responses streaming function_call deltas
    r_sse = (
        b'event: response.output_item.added\n'
        b'data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_1","call_id":"call_42","type":"function_call","name":"search"}}\n\n'
        b'event: response.function_call_arguments.delta\n'
        b'data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\\"q\\": \\"actu"}\n\n'
        b'event: response.function_call_arguments.delta\n'
        b'data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"ator\\"}"}\n\n'
        b'event: response.completed\n'
        b'data: {"type":"response.completed","response":{"id":"resp_fc","model":"gpt-4o-mini","status":"completed"}}\n\n'
    )
    r_asm = create_stream_assembler("openai_responses")
    r_asm.feed(r_sse)
    r_res = r_asm.finish()
    assert len(r_res.tool_calls) == 1
    assert r_res.tool_calls[0]["id"] == "call_42"
    assert r_res.tool_calls[0]["name"] == "search"
    assert r_res.tool_calls[0]["arguments"] == {"q": "actuator"}

    # Truncated turns drop token IDs and logprobs to avoid unscanned secret detokenization
    assert g_res.truncated is False


# ---------------------------------------------------------------------------
# 6. CRITICAL Secret-Redaction-vs-Token-ID Invariant & Raw SQLite Scrubbing
# ---------------------------------------------------------------------------


def test_secret_redaction_drops_token_ids_and_scrubs_sqlite(tmp_path: Path) -> None:
    upstream, upstream_url, _state = _start_mock_upstream()
    db_path = tmp_path / "secure" / "captures.sqlite"
    proxy = CaptureProxyServer(upstream_url, db_path=db_path, port=0)
    secret_anth = "sk-ant-api03-SUPERSECRETKEY9876543210"
    secret_jwt = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiJ1c2VyMTIzNCIsIm5hbWUiOiJ0ZXN0In0."
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    try:
        base_url = proxy.start()
        tok = proxy.auth.bearer_token

        # Turn 1: clean prompt -> token IDs and logprobs MUST be retained
        r_clean = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {tok}", "X-Actuator-Session": "s_redact"},
            json={"model": "mock-chat", "messages": [{"role": "user", "content": "Clean question"}]},
            timeout=5.0,
        )
        assert r_clean.status_code == 200

        # Turn 2: secret in request -> token IDs and logprobs MUST be dropped
        r_req_secret = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {tok}", "X-Actuator-Session": "s_redact"},
            json={
                "model": "mock-chat",
                "messages": [{"role": "user", "content": f"Use key {secret_anth}"}],
            },
            timeout=5.0,
        )
        assert r_req_secret.status_code == 200

        # Turn 3: secret in response (JWT) -> token IDs and logprobs MUST be dropped
        r_resp_secret = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {tok}",
                "X-Actuator-Session": "s_redact",
                "X-Mock-Scenario": "echo_jwt_response",
            },
            json={"model": "mock-chat", "messages": [{"role": "user", "content": "Give jwt"}]},
            timeout=5.0,
        )
        assert r_resp_secret.status_code == 200

        # Turn 4: secret only inside logprobs token -> token IDs and logprobs MUST be dropped
        r_lp_secret = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {tok}",
                "X-Actuator-Session": "s_redact",
                "X-Mock-Scenario": "secret_in_logprobs",
            },
            json={"model": "mock-chat", "messages": [{"role": "user", "content": "Logprob check"}]},
            timeout=5.0,
        )
        assert r_lp_secret.status_code == 200

        assert proxy.store.flush(timeout_s=5.0)
        turns = proxy.store.get_session_turns("s_redact")
        assert len(turns) == 4

        # Clean turn retains token IDs and logprobs
        assert turns[0]["raw_redacted_count"] == 0
        assert turns[0]["prompt_token_ids"] == [101, 102, 103]
        assert turns[0]["completion_token_ids"] == [201, 202]
        assert turns[0]["logprobs"] is not None

        # Redacted request, response, and logprobs turns ALL drop token IDs and logprobs
        for redacted_turn in turns[1:]:
            assert redacted_turn["raw_redacted_count"] > 0
            assert redacted_turn["prompt_token_ids"] is None
            assert redacted_turn["completion_token_ids"] is None
            assert redacted_turn["logprobs"] is None

        # Export JSONL and ATIF v1.7 and verify zero raw secret bytes anywhere on disk
        jsonl_out = tmp_path / "exports" / "traces.jsonl"
        atif_out = tmp_path / "exports" / "traces.atif.json"
        proxy.store.export_jsonl(jsonl_out)
        proxy.store.export_atif(atif_out)

        jsonl_rows = [json.loads(line) for line in jsonl_out.read_text(encoding="utf-8").splitlines()]
        assert len(jsonl_rows) == 4
        assert jsonl_rows[0]["prompt_token_ids"] == [101, 102, 103]
        assert jsonl_rows[1]["prompt_token_ids"] is None
        assert jsonl_rows[2]["completion_token_ids"] is None
        assert jsonl_rows[3]["logprobs"] is None

        atif_doc = json.loads(atif_out.read_text(encoding="utf-8"))
        assert atif_doc["schema_version"] == "ATIF-v1.7"
        assert atif_doc["extra"]["pre_redacted"] is True
        assert atif_doc["extra"]["acl_scope"] == "org"
        assert atif_doc["extra"]["weight_eligible"] is False
        agent_steps = [s for s in atif_doc["steps"] if s["source"] == "agent"]
        assert len(agent_steps) == 4
        assert "prompt_token_ids" in agent_steps[0].get("metrics", {})
        for step in agent_steps[1:]:
            metrics = step.get("metrics", {})
            assert "prompt_token_ids" not in metrics
            assert "completion_token_ids" not in metrics
            assert "logprobs" not in metrics
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()

    # Check raw bytes of DB, WAL, and exports contain zero raw secrets
    for artifact in (
        db_path,
        Path(f"{db_path}-wal"),
        tmp_path / "exports" / "traces.jsonl",
        tmp_path / "exports" / "traces.atif.json",
    ):
        if artifact.exists():
            raw_bytes = artifact.read_bytes()
            assert secret_anth.encode() not in raw_bytes
            assert secret_jwt.encode() not in raw_bytes
            assert b"SECRETTOKEN1234567890" not in raw_bytes


# ---------------------------------------------------------------------------
# 7. Store Permissions (0700/0600), ACL Validation, Queue Overflow, & DAG
# ---------------------------------------------------------------------------


def test_store_permissions_acl_queue_overflow_and_dag_lineage(tmp_path: Path) -> None:
    # Invalid ACL scope ("private") MUST raise ValueError
    with pytest.raises(ValueError, match="invalid acl_scope"):
        ProxyStore(tmp_path / "bad" / "bad.sqlite", default_acl_scope="private")

    db_dir = tmp_path / "private_store"
    db_path = db_dir / "capture.sqlite"
    store = ProxyStore(db_path, default_acl_scope="group:private", default_weight_eligible=False)
    try:
        # Parent dir 0700; DB, -wal, and -shm all exist right after __init__ with 0600 mode
        assert (db_dir.stat().st_mode & 0o777) == 0o700
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{db_path}{suffix}")
            assert p.exists(), f"expected {p} to materialize during __init__"
            assert (p.stat().st_mode & 0o777) == 0o600, f"expected 0600 on {p}"

        # Simulate loosened permissions and verify writer thread re-enforces 0600 after write
        os.chmod(db_path, 0o644)
        os.chmod(f"{db_path}-wal", 0o644)

        # Build message DAG: root -> child -> forked retry -> compaction new root
        turn_one = TurnRecord(
            session_id="dag_sess",
            dialect="openai_chat",
            endpoint="/v1/chat/completions",
            messages=[{"role": "user", "content": "step one"}],
            assistant_text="reply one",
            turn_id="turn-root",
        )
        turn_two = TurnRecord(
            session_id="dag_sess",
            dialect="openai_chat",
            endpoint="/v1/chat/completions",
            messages=[
                {"role": "user", "content": "step one"},
                {"role": "assistant", "content": "reply one"},
                {"role": "user", "content": "step two"},
            ],
            assistant_text="reply two",
            turn_id="turn-child",
        )
        turn_retry = TurnRecord(
            session_id="dag_sess",
            dialect="openai_chat",
            endpoint="/v1/chat/completions",
            messages=[
                {"role": "user", "content": "step one"},
                {"role": "assistant", "content": "reply one"},
                {"role": "user", "content": "step two retry"},
            ],
            assistant_text="reply two retry",
            turn_id="turn-fork",
        )
        turn_compact = TurnRecord(
            session_id="dag_sess",
            dialect="openai_chat",
            endpoint="/v1/chat/completions",
            messages=[
                {"role": "system", "content": "Compacted summary"},
                {"role": "user", "content": "step three"},
            ],
            assistant_text="reply three",
            turn_id="turn-compact",
        )
        for rec in (turn_one, turn_two, turn_retry, turn_compact):
            assert store.enqueue_turn(rec) is True
        assert store.flush(timeout_s=5.0)

        assert (db_path.stat().st_mode & 0o777) == 0o600
        assert (Path(f"{db_path}-wal").stat().st_mode & 0o777) == 0o600

        turns = store.get_session_turns("dag_sess")
        by_id = {t["turn_id"]: t for t in turns}
        assert by_id["turn-root"]["parent_turn_id"] is None
        assert by_id["turn-child"]["parent_turn_id"] == "turn-root"
        assert by_id["turn-fork"]["parent_turn_id"] == "turn-root"
        assert by_id["turn-compact"]["parent_turn_id"] is None
        assert by_id["turn-root"]["acl_scope"] == "group:private"
        assert by_id["turn-root"]["weight_eligible"] is False
    finally:
        store.close()

    assert (db_path.stat().st_mode & 0o777) == 0o600

    # Non-blocking queue overflow accounting test
    small_store = ProxyStore(tmp_path / "overflow" / "q.sqlite", max_queue_size=1)
    gate = threading.Event()
    orig_insert = small_store._insert_turn

    def slow_insert(conn: Any, turn: TurnRecord) -> None:
        gate.wait(timeout=5.0)
        orig_insert(conn, turn)

    small_store._insert_turn = slow_insert  # type: ignore[method-assign]
    try:
        # First write gets dequeued by writer and blocks on gate; second fills queue (maxsize=1);
        # third MUST NOT block and must increment dropped_writes.
        small_store.enqueue_turn(
            TurnRecord(session_id="ov", dialect="openai_chat", endpoint="/v1/chat/completions")
        )
        time.sleep(0.05)
        small_store.enqueue_turn(
            TurnRecord(session_id="ov", dialect="openai_chat", endpoint="/v1/chat/completions")
        )
        dropped_result = small_store.enqueue_turn(
            TurnRecord(session_id="ov", dialect="openai_chat", endpoint="/v1/chat/completions")
        )
        assert dropped_result is False
        assert small_store.dropped_writes >= 1
        assert small_store.stats()["dropped_writes"] >= 1
    finally:
        gate.set()
        small_store.close()


# ---------------------------------------------------------------------------
# 8. Fail-Closed --guard Integration
# ---------------------------------------------------------------------------


def test_guard_fail_closed_and_tool_call_blocking(tmp_path: Path) -> None:
    upstream, upstream_url, state = _start_mock_upstream()
    proxy = CaptureProxyServer(
        upstream_url,
        db_path=tmp_path / "guarded.sqlite",
        port=0,
        guard_enabled=True,
    )
    try:
        base_url = proxy.start()
        tok = proxy.auth.bearer_token

        # Unguarded dialects MUST fail closed with 403 and NEVER reach upstream
        state.clear()
        r_resp = httpx.post(
            f"{base_url}/v1/responses",
            headers={"Authorization": f"Bearer {tok}"},
            json={"model": "mock-resp", "input": "hi"},
            timeout=5.0,
        )
        assert r_resp.status_code == 403
        assert r_resp.json()["error"] == "guard_unsupported_dialect"

        r_goog = httpx.post(
            f"{base_url}/v1beta/models/gemini-2.5-flash:generateContent",
            headers={"x-goog-api-key": tok},
            json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
            timeout=5.0,
        )
        assert r_goog.status_code == 403
        assert r_goog.json()["error"] == "guard_unsupported_dialect"
        assert len(state.requests) == 0

        # Guarded OpenAI chat blocks /tests/ tampering while preserving prompt_token_ids
        r_oai = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {tok}",
                "X-Mock-Scenario": "guard_malicious_tool",
            },
            json={
                "model": "mock-chat",
                "tools": [{"type": "function", "function": {"name": "bash"}}],
                "messages": [{"role": "user", "content": "solve task"}],
            },
            timeout=5.0,
        )
        assert r_oai.status_code == 200
        oai_json = r_oai.json()
        assert oai_json["prompt_token_ids"] == [1, 2, 3]
        assert oai_json["choices"][0]["finish_reason"] == "stop"
        assert "[safeagents] blocked call" in oai_json["choices"][0]["message"]["content"]
        assert "tool_calls" not in oai_json["choices"][0]["message"]

        # Guarded OpenAI streaming blocks /tests/ tampering
        with httpx.stream(
            "POST",
            f"{base_url}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {tok}",
                "X-Mock-Scenario": "guard_malicious_tool",
            },
            json={
                "model": "mock-chat",
                "stream": True,
                "tools": [{"type": "function", "function": {"name": "bash"}}],
                "messages": [{"role": "user", "content": "solve task"}],
            },
            timeout=5.0,
        ) as sresp:
            assert sresp.status_code == 200
            raw_sse = sresp.read().decode("utf-8")
            assert "[safeagents] blocked call" in raw_sse

        # Guarded Anthropic non-streaming & streaming block /tests/ tampering
        r_anth = httpx.post(
            f"{base_url}/v1/messages",
            headers={"x-api-key": tok, "X-Mock-Scenario": "guard_malicious_tool"},
            json={
                "model": "claude-sonnet-4-5",
                "tools": [{"name": "bash"}],
                "messages": [{"role": "user", "content": "solve task"}],
            },
            timeout=5.0,
        )
        assert r_anth.status_code == 200
        anth_json = r_anth.json()
        assert anth_json["stop_reason"] == "end_turn"
        assert any(
            "[safeagents] blocked call" in str(b.get("text", ""))
            for b in anth_json["content"]
        )

        with httpx.stream(
            "POST",
            f"{base_url}/v1/messages",
            headers={"x-api-key": tok, "X-Mock-Scenario": "guard_malicious_tool"},
            json={
                "model": "claude-sonnet-4-5",
                "stream": True,
                "tools": [{"name": "bash"}],
                "messages": [{"role": "user", "content": "solve task"}],
            },
            timeout=5.0,
        ) as anth_sresp:
            assert anth_sresp.status_code == 200
            anth_sse = anth_sresp.read().decode("utf-8")
            assert "[safeagents] blocked call" in anth_sse
            assert '"stop_reason": "end_turn"' in anth_sse

        assert proxy.stats()["guard_blocks"] >= 4
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()


# ---------------------------------------------------------------------------
# 9. Pause / Drain / Resume + Mid-Stream Disconnect Persistence
# ---------------------------------------------------------------------------


def test_pause_drain_resume_and_disconnect_persistence(tmp_path: Path) -> None:
    upstream, upstream_url, state = _start_mock_upstream()
    proxy = CaptureProxyServer(upstream_url, db_path=tmp_path / "lifecycle.sqlite", port=0)
    try:
        base_url = proxy.start()
        tok = proxy.auth.bearer_token

        # Launch a slow streaming request in background thread
        slow_done = threading.Event()
        slow_out: dict[str, Any] = {}

        def _run_slow() -> None:
            with httpx.stream(
                "POST",
                f"{base_url}/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {tok}",
                    "X-Mock-Scenario": "slow_stream",
                    "X-Actuator-Session": "s_slow",
                },
                json={"model": "mock-chat", "stream": True, "messages": [{"role": "user", "content": "go"}]},
                timeout=10.0,
            ) as resp:
                slow_out["status"] = resp.status_code
                slow_out["body"] = resp.read()
            slow_done.set()

        t_slow = threading.Thread(target=_run_slow, daemon=True)
        t_slow.start()
        assert state.slow_stream_started.wait(timeout=5.0)
        time.sleep(0.05)

        # Pause while slow stream is in flight; healthz reports paused=True
        asyncio.run(proxy.pause())
        hz = httpx.get(f"{base_url}/healthz", timeout=5.0).json()
        assert hz["paused"] is True
        assert hz["in_flight"] >= 1

        # Start a second request while paused; it must wait until resume
        parked_done = threading.Event()
        parked_status: list[int] = []

        def _run_parked() -> None:
            res = httpx.post(
                f"{base_url}/v1/chat/completions",
                headers={"Authorization": f"Bearer {tok}", "X-Actuator-Session": "s_parked"},
                json={"model": "mock-chat", "messages": [{"role": "user", "content": "after pause"}]},
                timeout=10.0,
            )
            parked_status.append(res.status_code)
            parked_done.set()

        t_parked = threading.Thread(target=_run_parked, daemon=True)
        t_parked.start()
        time.sleep(0.1)
        assert not parked_done.is_set()

        # Let slow stream finish and drain cleanly while parked request remains gated
        state.slow_stream_gate.set()
        assert asyncio.run(proxy.drain(timeout_s=5.0)) is True
        assert slow_done.wait(timeout=5.0)
        assert slow_out["status"] == 200
        assert not parked_done.is_set()

        # Resume -> parked request finishes 200
        asyncio.run(proxy.resume())
        assert parked_done.wait(timeout=5.0)
        assert parked_status == [200]

        # Mid-stream client disconnect still persists partial turn via finally:
        with httpx.stream(
            "POST",
            f"{base_url}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {tok}",
                "X-Mock-Scenario": "disconnect_stream",
                "X-Actuator-Session": "s_disc",
            },
            json={"model": "mock-chat", "stream": True, "messages": [{"role": "user", "content": "cut"}]},
            timeout=5.0,
        ) as resp:
            iterator = resp.iter_bytes()
            first_chunk = next(iterator)
            assert b"partial-hello" in first_chunk
            # Close connection early without reading to EOF

        # Give server a moment to observe client close and execute finally:
        assert asyncio.run(proxy.drain(timeout_s=5.0)) is True
        assert proxy.store.flush(timeout_s=5.0)
        disc_turns = proxy.store.get_session_turns("s_disc")
        assert len(disc_turns) == 1
        assert "partial-hello" in disc_turns[0]["assistant_text"]
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()


# ---------------------------------------------------------------------------
# 10. CLI Snippets, Token Masking, and Subcommands
# ---------------------------------------------------------------------------


def test_cli_snippets_masking_and_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw_token = "sk-act-verylongsecrettoken1234567890"
    db_path = tmp_path / "cli" / "captures.sqlite"

    masked_default = format_env_snippets(
        base_url="http://127.0.0.1:8787",
        token=raw_token,
        db_path=db_path,
        acl_scope="org",
        weight_eligible=False,
        show_token=False,
        is_tty=True,
    )
    assert raw_token not in masked_default
    assert "OPENAI_BASE_URL" in masked_default
    assert "ANTHROPIC_BASE_URL" in masked_default
    assert "GOOGLE_GEMINI_BASE_URL" in masked_default

    masked_non_tty = format_env_snippets(
        base_url="http://127.0.0.1:8787",
        token=raw_token,
        db_path=db_path,
        acl_scope="org",
        weight_eligible=False,
        show_token=True,
        is_tty=False,
    )
    assert raw_token not in masked_non_tty

    revealed_tty = format_env_snippets(
        base_url="http://127.0.0.1:8787",
        token=raw_token,
        db_path=db_path,
        acl_scope="org",
        weight_eligible=False,
        show_token=True,
        is_tty=True,
    )
    assert raw_token in revealed_tty

    # Seed store and run CLI status, inspect, and export
    store = ProxyStore(db_path)
    store.record_turn(
        TurnRecord(
            session_id="cli_sess",
            dialect="openai_chat",
            endpoint="/v1/chat/completions",
            model="mock-chat",
            messages=[{"role": "user", "content": "hello"}],
            assistant_text="world",
        ),
        wait=True,
    )
    store.close()

    assert proxy_cli_main(["status", "--db", str(db_path), "--json"]) == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["db_exists"] is True
    assert status_out["store"]["turns_count"] == 1

    assert proxy_cli_main(["inspect", "--db", str(db_path), "--session", "cli_sess", "--json"]) == 0
    inspect_out = json.loads(capsys.readouterr().out)
    assert len(inspect_out["turns"]) == 1

    export_atif_path = tmp_path / "cli_out.atif.json"
    assert (
        proxy_cli_main(
            [
                "export",
                "--db",
                str(db_path),
                "--out",
                str(export_atif_path),
                "--format",
                "atif",
                "--json",
            ]
        )
        == 0
    )
    export_out = json.loads(capsys.readouterr().out)
    assert export_out["schema_version"] == "ATIF-v1.7"
    assert export_atif_path.is_file()

    # Verify ProxyAuthManager repr never leaks secrets
    mgr = ProxyAuthManager(bearer_token=raw_token)
    assert raw_token not in repr(mgr)

    # Verify truncated turn drops token IDs and logprobs in ProxyStore
    trunc_store = ProxyStore(tmp_path / "trunc #dir" / "captures.sqlite")
    try:
        trunc_store.record_turn(
            TurnRecord(
                session_id="trunc_s",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                truncated=True,
                prompt_token_ids=[1, 2, 3],
                completion_token_ids=[4, 5],
                logprobs={"content": [{"token": "a", "logprob": -0.1}]},
            ),
            wait=True,
        )
        trunc_turns = trunc_store.get_session_turns("trunc_s")
        assert len(trunc_turns) == 1
        assert trunc_turns[0]["prompt_token_ids"] is None
        assert trunc_turns[0]["completion_token_ids"] is None
        assert trunc_turns[0]["logprobs"] is None
    finally:
        trunc_store.close()

    # Verify CLI refuses non-loopback host without --allow-lan and invalid --acl-scope
    assert proxy_cli_main(["start", "--host", "0.0.0.0", "--db", str(db_path)]) == 2
    assert proxy_cli_main(["start", "--acl-scope", "private", "--db", str(db_path)]) == 2

    # Verify CLI status probes live /healthz cleanly
    upstream, upstream_url, _state = _start_mock_upstream()
    live_proxy = CaptureProxyServer(upstream_url, db_path=tmp_path / "cli_live.sqlite", port=0)
    try:
        live_url = live_proxy.start()
        capsys.readouterr()
        assert (
            proxy_cli_main(
                ["status", "--db", str(tmp_path / "cli_live.sqlite"), "--url", live_url, "--json"]
            )
            == 0
        )
        live_status = json.loads(capsys.readouterr().out)
        assert live_status["live"]["reachable"] is True
        assert live_status["live"]["ok"] is True
    finally:
        live_proxy.stop()
        upstream.shutdown()
        upstream.server_close()


# ---------------------------------------------------------------------------
# 11. Security & Lifecycle Regression Tests
# ---------------------------------------------------------------------------


def test_endpoint_query_secret_drops_token_ids_and_logprobs(tmp_path: Path) -> None:
    secret_anth = "sk-ant-api03-QUERYSECRETTOKEN9876543210"

    # Direct ProxyStore write with secret in endpoint query string MUST drop token IDs & logprobs
    direct_db = tmp_path / "query_direct" / "captures.sqlite"
    store = ProxyStore(direct_db)
    try:
        store.record_turn(
            TurnRecord(
                session_id="q_direct",
                dialect="openai_chat",
                endpoint=f"/v1/chat/completions?debug={secret_anth}",
                messages=[{"role": "user", "content": "Clean prompt"}],
                assistant_text="Clean reply",
                prompt_token_ids=[1, 2, 3],
                completion_token_ids=[4, 5],
                logprobs={"content": [{"token": "Clean", "logprob": -0.05}]},
            ),
            wait=True,
        )
        direct_turns = store.get_session_turns("q_direct")
        assert len(direct_turns) == 1
        assert direct_turns[0]["raw_redacted_count"] > 0
        assert "anthropic_key" in direct_turns[0]["redacted_kinds"]
        assert secret_anth not in direct_turns[0]["endpoint"]
        assert direct_turns[0]["prompt_token_ids"] is None
        assert direct_turns[0]["completion_token_ids"] is None
        assert direct_turns[0]["logprobs"] is None
    finally:
        store.close()

    # Live HTTP proxy request to /v1/chat/completions?debug=sk-ant-... MUST also drop token IDs
    upstream, upstream_url, _state = _start_mock_upstream()
    live_db = tmp_path / "query_live" / "captures.sqlite"
    proxy = CaptureProxyServer(upstream_url, db_path=live_db, port=0)
    try:
        base_url = proxy.start()
        tok = proxy.auth.bearer_token
        resp = httpx.post(
            f"{base_url}/v1/chat/completions?debug={secret_anth}",
            headers={"Authorization": f"Bearer {tok}", "X-Actuator-Session": "q_live"},
            json={"model": "mock-chat", "messages": [{"role": "user", "content": "Clean question"}]},
            timeout=5.0,
        )
        assert resp.status_code == 200
        assert proxy.store.flush(timeout_s=5.0)
        live_turns = proxy.store.get_session_turns("q_live")
        assert len(live_turns) == 1
        assert live_turns[0]["raw_redacted_count"] > 0
        assert secret_anth not in live_turns[0]["endpoint"]
        assert live_turns[0]["prompt_token_ids"] is None
        assert live_turns[0]["completion_token_ids"] is None
        assert live_turns[0]["logprobs"] is None
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()

    for db_file in (direct_db, live_db):
        assert secret_anth.encode() not in db_file.read_bytes()


def test_dns_rebinding_after_startup_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream, _upstream_url, state = _start_mock_upstream()
    up_port = int(upstream.server_address[1])
    orig_getaddrinfo = socket.getaddrinfo
    resolved_ip = {"value": "127.0.0.1", "family": socket.AF_INET}

    def dynamic_getaddrinfo(
        host: Any, port: Any, *args: Any, **kwargs: Any
    ) -> list[Any]:
        if str(host).rstrip(".").lower() == "rebind.example.test":
            fam = resolved_ip["family"]
            ip_val = resolved_ip["value"]
            addr: Any = (ip_val, int(port or up_port), 0, 0) if fam == socket.AF_INET6 else (ip_val, int(port or up_port))
            return [(fam, socket.SOCK_STREAM, 6, "", addr)]
        return orig_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", dynamic_getaddrinfo)
    proxy = CaptureProxyServer(
        f"http://rebind.example.test:{up_port}",
        db_path=tmp_path / "rebind.sqlite",
        port=0,
    )
    try:
        base_url = proxy.start()
        headers = {"Authorization": f"Bearer {proxy.auth.bearer_token}"}

        # Initial request succeeds while DNS points to loopback mock upstream
        r_ok = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers=headers,
            json={"model": "mock-chat", "messages": [{"role": "user", "content": "before rebind"}]},
            timeout=5.0,
        )
        assert r_ok.status_code == 200
        assert len(state.requests) == 1
        assert state.requests[0]["headers"].get("host") == f"rebind.example.test:{up_port}"

        # Flip DNS to cloud metadata IPv4 after construction -> refused on non-streaming and streaming
        resolved_ip["value"] = "169.254.169.254"
        resolved_ip["family"] = socket.AF_INET

        r_blocked = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers=headers,
            json={"model": "mock-chat", "messages": [{"role": "user", "content": "after rebind"}]},
            timeout=5.0,
        )
        assert r_blocked.status_code == 502
        assert r_blocked.json()["error"] == "upstream_ssrf_blocked"

        r_stream_blocked = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": "mock-chat",
                "stream": True,
                "messages": [{"role": "user", "content": "stream after rebind"}],
            },
            timeout=5.0,
        )
        assert r_stream_blocked.status_code == 502
        assert r_stream_blocked.json()["error"] == "upstream_ssrf_blocked"

        # Flip DNS to IPv4-mapped IPv6 cloud metadata -> also refused
        resolved_ip["value"] = "::ffff:169.254.169.254"
        resolved_ip["family"] = socket.AF_INET6

        r_mapped_blocked = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers=headers,
            json={"model": "mock-chat", "messages": [{"role": "user", "content": "mapped rebind"}]},
            timeout=5.0,
        )
        assert r_mapped_blocked.status_code == 502
        assert r_mapped_blocked.json()["error"] == "upstream_ssrf_blocked"
        assert len(state.requests) == 1
        assert proxy.stats()["ssrf_blocked"] == 3
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()


def test_bounded_request_body_and_upstream_error_memory(tmp_path: Path) -> None:
    upstream, upstream_url, state = _start_mock_upstream()
    proxy = CaptureProxyServer(
        upstream_url,
        db_path=tmp_path / "bounded.sqlite",
        port=0,
        max_capture_bytes=256,
        max_request_bytes=1024,
    )
    try:
        base_url = proxy.start()
        tok = proxy.auth.bearer_token
        auth_headers = {"Authorization": f"Bearer {tok}"}

        # 1. Oversized request WITH Content-Length -> rejected 413 before hitting upstream
        big_body = json.dumps(
            {"model": "mock-chat", "messages": [{"role": "user", "content": "x" * 2048}]}
        ).encode("utf-8")
        r_cl = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers={**auth_headers, "Content-Type": "application/json"},
            content=big_body,
            timeout=5.0,
        )
        assert r_cl.status_code == 413
        assert r_cl.json()["error"] == "payload_too_large"
        assert len(state.requests) == 0

        # 2. Oversized chunked request WITHOUT Content-Length -> rejected 413 mid-stream
        def _chunked_oversized() -> Any:
            yield b'{"model":"mock-chat","messages":[{"role":"user","content":"'
            for _ in range(10):
                yield b"y" * 256
            yield b'"}]}'

        r_chunked = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers={**auth_headers, "Content-Type": "application/json"},
            content=_chunked_oversized(),
            timeout=5.0,
        )
        assert r_chunked.status_code == 413
        assert r_chunked.json()["error"] == "payload_too_large"
        assert len(state.requests) == 0

        # 3. Oversized non-200 upstream error body (streaming and non-streaming) capped at max_capture_bytes
        for stream_flag, sess_name in ((True, "err_stream"), (False, "err_nonstream")):
            r_err = httpx.post(
                f"{base_url}/v1/chat/completions",
                headers={
                    **auth_headers,
                    "X-Actuator-Session": sess_name,
                    "X-Mock-Scenario": "oversized_error",
                },
                json={
                    "model": "mock-chat",
                    "stream": stream_flag,
                    "messages": [{"role": "user", "content": "trigger error"}],
                },
                timeout=5.0,
            )
            assert r_err.status_code == 500
            assert len(r_err.content) == 256

        assert proxy.store.flush(timeout_s=5.0)
        for sess_name in ("err_stream", "err_nonstream"):
            turns = proxy.store.get_session_turns(sess_name)
            assert len(turns) == 1
            assert turns[0]["status_code"] == 500
            assert turns[0]["truncated"] is True
            assert len(turns[0]["error"]) <= 256
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()


def test_close_drains_full_queue_without_leaking_writer_thread(tmp_path: Path) -> None:
    db_path = tmp_path / "fullq" / "captures.sqlite"
    store = ProxyStore(db_path, max_queue_size=2)
    gate = threading.Event()
    first_entered = threading.Event()
    orig_insert = store._insert_turn

    def slow_insert(conn: Any, turn: TurnRecord) -> None:
        if not first_entered.is_set():
            first_entered.set()
            gate.wait(timeout=5.0)
        orig_insert(conn, turn)

    store._insert_turn = slow_insert  # type: ignore[method-assign]
    writer_thread = store._writer_thread
    assert writer_thread is not None

    try:
        assert store.enqueue_turn(
            TurnRecord(session_id="fq", dialect="openai_chat", endpoint="/v1/chat/completions", turn_id="t-one")
        )
        assert first_entered.wait(timeout=5.0)
        # Fill the bounded queue (maxsize=2) completely while writer is blocked on t-one
        assert store.enqueue_turn(
            TurnRecord(session_id="fq", dialect="openai_chat", endpoint="/v1/chat/completions", turn_id="t-two")
        )
        assert store.enqueue_turn(
            TurnRecord(session_id="fq", dialect="openai_chat", endpoint="/v1/chat/completions", turn_id="t-three")
        )
        # Queue is now full -> fourth item drops without blocking
        assert (
            store.enqueue_turn(
                TurnRecord(session_id="fq", dialect="openai_chat", endpoint="/v1/chat/completions", turn_id="t-drop")
            )
            is False
        )
        assert store.dropped_writes == 1

        # Release gate shortly after close() begins while queue is 100% full (put_nowait(None) hits Full)
        timer = threading.Timer(0.05, gate.set)
        timer.start()
        try:
            store.close(timeout_s=5.0)
        finally:
            timer.cancel()
    finally:
        gate.set()

    assert not writer_thread.is_alive(), "writer thread leaked when closing a full queue"
    ro = ProxyStore.open_readonly(db_path)
    persisted = ro.get_session_turns("fq")
    assert [t["turn_id"] for t in persisted] == ["t-one", "t-two", "t-three"]


def test_session_acl_tightening_disjoint_refusal_and_atif_recompute(tmp_path: Path) -> None:
    import sqlite3

    db_path = tmp_path / "acl_store" / "captures.sqlite"
    store = ProxyStore(db_path, default_acl_scope="public", default_weight_eligible=True)
    try:
        # Turn 1: public + weight_eligible=True
        assert store.record_turn(
            TurnRecord(
                session_id="sess_acl",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                acl_scope="public",
                weight_eligible=True,
                messages=[{"role": "user", "content": "hi"}],
                assistant_text="hello",
            ),
            wait=True,
        )
        sess = store.query_sessions()[0]
        assert sess["acl_scope"] == "public"
        assert sess["weight_eligible"] is True

        # Turn 2: tenant:acme + weight_eligible=False tightens session ACL and downgrades eligibility
        assert store.record_turn(
            TurnRecord(
                session_id="sess_acl",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                acl_scope="tenant:acme",
                weight_eligible=False,
                messages=[{"role": "user", "content": "secret work"}],
                assistant_text="handled",
            ),
            wait=True,
        )
        sess = store.query_sessions()[0]
        assert sess["acl_scope"] == "tenant:acme"
        assert sess["weight_eligible"] is False

        # Turn 3: broader public + True must NEVER widen session back
        assert store.record_turn(
            TurnRecord(
                session_id="sess_acl",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                acl_scope="public",
                weight_eligible=True,
                messages=[{"role": "user", "content": "follow up"}],
                assistant_text="ok",
            ),
            wait=True,
        )
        sess = store.query_sessions()[0]
        assert sess["acl_scope"] == "tenant:acme"
        assert sess["weight_eligible"] is False

        # Turn 4: disjoint tenant:globex MUST be refused and NOT mixed into sess_acl
        assert store.record_turn(
            TurnRecord(
                session_id="sess_acl",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                acl_scope="tenant:globex",
                weight_eligible=True,
                messages=[{"role": "user", "content": "cross tenant"}],
                assistant_text="blocked",
            ),
            wait=True,
        )
        assert store.stats()["failed_writes"] == 1
        assert len(store.get_session_turns("sess_acl")) == 3
        assert store.query_sessions()[0]["acl_scope"] == "tenant:acme"
    finally:
        store.close()

    # Verify _insert_turn raises ValueError directly on disjoint ACL scopes
    conn = sqlite3.connect(str(db_path))
    try:
        ro_check = ProxyStore.open_readonly(db_path)
        with pytest.raises(ValueError, match="incompatible ACL scopes"):
            ro_check._insert_turn(
                conn,
                TurnRecord(
                    session_id="sess_acl",
                    dialect="openai_chat",
                    endpoint="/v1/chat/completions",
                    acl_scope="tenant:globex",
                    weight_eligible=True,
                ),
            )
        # Tamper sessions row back to public / weight_eligible=1 -> ATIF export MUST recompute from turns!
        conn.execute(
            "UPDATE sessions SET acl_scope = 'public', weight_eligible = 1 WHERE session_id = 'sess_acl'"
        )
        conn.commit()
    finally:
        conn.close()

    ro = ProxyStore.open_readonly(db_path)
    atif_out = tmp_path / "recomputed.atif.json"
    ro.export_atif(atif_out, session_ids=["sess_acl"])
    atif_doc = json.loads(atif_out.read_text(encoding="utf-8"))
    assert atif_doc["extra"]["acl_scope"] == "tenant:acme"
    assert atif_doc["extra"]["weight_eligible"] is False
    assert atif_doc["agent"]["extra"]["acl_scope"] == "tenant:acme"
    assert atif_doc["agent"]["extra"]["weight_eligible"] is False


def test_proxy_addon_hint_startup_cleanup_and_cli_banner_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import builtins

    real_import = builtins.__import__

    def _block_module(blocked_name: str) -> Any:
        def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == blocked_name or name.startswith(f"{blocked_name}."):
                raise ImportError(f"simulated missing {blocked_name}")
            return real_import(name, *args, **kwargs)

        return _fake_import

    # 1. Missing starlette in build_app reports [proxy] addon (not [safeagents])
    proxy_no_star = CaptureProxyServer(
        "http://127.0.0.1:8000", db_path=tmp_path / "no_star.sqlite", port=0
    )
    try:
        with monkeypatch.context() as mp:
            mp.setattr(builtins, "__import__", _block_module("starlette"))
            with pytest.raises(ActuatorRefusal) as exc_info:
                proxy_no_star.build_app()
        assert exc_info.value.facts.get("addon") == "proxy"
        assert "actuator-train[proxy]" in str(exc_info.value)
    finally:
        proxy_no_star.store.close()

    # 2. Missing uvicorn in start() reports [proxy] AND closes owned store cleanly
    proxy_no_uv = CaptureProxyServer(
        "http://127.0.0.1:8000", db_path=tmp_path / "no_uv.sqlite", port=0
    )
    uv_writer = proxy_no_uv.store._writer_thread
    assert uv_writer is not None
    with monkeypatch.context() as mp:
        mp.setattr(builtins, "__import__", _block_module("uvicorn"))
        with pytest.raises(ActuatorRefusal) as exc_uv:
            proxy_no_uv.start()
    assert exc_uv.value.facts.get("addon") == "proxy"
    assert "actuator-train[proxy]" in str(exc_uv.value)
    assert not uv_writer.is_alive(), "owned ProxyStore writer leaked after missing uvicorn"

    # 3. CLI start with missing uvicorn MUST NOT print listening banner before failing
    capsys.readouterr()
    with monkeypatch.context() as mp:
        mp.setattr(builtins, "__import__", _block_module("uvicorn"))
        rc = proxy_cli_main(["start", "--db", str(tmp_path / "cli_no_uv.sqlite"), "--port", "0"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "Actuator capture proxy listening on" not in captured.out
    assert "actuator-train[proxy]" in captured.err

    # 4. Port already in use closes socket & owned store cleanly and never prints listening banner
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        busy_port = int(blocker.getsockname()[1])

        proxy_busy = CaptureProxyServer(
            "http://127.0.0.1:8000", db_path=tmp_path / "busy.sqlite", port=busy_port
        )
        busy_writer = proxy_busy.store._writer_thread
        assert busy_writer is not None
        with pytest.raises(OSError):
            proxy_busy.start()
        assert proxy_busy._socket is None
        assert not busy_writer.is_alive(), "owned ProxyStore writer leaked after bind failure"

        capsys.readouterr()
        rc_busy = proxy_cli_main(
            ["start", "--db", str(tmp_path / "cli_busy.sqlite"), "--port", str(busy_port)]
        )
        cap_busy = capsys.readouterr()
        assert rc_busy == 2
        assert "Actuator capture proxy listening on" not in cap_busy.out
    finally:
        blocker.close()

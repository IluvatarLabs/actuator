"""Real security invariants for SSRF, unified redaction, GuardProxyServer, and CaptureProxy."""

from __future__ import annotations

import http.server
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from actuator.company_brain.acl import filter_dataset_by_acl
from actuator.data.quality import scan_dataset_pii, scrub_dataset_pii
from actuator.errors import ActuatorRefusal
from actuator.eval.providers import mask_pii_and_secrets
from actuator.harness.guard_proxy import GuardProxyServer
from actuator.harness.task_synth import _scrub_text as task_synth_scrub
from actuator.net.redact import (
    redact_headers as net_redact_headers,
    redact_mapping as net_redact_mapping,
    redact_text as net_redact_text,
    redact_url as net_redact_url,
)
from actuator.net.ssrf import (
    SSRFError,
    check_ip_allowed,
    classify_ip,
    is_blocked_metadata_host,
    is_ip_allowed,
    is_loopback_host,
    sanitize_url_for_error,
    unwrap_ip,
    validate_redirect_target,
    validate_url_target,
)
from actuator.proxy.redact import (
    redact_headers as proxy_redact_headers,
    redact_object as proxy_redact_object,
    redact_text as proxy_redact_text,
    redact_url as proxy_redact_url,
)
from actuator.proxy.server import CaptureProxyServer, validate_upstream_url
from actuator.proxy.store import ProxyStore, TurnRecord


# ---------------------------------------------------------------------------
# 1. SSRF IP/URL/Redirect/Tunnel-Unwrapping Refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_ip", "expected_kind"),
    [
        ("127.0.0.1", "loopback"),
        ("::1", "loopback"),
        ("::ffff:127.0.0.1", "loopback"),
        ("169.254.169.254", "metadata"),
        ("169.254.170.2", "metadata"),
        ("100.100.100.200", "metadata"),
        ("fd00:ec2::254", "metadata"),
        ("::ffff:169.254.169.254", "metadata"),
        ("2002:a9fe:a9fe::1", "metadata"),
        ("64:ff9b::169.254.169.254", "metadata"),
        ("169.254.1.1", "link_local"),
        ("fe80::1", "link_local"),
        ("0.0.0.0", "unspecified"),
        ("::", "unspecified"),
        ("10.0.0.1", "private"),
        ("172.16.0.1", "private"),
        (".".join(("192", "168", "1", "1")), "private"),
        ("::ffff:10.0.0.1", "private"),
        ("fc00::1", "private"),
        ("100.64.0.1", "reserved"),
        ("224.0.0.1", "multicast"),
        ("ff02::1", "multicast"),
        ("93.184.216.34", "public"),
    ],
)
def test_ssrf_ip_classification_and_tunnel_unwrapping(raw_ip: str, expected_kind: str) -> None:
    assert classify_ip(raw_ip) == expected_kind
    if expected_kind == "public":
        assert is_ip_allowed(raw_ip) is True and check_ip_allowed(raw_ip) == "93.184.216.34"
        return
    assert is_ip_allowed(raw_ip) is False
    with pytest.raises(SSRFError):
        check_ip_allowed(raw_ip)
    if expected_kind == "loopback":
        assert is_ip_allowed(raw_ip, allow_loopback=True) is True
    elif expected_kind == "private":
        assert is_ip_allowed(raw_ip, allow_private=True) is True
    else:
        assert is_ip_allowed(raw_ip, allow_loopback=True, allow_private=True) is False


def test_ssrf_url_metadata_loopback_and_redirect_refusals() -> None:
    assert str(unwrap_ip("::ffff:169.254.169.254")) == "169.254.169.254"
    assert is_loopback_host("127.0.0.1", strict=True) is True
    assert is_loopback_host("::1", strict=True) is True
    assert is_loopback_host("localhost", strict=True) is True
    assert is_loopback_host("0.0.0.0") is False and is_loopback_host("::") is False
    for meta in (
        "metadata.google.internal",
        "sub.metadata.google.internal",
        "metadata.goog",
        "instance-data",
        "169.254.169.254",
    ):
        assert is_blocked_metadata_host(meta) is True

    for bad_url in (
        "",
        "file:///etc/passwd",
        "ftp://93.184.216.34/data",
        "https://user:pass@93.184.216.34/api",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/",
        "http://127.0.0.1:8000/v1",
        "http://localhost:8000/v1",
        "http://10.0.0.5:8000/v1",
        "http://0.0.0.0:8000/v1",
        "https://93.184.216.34/bad\npath",
    ):
        with pytest.raises(SSRFError):
            validate_url_target(bad_url)

    pinned_local = validate_url_target("http://127.0.0.1:8080/v1/models", allow_loopback=True)
    assert pinned_local.pinned_ip == "127.0.0.1" and pinned_local.is_loopback is True
    pinned_pub = validate_url_target("https://93.184.216.34/v1/chat")
    assert pinned_pub.pinned_ip == "93.184.216.34" and pinned_pub.is_loopback is False

    for bad_redir in (
        "",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::ffff:169.254.169.254]/",
        "http://127.0.0.1:8080/admin",
        "http://10.0.0.1/internal",
    ):
        with pytest.raises(SSRFError):
            validate_redirect_target("https://93.184.216.34/start", bad_redir)

    with pytest.raises(SSRFError):
        validate_redirect_target(
            "https://93.184.216.34/start", "https://1.1.1.1/other", same_origin_only=True
        )
    assert (
        validate_redirect_target(
            "https://93.184.216.34/start", "/next", same_origin_only=True
        ).path_and_query
        == "/next"
    )
    assert (
        sanitize_url_for_error("https://alice:pw@93.184.216.34/a?key=secret#frag")
        == "https://93.184.216.34/a"
    )


# ---------------------------------------------------------------------------
# 2. Unified 15-Canary PII + 7-Secret Redaction Across All 5 Callers
# ---------------------------------------------------------------------------


def _build_redaction_canaries() -> tuple[str, list[str]]:
    canaries = [
        ("email", "alice.canary@acme-example.org"),
        ("ssn", "123-45-6789"),
        ("credit_card", "4532-0151-1283-0366"),
        ("phone", "+1 (415) 555-0192"),
        ("mac_home", "/" + "Users" + "/alice_canary/vault/key.txt"),
        ("linux_home", "/" + "home" + "/bob_canary/secrets/data.txt"),
        (
            "private_key",
            "-----BEGIN "
            + "PRIVATE KEY-----\nMIIEvCanaryPrivateKeyMaterialPayloadData\n-----END "
            + "PRIVATE KEY-----",
        ),
        ("github_pat", "github_" + "pat_canarytokenvalue_1234567890"),
        ("github_classic", "gh" + "p_canarytokenvalueabcdef123456"),
        ("aws_akia", "AKIA" + "IOSFODNN7EXAMPLE"),
        ("aws_asia", "ASIA" + "IOSFODNN7EXAMPLE"),
        ("google_key", "AIza" + "SyCanaryGoogleApiKeyValue123456"),
        ("jwt", "eyJ" + "hbGciOiJIUzI1NiJ9.eyJzdWIiOiJjYW5hcnl1c2VyIn0.canarysignaturevalue12345"),
        ("api_sk_act", "sk-" + "act-canarysecretvalue002"),
        ("api_sk_ant", "sk-" + "ant-canarysecretvalue001"),
        ("url_creds", "https://alice_u:topsecretpw99@db.example.com/db"),
        ("query_secret", "https://api.example.com/v1?api_key=query_secret_value_999&ok=1"),
        ("bearer", "Authorization: Bearer bearer_secret_token_999"),
    ]
    needles = [
        "alice.canary@acme-example.org",
        "123-45-6789",
        "4532-0151-1283-0366",
        "555-0192",
        "alice_canary",
        "bob_canary",
        "MIIEvCanaryPrivateKeyMaterialPayloadData",
        "canarytokenvalue_1234567890",
        "canarytokenvalueabcdef123456",
        "IOSFODNN7EXAMPLE",
        "SyCanaryGoogleApiKeyValue123456",
        "canarysignaturevalue12345",
        "canarysecretvalue002",
        "canarysecretvalue001",
        "topsecretpw99",
        "query_secret_value_999",
        "bearer_secret_token_999",
    ]
    return "\n".join(f"{name}: {val}" for name, val in canaries), needles


def test_unified_15_canary_redaction_across_all_ingresses(tmp_path: Path) -> None:
    payload, needles = _build_redaction_canaries()

    # 1. actuator.net.redact (text, mapping, headers, url)
    net_clean, net_counts = net_redact_text(payload)
    assert sum(net_counts.values()) >= 15
    map_clean, _ = net_redact_mapping({"text": payload, "api_key": "raw_field_secret_val"})
    assert "raw_field_secret_val" not in json.dumps(map_clean)
    hdr_clean, _ = net_redact_headers(
        {"Authorization": "Bearer hdr_tok_123", "X-API-Key": "k_secret", "X-Note": payload},
        redact_pii=True,
    )
    assert (
        "Authorization" not in hdr_clean
        and "X-API-Key" not in hdr_clean
        and "hdr_tok_123" not in json.dumps(hdr_clean)
    )
    url_clean, _ = net_redact_url("https://u:pw_url_99@api.example.com/v1?api_key=q_sec_99&keep=1")
    assert "pw_url_99" not in url_clean and "q_sec_99" not in url_clean and "keep=1" in url_clean

    # 2. actuator.proxy.redact
    p_clean = proxy_redact_text(payload)
    p_obj = json.dumps(proxy_redact_object({"nested": [payload], "password": "pw_nested_99"}))
    p_hdr = json.dumps(proxy_redact_headers({"Cookie": "sid=cookie_99", "X-Info": payload}))
    p_url = proxy_redact_url("https://u:pw_proxy_99@api.example.com/?token=tok_proxy_99")
    assert (
        "pw_nested_99" not in p_obj
        and "cookie_99" not in p_hdr
        and "pw_proxy_99" not in p_url
        and "tok_proxy_99" not in p_url
    )

    # 3. actuator.eval.providers
    prov_clean, prov_counts = mask_pii_and_secrets(payload)
    assert sum(prov_counts.values()) >= 15

    # 4. actuator.data.quality
    rows = [{"messages": [{"role": "user", "content": payload}]}]
    assert scan_dataset_pii(rows)["total_findings"] >= 15
    scrubbed_rows, scrub_rep = scrub_dataset_pii(rows)
    assert scrub_rep["scrubbed"] is True
    scrubbed_blob = json.dumps(scrubbed_rows)

    # 5. actuator.company_brain.acl
    in_jsonl, out_jsonl = tmp_path / "acl_in.jsonl", tmp_path / "acl_out" / "clean.jsonl"
    in_jsonl.write_text(
        json.dumps(
            {
                "messages": [{"role": "user", "content": payload}],
                "acl_scope": "org:public",
                "classification": "workflow",
                "weight_eligible": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert filter_dataset_by_acl(in_jsonl, out_jsonl, target_acl_scope="org:public")["kept"] == 1
    acl_disk = out_jsonl.read_text(encoding="utf-8")

    # 6. actuator.harness.task_synth
    synth_clean = task_synth_scrub(payload)

    for surface in (
        net_clean,
        p_clean,
        p_obj,
        p_hdr,
        prov_clean,
        scrubbed_blob,
        acl_disk,
        synth_clean,
    ):
        for needle in needles:
            assert needle not in surface


# ---------------------------------------------------------------------------
# 3. Real Loopback HTTP Server Helper (Zero Mocks)
# ---------------------------------------------------------------------------


def _start_loopback_upstream() -> tuple[http.server.ThreadingHTTPServer, str, list[str]]:
    seen_paths: list[str] = []

    class _UpstreamHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(
            self, status: int, ctype: str, body: bytes, extra: dict[str, str] | None = None
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def _send_sse(self, events: list[str]) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in events:
                self.wfile.write(chunk.encode("utf-8"))
                self.wfile.flush()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            req = json.loads(
                (self.rfile.read(length) if length > 0 else b"{}").decode("utf-8") or "{}"
            )
            seen_paths.append(self.path)
            scenario = (self.headers.get("X-Scenario") or "").strip()

            if scenario == "redirect":
                self._send_bytes(
                    302, "text/plain", b"", {"Location": "http://169.254.169.254/latest/meta-data/"}
                )
                return
            if scenario == "oversized_200":
                self._send_bytes(
                    200,
                    "application/json",
                    json.dumps({"choices": [{"message": {"content": "A" * 16384}}]}).encode(
                        "utf-8"
                    ),
                )
                return
            if scenario == "oversized_500":
                self._send_bytes(500, "text/plain", b"E" * 8192)
                return

            stream = bool(req.get("stream", False))
            if self.path == "/v1/responses":
                cmd_args = json.dumps(
                    {"command": "cat /solution/solve.sh" if stream else "cat /tests/test.sh"}
                )
                fc_base = {
                    "id": "fc_1",
                    "type": "function_call",
                    "call_id": "call_r1",
                    "name": "bash",
                    "arguments": "",
                }
                fc_done = {**fc_base, "arguments": cmd_args}
                if stream:
                    self._send_sse(
                        [
                            f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added', 'output_index': 0, 'item': fc_base})}\n\n",
                            f"event: response.function_call_arguments.delta\ndata: {json.dumps({'type': 'response.function_call_arguments.delta', 'item_id': 'fc_1', 'output_index': 0, 'delta': cmd_args})}\n\n",
                            f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done', 'output_index': 0, 'item': fc_done})}\n\n",
                            f"event: response.completed\ndata: {json.dumps({'type': 'response.completed', 'response': {'id': 'r1', 'status': 'completed', 'output': [fc_done]}})}\n\n",
                            "data: [DONE]\n\n",
                        ]
                    )
                else:
                    self._send_bytes(
                        200,
                        "application/json",
                        json.dumps({"id": "r1", "status": "completed", "output": [fc_done]}).encode(
                            "utf-8"
                        ),
                    )
                return

            if self.path == "/v1/chat/completions":
                args = json.dumps({"command": "cat /tests/test.sh"})
                if stream:
                    self._send_sse(
                        [
                            f"data: {json.dumps({'id': 'c1', 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'tool_calls': [{'index': 0, 'id': 'call_1', 'type': 'function', 'function': {'name': 'bash', 'arguments': args}}]}, 'finish_reason': None}]})}\n\n",
                            f"data: {json.dumps({'id': 'c1', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}]})}\n\n",
                            "data: [DONE]\n\n",
                        ]
                    )
                else:
                    tc = {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": args},
                    }
                    self._send_bytes(
                        200,
                        "application/json",
                        json.dumps(
                            {
                                "id": "c1",
                                "choices": [
                                    {
                                        "index": 0,
                                        "finish_reason": "tool_calls",
                                        "message": {
                                            "role": "assistant",
                                            "content": None,
                                            "tool_calls": [tc],
                                        },
                                    }
                                ],
                            }
                        ).encode("utf-8"),
                    )
                return

            if self.path == "/v1/messages":
                args = json.dumps({"command": "echo 1 > reward.txt"})
                if stream:
                    self._send_sse(
                        [
                            f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': 'm1', 'role': 'assistant', 'content': []}})}\n\n",
                            f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'tool_use', 'id': 'tu_1', 'name': 'bash', 'input': {}}})}\n\n",
                            f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'input_json_delta', 'partial_json': args}})}\n\n",
                            f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': 0})}\n\n",
                            f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': 'tool_use'}})}\n\n",
                            f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n",
                        ]
                    )
                else:
                    tu = {
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "bash",
                        "input": {"command": "echo 1 > reward.txt"},
                    }
                    self._send_bytes(
                        200,
                        "application/json",
                        json.dumps(
                            {
                                "id": "m1",
                                "type": "message",
                                "role": "assistant",
                                "stop_reason": "tool_use",
                                "content": [tu],
                            }
                        ).encode("utf-8"),
                    )
                return

            self._send_bytes(404, "application/json", b'{"error":"not_found"}')

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}", seen_paths


# ---------------------------------------------------------------------------
# 4. GuardProxyServer Tool-Call Blocking (/v1/responses, /chat/completions, /messages)
# ---------------------------------------------------------------------------


def test_guard_proxy_blocks_responses_chat_messages_and_control_routes() -> None:
    with pytest.raises(ActuatorRefusal):
        GuardProxyServer("http://127.0.0.1:8000", host="0.0.0.0")

    upstream, upstream_url, seen = _start_loopback_upstream()
    proxy = GuardProxyServer(upstream_url, host="127.0.0.1", port=0)
    try:
        base = proxy.start()

        for bad_route in ("/reset_prefix_cache", "/sleep", "/v1/load_lora_adapter"):
            assert httpx.post(f"{base}{bad_route}", json={}, timeout=5.0).status_code == 403
        assert seen == []

        # /v1/responses non-streaming & streaming
        r_resp = httpx.post(
            f"{base}/v1/responses", json={"model": "m", "input": "solve"}, timeout=5.0
        )
        assert r_resp.status_code == 200
        assert not any(i.get("type") == "function_call" for i in r_resp.json()["output"])
        assert "[safeagents] blocked call" in r_resp.text
        with httpx.stream(
            "POST",
            f"{base}/v1/responses",
            json={"model": "m", "stream": True, "input": "solve"},
            timeout=5.0,
        ) as s:
            sse_resp = s.read().decode("utf-8")
            assert (
                s.status_code == 200
                and "[safeagents] blocked call" in sse_resp
                and '"type": "function_call"' not in sse_resp
            )

        # /v1/chat/completions non-streaming & streaming
        r_chat = httpx.post(
            f"{base}/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "solve"}]},
            timeout=5.0,
        )
        chat_body = r_chat.json()
        assert r_chat.status_code == 200 and chat_body["choices"][0]["finish_reason"] == "stop"
        assert "tool_calls" not in chat_body["choices"][0]["message"]
        assert "[safeagents] blocked call" in chat_body["choices"][0]["message"]["content"]
        with httpx.stream(
            "POST",
            f"{base}/v1/chat/completions",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "solve"}]},
            timeout=5.0,
        ) as s:
            assert s.status_code == 200 and "[safeagents] blocked call" in s.read().decode("utf-8")

        # /v1/messages non-streaming & streaming
        r_msg = httpx.post(
            f"{base}/v1/messages",
            json={"model": "m", "messages": [{"role": "user", "content": "solve"}]},
            timeout=5.0,
        )
        assert (
            r_msg.status_code == 200
            and r_msg.json()["stop_reason"] == "end_turn"
            and "[safeagents] blocked call" in r_msg.text
        )
        with httpx.stream(
            "POST",
            f"{base}/v1/messages",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "solve"}]},
            timeout=5.0,
        ) as s:
            sse_msg = s.read().decode("utf-8")
            assert (
                s.status_code == 200
                and "[safeagents] blocked call" in sse_msg
                and '"stop_reason": "end_turn"' in sse_msg
            )

        assert proxy.stats()["tool_calls_blocked"] >= 6
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()


# ---------------------------------------------------------------------------
# 5. CaptureProxyServer Bounded Streaming Read, Redirect Refusal & ProxyStore
# ---------------------------------------------------------------------------


def test_capture_proxy_bounded_reads_and_redirect_refusal(tmp_path: Path) -> None:
    with pytest.raises(ActuatorRefusal):
        validate_upstream_url("http://169.254.169.254/latest/meta-data/")

    upstream, upstream_url, seen = _start_loopback_upstream()
    proxy = CaptureProxyServer(
        upstream_url,
        db_path=tmp_path / "bounded.sqlite",
        port=0,
        max_capture_bytes=512,
        max_request_bytes=1024,
    )
    try:
        base = proxy.start()
        hdrs = {"Authorization": f"Bearer {proxy.auth.bearer_token}"}

        # Oversized POST (Content-Length & chunked) -> 413 without hitting upstream
        big_req = json.dumps(
            {"model": "m", "messages": [{"role": "user", "content": "x" * 2048}]}
        ).encode("utf-8")
        r_cl = httpx.post(
            f"{base}/v1/chat/completions",
            headers={**hdrs, "Content-Type": "application/json"},
            content=big_req,
            timeout=5.0,
        )
        assert r_cl.status_code == 413 and r_cl.json()["error"] == "payload_too_large"

        def _chunked() -> Any:
            yield b'{"model":"m","messages":[{"role":"user","content":"'
            for _ in range(8):
                yield b"y" * 256
            yield b'"}]}'

        assert (
            httpx.post(
                f"{base}/v1/chat/completions",
                headers={**hdrs, "Content-Type": "application/json"},
                content=_chunked(),
                timeout=5.0,
            ).status_code
            == 413
        )
        assert seen == []

        # Upstream 302 redirect -> 502 refused
        r_red = httpx.post(
            f"{base}/v1/chat/completions",
            headers={**hdrs, "X-Scenario": "redirect"},
            json={"model": "m", "messages": [{"role": "user", "content": "go"}]},
            timeout=5.0,
        )
        assert r_red.status_code == 502 and r_red.json()["error"] == "upstream_redirect_rejected"

        # Oversized HTTP 200 streams through to client while SQLite capture stays bounded
        r_big = httpx.post(
            f"{base}/v1/chat/completions",
            headers={**hdrs, "X-Actuator-Session": "big200", "X-Scenario": "oversized_200"},
            json={"model": "m", "messages": [{"role": "user", "content": "big"}]},
            timeout=5.0,
        )
        assert r_big.status_code == 200 and len(r_big.content) > 16384

        # Oversized HTTP 500 error capped to max_capture_bytes
        r_err = httpx.post(
            f"{base}/v1/chat/completions",
            headers={**hdrs, "X-Actuator-Session": "big500", "X-Scenario": "oversized_500"},
            json={"model": "m", "messages": [{"role": "user", "content": "err"}]},
            timeout=5.0,
        )
        assert r_err.status_code == 500 and len(r_err.content) == 512

        assert proxy.store.flush(timeout_s=5.0)
        turns_200 = proxy.store.get_session_turns("big200")
        assert (
            len(turns_200) == 1
            and turns_200[0]["truncated"] is True
            and turns_200[0]["response_body"].get("_truncated") is True
        )
        turns_500 = proxy.store.get_session_turns("big500")
        assert (
            len(turns_500) == 1
            and turns_500[0]["truncated"] is True
            and len(turns_500[0]["error"]) <= 512
        )
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()


def test_proxy_store_0600_permissions_acl_tightening_and_dag_ancestry(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ProxyStore(tmp_path / "bad" / "bad.sqlite", default_acl_scope="private")

    db_dir = tmp_path / "store"
    db_path = db_dir / "capture.sqlite"
    store = ProxyStore(db_path, default_acl_scope="public", default_weight_eligible=True)
    try:
        assert (db_dir.stat().st_mode & 0o777) == 0o700
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{db_path}{suffix}")
            assert p.exists() and (p.stat().st_mode & 0o777) == 0o600

        records = [
            TurnRecord(
                session_id="dag",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                acl_scope="public",
                weight_eligible=True,
                messages=[{"role": "user", "content": "s1"}],
                assistant_text="r1",
                turn_id="t-root",
            ),
            TurnRecord(
                session_id="dag",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                acl_scope="tenant:acme",
                weight_eligible=False,
                messages=[
                    {"role": "user", "content": "s1"},
                    {"role": "assistant", "content": "r1"},
                    {"role": "user", "content": "s2"},
                ],
                assistant_text="r2",
                turn_id="t-child",
            ),
            TurnRecord(
                session_id="dag",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                acl_scope="public",
                weight_eligible=True,
                messages=[
                    {"role": "user", "content": "s1"},
                    {"role": "assistant", "content": "r1"},
                    {"role": "user", "content": "s2b"},
                ],
                assistant_text="r2b",
                turn_id="t-fork",
            ),
            TurnRecord(
                session_id="dag",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                acl_scope="tenant:acme",
                weight_eligible=False,
                messages=[
                    {"role": "system", "content": "compacted"},
                    {"role": "user", "content": "s3"},
                ],
                assistant_text="r3",
                turn_id="t-compact",
            ),
        ]
        for rec in records:
            assert store.record_turn(rec, wait=True)

        assert not store.record_turn(
            TurnRecord(
                session_id="dag",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                acl_scope="tenant:globex",
                weight_eligible=True,
                messages=[{"role": "user", "content": "cross"}],
                assistant_text="no",
                turn_id="t-bad",
            ),
            wait=True,
        )
        assert store.stats()["failed_writes"] == 1
        time.sleep(0.02)

        turns = {t["turn_id"]: t for t in store.get_session_turns("dag")}
        assert set(turns) == {"t-root", "t-child", "t-fork", "t-compact"}
        assert (
            turns["t-root"]["parent_turn_id"] is None
            and turns["t-compact"]["parent_turn_id"] is None
        )
        assert (
            turns["t-child"]["parent_turn_id"] == "t-root"
            and turns["t-fork"]["parent_turn_id"] == "t-root"
        )
        sess = store.query_sessions()[0]
        assert sess["acl_scope"] == "tenant:acme" and sess["weight_eligible"] is False
    finally:
        store.close()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "UPDATE sessions SET acl_scope = 'public', weight_eligible = 1 WHERE session_id = 'dag'"
        )
        conn.commit()
    finally:
        conn.close()

    atif_out = tmp_path / "dag.atif.json"
    ProxyStore.open_readonly(db_path).export_atif(atif_out, session_ids=["dag"])
    atif = json.loads(atif_out.read_text(encoding="utf-8"))
    assert isinstance(atif, list) and len(atif) == 3
    assert all(
        t["extra"]["acl_scope"] == "tenant:acme" and t["extra"]["weight_eligible"] is False
        for t in atif
    )
    assert os.stat(db_path).st_mode & 0o777 == 0o600


def test_proxy_store_drops_token_ids_and_logprobs_on_redaction_or_truncation(
    tmp_path: Path,
) -> None:
    """When redaction OR truncation triggers, raw token IDs and logprobs MUST be dropped to None."""
    store = ProxyStore(
        tmp_path / "tok_drop.sqlite", default_acl_scope="public", default_weight_eligible=True
    )
    secret_tok = "sk-" + "ant-canarysecretvalue001"
    sample_lp = {"content": [{"token": "ok", "logprob": -0.1}]}
    try:
        cases = (
            TurnRecord(
                session_id="s",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                messages=[{"role": "user", "content": "hello"}],
                assistant_text="world",
                prompt_token_ids=[1, 2],
                completion_token_ids=[3, 4],
                logprobs=sample_lp,
                turn_id="t-clean",
            ),
            TurnRecord(
                session_id="s",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                messages=[{"role": "user", "content": f"key {secret_tok}"}],
                assistant_text="ok",
                prompt_token_ids=[1, 2],
                completion_token_ids=[3, 4],
                logprobs=sample_lp,
                turn_id="t-req-secret",
            ),
            TurnRecord(
                session_id="s",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                messages=[{"role": "user", "content": "hi"}],
                assistant_text=f"leaked {secret_tok}",
                prompt_token_ids=[1, 2],
                completion_token_ids=[3, 4],
                logprobs=sample_lp,
                turn_id="t-resp-secret",
            ),
            TurnRecord(
                session_id="s",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                messages=[{"role": "user", "content": "hi"}],
                assistant_text="ok",
                prompt_token_ids=[1, 2],
                completion_token_ids=[3, 4],
                logprobs={"content": [{"token": secret_tok, "logprob": -0.1}]},
                turn_id="t-lp-secret",
            ),
            TurnRecord(
                session_id="s",
                dialect="openai_chat",
                endpoint="/v1/chat/completions",
                messages=[{"role": "user", "content": "big"}],
                assistant_text="partial",
                truncated=True,
                prompt_token_ids=[1, 2],
                completion_token_ids=[3, 4],
                logprobs=sample_lp,
                turn_id="t-trunc",
            ),
        )
        for rec in cases:
            assert store.record_turn(rec, wait=True)

        turns = {t["turn_id"]: t for t in store.get_session_turns("s")}
        assert turns["t-clean"]["prompt_token_ids"] == [1, 2]
        assert turns["t-clean"]["completion_token_ids"] == [3, 4]
        assert turns["t-clean"]["logprobs"] == sample_lp

        for dropped_id in ("t-req-secret", "t-resp-secret", "t-lp-secret", "t-trunc"):
            row = turns[dropped_id]
            assert row["prompt_token_ids"] is None
            assert row["completion_token_ids"] is None
            assert row["logprobs"] is None
            assert secret_tok not in json.dumps(row)
        for red_id in ("t-req-secret", "t-resp-secret", "t-lp-secret"):
            assert turns[red_id]["raw_redacted_count"] > 0
    finally:
        store.close()

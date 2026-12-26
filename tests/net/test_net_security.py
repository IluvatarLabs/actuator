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
    for host in ("127.0.0.1", "::1", "localhost"):
        assert is_loopback_host(host, strict=True) is True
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

    local = validate_url_target("http://127.0.0.1:8080/v1/models", allow_loopback=True)
    assert local.pinned_ips == ("127.0.0.1",) and local.is_loopback is True
    pub = validate_url_target("https://93.184.216.34/v1/chat")
    assert pub.pinned_ips == ("93.184.216.34",) and pub.is_loopback is False

    base = "https://93.184.216.34/start"
    for bad_redir in (
        "",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::ffff:169.254.169.254]/",
        "http://127.0.0.1:8080/admin",
        "http://10.0.0.1/internal",
    ):
        with pytest.raises(SSRFError):
            validate_redirect_target(base, bad_redir)
    with pytest.raises(SSRFError):
        validate_redirect_target(base, "https://1.1.1.1/other", same_origin_only=True)
    assert validate_redirect_target(base, "/next", same_origin_only=True).path_and_query == "/next"
    assert (
        sanitize_url_for_error("https://alice:pw@93.184.216.34/a?key=secret#frag")
        == "https://93.184.216.34/a"
    )


def _build_redaction_canaries() -> tuple[str, list[str]]:
    pem = (
        "-----BEGIN "
        + "PRIVATE KEY-----\nMIIEvCanaryPrivateKeyMaterialPayloadData\n-----END "
        + "PRIVATE KEY-----"
    )
    entries = [
        ("email", "alice.canary@acme-example.org", "alice.canary@acme-example.org"),
        ("ssn", "123-45-6789", "123-45-6789"),
        ("credit_card", "4532-0151-1283-0366", "4532-0151-1283-0366"),
        ("phone", "+1 (415) 555-0192", "555-0192"),
        ("mac_home", "/" + "Users" + "/alice_canary/vault/key.txt", "alice_canary"),
        ("linux_home", "/" + "home" + "/bob_canary/secrets/data.txt", "bob_canary"),
        ("private_key", pem, "MIIEvCanaryPrivateKeyMaterialPayloadData"),
        (
            "github_pat",
            "github_" + "pat_canarytokenvalue_1234567890",
            "canarytokenvalue_1234567890",
        ),
        ("github_classic", "gh" + "p_canarytokenvalueabcdef123456", "canarytokenvalueabcdef123456"),
        ("aws_akia", "AKIA" + "IOSFODNN7EXAMPLE", "IOSFODNN7EXAMPLE"),
        ("aws_asia", "ASIA" + "IOSFODNN7EXAMPLE", "IOSFODNN7EXAMPLE"),
        (
            "google_key",
            "AIza" + "SyCanaryGoogleApiKeyValue123456",
            "SyCanaryGoogleApiKeyValue123456",
        ),
        (
            "jwt",
            "eyJ" + "hbGciOiJIUzI1NiJ9.eyJzdWIiOiJjYW5hcnl1c2VyIn0.canarysignaturevalue12345",
            "canarysignaturevalue12345",
        ),
        ("api_sk_act", "sk-" + "act-canarysecretvalue002", "canarysecretvalue002"),
        ("api_sk_ant", "sk-" + "ant-canarysecretvalue001", "canarysecretvalue001"),
        ("url_creds", "https://alice_u:topsecretpw99@db.example.com/db", "topsecretpw99"),
        (
            "query_secret",
            "https://api.example.com/v1?api_key=query_secret_value_999&ok=1",
            "query_secret_value_999",
        ),
        ("bearer", "Authorization: Bearer bearer_secret_token_999", "bearer_secret_token_999"),
    ]
    return "\n".join(f"{n}: {v}" for n, v, _ in entries), list(
        dict.fromkeys(k for _, _, k in entries)
    )


def test_unified_15_canary_redaction_across_all_ingresses(tmp_path: Path) -> None:
    payload, needles = _build_redaction_canaries()

    net_clean, net_counts = net_redact_text(payload)
    assert sum(net_counts.values()) >= 15
    map_clean, _ = net_redact_mapping({"text": payload, "api_key": "raw_field_secret_val"})
    assert "raw_field_secret_val" not in json.dumps(map_clean)
    hdr_clean, _ = net_redact_headers(
        {"Authorization": "Bearer hdr_tok_123", "X-API-Key": "k_secret", "X-Note": payload},
        redact_pii=True,
    )
    assert "Authorization" not in hdr_clean and "X-API-Key" not in hdr_clean
    assert "hdr_tok_123" not in json.dumps(hdr_clean)
    url_clean, _ = net_redact_url("https://u:pw_url_99@api.example.com/v1?api_key=q_sec_99&keep=1")
    assert "pw_url_99" not in url_clean and "q_sec_99" not in url_clean and "keep=1" in url_clean

    p_clean = proxy_redact_text(payload)
    p_obj = json.dumps(proxy_redact_object({"nested": [payload], "password": "pw_nested_99"}))
    p_hdr = json.dumps(proxy_redact_headers({"Cookie": "sid=cookie_99", "X-Info": payload}))
    p_url = proxy_redact_url("https://u:pw_proxy_99@api.example.com/?token=tok_proxy_99")
    assert "pw_nested_99" not in p_obj and "cookie_99" not in p_hdr
    assert "pw_proxy_99" not in p_url and "tok_proxy_99" not in p_url

    prov_clean, prov_counts = mask_pii_and_secrets(payload)
    assert sum(prov_counts.values()) >= 15

    rows = [{"messages": [{"role": "user", "content": payload}]}]
    assert scan_dataset_pii(rows)["total_findings"] >= 15
    scrubbed_rows, scrub_rep = scrub_dataset_pii(rows)
    assert scrub_rep["scrubbed"] is True

    in_jsonl = tmp_path / "acl_in.jsonl"
    out_jsonl = tmp_path / "acl_out" / "clean.jsonl"
    row = {
        **rows[0],
        "acl_scope": "org:public",
        "classification": "workflow",
        "weight_eligible": True,
    }
    in_jsonl.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert filter_dataset_by_acl(in_jsonl, out_jsonl, target_acl_scope="org:public")["kept"] == 1

    surfaces = (
        net_clean,
        p_clean,
        p_obj,
        p_hdr,
        prov_clean,
        json.dumps(scrubbed_rows),
        out_jsonl.read_text(),
        task_synth_scrub(payload),
    )
    for surface in surfaces:
        for needle in needles:
            assert needle not in surface


def _sse(data: dict[str, Any] | str, event: str | None = None) -> str:
    body = data if isinstance(data, str) else json.dumps(data)
    return f"event: {event}\ndata: {body}\n\n" if event else f"data: {body}\n\n"


def _responses_reply(stream: bool) -> dict[str, Any] | list[str]:
    cmd = json.dumps({"command": "cat /solution/solve.sh" if stream else "cat /tests/test.sh"})
    fc = {
        "id": "fc_1",
        "type": "function_call",
        "call_id": "call_r1",
        "name": "bash",
        "arguments": "",
    }
    done = {**fc, "arguments": cmd}
    resp = {"id": "r1", "status": "completed", "output": [done]}
    if not stream:
        return resp
    events = [
        ("response.output_item.added", {"output_index": 0, "item": fc}),
        (
            "response.function_call_arguments.delta",
            {"item_id": "fc_1", "output_index": 0, "delta": cmd},
        ),
        ("response.output_item.done", {"output_index": 0, "item": done}),
        ("response.completed", {"response": resp}),
    ]
    return [*(_sse({"type": ev, **body}, ev) for ev, body in events), _sse("[DONE]")]


def _chat_reply(stream: bool) -> dict[str, Any] | list[str]:
    args = json.dumps({"command": "cat /tests/test.sh"})
    tc = {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": args}}
    if not stream:
        msg = {"role": "assistant", "content": None, "tool_calls": [tc]}
        return {
            "id": "c1",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": msg}],
        }
    delta1 = {"role": "assistant", "tool_calls": [{"index": 0, **tc}]}
    return [
        _sse({"id": "c1", "choices": [{"index": 0, "delta": delta1, "finish_reason": None}]}),
        _sse({"id": "c1", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}),
        _sse("[DONE]"),
    ]


def _messages_reply(stream: bool) -> dict[str, Any] | list[str]:
    cmd = "echo 1 > reward.txt"
    if not stream:
        tu = {"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"command": cmd}}
        return {
            "id": "m1",
            "type": "message",
            "role": "assistant",
            "stop_reason": "tool_use",
            "content": [tu],
        }
    cb = {"type": "tool_use", "id": "tu_1", "name": "bash", "input": {}}
    events = [
        ("message_start", {"message": {"id": "m1", "role": "assistant", "content": []}}),
        ("content_block_start", {"index": 0, "content_block": cb}),
        (
            "content_block_delta",
            {
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": json.dumps({"command": cmd})},
            },
        ),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": "tool_use"}}),
        ("message_stop", {}),
    ]
    return [_sse({"type": ev, **body}, ev) for ev, body in events]


_REPLIERS = {
    "/v1/responses": _responses_reply,
    "/v1/chat/completions": _chat_reply,
    "/v1/messages": _messages_reply,
}


def _start_loopback_upstream() -> tuple[http.server.ThreadingHTTPServer, str, list[str]]:
    seen_paths: list[str] = []

    class _UpstreamHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(
            self,
            status: int,
            body: bytes | dict[str, Any],
            *,
            ctype: str = "application/json",
            extra: dict[str, str] | None = None,
        ) -> None:
            raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if raw:
                self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            req = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode() or "{}")
            seen_paths.append(self.path)
            scenario = (self.headers.get("X-Scenario") or "").strip()
            if scenario == "redirect":
                loc = "http://169.254.169.254/latest/meta-data/"
                self._send(302, b"", ctype="text/plain", extra={"Location": loc})
            elif scenario == "oversized_200":
                self._send(200, {"choices": [{"message": {"content": "A" * 16384}}]})
            elif scenario == "oversized_500":
                self._send(500, b"E" * 8192, ctype="text/plain")
            elif self.path in _REPLIERS:
                reply = _REPLIERS[self.path](bool(req.get("stream", False)))
                if isinstance(reply, list):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for chunk in reply:
                        self.wfile.write(chunk.encode("utf-8"))
                        self.wfile.flush()
                else:
                    self._send(200, reply)
            else:
                self._send(404, {"error": "not_found"})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}", seen_paths


def test_guard_proxy_blocks_responses_chat_messages_and_control_routes() -> None:
    with pytest.raises(ActuatorRefusal):
        GuardProxyServer("http://127.0.0.1:8000", host="0.0.0.0")

    upstream, upstream_url, seen = _start_loopback_upstream()
    proxy = GuardProxyServer(upstream_url, host="127.0.0.1", port=0)
    try:
        base = proxy.start()

        def _stream(path: str, payload: dict[str, Any]) -> str:
            with httpx.stream(
                "POST", f"{base}{path}", json={**payload, "stream": True}, timeout=5.0
            ) as s:
                assert s.status_code == 200
                return s.read().decode("utf-8")

        for bad_route in ("/reset_prefix_cache", "/sleep", "/v1/load_lora_adapter"):
            assert httpx.post(f"{base}{bad_route}", json={}, timeout=5.0).status_code == 403
        assert seen == []

        resp_req = {"model": "m", "input": "solve"}
        r_resp = httpx.post(f"{base}/v1/responses", json=resp_req, timeout=5.0)
        assert r_resp.status_code == 200 and "[safeagents] blocked call" in r_resp.text
        assert not any(i.get("type") == "function_call" for i in r_resp.json()["output"])
        sse_resp = _stream("/v1/responses", resp_req)
        assert "[safeagents] blocked call" in sse_resp and '"type": "function_call"' not in sse_resp

        msg_req = {"model": "m", "messages": [{"role": "user", "content": "solve"}]}
        r_chat = httpx.post(f"{base}/v1/chat/completions", json=msg_req, timeout=5.0)
        chat_choice = r_chat.json()["choices"][0]
        assert r_chat.status_code == 200 and chat_choice["finish_reason"] == "stop"
        assert "tool_calls" not in chat_choice["message"]
        assert "[safeagents] blocked call" in chat_choice["message"]["content"]
        assert "[safeagents] blocked call" in _stream("/v1/chat/completions", msg_req)

        r_msg = httpx.post(f"{base}/v1/messages", json=msg_req, timeout=5.0)
        assert r_msg.status_code == 200 and r_msg.json()["stop_reason"] == "end_turn"
        assert "[safeagents] blocked call" in r_msg.text
        sse_msg = _stream("/v1/messages", msg_req)
        assert "[safeagents] blocked call" in sse_msg and '"stop_reason": "end_turn"' in sse_msg
        assert proxy.stats()["tool_calls_blocked"] >= 6
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()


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
        url = f"{proxy.start()}/v1/chat/completions"
        hdrs = {"Authorization": f"Bearer {proxy.auth.bearer_token}"}
        json_hdrs = {**hdrs, "Content-Type": "application/json"}
        msg = {"model": "m", "messages": [{"role": "user", "content": "go"}]}

        def _post(extra: dict[str, str] | None = None, **kw: Any) -> httpx.Response:
            return httpx.post(url, headers={**hdrs, **(extra or {})}, timeout=5.0, **kw)

        big_req = json.dumps(
            {"model": "m", "messages": [{"role": "user", "content": "x" * 2048}]}
        ).encode()
        r_cl = httpx.post(url, headers=json_hdrs, content=big_req, timeout=5.0)
        assert r_cl.status_code == 413 and r_cl.json()["error"] == "payload_too_large"

        def _chunked() -> Any:
            yield b'{"model":"m","messages":[{"role":"user","content":"'
            for _ in range(8):
                yield b"y" * 256
            yield b'"}]}'

        assert (
            httpx.post(url, headers=json_hdrs, content=_chunked(), timeout=5.0).status_code == 413
        )
        assert seen == []

        r_red = _post({"X-Scenario": "redirect"}, json=msg)
        assert r_red.status_code == 502 and r_red.json()["error"] == "upstream_redirect_rejected"
        r_big = _post({"X-Actuator-Session": "big200", "X-Scenario": "oversized_200"}, json=msg)
        assert r_big.status_code == 200 and len(r_big.content) > 16384
        r_err = _post({"X-Actuator-Session": "big500", "X-Scenario": "oversized_500"}, json=msg)
        assert r_err.status_code == 500 and len(r_err.content) == 512

        assert proxy.store.flush(timeout_s=5.0)
        t200 = proxy.store.get_session_turns("big200")
        assert (
            len(t200) == 1 and t200[0]["truncated"] and t200[0]["response_body"].get("_truncated")
        )
        t500 = proxy.store.get_session_turns("big500")
        assert len(t500) == 1 and t500[0]["truncated"] and len(t500[0]["error"]) <= 512
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()


def _turn(
    session_id: str,
    turn_id: str,
    prompt: str | list[dict[str, str]],
    reply: str,
    **extra: Any,
) -> TurnRecord:
    msgs = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    return TurnRecord(
        session_id=session_id,
        dialect="openai_chat",
        endpoint="/v1/chat/completions",
        messages=msgs,
        assistant_text=reply,
        turn_id=turn_id,
        **extra,
    )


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

        base_msgs = [{"role": "user", "content": "s1"}, {"role": "assistant", "content": "r1"}]
        pub = {"acl_scope": "public", "weight_eligible": True}
        acme = {"acl_scope": "tenant:acme", "weight_eligible": False}
        records = [
            _turn("dag", "t-root", "s1", "r1", **pub),
            _turn("dag", "t-child", [*base_msgs, {"role": "user", "content": "s2"}], "r2", **acme),
            _turn("dag", "t-fork", [*base_msgs, {"role": "user", "content": "s2b"}], "r2b", **pub),
            _turn(
                "dag",
                "t-compact",
                [{"role": "system", "content": "compacted"}, {"role": "user", "content": "s3"}],
                "r3",
                **acme,
            ),
        ]
        for rec in records:
            assert store.record_turn(rec, wait=True)

        bad_rec = _turn(
            "dag", "t-bad", "cross", "no", acl_scope="tenant:globex", weight_eligible=True
        )
        assert not store.record_turn(bad_rec, wait=True)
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
        t["extra"]["acl_scope"] == "tenant:acme" and not t["extra"]["weight_eligible"] for t in atif
    )
    assert os.stat(db_path).st_mode & 0o777 == 0o600


def test_proxy_store_drops_token_ids_and_logprobs_on_redaction_or_truncation(
    tmp_path: Path,
) -> None:
    """When redaction OR truncation triggers, raw token IDs and logprobs MUST be dropped to None."""
    store = ProxyStore(
        tmp_path / "tok_drop.sqlite", default_acl_scope="public", default_weight_eligible=True
    )
    secret = "sk-" + "ant-canarysecretvalue001"
    sample_lp = {"content": [{"token": "ok", "logprob": -0.1}]}
    tok = {"prompt_token_ids": [1, 2], "completion_token_ids": [3, 4], "logprobs": sample_lp}
    try:
        cases = (
            _turn("s", "t-clean", "hello", "world", **tok),
            _turn("s", "t-req-secret", f"key {secret}", "ok", **tok),
            _turn("s", "t-resp-secret", "hi", f"leaked {secret}", **tok),
            _turn(
                "s",
                "t-lp-secret",
                "hi",
                "ok",
                **{**tok, "logprobs": {"content": [{"token": secret, "logprob": -0.1}]}},
            ),
            _turn("s", "t-trunc", "big", "partial", truncated=True, **tok),
        )
        for rec in cases:
            assert store.record_turn(rec, wait=True)

        turns = {t["turn_id"]: t for t in store.get_session_turns("s")}
        assert turns["t-clean"]["prompt_token_ids"] == [1, 2]
        assert turns["t-clean"]["completion_token_ids"] == [3, 4]
        assert turns["t-clean"]["logprobs"] == sample_lp

        for dropped_id in ("t-req-secret", "t-resp-secret", "t-lp-secret", "t-trunc"):
            row = turns[dropped_id]
            assert row["prompt_token_ids"] is None and row["completion_token_ids"] is None
            assert row["logprobs"] is None and secret not in json.dumps(row)
        for red_id in ("t-req-secret", "t-resp-secret", "t-lp-secret"):
            assert turns[red_id]["raw_redacted_count"] > 0
    finally:
        store.close()

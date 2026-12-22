"""Standalone BYO-agent 4-dialect capture proxy over :mod:`actuator.proxy.relay`.

Pure stdlib at module import time; delegates Starlette/Uvicorn/httpx transport,
bounded streaming reads, and SSRF-pinned upstream forwarding to :mod:`actuator.proxy.relay`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import threading
import time
import urllib.parse
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

from actuator.errors import ActuatorRefusal
from actuator.net.auth import (
    API_KEY_HEADERS,
    constant_time_equal,
    extract_bearer_token,
    generate_token,
    sign_hmac_sha256,
    verify_hmac_sha256,
)
from actuator.proxy.dialects import (
    MAX_CAPTURE_BYTES,
    apply_vllm_token_id_injection,
    create_stream_assembler,
    detect_dialect,
    parse_request,
    parse_response,
)
from actuator.proxy.redact import (
    SENSITIVE_HEADERS,
    SENSITIVE_QUERY_KEYS,
    RedactionStats,
    redact_object,
    redact_text,
    redact_url,
)
from actuator.proxy.relay import (
    HOP_BY_HOP_HEADERS,
    STRIP_RESPONSE_HEADERS,
    AsyncClientPool,
    Utf8LineDecoder,
    UvicornServerRunner,
    build_starlette_app,
    filter_headers,
    is_safe_canonical_path,
    is_strict_loopback_host,
    json_response,
    raw_response,
    read_bounded_prefix,
    read_bounded_request_body,
    read_bounded_response,
    require_relay_deps,
    resolve_pinned_upstream,
    streaming_response,
    validate_bind_host,
    validate_upstream_base_url,
)
from actuator.proxy.store import DEFAULT_ACL_SCOPE, ProxyStore, TurnRecord
from actuator.recipes.stages import validate_acl_scope

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "EXACT_ALLOWED_PROXY_PATHS",
    "CaptureProxyServer",
    "ProxyAuthManager",
    "VerifiedAuth",
    "is_allowed_proxy_path",
    "is_strict_loopback_host",
    "validate_upstream_url",
]

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_MAX_REQUEST_BYTES = 32 * 1024 * 1024
EXACT_ALLOWED_PROXY_PATHS: frozenset[str] = frozenset(
    {
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/models",
        "/healthz",
    }
)
_GOOGLE_ALLOWED_PATH_RE = re.compile(
    r"^/v1beta/models/[a-zA-Z0-9._-]+:(?:generateContent|streamGenerateContent)$"
)
_SAFE_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")
_SAFE_HMAC_SESSION_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_HEX_RE = re.compile(r"^[0-9a-f]{32,128}$")
_GUARDED_PATHS: frozenset[str] = frozenset(
    {"/v1/chat/completions", "/v1/messages", "/v1/responses"}
)
_GUARD_ALLOWED_PATHS: frozenset[str] = frozenset(
    {"/v1/models", "/v1/chat/completions", "/v1/messages"}
)


def is_allowed_proxy_path(path: str, raw_path: bytes | str | None = None) -> bool:
    """Default-deny allowlist validating both ASGI ``raw_path`` and canonical ``path``."""
    return is_safe_canonical_path(
        path,
        raw_path,
        exact_paths=EXACT_ALLOWED_PROXY_PATHS,
        regex_patterns=(_GOOGLE_ALLOWED_PATH_RE,),
    )


def validate_upstream_url(
    url: str, *, allow_loopback: bool = True, allow_private: bool = True, resolve_dns: bool = True
) -> str:
    """Validate an upstream inference base URL against SSRF and cloud metadata targets."""
    return validate_upstream_base_url(
        url,
        allow_loopback=allow_loopback,
        allow_private=allow_private,
        resolve_dns=resolve_dns,
        strip_suffixes=("/v1", "/v1beta"),
    )


@dataclass(frozen=True)
class VerifiedAuth:
    """Identity extracted from a verified proxy bearer or HMAC session token."""

    session_id: str | None
    method: Literal["bearer", "hmac"]


class ProxyAuthManager:
    """Constant-time bearer and HMAC-SHA256 session token verifier."""

    def __init__(self, *, bearer_token: str | None = None, hmac_secret: str | None = None) -> None:
        resolved_bearer = (
            generate_token(32, prefix="sk-act-")
            if bearer_token is None
            else str(bearer_token).strip()
        )
        if not resolved_bearer:
            raise ValueError("bearer_token must be a non-empty string")
        resolved_hmac = str(hmac_secret).strip() if hmac_secret is not None else resolved_bearer
        if not resolved_hmac:
            raise ValueError("hmac_secret must be a non-empty string")
        self._bearer_token = resolved_bearer
        self._hmac_secret = resolved_hmac

    @property
    def bearer_token(self) -> str:
        return self._bearer_token

    def __repr__(self) -> str:
        return "ProxyAuthManager(bearer_token='<redacted>', hmac_secret='<redacted>')"

    def issue_session_token(self, session_id: str) -> str:
        """Mint ``sk-act-<session>.<mac>`` signed with HMAC-SHA256."""
        cleaned = str(session_id or "").strip()
        if not _SAFE_HMAC_SESSION_RE.fullmatch(cleaned):
            raise ValueError(
                f"invalid session_id {session_id!r}; expected 1-64 [a-zA-Z0-9_-] characters"
            )
        return f"sk-act-{cleaned}.{sign_hmac_sha256(self._hmac_secret, f'sk-act:{cleaned}')}"

    def verify(self, token: str | None) -> VerifiedAuth | None:
        """Verify ``token`` in constant time as an HMAC session token or bearer token."""
        if not isinstance(token, str) or not token or any(ch.isspace() for ch in token):
            return None
        if token.startswith("sk-act-") and "." in token:
            head, mac = token.rsplit(".", 1)
            sid = head[len("sk-act-") :]
            if (
                _SAFE_HMAC_SESSION_RE.fullmatch(sid)
                and _HEX_RE.fullmatch(mac)
                and verify_hmac_sha256(self._hmac_secret, f"sk-act:{sid}", mac)
            ):
                return VerifiedAuth(session_id=sid, method="hmac")
        return (
            VerifiedAuth(session_id=None, method="bearer")
            if constant_time_equal(token, self._bearer_token)
            else None
        )


def _extract_client_token(
    headers: Mapping[str, str], query_pairs: Sequence[tuple[str, str]]
) -> str | None:
    tok = extract_bearer_token(headers, extra_headers=API_KEY_HEADERS)
    if tok:
        return tok
    return next(
        (
            v.strip()
            for k, v in query_pairs
            if k.strip().lower() in ("key", "api_key", "apikey") and v.strip()
        ),
        None,
    )


def _strip_sensitive_query(query_string: str) -> str:
    if not query_string:
        return ""
    pairs = urllib.parse.parse_qsl(query_string, keep_blank_values=True)
    return urllib.parse.urlencode(
        [(k, v) for k, v in pairs if k.strip().lower() not in SENSITIVE_QUERY_KEYS]
    )


def _select_session_id(
    verified: VerifiedAuth, headers: Mapping[str, str], default_session_id: str
) -> str:
    if verified.session_id:
        return verified.session_id
    for hname in ("x-actuator-session", "x-session-id"):
        cand = headers.get(hname, "").strip()
        if cand and _SAFE_SESSION_ID_RE.fullmatch(cand):
            return cand
    return default_session_id


def _try_parse_json_dict(raw: bytes) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        decoded = json.loads(raw.decode("utf-8"))
        return decoded if isinstance(decoded, dict) else None
    except (UnicodeDecodeError, ValueError):
        return None


@dataclass
class _PreparedProxyCall:
    path: str
    method: str
    dialect: str
    session_id: str
    model: str
    stored_endpoint: str
    safe_query: str
    is_model_list: bool
    is_streaming: bool
    is_google_sse_hint: bool | None
    req_truncated: bool
    forward_body: bytes
    forward_headers: dict[str, str]
    clean_messages: Any
    clean_req_body: dict[str, Any]
    redact_total: int
    redact_kinds: dict[str, int]
    upstream_base: str
    guard_ctx: Any
    t0: float


class CaptureProxyServer:
    """Standalone BYO-agent 4-dialect capture proxy over :mod:`actuator.proxy.relay`."""

    def __init__(
        self,
        upstream_url: str,
        *,
        store: ProxyStore | None = None,
        db_path: str | Path | None = None,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        allow_lan: bool = False,
        auth_token: str | None = None,
        hmac_secret: str | None = None,
        auth_manager: ProxyAuthManager | None = None,
        upstream_api_key: str | None = None,
        dialect_upstreams: Mapping[str, str] | None = None,
        dialect_api_keys: Mapping[str, str] | None = None,
        acl_scope: str = DEFAULT_ACL_SCOPE,
        weight_eligible: bool = False,
        default_session_id: str = "default",
        inject_token_ids: bool = False,
        use_raw_content: bool = False,
        guard_enabled: bool = False,
        guard: Any | None = None,
        guard_plugins: Sequence[Any] = (),
        allow_loopback_upstream: bool = True,
        allow_private_upstream: bool = True,
        resolve_upstream_dns: bool = True,
        upstream_timeout_s: float = 600.0,
        max_capture_bytes: int = MAX_CAPTURE_BYTES,
        max_request_bytes: int | None = None,
    ) -> None:
        self.acl_scope = validate_acl_scope(acl_scope)
        self.weight_eligible = bool(weight_eligible)
        self.default_session_id = str(default_session_id or "default").strip() or "default"
        self.inject_token_ids = bool(inject_token_ids)
        self.use_raw_content = bool(use_raw_content)
        self.guard_enabled = bool(guard_enabled or guard is not None)
        self.upstream_timeout_s = float(upstream_timeout_s)
        self.max_capture_bytes = max(1, int(max_capture_bytes))
        if max_request_bytes is None:
            self.max_request_bytes = max(self.max_capture_bytes * 4, DEFAULT_MAX_REQUEST_BYTES)
        elif int(max_request_bytes) < 1:
            raise ValueError("max_request_bytes must be >= 1")
        else:
            self.max_request_bytes = int(max_request_bytes)
        self._allow_loopback_upstream = bool(allow_loopback_upstream)
        self._allow_private_upstream = bool(allow_private_upstream)
        self._resolve_upstream_dns = bool(resolve_upstream_dns)
        has_explicit = bool(
            auth_manager is not None
            or (auth_token and str(auth_token).strip())
            or (hmac_secret and str(hmac_secret).strip())
        )
        self._bind_host = validate_bind_host(
            host, allow_lan=bool(allow_lan), has_auth_token=has_explicit, label="Capture proxy"
        )
        self._runner = UvicornServerRunner(
            host=self._bind_host,
            port=int(port),
            thread_name="actuator-capture-proxy",
            addon="proxy",
            label="CaptureProxyServer",
        )
        self.auth = auth_manager or ProxyAuthManager(
            bearer_token=auth_token, hmac_secret=hmac_secret
        )
        self.upstream_url = validate_upstream_url(
            upstream_url,
            allow_loopback=allow_loopback_upstream,
            allow_private=allow_private_upstream,
            resolve_dns=resolve_upstream_dns,
        )
        self._dialect_upstreams = {
            str(k).strip().lower(): validate_upstream_url(
                v,
                allow_loopback=allow_loopback_upstream,
                allow_private=allow_private_upstream,
                resolve_dns=resolve_upstream_dns,
            )
            for k, v in (dialect_upstreams or {}).items()
            if v
        }
        self._upstream_api_key = str(upstream_api_key).strip() if upstream_api_key else None
        self._dialect_api_keys = {
            str(k).strip().lower(): str(v).strip()
            for k, v in (dialect_api_keys or {}).items()
            if v and str(v).strip()
        }
        self._owns_store = store is None
        self.store = (
            store
            if store is not None
            else ProxyStore(
                Path(db_path).expanduser()
                if db_path is not None
                else Path.home() / ".actuator" / "proxy" / "captures.sqlite",
                default_acl_scope=self.acl_scope,
                default_weight_eligible=self.weight_eligible,
            )
        )
        self.guard = self._init_guard(guard, guard_plugins)
        self._state_lock = threading.Lock()
        self._drained_cond = threading.Condition(self._state_lock)
        self._paused = False
        self._in_flight = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._unpaused_event: asyncio.Event | None = None
        self._stats = dict.fromkeys(
            (
                "requests_total",
                "routes_denied",
                "auth_denied",
                "guard_unsupported_denied",
                "redirects_rejected",
                "ssrf_blocked",
                "turns_enqueued",
                "turns_dropped",
                "guard_blocks",
            ),
            0,
        )

    def _init_guard(self, guard: Any | None, guard_plugins: Sequence[Any]) -> Any | None:
        if not self.guard_enabled or guard is not None:
            return guard
        try:
            from actuator.harness.guard_proxy import ToolCallGuard

            return ToolCallGuard(
                plugins=list(guard_plugins),
                use_atif_scan=True,
                upstream_port=urllib.parse.urlsplit(self.upstream_url).port,
            )
        except BaseException:
            if self._owns_store:
                self.store.close()
            raise

    @property
    def host(self) -> str:
        return self._bind_host

    @property
    def port(self) -> int:
        if self._runner.bound_port is None:
            raise RuntimeError("CaptureProxyServer is not started")
        return self._runner.bound_port

    @property
    def url(self) -> str:
        return self._runner.url

    @property
    def paused(self) -> bool:
        with self._state_lock:
            return self._paused

    @property
    def in_flight(self) -> int:
        with self._state_lock:
            return self._in_flight

    def stats(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of proxy and store metrics (zero secrets)."""
        with self._state_lock:
            snap: dict[str, Any] = {
                **self._stats,
                "paused": self._paused,
                "in_flight": self._in_flight,
            }
        snap["store"] = self.store.stats()
        return snap

    def _set_paused(self, flag: bool) -> None:
        with self._state_lock:
            self._paused = flag
            loop = self._loop
            ev = self._unpaused_event
        if loop is not None and ev is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(ev.clear if flag else ev.set)

    def pause_sync(self) -> None:
        self._set_paused(True)

    def resume_sync(self) -> None:
        self._set_paused(False)

    def drain_sync(self, timeout_s: float = 30.0) -> bool:
        deadline = time.monotonic() + float(timeout_s)
        with self._drained_cond:
            while self._in_flight > 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._drained_cond.wait(timeout=rem)
            return True

    async def pause(self) -> None:
        self.pause_sync()

    async def resume(self) -> None:
        self.resume_sync()

    async def drain(self, timeout_s: float = 30.0) -> bool:
        return await asyncio.to_thread(self.drain_sync, timeout_s)

    def _enter_in_flight(self) -> None:
        with self._drained_cond:
            self._in_flight += 1

    def _exit_in_flight(self) -> None:
        with self._drained_cond:
            self._in_flight = max(0, self._in_flight - 1)
            if self._in_flight == 0:
                self._drained_cond.notify_all()

    def _inc_stat(self, key: str, delta: int = 1) -> None:
        with self._state_lock:
            self._stats[key] = self._stats.get(key, 0) + delta

    def _select_upstream(self, dialect: str) -> tuple[str, str | None]:
        key = dialect if dialect in ("anthropic", "google") else "openai"
        return self._dialect_upstreams.get(key, self.upstream_url), self._dialect_api_keys.get(
            key, self._upstream_api_key
        )

    def _scrub_error_text(self, raw: str) -> str:
        cleaned = redact_text(redact_url(str(raw or "")))
        for secret_val in [
            self.auth.bearer_token,
            self._upstream_api_key or "",
            *self._dialect_api_keys.values(),
        ]:
            if len(secret_val) >= 6 and secret_val in cleaned:
                cleaned = cleaned.replace(secret_val, "[REDACTED:configured_secret]")
        return cleaned

    def _record_turn(
        self,
        call: _PreparedProxyCall,
        *,
        status_code: int,
        streamed: bool,
        truncated: bool = False,
        error: str = "",
        parsed_resp: Any = None,
        response_body: dict[str, Any] | None = None,
    ) -> None:
        if call.is_model_list:
            return
        resp = parsed_resp
        turn = TurnRecord(
            session_id=call.session_id,
            dialect=call.dialect,
            endpoint=call.stored_endpoint,
            method=call.method,
            model=(resp.model or call.model) if resp is not None else call.model,
            status_code=status_code,
            streamed=streamed,
            truncated=call.req_truncated or truncated,
            latency_ms=(time.monotonic() - call.t0) * 1000.0,
            acl_scope=self.acl_scope,
            weight_eligible=self.weight_eligible,
            messages=call.clean_messages,
            assistant_text=resp.assistant_text if resp is not None else "",
            reasoning_text=resp.reasoning_text if resp is not None else "",
            tool_calls=resp.tool_calls if resp is not None else [],
            finish_reason=resp.finish_reason if resp is not None else "",
            usage=resp.usage if resp is not None else {},
            prompt_token_ids=resp.prompt_token_ids if resp is not None else None,
            completion_token_ids=resp.completion_token_ids if resp is not None else None,
            logprobs=resp.logprobs if resp is not None else None,
            request_body=call.clean_req_body,
            response_body=response_body
            if response_body is not None
            else (resp.body if resp is not None else {}),
            error=error,
            raw_redacted_count=call.redact_total,
            redacted_kinds=call.redact_kinds,
        )
        self._inc_stat("turns_enqueued" if self.store.enqueue_turn(turn) else "turns_dropped")

    async def _ensure_async_gate(self) -> asyncio.Event:
        loop = asyncio.get_running_loop()
        with self._state_lock:
            if self._loop is not loop or self._unpaused_event is None:
                ev = asyncio.Event()
                if not self._paused:
                    ev.set()
                self._loop = loop
                self._unpaused_event = ev
            return self._unpaused_event

    async def _wait_if_paused(self, request: Any) -> bool:
        ev = await self._ensure_async_gate()
        while not ev.is_set():
            if await request.is_disconnected():
                return False
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(ev.wait(), timeout=0.1)
        return True

    async def _prepare_call(self, request: Any) -> tuple[_PreparedProxyCall | None, Any | None]:
        path = request.url.path
        if not is_allowed_proxy_path(path, request.scope.get("raw_path")):
            self._inc_stat("routes_denied")
            return None, json_response({"error": "route_not_allowed"}, status_code=403)
        if path == "/healthz":
            if request.method not in ("GET", "HEAD"):
                return None, json_response({"error": "method_not_allowed"}, status_code=405)
            return None, json_response(
                {"ok": True, "paused": self.paused, "in_flight": self.in_flight}
            )
        if (path == "/v1/models" and request.method != "GET") or (
            path != "/v1/models" and request.method != "POST"
        ):
            return None, json_response({"error": "method_not_allowed"}, status_code=405)

        lower_headers = {k.lower(): v for k, v in request.headers.items()}
        raw_query = request.url.query or ""
        query_pairs = urllib.parse.parse_qsl(raw_query, keep_blank_values=True)
        verified = self.auth.verify(_extract_client_token(lower_headers, query_pairs))
        if verified is None:
            self._inc_stat("auth_denied")
            return None, json_response({"error": "unauthorized"}, status_code=401)
        if self.guard_enabled and path not in _GUARD_ALLOWED_PATHS:
            self._inc_stat("guard_unsupported_denied")
            return None, json_response(
                {
                    "error": "guard_unsupported_dialect",
                    "message": "Tool-call guard only inspects /v1/chat/completions and /v1/messages.",
                },
                status_code=403,
            )

        raw_req_bytes, body_err = await read_bounded_request_body(request, self.max_request_bytes)
        if body_err is not None or raw_req_bytes is None:
            status, payload = body_err or (400, {"error": "invalid_request"})
            return None, json_response(payload, status_code=status)
        if not await self._wait_if_paused(request):
            return None, json_response({"error": "client_disconnected"}, status_code=499)

        req_json = _try_parse_json_dict(raw_req_bytes) or {}
        forward_body = raw_req_bytes
        if (
            self.inject_token_ids
            and req_json
            and path in ("/v1/chat/completions", "/v1/completions")
        ):
            patched_req, changed = apply_vllm_token_id_injection(path, req_json)
            if changed:
                req_json = patched_req
                forward_body = json.dumps(
                    patched_req, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")

        dialect = detect_dialect(path)
        parsed_req = parse_request(path, req_json)
        req_trunc = len(raw_req_bytes) > self.max_capture_bytes
        rstats = RedactionStats()
        clean_msgs = redact_object(parsed_req.messages, rstats)
        clean_body = (
            {"_truncated": True, "bytes": len(raw_req_bytes)}
            if req_trunc
            else redact_object(req_json, rstats)
        )
        safe_query = _strip_sensitive_query(raw_query)
        stored_endpoint = redact_url(f"{path}?{safe_query}" if safe_query else path, rstats)
        upstream_base, upstream_key = self._select_upstream(dialect)
        fwd_headers = filter_headers(request.headers, strip=HOP_BY_HOP_HEADERS | SENSITIVE_HEADERS)
        if upstream_key:
            key_hdr = (
                "x-api-key"
                if dialect == "anthropic"
                else ("x-goog-api-key" if dialect == "google" else "authorization")
            )
            fwd_headers[key_hdr] = (
                f"Bearer {upstream_key}" if key_hdr == "authorization" else upstream_key
            )

        is_model_list = path == "/v1/models"
        is_streaming = bool(parsed_req.stream) and not is_model_list
        sse_hint = (
            True
            if dialect == "google"
            and is_streaming
            and any(k.lower() == "alt" and v.lower() == "sse" for k, v in query_pairs)
            else None
        )
        guard_ctx = None
        if self.guard_enabled and path in _GUARDED_PATHS:
            from actuator.harness.guard_proxy import _select_guard_context

            guard_ctx = _select_guard_context(path, req_json)
        return _PreparedProxyCall(
            path=path,
            method=request.method,
            dialect=dialect,
            session_id=_select_session_id(verified, lower_headers, self.default_session_id),
            model=parsed_req.model,
            stored_endpoint=stored_endpoint,
            safe_query=safe_query,
            is_model_list=is_model_list,
            is_streaming=is_streaming,
            is_google_sse_hint=sse_hint,
            req_truncated=req_trunc,
            forward_body=forward_body,
            forward_headers=fwd_headers,
            clean_messages=clean_msgs,
            clean_req_body=clean_body,
            redact_total=rstats.total,
            redact_kinds=dict(rstats.by_kind),
            upstream_base=upstream_base,
            guard_ctx=guard_ctx,
            t0=time.monotonic(),
        ), None

    async def _forward_streaming(
        self,
        call: _PreparedProxyCall,
        client: Any,
        owns_client: bool,
        candidate_urls: Sequence[str],
        extensions: Mapping[str, Any] | None,
        release_once: Callable[[], None],
    ) -> Any:
        try:
            stream_cm, upstream_resp = await AsyncClientPool.open_stream(
                client,
                call.method,
                candidate_urls,
                content=call.forward_body,
                headers=call.forward_headers,
                extensions=extensions,
            )
        except Exception as exc:
            if owns_client:
                await client.aclose()
            err_text = self._scrub_error_text(str(exc))
            logger.warning("Capture proxy upstream stream error: %s", err_text)
            self._record_turn(call, status_code=502, streamed=True, error=err_text)
            release_once()
            return json_response({"error": "upstream_unavailable"}, status_code=502)

        if 300 <= upstream_resp.status_code < 400:
            code = upstream_resp.status_code
            try:
                await stream_cm.__aexit__(None, None, None)
            finally:
                if owns_client:
                    await client.aclose()
                self._inc_stat("redirects_rejected")
                self._record_turn(
                    call, status_code=502, streamed=True, error=f"upstream_redirect_rejected:{code}"
                )
                release_once()
            return json_response(
                {"error": "upstream_redirect_rejected", "upstream_status": code}, status_code=502
            )

        resp_headers = filter_headers(upstream_resp.headers, strip=STRIP_RESPONSE_HEADERS)
        media_type = upstream_resp.headers.get("content-type")
        if upstream_resp.status_code != 200:
            code = upstream_resp.status_code
            try:
                err_bytes, err_trunc = await read_bounded_response(
                    upstream_resp, self.max_capture_bytes
                )
            finally:
                await stream_cm.__aexit__(None, None, None)
                if owns_client:
                    await client.aclose()
            self._record_turn(
                call,
                status_code=code,
                streamed=True,
                truncated=err_trunc,
                error=self._scrub_error_text(err_bytes.decode("utf-8", errors="replace")),
            )
            release_once()
            return raw_response(
                err_bytes, status_code=code, headers=resp_headers, media_type=media_type
            )

        assembler = create_stream_assembler(
            call.dialect,
            model=call.model,
            use_raw_content=self.use_raw_content,
            max_capture_bytes=self.max_capture_bytes,
            content_type=media_type or "",
            is_sse_hint=call.is_google_sse_hint,
        )
        rewriter = None
        if self.guard_enabled and self.guard is not None and call.path in _GUARDED_PATHS:
            from actuator.harness.guard_proxy import _make_stream_rewriter

            rewriter = _make_stream_rewriter(call.path, self.guard, call.guard_ctx)

        async def _stream_body() -> AsyncIterator[bytes]:
            stream_err = ""
            try:
                if rewriter is not None:
                    dec = Utf8LineDecoder()
                    async for chunk in upstream_resp.aiter_bytes():
                        for line in dec.feed(chunk):
                            for blk in rewriter.feed_line(line):
                                out_b = blk.encode("utf-8")
                                assembler.feed(out_b)
                                yield out_b
                    for blk in [b for ln in dec.finish() for b in rewriter.feed_line(ln)] + list(
                        rewriter.flush()
                    ):
                        out_b = blk.encode("utf-8")
                        assembler.feed(out_b)
                        yield out_b
                else:
                    async for chunk in upstream_resp.aiter_bytes():
                        if chunk:
                            assembler.feed(chunk)
                            yield chunk
            except asyncio.CancelledError:
                stream_err = "client_disconnected"
                raise
            except BaseException as exc:
                stream_err = self._scrub_error_text(str(exc))
                raise
            finally:
                with contextlib.suppress(BaseException):
                    await stream_cm.__aexit__(None, None, None)
                if owns_client:
                    with contextlib.suppress(BaseException):
                        await client.aclose()
                if rewriter is not None:
                    blocked = sum(1 for d in getattr(rewriter, "decisions", []) if not d.allowed)
                    if blocked:
                        self._inc_stat("guard_blocks", blocked)
                assembled = assembler.finish()
                self._record_turn(
                    call,
                    status_code=200,
                    streamed=True,
                    truncated=assembled.truncated,
                    error=stream_err,
                    parsed_resp=assembled,
                )
                release_once()

        return streaming_response(
            _stream_body(),
            status_code=200,
            headers=resp_headers,
            media_type=media_type or "text/event-stream",
        )

    def _oversized_passthrough(
        self,
        call: _PreparedProxyCall,
        prefix_buf: bytearray,
        overflow_chunk: bytes,
        rest_iter: AsyncIterator[bytes],
        stream_cm: Any,
        client: Any,
        owns_client: bool,
        release_once: Callable[[], None],
    ) -> AsyncIterator[bytes]:
        async def _gen() -> AsyncIterator[bytes]:
            total_bytes = 0
            stream_err = ""
            try:
                if prefix_buf:
                    first = bytes(prefix_buf)
                    prefix_buf.clear()
                    total_bytes += len(first)
                    yield first
                total_bytes += len(overflow_chunk)
                yield overflow_chunk
                async for chunk in rest_iter:
                    if chunk:
                        total_bytes += len(chunk)
                        yield chunk
            except asyncio.CancelledError:
                stream_err = "client_disconnected"
                raise
            except BaseException as exc:
                stream_err = str(exc)
                raise
            finally:
                with contextlib.suppress(BaseException):
                    await stream_cm.__aexit__(None, None, None)
                if owns_client:
                    with contextlib.suppress(BaseException):
                        await client.aclose()
                self._record_turn(
                    call,
                    status_code=200,
                    streamed=False,
                    truncated=True,
                    response_body={"_truncated": True, "bytes": total_bytes},
                    error=self._scrub_error_text(stream_err) if stream_err else "",
                )
                release_once()

        return _gen()

    async def _forward_buffered(
        self,
        call: _PreparedProxyCall,
        client: Any,
        owns_client: bool,
        candidate_urls: Sequence[str],
        extensions: Mapping[str, Any] | None,
        release_once: Callable[[], None],
    ) -> Any:
        stream_cm = None
        handed_off = False
        try:
            try:
                stream_cm, upstream_resp = await AsyncClientPool.open_stream(
                    client,
                    call.method,
                    candidate_urls,
                    content=call.forward_body,
                    headers=call.forward_headers,
                    extensions=extensions,
                )
            except Exception as exc:
                err_text = self._scrub_error_text(str(exc))
                logger.warning("Capture proxy upstream request error: %s", err_text)
                self._record_turn(call, status_code=502, streamed=False, error=err_text)
                return json_response({"error": "upstream_unavailable"}, status_code=502)

            if 300 <= upstream_resp.status_code < 400:
                code = upstream_resp.status_code
                self._inc_stat("redirects_rejected")
                self._record_turn(
                    call,
                    status_code=502,
                    streamed=False,
                    error=f"upstream_redirect_rejected:{code}",
                )
                return json_response(
                    {"error": "upstream_redirect_rejected", "upstream_status": code},
                    status_code=502,
                )

            resp_headers = filter_headers(upstream_resp.headers, strip=STRIP_RESPONSE_HEADERS)
            media_type = upstream_resp.headers.get("content-type")
            if upstream_resp.status_code != 200:
                raw_resp_bytes, resp_trunc = await read_bounded_response(
                    upstream_resp, self.max_capture_bytes
                )
            else:
                prefix_buf, overflow, rest_iter = await read_bounded_prefix(
                    upstream_resp, self.max_capture_bytes
                )
                if overflow is not None:
                    cm_hand = stream_cm
                    owns_hand = owns_client
                    stream_cm = None
                    owns_client = False
                    handed_off = True
                    return streaming_response(
                        self._oversized_passthrough(
                            call,
                            prefix_buf,
                            overflow,
                            rest_iter,
                            cm_hand,
                            client,
                            owns_hand,
                            release_once,
                        ),
                        status_code=200,
                        headers=resp_headers,
                        media_type=media_type,
                    )
                raw_resp_bytes = bytes(prefix_buf)
                resp_trunc = False

            if call.is_model_list:
                return raw_response(
                    raw_resp_bytes,
                    status_code=upstream_resp.status_code,
                    headers=resp_headers,
                    media_type=media_type,
                )

            resp_json = (
                _try_parse_json_dict(raw_resp_bytes) if upstream_resp.status_code == 200 else None
            )
            if (
                upstream_resp.status_code == 200
                and resp_json is not None
                and self.guard_enabled
                and self.guard is not None
                and call.path in _GUARDED_PATHS
            ):
                from actuator.harness.guard_proxy import _inspect_guarded_response

                resp_json, decisions = _inspect_guarded_response(
                    call.path, resp_json, self.guard, call.guard_ctx
                )
                blocked = sum(1 for d in decisions if not d.allowed)
                if blocked:
                    self._inc_stat("guard_blocks", blocked)
                raw_resp_bytes = json.dumps(resp_json, ensure_ascii=False).encode("utf-8")

            if upstream_resp.status_code == 200 and resp_json is not None:
                parsed_resp = parse_response(
                    call.dialect, resp_json, model=call.model, use_raw_content=self.use_raw_content
                )
                body_cap = (
                    {"_truncated": True, "bytes": len(raw_resp_bytes)}
                    if resp_trunc
                    else parsed_resp.body
                )
                self._record_turn(
                    call,
                    status_code=200,
                    streamed=False,
                    truncated=resp_trunc,
                    parsed_resp=parsed_resp,
                    response_body=body_cap,
                )
                return json_response(resp_json, status_code=200, headers=resp_headers)

            err_preview = self._scrub_error_text(
                raw_resp_bytes[: self.max_capture_bytes].decode("utf-8", errors="replace")
            )
            self._record_turn(
                call,
                status_code=upstream_resp.status_code,
                streamed=False,
                truncated=resp_trunc,
                error=err_preview,
            )
            return raw_response(
                raw_resp_bytes,
                status_code=upstream_resp.status_code,
                headers=resp_headers,
                media_type=media_type,
            )
        finally:
            if stream_cm is not None:
                with contextlib.suppress(BaseException):
                    await stream_cm.__aexit__(None, None, None)
            if owns_client:
                await client.aclose()
            if not handed_off:
                release_once()

    def build_app(self) -> Any:
        """Construct the Starlette ASGI application wrapped with raw-path protection."""
        require_relay_deps(addon="proxy", label="CaptureProxyServer", need_httpx=True)
        pool = AsyncClientPool(timeout_s=self.upstream_timeout_s)

        @contextlib.asynccontextmanager
        async def _lifespan(_app: Any) -> AsyncIterator[None]:
            async with pool.lifespan(on_start=self._ensure_async_gate):
                yield

        async def handle_healthz(_request: Any) -> Any:
            return json_response({"ok": True, "paused": self.paused, "in_flight": self.in_flight})

        async def handle_proxy(request: Any) -> Any:
            self._inc_stat("requests_total")
            call, early_resp = await self._prepare_call(request)
            if early_resp is not None or call is None:
                return early_resp
            try:
                resolved_bases, pinned_host, sni_host = await asyncio.to_thread(
                    resolve_pinned_upstream,
                    call.upstream_base,
                    allow_loopback=self._allow_loopback_upstream,
                    allow_private=self._allow_private_upstream,
                    resolve_dns=self._resolve_upstream_dns,
                )
            except ActuatorRefusal as exc:
                self._inc_stat("ssrf_blocked")
                err_text = self._scrub_error_text(str(exc))
                logger.warning("Capture proxy blocked upstream target: %s", err_text)
                self._record_turn(
                    call,
                    status_code=502,
                    streamed=call.is_streaming,
                    error=f"upstream_ssrf_blocked:{err_text}",
                )
                return json_response({"error": "upstream_ssrf_blocked"}, status_code=502)

            if pinned_host:
                call.forward_headers["host"] = pinned_host
            exts = {"sni_hostname": sni_host} if sni_host else None
            urls = [
                f"{b}{call.path}?{call.safe_query}" if call.safe_query else f"{b}{call.path}"
                for b in resolved_bases
            ]
            self._enter_in_flight()
            released = False

            def _release_once() -> None:
                nonlocal released
                if not released:
                    released = True
                    self._exit_in_flight()

            client, owns_client = await pool.acquire(sni_host)
            if call.is_streaming:
                return await self._forward_streaming(
                    call, client, owns_client, urls, exts, _release_once
                )
            return await self._forward_buffered(
                call, client, owns_client, urls, exts, _release_once
            )

        def _raw_path_guard(scope: dict[str, Any]) -> tuple[int, bytes] | None:
            if not is_allowed_proxy_path(str(scope.get("path") or ""), scope.get("raw_path")):
                self._inc_stat("requests_total")
                self._inc_stat("routes_denied")
                return 403, b'{"error":"route_not_allowed"}'
            return None

        return build_starlette_app(
            [
                ("/healthz", handle_healthz, ("GET", "HEAD")),
                (
                    "/{path:path}",
                    handle_proxy,
                    ("GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"),
                ),
            ],
            lifespan=_lifespan,
            raw_path_guard=_raw_path_guard,
            addon="proxy",
            label="CaptureProxyServer",
        )

    def _wire_guard_runtime(self, bound_port: int, bound_url: str) -> None:
        if self.guard is not None and bound_port > 0:
            self.guard.proxy_port, self.guard.proxy_pid, self.guard.proxy_url = (
                bound_port,
                os.getpid(),
                bound_url,
            )

    def start(self, ready_timeout_s: float = 10.0) -> str:
        """Bind and start the capture proxy in a background daemon thread."""
        try:
            return self._runner.start(
                self.build_app, ready_timeout_s=ready_timeout_s, on_bound=self._wire_guard_runtime
            )
        except BaseException:
            if self._owns_store:
                self.store.close()
            raise

    def _shutdown_store(self, timeout_s: float = 5.0) -> None:
        flushed = False
        try:
            flushed = self.store.flush(timeout_s=float(timeout_s))
        finally:
            if self._owns_store:
                self.store.close(timeout_s=float(timeout_s), check_failures=True)
        if not flushed:
            logger.error(
                "Capture proxy store flush failed or timed out during shutdown(timeout_s=%s)",
                timeout_s,
            )
            raise RuntimeError(
                f"CaptureProxyServer shutdown failed to flush capture store within {timeout_s}s"
            )

    def serve_forever(self, *, on_listening: Callable[[str], None] | None = None) -> None:
        """Run the capture proxy in the foreground (used by ``actuator proxy start``)."""
        try:
            self._runner.serve_forever(
                self.build_app, on_bound=self._wire_guard_runtime, on_listening=on_listening
            )
        finally:
            self.resume_sync()
            self._shutdown_store()

    def stop(self, timeout_s: float = 5.0) -> None:
        """Stop the background capture proxy cleanly and flush/close owned store."""
        self.resume_sync()
        self._runner.stop(timeout_s=timeout_s)
        self._shutdown_store(timeout_s=timeout_s)

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

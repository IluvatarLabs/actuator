"""Standalone BYO-agent 4-dialect capture proxy over :mod:`actuator.proxy.relay`."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
import urllib.parse
from collections import Counter
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import KW_ONLY, InitVar, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, ClassVar, Self

from actuator.errors import ActuatorRefusal
from actuator.net.redact import SENSITIVE_HEADERS, SENSITIVE_QUERY_KEYS
from actuator.proxy import dialects, policy as policies, relay
from actuator.proxy.redact import redact_text, redact_url
from actuator.proxy.relay import validate_upstream_url
from actuator.proxy.store import DEFAULT_ACL_SCOPE, ProxyStore, TurnRecord
from actuator.recipes.stages import validate_acl_scope

logger = logging.getLogger(__name__)
DEFAULT_DB_PATH = Path.home() / ".actuator" / "proxy" / "captures.sqlite"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_MAX_REQUEST_BYTES = 32 * 1024 * 1024
_METHODS = ("GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS")
_STAT_KEYS = (
    "in_flight",
    "requests_total",
    "routes_denied",
    "auth_denied",
    "guard_unsupported_denied",
    "redirects_rejected",
    "ssrf_blocked",
    "turns_enqueued",
    "turns_dropped",
    "guard_blocks",
    "tool_calls_inspected",
    "tool_calls_allowed",
    "tool_calls_blocked",
)


class ProxyRefusal(Exception):
    def __init__(self, status: int, payload: Mapping[str, Any] | str, stat: str = "") -> None:
        self.status = status
        self.payload = {"error": payload} if isinstance(payload, str) else payload
        self.stat = stat


@dataclass
class ProxyCall:
    path: str
    query: str
    upstream: str
    body: bytes
    headers: dict[str, str]
    streaming: bool
    turn: TurnRecord
    judge: Any  # of the reply's tool calls, where the guard reads this route
    started: float


@dataclass(eq=False)
class CaptureProxyServer:
    """Standalone BYO-agent 4-dialect capture & guard proxy over :mod:`actuator.proxy.relay`."""

    policy: ClassVar[policies.ProxyPolicy] = policies.CAPTURE_POLICY

    upstream_url: str
    _: KW_ONLY
    store: ProxyStore | None = None
    db_path: str | Path | None = None
    host: str = DEFAULT_HOST
    port: InitVar[int] = DEFAULT_PORT
    allow_lan: bool = False
    auth_token: InitVar[str | None] = None
    upstream_api_key: str | None = None
    dialect_upstreams: Mapping[str, str] = field(default_factory=dict)
    acl_scope: str = DEFAULT_ACL_SCOPE
    weight_eligible: bool = False
    inject_token_ids: bool = False
    use_raw_content: bool = False
    guard: Any | None = None
    task_id: str | None = None
    upstream_timeout_s: float = 600.0
    max_capture_bytes: int = dialects.MAX_CAPTURE_BYTES
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES

    def __post_init__(self, port: int, auth_token: str | None) -> None:
        policy = self.policy
        self.acl_scope = validate_acl_scope(self.acl_scope)
        self.max_capture_bytes = max(1, self.max_capture_bytes)
        self.upstream_api_key = (self.upstream_api_key or "").strip()
        self._label = f"{policy.name.title()}ProxyServer"
        lan = self.allow_lan and policy.captures
        has_token = bool((auth_token or "").strip())
        self.host = relay.validate_bind_host(
            self.host, allow_lan=lan, has_auth_token=has_token, label=policy.label
        )
        name = f"actuator-{policy.name}-proxy"
        self._runner = relay.UvicornServerRunner(self.host, port, name, policy.addon, self._label)
        self.auth = policies.ProxyAuthManager(bearer_token=auth_token)
        self.upstream_url = validate_upstream_url(self.upstream_url)
        given = self.dialect_upstreams.items()
        self.dialect_upstreams = {name: validate_upstream_url(url) for name, url in given if url}
        self._owns_store = policy.captures and self.store is None
        if self._owns_store:
            self.store = ProxyStore(
                self.db_path or DEFAULT_DB_PATH,
                default_acl_scope=self.acl_scope,
                default_weight_eligible=self.weight_eligible,
            )
        self._lock = threading.Lock()
        self._stats = dict.fromkeys(_STAT_KEYS, 0)
        self._blocks = {"blocks_by_stage": Counter(), "blocks_by_rule": Counter()}

    @property
    def url(self) -> str:
        return self._runner.url

    def stats(self) -> dict[str, Any]:
        with self._lock:
            blocks = {k: dict(v) for k, v in self._blocks.items()}
            snap: dict[str, Any] = {"paused": False, **self._stats, **blocks}
        if self.store is not None:
            snap["store"] = self.store.stats()
        return snap

    def _inc(self, key: str, by: int = 1) -> None:
        with self._lock:
            self._stats[key] += by

    def _record_decisions(self, decisions: Sequence[Any]) -> None:
        with self._lock:
            for d in decisions:
                self._stats["tool_calls_inspected"] += 1
                self._stats["tool_calls_allowed" if d.allowed else "tool_calls_blocked"] += 1
                if not d.allowed:
                    self._stats["guard_blocks"] += 1
                    self._blocks["blocks_by_stage"][d.stage] += 1
                    self._blocks["blocks_by_rule"][d.rule_id or d.stage] += 1

    def _scrub(self, text: str) -> str:
        clean = redact_text(text)
        for secret in (self.auth.bearer_token, self.upstream_api_key):
            if len(secret) >= 6:
                clean = clean.replace(secret, "[REDACTED:configured_secret]")
        return clean

    def _record(self, call: ProxyCall, status: int, reply: Any = None, **kept: Any) -> None:
        if call.path == policies.MODELS_PATH or self.store is None:
            return
        r = reply or dialects.ParsedResponse(call.turn.dialect)
        said = {f.name: getattr(r, f.name) for f in fields(dialects.Answer)}
        said["model"] = r.model or call.turn.model
        kept["truncated"] = call.turn.truncated or kept.get("truncated", False)
        turn = replace(
            call.turn,
            status_code=status,
            latency_ms=(time.monotonic() - call.started) * 1000.0,
            **{**said, "response_body": r.body, **kept},
        )
        self._inc("turns_enqueued" if self.store.enqueue_turn(turn) else "turns_dropped")

    async def accept_request(self, request: Any) -> ProxyCall:
        """Subclass hook: validate, authenticate, and build the :class:`ProxyCall` to forward."""
        path = request.url.path
        policy = self.policy
        allowed_method = "GET" if path == policies.MODELS_PATH else "POST"
        if path == policy.health_path or (policy.captures and request.method != allowed_method):
            raise ProxyRefusal(405, "method_not_allowed")
        headers = {k.lower(): v for k, v in request.headers.items()}
        query = urllib.parse.parse_qsl(request.url.query, keep_blank_values=True)
        session: str | None = ""
        if policy.captures:
            session = self.auth.verify(policies.extract_client_token(headers, query))
        if session is None:
            raise ProxyRefusal(401, "unauthorized", "auth_denied")
        if self.guard is not None and path not in policy.guard_routes:
            why = (
                f"Tool-call guard only inspects {policies.CHAT_PATH} and {policies.MESSAGES_PATH}."
            )
            raise ProxyRefusal(
                403,
                {"error": "guard_unsupported_dialect", "message": why},
                "guard_unsupported_denied",
            )
        raw, refusal = await relay.read_bounded_request_body(request, self.max_request_bytes)
        if raw is None:
            raise ProxyRefusal(*refusal)
        body = dialects.json_object(raw) or {}
        if self.inject_token_ids and body:
            body, changed = dialects.ask_for_token_ids(path, body)
            raw = json.dumps(body, ensure_ascii=False).encode() if changed else raw
        parsed = dialects.parse_request(path, body)
        too_big = len(raw) > self.max_capture_bytes
        clean_query = urllib.parse.urlencode(
            [(k, v) for k, v in query if k.strip().lower() not in SENSITIVE_QUERY_KEYS]
        )
        kept_back = SENSITIVE_HEADERS if policy.captures else ()
        upstream_headers = relay.filter_headers(request.headers, strip=kept_back)
        name = {"anthropic": "x-api-key", "google": "x-goog-api-key"}.get(parsed.dialect)
        if self.upstream_api_key:
            key = self.upstream_api_key
            upstream_headers[name or "authorization"] = key if name else f"Bearer {key}"
        judge = None
        if self.guard is not None and path in policies.GUARDED_PATHS:
            from actuator.harness.guard_proxy import ReplyGuard, guard_context

            context = guard_context(
                parsed,
                task_id=self.task_id,
                proxy_port=self._runner.bound_port,
                proxy_url=self.url,
                upstream_port=urllib.parse.urlsplit(self.upstream_url).port,
            )
            judge = ReplyGuard(path, self.guard, context)
        return ProxyCall(
            path=path,
            query=clean_query,
            upstream=self.dialect_upstreams.get(
                parsed.dialect if name else "openai", self.upstream_url
            ),
            body=raw,
            headers=upstream_headers,
            streaming=parsed.stream,
            turn=TurnRecord(
                session_id=session or policies.select_session_id(headers, "default"),
                dialect=parsed.dialect,
                endpoint=f"{path}?{clean_query}" if clean_query else path,
                method=request.method,
                model=parsed.model,
                streamed=parsed.stream,
                truncated=too_big,
                acl_scope=self.acl_scope,
                weight_eligible=self.weight_eligible,
                messages=parsed.messages,
                request_body={"_truncated": True, "bytes": len(raw)} if too_big else body,
            ),
            judge=judge,
            started=time.monotonic(),
        )

    async def forward_request(self, call: ProxyCall, pool: relay.AsyncClientPool) -> Any:
        """Subclass hook: send an accepted :class:`ProxyCall` upstream and return its response."""
        try:
            bases, host, tls_name = await asyncio.to_thread(
                relay.resolve_pinned_upstream, call.upstream
            )
        except ActuatorRefusal as exc:
            reason = self._scrub(redact_url(str(exc)))
            self._record(call, 502, error=f"upstream_ssrf_blocked:{reason}")
            raise ProxyRefusal(502, "upstream_ssrf_blocked", "ssrf_blocked") from exc
        if host:
            call.headers["host"] = host
        target = f"{call.path}?{call.query}" if call.query else call.path
        async with contextlib.AsyncExitStack() as stack:
            self._inc("in_flight")
            stack.callback(self._inc, "in_flight", -1)
            urls = [f"{base}{target}" for base in bases]
            try:
                cm, reply = await pool.open_stream(
                    tls_name, call.turn.method, urls, content=call.body, headers=call.headers
                )
            except Exception as exc:
                error = self._scrub(redact_url(str(exc)))
                logger.warning("Proxy upstream error: %s", error)
                self._record(call, 502, error=error)
                raise ProxyRefusal(502, "upstream_unavailable") from exc
            stack.push_async_exit(cm)
            return await self._answer(call, reply, stack)

    async def _answer(self, call: ProxyCall, reply: Any, stack: contextlib.AsyncExitStack) -> Any:
        status = reply.status_code
        if 300 <= status < 400:
            self._record(call, 502, error=f"upstream_redirect_rejected:{status}")
            refusal = {"error": "upstream_redirect_rejected", "upstream_status": status}
            raise ProxyRefusal(502, refusal, "redirects_rejected")
        headers = relay.filter_headers(reply.headers, strip=("content-encoding",))
        if status == 200 and call.streaming:
            assembler = dialects.StreamAssembler(
                call.turn.dialect,
                model=call.turn.model,
                use_raw_content=self.use_raw_content,
                max_capture_bytes=self.max_capture_bytes,
                content_type=reply.headers.get("content-type", ""),
                is_sse_hint="alt=sse" in call.query.split("&"),
            )
            chunks = self._guarded(call.judge, reply) if call.judge else reply.aiter_bytes()
        else:
            assembler = None
            body, chunks = await relay.read_bounded_prefix(reply, self.max_capture_bytes)
            if status != 200:
                error = self._scrub(body.decode("utf-8", errors="replace"))
                self._record(call, status, truncated=chunks is not None, error=error)
                return relay.raw_response(body, status_code=status, headers=headers)
            if chunks is None:
                return relay.raw_response(self._buffered_reply(call, body), headers=headers)
            if call.judge:
                self._record(call, 502, truncated=True, error="too_large")
                raise ProxyRefusal(502, "response_too_large_for_guard")
        relayed = self._relay(call, chunks, assembler, stack.pop_all())
        media_type = None if "content-type" in reply.headers else "text/event-stream"
        return relay.raw_response(relayed, headers=headers, media_type=media_type)

    async def _relay(
        self,
        call: ProxyCall,
        chunks: AsyncIterator[bytes],
        assembler: dialects.StreamAssembler | None,
        connection: contextlib.AsyncExitStack,
    ) -> AsyncIterator[bytes]:
        error = ""
        size = 0
        try:
            async with connection, contextlib.aclosing(chunks):
                async for chunk in chunks:
                    size += len(chunk)
                    if assembler is not None:
                        assembler.feed(chunk)
                    if chunk:
                        yield chunk
        except asyncio.CancelledError:
            error = "client_disconnected"
            raise
        except BaseException as exc:
            error = self._scrub(redact_url(str(exc)))
            raise
        finally:
            if assembler is None:
                sized = {"_truncated": True, "bytes": size}
                self._record(call, 200, truncated=True, error=error, response_body=sized)
            else:
                whole = assembler.finish()
                self._record(call, 200, whole, truncated=whole.truncated, error=error)

    async def _guarded(self, judge: Any, reply: Any) -> AsyncIterator[bytes]:
        decoder = relay.Utf8LineDecoder()
        try:
            async for chunk in reply.aiter_bytes():
                yield "".join(map(judge.feed_line, decoder.feed(chunk))).encode()
            yield "".join([*map(judge.feed_line, decoder.finish()), judge.flush()]).encode()
        finally:
            self._record_decisions(judge.decisions)

    def _buffered_reply(self, call: ProxyCall, raw: bytes) -> bytes:
        body = dialects.json_object(raw)
        if body is None:
            self._record(call, 200, error=self._scrub(raw.decode("utf-8", errors="replace")))
            return raw
        if call.judge:
            body = call.judge.review(body)
            self._record_decisions(call.judge.decisions)
            raw = json.dumps(body, ensure_ascii=False).encode()
        reply = dialects.parse_response(
            call.turn.dialect, body, model=call.turn.model, use_raw_content=self.use_raw_content
        )
        self._record(call, 200, reply)
        return raw

    def build_app(self) -> Any:
        relay.require_relay_deps(addon=self.policy.addon, label=self._label)
        pool = relay.AsyncClientPool(timeout_s=self.upstream_timeout_s)

        async def health(_request: Any) -> Any:
            body = (
                {"ok": True, "paused": False, "in_flight": self._stats["in_flight"]}
                if self.policy.captures
                else {"status": "ok", "stats": self.stats()}
            )
            return relay.json_response(body)

        async def proxy(request: Any) -> Any:
            self._inc("requests_total")
            try:
                return await self.forward_request(await self.accept_request(request), pool)
            except ProxyRefusal as refused:
                if refused.stat:
                    self._inc(refused.stat)
                return relay.json_response(refused.payload, status_code=refused.status)

        patterns = (policies.GOOGLE_PATH_RE,) if self.policy.captures else ()
        known = {"exact_paths": self.policy.routes, "regex_patterns": patterns}

        def refuse_route(scope: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
            if relay.is_safe_canonical_path(scope["path"], scope.get("raw_path"), **known):
                return None
            with self._lock:
                self._stats["requests_total"] += 1
                self._stats["routes_denied"] += 1
            return 403, {"error": "route_not_allowed"}

        return relay.build_starlette_app(
            [(self.policy.health_path, health, ("GET", "HEAD")), ("/{path:path}", proxy, _METHODS)],
            lifespan=lambda _app: pool.lifespan(),
            raw_path_guard=refuse_route,
        )

    def start(self, ready_timeout_s: float = 10.0) -> str:
        try:
            return self._runner.start(self.build_app, ready_timeout_s=ready_timeout_s)
        except BaseException:
            if self._owns_store:
                self.store.close()
            raise

    def _close_store(self, timeout_s: float = 5.0) -> None:
        if self._owns_store:
            self.store.close(timeout_s=timeout_s)
        elif self.store is not None and not self.store.flush(timeout_s=timeout_s):
            raise RuntimeError(f"CaptureProxyServer failed to flush store within {timeout_s}s")

    def serve_forever(self, *, on_listening: Callable[[str], None] | None = None) -> None:
        try:
            url = self._runner.listen(self.build_app)
            if on_listening is not None:
                on_listening(url)
            self._runner.run()
        finally:
            self._close_store()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._runner.stop(timeout_s=timeout_s)
        self._close_store(timeout_s)

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

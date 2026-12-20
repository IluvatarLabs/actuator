"""Apache-2.0 two-lane interactive HTTP server (train lane + sample lane) for Actuator Trainer API.

Strictly inside ``actuator-train`` (Apache-2.0) — NEVER imports ``actuator.server`` (AGPL-3.0).
Pure stdlib at module import time: ``starlette`` and ``uvicorn`` are imported lazily only inside
:meth:`TrainerApiServer.build_app` and :meth:`TrainerApiServer.start`.

Security & correctness invariants:
- Refuses non-loopback bind hosts (such as ``0.0.0.0`` or ``::``) unless an explicit non-empty
  ``api_token`` is configured.
- Constant-time bearer token verification (``hmac.compare_digest``).
- Hard 32 MiB request body limit (HTTP 413 on overflow).
- Strictly monotonic train-lane ``seq`` with idempotent ``(seq, body_sha256)`` replay and HTTP 409
  Conflict on mismatched body or out-of-order ``seq``.
- Wires :class:`actuator.audit.spend.SpendLedger` for optional ``max_cost_usd`` caps while
  ALWAYS allowing ``optim_step``, ``save_state``, ``export``, ``snapshot``, and ``close`` even
  after budget exhaustion so accumulated progress is never lost.
- Graceful drain tracking active in-flight requests before tearing down sessions and IPC workers.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import secrets
import socket
import threading
import time
import urllib.parse
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.audit.spend import (
    SpendError,
    SpendLedger,
    SpendLimitExceededError,
    SpendReservation,
    UnknownPriceError,
)
from actuator.errors import ActuatorRefusal
from actuator.trainer_api.engine import (
    BaseTrainerSession,
    SessionCorruptedError,
    create_trainer_session,
)
from actuator.trainer_api.protocol import (
    MAX_BODY_BYTES,
    PROTOCOL_VERSION,
    CreateSessionRequest,
    ExportRequest,
    ForwardBackwardRequest,
    ForwardRequest,
    OptimStepRequest,
    ProtocolError,
    SampleRequest,
    SaveStateRequest,
    SeqConflictError,
    SnapshotNotFoundError,
    SnapshotRequest,
    canonical_body_sha256,
)
from actuator.trainer_api.vllm_ipc import IPCClosedError, IPCError

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "TrainerApiServer",
    "is_strict_loopback_host",
]

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8790

_STRICT_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost"})
_MAX_IDEMPOTENCY_ENTRIES = 4096


def is_strict_loopback_host(host: str) -> bool:
    """Return ``True`` strictly for ``127.0.0.1``, ``::1``, or ``localhost`` (never ``0.0.0.0``)."""
    cleaned = str(host or "").strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    return cleaned in _STRICT_LOOPBACK_HOSTS


def _validate_bind_host(host: str, *, has_explicit_token: bool) -> str:
    raw = str(host or "").strip()
    if not raw:
        raise ActuatorRefusal("Trainer API bind host must not be empty.", code="refused")
    cleaned = raw[1:-1] if (raw.startswith("[") and raw.endswith("]")) else raw
    if is_strict_loopback_host(cleaned):
        return "127.0.0.1" if cleaned.lower() == "localhost" else cleaned
    if not has_explicit_token:
        raise ActuatorRefusal(
            f"Refusing to bind Trainer API to non-loopback host {host!r} without an explicit "
            "API token. Pass --token / api_token or bind to 127.0.0.1.",
            code="refused",
            facts={"host": host, "auth_configured": False},
        )
    return cleaned


@dataclass
class _SessionSlot:
    """Server-side wrapper holding a trainer session, its train-lane seq state, and SpendLedger."""

    session: BaseTrainerSession
    ledger: SpendLedger
    train_lock: threading.Lock = field(default_factory=threading.Lock)
    last_seq: int = 0
    seq_cache: OrderedDict[int, tuple[str, int, dict[str, Any]]] = field(
        default_factory=OrderedDict
    )

    def check_or_replay(
        self,
        *,
        seq: int,
        action: str,
        raw_payload: Mapping[str, Any],
    ) -> tuple[bool, str, int | None, dict[str, Any] | None]:
        """Verify monotonic ``seq`` and return cached response on exact idempotent replay.

        Returns ``(is_replay, body_sha256, cached_status, cached_body)``.
        Raises :class:`SeqConflictError` (HTTP 409) on mismatch or out-of-order ``seq``.
        """
        digest = canonical_body_sha256({"action": action, "body": dict(raw_payload)})
        cached = self.seq_cache.get(seq)
        if cached is not None:
            cached_digest, cached_status, cached_body = cached
            if hmac.compare_digest(cached_digest, digest):
                return True, digest, cached_status, cached_body
            raise SeqConflictError(
                f"Idempotency conflict on seq={seq}: request body does not match prior committed "
                f"request for seq={seq}.",
                facts={
                    "seq": seq,
                    "expected_body_sha256": cached_digest,
                    "actual_body_sha256": digest,
                },
            )
        if seq <= self.last_seq:
            raise SeqConflictError(
                f"Stale train-lane seq={seq} (last committed seq={self.last_seq}).",
                facts={"seq": seq, "last_seq": self.last_seq},
            )
        expected = self.last_seq + 1
        if seq != expected:
            raise SeqConflictError(
                f"Out-of-order train-lane seq={seq}: expected seq={expected}.",
                facts={"seq": seq, "expected_seq": expected, "last_seq": self.last_seq},
            )
        return False, digest, None, None

    def commit_seq(
        self,
        *,
        seq: int,
        body_sha256: str,
        status_code: int,
        response_body: dict[str, Any],
    ) -> None:
        self.last_seq = max(self.last_seq, seq)
        self.seq_cache[seq] = (body_sha256, status_code, response_body)
        while len(self.seq_cache) > _MAX_IDEMPOTENCY_ENTRIES:
            self.seq_cache.popitem(last=False)


class TrainerApiServer:
    """Two-lane interactive HTTP Trainer API server over lazy Starlette + uvicorn."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        api_token: str | None = None,
        allow_unauthenticated_loopback: bool = False,
        allowed_hosts: tuple[str, ...] | None = None,
        default_backend: str = "torch",
        max_body_bytes: int = MAX_BODY_BYTES,
        default_max_cost_usd: float | None = None,
        default_gpu_hourly_usd: float | None = None,
        estimated_call_gpu_seconds: float = 1.0,
        work_dir: str | Path | None = None,
        drain_timeout_s: float = 30.0,
    ) -> None:
        token_cleaned = str(api_token).strip() if api_token is not None else ""
        self._bind_host = _validate_bind_host(host, has_explicit_token=bool(token_cleaned))
        self._requested_port = int(port)
        if self._requested_port < 0 or self._requested_port > 65535:
            raise ProtocolError(f"Invalid port {port!r}.")
        self._token_autogenerated = False
        if token_cleaned:
            self._api_token: str | None = token_cleaned
        elif allow_unauthenticated_loopback and is_strict_loopback_host(self._bind_host):
            self._api_token = None
        else:
            # Default-secure: issue a random 256-bit bearer token even on loopback binds.
            self._api_token = secrets.token_urlsafe(32)
            self._token_autogenerated = True
        self.default_backend = str(default_backend).strip().lower()
        if self.default_backend not in ("torch", "mock"):
            raise ProtocolError(f"Unsupported default_backend {default_backend!r}.")
        self.max_body_bytes = max(1024, int(max_body_bytes))
        self.default_max_cost_usd = default_max_cost_usd
        self.default_gpu_hourly_usd = default_gpu_hourly_usd
        self.estimated_call_gpu_seconds = max(0.0, float(estimated_call_gpu_seconds))
        self.work_dir = Path(work_dir).expanduser() if work_dir is not None else None
        self.drain_timeout_s = max(0.1, float(drain_timeout_s))

        self._allowed_hosts: frozenset[str] = frozenset(
            {"localhost", "127.0.0.1", "::1", self._bind_host.lower()}
        )
        if allowed_hosts is not None:
            norm_allowed: set[str] = set()
            for entry in allowed_hosts:
                h_clean = str(entry or "").strip().lower()
                if h_clean.startswith("[") and h_clean.endswith("]"):
                    h_clean = h_clean[1:-1].strip()
                if h_clean:
                    norm_allowed.add(h_clean)
            self._explicit_allowed_hosts: frozenset[str] | None = frozenset(norm_allowed)
        else:
            self._explicit_allowed_hosts = None

        self._sessions_lock = threading.RLock()
        self._sessions: dict[str, _SessionSlot] = {}
        self._inflight_cond = threading.Condition()
        self._inflight = 0
        self._draining = False

        # Background uvicorn thread state.
        self._uvicorn_server: Any = None
        self._thread: threading.Thread | None = None
        self._bound_port: int | None = None
        self._bound_socket: socket.socket | None = None

    @property
    def host(self) -> str:
        return self._bind_host

    @property
    def port(self) -> int:
        return self._bound_port if self._bound_port is not None else self._requested_port

    @property
    def base_url(self) -> str:
        host_fmt = f"[{self._bind_host}]" if ":" in self._bind_host else self._bind_host
        return f"http://{host_fmt}:{self.port}"

    @property
    def is_draining(self) -> bool:
        return self._draining

    @property
    def auth_required(self) -> bool:
        return self._api_token is not None

    @property
    def api_token(self) -> str | None:
        return self._api_token

    @property
    def token_autogenerated(self) -> bool:
        return self._token_autogenerated

    def _is_allowed_host_header(self, host_header: str | None) -> bool:
        if host_header is None:
            return False
        raw_untrimmed = str(host_header)
        if not raw_untrimmed or any(
            ch in raw_untrimmed for ch in ("\r", "\n", " ", "\t", "/", "\\", "@", "?", "#")
        ) or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_untrimmed):
            return False
        raw = raw_untrimmed.strip()
        if not raw:
            return False
        host_part: str
        if raw.startswith("["):
            end_bracket = raw.find("]")
            if end_bracket <= 1:
                return False
            host_part = raw[1:end_bracket].lower()
            rest = raw[end_bracket + 1 :]
            if rest:
                if not rest.startswith(":"):
                    return False
                port_s = rest[1:]
                if not port_s.isdigit() or not (1 <= int(port_s) <= 65535):
                    return False
        else:
            colon_count = raw.count(":")
            if colon_count > 1:
                return False
            if colon_count == 1:
                host_part, port_s = raw.split(":", 1)
                if not host_part or not port_s.isdigit() or not (1 <= int(port_s) <= 65535):
                    return False
                host_part = host_part.lower()
            else:
                host_part = raw.lower()
        if not host_part:
            return False
        if self._explicit_allowed_hosts is not None:
            return host_part in self._explicit_allowed_hosts
        if self._bind_host in ("0.0.0.0", "::"):
            # Non-loopback wildcard binds already enforce mandatory bearer token authentication.
            return True
        return host_part in self._allowed_hosts

    def _is_allowed_origin_header(self, origin_header: str | None) -> bool:
        if origin_header is None:
            return True
        raw = str(origin_header).strip()
        if not raw or raw.lower() == "null":
            return False
        try:
            parsed = urllib.parse.urlsplit(raw)
        except ValueError:
            return False
        if parsed.scheme != "http":
            return False
        if parsed.username is not None or parsed.password is not None:
            return False
        if parsed.path != "" or parsed.query != "" or parsed.fragment != "":
            return False
        if not parsed.hostname:
            return False
        origin_host = parsed.hostname.lower()
        if not is_strict_loopback_host(origin_host):
            return False
        try:
            origin_port = parsed.port if parsed.port is not None else 80
        except ValueError:
            return False
        if self.port > 0 and origin_port != self.port:
            return False
        return True

    @staticmethod
    def _is_json_content_type(content_type: str | None) -> bool:
        if not content_type:
            return False
        media_type = str(content_type).split(";", 1)[0].strip().lower()
        return media_type == "application/json"

    def _verify_auth(self, headers: Mapping[str, str]) -> bool:
        if self._api_token is None:
            return True
        auth = headers.get("authorization", "").strip()
        candidate: str | None = None
        if auth:
            parts = auth.split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                candidate = parts[1].strip()
        if candidate is None:
            alt = headers.get("x-actuator-token", "").strip()
            if alt:
                candidate = alt
        if not candidate:
            return False
        return hmac.compare_digest(candidate, self._api_token)

    def _get_slot(self, session_id: str) -> _SessionSlot:
        with self._sessions_lock:
            slot = self._sessions.get(session_id)
        if slot is None:
            raise ProtocolError(f"Unknown session {session_id!r}.", status_code=404)
        return slot

    def _reserve_compute_budget(
        self,
        slot: _SessionSlot,
        *,
        context: str,
    ) -> tuple[SpendReservation | None, float]:
        ledger = slot.ledger
        t0 = time.monotonic()
        if ledger.max_cost_usd is None:
            return None, t0
        if ledger.stopped_budget:
            snap = ledger.snapshot()
            raise SpendLimitExceededError(
                f"Spend limit already reached before {context} "
                f"(total=${snap['total_usd']:.6f}, max_cost_usd=${ledger.max_cost_usd:.6f}).",
                facts=snap,
            )
        reservation = ledger.reserve(
            "local:trainer_api",
            max_input_tokens=0,
            max_output_tokens=0,
            gpu_seconds=self.estimated_call_gpu_seconds,
            is_local=True,
            gpu_hourly_usd=ledger.gpu_hourly_usd,
        )
        return reservation, t0

    def _settle_compute_budget(
        self,
        slot: _SessionSlot,
        reservation: SpendReservation | None,
        t0: float,
        *,
        failed: bool = False,
    ) -> None:
        if reservation is None:
            return
        if failed:
            slot.ledger.release(reservation)
            return
        elapsed = max(time.monotonic() - t0, self.estimated_call_gpu_seconds)
        try:
            slot.ledger.settle(
                reservation,
                actual_input_tokens=0,
                actual_output_tokens=0,
                actual_gpu_seconds=elapsed,
                failed=False,
            )
        except SpendLimitExceededError:
            # The call already completed; ledger has marked stopped_budget=True so future
            # compute calls fail closed while this completed step returns cleanly.
            pass

    def _enter_request(self, *, allow_during_drain: bool) -> bool:
        with self._inflight_cond:
            if self._draining and not allow_during_drain:
                return False
            self._inflight += 1
            return True

    def _exit_request(self) -> None:
        with self._inflight_cond:
            self._inflight = max(0, self._inflight - 1)
            if self._inflight == 0:
                self._inflight_cond.notify_all()

    def drain(self, timeout_s: float | None = None) -> None:
        """Stop accepting new compute calls, wait for in-flight requests, and close sessions."""
        wait_s = self.drain_timeout_s if timeout_s is None else max(0.0, float(timeout_s))
        deadline = time.monotonic() + wait_s
        with self._inflight_cond:
            self._draining = True
            while self._inflight > 0:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._inflight_cond.wait(timeout=rem)

        with self._sessions_lock:
            slots = list(self._sessions.values())
            self._sessions.clear()
        for slot in slots:
            try:
                slot.session.close()
            except Exception:
                pass

    def _create_session_sync(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        merged = dict(payload)
        merged.setdefault("backend", self.default_backend)
        req = CreateSessionRequest.from_dict(merged)
        sid = f"sess_{secrets.token_hex(8)}"
        sess_work_dir = (self.work_dir / sid) if self.work_dir is not None else None
        max_cost = (
            req.max_cost_usd if req.max_cost_usd is not None else self.default_max_cost_usd
        )
        gpu_hourly = (
            req.gpu_hourly_usd if req.gpu_hourly_usd is not None else self.default_gpu_hourly_usd
        )
        ledger_path = (sess_work_dir / "spend.json") if sess_work_dir is not None else None
        ledger = SpendLedger(
            max_cost_usd=max_cost,
            gpu_hourly_usd=gpu_hourly,
            ledger_path=ledger_path,
        )
        session = create_trainer_session(sid, req, work_dir=sess_work_dir)
        slot = _SessionSlot(session=session, ledger=ledger)
        with self._sessions_lock:
            self._sessions[sid] = slot
        return {
            **session.status_dict(),
            "last_seq": slot.last_seq,
            "spend": ledger.snapshot(),
        }

    def _list_sessions_sync(self) -> list[dict[str, Any]]:
        with self._sessions_lock:
            slots = list(self._sessions.values())
        return [
            {
                **slot.session.status_dict(),
                "last_seq": slot.last_seq,
                "spend": slot.ledger.snapshot(),
            }
            for slot in slots
        ]

    def _get_session_sync(self, session_id: str) -> dict[str, Any]:
        slot = self._get_slot(session_id)
        return {
            **slot.session.status_dict(),
            "last_seq": slot.last_seq,
            "spend": slot.ledger.snapshot(),
        }

    def _close_session_sync(self, session_id: str) -> dict[str, Any]:
        with self._sessions_lock:
            slot = self._sessions.pop(session_id, None)
        if slot is None:
            raise ProtocolError(f"Unknown session {session_id!r}.", status_code=404)
        spend_snap = slot.ledger.snapshot()
        slot.session.close()
        return {"session_id": session_id, "closed": True, "spend": spend_snap}

    def _run_train_op_sync(
        self,
        session_id: str,
        *,
        action: str,
        raw_payload: Mapping[str, Any],
        enforce_budget: bool,
    ) -> tuple[int, dict[str, Any], bool]:
        slot = self._get_slot(session_id)
        if action == "forward_backward":
            req_obj: Any = ForwardBackwardRequest.from_dict(raw_payload)
        elif action == "optim_step":
            req_obj = OptimStepRequest.from_dict(raw_payload)
        elif action == "snapshot":
            req_obj = SnapshotRequest.from_dict(raw_payload)
        elif action == "save_state":
            req_obj = SaveStateRequest.from_dict(raw_payload)
        elif action == "export":
            req_obj = ExportRequest.from_dict(raw_payload)
        else:
            raise ProtocolError(f"Unknown train action {action!r}.")

        with slot.train_lock:
            is_replay, digest, cached_status, cached_body = slot.check_or_replay(
                seq=req_obj.seq,
                action=action,
                raw_payload=raw_payload,
            )
            if is_replay:
                assert cached_status is not None and cached_body is not None
                return cached_status, cached_body, True

            reservation: SpendReservation | None = None
            t0 = time.monotonic()
            if enforce_budget:
                reservation, t0 = self._reserve_compute_budget(slot, context=action)
            try:
                if action == "forward_backward":
                    result = slot.session.forward_backward(req_obj)
                elif action == "optim_step":
                    result = slot.session.optim_step(req_obj)
                elif action == "snapshot":
                    result = slot.session.snapshot(req_obj)
                elif action == "save_state":
                    result = slot.session.save_state(req_obj)
                else:
                    result = slot.session.export(req_obj)
            except Exception:
                self._settle_compute_budget(slot, reservation, t0, failed=True)
                raise

            self._settle_compute_budget(slot, reservation, t0, failed=False)
            result = dict(result)
            result["spend"] = slot.ledger.snapshot()
            slot.commit_seq(
                seq=req_obj.seq,
                body_sha256=digest,
                status_code=200,
                response_body=result,
            )
            return 200, result, False

    def _run_sample_lane_sync(
        self,
        session_id: str,
        *,
        action: str,
        raw_payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        slot = self._get_slot(session_id)
        if action == "sample":
            req_obj: Any = SampleRequest.from_dict(raw_payload)
        elif action == "forward":
            req_obj = ForwardRequest.from_dict(raw_payload)
        else:
            raise ProtocolError(f"Unknown sample-lane action {action!r}.")

        reservation, t0 = self._reserve_compute_budget(slot, context=action)
        try:
            result = (
                slot.session.sample(req_obj)
                if action == "sample"
                else slot.session.forward(req_obj)
            )
        except Exception:
            self._settle_compute_budget(slot, reservation, t0, failed=True)
            raise
        self._settle_compute_budget(slot, reservation, t0, failed=False)
        out = dict(result)
        out["spend"] = slot.ledger.snapshot()
        return out

    def build_app(self) -> Any:
        """Build the Starlette ASGI application (lazy ``starlette`` import)."""
        try:
            from starlette.applications import Starlette
            from starlette.requests import Request
            from starlette.responses import JSONResponse
            from starlette.routing import Route
        except ImportError as exc:
            raise ActuatorRefusal(
                "TrainerApiServer requires starlette and uvicorn "
                f"(install actuator-train[proxy] or pip install starlette uvicorn): {exc}",
                code="addon_missing",
                facts={"addon": "proxy"},
            ) from exc

        async def _read_json_bounded(request: Request) -> dict[str, Any]:
            cl = request.headers.get("content-length")
            if cl is not None:
                try:
                    if int(cl) > self.max_body_bytes:
                        raise ProtocolError(
                            f"Request body Content-Length {cl} exceeds limit ({self.max_body_bytes} bytes).",
                            status_code=413,
                        )
                except ValueError:
                    raise ProtocolError("Invalid Content-Length header.", status_code=400)
            chunks: list[bytes] = []
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > self.max_body_bytes:
                    raise ProtocolError(
                        f"Request body exceeds limit ({self.max_body_bytes} bytes).",
                        status_code=413,
                    )
                chunks.append(chunk)
            raw = b"".join(chunks)
            if not raw:
                return {}
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise ProtocolError(f"Invalid JSON request body: {exc}", status_code=400) from exc
            if not isinstance(parsed, dict):
                raise ProtocolError("Request JSON body must be an object.", status_code=400)
            return parsed

        def _error_response(exc: BaseException) -> JSONResponse:
            if isinstance(exc, SeqConflictError):
                return JSONResponse(
                    {
                        "error": "seq_conflict",
                        "message": str(exc),
                        "facts": dict(exc.facts),
                    },
                    status_code=409,
                )
            if isinstance(exc, SpendLimitExceededError):
                return JSONResponse(
                    {
                        "error": "spend_limit_exceeded",
                        "message": str(exc),
                        "facts": dict(exc.facts),
                    },
                    status_code=402,
                )
            if isinstance(exc, UnknownPriceError):
                return JSONResponse(
                    {
                        "error": "unknown_price",
                        "message": str(exc),
                        "facts": dict(exc.facts),
                    },
                    status_code=400,
                )
            if isinstance(exc, SessionCorruptedError):
                return JSONResponse(
                    {
                        "error": "session_corrupted",
                        "message": str(exc),
                        "facts": dict(exc.facts),
                    },
                    status_code=409,
                )
            if isinstance(exc, SnapshotNotFoundError):
                return JSONResponse(
                    {
                        "error": "not_found",
                        "message": str(exc),
                        "facts": dict(exc.facts),
                    },
                    status_code=404,
                )
            if isinstance(exc, ProtocolError):
                return JSONResponse(
                    {
                        "error": exc.code or "protocol_error",
                        "message": str(exc),
                        "facts": dict(exc.facts),
                    },
                    status_code=exc.status_code,
                )
            if isinstance(exc, KeyError):
                return JSONResponse(
                    {"error": "not_found", "message": str(exc)},
                    status_code=404,
                )
            if isinstance(exc, (IPCClosedError, IPCError)):
                return JSONResponse(
                    {
                        "error": "service_unavailable",
                        "message": str(exc),
                        "facts": dict(exc.facts),
                    },
                    status_code=503,
                )
            if isinstance(exc, ValueError):
                return JSONResponse(
                    {"error": "invalid_value", "message": str(exc)},
                    status_code=400,
                )
            if isinstance(exc, SpendError):
                return JSONResponse(
                    {"error": exc.code or "spend_error", "message": str(exc)},
                    status_code=400,
                )
            if isinstance(exc, ActuatorRefusal):
                status = 507 if exc.code == "out_of_memory" else 400
                return JSONResponse(
                    {
                        "error": exc.code or "refused",
                        "message": str(exc),
                        "facts": dict(exc.facts),
                    },
                    status_code=status,
                )
            return JSONResponse(
                {"error": "internal_error", "message": str(exc)},
                status_code=500,
            )

        def _security_guard(
            request: Request,
            *,
            require_auth: bool = True,
            require_json_ct: bool = False,
        ) -> JSONResponse | None:
            headers = {k.lower(): v for k, v in request.headers.items()}
            if not self._is_allowed_host_header(headers.get("host")):
                return JSONResponse(
                    {
                        "error": "forbidden_host",
                        "message": f"Host header {headers.get('host')!r} is not allowed.",
                    },
                    status_code=403,
                )
            if "origin" in headers and not self._is_allowed_origin_header(headers.get("origin")):
                return JSONResponse(
                    {
                        "error": "forbidden_origin",
                        "message": f"Origin header {headers.get('origin')!r} is not allowed.",
                    },
                    status_code=403,
                )
            if require_auth and not self._verify_auth(headers):
                return JSONResponse(
                    {"error": "unauthorized", "message": "Missing or invalid bearer API token."},
                    status_code=401,
                )
            if require_json_ct or request.method.upper() in ("POST", "PUT", "PATCH"):
                if not self._is_json_content_type(headers.get("content-type")):
                    return JSONResponse(
                        {
                            "error": "unsupported_media_type",
                            "message": "Content-Type must be application/json.",
                        },
                        status_code=415,
                    )
            return None

        async def healthz(request: Request) -> JSONResponse:
            blocked = _security_guard(request, require_auth=False, require_json_ct=False)
            if blocked is not None:
                return blocked
            # Strictly lock-free: never acquires _sessions_lock or any session training lock!
            session_count = len(self._sessions)
            return JSONResponse(
                {
                    "status": "draining" if self._draining else "ok",
                    "draining": self._draining,
                    "protocol_version": PROTOCOL_VERSION,
                    "sessions": session_count,
                    "auth_required": self.auth_required,
                }
            )

        async def create_session(request: Request) -> JSONResponse:
            blocked = _security_guard(request, require_auth=True, require_json_ct=True)
            if blocked is not None:
                return blocked
            if not self._enter_request(allow_during_drain=False):
                return JSONResponse(
                    {"error": "draining", "message": "Server is draining; not accepting new sessions."},
                    status_code=503,
                )
            try:
                body = await _read_json_bounded(request)
                res = await asyncio.to_thread(self._create_session_sync, body)
                return JSONResponse(res, status_code=201)
            except BaseException as exc:
                return _error_response(exc)
            finally:
                self._exit_request()

        async def list_sessions(request: Request) -> JSONResponse:
            blocked = _security_guard(request, require_auth=True, require_json_ct=False)
            if blocked is not None:
                return blocked
            try:
                items = await asyncio.to_thread(self._list_sessions_sync)
                return JSONResponse({"sessions": items})
            except BaseException as exc:
                return _error_response(exc)

        async def get_session(request: Request) -> JSONResponse:
            blocked = _security_guard(request, require_auth=True, require_json_ct=False)
            if blocked is not None:
                return blocked
            try:
                res = await asyncio.to_thread(
                    self._get_session_sync, request.path_params["session_id"]
                )
                return JSONResponse(res)
            except BaseException as exc:
                return _error_response(exc)

        async def delete_session(request: Request) -> JSONResponse:
            blocked = _security_guard(request, require_auth=True, require_json_ct=False)
            if blocked is not None:
                return blocked
            # Always allowed, even during drain or after budget exhaustion.
            self._enter_request(allow_during_drain=True)
            try:
                res = await asyncio.to_thread(
                    self._close_session_sync, request.path_params["session_id"]
                )
                return JSONResponse(res)
            except BaseException as exc:
                return _error_response(exc)
            finally:
                self._exit_request()

        def _make_train_handler(
            action: str,
            *,
            enforce_budget: bool,
            allow_during_drain: bool,
        ) -> Any:
            async def _handler(request: Request) -> JSONResponse:
                blocked = _security_guard(request, require_auth=True, require_json_ct=True)
                if blocked is not None:
                    return blocked
                if not self._enter_request(allow_during_drain=allow_during_drain):
                    return JSONResponse(
                        {"error": "draining", "message": "Server is draining."},
                        status_code=503,
                    )
                try:
                    body = await _read_json_bounded(request)
                    status_code, res, replayed = await asyncio.to_thread(
                        self._run_train_op_sync,
                        request.path_params["session_id"],
                        action=action,
                        raw_payload=body,
                        enforce_budget=enforce_budget,
                    )
                    headers = {"X-Idempotent-Replay": "true"} if replayed else {}
                    return JSONResponse(res, status_code=status_code, headers=headers)
                except BaseException as exc:
                    return _error_response(exc)
                finally:
                    self._exit_request()

            return _handler

        def _make_sample_handler(action: str) -> Any:
            async def _handler(request: Request) -> JSONResponse:
                blocked = _security_guard(request, require_auth=True, require_json_ct=True)
                if blocked is not None:
                    return blocked
                if not self._enter_request(allow_during_drain=False):
                    return JSONResponse(
                        {"error": "draining", "message": "Server is draining."},
                        status_code=503,
                    )
                try:
                    body = await _read_json_bounded(request)
                    res = await asyncio.to_thread(
                        self._run_sample_lane_sync,
                        request.path_params["session_id"],
                        action=action,
                        raw_payload=body,
                    )
                    return JSONResponse(res)
                except BaseException as exc:
                    return _error_response(exc)
                finally:
                    self._exit_request()

            return _handler

        routes = [
            Route("/healthz", healthz, methods=["GET"]),
            Route("/v1/sessions", create_session, methods=["POST"]),
            Route("/v1/sessions", list_sessions, methods=["GET"]),
            Route("/v1/sessions/{session_id}", get_session, methods=["GET"]),
            Route("/v1/sessions/{session_id}", delete_session, methods=["DELETE"]),
            # Train lane (strictly ordered seq + idempotency).
            Route(
                "/v1/sessions/{session_id}/forward_backward",
                _make_train_handler(
                    "forward_backward", enforce_budget=True, allow_during_drain=False
                ),
                methods=["POST"],
            ),
            Route(
                "/v1/sessions/{session_id}/optim_step",
                _make_train_handler(
                    "optim_step", enforce_budget=False, allow_during_drain=True
                ),
                methods=["POST"],
            ),
            Route(
                "/v1/sessions/{session_id}/snapshot",
                _make_train_handler(
                    "snapshot", enforce_budget=False, allow_during_drain=True
                ),
                methods=["POST"],
            ),
            Route(
                "/v1/sessions/{session_id}/save_state",
                _make_train_handler(
                    "save_state", enforce_budget=False, allow_during_drain=True
                ),
                methods=["POST"],
            ),
            Route(
                "/v1/sessions/{session_id}/export",
                _make_train_handler(
                    "export", enforce_budget=False, allow_during_drain=True
                ),
                methods=["POST"],
            ),
            # Sample lane (concurrent read/sample, independent of train-lane seq).
            Route(
                "/v1/sessions/{session_id}/forward",
                _make_sample_handler("forward"),
                methods=["POST"],
            ),
            Route(
                "/v1/sessions/{session_id}/sample",
                _make_sample_handler("sample"),
                methods=["POST"],
            ),
        ]
        return Starlette(routes=routes)

    def _bind_listen_socket(self) -> socket.socket:
        family = socket.AF_INET6 if ":" in self._bind_host else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self._bind_host, self._requested_port))
        sock.listen(128)
        self._bound_port = int(sock.getsockname()[1])
        return sock

    def serve_forever(self, *, log_level: str = "warning") -> None:
        """Run the uvicorn server in the foreground until stopped, then drain cleanly."""
        try:
            import uvicorn
        except ImportError as exc:
            raise ActuatorRefusal(
                "TrainerApiServer requires uvicorn (pip install uvicorn starlette).",
                code="addon_missing",
                facts={"addon": "proxy"},
            ) from exc

        app = self.build_app()
        sock = self._bind_listen_socket()
        self._bound_socket = sock
        config = uvicorn.Config(
            app,
            host=self._bind_host,
            port=self.port,
            log_level=log_level,
            access_log=False,
        )
        server = uvicorn.Server(config)
        self._uvicorn_server = server
        try:
            server.run(sockets=[sock])
        finally:
            self.drain()
            try:
                sock.close()
            except OSError:
                pass
            self._bound_socket = None

    def start_in_thread(self, *, log_level: str = "error", startup_timeout_s: float = 10.0) -> str:
        """Start the server in a background daemon thread and return its ``base_url``."""
        try:
            import uvicorn
        except ImportError as exc:
            raise ActuatorRefusal(
                "TrainerApiServer requires uvicorn (pip install uvicorn starlette).",
                code="addon_missing",
                facts={"addon": "proxy"},
            ) from exc

        app = self.build_app()
        sock = self._bind_listen_socket()
        self._bound_socket = sock
        config = uvicorn.Config(
            app,
            host=self._bind_host,
            port=self.port,
            log_level=log_level,
            access_log=False,
        )
        server = uvicorn.Server(config)
        # Do not override process signal handlers when running inside a background thread.
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._uvicorn_server = server

        def _target() -> None:
            try:
                server.run(sockets=[sock])
            finally:
                try:
                    sock.close()
                except OSError:
                    pass

        thread = threading.Thread(target=_target, name="actuator-trainer-api-http", daemon=True)
        self._thread = thread
        thread.start()

        deadline = time.monotonic() + startup_timeout_s
        while not getattr(server, "started", False):
            if not thread.is_alive():
                raise ActuatorRefusal("Trainer API server failed to start.", code="runtime_failed")
            if time.monotonic() >= deadline:
                self.stop()
                raise ActuatorRefusal(
                    f"Trainer API server did not become ready within {startup_timeout_s}s.",
                    code="runtime_failed",
                )
            time.sleep(0.01)
        return self.base_url

    def stop(self, *, drain_timeout_s: float | None = None) -> None:
        """Gracefully drain sessions and stop a background-threaded server."""
        self.drain(timeout_s=drain_timeout_s)
        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._thread = None
        self._uvicorn_server = None
        if self._bound_socket is not None:
            try:
                self._bound_socket.close()
            except OSError:
                pass
            self._bound_socket = None

    def __enter__(self) -> TrainerApiServer:
        self.start_in_thread()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()

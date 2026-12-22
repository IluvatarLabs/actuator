"""Hardened Harbor capture ASGI middleware, HMAC trajectory auth, and trace persistence.

Delegates constant-time HMAC auth to :mod:`actuator.net.auth`, redaction to
:mod:`actuator.net.redact`, and Uvicorn/ASGI lifecycle to :mod:`actuator.proxy.relay`.
"""

from __future__ import annotations

import json
import logging
import posixpath
import re
import secrets
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.adapters.trl._harbor_sandbox import _INTERNAL_HEALTH_HEADER, write_secure_json
from actuator.net.auth import (
    constant_time_equal,
    extract_bearer_token as _net_extract_bearer_token,
    generate_token,
    sign_hmac_sha256,
    verify_hmac_sha256,
)
from actuator.net.redact import (
    SENSITIVE_HEADERS as _NET_SENSITIVE_HEADERS,
    redact_headers as _net_redact_headers,
    redact_mapping as _net_redact_mapping,
    redact_text as _net_redact_text,
)
from actuator.proxy.relay import (
    UvicornServerRunner,
    make_replay_receive,
    read_asgi_body,
    send_asgi_json,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ALLOWED_UPSTREAM_PATHS",
    "DENIED_CONTROL_PATHS",
    "SENSITIVE_HEADERS",
    "TrajectoryAuthManager",
    "VerifiedTrajectoryToken",
    "build_guarded_capture_asgi",
    "extract_bearer_token",
    "is_allowed_upstream_path",
    "normalize_openenv_llm_url",
    "sanitize_headers_and_secrets",
    "write_sanitized_trace",
]

ALLOWED_UPSTREAM_PATHS: frozenset[str] = frozenset(
    {"/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages", "/v1/models"}
)
DENIED_CONTROL_PATHS: frozenset[str] = frozenset(
    {
        "/v1/load_lora_adapter",
        "/v1/unload_lora_adapter",
        "/sleep",
        "/wake_up",
        "/pause",
        "/resume",
        "/collective_rpc",
        "/init_communicator",
        "/is_sleeping",
        "/reset_prefix_cache",
        "/sessions",
        "/metrics",
    }
)
SENSITIVE_HEADERS: frozenset[str] = _NET_SENSITIVE_HEADERS | frozenset(
    {"x-forwarded-authorization"}
)

_ANTHROPIC_THINKING_BUDGETS: dict[str, int] = {
    "low": 1024,
    "medium": 4096,
    "high": 16384,
    "xhigh": 32768,
}
_OPENENV_LEAF_SUFFIXES: tuple[str, ...] = (
    "/chat/completions",
    "/completions",
    "/responses",
    "/messages",
)
_OVERLAY_INJECT_PATHS: frozenset[str] = frozenset(
    {"/v1/chat/completions", "/v1/responses", "/v1/messages"}
)
_SAFE_TOKEN_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SAFE_TRAJ_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MAX_USAGE_CAPTURE_BYTES = 4 * 1024 * 1024


def is_allowed_upstream_path(path: str) -> bool:
    """Return ``True`` strictly for allowlisted inference paths; deny all control/dev routes."""
    if not isinstance(path, str) or not path or not path.startswith("/"):
        return False
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch in "?#\\% ;" for ch in path):
        return False
    if ".." in path or "//" in path or "/./" in path or path.endswith("/."):
        return False
    parsed = urllib.parse.urlsplit(path)
    if (
        parsed.scheme
        or parsed.netloc
        or parsed.query
        or parsed.fragment
        or posixpath.normpath(path) != path
    ):
        return False
    return path not in DENIED_CONTROL_PATHS and path in ALLOWED_UPSTREAM_PATHS


@dataclass(frozen=True)
class VerifiedTrajectoryToken:
    """Identity extracted from a verified HMAC-SHA256 trajectory token."""

    run_id: str
    group_id: str
    traj_id: str


class TrajectoryAuthManager:
    """Per-run CSPRNG secret and HMAC-SHA256 bearer token issuer/verifier over :mod:`actuator.net.auth`."""

    def __init__(self, *, run_id: str | None = None, run_secret: str | None = None) -> None:
        resolved_run_id = run_id if run_id is not None else f"run-{secrets.token_hex(8)}"
        if not isinstance(resolved_run_id, str) or not _SAFE_TOKEN_PART_RE.fullmatch(
            resolved_run_id
        ):
            raise ValueError(
                (
                    f"invalid run_id {resolved_run_id!r}; expected 1-64 [A-Za-z0-9_-] "
                    "characters without dots"
                )
            )
        resolved_secret = run_secret if run_secret is not None else generate_token(32)
        if not isinstance(resolved_secret, str) or not resolved_secret:
            raise ValueError("run_secret must be a non-empty string")
        self.run_id = resolved_run_id
        self._run_secret = resolved_secret

    @property
    def run_secret(self) -> str:
        return self._run_secret

    def __repr__(self) -> str:
        return f"TrajectoryAuthManager(run_id={self.run_id!r}, run_secret='<redacted>')"

    def issue_token(self, group_id: str, traj_id: str) -> str:
        """Mint ``f'{run_id}.{group_id}.{traj_id}.{sig}'`` signed with HMAC-SHA256."""
        if not isinstance(group_id, str) or not _SAFE_TOKEN_PART_RE.fullmatch(group_id):
            raise ValueError(
                f"invalid group_id {group_id!r}; expected 1-64 [A-Za-z0-9_-] characters"
            )
        if not isinstance(traj_id, str) or not _SAFE_TRAJ_PART_RE.fullmatch(traj_id):
            raise ValueError(
                f"invalid traj_id {traj_id!r}; expected 1-128 [A-Za-z0-9._-] characters"
            )
        sig = sign_hmac_sha256(self._run_secret, f"{self.run_id}\x00{group_id}\x00{traj_id}")
        return f"{self.run_id}.{group_id}.{traj_id}.{sig}"

    def authenticate(
        self,
        token: str | None,
        *,
        expected_group_id: str | None = None,
        expected_traj_id: str | None = None,
    ) -> VerifiedTrajectoryToken | None:
        """Verify ``token`` in constant time and return parsed identity or ``None``."""
        if not isinstance(token, str) or not token or any(ch.isspace() for ch in token):
            return None
        payload, sep, offered_sig = token.rpartition(".")
        if sep != "." or len(offered_sig) != 64:
            return None
        parts = payload.split(".", 2)
        if len(parts) != 3:
            return None
        tok_run, tok_grp, tok_traj = parts
        if not (
            _SAFE_TOKEN_PART_RE.fullmatch(tok_run)
            and _SAFE_TOKEN_PART_RE.fullmatch(tok_grp)
            and _SAFE_TRAJ_PART_RE.fullmatch(tok_traj)
        ):
            return None
        sig_ok = verify_hmac_sha256(
            self._run_secret, f"{tok_run}\x00{tok_grp}\x00{tok_traj}", offered_sig
        )
        run_ok = constant_time_equal(tok_run, self.run_id)
        if not (sig_ok and run_ok):
            return None
        if expected_group_id is not None and not constant_time_equal(tok_grp, expected_group_id):
            return None
        if expected_traj_id is not None and not constant_time_equal(tok_traj, expected_traj_id):
            return None
        return VerifiedTrajectoryToken(run_id=tok_run, group_id=tok_grp, traj_id=tok_traj)

    def verify_token(
        self,
        token: str | None,
        *,
        expected_group_id: str | None = None,
        expected_traj_id: str | None = None,
    ) -> bool:
        """Return ``True`` iff ``token`` is validly HMAC-signed for this run."""
        return (
            self.authenticate(
                token, expected_group_id=expected_group_id, expected_traj_id=expected_traj_id
            )
            is not None
        )


def extract_bearer_token(headers: Mapping[str, str]) -> str | None:
    """Extract trajectory bearer/API token from standard OpenAI/Anthropic/Google headers."""
    return _net_extract_bearer_token(headers, extra_headers=("x-api-key", "x-goog-api-key"))


def sanitize_headers_and_secrets(
    headers: Mapping[str, str] | None,
    body_text: str | None = None,
    *,
    extra_secrets: Sequence[str] = (),
) -> tuple[dict[str, str], str]:
    """Strip sensitive auth/cookie headers and redact credentials/PII before any trace write."""
    filtered = {
        str(k): str(v)
        for k, v in (headers or {}).items()
        if str(k).strip().lower() not in SENSITIVE_HEADERS
    }
    clean_headers, _ = _net_redact_headers(
        filtered, redact_secrets=True, redact_pii=True, extra_secrets=extra_secrets
    )
    clean_body, _ = _net_redact_text(
        body_text or "", redact_secrets=True, redact_pii=True, extra_secrets=extra_secrets
    )
    return clean_headers, clean_body


def write_sanitized_trace(
    trace_path: Path,
    *,
    headers: Mapping[str, str] | None,
    body_text: str | None,
    metadata: Mapping[str, Any] | None = None,
    extra_secrets: Sequence[str] = (),
) -> Path:
    """Sanitize headers and body BEFORE persisting a ``0600`` trace file in a ``0700`` dir."""
    clean_headers, clean_body = sanitize_headers_and_secrets(
        headers, body_text, extra_secrets=extra_secrets
    )
    record: dict[str, Any] = {"headers": clean_headers, "body": clean_body}
    if metadata is not None:
        raw_meta = json.loads(json.dumps(dict(metadata), sort_keys=True, default=str))
        record["metadata"], _ = _net_redact_mapping(
            raw_meta, redact_secrets=True, redact_pii=True, extra_secrets=extra_secrets
        )
    return write_secure_json(trace_path, record)


def normalize_openenv_llm_url(url: str) -> str:
    """Normalize an inference base URL to OpenEnv's canonical ``InferenceClient`` convention."""
    parsed = urllib.parse.urlsplit(str(url or "").strip().rstrip("/"))
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"invalid OpenEnv llm_url {url!r}; expected http:// or https:// URL")
    path = parsed.path.rstrip("/")
    for suffix in _OPENENV_LEAF_SUFFIXES:
        if path.endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            break
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path or "/v1", "", ""))


def _usage_tokens_from_obj(obj: Any) -> tuple[int, int]:
    if not isinstance(obj, Mapping):
        return 0, 0
    usage = obj.get("usage")
    if not isinstance(usage, Mapping):
        resp = obj.get("response")
        if isinstance(resp, Mapping):
            usage = resp.get("usage")
    if not isinstance(usage, Mapping):
        return 0, 0
    out_tok = next(
        (
            int(v)
            for k in ("completion_tokens", "output_tokens")
            if isinstance(v := usage.get(k), int) and not isinstance(v, bool) and v > 0
        ),
        0,
    )
    reas_tok = 0
    for dkey in ("completion_tokens_details", "output_tokens_details"):
        d = usage.get(dkey)
        if isinstance(d, Mapping):
            v = d.get("reasoning_tokens")
            if (isinstance(v, int)) and (not isinstance(v, bool)) and (v > 0):
                reas_tok = int(v)
                break
    return out_tok, reas_tok


def _extract_usage_tokens(body: bytes, *, content_type: str = "") -> tuple[int, int]:
    if not body or b'"usage"' not in body:
        return 0, 0
    if "text/event-stream" in content_type.lower() or body.lstrip().startswith(
        (b"data:", b"event:")
    ):
        from actuator.data.jsonl import iter_jsonl_lines

        max_out = max_reas = 0
        for raw_line in iter_jsonl_lines(body.decode("utf-8", errors="replace")):
            line = raw_line.strip()
            if not line.startswith("data:") or '"usage"' not in line:
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                out_t, reas_t = _usage_tokens_from_obj(json.loads(data_str))
            except ValueError:
                continue
            max_out = max(max_out, out_t)
            max_reas = max(max_reas, reas_t)
        return max_out, max_reas
    try:
        return _usage_tokens_from_obj(json.loads(body.decode("utf-8", errors="replace")))
    except ValueError:
        return 0, 0


def _probe_served_max_model_len(
    llm_url: str, *, model_name: str | None = None, api_key: str | None = None, timeout: float = 2.0
) -> int | None:
    try:
        base = normalize_openenv_llm_url(llm_url).rstrip("/")
    except ValueError:
        return None
    req = urllib.request.Request(
        f"{base}/models",
        headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            if not (200 <= int(resp.status) < 300):
                return None
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (OSError, ValueError) as exc:
        logger.debug("Best-effort max_model_len probe skipped: %s", exc)
        return None
    data = payload.get("data") if isinstance(payload, Mapping) else None
    if not isinstance(data, Sequence) or isinstance(data, (str, bytes)):
        return None
    for ordered in (
        [
            i
            for i in data
            if isinstance(i, Mapping) and model_name and str(i.get("id") or "") == model_name
        ],
        data,
    ):
        for item in ordered:
            if isinstance(item, Mapping):
                v = item.get("max_model_len")
                if (isinstance(v, int)) and (not isinstance(v, bool)) and (v > 0):
                    return int(v)
    return None


def _apply_trajectory_request_overlay(
    path: str,
    body: dict[str, Any],
    *,
    overlay_text: str | None = None,
    sampling_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Inject candidate harness prompt/skills/tool rules and sampling overrides into a JSON body."""
    updated = dict(body)
    prompt_overlay = (overlay_text or "").strip()
    if prompt_overlay:
        if path == "/v1/chat/completions":
            msgs = list(updated["messages"]) if isinstance(updated.get("messages"), list) else []
            injected = False
            for idx, item in enumerate(msgs):
                if isinstance(item, dict) and item.get("role") in ("system", "developer"):
                    mc = dict(item)
                    content = item.get("content")
                    if isinstance(content, str) and prompt_overlay not in content:
                        mc["content"] = (
                            f"{content}\n\n{prompt_overlay}" if content.strip() else prompt_overlay
                        )
                    elif isinstance(content, list) and not any(
                        prompt_overlay in str(p.get("text", ""))
                        for p in content
                        if isinstance(p, dict)
                    ):
                        mc["content"] = [*content, {"type": "text", "text": prompt_overlay}]
                    elif not isinstance(content, (str, list)):
                        mc["content"] = prompt_overlay
                    msgs[idx], injected = mc, True
                    break
            if not injected:
                msgs.insert(0, {"role": "system", "content": prompt_overlay})
            updated["messages"] = msgs
        elif path == "/v1/responses":
            ex = updated.get("instructions")
            updated["instructions"] = (
                (f"{ex}\n\n{prompt_overlay}" if prompt_overlay not in ex else ex)
                if isinstance(ex, str) and ex.strip()
                else prompt_overlay
            )
        elif path == "/v1/messages":
            ex = updated.get("system")
            if isinstance(ex, str) and ex.strip():
                updated["system"] = f"{ex}\n\n{prompt_overlay}" if prompt_overlay not in ex else ex
            elif isinstance(ex, list):
                if not any(
                    prompt_overlay in str(p.get("text", "")) for p in ex if isinstance(p, dict)
                ):
                    updated["system"] = [*ex, {"type": "text", "text": prompt_overlay}]
            else:
                updated["system"] = prompt_overlay
    if sampling_overrides:
        if "seed" in sampling_overrides and path in ("/v1/chat/completions", "/v1/completions"):
            updated["seed"] = int(sampling_overrides["seed"])
        if "chat_template_kwargs" in sampling_overrides:
            ctk = dict(sampling_overrides["chat_template_kwargs"])
            if path == "/v1/chat/completions":
                updated["chat_template_kwargs"] = {
                    **dict(updated.get("chat_template_kwargs") or {}),
                    **ctk,
                }
            elif path == "/v1/responses" and ctk.get("enable_thinking") is False:
                updated["reasoning"] = {"effort": "none"}
            elif path == "/v1/messages" and ctk.get("enable_thinking") is False:
                updated.pop("thinking", None)
        if "reasoning_effort" in sampling_overrides:
            eff = str(sampling_overrides["reasoning_effort"]).strip().lower()
            if path == "/v1/chat/completions":
                updated["reasoning_effort"] = eff
            elif path == "/v1/responses":
                updated["reasoning"] = {"effort": eff}
            elif path == "/v1/messages":
                updated["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": _ANTHROPIC_THINKING_BUDGETS.get(eff, 4096),
                }
    return updated


def _clamp_chat_max_tokens(
    body: Mapping[str, Any], *, served_max_model_len: int
) -> tuple[dict[str, Any], bool]:
    if served_max_model_len <= 0 or not any(
        isinstance(body.get(k), int) and not isinstance(body.get(k), bool) and int(body[k]) > 0
        for k in ("max_tokens", "max_completion_tokens")
    ):
        return dict(body), False
    chars = sum(
        len(v)
        if isinstance(v, str)
        else len(json.dumps(v, separators=(",", ":"), ensure_ascii=False))
        for k in ("messages", "tools")
        if (v := body.get(k)) is not None
    )
    headroom = max(64, served_max_model_len - max(64, chars // 3 + 256))
    updated = dict(body)
    changed = False
    for key in ("max_tokens", "max_completion_tokens"):
        raw = updated.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > headroom:
            updated[key], changed = headroom, True
    return updated, changed


def _rewrite_auth_headers(
    raw_headers: list[tuple[bytes, bytes]], mapped_sid: str
) -> list[tuple[bytes, bytes]]:
    out: list[tuple[bytes, bytes]] = []
    for k_b, v_b in raw_headers:
        k_low = k_b.decode("latin-1").lower()
        if k_low == "authorization":
            out.append((k_b, f"Bearer {mapped_sid}".encode("latin-1")))
        elif k_low in ("x-api-key", "x-goog-api-key"):
            out.append((k_b, mapped_sid.encode("latin-1")))
        else:
            out.append((k_b, v_b))
    return out


async def _maybe_patch_request_body(
    path: str,
    receive: Any,
    active_headers: list[tuple[bytes, bytes]],
    overlay_entry: Mapping[str, Any] | None,
    served_max_model_len: int | None,
) -> tuple[Any, list[tuple[bytes, bytes]], bool]:
    raw_body = await read_asgi_body(receive)
    new_body = raw_body
    changed = False
    if raw_body:
        try:
            parsed = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            parsed = None
        if isinstance(parsed, dict):
            patched = dict(parsed)
            if overlay_entry is not None:
                patched = _apply_trajectory_request_overlay(
                    path,
                    patched,
                    overlay_text=str(overlay_entry["overlay_text"])
                    if overlay_entry.get("overlay_text")
                    else None,
                    sampling_overrides=overlay_entry["sampling_overrides"]
                    if isinstance(overlay_entry.get("sampling_overrides"), Mapping)
                    else None,
                )
                changed = True
            if served_max_model_len and served_max_model_len > 0 and path == "/v1/chat/completions":
                patched, did_clamp = _clamp_chat_max_tokens(
                    patched, served_max_model_len=served_max_model_len
                )
                changed = changed or did_clamp
            if changed:
                new_body = json.dumps(patched, separators=(",", ":")).encode("utf-8")
                active_headers = [
                    (k, v)
                    for k, v in active_headers
                    if k.decode("latin-1").lower() != "content-length"
                ] + [(b"content-length", str(len(new_body)).encode("ascii"))]
    return make_replay_receive(new_body, receive), active_headers, changed


def _wrap_usage_send(send: Any, usage_totals: dict[str, dict[str, int]], token: str) -> Any:
    chunks: list[bytes] = []
    state: dict[str, Any] = {"content_type": "", "size": 0, "overflow": False}

    async def _capturing_send(message: dict[str, Any]) -> None:
        mtype = message.get("type")
        if mtype == "http.response.start":
            for k_b, v_b in message.get("headers") or ():
                if k_b.decode("latin-1").lower() == "content-type":
                    state["content_type"] = v_b.decode("latin-1")
                    break
        elif mtype == "http.response.body":
            chunk = message.get("body") or b""
            if chunk and not state["overflow"]:
                if state["size"] + len(chunk) <= _MAX_USAGE_CAPTURE_BYTES:
                    chunks.append(bytes(chunk))
                    state["size"] += len(chunk)
                else:
                    state["overflow"] = True
                    chunks.clear()
            if not message.get("more_body", False) and not state["overflow"]:
                out_t, reas_t = _extract_usage_tokens(
                    b"".join(chunks), content_type=str(state["content_type"])
                )
                if out_t > 0 or reas_t > 0:
                    entry = usage_totals.setdefault(
                        token, {"output_tokens": 0, "reasoning_tokens": 0}
                    )
                    entry["output_tokens"] += out_t
                    entry["reasoning_tokens"] += reas_t
                chunks.clear()
        await send(message)

    return _capturing_send


def build_guarded_capture_asgi(
    inner_app: Any,
    *,
    auth_manager: TrajectoryAuthManager,
    internal_health_token: str,
    allowed_paths: frozenset[str] = ALLOWED_UPSTREAM_PATHS,
    session_token_map: Mapping[str, str] | None = None,
    trajectory_overlays: Mapping[str, Mapping[str, Any]] | None = None,
    served_max_model_len: int | None = None,
    usage_totals: dict[str, dict[str, int]] | None = None,
) -> Callable[[dict[str, Any], Any, Any], Any]:
    """Wrap an ASGI capture app with strict route-allowlist, HMAC auth, and patch overlays."""

    async def guarded_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await inner_app(scope, receive, send)
            return
        raw_headers = list(scope.get("headers") or [])
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in raw_headers}
        path = str(scope.get("path") or "")
        q_raw = scope.get("query_string") or b""
        query_str = q_raw.decode("latin-1") if isinstance(q_raw, bytes) else str(q_raw)
        full_path = f"{path}?{query_str}" if query_str else path

        if path == "/health" and not query_str:
            if constant_time_equal(headers.get(_INTERNAL_HEALTH_HEADER, ""), internal_health_token):
                await inner_app(scope, receive, send)
                return
            await send_asgi_json(
                send, 403, {"error": {"message": "forbidden path", "type": "sandbox_policy_error"}}
            )
            return
        if not (is_allowed_upstream_path(full_path) and path in allowed_paths):
            await send_asgi_json(
                send,
                403,
                {
                    "error": {
                        "message": f"upstream path {path!r} is not allowed",
                        "type": "sandbox_policy_error",
                    }
                },
            )
            return
        token = extract_bearer_token(headers)
        if not auth_manager.verify_token(token) or token is None:
            await send_asgi_json(
                send,
                401,
                {
                    "error": {
                        "message": "missing or invalid trajectory HMAC token",
                        "type": "authentication_error",
                    }
                },
            )
            return

        active_headers = raw_headers
        scope_changed = False
        if session_token_map is not None and token in session_token_map:
            active_headers = _rewrite_auth_headers(active_headers, session_token_map[token])
            scope_changed = True

        active_receive = receive
        method = str(scope.get("method") or "POST").upper()
        overlay = trajectory_overlays.get(token) if trajectory_overlays is not None else None
        has_overlay = bool(
            overlay is not None
            and (overlay.get("overlay_text") or overlay.get("sampling_overrides"))
            and path in (_OVERLAY_INJECT_PATHS | {"/v1/completions"})
        )
        should_clamp = bool(
            served_max_model_len and served_max_model_len > 0 and path == "/v1/chat/completions"
        )
        if method == "POST" and (has_overlay or should_clamp):
            active_receive, active_headers, body_changed = await _maybe_patch_request_body(
                path,
                receive,
                active_headers,
                overlay if has_overlay else None,
                served_max_model_len,
            )
            scope_changed = scope_changed or body_changed

        active_send = (
            _wrap_usage_send(send, usage_totals, token)
            if (usage_totals is not None and method == "POST")
            else send
        )
        await inner_app(
            {**scope, "headers": active_headers} if scope_changed else scope,
            active_receive,
            active_send,
        )

    return guarded_app


class _TokenAliasedSession:
    def __init__(self, inner: Any, traj_token: str) -> None:
        self._inner = inner
        self._traj_token = traj_token

    @property
    def session_id(self) -> str:
        return self._traj_token

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _MappedSessionRegistry:
    def __init__(
        self, inner: Any, token_map: dict[str, str], next_token: Callable[[], str]
    ) -> None:
        self._inner = inner
        self._token_map = token_map
        self._next_token = next_token

    def create(self, session_id: str | None = None, **kwargs: Any) -> Any:
        session = self._inner.create(session_id=session_id, **kwargs)
        traj_token = self._next_token()
        self._token_map[traj_token] = str(session.session_id)
        return _TokenAliasedSession(session, traj_token)

    def delete(self, session_id: str) -> bool:
        return bool(self._inner.delete(self._token_map.pop(session_id, session_id)))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _HardenedCaptureRuntime:
    """Runs OpenEnv's ``CaptureServer`` on ``127.0.0.1`` + optional ``0600`` UDS via :class:`UvicornServerRunner`."""

    def __init__(
        self,
        *,
        capture: Any,
        auth_manager: TrajectoryAuthManager,
        port: int = 0,
        uds_path: Path | None = None,
        served_max_model_len: int | None = None,
    ) -> None:
        self.capture = capture
        self.bind_host = "127.0.0.1"
        self.uds_path = uds_path
        self.token_map: dict[str, str] = {}
        self.trajectory_overlays: dict[str, dict[str, Any]] = {}
        self.usage_totals: dict[str, dict[str, int]] = {}
        self._health_token = generate_token(24)
        self.guarded_app = build_guarded_capture_asgi(
            capture.app,
            auth_manager=auth_manager,
            internal_health_token=self._health_token,
            session_token_map=self.token_map,
            trajectory_overlays=self.trajectory_overlays,
            served_max_model_len=served_max_model_len,
            usage_totals=self.usage_totals,
        )
        self._runner = UvicornServerRunner(
            host=self.bind_host,
            port=max(0, int(port)),
            thread_name="actuator-harbor-capture",
            addon="harbor",
            label="HardenedCaptureRuntime",
            uds_path=uds_path,
        )

    @property
    def port(self) -> int:
        return self._runner.bound_port or 0

    @property
    def url(self) -> str:
        return self._runner.url

    @property
    def health_token(self) -> str:
        return self._health_token

    def _probe_health(self, bound_url: str) -> bool:
        req = urllib.request.Request(
            f"{bound_url}/health", headers={_INTERNAL_HEALTH_HEADER: self._health_token}
        )
        try:
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                return int(resp.status) == 200
        except OSError:
            return False

    def start(self, timeout_s: float = 20.0) -> None:
        self._runner.start(
            lambda: self.guarded_app, ready_timeout_s=timeout_s, readiness_probe=self._probe_health
        )

    def stop(self) -> None:
        self._runner.stop(timeout_s=10.0)

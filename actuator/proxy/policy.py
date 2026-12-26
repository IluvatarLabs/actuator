"""Proxy routing allowlists, policy definitions, and constant-time session auth."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from actuator.net import auth

CHAT_PATH = "/v1/chat/completions"
MESSAGES_PATH = "/v1/messages"
RESPONSES_PATH = "/v1/responses"
MODELS_PATH = "/v1/models"
GUARDED_PATHS = frozenset({CHAT_PATH, MESSAGES_PATH, RESPONSES_PATH})
_INFERENCE_PATHS = GUARDED_PATHS | {MODELS_PATH, "/v1/completions"}
EXACT_ALLOWED_PROXY_PATHS: frozenset[str] = _INFERENCE_PATHS | {"/healthz"}
GOOGLE_PATH_RE = re.compile(
    r"^/v1beta/models/([a-zA-Z0-9._-]+):(generateContent|streamGenerateContent)$"
)
_SESSION_ID_RE = re.compile(r"[a-zA-Z0-9._-]{1,128}")
_TOKEN_PREFIX = "sk-act-"
_SIGNED_TOKEN_RE = re.compile(rf"{_TOKEN_PREFIX}([a-zA-Z0-9_-]{{1,64}})\.([0-9a-f]{{64}})")


@dataclass(frozen=True)
class ProxyPolicy:
    """What one kind of proxy serves, by default the capture proxy; the guard shares its server."""

    name: str = "capture"
    label: str = "Capture proxy"
    addon: str = "proxy"
    captures: bool = True
    """Capture proxies check a session token and write a store; the guard does neither."""
    routes: frozenset[str] = EXACT_ALLOWED_PROXY_PATHS
    guard_routes: frozenset[str] = frozenset({MODELS_PATH, CHAT_PATH, MESSAGES_PATH})
    health_path: str = "/healthz"


CAPTURE_POLICY = ProxyPolicy()
GUARD_POLICY = ProxyPolicy(
    name="guard",
    label="GuardProxyServer",
    addon="safeagents",
    captures=False,
    routes=_INFERENCE_PATHS | {"/health"},
    guard_routes=_INFERENCE_PATHS,
    health_path="/health",
)


class ProxyAuthManager:
    def __init__(self, *, bearer_token: str | None = None) -> None:
        if bearer_token is None:
            bearer_token = auth.generate_token(32, prefix=_TOKEN_PREFIX)
        self.bearer_token = bearer_token.strip()
        if not self.bearer_token:
            raise ValueError("bearer_token must be a non-empty string")

    def issue_session_token(self, session_id: str) -> str:
        mac = auth.sign_hmac_sha256(self.bearer_token, f"sk-act:{session_id}")
        token = f"{_TOKEN_PREFIX}{session_id}.{mac}"
        if not _SIGNED_TOKEN_RE.fullmatch(token):
            raise ValueError(f"invalid session_id {session_id!r}")
        return token

    def verify(self, token: str | None) -> str | None:
        """The session a signed token names, ``""`` for the bearer token, None when refused."""
        signed = _SIGNED_TOKEN_RE.fullmatch(token or "")
        if signed and auth.verify_hmac_sha256(self.bearer_token, f"sk-act:{signed[1]}", signed[2]):
            return signed[1]
        return "" if auth.constant_time_equal(token, self.bearer_token) else None


def extract_client_token(
    headers: Mapping[str, str], query: Sequence[tuple[str, str]]
) -> str | None:
    keys = [v.strip() for k, v in query if k.strip().lower() in ("key", "api_key", "apikey")]
    in_header = auth.extract_bearer_token(headers, extra_headers=auth.API_KEY_HEADERS)
    return in_header or next(filter(None, keys), None)


def select_session_id(headers: Mapping[str, str], default_session_id: str) -> str:
    asked = (headers.get(name, "").strip() for name in ("x-actuator-session", "x-session-id"))
    return next(filter(_SESSION_ID_RE.fullmatch, asked), default_session_id)

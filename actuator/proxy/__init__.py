"""Standalone BYO-agent 4-dialect capture proxy for Actuator.

Zero heavy imports at package import time so CLI validation and base installs
remain pure ``pydantic`` + ``pyyaml`` (Apache-2.0 ``actuator-train``).
"""

from __future__ import annotations

import importlib
from typing import Any

from actuator.proxy.redact import (
    SENSITIVE_HEADERS,
    SENSITIVE_QUERY_KEYS,
    RedactionStats,
    redact_headers,
    redact_object,
    redact_text,
    redact_url,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MAX_CAPTURE_BYTES": ("actuator.proxy.dialects", "MAX_CAPTURE_BYTES"),
    "ParsedRequest": ("actuator.proxy.dialects", "ParsedRequest"),
    "ParsedResponse": ("actuator.proxy.dialects", "ParsedResponse"),
    "StreamAssembler": ("actuator.proxy.dialects", "StreamAssembler"),
    "apply_vllm_token_id_injection": ("actuator.proxy.dialects", "apply_vllm_token_id_injection"),
    "build_synthetic_sse": ("actuator.proxy.dialects", "build_synthetic_sse"),
    "create_stream_assembler": ("actuator.proxy.dialects", "create_stream_assembler"),
    "detect_dialect": ("actuator.proxy.dialects", "detect_dialect"),
    "parse_request": ("actuator.proxy.dialects", "parse_request"),
    "parse_response": ("actuator.proxy.dialects", "parse_response"),
    "render_turn_tokens": ("actuator.proxy.dialects", "render_turn_tokens"),
    "DEFAULT_ACL_SCOPE": ("actuator.proxy.store", "DEFAULT_ACL_SCOPE"),
    "DEFAULT_QUEUE_MAXSIZE": ("actuator.proxy.store", "DEFAULT_QUEUE_MAXSIZE"),
    "ProxyStore": ("actuator.proxy.store", "ProxyStore"),
    "TurnRecord": ("actuator.proxy.store", "TurnRecord"),
    "canonical_messages_hash": ("actuator.proxy.store", "canonical_messages_hash"),
    "DEFAULT_HOST": ("actuator.proxy.server", "DEFAULT_HOST"),
    "DEFAULT_PORT": ("actuator.proxy.server", "DEFAULT_PORT"),
    "EXACT_ALLOWED_PROXY_PATHS": ("actuator.proxy.server", "EXACT_ALLOWED_PROXY_PATHS"),
    "CaptureProxyServer": ("actuator.proxy.server", "CaptureProxyServer"),
    "ProxyAuthManager": ("actuator.proxy.server", "ProxyAuthManager"),
    "VerifiedAuth": ("actuator.proxy.server", "VerifiedAuth"),
    "is_allowed_proxy_path": ("actuator.proxy.server", "is_allowed_proxy_path"),
    "is_strict_loopback_host": ("actuator.proxy.server", "is_strict_loopback_host"),
    "validate_upstream_url": ("actuator.proxy.server", "validate_upstream_url"),
}

__all__ = [
    "DEFAULT_ACL_SCOPE",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "DEFAULT_QUEUE_MAXSIZE",
    "EXACT_ALLOWED_PROXY_PATHS",
    "MAX_CAPTURE_BYTES",
    "SENSITIVE_HEADERS",
    "SENSITIVE_QUERY_KEYS",
    "CaptureProxyServer",
    "ParsedRequest",
    "ParsedResponse",
    "ProxyAuthManager",
    "ProxyStore",
    "RedactionStats",
    "StreamAssembler",
    "TurnRecord",
    "VerifiedAuth",
    "apply_vllm_token_id_injection",
    "build_synthetic_sse",
    "canonical_messages_hash",
    "create_stream_assembler",
    "detect_dialect",
    "is_allowed_proxy_path",
    "is_strict_loopback_host",
    "parse_request",
    "parse_response",
    "redact_headers",
    "redact_object",
    "redact_text",
    "redact_url",
    "render_turn_tokens",
    "validate_upstream_url",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val

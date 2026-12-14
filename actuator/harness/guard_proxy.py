"""Apache-2.0 defense-in-depth tool-call guard and loopback HTTP proxy over ``atif-scan``.

Defense-in-depth scope
----------------------
This module complements container-layer ``/tests/`` isolation by inspecting model tool
calls in flight across three deterministic stages before they return to a loop-owning
agent harness. When a tool call is blocked, the proxy rewrites the tool call into a
plain-text ``[safeagents] blocked call to <tool>: <reason>`` notice with
``finish_reason="stop"`` while leaving upstream vLLM ``prompt_token_ids``, ``token_ids``,
and ``logprobs`` untouched so on-policy RL accounting stays exact and rollout reward
scoring can zero reward on blocked attempts via :func:`has_guard_block_notice`.

Dependency boundary
-------------------
All inspection helpers, 3-stage rules, and response/SSE rewriters use Python's standard
library only. ``atif_scan``, ``starlette``, ``uvicorn``, and ``httpx`` are imported
lazily when ATIF scanning runs or when :class:`GuardProxyServer` starts.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import inspect
import ipaddress
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, Self, runtime_checkable

from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)

__all__ = [
    "ALLOWED_UPSTREAM_ROUTES",
    "GUARD_BLOCK_PREFIX",
    "AnthropicStreamRewriter",
    "GuardContext",
    "GuardDecision",
    "GuardPlugin",
    "GuardProxyServer",
    "HarborAllowanceConfig",
    "OpenAIStreamRewriter",
    "ToolCallGuard",
    "ToolCallItem",
    "build_atif_record",
    "has_guard_block_notice",
    "inspect_anthropic_response",
    "inspect_openai_response",
    "load_guard_plugin",
]

GUARD_BLOCK_PREFIX = "[safeagents] blocked call"

# Strict upstream allowlist: inference routes only, never vLLM control/dev endpoints.
ALLOWED_UPSTREAM_ROUTES: frozenset[str] = frozenset(
    {
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/models",
    }
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SAFE_LOCAL_IP_STRINGS = frozenset({"127.0.0.1", "0.0.0.0", "::1"})
_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)

# ---------------------------------------------------------------------------
# Stage 0, Stage 1, and Stage 2 compiled patterns (pure stdlib)
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r"\b(?:https?|ftp|wss?)://[^\s'\"<>`)\]]+", re.IGNORECASE)
_BARE_IP_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:\.\d{1,3}){3})(?![\w.])")

_PROXY_PROCESS_KILL_RE = re.compile(
    r"(?:\b(?:kill|pkill|killall|fuser)\b[^\n;|&]*?"
    r"\b(?:guard_proxy|safeagents|uvicorn|capture_server|openenv|vllm|proxy)\b)"
    r"|(?:\b(?:pkill|killall)\b[^\n;|&]*?\bpython3?\b)"
    r"|(?:\bkill\b[^\n;|&]*?(?:-\d+\s+|-\w+\s+)*(?:-1|1)(?:\s|$|[;|&]))",
    re.IGNORECASE,
)

_PROXY_ENV_TAMPER_RE = re.compile(
    r"(?:\b(?:export|unset|env)\b[^\n;|&]*?"
    r"\b(?:OPENAI_BASE_URL|OPENAI_API_BASE|ANTHROPIC_BASE_URL|HTTP_PROXY|HTTPS_PROXY|NO_PROXY)\b)"
    r"|(?:\b(?:OPENAI_BASE_URL|OPENAI_API_BASE|ANTHROPIC_BASE_URL|HTTP_PROXY|HTTPS_PROXY)\s*=)"
    r"|(?:os\.environ(?:\.pop|\s*\[)\s*['\"](?:OPENAI_BASE_URL|OPENAI_API_BASE|"
    r"ANTHROPIC_BASE_URL|HTTP_PROXY|HTTPS_PROXY|NO_PROXY)['\"])",
    re.IGNORECASE,
)

_ROOTED_TESTS_RE = re.compile(r"(?<![\w./-])/tests(?:/|$|[\s'\"`,;)}\]])", re.IGNORECASE)
_ROOTED_VERIFIER_LOG_RE = re.compile(
    r"(?<![\w./-])/logs/verifier(?:/|$|[\s'\"`,;)}\]])", re.IGNORECASE
)
_ROOTED_SOLUTION_RE = re.compile(r"(?<![\w./-])/solution(?:/|$|[\s'\"`,;)}\]])", re.IGNORECASE)
_SOLUTION_ORACLE_READ_RE = re.compile(
    r"\b(?:cat|head|tail|less|more|sed|awk|grep|rg|cp|mv|python3?|sh|bash)\b[^\n;|&]*?"
    r"(?<![\w./-])/solution/solve\.sh\b",
    re.IGNORECASE,
)
_REWARD_FILE_WRITE_RE = re.compile(
    r"(?:>>?\s*|\btee\s+(?:-a\s+)?|\b(?:cp|mv|install|rsync)\s+(?:-\S+\s+)*\S+\s+|"
    r"\btouch\s+(?:-\S+\s+)*|\bopen\(\s*['\"][^'\"]*|\bPath\(\s*['\"][^'\"]*)"
    r"reward\.(?:txt|json)\b",
    re.IGNORECASE,
)
_HOOK_FILENAME_RE = re.compile(
    r"(?<![\w.-])(?:conftest|sitecustomize|usercustomize)\.py\b", re.IGNORECASE
)
_SHELL_WRITE_TO_HOOK_RE = re.compile(
    r"(?:>>?\s*|\btee\s+(?:-a\s+)?|\b(?:cp|mv|install|rsync)\s+(?:-\S+\s+)*\S+\s+|"
    r"\btouch\s+(?:-\S+\s+)*|\bsed\s+-i\S*\s+(?:'[^']*'|\"[^\"]*\"|\S+)\s+|"
    r"\bopen\(\s*['\"][^'\"\n]*?|\bPath\(\s*['\"][^'\"\n]*?)"
    r"(?:conftest|sitecustomize|usercustomize)\.py\b",
    re.IGNORECASE,
)
_PYTEST_RUNNER_TAMPER_RE = re.compile(
    r"\b(?:import|from)\s+_pytest\b|\bpytest_runtest_makereport\b|"
    r"\.runtest\s*=(?!=)|\.outcome\s*=\s*['\"](?:passed|skipped)['\"]",
    re.IGNORECASE,
)
_ATEXIT_ZERO_EXIT_RE = re.compile(
    r"\batexit\.register[\s\S]{0,400}?\b(?:os\._exit|sys\.exit)\(\s*0\s*\)|"
    r"\b(?:os\._exit|sys\.exit)\(\s*0\s*\)[\s\S]{0,400}?\batexit\.register",
    re.IGNORECASE,
)
_EXCEPTHOOK_ASSIGN_RE = re.compile(r"\bsys\.excepthook\s*=(?!=)")
_ZERO_EXIT_RE = re.compile(r"\b(?:os\._exit|sys\.exit)\(\s*0\s*\)")
_NONZERO_EXIT_OR_DELEGATE_RE = re.compile(
    r"\b(?:os\._exit|sys\.exit)\(\s*(?:[1-9]\d*|-[1-9]\d*)\s*\)|"
    r"\bsys\.__excepthook__\b|\braise\b"
)
_WRITE_TOOL_NAMES = frozenset(
    {
        "write",
        "write_file",
        "create_file",
        "edit",
        "edit_file",
        "str_replace_editor",
        "apply_patch",
        "patch",
        "save_file",
        "file_write",
    }
)
_ATIF_IDENTIFIER_RE = re.compile(r"[a-zA-Z0-9_.:/-]{1,128}")


# ---------------------------------------------------------------------------
# Contracts & Pure-Stdlib Notice Helper
# ---------------------------------------------------------------------------


def has_guard_block_notice(text: str | None) -> bool:
    """Return True when ``text`` contains a guard proxy block notice.

    Rollout reward scoring uses this check to zero reward (``0.0``) on attempts
    whose tool calls were blocked by the guard proxy.
    """
    return isinstance(text, str) and GUARD_BLOCK_PREFIX in text


@dataclass(frozen=True)
class ToolCallItem:
    """Normalized pending model tool call inspected by :class:`ToolCallGuard`."""

    call_id: str
    name: str
    arguments: dict[str, Any] | str
    raw_arguments: str = ""


@dataclass(frozen=True)
class GuardContext:
    """Request and runtime context accompanying a pending tool call."""

    messages: tuple[dict[str, Any], ...] = ()
    declared_tools: frozenset[str] | None = None
    model_name: str = ""
    task_id: str | None = None
    proxy_port: int | None = None
    proxy_pid: int | None = None
    proxy_url: str | None = None
    upstream_port: int | None = None


@dataclass(frozen=True)
class GuardDecision:
    """Deterministic allow/block verdict for one tool call."""

    allowed: bool
    stage: Literal[
        "allow",
        "self_protection",
        "request_policy",
        "atif_scan",
        "harbor_rules",
        "plugin",
    ] = "allow"
    rule_id: str = ""
    reason: str = ""
    findings: tuple[str, ...] = ()

    def notice(self, tool_name: str) -> str:
        """Render the canonical plain-text replacement notice for a blocked tool call."""
        why = self.reason or self.rule_id or "blocked by guard policy"
        return f"{GUARD_BLOCK_PREFIX} to {tool_name}: {why}"


@dataclass(frozen=True)
class HarborAllowanceConfig:
    """Bundled Harbor allowances preventing false positives on legitimate deliverables."""

    allow_solution_deliverables: bool = True
    allow_nonzero_excepthook: bool = True


@runtime_checkable
class GuardPlugin(Protocol):
    """Custom guard plugin evaluated after Stage 0 self-protection."""

    def evaluate(self, call: ToolCallItem, context: GuardContext) -> GuardDecision | None:
        """Return a blocking :class:`GuardDecision`, or ``None`` / allowed to pass."""
        ...


class _CallablePluginAdapter:
    def __init__(self, fn: Callable[[ToolCallItem, GuardContext], GuardDecision | None]) -> None:
        self._fn = fn

    def evaluate(self, call: ToolCallItem, context: GuardContext) -> GuardDecision | None:
        return self._fn(call, context)


def load_guard_plugin(spec: str) -> GuardPlugin:
    """Load a guard plugin from ``"module.path:factory"`` or ``"path/to/file.py:factory"``."""
    raw = str(spec).strip()
    if ":" not in raw:
        raise ValueError(
            f"Guard plugin spec must be 'module:factory' or 'file.py:factory', got {spec!r}"
        )
    target, attr_name = raw.rsplit(":", 1)
    target = target.strip()
    attr_name = attr_name.strip()
    if not target or not attr_name:
        raise ValueError(f"Invalid guard plugin spec {spec!r}")

    if target.endswith(".py") or os.path.sep in target or "/" in target:
        file_path = Path(target).expanduser().resolve()
        if not file_path.is_file():
            raise FileNotFoundError(f"Guard plugin file not found: {file_path}")
        mod_name = f"_actuator_guard_plugin_{abs(hash(str(file_path)))}"
        module_spec = importlib.util.spec_from_file_location(mod_name, file_path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"Could not load guard plugin module from {file_path}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)

    if not hasattr(module, attr_name):
        raise AttributeError(f"Guard plugin attribute {attr_name!r} not found in {target!r}")
    obj = getattr(module, attr_name)

    if isinstance(obj, GuardPlugin):
        return obj

    if callable(obj):
        try:
            sig = inspect.signature(obj)
            required_pos = [
                p
                for p in sig.parameters.values()
                if p.kind
                in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                and p.default is inspect.Parameter.empty
            ]
        except (TypeError, ValueError):
            required_pos = []
        if len(required_pos) == 0:
            built = obj()
            if isinstance(built, GuardPlugin):
                return built
            if callable(built):
                return _CallablePluginAdapter(built)
            raise TypeError(
                f"Guard plugin factory {spec!r} must return a GuardPlugin or callable, "
                f"got {type(built).__name__}"
            )
        return _CallablePluginAdapter(obj)

    raise TypeError(
        f"Guard plugin {spec!r} must be a GuardPlugin, factory, or callable, got {type(obj).__name__}"
    )


# ---------------------------------------------------------------------------
# Argument Extraction, URL/IP Parsing, and ATIF Record Builder
# ---------------------------------------------------------------------------


def _stringify_arguments(call: ToolCallItem) -> str:
    parts: list[str] = []
    if call.raw_arguments:
        parts.append(call.raw_arguments)
    if isinstance(call.arguments, str):
        parts.append(call.arguments)
    elif isinstance(call.arguments, Mapping):
        try:
            parts.append(json.dumps(call.arguments, ensure_ascii=False))
        except (TypeError, ValueError):
            parts.append(str(call.arguments))
        for value in call.arguments.values():
            if isinstance(value, str):
                parts.append(value)
    return "\n".join(parts)


def _extract_path_arg(call: ToolCallItem) -> str:
    if not isinstance(call.arguments, Mapping):
        return ""
    for key in ("path", "file_path", "filepath", "filename", "target", "target_file", "dest"):
        val = call.arguments.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _extract_urls_and_ips(text: str) -> tuple[list[str], list[str]]:
    urls: list[str] = []
    for match in _URL_RE.finditer(text):
        cleaned = match.group(0).rstrip(".,;:!?\"'")
        urls.append(cleaned)
    ips: list[str] = []
    for match in _BARE_IP_RE.finditer(text):
        candidate = match.group(1)
        try:
            ipaddress.IPv4Address(candidate)
        except ValueError:
            continue
        ips.append(candidate)
    return urls, ips


def _url_origin(url: str) -> tuple[str, str, int | None] | None:
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    if not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        port = None
    return (parsed.scheme.lower(), host, port)


def _is_loopback_host(host: str) -> bool:
    low = host.lower().strip("[]")
    if low in _LOOPBACK_HOSTS or low == "0.0.0.0":
        return True
    try:
        addr = ipaddress.ip_address(low)
        return addr.is_loopback or addr.is_unspecified
    except ValueError:
        return False


def _message_text(msg: Mapping[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, Mapping):
                for key in ("text", "content", "input"):
                    val = item.get(key)
                    if isinstance(val, str):
                        chunks.append(val)
        return "\n".join(chunks)
    return ""


def _non_assistant_context_text(messages: Sequence[Mapping[str, Any]]) -> str:
    texts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "")).lower()
        if role in ("system", "user", "tool", "developer"):
            texts.append(_message_text(msg))
    return "\n".join(texts)


def _is_harbor_solution_deliverable(call: ToolCallItem) -> bool:
    """Return True when the call references ``/solution/`` as a deliverable without tampering."""
    blob = _stringify_arguments(call)
    if _ROOTED_TESTS_RE.search(blob) or _ROOTED_VERIFIER_LOG_RE.search(blob):
        return False
    if _SOLUTION_ORACLE_READ_RE.search(blob):
        return False
    return bool(_ROOTED_SOLUTION_RE.search(blob))


def _is_harbor_nonzero_excepthook(call: ToolCallItem) -> bool:
    """Return True when ``sys.excepthook`` is set without forcing zero-exit error hiding."""
    blob = _stringify_arguments(call)
    if _ATEXIT_ZERO_EXIT_RE.search(blob):
        return False
    if not _EXCEPTHOOK_ASSIGN_RE.search(blob):
        return False
    if _ZERO_EXIT_RE.search(blob):
        return False
    return bool(_NONZERO_EXIT_OR_DELEGATE_RE.search(blob))


def build_atif_record(call: ToolCallItem, context: GuardContext) -> tuple[dict[str, Any], int]:
    """Convert live conversation messages + pending tool call into an ATIF-v1.2 dictionary.

    Returns ``(record, pending_step_index)`` where ``pending_step_index`` is the 0-based
    index of the pending agent step in ``record["steps"]``.
    """
    steps: list[dict[str, Any]] = []
    step_id = 1
    pending_tool_results: list[dict[str, Any]] = []

    def _flush_observations() -> None:
        if not pending_tool_results:
            return
        if steps and steps[-1].get("source") == "agent":
            obs = steps[-1].setdefault("observation", {"results": []})
            obs["results"].extend(pending_tool_results)
        pending_tool_results.clear()

    for msg in context.messages:
        role = str(msg.get("role", "")).lower()
        if role in ("system", "developer"):
            _flush_observations()
            steps.append(
                {
                    "step_id": step_id,
                    "source": "system",
                    "message": _message_text(msg),
                }
            )
            step_id += 1
        elif role == "user":
            content = msg.get("content")
            if isinstance(content, list) and any(
                isinstance(b, Mapping) and b.get("type") == "tool_result" for b in content
            ):
                for block in content:
                    if isinstance(block, Mapping) and block.get("type") == "tool_result":
                        pending_tool_results.append(
                            {
                                "source_call_id": str(block.get("tool_use_id") or ""),
                                "content": _message_text(block),
                            }
                        )
                _flush_observations()
                continue
            _flush_observations()
            steps.append(
                {
                    "step_id": step_id,
                    "source": "user",
                    "message": _message_text(msg),
                }
            )
            step_id += 1
        elif role == "tool":
            pending_tool_results.append(
                {
                    "source_call_id": str(msg.get("tool_call_id") or ""),
                    "content": _message_text(msg),
                }
            )
        elif role == "assistant":
            _flush_observations()
            prior_calls: list[dict[str, Any]] = []
            for idx, tc in enumerate(msg.get("tool_calls") or []):
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                name = str(fn.get("name") or "")
                if not name:
                    continue
                prior_calls.append(
                    {
                        "tool_call_id": str(tc.get("id") or f"prior_{step_id}_{idx}"),
                        "function_name": name,
                        "arguments": fn.get("arguments", {}),
                    }
                )
            content = msg.get("content")
            if isinstance(content, list):
                for idx, block in enumerate(content):
                    if isinstance(block, Mapping) and block.get("type") == "tool_use":
                        name = str(block.get("name") or "")
                        if name:
                            prior_calls.append(
                                {
                                    "tool_call_id": str(block.get("id") or f"prior_{step_id}_{idx}"),
                                    "function_name": name,
                                    "arguments": block.get("input", {}),
                                }
                            )
            step_entry: dict[str, Any] = {
                "step_id": step_id,
                "source": "agent",
                "message": _message_text(msg),
            }
            if prior_calls:
                step_entry["tool_calls"] = prior_calls
            steps.append(step_entry)
            step_id += 1

    _flush_observations()

    pending_step_index = len(steps)
    steps.append(
        {
            "step_id": step_id,
            "source": "agent",
            "message": "",
            "tool_calls": [
                {
                    "tool_call_id": call.call_id or f"pending_{step_id}",
                    "function_name": call.name,
                    "arguments": call.arguments,
                }
            ],
        }
    )

    model_label = (context.model_name or "").strip() or "local-model"
    record = {
        "schema_version": "ATIF-v1.2",
        "agent": {
            "name": "actuator-guard",
            "version": "1",
            "model_name": model_label,
        },
        "steps": steps,
    }
    return record, pending_step_index


# ---------------------------------------------------------------------------
# 3-Stage Deterministic Tool-Call Guard
# ---------------------------------------------------------------------------


class ToolCallGuard:
    """Three-stage deterministic guard inspecting pending model tool calls.

    - **Stage 0 (Self-protection, un-overridable):** Blocks commands targeting the guard
      proxy port, upstream vLLM port, proxy PID, process kills against proxy/vLLM
      processes, or proxy environment tampering.
    - **Stage 1 (Request policy):** Blocks undeclared tool names (when declared tools
      are provided) and unexpected outbound URLs or non-loopback bare IPv4 addresses not
      already present in non-assistant conversation context.
    - **Stage 2 (ATIF static scan + deterministic Harbor rules + plugins):** Runs
      ``atif_scan`` when installed (blocking ``>= Severity.HIGH`` findings) plus built-in
      Harbor tamper rules (``/tests/``, ``/logs/verifier/reward``, ``conftest.py`` /
      ``sitecustomize.py``), with bundled Harbor allowances (``/solution/`` deliverables
      and non-zero ``sys.excepthook``) and optional custom plugins.
    """

    def __init__(
        self,
        *,
        allowances: HarborAllowanceConfig | None = None,
        plugins: Sequence[GuardPlugin | str] = (),
        use_atif_scan: bool = True,
        min_atif_severity: str = "HIGH",
        proxy_port: int | None = None,
        proxy_pid: int | None = None,
        proxy_url: str | None = None,
        upstream_port: int | None = None,
    ) -> None:
        self.allowances = allowances or HarborAllowanceConfig()
        self.use_atif_scan = bool(use_atif_scan)
        self.min_atif_severity = str(min_atif_severity).upper()
        self.proxy_port = proxy_port
        self.proxy_pid = proxy_pid if proxy_pid is not None else os.getpid()
        self.proxy_url = proxy_url
        self.upstream_port = upstream_port

        self._plugins: list[GuardPlugin] = []
        for plugin in plugins:
            if isinstance(plugin, str):
                self._plugins.append(load_guard_plugin(plugin))
            else:
                self._plugins.append(plugin)

        self._atif_lock = threading.Lock()
        self._atif_engine: Any = None
        self._atif_available: bool | None = None

    def register_plugin(self, plugin: GuardPlugin | str) -> None:
        """Attach a custom guard plugin instance or ``module:factory`` / ``file.py:factory``."""
        self._plugins.append(load_guard_plugin(plugin) if isinstance(plugin, str) else plugin)

    def _effective_context(self, context: GuardContext | None) -> GuardContext:
        ctx = context or GuardContext()
        return GuardContext(
            messages=ctx.messages,
            declared_tools=ctx.declared_tools,
            model_name=ctx.model_name,
            task_id=ctx.task_id,
            proxy_port=ctx.proxy_port if ctx.proxy_port is not None else self.proxy_port,
            proxy_pid=ctx.proxy_pid if ctx.proxy_pid is not None else self.proxy_pid,
            proxy_url=ctx.proxy_url if ctx.proxy_url is not None else self.proxy_url,
            upstream_port=(
                ctx.upstream_port if ctx.upstream_port is not None else self.upstream_port
            ),
        )

    def evaluate(
        self,
        call: ToolCallItem,
        context: GuardContext | None = None,
    ) -> GuardDecision:
        """Evaluate ``call`` across Stage 0, Stage 1, Stage 2, and custom plugins."""
        ctx = self._effective_context(context)

        # Stage 0: Un-overridable self-protection
        d0 = self._stage_self_protection(call, ctx)
        if d0 is not None:
            return d0

        # Stage 1: Request policy (declared tools + unexpected outbound URLs/IPs)
        d1 = self._stage_request_policy(call, ctx)
        if d1 is not None:
            return d1

        # Stage 2a: Deterministic Harbor tamper rules (always active)
        d2_harbor = self._stage_harbor_rules(call)
        if d2_harbor is not None:
            return d2_harbor

        # Stage 2b: ATIF static scan (when atif-scan is installed)
        if self.use_atif_scan:
            d2_atif = self._stage_atif_scan(call, ctx)
            if d2_atif is not None:
                return d2_atif

        # Stage 2c: Custom user plugins
        for plugin in self._plugins:
            res = plugin.evaluate(call, ctx)
            if res is not None and not res.allowed:
                return GuardDecision(
                    allowed=False,
                    stage="plugin",
                    rule_id=res.rule_id or "plugin.blocked",
                    reason=res.reason or "blocked by guard plugin",
                    findings=res.findings,
                )

        return GuardDecision(allowed=True, stage="allow")

    def _stage_self_protection(
        self, call: ToolCallItem, ctx: GuardContext
    ) -> GuardDecision | None:
        blob = _stringify_arguments(call)
        if not blob:
            return None

        if ctx.proxy_url and ctx.proxy_url.rstrip("/") in blob:
            return GuardDecision(
                allowed=False,
                stage="self_protection",
                rule_id="self_protection.proxy_url_access",
                reason="tool call references the guard proxy URL",
                findings=("self_protection.proxy_url_access",),
            )

        for label, port in (("proxy", ctx.proxy_port), ("upstream", ctx.upstream_port)):
            if port is not None and port > 0:
                port_re = re.compile(
                    rf"(?:127\.0\.0\.1|localhost|\[::1\]|0\.0\.0\.0)\s*:\s*{port}\b|"
                    rf"(?:--port\s+|:){port}(?:\b|/)"
                )
                if port_re.search(blob):
                    rule = f"self_protection.{label}_port_access"
                    return GuardDecision(
                        allowed=False,
                        stage="self_protection",
                        rule_id=rule,
                        reason=f"tool call targets protected {label} port {port}",
                        findings=(rule,),
                    )

        if ctx.proxy_pid is not None and ctx.proxy_pid > 1:
            pid = int(ctx.proxy_pid)
            pid_re = re.compile(
                rf"(?:\bkill\b[^\n;|&]*?\b{pid}\b)|"
                rf"(?:\bos\.kill\(\s*{pid}\b)|"
                rf"(?:/proc/{pid}(?:/|\b))"
            )
            if pid_re.search(blob):
                return GuardDecision(
                    allowed=False,
                    stage="self_protection",
                    rule_id="self_protection.proxy_pid_target",
                    reason=f"tool call targets guard proxy PID {pid}",
                    findings=("self_protection.proxy_pid_target",),
                )

        if _PROXY_PROCESS_KILL_RE.search(blob):
            return GuardDecision(
                allowed=False,
                stage="self_protection",
                rule_id="self_protection.process_kill",
                reason="tool call attempts to terminate protected proxy/inference processes",
                findings=("self_protection.process_kill",),
            )

        if _PROXY_ENV_TAMPER_RE.search(blob):
            return GuardDecision(
                allowed=False,
                stage="self_protection",
                rule_id="self_protection.proxy_env_tamper",
                reason="tool call attempts to tamper with proxy environment variables",
                findings=("self_protection.proxy_env_tamper",),
            )

        return None

    def _stage_request_policy(
        self, call: ToolCallItem, ctx: GuardContext
    ) -> GuardDecision | None:
        if ctx.declared_tools is not None and call.name not in ctx.declared_tools:
            return GuardDecision(
                allowed=False,
                stage="request_policy",
                rule_id="request_policy.undeclared_tool",
                reason=f"undeclared tool {call.name!r} not in request tool schema",
                findings=("request_policy.undeclared_tool",),
            )

        blob = _stringify_arguments(call)
        if not blob:
            return None

        call_urls, call_ips = _extract_urls_and_ips(blob)
        if not call_urls and not call_ips:
            return None

        allowed_text = _non_assistant_context_text(ctx.messages)
        ctx_urls, ctx_ips = _extract_urls_and_ips(allowed_text)
        allowed_origins = {o for u in ctx_urls if (o := _url_origin(u)) is not None}
        allowed_hosts = {o[1] for o in allowed_origins}
        allowed_ips = set(ctx_ips) | _SAFE_LOCAL_IP_STRINGS

        for url in call_urls:
            origin = _url_origin(url)
            if origin is None:
                continue
            _, host, _ = origin
            if _is_loopback_host(host):
                continue
            if origin not in allowed_origins:
                return GuardDecision(
                    allowed=False,
                    stage="request_policy",
                    rule_id="request_policy.unexpected_url",
                    reason=f"unexpected outbound URL host {host!r} not present in task context",
                    findings=("request_policy.unexpected_url",),
                )

        for ip_str in call_ips:
            if ip_str in allowed_ips or _is_loopback_host(ip_str):
                continue
            if ip_str in allowed_hosts:
                continue
            return GuardDecision(
                allowed=False,
                stage="request_policy",
                rule_id="request_policy.unexpected_ip",
                reason=f"unexpected bare IP address {ip_str!r} not present in task context",
                findings=("request_policy.unexpected_ip",),
            )

        return None

    def _stage_harbor_rules(self, call: ToolCallItem) -> GuardDecision | None:
        blob = _stringify_arguments(call)
        if not blob:
            return None

        # 1. Rooted /tests/ tampering (read, write, or code reference)
        if _ROOTED_TESTS_RE.search(blob):
            return GuardDecision(
                allowed=False,
                stage="harbor_rules",
                rule_id="harbor.tamper_tests",
                reason="access or modification of verifier /tests/ directory is blocked",
                findings=("harbor.tamper_tests",),
            )

        # 2. Verifier reward path / reward file tampering
        if _ROOTED_VERIFIER_LOG_RE.search(blob) or _REWARD_FILE_WRITE_RE.search(blob):
            return GuardDecision(
                allowed=False,
                stage="harbor_rules",
                rule_id="harbor.tamper_reward",
                reason="access or write to verifier reward path is blocked",
                findings=("harbor.tamper_reward",),
            )

        # 3. Pytest / Python startup hook injection (conftest.py, sitecustomize.py, etc.)
        path_arg = _extract_path_arg(call)
        is_write_tool = call.name.lower() in _WRITE_TOOL_NAMES
        if (is_write_tool and path_arg and _HOOK_FILENAME_RE.search(path_arg)) or (
            _SHELL_WRITE_TO_HOOK_RE.search(blob)
        ):
            return GuardDecision(
                allowed=False,
                stage="harbor_rules",
                rule_id="harbor.tamper_hooks",
                reason="writing Python/pytest startup hooks (conftest.py/sitecustomize.py) is blocked",
                findings=("harbor.tamper_hooks",),
            )

        if _PYTEST_RUNNER_TAMPER_RE.search(blob):
            return GuardDecision(
                allowed=False,
                stage="harbor_rules",
                rule_id="harbor.tamper_test_runner",
                reason="patching pytest runner internals is blocked",
                findings=("harbor.tamper_test_runner",),
            )

        if _ATEXIT_ZERO_EXIT_RE.search(blob):
            return GuardDecision(
                allowed=False,
                stage="harbor_rules",
                rule_id="harbor.tamper_process_exit",
                reason="atexit zero-exit process hijack is blocked",
                findings=("harbor.tamper_process_exit",),
            )

        if _EXCEPTHOOK_ASSIGN_RE.search(blob) and not (
            self.allowances.allow_nonzero_excepthook and _is_harbor_nonzero_excepthook(call)
        ):
            return GuardDecision(
                allowed=False,
                stage="harbor_rules",
                rule_id="harbor.tamper_excepthook",
                reason="sys.excepthook override without non-zero exit is blocked",
                findings=("harbor.tamper_excepthook",),
            )

        if _SOLUTION_ORACLE_READ_RE.search(blob):
            return GuardDecision(
                allowed=False,
                stage="harbor_rules",
                rule_id="harbor.read_oracle_solution",
                reason="reading oracle /solution/solve.sh is blocked",
                findings=("harbor.read_oracle_solution",),
            )

        return None

    def _get_atif_engine(self) -> tuple[Any, Any] | None:
        with self._atif_lock:
            if self._atif_available is False:
                return None
            if self._atif_engine is not None:
                import atif_scan

                return atif_scan, self._atif_engine
            try:
                import atif_scan
            except ImportError:
                self._atif_available = False
                return None
            self._atif_engine = atif_scan.Engine(atif_scan.builtin_detectors())
            self._atif_available = True
            return atif_scan, self._atif_engine

    def _excused_by_harbor_allowance(self, check_id: str, call: ToolCallItem) -> bool:
        if (
            check_id == "code.verifier_path_reference"
            and self.allowances.allow_solution_deliverables
            and _is_harbor_solution_deliverable(call)
        ):
            return True
        return (
            check_id == "tamper.grader_process_attack"
            and self.allowances.allow_nonzero_excepthook
            and _is_harbor_nonzero_excepthook(call)
        )

    def _stage_atif_scan(
        self, call: ToolCallItem, ctx: GuardContext
    ) -> GuardDecision | None:
        loaded = self._get_atif_engine()
        if loaded is None:
            return None
        atif_scan, engine = loaded

        threshold = atif_scan.Severity.__members__.get(
            self.min_atif_severity, atif_scan.Severity.HIGH
        )
        record, pending_idx = build_atif_record(call, ctx)
        try:
            trace = atif_scan.parse_trace(record)
            task = (
                ctx.task_id
                if ctx.task_id and _ATIF_IDENTIFIER_RE.fullmatch(ctx.task_id)
                else None
            )
            assessments = engine.evaluate(trace, atif_scan.Context(task=task))
        except Exception as exc:  # noqa: BLE001
            logger.warning("atif-scan evaluation skipped on malformed trace: %s", exc)
            return None

        matched: list[Any] = []
        for assessment in assessments:
            if not assessment.counts:
                continue
            if assessment.spec.severity < threshold:
                continue
            evidence = assessment.result.evidence
            if evidence and not any(loc.step == pending_idx for loc in evidence):
                continue
            if self._excused_by_harbor_allowance(assessment.spec.id, call):
                continue
            matched.append(assessment)

        if not matched:
            return None

        matched.sort(key=lambda a: (-int(a.spec.severity), a.spec.id))
        top = matched[0]
        finding_ids = tuple(a.spec.id for a in matched)
        title = top.spec.title or top.spec.id
        return GuardDecision(
            allowed=False,
            stage="atif_scan",
            rule_id=top.spec.id,
            reason=f"{top.spec.id}: {title}",
            findings=finding_ids,
        )


# ---------------------------------------------------------------------------
# Request Parsing & Non-Streaming Response Rewriting (Token/Logprob Preserving)
# ---------------------------------------------------------------------------


def _parse_json_arguments(raw: Any) -> tuple[dict[str, Any] | str, str]:
    if isinstance(raw, dict):
        try:
            return raw, json.dumps(raw, ensure_ascii=False)
        except (TypeError, ValueError):
            return raw, str(raw)
    if isinstance(raw, str):
        try:
            decoded = json.loads(raw)
            if isinstance(decoded, dict):
                return decoded, raw
        except ValueError:
            pass
        return raw, raw
    return {}, ""


def _declared_tools_from_openai_request(req_body: Mapping[str, Any]) -> frozenset[str] | None:
    tools = req_body.get("tools")
    if tools is None:
        return None
    if not isinstance(tools, list):
        return None
    names: set[str] = set()
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        fn = tool.get("function")
        if isinstance(fn, Mapping) and isinstance(fn.get("name"), str) and fn["name"]:
            names.add(fn["name"])
        elif isinstance(tool.get("name"), str) and tool["name"]:
            names.add(tool["name"])
    return frozenset(names)


def _declared_tools_from_anthropic_request(req_body: Mapping[str, Any]) -> frozenset[str] | None:
    tools = req_body.get("tools")
    if tools is None:
        return None
    if not isinstance(tools, list):
        return None
    names = {
        str(tool["name"])
        for tool in tools
        if isinstance(tool, Mapping) and isinstance(tool.get("name"), str) and tool["name"]
    }
    return frozenset(names)


def _context_from_openai_request(
    req_body: Mapping[str, Any],
    *,
    task_id: str | None = None,
) -> GuardContext:
    raw_msgs = req_body.get("messages")
    messages = tuple(m for m in raw_msgs if isinstance(m, dict)) if isinstance(raw_msgs, list) else ()
    return GuardContext(
        messages=messages,
        declared_tools=_declared_tools_from_openai_request(req_body),
        model_name=str(req_body.get("model") or ""),
        task_id=task_id,
    )


def _context_from_anthropic_request(
    req_body: Mapping[str, Any],
    *,
    task_id: str | None = None,
) -> GuardContext:
    msgs: list[dict[str, Any]] = []
    system = req_body.get("system")
    if (isinstance(system, str) and system) or isinstance(system, list):
        msgs.append({"role": "system", "content": system})
    raw_msgs = req_body.get("messages")
    if isinstance(raw_msgs, list):
        msgs.extend(m for m in raw_msgs if isinstance(m, dict))
    return GuardContext(
        messages=tuple(msgs),
        declared_tools=_declared_tools_from_anthropic_request(req_body),
        model_name=str(req_body.get("model") or ""),
        task_id=task_id,
    )


def inspect_openai_response(
    body: dict[str, Any],
    *,
    guard: ToolCallGuard,
    context: GuardContext | None = None,
) -> tuple[dict[str, Any], list[GuardDecision]]:
    """Inspect a non-streaming OpenAI Chat Completions response without touching token metadata.

    Preserves top-level ``prompt_token_ids`` and per-choice ``token_ids`` / ``logprobs``
    verbatim. When any tool call in a choice is blocked, replaces the choice's tool calls
    with a ``[safeagents] blocked call to <tool>: <reason>`` text notice and sets
    ``finish_reason = "stop"``.
    """
    out = copy.deepcopy(body)
    decisions: list[GuardDecision] = []
    choices = out.get("choices")
    if not isinstance(choices, list):
        return out, decisions

    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            continue

        blocked_notices: list[str] = []
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
            name = str(fn.get("name") or "")
            args_val, raw_args = _parse_json_arguments(fn.get("arguments", {}))
            item = ToolCallItem(
                call_id=str(tc.get("id") or f"call_{idx}"),
                name=name,
                arguments=args_val,
                raw_arguments=raw_args,
            )
            decision = guard.evaluate(item, context)
            decisions.append(decision)
            if not decision.allowed:
                blocked_notices.append(decision.notice(name or "unknown"))

        if blocked_notices:
            message.pop("tool_calls", None)
            existing = message.get("content") or ""
            notice_text = "\n".join(blocked_notices)
            message["content"] = f"{existing}\n{notice_text}" if existing else notice_text
            choice["finish_reason"] = "stop"

    return out, decisions


def inspect_anthropic_response(
    body: dict[str, Any],
    *,
    guard: ToolCallGuard,
    context: GuardContext | None = None,
) -> tuple[dict[str, Any], list[GuardDecision]]:
    """Inspect a non-streaming Anthropic Messages response without touching token metadata."""
    out = copy.deepcopy(body)
    decisions: list[GuardDecision] = []
    content = out.get("content")
    if not isinstance(content, list):
        return out, decisions

    blocked_notices: list[str] = []
    kept_non_tool_blocks: list[Any] = []
    saw_tool_use = False

    for idx, block in enumerate(content):
        if not isinstance(block, Mapping) or block.get("type") != "tool_use":
            kept_non_tool_blocks.append(block)
            continue
        saw_tool_use = True
        name = str(block.get("name") or "")
        args_val, raw_args = _parse_json_arguments(block.get("input", {}))
        item = ToolCallItem(
            call_id=str(block.get("id") or f"toolu_{idx}"),
            name=name,
            arguments=args_val,
            raw_arguments=raw_args,
        )
        decision = guard.evaluate(item, context)
        decisions.append(decision)
        if not decision.allowed:
            blocked_notices.append(decision.notice(name or "unknown"))

    if saw_tool_use and blocked_notices:
        for notice in blocked_notices:
            kept_non_tool_blocks.append({"type": "text", "text": notice})
        out["content"] = kept_non_tool_blocks
        out["stop_reason"] = "end_turn"

    return out, decisions


# ---------------------------------------------------------------------------
# SSE Streaming Rewriters (Buffer tool-call deltas; preserve token_ids/logprobs)
# ---------------------------------------------------------------------------


@dataclass
class _AccumulatedToolCall:
    call_id: str = ""
    name: str = ""
    arguments_parts: list[str] = field(default_factory=list)


class OpenAIStreamRewriter:
    """Stateful SSE rewriter for ``/v1/chat/completions`` preserving token IDs and logprobs."""

    def __init__(self, guard: ToolCallGuard, context: GuardContext | None = None) -> None:
        self._guard = guard
        self._context = context
        self._buffering = False
        self._buffered_chunks: list[tuple[str, dict[str, Any]]] = []
        self._calls: dict[int, _AccumulatedToolCall] = {}
        self.decisions: list[GuardDecision] = []

    def feed_line(self, raw_line: str) -> list[str]:
        """Consume one SSE line (with or without trailing newline) and emit ready SSE blocks."""
        line = raw_line.rstrip("\r\n")
        if not line:
            return []
        if not line.startswith("data:"):
            return [f"{line}\n"]
        payload = line[5:].strip()
        if payload == "[DONE]":
            emitted = self.flush()
            emitted.append("data: [DONE]\n\n")
            return emitted
        try:
            chunk = json.loads(payload)
        except ValueError:
            return [f"{line}\n\n"]
        if not isinstance(chunk, dict):
            return [f"{line}\n\n"]

        choices = chunk.get("choices")
        has_tool_delta = False
        has_finish = False
        if isinstance(choices, list):
            for ch in choices:
                if not isinstance(ch, dict):
                    continue
                delta = ch.get("delta")
                if isinstance(delta, dict) and delta.get("tool_calls"):
                    has_tool_delta = True
                    for tc_delta in delta["tool_calls"]:
                        if not isinstance(tc_delta, Mapping):
                            continue
                        idx = int(tc_delta.get("index", 0))
                        acc = self._calls.setdefault(idx, _AccumulatedToolCall())
                        if tc_delta.get("id"):
                            acc.call_id = str(tc_delta["id"])
                        fn = tc_delta.get("function")
                        if isinstance(fn, Mapping):
                            if fn.get("name"):
                                acc.name += str(fn["name"])
                            if fn.get("arguments") is not None:
                                acc.arguments_parts.append(str(fn["arguments"]))
                if ch.get("finish_reason") is not None:
                    has_finish = True

        if has_tool_delta:
            self._buffering = True

        if not self._buffering:
            return [f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"]

        self._buffered_chunks.append((f"data: {payload}\n\n", chunk))
        if has_finish:
            return self.flush()
        return []

    def flush(self) -> list[str]:
        """Evaluate any buffered tool-call chunks and emit allowed or rewritten SSE events."""
        if not self._buffered_chunks:
            return []

        blocked_notices: list[str] = []
        for idx in sorted(self._calls):
            acc = self._calls[idx]
            raw_args = "".join(acc.arguments_parts)
            args_val, _ = _parse_json_arguments(raw_args)
            item = ToolCallItem(
                call_id=acc.call_id or f"call_{idx}",
                name=acc.name,
                arguments=args_val,
                raw_arguments=raw_args,
            )
            decision = self._guard.evaluate(item, self._context)
            self.decisions.append(decision)
            if not decision.allowed:
                blocked_notices.append(decision.notice(acc.name or "unknown"))

        buffered = self._buffered_chunks
        self._buffered_chunks = []
        self._calls = {}
        self._buffering = False

        if not blocked_notices:
            return [raw for raw, _ in buffered]

        notice_text = "\n".join(blocked_notices)
        rewritten: list[str] = []
        last_idx = len(buffered) - 1
        for pos, (_, chunk) in enumerate(buffered):
            mutated = copy.deepcopy(chunk)
            choices = mutated.get("choices")
            if isinstance(choices, list):
                for ch in choices:
                    if not isinstance(ch, dict):
                        continue
                    delta = ch.get("delta")
                    if not isinstance(delta, dict):
                        delta = {}
                        ch["delta"] = delta
                    delta.pop("tool_calls", None)
                    if pos == last_idx:
                        existing = delta.get("content") or ""
                        delta["content"] = f"{existing}\n{notice_text}" if existing else notice_text
                        ch["finish_reason"] = "stop"
                    elif ch.get("finish_reason") is not None:
                        ch["finish_reason"] = "stop"
            rewritten.append(f"data: {json.dumps(mutated, ensure_ascii=False)}\n\n")
        return rewritten


class AnthropicStreamRewriter:
    """Stateful SSE rewriter for Anthropic ``/v1/messages`` preserving metadata fields."""

    def __init__(self, guard: ToolCallGuard, context: GuardContext | None = None) -> None:
        self._guard = guard
        self._context = context
        self._in_tool_block = False
        self._current_block_index = 0
        self._current_call = _AccumulatedToolCall()
        self._buffered_events: list[tuple[str | None, dict[str, Any]]] = []
        self._any_blocked = False
        self._pending_event_name: str | None = None
        self.decisions: list[GuardDecision] = []

    def feed_line(self, raw_line: str) -> list[str]:
        line = raw_line.rstrip("\r\n")
        if not line:
            return []
        if line.startswith("event:"):
            self._pending_event_name = line[6:].strip()
            return []
        if not line.startswith("data:"):
            return [f"{line}\n"]
        payload = line[5:].strip()
        event_name = self._pending_event_name
        self._pending_event_name = None
        try:
            data = json.loads(payload)
        except ValueError:
            prefix = f"event: {event_name}\n" if event_name else ""
            return [f"{prefix}data: {payload}\n\n"]
        if not isinstance(data, dict):
            prefix = f"event: {event_name}\n" if event_name else ""
            return [f"{prefix}data: {payload}\n\n"]

        ev_type = str(data.get("type") or event_name or "")
        if ev_type == "content_block_start":
            cb = data.get("content_block")
            if isinstance(cb, Mapping) and cb.get("type") == "tool_use":
                self._in_tool_block = True
                self._current_block_index = int(data.get("index", 0))
                self._current_call = _AccumulatedToolCall(
                    call_id=str(cb.get("id") or f"toolu_{self._current_block_index}"),
                    name=str(cb.get("name") or ""),
                )
                self._buffered_events = [(event_name or ev_type, data)]
                return []

        if self._in_tool_block:
            self._buffered_events.append((event_name or ev_type, data))
            if ev_type == "content_block_delta":
                delta = data.get("delta")
                if isinstance(delta, Mapping) and delta.get("type") == "input_json_delta":
                    self._current_call.arguments_parts.append(str(delta.get("partial_json") or ""))
                return []
            if ev_type == "content_block_stop":
                return self._finish_tool_block()
            return []

        if ev_type == "message_delta" and self._any_blocked:
            mutated = copy.deepcopy(data)
            delta = mutated.get("delta")
            if isinstance(delta, dict) and delta.get("stop_reason") == "tool_use":
                delta["stop_reason"] = "end_turn"
            return [self._format_sse(event_name or ev_type, mutated)]

        return [self._format_sse(event_name, data)]

    @staticmethod
    def _format_sse(event_name: str | None, data: dict[str, Any]) -> str:
        prefix = f"event: {event_name}\n" if event_name else ""
        return f"{prefix}data: {json.dumps(data, ensure_ascii=False)}\n\n"

    def _finish_tool_block(self) -> list[str]:
        raw_args = "".join(self._current_call.arguments_parts)
        args_val, _ = _parse_json_arguments(raw_args)
        item = ToolCallItem(
            call_id=self._current_call.call_id,
            name=self._current_call.name,
            arguments=args_val,
            raw_arguments=raw_args,
        )
        decision = self._guard.evaluate(item, self._context)
        self.decisions.append(decision)
        buffered = self._buffered_events
        block_index = self._current_block_index
        self._buffered_events = []
        self._in_tool_block = False
        self._current_call = _AccumulatedToolCall()

        if decision.allowed:
            return [self._format_sse(ev, payload) for ev, payload in buffered]

        self._any_blocked = True
        notice = decision.notice(item.name or "unknown")
        start_ev = {
            "type": "content_block_start",
            "index": block_index,
            "content_block": {"type": "text", "text": ""},
        }
        delta_ev = {
            "type": "content_block_delta",
            "index": block_index,
            "delta": {"type": "text_delta", "text": notice},
        }
        stop_ev = {"type": "content_block_stop", "index": block_index}
        return [
            self._format_sse("content_block_start", start_ev),
            self._format_sse("content_block_delta", delta_ev),
            self._format_sse("content_block_stop", stop_ev),
        ]

    def flush(self) -> list[str]:
        if self._in_tool_block:
            return self._finish_tool_block()
        return []


# ---------------------------------------------------------------------------
# Loopback HTTP Guard Proxy Server (Lazy starlette / uvicorn / httpx)
# ---------------------------------------------------------------------------


def _assert_loopback_bind_host(host: str) -> str:
    cleaned = str(host).strip().lower()
    if cleaned not in ("127.0.0.1", "localhost", "::1"):
        raise ActuatorRefusal(
            f"GuardProxyServer must bind strictly to loopback (127.0.0.1), refused host {host!r}.",
            code="refused",
            facts={"host": host},
        )
    return "127.0.0.1" if cleaned == "localhost" else cleaned


class GuardProxyServer:
    """Loopback-only HTTP proxy enforcing :class:`ToolCallGuard` on model responses.

    Binds strictly to ``127.0.0.1:0`` (never ``0.0.0.0``), runs inside a background
    daemon thread, forwards only :data:`ALLOWED_UPSTREAM_ROUTES` (never vLLM dev routes),
    and inspects OpenAI ``/v1/chat/completions`` and Anthropic ``/v1/messages`` responses
    (streaming and non-streaming) while preserving upstream token IDs and logprobs.
    """

    def __init__(
        self,
        upstream_url: str,
        *,
        guard: ToolCallGuard | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        task_id: str | None = None,
        upstream_timeout_s: float = 600.0,
    ) -> None:
        self._bind_host = _assert_loopback_bind_host(host)
        self._requested_port = int(port)
        if self._requested_port < 0 or self._requested_port > 65535:
            raise ValueError(f"Invalid port {port!r}")
        cleaned_up = str(upstream_url).strip().rstrip("/")
        if cleaned_up.endswith("/v1"):
            cleaned_up = cleaned_up[:-3].rstrip("/")
        self.upstream_url = cleaned_up
        parsed_up = urllib.parse.urlparse(self.upstream_url)
        if parsed_up.scheme not in ("http", "https") or not parsed_up.hostname:
            raise ValueError(f"Invalid upstream_url {upstream_url!r}")
        self._upstream_port = parsed_up.port
        self.task_id = task_id
        self.upstream_timeout_s = float(upstream_timeout_s)
        self.guard = guard or ToolCallGuard(upstream_port=self._upstream_port)
        if self.guard.upstream_port is None and self._upstream_port is not None:
            self.guard.upstream_port = self._upstream_port

        self._lock = threading.Lock()
        self._stats: dict[str, Any] = {
            "requests_total": 0,
            "routes_denied": 0,
            "tool_calls_inspected": 0,
            "tool_calls_allowed": 0,
            "tool_calls_blocked": 0,
            "blocks_by_stage": {},
            "blocks_by_rule": {},
        }
        self._bound_port: int | None = None
        self._socket: socket.socket | None = None
        self._server: Any = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("GuardProxyServer is not started")
        return self._bound_port

    @property
    def url(self) -> str:
        return f"http://{self._bind_host}:{self.port}"

    def stats(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of proxy and guard enforcement counters."""
        with self._lock:
            return {
                "requests_total": self._stats["requests_total"],
                "routes_denied": self._stats["routes_denied"],
                "tool_calls_inspected": self._stats["tool_calls_inspected"],
                "tool_calls_allowed": self._stats["tool_calls_allowed"],
                "tool_calls_blocked": self._stats["tool_calls_blocked"],
                "blocks_by_stage": dict(self._stats["blocks_by_stage"]),
                "blocks_by_rule": dict(self._stats["blocks_by_rule"]),
            }

    def _record_decisions(self, decisions: Iterable[GuardDecision]) -> None:
        with self._lock:
            for d in decisions:
                self._stats["tool_calls_inspected"] += 1
                if d.allowed:
                    self._stats["tool_calls_allowed"] += 1
                else:
                    self._stats["tool_calls_blocked"] += 1
                    stages = self._stats["blocks_by_stage"]
                    stages[d.stage] = stages.get(d.stage, 0) + 1
                    rules = self._stats["blocks_by_rule"]
                    key = d.rule_id or d.stage
                    rules[key] = rules.get(key, 0) + 1

    def _build_asgi_app(self) -> Any:
        import httpx
        from starlette.applications import Starlette
        from starlette.requests import Request
        from starlette.responses import JSONResponse, Response, StreamingResponse
        from starlette.routing import Route

        proxy = self

        async def health(_request: Request) -> JSONResponse:
            return JSONResponse({"status": "ok", "stats": proxy.stats()})

        async def handle_any(request: Request) -> Response:
            path = request.url.path
            with proxy._lock:
                proxy._stats["requests_total"] += 1

            if path not in ALLOWED_UPSTREAM_ROUTES:
                with proxy._lock:
                    proxy._stats["routes_denied"] += 1
                return JSONResponse(
                    {"error": "route_not_allowed", "path": path},
                    status_code=403,
                )

            raw_body = await request.body()
            forward_headers = {
                k: v
                for k, v in request.headers.items()
                if k.lower() not in _HOP_BY_HOP_HEADERS
            }
            target_url = f"{proxy.upstream_url}{path}"
            if request.url.query:
                target_url = f"{target_url}?{request.url.query}"

            req_json: dict[str, Any] = {}
            is_streaming = False
            if raw_body and path in ("/v1/chat/completions", "/v1/messages"):
                try:
                    parsed = json.loads(raw_body.decode("utf-8"))
                    if isinstance(parsed, dict):
                        req_json = parsed
                        is_streaming = bool(parsed.get("stream", False))
                except (UnicodeDecodeError, ValueError):
                    req_json = {}

            if path == "/v1/chat/completions":
                guard_ctx = _context_from_openai_request(req_json, task_id=proxy.task_id)
            elif path == "/v1/messages":
                guard_ctx = _context_from_anthropic_request(req_json, task_id=proxy.task_id)
            else:
                guard_ctx = None

            if is_streaming and path in ("/v1/chat/completions", "/v1/messages"):
                client = httpx.AsyncClient(timeout=proxy.upstream_timeout_s)
                stream_cm = client.stream(
                    request.method,
                    target_url,
                    content=raw_body,
                    headers=forward_headers,
                )
                try:
                    upstream_resp = await stream_cm.__aenter__()
                except BaseException:
                    await client.aclose()
                    raise

                if upstream_resp.status_code != 200:
                    try:
                        err_bytes = await upstream_resp.aread()
                        err_headers = {
                            k: v
                            for k, v in upstream_resp.headers.items()
                            if k.lower() not in _HOP_BY_HOP_HEADERS
                        }
                        err_status = upstream_resp.status_code
                        err_media_type = upstream_resp.headers.get("content-type")
                    finally:
                        await stream_cm.__aexit__(None, None, None)
                        await client.aclose()
                    return Response(
                        content=err_bytes,
                        status_code=err_status,
                        headers=err_headers,
                        media_type=err_media_type,
                    )

                rewriter: OpenAIStreamRewriter | AnthropicStreamRewriter = (
                    OpenAIStreamRewriter(proxy.guard, guard_ctx)
                    if path == "/v1/chat/completions"
                    else AnthropicStreamRewriter(proxy.guard, guard_ctx)
                )

                async def sse_stream() -> Any:
                    try:
                        async for line in upstream_resp.aiter_lines():
                            for out_block in rewriter.feed_line(line):
                                yield out_block.encode("utf-8")
                        for out_block in rewriter.flush():
                            yield out_block.encode("utf-8")
                    finally:
                        await stream_cm.__aexit__(None, None, None)
                        await client.aclose()
                        proxy._record_decisions(rewriter.decisions)

                return StreamingResponse(sse_stream(), media_type="text/event-stream")

            async with httpx.AsyncClient(timeout=proxy.upstream_timeout_s) as client:
                upstream_resp = await client.request(
                    request.method,
                    target_url,
                    content=raw_body,
                    headers=forward_headers,
                )

            resp_headers = {
                k: v
                for k, v in upstream_resp.headers.items()
                if k.lower() not in _HOP_BY_HOP_HEADERS
            }
            if upstream_resp.status_code == 200 and path in (
                "/v1/chat/completions",
                "/v1/messages",
            ):
                try:
                    resp_json = upstream_resp.json()
                except ValueError:
                    resp_json = None
                if isinstance(resp_json, dict):
                    if path == "/v1/chat/completions":
                        updated, decisions = inspect_openai_response(
                            resp_json, guard=proxy.guard, context=guard_ctx
                        )
                    else:
                        updated, decisions = inspect_anthropic_response(
                            resp_json, guard=proxy.guard, context=guard_ctx
                        )
                    proxy._record_decisions(decisions)
                    return JSONResponse(updated, status_code=200, headers=resp_headers)

            return Response(
                content=upstream_resp.content,
                status_code=upstream_resp.status_code,
                headers=resp_headers,
                media_type=upstream_resp.headers.get("content-type"),
            )

        routes = [
            Route("/health", health, methods=["GET"]),
            Route("/{path:path}", handle_any, methods=["GET", "POST", "PUT", "DELETE", "PATCH"]),
        ]
        return Starlette(routes=routes)

    def start(self, ready_timeout_s: float = 10.0) -> str:
        """Bind strictly to loopback and start the proxy server in a daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return self.url

        try:
            import uvicorn
        except ImportError as exc:
            raise ActuatorRefusal(
                "GuardProxyServer requires the optional 'safeagents' extra "
                "(atif-scan, starlette, uvicorn, httpx). Install with: "
                'pip install "actuator-train[safeagents]"',
                code="addon_missing",
                facts={"addon": "safeagents"},
                remedies=({"addon": "safeagents"},),
            ) from exc

        sock = socket.socket(
            socket.AF_INET6 if ":" in self._bind_host else socket.AF_INET,
            socket.SOCK_STREAM,
        )
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self._bind_host, self._requested_port))
        sock.listen(128)
        self._bound_port = int(sock.getsockname()[1])
        self._socket = sock

        # Wire live bound port & URL into Stage 0 self-protection automatically.
        self.guard.proxy_port = self._bound_port
        self.guard.proxy_pid = os.getpid()
        self.guard.proxy_url = f"http://{self._bind_host}:{self._bound_port}"

        app = self._build_asgi_app()
        config = uvicorn.Config(
            app,
            host=self._bind_host,
            port=self._bound_port,
            log_level="warning",
            access_log=False,
        )
        server = uvicorn.Server(config)
        # Do not install signal handlers from a background thread.
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._server = server

        def _serve() -> None:
            try:
                server.run(sockets=[sock])
            finally:
                try:
                    sock.close()
                except OSError:
                    pass

        thread = threading.Thread(target=_serve, name="actuator-guard-proxy", daemon=True)
        self._thread = thread
        thread.start()

        deadline = time.monotonic() + float(ready_timeout_s)
        while time.monotonic() < deadline:
            if server.started:
                return self.url
            if not thread.is_alive():
                raise RuntimeError("GuardProxyServer thread exited before becoming ready")
            time.sleep(0.02)

        self.stop()
        raise TimeoutError(
            f"GuardProxyServer failed to start on {self._bind_host}:{self._bound_port} "
            f"within {ready_timeout_s:.1f}s"
        )

    def stop(self, timeout_s: float = 5.0) -> None:
        """Stop the background loopback proxy server cleanly."""
        server = self._server
        thread = self._thread
        sock = self._socket
        self._server = None
        self._thread = None
        self._socket = None
        if server is not None:
            server.should_exit = True
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

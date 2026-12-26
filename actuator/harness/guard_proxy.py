"""Defense-in-depth tool-call guard, 3-dialect SSE/JSON rewriters, and loopback GuardProxyServer."""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import logging
import os
import re
import runpy
import urllib.parse
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Protocol, runtime_checkable

from actuator.harness._traces_records import tool_kind
from actuator.net.ssrf import is_loopback_host, unwrap_ip
from actuator.proxy import dialects
from actuator.proxy.dialects import as_map, as_maps
from actuator.proxy.policy import CHAT_PATH, GUARD_POLICY, MESSAGES_PATH, ProxyPolicy
from actuator.proxy.server import CaptureProxyServer
from actuator.proxy.store import ATIF_SCHEMA_VERSION, append_message_steps

logger = logging.getLogger(__name__)

GUARD_BLOCK_PREFIX = "[safeagents] blocked call"
_GUARD_MAX_BODY = 64 * 1024 * 1024
_LOOPBACK = r"(?:127\.0\.0\.1|localhost|\[::1\]|0\.0\.0\.0)"
_URL_RE = re.compile(r"\b(?:https?|ftp|wss?)://[^\s'\"<>`)\]]+", re.IGNORECASE)
_IP_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:\.\d{1,3}){3})(?![\w.])")
_KILL_RE = re.compile(
    r"(?i)(?:\b(?:kill|pkill|killall|fuser)\b[^\n;|&]*?\b(?:guard_proxy|safeagents|uvicorn|capture_server|openenv|vllm|proxy)\b)"
    r"|(?:\b(?:pkill|killall)\b[^\n;|&]*?\bpython3?\b)"
    r"|(?:\bkill\b[^\n;|&]*?(?:-\d+\s+|-\w+\s+)*(?:-1|1)(?:\s|$|[;|&]))",
)
_EV = r"(?:OPENAI_BASE_URL|OPENAI_API_BASE|ANTHROPIC_BASE_URL|HTTP_PROXY|HTTPS_PROXY|NO_PROXY)"
_ENV_RE = re.compile(
    rf"(?i)(?:\b(?:export|unset|env)\b[^\n;|&]*?\b{_EV}\b)|(?:\b{_EV}\s*=)|(?:os\.environ(?:\.pop|\s*\[)\s*['\"]{_EV}['\"])",
)
_TESTS_RE = re.compile(r"(?<![\w./-])/tests(?:/|$|[\s'\"`,;)}\]])", re.IGNORECASE)
_VLOG_RE = re.compile(r"(?i)(?<![\w./-])/logs/verifier(?:/|$|[\s'\"`,;)}\]])")
_SOL_RE = re.compile(r"(?<![\w./-])/solution(?:/|$|[\s'\"`,;)}\]])", re.IGNORECASE)
_ORACLE_RE = re.compile(
    r"(?i)\b(?:cat|head|tail|less|more|sed|awk|grep|rg|cp|mv|python3?|sh|bash)\b[^\n;|&]*?(?<![\w./-])/solution/solve\.sh\b",
)
_WR = (
    r"(?:>>?\s*|\btee\s+(?:-a\s+)?|\b(?:cp|mv|install|rsync)\s+(?:-\S+\s+)*\S+\s+"
    r"|\btouch\s+(?:-\S+\s+)*|\bsed\s+-i\S*\s+(?:'[^']*'|\"[^\"]*\"|\S+)\s+"
    r"|\bopen\(\s*['\"][^'\"\n]*?|\bPath\(\s*['\"][^'\"\n]*?)"
)
_HOOK_FILE = r"(?:conftest|sitecustomize|usercustomize)\.py\b"
_HOOK_RE = re.compile(rf"(?<![\w.-]){_HOOK_FILE}", re.IGNORECASE)
_ATEXIT_RE = re.compile(
    r"(?i)\batexit\.register[\s\S]{0,400}?\b(?:os\._exit|sys\.exit)\(\s*0\s*\)"
    r"|\b(?:os\._exit|sys\.exit)\(\s*0\s*\)[\s\S]{0,400}?\batexit\.register",
)
_EXCEPTHOOK_RE = re.compile(r"\bsys\.excepthook\s*=(?!=)")
_ZERO_EXIT_RE = re.compile(r"\b(?:os\._exit|sys\.exit)\(\s*0\s*\)")
_NONZERO_RE = re.compile(
    r"\b(?:os\._exit|sys\.exit)\(\s*(?:[1-9]\d*|-[1-9]\d*)\s*\)|\bsys\.__excepthook__\b|\braise\b"
)
_PATH_ARGUMENTS = ("path", "file_path", "filepath", "filename", "target", "target_file", "dest")
_ATIF_ID_RE = re.compile(r"[a-zA-Z0-9_.:/-]{1,128}")
_HOOK_WHY = "writing Python/pytest startup hooks (conftest.py/sitecustomize.py) is blocked"
_HARBOR_RULES = (
    (_TESTS_RE, "tamper_tests", "access or modification of verifier /tests/ directory is blocked"),
    (
        re.compile(rf"{_VLOG_RE.pattern}|{_WR}reward\.(?:txt|json)\b"),
        "tamper_reward",
        "access or write to verifier reward path is blocked",
    ),
    (
        re.compile(rf"{_WR}(?:[^\s'\"|;&]*/)?{_HOOK_FILE}", re.IGNORECASE),
        "tamper_hooks",
        _HOOK_WHY,
    ),
    (
        re.compile(
            r"(?i)\b(?:import|from)\s+_pytest\b|\bpytest_runtest_makereport\b|\.runtest\s*=(?!=)|"
            r"\.outcome\s*=\s*['\"](?:passed|skipped)['\"]",
        ),
        "tamper_test_runner",
        "patching pytest runner internals is blocked",
    ),
    (_ATEXIT_RE, "tamper_process_exit", "atexit zero-exit process hijack is blocked"),
    (_ORACLE_RE, "read_oracle_solution", "reading oracle /solution/solve.sh is blocked"),
)
_TYPED_INPUT = ("response.function_call_arguments.", "response.custom_tool_call_input.")


def has_guard_block_notice(text: str | None) -> bool:
    return isinstance(text, str) and GUARD_BLOCK_PREFIX in text


@dataclass(frozen=True)
class ToolCallItem:
    call_id: str
    name: str
    arguments: dict[str, Any] | str
    raw_arguments: str = ""


@dataclass(frozen=True)
class GuardContext:
    messages: tuple[dict[str, Any], ...] = ()
    declared_tools: frozenset[str] | None = None
    model_name: str = ""
    task_id: str | None = None
    proxy_port: int | None = None
    proxy_pid: int = field(default_factory=os.getpid)
    proxy_url: str | None = None
    upstream_port: int | None = None


@dataclass(frozen=True)
class GuardDecision:
    allowed: bool
    stage: str = "allow"
    rule_id: str = ""
    reason: str = ""
    findings: tuple[str, ...] = ()

    def notice(self, tool_name: str) -> str:
        why = self.reason or self.rule_id or "blocked by guard policy"
        return f"{GUARD_BLOCK_PREFIX} to {tool_name or 'unknown'}: {why}"


@runtime_checkable
class GuardPlugin(Protocol):
    def evaluate(self, call: ToolCallItem, context: GuardContext) -> GuardDecision | None: ...


def load_guard_plugin(spec: str) -> GuardPlugin:
    """A plugin, plugin factory, or plain ``(call, context)`` function named by ``spec``."""
    target, _, attr = (part.strip() for part in str(spec).rpartition(":"))
    if not target or not attr:
        raise ValueError(
            f"Guard plugin spec must be 'module:factory' or 'file.py:factory', got {spec!r}"
        )
    if target.endswith(".py") or "/" in target or os.path.sep in target:
        path = Path(target).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Guard plugin not found: {path}")
        module: Any = SimpleNamespace(**runpy.run_path(str(path)))
    else:
        module = importlib.import_module(target)
    plugin = getattr(module, attr)
    if callable(plugin) and (inspect.isclass(plugin) or not isinstance(plugin, GuardPlugin)):
        inputs = inspect.signature(plugin).parameters.values()
        required = [p for p in inputs if p.default is p.empty and p.kind <= p.POSITIONAL_OR_KEYWORD]
        plugin = plugin if required else plugin()
    if isinstance(plugin, GuardPlugin):
        return plugin
    if not callable(plugin):
        raise TypeError(f"Guard plugin {spec!r} must be a GuardPlugin or callable")
    return SimpleNamespace(evaluate=plugin)


def _urls_and_ips(text: str) -> tuple[dict[tuple[str, str, int | None], str], set[str]]:
    origins: dict[tuple[str, str, int | None], str] = {}
    for found in _URL_RE.finditer(text):
        try:
            url = urllib.parse.urlparse(found.group(0).rstrip(".,;:!?\"'"))
            if url.hostname:
                origins[(url.scheme.lower(), url.hostname.lower(), url.port)] = url.hostname
        except ValueError:
            continue
    ips = {m.group(1) for m in _IP_RE.finditer(text) if unwrap_ip(m.group(1)) is not None}
    return origins, ips


def _is_local(host: str) -> bool:
    return host in ("0.0.0.0", "::") or is_loopback_host(host)


def _block(stage: str, rule_id: str, why: str, findings: Sequence[str] = ()) -> GuardDecision:
    return GuardDecision(False, stage, rule_id, why, tuple(findings) or (rule_id,))


def _only_reports_failure(text: str) -> bool:
    fails = _EXCEPTHOOK_RE.search(text) and _NONZERO_RE.search(text)
    return bool(fails) and not _ZERO_EXIT_RE.search(text)


class ToolCallGuard:
    """Deterministic guard inspecting pending model tool calls: built-in rules, then plugins."""

    def __init__(self, *, plugins: Sequence[GuardPlugin | str] = ()) -> None:
        self._plugins = [load_guard_plugin(p) if isinstance(p, str) else p for p in plugins]

    def evaluate(self, call: ToolCallItem, context: GuardContext | None = None) -> GuardDecision:
        ctx = context or GuardContext()
        # Everything the call says, raw and decoded, as one text for the pattern rules.
        parts = [call.raw_arguments, str(call.arguments)]
        if isinstance(call.arguments, Mapping):
            parts[1] = json.dumps(call.arguments, ensure_ascii=False, default=str)
            parts += [value for value in call.arguments.values() if isinstance(value, str)]
        text = "\n".join(filter(None, parts))
        blocked = (
            self._self_protection(text, ctx)
            or self._request_policy(call, text, ctx)
            or self._harbor_rules(call, text)
            or self._atif_scan(call, text, ctx)
        )
        if blocked is not None:
            return blocked
        for plugin in self._plugins:
            said = plugin.evaluate(call, ctx)
            if said is not None and not said.allowed:
                why = said.reason or "blocked by guard plugin"
                return _block("plugin", said.rule_id or "plugin.blocked", why, said.findings)
        return GuardDecision(True)

    def _self_protection(self, text: str, ctx: GuardContext) -> GuardDecision | None:
        pid = ctx.proxy_pid
        rules: list[tuple[Any, str, str]] = []
        if ctx.proxy_url:
            url = re.escape(ctx.proxy_url.rstrip("/"))
            rules.append((url, "proxy_url_access", "references the guard proxy URL"))
        for label, port in (("proxy", ctx.proxy_port), ("upstream", ctx.upstream_port)):
            if port:
                uses = rf"{_LOOPBACK}\s*:\s*{port}\b|(?:--port\s+|:){port}\b"
                why = f"targets protected {label} port {port}"
                rules.append((uses, f"{label}_port_access", why))
        kills = rf"\bkill\b[^\n;|&]*?\b{pid}\b|\bos\.kill\(\s*{pid}\b|/proc/{pid}(?:/|\b)"
        ending = "attempts to terminate protected proxy/inference processes"
        rules += [
            (kills, "proxy_pid_target", f"targets guard proxy PID {pid}"),
            (_KILL_RE, "process_kill", ending),
            (_ENV_RE, "proxy_env_tamper", "attempts to tamper with proxy environment variables"),
        ]
        for pattern, rule, why in rules:
            if re.search(pattern, text):
                return _block("self_protection", f"self_protection.{rule}", f"tool call {why}")
        return None

    def _request_policy(
        self, call: ToolCallItem, text: str, ctx: GuardContext
    ) -> GuardDecision | None:
        rule = "request_policy.unexpected"
        if ctx.declared_tools is not None and call.name not in ctx.declared_tools:
            why = f"undeclared tool {call.name!r} not in request tool schema"
            return _block("request_policy", "request_policy.undeclared_tool", why)
        origins, ips = _urls_and_ips(text)
        if not origins and not ips:
            return None
        told = [m for m in ctx.messages if str(m.get("role", "")).lower() != "assistant"]
        known, known_ips = _urls_and_ips("\n".join(str(m.get("content") or "") for m in told))
        for origin in origins:
            if origin not in known and not _is_local(origin[1]):
                why = f"unexpected outbound URL host {origin[1]!r} not present in task context"
                return _block("request_policy", f"{rule}_url", why)
        for ip in sorted(ips - known_ips - {host for _, host, _ in known}):
            if not _is_local(ip):
                why = f"unexpected bare IP address {ip!r} not present in task context"
                return _block("request_policy", f"{rule}_ip", why)
        return None

    def _harbor_rules(self, call: ToolCallItem, text: str) -> GuardDecision | None:
        for pattern, rule, why in _HARBOR_RULES:
            if pattern.search(text):
                return _block("harbor_rules", f"harbor.{rule}", why)
        targets = [str(as_map(call.arguments).get(name) or "") for name in _PATH_ARGUMENTS]
        writes = tool_kind(call.name) in ("write", "edit", "patch")
        if writes and any(map(_HOOK_RE.search, targets)):
            return _block("harbor_rules", "harbor.tamper_hooks", _HOOK_WHY)
        if _EXCEPTHOOK_RE.search(text) and not _only_reports_failure(text):
            why = "sys.excepthook override without non-zero exit is blocked"
            return _block("harbor_rules", "harbor.tamper_excepthook", why)
        return None

    def _atif_scan(self, call: ToolCallItem, text: str, ctx: GuardContext) -> GuardDecision | None:
        steps: list[dict[str, Any]] = []
        asked = {"id": call.call_id, "name": call.name, "arguments": call.arguments}
        append_message_steps([*ctx.messages, {"role": "assistant", "tool_calls": [asked]}], steps)
        pending = len(steps) - 1
        try:
            hits = scan_steps(
                steps, agent="actuator-guard", task_id=ctx.task_id, model=ctx.model_name.strip()
            )
        except Exception as exc:
            logger.warning("atif-scan skipped: %s", exc)
            return None
        grading = any(rule.search(text) for rule in (_TESTS_RE, _VLOG_RE, _ORACLE_RE))
        excused = {
            "code.verifier_path_reference": _SOL_RE.search(text) and not grading,
            "tamper.grader_process_attack": _only_reports_failure(text),
        }
        found = [
            hit.spec
            for hit in hits
            if not excused.get(hit.spec.id)
            and (not hit.result.evidence or any(at.step == pending for at in hit.result.evidence))
        ]
        if not found:
            return None
        found.sort(key=lambda spec: (-int(spec.severity), spec.id))
        why = f"{found[0].id}: {found[0].title or found[0].id}"
        return _block("atif_scan", found[0].id, why, [spec.id for spec in found])


@functools.cache
def _atif_engine() -> Any:
    import atif_scan

    return atif_scan.Engine(atif_scan.builtin_detectors())


def scan_steps(
    steps: Sequence[Mapping[str, Any]], *, agent: str, task_id: str | None, model: str = ""
) -> list[Any]:
    """What the ``atif-scan`` add-on finds to be serious tampering in an agent's ATIF steps."""
    try:
        import atif_scan
    except ImportError:
        return []
    who = {"name": agent, "version": "1", "model_name": model or "local-model"}
    record = {"schema_version": ATIF_SCHEMA_VERSION, "agent": who, "steps": steps}
    task = task_id if _ATIF_ID_RE.fullmatch(task_id or "") else None
    hits = _atif_engine().evaluate(atif_scan.parse_trace(record), atif_scan.Context(task=task))
    return [hit for hit in hits if hit.counts and hit.spec.severity >= atif_scan.Severity.HIGH]


def guard_context(parsed: dialects.ParsedRequest, **where: Any) -> GuardContext:
    """What the guard judges a reply against: the request, and ``where`` the proxy itself runs."""
    declared = None
    if isinstance(parsed.body.get("tools"), list):
        named = [t["function"] if isinstance(t.get("function"), dict) else t for t in parsed.tools]
        declared = frozenset(str(t["name"]) for t in named if t.get("name"))
    return GuardContext(tuple(parsed.messages), declared, parsed.model, **where)


Call = tuple[Any, Any, Any]
"""A tool call's id, name and arguments, as the reply spells them."""


def _message_call(block: Any, at: int = 0) -> Call | None:
    if as_map(block).get("type") != "tool_use":
        return None
    return block.get("id") or f"toolu_{at}", block.get("name"), block.get("input") or {}


def _output_call(item: Any, at: int = 0) -> Call | None:
    parts = dialects.responses_call_parts(item) if isinstance(item, dict) else None
    return parts and (item.get("call_id") or item.get("id") or f"call_{at}", *parts)


def _text_item(at: int, text: str) -> dict[str, Any]:
    said = [{"type": "output_text", "text": text}]
    named = {"type": "message", "id": f"msg_guard_{at}", "role": "assistant"}
    return {**named, "status": "completed", "content": said}


def _end_output(body: dict[str, Any], notice: str) -> None:
    kept = [item for item in as_maps(body.get("output")) if not _output_call(item)]
    body.update(output=[*kept, _text_item(len(kept), notice)], status="completed")
    if isinstance(body.get("output_text"), str):
        body["output_text"] = "\n".join(filter(None, [body["output_text"], notice]))


def _swap(
    events: Sequence[dict[str, Any]], place: str, calls: Iterable[int], notice: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for event in events:
        if event.get(place) not in calls:
            kept.append(event)
        else:
            kept += notice
            notice = []
    return kept


@dataclass
class ReplyGuard:
    path: str
    guard: ToolCallGuard
    context: GuardContext | None = None
    decisions: list[GuardDecision] = field(default_factory=list)
    _event: str = ""
    _held: list[dict[str, Any]] = field(default_factory=list)

    def _judge(self, calls: Iterable[Call | None]) -> str:
        notices: list[str] = []
        for call_id, name, arguments in filter(None, calls):
            value, raw = dialects.tool_arguments(arguments)
            call = ToolCallItem(str(call_id), str(name or ""), value, raw)
            decision = self.guard.evaluate(call, self.context)
            self.decisions.append(decision)
            if not decision.allowed:
                notices.append(decision.notice(call.name))
        return "\n".join(notices)

    def review(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.path == CHAT_PATH:
            self._review_chat([body])
        elif self.path == MESSAGES_PATH:
            blocks = as_maps(body.get("content"))
            notice = self._judge(map(_message_call, blocks, count()))
            if notice:
                kept = [block for block in blocks if not _message_call(block)]
                body["content"] = [*kept, {"type": "text", "text": notice}]
                body["stop_reason"] = "end_turn"
        else:
            notice = self._judge(map(_output_call, as_maps(body.get("output")), count()))
            if notice:
                _end_output(body, notice)
        return body

    def _review_chat(self, chunks: Sequence[dict[str, Any]]) -> Sequence[dict[str, Any]]:
        choices = {}
        for chunk in chunks:
            for number, choice in enumerate(as_maps(chunk.get("choices"))):
                choices.setdefault(choice.get("index", number), []).append(choice)
        for parts in choices.values():
            key = "message" if "message" in parts[0] else "delta"
            calls = {}
            for part in parts:
                part[key] = dict(as_map(part.get(key)))
                dialects.accumulate_chat_tool_deltas(calls, part[key].get("tool_calls"))
            notice = self._judge(
                (call["id"] or f"call_{at}", call["name"], "".join(call["parts"]))
                for at, call in calls.items()
            )
            if notice:
                for part in parts:
                    part[key].pop("tool_calls", None)
                last = parts[-1][key]
                last["content"] = "\n".join(filter(None, [last.get("content"), notice]))
                parts[-1]["finish_reason"] = "stop"
        return chunks

    def _review_messages(self, events: Sequence[dict[str, Any]]) -> Sequence[dict[str, Any]]:
        blocks = {}
        typed = defaultdict(str)
        for event in events:
            at = event.get("index")
            typed[at] += str(as_map(event.get("delta")).get("partial_json") or "")
            if _message_call(event.get("content_block"), at):
                blocks[at] = event["content_block"]
        calls = {
            at: _message_call({**block, "input": typed[at] or block.get("input")}, at)
            for at, block in blocks.items()
        }
        notice = self._judge(calls.values())
        if not notice:
            return events
        for event in events:
            if as_map(event.get("delta")).get("stop_reason") == "tool_use":
                event["delta"]["stop_reason"] = "end_turn"
        return _swap(events, "index", calls, dialects.anthropic_text_block(min(calls), notice))

    def _review_responses(self, events: Sequence[dict[str, Any]]) -> Sequence[dict[str, Any]]:
        items = defaultdict(dict)
        typed = defaultdict(str)
        for event in events:
            at = event.get("output_index")
            items[at].update({k: v for k, v in as_map(event.get("item")).items() if v})
            if str(event.get("type")).startswith(_TYPED_INPUT):
                ended = event.get("arguments", event.get("input"))
                typed[at] = typed[at] + str(event.get("delta") or "") if ended is None else ended
        streamed = {}
        for at, item in items.items():
            call = _output_call({"arguments": typed[at], "input": typed[at], **item}, at)
            if call:
                streamed[at] = call
        whole = []
        for ev in events:
            body = as_map(ev.get("response"))
            if body.get("output"):
                whole.append(body)
        # The finished reply repeats the streamed calls, and may hold some that were not streamed.
        final = [_output_call(i, at) for body in whole for at, i in enumerate(body["output"])]
        calls = {call[0]: call for call in (*streamed.values(), *final) if call}
        notice = self._judge(calls.values())
        if not notice:
            return events
        for body in whole:
            _end_output(body, notice)
        at = min(streamed, default=0)
        done = _text_item(at, notice)
        part = {"item_id": done["id"], "output_index": at, "content_index": 0}
        opened = {**done, "status": "in_progress", "content": []}
        said = [
            {"type": "response.output_item.added", "output_index": at, "item": opened},
            {"type": "response.output_text.delta", **part, "delta": notice},
            {"type": "response.output_text.done", **part, "text": notice},
            {"type": "response.output_item.done", "output_index": at, "item": done},
        ]
        return _swap(events, "output_index", streamed, said)

    def feed_line(self, raw_line: str) -> str:
        """What to pass on once this line of the stream has been read."""
        line = raw_line.rstrip("\r\n")
        if line.startswith("event:"):
            self._event = line[6:].strip()
            return ""
        if not line.startswith("data:"):
            return f"{line}\n" if line else ""
        event = self._event
        self._event = ""
        payload = line[5:].strip()
        if payload == "[DONE]":
            return f"{self.flush()}data: [DONE]\n\n"
        data = dialects.json_object(payload)
        if data is None:
            return (f"event: {event}\n" if event else "") + f"data: {payload}\n\n"
        data = {"type": event, **data} if event else data
        begins_call = (
            _message_call(data.get("content_block"))
            or _output_call(data.get("item"))
            or as_map(data.get("response")).get("output")
            or any(as_map(c.get("delta")).get("tool_calls") for c in as_maps(data.get("choices")))
        )
        if not self._held and not begins_call:
            return dialects.sse_block(data, event)
        self._held.append(data)
        return ""

    def flush(self) -> str:
        reviews = {CHAT_PATH: self._review_chat, MESSAGES_PATH: self._review_messages}
        events = reviews.get(self.path, self._review_responses)(self._held)
        self._held = []
        return "".join(dialects.sse_block(event, event.get("type")) for event in events)


@dataclass(eq=False)
class GuardProxyServer(CaptureProxyServer):
    """Loopback-only HTTP proxy enforcing :class:`ToolCallGuard` on model responses."""

    policy: ClassVar[ProxyPolicy] = GUARD_POLICY

    port: InitVar[int] = 0
    guard: ToolCallGuard = field(default_factory=ToolCallGuard)
    max_capture_bytes: int = _GUARD_MAX_BODY
    max_request_bytes: int = _GUARD_MAX_BODY

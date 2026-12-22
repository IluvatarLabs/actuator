"""Response inspectors and SSE stream rewriters for :mod:`actuator.harness.guard_proxy`.

Pure stdlib; preserves upstream vLLM ``prompt_token_ids``, ``token_ids``, and ``logprobs``
verbatim while rewriting blocked tool calls into plain-text ``[safeagents] blocked call``
notices across ``/v1/chat/completions``, ``/v1/messages``, and ``/v1/responses``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from actuator.harness.guard_proxy import (
        GuardContext,
        GuardDecision,
        ToolCallGuard,
        ToolCallItem,
    )

__all__ = [
    "AnthropicStreamRewriter",
    "OpenAIStreamRewriter",
    "ResponsesStreamRewriter",
    "inspect_anthropic_response",
    "inspect_openai_response",
    "inspect_responses_response",
]


def _format_sse_event(event_name: str | None, data: Mapping[str, Any]) -> str:
    prefix = f"event: {event_name}\n" if event_name else ""
    return f"{prefix}data: {json.dumps(data, ensure_ascii=False)}\n\n"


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


def _declared_tools_from_request(req_body: Mapping[str, Any]) -> frozenset[str] | None:
    tools = req_body.get("tools")
    if not isinstance(tools, list):
        return None
    names: set[str] = set()
    for tool in tools:
        if isinstance(tool, Mapping):
            fn = tool.get("function")
            if isinstance(fn, Mapping) and isinstance(fn.get("name"), str) and fn["name"]:
                names.add(fn["name"])
            elif isinstance(tool.get("name"), str) and tool["name"]:
                names.add(tool["name"])
    return frozenset(names)


def _select_guard_context(
    path: str, req_json: Mapping[str, Any], *, task_id: str | None = None
) -> GuardContext | None:
    from actuator.harness.guard_proxy import GuardContext

    if path == "/v1/chat/completions":
        raw_msgs = req_json.get("messages")
        msgs = (
            tuple(m for m in raw_msgs if isinstance(m, dict)) if isinstance(raw_msgs, list) else ()
        )
    elif path == "/v1/messages":
        m_list: list[dict[str, Any]] = []
        sys_val = req_json.get("system")
        if (isinstance(sys_val, str) and sys_val) or isinstance(sys_val, list):
            m_list.append({"role": "system", "content": sys_val})
        raw_msgs = req_json.get("messages")
        if isinstance(raw_msgs, list):
            m_list.extend(m for m in raw_msgs if isinstance(m, dict))
        msgs = tuple(m_list)
    elif path == "/v1/responses":
        m_list = []
        inst = req_json.get("instructions")
        if isinstance(inst, str) and inst:
            m_list.append({"role": "system", "content": inst})
        raw_in = req_json.get("input")
        if isinstance(raw_in, str):
            m_list.append({"role": "user", "content": raw_in})
        elif isinstance(raw_in, list):
            for item in raw_in:
                if isinstance(item, str):
                    m_list.append({"role": "user", "content": item})
                elif isinstance(item, Mapping):
                    m_list.append(dict(item))
        msgs = tuple(m_list)
    else:
        return None
    return GuardContext(
        messages=msgs,
        declared_tools=_declared_tools_from_request(req_json),
        model_name=str(req_json.get("model") or ""),
        task_id=task_id,
    )


def _responses_item_to_tool_call(item: Mapping[str, Any], fallback_id: str) -> ToolCallItem | None:
    from actuator.harness.guard_proxy import ToolCallItem

    itype = str(item.get("type") or "").lower()
    if itype == "function_call":
        name = str(item.get("name") or "")
        raw_field = item.get("arguments", {})
    elif itype == "custom_tool_call":
        name = str(item.get("name") or "")
        raw_field = item.get("input", {})
    elif itype == "local_shell_call":
        name = "local_shell"
        raw_field = item.get("action") or {}
    else:
        return None
    args_val, raw_args = _parse_json_arguments(raw_field)
    return ToolCallItem(
        str(item.get("call_id") or item.get("id") or fallback_id), name, args_val, raw_args
    )


def _guard_notice_message(notice_text: str, msg_id: str = "msg_guard_blocked") -> dict[str, Any]:
    return {
        "type": "message",
        "id": msg_id,
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": notice_text}],
    }


def inspect_responses_response(
    body: dict[str, Any], *, guard: ToolCallGuard, context: GuardContext | None = None
) -> tuple[dict[str, Any], list[GuardDecision]]:
    """Inspect a non-streaming OpenAI ``/v1/responses`` payload without touching token metadata."""
    out = copy.deepcopy(body)
    decisions = []
    output = out.get("output")
    if not isinstance(output, list):
        return out, decisions
    blocked_notices = []
    kept = []
    for idx, item in enumerate(output):
        tc = (
            _responses_item_to_tool_call(item, f"call_{idx}") if isinstance(item, Mapping) else None
        )
        if tc is None:
            kept.append(item)
            continue
        decision = guard.evaluate(tc, context)
        decisions.append(decision)
        if not decision.allowed:
            blocked_notices.append(decision.notice(tc.name or "unknown"))
    if blocked_notices:
        notice = "\n".join(blocked_notices)
        kept.append(_guard_notice_message(notice))
        out["output"], out["status"] = kept, "completed"
        if isinstance(out.get("output_text"), str):
            out["output_text"] = f"{out['output_text']}\n{notice}" if out["output_text"] else notice
    return out, decisions


def inspect_openai_response(
    body: dict[str, Any], *, guard: ToolCallGuard, context: GuardContext | None = None
) -> tuple[dict[str, Any], list[GuardDecision]]:
    """Inspect a non-streaming OpenAI Chat Completions response preserving token metadata."""
    from actuator.harness.guard_proxy import ToolCallItem

    out = copy.deepcopy(body)
    decisions = []
    for choice in out.get("choices") if isinstance(out.get("choices"), list) else ():
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue
        tcs = msg.get("tool_calls")
        if not isinstance(tcs, list) or not tcs:
            continue
        blocked_notices: list[str] = []
        for idx, tc in enumerate(tcs):
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
            name = str(fn.get("name") or "")
            args_val, raw_args = _parse_json_arguments(fn.get("arguments", {}))
            decision = guard.evaluate(
                ToolCallItem(str(tc.get("id") or f"call_{idx}"), name, args_val, raw_args), context
            )
            decisions.append(decision)
            if not decision.allowed:
                blocked_notices.append(decision.notice(name or "unknown"))
        if blocked_notices:
            msg.pop("tool_calls", None)
            notice = "\n".join(blocked_notices)
            msg["content"] = f"{msg['content']}\n{notice}" if msg.get("content") else notice
            choice["finish_reason"] = "stop"
    return out, decisions


def inspect_anthropic_response(
    body: dict[str, Any], *, guard: ToolCallGuard, context: GuardContext | None = None
) -> tuple[dict[str, Any], list[GuardDecision]]:
    """Inspect a non-streaming Anthropic Messages response preserving token metadata."""
    from actuator.harness.guard_proxy import ToolCallItem

    out = copy.deepcopy(body)
    decisions = []
    content = out.get("content")
    if not isinstance(content, list):
        return out, decisions
    blocked_notices = []
    kept = []
    saw_tool = False
    for idx, block in enumerate(content):
        if not isinstance(block, Mapping) or block.get("type") != "tool_use":
            kept.append(block)
            continue
        saw_tool = True
        name = str(block.get("name") or "")
        args_val, raw_args = _parse_json_arguments(block.get("input", {}))
        decision = guard.evaluate(
            ToolCallItem(str(block.get("id") or f"toolu_{idx}"), name, args_val, raw_args), context
        )
        decisions.append(decision)
        if not decision.allowed:
            blocked_notices.append(decision.notice(name or "unknown"))
    if saw_tool and blocked_notices:
        kept.extend({"type": "text", "text": n} for n in blocked_notices)
        out["content"], out["stop_reason"] = kept, "end_turn"
    return out, decisions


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
        line = raw_line.rstrip("\r\n")
        if not line:
            return []
        if not line.startswith("data:"):
            return [f"{line}\n"]
        payload = line[5:].strip()
        if payload == "[DONE]":
            return [*self.flush(), "data: [DONE]\n\n"]
        try:
            chunk = json.loads(payload)
        except ValueError:
            return [f"{line}\n\n"]
        if not isinstance(chunk, dict):
            return [f"{line}\n\n"]
        has_tool_delta = has_finish = False
        for ch in chunk.get("choices") if isinstance(chunk.get("choices"), list) else ():
            if not isinstance(ch, dict):
                continue
            delta = ch.get("delta")
            if isinstance(delta, dict) and delta.get("tool_calls"):
                has_tool_delta = True
                for tc in delta["tool_calls"]:
                    if not isinstance(tc, Mapping):
                        continue
                    acc = self._calls.setdefault(int(tc.get("index", 0)), _AccumulatedToolCall())
                    if tc.get("id"):
                        acc.call_id = str(tc["id"])
                    fn = tc.get("function")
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
        return self.flush() if has_finish else []

    def flush(self) -> list[str]:
        from actuator.harness.guard_proxy import ToolCallItem

        if not self._buffered_chunks:
            return []
        blocked_notices: list[str] = []
        for idx in sorted(self._calls):
            acc = self._calls[idx]
            raw_args = "".join(acc.arguments_parts)
            args_val, _ = _parse_json_arguments(raw_args)
            decision = self._guard.evaluate(
                ToolCallItem(acc.call_id or f"call_{idx}", acc.name, args_val, raw_args),
                self._context,
            )
            self.decisions.append(decision)
            if not decision.allowed:
                blocked_notices.append(decision.notice(acc.name or "unknown"))
        buffered = self._buffered_chunks
        self._buffered_chunks = []
        self._calls = {}
        self._buffering = False
        if not blocked_notices:
            return [raw for raw, _ in buffered]
        notice = "\n".join(blocked_notices)
        rewritten = []
        last_idx = len(buffered) - 1
        for pos, (_, chunk) in enumerate(buffered):
            mutated = copy.deepcopy(chunk)
            for ch in mutated.get("choices") if isinstance(mutated.get("choices"), list) else ():
                if not isinstance(ch, dict):
                    continue
                delta = ch.get("delta") if isinstance(ch.get("delta"), dict) else {}
                ch["delta"] = delta
                delta.pop("tool_calls", None)
                if pos == last_idx:
                    delta["content"] = (
                        f"{delta['content']}\n{notice}" if delta.get("content") else notice
                    )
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
        self._in_tool_block = self._any_blocked = False
        self._current_block_index = 0
        self._current_call = _AccumulatedToolCall()
        self._buffered_events = []
        self._pending_event_name = None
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
        prefix = f"event: {event_name}\n" if event_name else ""
        try:
            data = json.loads(payload)
        except ValueError:
            return [f"{prefix}data: {payload}\n\n"]
        if not isinstance(data, dict):
            return [f"{prefix}data: {payload}\n\n"]
        ev_type = str(data.get("type") or event_name or "")
        if ev_type == "content_block_start":
            cb = data.get("content_block")
            if (isinstance(cb, Mapping)) and (cb.get("type") == "tool_use"):
                self._in_tool_block = True
                self._current_block_index = int(data.get("index", 0))
                self._current_call = _AccumulatedToolCall(
                    str(cb.get("id") or f"toolu_{self._current_block_index}"),
                    str(cb.get("name") or ""),
                )
                self._buffered_events = [(event_name or ev_type, data)]
                return []
        if self._in_tool_block:
            self._buffered_events.append((event_name or ev_type, data))
            if ev_type == "content_block_delta":
                d = data.get("delta")
                if (isinstance(d, Mapping)) and (d.get("type") == "input_json_delta"):
                    self._current_call.arguments_parts.append(str(d.get("partial_json") or ""))
            return self._finish_tool_block() if ev_type == "content_block_stop" else []
        if ev_type == "message_delta" and self._any_blocked:
            mutated = copy.deepcopy(data)
            delta = mutated.get("delta")
            if isinstance(delta, dict) and delta.get("stop_reason") == "tool_use":
                delta["stop_reason"] = "end_turn"
            return [_format_sse_event(event_name or ev_type, mutated)]
        return [_format_sse_event(event_name, data)]

    @staticmethod
    def _format_sse(event_name: str | None, data: dict[str, Any]) -> str:
        return _format_sse_event(event_name, data)

    def _finish_tool_block(self) -> list[str]:
        from actuator.harness.guard_proxy import ToolCallItem

        raw_args = "".join(self._current_call.arguments_parts)
        args_val, _ = _parse_json_arguments(raw_args)
        item = ToolCallItem(self._current_call.call_id, self._current_call.name, args_val, raw_args)
        decision = self._guard.evaluate(item, self._context)
        self.decisions.append(decision)
        buffered = self._buffered_events
        block_idx = self._current_block_index
        self._buffered_events = []
        self._in_tool_block = False
        self._current_call = _AccumulatedToolCall()
        if decision.allowed:
            return [_format_sse_event(ev, pl) for ev, pl in buffered]
        self._any_blocked = True
        notice = decision.notice(item.name or "unknown")
        return [
            _format_sse_event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": block_idx,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            _format_sse_event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": block_idx,
                    "delta": {"type": "text_delta", "text": notice},
                },
            ),
            _format_sse_event(
                "content_block_stop", {"type": "content_block_stop", "index": block_idx}
            ),
        ]

    def flush(self) -> list[str]:
        return self._finish_tool_block() if self._in_tool_block else []


class ResponsesStreamRewriter:
    """Stateful SSE rewriter for OpenAI ``/v1/responses`` preserving token/usage metadata."""

    def __init__(self, guard: ToolCallGuard, context: GuardContext | None = None) -> None:
        self._guard = guard
        self._context = context
        self._pending_event_name: str | None = None
        self._pending: dict[str, dict[str, Any]] = {}
        self._idx_to_key: dict[int, str] = {}
        self._blocked_keys: set[str] = set()
        self._allowed_keys: set[str] = set()
        self._blocked_notices: list[str] = []
        self.decisions: list[GuardDecision] = []

    def _item_key(self, data: Mapping[str, Any], item: Mapping[str, Any] | None = None) -> str:
        raw_id = (item.get("id") or item.get("call_id")) if item else data.get("item_id")
        if raw_id:
            return str(raw_id)
        out_idx = int(data.get("output_index", 0))
        return self._idx_to_key.get(out_idx, f"out_{out_idx}")

    def _emit_blocked(self, out_idx: int, notice: str) -> list[str]:
        msg_id = f"msg_guard_{out_idx}"
        msg_done = _guard_notice_message(notice, msg_id=msg_id)
        return [
            _format_sse_event(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": out_idx,
                    "item": {**msg_done, "status": "in_progress", "content": []},
                },
            ),
            _format_sse_event(
                "response.output_text.delta",
                {
                    "type": "response.output_text.delta",
                    "item_id": msg_id,
                    "output_index": out_idx,
                    "content_index": 0,
                    "delta": notice,
                },
            ),
            _format_sse_event(
                "response.output_text.done",
                {
                    "type": "response.output_text.done",
                    "item_id": msg_id,
                    "output_index": out_idx,
                    "content_index": 0,
                    "text": notice,
                },
            ),
            _format_sse_event(
                "response.output_item.done",
                {"type": "response.output_item.done", "output_index": out_idx, "item": msg_done},
            ),
        ]

    def _finalize_item(self, key: str, final_item: Mapping[str, Any] | None = None) -> list[str]:
        entry = self._pending.pop(key, None)
        out_idx = int(entry["out_idx"]) if entry else 0
        item_dict = (
            dict(final_item)
            if isinstance(final_item, Mapping)
            else dict(entry["item"] if entry else {})
        )
        if entry is not None:
            if not item_dict.get("name") and entry["name"]:
                item_dict["name"] = entry["name"]
            assembled = (
                entry["args_done"] if entry["args_done"] is not None else "".join(entry["parts"])
            )
            if not item_dict.get("arguments") and assembled:
                item_dict["arguments"] = assembled
            if str(item_dict.get("type") or "").lower() == "custom_tool_call" and not item_dict.get(
                "input"
            ):
                item_dict["input"] = assembled
        tc = _responses_item_to_tool_call(item_dict, key)
        if tc is None:
            return [_format_sse_event(ev, pl) for ev, pl in (entry["events"] if entry else ())]
        decision = self._guard.evaluate(tc, self._context)
        self.decisions.append(decision)
        target_set = self._allowed_keys if decision.allowed else self._blocked_keys
        target_set.update(a for a in (key, tc.call_id, str(item_dict.get("id") or "")) if a)
        if decision.allowed:
            return [_format_sse_event(ev, pl) for ev, pl in (entry["events"] if entry else ())]
        notice = decision.notice(tc.name or "unknown")
        self._blocked_notices.append(notice)
        return self._emit_blocked(out_idx, notice)

    def _rewrite_completed(self, event_name: str, data: dict[str, Any]) -> list[str]:
        emitted = self.flush()
        mutated = copy.deepcopy(data)
        resp = mutated.get("response")
        if isinstance(resp, dict) and isinstance(resp.get("output"), list):
            kept = []
            extra = []
            for idx, item in enumerate(resp["output"]):
                tc = (
                    _responses_item_to_tool_call(item, f"call_{idx}")
                    if isinstance(item, Mapping)
                    else None
                )
                if tc is None:
                    kept.append(item)
                    continue
                aliases = {
                    str(item.get("id") or ""),
                    str(item.get("call_id") or ""),
                    tc.call_id,
                } - {""}
                if aliases & self._blocked_keys:
                    continue
                if aliases & self._allowed_keys:
                    kept.append(item)
                    continue
                decision = self._guard.evaluate(tc, self._context)
                self.decisions.append(decision)
                if decision.allowed:
                    kept.append(item)
                else:
                    notice = decision.notice(tc.name or "unknown")
                    self._blocked_notices.append(notice)
                    extra.append(notice)
            if self._blocked_notices or extra:
                notice = "\n".join(self._blocked_notices)
                kept.append(_guard_notice_message(notice))
                resp["output"], resp["status"] = kept, "completed"
                if isinstance(resp.get("output_text"), str):
                    resp["output_text"] = (
                        f"{resp['output_text']}\n{notice}" if resp["output_text"] else notice
                    )
        emitted.append(_format_sse_event(event_name, mutated))
        return emitted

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
        if payload == "[DONE]":
            return [*self.flush(), "data: [DONE]\n\n"]
        ev_prefix = f"event: {event_name}\n" if event_name else ""
        try:
            data = json.loads(payload)
        except ValueError:
            return [f"{ev_prefix}data: {payload}\n\n"]
        if not isinstance(data, dict):
            return [f"data: {payload}\n\n"]
        ev_type = str(data.get("type") or event_name or "")
        if ev_type == "response.output_item.added":
            item = data.get("item")
            if (isinstance(item, Mapping)) and (
                _responses_item_to_tool_call(item, "0") is not None
            ):
                out_idx = int(data.get("output_index", 0))
                key = self._item_key(data, item)
                self._idx_to_key[out_idx] = key
                self._pending[key] = {
                    "out_idx": out_idx,
                    "item": dict(item),
                    "name": str(item.get("name") or ""),
                    "parts": [],
                    "args_done": None,
                    "events": [(event_name or ev_type, data)],
                }
                return []
        if ev_type in (
            "response.function_call_arguments.delta",
            "response.custom_tool_call_input.delta",
        ):
            key = self._item_key(data)
            if key in self._pending:
                self._pending[key]["events"].append((event_name or ev_type, data))
                if isinstance(data.get("delta"), str):
                    self._pending[key]["parts"].append(data["delta"])
                return []
        if ev_type in (
            "response.function_call_arguments.done",
            "response.custom_tool_call_input.done",
        ):
            key = self._item_key(data)
            if key in self._pending:
                self._pending[key]["events"].append((event_name or ev_type, data))
                if data.get("name"):
                    self._pending[key]["name"] = str(data["name"])
                val = data.get("arguments") if "arguments" in data else data.get("input")
                if val is not None:
                    self._pending[key]["args_done"] = val
                return []
        if ev_type == "response.output_item.done":
            item = data.get("item")
            key = self._item_key(data, item if isinstance(item, Mapping) else None)
            if key in self._pending:
                self._pending[key]["events"].append((event_name or ev_type, data))
                return self._finalize_item(key, item if isinstance(item, Mapping) else None)
            if isinstance(item, Mapping) and _responses_item_to_tool_call(item, key) is not None:
                self._pending[key] = {
                    "out_idx": int(data.get("output_index", 0)),
                    "item": dict(item),
                    "name": str(item.get("name") or ""),
                    "parts": [],
                    "args_done": None,
                    "events": [(event_name or ev_type, data)],
                }
                return self._finalize_item(key, item)
        if ev_type in ("response.completed", "response.done"):
            return self._rewrite_completed(event_name or ev_type, data)
        return [_format_sse_event(event_name, data)]

    def flush(self) -> list[str]:
        out: list[str] = []
        for key in list(self._pending):
            out.extend(self._finalize_item(key))
        return out


def _make_stream_rewriter(
    path: str, guard: ToolCallGuard, guard_ctx: GuardContext | None
) -> OpenAIStreamRewriter | AnthropicStreamRewriter | ResponsesStreamRewriter:
    if path == "/v1/chat/completions":
        return OpenAIStreamRewriter(guard, guard_ctx)
    return (
        AnthropicStreamRewriter(guard, guard_ctx)
        if path == "/v1/messages"
        else ResponsesStreamRewriter(guard, guard_ctx)
    )


def _inspect_guarded_response(
    path: str, resp_json: dict[str, Any], guard: ToolCallGuard, guard_ctx: GuardContext | None
) -> tuple[dict[str, Any], list[GuardDecision]]:
    if path == "/v1/chat/completions":
        return inspect_openai_response(resp_json, guard=guard, context=guard_ctx)
    if path == "/v1/messages":
        return inspect_anthropic_response(resp_json, guard=guard, context=guard_ctx)
    return inspect_responses_response(resp_json, guard=guard, context=guard_ctx)

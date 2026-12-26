"""4-dialect wire parser, normalizer, stream assembler, and synthetic SSE builder."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from actuator.proxy.policy import CHAT_PATH, GOOGLE_PATH_RE, MESSAGES_PATH, RESPONSES_PATH
from actuator.proxy.relay import Utf8LineDecoder
from actuator.text.thinking import THINK_CLOSE_MARKERS, THINK_OPEN_MARKERS, split_thinking

DialectName = Literal["openai_chat", "openai_responses", "anthropic", "google", "other"]
MAX_CAPTURE_BYTES: int = 4 * 1024 * 1024

_DIALECT_OF_PATH: dict[str, DialectName] = {
    CHAT_PATH: "openai_chat",
    "/v1/completions": "openai_chat",
    RESPONSES_PATH: "openai_responses",
    MESSAGES_PATH: "anthropic",
}
_OPEN = THINK_OPEN_MARKERS[0]
_CLOSE = THINK_CLOSE_MARKERS[0]
_INPUTS = {"function_call": "arguments", "custom_tool_call": "input", "local_shell_call": "action"}
_USAGE = {
    "prompt_tokens": "prompt_tokens",
    "input_tokens": "prompt_tokens",
    "promptTokenCount": "prompt_tokens",
    "completion_tokens": "completion_tokens",
    "output_tokens": "completion_tokens",
    "candidatesTokenCount": "completion_tokens",
    "total_tokens": "total_tokens",
    "totalTokenCount": "total_tokens",
    "reasoning_tokens": "reasoning_tokens",
    "thoughtsTokenCount": "reasoning_tokens",
    "cache_read_input_tokens": "cache_read_input_tokens",
    "cache_creation_input_tokens": "cache_creation_input_tokens",
}


@dataclass
class ParsedRequest:
    dialect: DialectName
    model: str = ""
    stream: bool = False
    messages: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    body: dict[str, Any] = field(default_factory=dict)


@dataclass(kw_only=True)
class Answer:
    """What a model answered, as a reply is parsed and as its turn is stored."""

    model: str = ""
    assistant_text: str = ""
    reasoning_text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    prompt_token_ids: list[int] | None = None
    completion_token_ids: list[int] | None = None
    logprobs: Any = None
    truncated: bool = False


@dataclass
class ParsedResponse(Answer):
    dialect: DialectName
    body: dict[str, Any] = field(default_factory=dict)
    chunk_count: int = 0


def as_map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def as_maps(value: Any) -> list[Any]:
    return [v for v in value if isinstance(v, Mapping)] if isinstance(value, list) else []


def json_object(raw: str | bytes) -> dict[str, Any] | None:
    try:
        found = json.loads(raw)
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def _str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def json_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _token_ids(value: Any) -> list[int] | None:
    if isinstance(value, list) and value and all(type(x) is int for x in value):
        return list(value)
    return None


def read_usage(raw: Any) -> dict[str, int]:
    usage = as_map(raw)
    details = usage.get("completion_tokens_details") or usage.get("output_tokens_details")
    found = {
        name: box[sent]
        for box in (usage, as_map(details))
        for sent, name in _USAGE.items()
        if sent in box
    }
    return {name: int(n) for name, n in found.items() if type(n) in (int, float) and n % 1 == 0}


def detect_dialect(path: str) -> DialectName:
    clean = str(path or "").split("?", 1)[0]
    return _DIALECT_OF_PATH.get(clean) or ("google" if GOOGLE_PATH_RE.match(clean) else "other")


def tool_arguments(raw: Any) -> tuple[Any, str]:
    if isinstance(raw, Mapping):
        return dict(raw), json.dumps(raw, ensure_ascii=False)
    if not isinstance(raw, str):
        return {}, ""
    found = json_object(raw)
    return (raw if found is None else found), raw


def _call(call_id: Any, name: Any, arguments: Any) -> dict[str, Any]:
    return {"id": str(call_id), "name": str(name or ""), "arguments": tool_arguments(arguments)[0]}


def responses_call_parts(item: Mapping[str, Any]) -> tuple[str, Any] | None:
    kind = str(item.get("type") or "").lower()
    if kind not in _INPUTS:
        return None
    name = "local_shell" if kind == "local_shell_call" else str(item.get("name") or "")
    return name, item.get(_INPUTS[kind]) or {}


def responses_tool_call(item: Mapping[str, Any], fallback_id: str) -> dict[str, Any] | None:
    parts = responses_call_parts(item)
    return parts and _call(item.get("call_id") or item.get("id") or fallback_id, *parts)


def accumulate_chat_tool_deltas(calls: dict[int, dict[str, Any]], deltas: Any) -> None:
    for i, delta in enumerate(as_maps(deltas)):
        call = calls.setdefault(int(delta.get("index", i)), {"id": "", "name": "", "parts": []})
        fn = as_map(delta.get("function")) or delta
        call["id"] = str(delta.get("id") or call["id"])
        call["name"] += str(fn.get("name") or "")
        call["parts"].append(json_text(fn.get("arguments") or ""))


@dataclass
class _Content:
    text: str = ""
    reasoning: str = ""
    calls: list[dict[str, Any]] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)

    def add_block(self, index: int, block: Mapping[str, Any]) -> None:
        kind = str(block.get("type") or "").lower()
        if kind in ("thinking", "reasoning"):
            shown = block.get("thinking") or block.get("text") or block.get("summary")
            self.reasoning += _content(shown).text
        elif kind == "tool_use":
            call_id = block.get("id") or f"toolu_{index}"
            self.calls.append(_call(call_id, block.get("name"), block.get("input", {})))
        elif kind == "tool_result":
            text = _content(block.get("content")).text
            call_id = str(block.get("tool_use_id") or "")
            self.results.append({"role": "tool", "tool_call_id": call_id, "content": text})
        elif kind in ("text", "input_text", "output_text", "reasoning_text", "summary_text", ""):
            text = block.get("text")
            self.text += _str(block.get("content")) if text is None else _str(text)

    def add_google_part(self, index: int, part: Mapping[str, Any]) -> None:
        if part.get("thought") is True:
            self.reasoning += _str(part.get("text"))
        else:
            self.text += _str(part.get("text"))
        call = as_map(part.get("functionCall"))
        if call:
            call_id = call.get("id") or f"call_{index}"
            self.calls.append(_call(call_id, call.get("name"), call.get("args", {})))
        result = as_map(part.get("functionResponse"))
        if result:
            name = str(result.get("name") or "")
            said = {"name": name, "content": json_text(result.get("response"))}
            call_id = str(result.get("id") or name)
            self.results.append({"role": "tool", "tool_call_id": call_id, **said})

    def append_to(self, messages: list[dict[str, Any]], role: str) -> None:
        messages.extend(self.results)
        if self.text or self.reasoning or self.calls or not self.results:
            more = {"reasoning_content": self.reasoning, "tool_calls": self.calls}
            said = {name: value for name, value in more.items() if value}
            messages.append({"role": role, "content": self.text, **said})


def _content(raw: Any, *, google: bool = False) -> _Content:
    out = _Content(text=_str(raw))
    for i, block in enumerate(raw if isinstance(raw, list) else ()):
        if isinstance(block, Mapping):
            (out.add_google_part if google else out.add_block)(i, block)
        else:
            out.text += _str(block)
    return out


def _chat_content(message: Mapping[str, Any]) -> _Content:
    out = _content(message.get("content"))
    said = _str(message.get("reasoning_content") or message.get("reasoning"))
    out.reasoning = said or out.reasoning
    for i, call in enumerate(as_maps(message.get("tool_calls"))):
        fn = as_map(call.get("function")) or call
        call_id = call.get("id") or f"call_{i}"
        out.calls.append(_call(call_id, fn.get("name"), fn.get("arguments", {})))
    return out


def _role(message: Mapping[str, Any]) -> str:
    return str(message.get("role") or "user").lower()


def _request_messages(dialect: DialectName, body: Mapping[str, Any]) -> list[dict[str, Any]]:
    if dialect == "openai_chat":
        messages: list[dict[str, Any]] = []
        for m in as_maps(body.get("messages")):
            _chat_content(m).append_to(messages, _role(m))
            messages[-1].update({k: str(m[k]) for k in ("tool_call_id", "name") if m.get(k)})
        prompt = body.get("prompt")
        if prompt and "messages" not in body:
            text = "\n".join(map(str, prompt)) if isinstance(prompt, list) else str(prompt)
            messages.append({"role": "user", "content": text})
        return messages
    google = dialect == "google"
    system = body.get("instructions" if dialect == "openai_responses" else "system")
    if google:
        named = body.get("systemInstruction") or body.get("system_instruction")
        system = as_map(named).get("parts")
    text = _content(system, google=google).text
    messages = [{"role": "system", "content": text}] if text else []
    items = body.get({"openai_responses": "input", "google": "contents"}.get(dialect, "messages"))
    if isinstance(items, str) and dialect == "openai_responses":
        items = [items]
    for item in items if isinstance(items, list) else ():
        if isinstance(item, str) and dialect == "openai_responses":
            messages.append({"role": "user", "content": item})
        elif not isinstance(item, Mapping):
            continue
        elif google:
            if isinstance(item.get("parts"), list):
                role = "assistant" if _role(item) == "model" else _role(item)
                _content(item["parts"], google=True).append_to(messages, role)
        elif str(item.get("type") or "").lower() == "function_call_output":
            said = {"tool_call_id": str(item.get("call_id") or "")}
            messages.append({"role": "tool", **said, "content": json_text(item.get("output"))})
        else:
            call = responses_tool_call(item, "")
            if call:
                messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            else:
                _content(item.get("content")).append_to(messages, _role(item))
    return messages


def parse_request(path: str, body: Mapping[str, Any] | None) -> ParsedRequest:
    dialect = detect_dialect(path)
    raw = as_map(body)
    out = ParsedRequest(
        dialect,
        model=str(raw.get("model") or ""),
        stream=bool(raw.get("stream")),
        messages=[] if dialect == "other" else _request_messages(dialect, raw),
        tools=[dict(t) for t in as_maps(raw.get("tools"))],
        body=dict(raw),
    )
    google = GOOGLE_PATH_RE.match(path.split("?", 1)[0])
    if google:
        out.model = google[1]
        out.stream = google[2] == "streamGenerateContent"
    return out


def ask_for_token_ids(path: str, body: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    if detect_dialect(path) != "openai_chat":
        return dict(body), False
    asked = {"return_token_ids": True, "logprobs": True, **body}
    if asked.get("stream"):
        asked["stream_options"] = {**as_map(asked.get("stream_options")), "include_usage": True}
    return asked, asked != dict(body)


def _read_response(dialect: DialectName, raw: Mapping[str, Any]) -> ParsedResponse:
    r = ParsedResponse(
        dialect,
        model=str(raw.get("model") or raw.get("modelVersion") or ""),
        prompt_token_ids=_token_ids(raw.get("prompt_token_ids")),
        completion_token_ids=_token_ids(raw.get("completion_token_ids") or raw.get("token_ids")),
        logprobs=raw.get("logprobs"),
        usage=read_usage(raw.get("usage") or raw.get("usageMetadata")),
        body=dict(raw),
    )
    content = _Content()
    if dialect == "openai_chat":
        choice = next(iter(as_maps(raw.get("choices"))), {})
        msg = as_map(choice.get("message") or choice.get("delta"))
        content = _chat_content(msg or {"content": choice.get("text")})
        r.finish_reason = str(choice.get("finish_reason") or "")
        r.prompt_token_ids = r.prompt_token_ids or _token_ids(choice.get("prompt_token_ids"))
        ids = choice.get("token_ids") or choice.get("completion_token_ids")
        r.completion_token_ids = r.completion_token_ids or _token_ids(ids)
        r.logprobs = choice.get("logprobs") if r.logprobs is None else r.logprobs
    elif dialect == "openai_responses":
        for i, item in enumerate(as_maps(raw.get("output"))):
            if item.get("type") == "message":
                part = _content(item.get("content"))
                content.text += part.text
                content.reasoning += part.reasoning
            elif item.get("type") == "reasoning":
                for k in ("summary", "content"):
                    content.reasoning += _content(item.get(k)).text
            else:
                call = responses_tool_call(item, f"call_{i}")
                if call:
                    content.calls.append(call)
        content.text = content.text or _str(raw.get("output_text"))
        status = str(raw.get("status") or "completed")
        finish = {"completed": "tool_calls" if content.calls else "stop", "incomplete": "length"}
        r.finish_reason = finish.get(status, status)
    elif dialect == "anthropic":
        content = _content(raw.get("content"))
        r.finish_reason = str(raw.get("stop_reason") or "")
    elif dialect == "google":
        cand = next(iter(as_maps(raw.get("candidates"))), {})
        r.finish_reason = str(cand.get("finishReason") or "")
        r.logprobs = cand.get("logprobsResult")
        content = _content(as_map(cand.get("content")).get("parts"), google=True)
    r.assistant_text = content.text
    r.reasoning_text = content.reasoning
    r.tool_calls = content.calls
    return r


def _finish_response(r: ParsedResponse, *, use_raw_content: bool) -> ParsedResponse:
    if use_raw_content and r.reasoning_text and _OPEN not in r.assistant_text:
        block = f"{_OPEN}\n{r.reasoning_text}\n{_CLOSE}"
        r.assistant_text = f"{block}\n{r.assistant_text}" if r.assistant_text else block
    elif not use_raw_content and not r.reasoning_text and _OPEN in r.assistant_text:
        r.reasoning_text = split_thinking(r.assistant_text)[0]
    if r.dialect == "anthropic" and {"prompt_tokens", "completion_tokens"} <= r.usage.keys():
        r.usage["total_tokens"] = r.usage["prompt_tokens"] + r.usage["completion_tokens"]
    return r


def parse_response(
    dialect: DialectName, body: Mapping | None, *, model: str = "", use_raw_content: bool = False
) -> ParsedResponse:
    r = _read_response(dialect, as_map(body))
    r.model = r.model or model
    return _finish_response(r, use_raw_content=use_raw_content)


class StreamAssembler:
    def __init__(
        self,
        dialect: DialectName,
        *,
        model: str = "",
        use_raw_content: bool = False,
        max_capture_bytes: int = MAX_CAPTURE_BYTES,
        content_type: str = "",
        is_sse_hint: bool | None = None,
    ) -> None:
        self._out = ParsedResponse(dialect, model=model)
        self._use_raw = use_raw_content
        self._result: ParsedResponse | None = None
        self._lines = Utf8LineDecoder(max_bytes=max(1, max_capture_bytes))
        self._event = ""
        self._data: list[str] = []
        self._calls: dict[Any, dict[str, Any]] = {}
        is_arr = dialect == "google" and not is_sse_hint and "text/event-stream" not in content_type
        self._json_array: list[str] | None = [] if is_arr else None
        self._started = False

    def feed(self, chunk: bytes) -> None:
        if not self._started and chunk.lstrip().startswith((b":", b"data:", b"event:")):
            self._json_array = None
        self._started = True
        self._take(self._lines.feed(chunk))

    def finish(self) -> ParsedResponse:
        if self._result is not None:
            return self._result
        self._take(self._lines.finish())
        self._flush_event()
        text = "\n".join(self._json_array or ()).lstrip(" \n\t[")
        decoder = json.JSONDecoder()
        while text:
            try:
                chunk, end = decoder.raw_decode(text)
            except ValueError:
                break
            self._out.chunk_count += 1
            self._merge(_read_response("google", as_map(chunk)))
            text = text[end:].lstrip(" \n\t,]")
        out = self._out
        for i, c in enumerate(self._calls.values()):
            args = "".join(c["parts"]) if c.get("done") is None else c["done"]
            out.tool_calls.append(_call(c["id"] or f"call_{i}", c["name"], args or {}))
        out.truncated = self._lines.truncated
        self._result = _finish_response(out, use_raw_content=self._use_raw)
        shown = ["dialect", "model", "assistant_text", "finish_reason", "usage", "truncated"]
        shown += [k for k in ("reasoning_text", "tool_calls") if getattr(out, k)]
        out.body = {k: getattr(out, k) for k in shown} | {"stream_chunks": out.chunk_count}
        return self._result

    def _take(self, lines: list[str]) -> None:
        if self._json_array is not None:
            self._json_array.extend(lines)
            return
        for line in lines:
            if not line:
                self._flush_event()
            elif line.startswith("event:"):
                self._event = line[6:].strip()
            elif line.startswith("data:"):
                self._data.append(line[5:].removeprefix(" "))

    def _flush_event(self) -> None:
        payload = "\n".join(self._data)
        event = self._event
        self._data = []
        self._event = ""
        data = json_object(payload)
        if data is None:
            return
        self._out.chunk_count += 1
        event = str(data.get("type") or event)
        if self._out.dialect == "openai_responses":
            self._on_responses(event, data)
        elif self._out.dialect == "anthropic":
            self._on_anthropic(event, data)
        else:
            chunk = _read_response(self._out.dialect, data)
            for ch in as_maps(data.get("choices"))[:1]:
                chunk.tool_calls = []
                accumulate_chat_tool_deltas(self._calls, as_map(ch.get("delta")).get("tool_calls"))
            self._merge(chunk)

    def _merge(self, chunk: ParsedResponse) -> None:
        out = self._out
        out.model = out.model or chunk.model
        out.assistant_text += chunk.assistant_text
        out.reasoning_text += chunk.reasoning_text
        out.tool_calls += chunk.tool_calls
        out.finish_reason = chunk.finish_reason or out.finish_reason
        out.usage.update(chunk.usage)
        out.prompt_token_ids = out.prompt_token_ids or chunk.prompt_token_ids
        if chunk.completion_token_ids:
            out.completion_token_ids = (out.completion_token_ids or []) + chunk.completion_token_ids
        tokens = as_map(chunk.logprobs).get("content")
        if isinstance(tokens, list):
            out.logprobs = {"content": [*(as_map(out.logprobs).get("content") or []), *tokens]}
        elif chunk.logprobs is not None:
            out.logprobs = chunk.logprobs

    def _pending_call(self, key: Any, call_id: Any = "") -> dict[str, Any]:
        default = {"id": str(call_id or key), "name": "", "parts": [], "done": None}
        return self._calls.setdefault(key, default)

    def _on_responses(self, event: str, data: Mapping[str, Any]) -> None:
        out = self._out
        delta = _str(data.get("delta"))
        item = as_map(data.get("item"))
        resp = as_map(data.get("response"))
        out.model = str(resp.get("model") or out.model)
        if event == "response.output_text.delta":
            out.assistant_text += delta
        elif event.startswith("response.reasoning"):
            out.reasoning_text += delta
        elif event.startswith("response.output_item."):
            seen = responses_tool_call(item, str(data.get("output_index", 0)))
            if seen:
                c = self._pending_call(item.get("id") or data.get("output_index"), seen["id"])
                c["id"] = seen["id"]
                c["name"] = seen["name"] or c["name"]
                if event.endswith(".done"):
                    c["done"] = seen["arguments"]
        elif event.startswith(("response.function_call_arg", "response.custom_tool_call_input")):
            c = self._pending_call(data.get("item_id") or data.get("output_index", "0"))
            c["parts"].append(delta)
            c["name"] = str(data.get("name") or c["name"])
            if event.endswith(".done"):
                c["done"] = data.get("arguments", data.get("input"))
        elif event in ("response.completed", "response.incomplete", "response.failed"):
            final = _read_response("openai_responses", resp)
            final.assistant_text = "" if out.assistant_text else final.assistant_text
            final.reasoning_text = "" if out.reasoning_text else final.reasoning_text
            final.tool_calls = [] if self._calls else final.tool_calls
            if final.finish_reason == "stop" and self._calls:
                final.finish_reason = "tool_calls"
            self._merge(final)

    def _on_anthropic(self, event: str, data: Mapping[str, Any]) -> None:
        delta = as_map(data.get("delta"))
        idx = int(data.get("index", 0))
        if event == "message_start":
            self._out.model = ""
            self._merge(_read_response("anthropic", as_map(data.get("message"))))
        elif event == "content_block_start":
            blk = as_map(data.get("content_block"))
            opened = _content([blk])
            self._out.assistant_text += opened.text
            self._out.reasoning_text += opened.reasoning
            for seen in opened.calls:
                c = self._pending_call(idx, blk.get("id") or f"toolu_{idx}")
                c["name"] = seen["name"]
                c["done"] = seen["arguments"] or None
        elif event == "content_block_delta":
            self._out.assistant_text += _str(delta.get("text"))
            self._out.reasoning_text += _str(delta.get("thinking"))
            if idx in self._calls and delta.get("partial_json"):
                self._calls[idx]["done"] = None
                self._calls[idx]["parts"].append(str(delta["partial_json"]))
        elif event == "message_delta":
            self._out.finish_reason = str(delta.get("stop_reason") or self._out.finish_reason)
            self._out.usage.update(read_usage(data.get("usage")))


def sse_block(data: Mapping[str, Any], event: str | None = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {json.dumps(data, ensure_ascii=False)}\n\n"


def anthropic_text_block(index: int, text: str) -> list[dict[str, Any]]:
    block = {"type": "text", "text": ""}
    delta = {"type": "text_delta", "text": text}
    return [
        {"type": "content_block_start", "index": index, "content_block": block},
        {"type": "content_block_delta", "index": index, "delta": delta},
        {"type": "content_block_stop", "index": index},
    ]

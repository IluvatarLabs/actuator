"""Clean-room 4-dialect wire parser, normalizer, and streaming assembler.

Supports ``openai_chat``, ``openai_responses``, ``anthropic``, and ``google``
(both ``alt=sse`` SSE streams and non-SSE multi-chunk JSON array streams).
Pure Python stdlib at import time; delegates reasoning-block parsing to
:mod:`actuator.text.thinking`.
"""

from __future__ import annotations

import codecs
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from actuator.text.thinking import THINK_CLOSE_MARKERS, THINK_OPEN_MARKERS, split_thinking

__all__ = [
    "MAX_CAPTURE_BYTES",
    "DialectName",
    "ParsedRequest",
    "ParsedResponse",
    "StreamAssembler",
    "apply_vllm_token_id_injection",
    "build_synthetic_sse",
    "create_stream_assembler",
    "detect_dialect",
    "extract_google_model",
    "parse_request",
    "parse_response",
    "render_turn_tokens",
]

DialectName = Literal["openai_chat", "openai_responses", "anthropic", "google", "other"]
MAX_CAPTURE_BYTES: int = 4 * 1024 * 1024

_GOOGLE_MODEL_PATH_RE = re.compile(
    r"^/v1beta/models/([a-zA-Z0-9._-]+):(generateContent|streamGenerateContent)$"
)
_OPEN_THINK = THINK_OPEN_MARKERS[0]
_CLOSE_THINK = THINK_CLOSE_MARKERS[0]


@dataclass
class ParsedRequest:
    dialect: DialectName
    model: str = ""
    stream: bool = False
    messages: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    body: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedResponse:
    dialect: DialectName
    model: str = ""
    assistant_text: str = ""
    reasoning_text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    prompt_token_ids: list[int] | None = None
    completion_token_ids: list[int] | None = None
    logprobs: Any = None
    body: dict[str, Any] = field(default_factory=dict)
    truncated: bool = False
    chunk_count: int = 0


def detect_dialect(path: str) -> DialectName:
    cleaned = str(path or "").split("?", 1)[0]
    if cleaned in ("/v1/chat/completions", "/v1/completions"):
        return "openai_chat"
    if cleaned == "/v1/responses":
        return "openai_responses"
    if cleaned == "/v1/messages":
        return "anthropic"
    return "google" if _GOOGLE_MODEL_PATH_RE.fullmatch(cleaned) else "other"


def extract_google_model(path: str) -> tuple[str, bool]:
    match = _GOOGLE_MODEL_PATH_RE.fullmatch(str(path or "").split("?", 1)[0])
    return (match.group(1), match.group(2) == "streamGenerateContent") if match else ("", False)


def _int_list_or_none(value: Any) -> list[int] | None:
    if (
        not isinstance(value, list)
        or not value
        or any(isinstance(x, bool) or not isinstance(x, int) for x in value)
    ):
        return None
    return list(value)


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return int(value) if isinstance(value, float) and value.is_integer() else None


def _text_from_parts(content: Any) -> tuple[str, str]:
    if isinstance(content, str):
        return content, ""
    if not isinstance(content, list):
        return "", ""
    texts = []
    reasonings = []
    for item in content:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, Mapping):
            itype = str(item.get("type") or "").lower()
            if itype in ("thinking", "reasoning"):
                rval = item.get("thinking") or item.get("text") or item.get("summary")
                if isinstance(rval, str) and rval:
                    reasonings.append(rval)
                else:
                    if isinstance(rval, list):
                        sub_t = _text_from_parts(rval)[0]
                        if sub_t:
                            reasonings.append(sub_t)
            elif itype in ("text", "input_text", "output_text", ""):
                if isinstance(item.get("text"), str):
                    texts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    texts.append(str(item["content"]))
    return "".join(texts), "".join(reasonings)


def _normalize_tool_arguments(raw: Any) -> Any:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped:
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, Mapping):
                    return dict(parsed)
            except ValueError:
                pass
        return raw
    return {}


def _norm_openai_tool_call(tc: Mapping[str, Any], idx: int) -> dict[str, Any]:
    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
    return {
        "id": str(tc.get("id") or f"call_{idx}"),
        "name": str(fn.get("name") or ""),
        "arguments": _normalize_tool_arguments(fn.get("arguments", {})),
    }


def _apply_raw_content_policy(
    assistant_text: str, reasoning_text: str, *, use_raw_content: bool
) -> tuple[str, str]:
    """Optionally inline or extract reasoning blocks via :mod:`actuator.text.thinking`."""
    if use_raw_content:
        if reasoning_text and _OPEN_THINK not in assistant_text:
            block = f"{_OPEN_THINK}\n{reasoning_text}\n{_CLOSE_THINK}"
            return (f"{block}\n{assistant_text}" if assistant_text else block), reasoning_text
        return assistant_text, reasoning_text
    if not reasoning_text and _OPEN_THINK in assistant_text:
        extracted, _, _ = split_thinking(assistant_text)
        if extracted:
            return assistant_text, extracted
    return assistant_text, reasoning_text


def _extract_tools(body: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [dict(t) for t in body.get("tools", []) if isinstance(t, Mapping)]


def _parse_openai_chat_request(body: Mapping[str, Any]) -> ParsedRequest:
    messages: list[dict[str, Any]] = []
    raw_messages = body.get("messages")
    if isinstance(raw_messages, list):
        for msg in raw_messages:
            if not isinstance(msg, Mapping):
                continue
            text, reasoning = _text_from_parts(msg.get("content"))
            er = msg.get("reasoning_content") or msg.get("reasoning")
            if isinstance(er, str) and er and not reasoning:
                reasoning = er
            entry: dict[str, Any] = {
                "role": str(msg.get("role") or "user").lower(),
                "content": text,
            }
            if reasoning:
                entry["reasoning_content"] = reasoning
            if msg.get("tool_call_id"):
                entry["tool_call_id"] = str(msg["tool_call_id"])
            if msg.get("name"):
                entry["name"] = str(msg["name"])
            raw_tcs = msg.get("tool_calls")
            if isinstance(raw_tcs, list):
                norm = [
                    _norm_openai_tool_call(tc, i)
                    for i, tc in enumerate(raw_tcs)
                    if isinstance(tc, Mapping)
                ]
                if norm:
                    entry["tool_calls"] = norm
            messages.append(entry)
    elif "prompt" in body:
        prompt = body.get("prompt")
        if isinstance(prompt, str):
            messages.append({"role": "user", "content": prompt})
        elif isinstance(prompt, list):
            messages.append({"role": "user", "content": "\n".join(str(x) for x in prompt)})
    return ParsedRequest(
        "openai_chat",
        str(body.get("model") or ""),
        bool(body.get("stream", False)),
        messages,
        _extract_tools(body),
        dict(body),
    )


def _parse_openai_responses_request(body: Mapping[str, Any]) -> ParsedRequest:
    messages: list[dict[str, Any]] = []
    inst = body.get("instructions")
    if isinstance(inst, str) and inst:
        messages.append({"role": "system", "content": inst})
    raw_in = body.get("input")
    if isinstance(raw_in, str):
        messages.append({"role": "user", "content": raw_in})
    elif isinstance(raw_in, list):
        for item in raw_in:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, Mapping):
                continue
            itype = str(item.get("type") or "").lower()
            if itype == "function_call":
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": str(item.get("call_id") or item.get("id") or ""),
                                "name": str(item.get("name") or ""),
                                "arguments": _normalize_tool_arguments(item.get("arguments", {})),
                            }
                        ],
                    }
                )
            elif itype == "function_call_output":
                ov = item.get("output")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(item.get("call_id") or ""),
                        "content": ov
                        if isinstance(ov, str)
                        else json.dumps(ov, ensure_ascii=False),
                    }
                )
            else:
                text, reasoning = _text_from_parts(item.get("content"))
                entry: dict[str, Any] = {
                    "role": str(item.get("role") or "user").lower(),
                    "content": text,
                }
                if reasoning:
                    entry["reasoning_content"] = reasoning
                messages.append(entry)
    return ParsedRequest(
        "openai_responses",
        str(body.get("model") or ""),
        bool(body.get("stream", False)),
        messages,
        _extract_tools(body),
        dict(body),
    )


def _parse_anthropic_request(body: Mapping[str, Any]) -> ParsedRequest:
    messages: list[dict[str, Any]] = []
    system = body.get("system")
    if isinstance(system, str) and system:
        messages.append({"role": "system", "content": system})
    else:
        if isinstance(system, list):
            sys_t = _text_from_parts(system)[0]
            if sys_t:
                messages.append({"role": "system", "content": sys_t})
    for msg in body.get("messages") if isinstance(body.get("messages"), list) else ():
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "user").lower()
        content = msg.get("content")
        if isinstance(content, str) or not isinstance(content, list):
            messages.append({"role": role, "content": content if isinstance(content, str) else ""})
            continue
        texts = []
        reasonings = []
        tool_calls = []
        tool_results = []
        for idx, blk in enumerate(content):
            if isinstance(blk, str):
                texts.append(blk)
            elif isinstance(blk, Mapping):
                bt = str(blk.get("type") or "").lower()
                if bt == "text":
                    texts.append(str(blk.get("text") or ""))
                elif bt == "thinking":
                    reasonings.append(str(blk.get("thinking") or blk.get("text") or ""))
                elif bt == "tool_use":
                    tool_calls.append(
                        {
                            "id": str(blk.get("id") or f"toolu_{idx}"),
                            "name": str(blk.get("name") or ""),
                            "arguments": _normalize_tool_arguments(blk.get("input", {})),
                        }
                    )
                elif bt == "tool_result":
                    tool_results.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(blk.get("tool_use_id") or ""),
                            "content": _text_from_parts(blk.get("content"))[0],
                        }
                    )
        if texts or reasonings or tool_calls or not tool_results:
            entry: dict[str, Any] = {"role": role, "content": "".join(texts)}
            if reasonings:
                entry["reasoning_content"] = "".join(reasonings)
            if tool_calls:
                entry["tool_calls"] = tool_calls
            messages.append(entry)
        messages.extend(tool_results)
    return ParsedRequest(
        "anthropic",
        str(body.get("model") or ""),
        bool(body.get("stream", False)),
        messages,
        _extract_tools(body),
        dict(body),
    )


def _parse_google_request(path: str, body: Mapping[str, Any]) -> ParsedRequest:
    model, is_stream = extract_google_model(path)
    messages: list[dict[str, Any]] = []
    sys_inst = body.get("systemInstruction") or body.get("system_instruction")
    if isinstance(sys_inst, Mapping):
        sp = sys_inst.get("parts")
        if isinstance(sp, list):
            sys_text = "".join(
                str(p.get("text") or "")
                for p in sp
                if isinstance(p, Mapping) and isinstance(p.get("text"), str)
            )
            if sys_text:
                messages.append({"role": "system", "content": sys_text})
    for item in body.get("contents") if isinstance(body.get("contents"), list) else ():
        if not isinstance(item, Mapping):
            continue
        parts = item.get("parts")
        if not isinstance(parts, list):
            continue
        raw_role = str(item.get("role") or "user").lower()
        role = "assistant" if raw_role == "model" else raw_role
        texts = []
        reasonings = []
        tool_calls = []
        tool_results = []
        for idx, part in enumerate(parts):
            if not isinstance(part, Mapping):
                continue
            if isinstance(part.get("text"), str):
                (reasonings if part.get("thought") is True else texts).append(part["text"])
            fc = part.get("functionCall")
            if isinstance(fc, Mapping):
                tool_calls.append(
                    {
                        "id": str(fc.get("id") or f"call_{idx}"),
                        "name": str(fc.get("name") or ""),
                        "arguments": _normalize_tool_arguments(fc.get("args", {})),
                    }
                )
            fr = part.get("functionResponse")
            if isinstance(fr, Mapping):
                ro = fr.get("response")
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(fr.get("id") or fr.get("name") or ""),
                        "name": str(fr.get("name") or ""),
                        "content": ro
                        if isinstance(ro, str)
                        else json.dumps(ro, ensure_ascii=False),
                    }
                )
        if texts or reasonings or tool_calls or not tool_results:
            entry: dict[str, Any] = {"role": role, "content": "".join(texts)}
            if reasonings:
                entry["reasoning_content"] = "".join(reasonings)
            if tool_calls:
                entry["tool_calls"] = tool_calls
            messages.append(entry)
        messages.extend(tool_results)
    return ParsedRequest(
        "google",
        model or str(body.get("model") or ""),
        is_stream,
        messages,
        _extract_tools(body),
        dict(body),
    )


def parse_request(path: str, body: Mapping[str, Any] | None) -> ParsedRequest:
    """Parse an inference request payload for any of the 4 supported dialects."""
    dialect = detect_dialect(path)
    payload = body if isinstance(body, Mapping) else {}
    if dialect == "openai_chat":
        return _parse_openai_chat_request(payload)
    if dialect == "openai_responses":
        return _parse_openai_responses_request(payload)
    if dialect == "anthropic":
        return _parse_anthropic_request(payload)
    if dialect == "google":
        return _parse_google_request(path, payload)
    return ParsedRequest(
        "other",
        str(payload.get("model") or ""),
        bool(payload.get("stream", False)),
        body=dict(payload),
    )


def apply_vllm_token_id_injection(
    path: str, body: Mapping[str, Any]
) -> tuple[dict[str, Any], bool]:
    """Inject ``return_token_ids=True`` and ``logprobs=True`` for vLLM OpenAI-chat upstreams."""
    if detect_dialect(path) != "openai_chat":
        return dict(body), False
    updated = dict(body)
    changed = False
    for key in ("return_token_ids", "logprobs"):
        if key not in updated:
            updated[key], changed = True, True
    if updated.get("stream"):
        so = updated.get("stream_options")
        if not isinstance(so, Mapping):
            updated["stream_options"], changed = {"include_usage": True}, True
        elif not so.get("include_usage"):
            updated["stream_options"], changed = {**so, "include_usage": True}, True
    return updated, changed


def _extract_openai_usage(raw_usage: Any) -> dict[str, int]:
    if not isinstance(raw_usage, Mapping):
        return {}
    out = {
        dst: val
        for src, dst in (
            ("prompt_tokens", "prompt_tokens"),
            ("input_tokens", "prompt_tokens"),
            ("completion_tokens", "completion_tokens"),
            ("output_tokens", "completion_tokens"),
            ("total_tokens", "total_tokens"),
        )
        if (val := _coerce_int(raw_usage.get(src))) is not None
    }
    details = raw_usage.get("completion_tokens_details") or raw_usage.get("output_tokens_details")
    if isinstance(details, Mapping):
        rt = _coerce_int(details.get("reasoning_tokens"))
        if rt is not None:
            out["reasoning_tokens"] = rt
    return out


def _parse_openai_chat_response(
    body: Mapping[str, Any], *, use_raw_content: bool = False
) -> ParsedResponse:
    prompt_tids = _int_list_or_none(body.get("prompt_token_ids"))
    comp_tids = _int_list_or_none(body.get("completion_token_ids") or body.get("token_ids"))
    logprobs = body.get("logprobs")
    assistant_text = ""
    reasoning_text = ""
    finish_reason = ""
    tool_calls = []
    choices = body.get("choices")
    if (isinstance(choices, list)) and (choices):
        first = choices[0]
        if isinstance(first, Mapping):
            finish_reason = str(first.get("finish_reason") or "")
            prompt_tids = prompt_tids or _int_list_or_none(first.get("prompt_token_ids"))
            comp_tids = comp_tids or _int_list_or_none(
                first.get("token_ids") or first.get("completion_token_ids")
            )
            logprobs = (
                first.get("logprobs")
                if (logprobs is None and first.get("logprobs") is not None)
                else logprobs
            )
            msg = first.get("message")
            if isinstance(msg, Mapping):
                assistant_text, reasoning_text = _text_from_parts(msg.get("content"))
                rr = msg.get("reasoning_content") or msg.get("reasoning")
                if isinstance(rr, str) and rr:
                    reasoning_text = rr
                tcs = msg.get("tool_calls")
                if isinstance(tcs, list):
                    tool_calls = [
                        _norm_openai_tool_call(tc, i)
                        for i, tc in enumerate(tcs)
                        if isinstance(tc, Mapping)
                    ]
            elif isinstance(first.get("text"), str):
                assistant_text = first["text"]
    assistant_text, reasoning_text = _apply_raw_content_policy(
        assistant_text, reasoning_text, use_raw_content=use_raw_content
    )
    return ParsedResponse(
        "openai_chat",
        str(body.get("model") or ""),
        assistant_text,
        reasoning_text,
        tool_calls,
        finish_reason,
        _extract_openai_usage(body.get("usage")),
        prompt_tids,
        comp_tids,
        logprobs,
        dict(body),
    )


def _parse_openai_responses_response(
    body: Mapping[str, Any], *, use_raw_content: bool = False
) -> ParsedResponse:
    texts = []
    reasonings = []
    tool_calls = []
    for idx, item in enumerate(body.get("output") if isinstance(body.get("output"), list) else ()):
        if not isinstance(item, Mapping):
            continue
        itype = str(item.get("type") or "").lower()
        if itype == "message":
            t, r = _text_from_parts(item.get("content"))
            if t:
                texts.append(t)
            if r:
                reasonings.append(r)
        elif itype == "reasoning":
            for k in ("summary", "content"):
                val = item.get(k)
                if isinstance(val, str) and val:
                    reasonings.append(val)
                else:
                    if isinstance(val, list):
                        rt = _text_from_parts(val)[0]
                        if rt:
                            reasonings.append(rt)
        elif itype == "function_call":
            tool_calls.append(
                {
                    "id": str(item.get("call_id") or item.get("id") or f"call_{idx}"),
                    "name": str(item.get("name") or ""),
                    "arguments": _normalize_tool_arguments(item.get("arguments", {})),
                }
            )
    if not texts and isinstance(body.get("output_text"), str):
        texts.append(body["output_text"])
    status = str(body.get("status") or "")
    finish = (
        "tool_calls"
        if tool_calls
        else ("stop" if status == "completed" else ("length" if status == "incomplete" else status))
    )
    at, rt_text = _apply_raw_content_policy(
        "".join(texts), "".join(reasonings), use_raw_content=use_raw_content
    )
    return ParsedResponse(
        "openai_responses",
        str(body.get("model") or ""),
        at,
        rt_text,
        tool_calls,
        finish,
        _extract_openai_usage(body.get("usage")),
        _int_list_or_none(body.get("prompt_token_ids")),
        _int_list_or_none(body.get("completion_token_ids") or body.get("token_ids")),
        body.get("logprobs"),
        dict(body),
    )


def _parse_anthropic_response(
    body: Mapping[str, Any], *, use_raw_content: bool = False
) -> ParsedResponse:
    texts = []
    reasonings = []
    tool_calls = []
    for idx, blk in enumerate(body.get("content") if isinstance(body.get("content"), list) else ()):
        if not isinstance(blk, Mapping):
            continue
        bt = str(blk.get("type") or "").lower()
        if bt == "text":
            texts.append(str(blk.get("text") or ""))
        elif bt == "thinking":
            reasonings.append(str(blk.get("thinking") or blk.get("text") or ""))
        elif bt == "tool_use":
            tool_calls.append(
                {
                    "id": str(blk.get("id") or f"toolu_{idx}"),
                    "name": str(blk.get("name") or ""),
                    "arguments": _normalize_tool_arguments(blk.get("input", {})),
                }
            )
    usage: dict[str, int] = {}
    ru = body.get("usage")
    if isinstance(ru, Mapping):
        inp = _coerce_int(ru.get("input_tokens"))
        out = _coerce_int(ru.get("output_tokens"))
        if inp is not None:
            usage["prompt_tokens"] = inp
        if out is not None:
            usage["completion_tokens"] = out
        if inp is not None and out is not None:
            usage["total_tokens"] = inp + out
        for k in ("cache_read_input_tokens", "cache_creation_input_tokens"):
            v = _coerce_int(ru.get(k))
            if v is not None:
                usage[k] = v
    at, rt = _apply_raw_content_policy(
        "".join(texts), "".join(reasonings), use_raw_content=use_raw_content
    )
    return ParsedResponse(
        "anthropic",
        str(body.get("model") or ""),
        at,
        rt,
        tool_calls,
        str(body.get("stop_reason") or ""),
        usage,
        _int_list_or_none(body.get("prompt_token_ids")),
        _int_list_or_none(body.get("completion_token_ids") or body.get("token_ids")),
        body.get("logprobs"),
        dict(body),
    )


def _parse_google_response(
    body: Mapping[str, Any], *, model: str = "", use_raw_content: bool = False
) -> ParsedResponse:
    texts = []
    reasonings = []
    tool_calls = []
    finish_reason = ""
    logprobs = None
    cands = body.get("candidates")
    if (isinstance(cands, list)) and (cands):
        first = cands[0]
        if isinstance(first, Mapping):
            finish_reason = str(first.get("finishReason") or "")
            logprobs = first.get("logprobsResult")
            content = first.get("content")
            parts = content.get("parts") if isinstance(content, Mapping) else None
            for idx, part in enumerate(parts if isinstance(parts, list) else ()):
                if not isinstance(part, Mapping):
                    continue
                if isinstance(part.get("text"), str):
                    (reasonings if part.get("thought") is True else texts).append(part["text"])
                fc = part.get("functionCall")
                if isinstance(fc, Mapping):
                    tool_calls.append(
                        {
                            "id": str(fc.get("id") or f"call_{idx}"),
                            "name": str(fc.get("name") or ""),
                            "arguments": _normalize_tool_arguments(fc.get("args", {})),
                        }
                    )
    usage = (
        {
            dst: v
            for src, dst in (
                ("promptTokenCount", "prompt_tokens"),
                ("candidatesTokenCount", "completion_tokens"),
                ("totalTokenCount", "total_tokens"),
                ("thoughtsTokenCount", "reasoning_tokens"),
            )
            if (v := _coerce_int(ru.get(src))) is not None
        }
        if isinstance(ru := body.get("usageMetadata"), Mapping)
        else {}
    )
    at, rt = _apply_raw_content_policy(
        "".join(texts), "".join(reasonings), use_raw_content=use_raw_content
    )
    return ParsedResponse(
        "google",
        str(body.get("modelVersion") or model or ""),
        at,
        rt,
        tool_calls,
        finish_reason,
        usage,
        logprobs=logprobs,
        body=dict(body),
    )


def parse_response(
    dialect: DialectName,
    body: Mapping[str, Any] | None,
    *,
    model: str = "",
    use_raw_content: bool = False,
) -> ParsedResponse:
    """Parse a non-streaming inference response body for any supported dialect."""
    payload: Mapping[str, Any] = body if isinstance(body, Mapping) else {}
    if dialect == "openai_chat":
        return _parse_openai_chat_response(payload, use_raw_content=use_raw_content)
    if dialect == "openai_responses":
        return _parse_openai_responses_response(payload, use_raw_content=use_raw_content)
    if dialect == "anthropic":
        return _parse_anthropic_response(payload, use_raw_content=use_raw_content)
    if dialect == "google":
        return _parse_google_response(payload, model=model, use_raw_content=use_raw_content)
    return ParsedResponse(dialect=dialect, model=model, body=dict(payload))


class _IncrementalLineReader:
    def __init__(self, *, max_capture_bytes: int = MAX_CAPTURE_BYTES) -> None:
        self.max_capture_bytes = max(1, int(max_capture_bytes))
        self.bytes_seen = 0
        self.truncated = False
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""

    def feed(self, chunk: bytes) -> list[str]:
        if not chunk:
            return []
        if self.truncated:
            self.bytes_seen += len(chunk)
            return []
        rem = self.max_capture_bytes - self.bytes_seen
        self.bytes_seen += len(chunk)
        if len(chunk) > rem:
            chunk = chunk[:rem]
            self.truncated = True
        decoded = self._decoder.decode(chunk, final=False)
        if decoded:
            self._buf += decoded
            return self._drain(final=False)
        return []

    def finish(self) -> list[str]:
        tail = self._decoder.decode(b"", final=True)
        if tail:
            self._buf += tail
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> list[str]:
        lines: list[str] = []
        while "\n" in self._buf:
            raw_line, self._buf = self._buf.split("\n", 1)
            lines.append(raw_line.removesuffix("\r"))
        if final and self._buf:
            lines.append(self._buf.rstrip("\r"))
            self._buf = ""
        return lines


class StreamAssembler:
    """Incremental byte-level stream assembler across all 4 wire dialects."""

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
        self.dialect = dialect
        self.model = model
        self.use_raw_content = bool(use_raw_content)
        self.max_capture_bytes = max(1, int(max_capture_bytes))
        self.content_type = (content_type or "").lower()
        self._finished = False
        self._text_parts: list[str] = []
        self._reasoning_parts: list[str] = []
        self._finish_reason = ""
        self._usage = {}
        self._chunk_count = 0
        self._prompt_token_ids: list[int] | None = None
        self._completion_token_ids: list[int] = []
        self._logprob_items: list[Any] = []
        self._raw_logprobs: Any = None
        self._line_reader = _IncrementalLineReader(max_capture_bytes=self.max_capture_bytes)
        self._sse_event_name: str | None = None
        self._sse_data_lines: list[str] = []
        self._openai_calls: dict[int, dict[str, Any]] = {}
        self._responses_calls: dict[str, dict[str, Any]] = {}
        self._responses_completed: dict[str, Any] | None = None
        self._anthropic_blocks: dict[int, dict[str, Any]] = {}
        self._google_tool_calls: list[dict[str, Any]] = []
        self._google_mode: Literal["unknown", "sse", "json_array"] = (
            "sse"
            if (is_sse_hint is True or "text/event-stream" in self.content_type)
            else ("json_array" if is_sse_hint is False else "unknown")
        )
        self._json_decoder_utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._json_decoder = json.JSONDecoder()
        self._json_buf = ""
        self._json_in_array = False
        self._json_bytes_seen = 0
        self._json_truncated = False
        self._google_probe_buf = bytearray()

    @property
    def truncated(self) -> bool:
        return (
            self._json_truncated
            if (self.dialect == "google" and self._google_mode == "json_array")
            else self._line_reader.truncated
        )

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        if self.dialect == "google":
            if self._google_mode == "unknown":
                self._google_probe_buf.extend(chunk)
                if not self._try_resolve_google_mode(final=False):
                    return
                chunk = bytes(self._google_probe_buf)
                self._google_probe_buf.clear()
            if self._google_mode == "json_array":
                self._feed_google_json_array(chunk)
                return
        for line in self._line_reader.feed(chunk):
            self._handle_sse_line(line)

    def finish(self) -> ParsedResponse:
        if not self._finished:
            self._finished = True
            if (
                self.dialect == "google"
                and self._google_mode == "unknown"
                and self._google_probe_buf
            ):
                self._try_resolve_google_mode(final=True)
                buffered = bytes(self._google_probe_buf)
                self._google_probe_buf.clear()
                if self._google_mode == "json_array":
                    self._feed_google_json_array(buffered)
                else:
                    for line in self._line_reader.feed(buffered):
                        self._handle_sse_line(line)
            if self.dialect == "google" and self._google_mode == "json_array":
                tail = self._json_decoder_utf8.decode(b"", final=True)
                if tail:
                    self._json_buf += tail
                self._drain_google_json_objects()
            else:
                for line in self._line_reader.finish():
                    self._handle_sse_line(line)
                self._flush_sse_event()
        return self._build_result()

    def _handle_sse_line(self, line: str) -> None:
        if not line:
            self._flush_sse_event()
        elif line.startswith("event:"):
            self._sse_event_name = line[6:].strip()
        elif line.startswith("data:"):
            self._sse_data_lines.append(line[5:].removeprefix(" "))

    def _flush_sse_event(self) -> None:
        if not self._sse_data_lines:
            self._sse_event_name = None
            return
        payload = "\n".join(self._sse_data_lines).strip()
        ev = self._sse_event_name
        self._sse_data_lines = []
        self._sse_event_name = None
        if not payload or payload == "[DONE]":
            return
        try:
            obj = json.loads(payload)
        except ValueError:
            return
        if not isinstance(obj, Mapping):
            return
        self._chunk_count += 1
        if self.dialect == "openai_chat":
            self._consume_openai_chat_chunk(obj)
        elif self.dialect == "openai_responses":
            self._consume_openai_responses_event(ev, obj)
        elif self.dialect == "anthropic":
            self._consume_anthropic_event(ev, obj)
        elif self.dialect == "google":
            self._consume_google_chunk(obj)

    def _consume_openai_chat_chunk(self, chunk: Mapping[str, Any]) -> None:
        if chunk.get("model") and not self.model:
            self.model = str(chunk["model"])
        self._prompt_token_ids = self._prompt_token_ids or _int_list_or_none(
            chunk.get("prompt_token_ids")
        )
        top_tids = _int_list_or_none(chunk.get("completion_token_ids") or chunk.get("token_ids"))
        if top_tids:
            self._completion_token_ids.extend(top_tids)
        if chunk.get("usage"):
            self._usage.update(_extract_openai_usage(chunk["usage"]))
        choices = chunk.get("choices")
        if (not isinstance(choices, list)) or (not choices):
            return
        first = choices[0]
        if not isinstance(first, Mapping):
            return
        self._prompt_token_ids = self._prompt_token_ids or _int_list_or_none(
            first.get("prompt_token_ids")
        )
        ch_tids = _int_list_or_none(first.get("token_ids") or first.get("completion_token_ids"))
        if ch_tids:
            self._completion_token_ids.extend(ch_tids)
        lp = first.get("logprobs")
        if isinstance(lp, Mapping):
            clp = lp.get("content")
            if isinstance(clp, list):
                self._logprob_items.extend(clp)
            else:
                self._raw_logprobs = dict(lp)
        if first.get("finish_reason") is not None:
            self._finish_reason = str(first["finish_reason"])
        delta = first.get("delta")
        if isinstance(delta, Mapping):
            if isinstance(delta.get("content"), str):
                self._text_parts.append(delta["content"])
            rd = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(rd, str):
                self._reasoning_parts.append(rd)
            for tc in delta.get("tool_calls") if isinstance(delta.get("tool_calls"), list) else ():
                if isinstance(tc, Mapping):
                    acc = self._openai_calls.setdefault(
                        int(tc.get("index", 0)), {"id": "", "name": "", "arguments_parts": []}
                    )
                    if tc.get("id"):
                        acc["id"] = str(tc["id"])
                    fn = tc.get("function")
                    if isinstance(fn, Mapping):
                        if fn.get("name"):
                            acc["name"] += str(fn["name"])
                        if fn.get("arguments") is not None:
                            acc["arguments_parts"].append(str(fn["arguments"]))
        elif isinstance(first.get("text"), str):
            self._text_parts.append(first["text"])

    def _consume_openai_responses_event(
        self, event_name: str | None, data: Mapping[str, Any]
    ) -> None:
        ev = str(data.get("type") or event_name or "")
        if (
            ev in ("response.created", "response.in_progress")
            and isinstance(r := data.get("response"), Mapping)
            and r.get("model")
        ):
            self.model = str(r["model"])
        elif ev == "response.output_text.delta" and isinstance(data.get("delta"), str):
            self._text_parts.append(data["delta"])
        elif ev in (
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
            "response.reasoning.delta",
        ) and isinstance(data.get("delta"), str):
            self._reasoning_parts.append(data["delta"])
        else:
            if (
                ev in ("response.output_item.added", "response.output_item.done")
                and isinstance(item := data.get("item"), Mapping)
                and str(item.get("type") or "") == "function_call"
            ):
                key = str(item.get("id") or data.get("output_index", len(self._responses_calls)))
                acc = self._responses_calls.setdefault(
                    key,
                    {
                        "id": str(item.get("call_id") or item.get("id") or key),
                        "name": "",
                        "arguments_parts": [],
                        "arguments_done": None,
                    },
                )
                if item.get("call_id"):
                    acc["id"] = str(item["call_id"])
                if item.get("name"):
                    acc["name"] = str(item["name"])
                if ev.endswith(".done") and item.get("arguments") is not None:
                    acc["arguments_done"] = item["arguments"]
            elif ev in (
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
            ):
                key = str(data.get("item_id") or data.get("output_index", "0"))
                acc = self._responses_calls.setdefault(
                    key, {"id": key, "name": "", "arguments_parts": [], "arguments_done": None}
                )
                if ev.endswith(".delta") and isinstance(data.get("delta"), str):
                    acc["arguments_parts"].append(data["delta"])
                elif ev.endswith(".done"):
                    if data.get("arguments") is not None:
                        acc["arguments_done"] = data["arguments"]
                    if data.get("name"):
                        acc["name"] = str(data["name"])
            else:
                if ev in ("response.completed", "response.incomplete", "response.failed"):
                    resp = data.get("response")
                    if isinstance(resp, Mapping):
                        self._responses_completed = dict(resp)
                        self.model = str(resp["model"]) if resp.get("model") else self.model
                        if resp.get("usage"):
                            self._usage.update(_extract_openai_usage(resp["usage"]))
                        self._prompt_token_ids = self._prompt_token_ids or _int_list_or_none(
                            resp.get("prompt_token_ids")
                        )
                        tids = _int_list_or_none(
                            resp.get("completion_token_ids") or resp.get("token_ids")
                        )
                        if (tids) and not self._completion_token_ids:
                            self._completion_token_ids.extend(tids)
                        if resp.get("logprobs") is not None and self._raw_logprobs is None:
                            self._raw_logprobs = resp.get("logprobs")
                        st = str(resp.get("status") or "")
                        self._finish_reason = (
                            "stop"
                            if st == "completed"
                            else ("length" if st == "incomplete" else st)
                        )

    def _consume_anthropic_event(self, event_name: str | None, data: Mapping[str, Any]) -> None:
        ev = str(data.get("type") or event_name or "")
        if ev == "message_start" and isinstance(msg := data.get("message"), Mapping):
            self.model = str(msg["model"]) if msg.get("model") else self.model
            ru = msg.get("usage")
            if isinstance(ru, Mapping):
                inp = _coerce_int(ru.get("input_tokens"))
                if inp is not None:
                    self._usage["prompt_tokens"] = inp
        else:
            if ev == "content_block_start" and isinstance(cb := data.get("content_block"), Mapping):
                idx = int(data.get("index", len(self._anthropic_blocks)))
                bt = str(cb.get("type") or "")
                if bt == "text":
                    init = str(cb.get("text") or "")
                    if init:
                        self._text_parts.append(init)
                    self._anthropic_blocks[idx] = {"type": "text"}
                elif bt == "thinking":
                    init = str(cb.get("thinking") or cb.get("text") or "")
                    if init:
                        self._reasoning_parts.append(init)
                    self._anthropic_blocks[idx] = {"type": "thinking"}
                elif bt == "tool_use":
                    si = cb.get("input")
                    self._anthropic_blocks[idx] = {
                        "type": "tool_use",
                        "id": str(cb.get("id") or f"toolu_{idx}"),
                        "name": str(cb.get("name") or ""),
                        "input_parts": [],
                        "seed_input": dict(si) if isinstance(si, Mapping) and si else None,
                    }
            else:
                if ev == "content_block_delta" and isinstance(delta := data.get("delta"), Mapping):
                    dt = str(delta.get("type") or "")
                    if dt == "text_delta":
                        self._text_parts.append(str(delta.get("text") or ""))
                    elif dt == "thinking_delta":
                        self._reasoning_parts.append(str(delta.get("thinking") or ""))
                    elif dt == "input_json_delta":
                        blk = self._anthropic_blocks.get(int(data.get("index", 0)))
                        if (blk) is not None and blk.get("type") == "tool_use":
                            blk["input_parts"].append(str(delta.get("partial_json") or ""))
                elif ev == "message_delta":
                    delta = data.get("delta")
                    if isinstance(delta, Mapping) and delta.get("stop_reason"):
                        self._finish_reason = str(delta["stop_reason"])
                    ru = data.get("usage")
                    if isinstance(ru, Mapping):
                        out = _coerce_int(ru.get("output_tokens"))
                        if out is not None:
                            self._usage["completion_tokens"] = out
                            if "prompt_tokens" in self._usage:
                                self._usage["total_tokens"] = self._usage["prompt_tokens"] + out

    def _try_resolve_google_mode(self, *, final: bool) -> bool:
        stripped = bytes(self._google_probe_buf).lstrip(b" \t\r\n")
        if not stripped:
            if final:
                self._google_mode = "json_array"
                return True
            return False
        if stripped.startswith((b"[", b"{")):
            self._google_mode = "json_array"
            return True
        if stripped.startswith((b":", b"data:", b"event:")):
            self._google_mode = "sse"
            return True
        if not final and (b"data:".startswith(stripped) or b"event:".startswith(stripped)):
            return False
        self._google_mode = "json_array"
        return True

    def _feed_google_json_array(self, chunk: bytes) -> None:
        if self._json_truncated:
            self._json_bytes_seen += len(chunk)
            return
        rem = self.max_capture_bytes - self._json_bytes_seen
        self._json_bytes_seen += len(chunk)
        if len(chunk) > rem:
            chunk = chunk[:rem]
            self._json_truncated = True
        decoded = self._json_decoder_utf8.decode(chunk, final=False)
        if decoded:
            self._json_buf += decoded
            self._drain_google_json_objects()

    def _drain_google_json_objects(self) -> None:
        pos = 0
        buf = self._json_buf
        length = len(self._json_buf)
        while pos < length:
            while pos < length and buf[pos] in (" \t\r\n," if self._json_in_array else " \t\r\n"):
                pos += 1
            if pos >= length:
                break
            if not self._json_in_array and buf[pos] == "[":
                self._json_in_array = True
                pos = pos + 1
                continue
            if self._json_in_array and buf[pos] == "]":
                self._json_in_array = False
                pos = pos + 1
                break
            if not self._json_in_array and buf[pos] != "{":
                pos = length
                break
            try:
                obj, end = self._json_decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                break
            if isinstance(obj, Mapping):
                self._chunk_count += 1
                self._consume_google_chunk(obj)
            pos = end
        if pos > 0:
            self._json_buf = buf[pos:]

    def _consume_google_chunk(self, chunk: Mapping[str, Any]) -> None:
        if chunk.get("modelVersion") and not self.model:
            self.model = str(chunk["modelVersion"])
        parsed = _parse_google_response(chunk, model=self.model, use_raw_content=False)
        if parsed.assistant_text:
            self._text_parts.append(parsed.assistant_text)
        if parsed.reasoning_text:
            self._reasoning_parts.append(parsed.reasoning_text)
        if parsed.tool_calls:
            self._google_tool_calls.extend(parsed.tool_calls)
        if parsed.finish_reason:
            self._finish_reason = parsed.finish_reason
        if parsed.usage:
            self._usage.update(parsed.usage)
        if parsed.logprobs is not None:
            self._raw_logprobs = parsed.logprobs

    def _assemble_tool_calls(self) -> list[dict[str, Any]]:
        if self.dialect == "openai_chat":
            return [
                {
                    "id": self._openai_calls[i]["id"] or f"call_{i}",
                    "name": self._openai_calls[i]["name"],
                    "arguments": _normalize_tool_arguments(
                        "".join(self._openai_calls[i]["arguments_parts"])
                    ),
                }
                for i in sorted(self._openai_calls)
            ]
        if self.dialect == "openai_responses":
            calls = [
                {
                    "id": a["id"] or f"call_{i}",
                    "name": a["name"],
                    "arguments": _normalize_tool_arguments(
                        a["arguments_done"]
                        if a["arguments_done"] is not None
                        else "".join(a["arguments_parts"])
                    ),
                }
                for i, a in enumerate(self._responses_calls.values())
            ]
            if self._responses_completed is not None:
                fb = _parse_openai_responses_response(
                    self._responses_completed, use_raw_content=False
                )
                if not self._text_parts and fb.assistant_text:
                    self._text_parts.append(fb.assistant_text)
                if not self._reasoning_parts and fb.reasoning_text:
                    self._reasoning_parts.append(fb.reasoning_text)
                if not calls and fb.tool_calls:
                    calls = fb.tool_calls
                if calls and self._finish_reason == "stop":
                    self._finish_reason = "tool_calls"
            return calls
        if self.dialect == "anthropic":
            return [
                {
                    "id": b["id"],
                    "name": b["name"],
                    "arguments": _normalize_tool_arguments(raw)
                    if (raw := "".join(b["input_parts"])).strip()
                    else (b.get("seed_input") or {}),
                }
                for i in sorted(self._anthropic_blocks)
                if (b := self._anthropic_blocks[i]).get("type") == "tool_use"
            ]
        return list(self._google_tool_calls) if self.dialect == "google" else []

    def _build_result(self) -> ParsedResponse:
        tool_calls = self._assemble_tool_calls()
        at, rt = _apply_raw_content_policy(
            "".join(self._text_parts),
            "".join(self._reasoning_parts),
            use_raw_content=self.use_raw_content,
        )
        logprobs = (
            {"content": list(self._logprob_items)} if self._logprob_items else self._raw_logprobs
        )
        body: dict[str, Any] = {
            "dialect": self.dialect,
            "model": self.model,
            "assistant_text": at,
            "finish_reason": self._finish_reason,
            "usage": dict(self._usage),
            "stream_chunks": self._chunk_count,
            "truncated": self.truncated,
            **({"reasoning_text": rt} if rt else {}),
            **({"tool_calls": tool_calls} if tool_calls else {}),
        }
        return ParsedResponse(
            self.dialect,
            self.model,
            at,
            rt,
            tool_calls,
            self._finish_reason,
            dict(self._usage),
            list(self._prompt_token_ids) if self._prompt_token_ids else None,
            list(self._completion_token_ids) if self._completion_token_ids else None,
            logprobs,
            body,
            self.truncated,
            self._chunk_count,
        )


def create_stream_assembler(
    dialect: DialectName,
    *,
    model: str = "",
    use_raw_content: bool = False,
    max_capture_bytes: int = MAX_CAPTURE_BYTES,
    content_type: str = "",
    is_sse_hint: bool | None = None,
) -> StreamAssembler:
    return StreamAssembler(
        dialect,
        model=model,
        use_raw_content=use_raw_content,
        max_capture_bytes=max_capture_bytes,
        content_type=content_type,
        is_sse_hint=is_sse_hint,
    )


def build_synthetic_sse(dialect: DialectName, response_body: Mapping[str, Any]) -> list[bytes]:
    """Build synthetic SSE frame bytes from a non-streaming response body for replay."""
    parsed = parse_response(dialect, response_body)
    if dialect == "openai_chat":
        delta = {
            "role": "assistant",
            "content": parsed.assistant_text,
            **({"reasoning_content": parsed.reasoning_text} if parsed.reasoning_text else {}),
        }
        chunk = {
            "id": str(response_body.get("id") or "chatcmpl-replay"),
            "object": "chat.completion.chunk",
            "model": parsed.model,
            "choices": [
                {"index": 0, "delta": delta, "finish_reason": parsed.finish_reason or "stop"}
            ],
        }
        return [f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode(), b"data: [DONE]\n\n"]
    if dialect == "openai_responses":
        return [
            (
                "event: response.output_text.delta\ndata: "
                f"{json.dumps({'type': 'response.output_text.delta', 'delta': parsed.assistant_text}, ensure_ascii=False)}"
                "\n\n"
            ).encode(),
            (
                "event: response.completed\ndata: "
                f"{json.dumps({'type': 'response.completed', 'response': dict(response_body)}, ensure_ascii=False)}"
                "\n\n"
            ).encode(),
        ]
    if dialect == "anthropic":
        events = [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "model": parsed.model,
                        "usage": {"input_tokens": parsed.usage.get("prompt_tokens", 0)},
                    },
                },
            ),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": parsed.assistant_text},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": parsed.finish_reason or "end_turn"},
                    "usage": {"output_tokens": parsed.usage.get("completion_tokens", 0)},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
        return [
            f"event: {ev}\ndata: {json.dumps(pl, ensure_ascii=False)}\n\n".encode()
            for ev, pl in events
        ]
    return [f"data: {json.dumps(dict(response_body), ensure_ascii=False)}\n\n".encode()]


def render_turn_tokens(
    messages: Sequence[Mapping[str, Any]], *, renderer_name: str, tokenizer: Any
) -> list[int] | None:
    """Optionally tokenize normalized messages via ``renderers`` when installed."""
    try:
        import renderers as renderers_mod
    except ImportError:
        return None
    get_renderer = getattr(renderers_mod, "get_renderer", None)
    if not callable(get_renderer):
        return None
    build_prompt = getattr(get_renderer(renderer_name, tokenizer), "build_generation_prompt", None)
    if not callable(build_prompt):
        return None
    to_ints = getattr(build_prompt(list(messages)), "to_ints", None)
    return [int(t) for t in to_ints()] if callable(to_ints) else None

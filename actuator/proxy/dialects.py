"""Clean-room 4-dialect wire parser, normalizer, and streaming assembler.

Supports:
1. ``openai_chat``: ``POST /v1/chat/completions`` (and ``/v1/completions``), SSE ``data: {...}``
   + ``[DONE]``.
2. ``openai_responses``: ``POST /v1/responses``, SSE ``event: response.*`` / ``output_text.delta``
   / ``response.completed``.
3. ``anthropic``: ``POST /v1/messages``, SSE ``message_start`` / ``content_block_*`` /
   ``message_delta`` / ``message_stop``.
4. ``google``: ``POST /v1beta/models/{model}:generateContent`` and ``:streamGenerateContent``
   (both ``alt=sse`` SSE streams and non-SSE multi-chunk JSON array streams via an incremental
   ``json.JSONDecoder().raw_decode`` scanner).

Pure Python stdlib at import time. Optional ``renderers`` integration is imported lazily only
when :func:`render_turn_tokens` is called.
"""

from __future__ import annotations

import codecs
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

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
"""Maximum captured response payload size (4 MiB) per turn before setting ``truncated=True``."""

_GOOGLE_MODEL_PATH_RE = re.compile(
    r"^/v1beta/models/([a-zA-Z0-9._-]+):(generateContent|streamGenerateContent)$"
)
_THINK_BLOCK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)


@dataclass
class ParsedRequest:
    """Normalized request fields extracted from any supported inference dialect."""

    dialect: DialectName
    model: str = ""
    stream: bool = False
    messages: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    body: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedResponse:
    """Normalized response fields extracted from a complete or streamed turn."""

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
    """Map a canonical HTTP request path to its wire dialect."""
    cleaned = str(path or "").split("?", 1)[0]
    if cleaned in ("/v1/chat/completions", "/v1/completions"):
        return "openai_chat"
    if cleaned == "/v1/responses":
        return "openai_responses"
    if cleaned == "/v1/messages":
        return "anthropic"
    if _GOOGLE_MODEL_PATH_RE.fullmatch(cleaned):
        return "google"
    return "other"


def extract_google_model(path: str) -> tuple[str, bool]:
    """Return ``(model, is_stream)`` for a Google ``/v1beta/models/...`` path."""
    cleaned = str(path or "").split("?", 1)[0]
    match = _GOOGLE_MODEL_PATH_RE.fullmatch(cleaned)
    if not match:
        return "", False
    return match.group(1), match.group(2) == "streamGenerateContent"


def _int_list_or_none(value: Any) -> list[int] | None:
    if not isinstance(value, list) or not value:
        return None
    out: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            return None
        out.append(item)
    return out


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _text_from_parts(content: Any) -> tuple[str, str]:
    """Extract ``(text, reasoning_text)`` from string or structured content blocks."""
    if isinstance(content, str):
        return content, ""
    if not isinstance(content, list):
        return "", ""
    texts: list[str] = []
    reasonings: list[str] = []
    for item in content:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, Mapping):
            itype = str(item.get("type") or "").lower()
            if itype in ("thinking", "reasoning"):
                rval = item.get("thinking") or item.get("text") or item.get("summary")
                if isinstance(rval, str) and rval:
                    reasonings.append(rval)
                elif isinstance(rval, list):
                    sub_t, _ = _text_from_parts(rval)
                    if sub_t:
                        reasonings.append(sub_t)
            elif itype in ("text", "input_text", "output_text", ""):
                tval = item.get("text")
                if isinstance(tval, str):
                    texts.append(tval)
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


def _apply_raw_content_policy(
    assistant_text: str,
    reasoning_text: str,
    *,
    use_raw_content: bool,
) -> tuple[str, str]:
    """Optionally preserve or inline ``reasoning_text`` as ``<think>...</think>``."""
    if use_raw_content:
        if reasoning_text and "<think>" not in assistant_text:
            if assistant_text:
                return f"<think>\n{reasoning_text}\n</think>\n{assistant_text}", reasoning_text
            return f"<think>\n{reasoning_text}\n</think>", reasoning_text
        return assistant_text, reasoning_text

    if not reasoning_text and "<think>" in assistant_text:
        thoughts = [m.group(1).strip() for m in _THINK_BLOCK_RE.finditer(assistant_text)]
        extracted = "\n".join(t for t in thoughts if t)
        if extracted:
            return assistant_text, extracted
    return assistant_text, reasoning_text


# ---------------------------------------------------------------------------
# Request Parsing & Optional vLLM Token-ID Injection
# ---------------------------------------------------------------------------


def _parse_openai_chat_request(body: Mapping[str, Any]) -> ParsedRequest:
    messages: list[dict[str, Any]] = []
    raw_messages = body.get("messages")
    if isinstance(raw_messages, list):
        for msg in raw_messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "user").lower()
            text, reasoning = _text_from_parts(msg.get("content"))
            extra_reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if isinstance(extra_reasoning, str) and extra_reasoning and not reasoning:
                reasoning = extra_reasoning
            entry: dict[str, Any] = {"role": role, "content": text}
            if reasoning:
                entry["reasoning_content"] = reasoning
            if msg.get("tool_call_id"):
                entry["tool_call_id"] = str(msg["tool_call_id"])
            if msg.get("name"):
                entry["name"] = str(msg["name"])
            raw_tcs = msg.get("tool_calls")
            if isinstance(raw_tcs, list) and raw_tcs:
                norm_tcs: list[dict[str, Any]] = []
                for idx, tc in enumerate(raw_tcs):
                    if not isinstance(tc, Mapping):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                    name = str(fn.get("name") or "")
                    norm_tcs.append(
                        {
                            "id": str(tc.get("id") or f"call_{idx}"),
                            "name": name,
                            "arguments": _normalize_tool_arguments(fn.get("arguments", {})),
                        }
                    )
                if norm_tcs:
                    entry["tool_calls"] = norm_tcs
            messages.append(entry)
    elif "prompt" in body:
        prompt = body.get("prompt")
        if isinstance(prompt, str):
            messages.append({"role": "user", "content": prompt})
        elif isinstance(prompt, list):
            messages.append({"role": "user", "content": "\n".join(str(x) for x in prompt)})

    tools = [dict(t) for t in body.get("tools", []) if isinstance(t, Mapping)]
    return ParsedRequest(
        dialect="openai_chat",
        model=str(body.get("model") or ""),
        stream=bool(body.get("stream", False)),
        messages=messages,
        tools=tools,
        body=dict(body),
    )


def _parse_openai_responses_request(body: Mapping[str, Any]) -> ParsedRequest:
    messages: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions:
        messages.append({"role": "system", "content": instructions})

    raw_input = body.get("input")
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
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
                out_val = item.get("output")
                out_text = (
                    out_val
                    if isinstance(out_val, str)
                    else json.dumps(out_val, ensure_ascii=False)
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(item.get("call_id") or ""),
                        "content": out_text,
                    }
                )
            else:
                role = str(item.get("role") or "user").lower()
                text, reasoning = _text_from_parts(item.get("content"))
                entry: dict[str, Any] = {"role": role, "content": text}
                if reasoning:
                    entry["reasoning_content"] = reasoning
                messages.append(entry)

    tools = [dict(t) for t in body.get("tools", []) if isinstance(t, Mapping)]
    return ParsedRequest(
        dialect="openai_responses",
        model=str(body.get("model") or ""),
        stream=bool(body.get("stream", False)),
        messages=messages,
        tools=tools,
        body=dict(body),
    )


def _parse_anthropic_request(body: Mapping[str, Any]) -> ParsedRequest:
    messages: list[dict[str, Any]] = []
    system = body.get("system")
    if isinstance(system, str) and system:
        messages.append({"role": "system", "content": system})
    elif isinstance(system, list):
        sys_text, _ = _text_from_parts(system)
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    raw_messages = body.get("messages")
    if isinstance(raw_messages, list):
        for msg in raw_messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "user").lower()
            content = msg.get("content")
            if isinstance(content, str):
                messages.append({"role": role, "content": content})
                continue
            if not isinstance(content, list):
                messages.append({"role": role, "content": ""})
                continue

            texts: list[str] = []
            reasonings: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            tool_results: list[dict[str, Any]] = []
            for idx, block in enumerate(content):
                if isinstance(block, str):
                    texts.append(block)
                    continue
                if not isinstance(block, Mapping):
                    continue
                btype = str(block.get("type") or "").lower()
                if btype == "text":
                    texts.append(str(block.get("text") or ""))
                elif btype == "thinking":
                    reasonings.append(str(block.get("thinking") or block.get("text") or ""))
                elif btype == "tool_use":
                    tool_calls.append(
                        {
                            "id": str(block.get("id") or f"toolu_{idx}"),
                            "name": str(block.get("name") or ""),
                            "arguments": _normalize_tool_arguments(block.get("input", {})),
                        }
                    )
                elif btype == "tool_result":
                    r_text, _ = _text_from_parts(block.get("content"))
                    tool_results.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(block.get("tool_use_id") or ""),
                            "content": r_text,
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

    tools = [dict(t) for t in body.get("tools", []) if isinstance(t, Mapping)]
    return ParsedRequest(
        dialect="anthropic",
        model=str(body.get("model") or ""),
        stream=bool(body.get("stream", False)),
        messages=messages,
        tools=tools,
        body=dict(body),
    )


def _parse_google_request(path: str, body: Mapping[str, Any]) -> ParsedRequest:
    model, is_stream = extract_google_model(path)
    messages: list[dict[str, Any]] = []

    sys_inst = body.get("systemInstruction") or body.get("system_instruction")
    if isinstance(sys_inst, Mapping):
        sys_parts = sys_inst.get("parts")
        if isinstance(sys_parts, list):
            sys_text = "".join(
                str(p.get("text") or "")
                for p in sys_parts
                if isinstance(p, Mapping) and isinstance(p.get("text"), str)
            )
            if sys_text:
                messages.append({"role": "system", "content": sys_text})

    raw_contents = body.get("contents")
    if isinstance(raw_contents, list):
        for item in raw_contents:
            if not isinstance(item, Mapping):
                continue
            raw_role = str(item.get("role") or "user").lower()
            role = "assistant" if raw_role == "model" else raw_role
            parts = item.get("parts")
            if not isinstance(parts, list):
                continue
            texts: list[str] = []
            reasonings: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            tool_results: list[dict[str, Any]] = []
            for idx, part in enumerate(parts):
                if not isinstance(part, Mapping):
                    continue
                if isinstance(part.get("text"), str):
                    if part.get("thought") is True:
                        reasonings.append(part["text"])
                    else:
                        texts.append(part["text"])
                if isinstance(part.get("functionCall"), Mapping):
                    fc = part["functionCall"]
                    tool_calls.append(
                        {
                            "id": str(fc.get("id") or f"call_{idx}"),
                            "name": str(fc.get("name") or ""),
                            "arguments": _normalize_tool_arguments(fc.get("args", {})),
                        }
                    )
                if isinstance(part.get("functionResponse"), Mapping):
                    fr = part["functionResponse"]
                    resp_obj = fr.get("response")
                    resp_text = (
                        resp_obj
                        if isinstance(resp_obj, str)
                        else json.dumps(resp_obj, ensure_ascii=False)
                    )
                    tool_results.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(fr.get("id") or fr.get("name") or ""),
                            "name": str(fr.get("name") or ""),
                            "content": resp_text,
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

    tools = [dict(t) for t in body.get("tools", []) if isinstance(t, Mapping)]
    return ParsedRequest(
        dialect="google",
        model=model or str(body.get("model") or ""),
        stream=is_stream,
        messages=messages,
        tools=tools,
        body=dict(body),
    )


def parse_request(path: str, body: Mapping[str, Any] | None) -> ParsedRequest:
    """Parse an inference request payload for any of the 4 supported dialects."""
    dialect = detect_dialect(path)
    payload: Mapping[str, Any] = body if isinstance(body, Mapping) else {}
    if dialect == "openai_chat":
        return _parse_openai_chat_request(payload)
    if dialect == "openai_responses":
        return _parse_openai_responses_request(payload)
    if dialect == "anthropic":
        return _parse_anthropic_request(payload)
    if dialect == "google":
        return _parse_google_request(path, payload)
    return ParsedRequest(
        dialect="other",
        model=str(payload.get("model") or ""),
        stream=bool(payload.get("stream", False)),
        body=dict(payload),
    )


def apply_vllm_token_id_injection(
    path: str,
    body: Mapping[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Inject ``return_token_ids=True`` and ``logprobs=True`` for vLLM OpenAI-chat upstreams."""
    if detect_dialect(path) != "openai_chat":
        return dict(body), False
    updated = dict(body)
    changed = False
    if "return_token_ids" not in updated:
        updated["return_token_ids"] = True
        changed = True
    if "logprobs" not in updated:
        updated["logprobs"] = True
        changed = True
    if updated.get("stream"):
        stream_opts = updated.get("stream_options")
        if not isinstance(stream_opts, Mapping):
            updated["stream_options"] = {"include_usage": True}
            changed = True
        elif not stream_opts.get("include_usage"):
            merged = dict(stream_opts)
            merged["include_usage"] = True
            updated["stream_options"] = merged
            changed = True
    return updated, changed


# ---------------------------------------------------------------------------
# Non-Streaming Response Parsing
# ---------------------------------------------------------------------------


def _extract_openai_usage(raw_usage: Any) -> dict[str, int]:
    if not isinstance(raw_usage, Mapping):
        return {}
    out: dict[str, int] = {}
    for src, dst in (
        ("prompt_tokens", "prompt_tokens"),
        ("input_tokens", "prompt_tokens"),
        ("completion_tokens", "completion_tokens"),
        ("output_tokens", "completion_tokens"),
        ("total_tokens", "total_tokens"),
    ):
        val = _coerce_int(raw_usage.get(src))
        if val is not None:
            out[dst] = val
    details = raw_usage.get("completion_tokens_details") or raw_usage.get("output_tokens_details")
    if isinstance(details, Mapping):
        rt = _coerce_int(details.get("reasoning_tokens"))
        if rt is not None:
            out["reasoning_tokens"] = rt
    return out


def _parse_openai_chat_response(
    body: Mapping[str, Any],
    *,
    use_raw_content: bool = False,
) -> ParsedResponse:
    prompt_token_ids = _int_list_or_none(body.get("prompt_token_ids"))
    completion_token_ids = _int_list_or_none(
        body.get("completion_token_ids") or body.get("token_ids")
    )
    logprobs = body.get("logprobs")
    assistant_text = ""
    reasoning_text = ""
    tool_calls: list[dict[str, Any]] = []
    finish_reason = ""

    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            finish_reason = str(first.get("finish_reason") or "")
            if prompt_token_ids is None:
                prompt_token_ids = _int_list_or_none(first.get("prompt_token_ids"))
            if completion_token_ids is None:
                completion_token_ids = _int_list_or_none(
                    first.get("token_ids") or first.get("completion_token_ids")
                )
            if logprobs is None and first.get("logprobs") is not None:
                logprobs = first.get("logprobs")
            message = first.get("message")
            if isinstance(message, Mapping):
                assistant_text, reasoning_text = _text_from_parts(message.get("content"))
                r_raw = message.get("reasoning_content") or message.get("reasoning")
                if isinstance(r_raw, str) and r_raw:
                    reasoning_text = r_raw
                raw_tcs = message.get("tool_calls")
                if isinstance(raw_tcs, list):
                    for idx, tc in enumerate(raw_tcs):
                        if not isinstance(tc, Mapping):
                            continue
                        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                        tool_calls.append(
                            {
                                "id": str(tc.get("id") or f"call_{idx}"),
                                "name": str(fn.get("name") or ""),
                                "arguments": _normalize_tool_arguments(fn.get("arguments", {})),
                            }
                        )
            elif isinstance(first.get("text"), str):
                assistant_text = first["text"]

    assistant_text, reasoning_text = _apply_raw_content_policy(
        assistant_text, reasoning_text, use_raw_content=use_raw_content
    )
    return ParsedResponse(
        dialect="openai_chat",
        model=str(body.get("model") or ""),
        assistant_text=assistant_text,
        reasoning_text=reasoning_text,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        usage=_extract_openai_usage(body.get("usage")),
        prompt_token_ids=prompt_token_ids,
        completion_token_ids=completion_token_ids,
        logprobs=logprobs,
        body=dict(body),
    )


def _parse_openai_responses_response(
    body: Mapping[str, Any],
    *,
    use_raw_content: bool = False,
) -> ParsedResponse:
    texts: list[str] = []
    reasonings: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    output = body.get("output")
    if isinstance(output, list):
        for idx, item in enumerate(output):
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
                for key in ("summary", "content"):
                    val = item.get(key)
                    if isinstance(val, str) and val:
                        reasonings.append(val)
                    elif isinstance(val, list):
                        rt, _ = _text_from_parts(val)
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
    finish_reason = "tool_calls" if tool_calls else (
        "stop" if status == "completed" else ("length" if status == "incomplete" else status)
    )
    assistant_text, reasoning_text = _apply_raw_content_policy(
        "".join(texts), "".join(reasonings), use_raw_content=use_raw_content
    )
    return ParsedResponse(
        dialect="openai_responses",
        model=str(body.get("model") or ""),
        assistant_text=assistant_text,
        reasoning_text=reasoning_text,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        usage=_extract_openai_usage(body.get("usage")),
        prompt_token_ids=_int_list_or_none(body.get("prompt_token_ids")),
        completion_token_ids=_int_list_or_none(
            body.get("completion_token_ids") or body.get("token_ids")
        ),
        logprobs=body.get("logprobs"),
        body=dict(body),
    )


def _parse_anthropic_response(
    body: Mapping[str, Any],
    *,
    use_raw_content: bool = False,
) -> ParsedResponse:
    texts: list[str] = []
    reasonings: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    content = body.get("content")
    if isinstance(content, list):
        for idx, block in enumerate(content):
            if not isinstance(block, Mapping):
                continue
            btype = str(block.get("type") or "").lower()
            if btype == "text":
                texts.append(str(block.get("text") or ""))
            elif btype == "thinking":
                reasonings.append(str(block.get("thinking") or block.get("text") or ""))
            elif btype == "tool_use":
                tool_calls.append(
                    {
                        "id": str(block.get("id") or f"toolu_{idx}"),
                        "name": str(block.get("name") or ""),
                        "arguments": _normalize_tool_arguments(block.get("input", {})),
                    }
                )

    usage: dict[str, int] = {}
    raw_usage = body.get("usage")
    if isinstance(raw_usage, Mapping):
        inp = _coerce_int(raw_usage.get("input_tokens"))
        out = _coerce_int(raw_usage.get("output_tokens"))
        if inp is not None:
            usage["prompt_tokens"] = inp
        if out is not None:
            usage["completion_tokens"] = out
        if inp is not None and out is not None:
            usage["total_tokens"] = inp + out
        for extra_k in ("cache_read_input_tokens", "cache_creation_input_tokens"):
            val = _coerce_int(raw_usage.get(extra_k))
            if val is not None:
                usage[extra_k] = val

    assistant_text, reasoning_text = _apply_raw_content_policy(
        "".join(texts), "".join(reasonings), use_raw_content=use_raw_content
    )
    return ParsedResponse(
        dialect="anthropic",
        model=str(body.get("model") or ""),
        assistant_text=assistant_text,
        reasoning_text=reasoning_text,
        tool_calls=tool_calls,
        finish_reason=str(body.get("stop_reason") or ""),
        usage=usage,
        prompt_token_ids=_int_list_or_none(body.get("prompt_token_ids")),
        completion_token_ids=_int_list_or_none(
            body.get("completion_token_ids") or body.get("token_ids")
        ),
        logprobs=body.get("logprobs"),
        body=dict(body),
    )


def _parse_google_response(
    body: Mapping[str, Any],
    *,
    model: str = "",
    use_raw_content: bool = False,
) -> ParsedResponse:
    texts: list[str] = []
    reasonings: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    finish_reason = ""
    logprobs = None

    candidates = body.get("candidates")
    if isinstance(candidates, list) and candidates:
        first = candidates[0]
        if isinstance(first, Mapping):
            finish_reason = str(first.get("finishReason") or "")
            if first.get("logprobsResult") is not None:
                logprobs = first.get("logprobsResult")
            content = first.get("content")
            parts = content.get("parts") if isinstance(content, Mapping) else None
            if isinstance(parts, list):
                for idx, part in enumerate(parts):
                    if not isinstance(part, Mapping):
                        continue
                    if isinstance(part.get("text"), str):
                        if part.get("thought") is True:
                            reasonings.append(part["text"])
                        else:
                            texts.append(part["text"])
                    if isinstance(part.get("functionCall"), Mapping):
                        fc = part["functionCall"]
                        tool_calls.append(
                            {
                                "id": str(fc.get("id") or f"call_{idx}"),
                                "name": str(fc.get("name") or ""),
                                "arguments": _normalize_tool_arguments(fc.get("args", {})),
                            }
                        )

    usage: dict[str, int] = {}
    raw_usage = body.get("usageMetadata")
    if isinstance(raw_usage, Mapping):
        for src, dst in (
            ("promptTokenCount", "prompt_tokens"),
            ("candidatesTokenCount", "completion_tokens"),
            ("totalTokenCount", "total_tokens"),
            ("thoughtsTokenCount", "reasoning_tokens"),
        ):
            val = _coerce_int(raw_usage.get(src))
            if val is not None:
                usage[dst] = val

    assistant_text, reasoning_text = _apply_raw_content_policy(
        "".join(texts), "".join(reasonings), use_raw_content=use_raw_content
    )
    return ParsedResponse(
        dialect="google",
        model=str(body.get("modelVersion") or model or ""),
        assistant_text=assistant_text,
        reasoning_text=reasoning_text,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        usage=usage,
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


# ---------------------------------------------------------------------------
# Byte-Boundary-Safe Streaming Assemblers (SSE + Google JSON Array)
# ---------------------------------------------------------------------------


class _IncrementalLineReader:
    """UTF-8 incremental decoder with bounded capture and ``\\r\\n``/``\\n`` line buffering."""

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
        remaining = self.max_capture_bytes - self.bytes_seen
        self.bytes_seen += len(chunk)
        if len(chunk) > remaining:
            chunk = chunk[:remaining]
            self.truncated = True
        decoded = self._decoder.decode(chunk, final=False)
        if not decoded:
            return []
        self._buf += decoded
        return self._drain_lines(final=False)

    def finish(self) -> list[str]:
        tail = self._decoder.decode(b"", final=True)
        if tail:
            self._buf += tail
        return self._drain_lines(final=True)

    def _drain_lines(self, *, final: bool) -> list[str]:
        lines: list[str] = []
        while "\n" in self._buf:
            raw_line, self._buf = self._buf.split("\n", 1)
            raw_line = raw_line.removesuffix("\r")
            lines.append(raw_line)
        if final and self._buf:
            rem = self._buf.rstrip("\r")
            self._buf = ""
            lines.append(rem)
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
        self._is_sse_hint = is_sse_hint
        self._finished = False

        # Common accumulators
        self._text_parts: list[str] = []
        self._reasoning_parts: list[str] = []
        self._finish_reason: str = ""
        self._usage: dict[str, int] = {}
        self._prompt_token_ids: list[int] | None = None
        self._completion_token_ids: list[int] = []
        self._logprob_items: list[Any] = []
        self._raw_logprobs: Any = None
        self._chunk_count = 0

        # SSE line reader + event framing
        self._line_reader = _IncrementalLineReader(max_capture_bytes=self.max_capture_bytes)
        self._sse_event_name: str | None = None
        self._sse_data_lines: list[str] = []

        # Dialect-specific tool-call accumulators
        self._openai_calls: dict[int, dict[str, Any]] = {}
        self._responses_calls: dict[str, dict[str, Any]] = {}
        self._responses_completed: dict[str, Any] | None = None
        self._anthropic_blocks: dict[int, dict[str, Any]] = {}
        self._google_tool_calls: list[dict[str, Any]] = []

        # Google non-SSE JSON array scanner state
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
        if self.dialect == "google" and self._google_mode == "json_array":
            return self._json_truncated
        return self._line_reader.truncated

    def feed(self, chunk: bytes) -> None:
        """Feed raw HTTP response bytes from the upstream stream."""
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
        """Flush decoders/buffers and return the assembled :class:`ParsedResponse`."""
        if not self._finished:
            self._finished = True
            if self.dialect == "google" and self._google_mode == "unknown" and self._google_probe_buf:
                self._try_resolve_google_mode(final=True)
                buffered = bytes(self._google_probe_buf)
                self._google_probe_buf.clear()
                if self._google_mode == "json_array":
                    self._feed_google_json_array(buffered)
                else:
                    for line in self._line_reader.feed(buffered):
                        self._handle_sse_line(line)
            if self.dialect == "google" and self._google_mode == "json_array":
                self._finish_google_json_array()
            else:
                for line in self._line_reader.finish():
                    self._handle_sse_line(line)
                self._flush_sse_event()
        return self._build_result()

    # -- SSE framing ---------------------------------------------------------

    def _handle_sse_line(self, line: str) -> None:
        if not line:
            self._flush_sse_event()
            return
        if line.startswith(":"):
            return
        if line.startswith("event:"):
            self._sse_event_name = line[6:].strip()
            return
        if line.startswith("data:"):
            data_part = line[5:]
            data_part = data_part.removeprefix(" ")
            self._sse_data_lines.append(data_part)
            return

    def _flush_sse_event(self) -> None:
        if not self._sse_data_lines:
            self._sse_event_name = None
            return
        payload = "\n".join(self._sse_data_lines).strip()
        event_name = self._sse_event_name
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
            self._consume_openai_responses_event(event_name, obj)
        elif self.dialect == "anthropic":
            self._consume_anthropic_event(event_name, obj)
        elif self.dialect == "google":
            self._consume_google_chunk(obj)

    # -- OpenAI Chat Completions SSE ----------------------------------------

    def _consume_openai_chat_chunk(self, chunk: Mapping[str, Any]) -> None:
        if chunk.get("model") and not self.model:
            self.model = str(chunk["model"])
        if self._prompt_token_ids is None:
            self._prompt_token_ids = _int_list_or_none(chunk.get("prompt_token_ids"))
        top_tids = _int_list_or_none(chunk.get("completion_token_ids") or chunk.get("token_ids"))
        if top_tids:
            self._completion_token_ids.extend(top_tids)
        if chunk.get("usage"):
            self._usage.update(_extract_openai_usage(chunk["usage"]))

        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        first = choices[0]
        if not isinstance(first, Mapping):
            return
        if self._prompt_token_ids is None:
            self._prompt_token_ids = _int_list_or_none(first.get("prompt_token_ids"))
        ch_tids = _int_list_or_none(first.get("token_ids") or first.get("completion_token_ids"))
        if ch_tids:
            self._completion_token_ids.extend(ch_tids)
        lp = first.get("logprobs")
        if isinstance(lp, Mapping):
            content_lp = lp.get("content")
            if isinstance(content_lp, list):
                self._logprob_items.extend(content_lp)
            else:
                self._raw_logprobs = dict(lp)
        if first.get("finish_reason") is not None:
            self._finish_reason = str(first["finish_reason"])

        delta = first.get("delta")
        if isinstance(delta, Mapping):
            if isinstance(delta.get("content"), str):
                self._text_parts.append(delta["content"])
            r_delta = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(r_delta, str):
                self._reasoning_parts.append(r_delta)
            tc_deltas = delta.get("tool_calls")
            if isinstance(tc_deltas, list):
                for tc in tc_deltas:
                    if not isinstance(tc, Mapping):
                        continue
                    idx = int(tc.get("index", 0))
                    acc = self._openai_calls.setdefault(
                        idx, {"id": "", "name": "", "arguments_parts": []}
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

    # -- OpenAI Responses SSE -----------------------------------------------

    def _consume_openai_responses_event(
        self,
        event_name: str | None,
        data: Mapping[str, Any],
    ) -> None:
        ev_type = str(data.get("type") or event_name or "")
        if ev_type in ("response.created", "response.in_progress"):
            resp = data.get("response")
            if isinstance(resp, Mapping) and resp.get("model"):
                self.model = str(resp["model"])
            return

        if ev_type == "response.output_text.delta":
            delta = data.get("delta")
            if isinstance(delta, str):
                self._text_parts.append(delta)
            return

        if ev_type in (
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
            "response.reasoning.delta",
        ):
            delta = data.get("delta")
            if isinstance(delta, str):
                self._reasoning_parts.append(delta)
            return

        if ev_type == "response.output_item.added":
            item = data.get("item")
            if isinstance(item, Mapping) and str(item.get("type") or "") == "function_call":
                key = str(item.get("id") or data.get("output_index", len(self._responses_calls)))
                self._responses_calls[key] = {
                    "id": str(item.get("call_id") or item.get("id") or key),
                    "name": str(item.get("name") or ""),
                    "arguments_parts": [],
                    "arguments_done": None,
                }
            return

        if ev_type == "response.function_call_arguments.delta":
            key = str(data.get("item_id") or data.get("output_index", "0"))
            acc = self._responses_calls.setdefault(
                key, {"id": key, "name": "", "arguments_parts": [], "arguments_done": None}
            )
            delta = data.get("delta")
            if isinstance(delta, str):
                acc["arguments_parts"].append(delta)
            return

        if ev_type == "response.function_call_arguments.done":
            key = str(data.get("item_id") or data.get("output_index", "0"))
            acc = self._responses_calls.setdefault(
                key, {"id": key, "name": "", "arguments_parts": [], "arguments_done": None}
            )
            if data.get("arguments") is not None:
                acc["arguments_done"] = data["arguments"]
            if data.get("name"):
                acc["name"] = str(data["name"])
            return

        if ev_type == "response.output_item.done":
            item = data.get("item")
            if isinstance(item, Mapping) and str(item.get("type") or "") == "function_call":
                key = str(item.get("id") or data.get("output_index", "0"))
                acc = self._responses_calls.setdefault(
                    key, {"id": key, "name": "", "arguments_parts": [], "arguments_done": None}
                )
                if item.get("call_id"):
                    acc["id"] = str(item["call_id"])
                if item.get("name"):
                    acc["name"] = str(item["name"])
                if item.get("arguments") is not None:
                    acc["arguments_done"] = item["arguments"]
            return

        if ev_type in ("response.completed", "response.incomplete", "response.failed"):
            resp = data.get("response")
            if isinstance(resp, Mapping):
                self._responses_completed = dict(resp)
                if resp.get("model"):
                    self.model = str(resp["model"])
                if resp.get("usage"):
                    self._usage.update(_extract_openai_usage(resp["usage"]))
                if self._prompt_token_ids is None:
                    self._prompt_token_ids = _int_list_or_none(resp.get("prompt_token_ids"))
                tids = _int_list_or_none(resp.get("completion_token_ids") or resp.get("token_ids"))
                if tids and not self._completion_token_ids:
                    self._completion_token_ids.extend(tids)
                if resp.get("logprobs") is not None and self._raw_logprobs is None:
                    self._raw_logprobs = resp.get("logprobs")
                status = str(resp.get("status") or "")
                self._finish_reason = (
                    "stop" if status == "completed" else ("length" if status == "incomplete" else status)
                )

    # -- Anthropic Messages SSE ---------------------------------------------

    def _consume_anthropic_event(
        self,
        event_name: str | None,
        data: Mapping[str, Any],
    ) -> None:
        ev_type = str(data.get("type") or event_name or "")
        if ev_type == "message_start":
            msg = data.get("message")
            if isinstance(msg, Mapping):
                if msg.get("model"):
                    self.model = str(msg["model"])
                raw_usage = msg.get("usage")
                if isinstance(raw_usage, Mapping):
                    inp = _coerce_int(raw_usage.get("input_tokens"))
                    if inp is not None:
                        self._usage["prompt_tokens"] = inp
            return

        if ev_type == "content_block_start":
            idx = int(data.get("index", len(self._anthropic_blocks)))
            cb = data.get("content_block")
            if isinstance(cb, Mapping):
                btype = str(cb.get("type") or "")
                if btype == "text":
                    initial = str(cb.get("text") or "")
                    if initial:
                        self._text_parts.append(initial)
                    self._anthropic_blocks[idx] = {"type": "text"}
                elif btype == "thinking":
                    initial = str(cb.get("thinking") or cb.get("text") or "")
                    if initial:
                        self._reasoning_parts.append(initial)
                    self._anthropic_blocks[idx] = {"type": "thinking"}
                elif btype == "tool_use":
                    seed_input = cb.get("input")
                    self._anthropic_blocks[idx] = {
                        "type": "tool_use",
                        "id": str(cb.get("id") or f"toolu_{idx}"),
                        "name": str(cb.get("name") or ""),
                        "input_parts": [],
                        "seed_input": dict(seed_input) if isinstance(seed_input, Mapping) and seed_input else None,
                    }
            return

        if ev_type == "content_block_delta":
            idx = int(data.get("index", 0))
            delta = data.get("delta")
            if not isinstance(delta, Mapping):
                return
            dtype = str(delta.get("type") or "")
            if dtype == "text_delta":
                self._text_parts.append(str(delta.get("text") or ""))
            elif dtype == "thinking_delta":
                self._reasoning_parts.append(str(delta.get("thinking") or ""))
            elif dtype == "input_json_delta":
                blk = self._anthropic_blocks.get(idx)
                if blk is not None and blk.get("type") == "tool_use":
                    blk["input_parts"].append(str(delta.get("partial_json") or ""))
            return

        if ev_type == "message_delta":
            delta = data.get("delta")
            if isinstance(delta, Mapping) and delta.get("stop_reason"):
                self._finish_reason = str(delta["stop_reason"])
            raw_usage = data.get("usage")
            if isinstance(raw_usage, Mapping):
                out = _coerce_int(raw_usage.get("output_tokens"))
                if out is not None:
                    self._usage["completion_tokens"] = out
                    if "prompt_tokens" in self._usage:
                        self._usage["total_tokens"] = self._usage["prompt_tokens"] + out

    # -- Google Gemini SSE & Non-SSE Multi-Chunk JSON Array -----------------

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
        if stripped.startswith(b":"):
            self._google_mode = "sse"
            return True
        if stripped.startswith((b"data:", b"event:")):
            self._google_mode = "sse"
            return True
        # Wait if the prefix could still complete "data:" or "event:" across tiny TCP chunks.
        if not final and (b"data:".startswith(stripped) or b"event:".startswith(stripped)):
            return False
        self._google_mode = "json_array"
        return True

    def _feed_google_json_array(self, chunk: bytes) -> None:
        if self._json_truncated:
            self._json_bytes_seen += len(chunk)
            return
        remaining = self.max_capture_bytes - self._json_bytes_seen
        self._json_bytes_seen += len(chunk)
        if len(chunk) > remaining:
            chunk = chunk[:remaining]
            self._json_truncated = True
        decoded = self._json_decoder_utf8.decode(chunk, final=False)
        if not decoded:
            return
        self._json_buf += decoded
        self._drain_google_json_objects()

    def _finish_google_json_array(self) -> None:
        tail = self._json_decoder_utf8.decode(b"", final=True)
        if tail:
            self._json_buf += tail
        self._drain_google_json_objects()

    def _drain_google_json_objects(self) -> None:
        pos = 0
        buf = self._json_buf
        length = len(buf)
        while pos < length:
            while pos < length and buf[pos] in " \t\r\n":
                pos += 1
            if pos >= length:
                break
            if not self._json_in_array:
                if buf[pos] == "[":
                    self._json_in_array = True
                    pos += 1
                    continue
                if buf[pos] == "{":
                    try:
                        obj, end = self._json_decoder.raw_decode(buf, pos)
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, Mapping):
                        self._chunk_count += 1
                        self._consume_google_chunk(obj)
                    pos = end
                    continue
                # Unexpected leading token; discard and break safely.
                pos = length
                break

            # Inside JSON array
            while pos < length and buf[pos] in " \t\r\n,":
                pos += 1
            if pos >= length:
                break
            if buf[pos] == "]":
                pos += 1
                self._json_in_array = False
                break
            try:
                obj, end = self._json_decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                # Incomplete JSON element across chunk boundary; wait for more bytes.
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

    # -- Final Assembly ------------------------------------------------------

    def _build_result(self) -> ParsedResponse:
        tool_calls: list[dict[str, Any]] = []
        if self.dialect == "openai_chat":
            for idx in sorted(self._openai_calls):
                acc = self._openai_calls[idx]
                raw_args = "".join(acc["arguments_parts"])
                tool_calls.append(
                    {
                        "id": acc["id"] or f"call_{idx}",
                        "name": acc["name"],
                        "arguments": _normalize_tool_arguments(raw_args),
                    }
                )
        elif self.dialect == "openai_responses":
            for idx, acc in enumerate(self._responses_calls.values()):
                raw_args = (
                    acc["arguments_done"]
                    if acc["arguments_done"] is not None
                    else "".join(acc["arguments_parts"])
                )
                tool_calls.append(
                    {
                        "id": acc["id"] or f"call_{idx}",
                        "name": acc["name"],
                        "arguments": _normalize_tool_arguments(raw_args),
                    }
                )
            if self._responses_completed is not None:
                fallback = _parse_openai_responses_response(
                    self._responses_completed, use_raw_content=False
                )
                if not self._text_parts and fallback.assistant_text:
                    self._text_parts.append(fallback.assistant_text)
                if not self._reasoning_parts and fallback.reasoning_text:
                    self._reasoning_parts.append(fallback.reasoning_text)
                if not tool_calls and fallback.tool_calls:
                    tool_calls = fallback.tool_calls
                if tool_calls and self._finish_reason == "stop":
                    self._finish_reason = "tool_calls"
        elif self.dialect == "anthropic":
            for idx in sorted(self._anthropic_blocks):
                blk = self._anthropic_blocks[idx]
                if blk.get("type") != "tool_use":
                    continue
                raw_args = "".join(blk["input_parts"])
                args_val = (
                    _normalize_tool_arguments(raw_args)
                    if raw_args.strip()
                    else (blk.get("seed_input") or {})
                )
                tool_calls.append(
                    {
                        "id": blk["id"],
                        "name": blk["name"],
                        "arguments": args_val,
                    }
                )
        elif self.dialect == "google":
            tool_calls = list(self._google_tool_calls)

        assistant_text, reasoning_text = _apply_raw_content_policy(
            "".join(self._text_parts),
            "".join(self._reasoning_parts),
            use_raw_content=self.use_raw_content,
        )
        logprobs: Any = None
        if self._logprob_items:
            logprobs = {"content": list(self._logprob_items)}
        elif self._raw_logprobs is not None:
            logprobs = self._raw_logprobs

        synthesized_body: dict[str, Any] = {
            "dialect": self.dialect,
            "model": self.model,
            "assistant_text": assistant_text,
            "finish_reason": self._finish_reason,
            "usage": dict(self._usage),
            "stream_chunks": self._chunk_count,
            "truncated": self.truncated,
        }
        if reasoning_text:
            synthesized_body["reasoning_text"] = reasoning_text
        if tool_calls:
            synthesized_body["tool_calls"] = tool_calls

        return ParsedResponse(
            dialect=self.dialect,
            model=self.model,
            assistant_text=assistant_text,
            reasoning_text=reasoning_text,
            tool_calls=tool_calls,
            finish_reason=self._finish_reason,
            usage=dict(self._usage),
            prompt_token_ids=list(self._prompt_token_ids) if self._prompt_token_ids else None,
            completion_token_ids=(
                list(self._completion_token_ids) if self._completion_token_ids else None
            ),
            logprobs=logprobs,
            body=synthesized_body,
            truncated=self.truncated,
            chunk_count=self._chunk_count,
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
    """Create a byte-boundary-safe :class:`StreamAssembler` for ``dialect``."""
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
        delta: dict[str, Any] = {"role": "assistant", "content": parsed.assistant_text}
        if parsed.reasoning_text:
            delta["reasoning_content"] = parsed.reasoning_text
        chunk = {
            "id": str(response_body.get("id") or "chatcmpl-replay"),
            "object": "chat.completion.chunk",
            "model": parsed.model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": parsed.finish_reason or "stop",
                }
            ],
        }
        return [
            f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode(),
            b"data: [DONE]\n\n",
        ]
    if dialect == "openai_responses":
        ev1 = {"type": "response.output_text.delta", "delta": parsed.assistant_text}
        ev2 = {"type": "response.completed", "response": dict(response_body)}
        return [
            f"event: response.output_text.delta\ndata: {json.dumps(ev1, ensure_ascii=False)}\n\n".encode(),
            f"event: response.completed\ndata: {json.dumps(ev2, ensure_ascii=False)}\n\n".encode(),
        ]
    if dialect == "anthropic":
        frames = [
            f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'model': parsed.model, 'usage': {'input_tokens': parsed.usage.get('prompt_tokens', 0)}}}, ensure_ascii=False)}\n\n".encode(),
            f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}}, ensure_ascii=False)}\n\n".encode(),
            f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': parsed.assistant_text}}, ensure_ascii=False)}\n\n".encode(),
            f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': 0}, ensure_ascii=False)}\n\n".encode(),
            f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': parsed.finish_reason or 'end_turn'}, 'usage': {'output_tokens': parsed.usage.get('completion_tokens', 0)}}, ensure_ascii=False)}\n\n".encode(),
            b'event: message_stop\ndata: {"type": "message_stop"}\n\n',
        ]
        return frames
    if dialect == "google":
        return [f"data: {json.dumps(dict(response_body), ensure_ascii=False)}\n\n".encode()]
    return [f"data: {json.dumps(dict(response_body), ensure_ascii=False)}\n\n".encode()]


def render_turn_tokens(
    messages: Sequence[Mapping[str, Any]],
    *,
    renderer_name: str,
    tokenizer: Any,
) -> list[int] | None:
    """Optionally tokenize normalized messages via ``renderers`` when installed.

    Returns ``None`` cleanly when the optional ``renderers`` library is absent so base
    installs remain zero-dependency.
    """
    try:
        import renderers as renderers_mod
    except ImportError:
        return None
    get_renderer = getattr(renderers_mod, "get_renderer", None)
    if not callable(get_renderer):
        return None
    renderer = get_renderer(renderer_name, tokenizer)
    build_prompt = getattr(renderer, "build_generation_prompt", None)
    if not callable(build_prompt):
        return None
    model_input = build_prompt(list(messages))
    to_ints = getattr(model_input, "to_ints", None)
    if callable(to_ints):
        return [int(t) for t in to_ints()]
    return None

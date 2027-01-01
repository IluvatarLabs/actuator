"""One text-completion call (HTTP, local HF, or CLI) with spend accounting and batch helper."""

from __future__ import annotations

import gc
import importlib
import json
import logging
import math
import random
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from actuator.errors import ActuatorRefusal, install_command
from actuator.eval.providers import _spec as _spec
from actuator.eval.providers._cli import (
    CLI_PROVIDERS as CLI_PROVIDERS,
    ISOLATED_CLI_PROVIDERS as ISOLATED_CLI_PROVIDERS,
    _run_local_cli,
    detect_local_clis as detect_local_clis,
    require_cli_isolation as require_cli_isolation,
)
from actuator.eval.providers._spec import (
    LOCAL_JUDGES as LOCAL_JUDGES,
    CapabilityName as CapabilityName,
    ParsedProvider as ParsedProvider,
    ProviderKind as ProviderKind,
    as_provider,
    emit_egress_notice as emit_egress_notice,
    full_judge_name as full_judge_name,
    is_qwen3guard_model as is_qwen3guard_model,
    is_reasoning_judge as is_reasoning_judge,
    make_provider as make_provider,
    mask_pii_and_secrets as mask_pii_and_secrets,
    parse_provider_spec as parse_provider_spec,
    provider_egress_notice as provider_egress_notice,
    require_capability as require_capability,
    same_model_family as same_model_family,
    validate_judge_against_policy as validate_judge_against_policy,
)
from actuator.eval.spec import parallel_map
from actuator.net.http import PostSendHTTPError, send_pinned_once
from actuator.net.ssrf import SSRFError, validate_url_target

if TYPE_CHECKING:
    from actuator.adapters.loading import Loaded

logger = logging.getLogger(__name__)
Prompt = str | Sequence[Mapping[str, Any]]
Transport = Callable[[str, Mapping[str, Any], Mapping[str, str], float], dict[str, Any]]
UsageStatus = Literal["none", "exact", "ambiguous"]
_RETRYABLE = frozenset({429, 502, 503})
_MAY_HAVE_RUN = frozenset({408, 500, 504})
_ANTHROPIC_VERSION = date(2023, 6, 1).isoformat()
_MODEL_LOCK = threading.Lock()
_LOADED: dict[str, Loaded] = {}


class ProviderHTTPError(RuntimeError):
    def __init__(self, status: int, message: str, *, ambiguous: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.ambiguous = ambiguous


class ProviderAmbiguousError(RuntimeError):
    request_sent = True


@dataclass(frozen=True)
class Completion:
    text: str
    usage: dict[str, int]
    finish_reason: str | None = None
    retries: int = 0


def parse_usage(raw: Any, *, strict: bool = True) -> tuple[int, int, int, UsageStatus]:
    if not isinstance(raw, Mapping):
        if raw is not None and strict:
            raise ProviderAmbiguousError(f"Expected usage object, got {type(raw).__name__}")
        return 0, 0, 0, "none"

    def bucket(names: tuple[str, ...]) -> set[int]:
        vals: set[int] = set()
        for name in names:
            v = raw.get(name)
            if type(v) is int and v >= 0:
                vals.add(v)
            elif v is not None and strict:
                raise ProviderAmbiguousError(f"Invalid usage {name}={v!r}; need non-negative int")
        return vals

    sent = bucket(("prompt_tokens", "input_tokens"))
    wrote = bucket(("completion_tokens", "output_tokens"))
    totals = bucket(("total_tokens",))
    prompt = max(sent, default=0)
    reply = max(wrote, default=0)
    total = max(totals, default=prompt + reply)
    if len(sent) > 1 or len(wrote) > 1:
        return prompt, max(reply, total - prompt), max(prompt + reply, total), "ambiguous"
    if total < prompt + reply or (not totals and len(sent) != len(wrote)):
        return prompt, reply, total, "ambiguous"
    if wrote and not sent:
        prompt = total - reply
    return prompt, total - prompt, total, "exact" if total else "none"


@dataclass
class _PostSpendScope:
    ledger: Any
    model: str
    est_in: int
    est_out: int
    is_local: bool
    base_url: str | None
    prices: Mapping[str, float]
    reservation: Any = None
    response_received: bool = False
    reported_in: int = 0
    reported_out: int = 0

    def reserve(self) -> None:
        self.response_received = False
        self.reported_in = 0
        self.reported_out = 0
        if self.ledger is not None:
            self.reservation = self.ledger.reserve(
                self.model,
                max_input_tokens=self.est_in,
                max_output_tokens=self.est_out,
                is_local=self.is_local,
                base_url=self.base_url,
                **self.prices,
            )

    def note_usage(self, raw: Any) -> None:
        in_tok, out_tok = parse_usage(raw, strict=False)[:2]
        self.reported_in = max(self.reported_in, in_tok)
        self.reported_out = max(self.reported_out, out_tok)

    def release(self) -> None:
        held = self.reservation
        self.reservation = None
        if held is not None:
            self.ledger.release(held)

    def settle(
        self,
        in_tok: int,
        out_tok: int,
        *,
        reply_chars: int = 0,
        failed: bool = False,
        raise_on_budget: bool = True,
    ) -> None:
        held = self.reservation
        self.reservation = None
        if held is None:
            return
        if not failed and in_tok == out_tok == 0 and (self.prices or not self.is_local):
            in_tok = self.est_in
            out_tok = max(1, reply_chars // 4) if reply_chars else self.est_out
        from actuator.audit.spend import SpendLimitExceededError

        try:
            self.ledger.settle(
                held,
                actual_input_tokens=max(in_tok, self.reported_in),
                actual_output_tokens=max(out_tok, self.reported_out),
                **({"failed": True} if failed else {}),
            )
        except SpendLimitExceededError as exc:
            if raise_on_budget:
                raise
            logger.warning("Ambiguous paid POST exceeded spend cap: %s", exc)

    def fail(self, exc: BaseException) -> None:
        unclear = isinstance(exc, ProviderAmbiguousError)
        if not (self.response_received or unclear or getattr(exc, "ambiguous", False)):
            self.release()
            return
        over = self.reported_in > self.est_in or self.reported_out > self.est_out
        self.settle(self.est_in, self.est_out, failed=True, raise_on_budget=over or unclear)


def validate_provider_url(url: str, *, allow_loopback: bool = True) -> str:
    cleaned = url.strip() if isinstance(url, str) else ""
    try:
        validate_url_target(cleaned, resolve_dns=True, allow_loopback=allow_loopback)
    except SSRFError as exc:
        if "could not resolve hostname" not in str(exc):
            raise
        validate_url_target(cleaned, resolve_dns=False, allow_loopback=allow_loopback)
    return cleaned


def _http_request_json(
    url: str,
    payload: Mapping[str, Any] | None = None,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = 60.0,
    allow_loopback: bool = False,
    allow_private: bool = False,
    max_retries: int = 3,
    retry_backoff: float = 0.5,
    spend: _PostSpendScope | None = None,
    transport: Transport | None = None,
) -> tuple[dict[str, Any], int]:
    spend = spend or _PostSpendScope(None, "", 0, 0, True, None, {})
    target = (
        None
        if transport is not None
        else validate_url_target(
            url, allow_loopback=allow_loopback, allow_private=allow_private, resolve_dns=True
        )
    )
    where = url if target is None else target.safe_url
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    sent_hdrs = {
        "Accept": "application/json",
        **({} if body is None else {"Content-Type": "application/json"}),
        **(headers or {}),
    }
    attempt = 0
    while True:
        last = attempt >= max(0, int(max_retries))
        spend.reserve()
        try:
            if transport is not None:
                try:
                    raw_doc = transport(url, payload or {}, dict(headers or {}), float(timeout))
                except (TimeoutError, ValueError) as exc:
                    raise ProviderAmbiguousError(str(exc)) from exc
                if not isinstance(raw_doc, Mapping):
                    raise ProviderAmbiguousError(
                        f"Expected JSON object, got {type(raw_doc).__name__}"
                    )
                doc = dict(raw_doc)
                spend.note_usage(doc.get("usage"))
            else:
                reply = send_pinned_once(
                    target,
                    "GET" if body is None else "POST",
                    headers=sent_hdrs,
                    body=body,
                    timeout=float(timeout),
                    allow_redirects=False,
                    error_cls=SSRFError,
                )
                raw = reply.text()
                try:
                    doc = json.loads(raw)
                    err_msg = f"Expected JSON object from {where}, got {type(doc).__name__}"
                except ValueError as exc:
                    doc = None
                    err_msg = f"Invalid JSON response from {where}: {exc}"
                if isinstance(doc, dict):
                    err = doc.get("error")
                    spend.note_usage(
                        doc.get("usage") or (err.get("usage") if isinstance(err, Mapping) else None)
                    )
                if not 200 <= reply.status < 300:
                    raise ProviderHTTPError(
                        reply.status,
                        f"HTTP {reply.status} from {where}: {raw[:300]}",
                        ambiguous=body is not None and reply.status in _MAY_HAVE_RUN,
                    )
                if not isinstance(doc, dict):
                    raise ProviderAmbiguousError(err_msg)
            spend.response_received = True
            return doc, attempt
        except ActuatorRefusal:
            spend.release()
            raise
        except (PostSendHTTPError, ProviderAmbiguousError) as exc:
            spend.settle(spend.est_in, spend.est_out, failed=True, raise_on_budget=False)
            raise ProviderAmbiguousError(str(exc)) from exc
        except ProviderHTTPError as exc:
            billed = spend.reported_in > 0 or spend.reported_out > 0
            if exc.ambiguous or billed:
                spend.settle(spend.est_in, spend.est_out, failed=True, raise_on_budget=billed)
            else:
                spend.release()
            if exc.ambiguous or exc.status not in _RETRYABLE or last:
                raise
        except OSError as exc:
            spend.release()
            if last:
                raise RuntimeError(f"Request to {where} failed: {exc}") from exc
        time.sleep(min(retry_backoff * 2**attempt * random.uniform(0.75, 1.25), 30.0))
        attempt += 1


def http_get_json(url: str, **options: Any) -> dict[str, Any]:
    return _http_request_json(url, **{"timeout": 15.0, "max_retries": 0, **options})[0]


def _list_openai_models(
    base_url: str, *, api_key: str = "", timeout: float = 15.0, allow_private: bool = False
) -> tuple[str, Any]:
    url = f"{base_url.rstrip('/')}/models"
    hdrs = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    doc = http_get_json(
        url, headers=hdrs, allow_loopback=True, allow_private=allow_private, timeout=timeout
    )
    return url, doc.get("data")


def discover_openai_model(base_url: str, *, api_key: str = "", timeout: float = 15.0) -> str:
    try:
        url, data = _list_openai_models(base_url, api_key=api_key, timeout=timeout)
    except ActuatorRefusal:
        raise
    except (RuntimeError, OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"Could not discover a model from {base_url.rstrip('/')}/models: {exc}. "
            "Specify an explicit model name."
        ) from exc
    if (
        not isinstance(data, list)
        or not data
        or not isinstance(data[0], Mapping)
        or not data[0].get("id")
    ):
        raise ActuatorRefusal(f"Endpoint {url} returned no models. Specify an explicit model name.")
    return str(data[0]["id"])


@cache
def served_context(base_url: str, model: str, api_key: str, allow_private: bool) -> int | None:
    try:
        _, listed = _list_openai_models(
            base_url, api_key=api_key, timeout=2.0, allow_private=allow_private
        )
    except (ActuatorRefusal, RuntimeError, OSError, ValueError):
        return None
    if not isinstance(listed, list):
        return None
    for item in listed:
        if isinstance(item, Mapping) and (item.get("id") == model or len(listed) == 1):
            for key in ("max_model_len", "context_length"):
                val = item.get(key)
                if type(val) is int and val > 0:
                    return val
    return None


def render_template(template: str, fields: Mapping[str, Any]) -> str:
    return re.sub(
        rf"\{{({'|'.join(map(re.escape, fields))})\}}", lambda h: str(fields[h[1]]), template
    )


def estimate_token_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text))


def content_text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(str(p.get("text") or "") for p in content if isinstance(p, Mapping))
    return str(content or "")


def _joined(messages: Sequence[Mapping[str, Any]], *, system: bool) -> str:
    return "\n\n".join(
        content_text(m.get("content")) for m in messages if (m.get("role") == "system") is system
    ).strip()


def _clear_loaded_unlocked() -> None:
    _LOADED.clear()
    gc.collect()
    if torch := sys.modules.get("torch"):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if (mps := getattr(torch.backends, "mps", None)) and mps.is_available():
            torch.mps.empty_cache()


def release_local_models() -> None:
    """Release any cached local HF provider model and free GPU/MPS cache."""
    with _MODEL_LOCK:
        _clear_loaded_unlocked()


def _load_local(parsed: ParsedProvider) -> Loaded:
    name = parsed.model.strip()
    if name in _LOADED:
        return _LOADED[name]
    try:
        import torch

        importlib.import_module("transformers")
    except ImportError as exc:
        missing = exc.name or "transformers/torch"
        raise ActuatorRefusal(
            f"Local model {parsed.model!r} requires PyTorch and transformers ({missing} is not "
            f"installed). Install the [trl] extra (`{install_command('trl')}`), or serve the "
            f"model locally via ollama/<model>, vllm/<model>, or {parsed.model}@http://host:port/v1.",
            code="engine_missing",
            facts={"model": parsed.model, "missing_module": missing},
        ) from exc
    from actuator.adapters.loading import LoadSpec, load

    folder = Path(name).expanduser()
    source = str(folder) if folder.exists() else name
    revision = None
    if not folder.exists() and "@" in name and not name.startswith(("/", ".")):
        source, _, revision = name.rpartition("@")
    _clear_loaded_unlocked()
    dtype = "float32"
    if torch.cuda.is_available():
        dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    _LOADED[name] = load(LoadSpec(source, revision=revision, dtype=dtype, device="auto"))
    return _LOADED[name]


def _complete_local_hf(
    parsed: ParsedProvider,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    reasoning_effort: str | None,
) -> tuple[str, dict[str, int], str | None]:
    """Generate locally with single-BOS token IDs from ``render_chat(..., tokenize=True)``."""
    from actuator.adapters.inference.transformers import GenSpec, generate
    from actuator.modeling.probes import render_chat

    effort = str(reasoning_effort or "").strip()
    thinking = {"on": True, "off": False, "none": False}.get(effort.lower())
    sampling: dict[str, Any] = {
        "do_sample": temperature > 0,
        **({"temperature": float(temperature)} if temperature > 0 else {}),
    }
    level = {"reasoning_effort": effort} if effort and thinking is None else None
    with _MODEL_LOCK:
        loaded = _load_local(parsed)
        ids = render_chat(
            loaded.tokenizer, messages, tokenize=True, thinking=thinking, template_kwargs=level
        )
        [reply] = generate(
            loaded.model,
            loaded.tokenizer,
            [ids],
            GenSpec(int(max_tokens), chat=False, options=sampling),
        )
    usage = {"prompt_tokens": reply.prompt_tokens, "completion_tokens": len(reply.ids)}
    return reply.text.strip(), usage, "stop" if reply.eos else "length"


def _with_usage(
    text: str,
    raw_usage: Any,
    spend: _PostSpendScope,
    *,
    ended: Any = None,
    retries: int = 0,
    empty: str = "",
) -> tuple[Completion, UsageStatus]:
    spend.note_usage(raw_usage)
    prompt, reply, total, status = parse_usage(raw_usage)
    if empty and not text.strip() and status == "none":
        raise ProviderAmbiguousError(f"{empty} returned empty response without usage")
    usage = {"prompt_tokens": prompt, "completion_tokens": reply, "total_tokens": total}
    return Completion(text, usage, ended if isinstance(ended, str) else None, retries), status


def _complete_http(
    parsed: ParsedProvider,
    messages: list[dict[str, Any]],
    spend: _PostSpendScope,
    opts: Mapping[str, Any],
) -> tuple[Completion, UsageStatus]:
    sampling = {
        "max_tokens": int(opts.get("max_tokens", 512)),
        "temperature": float(opts.get("temperature", 0.0)),
    }
    timeout = float(opts.get("timeout", 120.0))
    allow_lan = bool(opts.get("allow_private_lan", False))
    claude = parsed.kind == "anthropic"
    base = parsed.base_url.rstrip("/")
    given_hdrs = {k.lower() for k in (opts.get("headers") or {})}
    if claude:
        if not parsed.api_key and "x-api-key" not in given_hdrs:
            hint = _spec.missing_key_advice(
                base,
                candidates=("ANTHROPIC_API_KEY", "ACTUATOR_JUDGE_API_KEY"),
                allow_role=_spec.provider_allows_role(parsed),
                extra=", or use cli:claude for local CLI",
            )
            raise ActuatorRefusal(f"Anthropic provider at {base} requires an API key. {hint}.")
        system = _joined(messages, system=True)
        payload: dict[str, Any] = {
            "model": parsed.model,
            **sampling,
            "messages": [m for m in messages if m.get("role") != "system"],
            **({"system": system} if system else {}),
        }
        url = f"{base}/messages"
        headers = {
            **({"x-api-key": parsed.api_key} if parsed.api_key else {}),
            "anthropic-version": _ANTHROPIC_VERSION,
        }
    else:
        if (
            not parsed.api_key
            and "authorization" not in given_hdrs
            and opts.get("transport") is None
            and (
                _spec._same_endpoint(base, _spec.DEFAULT_OPENAI_BASE_URL)
                or _spec._same_endpoint(base, _spec.DEFAULT_OPENROUTER_BASE_URL)
            )
        ):
            hint = _spec.missing_key_advice(
                base,
                candidates=_spec.provider_key_candidates(parsed),
                allow_role=_spec.provider_allows_role(parsed),
            )
            raise ActuatorRefusal(
                f"Provider {parsed.raw_spec!r} at {base} requires an API key. {hint}."
            )
        spend.model = parsed.model or discover_openai_model(
            parsed.base_url, api_key=parsed.api_key, timeout=timeout
        )
        if opts.get("fit_context"):
            served = served_context(parsed.base_url, spend.model, parsed.api_key, allow_lan)
            if served is not None:
                sent = json.dumps(messages, separators=(",", ":"), ensure_ascii=False)
                room = served - max(estimate_token_count(sent), len(sent) // 3) - 256
                sampling["max_tokens"] = min(sampling["max_tokens"], max(256, room))
        spend.est_out = max(1, sampling["max_tokens"])
        effort = str(opts.get("reasoning_effort") or "").strip()
        tpl = opts.get("chat_template_kwargs")
        payload = {
            "model": spend.model,
            "messages": messages,
            **sampling,
            **({"reasoning_effort": effort} if effort else {}),
            **({"chat_template_kwargs": dict(tpl)} if tpl else {}),
        }
        url = f"{base.removesuffix('/chat/completions')}/chat/completions"
        headers = {"Authorization": f"Bearer {parsed.api_key}"} if parsed.api_key else {}
    try:
        doc, retries = _http_request_json(
            url,
            payload,
            headers={**(opts.get("headers") or {}), **headers},
            timeout=timeout,
            allow_loopback=True,
            allow_private=allow_lan,
            max_retries=int(opts.get("max_retries", 2)),
            retry_backoff=float(opts.get("retry_backoff", 0.5)),
            spend=spend,
            transport=opts.get("transport"),
        )
    except ProviderHTTPError as exc:
        if (
            exc.status in (401, 403)
            and parsed.api_key in ("", "EMPTY")
            and "authorization" not in given_hdrs
            and "x-api-key" not in given_hdrs
        ):
            hint = _spec.missing_key_advice(
                base,
                candidates=_spec.provider_key_candidates(parsed),
                allow_role=_spec.provider_allows_role(parsed),
                extra=" (or ?api_key_env=NAME for judge: specs)",
            )
            raise ProviderHTTPError(
                exc.status, f"{exc} No API key was sent. {hint}.", ambiguous=exc.ambiguous
            ) from exc
        raise
    if claude:
        text = "\n".join(
            str(b.get("text") or "")
            for b in doc.get("content") or ()
            if isinstance(b, Mapping) and b.get("type") == "text"
        ).strip()
        ended = doc.get("stop_reason")
    else:
        choices = doc.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise ProviderAmbiguousError(f"Endpoint {url} returned empty choices")
        ended = choices[0].get("finish_reason")
        msg = choices[0].get("message")
        if msg is not None and not isinstance(msg, Mapping):
            raise ProviderAmbiguousError(f"Endpoint {url} returned malformed message object")
        text = (
            str(choices[0].get("text") or "") if msg is None else content_text(msg.get("content"))
        )
    return _with_usage(
        text,
        doc.get("usage"),
        spend,
        ended=ended,
        retries=retries,
        empty="Anthropic endpoint" if claude else f"Endpoint {url}",
    )


def complete(spec: str | ParsedProvider, prompt: Prompt, **options: Any) -> Completion:
    """Return one completion from any provider."""
    from actuator.audit.spend import active_spend_ledger, is_local_endpoint

    parsed = as_provider(spec)
    if options.get("required_capability") is not None:
        require_capability(parsed.raw_spec, options["required_capability"])
    require_cli_isolation(parsed, allow_unisolated_cli=bool(options.get("allow_unisolated_cli")))
    if options.get("emit_notice", True):
        emit_egress_notice(parsed)
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
    system = (options.get("system_prompt") or "").strip()
    if system:
        messages.insert(0, {"role": "system", "content": system})
    if options.get("mask_pii"):
        messages = [
            {**m, "content": mask_pii_and_secrets(content_text(m.get("content")))[0]}
            for m in messages
        ]
    chars = sum(len(content_text(m.get("content"))) for m in messages)
    max_tokens = int(options.get("max_tokens", 512))
    prices = {
        k: options[k]
        for k in ("input_per_1m_usd", "output_per_1m_usd")
        if options.get(k) is not None
    }
    spend = _PostSpendScope(
        active_spend_ledger(),
        parsed.model or parsed.raw_spec,
        math.ceil(chars / 3) + 64,
        max(1, max_tokens),
        parsed.kind in ("cli", "ollama", "vllm")
        or not parsed.is_remote
        or is_local_endpoint(parsed.raw_spec, base_url=parsed.base_url or None),
        parsed.base_url or None,
        prices,
    )
    try:
        if parsed.kind == "local_hf":
            spend.reserve()
            text, raw_usage, ended = _complete_local_hf(
                parsed,
                messages,
                float(options.get("temperature", 0.0)),
                max_tokens,
                options.get("reasoning_effort"),
            )
            reply, status = _with_usage(text, raw_usage, spend, ended=ended)
        elif parsed.kind == "cli":
            spend.reserve()
            text = _run_local_cli(
                parsed,
                _joined(messages, system=False),
                system_prompt=_joined(messages, system=True),
                timeout=float(options.get("timeout", 120.0)),
            )
            reply, status = _with_usage(text, None, spend)
        else:
            reply, status = _complete_http(parsed, messages, spend, options)
        on_resp = options.get("on_response")
        readable = on_resp is None or on_resp(reply.text) is not None
    except BaseException as exc:
        spend.fail(exc)
        raise
    if status == "ambiguous" or (status == "none" and not readable):
        spend.settle(spend.est_in, spend.est_out, failed=True, raise_on_budget=True)
    elif status == "exact":
        spend.settle(reply.usage["prompt_tokens"], reply.usage["completion_tokens"])
    else:
        spend.settle(0, 0, reply_chars=len(reply.text))
    return reply


def complete_text(spec: str | ParsedProvider, prompt: Prompt, **options: Any) -> str:
    return complete(spec, prompt, **options).text


def complete_batch(
    spec: str | ParsedProvider,
    prompts: Sequence[Prompt],
    *,
    max_tokens: int = 128,
    temperature: float = 0.0,
    max_concurrency: int = 16,
    label: str = "",
    **options: Any,
) -> tuple[list[str], list[bool]]:
    """Run ``prompts`` concurrently against an HTTP/vLLM provider with throttled progress."""
    if not prompts:
        return [], []
    parsed = as_provider(spec)
    interval_s = float(options.pop("progress_interval_s", 10.0))
    stream = options.pop("stream", None)
    thinking = options.pop("enable_thinking", None)
    tpl = dict(options.pop("chat_template_kwargs", None) or {})
    if thinking is not None:
        tpl.setdefault("enable_thinking", bool(thinking))
    opts = {
        "max_tokens": max_tokens,
        "temperature": temperature,
        "emit_notice": False,
        "allow_private_lan": True,
        **({"chat_template_kwargs": tpl} if tpl else {}),
        **options,
    }
    replies = parallel_map(
        lambda p: complete(parsed, p, **opts),
        prompts,
        workers=max_concurrency,
        label=label,
        unit="prompts",
        interval_s=interval_s,
        stream=stream,
    )
    return [r.text for r in replies], [r.finish_reason != "length" for r in replies]

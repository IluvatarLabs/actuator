"""Unified text completion across local HF, local CLIs, Anthropic, and OpenAI-compatible HTTP."""

from __future__ import annotations

import contextlib
import gc
import importlib
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal, install_command
from actuator.eval.providers._cli import _run_local_cli, require_cli_isolation
from actuator.eval.providers._http import (
    ProviderAmbiguousError,
    _PostSpendScope,
    discover_openai_model,
    extract_reported_usage_bounds,
    http_post_json,
)
from actuator.eval.providers._models import (
    ParsedProvider,
    emit_egress_notice,
    mask_pii_and_secrets,
    parse_provider_spec,
    require_capability,
)

__all__ = ["complete_text", "complete_text_with_usage", "unload_local_hf_models"]

_LOCAL_HF_LOCK = threading.Lock()
_LOCAL_HF_CACHE: dict[str, tuple[Any, Any, str]] = {}
_COMPLETE_OPTION_KEYS = frozenset(
    {
        "emit_notice",
        "max_retries",
        "required_capability",
        "allow_unisolated_cli",
        "reasoning_effort",
        "input_per_1m_usd",
        "output_per_1m_usd",
        "on_response",
    }
)


def _parse_provider_usage(
    raw_usage: Any,
    *,
    in_key: str,
    out_key: str,
    alt_in_key: str | None = None,
    alt_out_key: str | None = None,
) -> tuple[int, int, int, Literal["none", "exact", "ambiguous"]]:
    if raw_usage is None:
        return 0, 0, 0, "none"
    if not isinstance(raw_usage, Mapping):
        raise ProviderAmbiguousError(f"Expected usage object, got {type(raw_usage).__name__}")
    a_in = alt_in_key or ("prompt_tokens" if in_key == "input_tokens" else "input_tokens")
    a_out = alt_out_key or ("completion_tokens" if out_key == "output_tokens" else "output_tokens")
    p1 = raw_usage.get(in_key)
    p2 = raw_usage.get(a_in) if a_in != in_key else None
    c1 = raw_usage.get(out_key)
    c2 = raw_usage.get(a_out) if a_out != out_key else None
    t_raw = raw_usage.get("total_tokens")
    for key, val in ((in_key, p1), (a_in, p2), (out_key, c1), (a_out, c2), ("total_tokens", t_raw)):
        if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 0):
            raise ProviderAmbiguousError(
                f"Invalid usage field {key}={val!r}; expected non-negative int"
            )
    p_conflict = p1 is not None and p2 is not None and p1 != p2
    c_conflict = c1 is not None and c2 is not None and c1 != c2
    p_raw = max(p1, p2) if (p1 is not None and p2 is not None) else (p1 if p1 is not None else p2)
    c_raw = max(c1, c2) if (c1 is not None and c2 is not None) else (c1 if c1 is not None else c2)
    if p_conflict or c_conflict:
        p_tok = int(p_raw or 0)
        c_tok = int(c_raw or 0)
        if t_raw is not None and t_raw > p_tok + c_tok:
            c_tok = t_raw - p_tok
        return p_tok, c_tok, max(p_tok + c_tok, int(t_raw or 0)), "ambiguous"
    if p_raw is None and c_raw is None and t_raw is None:
        return 0, 0, 0, "none"
    if p_raw is not None and c_raw is not None:
        if t_raw is None or t_raw == p_raw + c_raw:
            return (
                (0, 0, 0, "none")
                if (p_raw == 0 and c_raw == 0)
                else (p_raw, c_raw, p_raw + c_raw, "exact")
            )
        return (
            (p_raw, c_raw, t_raw, "ambiguous")
            if t_raw < p_raw + c_raw
            else (p_raw, t_raw - p_raw, t_raw, "exact")
        )
    if p_raw is not None and t_raw is not None:
        return (
            (p_raw, 0, t_raw, "ambiguous")
            if t_raw < p_raw
            else (p_raw, t_raw - p_raw, t_raw, "exact" if t_raw > 0 else "none")
        )
    if c_raw is not None and t_raw is not None:
        return (
            (0, c_raw, t_raw, "ambiguous")
            if t_raw < c_raw
            else (t_raw - c_raw, c_raw, t_raw, "exact" if t_raw > 0 else "none")
        )
    if t_raw is not None:
        return (0, t_raw, t_raw, "exact") if t_raw > 0 else (0, 0, 0, "none")
    p_tok = int(p_raw or 0)
    c_tok = int(c_raw or 0)
    return p_tok, c_tok, p_tok + c_tok, "ambiguous"


def unload_local_hf_models() -> None:
    """Release any cached local Hugging Face judge/teacher models from memory."""
    with _LOCAL_HF_LOCK:
        if not _LOCAL_HF_CACHE:
            return
        _LOCAL_HF_CACHE.clear()
    gc.collect()
    with contextlib.suppress(Exception):
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _split_hf_model_and_revision(model_ref: str) -> tuple[str, str | None]:
    raw = model_ref.strip()
    if Path(raw).expanduser().exists():
        return str(Path(raw).expanduser()), None
    if "@" in raw and not raw.startswith(("/", "./", "../")):
        repo, rev = raw.rsplit("@", 1)
        if repo and rev:
            return repo, rev
    return raw, None


def _complete_local_hf(
    parsed: ParsedProvider,
    prompt: str,
    *,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    reasoning_effort: str | None = None,
) -> tuple[str, dict[str, int]]:
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
    except (ImportError, ModuleNotFoundError) as exc:
        missing = getattr(exc, "name", None) or "transformers/torch"
        raise ActuatorRefusal(
            f"Local model {parsed.model!r} requires PyTorch and transformers ({missing} is not installed). "
            f"Install the [trl] extra (`{install_command('trl')}`), or serve the model locally via "
            f"ollama/<model>, vllm/<model>, or {parsed.model}@http://host:port/v1.",
            code="engine_missing",
            facts={"model": parsed.model, "missing_module": missing},
        ) from exc

    model_id, revision = _split_hf_model_and_revision(parsed.model)
    cache_key = f"{model_id}@{revision or ''}"

    with _LOCAL_HF_LOCK:
        cached = _LOCAL_HF_CACHE.get(cache_key)
        if cached is None:
            if _LOCAL_HF_CACHE:
                _LOCAL_HF_CACHE.clear()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if torch.cuda.is_available():
                device = "cuda"
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                device = (
                    "mps"
                    if getattr(torch.backends, "mps", None) is not None
                    and torch.backends.mps.is_available()
                    else "cpu"
                )
                dtype = torch.float32
            load_kw: dict[str, Any] = {"revision": revision} if revision else {}
            tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, **load_kw)
            model = (
                transformers.AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **load_kw)
                .to(device)
                .eval()
            )
            cached = _LOCAL_HF_CACHE[cache_key] = (model, tokenizer, device)

        model, tokenizer, device = cached
        messages = (
            [{"role": "system", "content": system_prompt.strip()}]
            if system_prompt and system_prompt.strip()
            else []
        ) + [{"role": "user", "content": prompt}]
        if getattr(tokenizer, "chat_template", None):
            eff = str(reasoning_effort).strip() if reasoning_effort is not None else ""
            extra_tpl: dict[str, Any] = (
                (
                    {"enable_thinking": False}
                    if eff.lower() in ("off", "none")
                    else (
                        {"enable_thinking": True}
                        if eff.lower() == "on"
                        else {"reasoning_effort": eff}
                    )
                )
                if eff
                else {}
            )
            try:
                formatted = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, **extra_tpl
                )
            except TypeError:
                formatted = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
        else:
            formatted = (
                f"{system_prompt.strip()}\n\n{prompt}"
                if (system_prompt and system_prompt.strip())
                else prompt
            )

        encoded = {k: v.to(device) for k, v in tokenizer(formatted, return_tensors="pt").items()}
        input_len = int(encoded["input_ids"].shape[-1])
        gen_kw: dict[str, Any] = {
            "max_new_tokens": int(max_tokens),
            "do_sample": bool(temperature > 0.0),
        }
        if temperature > 0.0:
            gen_kw["temperature"] = float(temperature)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            gen_kw["pad_token_id"] = tokenizer.eos_token_id
        with torch.inference_mode():
            out_ids = model.generate(**encoded, **gen_kw)
        new_ids = out_ids[0][input_len:]
        c_tok = int(new_ids.shape[-1])
        return tokenizer.decode(new_ids, skip_special_tokens=True).strip(), {
            "prompt_tokens": input_len,
            "completion_tokens": c_tok,
            "total_tokens": input_len + c_tok,
        }


def _complete_anthropic(
    parsed: ParsedProvider,
    prompt: str,
    *,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout: float = 120.0,
    max_retries: int = 2,
    spend: _PostSpendScope | None = None,
) -> tuple[str, dict[str, int], Literal["none", "exact", "ambiguous"]]:
    if not parsed.api_key:
        raise ActuatorRefusal(
            (
                "Anthropic provider requires ANTHROPIC_API_KEY (or pass cli:claude to use "
                "your local Claude CLI subscription)."
            )
        )
    payload: dict[str, Any] = {
        "model": parsed.model,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "messages": [{"role": "user", "content": prompt}],
    }
    if system_prompt and system_prompt.strip():
        payload["system"] = system_prompt.strip()
    headers = {"x-api-key": parsed.api_key, "anthropic-version": "-".join(("2023", "06", "01"))}
    data = http_post_json(
        f"{parsed.base_url.rstrip('/')}/messages",
        payload,
        headers=headers,
        timeout=timeout,
        allow_loopback=True,
        max_retries=max_retries,
        _spend=spend,
    )
    if spend is not None:
        spend.record_reported_usage(
            *extract_reported_usage_bounds(
                data.get("usage"), in_key="input_tokens", out_key="output_tokens"
            )
        )
    text = "\n".join(
        str(b.get("text") or "")
        for b in (data.get("content") or [])
        if isinstance(b, Mapping) and b.get("type") == "text"
    ).strip()
    p_tok, c_tok, t_tok, u_status = _parse_provider_usage(
        data.get("usage"), in_key="input_tokens", out_key="output_tokens"
    )
    if not text and u_status == "none":
        raise ProviderAmbiguousError("Anthropic endpoint returned empty response without usage")
    return (
        text,
        {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": t_tok},
        u_status,
    )


def _complete_openai_compat(
    parsed: ParsedProvider,
    prompt: str,
    *,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout: float = 120.0,
    max_retries: int = 2,
    reasoning_effort: str | None = None,
    spend: _PostSpendScope | None = None,
) -> tuple[str, dict[str, int], Literal["none", "exact", "ambiguous"]]:
    model_name = parsed.model or discover_openai_model(
        parsed.base_url, api_key=parsed.api_key, timeout=timeout, allow_loopback=True
    )
    if spend is not None:
        spend.model = model_name
    base = parsed.base_url.rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    messages = (
        [{"role": "system", "content": system_prompt.strip()}]
        if system_prompt and system_prompt.strip()
        else []
    ) + [{"role": "user", "content": prompt}]
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    if reasoning_effort is not None and str(reasoning_effort).strip():
        payload["reasoning_effort"] = str(reasoning_effort).strip()
    data = http_post_json(
        url,
        payload,
        headers=({"Authorization": f"Bearer {parsed.api_key}"} if parsed.api_key else {}),
        timeout=timeout,
        allow_loopback=True,
        max_retries=max_retries,
        _spend=spend,
    )
    if spend is not None:
        spend.record_reported_usage(
            *extract_reported_usage_bounds(
                data.get("usage"), in_key="prompt_tokens", out_key="completion_tokens"
            )
        )
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], Mapping):
        raise ProviderAmbiguousError(f"Endpoint {url} returned empty choices")
    msg = choices[0].get("message") or {}
    if not isinstance(msg, Mapping):
        raise ProviderAmbiguousError(f"Endpoint {url} returned malformed message object")
    text = str(msg.get("content") or "")
    p_tok, c_tok, t_tok, u_status = _parse_provider_usage(
        data.get("usage"),
        in_key="prompt_tokens",
        out_key="completion_tokens",
        alt_in_key="input_tokens",
        alt_out_key="output_tokens",
    )
    if not text.strip() and u_status == "none":
        raise ProviderAmbiguousError(f"Endpoint {url} returned empty response without usage")
    return (
        text,
        {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": t_tok},
        u_status,
    )


def _extract_complete_options(
    options: Mapping[str, Any], fn_name: str
) -> tuple[bool, int, Any, bool, str | None, float | None, float | None, Any]:
    extra = set(options) - _COMPLETE_OPTION_KEYS
    if extra:
        raise TypeError(
            f"{fn_name}() got unexpected keyword argument(s): {', '.join(sorted(extra))}"
        )
    return (
        bool(options.get("emit_notice", True)),
        int(options.get("max_retries", 2)),
        options.get("required_capability"),
        bool(options.get("allow_unisolated_cli", False)),
        options.get("reasoning_effort"),
        options.get("input_per_1m_usd"),
        options.get("output_per_1m_usd"),
        options.get("on_response"),
    )


def complete_text_with_usage(
    spec: str | ParsedProvider,
    prompt: str,
    *,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout: float = 120.0,
    mask_pii: bool = False,
    **options: Any,
) -> tuple[str, dict[str, int]]:
    """Complete ``prompt`` through any supported provider and return ``(text, usage)``."""
    (
        emit_notice,
        max_retries,
        required_capability,
        allow_unisolated_cli,
        reasoning_effort,
        in_rate,
        out_rate,
        on_response,
    ) = _extract_complete_options(options, "complete_text_with_usage")
    parsed = spec if isinstance(spec, ParsedProvider) else parse_provider_spec(spec)
    if required_capability is not None:
        require_capability(parsed.raw_spec, required_capability)
    if parsed.kind == "cli":
        require_cli_isolation(parsed, allow_unisolated_cli=allow_unisolated_cli)
    if emit_notice:
        emit_egress_notice(parsed)

    final_prompt = prompt
    final_system = system_prompt
    if mask_pii:
        final_prompt, _ = mask_pii_and_secrets(final_prompt)
        if final_system:
            final_system, _ = mask_pii_and_secrets(final_system)

    from actuator.audit.spend import active_spend_ledger, is_local_endpoint

    est_in = max(1, (len(final_prompt) + len(final_system or "")) // 4 + 64)
    is_local = (
        parsed.kind in ("local_hf", "cli")
        or (not parsed.is_remote)
        or is_local_endpoint(parsed.raw_spec, base_url=parsed.base_url or None)
    )
    spend = _PostSpendScope(
        active_spend_ledger(),
        parsed.model or parsed.raw_spec,
        est_in=est_in,
        est_out=max(1, int(max_tokens)),
        is_local=is_local,
        base_url=parsed.base_url or None,
        input_per_1m_usd=in_rate,
        output_per_1m_usd=out_rate,
    )
    try:
        if parsed.kind in ("local_hf", "cli"):
            spend.reserve()
            text, usage = (
                _complete_local_hf(
                    parsed,
                    final_prompt,
                    system_prompt=final_system,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                )
                if parsed.kind == "local_hf"
                else _run_local_cli(
                    parsed,
                    final_prompt,
                    system_prompt=final_system,
                    timeout=timeout,
                    allow_unisolated_cli=allow_unisolated_cli,
                )
            )
            spend.record_reported_usage(
                *extract_reported_usage_bounds(
                    usage, in_key="prompt_tokens", out_key="completion_tokens"
                )
            )
            in_tok, out_tok, _, u_status = _parse_provider_usage(
                usage,
                in_key="prompt_tokens",
                out_key="completion_tokens",
                alt_in_key="input_tokens",
                alt_out_key="output_tokens",
            )
        elif parsed.kind == "anthropic":
            text, usage, u_status = _complete_anthropic(
                parsed,
                final_prompt,
                system_prompt=final_system,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                max_retries=max_retries,
                spend=spend,
            )
        else:
            text, usage, u_status = _complete_openai_compat(
                parsed,
                final_prompt,
                system_prompt=final_system,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                max_retries=max_retries,
                reasoning_effort=reasoning_effort,
                spend=spend,
            )
        if parsed.kind not in ("local_hf", "cli"):
            in_tok = int(usage.get("prompt_tokens") or 0)
            out_tok = int(usage.get("completion_tokens") or 0)
        parsed_cb = on_response(text) if callable(on_response) else None
    except BaseException as exc:
        spend.fail(exc)
        raise

    if u_status == "ambiguous" or (
        u_status == "none"
        and callable(on_response)
        and isinstance(parsed_cb, tuple)
        and parsed_cb[0] is None
    ):
        spend.retain(reported_in=in_tok, reported_out=out_tok, raise_on_budget=True)
    else:
        spend.settle(
            in_tok if u_status == "exact" else 0, out_tok if u_status == "exact" else 0, len(text)
        )
    return text, usage


def complete_text(
    spec: str | ParsedProvider,
    prompt: str,
    *,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout: float = 120.0,
    mask_pii: bool = False,
    **options: Any,
) -> str:
    """Unified text completion across local models, local CLIs, local servers, and BYO HTTP APIs."""
    _extract_complete_options(options, "complete_text")
    return complete_text_with_usage(
        spec,
        prompt,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        mask_pii=mask_pii,
        **options,
    )[0]

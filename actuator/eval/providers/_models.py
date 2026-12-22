"""Provider spec parsing, capabilities, family/size guards, PII masking, and egress notices."""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TextIO

from actuator.errors import ActuatorRefusal
from actuator.eval.providers._cli import CLI_PROVIDERS, ISOLATED_CLI_PROVIDERS, _CLI_PROVIDER_IDS
from actuator.eval.providers._http import _is_loopback_url

__all__ = [
    "CapabilityName",
    "DEFAULT_ANTHROPIC_BASE_URL",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_OPENAI_BASE_URL",
    "DEFAULT_OPENROUTER_BASE_URL",
    "DEFAULT_VLLM_BASE_URL",
    "ParsedProvider",
    "ProviderCapabilities",
    "_same_model_family",
    "detect_model_capabilities",
    "emit_egress_notice",
    "estimate_model_params_billions",
    "is_known_local_hf_model",
    "is_qwen3guard_model",
    "mask_pii_and_secrets",
    "parse_provider_spec",
    "provider_egress_notice",
    "require_capability",
    "same_model_family",
    "validate_judge_against_policy",
]

CapabilityName = Literal["safety_refusal", "pairwise", "rubric_facts", "generation"]

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_VLLM_BASE_URL = "http://localhost:8000/v1"

_EMITTED_NOTICES: set[str] = set()
_QWEN3GUARD_RE = re.compile(r"qwen3[-_]?guard", re.IGNORECASE)
_GPT_OSS_SAFEGUARD_RE = re.compile(r"gpt[-_]?oss[-_]?safeguard", re.IGNORECASE)
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(?:@[A-Za-z0-9._/-]+)?$")
_HF_CACHE_MODELS_RE = re.compile(r"models--([^/\\]+)--([^/\\]+)")
_HF_CACHE_SINGLE_MODEL_RE = re.compile(r"(?:^|[/\\])models--([^/\\]+)(?:[/\\]|$)")
_VENDOR_MODEL_PREFIX_RE = re.compile(
    r"^(?:(?:meta|nvidia)[-_]+(?=(?:llama)(?:[-_.\d]|$))|google[-_]+(?=(?:gemma|gemini)(?:[-_.\d]|$))"
    r"|alibaba[-_]+(?=(?:qwen|qwq)(?:[-_.\d]|$))|mistralai[-_]+(?=(?:mistral|mixtral|codestral|devstral|ministral|pixtral)(?:[-_.\d]|$))"
    r"|openai[-_]+(?=(?:gpt|chatgpt|o[134])(?:[-_.\d]|$))|anthropic[-_]+(?=(?:claude)(?:[-_.\d]|$))"
    r"|microsoft[-_]+(?=(?:phi)(?:[-_.\d]|$))|xai[-_]+(?=(?:grok)(?:[-_.\d]|$))"
    r"|cohere[-_]+(?=(?:command)(?:[-_.\d]|$))|allenai[-_]+(?=(?:olmo)(?:[-_.\d]|$)))",
    re.IGNORECASE,
)
_MOE_PARAMS_RE = re.compile(r"(?<![A-Za-z0-9])(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*[bB](?![A-Za-z0-9])")
_BILLIONS_PARAMS_RE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)\s*[bB](?![A-Za-z0-9])")
_MILLIONS_PARAMS_RE = re.compile(r"(?<![A-Za-z0-9])(\d{2,3}(?:\.\d+)?)\s*[mM](?![A-Za-z0-9])")


@dataclass(frozen=True)
class ProviderCapabilities:
    """Explicit capabilities declared by a judge or teacher provider/model."""

    safety_refusal: bool = True
    pairwise: bool = True
    rubric_facts: bool = True
    generation: bool = True

    def supports(self, capability: CapabilityName) -> bool:
        return bool(getattr(self, capability, False))

    def as_dict(self) -> dict[str, bool]:
        return {
            "safety_refusal": self.safety_refusal,
            "pairwise": self.pairwise,
            "rubric_facts": self.rubric_facts,
            "generation": self.generation,
        }


@dataclass(frozen=True)
class ParsedProvider:
    """Resolved provider backend specification."""

    raw_spec: str
    kind: Literal["local_hf", "cli", "ollama", "vllm", "anthropic", "openai_compat"]
    model: str
    cli_id: str | None = None
    base_url: str = ""
    api_key: str = ""
    capabilities: ProviderCapabilities = ProviderCapabilities()
    is_remote: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "raw_spec": self.raw_spec,
            "kind": self.kind,
            "model": self.model,
            "cli_id": self.cli_id,
            "base_url": self.base_url,
            "is_remote": self.is_remote,
            "capabilities": self.capabilities.as_dict(),
        }


def is_qwen3guard_model(model_or_spec: str) -> bool:
    """Return True if ``model_or_spec`` names a ``Qwen3Guard`` classifier model."""
    return bool(_QWEN3GUARD_RE.search(model_or_spec or ""))


def is_known_local_hf_model(model_or_spec: str) -> bool:
    """Return True for built-in local HF guard models (Qwen3Guard, gpt-oss-safeguard)."""
    raw = (model_or_spec or "").strip()
    return bool(raw and (_QWEN3GUARD_RE.search(raw) or _GPT_OSS_SAFEGUARD_RE.search(raw)))


def _looks_like_local_path(value: str) -> bool:
    raw = (value or "").strip()
    if not raw:
        return False
    if raw.startswith(("/", "./", "../", "~/", "~\\")) or re.match(r"^[A-Za-z]:[\\/]", raw):
        return True
    try:
        return Path(raw).expanduser().exists()
    except OSError:
        return False


def detect_model_capabilities(model_or_spec: str) -> ProviderCapabilities:
    """Return declared :class:`ProviderCapabilities` for ``model_or_spec``."""
    if is_qwen3guard_model(model_or_spec):
        return ProviderCapabilities(
            safety_refusal=True, pairwise=False, rubric_facts=False, generation=False
        )
    return ProviderCapabilities()


def require_capability(
    spec_or_model: str, capability: CapabilityName, *, context: str = ""
) -> None:
    """Refuse with a clear remedy if ``spec_or_model`` does not support ``capability``."""
    caps = detect_model_capabilities(spec_or_model)
    if caps.supports(capability):
        return
    where = f" for {context}" if context else ""
    if is_qwen3guard_model(spec_or_model):
        raise ActuatorRefusal(
            f"{spec_or_model!r} is a Qwen3Guard safety/refusal classifier and cannot be used{where} "
            f"(requested capability: {capability}; Qwen3Guard only supports safety_refusal classification). "
            f"Choose a general-purpose judge instead, such as cli:claude, cli:codex, cli:agy, "
            f"ollama/<model>, vllm/<model>, or an API model (for example openai/gpt-4o-mini or anthropic/claude-sonnet-4-5).",
            code="refused",
            facts={
                "spec": spec_or_model,
                "requested_capability": capability,
                "capabilities": caps.as_dict(),
            },
        )
    raise ActuatorRefusal(
        f"Provider {spec_or_model!r} does not support capability {capability!r}{where}.",
        code="refused",
        facts={
            "spec": spec_or_model,
            "requested_capability": capability,
            "capabilities": caps.as_dict(),
        },
    )


def _clean_spec_for_family(spec: str) -> str:
    text = str(spec).strip().split("?", 1)[0].strip()
    lower = text.lower()
    for prefix in ("judge:group:ollama:", "judge:ollama:", "ollama:"):
        if lower.startswith(prefix):
            return prefix[:-1] + "/" + text[len(prefix) :]
    return text


def _same_model_family(spec_a: str, spec_b: str) -> tuple[bool, str]:
    """Return ``(True, family)`` if ``spec_a`` and ``spec_b`` belong to the same model family."""
    from actuator.recipes.compat import _model_family

    norm_a, fam_a = _model_family(_clean_spec_for_family(spec_a))
    norm_b, fam_b = _model_family(_clean_spec_for_family(spec_b))
    if not norm_a or not norm_b:
        return False, ""
    if norm_a == norm_b or (fam_a and fam_a == fam_b):
        return True, fam_a or norm_a
    return False, ""


same_model_family = _same_model_family


def _canonicalize_model_leaf(identifier: str) -> str:
    cleaned = str(identifier or "").strip().replace("\\", "/").rstrip("/")
    if not cleaned:
        return ""
    org, sep, leaf = cleaned.rpartition("/")
    canon_leaf = _VENDOR_MODEL_PREFIX_RE.sub("", leaf.strip())
    return f"{org}{sep}{canon_leaf}" if sep else canon_leaf


def _extract_hf_cache_repo(raw: str) -> str | None:
    m = _HF_CACHE_MODELS_RE.search(raw)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    m = _HF_CACHE_SINGLE_MODEL_RE.search(raw)
    if m:
        return m.group(1)
    return None


def _normalize_model_identifier(spec: str) -> str:
    raw = str(spec or "").strip()
    for prefix in ("judge:group:", "judge:"):
        if raw.lower().startswith(prefix):
            raw = raw[len(prefix) :].strip()
    raw = raw.split("?", 1)[0].strip()
    if not raw:
        return ""
    lower = raw.lower()
    if "#" in raw and lower.startswith(("http://", "https://", "vllm://", "ollama://")):
        raw = raw.split("#", 1)[1].strip()
        lower = raw.lower()
    if "@http://" in lower or "@https://" in lower:
        raw = raw[: lower.find("@http")].strip()
        lower = raw.lower()
    elif lower.startswith(
        ("vllm://http://", "vllm://https://", "ollama://http://", "ollama://https://")
    ):
        path_tail = (
            urllib.parse.urlparse(raw.split("://", 1)[1]).path.strip("/").removeprefix("v1/")
        )
        if path_tail and path_tail != "v1":
            raw = path_tail
            lower = path_tail.lower()
    if lower.startswith("cli:"):
        tail = raw[4:].strip().rstrip("/\\")
        if "/" not in tail:
            return _canonicalize_model_leaf(tail)
        cli_id, model_part = (s.strip().rstrip("/\\") for s in tail.split("/", 1))
        if not model_part:
            return cli_id.lower()
        if cli_id.lower() in ("claude", "gemini") and cli_id.lower() not in model_part.lower():
            return _canonicalize_model_leaf(f"{cli_id.lower()}-{model_part}")
        return _canonicalize_model_leaf(model_part)
    for prefix in (
        "local:",
        "hf:",
        "ollama:",
        "ollama/",
        "vllm/",
        "openai/",
        "anthropic/",
        "openrouter/",
    ):
        if lower.startswith(prefix):
            raw = raw[len(prefix) :].strip()
            break
    raw = raw.rstrip("/\\")
    if not raw:
        return ""
    if "@" in raw and not raw.startswith(("/", "./", "../", "~")):
        raw = raw.rpartition("@")[0].strip().rstrip("/\\")
    cached = _extract_hf_cache_repo(raw)
    if cached:
        return _canonicalize_model_leaf(cached)
    if _looks_like_local_path(raw):
        p = Path(raw).expanduser()
        cfg_path = (
            p / "config.json" if p.is_dir() else (p.parent / "config.json" if p.is_file() else None)
        )
        if cfg_path and cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cfg = None
            name_or_path = (
                str(cfg.get("_name_or_path") or "").strip() if isinstance(cfg, Mapping) else ""
            )
            if name_or_path:
                nested = _extract_hf_cache_repo(name_or_path)
                if nested:
                    return _canonicalize_model_leaf(nested)
                if (
                    not _looks_like_local_path(name_or_path)
                    and not _BILLIONS_PARAMS_RE.search(p.name.lower())
                    and not _MOE_PARAMS_RE.search(p.name.lower())
                ):
                    return _canonicalize_model_leaf(name_or_path)
    return _canonicalize_model_leaf(raw)


def estimate_model_params_billions(model_or_spec: str) -> float | None:
    """Estimate total parameters in billions from a model identifier (stdlib-only)."""
    cleaned = _normalize_model_identifier(model_or_spec).rstrip("/\\")
    if not cleaned:
        return None
    base = re.split(r"[/\\]", cleaned)[-1].strip() or cleaned
    m = _MOE_PARAMS_RE.search(base)
    if m:
        total = float(m.group(1)) * float(m.group(2))
        if total > 0.0:
            return round(total, 4)
    cleaned_base = re.sub(r"(?<![A-Za-z0-9])[aA]\d+(?:\.\d+)?[bB](?![A-Za-z0-9])", "", base)
    cleaned_base = re.sub(
        r"(?<![A-Za-z0-9])(?:IQ|UD-Q|Q)\d+_[A-Za-z0-9_]+(?![A-Za-z0-9])",
        "",
        cleaned_base,
        flags=re.IGNORECASE,
    )
    b_vals = [
        float(m.group(1))
        for m in _BILLIONS_PARAMS_RE.finditer(cleaned_base)
        if float(m.group(1)) > 0.0
    ]
    if b_vals:
        return round(max(b_vals), 4)
    m_vals = [
        float(m.group(1)) / 1000.0
        for m in _MILLIONS_PARAMS_RE.finditer(cleaned_base)
        if 10.0 <= float(m.group(1)) < 1000.0
    ]
    if m_vals:
        return round(max(m_vals), 4)
    return None


def validate_judge_against_policy(
    judge_model: str,
    policy_model: str,
    *,
    judge_params_b: float | None = None,
    policy_params_b: float | None = None,
    allow_smaller_judge: bool = False,
    context: str = "",
) -> None:
    """Refuse same-family or weaker-than-policy judges before loading weights or calling HTTP."""
    judge_raw = str(judge_model or "").strip()
    policy_raw = str(policy_model or "").strip()
    if not judge_raw or not policy_raw:
        return
    where = f" for {context}" if context else ""
    same, family = _same_model_family(
        _normalize_model_identifier(judge_raw), _normalize_model_identifier(policy_raw)
    )
    if same:
        msg = (
            f"Refusing same-family judge {judge_raw!r} for policy {policy_raw!r}{where} "
            f"(both belong to model family {family!r}). Pick a judge from a different model family than the policy being trained."
        )
        raise ActuatorRefusal(
            msg,
            code="incompatible",
            facts={
                "reason": "judge_same_family_as_policy",
                "judge_model": judge_raw,
                "policy_model": policy_raw,
                "family": family,
                "plain": msg,
            },
        )
    if not allow_smaller_judge:
        j_size = (
            float(judge_params_b)
            if judge_params_b is not None
            else estimate_model_params_billions(judge_raw)
        )
        p_size = (
            float(policy_params_b)
            if policy_params_b is not None
            else estimate_model_params_billions(policy_raw)
        )
        if j_size is not None and p_size is not None and j_size < p_size:
            msg = (
                f"Refusing weaker judge {judge_raw!r} (~{j_size:g}B params) for larger policy {policy_raw!r} (~{p_size:g}B params){where}: "
                f"a judge smaller than the policy causes weak-judge supervision inversion. Use a non-same-family judge at least "
                f"as large as the policy (or a frontier API/CLI judge)."
            )
            raise ActuatorRefusal(
                msg,
                code="incompatible",
                facts={
                    "reason": "judge_smaller_than_policy",
                    "judge_model": judge_raw,
                    "policy_model": policy_raw,
                    "judge_params_b": j_size,
                    "policy_params_b": p_size,
                    "plain": msg,
                },
            )


def mask_pii_and_secrets(text: str) -> tuple[str, dict[str, int]]:
    """Redact all supported secret and PII classes via :mod:`actuator.net.redact`."""
    from actuator.net.redact import mask_pii_and_secrets as _mask

    return _mask(text)


def _normalize_v1_url(url: str) -> str:
    base = url.strip().rstrip("/")
    return f"{base}/v1" if urllib.parse.urlparse(base).path in ("", "/") else base


def _norm_base_url(url: str) -> str:
    cleaned = (url or "").strip().rstrip("/")
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except ValueError:
        return cleaned.lower()
    if not parsed.scheme or not parsed.netloc:
        return cleaned.lower()
    return urllib.parse.urlunparse(
        (parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), "", "", "")
    )


def _parse_server_uri(inner: str, base_url: str | None) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(inner)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    path_part = parsed.path.lstrip("/")
    if "#" in inner:
        url_part, model = inner.split("#", 1)
        return _normalize_v1_url(base_url or url_part), model.strip()
    if path_part and not path_part.startswith("v1"):
        return _normalize_v1_url(base_url or origin), path_part.strip()
    return _normalize_v1_url(base_url or inner), ""


def _parse_cli_spec(spec: str, target: str) -> ParsedProvider:
    rest = target.removeprefix("cli:").strip()
    if not rest:
        raise ActuatorRefusal(
            (
                "cli: must name a local CLI provider (cli:claude, cli:codex, cli:agy, "
                "cli:gemini, or cli:opencode)."
            )
        )
    sep = "/" if "/" in rest else (":" if ":" in rest else "")
    cli_id, cli_model = (s.strip() for s in rest.split(sep, 1)) if sep else (rest.strip(), "")
    cli_id = cli_id.lower()
    if cli_id not in _CLI_PROVIDER_IDS:
        valid = ", ".join(f"cli:{item['id']}" for item in CLI_PROVIDERS)
        raise ActuatorRefusal(
            f"Unknown local CLI provider {cli_id!r}. Supported CLI providers: {valid}."
        )
    return ParsedProvider(
        raw_spec=spec,
        kind="cli",
        model=cli_model,
        cli_id=cli_id,
        base_url=f"cli://{cli_id}",
        capabilities=detect_model_capabilities(cli_model or target),
        is_remote=True,
    )


def _resolve_openai_key(resolved_url: str, api_key: str | None, *, has_inline_url: bool) -> str:
    if api_key is not None:
        return api_key
    if not has_inline_url:
        return os.environ.get("ACTUATOR_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    norm = _norm_base_url(resolved_url)
    env_judge = (os.environ.get("ACTUATOR_JUDGE_BASE_URL") or "").strip()
    env_openai = (os.environ.get("OPENAI_BASE_URL") or "").strip()
    if env_judge and norm == _norm_base_url(env_judge):
        return os.environ.get("ACTUATOR_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if norm == _norm_base_url(DEFAULT_OPENAI_BASE_URL) or (
        env_openai and norm == _norm_base_url(env_openai)
    ):
        return os.environ.get("OPENAI_API_KEY") or ""
    return ""


def _parse_prefixed_spec(
    spec: str, target: str, api_key: str | None, base_url: str | None
) -> ParsedProvider | None:
    def _http_prov(
        kind: Literal["ollama", "vllm", "anthropic", "openai_compat"],
        model: str,
        url: str,
        key: str,
    ) -> ParsedProvider:
        return ParsedProvider(
            raw_spec=spec,
            kind=kind,
            model=model,
            base_url=url,
            api_key=key,
            capabilities=detect_model_capabilities(model or target),
            is_remote=not _is_loopback_url(url),
        )

    if target.startswith("cli:"):
        return _parse_cli_spec(spec, target)
    if target.startswith(("local:", "hf:")):
        prefix = "local:" if target.startswith("local:") else "hf:"
        local_model = target.removeprefix(prefix).strip()
        if not local_model:
            raise ActuatorRefusal(
                (
                    f"{prefix} must name a Hugging Face repo ID or local model directory (for "
                    f"example {prefix}Qwen/Qwen3Guard-Gen-0.6B)."
                )
            )
        return ParsedProvider(
            raw_spec=spec,
            kind="local_hf",
            model=local_model,
            base_url="local://transformers",
            capabilities=detect_model_capabilities(local_model),
        )
    if target.startswith("vllm://"):
        inner = target.removeprefix("vllm://").strip()
        inline = inner.startswith(("http://", "https://"))
        url, model = (
            _parse_server_uri(inner, base_url)
            if inline
            else (
                _normalize_v1_url(
                    base_url
                    or os.environ.get("ACTUATOR_JUDGE_BASE_URL")
                    or os.environ.get("VLLM_BASE_URL")
                    or DEFAULT_VLLM_BASE_URL
                ),
                inner,
            )
        )
        if api_key is not None:
            key = api_key
        elif inline:
            norm = _norm_base_url(url)
            matches_env = any(
                (raw := (os.environ.get(var) or "").strip())
                and norm == _norm_base_url(_normalize_v1_url(raw))
                for var in ("ACTUATOR_JUDGE_BASE_URL", "VLLM_BASE_URL")
            )
            key = (os.environ.get("ACTUATOR_JUDGE_API_KEY") or "EMPTY") if matches_env else "EMPTY"
        else:
            key = os.environ.get("ACTUATOR_JUDGE_API_KEY") or "EMPTY"
        return _http_prov("vllm", model, url, key)
    if target.startswith("ollama://"):
        inner = target.removeprefix("ollama://").strip()
        url, model = (
            _parse_server_uri(inner, base_url)
            if inner.startswith(("http://", "https://"))
            else (
                _normalize_v1_url(
                    base_url
                    or os.environ.get("OLLAMA_BASE_URL")
                    or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
                ),
                inner,
            )
        )
        return _http_prov("ollama", model, url, "ollama" if api_key is None else api_key)
    if target.startswith(("ollama/", "ollama:")):
        url = _normalize_v1_url(
            base_url
            or os.environ.get("OLLAMA_BASE_URL")
            or os.environ.get("OLLAMA_HOST")
            or DEFAULT_OLLAMA_BASE_URL
        )
        return _http_prov(
            "ollama", target[7:].strip(), url, "ollama" if api_key is None else api_key
        )
    if target.startswith("vllm/"):
        url = _normalize_v1_url(
            base_url
            or os.environ.get("ACTUATOR_JUDGE_BASE_URL")
            or os.environ.get("VLLM_BASE_URL")
            or DEFAULT_VLLM_BASE_URL
        )
        return _http_prov(
            "vllm",
            target.removeprefix("vllm/").strip(),
            url,
            api_key
            if api_key is not None
            else (os.environ.get("ACTUATOR_JUDGE_API_KEY") or "EMPTY"),
        )
    if target.startswith("anthropic/"):
        url = (
            base_url or os.environ.get("ANTHROPIC_BASE_URL") or DEFAULT_ANTHROPIC_BASE_URL
        ).rstrip("/")
        return _http_prov(
            "anthropic",
            target.removeprefix("anthropic/").strip(),
            url,
            api_key
            if api_key is not None
            else (
                os.environ.get("ANTHROPIC_API_KEY")
                or os.environ.get("ACTUATOR_JUDGE_API_KEY")
                or ""
            ),
        )
    if target.startswith("openrouter/"):
        url = (
            base_url or os.environ.get("OPENROUTER_BASE_URL") or DEFAULT_OPENROUTER_BASE_URL
        ).rstrip("/")
        return _http_prov(
            "openai_compat",
            target.removeprefix("openrouter/").strip(),
            url,
            api_key
            if api_key is not None
            else (
                os.environ.get("OPENROUTER_API_KEY")
                or os.environ.get("ACTUATOR_JUDGE_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or ""
            ),
        )
    return None


def parse_provider_spec(
    spec: str, *, api_key: str | None = None, base_url: str | None = None
) -> ParsedProvider:
    """Parse any local HF, local CLI, local server, or BYO HTTP API provider specification."""
    target = (spec or "").strip().removeprefix("judge:").strip()
    if not target:
        raise ActuatorRefusal(
            "Empty provider specification. Pass a local model (local:<model>, ollama/<model>, "
            "vllm/<model>), isolated CLI (cli:claude), or API model (openai/gpt-4o-mini)."
        )
    prefixed = _parse_prefixed_spec(spec, target, api_key, base_url)
    if prefixed:
        return prefixed

    explicit_url = base_url.strip() if isinstance(base_url, str) and base_url.strip() else None
    resolved_url = explicit_url
    model = target
    has_inline = False
    if target.startswith(("http://", "https://")):
        has_inline = True
        resolved_url, model = target.split("#", 1) if "#" in target else (target, "")
    elif "@http://" in target or "@https://" in target:
        has_inline = True
        model, resolved_url = target.rsplit("@", 1)

    if not has_inline and explicit_url is None:
        if is_known_local_hf_model(target):
            return ParsedProvider(
                raw_spec=spec,
                kind="local_hf",
                model=target,
                base_url="local://transformers",
                capabilities=detect_model_capabilities(target),
            )
        if _looks_like_local_path(target):
            return ParsedProvider(
                raw_spec=spec,
                kind="local_hf",
                model=str(Path(target).expanduser()),
                base_url="local://transformers",
                capabilities=detect_model_capabilities(target),
            )
        if target.startswith("openai/"):
            model = target.removeprefix("openai/").strip()
        elif "/" in target:
            if _HF_REPO_ID_RE.fullmatch(target):
                return ParsedProvider(
                    raw_spec=spec,
                    kind="local_hf",
                    model=target,
                    base_url="local://transformers",
                    capabilities=detect_model_capabilities(target),
                )
            raise ActuatorRefusal(
                f"Unrecognized provider specification {spec!r}. Slash-separated specs without a known provider prefix never default "
                f"to OpenAI API. Pass local:<model>, hf:<owner/repo>, ollama/<model>, vllm/<model>, openai/<model>, "
                f"anthropic/<model>, openrouter/<model>, cli:claude, or <model>@http://host:port/v1.",
                code="refused",
                facts={"spec": spec},
            )
    elif target.startswith("openai/") and not is_known_local_hf_model(target):
        model = target.removeprefix("openai/").strip()

    final_url = (
        resolved_url
        or os.environ.get("ACTUATOR_JUDGE_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or DEFAULT_OPENAI_BASE_URL
    ).rstrip("/")
    final_key = _resolve_openai_key(final_url, api_key, has_inline_url=has_inline)
    return ParsedProvider(
        raw_spec=spec,
        kind="openai_compat",
        model=model.strip(),
        base_url=final_url,
        api_key=final_key,
        capabilities=detect_model_capabilities(model or target),
        is_remote=not _is_loopback_url(final_url),
    )


def provider_egress_notice(spec_or_provider: str | ParsedProvider) -> str | None:
    """Return a clear data-egress notice whenever a remote API or local CLI is selected."""
    parsed = (
        spec_or_provider
        if isinstance(spec_or_provider, ParsedProvider)
        else parse_provider_spec(spec_or_provider)
    )
    if parsed.kind == "cli":
        model_note = f" (model: {parsed.model})" if parsed.model else ""
        mode_note = (
            "headless zero-tool isolated mode"
            if parsed.cli_id in ISOLATED_CLI_PROVIDERS
            else "headless CLI mode (unisolated opt-in)"
        )
        return (
            "Provider notice: prompts will be sent through your local CLI subscription ("
            f"{parsed.cli_id}{model_note}, {mode_note}). Pass --mask-pii to redact detected "
            "secrets/PII before sending."
        )
    if parsed.is_remote:
        host = urllib.parse.urlparse(parsed.base_url).netloc or parsed.base_url
        return (
            f"Provider notice: prompts will be sent to remote API endpoint {host} (model: "
            f"{parsed.model or 'server-default'}). Pass --mask-pii to redact detected "
            "secrets/PII before sending."
        )
    return None


def emit_egress_notice(
    spec_or_provider: str | ParsedProvider, *, stream: TextIO | None = None, once: bool = True
) -> str | None:
    """Print the egress notice (once per unique message by default) to stderr."""
    notice = provider_egress_notice(spec_or_provider)
    if notice is None or (once and notice in _EMITTED_NOTICES):
        return notice
    _EMITTED_NOTICES.add(notice)
    print(f"  {notice}", file=sys.stderr if stream is None else stream)
    return notice

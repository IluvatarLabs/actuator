"""Read a provider spec (local model, CLI, local server, or API) and validate capability/policy."""

from __future__ import annotations

import os
import re
import sys
import urllib.parse
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, NamedTuple

from actuator.errors import ActuatorRefusal
from actuator.eval.providers._cli import CLI_PROVIDERS, ISOLATED_CLI_PROVIDERS
from actuator.io.atomic import read_json
from actuator.net.ssrf import is_loopback_host

CapabilityName = Literal["safety_refusal", "pairwise", "rubric_facts", "generation"]
ProviderKind = Literal["local_hf", "cli", "ollama", "vllm", "anthropic", "openai_compat"]

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_COMPANY_ENDPOINTS: dict[str, tuple[str, str, str]] = {
    "OPENAI_API_KEY": ("OpenAI", DEFAULT_OPENAI_BASE_URL, "OPENAI_BASE_URL"),
    "ANTHROPIC_API_KEY": ("Anthropic", DEFAULT_ANTHROPIC_BASE_URL, "ANTHROPIC_BASE_URL"),
    "OPENROUTER_API_KEY": ("OpenRouter", DEFAULT_OPENROUTER_BASE_URL, "OPENROUTER_BASE_URL"),
}
_LOCAL = "local://transformers"
LOCAL_JUDGES = {
    "qwen3guard-0.6b": "Qwen/Qwen3Guard-Gen-0.6B",
    "qwen3guard-4b": "Qwen/Qwen3Guard-Gen-4B",
    "gpt-oss-safeguard-20b": "openai/gpt-oss-safeguard-20b",
}
_EMITTED_NOTICES: set[str] = set()
_QWEN3GUARD_RE = re.compile(r"qwen3[-_]?guard", re.IGNORECASE)
_SAFEGUARD_RE = re.compile(r"gpt[-_]?oss[-_]?safeguard", re.IGNORECASE)
_REASONING_RE = re.compile(
    r"gpt[-_]?oss|safeguard|qwq|deepseek[-_]?r1|thinking|reasoner|qwen3|\bo[134](?:[-_.]|$)",
    re.IGNORECASE,
)
_HF_REPO_RE = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(?:@[A-Za-z0-9._/-]+)?")
_HOST_PORT_RE = re.compile(r"(?:[A-Za-z0-9.-]+|\[[0-9A-Fa-f:]+\]):\d{1,5}(?=[/#]|$)")
_HF_CACHE_RE = re.compile(r"(?:^|[/\\])models--([^/\\]+?)(?:--([^/\\]+))?(?:[/\\]|$)")
_VENDOR_PREFIX_RE = re.compile(
    r"^(?:(?:meta|nvidia)[-_]+(?=llama)|google[-_]+(?=gemma|gemini)|alibaba[-_]+(?=qwen|qwq)"
    r"|mistralai[-_]+(?=mistral|mixtral|codestral|devstral|ministral|pixtral)"
    r"|openai[-_]+(?=gpt|chatgpt|o[134])|anthropic[-_]+(?=claude)|microsoft[-_]+(?=phi)"
    r"|xai[-_]+(?=grok)|cohere[-_]+(?=command)|allenai[-_]+(?=olmo))(?=[A-Za-z]+(?:[-_.\d]|$))",
    re.IGNORECASE,
)
_SIZE = r"(?<![A-Za-z0-9]){}(?![A-Za-z0-9])"
_MOE_RE = re.compile(_SIZE.format(r"(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*[bB]"))
_BILLIONS_RE = re.compile(_SIZE.format(r"(\d+(?:\.\d+)?)\s*[bB]"))
_MILLIONS_RE = re.compile(_SIZE.format(r"(\d{2,3}(?:\.\d+)?)\s*[mM]"))
_NOT_A_SIZE_RE = re.compile(
    _SIZE.format(r"(?:[aA]\d+(?:\.\d+)?[bB]|(?:IQ|UD-Q|Q)\d+_[A-Za-z0-9_]+)"), re.I
)
_FAMILIES = {
    **dict.fromkeys(("gpt-", "gpt4", "gpt5", "chatgpt", "o1", "o3", "o4"), "openai"),
    **dict.fromkeys(("mixtral", "codestral", "devstral", "ministral", "pixtral"), "mistral"),
    "qwq": "qwen",
    "c4ai-command": "command",
    "moonshot": "kimi",
    "chatglm": "glm",
}
_KNOWN = re.compile(
    "claude|command|deepseek|gemini|gemma|glm|grok|kimi|llama|minimax|mistral|nova|olmo|qwen"
)


class _Service(NamedTuple):
    kind: ProviderKind
    prefixes: tuple[str, ...]
    url_env: tuple[str, ...]
    default_url: str
    key_env: tuple[str, ...]
    default_key: str
    adds_v1: bool


_SERVICES: tuple[_Service, ...] = (
    _Service(
        "vllm",
        ("vllm://", "vllm/"),
        ("ACTUATOR_JUDGE_BASE_URL", "VLLM_BASE_URL"),
        "http://localhost:8000/v1",
        ("ACTUATOR_JUDGE_API_KEY",),
        "EMPTY",
        True,
    ),
    _Service(
        "ollama",
        ("ollama://", "ollama/", "ollama:"),
        ("OLLAMA_BASE_URL", "OLLAMA_HOST"),
        "http://localhost:11434/v1",
        (),
        "ollama",
        True,
    ),
    _Service(
        "anthropic",
        ("anthropic/",),
        ("ANTHROPIC_BASE_URL",),
        DEFAULT_ANTHROPIC_BASE_URL,
        ("ANTHROPIC_API_KEY", "ACTUATOR_JUDGE_API_KEY"),
        "",
        True,
    ),
    _Service(
        "openai_compat",
        ("openrouter/",),
        ("OPENROUTER_BASE_URL",),
        DEFAULT_OPENROUTER_BASE_URL,
        ("OPENROUTER_API_KEY", "ACTUATOR_JUDGE_API_KEY"),
        "",
        False,
    ),
)


@dataclass(frozen=True)
class ProviderCapabilities:
    safety_refusal: bool = True
    pairwise: bool = True
    rubric_facts: bool = True
    generation: bool = True


@dataclass(frozen=True)
class ParsedProvider:
    raw_spec: str
    kind: ProviderKind
    model: str
    cli_id: str | None = None
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    capabilities: ProviderCapabilities = ProviderCapabilities()
    is_remote: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if k != "api_key"}


def is_qwen3guard_model(spec: str) -> bool:
    return bool(_QWEN3GUARD_RE.search(spec or ""))


def _is_local_guard_model(spec: str) -> bool:
    return is_qwen3guard_model(spec) or bool(_SAFEGUARD_RE.search(spec or ""))


def is_reasoning_judge(spec: str, reasoning_effort: str | None = None) -> bool:
    effort = str(reasoning_effort or "").strip().lower()
    if effort in ("off", "none", "false"):
        return bool(_SAFEGUARD_RE.search(spec or ""))
    return bool(effort) or (
        not is_qwen3guard_model(spec) and bool(_REASONING_RE.search(spec or ""))
    )


def _capabilities(spec: str) -> ProviderCapabilities:
    return (
        ProviderCapabilities(pairwise=False, rubric_facts=False, generation=False)
        if is_qwen3guard_model(spec)
        else ProviderCapabilities()
    )


def require_capability(spec: str, capability: CapabilityName, *, context: str = "") -> None:
    able = _capabilities(spec)
    if getattr(able, capability, False):
        return
    where = f" for {context}" if context else ""
    raise ActuatorRefusal(
        f"{spec!r} is a Qwen3Guard safety/refusal classifier and cannot be used{where} "
        f"(requested capability: {capability}; Qwen3Guard only supports safety_refusal "
        "classification). Choose a general-purpose judge instead, such as cli:claude, cli:codex, "
        "cli:agy, ollama/<model>, vllm/<model>, or an API model (for example openai/gpt-4o-mini "
        "or anthropic/claude-sonnet-4-5).",
        code="refused",
        facts={"spec": spec, "requested_capability": capability, "capabilities": asdict(able)},
    )


def _looks_local(value: str) -> bool:
    raw = value.strip()
    if raw.startswith(("/", "./", "../", "~/", "~\\")) or re.match(r"[A-Za-z]:[\\/]", raw):
        return True
    try:
        return bool(raw) and Path(raw).expanduser().exists()
    except OSError:
        return False


def full_judge_name(spec: str) -> str:
    head, colon, name = spec.strip().rpartition(":")
    if name not in LOCAL_JUDGES or head not in ("", "local", "hf") or _looks_local(name):
        return spec
    return f"{head}{colon}{LOCAL_JUDGES[name]}"


def _without_vendor(name: str) -> str:
    org, slash, leaf = name.strip().replace("\\", "/").rstrip("/").rpartition("/")
    return f"{org}{slash}{_VENDOR_PREFIX_RE.sub('', leaf.strip())}"


def _hf_cache_repo(path: str) -> str | None:
    hit = _HF_CACHE_RE.search(path)
    return "/".join(p for p in hit.groups() if p) if hit else None


def _model_name(spec: str) -> str:
    raw = re.sub(r"^(?:judge:)?(?:group:)?", "", spec.strip(), flags=re.I).split("?", 1)[0].strip()
    lower = raw.lower()
    if "#" in raw and "://" in raw:
        raw = raw.split("#", 1)[1]
    elif re.search("@https?://", lower):
        raw = raw[: re.search("@https?://", lower).start()]
    elif re.match(r"(?:vllm|ollama)://https?://", lower):
        path = urllib.parse.urlparse(raw.split("://", 1)[1]).path.strip("/").removeprefix("v1/")
        raw = path if path not in ("", "v1") else raw
    elif lower.startswith("cli:"):
        cid, _, model = raw[4:].strip().strip("/\\").partition("/")
        cid = cid.lower()
        if not model:
            return _without_vendor(cid)
        return _without_vendor(
            f"{cid}-{model}" if cid in ("claude", "gemini") and cid not in model.lower() else model
        )
    raw = re.sub(
        r"^(?:(?:local|hf|ollama):|(?:ollama|vllm|openai|anthropic|openrouter)/)",
        "",
        raw.strip(),
        flags=re.I,
    ).rstrip("/\\")
    if "@" in raw and not raw.startswith(("/", ".", "~")):
        raw = raw.rpartition("@")[0].strip()
    repo = _hf_cache_repo(raw)
    if repo:
        return _without_vendor(repo)
    if _looks_local(raw):
        p = Path(raw).expanduser()
        folder = p if p.is_dir() else p.parent
        name = str((read_json(folder / "config.json") or {}).get("_name_or_path") or "").strip()
        raw = (
            _hf_cache_repo(name)
            or ("" if _looks_local(name) or _BILLIONS_RE.search(p.name) else name)
            or raw
        )
    return _without_vendor(raw)


def estimate_model_params_billions(spec: str) -> float | None:
    leaf = _model_name(spec).rpartition("/")[2]
    moe = _MOE_RE.search(leaf)
    if moe and float(moe[1]) * float(moe[2]) > 0:
        return round(float(moe[1]) * float(moe[2]), 4)
    leaf = _NOT_A_SIZE_RE.sub("", leaf)
    billions = [float(h) for h in _BILLIONS_RE.findall(leaf) if float(h) > 0]
    if billions:
        return round(max(billions), 4)
    millions = [float(h) / 1000 for h in _MILLIONS_RE.findall(leaf) if float(h) >= 10]
    return round(max(millions), 4) if millions else None


def _model_family(name: str) -> tuple[str, str]:
    name = name.lower().removeprefix("judge:group:").removeprefix("judge:").partition("?")[0]
    base = name.strip().removeprefix("ollama:").rpartition("/")[2].strip() or name
    known = next((fam for start, fam in _FAMILIES.items() if base.startswith(start)), None)
    stem = _KNOWN.match(base) or re.match(r"[a-z]+", base)
    return base, known or (stem.group(0) if stem else base)


def same_model_family(spec_a: str, spec_b: str) -> tuple[bool, str]:
    name_a, family_a = _model_family(_model_name(spec_a))
    name_b, family_b = _model_family(_model_name(spec_b))
    same = bool(name_a and name_b) and (name_a == name_b or bool(family_a and family_a == family_b))
    return (True, family_a or name_a) if same else (False, "")


def validate_judge_against_policy(
    judge_model: str, policy_model: str, *, allow_smaller_judge: bool = False, context: str = ""
) -> None:
    judge = str(judge_model or "").strip()
    policy = str(policy_model or "").strip()
    if not (judge and policy):
        return
    where = f" for {context}" if context else ""
    base = {"judge_model": judge, "policy_model": policy}

    def stop(msg: str, reason: str, **more: Any) -> None:
        raise ActuatorRefusal(
            msg, code="incompatible", facts={**base, "reason": reason, "plain": msg, **more}
        )

    same, family = same_model_family(judge, policy)
    if same:
        stop(
            f"Refusing same-family judge {judge!r} for policy {policy!r}{where} "
            f"(both belong to model family {family!r}). Pick a judge from a different model family.",
            "judge_same_family_as_policy",
            family=family,
        )
    if allow_smaller_judge:
        return
    judge_b, policy_b = map(estimate_model_params_billions, (judge, policy))
    if judge_b is not None and policy_b is not None and judge_b < policy_b:
        stop(
            f"Refusing weaker judge {judge!r} (~{judge_b:g}B params) for larger policy {policy!r} "
            f"(~{policy_b:g}B params){where}: weak-judge supervision inversion. Use a non-same-family "
            "judge at least as large as the policy (or a frontier API/CLI judge).",
            "judge_smaller_than_policy",
            judge_params_b=judge_b,
            policy_params_b=policy_b,
        )


def _first_env(names: Sequence[str], default: str = "") -> str:
    return next((os.environ[n] for n in names if os.environ.get(n)), default)


def _with_v1(url: str) -> str:
    base = url.strip().rstrip("/")
    return f"{base}/v1" if urllib.parse.urlparse(base).path in ("", "/") else base


def _same_url(a: str, b: str) -> bool:
    if not b.strip():
        return False
    pa, pb = (urllib.parse.urlsplit(u.strip().rstrip("/")) for u in (a, b))
    return (pa.scheme.lower(), pa.netloc.lower(), pa.path.rstrip("/")) == (
        pb.scheme.lower(),
        pb.netloc.lower(),
        pb.path.rstrip("/"),
    )


def _same_endpoint(a: str, b: str) -> bool:
    return bool(a.strip() and b.strip()) and (
        _same_url(a, b) or _same_url(_with_v1(a), _with_v1(b))
    )


def allowed_key_envs(
    url: str, candidates: Sequence[str], *, allow_role: bool = True
) -> tuple[str, ...]:
    """Return ``candidates`` allowed for ``url``: company keys stay on their own endpoint or ``*_BASE_URL``."""
    out: list[str] = []
    for name in candidates:
        if not name:
            continue
        spec = _COMPANY_ENDPOINTS.get(name)
        if spec is None:
            if allow_role:
                out.append(name)
            continue
        _, official, url_env = spec
        configured = (os.environ.get(url_env) or "").strip()
        if _same_endpoint(url, official) or (configured and _same_endpoint(url, configured)):
            out.append(name)
    return tuple(out)


def resolve_api_key(
    url: str,
    *,
    explicit: str | None = None,
    key_env: str = "",
    candidates: Sequence[str] = (),
    default: str = "",
    allow_role: bool = True,
) -> str:
    """Resolve one API key for ``url`` under a single host-bound key rule."""
    if explicit is not None:
        return explicit
    if key_env and os.environ.get(key_env):
        return os.environ[key_env]
    return _first_env(allowed_key_envs(url, candidates, allow_role=allow_role), default)


def provider_key_candidates(parsed: ParsedProvider) -> tuple[str, ...]:
    if parsed.kind == "anthropic":
        return ("ANTHROPIC_API_KEY", "ACTUATOR_JUDGE_API_KEY")
    raw = parsed.raw_spec.strip().removeprefix("judge:").strip()
    if raw.startswith("openrouter/") or _same_endpoint(
        parsed.base_url, DEFAULT_OPENROUTER_BASE_URL
    ):
        return ("OPENROUTER_API_KEY", "ACTUATOR_JUDGE_API_KEY")
    if parsed.kind == "vllm":
        return ("ACTUATOR_JUDGE_API_KEY",)
    return ("ACTUATOR_JUDGE_API_KEY", "OPENAI_API_KEY") if parsed.kind == "openai_compat" else ()


def provider_allows_role(parsed: ParsedProvider) -> bool:
    """Whether ``ACTUATOR_JUDGE_API_KEY`` is eligible for ``parsed`` under the inline URL rule."""
    raw = parsed.raw_spec.strip().removeprefix("judge:").strip()
    judge_url = os.environ.get("ACTUATOR_JUDGE_BASE_URL") or ""
    for _, prefixes, url_env, _, _, _, _ in _SERVICES:
        for prefix in prefixes:
            if raw.startswith(prefix):
                rest = raw.removeprefix(prefix).strip()
                if prefix.endswith("//") and _HOST_PORT_RE.match(rest):
                    rest = f"http://{rest}"
                if not rest.startswith(("http://", "https://")):
                    return True
                role_envs = ("ACTUATOR_JUDGE_BASE_URL",) if judge_url else url_env
                return any(
                    _same_endpoint(parsed.base_url, os.environ[v])
                    for v in role_envs
                    if os.environ.get(v)
                )
    if raw.startswith(("http://", "https://")) or re.search(r"@(?=https?://)", raw):
        return _same_endpoint(parsed.base_url, judge_url)
    return True


def missing_key_advice(
    url: str, *, candidates: Sequence[str], allow_role: bool = True, extra: str = ""
) -> str:
    """Tell a caller without a key which env var to set for ``url``."""
    allowed = allowed_key_envs(url, candidates, allow_role=allow_role)
    blocked = [name for name in candidates if name in _COMPANY_ENDPOINTS and name not in allowed]
    if allowed and not blocked:
        ordered = sorted(allowed, key=lambda n: n not in _COMPANY_ENDPOINTS)
        return f"Set {' or '.join(ordered)}{extra}"
    role = next((name for name in allowed if name not in _COMPANY_ENDPOINTS), "")
    if role:
        via = f"Set {role}"
    elif not allow_role and "ACTUATOR_JUDGE_API_KEY" in candidates:
        via = "Set ACTUATOR_JUDGE_BASE_URL to this address with ACTUATOR_JUDGE_API_KEY, or pass an explicit API key"
    else:
        via = "Pass an explicit API key"
    if blocked:
        company, _, url_env = _COMPANY_ENDPOINTS[blocked[0]]
        return (
            f"{via}{extra}, or set {url_env} to this address with {blocked[0]} "
            f"({blocked[0]} is only sent to {company} or {url_env})"
        )
    return f"{via}{extra}"


def make_provider(
    spec: str, kind: ProviderKind, model: str, url: str, key: str = "", named: str = ""
) -> ParsedProvider:
    try:
        local = is_loopback_host(urllib.parse.urlparse(url).hostname or "")
    except ValueError:
        local = False
    return ParsedProvider(
        spec,
        kind,
        model,
        cli_id=url.removeprefix("cli://") if kind == "cli" else None,
        base_url=url,
        api_key=key,
        capabilities=_capabilities(named or model),
        is_remote=kind == "cli" or (kind != "local_hf" and not local),
    )


def _openai_provider(
    spec: str, model: str, url: str | None, api_key: str | None, *, inline: bool
) -> ParsedProvider:
    judge_url = os.environ.get("ACTUATOR_JUDGE_BASE_URL") or ""
    openai_url = os.environ.get("OPENAI_BASE_URL") or ""
    resolved = (url or judge_url or openai_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
    allow_role = (not inline) or _same_endpoint(resolved, judge_url)
    candidates = (
        ("ACTUATOR_JUDGE_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY")
        if _same_endpoint(resolved, DEFAULT_OPENROUTER_BASE_URL)
        else ("ACTUATOR_JUDGE_API_KEY", "OPENAI_API_KEY")
    )
    key = resolve_api_key(
        resolved,
        explicit=api_key,
        candidates=candidates,
        allow_role=allow_role,
    )
    return make_provider(spec, "openai_compat", model.strip(), resolved, key, model or spec)


def _without_openai(target: str) -> str:
    return target if _is_local_guard_model(target) else target.removeprefix("openai/")


def parse_provider_spec(
    spec: str, *, api_key: str | None = None, base_url: str | None = None
) -> ParsedProvider:
    target = (spec or "").strip().removeprefix("judge:").strip()
    if not target:
        raise ActuatorRefusal(
            "Empty provider specification. Pass a local model (local:<model>, ollama/<model>, "
            "vllm/<model>), isolated CLI (cli:claude), or API model (openai/gpt-4o-mini)."
        )
    base_url = (base_url or "").strip() or None
    if base_url is None:
        target = full_judge_name(target)
    if target.startswith("cli:"):
        rest = target[4:].strip()
        if not rest:
            raise ActuatorRefusal(
                "cli: must name a local CLI provider (cli:claude, cli:codex, cli:agy, gemini, or opencode)."
            )
        cid, _, model = rest.partition("/" if "/" in rest else ":")
        cid = cid.strip().lower()
        known = [entry["id"] for entry in CLI_PROVIDERS]
        if cid not in known:
            raise ActuatorRefusal(
                f"Unknown local CLI provider {cid!r}. Supported CLI providers: "
                f"{', '.join(f'cli:{n}' for n in known)}."
            )
        return make_provider(spec, "cli", model.strip(), f"cli://{cid}", named=rest)
    for prefix in ("local:", "hf:"):
        if target.startswith(prefix):
            model = target.removeprefix(prefix).strip()
            if not model:
                raise ActuatorRefusal(
                    f"{prefix} must name a Hugging Face repo ID or local model directory "
                    f"(for example {prefix}Qwen/Qwen3Guard-Gen-0.6B)."
                )
            return make_provider(spec, "local_hf", model, _LOCAL)
    for kind, prefixes, url_env, def_url, key_env, def_key, adds_v1 in _SERVICES:
        for prefix in prefixes:
            if target.startswith(prefix):
                rest = target.removeprefix(prefix).strip()
                server = _HOST_PORT_RE.match(rest) if prefix.endswith("//") else None
                if server and (kind != "ollama" or server.end() < len(rest)):
                    rest = f"http://{rest}"
                if rest.startswith(("http://", "https://")):
                    srv, has_hash, model = rest.partition("#")
                    path = urllib.parse.urlparse(srv).path.strip("/")
                    if not has_hash and path and not path.startswith("v1"):
                        srv = srv.rstrip("/").removesuffix(f"/{path}")
                        model = path
                    url = _with_v1(base_url or srv)
                    role_envs = (
                        ("ACTUATOR_JUDGE_BASE_URL",)
                        if os.environ.get("ACTUATOR_JUDGE_BASE_URL")
                        else url_env
                    )
                    allow_role = any(
                        _same_endpoint(url, os.environ[v]) for v in role_envs if os.environ.get(v)
                    )
                else:
                    model = rest
                    raw_url = base_url or _first_env(url_env, def_url)
                    url = _with_v1(raw_url) if adds_v1 else raw_url.rstrip("/")
                    allow_role = True
                key = resolve_api_key(
                    url,
                    explicit=api_key,
                    candidates=key_env,
                    default=def_key,
                    allow_role=allow_role,
                )
                model = model.strip()
                return make_provider(spec, kind, model, url, key, model or spec)
    if target.startswith(("http://", "https://")):
        url, _, model = target.partition("#")
        return _openai_provider(spec, model, url, api_key, inline=True)
    at = re.search(r"@(?=https?://)", target)
    if at is not None:
        return _openai_provider(
            spec, _without_openai(target[: at.start()]), target[at.end() :], api_key, inline=True
        )
    if base_url is None and _is_local_guard_model(target):
        return make_provider(spec, "local_hf", target, _LOCAL)
    if base_url is None and _looks_local(target):
        return make_provider(spec, "local_hf", str(Path(target).expanduser()), _LOCAL, named=target)
    if base_url is None and "/" in target and not target.startswith("openai/"):
        if _HF_REPO_RE.fullmatch(target):
            return make_provider(spec, "local_hf", target, _LOCAL)
        raise ActuatorRefusal(
            f"Unrecognized provider specification {spec!r}. Slash-separated specs without a known "
            "provider prefix never default to OpenAI API. Pass local:<model>, hf:<owner/repo>, "
            "ollama/<model>, vllm/<model>, openai/<model>, anthropic/<model>, openrouter/<model>, "
            "cli:claude, or <model>@http://host:port/v1.",
            code="refused",
            facts={"spec": spec},
        )
    return _openai_provider(spec, _without_openai(target), base_url, api_key, inline=False)


def as_provider(spec: str | ParsedProvider) -> ParsedProvider:
    return spec if isinstance(spec, ParsedProvider) else parse_provider_spec(spec)


def provider_egress_notice(spec: str | ParsedProvider) -> str | None:
    parsed = as_provider(spec)
    if not parsed.is_remote:
        return None
    if parsed.kind == "cli":
        model = f" (model: {parsed.model})" if parsed.model else ""
        mode = (
            "headless zero-tool isolated mode"
            if parsed.cli_id in ISOLATED_CLI_PROVIDERS
            else "headless CLI mode (unisolated opt-in)"
        )
        to = f"through your local CLI subscription ({parsed.cli_id}{model}, {mode})"
    else:
        host = urllib.parse.urlparse(parsed.base_url).netloc or parsed.base_url
        to = f"to remote API endpoint {host} (model: {parsed.model or 'server-default'})"
    return f"Provider notice: prompts will be sent {to}. Pass --mask-pii to redact detected secrets/PII before sending."


def emit_egress_notice(spec: str | ParsedProvider) -> None:
    notice = provider_egress_notice(spec)
    if notice is not None and notice not in _EMITTED_NOTICES:
        _EMITTED_NOTICES.add(notice)
        print(f"  {notice}", file=sys.stderr)


def mask_pii_and_secrets(text: str) -> tuple[str, Any]:
    from actuator.net.redact import mask_pii_and_secrets as mask

    return mask(text)

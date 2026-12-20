"""Leaderless shared-board local multi-agent swarm rollout runner.

Runs ``k`` peer instances of a local model on a shared message board over bounded
coordination turns with simple structured primitives (``<post>...</post>``,
``<wait/>``, and ``<final>...</final>``) and scores every agent's final answer
with a real Actuator RL environment verifier (``env:math-verify``,
``env:python-exec``, any registered ``env:*``, or a local JSONL task file).

Zero top-level PyTorch imports: local Transformers inference is imported lazily
inside :class:`LocalTransformersSwarmBackend`, and OpenAI-compatible HTTP
endpoints use Actuator's DNS-pinned stdlib HTTP client.
"""

from __future__ import annotations

import concurrent.futures
import gc
import ipaddress
import json
import math
import os
import random
import re
import threading
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from actuator.audit.evidence import digest_file
from actuator.data.connectors.http_pinned import PinnedHTTPClient
from actuator.data.jsonl import iter_jsonl_lines
from actuator.errors import ActuatorRefusal
from actuator.probes.envs import load_environment
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    strip_think_block,
    task_row,
)
from actuator.probes.envs.math_verify import extract_boxed, extract_math_answer

__all__ = [
    "DEFAULT_SOLO_SYSTEM_PROMPT",
    "DEFAULT_SWARM_SYSTEM_PROMPT",
    "CallableSwarmBackend",
    "LocalTransformersSwarmBackend",
    "OpenAICompatSwarmBackend",
    "ParsedSwarmAction",
    "SwarmBackend",
    "SwarmMessageBoard",
    "SwarmRolloutConfig",
    "agent_names",
    "build_swarm_backend",
    "extract_mentions",
    "load_swarm_tasks",
    "parse_swarm_action",
    "run_swarm_rollouts",
    "split_swarm_tasks_disjoint",
]

DEFAULT_SWARM_SYSTEM_PROMPT = (
    "You are collaborating with peers in a leaderless study group on a shared message board. "
    "There is no manager or orchestrator: every peer solves independently and shares useful work.\n"
    "Protocol:\n"
    "- Share partial derivations, intermediate checks, or critiques early inside <post>...</post>. "
    "You may tag a peer with @Agent B (etc.).\n"
    "- Cross-check peer claims before accepting them. Never blindly copy an unverified answer.\n"
    "- If you have nothing new to add on the current turn, emit <wait/>.\n"
    "- When you have a verified answer, submit it inside <final>...</final> (you may include a "
    "concise <post>...</post> before <final>...</final> so peers can verify your result).\n"
    "Keep board posts concise, concrete, and verified."
)

DEFAULT_SOLO_SYSTEM_PROMPT = (
    "Solve the problem carefully step by step and verify your work. "
    "Put your final answer inside <final>...</final>."
)

_POST_TAG_RE = re.compile(r"<post\b[^>]*>(.*?)</post>", re.IGNORECASE | re.DOTALL)
_FINAL_TAG_RE = re.compile(r"<final\b[^>]*>(.*?)</final>", re.IGNORECASE | re.DOTALL)
_WAIT_TAG_RE = re.compile(r"<wait\s*/?>\s*(?:</wait>)?", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_MENTION_AGENT_RE = re.compile(r"@(Agent\s+[A-Za-z0-9_]+|Agent_[A-Za-z0-9_]+|[A-Za-z])(?![A-Za-z0-9_])")
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)


def agent_names(k_agents: int) -> list[str]:
    """Return canonical peer names (``Agent A``, ``Agent B``, ...)."""
    if k_agents < 1:
        raise ActuatorRefusal(f"k_agents must be >= 1, got {k_agents}")
    names: list[str] = []
    for idx in range(k_agents):
        if idx < 26:
            names.append(f"Agent {chr(ord('A') + idx)}")
        else:
            names.append(f"Agent {idx + 1}")
    return names


@dataclass(frozen=True)
class SwarmRolloutConfig:
    """Configuration for leaderless multi-agent shared-board rollouts."""

    k_agents: int = 4
    max_rounds: int = 3
    max_new_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.95
    seed: int = 42
    solo: bool = False
    solo_max_new_tokens: int | None = None
    system_prompt: str | None = None
    env_name: str = "env:math-verify"

    def __post_init__(self) -> None:
        if self.k_agents < 1:
            raise ActuatorRefusal(f"k_agents must be >= 1, got {self.k_agents}")
        if self.max_rounds < 1:
            raise ActuatorRefusal(f"max_rounds must be >= 1, got {self.max_rounds}")
        if self.max_new_tokens < 1:
            raise ActuatorRefusal(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if self.solo_max_new_tokens is not None and self.solo_max_new_tokens < 1:
            raise ActuatorRefusal(
                f"solo_max_new_tokens must be >= 1, got {self.solo_max_new_tokens}"
            )
        if self.temperature < 0.0:
            raise ActuatorRefusal(f"temperature must be >= 0, got {self.temperature}")
        if not (0.0 < self.top_p <= 1.0):
            raise ActuatorRefusal(f"top_p must be in (0, 1], got {self.top_p}")


@dataclass(frozen=True)
class ParsedSwarmAction:
    """Structured board actions extracted from one agent turn."""

    posts: tuple[str, ...] = ()
    waited: bool = False
    final_answer: str | None = None
    explicit_final: bool = False
    visible_text: str = ""
    truncated_think: bool = False


def extract_mentions(text: str, valid_agents: Sequence[str] = ()) -> list[str]:
    """Extract canonical ``@Agent X`` mentions from board text."""
    if not text:
        return []
    alias_map: dict[str, str] = {}
    for name in valid_agents:
        clean = name.strip()
        if not clean:
            continue
        alias_map[clean.lower()] = clean
        alias_map[clean.replace(" ", "_").lower()] = clean
        parts = clean.split()
        if len(parts) == 2 and parts[0].lower() == "agent":
            alias_map[parts[1].lower()] = clean

    found: list[str] = []
    seen: set[str] = set()
    for match in _MENTION_AGENT_RE.finditer(text):
        raw = re.sub(r"\s+", " ", match.group(1).strip())
        key = raw.lower()
        canonical = alias_map.get(key)
        if canonical is None:
            if valid_agents:
                continue
            if len(raw) == 1 and raw.isalpha():
                canonical = f"Agent {raw.upper()}"
            else:
                canonical = raw.replace("_", " ")
        if canonical not in seen:
            seen.add(canonical)
            found.append(canonical)
    return found


def _try_parse_json_action(text: str) -> ParsedSwarmAction | None:
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    try:
        obj = json.loads(stripped)
    except ValueError:
        return None
    if not isinstance(obj, Mapping):
        return None
    action = str(obj.get("action") or "").strip().lower()
    if action == "wait":
        return ParsedSwarmAction(waited=True, visible_text=stripped)
    if action == "post":
        msg = str(obj.get("message") or obj.get("content") or obj.get("text") or "").strip()
        posts = (msg,) if msg else ()
        final_raw = obj.get("final")
        final_ans = str(final_raw).strip() if final_raw is not None and str(final_raw).strip() else None
        return ParsedSwarmAction(
            posts=posts,
            final_answer=final_ans,
            explicit_final=final_ans is not None,
            visible_text=stripped,
        )
    if action == "final":
        ans = str(obj.get("answer") or obj.get("content") or obj.get("final") or "").strip()
        msg = str(obj.get("post") or obj.get("message") or "").strip()
        posts = (msg,) if msg else ()
        return ParsedSwarmAction(
            posts=posts,
            final_answer=ans or None,
            explicit_final=bool(ans),
            visible_text=stripped,
        )
    return None


def parse_swarm_action(text: str) -> ParsedSwarmAction:
    """Parse ``<post>``, ``<wait/>``, and ``<final>`` (or JSON action) from a model turn.

    Inspects text outside ``<think>...</think>`` blocks so private chain-of-thought
    tags are never mistakenly posted to the shared board.
    """
    raw = text or ""
    visible = strip_think_block(raw)
    if visible is None:
        return ParsedSwarmAction(visible_text="", truncated_think=True)
    visible = _THINK_BLOCK_RE.sub("", visible).strip()
    if not visible:
        return ParsedSwarmAction(visible_text="")

    posts = tuple(
        m.group(1).strip() for m in _POST_TAG_RE.finditer(visible) if m.group(1).strip()
    )
    final_matches = [
        m.group(1).strip() for m in _FINAL_TAG_RE.finditer(visible) if m.group(1).strip()
    ]
    final_answer = final_matches[-1] if final_matches else None
    explicit_final = bool(final_answer)
    waited = bool(_WAIT_TAG_RE.search(visible)) and not posts and not explicit_final

    if posts or explicit_final or waited:
        return ParsedSwarmAction(
            posts=posts,
            waited=waited,
            final_answer=final_answer,
            explicit_final=explicit_final,
            visible_text=visible,
        )

    json_parsed = _try_parse_json_action(visible)
    if json_parsed is not None:
        return json_parsed

    return ParsedSwarmAction(visible_text=visible)


def _extract_board_candidate_answer(text: str, *, env_name: str = "") -> str | None:
    """Extract a concise candidate answer from a board post for anchoring diagnostics."""
    if not text or not text.strip():
        return None
    low_env = (env_name or "").lower()
    if "python" in low_env or "code" in low_env:
        fence = _CODE_FENCE_RE.search(text)
        if fence:
            return fence.group(1).strip()
        return None
    boxed = extract_boxed(text)
    if boxed:
        return boxed.strip()
    # Check explicit answer declarations before falling back to trailing numbers
    ans = extract_math_answer(text)
    if ans and len(ans) <= 120:
        return ans.strip()
    return None


class SwarmMessageBoard:
    """Thread-safe append-only shared message board for leaderless peer coordination."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: list[dict[str, Any]] = []

    def post(
        self,
        round_idx: int,
        agent_id: str,
        text: str,
        *,
        mentions: Sequence[str] = (),
        extracted_answer: str | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "round": int(round_idx),
            "agent_id": str(agent_id),
            "text": str(text).strip(),
            "mentions": list(mentions),
            "extracted_answer": extracted_answer,
        }
        with self._lock:
            self._entries.append(entry)
        return entry

    def read_since(
        self, cursor: int, *, exclude_agent: str | None = None
    ) -> tuple[list[dict[str, Any]], int]:
        with self._lock:
            new_cursor = len(self._entries)
            slice_entries = list(self._entries[cursor:new_cursor])
        if exclude_agent is not None:
            slice_entries = [e for e in slice_entries if e.get("agent_id") != exclude_agent]
        return slice_entries, new_cursor

    def format_updates(
        self,
        posts: Sequence[Mapping[str, Any]],
        *,
        round_idx: int,
        max_rounds: int,
        agent_id: str,
    ) -> str:
        header = f"[Shared Board Updates — Turn {round_idx} of {max_rounds}]"
        if posts:
            lines = [header]
            for post in posts:
                author = str(post.get("agent_id") or "Peer")
                body = str(post.get("text") or "").strip()
                lines.append(f"{author}: {body}")
        else:
            lines = [header, "(No new peer posts since your last turn.)"]

        if round_idx >= max_rounds:
            lines.append(
                f"This is the final turn for {agent_id}. Cross-check the work above and submit "
                "your verified answer inside <final>...</final>."
            )
        else:
            lines.append(
                f"Respond as {agent_id}: cross-check peer claims, post useful updates in "
                "<post>...</post>, use <wait/> if nothing to add, or submit <final>...</final> "
                "when confident."
            )
        return "\n".join(lines)

    def to_list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._entries]

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def _estimate_tokens(text: str) -> int:
    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def _estimate_messages_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    return sum(_estimate_tokens(str(m.get("content") or "")) + 4 for m in messages)


@runtime_checkable
class SwarmBackend(Protocol):
    """Inference backend interface for peer agents."""

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> tuple[str, int, int]:
        """Generate one reply, returning ``(text, prompt_tokens, completion_tokens)``."""
        ...


class CallableSwarmBackend:
    """Deterministic callable backend for unit and integration testing."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self._fn = fn

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> tuple[str, int, int]:
        try:
            result = self._fn(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
            )
        except TypeError:
            result = self._fn(messages)

        if isinstance(result, tuple) and len(result) == 3:
            text, pt, ct = result
            return str(text), int(pt), int(ct)
        text_str = str(result)
        return text_str, _estimate_messages_tokens(messages), _estimate_tokens(text_str)

    def generate_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> list[tuple[str, int, int]]:
        return [
            self.generate(
                msgs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed + idx,
            )
            for idx, msgs in enumerate(messages_list)
        ]

    def close(self) -> None:
        return None


def _split_openai_endpoint(base_url: str) -> tuple[str, str]:
    """Normalize an OpenAI-compatible base URL into ``(origin_base, chat_path)``."""
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        raise ActuatorRefusal("OpenAI-compatible swarm llm_url must be non-empty.")
    parsed = urllib.parse.urlsplit(cleaned)
    if not parsed.scheme or not parsed.netloc:
        raise ActuatorRefusal(f"Invalid llm_url {base_url!r}: expected http:// or https:// URL.")
    path = (parsed.path or "").rstrip("/")
    origin_base = f"{parsed.scheme}://{parsed.netloc}"
    if path.endswith("/chat/completions"):
        chat_path = path
    elif path.endswith("/v1"):
        chat_path = f"{path}/chat/completions"
    elif path:
        chat_path = f"{path}/v1/chat/completions"
    else:
        chat_path = "/v1/chat/completions"
    return origin_base, chat_path


_PRIVATE_LAN_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.IPv4Network((0xC0A80000, 16)),
    ipaddress.ip_network("fc00::/7"),
)


def _is_private_lan_ip_str(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return any(ip in net for net in _PRIVATE_LAN_NETS)


class OpenAICompatSwarmBackend:
    """OpenAI-compatible HTTP backend with DNS-pinned SSRF protection and threaded peer concurrency."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 180.0,
        allow_private_lan: bool = False,
        max_workers: int = 8,
    ) -> None:
        origin_base, chat_path = _split_openai_endpoint(base_url)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key and str(api_key).strip():
            headers["Authorization"] = f"Bearer {str(api_key).strip()}"
        self._client = PinnedHTTPClient(
            origin_base,
            headers=headers,
            timeout=float(timeout_s),
            allow_loopback=True,
            allow_private_lan=bool(allow_private_lan),
            allow_insecure_http=bool(allow_private_lan),
            max_retries=2,
        )
        # Never allow plaintext http:// to public internet IPs (with or without credentials
        # or allow_private_lan=True). Loopback is always allowed; non-loopback http:// is
        # permitted ONLY when allow_private_lan=True AND every resolved IP is RFC1918/ULA.
        target = self._client._base_target
        if target.scheme == "http" and not target.is_loopback:
            all_private_lan = bool(target.pinned_ips) and all(
                _is_private_lan_ip_str(ip_str) for ip_str in target.pinned_ips
            )
            if not (allow_private_lan and all_private_lan):
                raise ActuatorRefusal(
                    f"{target.safe_url}: refused plaintext http:// to a non-loopback public host; "
                    "use https:// for remote servers (plaintext http:// is only permitted for "
                    "loopback or private RFC1918/ULA LAN hosts with allow_private_lan=True)."
                )
        self._chat_path = chat_path
        self.model = str(model)
        self.max_workers = max(1, int(max_workers))

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> tuple[str, int, int]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "seed": int(seed),
        }
        resp = self._client.post(self._chat_path, json_body=payload)
        data = resp.json()
        if not isinstance(data, Mapping):
            raise ActuatorRefusal("Swarm inference server returned a non-object JSON payload.")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise ActuatorRefusal("Swarm inference server returned no completion choices.")
        message = choices[0].get("message")
        content = ""
        if isinstance(message, Mapping):
            raw_content = message.get("content")
            if isinstance(raw_content, str):
                content = raw_content
            reasoning = message.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip() and "<think>" not in content:
                content = f"<think>\n{reasoning.strip()}\n</think>\n{content}" if content else f"<think>\n{reasoning.strip()}\n</think>"
        elif isinstance(choices[0].get("text"), str):
            content = str(choices[0]["text"])

        usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
        raw_pt = usage.get("prompt_tokens")
        raw_ct = usage.get("completion_tokens")
        prompt_tokens = (
            int(raw_pt)
            if isinstance(raw_pt, (int, float)) and not isinstance(raw_pt, bool)
            else _estimate_messages_tokens(messages)
        )
        completion_tokens = (
            int(raw_ct)
            if isinstance(raw_ct, (int, float)) and not isinstance(raw_ct, bool)
            else _estimate_tokens(content)
        )
        return content, prompt_tokens, completion_tokens

    def generate_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> list[tuple[str, int, int]]:
        if len(messages_list) <= 1:
            return [
                self.generate(
                    msgs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed + idx,
                )
                for idx, msgs in enumerate(messages_list)
            ]
        workers = min(len(messages_list), self.max_workers)
        results: list[tuple[str, int, int] | None] = [None] * len(messages_list)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    self.generate,
                    msgs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed + idx,
                ): idx
                for idx, msgs in enumerate(messages_list)
            }
            for fut in concurrent.futures.as_completed(futures):
                idx = futures[fut]
                results[idx] = fut.result()
        return [r for r in results if r is not None]

    def close(self) -> None:
        return None


def _normalize_eos_ids(*eos_sources: Any) -> set[int]:
    ids: set[int] = set()
    for src in eos_sources:
        if src is None or isinstance(src, bool):
            continue
        if isinstance(src, int):
            ids.add(src)
        elif isinstance(src, (list, tuple, set, frozenset)):
            for item in src:
                if isinstance(item, int) and not isinstance(item, bool):
                    ids.add(item)
    return ids


def _trim_generated_tokens(
    tok_list: Sequence[int],
    *,
    pad_id: int | None,
    eos_id: Any,
    extra_eos_id: Any = None,
) -> list[int]:
    """Trim right-padding from generated tokens, handling ``pad_id == eos_id`` consistently."""
    tokens = list(tok_list)
    eos_ids = _normalize_eos_ids(eos_id, extra_eos_id)
    if eos_ids:
        for i, tid in enumerate(tokens):
            if tid in eos_ids:
                # Keep through the first terminating EOS token so single and batched
                # calls report the exact same completion token count.
                tokens = tokens[: i + 1]
                break
    if pad_id is not None and pad_id not in eos_ids:
        while tokens and tokens[-1] == pad_id:
            tokens.pop()
    return tokens


class LocalTransformersSwarmBackend:
    """Lazy-loading local Transformers backend with batched multi-peer generation."""

    def __init__(
        self,
        model_path: str,
        *,
        adapter_path: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
    ) -> None:
        self.model_path = str(model_path)
        self.adapter_path = str(adapter_path) if adapter_path is not None else None
        self.device = str(device or "auto")
        self.dtype = str(dtype or "auto")
        self._model: Any = None
        self._tokenizer: Any = None
        self._resolved_device: str | None = None

    def _resolve_device(self, torch: Any) -> str:
        if self.device != "auto":
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"

    def _resolve_dtype(self, torch: Any, device: str) -> Any:
        mapping = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        if self.dtype.lower() in mapping:
            return mapping[self.dtype.lower()]
        if device == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32

    def _load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = self._resolve_device(torch)
        torch_dtype = self._resolve_dtype(torch, dev)

        base_ref = self.model_path
        adapter_ref = self.adapter_path
        local_path = Path(self.model_path).expanduser()
        if adapter_ref is None and (local_path / "adapter_config.json").is_file():
            cfg = json.loads((local_path / "adapter_config.json").read_text(encoding="utf-8"))
            base_from_cfg = cfg.get("base_model_name_or_path")
            if isinstance(base_from_cfg, str) and base_from_cfg.strip():
                adapter_ref = str(local_path)
                base_ref = base_from_cfg.strip()

        tok_source = adapter_ref if (adapter_ref and (Path(adapter_ref) / "tokenizer_config.json").is_file()) else base_ref
        tokenizer = AutoTokenizer.from_pretrained(tok_source)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(base_ref, dtype=torch_dtype)
        if adapter_ref is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_ref, is_trainable=False)
        model.to(dev)
        model.eval()

        self._model = model
        self._tokenizer = tokenizer
        self._resolved_device = dev

    def _render_prompt(self, messages: list[dict[str, str]]) -> str:
        tok = self._tokenizer
        if getattr(tok, "chat_template", None):
            return str(
                tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        lines = [f"{m.get('role', 'user').upper()}: {m.get('content', '')}" for m in messages]
        lines.append("ASSISTANT:")
        return "\n\n".join(lines)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> tuple[str, int, int]:
        return self.generate_batch(
            [messages],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )[0]

    def generate_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> list[tuple[str, int, int]]:
        if not messages_list:
            return []
        self._load()
        import torch

        tok = self._tokenizer
        model = self._model
        dev = self._resolved_device or "cpu"
        prompts = [self._render_prompt(msgs) for msgs in messages_list]
        encoded = tok(prompts, return_tensors="pt", padding=True)
        input_ids = encoded["input_ids"].to(dev)
        attention_mask = encoded["attention_mask"].to(dev)
        padded_len = int(input_ids.shape[1])

        torch.manual_seed(int(seed))
        if dev == "cuda":
            torch.cuda.manual_seed_all(int(seed))

        do_sample = float(temperature) > 0.0
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": do_sample,
            "pad_token_id": tok.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        with torch.inference_mode():
            outputs = model.generate(**gen_kwargs)

        results: list[tuple[str, int, int]] = []
        eos_id = tok.eos_token_id
        gen_cfg_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        pad_id = tok.pad_token_id
        for idx in range(len(messages_list)):
            prompt_tokens = int(attention_mask[idx].sum().item())
            new_tokens = outputs[idx, padded_len:]
            tok_list = _trim_generated_tokens(
                new_tokens.tolist(),
                pad_id=pad_id,
                eos_id=eos_id,
                extra_eos_id=gen_cfg_eos,
            )
            text = tok.decode(tok_list, skip_special_tokens=True)
            results.append((text, prompt_tokens, len(tok_list)))
        return results

    def close(self) -> None:
        model = self._model
        self._model = None
        self._tokenizer = None
        dev = self._resolved_device
        self._resolved_device = None
        if model is not None:
            del model
            gc.collect()
            try:
                import torch

                if dev == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
            except Exception:
                pass

    def __enter__(self) -> LocalTransformersSwarmBackend:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def build_swarm_backend(
    model: str | Path,
    *,
    adapter_path: str | Path | None = None,
    llm_url: str | None = None,
    api_key: str | None = None,
    device: str = "auto",
    dtype: str = "auto",
    allow_private_lan: bool = False,
) -> OpenAICompatSwarmBackend | LocalTransformersSwarmBackend:
    """Build either an OpenAI-compatible HTTP backend or a local Transformers backend."""
    has_url = llm_url is not None and str(llm_url).strip() != ""
    has_adapter = adapter_path is not None and str(adapter_path).strip() != ""
    if has_url and has_adapter:
        raise ActuatorRefusal(
            "Cannot pass both llm_url and adapter_path to build_swarm_backend: "
            "an external OpenAI-compatible HTTP server cannot silently load a local LoRA adapter. "
            "Either omit llm_url to evaluate the adapter locally, or serve the adapted/merged "
            "model on its own endpoint and omit adapter_path."
        )
    if has_url:
        return OpenAICompatSwarmBackend(
            str(llm_url).strip(),
            model=str(model),
            api_key=api_key,
            allow_private_lan=allow_private_lan,
        )
    return LocalTransformersSwarmBackend(
        str(model),
        adapter_path=str(adapter_path) if has_adapter else None,
        device=device,
        dtype=dtype,
    )


def _prompt_to_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, Sequence):
        parts: list[str] = []
        for msg in prompt:
            if isinstance(msg, Mapping) and msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    parts.append(content.strip())
        if parts:
            return "\n\n".join(parts)
    return str(prompt)


def _normalize_task_from_env(
    task: EnvironmentTask, *, env_name: str, index: int
) -> dict[str, Any]:
    row = task_row(task)
    tid = str(task.task_id or row.get("task_id") or f"task_{index:04d}")
    return {
        "task_id": tid,
        "prompt": _prompt_to_text(task.prompt),
        "answer": task.answer if task.answer is not None else row.get("answer"),
        "tests": row.get("tests"),
        "reference": row.get("reference") or row.get("solution"),
        "env_name": env_name,
        "row": row,
    }


def _normalize_task_from_jsonl_row(
    raw: Mapping[str, Any], *, default_env_name: str, index: int
) -> dict[str, Any]:
    row = dict(raw)
    tid = str(row.get("task_id") or row.get("id") or f"task_{index:04d}")
    prompt_val = row.get("prompt")
    if prompt_val is None:
        prompt_val = row.get("question") or row.get("problem") or row.get("input")
    if prompt_val is None and isinstance(row.get("messages"), list):
        prompt_val = _prompt_to_text(row["messages"])
    if prompt_val is None or not str(prompt_val).strip():
        raise ActuatorRefusal(f"Task row {tid!r} is missing a prompt/question/problem field.")
    prompt_text = _prompt_to_text(prompt_val)
    env_spec = str(
        row.get("env_name")
        or row.get("env")
        or ("env:python-exec" if row.get("tests") else default_env_name)
    )
    row.setdefault("task_id", tid)
    row.setdefault("prompt", prompt_text)
    return {
        "task_id": tid,
        "prompt": prompt_text,
        "answer": row.get("answer") if row.get("answer") is not None else row.get("solution"),
        "tests": row.get("tests"),
        "reference": row.get("reference") or row.get("solution"),
        "env_name": env_spec,
        "row": row,
    }


def split_swarm_tasks_disjoint(
    tasks: Sequence[Mapping[str, Any]],
    *,
    train_tasks: int | None = None,
    eval_tasks: int | None = None,
    eval_fraction: float = 0.3,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split tasks into strictly disjoint train and eval lists by ``task_id``."""
    if (
        isinstance(eval_fraction, bool)
        or not isinstance(eval_fraction, (int, float))
        or not math.isfinite(float(eval_fraction))
        or not (0.0 < float(eval_fraction) < 1.0)
    ):
        raise ActuatorRefusal(
            f"eval_fraction must be a finite float in (0, 1), got {eval_fraction!r}"
        )
    if train_tasks is not None and int(train_tasks) < 1:
        raise ActuatorRefusal(f"train_tasks must be >= 1, got {train_tasks}")
    if eval_tasks is not None and int(eval_tasks) < 1:
        raise ActuatorRefusal(f"eval_tasks must be >= 1, got {eval_tasks}")

    groups: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for idx, task in enumerate(tasks):
        tid = str(task.get("task_id") or f"task_{idx:04d}")
        if tid not in groups:
            groups[tid] = []
            order.append(tid)
        groups[tid].append(dict(task))

    n_unique = len(order)
    if n_unique < 2:
        raise ActuatorRefusal(
            f"Need at least 2 distinct task_ids to form disjoint train and eval splits; got {n_unique}."
        )

    if train_tasks is not None and eval_tasks is not None:
        t_req, e_req = int(train_tasks), int(eval_tasks)
        if t_req + e_req > n_unique:
            raise ActuatorRefusal(
                f"Requested train_tasks={t_req} + eval_tasks={e_req} = {t_req + e_req}, "
                f"which exceeds the {n_unique} unique task_ids available."
            )
        n_train, n_eval = t_req, e_req
    elif train_tasks is not None:
        t_req = int(train_tasks)
        if t_req >= n_unique:
            raise ActuatorRefusal(
                f"Requested train_tasks={t_req} leaves 0 unseen eval tasks out of {n_unique} unique task_ids."
            )
        n_train = t_req
        n_eval = n_unique - n_train
    elif eval_tasks is not None:
        e_req = int(eval_tasks)
        if e_req >= n_unique:
            raise ActuatorRefusal(
                f"Requested eval_tasks={e_req} leaves 0 train tasks out of {n_unique} unique task_ids."
            )
        n_eval = e_req
        n_train = n_unique - n_eval
    else:
        n_eval = max(1, round(n_unique * float(eval_fraction)))
        if n_eval >= n_unique:
            n_eval = n_unique - 1
        n_train = n_unique - n_eval

    shuffled = list(order)
    random.Random(int(seed)).shuffle(shuffled)
    train_ids = shuffled[:n_train]
    eval_ids = shuffled[n_train : n_train + n_eval]

    overlap = set(train_ids) & set(eval_ids)
    if overlap:
        raise ActuatorRefusal(f"Internal split error: overlapping task_ids {sorted(overlap)[:5]}")

    train_list = [row for tid in train_ids for row in groups[tid]]
    eval_list = [row for tid in eval_ids for row in groups[tid]]
    return train_list, eval_list


def load_swarm_tasks(
    source: str | Path,
    *,
    max_tasks: int | None = None,
    seed: int = 42,
    env_name: str = "env:math-verify",
    split: str | None = None,
    eval_fraction: float = 0.3,
    train_tasks: int | None = None,
    eval_tasks: int | None = None,
) -> tuple[list[dict[str, Any]], RolloutEnvironment]:
    """Load normalized swarm tasks and their scoring :class:`RolloutEnvironment`.

    Accepts a registered environment spec (``env:math-verify``, ``env:python-exec``,
    any ``env:*``) or a local ``.jsonl`` file read strictly via
    :func:`actuator.data.jsonl.iter_jsonl_lines`.

    When ``split`` is ``"train"`` or ``"eval"``, tasks are partitioned into strictly
    ``task_id``-disjoint slices via :func:`split_swarm_tasks_disjoint` before any
    optional ``max_tasks`` cap is applied.
    """
    if max_tasks is not None and max_tasks < 1:
        raise ActuatorRefusal(f"max_tasks must be >= 1, got {max_tasks}")
    split_norm: str | None = None
    if split is not None:
        split_norm = str(split).strip().lower()
        if split_norm not in ("train", "eval"):
            raise ActuatorRefusal(
                f"Invalid swarm task split {split!r}; expected 'train' or 'eval'."
            )

    raw_source = str(source).strip()
    if not raw_source:
        raise ActuatorRefusal("tasks_source must be a non-empty env:<name> spec or .jsonl file path.")

    path = Path(raw_source).expanduser()
    if path.is_file():
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise ActuatorRefusal(f"{path}: cannot read swarm task file: {exc}") from None
        raw_rows: list[dict[str, Any]] = []
        for idx, line in enumerate(iter_jsonl_lines(text), start=1):
            try:
                parsed = json.loads(line)
            except ValueError as exc:
                raise ActuatorRefusal(f"{path}:{idx}: invalid JSONL task row: {exc}") from None
            if not isinstance(parsed, Mapping):
                raise ActuatorRefusal(f"{path}:{idx}: expected a JSON object task row.")
            raw_rows.append(dict(parsed))
        if not raw_rows:
            raise ActuatorRefusal(f"{path}: contains no task rows.")

        inferred_env = str(
            raw_rows[0].get("env_name")
            or raw_rows[0].get("env")
            or ("env:python-exec" if raw_rows[0].get("tests") else env_name)
        )
        env = load_environment(inferred_env)
        canonical_env = f"env:{env.name}" if env.name else inferred_env
        tasks = [
            _normalize_task_from_jsonl_row(r, default_env_name=canonical_env, index=i)
            for i, r in enumerate(raw_rows)
        ]
    else:
        if raw_source.endswith(".jsonl") or "/" in raw_source or raw_source.startswith("."):
            if not raw_source.startswith(("env:", "vf:", "harbor:", "openenv:")):
                raise ActuatorRefusal(f"{path}: task file not found.")
        env = load_environment(raw_source)
        canonical_env = f"env:{env.name}" if env.name else raw_source
        env_tasks = env.tasks()
        if not env_tasks:
            raise ActuatorRefusal(f"{raw_source}: environment returned zero tasks.")
        tasks = [
            _normalize_task_from_env(t, env_name=canonical_env, index=i)
            for i, t in enumerate(env_tasks)
        ]

    if split_norm is not None:
        train_slice, eval_slice = split_swarm_tasks_disjoint(
            tasks,
            train_tasks=train_tasks,
            eval_tasks=eval_tasks,
            eval_fraction=eval_fraction,
            seed=seed,
        )
        tasks = train_slice if split_norm == "train" else eval_slice
        if not tasks:
            raise ActuatorRefusal(
                f"Swarm task split {split_norm!r} yielded 0 tasks from {raw_source!r}."
            )

    if max_tasks is not None:
        tasks = tasks[: int(max_tasks)]
    return tasks, env


def _score_answer(
    env: RolloutEnvironment, answer_text: str, task: Mapping[str, Any]
) -> tuple[float, bool]:
    row = task.get("row") if isinstance(task.get("row"), Mapping) else task
    state = env.reset(row)
    try:
        raw_score = float(env.score(state, answer_text, row))
    finally:
        env.close_episode(state)
    if not math.isfinite(raw_score):
        return 0.0, False
    clamped = max(0.0, min(1.0, raw_score))
    return clamped, clamped >= 1.0 - 1e-6


def _compose_agent_system_prompt(
    base_prompt: str, *, agent_id: str, peer_names: Sequence[str], solo: bool
) -> str:
    if solo:
        return base_prompt
    peers = ", ".join(p for p in peer_names if p != agent_id)
    peer_note = f"Your peers on the shared board are: {peers}." if peers else "You are working on the shared board."
    return f"You are {agent_id}. {peer_note}\n\n{base_prompt}"


def _fallback_final_answer(
    *,
    last_visible: str,
    last_post: str,
    last_raw: str,
) -> str:
    if last_visible.strip():
        cleaned = _WAIT_TAG_RE.sub("", last_visible).strip()
        if cleaned:
            cleaned = _POST_TAG_RE.sub(lambda m: m.group(1).strip(), cleaned).strip()
            if cleaned:
                return cleaned
    if last_post.strip():
        return last_post.strip()
    return last_raw.strip()


def _generate_many(
    backend: Any,
    messages_list: list[list[dict[str, str]]],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> list[tuple[str, int, int]]:
    batch_fn = getattr(backend, "generate_batch", None)
    if callable(batch_fn):
        return list(
            batch_fn(
                messages_list,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
            )
        )
    return [
        backend.generate(
            msgs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed + idx,
        )
        for idx, msgs in enumerate(messages_list)
    ]


@dataclass
class _AgentState:
    agent_id: str
    messages: list[dict[str, str]]
    cursor: int = 0
    final_answer: str | None = None
    explicit_final: bool = False
    posted_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    rounds_used: int = 0
    last_visible: str = ""
    last_post: str = ""
    last_raw: str = ""
    post_texts: list[str] = field(default_factory=list)


def _run_single_task_solo(
    task: Mapping[str, Any],
    env: RolloutEnvironment,
    backend: Any,
    config: SwarmRolloutConfig,
    *,
    task_index: int,
) -> dict[str, Any]:
    agent_id = "Agent A"
    sys_prompt = config.system_prompt or DEFAULT_SOLO_SYSTEM_PROMPT
    messages: list[dict[str, str]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": str(task["prompt"])},
    ]
    budget = config.solo_max_new_tokens or (config.max_new_tokens * config.max_rounds)
    text, pt, ct = _generate_many(
        backend,
        [messages],
        max_new_tokens=budget,
        temperature=config.temperature,
        top_p=config.top_p,
        seed=config.seed + task_index * 1009,
    )[0]
    messages.append({"role": "assistant", "content": text})
    parsed = parse_swarm_action(text)
    if parsed.final_answer is not None:
        final_ans = parsed.final_answer
        explicit_final = True
    else:
        final_ans = _fallback_final_answer(
            last_visible=parsed.visible_text,
            last_post=parsed.posts[-1] if parsed.posts else "",
            last_raw=text,
        )
        explicit_final = False
    score, passed = _score_answer(env, final_ans, task)
    agent_record = {
        "agent_id": agent_id,
        "messages": messages,
        "final_answer": final_ans,
        "explicit_final": explicit_final,
        "score": score,
        "passed": passed,
        "posted_count": 0,
        "silent": False,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "rounds_used": 1,
    }
    return {
        "task_id": str(task["task_id"]),
        "env_name": str(task.get("env_name") or config.env_name),
        "prompt": str(task["prompt"]),
        "answer": task.get("answer"),
        "mode": "solo",
        "k_agents": 1,
        "max_rounds": 1,
        "board": [],
        "agents": [agent_record],
        "team_accuracy": 1.0 if passed else 0.0,
        "team_any_pass": bool(passed),
        "team_majority_pass": bool(passed),
        "silent_agents": 0,
        "critical_path_tokens": ct,
        "total_completion_tokens": ct,
    }


def _run_single_task_team(
    task: Mapping[str, Any],
    env: RolloutEnvironment,
    backend: Any,
    config: SwarmRolloutConfig,
    *,
    task_index: int,
) -> dict[str, Any]:
    names = agent_names(config.k_agents)
    board = SwarmMessageBoard()
    base_sys_prompt = config.system_prompt or DEFAULT_SWARM_SYSTEM_PROMPT
    env_label = str(task.get("env_name") or config.env_name)

    states: list[_AgentState] = []
    for name in names:
        sys_msg = _compose_agent_system_prompt(
            base_sys_prompt, agent_id=name, peer_names=names, solo=False
        )
        states.append(
            _AgentState(
                agent_id=name,
                messages=[
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": str(task["prompt"])},
                ],
            )
        )

    for turn_idx in range(1, config.max_rounds + 1):
        active = [st for st in states if st.final_answer is None]
        if not active:
            break

        if turn_idx > 1:
            for st in active:
                peer_posts, new_cursor = board.read_since(st.cursor, exclude_agent=st.agent_id)
                st.cursor = new_cursor
                update_text = board.format_updates(
                    peer_posts,
                    round_idx=turn_idx,
                    max_rounds=config.max_rounds,
                    agent_id=st.agent_id,
                )
                st.messages.append({"role": "user", "content": update_text})

        batch_messages = [list(st.messages) for st in active]
        turn_seed = config.seed + task_index * 1009 + turn_idx * 37
        outputs = _generate_many(
            backend,
            batch_messages,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            seed=turn_seed,
        )

        for st, (reply_text, pt, ct) in zip(active, outputs, strict=True):
            st.messages.append({"role": "assistant", "content": reply_text})
            st.prompt_tokens += int(pt)
            st.completion_tokens += int(ct)
            st.rounds_used += 1
            st.last_raw = reply_text

            parsed = parse_swarm_action(reply_text)
            if parsed.visible_text:
                st.last_visible = parsed.visible_text

            for post_body in parsed.posts:
                mentions = extract_mentions(post_body, names)
                extracted = _extract_board_candidate_answer(post_body, env_name=env_label)
                board.post(
                    turn_idx,
                    st.agent_id,
                    post_body,
                    mentions=mentions,
                    extracted_answer=extracted,
                )
                st.posted_count += 1
                st.last_post = post_body
                st.post_texts.append(post_body)

            if parsed.final_answer is not None:
                st.final_answer = parsed.final_answer
                st.explicit_final = True

    agent_records: list[dict[str, Any]] = []
    k = len(states)
    for st in states:
        if st.final_answer is None:
            final_ans = _fallback_final_answer(
                last_visible=st.last_visible,
                last_post=st.last_post,
                last_raw=st.last_raw,
            )
            explicit_final = False
        else:
            final_ans = st.final_answer
            explicit_final = st.explicit_final
        score, passed = _score_answer(env, final_ans, task)
        agent_records.append(
            {
                "agent_id": st.agent_id,
                "messages": st.messages,
                "final_answer": final_ans,
                "explicit_final": explicit_final,
                "score": score,
                "passed": passed,
                "posted_count": st.posted_count,
                "silent": False if k <= 1 else (st.posted_count == 0),
                "prompt_tokens": st.prompt_tokens,
                "completion_tokens": st.completion_tokens,
                "rounds_used": st.rounds_used,
            }
        )

    n_pass = sum(1 for a in agent_records if a["passed"])
    return {
        "task_id": str(task["task_id"]),
        "env_name": env_label,
        "prompt": str(task["prompt"]),
        "answer": task.get("answer"),
        "mode": "team",
        "k_agents": k,
        "max_rounds": config.max_rounds,
        "board": board.to_list(),
        "agents": agent_records,
        "team_accuracy": (n_pass / k) if k else 0.0,
        "team_any_pass": n_pass > 0,
        "team_majority_pass": n_pass > (k / 2.0),
        "silent_agents": sum(1 for a in agent_records if a["silent"]),
        "critical_path_tokens": max((int(a["completion_tokens"]) for a in agent_records), default=0),
        "total_completion_tokens": sum(int(a["completion_tokens"]) for a in agent_records),
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".partial")
    try:
        staged.write_text(text, encoding="utf-8")
        os.replace(staged, path)
    except Exception:
        staged.unlink(missing_ok=True)
        raise


def run_swarm_rollouts(
    tasks_source: str | Path,
    out_dir: str | Path,
    *,
    backend: Any | None = None,
    model: str | Path | None = None,
    adapter_path: str | Path | None = None,
    llm_url: str | None = None,
    api_key: str | None = None,
    device: str = "auto",
    dtype: str = "auto",
    allow_private_lan: bool = False,
    config: SwarmRolloutConfig | None = None,
    max_tasks: int | None = None,
    split: str | None = None,
    eval_fraction: float = 0.3,
    train_tasks: int | None = None,
    eval_tasks: int | None = None,
) -> dict[str, Any]:
    """Run leaderless shared-board rollouts across ``tasks_source`` and write artifacts to ``out_dir``.

    Writes ``rollouts.jsonl`` and ``rollout_summary.json`` (including the SHA-256 of
    ``rollouts.jsonl``) atomically and returns the summary payload.
    """
    cfg = config or SwarmRolloutConfig()
    tasks, env = load_swarm_tasks(
        tasks_source,
        max_tasks=max_tasks,
        seed=cfg.seed,
        env_name=cfg.env_name,
        split=split,
        eval_fraction=eval_fraction,
        train_tasks=train_tasks,
        eval_tasks=eval_tasks,
    )

    owns_backend = backend is None
    active_backend = backend
    if active_backend is None:
        if model is None or not str(model).strip():
            raise ActuatorRefusal(
                "run_swarm_rollouts requires either backend=... or model=..."
            )
        active_backend = build_swarm_backend(
            model,
            adapter_path=adapter_path,
            llm_url=llm_url,
            api_key=api_key,
            device=device,
            dtype=dtype,
            allow_private_lan=allow_private_lan,
        )

    out_path = Path(out_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)
    rollouts: list[dict[str, Any]] = []
    try:
        for idx, task in enumerate(tasks):
            if cfg.solo:
                rec = _run_single_task_solo(task, env, active_backend, cfg, task_index=idx)
            else:
                rec = _run_single_task_team(task, env, active_backend, cfg, task_index=idx)
            rollouts.append(rec)
    finally:
        if owns_backend and hasattr(active_backend, "close"):
            active_backend.close()

    rollouts_file = out_path / "rollouts.jsonl"
    jsonl_payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rollouts)
    _atomic_write_text(rollouts_file, jsonl_payload)
    rollouts_sha = digest_file(rollouts_file)

    from actuator.eval.swarm_eval import evaluate_swarm_rollouts

    metrics = evaluate_swarm_rollouts(rollouts)
    summary: dict[str, Any] = {
        "schema": "actuator.swarm-rollouts/v1",
        "tasks_source": str(tasks_source),
        "split": split,
        "task_ids": [str(r["task_id"]) for r in rollouts],
        "mode": "solo" if cfg.solo else "team",
        "config": asdict(cfg),
        "rollouts_path": str(rollouts_file),
        "rollouts_sha256": rollouts_sha,
        "metrics": metrics,
    }
    summary_file = out_path / "rollout_summary.json"
    _atomic_write_text(
        summary_file,
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )
    return summary

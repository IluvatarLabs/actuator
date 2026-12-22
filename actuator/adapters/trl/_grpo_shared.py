"""Shared GRPO rollout parsing, server HTTP, LoRA validation, reward, and tokenization helpers.

Pure Python at import time (zero top-level ``torch``, ``transformers``, ``trl``, or ``vllm`` imports).
"""

from __future__ import annotations

import concurrent.futures
import inspect
import json
import logging
import math
import urllib.error
import urllib.request
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.probes.envs.base import ToolCall
from actuator.runtime._process import (
    assert_loopback_url,
    find_free_local_port,
)
from actuator.runtime.vllm_server import (
    VllmServerConfig,
    build_vllm_serve_cmd,
    clamp_vllm_gpu_utilization,
    round_vllm_lora_rank,
)

logger = logging.getLogger(__name__)
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_RESERVED_REWARD_KEYS = frozenset(
    {
        "prompt",
        "prompts",
        "completion",
        "completions",
        "completion_ids",
        "group_id",
        "group_ids",
        "finish_reason",
        "finish_reasons",
        "truncated",
        "answer_judge",
        "trainer_state",
    }
)

__all__ = [
    "GenerateFn",
    "GenerationOutput",
    "RolloutBatch",
    "Trajectory",
    "TurnSegment",
    "_call_reward_func",
    "_encode_no_special",
    "_episode_buckets",
    "_is_valid_episode",
    "_normalize_messages",
    "_parse_logprob_token_id_list",
    "_parse_vllm_choice",
    "_resolve_awaitable",
    "_special_token_ids",
    "_tokenize_observation",
    "_tokenize_prompt",
    "_validate_raw_vllm_choice",
    "build_reward_kwargs",
    "build_vllm_managed_cmd",
    "resolve_server_port",
    "save_active_adapter_only",
    "validate_init_adapter_path",
    "validate_lora_for_vllm",
    "vllm_api_base",
    "vllm_request_json",
]


# ---------------------------------------------------------------------------
# Trajectory & Rollout Data Contracts
# ---------------------------------------------------------------------------


@dataclass
class TurnSegment:
    """One contiguous segment of a multi-turn rollout trajectory at the token level."""

    token_ids: list[int]
    logprobs: list[float]
    loss_mask: list[int]
    role: Literal["assistant", "compaction", "tool", "env"] = "assistant"


@dataclass
class Trajectory:
    """One complete single-turn or multi-turn rollout ready for advantage & loss computation."""

    prompt_id: str
    policy_version: int
    end_policy_version: int
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    completion_logprobs: list[float]
    loss_mask: list[int]
    completion_text: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    reward: float = math.nan
    advantage: float = 0.0
    num_turns: int = 1
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    episode_id: str = ""
    segment_index: int = 0
    num_segments: int = 1
    segment_role: Literal["action", "compaction", "mixed"] = "mixed"
    token_weights: list[float] | None = None
    token_roles: list[int] | None = None
    finish_reason: str = ""

    @property
    def ok(self) -> bool:
        return self.error is None and math.isfinite(self.reward) and any(self.loss_mask)

    def staleness(self, current_version: int) -> int:
        return max(0, current_version - self.policy_version)


@dataclass
class RolloutBatch:
    """A full signal-bearing batch of admitted, advantage-scored trajectories."""

    trajectories: list[Trajectory]
    policy_version: int
    mean_staleness: float = 0.0
    max_staleness: int = 0
    oversample_groups: int = 0
    rejected_zero_var: int = 0
    dropped_stale: int = 0

    def min_policy_version(self) -> int:
        if not self.trajectories:
            return self.policy_version
        return min(t.policy_version for t in self.trajectories)


@dataclass
class GenerationOutput:
    """One completion returned by a rollout inference server."""

    prompt_token_ids: list[int]
    token_ids: list[int]
    logprobs: list[float]
    text: str = ""
    finish_reason: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


GenerateFn = Callable[..., Awaitable[list[GenerationOutput]]]


def _episode_buckets(group: Sequence[Trajectory]) -> list[tuple[str, list[int]]]:
    """Group trajectory indices by ``episode_id`` (empty IDs stay 1:1 per trajectory)."""
    buckets: dict[str, list[int]] = {}
    for idx, traj in enumerate(group):
        key = traj.episode_id if traj.episode_id else f"__traj_{idx}"
        buckets.setdefault(key, []).append(idx)
    return list(buckets.items())


def _is_valid_episode(group: Sequence[Trajectory], indices: Sequence[int]) -> bool:
    """Return True iff the episode did not fail, has finite reward, and has trainable tokens."""
    if not indices:
        return False
    if any(group[i].error is not None or not math.isfinite(group[i].reward) for i in indices):
        return False
    return any(group[i].ok for i in indices)


# ---------------------------------------------------------------------------
# vLLM Rollout Choice Parsing & Strict Logprob Validation
# ---------------------------------------------------------------------------


def _parse_logprob_token_id_list(raw_tokens: Sequence[Any], *, field_name: str) -> list[int]:
    """Strictly validate ``token_id:<int>`` entries in a vLLM logprobs token list."""
    if not any(isinstance(tok, str) and tok.startswith("token_id:") for tok in raw_tokens):
        return []
    parsed: list[int] = []
    for idx, tok in enumerate(raw_tokens):
        if not isinstance(tok, str) or not tok.startswith("token_id:"):
            raise RuntimeError(
                f"Sequential vLLM returned mixed/non-token_id entry in logprobs.{field_name} "
                f"at index {idx}: {tok!r}; refusing misaligned rollout."
            )
        tail = tok.removeprefix("token_id:")
        if not (tail.isascii() and tail.isdigit()):
            raise RuntimeError(
                f"Sequential vLLM returned malformed token_id entry in logprobs.{field_name} "
                f"at index {idx}: {tok!r}; refusing misaligned rollout."
            )
        parsed.append(int(tail))
    return parsed


def _extract_raw_lp_fields(lp_block: Any) -> tuple[list[Any] | None, list[int], int | None]:
    if not isinstance(lp_block, Mapping):
        return None, [], None
    if isinstance(lp_block.get("token_logprobs"), list):
        raw_toks = lp_block.get("tokens")
        lp_tok_ids = (
            _parse_logprob_token_id_list(raw_toks, field_name="tokens")
            if isinstance(raw_toks, list)
            else []
        )
        return (
            list(lp_block["token_logprobs"]),
            lp_tok_ids,
            len(raw_toks) if isinstance(raw_toks, list) else None,
        )
    if isinstance(lp_block.get("content"), list):
        content_list = lp_block["content"]
        raw_lps = [e.get("logprob") if isinstance(e, Mapping) else None for e in content_list]
        raw_toks = [e.get("token") if isinstance(e, Mapping) else None for e in content_list]
        return (
            raw_lps,
            _parse_logprob_token_id_list(raw_toks, field_name="content"),
            len(raw_toks),
        )
    return None, [], None


def _validate_raw_vllm_choice(choice: Mapping[str, Any]) -> tuple[list[int], list[float]]:
    """Strictly validate raw vLLM choice ``token_ids`` and finite ``logprobs`` BEFORE parsing."""
    raw_lps_seq, lp_token_ids, lp_tokens_count = _extract_raw_lp_fields(choice.get("logprobs"))
    token_ids_raw = choice.get("token_ids")

    if isinstance(token_ids_raw, list):
        raw_ids: list[int] = []
        for idx, tid in enumerate(token_ids_raw):
            if isinstance(tid, bool) or not isinstance(tid, int):
                raise RuntimeError(
                    f"Sequential vLLM returned non-integer token_id at index {idx}: {tid!r}."
                )
            raw_ids.append(int(tid))
        if lp_token_ids and lp_token_ids != raw_ids:
            raise RuntimeError(
                "Sequential vLLM token_ids disagree with logprobs token_id entries "
                f"(len {len(raw_ids)} vs {len(lp_token_ids)}); refusing misaligned rollout."
            )
        if lp_tokens_count is not None and lp_tokens_count != len(raw_ids):
            raise RuntimeError(
                f"Sequential vLLM returned {lp_tokens_count} logprobs tokens for "
                f"{len(raw_ids)} token_ids; refusing misaligned rollout."
            )
    elif lp_token_ids:
        raw_ids = lp_token_ids
    else:
        msg = choice.get("message")
        text_val = str(
            choice.get("text") or (msg.get("content") if isinstance(msg, Mapping) else "") or ""
        )
        if text_val:
            raise RuntimeError(
                "Sequential vLLM omitted exact token_ids for a non-empty completion; refusing "
                "to re-encode completion text for off-policy importance sampling."
            )
        raw_ids = []

    if not raw_ids:
        if raw_lps_seq:
            raise RuntimeError(
                f"Sequential vLLM returned {len(raw_lps_seq)} logprobs for an empty token_ids "
                "completion; refusing misaligned rollout."
            )
        return [], []

    if raw_lps_seq is None:
        raise RuntimeError(
            "Sequential vLLM omitted logprobs for a non-empty completion; refusing to train "
            "without sampling_per_token_logps."
        )
    if len(raw_lps_seq) != len(raw_ids):
        raise RuntimeError(
            f"Sequential vLLM returned {len(raw_lps_seq)} logprobs for {len(raw_ids)} token_ids; "
            "refusing to pad or truncate sampling_per_token_logps."
        )

    validated_lps: list[float] = []
    for idx, lp_val in enumerate(raw_lps_seq):
        if lp_val is None or isinstance(lp_val, bool) or not isinstance(lp_val, (int, float)):
            raise RuntimeError(
                f"Sequential vLLM returned missing/non-numeric logprob at token {idx}: {lp_val!r}; "
                "refusing to substitute 0.0 for sampling_per_token_logps."
            )
        flp = float(lp_val)
        if not math.isfinite(flp):
            raise RuntimeError(
                f"Sequential vLLM returned non-finite logprob at token {idx}: {lp_val!r}; "
                "refusing to train on corrupt sampling_per_token_logps."
            )
        validated_lps.append(flp)
    return raw_ids, validated_lps


def _parse_vllm_choice(
    choice: Mapping[str, Any],
    fallback_prompt_ids: Sequence[int],
    tokenizer: Any = None,
) -> GenerationOutput:
    """Parse one vLLM ``/v1/completions`` or ``/v1/chat/completions`` choice into exact tokens."""
    prompt_ids = list(choice.get("prompt_token_ids") or fallback_prompt_ids)
    text = str(choice.get("text") or "")
    tool_calls: list[ToolCall] = []

    msg = choice.get("message")
    if isinstance(msg, Mapping):
        if not text:
            text = str(msg.get("content") or "")
        for idx, raw_tc in enumerate(msg.get("tool_calls") or ()):
            fn = raw_tc.get("function", {}) if isinstance(raw_tc, Mapping) else {}
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            tool_calls.append(
                ToolCall(
                    name=str(fn.get("name", "")),
                    arguments=args if isinstance(args, dict) else {},
                    call_id=str(raw_tc.get("id") or f"call_{idx}"),
                )
            )

    lp_block = choice.get("logprobs")
    parsed_ids: list[int] = []
    parsed_lps: list[float] = []
    if isinstance(lp_block, Mapping):
        if isinstance(lp_block.get("content"), list):
            for entry in lp_block["content"]:
                lp = entry.get("logprob", 0.0)
                parsed_lps.append(0.0 if lp is None or math.isnan(float(lp)) else float(lp))
                tok_str = str(entry.get("token", ""))
                if tok_str.startswith("token_id:"):
                    parsed_ids.append(int(tok_str.removeprefix("token_id:")))
        elif "token_logprobs" in lp_block:
            for lp in lp_block.get("token_logprobs") or ():
                parsed_lps.append(0.0 if lp is None or math.isnan(float(lp)) else float(lp))
            for tok in lp_block.get("tokens") or ():
                tok_str = str(tok)
                if tok_str.startswith("token_id:"):
                    parsed_ids.append(int(tok_str.removeprefix("token_id:")))

    token_ids_raw = choice.get("token_ids")
    if isinstance(token_ids_raw, list) and token_ids_raw:
        token_ids = [int(t) for t in token_ids_raw]
    elif parsed_ids:
        token_ids = parsed_ids
    elif tokenizer is not None and text:
        token_ids = list(tokenizer.encode(text, add_special_tokens=False))
    else:
        token_ids = []

    if len(parsed_lps) < len(token_ids):
        parsed_lps.extend([0.0] * (len(token_ids) - len(parsed_lps)))
    elif len(parsed_lps) > len(token_ids):
        parsed_lps = parsed_lps[: len(token_ids)]
    if not text and token_ids and tokenizer is not None:
        text = tokenizer.decode(token_ids, skip_special_tokens=True)

    return GenerationOutput(
        prompt_token_ids=[int(t) for t in prompt_ids],
        token_ids=token_ids,
        logprobs=parsed_lps,
        text=text,
        finish_reason=str(choice.get("finish_reason") or ""),
        tool_calls=tool_calls,
    )


# ---------------------------------------------------------------------------
# Managed vLLM / Loopback HTTP & Adapter Validation Helpers
# ---------------------------------------------------------------------------


def vllm_api_base(url: str) -> str:
    """Normalize a vLLM base URL by stripping trailing slashes and ``/v1``."""
    base = str(url or "").strip().rstrip("/")
    return base[: -len("/v1")] if base.endswith("/v1") else base


def resolve_server_port(port: int, *, host: str = "127.0.0.1") -> int:
    """Return ``port`` if positive, else allocate a free ephemeral loopback port."""
    return int(port) if int(port) > 0 else find_free_local_port(host)


def vllm_request_json(
    url: str,
    payload: Mapping[str, Any] | None = None,
    *,
    method: str = "POST",
    api_key: str | None = None,
    timeout: float = 60.0,
    require_loopback: bool = True,
) -> dict[str, Any]:
    """Send a proxy-bypassed JSON HTTP request to a vLLM control or OpenAI endpoint."""
    target = assert_loopback_url(url, label="vLLM server") if require_loopback else str(url)
    headers: dict[str, str] = {}
    body: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(dict(payload)).encode("utf-8")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(target, data=body, headers=headers, method=method)
    with _LOOPBACK_OPENER.open(req, timeout=float(timeout)) as resp:
        raw = resp.read().decode("utf-8", errors="replace").strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {"raw": raw}
        return parsed if isinstance(parsed, dict) else {"value": parsed}


def build_vllm_managed_cmd(
    cfg: VllmServerConfig,
    *,
    vram_limit_gb: float | None = None,
    gpu_index: int = 0,
    gpu_uuid: str | None = None,
) -> tuple[list[str], dict[str, str], str, float | None]:
    """Clamp VRAM headroom when requested and delegate command building to ``vllm_server``."""
    clamped_util = cfg.gpu_memory_utilization
    if clamped_util is not None and (vram_limit_gb is not None or gpu_uuid is not None):
        clamped_util = clamp_vllm_gpu_utilization(
            clamped_util,
            vram_limit_gb=vram_limit_gb,
            gpu_index=gpu_index,
            gpu_uuid=gpu_uuid,
        )
        cfg = VllmServerConfig(**{**cfg.__dict__, "gpu_memory_utilization": clamped_util})
    cmd, env_out, base_url = build_vllm_serve_cmd(cfg)
    return cmd, env_out, base_url, clamped_util


def validate_init_adapter_path(adapter_path: str | Path) -> Path:
    """Validate that an initial PEFT LoRA adapter directory exists and holds ``adapter_config.json``."""
    target = Path(adapter_path).expanduser()
    if not target.is_dir() or not (target / "adapter_config.json").is_file():
        raise ActuatorRefusal(
            (
                "Initial LoRA adapter path is missing or does not contain "
                f"adapter_config.json: {target}"
            ),
            code="refused",
            facts={"init_adapter_path": str(target)},
        )
    return target.resolve()


def validate_lora_for_vllm(model: Any, *, fallback_rank: int | None = None) -> int:
    """Validate a PEFT LoRA adapter for vLLM serving and return max effective LoRA rank."""
    peft_cfgs = getattr(model, "peft_config", None)
    if not isinstance(peft_cfgs, Mapping) or not peft_cfgs:
        return int(fallback_rank or 32)

    try:
        from trl.trainer.async_grpo_trainer import validate_lora_for_vllm_sync
    except ImportError:
        validate_lora_for_vllm_sync = None

    cfg: Any = None
    if validate_lora_for_vllm_sync is not None:
        try:
            cfg = validate_lora_for_vllm_sync(model)
        except ValueError as exc:
            raise ActuatorRefusal(
                f"vLLM cannot serve this LoRA adapter: {exc}. "
                "Use standard plain LoRA (no DoRA, bias='none', no modules_to_save, rank <= 512).",
                code="compat_conflict",
            ) from exc

    if cfg is None:
        active = getattr(model, "active_adapters", None)
        active_name = (
            str(active[0])
            if isinstance(active, Sequence) and not isinstance(active, str) and active
            else str(getattr(model, "active_adapter", None) or "default")
        )
        cfg = peft_cfgs.get(active_name) or next(iter(peft_cfgs.values()))

    reasons: list[str] = []
    if bool(getattr(cfg, "use_dora", False)):
        reasons.append("use_dora=True is unsupported by vLLM LoRA")
    bias_val = str(getattr(cfg, "bias", "none") or "none").strip().lower()
    if bias_val != "none":
        reasons.append(f"bias={bias_val!r} is unsupported by vLLM LoRA (requires 'none')")
    if bool(getattr(cfg, "modules_to_save", None)):
        reasons.append(
            f"modules_to_save={getattr(cfg, 'modules_to_save')!r} is not loaded by vLLM LoRA"
        )
    if bool(getattr(cfg, "trainable_token_indices", None)):
        reasons.append("trainable_token_indices is not loaded by vLLM LoRA")

    base_r = int(getattr(cfg, "r", 0) or fallback_rank or 32)
    rank_pattern = getattr(cfg, "rank_pattern", None)
    pattern_ranks = (
        [
            int(v)
            for v in rank_pattern.values()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        if isinstance(rank_pattern, Mapping)
        else []
    )
    max_effective_rank = max([base_r, *pattern_ranks]) if pattern_ranks else base_r
    try:
        round_vllm_lora_rank(max_effective_rank)
    except ActuatorRefusal:
        reasons.append(
            (
                f"max effective LoRA rank {max_effective_rank} exceeds vLLM maximum supported "
                "rank (512)"
            )
        )

    if reasons:
        raise ActuatorRefusal(
            "vLLM cannot serve this LoRA adapter: " + "; ".join(reasons) + ". "
            "Use plain LoRA (use_dora=False, bias='none', no modules_to_save, max rank <= 512).",
            code="compat_conflict",
            facts={"max_lora_rank": max_effective_rank, "reasons": reasons},
        )
    return max_effective_rank


def save_active_adapter_only(unwrapped: Any, dest_dir: str | Path) -> Path:
    """Save only the active trainable PEFT adapter (excluding a frozen ``reference`` adapter)."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict[str, Any] = {}
    peft_cfgs = getattr(unwrapped, "peft_config", None)
    if isinstance(peft_cfgs, Mapping) and "reference" in peft_cfgs:
        active_name = getattr(unwrapped, "active_adapter", None)
        if not isinstance(active_name, str) or not active_name or active_name == "reference":
            active_name = "default"
        try:
            save_sig = inspect.signature(unwrapped.save_pretrained).parameters
        except (TypeError, ValueError):
            save_sig = {}
        if "selected_adapters" in save_sig:
            save_kwargs["selected_adapters"] = [active_name]
    unwrapped.save_pretrained(str(dest), **save_kwargs)
    return dest


# ---------------------------------------------------------------------------
# Reward Scoring & Tokenization Helpers
# ---------------------------------------------------------------------------


def _resolve_awaitable(value: Any) -> Any:
    """Run an awaitable reward result synchronously, safely handling running event loops."""
    if not inspect.isawaitable(value):
        return value
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(value)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, value).result()


def build_reward_kwargs(
    fn: Callable[..., Any],
    extra_cols: Mapping[str, Any],
    runtime_ctx: Mapping[str, Any],
) -> dict[str, Any]:
    """Filter dataset columns and runtime context against ``fn``'s signature."""
    call_kwargs = {k: v for k, v in extra_cols.items() if k not in _RESERVED_REWARD_KEYS}
    try:
        sig = inspect.signature(fn)
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        for key, val in runtime_ctx.items():
            if accepts_kwargs or key in sig.parameters:
                call_kwargs[key] = val
        if not accepts_kwargs:
            call_kwargs = {k: v for k, v in call_kwargs.items() if k in sig.parameters}
    except (TypeError, ValueError):
        call_kwargs.update(runtime_ctx)
    return call_kwargs


def _call_reward_func(
    fn: Callable[..., Any],
    *,
    prompts: list[Any],
    completions: list[Any],
    completion_ids: list[list[int]],
    rows: Sequence[Mapping[str, Any]],
    finish_reasons: Sequence[str] = (),
    truncated: Sequence[bool] = (),
    group_ids: Sequence[Any] | None = None,
    answer_judge: Any = None,
    trainer_state: Any = None,
) -> list[float | None]:
    """Invoke a sync or async TRL-compatible reward callable safely (preserving None/NaN)."""
    n = len(completions)
    rt_finish = list(finish_reasons) if len(finish_reasons) == n else [""] * n
    rt_trunc = list(truncated) if len(truncated) == n else [False] * n
    extra_cols: dict[str, list[Any]] = {}
    if rows:
        all_keys = sorted({k for row in rows for k in row.keys()} - _RESERVED_REWARD_KEYS)
        extra_cols = {key: [row.get(key) for row in rows] for key in all_keys}
    g_list = list(group_ids) if group_ids is not None else list(range(n))
    runtime_ctx: dict[str, Any] = {
        "prompts": prompts,
        "completions": completions,
        "completion_ids": completion_ids,
        "finish_reasons": rt_finish,
        "finish_reason": rt_finish,
        "truncated": rt_trunc,
        "group_ids": g_list,
        "group_id": g_list,
    }
    if answer_judge is not None:
        runtime_ctx["answer_judge"] = answer_judge
    if trainer_state is not None:
        runtime_ctx["trainer_state"] = trainer_state
    kwargs = build_reward_kwargs(fn, extra_cols, runtime_ctx)
    raw_list = list(_resolve_awaitable(fn(**kwargs)))
    if len(raw_list) != n:
        raise RuntimeError(
            f"Reward callable {getattr(fn, '__name__', repr(fn))} returned {len(raw_list)} "
            f"values for {n} completions."
        )
    out: list[float | None] = []
    for val in raw_list:
        if val is None or isinstance(val, bool):
            out.append(None)
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            out.append(None)
            continue
        out.append(fval if math.isfinite(fval) else None)
    return out


def _normalize_messages(prompt: Any) -> list[dict[str, Any]]:
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], Mapping):
        return [dict(m) for m in prompt]
    return [{"role": "user", "content": str(prompt)}]


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(t) for t in ids]


def _special_token_ids(tokenizer: Any) -> set[int]:
    specials: set[int] = set()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        specials.add(eos_id)
    elif isinstance(eos_id, (list, tuple, set)):
        specials.update(int(x) for x in eos_id if isinstance(x, int))
    all_special = getattr(tokenizer, "all_special_ids", None)
    if all_special:
        specials.update(int(x) for x in all_special if isinstance(x, int))
    return specials


def _tokenize_prompt(
    tokenizer: Any,
    prompt: Any,
    *,
    tools_schema: list[Any] | None = None,
    enable_thinking: bool | None = None,
) -> list[int]:
    """Tokenize a string or chat message list into exact prompt token IDs."""
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
        return list(prompt)
    if isinstance(prompt, list) and hasattr(tokenizer, "apply_chat_template"):
        kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
        if tools_schema:
            kwargs["tools"] = tools_schema
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        try:
            rendered = tokenizer.apply_chat_template(prompt, **kwargs)
        except TypeError:
            kwargs.pop("tools", None)
            try:
                rendered = tokenizer.apply_chat_template(prompt, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                rendered = tokenizer.apply_chat_template(prompt, **kwargs)
        if isinstance(rendered, Mapping) and "input_ids" in rendered:
            return [int(t) for t in rendered["input_ids"]]
        if hasattr(rendered, "input_ids"):
            return [int(t) for t in rendered.input_ids]
        return [int(t) for t in rendered]
    text = (
        prompt
        if isinstance(prompt, str)
        else "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}"
            for m in prompt
            if isinstance(m, Mapping)
        )
    )
    encoded = tokenizer(text, add_special_tokens=True)
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(t) for t in ids]


def _tokenize_observation(
    tokenizer: Any,
    observation: str,
    *,
    role: str = "user",
    prev_token_ids: Sequence[int] | None = None,
    messages_before: Sequence[Mapping[str, Any]] | None = None,
    enable_thinking: bool | None = None,
) -> list[int]:
    """Tokenize a tool/environment observation appended between multi-turn assistant replies."""
    if (
        messages_before is not None
        and bool(getattr(tokenizer, "chat_template", None))
        and hasattr(tokenizer, "apply_chat_template")
    ):
        sentinel = "__ACTUATOR_OBS_SENTINEL__"
        while sentinel in observation:
            sentinel = f"__ACTUATOR_OBS_{uuid.uuid4().hex[:8]}__"
        for target_role in [role, "user"] if role != "user" else ["user"]:
            probe_msgs = [
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": sentinel},
                {"role": target_role, "content": observation},
            ]
            tmpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if enable_thinking is not None:
                tmpl_kwargs["enable_thinking"] = enable_thinking
            try:
                rendered = tokenizer.apply_chat_template(probe_msgs, **tmpl_kwargs)
            except TypeError:
                tmpl_kwargs.pop("enable_thinking", None)
                try:
                    rendered = tokenizer.apply_chat_template(probe_msgs, **tmpl_kwargs)
                except (RuntimeError, ValueError, KeyError, TypeError) as exc:
                    logger.debug("Chat template probe failed for role=%r: %s", target_role, exc)
                    continue
            except (RuntimeError, ValueError, KeyError) as exc:
                logger.debug("Chat template probe failed for role=%r: %s", target_role, exc)
                continue
            if isinstance(rendered, str) and sentinel in rendered:
                suffix_ids = _encode_no_special(
                    tokenizer, rendered[rendered.index(sentinel) + len(sentinel) :]
                )
                if prev_token_ids and suffix_ids:
                    if int(prev_token_ids[-1]) == int(suffix_ids[0]) and int(
                        suffix_ids[0]
                    ) in _special_token_ids(tokenizer):
                        suffix_ids = suffix_ids[1:]
                return suffix_ids
    return _encode_no_special(tokenizer, f"\n{observation}\n")

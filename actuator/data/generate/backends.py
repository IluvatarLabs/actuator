"""Inference backends (Ollama, vLLM, local HF transformers) and reward grading for generation/filtering.

Routes all HTTP JSON calls through canonical :func:`actuator.eval.providers.http_post_json` via
:mod:`actuator.data._synth`. Zero top-level PyTorch imports.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from actuator.data._synth import is_http_400_error, post_provider_json
from actuator.data.rows import DataRefusal
from actuator.errors import ActuatorRefusal

if TYPE_CHECKING:
    from actuator.recipes.data import GenerateSpec

OLLAMA_TIMEOUT_SECONDS = 600
DEFAULT_VLLM_URL = "http://127.0.0.1:8000"
VLLM_TIMEOUT_SECONDS = 600


def _row(prompt: Any, answer: str, provenance: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "prompt": prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}],
        "completion": [{"role": "assistant", "content": answer}],
        "provenance": dict(provenance),
    }


def _as_finite_score(value: Any) -> float:
    if value is None:
        return math.nan
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def _grade_env(
    loaded_env: Any, rows: Sequence[Mapping[str, Any]], answers: Sequence[Sequence[str]]
) -> list[list[float]]:
    flat_rows = [dict(row) for row, grp in zip(rows, answers, strict=True) for _ in grp]
    flat_completions = [text for grp in answers for text in grp]
    flat_prompts = [row["prompt"] for row in flat_rows]
    columns = {
        key: [row.get(key) for row in flat_rows]
        for key in dict.fromkeys(k for r in flat_rows for k in r)
        if key not in ("prompt", "completion", "completion_ids")
    }
    reward_fn = (
        loaded_env.reward_func() if callable(getattr(loaded_env, "reward_func", None)) else None
    )
    if callable(reward_fn):
        raw_scores: Sequence[Any] = reward_fn(
            completions=flat_completions, prompts=flat_prompts, **columns
        )
    else:
        collected: list[float] = []
        for row, comp in zip(flat_rows, flat_completions, strict=True):
            state = loaded_env.reset(row)
            try:
                collected.append(_as_finite_score(loaded_env.score(state, comp, row)))
            finally:
                if callable(getattr(loaded_env, "close_episode", None)):
                    loaded_env.close_episode(state)
        raw_scores = collected
    if len(raw_scores) != len(flat_completions):
        raise DataRefusal(
            (
                f"environment scorer returned {len(raw_scores)} scores for "
                f"{len(flat_completions)} rollouts"
            )
        )
    normalized = [_as_finite_score(s) for s in raw_scores]
    out = []
    start = 0
    for grp in answers:
        out.append(normalized[start : start + len(grp)])
        start += len(grp)
    return out


def _combine_scores(
    reward_scores: list[list[float]] | None, env_scores: list[list[float]] | None
) -> list[list[float]]:
    if reward_scores is None:
        assert env_scores is not None
        return env_scores
    if env_scores is None:
        return [[_as_finite_score(s) for s in grp] for grp in reward_scores]
    combined: list[list[float]] = []
    for r_grp, e_grp in zip(reward_scores, env_scores, strict=True):
        merged = []
        for r_val, e_val in zip(r_grp, e_grp, strict=True):
            rc = _as_finite_score(r_val)
            ec = _as_finite_score(e_val)
            merged.append(math.nan if (math.isnan(rc) or math.isnan(ec)) else min(rc, ec))
        combined.append(merged)
    return combined


def _reward_needs_trl(reward: str) -> bool:
    return any(
        item.split("=", 1)[0].strip().startswith(("trl:", "rm:")) for item in reward.split(",")
    )


@dataclass
class _FilterTrainerState:
    global_step: int = 0
    epoch: float | None = 0.0
    max_steps: int = 0
    num_train_epochs: int = 0
    log_history: list[Any] = field(default_factory=list)
    is_local_process_zero: bool = True
    is_world_process_zero: bool = True


def _grade(
    reward: str,
    rows: Sequence[Mapping[str, Any]],
    answers: Sequence[Sequence[str]],
    *,
    chat: bool,
    finish_reasons: Sequence[Sequence[str | None]] | None = None,
    answer_judge: Any = None,
) -> list[list[float]]:
    flat_rows: list[dict[str, Any]] = []
    flat_texts: list[str] = []
    flat_group_ids: list[int] = []
    flat_reasons: list[str | None] = []
    for row_idx, (row, grp) in enumerate(zip(rows, answers, strict=True)):
        r_grp = (
            finish_reasons[row_idx]
            if (finish_reasons is not None and row_idx < len(finish_reasons))
            else [None] * len(grp)
        )
        for text, reason in zip(grp, r_grp, strict=True):
            flat_rows.append(dict(row))
            flat_texts.append(text)
            flat_group_ids.append(row_idx)
            flat_reasons.append(reason)
    if not flat_rows:
        return [[] for _ in answers]

    truncated_flags = [str(r or "").strip().lower() == "length" for r in flat_reasons]
    if _reward_needs_trl(reward):
        from actuator.adapters.trl.measure import grade

        measured: dict[str, Any] = {
            "completions": flat_texts,
            "completion_ids": [[] for _ in flat_rows],
            "chat": chat,
            "group_ids": flat_group_ids,
            "finish_reasons": flat_reasons,
            "truncated": truncated_flags,
            **({"answer_judge": answer_judge} if answer_judge is not None else {}),
        }
        scores = grade(
            reward, {"rows": flat_rows, "shape": "prompt-only"}, measured, nan_on_unscored=True
        )
        out = []
        start = 0
        for grp in answers:
            out.append(scores[start : start + len(grp)])
            start += len(grp)
        return out

    from actuator.probes.reward import reward_functions

    if chat:
        from actuator.data.rows import conversational

        flat_rows = [conversational(r, "prompt-only") for r in flat_rows]

    funcs, weights = reward_functions(reward, flat_rows)
    prompts = [r["prompt"] for r in flat_rows]
    is_conv = (
        isinstance(prompts[0], list)
        and bool(prompts[0])
        and isinstance(prompts[0][0], Mapping)
        and "role" in prompts[0][0]
    )
    completions: list[Any] = (
        [[{"role": "assistant", "content": t}] for t in flat_texts] if is_conv else list(flat_texts)
    )
    reserved = frozenset(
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
    columns = {
        k: [r.get(k) for r in flat_rows]
        for k in dict.fromkeys(k for r in flat_rows for k in r)
        if k not in reserved
    }
    extra_ctx: dict[str, Any] = {
        "group_ids": flat_group_ids,
        "group_id": flat_group_ids,
        "finish_reasons": flat_reasons,
        "finish_reason": flat_reasons,
        "truncated": truncated_flags,
        "completion_ids": [[] for _ in flat_rows],
        "trainer_state": _FilterTrainerState(),
        "log_extra": lambda *a, **kw: None,
        "log_metric": lambda *a, **kw: None,
        **({"answer_judge": answer_judge} if answer_judge is not None else {}),
    }

    totals = [0.0] * len(flat_rows)
    valid_counts = [0] * len(flat_rows)
    for func, weight in zip(funcs, weights or [1.0] * len(funcs), strict=True):
        call_kwargs: dict[str, Any] = dict(columns)
        try:
            sig = inspect.signature(func)
            accepts_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            for k, v in extra_ctx.items():
                if accepts_kw or k in sig.parameters:
                    call_kwargs[k] = v
                else:
                    call_kwargs.pop(k, None)
            if not accepts_kw:
                call_kwargs = {k: v for k, v in call_kwargs.items() if k in sig.parameters}
        except (TypeError, ValueError):
            call_kwargs.update(extra_ctx)
        raw_scores = func(prompts=prompts, completions=completions, **call_kwargs)
        if inspect.isawaitable(raw_scores):
            raw_scores = asyncio.run(raw_scores)
        for i, score in enumerate(raw_scores):
            if score is not None:
                num = float(score)
                if math.isfinite(num):
                    totals[i] += float(weight) * num
                    valid_counts[i] += 1

    final = [totals[i] if valid_counts[i] > 0 else float("nan") for i in range(len(flat_rows))]
    out = []
    start = 0
    for grp in answers:
        out.append(final[start : start + len(grp)])
        start += len(grp)
    return out


def _best(
    asked: Sequence[Mapping[str, Any]],
    kept: Sequence[Sequence[tuple[str, dict[str, Any]]]],
    reward: str,
    *,
    pairs: bool,
) -> list[dict[str, Any]]:
    rewards = _grade(reward, asked, [[t for t, _ in grp] for grp in kept], chat=True)
    rows: list[dict[str, Any]] = []
    for row, grp, scores in zip(asked, kept, rewards, strict=True):
        finite = [i for i, s in enumerate(scores) if math.isfinite(s)]
        if not finite:
            continue
        best = max(finite, key=lambda i: (scores[i], -i))
        prov = {**grp[best][1], "reward": scores[best], "best_of": len(grp)}
        if not pairs:
            rows.append(_row(row["prompt"], grp[best][0], prov))
            continue
        worst = min(finite, key=lambda i: (scores[i], i))
        if scores[best] == scores[worst]:
            continue
        prompt = row["prompt"]
        rows.append(
            {
                "prompt": prompt
                if isinstance(prompt, list)
                else [{"role": "user", "content": prompt}],
                "chosen": [{"role": "assistant", "content": grp[best][0]}],
                "rejected": [{"role": "assistant", "content": grp[worst][0]}],
                "provenance": {
                    **prov,
                    "rejected_sample": grp[worst][1]["sample"],
                    "rejected_reward": scores[worst],
                },
            }
        )
    return rows


def _ollama(
    spec: GenerateSpec, *, disable_thinking: bool = False
) -> Callable[[Sequence[str], int], list[str]]:
    url = spec.endpoint.rstrip("/") + "/api/chat"
    send_think = bool(disable_thinking)

    def _post(body: Mapping[str, Any]) -> str:
        resp = post_provider_json(
            url, body, timeout=OLLAMA_TIMEOUT_SECONDS, allow_loopback=True, max_retries=0
        )
        return str(resp["message"]["content"])

    def one(prompt: str, seed: int) -> str:
        nonlocal send_think
        body: dict[str, Any] = {
            "model": spec.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"seed": seed, "num_predict": spec.max_new_tokens},
        }
        if send_think:
            body["think"] = False
            try:
                return _post(body)
            except Exception as exc:
                if not is_http_400_error(exc):
                    raise
                send_think = False
                body.pop("think", None)
        return _post(body)

    return lambda prompts, seed: [one(p, seed) for p in prompts]


def _transformers(
    spec: GenerateSpec,
    batch: int,
    asked: list[dict[str, Any]],
    *,
    enable_thinking: bool | None = None,
) -> Callable[[Sequence[str], int], list[str]]:
    from actuator.adapters.inference.transformers import chat_completer

    return chat_completer(
        spec.model,
        spec.max_new_tokens,
        [r["prompt"] for r in asked],
        batch_size=batch,
        enable_thinking=enable_thinking,
    )


def _load_hf_model_and_tokenizer(model: str, quantization: str | None) -> tuple[Any, Any, set[int]]:
    import torch

    from actuator.adapters.loading import loaders
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(model)
    model_class, tokenizer_class = loaders(None, None)
    tokenizer = tokenizer_class.from_pretrained(source, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantized: dict[str, Any] = {}
    if quantization == "nf4":
        from transformers import BitsAndBytesConfig

        quantized["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    try:
        loaded = model_class.from_pretrained(
            source, revision=revision, device_map="auto", dtype="auto", **quantized
        ).eval()
    except TypeError:
        loaded = model_class.from_pretrained(
            source, revision=revision, device_map="auto", torch_dtype="auto", **quantized
        ).eval()

    eos_ids: set[int] = set()
    raw_eos = getattr(loaded.config, "eos_token_id", None)
    if isinstance(raw_eos, int):
        eos_ids.add(raw_eos)
    elif isinstance(raw_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in raw_eos if isinstance(x, int))
    if isinstance(tokenizer.eos_token_id, int):
        eos_ids.add(tokenizer.eos_token_id)
    return loaded, tokenizer, eos_ids


def _encode_hf_prompts(
    model: str,
    loaded: Any,
    tokenizer: Any,
    prompts: Sequence[Any],
    *,
    enable_thinking: bool | None,
    reasoning_effort: str | None,
) -> list[list[int]]:
    from actuator.adapters.inference.transformers import NoRoom, _apply_chat_template, context, room

    effort = (
        str(reasoning_effort).strip()
        if reasoning_effort and str(reasoning_effort).strip()
        else None
    )
    encoded_ids: list[list[int]] = []
    for prompt in prompts:
        turns = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        extra = {"reasoning_effort": effort} if effort is not None else {}
        try:
            enc = _apply_chat_template(
                tokenizer,
                turns,
                enable_thinking=enable_thinking,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                **extra,
            )
        except TypeError:
            enc = _apply_chat_template(
                tokenizer,
                turns,
                enable_thinking=enable_thinking,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
            )
        encoded_ids.append(list(enc["input_ids"]))

    if context(loaded.config) < float("inf"):
        full = [
            (len(ids), str(p[-1]["content"] if isinstance(p, list) else p)[-60:])
            for p, ids in zip(prompts, encoded_ids, strict=True)
            if room(loaded.config, len(ids), 1) < 1
        ]
        if full:
            length, ends = max(full)
            raise NoRoom(
                model,
                loaded.config,
                (
                    f"Too long: {len(full)} of {len(prompts)} prompts; the longest, which "
                    f"ends {ends!r},"
                ),
                length,
                "shorten every such prompt, or use a model with a longer context",
            )
    return encoded_ids


def _run_hf_chunk(
    loaded: Any,
    tokenizer: Any,
    eos_ids: set[int],
    chunk_ids: list[list[int]],
    *,
    n_seqs: int,
    max_new_tokens: int,
    chunk_seed: int,
) -> tuple[list[list[str]], list[list[str | None]]]:
    import torch
    from transformers import set_seed

    from actuator.adapters.inference.transformers import GRPO_SAMPLING, room

    left = room(loaded.config, max(len(ids) for ids in chunk_ids), max_new_tokens)
    if left < max_new_tokens and len(chunk_ids) > 1:
        t_groups: list[list[str]] = []
        r_groups: list[list[str | None]] = []
        for off, single in enumerate(chunk_ids):
            tg, rg = _run_hf_chunk(
                loaded,
                tokenizer,
                eos_ids,
                [single],
                n_seqs=n_seqs,
                max_new_tokens=max_new_tokens,
                chunk_seed=chunk_seed + off,
            )
            t_groups.extend(tg)
            r_groups.extend(rg)
        return t_groups, r_groups
    if left < 1:
        return [[""] * n_seqs for _ in chunk_ids], [["length"] * n_seqs for _ in chunk_ids]

    inputs = tokenizer.pad(
        {"input_ids": chunk_ids}, padding=True, padding_side="left", return_tensors="pt"
    ).to(loaded.device)
    prompt_width = int(inputs["input_ids"].shape[1])
    set_seed(chunk_seed)
    with torch.inference_mode():
        output = loaded.generate(
            **inputs,
            max_new_tokens=left,
            num_return_sequences=n_seqs,
            pad_token_id=tokenizer.pad_token_id,
            **GRPO_SAMPLING,
        )
    gen_only = output[:, prompt_width:]
    decoded = tokenizer.batch_decode(gen_only, skip_special_tokens=True)
    pad_id = tokenizer.pad_token_id
    reasons: list[str | None] = []
    for row_idx in range(gen_only.shape[0]):
        non_pad = [tok for tok in gen_only[row_idx].tolist() if pad_id is None or tok != pad_id]
        hit_eos = any(tok in eos_ids for tok in non_pad) if eos_ids else False
        reasons.append("length" if (len(non_pad) >= left and not hit_eos) else "stop")
    return (
        [decoded[i * n_seqs : (i + 1) * n_seqs] for i in range(len(chunk_ids))],
        [reasons[i * n_seqs : (i + 1) * n_seqs] for i in range(len(chunk_ids))],
    )


def _hf_batched_generate_with_meta(
    model: str,
    prompts: Sequence[Any],
    *,
    samples: int,
    max_new_tokens: int,
    seed: int,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    batch_size: int | None = None,
    quantization: str | None = None,
    on_prompt_done: Callable[[int, list[str], list[str | None]], None] | None = None,
) -> tuple[list[list[str]], list[list[str | None]]]:
    import torch

    from actuator.eval.runtime import DEFAULT_BATCH_SIZE

    loaded, tokenizer, eos_ids = _load_hf_model_and_tokenizer(model, quantization)
    encoded_ids = _encode_hf_prompts(
        model,
        loaded,
        tokenizer,
        prompts,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
    )

    def _is_oom(exc: BaseException) -> bool:
        oom_types = tuple(
            t
            for t in (
                getattr(torch, "OutOfMemoryError", None),
                getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
            )
            if t
        )
        return isinstance(exc, oom_types) or (
            isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
        )

    def _clear_cache() -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    answers: list[list[str]] = []
    finish_reasons: list[list[str | None]] = []
    cur_batch = max(1, min(batch_size or DEFAULT_BATCH_SIZE, len(encoded_ids)))
    cur_seq_chunk = samples
    idx = 0
    while idx < len(encoded_ids):
        chunk = encoded_ids[idx : idx + cur_batch]
        try:
            if cur_seq_chunk >= samples:
                c_ans, c_res = _run_hf_chunk(
                    loaded,
                    tokenizer,
                    eos_ids,
                    chunk,
                    n_seqs=samples,
                    max_new_tokens=max_new_tokens,
                    chunk_seed=seed + idx,
                )
            else:
                c_ans = [[] for _ in chunk]
                c_res = [[] for _ in chunk]
                rem = samples
                part = 0
                while rem > 0:
                    take = min(cur_seq_chunk, rem)
                    pt, pr = _run_hf_chunk(
                        loaded,
                        tokenizer,
                        eos_ids,
                        chunk,
                        n_seqs=take,
                        max_new_tokens=max_new_tokens,
                        chunk_seed=seed + idx * samples + part,
                    )
                    for tt, at, tr, ar in zip(c_ans, pt, c_res, pr, strict=True):
                        tt.extend(at)
                        tr.extend(ar)
                    rem = rem - take
                    part = part + 1
        except RuntimeError as exc:
            if not _is_oom(exc):
                raise
            _clear_cache()
            if cur_batch > 1:
                cur_batch = max(1, cur_batch // 2)
                print(
                    f"out of memory during generation; retrying with batch size {cur_batch}",
                    flush=True,
                )
                continue
            if cur_seq_chunk > 1:
                cur_seq_chunk = max(1, cur_seq_chunk // 2)
                print(
                    (
                        f"out of memory during generation; retrying with {cur_seq_chunk} "
                        "answers per call"
                    ),
                    flush=True,
                )
                continue
            raise
        for off, (ag, rg) in enumerate(zip(c_ans, c_res, strict=True)):
            answers.append(ag)
            finish_reasons.append(rg)
            if on_prompt_done is not None:
                on_prompt_done(idx + off, ag, rg)
        idx += len(chunk)
        print(f"answered {idx} of {len(encoded_ids)} prompts ({samples} samples each)", flush=True)
    return answers, finish_reasons


def _hf_batched_generate(
    model: str,
    prompts: Sequence[Any],
    *,
    samples: int,
    max_new_tokens: int,
    seed: int,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    batch_size: int | None = None,
    quantization: str | None = None,
) -> list[list[str]]:
    return _hf_batched_generate_with_meta(
        model,
        prompts,
        samples=samples,
        max_new_tokens=max_new_tokens,
        seed=seed,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        batch_size=batch_size,
        quantization=quantization,
    )[0]


def _vllm_endpoint(vllm_url: str | None) -> tuple[str, bool]:
    base = (vllm_url or DEFAULT_VLLM_URL).strip().rstrip("/") or DEFAULT_VLLM_URL
    if base.endswith("/v1/chat/completions"):
        return base, True
    if base.endswith("/v1/completions"):
        return base, False
    return (
        f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
    ), True


def _vllm_batched_generate_with_meta(
    model: str,
    prompts: Sequence[Any],
    *,
    samples: int,
    max_new_tokens: int,
    seed: int,
    vllm_url: str | None = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    batch_size: int | None = None,
    on_prompt_done: Callable[[int, list[str], list[str | None]], None] | None = None,
) -> tuple[list[list[str]], list[list[str | None]]]:
    from actuator.eval.runtime import DEFAULT_BATCH_SIZE

    endpoint, is_chat = _vllm_endpoint(vllm_url)
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    send_thinking = enable_thinking is not None and is_chat
    effort = (
        str(reasoning_effort).strip()
        if reasoning_effort and str(reasoning_effort).strip()
        else None
    )

    def _post(body: Mapping[str, Any]) -> dict[str, Any]:
        return post_provider_json(
            endpoint,
            body,
            headers=headers,
            timeout=VLLM_TIMEOUT_SECONDS,
            allow_loopback=True,
            max_retries=0,
        )

    def _request_one(item: tuple[int, Any]) -> tuple[list[str], list[str | None]]:
        nonlocal send_thinking
        idx, prompt = item
        body: dict[str, Any] = {
            "model": model,
            "n": samples,
            "max_tokens": max_new_tokens,
            "temperature": 1.0,
            "top_p": 1.0,
            "seed": seed + idx,
        }
        if is_chat:
            body["messages"] = (
                prompt if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}]
            )
            if send_thinking:
                body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        else:
            body["prompt"] = (
                "\n".join(
                    f"{t.get('role', 'user')}: {t.get('content', '')}"
                    for t in prompt
                    if isinstance(t, Mapping)
                )
                if isinstance(prompt, list)
                else str(prompt)
            )
        if effort is not None:
            body["reasoning_effort"] = effort
        try:
            payload = _post(body)
        except ActuatorRefusal:
            raise
        except Exception as exc:
            if is_http_400_error(exc) and "chat_template_kwargs" in body:
                send_thinking = False
                body.pop("chat_template_kwargs", None)
                try:
                    payload = _post(body)
                except ActuatorRefusal:
                    raise
                except Exception as retry_exc:
                    raise DataRefusal(
                        (
                            f"vLLM request to {endpoint} failed: {type(retry_exc).__name__}: "
                            f"{retry_exc}"
                        )
                    ) from retry_exc
            else:
                raise DataRefusal(
                    f"vLLM request to {endpoint} failed: {type(exc).__name__}: {exc}"
                ) from exc

        choices = payload.get("choices")
        if not isinstance(choices, list) or len(choices) != samples:
            got = len(choices) if isinstance(choices, list) else 0
            raise DataRefusal(
                (
                    f"vLLM endpoint {endpoint} returned {got} completions for prompt {idx}, "
                    f"expected {samples}"
                )
            )
        ordered = sorted(
            enumerate(choices),
            key=lambda it: it[1].get("index", it[0]) if isinstance(it[1], Mapping) else it[0],
        )
        texts: list[str] = []
        reasons: list[str | None] = []
        for _, choice in ordered:
            if not isinstance(choice, Mapping):
                texts.append("")
                reasons.append(None)
                continue
            reasons.append(
                str(choice["finish_reason"]) if choice.get("finish_reason") is not None else None
            )
            if is_chat:
                msg = choice.get("message")
                content = msg.get("content") if isinstance(msg, Mapping) else None
                texts.append(str(content if content is not None else (choice.get("text") or "")))
            else:
                texts.append(str(choice.get("text") or ""))
        return texts, reasons

    workers = max(1, min(batch_size or DEFAULT_BATCH_SIZE, len(prompts)))
    answers: list[list[str]] = [[] for _ in prompts]
    finish_reasons: list[list[str | None]] = [[] for _ in prompts]
    if workers == 1:
        for idx, prompt in enumerate(prompts):
            texts, reasons = _request_one((idx, prompt))
            answers[idx], finish_reasons[idx] = texts, reasons
            if on_prompt_done is not None:
                on_prompt_done(idx, texts, reasons)
            print(
                f"answered {idx + 1} of {len(prompts)} prompts ({samples} samples each)", flush=True
            )
        return answers, finish_reasons

    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_request_one, (i, p)): i for i, p in enumerate(prompts)}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            texts, reasons = fut.result()
            answers[idx], finish_reasons[idx] = texts, reasons
            if on_prompt_done is not None:
                on_prompt_done(idx, texts, reasons)
            completed += 1
            if completed % workers == 0 or completed == len(prompts):
                print(
                    f"answered {completed} of {len(prompts)} prompts ({samples} samples each)",
                    flush=True,
                )
    return answers, finish_reasons


def _vllm_batched_generate(
    model: str,
    prompts: Sequence[Any],
    *,
    samples: int,
    max_new_tokens: int,
    seed: int,
    vllm_url: str | None = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    batch_size: int | None = None,
) -> list[list[str]]:
    return _vllm_batched_generate_with_meta(
        model,
        prompts,
        samples=samples,
        max_new_tokens=max_new_tokens,
        seed=seed,
        vllm_url=vllm_url,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        batch_size=batch_size,
    )[0]

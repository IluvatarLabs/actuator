"""Shared MLX evaluation worker helpers: config inspection, prompt rendering, and rollouts.

No top-level ``mlx`` or ``mlx_lm`` imports so ``actuator`` import purity stays intact.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.text.thinking import THINK_OPEN_MARKERS


def _read_config(model_path: str | Path) -> dict[str, Any]:
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.is_file():
        return {}
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _context(model_path: str | Path) -> int | None:
    cfg = _read_config(model_path)
    section = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    val = section.get("max_position_embeddings")
    return val if isinstance(val, int) and val > 0 else None


def _detect_dtype(model_path: str | Path, *, detailed: bool = False) -> str:
    cfg = _read_config(model_path)
    if not cfg:
        return "bfloat16"
    q = cfg.get("quantization")
    if detailed and not isinstance(q, dict):
        qc = cfg.get("quantization_config")
        q = qc if isinstance(qc, dict) and "bits" in qc else None
    if isinstance(q, dict):
        mode = str(q.get("mode", "affine"))
        if not detailed:
            return f"{mode}{q.get('bits', 4)}"
        if mode != "affine":
            return mode
        widths = {int(q.get("bits", 4))}
        widths.update(
            int(v["bits"])
            for v in q.values()
            if isinstance(v, dict) and isinstance(v.get("bits"), int)
        )
        return "affine" + "/".join(str(b) for b in sorted(widths))
    return str(cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16")


def _vocab_size(model_path: str | Path, tokenizer: Any) -> int:
    cfg = _read_config(model_path)
    sec = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    vs = sec.get("vocab_size") or cfg.get("vocab_size")
    if isinstance(vs, int) and vs > 0:
        return vs
    tvs = getattr(tokenizer, "vocab_size", None)
    if isinstance(tvs, int) and tvs > 0:
        return tvs
    if hasattr(tokenizer, "__len__"):
        length = len(tokenizer)
        if isinstance(length, int) and length > 0:
            return length
    return 131072


def _eos_ids(tokenizer: Any) -> list[int]:
    eos = list(getattr(tokenizer, "eos_token_ids", None) or ())
    if not eos:
        single = getattr(tokenizer, "eos_token_id", None)
        if isinstance(single, int):
            eos = [single]
    return eos


def _common_prefix(a: list[int], b: list[int]) -> int:
    idx = 0
    lim = min(len(a), len(b))
    while idx < lim and a[idx] == b[idx]:
        idx += 1
    return idx


def _render_text(
    tokenizer: Any,
    item: Any,
    *,
    add_generation_prompt: bool = False,
    tools: Any = None,
    template_kwargs: dict[str, Any] | None = None,
) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, list):
        if not item:
            return ""
        kwargs = dict(template_kwargs or {})
        if tools:
            kwargs["tools"] = tools
        return str(
            tokenizer.apply_chat_template(
                item, tokenize=False, add_generation_prompt=add_generation_prompt, **kwargs
            )
        )
    return str(item)


def _render_rollout_prompt(
    tokenizer: Any, prompt: Any, template_kwargs: dict[str, Any] | None = None
) -> tuple[str, bool]:
    if isinstance(prompt, str):
        return prompt, False
    if isinstance(prompt, list):
        if not prompt:
            return "", False
        if getattr(tokenizer, "chat_template", None) is not None and hasattr(
            tokenizer, "apply_chat_template"
        ):
            kwargs = dict(template_kwargs or {})
            try:
                return str(
                    tokenizer.apply_chat_template(
                        prompt, tokenize=False, add_generation_prompt=True, **kwargs
                    )
                ), True
            except TypeError:
                return str(
                    tokenizer.apply_chat_template(
                        prompt, tokenize=False, add_generation_prompt=True
                    )
                ), True
        return "\n".join(
            str(m.get("content", ""))
            for m in prompt
            if isinstance(m, dict) and str(m.get("content", "")).strip()
        ), False
    return str(prompt or ""), False


def _resolve_template_kwargs(
    tokenizer: Any, prompts: list[Any], texts: list[str], template_kwargs: dict[str, Any] | None
) -> dict[str, Any] | None:
    if template_kwargs is not None:
        return dict(template_kwargs)
    if not any(isinstance(p, list) for p in prompts):
        return None
    tpl = getattr(tokenizer, "chat_template", None)
    tpl = tpl.get("default") if isinstance(tpl, dict) else tpl
    if not tpl:
        return None
    from actuator.adapters.trl.appliance import reads_thinking

    if not reads_thinking(str(tpl)):
        return None
    has_tags = any(any(m in str(t) for m in THINK_OPEN_MARKERS) for t in texts) or any(
        isinstance(p, list)
        and any(
            any(m in str(msg.get("content", "")) for m in THINK_OPEN_MARKERS)
            for msg in p
            if isinstance(msg, dict)
        )
        for p in prompts
    )
    return {"enable_thinking": False} if not has_tags else None


def _preflight_disk(work_dir: Path, total_tokens: int, vocab_size: int) -> None:
    if total_tokens <= 0 or vocab_size <= 0:
        return
    need = int(total_tokens) * int(vocab_size) * 2
    required = need + max(need // 4, min(need, 64 << 20))
    free = shutil.disk_usage(work_dir).free
    if required > free:
        raise ActuatorRefusal(
            f"The MLX quantized comparison needs about {required / (1 << 30):.2f} GiB in {work_dir} "
            f"for float16 reference logits ({total_tokens:,} tokens, vocab {vocab_size:,}), but only "
            f"{free / (1 << 30):.2f} GiB is free. Free disk space or lower --context and try again.",
            code="disk_full",
            facts={
                "dir": str(work_dir),
                "need_gib": round(required / (1 << 30), 2),
                "free_gib": round(free / (1 << 30), 2),
                "tokens": int(total_tokens),
                "vocab_size": int(vocab_size),
            },
        )


def _generate_one(
    model: Any,
    tokenizer: Any,
    prompt: Any,
    max_tokens: int,
    *,
    kv_bits: int | None = None,
    context: int | None = None,
    template_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    text, templated = _render_rollout_prompt(tokenizer, prompt, template_kwargs=template_kwargs)
    if not text:
        return {
            "text": "",
            "stopped": True,
            "prompt_tps": None,
            "gen_tps": None,
            "end_to_end_tok_s": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
    bos = getattr(tokenizer, "bos_token", None)
    ids = tokenizer.encode(
        text, add_special_tokens=(not templated) and (bos is None or not text.startswith(bos))
    )
    room = min(int(max_tokens), context - len(ids)) if context else int(max_tokens)
    if room <= 0:
        raise ActuatorRefusal(
            (
                f"MLX evaluation prompt length ({len(ids):,} tokens) meets or exceeds model "
                f"context ({context:,}); no room to generate."
            ),
            code="runtime_failed",
            facts={"runtime": "mlx", "prompt_tokens": len(ids), "context": context},
        )
    skw = {"kv_bits": int(kv_bits), "quantized_kv_start": 0} if kv_bits is not None else {}
    seq = []
    reason = None
    last_resp = None
    t0 = time.perf_counter()
    for resp in mlx_lm.stream_generate(
        model, tokenizer, prompt=ids, max_tokens=room, sampler=make_sampler(temp=0.0), **skw
    ):
        last_resp = resp
        reason = resp.finish_reason
        if resp.finish_reason != "stop":
            seq.append(int(resp.token))
    elapsed = max(1e-6, time.perf_counter() - t0)
    raw_p = getattr(last_resp, "prompt_tps", 0.0) if last_resp is not None else 0.0
    raw_g = getattr(last_resp, "generation_tps", 0.0) if last_resp is not None else 0.0
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    total = len(ids) + len(seq)
    return {
        "text": tokenizer.decode(seq),
        "stopped": reason == "stop",
        "prompt_tps": float(raw_p) if raw_p and raw_p > 0 else None,
        "gen_tps": float(raw_g) if raw_g and raw_g > 0 else None,
        "end_to_end_tok_s": float(total / elapsed) if total > 0 else None,
        "prompt_tokens": len(ids),
        "completion_tokens": len(seq),
    }


def _batch_rollout(
    model: Any, tokenizer: Any, active: list[tuple[int, str, list[int], int]], *, speed: bool
) -> tuple[dict[int, list[int]], dict[int, bool], float | None, float | None] | None:
    from mlx_lm.sample_utils import make_sampler

    try:
        from mlx_lm.generate import BatchGenerator
    except ImportError:
        return None
    cap = min(8, len(active))
    gen = BatchGenerator(
        model,
        stop_tokens=[[t] for t in _eos_ids(tokenizer)],
        sampler=make_sampler(temp=0.0),
        completion_batch_size=cap,
        prefill_batch_size=cap,
    )
    p_tps = g_tps = None
    try:
        uids = gen.insert([it[2] for it in active], [it[3] for it in active])
        toks: dict[Any, list[int]] = {u: [] for u in uids}
        reasons: dict[Any, Any] = {u: None for u in uids}
        with gen.stats() as st:
            while responses := gen.next_generated():
                for resp in responses:
                    if resp.finish_reason is not None:
                        reasons[resp.uid] = resp.finish_reason
                    if resp.finish_reason != "stop":
                        toks[resp.uid].append(int(resp.token))
        if speed:
            if st.prompt_time > 0 and st.prompt_tokens > 0:
                p_tps = float(st.prompt_tokens / st.prompt_time)
            if st.generation_tps > 0:
                g_tps = float(st.generation_tps)
    finally:
        gen.close()
    return (
        {idx: toks[u] for (idx, *_), u in zip(active, uids)},
        {idx: reasons[u] == "stop" for (idx, *_), u in zip(active, uids)},
        p_tps,
        g_tps,
    )


def _rollout_mlx(
    model: Any,
    tokenizer: Any,
    prompts: list[Any],
    rollout_tokens: int,
    *,
    kv_bits: int | None = None,
    use_batch: bool = True,
    context: int | None = None,
    speed: bool = False,
    template_kwargs: dict[str, Any] | None = None,
) -> tuple[list[list[int]], list[str], list[bool], float | None, float | None]:
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    n = len(prompts)
    seqs: list[list[int]] = [[] for _ in range(n)]
    texts = [""] * n
    stopped = [True] * n
    active = []
    bos = getattr(tokenizer, "bos_token", None)
    for idx, prompt in enumerate(prompts):
        text, templated = _render_rollout_prompt(tokenizer, prompt, template_kwargs=template_kwargs)
        if not text:
            continue
        ids = tokenizer.encode(
            text, add_special_tokens=(not templated) and (bos is None or not text.startswith(bos))
        )
        room = min(rollout_tokens, context - len(ids)) if context else rollout_tokens
        if room <= 0:
            raise ActuatorRefusal(
                (
                    f"MLX rollout prompt {idx} length ({len(ids):,} tokens) meets or exceeds "
                    f"model context ({context:,}); no room to generate."
                ),
                code="runtime_failed",
                facts={
                    "runtime": "mlx",
                    "prompt_index": idx,
                    "prompt_tokens": len(ids),
                    "context": context,
                },
            )
        active.append((idx, text, ids, room))
    if use_batch and kv_bits is None and len(active) > 1:
        batched = _batch_rollout(model, tokenizer, active, speed=speed)
        if batched is not None:
            b_toks, b_stop, p_tps, g_tps = batched
            for idx, seq in b_toks.items():
                seqs[idx] = seq
                texts[idx] = tokenizer.decode(seq)
                stopped[idx] = b_stop[idx]
            return seqs, texts, stopped, p_tps, g_tps
    p_samps = []
    g_samps = []
    skw = {"kv_bits": int(kv_bits), "quantized_kv_start": 0} if kv_bits is not None else {}
    sampler = make_sampler(temp=0.0)
    for idx, _pt, ids, room in active:
        seq = []
        reason = None
        last_resp = None
        for resp in mlx_lm.stream_generate(
            model, tokenizer, prompt=ids, max_tokens=room, sampler=sampler, **skw
        ):
            last_resp = resp
            reason = resp.finish_reason
            if resp.finish_reason != "stop":
                seq.append(int(resp.token))
        seqs[idx], texts[idx], stopped[idx] = seq, tokenizer.decode(seq), reason == "stop"
        if speed and last_resp is not None:
            if getattr(last_resp, "prompt_tps", 0.0) > 0:
                p_samps.append(float(last_resp.prompt_tps))
            if getattr(last_resp, "generation_tps", 0.0) > 0:
                g_samps.append(float(last_resp.generation_tps))
    return (
        seqs,
        texts,
        stopped,
        (sum(p_samps) / len(p_samps) if p_samps else None),
        (sum(g_samps) / len(g_samps) if g_samps else None),
    )


def _run_agent_pass_loaded(
    model: Any,
    tokenizer: Any,
    agent_spec: dict[str, Any],
    *,
    kv_bits: int | None,
    context: int | None,
    template_kwargs: dict[str, Any] | None,
) -> dict[str, Any]:
    from actuator.eval.quantized._metrics import _run_agent_pass_via_chat_fn
    from actuator.probes.envs import load_environment

    max_tasks = agent_spec.get("max_tasks_per_env")
    loaded_envs = []
    for name in agent_spec.get("env_names") or ():
        env = load_environment(name)
        tasks = list(env.tasks())
        loaded_envs.append((name, env, tasks[: int(max_tasks)] if max_tasks is not None else tasks))
    tkw = template_kwargs if template_kwargs is not None else {"enable_thinking": False}

    def _chat(messages: Any, max_tokens: int) -> str:
        return _generate_one(
            model,
            tokenizer,
            list(messages),
            int(max_tokens),
            kv_bits=kv_bits,
            context=context,
            template_kwargs=tkw,
        )["text"]

    probe_outcomes, env_results = _run_agent_pass_via_chat_fn(
        _chat, probes=list(agent_spec.get("probes") or ()), loaded_envs=loaded_envs
    )
    return {
        "probe_outcomes": probe_outcomes,
        "env_results": {
            name: {"passed": passed, "scores": scores}
            for name, (passed, scores) in env_results.items()
        },
    }

"""Isolated MLX evaluation child worker invoked via ``python -m actuator.adapters.mlx._eval_worker``.

Supports three modes in a single importable module (eliminating all embedded ``-c`` scripts):
- ``heldout <spec.json> <out.json>``: native held-out NLL, preference margin, and greedy replies.
- ``quant <spec.json> <out.json> <work_dir>``: single-load reference or quantized pass covering
  float32 KLD/NLL, greedy rollouts, optional long-context passkey prompts, and optional agent pass.
- ``serve <spec.json> <out.json>``: standalone greedy prompts or agent pass under 1 GiB cache cap.

No top-level ``mlx`` or ``mlx_lm`` imports so ``actuator`` import purity stays intact.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from actuator.adapters.mlx._eval_worker_common import (
    _batch_rollout as _batch_rollout,
    _common_prefix,
    _context,
    _detect_dtype,
    _eos_ids as _eos_ids,
    _generate_one,
    _preflight_disk,
    _read_config as _read_config,
    _render_rollout_prompt as _render_rollout_prompt,
    _render_text,
    _resolve_template_kwargs,
    _rollout_mlx,
    _run_agent_pass_loaded,
    _vocab_size,
)
from actuator.errors import ActuatorRefusal, plain_error, refusal_record
from actuator.eval.quantized._metrics import _NEEDLE_MAX_TOKENS


# ---------------------------------------------------------------------------
# Held-out evaluation mode
# ---------------------------------------------------------------------------


def _encode_pair_untruncated(
    tokenizer: Any, prompt: Any, answer: Any, row: dict[str, Any]
) -> tuple[list[int], int]:
    from actuator.data.rows import clean_chat_template_kwargs

    tools = row.get("tools")
    tkw = clean_chat_template_kwargs(row.get("chat_template_kwargs")) or None
    eos = getattr(tokenizer, "eos_token", "") or ""
    own = None
    templated = not (isinstance(prompt, str) and isinstance(answer, str))
    if isinstance(prompt, list) and isinstance(answer, list):
        p_txt = _render_text(
            tokenizer, prompt, add_generation_prompt=True, tools=tools, template_kwargs=tkw
        )
        f_txt = _render_text(
            tokenizer,
            list(prompt) + list(answer),
            add_generation_prompt=False,
            tools=tools,
            template_kwargs=tkw,
        )
        role = answer[0].get("role", "assistant") if answer else "assistant"
        own = [
            tokenizer.encode(
                _render_text(
                    tokenizer,
                    list(prompt) + [{"role": role, "content": pr}],
                    tools=tools,
                    template_kwargs=tkw,
                ),
                add_special_tokens=False,
            )
            for pr in ("A", "B")
        ]
    elif not templated:
        p_txt = prompt
        f_txt = prompt + answer + ("" if not eos or answer.endswith(eos) else eos)
    else:
        p_txt = _render_text(
            tokenizer, prompt, add_generation_prompt=True, tools=tools, template_kwargs=tkw
        )
        f_txt = p_txt + _render_text(
            tokenizer, answer, add_generation_prompt=False, tools=tools, template_kwargs=tkw
        )
    p_ids = tokenizer.encode(p_txt, add_special_tokens=not templated) if p_txt else []
    f_ids = tokenizer.encode(f_txt, add_special_tokens=not templated) if f_txt else []
    if len(f_ids) < 2:
        return [], 0
    plen = _common_prefix(p_ids, f_ids)
    if own is not None:
        plen = max(plen, min(_common_prefix(f_ids, pr) for pr in own))
    return f_ids, plen


def _score_ids_mlx(model: Any, full_ids: list[int], prompt_len: int) -> tuple[float, int]:
    import mlx.core as mx

    if len(full_ids) < 2 or prompt_len >= len(full_ids):
        return 0.0, 0
    logits = model(mx.array([full_ids[:-1]], dtype=mx.int32))[0].astype(mx.float32)
    targets = mx.array(full_ids[1:], dtype=mx.int32)
    start = max(prompt_len - 1, 0)
    ans_l = logits[start:]
    ans_t = targets[start:]
    if ans_t.shape[0] == 0:
        return 0.0, 0
    logp = mx.sum(
        mx.take_along_axis(ans_l, ans_t[:, None], axis=-1).squeeze(-1)
        - mx.logsumexp(ans_l, axis=-1)
    )
    mx.eval(logp)
    return float(logp.item()), int(ans_t.shape[0])


def _score_pair_mlx(
    model: Any, tokenizer: Any, prompt: Any, answer: Any, row: dict[str, Any], max_length: int
) -> tuple[float, int]:
    f_ids, plen = _encode_pair_untruncated(tokenizer, prompt, answer, row)
    if len(f_ids) < 2:
        return 0.0, 0
    if max_length and len(f_ids) > max_length:
        cut = len(f_ids) - max_length
        f_ids = f_ids[cut:]
        plen = max(0, plen - cut)
    return _score_ids_mlx(model, f_ids, plen)


def _score_preference_mlx(
    model: Any,
    tokenizer: Any,
    prompt: Any,
    chosen: Any,
    rejected: Any,
    row: dict[str, Any],
    max_length: int,
) -> tuple[tuple[float, int], tuple[float, int]]:
    from actuator.adapters.mlx.eval import truncate_eval_preference_pair

    c_full, c_plen = _encode_pair_untruncated(tokenizer, prompt, chosen, row)
    r_full, r_plen = _encode_pair_untruncated(tokenizer, prompt, rejected, row)
    trunc = truncate_eval_preference_pair(c_full, c_plen, r_full, r_plen, max_length)
    if trunc is None or trunc[2] <= 0:
        return (0.0, 0), (0.0, 0)
    return _score_ids_mlx(model, trunc[0], trunc[2]), _score_ids_mlx(model, trunc[1], trunc[2])


def _heldout_generate(
    model: Any, tokenizer: Any, rows: list[dict[str, Any]], max_tokens: int, context: int | None
) -> tuple[list[str], list[bool]]:
    from actuator.data.rows import clean_chat_template_kwargs

    prompts: list[str] = []
    for row in rows:
        tools = row.get("tools")
        tkw = clean_chat_template_kwargs(row.get("chat_template_kwargs")) or None
        if "messages" in row and isinstance(row["messages"], list):
            msgs = list(row["messages"])
            while msgs and msgs[-1].get("role") == "assistant":
                msgs.pop()
            prompts.append(
                _render_text(
                    tokenizer, msgs, add_generation_prompt=True, tools=tools, template_kwargs=tkw
                )
                if msgs
                else ""
            )
        elif "prompt" in row:
            prompts.append(
                _render_text(
                    tokenizer,
                    row["prompt"],
                    add_generation_prompt=True,
                    tools=tools,
                    template_kwargs=tkw,
                )
            )
        else:
            prompts.append("")
    _, texts, stopped, _, _ = _rollout_mlx(
        model,
        tokenizer,
        prompts,
        max_tokens,
        kv_bits=None,
        use_batch=True,
        context=context,
        speed=False,
    )
    return texts, stopped


def _load_adapter_tokenizer(
    model_path: str, adapter_path: str | None, tmp_dir: str, base_tok: Any, model_cfg: Any
) -> Any:
    if not adapter_path:
        return base_tok
    adp = Path(adapter_path)
    if not adp.is_dir():
        return base_tok
    from actuator.adapters.mlx._peft import TOKENIZER_FILES, overlay_adapter_tokenizer
    from mlx_lm.utils import load_tokenizer

    if not any((adp / name).is_file() for name in TOKENIZER_FILES):
        return base_tok
    tok_dir = Path(tmp_dir) / "adapter-tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    src_model = Path(model_path)
    for name in ("config.json", *TOKENIZER_FILES):
        src = src_model / name
        if src.is_file():
            shutil.copyfile(src, tok_dir / name)
    overlay_adapter_tokenizer(adp, tok_dir)
    return load_tokenizer(
        tok_dir,
        eos_token_ids=model_cfg.get("eos_token_id") if isinstance(model_cfg, dict) else None,
    )


def _run_heldout(spec_path: Path, out_path: Path) -> None:
    import mlx.core as mx
    import mlx_lm
    from actuator.adapters.mlx._peft import is_peft_adapter_dir, peft_to_mlx_adapter
    from actuator.adapters.mlx.eval import (
        _refuse_if_plan_has_images,
        answer_bound,
        score_plan_with_backend,
    )

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    model_path = spec["model"]
    adapter_path = spec.get("adapter_path")
    plan = spec["plan"]
    _refuse_if_plan_has_images(plan)
    dtype_name = _detect_dtype(model_path, detailed=False)

    def _run_one(model: Any, tok: Any) -> dict[str, Any]:
        max_len = int(plan.get("max_length") or 2048)
        heldout = score_plan_with_backend(
            plan,
            score_pair=lambda p, a, r: _score_pair_mlx(model, tok, p, a, r, max_len),
            score_preference=lambda p, c, r, row: _score_preference_mlx(
                model, tok, p, c, r, row, max_len
            ),
            generate_text=lambda rs, bound: _heldout_generate(
                model, tok, list(rs), bound, _context(model_path)
            ),
            tokenize_ids=lambda text: list(tok.encode(text, add_special_tokens=False)),
            default_bound=answer_bound(model_path),
        )
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        return {
            "heldout": heldout,
            "numerics": {"device": "mps", "engine": "mlx", "dtype": dtype_name},
        }

    with tempfile.TemporaryDirectory(prefix="actuator-mlx-peft-") as tmp_dir:
        mlx_adp = (
            str(peft_to_mlx_adapter(Path(adapter_path), Path(tmp_dir) / "mlx-adapter"))
            if (adapter_path and is_peft_adapter_dir(Path(adapter_path)))
            else adapter_path
        )
        if spec.get("pair_mode") and mlx_adp:
            from mlx_lm.tuner.utils import load_adapters

            model, base_tok, cfg = mlx_lm.load(model_path, return_config=True)
            baseline = _run_one(model, base_tok)
            load_adapters(model, mlx_adp)
            model.eval()
            result: dict[str, Any] = {
                "baseline": baseline,
                "trained": _run_one(
                    model, _load_adapter_tokenizer(model_path, adapter_path, tmp_dir, base_tok, cfg)
                ),
            }
        else:
            model, base_tok, cfg = mlx_lm.load(
                model_path, return_config=True, **({"adapter_path": mlx_adp} if mlx_adp else {})
            )
            result = _run_one(
                model, _load_adapter_tokenizer(model_path, adapter_path, tmp_dir, base_tok, cfg)
            )
    out_path.write_text(json.dumps(result), encoding="utf-8")


# ---------------------------------------------------------------------------
# Unified <=2-load quantized comparison mode (reference + quantized stages)
# ---------------------------------------------------------------------------


def _run_quant_reference(spec: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm

    model_path = spec["model"]
    run_kld = bool(spec.get("run_kld", True))
    texts = list(spec.get("texts") or ())
    prompts = list(spec.get("prompts") or ())
    model, tokenizer = mlx_lm.load(model_path)
    ctx = _context(model_path)
    resolved_tkw = _resolve_template_kwargs(tokenizer, prompts, texts, spec.get("template_kwargs"))

    row_records = []
    ref_nll_sum = 0.0
    total_tokens = 0
    ref_seqs: list[list[int]] = []
    ref_texts: list[str] = []
    ref_eos: list[bool] = []
    if run_kld:
        eff_max = (
            min(int(spec["max_tokens_per_row"]), ctx) if ctx else int(spec["max_tokens_per_row"])
        )
        tok_rows = [
            (i, ids[:eff_max] if eff_max else ids)
            for i, t in enumerate(texts)
            if len(ids := list(tokenizer.encode(str(t)))) >= 2
        ]
        _preflight_disk(
            work_dir, sum(len(ids) - 1 for _, ids in tok_rows), _vocab_size(model_path, tokenizer)
        )
        for idx, ids in tok_rows:
            logits = model(mx.array([ids[:-1]], dtype=mx.int32))[0].astype(mx.float32)
            targets = mx.array(ids[1:], dtype=mx.int32)
            fin = mx.all(mx.isfinite(logits))
            mx.eval(fin)
            if not bool(fin.item()):
                raise ActuatorRefusal(
                    (
                        "MLX quantized comparison stopped: 16-bit reference produced "
                        f"non-finite logits on row {idx}."
                    ),
                    code="runtime_failed",
                    facts={"runtime": "mlx", "stage": "reference", "row": idx},
                )
            logp = nn.log_softmax(logits, axis=-1)
            row_nll = float(
                (-mx.sum(mx.take_along_axis(logp, targets[:, None], axis=-1).squeeze(-1))).item()
            )
            if not math.isfinite(row_nll):
                raise ActuatorRefusal(
                    f"MLX quantized comparison stopped: non-finite NLL on row {idx}.",
                    code="runtime_failed",
                    facts={"runtime": "mlx", "stage": "reference", "row": idx},
                )
            shifted = (logits - mx.max(logits, axis=-1, keepdims=True)).astype(mx.float16)
            mx.eval(shifted)
            npy = work_dir / f"ref_row_{idx:04d}.npy"
            mx.save(str(npy), shifted)
            ref_nll_sum += row_nll
            total_tokens += len(ids) - 1
            row_records.append({"file": npy.name, "ids": ids})
            del logits, targets, fin, logp, shifted
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        ref_seqs, ref_texts, ref_eos, _, _ = _rollout_mlx(
            model,
            tokenizer,
            prompts,
            int(spec["rollout_tokens"]),
            kv_bits=None,
            use_batch=(spec.get("kv_bits") is None),
            context=ctx,
            speed=False,
            template_kwargs=resolved_tkw,
        )

    lc_items = (
        [
            _generate_one(
                model,
                tokenizer,
                p,
                _NEEDLE_MAX_TOKENS,
                kv_bits=None,
                context=ctx,
                template_kwargs={"enable_thinking": False},
            )
            for p in spec["long_context_prompts"]
        ]
        if spec.get("long_context_prompts")
        else None
    )
    agent_out = (
        _run_agent_pass_loaded(
            model,
            tokenizer,
            spec["agent_spec"],
            kv_bits=None,
            context=ctx,
            template_kwargs={"enable_thinking": False},
        )
        if spec.get("agent_spec")
        else None
    )
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return {
        "dtype": _detect_dtype(model_path, detailed=True),
        "rows": row_records,
        "ref_nll_sum": ref_nll_sum,
        "total_tokens": total_tokens,
        "template_kwargs": resolved_tkw,
        "rollout_tokens": ref_seqs,
        "rollout_texts": ref_texts,
        "rollout_eos": ref_eos,
        "long_context_items": lc_items,
        "agent_result": agent_out,
    }


def _score_quant_kld_rows(
    model: Any, ref_rows: list[dict[str, Any]], work_dir: Path
) -> tuple[float, float, int, int, int, float]:
    import mlx.core as mx
    import mlx.nn as nn

    kld_s = q_nll_s = prefill_s = 0.0
    top1 = total_tok = prefill_t = 0
    for row_idx, rec in enumerate(ref_rows):
        ids = rec["ids"]
        npy = work_dir / rec["file"]
        t0 = time.perf_counter()
        q_logits = model(mx.array([ids[:-1]], dtype=mx.int32))[0].astype(mx.float32)
        mx.eval(q_logits)
        prefill_s += max(0.0, time.perf_counter() - t0)
        prefill_t += len(ids) - 1
        ref_shifted = mx.load(str(npy)).astype(mx.float32)
        q_fin = mx.all(mx.isfinite(q_logits))
        r_fin = mx.all(mx.isfinite(ref_shifted))
        mx.eval(q_fin, r_fin)
        if not (bool(q_fin.item()) and bool(r_fin.item())):
            raise ActuatorRefusal(
                f"MLX quantized comparison stopped: non-finite logits on row {row_idx}.",
                code="runtime_failed",
                facts={"runtime": "mlx", "stage": "quantized", "row": row_idx},
            )
        ref_lp = nn.log_softmax(ref_shifted, axis=-1)
        q_lp = nn.log_softmax(q_logits, axis=-1)
        targets = mx.array(ids[1:], dtype=mx.int32)
        kld_v = mx.sum(mx.sum(mx.exp(ref_lp) * (ref_lp - q_lp), axis=-1))
        qnll_v = -mx.sum(mx.take_along_axis(q_lp, targets[:, None], axis=-1).squeeze(-1))
        top_v = mx.sum(mx.argmax(ref_lp, axis=-1) == mx.argmax(q_lp, axis=-1))
        mx.eval(kld_v, qnll_v, top_v)
        rk = float(kld_v.item())
        rqn = float(qnll_v.item())
        if not (math.isfinite(rk) and math.isfinite(rqn)):
            raise ActuatorRefusal(
                f"MLX quantized comparison stopped: non-finite KLD/NLL on row {row_idx}.",
                code="runtime_failed",
                facts={"runtime": "mlx", "stage": "quantized", "row": row_idx},
            )
        kld_s = kld_s + rk
        q_nll_s = q_nll_s + rqn
        top1 = top1 + int(top_v.item())
        total_tok = total_tok + len(ids) - 1
        npy.unlink(missing_ok=True)
        del q_logits, ref_shifted, q_fin, r_fin, ref_lp, q_lp, targets, kld_v, qnll_v, top_v
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    return kld_s, q_nll_s, top1, total_tok, prefill_t, prefill_s


def _run_quant_quantized(spec: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    import mlx.core as mx
    import mlx_lm

    model_path = spec["model"]
    run_kld = bool(spec.get("run_kld", True))
    kv_bits = spec.get("kv_bits")
    speed = bool(spec.get("speed", True))
    ref_meta = json.loads((work_dir / "ref_meta.json").read_text(encoding="utf-8"))
    resolved_tkw = ref_meta.get("template_kwargs", spec.get("template_kwargs"))
    model, tokenizer = mlx_lm.load(model_path)
    ctx = _context(model_path)

    out: dict[str, Any] = {
        "dtype": _detect_dtype(model_path, detailed=True),
        "reference_logit_cache_dtype": "float16",
        "template_kwargs": resolved_tkw,
        "rows_scored": len(ref_meta.get("rows") or ()),
    }
    if run_kld:
        kld_s, q_nll_s, top1, total_tok, pf_t, pf_s = _score_quant_kld_rows(
            model, ref_meta["rows"], work_dir
        )
        q_seqs, q_texts, q_eos, p_tps, g_tps = _rollout_mlx(
            model,
            tokenizer,
            list(spec.get("prompts") or ()),
            int(spec["rollout_tokens"]),
            kv_bits=kv_bits,
            use_batch=(kv_bits is None),
            context=ctx,
            speed=speed,
            template_kwargs=resolved_tkw,
        )
        if speed and p_tps is None and pf_s > 0 and pf_t > 0:
            p_tps = float(pf_t / pf_s)
        if total_tok <= 0:
            raise ActuatorRefusal(
                "The MLX quantized comparison scored zero tokens.",
                code="runtime_failed",
                facts={"runtime": "mlx", "stage": "quantized"},
            )
        km = max(0.0, kld_s / total_tok)
        mr = float(ref_meta["ref_nll_sum"]) / total_tok
        mq = q_nll_s / total_tok
        ta = top1 / total_tok
        pr = math.exp(min(mr, 80.0))
        pq = math.exp(min(mq, 80.0))
        dp = pq - pr
        if not all(math.isfinite(v) for v in (km, mr, mq, ta, pr, pq, dp)):
            raise ActuatorRefusal(
                "The MLX quantized comparison produced non-finite metrics.",
                code="runtime_failed",
                facts={"runtime": "mlx", "stage": "quantized"},
            )
        out.update(
            {
                "kld_mean": km,
                "delta_ppl": dp,
                "ppl_ref": pr,
                "ppl_quant": pq,
                "top_token_agreement": ta,
                "tokens_scored": total_tok,
                "rollout_tokens": q_seqs,
                "rollout_texts": q_texts,
                "rollout_eos": q_eos,
                "prompt_tokens_per_second": p_tps if speed else None,
                "generated_tokens_per_second": g_tps if speed else None,
            }
        )
    if spec.get("long_context_prompts"):
        out["long_context_items"] = [
            _generate_one(
                model,
                tokenizer,
                p,
                _NEEDLE_MAX_TOKENS,
                kv_bits=kv_bits,
                context=ctx,
                template_kwargs={"enable_thinking": False},
            )
            for p in spec["long_context_prompts"]
        ]
    if spec.get("agent_spec"):
        out["agent_result"] = _run_agent_pass_loaded(
            model,
            tokenizer,
            spec["agent_spec"],
            kv_bits=kv_bits,
            context=ctx,
            template_kwargs={"enable_thinking": False},
        )
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return out


def _run_serve(spec_path: Path, out_path: Path) -> None:
    import mlx.core as mx
    import mlx_lm

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(1 << 30)
    model_path = spec["model"]
    kv_bits = spec.get("kv_bits")
    tkw = spec.get("template_kwargs")
    model, tokenizer = mlx_lm.load(model_path)
    ctx = _context(model_path)
    mode = spec["mode"]
    if mode == "prompts":
        result = {
            "items": [
                _generate_one(
                    model,
                    tokenizer,
                    p,
                    int(spec["max_tokens"]),
                    kv_bits=kv_bits,
                    context=ctx,
                    template_kwargs=tkw,
                )
                for p in spec["prompts"]
            ]
        }
    elif mode == "agent_pass":
        result = _run_agent_pass_loaded(
            model, tokenizer, spec, kv_bits=kv_bits, context=ctx, template_kwargs=tkw
        )
    else:
        raise ValueError(f"unknown MLX serve child mode {mode!r}")
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    out_path.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    import mlx.core as mx

    args = list(sys.argv[1:] if argv is None else argv)
    mode = args[0]
    if mode == "heldout":
        _run_heldout(Path(args[1]), Path(args[2]))
    elif mode == "quant":
        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(1 << 30)
        spec = json.loads(Path(args[1]).read_text(encoding="utf-8"))
        out_path = Path(args[2])
        work_dir = Path(args[3])
        res = (
            _run_quant_reference(spec, work_dir)
            if spec["stage"] == "reference"
            else _run_quant_quantized(spec, work_dir)
        )
        out_path.write_text(json.dumps(res, allow_nan=False), encoding="utf-8")
    elif mode == "serve":
        _run_serve(Path(args[1]), Path(args[2]))
    else:
        raise ValueError(f"Unknown MLX eval worker mode: {mode!r}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if isinstance(exc, ActuatorRefusal):
            print(
                json.dumps({"refused": str(exc), "refusal": refusal_record(exc)}), file=sys.stderr
            )
            sys.exit(2)
        sentence = plain_error(exc)
        if sentence is None:
            raise
        print(json.dumps({"refused": sentence, "refusal": refusal_record(exc)}), file=sys.stderr)
        sys.exit(2)

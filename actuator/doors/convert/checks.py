"""Conversion checks comparing original and converted models: chat behaviour and long-context NIAH."""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from actuator.adapters.inference.transformers import GenSpec, generate
from actuator.adapters.trl.measure import _release
from actuator.doors.convert import ConvertConfig, passkey_lengths
from actuator.errors import ActuatorRefusal
from actuator.eval.spec import DEFAULT_BATCH_SIZE, EvalProgress
from actuator.io.atomic import atomic_write_json
from actuator.modeling.probes import reads_thinking, render_chat
from actuator.text.thinking import strip_thinking

_CHAT_MAX = {"off": 256, "on": 64}
_SPEED_KEYS = ("decode_tok_s", "prefill_tok_s", "cache_mib", "peak_vram_mib")


def _with_model(ref: str, dev: Any, dtype: Any, use: Callable[[Any], Any]) -> Any:
    from transformers import AutoModelForCausalLM

    _release(str(dev))
    model = AutoModelForCausalLM.from_pretrained(ref, dtype=dtype).to(dev).eval()
    try:
        return use(model)
    finally:
        del model
        _release(str(dev))


def _setup(converted: str | Path, cfg: ConvertConfig) -> tuple[Any, Any, Any, dict[str, Any]]:
    from transformers import AutoTokenizer

    from actuator.doors.convert import kernels
    from actuator.doors.convert._plan import _compute_dtype, _resolve_device

    dev = _resolve_device(cfg.device)
    dtype = _compute_dtype(cfg.dtype, dev)
    return dev, dtype, AutoTokenizer.from_pretrained(str(converted)), kernels.bind(dev, dtype=dtype)


def _chat_pass(
    model: Any,
    tok: Any,
    by_mode: dict[str, list[list[int]]],
    dev: Any,
    taught: dict[str, list[Any]] | None,
    *,
    label: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, list[dict[str, Any]]]:
    """Answer held-out chat prompts in length-bucketed batches with progress and teacher-reply KL."""
    import torch
    import torch.nn.functional as F

    keeps = "logits_to_keep" in inspect.signature(model.forward).parameters
    opts = {"do_sample": False, "use_cache": True}
    results: dict[str, list[dict[str, Any]]] = {}
    for mode, encoded in by_mode.items():
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        rows: list[dict[str, Any]] = [{} for _ in encoded]
        progress = EvalProgress(f"Chat check ({label}, thinking {mode})", len(order))
        spec = GenSpec(_CHAT_MAX[mode], batch=batch_size, device=str(dev), options=opts)
        for start in range(0, len(order), batch_size):
            chunk = order[start : start + batch_size]
            replies = generate(model, tok, [encoded[i] for i in chunk], spec)
            with torch.inference_mode():
                for idx, reply in zip(chunk, replies, strict=True):
                    row: dict[str, Any] = {
                        "first": reply.ids[0] if reply.ids else None,
                        "stopped": reply.eos,
                        "text": reply.text,
                    }
                    seq = reply.ids if taught is None else taught[mode][idx][0]
                    lp = None
                    if seq:
                        whole = torch.tensor([encoded[idx] + seq[:-1]], device=dev)
                        extra = {"logits_to_keep": len(seq)} if keeps else {}
                        logits = model(input_ids=whole, use_cache=False, **extra).logits[
                            0, -len(seq) :
                        ]
                        lp = F.log_softmax(logits.float(), -1)
                    if taught is None:
                        row["logp"] = (
                            lp.to(torch.float16).cpu() if lp is not None else torch.empty(0)
                        )
                        row["reply"] = reply.ids
                    elif lp is not None and taught[mode][idx][1].shape[0]:
                        t_lp = taught[mode][idx][1]
                        kl = F.kl_div(lp, t_lp.to(dev).float(), log_target=True, reduction="sum")
                        row |= {"kl_sum": float(kl), "kl_n": int(t_lp.shape[0])}
                    rows[idx] = row
            progress.update(min(start + batch_size, len(order)))
        results[mode] = rows
    return results


def run_chat_check(
    base_model: str,
    converted_model: str | Path,
    conversations: list[list[dict[str, Any]]],
    *,
    cfg: ConvertConfig,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Compare original and converted models on held-out conversations (first token, sanity, KL)."""
    from actuator.doors.convert.data import prompt_text
    from actuator.eval.sanity import check_generation_sanity

    if not conversations:
        raise ActuatorRefusal(
            "convert: no conversations for chat check; pass --chat-data or --skip-chat-check."
        )
    dev, dtype, tok, bound = _setup(converted_model, cfg)
    templated = bool(getattr(tok, "chat_template", None))
    modes = ["off", "on"] if templated and reads_thinking(tok) else ["off"]
    by_mode = {
        mode: [
            tok.encode(prompt_text(tok, c, mode == "on"), add_special_tokens=not templated)
            for c in conversations
        ]
        for mode in modes
    }
    base = _with_model(
        base_model, dev, dtype, lambda m: _chat_pass(m, tok, by_mode, dev, None, label="original")
    )
    taught = {mode: [(r["reply"], r.pop("logp")) for r in base[mode]] for mode in modes}
    converted = _with_model(
        str(converted_model),
        dev,
        dtype,
        lambda m: _chat_pass(m, tok, by_mode, dev, taught, label="converted"),
    )
    found: dict[str, Any] = {}
    reasons: list[str] = []
    for mode in modes:
        b_rows = base[mode]
        c_rows = converted[mode]
        differ = sum(b["first"] != c["first"] for b, c in zip(b_rows, c_rows, strict=True))
        scored = max(1, sum(c.get("kl_n", 0) for c in c_rows))
        before = [strip_thinking(r["text"]) for r in b_rows]
        after = [strip_thinking(r["text"]) for r in c_rows]
        entry: dict[str, Any] = {
            "prompts": len(b_rows),
            "first_token_disagreements": differ,
            "teacher_reply_kl": round(sum(c.get("kl_sum", 0.0) for c in c_rows) / scored, 4),
            "examples": [
                {"original": b[:200], "converted": c[:200]} for b, c in zip(before[:3], after[:3])
            ],
        }
        if 2 * differ >= len(b_rows):
            reasons.append(
                f"thinking {mode}: first token differs on {differ} of {len(b_rows)} prompts"
            )
        if mode == "off":
            sanity = check_generation_sanity(
                before,
                after,
                eos_base=[r["stopped"] for r in b_rows],
                eos_trained=[r["stopped"] for r in c_rows],
            )
            entry["sanity"] = {k: v for k, v in sanity.as_dict().items() if k != "per_example"}
            if not sanity.passed:
                reasons.extend(f"thinking off: {w}" for w in sanity.warnings)
        found[mode] = entry
    report = {
        "schema_version": 1,
        "modes": found,
        "kernels": bound,
        "conversations": len(conversations),
        "conversations_asked": cfg.chat_check_prompts,
        "blocks_export": bool(reasons),
        "reasons": reasons,
    }
    if out_path is not None:
        atomic_write_json(out_path, report)
    return report


def _needles(
    tok: Any, lengths: list[int], cfg: ConvertConfig, max_pos: int | None
) -> list[dict[str, Any]]:
    from actuator.eval.quantized._metrics_needles import generate_needle_cases

    def asked(text: str) -> str:
        if getattr(tok, "chat_template", None):
            return str(render_chat(tok, text, thinking=False))
        return f"{text}\nAnswer: "

    def ntok(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    depths = cfg.niah_depths
    cases = generate_needle_cases(
        lengths,
        depths=depths * cfg.niah_samples_per_cell,
        seed=cfg.seed,
        token_counter=ntok,
        message_token_counter=lambda msgs: ntok(asked(msgs[-1]["content"])),
        max_context=max_pos,
    )
    return [
        {
            "length": c.context_length,
            "cell_depth": float(depths[c.needle_index % len(depths)]),
            "sample": c.needle_index // len(depths),
            "passkey": c.passkey,
            "prompt": asked(c.prompt),
        }
        for c in cases
    ]


def _out_of_memory(why: BaseException) -> bool:
    import torch

    return isinstance(why, torch.cuda.OutOfMemoryError) or (
        isinstance(why, RuntimeError) and "out of memory" in str(why).lower()
    )


def _timed(
    model: Any, tok: Any, prompt: list[int], how: Any, before: float | None
) -> tuple[Any, dict[str, Any]]:
    import torch

    dev = model.device
    cuda = dev.type == "cuda"
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    began = time.perf_counter()
    out = generate(model, tok, [prompt], how)[0]
    if cuda:
        torch.cuda.synchronize(dev)
    whole = time.perf_counter() - began
    began = time.perf_counter()
    cached = model(input_ids=torch.tensor([prompt], device=dev), use_cache=True)
    if cuda:
        torch.cuda.synchronize(dev)
    prefill = time.perf_counter() - began
    held = torch.cuda.memory_allocated(dev) / 2**20 - (before or 0.0) if cuda else None
    del cached
    return out, {
        "prefill_tok_s": round(len(prompt) / max(1e-6, prefill), 1),
        "decode_tok_s": round(max(1, len(out.ids)) / max(1e-4, whole - prefill), 1),
        "cache_mib": round(max(0.0, held), 1) if cuda else None,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(dev) / 2**20, 1) if cuda else None,
    }


def _cell(case: dict[str, Any], matched: bool | None, note: str | None = None) -> dict[str, Any]:
    cell = {
        "cell_depth": case["cell_depth"],
        "sample": case["sample"],
        "target_tokens": case["length"],
        "matched": matched,
    }
    return cell | ({"not_measured": note} if note else {})


def _tally(rows: list[dict[str, Any]]) -> dict[str, Any]:
    measured = [bool(c["matched"]) for c in rows if c["matched"] is not None]
    hits = sum(measured)
    return {
        "needles": len(rows),
        "measured": len(measured),
        "hits": hits,
        "recall": round(hits / len(measured), 4) if measured else None,
    }


def _measure_niah(
    ref: str, cases: list[dict[str, Any]], dev: Any, dtype: Any, *, label: str, tok: Any = None
) -> dict[str, Any]:
    """Answer every needle and time prefill/decode/cache at each length; mark OOM lengths."""
    import torch
    from transformers import AutoTokenizer

    from actuator.eval.quantized._metrics_needles import grade_passkey_reply

    tok = tok or AutoTokenizer.from_pretrained(ref)
    tok.pad_token = tok.pad_token or tok.eos_token
    greedy = GenSpec(32, batch=1, options={"do_sample": False, "use_cache": True})
    cells: list[dict[str, Any]] = []
    speed: dict[int, Any] = {}
    unmeasured: list[dict[str, Any]] = []
    weights: float | None = None
    progress = EvalProgress(f"NIAH ({label})", len(cases), unit="needles")

    def run_on(model: Any) -> None:
        nonlocal weights
        weights = round(torch.cuda.memory_allocated(dev) / 2**20, 1) if dev.type == "cuda" else None
        limit = None
        with torch.no_grad():
            for done, case in enumerate(cases, 1):
                n = case["length"]
                if limit is not None and n >= limit:
                    cells.append(_cell(case, None, f"length {limit} OOM"))
                else:
                    ids = tok(case["prompt"], add_special_tokens=False).input_ids
                    try:
                        if n in speed:
                            out = generate(model, tok, [ids], greedy)[0]
                        else:
                            out, speed[n] = _timed(model, tok, ids, greedy, weights)
                        cells.append(
                            _cell(case, bool(grade_passkey_reply(out.text, case["passkey"])))
                        )
                    except (RuntimeError, torch.cuda.OutOfMemoryError) as why:
                        if not _out_of_memory(why):
                            raise
                        note = f"out of memory: {str(why)[:200]}"
                        unmeasured.append({"length": n, "reason": note})
                        limit = n
                        cells.append(_cell(case, None, note))
                progress.update(done)

    try:
        _with_model(ref, dev, dtype, run_on)
    except (RuntimeError, torch.cuda.OutOfMemoryError) as why:
        if not _out_of_memory(why):
            raise
        note = f"did not load: {str(why)[:200]}"
        cells = [_cell(c, None, note) for c in cases]
        unmeasured = [{"length": c["length"], "reason": note} for c in cases]
    lengths = sorted({c["target_tokens"] for c in cells})
    overall = _tally(cells)
    by_len = {str(n): _tally([c for c in cells if c["target_tokens"] == n]) for n in lengths}
    return {
        "model": ref,
        "weights_vram_mib": weights,
        "hits": overall["hits"],
        "total": len(cells),
        "measured": overall["measured"],
        "recall": overall["recall"] or 0.0,
        "by_length": by_len,
        "cells": cells,
        "not_measured": unmeasured,
        "speed_and_cache": {str(k): v for k, v in sorted(speed.items())},
    }


def run_paired_niah(
    base_model: str,
    converted_model: str | Path,
    *,
    cfg: ConvertConfig,
    max_pos: int | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Compare passkey recall and speed/cache; blocks export if recall drops past ``niah_max_drop``."""
    dev, dtype, tok, bound = _setup(converted_model, cfg)
    lengths = sorted({int(x) for x in cfg.niah_lengths or passkey_lengths(max_pos)})
    cases = _needles(tok, lengths, cfg, max_pos)
    sides = {
        "base": _measure_niah(str(base_model), cases, dev, dtype, label="original"),
        "converted": _measure_niah(
            str(converted_model), cases, dev, dtype, label="converted", tok=tok
        ),
    }
    pairs = zip(sides["base"]["cells"], sides["converted"]["cells"], strict=True)
    both = [
        (b["matched"], c["matched"]) for b, c in pairs if None not in (b["matched"], c["matched"])
    ]
    before = sum(bool(b) for b, _ in both) / max(1, len(both))
    after = sum(bool(c) for _, c in both) / max(1, len(both))
    names = (("original", sides["base"]), ("converted", sides["converted"]))
    unmeasured = [{"model": who, **note} for who, side in names for note in side["not_measured"]]
    reasons: list[str] = []
    if not both:
        reasons.append("no needle could be measured on both models")
    elif after == 0.0 and before == 0.0:
        reasons.append(f"neither model found any of {len(both)} shared needles")
    elif before > 0.0 and (round(after - before, 4) < -cfg.niah_max_drop or after == 0.0):
        reasons.append(
            f"recall fell from {before:.1%} to {after:.1%} (max drop {cfg.niah_max_drop:.0%})"
        )
    reasons += [
        f"not measured at {n['length']} tokens ({n['model']}): {n['reason']}" for n in unmeasured
    ]
    compared = {}
    for length in map(str, lengths):
        old = sides["base"]["speed_and_cache"].get(length)
        new = sides["converted"]["speed_and_cache"].get(length)
        if old and new:
            ratio = old["cache_mib"] and new["cache_mib"] is not None
            compared[length] = {
                **{
                    f"{w}_{k}": s[k]
                    for w, s in (("base", old), ("converted", new))
                    for k in _SPEED_KEYS
                },
                "decode_speedup": round(new["decode_tok_s"] / max(1e-6, old["decode_tok_s"]), 3),
                "cache_ratio": round(new["cache_mib"] / old["cache_mib"], 3) if ratio else None,
            }
    report = {
        "schema_version": 1,
        "lengths": lengths,
        "max_drop": cfg.niah_max_drop,
        "needles_per_cell": cfg.niah_samples_per_cell,
        **sides,
        "recall_delta": round(sides["converted"]["recall"] - sides["base"]["recall"], 4),
        "by_length": {
            str(n): {who: side["by_length"].get(str(n)) for who, side in sides.items()}
            for n in lengths
        },
        "not_measured": unmeasured,
        "speed_comparison": compared,
        "kernels": bound,
        "blocks_export": bool(reasons),
        "reasons": reasons,
    }
    if out_path is not None:
        atomic_write_json(out_path, report)
    return report

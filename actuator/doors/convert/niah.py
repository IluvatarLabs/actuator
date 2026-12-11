"""Paired Long-Context Needle-in-a-Haystack (NIAH) + KV-cache & decode speed probe.

Evaluates a converted hybrid model directly against its dense source model on the same needles
across context lengths (by default every doubling from 2,048 up to the source model's declared
context, at most 32,768) and needle depths (10%, 50%, 90%), several needles in each
``(length, depth)`` cell, each with its own passkey and its own place in the cell's depth band,
reporting:

* Exact 7-digit passkey recall for both models: per needle, per length and overall.
* Real prefill latency, autoregressive decode throughput (``tok/s``), and peak GPU memory / cache
  growth at each context length, from the same prompt for both models.
* ``blocks_export`` when converted recall drops below ``base_recall - max_drop`` or is zero on
  the needles both models answered, and whenever a length could not be measured: a length the
  card could not hold for a model is reported as not measured, with the reason, never skipped
  or counted as a pass.

This is the project's own test, in the style of RULER's needle tasks: its numbers compare a
converted model with its own source on these needles and are not comparable with anyone's RULER
or passkey score.
"""

from __future__ import annotations

import gc
import json
import random
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

MAX_NEW_TOKENS = 32
"""Tokens a model may answer a needle with."""
DEFAULT_SAMPLES_PER_CELL = 5
"""Needles in each ``(length, depth)`` cell unless the caller says otherwise."""

_FILLER_TOPICS: tuple[str, ...] = (
    "Coastal lighthouses built during the nineteenth century relied on Fresnel lenses crafted from concentric prisms to project steady beams across foggy shipping lanes.",
    "Alpine glaciers carve U-shaped valleys over millennia by grinding granite bedrock with embedded moraine stones and meltwater streams beneath the ice sheet.",
    "Botanical gardens catalog rare ferns and orchids using climate-controlled glasshouses that regulate humidity, filtered sunlight, and soil drainage throughout the seasons.",
    "Astronomers map faint nebulae by stacking long-exposure narrowband images that isolate hydrogen-alpha and doubly ionized oxygen emission lines from urban skyglow.",
    "Timber-frame bridges engineered with interlocking mortise-and-tenon joints distribute heavy wagon loads evenly across stone abutments without relying on iron bolts.",
    "Deep-sea hydrothermal vents sustain chemosynthetic tube worms and blind shrimp around mineral chimneys that vent superheated sulfides into freezing abyssal water.",
    "Traditional bookbinders sew folded paper signatures onto linen cords before rounding the spine and pressing marbled endpapers into the stiff pasteboard covers.",
    "High-altitude weather balloons carry lightweight radiosondes that transmit barometric pressure, dew point, and wind shear profiles from the upper stratosphere.",
    "Ceramicists achieve celadon glazes by firing iron-rich clay bodies in reduction kilns where low oxygen levels shift ferric oxide toward pale jade green.",
    "Migratory Arctic terns navigate between polar summers by integrating geomagnetic inclination, solar azimuth angles, and coastal landmarks across open ocean.",
    "Horologists compensate mechanical watch balance wheels for thermal expansion using bimetallic rims paired with temperature-stable hairspring alloys.",
    "Tidal marshes filter agricultural runoff and buffer storm surges through dense networks of cordgrass roots that trap suspended estuarine silt.",
    "Cartographers of the Renaissance engraved copper plates with burins to reproduce fine coastal hachures, compass roses, and rhumb lines for maritime atlases.",
    "Geothermal power plants circulate pressurized brine through fractured basalt reservoirs before flashing steam to drive low-pressure condensing turbines.",
    "Acoustic luthiers tap-tune spruce soundboards to balance fundamental air resonance against main wood modes for even projection across every string.",
    "Subterranean limestone caves form speleothems as slightly acidic rainwater dissolves calcium carbonate along rock fissures and redeposits calcite drop by drop.",
)

_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)


def _format_niah_prompt(tokenizer: Any, context_text: str) -> str:
    """Format a neutral passkey extraction prompt with thinking disabled when supported."""
    user_msg = (
        "Read the following archive notes carefully and answer the single question at the end.\n\n"
        f"{context_text}\n\n"
        "Question: What is the 7-digit archive passkey mentioned in the notes above? "
        "Reply with only the 7-digit number."
    )
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": user_msg}]
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    return f"{user_msg}\nAnswer: "


def build_niah_case(
    tokenizer: Any,
    *,
    target_tokens: int,
    depth: float,
    seed: int,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Construct one deterministic NIAH prompt of approximately ``target_tokens`` length, with
    the needle at ``depth`` of the haystack. With ``max_tokens``, paragraphs far from the needle
    are dropped until the prompt fits it, so the reply fits the model's declared context."""

    # Measure overhead so the final prompt hits ~target_tokens cleanly.
    rng = random.Random(seed)
    passkey = f"{rng.randint(1_000_000, 9_999_999)}"
    needle = f"Archive record notice: the 7-digit archive passkey is {passkey}."
    shell_tokens = len(
        tokenizer.encode(_format_niah_prompt(tokenizer, needle), add_special_tokens=False)
    )
    filler_budget = max(64, target_tokens - shell_tokens)

    # Assemble diverse filler paragraphs until token budget is reached.
    paragraphs: list[str] = []
    para_tokens: list[int] = []
    total_tok = 0
    entry_id = 1
    while total_tok < filler_budget:
        sent_a = _FILLER_TOPICS[rng.randrange(len(_FILLER_TOPICS))]
        sent_b = _FILLER_TOPICS[rng.randrange(len(_FILLER_TOPICS))]
        para = f"[Note {entry_id:04d}] {sent_a} {sent_b}"
        n_tok = len(tokenizer.encode(para, add_special_tokens=False))
        paragraphs.append(para)
        para_tokens.append(n_tok)
        total_tok += n_tok
        entry_id += 1

    # Trim excess paragraphs if we overshot significantly, then insert needle at requested depth.
    while len(paragraphs) > 2 and (total_tok - para_tokens[-1]) >= filler_budget:
        total_tok -= para_tokens.pop()
        paragraphs.pop()

    insert_idx = min(len(paragraphs), max(0, int(round(depth * len(paragraphs)))))
    paragraphs.insert(insert_idx, needle)

    def actual_tokens() -> int:
        prompt = _format_niah_prompt(tokenizer, "\n".join(paragraphs))
        return len(tokenizer.encode(prompt, add_special_tokens=False))

    actual = actual_tokens()
    while max_tokens is not None and actual > max_tokens and len(paragraphs) > 2:
        # Drop the paragraph farthest from the needle: the last one, or the one before the
        # needle when the needle is last.
        drop = len(paragraphs) - 2 if insert_idx == len(paragraphs) - 1 else len(paragraphs) - 1
        del paragraphs[drop]
        if drop < insert_idx:
            insert_idx -= 1
        actual = actual_tokens()

    context_text = "\n".join(paragraphs)
    prompt = _format_niah_prompt(tokenizer, context_text)
    return {
        "target_tokens": int(target_tokens),
        "actual_tokens": int(actual),
        "depth": float(depth),
        # Where the needle really sits: the share of paragraphs before it.
        "position": round(insert_idx / max(1, len(paragraphs) - 1), 4),
        "passkey": passkey,
        "prompt": prompt,
    }


def extract_passkey_match(reply: str, passkey: str) -> bool:
    """Return True iff the stripped model response contains the exact passkey as an isolated number."""
    cleaned = _THINK_RE.sub("", reply).strip()
    return bool(re.search(rf"(?<!\d){re.escape(passkey)}(?!\d)", cleaned))


def _resolve_device(device: str | None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name == "fp32":
        return torch.float32
    if dtype_name == "fp16":
        return torch.float32 if device.type == "cpu" else torch.float16
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


def _free_mib(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    free, _total = torch.cuda.mem_get_info(device)
    return round(free / (1024 * 1024), 1)


def _oom(why: BaseException) -> bool:
    """Whether ``why`` is the device running out of memory: PyTorch's own class, or a runtime
    error that says so."""
    return isinstance(why, torch.cuda.OutOfMemoryError) or (
        isinstance(why, RuntimeError) and "out of memory" in str(why).lower()
    )


def _reason(why: BaseException) -> str:
    """The first two sentences of an error, as a report states a reason."""
    reason = ". ".join(str(why).split(". ")[:2]).strip()
    if reason and not reason.endswith("."):
        reason += "."
    return reason[:400]


def needle_depth(depth: float, index: int, count: int, bands: int) -> float:
    """Where needle ``index`` of ``count`` sits in the band around a cell's ``depth``: the depth
    itself for the first needle (the case a one-needle cell always measured), then stepping away
    from it below and above by equal shares of the band (a ``1 / (2 * bands)`` share of the
    context on each side of the depth), kept inside [0, 1]."""
    if index <= 0:
        return float(depth)
    away = ((index + 1) // 2) * (1.0 / (2 * max(1, bands))) / max(1, count // 2)
    return float(min(1.0, max(0.0, depth + (away if index % 2 == 0 else -away))))


def prompt_budget(length: int, declared: int | None) -> int:
    """Tokens of context a needle of ``length`` is built to: the length itself, short enough that
    prompt and reply together stay inside the model's declared context."""
    room = int(declared or 0) - MAX_NEW_TOKENS
    return int(length) if room <= 0 or length <= room else max(64, room)


def build_cases(
    tokenizer: Any,
    lengths: Sequence[int],
    depths: Sequence[float],
    samples_per_cell: int,
    seed: int,
    max_position_embeddings: int | None = None,
) -> list[dict[str, Any]]:
    """Every needle of the test, shortest context first. The first needle of each cell is the one
    a one-needle cell always measured (same seed, so the same prompt); each other has its own
    seed, its own passkey and its own depth in the cell's band."""
    cases: list[dict[str, Any]] = []
    limit = max(0, int(max_position_embeddings or 0) - MAX_NEW_TOKENS) or None
    for cell_no, length in enumerate(sorted(int(x) for x in lengths)):
        budget = prompt_budget(length, max_position_embeddings)
        for band, depth in enumerate(depths):
            for index in range(samples_per_cell):
                case = build_niah_case(
                    tokenizer,
                    target_tokens=budget,
                    depth=needle_depth(depth, index, samples_per_cell, len(depths)),
                    seed=seed + (cell_no * len(depths) + band) * 97 + index * 7919,
                    max_tokens=limit,
                )
                case.update(length=length, budget_tokens=case.pop("target_tokens"), cell=band)
                case["cell_depth"] = float(depth)
                case["sample"] = index
                cases.append(case)
    return cases


def _row(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "target_tokens": case["length"],
        "depth": case["depth"],
        "cell_depth": case["cell_depth"],
        "sample": case["sample"],
        "position": case["position"],
        "passkey": case["passkey"],
    }


def _release(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _benchmark(
    model: Any,
    input_ids: torch.Tensor,
    base_weights_mib: float | None,
    decode_bench_tokens: int,
) -> dict[str, Any]:
    """A clean fixed-length prefill and ``decode_bench_tokens`` one-token steps: prefill and
    decode speed, the cache the prefill leaves behind, and the peak memory over both. Memory is
    measured on CUDA only; elsewhere it is ``None``, never a made-up ``0.0``."""
    device = input_ids.device
    prompt_len = int(input_ids.shape[1])
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t_pre0 = time.perf_counter()
    try:
        pre_out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    except TypeError:
        pre_out = model(input_ids=input_ids, use_cache=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_s = time.perf_counter() - t_pre0
    past = pre_out.past_key_values
    next_tok = pre_out.logits[:, -1:, :].argmax(dim=-1)
    # Free prefill logits BEFORE measuring retained KV/recurrent cache memory.
    del pre_out
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    cache_after_prefill_mib = (
        round(max(0.0, torch.cuda.memory_allocated(device) / (1024 * 1024) - base_weights_mib), 1)
        if device.type == "cuda"
        else None
    )
    t_dec0 = time.perf_counter()
    for _ in range(decode_bench_tokens):
        try:
            step_out = model(
                input_ids=next_tok, past_key_values=past, use_cache=True, logits_to_keep=1
            )
        except TypeError:
            step_out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
        past = step_out.past_key_values
        next_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
        del step_out
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    decode_s = time.perf_counter() - t_dec0
    peak_bench_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else None
    )
    del past, next_tok
    return {
        "prompt_tokens": prompt_len,
        "prefill_sec": round(prefill_s, 4),
        "prefill_tok_s": round(prompt_len / max(1e-6, prefill_s), 1),
        "decode_tokens": decode_bench_tokens,
        "decode_sec": round(decode_s, 4),
        "decode_tok_s": round(decode_bench_tokens / max(1e-6, decode_s), 1),
        "cache_mib": cache_after_prefill_mib,
        "peak_vram_mib": peak_bench_mib,
    }


@torch.no_grad()
def _measure_one_model(
    model_ref: str,
    cases: list[dict[str, Any]],
    *,
    decode_bench_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Load one model cleanly, answer every needle it can, and benchmark KV memory & decode speed
    once per context length. A needle the device cannot hold, and every longer one, is reported as
    not measured with the reason; nothing is skipped silently or taken as found."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _release(device)
    cost: dict[str, Any] = {"free_mib_at_start": _free_mib(device)}
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_ref)
    model = AutoModelForCausalLM.from_pretrained(model_ref, dtype=dtype).to(device=device)
    model.eval()
    cost["load_sec"] = round(time.perf_counter() - t_load, 2)
    cuda = device.type == "cuda"
    base_weights_mib: float | None = (
        round(torch.cuda.memory_allocated(device) / (1024 * 1024), 1) if cuda else None
    )

    # Warm up kernels once on a short sequence so first-cell timing isn't skewed by Triton compilation.
    warm_ids = tokenizer("Hello world.", return_tensors="pt").input_ids.to(device)
    model.generate(
        warm_ids,
        attention_mask=torch.ones_like(warm_ids),
        max_new_tokens=4,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    if cuda:
        torch.cuda.synchronize(device)

    cell_results: list[dict[str, Any]] = []
    by_length_bench: dict[int, dict[str, float]] = {}
    bench_unmeasured: dict[int, str] = {}
    not_measured: list[dict[str, Any]] = []
    blocked_from: int | None = None
    peak = 0.0
    answer_sec = bench_sec = 0.0

    for case in cases:
        length = case["length"]
        row = _row(case)
        if blocked_from is not None and length >= blocked_from:
            note = f"a needle of {blocked_from} tokens did not fit on this device, so this one was not tried"
            row.update(matched=None, not_measured=note)
            cell_results.append(row)
            continue
        enc = tokenizer(case["prompt"], return_tensors="pt", add_special_tokens=False)
        input_ids = enc.input_ids.to(device)
        attn_mask = torch.ones_like(input_ids)
        prompt_len = int(input_ids.shape[1])
        try:
            _release(device)
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            out_ids = model.generate(
                input_ids,
                attention_mask=attn_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            if cuda:
                torch.cuda.synchronize(device)
            elapsed_s = time.perf_counter() - t0
        except Exception as why:  # noqa: BLE001 - looked at below
            if not _oom(why):
                raise
            note = f"the device ran out of memory: {_reason(why)}"
            not_measured.append({"length": length, "reason": note})
            blocked_from = length
            row.update(matched=None, not_measured=note)
            cell_results.append(row)
            # Whatever the failed call built is freed once this handler ends (its traceback holds
            # it until then); the next needle releases the allocator's cache before it starts.
            continue
        answer_sec += elapsed_s
        gen_ids = out_ids[0, prompt_len:]
        reply = tokenizer.decode(gen_ids, skip_special_tokens=True)
        matched = extract_passkey_match(reply, case["passkey"])
        peak_mib: float | None = (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if cuda else None
        )
        if peak_mib is not None:
            peak = max(peak, float(peak_mib))
        row.update(
            actual_tokens=prompt_len,
            matched=bool(matched),
            reply_excerpt=reply[:120],
            elapsed_sec=round(elapsed_s, 3),
            peak_vram_mib=peak_mib,
        )
        cell_results.append(row)
        del out_ids, gen_ids

        # The speed and cache benchmark: once per context length, on this same prompt.
        if (
            decode_bench_tokens > 0
            and length not in by_length_bench
            and length not in bench_unmeasured
        ):
            t_bench = time.perf_counter()
            try:
                by_length_bench[length] = _benchmark(
                    model, input_ids, base_weights_mib, decode_bench_tokens
                )
                bench_sec += time.perf_counter() - t_bench
                if by_length_bench[length]["peak_vram_mib"] is not None:
                    peak = max(peak, float(by_length_bench[length]["peak_vram_mib"]))
            except Exception as why:  # noqa: BLE001 - looked at below
                if not _oom(why):
                    raise
                bench_unmeasured[length] = _reason(why)

    measured = [c for c in cell_results if c["matched"] is not None]
    hits = sum(1 for c in measured if c["matched"])
    by_length = _by_length(cell_results)
    cost.update(
        answer_sec=round(answer_sec, 2),
        bench_sec=round(bench_sec, 2),
        peak_vram_mib=round(peak, 1) if cuda else None,
        bench_unmeasured={str(k): v for k, v in sorted(bench_unmeasured.items())},
    )
    attention = getattr(model.config, "_attn_implementation", None)
    del model
    _release(device)
    return {
        "model": str(model_ref),
        "weights_vram_mib": base_weights_mib,
        "hits": hits,
        "total": len(cell_results),
        "measured": len(measured),
        "recall": round(hits / max(1, len(measured)), 4),
        "by_length": by_length,
        "cells": cell_results,
        "not_measured": not_measured,
        "speed_and_cache": {str(k): v for k, v in sorted(by_length_bench.items())},
        "attn_implementation": attention,
        "cost": cost,
    }


def _by_length(cell_results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Recall by context length: needles asked, measured and found, for one model."""
    out: dict[str, dict[str, Any]] = {}
    for length in sorted({c["target_tokens"] for c in cell_results}):
        rows = [c for c in cell_results if c["target_tokens"] == length]
        got = [c for c in rows if c["matched"] is not None]
        found = sum(1 for c in got if c["matched"])
        out[str(length)] = {
            "needles": len(rows),
            "measured": len(got),
            "hits": found,
            "recall": round(found / len(got), 4) if got else None,
        }
    return out


def _nothing_measured(model_ref: str, cases: list[dict[str, Any]], note: str) -> dict[str, Any]:
    """A model's result where it could not be measured at all (it did not load): every needle
    not measured, the reason on each."""
    rows = [{**_row(case), "matched": None, "not_measured": note} for case in cases]
    return {
        "model": str(model_ref),
        "weights_vram_mib": None,  # not a made-up 0.0: it may have allocated much before failing
        "hits": 0,
        "total": len(rows),
        "measured": 0,
        "recall": 0.0,
        "by_length": _by_length(rows),
        "cells": rows,
        "not_measured": [{"length": c["target_tokens"], "reason": note} for c in rows],
        "speed_and_cache": {},
        "attn_implementation": None,
        "cost": {"load_sec": None, "answer_sec": 0.0, "bench_sec": 0.0, "peak_vram_mib": None},
    }


def run_paired_niah(
    base_model: str,
    converted_model: str | Path,
    *,
    lengths: Sequence[int] | None = None,
    depths: Sequence[float] = (0.1, 0.5, 0.9),
    max_drop: float = 0.15,
    decode_bench_tokens: int = 48,
    dtype: str = "bf16",
    device: str | None = None,
    seed: int = 42,
    out_path: Path | None = None,
    samples_per_cell: int = DEFAULT_SAMPLES_PER_CELL,
    max_position_embeddings: int | None = None,
) -> dict[str, Any]:
    """Run paired NIAH recall + KV-cache & decode throughput comparison on the same needles.

    ``lengths`` are honoured as given (measured shortest first); a caller that names none gets
    every doubling from 2,048 up to ``max_position_embeddings``, the source model's declared
    context, at most 32,768. With ``max_position_embeddings`` the longest prompt leaves room for
    its reply inside that context."""
    from actuator.doors.convert import kernels

    dev = _resolve_device(device)
    dt = _resolve_dtype(dtype, dev)
    kernel_report = kernels.bind(dev, dtype=dt)  # before transformers' Qwen3.5 module is imported
    from transformers import AutoTokenizer

    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(converted_model))
    if lengths:
        ordered = sorted({int(x) for x in lengths})
    else:
        # Read only where it is needed: a caller naming its lengths may hold the package as it
        # was loaded hours earlier, without this function.
        from actuator.doors.convert import passkey_lengths

        ordered = sorted(passkey_lengths(max_position_embeddings))
    cases = build_cases(tokenizer, ordered, depths, samples_per_cell, seed, max_position_embeddings)
    plan = f"(lengths={ordered}, depths={[float(d) for d in depths]}, {samples_per_cell} a cell)"
    print(f"  [niah] building {len(cases)} needles {plan} ...", flush=True)

    def measure(model_ref: str, who: str) -> dict[str, Any]:
        print(f"  [niah] {who} answers all {len(cases)} needles ...", flush=True)
        try:
            return _measure_one_model(
                str(model_ref), cases, decode_bench_tokens=decode_bench_tokens, device=dev, dtype=dt
            )
        except Exception as why:  # noqa: BLE001 - looked at below
            if not _oom(why):
                raise
            return _nothing_measured(str(model_ref), cases, f"it did not load: {_reason(why)}")

    base_res = measure(str(base_model), "the original dense model")
    conv_res = measure(str(converted_model), "the converted model")

    both = [
        (b["matched"], c["matched"])
        for b, c in zip(base_res["cells"], conv_res["cells"], strict=True)
        if b["matched"] is not None and c["matched"] is not None
    ]
    base_both = sum(1 for b, _ in both if b) / max(1, len(both))
    conv_both = sum(1 for _, c in both if c) / max(1, len(both))
    recall_delta = round(conv_res["recall"] - base_res["recall"], 4)
    unmeasured = [
        {"model": who, **note}
        for who, res in (("original", base_res), ("converted", conv_res))
        for note in res["not_measured"]
    ]
    reasons: list[str] = []
    if not both:
        reasons.append("no needle could be measured on both models")
    elif conv_both == 0.0 and base_both == 0.0:
        # A source that recalls nothing makes the comparison vacuous: the converted model's recall
        # is not shown, so this is a block (the docstring's rule), never a pass.
        reasons.append(
            f"neither model found any of the {len(both)} needles both answered, so this test "
            f"cannot show that the converted model kept its long-context recall"
        )
    elif base_both > 0.0 and (round(conv_both - base_both, 4) < -max_drop or conv_both == 0.0):
        reasons.append(
            f"recall fell from {base_both:.1%} to {conv_both:.1%} on the {len(both)} needles both "
            f"models answered (at most {max_drop:.0%} allowed)"
        )
    for note in unmeasured:
        reasons.append(
            f"not measured at {note['length']} tokens, {note['model']}: {note['reason']}"
        )

    speed_comparison: dict[str, Any] = {}
    for length in ordered:
        key = str(int(length))
        b = base_res["speed_and_cache"].get(key)
        c = conv_res["speed_and_cache"].get(key)
        if b and c:
            speed_comparison[key] = {
                "base_decode_tok_s": b["decode_tok_s"],
                "converted_decode_tok_s": c["decode_tok_s"],
                "decode_speedup": round(c["decode_tok_s"] / max(1e-6, b["decode_tok_s"]), 3),
                "base_cache_mib": b["cache_mib"],
                "converted_cache_mib": c["cache_mib"],
                "cache_ratio": (
                    round(c["cache_mib"] / b["cache_mib"], 3)
                    if b["cache_mib"] and c["cache_mib"] is not None
                    else None
                ),
                "base_peak_vram_mib": b["peak_vram_mib"],
                "converted_peak_vram_mib": c["peak_vram_mib"],
                "prompt_tokens": b["prompt_tokens"],
                "base_prefill_tok_s": b["prefill_tok_s"],
                "converted_prefill_tok_s": c["prefill_tok_s"],
            }

    report = {
        "schema_version": 1,
        "lengths": ordered,
        "depths": [float(d) for d in depths],
        "max_drop": float(max_drop),
        "samples_per_cell": int(samples_per_cell),
        "needles_per_cell": int(samples_per_cell),
        "needles": len(cases),
        "declared_context": max_position_embeddings,
        "base": base_res,
        "converted": conv_res,
        "recall_delta": recall_delta,
        "by_length": {
            str(int(length)): {
                "base": base_res["by_length"].get(str(int(length))),
                "converted": conv_res["by_length"].get(str(int(length))),
            }
            for length in ordered
        },
        "not_measured": unmeasured,
        "speed_comparison": speed_comparison,
        "kernels": kernel_report,
        "blocks_export": bool(reasons),
        "reasons": reasons,
        "cost": {
            "elapsed_sec": round(time.perf_counter() - started, 1),
            "base": base_res["cost"],
            "converted": conv_res["cost"],
        },
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

"""The chat check: does the converted model still answer a chat the way the original does?

Perplexity can match the teacher while chat collapses, so this check generates greedily on
held-out conversations in each thinking mode supported by the chat template, checking:
- First reply token agreement (half or more disagreements blocks export).
- Thinking-off replies via ``actuator.eval.sanity.check_generation_sanity`` (paired rule).
- Teacher-forced KL on the original's replies (reported, not gated).
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.errors import ActuatorRefusal
from actuator.text.thinking import strip_thinking

if TYPE_CHECKING:
    import torch

__all__ = ["run_chat_check"]

MAX_NEW = {"off": 256, "on": 64}


def _strip(text: str) -> str:
    """A reply without its reasoning block."""
    return strip_thinking(text)


def _load(model_ref: str, device: torch.device, dtype: torch.dtype) -> Any:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_ref, dtype=dtype).to(device)
    model.eval()
    return model


def _eos_ids(model: Any, tokenizer: Any) -> set[int]:
    eos = getattr(model.generation_config, "eos_token_id", None)
    ids = set(eos if isinstance(eos, list) else [eos] if eos is not None else [])
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    return ids


def _peak_mib(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    import torch

    return round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)


def _answer(
    model: Any,
    tokenizer: Any,
    prompts: list[dict[str, Any]],
    device: torch.device,
    *,
    teacher_logp: list[torch.Tensor] | None,
) -> list[dict[str, Any]]:
    """Greedy replies; computes teacher log-probs when ``teacher_logp`` is None, else KL."""
    import torch
    import torch.nn.functional as F

    eos = _eos_ids(model, tokenizer)
    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    out = []
    with torch.no_grad():
        for i, p in enumerate(prompts):
            ids = torch.tensor([p["ids"]], device=device)
            gen = model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=MAX_NEW[p["mode"]],
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
            reply = gen[0, ids.shape[1] :].tolist()
            stop = next((k for k, t in enumerate(reply) if t in eos), None)
            row: dict[str, Any] = {
                "first_token": reply[0] if reply else None,
                "reply_ids": reply,
                "stopped": stop is not None,
                "text": tokenizer.decode(
                    reply[:stop] if stop is not None else reply, skip_special_tokens=True
                ),
            }
            if teacher_logp is None:
                full = gen if stop is None else gen[:, : ids.shape[1] + stop + 1]
                n = full.shape[1] - ids.shape[1]
                logits = (
                    model(input_ids=full, use_cache=False, logits_to_keep=n + 1)
                    .logits[0, :-1]
                    .float()
                )
                row["logp"] = F.log_softmax(logits, -1).to(torch.float16).cpu()
                row["reply_for_kl"] = full[0, ids.shape[1] :].tolist()
            elif teacher_logp[i].shape[0]:
                t_logp = teacher_logp[i]
                full = torch.tensor([p["ids"] + p["teacher_reply"]], device=device)
                n = len(p["teacher_reply"])
                logits = (
                    model(input_ids=full, use_cache=False, logits_to_keep=n + 1)
                    .logits[0, :-1]
                    .float()
                )
                s_logp = F.log_softmax(logits, -1)
                t = t_logp.to(device).float()
                row["kl_sum"] = float((t.exp() * (t - s_logp)).sum())
                row["kl_tokens"] = int(t.shape[0])
            out.append(row)
    return out


def _score_mode(
    mode: str,
    prompts: list[dict[str, Any]],
    base: list[dict[str, Any]],
    conv_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    from actuator.eval.sanity import check_generation_sanity

    idx = [i for i, p in enumerate(prompts) if p["mode"] == mode]
    n = len(idx)
    agree = sum(1 for i in idx if base[i]["first_token"] == conv_rows[i]["first_token"])
    kl_sum = sum(conv_rows[i].get("kl_sum", 0.0) for i in idx)
    kl_n = sum(conv_rows[i].get("kl_tokens", 0) for i in idx)
    entry: dict[str, Any] = {
        "prompts": n,
        "first_token_agreement": round(agree / max(1, n), 4),
        "first_token_disagreements": n - agree,
        "teacher_reply_kl": round(kl_sum / max(1, kl_n), 4),
        "teacher_reply_tokens": kl_n,
        "examples": [
            {
                "original": _strip(base[i]["text"])[:200],
                "converted": _strip(conv_rows[i]["text"])[:200],
            }
            for i in idx[:3]
        ],
    }
    reasons: list[str] = []
    if 2 * (n - agree) >= n:
        reasons.append(
            (
                f"thinking {mode}: the first reply token differs from the original's on "
                f"{n - agree} of {n} prompts"
            )
        )
    if mode == "off":
        sanity = check_generation_sanity(
            [_strip(base[i]["text"]) for i in idx],
            [_strip(conv_rows[i]["text"]) for i in idx],
            eos_base=[base[i]["stopped"] for i in idx],
            eos_trained=[conv_rows[i]["stopped"] for i in idx],
        )
        entry["sanity"] = {k: v for k, v in sanity.as_dict().items() if k != "per_example"}
        if not sanity.passed:
            reasons.extend(f"thinking off: {w}" for w in sanity.warnings)
    return entry, reasons


def run_chat_check(
    base_model: str,
    converted_model: str | Path,
    conversations: list[list[dict[str, Any]]],
    *,
    dtype: str = "bf16",
    device: str | None = None,
    out_path: Path | None = None,
    expected: int | None = None,
) -> dict[str, Any]:
    """Run the paired chat check on held-out conversations and return its report."""
    import torch
    from transformers import AutoTokenizer

    from actuator.doors.convert import kernels
    from actuator.doors.convert.data import Renderer
    from actuator.doors.convert.niah import _resolve_device, _resolve_dtype

    if not conversations:
        raise ActuatorRefusal(
            "convert: the chat data held no conversation to hold out for the chat check. Pass "
            "--chat-data with conversations, or --skip-chat-check."
        )
    dev = _resolve_device(device)
    dt = _resolve_dtype(dtype, dev)
    kernel_report = kernels.bind(dev, dtype=dt)
    tokenizer = AutoTokenizer.from_pretrained(str(converted_model))
    renderer = Renderer(tokenizer)
    modes = ["off", "on"] if renderer.thinking else ["off"]
    prompts = [
        {
            "mode": mode,
            "ids": tokenizer.encode(
                renderer.prompt_text(conv, think=mode == "on"),
                add_special_tokens=not renderer.has_template,
            ),
        }
        for conv in conversations
        for mode in modes
    ]

    print(
        f"  [chat] {len(conversations)} held-out conversations x {len(modes)} thinking "
        f"mode(s): the original answers ...",
        flush=True,
    )
    if expected is not None and len(conversations) < expected:
        print(
            f"  [chat] the chat data held out {len(conversations)} conversations for the chat "
            f"check, fewer than the {expected} its settings ask for: the check runs on these.",
            flush=True,
        )
    started = time.perf_counter()
    cost: dict[str, Any] = {}

    def measured(label: str, model_ref: str, **kwargs: Any) -> list[dict[str, Any]]:
        model = _load(model_ref, dev, dt)
        try:
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            rows = _answer(model, tokenizer, prompts, dev, **kwargs)
            cost[label] = {
                "answer_sec": round(time.perf_counter() - t0, 1),
                "peak_vram_mib": _peak_mib(dev),
            }
            return rows
        finally:
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    base = measured("original", base_model, teacher_logp=None)
    for p, b in zip(prompts, base):
        p["teacher_reply"] = b["reply_for_kl"]
    print("  [chat] the converted model answers ...", flush=True)
    conv_rows = measured(
        "converted", str(converted_model), teacher_logp=[b.pop("logp") for b in base]
    )

    report: dict[str, Any] = {
        "schema_version": 1,
        "modes": {},
        "kernels": kernel_report,
        "conversations": len(conversations),
        "conversations_asked": expected,
        "cost": {**cost, "elapsed_sec": round(time.perf_counter() - started, 1)},
    }
    reasons: list[str] = []
    for mode in modes:
        entry, mode_reasons = _score_mode(mode, prompts, base, conv_rows)
        report["modes"][mode] = entry
        reasons.extend(mode_reasons)
    report["blocks_export"] = bool(reasons)
    report["reasons"] = reasons
    if out_path is not None:
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

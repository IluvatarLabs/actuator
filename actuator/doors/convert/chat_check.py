"""The chat check: does the converted model still answer a chat the way the original does?

Perplexity can match the teacher while chat collapses (measured: wikitext perplexity 17.17 against
17.54, and the chat-template passkey test 0 of 9 against 9 of 9, the model answering only
``</think>``); GenDistill shows the same gap at scale (arXiv 2603.26556: "within 0.2 pp under
log-likelihood scoring falls behind by 20.8 pp when it must generate"). So this check generates.

On held-out conversations (never trained on), each prompt rendered through the model's own chat
template, in each thinking mode the template has, both models answer greedily, and:

- **First reply token.** Whether the converted model's first token is the original's. Half or
  more of the prompts in a mode answered with another first token is a collapse: the
  "half or more" rule the house generation check calls a collapse (``eval/sanity.py``,
  ``check_generation_sanity``).
- **Replies.** The thinking-off replies (or the only mode's) go through
  :func:`actuator.eval.sanity.check_generation_sanity` against the original's on the same prompts:
  empty, corrupted, looping or never-stopping replies, judged by its paired rule.
- **KL on the original's replies** (nats per token, teacher-forced), reported, not gated: no
  source sets a threshold for it.

Either of the first two blocks the export.
"""

from __future__ import annotations

import gc
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from actuator.errors import ActuatorRefusal

__all__ = ["run_chat_check"]

_THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)
MAX_NEW = {"off": 256, "on": 64}
"""Reply lengths: a thinking-off reply long enough to see it stop; a thinking-on reply only its
opening (a reasoning trace runs to thousands of tokens), for its first token and KL."""


def _strip(text: str) -> str:
    """A reply without its reasoning block (a lone ``</think>`` stays: it is what a collapsed
    model says)."""
    return _THINK_BLOCK.sub("", text).strip()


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
    """The most memory allocated on the device since the last reset, in MiB."""
    if device.type != "cuda":
        return None
    return round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)


@torch.no_grad()
def _answer(
    model: Any,
    tokenizer: Any,
    prompts: list[dict[str, Any]],
    device: torch.device,
    *,
    teacher_logp: list[torch.Tensor] | None,
) -> list[dict[str, Any]]:
    """Greedy replies; with ``teacher_logp`` (the original's log-probabilities over its own
    replies) the KL of this model on those replies too. Without it, returns the original's
    log-probabilities in ``logp``."""
    eos = _eos_ids(model, tokenizer)
    out = []
    for i, p in enumerate(prompts):
        ids = torch.tensor([p["ids"]], device=device)
        gen = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=MAX_NEW[p["mode"]],
            do_sample=False,
            use_cache=True,
            pad_token_id=(
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            ),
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
                model(input_ids=full, use_cache=False, logits_to_keep=n + 1).logits[0, :-1].float()
            )
            row["logp"] = F.log_softmax(logits, -1).to(torch.float16).cpu()
            row["reply_for_kl"] = full[0, ids.shape[1] :].tolist()
        else:
            t_logp = teacher_logp[i]
            if t_logp.shape[0]:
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
    """Run the check on ``conversations`` (each a message list ending in its reply, which is
    dropped: only the prompt is used) and return its report, ``blocks_export`` included.
    ``expected`` is how many conversations the caller's settings asked for: where fewer were held
    out, it is said aloud and written, so a check on a handful of prompts is never mistaken for
    the one the settings describe. ``cost`` holds what the check took (time and peak memory for
    each model)."""
    from transformers import AutoTokenizer

    from actuator.doors.convert import kernels
    from actuator.doors.convert.data import Renderer
    from actuator.doors.convert.niah import _resolve_device, _resolve_dtype
    from actuator.eval.sanity import check_generation_sanity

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
    prompts = []
    for conv in conversations:
        for mode in modes:
            text = renderer.prompt_text(conv, think=mode == "on")
            prompts.append(
                {
                    "mode": mode,
                    "ids": tokenizer.encode(text, add_special_tokens=not renderer.has_template),
                }
            )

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

    def measured(label: str, model: Any, **kwargs: Any) -> list[dict[str, Any]]:
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        rows = _answer(model, tokenizer, prompts, dev, **kwargs)
        cost[label] = {
            "answer_sec": round(time.perf_counter() - t0, 1),
            "peak_vram_mib": _peak_mib(dev),
        }
        return rows

    teacher = _load(base_model, dev, dt)
    base = measured("original", teacher, teacher_logp=None)
    del teacher
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    for p, b in zip(prompts, base):
        p["teacher_reply"] = b["reply_for_kl"]
    print("  [chat] the converted model answers ...", flush=True)
    student = _load(str(converted_model), dev, dt)
    conv_rows = measured("converted", student, teacher_logp=[b.pop("logp") for b in base])
    del student
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    report: dict[str, Any] = {
        "schema_version": 1,
        "modes": {},
        "kernels": kernel_report,
        "conversations": len(conversations),
        "conversations_asked": expected,
        "cost": {**cost, "elapsed_sec": round(time.perf_counter() - started, 1)},
    }
    reasons = []
    for mode in modes:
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
        if 2 * (n - agree) >= n:
            reasons.append(
                f"thinking {mode}: the first reply token differs from the original's on "
                f"{n - agree} of {n} prompts"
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
        report["modes"][mode] = entry
    report["blocks_export"] = bool(reasons)
    report["reasons"] = reasons
    if out_path is not None:
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

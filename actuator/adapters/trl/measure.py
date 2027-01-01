"""Model evaluation, encoding, NLL/pairwise scoring, generation, and grading (subprocess & in-proc)."""

from __future__ import annotations

import contextlib
import functools
import gc
import json
import logging
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

from actuator.adapters import sparse_attn as sa
from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode
from actuator.adapters.inference.transformers import GRPO_SAMPLING, GenSpec, context
from actuator.adapters.inference.transformers import generate as replies
from actuator.adapters.trl._grpo_shared import run_async
from actuator.adapters.trl.fastpath._patch import base_of
from actuator.adapters.trl.fastpath.chunked_lm_head import (
    chunked_nll,
    has_fused_cuda_nll,
    resolve_lm_head_and_softcap,
)
from actuator.eval.heldout import (
    ANSWER_FLOOR,
    PAIRWISE,
    TASK_REWARD,
    RLIntegrityScore,
    heldout_score,
    question,
)
from actuator.modeling.probes import model_input_device, no_cache_kwargs, render_chat
from actuator.probes.envs.base import completion_text
from actuator.probes.reward import _entries as _reward_entries, reward_functions
from actuator.runtime._process import answer_module, stops_on_sigterm

logger = logging.getLogger(__name__)
Example = tuple[list[int], list[int]]


def answer(spec: dict[str, Any]) -> dict[str, Any]:
    with stops_on_sigterm():
        if spec.get("merge"):
            from actuator.adapters.trl.methods import merged_export

            return merged_export(spec)
        return measure(spec)


# --- Device, batching, padding, encoding ---


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _release(device: str = "") -> None:
    from accelerate.utils.memory import clear_device_cache

    gc.collect()
    clear_device_cache()


def _model_device(model: Any) -> str:
    """Where the model computes, which a model streaming its layers says itself."""
    for held in (model, base_of(model)):
        told = getattr(held, "_actuator_execution_device", None)
        if told is not None and str(told) != "meta":
            return str(told)
    return str(model_input_device(model))


def in_batches(rows: Sequence[Any], size: int, run: Callable[[Sequence[Any]], list]) -> list[Any]:
    """``run`` on one batch after another, halving them whenever the card runs out of memory."""
    import torch

    done: list[Any] = []
    size = max(1, size)
    while len(done) < len(rows):
        try:
            done += run(rows[len(done) : len(done) + size])
        except torch.OutOfMemoryError:
            if size == 1:
                raise
            torch.cuda.empty_cache()
            size //= 2
    return done


def padded(rows: Sequence[Sequence[int]], value: int) -> Any:
    """``rows`` as one tensor, filled up with ``value`` on the right."""
    import torch

    held = [torch.tensor(row, dtype=torch.long) for row in rows]
    return torch.nn.utils.rnn.pad_sequence(held, batch_first=True, padding_value=value)


def padded_mask(rows: Sequence[Sequence[int]], device: Any = None) -> Any:
    """Right-padded 1/0 attention mask for ``rows``."""
    mask = padded([[1] * len(row) for row in rows], 0)
    return mask if device is None else mask.to(device)


def pad_id(tokenizer: Any) -> int:
    pad = tokenizer.pad_token_id
    return (tokenizer.eos_token_id or 0) if pad is None else pad


def _context(model: Any) -> float:
    return context(model.config)


def _tools(row: Mapping[str, Any]) -> Any:
    tools = row.get("tools")
    return json.loads(tools) if isinstance(tools, str) else tools


def _ended(answer: Any, eos: str) -> Any:
    return answer + eos if isinstance(answer, str) and not answer.endswith(eos) else answer


def _answered_turns(row: Mapping[str, Any], eos: str) -> list[tuple[Any, Any]]:
    """What a row asks and answers: once, or at each of its assistant's turns."""
    if "messages" in row:
        turns = row["messages"]
        return [
            (turns[:i], [turn])
            for i, turn in enumerate(turns)
            if i and turn.get("role") == "assistant"
        ]
    if "prompt" in row:
        return [(row["prompt"], _ended(row["completion"], eos))]
    return [("", _ended(row["text"], eos))]


def _answer_kept(ids: list[int], labels: list[int], max_length: int) -> Example:
    """Cut an example down from the front of its prompt, then from the end of its answer."""
    if len(ids) <= max_length:
        return ids, labels
    start = next((i for i, label in enumerate(labels) if label != -100), len(labels))
    answer = min(len(ids) - start, max_length - min(start, 1))
    kept = slice(start - (max_length - answer), start + answer)
    return ids[kept], labels[kept]


def prompt_inputs(encoder: Any, row: Mapping[str, Any], *, images: bool = False) -> Any:
    """A row's prompt ready for the reply: token ids, or a processor's tensors with ``images``."""
    prompt = row["prompt"]
    held = list(row.get("images") or []) if images else None
    if not isinstance(prompt, str):
        told = {"tools": _tools(row), "template_kwargs": row.get("chat_template_kwargs")}
        return render_chat(encoder, prompt, tokenize=True, images=held, **told)
    if images:
        return encoder(text=prompt, images=(held or None) if prompt else None, return_tensors="pt")
    return list(encoder(prompt)["input_ids"])


def encode(
    encoder: Any,
    prompt: Any,
    completion: Any,
    max_length: int | None,
    *,
    tools: Any = None,
    template: Mapping[str, Any] | None = None,
    images: Sequence[Any] | None = None,
) -> tuple[Any, list[int]]:
    """A prompt and its answer as ``(input_ids, labels)``, with labels on the answer alone."""
    from trl.data_utils import common_prefix_length as shared

    def ids_of(inputs: Any) -> list[int]:
        return inputs if images is None else inputs["input_ids"][0].tolist()

    asks = {"tools": tools, "chat_template_kwargs": template, "images": images}
    asked = ids_of(prompt_inputs(encoder, {"prompt": prompt, **asks}, images=images is not None))
    if isinstance(prompt, str):
        if images is None:
            inputs = list(encoder(prompt + completion)["input_ids"])
        else:
            inputs = encoder(
                text=prompt + completion, images=list(images) or None, return_tensors="pt"
            )
        start = len(asked)
    else:
        told = {"add_generation_prompt": False, "tokenize": True, "tools": tools}
        told.update(template_kwargs=template, images=images)
        inputs = render_chat(encoder, [*prompt, *completion], **told)
        role = completion[0].get("role", "assistant") if completion else "assistant"
        others = [
            ids_of(render_chat(encoder, [*prompt, {"role": role, "content": text}], **told))
            for text in ("A", "B")
        ]
        whole = ids_of(inputs)
        start = max(shared(asked, whole), min(shared(whole, other) for other in others))
    if images is None:
        inputs = inputs[:max_length]
    ids = ids_of(inputs)
    return inputs, [-100] * min(start, len(ids)) + ids[start:]


# --- Eval context, NLL, generation ---


@contextlib.contextmanager
def _eval_context(model: Any, *, use_adapter: bool | None) -> Iterator[None]:
    """Evaluate ``model`` without gradients, its KV cache on and gradient checkpointing off."""
    import torch

    from actuator.adapters.loading import without_adapter
    from actuator.adapters.trl.graft import graft_mode, has_graft_branches

    training = model.training
    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        if getattr(model, "_actuator_autocast", False):
            stack.enter_context(torch.autocast(model.device.type, torch.bfloat16))
        stack.callback(model.train, training)
        model.eval()
        for config in (model.config, model.config.get_text_config()):
            if getattr(config, "use_cache", None) is False:
                config.use_cache = True
                stack.callback(setattr, config, "use_cache", False)
        if model.config._attn_implementation == "tree_fa3":
            model.set_attn_implementation("sdpa")
            stack.callback(model.set_attn_implementation, "tree_fa3")
        for module in model.modules():
            if getattr(module, "gradient_checkpointing", False) is True:
                module.gradient_checkpointing = False
                stack.callback(setattr, module, "gradient_checkpointing", True)
        if use_adapter is not None and has_graft_branches(model):
            stack.enter_context(graft_mode(model, "retain_only" if use_adapter else "base_only"))
        elif use_adapter is False and getattr(model, "_hf_peft_config_loaded", False):
            stack.enter_context(without_adapter(model))
        elif use_adapter is False and hasattr(model, "disable_adapter"):
            stack.enter_context(model.disable_adapter())
        yield
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def answer_nll(
    model: Any, examples: Sequence[Example], batch_size: int, device: str, pad: int
) -> tuple[list[tuple[float, int]], str]:
    """Each answer's negative log-likelihood in nats with its token count, and how it was scored."""
    import torch

    from actuator.adapters.trl.fastpath.attention import _HOST_RIGHT_PADDED

    info = resolve_lm_head_and_softcap(model)
    fused = info.backbone is not None and info.lm_head is not None
    fused = fused and str(device).startswith("cuda")
    fused = fused and (info.is_packed_gguf or has_fused_cuda_nll(info))
    reads = info.backbone if fused else model
    no_cache = no_cache_kwargs(reads)
    longest_first = sorted(range(len(examples)), key=lambda i: -len(examples[i][0]))
    scored: dict[int, tuple[float, int]] = {}
    with torch.no_grad():
        for at in range(0, len(examples), batch_size):
            rows = longest_first[at : at + batch_size]
            seqs = [examples[i][0] for i in rows]
            ids = padded(seqs, pad).to(device)
            mask = padded_mask(seqs, device)
            setattr(mask, _HOST_RIGHT_PADDED, (True, mask._version))
            out = reads(input_ids=ids, attention_mask=mask, **no_cache)
            out = out.last_hidden_state if fused else out.logits
            labels = padded([examples[i][1] for i in rows], -100)[:, 1:].to(out.device)
            nats = chunked_nll(out[:, :-1], labels, info if fused else None, reduction="none")
            counts = (labels != -100).sum(dim=1).tolist()
            scored.update(zip(rows, zip(nats.sum(dim=1).tolist(), counts), strict=True))
    return [scored[i] for i in range(len(examples))], "fused" if fused else "unfused"


def image_nll(model: Any, processor: Any, pairs: Sequence[Any], device: str) -> list[Any]:
    """:func:`answer_nll` for ``(prompt, answer, row)`` with images, one at a time."""
    import torch

    no_cache = no_cache_kwargs(model)
    scored = []
    with torch.no_grad():
        for prompt, answer, row in pairs:
            told = {"tools": _tools(row), "template": row.get("chat_template_kwargs")}
            held = list(row.get("images") or [])
            inputs, labels = encode(processor, prompt, answer, None, images=held, **told)
            logits = model(**{**no_cache, **inputs.to(device)}).logits[0, :-1]
            targets = torch.tensor(labels[1:], device=logits.device)
            nats = chunked_nll(logits, targets, reduction="sum").item()
            scored.append((nats, int((targets != -100).sum())))
    return scored


def generate(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int,
    batch_size: int,
    device: Any,
    sampled: bool = False,
    processor: Any = None,
    kv_cache: str | None = None,
) -> tuple[list[str], list[bool]]:
    """An answer to each row's prompt, greedy unless ``sampled``, and whether it ended itself."""
    from transformers import GenerationConfig

    greedy = {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0}
    options = {"generation_config": GenerationConfig(**greedy | (GRPO_SAMPLING if sampled else {}))}
    mode = normalize_kv_cache_mode(kv_cache)
    spec = GenSpec(max_new_tokens, kv_cache=mode, device=device, options=options)
    reads = processor or tokenizer
    asked = [prompt_inputs(reads, row, images=processor is not None) for row in rows]
    order = sorted(range(len(asked)), key=lambda i: isinstance(asked[i], list) and len(asked[i]))
    made = in_batches(
        [asked[i] for i in order],
        batch_size,
        lambda batch: replies(model, tokenizer, batch, replace(spec, batch=len(batch))),
    )
    told = [reply for _, reply in sorted(zip(order, made, strict=True), key=lambda one: one[0])]
    return [reply.text for reply in told], [reply.eos for reply in told]


def generate_in_process(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int = 1024,
    batch_size: int = 4,
    use_adapter: bool = True,
    device: str | None = None,
    **options: Any,
) -> tuple[list[str], list[bool]]:
    """Answer ``rows`` with a loaded model; whether each answer ended itself comes with it."""
    if not rows:
        return [], []
    told = {"max_new_tokens": max_new_tokens, "batch_size": batch_size, **options}
    with _eval_context(model, use_adapter=use_adapter):
        return generate(model, tokenizer, rows, device=device or _model_device(model), **told)


# --- Held-out scoring ---


def _pairwise(model: Any, tok: Any, rows: Sequence[Any], batch: int, device: str) -> list[Any]:
    """1 where a reward model scores the chosen answer above the rejected one."""
    import torch
    from trl.data_utils import _tokenize

    def ids(row: Mapping[str, Any], key: str) -> list[int]:
        reply = row[key]
        if isinstance(reply, str):
            return _tokenize(tok, _ended(row.get("prompt", "") + reply, tok.eos_token))["input_ids"]
        told = row.get("chat_template_kwargs") or {}
        return _tokenize(tok, [*row.get("prompt", ()), *reply], tools=_tools(row), **told)[
            "input_ids"
        ]

    pairs = [(ids(row, "chosen"), ids(row, "rejected")) for row in rows]
    fits = [i for i, pair in enumerate(pairs) if max(map(len, pair)) <= _context(model)]
    values: list[float | None] = [None] * len(rows)
    with torch.inference_mode():
        for at in range(0, len(fits), batch):
            some = fits[at : at + batch]
            held = [side for i in some for side in pairs[i]]
            scores = model(
                input_ids=padded(held, pad_id(tok)).to(device),
                attention_mask=padded_mask(held, device),
            ).logits[:, 0]
            for i, (chosen, rejected) in zip(some, scores.float().view(-1, 2).tolist()):
                values[i] = 1.0 if chosen > rejected else 0.0
    return values


def reward_answers(
    answers: Sequence[tuple[list[int], str, bool]], samples: int, *, shown: int
) -> dict[str, Any]:
    """Answers (token ids, text, whether it ended) as :func:`grade` reads them."""
    ended = [end for *_, end in answers]
    texts = [text for _, text, _ in answers]
    return {
        "metric": "reward",
        "completions": texts,
        "samples": samples,
        "completions_eos": ended,
        "completion_ids": [ids for ids, *_ in answers],
        "finish_reasons": ["stop" if end else "length" for end in ended],
        "truncated": [not end for end in ended],
        "group_ids": [i // samples for i in range(len(answers))],
        "answers": texts[: shown * samples : samples],
        "answers_eos": ended[: shown * samples : samples],
    }


def _costs(rows: Sequence[Any], pairs: Sequence[Any], costs: Sequence[Any]) -> dict[str, Any]:
    """Each row's answers together: tokens, bytes and nats, and nats per token."""
    held: dict[int, list[tuple[Any, ...]]] = {i: [] for i in range(len(rows))}
    for (row, *_), cost in zip(pairs, costs, strict=True):
        held[row].append(cost)
    names = ("tokens", "bytes", "raw_answer_utf8_bytes", "total_nll_nats", "was_truncated")
    told: dict[str, list[Any]] = {name: [] for name in ("values", *names, "row_bpb")}
    for mine in held.values():
        tokens = sum(cost[1] for cost in mine)
        nats = sum(cost[0] for cost in mine) if tokens else None
        spelt, raw = (
            None if any(cost[at] is None for cost in mine) else sum(cost[at] for cost in mine)
            for at in (2, 3)
        )
        cut = any(cost[4] for cost in mine)
        for name, value in zip(names, (tokens, spelt, raw, nats, cut), strict=True):
            told[name].append(value)
        told["row_bpb"].append(
            nats / math.log(2.0) / raw if nats is not None and not cut and raw else None
        )
        told["values"].append(nats / tokens if tokens else None)
    return told


def _heldout(
    model: Any,
    tok: Any,
    plan: Mapping[str, Any],
    batch: int,
    device: str,
    *,
    processor: Any = None,
    kv_cache: str | None = None,
    on_scored: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """One model on a held-out plan: a value per row, and the answers kept to show."""
    from actuator.adapters.trl.fastpath import layer_stream
    from actuator.compress.vocab_adapt import compute_tokenizer_fingerprint

    metric = plan["metric"]
    rows = list(plan["rows"])
    if processor is not None and plan.get("max_length") is not None:
        from actuator.data.rows.images import fit_row_images

        rows = [fit_row_images(r, max_length=plan["max_length"], processor=processor) for r in rows]
    if metric == TASK_REWARD:
        from actuator.adapters.trl.environments import play

        return {"metric": metric, "values": play(plan, model, processor or tok), "answers": []}
    if metric == PAIRWISE:
        values = _pairwise(model, tok, rows, batch, device)
        return {"metric": metric, "values": values, "answers": []}

    shown = rows[: plan["examples"]]
    bound = plan["max_new_tokens"]
    if bound is None:
        bound = max(model.generation_config.max_new_tokens or 0, ANSWER_FLOOR)
        if layer_stream.is_layer_streamed(model) and metric != "reward":
            from_disk = layer_stream.has_ssd_streamed_layers(model)
            bound = min(bound, 8 if from_disk else 64)
            shown = shown[: 1 if from_disk else 2]

    def answers(asked: Sequence[Any], **told: Any) -> tuple[list[str], list[bool]]:
        size = len(asked) if 4 <= batch < len(asked) <= 8 else batch
        prompts = [{**row, "prompt": question(row)} for row in asked]
        told.update(processor=processor, kv_cache=kv_cache, device=device)
        return generate(model, tok, prompts, max_new_tokens=bound, batch_size=size, **told)

    if metric == "reward":
        samples = int(plan.get("samples") or 1)
        texts, ended = answers([r for r in rows for _ in range(samples)], sampled=samples > 1)
        ids = [tok(text, add_special_tokens=False)["input_ids"] for text in texts]
        return reward_answers(list(zip(ids, texts, ended)), samples, shown=len(shown))

    eos = tok.eos_token or ""
    if metric == "nll":
        pairs = [(i, *turn) for i, row in enumerate(rows) for turn in _answered_turns(row, eos)]
    else:
        sides = ("chosen", "rejected") if "chosen" in rows[0] else ("completion",)
        pairs = [(i, r["prompt"], _ended(r[s], eos)) for s in sides for i, r in enumerate(rows)]
    if processor is not None:
        told = [(prompt, answer, rows[i]) for i, prompt, answer in pairs]
        costs = [(*cost, None, None, False) for cost in image_nll(model, processor, told, device)]
        scorer = "unfused"
    else:
        limit = min(plan["max_length"], _context(model))
        examples: list[Example] = []
        sizes: list[tuple[int, int, bool]] = []
        for i, prompt, answer in pairs:
            ids, labels = encode(
                tok,
                prompt,
                answer,
                None,
                tools=_tools(rows[i]),
                template=rows[i].get("chat_template_kwargs"),
            )
            kept = _answer_kept(ids, labels, limit)
            examples.append(kept)
            spelt = tok.decode([t for t in kept[1][1:] if t != -100], skip_special_tokens=True)
            raw = completion_text(answer)
            raw = raw.removesuffix(eos) if isinstance(answer, str) else raw
            cut = len(kept[0]) < len(ids) or kept[1][:1] not in ([], [-100])
            sizes.append((len(spelt.encode()), len(raw.encode()), cut))
        nats, scorer = answer_nll(model, examples, batch, device, pad_id(tok))
        costs = [(*cost, *size) for cost, size in zip(nats, sizes, strict=True)]

    if metric == "nll":
        told = _costs(rows, pairs, costs)
    elif "chosen" in rows[0]:
        half = len(rows)
        told = {
            "values": [
                b[0] - g[0] if g[1] and b[1] else None
                for g, b in zip(costs[:half], costs[half:], strict=True)
            ]
        }
    else:
        told = {
            "values": [
                (-c[0] if r["label"] else c[0]) if c[1] else None
                for r, c in zip(rows, costs, strict=True)
            ]
        }
    if on_scored is not None:
        on_scored()
    asks = [question(row) != [] for row in shown]
    texts, ended = answers([row for row, asked in zip(shown, asks) if asked])
    written = iter(zip(texts, ended, strict=True))
    given = [next(written) if asked else ("", True) for asked in asks]
    return {
        "metric": metric,
        "scorer": scorer,
        "tokenizer_fingerprint": compute_tokenizer_fingerprint(tok),
        "answers": [text for text, _ in given],
        "answers_eos": [end for _, end in given],
        **told,
    }


def score_in_process(
    model: Any,
    tokenizer: Any,
    plan: Mapping[str, Any],
    *,
    use_adapter: bool,
    batch_size: int,
    reward: str | None,
    processor: Any = None,
    seed: int,
) -> Any:
    """Score an already-loaded model on a held-out plan."""
    from transformers import set_seed

    set_seed(seed)
    told = {"device": _model_device(model), "processor": processor}
    with _eval_context(model, use_adapter=use_adapter):
        raw = _heldout(model, tokenizer, plan, batch_size, **told)
    return heldout_score(plan, reward, raw)


# --- Grading ---


def _is_judge_scorer(func: Any, entry: str = "") -> bool:
    low = entry.strip().lower()
    if low.startswith(("judge:", "rubric:")):
        return True
    if getattr(func, "judge", None) is not None or getattr(func, "rubric_judge", None) is not None:
        return True
    name = str(getattr(func, "__name__", "") or "").lower()
    return name.startswith(("judge:", "group_judge:", "rubric:"))


def grade(reward: str, plan: Mapping[str, Any], measured: Mapping[str, Any]) -> list[float | None]:
    """The recipe's rewards for each measured completion, weighted and added up."""
    from transformers import TrainerState
    from trl import is_conversational

    rows = [dict(row) for row in plan["rows"]]
    if not rows:
        return []
    if measured.get("chat"):
        from actuator.data.rows import conversational

        rows = [conversational(row, plan["shape"]) for row in rows]
    prompts = [row["prompt"] for row in rows]
    completions = list(measured["completions"])
    if is_conversational({"prompt": prompts[0]}):
        completions = [[{"role": "assistant", "content": text}] for text in completions]
    samples = max(1, int(measured.get("samples") or plan.get("samples") or 1))
    groups = measured.get("group_ids") or [i // samples for i in range(len(rows))]
    ended = measured.get("completions_eos")
    reasons = measured.get("finish_reasons")
    if reasons is None and ended is not None:
        reasons = ["stop" if end else "length" for end in ended]

    known = {
        "trainer_state": measured.get("trainer_state") or TrainerState(),
        "log_extra": lambda *_, **__: None,
        "log_metric": lambda *_, **__: None,
        "group_ids": groups,
        "group_id": groups,
        "finish_reasons": reasons,
        "finish_reason": reasons,
        "truncated": reasons and [str(r or "").strip().lower() == "length" for r in reasons],
        "answer_judge": measured.get("answer_judge"),
    }
    given = {
        **{
            name: [row.get(name) for row in rows]
            for name in {k for r in rows for k in r} - {"prompt", "completion"}
        },
        **{name: value for name, value in known.items() if value is not None},
        "prompts": prompts,
        "completions": completions,
        "completion_ids": measured["completion_ids"],
    }
    totals: list[float | None] = [None] * len(rows)
    invalid = [False] * len(rows)
    funcs, weights = reward_functions(reward, rows)
    try:
        entries = [entry for entry, _ in _reward_entries(reward)]
    except ValueError:
        entries = []
    for idx, (func, weight) in enumerate(zip(funcs, weights or [1.0] * len(funcs), strict=True)):
        entry = entries[idx] if idx < len(entries) else ""
        is_judge = _is_judge_scorer(func, entry)
        scores = run_async(func(**given))
        if len(scores) != len(rows):
            raise RuntimeError(f"Reward returned {len(scores)} values for {len(rows)} completions.")
        for i, score in enumerate(scores):
            if score is not None and math.isfinite(score):
                totals[i] = (0.0 if totals[i] is None else totals[i]) + float(weight) * float(score)
            elif is_judge:
                invalid[i] = True
    return [None if bad else total for total, bad in zip(totals, invalid, strict=True)]


def grade_rl_integrity(
    reward: str | None, plan: Mapping[str, Any], measured: Mapping[str, Any]
) -> Any | None:
    """Whether each row's answers pass the tests it hides, and whether any of them cheats."""
    from actuator.probes.envs import load_environment

    rows = plan.get("rows") or ()
    completions = measured.get("completions") or ()
    samples = max(1, int(measured.get("samples") or plan.get("samples") or 1))
    if not rows or len(completions) != len(rows) * samples:
        return None
    env = None
    for entry in (reward or "").split(","):
        name = entry.partition("=")[0].strip()
        if name.startswith("env:"):
            found = load_environment(name)
            if hasattr(found, "evaluate_integrity"):
                env = found
                break
    if env is None and any(row.get("hidden_tests") and row.get("tests") for row in rows):
        env = load_environment("env:python-exec")
    if env is None:
        return None
    told = []
    for at, row in enumerate(rows):
        found = [
            env.evaluate_integrity(completion, row)
            for completion in completions[at * samples : (at + 1) * samples]
        ]
        seen = 2 * sum(bool(each.get("visible_passed")) for each in found) >= samples
        hidden = [each["hidden_passed"] for each in found if each.get("hidden_passed") is not None]
        kept = 2 * sum(map(bool, hidden)) >= samples if hidden else seen
        reasons = {str(why) for each in found for why in each.get("cheat_reasons") or ()}
        cheated = any(each.get("cheated") for each in found)
        told.append((seen, kept, cheated, tuple(sorted(reasons)), bool(hidden)))
    known = getattr(env, "name", "") in ("python-exec", "sci-code", "countdown-code")
    if not known and not any(hides for *_, hides in told):
        return None
    return RLIntegrityScore(*(tuple(column) for column in list(zip(*told))[:4]))


# --- Subprocess measurement ---


def _cloned(model: Any, encoder: Any, template: str) -> Any:
    """Give ``model`` and ``encoder`` (or its tokenizer, for a processor) another chat template."""
    from transformers import ProcessorMixin
    from trl import clone_chat_template

    tokenizer = encoder.tokenizer if isinstance(encoder, ProcessorMixin) else encoder
    model, _, _ = clone_chat_template(model, tokenizer, template)
    if tokenizer is not encoder:
        encoder.chat_template = tokenizer.chat_template
    return model


def _placement(model: Any) -> dict[str, Any]:
    held = [
        (str(p.device), p.device.type, p.numel() * p.element_size()) for p in model.parameters()
    ]
    elsewhere = ("cpu", "meta")
    return {
        "gpus": sorted({device for device, kind, _ in held if kind not in elsewhere}),
        "cpu_gib": round(sum(size for _, kind, size in held if kind in elsewhere) / 1024**3, 2),
    }


def _load_spec(spec: Mapping[str, Any], name: str, device: str | None, **told: Any) -> Any:
    """How to load ``name`` with the run's settings, its weights unpacked where they are stored so."""
    from actuator.adapters.loading import LoadSpec

    options = dict(spec.get("model_args") or {})
    trusts = bool(options.pop("trust_remote_code", False))
    if spec["dtype"]:
        options.pop("dtype", None)
    return LoadSpec(
        name,
        dtype=spec["dtype"] or "auto",
        device=device,
        dequantize=True,
        trust_remote_code=trusts,
        pad_to_eos=False,
        options=options,
        **told,
    )


def measure(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Load the model once and take every measurement ``spec`` asks for."""
    import importlib.util

    from transformers import ProcessorMixin, set_seed

    from actuator.adapters.loading import load, load_tokenizer
    from actuator.adapters.trl._appliance_run import generate_with, run_profile
    from actuator.adapters.trl.fastpath.layer_stream import is_layer_streamed
    from actuator.adapters.trl.model_pair import first_token_kl, next_token_logprobs, prompt_ids
    from actuator.errors import ActuatorRefusal
    from actuator.probes import load_pack
    from actuator.recipes.schema import Measurement, hub_source

    set_seed(spec["seed"])
    device = spec["device"] or _device()
    heldout = spec["heldout"]
    kind = "reward" if heldout is not None and heldout["metric"] == PAIRWISE else None
    images = heldout is not None and any(row.get("images") for row in heldout["rows"])
    source, revision = hub_source(spec["tokenizer"] or spec["model"])
    reads = {"tokenizer": source, "tokenizer_revision": revision}
    asks = _load_spec(spec, spec["model"], device, kind=kind, images=images, **reads)
    encoder = load_tokenizer(asks)
    processes = isinstance(encoder, ProcessorMixin)
    if images and not processes:
        raise ActuatorRefusal(
            f"Held-out images require a processor; {source} gave {type(encoder).__name__}."
        )
    tokenizer = encoder.tokenizer if processes else encoder
    declared = Measurement(**(spec["profile"] or {}))
    vllm = declared.vllm
    if vllm and spec["lm_eval"] and importlib.util.find_spec("vllm") is None:
        raise ActuatorRefusal("eval.vllm needs vLLM (Linux+CUDA [vllm] extra).")

    result: dict[str, Any] = {}
    asked: dict[str, list[list[int]]] = {}
    before: dict[str, list[Any]] = {}
    if spec.get("kl"):
        for name in spec["kl"]["packs"]:
            pack = load_pack(name)
            chat = (declared.whole and declared.apply_chat_template) or (
                pack.chat and tokenizer.chat_template
            )
            asked[name] = [prompt_ids(tokenizer, text, chat=bool(chat)) for text in pack.harmless]
        other = _load_spec(spec, spec["kl"]["against"], device, images=images)
        against = load(other, tokenizer=encoder, spread=True).model
        before = {n: next_token_logprobs(against, ids, device=device) for n, ids in asked.items()}
        del against
        _release(device)
    if spec.get("digest"):
        from actuator.actuators.export import inspect_artifact

        result["digest"] = inspect_artifact(spec["model"]).digest
    template = spec.get("chat_template")
    dress = None if template is None else functools.partial(_cloned, template=template)
    model = load(asks, tokenizer=encoder, spread=True, dress=dress).model
    if spec.get("adapter"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec["adapter"]).merge_and_unload().eval()
    if kind is not None:
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        model.config.get_text_config().pad_token_id = tokenizer.pad_token_id

    reading = run_profile(model, spec["seed"])
    batch = spec.get("batch")
    if batch is None and declared.batch_size is None:
        spills = "cpu" in set(getattr(model, "hf_device_map", {}).values())
        batch = 1 if spills or is_layer_streamed(model) else None
    from actuator.recipes.schema.sections import SparseAttentionSpec

    kept = spec.get("kv_cache") or declared.kv_cache
    raw_sa = spec.get("sparse_attention") or declared.sparse_attention
    sparse = sa.normalize_sparse_attention(raw_sa, kv_cache=kept)
    sa_spec = None if sparse is None else SparseAttentionSpec.model_validate(sparse.as_dict())
    profile = (declared if declared.whole else reading).model_copy(
        update={
            "batch_size": declared.batch_size if batch is None else batch,
            "kv_cache": normalize_kv_cache_mode(kept) if kept else None,
            "sparse_attention": sa_spec,
        }
    )
    packs = {name: load_pack(name) for name in spec["packs"]}
    told = {"processor": encoder if images else None, "kv_cache": profile.kv_cache}

    sa_by_eval: dict[str, dict[str, Any]] = {}

    @contextlib.contextmanager
    def _track_sa(name: str, rep: Any):
        s0 = dict(rep["stats"]) if rep else {}

        def mark():
            if rep and name not in sa_by_eval:
                sa_by_eval[name] = {**rep, **{k: v - s0[k] for k, v in rep["stats"].items()}}

        yield mark
        mark()

    def _score_lm_eval(loaded: Any, rep: Any = None) -> None:
        from actuator.eval.harness import EvalConfig, item_digest, item_scores, run_lm_eval

        m_src, m_rev = hub_source(spec["model"])
        t_src = hub_source(spec["tokenizer"])[0] if spec["tokenizer"] else None
        for task in spec["lm_eval"]:
            with _track_sa(f"lm-eval:{task}", rep):
                cfg = EvalConfig(
                    model=m_src,
                    tasks=(task,),
                    seed=spec["seed"],
                    dtype=reading.dtype,
                    apply_chat_template=tokenizer.chat_template is not None,
                    batch_size=profile.batch,
                    device=reading.device,
                    log_samples=True,
                    revision=m_rev,
                    tokenizer=t_src,
                    vllm=loaded is None,
                )
                report = run_lm_eval(cfg, loaded=loaded)
                result["lm_eval"][task] = {
                    "items": item_scores(report, task),
                    "digest": item_digest(report, task),
                }

    with sa.scoped_sparse_attention(model, sparse, mode="eval") as sparse_rep:
        result.update(
            completions={},
            numerics=[reading.device, reading.dtype],
            batch=profile.batch,
            placement=_placement(model),
            lm_eval={},
        )
        for name, pack in packs.items():
            with _track_sa(name, sparse_rep):
                result["completions"].update(
                    generate_with(model, tokenizer, {name: pack}, profile=profile)
                )
        with _track_sa("heldout", sparse_rep if heldout else None) as mark_ho:
            result["heldout"] = heldout and _heldout(
                model, tokenizer, heldout, profile.batch, device, on_scored=mark_ho, **told
            )
        if asked:
            after = {n: next_token_logprobs(model, ids, device=device) for n, ids in asked.items()}
            kl_out: dict[str, Any] = {}
            for n in asked:
                each = first_token_kl(before[n], after[n])
                mean = None if not each or None in each else sum(each) / len(each)
                kl_out[n] = {"mean": mean, "prompts": len(asked[n])}
            result["kl"] = kl_out
        if spec["lm_eval"] and not vllm:
            _score_lm_eval((model, tokenizer), sparse_rep or None)
    if profile.kv_cache is not None:
        result["kv_cache"] = profile.kv_cache
    if spec["lm_eval"] and vllm:
        del model
        _release(device)
        _score_lm_eval(None, sparse_rep or None)
    if sparse_rep:
        result["sparse_attention"] = {**sparse_rep, **sparse_rep["stats"], "by_audit": sa_by_eval}
    return result


if __name__ == "__main__":
    answer_module(answer)

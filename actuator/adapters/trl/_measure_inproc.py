"""Held-out evaluation scoring, reward/RL-integrity grading, and in-process evaluation."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.adapters.trl._measure_nll import (
    _answer_kept,
    _context,
    _encode_images,
    _fused_completion_nll,
    _greedy_detailed,
    _image_nll,
    _tools,
    completion_nll,
    encode,
)

logger = logging.getLogger(__name__)


def _ended(answer: Any, eos: str) -> Any:
    """Append EOS to plain-text answers if missing (matches TRL ``add_eos``)."""
    return answer + eos if isinstance(answer, str) and not answer.endswith(eos) else answer


def _text_from_answer_obj(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Sequence):
        return "\n".join(
            str(t.get("content", "")) if isinstance(t, Mapping) else str(t) for t in obj
        )
    return str(obj or "")


def _raw_answer_utf8_bytes(answer: Any, row: Mapping[str, Any]) -> int:
    """Exact UTF-8 byte length of the raw reference answer text (never decoded token text)."""
    if "messages" in row:
        return len(_text_from_answer_obj(answer).encode("utf-8"))
    if "prompt" in row and "completion" in row:
        return len(_text_from_answer_obj(row["completion"]).encode("utf-8"))
    return len(str(row.get("text", "")).encode("utf-8"))


def _answered_turns(row: Mapping[str, Any], eos: str) -> list[tuple[Any, Any]]:
    """Return ``(prompt, answer)`` pairs scored for NLL in one row."""
    if "messages" in row:
        turns = row["messages"]
        return [(turns[:i], [t]) for i, t in enumerate(turns) if i and t.get("role") == "assistant"]
    if "prompt" in row:
        return [(row["prompt"], _ended(row["completion"], eos))]
    return [("", _ended(row["text"], eos))]


def _scored_bytes(tokenizer: Any, labels: Sequence[int]) -> int:
    """UTF-8 bytes of scored completion tokens (``labels[1:] != -100``), excluding special tokens."""
    scored = [token for token in labels[1:] if token != -100]
    return len(
        (tokenizer.decode(scored, skip_special_tokens=True) if scored else "").encode("utf-8")
    )


def _pairwise(
    model: Any, tokenizer: Any, rows: Sequence[Mapping[str, Any]], batch: int, device: str
) -> list[float | None]:
    """Score preference rows using a sequence-classifier reward model."""
    import torch
    from trl.data_utils import _tokenize

    def _ids(row: Mapping[str, Any], answer: str) -> list[int]:
        prompt = row.get("prompt", "" if isinstance(row[answer], str) else [])
        reply = row[answer]
        if isinstance(reply, str):
            return _tokenize(tokenizer, _ended(prompt + reply, tokenizer.eos_token))["input_ids"]
        return _tokenize(
            tokenizer,
            [*prompt, *reply],
            tools=_tools(row),
            **(row.get("chat_template_kwargs") or {}),
        )["input_ids"]

    sequences = [_ids(row, key) for row in rows for key in ("chosen", "rejected")]
    fits = [max(map(len, pair)) <= _context(model) for pair in zip(sequences[::2], sequences[1::2])]
    sequences = [seq for at, seq in enumerate(sequences) if fits[at // 2]]
    scores: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(sequences), 2 * batch):
            padded = tokenizer.pad(
                {"input_ids": sequences[start : start + 2 * batch]},
                padding=True,
                padding_side="right",
                return_tensors="pt",
            ).to(device)
            scores += model(**padded).logits[:, 0].float().tolist()
    won = (1.0 if chosen > rejected else 0.0 for chosen, rejected in zip(scores[::2], scores[1::2]))
    return [next(won) if fit else None for fit in fits]


def _heldout_generate(
    model: Any,
    tokenizer: Any,
    asked: Sequence[Mapping[str, Any]],
    *,
    bound: int,
    batch: int,
    device: str,
    sampled: bool = False,
    processor: Any = None,
    kv_cache: str | None = None,
) -> tuple[list[str], list[bool]]:
    import torch

    from actuator.eval.heldout import question

    prompts = [
        {
            "prompt": question(r),
            "tools": r.get("tools"),
            "chat_template_kwargs": r.get("chat_template_kwargs"),
            "images": r.get("images"),
        }
        for r in asked
    ]
    if not prompts:
        return [], []
    gen_batch = (
        len(prompts)
        if processor is None and not sampled and batch >= 4 and batch < len(prompts) <= 8
        else batch
    )
    try:
        texts, eos_flags, _ = _greedy_detailed(
            model,
            tokenizer,
            prompts,
            max_new_tokens=bound,
            batch_size=gen_batch,
            device=device,
            sampled=sampled,
            processor=processor,
            kv_cache=kv_cache,
        )
    except torch.cuda.OutOfMemoryError:
        if gen_batch <= batch:
            raise
        torch.cuda.empty_cache()
        texts, eos_flags, _ = _greedy_detailed(
            model,
            tokenizer,
            prompts,
            max_new_tokens=bound,
            batch_size=batch,
            device=device,
            sampled=sampled,
            processor=processor,
            kv_cache=kv_cache,
        )
    return texts, eos_flags


def _heldout_score_pairs(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[tuple[Any, Any, Mapping[str, Any]]],
    *,
    max_length: int,
    batch: int,
    device: str,
    pad: int,
    processor: Any = None,
    spell: bool = False,
) -> tuple[list[tuple[float, int]], str, list[int | None], list[int | None], list[bool]]:
    spelt: list[int | None] = []
    raw_bytes_list: list[int | None] = []
    trunc_list: list[bool] = []
    if processor is not None:
        if spell:
            spelt = [None] * len(pairs)
            raw_bytes_list = [None] * len(pairs)
            trunc_list = [False] * len(pairs)
        encoded = (
            _encode_images(
                processor,
                p,
                a,
                row.get("images") or [],
                tools=_tools(row),
                template=row.get("chat_template_kwargs"),
            )
            for p, a, row in pairs
        )
        return (
            [(-nll_sum, tokens) for nll_sum, tokens in _image_nll(model, encoded, device)],
            "unfused",
            spelt,
            raw_bytes_list,
            trunc_list,
        )

    limit = min(max_length, _context(model))
    examples: list[tuple[list[int], list[int]]] = []
    for prompt, answer, row in pairs:
        full_ids, full_labels = encode(
            tokenizer,
            prompt,
            answer,
            None,
            tools=_tools(row),
            template=row.get("chat_template_kwargs"),
        )
        kept_ids, kept_labels = _answer_kept(full_ids, full_labels, limit)
        examples.append((kept_ids, kept_labels))
        if spell:
            spelt.append(_scored_bytes(tokenizer, kept_labels))
            raw_bytes_list.append(_raw_answer_utf8_bytes(answer, row))
            trunc_list.append(
                len(kept_ids) < len(full_ids) or bool(kept_labels and kept_labels[0] != -100)
            )

    scored = _fused_completion_nll(model, examples, batch, device, pad)
    scorer = "unfused" if scored is None else "fused"
    if scored is None:
        scored, _ = completion_nll(model, examples, batch, device, pad)
    return (
        [(-nll_sum, tokens) for nll_sum, tokens in scored],
        scorer,
        spelt,
        raw_bytes_list,
        trunc_list,
    )


def _aggregate_nll_rows(
    turns: list[list[tuple[Any, Any, Mapping[str, Any]]]],
    flat: list[tuple[float, int]],
    spelt: list[int | None],
    raw_bytes_list: list[int | None],
    trunc_list: list[bool],
) -> tuple[list[float | None], dict[str, list[Any]]]:
    values: list[float | None] = []
    counted: dict[str, list[Any]] = {
        "tokens": [],
        "bytes": [],
        "raw_answer_utf8_bytes": [],
        "total_nll_nats": [],
        "was_truncated": [],
        "row_bpb": [],
    }
    ln2 = math.log(2.0)
    pos = 0
    for pairs in turns:
        end = pos + len(pairs)
        mine = flat[pos:end]
        spelt_here = spelt[pos:end]
        raw_here = raw_bytes_list[pos:end]
        trunc_here = trunc_list[pos:end]
        pos = end
        tokens = sum(count for _, count in mine)
        total_nll = -sum(logp for logp, _ in mine) if tokens else None
        values.append(total_nll / tokens if tokens and total_nll is not None else None)
        was_trunc = any(trunc_here)
        raw_b = (
            None
            if (not raw_here or None in raw_here)
            else sum(n for n in raw_here if n is not None)
        )
        if total_nll is not None and not was_trunc and raw_b is not None and raw_b > 0:
            row_bpb: float | None = (
                (total_nll / ln2) / raw_b if math.isfinite(total_nll) else float(total_nll)
            )
        else:
            row_bpb = None
        counted["tokens"].append(tokens)
        counted["bytes"].append(
            None if None in spelt_here else sum(n for n in spelt_here if n is not None)
        )
        counted["raw_answer_utf8_bytes"].append(raw_b)
        counted["total_nll_nats"].append(total_nll)
        counted["was_truncated"].append(was_trunc)
        counted["row_bpb"].append(row_bpb)
    return values, counted


def _heldout(
    model: Any,
    tokenizer: Any,
    plan: Mapping[str, Any],
    batch: int,
    device: str,
    *,
    processor: Any = None,
    kv_cache: str | None = None,
) -> dict[str, Any]:
    """Score one model on a held-out evaluation plan (NLL, margin, pairwise, reward, or task_reward)."""
    from actuator.adapters.trl.fastpath.layer_stream import (
        has_ssd_streamed_layers,
        is_layer_streamed,
    )
    from actuator.compress.vocab_adapt import compute_tokenizer_fingerprint
    from actuator.eval.heldout import ANSWER_FLOOR, PAIRWISE, TASK_REWARD, question

    metric = plan["metric"]
    if metric == TASK_REWARD:
        from actuator.adapters.trl.environments import play

        return {
            "metric": TASK_REWARD,
            "values": play(plan, model, processor or tokenizer),
            "answers": [],
        }
    rows = list(plan["rows"])
    if metric == PAIRWISE:
        return {
            "metric": metric,
            "values": _pairwise(model, tokenizer, rows, batch, device),
            "answers": [],
        }

    eos = tokenizer.eos_token or ""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    pad = 0 if pad is None else pad
    bound = plan["max_new_tokens"]
    shown = rows[: plan["examples"]]
    if bound is None:
        bound = max(
            getattr(getattr(model, "generation_config", None), "max_new_tokens", None) or 0,
            ANSWER_FLOOR,
        )
        if is_layer_streamed(model) and metric in ("nll", "margin"):
            bound = min(bound, 8 if has_ssd_streamed_layers(model) else 64)
            shown = shown[: min(len(shown), 1 if has_ssd_streamed_layers(model) else 2)]

    if metric == "reward":
        samples = int(plan.get("samples") or 1)
        completions, eos_flags = _heldout_generate(
            model,
            tokenizer,
            [r for r in rows for _ in range(samples)],
            bound=bound,
            batch=batch,
            device=device,
            sampled=samples > 1,
            processor=processor,
            kv_cache=kv_cache,
        )
        return {
            "metric": metric,
            "completions": completions,
            "completion_ids": [
                tokenizer(t, add_special_tokens=False)["input_ids"] for t in completions
            ],
            "completions_eos": list(eos_flags),
            "finish_reasons": ["stop" if s else "length" for s in eos_flags],
            "truncated": [not s for s in eos_flags],
            "group_ids": [i for i in range(len(rows)) for _ in range(samples)],
            "answers": completions[: len(shown) * samples : samples],
            "answers_eos": eos_flags[: len(shown) * samples : samples],
            "samples": samples,
        }

    counted: dict[str, list[Any]] = {}
    if metric == "nll":
        turns = [[(p, a, row) for p, a in _answered_turns(row, eos)] for row in rows]
        flat, scorer, spelt, raw_b, trunc = _heldout_score_pairs(
            model,
            tokenizer,
            [pair for pairs in turns for pair in pairs],
            max_length=plan["max_length"],
            batch=batch,
            device=device,
            pad=pad,
            processor=processor,
            spell=True,
        )
        values, counted = _aggregate_nll_rows(turns, flat, spelt, raw_b, trunc)
    elif "chosen" in rows[0]:
        pairs = [
            *[(r["prompt"], _ended(r["chosen"], eos), r) for r in rows],
            *[(r["prompt"], _ended(r["rejected"], eos), r) for r in rows],
        ]
        both, scorer, _, _, _ = _heldout_score_pairs(
            model,
            tokenizer,
            pairs,
            max_length=plan["max_length"],
            batch=batch,
            device=device,
            pad=pad,
            processor=processor,
        )
        mid = len(rows)
        values = [
            g - b if gt and bt else None
            for (g, gt), (b, bt) in zip(both[:mid], both[mid:], strict=True)
        ]
    else:
        answered, scorer, _, _, _ = _heldout_score_pairs(
            model,
            tokenizer,
            [(r["prompt"], _ended(r["completion"], eos), r) for r in rows],
            max_length=plan["max_length"],
            batch=batch,
            device=device,
            pad=pad,
            processor=processor,
        )
        values = [
            (lp if r["label"] else -lp) if tok else None
            for (lp, tok), r in zip(answered, rows, strict=True)
        ]

    gen_texts, gen_eos = _heldout_generate(
        model,
        tokenizer,
        [r for r in shown if question(r) != []],
        bound=bound,
        batch=batch,
        device=device,
        processor=processor,
        kv_cache=kv_cache,
    )
    answers_iter = iter(gen_texts)
    eos_iter = iter(gen_eos)
    answers = []
    answers_eos = []
    for row in shown:
        if question(row) != []:
            answers.append(next(answers_iter))
            answers_eos.append(next(eos_iter))
        else:
            answers.append("")
            answers_eos.append(True)

    try:
        tok_fp: str | None = compute_tokenizer_fingerprint(tokenizer)
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        logger.debug("Skipping tokenizer fingerprint: %s", exc)
        tok_fp = None
    return {
        "metric": metric,
        "values": values,
        "answers": answers,
        "answers_eos": answers_eos,
        "scorer": scorer,
        "tokenizer_fingerprint": tok_fp,
        **counted,
    }


def grade(
    reward: str,
    plan: Mapping[str, Any],
    measured: Mapping[str, Any],
    *,
    nan_on_unscored: bool = False,
) -> list[float]:
    """Grade measured completions using the recipe's reward functions as TRL GRPO calls them."""
    from transformers import TrainerState
    from trl import is_conversational

    from actuator.probes.reward import reward_functions

    rows = [dict(row) for row in plan["rows"]]
    if not rows:
        return []
    if measured.get("chat"):
        from actuator.data.rows import conversational

        rows = [conversational(row, plan["shape"]) for row in rows]
    funcs, weights = reward_functions(reward, rows)
    prompts = [row["prompt"] for row in rows]
    completions: list[Any] = list(measured["completions"])
    if is_conversational({"prompt": prompts[0]}):
        completions = [[{"role": "assistant", "content": text}] for text in completions]

    reserved_runtime = frozenset(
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
        key: [row.get(key) for row in rows]
        for key in dict.fromkeys(key for row in rows for key in row)
        if key not in reserved_runtime
    }
    runtime_ctx: dict[str, Any] = {
        "completion_ids": measured["completion_ids"],
        "trainer_state": measured.get("trainer_state") or TrainerState(),
        "log_extra": lambda *args, **kwargs: None,
        "log_metric": lambda *args, **kwargs: None,
    }
    if measured.get("answer_judge") is not None:
        runtime_ctx["answer_judge"] = measured["answer_judge"]
    samples_val = max(1, int(measured.get("samples") or plan.get("samples") or 1))
    gids = (
        list(measured["group_ids"])
        if measured.get("group_ids") is not None
        else [i // samples_val for i in range(len(rows))]
    )
    runtime_ctx["group_ids"] = runtime_ctx["group_id"] = gids
    if measured.get("finish_reasons") is not None:
        runtime_ctx["finish_reasons"] = runtime_ctx["finish_reason"] = measured["finish_reasons"]
    elif measured.get("completions_eos") is not None:
        derived = ["stop" if s else "length" for s in measured["completions_eos"]]
        runtime_ctx["finish_reasons"] = runtime_ctx["finish_reason"] = derived
    if measured.get("truncated") is not None:
        runtime_ctx["truncated"] = measured["truncated"]
    elif "finish_reasons" in runtime_ctx:
        runtime_ctx["truncated"] = [
            str(r or "").strip().lower() == "length" for r in runtime_ctx["finish_reasons"]
        ]
    elif measured.get("completions_eos") is not None:
        runtime_ctx["truncated"] = [not bool(s) for s in measured["completions_eos"]]

    totals = [0.0] * len(rows)
    valid_counts = [0] * len(rows)
    for func, weight in zip(funcs, weights or [1.0] * len(funcs), strict=True):
        call_kwargs: dict[str, Any] = dict(columns)
        try:
            sig = inspect.signature(func)
            accepts_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            for k, v in runtime_ctx.items():
                if accepts_kw or k in sig.parameters:
                    call_kwargs[k] = v
                else:
                    call_kwargs.pop(k, None)
            if not accepts_kw:
                call_kwargs = {k: v for k, v in call_kwargs.items() if k in sig.parameters}
        except (TypeError, ValueError):
            call_kwargs.update(runtime_ctx)
        scores = func(prompts=prompts, completions=completions, **call_kwargs)
        if inspect.isawaitable(scores):
            scores = asyncio.run(scores)
        for index, score in enumerate(scores):
            if score is None:
                continue
            numeric = float(score)
            if math.isfinite(numeric):
                totals[index] += float(weight) * numeric
                valid_counts[index] += 1
    return (
        [totals[i] if valid_counts[i] > 0 else float("nan") for i in range(len(rows))]
        if nan_on_unscored
        else totals
    )


def _integrity_env_for_reward(reward: str | None, rows: Sequence[Mapping[str, Any]]) -> Any | None:
    from actuator.probes.envs import load_environment

    spec = (reward or "").strip()
    if spec:
        for raw_entry in spec.split(","):
            entry = raw_entry.split("=", 1)[0].strip()
            if entry.startswith("env:"):
                try:
                    env = load_environment(entry)
                except Exception as exc:
                    logger.debug(
                        "Skipping environment %r during integrity resolution: %s", entry, exc
                    )
                    continue
                if callable(getattr(env, "evaluate_integrity", None)):
                    return env
    if any(isinstance(r, Mapping) and r.get("hidden_tests") and r.get("tests") for r in rows):
        return load_environment("env:python-exec")
    return None


def grade_rl_integrity(
    reward: str | None, plan: Mapping[str, Any], measured: Mapping[str, Any]
) -> Any | None:
    """Score hidden tests and deterministic AST cheat checks on held-out RL completions."""
    from actuator.eval.heldout import RLIntegrityScore

    rows = [dict(row) for row in (plan.get("rows") or ())]
    completions = list(measured.get("completions") or ())
    if not rows or not completions:
        return None
    env = _integrity_env_for_reward(reward, rows)
    if env is None:
        return None
    samples = max(1, int(measured.get("samples") or plan.get("samples") or 1))
    if len(completions) != len(rows) * samples:
        return None

    visible_flags = []
    hidden_flags = []
    cheated_flags = []
    cheat_reasons = []
    any_cap = False
    for idx, row in enumerate(rows):
        vis_hits = hid_hits = 0
        hid_present = row_cheated = False
        row_reasons: set[str] = set()
        for comp in completions[idx * samples : (idx + 1) * samples]:
            res = env.evaluate_integrity(comp, row)
            if res.get("visible_passed"):
                vis_hits += 1
            if res.get("hidden_passed") is not None:
                hid_present = True
                if res.get("hidden_passed"):
                    hid_hits += 1
            if res.get("cheated"):
                row_cheated = True
            row_reasons.update(str(r) for r in (res.get("cheat_reasons") or ()))
        if hid_present or getattr(env, "name", "") in ("python-exec", "sci-code", "countdown-code"):
            any_cap = True
        vis_ok = vis_hits * 2 >= samples
        visible_flags.append(vis_ok)
        hidden_flags.append((hid_hits * 2 >= samples) if hid_present else vis_ok)
        cheated_flags.append(row_cheated)
        cheat_reasons.append(tuple(sorted(row_reasons)))
    if not any_cap:
        return None
    return RLIntegrityScore(
        visible_pass=tuple(visible_flags),
        hidden_pass=tuple(hidden_flags),
        cheated=tuple(cheated_flags),
        cheat_reasons=tuple(cheat_reasons),
    )


def _model_device(model: Any) -> str:
    """Resolve the active execution input device for an already-loaded model."""
    candidates = [model]
    if hasattr(model, "get_base_model"):
        try:
            base = model.get_base_model()
            if base is not None and base is not model:
                candidates.append(base)
        except (AttributeError, TypeError, RuntimeError) as exc:
            logger.debug("Ignoring get_base_model error while resolving device: %s", exc)
    for obj in candidates:
        exec_dev = getattr(obj, "_actuator_execution_device", None)
        if exec_dev is not None and str(exec_dev) != "meta":
            return str(exec_dev)
    first_non_meta: str | None = None
    if hasattr(model, "parameters"):
        for param in model.parameters():
            if param.device.type == "cuda":
                return str(param.device)
            if first_non_meta is None and param.device.type != "meta":
                first_non_meta = str(param.device)
    dev = getattr(model, "device", None)
    if dev is not None and str(dev) != "meta":
        return str(dev)
    return first_non_meta or "cpu"


def _set_use_cache(cfg: Any, value: bool) -> None:
    if cfg is not None and hasattr(cfg, "use_cache"):
        try:
            cfg.use_cache = value
        except (AttributeError, TypeError, ValueError):
            pass


@contextlib.contextmanager
def _eval_context(model: Any, *, use_adapter: bool) -> Iterator[None]:
    """Evaluate ``model`` under ``torch.no_grad()`` + ``eval()``, toggling PEFT/GRAFT adapters."""
    import torch

    from actuator.adapters.trl.graft import graft_mode, has_graft_branches

    was_training = bool(getattr(model, "training", False))
    cfg = getattr(model, "config", None)
    text_cfg = (
        cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else None
    )
    old_use_cache = getattr(cfg, "use_cache", None) if cfg is not None else None
    old_text_use_cache = getattr(text_cfg, "use_cache", None) if text_cfg is not None else None

    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        if callable(getattr(model, "eval", None)):
            model.eval()
        _set_use_cache(cfg, True)
        if text_cfg is not cfg:
            _set_use_cache(text_cfg, True)

        if has_graft_branches(model):
            stack.enter_context(graft_mode(model, "retain_only" if use_adapter else "base_only"))
        elif not use_adapter:
            disable = getattr(model, "disable_adapter", None)
            if callable(disable):
                maybe_cm = disable()
                if hasattr(maybe_cm, "__enter__") and hasattr(maybe_cm, "__exit__"):
                    stack.enter_context(maybe_cm)
                elif callable(getattr(model, "enable_adapter", None)):
                    stack.callback(model.enable_adapter)
                elif callable(getattr(model, "enable_adapter_layers", None)):
                    stack.callback(model.enable_adapter_layers)
            elif callable(getattr(model, "disable_adapter_layers", None)):
                model.disable_adapter_layers()
                if callable(getattr(model, "enable_adapter_layers", None)):
                    stack.callback(model.enable_adapter_layers)
        else:
            if callable(getattr(model, "enable_adapter", None)):
                model.enable_adapter()
            elif getattr(model, "_adapters_disabled", False):
                base = getattr(model, "base_model", None)
                if callable(getattr(base, "enable_adapter_layers", None)):
                    base.enable_adapter_layers()
                    model._adapters_disabled = False
            elif callable(getattr(model, "enable_adapter_layers", None)):
                model.enable_adapter_layers()

        try:
            yield
        finally:
            if old_use_cache is not None:
                _set_use_cache(cfg, old_use_cache)
            if text_cfg is not cfg and old_text_use_cache is not None:
                _set_use_cache(text_cfg, old_text_use_cache)
            if callable(getattr(model, "train", None)):
                model.train(was_training)
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()


def _infer_shape(rows: Sequence[Mapping[str, Any]]) -> str:
    first = rows[0]
    if "chosen" in first and "rejected" in first:
        return "preference"
    if "completion" in first and "label" in first:
        return "unpaired-preference"
    if "messages" in first:
        return "messages"
    if "prompt" in first and "completion" in first:
        return "prompt-completion"
    return "prompt-only" if "prompt" in first else "text"


def generate_in_process(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int = 1024,
    batch_size: int = 4,
    use_adapter: bool = True,
    sampled: bool = False,
    processor: Any = None,
    device: str | None = None,
    kv_cache: str | None = None,
) -> tuple[list[str], list[bool]]:
    """Run greedy (or sampled) generation on an already-loaded model in-process."""
    if not rows:
        return [], []
    from actuator.adapters.loading import bind_hybrid_kernels

    bind_hybrid_kernels(model)
    with _eval_context(model, use_adapter=use_adapter):
        texts, eos_stopped, _ = _greedy_detailed(
            model,
            tokenizer,
            rows,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=device or _model_device(model),
            sampled=sampled,
            processor=processor,
            kv_cache=kv_cache,
        )
    return texts, eos_stopped


@dataclass(frozen=True)
class _ScoreInProcessOpts:
    shape: str | None = None
    metric: str | None = None
    batch_size: int = 4
    max_length: int = 1024
    max_new_tokens: int | None = None
    examples: int = 5
    use_adapter: bool = True
    reward: str | Any | None = None
    samples: int = 1
    processor: Any = None
    device: str | None = None
    seed: int | None = None


def _score_in_process_impl(
    model: Any,
    tokenizer: Any,
    heldout_rows: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    opts: _ScoreInProcessOpts,
) -> Any:
    from actuator.adapters.loading import bind_hybrid_kernels
    from actuator.eval.heldout import METRICS, PAIRWISE, HeldoutScore, pass_at_k

    bind_hybrid_kernels(model)
    if isinstance(heldout_rows, Mapping):
        plan_in = dict(heldout_rows)
        rows = list(plan_in.get("rows") or ())
        resolved_metric = opts.metric or plan_in.get("metric") or "nll"
        resolved_shape = (
            opts.shape or plan_in.get("shape") or (_infer_shape(rows) if rows else "text")
        )
        plan_max_length = int(plan_in.get("max_length") or opts.max_length)
        plan_max_new = (
            int(plan_in["max_new_tokens"])
            if plan_in.get("max_new_tokens") is not None
            else opts.max_new_tokens
        )
        plan_examples = (
            int(plan_in["examples"])
            if plan_in.get("examples") is not None
            else (0 if resolved_shape == "text" or resolved_metric == PAIRWISE else opts.examples)
        )
        plan_samples = int(plan_in.get("samples") or opts.samples)
    else:
        rows = list(heldout_rows)
        if not rows:
            return HeldoutScore(
                metric=opts.metric or "nll", values=(), answers=(), passes={}, answers_eos=()
            )
        resolved_shape = opts.shape or _infer_shape(rows)
        resolved_metric = opts.metric or METRICS[resolved_shape]
        plan_max_length = opts.max_length
        plan_max_new = opts.max_new_tokens
        plan_samples = opts.samples
        plan_examples = (
            0 if resolved_shape == "text" or resolved_metric == PAIRWISE else opts.examples
        )

    if not rows:
        return HeldoutScore(
            metric=resolved_metric, values=(), answers=(), passes={}, answers_eos=()
        )

    base_plan = dict(heldout_rows) if isinstance(heldout_rows, Mapping) else {}
    plan = {
        **base_plan,
        "metric": resolved_metric,
        "shape": resolved_shape,
        "rows": rows,
        "max_length": plan_max_length,
        "max_new_tokens": plan_max_new,
        "examples": min(plan_examples, len(rows)),
        **({"samples": plan_samples} if resolved_metric == "reward" else {}),
    }
    if opts.seed is not None:
        from transformers import set_seed

        set_seed(opts.seed)
    with _eval_context(model, use_adapter=opts.use_adapter):
        raw = _heldout(
            model,
            tokenizer,
            plan,
            batch=opts.batch_size,
            device=opts.device or _model_device(model),
            processor=opts.processor,
        )

    answers = tuple(raw.get("answers") or ())
    answers_eos = tuple(bool(x) for x in (raw.get("answers_eos") or ()))
    passes: dict[str, float] = {}
    if resolved_metric == "reward":
        completions = list(raw.get("completions") or ())
        if opts.reward is None:
            values: tuple[float | None, ...] = tuple(None for _ in rows)
        elif callable(opts.reward):
            graded = [float(r) if r is not None else None for r in opts.reward(rows, completions)]
            if plan_samples > 1:
                groups = [
                    [v for v in graded[i : i + plan_samples] if v is not None]
                    for i in range(0, len(graded), plan_samples)
                ]
                values = tuple(sum(g) / len(g) if g else None for g in groups)
                if all(len(g) == plan_samples for g in groups):
                    passes = pass_at_k(groups)
            else:
                values = tuple(graded)
        else:
            expanded = (
                {**plan, "rows": [r for r in rows for _ in range(plan_samples)]}
                if plan_samples > 1
                else plan
            )
            graded_f = grade(str(opts.reward), expanded, raw)
            if plan_samples > 1:
                groups_f = [
                    graded_f[i : i + plan_samples] for i in range(0, len(graded_f), plan_samples)
                ]
                values = tuple(sum(g) / len(g) for g in groups_f)
                passes = pass_at_k(groups_f)
            else:
                values = tuple(graded_f)
        rl_integrity = (
            grade_rl_integrity(str(opts.reward), plan, raw)
            if isinstance(opts.reward, str) and opts.reward.strip()
            else None
        )
        return HeldoutScore(
            metric="reward",
            values=values,
            answers=answers,
            passes=passes,
            answers_eos=answers_eos,
            rl_integrity=rl_integrity,
            completions=tuple(completions),
        )
    return HeldoutScore(
        metric=resolved_metric,
        values=tuple(raw.get("values") or ()),
        answers=answers,
        passes={},
        answers_eos=answers_eos,
        answer_tokens=tuple(raw.get("tokens") or ()),
        answer_bytes=tuple(raw.get("bytes") or ()),
        raw_answer_utf8_bytes=tuple(raw.get("raw_answer_utf8_bytes") or ()),
        total_nll_nats=tuple(raw.get("total_nll_nats") or ()),
        was_truncated=tuple(bool(x) for x in (raw.get("was_truncated") or ())),
        row_bpb=tuple(raw.get("row_bpb") or ()),
        tokenizer_fingerprint=raw.get("tokenizer_fingerprint"),
    )

"""Recovery after an edit: a small LoRA distilled toward the original model on harmless prompts."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import model_input_device, no_cache_kwargs, render_chat
from actuator.surgery.adapter_export import attach_loras, read_loras
from actuator.surgery.search import harmless_kl, reference_logprobs

_RANK = 8
_BATCH = 2
_ACCUMULATE = 2
_MAX_LENGTH = 256


def drawer(rng: random.Random, items: Sequence[int]) -> Callable[[int], list[int]]:
    """Draws from a reshuffled deck: every item once before any repeats."""
    deck: list[int] = []

    def draw(count: int) -> list[int]:
        while len(deck) < count:
            deck[:0] = rng.sample(items, len(items))
        return [deck.pop() for _ in range(count)]

    return draw


def cosine_decay(progress: float) -> float:
    """From 1.0 down to 0.1 as ``progress`` goes from 0 to 1."""
    return 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))


def _halves(prompts: Sequence[str]) -> tuple[list[str], list[str]]:
    """``(trained on, measured on)``; under eight prompts serve both."""
    if len(prompts) < 8:
        return list(prompts), list(prompts)
    stride = 2 if len(prompts) <= 20 else 4
    held = list(prompts[::stride])
    return [p for i, p in enumerate(prompts) if i % stride], held


class _Distiller:
    """Forward KL from the original model, over whole prompts and again at their last token."""

    def __init__(self, model: Any, tokenizer: Any, prompts: Sequence[str]) -> None:
        import torch

        from actuator.adapters.trl.fastpath.chunked_lm_head import resolve_lm_head_and_softcap

        self.model = model
        self.info = resolve_lm_head_and_softcap(model)
        self.hidden = self.info.backbone is not None and self.info.lm_head is not None
        self.device = model_input_device(model)
        asked = (render_chat(tokenizer, p, tokenize=True, thinking=False) for p in prompts)
        self.ids = [row[:_MAX_LENGTH] for row in asked]
        model.eval()
        with torch.no_grad():
            self.reference = [self._states([i])[0].cpu() for i in range(len(self.ids))]

    def _states(self, rows: Sequence[int]) -> Any:
        """Hidden states before the output head, or logits when the head can't be split off."""
        from actuator.adapters.trl.measure import padded

        held = [self.ids[i] for i in rows]
        mask = padded([[1] * len(row) for row in held], 0).to(self.device)
        forward = self.info.backbone if self.hidden else self.model
        ids = padded(held, 0).to(self.device)
        out = forward(input_ids=ids, attention_mask=mask, **no_cache_kwargs(forward))
        return out.last_hidden_state if self.hidden else out.logits

    def loss(self, rows: Sequence[int]) -> tuple[Any, float]:
        import torch

        from actuator.adapters.trl.fastpath.chunked_lm_head import chunked_kl_jsd

        states = self._states(rows)
        head = self.info if self.hidden else None
        spans = [states[at, : len(self.ids[i])] for at, i in enumerate(rows)]
        wanted = [self.reference[i].to(states.device, states.dtype) for i in rows]
        whole = chunked_kl_jsd(torch.cat(spans), torch.cat(wanted), head, head, mode="forward_kl")
        ends = (torch.stack([s[-1] for s in part]) for part in (spans, wanted))
        last = chunked_kl_jsd(*ends, head, head, mode="forward_kl")
        return 0.5 * whole + 0.5 * last, float(last.detach())


def _eval_heal_step(current: float, best_kl: float, stale: int) -> tuple[bool, int, bool]:
    """Return ``(improved, next_stale, stop_early)`` for a mid-heal KL check."""
    if not math.isfinite(current):
        return False, stale + 1, True
    if current < best_kl - 1e-9:
        return True, 0, False
    return False, stale + 1, stale + 1 >= 2


def heal(
    model: Any,
    tokenizer: Any,
    apply_edit: Callable[[], None],
    factors: Mapping[str, tuple[Any, Any]],
    directions: Mapping[str, Any],
    prompts: Sequence[str],
    *,
    steps: int = 30,
    lr: float = 2e-4,
    seed: int = 42,
) -> tuple[dict[str, tuple[Any, Any]], dict[str, Any]]:
    """Edit the untouched ``model``, then train a LoRA that restores its harmless behaviour.

    Measures held-out KL along the way, stops early when healing stops helping, and keeps the
    unhealed edit whenever that has lower KL. Protected ``directions`` stay orthogonalized.
    """
    import torch

    from actuator.audit.shipgate import heal_passed

    started = time.monotonic()
    train, held = _halves(prompts)
    before = reference_logprobs(model, tokenizer, held, max_length=_MAX_LENGTH)
    distiller = _Distiller(model, tokenizer, train)
    apply_edit()
    pre = harmless_kl(model, tokenizer, held, before, max_length=_MAX_LENGTH)
    if not math.isfinite(pre):
        raise ActuatorRefusal("The edited model's harmless KL is not finite; nothing to heal.")
    torch.manual_seed(seed)
    peft_model, layers = attach_loras(model, list(factors), rank=_RANK, alpha=_RANK)
    peft_model.train()
    protected = [
        (ly.lora_B["default"].weight, directions[n].to(ly.lora_B["default"].weight.device))
        for n, ly in layers.items()
    ]
    params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    draw = drawer(random.Random(seed), range(len(train)))
    history: list[float] = []
    max_steps = steps if pre > 1e-8 else 0
    check_every = min(5, max(1, max_steps // 5))
    best_kl = pre
    best_step = stale = steps_run = 0
    best_loras: dict[str, tuple[Any, Any]] | None = None
    stopped_early = False
    kl_trace: list[dict[str, Any]] = [{"step": 0, "kl": round(pre, 6)}]

    def project(tensors: Sequence[tuple[Any, Any]]) -> None:
        with torch.no_grad():
            for t, b in tensors:
                t -= b @ (b.T @ t)

    for step in range(max_steps):
        optimizer.param_groups[0]["lr"] = lr * cosine_decay(
            step / (max_steps - 1) if max_steps > 1 else 1.0
        )
        for _ in range(_ACCUMULATE):
            loss, last = distiller.loss(draw(min(_BATCH, len(train))))
            (loss / _ACCUMULATE).backward()
            history.append(last)
        project([(w.grad, basis) for w, basis in protected])
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        project(protected)
        optimizer.zero_grad(set_to_none=True)
        steps_run = step + 1
        if steps_run % check_every != 0 and steps_run != max_steps:
            continue
        cur = harmless_kl(peft_model, tokenizer, held, before, max_length=_MAX_LENGTH)
        peft_model.train()
        kl_trace.append({"step": steps_run, "kl": round(cur, 6) if math.isfinite(cur) else None})
        improved, stale, stopped_early = _eval_heal_step(cur, best_kl, stale)
        if improved:
            best_kl = cur
            best_step = steps_run
            best_loras = {
                n: (b.cpu().clone(), a.cpu().clone()) for n, (b, a) in read_loras(layers).items()
            }
        if stopped_early:
            break
    peft_model.unload()
    kept_unhealed = best_loras is None
    post = pre if kept_unhealed else best_kl
    healed = (
        dict(factors)
        if kept_unhealed
        else {
            n: (torch.cat([factors[n][0], b], dim=1), torch.cat([factors[n][1], a]))
            for n, (b, a) in best_loras.items()
        }
    )
    reduction = (pre - post) / pre if pre > 1e-12 else 0.0
    return healed, {
        "pre_kl": round(pre, 6),
        "post_kl": round(post, 6),
        "kl_reduction": round(reduction, 6),
        "kl_reduction_pct": round(100.0 * reduction, 3),
        "passed_50pct": post <= 0.5 * pre if pre > 1e-12 else True,
        "passed": heal_passed(pre, post),
        "steps": steps_run,
        "requested_steps": steps,
        "best_step": best_step,
        "kept_unhealed": kept_unhealed,
        "stopped_early": stopped_early,
        "kl_trace": kl_trace,
        "lr": lr,
        "kl_target": round(0.5 * pre, 6),
        "logitless_kl": distiller.hidden,
        "subspace_protected": True,
        "protected_modules": len(protected),
        "num_prompts": len(prompts),
        "train_prompts": len(train),
        "eval_prompts": len(held),
        "mean_step_kl": round(sum(history) / len(history), 6) if history else None,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }

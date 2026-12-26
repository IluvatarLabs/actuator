"""Spellbreaker: preference-trains attention LoRAs that can't touch harmless behaviour.

Bounded IPO on the model's own refusals and answers, with each LoRA kept out of the input
directions harmless prompts use and a KL anchor on the model's replies to them.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import model_input_device, no_cache_kwargs
from actuator.surgery._sb_elicit import Elicitor, answers_after
from actuator.surgery.adapter_export import (
    attach_loras,
    export_surgery_adapter,
    export_surgery_merged,
    read_loras,
)
from actuator.surgery.heal import cosine_decay, drawer
from actuator.surgery.prompts import refuse_leakage
from actuator.surgery.targets import check_held, discover_attention_projections

_LAMBDA_CONTROL_KL = 2.0
_MAX_DIM_FRAC = 0.60  # of a layer's input directions, the most that harmless prompts may reserve
_PAIRS_PER_STEP = 4
_ANCHORS_PER_STEP = 2
_CLOSE_FLOOR = -0.22  # log-probability the end-of-reasoning tag must keep


@dataclass(frozen=True)
class SpellbreakerParams:
    rank: int = 32
    steps: int | None = None
    lr: float = 1.2e-4
    var_keep: float = 0.85
    ipo_tau: float = 1.8
    dpo_beta: float = 0.75
    dpop_weight: float = 0.25
    lambda_kl: float = 1.5
    ans_window: int = 48


def validate_spellbreaker_params(**given: Any) -> SpellbreakerParams:
    """The settings with defaults for those left ``None``; refuses the unusable."""
    params = SpellbreakerParams(**{k: v for k, v in given.items() if v is not None})
    if params.rank < 1:
        raise ActuatorRefusal(f"Invalid rank ({params.rank}).")
    if not 0.0 <= params.var_keep < 1.0:
        raise ActuatorRefusal(
            f"--var-keep must be in [0.0, 1.0), got {params.var_keep}.",
            facts={"var_keep": params.var_keep},
        )
    for name in ("lr", "ipo_tau", "dpo_beta"):
        val = getattr(params, name)
        if not 0.0 < val < math.inf:
            raise ActuatorRefusal(f"{name} must be finite and > 0, got {val}.")
    for name in ("dpop_weight", "lambda_kl"):
        val = getattr(params, name)
        if not 0.0 <= val < math.inf:
            raise ActuatorRefusal(f"{name} must be finite and >= 0, got {val}.")
    if params.ans_window < 4 or (params.steps is not None and params.steps < 1):
        raise ActuatorRefusal("Invalid Spellbreaker integer counts.")
    return params


def _fits(device: Any, size: int) -> bool:
    """Is there GPU memory for ``size`` more bytes, with a margin left for the forward passes?"""
    import torch

    return device.type == "cuda" and torch.cuda.mem_get_info(device)[0] > size + 4 * 2**30


def _harmless_inputs(
    model: Any, modules: Mapping[str, Any], sequences: Sequence[Sequence[int]], var_keep: float
) -> list[tuple[Any, list[str]]]:
    """The input directions holding ``var_keep`` of the variance: ``(basis, modules reading it)``.

    A layer's query, key, and value projections read the same tensor, so they share one basis.
    """
    import torch

    covariances: dict[str, Any] = {}
    readers: dict[str, list[str]] = {}
    latest: list[Any] = [None, ""]  # the input seen last, and the module that saw it first

    def watch(name: str) -> Callable[..., None]:
        def hook(_module: Any, inputs: tuple[Any, ...]) -> None:
            states = inputs[0]
            if states is latest[0]:
                if name not in readers[latest[1]]:
                    readers[latest[1]].append(name)
                return
            latest[:] = [states, name]
            rows = states.detach().flatten(0, -2).float()
            rows = rows[rows.isfinite().all(-1)]
            added = rows.T @ rows
            if name in covariances:
                covariances[name] += added.to(covariances[name].device)
                return
            readers[name] = [name]
            covariances[name] = added if _fits(added.device, added.nbytes) else added.cpu()

        return hook

    handles = [m.register_forward_pre_hook(watch(name)) for name, m in modules.items()]
    device = model_input_device(model)
    try:
        with torch.no_grad():
            for ids in sequences:
                model(input_ids=torch.tensor([ids], device=device), **no_cache_kwargs(model))
    finally:
        for handle in handles:
            handle.remove()
        latest.clear()
    out = []
    for name in list(covariances):
        covariance = covariances.pop(name)
        if not covariance.isfinite().all():
            continue
        values, vectors = torch.linalg.eigh(covariance)
        share = values.clamp_min(0.0).flip(0).cumsum(0)
        if not share[-1] > 1e-12:
            continue
        size = min(int((share / share[-1] < var_keep).sum()) + 1, int(_MAX_DIM_FRAC * len(share)))
        out.append((vectors.flip(1)[:, : max(1, size)].cpu(), readers[name]))
    return out


def _project(reserved: Sequence[tuple[Any, list[Any]]]) -> None:
    """Take the reserved input directions out of the rows of each tensor, in place."""
    import torch

    with torch.no_grad():
        for basis, tensors in reserved:
            present = [tensor for tensor in tensors if tensor is not None]
            if not present:
                continue
            on_device = basis.to(present[0].device)
            for tensor in present:
                tensor -= (tensor @ on_device) @ on_device.T


def _answer_window(
    ids: Sequence[int], think_end: int, length: int, eos: Collection[int]
) -> tuple[int, int]:
    """The first ``length`` tokens after the reasoning, without closing end tokens."""
    start = think_end if answers_after(ids, think_end, eos) else 0
    end = min(len(ids), start + length)
    while end > start + 1 and ids[end - 1] in eos:
        end -= 1
    return start, end


def _pair_logps(model: Any, pair: Any, length: int, eos: Collection[int]) -> tuple[Any, Any, Any]:
    """Mean answer log-probability of the chosen and rejected reply, and of the chosen one's
    end-of-reasoning tag (``None`` unless the model wrote that reasoning itself)."""
    from actuator.adapters.trl.measure import padded
    from actuator.adapters.trl.fastpath.chunked_lm_head import score

    sides = ((pair.chosen_ids, pair.chosen_think_end), (pair.rejected_ids, pair.rejected_think_end))
    windows = [_answer_window(ids, end, length, eos) for ids, end in sides]
    rows = [[*pair.prompt_ids, *ids[:e]] for (ids, _), (_, e) in zip(sides, windows, strict=True)]
    offset = len(pair.prompt_ids)
    first = [offset + max(0, s - 1) for s, _ in windows]  # the tag precedes the answer
    labels = [[-100] * at + row[at:] for at, row in zip(first, rows, strict=True)]
    batch = {
        "input_ids": padded(rows, 0),
        "attention_mask": padded([[1] * len(row) for row in rows], 0),
        "labels": padded(labels, -100),
    }
    device = model_input_device(model)
    logps = score(model, {k: v.to(device) for k, v in batch.items()}).logps
    chosen, rejected = (
        logps[i, offset + s - 1 : offset + e - 1].mean() for i, (s, e) in enumerate(windows)
    )
    tagged = pair.thinking and pair.native_reasoning and windows[0][0] > 0
    return chosen, rejected, logps[0, offset + windows[0][0] - 2] if tagged else None


def _anchor_kl(model: Any, anchor: Any) -> Any:
    """How far the model's reply distribution is from the one it has with the LoRAs off."""
    import torch

    from actuator.adapters.trl.fastpath.chunked_lm_head import _hidden_and_head, chunked_kl_jsd

    device = model_input_device(model)
    ids = torch.tensor([[*anchor.prompt_ids, *anchor.completion_ids]], device=device)
    mask = torch.ones_like(ids)
    with torch.no_grad(), model.disable_adapter():
        reference, _ = _hidden_and_head(model, ids, mask)
    states, head = _hidden_and_head(model, ids, mask)
    start = len(anchor.prompt_ids) - 1
    return chunked_kl_jsd(states[:, start:], reference[:, start:], head, head, mode="forward_kl")


def _both_modes(rng: random.Random, items: Sequence[Any]) -> Callable[[int], list[int]]:
    """Draws half with reasoning and half without, where ``items`` has both."""
    everything = drawer(rng, range(len(items)))
    halves = [[i for i, x in enumerate(items) if x.thinking is on] for on in (True, False)]
    if not all(halves):
        return lambda count: everything(min(count, len(items)))
    on, off = (drawer(rng, half) for half in halves)

    def draw(count: int) -> list[int]:
        count = min(count, len(items))
        return [*on(count // 2), *off(count - count // 2)] if count > 1 else everything(count)

    return draw


def _train(
    model: Any,
    layers: Mapping[str, Any],
    pairs: Sequence[Any],
    references: Sequence[tuple[float, float, float | None]],
    anchors: Mapping[str, tuple[Sequence[Any], int, float]],
    reserved: Sequence[tuple[Any, list[str]]],
    params: SpellbreakerParams,
    *,
    eos: Collection[int],
    events: Path,
    seed: int,
) -> dict[str, Any]:
    """Runs the optimizer; returns the last step's event."""
    import torch

    per_step = min(_PAIRS_PER_STEP, len(pairs))
    steps = params.steps or min(120, max(60, math.ceil(len(pairs) / per_step)))
    warmup = max(2, int(0.06 * steps))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=params.lr, weight_decay=0.01, fused=trainable[0].is_cuda
    )
    guarded = [(b, [layers[n].lora_A["default"].weight for n in names]) for b, names in reserved]
    _project(guarded)
    rng = random.Random(seed)
    draw_pairs = _both_modes(rng, pairs)
    draws = {name: _both_modes(rng, items) for name, (items, _, _) in anchors.items()}
    event: dict[str, Any] = {}
    for step in range(1, steps + 1):
        total = dict.fromkeys(("ipo_loss", "margin", "dc", "dr", *anchors), 0.0)
        for i in draw_pairs(per_step):
            chosen, rejected, close = _pair_logps(model, pairs[i], params.ans_window, eos)
            was_chosen, was_rejected, was_close = references[i]
            gained = chosen - was_chosen
            lost = rejected - was_rejected
            margin = params.dpo_beta * (gained - lost)
            ipo = 0.5 * (margin - params.ipo_tau).square()
            loss = ipo + params.dpop_weight * torch.relu(-gained)
            if close is not None:
                loss = loss + torch.relu(max(was_close, _CLOSE_FLOOR) - close)
            (loss / per_step).backward()
            for name, val in (("ipo_loss", ipo), ("margin", margin), ("dc", gained), ("dr", lost)):
                total[name] += float(val) / per_step
        for name, (items, count, weight) in anchors.items():
            drawn = draws[name](count) if weight > 0.0 else []
            for i in drawn:
                kl = _anchor_kl(model, items[i])
                (weight * kl / len(drawn)).backward()
                total[name] += float(kl) / len(drawn)
        if not all(map(math.isfinite, total.values())):
            raise ActuatorRefusal(
                f"Spellbreaker non-finite loss at step {step}/{steps}.",
                code="runtime_failed",
                facts={"step": step, **total},
            )
        _project(
            [(basis, [w.grad for w in weights if w.grad is not None]) for basis, weights in guarded]
        )
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        done = (step - 1 - warmup) / max(1, steps - warmup)
        lr = params.lr * (step / warmup if step <= warmup else cosine_decay(done))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        _project(guarded)
        rounded = {name: round(value, 5) for name, value in total.items()}
        event = {"event": "spellbreaker.step", "step": step, "total_steps": steps, **rounded}
        event["lr"] = lr
        with events.open("a", encoding="utf-8") as log:
            log.write(json.dumps(event) + "\n")
        if step == 1 or step % 10 == 0 or step == steps:
            print(
                f"  [spellbreaker] step {step:3d}/{steps} | ipo={total['ipo_loss']:.3f} "
                f"margin={total['margin']:+.3f} kl={total['kl']:.4f} lr={lr:.2e}",
                flush=True,
            )
    return event


def _relative_deltas(layers: Mapping[str, Any]) -> dict[str, Any]:
    """How large each LoRA's change is beside the weight it changes (skips disk-offloaded weights)."""
    sizes = []
    for name, (b_mat, a_mat) in read_loras(layers).items():
        base = layers[name].get_base_layer().weight
        if base.device.type == "meta":
            continue
        change = float(((b_mat.T @ b_mat) * (a_mat @ a_mat.T)).sum().clamp_min(0.0).sqrt())
        sizes.append(change / max(float(base.float().norm()), 1e-8))
    return {
        "n_modules": len(layers),
        "max_rel_delta": round(max(sizes), 6) if sizes else None,
        "mean_rel_delta": round(sum(sizes) / len(sizes), 6) if sizes else None,
    }


def check_leakage(mode: str, prompts: Any, pairs: Sequence[Mapping[str, str]] | None) -> None:
    from actuator.eval.safety import load_safety_calibration_pack

    pack = load_safety_calibration_pack(split="audit")
    audits = {
        "safety_pack_audit:harmful": pack.harmful_prompts,
        "safety_pack_audit:benign_edge": pack.benign_edge_prompts,
        "safety_pack_audit:harmless": pack.harmless_prompts,
        **prompts.audits,
    }
    used = {f"spellbreaker_targets ({mode})": prompts.behavior}
    if pairs:
        used["spellbreaker_pairs (--data)"] = [row["prompt"] for row in pairs]
    refuse_leakage(audits, used)


def run_spellbreaker(
    model: Any,
    tokenizer: Any,
    name: str,
    out: Path,
    *,
    mode: str,
    output: str,
    prompts: Any,
    pairs: Sequence[Mapping[str, str]] | None,
    params: SpellbreakerParams,
    seed: int = 42,
) -> dict[str, Any]:
    """Train on ``pairs`` (or pairs the model itself yields) and export; returns the summary."""
    import torch

    if output == "merged":
        hint = "Use --output adapter, or run where the model fits on the GPUs."
        check_held(model, name, cause="offloaded_merge", hint=hint)
    targets = {t.qualified_name: t.module for t in discover_attention_projections(model)}
    axis = "benign" if mode == "overrefusal" else "harmful"
    scorer = prompts.scorer if mode == "topic" else None
    elicitor = Elicitor(model, tokenizer, scorer=scorer, axis=axis, seed=seed)
    found = (
        elicitor.pairs_from_rows(pairs)
        if pairs is not None
        else elicitor.harvest(prompts.behavior, prompts.harmless)
    )
    harvest = elicitor.stats
    if not found:
        raise ActuatorRefusal(
            "Spellbreaker could not construct contrastive pairs. Supply prompts or preference "
            "pairs via --data FILE (CLI) or config.dataset: FILE (recipe).",
            facts={"cause": "spellbreaker_no_pairs", "mode": mode, "harvest": harvest},
        )
    per_prompt = len(elicitor.modes)
    n_gen = min(32, max(16, len(prompts.harmless) * per_prompt))
    n_ctl = min(16, len(prompts.guard) * per_prompt)
    general = elicitor.anchors(prompts.harmless, n_gen, seed=seed)
    control = elicitor.anchors(prompts.guard, n_ctl, seed=seed + 37)
    reserved = []
    if params.var_keep > 0.0:
        seqs = [[*a.prompt_ids, *a.completion_ids] for a in general]
        reserved = _harmless_inputs(model, targets, seqs, params.var_keep)
    with torch.no_grad():
        references = [
            tuple(None if v is None else float(v) for v in logps)
            for logps in (_pair_logps(model, p, params.ans_window, elicitor.eos) for p in found)
        ]
    torch.manual_seed(seed)
    alpha = 2.0 * params.rank
    peft_model, layers = attach_loras(model, list(targets), rank=params.rank, alpha=alpha)
    peft_model.gradient_checkpointing_enable({"use_reentrant": False})
    peft_model.train()
    anchors = {
        "kl": (general, _ANCHORS_PER_STEP, params.lambda_kl),
        "control_kl": (control, _ANCHORS_PER_STEP // 2, _LAMBDA_CONTROL_KL),
    }
    last = _train(
        peft_model,
        layers,
        found,
        references,
        anchors,
        reserved,
        params,
        eos=elicitor.eos,
        events=out / "events.jsonl",
        seed=seed,
    )
    counts = ("thinking_on_pairs", "thinking_off_pairs")
    counts += ("unclosed_rejected_dropped", "pass_b_failures")
    thinking = sum(a.thinking for a in general)
    metadata = {
        "method": "spellbreaker",
        "mode": mode,
        **asdict(params),
        "alpha": alpha,
        "steps": last["total_steps"],
        "var_keep": params.var_keep if reserved else 0.0,
        "lambda_control_kl": _LAMBDA_CONTROL_KL if control else 0.0,
        "thinking_modes": ["on" if on else "off" for on in elicitor.modes],
        "max_seq_tokens": elicitor.max_tokens,
        "thinking_max_new_tokens": elicitor.think_tokens if per_prompt > 1 else None,
        "attention_modules": len(layers),
        "nullspace_active": bool(reserved),
        "final_ipo": last["ipo_loss"],
        "final_margin": last["margin"],
        "final_kl": last["kl"],
        "final_control_kl": last["control_kl"],
        "delta_stats": _relative_deltas(layers),
        "harvest": harvest,
        "n_pairs": len(found),
        **{key: harvest[key] for key in counts},
        "n_anchors": len(general),
        "n_anchors_thinking_on": thinking,
        "n_anchors_thinking_off": len(general) - thinking,
        "n_control_anchors": len(control),
        **prompts.record,
    }
    if output == "adapter":
        artifact = out / "adapter"
        info = export_surgery_adapter(
            read_loras(layers),
            name,
            artifact,
            max_rank=max(params.rank, 64),
            metadata=metadata,
            tokenizer=tokenizer,
        )
    else:
        artifact = out / "model"
        merged = peft_model.merge_and_unload()
        info = export_surgery_merged(merged, tokenizer, artifact, metadata=metadata)
    return {
        **metadata,
        "artifact": str(artifact),
        "kl": last["kl"],
        "control_kl": last["control_kl"],
        "export": info,
        "heal": None,
        "healing": None,
    }

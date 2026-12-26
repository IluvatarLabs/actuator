"""RADLADS: build a Qwen3.5 hybrid from a dense model's weights, then distil the original into it
in up to three stages, saving a resumable checkpoint as it goes."""

from __future__ import annotations

import copy
import importlib
import json
import math
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.adapters.trl.measure import _release
from actuator.doors.convert import (
    CONVERT_BLOCK_SPEC,
    DEFAULT_CHAT_DATA,
    DEFAULT_WEB_DATA,
    ConvertConfig,
    fixed_interval,
    read_checkpoint_state,
)
from actuator.doors.convert._plan import (
    _GIB,
    _build_target_config,
    _compute_dtype,
    _plan_memory,
    _resolve_device,
    _stage_plan,
)
from actuator.doors.convert import data as _cd
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_stage_dir, atomic_write_json, recover_atomic_dir
from actuator.runtime._process import stoppable

_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
_MLP = ("gate_proj", "up_proj", "down_proj")


class Stopped(Exception):
    """Run stopped on SIGINT/SIGTERM after saving a checkpoint."""

    def __init__(self, signum: int, where: str) -> None:
        super().__init__(where)
        self.signum = signum
        self.where = where


def _dense_layers(model: Any, name: str) -> Any:
    """The decoder layers of a dense SwiGLU model, or a refusal (the config check already refused
    quantized, hybrid and mixture-of-experts sources)."""
    core = getattr(model, "model", None)
    parts = (getattr(core, "embed_tokens", None), getattr(core, "norm", None))
    if getattr(core, "layers", None) is None or None in (*parts, getattr(model, "lm_head", None)):
        raise ActuatorRefusal(f"convert: {name} lacks standard `.model` decoder parts.")
    for index, layer in enumerate(core.layers):
        owners = [(getattr(layer, "self_attn", None), p) for p in _PROJECTIONS]
        owners += [(getattr(layer, "mlp", None), m) for m in _MLP]
        if not all(hasattr(getattr(owner, part, None), "weight") for owner, part in owners):
            raise ActuatorRefusal(
                f"convert: {name} layer {index} is not an unquantized dense SwiGLU layer."
            )
    return core.layers


def build_hybrid_qwen35_from_dense(
    src_model: Any, cfg: ConvertConfig
) -> tuple[Any, dict[str, Any]]:
    """A float32 CPU ``Qwen3_5ForCausalLM`` started from ``src_model``: full-attention layers keep
    their weights exactly, Gated DeltaNet layers start from the attention they replace."""
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    layers = _dense_layers(src_model, cfg.model)
    o_bias = any(layer.self_attn.o_proj.bias is not None for layer in layers)
    biased = o_bias or any(
        getattr(layer.self_attn, p).bias is not None for layer in layers for p in _PROJECTIONS[:3]
    )
    dst, full, kind = _build_target_config(src_model.config, cfg, attn_bias_override=biased)
    student = Qwen3_5ForCausalLM(dst).to(dtype=torch.float32)

    def f32(x: Any) -> Any:
        return x.to(dtype=torch.float32, device="cpu")

    def copy_norm(src_ln: Any, dst_ln: Any) -> None:
        dst_ln.weight.copy_(f32(src_ln.weight) - 1.0)

    def copy_linear(src: Any, dst_layer: Any, scale: float = 1.0) -> None:
        dst_layer.weight.copy_(f32(src.weight) * scale if scale != 1.0 else f32(src.weight))
        if dst_layer.bias is not None:
            dst_layer.bias.copy_(f32(src.bias)) if src.bias is not None else dst_layer.bias.zero_()

    def copy_gated(dst_t: Any, src_t: Any, shape: tuple[int, ...]) -> None:
        view = dst_t.view(heads, 2, *shape)
        view.zero_()
        if src_t is not None:
            view[:, 0].copy_(f32(src_t).view(heads, *shape))

    heads = int(dst.num_attention_heads)
    kv_heads = int(dst.num_key_value_heads)
    head_dim = int(dst.head_dim)
    hidden = int(dst.hidden_size)
    group = heads // kv_heads
    rng = torch.Generator().manual_seed(cfg.seed)
    exact = True
    with torch.no_grad():
        student.model.embed_tokens.weight.copy_(f32(src_model.model.embed_tokens.weight))
        copy_norm(src_model.model.norm, student.model.norm)
        if dst.tie_word_embeddings:
            student.tie_weights()
        else:
            student.lm_head.weight.copy_(f32(src_model.lm_head.weight))
        for index, (old, new) in enumerate(zip(layers, student.model.layers, strict=True)):
            for ln in ("input_layernorm", "post_attention_layernorm"):
                copy_norm(getattr(old, ln), getattr(new, ln))
            for name in _MLP:
                copy_linear(getattr(old.mlp, name), getattr(new.mlp, name))
            attn = old.self_attn
            if dst.layer_types[index] == "full_attention":
                # Qwen3.5's query projection also makes an output gate; zero it, so 2 * o_proj
                # times the gate's sigmoid(0) = 0.5 reproduces the original exactly.
                into = new.self_attn
                copy_gated(into.q_proj.weight, attn.q_proj.weight, (head_dim, hidden))
                if into.q_proj.bias is not None:
                    copy_gated(into.q_proj.bias, attn.q_proj.bias, (head_dim,))
                copy_linear(attn.k_proj, into.k_proj)
                copy_linear(attn.v_proj, into.v_proj)
                copy_linear(attn.o_proj, into.o_proj, 2.0)
                norms = (getattr(attn, "q_norm", None), getattr(attn, "k_norm", None))
                exact = exact and None not in norms
                for norm, src_norm in zip((into.q_norm, into.k_norm), norms, strict=True):
                    norm.weight.zero_() if None in norms else copy_norm(src_norm, norm)
                continue
            mixer = new.linear_attn
            query = f32(attn.q_proj.weight).view(heads, head_dim, hidden)
            key = f32(attn.k_proj.weight).view(kv_heads, head_dim, hidden)
            if mixer.num_k_heads == kv_heads:
                query = query.view(kv_heads, group, head_dim, hidden).mean(1)
            else:
                key = key.repeat_interleave(group, 0)
            value = (
                f32(attn.v_proj.weight).view(kv_heads, head_dim, hidden).repeat_interleave(group, 0)
            )
            parts = (query.reshape(mixer.key_dim, hidden), key.reshape(mixer.key_dim, hidden))
            mixer.in_proj_qkv.weight.copy_(
                torch.cat([*parts, value.reshape(mixer.value_dim, hidden)])
            )
            mixer.out_proj.weight.copy_(f32(attn.o_proj.weight))
            mixer.conv1d.weight.zero_()
            mixer.conv1d.weight[:, :, -1] = 1.0
            mixer.norm.weight.fill_(1.0)
            count = mixer.A_log.numel()
            mixer.A_log.copy_(torch.log(torch.empty(count).uniform_(0, 16, generator=rng)))
            step = torch.exp(torch.rand(count, generator=rng) * math.log(100.0) + math.log(0.001))
            step = torch.clamp(step, min=1e-4)
            mixer.dt_bias.copy_(step + torch.log(-torch.expm1(-step)))
        made = getattr(src_model, "generation_config", None)
        if made and getattr(student, "generation_config", None):
            for name in ("eos_token_id", "bos_token_id", "pad_token_id"):
                if getattr(made, name, None) is not None:
                    setattr(student.generation_config, name, copy.deepcopy(getattr(made, name)))
    layer_types = list(dst.layer_types)
    return student, {
        "source_model_type": kind,
        "target_model_type": "qwen3_5_text",
        "num_layers": len(layer_types),
        "full_attention_layers": list(full),
        "linear_attention_layers": [
            i for i, x in enumerate(layer_types) if x == "linear_attention"
        ],
        "full_attention_interval": fixed_interval(layer_types),
        "exact_step0_full_attn": exact,
        "tied_embeddings": bool(dst.tie_word_embeddings),
        "source_has_o_proj_bias": o_bias,
    }


def _stage_lrs(stage: str, step: int, steps: int, cfg: ConvertConfig) -> dict[str, float]:
    """Learning rates of the new layers ("mixer") and the rest ("main") at ``step``."""

    def cosine(start: float, end: float, wait: float = 0.0, until: float = 1.0) -> float:
        warm = min(50, max(1, steps // 10))
        progress = min(1.0, max(0.0, (step - warm) / max(1, steps - warm)))
        t = min(1.0, max(0.0, (progress - wait) / (until - wait)))
        lr = end + (start - end) * math.cos(math.pi / 2 * t)
        return lr * (0.01 + 0.99 * step / warm) if step < warm else lr

    if stage == "stage1":
        lr = cosine(cfg.stage1_lr, cfg.stage1_lr_final)
        return {"mixer": lr, "main": lr}
    if stage == "stage2":
        mixer = cosine(cfg.stage2_mixer_lr, cfg.stage2_lr, 0.833, 0.875)
        return {"mixer": mixer, "main": cosine(cfg.stage2_lr, cfg.stage2_lr)}
    edge = max(1, int(steps * 0.1))
    if step < edge:
        scale = (step + 1) / edge
    elif step >= steps - edge:
        scale = 0.02 + 0.98 * max(0.0, (steps - step) / edge)
    else:
        scale = 1.0
    return {"mixer": cfg.chat_lr * scale, "main": cfg.chat_lr * scale}


@dataclass
class _Run:
    """One conversion's place: what it trains on, where it saves, how far it got."""

    cfg: ConvertConfig
    out: Path
    dev: Any
    compute: Any
    opt: str
    teacher: Any = None
    student: Any = None
    feeder: Any = None
    linear: list[int] = field(default_factory=list)
    frozen: set[int] = field(default_factory=set)
    reports: dict[str, Any] = field(default_factory=dict)
    elapsed: dict[str, float] = field(default_factory=dict)
    done: set[str] = field(default_factory=set)
    stop: int | None = None
    last_save: float = field(default_factory=time.monotonic)

    def autocast(self) -> Any:
        import torch

        on = self.compute != torch.float32
        return torch.autocast(device_type=self.dev.type, dtype=self.compute, enabled=on)

    def save(self, state: dict[str, Any], trainer: dict[str, Any] | None = None) -> None:
        """Write ``checkpoint/`` beside the old one, then swap it in."""
        import torch

        out = self.out
        with atomic_stage_dir(
            out / "checkpoint", stage_dir=out / "checkpoint.tmp", backup_dir=out / "checkpoint.old"
        ) as staged:
            torch.save(self.student.state_dict(), staged / "student.pt")
            files = ["student.pt"]
            if trainer is not None:
                torch.save(trainer, staged / "trainer.pt")
                files.append("trainer.pt")
            meta = {
                **state,
                "files": files,
                "fingerprint": self.cfg.fingerprint(),
                "reports": self.reports,
                "elapsed": self.elapsed,
                "optimizer_name": self.opt,
                "done_stages": sorted(self.done),
                "saved_at": time.time(),
            }
            atomic_write_json(staged / "state.json", meta, indent=None)
        self.last_save = time.monotonic()

    def load(self, tied: bool) -> dict[str, Any] | None:
        """Pick up from the last checkpoint, or one a stopped save left half swapped."""
        import torch

        final = self.out / "checkpoint"
        spares = (self.out / "checkpoint.tmp", self.out / "checkpoint.old")
        found, _ = recover_atomic_dir(
            final, candidates=spares, is_valid=lambda f: read_checkpoint_state(f) is not None
        )
        if found is None:
            if final.exists():
                raise ActuatorRefusal(
                    f"convert: unreadable checkpoint in {final}; pass a new --out."
                )
            return None
        state = read_checkpoint_state(final) or {}
        theirs = state.get("fingerprint", {})
        mine = self.cfg.fingerprint()
        changed = [k for k in sorted(set(theirs) | set(mine)) if theirs.get(k) != mine.get(k)]
        if changed:
            raise ActuatorRefusal(
                f"convert: checkpoint settings differ ({', '.join(changed[:6])}); pass a new --out."
            )
        saved = torch.load(final / "student.pt", map_location="cpu", weights_only=True)
        missing = []
        for name, param in self.student.named_parameters():
            if name in saved:
                param.data = saved[name].to(param.device)
            else:
                missing.append(name)
        if missing and not (missing == ["lm_head.weight"] and tied):
            raise ActuatorRefusal(f"convert: checkpoint lacks {missing[:3]}; pass a new --out.")
        if tied:
            self.student.tie_weights()
        self.reports = dict(state.get("reports") or {})
        self.elapsed = dict(state.get("elapsed") or {})
        self.done = set(state.get("done_stages") or [])
        self.opt = state.get("optimizer_name") or self.opt
        return state

    def trainable(self, stage: str) -> tuple[list[Any], list[Any]]:
        """``(new layers' parameters, the others trained)``; everything else is frozen."""
        layers = self.student.model.layers
        mixer = [p for i in self.linear for p in layers[i].linear_attn.parameters()]
        if stage == "stage1":
            return mixer, []
        if self.cfg.stage2_mode == "linear_only" and stage == "stage2":
            norms = [(ly.input_layernorm, ly.post_attention_layernorm) for ly in layers]
            modules = [*(m for pair in norms for m in pair), self.student.model.norm]
            return mixer, [p for m in modules for p in m.parameters()]
        embed = self.student.model.embed_tokens.weight
        skip = {id(embed)} if stage == "chat" or self.student.lm_head.weight is embed else set()
        skip |= self.frozen | {id(p) for p in mixer}
        return mixer, [p for p in self.student.parameters() if id(p) not in skip]

    def place(self, stage: str, params: list[Any]) -> None:
        """Trained weights in float32, the rest in the compute type, on the device that runs them."""
        import torch

        wanted_grad = {id(p) for p in params}
        if stage == "stage1":
            self.student.to("cpu")
        frozen = torch.float32 if stage == "stage1" and self.dev.type == "cpu" else self.compute
        for p in self.student.parameters():
            grad = id(p) in wanted_grad
            p.requires_grad_(grad)
            wanted = torch.float32 if grad or p.dim() < 2 else frozen
            if p.dtype != wanted:
                p.data = p.data.to(wanted)
        if stage == "stage1":
            for i in self.linear:
                self.student.model.layers[i].linear_attn.to(self.dev)
            self.student.model.layers.train()
            return
        self.student.to(self.dev).train()
        if self.cfg.grad_checkpointing:
            self.student.gradient_checkpointing_enable({"use_reentrant": False})

    def step_loss(self, stage: str, batches: list[list[Any]], scaler: Any) -> float:
        """Run one optimizer step's batches forward and backward; returns the step's loss."""
        import torch

        from actuator.adapters.trl.fastpath.chunked_lm_head import chunked_kl_jsd

        if stage == "stage1":
            return sum(self._align(rows, scaler, len(batches)) for rows in batches)
        chat = isinstance(batches[0][0], tuple)
        rows = [r for batch in batches for r in batch]
        n_tok = sum(sum(r[1][1:]) for r in rows) if chat else sum(len(r) - 1 for r in rows)
        denom = max(1.0, n_tok)
        total = 0.0
        for batch in batches:
            ids = torch.tensor([r[0] if chat else r for r in batch], device=self.dev)
            mask = (
                torch.tensor([r[1] for r in batch], device=self.dev)
                if chat
                else ids.new_ones(ids.shape)
            )
            with torch.no_grad(), self.autocast():
                taught = self.teacher.model(input_ids=ids, use_cache=False).last_hidden_state
            with self.autocast():
                hidden = self.student.model(input_ids=ids, use_cache=False).last_hidden_state
                answers = mask[:, 1:].bool()
                count = int(answers.sum().item())
                if count == 0:
                    continue
                heads = (self.student.lm_head, self.teacher.lm_head)
                kl = chunked_kl_jsd(
                    hidden[:, :-1],
                    taught[:, :-1],
                    *heads,
                    answers,
                    chunk_size=self.cfg.kl_chunk_size,
                )
                kl = kl * count
            scaler.scale(kl / denom).backward()
            total += float(kl.detach()) / denom
        return total

    def _align(self, rows: list[Any], scaler: Any, parts: int) -> float:
        """Stage 1: each new layer learns to give what the attention it replaces gives, on the
        original's own inputs, one layer at a time as the original runs."""
        import torch

        layers = self.student.model.layers
        share = float(max(1, len(self.linear)))
        lost = [0.0]

        def learn(index: int, args: Any, kwargs: Any, out: Any) -> None:
            seen = kwargs.get("hidden_states", args[0] if args else None).detach()
            wanted = (out[0] if isinstance(out, tuple) else out).detach()
            with torch.enable_grad(), self.autocast():
                made = layers[index].linear_attn(seen)
            with torch.enable_grad():
                loss = ((made.float() - wanted.float()).pow(2).mean(-1) + 1e-12).sqrt().mean()
                scaler.scale(loss / (share * parts)).backward()
            lost[0] += float(loss.detach()) / share

        hooks = [
            self.teacher.model.layers[i].self_attn.register_forward_hook(
                lambda _m, args, kwargs, out, i=i: learn(i, args, kwargs, out), with_kwargs=True
            )
            for i in self.linear
        ]
        try:
            with torch.no_grad(), self.autocast():
                self.teacher.model(input_ids=torch.tensor(rows, device=self.dev), use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        return lost[0] / parts


def _optimizer(
    run: _Run, stage: str, steps: int, mixer: list[Any], main: list[Any]
) -> tuple[Any, Any]:
    import torch

    named = (("mixer", mixer), ("main", main))
    groups = [{"params": params, "name": name, "lr": 1.0} for name, params in named if params]
    options = {"betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.1 if stage == "chat" else 0.0}
    if run.opt == "adamw8bit":
        optimizer = importlib.import_module("bitsandbytes").optim.AdamW8bit(groups, **options)
    else:
        fused = {"fused": True} if run.dev.type == "cuda" else {}
        optimizer = torch.optim.AdamW(groups, **options, **fused)
    rates = [lambda s, n=g["name"]: _stage_lrs(stage, s, steps, run.cfg)[n] for g in groups]
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, rates)


def _progress(run: _Run, row: dict[str, Any]) -> None:
    from actuator.cli.live import _duration

    print(
        f"  Stage {row['stage_index']}/{row['stages']} step {row['step']}/{row['steps']} "
        f"loss={row['loss']:.4g} {row['tokens_per_second']:,.0f} tok/s ETA {_duration(row['eta_s'])}",
        flush=True,
    )
    with (run.out / "progress.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(row) + "\n")


def _train_stage(run: _Run, plan: dict[str, Any], plans: list[dict[str, Any]], resume: Any) -> None:
    """Train one stage to its end, checkpointing every ``checkpoint_minutes`` or on stop."""
    import torch

    stage = plan["stage"]
    steps = plan["steps"]
    mixer, main = run.trainable(stage)
    params = mixer + main
    run.place(stage, params)
    optimizer, schedule = _optimizer(run, stage, steps, mixer, main)
    scaled = run.dev.type == "cuda" and run.compute == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=scaled)
    step = 0
    if resume:
        step = int(resume["step"])
        saved = run.out / "checkpoint" / "trainer.pt"
        if saved.is_file():
            trainer = torch.load(saved, map_location=run.dev, weights_only=True)
            optimizer.load_state_dict(trainer["opt"])
            schedule.load_state_dict(trainer["sched"])
            if scaled and "scaler" in trainer:
                scaler.load_state_dict(trainer["scaler"])
        if resume.get("data"):
            run.feeder.restore(resume["data"])
    cuda = run.dev.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(run.dev)
    per_step = plan["tokens_per_step"]
    micro = int(plan.get("micro", 1))
    index = [p["stage"] for p in plans].index(stage) + 1
    began = time.monotonic()
    printed = speed = peak = loss = 0.0
    failed = 0
    while step < steps:
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        chat_only = stage == "chat"
        blocks = [
            [run.feeder.next_block(plan["seq_len"], chat_only=chat_only) for _ in range(micro)]
            for _ in range(plan["batch"] // micro)
        ]
        if any(b is None for batch in blocks for b in batch):
            raise ActuatorRefusal(f"convert: {stage} data ran out at step {step}.")
        got = run.step_loss(stage, blocks, scaler)
        learned = any(p.grad is not None for p in params)
        if learned:
            scaler.unscale_(optimizer)
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not math.isfinite(got) or (not scaled and not math.isfinite(norm)):
            optimizer.zero_grad(set_to_none=True)
            failed += 1
            if failed >= 3:
                raise ActuatorRefusal(
                    f"convert: {stage} non-finite {failed} steps in a row (step {step + 1})."
                )
            continue
        before = scaler.get_scale()
        if learned:
            scaler.step(optimizer)
            scaler.update()
        if scaled and scaler.get_scale() < before:
            continue
        failed = 0
        schedule.step()
        loss = got
        step += 1
        now = time.monotonic()
        rate = per_step / max(1e-9, now - started)
        speed = rate if speed == 0.0 else 0.8 * speed + 0.2 * rate
        mem = torch.cuda.max_memory_allocated(run.dev) / _GIB if cuda else None
        peak = max(peak, mem or 0.0)
        if now - printed >= 30 or step == steps or step <= 2:
            printed = now
            left = (steps - step) * per_step / max(1e-9, speed)
            row = {
                "time": round(time.time(), 3),
                "stage": stage,
                "stage_index": index,
                "stages": len(plans),
                "step": step,
                "steps": steps,
                "tokens": step * per_step,
                "stage_tokens": steps * per_step,
                "loss": loss,
                "tokens_per_second": round(speed, 1),
                "eta_s": round(left, 1),
                "run_eta_s": round(left, 1) if index == len(plans) else None,
                "memory_gib": None if mem is None else round(mem, 2),
            }
            _progress(run, row)
        due = now - run.last_save >= run.cfg.checkpoint_minutes * 60 or run.stop is not None
        if due and step < steps:
            run.elapsed[stage] = run.elapsed.get(stage, 0.0) + now - began
            began = now
            trainer = {"opt": optimizer.state_dict(), "sched": schedule.state_dict()}
            trainer |= {"scaler": scaler.state_dict()} if scaled else {}
            place = {"stage": stage, "step": step, "data": run.feeder.state(), "done": False}
            run.save(place, trainer)
            if run.stop is not None:
                raise Stopped(run.stop, f"{stage} step {step} of {steps}")
    run.elapsed[stage] = run.elapsed.get(stage, 0.0) + time.monotonic() - began
    run.reports[stage] = {
        "steps": steps,
        "tokens": steps * per_step,
        "tokens_per_second": round(speed, 1),
        "peak_memory_gib": round(peak, 2) if cuda else None,
        "elapsed_sec": round(run.elapsed[stage], 1),
        "final_train_loss": round(loss, 5),
    }
    if run.cfg.grad_checkpointing and stage != "stage1":
        run.student.gradient_checkpointing_disable()


def _save_chat_prompts(
    out: Path, stream: Any, count: int, *, require: bool, hint: str
) -> list[list[dict[str, Any]]]:
    found = [c for c in (_cd.parse_messages(row) for row in stream.heldout()) if c is not None][
        :count
    ]
    if require and not found:
        raise ActuatorRefusal(f"convert: chat data has no conversations; {hint}.")
    if found or require:
        atomic_write_json(out / "chat_check_prompts.json", found, indent=1)
    return found


def run_radlads_conversion(cfg: ConvertConfig) -> dict[str, Any]:
    """Run or resume a conversion; writes ``cfg.out/model`` and ``convert_manifest.json``."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed

    from actuator.doors.convert import kernels

    cfg.validate()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(cfg.device)
    compute = _compute_dtype(cfg.dtype, dev)
    set_seed(cfg.seed)
    bound = kernels.bind(dev, dtype=compute)
    dst, full, kind = _build_target_config(AutoConfig.from_pretrained(cfg.model), cfg)
    opt, micro, est, _ = _plan_memory(dst, cfg, dev, kind.startswith("qwen3"))
    run = _Run(cfg, out, dev, compute, opt)
    run.linear = [i for i, x in enumerate(dst.layer_types) if x == "linear_attention"]
    plans = _stage_plan(cfg, len(run.linear), micro)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    print(
        f"  Convert {cfg.model} -> {len(run.linear)} Gated DeltaNet + {len(full)} full-attn "
        f"(~{est['peak_gib']:.1f} GiB, {run.opt}); {kernels.sentence(bound)}",
        flush=True,
    )
    began = time.monotonic()
    loaded = compute if dev.type != "cpu" else torch.float32
    run.teacher = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=loaded).eval()
    run.teacher.requires_grad_(False)
    run.student, transfer = build_hybrid_qwen35_from_dense(run.teacher, cfg)
    # Full-attention layers that already compute what the original did stay as they are; a zero
    # output bias the original never had stays zero.
    attention = [run.student.model.layers[i].self_attn for i in full]
    if transfer["exact_step0_full_attn"]:
        run.frozen = {id(p) for attn in attention for p in attn.parameters()}
    elif not transfer["source_has_o_proj_bias"]:
        run.frozen = {id(a.o_proj.bias) for a in attention if a.o_proj.bias is not None}
    resume = run.load(bool(transfer["tied_embeddings"]))
    run.teacher.to(dev)
    web = None
    if cfg.chat_share < 1.0:
        web = _cd.RowStream(cfg.distill_data or DEFAULT_WEB_DATA, reserve=_cd.WEB_RESERVE)
    chat = _cd.RowStream(cfg.chat_data or DEFAULT_CHAT_DATA, reserve=_cd.CHAT_RESERVE)
    needs_chat = cfg.chat_share > 0 or any(p["stage"] == "chat" for p in plans)
    hint = "pass --chat-data or --chat-share 0"
    _save_chat_prompts(out, chat, cfg.chat_check_prompts, require=needs_chat, hint=hint)
    run.feeder = _cd.DataFeeder(tokenizer, web, chat if needs_chat else None, cfg.chat_share)
    if resume and resume.get("data"):
        run.feeder.restore(resume["data"])

    def on_signal(signum: int) -> None:
        run.stop = signum

    try:
        with stoppable(on_signal):
            for plan in plans:
                stage = plan["stage"]
                if stage in run.done:
                    continue
                stage_resume = resume if resume and resume.get("stage") == stage else None
                _train_stage(run, plan, plans, stage_resume)
                run.done.add(stage)
                resume = None
                ended = {
                    "stage": stage,
                    "step": plan["steps"],
                    "done": False,
                    "data": run.feeder.state(),
                }
                run.save(ended)
                if run.stop is not None:
                    raise Stopped(run.stop, f"{stage} step {plan['steps']} of {plan['steps']}")
    except torch.cuda.OutOfMemoryError as why:
        raise ActuatorRefusal(
            f"convert: CUDA out of memory ({str(why)[:200]}). Retry with --micro-batch 1 or "
            "--stage2-mode linear_only.",
            code="out_of_memory",
        ) from why
    run.teacher = None
    saved_as = {"fp32": torch.float32, "fp16": torch.float16}.get(cfg.dtype, torch.bfloat16)
    folder = out / "model"
    _save_model(run.student, tokenizer, folder, saved_as)
    manifest = {
        "schema_version": 2,
        "block_spec": CONVERT_BLOCK_SPEC,
        "source_model": cfg.model,
        "output_model_dir": str(folder),
        "device": str(dev),
        "optimizer": run.opt,
        "kernels": bound,
        "transfer": transfer,
        "kv_cache_reduction_factor": round(len(dst.layer_types) / len(full), 2) if full else None,
        "plan": plans,
        "stages": run.reports,
        "elapsed_sec": round(time.monotonic() - began, 1),
        "trained_sec": round(sum(run.elapsed.values()), 1),
    }
    atomic_write_json(out / "convert_manifest.json", manifest)
    run.save({"stage": "saved", "step": 0, "done": True})
    run.student = None
    _release(str(dev))
    return manifest


def chat_check_conversations(out: Path, cfg: ConvertConfig) -> list[list[dict[str, Any]]]:
    """The held-out conversations the chat check asks both models, saved for a rerun."""
    try:
        saved = json.loads((out / "chat_check_prompts.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = None
    if isinstance(saved, list) and len(saved) >= cfg.chat_check_prompts:
        return saved[: cfg.chat_check_prompts]
    stream = _cd.RowStream(cfg.chat_data or DEFAULT_CHAT_DATA, reserve=_cd.CHAT_RESERVE)
    hint = "pass --chat-data or --skip-chat-check"
    return _save_chat_prompts(out, stream, cfg.chat_check_prompts, require=True, hint=hint)


def _save_model(student: Any, tokenizer: Any, model_dir: Path, dtype: Any) -> None:
    import torch

    student.to("cpu").eval()
    for name, param in student.named_parameters():
        param.requires_grad_(False)
        wanted = torch.float32 if name.endswith("A_log") else dtype
        if param.dtype != wanted:
            param.data = param.data.to(wanted)
    if getattr(student.config, "tie_word_embeddings", False):
        student.tie_weights()
    student.config.dtype = str(dtype).replace("torch.", "")
    shutil.rmtree(model_dir, ignore_errors=True)
    model_dir.mkdir(parents=True)
    student.save_pretrained(str(model_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(model_dir))
    config_file = model_dir / "config.json"
    saved = json.loads(config_file.read_text(encoding="utf-8"))
    rotary = (saved.get("rope_parameters") or {}).get("partial_rotary_factor")
    if rotary is not None and saved.get("partial_rotary_factor") != rotary:
        atomic_write_json(config_file, {**saved, "partial_rotary_factor": rotary})


def finished(out: Path) -> bool:
    state = read_checkpoint_state(out / "checkpoint")
    return bool(state and state.get("done"))

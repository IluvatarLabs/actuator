"""RADLADS stage training loop, schedules, checkpoint state, and held-out evaluation."""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
import shutil
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.doors.convert import ConvertConfig, read_checkpoint_state
from actuator.doors.convert._plan import _GIB
from actuator.errors import ActuatorRefusal

if TYPE_CHECKING:
    import torch
    from torch import nn

_LOG = logging.getLogger(__name__)

WARMUP_STEPS = 50
ADAM_BETAS = (0.9, 0.95)
ADAM_EPS = 1e-8
CLIP_NORM = 1.0
CHAT_WEIGHT_DECAY = 0.1
RADLADS_WEIGHT_DECAY = 0.0
STAGE2_MIXER_WAIT = 0.833
STAGE2_MIXER_END = 0.875
NONFINITE_STEPS = 3


class Stopped(Exception):
    """The run was asked to stop (Ctrl-C or SIGTERM) and saved a checkpoint first."""

    def __init__(self, signum: int, where: str) -> None:
        super().__init__(where)
        self.signum = signum
        self.where = where


def radlads_lr(
    step: int, total: int, *, lr_init: float, lr_final: float, wait: float = 0.0, end: float = 1.0
) -> float:
    """Quarter-cosine schedule between ``wait`` and ``end`` with linear warmup from 1%."""
    warmup = min(WARMUP_STEPS, max(1, total // 10))
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    lr_progress = min(1.0, max(0.0, (progress - wait) / (end - wait)))
    lr = lr_final + (lr_init - lr_final) * math.cos(math.pi / 2 * lr_progress)
    if step < warmup:
        lr *= 0.01 + 0.99 * step / warmup
    return lr


def wsd_lr(step: int, total: int, *, peak: float) -> float:
    """Warmup-stable-decay schedule (10% warmup, 10% linear decay to 2% floor)."""
    warm = max(1, int(total * 0.1))
    decay = max(1, int(total * 0.1))
    floor = 0.02
    if step < warm:
        return peak * (step + 1) / warm
    if step >= total - decay:
        frac = max(0.0, (total - step) / decay)
        return peak * (floor + (1.0 - floor) * frac)
    return peak


def _stage_lrs(stage: str, at: int, steps: int, cfg: ConvertConfig) -> dict[str, float]:
    if stage == "stage1":
        lr = radlads_lr(at, steps, lr_init=cfg.stage1_lr, lr_final=cfg.stage1_lr_final)
        return {"mixer": lr, "main": lr}
    if stage == "stage2":
        return {
            "mixer": radlads_lr(
                at,
                steps,
                lr_init=cfg.stage2_mixer_lr,
                lr_final=cfg.stage2_lr,
                wait=STAGE2_MIXER_WAIT,
                end=STAGE2_MIXER_END,
            ),
            "main": radlads_lr(at, steps, lr_init=cfg.stage2_lr, lr_final=cfg.stage2_lr),
        }
    lr = wsd_lr(at, steps, peak=cfg.chat_lr)
    return {"mixer": lr, "main": lr}


def _stage_scope(
    student: nn.Module,
    stage: str,
    cfg: ConvertConfig,
    linear_idx: list[int],
    full_idx: list[int],
    kept_exact: bool = True,
    freeze_o_proj_bias: bool = False,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Select ``(mixer, main)`` trainable parameters for ``stage`` and freeze all others."""
    layers = student.model.layers
    for p in student.parameters():
        p.requires_grad_(False)
    mixer = [p for i in linear_idx for p in layers[i].linear_attn.parameters()]
    main: list[nn.Parameter] = []
    if stage == "stage2" and cfg.stage2_mode == "linear_only":
        for layer in layers:
            main += list(layer.input_layernorm.parameters()) + list(
                layer.post_attention_layernorm.parameters()
            )
        main += list(student.model.norm.parameters())
    elif stage in ("stage2", "chat"):
        embed = student.model.embed_tokens.weight
        tied = student.lm_head.weight is embed
        skip = {id(embed)}
        if kept_exact:
            skip |= {id(p) for i in full_idx for p in layers[i].self_attn.parameters()}
        elif freeze_o_proj_bias:
            for i in full_idx:
                ob = getattr(layers[i].self_attn.o_proj, "bias", None)
                if ob is not None:
                    skip.add(id(ob))
        if stage == "stage2" and not tied:
            skip.discard(id(embed))
        seen = {id(p) for p in mixer}
        for p in student.parameters():
            if id(p) not in skip and id(p) not in seen:
                main.append(p)
                seen.add(id(p))
    for p in mixer + main:
        p.requires_grad_(True)
    return mixer, main


def _set_dtypes(module: nn.Module, compute: torch.dtype) -> None:
    """Keep FP32 masters for trainable weights and 1D vectors; cast frozen matrices to ``compute``."""
    import torch

    for p in module.parameters():
        want = torch.float32 if (p.requires_grad or p.dim() < 2) else compute
        if p.dtype != want:
            p.data = p.data.to(want)


def _make_optimizer(
    groups: list[dict[str, Any]], name: str, device: torch.device, weight_decay: float
) -> torch.optim.Optimizer:
    import torch

    groups = [g for g in groups if g["params"]]
    if name == "adamw8bit":
        bnb = importlib.import_module("bitsandbytes")
        return bnb.optim.AdamW8bit(
            groups, betas=ADAM_BETAS, eps=ADAM_EPS, weight_decay=weight_decay
        )
    kwargs: dict[str, Any] = {"betas": ADAM_BETAS, "eps": ADAM_EPS, "weight_decay": weight_decay}
    if device.type == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW(groups, **kwargs)


def _autocast(device: torch.device, dtype: torch.dtype) -> Any:
    import torch

    if dtype == torch.float32:
        return lambda: torch.autocast(device_type=device.type, enabled=False)
    return lambda: torch.autocast(device_type=device.type, dtype=dtype)


def _chunked_kl_backward(
    t_hidden: torch.Tensor,
    s_hidden: torch.Tensor,
    t_head: torch.Tensor,
    s_head: torch.Tensor,
    mask: torch.Tensor,
    *,
    chunk: int,
    denom: float,
    autocast: Any,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    """Chunked forward KL(teacher || student) backpropagated through lm_head without full [B,T,V] logits."""
    import torch
    import torch.nn.functional as F

    t_h = t_hidden[:, :-1, :].reshape(-1, t_hidden.shape[-1])
    s_h = s_hidden[:, :-1, :].reshape(-1, s_hidden.shape[-1])
    keep = mask[:, 1:].reshape(-1).nonzero(as_tuple=True)[0]
    if keep.numel() == 0:
        return 0.0
    t_h = t_h.index_select(0, keep)
    s_sel = s_h.index_select(0, keep)
    leaf = s_sel.detach().requires_grad_(True)
    total = 0.0
    with autocast():
        for start in range(0, leaf.shape[0], chunk):
            end = min(leaf.shape[0], start + chunk)
            with torch.no_grad():
                t_logp = F.log_softmax(F.linear(t_h[start:end], t_head).float(), dim=-1)
            s_logp = F.log_softmax(F.linear(leaf[start:end], s_head).float(), dim=-1)
            kl = (t_logp.exp() * (t_logp - s_logp)).sum()
            total += float(kl.detach())
            loss = kl / denom
            (scaler.scale(loss) if scaler is not None else loss).backward()
    s_sel.backward(leaf.grad)
    return total


class _StageSource:
    """Bundle stage block iterator with mixture/chat stream state for checkpointing."""

    def __init__(self, blocks: Any, mixture: Any, chat: Any = None) -> None:
        self.blocks = blocks
        self.mixture = mixture
        self.chat = chat if mixture.chat is None else None

    def block(self) -> Any:
        return self.blocks.block()

    def state(self) -> dict[str, Any]:
        state = {"blocks": self.blocks.state(), "mixture": self.mixture.state()}
        if self.chat is not None:
            state["chat"] = self.chat.state()
        return state

    def restore(self, state: dict[str, Any]) -> None:
        self.blocks.restore(state["blocks"])
        self.mixture.restore(state["mixture"])
        if self.chat is not None and state.get("chat") is not None:
            self.chat.restore(state["chat"])


def _written(write: Any, path: Path) -> None:
    write()
    with path.open("rb") as fh:
        os.fsync(fh.fileno())


class _Run:
    """Conversion run state: signals, progress logging, and crash-safe checkpoint rotation."""

    def __init__(
        self,
        cfg: ConvertConfig,
        device: torch.device,
        compute: torch.dtype,
        out: Path,
        optimizer: str,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.compute = compute
        self.out = out
        self.optimizer_name = optimizer
        self.ckpt_dir = out / "checkpoint"
        self.progress_path = out / "progress.jsonl"
        self.stop_signal: int | None = None
        self.last_ckpt = time.monotonic()
        self.speeds: dict[str, float] = {}
        self.peaks: dict[str, float] = {}
        self.reports: dict[str, Any] = {}
        self.elapsed: dict[str, float] = {}
        self.done_stages: set[str] = set()
        self.kept_exact = True
        self.freeze_o_proj_bias = False
        self.stage: str | None = None
        self.at: tuple[str, int] | None = None
        self.micro: dict[str, int] = {}

    def install_signals(self) -> dict[int, Any]:
        previous = {}

        def ask(signum: int, _frame: Any) -> None:
            if self.stop_signal is not None:
                raise KeyboardInterrupt
            self.stop_signal = signum
            print(
                f"\n  Stopping after this step and saving a checkpoint (signal {signum}); "
                "press Ctrl-C again to stop without one.",
                flush=True,
            )

        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, ask)
        return previous

    def emit(self, row: dict[str, Any]) -> None:
        with self.progress_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"time": round(time.time(), 3), **row}) + "\n")

    def save(
        self,
        student: nn.Module,
        opt: torch.optim.Optimizer | None,
        state: dict[str, Any],
        *,
        scaler: torch.amp.GradScaler | None = None,
    ) -> None:
        import torch

        tmp = self.out / "checkpoint.tmp"
        old = self.out / "checkpoint.old"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        names = ["student.pt"]
        _written(lambda: torch.save(student.state_dict(), tmp / "student.pt"), tmp / "student.pt")
        if opt is not None:
            names.append("optimizer.pt")
            _written(
                lambda: torch.save(opt.state_dict(), tmp / "optimizer.pt"), tmp / "optimizer.pt"
            )
        if scaler is not None and scaler.is_enabled():
            names.append("scaler.pt")
            _written(lambda: torch.save(scaler.state_dict(), tmp / "scaler.pt"), tmp / "scaler.pt")
        payload = {
            **state,
            "files": list(names),
            "fingerprint": self.cfg.fingerprint(),
            "speeds": self.speeds,
            "peaks": self.peaks,
            "reports": self.reports,
            "elapsed": self.elapsed,
            "optimizer_name": self.optimizer_name,
            "done_stages": sorted(self.done_stages),
            "saved_at": time.time(),
        }
        _written(
            lambda: (tmp / "state.json").write_text(json.dumps(payload) + "\n", encoding="utf-8"),
            tmp / "state.json",
        )
        try:
            fd = os.open(tmp, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError as exc:
            _LOG.debug("directory fsync skipped for %s: %s", tmp, exc)
        if self.ckpt_dir.exists():
            shutil.rmtree(old, ignore_errors=True)
            self.ckpt_dir.rename(old)
        tmp.rename(self.ckpt_dir)
        shutil.rmtree(old, ignore_errors=True)
        self.last_ckpt = time.monotonic()

    def load_state(self) -> dict[str, Any] | None:
        state = read_checkpoint_state(self.ckpt_dir)
        if state is None:
            for beside in (self.out / "checkpoint.tmp", self.out / "checkpoint.old"):
                found = read_checkpoint_state(beside)
                if found is not None:
                    if self.ckpt_dir.exists():
                        self.ckpt_dir.rename(self.out / f"checkpoint.unreadable-{int(time.time())}")
                    beside.rename(self.ckpt_dir)
                    state = found
                    print(
                        f"  Restored the checkpoint an interrupted save left in {beside.name} "
                        f"(at {state.get('stage')} step {state.get('step')}).",
                        flush=True,
                    )
                    break
            if state is None:
                if self.ckpt_dir.exists():
                    raise ActuatorRefusal(
                        f"convert: the checkpoint in {self.ckpt_dir} cannot be read (its state.json "
                        "is missing or damaged, and neither checkpoint.tmp nor checkpoint.old "
                        f"beside it is whole). Pass a new --out to convert again; the model saved "
                        f"in {self.out / 'model'}, if any, is untouched. Nothing was changed."
                    )
                return None
        theirs = state.get("fingerprint", {})
        mine = self.cfg.fingerprint()
        differ = sorted(k for k in set(theirs) | set(mine) if theirs.get(k) != mine.get(k))
        if differ:
            shown = ", ".join(
                f"{k}: {theirs.get(k)!r} then, {mine.get(k)!r} now" for k in differ[:6]
            )
            raise ActuatorRefusal(
                f"convert: {self.out} holds a conversion checkpoint made with other settings "
                f"({shown}). Re-run with the same settings to continue it, or pass a new --out. Nothing was changed."
            )
        self.speeds = dict(state.get("speeds") or {})
        self.peaks = dict(state.get("peaks") or {})
        self.reports = dict(state.get("reports") or {})
        self.elapsed = dict(state.get("elapsed") or {})
        self.done_stages = set(state.get("done_stages") or [])
        return state


def _blocks_to_tensor(rows: list[list[int]], device: torch.device) -> torch.Tensor:
    import torch

    return torch.tensor(rows, dtype=torch.long, device=device)


def _eval_stage1(
    teacher: nn.Module,
    student: nn.Module,
    linear_idx: list[int],
    blocks: list[list[int]],
    device: torch.device,
    autocast: Any,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    l2: list[float] = []
    cos: list[float] = []
    hooks = []

    def make(i: int) -> Any:
        def hook(_m: nn.Module, args: tuple, kwargs: dict, output: Any) -> None:
            x = kwargs.get("hidden_states", args[0] if args else None)
            y_t = (output[0] if isinstance(output, tuple) else output).float()
            with autocast():
                y_s = student.model.layers[i].linear_attn(x.detach())
            y_s = y_s.float()
            l2.append(float(((y_s - y_t).pow(2).mean(-1) + 1e-12).sqrt().mean()))
            cos.append(float(F.cosine_similarity(y_s, y_t, dim=-1).mean()))

        return hook

    with torch.no_grad():
        try:
            for i in linear_idx:
                hooks.append(
                    teacher.model.layers[i].self_attn.register_forward_hook(
                        make(i), with_kwargs=True
                    )
                )
            for blk in blocks:
                with autocast():
                    teacher.model(input_ids=_blocks_to_tensor([blk], device), use_cache=False)
        finally:
            for h in hooks:
                h.remove()
    if not l2:
        return {"val_l2": None, "val_cosine": None}
    return {"val_l2": sum(l2) / len(l2), "val_cosine": sum(cos) / len(cos)}


def _eval_kl(
    teacher: nn.Module,
    student: nn.Module,
    blocks: list[tuple[list[int], list[int]]],
    device: torch.device,
    autocast: Any,
    chunk: int,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    kl = ce = t_ce = 0.0
    n = 0
    with torch.no_grad():
        for ids, mask in blocks:
            x = _blocks_to_tensor([ids], device)
            m = torch.tensor(mask[1:], device=device).bool()
            with autocast():
                s_h = student.model(input_ids=x, use_cache=False).last_hidden_state[0, :-1][m]
                t_h = teacher.model(input_ids=x, use_cache=False).last_hidden_state[0, :-1][m]
            y = x[0, 1:][m]
            for s in range(0, y.numel(), chunk):
                e = min(y.numel(), s + chunk)
                with autocast():
                    sl = F.linear(s_h[s:e], student.lm_head.weight)
                    tl = F.linear(t_h[s:e], teacher.lm_head.weight)
                s_logp = F.log_softmax(sl.float(), -1)
                t_logp = F.log_softmax(tl.float(), -1)
                kl += float((t_logp.exp() * (t_logp - s_logp)).sum())
                ce += float(F.nll_loss(s_logp, y[s:e], reduction="sum"))
                t_ce += float(F.nll_loss(t_logp, y[s:e], reduction="sum"))
            n += int(y.numel())
    if n == 0:
        return {
            "val_kl": None,
            "val_ce": None,
            "teacher_val_ce": None,
            "val_ppl": None,
            "teacher_val_ppl": None,
            "val_tokens": 0,
        }
    return {
        "val_kl": kl / n,
        "val_ce": ce / n,
        "teacher_val_ce": t_ce / n,
        "val_ppl": math.exp(min(20.0, ce / n)),
        "teacher_val_ppl": math.exp(min(20.0, t_ce / n)),
        "val_tokens": n,
    }


def _memory_gib(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    import torch

    return torch.cuda.max_memory_allocated(device) / _GIB


def _fmt_tokens(n: float) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}k"
    return str(int(n))


def _duration(seconds: float) -> str:
    from actuator.cli.live import _duration as dur

    return dur(seconds)


def _say_step(
    run: _Run,
    index: int,
    plan_all: list[dict[str, Any]],
    step: int,
    loss: float,
    lrs: dict[str, float],
    tps: float,
) -> None:
    plan = plan_all[index]
    stage = plan["stage"]
    steps = plan["steps"]
    per_step = plan["tokens_per_step"]
    tokens = step * per_step
    total = per_step * steps
    left = (total - tokens) / max(1e-9, tps)
    later = 0.0
    known = True
    for p in plan_all[index + 1 :]:
        speed = run.speeds.get(p["stage"]) or next(
            (
                run.speeds[q["stage"]]
                for q in plan_all
                if q["seq_len"] == p["seq_len"] and q["stage"] in run.speeds
            ),
            None,
        )
        if speed is None:
            known = False
            break
        later += p["steps"] * p["tokens_per_step"] / speed
    lr = (
        f"lr {lrs['mixer']:.2e}"
        if abs(lrs["mixer"] - lrs["main"]) < 1e-15
        else f"lr {lrs['mixer']:.2e} new / {lrs['main']:.2e} rest"
    )
    mem = _memory_gib(run.device)
    parts = [
        f"step {step}/{steps}",
        f"{_fmt_tokens(tokens)} of {_fmt_tokens(total)} tokens",
        f"{'l2' if stage == 'stage1' else 'kl'} {loss:.4g}",
        lr,
        f"{tps:,.0f} tokens/s",
        f"ETA {_duration(left)}",
    ]
    if index + 1 < len(plan_all):
        parts.append(
            f"whole run {_duration(left + later)}" if known else "whole run: not yet timed"
        )
    if mem is not None:
        parts.append(f"{mem:.1f} GiB")
    print(f"  Stage {index + 1}/{len(plan_all)}  " + " · ".join(parts), flush=True)
    run.emit(
        {
            "stage": stage,
            "stage_index": index + 1,
            "stages": len(plan_all),
            "step": step,
            "steps": steps,
            "tokens": tokens,
            "stage_tokens": total,
            "loss": loss,
            "lr": lrs,
            "tokens_per_second": round(tps, 1),
            "eta_s": round(left, 1),
            "run_eta_s": round(left + later, 1) if known else None,
            "memory_gib": None if mem is None else round(mem, 2),
        }
    )


def _say_eval(stage: str, index: int, stages: int, when: str, ev: dict[str, Any]) -> None:
    nothing = "no held-out block to evaluate, so nothing was measured here"
    if stage == "stage1":
        text = (
            f"held-out l2 {ev['val_l2']:.4f} · cosine {ev['val_cosine']:.4f}"
            if ev.get("val_l2") is not None
            else nothing
        )
    else:
        text = (
            f"held-out kl {ev['val_kl']:.4f} nats/token · perplexity {ev['val_ppl']:.2f} "
            f"(teacher {ev['teacher_val_ppl']:.2f})"
            if ev.get("val_kl") is not None
            else nothing
        )
    print(f"  Stage {index + 1}/{stages}  {when}: {text}", flush=True)


@dataclass
class _StageContext:
    run: _Run
    stage: str
    plan: dict[str, Any]
    plan_all: list[dict[str, Any]]
    teacher: Any
    student: Any
    linear_idx: list[int]
    full_idx: list[int]
    source: Any
    val: Any
    resume: dict[str, Any] | None


def _setup_stage(ctx: _StageContext) -> tuple[list[Any], list[Any], Any, Any, int, bool]:
    import torch

    run = ctx.run
    stage = ctx.stage
    student = ctx.student
    cfg = run.cfg
    device = run.device
    compute = run.compute
    mixer, main = _stage_scope(
        student,
        stage,
        cfg,
        ctx.linear_idx,
        ctx.full_idx,
        run.kept_exact,
        freeze_o_proj_bias=run.freeze_o_proj_bias,
    )
    if stage == "stage1":
        student.to("cpu")
        _set_dtypes(student, compute if device.type != "cpu" else torch.float32)
        for i in ctx.linear_idx:
            student.model.layers[i].linear_attn.to(device)
        student.model.layers.train()
    else:
        _set_dtypes(student, compute)
        student.to(device)
        student.train()
        if cfg.grad_checkpointing:
            student.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
    opt = _make_optimizer(
        [{"params": mixer, "name": "mixer"}, {"params": main, "name": "main"}],
        run.optimizer_name,
        device,
        CHAT_WEIGHT_DECAY if stage == "chat" else RADLADS_WEIGHT_DECAY,
    )
    use_scaler = device.type == "cuda" and compute == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    step = 0
    if ctx.resume is not None and ctx.resume.get("stage") == stage:
        step = int(ctx.resume["step"])
        opt_path = run.ckpt_dir / "optimizer.pt"
        if opt_path.is_file():
            opt.load_state_dict(torch.load(opt_path, map_location=device, weights_only=True))
        if use_scaler:
            scaler_path = run.ckpt_dir / "scaler.pt"
            if scaler_path.is_file():
                scaler.load_state_dict(
                    torch.load(scaler_path, map_location=device, weights_only=True)
                )
        ctx.source.restore(ctx.resume["data"])
    run.reports.setdefault(stage, {})
    run.reports[stage]["kept_attention"] = (
        "frozen (exact copies of the source's)"
        if run.kept_exact
        else "trained: not exact copies of the source's (it has no query and key norms)"
    )
    return mixer, main, opt, scaler, step, use_scaler


def _stage1_backward(
    ctx: _StageContext, batches: list[list[Any]], autocast: Any, scaler: Any, accum: int
) -> float:
    import torch

    n_linear = float(max(1, len(ctx.linear_idx)))
    loss_sum = 0.0
    for rows in batches:
        ids = _blocks_to_tensor(rows, ctx.run.device)
        hooks = []
        acc = [0.0]

        def make(i: int) -> Any:
            def hook(_m: Any, args: tuple, kwargs: dict, output: Any) -> None:
                x = kwargs.get("hidden_states", args[0] if args else None)
                y_t = output[0] if isinstance(output, tuple) else output
                with torch.enable_grad(), autocast():
                    y_s = ctx.student.model.layers[i].linear_attn(x.detach())
                with torch.enable_grad():
                    rms = (
                        ((y_s.float() - y_t.detach().float()).pow(2).mean(-1) + 1e-12).sqrt().mean()
                    )
                    scaler.scale(rms / (n_linear * accum)).backward()
                acc[0] += float(rms.detach()) / n_linear

            return hook

        try:
            for i in ctx.linear_idx:
                hooks.append(
                    ctx.teacher.model.layers[i].self_attn.register_forward_hook(
                        make(i), with_kwargs=True
                    )
                )
            with torch.no_grad(), autocast():
                ctx.teacher.model(input_ids=ids, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        loss_sum += acc[0] / accum
    return loss_sum


def _kl_backward(ctx: _StageContext, batches: list[list[Any]], autocast: Any, scaler: Any) -> float:
    import torch

    device = ctx.run.device
    all_masked = all(isinstance(r, tuple) for rows in batches for r in rows)
    denom = float(
        sum(sum(r[1][1:]) for rows in batches for r in rows)
        if all_masked
        else sum(len(r) - 1 for rows in batches for r in rows)
    )
    loss_sum = 0.0
    for rows in batches:
        ids = _blocks_to_tensor([r[0] if isinstance(r, tuple) else r for r in rows], device)
        mask = (
            torch.tensor([r[1] for r in rows], device=device)
            if isinstance(rows[0], tuple)
            else torch.ones_like(ids)
        )
        with torch.no_grad(), autocast():
            t_h = ctx.teacher.model(input_ids=ids, use_cache=False).last_hidden_state
        with autocast():
            s_h = ctx.student.model(input_ids=ids, use_cache=False).last_hidden_state
        loss_sum += _chunked_kl_backward(
            t_h,
            s_h,
            ctx.teacher.lm_head.weight,
            ctx.student.lm_head.weight,
            mask,
            chunk=ctx.run.cfg.kl_chunk_size,
            denom=max(1.0, denom),
            autocast=autocast,
            scaler=scaler,
        ) / max(1.0, denom)
        del t_h, s_h
    return loss_sum


def _skip_nonfinite_step(
    run: _Run,
    stage: str,
    step: int,
    opt: Any,
    scaler: Any,
    *,
    has_grads: bool,
    use_scaler: bool,
    loss_sum: float,
    grad_norm: float,
) -> bool:
    """Drop a non-finite batch without stepping; return True when fp16 GradScaler backed off."""
    prev_scale = scaler.get_scale()
    opt.zero_grad(set_to_none=True)
    if has_grads and use_scaler:
        scaler.update()
    new_scale = scaler.get_scale()
    backed_off = (
        use_scaler and math.isfinite(loss_sum) and new_scale < prev_scale and new_scale >= 1.0
    )
    reason = (
        f"fp16 gradient overflow; loss scale lowered {prev_scale:g} -> {new_scale:g}"
        if backed_off
        else "the loss or the gradient was not finite; no update was made"
    )
    run.emit(
        {
            "stage": stage,
            "at_step": step + 1,
            "skipped_step": reason,
            "loss": loss_sum if math.isfinite(loss_sum) else str(loss_sum),
            "grad_norm": grad_norm if math.isfinite(grad_norm) else str(grad_norm),
        }
    )
    print(
        (
            f"  Step {step + 1} of {stage} skipped: loss {loss_sum}, gradient norm {grad_norm}"
            f" ({reason})."
        ),
        flush=True,
    )
    return backed_off


def _run_stage(ctx: _StageContext) -> dict[str, Any]:
    """Train one conversion stage to its token budget, checkpointing periodically."""
    import torch

    run = ctx.run
    stage = ctx.stage
    plan = ctx.plan
    plan_all = ctx.plan_all
    cfg = run.cfg
    device = run.device
    run.stage = stage
    autocast = _autocast(device, run.compute)
    steps = plan["steps"]
    per_step = plan["tokens_per_step"]
    micro = int(plan.get("micro", 1))
    accum = plan["batch"] // micro
    index = [p["stage"] for p in plan_all].index(stage)
    mixer, main, opt, scaler, step, use_scaler = _setup_stage(ctx)

    def evaluate() -> dict[str, Any]:
        ctx.student.eval()
        try:
            if stage == "stage1":
                return _eval_stage1(
                    ctx.teacher, ctx.student, ctx.linear_idx, ctx.val, device, autocast
                )
            return _eval_kl(ctx.teacher, ctx.student, ctx.val, device, autocast, cfg.kl_chunk_size)
        finally:
            ctx.student.train() if stage != "stage1" else ctx.student.model.layers.train()

    if step == 0:
        run.reports[stage]["init"] = evaluate()
        _say_eval(stage, index, len(plan_all), "before", run.reports[stage]["init"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    eval_every = max(1, steps // 10)
    t_stage = time.monotonic()
    last_print = 0.0
    loss = 0.0
    bad = 0
    window: list[tuple[float, int]] = []
    params = mixer + main

    while step < steps:
        t0 = time.monotonic()
        step_lrs = _stage_lrs(stage, step, steps, cfg)
        for group in opt.param_groups:
            group["lr"] = step_lrs[group["name"]]
        opt.zero_grad(set_to_none=True)
        batches = []
        for _ in range(accum):
            rows = [ctx.source.block() for _ in range(micro)]
            if any(r is None for r in rows):
                raise ActuatorRefusal(f"convert: the {stage} data ran out at step {step}.")
            batches.append(rows)
        loss_sum = (
            _stage1_backward(ctx, batches, autocast, scaler, accum)
            if stage == "stage1"
            else _kl_backward(ctx, batches, autocast, scaler)
        )
        run.at = (stage, step + 1)
        has_grads = any(p.grad is not None for p in params)
        if has_grads:
            scaler.unscale_(opt)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, CLIP_NORM))
        if not (math.isfinite(loss_sum) and math.isfinite(grad_norm)):
            backed_off = _skip_nonfinite_step(
                run,
                stage,
                step,
                opt,
                scaler,
                has_grads=has_grads,
                use_scaler=use_scaler,
                loss_sum=loss_sum,
                grad_norm=grad_norm,
            )
            if not backed_off:
                bad += 1
            if bad >= NONFINITE_STEPS:
                raise ActuatorRefusal(
                    f"convert: the {stage} loss or gradient was not finite on {bad} steps in a row "
                    f"(at step {step + 1}); the last checkpoint is kept in {run.ckpt_dir}. Nothing more was trained."
                )
            continue
        bad = 0
        if has_grads:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        loss = loss_sum
        step = step + 1
        window = (window + [(time.monotonic() - t0, per_step)])[-20:]
        tps = sum(n for _, n in window) / max(1e-9, sum(d for d, _ in window))
        run.speeds[stage] = tps
        if device.type == "cuda":
            run.peaks[stage] = max(run.peaks.get(stage, 0.0), _memory_gib(device) or 0.0)
        now = time.monotonic()
        if now - last_print >= 30 or step == steps or step <= 2:
            last_print = now
            _say_step(
                run, index, plan_all, step, loss, _stage_lrs(stage, step - 1, steps, cfg), tps
            )
        if step % eval_every == 0 and step < steps:
            ev = evaluate()
            run.reports[stage].setdefault("evals", []).append({"step": step, **ev})
            _say_eval(stage, index, len(plan_all), f"step {step}", ev)
        due = (time.monotonic() - run.last_ckpt) >= cfg.checkpoint_minutes * 60
        if (due or run.stop_signal is not None) and step < steps:
            run.elapsed[stage] = run.elapsed.get(stage, 0.0) + (time.monotonic() - t_stage)
            t_stage = time.monotonic()
            run.save(
                ctx.student,
                opt,
                {"stage": stage, "step": step, "data": ctx.source.state(), "done": False},
                scaler=scaler if use_scaler else None,
            )
            print(
                f"  Checkpoint saved at {stage} step {step} of {steps} ({run.ckpt_dir}).",
                flush=True,
            )
            if run.stop_signal is not None:
                raise Stopped(run.stop_signal, f"{stage} step {step} of {steps}")

    run.elapsed[stage] = run.elapsed.get(stage, 0.0) + (time.monotonic() - t_stage)
    final = evaluate()
    run.reports[stage].update(
        {
            "final": final,
            "steps": steps,
            "tokens": steps * per_step,
            "tokens_per_second": round(run.speeds.get(stage, 0.0), 1),
            "peak_memory_gib": round(run.peaks.get(stage, 0.0), 2)
            if device.type == "cuda"
            else None,
            "elapsed_sec": round(run.elapsed.get(stage, 0.0), 1),
            "final_train_loss": round(loss, 5),
        }
    )
    _say_eval(stage, index, len(plan_all), "after", final)
    if cfg.grad_checkpointing and stage != "stage1":
        ctx.student.gradient_checkpointing_disable()
    del opt
    return run.reports[stage]

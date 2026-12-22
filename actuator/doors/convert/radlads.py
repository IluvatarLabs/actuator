"""RADLADS dense-to-hybrid conversion emitting a native ``Qwen3_5ForCausalLM``."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import signal
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.doors.convert import CONVERT_BLOCK_SPEC, DEFAULT_CHAT_DATA, ConvertConfig
from actuator.doors.convert._plan import (
    STAGES as STAGES,
    _build_target_qwen35_config,
    _choose_optimizer,
    _compute_dtype as _compute_dtype,
    _micro,
    _oom_refusal,
    _pass_room,
    _resolve_device as _resolve_device,
    _room_words,
    _sources,
    _stage_plan,
    _validate_source_config,
    build_hybrid_qwen35_from_dense as build_hybrid_qwen35_from_dense,
    estimate_memory as estimate_memory,
    inspect_config_and_plan as inspect_config_and_plan,
)
from actuator.doors.convert._train import (
    ADAM_BETAS as ADAM_BETAS,
    ADAM_EPS as ADAM_EPS,
    CHAT_WEIGHT_DECAY as CHAT_WEIGHT_DECAY,
    CLIP_NORM as CLIP_NORM,
    NONFINITE_STEPS as NONFINITE_STEPS,
    RADLADS_WEIGHT_DECAY as RADLADS_WEIGHT_DECAY,
    STAGE2_MIXER_END as STAGE2_MIXER_END,
    STAGE2_MIXER_WAIT as STAGE2_MIXER_WAIT,
    WARMUP_STEPS as WARMUP_STEPS,
    Stopped as Stopped,
    _fmt_tokens,
    _Run as _Run,
    _run_stage,
    _stage_scope as _stage_scope,
    _StageContext,
    _StageSource,
    radlads_lr as radlads_lr,
    wsd_lr as wsd_lr,
)
from actuator.errors import ActuatorRefusal

if TYPE_CHECKING:
    import torch
    from torch import nn


def _held_out(renderer: Any, web: Any, chat: Any, cfg: ConvertConfig) -> dict[str, Any]:
    """Build per-stage validation blocks and chat-check conversations from held-out rows."""
    from actuator.doors.convert.data import (
        ChatBlocks,
        ListStream,
        Mixture,
        Packer,
        heldout_chat_rows,
    )

    web_rows = web.heldout() if web is not None else []
    chat_rows = chat.heldout() if chat is not None else []
    gate_rows, val_chat_rows = heldout_chat_rows(chat_rows, cfg.chat_check_prompts)
    out: dict[str, Any] = {
        "gate_rows": gate_rows,
        "web_rows": len(web_rows),
        "chat_rows": len(chat_rows),
    }
    for stage in ("stage1", "stage2"):
        mix = Mixture(
            renderer,
            ListStream(web_rows) if web is not None else None,
            ListStream(val_chat_rows) if chat is not None and val_chat_rows else None,
            share=cfg.chat_share,
        )
        packer = Packer(mix.next_doc, getattr(cfg, f"{stage}_seq_len"))
        blocks = []
        while len(blocks) < cfg.val_blocks and (blk := packer.block()) is not None:
            blocks.append(blk if stage == "stage1" else (blk, [1] * len(blk)))
        out[stage] = blocks
    chat_val = []
    if val_chat_rows:
        cb = ChatBlocks(renderer, ListStream(val_chat_rows), cfg.chat_seq_len)
        while len(chat_val) < cfg.val_blocks and (blk := cb.block()) is not None:
            chat_val.append(blk)
    out["chat"] = chat_val
    return out


def _print_run_banner(
    run: _Run,
    renderer: Any,
    plan_all: list[dict[str, Any]],
    est: dict[str, Any],
    free: float | None,
    kernel_report: dict[str, Any],
    layer_types: list[str],
    resume: dict[str, Any] | None,
) -> None:
    from actuator.cli._render import labelled
    from actuator.doors.convert import kernels
    from actuator.doors.convert.data import describe_source

    cfg = run.cfg
    device = run.device
    src = _sources(cfg)
    n_linear = sum(1 for t in layer_types if t == "linear_attention")
    n_full = len(layer_types) - n_linear
    kv = "no KV cache" if not n_full else f"KV cache {len(layer_types) / n_full:.1f}x smaller"
    for line in labelled(
        "Convert",
        [
            (
                f"{cfg.model} into a hybrid: {n_linear} Gated DeltaNet layers + {n_full} "
                f"full-attention layers ({kv})"
            )
        ],
    ):
        print(line, flush=True)
    plan_lines = [
        f"stage {n}  {p['what']:<22} {_fmt_tokens(p['tokens'])} tokens at {p['seq_len']:,} "
        f"({p['steps']:,} steps of {p['tokens_per_step']:,} tokens, {p['micro']} "
        f"{'sequence' if p['micro'] == 1 else 'sequences'} a pass)"
        for n, p in enumerate(plan_all, 1)
    ] or [
        "nothing to train (no layer is converted)"
        if not n_linear
        else (
            "nothing to train (every stage has 0 tokens): the new layers keep their starting "
            "weights"
        )
    ]
    for line in labelled("Plan", plan_lines):
        print(line, flush=True)
    think = "thinking on and off" if renderer.thinking else "its template has no thinking switch"
    data_line = (
        f"{100 - cfg.chat_share * 100:.0f}% {describe_source(src['web'])}, "
        f"{cfg.chat_share * 100:.0f}% {describe_source(src['chat'])} through the model's chat template "
        f"({think}); streamed; documents separated by {renderer.separator}"
    )
    for line in labelled("Data", [data_line]):
        print(line, flush=True)
    opt_words = {"adamw": "AdamW", "adamw8bit": "8-bit AdamW"}[run.optimizer_name]
    mem_line = (
        f"about {est['peak_gib']:.1f} GiB at its peak (float32 master weights, {opt_words})"
        + (f"; {_room_words(device, free)} ({device})" if free is not None else f" on {device}")
    )
    for line in labelled("Memory", [mem_line]):
        print(line, flush=True)
    for line in labelled("Kernels", [kernels.sentence(kernel_report)]):
        print(line, flush=True)
    if resume is not None:
        where = (
            "saving the model"
            if resume.get("done")
            else f"{resume.get('stage')} step {resume.get('step')}"
        )
        for line in labelled(
            "Resume", [f"continuing from the checkpoint at {where} ({run.ckpt_dir})"]
        ):
            print(line, flush=True)


def _load_teacher_and_student(
    run: _Run, micro: dict[str, int], resume: dict[str, Any] | None
) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM

    cfg = run.cfg
    device = run.device
    compute = run.compute
    print(f"  Loading {cfg.model} ...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        cfg.model, dtype=compute if device.type != "cpu" else torch.float32
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student, transfer_info = build_hybrid_qwen35_from_dense(teacher, cfg)
    run.kept_exact = bool(transfer_info["exact_step0_full_attn"])
    run.freeze_o_proj_bias = not bool(transfer_info.get("source_has_o_proj_bias", False))
    run.micro = dict(micro)
    if resume is not None:
        sd = torch.load(run.ckpt_dir / "student.pt", map_location="cpu", weights_only=True)
        for name, p in student.named_parameters():
            if name in sd:
                p.data = sd[name].to(p.device)
        missing = [n for n, _ in student.named_parameters() if n not in sd]
        if missing and not (missing == ["lm_head.weight"] and transfer_info["tied_embeddings"]):
            raise ActuatorRefusal(f"convert: the checkpoint lacks {missing[:3]}; pass a new --out.")
        if transfer_info["tied_embeddings"]:
            student.tie_weights()
    teacher.to(device)
    return teacher, student, transfer_info


def _save_and_write_manifest(
    run: _Run,
    student: Any,
    tokenizer: Any,
    meta: dict[str, Any],
) -> dict[str, Any]:
    import torch

    cfg = run.cfg
    out = run.out
    device = run.device
    compute = run.compute
    model_dir = out / "model"
    out_dtype = (
        torch.float32
        if cfg.dtype == "fp32"
        else (torch.float16 if cfg.dtype == "fp16" else torch.bfloat16)
    )
    _save_model(student, tokenizer, model_dir, out_dtype)
    config_sha = hashlib.sha256((model_dir / "config.json").read_bytes()).hexdigest()
    renderer = meta["renderer"]
    mixture = meta["mixture"]
    held = meta["held"]
    full_idx = meta["full_idx"]
    layer_types = meta["layer_types"]
    plan_all = meta["plan_all"]
    manifest = {
        "schema_version": 2,
        "block_spec": CONVERT_BLOCK_SPEC,
        "source_model": cfg.model,
        "output_model_dir": str(model_dir),
        "device": str(device),
        "compute_dtype": str(compute).replace("torch.", ""),
        "precision": (
            "float32 master weights for trainable parameters, frozen parameters and compute in "
        )
        + str(compute).replace("torch.", "")
        + " (autocast)",
        "saved_dtype": str(out_dtype).replace("torch.", "")
        + " (A_log float32, as Qwen3.5 checkpoints store it)",
        "optimizer": run.optimizer_name,
        "kernels": meta["kernel_report"],
        "memory_estimate": meta["est"],
        "free_gib_at_start": None if meta["free"] is None else round(meta["free"], 2),
        "data": {
            **_sources(cfg),
            "separator": renderer.separator,
            "chat_template_thinking_switch": renderer.thinking,
            "tokens_seen": mixture.tokens,
            "chat_rows_rendered": mixture.chat_rows,
            "rows_skipped": mixture.skipped,
            "heldout_rows": {"web": held["web_rows"], "chat": held["chat_rows"]},
        },
        "transfer": meta["transfer_info"],
        "kv_cache_reduction_factor": None
        if not full_idx
        else round(len(layer_types) / len(full_idx), 2),
        "config_sha256": config_sha,
        "plan": plan_all,
        "stages": run.reports,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "elapsed_sec": round(time.monotonic() - meta["t_start"], 1),
        "trained_sec": round(sum(run.elapsed.values()), 1),
    }
    (out / "convert_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    run.save(
        student,
        None,
        {"stage": "saved", "step": 0, "done": True, "done_stages": [p["stage"] for p in plan_all]},
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  Saved the converted model to {model_dir}.", flush=True)
    return manifest


def run_radlads_conversion(cfg: ConvertConfig) -> dict[str, Any]:
    """Run, or continue, the conversion and write ``cfg.out/model`` and its manifest."""
    import torch

    cfg.validate()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(cfg.device)
    compute = _compute_dtype(cfg.dtype, device)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    from actuator.doors.convert import kernels

    kernel_report = kernels.bind(device, dtype=compute)
    from transformers import AutoConfig, AutoTokenizer

    from actuator.doors.convert.data import (
        ChatBlocks,
        Mixture,
        Packer,
        Renderer,
        RowStream,
        gate_prompts,
    )

    geom = _validate_source_config(AutoConfig.from_pretrained(cfg.model), cfg.model)
    dst_cfg, full_layers, layer_types = _build_target_qwen35_config(geom, cfg)
    optimizer, est, free = _choose_optimizer(geom, dst_cfg, layer_types, cfg, device)
    run = _Run(cfg, device, compute, out, optimizer)
    resume = run.load_state()
    if resume is not None and resume.get("optimizer_name"):
        run.optimizer_name = resume["optimizer_name"]
    micro, est = _micro(
        geom,
        dst_cfg,
        layer_types,
        cfg,
        run.optimizer_name,
        _pass_room(device, free),
        device=device,
        fit_room=free,
    )
    linear_idx = [i for i, t in enumerate(layer_types) if t == "linear_attention"]
    full_idx = list(full_layers)
    plan_all = _stage_plan(cfg, len(linear_idx))
    for p in plan_all:
        p["micro"] = micro[p["stage"]]

    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    renderer = Renderer(tokenizer)
    _print_run_banner(run, renderer, plan_all, est, free, kernel_report, layer_types, resume)

    t_start = time.monotonic()
    teacher, student, transfer_info = _load_teacher_and_student(run, micro, resume)
    src = _sources(cfg)
    web = RowStream(src["web"], reserve=256) if cfg.chat_share < 1.0 else None
    chat = RowStream(src["chat"], reserve=128)
    held = _held_out(renderer, web, chat, cfg)
    chat_stage = any(p["stage"] == "chat" and p["tokens"] > 0 for p in plan_all)
    if (cfg.chat_share > 0 or chat_stage) and not held["gate_rows"]:
        raise ActuatorRefusal(
            "convert: the chat data holds no conversation (a row needs `messages`, `conversations`, "
            "or `prompt` with `completion`), so the chat share would train on plain text and the chat "
            "check would have nothing to check. Pass --chat-data with conversations, or --chat-share 0 "
            "with no chat stage. Nothing was trained."
        )
    (out / "chat_check_prompts.json").write_text(
        json.dumps(gate_prompts(renderer, held["gate_rows"], cfg.chat_check_prompts), indent=1)
        + "\n",
        encoding="utf-8",
    )
    mixture = Mixture(renderer, web, chat if cfg.chat_share > 0 else None, share=cfg.chat_share)
    if resume is not None and resume.get("mixture"):
        mixture.restore(resume["mixture"])

    previous = run.install_signals()
    try:
        for p in plan_all:
            stage = p["stage"]
            if stage in run.done_stages:
                continue
            blocks: Any = (
                ChatBlocks(renderer, chat, p["seq_len"])
                if stage == "chat"
                else Packer(mixture.next_doc, p["seq_len"])
            )
            stage_source = _StageSource(blocks, mixture, chat if stage == "chat" else None)
            stage_resume = resume if (resume is not None and resume.get("stage") == stage) else None
            _run_stage(
                _StageContext(
                    run=run,
                    stage=stage,
                    plan=p,
                    plan_all=plan_all,
                    teacher=teacher,
                    student=student,
                    linear_idx=linear_idx,
                    full_idx=full_idx,
                    source=stage_source,
                    val=held[stage],
                    resume=stage_resume,
                )
            )
            run.done_stages.add(stage)
            resume = None
            run.save(
                student,
                None,
                {
                    "stage": stage,
                    "step": p["steps"],
                    "done": False,
                    "mixture": mixture.state(),
                    "data": stage_source.state(),
                },
            )
            print(
                f"  Checkpoint saved after stage {plan_all.index(p) + 1} ({run.ckpt_dir}).",
                flush=True,
            )
            if run.stop_signal is not None:
                raise Stopped(run.stop_signal, f"{stage} step {p['steps']} of {p['steps']}")
    except torch.cuda.OutOfMemoryError as why:
        raise _oom_refusal(
            run,
            geom,
            dst_cfg,
            layer_types,
            run.stage or (plan_all[0]["stage"] if plan_all else "stage1"),
            why,
        ) from why
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    manifest = _save_and_write_manifest(
        run,
        student,
        tokenizer,
        {
            "renderer": renderer,
            "mixture": mixture,
            "held": held,
            "full_idx": full_idx,
            "layer_types": layer_types,
            "plan_all": plan_all,
            "kernel_report": kernel_report,
            "est": est,
            "free": free,
            "transfer_info": transfer_info,
            "t_start": t_start,
        },
    )
    del student
    return manifest


def chat_check_conversations(out: Path, cfg: ConvertConfig) -> list[list[dict[str, Any]]]:
    """Load or regenerate held-out conversations for the paired chat check."""
    path = out / "chat_check_prompts.json"
    try:
        prompts = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        prompts = None
    if isinstance(prompts, list) and prompts and len(prompts) >= cfg.chat_check_prompts:
        return prompts[: cfg.chat_check_prompts]
    from transformers import AutoTokenizer

    from actuator.doors.convert.data import (
        CHAT_RESERVE,
        Renderer,
        RowStream,
        gate_prompts,
        heldout_chat_rows,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    rows = RowStream(cfg.chat_data or DEFAULT_CHAT_DATA, reserve=CHAT_RESERVE).heldout()
    gate_rows, _ = heldout_chat_rows(rows, cfg.chat_check_prompts)
    prompts = gate_prompts(Renderer(tokenizer), gate_rows, cfg.chat_check_prompts)
    if not prompts:
        raise ActuatorRefusal(
            "convert: the chat data held no conversation to hold out for the chat check. Pass "
            "--chat-data with conversations, or --skip-chat-check."
        )
    path.write_text(json.dumps(prompts, indent=1) + "\n", encoding="utf-8")
    return prompts


def _save_model(student: nn.Module, tokenizer: Any, model_dir: Path, dtype: torch.dtype) -> None:
    """Save converted model in ``dtype`` (keeping ``A_log`` FP32) and align RoPE config."""
    import torch

    student.to("cpu")
    student.eval()
    for name, p in student.named_parameters():
        p.requires_grad_(False)
        want = torch.float32 if name.endswith("A_log") else dtype
        if p.dtype != want:
            p.data = p.data.to(want)
    if getattr(student.config, "tie_word_embeddings", False):
        student.tie_weights()
    student.config.dtype = str(dtype).replace("torch.", "")
    shutil.rmtree(model_dir, ignore_errors=True)
    model_dir.mkdir(parents=True)
    student.save_pretrained(str(model_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(model_dir))
    cfg_path = model_dir / "config.json"
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    rope = saved.get("rope_parameters") or {}
    if (
        "partial_rotary_factor" in rope
        and saved.get("partial_rotary_factor") != rope["partial_rotary_factor"]
    ):
        saved["partial_rotary_factor"] = rope["partial_rotary_factor"]
        cfg_path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")


def finished(out: Path) -> bool:
    """Return True iff ``out/checkpoint/state.json`` records a finished conversion."""
    state = out / "checkpoint" / "state.json"
    if not state.is_file():
        return False
    try:
        return bool(json.loads(state.read_text(encoding="utf-8")).get("done"))
    except (OSError, ValueError):
        return False


if __name__ == "__main__":  # pragma: no cover - not a script
    sys.exit("run `actuator convert` instead")

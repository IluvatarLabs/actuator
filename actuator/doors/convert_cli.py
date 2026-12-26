"""``actuator convert MODEL --out DIR``: dense transformer to Gated DeltaNet hybrid (RADLADS)."""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

from actuator.doors import add_flags, data_file, judge, new_out, verdict_blocks
from actuator.doors.convert import (
    CHOICES,
    PRESETS,
    STAGES,
    ConvertConfig,
    parse_tokens,
    plan_conversion,
    read_checkpoint_state,
)
from actuator.doors.merge_cli import PACK
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json, file_lock
from actuator.recipes.traits import _read_json_dict as _read

COMMAND = "convert"
HELP = (
    "convert a dense transformer into a Gated DeltaNet hybrid (RADLADS) "
    "and check chat, NIAH, and verdict"
)
LOCK = ".convert.lock"
_SCRATCH = frozenset({"progress.jsonl", "chat_check_prompts.json", LOCK})
_ABORTED = re.compile(r"progress\.aborted-\d+\.jsonl")
_SWITCH = {"action": "store_true"}
_SPECS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("model", "dense HF model id or local model dir", {"metavar": "MODEL"}),
    ("--out", "new, empty, or resumable output dir", {"required": True, "metavar": "DIR"}),
    ("--preset", "standard (700M) or thorough (1.2B + chat)", {"choices": CHOICES["preset"]}),
    ("--distill-data", "web text (file or hf:repo[:sub][:split])", {"metavar": "PATH_OR_HF"}),
    ("--chat-data", "chat dataset for share/stage/check", {"metavar": "PATH_OR_HF"}),
    ("--chat-share", "stages 1-2 chat share (default 0.10)", {}),
    ("--data", "evaluation rows for paired verdict", {"metavar": "FILE"}),
    ("--full-attn-ratio", "full-attention layer ratio (default 0.25)", {}),
    ("--full-attn-layers", "explicit full-attention layer indices", {"metavar": "CSV"}),
    (
        "--linear-key-heads",
        "DeltaNet key heads",
        {"choices": CHOICES["linear_key_head_mode"], "default": "kv"},
    ),
    ("--stage1-lr", "stage 1 peak LR (cosine to 1e-5)", {}),
    ("--stage2-lr", "stage 2 base LR", {}),
    ("--stage2-mixer-lr", "stage 2 new-layer LR", {}),
    ("--chat-lr", "chat stage LR", {}),
    ("--stage2-mode", "stage 2 scope", {"choices": CHOICES["stage2_mode"]}),
    ("--micro-batch", "max sequences per forward (0 = auto)", {}),
    ("--optimizer", "optimizer choice", {"choices": CHOICES["optimizer"]}),
    ("--kl-chunk-size", "KL projection chunk size", {}),
    ("--no-grad-checkpointing", "disable gradient checkpointing", _SWITCH),
    ("--dtype", "compute and saved dtype", {"choices": CHOICES["dtype"]}),
    ("--device", "target device (cuda:0, mps, cpu)", {}),
    ("--seed", "random seed (default 42)", {}),
    ("--checkpoint-minutes", "minutes between checkpoints (default 30)", {}),
    ("--resume", "resume from checkpoint in --out", _SWITCH),
    ("--niah-lengths", "NIAH passkey lengths", {"default": "auto", "metavar": "CSV|auto"}),
    ("--niah-samples-per-cell", "needles per (length, depth) cell", {"metavar": "N"}),
    ("--niah-depths", "needle depths in [0, 1]", {"default": "0.1,0.5,0.9", "metavar": "CSV"}),
    ("--niah-max-drop", "max passkey recall drop", {}),
    ("--chat-check-prompts", "held-out conversations for chat check", {}),
    ("--skip-chat-check", "skip chat check", _SWITCH),
    ("--skip-niah", "skip long-context passkey check", _SWITCH),
    ("--skip-judge", "skip paired verdict", _SWITCH),
    ("--dry-run", "print conversion plan JSON without loading weights", _SWITCH),
    *(
        (f"--{stage}-{name}", said.format(stage), {"default": None, "metavar": mark, "type": kind})
        for stage in STAGES
        for name, said, mark, kind in (
            ("tokens", "tokens for {} (e.g. 100M; 0 skips)", "N", str),
            ("seq-len", "sequence length for {}", "T", int),
            ("batch", "sequences per step for {}", "B", int),
        )
    ),
)


def _parse_csv(raw: str, flag: str, cast: type[Any]) -> tuple[Any, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ActuatorRefusal(f"{flag}: expected comma-separated values, got {raw!r}.")
    try:
        return tuple(cast(p) for p in parts)
    except ValueError as exc:
        raise ActuatorRefusal(f"{flag}: invalid value in {raw!r}.") from exc


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_flags(parser, _SPECS, ConvertConfig)


def _config_from_args(args: argparse.Namespace, out: Path, data: str | None) -> ConvertConfig:
    given = {f.name: getattr(args, f.name) for f in fields(ConvertConfig) if hasattr(args, f.name)}
    for name, usual in PRESETS[args.preset].items():
        said = given[name]
        if said is None:
            given[name] = usual
        elif name.endswith("_tokens"):
            given[name] = parse_tokens(said, "--" + name.replace("_", "-"))
    kept = args.full_attn_layers
    lengths = str(args.niah_lengths).strip().lower()
    lengths = () if lengths in ("", "auto") else _parse_csv(lengths, "--niah-lengths", int)
    given |= {
        "out": out,
        "data": data,
        "linear_key_head_mode": args.linear_key_heads,
        "grad_checkpointing": not args.no_grad_checkpointing,
        "full_attn_layers": None if kept is None else _parse_csv(kept, "--full-attn-layers", int),
        "niah_lengths": lengths,
        "niah_depths": _parse_csv(args.niah_depths, "--niah-depths", float),
    }
    return ConvertConfig(**given)


def _out_dir(args: argparse.Namespace) -> tuple[Path, str]:
    out = Path(args.out)
    if (out / "gates.json").is_file():
        return out, "finished"
    if (out / "checkpoint").exists() or any(
        read_checkpoint_state(out / n) for n in ("checkpoint.tmp", "checkpoint.old")
    ):
        return out, "resume"
    if args.resume:
        raise ActuatorRefusal(f"--resume: {out} holds no conversion checkpoint.")
    if out.is_dir():
        names = {p.name for p in out.iterdir()}
        if names == {LOCK}:
            return out, "new"
        if (names - {n for n in names if _ABORTED.fullmatch(n)}) <= _SCRATCH | {"checkpoint.tmp"}:
            return out, "restart"
    return new_out(args.out), "new"


def _leak_check(args: argparse.Namespace, data: str | None) -> None:
    if data is None or args.skip_judge:
        return
    dres = Path(data).expanduser().resolve()
    for fl, spec in (("--distill-data", args.distill_data), ("--chat-data", args.chat_data)):
        if spec and not spec.startswith("hf:") and Path(spec).expanduser().resolve() == dres:
            raise ActuatorRefusal(
                f"convert: --data and {fl} name the same file; pass --skip-judge or separate files."
            )


def _convert(args: argparse.Namespace, out: Path, cfg: ConvertConfig) -> Path:
    """The converted model's folder, converting unless an earlier run already finished that."""
    from actuator.doors.convert.radlads import finished, run_radlads_conversion

    file = out / "convert_manifest.json"
    if not (finished(out) and file.is_file()):
        run_radlads_conversion(cfg)
    manifest = _read(file)
    if manifest is None:
        raise ActuatorRefusal(f"convert: {file} missing or unreadable.")
    model = out / "model"
    if (model / "config.json").is_file():
        return model
    return Path(str(manifest.get("output_model_dir") or model))


def _check(args: argparse.Namespace, out: Path, cfg: ConvertConfig, model: Path) -> dict[str, Any]:
    """Each check's report, by its key in ``gates.json``: an earlier run's, or a new one."""
    from actuator.doors.convert.checks import run_chat_check, run_paired_niah
    from actuator.doors.convert.radlads import chat_check_conversations

    def chat(report: Path) -> dict[str, Any]:
        asked = chat_check_conversations(out, cfg)
        return run_chat_check(args.model, model, asked, cfg=cfg, out_path=report)

    def niah(report: Path) -> dict[str, Any]:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(args.model).get_text_config()
        longest = int(getattr(config, "max_position_embeddings", None) or 32768)
        return run_paired_niah(args.model, model, cfg=cfg, max_pos=longest, out_path=report)

    checks = (
        ("chat_check", "chat_check.json", args.skip_chat_check, chat),
        ("niah", "niah_report.json", args.skip_niah, niah),
    )
    found = {}
    for key, name, skipped, run_check in checks:
        file = out / name
        report = _read(file) if file.is_file() else None if skipped else run_check(file)
        if report is not None:
            found[key] = {"blocks_export": report["blocks_export"], "report": str(file)}
            if key == "chat_check":
                found[key]["conversations"] = report.get("conversations")
            else:
                missed = {note["length"] for note in report.get("not_measured") or ()}
                found[key]["not_measured_lengths"] = sorted(filter(None, missed))
    return found


def _convert_and_check(
    args: argparse.Namespace, out: Path, cfg: ConvertConfig, data: str | None
) -> int:
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.eval.spec import HELDOUT

    model = _convert(args, out, cfg)
    gates: dict[str, Any] = {"started": time.time(), **_check(args, out, cfg, model)}
    named = (("chat_check", "chat check"), ("niah", "long-context check"))
    blocked = [what for key, what in named if gates.get(key, {}).get("blocks_export")]
    record = out / "against-1"
    judged = (record / "receipt.json").is_file()
    code = None
    if not args.skip_judge:
        if record.exists() and not judged:
            record.rename(out / f"against-1.incomplete-{int(time.time())}")
        evals = [PACK, HELDOUT] if data else [PACK]
        code = judge(
            model, [args.model], out, evals=evals, data=data, blocked_by=blocked, strict_gate=True
        )
        judged = True
    if judged:
        worse = verdict_blocks(record)
        code = (EXIT_BLOCKED if worse else EXIT_OK) if code is None else code
        gates["judge"] = {"exit": code, "record": str(record)}
        blocked += ["paired verdict"] * worse
    atomic_write_json(out / "gates.json", {**gates, "blocked": blocked, "finished": time.time()})
    return EXIT_BLOCKED if blocked else EXIT_OK


def run(args: argparse.Namespace) -> int:
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK

    data = data_file(args.data)
    _leak_check(args, data)
    if args.dry_run:
        print(json.dumps(plan_conversion(_config_from_args(args, Path(args.out), data)), indent=2))
        return EXIT_OK
    out, holds = _out_dir(args)
    cfg = _config_from_args(args, out, data)
    if holds == "finished":
        gates = _read(out / "gates.json")
        if gates is not None:
            return EXIT_BLOCKED if gates.get("blocked") else EXIT_OK
    from actuator.doors.convert.radlads import Stopped

    try:
        with file_lock(out / LOCK, timeout=0):
            started = out / "progress.jsonl"
            if holds == "restart" and started.is_file():
                started.rename(out / f"progress.aborted-{int(time.time())}.jsonl")
            return _convert_and_check(args, out, cfg, data)
    except ActuatorRefusal as exc:
        if exc.code == "in_use":
            raise ActuatorRefusal(f"convert: another run holds {out}.") from None
        raise
    except Stopped as stop:
        print(f"\n  Stopped at {stop.where}; checkpoint in {out / 'checkpoint'}.")
        return 128 + int(stop.signum)

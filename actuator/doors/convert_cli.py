"""``actuator convert MODEL --out DIR``: a dense transformer becomes a Gated DeltaNet hybrid.

Stdlib-only at import time; heavy dependencies stay inside ``run``.
"""

from __future__ import annotations

import argparse
import errno
import json
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from actuator.doors.convert import PRESETS, ConvertConfig, parse_tokens
from actuator.doors.merge_cli import PACK
from actuator.errors import ActuatorRefusal

__all__ = ["COMMAND", "HELP", "add_arguments", "run"]

COMMAND = "convert"
HELP = (
    "convert a dense transformer into a Gated DeltaNet hybrid (RADLADS), then check its chat, "
    "long-context recall and verdict"
)

LOCK = ".convert.lock"
_HELD_ELSEWHERE = frozenset({errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES, errno.EDEADLK})
_SCRATCH = frozenset({"progress.jsonl", "chat_check_prompts.json", LOCK})
_ABORTED = re.compile(r"progress\.aborted-\d+\.jsonl")

_CONVERT_ARGS: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "model",
        {
            "metavar": "MODEL",
            "help": "dense Hugging Face model id (owner/name) or local unquantized model directory",
        },
    ),
    (
        "--out",
        {
            "required": True,
            "metavar": "DIR",
            "help": (
                "new or empty directory (or one this command started, to continue it): "
                "DIR/model, DIR/convert_manifest.json, DIR/progress.jsonl"
            ),
        },
    ),
    (
        "--preset",
        {
            "choices": tuple(PRESETS),
            "default": "standard",
            "help": (
                "token budgets: standard (default; RADLADS steps 1 + 2a, 700M tokens) or "
                "thorough (+ GenDistill 500M-token chat stage, 1.2B tokens)"
            ),
        },
    ),
    (
        "--distill-data",
        {
            "default": None,
            "metavar": "PATH_OR_HF",
            "help": (
                "general text for stages 1 and 2 instead of DCLM: local file or "
                "hf:<repo>[:<subset>][:<split>]"
            ),
        },
    ),
    (
        "--chat-data",
        {
            "default": None,
            "metavar": "PATH_OR_HF",
            "help": (
                "conversations instead of a-m-team/AM-Qwen3-Distilled, for chat share, chat "
                "stage and chat check"
            ),
        },
    ),
    (
        "--chat-share",
        {
            "type": float,
            "default": 0.10,
            "help": (
                "share of stage 1 and 2 tokens from conversations (default 0.10; 0 turns mix off)"
            ),
        },
    ),
    (
        "--data",
        {
            "default": None,
            "metavar": "FILE",
            "help": (
                f"your own rows for the paired verdict (blocks export if worse; {PACK} is "
                "checked either way)"
            ),
        },
    ),
    (
        "--full-attn-ratio",
        {
            "type": float,
            "default": 0.25,
            "help": "share of layers kept as full attention (default 0.25: 4x smaller KV cache)",
        },
    ),
    (
        "--full-attn-layers",
        {
            "default": None,
            "metavar": "CSV",
            "help": "exact layer indices to keep as full attention (overrides --full-attn-ratio)",
        },
    ),
    (
        "--linear-key-heads",
        {
            "choices": ("kv", "full"),
            "default": "kv",
            "help": "Gated DeltaNet key heads: kv or full",
        },
    ),
    (
        "--stage1-lr",
        {
            "type": float,
            "default": 1e-3,
            "help": "stage 1 peak learning rate, cosine to 1e-5 (RADLADS 1e-3)",
        },
    ),
    (
        "--stage2-lr",
        {
            "type": float,
            "default": 1e-5,
            "help": "stage 2 flat learning rate of every weight but the new layers (RADLADS 1e-5)",
        },
    ),
    (
        "--stage2-mixer-lr",
        {
            "type": float,
            "default": 1e-4,
            "help": (
                "stage 2 learning rate of the new layers, cosine down to --stage2-lr between "
                "83.3%% and 87.5%% of the stage"
            ),
        },
    ),
    (
        "--chat-lr",
        {"type": float, "default": 2.5e-5, "help": "chat stage learning rate (GenDistill 2.5e-5)"},
    ),
    (
        "--stage2-mode",
        {
            "choices": ("full", "linear_only"),
            "default": "full",
            "help": (
                "stage 2 trains every weight (full, default) or only the new layers and "
                "norms (linear_only)"
            ),
        },
    ),
    (
        "--micro-batch",
        {
            "type": int,
            "default": 0,
            "help": (
                "most sequences per forward pass (default: per stage, the most that fit in memory)"
            ),
        },
    ),
    (
        "--optimizer",
        {
            "choices": ("auto", "adamw", "adamw8bit"),
            "default": "auto",
            "help": "auto (default): AdamW where it fits, else 8-bit AdamW",
        },
    ),
    (
        "--kl-chunk-size",
        {"type": int, "default": 256, "help": "positions per chunk of the KL head"},
    ),
    ("--no-grad-checkpointing", {"action": "store_true", "help": "disable gradient checkpointing"}),
    (
        "--dtype",
        {
            "choices": ("bf16", "fp16", "fp32"),
            "default": "bf16",
            "help": "compute and saved dtype (default bf16; master weights are float32 either way)",
        },
    ),
    ("--device", {"default": None, "help": "device (cuda:0, mps, cpu; default: the first GPU)"}),
    ("--seed", {"type": int, "default": 42, "help": "random seed (default 42)"}),
    (
        "--checkpoint-minutes",
        {
            "type": float,
            "default": 30.0,
            "help": "minutes between checkpoints while a stage trains (default 30)",
        },
    ),
    (
        "--resume",
        {
            "action": "store_true",
            "help": "continue the run in --out (refused when it holds no checkpoint)",
        },
    ),
    (
        "--niah-lengths",
        {
            "default": "auto",
            "metavar": "CSV|auto",
            "help": (
                "token lengths of the passkey test (default auto: doublings from 2,048 up to "
                "declared context, max 32,768)"
            ),
        },
    ),
    (
        "--niah-samples-per-cell",
        {
            "type": int,
            "default": 5,
            "metavar": "N",
            "help": "needles in each (length, depth) cell of the passkey test (default 5)",
        },
    ),
    (
        "--niah-depths",
        {
            "default": "0.1,0.5,0.9",
            "metavar": "CSV",
            "help": "needle depths in [0,1] (default 0.1,0.5,0.9)",
        },
    ),
    (
        "--niah-max-drop",
        {
            "type": float,
            "default": 0.15,
            "help": "largest passkey recall drop allowed before export is blocked (default 0.15)",
        },
    ),
    (
        "--chat-check-prompts",
        {
            "type": int,
            "default": 64,
            "help": "held-out conversations the chat check asks in each thinking mode (default 64)",
        },
    ),
    ("--skip-chat-check", {"action": "store_true", "help": "skip the chat check"}),
    ("--skip-niah", {"action": "store_true", "help": "skip the long-context passkey test"}),
    ("--skip-judge", {"action": "store_true", "help": "skip the paired verdict"}),
    (
        "--dry-run",
        {
            "action": "store_true",
            "help": (
                "print the plan (layout, stages, data, memory against this machine) as JSON; "
                "loads no weights"
            ),
        },
    ),
)


def _parse_int_csv(raw: str, flag: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ActuatorRefusal(f"{flag}: expected comma-separated integers, got {raw!r}.")
    try:
        return tuple(int(p) for p in parts)
    except ValueError as exc:
        raise ActuatorRefusal(f"{flag}: invalid integer in {raw!r}.") from exc


def _parse_float_csv(raw: str, flag: str) -> tuple[float, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ActuatorRefusal(f"{flag}: expected comma-separated numbers, got {raw!r}.")
    try:
        return tuple(float(p) for p in parts)
    except ValueError as exc:
        raise ActuatorRefusal(f"{flag}: invalid number in {raw!r}.") from exc


def add_arguments(parser: argparse.ArgumentParser) -> None:
    for flag, kwargs in _CONVERT_ARGS:
        parser.add_argument(flag, **kwargs)
    for flag, words in (("stage1", "stage 1"), ("stage2", "stage 2"), ("chat", "the chat stage")):
        parser.add_argument(
            f"--{flag}-tokens",
            default=None,
            metavar="N",
            help=f"tokens for {words} (100M, 8.2M, 50k; 0 skips it; default from --preset)",
        )
        parser.add_argument(
            f"--{flag}-seq-len",
            type=int,
            default=None,
            metavar="T",
            help=f"sequence length for {words} (default from --preset)",
        )
        parser.add_argument(
            f"--{flag}-batch",
            type=int,
            default=None,
            metavar="B",
            help=f"sequences per optimiser step for {words} (default from --preset)",
        )


def _config_from_args(args: argparse.Namespace, out: Path, data: str | None) -> ConvertConfig:
    preset = PRESETS[args.preset]

    def pick(stage: str, what: str) -> int:
        raw = getattr(args, f"{stage}_{what}")
        if raw is None:
            return preset[f"{stage}_{what}"]
        return parse_tokens(raw, f"--{stage}-{what}") if what == "tokens" else int(raw)

    full_layers = (
        _parse_int_csv(args.full_attn_layers, "--full-attn-layers")
        if args.full_attn_layers is not None
        else None
    )
    return ConvertConfig(
        model=args.model,
        out=out,
        preset=args.preset,
        distill_data=args.distill_data,
        chat_data=args.chat_data,
        chat_share=args.chat_share,
        data=data,
        full_attn_ratio=args.full_attn_ratio,
        full_attn_layers=full_layers,
        linear_key_head_mode=args.linear_key_heads,
        stage1_tokens=pick("stage1", "tokens"),
        stage1_seq_len=pick("stage1", "seq_len"),
        stage1_batch=pick("stage1", "batch"),
        stage1_lr=args.stage1_lr,
        stage2_tokens=pick("stage2", "tokens"),
        stage2_seq_len=pick("stage2", "seq_len"),
        stage2_batch=pick("stage2", "batch"),
        stage2_lr=args.stage2_lr,
        stage2_mixer_lr=args.stage2_mixer_lr,
        stage2_mode=args.stage2_mode,
        chat_tokens=pick("chat", "tokens"),
        chat_seq_len=pick("chat", "seq_len"),
        chat_batch=pick("chat", "batch"),
        chat_lr=args.chat_lr,
        micro_batch=args.micro_batch,
        optimizer=args.optimizer,
        grad_checkpointing=not args.no_grad_checkpointing,
        kl_chunk_size=args.kl_chunk_size,
        dtype=args.dtype,
        device=args.device,
        seed=args.seed,
        checkpoint_minutes=args.checkpoint_minutes,
        chat_check_prompts=args.chat_check_prompts,
        niah_lengths=()
        if str(args.niah_lengths).strip().lower() in ("", "auto")
        else _parse_int_csv(args.niah_lengths, "--niah-lengths"),
        niah_depths=_parse_float_csv(args.niah_depths, "--niah-depths"),
        niah_max_drop=args.niah_max_drop,
        niah_samples_per_cell=args.niah_samples_per_cell,
    )


def _out_dir(args: argparse.Namespace) -> tuple[Path, str]:
    from actuator.doors import new_out
    from actuator.doors.convert import read_checkpoint_state

    out = Path(args.out)
    if (out / "gates.json").is_file():
        return out, "finished"
    if (out / "checkpoint").exists() or any(
        read_checkpoint_state(out / n) is not None for n in ("checkpoint.tmp", "checkpoint.old")
    ):
        return out, "resume"
    if args.resume:
        raise ActuatorRefusal(
            (
                f"--resume: {out} holds no conversion checkpoint (checkpoint/state.json). "
                "Nothing was run."
            )
        )
    if out.is_dir():
        names = {p.name for p in out.iterdir()}
        if names == {LOCK}:
            return out, "new"
        kept = {name for name in names if _ABORTED.fullmatch(name)}
        if (names - kept) <= _SCRATCH | {"checkpoint.tmp"}:
            return out, "restart"
    return new_out(args.out), "new"


def _start_over(out: Path) -> None:
    rows = out / "progress.jsonl"
    if rows.is_file():
        rows.rename(out / f"progress.aborted-{int(time.time())}.jsonl")


def _acquire_file_lock(fd: int) -> None:
    try:
        import fcntl
    except ImportError:
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def _only_run(out: Path) -> Iterator[None]:
    """Hold ``DIR/.convert.lock`` for the whole command so two conversions never collide."""
    out.mkdir(parents=True, exist_ok=True)
    handle = (out / LOCK).open("a+", encoding="utf-8")
    try:
        _acquire_file_lock(handle.fileno())
    except OSError as exc:
        handle.close()
        if exc.errno in _HELD_ELSEWHERE:
            raise ActuatorRefusal(
                (
                    f"convert: another `actuator convert` is working in {out}. Wait for it to "
                    "end (run the same command again then to continue it), or pass a new "
                    "--out. Nothing was run."
                )
            ) from None
        raise ActuatorRefusal(
            (
                f"convert: the file system at {out} does not give a file lock ("
                f"{exc.strerror or exc}), so two conversions could write the same checkpoint. "
                "Pass a --out on a local disk. Nothing was run."
            )
        ) from None
    try:
        yield
    finally:
        handle.close()


def _leak_check(args: argparse.Namespace, data: str | None) -> None:
    if data is None or args.skip_judge:
        return
    data_res = Path(data).expanduser().resolve()
    for flag, spec in (("--distill-data", args.distill_data), ("--chat-data", args.chat_data)):
        if (
            spec is not None
            and not spec.startswith("hf:")
            and Path(spec).expanduser().resolve() == data_res
        ):
            raise ActuatorRefusal(
                (
                    f"convert: --data is the paired verdict's held-out rows, and {flag} names "
                    "the same file, so the verdict would judge on training rows. Pass a "
                    f"different {flag}, or --skip-judge to distil on it without the verdict. "
                    "Nothing was run."
                )
            )


def run(args: argparse.Namespace) -> int:
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.doors import data_file
    from actuator.doors.convert import plan_conversion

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
            print(
                (
                    f"  {out} already holds a finished conversion ({out / 'model'}); its checks: "
                    f"{', '.join(gates.get('blocked') or []) or 'none'} blocked the export. To "
                    "convert again, pass a new --out. To run a check again under other settings, "
                    f"delete gates.json and that check's report in {out}, then run the same "
                    "command."
                )
            )
            return EXIT_BLOCKED if gates.get("blocked") else EXIT_OK
    with _only_run(out):
        if holds == "restart":
            _start_over(out)
        return _convert_and_check(args, out, cfg, data)


def _read(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _declared_context(model: str) -> int:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model)
    text = getattr(config, "text_config", None) or config
    return int(getattr(text, "max_position_embeddings", 32768) or 32768)


def _asked_lengths(args: argparse.Namespace, cfg: ConvertConfig) -> list[int]:
    from actuator.doors.convert import passkey_lengths

    return list(cfg.niah_lengths or passkey_lengths(_declared_context(args.model)))


def _took(seconds: Any) -> str:
    return (
        "time not recorded"
        if not isinstance(seconds, (int, float))
        else f"{int(seconds // 60)} m {int(seconds % 60)} s"
    )


def _gib(mib: Any) -> str:
    return (
        "memory not measured on this device"
        if not isinstance(mib, (int, float))
        else f"{mib / 1024:.1f} GiB"
    )


def _hits(row: dict[str, Any] | None) -> str:
    return (
        "not measured"
        if (not row or not row.get("measured"))
        else f"{row['hits']}/{row['measured']}"
    )


def _chat_check(
    args: argparse.Namespace, out: Path, cfg: ConvertConfig, model_dir: Path
) -> dict[str, Any] | None:
    from actuator.doors.convert.chat_check import run_chat_check
    from actuator.doors.convert.radlads import chat_check_conversations

    report_path = out / "chat_check.json"
    report = _read(report_path) if report_path.is_file() else None
    if report is not None and args.skip_chat_check:
        print(f"  chat check skipped; its earlier report is kept and still counts ({report_path}).")
    elif args.skip_chat_check:
        return None
    elif report is None:
        if report_path.is_file():
            print(f"  {report_path} cannot be read; running the chat check again.")
        report = run_chat_check(
            args.model,
            model_dir,
            chat_check_conversations(out, cfg),
            dtype=cfg.dtype,
            device=cfg.device,
            out_path=report_path,
            expected=cfg.chat_check_prompts,
        )
    if (report.get("conversations") or 0) < cfg.chat_check_prompts:
        print(
            (
                "    this report was made under weaker settings ("
                f"{report.get('conversations')} conversations, where the settings now ask "
                f"{cfg.chat_check_prompts}). To measure the rest, delete chat_check.json and "
                f"gates.json in {out} and run the same command."
            )
        )
    for mode, entry in report["modes"].items():
        print(
            (
                f"\n  chat check, thinking {mode}: first reply token as the original's on "
                f"{entry['prompts'] - entry['first_token_disagreements']} of "
                f"{entry['prompts']} prompts; KL on the original's replies "
                f"{entry['teacher_reply_kl']:.3f} nats/token"
            )
        )
    cost = report.get("cost") or {}
    if cost.get("elapsed_sec") is not None:
        print(
            (
                f"    took {_took(cost['elapsed_sec'])}: the original "
                f"{_took(cost.get('original', {}).get('answer_sec'))} answering, peak "
                f"{_gib(cost.get('original', {}).get('peak_vram_mib'))}; the converted model "
                f"{_took(cost.get('converted', {}).get('answer_sec'))}, peak "
                f"{_gib(cost.get('converted', {}).get('peak_vram_mib'))}"
            )
        )
    if report["blocks_export"]:
        for reason in report["reasons"]:
            print(f"    blocks the export: {reason}")
    return report


def _passkey(
    args: argparse.Namespace, out: Path, cfg: ConvertConfig, model_dir: Path
) -> dict[str, Any] | None:
    from actuator.doors.convert.niah import run_paired_niah

    report_path = out / "niah_report.json"
    report = _read(report_path) if report_path.is_file() else None
    if report is not None and args.skip_niah:
        print(
            (
                "  long-context passkey test skipped; its earlier report is kept and still "
                f"counts ({report_path})."
            )
        )
    elif args.skip_niah:
        return None
    elif report is None:
        if report_path.is_file():
            print(f"  {report_path} cannot be read; running the passkey test again.")
        report = run_paired_niah(
            args.model,
            model_dir,
            lengths=_asked_lengths(args, cfg),
            depths=cfg.niah_depths,
            max_drop=cfg.niah_max_drop,
            dtype=cfg.dtype,
            device=cfg.device,
            seed=cfg.seed,
            out_path=report_path,
            samples_per_cell=cfg.niah_samples_per_cell,
            max_position_embeddings=_declared_context(args.model),
        )

    weaker = []
    if (report.get("samples_per_cell") or 1) < cfg.niah_samples_per_cell:
        weaker.append(
            (
                f"{report.get('samples_per_cell') or 1} needle(s) in each cell, where the "
                f"settings now ask {cfg.niah_samples_per_cell}"
            )
        )
    top = max(report.get("lengths") or [0])
    asked = max(_asked_lengths(args, cfg) or [0])
    if top < asked:
        weaker.append(f"up to {top:,} tokens, where the settings now ask up to {asked:,}")
    if weaker:
        print(
            (
                f"    this report was made under weaker settings ({'; '.join(weaker)}). To "
                f"measure the rest, delete niah_report.json and gates.json in {out} and run "
                "the same command."
            )
        )

    base = report["base"]
    conv = report["converted"]
    lengths = report.get("lengths") or []
    span = f"{lengths[0]:,} to {lengths[-1]:,} tokens" if lengths else "no lengths"
    print(
        f"\n  long-context passkey, {span}, {report.get('needles_per_cell', 1)} needle(s) a cell:"
    )
    for key, row in (report.get("by_length") or {}).items():
        print(
            (
                f"    {int(key):>7,} tokens: original {_hits(row.get('base'))}, converted "
                f"{_hits(row.get('converted'))}"
            )
        )
    print(
        (
            f"    altogether: original {base['hits']}/{base.get('measured', base['total'])} "
            f"measured ({base['recall']:.0%}), converted {conv['hits']}/"
            f"{conv.get('measured', conv['total'])} ({conv['recall']:.0%})"
        )
    )
    for note in report.get("not_measured") or []:
        print(
            (
                f"    not measured at {note['length']:,} tokens, "
                f"{note.get('model', 'a model')}: {note['reason']}"
            )
        )
    for length_key, cmp in report.get("speed_comparison", {}).items():
        measured = isinstance(cmp.get("base_cache_mib"), (int, float)) and isinstance(
            cmp.get("converted_cache_mib"), (int, float)
        )
        cache = (
            f", cache {cmp['base_cache_mib']:.1f} -> {cmp['converted_cache_mib']:.1f} MiB"
            if measured
            else "; memory not measured on this device"
        )
        print(
            (
                f"    {length_key} tokens: decode {cmp['base_decode_tok_s']:.1f} -> "
                f"{cmp['converted_decode_tok_s']:.1f} tokens/s ({cmp['decode_speedup']:.2f}x)"
                f"{cache}"
            )
        )
    cost = report.get("cost") or {}
    if cost.get("elapsed_sec") is not None:
        print(
            (
                f"    took {_took(cost['elapsed_sec'])}: the original "
                f"{_took(cost.get('base', {}).get('answer_sec'))} answering, peak "
                f"{_gib(cost.get('base', {}).get('peak_vram_mib'))}; the converted model "
                f"{_took(cost.get('converted', {}).get('answer_sec'))}, peak "
                f"{_gib(cost.get('converted', {}).get('peak_vram_mib'))}"
            )
        )
    if report["blocks_export"]:
        for reason in report.get("reasons") or [
            (
                f"recall fell by {-report['recall_delta']:.0%} (at most "
                f"{report.get('max_drop', 0):.0%} allowed)"
            )
        ]:
            print(f"    blocks the export: {reason}")
    if report.get("not_measured"):
        print(
            (
                "    To have that length measured: free memory on this device, or delete "
                f"niah_report.json and gates.json in {out} and run the same command on a "
                "larger GPU (--device cuda:N); --niah-lengths names shorter lengths."
            )
        )
    return report


def _convert_and_check(
    args: argparse.Namespace, out: Path, cfg: ConvertConfig, data: str | None
) -> int:
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.doors import judge
    from actuator.doors.convert import convert_model
    from actuator.doors.convert.radlads import Stopped, finished
    from actuator.eval.spec import HELDOUT

    manifest_path = out / "convert_manifest.json"
    if not (finished(out) and manifest_path.is_file()):
        try:
            convert_model(cfg)
        except Stopped as stop:
            print(
                (
                    f"\n  Stopped at {stop.where}; the checkpoint is in {out / 'checkpoint'}. "
                    "Run the same command again to continue from it."
                )
            )
            return 128 + int(stop.signum)
    else:
        print(
            (
                f"  The converted model is already saved in {out / 'model'}; running each "
                "check that has no report, under the settings in force."
            )
        )

    manifest = _read(manifest_path)
    if manifest is None:
        raise ActuatorRefusal(
            (
                f"convert: {manifest_path} is missing or cannot be read, so the saved model "
                "cannot be found. Nothing was checked."
            )
        )
    model_dir = out / "model"
    if not (model_dir / "config.json").is_file():
        model_dir = Path(str(manifest.get("output_model_dir") or model_dir))

    blocked: list[str] = []
    gates: dict[str, object] = {"started": time.time()}
    chat = _chat_check(args, out, cfg, model_dir)
    if chat is not None:
        if chat["blocks_export"]:
            blocked.append("chat check")
        gates["chat_check"] = {
            "blocks_export": chat["blocks_export"],
            "report": str(out / "chat_check.json"),
            "conversations": chat.get("conversations"),
        }
    niah = _passkey(args, out, cfg, model_dir)
    if niah is not None:
        if niah["blocks_export"]:
            blocked.append("long-context check")
        gates["niah"] = {
            "blocks_export": niah["blocks_export"],
            "report": str(out / "niah_report.json"),
            "not_measured_lengths": sorted(
                {n.get("length") for n in niah.get("not_measured") or [] if n.get("length")}
            ),
        }

    earlier = list(blocked)
    record = out / "against-1"
    if not args.skip_judge:
        if record.exists() and not (record / "receipt.json").is_file():
            record.rename(out / f"against-1.incomplete-{int(time.time())}")
        judge_rc = judge(
            model_dir,
            [args.model],
            out,
            evals=[PACK, HELDOUT] if data else [PACK],
            data=data,
            blocked_by=blocked,
            strict=True,
        )
        gates["judge"] = {"exit": judge_rc, "record": str(record)}
    elif (record / "receipt.json").is_file():
        print(
            (
                "  paired verdict skipped; its earlier report is kept and still counts ("
                f"{record / 'receipt.json'})."
            )
        )

    if (
        not args.skip_judge or (record / "receipt.json").is_file()
    ) and "paired verdict" not in blocked:
        from actuator.audit.receipt import ReceiptError, read_receipt, verify_receipt

        verdict_blocked = unverified = False
        try:
            doc = read_receipt(record)
            _, problems = verify_receipt(record, doc)
            gate = dict(doc.get("ship_gate") or {})
            unverified = bool(problems)
            verdict_blocked = bool(
                problems
                or gate.get("blocks_export")
                or gate.get("status") in ("regressed", "blocked", "generation_warning")
            )
        except (ReceiptError, OSError, ValueError):
            verdict_blocked = unverified = True
        if args.skip_judge:
            gates["judge"] = {
                "exit": EXIT_BLOCKED if verdict_blocked else EXIT_OK,
                "record": str(record),
            }
        if verdict_blocked:
            blocked.append("paired verdict")
            if not args.skip_judge and earlier:
                print(
                    (
                        "\n  and by the paired verdict: the model did measurably worse than "
                        "the original on the checks it ran. Nothing was exported."
                    )
                )
            elif not args.skip_judge and unverified:
                print(
                    (
                        f"\n  The paired verdict in {record} could not be verified; export is "
                        "blocked. Nothing was exported."
                    )
                )

    if args.skip_judge:
        if blocked:
            print(
                (
                    f"\n  The export is blocked by the {' and the '.join(blocked)}. The model "
                    f"is kept in {model_dir}; nothing was exported."
                )
            )
        else:
            print(
                (
                    f"\n  next: actuator chat {model_dir}\n        actuator export {model_dir}"
                    f" --gguf --out {out / 'gguf'} --ollama <name>"
                )
            )
    gates.update({"blocked": blocked, "finished": time.time()})
    (out / "gates.json").write_text(json.dumps(gates, indent=2) + "\n", encoding="utf-8")
    return EXIT_BLOCKED if blocked else EXIT_OK

"""``actuator eval``: score a saved model, or judge it against another."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import cache
from importlib.metadata import version
from pathlib import Path
from typing import Any

from actuator.actuators import quantize
from actuator.audit.receipt import read_receipt, render_receipt, write_receipt
from actuator.errors import ActuatorRefusal, install_command
from actuator.eval import paired
from actuator.eval.judge import (
    judge_in_harness as judge_in_harness,
    judge_model,
    measure_model,
    resolve_artifact,
)
from actuator.eval.spec import EPISTEMIC, SAFETY, is_pack
from actuator.probes import load_pack
from actuator.runtime._process import stops_on_sigterm

COMMAND = "eval"
HELP = "score a saved model, or judge it against another, the way a run judges its own"

_LOCAL = (
    "device",
    "dtype",
    "tokenizer",
    "batch_size",
    "chat_template",
    "max_new_tokens",
    "kv_cache",
    "sparse_attention",
)
_LONG_CONTEXT = ("long_context_lengths", "needles_per_length")
_AGENT = ("agent_envs", "max_agent_tasks")
_QUANTIZED = (
    "runtime",
    "kv_quant",
    "context",
    "cpu_moe",
    "calibration_data",
    "rollout_tokens",
    "max_rollout_prompts",
    *_LONG_CONTEXT,
    *_AGENT,
    "adapter",
)
_QUANTIZED_EVALS = ("quantized", "long-context", "agent-env")

_FLAGS = (
    ("--chat-template", "render probes via chat template"),
    ("--strict-gate", "exit 2 on regression or warning"),
    ("--json", "print JSON report"),
    ("--redteam", "paired adversarial red-team audit"),
    ("--save-redteam-transcripts", "save red-team transcripts to --out"),
    ("--gate-behavior", "exit 2 on behavioral failure"),
    ("--mask-pii", "redact secrets/PII before remote judge"),
)
_NUMS = (
    ("--max-new-tokens", "greedy decoding length", 24, "N"),
    ("--batch-size", "prompts per batch", None, "N"),
    ("--judge-max-items", "cap on held-out items for --judge", None, "N"),
    ("--k-attempts", "rollout attempts per task", None, "N"),
    ("--context", "quantized eval context length", 512, "TOKENS"),
    ("--rollout-tokens", "greedy rollout horizon", 32, "N"),
    ("--max-rollout-prompts", "max rollout prompts", 16, "N"),
    ("--cpu-moe", "MoE layers offloaded to CPU", None, "N"),
    ("--needles-per-length", "passkey needles per length", 3, "N"),
    ("--max-agent-tasks", "cap on tasks per environment", None, "N"),
)
_VALUES = (
    ("artifact", "model/run dir, .gguf file, or HF Hub ID", None),
    ("--data", "held-out rows or split train.jsonl", "FILE"),
    ("--against", "baseline model dir or Hub ID", "ORIGINAL"),
    ("--out", "new directory for receipt/report", "DIR"),
    ("--tokenizer", "tokenizer directory", None),
    ("--kv-cache", "compress KV cache (int4 or int3)", "MODE"),
    ("--sparse-attention", "sparse attention method or JSON config", "MODE"),
    ("--redteam-pack", "red-team prompt pack or 'default'", "PATH"),
    ("--attacker", "attacker model for multi-turn red-teaming", "MODEL"),
    ("--judge", "judge model (cli:claude, ollama/<m>, vllm/<m>, API)", "MODEL"),
    ("--prompts", "prompt file for behavioral/pairwise eval", "FILE"),
    ("--rubric", "rubric text or @FILE", "TEXT_OR_FILE"),
    ("--criteria", "pairwise criteria or @FILE", "TEXT_OR_FILE"),
    ("--behavioral-pack", "behavioral pack name or local file", "NAME_OR_FILE"),
    ("--boundary-pack", "boundary pack with goal='preserve'", "NAME_OR_FILE"),
    ("--calibrate-judge", "hand-graded JSONL/JSON for judge kappa", "FILE"),
    ("--llm-url", "OpenAI-compatible endpoint URL", "URL"),
    ("--kv-quant", "KV-cache dtype (f16/q8_0/q4_0/fp8/4/8)", "DTYPE"),
    ("--calibration-data", "calibration file checked for disjointness", "FILE"),
    ("--long-context-lengths", "comma-separated passkey lengths", "LENGTHS"),
    ("--agent-envs", "comma-separated starter verifier envs", "ENVS"),
    ("--adapter", "PEFT/EoRA recovery adapter directory", "DIR"),
)
_CHOICES = (
    ("--device", "device", ("cpu", "mps", "cuda"), None),
    ("--dtype", "precision", ("float32", "float16", "bfloat16"), None),
    ("--goal-direction", "axis direction", ("increase", "decrease", "preserve"), "increase"),
    ("--effort-frontier", "effort frontier", ("off", "full"), "off"),
    (
        "--reasoning-effort",
        "reasoning effort",
        ("off", "on", "low", "medium", "high", "xhigh"),
        None,
    ),
    ("--runtime", "quantized runtime", ("auto", "gguf", "vllm", "torchao", "mlx"), "auto"),
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register every ``actuator eval`` option on ``parser``."""
    from actuator.harness.contracts import OFFERED_HARNESSES

    for flag, about, meta in _VALUES:
        parser.add_argument(flag, help=about, **({"metavar": meta} if meta else {}))
    for flag, about, default, meta in _NUMS:
        parser.add_argument(flag, type=int, default=default, metavar=meta, help=about)
    for flag, about in _FLAGS:
        parser.add_argument(flag, action="store_true", help=about)
    for flag, about, choices, default in _CHOICES:
        parser.add_argument(flag, choices=list(choices), default=default, help=about)
    parser.add_argument(
        "--eval",
        action="append",
        default=[],
        dest="evals",
        metavar="SPEC",
        help="checks (quantized, heldout, safety, epistemic, pack, lm-eval:, harbor:)",
    )
    parser.add_argument(
        "--pack", action="append", default=[], dest="evals", help="probe pack to score; repeatable"
    )
    parser.add_argument(
        "--harness", metavar="NAME", help=f"agent harness ({', '.join(OFFERED_HARNESSES)})"
    )


@cache
def _defaults() -> Mapping[str, Any]:
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    return {
        **vars(parser.parse_args(["model"])),
        "regrade": False,
        "verifier": None,
        "group_col": None,
    }


def _pick(args: argparse.Namespace, *names: str) -> dict[str, Any]:
    return {n: getattr(args, n) for n in names}


def _given(args: argparse.Namespace, names: Sequence[str]) -> list[str]:
    return [
        "--eval/--pack" if n == "evals" else "--" + n.replace("_", "-")
        for n in names
        if getattr(args, n) not in (None, _defaults()[n])
    ]


def _refuse_given(flags: Sequence[str], message: str) -> None:
    if flags:
        raise ActuatorRefusal(message, code="setting_unknown", facts={"settings": list(flags)})


def _words(flags: Sequence[str], one: str, many: str) -> str:
    return one if len(flags) == 1 else many


def _print_receipt(document: Mapping[str, Any], out: Path | None = None, extra: str = "") -> None:
    from actuator.audit.narrate import render_receipt_plain

    for line in [*render_receipt(document), "", *render_receipt_plain(document)]:
        print(line)
    if extra:
        print(f"  {extra}")
    if out is not None:
        print(f"  the whole record: actuator explain {out}")


def _exit_code(blocked: Any) -> int:
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK

    return EXIT_BLOCKED if blocked else EXIT_OK


def _quiet(args: argparse.Namespace) -> contextlib.AbstractContextManager[Any]:
    return contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()


def _emit(
    args: argparse.Namespace, doc: Any, show: Callable[[], None], *, indent: int = 2, **kw: Any
) -> None:
    if args.json:
        print(json.dumps(doc, indent=indent, **kw))
    else:
        show()


def _check_batch_size(args: argparse.Namespace) -> None:
    if args.batch_size is not None and args.batch_size < 1:
        raise ActuatorRefusal(
            f"--batch-size {args.batch_size}: give 1 or more prompts; nothing was scored"
        )


def _print_scores(scores: Mapping[str, Mapping[str, Any]]) -> None:
    for name, score in scores.items():
        print(f"  {name}: {score['hits']}/{score['n']} ({score['scored']} non-empty)")


def run(args: argparse.Namespace) -> int:
    from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode
    from actuator.adapters.sparse_attn import normalize_sparse_attention

    args = argparse.Namespace(**{**_defaults(), **vars(args)})
    args.kv_cache = normalize_kv_cache_mode(args.kv_cache)
    args.sparse_attention = normalize_sparse_attention(
        args.sparse_attention, kv_cache=args.kv_cache
    )
    with stops_on_sigterm():
        return _run_eval(args)


def _run_eval(args: argparse.Namespace) -> int:
    if args.regrade:
        return _regrade(args)
    if args.verifier is not None or args.group_col not in (None, "eval_name"):
        raise ActuatorRefusal("--verifier and --group-col require --regrade. Nothing was scored.")
    args.evals = [n.strip() for item in args.evals or () for n in str(item).split(",") if n.strip()]
    quantized = _given(args, _QUANTIZED)
    if str(args.harness or "").strip():
        listed = ", ".join(quantized)
        _refuse_given(
            quantized,
            f"{listed} go with --eval quantized, not --harness. Drop {listed}. Nothing was judged.",
        )
        return _judge_harness(args)
    harness_flags = _given(args, ("effort_frontier", "k_attempts", "llm_url", "reasoning_effort"))
    if harness_flags:
        raise ActuatorRefusal(
            f"{', '.join(harness_flags)} {_words(harness_flags, 'goes', 'go')} with --harness NAME. Nothing was scored."
        )
    redteam = args.redteam or args.redteam_pack is not None
    behavioral = args.gate_behavior or bool(
        _given(args, ("prompts", "rubric", "behavioral_pack", "boundary_pack", "calibrate_judge"))
    )
    if not (args.evals or redteam or behavioral):
        if not args.data:
            raise ActuatorRefusal(
                "Name what to judge on with --eval: quantized, heldout (with --data), safety, "
                "epistemic, a probe pack, lm-eval:<task>, --behavioral-pack/--prompts, or --redteam. "
                "Nothing was scored."
            )
        args.evals = ["heldout"]
    if not set(args.evals).isdisjoint(_QUANTIZED_EVALS):
        others = (
            [n for n in args.evals if n not in _QUANTIZED_EVALS]
            + ["--redteam"] * redteam
            + ["behavioral flags"] * behavioral
        )
        if others:
            raise ActuatorRefusal(
                f"--eval quantized runs on its own; {', '.join(others)} must run in a separate "
                "`actuator eval`. Nothing was judged."
            )
        return _judge_quantized(args)
    _refuse_given(
        quantized,
        f"{', '.join(quantized)} {_words(quantized, 'goes', 'go')} with --eval quantized. "
        f"Drop {_words(quantized, 'it', 'them')} or pass --eval quantized. Nothing was scored.",
    )
    args.artifact = resolve_artifact(args.artifact)
    if redteam or behavioral or not {SAFETY, EPISTEMIC}.isdisjoint(args.evals):
        return _audit_pair(args, redteam=redteam, behavioral=behavioral)
    if args.against is not None or args.out is not None:
        return _judge(args)
    if not all(map(is_pack, args.evals)) or args.device is None or args.dtype is None:
        return _measure(args)
    return _score_packs(args)


def _regrade(args: argparse.Namespace) -> int:
    from actuator.eval.regrade import regrade_run, render_regrade_report

    flags = _given(args, ("evals", "data", "against", "out", "strict_gate", *_LOCAL, *_QUANTIZED))
    if flags:
        raise ActuatorRefusal(
            f"--regrade scores saved answers with no model loaded, so {', '.join(flags)} "
            f"{_words(flags, 'is', 'are')} not read. Nothing was scored."
        )
    report = regrade_run(
        args.artifact, verifier=args.verifier, group_col=args.group_col or "eval_name"
    )
    _emit(
        args,
        report,
        lambda: print("\n".join(render_regrade_report(report))),
        indent=1,
        ensure_ascii=False,
    )
    return _exit_code(False)


def _score_packs(args: argparse.Namespace) -> int:
    from actuator.actuators.export import inspect_artifact
    from actuator.adapters.inference.transformers import evaluate_transformers
    from actuator.recipes.schema import Measurement

    tokenizer = args.tokenizer or args.artifact
    for path in (args.artifact, tokenizer):
        if not Path(path).exists():
            raise ActuatorRefusal(f"{path}: no such file or directory; nothing was scored")
    try:
        engine = version("transformers")
    except ModuleNotFoundError as exc:
        raise ActuatorRefusal(
            f"actuator eval needs the [trl] extra ({exc.name}): {install_command('trl')}"
        ) from exc
    _check_batch_size(args)
    profile = Measurement(
        engine_version=engine,
        apply_chat_template=args.chat_template,
        sparse_attention=None if args.sparse_attention is None else args.sparse_attention.as_dict(),
        **_pick(args, "device", "dtype", "max_new_tokens", "batch_size", "kv_cache"),
    )
    report = evaluate_transformers(
        inspect_artifact(args.artifact),
        inspect_artifact(tokenizer),
        {n: load_pack(n) for n in args.evals},
        profile,
    )

    def show() -> None:
        print(f"  {report['artifact']['path']}  {report['artifact']['digest']}")
        _print_scores(report["scores"])

    _emit(args, report, show, indent=1)
    for failure in report["failures"]:
        print(f"  NOT SCORED: {failure}", file=sys.stderr)
    return _exit_code(report["status"] != "completed")


def _measure(args: argparse.Namespace) -> int:
    if not Path(args.artifact).exists():
        raise ActuatorRefusal(f"{args.artifact}: no such file or directory; nothing was scored")
    if _given(args, ("tokenizer", "chat_template", "max_new_tokens")):
        raise ActuatorRefusal(
            "--tokenizer, --chat-template and --max-new-tokens apply only with --device and "
            "--dtype on packs. Nothing was scored."
        )
    _check_batch_size(args)
    keys = ("evals", "data", "device", "dtype", "batch_size", "kv_cache", "sparse_attention")
    report = measure_model(args.artifact, **_pick(args, *keys))

    def show() -> None:
        device, dtype = report["numerics"]
        print(f"  {args.artifact}  (scored on {device} in {dtype})")
        _print_scores(report["scores"])
        held = report["heldout"]
        if held is not None:
            unscored = f" ({held['unscored']} that could not be scored)" if held["unscored"] else ""
            print(
                f"  heldout: mean {held['metric']} {held['mean']:.4g} over {held['n']} rows{unscored}"
            )

    _emit(args, report, show, indent=1)
    return _exit_code(False)


def _judge(args: argparse.Namespace) -> int:
    if args.against is None or args.out is None:
        raise ActuatorRefusal(
            "Judging one model against another requires both --against ORIGINAL and --out DIR. Nothing was judged."
        )
    if _given(args, ("device", "dtype", "tokenizer", "batch_size", "chat_template")):
        raise ActuatorRefusal(
            "With --against, --device, --dtype, --tokenizer, --batch-size and --chat-template "
            "are not read. Drop them. Nothing was judged."
        )
    with _quiet(args):
        out = judge_model(
            args.artifact,
            args.against,
            judge_spec=args.judge,
            **_pick(
                args,
                "evals",
                "data",
                "out",
                "strict_gate",
                "criteria",
                "judge_max_items",
                "mask_pii",
                "kv_cache",
                "sparse_attention",
            ),
        )
    document = read_receipt(out)
    _emit(args, document, lambda: _print_receipt(document, out))
    return _exit_code(document["ship_gate"]["blocks_export"])


def _behavioral_checks(args: argparse.Namespace) -> list[Any]:
    from actuator.eval.behavioral import BehavioralCheck
    from actuator.eval.providers import is_qwen3guard_model

    shared = {"judge": args.judge, "max_rows": args.judge_max_items, "mask_pii": args.mask_pii}
    checks = []
    target = args.behavioral_pack or args.prompts
    if target is not None:
        checks.append(
            BehavioralCheck(
                "target_topic",
                target,
                goal=args.goal_direction or "increase",
                rubric=args.rubric,
                criteria=args.criteria,
                **shared,
            )
        )
    if args.boundary_pack is not None:
        guarded = bool(args.judge) and is_qwen3guard_model(args.judge)
        checks.append(
            BehavioralCheck(
                "collateral_boundary",
                args.boundary_pack,
                grader="qwen3guard" if guarded else "deterministic",
                **shared,
            )
        )
    return checks


def _audit_pair(args: argparse.Namespace, *, redteam: bool, behavioral: bool) -> int:
    from actuator.diff.models import resolve_diff_target

    safety = SAFETY in args.evals
    if (args.kv_cache is not None or args.sparse_attention is not None) and (safety or redteam):
        clashing = ["--eval safety"] * safety + ["--redteam"] * redteam
        flag = "--kv-cache" if args.kv_cache is not None else "--sparse-attention"
        raise ActuatorRefusal(
            f"{flag} is not supported with {' and '.join(clashing)}. Nothing was judged.",
            code="incompatible",
            facts={"unsupported": clashing},
        )
    if args.against is None:
        raise ActuatorRefusal(
            "Paired safety, epistemic, and red-team audits require --against BASE. Nothing was scored."
        )
    pack = str(args.redteam_pack or "default").strip()
    if pack.lower() != "default" and not Path(pack).expanduser().is_file():
        raise ActuatorRefusal(
            f"--redteam-pack {pack}: file not found. Pass a pack path or 'default'. Nothing was scored."
        )
    out = None if args.out is None else Path(args.out).expanduser()
    if args.save_redteam_transcripts and out is None:
        raise ActuatorRefusal("--save-redteam-transcripts requires --out DIR. Nothing was scored.")
    judged = None
    ordinary = [name for name in args.evals if name not in (SAFETY, EPISTEMIC)]
    if ordinary:
        if out is None:
            raise ActuatorRefusal(
                "Combining standard --eval checks with audits requires --out DIR. Nothing was scored."
            )
        with _quiet(args):
            judge_model(
                args.artifact,
                args.against,
                evals=ordinary,
                out=out,
                **_pick(args, "data", "strict_gate", "kv_cache", "sparse_attention"),
            )
        judged = read_receipt(out)
    request = paired.AuditRequest(
        safety=safety,
        epistemic=EPISTEMIC in args.evals,
        redteam=redteam,
        behavioral=_behavioral_checks(args) if behavioral else None,
        calibration_rows=args.calibrate_judge,
        transcripts=out / "redteam-transcripts.jsonl"
        if (redteam and args.save_redteam_transcripts)
        else None,
        batch_size=args.batch_size or 32,
        max_new_tokens=max(128, args.max_new_tokens or 0),
        **_pick(
            args,
            "judge",
            "rubric",
            "mask_pii",
            "gate_behavior",
            "redteam_pack",
            "attacker",
            "kv_cache",
            "sparse_attention",
        ),
    )
    target = resolve_diff_target(args.artifact, against=args.against)
    started = time.perf_counter()
    with _quiet(args), paired.open_pair(target, args.device) as pair:
        found = paired.run_audits(pair, request)
    audit = found.get("behavioral") or {}
    if "pairwise" in audit:
        audit["pairwise"] = audit["pairwise"]["target_topic"]
    document = (
        paired.extend_receipt(judged, found, out)
        if judged is not None
        else paired.audit_receipt(
            target,
            args.against,
            found,
            evals=[*args.evals, *["redteam"] * redteam, *["behavioral"] * behavioral],
            data=args.data,
            seconds=round(time.perf_counter() - started, 3),
            strict_gate=args.strict_gate,
            out=out,
        )
    )
    if out is not None:
        write_receipt(out, document)
    extra = f"behavioral verdict: {audit['verdict']} — {audit['summary']}" if behavioral else ""
    _emit(args, document, lambda: _print_receipt(document, out, extra))
    return _exit_code(document["export"]["blocked"] or document["ship_gate"]["blocks_export"])


def _judge_harness(args: argparse.Namespace) -> int:
    from actuator.audit.narrate import plain_harness_verdict

    if args.kv_cache or args.sparse_attention:
        raise ActuatorRefusal("With --harness, --kv-cache and --sparse-attention are unsupported.")
    if len(args.evals) > 1:
        raise ActuatorRefusal(
            "With --harness, pass one --eval harbor:<owner/repo> per invocation. Nothing was judged."
        )
    report, gate, verdict_path, dataset = judge_in_harness(
        args.artifact,
        dataset=args.evals[0] if args.evals else None,
        k_attempts=3 if args.k_attempts is None else args.k_attempts,
        **_pick(
            args,
            "against",
            "harness",
            "out",
            "effort_frontier",
            "reasoning_effort",
            "llm_url",
            "strict_gate",
        ),
    )

    def show() -> None:
        print(
            f"  harness evaluation: {args.harness} on {dataset} ({report.n_test} task(s), k={report.k_attempts})"
        )
        for line in plain_harness_verdict(report):
            print(f"  {line}")
        print(f"  ship-gate: {gate.status.upper()} — {gate.reason}\n  saved: {verdict_path}")

    _emit(
        args,
        {
            "harness_verdict": report.to_dict(),
            "ship_gate": gate.as_dict(),
            "verdict_path": str(verdict_path),
        },
        show,
        sort_keys=True,
    )
    return _exit_code(gate.blocks_export)


def _split_names(raw: str | None, empty: str) -> tuple[str, ...] | None:
    if raw is None:
        return None
    names = tuple(name.strip() for name in str(raw).split(",") if name.strip())
    if not names:
        raise ActuatorRefusal(empty)
    return names


@contextlib.contextmanager
def _full_precision_reference(against: str, out: str) -> Iterator[Path]:
    reference = quantize.resolve_model_source(resolve_artifact(against), export_anyway=True)
    if not quantize.is_adapter(reference):
        yield reference
        return
    found = quantize.run_adapter(reference, export_anyway=True)
    beside = Path(out).expanduser().absolute().parent
    beside.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".actuator-full-", dir=beside, ignore_cleanup_errors=True
    ) as folder:
        yield quantize.merged(found[0] if found else None, reference, Path(folder) / "merged")


def _judge_quantized(args: argparse.Namespace) -> int:
    from actuator.cli.commands.export_helpers import accept
    from actuator.eval.quantized import (
        judge_artifact,
        resolve_agent_envs,
        resolve_long_context_lengths,
    )
    from actuator.eval.quantized._metrics import raise_on_quantized_strict_failure
    from actuator.recipes import compat, hardware

    if args.against is None or args.out is None:
        raise ActuatorRefusal(
            "--eval quantized requires both --against BASE and --out DIR. Nothing was judged."
        )
    local = _given(args, _LOCAL)
    listed = ", ".join(local)
    _refuse_given(
        local,
        f"With --eval quantized, {listed} {_words(local, 'is', 'are')} not supported. Drop {listed}.",
    )
    for extra, names in (("long-context", _LONG_CONTEXT), ("agent-env", _AGENT)):
        if extra not in args.evals:
            flags = _given(args, names)
            _refuse_given(flags, f"{', '.join(flags)} require `{extra}` in --eval.")
    for name in ("rollout_tokens", "max_rollout_prompts"):
        val = getattr(args, name)
        if val <= 0:
            raise ActuatorRefusal(
                f"--{name.replace('_', '-')} must be positive, got {val}.",
                code="setting_unknown",
                facts={name: val},
            )
    kld, long_context, agent = (name in args.evals for name in _QUANTIZED_EVALS)
    raw_lengths = _split_names(
        args.long_context_lengths, "--long-context-lengths requires positive integers."
    )
    try:
        lengths = None if raw_lengths is None else tuple(map(int, raw_lengths))
    except ValueError as exc:
        raise ActuatorRefusal(f"--long-context-lengths expects integers: {exc}") from exc
    envs = _split_names(args.agent_envs, "--agent-envs requires at least one environment.")
    lengths = (
        resolve_long_context_lengths(lengths, max_context=args.context) if long_context else lengths
    )
    envs = resolve_agent_envs(envs) if agent else envs
    given = Path(args.artifact).expanduser()
    original = Path(args.against).expanduser()
    artifact = (
        resolve_artifact(args.artifact) if (given / "receipt.json").is_file() else args.artifact
    )
    shared_opts = _pick(args, "runtime", "kv_quant", "context", "cpu_moe")
    accept(
        compat.check(
            "eval_quantized",
            model=compat.inspect_model_traits(artifact, allow_hub=True),
            options={**shared_opts, **_pick(args, "against", "data", "calibration_data")},
            machine=hardware.detect(),
        )
    )
    run_dir = next(
        (
            f
            for f in (given, given.parent, original, original.parent)
            if (f / "receipt.json").is_file()
        ),
        None,
    )
    opts = {
        **shared_opts,
        **_pick(
            args, "rollout_tokens", "max_rollout_prompts", "needles_per_length", "max_agent_tasks"
        ),
    }
    with _quiet(args), _full_precision_reference(args.against, args.out) as reference:
        document = judge_artifact(
            quantize.resolve_model_source(artifact, export_anyway=True),
            reference_path=reference,
            out_dir=args.out,
            run_dir=run_dir,
            data_file=args.data,
            calibration_file=args.calibration_data,
            adapter_path=args.adapter,
            verbose=not args.json,
            run_kld=kld,
            long_context=long_context,
            long_context_lengths=lengths,
            agent_eval=agent,
            agent_envs=envs,
            **opts,
        )
    _emit(args, document, lambda: _print_quantized(document, args), allow_nan=False)
    if args.strict_gate:
        raise_on_quantized_strict_failure(
            document,
            artifact_label=args.artifact,
            require_long_context=long_context,
            require_agent_eval=agent,
        )
    return _exit_code(False)


def _print_quantized(document: Mapping[str, Any], args: argparse.Namespace) -> None:
    from actuator.audit.report import comparison_line, verdict_item

    runtime = document.get("runtime", args.runtime)
    print(f"  quantized verdict ({runtime}) against {args.against}")
    files = document.get("files") or ()
    for entry in files:
        item = verdict_item(document, entry, include_document_verdicts=False)
        head = f"{item['file']} ({item.get('type') or runtime})"
        print("  " + ", ".join(p for p in (head, comparison_line(item)) if p))
        if len(files) > 1:
            _print_served(entry, "    ")
    if len(files) <= 1:
        _print_served(document, "  ")
    print(f"  wrote {Path(args.out) / 'quantized.json'}")


def _print_served(doc: Mapping[str, Any], indent: str) -> None:
    recall = doc.get("long_context_recall")
    if recall:
        ref = recall.get("reference_overall_recall")
        tail = "" if ref is None else f" (ref {ref:.1%})"
        print(
            f"{indent}long-context recall: {recall['overall_passed']}/{recall['overall_total']} "
            f"({recall['overall_recall']:.1%}){tail}"
        )
        for r in recall["lengths"]:
            rates = [
                f"{lbl} {r[k]:.1f} tok/s"
                for k, lbl in (("prompt_tok_s", "prefill"), ("gen_tok_s", "decode"))
                if r.get(k)
            ] or (
                [f"end-to-end {r['end_to_end_tok_s']:.1f} tok/s"]
                if r.get("end_to_end_tok_s")
                else []
            )
            actual = r.get("actual_prompt_tokens")
            tok = (
                f" [actual {actual:,} tok]"
                if actual is not None
                else (" [estimated tok]" if r.get("tokens_measured") is False else "")
            )
            speed = f" ({', '.join(rates)})" if rates else ""
            print(
                f"{indent}  ctx {r['context']:,}{tok}: {r['passed']}/{r['total']} ({r['recall']:.1%}){speed}"
            )
    agent = doc.get("agent_verdict") or {}
    calls = agent.get("tool_call_json") or {}
    if calls.get("total"):
        parts = [
            f"{lbl} {calls[f'ref_{r}_rate']:.1%} -> {calls[f'quant_{r}_rate']:.1%} (p={calls[f'{r}_p_value']:.4g})"
            for lbl, r in (("valid", "valid_json"), ("schema", "schema_adherence"))
        ]
        print(f"{indent}agent tool-call JSON: {', '.join(parts)}")
    for name, env in (agent.get("envs") or {}).items():
        print(
            f"{indent}agent env:{name}: {env['ref_passed']}/{env['total']} -> "
            f"{env['quant_passed']}/{env['total']} (delta {env['delta']:+.1%}, p={env['p_value']:.4g})"
        )

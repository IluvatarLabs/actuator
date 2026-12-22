"""CLI exit constants, canary argv preprocessing, and eval/control flag registration & parsing."""

from __future__ import annotations

import argparse
import contextlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, write_refusal

EXIT_OK = 0
EXIT_REFUSED = 2
EXIT_BLOCKED = 2
EXIT_CRASH = 3
EXIT_INDETERMINATE = 4

EVAL_MODES = ("fast", "strict", "none")
EXPORT_MODES = ("adapter", "merged", "lora-gguf", "bundle")
DEFAULT_EVAL_MODE = "fast"
DEFAULT_EXPORT_MODE = "adapter"
RECIPE_FILENAME = "recipe.yaml"

_CANARY_ZERO_ARG_FLAGS: frozenset[str] = frozenset(
    {
        "-h",
        "--help",
        "-V",
        "--version",
        "-v",
        "--verbose",
        "--dry-run",
        "--plan",
        "--json",
        "--no-eval",
        "--verify-export",
        "--strict-gate",
        "--safety-canary",
        "--overwrite",
        "--preserve-safety",
        "--early-stop",
        "--full-finetuning",
        "--no-cache",
    }
)


def record_refusal(exc: BaseException) -> None:
    from actuator.cli import launch

    if not launch.inside_launch():
        write_refusal(exc)


def _looks_like_data_spec(token: str) -> bool:
    if any(ch in token for ch in ("/", "\\", ".", ":")):
        return True
    try:
        return Path(token).expanduser().exists()
    except OSError:
        return False


def preprocess_canary_argv(
    argv: Sequence[str] | None, *, zero_arg_flags: frozenset[str] | None = None
) -> list[str] | None:
    if argv is None:
        return None
    from actuator.eval.spec import is_canary_suite_spec

    items = list(argv)
    if "--canary" not in items:
        return items
    first_pos_idx = next((idx for idx, tok in enumerate(items) if not tok.startswith("-")), None)
    if first_pos_idx is None or items[first_pos_idx] not in ("train", "run"):
        return items
    flag_zero = zero_arg_flags if zero_arg_flags is not None else _CANARY_ZERO_ARG_FLAGS
    out: list[str] = []
    i = 0
    end_of_opts = False
    seen_pos = False
    while i < len(items):
        tok = items[i]
        if i <= first_pos_idx or tok == "--":
            end_of_opts = end_of_opts or tok == "--"
            out.append(tok)
            i += 1
            continue
        if not end_of_opts and tok == "--canary":
            nxt = items[i + 1] if i + 1 < len(items) else None
            if (
                not seen_pos
                and nxt is not None
                and not nxt.startswith("-")
                and not is_canary_suite_spec(nxt)
                and _looks_like_data_spec(nxt)
            ):
                out.append("--canary=general")
                i += 1
            elif nxt is not None and not nxt.startswith("-"):
                out.extend((tok, nxt))
                i += 2
            else:
                out.append(tok)
                i += 1
            continue
        if not end_of_opts and tok.startswith("-"):
            out.append(tok)
            if (
                "=" not in tok
                and tok not in flag_zero
                and i + 1 < len(items)
                and not items[i + 1].startswith("-")
            ):
                out.append(items[i + 1])
                i += 2
            else:
                i += 1
            continue
        seen_pos = True
        out.append(tok)
        i += 1
    return out


def _add_v2_execution_flags(parser: argparse.ArgumentParser, *, is_train: bool) -> None:
    eg = parser.add_argument_group("evaluation & export")
    extra_eval = (
        (
            "; train also accepts heldout or a probe pack, or lm-eval:<task>, which only the "
            "strict check scores, so it runs that check"
        )
        if is_train
        else ""
    )
    eg.add_argument(
        "--eval",
        dest="eval",
        default=DEFAULT_EVAL_MODE if is_train else None,
        metavar="{fast,strict,none,safety,epistemic}",
        help=(
            "evaluation mode: fast (default: 1-process in-memory adapter-toggled scoring + "
            "greedy EOS/loop check), strict (fresh-process verification of serialized export "
            "bytes), none (skip eval, train on 100%% of rows), safety (paired 2x2 refusal + "
            "over-refusal calibration), epistemic (abstention + MCQ calibration), or "
            f"judge:<model> (blind A/B pairwise LLM judge){extra_eval}"
        ),
    )
    eg.add_argument(
        "--no-eval",
        action="store_true",
        help="alias for --eval none: train on 100%% of rows and skip evaluation",
    )
    eg.add_argument(
        "--verify-export",
        action="store_true",
        help="alias for --eval strict: verify serialized export bytes in a fresh process",
    )
    eg.add_argument(
        "--strict-gate",
        action="store_true",
        help=(
            "block export and exit 2 on significant regression or generation warning "
            "(default: advisory — always saves the model and prints the Verdict)"
        ),
    )
    eg.add_argument(
        "--export",
        dest="export_mode",
        choices=EXPORT_MODES,
        default=None,
        help=(
            "artifact to write after training: adapter (default for LoRA, <1s), merged (full "
            "16-bit; default for full-weight ActGRA and full-parameter ES), or lora-gguf "
            "(direct llama.cpp --lora GGUF adapter)"
        ),
    )
    eg.add_argument(
        "--canary",
        nargs="?",
        const="general",
        default=None,
        metavar="{general,science,safety}",
        help=(
            "run built-in forgetting canary suite(s) alongside held-out eval: general "
            "(default when bare --canary), science, safety, or comma-separated (e.g. "
            "general,science); the default check (--eval fast) alone scores it"
        ),
    )
    eg.add_argument(
        "--safety-canary",
        action="store_true",
        help=(
            "run the paired 2x2 safety refusal + benign over-refusal + harmless KL "
            "calibration audit"
        ),
    )
    eg.add_argument(
        "--judge",
        default=None,
        metavar="MODEL",
        help="blind position-swapped pairwise LLM judge model (e.g. openai/gpt-4o-mini)",
    )
    eg.add_argument(
        "--overwrite",
        action="store_true",
        help="reuse or replace an existing --out directory instead of refusing",
    )

    cg = parser.add_argument_group(
        "optional ML-native control (omitted when not passed; zero calibration passes)"
    )
    cg.add_argument(
        "--preserve-kl",
        type=float,
        default=None,
        metavar="FLOAT",
        help="live-batch KL-to-reference preservation penalty via LoRA disable_adapter()",
    )
    cg.add_argument(
        "--replay-mix",
        type=str,
        default=None,
        metavar="PATH:RATIO",
        help="mix a general-instruct replay dataset at RATIO (e.g. general.jsonl:0.1)",
    )
    cg.add_argument(
        "--adaptive-kl",
        type=float,
        default=None,
        metavar="FLOAT",
        help="multiplicative dual controller steering KL divergence toward TARGET",
    )
    cg.add_argument(
        "--adaptive-kl-ema",
        type=float,
        default=None,
        metavar="FLOAT",
        help="EMA smoothing alpha for --adaptive-kl (default: 0.25)",
    )
    cg.add_argument(
        "--adaptive-kl-factor",
        type=float,
        default=None,
        metavar="FLOAT",
        help="multiplicative damping factor (> 1.0) for --adaptive-kl (default: 1.15)",
    )
    cg.add_argument(
        "--preserve-safety",
        action="store_true",
        help=(
            "interleave Safe-SFT safety KL anchoring during training and run the paired "
            "safety audit"
        ),
    )
    cg.add_argument(
        "--safety-data",
        type=str,
        default=None,
        metavar="FILE",
        help="custom safety anchor JSONL/JSON dataset for --preserve-safety",
    )
    cg.add_argument(
        "--agem",
        action="store_true",
        help="project conflicting task gradients orthogonal to the KL/retain anchor (A-GEM)",
    )
    cg.add_argument(
        "--early-stop",
        action="store_true",
        help=(
            "stop early on dev-loss plateau via TRL EarlyStoppingCallback (enables "
            "select_best, patience=3)"
        ),
    )


def resolve_eval_flags(args: Any) -> tuple[str, str | None, str | None]:
    from actuator.eval.spec import CANARY, EPISTEMIC, SAFETY, canary_as_check, lm_eval_task

    on_run = getattr(args, "command", None) == "run"
    ends = "Nothing was run." if on_run else "Nothing was written."
    no_eval = bool(getattr(args, "no_eval", False))
    verify_export = bool(getattr(args, "verify_export", False))
    raw_eval = getattr(args, "eval", None)
    raw_judge = getattr(args, "judge", None)
    explicit_judge: str | None = None
    if raw_judge is not None and str(raw_judge).strip():
        explicit_judge = str(raw_judge).strip().removeprefix("judge:").strip()
        if not explicit_judge:
            raise ActuatorRefusal(
                "--judge needs a model identifier (e.g. --judge openai/gpt-4o-mini)."
            )
    if no_eval and verify_export:
        raise ActuatorRefusal(
            (
                "--no-eval and --verify-export conflict: pick --no-eval (skip evaluation) or "
                "--verify-export (strict fresh-process export verification)."
            )
        )
    if no_eval:
        if raw_eval not in (None, "", DEFAULT_EVAL_MODE, "none", "heldout"):
            raise ActuatorRefusal(
                f"--no-eval conflicts with --eval {raw_eval!r}: leave out one of them."
            )
        return "none", None, None
    lm_eval = not on_run and lm_eval_task(str(raw_eval or "")) is not None
    if verify_export:
        if raw_eval not in (None, "", DEFAULT_EVAL_MODE, "strict", "heldout") and not lm_eval:
            raise ActuatorRefusal(
                f"--verify-export conflicts with --eval {raw_eval!r}: leave out one of them."
            )
        return "strict", explicit_judge, str(raw_eval) if lm_eval else "heldout"
    if raw_eval is None or raw_eval == "":
        return DEFAULT_EVAL_MODE, explicit_judge, "heldout"
    text = str(raw_eval).strip()
    if text in EVAL_MODES:
        return (
            text,
            (None if text == "none" else explicit_judge),
            (None if text == "none" else "heldout"),
        )
    if text.startswith("judge:group:"):
        raise ActuatorRefusal(
            (
                "--eval judge:group:<model> is a relative group GRPO reward spec, not a "
                "pairwise Verdict judge. Pass --reward judge:group:<model> for GRPO training "
                "or --eval judge:<model> for blind pairwise evaluation."
            )
        )
    if text.startswith("judge:"):
        judge_model = text.removeprefix("judge:").strip()
        if not judge_model:
            raise ActuatorRefusal(
                (
                    "--eval judge:<model> needs a model identifier (e.g. --eval "
                    "judge:openai/gpt-4o-mini)."
                )
            )
        if explicit_judge is not None and explicit_judge != judge_model:
            raise ActuatorRefusal(
                f"--eval judge:{judge_model} conflicts with --judge {explicit_judge}: pass one."
            )
        return "fast", judge_model, "heldout"
    if text == "heldout":
        return "fast", explicit_judge, "heldout"
    eval_tokens = [tok.strip().lower() for tok in text.split(",") if tok.strip()]
    if eval_tokens and all(tok in (SAFETY, EPISTEMIC) for tok in eval_tokens):
        if SAFETY in eval_tokens:
            args.safety_audit = True
        if EPISTEMIC in eval_tokens:
            args.epistemic = True
        return "fast", explicit_judge, "heldout"
    if text == CANARY:
        raise ActuatorRefusal(
            (
                f"{canary_as_check('--eval', 'pass --canary instead, and the default check makes it')}"
                f" {ends}"
            )
        )
    if lm_eval:
        return "strict", explicit_judge, text
    if on_run:
        raise ActuatorRefusal(
            (
                f"--eval {text!r} is not supported by `actuator run`; use fast, strict, none, "
                "safety, epistemic, or judge:<model>."
            )
        )
    return "fast", explicit_judge, text


def typed_mode(args: Any) -> str | None:
    raw = getattr(args, "eval", None)
    on_run = getattr(args, "command", None) == "run"
    typed = [
        flag
        for flag, on in (
            ("--verify-export", getattr(args, "verify_export", False)),
            ("--no-eval", getattr(args, "no_eval", False)),
            (
                f"--eval {raw}",
                raw not in (None, "") and (on_run or raw not in (DEFAULT_EVAL_MODE, "heldout")),
            ),
        )
        if on
    ]
    return " and ".join(typed) or None


def refuse_unscored_canary(args: Any, eval_mode: str) -> None:
    from actuator.eval.spec import eval_unscored, format_canary_suites, normalize_canary_suites

    suites = normalize_canary_suites(getattr(args, "canary", None))
    typed = typed_mode(args) or f"--eval {eval_mode}"
    checks: list[tuple[str, str]] = []
    if suites:
        checks.append(("canary check", format_canary_suites(suites)))
    if (
        bool(getattr(args, "safety_canary", False))
        or bool(getattr(args, "preserve_safety", False))
        or bool(getattr(args, "safety_audit", False))
    ):
        s_flag = (
            "--safety-canary"
            if getattr(args, "safety_canary", False)
            else (
                "--preserve-safety" if getattr(args, "preserve_safety", False) else "--eval safety"
            )
        )
        checks.append(("safety calibration check", s_flag))
    if getattr(args, "epistemic", False):
        checks.append(("epistemic calibration check", "--eval epistemic"))
    for label, flag in checks:
        refusal = eval_unscored(
            label,
            flag,
            eval_mode,
            typed,
            leave_mode=f"Leave out {typed}",
            leave_check=f"leave out {flag}",
        )
        if (refusal) is not None:
            raise ActuatorRefusal(f"{refusal} Nothing was written.", code="canary_unscored")


def parse_control_flags(args: Any, base: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    preserve_kl = getattr(args, "preserve_kl", None)
    replay_mix = getattr(args, "replay_mix", None)
    adaptive_kl = getattr(args, "adaptive_kl", None)
    adaptive_ema = getattr(args, "adaptive_kl_ema", None)
    adaptive_factor = getattr(args, "adaptive_kl_factor", None)
    preserve_safety = bool(getattr(args, "preserve_safety", False))
    safety_data = getattr(args, "safety_data", None)
    agem = bool(getattr(args, "agem", False))
    if safety_data is not None and not preserve_safety:
        raise ActuatorRefusal(
            (
                "--safety-data requires --preserve-safety. Pass --preserve-safety or leave "
                "out --safety-data."
            )
        )
    if (
        all(
            x is None for x in (preserve_kl, replay_mix, adaptive_kl, adaptive_ema, adaptive_factor)
        )
        and not preserve_safety
        and not agem
    ):
        return None
    recipe_control: dict[str, Any] = {}
    if base:
        from actuator.recipes.schema import normalize_control_dict

        with contextlib.suppress(ValueError):
            recipe_control = normalize_control_dict(base)
    cfg: dict[str, Any] = {"enabled": True}
    preserve: dict[str, Any] = {}
    if preserve_kl is not None:
        if not math.isfinite(preserve_kl) or preserve_kl < 0.0:
            raise ActuatorRefusal(
                f"--preserve-kl must be a finite number >= 0, got {preserve_kl!r}."
            )
        preserve["kl_coef"] = float(preserve_kl)
    if preserve_safety:
        preserve["safety_anchor"] = True
        if safety_data is not None:
            s_path = Path(str(safety_data)).expanduser()
            if not s_path.is_file():
                raise ActuatorRefusal(
                    (
                        f"--safety-data {safety_data}: file not found. Provide an existing "
                        "JSONL or JSON file."
                    )
                )
            preserve["safety_dataset"] = str(s_path.resolve())
    if replay_mix is not None:
        raw = str(replay_mix).strip()
        if ":" not in raw:
            raise ActuatorRefusal(
                (
                    f"--replay-mix {replay_mix!r} requires PATH:RATIO (e.g. "
                    "general.jsonl:0.1); provide a replay dataset file or Hub id followed by "
                    ":RATIO."
                )
            )
        replay_path, ratio_text = raw.rsplit(":", 1)
        replay_path = replay_path.strip()
        if not replay_path:
            raise ActuatorRefusal(
                f"--replay-mix {replay_mix!r} needs PATH:RATIO (e.g. general.jsonl:0.1)."
            )
        try:
            ratio = float(ratio_text)
        except ValueError:
            raise ActuatorRefusal(
                (
                    f"--replay-mix {replay_mix!r}: RATIO must be a number in (0, 1) (e.g. "
                    "general.jsonl:0.1)."
                )
            ) from None
        if not math.isfinite(ratio) or not (0.0 < ratio < 1.0):
            raise ActuatorRefusal(
                f"--replay-mix {replay_mix!r}: RATIO must satisfy 0 < RATIO < 1, got {ratio}."
            )
        preserve["replay_ratio"], preserve["replay_dataset"], cfg["replay_dataset"] = (
            ratio,
            replay_path,
            replay_path,
        )
    if agem:
        preserve["project_conflicts"] = True
    if preserve:
        cfg["preserve"] = preserve
    if adaptive_kl is not None:
        if not math.isfinite(adaptive_kl) or adaptive_kl < 0.0:
            raise ActuatorRefusal(
                f"--adaptive-kl must be a finite number >= 0, got {adaptive_kl!r}."
            )
        cfg["adaptive_kl"] = {"target": float(adaptive_kl)}
    if adaptive_ema is not None:
        if not math.isfinite(adaptive_ema) or not (0.0 < adaptive_ema <= 1.0):
            raise ActuatorRefusal(f"--adaptive-kl-ema must be in (0, 1], got {adaptive_ema!r}.")
        if adaptive_kl is None and not isinstance(recipe_control.get("adaptive_kl"), Mapping):
            raise ActuatorRefusal("--adaptive-kl-ema requires --adaptive-kl TARGET.")
        cfg.setdefault("adaptive_kl", {})["ema_alpha"] = float(adaptive_ema)
    if adaptive_factor is not None:
        if not math.isfinite(adaptive_factor) or adaptive_factor <= 1.0:
            raise ActuatorRefusal(
                f"--adaptive-kl-factor must be a finite number > 1.0, got {adaptive_factor!r}."
            )
        if adaptive_kl is None and not isinstance(recipe_control.get("adaptive_kl"), Mapping):
            raise ActuatorRefusal("--adaptive-kl-factor requires --adaptive-kl TARGET.")
        cfg.setdefault("adaptive_kl", {})["factor"] = float(adaptive_factor)

    own_adaptive = recipe_control.get("adaptive_kl")
    own_start = own_adaptive.get("init_value") if isinstance(own_adaptive, Mapping) else None
    if (
        preserve_kl is not None
        and preserve_kl > 0
        and (adaptive_kl is not None or isinstance(own_adaptive, Mapping))
    ):
        cfg.setdefault("adaptive_kl", {})["init_value"] = float(preserve_kl)
    elif adaptive_kl is not None:
        own_preserve = recipe_control.get("preserve")
        weight = own_preserve.get("kl_coef") if isinstance(own_preserve, Mapping) else None
        cfg["adaptive_kl"]["init_value"] = (
            own_start
            if own_start is not None
            else (float(weight) if isinstance(weight, (int, float)) and weight > 0 else 0.05)
        )
    if not recipe_control:
        return cfg
    from actuator.recipes.schema import merge_control

    return merge_control(recipe_control, cfg)

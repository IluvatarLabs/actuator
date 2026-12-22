"""Flag validation, dataset loading, split planning, and ``compile_train`` entry point."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from actuator.data.cli import SPLIT_DEFAULTS
from actuator.data.rows import parse_columns
from actuator.errors import ActuatorRefusal
from actuator.eval.spec import (
    EPISTEMIC,
    SAFETY,
    eval_unscored,
    format_canary_suites,
    is_pack,
    judge_target,
    normalize_canary_suites,
)
from actuator.recipes import hardware, named
from actuator.recipes.pipeline import local_dataset_path
from actuator.recipes.schema import HARBOR
from actuator.recipes.train._compile_validate import (
    _CompileState,
    _load_and_validate_sources,
    _refuse_if,
    _validate_method_and_rewards,
    _validate_training_options_and_plan_split,
)
from actuator.recipes.train.assemble import _select_model_and_emit
from actuator.recipes.train.constants import (
    _COOPT_MODES,
    _GOAL_MAP,
    _HARNESS_OPT_ENGINES,
    _MANAGED_ENV_PREFIXES,
    _SELF_DISTILL_ALIASES,
    DEFAULT_EVAL,
    Note,
    _example,
    _mix_weights,
)

_COMPILE_TRAIN_OPTIONS = frozenset(
    {
        "split_counts",
        "harness",
        "coopt",
        "harness_opt",
        "guard",
        "efficiency_shaping",
        "reflection_model",
        "reflection_api_base",
    }
)


def _opt(options: Mapping[str, Any], args: Any, name: str, default: Any = None) -> Any:
    return options[name] if options.get(name) is not None else getattr(args, name, default)


def _str_opt(val: Any) -> str | None:
    return s if (val is not None and (s := str(val).strip())) else None


def _init_harness_and_teacher(
    args: Any, typed: dict[str, Any], options: Mapping[str, Any]
) -> dict[str, Any]:
    raw_method = getattr(args, "method", None)
    raw_goal = getattr(args, "goal", "auto") or "auto"
    effective_goal = raw_goal
    if raw_method:
        norm = str(raw_method).strip().lower()
        if raw_goal not in ("auto", norm):
            raise ActuatorRefusal(
                (
                    f"--goal {raw_goal} conflicts with --method {raw_method}: pass one of "
                    "them. Nothing was written."
                )
            )
        effective_goal = raw_goal = norm
    is_self_distill = effective_goal in _SELF_DISTILL_ALIASES
    eff_harness = _str_opt(_opt(options, args, "harness"))
    raw_coopt = _opt(options, args, "coopt")
    raw_hopt = _opt(options, args, "harness_opt")
    eff_coopt = (_str_opt(raw_coopt) or "off").lower()
    eff_hopt = s.lower() if (s := _str_opt(raw_hopt)) is not None else None
    wants_pipe = eff_coopt == "alternating" or eff_hopt is not None
    _refuse_if(
        (
            (
                eff_coopt not in _COOPT_MODES,
                (
                    f"--coopt {raw_coopt!r} is not supported; choose one of "
                    f"{', '.join(_COOPT_MODES)}. Nothing was written."
                ),
            ),
            (
                eff_hopt is not None and eff_hopt not in _HARNESS_OPT_ENGINES,
                (
                    f"--harness-opt {raw_hopt!r} is not supported; choose one of "
                    f"{', '.join(_HARNESS_OPT_ENGINES)}. Nothing was written."
                ),
            ),
            (
                wants_pipe and eff_harness is None,
                (
                    f"{'--coopt alternating' if eff_coopt == 'alternating' else f'--harness-opt {eff_hopt}'}"
                    " requires naming the external agent harness with --harness NAME (for "
                    "example --harness pi). Nothing was written."
                ),
            ),
        )
    )
    if eff_harness is not None:
        from actuator.harness.contracts import container_runs_refusal
        from actuator.recipes.stages import AGENT_TASKS_PLATFORM_CODE

        platform_reason = container_runs_refusal()
        if platform_reason is not None:
            raise ActuatorRefusal(
                f"{platform_reason} Nothing was written.", code=AGENT_TASKS_PLATFORM_CODE
            )
    typed_dt = typed.get("training.distill_teacher")
    if (
        args.teacher is not None
        and typed_dt is not None
        and str(args.teacher).strip() != str(typed_dt).strip()
    ):
        raise ActuatorRefusal(
            (
                f"--teacher {args.teacher!r} conflicts with --distill-teacher {typed_dt!r}: "
                "pass one of them. Nothing was written."
            )
        )
    raw_teacher = args.teacher if args.teacher is not None else typed_dt
    if is_self_distill and raw_teacher:
        raise ActuatorRefusal(
            f"--goal {raw_goal} with --teacher: self-distillation uses the model's own weights "
            "in memory (--teacher-model-kind base|ema|live) rather than an external --teacher. "
            "Leave out --teacher, or use --goal distill with --teacher. Nothing was written.",
            code="incompatible",
            facts={
                "rules": ["self_distill_external_teacher_conflict"],
                "plain": (
                    "Learning from hints uses the model as its own teacher, so it cannot "
                    "also take a separate teacher model. Remove the teacher model, or switch "
                    "the goal to learning from a teacher."
                ),
            },
            remedies=(
                {"set": {"teacher": None}, "label": "Remove the teacher model"},
                {"set": {"goal": "distill"}, "label": "Learn from a teacher model"},
            ),
        )
    raw_weight = getattr(args, "teacher_weight", None)
    bad_weight = raw_weight is not None and not (
        isinstance(raw_weight, (int, float))
        and not isinstance(raw_weight, bool)
        and math.isfinite(float(raw_weight))
        and float(raw_weight) > 0
    )
    _refuse_if(
        (
            (
                effective_goal == "distill" and not raw_teacher,
                (
                    "--goal distill without --teacher: --teacher / --distill-teacher is "
                    "required by --goal distill. Distillation trains toward a frozen teacher "
                    "(pass --distill-teacher self to distill from the frozen base model). "
                    "Nothing was written."
                ),
            ),
            (
                effective_goal == "mopd" and not raw_teacher,
                (
                    "--goal mopd without --teacher: pass --teacher <model> (or write a "
                    "recipe with transform.teacher_models / transform.teacher_server_urls). "
                    "Nothing was written."
                ),
            ),
            (
                typed_dt is not None and effective_goal != "distill",
                (
                    f"--goal {effective_goal} with --distill-teacher: --distill-teacher is "
                    "required by --goal distill and used by nothing else. Distillation "
                    "trains toward a frozen teacher (pass --distill-teacher self to distill "
                    "from the frozen base model). Nothing was written."
                ),
            ),
            (
                bool(args.teacher) and effective_goal not in ("distill", "mopd", "embed", "auto"),
                (
                    f"--goal {effective_goal} with --teacher: --teacher is used with --goal "
                    "distill or --goal mopd (learn from a teacher), --goal embed (guide "
                    "model for GISTEmbedLoss), or on prompts alone (--goal auto, which "
                    "trains GRPO) together with --teacher-weight. Nothing was written."
                ),
            ),
            (
                bad_weight,
                (
                    f"--teacher-weight {raw_weight}: the teacher's weight must be a number "
                    "above 0 (for example 0.1). Nothing was written."
                ),
            ),
        )
    )
    return {
        "raw_goal": raw_goal,
        "effective_goal": effective_goal,
        "is_self_distill": is_self_distill,
        "raw_teacher": raw_teacher,
        "self_teacher": isinstance(raw_teacher, str) and raw_teacher.strip().lower() == "self",
        "eff_harness": eff_harness,
        "eff_coopt": eff_coopt,
        "eff_harness_opt": eff_hopt,
        "eff_guard": bool(_opt(options, args, "guard", False)),
        "eff_efficiency_shaping": bool(_opt(options, args, "efficiency_shaping", False)),
        "eff_reflection_model": _str_opt(_opt(options, args, "reflection_model")),
        "eff_reflection_api_base": _str_opt(_opt(options, args, "reflection_api_base")),
        "wants_harness_pipeline": wants_pipe,
    }


def _init_eval_and_mac(
    args: Any, typed: dict[str, Any], effective_goal: str, gpus: int, eff_harness: str | None
) -> dict[str, Any]:
    eval_mode = (
        "strict"
        if getattr(args, "verify_export", False)
        else (
            "none"
            if getattr(args, "no_eval", False)
            else (getattr(args, "eval_mode", None) or "fast")
        )
    )
    canary_suites = normalize_canary_suites(getattr(args, "canary", None))
    safety_canary = bool(getattr(args, "safety_canary", False))
    preserve_safety = bool(getattr(args, "preserve_safety", False))
    safety_data = getattr(args, "safety_data", None)
    _refuse_if(
        (
            (
                safety_data is not None and not preserve_safety,
                (
                    "--safety-data requires --preserve-safety. Pass --preserve-safety or "
                    "remove --safety-data. Nothing was written."
                ),
            ),
            (
                safety_data is not None and not Path(str(safety_data)).expanduser().is_file(),
                (
                    f"--safety-data {safety_data}: file not found. Provide an existing JSONL "
                    "or JSON file. Nothing was written."
                ),
            ),
        )
    )
    raw_eval = getattr(args, "eval", DEFAULT_EVAL) or DEFAULT_EVAL
    judge = getattr(args, "judge", None)
    safety_audit = (
        bool(getattr(args, "safety_audit", False))
        or safety_canary
        or preserve_safety
        or ("safety" in canary_suites)
    )
    epistemic_explicit = epistemic = bool(getattr(args, "epistemic", False))
    if judge_target(raw_eval) is not None:
        judge = judge or raw_eval
        eval_spec = DEFAULT_EVAL
    else:
        tokens = [tok.strip().lower() for tok in str(raw_eval).split(",") if tok.strip()]
        if tokens and all(tok in (SAFETY, EPISTEMIC) for tok in tokens):
            safety_audit = safety_audit or (SAFETY in tokens)
            if EPISTEMIC in tokens:
                epistemic = epistemic_explicit = True
            eval_spec = DEFAULT_EVAL
        else:
            eval_spec = raw_eval
    if _GOAL_MAP.get(effective_goal) == "circuit_breaker":
        mf = "--verify-export" if getattr(args, "verify_export", False) else "--eval strict"
        _refuse_if(
            (
                (
                    eval_mode == "strict",
                    (
                        f"--method circuit-breaker cannot combine with {mf}: Circuit Breaker "
                        "runs single-process 1x-VRAM representation rerouting and uses "
                        "in-process --eval fast with --safety-canary (or --no-eval). Drop "
                        "--eval strict / --verify-export. Nothing was written."
                    ),
                ),
                (
                    gpus > 1,
                    (
                        f"--method circuit-breaker cannot combine with --gpus {gpus}: Circuit "
                        "Breaker runs in a single process (1x VRAM via disable_adapter()) "
                        "with in-process --eval fast / --safety-canary. Pass --gpus 1 (or "
                        "omit --gpus). Nothing was written."
                    ),
                ),
            )
        )
    if eval_mode != "fast":
        mf = (
            "--no-eval"
            if getattr(args, "no_eval", False)
            else (
                "--verify-export"
                if getattr(args, "verify_export", False)
                else f"--eval {eval_mode}"
            )
        )
        for label, flag_s, on in (
            ("canary check", format_canary_suites(canary_suites), bool(canary_suites)),
            (
                "safety calibration check",
                "--safety-canary"
                if safety_canary
                else ("--preserve-safety" if preserve_safety else "--eval safety"),
                safety_audit,
            ),
            ("epistemic calibration check", "--eval epistemic", epistemic),
        ):
            if on:
                msg = eval_unscored(
                    label,
                    flag_s,
                    eval_mode,
                    mf,
                    leave_mode=f"Leave out {mf}",
                    leave_check=f"leave out {flag_s}",
                )
                if msg:
                    raise ActuatorRefusal(f"{msg} Nothing was written.", code="canary_unscored")
    from actuator.adapters.mlx import MLX_CANNOT, mlx_cannot_check, mlx_refusal

    mac_lacks = [
        (MLX_CANNOT[name], flag, "leave out", flag)
        for name, flag, asked in (
            (
                "canary",
                format_canary_suites(canary_suites),
                bool(canary_suites) and eval_mode == "fast",
            ),
            *(
                (n, f"--{n.replace('_', '-')}", getattr(args, n, None) is not None)
                for n in ("preserve_kl", "replay_mix", "adaptive_kl")
            ),
            ("preserve", "--agem", bool(getattr(args, "agem", False))),
            ("early_stop", "--early-stop", bool(getattr(args, "early_stop", False))),
            *(
                (k, named.flag(f"training.{k}"), typed.get(f"training.{k}") not in (None, False))
                for k in ("select_best", "early_stopping_patience")
            ),
        )
        if asked
    ]
    if preserve_safety:
        mac_lacks.append(
            (
                "anchor safety guardrails during training",
                "--preserve-safety",
                "leave out",
                "--preserve-safety",
            )
        )
    if safety_audit and eval_mode == "fast" and not preserve_safety:
        sf = "--safety-canary" if safety_canary else "--eval safety"
        mac_lacks.append(("run the safety calibration check", sf, "leave out", sf))
    if eval_mode == "fast" and "science" in canary_suites:
        epistemic = True
    if epistemic_explicit and eval_mode == "fast":
        mac_lacks.append(
            (
                "run the epistemic calibration check",
                "--eval epistemic",
                "leave out",
                "--eval epistemic",
            )
        )
    if getattr(args, "control", None) and not any(
        f in ("--preserve-kl", "--replay-mix", "--adaptive-kl", "--preserve-safety", "--agem")
        for _, f, _, _ in mac_lacks
    ):
        mac_lacks.append((MLX_CANNOT["control"], "control", "leave out", "control"))
    if eval_mode == "fast" and is_pack(eval_spec):
        mac_lacks.append(
            (mlx_cannot_check(eval_spec), f"--eval {eval_spec}", "leave out", f"--eval {eval_spec}")
        )
    if getattr(args, "rubric_mode", None) == "veto":
        mac_lacks.append(
            (
                "let a judge only take points away",
                "--rubric-mode veto",
                "leave out",
                "--rubric-mode",
            )
        )
    typed_norm = getattr(args, "reward_normalization", None)
    if typed_norm not in (None, "group"):
        mac_lacks.append(
            (
                "scale the rewards other than within each group",
                f"--reward-normalization {typed_norm}",
                "leave out",
                "--reward-normalization",
            )
        )
    if args.teacher and getattr(args, "teacher_weight", None) is not None:
        mac_lacks.append(
            ("take guidance from a teacher model", "--teacher", "leave out", "--teacher")
        )
    if mac_lacks and typed.get("training.engine") == "mlx":
        raise ActuatorRefusal(
            mlx_refusal(mac_lacks, engine="Leave out --engine mlx", ends="Nothing was written.")
        )
    if eff_harness is not None and typed.get("training.engine") == "mlx":
        raise ActuatorRefusal(
            f"--harness {eff_harness} cannot run with --engine mlx: the MLX engine does not support external agent harness RL. "
            "Use frozen-weight --harness-opt gepa|skillopt against a local server, or run weight training on an NVIDIA CUDA host. Nothing was written."
        )
    embed_cfg = {
        k: getattr(args, k, None)
        for k in (
            "embed_loss",
            "matryoshka_dims",
            "embed_mini_batch",
            "query_prefix",
            "document_prefix",
        )
    }
    embed_flags = [
        f"--{k.replace('_', '-')}" for k, v in embed_cfg.items() if v not in (None, False, "")
    ]
    explicit_exp = getattr(args, "export_mode", None)
    return {
        "dry_run": bool(getattr(args, "dry_run", False)),
        "eval_mode": eval_mode,
        "strict_eval": eval_mode == "strict",
        "strict_gate": bool(getattr(args, "strict_gate", False)),
        "explicit_export_mode": explicit_exp,
        "export_mode": explicit_exp or "adapter",
        "embed_cfg": embed_cfg,
        "embed_flags_given": embed_flags,
        "canary_suites": canary_suites,
        "safety_audit": safety_audit,
        "epistemic": epistemic,
        "judge": judge,
        "preserve_safety": preserve_safety,
        "safety_data": safety_data,
        "eval_spec": eval_spec,
        "mac_lacks": mac_lacks,
    }


def compile_train(
    args: Any,
    *,
    mps_available: Callable[[], bool | None],
    cuda_levers_unavailable: Callable[..., str | None],
    vllm_unavailable: Callable[[], str | None],
    notices: list[Note] | None = None,
    **options: Any,
) -> tuple[dict[str, Any], list[str], Path]:
    """Compile ``actuator train`` CLI flags and data into ``(recipe_doc, comments, train_split_path)``."""
    unknown = set(options) - _COMPILE_TRAIN_OPTIONS
    if unknown:
        raise TypeError(
            f"compile_train() got unexpected keyword argument(s): {', '.join(sorted(unknown))}"
        )
    typed = named.typed(args)
    ht = _init_harness_and_teacher(args, typed, options)
    if typed.get("training.engine") == "unsloth":
        from actuator.adapters.trl.unsloth import vllm_problem

        vllm_here = vllm_unavailable

        def _unsloth_vllm() -> str | None:
            return vllm_problem(vllm_here)

        vllm_unavailable = _unsloth_vllm
    gpus = int(getattr(args, "gpus", 1) or 1)
    machine = hardware.detect()
    apple = machine.kind == "mps"
    no_cuda = (
        None
        if machine.kind == "cuda"
        else (
            "this is an Apple Silicon Mac, which has no CUDA"
            if apple
            else "no NVIDIA GPU here (nvidia-smi lists none)"
        )
    )
    names = named.compose(args.recipes or [])
    composed: dict[str, tuple[Any, str]] = {}
    for n in names:
        composed.update({k: (v, n) for k, v in named.read(n).items()})
    ev = _init_eval_and_mac(args, typed, ht["effective_goal"], gpus, ht["eff_harness"])
    env_flag = getattr(args, "environment", None)
    raw_data = list(getattr(args, "data", None) or ())
    managed_env: str | None = None
    wants_h = ht["eff_harness"] is not None or ht["wants_harness_pipeline"]
    if env_flag:
        managed_env = str(env_flag)
    elif len(raw_data) == 1 and (
        str(raw_data[0]).startswith(_MANAGED_ENV_PREFIXES)
        or (wants_h and str(raw_data[0]).startswith(HARBOR))
    ):
        managed_env = str(raw_data[0])
        raw_data = []
    else:
        if (wants_h) and (len(raw_data) == 1):
            cand = Path(str(raw_data[0])).expanduser()
            if (cand.is_dir()) and (any(cand.rglob("task.toml"))):
                managed_env = f"{HARBOR}{cand.resolve()}"
                raw_data = []
    if wants_h and not (managed_env and managed_env.startswith(HARBOR)):
        active = [
            f
            for f, on in (
                (f"--harness {ht['eff_harness']}", ht["eff_harness"] is not None),
                (f"--coopt {ht['eff_coopt']}", ht["eff_coopt"] == "alternating"),
                (f"--harness-opt {ht['eff_harness_opt']}", ht["eff_harness_opt"] is not None),
            )
            if on
        ]
        raise ActuatorRefusal(
            (
                f"{', '.join(active)} requires a verifiable Harbor task dataset "
                "(harbor:<owner/repo> or a local directory containing task.toml folders), "
                f"not {' and '.join(raw_data) if raw_data else str(managed_env or '<none>')!r}"
                ". Nothing was written."
            )
        )
    data = [_example(spec) for spec in raw_data]
    out = Path(args.out)
    ctx = _CompileState(
        args=args,
        typed=typed,
        composed=composed,
        names=names,
        machine=machine,
        apple=apple,
        mps=mps_available() if apple else False,
        no_cuda=no_cuda,
        gpus=gpus,
        managed_env=managed_env,
        raw_data=raw_data,
        data=data,
        shown=" and ".join(raw_data) if raw_data else str(managed_env or "safety-calibration"),
        weights=_mix_weights(getattr(args, "mix_weights", None), len(data)),
        columns=parse_columns(args.columns) if getattr(args, "columns", None) else None,
        locals_=[local_dataset_path(spec) for spec in data],
        out=out,
        train_rows=out / "data" / "train.jsonl",
        seed=SPLIT_DEFAULTS["seed"],
        cuda_levers_unavailable=cuda_levers_unavailable,
        vllm_unavailable=vllm_unavailable,
        notices=notices,
        split_counts=options.get("split_counts"),
        **ht,
        **ev,
    )
    _load_and_validate_sources(ctx)
    _validate_method_and_rewards(ctx)
    _validate_training_options_and_plan_split(ctx)
    return _select_model_and_emit(ctx)

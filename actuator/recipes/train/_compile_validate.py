"""Compile state container and dataset/method/reward/split validation stages."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from actuator.data.rows import (
    Validated,
    distinct_examples,
    hub_validated,
    prompted,
    validate,
    with_system_prompt,
)
from actuator.errors import ActuatorRefusal
from actuator.eval.heldout import recommend_split
from actuator.recipes import named
from actuator.recipes.optimizers import get_custom_optimizer
from actuator.recipes.train.constants import (
    _AUTO,
    _FULL_LORA_ENGINES,
    _GOAL_MAP,
    _ON_POLICY_SHAPES,
    _PLAIN_SHAPE,
    _PREFERENCE_BEST_PASSES,
    _PREFERENCE_KINDS,
    _REWARD_FORMS,
    _TRL_PASSES,
    DEFAULT_EVAL,
    Note,
    _model,
)


def _refuse_if(rules: Sequence[tuple[bool, str]]) -> None:
    for failed, msg in rules:
        if failed:
            raise ActuatorRefusal(msg)


@dataclass
class _CompileState:
    args: Any
    typed: dict[str, Any]
    composed: dict[str, tuple[Any, str]]
    names: list[str]
    machine: Any
    apple: bool
    mps: bool | None
    no_cuda: str | None
    gpus: int
    raw_goal: str
    effective_goal: str
    is_self_distill: bool
    raw_teacher: str | None
    self_teacher: bool
    eff_harness: str | None
    eff_coopt: str
    eff_harness_opt: str | None
    eff_guard: bool
    eff_efficiency_shaping: bool
    eff_reflection_model: str | None
    eff_reflection_api_base: str | None
    wants_harness_pipeline: bool
    dry_run: bool
    eval_mode: str
    strict_eval: bool
    strict_gate: bool
    explicit_export_mode: str | None
    export_mode: str
    embed_cfg: dict[str, Any]
    embed_flags_given: list[str]
    canary_suites: tuple[str, ...]
    safety_audit: bool
    epistemic: bool
    judge: str | None
    preserve_safety: bool
    safety_data: Any
    eval_spec: str
    mac_lacks: list[tuple[str, str, str, str]]
    managed_env: str | None
    raw_data: list[str]
    data: list[str]
    shown: str
    weights: list[float] | None
    columns: Any
    locals_: list[Path | None]
    out: Path
    train_rows: Path
    seed: int
    cuda_levers_unavailable: Callable[..., str | None]
    vllm_unavailable: Callable[[], str | None]
    notices: list[Note] | None
    split_counts: dict[str, int] | None
    head: list[str] = field(default_factory=list)
    unpinned: list[Note] = field(default_factory=list)
    sources: list[Validated] = field(default_factory=list)
    rows: Any = None
    tasks: bool = False
    images: bool = False
    kind: str = "sft"
    trl_rows: str | None = None
    unused: tuple[str, ...] = ()
    on_policy: bool = False
    system_prompt: str | None = None
    reward: str | None = None
    picked: tuple[str, str] | None = None
    teacher_weight: Any = None
    teacher_model_kind_arg: Any = None
    rubric_mode: Any = None
    reward_normalization: Any = None
    allow_high_lr: bool = False
    full: bool = False
    chosen_optim: Any = None
    custom_opt: Any = None
    actgra_full: bool = False
    use_lora: bool = True
    teacher: str | None = None
    typed_dev: float | None = None
    typed_unseen: float | None = None
    distinct: list[int] = field(default_factory=list)
    total_distinct: int = 0
    total_rows: int = 0
    skip_split: bool = False
    split_advisory: str | None = None
    plain_advisory: str | None = None

    def chosen(self, key: str, default: Any = None) -> Any:
        return self.typed[key] if key in self.typed else self.composed.get(key, (default,))[0]


def _load_and_validate_sources(ctx: _CompileState) -> None:
    goal = None if ctx.is_self_distill else _GOAL_MAP.get(ctx.effective_goal)
    prefer = None if goal == "circuit_breaker" else goal
    ctx.sources = [
        validate(local, columns=ctx.columns, prefer=prefer)
        if local is not None
        else hub_validated(spec, columns=ctx.columns, prefer=prefer)
        for spec, local in zip(ctx.data, ctx.locals_, strict=True)
    ]
    if ctx.managed_env is not None and not ctx.sources:
        if ctx.is_self_distill:
            raise ActuatorRefusal(
                (
                    f"--goal {ctx.raw_goal} trains on a dataset of prompts with hints or "
                    f"references, not a standalone RL environment ({ctx.managed_env}). Pass a "
                    "dataset with --goal self-distill, or use --goal auto for RL "
                    "environments. Nothing was written."
                )
            )
        ctx.rows = Validated(path=Path(ctx.managed_env), sha256="", shape="tasks", rows=[])
        ctx.tasks = True
        ctx.images = False
        ctx.kind = "sdpo" if goal == "sdpo" else "grpo"
        ctx.trl_rows = (
            "managed RL environments run through TRL's environment loop rather than mlx-lm"
        )
    elif goal == "circuit_breaker" and not ctx.sources:
        ctx.rows = Validated(
            path=Path("safety-calibration"), sha256="", shape="prompt-completion", rows=[]
        )
        ctx.kind = "circuit_breaker"
        ctx.trl_rows = (
            "circuit-breaker training runs on Actuator's PyTorch representation-rerouting trainer"
        )
    else:
        if len({src.shape for src in ctx.sources}) > 1:
            held = "; ".join(
                f"{s} holds {_PLAIN_SHAPE[src.shape]}" for s, src in zip(ctx.raw_data, ctx.sources)
            )
            raise ActuatorRefusal(
                (
                    f"Your datasets hold different kinds of rows ({held}), and one run trains "
                    "one method on one kind. Mix datasets of one kind. Nothing was written."
                )
            )
        sys_p = ctx.chosen("transform.system_prompt")
        if sys_p:
            ctx.sources = [with_system_prompt(src, sys_p) for src in ctx.sources]
        exclude_specs = [
            str(s).strip()
            for s in (getattr(ctx.args, "exclude_datasets_of", None) or ())
            if str(s).strip()
        ]
        if exclude_specs:
            from actuator.data.quality import exclude_datasets_of

            filtered = []
            removed_total = 0
            for src in ctx.sources:
                kept, report = exclude_datasets_of(src.rows, exclude_specs)
                removed_total += int(report.get("excluded_rows", 0))
                if not kept:
                    raise ActuatorRefusal(
                        (
                            f"--exclude-datasets-of removed all {len(src.rows)} row(s) from "
                            f"{src.path}; nothing remains to train on. Nothing was written."
                        )
                    )
                filtered.append(replace(src, rows=kept))
            ctx.sources = filtered
            if ctx.notices is not None:
                msg = (
                    f"--exclude-datasets-of removed {removed_total} contaminated row(s) "
                    f"matching {', '.join(exclude_specs)}"
                )
                ctx.notices.append((msg, msg))
        ctx.rows = ctx.sources[0]
        ctx.tasks = ctx.rows.shape == "tasks"
        if ctx.tasks and len(ctx.sources) > 1:
            raise ActuatorRefusal(
                (
                    f"A container task set trains alone, and you named {ctx.shown}: name it "
                    "and no other data. Nothing was written."
                )
            )
        ctx.images = any(src.images for src in ctx.sources)
        ctx.unused = tuple(dict.fromkeys(c for src in ctx.sources for c in src.unused_columns))
        ctx.kind = (
            "self_distill"
            if ctx.is_self_distill
            else (
                ("sdpo" if goal == "sdpo" else "grpo")
                if ctx.managed_env is not None
                else (goal or _AUTO.get(ctx.rows.shape, "sft"))
            )
        )
        if ctx.kind == "self_distill":
            from actuator.adapters.trl.self_distill import ANSWER_COLUMNS, HINT_COLUMNS

            ctx.unused = tuple(c for c in ctx.unused if c not in (*HINT_COLUMNS, *ANSWER_COLUMNS))
        ctx.trl_rows = (
            (
                "embedding and reranker fine-tuning runs on PyTorch/SentenceTransformers "
                "rather than mlx-lm"
            )
            if ctx.kind in ("embed", "rerank")
            else "frozen-backbone specialist workflows run on PyTorch rather than mlx-lm"
            if ctx.kind in ("decision", "router", "cartridge", "reward_head")
            else "interactive RL environments run on TRL rather than mlx-lm"
            if (ctx.tasks or ctx.managed_env is not None)
            else "multimodal image rows train through TRL's vision path rather than mlx-lm"
            if ctx.images
            else None
        )
        ctx.on_policy = ctx.kind == "distill" and bool(
            ctx.chosen("training.distill_on_policy", False)
        )
        if ctx.on_policy and ctx.rows.shape == "messages":
            ctx.sources = [prompted(src) for src in ctx.sources]
            ctx.rows = ctx.sources[0]
    ctx.system_prompt = ctx.chosen("transform.system_prompt")
    if ctx.kind == "circuit_breaker" and ctx.eval_mode == "fast":
        ctx.safety_audit = True


def _validate_method_and_rewards(ctx: _CompileState) -> None:
    unread = ", ".join(ctx.unused)
    mapping = (
        (
            f" It does not train on {unread}: if one holds the answers, name the columns to "
            "read with --columns, for example --columns "
            "YOUR_PROMPT_COLUMN=prompt,YOUR_ANSWER_COLUMN=completion."
        )
        if unread
        else ""
    )
    ctx.teacher_weight = getattr(ctx.args, "teacher_weight", None)
    ctx.teacher_model_kind_arg = getattr(ctx.args, "teacher_model_kind", None)
    ctx.rubric_mode = getattr(ctx.args, "rubric_mode", None)
    ctx.reward_normalization = getattr(ctx.args, "reward_normalization", None)
    ctx.allow_high_lr = bool(getattr(ctx.args, "allow_high_lr", False))
    harness_fls = [
        f
        for f, on in (
            (f"--harness {ctx.eff_harness}", ctx.eff_harness is not None),
            ("--guard", ctx.eff_guard),
            ("--efficiency-shaping", ctx.eff_efficiency_shaping),
        )
        if on
    ]
    chose = "" if ctx.args.goal in ("auto", "sft") else f", not --goal {ctx.args.goal}"
    _refuse_if(
        (
            (
                ctx.on_policy and ctx.rows.shape not in _ON_POLICY_SHAPES,
                (
                    f"Your data ({ctx.shown}) holds {_PLAIN_SHAPE[ctx.rows.shape]}, and "
                    "distillation on the student's own answers (--distill-on-policy) "
                    f"requires prompt rows.{mapping} Nothing was written."
                ),
            ),
            (
                ctx.kind == "self_distill"
                and ctx.rows.shape not in ("prompt-only", "messages", "prompt-completion"),
                (
                    f"Your data ({ctx.shown}) holds {_PLAIN_SHAPE[ctx.rows.shape]}, which "
                    f"--goal {ctx.raw_goal} cannot train on. Provide prompt, conversation, or "
                    f"prompt-completion rows with a hint or reference column.{mapping} "
                    "Nothing was written."
                ),
            ),
            (
                ctx.kind != "self_distill"
                and ctx.managed_env is None
                and ctx.kind != "circuit_breaker"
                and ctx.kind not in ctx.rows.methods
                and not (ctx.on_policy and ctx.rows.shape in _ON_POLICY_SHAPES),
                (
                    f"Your data ({ctx.shown}) holds {_PLAIN_SHAPE[ctx.rows.shape]}, which "
                    f"--goal {ctx.effective_goal} cannot train on.{mapping} Let Actuator pick "
                    "the method (--goal auto), or provide matching data. Nothing was written."
                ),
            ),
            (
                bool(ctx.embed_flags_given) and ctx.kind not in ("embed", "rerank"),
                (
                    f"{', '.join(ctx.embed_flags_given)} apply only to --goal embed or --goal "
                    f"rerank, not {ctx.kind!r}. Pass --goal embed / --goal rerank or leave "
                    "out those flags. Nothing was written."
                ),
            ),
            (
                ctx.embed_cfg["matryoshka_dims"] not in (None, "") and ctx.kind == "rerank",
                (
                    "--matryoshka-dims applies only to bi-encoder embeddings (--goal embed), "
                    "not cross-encoder rerankers (--goal rerank). Nothing was written."
                ),
            ),
            (
                bool(ctx.args.teacher)
                and ctx.kind not in ("distill", "mopd", "grpo")
                and not (ctx.kind == "embed" and ctx.embed_cfg["embed_loss"] == "gist"),
                (
                    "--teacher is used with distillation (--goal distill or --goal mopd) or "
                    "with GRPO on prompts alone (--goal auto with --teacher-weight), and "
                    f"this data trains {ctx.kind}. Leave out --teacher, or pass --goal "
                    "distill. Nothing was written."
                ),
            ),
            (
                bool(ctx.args.teacher) and ctx.kind == "grpo" and ctx.teacher_weight is None,
                (
                    f"--teacher on prompts alone: your data ({ctx.shown}) trains GRPO, and "
                    "--teacher alone is for learning from the teacher's answers (--goal "
                    "distill). For GRPO guided by the teacher, also pass --teacher-weight "
                    "(for example 0.1); otherwise leave out --teacher. Nothing was written."
                ),
            ),
            (
                ctx.teacher_model_kind_arg is not None and ctx.kind not in ("self_distill", "sdpo"),
                (
                    f"--teacher-model-kind {ctx.teacher_model_kind_arg} is only used with "
                    f"--goal self-distill or --goal sdpo (not {ctx.kind}). Leave out "
                    "--teacher-model-kind or pass --goal self-distill / --goal sdpo. Nothing "
                    "was written."
                ),
            ),
            (
                ctx.teacher_weight is not None and ctx.kind != "grpo",
                (
                    f"--teacher-weight {ctx.teacher_weight} weighs GRPO's teacher guidance "
                    f"(--teacher on prompts with a reward), and this run trains {ctx.kind}. "
                    "Leave out --teacher-weight. Nothing was written."
                ),
            ),
            (
                ctx.kind == "grpo"
                and ctx.teacher_weight is not None
                and float(ctx.teacher_weight) > 0
                and not ctx.args.teacher,
                (
                    f"--teacher-weight {ctx.teacher_weight} on GRPO requires --teacher "
                    "<model> for advantage-level teacher guidance. Pass --teacher <model> or "
                    "leave out --teacher-weight. Nothing was written."
                ),
            ),
            (
                ctx.rubric_mode is not None and ctx.kind != "grpo",
                (
                    f"--rubric-mode {ctx.rubric_mode} is only used with GRPO runs (not "
                    f"{ctx.kind}). Leave out --rubric-mode. Nothing was written."
                ),
            ),
            (
                ctx.reward_normalization is not None and ctx.kind != "grpo",
                (
                    f"--reward-normalization {ctx.reward_normalization} is only used with "
                    f"GRPO runs (not {ctx.kind}). Leave out --reward-normalization. Nothing "
                    "was written."
                ),
            ),
            (
                ctx.images and ctx.kind != "sft",
                (
                    f"Your data ({ctx.shown}) holds {_PLAIN_SHAPE[ctx.rows.shape]} with "
                    f"images, which trains with SFT only{chose}. Nothing was written."
                ),
            ),
            (
                ctx.images and not ctx.args.model,
                (
                    f"Your rows ({ctx.shown}) have images: name a vision-language model with "
                    "--model. Nothing was written."
                ),
            ),
            (
                bool(harness_fls) and ctx.kind != "grpo",
                (
                    f"{', '.join(harness_fls)} only apply to GRPO / interactive environment "
                    f"runs, and this run compiles to {ctx.kind!r}. Pass a harbor:/env:/vf: "
                    "environment or prompt-only data with --reward. Nothing was written."
                ),
            ),
            (
                ctx.tasks and ctx.managed_env is None and bool(ctx.args.reward),
                (
                    f"Your data ({ctx.shown}) is a container task set whose own tests score "
                    "episodes; omit --reward. Nothing was written."
                ),
            ),
        )
    )
    ctx.reward = ctx.args.reward
    ctx.picked = None
    scored = (ctx.kind == "grpo" and not ctx.tasks and ctx.managed_env is None) or (
        ctx.on_policy and ctx.rows.shape == "prompt-only"
    )
    if scored and not ctx.reward and (ctx.kind == "grpo" or ctx.eval_spec == DEFAULT_EVAL):
        from actuator.probes.reward import default_for

        found = tuple(dict.fromkeys(key for src in ctx.sources for r in src.rows for key in r))
        ctx.picked = default_for(found)
        if ctx.picked is None and ctx.kind == "grpo":
            raise ActuatorRefusal(
                (
                    f"Your data ({ctx.shown}) holds prompts without answers. Name a reward "
                    f"scorer ({_REWARD_FORMS}), or generate answers first (`actuator data "
                    f"generate`).{mapping} Nothing was written."
                ),
                code="reward_needed",
                facts={"data": list(ctx.raw_data), "columns": list(found)},
                remedies=({"choose": "reward"}, {"command": "actuator data generate"}),
            )
        ctx.reward = ctx.picked[0] if ctx.picked is not None else None
    rewards = [e.split("=", 1)[0].strip() for e in (ctx.reward or "").split(",")]
    _refuse_if(
        (
            (
                bool(ctx.args.reward) and not scored and ctx.managed_env is None,
                (
                    f"A reward (--reward {ctx.args.reward}) is only used for GRPO or "
                    "prompt-only on-policy distillation; your data holds "
                    f"{_PLAIN_SHAPE[ctx.rows.shape]}. Leave out --reward. Nothing was written."
                ),
            ),
            (
                ctx.eval_spec in rewards,
                (
                    f"The training reward (--reward {ctx.reward}) cannot also be the "
                    f"evaluation gate (--eval {ctx.eval_spec}). Choose another evaluation "
                    "check. Nothing was written."
                ),
            ),
        )
    )
    checked = [e for e in rewards if e.startswith("env:")] + (
        [ctx.managed_env] if ctx.managed_env and ctx.managed_env.startswith("env:") else []
    )
    if checked and ctx.sources:
        from actuator.probes.reward import reward_problem

        for entry in dict.fromkeys(checked):
            for spec, src in zip(ctx.raw_data, ctx.sources, strict=True):
                problem = reward_problem(entry, src.rows)
                if problem is not None:
                    raise ActuatorRefusal(f"In {spec}: {problem}. Nothing was written.")


def _validate_training_options_and_plan_split(ctx: _CompileState) -> None:
    ctx.full, ctx.chosen_optim = (
        bool(getattr(ctx.args, "full_finetuning", False)),
        ctx.chosen("training.optim"),
    )
    ctx.custom_opt = get_custom_optimizer(
        ctx.chosen_optim if isinstance(ctx.chosen_optim, str) else None
    )
    ctx.actgra_full = bool(ctx.custom_opt is not None and ctx.custom_opt.requires_full_weights)
    _refuse_if(
        (
            (
                ctx.custom_opt is not None and ctx.kind not in ctx.custom_opt.supported_kinds,
                (
                    f"--optim {ctx.custom_opt.name if ctx.custom_opt else ''} supports "
                    f"{', '.join(ctx.custom_opt.supported_kinds) if ctx.custom_opt else ''}, "
                    f"not {ctx.kind!r}. Leave out --optim "
                    f"{ctx.custom_opt.name if ctx.custom_opt else ''} or choose a supported "
                    "goal. Nothing was written."
                ),
            ),
            (
                ctx.full and ctx.kind == "circuit_breaker",
                (
                    "--full-finetuning cannot combine with --goal circuit-breaker: Circuit "
                    "Breaker trains a LoRA adapter in 1x VRAM using disable_adapter() as its "
                    "reference. Leave out --full-finetuning. Nothing was written."
                ),
            ),
        )
    )
    if ctx.kind in ("embed", "rerank"):
        ctx.use_lora = (not ctx.full) and (
            any(k.startswith("lora.") or k == "lora_args" for k in ctx.typed)
            or bool(ctx.chosen("quantization"))
        )
        ctx.export_mode = ctx.explicit_export_mode or ("adapter" if ctx.use_lora else "merged")
    elif ctx.kind in ("decision", "router"):
        ctx.use_lora = False
        ctx.export_mode = ctx.explicit_export_mode or "merged"
    else:
        ctx.use_lora = (not ctx.full) and (not ctx.actgra_full)
        ctx.export_mode = ctx.explicit_export_mode or ("merged" if ctx.actgra_full else "adapter")
    if ctx.full or ctx.actgra_full:
        ff = "--full-finetuning" if ctx.full else f"--optim {ctx.custom_opt.name}"
        lora_t = sorted(
            named.flag(k) for k in ctx.typed if k.startswith("lora.") or k == "lora_args"
        )
        q = ctx.chosen("quantization")
        eng_t = ctx.typed.get("training.engine")
        q_src = (
            ""
            if q is None
            else (
                f"{named.flag('quantization')} {q}"
                if "quantization" in ctx.typed
                else f"the named recipe {ctx.composed['quantization'][1]}'s quantization: {q}"
            )
        )
        _refuse_if(
            (
                (
                    q is not None,
                    (
                        f"{ff} trains every weight of the model, and {q_src} holds the base "
                        "in 4 bits, where only a LoRA adapter trains. Leave out one of them. "
                        "Nothing was written."
                    ),
                ),
                (
                    bool(lora_t),
                    (
                        f"{ff} trains every weight of the model, with no LoRA adapter, and "
                        f"you typed {', '.join(lora_t)}, which set one up. Leave out one of "
                        "them. Nothing was written."
                    ),
                ),
                (
                    eng_t in _FULL_LORA_ENGINES,
                    (
                        f"{ff} trains every weight of the model, and the {eng_t} engine "
                        f"(--engine {eng_t}) trains a LoRA adapter only. Leave out --engine "
                        f"{eng_t}, or {ff}. Nothing was written."
                    ),
                ),
            )
        )
    lengths = [k for k in named.LENGTHS if k in ctx.typed]
    if len(lengths) > 1:
        raise ActuatorRefusal(
            "--steps and --epochs both say how long to train: give one. Nothing was written."
        )
    if lengths:
        for k in named.LENGTHS:
            ctx.composed.pop(k, None)
    if ctx.kind in _TRL_PASSES and ctx.composed.get(named.EPOCHS, (None, None))[1] == named.DEFAULT:
        ctx.composed[named.EPOCHS] = (_TRL_PASSES[ctx.kind], named.DEFAULT)
    elif (
        ctx.kind in _PREFERENCE_KINDS
        and ctx.composed.get(named.EPOCHS, (None, None))[1] == "best"
        and named.EPOCHS not in ctx.typed
    ):
        ctx.composed[named.EPOCHS] = (_PREFERENCE_BEST_PASSES, "best")
    by_epochs = named.EPOCHS in ctx.typed or named.EPOCHS in ctx.composed
    packed = ctx.typed.get("training.packing") or ctx.composed.get("training.packing", (False,))[0]
    ctx.typed_dev = getattr(ctx.args, "dev", None)
    ctx.typed_unseen = getattr(ctx.args, "unseen", None)
    bad_split = not (
        (ctx.typed_dev is None or 0 <= ctx.typed_dev < 1)
        and (ctx.typed_unseen is None or 0 < ctx.typed_unseen < 1)
        and (ctx.typed_dev or 0) + (ctx.typed_unseen or 0) < 1
    )
    early_stop = bool(getattr(ctx.args, "early_stop", False))
    wants_sb = early_stop or bool(ctx.chosen("training.select_best", False))
    ctx.total_rows = sum(len(src.rows) for src in ctx.sources)
    what_sb = (
        "Stopping early (--early-stop)"
        if early_stop
        else "Keeping the best checkpoint (training.select_best)"
    )
    unjudged = (
        (ctx.on_policy or ctx.kind in ("self_distill", "sdpo", "mopd"))
        and ctx.rows.shape == "prompt-only"
        and not ctx.reward
        and ctx.eval_mode != "none"
    )
    _refuse_if(
        (
            (
                ctx.kind == "sft" and by_epochs and bool(packed),
                (
                    "--packing joins several examples into one sequence, so how many steps "
                    "one pass over your data takes depends on their token lengths, which "
                    "only the model's tokenizer counts, and a run's length is fixed before "
                    "it starts. Give the length in steps (--steps N) with --packing. Nothing "
                    "was written."
                ),
            ),
            (
                ctx.typed.get("training.qat_warmup_steps", 0) > 0
                and ctx.chosen("training.qat_scheme") is None,
                (
                    "--qat-warmup-steps requires --qat-scheme. Pass --qat-scheme <scheme> or "
                    "set --qat-warmup-steps 0. Nothing was written."
                ),
            ),
            (
                ctx.chosen("training.fp8_training") is not None
                and ctx.chosen("training.qat_scheme") is not None,
                (
                    "--fp8-training cannot combine with --qat-scheme: FP8 training is a "
                    "compute speed mode, not QAT. Leave out one of them. Nothing was written."
                ),
            ),
            (
                ctx.chosen("training.fp8_training") is not None
                and ctx.chosen("quantization") is not None,
                (
                    "--fp8-training requires 16-bit base weights and cannot combine with "
                    "4-bit quantization (--quant / --low-memory). Leave out one of them. "
                    "Nothing was written."
                ),
            ),
            (
                bad_split,
                (
                    f"--dev {ctx.typed_dev} --unseen {ctx.typed_unseen}: give each as a share "
                    "of your examples, --unseen above 0 and --dev 0 or more, together below "
                    "1 (for example --unseen 0.2). Nothing was written."
                ),
            ),
            (
                bool(ctx.sources) and wants_sb and ctx.eval_mode == "none",
                (
                    f"{what_sb} watches the loss on a development split held back from your "
                    "examples, and a run that skips the verdict (--no-eval) holds none back: "
                    "turn one of them off. Nothing was written."
                ),
            ),
            (
                bool(ctx.sources) and wants_sb and ctx.total_rows < 10,
                (
                    f"{what_sb} watches the loss on a development split held back from your "
                    f"examples, and {ctx.total_rows} examples are too few to hold any back: "
                    "give at least 10, or turn it off. Nothing was written."
                ),
            ),
            (
                unjudged and ctx.typed_unseen is not None,
                (
                    f"--unseen {ctx.typed_unseen} holds examples back to judge the trained "
                    f"model, and your data ({ctx.shown}) holds prompts without answers, with "
                    "no reward named to score the model's answers (--reward). Name a reward, "
                    "give examples with answers, or leave out --unseen. Nothing was written."
                ),
            ),
        )
    )
    ctx.teacher = (
        None
        if (ctx.kind == "distill" and ctx.self_teacher)
        else (
            _model("teacher", str(ctx.raw_teacher), ctx.head, ctx.unpinned)
            if ctx.raw_teacher and ctx.kind in ("distill", "grpo", "embed")
            else None
        )
    )
    ctx.distinct = [distinct_examples(src.rows, src.shape) for src in ctx.sources]
    ctx.total_distinct = sum(ctx.distinct)
    split_rec = (
        recommend_split(ctx.total_distinct)
        if (
            ctx.sources
            and not ctx.tasks
            and ctx.eval_mode in ("fast", "strict")
            and ctx.typed_unseen is None
            and not wants_sb
        )
        else None
    )
    ctx.skip_split = (
        ctx.eval_mode == "none"
        or ctx.kind in ("decision", "router")
        or ((ctx.managed_env is not None or ctx.kind == "circuit_breaker") and not ctx.sources)
        or (split_rec is not None and not split_rec.should_split)
        or unjudged
    )
    ctx.split_advisory = (
        None
        if ctx.kind in ("decision", "router")
        else (
            split_rec.advisory if (split_rec is not None and not split_rec.should_split) else None
        )
    )
    copies = f" ({ctx.total_distinct} distinct)" if ctx.total_distinct < ctx.total_rows else ""
    ctx.plain_advisory = (
        None
        if ctx.split_advisory is None
        else (
            f"These {ctx.total_rows} examples{copies} are too few to hold some back for a "
            "verdict, so this run trains on all of them and cannot say whether the model "
            "improved. Add examples to get a verdict."
        )
    )
    if unjudged:
        ctx.split_advisory = ctx.plain_advisory = (
            "Your examples are prompts without answers, and no reward is named to score "
            "the model's answers, so this run trains on all of them and cannot say "
            "whether the model improved. Give examples with answers, or name a reward, "
            "to get a verdict."
        )

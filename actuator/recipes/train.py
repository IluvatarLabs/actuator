"""``actuator train``: a model, data and a goal in; an ordinary recipe out.

The flags compile into the existing recipe grammar. Every value the user did not
type is written with the reason it was chosen as a comment, and the CLI runs the
written file through the same ``run_recipe`` path as ``actuator run``, so a
``train`` run and an ``actuator run`` of its recipe are one run. The rows go
through the data step first (:mod:`actuator.data`): a Hub dataset is read at its
pinned revision; the columns are read through ``--columns`` (exactly the columns it names)
when it is given; every row is mapped to one TRL format, which decides the method under
``--goal auto`` (prompts alone train GRPO, scored by ``--reward`` or by the reward the columns
name, ``probes.reward.default_for``); ``--system-prompt`` written into the rows; split into
train, unseen and (for ``training.select_best``, or ``--dev``) development rows by a recorded
seed, each dataset on its own when several are given and then mixed (``--mix-weights``),
written before the recipe is checked, so the check reads the split the run trains on;
checked against the gate's prompts; the run trains on the training split. With no
``--model``, the model is the one :mod:`actuator.recipes.hardware` picks for this
machine from ``actuator/ui/models.json``. A per-device batch ``train`` chose is fitted to this
machine's GPUs by the memory estimate, with the accumulation raised to keep the rows per step,
and where no batch fits in 16 bits ``--low-memory``'s levers are written (:func:`_fit_memory`);
a value the user typed is written as typed. Base tier (stdlib, pyyaml, the
schema): the machine is asked through :mod:`actuator.recipes.hardware` and injected callables,
never by importing torch here.
"""

from __future__ import annotations

import math
import os
import re
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from actuator.data.cli import SPLIT_DEFAULTS
from actuator.data.rows import (
    GOAL_KINDS,
    Validated,
    distinct_examples,
    hub_parts,
    hub_validated,
    mix,
    parse_columns,
    prompted,
    split,
    validate,
    with_system_prompt,
    write_split,
)
from actuator.errors import ActuatorRefusal, install_command
from actuator.eval.heldout import MIN_HELDOUT_ROWS, held_back, recommend_split
from actuator.eval.spec import (
    EPISTEMIC,
    HELDOUT,
    SAFETY,
    eval_unscored,
    format_canary_suites,
    is_pack,
    judge_target,
    normalize_canary_suites,
)
from actuator.recipes import hardware, named
from actuator.recipes.optimizers import (
    get_custom_optimizer,
    is_actgra_optimizer,
    is_custom_optimizer,
)
from actuator.recipes.pipeline import local_dataset_path, looks_like_local_dataset_path
from actuator.recipes.schema import (
    ASYNC_IMPORTANCE_SAMPLING_MODE,
    DENSE_UNSCALED_MODEL_TYPES,
    ENGINE_KINDS,
    FAST_PATH_PARTS,
    HARBOR,
    MLX_HARD_UNSUPPORTED,
    TOGGLE_KINDS,
    TrainingSettings,
    async_loss_problem,
    hub_source,
    is_gguf_source,
    offload_layers_active,
    parse_recipe,
    rollout_kv_cache_mode,
    steps_for_epochs,
    training_defaults,
    vllm_weight_sharing_active,
)

__all__ = [
    "DEFAULT_EVAL",
    "EXAMPLE",
    "FULL_FINETUNING_WHY",
    "GOAL_LABELS",
    "GOAL_WORDS",
    "GOALS",
    "RECIPE_FILENAME",
    "compile_train",
    "render_recipe",
    "settings",
]

_SELF_DISTILL_ALIASES = frozenset({"self-distill", "self_distill", "sdft", "opsd"})
_GOAL_MAP = {
    **GOAL_KINDS,
    "sdpo": "sdpo",
    "mopd": "mopd",
    "simpo": "simpo",
    "circuit-breaker": "circuit_breaker",
    "es": "es",
    "embed": "embed",
    "rerank": "rerank",
    "decision": "decision",
    "classifier": "decision",
    "router": "router",
}
GOALS = tuple(
    dict.fromkeys(
        (
            "auto",
            *GOAL_KINDS,
            "sdpo",
            "mopd",
            "simpo",
            "circuit-breaker",
            "es",
            "embed",
            "rerank",
            "decision",
            "classifier",
            "router",
            "self-distill",
            "sdft",
            "opsd",
        )
    )
)  # --goal: auto, data step goals, self-distillation, sdpo, mopd, simpo, es, embed, rerank, decision, classifier, router, circuit-breaker
_CIRCUIT_BREAKER_STEPS = 80
_CIRCUIT_BREAKER_STEPS_WHY = "80 optimizer steps for LoRA Circuit Breaker representation rerouting"
_ES_STEPS = 100
_ES_STEPS_WHY = "100 ES generations (default Evolution Strategies budget; pass --steps N to override)"
_AUTO = {
    "preference": "dpo",
    "unpaired-preference": "kto",
    "prompt-only": "grpo",
    "tasks": "grpo",
    "retrieval-pairs": "embed",
    "scored-pairs": "rerank",
    "decision": "decision",
    "router-traces": "router",
}
"""--goal auto: the data step's shape -> the method; every other shape trains SFT."""
_RULE = (
    "a reward -> RL (GRPO), preference pairs -> DPO, unpaired labels -> "
    "KTO, otherwise SFT; when in doubt, SFT"
)
DEFAULT_EVAL = HELDOUT
"""The gate ``train`` writes when ``--eval`` is not given: the user's own unseen rows; a pack
and ``lm-eval:<task>`` stay available by name."""
RECIPE_FILENAME = "recipe.yaml"
EXAMPLE = "example:"
"""``--data example:<name>``: a dataset shipped in the wheel (``actuator/examples``)."""

# Written into every recipe: key -> (value, why it was chosen).
_ALWAYS: dict[str, tuple[Any, str]] = {
    "run.seed": (0, "default random seed"),
    "transform.backend": ("trl", "local trainer backend"),
    "control": (
        {"safety": {"interlock": True}},
        "guards against non-finite gradients with zero overhead",
    ),
    "compute": ("local", "run on this machine"),
}
_DISTILL_TEMPERATURE = 2.0
_DISTILL_WEIGHT = 0.25
_ON_POLICY_TEMPERATURE = 1.0
_ON_POLICY_SHAPES = ("prompt-only", "prompt-completion")
_ACTUATOR_WHY = (
    "Actuator fast-path engine on CUDA (" + ", ".join(FAST_PATH_PARTS) + "); "
    "override with --engine trl or --engine unsloth"
)
_PADDING_FREE_WHY = (
    "joins micro-batch examples without padding tokens while keeping training.max_length"
)
_SFT_LIGER_WHY = "enables Liger rotary/norm kernels on CUDA where supported"
_VISION_REFUSED = {
    "training.packing": "packing",
    "training.padding_free": "padding-free batching",
    "training.assistant_only_loss": "assistant-only loss",
}
_VISION_WHY = "TRL's vision path does not support {} on multimodal rows"
_GRPO_VLLM_WHY = "sized with vLLM generation beside training for faster GRPO rollouts"
_ASYNC_WHY = "async vLLM server on GPU 2 overlaps rollout generation with training on GPU 1"
_CHUNKED_LOGPS_WHY = {
    "dpo": "chunked DPO log-probabilities avoid materializing full-vocabulary logits",
    "grpo": "chunked GRPO log-probabilities avoid materializing full-vocabulary logits",
}
_TRL_PASSES = {"grpo": 3}
_PREFERENCE_KINDS = frozenset({"dpo", "orpo", "simpo", "kto"})
_PREFERENCE_BEST_PASSES = 2
_TRL_PASSES_WHY = "3 passes for {kind} (standard GRPO budget)"
_TASK_SET_STEPS = 50
_TASK_SET_STEPS_WHY = "50 optimizer steps for interactive RL environment episodes"
_HARNESS_CONTEXT_LARGE = 16384
_HARNESS_CONTEXT_SMALL = 8192
_HARNESS_LARGE_CARD_GIB = 20.0
_COOPT_MODES = ("off", "alternating")
_HARNESS_OPT_ENGINES = ("gepa", "skillopt")
_TASK_SET_PLAY: dict[str, tuple[Any, str]] = {
    "training.max_length": (2048, "room for multi-turn tool calls and answers"),
    "training.enable_thinking": (False, "direct tool-calling turns without hidden reasoning"),
    "trainer_args.max_tool_calling_iterations": (25, "bounded agent tool iterations per episode"),
}
_TASK_SET_PLAY_WHY = "environment rollout default ({source})"
_MLX_WHY = "native Apple Silicon MLX training and evaluation"
FULL_FINETUNING_WHY = (
    "--full-finetuning trains all model weights with no LoRA adapter or 4-bit base"
)
_FULL_LORA_ENGINES = ("unsloth", "mlx")
_OFF_MLX = "trains with TRL instead of MLX because "
_OFF_MLX_PLAIN = (
    "This run trains with the general engine instead of the Mac engine, which cannot train it as "
    "it is set up."
)
Note = tuple[str, str]
"""A note for the short account: the command line's sentence, then the app's, which names no
flag, command or library (``compile_train``'s ``notices``)."""
_MANAGED_ENV_PREFIXES = ("env:", "vf:", "openenv:")
"""The start of the short account's note where ``train`` writes TRL on an Apple Silicon Mac in
place of the mlx engine (``compile_train``'s ``notices``); the reason and what to do follow."""
# The refusals a non-technical user can reach through `actuator train`, in plain words.
_PLAIN_SHAPE = {
    "text": "plain text",
    "messages": "conversations",
    "prompt-completion": "prompts with answers",
    "preference": "preference pairs (a prompt with a better and a worse answer)",
    "unpaired-preference": "answers labelled good or bad",
    "prompt-only": "prompts without answers",
    "tasks": "tasks played in containers (a container task set)",
    "retrieval-pairs": "search queries with matching passages",
    "scored-pairs": "query-document pairs with relevance scores",
    "decision": "structured decision examples (state + expected_output)",
    "router-traces": "multi-model routing traces or score matrices",
}
_PLAIN_GOAL = {
    "sft": "learning from examples",
    "preference": "learning from preference pairs",
    "simpo": "learning from preference pairs without a reference model",
    "distill": "learning from a teacher model",
    "self-distill": "learning from hints in your examples",
    "sdpo": "on-policy self-distillation with feedback or rewards",
    "mopd": "async multi-server on-policy distillation (2+ CUDA GPUs)",
    "reward": "learning to score answers (a reward model)",
    "es": "Evolution Strategies (ES)",
    "embed": "learning text embeddings (search & retrieval)",
    "rerank": "learning to rerank search results",
    "decision": "calibrated decision / classification heads on a frozen model",
    "classifier": "calibrated decision / classification heads on a frozen model",
    "router": "cost-quality model router on a frozen model",
    "circuit-breaker": "hardening safety guardrails (circuit breaker)",
}
GOAL_WORDS = {"auto": "chosen from your examples", **_PLAIN_GOAL}
"""Each ``--goal`` in plain words, as the app lists them (``GET /v0/train/options``)."""
GOAL_LABELS = dict(GOAL_WORDS)
_REWARD_FORMS = (
    "a probe pack that scores them (--reward PACK), one of TRL's reward functions (--reward "
    "trl:accuracy_reward), or your own function (--reward file.py:function)"
)


def compile_train(
    args: Any,
    *,
    mps_available: Callable[[], bool | None],
    cuda_levers_unavailable: Callable[..., str | None],
    vllm_unavailable: Callable[[], str | None],
    notices: list[Note] | None = None,
    split_counts: dict[str, int] | None = None,
    harness: str | None = None,
    coopt: str | None = None,
    harness_opt: str | None = None,
    guard: bool | None = None,
    efficiency_shaping: bool | None = None,
    reflection_model: str | None = None,
    reflection_api_base: str | None = None,
) -> tuple[dict[str, Any], list[str], Path]:
    """``(recipe document, one comment per default, the training split as written)``.

    Every refusal of the flags and the rows comes first; then the data step's split is
    written (train, unseen and, beside ``training.select_best``, development rows, with
    ``split.json``) into ``OUT/data``, where the document's ``transform.dataset`` names it, on
    ``--dry-run`` too, so the recipe a dry run prints runs as printed; nothing else is written
    here. The returned ``train.jsonl`` is that split's, the document's own dataset, which the
    caller checks the recipe with. The training rows are then checked against the gate's prompts
    (an overlap is refused, naming the rows). A refusal after the split is written leaves
    ``OUT/data``; the caller removes the run directory it created. For a container task set
    (the data step's shape ``tasks``) ``transform.environment`` is the task set as the split's
    record names it, resolved by the data step.

    The machine is :func:`actuator.recipes.hardware.detect`'s answer, and the rest is asked
    through the callables, never by importing torch here: ``mps_available()`` whether torch
    can use this Mac's GPU (``None``: torch is not installed, so it cannot be asked);
    ``cuda_levers_unavailable(liger=..., bitsandbytes=..., padding_free=..., model=...,
    engine=...)`` why Liger (for this model, its config read with a typed ``model_args``'
    ``trust_remote_code``), the 4-bit base and the 8-bit optimizer, or padding-free batching on
    the engine the document names (for this model, read the same way) fails here, or ``None``;
    ``vllm_unavailable()`` why this
    machine cannot run vLLM, or ``None``. ``train`` never chooses the unsloth engine: a typed
    ``--engine unsloth`` is written as typed and checked with every other lever by the
    appliance's ``refuse_unavailable``, its vLLM asked of the environment Unsloth trains in
    (``adapters/trl/unsloth.vllm_problem``). Where ``train`` chooses the
    mlx engine, the engine is then asked about the document itself (``mlx_unavailable(recipe)``)
    and, where it would refuse it, ``training.engine: trl`` is written with its reason; a model
    with vision or audio parts is refused there instead (``adapters/mlx.parts_refusal``), with
    no engine written in the mlx engine's place. Every
    lever the document holds is checked again by the appliance's own ``refuse_unavailable``,
    which ``actuator train`` calls before it runs the recipe.

    ``args.gpus`` is left as the training processes the written recipe runs in, which the caller
    validates the recipe for and launches (``cli/_main._cmd_train``): ``--gpus``, but 1 where it
    writes ``training.vllm_mode: async`` under ``--gpus 2`` on GRPO (:func:`_fit_two_gpus`),
    which trains in one process beside vLLM's server on the second GPU (a typed
    ``--vllm-mode async`` takes ``--gpus 1``).

    ``notices``, when given, receives one plain sentence for each warning the short account
    says before training (``cli/_main._cmd_train``), where the recipe's comments give the full
    reason: the data, the model or the teacher not pinned to a revision; the base held in 4 bits,
    or the batch lowered, to fit the GPU; rows not cut to a length; on an Apple Silicon Mac, TRL
    written in place of the mlx engine because of keys the user typed, mlx-lm not installed, or
    the engine's refusal of the document (:func:`_engine`). The data step's own facts
    (columns not trained on, a revision it could not verify) are in ``split.json``, where the
    account reads them.

    ``split_counts``, when given, receives the rows in each part of the split this run trains
    on (``train``, ``unseen`` and, beside ``training.select_best``, ``dev``), on ``--dry-run``
    too, where the split is cut but not written; left empty where the run reads no rows of its
    own (a managed environment).
    """
    raw_method = getattr(args, "method", None)
    raw_goal = getattr(args, "goal", "auto") or "auto"
    effective_goal = raw_goal
    if raw_method:
        norm_method = str(raw_method).strip().lower()
        if raw_goal not in ("auto", norm_method):
            raise ActuatorRefusal(
                f"--goal {raw_goal} conflicts with --method {raw_method}: pass one of them. "
                f"Nothing was written."
            )
        effective_goal = norm_method
        raw_goal = effective_goal
    is_self_distill = effective_goal in _SELF_DISTILL_ALIASES
    raw_harness = harness if harness is not None else getattr(args, "harness", None)
    eff_harness = str(raw_harness).strip() if raw_harness is not None and str(raw_harness).strip() else None
    raw_coopt = coopt if coopt is not None else getattr(args, "coopt", None)
    eff_coopt = str(raw_coopt).strip().lower() if raw_coopt is not None and str(raw_coopt).strip() else "off"
    if eff_coopt not in _COOPT_MODES:
        raise ActuatorRefusal(
            f"--coopt {raw_coopt!r} is not supported; choose one of {', '.join(_COOPT_MODES)}. "
            f"Nothing was written."
        )
    raw_hopt = harness_opt if harness_opt is not None else getattr(args, "harness_opt", None)
    eff_harness_opt = (
        str(raw_hopt).strip().lower() if raw_hopt is not None and str(raw_hopt).strip() else None
    )
    if eff_harness_opt is not None and eff_harness_opt not in _HARNESS_OPT_ENGINES:
        raise ActuatorRefusal(
            f"--harness-opt {raw_hopt!r} is not supported; choose one of "
            f"{', '.join(_HARNESS_OPT_ENGINES)}. Nothing was written."
        )
    eff_guard = bool(guard if guard is not None else getattr(args, "guard", False))
    eff_efficiency_shaping = bool(
        efficiency_shaping
        if efficiency_shaping is not None
        else getattr(args, "efficiency_shaping", False)
    )
    raw_refl_model = (
        reflection_model
        if reflection_model is not None
        else getattr(args, "reflection_model", None)
    )
    eff_reflection_model = (
        str(raw_refl_model).strip()
        if raw_refl_model is not None and str(raw_refl_model).strip()
        else None
    )
    raw_refl_base = (
        reflection_api_base
        if reflection_api_base is not None
        else getattr(args, "reflection_api_base", None)
    )
    eff_reflection_api_base = (
        str(raw_refl_base).strip()
        if raw_refl_base is not None and str(raw_refl_base).strip()
        else None
    )
    wants_harness_pipeline = eff_coopt == "alternating" or eff_harness_opt is not None
    if wants_harness_pipeline and eff_harness is None:
        flag = "--coopt alternating" if eff_coopt == "alternating" else f"--harness-opt {eff_harness_opt}"
        raise ActuatorRefusal(
            f"{flag} requires naming the external agent harness with --harness NAME "
            f"(for example --harness pi). Nothing was written."
        )
    if eff_harness is not None:
        # Every harness route runs agent tasks in containers: refused before anything is read
        # where Actuator does not run them (the one platform rule).
        from actuator.harness.contracts import container_runs_refusal
        from actuator.recipes.stages import AGENT_TASKS_PLATFORM_CODE

        platform_reason = container_runs_refusal()
        if platform_reason is not None:
            raise ActuatorRefusal(
                f"{platform_reason} Nothing was written.", code=AGENT_TASKS_PLATFORM_CODE
            )
    head: list[str] = []
    typed = named.typed(args)  # the recipe keys the user typed: they replace what follows
    typed_distill_teacher = typed.get("training.distill_teacher")
    if args.teacher is not None and typed_distill_teacher is not None:
        if str(args.teacher).strip() != str(typed_distill_teacher).strip():
            raise ActuatorRefusal(
                f"--teacher {args.teacher!r} conflicts with --distill-teacher "
                f"{typed_distill_teacher!r}: pass one of them. Nothing was written."
            )
    raw_teacher = args.teacher if args.teacher is not None else typed_distill_teacher
    if is_self_distill and raw_teacher:
        raise ActuatorRefusal(
            f"--goal {raw_goal} with --teacher: self-distillation uses the model's own weights "
            f"in memory (--teacher-model-kind base|ema|live) rather than an external --teacher. "
            f"Leave out --teacher, or use --goal distill with --teacher. Nothing was written.",
            code="incompatible",
            facts={
                "rules": ["self_distill_external_teacher_conflict"],
                "plain": (
                    "Learning from hints uses the model as its own teacher, so it cannot also "
                    "take a separate teacher model. Remove the teacher model, or switch the goal "
                    "to learning from a teacher."
                ),
            },
            remedies=(
                {"set": {"teacher": None}, "label": "Remove the teacher model"},
                {"set": {"goal": "distill"}, "label": "Learn from a teacher model"},
            ),
        )
    if effective_goal == "distill" and not raw_teacher:
        raise ActuatorRefusal(
            "--goal distill without --teacher: --teacher / --distill-teacher is required by "
            "--goal distill. Distillation trains toward a frozen teacher (pass --distill-teacher "
            "self to distill from the frozen base model). Nothing was written."
        )
    if effective_goal == "mopd" and not raw_teacher:
        raise ActuatorRefusal(
            "--goal mopd without --teacher: pass --teacher <model> (or write a recipe with "
            "transform.teacher_models / transform.teacher_server_urls). Nothing was written."
        )
    if typed_distill_teacher is not None and effective_goal != "distill":
        raise ActuatorRefusal(
            f"--goal {effective_goal} with --distill-teacher: --distill-teacher is required by "
            f"--goal distill and used by nothing else. Distillation trains toward a frozen teacher "
            f"(pass --distill-teacher self to distill from the frozen base model). Nothing was written."
        )
    if args.teacher and effective_goal not in ("distill", "mopd", "embed", "auto"):
        raise ActuatorRefusal(
            f"--goal {effective_goal} with --teacher: --teacher is used with --goal distill or "
            f"--goal mopd (learn from a teacher), --goal embed (guide model for GISTEmbedLoss), "
            f"or on prompts alone (--goal auto, which trains GRPO) together with --teacher-weight. "
            f"Nothing was written."
        )
    raw_weight = getattr(args, "teacher_weight", None)
    if raw_weight is not None and not (
        isinstance(raw_weight, (int, float))
        and not isinstance(raw_weight, bool)
        and math.isfinite(float(raw_weight))
        and float(raw_weight) > 0
    ):
        raise ActuatorRefusal(
            f"--teacher-weight {raw_weight}: the teacher's weight must be a number above 0 (for "
            f"example 0.1). Nothing was written."
        )
    self_teacher = isinstance(raw_teacher, str) and raw_teacher.strip().lower() == "self"
    if typed.get("training.engine") == "unsloth":  # vLLM is asked of where Unsloth trains
        from actuator.adapters.trl.unsloth import vllm_problem

        vllm_here = vllm_unavailable

        def vllm_unavailable() -> str | None:
            return vllm_problem(vllm_here)
    gpus = int(getattr(args, "gpus", 1) or 1)
    machine = hardware.detect()
    apple = machine.kind == "mps"
    mps = mps_available() if apple else False
    no_cuda = (
        None
        if machine.kind == "cuda"
        else "this is an Apple Silicon Mac, which has no CUDA"
        if apple
        else "no NVIDIA GPU here (nvidia-smi lists none)"
    )

    names = named.compose(args.recipes or [])
    composed: dict[str, tuple[Any, str]] = {}  # key -> (value, the named recipe that set it)
    for name in names:
        composed.update({key: (value, name) for key, value in named.read(name).items()})

    def chosen(key: str, default: Any = None) -> Any:
        """A key's value as typed, else as the named recipes compose it."""
        return typed[key] if key in typed else composed.get(key, (default,))[0]

    dry_run = bool(getattr(args, "dry_run", False))
    eval_mode = (
        "strict"
        if getattr(args, "verify_export", False)
        else "none"
        if getattr(args, "no_eval", False)
        else getattr(args, "eval_mode", None) or "fast"
    )
    strict_eval = eval_mode == "strict"
    strict_gate = bool(getattr(args, "strict_gate", False))
    explicit_export_mode = getattr(args, "export_mode", None)
    export_mode = explicit_export_mode or "adapter"
    es_population = getattr(args, "es_population", None)
    es_sigma = getattr(args, "es_sigma", None)
    es_alpha = getattr(args, "es_alpha", None)
    es_no_antithetic = bool(getattr(args, "es_no_antithetic", False))
    es_lora_flag = bool(getattr(args, "es_lora", False))
    es_backend = getattr(args, "es_backend", None)
    es_master_weights = getattr(args, "es_master_weights", None)
    es_batch_size = getattr(args, "es_batch_size", None)
    es_reward_shaping = getattr(args, "es_reward_shaping", None)
    es_max_tokens = getattr(args, "es_max_tokens", None)
    embed_loss = getattr(args, "embed_loss", None)
    matryoshka_dims = getattr(args, "matryoshka_dims", None)
    embed_mini_batch = getattr(args, "embed_mini_batch", None)
    query_prefix = getattr(args, "query_prefix", None)
    document_prefix = getattr(args, "document_prefix", None)
    embed_flags_given = [
        flag
        for flag, val in (
            ("--embed-loss", embed_loss),
            ("--matryoshka-dims", matryoshka_dims),
            ("--embed-mini-batch", embed_mini_batch),
            ("--query-prefix", query_prefix),
            ("--document-prefix", document_prefix),
        )
        if val not in (None, False, "")
    ]
    es_flags_given = [
        flag
        for flag, val in (
            ("--es-population", es_population),
            ("--es-sigma", es_sigma),
            ("--es-alpha", es_alpha),
            ("--es-no-antithetic", es_no_antithetic),
            ("--es-lora", es_lora_flag),
            ("--es-backend", es_backend),
            ("--es-master-weights", es_master_weights),
            ("--es-batch-size", es_batch_size),
            ("--es-reward-shaping", es_reward_shaping),
            ("--es-max-tokens", es_max_tokens),
        )
        if val not in (None, False)
    ]
    canary_suites = normalize_canary_suites(getattr(args, "canary", None))
    canary = bool(canary_suites)
    safety_canary = bool(getattr(args, "safety_canary", False))
    preserve_safety = bool(getattr(args, "preserve_safety", False))
    safety_data = getattr(args, "safety_data", None)
    if safety_data is not None and not preserve_safety:
        raise ActuatorRefusal(
            "--safety-data requires --preserve-safety. Pass --preserve-safety or remove "
            "--safety-data. Nothing was written."
        )
    if safety_data is not None and not Path(str(safety_data)).expanduser().is_file():
        raise ActuatorRefusal(
            f"--safety-data {safety_data}: file not found. Provide an existing JSONL or JSON file. "
            "Nothing was written."
        )
    raw_eval = getattr(args, "eval", DEFAULT_EVAL) or DEFAULT_EVAL
    judge = getattr(args, "judge", None)
    safety_audit = (
        bool(getattr(args, "safety_audit", False))
        or safety_canary
        or preserve_safety
        or ("safety" in canary_suites)
    )
    epistemic_explicit = bool(getattr(args, "epistemic", False))
    epistemic = epistemic_explicit
    if judge_target(raw_eval) is not None:
        judge = judge or raw_eval
        eval_spec = DEFAULT_EVAL
    else:
        eval_tokens = [tok.strip().lower() for tok in str(raw_eval).split(",") if tok.strip()]
        if eval_tokens and all(tok in (SAFETY, EPISTEMIC) for tok in eval_tokens):
            if SAFETY in eval_tokens:
                safety_audit = True
            if EPISTEMIC in eval_tokens:
                epistemic = True
                epistemic_explicit = True
            eval_spec = DEFAULT_EVAL
        else:
            eval_spec = raw_eval

    # Circuit Breaker runs single-process 1x-VRAM representation rerouting via disable_adapter()
    # and uses in-process --eval fast / --safety-canary (or --no-eval), never strict or multi-GPU.
    if _GOAL_MAP.get(effective_goal) == "circuit_breaker":
        if eval_mode == "strict":
            mode_flag = "--verify-export" if getattr(args, "verify_export", False) else "--eval strict"
            raise ActuatorRefusal(
                f"--method circuit-breaker cannot combine with {mode_flag}: Circuit Breaker runs "
                "single-process 1x-VRAM representation rerouting and uses in-process --eval fast "
                "with --safety-canary (or --no-eval). Drop --eval strict / --verify-export. "
                "Nothing was written."
            )
        if gpus > 1:
            raise ActuatorRefusal(
                f"--method circuit-breaker cannot combine with --gpus {gpus}: Circuit Breaker runs "
                "in a single process (1x VRAM via disable_adapter()) with in-process --eval fast / "
                "--safety-canary. Pass --gpus 1 (or omit --gpus). Nothing was written."
            )

    # Honesty contract: requested in-process checks (canary, safety audit, epistemic) must be
    # scored or refused loudly before loading any model weights.
    if eval_mode != "fast":
        mode_flag = (
            "--no-eval"
            if getattr(args, "no_eval", False)
            else "--verify-export"
            if getattr(args, "verify_export", False)
            else f"--eval {eval_mode}"
        )
        if canary_suites:
            c_flag = format_canary_suites(canary_suites)
            msg = eval_unscored(
                "canary check",
                c_flag,
                eval_mode,
                mode_flag,
                leave_mode=f"Leave out {mode_flag}",
                leave_check=f"leave out {c_flag}",
            )
            if msg is not None:
                raise ActuatorRefusal(f"{msg} Nothing was written.", code="canary_unscored")
        if safety_audit:
            s_flag = (
                "--safety-canary"
                if safety_canary
                else "--preserve-safety"
                if preserve_safety
                else "--eval safety"
            )
            msg = eval_unscored(
                "safety calibration check",
                s_flag,
                eval_mode,
                mode_flag,
                leave_mode=f"Leave out {mode_flag}",
                leave_check=f"leave out {s_flag}",
            )
            if msg is not None:
                raise ActuatorRefusal(f"{msg} Nothing was written.", code="canary_unscored")
        if epistemic:
            msg = eval_unscored(
                "epistemic calibration check",
                "--eval epistemic",
                eval_mode,
                mode_flag,
                leave_mode=f"Leave out {mode_flag}",
                leave_check="leave out --eval epistemic",
            )
            if msg is not None:
                raise ActuatorRefusal(f"{msg} Nothing was written.", code="canary_unscored")

    # What was asked that the general engine makes and the Mac engine cannot
    # (adapters.mlx.MLX_CANNOT), as mlx_refusal takes it: train chooses the general engine for it
    # (_engine), and a typed --engine mlx is refused here, before anything is read or downloaded,
    # on any machine, as the recipe's check refuses training.engine: mlx with it
    # (pipeline.mac_cannot). The canary counts in the one-process check alone, the only check
    # that reads it on any engine; of the gates --eval names, a probe pack alone, the only one the
    # general engine's one-process check scores beside the held-back examples.
    from actuator.adapters.mlx import MLX_CANNOT, mlx_cannot_check, mlx_refusal

    mac_lacks = [
        (MLX_CANNOT[name], flag, "leave out", flag)
        for name, flag, asked in (
            ("canary", format_canary_suites(canary_suites), canary and eval_mode == "fast"),
            *(
                (name, f"--{name.replace('_', '-')}", getattr(args, name, None) is not None)
                for name in ("preserve_kl", "replay_mix", "adaptive_kl")
            ),
            ("preserve", "--agem", bool(getattr(args, "agem", False))),
            ("early_stop", "--early-stop", bool(getattr(args, "early_stop", False))),
            *(
                (key, named.flag(f"training.{key}"), typed.get(f"training.{key}") not in (None, False))
                for key in ("select_best", "early_stopping_patience")
            ),
        )
        if asked
    ]
    if preserve_safety:
        mac_lacks.append(
            ("anchor safety guardrails during training", "--preserve-safety", "leave out", "--preserve-safety")
        )
    if safety_audit and eval_mode == "fast" and not preserve_safety:
        s_flag = "--safety-canary" if safety_canary else "--eval safety"
        mac_lacks.append(("run the safety calibration check", s_flag, "leave out", s_flag))
    if eval_mode == "fast" and "science" in canary_suites:
        # --canary science runs paired epistemic calibration alongside the science canary
        # (reusing its abstention/grounding completions); reflect it consistently in the recipe.
        epistemic = True

    if epistemic_explicit and eval_mode == "fast":
        mac_lacks.append(
            ("run the epistemic calibration check", "--eval epistemic", "leave out", "--eval epistemic")
        )
    if getattr(args, "control", None) and not any(
        flag in ("--preserve-kl", "--replay-mix", "--adaptive-kl", "--preserve-safety", "--agem")
        for _, flag, _, _ in mac_lacks
    ):
        mac_lacks.append((MLX_CANNOT["control"], "control", "leave out", "control"))  # SDK control=
    if eval_mode == "fast" and is_pack(eval_spec):
        gate = f"--eval {eval_spec}"
        mac_lacks.append((mlx_cannot_check(eval_spec), gate, "leave out", gate))
    # GRPO's scoring choices the Mac engine does not make (pipeline.mac_cannot, as typed).
    if getattr(args, "rubric_mode", None) == "veto":
        mac_lacks.append(
            ("let a judge only take points away", "--rubric-mode veto", "leave out", "--rubric-mode")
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
        mac_lacks.append(("take guidance from a teacher model", "--teacher", "leave out", "--teacher"))
    if mac_lacks and typed.get("training.engine") == "mlx":
        raise ActuatorRefusal(
            mlx_refusal(mac_lacks, engine="Leave out --engine mlx", ends="Nothing was written.")
        )

    if eff_harness is not None and typed.get("training.engine") == "mlx":
        raise ActuatorRefusal(
            f"--harness {eff_harness} cannot run with --engine mlx: the MLX engine does not "
            "support external agent harness RL. Use frozen-weight --harness-opt gepa|skillopt "
            "against a local server, or run weight training on an NVIDIA CUDA host. "
            "Nothing was written."
        )

    env_flag = getattr(args, "environment", None)
    raw_data = list(getattr(args, "data", None) or ())
    managed_env: str | None = None
    if env_flag:
        managed_env = str(env_flag)
    elif len(raw_data) == 1 and (
        str(raw_data[0]).startswith(_MANAGED_ENV_PREFIXES)
        or (
            (eff_harness is not None or wants_harness_pipeline)
            and str(raw_data[0]).startswith(HARBOR)
        )
    ):
        managed_env = str(raw_data[0])
        raw_data = []
    elif (eff_harness is not None or wants_harness_pipeline) and len(raw_data) == 1:
        local_candidate = Path(str(raw_data[0])).expanduser()
        if local_candidate.is_dir() and any(local_candidate.rglob("task.toml")):
            managed_env = f"{HARBOR}{local_candidate.resolve()}"
            raw_data = []

    if eff_harness is not None or wants_harness_pipeline:
        is_harbor_env = managed_env is not None and managed_env.startswith(HARBOR)
        if not is_harbor_env:
            active_flags = [
                flag
                for flag, on in (
                    (f"--harness {eff_harness}", eff_harness is not None),
                    (f"--coopt {eff_coopt}", eff_coopt == "alternating"),
                    (f"--harness-opt {eff_harness_opt}", eff_harness_opt is not None),
                )
                if on
            ]
            shown_src = " and ".join(raw_data) if raw_data else str(managed_env or "<none>")
            raise ActuatorRefusal(
                f"{', '.join(active_flags)} requires a verifiable Harbor task dataset "
                f"(harbor:<owner/repo> or a local directory containing task.toml folders), "
                f"not {shown_src!r}. Nothing was written."
            )

    data = [_example(spec) for spec in raw_data]
    shown = " and ".join(raw_data) if raw_data else str(managed_env or "safety-calibration")
    weights = _mix_weights(getattr(args, "mix_weights", None), len(data))
    columns = parse_columns(args.columns) if getattr(args, "columns", None) else None
    goal = None if is_self_distill else _GOAL_MAP.get(effective_goal)
    locals_ = [local_dataset_path(spec) for spec in data]
    sources = [
        validate(local, columns=columns, prefer=None if goal == "circuit_breaker" else goal)
        if local is not None
        else hub_validated(spec, columns=columns, prefer=None if goal == "circuit_breaker" else goal)
        for spec, local in zip(data, locals_, strict=True)
    ]
    if managed_env is not None and not sources:
        if is_self_distill:
            raise ActuatorRefusal(
                f"--goal {raw_goal} trains on a dataset of prompts with hints or references, "
                f"not a standalone RL environment ({managed_env}). Pass a dataset with --goal "
                f"self-distill, or use --goal auto for RL environments. Nothing was written."
            )
        rows = Validated(path=Path(managed_env), sha256="", shape="tasks", rows=[])
        tasks = True
        images = False
        kind = "es" if goal == "es" else ("sdpo" if goal == "sdpo" else "grpo")
        trl_rows: str | None = (
            None
            if kind == "es"
            else "managed RL environments run through TRL's environment loop rather than mlx-lm"
        )
        unused: tuple[str, ...] = ()
        on_policy = False
    elif goal == "circuit_breaker" and not sources:
        rows = Validated(path=Path("safety-calibration"), sha256="", shape="prompt-completion", rows=[])
        tasks = False
        images = False
        trl_rows = "circuit-breaker training runs on Actuator's PyTorch representation-rerouting trainer"
        unused = ()
        kind = "circuit_breaker"
        on_policy = False
        if eval_mode == "fast":
            safety_audit = True
    else:
        shapes = {src.shape for src in sources}
        if len(shapes) > 1:
            held = "; ".join(
                f"{spec} holds {_PLAIN_SHAPE[src.shape]}" for spec, src in zip(raw_data, sources)
            )
            raise ActuatorRefusal(
                f"Your datasets hold different kinds of rows ({held}), and one run trains one method "
                f"on one kind. Mix datasets of one kind. Nothing was written."
            )
        system_prompt = chosen("transform.system_prompt")
        if system_prompt:
            sources = [with_system_prompt(src, system_prompt) for src in sources]
        exclude_specs = [
            str(s).strip()
            for s in (getattr(args, "exclude_datasets_of", None) or ())
            if str(s).strip()
        ]
        if exclude_specs:
            from actuator.data.quality import exclude_datasets_of

            filtered_sources: list[Validated] = []
            removed_total = 0
            for src in sources:
                kept_rows, report = exclude_datasets_of(src.rows, exclude_specs)
                removed_total += int(report.get("excluded_rows", 0))
                if not kept_rows:
                    raise ActuatorRefusal(
                        f"--exclude-datasets-of removed all {len(src.rows)} row(s) from "
                        f"{src.path}; nothing remains to train on. Nothing was written."
                    )
                filtered_sources.append(replace(src, rows=kept_rows))
            sources = filtered_sources
            if notices is not None:
                msg = (
                    f"--exclude-datasets-of removed {removed_total} contaminated row(s) "
                    f"matching {', '.join(exclude_specs)}"
                )
                notices.append((msg, msg))
        rows = sources[0]
        tasks = rows.shape == "tasks"
        if tasks and len(sources) > 1:
            raise ActuatorRefusal(
                f"A container task set trains alone, and you named {shown}: name it and no other "
                f"data. Nothing was written."
            )
        images = any(source.images for source in sources)
        unused = tuple(dict.fromkeys(c for source in sources for c in source.unused_columns))
        kind = (
            "self_distill"
            if is_self_distill
            else ("es" if goal == "es" else ("sdpo" if goal == "sdpo" else "grpo"))
            if managed_env is not None
            else (goal or _AUTO.get(rows.shape, "sft"))
        )
        if kind == "self_distill":  # what it learns from (adapters.trl.self_distill)
            from actuator.adapters.trl.self_distill import ANSWER_COLUMNS, HINT_COLUMNS

            unused = tuple(c for c in unused if c not in (*HINT_COLUMNS, *ANSWER_COLUMNS))
        trl_rows = (
            None
            if (kind == "es" and not images)
            else "embedding and reranker fine-tuning runs on PyTorch/SentenceTransformers rather than mlx-lm"
            if kind in ("embed", "rerank")
            else "frozen-backbone specialist workflows run on PyTorch rather than mlx-lm"
            if kind in ("decision", "router", "cartridge", "reward_head")
            else "interactive RL environments run on TRL rather than mlx-lm"
            if (tasks or managed_env is not None)
            else "multimodal image rows train through TRL's vision path rather than mlx-lm"
            if images
            else None
        )
        on_policy = kind == "distill" and bool(chosen("training.distill_on_policy", False))
        if on_policy and rows.shape == "messages":
            # The student answers each conversation's question and the check scores the
            # conversation's own answer: the rule a recipe's run follows (pipeline.plan_held_out).
            sources = [prompted(src) for src in sources]
            rows = sources[0]
    system_prompt = chosen("transform.system_prompt")
    unread = ", ".join(unused)
    mapping = (
        f" It does not train on {unread}: if one holds the answers, name the columns to read "
        f"with --columns, for example --columns "
        f"YOUR_PROMPT_COLUMN=prompt,YOUR_ANSWER_COLUMN=completion."
        if unread
        else ""
    )
    if on_policy and rows.shape not in _ON_POLICY_SHAPES:
        raise ActuatorRefusal(
            f"Your data ({shown}) holds {_PLAIN_SHAPE[rows.shape]}, and distillation on the "
            f"student's own answers (--distill-on-policy) requires prompt rows.{mapping} "
            f"Nothing was written."
        )
    if kind == "self_distill":
        if rows.shape not in ("prompt-only", "messages", "prompt-completion"):
            raise ActuatorRefusal(
                f"Your data ({shown}) holds {_PLAIN_SHAPE[rows.shape]}, which --goal {raw_goal} "
                f"cannot train on. Provide prompt, conversation, or prompt-completion rows with "
                f"a hint or reference column.{mapping} Nothing was written."
            )
    elif (
        managed_env is None
        and kind != "circuit_breaker"
        and kind not in rows.methods
        and not (on_policy and rows.shape in _ON_POLICY_SHAPES)
    ):
        raise ActuatorRefusal(
            f"Your data ({shown}) holds {_PLAIN_SHAPE[rows.shape]}, which --goal {effective_goal} "
            f"cannot train on.{mapping} Let Actuator pick the method (--goal auto), or provide "
            f"matching data. Nothing was written."
        )
    if es_flags_given and kind != "es":
        raise ActuatorRefusal(
            f"{', '.join(es_flags_given)} apply only to --goal es (or --method es), not "
            f"{kind!r}. Pass --goal es or leave out those flags. Nothing was written."
        )
    if embed_flags_given and kind not in ("embed", "rerank"):
        raise ActuatorRefusal(
            f"{', '.join(embed_flags_given)} apply only to --goal embed or --goal rerank, not "
            f"{kind!r}. Pass --goal embed / --goal rerank or leave out those flags. Nothing was written."
        )
    if matryoshka_dims not in (None, "") and kind == "rerank":
        raise ActuatorRefusal(
            "--matryoshka-dims applies only to bi-encoder embeddings (--goal embed), "
            "not cross-encoder rerankers (--goal rerank). Nothing was written."
        )
    if kind == "circuit_breaker" and eval_mode == "fast":
        safety_audit = True
    teacher_weight = getattr(args, "teacher_weight", None)
    teacher_model_kind_arg = getattr(args, "teacher_model_kind", None)
    rubric_mode = getattr(args, "rubric_mode", None)
    reward_normalization = getattr(args, "reward_normalization", None)
    allow_high_lr = bool(getattr(args, "allow_high_lr", False))
    if (
        args.teacher
        and kind not in ("distill", "mopd", "grpo")
        and not (kind == "embed" and embed_loss == "gist")
    ):
        raise ActuatorRefusal(
            f"--teacher is used with distillation (--goal distill or --goal mopd) or with GRPO on "
            f"prompts alone (--goal auto with --teacher-weight), and this data trains {kind}. "
            f"Leave out --teacher, or pass --goal distill. Nothing was written."
        )
    if args.teacher and kind == "grpo" and teacher_weight is None:
        # As 0.2.5: --teacher alone means learning from the teacher's answers, never a GRPO
        # run that a teacher steers without the person choosing it (--teacher-weight).
        raise ActuatorRefusal(
            f"--teacher on prompts alone: your data ({shown}) trains GRPO, and --teacher alone "
            f"is for learning from the teacher's answers (--goal distill). For GRPO guided by "
            f"the teacher, also pass --teacher-weight (for example 0.1); otherwise leave out "
            f"--teacher. Nothing was written."
        )
    if teacher_model_kind_arg is not None and kind not in ("self_distill", "sdpo"):
        raise ActuatorRefusal(
            f"--teacher-model-kind {teacher_model_kind_arg} is only used with --goal self-distill "
            f"or --goal sdpo (not {kind}). Leave out --teacher-model-kind or pass --goal "
            f"self-distill / --goal sdpo. Nothing was written."
        )
    if teacher_weight is not None and kind != "grpo":
        raise ActuatorRefusal(
            f"--teacher-weight {teacher_weight} weighs GRPO's teacher guidance (--teacher on "
            f"prompts with a reward), and this run trains {kind}. Leave out --teacher-weight. "
            f"Nothing was written."
        )
    if kind == "grpo" and teacher_weight is not None and float(teacher_weight) > 0 and not args.teacher:
        raise ActuatorRefusal(
            f"--teacher-weight {teacher_weight} on GRPO requires --teacher <model> for "
            f"advantage-level teacher guidance. Pass --teacher <model> or leave out "
            f"--teacher-weight. Nothing was written."
        )
    if rubric_mode is not None and kind != "grpo":
        raise ActuatorRefusal(
            f"--rubric-mode {rubric_mode} is only used with GRPO runs (not {kind}). "
            f"Leave out --rubric-mode. Nothing was written."
        )
    if reward_normalization is not None and kind != "grpo":
        raise ActuatorRefusal(
            f"--reward-normalization {reward_normalization} is only used with GRPO runs "
            f"(not {kind}). Leave out --reward-normalization. Nothing was written."
        )
    if images and kind != "sft":
        chose = "" if args.goal in ("auto", "sft") else f", not --goal {args.goal}"
        raise ActuatorRefusal(
            f"Your data ({shown}) holds {_PLAIN_SHAPE[rows.shape]} with images, which trains "
            f"with SFT only{chose}. Nothing was written."
        )
    if images and not args.model:
        raise ActuatorRefusal(
            f"Your rows ({shown}) have images: name a vision-language model with --model. "
            f"Nothing was written."
        )
    if (eff_harness is not None or eff_guard or eff_efficiency_shaping) and kind != "grpo":
        flags = [
            f
            for f, on in (
                (f"--harness {eff_harness}", eff_harness is not None),
                ("--guard", eff_guard),
                ("--efficiency-shaping", eff_efficiency_shaping),
            )
            if on
        ]
        raise ActuatorRefusal(
            f"{', '.join(flags)} only apply to GRPO / interactive environment runs, and this "
            f"run compiles to {kind!r}. Pass a harbor:/env:/vf: environment or prompt-only "
            f"data with --reward. Nothing was written."
        )
    reward, picked = args.reward, None
    if tasks and managed_env is None and args.reward:
        raise ActuatorRefusal(
            f"Your data ({shown}) is a container task set whose own tests score episodes; "
            f"omit --reward. Nothing was written."
        )
    scored = (
        (kind in ("grpo", "es") and not tasks and managed_env is None)
        or (on_policy and rows.shape == "prompt-only")
    )
    if scored and not reward and (kind in ("grpo", "es") or eval_spec == DEFAULT_EVAL):
        from actuator.probes.reward import default_for

        found = tuple(dict.fromkeys(key for source in sources for r in source.rows for key in r))
        picked = default_for(found)
        if picked is None and kind in ("grpo", "es"):
            raise ActuatorRefusal(
                f"Your data ({shown}) holds prompts without answers. Name a reward scorer "
                f"({_REWARD_FORMS}), or generate answers first (`actuator data generate`)."
                f"{mapping} Nothing was written.",
                code="reward_needed",
                facts={"data": list(raw_data), "columns": list(found)},
                remedies=({"choose": "reward"}, {"command": "actuator data generate"}),
            )
        reward = picked[0] if picked is not None else None
    if args.reward and not scored and managed_env is None:
        raise ActuatorRefusal(
            f"A reward (--reward {args.reward}) is only used for GRPO, ES, or prompt-only "
            f"on-policy distillation; your data holds {_PLAIN_SHAPE[rows.shape]}. "
            f"Leave out --reward. Nothing was written."
        )
    rewards = [entry.split("=", 1)[0].strip() for entry in (reward or "").split(",")]
    if eval_spec in rewards:
        raise ActuatorRefusal(
            f"The training reward (--reward {reward}) cannot also be the evaluation gate "
            f"(--eval {eval_spec}). Choose another evaluation check. Nothing was written."
        )
    # A built-in environment's check of every row (env:python-exec: each row's tests), by its
    # number in the person's data, before any split is cut or anything is written or loaded.
    checked = [entry for entry in rewards if entry.startswith("env:")]
    if managed_env is not None and managed_env.startswith("env:"):
        checked.append(managed_env)
    if checked and sources:
        from actuator.probes.reward import reward_problem

        for entry in dict.fromkeys(checked):
            for spec, source in zip(raw_data, sources, strict=True):
                problem = reward_problem(entry, source.rows)
                if problem is not None:
                    raise ActuatorRefusal(f"In {spec}: {problem}. Nothing was written.")

    full = bool(getattr(args, "full_finetuning", False))
    chosen_optim = chosen("training.optim")
    custom_opt = get_custom_optimizer(chosen_optim if isinstance(chosen_optim, str) else None)
    actgra_full = bool(custom_opt is not None and custom_opt.requires_full_weights)
    if custom_opt is not None and kind not in custom_opt.supported_kinds:
        supported = ", ".join(custom_opt.supported_kinds)
        raise ActuatorRefusal(
            f"--optim {custom_opt.name} supports {supported}, not {kind!r}. Leave out "
            f"--optim {custom_opt.name} or choose a supported goal. Nothing was written."
        )
    if full and kind == "circuit_breaker":
        raise ActuatorRefusal(
            "--full-finetuning cannot combine with --goal circuit-breaker: Circuit Breaker trains "
            "a LoRA adapter in 1x VRAM using disable_adapter() as its reference. Leave out "
            "--full-finetuning. Nothing was written."
        )
    if kind == "es":
        if full and es_lora_flag:
            raise ActuatorRefusal(
                "--full-finetuning conflicts with --es-lora: pass one of them. Nothing was written."
            )
        if getattr(args, "agem", False):
            raise ActuatorRefusal(
                "--agem cannot combine with --goal es: Evolution Strategies is backpropagation-free "
                "and has no gradients to project. Leave out --agem. Nothing was written."
            )
        if preserve_safety:
            raise ActuatorRefusal(
                "--preserve-safety cannot combine with --goal es: Safe-SFT KL anchoring requires "
                "gradient-based training. Pass --safety-canary to evaluate safety after ES. "
                "Nothing was written."
            )
        es_bad_ctrl: list[str] = []
        if getattr(args, "preserve_kl", None) is not None:
            es_bad_ctrl.append("--preserve-kl")
        if getattr(args, "adaptive_kl", None) is not None:
            es_bad_ctrl.append("--adaptive-kl")
        if getattr(args, "adaptive_kl_ema", None) is not None:
            es_bad_ctrl.append("--adaptive-kl-ema")
        if getattr(args, "adaptive_kl_factor", None) is not None:
            es_bad_ctrl.append("--adaptive-kl-factor")
        if getattr(args, "replay_mix", None) is not None:
            es_bad_ctrl.append("--replay-mix")
        raw_ctrl = getattr(args, "control", None)
        if isinstance(raw_ctrl, Mapping) and raw_ctrl.get("enabled", True):
            for ctrl_key in (
                "preserve",
                "preserve_kl",
                "adaptive_kl",
                "replay_dataset",
                "replay_ratio",
                "curriculum",
                "safety",
            ):
                if raw_ctrl.get(ctrl_key) is not None:
                    es_bad_ctrl.append(f"control.{ctrl_key}")
        if es_bad_ctrl:
            deduped_ctrl = list(dict.fromkeys(es_bad_ctrl))
            raise ActuatorRefusal(
                f"{', '.join(deduped_ctrl)} cannot combine with --goal es: Evolution Strategies is "
                "gradient-free and has no backprop, KL-loss, safety-anchor, ZClip, curriculum, or "
                "replay-mixing hooks. Leave out those control flags/settings. Nothing was written."
            )
        if getattr(args, "early_stop", False):
            raise ActuatorRefusal(
                "--early-stop cannot combine with --goal es: Evolution Strategies uses "
                "transform.es.eval_every rather than TRL EarlyStoppingCallback. Leave out "
                "--early-stop. Nothing was written."
            )
        if typed.get("training.engine") == "unsloth":
            raise ActuatorRefusal(
                "--engine unsloth cannot combine with --goal es: Evolution Strategies uses its own "
                "backpropagation-free perturbation loop. Leave out --engine unsloth. Nothing was written."
            )
        if es_backend == "mlx" and not apple:
            raise ActuatorRefusal(
                "--es-backend mlx requires an Apple Silicon Mac. Use --es-backend auto, vllm, or "
                "torch. Nothing was written.",
                code="hardware_unsupported",
                facts={"backend": "mlx"},
                remedies=({"set": {"es_backend": "auto"}},),
            )
        if es_backend == "vllm":
            if no_cuda is not None:
                fallback = (
                    "auto, mlx, or torch" if apple else "auto or torch"
                )
                raise ActuatorRefusal(
                    f"--es-backend vllm requires an NVIDIA CUDA GPU, and {no_cuda}. "
                    f"Use --es-backend {fallback}. Nothing was written.",
                    code="hardware_unsupported",
                    facts={"backend": "vllm"},
                    remedies=({"set": {"es_backend": "auto"}},),
                )
            why_vllm = vllm_unavailable()
            if why_vllm is not None:
                raise ActuatorRefusal(
                    f"--es-backend vllm requires vLLM, which is not available here ({why_vllm}). "
                    'Install vLLM (pip install "actuator-train[vllm]") or use --es-backend auto '
                    "or torch. Nothing was written.",
                    code="addon_missing",
                    facts={"addon": "vllm"},
                    remedies=({"addon": "vllm"}, {"set": {"es_backend": "auto"}}),
                )
        if (
            es_population is not None
            and not es_no_antithetic
            and es_population >= 2
            and es_population % 2 != 0
        ):
            raise ActuatorRefusal(
                f"Population size must be an even number when antithetic mirrored pairs are on "
                f"(got {es_population}). Choose an even number or turn off antithetic pairs "
                f"(--es-no-antithetic). Nothing was written.",
                remedies=(
                    {"set": {"es_population": es_population + 1}},
                    {"set": {"es_antithetic": False}},
                ),
            )
        if not es_lora_flag:
            es_lora_flags = sorted(
                named.flag(k) for k in typed if k.startswith("lora.") or k == "lora_args"
            )
            es_quant_flags: list[str] = []
            if "low-memory" in names:
                es_quant_flags.append("--low-memory")
            if typed.get("quantization") is not None:
                es_quant_flags.append(f"{named.flag('quantization')} {typed['quantization']}")
            elif composed.get("quantization") is not None and "low-memory" not in names:
                es_quant_flags.append(f"quantization: {composed['quantization'][0]}")
            bad_lora_quant = [*es_lora_flags, *es_quant_flags]
            if bad_lora_quant:
                raise ActuatorRefusal(
                    f"Full-parameter ES does not use LoRA/4-bit flags ({', '.join(bad_lora_quant)}); "
                    "pass --es-lora to run LoRA-ES, or drop the LoRA/quantization flags. "
                    "Nothing was written."
                )
        es_use_lora = es_lora_flag
        if es_use_lora and es_backend in ("vllm", "mlx"):
            raise ActuatorRefusal(
                f"--es-lora (param_space: lora) cannot combine with --es-backend {es_backend}: "
                "LoRA-ES is only supported on the PyTorch backend. Use rollout_backend: torch/auto "
                "with param_space: lora, or param_space: full with vllm/mlx. Nothing was written."
            )
        if es_use_lora and typed.get("training.engine") == "mlx":
            raise ActuatorRefusal(
                "--es-lora (param_space: lora) cannot combine with --engine mlx: LoRA-ES is only "
                "supported on the PyTorch backend. Use rollout_backend: torch/auto with "
                "param_space: lora, or param_space: full with vllm/mlx. Nothing was written."
            )
        use_lora = es_use_lora
        export_mode = explicit_export_mode or ("adapter" if use_lora else "merged")
    elif kind in ("embed", "rerank"):
        es_use_lora = False
        embed_lora_typed = any(
            key.startswith("lora.") or key == "lora_args" for key in typed
        )
        use_lora = (not full) and (embed_lora_typed or bool(chosen("quantization")))
        export_mode = explicit_export_mode or ("adapter" if use_lora else "merged")
    elif kind in ("decision", "router"):
        es_use_lora = False
        use_lora = False
        export_mode = explicit_export_mode or "merged"
    else:
        es_use_lora = False
        use_lora = (not full) and (not actgra_full)
        export_mode = explicit_export_mode or ("merged" if actgra_full else "adapter")
    if full or actgra_full:
        # What cannot combine with full weights, refused before anything is written, naming the
        # switch: a 4-bit base or a LoRA setting, typed or composed by a named recipe (the
        # low-memory recipe's quantization: nf4), and an engine that trains LoRA alone; a model
        # stored in 4 bits once --model is read (below).
        full_flag = "--full-finetuning" if full else f"--optim {custom_opt.name}"
        lora_typed = sorted(
            named.flag(key) for key in typed if key.startswith("lora.") or key == "lora_args"
        )
        quantized = chosen("quantization")
        engine_typed = typed.get("training.engine")
        if quantized is not None:
            source = (
                f"{named.flag('quantization')} {quantized}" if "quantization" in typed
                else f"the named recipe {composed['quantization'][1]}'s quantization: {quantized}"
            )
            raise ActuatorRefusal(
                f"{full_flag} trains every weight of the model, and {source} holds the base "
                f"in 4 bits, where only a LoRA adapter trains. Leave out one of them. Nothing was "
                f"written."
            )
        if lora_typed:
            raise ActuatorRefusal(
                f"{full_flag} trains every weight of the model, with no LoRA adapter, and "
                f"you typed {', '.join(lora_typed)}, which set one up. Leave out one of them. "
                f"Nothing was written."
            )
        if engine_typed in _FULL_LORA_ENGINES and not (kind == "es" and engine_typed == "mlx"):
            raise ActuatorRefusal(
                f"{full_flag} trains every weight of the model, and the {engine_typed} "
                f"engine (--engine {engine_typed}) trains a LoRA adapter only. Leave out "
                f"--engine {engine_typed}, or {full_flag}. Nothing was written."
            )
    lengths = [key for key in named.LENGTHS if key in typed]
    if len(lengths) > 1:
        raise ActuatorRefusal(
            "--steps and --epochs both say how long to train: give one. Nothing was written."
        )
    if lengths:  # one length at a time: the typed one replaces the named recipe's
        for key in named.LENGTHS:
            composed.pop(key, None)
    if kind in _TRL_PASSES and composed.get(named.EPOCHS, (None, None))[1] == named.DEFAULT:
        composed[named.EPOCHS] = (_TRL_PASSES[kind], named.DEFAULT)
    elif (
        kind in _PREFERENCE_KINDS
        and composed.get(named.EPOCHS, (None, None))[1] == "best"
        and named.EPOCHS not in typed
    ):
        composed[named.EPOCHS] = (_PREFERENCE_BEST_PASSES, "best")
    by_epochs = named.EPOCHS in typed or named.EPOCHS in composed
    packed = typed.get("training.packing") or composed.get("training.packing", (False,))[0]
    if kind == "sft" and by_epochs and packed:  # the schema refuses packing on other methods
        raise ActuatorRefusal(
            "--packing joins several examples into one sequence, so how many steps one pass over "
            "your data takes depends on their token lengths, which only the model's tokenizer "
            "counts, and a run's length is fixed before it starts. Give the length in steps "
            "(--steps N) with --packing. Nothing was written."
        )

    if typed.get("training.qat_warmup_steps", 0) > 0 and chosen("training.qat_scheme") is None:
        raise ActuatorRefusal(
            "--qat-warmup-steps requires --qat-scheme. Pass --qat-scheme <scheme> or set "
            "--qat-warmup-steps 0. Nothing was written."
        )
    if chosen("training.fp8_training") is not None:
        if chosen("training.qat_scheme") is not None:
            raise ActuatorRefusal(
                "--fp8-training cannot combine with --qat-scheme: FP8 training is a compute speed "
                "mode, not QAT. Leave out one of them. Nothing was written."
            )
        if chosen("quantization") is not None:
            raise ActuatorRefusal(
                "--fp8-training requires 16-bit base weights and cannot combine with 4-bit "
                "quantization (--quant / --low-memory). Leave out one of them. Nothing was written."
            )

    out = Path(args.out)
    train_rows = out / "data" / "train.jsonl"  # where the recipe finds its training split
    unpinned: list[Note] = []  # the short account's sentence for each model given without a pin
    teacher = (
        None
        if (kind == "distill" and self_teacher)
        else (
            _model("teacher", str(raw_teacher), head, unpinned)
            if raw_teacher and kind in ("distill", "grpo", "embed")
            else None
        )
    )

    seed = SPLIT_DEFAULTS["seed"]
    # --dev and --unseen (default None): None keeps the rule, development
    # rows only for training.select_best, the one reader of them.
    typed_dev, typed_unseen = getattr(args, "dev", None), getattr(args, "unseen", None)
    if not (
        (typed_dev is None or 0 <= typed_dev < 1)
        and (typed_unseen is None or 0 < typed_unseen < 1)
        and (typed_dev or 0) + (typed_unseen or 0) < 1
    ):
        raise ActuatorRefusal(
            f"--dev {typed_dev} --unseen {typed_unseen}: give each as a share of your examples, "
            f"--unseen above 0 and --dev 0 or more, together below 1 (for example --unseen 0.2). "
            f"Nothing was written."
        )

    early_stop = bool(getattr(args, "early_stop", False))  # with --engine mlx: refused above
    wants_select_best = early_stop or bool(chosen("training.select_best", False))
    total_rows = sum(len(src.rows) for src in sources)
    if sources and wants_select_best:
        what = (
            "Stopping early (--early-stop)"
            if early_stop
            else "Keeping the best checkpoint (training.select_best)"
        )
        if eval_mode == "none":
            raise ActuatorRefusal(
                f"{what} watches the loss on a development split held back from your examples, "
                f"and a run that skips the verdict (--no-eval) holds none back: turn one of them "
                f"off. Nothing was written."
            )
        if total_rows < 10:
            raise ActuatorRefusal(
                f"{what} watches the loss on a development split held back from your examples, "
                f"and {total_rows} examples are too few to hold any back: give at least 10, or "
                f"turn it off. Nothing was written."
            )
    # The split cuts distinct examples (copies of one land on one side), so they are what is
    # counted, by the one rule every route sizes its split by (heldout.held_back).
    distinct = [distinct_examples(src.rows, src.shape) for src in sources]
    total_distinct = sum(distinct)
    # The default check (fast, or strict: the same check judged on the saved file) holds
    # examples back only where enough are given to reach a verdict.
    split_rec = (
        recommend_split(total_distinct)
        if (
            sources
            and not tasks
            and eval_mode in ("fast", "strict")
            and typed_unseen is None
            and not wants_select_best
        )
        else None
    )
    # On-policy distillation on prompts without answers, with no reward to score the model's
    # answers by: the check has nothing to score, so no example is held back for it (rows are
    # held back only where they are judged), as a recipe's run decides (pipeline._unjudged).
    unjudged = (
        (on_policy or kind in ("self_distill", "sdpo", "mopd"))
        and rows.shape == "prompt-only"
        and not reward
        and eval_mode != "none"
    )
    if unjudged and typed_unseen is not None:
        raise ActuatorRefusal(
            f"--unseen {typed_unseen} holds examples back to judge the trained model, and your "
            f"data ({shown}) holds prompts without answers, with no reward named to score the "
            f"model's answers (--reward). Name a reward, give examples with answers, or leave "
            f"out --unseen. Nothing was written."
        )
    skip_split = (
        eval_mode == "none"
        or kind in ("decision", "router")
        or (managed_env is not None and not sources)
        or (kind == "circuit_breaker" and not sources)
        or (split_rec is not None and not split_rec.should_split)
        or unjudged
    )
    split_advisory = (
        None
        if kind in ("decision", "router")
        else (split_rec.advisory if (split_rec is not None and not split_rec.should_split) else None)
    )
    copies = f" ({total_distinct} distinct)" if total_distinct < total_rows else ""
    plain_advisory = (
        None
        if split_advisory is None
        else f"These {total_rows} examples{copies} are too few to hold some back for a verdict, "
        f"so this run trains on all of them and cannot say whether the model improved. Add "
        f"examples to get a verdict."
    )
    if unjudged:
        split_advisory = plain_advisory = (
            "Your examples are prompts without answers, and no reward is named to score the "
            "model's answers, so this run trains on all of them and cannot say whether the model "
            "improved. Give examples with answers, or name a reward, to get a verdict."
        )

    def _preview_dataset_spec() -> str | None:
        if (managed_env is not None or kind == "circuit_breaker") and not sources:
            return None
        if len(data) == 1:
            return str(locals_[0].resolve()) if locals_[0] is not None else data[0]
        return str(train_rows.resolve())

    def cut(select_best: bool) -> tuple[Validated, dict[str, list[int]], dict | None, dict]:
        if not sources:
            return rows, {"train": [], "unseen": []}, None, {"dev": 0.0, "unseen": 0.0}
        if skip_split and not select_best:
            all_idx = list(range(len(sources[0].rows)))
            if len(sources) == 1:
                return sources[0], {"train": all_idx, "unseen": []}, None, {"dev": 0.0, "unseen": 0.0}
            each = [{"train": list(range(len(src.rows))), "unseen": []} for src in sources]
            mixed, parts, record = mix(sources, each, weights=weights, seed=seed)
            return mixed, parts, record, {"dev": 0.0, "unseen": 0.0}
        if typed_dev is not None:
            dev = typed_dev
        else:
            dev = SPLIT_DEFAULTS["dev"] if select_best else 0.0
        held = held_back(total_distinct, typed_unseen)
        if held:
            shares = _shares(distinct, held)
            unseen = held / total_distinct
        else:  # a share too large for the data (the split says so), or development rows from
            # fewer than heldout.MIN_SPLIT_ROWS distinct, held back beside a tenth (indeterminate)
            unseen = typed_unseen if typed_unseen is not None else SPLIT_DEFAULTS["unseen"]
            shares = [unseen] * len(sources)
        each = []
        for src, share in zip(sources, shares, strict=True):
            embed_group_by = (
                "query"
                if kind in ("embed", "rerank")
                and src.rows
                and all(
                    isinstance(r, Mapping) and str(r.get("query") or "").strip()
                    for r in src.rows
                )
                else None
            )
            eff_share = share
            if embed_group_by is not None:
                n_groups = len({str(r["query"]).strip() for r in src.rows})
                if n_groups >= 10 and round(n_groups * eff_share) < MIN_HELDOUT_ROWS:
                    eff_share = min(0.3, MIN_HELDOUT_ROWS / n_groups)
            each.append(
                split(
                    src.rows,
                    shape=src.shape,
                    seed=seed,
                    dev=dev,
                    unseen=eff_share,
                    group_by=embed_group_by,
                )
            )
        fractions = {"dev": dev, "unseen": unseen}
        if len(sources) == 1:
            return sources[0], each[0], None, fractions
        mixed, parts, record = mix(sources, each, weights=weights, seed=seed)
        return mixed, parts, record, fractions

    def assemble(
        model: str, refused: tuple[str, str] | None, *, fit: bool = True
    ) -> tuple[dict, list[str], tuple, list[str]]:
        comments: list[str] = []
        warned: list[Note] = []
        dataset_target = (
            _preview_dataset_spec()
            if (dry_run or (skip_split and len(sources) == 1 and locals_[0] is not None and not system_prompt and not columns))
            else (
                None
                if ((managed_env is not None or kind == "circuit_breaker") and not sources)
                else str(train_rows.resolve())
            )
        )
        transform_block: dict[str, Any] = {"kind": kind}
        if dataset_target is not None:
            transform_block["dataset"] = dataset_target
        preserve_block: list[dict[str, Any]] = []
        if eval_mode != "none" and not (skip_split and eval_spec == DEFAULT_EVAL):
            preserve_block = [{"probe": eval_spec, "setpoint": "no-regression"}]
        canary_value: bool | str = (
            True if canary_suites == ("general",) else ",".join(canary_suites)
        )
        gguf_file = typed.get("gguf_file") or getattr(args, "gguf_file", None)
        document: dict[str, Any] = {
            "run": {},
            "model": model,
            **({"gguf_file": gguf_file} if gguf_file else {}),
            "transform": transform_block,
            "budget": {},
            "eval_mode": eval_mode,
            **({"strict_gate": True} if strict_gate else {}),
            **({"export_mode": export_mode} if export_mode != "adapter" else {}),
            **({"canary": canary_value} if canary_suites else {}),
            **({"safety_audit": True} if safety_audit else {}),
            **({"epistemic": True} if epistemic else {}),
            **({"judge": judge} if judge else {}),
            "preserve": preserve_block,
        }
        if managed_env is not None:
            document["transform"]["environment"] = managed_env
        elif tasks:
            document["transform"]["environment"] = data[0]
        if eff_harness is not None:
            document["transform"]["harness"] = eff_harness
            comments.append(
                f"transform.harness={eff_harness}: external agent harness owning the tool loop"
            )
        if eff_guard:
            document["transform"]["guard"] = True
            comments.append("transform.guard=True: ATIF tool-call guard proxy enabled")
        if eff_efficiency_shaping:
            document["transform"]["efficiency_shaping"] = True
            comments.append(
                "transform.efficiency_shaping=True: success-gated tool-call efficiency shaping enabled"
            )
        if reward:
            document["transform"]["reward"] = _reward(reward)
            if picked is not None:
                comments.append(
                    f"transform.reward={picked[0]}: inferred from dataset columns ({picked[1]})"
                )
        if kind == "distill":
            resolved_teacher = model if self_teacher else teacher
            document["transform"]["teacher_model"] = resolved_teacher
            if self_teacher:
                comments.append(
                    f"transform.teacher_model={resolved_teacher}: resolved from self-teacher "
                    "(--distill-teacher self) for frozen 16-bit distillation"
                )
            temperature = _ON_POLICY_TEMPERATURE if on_policy else _DISTILL_TEMPERATURE
            document["transform"]["temperature"] = temperature
            comments.append(
                f"transform.temperature={temperature}: "
                + ("on-policy sampling temperature" if on_policy else "logit distillation temperature")
            )
        elif kind == "mopd":
            if teacher is not None:
                document["transform"]["teacher_model"] = teacher
                comments.append(
                    f"transform.teacher_model={teacher}: typed --teacher for MOPD teacher server"
                )
            document["transform"]["temperature"] = _ON_POLICY_TEMPERATURE
            comments.append(
                f"transform.temperature={_ON_POLICY_TEMPERATURE}: MOPD rollout sampling temperature"
            )
        elif kind == "grpo" and teacher is not None:
            document["transform"]["teacher_model"] = teacher
            comments.append(
                f"transform.teacher_model={teacher}: typed --teacher for GRPO advantage-level guidance"
            )
        elif kind == "embed" and teacher is not None:
            document["transform"]["teacher_model"] = teacher
            comments.append(
                f"transform.teacher_model={teacher}: typed --teacher guide model for GIST embedding loss"
            )
        if kind in ("self_distill", "sdpo"):
            from actuator.adapters.trl.self_distill import DEFAULT_TEACHER

            tmk = teacher_model_kind_arg or DEFAULT_TEACHER
            document["transform"]["teacher_model_kind"] = tmk
            comments.append(
                f"transform.teacher_model_kind={tmk}: "
                + (
                    "typed --teacher-model-kind"
                    if teacher_model_kind_arg is not None
                    else "a moving average of the trained weights scores the answers "
                    "(base: the original weights; live: the trained weights themselves)"
                )
            )
            document["transform"]["temperature"] = _ON_POLICY_TEMPERATURE
            comments.append(
                f"transform.temperature={_ON_POLICY_TEMPERATURE}: on-policy sampling temperature"
            )
        if teacher_weight is not None:
            document["transform"]["teacher_weight"] = float(teacher_weight)
            comments.append(
                f"transform.teacher_weight={float(teacher_weight)}: typed --teacher-weight"
            )
        if rubric_mode is not None:
            document["transform"]["rubric_mode"] = rubric_mode
            comments.append(f"transform.rubric_mode={rubric_mode}: typed --rubric-mode")
        if reward_normalization is not None:
            norm_val = "per_reward" if reward_normalization == "gdpo" else reward_normalization
            document["transform"]["reward_normalization"] = norm_val
            comments.append(
                f"transform.reward_normalization={norm_val}: typed --reward-normalization"
            )
        if allow_high_lr:
            document["pre_flight"] = {"allow_high_lr": True}
            comments.append(
                "pre_flight.allow_high_lr=True: typed --allow-high-lr override for QLoRA GRPO "
                "learning-rate guard"
            )
        engine = typed.get("training.engine")
        if "training.engine" not in typed:
            if refused is not None:
                engine = "trl"
                comments.append(f"training.engine=trl: fallback from {refused[0]} ({refused[1]})")
                warned.append(
                    (f"{_OFF_MLX}mlx-lm cannot train this run: {refused[1]}", _OFF_MLX_PLAIN)
                )
            else:
                engine = _engine(
                    kind, typed, comments, warned, apple=apple, no_cuda=no_cuda,
                    trl_rows=trl_rows or (
                        "external agent harness runs require CUDA / TRL rather than mlx-lm"
                        if eff_harness is not None
                        else "--es-lora (param_space: lora) runs on the PyTorch backend rather than MLX"
                        if (kind == "es" and use_lora)
                        else f"--es-backend {es_backend} selects the {es_backend} rollout backend instead of MLX"
                        if (kind == "es" and es_backend in ("torch", "vllm"))
                        else "--full-finetuning trains all weights; MLX trains LoRA only"
                        if (full and kind != "es")
                        else f"--optim {custom_opt.name} trains full BF16 weights on CUDA; MLX trains LoRA only"
                        if actgra_full
                        else None
                    ),
                    mac_lacks=mac_lacks,
                )
                if apple and kind == "es" and use_lora and engine in (None, "mlx"):
                    engine = "trl"
                    warned.append(
                        (
                            f"{_OFF_MLX}LoRA-ES (--es-lora) is only supported on the PyTorch backend; "
                            "drop --es-lora for native MLX full-parameter ES",
                            _OFF_MLX_PLAIN,
                        )
                    )
            if engine is not None:
                _put(document, "training.engine", engine)

        if kind == "es":
            resolved_backend = es_backend or ("mlx" if engine == "mlx" else "auto")
            es_doc: dict[str, Any] = {
                "population_size": es_population if es_population is not None else 30,
                "sigma": es_sigma if es_sigma is not None else 0.001,
                "antithetic": not es_no_antithetic,
                "param_space": "lora" if use_lora else "full",
                "master_weights": es_master_weights or "fp32_cpu",
                "rollout_backend": resolved_backend,
                "batch_size": es_batch_size if es_batch_size is not None else 64,
                "max_new_tokens": es_max_tokens if es_max_tokens is not None else 1024,
            }
            if es_alpha is not None:
                es_doc["alpha"] = es_alpha
            if es_reward_shaping is not None:
                es_doc["reward_shaping"] = es_reward_shaping
            document["transform"]["es"] = es_doc
            comments.append(
                f"transform.es: Evolution Strategies (param_space={es_doc['param_space']}, "
                f"population_size={es_doc['population_size']}, sigma={es_doc['sigma']}, "
                f"antithetic={es_doc['antithetic']}, rollout_backend={resolved_backend}, "
                f"master_weights={es_doc['master_weights']})"
            )

        if kind in ("embed", "rerank"):
            embed_doc: dict[str, Any] = {
                "loss": embed_loss or "auto",
                "mini_batch_size": embed_mini_batch if embed_mini_batch is not None else 16,
            }
            if matryoshka_dims not in (None, ""):
                embed_doc["matryoshka_dims"] = matryoshka_dims
            if query_prefix:
                embed_doc["query_prefix"] = query_prefix
            if document_prefix:
                embed_doc["document_prefix"] = document_prefix
            document["transform"]["embed"] = embed_doc
            comments.append(
                f"transform.embed: {kind} (loss={embed_doc['loss']}"
                + (f", matryoshka_dims={matryoshka_dims}" if matryoshka_dims else "")
                + ")"
            )

        for key, (value, why) in _ALWAYS.items():
            if key == "control" and (engine == "mlx" or kind in ("es", "embed", "rerank", "decision", "router")):
                comments.append(
                    "control: omitted on MLX engine"
                    if engine == "mlx"
                    else f"control: omitted on {kind}"
                )
                continue
            _put(document, key, dict(value) if isinstance(value, Mapping) else value)
            comments.append(f"{key}={value}: {why}")
        if preserve_safety and engine != "mlx":
            ctrl_doc = dict(document.get("control") or {})
            ctrl_doc["enabled"] = True
            pres_doc = dict(ctrl_doc.get("preserve") or {})
            pres_doc["safety_anchor"] = True
            if safety_data is not None:
                pres_doc["safety_dataset"] = str(Path(str(safety_data)).expanduser().resolve())
            ctrl_doc["preserve"] = pres_doc
            document["control"] = ctrl_doc
            comments.append(
                "control.preserve.safety_anchor=True: interleaves Safe-SFT safety KL anchoring "
                "(--preserve-safety) and enables the paired 2x2 safety calibration audit"
            )
        if getattr(args, "agem", False):
            if engine == "mlx":
                raise ActuatorRefusal(
                    mlx_refusal(
                        [(MLX_CANNOT["preserve"], "--agem", "leave out", "--agem")],
                        engine="Leave out --engine mlx",
                        ends="Nothing was written.",
                    )
                )
            ctrl_doc = dict(document.get("control") or {})
            ctrl_doc["enabled"] = True
            preserve_doc = dict(ctrl_doc.get("preserve") or {})
            preserve_doc["project_conflicts"] = True
            ctrl_doc["preserve"] = preserve_doc
            document["control"] = ctrl_doc
            comments.append(
                "control.preserve.project_conflicts=True: A-GEM gradient conflict projection requested via --agem"
            )
        defaults = training_defaults(kind, lora=use_lora, on_policy=on_policy)
        if is_actgra_optimizer(chosen_optim if isinstance(chosen_optim, str) else None):
            if kind == "sft":
                defaults["training.learning_rate"] = (
                    3e-6,
                    "full-weight ActGRA SFT learning rate (scaled for projected-basis updates)",
                )
            elif kind in ("orpo", "dpo"):
                defaults["training.learning_rate"] = (
                    1e-6,
                    f"full-weight ActGRA {kind.upper()} learning rate",
                )
            defaults.setdefault(
                "training.gradient_checkpointing",
                (True, "ActGRA low-memory full-weight training keeps activation memory bounded"),
            )
        typed_trainer_args = typed.get("trainer_args") or {}
        for key, (value, why) in defaults.items():
            if key in typed:
                continue
            if key.startswith("trainer_args.") and key.removeprefix("trainer_args.") in typed_trainer_args:
                continue
            _put(document, key, value)
            comments.append(f"{key}={value}: default chosen because {why}")
        if full:
            comments.append(f"lora: not written: {FULL_FINETUNING_WHY}")
        elif actgra_full:
            comments.append(
                f"lora: not written: --optim {custom_opt.name} trains all model weights with no "
                "LoRA adapter"
            )
        elif kind == "es" and not use_lora:
            comments.append(
                "lora: not written: Evolution Strategies defaults to full-parameter updates "
                "(--es-lora enables LoRA ES)"
            )
        # On-policy distillation's loss is the divergence alone: no weight.
        if kind == "distill" and not on_policy and "training.distill_weight" not in typed:
            _put(document, "training.distill_weight", _DISTILL_WEIGHT)
            comments.append(
                f"training.distill_weight={_DISTILL_WEIGHT}: the teacher-fidelity weight, fixed "
                f"(no controller); a starting point with no published source"
            )
        # The model's config read takes a typed model_args' trust_remote_code, as the run's does.
        shared = {
            k: v for k, v in (typed.get("model_args") or {}).items() if k == "trust_remote_code"
        }
        # Each asked on the engine the document names (`engine=`): padding-free batching is asked
        # of Actuator's attention function on the actuator engine and of the Hub's FlashAttention
        # kernel on the others. A typed device other than cuda keeps out every lever the run takes
        # on CUDA only (the schema's expandable_segments rule, the appliance's refuse_unavailable).
        device = typed.get("training.device")
        off_cuda = (
            f"you typed --device {device}, and the run takes it on CUDA only"
            if device not in (None, "cuda")
            else None
        )
        available = {
            "training.use_liger_kernel": lambda: off_cuda or (
                "--fsdp-offload keeps the output head's weight in CPU memory until the head's "
                "forward runs, and Liger reads that weight without calling the head"
                if getattr(args, "fsdp_offload", False)
                else cuda_levers_unavailable(
                    liger=True, bitsandbytes=False, padding_free=False, model=model,
                    engine=engine, gguf_file=gguf_file, **shared,
                )
            ),
            "training.padding_free": lambda: off_cuda or cuda_levers_unavailable(
                liger=False, bitsandbytes=False, padding_free=True, model=model, engine=engine,
                gguf_file=gguf_file, **shared,
            ),
            "training.expandable_segments": lambda: off_cuda or no_cuda,
            "training.use_vllm": vllm_unavailable,
        }
        # The 4-bit base and the 8-bit optimizer need bitsandbytes on a CUDA device
        # (`_fit_memory`'s 4-bit step writes them only where they run).
        def bitsandbytes() -> str | None:
            return off_cuda or cuda_levers_unavailable(
                liger=False, bitsandbytes=True, padding_free=False, model=model, engine=engine
            )

        available["quantization"] = bitsandbytes
        available["training.optim"] = lambda: (
            "--fsdp-offload shares weights as PyTorch DTensors (FSDP2), which bitsandbytes "
            "8-bit/paged optimizers do not support"
            if getattr(args, "fsdp_offload", False)
            else bitsandbytes()
        )
        if on_policy:  # first, so the levers below are asked of on-policy distillation
            _put(document, "training.distill_on_policy", True)
        mine = dict(composed)
        if engine == "mlx" and "low-memory" in names:
            # The recipe's own keys are its CUDA levers; on this engine it is the engine's own,
            # the ones the memory estimate's "fits with --low-memory" counts (memory.low_keys).
            from actuator.recipes import memory

            for key in [key for key, (_, name) in mine.items() if name == "low-memory"]:
                del mine[key]
            mine.update({key: (value, "low-memory") for key, value in memory.MLX_LOW.items()})
            comments.append(
                "named recipe low-memory on the mlx engine: the base held in mlx-lm's 4 bits "
                "(quantization: affine4) and gradient checkpointing, in place of its CUDA levers "
                "(bitsandbytes' nf4, the paged 8-bit optimizer, Liger), which this engine does "
                "not take"
            )
        if kind in ("embed", "rerank"):
            for skip_key in (
                "training.use_liger_kernel",
                "training.padding_free",
                "training.expandable_segments",
                "training.gradient_checkpointing",
            ):
                mine.pop(skip_key, None)
        if kind in ("decision", "router"):
            for skip_key in list(mine):
                if (
                    skip_key.startswith("lora.")
                    or skip_key
                    in (
                        "quantization",
                        "training.optim",
                        "training.use_liger_kernel",
                        "training.padding_free",
                        "training.expandable_segments",
                        "training.gradient_checkpointing",
                    )
                ):
                    mine.pop(skip_key, None)
        _put_named(
            document, comments, mine, names, typed, kind, engine, available, warned, images=images
        )
        if picked is not None:  # the receipt copies named_recipes
            document["named_recipes"]["chosen"] = {
                "transform.reward": f"{picked[0]}: {picked[1]}"
            }
        if tasks and kind == "grpo":
            _play_tasks(
                document,
                comments,
                typed,
                mine,
                harness=eff_harness,
                machine=machine,
                gpus=gpus,
            )
        offload = bool(getattr(args, "fsdp_offload", False))
        defer_colocated_vllm = (
            fit
            and gpus == 2
            and kind == "grpo"
            and eff_harness is not None
            and bool(document.get("training", {}).get("use_vllm"))
            and not ({"training.use_vllm", "training.vllm_mode"} & set(typed))
            and hardware.vllm_fits(
                machine,
                {**document, "training": {**document["training"], "vllm_mode": "async"}},
                processes=1,
            )
            is None
        )
        if not defer_colocated_vllm:
            _fit_vllm(document, comments, typed, machine, gpus)
        if fit:
            _fit_two_gpus(
                document, comments, typed, machine, gpus, kind=kind, engine=engine,
                offload=offload, out=out, strict_eval=strict_eval,
            )
        if defer_colocated_vllm and document.get("training", {}).get("vllm_mode") != "async":
            _fit_vllm(document, comments, typed, machine, gpus)
        mode = "vllm_importance_sampling_mode"
        if (
            kind == "grpo"
            and document.get("training", {}).get("vllm_mode") == "async"
            and mode not in (document.get("trainer_args") or {})
        ):
            comments.append(
                f"trainer_args.{mode}: defaults to {ASYNC_IMPORTANCE_SAMPLING_MODE} under async vLLM"
            )
        processes = _processes(document, gpus, typed=typed)
        if fit:
            _fit_memory(
                document, comments, typed, machine, processes, kind=kind, engine=engine,
                offload=offload, available=available, out=out, warned=warned,
                strict_eval=strict_eval,
            )
        if getattr(args, "early_stop", False):
            if "training.select_best" not in typed:
                _put(document, "training.select_best", True)
                comments.append(
                    "training.select_best=True: enabled by --early-stop so a dev split is evaluated"
                )
            if "training.early_stopping_patience" not in typed:
                _put(document, "training.early_stopping_patience", 3)
                comments.append(
                    "training.early_stopping_patience=3: TRL EarlyStoppingCallback patience for "
                    "--early-stop"
                )
        split_ = cut(bool(document.get("training", {}).get("select_best")))
        if (
            sources
            and typed_unseen is not None
            and not (skip_split and not document.get("training", {}).get("select_best"))
        ):
            held = held_back(total_distinct, typed_unseen)
            raw_count = round(total_distinct * typed_unseen)
            if held and held > raw_count:
                cli_note = (
                    f"--unseen {typed_unseen:g} is {raw_count} of your {total_distinct:,} distinct "
                    f"examples, below the {MIN_HELDOUT_ROWS} a verdict needs, so {held} are held "
                    f"back."
                )
                plain_note = (
                    f"Your held-back share ({typed_unseen:g}) is {raw_count} of your "
                    f"{total_distinct:,} distinct examples, below the {MIN_HELDOUT_ROWS} a verdict "
                    f"needs, so {held} are held back."
                )
                comments.append(f"unseen={held}: {cli_note}")
                warned.append((cli_note, plain_note))
        if document.get("training", {}).get("select_best") and sources and "dev" not in split_[1]:
            raise ActuatorRefusal(
                "training.select_best keeps the checkpoint scoring best on development rows, "
                "and --dev 0 left no development split. Drop --dev 0 or switch select_best off. "
                "Nothing was written."
            )
        _compile_epochs(
            document, comments, typed, mine, kind, rows, len(split_[1]["train"]), processes
        )
        raw_max_cost = getattr(args, "max_cost_usd", None)
        if raw_max_cost is not None:
            if isinstance(raw_max_cost, bool) or float(raw_max_cost) <= 0.0:
                raise ActuatorRefusal(
                    f"--max-cost-usd must be a positive USD amount, got {raw_max_cost!r}. Nothing was written."
                )
            document.setdefault("budget", {})["max_cost_usd"] = float(raw_max_cost)
            comments.append(
                f"budget.max_cost_usd={float(raw_max_cost):g}: hard USD spend cap (--max-cost-usd)"
            )
        raw_gpu_hourly = getattr(args, "gpu_hourly_usd", None)
        if raw_gpu_hourly is not None:
            if isinstance(raw_gpu_hourly, bool) or float(raw_gpu_hourly) <= 0.0:
                raise ActuatorRefusal(
                    f"--gpu-hourly-usd must be a positive USD/hr rate, got {raw_gpu_hourly!r}. Nothing was written."
                )
            document.setdefault("budget", {})["gpu_hourly_usd"] = float(raw_gpu_hourly)
            comments.append(
                f"budget.gpu_hourly_usd={float(raw_gpu_hourly):g}: hourly GPU compute rate (--gpu-hourly-usd)"
            )
        raw_lr_mode = (
            typed.get("training.lr_mode")
            or getattr(args, "lr_mode", None)
            or (document.get("training") or {}).get("lr_mode")
        )
        if raw_lr_mode is not None:
            norm_lr_mode = str(raw_lr_mode).strip().lower()
            if norm_lr_mode not in ("fixed", "auto"):
                raise ActuatorRefusal(
                    f"--lr-mode must be 'fixed' or 'auto', got {raw_lr_mode!r}. Nothing was written."
                )
            if norm_lr_mode == "auto":
                from actuator.recipes.plan import compute_auto_lr, default_reference_batch

                _put(document, "training.lr_mode", "auto")
                if not any(c.startswith("training.lr_mode=") for c in comments):
                    comments.append(
                        "training.lr_mode=auto: opt-in automatic learning-rate scaling (--lr-mode auto)"
                    )
                if "training.learning_rate" not in typed:
                    tr_doc = document.get("training") or {}
                    lr_defaults = training_defaults(
                        kind, lora=document.get("lora") is not None, on_policy=on_policy
                    )
                    per_dev_bs = int(
                        tr_doc.get("per_device_train_batch_size")
                        or lr_defaults["training.per_device_train_batch_size"][0]
                    )
                    grad_acc = int(
                        tr_doc.get("gradient_accumulation_steps")
                        or lr_defaults["training.gradient_accumulation_steps"][0]
                    )
                    eff_batch = max(1, per_dev_bs * grad_acc * max(1, int(processes)))
                    ref_batch = default_reference_batch(
                        kind,
                        lora=document.get("lora") is not None,
                        on_policy=on_policy,
                    )
                    auto_lr = compute_auto_lr(
                        kind,
                        eff_batch,
                        lora=document.get("lora") is not None,
                        on_policy=on_policy,
                        reference_batch=ref_batch,
                    )
                    _put(document, "training.learning_rate", auto_lr)
                    comments[:] = [
                        c for c in comments if not c.startswith("training.learning_rate=")
                    ]
                    comments.append(
                        f"training.learning_rate={auto_lr:g}: auto-scaled via "
                        f"sqrt(effective_batch={eff_batch} / {ref_batch}) "
                        f"(--lr-mode auto)"
                    )
        if apple and engine != "mlx" and mps is not False:
            mps_dtype = "bfloat16" if kind == "es" else "float32"
            for key, value in (("training.device", "mps"), ("training.dtype", mps_dtype)):
                if key not in typed:
                    _put(document, key, value)
            comments.append(
                f"training.device=mps, training.dtype={mps_dtype}: this Mac's GPU"
                + ("" if mps else ", if it is available (torch is not installed here to ask)")
                + (
                    "; bfloat16 keeps forward-only ES weights compact in unified memory"
                    if kind == "es"
                    else "; float32 without autocast is the precision MPS reproduces at a fixed seed"
                )
            )
        elif engine != "mlx":
            comments.append(
                "the device: CUDA when present, else the CPU, unless training.device declares "
                "one (with training.dtype)"
                + ("; torch cannot use this Mac's GPU here" if apple else "")
                + (
                    "; on the CPU the model loads, trains and is judged in float32 with no "
                    "autocast unless training.dtype declares another, since PyTorch computes "
                    "bfloat16 several times slower on this processor"
                    if no_cuda is not None and not hardware.processor_bfloat16()
                    else ""
                )
            )
        if kind == "sft" and "training.assistant_only_loss" not in typed:
            comments.append(
                "training.assistant_only_loss: undeclared: off, since "
                + _VISION_WHY.format("assistant-only loss")
                + "; the receipt records it"
                if images
                else "training.assistant_only_loss: undeclared: the mlx engine trains on the "
                "answer only (mlx-lm's mask_prompt, the last turn of a conversation); the receipt "
                "records it"
                if engine == "mlx"
                else "training.assistant_only_loss: undeclared: trains on the assistant's turns "
                "only wherever TRL supports it; the receipt records it"
            )
        if rows is not None and rows.shape in (
            "prompt-completion",
            "preference",
            "unpaired-preference",
            "prompt-only",
        ) and not images:
            comments.append(
                "your text prompts and answers train and are judged as chat turns through the "
                "model's chat template, the form chat and every export ask it in; a model with no "
                "chat template, or a file whose prompts were mostly written with its chat markup, "
                "trains them as written"
            )
        if kind in ("sft", "distill", "dpo", "kto", "orpo", "simpo", "reward") and not on_policy:
            if "training.enable_thinking" not in typed:
                comments.append(
                    "training.enable_thinking: undeclared: where the model's chat template can "
                    "turn thinking on and off and no answer in your data holds reasoning, the run "
                    "is judged and chats with thinking off, so both models answer directly, and "
                    "trains with thinking off too, on exactly what it is judged on; where the "
                    "template's default writes that same text (Qwen3's), it trains at the default, "
                    "on each whole answer as the template writes it, its empty thinking block "
                    "included, so the model answers directly however it is asked; otherwise the "
                    "template's own default; the receipt records it"
                )
            comments.append(
                "the verdict's checked replies: greedy (the most likely next token each time), "
                "the same for both models, up to each model's own longest reply (at least 1024 "
                "tokens)"
            )
        if "training" in document:  # the schema's order, whatever order the keys arrived in
            order = list(TrainingSettings.model_fields)
            document["training"] = dict(
                sorted(document["training"].items(), key=lambda item: order.index(item[0]))
            )
        document["report"] = str(out)
        return document, comments, split_, warned

    model_notes: list[str] = []
    if args.model:
        model = _model("model", args.model, model_notes, unpinned)
        gguf_arg = typed.get("gguf_file") or getattr(args, "gguf_file", None)
        full_flag = "--full-finetuning" if full else (f"--optim {custom_opt.name}" if actgra_full else "--full-finetuning")
        if (full or actgra_full) and is_gguf_source(model, gguf_arg):
            raise ActuatorRefusal(
                f"{full_flag} trains every weight of the model, and {args.model} is a packed "
                f"GGUF model where only a LoRA adapter trains. Leave out {full_flag} to train "
                "a LoRA adapter on it, or train a 16-bit HF checkpoint. Nothing was written."
            )
        if (full or actgra_full or (kind == "es" and not use_lora)) and _stored_in_4bit(model, gguf_file=gguf_arg):  # before the run's own check, in the switch's words
            if kind == "es" and not (full or actgra_full):
                raise ActuatorRefusal(
                    f"Full-parameter ES cannot perturb 4-bit quantized weights in place, and "
                    f"{args.model} is stored in 4 bits. Pass --es-lora to run LoRA ES on it, or "
                    f"train the model's 16-bit original. Nothing was written."
                )
            raise ActuatorRefusal(
                f"{full_flag} trains every weight of the model, and {args.model} is stored "
                f"in 4 bits, where only a LoRA adapter trains. Leave out {full_flag} to "
                f"train an adapter on it, or train the model's 16-bit original. Nothing was "
                f"written."
            )
    else:
        if kind in ("decision", "router"):
            model = "Qwen/Qwen3-0.6B"
            why = f"lightweight model-agnostic default backbone for {kind} specialist heads"
            entry = None
        else:
            entry, why = hardware.default_model(
                machine, None, processes=gpus, strict_eval=strict_eval
            )
            if entry is None:
                raise ActuatorRefusal(f"No --model given, and {why}. Nothing was written.")
            model = _spec(entry)
    document, comments, split_, warned = assemble(model, None, fit=bool(args.model))
    if not args.model and kind not in ("decision", "router"):
        training = document.get("training", {})
        keep = (
            kind == "grpo"
            and bool(composed.get("training.use_vllm", (False,))[0])
            and not {"training.use_vllm", "training.vllm_mode"} & set(typed)
            and not training.get("use_vllm")
            and vllm_unavailable() is None
            and not (
                document.get("quantization") == "nf4"
                and hardware.vllm_4bit_unavailable(server=False)
            )
        )
        picking = {**document, "training": {**training, "use_vllm": True}} if keep else document
        entry, why = hardware.default_model(
            machine, picking, processes=gpus, strict_eval=strict_eval
        )
        assert entry is not None
        model = _spec(entry)
        document, comments, split_, warned = assemble(model, None)
        if keep and document.get("training", {}).get("use_vllm"):
            why = f"{why}; {_GRPO_VLLM_WHY}"
        model_notes.append(f"model={model}: no --model given; {why}")

    folder = train_rows.parent
    source = " + ".join(
        str(local.resolve()) if local is not None else spec
        for spec, local in zip(data, locals_, strict=True)
    )

    def written(split_: tuple, evals: list[str]) -> dict[str, Any]:
        mixed, parts, record, fractions = split_
        embed_group_by = (
            "query"
            if kind in ("embed", "rerank")
            and mixed.rows
            and all(
                isinstance(r, Mapping) and str(r.get("query") or "").strip()
                for r in mixed.rows
            )
            else None
        )
        return write_split(
            mixed, parts, folder, source=source, seed=seed, fractions=fractions,
            evals=evals, columns=columns, mix=record, system_prompt=system_prompt,
            group_by=embed_group_by,
        )

    record: dict[str, Any] | None = None
    result_dataset_path = (
        Path(document["transform"]["dataset"])
        if document["transform"].get("dataset")
        else folder / "train.jsonl"
    )
    if not dry_run:
        if (
            not skip_split
            and document.get("training", {}).get("engine") == "mlx"
            and "training.engine" not in typed
            and kind != "es"
        ):
            written(split_, [])
            why = _mlx_refusal(document, folder / "train.jsonl", out / RECIPE_FILENAME)
            if why:
                document, comments, split_, warned = assemble(model, ("mlx", why))
        if sources and (not skip_split or document["transform"].get("dataset") == str(train_rows.resolve())):
            eval_checks = [eval_spec] if (eval_mode != "none" and not skip_split) else []
            record = written(split_, eval_checks)
            if eval_checks:
                _refuse_overlap(record, split_, sources, raw_data, eval_spec)
            if tasks and managed_env is None:
                document["transform"]["environment"] = record["source"]["path"]
            result_dataset_path = folder / "train.jsonl"
    elif len(sources) > 1:
        # Several datasets are mixed into one split, which the recipe names: a dry run writes it
        # into its own scratch folder (``OUT`` is that folder there), so the recipe it checks
        # names rows that exist, as the run's does.
        record = written(split_, [])
        result_dataset_path = folder / "train.jsonl"

    if split_advisory:
        head.append(f"eval_mode={eval_mode}: {split_advisory}")
        warned.append((split_advisory, plain_advisory or split_advisory))
    if args.goal == "auto" and managed_env is None:
        head.append(f"transform.kind={kind}: inferred from {rows.shape} data ({_RULE})")
    if managed_env is not None:
        head.append(f"transform.environment={managed_env}: interactive RL rollout environment")
    elif tasks:
        head.append(
            f"transform.environment={document['transform']['environment']}: container task set"
        )
    if eval_mode == "none":
        head.append("eval_mode=none: evaluation skipped; training uses 100% of rows")
    elif not skip_split:
        head.append(_gate_comment(eval_spec, tasks=tasks))
    if judge:
        head.append(f"judge={judge}: blind position-swapped pairwise LLM judge on unseen examples")
    data_unpinned: list[Note] = []
    if sources:
        head += _data_comments(
            data, locals_, sources, unused, args, train_rows.parent, split_, data_unpinned,
            tasks=record["source"]["path"] if (tasks and record is not None) else None,
            eval_spec=eval_spec,
            dry_run=dry_run,
            skip_split=skip_split,
        )
    if notices is not None:
        notices += [*data_unpinned, *unpinned, *warned]
    if split_counts is not None and sources:
        split_counts.update({part: len(rows_in) for part, rows_in in split_[1].items()})
    args.gpus = _processes(document, gpus, typed=typed)
    all_comments = model_notes + head + comments
    # Training the model in a harness is judged like the catalog's recipe for it: tasks held
    # back before training, both models scored on them, one paired verdict. --no-eval keeps the
    # one-stage run, which holds nothing back.
    if wants_harness_pipeline or (eff_harness is not None and eval_mode != "none"):
        assert eff_harness is not None
        pipeline_doc, pipe_comments = _synthesize_harness_pipeline(
            document,
            dataset_spec=managed_env
            or str(document["transform"].get("environment") or document["transform"].get("dataset") or shown),
            harness=eff_harness,
            coopt=eff_coopt,
            harness_opt=eff_harness_opt,
            guard=eff_guard,
            efficiency_shaping=eff_efficiency_shaping,
            reflection_model=eff_reflection_model,
            reflection_api_base=eff_reflection_api_base,
            out=out,
        )
        return pipeline_doc, all_comments + pipe_comments, result_dataset_path
    return document, all_comments, result_dataset_path


_KEY = re.compile(r"[A-Za-z_][\w.]*")


def settings(document: Mapping[str, Any], lines: Sequence[str]) -> list[dict[str, Any]]:
    """Every recipe key ``document`` holds, in its order, with the reason ``train`` wrote for it,
    ``[{"key", "value", "why"}]``: read from the comment lines :func:`render_recipe` writes
    (``compile_train``'s), so the field and the comment cannot differ. A line gives a key its
    reason in either of the two forms ``train`` writes: ``KEY=VALUE: why``, or several such pairs
    before the reason (``training.device=mps, training.dtype=float32: ...``), each VALUE as the
    document holds it; or ``KEY: why`` (``transform.dataset: ...``) for a key no such pair
    explains. A line about a key the document does not hold (``not written``, ``undeclared``)
    gives none, and of two pairs naming one key the later stands, as in ``train``'s own edits.
    A key is a top-level one, or a section's (``training.optim``), or a whole section where a
    line names it (``named_recipes``); ``why`` is ``None`` for one no line gives a reason
    (``report``, the run directory)."""
    flat: dict[str, Any] = {}
    for top, value in document.items():
        flat[top] = value
        if isinstance(value, Mapping):
            flat.update({f"{top}.{key}": item for key, item in value.items()})
    reasons: dict[str, tuple[str, bool]] = {}  # key -> (why, given as KEY=VALUE), first named first
    for line in lines:
        keys, at = [], 0
        while (found := _KEY.match(line, at)) and found.group() in flat:
            key = found.group()
            given = f"{key}={flat[key]}"
            if not line.startswith(given, at):
                break
            keys.append(key)
            at += len(given)
            if not line.startswith(", ", at):
                break
            at += 2
        if keys and line.startswith(": ", at):
            reasons.update(dict.fromkeys(keys, (line[at + 2 :], True)))
        elif (found := _KEY.match(line)) and found.group() in flat:
            key = found.group()
            if line.startswith(f"{key}: ") and not reasons.get(key, ("", False))[1]:
                reasons[key] = (line[len(key) + 2 :], False)
    listed: list[str] = []
    for top, value in document.items():
        whole = top in reasons or not isinstance(value, Mapping)
        listed += [top] if whole else [f"{top}.{key}" for key in value]
    return [
        {"key": key, "value": flat[key], "why": reasons.get(key, (None, False))[0]}
        for key in listed
    ]


def render_recipe(
    document: dict[str, Any],
    lines: list[str],
    *,
    path: Path,
    written: bool = True,
    split: bool = False,
) -> str:
    """The recipe as YAML after a header and one comment per default. ``split``: the data
    step split and checked the rows before the recipe was written (``compile_train`` does, on a
    dry run too, into the folder the recipe names)."""
    preserve_list = document.get("preserve") or []
    gate = str(preserve_list[0].get("probe", "")) if preserve_list else ""
    check = (
        "the unseen part held back as the test"
        if gate == DEFAULT_EVAL
        else f"its training rows checked against {gate}'s test items (a pack's prompts; an "
        f"lm-eval task's text it declares for decontamination, else its prompt), an item more "
        f"than half covered by runs of 8 words from one training prompt stopping the run (Tulu "
        f"3's check)"
    )
    dry = (
        f"the data was split into {path.parent / 'data'}, {check}, and nothing else was written "
        f"or trained. Saved to a file, this recipe trains on that split with `actuator run "
        f"<the file>`; `actuator train` again needs another --out, since {path.parent} now holds "
        f"the split"
        if split
        else f"nothing was written or trained. Without --dry-run, this recipe is written to "
        f"{path} and run"
    )
    intro = (
        f"Written by `actuator train`. `actuator run {path} --out <a new directory>` runs "
        f"exactly this recipe again."
        if written
        else f"A dry run of `actuator train`: {dry}."
    )
    wrap = {"break_long_words": False, "break_on_hyphens": False}
    head = [
        *textwrap.wrap(intro, 88, initial_indent="# ", subsequent_indent="# ", **wrap),
        "#",
        "# Every value train chose or you typed, and why. Each is an ordinary recipe key: edit",
        "# it, or delete a toggle's line to switch it off, and run this file again.",
    ]
    for line in lines:
        head += textwrap.wrap(line, 88, initial_indent="#   ", subsequent_indent="#     ", **wrap)
    return "\n".join(head) + "\n\n" + yaml.safe_dump(document, sort_keys=False)


def _engine(
    kind: str,
    typed: dict[str, Any],
    comments: list[str],
    warned: list[Note],
    *,
    apple: bool,
    no_cuda: str | None,
    trl_rows: str | None = None,
    mac_lacks: Sequence[tuple[str, str, str, str]] = (),
) -> str | None:
    """The ``training.engine`` train writes for this machine and method, with its reason:
    ``mlx`` on Apple Silicon for the methods it trains (:data:`ENGINE_KINDS`), where it runs,
    the rows are ones it reads (``trl_rows``: why they are not, a container task set's or rows
    with images) and the typed keys ask for nothing it lacks; ``actuator`` on an NVIDIA GPU for
    every method
    (:data:`_ACTUATOR_WHY`), on one GPU or several, whether the launch holds the whole model on
    each GPU (DDP) or shares it (FSDP2, where the fast path's parts stand aside and say so);
    otherwise none, which is TRL, the reference. ``unsloth`` is never train's choice: it is
    written only where the user typed it. The mlx engine's own check of the document follows in
    :func:`compile_train`.

    ``warned`` receives the short account's sentence (``compile_train``'s ``notices``) where TRL
    is written on Apple Silicon in place of the mlx engine because of keys the user typed or
    mlx-lm not installed. A method the mlx engine does not train has no sentence (TRL is this
    Mac's engine for it), nor a typed ``quantization: nf4``, which nothing trains on a Mac: the
    appliance's ``refuse_unavailable`` refuses it (CUDA only) before ``actuator train`` prints its
    account. The ``nf4`` the named recipe ``low-memory`` composes does not keep the mlx engine
    out: on that engine the recipe is the engine's own levers (``memory.MLX_LOW``, written in
    :func:`compile_train`)."""
    key = "training.engine"
    quantized = typed.get("quantization")
    if apple:
        if kind not in ENGINE_KINDS["mlx"][0]:
            return None
        if trl_rows:
            comments.append(f"{key}: not mlx: {trl_rows}")
            return None
        if quantized == "nf4":
            comments.append(
                f"{key}: not mlx: quantization: nf4 holds the base in bitsandbytes' 4 bits, and "
                f"the mlx engine holds it in mlx-lm's (quantization: affine4)"
            )
            return None
        if mac_lacks:  # a requested check is made, never dropped: the engine that makes it
            from actuator.adapters.mlx import joined

            shown = joined([f"{what} ({flag})" for what, flag, _, _ in mac_lacks], "or")
            flags = joined(list(dict.fromkeys(name for _, _, _, name in mac_lacks)), "and")
            said = list(dict.fromkeys(what for what, _, _, _ in mac_lacks))
            comments.append(f"{key}=trl: the mlx engine (mlx-lm's own loop) cannot {shown}")
            warned.append(
                (
                    f"{_OFF_MLX}mlx-lm cannot {shown}; leave out {flags} to train with mlx-lm",
                    (
                        f"This run trains with the general engine instead of the Mac engine, "
                        f"because the Mac engine cannot {joined(said, 'or')}; turn "
                        f"{'them' if len(said) > 1 else 'it'} off to train with the Mac engine."
                    ),
                )
            )
            return "trl"
        # What the schema refuses beside engine: mlx (ApplianceRecipe._engine_is_meaningful), as
        # typed: so train's own pick builds on TRL instead, as it does where the mlx engine
        # refuses the written document; a typed --engine mlx never reaches here and is refused
        # as written.
        trl_only = [
            named.flag(name)
            for name, value in typed.items()
            if (
                name.removeprefix("training.")
                in (*MLX_HARD_UNSUPPORTED, "qat_warmup_steps", "fp8_training", "vram_limit_gb")
                and value not in (False, None, 0)
            )
            or (name == "training.offload_layers" and offload_layers_active(value))
            or (name == "training.cpu_offload_activations" and value is True)
            or (name == "training.engram_offload" and value not in (None, "none"))
            or (name == "training.vllm_weight_sharing" and vllm_weight_sharing_active(value))
            or (name == "training.optim" and is_custom_optimizer(value))
            or (name in ("training.actgra_rank", "training.actgra_remainder_bits") and value is not None)
            or (name == "training.gguf_packed" and value is True)
            or (name == "gguf_file" and bool(value))
            or (name in ("trainer_args", "lora_args", "model_args") and value)
            or (name == "lora.targets" and value not in (None, "all-linear"))
        ]
        if trl_only:
            comments.append(
                f"{key}: not mlx: you typed {', '.join(trl_only)}, which the mlx engine (mlx-lm's "
                f"own loop) has no counterpart for"
            )
            warned.append(
                (
                    (
                        f"{_OFF_MLX}you typed {', '.join(trl_only)}, which mlx-lm has no counterpart "
                        f"for; leave {'them' if len(trl_only) > 1 else 'it'} out to train with mlx-lm"
                    ),
                    (
                        "This run trains with the general engine instead of the Mac engine, because "
                        "some of its settings have no counterpart there; leave them at their defaults "
                        "to train with the Mac engine."
                    ),
                )
            )
            return None
        from actuator.adapters.mlx import mlx_unavailable

        why = mlx_unavailable()
        if why:  # on Apple Silicon (`apple`), the one reason it gives is mlx-lm not installed
            comments.append(f"{key}: not mlx: {why}")
            warned.append(
                (
                    (
                        f"{_OFF_MLX}mlx-lm is not installed here; {install_command('mlx')} "
                        f"installs it"
                    ),
                    (
                        "This run trains with the general engine instead of the Mac engine, which is "
                        "not installed on this Mac."
                    ),
                )
            )
            return None
        comments.append(f"{key}=mlx: {_MLX_WHY}")
        return "mlx"
    if no_cuda is not None:
        return None
    comments.append(f"{key}=actuator: {_ACTUATOR_WHY}")
    return "actuator"


def _mlx_refusal(document: dict[str, Any], split: Path, source: Path) -> str | None:
    """Why the mlx engine ``train`` chose refuses the document it is about to write, asked of the
    engine itself (``mlx_unavailable(recipe)``) with the written split as its dataset; ``None``
    when it takes it. The machine was asked first, so the engine's module imports here."""
    checked = {**document, "transform": {**document["transform"], "dataset": str(split)}}
    recipe = parse_recipe(checked, source=str(source))
    from actuator.adapters.mlx import mlx_unavailable

    return mlx_unavailable(recipe)


def _put_named(
    document: dict[str, Any],
    comments: list[str],
    composed: dict[str, tuple[Any, str]],
    names: list[str],
    typed: dict[str, Any],
    kind: str,
    engine: str | None,
    available: dict[str, Callable[[], str | None]],
    warned: list[Note],
    *,
    images: bool = False,
) -> None:
    """The named recipes (``--recipe NAME``, or ``--NAME``; one length, then the others, a
    later one's key replacing an earlier one's), then the keys the user typed, each written as
    an ordinary recipe key with its comment; the composition is recorded as ``named_recipes``.
    A named recipe's key is written only where the method takes it, and its levers only
    where they run here, each asked through ``available`` on the document's engine (Liger for
    this model, padding-free batching where its attention runs, the CUDA allocator setting where
    there is CUDA, vLLM where it imports; no CUDA-only lever beside a typed ``--device`` other
    than cuda): each dropped alone, and the comment says why. A typed
    ``--vllm-mode`` asks for vLLM, so the composed
    ``use_vllm`` is kept beside it whatever the machine (vLLM's own check then names what is
    missing). Beside the unsloth engine Liger is not written (the engine patches the same layers
    with its own kernels); on the mlx engine ``select_best`` is not (mlx-lm's loop keeps its
    last adapter). A typed key is written as typed, except an explicit off for a key the method
    does not take, which is what happens anyway (a comment), and a typed null, which leaves the
    key out so its default applies (a written null is a value the schema may refuse). Where
    padding-free batching is written without packing on an engine other than actuator, train's
    default ``training.max_length`` is not (TRL's route applies none and the schema refuses a
    declared one), and its comment says why; a typed ``--max-length`` is written, and refused
    there. Whether the written levers can run here is the appliance's ``refuse_unavailable``,
    which ``actuator train`` calls before it runs the recipe. For DPO and GRPO on every engine
    but unsloth, and DPO on unsloth, Liger is the method's own default
    (:data:`_CHUNKED_LOGPS_WHY`), written where it runs here unless typed, in place of a named
    recipe's, and only for a dense family on :data:`DENSE_UNSCALED_MODEL_TYPES`
    (:func:`_not_dense_unscaled`; TRL's default, off, for every other). For SFT on the actuator
    engine, padding-free batching (:data:`_PADDING_FREE_WHY`, the length kept) and Liger
    (:data:`_SFT_LIGER_WHY`) are the engine's own defaults, written the same way; there a typed
    ``model_args.attn_implementation`` writes ``engine_args.fast_attention: false`` unless that
    part is typed, so the model loads with the attention typed. On rows with ``images``, none of
    :data:`_VISION_REFUSED` is written by the engine's defaults or a named recipe, each with its
    comment; a typed one is written as typed, and the run refuses it before the model loads.
    ``warned`` receives the short account's sentence where rows are left uncut
    (``compile_train``'s ``notices``)."""
    liger = "training.use_liger_kernel"
    why = _CHUNKED_LOGPS_WHY.get(kind) if kind == "dpo" or engine != "unsloth" else None
    if why and liger not in typed:
        composed.pop(liger, None)  # the method's own rule, which a named recipe's repeats
        why_not = available[liger]()
        why_not = f"Liger cannot run here: {why_not}" if why_not else _not_dense_unscaled(
            str(document["model"])
        )
        if why_not:
            comments.append(f"{liger}: not written: {why_not}")
        else:
            _put(document, liger, True)
            comments.append(f"{liger}=True: {why}")
    if engine == "actuator" and kind == "sft":  # the engine's own defaults for SFT
        for key, lever, why_on in (
            ("training.padding_free", "padding-free batching", _PADDING_FREE_WHY),
            (liger, "Liger", _SFT_LIGER_WHY),
        ):
            if key in typed:
                continue
            composed.pop(key, None)  # the engine's own rule, which a named recipe's repeats
            if images and key in _VISION_REFUSED:
                comments.append(
                    f"{key}: not written: the actuator engine's default for SFT, but "
                    f"{_VISION_WHY.format(lever)}"
                )
                continue
            why_not = available[key]()
            if why_not:
                comments.append(f"{key}: not written: {lever} cannot run here: {why_not}")
            else:
                _put(document, key, True)
                comments.append(f"{key}=True: {why_on}")
    if images:  # what a named recipe sets that rows with images cannot train with
        for key, lever in _VISION_REFUSED.items():
            if key not in typed and composed.get(key, (False,))[0]:
                comments.append(
                    f"{key}: not written: named recipe {composed.pop(key)[1]} sets it, but "
                    f"{_VISION_WHY.format(lever)}"
                )
    if engine == "unsloth" and composed.pop("training.use_liger_kernel", None):
        comments.append(
            "training.use_liger_kernel: not written: the unsloth engine patches the same layers "
            "with its own kernels"
        )
    if engine == "mlx" and composed.pop("training.select_best", None):
        comments.append(
            "training.select_best: not written: the mlx engine trains with mlx-lm's own loop, "
            "which keeps its last adapter rather than the best on the development rows"
        )
    for key, lever in (
        ("training.use_liger_kernel", "Liger"),
        ("training.padding_free", "padding-free batching"),
        ("training.expandable_segments", "the CUDA allocator's expandable segments"),
        ("training.use_vllm", "vLLM generation"),
    ):
        taken = _not_taken_by(document, kind, engine, key) is None
        asked = key == "training.use_vllm" and (
            "training.vllm_mode" in typed
            or vllm_weight_sharing_active(typed.get("training.vllm_weight_sharing"))
        )
        if composed.get(key, (False,))[0] and key not in typed and taken and not asked:
            why_not = available[key]()
            if why_not:
                composed.pop(key)
                comments.append(f"{key}: not written: {lever} cannot run here: {why_not}")
    for key, (value, name) in composed.items():
        if key in typed:
            continue
        refuser = _not_taken_by(document, kind, engine, key, value)
        if refuser:
            comments.append(
                f"{key}: not written: named recipe {name} sets it where the method takes it; "
                f"{refuser} does not"
            )
            continue
        _put(document, key, value)
        comments.append(f"{key}={value}: named recipe {name}: {named.summary(key)}")
    for key, value in typed.items():
        if value is None:  # null: the key is left out, so its default applies (never a null value)
            comments.append(f"{key}: not written: {_as_typed(key, value)} leaves it out")
            continue
        off = value is False
        refuser = _not_taken_by(document, kind, engine, key, value)
        if off and refuser:
            comments.append(
                f"{key}: not written: {_as_typed(key, value)} switches off what {refuser} does "
                f"not take"
            )
            continue
        _put(document, key, value)
        reason = "switched off" if off else named.summary(key)
        comments.append(f"{key}={value}: {_as_typed(key, value)}: {reason}")
    if (
        vllm_weight_sharing_active(typed.get("training.vllm_weight_sharing"))
        and "training.use_vllm" not in typed
        and not document.get("training", {}).get("use_vllm")
        and _not_taken_by(document, kind, engine, "training.use_vllm", True) is None
    ):
        _put(document, "training.use_vllm", True)
        comments.append(
            f"training.use_vllm=True: enabled by --vllm-weight-sharing "
            f"{typed['training.vllm_weight_sharing']}"
        )
    if (
        typed.get("training.vllm_mode") == "sequential"
        and "training.use_vllm" not in typed
        and not document.get("training", {}).get("use_vllm")
        and _not_taken_by(document, kind, engine, "training.use_vllm", True) is None
    ):
        _put(document, "training.use_vllm", True)
        comments.append("training.use_vllm=True: enabled by --vllm-mode sequential")
    engine_args = document.get("engine_args", {})
    if (
        engine == "actuator"
        and "attn_implementation" in document.get("model_args", {})
        and "fast_attention" not in engine_args
    ):  # a new mapping: the typed one is also the record of what was typed
        document["engine_args"] = {**engine_args, "fast_attention": False}
        comments.append(
            "engine_args.fast_attention=False: you typed model_args.attn_implementation, the "
            "attention the model loads with, and this engine takes a typed attention only with "
            "Actuator's attention function switched off, so the model loads with the one you typed"
        )
    training, length = document.get("training", {}), "training.max_length"
    if (
        engine != "actuator"  # which truncates every row to the length first, so keeps it
        and training.get("padding_free")
        and not training.get("packing")
        and length not in typed
    ):
        default = training.pop("max_length", None)  # the schema refuses it beside the route
        comments[:] = [c for c in comments if not c.startswith(f"{length}={default}: default")]
        comments.append(
            f"{length}: not written: training.padding_free without packing runs TRL's own "
            f"route, which applies no length (TRL 1.14.2 sft_trainer.py:1669-1684), and a "
            f"declared one is refused beside it; rows longer than the model's context are yours "
            f"to truncate (--packing keeps a length; --no-padding-free writes the default)"
        )
        warned.append(
            (
                (
                    f"rows are not cut to a length (padding-free batching without packing on the "
                    f"{engine or 'trl'} engine), so shorten any row longer than the model can read; "
                    f"--packing or --no-padding-free keeps a length"
                ),
                (
                    "Examples are not cut to a length with these settings, so shorten any example "
                    "longer than the model can read."
                ),
            )
        )
    document["named_recipes"] = {"names": names, "overrides": typed}
    overrides = ", ".join(f"{key}={value}" for key, value in typed.items()) or "none"
    comments.append(
        f"named_recipes: {', '.join(names)}, applied in this order (`actuator recipes` lists "
        f"them), then the keys you typed ({overrides}). "
        + " ".join(f"{name}: {named.about(name)}" for name in names)
    )


def _not_dense_unscaled(model: str) -> str | None:
    """Why ``train`` keeps TRL's default (Liger off) for DPO and GRPO on ``model``: its family's
    key, the model type of its text decoder, is not one of :data:`DENSE_UNSCALED_MODEL_TYPES`, or
    its ``config.json`` cannot be read; ``None`` for a listed type. The key is the one the readers
    holding a loaded model use (``fastpath.families.family``: ``get_text_config().model_type``),
    read here from ``config.json`` as its ``text_config`` section's type, else the config's own;
    the two agree for every family on the list and in the engine's table. transformers also
    looks for a ``decoder``, ``generator`` or ``text_encoder`` section (5.15
    ``configuration_utils.py:1322-1325``); a config with one reads here as its own top-level
    type, which is on no list, so ``train`` keeps TRL's default for it."""
    from actuator.recipes import memory

    try:
        config = memory.read_config(model)
    except memory.Unavailable as why:
        return f"TRL's default (off): {model}'s config.json could not be read ({why})"
    text = config.get("text_config", config)
    family = text.get("model_type") if isinstance(text, dict) else None
    if family in DENSE_UNSCALED_MODEL_TYPES:
        return None
    return (
        f"TRL's default (off): {model}'s text model type is {family!r}, which is not "
        f"on the list of dense families whose chunked log-probabilities are the model's own "
        f"logits ({', '.join(sorted(DENSE_UNSCALED_MODEL_TYPES))}; a Mixture-of-Experts model "
        f"or one that scales its logits after the head is not)"
    )


def _fit_vllm(
    document: dict[str, Any], comments: list[str], typed: dict[str, Any], machine: Any, gpus: int
) -> None:
    """A named recipe's ``training.use_vllm`` kept only where vLLM's copy of the model fits the
    share of the GPU its engine gives vLLM (:func:`actuator.recipes.hardware.vllm_fits`);
    typed, or asked for by a typed ``--vllm-mode``, it is written as typed."""
    training = document.get("training", {})
    if (
        not training.get("use_vllm")
        or {"training.use_vllm", "training.vllm_mode"} & set(typed)
        or typed.get("training.vllm_weight_sharing") in ("shared", "sleep")
    ):
        return
    why_not = hardware.vllm_fits(machine, document, processes=gpus)
    if why_not:
        _leave_out_vllm(document, comments, why_not)


def _leave_out_vllm(document: dict[str, Any], comments: list[str], why: str) -> None:
    """``training.use_vllm`` taken out of ``document``, its comment saying ``why``."""
    document["training"].pop("use_vllm")
    comments[:] = [c for c in comments if not c.startswith("training.use_vllm=")]
    comments.append(f"training.use_vllm: not written: {why}")


def _fit_two_gpus(
    document: dict[str, Any],
    comments: list[str],
    typed: dict[str, Any],
    machine: Any,
    gpus: int,
    *,
    kind: str,
    engine: str | None,
    offload: bool,
    out: Path,
    strict_eval: bool = False,
) -> None:
    """Under ``--gpus 2`` on GRPO with vLLM and no ``--vllm-mode`` typed,
    ``training.vllm_mode: async`` (:data:`_ASYNC_WHY`), the fastest of the three ways two GPUs
    train it as measured, where the run takes it: one training process on the first GPU,
    vLLM's server on the second. That one process trains the rows per optimizer step the two
    would (per-device batch × accumulation × processes, accelerate's effective batch, the rows the
    modes were measured at), by ``gpus`` times the accumulation: the per-device batch, and with it
    the memory per GPU, stays, and so do the steps a pass and the learning rate's meaning.
    Not on the unsloth engine (it generates inside its training process), beside a container task
    set, with ``trainer_args.vllm_importance_sampling_correction`` off or a ``trainer_args.loss_type``
    async does not run (the schema refuses all three), under ``--fsdp-offload``, beside a typed
    ``--gradient-accumulation-steps`` (kept as typed, it is the two processes' rows), nor where one
    process cannot train what the two would (:func:`_one_process`). There TRL's default (colocate on
    both) stays, and a comment says why. It reads the document as :func:`_fit_memory` does, before
    the batch is fitted; vLLM's copy of the model, which :func:`_fit_vllm` found fits the colocated
    share of a training GPU, fits the server's larger share of the second."""
    training = document.get("training", {})
    if kind != "grpo" or gpus != 2 or not training.get("use_vllm") or "training.vllm_mode" in typed:
        return
    trainer_args = document.get("trainer_args") or {}
    correction = trainer_args.get("vllm_importance_sampling_correction")
    loss_type = trainer_args.get("loss_type")
    loss_problem = async_loss_problem(loss_type) if "loss_type" in trainer_args else None
    steps_key = "training.gradient_accumulation_steps"
    accumulation = int(training.get("gradient_accumulation_steps") or 1) * gpus
    env_spec = document["transform"].get("environment")
    why_not = (
        "the unsloth engine generates with vLLM inside its training process"
        if engine == "unsloth"
        else "a container task set's episodes are played as each batch is generated"
        if isinstance(env_spec, str)
        and env_spec.startswith(HARBOR)
        and not document["transform"].get("harness")
        else "trainer_args.vllm_importance_sampling_correction is off, which async needs"
        if correction is not None and not correction
        else f"trainer_args.loss_type is {loss_type!r}, which async does not run"
        if loss_problem is not None
        else "--fsdp-offload shares the model between the GPUs"
        if offload
        else f"--gradient-accumulation-steps {typed[steps_key]} sets the rows per optimizer step "
        f"of {gpus} training processes, which one would train only by changing it"
        if steps_key in typed
        else _one_process(document, machine, gpus, out, accumulation, strict_eval=strict_eval)
    )
    if why_not:
        comments.append(
            f"training.vllm_mode: not written: TRL's default, colocate, with vLLM in each of "
            f"the two training processes, since async trains in one and {why_not}"
        )
        return
    training["vllm_mode"] = "async"
    before, training["gradient_accumulation_steps"] = accumulation // gpus, accumulation
    comments[:] = [c for c in comments if not c.startswith(f"{steps_key}=")]
    comments.append(f"training.vllm_mode=async: {_ASYNC_WHY}")
    comments.append(
        f"{steps_key}={accumulation}: {gpus} times {before}, so the one training process trains "
        f"the rows per optimizer step the {gpus} would (per-device batch × accumulation × "
        f"processes), and with them the steps a pass and the learning rate's meaning"
    )


def _one_process(
    document: dict[str, Any],
    machine: Any,
    gpus: int,
    out: Path,
    accumulation: int,
    *,
    strict_eval: bool = False,
) -> str | None:
    """Why one training process cannot train what ``gpus`` would, or ``None``: one of these GPUs
    does not hold the training by the memory estimate, so a launch on ``gpus`` processes shares
    the model (``memory.share``'s FSDP2 route), or, at ``accumulation`` (the rows per optimizer
    step kept), GRPO's own rule for whole groups of answers refuses it on one process (TRL's,
    ``group_size_problem``, which the launch asks too: an evaluation batch or a typed
    ``steps_per_generation`` sized for two). The estimate is :func:`_fit_memory`'s, on a copy of
    the document as it would be written."""
    from actuator.adapters.trl.methods import group_size_problem
    from actuator.recipes import memory

    cards = hardware.training_cards(
        machine, gpus, vram_limit_gb=(document.get("training") or {}).get("vram_limit_gb")
    )
    if not cards or None in cards:
        return "this machine reports no memory for its GPUs (nvidia-smi), so no GPU is known to hold the training"
    training = {**document["training"], "vllm_mode": "async"}
    training["gradient_accumulation_steps"] = accumulation
    recipe = parse_recipe(
        {**document, "training": training, "report": str(out), "budget": {"steps": 1}},
        source=str(out / RECIPE_FILENAME),
    )
    try:
        config = memory.read_config(
            str(document["model"]), gguf_file=document.get("gguf_file")
        )
        e = memory.estimate(
            config,
            memory.as_loaded(config, memory.settings_of(recipe, strict_eval=strict_eval)),
        )
    except memory.Unavailable as why:
        return f"the memory estimate cannot say one GPU holds the training ({why})"
    if memory.share(e, gpus, int(min(cards) * memory.GIB)).route != "ddp":
        return "by the memory estimate one GPU does not hold the training, so the two share the model"
    problem = group_size_problem(recipe, 1)
    return None if problem is None else f"on one TRL would refuse it: {problem.removesuffix(' Nothing was run.')}"


def _processes(
    document: Mapping[str, Any], gpus: int, *, typed: Mapping[str, Any] = ()
) -> int:
    """The training processes the run starts: 1 when :func:`_fit_two_gpus` auto-selected
    ``training.vllm_mode: async`` under ``--gpus 2`` (1 trainer + 1 vLLM server GPU),
    otherwise ``--gpus`` (an explicit ``--vllm-mode async --gpus N`` launches N training ranks
    plus 1 dedicated vLLM server GPU)."""
    if (
        (document.get("training") or {}).get("vllm_mode") == "async"
        and "training.vllm_mode" not in typed
    ):
        return 1
    return gpus


def _fit_memory(
    document: dict[str, Any],
    comments: list[str],
    typed: dict[str, Any],
    machine: Any,
    gpus: int,
    *,
    kind: str,
    engine: str | None,
    offload: bool,
    available: dict[str, Callable[[], str | None]],
    out: Path,
    warned: list[Note],
    strict_eval: bool = False,
) -> None:
    """What Actuator chose, Actuator fits: where the memory estimate says each GPU's
    share of the training at the per-device batch train wrote (``memory.share``, on the route the
    launch takes at that batch: DDP when the whole term fits the smallest card, FSDP2 otherwise)
    exceeds the smallest card less a colocated vLLM's share, the largest of that batch's
    divisors, down to the method's least (``memory.fit_batch``, ``memory.least_batch``), that fits,
    with ``gradient_accumulation_steps`` multiplied by the same factor, so per-device batch ×
    accumulation × processes, and with it the learning rate's meaning and the step count, are
    unchanged; the comment gives both figures, as :func:`_fit_vllm` does for vLLM (none under
    ``--fsdp-offload``, whose estimate can fall below the process's peak, cause unknown: it
    states the fit). GRPO only where
    TRL's generation batch provably stays whole (``memory.refittable``). Then, where no batch fits
    in 16 bits and the user typed no ``--quant`` (``--quant null`` is typed), the 4-bit step:
    ``--low-memory``'s levers (the named recipe ``low-memory``, ``memory.low_keys``), each only
    where the method and the engine take it and it runs here (``available``), the batch refitted
    from the default with them, written only where that fits and the measurements' 16-bit load
    fits what their placement may fill (``hardware.placement_memory``, on the GPUs the run trains
    on; the launch's own bound, ``cli/launch._refuse_whole_loads``): automatically falling back
    to 4-bit QLoRA where 16-bit LoRA does not fit the GPU, applied after the batch so a run that
    fits in 16 bits keeps full precision. Never on a checkpoint stored in
    4 bits (``memory.stored_quantization``), whose own config already holds its base in 4 bits,
    nor under full fine-tuning, where a 4-bit base cannot train. Otherwise nothing new is written
    and the launch names the remedies (``cli/launch._check_fit``). A value the user typed (the
    batch, the accumulation, a lever) is never changed; CUDA only, where the estimate and the
    levers run.

    Where the estimate has no activation term (a model whose layer it does not inventory, the
    count route) and its floor fits (``memory.Share.floor``, the training with no activations, the
    one figure such an estimate has), no batch can be fitted by it, so the ladder's bottom rung is
    written (:func:`_floor_batch`): the method's least per-device batch, the accumulation raised to
    keep the rows per optimizer step; the 4-bit step there is taken on the floor. A typed
    ``trainer_args.auto_find_batch_size`` runs as typed, the batch with it.

    It reads the document before ``train`` has finished it: the run directory (``report``,
    under ``out``) and the length (``budget``, compiled from the split's rows after the fit,
    :func:`_compile_epochs`; the split is not written yet) come later, and the estimate reads
    neither (``memory.settings_of``),
    so it validates a copy that carries ``out`` and one step in their place. That copy fails
    only as the finished document would, and its refusal is raised here, never passed over: the
    user's own combination of keys refused as the final parse refuses it (``_main._cmd_train``),
    and anything else ``train``'s defect, not hidden. Where the estimate cannot be made
    (:class:`memory.Unavailable`: a config or a checkpoint's header it cannot read, padding-free
    batching without packing where no length applies: on every engine but actuator, and there
    with none declared) nothing is fitted or written and the run's estimate line says why
    (``memory.describe``). ``warned`` receives the short account's sentence for each change
    (``compile_train``'s ``notices``)."""
    from actuator.recipes import memory

    batch_key = "training.per_device_train_batch_size"
    steps_key = "training.gradient_accumulation_steps"
    batch_typed = bool({batch_key, steps_key} & set(typed))
    training_doc = document.get("training") or {}
    is_gguf_offloaded = is_gguf_source(
        str(document.get("model", "")), document.get("gguf_file")
    ) and offload_layers_active(training_doc.get("offload_layers"))
    if machine.kind != "cuda" or engine == "mlx" or (batch_typed and not is_gguf_offloaded):
        return
    if (typed.get("trainer_args") or {}).get("auto_find_batch_size"):
        return  # the user's own batch search, which starts from the batch as it is
    cards = hardware.training_cards(
        machine, gpus, vram_limit_gb=(document.get("training") or {}).get("vram_limit_gb")
    )
    if not cards or None in cards:
        return
    card = int(min(cards) * memory.GIB)
    recipe = parse_recipe(
        {**document, "report": str(out), "budget": {"steps": 1}},
        source=str(out / RECIPE_FILENAME),
    )
    refit = memory.refittable(kind, document.get("trainer_args"))
    try:
        config = memory.read_config(
            str(document["model"]), gguf_file=document.get("gguf_file")
        )
        # Pass the loaded model config so vllm_weight_sharing: auto resolves against real traits.
        vllm, whose = hardware.colocated_share(document, config=config)
        room = int(card * (1 - vllm))
        # A checkpoint stored in 4 bits reads its own quantization (no second one is written).
        s = memory.as_loaded(config, memory.settings_of(recipe, strict_eval=strict_eval))
        # The estimate raises Unavailable only from the model's config and its count, which this
        # first call reads; the later calls, on the same config, cannot.
        first = memory.share(memory.estimate(config, s), gpus, card, offload=offload)
    except memory.Unavailable:
        return  # the run's estimate line says why (`memory.describe`)
    if first.need is not None and first.need <= room:
        return
    if first.need is None and first.floor <= room:
        if refit and not batch_typed:
            _floor_batch(document, comments, warned, s, kind, gpus)
        return
    if not refit:
        return
    gib = memory.GIB
    against = f"{'the GPU' if gpus == 1 else 'the smallest GPU'}'s {min(cards):.1f} GiB" + (
        f" less the {vllm:g} of it {whose}" if vllm else ""
    )
    found = (
        None
        if batch_typed
        else memory.fit_batch(config, s, gpus, card, room, offload=offload)
    )
    levers: dict[str, Any] = {}
    skipped: list[str] = []
    spill = ""
    if found is None:  # packed-GGUF offloaded tight-VRAM step, else the 4-bit QLoRA step
        training = document.get("training") or {}
        if s.gguf_source and s.gguf_packed is not False:
            if not offload_layers_active(training.get("offload_layers")) or not s.lora:
                return  # packed GGUF is already natively quantized; never attach bitsandbytes nf4
            gguf_levers: dict[str, Any] = {}
            cand = s
            if "training.optim" not in typed and "8bit" not in (cand.optim or ""):
                why_opt = available["training.optim"]()
                if why_opt:
                    skipped.append(f"training.optim ({why_opt})")
                else:
                    gguf_levers["training.optim"] = "paged_adamw_8bit"
                    cand = replace(cand, optim="paged_adamw_8bit")

            def _try_cand(c_set: Any) -> Any:
                if batch_typed or first.need is None:
                    c_est = memory.estimate(config, c_set)
                    c_share = memory.share(c_est, gpus, card, offload=offload)
                    ok = (
                        c_share.floor <= room
                        if first.need is None
                        else (c_share.need is not None and c_share.need <= room)
                    )
                    return (c_set, c_est, c_share) if ok else None
                return memory.fit_batch(config, c_set, gpus, card, room, offload=offload)

            if gguf_levers:
                found = _try_cand(cand)
            if found is None and "lora.targets" not in typed and cand.lora_targets == "all-linear":
                gguf_arch = str(
                    (config.get("_actuator_gguf_meta") or {}).get("arch")
                    or config.get("model_type")
                    or ""
                ).lower()
                attn_targets = (
                    ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
                    if gguf_arch in ("deepseek41", "deepseek_v41")
                    else ("q_proj", "k_proj", "v_proj", "o_proj")
                )
                cand_attn = replace(cand, lora_targets=attn_targets, lora_experts=False)
                found_attn = _try_cand(cand_attn)
                if found_attn is not None:
                    found = found_attn
                    gguf_levers["lora.targets"] = list(attn_targets)
            if found is None or not gguf_levers:
                return
            fitted, _, each = found
            factor = s.batch // fitted.batch
            training = document["training"]
            steps = int(training.get("gradient_accumulation_steps", 1)) * factor
            rows = fitted.batch * steps * gpus
            default = next((c for c in comments if c.startswith(f"{batch_key}=")), "")
            reason = default.partition(": default chosen because ")[2]
            batch = ""
            if factor > 1:
                training["per_device_train_batch_size"] = fitted.batch
                training["gradient_accumulation_steps"] = steps
                comments[:] = [
                    c for c in comments if not c.startswith((f"{batch_key}=", f"{steps_key}="))
                ]
                batch = (
                    f"{batch_key}={fitted.batch}, {steps_key}={steps}: the default is {s.batch} "
                    f"per device" + (f" ({reason})" if reason else "")
                )
            for key, value in gguf_levers.items():
                _put(document, key, value)
            where = "this GPU" if gpus == 1 else "these GPUs"
            if "lora.targets" in gguf_levers:
                t_list = ", ".join(str(t) for t in gguf_levers["lora.targets"])
                warned.append(
                    (
                        (
                            f"all-linear MoE LoRA exceeds {where}'s VRAM budget under packed-GGUF "
                            f"layer offloading, so LoRA targets narrowed to attention projections "
                            f"({t_list}); pass --lora-targets to override"
                        ),
                        (
                            f"To fit {where} with layer offloading, LoRA adapts attention "
                            f"projections instead of every MoE expert."
                        ),
                    )
                )
            if factor > 1:
                said = (
                    f"to fit {where}, it trains on {fitted.batch} examples at a time"
                    f"{' on each GPU' if gpus > 1 else ''} instead of {s.batch}, {steps} times "
                    f"for each step, so each step still learns from {rows} examples"
                )
                warned.append((said, said[0].upper() + said[1:] + "."))

            def _about_gguf(share: int | None) -> str:
                return "" if offload or share is None else f" about {share / gib:.1f} GiB"

            written = ", ".join(f"{key}={value}" for key, value in gguf_levers.items())
            comments.append(
                f"{written}: packed-GGUF offloaded MoE tight-VRAM fit against {against} "
                f"(needs{_about_gguf(each.need if each.need is not None else each.floor)} "
                f"{each.where}; override with --optim / --lora-targets)"
                + (f"; not written: {', '.join(skipped)}" if skipped else "")
            )
            if batch:
                comments.append(
                    f"{batch}; with the packed-GGUF tight-VRAM levers {fitted.batch} at a time "
                    f"and {steps} accumulation steps fit, keeping {rows} rows per optimizer step"
                )
            if first.need is None and not batch_typed:
                _floor_batch(document, comments, warned, fitted, kind, gpus)
            return

        if batch_typed:
            return

        if (
            "quantization" in typed
            or s.quantization is not None
            or training.get("qat_scheme") is not None
            or training.get("fp8_training") is not None
        ):
            return  # typed, written, QAT/FP8-training, or stored in 4 bits: never add a 4-bit base
        from actuator.adapters.trl.vllm_placement import (
            is_dedicated_vllm_server,
            is_sequential_vllm,
        )

        served = is_dedicated_vllm_server(training.get("vllm_mode"), use_vllm=True)
        sequential = is_sequential_vllm(training.get("vllm_mode"), use_vllm=True)
        cannot = (
            training.get("use_vllm")
            and memory.bitsandbytes_4bit(config, "nf4")  # not a checkpoint stored in MXFP4
            and hardware.vllm_4bit_unavailable(
                server=(served or sequential),
                disk_lora_sync=(sequential and document.get("lora") is not None),
            )
        )
        if cannot:  # vLLM's copy cannot be held in 4 bits here (hardware.vllm_fits)
            asked = {"training.use_vllm", "training.vllm_mode"} & set(typed)
            if asked or training.get("vllm_mode"):
                return  # vLLM as typed, or async as written: the launch names the remedies
            _leave_out_vllm(
                document,
                comments,
                f"the training fits this GPU only with its base in 4 bits, and {cannot}; GRPO "
                f"samples with the model being trained instead (several times slower)",
            )
            _fit_memory(
                document, comments, typed, machine, gpus, kind=kind, engine=engine,
                offload=offload, available=available, out=out, warned=warned,
                strict_eval=strict_eval,
            )
            return
        for key, value in memory.low_keys(s).items():
            if key in typed or _not_taken_by(document, kind, engine, key, value):
                continue
            if engine == "unsloth" and key == "training.use_liger_kernel":
                continue  # the engine patches the same layers with its own kernels
            why_not = available[key]()
            if why_not:
                skipped.append(f"{key} ({why_not})")
                continue
            levers[key] = value
        if "quantization" not in levers:
            return
        low = replace(s, **{key.removeprefix("training."): value for key, value in levers.items()})
        if first.need is None:  # no activation term: the levers on the floor, at the batch as is
            low_estimate = memory.estimate(config, low)
            each_low = memory.share(low_estimate, gpus, card, offload=offload)
            found = (low, low_estimate, each_low) if each_low.floor <= room else None
        else:
            found = memory.fit_batch(config, low, gpus, card, room, offload=offload)
        if found is None:
            return
        if strict_eval and found[1].scoring > int(hardware.spill_bound(cards) * gib):
            placed = hardware.placement_memory(machine.gpu_ids[:gpus])
            if placed is None or found[1].scoring > sum(placed):
                return
            spill = ", part of it in host RAM, so strict evaluation runs slower"
    fitted, _, each = found
    factor = s.batch // fitted.batch
    training = document["training"]
    steps = int(training.get("gradient_accumulation_steps", 1)) * factor
    rows = fitted.batch * steps * gpus
    default = next((c for c in comments if c.startswith(f"{batch_key}=")), "")
    reason = default.partition(": default chosen because ")[2]
    batch = ""
    if factor > 1:
        training["per_device_train_batch_size"] = fitted.batch
        training["gradient_accumulation_steps"] = steps
        comments[:] = [c for c in comments if not c.startswith((f"{batch_key}=", f"{steps_key}="))]
        batch = (
            f"{batch_key}={fitted.batch}, {steps_key}={steps}: the default is {s.batch} per device"
            + (f" ({reason})" if reason else "")
        )
    for key, value in levers.items():
        _put(document, key, value)
    where = "this GPU" if gpus == 1 else "these GPUs"
    if levers:
        warned.append(
            (
                (
                    f"training does not fit {where} in 16 bits, so the model's weights are held in 4 "
                    f"bits while it trains (QLoRA); --quant null keeps 16 bits"
                ),
                (
                    f"Training does not fit {where} at full precision, so the model is held in 4 bits "
                    f"while it trains."
                ),
            )
        )
    if factor > 1:
        said = (
            f"to fit {where}, it trains on {fitted.batch} examples at a time"
            f"{' on each GPU' if gpus > 1 else ''} instead of {s.batch}, {steps} times for each "
            f"step, so each step still learns from {rows} examples"
        )
        warned.append((said, said[0].upper() + said[1:] + "."))

    # Under --fsdp-offload every share here is the offload figure, which can fall below the
    # process's peak (cause unknown): the comments then state the fit, not how much it takes.
    def about(share: int | None) -> str:
        return "" if offload or share is None else f" about {share / gib:.1f} GiB"

    if not levers:
        comments.append(
            f"{batch}; by the memory estimate {s.batch} at a time needs{about(first.need)} "
            f"{first.where}, more than {against}, and {fitted.batch} "
            f"at a time with {steps} accumulation steps{about(each.need)} "
            f"{each.where}, which fits: the same {rows} rows per optimizer step, so the learning "
            f"rate and the step count are unchanged (--per-device-train-batch-size and "
            f"--gradient-accumulation-steps set them yourself)"
        )
        return
    written = ", ".join(f"{key}={value}" for key, value in levers.items())
    if first.need is None:  # the floor decided it; the batch at the ladder's bottom rung
        comments.append(
            f"{written}: --low-memory's levers (the named recipe low-memory; the base held in 4 "
            f"bits, QLoRA), written because before any batch is counted 16-bit training needs"
            f"{about(first.floor)} {first.where}, more than {against}, and with them"
            f"{about(each.floor)} {each.where} ({memory.basis(fitted)}), which fits; the "
            f"measurements before and after training still score the 16-bit model{spill}; --quant "
            f"null keeps 16 bits, and the launch then names what fits"
            + (f"; not written: {', '.join(skipped)}" if skipped else "")
        )
        _floor_batch(document, comments, warned, fitted, kind, gpus)
        return
    least = memory.least_batch(kind)
    at_least = memory.share(
        memory.estimate(config, replace(s, batch=least)), gpus, card, offload=offload
    )
    comments.append(
        f"{written}: --low-memory's levers (the named recipe low-memory; the base held in 4 bits, "
        f"QLoRA), written because no per-device batch down to {least} fits in 16 bits: at "
        f"{least} 16-bit training needs{about(at_least.need)} {at_least.where}, more "
        f"than {against}, and with them {fitted.batch} at a time needs{about(each.need)} "
        f"{each.where} ({memory.basis(fitted)}), which fits; the "
        f"measurements before and after training still score the 16-bit model{spill}; --quant "
        f"null keeps 16 bits, and the launch then names what fits"
        + (f"; not written: {', '.join(skipped)}" if skipped else "")
    )
    if batch:
        comments.append(
            f"{batch}; with the 4-bit levers {fitted.batch} at a time and {steps} accumulation "
            f"steps fit, the same {rows} rows per optimizer step, so the learning rate and the "
            f"step count are unchanged"
        )


def _floor_batch(
    document: dict[str, Any], comments: list[str], warned: list[Note], s: Any, kind: str, gpus: int
) -> None:
    """The ladder's bottom rung (:func:`_fit_memory`), where the memory estimate counts no
    activations for the model's layers and its floor fits: the method's least per-device batch
    that divides the default's (``memory.least_batch``), with ``gradient_accumulation_steps``
    multiplied by the same factor, so the rows per optimizer step, the learning rate's meaning and
    the step count are the default's. No batch above it can be shown to fit before training.
    transformers' ``auto_find_batch_size`` finds one only after the spend. On each out-of-memory
    error it lowers the per-device batch alone (5.15.1 ``trainer.py:2481-2500``), so the rows per
    step shrink, and it runs the whole loop again on a new ``TrainerState`` (``:1443-1444``,
    ``:1553``), so the steps already trained are spent again and the step stream restarts. Actuator
    writes it nowhere; Axolotl offers it only as a key the user sets. The cost: such a model trains
    at a small per-device batch on a card that could hold more."""
    from actuator.recipes import memory

    least = memory.least_batch(kind)
    batch = next((b for b in range(least, s.batch + 1) if s.batch % b == 0), None)
    if batch is None or batch == s.batch:
        return
    batch_key = "training.per_device_train_batch_size"
    steps_key = "training.gradient_accumulation_steps"
    training = document["training"]
    steps = int(training.get("gradient_accumulation_steps", 1)) * (s.batch // batch)
    rows = batch * steps * gpus
    default = next((c for c in comments if c.startswith(f"{batch_key}=")), "")
    reason = default.partition(": default chosen because ")[2]
    training["per_device_train_batch_size"] = batch
    training["gradient_accumulation_steps"] = steps
    comments[:] = [c for c in comments if not c.startswith((f"{batch_key}=", f"{steps_key}="))]
    comments.append(
        f"{batch_key}={batch}, {steps_key}={steps}: the default is {s.batch} per device"
        + (f" ({reason})" if reason else "")
        + f"; the memory estimate counts no activations for this model's layers, so no larger "
        f"batch can be shown to fit before training, and the method's least is written, with the "
        f"accumulation raised to keep the same {rows} rows per optimizer step, so the learning "
        f"rate and the step count are unchanged (--per-device-train-batch-size and "
        f"--gradient-accumulation-steps set them yourself)"
    )
    said = (
        f"how much memory this model's activations take is not estimated, so it trains on "
        f"{batch} example{'' if batch == 1 else 's'} at a time"
        f"{' on each GPU' if gpus > 1 else ''} instead of {s.batch}, {steps} times for each "
        f"step, so each step still learns from {rows} examples"
    )
    warned.append((said, said[0].upper() + said[1:] + "."))


def _harness_default_max_length(machine: Any, gpus: int) -> tuple[int, str]:
    """Sensible default context window for harness RL: 16384 on 24 GB+ GPUs, 8192 on smaller cards."""
    cards = hardware.training_cards(machine, gpus) if getattr(machine, "kind", None) == "cuda" else []
    known = [float(c) for c in cards if c is not None]
    if known and min(known) < _HARNESS_LARGE_CARD_GIB:
        return (
            _HARNESS_CONTEXT_SMALL,
            f"harness multi-turn context window fitted for {min(known):.0f} GiB GPU",
        )
    return (
        _HARNESS_CONTEXT_LARGE,
        "harness multi-turn context window for 24 GB+ GPUs",
    )


def _play_tasks(
    document: dict[str, Any],
    comments: list[str],
    typed: dict[str, Any],
    composed: dict[str, tuple[Any, str]],
    *,
    harness: str | None = None,
    machine: Any = None,
    gpus: int = 1,
) -> None:
    """How a container task set's tasks are played (:data:`_TASK_SET_PLAY`), each key written
    where the user typed none (a typed ``trainer_args`` mapping keeps its own keys, and this one
    is added beside them) and no named recipe set it, with its source; the default it replaces
    (``training.max_length``'s) loses its comment."""
    play = dict(_TASK_SET_PLAY)
    if harness is not None:
        play["training.max_length"] = _harness_default_max_length(machine, gpus)
        # External agent harness owns multi-turn tool iterations rather than TRL's built-in loop.
        play.pop("trainer_args.max_tool_calling_iterations", None)
    for key, (value, source) in play.items():
        mapping, _, leaf = key.partition(".")
        if mapping == "trainer_args":
            named_keys = composed.get(mapping, ({},))[0] or {}
            if leaf in (typed.get(mapping) or {}) or leaf in named_keys:
                continue
            document[mapping] = {**(document.get(mapping) or {}), leaf: value}
        else:
            if key in typed or key in composed:
                continue
            _put(document, key, value)
        comments[:] = [c for c in comments if not c.startswith(f"{key}=")]
        comments.append(f"{key}={value}: {_TASK_SET_PLAY_WHY.format(source=source)}")


def _arrange_harness_vllm(step_config: dict[str, Any], step_recipe: dict[str, Any]) -> None:
    """The vLLM arrangement of the catalog recipe for the same machine, written into a
    harness-training step (``harness_adapter`` or ``coopt``): two GPUs with vLLM's server on the
    second (``vllm_mode: async``) share that server (``shared_vllm_async``); one GPU shares one
    server that sleeps while the adapter trains (``sleep_wake_1gpu``, which generates through
    it: ``vllm_mode: server``). With no vLLM (it does not fit), the step trains as the
    one-stage run would."""
    training = dict(step_recipe.get("training") or {})
    if training.get("vllm_mode") == "async":
        step_config["execution_mode"] = "shared_vllm_async"
    elif training.get("use_vllm"):
        step_config["execution_mode"] = "sleep_wake_1gpu"
        step_config["vllm_sleep_level"] = 1
        training["vllm_mode"] = "server"
        step_recipe["training"] = training


def _synthesize_harness_pipeline(
    document: Mapping[str, Any],
    *,
    dataset_spec: str,
    harness: str,
    coopt: str,
    harness_opt: str | None,
    guard: bool,
    efficiency_shaping: bool,
    reflection_model: str | None = None,
    reflection_api_base: str | None = None,
    out: Path,
) -> tuple[dict[str, Any], list[str]]:
    """Synthesize a modular ``PipelineRecipe`` dict for ``--coopt alternating``, ``--harness-opt``,
    or ``--harness`` alone (the model trained in the harness, judged on held-back tasks: hygiene,
    qualify, ``harness_adapter``, ``eval_harness``, bundle, as the catalog's
    ``harness-adapter-local-1gpu`` / ``-multi-2gpu`` recipes run it)."""
    seed = int((document.get("run") or {}).get("seed", 42))
    model = str(document.get("model") or "")
    sandbox = "docker" if dataset_spec.startswith(HARBOR) else "local"
    pipe_comments: list[str] = []
    eff_refl = (reflection_model or os.environ.get("ACTUATOR_REFLECTION_MODEL") or "").strip() or None
    eff_refl_base = (
        reflection_api_base or os.environ.get("ACTUATOR_REFLECTION_BASE_URL") or ""
    ).strip() or None
    # The weight-training step's own recipe: the run's, judged by the pipeline (eval_harness)
    # rather than by the one-stage check, and saved as an adapter.
    step_recipe = {
        k: v
        for k, v in document.items()
        if k
        not in (
            "run",
            "model",
            "report",
            "eval_mode",
            "strict_gate",
            "export_mode",
            "canary",
            "judge",
            "preserve",
            "named_recipes",
        )
    }
    step_recipe["eval_mode"] = "none"
    step_recipe["strict_gate"] = False
    step_recipe["preserve"] = []
    step_recipe["export_mode"] = "adapter"
    hygiene_step: dict[str, Any] = {
        "id": "hygiene",
        "kind": "verifier_hygiene",
        "config": {
            "dataset": dataset_spec,
            "sandbox": sandbox,
            "timeout_sec": 120,
        },
    }

    if coopt == "alternating":
        engine_name = harness_opt or "gepa"
        run_id = f"coopt-{harness}"
        total_steps = int((step_recipe.get("budget") or {}).get("steps") or _TASK_SET_STEPS)
        steps_per_cycle = max(1, total_steps // 2)
        coopt_cfg: dict[str, Any] = {
            "schedule": "alternating",
            "harness_engine": engine_name,
            "cycles": 2,
            "harness": harness,
            "sandbox": sandbox,
            "editable_paths": [
                "system_prompt.md",
                "skills",
                "tool_rules.yaml",
                "compaction_config.json",
            ],
            "semantic_floor": True,
            "guard": bool(guard),
            "switch_patience_steps": 20,
            "weight_steps_per_cycle": steps_per_cycle,
            "harness_rollout_budget_per_cycle": 280,
            "k_dev_attempts": 2,
            "baseline_noise_repeats": 2,
            "max_dev_tasks": 20,
            "max_wall_seconds": 3600,
            "evaluate_interaction_grid": True,
            # The model trained alone on the same rollout budget, as the catalog's
            # harness/coopt-alternating runs it: the only comparison the verdict reports a
            # gain of doing both over either alone against (harness.coopt).
            "run_matched_budget_arm": True,
            "token_weight_mode": "uniform",
        }
        if eff_refl is not None:
            coopt_cfg["reflection_model"] = eff_refl
        if eff_refl_base is not None:
            coopt_cfg["reflection_api_base"] = eff_refl_base
        if efficiency_shaping:
            coopt_cfg["efficiency_weight"] = 0.1
        # The model server's arrangement, as for training in the harness alone (below): two
        # GPUs with vLLM's server on the second share it (shared_vllm_async); one GPU shares one
        # server that sleeps while each weight leg (the matched arm's included) trains
        # (sleep_wake_1gpu), never beside an awake server on the same card.
        _arrange_harness_vllm(coopt_cfg, step_recipe)
        steps: list[dict[str, Any]] = [
            hygiene_step,
            {
                "id": "qualify",
                "kind": "qualify",
                "inputs": {
                    "quarantine": {"from_step": "hygiene", "artifact": "quarantine_report"},
                },
                "config": {
                    "dataset": dataset_spec,
                    "harness": harness,
                    "k_attempts": 4,
                    "train_fraction": 0.6,
                    "dev_fraction": 0.2,
                    "test_fraction": 0.2,
                    "sandbox": sandbox,
                },
            },
            {
                "id": "coopt",
                "kind": "coopt",
                "inputs": {
                    "split": {"from_step": "qualify", "artifact": "qualified_split"},
                },
                "config": coopt_cfg,
                "recipe": step_recipe,
            },
            {
                "id": "eval_harness",
                "kind": "eval_harness",
                "inputs": {
                    "split": {"from_step": "qualify", "artifact": "qualified_split"},
                    "adapter": {"from_step": "coopt", "artifact": "adapter"},
                    "harness_patch": {"from_step": "coopt", "artifact": "harness_patch"},
                },
                "config": {
                    "harness": harness,
                    "k_attempts": 3,
                    "sandbox": sandbox,
                    "report_attribution": True,
                    "effort_frontier": "off",
                },
            },
            {
                "id": "bundle",
                "kind": "bundle",
                "inputs": {
                    "adapter": {"from_step": "coopt", "artifact": "adapter"},
                    "harness_patch": {"from_step": "coopt", "artifact": "harness_patch"},
                    "verdict": {"from_step": "eval_harness", "artifact": "verdict"},
                },
                "config": {
                    "format": "bundle",
                    "include_verifiers_manifest": True,
                },
            },
        ]
        pipe_comments.append(
            f"steps: synthesized alternating co-optimization pipeline "
            f"(verifier_hygiene -> qualify -> coopt[{engine_name}, "
            f"{coopt_cfg.get('execution_mode', 'one-stage vLLM settings')}] -> eval_harness -> "
            "bundle); coopt also trains the model alone on the same rollout budget "
            "(run_matched_budget_arm), the comparison that tells whether doing both beat either "
            "alone"
        )
    elif harness_opt is None:
        # The model trained in the harness, with the vLLM arrangement of the catalog recipe for
        # the same machine (_arrange_harness_vllm).
        run_id = f"harness-adapter-{harness}"
        train_cfg: dict[str, Any] = {
            "harness": harness,
            "sandbox": sandbox,
            "guard": bool(guard),
            "token_weight_mode": "uniform",
        }
        if efficiency_shaping:
            train_cfg["efficiency_weight"] = 0.1
        _arrange_harness_vllm(train_cfg, step_recipe)
        steps = [
            hygiene_step,
            {
                "id": "qualify",
                "kind": "qualify",
                "inputs": {
                    "quarantine": {"from_step": "hygiene", "artifact": "quarantine_report"},
                },
                "config": {
                    "dataset": dataset_spec,
                    "harness": harness,
                    "k_attempts": 4,
                    "train_fraction": 0.6,
                    "dev_fraction": 0.2,
                    "test_fraction": 0.2,
                    "sandbox": sandbox,
                },
            },
            {
                "id": "train_adapter",
                "kind": "harness_adapter",
                "inputs": {
                    "split": {"from_step": "qualify", "artifact": "qualified_split"},
                },
                "config": train_cfg,
                "recipe": step_recipe,
            },
            {
                "id": "eval_harness",
                "kind": "eval_harness",
                "inputs": {
                    "split": {"from_step": "qualify", "artifact": "qualified_split"},
                    "adapter": {"from_step": "train_adapter", "artifact": "adapter"},
                },
                "config": {
                    "harness": harness,
                    "k_attempts": 3,
                    "sandbox": sandbox,
                    "effort_frontier": "off",
                },
            },
            {
                "id": "bundle",
                "kind": "bundle",
                "inputs": {
                    "adapter": {"from_step": "train_adapter", "artifact": "adapter"},
                    "verdict": {"from_step": "eval_harness", "artifact": "verdict"},
                },
                "config": {
                    "format": "bundle",
                    "include_verifiers_manifest": True,
                },
            },
        ]
        pipe_comments.append(
            "steps: synthesized judged harness training pipeline (verifier_hygiene -> qualify -> "
            f"harness_adapter[{train_cfg.get('execution_mode', 'one-stage vLLM settings')}] -> "
            "eval_harness -> bundle); --no-eval trains without holding tasks back"
        )
    else:
        run_id = f"harness-only-{harness_opt}"
        refine_cfg: dict[str, Any] = {
            "engine": harness_opt,
            "harness": harness,
            "weights_frozen": True,
            "max_iterations": 6,
            "rollout_budget": 280,
            "k_dev_attempts": 2,
            "baseline_noise_repeats": 2,
            "max_dev_tasks": 20,
            "max_wall_seconds": 3600,
            "semantic_floor": True,
            "guard": bool(guard),
            "sandbox": sandbox,
        }
        if eff_refl is not None:
            refine_cfg["reflection_model"] = eff_refl
        if eff_refl_base is not None:
            refine_cfg["reflection_api_base"] = eff_refl_base
        if harness_opt == "skillopt":
            refine_cfg["mode"] = "online"
            refine_cfg["skill_token_budget"] = 1500
            refine_cfg["editable_paths"] = ["skills", "system_prompt.md"]
        else:
            refine_cfg["enable_merge"] = False
            refine_cfg["editable_paths"] = [
                "system_prompt.md",
                "skills",
                "tool_rules.yaml",
                "compaction_config.json",
            ]
        steps = [
            hygiene_step,
            {
                "id": "qualify",
                "kind": "qualify",
                "inputs": {
                    "quarantine": {"from_step": "hygiene", "artifact": "quarantine_report"},
                },
                "config": {
                    "dataset": dataset_spec,
                    "harness": harness,
                    "k_attempts": 3,
                    "train_fraction": 0.5,
                    "dev_fraction": 0.25,
                    "test_fraction": 0.25,
                    "sandbox": sandbox,
                },
            },
            {
                "id": "refine_harness",
                "kind": "harness_refine",
                "inputs": {
                    "split": {"from_step": "qualify", "artifact": "qualified_split"},
                },
                "config": refine_cfg,
            },
            {
                "id": "eval_harness",
                "kind": "eval_harness",
                "inputs": {
                    "split": {"from_step": "qualify", "artifact": "qualified_split"},
                    "harness_patch": {"from_step": "refine_harness", "artifact": "harness_patch"},
                },
                "config": {
                    "harness": harness,
                    "k_attempts": 3,
                    "sandbox": sandbox,
                    "effort_frontier": "off",
                },
            },
            {
                "id": "bundle",
                "kind": "bundle",
                "inputs": {
                    "harness_patch": {"from_step": "refine_harness", "artifact": "harness_patch"},
                    "verdict": {"from_step": "eval_harness", "artifact": "verdict"},
                },
                "config": {
                    "format": "harness_patch",
                    "include_verifiers_manifest": True,
                },
            },
        ]
        pipe_comments.append(
            f"steps: synthesized frozen-weight harness refinement pipeline "
            f"(verifier_hygiene -> qualify -> harness_refine[{harness_opt}] -> eval_harness -> bundle)"
        )

    pipeline_doc: dict[str, Any] = {
        "run": {"id": run_id, "seed": seed},
        "model": model,
        "harness": harness,
        "acl_scope": "org",
        "steps": steps,
        "deliver": "bundle",
        "report": str(out),
    }
    return pipeline_doc, pipe_comments


def _compile_epochs(
    document: dict[str, Any],
    comments: list[str],
    typed: dict[str, Any],
    composed: dict[str, tuple[Any, str]],
    kind: str,
    rows: Validated,
    train_rows: int,
    gpus: int,
) -> None:
    """``budget.epochs`` written as the fixed ``budget.steps`` it compiles to, with the
    arithmetic (:func:`steps_for_epochs`, over the training split's rows); the processes are
    ``--gpus``. A recipe states one length, so the epochs are recorded in the comment and in
    ``named_recipes``. On a container task set (the data step's shape ``tasks``) whose length
    the default named recipe gives, no length typed, the steps of TRL's own recipe for that
    route are written in place of the passes (:data:`_TASK_SET_STEPS`). Then a one-step run gets
    no warmup: transformers warms up over ``ceil(ratio × steps)`` steps
    (``training_args.py:2112-2114``) at a learning rate rising from 0
    (``optimization.py:101-104``), so its one step would train at 0."""
    budget, training = document["budget"], document.get("training", {})
    name = composed.get(named.EPOCHS, (None, None))[1]
    if kind == "es" and "epochs" in budget:
        epochs_val = budget.pop("epochs")
        if named.EPOCHS not in typed or train_rows == 0:
            budget["steps"] = _ES_STEPS
            comments[:] = [c for c in comments if not c.startswith(f"{named.EPOCHS}=")]
            comments.append(f"budget.steps={_ES_STEPS}: {_ES_STEPS_WHY}")
        else:
            es_batch = int((document["transform"].get("es") or {}).get("batch_size") or 64)
            per_pass = max(1, math.ceil(train_rows / max(es_batch, 1)))
            steps = per_pass * int(epochs_val)
            budget["steps"] = steps
            comments[:] = [c for c in comments if not c.startswith(f"{named.EPOCHS}=")]
            comments.append(
                f"budget.steps={steps}: --epochs {epochs_val} over {train_rows} prompts "
                f"(ceil({train_rows} / {es_batch}) × {epochs_val} = {steps} ES generations)"
            )
    if (
        rows.shape == "tasks"
        and "epochs" in budget
        and (train_rows == 0 or (named.EPOCHS not in typed and name == named.DEFAULT))
    ):
        budget.pop("epochs")
        budget["steps"] = _TASK_SET_STEPS
        comments[:] = [c for c in comments if not c.startswith(f"{named.EPOCHS}=")]
        comments.append(
            f"budget.steps={_TASK_SET_STEPS}: {_TASK_SET_STEPS_WHY}"
        )
    if kind == "circuit_breaker" and "epochs" in budget and train_rows == 0:
        budget.pop("epochs")
        budget["steps"] = _CIRCUIT_BREAKER_STEPS
        comments[:] = [c for c in comments if not c.startswith(f"{named.EPOCHS}=")]
        comments.append(
            f"budget.steps={_CIRCUIT_BREAKER_STEPS}: {_CIRCUIT_BREAKER_STEPS_WHY}"
        )
    if "epochs" in budget:
        epochs = budget.pop("epochs")
        try:
            steps, arithmetic = steps_for_epochs(
                train_rows,
                epochs,
                kind=kind,
                batch=training.get("per_device_train_batch_size", 1),
                accumulation=training.get("gradient_accumulation_steps", 1),
                processes=gpus,
                shape=rows.shape,
                trainer_args=document.get("trainer_args"),
            )
        except ActuatorRefusal as exc:
            raise ActuatorRefusal(
                f"{exc} Nothing was written.", code=exc.code, facts=exc.facts, remedies=exc.remedies
            ) from None
        budget["steps"] = steps
        source = (
            f"--epochs {epochs}"
            if named.EPOCHS in typed
            else f"named recipe {name}, {_TRL_PASSES_WHY.format(kind=kind.upper())}"
            if name == named.DEFAULT and kind in _TRL_PASSES
            else f"named recipe {name}"
        )
        comments[:] = [c for c in comments if not c.startswith(f"{named.EPOCHS}=")]
        comments.append(f"budget.steps={steps}: {source}, compiled to a fixed count: {arithmetic}")
    warmup = "training.warmup_ratio"
    if budget.get("steps") == 1 and training.get("warmup_ratio") and warmup not in typed:
        training["warmup_ratio"] = 0.0
        comments[:] = [c for c in comments if not c.startswith(f"{warmup}=")]
        comments.append(
            f"{warmup}=0.0: the run is one step, and a warmup over ceil(ratio × 1) = 1 step would "
            f"train it at a learning rate of 0 (transformers' get_warmup_steps and linear "
            f"schedule); more examples, or --epochs, give it more steps"
        )


def _refuse_overlap(
    record: dict[str, Any],
    split_: tuple,
    sources: list[Validated],
    names: list[str],
    spec: str,
) -> None:
    """The gate's contamination check of the written training rows (Tulu 3's criterion,
    ``data.rows.contamination``), refused when a test item is more than half covered by runs of
    eight words from one training prompt, naming every such row (the record's own
    ``overlapping_rows``, as ``actuator data split`` and the search print them; in a mix, by its
    dataset) and up to ten items with their share (the run directory, with ``split.json``, is
    removed with the refusal)."""
    parts = split_[1]
    starts = [sum(len(source.rows) for source in sources[:n]) for n in range(len(sources))]

    def row(i: int) -> str:
        if len(sources) == 1:
            return str(i + 1)
        n = max(n for n, start in enumerate(starts) if start <= i)
        return f"{i - starts[n] + 1} of {names[n]}"

    for check in record["contamination"].values():
        if check["status"] == "overlap":
            found = ", ".join(row(parts["train"][i]) for i in check["overlapping_rows"])
            found += " of your data" if len(sources) == 1 else ""
            shown = "; ".join(
                f"test question {match['item'] + 1} ({match['prompt'][:60]!r}), "
                f"{match['score']:.0%} covered"
                for match in check["matches"][:10]
            )
            more = len(check["matches"]) - 10
            shown += f"; and {more} more test questions" if more > 0 else ""
            raise ActuatorRefusal(
                f"Some of your training examples repeat questions from the test your model is "
                f"judged on ({spec}): rows {found} hold more than half of a test "
                f"question's words in runs of 8 words, Tulu 3's line for a copied question "
                f"({shown}), so a score on that test could be remembered rather than learned. "
                f"Remove those rows, or judge with another test (--eval heldout, your own "
                f"unseen rows, is the default). Nothing was trained."
            )
        if check["status"] != "clean":
            raise ActuatorRefusal(
                f"Your training examples could not be checked against the test your model is "
                f"judged on ({spec}): {check['reason']}. Judge with another test (--eval "
                f"heldout, your own unseen rows), or fix what the reason names. Nothing was "
                f"trained."
            )


def _gate_comment(spec: str, *, tasks: bool = False) -> str:
    """Crisp 1-line comment describing the before/after Verdict check."""
    head = f"preserve: {spec} (no-regression)"
    if spec == DEFAULT_EVAL and tasks:
        return f"{head}: compares original vs trained on held-out environment tasks (--strict-gate blocks export on regression)"
    if spec == DEFAULT_EVAL:
        return f"{head}: compares original vs trained on unseen held-out rows (--strict-gate blocks export on regression)"
    if spec.startswith("lm-eval:"):
        task = spec.removeprefix("lm-eval:")
        return f"{head}: evaluates original vs trained on lm-eval task {task} (--strict-gate blocks export on regression)"
    return f"{head}: evaluates original vs trained on probe pack {spec} (--strict-gate blocks export on regression)"


def _data_comments(
    data: list[str],
    locals_: list[Path | None],
    sources: list[Validated],
    unused: tuple[str, ...],
    args: Any,
    folder: Path,
    split_: tuple,
    warned: list[Note],
    *,
    tasks: str | None = None,
    eval_spec: str = DEFAULT_EVAL,
    dry_run: bool = False,
    skip_split: bool = False,
) -> list[str]:
    """``transform.dataset``'s comments: where the rows came from, how they were mapped,
    split and mixed, and what they were checked against. ``warned`` receives the short
    account's sentence for each Hub dataset not pinned to a revision (``compile_train``'s
    ``notices``). ``tasks``: a container task set's source as its split's record names it, the
    data step having resolved a Hub id to its commit, so no note of an unpinned one applies."""
    described, notes = [], []
    for spec, local, rows in zip(data, locals_, sources, strict=True):
        if tasks is not None:
            described.append(f"the container task set {tasks}")
            continue
        if local is not None:
            described.append(f"{local.resolve()} ({rows.sha256})")
            continue
        repo, config, part, revision = hub_parts(spec)
        configured = f" (configuration {config})" if config else ""
        described.append(
            f"the Hugging Face Hub dataset {repo}'s {part} split{configured} ({rows.sha256} of "
            f"its rows)"
        )
        if revision is None:
            notes.append(
                f"NOTE --data {spec} is not pinned: it reads whatever the Hub's main is on the "
                f"day, so this run may not reproduce; pin it as {spec}@<revision>"
            )
            warned.append(
                (
                    (
                        f"{spec} is not pinned to a revision, so a later run may read different "
                        f"rows: give it as {spec}@<revision>"
                    ),
                    (
                        f"The dataset {repo} is read as it is on Hugging Face today, so a later run "
                        f"may read different examples."
                    ),
                )
            )
        if not rows.revision_verified:  # pinned, and read from the copy datasets already held
            notes.append(
                f"NOTE --data {spec}: the Hugging Face Hub could not be asked, or the datasets "
                f"library is in offline mode, so the copy of this dataset already on this "
                f"computer was read, and it may not be revision {revision}; split.json records "
                f"revision_verified: false"
            )
    mixed, parts, mixing, _fractions = split_
    typed = getattr(args, "columns", None)
    renamed = f", read through --columns {typed}" if typed else ""
    unseen = len(parts.get("unseen") or ())
    held = (
        "100% of rows (no held-out split)"
        if skip_split
        else f"{unseen} unseen and {len(parts['dev'])} dev held out"
        if "dev" in parts
        else f"{unseen} unseen held out"
    )
    check = (
        "dry run: no files written to disk"
        if dry_run
        else "unseen rows held back as the held-out test"
        if eval_spec == DEFAULT_EVAL
        else f"training rows checked for overlap against {eval_spec}"
    )
    if mixing is None:
        counted = f"{len(mixed.rows)} tasks" if tasks else f"{len(mixed.rows)} {mixed.shape} rows"
        what = f"the training split of {described[0]}{renamed}: {counted}"
    else:
        how = (
            "drawn by the weights "
            + ", ".join(f"{entry['weight']:g}" for entry in mixing["sources"])
            + " (--mix-weights; datasets' interleave_datasets, stopping when one runs out, as "
            "LLaMA-Factory's interleave_probs does)"
            if mixing["strategy"] != "concat"
            else "one after another (no --mix-weights; LLaMA-Factory's concat)"
        )
        counts = ", ".join(
            f"{entry['mixed']} of {entry['train']} training rows from {name}"
            for name, entry in zip(data, mixing["sources"], strict=True)
        )
        what = (
            f"one mixed training split of {' and '.join(described)}{renamed}: each split on its "
            f"own, then the training rows mixed {how}: {counts}; split.json records the mix"
        )
    out = [
        (
            f"transform.dataset: {what}, which the data step (seed {SPLIT_DEFAULTS['seed']}, "
            f"{held}) writes to {folder} with split.json; {check}"
        )
    ]
    if unused:
        rides = (
            "--columns reads only the columns it names, so one it does not name is not read at "
            "all, and one it names that is not one of TRL's own fields rides beside each row, "
            "where a reward can read it"
            if typed
            else "one that is not one of TRL's own fields still rides beside each row, where a "
            "reward can read it; --columns names the columns to read"
        )
        out.append(f"not trained on: the column(s) {', '.join(unused)} of your data ({rides})")
    return out + notes


def _shares(distinct: Sequence[int], held: int) -> list[float]:
    """Each dataset's share of its distinct examples to hold back, so that ``held`` are held back
    in all (:func:`heldout.held_back`), apportioned by size, the largest remainders first, each
    dataset at least one and never all of its own; a dataset of one example gets the default
    share, which the split refuses, saying why. One dataset: ``held`` of its own."""
    total = sum(distinct)
    quotas = [d * held / total for d in distinct]
    counts = [min(max(1, math.floor(q)), d - 1) for q, d in zip(quotas, distinct, strict=True)]
    for i in sorted(range(len(distinct)), key=lambda i: math.floor(quotas[i]) - quotas[i]):
        if sum(counts) >= held:
            break
        if counts[i] < distinct[i] - 1:
            counts[i] += 1
    return [
        c / d if c > 0 else SPLIT_DEFAULTS["unseen"] for c, d in zip(counts, distinct, strict=True)
    ]


def _mix_weights(text: str | None, sources: int) -> list[float] | None:
    """``--mix-weights W1,W2,...`` (the flag's raw string) as one positive weight per dataset, the
    probabilities ``datasets.interleave_datasets`` draws by once normalized; ``None`` without
    the flag. Refused in a sentence otherwise, as ``--columns`` is."""
    if text is None:
        return None
    if sources < 2:
        raise ActuatorRefusal(
            f"--mix-weights {text} says how to mix several datasets, and you gave one. Give "
            f"several (actuator train A.jsonl B.jsonl --mix-weights 0.7,0.3), or leave out "
            f"--mix-weights. Nothing was written."
        )
    try:
        weights = [float(part) for part in text.split(",")]
    except ValueError:
        weights = []
    if len(weights) != sources or not all(math.isfinite(w) and w > 0 for w in weights):
        raise ActuatorRefusal(
            f"--mix-weights {text}: give one positive number per dataset, in the order the "
            f"datasets are named, separated by commas ({sources} datasets, so for example "
            f"--mix-weights {','.join(['1'] * sources)}). Nothing was written."
        )
    return weights


def _spec(entry: dict[str, Any]) -> str:
    return f"{entry['id']}@{entry['revision']}"


def _reward(spec: str | None) -> str | None:
    """``--reward`` as the recipe holds it: each reward file's path, and each reward model's
    directory (``rm:<directory>`` that exists here), made absolute, so ``actuator run`` and
    ``actuator resume`` of the written recipe find it from any directory, as ``--model`` and the
    dataset are; a Hub id (``rm:owner/repo@revision``) stays as written. The grammar is
    ``transform.reward``'s: comma-separated entries, each with an optional
    ``=weight``, a file entry ``path.py:function``."""
    if not spec:
        return spec
    entries = []
    for item in spec.split(","):
        head, equals, weight = item.rpartition("=")
        entry = (head if equals else item).strip()
        path, colon, function = entry.rpartition(":")
        if entry.startswith(("env:", "judge:", "trl:")):
            pass
        elif colon and function and path.endswith(".py"):
            entry = f"{Path(path).expanduser().resolve()}:{function}"
        elif entry.startswith("rm:") and entry.removeprefix("rm:").strip():
            local = Path(entry.removeprefix("rm:").strip()).expanduser()
            if local.exists():
                entry = f"rm:{local.resolve()}"
        entries.append(f"{entry}={weight.strip()}" if equals else entry)
    return ",".join(entries)


def _as_typed(key: str, value: Any) -> str:
    """The flag as the user typed it: ``--x``, ``--no-x``, or ``--x VALUE``."""
    if isinstance(value, bool):
        return named.flag(key) if value else "--no-" + named.flag(key)[2:]
    return f"{named.flag(key)} {named.as_yaml(value)}"


def _not_taken_by(
    document: dict[str, Any], kind: str, engine: str | None, key: str, value: Any = None
) -> str | None:
    """Who does not take a key at ``value`` (the method, or the engine), or ``None`` where it
    is taken: ``quantization`` where a ``lora:`` adapter trains, ``affine4`` on the mlx engine
    only and ``nf4`` on the others, and never on a checkpoint stored in bitsandbytes 4-bit, whose
    own config already holds its base in 4 bits (:func:`_stored_in_4bit`), ``packing`` on SFT only
    (the schema's rules), a toggle where
    its trainer takes it (``TOGGLE_KINDS``; on distillation vLLM only on-policy and activation
    offloading only off it), on the mlx engine none of :data:`MLX_REFUSED` (the schema's
    refusals), any other key always."""
    field = key.removeprefix("training.")
    if engine == "mlx" and (
        (key == "quantization" and value != "affine4")
        or (
            field in (*MLX_HARD_UNSUPPORTED, "qat_warmup_steps", "fp8_training", "vram_limit_gb")
            and value not in (None, False, 0)
        )
        or (field == "offload_layers" and offload_layers_active(value))
        or (field == "cpu_offload_activations" and value is True)
        or (field == "engram_offload" and value not in (None, "none"))
        or (field == "vllm_weight_sharing" and vllm_weight_sharing_active(value))
        or (field == "rollout_kv_cache" and rollout_kv_cache_mode(value) is not None)
        or (field == "optim" and is_custom_optimizer(value))
        or (field in ("actgra_rank", "actgra_remainder_bits") and value is not None)
        or (field == "gguf_packed" and value is True)
        or (key == "gguf_file" and bool(value))
    ):
        return "the mlx engine"
    if key == "quantization":
        if is_gguf_source(str(document.get("model", "")), document.get("gguf_file")):
            return "a packed GGUF model, which is already quantized,"
        if (document.get("training") or {}).get("qat_scheme") is not None:
            return "training.qat_scheme (QAT requires 16-bit base weights)"
        if (document.get("training") or {}).get("fp8_training") is not None:
            return "training.fp8_training (FP8 training requires 16-bit base weights)"
        if engine != "mlx" and value == "affine4":
            return "an engine other than mlx"
        if _stored_in_4bit(str(document.get("model", ""))):
            return "a checkpoint stored in 4 bits, which holds its base in 4 bits already,"
        return None if "lora" in document else kind
    if key == "training.packing":
        return None if kind == "sft" else kind
    on_policy = document.get("training", {}).get("distill_on_policy")
    if kind == "distill" and field in ("use_vllm", "vllm_mode", "vllm_weight_sharing") and not on_policy:
        return "distillation without training.distill_on_policy"
    if (
        field in ("use_vllm", "vllm_mode", "vllm_weight_sharing")
        and (document.get("training") or {}).get("gguf_packed") is not False
        and is_gguf_source(str(document.get("model", "")), document.get("gguf_file"))
    ):
        return "a packed GGUF model (vLLM cannot sync packed GGUF weights)"
    if kind == "distill" and field == "activation_offloading" and on_policy:
        return "on-policy distillation (DistillationConfig has no activation_offloading)"
    kinds = TOGGLE_KINDS.get(field)
    return None if kinds is None or kind in kinds[0] else kind


def _stored_in_4bit(model: str, *, gguf_file: str | None = None) -> bool:
    """Whether ``model``'s checkpoint is stored in bitsandbytes 4-bit
    (``memory.stored_quantization``, from its config), so ``train`` writes no second
    quantization beside it; ``False`` where its config cannot be read."""
    if is_gguf_source(model, gguf_file):
        return False
    from actuator.recipes import memory

    try:
        return memory.stored_quantization(memory.read_config(model, gguf_file=gguf_file)) is not None
    except memory.Unavailable:
        return False


def _put(document: dict[str, Any], key: str, value: Any) -> None:
    *parents, leaf = key.split(".")
    node = document
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def _example(spec: str) -> str:
    """``example:<name>``: the dataset of that name shipped in the wheel, as a path, so a
    first run needs no clone; any other ``--data`` is returned as typed."""
    if not spec.startswith(EXAMPLE):
        return spec
    shipped = resources.files("actuator.examples")
    names = sorted(p.name.removesuffix(".jsonl") for p in shipped.iterdir() if p.name.endswith(".jsonl"))
    name = spec.removeprefix(EXAMPLE)
    if name not in names:
        raise ActuatorRefusal(
            f"--data {spec}: no shipped example is named {name!r}; shipped: "
            f"{', '.join(EXAMPLE + n for n in names)}. Nothing was written."
        )
    return str(shipped / f"{name}.jsonl")


def _model(flag: str, spec: str, comments: list[str], warned: list[Note]) -> str:
    """``--model``/``--teacher`` as the recipe holds it: an existing local path written
    absolute, a missing path-shaped one refused, anything else a Hub id. ``warned`` receives the
    short account's sentence for a Hub id not pinned to a revision (``compile_train``'s
    ``notices``)."""
    path = Path(spec).expanduser()
    if path.exists():
        return str(path.resolve())
    # flows' one path-shape rule (a /, ./, ../ or ~ prefix, or a data-file suffix):
    # written as-is, a missing path would be loaded as a Hub id after the recipe is written.
    if looks_like_local_dataset_path(spec):
        raise ActuatorRefusal(
            f"--{flag} {spec}: {path.resolve()} does not exist, and a path is never looked "
            f"up on the Hub. Point --{flag} at a model directory, or give a Hub id as "
            f"owner/repo@revision. Nothing was written."
        )
    if hub_source(spec)[1] is None:
        comments.append(
            f"NOTE --{flag} {spec} is not pinned: the run's receipt records the exact revision "
            f"it used, but a later run may resolve a changed main; pin it as "
            f"owner/repo@<revision> to keep runs on one revision"
        )
        warned.append(
            (
                (
                    f"{'the teacher ' if flag == 'teacher' else ''}{spec} is not pinned to a "
                    f"revision, so a later run may get a changed model: give it as {spec}@<revision>"
                ),
                (
                    f"{'The teacher' if flag == 'teacher' else 'The model'} {hub_source(spec)[0]} is "
                    f"used as it is on Hugging Face today, so a later run may get a changed model."
                ),
            )
        )
    return spec

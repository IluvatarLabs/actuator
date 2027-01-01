"""The sections of a recipe beside ``transform:``, each setting as one field."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, Literal

from pydantic import AfterValidator, BeforeValidator, Field, field_validator, model_validator
from pydantic import model_serializer as serializer

from actuator.eval.spec import DEFAULT_BATCH_SIZE
from actuator.recipes.schema.fields import (
    BY_TRL,
    HEADS,
    METHODS,
    OWN_TEACHER,
    PREFERENCES,
    TEXT,
    TRAINED,
    VECTORS,
    WRITERS,
    Amount,
    Canary,
    Count,
    EvalMode,
    Int,
    Loss,
    Names,
    Number,
    Positive,
    SavedAs,
    Section,
    Share,
    Switch,
    Text,
    Whole,
    setting,
)

_JUDGED = (*TRAINED, *HEADS)
_ANSWERS = ("grpo", "distill", "sdpo", "mopd")
_BY_A_TRAINER = (*BY_TRL, *VECTORS)  # TRL's, or the one of sentence-transformers
_ON_NVIDIA = "NVIDIA only."


class RunSection(Section):
    read_by: ClassVar = METHODS
    id: Text = setting("run", "Name of the run in its report.")
    seed: Int = setting(
        42, "Seed of everything random.", owns=("trainer_args.seed", "engine_args.random_state")
    )


class BudgetSection(Section):
    """How long a run may take."""

    read_by: ClassVar = METHODS
    steps: Count | None = setting(
        None,
        "Stop after this many training steps, however many rows there are; else give `epochs`.",
        methods=(*TRAINED, "cartridge"),
        was=("transform.cartridge.steps", "config.max_steps"),
        owns=("trainer_args.max_steps",),
    )
    epochs: Count | None = setting(
        None,
        "Passes over the training rows, counted into steps before training.",
        methods=(*TRAINED, "reward_head"),
        was=("transform.reward_head.epochs",),
        owns=("trainer_args.num_train_epochs",),
    )
    max_cost_usd: Positive | None = setting(None, "Stop before the run costs more than this.")
    gpu_hourly_usd: Positive | None = setting(None, "Price of an hour on this computer's GPUs.")

    @model_validator(mode="after")
    def _one_length(self) -> BudgetSection:
        if self.steps is not None and self.epochs is not None:
            raise ValueError("give `budget.steps` or `budget.epochs`, not both")
        return self


class LoRASettings(Section):
    read_by: ClassVar = TRAINED
    r: Count = setting(
        16,
        "LoRA rank.",
        flag="--lora-r",
        was=("config.lora_rank",),
        owns=("lora_args.r", "engine_args.r", "engine_args.max_lora_rank"),
    )
    alpha: Positive = setting(
        16.0,
        "LoRA scaling; alpha/r is the strength of the adapter.",
        flag="--lora-alpha",
        was=("config.lora_alpha",),
        owns=("lora_args.lora_alpha", "engine_args.lora_alpha"),
    )
    dropout: Annotated[Number, Field(ge=0, lt=1)] = setting(
        0.0,
        "LoRA dropout; 0 keeps the fused kernels.",
        flag="--lora-dropout",
        owns=("lora_args.lora_dropout", "engine_args.lora_dropout"),
    )
    targets: Literal["all-linear", "shared-backbone"] | tuple[str, ...] = setting(
        "all-linear",
        "Layers that get an adapter: `all-linear`, `shared-backbone` (not the routed experts of "
        "an MoE model), or names.",
        flag="--lora-targets",
        owns=("lora_args.target_modules", "engine_args.target_modules"),
    )


def _sparse_attn_value(value: Any) -> Any:
    if value is None or value is False:
        return None
    if isinstance(value, str):
        w = value.strip()
        value = json.loads(w) if w.startswith("{") else {"method": w}
    if not isinstance(value, Mapping):
        return value
    d = dict(value)
    for k in ("method", "scorer"):
        if isinstance(d.get(k), str):
            d[k] = d[k].strip().lower()
    if isinstance(d.get("profile_path"), str) and not d["profile_path"].strip():
        d["profile_path"] = None
    return None if d.get("method") in ("none", "off", "false", "") else d


class SparseAttentionSpec(Section):
    method: Literal["sliding_sink", "block_topk", "duo_heads", "quest", "auto", "qsa"] = (
        "block_topk"
    )
    block_size: Literal[64, 128, 256] = 64
    top_k_blocks: Whole = 16
    sink_tokens: Whole = 16
    window_size: Count = 512
    sink_blocks: Whole = 2
    local_blocks: Whole = 4
    top_p: Annotated[Number, Field(gt=0.0, le=1.0)] | None = None
    skip_first_n_layers: Whole | None = None
    scorer: Literal["mean", "quest_minmax"] | None = None
    min_sparse_len: Whole | None = None
    profile_path: Text | None = setting(None, "Calibrated DuoAttention profile JSON.", file=True)


SparseAttentionField = Annotated[SparseAttentionSpec | None, BeforeValidator(_sparse_attn_value)]


class TrainingSettings(Section):
    """How a run trains. What a recipe leaves out comes from :mod:`defaults`."""

    read_by: ClassVar = BY_TRL
    learning_rate: Amount | None = setting(
        None,
        "Learning rate.",
        methods=(*TRAINED, "cartridge"),
        was=("transform.cartridge.lr",),
    )
    lr_mode: Literal["fixed", "auto"] = setting(
        "fixed", "`auto` scales the default learning rate to the batch.", methods=TRAINED
    )
    max_length: Count | None = setting(
        None,
        "Longest example in tokens; on GRPO, the longest answer.",
        methods=_JUDGED,
        was=(
            *(f"transform.{head}.max_seq_len" for head in HEADS),
            "transform.embed.max_seq_length",
            "config.max_seq_len",
        ),
        owns=("trainer_args.max_completion_length", "engine_args.max_seq_length"),
    )
    per_device_train_batch_size: Count | None = setting(
        None,
        "Examples each GPU works on at a time.",
        methods=(*TRAINED, "decision", "router", "cartridge"),
        was=tuple(f"transform.{head}.batch_size" for head in ("decision", "router", "cartridge")),
    )
    gradient_accumulation_steps: Count | None = setting(
        None,
        "Batches added up for one optimizer step.",
        methods=(*_BY_A_TRAINER, "cartridge"),
        was=("transform.cartridge.grad_accum_steps",),
    )
    beta: Amount | None = setting(
        None,
        "Strength of the pull toward the original model.",
        was=("config.kl_beta",),
        methods=(*PREFERENCES, "grpo", "distill", "mopd"),
    )
    loss_type: Loss | tuple[Loss, ...] | None = setting(
        None,
        "Loss of DPO (`sigmoid`, `ipo`, `apo_zero`, `robust`, ...) or GRPO (`icepop`, `dapo`, ...).",
        methods=("dpo", "grpo"),
        was=("training.dpo_loss_type", "trainer_args.loss_type"),
        flag="--loss-type --dpo-loss-type",
    )
    simpo_gamma: Amount | None = setting(None, "Reward margin of SimPO.", methods=("simpo",))
    cpo_alpha: Amount | None = setting(
        None, "Weight of the example loss beside SimPO.", methods=("simpo",)
    )
    route_flagged: Text | None = setting(
        None,
        "GRAFT: the checker that finds the rows to route (`ast-cheat-checker` or FILE.py:FN).",
        file=True,
    )
    graft_branch_width: Annotated[Int, Field(ge=16, le=1024)] | None = setting(
        None, "GRAFT: width of each branch; 128 when left out."
    )
    graft_anchor_weight: Amount | None = setting(None, "GRAFT: weight of the rows to keep.")
    graft_anchor_dataset: Text | None = setting(None, "GRAFT: labelled rows to keep.", file=True)
    distill_weight: Amount | None = setting(
        None, "Weight of the teacher beside the given answers.", methods=("distill",)
    )
    packing: bool = setting(False, "Put several short examples in one window.", methods=("sft",))
    optim: Text | None = setting(
        None,
        "Optimizer: `adamw_torch_fused`, `paged_adamw_8bit` (its state takes a quarter of the memory) "
        "or `actgra`.",
        methods=(*_BY_A_TRAINER, "cartridge"),
        was=("transform.cartridge.optimizer",),
    )
    actgra_rank: Count | None = setting(None, "ActGRA: rank of its projection; 128 when left out.")
    actgra_remainder_bits: Literal[4, 8] | None = setting(
        None, "ActGRA: bits of its rounding remainder; 4 when left out."
    )
    gradient_checkpointing: bool | None = setting(
        None,
        "Compute activations again in the backward pass, to save memory.",
        owns=("engine_args.use_gradient_checkpointing",),
    )
    activation_offloading: bool = setting(
        False,
        f"Keep saved activations in main memory (PyTorch's way). {_ON_NVIDIA}",
        methods=("sft", "distill", "dpo", "kto"),
    )
    padding_free: bool = setting(
        False,
        "Join the examples of a batch, so that no time goes into padding.",
        methods=("sft",),
    )
    sparse_attention: SparseAttentionField = setting(None, "Sparse attention method or config.")
    use_liger_kernel: bool = setting(
        False,
        f"Liger's kernels: faster, and less memory for the loss. {_ON_NVIDIA}",
        methods=("sft", "dpo", "orpo", "simpo", "grpo"),
    )
    engine: Literal["actuator", "trl", "unsloth", "mlx"] | None = setting(
        None,
        "Engine: `actuator` (the default on NVIDIA), `trl`, `unsloth`, or `mlx` (Mac).",
        methods=_JUDGED,
    )
    use_vllm: bool | None = setting(
        None,
        "Write the answers of a run with vLLM, many at once, which is faster.",
        methods=_ANSWERS,
        owns=("engine_args.fast_inference",),
    )
    vllm_mode: Literal["colocate", "server", "async", "sequential"] | None = setting(
        None, "Where vLLM runs: `colocate`, `server`, `async` or `sequential`.", methods=_ANSWERS
    )
    stop_after_round: Count | None = setting(
        None, "Stop after this round and save it, to go on later.", methods=("grpo",)
    )
    sequential_judge_model: Text | None = setting(
        None,
        "A judge served on the same GPU between answers and training.",
        methods=("grpo",),
        file=True,
    )
    sequential_judge_reasoning_effort: Text | None = setting(
        None, "How hard that judge thinks, such as `low`.", methods=("grpo",)
    )
    vllm_weight_sharing: Annotated[Literal["none", "auto", "shared", "sleep"] | None, Switch] = (
        setting(
            None,
            "How vLLM shares one GPU with training: `none`, `auto`, `shared` or `sleep`.",
            methods=("grpo", "distill", "sdpo"),
        )
    )
    rollout_kv_cache: Annotated[Literal["none", "int4", "int3"] | None, Switch] = setting(
        None, "Compress the cache while answers are written without vLLM.", methods=("grpo",)
    )
    microbatch_tokens: Count | None = setting(
        None, "Most tokens in one pass beside an asynchronous vLLM.", methods=("grpo", "mopd")
    )
    vllm_sync: Literal["merged", "adapter"] | None = setting(
        None,
        "What an asynchronous vLLM gets after each step: the `merged` model, or the `adapter` only "
        "(about 1% of the bytes).",
        methods=("grpo", "mopd"),
    )
    assistant_only_loss: bool | None = setting(
        None, "Learn from the assistant's turns only.", methods=("sft",)
    )
    warmup_ratio: Annotated[Number, Field(ge=0, lt=1)] | None = setting(
        None,
        "Share of the steps in which the learning rate rises.",
        methods=(*_BY_A_TRAINER, "cartridge"),
        was=("transform.cartridge.warmup_ratio",),
        owns=("trainer_args.warmup_steps",),
    )
    weight_decay: Amount | None = setting(
        None,
        "Pull of the weights toward 0.",
        methods=(*TRAINED, "cartridge", "reward_head"),
        was=("transform.cartridge.weight_decay", "transform.reward_head.weight_decay"),
    )
    lr_scheduler_type: Text | None = setting(
        None,
        "How the learning rate falls: `cosine`, `linear`, `constant`, ...",
        methods=TRAINED,
    )
    select_best: bool | None = setting(
        None,
        "Keep the checkpoint that does best on held-back rows.",
        methods=("sft", "dpo", "grpo"),
    )
    early_stopping_patience: Count | None = setting(
        None, "Stop when this many measurements bring nothing better."
    )
    save_steps: Whole | None = setting(
        None, "Steps between checkpoints; 0 saves none.", methods=_BY_A_TRAINER
    )
    save_total_limit: Count | None = setting(None, "Checkpoints kept.", methods=_BY_A_TRAINER)
    resume_from_checkpoint: Text | None = setting(
        None, "Checkpoint folder to go on from.", methods=_BY_A_TRAINER, file=True
    )
    report_to: Annotated[tuple[str, ...], Names] = setting(
        (), "Trackers to report to: `wandb`, `tensorboard`, `trackio`.", methods=_BY_A_TRAINER
    )
    qat_scheme: (
        Literal[
            "int4",
            "int8",
            "fp8-int4",
            "fp8-fp8",
            "nvfp4",
            "mxfp4",
            "mxfp8",
            "ste-1.58",
            "ste-2bit",
            "int8-int4",
            "phone-deployment",
            "cactus",
        ]
        | None
    ) = setting(
        None,
        "Train for a quantized format: `int4`, `nvfp4`, `ste-1.58`, ...",
        owns=("engine_args.qat_scheme",),
    )
    qat_warmup_steps: Whole = setting(0, "Steps in full precision before that begins.")
    fp8_training: Literal["tensorwise", "rowwise"] | None = setting(
        None, "Compute in FP8 (RTX 40 and newer)."
    )
    distill_on_policy: bool = setting(
        False, "The student writes the answers and the teacher scores them.", methods=("distill",)
    )
    chat_template: Text | None = setting(
        None, "Model whose chat template is used.", methods=TEXT, file=True
    )
    enable_thinking: bool | None = setting(
        None,
        "Whether the chat template lets the model think.",
        methods=(*TEXT, "cartridge"),
        was=("transform.cartridge.enable_thinking",),
    )
    expandable_segments: bool | None = setting(
        None,
        f"Let PyTorch's memory grow in pieces, so that less is lost in gaps. {_ON_NVIDIA}",
        methods=TEXT,
    )
    experts_in_4bit: bool | None = setting(
        None, f"Hold the frozen experts of an MoE model in 4 bits. {_ON_NVIDIA}", methods=TEXT
    )
    moe_chunk_size: Whole | None = setting(
        None, "Tokens an MoE layer works on at a time; 0 takes all at once."
    )
    moe_router: Literal["freeze", "train"] | None = setting(
        None, "The expert router of an MoE model: `freeze` or `train`.", methods=("grpo",)
    )
    lora_merge_aware: Literal["bf16"] | None = setting(
        None, "Train as if the adapter were merged in BF16 already.", methods=("grpo",)
    )
    ple_cpu_offload: bool | None = setting(
        None, f"Keep frozen per-layer word tables in main memory. {_ON_NVIDIA}", methods=TEXT
    )
    cpu_offload_activations: bool = setting(
        False, f"Keep large activations in main memory (Actuator's way). {_ON_NVIDIA}"
    )
    gguf_packed: Annotated[bool | Literal["auto"], BeforeValidator(lambda v: _on_off_auto(v))] = (
        setting("auto", f"Train on GGUF weights as they are packed. {_ON_NVIDIA}", methods=TEXT)
    )
    offload_layers: Annotated[
        Whole | Literal["none", "auto"] | None, BeforeValidator(lambda v: _count_or_word(v))
    ] = setting(None, "Layers streamed from main memory: `none`, `auto`, or how many.")
    engram_offload: Annotated[Literal["auto", "gpu", "ram", "ssd", "none"] | None, Switch] = (
        setting(
            None,
            "Where frozen word tables are kept: `auto`, `gpu`, `ram`, `ssd` or `none`.",
            methods=TEXT,
        )
    )
    vram_limit_gb: Positive | None = setting(
        None, "GiB of GPU memory each process may take.", methods=TRAINED
    )
    device: Literal["cpu", "mps", "cuda"] | None = setting(
        None,
        "Where it trains, given together with `dtype`.",
        methods=_JUDGED,
        owns=(
            "trainer_args.use_cpu",
            "model_args.device_map",
            "model_args.max_memory",
            "engine_args.device_map",
        ),
    )
    dtype: Literal["float32", "float16", "bfloat16"] | None = setting(
        None,
        "Number format of the weights, given together with `device`.",
        methods=_JUDGED,
        owns=("model_args.dtype", "model_args.torch_dtype", "engine_args.dtype"),
    )

    @serializer(mode="wrap")
    def _written(self, inner: Any) -> dict[str, Any]:
        """``save_steps: null`` turns checkpoints off; left out, it would mean the default."""
        off = "save_steps" in self.model_fields_set and self.save_steps is None
        return inner(self) | ({"save_steps": None} if off else {})


def _on_off_auto(value: Any) -> Any:
    word = value.strip().lower() if isinstance(value, str) else value
    return "auto" if word is None else {"true": True, "false": False}.get(str(word).lower(), word)


def _count_or_word(value: Any) -> Any:
    word = value.strip().lower() if isinstance(value, str) else value
    if isinstance(word, str) and word.isdigit():
        return int(word)
    return "none" if word is False or word in ("off", "false", "") else word


class TrainerArgs(Section):
    """TRL's own settings that Actuator documents; ``trainer_args`` takes every other one too."""

    model_config = {"extra": "allow"}
    read_by: ClassVar = TRAINED
    num_generations: Count | None = setting(
        None,
        "Answers written for each prompt.",
        methods=("grpo", "sdpo"),
        was=("config.group_size",),
    )
    vllm_gpu_memory_utilization: Annotated[Positive, Field(le=1.0)] | None = setting(
        None,
        "Share of a GPU that vLLM may take.",
        methods=_ANSWERS,
        owns=("engine_args.gpu_memory_utilization",),
    )
    vllm_max_model_length: Count | None = setting(
        None, "Longest prompt and answer vLLM serves.", methods=_ANSWERS
    )
    vllm_tool_call_parser: Text | None = setting(
        None, "How vLLM reads tool calls.", methods=_ANSWERS
    )
    vllm_server_base_url: Text | None = setting(
        None, "Address of a vLLM server that is up already.", methods=_ANSWERS
    )
    max_staleness: Whole | None = setting(
        None, "How many updates old an answer may be.", methods=("grpo", "mopd")
    )
    token_budget: Count | None = setting(
        None, "Tokens an asynchronous run keeps in flight.", methods=("grpo", "mopd")
    )
    teacher_top_k: Count | None = setting(
        None, "Tokens the teacher scores at each place.", methods=("mopd",)
    )
    teacher_temperature: Positive | None = setting(
        None, "Temperature of the teacher's scores.", methods=("mopd",)
    )
    use_teacher_server: bool | None = setting(
        None, "Ask the teacher on a vLLM server.", methods=("distill", "sdpo", "mopd")
    )
    distillation_weight: Share | None = setting(
        None, "Weight of the teacher beside the reward.", methods=("sdpo",)
    )
    distillation_mode: Text | None = setting(
        None,
        "What is compared: `sampled_token`, `topk_logits` or `full_logits`.",
        methods=OWN_TEACHER,
    )
    distillation_alpha: Number | None = setting(
        None, "Mix of the two directions of the comparison.", methods=OWN_TEACHER
    )
    distillation_topk: Count | None = setting(
        None, "Tokens compared with `topk_logits`.", methods=OWN_TEACHER
    )
    include_environment_feedback: bool | None = setting(
        None, "Show the teacher what the environment said.", methods=("sdpo",)
    )
    success_reward_threshold: Number | None = setting(
        None, "Reward from which an answer counts as solved.", methods=("sdpo",)
    )
    remove_thinking_from_demonstration: bool | None = setting(
        None, "Leave the reasoning out of examples shown to the teacher.", methods=("sdpo",)
    )


# What a run checks and writes

_WITHIN_RE = re.compile(r"within\s+(\d+(?:\.\d+)?)%\s+of\s+(?:reference|baseline)")


class SetpointSpec(Section):
    text: str = "no-regression"
    kind: Literal["no_regression", "relative"] = "no_regression"
    alpha: Share = 0.0

    @property
    def is_invariant(self) -> bool:
        return self.kind == "no_regression"

    @model_validator(mode="before")
    @classmethod
    def _in_words(cls, raw: Any) -> Any:
        said = raw.strip() if isinstance(raw, str) else raw
        if said in ("no-regression", {}):
            return {}
        within = _WITHIN_RE.fullmatch(said) if isinstance(said, str) else None
        if within:
            return {"text": said, "kind": "relative", "alpha": float(within[1]) / 100.0}
        if isinstance(said, Mapping) and said.get("kind") == "no_regression":
            return said
        if isinstance(said, Mapping) and said.get("kind") == "relative" and "alpha" in said:
            return {"text": repr(dict(said)), **said}
        raise ValueError(f"setpoint {raw!r} must be 'no-regression' or 'within <N>% of reference'")


class PreserveSpec(Section):
    """One check that compares the model before and after, and what it must not lose."""

    probe: Annotated[str, Field(min_length=1)]
    setpoint: SetpointSpec = SetpointSpec()

    @model_validator(mode="before")
    @classmethod
    def _by_name(cls, raw: Any) -> Any:
        return {"probe": raw} if isinstance(raw, str) else raw


class Measurement(Section):
    """How a model is measured. With ``engine_version`` it is a whole measurement of its own, and
    without it the run's own one, changed where this says so."""

    read_by: ClassVar = WRITERS
    batch_size: Count | None = setting(
        None,
        "Examples measured at a time; 8 when left out, or 1 for a model partly in main memory.",
        methods=TEXT,
        flag="--eval-batch-size",
        was=("evaluation.batch_size",),
    )
    samples: Count = setting(
        1,
        "Answers to each held-back prompt that a reward check scores.",
        flag="--eval-samples",
        was=("evaluation.samples",),
    )
    vllm: bool = setting(False, "Measure with vLLM.", was=("evaluation.vllm",))
    kv_cache: Literal["int4", "int3"] | None = setting(
        None, "Compress the cache while measuring.", was=("evaluation.kv_cache",)
    )
    sparse_attention: SparseAttentionField = setting(None, "Sparse attention while measuring.")
    engine_version: Text | None = setting(
        None,
        "A whole measurement of your own: its name, given with `device`, `dtype` and "
        "`max_new_tokens`.",
        was=("evaluation.engine_version",),
    )
    device: Literal["cpu", "mps", "cuda"] | None = setting(
        None, "Where your own measurement runs.", was=("evaluation.device",)
    )
    dtype: Literal["float32", "float16", "bfloat16"] | None = setting(
        None, "Number format of your own measurement.", was=("evaluation.dtype",)
    )
    max_new_tokens: Count | None = setting(
        None, "Longest answer in your own measurement.", was=("evaluation.max_new_tokens",)
    )
    apply_chat_template: bool = setting(
        True, "Ask in the model's chat format.", was=("evaluation.apply_chat_template",)
    )
    seed: Int = setting(0, "Seed of your own measurement.", was=("evaluation.seed",))
    warmup_requests: Whole = setting(
        0, "Answers written before the clock runs.", was=("evaluation.warmup_requests",)
    )
    grammar_schemas: dict[Text, dict[str, Any]] = setting(
        {}, "JSON schemas answers must follow, by check.", was=("evaluation.grammar_schemas",)
    )

    @property
    def batch(self) -> int:
        return self.batch_size or DEFAULT_BATCH_SIZE

    @property
    def whole(self) -> bool:
        return self.engine_version is not None


def _judge(named: str) -> str:
    """``judge:MODEL`` and ``MODEL`` name the same judge."""
    model = named.removeprefix("judge:").strip()
    if not model or model.startswith("group:"):
        raise ValueError(f"{named!r} names no model that compares two answers")
    return model


class EvalSection(Measurement):
    """What a run compares before and after training, and how it measures."""

    mode: EvalMode = setting(
        "fast",
        "`fast` compares the models in memory, `strict` checks the saved files, `none` checks "
        "nothing.",
        methods=_JUDGED,
        was=("eval_mode",),
    )
    judge: Annotated[Text, AfterValidator(_judge)] | None = setting(
        None,
        "Model that compares the answers before and after training.",
        was=("judge",),
        flag="--judge",
    )
    criteria: Text | None = setting(
        None, "What the judge should prefer: text, or @FILE.", was=("criteria",), flag="--criteria"
    )
    checks: tuple[PreserveSpec, ...] = setting(
        (), "Checks to compare the two models with, by name.", methods=_JUDGED, was=("preserve",)
    )
    strict_gate: bool = setting(
        False,
        "Hold the model back unless it clearly improved.",
        methods=_JUDGED,
        was=("strict_gate",),
        flag="--strict-gate",
    )
    canary: Canary = setting(
        False,
        "Check that skills it had did not get worse: `general`, `science` or `safety`.",
        was=("canary",),
        flag="--canary",
        bare=True,
    )
    safety_audit: bool = setting(
        False,
        "Check that harmful requests are still refused.",
        was=("safety_audit",),
        flag="--safety-canary",
    )
    epistemic: bool = setting(False, "Check that the model stays honest.", was=("epistemic",))
    integrity_audit: bool = setting(
        False,
        "Look for answers that cheat their checker.",
        methods=("grpo",),
        was=("integrity_audit",),
    )
    heldout_fraction: Annotated[Number, Field(gt=0.0, lt=1.0)] | None = setting(
        None,
        "Share of the rows held back to judge the model; left out, a tenth, at least 5 and at most "
        "200, and none of fewer than 30.",
        methods=(*TRAINED, "cartridge"),
        flag="--unseen",
    )
    generation_samples: Whole | None = setting(None, "Held-back rows that are answered in full.")

    @model_validator(mode="before")
    @classmethod
    def _judge_as_mode(cls, said: Any) -> Any:
        """``mode: judge:MODEL`` is the fast check with that judge."""
        mode = said.get("mode") if isinstance(said, Mapping) else None
        judges = str(mode).startswith("judge:")
        return {"judge": mode, **said, "mode": "fast"} if judges else said


class ExportSection(Section):
    read_by: ClassVar = TRAINED
    format: SavedAs | Literal["gguf"] | tuple[SavedAs | Literal["gguf"], ...] | None = setting(
        None,
        "What is saved: `adapter`, `merged` (16 bits), `lora-gguf`, `bundle`; `gguf` beside it.",
        methods=_JUDGED,
        flag="--export",
        was=("export_mode",),
    )
    lora_dtype: Literal["q8_0", "f16", "bf16", "f32"] = setting("q8_0", "Format of a GGUF adapter.")
    quant: Text | tuple[Text, ...] | None = setting(
        None, "Types of the GGUF file, such as `q4_k_m`."
    )
    imatrix: bool | None = setting(None, "Measure on your rows which weights matter.")
    target_vram: str | int | None = setting(None, "Size the GGUF file may have, such as `8GB`.")
    max_kld: Positive | None = setting(None, "How far its answers may move from the 16-bit model.")
    alloc_mode: Literal["imatrix", "kl-surrogate"] | None = setting(
        None, "How bits are dealt to layers."
    )
    allocation: str | None = setting(None, "File with the bits of each layer.")
    calibration_mode: (
        Literal["full", "assistant-only", "assistant-dense", "assistant-masked"] | None
    ) = setting(None, "Which words of the rows are measured.")
    calibration_mix: Share | None = setting(None, "Share of your rows beside general text.")
    context: Count | None = setting(None, "Context length the file must fit with.")
    kv_quant: Literal["f16", "q8_0", "q4_0"] | None = setting(None, "Type of the cache.")
    prune_experts: Count | None = setting(None, "Experts to keep in each layer.")
    trim_vocab: str | int | None = setting(None, "Words to keep: `auto`, or how many.")
    allow_custom_runtime: bool = setting(False, "Allow a file that needs its own llama.cpp.")


class PreFlightSection(Section):
    read_by: ClassVar = ("grpo", "distill", "sdpo")
    check_env: bool = setting(False, "Test the environment before training.")
    filter_pass_rate: tuple[Share, Share] | None = setting(
        None, "Keep the prompts solved at a rate between these two.", methods=("grpo",)
    )
    filter_samples: Annotated[Int, Field(ge=2)] = setting(
        8, "Answers to each prompt for that.", methods=("grpo",)
    )
    allow_high_lr: bool = setting(
        False,
        "Run even at a learning rate that tends to break models.",
        methods=TRAINED,
        flag="--allow-high-lr",
    )

    @field_validator("filter_pass_rate")
    @classmethod
    def _low_to_high(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is not None and value[0] > value[1]:
            raise ValueError(f"the lower rate comes first, got ({value[0]}, {value[1]})")
        return value


class VocabAdaptSection(Section):
    read_by: ClassVar = ("sft",)
    add_tokens: tuple[Text, ...] = setting((), "Words to add.")
    add_special_tokens: tuple[Text, ...] = setting((), "Control words to add.")
    expand_from_data: Text | None = setting(None, "Rows to find new words in; else the run's own.")
    expand_k: Whole = setting(0, "How many new words to find.")
    min_frequency: Count = setting(5, "How often a new word must occur.")
    init_method: Literal["exp_subtoken", "subword_mean", "mean_resizing"] = setting(
        "exp_subtoken", "What a new word starts from."
    )
    resize_to_multiple_of: Count | None = setting(None, "Round the table up to a multiple of this.")
    embedding_training: Literal["modules_to_save", "full"] = setting(
        "modules_to_save", "Train the new rows beside an adapter, or the whole table."
    )

    @model_validator(mode="after")
    def _adds_something(self) -> VocabAdaptSection:
        if not (self.add_tokens or self.add_special_tokens or self.expand_k):
            raise ValueError("name words in add_tokens or add_special_tokens, or set expand_k")
        return self


def _in_steps(value: str) -> str:
    if not re.fullmatch(r"[1-9]\d*step", value):
        raise ValueError(f"{value!r}: cadence must be '<N>step' with positive integer N")
    return value


Cadence = Annotated[Text, AfterValidator(_in_steps)]


class ProbeScores(Section):
    read_by: ClassVar = BY_TRL
    cadence: Cadence = setting(..., "How often: `50step`.")
    items: dict[str, tuple[Whole, ...]] | None = setting(None, "Rows of each check to score.")

    @property
    def every(self) -> int:
        return int(self.cadence.removesuffix("step"))


class NamedRecipes(Section):
    """What ``actuator train`` was asked for, kept for the report."""

    names: tuple[str, ...] = Field(min_length=1)
    overrides: dict[str, Any] = {}
    chosen: dict[str, str] = {}

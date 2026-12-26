"""What each training method starts from where a recipe says nothing, and why.

``actuator train`` writes these lines, and a recipe file or a step that leaves one out gets it.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from actuator.recipes.optimizers import get_custom_optimizer
from actuator.recipes.schema.fields import (
    BY_TRL,
    HEADS,
    OWN_TEACHER,
    PREFERENCES,
    TEXT,
    TRAINED,
    VECTORS,
)

SAVE_STEPS = 50
GRPO_GENERATIONS = 8
SDPO_GENERATIONS = 4


class Row(NamedTuple):
    """The value of a setting for some methods, and why; ``full`` is it when all weights train."""

    methods: tuple[str, ...]
    value: Any
    why: str
    full: Any = None


# The first row of a setting that names the method counts. Distillation has two methods here: the
# student writes the answers (``distill_on_policy``) or learns from given ones (``distill``).
_ON_POLICY = "distill_on_policy"
_ALL = (*TRAINED, _ON_POLICY, "cartridge")
_BY_A_TRAINER = (*BY_TRL, *VECTORS, _ON_POLICY)
_MUST_FIT = "a longer one takes more memory than most cards have"
_IN_STEP = "together they make batches of eight, which most published recipes use"
ROWS: dict[str, tuple[Row, ...]] = {
    "run.seed": (Row((*_ALL, *HEADS), 42, "the usual seed; the same one repeats the run"),),
    "eval.mode": (Row((*_ALL, *HEADS), "fast", "compares the model before and after, in memory"),),
    "export.format": (
        Row(("cartridge",), "bundle", "the soft prompt with what it needs to be loaded"),
        Row(HEADS, "merged", "the head, ready to use"),
        Row(VECTORS, "adapter", "what was trained: the adapter, or the whole model", "merged"),
        Row((*TEXT, _ON_POLICY), "adapter", "what was trained and no more"),
    ),
    "transform.embed.loss": (Row(VECTORS, "auto", "follows the shape of your rows"),),
    "transform.embed.mini_batch_size": (
        Row(VECTORS, 16, "large batches are worked through in parts of this size"),
    ),
    "training.learning_rate": (
        Row(("sft",), 2e-4, "the rate LoRA adapters are usually trained at", 2e-5),
        Row(
            ("distill",), 1.5e-4, "a little below plain examples, as the teacher adds a loss", 2e-5
        ),
        Row((*VECTORS,), 1e-4, "encoders take less than language models", 2e-5),
        Row(("reward",), 1e-4, "scores drift at higher rates", 1e-5),
        Row(("circuit_breaker",), 1e-4, "the rate the method was published with"),
        Row(PREFERENCES, 1e-5, "preference losses break a model at higher rates", 1e-6),
        Row(("self_distill", _ON_POLICY), 1e-5, "the model learns from its own answers", 1e-6),
        Row(("grpo", "sdpo"), 5e-6, "rewards are noisy, so each step stays small", 1e-6),
        Row(("mopd",), 1e-6, "several teachers pull at once"),
        Row(("cartridge",), 1e-2, "a soft prompt is small and starts from nothing"),
    ),
    "training.max_length": (
        Row(("decision", "router"), 4096, "a frozen model reads long texts cheaply"),
        Row(("reward", "sdpo", "mopd"), 1024, _MUST_FIT),
        Row((*VECTORS, "circuit_breaker"), 512, "the texts of this method are short"),
        Row(PREFERENCES, 2048, "long enough for most conversations", 1024),
        Row((*_ALL, "reward_head"), 2048, "long enough for most conversations and answers"),
    ),
    "training.per_device_train_batch_size": (
        Row(("decision", "router"), 64, "only a small head trains"),
        Row(VECTORS, 16, "each example is compared with the others of its batch"),
        Row(("grpo", "circuit_breaker"), 4, "several short examples fit at once"),
        Row(("cartridge",), 1, "each example is read beside the whole text too"),
        Row(("distill", _ON_POLICY), 1, "the teacher needs its share of the GPU"),
        Row(_ALL, 2, _IN_STEP),
    ),
    "training.gradient_accumulation_steps": (
        Row((*VECTORS, "cartridge"), 1, "the batch is large enough"),
        Row(("grpo",), 2, _IN_STEP),
        Row(("distill", _ON_POLICY), 8, _IN_STEP),
        Row(_BY_A_TRAINER, 4, _IN_STEP),
    ),
    "training.warmup_ratio": (
        Row((*PREFERENCES, *VECTORS), 0.1, "a slower start keeps the first updates small"),
        Row(
            (*_BY_A_TRAINER, "cartridge"),
            0.05,
            "the first updates of a new adapter are the wildest",
        ),
    ),
    "training.weight_decay": (
        Row(("cartridge",), 0.0, "a soft prompt has too few numbers to overfit"),
        Row((*_ALL, "reward_head"), 0.01, "the usual value against overfitting"),
    ),
    "training.lr_scheduler_type": (
        Row((*TRAINED, _ON_POLICY), "cosine", "the rate falls smoothly to 0"),
    ),
    "training.save_steps": (
        Row(_BY_A_TRAINER, SAVE_STEPS, "a run that stops goes on from its last one"),
    ),
    "training.save_total_limit": (
        Row(_BY_A_TRAINER, 2, "older ones are deleted, to save disk space"),
    ),
    "training.beta": (
        Row(("simpo",), 2.0, "the value of the SimPO paper"),
        Row(("dpo", "kto", "orpo"), 0.1, "the usual value of the papers"),
        Row(("grpo",), 0.0, "the reward alone leads; raise it to stay closer to the original"),
    ),
    "training.simpo_gamma": (Row(("simpo",), 0.5, "the smallest margin of the SimPO paper"),),
    "training.cpo_alpha": (Row(("simpo",), 0.0, "plain SimPO; above 0 it also learns examples"),),
    "training.enable_thinking": (
        Row(("grpo",), False, "short tasks need no hidden reasoning, and it is slow"),
    ),
    "training.distill_weight": (Row(("distill",), 0.5, "teacher and answers count the same"),),
    "training.use_vllm": (Row(("mopd",), True, "its answers come from a server"),),
    "training.vllm_mode": (Row(("mopd",), "async", "the server answers while the model learns"),),
    "trainer_args.num_generations": (
        Row(("sdpo",), SDPO_GENERATIONS, "enough answers to one prompt to compare"),
    ),
    "transform.temperature": (
        Row(("distill",), 2.0, "softer scores also teach what the teacher ranked second"),
        Row(
            (_ON_POLICY, *OWN_TEACHER, "mopd", "cartridge"), 1.0, "answers as the model gives them"
        ),
    ),
    "transform.teacher_model_kind": (
        Row(OWN_TEACHER, "ema", "an average of the trained weights is a steadier teacher"),
    ),
    "budget.epochs": (Row(("reward_head",), 60, "a small head needs many passes"),),
    "budget.steps": (Row(("cartridge",), 100, "a soft prompt settles quickly"),),
}
# A soft prompt that learns from good answers copies them exactly, and longer.
_FROM_ANSWERS = {
    "transform.temperature": (0.0, "it copies the answers as they are"),
    "budget.steps": (200, "answers take longer to learn than a text"),
    "training.per_device_train_batch_size": (4, "several short examples fit at once"),
}
# ActGRA trains all weights from a small part of each gradient.
_ACTGRA_RATES = {"sft": 3e-6, "orpo": 1e-6, "dpo": 1e-6}
_LORA = {
    "lora.r": (16, "enough to learn a task, and small in memory"),
    "lora.alpha": (16.0, "the same as the rank, which leaves the learning rate as it is"),
    "lora.dropout": (0.0, "Actuator's fast LoRA layers need 0"),
    "lora.targets": ("all-linear", "every layer learns, whatever the model calls them"),
}


def rows(
    method: str, *, lora: bool, on_policy: bool = False, from_answers: bool = False, optim: str = ""
) -> dict[str, tuple[Any, str]]:
    """Each setting a method starts from, by its place in the recipe, and why."""
    named = _ON_POLICY if on_policy and method == "distill" else method
    found: dict[str, tuple[Any, str]] = {}
    for place, listed in ROWS.items():
        row = next((row for row in listed if named in row.methods), None)
        if row:
            full = row.full is not None and not lora
            found[place] = (row.full if full else row.value, row.why)
    if method == "cartridge" and from_answers:
        found |= _FROM_ANSWERS
        if optim == "muon":
            found["training.learning_rate"] = (2e-2, "Muon takes larger steps")
    custom = get_custom_optimizer(optim)
    if custom is not None:
        found["training.gradient_checkpointing"] = (True, "ActGRA saves memory only beside it")
        found["export.format"] = (custom.default_export_mode, "ActGRA trains the whole model")
        rate = _ACTGRA_RATES.get(method)
        if rate:
            found["training.learning_rate"] = (rate, "ActGRA takes smaller steps on all weights")
    if lora and method not in HEADS:
        found |= _LORA
    return found

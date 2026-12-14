"""Learning from hints: on-policy self-distillation on TRL's own trainer.

The model answers each prompt itself; the same model, shown the prompt together with the row's
hint (a reference answer, a demonstration, a worked solution), scores those very answer tokens;
the model is trained toward the hint-informed scores at each token of its own answer (Shenfeld et
al., "Self-Distillation Enables Continual Learning", arXiv:2601.19897). TRL 1.19 ships the trainer
(``trl.experimental.sdft``: ``SDFTTrainer`` and ``SDFTConfig``): it samples the answers in one
batched ``generate`` per generation batch, stops each at every end token the model declares
(``generation_config.eos_token_id`` beside the tokenizer's), lays conversational prompts out with
the chat template, scores the teacher on the hint-conditioned prompt followed by the exact
answer token IDs, and keeps the three teachers (``base``: the adapter switched off; ``ema``: a
moving-average ``"teacher"`` LoRA adapter, or a second copy under full fine-tuning; ``live``: the
model itself). This module only maps a recipe onto it; nothing here imports torch or TRL until a
trainer is built.

What Actuator decides, and why:

- One answer per prompt (``num_generations: 1``): the paper's "single on-policy rollout per
  training example" (its appendix B.1); TRL's default of 8 is GRPO's group size, and this method
  compares no group.
- The teacher's prompt (:data:`TEACHER_PROMPT`) is the paper's own wording (section 3: "This is
  an example for a response to the question:" ... "Now answer with a response of your own"),
  without its closing "including the thinking process", which asks every teacher for reasoning
  the student is not asked for. TRL's default joins prompt and hint with a blank line and no
  words. ``trainer_args.teacher_prompt_template`` replaces it.
- Prompts are not cut (``max_prompt_length: None``), as Actuator's GRPO leaves them: TRL's 512
  cuts from the left, which would take the start of a chat-templated prompt (its turn header)
  away. ``training.max_length`` bounds each sampled answer (``max_completion_length``), as on
  GRPO.
- ``transform.temperature`` is ``SDFTConfig.temperature``: the sampling temperature, which TRL
  also divides both models' logits by before comparing them (``sdft_trainer.py``
  ``_forward_logits``), one value for both as in TRL.
- A progress row every step (``logging_steps: 1``) unless ``trainer_args.logging_steps`` says
  otherwise: a step samples answers before it trains, so TRL's 10 would leave the first minutes
  without a line.
- Every other ``SDFTConfig`` field (``distillation_mode``, ``distillation_alpha``,
  ``distillation_topk``, ``teacher_update_rate``, ``teacher_sync_steps``, ``top_p``, ``top_k``,
  ``generate_from_teacher``, ``num_loss_tokens_to_skip``, ...) is ``trainer_args``' to set, the
  recipe's passthrough to the method's config; the keys a recipe already sets are refused there
  (``recipes.schema.OWNED_TRAINER_ARGS``).
- The moving-average teacher is kept with each checkpoint and restored on resume
  (:class:`_KeptTeacher`), and only the trained adapter is saved or exported.
- Under full fine-tuning the ``base`` and ``ema`` teachers are a frozen second copy TRL loads
  from the model's name (``SDFTTrainer._setup_teacher_model``) with ``model_init_kwargs``: they
  carry the trained model's revision and load options (``appliance._model_options``: its dtype
  and ``model_args``), so the copy is the model that trains, not the newest one on the Hub.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "ANSWER_COLUMNS",
    "HINT_COLUMNS",
    "TEACHER_PROMPT",
    "build_trainer",
    "hint_rows",
    "prompt_and_hint",
    "teacher_kind",
]

HINT_COLUMNS: tuple[str, ...] = ("hint", "reference", "demonstration", "solution")
"""The columns a row's hint is read from, first non-empty one first."""

ANSWER_COLUMNS: tuple[str, ...] = ("completion", "answer")
"""Read as the hint where a row has none of :data:`HINT_COLUMNS`: a prompt-completion row's
answer is a demonstration (the paper's own use). A conversation's turns after its last user turn
are read the same way (:func:`prompt_and_hint`)."""

TEACHER_PROMPT = (
    "{prompt}\n\nThis is an example for a response to the question:\n{privileged_context}\n\n"
    "Now answer with a response of your own."
)
"""``SDFTConfig.teacher_prompt_template``: what the teacher is shown, the student's prompt (its
last user turn's text, for a conversation) and the row's hint."""

DEFAULT_TEACHER = "ema"
"""The teacher a recipe gets when it names none: the paper's ("Unless mentioned otherwise, we use
an exponential moving average (EMA) of the student parameters for the teacher"; its appendix A.3
finds the frozen original "consistently underperforms" and the current weights unstable). TRL's
own default is ``base``."""

EMA_FILE = "teacher_ema.safetensors"
"""The moving-average teacher's adapter weights, in each checkpoint folder."""

def teacher_kind(recipe: Any) -> str:
    """``transform.teacher_model_kind``, else :data:`DEFAULT_TEACHER`."""
    return recipe.transform.teacher_model_kind or DEFAULT_TEACHER


def _text(value: Any) -> str:
    """The text of a hint: a string as written, or the text of turns or content parts."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Mapping):
        return _text(value.get("content", value.get("text")))
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return "\n".join(text for text in (_text(item) for item in value) if text)
    return str(value).strip()


def _turns(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and bool(value)
        and all(isinstance(turn, Mapping) and "role" in turn for turn in value)
    )


def prompt_and_hint(row: Mapping[str, Any]) -> tuple[Any, str] | None:
    """``(prompt, hint)`` for one row, or ``None`` where it has no prompt or no hint.

    The prompt is the row's ``prompt`` (text, or turns), else its ``messages``; turns are cut
    after their last user turn, since the teacher's prompt is built on that turn (TRL refuses a
    conversation that ends otherwise) and the student answers it. The hint is the first non-empty
    of :data:`HINT_COLUMNS`, else of :data:`ANSWER_COLUMNS`, else the text of the turns after the
    last user turn (a conversation's own answer)."""
    prompt = row.get("prompt")
    if not _turns(prompt) and not (isinstance(prompt, str) and prompt.strip()):
        prompt = row.get("messages")
    after: list[Any] = []
    if _turns(prompt):
        users = [i for i, turn in enumerate(prompt) if turn.get("role") == "user"]
        if not users:
            return None
        after = list(prompt[users[-1] + 1 :])
        prompt = [dict(turn) for turn in prompt[: users[-1] + 1]]
    elif not (isinstance(prompt, str) and prompt.strip()):
        return None
    for key in (*HINT_COLUMNS, *ANSWER_COLUMNS):
        hint = _text(row.get(key))
        if hint:
            return prompt, hint
    hint = _text(after)
    return (prompt, hint) if hint else None


def hint_rows(dataset: Any, *, what: str = "training rows") -> Any:
    """``dataset`` as TRL's trainer reads it: ``prompt`` and ``privileged_context`` (the hint),
    nothing else. A row with no prompt or no hint is refused, all of them counted, before
    anything trains."""
    from actuator.recipes.pipeline import FlowError

    pairs = [prompt_and_hint(row) for row in dataset]
    missing = sum(pair is None for pair in pairs)
    if missing:
        columns = ", ".join((*HINT_COLUMNS, *ANSWER_COLUMNS))
        raise FlowError(
            f"Learning from hints needs a prompt and a hint in every row, and {missing} of the "
            f"{len(pairs)} {what} have none: a hint is read from the first non-empty column of "
            f"{columns}, or from a conversation's answer after its last user turn. Fill those "
            f"rows, drop them, or name the hint column with --columns YOUR_COLUMN=hint. Nothing "
            f"was trained."
        )
    from datasets import Dataset

    return Dataset.from_dict(
        {
            "prompt": [prompt for prompt, _ in pairs],
            "privileged_context": [hint for _, hint in pairs],
        }
    )


def _arguments(recipe: Any, common: Mapping[str, Any]) -> dict[str, Any]:
    """``SDFTConfig``'s arguments: Actuator's choices (module docstring), then the arguments
    every method shares with ``trainer_args`` last (``appliance.trainer_arguments``), then the
    keys the recipe owns."""
    settings = recipe.trainer_settings
    own_logging = "logging_steps" in recipe.trainer_args
    copied = recipe.lora is None and teacher_kind(recipe) in ("base", "ema")
    return {
        "num_generations": 1,
        "max_prompt_length": None,
        "teacher_prompt_template": TEACHER_PROMPT,
        **common,
        **({} if own_logging else {"logging_steps": 1}),
        **({"model_init_kwargs": _copy_options(recipe, common)} if copied else {}),
        "teacher_model_kind": teacher_kind(recipe),
        "temperature": float(recipe.transform.temperature or 1.0),
        "max_completion_length": settings.max_length,
    }


def _copy_options(recipe: Any, common: Mapping[str, Any]) -> dict[str, Any]:
    """How TRL loads a full-weight run's teacher copy: at the model's revision, with the
    options the trained model loaded with (``appliance._model_options``), a
    ``trainer_args.model_init_kwargs`` key the recipe sets winning."""
    from actuator.adapters.trl.appliance import _model_options
    from actuator.recipes.schema import hub_source

    _, revision = hub_source(recipe.model)
    return {
        **({"revision": revision} if revision else {}),
        **_model_options(recipe),
        **dict(common.get("model_init_kwargs") or {}),
    }


def build_trainer(
    recipe: Any,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    *,
    eval_dataset: Any,
    common: Mapping[str, Any],
    peft_config: Any,
) -> Any:
    """TRL's ``SDFTTrainer`` for ``recipe`` on the loaded ``model`` (``methods.build_method_trainer``
    hands it the arguments every method shares and the recipe's LoRA config, which TRL applies)."""
    from trl.experimental.sdft import SDFTConfig, SDFTTrainer

    trainer = SDFTTrainer(
        model=model,
        args=SDFTConfig(**_arguments(recipe, common)),
        train_dataset=hint_rows(dataset),
        eval_dataset=None
        if eval_dataset is None
        else hint_rows(eval_dataset, what="development rows"),
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    _keep_teacher_apart(trainer, recipe)
    return trainer


def _keep_teacher_apart(trainer: Any, recipe: Any) -> None:
    """Under LoRA with the moving-average teacher (TRL's ``PEFTAdapterEMACallback``, which adds
    a ``"teacher"`` adapter when training starts): every save writes the trained adapter alone
    (PEFT saves every adapter it holds unless told which, ``selected_adapters``), the teacher's
    weights are kept beside it in each checkpoint and restored on resume (:class:`_KeptTeacher`),
    and the teacher adapter is removed when training ends, so what is judged, merged and exported
    is the trained adapter only. Under full fine-tuning TRL's moving average is a second copy
    synchronized each step (``SyncTeacherModelCallback``); a resumed run builds that copy again
    from the original weights, which the run says when it resumes."""
    import functools

    from trl.experimental.sdft.teacher_sync import PEFTAdapterEMACallback

    ema = next(
        (c for c in trainer.callback_handler.callbacks if isinstance(c, PEFTAdapterEMACallback)),
        None,
    )
    resume = recipe.trainer_settings.resume_from_checkpoint
    if ema is None:
        if teacher_kind(recipe) == "ema" and resume and trainer.accelerator.is_main_process:
            print(
                "Resuming learning from hints with full fine-tuning: the moving-average teacher "
                "starts again from the original weights (it is not kept in checkpoints).",
                flush=True,
            )
        return
    student = trainer.accelerator.unwrap_model(trainer.model).active_adapter
    trainer.model.save_pretrained = functools.partial(
        trainer.model.save_pretrained, selected_adapters=[student]
    )
    trainer.add_callback(_kept_teacher_class()(ema, resume))


def _kept_teacher_class() -> type:
    from transformers import TrainerCallback

    class _KeptTeacher(TrainerCallback):
        """Saves the moving-average teacher's weights with each checkpoint, puts them back on
        resume (after TRL's callback has made the adapter), and removes the adapter at the
        end."""

        def __init__(self, ema: Any, resume: str | None) -> None:
            self.ema = ema
            self.resume = resume

        def _model(self) -> Any:
            model = self.ema.model
            return model if self.ema.accelerator is None else self.ema.accelerator.unwrap_model(model)

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            kept = None if self.resume is None else Path(self.resume) / EMA_FILE
            if kept is None or not kept.is_file():
                return
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            loaded = load_file(str(kept))
            shadow = self.ema.shadow_weights
            for key, value in loaded.items():
                if key in shadow:
                    shadow[key].copy_(value.to(shadow[key].device, shadow[key].dtype))
            model = self._model()
            student = model.active_adapter
            model.set_adapter(self.ema.teacher_adapter_name)
            set_peft_model_state_dict(model, shadow, adapter_name=self.ema.teacher_adapter_name)
            model.set_adapter(student)

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if not state.is_world_process_zero or not self.ema.shadow_weights:
                return
            from safetensors.torch import save_file

            folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if folder.is_dir():
                save_file(
                    {k: v.detach().contiguous().cpu() for k, v in self.ema.shadow_weights.items()},
                    str(folder / EMA_FILE),
                )

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            model = self._model()
            if self.ema.teacher_adapter_name in getattr(model, "peft_config", {}):
                model.delete_adapter(self.ema.teacher_adapter_name)

    return _KeptTeacher

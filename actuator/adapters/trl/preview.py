"""The token preview: a row as the trl, actuator and unsloth engines lay it out for training, and
which of its tokens the loss trains on (``actuator data validate FILE --model MODEL``;
``actuator.data.rows.preview`` given a tokenizer).

It lives beside the trainer because it calls TRL's own template functions and transformers'
tokenizer, which the data step does not import; the data step imports it inside the function
that needs it, as it imports its model code (``data/generate.py``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from trl.chat_template_utils import get_training_chat_template, has_generation_markers
from trl.data_utils import common_prefix_length

from actuator.data.rows import DataRefusal

__all__ = ["load_tokenizer", "masked_tokens"]


def load_tokenizer(model: str) -> Any:
    """``model``'s tokenizer: ``owner/name@revision`` at that revision, or a model folder, as
    ``actuator.adapters.loading.loaders`` loads one for a load that belongs to no run (the preview
    shows text tokens)."""
    from actuator.adapters.loading import loaders
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(model)
    return loaders(None, None)[1].from_pretrained(source, revision=revision)


def masked_tokens(
    row: dict[str, Any], shape: str, tokenizer: Any, method: str | None = None
) -> dict[str, Any]:
    """``row``, of the data step's ``shape``, with ``tokens``: the token sequence the trainer
    builds from it and whether its loss trains on each token, as the trl, actuator and unsloth
    engines tokenize it: TRL 1.14.2's SFT (``tokenize_fn`` and its labels,
    ``sft_trainer.py:1544-1663``), whose template and masks Unsloth's own tokenizing takes too
    (unsloth_zoo 2026.10.8). The row is read in its own form, as TRL reads it
    (``sft_trainer.py:1552-1615``): turns through the chat template, its ``tools`` and
    ``chat_template_kwargs`` passed as TRL passes them (a JSON string read), and text as text.
    As the appliance trains SFT and distillation where the model has a chat template, a prompt
    and completion given as text are one user and one assistant turn
    (``appliance.frames_as_chat``), unless the prompt was written with the template's own
    markup (``appliance.written_with``: the preview reads no recipe, and judges by this row
    alone), which trains as written, holding the tokenizer's beginning-of-text token once
    (``appliance.as_written``); where no ``training.enable_thinking`` is set, the template's
    thinking is off where the template reads the switch and the answer holds no reasoning, as
    the check asks, unless the template's default writes that same sequence with a clean start
    to the answer turn, where it is the default, as training's is (``appliance._thinking``,
    ``appliance.trains_at_default``); a prompt and answer are
    the prompt's tokens, untrained, then the answer's, the answer starting where the two
    tokenizations diverge (TRL's ``common_prefix_length``), a text answer ended with the
    end-of-sequence token TRL appends; plain text trains on every token, with that token too.

    SFT (``method`` ``sft``, or none named) on conversation rows trains the assistant's turns
    only wherever TRL can mark them, as the appliance resolves ``training.assistant_only_loss``
    undeclared: through the model's own template where it has ``{% generation %}`` markers,
    else through TRL's training version of it, the template ``SFTTrainer`` swaps in
    (``get_training_chat_template``, ``sft_trainer.py:1267-1270``); a prompt's answer then
    trains where the assistant's mask marks it too (TRL's labels need every mask,
    ``:1637-1663``). A template TRL has no training version of trains every token, and so do
    distillation's conversations (its ``SFTConfig`` leaves ``assistant_only_loss`` off). A
    prompt-only row's prompt is untrained (GRPO trains on the answers it samples); a preference
    row shows its chosen answer in ``tokens`` and its rejected one in ``rejected_tokens``. ORPO
    trains its chosen sequence whole, prompt included, and says so in ``note``: TRL 1.14.2's
    ORPO takes its likelihood loss over every attended token of the chosen sequence
    (``orpo_trainer.py:789-795``) and its odds-ratio term over the answers alone (``:797-802``).
    Reward training shows both full sequences as contributors and says in ``note`` that its loss
    compares sequence scores rather than LM token labels (``reward_trainer.py:757-780``)."""
    template = getattr(tokenizer, "chat_template", None)
    tools = row.get("tools")
    tools = json.loads(tools) if isinstance(tools, str) else tools  # sft_trainer.py:1545-1546
    options: dict[str, Any] = {"tools": tools} if tools else {}
    masked = (  # the appliance's assistant_only_loss, undeclared
        method in (None, "sft")
        and shape in ("messages", "prompt-completion")
        and isinstance(template, str)
    )
    if masked and not has_generation_markers(template):
        try:
            options["chat_template"] = get_training_chat_template(tokenizer)
        except ValueError:  # TRL has no training version of this template: every token trains
            masked = False

    def chat(turns: Any, **extra: Any) -> dict[str, Any]:
        try:
            return tokenizer.apply_chat_template(turns, return_dict=True, **options, **extra)
        except ValueError as exc:  # no template, or a turn the template refuses
            raise DataRefusal(
                f"these rows are conversations, and the tokenizer cannot frame them: {exc}. "
                f"Give the model a chat template (actuator train --chat-template, or "
                f"training.chat_template)"
            ) from None

    options.update(row.get("chat_template_kwargs") or {})  # sft_trainer.py:1547-1551
    framed = row
    can_frame = isinstance(template, str) and shape in (
        "prompt-completion",
        "preference",
        "unpaired-preference",
        "prompt-only",
    )
    written = can_frame and _templated(row, tokenizer)
    if can_frame and not written:
        from actuator.data.rows import conversational

        framed = conversational(row, shape)  # appliance.frames_as_chat: text prompt in turns
    elif written:  # appliance.as_written: the beginning-of-text token the tokenizer adds, once
        from actuator.adapters.trl.appliance import beginning_of_text

        start = beginning_of_text(tokenizer)
        if start and row["prompt"].startswith(start):
            framed = {**row, "prompt": row["prompt"][len(start):]}
    if (
        isinstance(template, str)
        and method in (None, "sft", "distill", "dpo", "kto", "orpo", "reward")
        and shape in ("messages", "prompt-completion", "preference", "unpaired-preference")
        and "enable_thinking" not in options
        and (
            shape == "messages"
            or isinstance(framed.get("prompt"), list)
            or isinstance(framed.get("chosen"), list)
        )
    ):
        from actuator.adapters.trl.appliance import (
            _holds_reasoning,
            reads_thinking,
            trains_at_default,
        )

        # appliance._thinking, undeclared: off where the check asks with it off (the template
        # reads the switch, the row's answer holds no reasoning), unless the default writes the
        # same sequence with a clean start to the answer turn
        if (
            reads_thinking(template)
            and not _holds_reasoning(tokenizer, [framed])
            and not trains_at_default(tokenizer, template, False)
        ):
            options["enable_thinking"] = False

    def answered(answer: str, *, entire: bool = False) -> list[dict[str, Any]]:
        prompt, reply = framed["prompt"], framed[answer]
        marks = None
        if isinstance(prompt, list):  # turns
            head = chat(prompt, add_generation_prompt=True)["input_ids"]
            whole = chat(prompt + reply, return_assistant_tokens_mask=masked)
            ids = whole["input_ids"]
            marks = whole["assistant_masks"] if masked else None
        else:
            eos = tokenizer.eos_token or ""
            head = tokenizer(prompt)["input_ids"]
            ids = tokenizer(prompt + reply + ("" if reply.endswith(eos) else eos))["input_ids"]
        start = 0 if entire else common_prefix_length(head, ids)
        trained = [i >= start and (marks is None or bool(marks[i])) for i in range(len(ids))]
        return _shown(tokenizer, ids, trained)

    out = dict(row)
    if shape == "text":
        eos = tokenizer.eos_token or ""
        text = row["text"]
        ids = tokenizer(text + ("" if text.endswith(eos) else eos))["input_ids"]
        out["tokens"] = _shown(tokenizer, ids, [True] * len(ids))
    elif shape == "messages":
        processed = chat(row["messages"], return_assistant_tokens_mask=masked)
        ids = processed["input_ids"]
        trained = [bool(m) for m in processed["assistant_masks"]] if masked else [True] * len(ids)
        out["tokens"] = _shown(tokenizer, ids, trained)
    elif shape == "prompt-only":
        prompt = framed["prompt"]
        ids = (
            chat(prompt, add_generation_prompt=True)["input_ids"]
            if isinstance(prompt, list)
            else tokenizer(prompt)["input_ids"]
        )
        out["tokens"] = _shown(tokenizer, ids, [False] * len(ids))
    elif shape == "preference":
        reward = method == "reward"
        out["tokens"] = answered("chosen", entire=method == "orpo" or reward)
        out["rejected_tokens"] = answered("rejected", entire=reward)
        if method == "orpo":
            out["note"] = (
                "ORPO trains the chosen answer's prompt too: its likelihood term covers the whole "
                "chosen sequence, and its odds-ratio term the two answers alone."
            )
        elif reward:
            out["note"] = (
                "Reward training scores both full sequences, prompt included: its "
                "sequence-classification loss compares the chosen and rejected rewards, not an "
                "LM token-label mask."
            )
    else:  # prompt-completion, unpaired preference
        out["tokens"] = answered("completion")
    return out


def _templated(row: dict[str, Any], tokenizer: Any) -> bool:
    """Whether a text prompt was written with the chat template (``appliance.written_with``: it
    starts with what the template writes before a user's words, or ends with its generation
    prompt), as most prompts of a file the appliance trains as written were
    (``appliance._kept_as_written``)."""
    from actuator.adapters.trl.appliance import template_frame, written_with

    prompt = row.get("prompt")
    if not isinstance(prompt, str):
        return False
    return bool(written_with(prompt, template_frame(tokenizer, tokenizer.chat_template)))


def _shown(tokenizer: Any, ids: Sequence[int], trained: Sequence[bool]) -> list[dict[str, Any]]:
    return [
        {"text": tokenizer.decode([token]), "trained": flag}
        for token, flag in zip(ids, trained, strict=True)
    ]

"""Token preview showing exact TRL framing and loss-masking for a dataset row."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from actuator.adapters.loading import loaders
from actuator.adapters.trl import _appliance_data as training
from actuator.adapters.trl.measure import _ended, _tools
from actuator.data.rows import DataRefusal, conversational
from actuator.modeling.probes import reads_thinking
from actuator.recipes.schema import hub_source

_WHOLE = {
    "orpo": "ORPO trains the chosen answer's prompt too: likelihood covers the full chosen sequence, "
    "odds-ratio the two answers.",
    "reward": "Reward training scores both full sequences, prompt included, comparing chosen and "
    "rejected rewards.",
}


def load_tokenizer(model: str) -> Any:
    """Load ``model``'s text tokenizer at its declared revision."""
    src, rev = hub_source(model)
    return loaders(None, None)[1].from_pretrained(src, revision=rev)


def _framed(row: dict[str, Any], shape: str, tokenizer: Any, template: str) -> dict[str, Any]:
    """The row as the trainer reads it: its text prompt as a chat turn, unless it is one already."""
    prompt = row.get("prompt")
    if shape in ("text", "messages"):
        return row
    if isinstance(prompt, str):
        frame = training.template_frame(tokenizer, template)
        if training.written_with(prompt, frame):
            return {**row, "prompt": prompt.removeprefix(training.beginning_of_text(tokenizer))}
    return conversational(row, shape)


def masked_tokens(
    row: dict[str, Any], shape: str, tokenizer: Any, method: str | None = None
) -> dict[str, Any]:
    """Return ``row`` annotated with its training tokens and per-token loss mask."""
    from trl.chat_template_utils import get_training_chat_template, has_generation_markers
    from trl.data_utils import common_prefix_length

    template = getattr(tokenizer, "chat_template", None)
    tools = _tools(row)
    options = {**({"tools": tools} if tools else {}), **(row.get("chat_template_kwargs") or {})}
    framed = row
    masked = False
    if isinstance(template, str):
        masked = method in (None, "sft") and shape in ("messages", "prompt-completion")
        framed = _framed(row, shape, tokenizer, template)
        if (
            "enable_thinking" not in options
            and shape != "prompt-only"
            and method in (None, *training._ANSWER_KINDS)
            and reads_thinking(template)
        ):
            chat_row, reasons = training._scan_chat_reasoning(tokenizer, [framed])
            if (
                chat_row
                and not reasons
                and not training.trains_at_default(tokenizer, template, False)
            ):
                options["enable_thinking"] = False
    if masked and not has_generation_markers(template):
        try:
            options["chat_template"] = get_training_chat_template(tokenizer)
        except ValueError:
            masked = False

    def chat(turns: Any, **extra: Any) -> tuple[list[int], Any]:
        try:
            made = tokenizer.apply_chat_template(turns, return_dict=True, **options, **extra)
        except ValueError as exc:
            raise DataRefusal(
                f"Tokenizer cannot frame conversations: {exc}. Set --chat-template."
            ) from None
        return made["input_ids"], made.get("assistant_masks")

    def ended(text: str) -> list[int]:
        return tokenizer(_ended(text, tokenizer.eos_token or ""))["input_ids"]

    def asked(prompt: Any) -> list[int]:
        if isinstance(prompt, list):
            return chat(prompt, add_generation_prompt=True)[0]
        return tokenizer(prompt)["input_ids"]

    def shown(ids: Sequence[int], marks: Any = None, start: int = 0) -> list[dict[str, Any]]:
        return [
            {
                "text": tokenizer.decode([token]),
                "trained": at >= start and (marks is None or bool(marks[at])),
            }
            for at, token in enumerate(ids)
        ]

    def answered(answer: str, *, entire: bool = False) -> list[dict[str, Any]]:
        prompt = framed["prompt"]
        reply = framed[answer]
        head = asked(prompt)
        if isinstance(prompt, list):
            ids, marks = chat(prompt + reply, return_assistant_tokens_mask=masked)
        else:
            ids = ended(prompt + reply)
            marks = None
        return shown(ids, marks, 0 if entire else common_prefix_length(head, ids))

    out = dict(row)
    if shape == "text":
        out["tokens"] = shown(ended(row["text"]))
    elif shape == "messages":
        out["tokens"] = shown(*chat(row["messages"], return_assistant_tokens_mask=masked))
    elif shape == "prompt-only":
        ids = asked(framed["prompt"])
        out["tokens"] = shown(ids, start=len(ids))
    elif shape == "preference":
        out["tokens"] = answered("chosen", entire=method in _WHOLE)
        out["rejected_tokens"] = answered("rejected", entire=method == "reward")
        out |= {"note": _WHOLE[method]} if method in _WHOLE else {}
    else:
        out["tokens"] = answered("completion")
    return out

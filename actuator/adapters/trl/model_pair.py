"""Base and trained model as one pair: an adapter switched off or two loaded models, batched greedy
replies from either side, and the next-token log-probabilities and KL between the two."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.adapters.trl.fastpath._patch import base_of
from actuator.adapters.trl.measure import (
    _eval_context,
    _model_device,
    generate_in_process,
    in_batches,
    padded,
    padded_mask,
)
from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import no_cache_kwargs, reads_thinking, render_chat

Prompt = str | Sequence[Mapping[str, Any]]


def chat_template_kwargs(tokenizer: Any, enable_thinking: bool) -> dict[str, Any]:
    """``{"enable_thinking": ...}`` for a chat template that reads it, else nothing."""
    if getattr(tokenizer, "chat_template", None) is None:
        return {}
    return {"enable_thinking": bool(enable_thinking)} if reads_thinking(tokenizer) else {}


def plain_conversation(turns: Sequence[Mapping[str, Any]]) -> str:
    """A conversation as plain text, for a tokenizer without a chat template."""
    lines = [f"{turn['role'].capitalize()}: {turn['content']}" for turn in turns]
    return "\n".join([*lines, "Assistant:"])


def chat_rows(
    tokenizer: Any, prompts: Sequence[Prompt], *, chat: bool = True, enable_thinking: bool = False
) -> list[dict[str, Any]]:
    """Generation rows: each prompt (one user turn, or the turns given) under the chat template
    when ``chat`` and the tokenizer has one, else as plain text."""
    use_chat = chat and getattr(tokenizer, "chat_template", None) is not None
    extra = chat_template_kwargs(tokenizer, enable_thinking) if use_chat else {}
    rows = []
    for item in prompts:
        if isinstance(item, str):
            prompt: Any = [{"role": "user", "content": item}] if use_chat else item
        elif use_chat:
            prompt = [dict(turn) for turn in item]
        else:
            prompt = plain_conversation(item)
        row: dict[str, Any] = {"prompt": prompt}
        if extra:
            row["chat_template_kwargs"] = dict(extra)
        rows.append(row)
    return rows


def prompt_ids(
    tokenizer: Any, prompt: str, *, chat: bool, enable_thinking: bool | None = None
) -> list[int]:
    """Token ids of ``prompt`` as one user turn ready for the reply (``chat``), or as plain text.
    ``enable_thinking=None`` keeps the template's own default."""
    if not chat:
        return list(tokenizer(prompt, truncation=False)["input_ids"])
    return render_chat(tokenizer, prompt, tokenize=True, thinking=enable_thinking)


def next_token_logprobs(
    model: Any, id_rows: Sequence[Sequence[int]], *, device: str, batch_size: int = 1
) -> list[Any]:
    """Float32 log-softmax over the vocabulary for the token after each prompt, on the CPU."""
    import torch

    no_cache = no_cache_kwargs(model)
    keeps = "logits_to_keep" in inspect.signature(base_of(model).forward).parameters

    def after(rows: Sequence[Sequence[int]]) -> list[Any]:
        ends = [len(row) - 1 for row in rows]
        kept = sorted(set(ends)) if keeps else list(range(max(ends) + 1))
        told = (
            {**no_cache, "logits_to_keep": torch.tensor(kept, device=device)} if keeps else no_cache
        )
        logits = model(
            input_ids=padded(rows, 0).to(device), attention_mask=padded_mask(rows, device), **told
        ).logits
        last = [logits[i, kept.index(end)] for i, end in enumerate(ends)]
        return [torch.log_softmax(row.float(), dim=-1).cpu() for row in last]

    with torch.inference_mode():
        return in_batches(id_rows, batch_size, after)


def first_token_kl(base: Sequence[Any], trained: Sequence[Any]) -> list[float | None]:
    """Per prompt, KL(base || trained) between next-token log-probabilities; ``None`` where the two
    vocabularies differ."""
    import torch.nn.functional as F

    return [
        float(F.kl_div(t, b, log_target=True, reduction="sum").item())
        if b.shape == t.shape
        else None
        for b, t in zip(base, trained, strict=True)
    ]


@dataclass(frozen=True)
class ModelPair:
    """Base and trained model as one pair. Without ``base_model`` the base is ``model`` with its PEFT
    or GRAFT adapter switched off (one copy of the weights in memory); with it, two loaded models.
    ``device`` overrides where the trained model's inputs go."""

    model: Any
    tokenizer: Any
    base_model: Any = None
    base_tokenizer: Any = None
    device: str | None = None

    @property
    def toggles(self) -> bool:
        """Whether ``model`` can switch its adapter off to act as the base: a PeftModel, a model
        with an adapter attached (adapters.loading.attach_adapter), or GRAFT branches.

        Adapters whose init mutates base weights (PiSSA, OLoRA, LoftQ, CorDA, Astra, LoRA-GA)
        cannot recover the original base by disabling the adapter.
        """
        from actuator.adapters.trl.graft import has_graft_branches
        from actuator.recipes.schema import moves_base

        configs = getattr(self.model, "peft_config", None)
        if isinstance(configs, Mapping) and any(
            moves_base(getattr(cfg, "init_lora_weights", None)) for cfg in configs.values()
        ):
            return False
        attached = getattr(self.model, "_hf_peft_config_loaded", False) is True
        return hasattr(self.model, "disable_adapter") or attached or has_graft_branches(self.model)

    def check_base(self, what: str) -> None:
        """Refuse when the pair has no distinct base: no ``base_model`` and no adapter to switch off."""
        if self.base_model is None and not self.toggles:
            raise ActuatorRefusal(
                f"{what} needs a PEFT or GRAFT model whose adapter can be switched off, or an "
                "explicit base model."
            )

    def side(self, trained: bool) -> tuple[Any, Any, bool, str]:
        """``(model, tokenizer, use_adapter, device)`` for the trained or the base side."""
        if trained or self.base_model is None:
            dev = self.device
            if dev is None or str(dev) == "meta":
                dev = _model_device(self.model)
            return self.model, self.tokenizer, trained, dev
        tok = self.tokenizer if self.base_tokenizer is None else self.base_tokenizer
        return self.base_model, tok, True, _model_device(self.base_model)

    def generate(
        self,
        prompts: Sequence[Prompt],
        *,
        trained: bool = True,
        chat: bool = True,
        enable_thinking: bool = False,
        max_new_tokens: int = 128,
        batch_size: int = 16,
    ) -> tuple[list[str], list[bool]]:
        """Greedy replies of one side to ``prompts`` (rows as :func:`chat_rows`), with EOS flags."""
        model, tok, use_adapter, dev = self.side(trained)
        return generate_in_process(
            model,
            tok,
            chat_rows(tok, prompts, chat=chat, enable_thinking=enable_thinking),
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            use_adapter=use_adapter,
            device=dev,
        )

    def next_token_logprobs(
        self,
        prompts: Sequence[str],
        *,
        trained: bool = True,
        chat: bool | None = None,
        enable_thinking: bool | None = None,
        batch_size: int = 1,
    ) -> list[Any]:
        """Next-token log-probabilities of one side after each prompt (ids as :func:`prompt_ids`);
        ``chat=None`` uses the side's chat template where it has one."""
        model, tok, use_adapter, dev = self.side(trained)
        use_chat = getattr(tok, "chat_template", None) is not None if chat is None else chat
        ids = [prompt_ids(tok, p, chat=use_chat, enable_thinking=enable_thinking) for p in prompts]
        with _eval_context(model, use_adapter=use_adapter):
            return next_token_logprobs(model, ids, device=dev, batch_size=batch_size)

    def first_token_kl(
        self,
        prompts: Sequence[str],
        *,
        enable_thinking: bool | None = None,
    ) -> list[float | None]:
        """Per prompt, KL(base || trained) of the first reply token (see :func:`first_token_kl`)."""
        self.check_base("A base/trained comparison")
        base, tuned = (
            self.next_token_logprobs(prompts, trained=side, enable_thinking=enable_thinking)
            for side in (False, True)
        )
        return first_token_kl(base, tuned)

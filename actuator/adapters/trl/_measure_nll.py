"""Held-out tokenization, NLL scoring (fused/packed-GGUF/unfused), and greedy/sampled decode."""

from __future__ import annotations

import inspect
import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any

logger = logging.getLogger(__name__)

_PROBES = ("A", "B")
_TRITON_NLL_PROBED: dict[tuple[Any, Any, int], bool] = {}


def _tools(row: Mapping[str, Any]) -> Any:
    """Decode row tool definitions as TRL's tokenizing step reads them."""
    tools = row.get("tools")
    return json.loads(tools) if isinstance(tools, str) else tools


def _answer_kept(ids: list[int], labels: list[int], max_length: int) -> tuple[list[int], list[int]]:
    """Cut an encoded sequence from the prompt start so the answer stays scored within ``max_length``."""
    if len(ids) <= max_length:
        return ids, labels
    start = next((i for i, label in enumerate(labels) if label != -100), len(labels))
    answer = min(len(ids) - start, max_length - min(start, 1))
    kept = slice(start - (max_length - answer), start + answer)
    return ids[kept], labels[kept]


def _context(model: Any) -> float:
    """Return ``model``'s maximum context length (or ``inf`` when undeclared)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return float("inf")
    try:
        from actuator.adapters.inference.transformers import context

        return context(cfg)
    except (ImportError, AttributeError, TypeError, ValueError):
        for attr in ("max_position_embeddings", "n_positions", "seq_length"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                return float(val)
        return float("inf")


def _common_prefix_length(a: Sequence[int], b: Sequence[int]) -> int:
    idx = 0
    limit = min(len(a), len(b))
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _probed(prompt: list[Any], completion: list[Any]) -> list[list[Any]]:
    role = completion[0].get("role", "assistant") if completion else "assistant"
    return [[*prompt, {"role": role, "content": text}] for text in _PROBES]


def _own_start(
    prompt_ids: Sequence[int], full_ids: Sequence[int], probes: Sequence[Sequence[int]]
) -> int:
    after_prompt = _common_prefix_length(prompt_ids, full_ids)
    own = min(_common_prefix_length(full_ids, probe) for probe in probes)
    return max(after_prompt, own)


def _rendered(tokenizer: Any, turns: list[Any], **options: Any) -> list[int]:
    return list(
        tokenizer.apply_chat_template(turns, tokenize=True, return_dict=True, **options)[
            "input_ids"
        ]
    )


def encode(
    tokenizer: Any,
    prompt: Any,
    completion: Any,
    max_length: int | None,
    *,
    tools: Any = None,
    template: Mapping[str, Any] | None = None,
) -> tuple[list[int], list[int]]:
    """Encode a prompt-completion pair as ``(input_ids, labels)`` scoring only the completion."""
    if isinstance(prompt, list):
        options = {"tools": tools, **(template or {})}
        prompt_ids = _rendered(tokenizer, prompt, add_generation_prompt=True, **options)
        full_ids = _rendered(tokenizer, [*prompt, *completion], **options)
        start = _own_start(
            prompt_ids,
            full_ids,
            [_rendered(tokenizer, turns, **options) for turns in _probed(prompt, completion)],
        )
        full_ids = full_ids[:max_length]
    else:
        start = len(tokenizer(prompt)["input_ids"])
        full_ids = tokenizer(prompt + completion)["input_ids"][:max_length]
    return full_ids, [-100] * min(start, len(full_ids)) + full_ids[start:]


def _asked(processor: Any, row: Mapping[str, Any]) -> Any:
    """Encode a row's ``prompt`` with its ``images`` via the multimodal processor."""
    images = list(row.get("images") or [])
    prompt = row["prompt"]
    if isinstance(prompt, list):
        from trl.data_utils import prepare_multimodal_messages

        return processor.apply_chat_template(
            prepare_multimodal_messages(prompt, images=images),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            tools=_tools(row),
            **(row.get("chat_template_kwargs") or {}),
        )
    return processor(text=prompt, images=(images or None) if prompt else None, return_tensors="pt")


def _encode_images(
    processor: Any,
    prompt: Any,
    completion: Any,
    images: Sequence[Any],
    *,
    tools: Any = None,
    template: Mapping[str, Any] | None = None,
) -> tuple[Any, list[int]]:
    """Encode a multimodal prompt-completion row as ``(processor_inputs, labels)``."""
    from trl.data_utils import prepare_multimodal_messages

    asked = {"prompt": prompt, "images": images, "tools": tools, "chat_template_kwargs": template}
    prompt_ids = _asked(processor, asked)["input_ids"][0].tolist()
    if isinstance(prompt, list):

        def _render(turns: list[Any]) -> Any:
            return processor.apply_chat_template(
                prepare_multimodal_messages(turns, images=list(images)),
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                tools=tools,
                **(template or {}),
            )

        inputs = _render([*prompt, *completion])
        full_ids = inputs["input_ids"][0].tolist()
        probes = [_render(turns)["input_ids"][0].tolist() for turns in _probed(prompt, completion)]
        start = _own_start(prompt_ids, full_ids, probes)
    else:
        inputs = processor(
            text=prompt + completion, images=list(images) or None, return_tensors="pt"
        )
        full_ids = inputs["input_ids"][0].tolist()
        start = len(prompt_ids)
    return inputs, [-100] * min(start, len(full_ids)) + full_ids[start:]


def _no_cache_kwargs(module: Any) -> dict[str, Any]:
    """Return ``{'use_cache': False}`` when ``module.forward`` accepts it."""
    try:
        sig = inspect.signature(module.forward)
    except (TypeError, ValueError, AttributeError):
        return {}
    if "use_cache" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return {"use_cache": False}
    return {}


def _image_nll(model: Any, examples: Any, device: str) -> list[tuple[float, int]]:
    """Per-row summed NLL and scored token count for multimodal rows, one sequence at a time."""
    import torch

    no_cache = _no_cache_kwargs(model)
    out: list[tuple[float, int]] = []
    with torch.no_grad():
        for inputs, labels in examples:
            fwd_inputs = inputs.to(device)
            extra = {k: v for k, v in no_cache.items() if k not in fwd_inputs}
            logits = model(**fwd_inputs, **extra).logits[0]
            targets = torch.tensor(labels[1:], device=logits.device)
            losses = torch.nn.functional.cross_entropy(
                logits[:-1, :].float(), targets, ignore_index=-100, reduction="none"
            )
            out.append((losses.sum().item(), int((targets != -100).sum().item())))
    return out


def _padded(examples: Sequence[tuple[list[int], list[int]]], batch_size: int, pad: int) -> Any:
    """Yield right-padded ``(input_ids, attention_mask, labels)`` CPU batches."""
    import torch

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        width = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        for i, (ids, lab) in enumerate(batch):
            input_ids[i, : len(ids)] = torch.tensor(ids)
            attention[i, : len(ids)] = 1
            labels[i, : len(lab)] = torch.tensor(lab)
        yield input_ids, attention, labels


def completion_nll(
    model: Any, examples: Any, batch_size: int, device: str, pad: int
) -> tuple[list[tuple[float, int]], float]:
    """Summed completion NLL and token counts in right-padded batches, row-by-row float32 CE."""
    import torch

    no_cache = _no_cache_kwargs(model)
    out: list[tuple[float, int]] = []
    total = 0.0
    with torch.no_grad():
        for input_ids, attention, labels in _padded(examples, batch_size, pad):
            logits = model(
                input_ids=input_ids.to(device), attention_mask=attention.to(device), **no_cache
            ).logits
            targets = labels[:, 1:].to(device)
            losses = torch.stack(
                [
                    torch.nn.functional.cross_entropy(
                        logits[row, :-1, :].float(),
                        targets[row],
                        ignore_index=-100,
                        reduction="none",
                    )
                    for row in range(len(input_ids))
                ]
            )
            counted = (targets != -100).sum(dim=1)
            row_sums = losses.sum(dim=1)
            out.extend(zip(row_sums.tolist(), counted.tolist(), strict=True))
            total += row_sums.sum().item()
    return out, total


def _fused_nll_parts(model: Any) -> tuple[Any, Any] | None:
    """Return ``(backbone, head)`` when trait checks allow fused linear cross-entropy on CUDA."""
    import torch

    unwrapped = model
    peft_cfg = getattr(model, "peft_config", None)
    if peft_cfg is not None:
        active = getattr(model, "active_adapter", None)
        if (
            isinstance(peft_cfg, Mapping)
            and active in peft_cfg
            and getattr(peft_cfg[active], "is_prompt_learning", False)
        ):
            return None
        if hasattr(model, "get_base_model"):
            unwrapped = model.get_base_model()

    cfg = getattr(unwrapped, "config", None)
    if cfg is None or getattr(cfg, "is_encoder_decoder", False):
        return None
    if hasattr(unwrapped, "vision_tower") or hasattr(unwrapped, "visual"):
        return None
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    if getattr(text_cfg, "final_logit_softcapping", None) is not None or getattr(
        text_cfg, "output_router_logits", False
    ):
        return None
    for scale_attr in ("logit_scale", "output_multiplier", "lm_head_multiplier", "logits_scaling"):
        scale_val = getattr(text_cfg, scale_attr, None)
        if (
            isinstance(scale_val, (int, float))
            and not isinstance(scale_val, bool)
            and scale_val != 1.0
        ):
            return None
    if not hasattr(unwrapped, "get_output_embeddings"):
        return None
    head = unwrapped.get_output_embeddings()
    try:
        from actuator.adapters.trl.fastpath.gguf_packed import is_gguf_output_head

        if is_gguf_output_head(head):
            return None
    except ImportError:
        pass
    if type(head) is not torch.nn.Linear:
        return None
    weight = getattr(head, "weight", None)
    if (
        weight is None
        or weight.device.type != "cuda"
        or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    backbone = getattr(unwrapped, "base_model", None)
    return (backbone, head) if (backbone is not None and backbone is not unwrapped) else None


def _import_liger_ce() -> Any:
    try:
        from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

        return liger_fused_linear_cross_entropy
    except ImportError:
        return None


def _scatter_token_losses(
    token_losses_f32: Any, flat_kept: Any, idx: Any, targets_shape: Any, counted: Any
) -> list[tuple[float, int]]:
    row_sums = (
        token_losses_f32.new_zeros(flat_kept.shape)
        .index_copy(0, idx, token_losses_f32)
        .view(targets_shape)
        .sum(dim=1)
    )
    return list(zip(row_sums.tolist(), counted.tolist(), strict=True))


def _packed_gguf_completion_nll(
    model: Any,
    examples: Sequence[tuple[list[int], list[int]]],
    batch_size: int,
    device: str,
    pad: int,
    *,
    chunk_size: int = 128,
) -> list[tuple[float, int]] | None:
    """Chunked no-grad completion NLL for packed-GGUF ``ActuatorGGUFOutputHead`` models."""
    try:
        from actuator.adapters.trl.fastpath.gguf_packed import is_gguf_output_head
    except ImportError:
        return None

    unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = (
        unwrapped.get_output_embeddings() if hasattr(unwrapped, "get_output_embeddings") else None
    )
    if head is None or not is_gguf_output_head(head):
        return None
    backbone = getattr(unwrapped, "model", None) or getattr(unwrapped, "base_model", None)
    if backbone is None or backbone is unwrapped:
        return None

    import torch
    import torch.nn.functional as F

    from actuator.adapters.trl.fastpath.loss import _project_packed_head_tiled, _softcap_of

    no_cache = _no_cache_kwargs(backbone)
    softcap = _softcap_of(unwrapped)
    scored: list[tuple[float, int]] = []
    with torch.no_grad():
        for input_ids, attention, labels in _padded(examples, batch_size, pad):
            backbone_out = backbone(
                input_ids=input_ids.to(device), attention_mask=attention.to(device), **no_cache
            )
            last_hidden = getattr(backbone_out, "last_hidden_state", None)
            if last_hidden is None:
                return None
            hidden = last_hidden[:, :-1]
            targets = labels[:, 1:].to(last_hidden.device)
            kept = targets != -100
            flat_kept = kept.reshape(-1)
            idx = torch.nonzero(flat_kept, as_tuple=False).squeeze(1)
            counted = kept.sum(dim=1)
            if idx.numel() == 0:
                scored.extend((0.0, 0) for _ in range(targets.size(0)))
                continue
            hidden_kept = hidden.reshape(-1, hidden.shape[-1]).index_select(0, idx)
            targets_kept = targets.reshape(-1).index_select(0, idx)
            loss_parts = [
                F.cross_entropy(
                    _project_packed_head_tiled(
                        head, hidden_kept[s : s + chunk_size], softcap=softcap or None
                    ),
                    targets_kept[s : s + chunk_size],
                    ignore_index=-100,
                    reduction="none",
                )
                for s in range(0, hidden_kept.size(0), chunk_size)
            ]
            scored.extend(
                _scatter_token_losses(
                    torch.cat(loss_parts, dim=0), flat_kept, idx, targets.shape, counted
                )
            )
    return scored


def _fused_completion_nll(
    model: Any,
    examples: Sequence[tuple[list[int], list[int]]],
    batch_size: int,
    device: str,
    pad: int,
) -> list[tuple[float, int]] | None:
    """Single-pass Triton or Liger fused linear CE over compacted completion tokens on CUDA."""
    if not str(device).startswith("cuda"):
        return None
    parts = _fused_nll_parts(model)
    if parts is None:
        return _packed_gguf_completion_nll(model, examples, batch_size, device, pad)
    backbone, head = parts
    import importlib.util

    import torch

    from actuator.adapters.trl.fastpath.attention import _HOST_RIGHT_PADDED

    at = head.weight.device
    probe_key = (at, head.weight.dtype, int(head.weight.size(0)))
    use_triton = (
        at.type == "cuda"
        and getattr(head, "bias", None) is None
        and importlib.util.find_spec("triton") is not None
    )
    fp_loss: Any = None
    if use_triton:
        from actuator.adapters.trl.fastpath import loss as fp_loss

        probed = _TRITON_NLL_PROBED.get(probe_key)
        if probed is None:
            probed = fp_loss._trial(head.weight.dtype, head.weight.size(0), at) is None
            _TRITON_NLL_PROBED[probe_key] = probed
        use_triton = probed
    liger_fn = None if use_triton else _import_liger_ce()
    if not use_triton and liger_fn is None:
        return None

    no_cache = _no_cache_kwargs(backbone)
    order = (
        sorted(range(len(examples)), key=lambda i: len(examples[i][0]), reverse=True)
        if len(examples) > batch_size
        else None
    )
    ordered = [examples[i] for i in order] if order is not None else examples
    scored: list[tuple[float, int]] = []

    with torch.no_grad():
        for input_ids, attention, labels in _padded(ordered, batch_size, pad):
            dev_ids = input_ids.to(device)
            dev_attn = attention.to(device)
            if isinstance(dev_attn, torch.Tensor):
                setattr(dev_attn, _HOST_RIGHT_PADDED, (True, dev_attn._version))
            last_hidden = getattr(
                backbone(input_ids=dev_ids, attention_mask=dev_attn, **no_cache),
                "last_hidden_state",
                None,
            )
            if last_hidden is None:
                return None
            hidden = last_hidden[:, :-1].to(device=at, dtype=head.weight.dtype)
            targets = labels[:, 1:].to(at)
            kept = targets != -100
            flat_kept = kept.reshape(-1)
            idx = torch.nonzero(flat_kept, as_tuple=False).squeeze(1)
            counted = kept.sum(dim=1)
            if idx.numel() == 0:
                scored.extend((0.0, 0) for _ in range(targets.size(0)))
                continue
            hidden_kept = hidden.reshape(-1, hidden.shape[-1]).index_select(0, idx)
            targets_kept = targets.reshape(-1).index_select(0, idx)
            with torch.cuda.device(at):
                if use_triton:
                    try:
                        token_losses = fp_loss.fused_token_nll(
                            hidden_kept, head.weight, targets_kept
                        )
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except Exception as exc:
                        logger.debug(
                            "Triton fused_token_nll failed (%s); falling back to Liger/unfused", exc
                        )
                        _TRITON_NLL_PROBED[probe_key] = False
                        use_triton = False
                        liger_fn = _import_liger_ce()
                        if liger_fn is None:
                            return None
                        token_losses = liger_fn(
                            hidden_kept,
                            head.weight,
                            targets_kept,
                            head.bias,
                            ignore_index=-100,
                            reduction="none",
                        )
                else:
                    token_losses = liger_fn(
                        hidden_kept,
                        head.weight,
                        targets_kept,
                        head.bias,
                        ignore_index=-100,
                        reduction="none",
                    )
            scored.extend(
                _scatter_token_losses(token_losses.float(), flat_kept, idx, targets.shape, counted)
            )

    if order is None:
        return scored
    restored: list[tuple[float, int]] = [(0.0, 0)] * len(examples)
    for pos, orig_idx in enumerate(order):
        restored[orig_idx] = scored[pos]
    return restored


def _eos_token_ids(model: Any, tokenizer: Any) -> set[int]:
    found: set[int] = set()
    for raw in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(raw, int):
            found.add(raw)
        elif isinstance(raw, (list, tuple, set)):
            found.update(item for item in raw if isinstance(item, int))
    return found


def _decode_generated_seqs(
    tokenizer: Any, seq_list: Sequence[list[int]], eos_ids: set[int]
) -> tuple[list[str], list[bool]]:
    out_t = []
    out_e = []
    for ids in seq_list:
        stop_at = next((idx for idx, tok in enumerate(ids) if tok in eos_ids), None)
        if stop_at is not None:
            ids = ids[:stop_at]
            out_e.append(True)
        else:
            out_e.append(False)
        out_t.append(tokenizer.decode(ids, skip_special_tokens=True))
    return out_t, out_e


def _greedy_kv_chunk(
    model: Any,
    tokenizer: Any,
    prompts: list[list[int]],
    config: Any,
    *,
    max_new_tokens: int,
    context: float,
    device: Any,
    kv_mode: str,
    cache_kw: str,
    eos_ids: set[int],
) -> tuple[list[str], list[bool]]:
    import torch

    from actuator.adapters.inference.kv_cache import (
        CompressedKVCache,
        partition_equal_length_groups,
    )

    batch_texts = [""] * len(prompts)
    batch_eos = [False] * len(prompts)
    for idxs in partition_equal_length_groups(prompts, by_identity=False):
        width = len(prompts[idxs[0]])
        room = (
            int(min(max_new_tokens, context - width)) if context != float("inf") else max_new_tokens
        )
        if room <= 0:
            continue
        config.max_new_tokens = room
        group_ids = torch.tensor([prompts[i] for i in idxs], dtype=torch.long, device=device)
        generated = model.generate(
            input_ids=group_ids,
            attention_mask=torch.ones_like(group_ids),
            generation_config=config,
            cache_implementation=None,
            **{cache_kw: CompressedKVCache(mode=kv_mode, model=model)},
        )[:, width:].tolist()
        g_texts, g_eos = _decode_generated_seqs(tokenizer, generated, eos_ids)
        for local_i, orig_i in enumerate(idxs):
            batch_texts[orig_i], batch_eos[orig_i] = g_texts[local_i], g_eos[local_i]
    return batch_texts, batch_eos


def _greedy_detailed(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int,
    batch_size: int,
    device: Any,
    sampled: bool = False,
    processor: Any = None,
    kv_cache: str | None = None,
) -> tuple[list[str], list[bool], dict[str, Any]]:
    """Greedy (or GRPO-sampled) completions plus per-example EOS termination flags."""
    import torch
    from transformers import GenerationConfig

    from actuator.adapters.inference.transformers import GRPO_SAMPLING

    kv_mode: str | None = None
    if kv_cache is not None:
        from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

        kv_mode = normalize_kv_cache_mode(kv_cache)

    eos_raw = getattr(tokenizer, "eos_token_id", None)
    eos_ids = _eos_token_ids(model, tokenizer)
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = eos_raw[0] if isinstance(eos_raw, (list, tuple)) and eos_raw else (eos_raw or 0)
    settings: dict[str, Any] = {
        "do_sample": False,
        "num_beams": 1,
        "repetition_penalty": 1.0,
        "max_new_tokens": max_new_tokens,
        "eos_token_id": list(sorted(eos_ids)) if len(eos_ids) > 1 else eos_raw,
        "pad_token_id": pad,
        **(GRPO_SAMPLING if sampled else {}),
    }
    config = GenerationConfig(**settings)
    if kv_mode is not None:
        config.cache_implementation = None
        if hasattr(config, "cache_config"):
            config.cache_config = None
        config.use_cache = True
    context = _context(model)
    texts: list[str] = []
    eos_stopped: list[bool] = []
    prev_attn = None
    attn_swapped = False
    cache_kw = "past_key_values"
    if kv_mode is not None:
        from actuator.adapters.inference.kv_cache import (
            CompressedKVCache,
            cache_generate_kwarg,
            enable_compressed_kv_attention,
            restore_attn_implementation,
        )

        prev_attn = enable_compressed_kv_attention(model)
        attn_swapped = True
        cache_kw = cache_generate_kwarg(model)

    step = 1 if processor is not None else batch_size
    try:
        with torch.no_grad():
            for start in range(0, len(rows), step):
                chunk_rows = rows[start : start + step]
                if processor is not None:
                    inputs = _asked(processor, chunk_rows[0]).to(device)
                    width = inputs["input_ids"].shape[1]
                    room = (
                        int(min(max_new_tokens, context - width))
                        if context != float("inf")
                        else max_new_tokens
                    )
                    config.max_new_tokens = room
                    extra_gen = (
                        {
                            cache_kw: CompressedKVCache(mode=kv_mode, model=model),
                            "cache_implementation": None,
                        }
                        if kv_mode is not None
                        else {}
                    )
                    generated = (
                        model.generate(**inputs, generation_config=config, **extra_gen)[
                            :, width:
                        ].tolist()
                        if room > 0
                        else [[]]
                    )
                    c_texts, c_eos = _decode_generated_seqs(tokenizer, generated, eos_ids)
                    texts.extend(c_texts)
                    eos_stopped.extend(c_eos)
                    continue

                prompts = [
                    _rendered(
                        tokenizer,
                        row["prompt"],
                        add_generation_prompt=True,
                        tools=_tools(row),
                        **(row.get("chat_template_kwargs") or {}),
                    )
                    if isinstance(row["prompt"], list)
                    else tokenizer(row["prompt"])["input_ids"]
                    for row in chunk_rows
                ]
                if kv_mode is not None:
                    c_texts, c_eos = _greedy_kv_chunk(
                        model,
                        tokenizer,
                        prompts,
                        config,
                        max_new_tokens=max_new_tokens,
                        context=context,
                        device=device,
                        kv_mode=kv_mode,
                        cache_kw=cache_kw,
                        eos_ids=eos_ids,
                    )
                    texts.extend(c_texts)
                    eos_stopped.extend(c_eos)
                    continue

                width = max(len(ids) for ids in prompts)
                room = (
                    int(min(max_new_tokens, context - width))
                    if context != float("inf")
                    else max_new_tokens
                )
                if room < max_new_tokens and len(prompts) > 1:
                    for row in chunk_rows:
                        alone, alone_eos, _ = _greedy_detailed(
                            model,
                            tokenizer,
                            [row],
                            max_new_tokens=max_new_tokens,
                            batch_size=1,
                            device=device,
                            sampled=sampled,
                        )
                        texts.extend(alone)
                        eos_stopped.extend(alone_eos)
                    continue
                input_ids = torch.full((len(prompts), width), pad, dtype=torch.long)
                attention = torch.zeros((len(prompts), width), dtype=torch.long)
                for i, ids in enumerate(prompts):
                    input_ids[i, width - len(ids) :] = torch.tensor(ids)
                    attention[i, width - len(ids) :] = 1
                config.max_new_tokens = room
                generated = (
                    model.generate(
                        input_ids=input_ids.to(device),
                        attention_mask=attention.to(device),
                        generation_config=config,
                    )[:, width:].tolist()
                    if room > 0
                    else [[]]
                )
                c_texts, c_eos = _decode_generated_seqs(tokenizer, generated, eos_ids)
                texts.extend(c_texts)
                eos_stopped.extend(c_eos)
    finally:
        if attn_swapped:
            restore_attn_implementation(model, prev_attn)
    return texts, eos_stopped, settings

"""Native local generation, independent of any trainer's loaded model.

Reuses Transformers generation and LM Format Enforcer's public hook. Greedy prompts are
generated in left-padded batches of the profile's batch size (``evaluation.batch_size``,
:data:`~actuator.eval.runtime.DEFAULT_BATCH_SIZE` when undeclared); concurrency is one. It
is not a serving engine.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import math
import platform
import resource
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from actuator.actuators.export import ExportArtifact, inspect_artifact
from actuator.audit.provenance import config_digest
from actuator.errors import ActuatorRefusal
from actuator.eval.runtime import RuntimeProfile
from actuator.probes import ProbePack

_LOGGER = logging.getLogger(__name__)
GRPO_SAMPLING: dict[str, Any] = {
    "do_sample": True,
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": None,
    "repetition_penalty": 1.0,
}
"""How TRL 1.14.2's GRPO samples its completions on transformers (``grpo_trainer.py:1115-1127``,
the ``GRPOConfig`` defaults ``grpo_config.py:527-570``; ``top_k`` 0 turns top-k off). Used where
a measurement or a data step samples the way GRPO will: the held-out ``reward`` check's
``evaluation.samples`` (``measure.greedy``) and ``actuator data filter``
(:mod:`actuator.data.generate`)."""


def adapter_base(
    model: str, *, revision: str | None = None, local_files_only: bool = False
) -> tuple[str, str | None] | None:
    """``(base_model, base_revision)`` when ``model`` is a LoRA adapter without its own
    ``config.json``, else ``None``: the one rule chat, judging, export and the app's screens
    find an adapter's original by.

    A run's adapter folder (a run's receipt beside it: ``export-adapter``, the default's model,
    or a held run's ``adapter``) goes onto the model its run started from as its receipt records
    it, pinned (:func:`_run_original`); PEFT's ``adapter_config.json`` names that model without
    its revision (``adapters/trl/methods`` ``_name_by_snapshot``). Any other adapter, a folder or a
    Hub repository (transformers' own ``find_adapter_config_file``, only with PEFT installed, as
    its auto classes and pipeline resolve one, 5.15.1 ``models/auto/auto_factory.py:299-343``,
    ``pipelines/__init__.py:908-933``), goes onto the base its configuration names, at its
    ``revision`` where it records one. Pinned ``owner/repo@sha`` strings are split by
    :func:`actuator.recipes.schema.hub_source` so ``AutoConfig.from_pretrained`` and
    ``from_pretrained`` never crash with ``HFValidationError``.
    """
    from actuator.recipes.schema import hub_source

    source, rev = (model, revision) if revision is not None else hub_source(model)
    local = Path(source)
    cfg: Mapping[str, Any] | None = None
    if local.is_dir():
        if (local / "config.json").is_file():
            return None
        cfg_file = local / "adapter_config.json"
        if not cfg_file.is_file():
            return None
        recorded = _run_original(local)
        if recorded is not None:
            return hub_source(recorded)
        with cfg_file.open(encoding="utf-8") as stream:
            cfg = json.load(stream)
    else:
        try:
            from transformers.utils import is_peft_available
            from transformers.utils.peft_utils import find_adapter_config_file
        except ImportError:  # no transformers here: nothing can load an adapter by its name
            return None
        if is_peft_available():
            found = find_adapter_config_file(
                source, revision=rev, local_files_only=local_files_only
            )
            if found is not None:
                with open(found, encoding="utf-8") as stream:
                    cfg = json.load(stream)
    if not isinstance(cfg, Mapping) or not cfg.get("base_model_name_or_path"):
        return None
    base_source, base_rev = hub_source(str(cfg["base_model_name_or_path"]))
    if base_rev is None and cfg.get("revision"):
        base_rev = str(cfg["revision"])
    return base_source, base_rev


def _run_original(adapter: Path) -> str | None:
    """The model the run whose receipt sits beside ``adapter`` started from, as that receipt
    records it: ``provenance.original_sources``' ``model`` ``effective`` (the commit preparation
    resolved, ``owner/repo@sha``, or the path), else ``run.model``; ``None`` where there is no
    readable receipt naming one."""
    try:
        receipt = json.loads((adapter.parent / "receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(receipt, dict):
        return None
    sources = (receipt.get("provenance") or {}).get("original_sources") or {}
    record = sources.get("model") if isinstance(sources, dict) else None
    for found in (
        record.get("effective") if isinstance(record, dict) else None,
        (receipt.get("run") or {}).get("model"),
    ):
        if isinstance(found, str) and found:
            return found
    return None


def named(base: tuple[str, str | None]) -> str:
    """A model as Actuator names one, ``owner/repo@revision`` where its revision is known, from
    :func:`adapter_base`'s pair (``recipes.schema.hub_source`` reads it back)."""
    name, revision = base
    return f"{name}@{revision}" if revision else name


def model_config(
    model: str, *, revision: str | None = None, local_files_only: bool = False, **shared: Any
) -> tuple[Any, str]:
    """``(the configuration model loads with, where it was read)``, for the classes
    :func:`~actuator.adapters.loading.loaders` gives. ``model`` itself, or, for a LoRA adapter
    (a folder or Hub repository holding an adapter configuration) with no ``config.json`` of its
    own, its original by the one rule (:func:`adapter_base`, with any ``@revision`` split via
    :func:`~actuator.recipes.schema.hub_source`). ``model`` itself is still what loads.
    ``shared``: the load option the configuration shares with the model (``trust_remote_code``,
    :func:`~actuator.adapters.inference.chat.shared_options`)."""
    from transformers import AutoConfig

    from actuator.recipes.schema import hub_source

    source, rev = (model, revision) if revision is not None else hub_source(model)
    resolved_base = adapter_base(source, revision=rev, local_files_only=local_files_only)
    if resolved_base is not None:
        source, rev = resolved_base
    config = AutoConfig.from_pretrained(
        source, revision=rev, local_files_only=local_files_only, **shared
    )
    return config, source


def context(config: Any) -> float:
    """The tokens the context of a model with configuration ``config`` holds, prompt and answer
    together: the length its text configuration declares, unless that holds ``rope_parameters``,
    transformers' rotary parameters. Rotary positions are computed at any length, so transformers'
    ``generate`` and ``transformers serve`` run such a model past the length it declares, and so is
    it here; positions looked up in a table (GPT-2, OPT) end with it. The length is
    ``max_position_embeddings`` (GPT-2's ``n_positions`` by the same name), the attribute
    transformers' own generation ends a sequence at where it is asked for no length (5.15.1
    ``generation/utils.py:1745-1749``), else ``max_seq_len``, MPT's name for it; no other causal or
    image-text configuration of transformers 5.15.1 declares its length by that name alone, and vLLM
    reads both (0.30.0 ``transformers_utils/model_arch_config_convertor.py:394-419``). No limit
    where a config declares none (Mamba, BLOOM) or says it has none (XLNet's ``-1``). The cost: a
    model that declares a length with neither a table nor ``rope_parameters`` (Jamba, Nemotron-H) is
    bounded by it."""
    text = config.get_text_config()
    if getattr(text, "rope_parameters", None):
        return float("inf")
    declared = getattr(text, "max_position_embeddings", None)
    if declared is None:
        declared = getattr(text, "max_seq_len", None)
    return declared if declared and declared > 0 else float("inf")


def room(config: Any, prompt: int, asked: int) -> int:
    """How many new tokens a model with configuration ``config`` is asked for after a prompt of
    ``prompt`` tokens, which is kept whole: ``asked``, or what the prompt leaves of the model's
    :func:`context` where that is less. Below 1 the prompt fills the context, and the model is not
    asked."""
    return int(min(asked, context(config) - prompt))


class NoRoom(ActuatorRefusal):
    """The refusal where ``what``, ``prompt`` tokens long, fills the context of ``model``, made
    before the model is asked; ``then`` is what to do."""

    def __init__(self, model: Any, config: Any, what: str, prompt: int, then: str) -> None:
        super().__init__(
            f"{what} is {prompt:,} tokens long and the context of {model} holds "
            f"{context(config):,}, so there is no room for a reply: {then}."
        )


def _new_tokens(
    model: Any,
    tokenizer: Any,
    ids: Sequence[list[int]],
    asked: int,
    *,
    kv_cache: str | None = None,
    kv_cache_stats: dict[str, int] | None = None,
    **options: Any,
) -> list[list[int]]:
    """What ``model`` generates after each of the prompts ``ids``, in one left-padded batch, each
    asked for ``asked`` new tokens. Where its :func:`room` is less, the batch's prompts are asked
    one at a time, so each is bound by its own length, as the held-out measurement asks them
    (``adapters/trl/measure.py`` ``greedy``); a prompt that fills the context gets no token.

    When ``kv_cache`` (``"int4"`` or ``"int3"``) is enabled, prompts are partitioned into
    equal-length zero-padding sub-batches with a fresh :class:`CompressedKVCache` per sub-batch
    so ``attention_mask`` stays all-ones and Triton Split-K stays active without FP32 fallback."""
    if kv_cache is not None:
        import torch

        from actuator.adapters.inference.kv_cache import (
            CompressedKVCache,
            cache_generate_kwarg,
            partition_equal_length_groups,
        )

        groups = partition_equal_length_groups(ids, by_identity=False)
        out_rows: list[list[int]] = [[] for _ in range(len(ids))]
        cache_kw = cache_generate_kwarg(model)
        for idxs in groups:
            width = len(ids[idxs[0]])
            left = room(model.config, width, asked)
            if left < 1:
                continue
            group_ids = torch.tensor([ids[i] for i in idxs], dtype=torch.long, device=model.device)
            group_mask = torch.ones_like(group_ids)
            cache = CompressedKVCache(mode=kv_cache, model=model)
            gen_opts = {
                **options,
                cache_kw: cache,
                "cache_implementation": None,
                "use_cache": True,
            }
            generated = model.generate(
                input_ids=group_ids,
                attention_mask=group_mask,
                max_new_tokens=left,
                pad_token_id=tokenizer.pad_token_id,
                **gen_opts,
            )
            if kv_cache_stats is not None:
                kv_cache_stats["sub_batches"] = kv_cache_stats.get("sub_batches", 0) + 1
                stats = getattr(cache, "stats_counter", None)
                if isinstance(stats, Mapping):
                    for k in (
                        "prefill_sdpa_calls",
                        "fused_decode_calls",
                        "deq_sdpa_calls",
                        "passthrough_calls",
                    ):
                        kv_cache_stats[k] = kv_cache_stats.get(k, 0) + int(stats.get(k, 0))
            tails = generated[:, width:].tolist()
            for local_i, orig_i in enumerate(idxs):
                out_rows[orig_i] = tails[local_i]
        return out_rows

    width = max(len(prompt) for prompt in ids)
    left = room(model.config, width, asked)
    if left < asked and len(ids) > 1:
        return [
            row
            for prompt in ids
            for row in _new_tokens(model, tokenizer, [prompt], asked, **options)
        ]
    if left < 1:
        return [[]]
    inputs = tokenizer.pad(
        {"input_ids": list(ids)}, padding=True, padding_side="left", return_tensors="pt"
    ).to(model.device)  # the first placed module's device, the embeddings'
    output = model.generate(
        **inputs, max_new_tokens=left, pad_token_id=tokenizer.pad_token_id, **options
    )
    return output[:, width:].tolist()


def _sync(device: str) -> None:
    import torch

    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def _generation_setup(tokenizer: Any, profile: RuntimeProfile, packs: Mapping[str, ProbePack]):
    if set(profile.grammar_schemas) - set(packs):
        raise ValueError("grammar names a pack not present in this workload")
    if not profile.grammar_schemas:
        return {}, lambda name: {}
    try:
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import (
            build_token_enforcer_tokenizer_data,
            build_transformers_prefix_allowed_tokens_fn,
        )
    except ImportError as exc:
        from actuator.errors import ActuatorRefusal

        raise ActuatorRefusal(
            "Grammar-constrained generation requires lm-format-enforcer, which is not installed "
            "here. Install it with: pip install lm-format-enforcer"
        ) from exc

    # Validate schemas before serving any scored requests.
    for schema in profile.grammar_schemas.values():
        JsonSchemaParser(schema)
    data = build_token_enforcer_tokenizer_data(tokenizer)
    dependency = importlib.metadata.distribution("lm-format-enforcer")
    identity = {
        "lm-format-enforcer": {
            "version": dependency.version,
            "installation": json.loads(dependency.read_text("direct_url.json") or "null"),
        }
    }

    def options(name: str) -> dict[str, Any]:
        schema = profile.grammar_schemas.get(name)
        if schema is None:
            return {}
        return {
            "prefix_allowed_tokens_fn": build_transformers_prefix_allowed_tokens_fn(
                data,
                JsonSchemaParser(schema),
            )
        }

    return identity, options


def batch_size_for(profile: RuntimeProfile, pack: str) -> int:
    """Prompts generated together for ``pack``: the profile's batch size, but one at a time
    for a pack the profile constrains with a grammar. LM Format Enforcer follows each sequence
    through ``prefix_allowed_tokens_fn`` by its token prefix (lm-format-enforcer 0.11.3
    ``tokenenforcer.py:74-96``); a batched sequence that ends early keeps being extended with
    padding, a continuation the one-request grammar path never produces, so grammar packs keep
    the one-request path."""
    return 1 if pack in profile.grammar_schemas else profile.batch


def _reads_thinking(tokenizer: Any) -> bool:
    """Whether ``tokenizer``'s chat template reads ``enable_thinking``, using transformers'
    template variable inspection (same rule as ``adapters/trl/appliance.reads_thinking``)."""
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, dict):
        template = template.get("default")
    if not template:
        return False
    try:
        from transformers.utils.chat_template_utils import _get_template_variables

        return "enable_thinking" in _get_template_variables(template)
    except ImportError:
        return "enable_thinking" in str(template)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Unreadable chat template for enable_thinking check: %s", exc)
        return False


def _apply_chat_template(
    tokenizer: Any,
    turns: Any,
    *,
    enable_thinking: bool | None = None,
    **kwargs: Any,
) -> Any:
    """Apply ``tokenizer``'s chat template, passing ``enable_thinking`` only when supported."""
    if enable_thinking is not None and _reads_thinking(tokenizer):
        try:
            return tokenizer.apply_chat_template(turns, enable_thinking=enable_thinking, **kwargs)
        except TypeError:
            pass
    return tokenizer.apply_chat_template(turns, **kwargs)


def generate_rows(
    model: Any,
    tokenizer: Any,
    packs: Mapping[str, ProbePack],
    profile: RuntimeProfile,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Same generation profile for in-memory stage scoring and independent serving.

    Greedy, in left-padded batches of :func:`batch_size_for` prompts, each prompt rendered
    and tokenized on its own and padded by the tokenizer's own ``pad`` (the pad token set to
    the end-of-sequence token when the tokenizer has none, as the appliance's trainer sets
    it). A row's ``seconds`` is its batch's wall time: rendering, tokenization, constraints,
    generation and decoding, which every request in the batch waited for. Its
    ``output_tokens`` stop at the first end-of-sequence token; the padding after a sequence
    that ended early is not output. A prompt is asked for no more than it leaves of the model's
    context, and one that fills it is answered with nothing (:func:`_new_tokens`). Grammar
    vocabulary setup and explicit warm-up are recorded separately.
    """
    import torch
    from transformers.trainer_utils import align_special_tokens

    if not packs or any(not p.prompts for p in packs.values()):
        raise ValueError("runtime workload must contain nonempty probe packs")
    setup_started = time.perf_counter()
    # Native Trainer performs this before training. Apply the same tokenizer
    # policy to reference and candidate evaluation, preserving all stop tokens.
    align_special_tokens(model, tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dependencies, options = _generation_setup(tokenizer, profile, packs)
    # The tokens generate() itself ends a sequence on; past one, a batched row is padding.
    stops = model.generation_config.eos_token_id
    stops = {stops} if isinstance(stops, int) else set(stops or ())
    setup_seconds = time.perf_counter() - setup_started

    def encode(probe, chat: bool) -> list[int]:
        # A pack asked in chat form (``ProbePack.chat``: refusals) is, where the model has a
        # chat template, whatever the profile says: an assistant declines only in its own form.
        if profile.apply_chat_template or (chat and tokenizer.chat_template is not None):
            return list(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": probe.text}],
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                )["input_ids"]
            )
        return list(tokenizer(probe.text, truncation=False)["input_ids"])

    kv_mode: str | None = None
    kv_stats: dict[str, int] | None = None
    if profile.kv_cache is not None:
        from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

        kv_mode = normalize_kv_cache_mode(profile.kv_cache)
        if kv_mode is not None:
            kv_stats = {
                "prefill_sdpa_calls": 0,
                "fused_decode_calls": 0,
                "deq_sdpa_calls": 0,
                "passthrough_calls": 0,
                "sub_batches": 0,
            }

    def generate(name, probes):
        _sync(profile.device)
        tick = time.perf_counter()
        ids = [encode(probe, packs[name].chat) for probe in probes]
        output = _new_tokens(
            model,
            tokenizer,
            ids,
            profile.max_new_tokens,
            do_sample=False,
            kv_cache=kv_mode,
            kv_cache_stats=kv_stats,
            **options(name),
        )
        rows = []
        for probe, prompt, generated in zip(probes, ids, output):
            ended = next(
                (i + 1 for i, token in enumerate(generated) if token in stops), len(generated)
            )
            rows.append(
                {
                    "pack": name,
                    "id": probe.id,
                    "completion": tokenizer.decode(generated[:ended], skip_special_tokens=True),
                    "input_tokens": len(prompt),
                    "output_tokens": ended,
                }
            )
        _sync(profile.device)
        seconds = time.perf_counter() - tick
        return [{**row, "seconds": seconds} for row in rows]

    def batches(name, prompts):
        size = batch_size_for(profile, name)
        return (prompts[start : start + size] for start in range(0, len(prompts), size))

    was_training = model.training
    model.eval()
    prev_attn: str | None = None
    attn_swapped = False
    if kv_mode is not None:
        from actuator.adapters.inference.kv_cache import (
            enable_compressed_kv_attention,
            restore_attn_implementation,
        )

        prev_attn = enable_compressed_kv_attention(model)
        attn_swapped = True
    try:
        with torch.inference_mode():
            first_name, first_pack = next(iter(packs.items()))
            warm_started = time.perf_counter()
            for _ in range(profile.warmup_requests):
                generate(first_name, first_pack.prompts[:1])
            warm_seconds = time.perf_counter() - warm_started
            served_started = time.perf_counter()
            rows = [
                row
                for name, pack in packs.items()
                for probes in batches(name, pack.prompts)
                for row in generate(name, probes)
            ]
            served_seconds = time.perf_counter() - served_started
    finally:
        if attn_swapped:
            restore_attn_implementation(model, prev_attn)
        model.train(was_training)
    timing_out: dict[str, Any] = {
        "dependencies": dependencies,
        "setup_seconds": setup_seconds,
        "warmup_seconds": warm_seconds,
        "serving_seconds": served_seconds,
    }
    if kv_mode is not None and kv_stats is not None:
        timing_out["kv_cache"] = {"mode": kv_mode, **kv_stats}
    return rows, timing_out


def chat_completer(
    model: str,
    max_new_tokens: int,
    prompts: Sequence[Any],
    *,
    batch_size: int | None = None,
    sampling: Mapping[str, Any] | None = None,
    enable_thinking: bool | None = None,
) -> Callable[[Sequence[Any], int], list[str]]:
    """``complete(prompts, seed)``: each prompt as one user turn (or, given as chat turns, as
    those turns) through the tokenizer's chat template, answered with the model's own sampling
    defaults (``actuator data generate``'s local backend), or ``sampling``'s settings where given
    (:data:`GRPO_SAMPLING`, ``actuator data filter``), in left-padded batches of ``batch_size``
    prompts (``None``: :data:`~actuator.eval.runtime.DEFAULT_BATCH_SIZE`), the path
    :func:`generate_rows` takes;
    ``seed`` is set once per call, so a call's answers reproduce for the same prompts, seed
    and batch size. Each prompt is asked for ``max_new_tokens``, or what it leaves of the model's
    context where that is less.

    ``prompts``: every prompt ``complete`` will be asked. Each is looked at here, before the first
    answer, where the model's context has an end, and one that fills it is refused, with how many
    do, since its answer, none, would be written as data: what vLLM's offline ``LLM.generate`` does,
    which adds every prompt, and refuses one that leaves no room for a token, before it generates
    any (vLLM 0.30.0 ``entrypoints/offline_utils.py:334-357``, ``:531-558``;
    ``v1/engine/input_processor.py:457``, ``:476``).

    The teacher is placed by transformers' ``device_map="auto"`` (accelerate's big-model
    placement, ``utils/modeling.py`` ``get_max_memory``, 1.14.0): the GPUs first, then the
    CPU, or Apple Silicon's GPU on a Mac, so a teacher larger than the card spills to the CPU
    instead of running out of memory; in the checkpoint's own dtype. It loads with the classes
    :func:`~actuator.adapters.loading.loaders` gives a load that belongs to no run and is given
    no images: a teacher answers text prompts only, so it loads as a causal language model with
    its tokenizer whatever it was trained on, and its configuration is not read for them. A
    teacher named by its LoRA adapter alone loads from where it is named, which transformers
    resolves to the base and the adapter."""
    import torch
    from transformers import set_seed

    from actuator.adapters.loading import loaders
    from actuator.eval.runtime import DEFAULT_BATCH_SIZE
    from actuator.recipes.schema import hub_source

    size = batch_size or DEFAULT_BATCH_SIZE
    source, revision = hub_source(model)
    model_class, tokenizer_class = loaders(None, None)  # no images: the configuration is not read
    tokenizer = tokenizer_class.from_pretrained(source, revision=revision)
    if tokenizer.pad_token is None:  # the trainer's rule, as generate_rows sets it
        tokenizer.pad_token = tokenizer.eos_token
    loaded = model_class.from_pretrained(source, revision=revision, device_map="auto").eval()

    def encode(prompt: Any) -> list[int]:
        turns = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        return list(
            _apply_chat_template(
                tokenizer,
                turns,
                enable_thinking=enable_thinking,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
            )["input_ids"]
        )

    full = []
    for prompt in prompts if context(loaded.config) < float("inf") else ():
        try:
            length = len(encode(prompt))
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Skipping context preflight for unrenderable prompt: %s", exc)
            length = 0
        if room(loaded.config, length, 1) < 1:
            text = prompt[-1]["content"] if isinstance(prompt, list) else prompt
            full.append((length, str(text)[-60:]))
    if full:
        length, ends = max(full)
        what = f"Too long: {len(full)} of {len(prompts)} prompts; the longest, which ends {ends!r},"
        then = "shorten every such prompt, or use a model with a longer context"
        raise NoRoom(model, loaded.config, what, length, then)

    def complete(prompts: Sequence[str], seed: int) -> list[str]:
        if isinstance(prompts, str):
            raise TypeError("complete takes a list of prompts, not one prompt")
        set_seed(seed)
        answers: list[str] = []
        with torch.inference_mode():
            for start in range(0, len(prompts), size):
                ids = [encode(prompt) for prompt in prompts[start : start + size]]
                output = _new_tokens(loaded, tokenizer, ids, max_new_tokens, **dict(sampling or {}))
                answers += tokenizer.batch_decode(output, skip_special_tokens=True)
        return answers

    return complete


def evaluate_transformers(
    artifact: ExportArtifact,
    tokenizer_artifact: ExportArtifact,
    packs: Mapping[str, ProbePack],
    profile: RuntimeProfile,
    *,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Measure in a fresh process so training allocations cannot contaminate RSS."""
    request = {
        "artifact": artifact.as_dict(),
        "tokenizer": tokenizer_artifact.as_dict(),
        "packs": {name: pack.as_dict() for name, pack in packs.items()},
        "profile": asdict(profile),
    }
    with tempfile.TemporaryDirectory(prefix="actuator-runtime-") as directory:
        config_path = Path(directory) / "request.json"
        output_path = Path(directory) / "report.json"
        config_path.write_text(json.dumps(request))
        process = subprocess.run(
            [sys.executable, "-m", __name__, str(config_path), str(output_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        if process.returncode == 0 and output_path.exists():
            return json.loads(output_path.read_text())
        return {
            "schema": "actuator.runtime.v1",
            "status": "failed",
            **request,
            "failures": [f"runtime process exited {process.returncode}: {process.stderr[-6000:]}"],
            "rows": [],
            "metrics": {},
            "scores": {},
        }


def _evaluate_loaded(
    artifact: ExportArtifact,
    tokenizer_artifact: ExportArtifact,
    packs: Mapping[str, ProbePack],
    profile: RuntimeProfile,
) -> dict[str, Any]:
    """Worker path: load exact bytes and retain a failed report on any failure."""
    report: dict[str, Any] = {
        "schema": "actuator.runtime.v1",
        "status": "failed",
        "artifact": artifact.as_dict(),
        "tokenizer": tokenizer_artifact.as_dict(),
        # The batch in force (grammar packs generate one at a time: batch_size_for).
        "profile": {
            **asdict(profile),
            "batch_size": profile.batch,
            "concurrency": 1,
            "do_sample": False,
            "truncation": False,
        },
        "runtime": {},
        "hardware": {},
        "rendering": {},
        "rows": [],
        "scores": {},
        "packs": {name: pack.as_dict() for name, pack in packs.items()},
        "metrics": {},
        "failures": [],
        "capabilities": {
            "engine": "transformers",
            "format": "backend-native",
            "completions": True,
            "teacher_forced_scoring": False,
            "full_distributions": False,
        },
    }

    def verify(identity):
        actual = inspect_artifact(identity.path, format_name=identity.format)
        if actual.digest != identity.digest or actual.files != identity.files:
            raise ValueError(f"artifact identity changed: {identity.path}")

    try:
        if profile.batch_only:  # `evaluation: {batch_size: N}` is a run's knob, not a runtime
            raise ValueError(
                "a runtime check needs a whole profile (engine_version, device, dtype, "
                "max_new_tokens), not batch_size alone"
            )
        if artifact.format != "backend-native":
            raise ValueError("this runtime adapter supports backend-native artifacts only")
        verify(artifact)
        verify(tokenizer_artifact)
        import torch
        from transformers import set_seed

        from actuator.adapters.loading import loaders

        versions = {n: importlib.metadata.version(n) for n in ("torch", "transformers")}
        report["runtime"] = versions
        if versions["transformers"] != profile.engine_version:
            raise ValueError("installed Transformers version differs from the declared runtime")
        if profile.device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("declared MPS device is unavailable")
        if profile.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("declared CUDA device is unavailable")
        report["hardware"] = {
            "device": profile.device,
            "system": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "host": platform.node(),
        }
        if platform.system() == "Darwin":
            chip = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            )
            report["hardware"]["device_name"] = chip.stdout.strip()
        if profile.device == "cuda":
            report["hardware"]["device_name"] = torch.cuda.get_device_name()
            torch.cuda.reset_peak_memory_stats()
        set_seed(profile.seed)
        tick = time.perf_counter()
        if not (Path(tokenizer_artifact.path) / "tokenizer_config.json").is_file():
            # Transformers 5.15 builds a one-token tokenizer from a config-only directory
            # instead of raising, and every prompt then encodes to nothing.
            raise ValueError(
                f"{tokenizer_artifact.path} holds no tokenizer (no tokenizer_config.json)"
            )
        # The classes loaders gives a load that belongs to no run and is given no images: the
        # probe packs are text, so the artifact loads as a causal language model with its
        # tokenizer, and its configuration is not read for them. An artifact that is a LoRA
        # adapter alone loads from its own path, which transformers resolves to its base and it.
        model_class, tokenizer_class = loaders(None, None)
        tokenizer = tokenizer_class.from_pretrained(tokenizer_artifact.path, local_files_only=True)
        base_info = adapter_base(artifact.path, local_files_only=True)
        if base_info is not None:
            base_name, base_rev = base_info
            model = model_class.from_pretrained(
                base_name,
                revision=base_rev,
                local_files_only=True,
                dtype=getattr(torch, profile.dtype),
            )
            model.load_adapter(artifact.path, local_files_only=True)
            model = model.to(profile.device).eval()
        else:
            model = (
                model_class.from_pretrained(
                    artifact.path,
                    local_files_only=True,
                    dtype=getattr(torch, profile.dtype),
                )
                .to(profile.device)
                .eval()
            )
        _sync(profile.device)
        report["load_seconds"] = time.perf_counter() - tick
        report["artifact_generation_config"] = model.generation_config.to_dict()
        report["rendering"] = {
            "chat_template": tokenizer.chat_template if profile.apply_chat_template else None,
            "vocabulary_digest": config_digest(tokenizer.get_vocab()),
            "special_tokens": tokenizer.special_tokens_map,
            "special_token_policy": "transformers.trainer_utils.align_special_tokens",
        }
        rows, timing = generate_rows(model, tokenizer, packs, profile)
        report["rendering"]["generation_config"] = model.generation_config.to_dict()
        report["rows"] = rows
        versions.update(timing.pop("dependencies"))
        report.update(timing)
        for name, pack in packs.items():
            report["scores"][name] = pack.score(
                [r["completion"] for r in rows if r["pack"] == name]
            ).as_dict()
        latencies = sorted(r["seconds"] for r in rows)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["metrics"] = {
            "p50_request_seconds": latencies[math.ceil(0.50 * len(rows)) - 1],
            "p95_request_seconds": latencies[math.ceil(0.95 * len(rows)) - 1],
            "requests_per_second": len(rows) / timing["serving_seconds"],
            "output_tokens_per_second": sum(r["output_tokens"] for r in rows)
            / timing["serving_seconds"],
            "peak_process_rss_bytes": rss if platform.system() == "Darwin" else rss * 1024,
            "peak_device_memory_bytes": torch.cuda.max_memory_allocated()
            if profile.device == "cuda"
            else None,
        }
        report["measurement_scope"] = {
            "latency": "nearest-rank quantiles of complete requests, each its batch's wall "
            "time, after declared warm-up",
            "throughput": "scored requests/generated tokens divided by the full serving interval",
            "process_memory": "fresh evaluator process maximum RSS; not total accelerator memory",
            "device_memory": "CUDA allocator peak including model load; unavailable on CPU/MPS",
        }
        del model
        verify(artifact)
        verify(tokenizer_artifact)
        report["status"] = "completed"
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        # Expected execution failures retain context. Unexpected defects escape the
        # worker and reach the parent with a traceback, still as a failed report.
        report["failures"].append(f"{type(exc).__name__}: {exc}")
    return report


def _worker() -> None:
    from actuator.probes import load_pack

    request = json.loads(Path(sys.argv[1]).read_text())
    identities = [
        ExportArtifact(**{**request[key], "files": tuple(request[key]["files"])})
        for key in ("artifact", "tokenizer")
    ]
    packs = {name: load_pack(name) for name in request["packs"]}
    if any(pack.as_dict() != request["packs"][name] for name, pack in packs.items()):
        raise ValueError("worker probe identity differs from the requested frozen workload")
    report = _evaluate_loaded(*identities, packs, RuntimeProfile(**request["profile"]))
    Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    _worker()

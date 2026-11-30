"""The ``unsloth`` engine: Unsloth's model loader under TRL's own trainers.

``training.engine: unsloth``. Unsloth loads the model and applies
the LoRA adapter through its public loader (``FastLanguageModel.from_pretrained`` and
``get_peft_model``, version 2026.10.8); the appliance then builds the method's TRL trainer
with that model and no ``peft_config``, the route TRL documents
(``docs/source/unsloth_integration.md``) and LLaMA-Factory takes (``model_utils/unsloth.py``).
Unsloth's speed-up is its own import-time patching of TRL's trainer and config classes, so the
engine trains in a process whose first import is ``unsloth`` (``cli/launch.py``), and this module
imports none of ``unsloth``, ``torch``, ``transformers`` or ``trl`` at module level:
importing it never patches a process.

One CUDA GPU per process: one process, or several under DDP, the multi-GPU route Unsloth
documents ("DDP will be auto-enabled", launched as ``torchrun --nproc_per_node=N``), each
process loading the whole model on its own card. Not under FSDP or DeepSpeed, which shard the
model across the processes (the TRL engine runs those). A LoRA or QLoRA adapter, on SFT, DPO,
GRPO, KTO, ORPO and reward models: each method's own TRL trainer, as Unsloth's import patches
every one of them (each ``trl.trainer`` trainer module, KTO's and the reward model's among
them, then TRL's experimental ones, ORPO's among them, rebound where Actuator imports them).
Distillation trains on the TRL engine (the schema refuses it beside this one). Unsloth's fused
preference loss (DPO and ORPO scored from the final hidden states) stays off, Unsloth's own
default: it is patched in only when ``UNSLOTH_FUSED_PREFERENCE_LOSS=1`` is set as Unsloth is
imported, and the engine never sets it. Unsloth's loader defaults differ from the TRL engine's
(rank 16, alpha 16, seed 3407, a remapped pre-quantized repository), so every argument the
recipe decides is passed explicitly (:func:`_arguments`); the trainer arguments Unsloth's config
changes are pinned in ``appliance.trainer_arguments``. ``engine_args`` passes any other option
of the loader by name (:func:`engine_args_problem`).
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys
from typing import Any

__all__ = ["engine_args_problem", "load", "standby", "unsloth_unavailable", "versions"]

_NEXT = "or train on Actuator's own engine (training.engine: actuator)"

STANDBY = "unsloth_vllm_standby"
"""Unsloth's own switch for Standby, its memory-saving vLLM mode for GRPO (vLLM's sleep mode on
the weights the trainer shares, freed while the trainer steps). The loader takes it by name in
each model family's loader, which ``FastLanguageModel.from_pretrained`` forwards its ``**kwargs``
to (unsloth 2026.10.8), and requires the environment variable ``UNSLOTH_VLLM_STANDBY=1`` beside
it, set before Unsloth's first import. Off unless ``engine_args`` sets it, as in Unsloth."""

_HOMES = {
    "model_name": "model:",
    "revision": "model: (owner/repo@revision)",
    "load_in_4bit": "quantization:",
    "load_in_16bit": "quantization:",
    "full_finetuning": "lora: (the engine trains a LoRA adapter)",
    "max_seq_length": "training.max_length",
    "num_labels": "transform.kind: reward (one score per row)",
    "use_gradient_checkpointing": "training.gradient_checkpointing",
    "random_state": "run.seed",
    "fast_inference": "training.use_vllm",
    "max_lora_rank": "lora.r",
    "gpu_memory_utilization": "trainer_args.vllm_gpu_memory_utilization",
    "r": "lora.r",
    "lora_alpha": "lora.alpha",
    "lora_dropout": "lora.dropout",
    "target_modules": "lora.targets",
    "bias": "lora_args.bias",
    "qat_scheme": "training.qat_scheme",
}
"""For a key Actuator passes to Unsloth's loader itself, the recipe key that decides it; the rest
(``dtype``, ``device_map``, ``use_exact_model_name``, ``fix_tokenizer``) the engine fixes, for
the reasons :func:`load` gives."""


def unsloth_unavailable(recipe: Any = None) -> str | None:
    """Why the unsloth engine cannot run, in plain sentences with the next action, or
    ``None``: the engine's own check, which ``actuator doctor`` asks of this machine and the run
    asks of its recipe before anything is spent. ``actuator train`` never chooses this engine; it
    is written only where the user types it.

    Without a recipe, this machine: Unsloth not installed, no CUDA device, or a launch that
    shards the model (FSDP or DeepSpeed, read from accelerate's launch flags by
    ``appliance.launch_engine``); several processes under DDP are Unsloth's own multi-GPU route.
    With one, also the recipe's settings the engine does not run: the explicit-precision lane
    (Unsloth switches autocast on itself), the TRL engine's own
    kernels and offloading, vLLM in server mode or ``async``, which generates from that server
    (Unsloth generates in the training process and sets ``vllm_mode`` to colocate), and Standby
    (:data:`STANDBY`) beside ``training.expandable_segments: true``, which Standby needs off
    (Unsloth removes it at import, and the run would set it again). DPO keeps
    ``training.use_liger_kernel``: there it selects TRL's chunked log-probabilities, which never
    build the full-vocabulary logits, with every Liger kernel switched off so Unsloth's own stay
    (``appliance.LIGER_KERNELS_OFF``). What the document alone refuses beside this
    engine (a method it does not train, a full-weight run, a controller) is the schema's
    (``ApplianceRecipe._engine_is_meaningful``). Last, a tokenizer Unsloth's loader cannot give a
    pad token (:func:`_pad_problem`). A model
    type Unsloth cannot load is left to the load: Unsloth exposes no check that reads only the
    config (``FastLanguageModel`` sends an unknown type to ``FastModel``)."""
    if importlib.util.find_spec("unsloth") is None:
        return (
            "Unsloth is not installed here. It runs on x86_64 Linux with an NVIDIA GPU, where "
            "Actuator's installer installs it: from the folder you cloned, run sh "
            "scripts/install.sh --source . --with-unsloth, giving it a new folder with --dir or "
            f"deleting actuator-env first; {_NEXT}."
        )
    import torch

    from actuator.adapters.trl.appliance import launch_engine

    if not torch.cuda.is_available():
        return f"Unsloth trains on an NVIDIA GPU, and torch sees none here. Run on one, {_NEXT}."
    sharded = launch_engine()
    if sharded is not None:
        return (
            f"This launch shards the model across its GPUs ({sharded}), and the unsloth engine "
            f"keeps a whole model on each GPU (DDP). Launch it with DDP, {_NEXT} to shard the "
            f"model."
        )
    if recipe is None:
        return None
    settings = recipe.trainer_settings
    if settings.dtype is not None or settings.device not in (None, "cuda"):
        return (
            "training.device and training.dtype (or sft:) declare the explicit-precision "
            "lane, trained without autocast, and Unsloth picks its own precision and switches "
            f"autocast on. Drop them, {_NEXT}."
        )
    kept = ("use_liger_kernel",) if recipe.transform.kind == "dpo" else ()
    levers = [
        name
        for name in ("use_liger_kernel", "activation_offloading")
        if getattr(settings, name) and name not in kept
    ]
    if levers:
        return (
            f"{', '.join(f'training.{name}' for name in levers)}: the TRL engine's kernels and "
            f"offloading; Unsloth brings its own (fused kernels, offloaded checkpointing). "
            f"Switch them off, {_NEXT}."
        )
    if settings.use_vllm and settings.vllm_mode in ("server", "async"):
        # async generates from the same server as server mode (methods._vllm_arguments).
        return (
            "Unsloth generates with vLLM inside the training process, sharing the model's "
            f"weights, so vllm_mode: {settings.vllm_mode} runs on the actuator and trl engines. "
            "Use vllm_mode: colocate, "
            f"{_NEXT}."
        )
    if standby(recipe) and settings.expandable_segments:
        return (
            f"engine_args.{STANDBY}: Unsloth's Standby needs the CUDA allocator's expandable "
            f"segments off, and training.expandable_segments switches them on. Drop one of the "
            f"two."
        )
    return _pad_problem(recipe)


def _pad_problem(recipe: Any) -> str | None:
    """Why Unsloth's loader would stop at the model's tokenizer, or ``None``. Unsloth gives every
    model a pad token apart from its end-of-sequence token: one the tokenizer has (a reserved or
    pad-named token, its unknown token, the config's declared pad), else a new one, and it raises
    when the new token has no row in the model's embeddings (unsloth_zoo 2026.10.8, as its
    loader patches the tokenizer). Asked of Unsloth's own ``fix_pad_token`` in its
    tokenizer-only mode (``allow_add=False``: it reports
    that a token would be added and adds none), on the tokenizer Unsloth's loader reads (the
    model's own); the new token's id is the tokenizer's length. The module that holds it is run
    from its file by the ``importlib`` documentation's recipe for a source file: importing the
    ``unsloth_zoo`` package sets environment variables this process passes on, and the module
    imports only ``contextlib``. A tokenizer or a
    config this machine cannot read is left to the load. The actuator and trl engines pad with the
    end-of-sequence token there (``appliance._tokenizer``, TRL 1.14.2's own fallback,
    ``sft_trainer.py:1223``)."""
    zoo = importlib.util.find_spec("unsloth_zoo")  # found on disk, not imported
    if zoo is None or not zoo.submodule_search_locations:
        return None
    path = os.path.join(next(iter(zoo.submodule_search_locations)), "pad_token.py")
    spec = importlib.util.spec_from_file_location("actuator_unsloth_pad_token", path)
    if spec is None or spec.loader is None:
        return None
    pads = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pads)
    from transformers import AutoConfig

    from actuator.adapters.loading import loaders
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(recipe.model)
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    tokenizers = loaders(recipe.transform.kind, None)[1]  # text: the engine trains text rows
    try:
        tokenizer = tokenizers.from_pretrained(source, revision=revision, **shared)
        config = AutoConfig.from_pretrained(source, revision=revision, **shared)
    except (OSError, ValueError):
        return None
    with contextlib.redirect_stdout(io.StringIO()):  # its line on the pad it picks is for a load
        found = pads.fix_pad_token(tokenizer, model_config=config, allow_add=False)
    rows = getattr(config.get_text_config(), "vocab_size", None)
    if found["reason"] is None or found["new_pad"] is not None or not isinstance(rows, int):
        return None
    if len(tokenizer) < rows:  # the new token lands on a spare row of the embeddings
        return None
    return (
        f"{recipe.model}'s tokenizer has no pad token apart from its end-of-sequence token, and "
        f"the unsloth engine pads only with a token the tokenizer already has or one added on a "
        f"spare row of the model's embeddings, which this model has none of. Actuator's own "
        f"engine pads with the end-of-sequence token: train on it (training.engine: actuator)."
    )


def standby(recipe: Any) -> bool:
    """Whether this run's engine process starts with ``UNSLOTH_VLLM_STANDBY=1``: the unsloth
    engine sampling GRPO with vLLM (``fast_inference``), and ``engine_args`` switching Standby
    on (:data:`STANDBY`). The launcher sets the variable before Unsloth's first import."""
    settings = recipe.trainer_settings
    return (
        settings.engine == "unsloth"
        and recipe.transform.kind == "grpo"
        and bool(settings.use_vllm)
        and recipe.engine_args.get(STANDBY) is True
    )


def _arguments(
    recipe: Any, *, source: Any = None, revision: Any = None, device: Any = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The arguments Actuator passes to ``FastLanguageModel.from_pretrained`` and to
    ``get_peft_model``, decided by the recipe (:func:`load` gives each one's reason). The
    location (``source``, ``revision``) and the card (``device``) are the caller's; asked
    without them, the keys are what :func:`engine_args_problem` treats as set by the recipe,
    and what ``appliance._owned_loading`` refuses in ``model_args``."""
    from actuator.adapters.trl.appliance import _stored_4bit
    from actuator.adapters.trl.methods import lora_kwargs

    settings, kind = recipe.trainer_settings, recipe.transform.kind
    vllm = kind == "grpo" and bool(settings.use_vllm)
    checkpointing = "unsloth" if settings.gradient_checkpointing is not False else False
    # A checkpoint stored in bitsandbytes 4-bit loads 4-bit, as Unsloth's notebooks load their
    # -bnb-4bit checkpoints; read only for the load itself (``source``), not for the keys.
    in_4bit = recipe.quantization == "nf4" or (source is not None and _stored_4bit(recipe))
    loading: dict[str, Any] = {
        "model_name": source,
        "revision": revision,
        "dtype": None,
        "load_in_4bit": in_4bit,
        "load_in_16bit": not in_4bit,
        "full_finetuning": False,
        "use_exact_model_name": True,
        "fix_tokenizer": False,
        "device_map": {"": device},
        "use_gradient_checkpointing": checkpointing,
        "random_state": recipe.run.seed,
        "fast_inference": vllm,
    }
    whole_rows = kind in ("sft", "dpo", "kto", "orpo", "reward")  # TRL bounds the whole row
    if whole_rows and not (settings.padding_free and not settings.packing):
        loading["max_seq_length"] = settings.max_length
    if kind == "reward":
        loading["num_labels"] = 1
    if vllm:
        loading["max_lora_rank"] = recipe.lora.r
        if "vllm_gpu_memory_utilization" in recipe.trainer_args:
            loading["gpu_memory_utilization"] = recipe.trainer_args["vllm_gpu_memory_utilization"]
    adapting = {
        "bias": "none",
        **lora_kwargs(recipe),
        "use_gradient_checkpointing": checkpointing,
        "random_state": recipe.run.seed,
    }
    if settings.qat_scheme is not None:
        adapting["qat_scheme"] = settings.qat_scheme
    return loading, adapting


def _named_parameters() -> tuple[set[str], set[str]] | None:
    """The options Unsloth's loader takes by name: ``FastLanguageModel.from_pretrained``'s (and
    :data:`STANDBY`), and ``get_peft_model``'s (its signature is ``FastLlamaModel``'s, through
    ``functools.wraps``). Named parameters only: both end in
    ``**kwargs``, which take any name, so a misspelt option would pass unread. ``None`` in a
    process that has not imported Unsloth (the launching process, which never does): reading the
    signatures means importing it, which patches TRL in that process."""
    if "unsloth" not in sys.modules:
        return None
    import inspect

    from unsloth import FastLanguageModel

    def named(function: Any) -> set[str]:
        kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        return {
            name
            for name, parameter in inspect.signature(function).parameters.items()
            if parameter.kind in kinds
        }

    loading = named(FastLanguageModel.from_pretrained) | {STANDBY}
    return loading, named(FastLanguageModel.get_peft_model) - {"model"}


def engine_args_problem(recipe: Any) -> str | None:
    """Why ``engine_args`` cannot be passed to Unsloth's loader as written, or ``None``.

    A recipe that does not train on the unsloth engine, where nothing would read them; a key
    given in ``lora_args`` too (both reach ``get_peft_model``) or in ``model_args`` too (both
    reach ``from_pretrained``); a key Actuator passes itself from the recipe (:func:`_arguments`,
    named with the recipe key that decides it); a key by which a recipe decides what trains
    beside a cloned template (``methods.names_embeddings``: ``modules_to_save``,
    ``trainable_token_indices``, ``target_parameters``), whose one home is ``lora_args``, the key
    the rule reads; and, in the engine's own process, where Unsloth
    is imported, a name neither ``from_pretrained`` nor ``get_peft_model`` takes, with the
    closest ones they do (:func:`_named_parameters`). The launching process cannot read the
    signatures without importing Unsloth, so a misspelt name is refused there by the training
    stage's own check, before the model loads. Beside the actuator engine ``engine_args`` are not
    Unsloth's: they switch the parts of Actuator's own fast path, and the recipe's schema checks
    them (``FAST_PATH_PARTS``), so there is nothing to ask here."""
    import difflib

    given = dict(recipe.engine_args)
    if not given:
        return None
    engine = recipe.trainer_settings.engine or "trl"
    if engine == "actuator":
        return None
    if engine != "unsloth":
        return (
            f"engine_args: options for Unsloth's loader, which only the unsloth engine reads, "
            f"and this recipe trains on the {engine} engine, where they would do nothing. Drop "
            f"them, or set training.engine: unsloth"
        )
    from actuator.adapters.trl.methods import _OWN_SETUP

    loading, adapting = _arguments(recipe)
    problems = []
    for key in given:
        if key in recipe.lora_args:
            problems.append(
                f"engine_args.{key}: given in lora_args too; keep it in lora_args, which both "
                f"engines read"
            )
        elif key in _OWN_SETUP:
            problems.append(
                f"engine_args.{key}: set it in lora_args, which both engines read and which "
                f"reaches get_peft_model (each setting has one home in a recipe)"
            )
        elif key in recipe.model_args:
            problems.append(
                f"engine_args.{key}: given in model_args too, and both reach Unsloth's loader; "
                f"keep one"
            )
        elif key in loading or key in adapting:
            home = _HOMES.get(key)
            problems.append(
                f"engine_args.{key}: set by {home}; set it there (each setting has one home in a "
                f"recipe)"
                if home
                else f"engine_args.{key}: the unsloth engine sets it itself; drop it"
            )
    named = _named_parameters()
    if named is not None:
        known = sorted(named[0] | named[1])
        for key in given:
            if key not in known:
                close = difflib.get_close_matches(key, known, n=3)
                hint = f"; did you mean {' or '.join(close)}?" if close else ""
                problems.append(
                    f"engine_args.{key}: Unsloth's FastLanguageModel.from_pretrained and "
                    f"get_peft_model take no option of that name{hint}"
                )
    return "; ".join(problems) or None


def load(recipe: Any, tokenizer: Any) -> Any:
    """The recipe's model, loaded by Unsloth with its LoRA adapter applied (a PEFT model).

    Called in the engine's process, where ``unsloth`` was imported first. The tokenizer is
    not taken from Unsloth's loader: it rewrites the chat template and replaces the pad
    token, so the appliance tokenizes with the tokenizer the TRL engine loads (``tokenizer``), and
    both engines train on the same tokens. Arguments (:func:`_arguments`), each checked against
    unsloth 2026.10.8:

    - ``model_name``/``revision``: the recipe's pinned repository, loaded as named
      (``use_exact_model_name``; otherwise Unsloth remaps to its own pre-quantized
      repositories, other bytes). With vLLM (``fast_inference``) Unsloth drops the revision,
      since vLLM loads the default branch, so the pinned snapshot's
      local directory is loaded instead (``methods.pinned_snapshot``: the files vLLM loads,
      safetensors or ``.bin`` weights, as vLLM takes them); once the trainer is built the model
      and its adapter are named as the recipe names the model (``methods.name_as_recipe``).
    - ``max_seq_length``: ``training.max_length``, the length TRL holds a whole row to on SFT,
      DPO, KTO, ORPO and reward models (KTO's collator cuts each sequence and its KL sequence
      to it, TRL 1.14.2 ``kto_trainer.py:378-386``, ``:442-450``; the reward trainer leaves out
      a pair longer than it, ``reward_trainer.py:709-717``; ORPO's pairs are held within it
      before its trainer, ``methods.pairs_within``). Unsloth's forward cuts every input to this
      bound (stored on each module at the load), its DPO, KTO and ORPO trainers lower a
      ``max_length`` above it to it, and its ORPO row cap acts only on a pair past it: at TRL's
      own length none of them acts, so the engine trains the tokens TRL lays out, and ORPO's
      printed bound and the receipt's
      ``pairs_shortened`` and ``pairs_dropped`` describe the pairs it trained. Where TRL
      applies none (SFT padding-free without packing) or bounds only the completion (GRPO),
      Unsloth's own default (2048), which ``engine_args`` may set; the
      receipt records the bound Unsloth kept (``readback.read_back``'s ``max_seq_length``).
    - ``num_labels=1`` for a reward model, the one score ``RewardTrainer`` takes (TRL 1.14.2
      ``reward_trainer.py:412-417``), as the TRL engine loads it (``methods.model_class``).
      ``FastLanguageModel`` hands it to its family loader, whose ``num_labels`` loads
      ``AutoModelForSequenceClassification``, or, for a model type it has no family loader for,
      to ``FastModel``, which does the same; ``get_peft_model`` then trains and saves the new
      head with the adapter (a sequence-classification adapter, whose ``modules_to_save`` PEFT
      extends with ``score``, PEFT 0.21.2 ``peft_model.py:1830-1836``; on ``FastModel``'s route
      the head itself). One loader for every method: ``FastModel`` alone would load every type
      through its generic route, past the family loaders the other methods train with.
    - ``dtype=None``: Unsloth's choice, bfloat16 where the GPU has it. ``load_in_4bit`` for
      ``quantization: nf4`` (NF4 with double quantization) and for a
      checkpoint stored in bitsandbytes 4-bit (``appliance._stored_4bit``), as Unsloth's
      notebooks load their ``-bnb-4bit`` checkpoints; ``load_in_16bit`` otherwise. ``fix_tokenizer=False``. ``device_map``: the whole model
      on this process's CUDA device, as LLaMA-Factory places it (Unsloth's own default may
      spread one model over several visible GPUs). Under DDP that device is the process's own
      card: the run's launch state (``appliance.launched_processes``,
      made before anything loads) sets it, accelerate's ``local_process_index``
      (``state.py:838-843``), the card Unsloth's own DDP placement picks from ``LOCAL_RANK``.
    - ``fast_inference``: GRPO with ``training.use_vllm``, vLLM sharing the base weights;
      ``max_lora_rank`` the adapter's rank (vLLM sizes its LoRA slots by it); the
      ``trainer_args`` key ``vllm_gpu_memory_utilization`` becomes Unsloth's
      ``gpu_memory_utilization``, since Unsloth builds vLLM here and not in the trainer.
    - ``get_peft_model``: ``methods.lora_kwargs`` (``lora:`` and ``lora_args``, PEFT's
      ``LoraConfig`` names, which Unsloth hands to ``LoraConfig``; ``all-linear`` passed as is),
      ``bias="none"`` unless ``lora_args`` sets it; ``qat_scheme`` from ``training.qat_scheme``,
      Unsloth's quantization-aware training on the frozen base.
    - ``use_gradient_checkpointing="unsloth"`` (its offloaded variant) unless
      ``training.gradient_checkpointing`` is off; ``random_state`` the run's seed.

    ``model_args`` reach ``from_pretrained`` beside these, which hands its ``**kwargs`` to
    transformers' loader, as on the TRL engine.
    ``engine_args`` go to the call that names each of them, ``from_pretrained`` first. Between
    the load and the adapter, ``training.chat_template`` is cloned onto the model and
    ``tokenizer`` (TRL's ``clone_chat_template``, which resizes the embeddings), as the TRL
    engine does at its load, and refused as there where it brings new tokens that the adapter
    does not train (``methods.refuse_new_tokens``). What trains is what the recipe's own adapter
    names, and a row the clone added that nothing trained is drawn again at merge and resume by
    the same mean resize (transformers 5.15.1 ``modeling_utils.py:3098-3121``).
    """
    os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")  # Unsloth reads it at each load
    import torch
    from unsloth import FastLanguageModel

    from actuator.adapters.trl.appliance import template_source
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(recipe.model)
    if recipe.transform.kind == "grpo" and recipe.trainer_settings.use_vllm:
        from actuator.adapters.trl.methods import HF_WEIGHTS, pinned_snapshot

        source, revision = str(pinned_snapshot(recipe.model, HF_WEIGHTS)), None
    loading, adapting = _arguments(
        recipe, source=source, revision=revision, device=torch.cuda.current_device()
    )
    named = _named_parameters()
    only_adapter = set() if named is None else named[1] - named[0]
    engine = dict(recipe.engine_args)
    model, _tokenizer = FastLanguageModel.from_pretrained(
        **loading,
        **recipe.model_args,
        **{key: value for key, value in engine.items() if key not in only_adapter},
    )
    template = template_source(recipe)
    if template is not None:
        from trl import clone_chat_template

        from actuator.adapters.trl.methods import refuse_new_tokens

        refuse_new_tokens(recipe, model)
        model, _, _ = clone_chat_template(model, tokenizer, template)
    return FastLanguageModel.get_peft_model(
        model,
        **adapting,
        **{key: value for key, value in engine.items() if key in only_adapter},
    )


def versions() -> dict[str, str]:
    """The installed ``unsloth`` and ``unsloth_zoo`` versions, for the receipt."""
    from importlib.metadata import version

    return {name: version(name) for name in ("unsloth", "unsloth_zoo")}

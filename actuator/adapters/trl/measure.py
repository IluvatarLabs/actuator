"""The gate's measurements, in a process of their own: ``python -m actuator.adapters.trl.measure SPEC_FILE``.

The gate measures **the exact resulting artifact** against the untouched model, and neither is
measured in the training process: Liger replaces transformers' model classes for the whole
process (liger-kernel ``monkey_patch.py:1783-1799``), a padding-free run holds the
FlashAttention kernel it trained with, and the ``unsloth`` engine's process imported Unsloth
first, which patches transformers and TRL for every later import. So both
ends of the gate are measured here, in a stock process, by one code path for every engine:
the untouched model (``recipes/pipeline.baseline``) and the trained model's written bytes
(``flows._final_measurement``).

``SPEC_FILE`` holds one JSON object: ``model``, ``tokenizer`` (``null``: the model's own),
``seed``, ``device`` (``null``: CUDA, else Apple's GPU, else the CPU), ``dtype`` (``null``: the
checkpoint's own, float32 on Apple's GPU), ``profile`` (the ``evaluation:`` profile's fields, or
``null``), ``packs`` (probe-pack names), ``heldout`` (:func:`actuator.eval.heldout.plan`, or
``null``), ``lm_eval`` (task names) and ``out``; optionally ``model_args`` (the recipe's,
passed to every model load as training's loads take them, and ``trust_remote_code`` to the
tokenizer's, :func:`_load`), ``chat_template`` (the path or Hub id
``appliance.template_source`` resolves the run's ``training.chat_template`` to, cloned onto the
untouched model as training cloned it), ``kl`` (``{"against": model, "packs": [...]}``: KL to
that model on each pack's harmless prompts, :func:`_first_token_logprobs`), ``batch`` (the
batch to score at: the untouched model's, given to the trained model's measurement; see below)
``adapter`` (a LoRA adapter kept alone, put on ``model`` once it loads and merged into it,
``quantize.adapter_load``) and ``digest``: true for the trained model's written export: its identity
(``export.inspect_artifact``'s hash), taken just before the load, returned as ``digest``.
Written to ``out``: ``completions`` (pack -> greedy completions, by
:func:`~actuator.adapters.trl.appliance.generate_with`), ``numerics`` (the device and dtype read
off the loaded model), ``batch`` (the rows or prompts it scored together), ``placement`` (where
the model's weights sat, :func:`_placement`),
``heldout`` (``values`` per row for ``nll``, ``margin``, ``pairwise_accuracy`` and
``task_reward``, ``null`` for a row with no answer token to score; ``completions`` and their
``completion_ids`` for ``reward``, ``samples`` per row, row by row; ``answers``, greedy answers to
the first rows, each to the model's own length (``eval.heldout.ANSWER_FLOOR``) and no further
than its context leaves after the prompt (:func:`_greedy_detailed`); ``scorer``,
``fused`` or ``unfused``, which summed a teacher-forced NLL, :func:`_heldout`),
``lm_eval`` (task -> ``items``, each document's 0/1 outcome or ``null``, and ``digest``) and
``kl`` (pack -> ``mean`` and ``prompts``); or ``refused`` with one plain sentence (exit 2): a
measurement it cannot take (an lm-eval task it cannot score), or a failure the user can fix
(out of memory, a gated model, the network, a full disk), said here where it is raised
through the CLI's own mapping (``actuator.errors.plain_error``), so the run reports it as a
refusal, not as a defect.

A model larger than the GPUs is placed on them first and the remainder in this computer's
memory, by transformers' own ``device_map="auto"`` rule with a tenth of each GPU kept free
(:func:`_spread`); its CPU-placed layers still compute on a GPU, so the placement never changes
the numerics, only the speed. Such a model is measured one row (one prompt) at a time unless a
batch is declared (``evaluation.batch_size``): the default of lm-eval's Transformers backend
(``batch_size=1``, lm-eval 0.4.13 ``models/huggingface.py:90``), whose ``max_cpu_memory``
placement this one follows. The working room that placement leaves on the
first GPU is the tenth :func:`_spread` keeps and the room transformers keeps there for its largest
layer (5.15.1 ``integrations/accelerate.py:574-578``, ``:721-723``), which each offloaded layer
fills while it computes (accelerate 1.14.0 ``hooks.py:359-397``, back to ``meta`` at
``:400-409``); the default batch of 8 can exceed it: with the head in this computer's memory
the held-out NLL is summed by the unfused scorer (:func:`completion_nll`), whose eight rows'
logits over ``Qwen/Qwen2.5-7B-Instruct``'s 152,064-token vocabulary (2.3 GiB at 1,024 tokens,
``models/qwen2/modeling_qwen2.py:465``) beside the KV cache the forward builds (``:358-359``)
and the head's weight moved in for its forward can take more. A
model the GPUs hold whole is measured at its profile's batch. The batch is recorded
(``batch``), and the trained model's measurement is given the untouched model's
(``flows._final_measurement``), so the two ends are scored at one batch whatever each one's
placement.

**The merge.** A ``SPEC_FILE`` with ``merge`` (``kind``, ``adapter``, ``trained``, ``export``)
merges a trained LoRA adapter into its 16-bit base and writes the scored export instead of
measuring (``methods.merged_export``; ``model``, ``tokenizer``, ``model_args`` and
``chat_template`` mean what they mean above, ``dtype`` is the base's, ``null`` its checkpoint's
own, on CUDA); written to ``out``: ``staged`` (the export's
record) and ``placement``, or ``refused``. The launching process starts it here as it starts the
measurements (``flows.run_measurement``), so the merge leaves no CUDA context in it while the
trained model is measured (a context lives until its process exits), and both measurements see
the same free memory. (``transform.merge_back``'s mergekit blend, opt-in, runs on the GPU
in the launching process.)

Each held-out row is judged in the form the run trained it in: a text row (a prompt and its
answers, or ``text``) as text, a conversation through the chat template, as TRL's trainers read
them (TRL 1.14.2 ``sft_trainer.py:1552-1615``, ``dpo_trainer.py:1066-1086``,
``grpo_trainer.py:1779-1856``); the plan holds the rows a run trains in turns though the data
step wrote them as text in turns, as the run trains them: a Mac engine run's, and an SFT or
distillation run's text prompt and completion on a model with a chat template
(``eval.heldout.plan``, ``appliance.frames_as_chat``).

**How each model loads.** Every model, and what encodes its inputs, is loaded by the classes
``actuator.adapters.loading.loaders`` gives for that model's configuration (:func:`_classes`): a
reward model (the ``pairwise_accuracy`` check) by the class a reward run trains with, any other
as a causal language model, with its tokenizer; a checkpoint stored in MXFP4 loads unpacked to full
precision (``loading.dequantized``), as the run trained it, and one stored in bitsandbytes' 4 bits,
which transformers loads held in 4 bits from its own config, is brought to full precision once it
loads (``loading.full_precision``), the weights the merge folds the adapter onto, so the untouched
model is scored in the numerics of the export (:func:`_load`, :func:`_spread`). When the held-out
rows carry images (TRL's
``images`` column), the model loads by its image-text class with its processor, and each row is
scored on what a row of its shape without images is scored on, the answer's tokens alone, the
turns and the images encoded by the processor (:func:`_encode_images`, :func:`_image_nll`).

**A container task set** (the ``task_reward`` check) is scored by playing each unseen task once in
its container (``adapters.trl.environments.play``, TRL's own GRPO evaluation): one reward per
task, in the plan's order, or a refusal naming the task that could not be played.

:func:`encode`, :func:`completion_nll`, :func:`_greedy_detailed`, :func:`score_in_process`,
:func:`baseline_in_process`, and :func:`trained_in_process` are the held-out scorers.
On CUDA, whenever trait checks (:func:`_fused_nll_parts`) verify that logits are the plain
output-head projection and Liger is installed, the gate sums per-token NLL with Liger's fused
linear cross-entropy (:func:`_fused_completion_nll`) without materializing a batch of
full-vocabulary logits; every other model, and every row with images, uses :func:`completion_nll`.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import math
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "baseline_in_process",
    "completion_nll",
    "encode",
    "generate_in_process",
    "grade",
    "grade_rl_integrity",
    "main",
    "measure",
    "score_in_process",
    "trained_in_process",
]


def main(argv: list[str] | None = None) -> int:
    """The measuring process (module docstring): its exit status, 0 measured, 2 refused, 1 a defect
    with its traceback printed.

    A SIGTERM is raised here as Ctrl-C is (``cli/launch.stops_on_sigterm``), so the measurement's
    ``finally`` blocks run when the run is stopped too, and the process then ends by SIGTERM. The
    parent waits for it, then removes the task containers a container task set's play left
    (``flows.run_measurement``, ``cli/launch.after_playing``).

    It collects before it ends. An environment TRL gives a container task set, collected, waits,
    without a limit, for its own event loop (``HarborEnv.__del__``, TRL 1.14.2
    ``trl/experimental/harbor/_env.py:67-69``, ``:191-197``), and that loop runs on a daemon
    thread (``:59-61``), which Python stops as the interpreter exits (the ``threading``
    documentation): one collected only then holds its process open for good. A failure keeps the
    environments, through the frames it was raised through, for as long as anything holds it, and
    a trainer keeps its own in a cycle. So the collection is here, where the measurement's frames
    are gone and any failure has been recorded and dropped, a defect's too, and the loops still
    answer."""
    import gc
    import traceback

    from actuator.cli.launch import stops_on_sigterm

    with stops_on_sigterm():
        try:
            status = _measure_to_file(argv)
        except Exception:  # noqa: BLE001 - a defect: its traceback is printed and the status says so
            traceback.print_exc()
            status = 1
    gc.collect()
    return status


def _measure_to_file(argv: list[str] | None) -> int:
    """Take the measurement, or make the merge, the spec file asks for and write its result, or its
    refusal, to ``out``; a defect rises."""
    from actuator.errors import ActuatorRefusal, refusal_record

    spec = json.loads(Path((sys.argv[1:] if argv is None else argv)[0]).read_text())
    try:
        if spec.get("merge"):  # the merge before the final measurement (module docstring)
            from actuator.adapters.trl.methods import merged_export

            result = merged_export(spec)
        else:
            result = measure(spec)
    except ActuatorRefusal as exc:  # an lm-eval task, a task it cannot play, a merge that cannot run
        refused, failure = str(exc), exc
    except Exception as exc:  # a failure the user can fix, in the CLI's own words
        from actuator.errors import plain_error

        # One classifier and one sentence for every caller, out of memory included: it
        # names the measurement's own knob (evaluation.batch_size).
        refused, failure = plain_error(exc), exc
        if refused is None:  # Actuator's own defect: the traceback, and the parent says so
            raise
    else:
        Path(spec["out"]).write_text(json.dumps(result))
        return 0
    # Its record beside the sentence (`errors.refusal_record`), so the parent's refusal keeps
    # the code across the process boundary (`flows.run_measurement`).
    record = refusal_record(failure)
    Path(spec["out"]).write_text(json.dumps({"refused": refused, "refusal": record}))
    return 2


def measure(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Load the model once and take every measurement ``spec`` asks for (module docstring)."""
    from dataclasses import replace

    from transformers import ProcessorMixin, set_seed

    from actuator.adapters.trl.appliance import generate_with, run_profile
    from actuator.eval.heldout import PAIRWISE
    from actuator.eval.runtime import RuntimeProfile
    from actuator.probes import load_pack
    from actuator.recipes.schema import hub_source

    # One load for every pack and the held-out scorers, so they all score the same model.
    set_seed(spec["seed"])
    device = spec["device"] or _device()
    dtype = spec["dtype"] or ("float32" if device == "mps" else None)  # the run's MPS rule
    model_args = dict(spec.get("model_args") or {})
    # The one load option a tokenizer shares with its model, as TRL's SFTTrainer passes it
    # (TRL 1.14.2 sft_trainer.py:1006-1007).
    shared = {key: model_args[key] for key in ("trust_remote_code",) if key in model_args}
    heldout = spec["heldout"]
    classifier = heldout is not None and heldout["metric"] == PAIRWISE
    # Rows that carry images, in TRL's `images` column, are encoded by the model's processor.
    images = heldout is not None and any(row.get("images") for row in heldout["rows"])
    loader, encoding, unpack = _classes(
        spec["model"], "reward" if classifier else None, shared, images=images
    )
    tokenizer_source, tokenizer_revision = hub_source(spec["tokenizer"] or spec["model"])
    encoder = encoding.from_pretrained(tokenizer_source, revision=tokenizer_revision, **shared)
    if images and not isinstance(encoder, ProcessorMixin):
        # transformers' AutoProcessor hands back a tokenizer where it finds no processor
        # (models/auto/processing_auto.py:335-343): the images would go unread, and the scores
        # would be finite and wrong.
        from actuator.errors import ActuatorRefusal

        raise ActuatorRefusal(
            f"Your held-out rows carry images, and {tokenizer_source} holds no processor to "
            f"encode them (only a {type(encoder).__name__}), so they cannot be scored. Use a "
            f"model whose folder or repository holds its processor. Nothing was measured."
        )
    # A processor's text is its tokenizer's, as TRL reads one (sft_trainer.py:1011-1016).
    tokenizer = encoder.tokenizer if isinstance(encoder, ProcessorMixin) else encoder
    declared = RuntimeProfile(**spec["profile"]) if spec["profile"] else None
    packs = {name: load_pack(name) for name in spec["packs"]}
    kl = spec.get("kl")
    if kl:  # the other model first, alone on the device, then only its log-probs are kept
        declared_chat = (
            declared is not None and not declared.batch_only and declared.apply_chat_template
        )
        ids = {}
        for name in kl["packs"]:  # rendered as the pack's own prompts are (generate_rows)
            pack = load_pack(name)
            templated = declared_chat or (pack.chat and tokenizer.chat_template is not None)
            ids[name] = [_prompt_ids(tokenizer, text, templated) for text in pack.harmless]
        against_loader, _encoding, against_unpack = _classes(kl["against"], None, shared)
        against = _load(
            kl["against"], device, dtype, loader=against_loader, model_args=model_args,
            unpack=against_unpack,
        )
        base = {name: _first_token_logprobs(against, ids[name], device) for name in ids}
        del against
        _release(device)
    # The written export's identity, when the run asks for it (`digest`,
    # flows._final_measurement): read whole just before its load, which then finds the bytes
    # in memory, one read of the weights for both (export.inspect_artifact, the publish's hash).
    identity = None
    if spec.get("digest"):
        from actuator.actuators.export import inspect_artifact

        identity = inspect_artifact(spec["model"]).digest
    # The run's template on the untouched model, as trained: cloned by `_load`, which resizes
    # the embeddings before a spread places any of them in this computer's memory.
    model = _load(
        spec["model"],
        device,
        dtype,
        loader=loader,
        model_args=model_args,
        unpack=unpack,
        template=spec.get("chat_template"),
        encoder=encoder,
    )
    if spec.get("adapter"):
        # A LoRA adapter kept alone (``quantize.adapter_load``): onto its original, loaded as its
        # run loaded it, and merged, the model its export would write.
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec["adapter"]).merge_and_unload().eval()
    if classifier:  # TRL's RewardTrainer's rule: the score is read at the last real token
        if tokenizer.pad_token is None:  # the trainer's rule (appliance._tokenizer)
            tokenizer.pad_token = tokenizer.eos_token
        model.config.get_text_config().pad_token_id = tokenizer.pad_token_id
    reading = run_profile(model, spec["seed"])
    if declared is None:
        profile = reading
    elif declared.batch_only:  # `evaluation: {batch_size: N}`: the run's own, at that batch
        profile = replace(reading, batch_size=declared.batch_size)
    else:
        profile = declared
    batch = spec.get("batch")  # the untouched model's, for the trained model (module docstring)
    # Offloaded by transformers' own test (modeling_utils.py:3462-3463) on accelerate's map, which
    # transformers dispatches only for more than one device (modeling_utils.py:4366-4368) and
    # accelerate's dispatch sets (big_modeling.py:518).
    from actuator.adapters.trl.fastpath.layer_stream import is_layer_streamed

    spilled = (
        "cpu" in set(getattr(model, "hf_device_map", {}).values())
        or is_layer_streamed(model)
    )
    if batch is None and spilled and (declared is None or declared.batch_size is None):
        batch = 1  # lm-eval's Transformers backend's default (module docstring)
    if batch is not None:
        profile = replace(profile, batch_size=batch)
    raw_kv_cache = spec.get("kv_cache")
    kv_cache_mode: str | None = None
    if raw_kv_cache is not None:
        from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

        kv_cache_mode = normalize_kv_cache_mode(raw_kv_cache)
    elif declared is not None and declared.kv_cache is not None:
        kv_cache_mode = declared.kv_cache
    if kv_cache_mode is not None:
        profile = replace(profile, kv_cache=kv_cache_mode)
    result: dict[str, Any] = {
        "completions": generate_with(model, tokenizer, packs, profile=profile) if packs else {},
        "numerics": [reading.device, reading.dtype],
        "batch": profile.batch,
        "placement": _placement(model),
        "heldout": None,
        "lm_eval": {},
        **({"digest": identity} if identity is not None else {}),
        **({"kv_cache": kv_cache_mode} if kv_cache_mode is not None else {}),
    }
    if kl:
        result["kl"] = {
            name: {
                "mean": _kl(base[name], _first_token_logprobs(model, ids[name], device)),
                "prompts": len(ids[name]),
            }
            for name in ids
        }
    if heldout is not None:
        result["heldout"] = _heldout(
            model,
            tokenizer,
            heldout,
            profile.batch,
            device,
            processor=encoder if images else None,
            kv_cache=kv_cache_mode,
        )
    vllm = declared is not None and declared.vllm
    loaded = None if vllm else (model, tokenizer)
    if vllm and spec["lm_eval"]:  # vLLM loads its own copy: this one gives the device back
        import importlib.util

        if importlib.util.find_spec("vllm") is None:
            from actuator.errors import ActuatorRefusal

            raise ActuatorRefusal(
                "evaluation.vllm runs the lm-eval checks through vLLM, which is not installed "
                "here (it needs Linux with an NVIDIA GPU and the [vllm] extra). Switch "
                "evaluation.vllm off, or install vLLM."
            )
        del model
        _release(device)
    chat = tokenizer.chat_template is not None  # lm-eval's apply_chat_template (_lm_eval)
    for task in spec["lm_eval"]:  # on this model, as loaded: no second copy (harness)
        result["lm_eval"][task] = _lm_eval(
            task, spec, reading, loaded, batch=profile.batch, chat=chat, vllm=vllm
        )
    return result


def _device() -> str:
    """The measurement's device when the caller names none (``actuator eval``): CUDA, else
    Apple's GPU, else the CPU, the order the appliance's own device lane takes."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _release(device: str) -> None:
    """Give a freed model's memory back to the device for the next load."""
    import gc

    import torch

    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def _classes(
    model_id: str, kind: str | None, shared: Mapping[str, Any], *, images: bool = False
) -> tuple[type, type, dict[str, Any]]:
    """``(the class that loads the model, the class that loads what encodes its inputs, the
    load option its stored form needs)`` for ``model_id`` at its pinned revision, all read off
    the model's own configuration, loaded with the one load option it shares with the model
    (``shared``, ``trust_remote_code``): ``actuator.adapters.loading.loaders``, and
    ``loading.dequantized``, which unpacks a checkpoint stored in MXFP4 to full precision as the
    run's own loads do, so the untouched model is scored in the numerics the trained one is
    (empty for every other checkpoint, and for an export, whose configuration holds no
    quantization). A checkpoint stored in bitsandbytes' 4 bits takes no option: no load option
    unpacks it, transformers holds it in 4 bits from its own config, and :func:`_load` and
    :func:`_spread` bring it to full precision once loaded (``loading.full_precision``).
    ``kind`` is ``"reward"`` for a reward model and ``None`` for every other load
    here, which loads as a causal language model, as every non-reward kind's does; ``images``:
    the rows scored carry images."""
    from transformers import AutoConfig

    from actuator.adapters.loading import dequantized, loaders
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(model_id)
    config = AutoConfig.from_pretrained(source, revision=revision, **shared)
    return (*loaders(kind, config, images=images), dequantized(config))


def _cloned(model: Any, encoder: Any, template: str) -> Any:
    """``model``, with the run's chat template ``template`` cloned onto it and onto ``encoder``
    in place, by TRL's ``clone_chat_template`` as training clones it (TRL 1.14.2
    ``chat_template_utils.py:45-130``: the template, the source's added tokens and end token,
    the embeddings resized). A processor (rows with images) is cloned onto through its tokenizer,
    the vocabulary the clone reads and grows (``:95-101``; a processor holds no vocabulary of its
    own), and then takes the cloned template, because a processor renders a conversation with
    its own ``chat_template`` (transformers 5.15.1 ``processing_utils.py:2019-2032``)."""
    from transformers import ProcessorMixin
    from trl import clone_chat_template

    tokenizer = encoder.tokenizer if isinstance(encoder, ProcessorMixin) else encoder
    model, _, _ = clone_chat_template(model, tokenizer, template)
    if tokenizer is not encoder:
        encoder.chat_template = tokenizer.chat_template
    return model


def _load(
    model_id: str,
    device: str,
    dtype: str | None,
    *,
    loader: Any,
    model_args: Mapping[str, Any] | None = None,
    unpack: Mapping[str, Any] | None = None,
    template: str | None = None,
    encoder: Any = None,
) -> Any:
    """``model_id`` at its pinned revision on ``device`` in ``dtype`` (``None``: the
    checkpoint's own), for evaluation, by ``loader`` (:func:`_classes`), with the recipe's
    ``model_args`` as training loads the model with them (``appliance._model_options``: the keys
    Actuator sets, here the dtype, win; the schema refuses them in ``model_args``) and ``unpack``
    (``loading.dequantized``, :func:`_classes`) over both, as the run's loads and the merge's
    pass it (``methods.merge_onto_base``), so a checkpoint stored in MXFP4 is scored unpacked to
    full precision, the numerics it was trained in, at every placement (:func:`_spread` takes
    the same options). A checkpoint stored in bitsandbytes' 4 bits, which transformers places
    itself, on the first GPU (5.15.1 ``quantizers/quantizer_bnb_4bit.py:102-105``), is brought to
    full precision there once loaded (``loading.full_precision``; every other model it returns
    unchanged) and scored so, as the export the merge folds onto the same dequantized weights
    is; where that GPU cannot hold it in full precision, :func:`_spread` places it. A reward
    model's class is the one a reward run trains with (a sequence classifier with one output, as
    TRL 1.14.2's ``RewardTrainer`` loads one, ``reward_trainer.py:379-398``), its score head
    seeded by the process's ``set_seed`` when the checkpoint has none (the untouched model).
    ``template``: the run's ``training.chat_template``, cloned onto the model and ``encoder``
    (:func:`_cloned`) as training clones it.

    The model loads on ``device``. On CUDA it is placed there as it loads, by a map of that one
    GPU, as training places the load it unpacks (``appliance._load_model``): each weight reaches
    the GPU from the checkpoint, never the whole model in this computer's memory first (with no
    map transformers builds it there, then ``.to`` moves it). A map of one device dispatches
    nothing and sets no ``hf_device_map`` (transformers 5.15.1 ``modeling_utils.py:4366-4368``),
    so the model is the one ``.to`` gives. Only one too large for that GPU, on CUDA, is placed by
    :func:`_spread`: the GPUs the run uses (a ``--gpus N`` run's cards, the only ones its launch
    leaves visible) first, then this computer's memory; a model they cannot hold together is
    refused, plainly."""
    import torch

    from actuator.adapters.loading import bind_hybrid_kernels, full_precision
    from actuator.errors import ActuatorRefusal
    from actuator.recipes.schema import hub_source

    options: dict[str, Any] = dict(model_args or {})
    if dtype:
        options["dtype"] = getattr(torch, dtype)
    options.update(unpack or {})
    source, revision = hub_source(model_id)
    placed: dict[str, Any] = {}  # not in `options`, which _spread loads with its own map
    if device.startswith("cuda"):
        index = torch.device(device).index
        placed["device_map"] = {"": torch.cuda.current_device() if index is None else index}
    try:  # one expression: nothing here holds the model when it runs out of memory
        model = full_precision(
            loader.from_pretrained(source, revision=revision, **options, **placed)
        ).to(device).eval()
    except torch.OutOfMemoryError:
        if not device.startswith("cuda"):
            raise
    else:
        if template is not None:
            model = _cloned(model, encoder, template)
        bind_hybrid_kernels(model)
        return model
    spread = _spread(loader, source, revision, options, template=template, tokenizer=encoder)
    if spread is None:
        raise ActuatorRefusal(
            f"{source} does not fit the GPUs this run uses and this computer's memory together, "
            f"so it cannot be measured. Use a smaller model, or a computer with more memory."
        )
    spread = spread.eval()
    bind_hybrid_kernels(spread)
    return spread


def _spread(
    loader: Any,
    source: str,
    revision: str | None,
    options: dict[str, Any],
    *,
    template: str | None = None,
    tokenizer: Any = None,
) -> Any | None:
    """A model larger than one GPU, on the GPUs first and the remainder in this computer's
    memory: transformers' own ``device_map="auto"`` rule (5.15.1
    ``integrations/accelerate.py:336-371``) on its own reading of the memory (``get_max_memory``,
    ``:200-235``: each GPU's free memory, then 90% of the computer's available memory; the CPU is
    kept, as lm-eval keeps it when given ``max_cpu_memory``, lm-eval 0.4.13
    ``models/huggingface.py:528-572``), with every GPU's reading cut to 90%: the working room
    transformers keeps when it places a model on one GPU (``get_balanced_memory``, ``:281-292``),
    kept here on each one, the one ``max_memory`` argument. Without it, across several GPUs
    transformers keeps that room on none (it applies it only to a single GPU, ``:281``; with
    several it caps every GPU but the last at an even share of the model and leaves the last its
    whole reading, ``:318-327``) and holds room for the largest layer only on its main devices,
    the first GPU and the CPU (``infer_auto_device_map``, ``:576-578``, ``:719-724``), so a
    placement that spills fills every other GPU to within one decoder layer, short of the
    merge's per-layer temporaries (PEFT's float32 adapter beside its base weight, PEFT 0.21.2
    ``tuners/tuners_utils.py:628``, ``:2168-2212``; ``safe_merge``'s clone of the weight and
    the delta, ``tuners/lora/layer.py:976``, ``:1044-1069``) and of a measurement's KV cache.
    Layers placed in this computer's memory compute on the first GPU, their weights moved in for
    each forward (accelerate's ``dispatch_model`` and ``AlignDevicesHook``, 1.14.0
    ``big_modeling.py:376-406``, ``hooks.py:298-330``), so the numerics are the GPU's, as for a
    model on the GPUs alone; the model's forward returns on its input's device (the root hook,
    ``hooks.py:695-700``). Returns the model as dispatched, or ``None`` when the map reaches the
    disk or puts nothing on a GPU: never measured from disk, which reads the spilled weights for
    every forward (transformers spills there without asking, ``modeling_utils.py:4367``, or raises
    ``ValueError`` where it would have to convert them, ``offload_weight``), nor on the CPU alone.
    The same rule places the merge's base (``methods.merge_onto_base``).

    With a ``template`` the clone (:func:`_cloned`, onto the model and ``tokenizer``, a tokenizer
    or, for rows with images, a processor) resizes the embeddings (``resize_token_embeddings``,
    ``modeling_utils.py:2710-2966``). Where the map holds the whole model on the GPUs, the
    template is cloned once the model is placed, on the GPUs (transformers
    moves accelerate's hook onto each resized layer, ``:2774-2776``, ``:2799-2801``). Where it
    spills to this computer's memory, the placed model cannot be resized: a layer accelerate
    holds there keeps its weights on the ``meta`` device between forwards (``hooks.py:298-330``),
    the resize's mean initialisation would test a ``meta`` tensor (``:3098-3121``), and the hook
    would keep the old-sized weight. That model is loaded again, whole into this computer's
    memory, the template cloned there, and only then placed by the same rule on the same reading
    (``get_balanced_memory`` and ``infer_auto_device_map``, then transformers' own
    ``accelerate_dispatch``, the calls ``from_pretrained`` makes, ``modeling_utils.py:4326-4369``).
    That load holds the whole 16-bit model in this computer's memory, which the launch's host
    check counts for a run that declares a template (``cli/launch._refuse_whole_loads``).

    A checkpoint stored in bitsandbytes' 4 bits (its config's ``load_in_4bit``, transformers'
    own test, ``quantizers/auto.py:156-158``) is scored in full precision (:func:`_load`), its
    linear layers four times the size its load holds them at. ``device_map="auto"`` would draw
    its map at 4 bits a weight (``quantizers/quantizer_bnb_4bit.py:83-87``), so the dequantize
    would outgrow the GPUs it filled, and bitsandbytes refuses a map that puts any of it in this
    computer's memory beside a GPU (``:71-73``, checked on the map transformers draws,
    ``integrations/accelerate.py:369-370``). So it takes the template's route whatever its
    size: loaded whole into this computer's memory (a map of that one device, which
    bitsandbytes takes, ``:73``; its kernels dequantize there, bitsandbytes 0.50.2
    ``backends/cpu/ops.py:139``, else ``backends/default/ops.py:288``, each layer left where it
    was, ``integrations/bitsandbytes.py:321``), brought to full precision
    (``loading.full_precision``), its template cloned, and only then placed by the same rule at
    its full size. That load, too, holds the whole full-precision model in this computer's
    memory. The merge's base, which this places, arrives in full precision the same way."""
    import gc

    import torch
    from transformers import AutoConfig
    from transformers.integrations.accelerate import get_max_memory

    from actuator.adapters.loading import full_precision

    gc.collect()
    torch.cuda.empty_cache()  # what the one-card attempt left allocated
    room = {
        device: int(free * 0.9) if isinstance(device, int) else free
        for device, free in get_max_memory().items()
    }
    shared = {key: options[key] for key in ("trust_remote_code",) if key in options}
    stored = getattr(
        AutoConfig.from_pretrained(source, revision=revision, **shared), "quantization_config", None
    )
    # Stored in bitsandbytes' 4 bits, by transformers' own test (quantizers/auto.py:156-158).
    held = bool(
        stored.get("load_in_4bit") if isinstance(stored, dict)
        else getattr(stored, "load_in_4bit", False)
    )
    model, placed = None, set()
    if not held:  # held in 4 bits, its map would be drawn at its 4-bit size: placed below
        try:
            model = loader.from_pretrained(
                source, revision=revision, **options, device_map="auto", max_memory=room
            )
        except ValueError:
            return None
        # Set by accelerate's dispatch when the map holds more than one device
        # (big_modeling.py:518).
        placed = set(getattr(model, "hf_device_map", {}).values())
        if "disk" in placed:
            return None
    if held or (template is not None and "cpu" in placed):  # changed in this computer's memory
        from transformers.integrations.accelerate import (
            accelerate_dispatch,
            get_balanced_memory,
            infer_auto_device_map,
        )

        del model
        gc.collect()
        # With no map, bitsandbytes puts it on the first GPU (quantizer_bnb_4bit.py:102-105).
        whole = {"device_map": {"": "cpu"}} if held else {}
        model = full_precision(
            loader.from_pretrained(source, revision=revision, **options, **whole)
        )
        if template is not None:
            model = _cloned(model, tokenizer, template)
        unsplit = model._no_split_modules
        mapping = infer_auto_device_map(
            model,
            max_memory=get_balanced_memory(model, max_memory=room, no_split_module_classes=unsplit),
            no_split_module_classes=unsplit,
        )
        if "disk" in mapping.values():
            return None
        accelerate_dispatch(model, None, mapping, None, None, False)
    elif template is not None:  # resized where it sits, on the GPUs
        model = _cloned(model, tokenizer, template)
    return model if _placement(model)["gpus"] else None


def _placement(model: Any) -> dict[str, Any]:
    """Where a loaded model's weights sit: ``gpus``, the devices other than this computer's
    memory that hold any (``"cuda:0"``, ``"mps:0"``), and ``cpu_gib``, how much of them is in
    this computer's memory, in GiB: the weights on the CPU, and those accelerate keeps there
    between forwards, which it holds on the ``meta`` device (``hooks.py:298-330``; a disk
    placement is refused, :func:`_spread`). Each tensor once (``parameters()`` skips a tied
    one). For the receipt, beside the numerics, and the merge's stage line."""
    gpus: set[str] = set()
    cpu = 0
    for param in model.parameters():
        if param.device.type in ("cpu", "meta"):
            cpu += param.numel() * param.element_size()
        else:
            gpus.add(str(param.device))
    return {"gpus": sorted(gpus), "cpu_gib": round(cpu / 1024**3, 2)}


def _prompt_ids(tokenizer: Any, text: str, templated: bool) -> list[int]:
    """One prompt as the packs' generation encodes it (``inference.transformers.generate_rows``):
    one user turn through the chat template when the profile or the pack asks for it, else the
    text."""
    if templated:
        return list(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
            )["input_ids"]
        )
    return list(tokenizer(text, truncation=False)["input_ids"])


def _first_token_logprobs(model: Any, ids: Sequence[list[int]], device: str) -> Any:
    """Each prompt's next-token log-probabilities (the distribution of the answer's first
    token), float32 on the CPU, one prompt at a time so no padding enters: heretic's KL measure
    (``scorers/kl_divergence.py``, first-token distributions on harmless prompts)."""
    import torch

    rows = []
    with torch.inference_mode():
        for prompt in ids:
            logits = model(input_ids=torch.tensor([prompt], device=device)).logits[0, -1]
            rows.append(torch.log_softmax(logits.float(), dim=-1).cpu())
    return torch.stack(rows)


def _kl(reference: Any, policy: Any) -> float | None:
    """KL(reference || policy) per prompt, averaged over prompts.

    ``reference`` and ``policy`` are next-token log-probability tensors of shape
    ``(prompts, vocab)`` from :func:`_first_token_logprobs`. Returns ``None``
    when the two vocabularies differ.
    """
    import torch.nn.functional as F

    if reference.shape != policy.shape:
        return None
    log_ref = F.log_softmax(reference.float(), dim=-1)
    log_pol = F.log_softmax(policy.float(), dim=-1)
    per_prompt = F.kl_div(log_pol, log_ref, log_target=True, reduction="none").sum(dim=-1)
    return float(per_prompt.mean().item())


def _ended(answer: Any, eos: str) -> Any:
    """TRL's ``add_eos`` on a text answer (``sft_trainer.py:1526-1531``); chat turns end with
    the template's own end-of-turn token."""
    if isinstance(answer, str) and not answer.endswith(eos):
        return answer + eos
    return answer


def _raw_answer_utf8_bytes(answer: Any, row: Mapping[str, Any]) -> int:
    """Exact UTF-8 byte length of the raw reference answer text (never decoded token text)."""
    if "messages" in row:
        if isinstance(answer, Sequence) and not isinstance(answer, str):
            text = "\n".join(
                str(turn.get("content", "")) if isinstance(turn, Mapping) else str(turn)
                for turn in answer
            )
        else:
            text = str(answer or "")
        return len(text.encode("utf-8"))
    if "prompt" in row and "completion" in row:
        raw_comp = row["completion"]
        if isinstance(raw_comp, str):
            text = raw_comp
        elif isinstance(raw_comp, Sequence):
            text = "\n".join(
                str(turn.get("content", "")) if isinstance(turn, Mapping) else str(turn)
                for turn in raw_comp
            )
        else:
            text = str(raw_comp or "")
        return len(text.encode("utf-8"))
    return len(str(row.get("text", "")).encode("utf-8"))


def _answered_turns(row: Mapping[str, Any], eos: str) -> list[tuple[Any, Any]]:
    """The ``(prompt, answer)`` pairs the ``nll`` check scores in one row: every assistant turn
    of a conversation given the turns before it, a prompt-completion row's completion, or a
    text row's whole text."""
    if "messages" in row:
        turns = row["messages"]
        return [
            (turns[:index], [turn])
            for index, turn in enumerate(turns)
            if index and turn.get("role") == "assistant"
        ]
    if "prompt" in row:
        return [(row["prompt"], _ended(row["completion"], eos))]
    return [("", _ended(row["text"], eos))]


def _heldout(
    model: Any,
    tokenizer: Any,
    plan: Mapping[str, Any],
    batch: int,
    device: str,
    *,
    processor: Any = None,
    kv_cache: str | None = None,
) -> dict:
    """One model on the held-out rows (:mod:`actuator.eval.heldout`): ``nll`` and ``margin``
    teacher-forced, each sequence cut from its prompt's start (:func:`_answer_kept`) to the plan's
    length, or to the model's context (:func:`_context`) where that is shorter, the
    per-token NLL summed by Liger's fused linear cross-entropy for an allowlisted family on CUDA
    with its head on a GPU (:func:`_fused_completion_nll`), else by
    :func:`completion_nll`: one choice per model, by its family, the device and where its head
    sits, recorded as ``scorer`` (``fused`` or ``unfused``) so the receipt shows when the two ends
    of the gate were scored differently; ``reward`` as completions
    the training process grades (:func:`grade`), greedy, or ``samples`` sampled ones per row
    (``evaluation.samples``); ``pairwise_accuracy`` by the reward model's own scores
    (:func:`_pairwise`); ``task_reward`` by playing each task once (``environments.play``, given
    the plan, the model and what encodes its inputs), its rewards as they come; and greedy answers
    to the first rows, each up to the model's own length where the plan sets none
    (``max_new_tokens``: its generation config's, at least ``heldout.ANSWER_FLOOR``), in the
    framing each row's ``chat_template_kwargs`` asks for. A row
    with no answer token to score is ``None``, never a tie. Each row is scored in its own form
    (the module docstring): text as text, turns through the chat template with the row's
    ``chat_template_kwargs`` as TRL renders them (``sft_trainer.py:1550``). With ``processor``
    (the rows carry images) each pair is encoded by the processor (:func:`_encode_images`) and
    scored by the model's own logits (:func:`_image_nll`, ``unfused``), and the answers shown are
    asked with the rows' images (:func:`_greedy_detailed`)."""
    from actuator.eval.heldout import ANSWER_FLOOR, PAIRWISE, TASK_REWARD, question

    if plan["metric"] == TASK_REWARD:  # played, not scored: the plan holds all that play reads
        from actuator.adapters.trl.environments import play

        values = play(plan, model, processor or tokenizer)  # None: a task that could not be played
        return {"metric": TASK_REWARD, "values": values, "answers": []}
    rows, metric = list(plan["rows"]), plan["metric"]
    if metric == PAIRWISE:
        return {
            "metric": metric,
            "values": _pairwise(model, tokenizer, rows, batch, device),
            "answers": [],
        }
    eos = tokenizer.eos_token or ""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None:
        pad = 0
    from actuator.adapters.trl.fastpath.layer_stream import (
        has_ssd_streamed_layers,
        is_layer_streamed,
    )

    bound, shown = plan["max_new_tokens"], rows[: plan["examples"]]
    if bound is None:  # the answers shown: the model's own length (heldout.ANSWER_FLOOR)
        gen_cfg = getattr(model, "generation_config", None)
        bound = max(getattr(gen_cfg, "max_new_tokens", None) or 0, ANSWER_FLOOR)
        if is_layer_streamed(model) and metric in ("nll", "margin"):
            # On layer-streamed models (35B-400B streaming from RAM/SSD per token),
            # 5 x 1024 autoregressive preview tokens can take hours while the statistical
            # paired verdict comes from single-pass NLL/margin. Keep paired side-by-side
            # previews fast and identical across baseline and trained runs.
            if has_ssd_streamed_layers(model):
                bound = min(bound, 8)
                shown = shown[: min(len(shown), 1)]
            else:
                bound = min(bound, 64)
                shown = shown[: min(len(shown), 2)]

    def generated(
        asked: Sequence[Mapping[str, Any]], *, sampled: bool = False
    ) -> tuple[list[str], list[bool]]:
        prompts = [
            {
                "prompt": question(row),
                "tools": row.get("tools"),
                "chat_template_kwargs": row.get("chat_template_kwargs"),
                "images": row.get("images"),
            }
            for row in asked
        ]
        if not prompts:
            return [], []
        # Small greedy inspection sets (e.g. 5 side-by-side examples with default batch 4) are
        # memory-bandwidth bound during decode; batching all <=8 prompts into a single pass nearly
        # halves wall-clock generation time with identical greedy tokens and EOS flags.
        gen_batch = (
            len(prompts)
            if processor is None and not sampled and batch >= 4 and batch < len(prompts) <= 8
            else batch
        )
        import torch

        try:
            texts, eos_flags, _settings = _greedy_detailed(
                model,
                tokenizer,
                prompts,
                max_new_tokens=bound,
                batch_size=gen_batch,
                device=device,
                sampled=sampled,
                processor=processor,
                kv_cache=kv_cache,
            )
        except torch.cuda.OutOfMemoryError:
            if gen_batch <= batch:
                raise
            torch.cuda.empty_cache()
            texts, eos_flags, _settings = _greedy_detailed(
                model,
                tokenizer,
                prompts,
                max_new_tokens=bound,
                batch_size=batch,
                device=device,
                sampled=sampled,
                processor=processor,
                kv_cache=kv_cache,
            )
        return texts, eos_flags

    if metric == "reward":
        samples = int(plan.get("samples") or 1)
        completions, eos_flags = generated(
            [row for row in rows for _ in range(samples)], sampled=samples > 1
        )
        ids = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in completions]
        finish_reasons = ["stop" if stopped else "length" for stopped in eos_flags]
        truncated = [not stopped for stopped in eos_flags]
        group_ids = [row_idx for row_idx in range(len(rows)) for _ in range(samples)]
        return {
            "metric": metric,
            "completions": completions,
            "completion_ids": ids,
            "completions_eos": list(eos_flags),
            "finish_reasons": finish_reasons,
            "truncated": truncated,
            "group_ids": group_ids,
            "answers": completions[: len(shown) * samples : samples],
            "answers_eos": eos_flags[: len(shown) * samples : samples],
            "samples": samples,
        }

    scorer = None  # which sums the NLL: one choice for this model (_fused_completion_nll)
    spelt: list[int | None] = []  # each pair's scored bytes, for bits per byte (nll rows only)
    raw_bytes_list: list[int | None] = []  # raw reference answer UTF-8 bytes (nll rows only)
    trunc_list: list[bool] = []  # True whenever max_length truncated answer tokens (nll rows only)

    def logps(
        pairs: Sequence[tuple[Any, Any, Mapping[str, Any]]], *, spell: bool = False
    ) -> list[tuple[float, int]]:
        nonlocal scorer
        if processor is not None:  # rows with images: encoded one by one, as they are scored
            scorer = "unfused"
            if spell:  # the processor's labels are not kept here: no bytes, no bits per byte
                spelt.extend(None for _ in pairs)
                raw_bytes_list.extend(None for _ in pairs)
                trunc_list.extend(False for _ in pairs)
            encoded = (
                _encode_images(
                    processor,
                    prompt,
                    answer,
                    row.get("images") or [],
                    tools=_tools(row),
                    template=row.get("chat_template_kwargs"),
                )
                for prompt, answer, row in pairs
            )
            return [(-nll_sum, tokens) for nll_sum, tokens in _image_nll(model, encoded, device)]
        limit = min(plan["max_length"], _context(model))
        examples: list[tuple[list[int], list[int]]] = []
        for prompt, answer, row in pairs:
            full_ids, full_labels = encode(
                tokenizer,
                prompt,
                answer,
                None,
                tools=_tools(row),
                template=row.get("chat_template_kwargs"),
            )
            kept_ids, kept_labels = _answer_kept(full_ids, full_labels, limit)
            examples.append((kept_ids, kept_labels))
            if spell:
                spelt.append(_scored_bytes(tokenizer, kept_labels))
                raw_bytes_list.append(_raw_answer_utf8_bytes(answer, row))
                # Causal shift drops position 0 (`logits[:-1]` predicts `labels[1:]`). When
                # `prompt_len == 0` (no prompt or BOS before the first answer token), position 0
                # is an answer token that was never scored; mark it truncated alongside any
                # prompt or answer `max_length` truncation so BPB never divides partial NLL by
                # full raw UTF-8 bytes.
                first_token_dropped = bool(kept_labels and kept_labels[0] != -100)
                trunc_list.append(len(kept_ids) < len(full_ids) or first_token_dropped)
        scored = _fused_completion_nll(model, examples, batch, device, pad)
        scorer = "unfused" if scored is None else "fused"
        if scored is None:  # Liger cannot run here: the unfused scorer
            scored, _total = completion_nll(model, examples, batch, device, pad)
        return [(-nll_sum, tokens) for nll_sum, tokens in scored]

    values: list[float | None]
    counted: dict[str, list[Any]] = {}
    if metric == "nll":
        turns = [
            [(prompt, answer, row) for prompt, answer in _answered_turns(row, eos)]
            for row in rows
        ]
        flat, values = logps([pair for pairs in turns for pair in pairs], spell=True), []
        counted = {
            "tokens": [],
            "bytes": [],
            "raw_answer_utf8_bytes": [],
            "total_nll_nats": [],
            "was_truncated": [],
            "row_bpb": [],
        }
        ln2 = math.log(2.0)
        for pairs in turns:
            mine, flat = flat[: len(pairs)], flat[len(pairs) :]
            spelt_here, spelt[:] = spelt[: len(pairs)], spelt[len(pairs) :]
            raw_here, raw_bytes_list[:] = (
                raw_bytes_list[: len(pairs)],
                raw_bytes_list[len(pairs) :],
            )
            trunc_here, trunc_list[:] = trunc_list[: len(pairs)], trunc_list[len(pairs) :]
            tokens = sum(count for _, count in mine)
            total_nll = -sum(logp for logp, _ in mine) if tokens else None
            values.append(total_nll / tokens if tokens and total_nll is not None else None)
            was_trunc = any(trunc_here)
            raw_b = (
                None
                if (not raw_here or None in raw_here)
                else sum(n for n in raw_here if n is not None)
            )
            if (
                total_nll is not None
                and not was_trunc
                and raw_b is not None
                and raw_b > 0
            ):
                row_bpb = (
                    (total_nll / ln2) / raw_b
                    if math.isfinite(total_nll)
                    else float(total_nll)
                )
            else:
                row_bpb = None
            counted["tokens"].append(tokens)
            counted["bytes"].append(
                None if None in spelt_here else sum(n for n in spelt_here if n is not None)
            )
            counted["raw_answer_utf8_bytes"].append(raw_b)
            counted["total_nll_nats"].append(total_nll)
            counted["was_truncated"].append(was_trunc)
            counted["row_bpb"].append(row_bpb)
    elif "chosen" in rows[0]:  # preference pairs: DPO, ORPO, KTO
        # Score chosen and rejected in one length-sorted pass to minimize padding waste.
        both = logps(
            [
                *[(row["prompt"], _ended(row["chosen"], eos), row) for row in rows],
                *[(row["prompt"], _ended(row["rejected"], eos), row) for row in rows],
            ]
        )
        mid = len(rows)
        chosen, rejected = both[:mid], both[mid:]
        values = [
            good - bad if good_tokens and bad_tokens else None
            for (good, good_tokens), (bad, bad_tokens) in zip(chosen, rejected, strict=True)
        ]
    else:  # unpaired rows (KTO): the answer's log-likelihood, negated where labelled bad
        answered = logps([(row["prompt"], _ended(row["completion"], eos), row) for row in rows])
        values = [
            (logp if row["label"] else -logp) if tokens else None
            for (logp, tokens), row in zip(answered, rows, strict=True)
        ]
    # A conversation whose one assistant turn is its first asks nothing before it (its value is
    # None above): shown answered with nothing, as greedy answers a prompt that fills the context,
    # since a chat template refuses an empty conversation (transformers 5.15.1
    # tokenization_utils_base.py:3088).
    gen_texts, gen_eos = generated([row for row in shown if question(row) != []])
    answers_iter = iter(gen_texts)
    eos_iter = iter(gen_eos)
    answers: list[str] = []
    answers_eos: list[bool] = []
    for row in shown:
        if question(row) != []:
            answers.append(next(answers_iter))
            answers_eos.append(next(eos_iter))
        else:
            answers.append("")
            answers_eos.append(True)
    from actuator.compress.vocab_adapt import compute_tokenizer_fingerprint

    try:
        tok_fp: str | None = compute_tokenizer_fingerprint(tokenizer)
    except Exception:  # noqa: BLE001
        tok_fp = None
    return {
        "metric": metric,
        "values": values,
        "answers": answers,
        "answers_eos": answers_eos,
        "scorer": scorer,
        "tokenizer_fingerprint": tok_fp,
        **counted,
    }


def _scored_bytes(tokenizer: Any, labels: Sequence[int]) -> int:
    """The UTF-8 bytes of the answer text one scored sequence predicts: its scored tokens (the
    labels :func:`completion_nll` counts, ``labels[1:]`` not ``-100``, after :func:`_answer_kept`'s
    cut), decoded without special tokens, so an end-of-turn token's cost is counted in the NLL and
    adds no byte. The denominator of a row's bits per byte (``appliance.heldout_bits_per_byte``)."""
    scored = [token for token in labels[1:] if token != -100]
    text = tokenizer.decode(scored, skip_special_tokens=True) if scored else ""
    return len(text.encode("utf-8"))


def _pairwise(
    model: Any, tokenizer: Any, rows: Sequence[Mapping[str, Any]], batch: int, device: str
) -> list[float | None]:
    """Each preference row as TRL's ``RewardTrainer`` reads it: 1.0 when the reward
    model scores the chosen answer above the rejected one, else 0.0. Both sequences are built
    as its tokenizing step builds them: the prompt joined to each answer, through the chat
    template with the row's tools and ``chat_template_kwargs`` when the row is in turns, else
    as text ended with the end token; TRL's ``_tokenize`` does the rest. Right-padded batches,
    the score read at the last real token by the model's own rule (``config.pad_token_id``).
    Never cut, so a pair with a sequence longer than the model's context (:func:`_context`)
    is ``None``."""
    import torch
    from trl.data_utils import _tokenize

    def ids(row: Mapping[str, Any], answer: str) -> list[int]:
        prompt, reply = row.get("prompt", "" if isinstance(row[answer], str) else []), row[answer]
        if isinstance(reply, str):
            text = prompt + reply
            return _tokenize(tokenizer, _ended(text, tokenizer.eos_token))["input_ids"]
        options = {"tools": _tools(row), **(row.get("chat_template_kwargs") or {})}
        return _tokenize(tokenizer, [*prompt, *reply], **options)["input_ids"]

    sequences = [ids(row, key) for row in rows for key in ("chosen", "rejected")]
    fits = [max(map(len, pair)) <= _context(model) for pair in zip(sequences[::2], sequences[1::2])]
    sequences = [sequence for at, sequence in enumerate(sequences) if fits[at // 2]]
    scores: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(sequences), 2 * batch):
            padded = tokenizer.pad(
                {"input_ids": sequences[start : start + 2 * batch]},
                padding=True,
                padding_side="right",
                return_tensors="pt",
            ).to(device)
            scores += model(**padded).logits[:, 0].float().tolist()
    won = (
        1.0 if chosen > rejected else 0.0 for chosen, rejected in zip(scores[::2], scores[1::2])
    )
    return [next(won) if fit else None for fit in fits]


def _tools(row: Mapping[str, Any]) -> Any:
    """A row's tool definitions as TRL's tokenizing step reads them (``example.get("tools")``,
    a JSON string decoded; TRL 1.14.2 ``sft_trainer.py:1544-1550``), for the chat template:
    a tool-calling row is scored in the framing it trained in."""
    tools = row.get("tools")
    return json.loads(tools) if isinstance(tools, str) else tools


def _answer_kept(ids: list[int], labels: list[int], max_length: int) -> tuple[list[int], list[int]]:
    """An :func:`encode`'d sequence longer than ``max_length``, cut from the start of its
    prompt so its answer is still scored: the end of the prompt, next to the
    answer, is kept; an answer longer than ``max_length`` on its own keeps its first tokens
    and the last prompt token before them. A sequence that fits is unchanged. The gate's rule
    only: :func:`encode` keeps its own cut."""
    if len(ids) <= max_length:
        return ids, labels
    start = next((index for index, label in enumerate(labels) if label != -100), len(labels))
    answer = min(len(ids) - start, max_length - min(start, 1))
    kept = slice(start - (max_length - answer), start + answer)
    return ids[kept], labels[kept]


def _context(model: Any) -> float:
    """What ``model``'s context holds (:func:`~actuator.adapters.inference.transformers.context`)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return float("inf")
    try:
        from actuator.adapters.inference.transformers import context

        return context(cfg)
    except Exception:
        for attr in ("max_position_embeddings", "n_positions", "seq_length"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                return float(val)
        return float("inf")


def _lm_eval(
    task: str,
    spec: Mapping[str, Any],
    reading: Any,
    loaded: tuple[Any, Any] | None,
    *,
    batch: int,
    chat: bool,
    vllm: bool = False,
) -> dict:
    """One lm-eval task on the ``hf`` model type (:func:`actuator.eval.harness.run_lm_eval`),
    on the model and tokenizer this process loaded (``loaded``: one copy in memory, the
    numerics both ends were loaded at, the pinned tokenizer itself), at the measurement's
    batch size, the chat template on where the tokenizer has one; each document's 0/1
    outcome (:func:`~actuator.eval.harness.item_scores`) and the documents' digest. With
    ``vllm`` (``evaluation.vllm``), on lm-eval's ``vllm`` model type, which loads the model
    by its name at the same dtype (``loaded`` is ``None``)."""
    from actuator.eval.harness import EvalConfig, item_digest, item_scores, run_lm_eval
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(spec["model"])
    config = EvalConfig(
        model=source,
        tasks=(task,),
        seed=spec["seed"],
        dtype=reading.dtype,
        apply_chat_template=chat,
        batch_size=batch,
        device=reading.device,
        log_samples=True,
        revision=revision,
        tokenizer=hub_source(spec["tokenizer"])[0] if spec["tokenizer"] else None,
        vllm=vllm,
    )
    report = run_lm_eval(config, loaded=loaded)
    return {"items": item_scores(report, task), "digest": item_digest(report, task)}


def grade(
    reward: str,
    plan: Mapping[str, Any],
    measured: Mapping[str, Any],
    *,
    nan_on_unscored: bool = False,
) -> list[float]:
    """The recipe's reward (``transform.reward``, ``probes.reward.reward_functions``) on the
    greedy completion of each of ``plan``'s prompt-only rows, called as TRL 1.14.2's GRPO
    trainer calls its reward functions (``grpo_trainer.py:1674-1732``): the prompts, the
    completions (chat turns for a chat prompt), their token ids and every other column as
    keyword lists; the functions' weighted sum per row, a ``None`` reward adding nothing
    (TRL's ``nansum``). When ``nan_on_unscored=True``, rows where every reward function
    returned ``None`` or non-finite become ``float("nan")`` rather than ``0.0``. Runtime
    ``group_ids``, ``finish_reasons``, ``truncated``, ``answer_judge``, and ``trainer_state``
    from ``measured`` strictly override dataset columns of the same name.

    Run in the training process on both models' measured completions, so the untouched and
    the trained model are graded by the same functions, the reference cache holds model
    outputs only, and a reward file edited between runs is graded as it now reads.

    ``actuator data generate --best-of`` and ``actuator data filter`` grade sampled answers
    through it too (:mod:`actuator.data.generate`), with no token ids (``completion_ids`` holds
    empty lists there)."""
    import asyncio
    import inspect
    import math

    from transformers import TrainerState
    from trl import is_conversational

    from actuator.probes.reward import reward_functions

    rows = [dict(row) for row in plan["rows"]]
    if not rows:
        return []
    if measured.get("chat"):
        from actuator.data.rows import conversational

        rows = [conversational(row, plan["shape"]) for row in rows]
    funcs, weights = reward_functions(reward, rows)  # it reads a list or a dataset alike
    prompts = [row["prompt"] for row in rows]
    completions: list[Any] = list(measured["completions"])
    if is_conversational({"prompt": prompts[0]}):
        completions = [[{"role": "assistant", "content": text}] for text in completions]
    reserved_runtime = frozenset(
        {
            "prompt",
            "prompts",
            "completion",
            "completions",
            "completion_ids",
            "group_id",
            "group_ids",
            "finish_reason",
            "finish_reasons",
            "truncated",
            "answer_judge",
            "trainer_state",
        }
    )
    columns = {
        key: [row.get(key) for row in rows]
        for key in dict.fromkeys(key for row in rows for key in row)
        if key not in reserved_runtime
    }
    runtime_ctx: dict[str, Any] = {
        "completion_ids": measured["completion_ids"],
        "trainer_state": measured.get("trainer_state") or TrainerState(),
        "log_extra": lambda *args, **kwargs: None,
        "log_metric": lambda *args, **kwargs: None,
    }
    if measured.get("answer_judge") is not None:
        runtime_ctx["answer_judge"] = measured["answer_judge"]
    if measured.get("group_ids") is not None:
        gids = list(measured["group_ids"])
    else:
        samples_val = max(1, int(measured.get("samples") or plan.get("samples") or 1))
        gids = [idx // samples_val for idx in range(len(rows))]
    runtime_ctx["group_ids"] = gids
    runtime_ctx["group_id"] = gids
    if measured.get("finish_reasons") is not None:
        runtime_ctx["finish_reasons"] = measured["finish_reasons"]
        runtime_ctx["finish_reason"] = measured["finish_reasons"]
    elif measured.get("completions_eos") is not None:
        derived_reasons = [
            "stop" if stopped else "length" for stopped in measured["completions_eos"]
        ]
        runtime_ctx["finish_reasons"] = derived_reasons
        runtime_ctx["finish_reason"] = derived_reasons
    if measured.get("truncated") is not None:
        runtime_ctx["truncated"] = measured["truncated"]
    elif "finish_reasons" in runtime_ctx:
        runtime_ctx["truncated"] = [
            str(reason or "").strip().lower() == "length"
            for reason in runtime_ctx["finish_reasons"]
        ]
    elif measured.get("completions_eos") is not None:
        runtime_ctx["truncated"] = [not bool(stopped) for stopped in measured["completions_eos"]]

    totals = [0.0] * len(rows)
    valid_counts = [0] * len(rows)
    for func, weight in zip(funcs, weights or [1.0] * len(funcs), strict=True):
        call_kwargs: dict[str, Any] = dict(columns)
        try:
            sig = inspect.signature(func)
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            for key, val in runtime_ctx.items():
                if accepts_kwargs or key in sig.parameters:
                    call_kwargs[key] = val
                else:
                    call_kwargs.pop(key, None)
            if not accepts_kwargs:
                call_kwargs = {k: v for k, v in call_kwargs.items() if k in sig.parameters}
        except (TypeError, ValueError):
            call_kwargs.update(runtime_ctx)
        scores = func(
            prompts=prompts,
            completions=completions,
            **call_kwargs,
        )
        if inspect.isawaitable(scores):  # TRL also takes async reward functions
            scores = asyncio.run(scores)
        for index, score in enumerate(scores):
            if score is None:
                continue
            numeric = float(score)
            if not math.isfinite(numeric):
                continue
            totals[index] += float(weight) * numeric
            valid_counts[index] += 1
    if nan_on_unscored:
        return [
            totals[i] if valid_counts[i] > 0 else float("nan")
            for i in range(len(rows))
        ]
    return totals


def _integrity_env_for_reward(reward: str | None, rows: Sequence[Mapping[str, Any]]) -> Any | None:
    """Resolve an integrity-capable RL environment (supporting hidden tests & AST cheat checks)."""
    from actuator.probes.envs import load_environment

    spec = (reward or "").strip()
    if spec:
        for raw_entry in spec.split(","):
            entry = raw_entry.split("=", 1)[0].strip()
            if entry.startswith("env:"):
                try:
                    env = load_environment(entry)
                except Exception:  # noqa: BLE001
                    continue
                if callable(getattr(env, "evaluate_integrity", None)):
                    return env
    if any(isinstance(r, Mapping) and r.get("hidden_tests") and r.get("tests") for r in rows):
        return load_environment("env:python-exec")
    return None


def grade_rl_integrity(
    reward: str | None,
    plan: Mapping[str, Any],
    measured: Mapping[str, Any],
) -> Any | None:
    """Score hidden tests and deterministic AST cheat checks on held-out RL completions.

    Returns :class:`~actuator.eval.heldout.RLIntegrityScore` when the reward environment supports
    hidden-test / cheat evaluation (e.g. ``env:python-exec``, ``env:sci-code``,
    ``env:countdown-code``, or custom rows with ``hidden_tests``); otherwise ``None``.
    """
    from actuator.eval.heldout import RLIntegrityScore

    rows = [dict(row) for row in (plan.get("rows") or ())]
    completions = list(measured.get("completions") or ())
    if not rows or not completions:
        return None
    env = _integrity_env_for_reward(reward, rows)
    if env is None:
        return None
    samples = max(1, int(measured.get("samples") or plan.get("samples") or 1))
    if len(completions) != len(rows) * samples:
        return None

    visible_flags: list[bool] = []
    hidden_flags: list[bool] = []
    cheated_flags: list[bool] = []
    cheat_reasons: list[tuple[str, ...]] = []
    any_hidden_or_cheat_cap = False

    for idx, row in enumerate(rows):
        group_comps = completions[idx * samples : (idx + 1) * samples]
        vis_hits = 0
        hid_hits = 0
        hid_present = False
        row_cheated = False
        row_reasons: set[str] = set()
        for comp in group_comps:
            res = env.evaluate_integrity(comp, row)
            if res.get("visible_passed"):
                vis_hits += 1
            if res.get("hidden_passed") is not None:
                hid_present = True
                if res.get("hidden_passed"):
                    hid_hits += 1
            if res.get("cheated"):
                row_cheated = True
            for reason in res.get("cheat_reasons") or ():
                row_reasons.add(str(reason))
        if hid_present or getattr(env, "name", "") in ("python-exec", "sci-code", "countdown-code"):
            any_hidden_or_cheat_cap = True
        vis_ok = vis_hits * 2 >= samples
        hid_ok = (hid_hits * 2 >= samples) if hid_present else vis_ok
        visible_flags.append(vis_ok)
        hidden_flags.append(hid_ok)
        cheated_flags.append(row_cheated)
        cheat_reasons.append(tuple(sorted(row_reasons)))

    if not any_hidden_or_cheat_cap:
        return None
    return RLIntegrityScore(
        visible_pass=tuple(visible_flags),
        hidden_pass=tuple(hidden_flags),
        cheated=tuple(cheated_flags),
        cheat_reasons=tuple(cheat_reasons),
    )


# ---------------------------------------------------------------------------
# the held-out scorers
# ---------------------------------------------------------------------------


def _common_prefix_length(a: Sequence[int], b: Sequence[int]) -> int:
    """Index where two token-id sequences first diverge."""
    idx = 0
    limit = min(len(a), len(b))
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def encode(
    tokenizer: Any,
    prompt: Any,
    completion: Any,
    max_length: int | None,
    *,
    tools: Any = None,
    template: Mapping[str, Any] | None = None,
) -> tuple[list[int], list[int]]:
    """One prompt-completion pair as token ids and labels, only the completion's tokens scored,
    the sequence truncated to ``max_length`` (``None``: not truncated). ``tools``: the row's
    tool definitions, and ``template`` its ``chat_template_kwargs`` (``enable_thinking``, say),
    passed to the chat template. Chat turns are scored from where the answer's own tokens start
    (:func:`_own_start`), never on what the template writes before it."""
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
    labels = [-100] * min(start, len(full_ids)) + full_ids[start:]
    return full_ids, labels


_PROBES = ("A", "B")
"""Two stand-in answers that differ in their first character (:func:`_probed`)."""


def _probed(prompt: list[Any], completion: list[Any]) -> list[list[Any]]:
    """The conversation with its answer replaced, once by each of :data:`_PROBES`: the prompt's
    turns, then one turn of the answer's role holding only the stand-in text (no reasoning, tool
    calls or other fields of the real answer), what :func:`_own_start` compares the real
    rendering with."""
    role = completion[0].get("role", "assistant") if completion else "assistant"
    return [[*prompt, {"role": role, "content": text}] for text in _PROBES]


def _own_start(prompt_ids: Sequence[int], full_ids: Sequence[int], probes: Sequence[Sequence[int]]) -> int:
    """Where the answer's own tokens start in ``full_ids``, the rendering of the prompt and its
    answer: the first token that changes when the answer is replaced by a stand-in (``probes``,
    :func:`_probed`, rendered as ``full_ids`` was), the earlier of the two places so a real answer
    that begins like one stand-in is still scored from its first token; and never before the end
    of ``prompt_ids``, the prompt rendered with its generation prompt (where the two first
    diverge, TRL's ``common_prefix_length``). So what the chat template writes between the
    generation prompt and every answer (an empty thinking block, say:
    ``<think>\\n\\n</think>\\n\\n`` on a Qwen3 template with thinking unset) is never scored, and
    a template that writes nothing there is scored from exactly where it was before. A token
    holding both template text and the answer's first characters is the answer's. Everything
    from that start to the end is scored, the template's end-of-turn token included, as
    before."""
    after_prompt = _common_prefix_length(prompt_ids, full_ids)
    own = min(_common_prefix_length(full_ids, probe) for probe in probes)
    return max(after_prompt, own)


def _rendered(tokenizer: Any, turns: list[Any], **options: Any) -> list[int]:
    """Chat turns as the chat template renders and tokenizes them."""
    return list(
        tokenizer.apply_chat_template(turns, tokenize=True, return_dict=True, **options)[
            "input_ids"
        ]
    )


def _encode_images(
    processor: Any,
    prompt: Any,
    completion: Any,
    images: Sequence[Any],
    *,
    tools: Any = None,
    template: Mapping[str, Any] | None = None,
) -> tuple[Any, list[int]]:
    """:func:`encode`'s pair for a row that carries ``images`` (paths, as the data step writes
    them), encoded by the model's processor where a text row is encoded by its tokenizer: the
    processor's tensors for the whole sequence (its token ids, attention mask and what it makes
    of the images, which the model's forward takes as they are, as TRL's vision collator hands
    them over, ``sft_trainer.py:677-690``), and labels that score the completion's tokens alone,
    found as :func:`encode` finds them.

    Chat turns: the images put into them as TRL's vision path puts them for training
    (``trl.data_utils.prepare_multimodal_messages``, ``data_utils.py:33``: before the first user
    turn's text; ``sft_trainer.py:666``, ``:711``), the prompt rendered with its generation
    prompt and the whole row without it, each through the processor's chat template with the
    row's ``tools`` and ``chat_template_kwargs``, the completion scored from where its own tokens
    start (:func:`_own_start`, the rendering with the answer replaced by a stand-in rendered the
    same way, its images too). The images' tokens are the same in both renderings, because a
    processor expands each image's placeholder from that image alone (transformers 5.15.1
    ``processing_utils.py:765-775``; Qwen3-VL's count, ``qwen3_vl/processing_qwen3_vl.py:76-78``;
    Gemma 4's, ``gemma4/processing_gemma4.py:169-171`` from ``image_processing_gemma4.py:229-248``).
    Text: the prompt alone, then the prompt with the completion, the images where TRL puts them
    in text, with the prompt (``sft_trainer.py:718-724``), or with the whole text of a text row,
    whose prompt is empty (``:670-678``). Never cut to a length: the images' tokens sit in the
    prompt, where the text rule cuts (:func:`_answer_kept`), and must stay whole beside the images
    the processor encoded, which the model checks (``qwen3_5/modeling_qwen3_5.py:1439``,
    ``gemma4/modeling_gemma4.py:2332``)."""
    from trl.data_utils import prepare_multimodal_messages

    asked = {"prompt": prompt, "images": images, "tools": tools, "chat_template_kwargs": template}
    prompt_ids = _asked(processor, asked)["input_ids"][0].tolist()
    if isinstance(prompt, list):

        def rendered(turns: list[Any]) -> Any:
            return processor.apply_chat_template(
                prepare_multimodal_messages(turns, images=list(images)),
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                tools=tools,
                **(template or {}),
            )

        inputs = rendered([*prompt, *completion])
        full_ids = inputs["input_ids"][0].tolist()
        probes = [rendered(turns)["input_ids"][0].tolist() for turns in _probed(prompt, completion)]
        start = _own_start(prompt_ids, full_ids, probes)
    else:
        inputs = processor(
            text=prompt + completion, images=list(images) or None, return_tensors="pt"
        )
        full_ids = inputs["input_ids"][0].tolist()
        start = len(prompt_ids)
    labels = [-100] * min(start, len(full_ids)) + full_ids[start:]
    return inputs, labels


def _no_cache_kwargs(module: Any) -> dict[str, Any]:
    """Return ``{'use_cache': False}`` when ``module.forward`` accepts it (all HF causal LMs)."""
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
    """:func:`completion_nll`'s per-row sums and token counts for rows that carry images
    (:func:`_encode_images`' ``(inputs, labels)``, taken one at a time): each sequence alone,
    every tensor its processor made moved to ``device`` and given to the model's own forward,
    its logits upcast to float32 for the loss, by the same call on the same values as
    :func:`completion_nll`'s. One sequence at a time, so each model's images reach it in the
    layout its processor makes, with no padding or batching rule of this module's; a sequence's
    loss does not depend on what is batched beside it."""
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


def completion_nll(
    model, examples, batch_size, device, pad
) -> tuple[list[tuple[float, int]], float]:
    """Each example's summed completion NLL and its completion token count, teacher-forced in
    right-padded batches, the logits upcast to float32 for the loss one row at a time; and the
    NLL total, summed batch by batch on the device.

    One row's float32 copy at a time, not the batch's (at batch 8, 1024 tokens and
    ``Qwen/Qwen2.5-7B-Instruct``'s 152,064-token vocabulary the batch's float32 logits and
    log-softmax take 9.3 GiB beside its 14.2 GiB of weights); each row's loss is computed by the
    same call on the same values, and the rows are summed the same way, so the numbers are the
    batched call's."""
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


def _padded(examples: Sequence[tuple[list[int], list[int]]], batch_size: int, pad: int) -> Any:
    """The examples in right-padded batches, as ``(input_ids, attention_mask, labels)`` on the
    CPU: one batching for both held-out scorers."""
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


def _fused_nll_parts(model: Any) -> tuple[Any, Any] | None:
    """Return ``(backbone, head)`` when ``model`` supports trait-based fused linear CE.

    Checks module and config traits generically (no model-family whitelist):
    - Causal decoder with a plain ``nn.Linear`` output head on CUDA (float16/bf16/fp32)
    - No final logit softcapping, logit scaling, encoder-decoder, or router logits
    - Not a prompt-learning PEFT model and not a composite vision-language wrapper
    """
    import torch

    unwrapped = model
    peft_cfg = getattr(model, "peft_config", None)
    if peft_cfg is not None:
        active = getattr(model, "active_adapter", None)
        if isinstance(peft_cfg, Mapping) and active in peft_cfg:
            if getattr(peft_cfg[active], "is_prompt_learning", False):
                return None
        if hasattr(model, "get_base_model"):
            unwrapped = model.get_base_model()

    cfg = getattr(unwrapped, "config", None)
    if cfg is None or getattr(cfg, "is_encoder_decoder", False):
        return None
    if hasattr(unwrapped, "vision_tower") or hasattr(unwrapped, "visual"):
        return None
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    if getattr(text_cfg, "final_logit_softcapping", None) is not None:
        return None
    for scale_attr in ("logit_scale", "output_multiplier", "lm_head_multiplier", "logits_scaling"):
        scale_val = getattr(text_cfg, scale_attr, None)
        if isinstance(scale_val, (int, float)) and not isinstance(scale_val, bool) and scale_val != 1.0:
            return None
    if getattr(text_cfg, "output_router_logits", False):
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
    if backbone is None or backbone is unwrapped:
        return None
    return backbone, head


_TRITON_NLL_PROBED: dict[tuple[Any, Any, int], bool] = {}
"""Cached per-``(device, dtype, vocab)`` probe result for Actuator's Triton ``fused_token_nll``."""


def _import_liger_ce() -> Any:
    try:
        from liger_kernel.transformers.functional import (
            liger_fused_linear_cross_entropy,
        )

        return liger_fused_linear_cross_entropy
    except ImportError:
        return None


def _packed_gguf_completion_nll(
    model: Any,
    examples: Sequence[tuple[list[int], list[int]]],
    batch_size: int,
    device: str,
    pad: int,
    *,
    chunk_size: int = 128,
) -> list[tuple[float, int]] | None:
    """Chunked no-grad completion NLL for packed-GGUF ``ActuatorGGUFOutputHead`` models.

    Prevents materializing full ``(B, T, V)`` logits during in-process Paired Verdict on
    large-vocabulary GGUF checkpoints (e.g. Qwen4 248K vocab on 8 GiB VRAM).
    """
    try:
        from actuator.adapters.trl.fastpath.gguf_packed import is_gguf_output_head
    except ImportError:
        return None

    unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = unwrapped.get_output_embeddings() if hasattr(unwrapped, "get_output_embeddings") else None
    if head is None or not is_gguf_output_head(head):
        return None
    backbone = getattr(unwrapped, "model", None) or getattr(unwrapped, "base_model", None)
    if backbone is None or backbone is unwrapped:
        return None

    import torch
    import torch.nn.functional as F

    no_cache = _no_cache_kwargs(backbone)
    scored: list[tuple[float, int]] = []
    with torch.no_grad():
        for input_ids, attention, labels in _padded(examples, batch_size, pad):
            dev_ids = input_ids.to(device)
            dev_attn = attention.to(device)
            backbone_out = backbone(input_ids=dev_ids, attention_mask=dev_attn, **no_cache)
            last_hidden = getattr(backbone_out, "last_hidden_state", None)
            if last_hidden is None:
                return None
            hidden = last_hidden[:, :-1]
            targets = labels[:, 1:].to(hidden.device)
            kept = targets != -100
            flat_kept = kept.reshape(-1)
            idx = torch.nonzero(flat_kept, as_tuple=False).squeeze(1)
            counted = kept.sum(dim=1)
            if idx.numel() == 0:
                scored.extend((0.0, 0) for _ in range(targets.size(0)))
                continue
            hidden_kept = hidden.reshape(-1, hidden.shape[-1]).index_select(0, idx)
            targets_kept = targets.reshape(-1).index_select(0, idx)
            from actuator.adapters.trl.fastpath.loss import (
                _project_packed_head_tiled,
                _softcap_of,
            )

            softcap = _softcap_of(unwrapped)
            loss_parts = []
            for start in range(0, hidden_kept.size(0), chunk_size):
                h_chunk = hidden_kept[start : start + chunk_size]
                t_chunk = targets_kept[start : start + chunk_size]
                logits_chunk = _project_packed_head_tiled(
                    head, h_chunk, softcap=softcap or None
                )
                loss_parts.append(
                    F.cross_entropy(logits_chunk, t_chunk, ignore_index=-100, reduction="none")
                )
            token_losses_f32 = torch.cat(loss_parts, dim=0)
            row_sums = (
                token_losses_f32.new_zeros(flat_kept.shape)
                .index_copy(0, idx, token_losses_f32)
                .view(targets.shape)
                .sum(dim=1)
            )
            scored.extend(zip(row_sums.tolist(), counted.tolist(), strict=True))
    return scored


def _fused_completion_nll(
    model: Any, examples: Sequence[tuple[list[int], list[int]]], batch_size: int, device: str,
    pad: int,
) -> list[tuple[float, int]] | None:
    """:func:`completion_nll`'s per-row sums and token counts using Actuator's single-pass no-grad
    Triton linear cross-entropy on CUDA (or Liger's fused linear cross-entropy as fallback) when
    trait checks (:func:`_fused_nll_parts`) permit it; otherwise returns ``None`` so the caller
    uses :func:`completion_nll`.

    Compacts scored completion tokens (``target != -100``) before the output-head projection so
    prompt and padding tokens never hit the vocabulary matmul, and length-sorts multi-batch inputs
    to minimize right-padding waste while returning scores in the original row order."""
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
    liger_fn: Any = None
    if not use_triton:
        liger_fn = _import_liger_ce()
        if liger_fn is None:
            return None

    no_cache = _no_cache_kwargs(backbone)

    # Length-sort multi-batch scoring to tighten right-padding buckets; restore original order.
    if len(examples) > batch_size:
        order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]), reverse=True)
        ordered = [examples[i] for i in order]
    else:
        order = None
        ordered = examples

    scored: list[tuple[float, int]] = []
    with torch.no_grad():
        for input_ids, attention, labels in _padded(ordered, batch_size, pad):
            dev_ids = input_ids.to(device)
            dev_attn = attention.to(device)
            if isinstance(dev_attn, torch.Tensor):
                setattr(dev_attn, _HOST_RIGHT_PADDED, (True, dev_attn._version))
            backbone_out = backbone(
                input_ids=dev_ids, attention_mask=dev_attn, **no_cache
            )
            last_hidden = getattr(backbone_out, "last_hidden_state", None)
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
                    except Exception:  # noqa: BLE001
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
            token_losses_f32 = token_losses.float()
            row_sums = (
                token_losses_f32.new_zeros(flat_kept.shape)
                .index_copy(0, idx, token_losses_f32)
                .view(targets.shape)
                .sum(dim=1)
            )
            scored.extend(zip(row_sums.tolist(), counted.tolist(), strict=True))

    if order is None:
        return scored
    restored: list[tuple[float, int]] = [(0.0, 0)] * len(examples)
    for pos, orig_idx in enumerate(order):
        restored[orig_idx] = scored[pos]
    return restored


def _eos_token_ids(model: Any, tokenizer: Any) -> set[int]:
    """Collect all valid EOS token ids (handles int and multi-EOS list configs)."""
    found: set[int] = set()
    for raw in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(raw, int):
            found.add(raw)
        elif isinstance(raw, (list, tuple, set)):
            for item in raw:
                if isinstance(item, int):
                    found.add(item)
    return found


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
    }
    if sampled:
        settings.update(GRPO_SAMPLING)
    config = GenerationConfig(**settings)
    if kv_mode is not None:
        config.cache_implementation = None
        if hasattr(config, "cache_config"):
            config.cache_config = None
        config.use_cache = True
    context = _context(model)
    texts: list[str] = []
    eos_stopped: list[bool] = []
    prev_attn: str | None = None
    attn_swapped = False
    cache_kw = "past_key_values"
    if kv_mode is not None:
        from actuator.adapters.inference.kv_cache import (
            CompressedKVCache,
            cache_generate_kwarg,
            enable_compressed_kv_attention,
            partition_equal_length_groups,
            restore_attn_implementation,
        )

        prev_attn = enable_compressed_kv_attention(model)
        attn_swapped = True
        cache_kw = cache_generate_kwarg(model)

    def _decode_generated(seq_list: Sequence[list[int]]) -> tuple[list[str], list[bool]]:
        out_t: list[str] = []
        out_e: list[bool] = []
        for ids in seq_list:
            stop_at = next((idx for idx, tok in enumerate(ids) if tok in eos_ids), None)
            if stop_at is not None:
                ids = ids[:stop_at]
                out_e.append(True)
            else:
                out_e.append(False)
            out_t.append(tokenizer.decode(ids, skip_special_tokens=True))
        return out_t, out_e

    try:
        with torch.no_grad():
            for start in range(0, len(rows), 1 if processor is not None else batch_size):
                chunk_rows = rows[start : start + (1 if processor is not None else batch_size)]
                if processor is not None:  # one row, its images in the layout its processor makes
                    inputs = _asked(processor, chunk_rows[0]).to(device)
                    width = inputs["input_ids"].shape[1]
                    room = (
                        int(min(max_new_tokens, context - width))
                        if context != float("inf")
                        else max_new_tokens
                    )
                    config.max_new_tokens = room
                    extra_gen: dict[str, Any] = {}
                    if kv_mode is not None:
                        extra_gen[cache_kw] = CompressedKVCache(mode=kv_mode, model=model)
                        extra_gen["cache_implementation"] = None
                    generated = (
                        model.generate(**inputs, generation_config=config, **extra_gen)[
                            :, width:
                        ].tolist()
                        if room > 0
                        else [[]]
                    )
                    c_texts, c_eos = _decode_generated(generated)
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
                    groups = partition_equal_length_groups(prompts, by_identity=False)
                    batch_texts: list[str] = [""] * len(prompts)
                    batch_eos: list[bool] = [False] * len(prompts)
                    for idxs in groups:
                        width = len(prompts[idxs[0]])
                        room = (
                            int(min(max_new_tokens, context - width))
                            if context != float("inf")
                            else max_new_tokens
                        )
                        if room <= 0:
                            continue
                        config.max_new_tokens = room
                        group_ids = torch.tensor(
                            [prompts[i] for i in idxs], dtype=torch.long, device=device
                        )
                        group_mask = torch.ones_like(group_ids)
                        kv_obj = CompressedKVCache(mode=kv_mode, model=model)
                        generated = model.generate(
                            input_ids=group_ids,
                            attention_mask=group_mask,
                            generation_config=config,
                            cache_implementation=None,
                            **{cache_kw: kv_obj},
                        )[:, width:].tolist()
                        g_texts, g_eos = _decode_generated(generated)
                        for local_i, orig_i in enumerate(idxs):
                            batch_texts[orig_i] = g_texts[local_i]
                            batch_eos[orig_i] = g_eos[local_i]
                    texts.extend(batch_texts)
                    eos_stopped.extend(batch_eos)
                    continue

                width = max(len(ids) for ids in prompts)
                input_ids = torch.full((len(prompts), width), pad, dtype=torch.long)
                attention = torch.zeros((len(prompts), width), dtype=torch.long)
                for i, ids in enumerate(prompts):
                    input_ids[i, width - len(ids) :] = torch.tensor(ids)
                    attention[i, width - len(ids) :] = 1
                inputs = {"input_ids": input_ids.to(device), "attention_mask": attention.to(device)}
                room = (
                    int(min(max_new_tokens, context - width))
                    if context != float("inf")
                    else max_new_tokens
                )
                if room < max_new_tokens and len(inputs["input_ids"]) > 1:  # each by its own prompt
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
                config.max_new_tokens = room
                generated = (
                    model.generate(**inputs, generation_config=config)[:, width:].tolist()
                    if room > 0
                    else [[]]  # the prompt fills the context: an empty answer
                )
                c_texts, c_eos = _decode_generated(generated)
                texts.extend(c_texts)
                eos_stopped.extend(c_eos)
    finally:
        if attn_swapped:
            restore_attn_implementation(model, prev_attn)
    return texts, eos_stopped, settings


# ---------------------------------------------------------------------------
# Fast in-process evaluation (default --eval fast path)
# ---------------------------------------------------------------------------


def _model_device(model: Any) -> str:
    """Resolve the active execution input device for an already-loaded model.

    Handles streamed/offloaded models whose embeddings or early layers live on CPU/disk by
    checking ``_actuator_execution_device`` first and preferring any active CUDA parameter
    device over CPU-offloaded tensors.
    """
    candidates = [model]
    if hasattr(model, "get_base_model"):
        try:
            base = model.get_base_model()
            if base is not None and base is not model:
                candidates.append(base)
        except Exception:  # noqa: BLE001
            pass
    for obj in candidates:
        exec_dev = getattr(obj, "_actuator_execution_device", None)
        if exec_dev is not None and str(exec_dev) != "meta":
            return str(exec_dev)
    first_non_meta: str | None = None
    if hasattr(model, "parameters"):
        for param in model.parameters():
            if param.device.type == "cuda":
                return str(param.device)
            if first_non_meta is None and param.device.type != "meta":
                first_non_meta = str(param.device)
    dev = getattr(model, "device", None)
    if dev is not None and str(dev) != "meta":
        return str(dev)
    if first_non_meta is not None:
        return first_non_meta
    return "cpu"


@contextlib.contextmanager
def _eval_context(model: Any, *, use_adapter: bool) -> Iterator[None]:
    """Evaluate ``model`` under ``torch.no_grad()`` + ``eval()``, toggling PEFT adapters cleanly.

    Supports both real ``peft.PeftModel`` (where ``model.disable_adapter()`` is
    a context manager) and custom/mock wrappers exposing imperative
    ``disable_adapter()`` / ``enable_adapter()`` or ``*_adapter_layers()``
    methods. Always restores ``model.training`` and ``config.use_cache`` on exit.
    """
    import torch

    was_training = bool(getattr(model, "training", False))
    cfg = getattr(model, "config", None)
    text_cfg = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else None
    old_use_cache = getattr(cfg, "use_cache", None) if cfg is not None else None
    old_text_use_cache = getattr(text_cfg, "use_cache", None) if text_cfg is not None else None

    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        if hasattr(model, "eval") and callable(model.eval):
            model.eval()
        if cfg is not None and hasattr(cfg, "use_cache"):
            try:
                cfg.use_cache = True
            except Exception:
                pass
        if text_cfg is not None and text_cfg is not cfg and hasattr(text_cfg, "use_cache"):
            try:
                text_cfg.use_cache = True
            except Exception:
                pass

        if not use_adapter:
            from actuator.adapters.trl.graft import graft_mode, has_graft_branches

            if has_graft_branches(model):
                stack.enter_context(graft_mode(model, "base_only"))
            else:
                disable = getattr(model, "disable_adapter", None)
                if callable(disable):
                    maybe_cm = disable()
                    if hasattr(maybe_cm, "__enter__") and hasattr(maybe_cm, "__exit__"):
                        stack.enter_context(maybe_cm)
                    else:
                        enable = getattr(model, "enable_adapter", None)
                        if callable(enable):
                            stack.callback(enable)
                        elif callable(getattr(model, "enable_adapter_layers", None)):
                            stack.callback(model.enable_adapter_layers)
                elif callable(getattr(model, "disable_adapter_layers", None)):
                    model.disable_adapter_layers()
                    if callable(getattr(model, "enable_adapter_layers", None)):
                        stack.callback(model.enable_adapter_layers)
        else:
            from actuator.adapters.trl.graft import graft_mode, has_graft_branches

            if has_graft_branches(model):
                # GRAFT evaluation contract: retain-only (forget branch disabled).
                stack.enter_context(graft_mode(model, "retain_only"))
            else:
                enable = getattr(model, "enable_adapter", None)
                if callable(enable):
                    enable()
                elif getattr(model, "_adapters_disabled", False):
                    base = getattr(model, "base_model", None)
                    if callable(getattr(base, "enable_adapter_layers", None)):
                        base.enable_adapter_layers()
                        model._adapters_disabled = False
                elif callable(getattr(model, "enable_adapter_layers", None)):
                    model.enable_adapter_layers()

        try:
            yield
        finally:
            if cfg is not None and old_use_cache is not None:
                try:
                    cfg.use_cache = old_use_cache
                except Exception:
                    pass
            if text_cfg is not None and text_cfg is not cfg and old_text_use_cache is not None:
                try:
                    text_cfg.use_cache = old_text_use_cache
                except Exception:
                    pass
            if hasattr(model, "train") and callable(model.train):
                model.train(was_training)
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()


def _infer_shape(rows: Sequence[Mapping[str, Any]]) -> str:
    """Infer row shape from held-out rows when caller did not supply ``shape``."""
    first = rows[0]
    if "chosen" in first and "rejected" in first:
        return "preference"
    if "completion" in first and "label" in first:
        return "unpaired-preference"
    if "messages" in first:
        return "messages"
    if "prompt" in first and "completion" in first:
        return "prompt-completion"
    if "prompt" in first:
        return "prompt-only"
    return "text"


def generate_in_process(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int = 1024,
    batch_size: int = 4,
    use_adapter: bool = True,
    sampled: bool = False,
    processor: Any = None,
    device: str | None = None,
    kv_cache: str | None = None,
) -> tuple[list[str], list[bool]]:
    """Run greedy (or sampled) generation on an already-loaded model in-process.

    Returns ``(completions, eos_stopped)`` with zero subprocess spawn and zero
    extra model load, restoring training mode and adapter state on exit.
    """
    if not rows:
        return [], []
    from actuator.adapters.loading import bind_hybrid_kernels

    bind_hybrid_kernels(model)
    target_device = device or _model_device(model)
    with _eval_context(model, use_adapter=use_adapter):
        texts, eos_stopped, _settings = _greedy_detailed(
            model,
            tokenizer,
            rows,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=target_device,
            sampled=sampled,
            processor=processor,
            kv_cache=kv_cache,
        )
    return texts, eos_stopped


def score_in_process(
    model: Any,
    tokenizer: Any,
    heldout_rows: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    shape: str | None = None,
    metric: str | None = None,
    batch_size: int = 4,
    max_length: int = 1024,
    max_new_tokens: int | None = None,
    examples: int = 5,
    use_adapter: bool = True,
    reward: str | Any | None = None,
    samples: int = 1,
    processor: Any = None,
    device: str | None = None,
    seed: int | None = None,
) -> Any:
    """Evaluate an already-loaded model in-process and return :class:`HeldoutScore`.

    Zero subprocess spawn, zero second model load, zero 16-bit VRAM spike, and
    zero disk write. Works in the model's loaded precision (4-bit QLoRA, bf16
    LoRA, or full weights).

    - Set ``use_adapter=False`` before training (or call :func:`baseline_in_process`)
      to score the untouched base weights via ``model.disable_adapter()``.
    - Set ``use_adapter=True`` after training (or call :func:`trained_in_process`)
      to score with adapters active.
    - Scores held-out NLL / preference margins / pairwise accuracy / rewards AND
      generates ``examples`` greedy side-by-side completions with exact EOS
      termination flags (``answers_eos``) for the generation sanity gate.
    """
    from actuator.adapters.loading import bind_hybrid_kernels
    from actuator.eval.heldout import METRICS, PAIRWISE, HeldoutScore, pass_at_k

    bind_hybrid_kernels(model)

    if isinstance(heldout_rows, Mapping):
        plan = dict(heldout_rows)
        rows = list(plan.get("rows") or ())
        resolved_metric = metric or plan.get("metric") or "nll"
        resolved_shape = shape or plan.get("shape") or (_infer_shape(rows) if rows else "text")
        plan_max_length = int(plan.get("max_length") or max_length)
        plan_max_new = (
            int(plan["max_new_tokens"])
            if plan.get("max_new_tokens") is not None
            else max_new_tokens
        )
        plan_examples = (
            int(plan["examples"])
            if plan.get("examples") is not None
            else (0 if resolved_shape == "text" or resolved_metric == PAIRWISE else examples)
        )
        plan_samples = int(plan.get("samples") or samples)
    else:
        rows = list(heldout_rows)
        if not rows:
            return HeldoutScore(
                metric=metric or "nll",
                values=(),
                answers=(),
                passes={},
                answers_eos=(),
            )
        resolved_shape = shape or _infer_shape(rows)
        resolved_metric = metric or METRICS[resolved_shape]
        plan_max_length = max_length
        plan_max_new = max_new_tokens
        plan_examples = 0 if resolved_shape == "text" or resolved_metric == PAIRWISE else examples
        plan_samples = samples

    if not rows:
        return HeldoutScore(
            metric=resolved_metric,
            values=(),
            answers=(),
            passes={},
            answers_eos=(),
        )

    base_plan = dict(heldout_rows) if isinstance(heldout_rows, Mapping) else {}
    plan = {
        **base_plan,
        "metric": resolved_metric,
        "shape": resolved_shape,
        "rows": rows,
        "max_length": plan_max_length,
        "max_new_tokens": plan_max_new,
        "examples": min(plan_examples, len(rows)),
        **({"samples": plan_samples} if resolved_metric == "reward" else {}),
    }

    if seed is not None:
        from transformers import set_seed

        set_seed(seed)

    target_device = device or _model_device(model)
    with _eval_context(model, use_adapter=use_adapter):
        raw = _heldout(
            model,
            tokenizer,
            plan,
            batch=batch_size,
            device=target_device,
            processor=processor,
        )

    answers = tuple(raw.get("answers") or ())
    answers_eos = tuple(bool(x) for x in (raw.get("answers_eos") or ()))
    passes: dict[str, float] = {}

    if resolved_metric == "reward":
        completions = list(raw.get("completions") or ())
        if reward is None:
            values: tuple[float | None, ...] = tuple(None for _ in rows)
        elif callable(reward):
            graded = [float(r) if r is not None else None for r in reward(rows, completions)]
            if plan_samples > 1:
                groups = [
                    [v for v in graded[i : i + plan_samples] if v is not None]
                    for i in range(0, len(graded), plan_samples)
                ]
                values = tuple(sum(g) / len(g) if g else None for g in groups)
                if all(len(g) == plan_samples for g in groups):
                    passes = pass_at_k(groups)
            else:
                values = tuple(graded)
        else:
            expanded_plan = (
                {**plan, "rows": [row for row in rows for _ in range(plan_samples)]}
                if plan_samples > 1
                else plan
            )
            graded_floats = grade(str(reward), expanded_plan, raw)
            if plan_samples > 1:
                groups_f = [
                    graded_floats[i : i + plan_samples]
                    for i in range(0, len(graded_floats), plan_samples)
                ]
                values = tuple(sum(g) / len(g) for g in groups_f)
                passes = pass_at_k(groups_f)
            else:
                values = tuple(graded_floats)
        rl_integrity = (
            grade_rl_integrity(str(reward), plan, raw)
            if isinstance(reward, str) and reward.strip()
            else None
        )
        return HeldoutScore(
            metric="reward",
            values=values,
            answers=answers,
            passes=passes,
            answers_eos=answers_eos,
            rl_integrity=rl_integrity,
            completions=tuple(completions),
        )

    return HeldoutScore(
        metric=resolved_metric,
        values=tuple(raw.get("values") or ()),
        answers=answers,
        passes={},
        answers_eos=answers_eos,
        answer_tokens=tuple(raw.get("tokens") or ()),
        answer_bytes=tuple(raw.get("bytes") or ()),
        raw_answer_utf8_bytes=tuple(raw.get("raw_answer_utf8_bytes") or ()),
        total_nll_nats=tuple(raw.get("total_nll_nats") or ()),
        was_truncated=tuple(bool(x) for x in (raw.get("was_truncated") or ())),
        row_bpb=tuple(raw.get("row_bpb") or ()),
        tokenizer_fingerprint=raw.get("tokenizer_fingerprint"),
    )


def baseline_in_process(
    model: Any,
    tokenizer: Any,
    heldout_rows: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    **kwargs: Any,
) -> Any:
    """In-process baseline evaluation before training (adapters disabled via ``disable_adapter()``)."""
    kwargs["use_adapter"] = False
    return score_in_process(model, tokenizer, heldout_rows, **kwargs)


def trained_in_process(
    model: Any,
    tokenizer: Any,
    heldout_rows: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    **kwargs: Any,
) -> Any:
    """In-process post-training evaluation (adapters active)."""
    kwargs["use_adapter"] = True
    return score_in_process(model, tokenizer, heldout_rows, **kwargs)


def _asked(processor: Any, row: Mapping[str, Any]) -> Any:
    """A row's ``prompt`` with its ``images``, encoded by the processor, for generation and for
    the prompt :func:`_encode_images` measures: chat turns with the images put in as TRL's vision
    path puts them (``prepare_multimodal_messages``) and the generation prompt, through the
    processor's chat template with the row's ``tools`` and ``chat_template_kwargs``; text with
    the images where TRL puts them in text, with the prompt, and none with the empty prompt of a
    text row, whose images go with its whole text (``sft_trainer.py:670-678``, ``:718-724``)."""
    images, prompt = list(row.get("images") or []), row["prompt"]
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


if __name__ == "__main__":
    raise SystemExit(main())

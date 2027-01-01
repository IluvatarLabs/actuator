"""Loading the run's model and tokenizer: Hub weights, packed GGUF, one copy shared with vLLM."""

from __future__ import annotations

import contextlib
import copy
import functools
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.adapters.loading import (
    LoadSpec,
    dequantized,
    experts_held,
    load,
    loaders,
    nf4_config,
    packed_mxfp4,
    packs_on_card,
    stored_in_4bit,
    unquantized,
)
from actuator.adapters.trl._appliance_data import _classes, synced_to_vllm, template_source
from actuator.adapters.trl._appliance_runtime import (
    PADDING_FREE_ATTENTION,
    _fp8_training_prepare,
    _qat_prepare,
    _set_expandable_segments,
    appliance_device,
    appliance_dtype,
    default_cuda_dtype_name,
    launched_processes,
    resolve_vllm_weight_sharing,
)
from actuator.adapters.trl.fastpath._patch import base_of
from actuator.adapters.trl.vllm_placement import is_sequential_vllm
from actuator.data.rows import iter_rows
from actuator.data.rows.types import SUFFIXES
from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import discover_decoder_layers
from actuator.recipes import hardware, memory
from actuator.recipes.optimizers import get_custom_optimizer, resolve_effective_shared_lora_config
from actuator.recipes.pipeline import FlowError
from actuator.recipes.schema import (
    ApplianceRecipe,
    hub_source,
    is_gguf_source,
    offload_layers_active,
)

logger = logging.getLogger(__name__)
CHECKPOINTS_DIR = "checkpoints"
_MIB = 1024**2


# --- Where the weights are ---


def _is_packed_gguf_recipe(recipe: ApplianceRecipe) -> bool:
    packed = recipe.trainer_settings.gguf_packed is not False
    return packed and is_gguf_source(recipe.model, recipe.gguf_file)


def _is_remote_gguf(recipe: ApplianceRecipe) -> bool:
    here = Path(hub_source(recipe.model)[0]).expanduser().exists()
    return _is_packed_gguf_recipe(recipe) and bool(recipe.gguf_file) and not here


def _is_streamed_gguf_grpo(recipe: ApplianceRecipe) -> bool:
    s = recipe.trainer_settings
    streams = offload_layers_active(s.offload_layers) and not s.use_vllm
    return recipe.transform.kind == "grpo" and streams and _is_packed_gguf_recipe(recipe)


def _gguf_source(
    recipe: ApplianceRecipe, *, read_hub: bool = True, download: bool = False
) -> tuple[str, str | None]:
    """``(folder or Hub id, Hub id)`` of a packed GGUF model, fetching the file when asked."""
    source = hub_source(recipe.model)[0]
    if Path(source).expanduser().exists():
        return str(Path(source).expanduser()), None
    if recipe.gguf_file and download and read_hub:
        from actuator.adapters.trl.methods import pinned_snapshot

        return str(pinned_snapshot(recipe.model, (), gguf_file=recipe.gguf_file)), source
    return recipe.model, source


def trust(recipe: ApplianceRecipe) -> dict[str, Any]:
    """The recipe's ``trust_remote_code``, for a loader that reads only code and config."""
    return {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}


def load_args(recipe: ApplianceRecipe) -> dict[str, Any]:
    """The recipe's options for a model's loader; the Hub's kernels only where it asks for them."""
    return {"use_kernels": "kernel_config" in recipe.model_args, **recipe.model_args}


@functools.lru_cache(maxsize=8)
def read_config(model: str, *, read_hub: bool = True, trust_remote_code: bool = False) -> Any:
    """A model's Hugging Face config, read once for each source."""
    from transformers import AutoConfig

    from actuator.adapters.trl.models.deepseek_v41 import register_deepseek_v41

    register_deepseek_v41()
    source, revision = hub_source(model)
    return AutoConfig.from_pretrained(
        source,
        revision=revision,
        trust_remote_code=trust_remote_code,
        local_files_only=not read_hub,
    )


def hub_config(recipe: ApplianceRecipe, *, read_hub: bool = True) -> Any:
    """The config of the run's model as published."""
    return read_config(recipe.model, read_hub=read_hub, **trust(recipe))


def model_config(recipe: ApplianceRecipe, *, read_hub: bool = True) -> Any:
    """The config the run's model loads with, from the GGUF header for packed weights."""
    if not _is_packed_gguf_recipe(recipe):
        return hub_config(recipe, read_hub=read_hub)
    from actuator.adapters.trl.fastpath.gguf_packed import load_gguf_model_config

    return load_gguf_model_config(
        _gguf_source(recipe, read_hub=read_hub)[0],
        gguf_file=recipe.gguf_file,
        tokenizer=recipe.tokenizer,
        trust_remote_code=bool(recipe.model_args.get("trust_remote_code")),
        local_files_only=True,
    )


def _stored_4bit(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    try:
        return not _is_packed_gguf_recipe(recipe) and stored_in_4bit(
            hub_config(recipe, read_hub=read_hub)
        )
    except (OSError, ValueError):
        return False


# --- Precision and attention ---


def _model_options(recipe: ApplianceRecipe) -> dict[str, Any]:
    """``from_pretrained`` options: the recipe's own, and the precision this run trains in."""
    import torch

    named = appliance_dtype(recipe)
    optimizer = get_custom_optimizer(recipe.trainer_settings.optim)
    if named is None and optimizer is not None and optimizer.requires_bf16_weights:
        named = "bfloat16"
    elif named is None and recipe.lora is None and recipe.trainer_settings.route_flagged is None:
        named = "float32"
    return {**load_args(recipe), **({"dtype": getattr(torch, named)} if named else {})}


def as_stored(model: Any, recipe: ApplianceRecipe) -> Any:
    """``model`` in its checkpoint's own precision, if the run held it in another one unasked."""
    import torch

    if recipe.trainer_settings.dtype is not None or "dtype" not in _model_options(recipe):
        return model
    try:
        stored = getattr(hub_config(recipe), "dtype", None)
    except (OSError, ValueError):
        return model
    stored = getattr(torch, stored, None) if isinstance(stored, str) else stored
    return model.to(stored) if isinstance(stored, torch.dtype) else model


def _attention(recipe: ApplianceRecipe) -> dict[str, Any]:
    """The attention this engine trains with, when it is not transformers' own choice."""
    s = recipe.trainer_settings
    chosen = PADDING_FREE_ATTENTION if s.padding_free else None
    if s.engine == "actuator":
        from actuator.adapters.trl.fastpath import attention_implementation

        chosen = attention_implementation(recipe)
    return {"attn_implementation": chosen} if chosen else {}


# --- Layers streamed from the computer's memory ---


def _install_device_move_guard() -> None:
    """Keep ``Trainer`` from moving a model whose layers live elsewhere on purpose."""
    from transformers import Trainer

    move = Trainer._move_model_to_device
    if getattr(move, "_actuator_guard", False):
        return

    @functools.wraps(move)
    def guarded(self: Any, model: Any, device: Any) -> Any:
        held = getattr(base_of(model), "_actuator_prevent_device_move", False)
        return model if held else move(self, model, device)

    guarded._actuator_guard = True
    Trainer._move_model_to_device = guarded


def _mark_streamed(model: Any, card: str, limit: int | None) -> None:
    model._actuator_execution_device = card
    model._actuator_vram_limit_bytes = limit
    model._actuator_prevent_device_move = True


# --- The three loads ---


def _install_frozen_tables(
    model: Any, mode: str, card: str, limit: int | None, tiers: Any = None
) -> None:
    from actuator.adapters.trl.fastpath.frozen_tables import install_frozen_tables

    install_frozen_tables(model, mode=mode, device=card, tier_specs=tiers, vram_limit_bytes=limit)


def _load_packed_gguf_model(recipe: ApplianceRecipe, limit: int | None) -> Any:
    import torch

    from actuator.adapters.trl.fastpath.gguf_packed import (
        install_packed_gguf_experts,
        load_packed_gguf_model,
    )

    s = recipe.trainer_settings
    source, repo_id = _gguf_source(recipe, download=True)
    cuda = torch.cuda.is_available()
    card = f"cuda:{torch.cuda.current_device()}" if cuda else "cpu"
    named = default_cuda_dtype_name(s.dtype) if cuda else s.dtype or "float16"
    attention = _attention(recipe) if s.engine == "actuator" else {}
    model, manifest, tiers = load_packed_gguf_model(
        source,
        gguf_file=recipe.gguf_file,
        device=card,
        compute_dtype=getattr(torch, named),
        offload_layers=s.offload_layers or "none",
        engram_offload=s.engram_offload or "auto",
        vram_limit_bytes=limit,
        trust_remote_code=bool(recipe.model_args.get("trust_remote_code")),
        repo_id=repo_id,
        attn_implementation=attention.get("attn_implementation"),
    )
    install_packed_gguf_experts(model)
    _mark_streamed(model, card, limit)
    model._actuator_gguf_manifest = manifest
    model._actuator_tier_specs = tiers
    _install_frozen_tables(model, s.engram_offload or "auto", card, limit, tiers=tiers)
    return model


def _prompt_char_length(prompt: Any) -> int:
    if isinstance(prompt, str):
        return len(prompt)
    if isinstance(prompt, (list, tuple)):
        return sum(
            len(str(turn.get("content") or "")) if isinstance(turn, Mapping) else len(str(turn))
            for turn in prompt
        )
    return 0


def _longest_prompt_tokens(
    rows: Any, tokenizer: Any, *, thinking: bool | None = None
) -> int | None:
    """Token length of the longest prompt in ``rows``, or ``None`` if unavailable."""
    if rows is None or tokenizer is None:
        return None
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    if hasattr(rows, "column_names"):
        col = (
            "prompt"
            if "prompt" in rows.column_names
            else "messages"
            if "messages" in rows.column_names
            else None
        )
        if col is None or not len(rows):
            return None
        prompts = rows[col]
    else:
        prompts = [
            r["prompt"] if r.get("prompt") is not None else r.get("messages")
            for r in rows
            if isinstance(r, Mapping)
            and (r.get("prompt") is not None or r.get("messages") is not None)
        ]
        if not prompts:
            return None
    if len(prompts) > 64:
        import heapq

        prompts = heapq.nlargest(64, prompts, key=_prompt_char_length)
    from actuator.modeling.probes import render_chat

    longest = 0
    for prompt in prompts:
        if prompt is None:
            continue
        if isinstance(prompt, str):
            ids = text_tok.encode(prompt, add_special_tokens=True)
        else:
            ids = render_chat(text_tok, prompt, tokenize=True, thinking=thinking)
        if len(ids) > longest:
            longest = len(ids)
    return longest or None


def bounded_vllm_length(
    recipe: ApplianceRecipe,
    config: Any = None,
    *,
    default: int | None = None,
    rows: Any = None,
    tokenizer: Any = None,
) -> int | None:
    """Bounded ``max_model_len`` for colocated/shared vLLM from recipe length and model context."""
    told = recipe.trainer_args
    answer = told.get("max_completion_length") or recipe.trainer_settings.max_length
    explicit = told.get("vllm_max_model_length")
    if explicit is not None:
        length: int | None = int(explicit)
    elif answer is not None:
        prompt_limit = told.get("max_prompt_length")
        if prompt_limit is not None:
            prompt_budget = int(prompt_limit)
        else:
            measured = _longest_prompt_tokens(
                rows, tokenizer, thinking=recipe.trainer_settings.enable_thinking
            )
            prompt_budget = max(512, measured + 64) if measured is not None else 512
        length = int(answer) + prompt_budget
    else:
        length = default
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    reads = getattr(text, "max_position_embeddings", None)
    if length is not None and isinstance(reads, int) and reads > 0:
        return min(int(length), reads)
    return length


def _load_shared_vllm_model(
    recipe: ApplianceRecipe, limit: int | None, *, tokenizer: Any = None, rows: Any = None
) -> Any:
    import torch
    from transformers import AutoConfig

    from actuator.adapters.trl.methods import HF_WEIGHTS, name_as_recipe, pinned_snapshot
    from actuator.adapters.trl.vllm_shared import (
        compute_shared_vllm_return_sampling_mask,
        load_shared_vllm_policy,
    )

    s = recipe.trainer_settings
    tf = recipe.transform
    told = recipe.trainer_args
    folder = pinned_snapshot(recipe.model, HF_WEIGHTS)
    config = AutoConfig.from_pretrained(str(folder), **trust(recipe))
    dtype = _model_options(recipe).get("dtype") or getattr(config, "dtype", None)
    dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    if dtype is None or (dtype == torch.float32 and recipe.lora is not None):
        dtype = getattr(torch, default_cuda_dtype_name())
    lora, _ = resolve_effective_shared_lora_config(
        recipe.lora,
        lora_args=recipe.lora_args,
        lora_merge_aware=s.lora_merge_aware,
        init_adapter_path=tf.init_adapter_path,
        uni_mopd_adapters=tf.uni_mopd_init_adapters or (),
        uni_mopd_merge_method=tf.uni_mopd_merge_method,
        uni_mopd_target_rank=tf.uni_mopd_target_rank,
    )
    options = {"trust_remote_code": bool(recipe.model_args.get("trust_remote_code"))}
    attention = recipe.model_args.get("attn_implementation") or _attention(recipe).get(
        "attn_implementation"
    )
    if attention:
        options["attn_implementation"] = attention
    batch = int(told.get("per_device_train_batch_size") or s.per_device_train_batch_size or 1)
    if told.get("generation_batch_size") is not None:
        many = int(told["generation_batch_size"])
    elif told.get("steps_per_generation") is not None:
        many = batch * int(told["steps_per_generation"])
    else:
        steps = told.get("gradient_accumulation_steps") or s.gradient_accumulation_steps or 1
        many = max(int(told.get("num_generations") or 8), batch * int(steps))
    served = {
        "max_model_len": bounded_vllm_length(
            recipe, config, default=4096, rows=rows, tokenizer=tokenizer
        ),
        "max_num_seqs": max(8, many),
        "seed": recipe.run.seed,
        "return_sampling_mask": compute_shared_vllm_return_sampling_mask(tf.kind, told),
    }
    reserve = 0
    try:
        needs = memory.estimate(memory.load(recipe, device="cuda", read_hub=False))
        reserve = max(0, int(needs.optimizer) + int(needs.gradients))
    except (ActuatorRefusal, OSError, TypeError, ValueError) as exc:
        logger.warning("vLLM leaves no room for the optimizer: its size is unknown (%s)", exc)
    policy = load_shared_vllm_policy(
        folder,
        config,
        dtype,
        lora,
        limit=limit,
        reserve=reserve,
        share=float(told.get("vllm_gpu_memory_utilization", 0.85)),
        model_options=options,
        engine_options=served,
    )
    name_as_recipe(recipe, policy)
    return policy


def _load_hub_model(
    recipe: ApplianceRecipe, tokenizer: Any, limit: int | None, *, images: bool, local: bool
) -> Any:
    """Load Hub weights where and how the recipe holds them; ``local`` is one CUDA process."""
    import torch
    from transformers.integrations import is_fsdp_enabled

    s = recipe.trainer_settings
    cuda = torch.cuda.is_available()
    index = torch.cuda.current_device() if cuda else 0
    card = torch.device("cuda", index)
    config = hub_config(recipe)
    stored = stored_in_4bit(config)
    unpack = dequantized(config)
    nf4 = recipe.quantization is not None and not stored
    asked = s.experts_in_4bit
    experts = (nf4 if asked is None else asked) and not stored and not is_fsdp_enabled()
    streamed = local and offload_layers_active(s.offload_layers)
    options = {**_model_options(recipe), **unpack}
    if s.ple_cpu_offload and local:
        from actuator.adapters.trl.fastpath.moe import build_ple_cpu_load_kwargs, ensure_ple_on_cpu

        trusts = bool(recipe.model_args.get("trust_remote_code"))
        options.update(
            build_ple_cpu_load_kwargs(config, target_device=card, trust_remote_code=trusts)
        )
    from_memory = streamed and "device_map" not in options
    if from_memory:
        options["device_map"] = {"": "cpu"}
    elif experts and cuda:
        options.setdefault("device_map", {"": index})
    if nf4:
        compute = getattr(torch, s.dtype or "bfloat16")
        stored_as = compute if is_fsdp_enabled() else None
        options.setdefault("quantization_config", nf4_config(compute, storage=stored_as))
    options.update(_attention(recipe))

    packing: Any = contextlib.nullcontext()
    if experts or (nf4 and streamed):
        packing = packs_on_card(experts=experts)
        if unpack and s.engine == "actuator" and recipe.lora is not None:
            from actuator.adapters.trl.fastpath import packs_experts

            packing = (packed_mxfp4() if packs_experts(recipe) else None) or packing
    source, revision = hub_source(recipe.model)
    asks = LoadSpec(
        source,
        revision=revision,
        kind=None if images else recipe.transform.kind,
        images=images,
        declared=synced_to_vllm(recipe),
        options=options,
    )
    with packing:
        model = load(asks, tokenizer=tokenizer).model
    if from_memory:
        in_layers = {
            id(m) for _, _, layer in discover_decoder_layers(model) for m in layer.modules()
        }
        for module in model.modules():
            if id(module) not in in_layers:
                for value in (*module.parameters(recurse=False), *module.buffers(recurse=False)):
                    value.data = value.data.to(card)
    if s.ple_cpu_offload and local:
        ensure_ple_on_cpu(model, execution_device=card)
    model = unquantized(model) if unpack else model
    if asked is not False and (recipe.quantization is not None or stored or asked):
        held, total = experts_held(model)
        if held < total:
            loose = total - held
            logger.warning(
                "%d of %d expert parameters of %s stay in 16 bits.", loose, total, recipe.model
            )
    if streamed:
        vars(model).pop("hf_device_map", None)  # Trainer refuses a model that is partly elsewhere
        _mark_streamed(model, f"cuda:{index}", limit)
    elif s.device and not (recipe.quantization or stored or experts or "device_map" in options):
        if not is_fsdp_enabled():
            model.to(s.device)
            if getattr(model, "use_kernels", False):
                model.set_use_kernels(True)
    if local and s.engram_offload not in (None, "none"):
        _install_frozen_tables(model, s.engram_offload, f"cuda:{index}", limit)
    return model


def _load_model(recipe: ApplianceRecipe, tokenizer: Any, *, images: bool, rows: Any = None) -> Any:
    """Load the run's base model, ready for its adapter."""
    import torch
    from transformers.integrations import is_fsdp_enabled

    s = recipe.trainer_settings
    sharing = resolve_vllm_weight_sharing(recipe)
    if sharing == "sleep":
        _set_expandable_segments(False)
    cuda = torch.cuda.is_available() and appliance_device(recipe) == "cuda"
    limit = None
    cap = hardware.vram_limit_gib(s.vram_limit_gb)
    if cap is not None and cuda:
        from actuator.adapters.trl.fastpath.layer_stream import apply_vram_limit

        limit = apply_vram_limit(cap, device=torch.cuda.current_device())
    if _is_packed_gguf_recipe(recipe):
        return _load_packed_gguf_model(recipe, limit)
    local = cuda and not is_fsdp_enabled()
    if sharing == "shared" and local:
        return _load_shared_vllm_model(recipe, limit, tokenizer=tokenizer, rows=rows)
    model = _load_hub_model(recipe, tokenizer, limit, images=images, local=local)
    template = template_source(recipe)
    if template is not None:
        from trl import clone_chat_template

        from actuator.adapters.trl._methods_lora import refuse_new_tokens

        refuse_new_tokens(recipe, model)
        model = clone_chat_template(model, tokenizer, template)[0]
    if s.qat_scheme is not None and not s.qat_warmup_steps:
        _qat_prepare(model, s.qat_scheme)
    if s.fp8_training is not None:
        _fp8_training_prepare(model, s.fp8_training)
    return model


# --- Tokenizer, output folder, added words ---


class NoTokenizer(ActuatorRefusal, ValueError):
    """The folder or repository a recipe names holds no tokenizer that can be read."""


def _tokenizer(
    recipe: ApplianceRecipe,
    *,
    images: bool,
    read_hub: bool = True,
    allow_gguf_download: bool = False,
) -> Any:
    if _is_packed_gguf_recipe(recipe):
        from actuator.adapters.trl.fastpath.gguf_packed import load_gguf_tokenizer

        source, _ = _gguf_source(recipe, read_hub=read_hub, download=allow_gguf_download)
        fetches = read_hub and bool(allow_gguf_download or recipe.tokenizer)
        tok = load_gguf_tokenizer(
            source,
            gguf_file=recipe.gguf_file,
            tokenizer=recipe.tokenizer,
            trust_remote_code=bool(recipe.model_args.get("trust_remote_code")),
            local_files_only=not fetches,
        )
    else:
        source, revision = hub_source(recipe.tokenizer or recipe.model)
        reader = _classes(recipe, images=images, read_hub=read_hub)[1]
        try:
            tok = reader.from_pretrained(
                source, revision=revision, local_files_only=not read_hub, **trust(recipe)
            )
        except ValueError as exc:
            raise NoTokenizer(
                f"No tokenizer can be read from {source} ({str(exc).splitlines()[0]}). Name a "
                "model that has one with tokenizer:."
            ) from exc
    text = getattr(tok, "tokenizer", tok) if images else tok
    if len(text) <= len(text.all_special_tokens):  # so transformers says that its files are missing
        lacks = f"No tokenizer can be read from {source}."
        if not read_hub:
            raise OSError(lacks)
        raise NoTokenizer(f"{lacks} Name a model that has one with tokenizer:.")
    if text.pad_token is None:
        text.pad_token = text.eos_token
    template = template_source(recipe, read_hub=read_hub)
    if template is not None:
        other = loaders(None, None)[1].from_pretrained(template, local_files_only=not read_hub)
        if other.chat_template is None:
            named = recipe.trainer_settings.chat_template
            raise FlowError(f"training.chat_template: {named} has no chat template.")
        tok.chat_template = other.chat_template
    return tok


def _output_dir(recipe: ApplianceRecipe, run_dir: Path | None, scratch: str) -> str:
    """Where the trainer writes: the run's checkpoint folder when it saves, else scratch."""
    s = recipe.trainer_settings
    swaps = is_sequential_vllm(s.vllm_mode, use_vllm=s.use_vllm) or _is_streamed_gguf_grpo(recipe)
    saves = swaps if s.save_steps is None else s.save_steps > 0
    if s.stop_after_round is None and not saves:
        return scratch
    folder = None if run_dir is None else str(Path(run_dir) / CHECKPOINTS_DIR)
    if launched_processes(recipe)[0] > 1:
        from accelerate.utils import broadcast_object_list

        folder = broadcast_object_list([folder])[0]
    return folder or scratch


def _row_text(row: Any) -> str:
    """Everything said in one row, for counting its words."""
    if isinstance(row, str):
        return row
    if not isinstance(row, Mapping):
        return ""
    names = ("messages",) if isinstance(row.get("messages"), list) else ()
    said = []
    for name in names or ("prompt", "completion", "chosen", "rejected", "text"):
        value = row.get(name)
        if isinstance(value, list):
            said += [
                str(t["content"]) for t in value if isinstance(t, Mapping) and t.get("content")
            ]
        elif isinstance(value, str):
            said.append(value)
    return "\n".join(filter(None, said))


def _preflight_vocab_adapt_tokenizer(recipe: ApplianceRecipe, tokenizer: Any) -> None:
    from actuator.compress.vocab_adapt import is_bpe_fast_tokenizer

    added = recipe.vocab_adapt.expand_k
    fits, found = is_bpe_fast_tokenizer(tokenizer) if added > 0 else (True, "")
    if not fits:
        raise ActuatorRefusal(
            f"vocab_adapt.expand_k={added} requires a fast BPE tokenizer, got {found!r}.",
            code="vocab_adapt_non_bpe_tokenizer",
            facts={"detected_tokenizer_type": found, "expand_k": added},
        )


def _apply_vocab_adapt(
    recipe: ApplianceRecipe, model: Any, tokenizer: Any, *, dataset: Any = None
) -> tuple[Any, dict[str, Any]]:
    """Add the data's own words to ``model`` and ``tokenizer``; return the tokenizer and record."""
    from actuator.compress.vocab_adapt import adapt_tokenizer, apply_vocab_adapt_to_model

    settings = recipe.vocab_adapt
    texts: list[str] = []
    if settings.expand_k > 0:
        source = settings.expand_from_data
        if source is None or source == "training_data":
            rows = dataset or ()
        else:
            path = Path(source).expanduser()
            if not path.is_file():
                raise ActuatorRefusal(
                    f"vocab_adapt.expand_from_data missing: {source!r}",
                    code="vocab_adapt_data_missing",
                )
            table = path.suffix.lower() in SUFFIXES and path.suffix.lower() not in (".txt", ".md")
            rows = iter_rows(path) if table else path.read_text(encoding="utf-8").splitlines()
        texts = [text for text in map(_row_text, rows) if text.strip()]
    base = getattr(tokenizer, "tokenizer", tokenizer)
    adapted, plan = adapt_tokenizer(base, settings, training_texts=texts)
    receipt = apply_vocab_adapt_to_model(model, base, adapted, plan, settings)
    if base is tokenizer:
        return adapted, receipt
    processor = copy.copy(tokenizer)
    processor.tokenizer = adapted
    return processor, receipt

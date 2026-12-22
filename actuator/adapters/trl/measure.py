"""The gate's measurements in an isolated process: ``python -m actuator.adapters.trl.measure SPEC_FILE``.

Loads the untouched or exported model once in a stock process, runs packs, held-out scoring,
KL divergence, and lm-eval tasks (or a LoRA merge spec), and writes the JSON result or refusal.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.trl._measure_inproc import (
    _answered_turns as _answered_turns,
)
from actuator.adapters.trl._measure_inproc import (
    _ended as _ended,
)
from actuator.adapters.trl._measure_inproc import (
    _eval_context as _eval_context,
)
from actuator.adapters.trl._measure_inproc import (
    _heldout,
    _ScoreInProcessOpts,
    _score_in_process_impl,
    generate_in_process,
    grade,
    grade_rl_integrity,
)
from actuator.adapters.trl._measure_inproc import (
    _model_device as _model_device,
)
from actuator.adapters.trl._measure_nll import (
    _answer_kept as _answer_kept,
)
from actuator.adapters.trl._measure_nll import (
    _common_prefix_length as _common_prefix_length,
)
from actuator.adapters.trl._measure_nll import (
    _context as _context,
)
from actuator.adapters.trl._measure_nll import (
    _eos_token_ids as _eos_token_ids,
)
from actuator.adapters.trl._measure_nll import (
    _no_cache_kwargs as _no_cache_kwargs,
)
from actuator.adapters.trl._measure_nll import (
    _probed as _probed,
)
from actuator.adapters.trl._measure_nll import (
    _rendered as _rendered,
)
from actuator.adapters.trl._measure_nll import (
    _tools as _tools,
)
from actuator.adapters.trl._measure_nll import (
    completion_nll,
    encode,
)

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
    """Process entrypoint: exit 0 measured, 2 refused, 1 unexpected defect (with traceback)."""
    import gc
    import traceback

    from actuator.cli.launch import stops_on_sigterm

    with stops_on_sigterm():
        try:
            status = _measure_to_file(argv)
        except Exception:
            traceback.print_exc()
            status = 1
    gc.collect()
    return status


def _measure_to_file(argv: list[str] | None) -> int:
    """Run the measurement or merge in ``SPEC_FILE`` and write result or refusal to ``out``."""
    from actuator.errors import ActuatorRefusal, refusal_record

    spec = json.loads(Path((sys.argv[1:] if argv is None else argv)[0]).read_text())
    try:
        if spec.get("merge"):
            from actuator.adapters.trl.methods import merged_export

            result = merged_export(spec)
        else:
            result = measure(spec)
    except ActuatorRefusal as exc:
        refused = str(exc)
        failure = exc
    except Exception as exc:
        from actuator.errors import plain_error

        refused = plain_error(exc)
        failure = exc
        if refused is None:
            raise
    else:
        Path(spec["out"]).write_text(json.dumps(result))
        return 0
    Path(spec["out"]).write_text(
        json.dumps({"refused": refused, "refusal": refusal_record(failure)})
    )
    return 2


def measure(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Load the model once and run every measurement requested by ``spec``."""
    from dataclasses import replace

    from transformers import ProcessorMixin, set_seed

    from actuator.adapters.trl.appliance import generate_with, run_profile
    from actuator.adapters.trl.fastpath.layer_stream import is_layer_streamed
    from actuator.eval.heldout import PAIRWISE
    from actuator.eval.runtime import RuntimeProfile
    from actuator.probes import load_pack
    from actuator.recipes.schema import hub_source

    set_seed(spec["seed"])
    device = spec["device"] or _device()
    dtype = spec["dtype"] or ("float32" if device == "mps" else None)
    model_args = dict(spec.get("model_args") or {})
    shared = {k: model_args[k] for k in ("trust_remote_code",) if k in model_args}
    heldout = spec["heldout"]
    classifier = heldout is not None and heldout["metric"] == PAIRWISE
    images = heldout is not None and any(row.get("images") for row in heldout["rows"])
    loader, encoding, unpack = _classes(
        spec["model"], "reward" if classifier else None, shared, images=images
    )
    tokenizer_source, tokenizer_revision = hub_source(spec["tokenizer"] or spec["model"])
    encoder = encoding.from_pretrained(tokenizer_source, revision=tokenizer_revision, **shared)
    if images and not isinstance(encoder, ProcessorMixin):
        from actuator.errors import ActuatorRefusal

        raise ActuatorRefusal(
            f"Your held-out rows carry images, and {tokenizer_source} holds no processor to "
            f"encode them (only a {type(encoder).__name__}), so they cannot be scored. Use a "
            f"model whose folder or repository holds its processor. Nothing was measured."
        )
    tokenizer = encoder.tokenizer if isinstance(encoder, ProcessorMixin) else encoder
    declared = RuntimeProfile(**spec["profile"]) if spec["profile"] else None
    packs = {name: load_pack(name) for name in spec["packs"]}

    kl = spec.get("kl")
    base: dict[str, Any] = {}
    ids: dict[str, list[list[int]]] = {}
    if kl:
        declared_chat = (
            declared is not None and not declared.batch_only and declared.apply_chat_template
        )
        for name in kl["packs"]:
            pack = load_pack(name)
            templated = declared_chat or (pack.chat and tokenizer.chat_template is not None)
            ids[name] = [_prompt_ids(tokenizer, text, templated) for text in pack.harmless]
        against_loader, _, against_unpack = _classes(kl["against"], None, shared)
        against = _load(
            kl["against"],
            device,
            dtype,
            loader=against_loader,
            model_args=model_args,
            unpack=against_unpack,
        )
        base = {name: _first_token_logprobs(against, ids[name], device) for name in ids}
        del against
        _release(device)

    identity = None
    if spec.get("digest"):
        from actuator.actuators.export import inspect_artifact

        identity = inspect_artifact(spec["model"]).digest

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
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec["adapter"]).merge_and_unload().eval()
    if classifier:
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.config.get_text_config().pad_token_id = tokenizer.pad_token_id

    reading = run_profile(model, spec["seed"])
    profile = (
        reading
        if declared is None
        else (replace(reading, batch_size=declared.batch_size) if declared.batch_only else declared)
    )
    batch = spec.get("batch")
    spilled = "cpu" in set(getattr(model, "hf_device_map", {}).values()) or is_layer_streamed(model)
    if batch is None and spilled and (declared is None or declared.batch_size is None):
        batch = 1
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
    if vllm and spec["lm_eval"]:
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
    chat = tokenizer.chat_template is not None
    for task in spec["lm_eval"]:
        result["lm_eval"][task] = _lm_eval(
            task, spec, reading, loaded, batch=profile.batch, chat=chat, vllm=vllm
        )
    return result


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _release(device: str) -> None:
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
    from transformers import AutoConfig

    from actuator.adapters.loading import dequantized, loaders
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(model_id)
    config = AutoConfig.from_pretrained(source, revision=revision, **shared)
    return (*loaders(kind, config, images=images), dequantized(config))


def _cloned(model: Any, encoder: Any, template: str) -> Any:
    """Clone chat template onto ``model`` and ``encoder`` (or its tokenizer if processor)."""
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
    """Load ``model_id`` onto ``device`` (falling back to multi-GPU/CPU spread on CUDA OOM)."""
    import torch

    from actuator.adapters.loading import bind_hybrid_kernels, full_precision
    from actuator.errors import ActuatorRefusal
    from actuator.recipes.schema import hub_source

    options: dict[str, Any] = dict(model_args or {})
    if dtype:
        options["dtype"] = getattr(torch, dtype)
    options.update(unpack or {})
    source, revision = hub_source(model_id)
    placed: dict[str, Any] = {}
    if device.startswith("cuda"):
        index = torch.device(device).index
        placed["device_map"] = {"": torch.cuda.current_device() if index is None else index}
    try:
        model = (
            full_precision(loader.from_pretrained(source, revision=revision, **options, **placed))
            .to(device)
            .eval()
        )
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
    """Spread an oversized model across GPUs (90% cap each) then host RAM; refuse disk-only/CPU-only."""
    import gc

    import torch
    from transformers import AutoConfig
    from transformers.integrations.accelerate import get_max_memory

    from actuator.adapters.loading import full_precision

    gc.collect()
    torch.cuda.empty_cache()
    room = {
        dev: int(free * 0.9) if isinstance(dev, int) else free
        for dev, free in get_max_memory().items()
    }
    shared = {k: options[k] for k in ("trust_remote_code",) if k in options}
    stored = getattr(
        AutoConfig.from_pretrained(source, revision=revision, **shared), "quantization_config", None
    )
    held = bool(
        stored.get("load_in_4bit")
        if isinstance(stored, dict)
        else getattr(stored, "load_in_4bit", False)
    )
    model = None
    placed = set()
    if not held:
        try:
            model = loader.from_pretrained(
                source, revision=revision, **options, device_map="auto", max_memory=room
            )
        except ValueError:
            return None
        placed = set(getattr(model, "hf_device_map", {}).values())
        if "disk" in placed:
            return None
    if held or (template is not None and "cpu" in placed):
        from transformers.integrations.accelerate import (
            accelerate_dispatch,
            get_balanced_memory,
            infer_auto_device_map,
        )

        del model
        gc.collect()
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
    elif template is not None:
        model = _cloned(model, tokenizer, template)
    return model if _placement(model)["gpus"] else None


def _placement(model: Any) -> dict[str, Any]:
    gpus: set[str] = set()
    cpu = 0
    for param in model.parameters():
        if param.device.type in ("cpu", "meta"):
            cpu += param.numel() * param.element_size()
        else:
            gpus.add(str(param.device))
    return {"gpus": sorted(gpus), "cpu_gib": round(cpu / 1024**3, 2)}


def _prompt_ids(tokenizer: Any, text: str, templated: bool) -> list[int]:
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
    import torch

    rows = []
    with torch.inference_mode():
        for prompt in ids:
            logits = model(input_ids=torch.tensor([prompt], device=device)).logits[0, -1]
            rows.append(torch.log_softmax(logits.float(), dim=-1).cpu())
    return torch.stack(rows)


def _kl(reference: Any, policy: Any) -> float | None:
    import torch.nn.functional as F

    if reference.shape != policy.shape:
        return None
    log_ref = F.log_softmax(reference.float(), dim=-1)
    log_pol = F.log_softmax(policy.float(), dim=-1)
    return float(
        F.kl_div(log_pol, log_ref, log_target=True, reduction="none").sum(dim=-1).mean().item()
    )


def _lm_eval(
    task: str,
    spec: Mapping[str, Any],
    reading: Any,
    loaded: tuple[Any, Any] | None,
    *,
    batch: int,
    chat: bool,
    vllm: bool = False,
) -> dict[str, Any]:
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
    """Evaluate an already-loaded model in-process and return :class:`HeldoutScore`."""
    return _score_in_process_impl(
        model,
        tokenizer,
        heldout_rows,
        _ScoreInProcessOpts(
            shape=shape,
            metric=metric,
            batch_size=batch_size,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
            examples=examples,
            use_adapter=use_adapter,
            reward=reward,
            samples=samples,
            processor=processor,
            device=device,
            seed=seed,
        ),
    )


def baseline_in_process(
    model: Any,
    tokenizer: Any,
    heldout_rows: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    **kwargs: Any,
) -> Any:
    """In-process baseline evaluation before training (adapters disabled)."""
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


if __name__ == "__main__":
    raise SystemExit(main())

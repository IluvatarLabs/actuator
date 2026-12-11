"""End-to-end orchestrator for behavioral and mechanistic model diffing (``actuator diff``).

Resolves bare run directories (``receipt.json``, ``export-adapter/``, ``export-native/``,
and unseen held-out splits), standalone LoRA adapter directories, or merged checkpoints
paired with ``--against BASE``. Runs token KL / EOS spotlight, layer-wise residual drift,
pure-tensor LoRA spectral / intruder-dimension analysis, and linear concept projection
probes in 1x VRAM, writing a digest-verified ``diff.json`` (``actuator.diff/v1``).

All ML and tensor dependencies are imported lazily inside functions.
"""

from __future__ import annotations

import gc
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.diff.concepts import (
    BUILTIN_CONCEPT_AXES,
    ConceptAxis,
    builtin_concept_axes,
    capture_concept_reference,
    compute_concept_projections,
    load_concept_axes,
)
from actuator.diff.layers import (
    DEFAULT_INTRUDER_THRESHOLD,
    DEFAULT_TOP_K,
    analyze_lora_spectrum,
    capture_layer_reference,
    compute_layer_drift,
)
from actuator.diff.report import (
    DIFF_FILENAME,
    DIFF_SCHEMA,
    read_diff_report,
    verify_diff_report,
    write_diff_report,
)
from actuator.diff.tokens import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_LENGTH,
    capture_token_reference,
    compute_token_diff,
)
from actuator.errors import ActuatorDefect, ActuatorRefusal, install_command

__all__ = [
    "DiffTarget",
    "default_diff_path",
    "resolve_diff_target",
    "run_diff",
]


@dataclass(frozen=True)
class DiffTarget:
    """Resolved artifact, base model, execution mode, and run metadata for :func:`run_diff`."""

    artifact_input: str
    model_dir: Path
    run_dir: Path | None
    is_adapter: bool
    base_model: str
    base_revision: str | None
    mode: str  # "adapter_toggle" | "sequential"
    adapter_own_base: tuple[str, str | None] | None = None
    model_args: dict[str, Any] = field(default_factory=dict)
    tokenizer_source: str | None = None
    chat_template: str | None = None
    receipt_dataset: str | None = None
    enable_thinking: bool | None = None
    receipt: dict[str, Any] | None = None


def _is_model_or_adapter(path: Path) -> bool:
    return (path / "config.json").is_file() or (path / "adapter_config.json").is_file()


def _is_adapter_only(path: Path) -> bool:
    return (path / "adapter_config.json").is_file() and not (path / "config.json").is_file()


def _run_export_sibling(model: Path) -> Path | None:
    expanded = model.expanduser()
    if expanded.exists() or expanded.name not in ("export-adapter", "export-native"):
        return None
    if not (expanded.parent / "receipt.json").is_file():
        return None
    other = "export-native" if expanded.name == "export-adapter" else "export-adapter"
    sibling = expanded.parent / other
    return (model.parent / other) if _is_model_or_adapter(sibling) else None


def _read_receipt_safe(run_dir: Path) -> dict[str, Any] | None:
    receipt_path = run_dir / "receipt.json"
    if not receipt_path.is_file():
        return None
    try:
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _split_hub_spec(spec: str) -> tuple[str, str | None]:
    from actuator.recipes.schema import hub_source

    return hub_source(spec)


def _read_adapter_base_local(adapter_dir: Path) -> tuple[str, str | None] | None:
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, Mapping) or not cfg.get("base_model_name_or_path"):
        return None
    source, rev = _split_hub_spec(str(cfg["base_model_name_or_path"]))
    if rev is None and cfg.get("revision"):
        rev = str(cfg["revision"])
    return source, rev


def _receipt_base_and_inputs(receipt: Mapping[str, Any]) -> tuple[str | None, dict[str, Any]]:
    sources = (receipt.get("provenance") or {}).get("original_sources") or {}
    bound = {
        role: (record.get("effective") if isinstance(record, Mapping) else None)
        for role, record in sources.items()
    }
    run_block = receipt.get("run") or {}
    training = receipt.get("training") or {}
    base = bound.get("model") or run_block.get("model")
    info = {
        "model_args": dict(training.get("model_args") or {}),
        "tokenizer_source": bound.get("tokenizer"),
        "chat_template": bound.get("chat_template"),
        "receipt_dataset": run_block.get("dataset"),
        "enable_thinking": training.get("enable_thinking"),
    }
    return (str(base) if isinstance(base, str) and base else None), info


def _same_model_ref(a: tuple[str, str | None], b: tuple[str, str | None]) -> bool:
    name_a, rev_a = a
    name_b, rev_b = b
    path_a = Path(name_a).expanduser()
    path_b = Path(name_b).expanduser()
    if path_a.exists() and path_b.exists():
        same_name = path_a.resolve() == path_b.resolve()
    else:
        same_name = name_a == name_b
    if not same_name:
        return False
    return rev_a is None or rev_b is None or rev_a == rev_b


def resolve_diff_target(
    artifact: str | Path,
    *,
    against: str | Path | None = None,
) -> DiffTarget:
    """Resolve bare run dir, ``export-adapter/``, ``export-native/``, or model dir + base."""
    from actuator.actuators.quantize import kept_model

    raw_str = str(artifact)
    candidate = Path(artifact).expanduser()
    run_dir: Path | None = None
    model_dir: Path | None = None

    if _is_model_or_adapter(candidate):
        model_dir = candidate
        if (candidate.parent / "receipt.json").is_file():
            run_dir = candidate.parent
    elif candidate.is_dir():
        found = kept_model(candidate)
        if found is not None:
            model_dir = found[0]
            run_dir = candidate
        elif (candidate / "receipt.json").is_file():
            raise ActuatorRefusal(
                f"The run in {candidate} kept no model to inspect "
                f"(`actuator explain {candidate}` says how it ended)."
            )
    else:
        sibling = _run_export_sibling(candidate)
        if sibling is not None:
            raise ActuatorRefusal(
                f"{candidate} does not exist (this run saved {sibling}); "
                f"pass {candidate.parent} or {sibling} instead."
            )

    if model_dir is None:
        raise ActuatorRefusal(
            f"{artifact} is not a run directory, model directory, or LoRA adapter directory "
            f"(no config.json, adapter_config.json, or kept model found)."
        )

    is_adapter = _is_adapter_only(model_dir)
    receipt = _read_receipt_safe(run_dir) if run_dir is not None else None
    receipt_base, receipt_info = _receipt_base_and_inputs(receipt) if receipt is not None else (None, {})
    adapter_base_pair = _read_adapter_base_local(model_dir) if is_adapter else None
    if is_adapter and receipt_base is not None:
        # Receipt pins the exact revision the run trained from.
        adapter_own_base: tuple[str, str | None] | None = _split_hub_spec(receipt_base)
    else:
        adapter_own_base = adapter_base_pair

    if against is not None:
        base_source, base_rev = _split_hub_spec(str(against))
    elif receipt_base is not None:
        base_source, base_rev = _split_hub_spec(receipt_base)
    elif adapter_own_base is not None:
        base_source, base_rev = adapter_own_base
    else:
        raise ActuatorRefusal(
            f"{model_dir} is a standalone model with no receipt.json or adapter_config.json "
            f"naming its base model. Pass --against BASE (a local model directory or Hugging Face "
            f"repo id) to compare against.",
            code="no_original_model",
        )

    if is_adapter and adapter_own_base is not None and _same_model_ref(
        (base_source, base_rev), adapter_own_base
    ):
        mode = "adapter_toggle"
        # Preserve pinned revision from receipt/adapter when --against omitted @rev.
        if base_rev is None and adapter_own_base[1] is not None:
            base_rev = adapter_own_base[1]
    else:
        mode = "sequential"

    return DiffTarget(
        artifact_input=raw_str,
        model_dir=model_dir,
        run_dir=run_dir,
        is_adapter=is_adapter,
        base_model=base_source,
        base_revision=base_rev,
        mode=mode,
        adapter_own_base=adapter_own_base,
        model_args=dict(receipt_info.get("model_args") or {}),
        tokenizer_source=receipt_info.get("tokenizer_source"),
        chat_template=receipt_info.get("chat_template"),
        receipt_dataset=receipt_info.get("receipt_dataset"),
        enable_thinking=receipt_info.get("enable_thinking"),
        receipt=receipt,
    )


def default_diff_path(artifact: str | Path, *, out: str | Path | None = None) -> Path:
    """Resolve the canonical output path for ``diff.json`` without loading any model."""
    if out is not None:
        target = Path(out).expanduser()
        return target if target.suffix.lower() == ".json" else target / DIFF_FILENAME
    candidate = Path(artifact).expanduser()
    if _is_model_or_adapter(candidate) and (candidate.parent / "receipt.json").is_file():
        return candidate.parent / "diff" / DIFF_FILENAME
    if candidate.is_dir():
        return candidate / "diff" / DIFF_FILENAME
    return candidate.parent / "diff" / DIFF_FILENAME


def _framed_run_rows(target: DiffTarget) -> list[dict[str, Any]] | None:
    """The rows the run's own check scored, as it framed them: ``eval.heldout.plan`` on the recipe
    beside the run's receipt. A text prompt and its answer are chat turns laid out by the model's
    chat template where the run trains them so, each row with the run's thinking setting, so an
    answer ends where the template ends it. Scored as the raw text the file holds, the same row
    never shows the model the turn it was trained to end: the end-of-turn token after a raw answer
    reads about 2e-05 against about 1 inside the template, so a model that lost it (an EOS
    collapse) looks unchanged. ``None`` where there is no such plan: no recipe beside the
    receipt, no held-back rows, a check with no answers, or a recipe that cannot be read now.
    """
    if target.run_dir is None:
        return None
    from actuator.recipes.train import RECIPE_FILENAME

    recipe_path = target.run_dir / RECIPE_FILENAME
    if not recipe_path.is_file():
        return None
    from actuator.eval.heldout import plan
    from actuator.recipes.schema import load_recipe

    try:
        planned = plan(load_recipe(recipe_path))
    except Exception:  # noqa: BLE001 - the dataset or the model's template may have moved
        return None
    if not planned or planned.get("metric") not in ("nll", "margin"):
        return None
    return [dict(row) for row in planned.get("rows") or ()] or None


def _resolve_diff_rows(
    target: DiffTarget,
    *,
    data: str | Path | None,
    max_examples: int,
) -> tuple[str, list[dict[str, Any]]]:
    """Select held-out or user-supplied rows for token and layer diffing."""
    from actuator.eval.heldout import rows_for, unseen

    rows: list[dict[str, Any]] = []
    source_label = ""

    if data is not None:
        _shape, loaded = rows_for(str(data))
        rows = [dict(r) for r in loaded[:max_examples]]
        source_label = str(data)
    else:
        framed = _framed_run_rows(target)
        if framed:
            rows = framed[:max_examples]
            source_label = "run unseen split, framed as the run's own check frames it"
        if not rows and target.receipt_dataset:
            try:
                found = unseen(target.receipt_dataset)
            except Exception:  # noqa: BLE001 - dataset may have moved after run finished
                found = None
            if found is not None and found[1]:
                rows = [dict(r) for r in found[1][:max_examples]]
                source_label = f"run unseen split ({target.receipt_dataset})"

        if not rows and isinstance(target.receipt, Mapping):
            heldout_block = target.receipt.get("heldout")
            examples = heldout_block.get("examples") if isinstance(heldout_block, Mapping) else None
            if isinstance(examples, Sequence):
                reconstructed = []
                for ex in examples[:max_examples]:
                    if not isinstance(ex, Mapping):
                        continue
                    prompt = ex.get("prompt")
                    ref = ex.get("reference")
                    if isinstance(prompt, str) and prompt.strip():
                        if isinstance(ref, str) and ref.strip():
                            reconstructed.append({"prompt": prompt, "completion": ref})
                        else:
                            reconstructed.append({"prompt": prompt})
                if reconstructed:
                    rows = reconstructed
                    source_label = "receipt.json heldout examples"

        if not rows:
            harmless = list(BUILTIN_CONCEPT_AXES["refusal"]["neg"])[:max_examples]
            rows = [{"prompt": text} for text in harmless]
            source_label = "builtin_harmless_probes"

    if target.enable_thinking is not None:
        rows = [
            {
                **row,
                "chat_template_kwargs": {
                    "enable_thinking": target.enable_thinking,
                    **(row.get("chat_template_kwargs") or {}),
                },
            }
            for row in rows
        ]
    return source_label, rows


def _merge_concept_axes(
    custom_path: str | Path | None,
    *,
    include_builtin: bool = True,
) -> list[ConceptAxis]:
    axes: list[ConceptAxis] = builtin_concept_axes() if include_builtin else []
    if custom_path is None:
        return axes
    custom = load_concept_axes(custom_path)
    custom_names = {axis.name for axis in custom}
    merged = [axis for axis in axes if axis.name not in custom_names]
    merged.extend(custom)
    return merged


def _select_device(requested: str | None) -> str:
    import torch

    if requested is not None:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _release_memory(device: str) -> None:
    import torch

    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def _load_causal_model_and_tokenizer(
    model_id: str,
    *,
    revision: str | None,
    device: str,
    model_args: Mapping[str, Any] | None = None,
    tokenizer_source: str | None = None,
    chat_template: str | None = None,
    prefer_tokenizer_dir: Path | None = None,
) -> tuple[Any, Any]:
    """Load one causal LM and tokenizer cleanly using Actuator's standard loader contract."""
    import torch
    from transformers import logging as hf_logging

    from actuator.adapters.inference.chat import shared_options
    from actuator.adapters.inference.transformers import model_config
    from actuator.adapters.loading import dequantized, full_precision, loaders

    hf_logging.set_verbosity_error()
    shared = shared_options(model_args)
    config, _ = model_config(model_id, revision=revision, **shared)
    model_cls, tok_cls = loaders(None, config, images=False)
    unpack = dequantized(config)

    if prefer_tokenizer_dir is not None and (prefer_tokenizer_dir / "tokenizer_config.json").is_file():
        tok_id, tok_rev = str(prefer_tokenizer_dir), None
    elif tokenizer_source is not None:
        tok_id, tok_rev = _split_hub_spec(tokenizer_source)
    else:
        tok_id, tok_rev = model_id, revision
    tokenizer = tok_cls.from_pretrained(tok_id, revision=tok_rev, **shared)

    options: dict[str, Any] = dict(model_args or {})
    if device == "mps":
        options["dtype"] = torch.float32
    else:
        options.setdefault("dtype", "auto")
    options.update(unpack)

    placed: dict[str, Any] = {}
    if device.startswith("cuda"):
        index = torch.device(device).index
        placed["device_map"] = {"": torch.cuda.current_device() if index is None else index}

    try:
        model = full_precision(
            model_cls.from_pretrained(model_id, revision=revision, **options, **placed)
        )
        if not placed:
            model = model.to(device)
    except torch.OutOfMemoryError:
        if not device.startswith("cuda"):
            raise
        _release_memory(device)
        model = full_precision(
            model_cls.from_pretrained(model_id, revision=revision, **options, device_map="auto")
        )

    if chat_template is not None:
        from actuator.adapters.trl.measure import _cloned
        from actuator.adapters.trl.methods import pinned_snapshot

        model = _cloned(model, tokenizer, str(pinned_snapshot(chat_template, ())))

    model.eval()
    return model, tokenizer


def _resolve_local_base_weights_dir(base_model: str, base_revision: str | None) -> Path | None:
    """Locate local safetensors weights directory for ``base_model`` without network downloads."""
    local = Path(base_model).expanduser()
    if local.is_dir():
        return local
    try:
        from huggingface_hub import snapshot_download

        cached = snapshot_download(
            repo_id=base_model,
            revision=base_revision,
            local_files_only=True,
        )
        cached_path = Path(cached)
        return cached_path if cached_path.is_dir() else None
    except Exception:  # noqa: BLE001 - base snapshot not present in local cache
        return None


def _collect_warnings(
    tokens: Mapping[str, Any] | None,
    layers: Mapping[str, Any] | None,
    lora_spectrum: Mapping[str, Any] | None,
) -> list[str]:
    warnings: list[str] = []
    if isinstance(tokens, Mapping):
        if tokens.get("available") is False:
            warnings.append(f"Token diff unavailable: {tokens.get('reason', 'unknown')}")
        else:
            eos = tokens.get("eos_spotlight")
            if isinstance(eos, Mapping) and eos.get("eos_collapse_detected"):
                warnings.append(str(eos.get("reason") or "EOS collapse detected at answer end."))
            nf = int(tokens.get("non_finite_positions") or 0)
            if nf > 0:
                warnings.append(
                    f"Detected {nf} non-finite logit position(s) while computing token KL."
                )
    if isinstance(layers, Mapping) and layers.get("available") is False:
        warnings.append(f"Layer drift unavailable: {layers.get('reason', 'unknown')}")
    if isinstance(lora_spectrum, Mapping):
        if lora_spectrum.get("available") is False:
            warnings.append(f"LoRA spectrum unavailable: {lora_spectrum.get('reason', 'unknown')}")
        elif lora_spectrum.get("high_forgetting_risk"):
            warnings.append(
                str(
                    lora_spectrum.get("forgetting_risk_reason")
                    or "High LoRA intruder-dimension count indicates elevated forgetting risk."
                )
            )
    return warnings


def _default_directions_fn(
    model: Any,
    tokenizer: Any,
    pos_prompts: Sequence[Any],
    neg_prompts: Sequence[Any],
) -> Any:
    """Default direction extractor unified with ``actuator.surgery.directions.extract_directions``.

    Falls back to :func:`extract_contrast_directions` if the surgery extractor cannot
    extract a non-empty basis on an exotic or minimal model.
    """
    from actuator.diff.concepts import extract_contrast_directions
    from actuator.surgery.directions import extract_directions

    try:
        bundle = extract_directions(model, tokenizer, pos_prompts, neg_prompts, rank=1)
        has_valid = any(
            getattr(basis, "ndim", 0) == 2 and basis.shape[1] > 0
            for basis in bundle.directions.values()
        )
        if has_valid:
            return bundle
    except Exception as exc:  # noqa: BLE001 - fall back to standalone extractor when surgery extractor cannot run
        import logging

        logging.getLogger(__name__).debug(
            "extract_directions fallback to extract_contrast_directions: %s", exc
        )
    dirs, _seps = extract_contrast_directions(model, tokenizer, pos_prompts, neg_prompts)
    return dirs


def run_diff(
    artifact: str | Path,
    *,
    against: str | Path | None = None,
    data: str | Path | None = None,
    concepts: str | Path | None = None,
    max_examples: int = 16,
    out: str | Path | None = None,
    directions_fn: Callable[..., Any] | None = None,
    device: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
    top_k: int = DEFAULT_TOP_K,
    intruder_threshold: float = DEFAULT_INTRUDER_THRESHOLD,
    include_tokens: bool = True,
    include_layers: bool = True,
    include_lora: bool = True,
    include_concepts: bool = True,
    include_builtin_concepts: bool = True,
) -> dict[str, Any]:
    """Run behavioral and mechanistic diffing on ``artifact`` and write verified ``diff.json``.

    Returns the verified, signed ``actuator.diff/v1`` report dictionary.
    """
    if isinstance(max_examples, bool) or max_examples < 1:
        raise ActuatorRefusal(f"--max-examples must be >= 1, got {max_examples!r}.")
    if isinstance(chunk_size, bool) or chunk_size < 1:
        raise ActuatorRefusal(f"chunk_size must be >= 1, got {chunk_size!r}.")
    if isinstance(max_length, bool) or max_length < 8:
        raise ActuatorRefusal(f"max_length must be >= 8, got {max_length!r}.")

    started = time.monotonic()

    # Validate target, custom concepts, and data BEFORE loading any ML stack or weights.
    target = resolve_diff_target(artifact, against=against)
    axes = _merge_concept_axes(concepts, include_builtin=include_builtin_concepts) if include_concepts else []
    data_source, rows = _resolve_diff_rows(target, data=data, max_examples=max_examples)
    out_path = (
        (Path(out).expanduser() if Path(out).suffix == ".json" else Path(out).expanduser() / DIFF_FILENAME)
        if out is not None
        else ((target.run_dir or target.model_dir) / "diff" / DIFF_FILENAME)
    )

    from actuator.eval.heldout import prompt_text

    eval_prompts = [prompt_text(r) for r in rows if prompt_text(r).strip()]
    resolved_directions_fn = directions_fn if directions_fn is not None else _default_directions_fn

    tokens_result: dict[str, Any] | None = None
    layers_result: dict[str, Any] | None = None
    concepts_result: dict[str, Any] | None = None
    lora_result: dict[str, Any] | None = None

    needs_forward = include_tokens or include_layers or include_concepts
    try:
        if needs_forward:
            dev = _select_device(device)
            if target.mode == "adapter_toggle":
                from peft import PeftModel

                base_model, tokenizer = _load_causal_model_and_tokenizer(
                    target.base_model,
                    revision=target.base_revision,
                    device=dev,
                    model_args=target.model_args,
                    tokenizer_source=target.tokenizer_source,
                    chat_template=target.chat_template,
                    prefer_tokenizer_dir=target.model_dir,
                )
                model = PeftModel.from_pretrained(
                    base_model, str(target.model_dir), is_trainable=False
                ).eval()
                try:
                    if include_tokens:
                        tokens_result = compute_token_diff(
                            model,
                            tokenizer,
                            rows,
                            max_examples=max_examples,
                            max_length=max_length,
                            chunk_size=chunk_size,
                            device=dev,
                        )
                    if include_layers:
                        layers_result = compute_layer_drift(
                            model,
                            tokenizer,
                            rows,
                            max_examples=max_examples,
                            max_length=min(max_length, 512),
                            device=dev,
                        )
                    if include_concepts:
                        concepts_result = compute_concept_projections(
                            model,
                            tokenizer,
                            axes=axes,
                            eval_prompts=eval_prompts,
                            directions_fn=resolved_directions_fn,
                            max_length=min(max_length, 512),
                            device=dev,
                        )
                finally:
                    del model, base_model
                    _release_memory(dev)
            else:
                # Sequential 2-pass comparison: base loaded -> compact CPU refs -> unload -> trained.
                base_model, base_tok = _load_causal_model_and_tokenizer(
                    target.base_model,
                    revision=target.base_revision,
                    device=dev,
                    model_args=target.model_args,
                    tokenizer_source=target.tokenizer_source,
                    chat_template=target.chat_template,
                )
                token_ref = layer_ref = concept_ref = None
                try:
                    if include_tokens:
                        token_ref = capture_token_reference(
                            base_model,
                            base_tok,
                            rows,
                            max_examples=max_examples,
                            max_length=max_length,
                            device=dev,
                        )
                    if include_layers:
                        layer_ref = capture_layer_reference(
                            base_model,
                            base_tok,
                            rows,
                            max_examples=max_examples,
                            max_length=min(max_length, 512),
                            device=dev,
                        )
                    if include_concepts:
                        concept_ref = capture_concept_reference(
                            base_model,
                            base_tok,
                            axes=axes,
                            eval_prompts=eval_prompts,
                            directions_fn=resolved_directions_fn,
                            max_length=min(max_length, 512),
                            device=dev,
                        )
                finally:
                    del base_model
                    _release_memory(dev)

                if target.is_adapter and target.adapter_own_base is not None:
                    from peft import PeftModel

                    own_base_name, own_base_rev = target.adapter_own_base
                    own_base, trained_tok = _load_causal_model_and_tokenizer(
                        own_base_name,
                        revision=own_base_rev,
                        device=dev,
                        model_args=target.model_args,
                        chat_template=target.chat_template,
                        prefer_tokenizer_dir=target.model_dir,
                    )
                    trained_model = PeftModel.from_pretrained(
                        own_base, str(target.model_dir), is_trainable=False
                    ).eval()
                else:
                    own_base = None
                    trained_model, trained_tok = _load_causal_model_and_tokenizer(
                        str(target.model_dir),
                        revision=None,
                        device=dev,
                        model_args=target.model_args,
                    )

                try:
                    if include_tokens and token_ref is not None:
                        tokens_result = compute_token_diff(
                            trained_model,
                            trained_tok,
                            rows,
                            base_reference=token_ref,
                            max_examples=max_examples,
                            max_length=max_length,
                            chunk_size=chunk_size,
                            device=dev,
                        )
                    if include_layers and layer_ref is not None:
                        layers_result = compute_layer_drift(
                            trained_model,
                            trained_tok,
                            rows,
                            base_reference=layer_ref,
                            max_examples=max_examples,
                            max_length=min(max_length, 512),
                            device=dev,
                        )
                    if include_concepts and concept_ref is not None:
                        concepts_result = compute_concept_projections(
                            trained_model,
                            trained_tok,
                            axes=axes,
                            base_reference=concept_ref,
                            eval_prompts=eval_prompts,
                            max_length=min(max_length, 512),
                            device=dev,
                        )
                finally:
                    del trained_model, own_base
                    _release_memory(dev)

        if include_lora and target.is_adapter:
            base_dir = _resolve_local_base_weights_dir(target.base_model, target.base_revision)
            # The card the forward passes used is free again, and the randomized SVDs behind each
            # intruder count take seconds per module on a CPU.
            lora_result = analyze_lora_spectrum(
                target.model_dir,
                base_weights_dir=base_dir,
                top_k=top_k,
                intruder_threshold=intruder_threshold,
                device=dev if needs_forward else _select_device(device),
            )
    except ModuleNotFoundError as exc:
        missing = exc.name or "ML dependency"
        if missing.split(".")[0] in ("torch", "transformers", "peft", "safetensors"):
            from actuator import engine

            raise ActuatorRefusal(
                f"actuator diff requires the [trl] extra ({missing} is not installed): "
                f"{install_command('trl')}",
                code="engine_missing",
                facts={"engine": None, "for": engine.for_words(), "part": True},
                remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
            ) from exc
        raise

    base_label = (
        f"{target.base_model}@{target.base_revision}"
        if target.base_revision
        else target.base_model
    )
    elapsed = round(time.monotonic() - started, 3)
    report: dict[str, Any] = {
        "schema": DIFF_SCHEMA,
        "artifact": str(target.model_dir),
        "run_dir": str(target.run_dir) if target.run_dir is not None else None,
        "base": base_label,
        "mode": target.mode,
        "is_adapter": target.is_adapter,
        "data_source": data_source,
        "n_examples": len(rows),
        "elapsed_seconds": elapsed,
        "warnings": _collect_warnings(tokens_result, layers_result, lora_result),
        "tokens": tokens_result,
        "layers": layers_result,
        "lora_spectrum": lora_result,
        "concepts": concepts_result,
    }

    written_path = write_diff_report(report, out_path)
    ok, problems = verify_diff_report(written_path)
    if not ok:
        raise ActuatorDefect(
            f"Freshly written diff report at {written_path} failed verification: "
            + "; ".join(problems)
        )
    return read_diff_report(written_path)

"""Which two models a diff compares, and loading one of them in full precision."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.schema import hub_source, moves_base
from actuator.recipes.traits import _read_json_dict


@dataclass(frozen=True)
class DiffTarget:
    """A trained model and its base. ``mode`` is ``adapter_toggle`` when one load serves both."""

    model_dir: Path
    run_dir: Path | None
    is_adapter: bool
    base_model: str
    base_revision: str | None
    mode: str
    adapter_own_base: tuple[str, str | None] | None = None
    model_args: dict[str, Any] = field(default_factory=dict)
    tokenizer_source: str | None = None
    chat_template: str | None = None
    receipt: dict[str, Any] = field(default_factory=dict)


def is_offloaded(module: Any) -> bool:
    """Whether ``module`` (or a wrapped child) waits in host memory or on disk."""
    if module is None:
        return False
    if any(getattr(getattr(m, "_hf_hook", None), "offload", False) for m in module.modules()):
        return True
    return any(p.device.type == "meta" for p in module.parameters())


def _is_model(p: Path) -> bool:
    return (p / "config.json").is_file() or (p / "adapter_config.json").is_file()


def _same_ref(a: tuple[str, str | None], b: tuple[str, str | None]) -> bool:
    paths = [Path(ref[0]).expanduser() for ref in (a, b)]
    same = (
        paths[0].resolve() == paths[1].resolve() if all(p.exists() for p in paths) else a[0] == b[0]
    )
    return same and (a[1] is None or b[1] is None or a[1] == b[1])


def _find_model(artifact: str | Path) -> tuple[Path, Path | None]:
    """``(model folder, run folder)`` of a run, model or adapter folder."""
    from actuator.actuators.quantize import kept_model

    cand = Path(artifact).expanduser()
    in_run = (cand.parent / "receipt.json").is_file()
    if _is_model(cand):
        return cand, cand.parent if in_run else None
    if cand.is_dir():
        found = kept_model(cand)
        if found is not None:
            return found[0], cand
        if (cand / "receipt.json").is_file():
            raise ActuatorRefusal(f"The run in {cand} kept no model (`actuator explain {cand}`).")
    siblings = {"export-adapter": "export-native", "export-native": "export-adapter"}
    if in_run and cand.name in siblings:
        sibling = cand.parent / siblings[cand.name]
        if _is_model(sibling):
            raise ActuatorRefusal(
                f"{cand} does not exist (saved {sibling}); pass {cand.parent} or {sibling}."
            )
    raise ActuatorRefusal(f"{artifact} is not a run, model, or LoRA adapter directory.")


def resolve_diff_target(artifact: str | Path, *, against: str | Path | None = None) -> DiffTarget:
    from actuator.recipes.pipeline.types import started_from

    model_dir, run_dir = _find_model(artifact)
    is_adapter = not (model_dir / "config.json").is_file()
    receipt = (_read_json_dict(run_dir / "receipt.json") if run_dir else None) or {}
    started = started_from(model_dir, receipt)
    base = hub_source(started["model"]) if started["model"] else None
    own_base = base if is_adapter else None
    chosen = hub_source(str(against)) if against is not None else base
    if chosen is None:
        raise ActuatorRefusal(
            f"{model_dir} names no base model. Pass --against BASE.", code="no_original_model"
        )
    start = (_read_json_dict(model_dir / "adapter_config.json") or {}).get("init_lora_weights")
    toggles = own_base is not None and _same_ref(chosen, own_base) and not moves_base(start)
    return DiffTarget(
        model_dir,
        run_dir,
        is_adapter,
        chosen[0],
        chosen[1] or (own_base[1] if toggles else None),
        "adapter_toggle" if toggles else "sequential",
        own_base,
        started["model_args"],
        started["tokenizer"],
        started["chat_template"],
        receipt,
    )


def load_model(
    model_id: str,
    revision: str | None,
    device: str,
    *,
    adapter_dir: Path | None = None,
    model_args: Mapping[str, Any] | None = None,
    tokenizer_source: str | None = None,
    chat_template: str | None = None,
) -> tuple[Any, Any]:
    """``(model, tokenizer)`` in full precision, over GPU, host and disk when one GPU is too small."""
    from transformers import logging as hf_logging

    from actuator.adapters.loading import LoadSpec, load
    from actuator.adapters.trl.measure import _cloned
    from actuator.adapters.trl.methods import pinned_snapshot

    def dress(model: Any, tokenizer: Any) -> Any:
        return _cloned(model, tokenizer, str(pinned_snapshot(chat_template, ())))

    hf_logging.set_verbosity_error()
    options = dict(model_args or {})
    if device == "mps":
        options.pop("dtype", None)  # the loader's own choice there is float32
    tokenizer = hub_source(tokenizer_source) if tokenizer_source is not None else (None, None)
    if adapter_dir is not None and (adapter_dir / "tokenizer_config.json").is_file():
        tokenizer = (str(adapter_dir), None)
    spec = LoadSpec(
        model_id,
        revision=revision,
        device=device,
        dequantize=True,
        tokenizer=tokenizer[0],
        tokenizer_revision=tokenizer[1],
        adapter=None if adapter_dir is None else str(adapter_dir),
        trust_remote_code=bool(options.pop("trust_remote_code", False)),
        pad_to_eos=False,
        options=options,
    )
    loaded = load(spec, spread="disk", dress=None if chat_template is None else dress)
    return loaded.model, loaded.tokenizer


def with_model(
    use: Callable[[Any, Any], Any], model_id: str, revision: str | None, device: str, **kw: Any
) -> Any:
    """``use(model, tokenizer)`` on what ``load_model`` returns, freed before returning."""
    from actuator.adapters.trl.measure import _release

    model, tokenizer = load_model(model_id, revision, device, **kw)
    try:
        return use(model, tokenizer)
    finally:
        del model
        _release(device)

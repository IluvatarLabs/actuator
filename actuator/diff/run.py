"""``actuator diff``: what training changed, measured against the base with one model in memory."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.diff.concepts import ConceptShift, builtin_concept_axes, load_concept_axes
from actuator.diff.layers import LayerDrift, analyze_lora_spectrum
from actuator.diff.models import DiffTarget, resolve_diff_target, with_model
from actuator.diff.tokens import TokenDiff
from actuator.eval.heldout import plan, prompt_text, rows_for, unseen
from actuator.diff.report import DIFF_FILENAME, write_diff_report
from actuator.errors import ActuatorRefusal

_LOG = logging.getLogger(__name__)
_BAD_DATA = (
    ActuatorRefusal,
    AttributeError,
    KeyError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


@dataclass(frozen=True)
class DiffOptions:
    max_examples: int = 16
    max_length: int = 1024
    chunk_size: int = 64
    top_k: int = 16
    intruder_threshold: float = 0.5
    device: str | None = None
    directions_fn: Callable[[Any, Any, list[Any], list[Any]], Any] | None = None
    include_tokens: bool = True
    include_layers: bool = True
    include_lora: bool = True
    include_concepts: bool = True
    include_builtin_concepts: bool = True

    def __post_init__(self) -> None:
        if self.max_examples < 1 or self.chunk_size < 1 or self.max_length < 8:
            raise ActuatorRefusal("Invalid max_examples/chunk_size/max_length.")


def _framed_rows(target: DiffTarget) -> list[Any]:
    """The rows the run itself was tested on, framed as its recipe frames them."""
    from actuator.recipes.schema import load_recipe
    from actuator.recipes.train import RECIPE_FILENAME

    path = target.run_dir / RECIPE_FILENAME if target.run_dir else None
    planned = plan(load_recipe(path)) if path is not None and path.is_file() else None
    return planned["rows"] if planned and planned.get("metric") in ("nll", "margin") else []


def _receipt_rows(target: DiffTarget) -> list[Any]:
    rows = []
    for ex in (target.receipt.get("heldout") or {}).get("examples") or ():
        prompt = ex.get("prompt")
        ref = ex.get("reference")
        if isinstance(prompt, str) and prompt.strip():
            ans = {"completion": ref} if isinstance(ref, str) and ref.strip() else {}
            rows.append({"prompt": prompt, **ans})
    return rows


def _rows(target: DiffTarget, data: str | Path | None, limit: int) -> tuple[str, list[Any]]:
    """``(where they came from, rows)``: the caller's, the run's own test rows, or built-ins."""
    if data is not None:
        label = str(data)
        rows = rows_for(label)[1]
    else:
        dataset = (target.receipt.get("run") or {}).get("dataset")
        sources = (
            ("run unseen split", _framed_rows),
            (
                f"run unseen split ({dataset})",
                lambda t: (unseen(dataset) or (None, []))[1] if dataset else [],
            ),
            ("receipt.json heldout examples", _receipt_rows),
        )
        rows = []
        for label, read in sources:
            try:
                rows = read(target)
            except _BAD_DATA as exc:
                _LOG.debug("Skipping %s: %s", label, exc)
            if rows:
                break
        else:
            label = "builtin_harmless_probes"
            refusal = next(a for a in builtin_concept_axes() if a.name == "refusal")
            rows = [{"prompt": text} for text in refusal.neg]
    rows = [dict(r) for r in rows[:limit]]
    thinking = (target.receipt.get("training") or {}).get("enable_thinking")
    if thinking is not None:
        for row in rows:
            given = row.get("chat_template_kwargs") or {}
            row["chat_template_kwargs"] = {"enable_thinking": thinking, **given}
    return label, rows


def _probes(rows: Sequence[Any], concepts: str | Path | None, o: DiffOptions) -> dict[str, Any]:
    probes: dict[str, Any] = {}
    short = {"max_length": min(o.max_length, 512), "device": o.device}
    if o.include_tokens:
        probes["tokens"] = TokenDiff(rows, o.max_length, o.chunk_size, o.device)
    if o.include_layers:
        probes["layers"] = LayerDrift(rows, **short)
    if o.include_concepts:
        named = {a.name: a for a in builtin_concept_axes()} if o.include_builtin_concepts else {}
        custom = load_concept_axes(concepts) if concepts is not None else []
        custom_names = {c.name for c in custom}
        axes = [a for a in named.values() if a.name not in custom_names] + custom
        prompts = [text for text in (prompt_text(r) for r in rows) if text.strip()]
        probes["concepts"] = ConceptShift(axes, prompts, o.directions_fn, **short)
    return probes


def _compare(target: DiffTarget, probes: Mapping[str, Any], device: str) -> dict[str, Any]:
    from actuator.adapters.trl.measure import _eval_context

    toggles = target.mode == "adapter_toggle"

    def capture(model: Any, tok: Any) -> None:
        with _eval_context(model, use_adapter=False if toggles else None):
            for probe in probes.values():
                probe.capture(model, tok, stays_loaded=toggles)

    def compare(model: Any, tok: Any) -> dict[str, Any]:
        with _eval_context(model, use_adapter=True if toggles else None):
            return {key: probe.compare(model, tok) for key, probe in probes.items()}

    def both(model: Any, tok: Any) -> dict[str, Any]:
        capture(model, tok)
        return compare(model, tok)

    shared = {"model_args": target.model_args, "chat_template": target.chat_template}
    base = (target.base_model, target.base_revision, device)
    reads = {**shared, "tokenizer_source": target.tokenizer_source}
    if toggles:
        return with_model(both, *base, adapter_dir=target.model_dir, **reads)
    with_model(capture, *base, **reads)
    if target.is_adapter and target.adapter_own_base is not None:
        own = target.adapter_own_base
        return with_model(compare, *own, device, adapter_dir=target.model_dir, **shared)
    return with_model(compare, str(target.model_dir), None, device, model_args=target.model_args)


def _base_folder(target: DiffTarget) -> Path | None:
    """The base's local folder or cached snapshot; its spectrum is skipped when neither exists."""
    from huggingface_hub import snapshot_download

    folder = Path(target.base_model).expanduser()
    if folder.is_dir():
        return folder
    try:
        found = snapshot_download(
            target.base_model, revision=target.base_revision, local_files_only=True
        )
    except (OSError, ValueError) as exc:
        _LOG.debug("Base snapshot not cached: %s", exc)
        return None
    return Path(found)


def _warnings(report: Mapping[str, Any]) -> list[str]:
    labels = (
        ("tokens", "Token diff"),
        ("layers", "Layer drift"),
        ("lora_spectrum", "LoRA spectrum"),
    )
    out = [
        f"{label} unavailable: {report[key].get('reason', 'unknown')}"
        for key, label in labels
        if report[key] and not report[key]["available"]
    ]
    tokens = report["tokens"] or {}
    lora = report["lora_spectrum"] or {}
    eos = tokens.get("eos_spotlight") or {}
    if eos.get("eos_collapse_detected"):
        out.append(eos["reason"])
    if tokens.get("non_finite_positions"):
        out.append(f"Detected {tokens['non_finite_positions']} non-finite logit position(s).")
    if lora.get("high_forgetting_risk"):
        out.append(lora["forgetting_risk_reason"])
    return out


def run_diff(
    artifact: str | Path,
    *,
    against: str | Path | None = None,
    data: str | Path | None = None,
    concepts: str | Path | None = None,
    out: str | Path | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Compare a run, model, or adapter with its base and write a digest-verified report."""
    opts = DiffOptions(**options)
    started = time.monotonic()
    target = resolve_diff_target(artifact, against=against)
    source, rows = _rows(target, data, opts.max_examples)
    path = Path(out).expanduser() if out is not None else None
    if path is None:
        path = (target.run_dir or target.model_dir) / "diff" / DIFF_FILENAME
    elif path.suffix.lower() != ".json":
        path = path / DIFF_FILENAME
    found: dict[str, Any] = dict.fromkeys(("tokens", "layers", "lora_spectrum", "concepts"))
    try:
        from actuator.adapters.trl.measure import _device

        device = opts.device or _device()
        probes = _probes(rows, concepts, opts)
        if probes:
            found |= _compare(target, probes, device)
        if opts.include_lora and target.is_adapter:
            found["lora_spectrum"] = analyze_lora_spectrum(
                target.model_dir,
                base_weights_dir=_base_folder(target),
                top_k=opts.top_k,
                intruder_threshold=opts.intruder_threshold,
                device=device,
            )
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] in ("torch", "transformers", "peft", "safetensors"):
            from actuator import engine

            raise engine.missing(f"actuator diff requires [trl] ({exc.name} missing)") from exc
        raise
    revision = f"@{target.base_revision}" if target.base_revision else ""
    return write_diff_report(
        {
            "artifact": str(target.model_dir),
            "run_dir": str(target.run_dir) if target.run_dir else None,
            "base": f"{target.base_model}{revision}",
            "mode": target.mode,
            "is_adapter": target.is_adapter,
            "data_source": source,
            "n_examples": len(rows),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "warnings": _warnings(found),
            **found,
        },
        path,
    )

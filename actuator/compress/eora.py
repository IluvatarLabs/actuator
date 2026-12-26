"""EoRA: a LoRA adapter that wins back what quantizing lost, solved instead of trained."""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import math
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from actuator.errors import ActuatorRefusal, installer_command
from actuator.io.atomic import atomic_write_json
from actuator.recipes.contracts import CompatFinding, refuse
from actuator.recipes.schema.fields import Count, Positive, option
from actuator.recipes.schema.options import one_of
from actuator.recipes.traits import _read_json_dict, inspect_model_traits

EORA_SCHEMA = "actuator.eora/v1"
EORA_RECEIPT_FILE = "eora_receipt.json"
_REFUSED = 2
_RESULT_FILE = ".eora_worker_meta.json"
_GPU_LIMIT = 16384
_GRAM_SVD_FROM = 2048
_PROJECTIONS = re.compile(
    r"(q|k|v|o|gate|up|down|qkv|gate_up|c|out)_proj|fc[12]|c_attn|c_fc|dense(_h_to_4h|_4h_to_h)?"
    r"|query_key_value|wqkv|w[123o]"
)


@dataclass(frozen=True)
class EoraOptions:
    method: Annotated[one_of("eora"), option("How it repairs.")] = "eora"
    rank: Annotated[Count, option("Rank of the repair.")] = 64
    tikhonov: Annotated[Positive, option("How strongly it is damped.")] = 1e-4
    max_samples: int = 64
    max_seq_len: Annotated[Count, option("Longest row in tokens.")] = 1024
    calibration_data: str | Path | None = None

    def __post_init__(self) -> None:
        whole = all(
            type(c) is int and c > 0 for c in (self.rank, self.max_samples, self.max_seq_len)
        )
        damped = type(self.tikhonov) in (int, float) and self.tikhonov > 0
        if self.method != "eora" or not whole or not damped:
            raise ActuatorRefusal("Invalid EoRA arguments.", code="compat_conflict")


def _digest(path: Path) -> str:
    from actuator.actuators.export import inspect_artifact

    return inspect_artifact(path).digest


def verify_eora_binding(adapter_dir: str | Path, quantized_dir: str | Path) -> tuple[bool, str]:
    folder = Path(adapter_dir).expanduser()
    target = Path(quantized_dir).expanduser()
    receipt = _read_json_dict(folder / EORA_RECEIPT_FILE)
    if receipt is None:
        return False, f"Missing or unreadable {EORA_RECEIPT_FILE} in {folder}."
    recorded = receipt.get("quantized_digest")
    if not recorded or not target.exists():
        return False, f"Missing quantized_digest or target dir {target}."
    found = _digest(target)
    return (True, "ok") if found == recorded else (False, f"EoRA bound to {recorded}, got {found}.")


def _worker_python() -> tuple[Path | None, str]:
    from actuator.adapters.llmcompressor import python as llm_compressor

    if llm_compressor().is_file():
        return llm_compressor(), "vllm-export"
    needs = ("compressed_tensors", "torch", "transformers", "safetensors")
    return (
        (Path(sys.executable), "current")
        if all(map(importlib.util.find_spec, needs))
        else (None, "missing")
    )


def problems(step: Any) -> Iterator[CompatFinding]:
    merged = [made for before in step.before for made in before.leaves if made.kind == "merged"]
    first = step.asked.start
    if not (step.options.against or merged or (first and first.kind == "merged")):
        yield refuse(
            "eora_missing_reference_16bit",
            f"{step.named} compares the quantized model with the one it was made of, and nothing names that.",
            "Name the 16-bit model in `against`.",
        )


def unmatched(adapter: str, quantized: str) -> Iterator[CompatFinding]:
    known = (Path(adapter).expanduser() / EORA_RECEIPT_FILE).is_file()
    if known and Path(quantized).expanduser().exists():
        fits, why = verify_eora_binding(adapter, quantized)
        if not fits:
            yield refuse(
                "eora_digest_mismatch",
                f"The repair in `{adapter}` was made for another quantized model than "
                f"`{quantized}` ({why.rstrip('.')}).",
                "Make it again with `recover_eora` on this model.",
            )


def recover_eora(
    quantized: str | Path,
    *,
    against: str | Path,
    out: str | Path,
    export_anyway: bool = False,
    dry_run: bool = False,
    **options: Any,
) -> dict[str, Any]:
    """Solve the adapter that corrects ``quantized`` towards ``against``; returns its receipt."""
    from actuator.recipes.compat import check

    o = EoraOptions(**options)
    folder = Path(out).expanduser()
    opts = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in asdict(o).items()
        if k != "max_samples"
    }
    report = check(
        "recover_eora",
        model=inspect_model_traits(str(quantized), allow_hub=not dry_run),
        options=opts | {"against": str(against)},
        export_anyway=export_anyway,
    )
    report.raise_if_incompatible()
    python, where = _worker_python()
    rows = Path(o.calibration_data).expanduser() if o.calibration_data is not None else None
    asked = {**asdict(o), "calibration_data": str(rows) if rows else None}
    described = {"schema": EORA_SCHEMA, "dry_run": dry_run, **asked}
    if dry_run:
        lora = f"eora={shlex.quote(str(folder))}"
        return {
            **described,
            "quantized": str(quantized),
            "against": str(against),
            "out": str(folder),
            "worker_available": python is not None,
            "worker_source": where,
            "compatibility": report.to_dict(),
            "vllm_example": f"vllm serve {shlex.quote(str(quantized))} --enable-lora --lora-modules {lora}",
        }
    if folder.is_file() or (folder.is_dir() and any(folder.iterdir())):
        raise ActuatorRefusal(f"--out {folder} exists and is non-empty.", code="refused")
    if rows is None or not rows.is_file():
        raise ActuatorRefusal(
            "EoRA requires --calibration-data FILE.",
            code="calibration_data_missing",
            remedies=({"choose": "data"},),
        )
    if python is None:
        raise ActuatorRefusal(
            f"EoRA needs llm-compressor env ({installer_command('--with-llmcompressor')}).",
            code="export_tools_missing",
        )
    from actuator.actuators.quantize import resolve_model_source
    from actuator.adapters.loading import write_adapter_config
    from actuator.audit.evidence import write_with_digest

    model = resolve_model_source(quantized, export_anyway=export_anyway)
    original = resolve_model_source(against, export_anyway=export_anyway)
    folder.mkdir(parents=True, exist_ok=True)
    folder = folder.resolve()
    print(
        f"  recovering EoRA adapter (rank={o.rank}, tikhonov={o.tikhonov}) via {where}",
        file=sys.stderr,
        flush=True,
    )
    job = json.dumps(
        {
            **asked,
            "calibration_data": str(rows.resolve()),
            "quantized": str(model),
            "against": str(original),
            "out": str(folder),
        }
    )
    here = [str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, here))}
    code = subprocess.run([python, "-m", "actuator.compress.eora", job], env=env).returncode
    if code == _REFUSED:
        raise ActuatorRefusal("EoRA recovery refused model.", code="compat_conflict")
    if code != 0:
        raise ActuatorRefusal(f"EoRA worker exited {code}.", code="runtime_failed")
    solved = _read_json_dict(folder / _RESULT_FILE)
    (folder / _RESULT_FILE).unlink()
    write_adapter_config(folder, str(model), rank=o.rank, targets=solved["target_modules"])
    lora = f"eora={shlex.quote(str(folder))}"
    receipt = {
        **described,
        "calibration_data": str(rows.resolve()),
        "created_at": datetime.now(UTC).isoformat(),
        "quantized_path": str(model),
        "quantized_digest": _digest(model),
        "base_16bit_path": str(original),
        "base_16bit_digest": _digest(original),
        "adapter_path": str(folder),
        "adapter_digest": _digest(folder),
        "lora_alpha": o.rank,
        **solved,
        "vllm_example": f"vllm serve {shlex.quote(str(model))} --enable-lora --lora-modules {lora}",
        "receipt_path": str(folder / EORA_RECEIPT_FILE),
    }
    write_with_digest(
        folder / EORA_RECEIPT_FILE,
        (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return receipt


def _top_svd(matrix: Any, count: int) -> tuple[Any, Any, Any]:
    import torch

    if matrix.device.type != "cuda" or max(matrix.shape) <= _GRAM_SVD_FROM:
        left, size, right = torch.linalg.svd(matrix, full_matrices=False)
        return left[:, :count], size[:count], right[:count]
    tall = matrix.shape[0] > matrix.shape[1]
    wide = matrix.T if tall else matrix
    scale = torch.linalg.norm(wide)
    values, vectors = torch.linalg.eigh((wide / scale) @ (wide / scale).T)
    size = values[-count:].flip(0).clamp(min=0).sqrt() * scale
    left = vectors[:, -count:].flip(1)
    right = (left.T @ wide) / size.clamp(min=1e-30).unsqueeze(1)
    return (right.T, size, left.T) if tall else (left, size, right)


def _solve(delta: Any, gram: Any, o: EoraOptions, device: Any) -> tuple[Any, Any, float, float]:
    import torch

    dtype = torch.float32 if device.type == "cuda" and o.tikhonov >= 1e-6 else torch.float64
    delta, gram = (t.to(device, dtype) for t in (delta, gram))
    damping = o.tikhonov * torch.eye(len(gram), dtype=dtype, device=device)
    values, vectors = torch.linalg.eigh((gram + gram.T) / 2 + damping)
    root = values.clamp(min=max(o.tikhonov, 1e-12)).sqrt()
    weighted = (delta @ vectors) * root
    before = torch.linalg.norm(weighted).item()
    left, size, right = _top_svd(weighted, min(o.rank, *delta.shape))
    half = size.clamp(min=0).sqrt()
    missing = o.rank - len(size)
    b = torch.nn.functional.pad(left * half, (0, missing))
    a = torch.nn.functional.pad((half.unsqueeze(1) * right / root) @ vectors.T, (0, 0, 0, missing))
    after = math.sqrt(max(0.0, before**2 - size.square().sum().item()))
    return a.cpu(), b.cpu(), before, after


class _Solver:
    def __init__(self, quantized: dict[str, Any], o: EoraOptions, device: Any) -> None:
        self.quantized = quantized
        self.o = o
        self.device = device
        self.tensors: dict[str, Any] = {}
        self.errors: list[tuple[float, float]] = []

    def _add(self, grams: dict[str, Any], name: str, inputs: Any) -> None:
        import torch

        rows = inputs.detach().flatten(0, -2)
        kept = grams.get(name)
        try:
            place = kept if kept is not None else rows
            rows = rows.to(
                place.device, torch.float32 if place.device.type == "cuda" else torch.float64
            )
            grams[name] = rows.T @ rows if kept is None else kept.addmm_(rows.T, rows)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows = rows.to("cpu", torch.float64)
            grams[name] = rows.T @ rows + (0 if kept is None else kept.to("cpu", torch.float64))

    def recover(self, prefix: str, block: Any, run: Callable[[], None]) -> None:
        import torch

        layers = {
            f"{prefix}{name}": m
            for name, m in block.named_modules()
            if isinstance(m, torch.nn.Linear)
            and getattr(self.quantized.get(f"{prefix}{name}"), "shape", None) == m.weight.shape
        }
        grams: dict[str, Any] = {}
        tokens = dict.fromkeys(layers, 0)

        def watch(name: str) -> Callable[..., None]:
            def hook(_module: Any, args: tuple[Any, ...]) -> None:
                self._add(grams, name, args[0])
                tokens[name] += args[0].shape[:-1].numel()

            return hook

        hooks = [m.register_forward_pre_hook(watch(n)) for n, m in layers.items()]
        if layers:
            with torch.no_grad():
                run()
        for hook in hooks:
            hook.remove()
        for name, gram in grams.items():
            weight = layers[name].weight.detach()
            delta = weight.to("cpu", torch.float32) - self.quantized.pop(name).to(torch.float32)
            if not (delta.isfinite().all() and gram.isfinite().all()):
                raise ActuatorRefusal(f"{name} has NaN or infinite weights or inputs.")
            if delta.any():
                gram.div_(tokens[name])
                solved = None
                if self.device.type == "cuda" and delta.shape[1] <= _GPU_LIMIT:
                    with contextlib.suppress(torch.cuda.OutOfMemoryError):
                        solved = _solve(delta, gram, self.o, self.device)
                    if solved is None:
                        torch.cuda.empty_cache()
                a, b, before, after = solved or _solve(delta, gram, self.o, torch.device("cpu"))
                saved = torch.float16 if weight.dtype == torch.float16 else torch.bfloat16
                self.tensors[f"base_model.model.{name}.lora_A.weight"] = a.to(saved).contiguous()
                self.tensors[f"base_model.model.{name}.lora_B.weight"] = b.to(saved).contiguous()
                self.errors.append((before, after))


def _to(value: Any, device: Any) -> Any:
    if hasattr(value, "to") and hasattr(value, "dtype"):
        return value.to(device)
    if isinstance(value, (tuple, list)):
        return type(value)(_to(item, device) for item in value)
    if isinstance(value, Mapping):
        return {key: _to(item, device) for key, item in value.items()}
    return value


class _Caught(Exception):
    pass


def _recover_by_layer(solver: _Solver, model: Any, batches: Sequence[Any]) -> None:
    import torch

    from actuator.modeling.probes import primary_layer_stack

    path, layers = primary_layer_stack(model) or ("", [])
    inputs: list[tuple[Any, Any]] = []
    if layers:

        def catch(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            inputs.append(_to((args, kwargs), "cpu"))
            raise _Caught

        hook = layers[0].register_forward_pre_hook(catch, with_kwargs=True)
        for batch in batches:
            with torch.no_grad(), contextlib.suppress(_Caught):
                model(**batch, use_cache=False)
        hook.remove()
    for index, layer in enumerate(layers):
        layer.to(solver.device)

        def step(layer: Any = layer) -> None:
            for i, (args, kwargs) in enumerate(inputs):
                out = layer(*_to(args, solver.device), **_to(kwargs, solver.device))
                hidden = out[0] if isinstance(out, tuple) else out
                inputs[i] = ((hidden.cpu(), *args[1:]), kwargs)

        solver.recover(f"{path}.{index}.", layer, step)
        layer.to("cpu")
        gc.collect()
        if solver.device.type == "cuda":
            torch.cuda.empty_cache()
    solver.recover("", model, lambda: [model(**b, use_cache=False) for b in batches])


def _quantized_weights(folder: str) -> dict[str, Any]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, CompressedTensorsConfig

    stored = getattr(AutoConfig.from_pretrained(folder), "quantization_config", None) or {}
    method = stored.get("quant_method") if isinstance(stored, dict) else stored.quant_method
    unpacked = (
        {"quantization_config": CompressedTensorsConfig(run_compressed=False)}
        if method == "compressed-tensors"
        else {}
    )
    model = AutoModelForCausalLM.from_pretrained(folder, dtype="auto", device_map="cpu", **unpacked)
    if any(re.search(r"(^|\.)experts\.|sparse_?moe", n.lower()) for n, _ in model.named_modules()):
        raise ActuatorRefusal("EoRA refuses Mixture-of-Experts models.")
    return {
        n: m.weight.detach()
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and m.weight.is_floating_point()
        and _PROJECTIONS.fullmatch(n.rpartition(".")[2])
    }


def _work(quantized: str, against: str, out: str, o: EoraOptions) -> int:
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from actuator.actuators._calibration import read_corpus_texts

    texts = read_corpus_texts(o.calibration_data, max_rows=o.max_samples, fallback_to_anchors=False)
    weights = _quantized_weights(quantized) if texts else {}
    if not weights:
        return _REFUSED
    gc.collect()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(against)
    batches = [
        tokenizer(t, return_tensors="pt", truncation=True, max_length=o.max_seq_len) for t in texts
    ]
    model = AutoModelForCausalLM.from_pretrained(against, dtype=dtype, device_map="cpu").eval()
    solver = _Solver(weights, o, device)
    _recover_by_layer(solver, model, [b for b in batches if b["input_ids"].numel()])
    if not solver.tensors:
        return _REFUSED
    folder = Path(out)
    save_file(solver.tensors, folder / "adapter_model.safetensors")
    count = len(solver.errors)
    result = {
        "calibration_samples_used": len(texts),
        "target_modules": sorted({k.split(".")[-3] for k in solver.tensors}),
        "layers_recovered": count,
        "mean_fro_before": sum(b for b, _ in solver.errors) / count,
        "mean_fro_after": sum(a for _, a in solver.errors) / count,
        "mean_error_reduction": sum(1.0 - a / b for b, a in solver.errors) / count,
    }
    atomic_write_json(folder / _RESULT_FILE, result, sort_keys=True)
    return 0


if __name__ == "__main__":
    asked = json.loads(sys.argv[1])
    models = {name: asked.pop(name) for name in ("quantized", "against", "out")}
    try:
        code = _work(**models, o=EoraOptions(**asked))
    except ActuatorRefusal as exc:
        print(exc, file=sys.stderr)
        code = _REFUSED
    raise SystemExit(code)

"""Training-free clean-room EoRA quantization recovery adapter (Apache-2.0).

Streams decoder layers one at a time onto GPU so >= 8B models recover comfortably within
24 GB VRAM: keeps dequantized reference weights on CPU in native dtype, captures layer-0
inputs on CPU, runs one transformer layer at a time on GPU to accumulate CPU float64 input
Gram matrices, immediately solves per-layer eigenspace SVD (with CUDA OOM -> CPU float64
fallback), pops processed layer tensors, and empties CUDA cache between layers.

Pure stdlib at import time: ``torch``, ``transformers``, ``compressed_tensors``, and
``safetensors`` load lazily inside the worker only.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.io.atomic import atomic_write_json

__all__ = [
    "DENSE_LORA_QUANT_PROJECTIONS",
    "EORA_RECEIPT_FILE",
    "EORA_SCHEMA",
    "EoRAResult",
    "recover_eora",
    "verify_eora_binding",
]

EORA_SCHEMA = "actuator.eora/v1"
EORA_RECEIPT_FILE = "eora_receipt.json"
REFUSED_EXIT = 2
_RECOVER_OPTS = frozenset({"max_samples", "max_seq_len", "export_anyway", "dry_run"})
_MAX_GPU_EIGH_DIM = 16384

DENSE_LORA_QUANT_PROJECTIONS: frozenset[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "qkv_proj",
        "gate_up_proj",
        "fc1",
        "fc2",
        "c_attn",
        "c_proj",
        "c_fc",
        "out_proj",
        "dense",
        "dense_h_to_4h",
        "dense_4h_to_h",
        "query_key_value",
        "wqkv",
        "w1",
        "w2",
        "w3",
        "wo",
    }
)
_MOE_MODULE_MARKERS: tuple[str, ...] = (
    "fusedmoe",
    "sparsemoe",
    "moeexpert",
    "mixtralsparsemoe",
    "qwen2moesparse",
    "qwen3moesparse",
    "deepseekmoe",
)
_MOE_PATH_MARKERS: tuple[str, ...] = (
    ".experts.",
    ".block_sparse_moe.",
    ".moe.experts",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
)


@dataclass(frozen=True)
class EoRAResult:
    """Summary returned by :func:`recover_eora`."""

    adapter_dir: Path
    receipt_path: Path
    quantized_path: str
    quantized_digest: str | None
    base_16bit_path: str
    rank: int
    tikhonov: float
    layers_recovered: int
    target_modules: tuple[str, ...]
    mean_error_reduction: float
    vllm_example: str


def _top_svd(
    projected: Any, r_eff: int, *, fro_before: float, use_gram: bool
) -> tuple[Any, Any, Any]:
    import torch

    if not use_gram or fro_before <= 0.0:
        u, s, vh = torch.linalg.svd(projected, full_matrices=False)
        return u[:, :r_eff], torch.clamp(s[:r_eff], min=0.0), vh[:r_eff, :]
    d_out = int(projected.shape[0])
    d_in = int(projected.shape[1])
    p_norm = projected / fro_before
    m = (p_norm @ p_norm.T) if d_out <= d_in else (p_norm.T @ p_norm)
    ev, evecs = torch.linalg.eigh(0.5 * (m + m.T))
    s_r = torch.sqrt(torch.clamp(ev[-r_eff:].flip(0), min=0.0)) * fro_before
    vecs = evecs[:, -r_eff:].flip(1)
    safe_s = torch.clamp(s_r, min=1e-30)
    if d_out <= d_in:
        vh_r = torch.where(
            (s_r > 1e-30).unsqueeze(1),
            (vecs.T @ projected) / safe_s.unsqueeze(1),
            torch.zeros((r_eff, d_in), dtype=projected.dtype, device=projected.device),
        )
        return vecs, s_r, vh_r
    u_r = torch.where(
        (s_r > 1e-30).unsqueeze(0),
        (projected @ vecs) / safe_s.unsqueeze(0),
        torch.zeros((d_out, r_eff), dtype=projected.dtype, device=projected.device),
    )
    return u_r, s_r, vecs.T


def _solve_eora_on_device(
    delta_w: Any, gram: Any, *, rank: int, tikhonov: float, device: Any
) -> dict[str, Any]:
    import torch

    lam = float(tikhonov)
    solve_dtype = (
        torch.float32 if (getattr(device, "type", "") == "cuda" and lam >= 1e-6) else torch.float64
    )
    dw = delta_w.to(device=device, dtype=solve_dtype)
    g = gram.to(device=device, dtype=solve_dtype)
    d_out = int(dw.shape[0])
    d_in = int(dw.shape[1])
    eigvals, eigvecs = torch.linalg.eigh(
        0.5 * (g + g.T) + lam * torch.eye(d_in, dtype=solve_dtype, device=device)
    )
    eigvals = torch.clamp(eigvals, min=max(lam, 1e-12))
    projected = (dw @ eigvecs) * torch.sqrt(eigvals).unsqueeze(0)
    fro_before = float(torch.linalg.norm(projected, ord="fro").item())
    r_eff = min(rank, d_out, d_in)
    u_r, s_r, vh_r = _top_svd(
        projected,
        r_eff,
        fro_before=fro_before,
        use_gram=getattr(device, "type", "") == "cuda" and max(d_out, d_in) > 2048,
    )
    sqrt_s = torch.sqrt(s_r)
    b_eff = u_r * sqrt_s.unsqueeze(0)
    a_eff = ((sqrt_s.unsqueeze(1) * vh_r) * torch.rsqrt(eigvals).unsqueeze(0)) @ eigvecs.T
    if r_eff < rank:
        b_full = torch.cat(
            [b_eff, torch.zeros((d_out, rank - r_eff), dtype=solve_dtype, device=device)], dim=1
        )
        a_full = torch.cat(
            [a_eff, torch.zeros((rank - r_eff, d_in), dtype=solve_dtype, device=device)], dim=0
        )
    else:
        b_full = b_eff
        a_full = a_eff
    fro_after = math.sqrt(max(0.0, fro_before * fro_before - float(torch.sum(s_r * s_r).item())))
    return {
        "lora_B": b_full.cpu(),
        "lora_A": a_full.cpu(),
        "effective_rank": r_eff,
        "fro_before": fro_before,
        "fro_after": fro_after,
        "error_reduction": (1.0 - fro_after / fro_before) if fro_before > 0.0 else 0.0,
    }


def _compute_eora_factors_torch(
    delta_w: Any, gram: Any, *, rank: int, tikhonov: float = 1e-4, device: Any = None
) -> dict[str, Any]:
    """Compute exact EoRA low-rank factors ``(B, A)`` in float64 with CUDA OOM -> CPU fallback."""
    import torch

    d_in = int(delta_w.shape[1])
    use_cuda = (
        device is not None and getattr(device, "type", "") == "cuda" and d_in <= _MAX_GPU_EIGH_DIM
    )
    if use_cuda:
        try:
            res = _solve_eora_on_device(delta_w, gram, rank=rank, tikhonov=tikhonov, device=device)
            torch.cuda.empty_cache()
            return res
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    return _solve_eora_on_device(
        delta_w, gram, rank=rank, tikhonov=tikhonov, device=torch.device("cpu")
    )


def _digest_artifact_dir(path: Path) -> str | None:
    if not path.exists():
        return None
    if path.is_file():
        from actuator.audit.evidence import digest_file

        return digest_file(path)
    from actuator.actuators.export import inspect_artifact

    return inspect_artifact(path).digest


def verify_eora_binding(adapter_dir: str | Path, quantized_dir: str | Path) -> tuple[bool, str]:
    """Verify an EoRA adapter receipt still matches ``quantized_dir``'s SHA-256 digest."""
    adp = Path(adapter_dir).expanduser()
    q_dir = Path(quantized_dir).expanduser()
    receipt_path = adp / EORA_RECEIPT_FILE
    if not receipt_path.is_file():
        return False, f"Missing {EORA_RECEIPT_FILE} in {adp}; cannot verify EoRA artifact binding."
    try:
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"Could not read {receipt_path}: {exc}."
    recorded = doc.get("quantized_digest") if isinstance(doc, Mapping) else None
    if not isinstance(recorded, str) or not recorded:
        return False, f"{receipt_path} records no quantized_digest."
    if not q_dir.exists():
        return False, f"Quantized target directory does not exist: {q_dir}."
    current = _digest_artifact_dir(q_dir)
    if current != recorded:
        return (
            False,
            (
                f"EoRA adapter in {adp} is bound to quantized digest {recorded}, but {q_dir} "
                f"now has digest {current}."
            ),
        )
    return True, "ok"


def _worker_subprocess_env() -> dict[str, str]:
    pkg_root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != pkg_root]
    env["PYTHONPATH"] = os.pathsep.join([pkg_root, *existing])
    return env


def _resolve_worker_python() -> tuple[Path | None, str]:
    from actuator.adapters.llmcompressor import python as vllm_export_python

    isolated = vllm_export_python()
    if isolated.is_file():
        return isolated, "vllm-export"
    if all(
        importlib.util.find_spec(m) is not None
        for m in ("compressed_tensors", "torch", "transformers", "safetensors")
    ):
        return Path(sys.executable), "current"
    return None, "missing"


def _build_vllm_example(quantized: str | Path, adapter_dir: str | Path) -> str:
    return (
        f"vllm serve {shlex.quote(str(quantized))} --enable-lora --lora-modules eora="
        f"{shlex.quote(str(adapter_dir))}"
    )


def _is_moe_module(name: str, module: Any) -> bool:
    return any(m in f".{name.lower()}." for m in _MOE_PATH_MARKERS) or any(
        m in type(module).__name__.lower() for m in _MOE_MODULE_MARKERS
    )


def _is_dense_target_linear(name: str, module: Any, linear_cls: type[Any]) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    return (
        isinstance(module, linear_cls)
        and leaf not in ("lm_head", "embed_tokens", "wte", "score", "classifier")
        and leaf in DENSE_LORA_QUANT_PROJECTIONS
    )


def _decompress_quantized_model(model: Any) -> Any:
    import torch

    has_dense = any(
        n
        and n.rsplit(".", 1)[-1] in DENSE_LORA_QUANT_PROJECTIONS
        and isinstance(w := getattr(m, "weight", None), torch.Tensor)
        and w.ndim == 2
        and w.is_floating_point()
        for n, m in model.named_modules()
    )
    has_comp = any(
        hasattr(m, "weight_packed")
        or (
            isinstance(
                st := getattr(
                    getattr(m, "quantization_status", None),
                    "value",
                    getattr(m, "quantization_status", None),
                ),
                str,
            )
            and st.lower() == "compressed"
        )
        for _, m in model.named_modules()
    )
    if not has_comp and has_dense:
        return model
    try:
        from compressed_tensors.compressors import ModelCompressor
    except ImportError as exc:
        if has_dense:
            return model
        raise RuntimeError(
            f"compressed_tensors.compressors.ModelCompressor unavailable: {exc}"
        ) from exc
    compressor: Any = None
    try:
        compressor = ModelCompressor.from_pretrained_model(model)
    except (RuntimeError, ValueError, TypeError, AttributeError):
        compressor = None
    if compressor is None or (
        getattr(compressor, "quantization_config", None) is None
        and getattr(compressor, "transform_config", None) is None
    ):
        qcfg = getattr(getattr(model, "config", None), "quantization_config", None)
        if qcfg is not None and hasattr(ModelCompressor, "from_compression_config"):
            try:
                from transformers import CompressedTensorsConfig

                ct = (
                    qcfg
                    if isinstance(qcfg, CompressedTensorsConfig)
                    else (
                        CompressedTensorsConfig(**qcfg.to_dict())
                        if hasattr(qcfg, "to_dict")
                        else None
                    )
                )
                compressor = (
                    ModelCompressor.from_compression_config(ct)
                    if isinstance(ct, CompressedTensorsConfig)
                    else None
                )
            except (ImportError, TypeError, ValueError, RuntimeError):
                compressor = None
    if compressor is not None:
        compressor.decompress_model(model)
        return model
    if has_dense:
        return model
    raise RuntimeError(
        "Could not construct compressed_tensors.compressors.ModelCompressor to decompress weights."
    )


def _validate_recover_args(
    method: str, rank: int, tikhonov: float, max_samples: int, max_seq_len: int
) -> str:
    from actuator.errors import ActuatorRefusal

    norm = str(method or "eora").strip().lower()
    if norm != "eora":
        raise ActuatorRefusal(
            (
                f"Unsupported recovery method {method!r}; supported method is 'eora'. Nothing "
                "was written."
            ),
            code="compat_conflict",
            facts={"method": method},
        )
    for flag, val in (
        ("--rank", rank),
        ("--max-samples", max_samples),
        ("--max-seq-len", max_seq_len),
    ):
        if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
            raise ActuatorRefusal(
                f"{flag} must be a positive integer, got {val!r}. Nothing was written.",
                code="compat_conflict",
            )
    if not isinstance(tikhonov, (int, float)) or isinstance(tikhonov, bool) or tikhonov <= 0:
        raise ActuatorRefusal(
            f"--tikhonov must be a positive float, got {tikhonov!r}. Nothing was written.",
            code="compat_conflict",
        )
    return norm


def recover_eora(
    quantized: str | Path,
    *,
    against: str | Path,
    out: str | Path,
    method: str = "eora",
    rank: int = 64,
    tikhonov: float = 1e-4,
    calibration_data: str | Path | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Build a training-free EoRA recovery LoRA adapter for a dense ``compressed-tensors`` model."""
    bad = sorted(set(options) - _RECOVER_OPTS)
    if bad:
        raise TypeError(f"recover_eora() got unexpected keyword argument(s): {', '.join(bad)}")
    from actuator.actuators import quantize
    from actuator.audit.evidence import write_with_digest
    from actuator.errors import ActuatorRefusal, installer_command
    from actuator.recipes import compat

    max_samples = int(options.get("max_samples", 64))
    max_seq_len = int(options.get("max_seq_len", 1024))
    export_anyway = bool(options.get("export_anyway", False))
    dry_run = bool(options.get("dry_run", False))
    norm_method = _validate_recover_args(method, rank, tikhonov, max_samples, max_seq_len)

    q_str = str(quantized)
    ref_str = str(against)
    out_path = Path(out).expanduser()
    cal_str = str(calibration_data) if calibration_data is not None else None
    q_traits = compat.inspect_model_traits(q_str, allow_hub=not dry_run)
    ref_traits = compat.inspect_model_traits(ref_str, allow_hub=not dry_run)
    if ref_traits.artifact_kind != "hf-16bit":
        raise ActuatorRefusal(
            (
                f"--against {ref_str!r} must be a 16-bit Hugging Face model directory, not "
                f"{ref_traits.artifact_kind!r}. Nothing was written."
            ),
            code="compat_conflict",
            facts={"against": ref_str, "artifact_kind": ref_traits.artifact_kind},
        )
    report = compat.validate_block(
        "recover-eora",
        q_traits,
        options={
            "method": norm_method,
            "rank": rank,
            "tikhonov": float(tikhonov),
            "against": ref_str,
            "calibration_data": cal_str,
        },
        has_reference_16bit=True,
        calibration_data=cal_str,
        export_anyway=export_anyway,
    )
    report.raise_if_incompatible()

    worker_py, worker_src = _resolve_worker_python()
    if dry_run:
        return {
            "schema": EORA_SCHEMA,
            "dry_run": dry_run,
            "method": norm_method,
            "quantized": q_str,
            "against": ref_str,
            "out": str(out_path),
            "rank": rank,
            "tikhonov": float(tikhonov),
            "max_samples": max_samples,
            "max_seq_len": max_seq_len,
            "calibration_data": cal_str,
            "worker_available": worker_py is not None,
            "worker_source": worker_src,
            "compatibility": report.as_dict(),
            "vllm_example": _build_vllm_example(q_str, out_path),
        }
    if out_path.exists() and (not out_path.is_dir() or any(out_path.iterdir())):
        raise ActuatorRefusal(
            f"--out {out_path} already exists and is not an empty directory. Nothing was written.",
            code="refused",
            facts={"out": str(out_path)},
        )
    if cal_str is None or not (cal_path := Path(cal_str).expanduser()).is_file():
        raise ActuatorRefusal(
            "EoRA recovery requires an existing --calibration-data FILE. Nothing was written.",
            code="calibration_data_missing",
            facts={"block": "recover-eora"},
            remedies=({"choose": "data"},),
        )
    if worker_py is None:
        from actuator.adapters.llmcompressor import python as vllm_export_python

        raise ActuatorRefusal(
            (
                "EoRA recovery requires compressed-tensors, torch, transformers, and "
                f"safetensors ({vllm_export_python()}). Install with "
                f"{installer_command('--with-llmcompressor')}. Nothing was written."
            ),
            code="export_tools_missing",
            facts={"tool": "llm-compressor"},
            remedies=(
                {"addon": "vllm-export"},
                {"command": installer_command("--with-llmcompressor")},
            ),
        )

    q_res = quantize.resolve_model_source(q_str, export_anyway=export_anyway)
    ref_res = quantize.resolve_model_source(ref_str, export_anyway=export_anyway)
    out_path.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(worker_py),
        "-m",
        "actuator.compress.eora",
        "--worker",
        "--quantized",
        str(q_res),
        "--against",
        str(ref_res),
        "--calibration-data",
        str(cal_path.resolve()),
        "--out",
        str(out_path.resolve()),
        "--rank",
        str(rank),
        "--tikhonov",
        str(float(tikhonov)),
        "--max-samples",
        str(max_samples),
        "--max-seq-len",
        str(max_seq_len),
    ]
    print(
        f"  recovering EoRA adapter (rank={rank}, tikhonov={tikhonov}) via {worker_src} env",
        file=sys.stderr,
        flush=True,
    )
    proc = subprocess.run(cmd, env=_worker_subprocess_env(), check=False)
    if proc.returncode:
        raise ActuatorRefusal(
            "EoRA recovery refused the model (see diagnostic output above). Nothing was written."
            if proc.returncode == REFUSED_EXIT
            else f"EoRA recovery worker exited {proc.returncode}.",
            code="compat_conflict" if proc.returncode == REFUSED_EXIT else "runtime_failed",
            facts={"quantized": str(q_res), "against": str(ref_res)}
            if proc.returncode == REFUSED_EXIT
            else {"returncode": proc.returncode, "worker": str(worker_py)},
        )
    for path in (out_path / "adapter_config.json", out_path / "adapter_model.safetensors"):
        if not path.is_file():
            raise ActuatorRefusal(
                f"EoRA worker finished without writing PEFT adapter files in {out_path}.",
                code="runtime_failed",
            )
    worker_meta: dict[str, Any] = {}
    mp = out_path / ".eora_worker_meta.json"
    if mp.is_file():
        try:
            loaded = json.loads(mp.read_text(encoding="utf-8"))
            worker_meta = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            pass
        mp.unlink(missing_ok=True)
    receipt: dict[str, Any] = {
        "schema": EORA_SCHEMA,
        "dry_run": False,
        "method": norm_method,
        "created_at": datetime.now(UTC).isoformat(),
        "quantized_path": str(q_res),
        "quantized_digest": _digest_artifact_dir(q_res),
        "base_16bit_path": str(ref_res),
        "base_16bit_digest": _digest_artifact_dir(ref_res),
        "adapter_path": str(out_path.resolve()),
        "adapter_digest": _digest_artifact_dir(out_path),
        "rank": rank,
        "lora_alpha": rank,
        "tikhonov": float(tikhonov),
        "max_samples": max_samples,
        "max_seq_len": max_seq_len,
        "calibration_data": str(cal_path.resolve()),
        "calibration_samples_used": int(worker_meta.get("calibration_samples_used", 0)),
        "target_modules": list(worker_meta.get("target_modules") or ()),
        "layers_recovered": int(worker_meta.get("layers_recovered", 0)),
        "mean_fro_before": worker_meta.get("mean_fro_before"),
        "mean_fro_after": worker_meta.get("mean_fro_after"),
        "mean_error_reduction": worker_meta.get("mean_error_reduction"),
        "vllm_example": _build_vllm_example(q_res, out_path.resolve()),
        "receipt_path": str((out_path / EORA_RECEIPT_FILE).resolve()),
    }
    write_with_digest(
        out_path / EORA_RECEIPT_FILE,
        (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return receipt


def _move_tree(obj: Any, device: Any) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, (tuple, list)):
        return type(obj)(_move_tree(x, device) for x in obj)
    return {k: _move_tree(v, device) for k, v in obj.items()} if isinstance(obj, dict) else obj


def _find_decoder_layers(model: Any) -> tuple[str, Any] | None:
    import torch.nn as nn

    for path in (
        "model.layers",
        "language_model.model.layers",
        "transformer.h",
        "model.decoder.layers",
        "gpt_neox.layers",
        "layers",
    ):
        cur = model
        for part in path.split("."):
            cur = getattr(cur, part, None)
            if cur is None:
                break
        if isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return path, cur
    return None


def _accumulate_gram(grams: dict[str, Any], counts: dict[str, int], name: str, x: Any) -> None:
    import torch

    if x.ndim < 2:
        return
    x2d = x.detach().reshape(-1, x.shape[-1])
    try:
        if name in grams:
            tgt = grams[name]
            x_t = x2d.to(device=tgt.device, dtype=tgt.dtype)
            tgt.addmm_(x_t.T, x_t)
        else:
            x_t = x2d.to(dtype=torch.float32 if x2d.device.type == "cuda" else torch.float64)
            grams[name] = x_t.T @ x_t
        del x_t
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        x_cpu = x2d.to(device="cpu", dtype=torch.float64)
        tgt = grams[name].to(device="cpu", dtype=torch.float64) if name in grams else None
        grams[name] = tgt.addmm_(x_cpu.T, x_cpu) if tgt is not None else (x_cpu.T @ x_cpu)
        del x_cpu
    counts[name] = counts.get(name, 0) + int(x2d.shape[0])


def _solve_layer_modules(
    layer_mods: Mapping[str, Any],
    dequant_weights: dict[str, Any],
    grams: dict[str, Any],
    counts: dict[str, int],
    *,
    rank: int,
    tikhonov: float,
    device: Any,
    stats: dict[str, Any],
) -> None:
    import torch

    for mod_name, mod in layer_mods.items():
        n_tok = counts.pop(mod_name, 0)
        gram_sum = grams.pop(mod_name, None)
        w_q = dequant_weights.pop(mod_name, None)
        if n_tok <= 0 or gram_sum is None or w_q is None:
            continue
        delta_w = mod.weight.detach().to(device="cpu", dtype=torch.float32) - w_q.to(
            dtype=torch.float32
        )
        del w_q
        if float(torch.linalg.norm(delta_w).item()) == 0.0:
            del delta_w, gram_sum
            continue
        gram_sum.div_(float(n_tok))
        solved = _compute_eora_factors_torch(
            delta_w, gram_sum, rank=rank, tikhonov=tikhonov, device=device
        )
        save_dtype = torch.float16 if mod.weight.dtype == torch.float16 else torch.bfloat16
        stats["tensors"][f"base_model.model.{mod_name}.lora_A.weight"] = (
            solved["lora_A"].to(dtype=save_dtype).contiguous().cpu()
        )
        stats["tensors"][f"base_model.model.{mod_name}.lora_B.weight"] = (
            solved["lora_B"].to(dtype=save_dtype).contiguous().cpu()
        )
        stats["leaves"].add(mod_name.rsplit(".", 1)[-1])
        stats["fro_before"].append(float(solved["fro_before"]))
        stats["fro_after"].append(float(solved["fro_after"]))
        stats["reductions"].append(float(solved["error_reduction"]))
        del delta_w, gram_sum, solved


def _stream_decoder_layers_eora(
    ref_model: Any,
    layers_prefix: str,
    layers: Any,
    encoded_batches: list[dict[str, Any]],
    dequant_weights: dict[str, Any],
    *,
    device: Any,
    rank: int,
    tikhonov: float,
    stats: dict[str, Any],
) -> bool:
    import torch
    import torch.nn as nn

    captured: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []

    class _Caught(Exception):
        pass

    class _Catcher(nn.Module):
        def __init__(self, wrapped: nn.Module) -> None:
            super().__init__()
            self.wrapped = wrapped

        def forward(self, hidden: Any, *args: Any, **kwargs: Any) -> Any:
            captured.append(
                (hidden.detach().cpu(), _move_tree(args, "cpu"), _move_tree(kwargs, "cpu"))
            )
            raise _Caught()

        def __getattr__(self, name: str) -> Any:
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.wrapped, name)

    orig_first = layers[0]
    layers[0] = _Catcher(orig_first)
    caught_n = 0
    try:
        with torch.no_grad():
            for batch in encoded_batches:
                try:
                    ref_model(**batch, use_cache=False)
                except _Caught:
                    caught_n += 1
    finally:
        layers[0] = orig_first

    if caught_n != len(encoded_batches) or len(captured) != len(encoded_batches):
        return False

    for idx, layer in enumerate(layers):
        prefix = f"{layers_prefix}.{idx}."
        layer_mods = {
            f"{prefix}{sub}": m
            for sub, m in layer.named_modules()
            if sub
            and isinstance(m, nn.Linear)
            and f"{prefix}{sub}" in dequant_weights
            and tuple(m.weight.shape) == tuple(dequant_weights[f"{prefix}{sub}"].shape)
        }
        grams: dict[str, Any] = {}
        counts: dict[str, int] = {}
        hooks: list[Any] = []
        layer.to(device)
        try:
            for full_name, mod in layer_mods.items():
                hooks.append(
                    mod.register_forward_pre_hook(
                        lambda _m, inp, _n=full_name: (
                            _accumulate_gram(grams, counts, _n, inp[0])
                            if (inp and isinstance(inp[0], torch.Tensor))
                            else None
                        )
                    )
                )
            with torch.no_grad():
                for s_i, (h_cpu, a_cpu, kw_cpu) in enumerate(captured):
                    h_dev = h_cpu.to(device)
                    a_dev = _move_tree(a_cpu, device)
                    kw_dev = _move_tree(kw_cpu, device)
                    out = layer(h_dev, *a_dev, **kw_dev)
                    next_h = (out[0] if isinstance(out, tuple) else out).detach().cpu()
                    captured[s_i] = (next_h, a_cpu, kw_cpu)
                    del h_dev, a_dev, kw_dev, out
        finally:
            for h in hooks:
                h.remove()
            layer.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()

        _solve_layer_modules(
            layer_mods,
            dequant_weights,
            grams,
            counts,
            rank=rank,
            tikhonov=tikhonov,
            device=device,
            stats=stats,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return True


def _stream_modulewise_eora(
    ref_model: Any,
    encoded_batches: list[dict[str, Any]],
    dequant_weights: dict[str, Any],
    *,
    device: Any,
    rank: int,
    tikhonov: float,
    stats: dict[str, Any],
) -> None:
    import torch
    import torch.nn as nn

    matched = {
        n: m
        for n, m in ref_model.named_modules()
        if n in dequant_weights
        and isinstance(m, nn.Linear)
        and tuple(m.weight.shape) == tuple(dequant_weights[n].shape)
    }
    grams: dict[str, Any] = {}
    counts: dict[str, int] = {}
    hooks = [
        m.register_forward_pre_hook(
            lambda _m, inp, _n=n: (
                _accumulate_gram(grams, counts, _n, inp[0])
                if (inp and isinstance(inp[0], torch.Tensor))
                else None
            )
        )
        for n, m in matched.items()
    ]
    try:
        with torch.no_grad():
            for batch in encoded_batches:
                ref_model(**batch, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    _solve_layer_modules(
        matched,
        dequant_weights,
        grams,
        counts,
        rank=rank,
        tikhonov=tikhonov,
        device=device,
        stats=stats,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _run_worker(argv: Sequence[str]) -> int:
    """Subprocess worker executing inside ``vllm-export`` with layerwise GPU streaming."""
    parser = argparse.ArgumentParser(prog="actuator.compress.eora")
    parser.add_argument("--worker", action="store_true", required=True)
    for req in ("--quantized", "--against", "--calibration-data", "--out"):
        parser.add_argument(req, required=True)
    for flag, typ, default in (
        ("--rank", int, 64),
        ("--tikhonov", float, 1e-4),
        ("--max-samples", int, 64),
        ("--max-seq-len", int, 1024),
    ):
        parser.add_argument(flag, type=typ, default=default)
    ns = parser.parse_args(argv)

    import torch
    import torch.nn as nn
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from actuator.actuators._calibration import read_corpus_texts

    q_path = Path(ns.quantized)
    ref_path = Path(ns.against)
    out_dir = Path(ns.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    texts = read_corpus_texts(
        Path(ns.calibration_data), max_rows=ns.max_samples, fallback_to_anchors=False
    )
    if not texts:
        print(
            f"EoRA calibration file {ns.calibration_data} produced zero non-empty text samples.",
            file=sys.stderr,
        )
        return REFUSED_EXIT

    # 1. Load & decompress quantized model on CPU, keeping native dtype.
    q_model = AutoModelForCausalLM.from_pretrained(
        str(q_path), dtype="auto", device_map="cpu", low_cpu_mem_usage=True
    )
    for mod_name, mod in q_model.named_modules():
        if mod_name and _is_moe_module(mod_name, mod):
            print(
                f"EoRA refuses Mixture-of-Experts module {mod_name!r} ({type(mod).__name__}).",
                file=sys.stderr,
            )
            return REFUSED_EXIT
    _decompress_quantized_model(q_model)
    dequant_weights = {
        n: m.weight.detach().cpu()
        for n, m in q_model.named_modules()
        if n
        and _is_dense_target_linear(n, m, nn.Linear)
        and isinstance(getattr(m, "weight", None), torch.Tensor)
        and m.weight.ndim == 2
    }
    if not (dequant_weights):
        print(
            f"No eligible dense linear projections found in quantized checkpoint {q_path}.",
            file=sys.stderr,
        )
        return REFUSED_EXIT
    del q_model
    gc.collect()
    # 2. Load 16-bit reference on CPU and stream 1 decoder layer at a time through GPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(ref_path))
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded_batches = [
        enc
        for text in texts
        if int(
            (
                enc := tokenizer(
                    text, return_tensors="pt", truncation=True, max_length=ns.max_seq_len
                )
            )["input_ids"].shape[-1]
        )
        > 0
    ]
    ref_model = AutoModelForCausalLM.from_pretrained(
        str(ref_path),
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    ref_model.eval()
    if not any(
        n in dequant_weights
        and isinstance(m, nn.Linear)
        and tuple(m.weight.shape) == tuple(dequant_weights[n].shape)
        for n, m in ref_model.named_modules()
    ):
        print(
            f"Zero dense linear layer names/shapes matched between {q_path} and {ref_path}.",
            file=sys.stderr,
        )
        return REFUSED_EXIT

    stats: dict[str, Any] = {
        "tensors": {},
        "leaves": set(),
        "fro_before": [],
        "fro_after": [],
        "reductions": [],
    }
    found_layers = _find_decoder_layers(ref_model)
    streamed = found_layers is not None and _stream_decoder_layers_eora(
        ref_model,
        found_layers[0],
        found_layers[1],
        encoded_batches,
        dequant_weights,
        device=device,
        rank=ns.rank,
        tikhonov=ns.tikhonov,
        stats=stats,
    )
    if not streamed or dequant_weights:
        _stream_modulewise_eora(
            ref_model,
            encoded_batches,
            dequant_weights,
            device=device,
            rank=ns.rank,
            tikhonov=ns.tikhonov,
            stats=stats,
        )

    del ref_model, dequant_weights, encoded_batches
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not stats["tensors"]:
        print(
            "EoRA found zero layers with non-zero quantization error to recover.", file=sys.stderr
        )
        return REFUSED_EXIT

    atomic_write_json(
        out_dir / "adapter_config.json",
        {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": str(q_path),
            "r": ns.rank,
            "lora_alpha": ns.rank,
            "lora_dropout": 0.0,
            "bias": "none",
            "fan_in_fan_out": False,
            "inference_mode": True,
            "target_modules": sorted(stats["leaves"]),
            "modules_to_save": None,
        },
        sort_keys=True,
    )
    save_file(stats["tensors"], str(out_dir / "adapter_model.safetensors"))
    atomic_write_json(
        out_dir / ".eora_worker_meta.json",
        {
            "calibration_samples_used": len(texts),
            "target_modules": sorted(stats["leaves"]),
            "layers_recovered": len(stats["tensors"]) // 2,
            "mean_fro_before": sum(stats["fro_before"]) / len(stats["fro_before"]),
            "mean_fro_after": sum(stats["fro_after"]) / len(stats["fro_after"]),
            "mean_error_reduction": sum(stats["reductions"]) / len(stats["reductions"]),
        },
        sort_keys=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_worker(sys.argv[1:]))

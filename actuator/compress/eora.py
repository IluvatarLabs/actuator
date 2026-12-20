"""Training-free clean-room EoRA quantization recovery adapter (Apache-2.0).

Implements Eigenspace Low-Rank Approximation from the published ICLR paper math
(Liu et al., "EoRA: Training-free Compensation for Compressed LLM with Eigenspace
Low-Rank Approximation") with zero external proprietary or AGPL dependencies:

1. Collects per-layer input Gram matrices :math:`G = \\frac{1}{N} \\sum X^T X` on the
   16-bit reference model over calibration batches.
2. Computes the Tikhonov-damped eigendecomposition
   :math:`G + \\lambda I = Q \\Lambda Q^T` in float64.
3. Forms the quantization residual :math:`\\Delta W = W_{\\text{ref}} - \\text{dequant}(W_q)`
   using ``compressed_tensors`` decompression, projects :math:`E = \\Delta W Q \\Lambda^{1/2}`,
   computes top-:math:`r` SVD :math:`U_r \\Sigma_r V_r^T`, and recovers balanced LoRA
   factors :math:`B = U_r \\Sigma_r^{1/2}` and
   :math:`A = \\Sigma_r^{1/2} V_r^T \\Lambda^{-1/2} Q^T` so :math:`BA \\approx \\Delta W`
   in the input activation eigenspace.
4. Writes a standard PEFT LoRA adapter (``adapter_config.json`` with
   ``lora_alpha = r`` and ``adapter_model.safetensors``) plus a digest-verified
   ``eora_receipt.json`` binding the adapter to the target quantized artifact's
   SHA-256 digest.

Pure stdlib at import time: heavy ML libraries (``numpy``, ``torch``,
``transformers``, ``compressed_tensors``, ``safetensors``) are imported lazily
inside worker/math functions only.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = [
    "DENSE_LORA_QUANT_PROJECTIONS",
    "EORA_RECEIPT_FILE",
    "EORA_SCHEMA",
    "EoRAResult",
    "compute_eora_factors_numpy",
    "recover_eora",
    "verify_eora_binding",
]

EORA_SCHEMA = "actuator.eora/v1"
EORA_RECEIPT_FILE = "eora_receipt.json"
REFUSED_EXIT = 2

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
"""Linear projection leaf names supported for vLLM dense quantized + LoRA serving."""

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


def compute_eora_factors_numpy(
    delta_w: Any,
    gram: Any,
    *,
    rank: int,
    tikhonov: float = 1e-4,
) -> dict[str, Any]:
    """Compute exact EoRA low-rank factors ``(B, A)`` in float64 using NumPy.

    Parameters
    ----------
    delta_w:
        Quantization error matrix ``W_ref - W_quant`` of shape ``(d_out, d_in)``.
    gram:
        Empirical input Gram matrix ``(1 / N) * X^T X`` of shape ``(d_in, d_in)``.
    rank:
        Target LoRA rank ``r > 0``. When ``r > min(d_out, d_in)``, factors are
        zero-padded to uniform rank ``r`` for PEFT/vLLM compatibility.
    tikhonov:
        Positive diagonal damping ``lambda`` added to ``G`` for numerical stability.

    Returns
    -------
    dict
        Keys ``lora_B`` (shape ``(d_out, rank)``), ``lora_A`` (shape ``(rank, d_in)``),
        ``effective_rank``, ``fro_before``, ``fro_after``, and ``error_reduction``.
    """
    import numpy as np

    if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
        raise ValueError(f"rank must be a positive integer, got {rank!r}")
    if not isinstance(tikhonov, (int, float)) or isinstance(tikhonov, bool) or tikhonov <= 0:
        raise ValueError(f"tikhonov must be a positive float, got {tikhonov!r}")

    dw = np.asarray(delta_w, dtype=np.float64)
    g = np.asarray(gram, dtype=np.float64)
    if dw.ndim != 2:
        raise ValueError(f"delta_w must be 2-D, got shape {dw.shape}")
    d_out, d_in = dw.shape
    if g.shape != (d_in, d_in):
        raise ValueError(f"gram must have shape ({d_in}, {d_in}), got {g.shape}")

    lam = float(tikhonov)
    g_sym = 0.5 * (g + g.T)
    g_reg = g_sym + lam * np.eye(d_in, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(g_reg)
    eigvals = np.maximum(eigvals, max(lam, 1e-12))
    sqrt_lam = np.sqrt(eigvals)
    inv_sqrt_lam = 1.0 / sqrt_lam

    # Project residual into whitened activation eigenspace: E = DeltaW * Q * Lambda^(1/2).
    projected = (dw @ eigvecs) * sqrt_lam[None, :]
    fro_before = float(np.linalg.norm(projected, ord="fro"))

    u, s, vt = np.linalg.svd(projected, full_matrices=False)
    r_eff = min(rank, int(s.shape[0]))
    u_r = u[:, :r_eff]
    s_r = np.maximum(s[:r_eff], 0.0)
    vt_r = vt[:r_eff, :]

    sqrt_s = np.sqrt(s_r)
    b_eff = u_r * sqrt_s[None, :]
    # A = Sigma_r^(1/2) * V_r^T * Lambda^(-1/2) * Q^T
    a_eff = ((sqrt_s[:, None] * vt_r) * inv_sqrt_lam[None, :]) @ eigvecs.T

    if r_eff < rank:
        b_full = np.zeros((d_out, rank), dtype=np.float64)
        a_full = np.zeros((rank, d_in), dtype=np.float64)
        b_full[:, :r_eff] = b_eff
        a_full[:r_eff, :] = a_eff
    else:
        b_full = b_eff
        a_full = a_eff

    captured_sq = float(np.sum(s_r * s_r))
    fro_after = math.sqrt(max(0.0, fro_before * fro_before - captured_sq))
    reduction = (1.0 - (fro_after / fro_before)) if fro_before > 0.0 else 0.0
    return {
        "lora_B": b_full,
        "lora_A": a_full,
        "effective_rank": r_eff,
        "fro_before": fro_before,
        "fro_after": fro_after,
        "error_reduction": reduction,
    }


def _compute_eora_factors_torch(
    delta_w: Any,
    gram: Any,
    *,
    rank: int,
    tikhonov: float = 1e-4,
) -> dict[str, Any]:
    """Compute exact EoRA low-rank factors ``(B, A)`` in float64 using PyTorch."""
    import torch

    dw = delta_w.to(dtype=torch.float64)
    g = gram.to(dtype=torch.float64)
    d_out, d_in = int(dw.shape[0]), int(dw.shape[1])
    lam = float(tikhonov)

    g_sym = 0.5 * (g + g.T)
    eye = torch.eye(d_in, dtype=torch.float64, device=g_sym.device)
    eigvals, eigvecs = torch.linalg.eigh(g_sym + lam * eye)
    eigvals = torch.clamp(eigvals, min=max(lam, 1e-12))
    sqrt_lam = torch.sqrt(eigvals)
    inv_sqrt_lam = torch.rsqrt(eigvals)

    projected = (dw @ eigvecs) * sqrt_lam.unsqueeze(0)
    fro_before = float(torch.linalg.norm(projected, ord="fro").item())

    u, s, vh = torch.linalg.svd(projected, full_matrices=False)
    r_eff = min(rank, int(s.shape[0]))
    u_r = u[:, :r_eff]
    s_r = torch.clamp(s[:r_eff], min=0.0)
    vh_r = vh[:r_eff, :]

    sqrt_s = torch.sqrt(s_r)
    b_eff = u_r * sqrt_s.unsqueeze(0)
    a_eff = ((sqrt_s.unsqueeze(1) * vh_r) * inv_sqrt_lam.unsqueeze(0)) @ eigvecs.T

    if r_eff < rank:
        b_full = torch.zeros((d_out, rank), dtype=torch.float64, device=dw.device)
        a_full = torch.zeros((rank, d_in), dtype=torch.float64, device=dw.device)
        b_full[:, :r_eff] = b_eff
        a_full[:r_eff, :] = a_eff
    else:
        b_full = b_eff
        a_full = a_eff

    captured_sq = float(torch.sum(s_r * s_r).item())
    fro_after = math.sqrt(max(0.0, fro_before * fro_before - captured_sq))
    reduction = (1.0 - (fro_after / fro_before)) if fro_before > 0.0 else 0.0
    return {
        "lora_B": b_full,
        "lora_A": a_full,
        "effective_rank": r_eff,
        "fro_before": fro_before,
        "fro_after": fro_after,
        "error_reduction": reduction,
    }


def _digest_artifact_dir(path: Path) -> str | None:
    """Compute a deterministic SHA-256 content digest over a local model directory."""
    if not path.exists():
        return None
    if path.is_file():
        from actuator.audit.evidence import digest_file

        return digest_file(path)
    from actuator.actuators.export import inspect_artifact

    return inspect_artifact(path).digest


def verify_eora_binding(
    adapter_dir: str | Path,
    quantized_dir: str | Path,
) -> tuple[bool, str]:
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
            f"EoRA adapter in {adp} is bound to quantized digest {recorded}, "
            f"but {q_dir} now has digest {current} (requantized or modified).",
        )
    return True, "ok"


def _resolve_worker_python() -> tuple[Path | None, str]:
    """Locate the Python interpreter that can run compressed-tensors EoRA recovery.

    Prefers Actuator's isolated ``vllm-export`` (``llm-compressor``) venv; falls back to
    the current Python when ``compressed_tensors``, ``torch``, ``transformers``, and
    ``safetensors`` are installed directly.
    """
    from actuator.adapters.llmcompressor import python as vllm_export_python

    isolated = vllm_export_python()
    if isolated.is_file():
        return isolated, "vllm-export"

    needed = ("compressed_tensors", "torch", "transformers", "safetensors")
    if all(importlib.util.find_spec(mod) is not None for mod in needed):
        return Path(sys.executable), "current"

    return None, "missing"


def _build_vllm_example(quantized: str | Path, adapter_dir: str | Path) -> str:
    q = shlex.quote(str(quantized))
    a = shlex.quote(str(adapter_dir))
    return f"vllm serve {q} --enable-lora --lora-modules eora={a}"


def _read_calibration_texts_worker(
    cal_path: Path,
    *,
    max_samples: int,
) -> list[str]:
    """Load up to ``max_samples`` plain-text calibration strings inside the worker."""
    rows: list[Any] = []
    suffix = cal_path.suffix.lower()
    raw_text = cal_path.read_text(encoding="utf-8")
    if suffix == ".jsonl":
        from actuator.data.jsonl import iter_jsonl_lines

        for line in iter_jsonl_lines(raw_text):
            rows.append(json.loads(line.strip()))
    elif suffix == ".json":
        parsed = json.loads(raw_text)
        rows = parsed if isinstance(parsed, list) else [parsed]
    else:
        rows = [line for line in raw_text.splitlines() if line.strip()]

    texts: list[str] = []
    for row in rows:
        if len(texts) >= max_samples:
            break
        if isinstance(row, str):
            val = row.strip()
            if val:
                texts.append(val)
        elif isinstance(row, Mapping):
            if isinstance(row.get("messages"), list):
                parts = []
                for msg in row["messages"]:
                    if isinstance(msg, Mapping):
                        role = str(msg.get("role") or "user").strip()
                        content = msg.get("content")
                        if isinstance(content, str) and content.strip():
                            parts.append(f"{role}: {content.strip()}")
                joined = "\n".join(parts).strip()
                if joined:
                    texts.append(joined)
            elif isinstance(row.get("text"), str) and row["text"].strip():
                texts.append(row["text"].strip())
            else:
                pieces = [
                    str(row[k]).strip()
                    for k in (
                        "system",
                        "instruction",
                        "prompt",
                        "input",
                        "question",
                        "completion",
                        "output",
                        "response",
                        "answer",
                    )
                    if isinstance(row.get(k), str) and str(row[k]).strip()
                ]
                if pieces:
                    texts.append("\n".join(pieces))
    return texts


def _is_moe_module(name: str, module: Any) -> bool:
    low_name = f".{name.lower()}."
    if any(marker in low_name for marker in _MOE_PATH_MARKERS):
        return True
    cls_low = type(module).__name__.lower()
    return any(marker in cls_low for marker in _MOE_MODULE_MARKERS)


def _is_dense_target_linear(name: str, module: Any, linear_cls: type[Any]) -> bool:
    if not isinstance(module, linear_cls):
        return False
    leaf = name.rsplit(".", 1)[-1]
    if leaf in ("lm_head", "embed_tokens", "wte", "score", "classifier"):
        return False
    return leaf in DENSE_LORA_QUANT_PROJECTIONS


def _decompress_quantized_model(model: Any) -> Any:
    """Decompress a ``compressed-tensors`` model in-place to dense float weights.

    Uses ``compressed_tensors.compressors.ModelCompressor`` (verified against
    ``compressed-tensors 0.20.1``), with ``from_compression_config`` and
    Transformers auto-decompression fallbacks.
    """
    import torch

    def _has_decompressed_dense_weights() -> bool:
        for mod_name, mod in model.named_modules():
            if not mod_name:
                continue
            leaf = mod_name.rsplit(".", 1)[-1]
            if leaf not in DENSE_LORA_QUANT_PROJECTIONS:
                continue
            weight = getattr(mod, "weight", None)
            if isinstance(weight, torch.Tensor) and weight.ndim == 2 and weight.is_floating_point():
                return True
        return False

    def _has_compressed_modules() -> bool:
        for _, mod in model.named_modules():
            status = getattr(mod, "quantization_status", None)
            status_val = getattr(status, "value", status)
            if isinstance(status_val, str) and status_val.lower() == "compressed":
                return True
            if hasattr(mod, "weight_packed"):
                return True
        return False

    # If Transformers already auto-decompressed every module during from_pretrained, skip work.
    if not _has_compressed_modules() and _has_decompressed_dense_weights():
        return model

    try:
        from compressed_tensors.compressors import ModelCompressor
    except Exception as exc:
        if _has_decompressed_dense_weights():
            return model
        raise RuntimeError(
            "compressed_tensors.compressors.ModelCompressor is unavailable and model weights "
            f"were not auto-decompressed by transformers: {exc}"
        ) from exc

    compressor: Any = None
    try:
        compressor = ModelCompressor.from_pretrained_model(model)
    except Exception:
        compressor = None

    if compressor is None or (
        getattr(compressor, "quantization_config", None) is None
        and getattr(compressor, "transform_config", None) is None
    ):
        qcfg = getattr(getattr(model, "config", None), "quantization_config", None)
        if qcfg is not None and hasattr(ModelCompressor, "from_compression_config"):
            try:
                from transformers import CompressedTensorsConfig

                ct_cfg = qcfg
                if not isinstance(ct_cfg, CompressedTensorsConfig) and hasattr(qcfg, "to_dict"):
                    ct_cfg = CompressedTensorsConfig(**qcfg.to_dict())
                if isinstance(ct_cfg, CompressedTensorsConfig):
                    compressor = ModelCompressor.from_compression_config(ct_cfg)
            except Exception:
                pass

    if compressor is not None:
        compressor.decompress_model(model)
        return model

    if _has_decompressed_dense_weights():
        return model

    raise RuntimeError(
        "Could not construct compressed_tensors.compressors.ModelCompressor to decompress "
        "quantized model weights."
    )


def recover_eora(
    quantized: str | Path,
    *,
    against: str | Path,
    out: str | Path,
    method: str = "eora",
    rank: int = 64,
    tikhonov: float = 1e-4,
    calibration_data: str | Path | None = None,
    max_samples: int = 64,
    max_seq_len: int = 1024,
    export_anyway: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build a training-free EoRA recovery LoRA adapter for a dense ``compressed-tensors`` model.

    Validates artifact compatibility before loading weights, supports read-only
    ``dry_run=True``, and runs the heavy decompression/SVD computation inside the
    isolated ``vllm-export`` environment (or current Python when ``compressed_tensors``
    is installed locally).
    """
    from actuator.actuators import quantize
    from actuator.audit.evidence import write_with_digest
    from actuator.errors import ActuatorRefusal, installer_command
    from actuator.recipes import compat

    norm_method = str(method or "eora").strip().lower()
    if norm_method != "eora":
        raise ActuatorRefusal(
            f"Unsupported recovery method {method!r}; supported method is 'eora'. Nothing was written.",
            code="compat_conflict",
            facts={"method": method},
        )
    if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
        raise ActuatorRefusal(
            f"--rank must be a positive integer, got {rank!r}. Nothing was written.",
            code="compat_conflict",
            facts={"rank": rank},
        )
    if not isinstance(tikhonov, (int, float)) or isinstance(tikhonov, bool) or tikhonov <= 0:
        raise ActuatorRefusal(
            f"--tikhonov must be a positive float, got {tikhonov!r}. Nothing was written.",
            code="compat_conflict",
            facts={"tikhonov": tikhonov},
        )
    if not isinstance(max_samples, int) or isinstance(max_samples, bool) or max_samples <= 0:
        raise ActuatorRefusal(
            f"--max-samples must be a positive integer, got {max_samples!r}. Nothing was written.",
            code="compat_conflict",
            facts={"max_samples": max_samples},
        )
    if not isinstance(max_seq_len, int) or isinstance(max_seq_len, bool) or max_seq_len <= 0:
        raise ActuatorRefusal(
            f"--max-seq-len must be a positive integer, got {max_seq_len!r}. Nothing was written.",
            code="compat_conflict",
            facts={"max_seq_len": max_seq_len},
        )

    q_str = str(quantized)
    ref_str = str(against)
    out_path = Path(out).expanduser()
    cal_str = str(calibration_data) if calibration_data is not None else None

    q_traits = compat.inspect_model_traits(q_str, allow_hub=not dry_run)
    ref_traits = compat.inspect_model_traits(ref_str, allow_hub=not dry_run)
    has_ref_16bit = ref_traits.artifact_kind == "hf-16bit"

    if not has_ref_16bit:
        raise ActuatorRefusal(
            f"--against {ref_str!r} must be a 16-bit Hugging Face model directory, "
            f"not {ref_traits.artifact_kind!r}. Nothing was written.",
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
        has_reference_16bit=has_ref_16bit,
        calibration_data=cal_str,
        export_anyway=export_anyway,
    )
    report.raise_if_incompatible()

    worker_py, worker_source = _resolve_worker_python()
    vllm_cmd = _build_vllm_example(q_str, out_path)
    plan: dict[str, Any] = {
        "schema": EORA_SCHEMA,
        "dry_run": bool(dry_run),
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
        "worker_source": worker_source,
        "compatibility": report.as_dict(),
        "vllm_example": vllm_cmd,
    }
    if dry_run:
        return plan

    if out_path.exists() and (not out_path.is_dir() or any(out_path.iterdir())):
        raise ActuatorRefusal(
            f"--out {out_path} already exists and is not an empty directory; pass a new --out. "
            "Nothing was written.",
            code="refused",
            facts={"out": str(out_path)},
        )

    if cal_str is None:
        raise ActuatorRefusal(
            "EoRA recovery requires calibration data (--calibration-data FILE) to estimate "
            "input activation eigenspaces. Nothing was written.",
            code="calibration_data_missing",
            facts={"block": "recover-eora"},
            remedies=({"choose": "data"},),
        )
    cal_path = Path(cal_str).expanduser()
    if not cal_path.is_file():
        raise ActuatorRefusal(
            f"--calibration-data file not found: {cal_path}. Nothing was written.",
            code="calibration_data_missing",
            facts={"calibration_data": str(cal_path)},
        )

    if worker_py is None:
        from actuator.adapters.llmcompressor import python as vllm_export_python

        expected_py = vllm_export_python()
        raise ActuatorRefusal(
            "EoRA recovery requires compressed-tensors, torch, transformers, and safetensors "
            f"(looked for isolated vLLM Quantization env at {expected_py}). Install vLLM "
            f"Quantization from the app, or install with {installer_command('--with-llmcompressor')}. "
            "Nothing was written.",
            code="export_tools_missing",
            facts={"tool": "llm-compressor", "path": str(expected_py)},
            remedies=(
                {"addon": "vllm-export"},
                {"command": installer_command("--with-llmcompressor")},
            ),
        )

    q_resolved = quantize.resolve_model_source(q_str, export_anyway=export_anyway)
    ref_resolved = quantize.resolve_model_source(ref_str, export_anyway=export_anyway)
    q_digest = _digest_artifact_dir(q_resolved)
    ref_digest = _digest_artifact_dir(ref_resolved)

    out_path.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(worker_py),
        str(Path(__file__).resolve()),
        "--worker",
        "--quantized",
        str(q_resolved),
        "--against",
        str(ref_resolved),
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
        f"  recovering EoRA adapter (rank={rank}, tikhonov={tikhonov}) via {worker_source} env",
        file=sys.stderr,
        flush=True,
    )
    proc = subprocess.run(cmd, check=False)
    if proc.returncode == REFUSED_EXIT:
        raise ActuatorRefusal(
            "EoRA recovery refused the model (see diagnostic output above). Nothing was written.",
            code="compat_conflict",
            facts={"quantized": str(q_resolved), "against": str(ref_resolved)},
        )
    if proc.returncode != 0:
        raise ActuatorRefusal(
            f"EoRA recovery worker exited {proc.returncode} (see output above).",
            code="runtime_failed",
            facts={"returncode": proc.returncode, "worker": str(worker_py)},
        )

    adapter_cfg = out_path / "adapter_config.json"
    adapter_weights = out_path / "adapter_model.safetensors"
    worker_meta_path = out_path / ".eora_worker_meta.json"
    if not adapter_cfg.is_file() or not adapter_weights.is_file():
        raise ActuatorRefusal(
            f"EoRA worker finished without writing PEFT adapter files in {out_path}.",
            code="runtime_failed",
            facts={"out": str(out_path)},
        )

    worker_meta: dict[str, Any] = {}
    if worker_meta_path.is_file():
        try:
            loaded = json.loads(worker_meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                worker_meta = loaded
        except (OSError, ValueError):
            worker_meta = {}
        worker_meta_path.unlink(missing_ok=True)

    adapter_digest = _digest_artifact_dir(out_path)
    receipt: dict[str, Any] = {
        "schema": EORA_SCHEMA,
        "dry_run": False,
        "method": norm_method,
        "created_at": datetime.now(UTC).isoformat(),
        "quantized_path": str(q_resolved),
        "quantized_digest": q_digest,
        "base_16bit_path": str(ref_resolved),
        "base_16bit_digest": ref_digest,
        "adapter_path": str(out_path.resolve()),
        "adapter_digest": adapter_digest,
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
        "vllm_example": _build_vllm_example(q_resolved, out_path.resolve()),
        "receipt_path": str((out_path / EORA_RECEIPT_FILE).resolve()),
    }
    write_with_digest(
        out_path / EORA_RECEIPT_FILE,
        (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return receipt


def _run_worker(argv: Sequence[str]) -> int:
    """Subprocess worker executing inside the ``vllm-export`` Python environment."""
    parser = argparse.ArgumentParser(prog="actuator.compress.eora")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--quantized", required=True)
    parser.add_argument("--against", required=True)
    parser.add_argument("--calibration-data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--tikhonov", type=float, default=1e-4)
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    ns = parser.parse_args(argv)

    import torch
    import torch.nn as nn
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    q_path = Path(ns.quantized)
    ref_path = Path(ns.against)
    cal_path = Path(ns.calibration_data)
    out_dir = Path(ns.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    texts = _read_calibration_texts_worker(cal_path, max_samples=ns.max_samples)
    if not texts:
        print(
            f"EoRA calibration file {cal_path} produced zero non-empty text samples.",
            file=sys.stderr,
        )
        return REFUSED_EXIT

    # 1. Load & decompress quantized compressed-tensors model on CPU, gating out MoE modules.
    q_model = AutoModelForCausalLM.from_pretrained(
        str(q_path),
        dtype="auto",
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    for mod_name, mod in q_model.named_modules():
        if mod_name and _is_moe_module(mod_name, mod):
            print(
                f"EoRA recovery refuses Mixture-of-Experts module {mod_name!r} "
                f"({type(mod).__name__}): only vLLM-verified dense LoRA+quant linear layers "
                "are supported.",
                file=sys.stderr,
            )
            return REFUSED_EXIT

    _decompress_quantized_model(q_model)
    dequant_weights: dict[str, torch.Tensor] = {}
    for mod_name, mod in q_model.named_modules():
        if not mod_name or not _is_dense_target_linear(mod_name, mod, nn.Linear):
            continue
        weight = getattr(mod, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.ndim == 2:
            dequant_weights[mod_name] = weight.detach().cpu().to(dtype=torch.float32)

    del q_model
    gc.collect()

    if not dequant_weights:
        print(
            f"No eligible dense linear projections found in quantized checkpoint {q_path}.",
            file=sys.stderr,
        )
        return REFUSED_EXIT

    # 2. Load 16-bit reference model and collect per-layer input Gram matrices via forward hooks.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(str(ref_path))
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    ref_model = AutoModelForCausalLM.from_pretrained(
        str(ref_path),
        dtype=ref_dtype,
        device_map=None,
        low_cpu_mem_usage=True,
    )
    ref_model.to(device)
    ref_model.eval()

    matched_modules: dict[str, nn.Linear] = {}
    for mod_name, mod in ref_model.named_modules():
        if mod_name in dequant_weights and isinstance(mod, nn.Linear):
            if tuple(mod.weight.shape) == tuple(dequant_weights[mod_name].shape):
                matched_modules[mod_name] = mod

    if not matched_modules:
        print(
            "Zero dense linear layer names/shapes matched between quantized checkpoint and "
            f"16-bit reference {ref_path}.",
            file=sys.stderr,
        )
        return REFUSED_EXIT

    grams: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks: list[Any] = []

    def _make_hook(layer_name: str) -> Any:
        def _hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0].detach()
            if x.ndim < 2:
                return
            x2d = x.reshape(-1, x.shape[-1]).to(dtype=torch.float64)
            gram_batch = (x2d.T @ x2d).cpu()
            if layer_name in grams:
                grams[layer_name] += gram_batch
                counts[layer_name] += int(x2d.shape[0])
            else:
                grams[layer_name] = gram_batch
                counts[layer_name] = int(x2d.shape[0])

        return _hook

    for mod_name, mod in matched_modules.items():
        hooks.append(mod.register_forward_pre_hook(_make_hook(mod_name)))

    samples_used = 0
    try:
        with torch.no_grad():
            for text in texts:
                encoded = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=ns.max_seq_len,
                )
                if int(encoded["input_ids"].shape[-1]) == 0:
                    continue
                encoded = {k: v.to(device) for k, v in encoded.items()}
                ref_model(**encoded, use_cache=False)
                samples_used += 1
    finally:
        for h in hooks:
            h.remove()

    # 3. Solve per-layer EoRA eigenspace SVD and build PEFT LoRA tensors.
    adapter_tensors: dict[str, torch.Tensor] = {}
    target_leaf_names: set[str] = set()
    fro_befores: list[float] = []
    fro_afters: list[float] = []
    reductions: list[float] = []

    for mod_name, mod in matched_modules.items():
        n_tok = counts.get(mod_name, 0)
        if n_tok <= 0 or mod_name not in grams:
            continue
        w_ref = mod.weight.detach().cpu().to(dtype=torch.float32)
        w_q = dequant_weights[mod_name]
        delta_w = w_ref - w_q
        if float(torch.linalg.norm(delta_w).item()) == 0.0:
            continue

        gram_mean = grams[mod_name] / float(n_tok)
        solved = _compute_eora_factors_torch(
            delta_w,
            gram_mean,
            rank=ns.rank,
            tikhonov=ns.tikhonov,
        )
        save_dtype = torch.float16 if mod.weight.dtype == torch.float16 else torch.bfloat16
        adapter_tensors[f"base_model.model.{mod_name}.lora_A.weight"] = (
            solved["lora_A"].to(dtype=save_dtype).contiguous().cpu()
        )
        adapter_tensors[f"base_model.model.{mod_name}.lora_B.weight"] = (
            solved["lora_B"].to(dtype=save_dtype).contiguous().cpu()
        )
        target_leaf_names.add(mod_name.rsplit(".", 1)[-1])
        fro_befores.append(float(solved["fro_before"]))
        fro_afters.append(float(solved["fro_after"]))
        reductions.append(float(solved["error_reduction"]))

    del ref_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not adapter_tensors:
        print(
            "EoRA found zero layers with non-zero quantization error to recover.",
            file=sys.stderr,
        )
        return REFUSED_EXIT

    adapter_config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": str(q_path),
        "r": ns.rank,
        "lora_alpha": ns.rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "target_modules": sorted(target_leaf_names),
        "modules_to_save": None,
    }
    (out_dir / "adapter_config.json").write_text(
        json.dumps(adapter_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    save_file(adapter_tensors, str(out_dir / "adapter_model.safetensors"))

    worker_meta = {
        "calibration_samples_used": samples_used,
        "target_modules": sorted(target_leaf_names),
        "layers_recovered": len(adapter_tensors) // 2,
        "mean_fro_before": sum(fro_befores) / len(fro_befores),
        "mean_fro_after": sum(fro_afters) / len(fro_afters),
        "mean_error_reduction": sum(reductions) / len(reductions),
    }
    (out_dir / ".eora_worker_meta.json").write_text(
        json.dumps(worker_meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_worker(sys.argv[1:]))

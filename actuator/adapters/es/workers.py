"""Zero-Ray multi-backend rollout workers and dynamic multi-GPU pool for ES.

Supports three rollout backends behind a single worker interface:

- ``vllm``: Linux CUDA fast path for full-parameter ES using :class:`ActuatorESWorkerExtension`
  with ``enable_prefix_caching=False`` and zero NCCL weight broadcast.
- ``torch``: Universal fallback (CUDA without vLLM, Windows, CPU, MPS, and ``param_space="lora"``
  including 4-bit NF4 base models via ``bitsandbytes`` + ``peft``).
- ``mlx``: Apple Silicon native path using ``mlx_lm`` with FP32 master copies and HF-compatible
  ``safetensors`` saving.

Single-GPU runs (``num_workers == 1``) execute in-process with zero IPC overhead. Multi-GPU runs
(``num_workers > 1``) spawn ``K`` isolated processes via ``multiprocessing.get_context("spawn")``,
pinning each worker to its ``CUDA_VISIBLE_DEVICES`` slice and dynamically work-stealing across
perturbations with periodic weight checksum parity checks and guaranteed teardown.

Zero third-party ML imports at module top-level.
"""

from __future__ import annotations

import abc
import atexit
import contextlib
import fnmatch
import gc
import hashlib
import importlib.util
import json
import logging
import math
import multiprocessing
import os
import platform
import queue
import shutil
import struct
import sys
import tempfile
import traceback
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from actuator.adapters.es.perturbation import (
    MASTER_WEIGHT_MODES,
    TorchESWeightManager,
    _checksum_sample_indices,
    _pack_fp32_samples,
    derive_param_seed,
    fold_antithetic_updates,
    format_weight_digest,
    splitmix64,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ROLLOUT_BACKENDS",
    "BaseRolloutWorker",
    "ESWorkerPool",
    "MLXRolloutWorker",
    "TorchRolloutWorker",
    "VLLMRolloutWorker",
    "WorkerConfig",
    "_detect_mlx_nonstandard_hf_layout",
    "_recv_with_health_check",
    "build_worker",
    "resolve_rollout_backend",
]

ROLLOUT_BACKENDS: tuple[str, ...] = ("auto", "vllm", "torch", "mlx")
_DEFAULT_POLL_TIMEOUT_S = 1.0
_MLX_TRANSPOSED_CONV_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "mamba",
        "mamba2",
        "lfm2",
        "qwen3_next",
        "jamba",
        "falcon_h1",
        "hybrid_mamba",
        "recurrent_gemma",
        "rwkv",
    }
)


def _has_cuda_device() -> bool:
    """Check whether a CUDA GPU is available without importing ``torch`` if not already loaded."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            return bool(torch_mod.cuda.is_available())
        except Exception:  # noqa: BLE001
            return False
    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_vis is not None and cuda_vis.strip() in ("", "-1", "none", "NoDevFiles"):
        return False
    if Path("/dev/nvidiactl").exists():
        return True
    return shutil.which("nvidia-smi") is not None


def resolve_rollout_backend(
    requested: str,
    *,
    param_space: str,
    device: str | None = None,
) -> str:
    """Resolve ``requested`` rollout backend (``auto|vllm|torch|mlx``) for ``param_space``."""
    backend = (requested or "auto").strip().lower()
    space = (param_space or "full").strip().lower()
    dev = (device or "").strip().lower() or None
    if backend not in ROLLOUT_BACKENDS:
        raise ValueError(
            f"Unknown rollout_backend {requested!r}; expected one of {', '.join(ROLLOUT_BACKENDS)}"
        )
    if space not in ("full", "lora"):
        raise ValueError(f"Unknown param_space {param_space!r}; expected 'full' or 'lora'")

    if backend == "vllm":
        if space == "lora":
            raise ValueError(
                "rollout_backend='vllm' only supports param_space='full'; "
                "use rollout_backend='torch' (or 'auto') for param_space='lora'"
            )
        if dev in ("cpu", "mps"):
            raise ValueError(
                f"rollout_backend='vllm' requires CUDA and cannot run on device={dev!r}; "
                "use rollout_backend='torch'"
            )
        return "vllm"
    if backend == "mlx":
        if space == "lora":
            raise ValueError(
                "rollout_backend='mlx' currently supports param_space='full'; "
                "use rollout_backend='torch' (or 'auto') for param_space='lora'"
            )
        return "mlx"
    if backend == "torch":
        return "torch"

    # backend == "auto"
    if space == "lora":
        return "torch"
    if dev in ("cpu", "mps"):
        return "torch"
    if (
        dev is None
        and sys.platform == "darwin"
        and platform.machine() == "arm64"
        and importlib.util.find_spec("mlx_lm") is not None
    ):
        return "mlx"
    if (
        sys.platform == "linux"
        and importlib.util.find_spec("vllm") is not None
        and _has_cuda_device()
    ):
        return "vllm"
    return "torch"


def _truncate_at_stops(text: str, stops: Sequence[str]) -> str:
    if not stops:
        return text
    earliest = len(text)
    for stop in stops:
        if not stop:
            continue
        pos = text.find(stop)
        if 0 <= pos < earliest:
            earliest = pos
    return text[:earliest]


def _resolve_model_path(model: str) -> tuple[str, Path | None]:
    """Resolve ``model`` (local path or ``repo@revision``) into ``(path_str, local_dir_or_none)``."""
    path = Path(model).expanduser()
    if path.exists():
        resolved = path.resolve()
        return str(resolved), resolved
    if "@" in model and not model.startswith("/"):
        try:
            from actuator.adapters.trl.methods import HF_WEIGHTS, pinned_snapshot

            snap = pinned_snapshot(model, HF_WEIGHTS)
            return str(snap), snap
        except Exception:  # noqa: BLE001 - fall back to raw repo id if resolver unavailable
            repo_id = model.split("@", 1)[0]
            return repo_id, None
    return model, None


def _apply_cloned_chat_template(tokenizer: Any, template_source: str | None, *, trust_remote_code: bool) -> None:
    if not template_source:
        return
    from transformers import AutoTokenizer

    src_path, _ = _resolve_model_path(template_source)
    donor = AutoTokenizer.from_pretrained(src_path, trust_remote_code=trust_remote_code)
    tmpl = getattr(donor, "chat_template", None)
    if tmpl:
        tokenizer.chat_template = tmpl


@dataclass(frozen=True)
class WorkerConfig:
    """Pickle-safe configuration passed to every ES rollout worker."""

    model: str
    tokenizer: str | None = None
    backend: str = "torch"
    param_space: str = "full"
    master_weights: str = "fp32_cpu"
    noise_mode: str = "iid"
    dtype: str = "bfloat16"
    device: str | None = None
    quantization: str | None = None
    trust_remote_code: bool = False
    chat_template: str | None = None
    seed: int = 42
    tp_size: int = 1
    gpu_memory_utilization: float = 0.75
    max_model_len: int | None = None
    enforce_eager: bool = False
    eval_batch_size: int = 16
    mini_batch_size: int | None = None
    lora_r: int = 16
    lora_alpha: int = 32
    lora_target_modules: str | tuple[str, ...] = "all-linear"
    resume_adapter_dir: str | None = None


class BaseRolloutWorker(abc.ABC):
    """Unified rollout + deterministic weight perturbation worker interface."""

    @abc.abstractmethod
    def perturb(self, seed: int, sigma: float, sign: float = 1.0) -> None:
        """Apply deterministic Gaussian perturbation ``sign * sigma * eps``."""

    @abc.abstractmethod
    def restore(self) -> None:
        """Restore exact unperturbed base weights."""

    @abc.abstractmethod
    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: Sequence[str] = (),
        seed: int | None = None,
    ) -> list[str]:
        """Generate one completion per prompt."""

    @abc.abstractmethod
    def apply_update(
        self,
        tasks: Sequence[tuple[int, float]],
        coeffs: Sequence[float],
        alpha: float,
        population_size: int,
        antithetic: bool = True,
    ) -> str:
        """Apply the deterministic ES weight update and return the updated weight digest."""

    @abc.abstractmethod
    def checksum(self) -> str:
        """Return the current collision-resistant content digest of managed weights."""

    @abc.abstractmethod
    def save_pretrained(self, output_dir: str | Path) -> Path:
        """Save unperturbed weights and tokenizer to ``output_dir``."""

    def save_master_state(self, checkpoint_dir: str | Path) -> dict[str, Any]:
        """Save rolling FP32 master weights and stochastic-rounding step into ``checkpoint_dir``."""
        return {"master_weights": "unknown", "sr_step": 0}

    def load_master_state(
        self,
        checkpoint_dir: str | Path,
        *,
        sr_step: int | None = None,
    ) -> str:
        """Restore rolling FP32 master weights and ``sr_step``; return current digest."""
        return self.checksum()

    def memory_gib(self) -> float | None:
        """Return peak device memory in GiB when available, else ``None``."""
        return None

    def close(self) -> None:
        """Release model and accelerator resources."""


def _combine_tp_digests(results: Any) -> str:
    """Combine per-TP-rank content digests returned by ``collective_rpc`` into one digest."""
    if not isinstance(results, list):
        return str(results)
    if not results:
        raise RuntimeError("vLLM collective_rpc returned no checksum results")
    if len(results) == 1:
        return str(results[0])
    joined = "|".join(str(r) for r in results)
    h = hashlib.sha256(joined.encode("utf-8")).hexdigest()
    return f"tp{len(results)}:sha256:{h}"


def _resolve_hub_metadata_dir(model_id: str) -> Path | None:
    """Resolve local HF cache snapshot directory containing config/tokenizer files for a Hub ID."""
    if not model_id or Path(model_id).expanduser().exists():
        return None
    repo_id = model_id.split("@", 1)[0]
    revision = model_id.split("@", 1)[1] if "@" in model_id else None
    patterns = ["*.json", "tokenizer*", "*.model", "*.txt", "*.jinja", "*.tiktoken"]
    with contextlib.suppress(Exception):
        from huggingface_hub import snapshot_download

        for local_only in (True, False):
            try:
                snap = snapshot_download(
                    repo_id=repo_id,
                    revision=revision,
                    allow_patterns=patterns,
                    local_files_only=local_only,
                )
                snap_path = Path(snap)
                if (snap_path / "config.json").is_file():
                    return snap_path
            except Exception as exc:  # noqa: BLE001
                logger.debug("HF metadata snapshot lookup (local_only=%s) failed: %s", local_only, exc)
    return None


class VLLMRolloutWorker(BaseRolloutWorker):
    """vLLM rollout worker using :class:`ActuatorESWorkerExtension` via ``collective_rpc``."""

    def __init__(self, config: WorkerConfig) -> None:
        # Must be set before importing/initializing the vLLM v1 engine to guarantee deterministic
        # in-process worker collective_rpc compatibility inside spawned ES workers.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

        from transformers import AutoTokenizer
        from vllm import LLM

        self.config = config
        model_path, local_dir = _resolve_model_path(config.model)
        self._model_path = model_path
        self._source_model_dir = local_dir

        tok_src = config.tokenizer or model_path
        tok_path, _ = _resolve_model_path(tok_src)
        self.tokenizer = AutoTokenizer.from_pretrained(
            tok_path,
            trust_remote_code=config.trust_remote_code,
        )
        _apply_cloned_chat_template(
            self.tokenizer,
            config.chat_template,
            trust_remote_code=config.trust_remote_code,
        )

        llm_kwargs: dict[str, Any] = {
            "model": model_path,
            "tokenizer": tok_path,
            "tensor_parallel_size": int(config.tp_size),
            "dtype": config.dtype,
            "enable_prefix_caching": False,  # CRITICAL: weights mutate every perturbation
            "gpu_memory_utilization": float(config.gpu_memory_utilization),
            "enforce_eager": bool(config.enforce_eager),
            "trust_remote_code": bool(config.trust_remote_code),
            "worker_extension_cls": "actuator.adapters.es.vllm_ext.ActuatorESWorkerExtension",
            "seed": int(config.seed),
        }
        if config.max_model_len is not None:
            llm_kwargs["max_model_len"] = int(config.max_model_len)

        self._llm = LLM(**llm_kwargs)
        if self._source_model_dir is None:
            self._source_model_dir = _resolve_hub_metadata_dir(config.model)
        init_res = self._llm.collective_rpc(
            "es_init_master",
            args=(config.master_weights, config.noise_mode, int(config.seed), int(config.tp_size)),
        )
        self._init_info = init_res[0] if isinstance(init_res, list) and init_res else init_res

    def perturb(self, seed: int, sigma: float, sign: float = 1.0) -> None:
        self._llm.collective_rpc("es_perturb", args=(int(seed), float(sigma), float(sign)))

    def restore(self) -> None:
        self._llm.collective_rpc("es_restore")

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: Sequence[str] = (),
        seed: int | None = None,
    ) -> list[str]:
        from vllm import SamplingParams

        if not prompts:
            return []
        prompt_list = list(prompts)
        temp = float(temperature)
        chunk_size = (
            max(1, int(self.config.mini_batch_size))
            if self.config.mini_batch_size is not None
            else len(prompt_list)
        )
        texts: list[str] = []
        for chunk_idx, start in enumerate(range(0, len(prompt_list), chunk_size)):
            chunk = prompt_list[start : start + chunk_size]
            sp_kwargs: dict[str, Any] = {
                "temperature": temp,
                "top_p": float(top_p) if temp > 0.0 else 1.0,
                "max_tokens": int(max_new_tokens),
            }
            if stop:
                sp_kwargs["stop"] = list(stop)
            if seed is not None:
                chunk_seed = int(seed) if chunk_idx == 0 else splitmix64(int(seed), chunk_idx)
                sp_kwargs["seed"] = chunk_seed & 0x7FFFFFFF
            params = SamplingParams(**sp_kwargs)
            outputs = self._llm.generate(chunk, params, use_tqdm=False)
            for out in outputs:
                text = out.outputs[0].text if out.outputs else ""
                texts.append(_truncate_at_stops(text, stop) if stop else text)
        return texts

    def apply_update(
        self,
        tasks: Sequence[tuple[int, float]],
        coeffs: Sequence[float],
        alpha: float,
        population_size: int,
        antithetic: bool = True,
    ) -> str:
        res = self._llm.collective_rpc(
            "es_apply_update",
            args=(
                [(int(s), float(sign)) for s, sign in tasks],
                [float(c) for c in coeffs],
                float(alpha),
                int(population_size),
                bool(antithetic),
            ),
        )
        return _combine_tp_digests(res)

    def checksum(self) -> str:
        res = self._llm.collective_rpc("es_checksum")
        return _combine_tp_digests(res)

    def save_master_state(self, checkpoint_dir: str | Path) -> dict[str, Any]:
        ckpt = Path(checkpoint_dir)
        ckpt.mkdir(parents=True, exist_ok=True)
        res = self._llm.collective_rpc("es_save_master_state", args=(str(ckpt),))
        items = res if isinstance(res, list) else [res]
        first = items[0] if items and isinstance(items[0], dict) else {"sr_step": 0}
        out = dict(first)
        master_files: list[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_list = item.get("master_weights_files")
            if isinstance(raw_list, list):
                for fname in raw_list:
                    if isinstance(fname, str) and fname and fname not in master_files:
                        master_files.append(fname)
            saved_one = item.get("saved_master_file")
            if isinstance(saved_one, str) and saved_one and saved_one not in master_files:
                master_files.append(saved_one)
        out["master_weights_files"] = master_files
        return out

    def load_master_state(
        self,
        checkpoint_dir: str | Path,
        *,
        sr_step: int | None = None,
    ) -> str:
        res = self._llm.collective_rpc(
            "es_load_master_state",
            args=(str(Path(checkpoint_dir)), sr_step),
        )
        items = res if isinstance(res, list) else [res]
        if self.config.master_weights == "fp32_cpu":
            for item in items:
                if not isinstance(item, dict) or not item.get("loaded", False):
                    raise RuntimeError(
                        f"Missing or unreadable ES FP32 master weights in checkpoint {checkpoint_dir}"
                    )
        if isinstance(res, list):
            digests = [item["checksum"] if isinstance(item, dict) else str(item) for item in res]
            return _combine_tp_digests(digests)
        if isinstance(res, dict) and "checksum" in res:
            return str(res["checksum"])
        return self.checksum()

    def save_pretrained(self, output_dir: str | Path) -> Path:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        if self._source_model_dir is None:
            self._source_model_dir = _resolve_hub_metadata_dir(self.config.model)
        src_str = str(self._source_model_dir) if self._source_model_dir is not None else None
        self._llm.collective_rpc("es_save_weights", args=(str(out_path), src_str))

        # Guarantee config.json (and generation_config.json when available) exist even for Hub IDs.
        cfg_repo = self._model_path
        cfg_rev: str | None = None
        if self._source_model_dir is None and "@" in self.config.model and not self.config.model.startswith("/"):
            cfg_repo, cfg_rev = self.config.model.split("@", 1)
        if not (out_path / "config.json").is_file():
            from transformers import AutoConfig

            cfg_kw: dict[str, Any] = {"trust_remote_code": self.config.trust_remote_code}
            if cfg_rev is not None:
                cfg_kw["revision"] = cfg_rev
            hf_cfg = AutoConfig.from_pretrained(cfg_repo, **cfg_kw)
            hf_cfg.save_pretrained(str(out_path))
        if not (out_path / "generation_config.json").is_file():
            with contextlib.suppress(Exception):
                from transformers import GenerationConfig

                gen_kw: dict[str, Any] = {"trust_remote_code": self.config.trust_remote_code}
                if cfg_rev is not None:
                    gen_kw["revision"] = cfg_rev
                gen_cfg = GenerationConfig.from_pretrained(cfg_repo, **gen_kw)
                gen_cfg.save_pretrained(str(out_path))

        # Ensure tokenizer (including any cloned chat_template) is saved cleanly.
        self.tokenizer.save_pretrained(str(out_path))

        if not (out_path / "config.json").is_file():
            raise RuntimeError(
                f"vLLM ES checkpoint save produced incomplete directory without config.json: {out_path}"
            )
        return out_path

    def memory_gib(self) -> float | None:
        with contextlib.suppress(Exception):
            import torch

            if torch.cuda.is_available():
                return round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        return None

    def close(self) -> None:
        llm = getattr(self, "_llm", None)
        if llm is not None:
            self._llm = None
            del llm
        with contextlib.suppress(Exception):
            from vllm.distributed.parallel_state import destroy_model_parallel

            destroy_model_parallel()
        gc.collect()
        with contextlib.suppress(Exception):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _resolve_torch_dtype(dtype_name: str, device_type: str) -> Any:
    import torch

    name = (dtype_name or "auto").strip().lower()
    if name in ("bf16", "bfloat16"):
        if device_type == "cuda" and not torch.cuda.is_bf16_supported():
            return torch.float16
        return torch.bfloat16
    if name in ("fp16", "float16"):
        return torch.float16
    if name in ("fp32", "float32"):
        return torch.float32
    if device_type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device_type == "mps":
        return torch.float16
    return torch.float32


class TorchRolloutWorker(BaseRolloutWorker):
    """Transformers + PyTorch rollout worker supporting both Full and LoRA (incl. NF4) ES."""

    def __init__(self, config: WorkerConfig) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = config
        model_path, _ = _resolve_model_path(config.model)
        resume_tok_dir: str | None = None
        if config.resume_adapter_dir:
            cand_dir = Path(config.resume_adapter_dir)
            if (cand_dir / "tokenizer_config.json").is_file() or (cand_dir / "tokenizer.json").is_file():
                resume_tok_dir = str(cand_dir)
        tok_path, _ = _resolve_model_path(config.tokenizer or resume_tok_dir or model_path)

        requested_device = (config.device or "").strip().lower()
        if requested_device:
            if requested_device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("Requested device='cuda' for ES, but CUDA is not available")
            if requested_device == "mps" and not (
                getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
            ):
                raise RuntimeError("Requested device='mps' for ES, but MPS is not available")
            self._device = torch.device(requested_device)
        elif torch.cuda.is_available():
            self._device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self._device = torch.device("mps")
        else:
            self._device = torch.device("cpu")

        compute_dtype = _resolve_torch_dtype(config.dtype, self._device.type)

        self.tokenizer = AutoTokenizer.from_pretrained(
            tok_path,
            trust_remote_code=config.trust_remote_code,
        )
        _apply_cloned_chat_template(
            self.tokenizer,
            config.chat_template,
            trust_remote_code=config.trust_remote_code,
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": config.trust_remote_code,
        }
        use_nf4 = config.quantization == "nf4" and config.param_space == "lora"
        if use_nf4:
            if self._device.type != "cuda":
                raise RuntimeError("quantization='nf4' requires a CUDA device")
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            load_kwargs["device_map"] = {"": self._device}
        else:
            load_kwargs["dtype"] = compute_dtype

        try:
            model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        except TypeError:
            if "dtype" in load_kwargs:
                load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
                model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
            else:
                raise

        if not use_nf4:
            model = model.to(self._device)

        if config.param_space == "lora":
            if config.resume_adapter_dir:
                from peft import PeftModel

                model = PeftModel.from_pretrained(
                    model,
                    str(config.resume_adapter_dir),
                    is_trainable=True,
                )
            else:
                from peft import LoraConfig, get_peft_model

                # Deterministic seeding guarantees every spawned worker initializes
                # bitwise-identical LoRA A/B weights before the first rollout.
                torch.manual_seed(int(config.seed))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(config.seed))

                targets: str | list[str] = (
                    list(config.lora_target_modules)
                    if isinstance(config.lora_target_modules, (list, tuple))
                    else config.lora_target_modules
                )
                peft_cfg = LoraConfig(
                    r=int(config.lora_r),
                    lora_alpha=int(config.lora_alpha),
                    lora_dropout=0.0,
                    target_modules=targets,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                model = get_peft_model(model, peft_cfg)
            # Keep trainable LoRA A/B weights in exact FP32 to guarantee zero drift/underflow.
            for param in model.parameters():
                if param.requires_grad and param.is_floating_point():
                    param.data = param.data.to(dtype=torch.float32)

        model.eval()
        self._model = model
        self._manager = TorchESWeightManager(
            model,
            master_weights="fp32_cpu" if config.param_space == "lora" else config.master_weights,
            noise_mode=config.noise_mode,
            trainable_only=(config.param_space == "lora"),
            sr_seed=int(config.seed),
        )
        self._mps_peak = 0

    def perturb(self, seed: int, sigma: float, sign: float = 1.0) -> None:
        self._manager.perturb(seed=int(seed), sigma=float(sigma), sign=float(sign))

    def restore(self) -> None:
        self._manager.restore()

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: Sequence[str] = (),
        seed: int | None = None,
    ) -> list[str]:
        import torch

        if not prompts:
            return []
        batch_size = max(1, int(self.config.mini_batch_size or self.config.eval_batch_size))
        temp = float(temperature)
        do_sample = temp > 0.0
        outputs_all: list[str] = []

        with torch.inference_mode():
            for chunk_idx, start in enumerate(range(0, len(prompts), batch_size)):
                chunk = list(prompts[start : start + batch_size])
                encoded = self.tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                encoded = {k: v.to(self._device) for k, v in encoded.items()}
                prompt_len = int(encoded["input_ids"].shape[1])

                if seed is not None and do_sample:
                    chunk_seed = (
                        int(seed) if chunk_idx == 0 else splitmix64(int(seed), chunk_idx)
                    ) & 0x7FFFFFFF
                    torch.manual_seed(chunk_seed)
                    if self._device.type == "cuda":
                        torch.cuda.manual_seed_all(chunk_seed)

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": do_sample,
                    "pad_token_id": self.tokenizer.pad_token_id,
                    "eos_token_id": self.tokenizer.eos_token_id,
                    "use_cache": True,
                }
                if do_sample:
                    gen_kwargs["temperature"] = temp
                    gen_kwargs["top_p"] = float(top_p)

                generated = self._model.generate(**encoded, **gen_kwargs)
                new_tokens = generated[:, prompt_len:]
                decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                for text in decoded:
                    outputs_all.append(_truncate_at_stops(text, stop) if stop else text)

        return outputs_all

    def apply_update(
        self,
        tasks: Sequence[tuple[int, float]],
        coeffs: Sequence[float],
        alpha: float,
        population_size: int,
        antithetic: bool = True,
    ) -> str:
        return self._manager.apply_update(
            tasks=tasks,
            coeffs=coeffs,
            alpha=float(alpha),
            population_size=int(population_size),
            antithetic=bool(antithetic),
        )

    def checksum(self) -> str:
        return self._manager.checksum()

    def save_master_state(self, checkpoint_dir: str | Path) -> dict[str, Any]:
        return self._manager.save_master_state(checkpoint_dir)

    def load_master_state(
        self,
        checkpoint_dir: str | Path,
        *,
        sr_step: int | None = None,
    ) -> str:
        loaded = self._manager.load_master_state(checkpoint_dir, sr_step=sr_step)
        if self.config.master_weights == "fp32_cpu" and not loaded:
            raise RuntimeError(
                f"Missing or unreadable ES FP32 master weights in checkpoint {checkpoint_dir}"
            )
        return self._manager.checksum()

    def save_pretrained(self, output_dir: str | Path) -> Path:
        self._manager.restore()
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(str(out_path))
        self.tokenizer.save_pretrained(str(out_path))
        return out_path

    def memory_gib(self) -> float | None:
        import torch

        gib = 1024**3
        if self._device.type == "cuda":
            return round(torch.cuda.max_memory_allocated(self._device) / gib, 2)
        if self._device.type == "mps":
            try:
                self._mps_peak = max(self._mps_peak, int(torch.mps.driver_allocated_memory()))
                return round(self._mps_peak / gib, 2)
            except Exception:  # noqa: BLE001
                return None
        return None

    def close(self) -> None:
        model = getattr(self, "_model", None)
        if model is not None:
            self._model = None
            del model
        self._manager = None  # type: ignore[assignment]
        gc.collect()
        with contextlib.suppress(Exception):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _detect_mlx_nonstandard_hf_layout(
    model: Any,
    model_config: dict[str, Any] | None = None,
    *,
    param_shapes: Sequence[tuple[str, tuple[int, ...]]] | None = None,
) -> list[str]:
    """Detect MLX architectures with non-standard transposed conv weights that break HF export.

    ``mlx_lm`` transposes 1D conv weights (e.g. ``(out, in, k) -> (out, k, in)``) inside
    ``model.sanitize(...)`` on load for architectures like ``mamba``, ``lfm2``, and
    ``qwen3_next``. ``mlx_lm.utils.save_model`` writes MLX's internal layout directly without
    an inverse sanitize transform, which cannot round-trip cleanly to HuggingFace safetensors.
    """
    reasons: list[str] = []
    has_sanitize = callable(getattr(model, "sanitize", None))
    model_type = str((model_config or {}).get("model_type", "")).strip().lower()
    if has_sanitize and model_type in _MLX_TRANSPOSED_CONV_MODEL_TYPES:
        reasons.append(f"model_type={model_type!r} uses MLX sanitize() conv/SSM weight layout")

    if param_shapes is None and hasattr(model, "parameters"):
        try:
            from mlx.utils import tree_flatten

            param_shapes = [
                (str(k), tuple(int(d) for d in getattr(arr, "shape", ())))
                for k, arr in tree_flatten(model.parameters())
            ]
        except Exception:  # noqa: BLE001
            param_shapes = ()

    if has_sanitize and param_shapes:
        for key, shape in param_shapes:
            low = key.lower()
            if (
                "conv" in low
                and low.endswith("weight")
                and len(shape) == 3
                and shape[2] == 1
                and shape[1] > 1
            ):
                # HF depthwise Conv1d uses (out_channels, 1, kernel_size); MLX uses (out, kernel, 1).
                reasons.append(
                    f"transposed MLX conv1d weight {key!r} with shape {shape} "
                    f"(HF expects ({shape[0]}, 1, {shape[1]}))"
                )
                break
    return reasons


def _mlx_stochastic_round(arr_fp32: Any, target_dtype: Any, sr_key: Any) -> Any:
    """Unbiased stochastic rounding from FP32 MLX array to BF16/FP16/FP32."""
    import mlx.core as mx

    if target_dtype == mx.float32:
        return arr_fp32
    if target_dtype == mx.bfloat16:
        bits = arr_fp32.view(mx.uint32)
        rand_low16 = mx.random.randint(0, 1 << 16, shape=bits.shape, dtype=mx.uint32, key=sr_key)
        rounded_bits = (bits + rand_low16) & mx.uint32(0xFFFF0000)
        rounded = rounded_bits.view(mx.float32).astype(mx.bfloat16)
        finite = mx.isfinite(arr_fp32)
        return mx.where(finite, rounded, arr_fp32.astype(mx.bfloat16))
    if target_dtype == mx.float16:
        nearest = arr_fp32.astype(mx.float16)
        nearest_f32 = nearest.astype(mx.float32)
        diff = arr_fp32 - nearest_f32
        # Step 1 ULP in float16 representation toward arr_fp32 via uint16 bit representation.
        bits16 = nearest.view(mx.uint16)
        step_up = (diff > 0) ^ (nearest_f32 < 0)
        adj = mx.where(step_up, bits16 + mx.uint16(1), bits16 - mx.uint16(1))
        other = adj.view(mx.float16)
        other_f32 = other.astype(mx.float32)
        gap = mx.abs(other_f32 - nearest_f32)
        prob = mx.where(gap > 0, mx.clip(mx.abs(diff) / mx.maximum(gap, 1e-38), 0.0, 1.0), 0.0)
        u = mx.random.uniform(shape=arr_fp32.shape, dtype=mx.float32, key=sr_key)
        chosen = mx.where(u < prob, other, nearest)
        finite = mx.isfinite(arr_fp32)
        return mx.where(finite, chosen, nearest)
    return arr_fp32.astype(target_dtype)


class MLXRolloutWorker(BaseRolloutWorker):
    """Apple Silicon MLX rollout worker honoring all ``master_weights`` precision modes."""

    def __init__(self, config: WorkerConfig) -> None:
        import mlx.core as mx
        import mlx_lm
        from mlx.utils import tree_flatten

        if config.master_weights not in MASTER_WEIGHT_MODES:
            raise ValueError(
                f"Unknown master_weights {config.master_weights!r}; "
                f"expected one of {', '.join(MASTER_WEIGHT_MODES)}"
            )

        self.config = config
        self._master_weights = config.master_weights
        model_path, local_dir = _resolve_model_path(config.model)
        self._model_path = model_path
        self._source_model_dir = local_dir

        model, tokenizer, model_config = mlx_lm.load(
            model_path,
            return_config=True,
            trust_remote_code=config.trust_remote_code,
        )
        self._model = model
        self._model_config = dict(model_config) if isinstance(model_config, dict) else {}

        # Honor explicit tokenizer and chat_template overrides before rollouts and save.
        if config.tokenizer:
            from transformers import AutoTokenizer

            tok_path, _ = _resolve_model_path(config.tokenizer)
            hf_tok = AutoTokenizer.from_pretrained(
                tok_path,
                trust_remote_code=config.trust_remote_code,
            )
            wrapped = None
            with contextlib.suppress(Exception):
                from mlx_lm.tokenizer_utils import TokenizerWrapper

                wrapped = TokenizerWrapper(hf_tok)
            if wrapped is not None:
                tokenizer = wrapped
            elif hasattr(tokenizer, "_tokenizer"):
                tokenizer._tokenizer = hf_tok
            else:
                tokenizer = hf_tok

        self.tokenizer = tokenizer
        inner_tok = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        _apply_cloned_chat_template(
            inner_tok,
            config.chat_template,
            trust_remote_code=config.trust_remote_code,
        )

        flat = sorted(tree_flatten(model.parameters()), key=lambda item: item[0])
        self._param_keys: list[str] = []
        self._orig_dtypes: dict[str, Any] = {}
        self._base_weights: dict[str, Any] = {}
        for key, arr in flat:
            if not mx.issubdtype(arr.dtype, mx.floating):
                continue
            self._param_keys.append(key)
            self._orig_dtypes[key] = arr.dtype
            if self._master_weights == "fp32_cpu":
                self._base_weights[key] = arr.astype(mx.float32)
            elif self._master_weights == "bf16_cpu_sr":
                self._base_weights[key] = mx.array(arr)
            # native_inplace: intentionally allocates NO extra full-model base copy.

        if not self._param_keys:
            raise ValueError("No floating-point parameters found in MLX model")

        if self._base_weights:
            mx.eval(*self._base_weights.values())
        self._active_perturbation: tuple[int, float, float] | None = None
        self._sr_step = 0

    def _current_param_map(self) -> dict[str, Any]:
        from mlx.utils import tree_flatten

        return dict(tree_flatten(self._model.parameters()))

    def perturb(self, seed: int, sigma: float, sign: float = 1.0) -> None:
        import mlx.core as mx
        from mlx.utils import tree_unflatten

        if self._active_perturbation is not None:
            self.restore()

        scale = float(sign) * float(sigma)
        updates: list[tuple[str, Any]] = []
        if self._master_weights in ("fp32_cpu", "bf16_cpu_sr"):
            for idx, key in enumerate(self._param_keys):
                base = self._base_weights[key].astype(mx.float32)
                p_seed = derive_param_seed(seed, idx, self.config.noise_mode)
                eps = mx.random.normal(base.shape, dtype=mx.float32, key=mx.random.key(p_seed))
                perturbed = (base + scale * eps).astype(self._orig_dtypes[key])
                updates.append((key, perturbed))
        else:
            # native_inplace: perturb directly on model parameters with no master copy.
            cur = self._current_param_map()
            for idx, key in enumerate(self._param_keys):
                p = cur[key]
                p_seed = derive_param_seed(seed, idx, self.config.noise_mode)
                eps = mx.random.normal(p.shape, dtype=mx.float32, key=mx.random.key(p_seed))
                perturbed = p + (scale * eps).astype(p.dtype)
                updates.append((key, perturbed))

        self._model.update(tree_unflatten(updates))
        mx.eval(self._model.parameters())
        self._active_perturbation = (int(seed), float(sigma), float(sign))

    def restore(self) -> None:
        import mlx.core as mx
        from mlx.utils import tree_unflatten

        if self._active_perturbation is None:
            return

        if self._master_weights in ("fp32_cpu", "bf16_cpu_sr"):
            restored = [
                (key, self._base_weights[key].astype(self._orig_dtypes[key]))
                for key in self._param_keys
            ]
        else:
            seed, sigma, sign = self._active_perturbation
            scale = float(sign) * float(sigma)
            cur = self._current_param_map()
            restored = []
            for idx, key in enumerate(self._param_keys):
                p = cur[key]
                p_seed = derive_param_seed(seed, idx, self.config.noise_mode)
                eps = mx.random.normal(p.shape, dtype=mx.float32, key=mx.random.key(p_seed))
                restored.append((key, p - (scale * eps).astype(p.dtype)))

        self._model.update(tree_unflatten(restored))
        mx.eval(self._model.parameters())
        self._active_perturbation = None

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: Sequence[str] = (),
        seed: int | None = None,
    ) -> list[str]:
        import mlx.core as mx
        import mlx_lm
        from mlx_lm.sample_utils import make_sampler

        if not prompts:
            return []
        prompt_list = list(prompts)
        temp = float(temperature)
        sampler = make_sampler(temp=temp, top_p=float(top_p) if temp > 0.0 else 0.0)
        chunk_size = (
            max(1, int(self.config.mini_batch_size))
            if self.config.mini_batch_size is not None
            else len(prompt_list)
        )

        texts_all: list[str] = []
        for chunk_idx, start in enumerate(range(0, len(prompt_list), chunk_size)):
            chunk = prompt_list[start : start + chunk_size]
            if seed is not None:
                chunk_seed = (
                    int(seed) if chunk_idx == 0 else splitmix64(int(seed), chunk_idx)
                ) & 0xFFFFFFFF
                mx.random.seed(chunk_seed)

            if len(chunk) > 1 and hasattr(mlx_lm, "batch_generate"):
                try:
                    encoded_prompts = [self.tokenizer.encode(p) for p in chunk]
                    response = mlx_lm.batch_generate(
                        self._model,
                        self.tokenizer,
                        encoded_prompts,
                        max_tokens=int(max_new_tokens),
                        sampler=sampler,
                        verbose=False,
                    )
                    texts_all.extend(
                        _truncate_at_stops(text, stop) if stop else text for text in response.texts
                    )
                    continue
                except Exception as exc:  # noqa: BLE001 - fall back to sequential generate
                    logger.debug(
                        "mlx_lm.batch_generate failed (%s); falling back to generate()", exc
                    )

            for prompt in chunk:
                text = mlx_lm.generate(
                    self._model,
                    self.tokenizer,
                    prompt=prompt,
                    max_tokens=int(max_new_tokens),
                    sampler=sampler,
                    verbose=False,
                )
                texts_all.append(_truncate_at_stops(text, stop) if stop else text)
        return texts_all

    def apply_update(
        self,
        tasks: Sequence[tuple[int, float]],
        coeffs: Sequence[float],
        alpha: float,
        population_size: int,
        antithetic: bool = True,
    ) -> str:
        import mlx.core as mx
        from mlx.utils import tree_unflatten

        if self._active_perturbation is not None:
            self.restore()

        folded = fold_antithetic_updates(tasks, coeffs, antithetic=antithetic)
        if not folded or alpha == 0.0:
            return self.checksum()

        step_scale = float(alpha) / float(population_size)
        sr_step_seed = splitmix64(int(self.config.seed), self._sr_step)
        self._sr_step += 1

        cur = self._current_param_map() if self._master_weights == "native_inplace" else None
        for idx, key in enumerate(self._param_keys):
            orig_dtype = self._orig_dtypes[key]
            ref_arr = (
                cur[key]
                if self._master_weights == "native_inplace" and cur is not None
                else self._base_weights[key]
            )
            acc = mx.zeros(ref_arr.shape, dtype=mx.float32)
            for base_seed, net_coeff in folded:
                p_seed = derive_param_seed(base_seed, idx, self.config.noise_mode)
                eps = mx.random.normal(ref_arr.shape, dtype=mx.float32, key=mx.random.key(p_seed))
                acc = acc + float(net_coeff) * eps

            if self._master_weights == "fp32_cpu":
                new_base = self._base_weights[key] + step_scale * acc
                mx.eval(new_base)
                self._base_weights[key] = new_base
                updated = new_base.astype(orig_dtype)
            elif self._master_weights == "bf16_cpu_sr":
                updated_fp32 = self._base_weights[key].astype(mx.float32) + step_scale * acc
                sr_key = mx.random.key(splitmix64(sr_step_seed, idx))
                updated = _mlx_stochastic_round(updated_fp32, orig_dtype, sr_key)
                mx.eval(updated)
                self._base_weights[key] = updated
            else:
                # native_inplace: 1-tensor temporary FP32 accumulator, updated immediately.
                updated = (ref_arr.astype(mx.float32) + step_scale * acc).astype(orig_dtype)
                mx.eval(updated)

            self._model.update(tree_unflatten([(key, updated)]))
            mx.eval(updated)
            del acc

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        return self.checksum()

    def checksum(self) -> str:
        import mlx.core as mx

        hasher = hashlib.sha256()
        total_sq = 0.0
        cur = self._current_param_map()
        for key in self._param_keys:
            arr = cur[key]
            if not bool(mx.all(mx.isfinite(arr)).item()):
                raise RuntimeError(f"Non-finite parameter detected in ES weights ({key!r})")
            arr_f32 = arr.astype(mx.float32)
            param_sq = float(mx.sum(arr_f32 * arr_f32).item())
            if not math.isfinite(param_sq) or param_sq < 0.0:
                raise RuntimeError(f"Non-finite parameter detected in ES weights ({key!r})")
            total_sq += param_sq

            hasher.update(key.encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update(str(tuple(int(d) for d in arr.shape)).encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update(struct.pack("<d", param_sq))

            flat = arr_f32.reshape(-1)
            total = int(flat.size)
            sample_idx = _checksum_sample_indices(total)
            if sample_idx:
                idx_arr = mx.array(sample_idx, dtype=mx.int32)
                samples = mx.take(flat, idx_arr)
                mx.eval(samples)
                hasher.update(_pack_fp32_samples(samples.tolist()))

        return format_weight_digest(hasher.hexdigest(), total_sq)

    def save_master_state(self, checkpoint_dir: str | Path) -> dict[str, Any]:
        self.restore()
        ckpt = Path(checkpoint_dir)
        ckpt.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "master_weights": self._master_weights,
            "sr_step": int(self._sr_step),
            "tp_rank": 0,
            "tp_size": 1,
            "saved_master_file": None,
            "master_weights_files": [],
        }
        if self._master_weights == "fp32_cpu" and self._base_weights:
            import mlx.core as mx

            fname = "es_master_weights.safetensors"
            dest = ckpt / fname
            fd, tmp_name = tempfile.mkstemp(prefix=f".{fname}.", suffix=".tmp", dir=str(ckpt))
            os.close(fd)
            try:
                mx.save_safetensors(tmp_name, self._base_weights)
                os.replace(tmp_name, dest)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)
                raise
            meta["saved_master_file"] = fname
            meta["master_weights_files"] = [fname]
        return meta

    def load_master_state(
        self,
        checkpoint_dir: str | Path,
        *,
        sr_step: int | None = None,
    ) -> str:
        self._active_perturbation = None
        if sr_step is not None:
            self._sr_step = int(sr_step)
        if self._master_weights == "fp32_cpu":
            master_file = Path(checkpoint_dir) / "es_master_weights.safetensors"
            if not master_file.is_file() or master_file.stat().st_size <= 0:
                raise RuntimeError(
                    f"Missing or unreadable ES FP32 master weights in checkpoint {checkpoint_dir}"
                )
            import mlx.core as mx
            from mlx.utils import tree_unflatten

            try:
                loaded = mx.load(str(master_file))
            except Exception as exc:
                raise RuntimeError(
                    f"Missing or unreadable ES FP32 master weights in checkpoint {checkpoint_dir}: "
                    f"{exc}"
                ) from exc
            if not isinstance(loaded, dict):
                raise RuntimeError(f"Corrupted MLX ES master weights file: {master_file}")
            missing = [k for k in self._param_keys if k not in loaded]
            if missing:
                raise RuntimeError(
                    f"MLX ES master weights file {master_file} missing {len(missing)} key(s)"
                )
            model_updates: list[tuple[str, Any]] = []
            for key in self._param_keys:
                arr = loaded[key].astype(mx.float32)
                self._base_weights[key] = arr
                model_updates.append((key, arr.astype(self._orig_dtypes[key])))
            mx.eval(*self._base_weights.values())
            self._model.update(tree_unflatten(model_updates))
            mx.eval(self._model.parameters())
        return self.checksum()

    def save_pretrained(self, output_dir: str | Path) -> Path:
        from mlx_lm.utils import save_config, save_model

        from actuator.errors import ActuatorRefusal

        self.restore()
        incompat_reasons = _detect_mlx_nonstandard_hf_layout(self._model, self._model_config)
        if incompat_reasons:
            raise ActuatorRefusal(
                "MLX ES cannot export this architecture cleanly to HuggingFace safetensors "
                f"without an inverse sanitize transform ({'; '.join(incompat_reasons)}). "
                "Re-run with rollout_backend='torch' to produce standard HuggingFace checkpoints.",
                code="model_unsupported",
            )

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        save_model(out_path, self._model)
        if self._model_config:
            save_config(dict(self._model_config), out_path / "config.json")
        elif not (out_path / "config.json").is_file():
            with contextlib.suppress(Exception):
                from transformers import AutoConfig

                AutoConfig.from_pretrained(
                    self._model_path,
                    trust_remote_code=self.config.trust_remote_code,
                ).save_pretrained(str(out_path))

        # Save tokenizer (mlx_lm wraps a HF tokenizer under `_tokenizer` or exposes save_pretrained).
        inner_tok = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        if hasattr(inner_tok, "save_pretrained"):
            inner_tok.save_pretrained(str(out_path))
        elif hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(str(out_path))

        # Copy any auxiliary tokenizer/config metadata from local source dir if missing.
        if self._source_model_dir is not None and self._source_model_dir.is_dir():
            for entry in self._source_model_dir.iterdir():
                if not entry.is_file():
                    continue
                if any(
                    fnmatch.fnmatch(entry.name, pat)
                    for pat in ("*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken")
                ):
                    if entry.name == "model.safetensors.index.json":
                        continue
                    dest = out_path / entry.name
                    if not dest.exists():
                        shutil.copy2(entry, dest)
        return out_path

    def memory_gib(self) -> float | None:
        with contextlib.suppress(Exception):
            import mlx.core as mx

            if hasattr(mx, "get_peak_memory"):
                return round(float(mx.get_peak_memory()) / (1024**3), 2)
        return None

    def close(self) -> None:
        self._model = None
        self._base_weights.clear()
        gc.collect()
        with contextlib.suppress(Exception):
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()


def build_worker(config: WorkerConfig) -> BaseRolloutWorker:
    """Instantiate the concrete rollout worker for ``config.backend``."""
    backend = config.backend.strip().lower()
    if backend == "vllm":
        return VLLMRolloutWorker(config)
    if backend == "torch":
        return TorchRolloutWorker(config)
    if backend == "mlx":
        return MLXRolloutWorker(config)
    raise ValueError(f"Unsupported ES rollout backend {config.backend!r}")


# ---------------------------------------------------------------------------
# Multi-GPU spawned worker pool (Zero Ray, dynamic task queue)
# ---------------------------------------------------------------------------


def _available_gpu_ids() -> list[str]:
    """Return the visible CUDA GPU IDs in order, respecting ``CUDA_VISIBLE_DEVICES``."""
    env_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env_vis is not None and env_vis.strip():
        return [tok.strip() for tok in env_vis.split(",") if tok.strip()]
    with contextlib.suppress(Exception):
        import torch

        count = int(torch.cuda.device_count())
        if count > 0:
            return [str(i) for i in range(count)]
    return []


def _spawned_worker_main(
    worker_id: int,
    gpu_slice: str | None,
    config: WorkerConfig,
    task_queue: Any,
    control_queue: Any,
    result_queue: Any,
) -> None:
    """Entrypoint for a spawned ES worker process."""
    if gpu_slice is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_slice
    if config.backend == "vllm":
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    worker: BaseRolloutWorker | None = None
    try:
        worker = build_worker(config)
        result_queue.put(("ready", worker_id, worker.checksum()))

        while True:
            cmd = control_queue.get()
            tag = cmd[0]

            if tag == "shutdown":
                break

            if tag == "start_single_turn_round":
                # Pull dynamically from the shared task queue until END_ROUND sentinel.
                while True:
                    item = task_queue.get()
                    if item[0] == "end_round":
                        break
                    _, member_id, seed, sigma, sign, prompts, gen_kwargs = item
                    worker.perturb(seed=seed, sigma=sigma, sign=sign)
                    try:
                        completions = worker.generate(prompts, **gen_kwargs)
                    finally:
                        worker.restore()
                    result_queue.put(("rollout_ok", worker_id, member_id, completions))
                result_queue.put(("round_done", worker_id))

            elif tag == "begin_member":
                _, member_id, seed, sigma, sign, prompts, gen_kwargs = cmd
                worker.perturb(seed=seed, sigma=sigma, sign=sign)
                completions = worker.generate(prompts, **gen_kwargs)
                result_queue.put(("turn_ok", worker_id, member_id, completions))

            elif tag == "continue_member":
                _, member_id, prompts, gen_kwargs = cmd
                completions = worker.generate(prompts, **gen_kwargs)
                result_queue.put(("turn_ok", worker_id, member_id, completions))

            elif tag == "end_member":
                worker.restore()
                result_queue.put(("member_ended", worker_id))

            elif tag == "generate_base":
                _, prompts, gen_kwargs = cmd
                worker.restore()
                completions = worker.generate(prompts, **gen_kwargs)
                result_queue.put(("base_ok", worker_id, completions))

            elif tag == "update":
                _, tasks, coeffs, alpha, population_size, antithetic = cmd
                cs = worker.apply_update(
                    tasks=tasks,
                    coeffs=coeffs,
                    alpha=alpha,
                    population_size=population_size,
                    antithetic=antithetic,
                )
                result_queue.put(("update_ok", worker_id, cs, worker.memory_gib()))

            elif tag == "checksum":
                result_queue.put(("checksum_ok", worker_id, worker.checksum()))

            elif tag == "save":
                _, output_dir = cmd
                saved = worker.save_pretrained(output_dir)
                result_queue.put(("save_ok", worker_id, str(saved)))

            elif tag == "save_master_state":
                _, checkpoint_dir = cmd
                meta = worker.save_master_state(checkpoint_dir)
                result_queue.put(("save_master_ok", worker_id, meta))

            elif tag == "load_master_state":
                _, checkpoint_dir, sr_step = cmd
                cs = worker.load_master_state(checkpoint_dir, sr_step=sr_step)
                result_queue.put(("load_master_ok", worker_id, cs))

            else:
                raise RuntimeError(f"Unknown ES worker command: {tag!r}")
    except BaseException:  # noqa: BLE001 - report any crash cleanly back to coordinator
        with contextlib.suppress(Exception):
            result_queue.put(("error", worker_id, traceback.format_exc()))
    finally:
        if worker is not None:
            with contextlib.suppress(Exception):
                worker.close()
        for q in (task_queue, control_queue):
            with contextlib.suppress(Exception):
                q.cancel_join_thread()
            with contextlib.suppress(Exception):
                q.close()


def _recv_with_health_check(
    resp_q: Any,
    procs: Sequence[Any],
    stop_check: Callable[[], bool] | None = None,
    *,
    timeout: float = _DEFAULT_POLL_TIMEOUT_S,
    context: str = "worker communication",
) -> Any:
    """Poll ``resp_q`` with a bounded timeout while monitoring worker liveness and stop signals.

    Prevents indefinite hangs whenever a worker dies from OOM, SIGKILL, segfault, or an
    uncaught crash before pushing to ``resp_q``.
    """
    poll_s = max(0.05, float(timeout))
    while True:
        try:
            return resp_q.get(timeout=poll_s)
        except queue.Empty:
            pass

        for idx, proc in enumerate(procs):
            if not proc.is_alive():
                # Drain once in case the worker posted an error message immediately before exit.
                with contextlib.suppress(queue.Empty):
                    return resp_q.get_nowait()
                raise RuntimeError(
                    f"ES worker {idx} died (exitcode={proc.exitcode}) during {context}"
                )

        if stop_check is not None and stop_check():
            raise InterruptedError(f"ES worker wait interrupted during {context}")


class ESWorkerPool:
    """Manages 1 in-process worker or ``K`` spawned multi-GPU ES rollout workers.

    Features:
    - Zero IPC overhead when ``num_workers == 1`` (runs in-process).
    - Dynamic work-stealing task queue when ``num_workers > 1`` (no straggler barriers).
    - Deterministic parallel local weight updates with exact content-digest parity assertions.
    - Bounded health-checked queue reads and guaranteed clean teardown on worker death/exit.
    """

    def __init__(
        self,
        config: WorkerConfig,
        *,
        num_workers: int = 1,
        stop_check: Callable[[], bool] | None = None,
        poll_timeout_s: float = _DEFAULT_POLL_TIMEOUT_S,
    ) -> None:
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        self.config = config
        self.num_workers = int(num_workers)
        self._stop_check = stop_check
        self._poll_timeout_s = float(poll_timeout_s)
        self._closed = False
        self._local_worker: BaseRolloutWorker | None = None
        self._procs: list[Any] = []
        self._task_queue: Any = None
        self._control_queues: list[Any] = []
        self._result_queue: Any = None
        self._tokenizer: Any = None
        self._last_memory_gib: float | None = None

        if self.num_workers == 1:
            self._local_worker = build_worker(config)
            self._tokenizer = getattr(self._local_worker, "tokenizer", None)
        else:
            self._start_pool()

        atexit.register(self.shutdown)

    def _recv(self, *, context: str) -> Any:
        """Read one response with liveness polling; shut down all workers on failure."""
        try:
            return _recv_with_health_check(
                self._result_queue,
                self._procs,
                self._stop_check,
                timeout=self._poll_timeout_s,
                context=context,
            )
        except BaseException:
            self.shutdown()
            raise

    @property
    def tokenizer(self) -> Any:
        """Return the loaded tokenizer for prompt formatting in the coordinator."""
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            resume_tok_dir: str | None = None
            if self.config.resume_adapter_dir:
                cand_dir = Path(self.config.resume_adapter_dir)
                if (cand_dir / "tokenizer_config.json").is_file() or (
                    cand_dir / "tokenizer.json"
                ).is_file():
                    resume_tok_dir = str(cand_dir)
            tok_path, _ = _resolve_model_path(
                self.config.tokenizer or resume_tok_dir or self.config.model
            )
            self._tokenizer = AutoTokenizer.from_pretrained(
                tok_path,
                trust_remote_code=self.config.trust_remote_code,
            )
            _apply_cloned_chat_template(
                self._tokenizer,
                self.config.chat_template,
                trust_remote_code=self.config.trust_remote_code,
            )
        return self._tokenizer

    def _start_pool(self) -> None:
        gpu_ids = _available_gpu_ids()
        needed = self.num_workers * int(self.config.tp_size)
        if gpu_ids and len(gpu_ids) < needed:
            raise RuntimeError(
                f"ESWorkerPool requested num_workers={self.num_workers} x tp_size={self.config.tp_size} "
                f"({needed} GPUs), but only {len(gpu_ids)} visible CUDA GPU(s) were found: {gpu_ids}"
            )

        ctx = multiprocessing.get_context("spawn")
        self._task_queue = ctx.Queue()
        self._result_queue = ctx.Queue()
        self._control_queues = [ctx.Queue() for _ in range(self.num_workers)]

        try:
            for worker_id in range(self.num_workers):
                gpu_slice: str | None = None
                if gpu_ids:
                    start = worker_id * int(self.config.tp_size)
                    end = start + int(self.config.tp_size)
                    gpu_slice = ",".join(gpu_ids[start:end])
                proc = ctx.Process(
                    target=_spawned_worker_main,
                    args=(
                        worker_id,
                        gpu_slice,
                        self.config,
                        self._task_queue,
                        self._control_queues[worker_id],
                        self._result_queue,
                    ),
                    name=f"actuator-es-worker-{worker_id}",
                    daemon=False,
                )
                proc.start()
                self._procs.append(proc)
        except BaseException:
            self.shutdown()
            raise

        # Wait for all workers to initialize and confirm identical base weights.
        checksums: dict[int, str] = {}
        try:
            for _ in range(self.num_workers):
                msg = self._recv(context="startup")
                if msg[0] == "error":
                    raise RuntimeError(f"ES worker {msg[1]} failed during startup:\n{msg[2]}")
                if msg[0] != "ready":
                    raise RuntimeError(f"Unexpected startup message from ES worker: {msg!r}")
                checksums[int(msg[1])] = str(msg[2])
        except BaseException:
            self.shutdown()
            raise

        self._assert_checksum_parity(checksums, context="startup")

    def _assert_checksum_parity(self, checksums: dict[int, str], *, context: str) -> str:
        values = [str(checksums[i]) for i in sorted(checksums)]
        if not values:
            return ""
        ref = values[0]
        if any(val != ref for val in values[1:]):
            self.shutdown()
            raise RuntimeError(
                f"ES worker weight divergence detected ({context}): digests={checksums}"
            )
        return ref

    def evaluate_single_turn(
        self,
        tasks: Sequence[tuple[int, float]],
        prompts: Sequence[str],
        *,
        sigma: float,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: Sequence[str] = (),
        gen_seed: int | None = None,
    ) -> list[list[str]]:
        """Evaluate all ``len(tasks)`` perturbations on ``prompts`` and return completions per member."""
        prompt_list = list(prompts)
        gen_kwargs = {
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stop": tuple(stop),
            "seed": gen_seed,
        }

        if self._local_worker is not None:
            results: list[list[str]] = []
            for seed, sign in tasks:
                self._local_worker.perturb(seed=int(seed), sigma=float(sigma), sign=float(sign))
                try:
                    completions = self._local_worker.generate(prompt_list, **gen_kwargs)
                finally:
                    self._local_worker.restore()
                results.append(completions)
            return results

        # Multi-GPU dynamic work-stealing round with a bounded in-flight window so we never
        # flood the OS pipe buffer with all N population payloads upfront (which can block the
        # Queue feeder thread on worker death).
        for q in self._control_queues:
            q.put(("start_single_turn_round",))

        n_tasks = len(tasks)
        max_in_flight = max(2, 2 * self.num_workers)
        next_task_idx = 0
        in_flight = 0
        end_sent = False

        def _enqueue_up_to_window() -> None:
            nonlocal next_task_idx, in_flight, end_sent
            while next_task_idx < n_tasks and in_flight < max_in_flight:
                seed, sign = tasks[next_task_idx]
                self._task_queue.put(
                    (
                        "task",
                        next_task_idx,
                        int(seed),
                        float(sigma),
                        float(sign),
                        prompt_list,
                        gen_kwargs,
                    )
                )
                next_task_idx += 1
                in_flight += 1
            if next_task_idx >= n_tasks and not end_sent:
                for _ in range(self.num_workers):
                    self._task_queue.put(("end_round",))
                end_sent = True

        _enqueue_up_to_window()

        completions_by_member: list[list[str] | None] = [None] * n_tasks
        workers_done = 0
        while workers_done < self.num_workers:
            msg = self._recv(context="single-turn rollout")
            tag = msg[0]
            if tag == "error":
                self.shutdown()
                raise RuntimeError(f"ES worker {msg[1]} crashed during rollout:\n{msg[2]}")
            if tag == "rollout_ok":
                _, _wid, member_id, completions = msg
                completions_by_member[int(member_id)] = completions
                in_flight = max(0, in_flight - 1)
                _enqueue_up_to_window()
            elif tag == "round_done":
                workers_done += 1
            else:
                self.shutdown()
                raise RuntimeError(f"Unexpected message during ES rollout round: {msg!r}")

        return [c if c is not None else [""] * len(prompt_list) for c in completions_by_member]

    def evaluate_multi_turn(
        self,
        tasks: Sequence[tuple[int, float]],
        *,
        sigma: float,
        init_member: Callable[[int], list[str]],
        step_member: Callable[[int, list[str]], tuple[list[str], bool]],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: Sequence[str] = (),
        iter_seed: int = 0,
    ) -> None:
        """Drive interactive multi-turn episodes across ``len(tasks)`` perturbations.

        ``init_member(member_id)`` initializes episode states in the coordinator and returns the
        initial prompts for turn 0. ``step_member(member_id, completions)`` advances the active
        episodes and returns ``(next_prompts, all_done)``. Runs in-process when ``num_workers == 1``
        and interleaves ``K`` active members concurrently across ``K`` GPUs when ``num_workers > 1``.
        """
        base_gen = {
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stop": tuple(stop),
        }

        if self._local_worker is not None:
            for member_id, (seed, sign) in enumerate(tasks):
                self._local_worker.perturb(seed=int(seed), sigma=float(sigma), sign=float(sign))
                try:
                    prompts = init_member(member_id)
                    turn = 0
                    while prompts:
                        turn_seed = splitmix64(iter_seed, turn) if temperature > 0.0 else None
                        completions = self._local_worker.generate(
                            prompts, **base_gen, seed=turn_seed
                        )
                        prompts, done = step_member(member_id, completions)
                        turn += 1
                        if done:
                            break
                finally:
                    self._local_worker.restore()
            return

        # Multi-GPU concurrent turn-interleaved execution (up to K members active at once).
        pending = list(range(len(tasks)))
        active_workers: dict[int, tuple[int, int]] = {}  # worker_id -> (member_id, turn_idx)
        ending_workers = 0

        def _dispatch(worker_id: int) -> None:
            while pending:
                member_id = pending.pop(0)
                prompts = init_member(member_id)
                if not prompts:
                    continue
                seed, sign = tasks[member_id]
                turn_seed = splitmix64(iter_seed, 0) if temperature > 0.0 else None
                self._control_queues[worker_id].put(
                    (
                        "begin_member",
                        member_id,
                        int(seed),
                        float(sigma),
                        float(sign),
                        prompts,
                        {**base_gen, "seed": turn_seed},
                    )
                )
                active_workers[worker_id] = (member_id, 0)
                return

        for wid in range(self.num_workers):
            _dispatch(wid)

        while active_workers or ending_workers > 0:
            msg = self._recv(context="multi-turn rollout")
            tag = msg[0]
            if tag == "error":
                self.shutdown()
                raise RuntimeError(f"ES worker {msg[1]} crashed during multi-turn rollout:\n{msg[2]}")
            if tag == "member_ended":
                wid = int(msg[1])
                ending_workers -= 1
                _dispatch(wid)
            elif tag == "turn_ok":
                _, wid, member_id, completions = msg
                wid = int(wid)
                _, turn = active_workers.pop(wid)
                next_prompts, done = step_member(int(member_id), completions)
                if done or not next_prompts:
                    self._control_queues[wid].put(("end_member", int(member_id)))
                    ending_workers += 1
                else:
                    next_turn = turn + 1
                    turn_seed = splitmix64(iter_seed, next_turn) if temperature > 0.0 else None
                    self._control_queues[wid].put(
                        (
                            "continue_member",
                            int(member_id),
                            next_prompts,
                            {**base_gen, "seed": turn_seed},
                        )
                    )
                    active_workers[wid] = (int(member_id), next_turn)
            else:
                self.shutdown()
                raise RuntimeError(f"Unexpected message during multi-turn ES rollout: {msg!r}")

    def generate_base(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: Sequence[str] = (),
        seed: int | None = None,
    ) -> list[str]:
        """Generate completions from the current unperturbed weights (for evaluation)."""
        gen_kwargs = {
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stop": tuple(stop),
            "seed": seed,
        }
        if self._local_worker is not None:
            self._local_worker.restore()
            return self._local_worker.generate(list(prompts), **gen_kwargs)

        self._control_queues[0].put(("generate_base", list(prompts), gen_kwargs))
        msg = self._recv(context="base eval")
        if msg[0] == "error":
            self.shutdown()
            raise RuntimeError(f"ES worker {msg[1]} crashed during eval:\n{msg[2]}")
        if msg[0] != "base_ok":
            self.shutdown()
            raise RuntimeError(f"Unexpected message during base eval: {msg!r}")
        return list(msg[2])

    def apply_update(
        self,
        tasks: Sequence[tuple[int, float]],
        coeffs: Sequence[float],
        alpha: float,
        population_size: int,
        antithetic: bool = True,
    ) -> str:
        """Apply the deterministic update across all workers and verify content-digest parity."""
        if self._local_worker is not None:
            cs = self._local_worker.apply_update(
                tasks=tasks,
                coeffs=coeffs,
                alpha=alpha,
                population_size=population_size,
                antithetic=antithetic,
            )
            self._last_memory_gib = self._local_worker.memory_gib()
            return cs

        payload = (
            "update",
            [(int(s), float(sign)) for s, sign in tasks],
            [float(c) for c in coeffs],
            float(alpha),
            int(population_size),
            bool(antithetic),
        )
        for q in self._control_queues:
            q.put(payload)

        checksums: dict[int, str] = {}
        peak_mem: float | None = None
        for _ in range(self.num_workers):
            msg = self._recv(context="update")
            if msg[0] == "error":
                self.shutdown()
                raise RuntimeError(f"ES worker {msg[1]} crashed during update:\n{msg[2]}")
            if msg[0] != "update_ok":
                self.shutdown()
                raise RuntimeError(f"Unexpected message during update: {msg!r}")
            checksums[int(msg[1])] = str(msg[2])
            mem = msg[3]
            if isinstance(mem, (int, float)):
                peak_mem = float(mem) if peak_mem is None else max(peak_mem, float(mem))

        self._last_memory_gib = peak_mem
        return self._assert_checksum_parity(checksums, context="update")

    def verify_parity(self) -> str:
        """Verify that every worker holds identical weight content digests."""
        if self._local_worker is not None:
            return self._local_worker.checksum()
        for q in self._control_queues:
            q.put(("checksum",))
        checksums: dict[int, str] = {}
        for _ in range(self.num_workers):
            msg = self._recv(context="parity check")
            if msg[0] == "error":
                self.shutdown()
                raise RuntimeError(f"ES worker {msg[1]} crashed during checksum:\n{msg[2]}")
            if msg[0] != "checksum_ok":
                self.shutdown()
                raise RuntimeError(f"Unexpected message during checksum: {msg!r}")
            checksums[int(msg[1])] = str(msg[2])
        return self._assert_checksum_parity(checksums, context="parity_check")

    def save_master_state(self, checkpoint_dir: str | Path) -> dict[str, Any]:
        """Persist rolling FP32 master weights + ``sr_step`` from worker 0."""
        ckpt = Path(checkpoint_dir)
        if self._local_worker is not None:
            return self._local_worker.save_master_state(ckpt)
        self._control_queues[0].put(("save_master_state", str(ckpt)))
        msg = self._recv(context="save_master_state")
        if msg[0] == "error":
            self.shutdown()
            raise RuntimeError(f"ES worker 0 crashed during save_master_state:\n{msg[2]}")
        if msg[0] != "save_master_ok":
            self.shutdown()
            raise RuntimeError(f"Unexpected message during save_master_state: {msg!r}")
        return dict(msg[2]) if isinstance(msg[2], dict) else {"sr_step": 0}

    def load_master_state(
        self,
        checkpoint_dir: str | Path,
        *,
        sr_step: int | None = None,
    ) -> str:
        """Restore rolling FP32 master weights + ``sr_step`` across ALL workers."""
        ckpt = Path(checkpoint_dir)
        if self.config.master_weights == "fp32_cpu":
            state_path = ckpt / "es_state.json"
            if state_path.is_file():
                try:
                    state_data = json.loads(state_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise RuntimeError(
                        f"Missing or unreadable ES FP32 master weights in checkpoint {ckpt}: "
                        f"unreadable es_state.json ({exc})"
                    ) from exc
                if isinstance(state_data, dict):
                    master_files = state_data.get("master_weights_files")
                    if isinstance(master_files, list):
                        for rel_name in master_files:
                            p = ckpt / str(rel_name)
                            if not p.is_file() or p.stat().st_size <= 0:
                                raise RuntimeError(
                                    f"Missing or unreadable ES FP32 master weights in checkpoint "
                                    f"{ckpt}: {rel_name} is missing or empty"
                                )
        if self._local_worker is not None:
            return self._local_worker.load_master_state(ckpt, sr_step=sr_step)
        for q in self._control_queues:
            q.put(("load_master_state", str(ckpt), sr_step))
        checksums: dict[int, str] = {}
        for _ in range(self.num_workers):
            msg = self._recv(context="load_master_state")
            if msg[0] == "error":
                self.shutdown()
                raise RuntimeError(
                    f"ES worker {msg[1]} crashed during load_master_state:\n{msg[2]}"
                )
            if msg[0] != "load_master_ok":
                self.shutdown()
                raise RuntimeError(f"Unexpected message during load_master_state: {msg!r}")
            checksums[int(msg[1])] = str(msg[2])
        return self._assert_checksum_parity(checksums, context="load_master_state")

    def save_pretrained(self, output_dir: str | Path) -> Path:
        """Save current unperturbed weights + tokenizer from worker 0."""
        out_path = Path(output_dir)
        if self._local_worker is not None:
            return self._local_worker.save_pretrained(out_path)
        self._control_queues[0].put(("save", str(out_path)))
        msg = self._recv(context="save")
        if msg[0] == "error":
            self.shutdown()
            raise RuntimeError(f"ES worker 0 crashed during save:\n{msg[2]}")
        if msg[0] != "save_ok":
            self.shutdown()
            raise RuntimeError(f"Unexpected message during save: {msg!r}")
        return Path(msg[2])

    def memory_gib(self) -> float | None:
        if self._local_worker is not None:
            return self._local_worker.memory_gib()
        return self._last_memory_gib

    def _close_queues(self) -> None:
        """Cancel feeder-thread joins and close all multiprocessing queues so exit never hangs."""
        queues: list[Any] = []
        if self._task_queue is not None:
            queues.append(self._task_queue)
            self._task_queue = None
        if self._result_queue is not None:
            queues.append(self._result_queue)
            self._result_queue = None
        if self._control_queues:
            queues.extend(self._control_queues)
            self._control_queues.clear()
        for q in queues:
            with contextlib.suppress(Exception):
                q.cancel_join_thread()
            with contextlib.suppress(Exception):
                q.close()

    def shutdown(self) -> None:
        """Idempotently shut down all workers without leaving orphaned GPU processes."""
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            atexit.unregister(self.shutdown)

        try:
            if self._local_worker is not None:
                try:
                    self._local_worker.close()
                finally:
                    self._local_worker = None

            any_dead = any(not proc.is_alive() for proc in self._procs)
            for idx, q in enumerate(self._control_queues):
                if idx < len(self._procs) and self._procs[idx].is_alive():
                    with contextlib.suppress(Exception):
                        q.put_nowait(("shutdown",))

            join_timeout = 2.0 if any_dead else 15.0
            for proc in self._procs:
                with contextlib.suppress(Exception):
                    proc.join(timeout=join_timeout)
                if proc.is_alive():
                    with contextlib.suppress(Exception):
                        proc.terminate()
                        proc.join(timeout=5.0)
                if proc.is_alive():
                    with contextlib.suppress(Exception):
                        proc.kill()
                        proc.join(timeout=2.0)
            self._procs.clear()
        finally:
            self._close_queues()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: types.TracebackType | None,
    ) -> None:
        self.shutdown()

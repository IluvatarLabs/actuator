"""vLLM worker extension for zero-Ray, zero-NCCL Evolution Strategies.

Mixed into vLLM's GPU worker via ``worker_extension_cls="actuator.adapters.es.vllm_ext.ActuatorESWorkerExtension"``
and driven through ``LLM.collective_rpc(...)``. Works with vLLM v0 and v1 engines (0.15–0.35+),
supports all three precision modes (``fp32_cpu``, ``bf16_cpu_sr``, ``native_inplace``), and
exports vLLM's fused/TP-sharded weights cleanly back to standard HuggingFace ``safetensors``
checkpoints so every saved checkpoint works directly with ``transformers``, ``vllm``, and
Actuator's evaluation/export pipeline.

Zero third-party imports at module top-level: ``torch``, ``vllm``, and ``safetensors`` are
imported lazily inside worker methods.
"""

from __future__ import annotations

import fnmatch
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.es.perturbation import TorchESWeightManager

__all__ = [
    "ActuatorESWorkerExtension",
    "unfuse_vllm_state_dict",
]

_MAX_SHARD_BYTES = 4 * 1024**3  # 4 GiB HuggingFace standard shard target
_CONFIG_AND_TOKENIZER_PATTERNS: tuple[str, ...] = (
    "*.json",
    "*.jinja",
    "*.txt",
    "*.model",
    "*.tiktoken",
    "*.py",
)
_EXCLUDED_COPY_NAMES: frozenset[str] = frozenset(
    {
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    }
)


def _resolve_vllm_model(worker: Any) -> Any:
    """Locate the underlying ``torch.nn.Module`` on a vLLM v0 or v1 worker."""
    runner = getattr(worker, "model_runner", None)
    if runner is not None:
        model = getattr(runner, "model", None)
        if model is not None:
            return model
        get_model = getattr(runner, "get_model", None)
        if callable(get_model):
            model = get_model()
            if model is not None:
                return model
    model = getattr(worker, "model", None)
    if model is not None:
        return model
    raise RuntimeError(
        "ActuatorESWorkerExtension could not locate model on vLLM worker "
        f"({type(worker).__name__})"
    )


def _tp_info(expected_tp_size: int = 1) -> tuple[int, int, Any]:
    """Return ``(tp_rank, tp_size, tp_group)`` for vLLM tensor-parallel workers.

    Gracefully falls back to ``(0, 1, None)`` only for single-GPU / non-distributed
    workers (``expected_tp_size <= 1``). Whenever ``tp_size > 1`` or ``expected_tp_size > 1``
    and the vLLM TP group cannot be resolved, raises :class:`RuntimeError` loudly instead of
    silently collapsing every rank to rank 0.
    """
    expected = int(expected_tp_size)
    try:
        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            get_tp_group,
        )
    except ImportError as exc:
        if expected > 1:
            raise RuntimeError(
                f"vLLM tensor-parallel discovery failed for tp_size={expected}: {exc}"
            ) from exc
        return 0, 1, None

    try:
        tp_size = int(get_tensor_model_parallel_world_size())
    except Exception as exc:
        if expected > 1:
            raise RuntimeError(
                f"vLLM tensor-parallel world size unavailable for tp_size={expected}: {exc}"
            ) from exc
        return 0, 1, None

    if tp_size <= 1:
        if expected > 1:
            raise RuntimeError(
                f"Expected vLLM tp_size={expected}, but parallel_state reported tp_size={tp_size}"
            )
        return 0, 1, None

    try:
        tp_rank = int(get_tensor_model_parallel_rank())
        tp_group = get_tp_group()
    except Exception as exc:
        raise RuntimeError(
            f"vLLM TP group/rank resolution failed for tp_size={tp_size}: {exc}"
        ) from exc

    if tp_group is None:
        raise RuntimeError(f"vLLM get_tp_group() returned None for tp_size={tp_size}")
    return tp_rank, tp_size, tp_group


def _all_gather_tensor(tensor: Any, *, dim: int, tp_size: int, tp_group: Any) -> Any:
    """All-gather a TP-sharded tensor along ``dim`` and return the full tensor on CPU."""
    import torch

    if tp_size <= 1:
        return tensor.detach().cpu()

    if tp_group is None:
        raise RuntimeError(f"Cannot all-gather TP tensor with tp_size={tp_size} and tp_group=None")

    dist_group = getattr(tp_group, "device_group", None) or getattr(tp_group, "cpu_group", None)
    if dist_group is None:
        if hasattr(torch.distributed, "ProcessGroup") and isinstance(
            tp_group, torch.distributed.ProcessGroup
        ):
            dist_group = tp_group
        else:
            raise RuntimeError(
                f"vLLM TP group ({type(tp_group).__name__}) exposes neither device_group "
                "nor cpu_group for all_gather"
            )

    local = tensor.detach().contiguous()
    gathered = [torch.empty_like(local) for _ in range(tp_size)]
    torch.distributed.all_gather(gathered, local, group=dist_group)
    full = torch.cat(gathered, dim=dim)
    return full.cpu()


_ROW_PARALLEL_CLASSES: frozenset[str] = frozenset({"RowParallelLinear"})
_COL_PARALLEL_CLASSES: frozenset[str] = frozenset(
    {
        "ColumnParallelLinear",
        "QKVParallelLinear",
        "MergedColumnParallelLinear",
    }
)
_VOCAB_PARALLEL_CLASSES: frozenset[str] = frozenset(
    {"VocabParallelEmbedding", "ParallelLMHead"}
)
_REPLICATED_CLASSES: frozenset[str] = frozenset({"ReplicatedLinear"})


def _mro_names(module: Any) -> set[str]:
    if module is None:
        return set()
    return {cls.__name__ for cls in type(module).__mro__}


def _module_tp_sharding(module: Any, leaf: str, param: Any) -> tuple[str, int | None]:
    """Classify a parameter's vLLM TP sharding semantics from its owning module class.

    Returns ``(kind, gather_dim)`` where ``kind`` is one of ``"row"``, ``"col"``,
    ``"vocab"``, or ``"replicated"``.
    """
    names = _mro_names(module)
    if names & _REPLICATED_CLASSES:
        return "replicated", None

    if names & _ROW_PARALLEL_CLASSES:
        if leaf == "weight":
            in_dim = getattr(param, "input_dim", None)
            dim = in_dim if isinstance(in_dim, int) and 0 <= in_dim < param.ndim else min(1, param.ndim - 1)
            return "row", dim
        # RowParallelLinear bias is added after all-reduce and is replicated across TP ranks.
        return "replicated", None

    if names & _VOCAB_PARALLEL_CLASSES:
        if leaf in ("weight", "bias") and param.ndim >= 1:
            return "vocab", 0
        return "replicated", None

    if names & _COL_PARALLEL_CLASSES:
        if leaf in ("weight", "bias") and param.ndim >= 1:
            out_dim = getattr(param, "output_dim", None)
            dim = out_dim if isinstance(out_dim, int) and 0 <= out_dim < param.ndim else 0
            return "col", dim
        return "replicated", None

    return "replicated", None


def _sharded_param_names(model: Any, tp_size: int) -> frozenset[str]:
    """Return the set of parameter names sharded across TP ranks (empty when ``tp_size <= 1``)."""
    if int(tp_size) <= 1:
        return frozenset()
    modules_by_name = dict(model.named_modules())
    sharded: set[str] = set()
    for full_name, param in model.named_parameters():
        if not param.is_floating_point():
            continue
        parts = full_name.rsplit(".", 1)
        mod_prefix = parts[0] if len(parts) == 2 else ""
        leaf = parts[-1]
        module = modules_by_name.get(mod_prefix)
        kind, _dim = _module_tp_sharding(module, leaf, param)
        if kind != "replicated":
            sharded.add(full_name)
    return frozenset(sharded)


def _kv_head_replicas(module: Any, tp_size: int) -> int:
    """Return how many TP ranks hold identical copies of each KV head in ``QKVParallelLinear``."""
    if tp_size <= 1 or module is None:
        return 1
    if "QKVParallelLinear" not in _mro_names(module):
        return 1
    explicit = getattr(module, "num_kv_head_replicas", None)
    if isinstance(explicit, int) and explicit > 1 and tp_size % explicit == 0:
        return explicit
    total_kv = getattr(module, "total_num_kv_heads", None)
    if (
        isinstance(total_kv, int)
        and total_kv > 0
        and tp_size > total_kv
        and tp_size % total_kv == 0
    ):
        return tp_size // total_kv
    return 1


def _qkv_slice_metadata(
    model: Any,
    tp_rank: int,
    tp_size: int,
) -> dict[str, tuple[int, int, int, int]]:
    """Build Q/KV slice seeding metadata for ``QKVParallelLinear`` with replicated KV heads.

    When ``tp_size > total_num_kv_heads``, vLLM replicates each KV head across
    ``replica_size = tp_size // total_num_kv_heads`` consecutive TP ranks. Returns
    ``{param_name: (q_rows, kv_rows, q_shard_id, kv_shard_id)}`` where ``q_shard_id = tp_rank``
    and ``kv_shard_id = tp_rank // replica_size`` so every TP rank sharing a KV head replica
    receives bitwise-identical perturbations and updates matching deduplicated export.
    """
    if int(tp_size) <= 1:
        return {}
    modules_by_name = dict(model.named_modules())
    packed_mapping = _extract_packed_mapping(model)
    qkv_slices: dict[str, tuple[int, int, int, int]] = {}
    for full_name, param in model.named_parameters():
        if not param.is_floating_point() or param.ndim < 1:
            continue
        parts = full_name.rsplit(".", 1)
        mod_prefix = parts[0] if len(parts) == 2 else ""
        leaf = parts[-1]
        if leaf not in ("weight", "bias"):
            continue
        module = modules_by_name.get(mod_prefix)
        if module is None or "QKVParallelLinear" not in _mro_names(module):
            continue
        replicas = _kv_head_replicas(module, int(tp_size))
        if replicas <= 1:
            continue
        mod_tail = mod_prefix.rsplit(".", 1)[-1] if mod_prefix else ""
        sub_names = packed_mapping.get(mod_tail) or ["q_proj", "k_proj", "v_proj"]
        sizes = _packed_output_sizes(module, sub_names, int(param.shape[0]))
        if (
            sizes is None
            or len(sizes) != 3
            or sizes[0] <= 0
            or sizes[1] <= 0
            or sizes[1] != sizes[2]
            or sum(sizes) != int(param.shape[0])
        ):
            raise RuntimeError(
                f"Could not resolve local [Q, K, V] slice sizes for replicated QKVParallelLinear "
                f"parameter {full_name!r} (shape={tuple(param.shape)}, tp_size={tp_size}, "
                f"kv_replicas={replicas})"
            )
        qkv_slices[full_name] = (
            int(sizes[0]),
            int(sizes[1]),
            int(tp_rank),
            int(tp_rank) // int(replicas),
        )
    return qkv_slices


def _deduplicate_kv_replicas(gathered: Any, *, tp_size: int, replicas: int) -> Any:
    """Deduplicate KV head replicas along dim 0 when ``tp_size > total_num_kv_heads``."""
    import torch

    if replicas <= 1 or tp_size <= 1 or gathered.ndim < 1:
        return gathered
    if gathered.shape[0] % tp_size != 0:
        return gathered
    chunk_size = gathered.shape[0] // tp_size
    rank_chunks = torch.split(gathered, chunk_size, dim=0)
    unique_chunks = [rank_chunks[r] for r in range(0, tp_size, replicas)]
    return torch.cat(unique_chunks, dim=0).contiguous()


def _extract_packed_mapping(model: Any) -> dict[str, list[str]]:
    """Extract ``packed_module_name -> [hf_sub_module_names]`` from a vLLM model."""
    mapping: dict[str, list[str]] = {}
    raw = getattr(model, "packed_modules_mapping", None)
    if isinstance(raw, Mapping):
        # Format A (standard in vLLM models): {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        # Format B (inverted): {"q_proj": ("qkv_proj", "q")}
        inverted: dict[str, list[tuple[str, str]]] = {}
        for key, value in raw.items():
            if isinstance(value, (list, tuple)) and value and all(isinstance(v, str) for v in value):
                if len(value) == 2 and value[0] in ("qkv_proj", "gate_up_proj"):
                    inverted.setdefault(str(value[0]), []).append((str(value[1]), str(key)))
                else:
                    mapping[str(key)] = [str(v) for v in value]
            elif isinstance(value, tuple) and len(value) == 2:
                packed_name, shard_id = value
                inverted.setdefault(str(packed_name), []).append((str(shard_id), str(key)))
        for packed_name, entries in inverted.items():
            if packed_name not in mapping:
                # Canonical ordering: q/k/v or integer shard id.
                order_hint = {"q": 0, "k": 1, "v": 2}
                entries.sort(
                    key=lambda item: (
                        order_hint.get(item[0], 99),
                        int(item[0]) if item[0].isdigit() else 99,
                        item[0],
                    )
                )
                mapping[packed_name] = [name for _, name in entries]

    # Fallback defaults for standard fused vLLM layers if model did not expose mapping.
    mapping.setdefault("qkv_proj", ["q_proj", "k_proj", "v_proj"])
    mapping.setdefault("gate_up_proj", ["gate_proj", "up_proj"])
    return mapping


def _packed_output_sizes(module: Any, sub_names: Sequence[str], tensor_dim0: int) -> list[int] | None:
    """Resolve the per-shard local output sizes of a packed vLLM linear layer."""
    output_sizes = getattr(module, "output_sizes", None)
    if isinstance(output_sizes, Sequence) and len(output_sizes) == len(sub_names):
        sizes = [int(s) for s in output_sizes]
        if sum(sizes) == tensor_dim0:
            return sizes

    # QKVParallelLinear fallback using head counts.
    if len(sub_names) == 3:
        num_heads = getattr(module, "num_heads", None)
        num_kv_heads = getattr(module, "num_kv_heads", None)
        head_size = getattr(module, "head_size", None)
        if all(isinstance(v, int) and v > 0 for v in (num_heads, num_kv_heads, head_size)):
            sizes = [
                int(num_heads) * int(head_size),
                int(num_kv_heads) * int(head_size),
                int(num_kv_heads) * int(head_size),
            ]
            if sum(sizes) == tensor_dim0:
                return sizes

    # Equal split fallback for gate_up_proj when evenly divided.
    if len(sub_names) == 2 and tensor_dim0 % 2 == 0:
        half = tensor_dim0 // 2
        return [half, half]

    return None


def _read_config_meta(
    source_model_dir: Path | None,
    *,
    model: Any = None,
) -> tuple[int | None, bool]:
    """Return ``(vocab_size, tie_word_embeddings)`` from ``config.json`` or ``model.config``."""
    if source_model_dir is not None:
        cfg_path = source_model_dir / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cfg = None
            if isinstance(cfg, Mapping):
                vocab_size = cfg.get("vocab_size")
                if vocab_size is None and isinstance(cfg.get("text_config"), Mapping):
                    vocab_size = cfg["text_config"].get("vocab_size")
                tied = bool(cfg.get("tie_word_embeddings", False))
                return (
                    int(vocab_size) if isinstance(vocab_size, int) and vocab_size > 0 else None
                ), tied

    model_cfg = getattr(model, "config", None) if model is not None else None
    if model_cfg is not None:
        vocab_size = getattr(model_cfg, "vocab_size", None)
        if vocab_size is None:
            text_cfg = getattr(model_cfg, "text_config", None)
            if text_cfg is not None:
                vocab_size = getattr(text_cfg, "vocab_size", None)
        tied = bool(getattr(model_cfg, "tie_word_embeddings", False))
        return (int(vocab_size) if isinstance(vocab_size, int) and vocab_size > 0 else None), tied
    return None, False


def unfuse_vllm_state_dict(
    model: Any,
    *,
    vocab_size: int | None = None,
    tie_word_embeddings: bool = False,
    expected_tp_size: int = 1,
) -> tuple[dict[str, Any], int]:
    """Unfuse vLLM packed projections and gather TP shards into a HF-compatible CPU state dict.

    Returns ``(state_dict, tp_rank)``. Only ``tp_rank == 0`` should write the returned
    ``state_dict`` to disk; non-zero TP ranks still participate in ``all_gather`` collectives
    so distributed execution never deadlocks.
    """
    import torch

    tp_rank, tp_size, tp_group = _tp_info(expected_tp_size=expected_tp_size)
    packed_mapping = _extract_packed_mapping(model)
    modules_by_name = dict(model.named_modules())

    hf_state: dict[str, Any] = {}
    with torch.no_grad():
        for full_name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
            parts = full_name.rsplit(".", 1)
            mod_prefix = parts[0] if len(parts) == 2 else ""
            leaf = parts[-1]
            mod_tail = mod_prefix.rsplit(".", 1)[-1] if mod_prefix else ""
            module = modules_by_name.get(mod_prefix)
            sharding_kind, gather_dim = _module_tp_sharding(module, leaf, param)

            sub_names = packed_mapping.get(mod_tail)
            if sub_names and leaf in ("weight", "bias") and module is not None:
                sizes = _packed_output_sizes(module, sub_names, int(param.shape[0]))
                if sizes is not None:
                    parent_prefix = mod_prefix.rsplit(".", 1)[0] if "." in mod_prefix else ""
                    chunks = torch.split(param.data, sizes, dim=0)
                    kv_replicas = _kv_head_replicas(module, tp_size)
                    is_qkv = "QKVParallelLinear" in _mro_names(module)
                    for sub_idx, (sub_name, sub_tensor) in enumerate(
                        zip(sub_names, chunks, strict=True)
                    ):
                        if tp_size > 1 and sharding_kind != "replicated":
                            gathered = _all_gather_tensor(
                                sub_tensor, dim=0, tp_size=tp_size, tp_group=tp_group
                            )
                        else:
                            gathered = sub_tensor.detach().cpu()
                        if tp_rank == 0:
                            if (
                                is_qkv
                                and kv_replicas > 1
                                and (sub_name in ("k_proj", "v_proj") or (len(sub_names) == 3 and sub_idx in (1, 2)))
                            ):
                                gathered = _deduplicate_kv_replicas(
                                    gathered, tp_size=tp_size, replicas=kv_replicas
                                )
                            hf_key = (
                                f"{parent_prefix}.{sub_name}.{leaf}"
                                if parent_prefix
                                else f"{sub_name}.{leaf}"
                            )
                            hf_state[hf_key] = gathered
                    continue

            # Non-packed parameter: gather strictly according to the owning module's TP class.
            is_vocab_parallel = sharding_kind == "vocab"
            if tp_size > 1 and sharding_kind != "replicated" and gather_dim is not None:
                gathered = _all_gather_tensor(
                    param.data, dim=gather_dim, tp_size=tp_size, tp_group=tp_group
                )
            else:
                gathered = param.data.detach().cpu()

            if tp_rank != 0:
                continue

            # Trim vLLM vocab padding back to the checkpoint's true vocab_size.
            if (
                is_vocab_parallel
                and vocab_size is not None
                and gathered.ndim >= 1
                and gathered.shape[0] > vocab_size
            ):
                gathered = gathered[:vocab_size].contiguous()

            hf_state[full_name] = gathered

    if (
        tp_rank == 0
        and tie_word_embeddings
        and "lm_head.weight" in hf_state
        and "model.embed_tokens.weight" in hf_state
    ):
        # HuggingFace checkpoints with tie_word_embeddings=True omit lm_head.weight when
        # tied to embed_tokens, avoiding shared-storage errors and matching HF convention.
        del hf_state["lm_head.weight"]

    return hf_state, tp_rank


def _write_hf_safetensors(
    state_dict: dict[str, Any],
    save_dir: Path,
    *,
    source_model_dir: Path | None = None,
) -> Path:
    """Write a CPU state dict as HuggingFace-compatible safetensors shards + config files."""
    from safetensors.torch import save_file

    save_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate any shared tensor storage before writing safetensors.
    seen_ptrs: set[int] = set()
    clean_state: dict[str, Any] = {}
    for key in sorted(state_dict):
        tensor = state_dict[key].contiguous()
        ptr = int(tensor.data_ptr())
        if ptr in seen_ptrs:
            tensor = tensor.clone()
        seen_ptrs.add(int(tensor.data_ptr()))
        clean_state[key] = tensor

    # Partition into <= 4 GiB shards.
    shards: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    current_bytes = 0
    total_bytes = 0
    for key, tensor in clean_state.items():
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        total_bytes += nbytes
        if current and current_bytes + nbytes > _MAX_SHARD_BYTES:
            shards.append(current)
            current = {}
            current_bytes = 0
        current[key] = tensor
        current_bytes += nbytes
    if current:
        shards.append(current)

    if len(shards) <= 1:
        save_file(shards[0] if shards else {}, str(save_dir / "model.safetensors"), metadata={"format": "pt"})
    else:
        weight_map: dict[str, str] = {}
        num_shards = len(shards)
        for idx, shard in enumerate(shards, start=1):
            fname = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
            save_file(shard, str(save_dir / fname), metadata={"format": "pt"})
            for key in shard:
                weight_map[key] = fname
        index = {
            "metadata": {"total_size": total_bytes},
            "weight_map": weight_map,
        }
        (save_dir / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2) + "\n", encoding="utf-8"
        )

    # Copy config & tokenizer metadata from the source checkpoint when available.
    if source_model_dir is not None and source_model_dir.is_dir():
        for entry in source_model_dir.iterdir():
            if not entry.is_file() or entry.name in _EXCLUDED_COPY_NAMES:
                continue
            if any(fnmatch.fnmatch(entry.name, pat) for pat in _CONFIG_AND_TOKENIZER_PATTERNS):
                dest = save_dir / entry.name
                if not dest.exists():
                    shutil.copy2(entry, dest)

    return save_dir


class ActuatorESWorkerExtension:
    """vLLM worker mixin exposing deterministic ES perturbation and update RPCs.

    Pass ``worker_extension_cls="actuator.adapters.es.vllm_ext.ActuatorESWorkerExtension"``
    when constructing ``vllm.LLM`` with ``enable_prefix_caching=False``.
    """

    def es_init_master(
        self,
        master_weights: str = "fp32_cpu",
        noise_mode: str = "iid",
        sr_seed: int = 0,
        tp_size: int = 1,
    ) -> dict[str, Any]:
        """Initialize the :class:`TorchESWeightManager` on this vLLM worker's model."""
        model = _resolve_vllm_model(self)
        tp_rank, resolved_tp_size, _tp_group = _tp_info(expected_tp_size=int(tp_size))
        sharded_names = _sharded_param_names(model, resolved_tp_size)
        qkv_slices = _qkv_slice_metadata(model, tp_rank, resolved_tp_size)
        manager = TorchESWeightManager(
            model,
            master_weights=master_weights,
            noise_mode=noise_mode,
            trainable_only=False,
            sr_seed=sr_seed,
            tp_rank=tp_rank,
            tp_size=resolved_tp_size,
            sharded_param_names=sharded_names,
            qkv_slices=qkv_slices,
        )
        self._es_manager = manager
        self._es_tp_size = resolved_tp_size
        return {
            "num_params": manager.num_params,
            "total_elements": manager.total_elements,
            "tp_rank": tp_rank,
            "tp_size": resolved_tp_size,
            "sharded_params": len(sharded_names),
            "checksum": manager.checksum(),
        }

    def _require_es_manager(self) -> TorchESWeightManager:
        manager = getattr(self, "_es_manager", None)
        if manager is None:
            raise RuntimeError(
                "ActuatorESWorkerExtension is not initialized; call es_init_master first"
            )
        return manager

    def es_perturb(self, seed: int, sigma: float, sign: float = 1.0) -> bool:
        """Apply deterministic Gaussian perturbation to this worker's model weights."""
        self._require_es_manager().perturb(seed=int(seed), sigma=float(sigma), sign=float(sign))
        return True

    def es_restore(self) -> bool:
        """Restore exact unperturbed weights on this worker."""
        self._require_es_manager().restore()
        return True

    def es_apply_update(
        self,
        tasks: Sequence[tuple[int, float]],
        coeffs: Sequence[float],
        alpha: float,
        population_size: int,
        antithetic: bool = True,
    ) -> str:
        """Apply the deterministic ES weight update locally and return the new weight digest."""
        return self._require_es_manager().apply_update(
            tasks=tasks,
            coeffs=coeffs,
            alpha=float(alpha),
            population_size=int(population_size),
            antithetic=bool(antithetic),
        )

    def es_checksum(self) -> str:
        """Return the current content digest of this worker's managed parameters."""
        return self._require_es_manager().checksum()

    def es_save_master_state(self, checkpoint_dir: str) -> dict[str, Any]:
        """Save rolling FP32 master weights (per TP rank when ``tp_size > 1``) + SR step."""
        manager = self._require_es_manager()
        suffix = f".tp{manager.tp_rank}" if manager.tp_size > 1 else ""
        return manager.save_master_state(checkpoint_dir, rank_suffix=suffix)

    def es_load_master_state(
        self,
        checkpoint_dir: str,
        sr_step: int | None = None,
    ) -> dict[str, Any]:
        """Restore rolling FP32 master weights (when present) + SR step and return digest."""
        manager = self._require_es_manager()
        suffix = f".tp{manager.tp_rank}" if manager.tp_size > 1 else ""
        loaded = manager.load_master_state(
            checkpoint_dir,
            sr_step=sr_step,
            rank_suffix=suffix,
        )
        if manager.master_weights == "fp32_cpu" and not loaded:
            raise RuntimeError(
                f"Missing or unreadable ES FP32 master weights in checkpoint {checkpoint_dir}"
            )
        return {"loaded": loaded, "checksum": manager.checksum()}

    def es_save_weights(
        self,
        save_dir: str,
        source_model_dir: str | None = None,
    ) -> str:
        """Restore clean weights, unfuse/gather TP shards, and save a HF safetensors checkpoint."""
        manager = self._require_es_manager()
        manager.restore()
        model = _resolve_vllm_model(self)
        src_path = Path(source_model_dir) if source_model_dir else None
        vocab_size, tie_word_embeddings = _read_config_meta(src_path, model=model)
        expected_tp = int(getattr(self, "_es_tp_size", manager.tp_size))
        hf_state, tp_rank = unfuse_vllm_state_dict(
            model,
            vocab_size=vocab_size,
            tie_word_embeddings=tie_word_embeddings,
            expected_tp_size=expected_tp,
        )
        out_path = Path(save_dir)
        if tp_rank == 0:
            _write_hf_safetensors(hf_state, out_path, source_model_dir=src_path)
        return str(out_path)

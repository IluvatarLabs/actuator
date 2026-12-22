"""Chunked FP32 LoRA weight folding and model determinism/MoE checks for colocated GRPO."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import torch
from accelerate.utils import is_peft_model
from trl.generation.vllm_generation import VLLMGeneration

_ADAPTER = "default"
_FOLD_CHUNK_BYTES = 64 << 20


class _FoldingGeneration(VLLMGeneration):
    """TRL's colocated vLLM synced by folding the LoRA adapter into vLLM's weights."""

    _layers: list[tuple[str, Any]] | None = None

    def sync_weights(self) -> None:
        if not self._layers:
            super().sync_weights()
            if self._layers is None:
                self._layers = _fold_layers(self.model, self._fix_param_name_to_vllm)
            return
        engine = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
        with torch.no_grad():
            engine.load_weights(_folded(self._layers))
        self.llm.reset_prefix_cache()


def _keeps_whole_weights(generation: VLLMGeneration) -> bool:
    from actuator.adapters.trl.vllm_shared import is_shared_vllm_generation

    return (
        generation.mode == "colocate"
        and not generation.enable_sleep_mode
        and not generation._dist.is_zero3
        and not generation._dist.is_fsdp
        and not is_shared_vllm_generation(generation)
        and is_peft_model(generation.model)
    )


def _fold_layers(model: Any, vllm_name: Callable[..., str]) -> list[tuple[str, Any]]:
    config = getattr(model, "peft_config", None)
    if not isinstance(config, dict) or list(config) != [_ADAPTER]:
        return []
    if getattr(getattr(model, "config", None), "quantization_config", None) is not None:
        return []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and ".lora_A." not in name and ".lora_B." not in name:
            return []
    layers = []
    bases = set()
    for name, module in model.named_modules():
        adapters = getattr(module, "lora_A", None)
        if not isinstance(adapters, torch.nn.ModuleDict) or len(adapters) == 0:
            continue
        if _unfoldable(module):
            return []
        weight = module.base_layer.weight
        base = (weight.untyped_storage().data_ptr(), weight.storage_offset())
        if base in bases:
            return []
        bases.add(base)
        weight_name = f"{name}.base_layer.weight".removeprefix("base_model.model.")
        layers.append(
            (
                vllm_name(
                    weight_name.replace(".base_layer", ""),
                    extra_prefixes=["modules_to_save.default."],
                ),
                module,
            )
        )
    return layers


def _unfoldable(module: Any) -> bool:
    adapters = module.lora_A
    ups = getattr(module, "lora_B", {})
    base = getattr(module, "base_layer", None)
    scale = getattr(module, "scaling", {}).get(_ADAPTER)
    return bool(
        list(adapters) != [_ADAPTER]
        or _ADAPTER not in ups
        or getattr(module, "merged_adapters", None)
        or getattr(module, "disable_adapters", False)
        or getattr(module, "use_dora", {}).get(_ADAPTER, False)
        or (getattr(module, "lora_variant", None) or {}).get(_ADAPTER) is not None
        or getattr(module, "lora_bias", {}).get(_ADAPTER, False)
        or getattr(module, "fan_in_fan_out", False)
        or type(adapters[_ADAPTER]) is not torch.nn.Linear
        or type(ups[_ADAPTER]) is not torch.nn.Linear
        or isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not isinstance(base, torch.nn.Linear)
        or base.weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or base.weight.requires_grad
    )


def _folded(layers: list[tuple[str, Any]]) -> Iterator[tuple[str, torch.Tensor]]:
    for name, module in layers:
        weight = module.base_layer.weight
        down = module.lora_A[_ADAPTER].weight.to(weight.dtype).float()
        up = module.lora_B[_ADAPTER].weight.to(weight.dtype).float()
        scale = module.scaling[_ADAPTER]
        folded = torch.empty_like(weight)
        rows = max(1, _FOLD_CHUNK_BYTES // (4 * weight.shape[1]))
        for start in range(0, weight.shape[0], rows):
            end = start + rows
            torch.add(weight[start:end], up[start:end] @ down, alpha=scale, out=folded[start:end])
        yield name, folded


def _random(model: Any) -> bool:
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd) and _positive(module.p):
            return True
        if any(
            _positive(getattr(module, n, None))
            for n in ("jitter_noise", "rank_dropout", "module_dropout")
        ):
            return True
    config = getattr(model, "config", None)
    for part in (config, getattr(config, "text_config", None)):
        if part is None:
            continue
        for key, value in part.to_dict().items():
            if (
                ("dropout" in key or key.endswith("pdrop") or "jitter" in key)
                and not key.startswith("classifier")
                and _positive(value)
            ):
                return True
    return False


def _routed(model: Any) -> bool:
    config = getattr(model, "config", None)
    names = (
        "num_experts",
        "num_local_experts",
        "n_routed_experts",
        "moe_num_experts",
        "num_experts_per_tok",
    )
    return any(
        part is not None and any(_positive_count(getattr(part, n, None)) for n in names)
        for part in (config, getattr(config, "text_config", None))
    )


def _positive(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_positive(v) for v in value.values())
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _positive_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0

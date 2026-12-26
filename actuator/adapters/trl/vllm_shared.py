"""One copy of the weights on the card for the trained model and the vLLM engine that samples it.

vLLM loads them, and the Hugging Face model's parameters become views of vLLM's. The engine's KV
cache gives its memory back while the model trains."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import importlib
import inspect
import itertools
import os
import sys
import weakref
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import torch
from accelerate import init_empty_weights
from peft import get_peft_model_state_dict
from transformers import AutoModelForCausalLM, GenerationConfig
from trl.generation.vllm_generation import VLLMGeneration

from actuator.control.safety import _unwrap_model
from actuator.errors import ActuatorRefusal
from actuator.recipes.optimizers import resolve_effective_shared_lora_config
from actuator.recipes.pipeline import materialize_shared_state_dict
from actuator.runtime.vllm_server import round_vllm_lora_rank

_PLAIN = (".lora_A.weight", ".lora_B.weight", ".lora_embedding_A", ".lora_embedding_B")


def normalize_shared_lora(config: Any) -> dict[str, Any] | None:
    """The rank vLLM must hold room for, refusing adapters it cannot apply as they train."""
    if config is None:
        return None

    why = resolve_effective_shared_lora_config(config)[1]
    if why:
        raise ActuatorRefusal(f"LoRA incompatible ({'; '.join(why)}).", code="incompatible")
    rank = config["r"] if isinstance(config, dict) else config.r
    return {"r": rank, "max_lora_rank": round_vllm_lora_rank(rank)}


def _adapter_tensors(model: Any, adapter: str, device: Any, dtype: Any) -> dict[str, Any]:
    """The adapter's tensors as PEFT saves them, copied: vLLM scales its own in place."""
    saved = get_peft_model_state_dict(model, adapter_name=adapter, save_embedding_layers=False)
    other = [name for name in saved if not name.endswith(_PLAIN)]
    if other or not saved:
        raise ActuatorRefusal(
            f"vLLM cannot sample with this adapter: {', '.join(other[:3]) or 'it holds no LoRA'}.",
            code="incompatible",
        )
    return {
        name: value.detach().to(device=device, dtype=dtype, copy=True).contiguous()
        for name, value in saved.items()
    }


def sync_lora_weights(handle: Any, policy: Any) -> Any:
    """Load the adapter as it is now into vLLM; return the request that samples with it."""
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.peft_helper import PEFTHelper
    from vllm.lora.request import LoRARequest

    model = _unwrap_model(policy)
    adapter = model.active_adapter
    config = model.peft_config[adapter]
    normalize_shared_lora(config)
    worker = handle.runner.lora_manager
    manager = worker._adapter_manager
    limits = worker.lora_config
    asked = {name: value for name, value in config.to_dict().items() if name != "modules_to_save"}
    helper = PEFTHelper.from_dict(
        {
            **asked,
            "modules_to_save": None,
            "vllm_max_position_embeddings": worker.max_position_embeddings,
        }
    )
    helper.validate_legal(limits)
    dtype = limits.lora_dtype
    dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    tensors = _adapter_tensors(model, adapter, worker.device, dtype)
    mapper = getattr(manager.model, "hf_to_vllm_mapper", None)
    before = handle.lora_request
    number = 1 if before is None else before.lora_int_id + 1
    given = {
        "lora_model_id": number,
        "tensors": tensors,
        "peft_helper": helper,
        "device": str(worker.device),
        "dtype": dtype,
        "model_vocab_size": worker.vocab_size,
        "weights_mapper": None if mapper is None else mapper.get_rename_mapper(),
        "skip_prefixes": getattr(manager.model, "lora_skip_prefixes", None),
    }
    reads = inspect.signature(LoRAModel.from_lora_tensors).parameters
    loaded = LoRAModel.from_lora_tensors(**{k: v for k, v in given.items() if k in reads})
    covered = {*manager.modules, *itertools.chain(*manager.packed_modules.values())}
    left_out = sorted(loaded.loras.keys() - covered)
    if left_out or not loaded.loras:
        raise ActuatorRefusal(
            f"vLLM would leave out part of the adapter: {', '.join(left_out[:6])}.",
            code="incompatible",
        )
    if before is not None:
        manager.remove_adapter(before.lora_int_id)
    if not (manager.add_adapter(loaded) and manager.activate_adapter(number)):
        raise RuntimeError(f"vLLM did not take adapter {number}.")
    return LoRARequest(
        lora_name=f"actuator_lora_{number}", lora_int_id=number, lora_path="in-memory://actuator"
    )


SHARED_VLLM_ATTR = "_actuator_shared_vllm"
_IN_PROCESS = "VLLM_ENABLE_V1_MULTIPROCESSING"
_GENERATES = (
    "trl.generation.vllm_generation",
    "trl.trainer.grpo_trainer",
    "trl.trainer.distillation_trainer",
    "trl.experimental.sdpo.sdpo_trainer",
    "trl.experimental.gold.gold_trainer",
)
_NEWER = ("enable_extensible_kv_cache", "return_sampling_mask")  # not in every vLLM
_GIB = 1 << 30


def get_shared_vllm_handle(model: Any) -> SharedVLLMHandle | None:
    """The engine ``model`` shares its weights with, if it does."""
    return getattr(_unwrap_model(model), SHARED_VLLM_ATTR, None)


def check_shared_vllm_alias(model: Any) -> None:
    get_shared_vllm_handle(model).check_alias()


def close_shared_vllm(trainer: Any) -> None:
    handle = get_shared_vllm_handle(trainer.model)
    if handle is not None:
        handle.close()


def compute_shared_vllm_return_sampling_mask(kind: str, args: Mapping[str, Any]) -> bool:
    """Whether vLLM must say which tokens a truncated draw could have come from."""
    if args.get("return_sampling_mask"):
        return True
    if kind != "grpo" or args.get("vllm_importance_sampling_correction") is False:
        return False
    if float(args.get("temperature", 1.0)) <= 0.0:
        return False
    cut = float(args.get("top_p", 1.0)) < 1.0 or int(args.get("top_k") or 0) > 0
    return cut or float(args.get("min_p") or 0.0) > 0.0


# --- Making one model's parameters views of the other's ---


@dataclasses.dataclass(frozen=True)
class _Shared:
    """A parameter of the trained model and the rows of vLLM's it is a view of.

    Both are looked up through the layers that hold them, which adapters wrap but keep."""

    name: str
    layer: Any
    attribute: str
    source: Any
    source_attribute: str
    first: int

    def view(self) -> Any:
        rows = getattr(self.layer, self.attribute).shape[0]
        return getattr(self.source, self.source_attribute).data.narrow(0, self.first, rows)

    def broken(self) -> bool:
        own = getattr(self.layer, self.attribute)
        view = self.view()
        same = all(getattr(own, k) == getattr(view, k) for k in ("shape", "dtype", "device"))
        same = same and own.stride() == view.stride() and own.data_ptr() == view.data_ptr()
        return not same or own.data_ptr() == 0


def _plain(name: str) -> str:
    return name.replace(".base_layer", "").removeprefix("language_model.")


def _packing(engine_model: Any) -> dict[str, tuple[str, ...]]:
    """Which layers vLLM fuses into one, such as ``qkv_proj``."""
    language = getattr(engine_model, "language_model", None)
    packed = getattr(engine_model, "packed_modules_mapping", None)
    packed = packed or getattr(language, "packed_modules_mapping", None) or {}
    return {name: (p,) if isinstance(p, str) else tuple(p) for name, p in packed.items() if p}


def bind_to_vllm(policy: Any, engine_model: Any) -> list[_Shared]:
    """Turn every parameter of ``policy`` into a view of vLLM's, and list the pairs."""
    held = {}
    for path, module in engine_model.named_modules():
        for attribute, value in module.named_parameters(recurse=False):
            held[_plain(f"{path}.{attribute}")] = (module, attribute, value)
    packing = _packing(engine_model)
    sizes = {_plain(name): p.shape[0] for name, p in policy.named_parameters() if p.ndim}

    def counterpart(name: str, rows: int) -> tuple[Any, str, int]:
        key = _plain(name)
        if key in held:
            module, attribute, value = held[key]
            # vLLM rounds the vocabulary up; the extra rows are its own
            if value.shape[0] != rows and getattr(module, "org_vocab_size", None) != rows:
                raise RuntimeError(f"Shape mismatch {name!r}: {rows} rows vs {value.shape[0]}")
            return module, attribute, 0
        parent, _, attribute = key.rpartition(".")
        parent, _, leaf = parent.rpartition(".")
        for fused, parts in packing.items():
            found = held.get(f"{parent}.{fused}.{attribute}") if leaf in parts else None
            if found is None:
                continue
            each = [sizes[f"{parent}.{part}.{attribute}"] for part in parts]
            if sum(each) != found[2].shape[0]:
                raise RuntimeError(f"Packed vLLM mismatch on {parent}.{fused}.{attribute}.")
            return found[0], found[1], sum(each[: parts.index(leaf)])
        raise RuntimeError(f"Shared vLLM missing HF parameter {name!r}.")

    head = policy.get_output_embeddings()
    tied = head is not None and policy.config.get_text_config().tie_word_embeddings
    shared = []
    for name, value in list(policy.named_parameters()):
        path, _, attribute = name.rpartition(".")
        layer = policy.get_submodule(path)
        if tied and layer is head:
            continue
        pair = _Shared(name, layer, attribute, *counterpart(name, value.shape[0]))
        view = pair.view()
        if (view.shape, view.dtype) != (value.shape, value.dtype):
            told = f"{tuple(value.shape)} {value.dtype} vs {tuple(view.shape)} {view.dtype}"
            raise RuntimeError(f"Shape mismatch {name!r}: {told}")
        bound = torch.Tensor._make_subclass(torch.nn.Parameter, view, value.requires_grad)
        setattr(layer, attribute, bound)
        shared.append(pair)
    if tied:
        head.weight = policy.get_input_embeddings().weight
    return shared


def _buffers_to(policy: Any, engine_model: Any, device: Any) -> None:
    """Give the model its buffers: computed ones as it built them, saved ones as vLLM read them."""
    saved = policy.state_dict().keys()
    read = {_plain(name): value for name, value in engine_model.named_buffers()}
    for path, module in policy.named_modules():
        for name, value in module._buffers.items():
            full = f"{path}.{name}" if path else name
            if value is not None and full in saved:
                value = read[_plain(full)].detach()
            module._buffers[name] = None if value is None else value.to(device)


# --- The engine ---


def _free_bytes(device: Any, limit: int | None) -> int:
    free = int(torch.cuda.mem_get_info(device)[0])
    own = free if limit is None else limit - int(torch.cuda.memory_reserved(device))
    return min(free, max(0, own))


def _tensors(held: Any) -> Iterator[Any]:
    if isinstance(held, torch.Tensor):
        yield held
    elif isinstance(held, (Mapping, list, tuple)):
        for each in held.values() if isinstance(held, Mapping) else held:
            yield from _tensors(each)


@dataclasses.dataclass
class SharedVLLMHandle:
    """The engine beside a model: its KV cache, and the adapter it samples with."""

    llm: Any
    runner: Any
    engine_model: Any
    shared: list[_Shared]
    vram_limit_bytes: int | None
    lora: Mapping[str, Any] | None
    lora_request: Any = None
    released: bool = False
    held: list[tuple[Any, int]] = dataclasses.field(default_factory=list)

    def check_alias(self) -> None:
        """Refuse to go on when something gave the model weights of its own."""
        broken = [pair.name for pair in self.shared if pair.broken()]
        if broken or not self.shared:
            raise RuntimeError(f"Shared vLLM alias broken for {broken[:6]}.")

    def sync(self, policy: Any) -> None:
        """Have vLLM sample with the weights as they are now."""
        if self.lora is not None:
            self.lora_request = sync_lora_weights(self, policy)
        self.llm.reset_prefix_cache()

    def release(self) -> int:
        """Free the KV cache's memory and return its size; the weights stay."""
        if self.released:
            return 0
        if self.llm.llm_engine.has_unfinished_requests():
            raise RuntimeError("Cannot release KV cache while requests are unfinished.")
        self.llm.reset_prefix_cache()
        weights = [*self.engine_model.parameters(), *self.engine_model.buffers()]
        kept = {t.untyped_storage().data_ptr() for t in weights}
        caches = {
            storage.data_ptr(): storage
            for storage in (t.untyped_storage() for t in _tensors(self.runner.kv_caches))
            if storage.nbytes()
        }
        if not caches or kept & caches.keys():
            raise RuntimeError("vLLM's KV cache cannot be told apart from its weights.")
        torch.cuda.synchronize()
        self.held = [(storage, storage.nbytes()) for storage in caches.values()]
        for storage, _ in self.held:
            storage.resize_(0)
        torch.cuda.empty_cache()
        self.released = True
        return sum(size for _, size in self.held)

    def restore(self) -> None:
        """Give the KV cache its memory back."""
        if not self.released:
            return
        gc.collect()
        torch.cuda.empty_cache()
        need = sum(size for _, size in self.held)
        free = _free_bytes(self.held[0][0].device, self.vram_limit_bytes)
        if need > free:
            raise ActuatorRefusal(
                f"KV needs {need / _GIB:.2f} GiB, only {free / _GIB:.2f} GiB free.",
                code="out_of_memory",
            )
        try:
            for storage, size in self.held:
                storage.resize_(size)
                torch.empty(0, dtype=torch.uint8, device=storage.device).set_(storage).zero_()
        except BaseException:
            for storage, _ in self.held:
                storage.resize_(0)
            raise
        self.held = []
        self.llm.reset_prefix_cache()
        torch.cuda.synchronize()
        self.released = False

    def close(self) -> None:
        if self.llm is None:
            return
        self.release()
        self.shared = []
        self.held = []
        self.llm = self.runner = self.engine_model = self.lora_request = None
        gc.collect()
        torch.cuda.empty_cache()


def _engine(folder: Path, limit: int | None, reserve_bytes: int, share: float, **told: Any) -> Any:
    """vLLM in this process, in the memory left beside ``reserve_bytes`` for the optimizer."""
    from vllm import LLM
    from vllm.engine.arg_utils import EngineArgs

    told["enable_extensible_kv_cache"] = False
    known = {field.name for field in dataclasses.fields(EngineArgs)}
    told = {name: value for name, value in told.items() if name in known or name not in _NEWER}
    device = torch.cuda.current_device()
    reserved = None
    try:
        reserved = torch.empty(reserve_bytes, dtype=torch.uint8, device=device)
        total = int(torch.cuda.mem_get_info(device)[1])
        usable = _free_bytes(device, limit) - _GIB
        if usable < 0.1 * min(total, limit or total):
            raise ActuatorRefusal("Insufficient free VRAM for shared vLLM.", code="out_of_memory")
        return LLM(
            model=str(folder),
            tokenizer=str(folder),
            gpu_memory_utilization=min(share, usable / total),
            distributed_executor_backend="uni",
            enforce_eager=True,
            enable_prefix_caching=False,
            logprobs_mode="processed_logprobs",
            **told,
        )
    finally:
        del reserved
        torch.cuda.empty_cache()


def load_shared_vllm_policy(
    folder: Path,
    config: Any,
    dtype: Any,
    lora_config: Any,
    *,
    limit: int | None,
    reserve: int,
    share: float,
    model_options: dict[str, Any],
    engine_options: dict[str, Any],
) -> Any:
    """Load the weights into vLLM and return the Hugging Face model that shares them.

    ``limit`` and ``reserve`` are the run's GPU memory limit and what training needs of it, in
    bytes; ``share`` is vLLM's part of the card when there is no limit."""
    if os.environ.setdefault(_IN_PROCESS, "0") != "0":
        raise ActuatorRefusal(f"Weight sharing requires {_IN_PROCESS}=0.", code="incompatible")

    if dtype not in (torch.bfloat16, torch.float16):
        raise ActuatorRefusal(f"Shared vLLM requires bf16/fp16, got {dtype}.", code="incompatible")
    lora = normalize_shared_lora(lora_config)
    named = str(dtype).removeprefix("torch.")
    told = {"dtype": named, "trust_remote_code": model_options["trust_remote_code"]}
    told.update(engine_options)
    longest = min(told["max_model_len"] or 0, 8192)
    told["max_num_batched_tokens"] = max(4096, longest, told["max_num_seqs"])
    if lora is not None:
        told.update(enable_lora=True, max_lora_rank=lora["max_lora_rank"], lora_dtype=named)
        told.update(max_loras=1, max_cpu_loras=2)
    llm = _engine(folder, limit, reserve, share, **told)
    [runner] = llm.collective_rpc(lambda worker: worker.model_runner)
    engine_model = runner.model
    with init_empty_weights(include_buffers=False):
        policy = AutoModelForCausalLM.from_config(config, dtype=dtype, **model_options)
    policy.name_or_path = str(folder)
    if (folder / "generation_config.json").is_file():
        policy.generation_config = GenerationConfig.from_pretrained(str(folder))
    shared = bind_to_vllm(policy, engine_model)
    _buffers_to(policy, engine_model, next(policy.parameters()).device)
    handle = SharedVLLMHandle(llm, runner, engine_model, shared, limit, lora)
    handle.check_alias()
    handle.release()
    setattr(policy, SHARED_VLLM_ATTR, handle)
    return policy


# --- TRL's generation, over the engine that is already there ---


class _Sampler:
    """The engine as TRL uses it, sampling with the adapter being trained."""

    def __init__(self, handle: SharedVLLMHandle) -> None:
        self.handle = handle

    def __getattr__(self, name: str) -> Any:
        reads = getattr(self.handle.llm, name)
        if (
            name not in ("generate", "chat")
            or self.handle.lora is None
            or self.handle.lora_request is None
        ):
            return reads
        return functools.partial(reads, lora_request=self.handle.lora_request)


@functools.cache
def _shared_generation() -> type:
    class SharedGeneration(VLLMGeneration):
        shared: Any  # a weak reference to the handle; the model holds it

        def _init_vllm(self) -> None:
            handle = self.shared()
            asks = bool(getattr(self, "return_sampling_mask", False))
            config = handle.llm.llm_engine.model_config
            if asks != bool(getattr(config, "return_sampling_mask", False)):
                raise ActuatorRefusal(
                    "Shared vLLM return_sampling_mask mismatch.", code="incompatible"
                )
            self.llm = _Sampler(handle)
            self.enable_sleep_mode = False
            self._llm_weights_sleeping = False
            self.accelerator.wait_for_everyone()

        def sync_weights(self) -> None:
            self.shared().sync(self.model)

        def generate(self, *args: Any, **kwargs: Any) -> Any:
            handle = self.shared()
            if handle.lora is not None and handle.lora_request is None:
                handle.sync(self.model)
            handle.restore()
            try:
                return super().generate(*args, **kwargs)
            finally:
                handle.release()

    return SharedGeneration


@contextlib.contextmanager
def intercept_shared_vllm_generation(handle: SharedVLLMHandle | None) -> Iterator[None]:
    """Have the trainer built inside sample through ``handle`` instead of loading its own vLLM."""
    if handle is None:
        yield
        return
    bound = type("BoundSharedGeneration", (_shared_generation(),), {"shared": weakref.ref(handle)})
    with contextlib.ExitStack() as stack:
        for name in _GENERATES:
            module = (
                importlib.import_module(name) if name == _GENERATES[0] else sys.modules.get(name)
            )
            if hasattr(module, "VLLMGeneration"):
                stack.callback(setattr, module, "VLLMGeneration", module.VLLMGeneration)
                module.VLLMGeneration = bound
        yield


# --- Checkpoints ---


class SharedVLLMCheckpoints:
    """A Trainer whose checkpoints go out of and back into the shared weights."""

    def _save(self, output_dir: str | None = None, state_dict: Any = None) -> None:
        model = _unwrap_model(self.model)
        if not hasattr(model, "peft_config"):  # whole weights are parts of vLLM's fused layers
            state_dict = materialize_shared_state_dict(model)
        super()._save(output_dir, state_dict)

    def _reloaded(self) -> None:
        handle = get_shared_vllm_handle(self.model)
        handle.check_alias()
        handle.sync(self.model)

    def _load_from_checkpoint(self, resume_from_checkpoint: str, model: Any = None) -> None:
        super()._load_from_checkpoint(resume_from_checkpoint, model)
        self._reloaded()

    def _load_best_model(self) -> None:
        super()._load_best_model()
        self._reloaded()


def make_shared_vllm_trainer_cls(base: type) -> type:
    return type(f"SharedVLLM{base.__name__}", (SharedVLLMCheckpoints, base), {})

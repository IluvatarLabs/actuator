"""A 4-bit or 3-bit KV cache for transformers' ``generate``.

A layer keeps its first and its newest tokens exact. The tokens between them are whitened per
channel, rotated by a randomized Hadamard transform and packed. A step of one token attends over
them packed (:mod:`._kv_triton`); every other call unpacks them and runs SDPA.
"""

from __future__ import annotations

import contextlib
import functools
import threading
from collections.abc import Callable, Iterator, Mapping
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.modeling_utils import AttentionInterface, PreTrainedModel

from actuator.adapters.inference.kv_cache import ATTN_IMPL_NAME, resolve_kv_cache_settings
from actuator.errors import ActuatorRefusal

NAME = ATTN_IMPL_NAME
CALLS = ("prefill_sdpa_calls", "fused_decode_calls", "deq_sdpa_calls", "passthrough_calls")
_ATTN_LOCK = threading.Lock()
_ATTENTION_REGISTERED = False


# --- Packing ---


@functools.lru_cache(maxsize=512)
def _rotation(size: int, layer: int, device: torch.device) -> torch.Tensor:
    """A Hadamard matrix with random signs, another one for each layer; sizes that have none stay put."""
    if size.bit_count() != 1:
        return torch.eye(size, device=device)
    turn = torch.ones(1, 1)
    while len(turn) < size:
        turn = torch.kron(turn, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    seeded = torch.Generator().manual_seed(20261215 + layer * 10007)
    signs = torch.randint(0, 2, (size, 1), generator=seeded) * 2.0 - 1.0
    return (signs * turn / size**0.5).to(device)


def pack(x: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``bits``-bit codes of each row of ``x`` over evenly spaced levels, and the row's scale.
    ``x`` is overwritten."""
    zero = (2**bits - 1) / 2
    reach = torch.linalg.vector_norm(x, float("inf"), dim=-1)
    if bits == 3:  # eight levels lose less when a row's outliers are clipped
        reach = torch.minimum(
            reach, 2.051 * torch.linalg.vector_norm(x, dim=-1) / x.shape[-1] ** 0.5
        )
    scale = (reach / zero).clamp(1e-7, 65504.0).half()
    x = x.div_(scale.float().unsqueeze(-1)).add_(zero).round_().clamp_(0, 2 * zero)
    codes = x.to(torch.uint8)
    if bits == 4:
        low, high = codes.chunk(2, dim=-1)
        return low | (high << 4), scale
    place = 1 << torch.arange(8, dtype=torch.uint8, device=x.device)
    eights = codes.unflatten(-1, (-1, 8))
    planes = [(((eights >> bit) & 1) * place).sum(-1) for bit in range(3)]
    return torch.cat(planes, dim=-1).to(torch.uint8), scale


def unpack(codes: torch.Tensor, scale: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 4:
        numbers = torch.cat([codes & 15, codes >> 4], dim=-1)
    else:
        place = torch.arange(8, dtype=torch.uint8, device=codes.device)
        ones, twos, fours = ((codes.unsqueeze(-1) >> place) & 1).flatten(-2).chunk(3, dim=-1)
        numbers = ones | (twos << 1) | (fours << 2)
    return (numbers.float() - (2**bits - 1) / 2) * scale.float().unsqueeze(-1)


class _Packed:
    """The packed tokens of a layer's keys, or of its values: ``(rows, heads, tokens, ...)``.
    What is packed is ``x / spread @ turn - center``."""

    def __init__(self, first: torch.Tensor, turn: torch.Tensor, bits: int, whiten: bool) -> None:
        self.turn = turn
        self.bits = bits
        self.spread = first.new_ones(*first.shape[:2], 1, first.shape[-1], dtype=torch.float32)
        if whiten:
            # torch.std would hold eight times the tokens' memory meanwhile.
            away = first.float() - first.float().mean(2, keepdim=True)
            self.spread = away.square_().mean(2, keepdim=True).sqrt_().clamp_min_(0.05)
            del away
        turned = first / self.spread @ turn
        self.center = turned.mean(2, keepdim=True) if whiten else torch.zeros_like(self.spread)
        self.codes, self.scale = pack(turned.sub_(self.center), bits)

    def add(self, x: torch.Tensor) -> None:
        codes, scale = pack((x / self.spread @ self.turn).sub_(self.center), self.bits)
        self.codes = torch.cat([self.codes, codes], dim=2)
        self.scale = torch.cat([self.scale, scale], dim=2)

    def read(self) -> torch.Tensor:
        turned = unpack(self.codes, self.scale, self.bits) + self.center
        return turned @ self.turn.mT * self.spread

    def change_rows(self, change: Callable[[torch.Tensor], torch.Tensor]) -> None:
        for name in ("center", "spread", "codes", "scale"):
            setattr(self, name, change(getattr(self, name)))


# --- The cache ---


class _Settings(NamedTuple):
    bits: int
    sink: int
    recent: int
    block: int
    whiten: bool
    rotate: bool
    fused: bool = True


class CompressedLayer(DynamicLayer):
    """``keys`` and ``values`` hold the exact tokens; the packed ones follow the first ``sink``."""

    is_croppable = False

    def __init__(self, index: int, settings: _Settings, calls: dict[str, int], text: Any) -> None:
        super().__init__()
        self.index = index
        self.settings = settings
        self.calls = calls
        self.text = text
        self.packed: list[_Packed] = []

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        super().lazy_initialization(key_states, value_states)
        divides = key_states.shape[-1] % (2 if self.settings.bits == 4 else 8) == 0
        self.packs = key_states.ndim == 4 and key_states.shape == value_states.shape and divides

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any
    ) -> tuple[Any, Any]:
        seen = self.get_seq_length()
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        if not self.packs:
            self.calls["passthrough_calls"] += 1
            return super().update(key_states, value_states)
        _, sink, recent, block, *_ = self.settings
        room = sink + recent + block
        step = (
            self.settings.fused
            and key_states.shape[-2] == 1
            and getattr(self.text, "_attn_implementation", "") == NAME
        )
        if step and super().get_seq_length() == room:
            self._pack_oldest()
        super().update(key_states, value_states)
        if step:
            return self, None
        self.calls["deq_sdpa_calls" if seen else "prefill_sdpa_calls"] += 1
        whole = self.read()
        if self.keys.shape[-2] > room:
            self._pack_oldest()
        return whole

    def _pack_oldest(self) -> None:
        """Pack every exact token but the first ones and the newest ones."""
        bits, sink, recent, _, whiten, rotate, _ = self.settings
        end = self.keys.shape[-2] - recent
        middle = [exact[:, :, sink:end] for exact in (self.keys, self.values)]
        if self.packed:
            for part, tokens in zip(self.packed, middle):
                part.add(tokens)
        else:
            size = self.keys.shape[-1]
            turn = _rotation(size, self.index, self.keys.device)
            turn = turn if rotate else torch.eye(size, device=turn.device)
            self.packed = [_Packed(tokens, turn, bits, whiten) for tokens in middle]
        self.keys, self.values = (
            torch.cat([exact[:, :, :sink], exact[:, :, end:]], dim=2)
            for exact in (self.keys, self.values)
        )

    def read(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The keys and values of every token, unpacked."""
        if not self.packed:
            return self.keys, self.values
        sink = self.settings.sink
        keys, values = (
            torch.cat([exact[:, :, :sink], part.read().to(exact), exact[:, :, sink:]], dim=2)
            for part, exact in zip(self.packed, (self.keys, self.values))
        )
        return keys, values

    def attend(self, query: torch.Tensor, scale: float) -> torch.Tensor | None:
        """One query token's attention over the packed tokens, or ``None`` where no kernel runs."""
        if not self.settings.fused:
            return None
        rows, heads, _, size = query.shape
        groups = self.keys.shape[1]
        kernel = _kernel(query.is_cuda)
        if kernel is None or not kernel.fits(heads // groups, size):
            return None
        # The query heads that share keys go together: ``(rows * groups, sharing, size)``.
        asked = query.reshape(rows * groups, -1, size).float()
        exact_keys, exact_values = (x.flatten(0, 1).float() for x in (self.keys, self.values))
        score = torch.baddbmm(asked[:1, :1, :1], asked, exact_keys.mT, beta=0, alpha=scale)
        if not self.packed:
            out = score.softmax(-1).bmm(exact_values)
        else:
            keys, values = self.packed
            turned = asked * keys.spread.flatten(0, 1) @ keys.turn
            splits, logs = kernel.attend(turned, keys, values, scale)
            exact = score.shape[-1]
            weight = torch.cat([score, logs], dim=-1).softmax(-1)
            older = weight[..., exact:].reshape(rows * heads, 1, -1).bmm(splits)
            older = older.view(-1, size).mm(values.turn.mT).view_as(asked)
            older.mul_(values.spread.flatten(0, 1))
            out = older.baddbmm_(weight[..., :exact], exact_values)
        return out.view(rows, 1, heads, size).to(query.dtype)

    def get_seq_length(self) -> int:
        packed = self.packed[0].codes.shape[2] if self.packed else 0
        return super().get_seq_length() + packed

    def reset(self) -> None:
        super().reset()
        self.packed = []

    def crop(self, tokens_to_remove: int) -> None:
        exact_keys = self.keys
        exact_values = self.values
        before = self.get_seq_length()
        super().crop(tokens_to_remove)
        if not self.packed:
            return
        too_far = self.keys is None or self.keys.shape[-2] < self.settings.sink
        if not too_far and tokens_to_remove != 0:
            wanted = (
                max(0, before + tokens_to_remove)
                if tokens_to_remove < 0
                else min(before, tokens_to_remove)
            )
            too_far = self.get_seq_length() != wanted
        if too_far:
            self.keys = exact_keys
            self.values = exact_values
            raise ValueError(f"Cannot crop {tokens_to_remove} tokens: older ones are packed.")

    def batch_repeat_interleave(self, repeats: int) -> None:
        super().batch_repeat_interleave(repeats)
        for part in self.packed:
            part.change_rows(lambda x: x.repeat_interleave(repeats, dim=0))

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        super().batch_select_indices(indices)
        for part in self.packed:
            part.change_rows(lambda x: x[indices.to(x.device)])

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        super().reorder_cache(beam_idx)
        for part in self.packed:
            part.change_rows(lambda x: x.index_select(0, beam_idx.to(x.device)))


@functools.cache
def _kernel(cuda: bool) -> Any:
    if not cuda:
        return None
    try:
        from actuator.adapters.inference import _kv_triton
    except ImportError:
        return None
    return _kv_triton


class CompressedKVCache(Cache):
    """Opt-in 4-bit (``"int4"``) or 3-bit (``"int3"``) KV cache for full-attention layers."""

    def __init__(
        self,
        mode: str | None = None,
        *,
        bits: int | None = None,
        model: Any = None,
        config: Any = None,
        sink_tokens: int = 4,
        recent_tokens: int = 64,
        block_size: int = 64,
        whiten: bool = True,
        rotate: bool = True,
        fused: bool | None = None,
    ) -> None:
        resolved_bits, use_fused = resolve_kv_cache_settings(
            mode,
            bits=bits,
            model=model,
            sink_tokens=sink_tokens,
            recent_tokens=recent_tokens,
            block_size=block_size,
            whiten=whiten,
            rotate=rotate,
            fused=fused,
        )
        if model is not None:
            config = _base(model).config
        _refuse_unsupported(model, config)
        self.bits = resolved_bits
        self.mode = "int4" if resolved_bits == 4 else "int3"
        self.sink_tokens = sink_tokens
        self.recent_tokens = recent_tokens
        self.block_size = block_size
        self.whiten = whiten
        self.rotate = rotate
        self.fused = use_fused
        self.settings = _Settings(
            resolved_bits, sink_tokens, recent_tokens, block_size, whiten, rotate, use_fused
        )
        self.stats_counter = dict.fromkeys(CALLS, 0)
        if config is None:
            super().__init__(layer_class_to_replicate=lambda: self._layer(len(self.layers), None))
            return
        text = config.get_text_config(decoder=True)
        native = DynamicCache(config=config).layers
        plain = [type(layer) is DynamicLayer for layer in native]
        super().__init__(
            layers=[
                self._layer(at, text) if full else layer
                for at, (full, layer) in enumerate(zip(plain, native))
            ]
        )

    @property
    def is_croppable(self) -> bool:
        return False

    def _layer(self, index: int, text: Any) -> CompressedLayer:
        return CompressedLayer(index, self.settings, self.stats_counter, text)

    @classmethod
    def for_model(cls, model: Any, mode: str | None = None, **settings: Any) -> CompressedKVCache:
        """Validate settings, build a cache for ``model``, then enable packed attention unless ``fused=False``."""
        cache = cls(mode, model=model, **settings)
        if cache.settings.fused:
            enable_compressed_kv_attention(model)
        return cache

    @classmethod
    def from_mode(cls, mode: str = "int4", **settings: Any) -> CompressedKVCache:
        """Construct a compressed KV cache from a mode string (``"int4"`` or ``"int3"``)."""
        return cls(mode, **settings)

    @staticmethod
    def enable(model: Any) -> str | None:
        return enable_compressed_kv_attention(model)

    @staticmethod
    def restore(model: Any, prev: str | None) -> None:
        restore_attn_implementation(model, prev)

    def _bytes(self) -> tuple[int, int]:
        """What the cached tokens take, and what they would take uncompressed."""
        held = whole = 0
        for layer in self.layers:
            exact = sum(x.nbytes for x in vars(layer).values() if isinstance(x, torch.Tensor))
            parts = getattr(layer, "packed", ())
            packed = sum(
                x.nbytes
                for part in parts
                for x in (part.codes, part.scale, part.center, part.spread)
            )
            held += exact + packed
            whole += exact * layer.get_seq_length() // layer.keys.shape[-2] if parts else exact
        return held, whole

    def resident_kv_mib(self) -> float:
        return self._bytes()[0] / 2**20

    def logical_kv_mib(self) -> float:
        return self._bytes()[1] / 2**20

    def compression_ratio(self) -> float:
        held, whole = self._bytes()
        return whole / held if held else 1.0


# --- The attention that reads it ---


def _base(model: Any) -> Any:
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _refuse_unsupported(model: Any, config: Any) -> None:
    text = config.get_text_config(decoder=True) if config is not None else None
    adapters = getattr(model, "peft_config", None)
    adapters = adapters.values() if isinstance(adapters, dict) else ()
    crossed = ("add_cross_attention", "cross_attention_layers")
    if any(getattr(adapter, "is_prompt_learning", False) for adapter in adapters):
        why = "prompt-learning PEFT adapters"
    elif getattr(config, "is_encoder_decoder", False):
        why = "encoder-decoder architectures"
    elif any(getattr(one, name, None) for one in (config, text) for name in crossed):
        why = "models with cross-attention layers"
    else:
        return
    raise ActuatorRefusal(f"Compressed KV cache unsupported on {why}; omit --kv-cache.")


def _text_config(base: Any) -> Any:
    cfg = getattr(base, "config", None)
    getter = getattr(cfg, "get_text_config", None)
    return getter(decoder=True) if callable(getter) else cfg


def _reads_packed(base: Any) -> bool:
    """Whether the decoder hands its cached keys and values to a replaceable attention untouched."""
    getter = getattr(base, "get_decoder", None)
    decoder = getter() if callable(getter) else base
    text = _text_config(base)
    changed = ("attn_logit_softcapping", "num_kv_shared_layers")
    return bool(
        isinstance(decoder, PreTrainedModel)
        and decoder._supports_sdpa
        and decoder._supports_attention_backend
        and decoder._can_set_attn_implementation()
        and not any(getattr(text, name, None) for name in changed)
    )


def model_uses_compressed_kv_attention(model: Any) -> bool:
    """Return True when ``model`` safely dispatches its text decoder to ``ATTN_IMPL_NAME``."""
    if model is None:
        return False
    base = _base(model)
    if not _reads_packed(base):
        return False
    getter = getattr(base, "get_decoder", None)
    decoder = getter() if callable(getter) else base
    cfgs = (_text_config(base), getattr(decoder, "config", None))
    return any(getattr(cfg, "_attn_implementation", None) == ATTN_IMPL_NAME for cfg in cfgs)


def _use_attention(base: Any, name: str) -> None:
    nested = "text_config" in getattr(base.config, "sub_configs", {})
    base.set_attn_implementation({"text_config": name} if nested else name)


def enable_compressed_kv_attention(model: Any) -> str:
    """Let the text decoder attend over packed tokens; returns the attention it used before."""
    base = _base(model)
    _refuse_unsupported(model, base.config)
    register_compressed_kv_attention()
    before = base.config.get_text_config(decoder=True)._attn_implementation
    if before != NAME and _reads_packed(base):
        _use_attention(base, NAME)
    return before


def restore_attn_implementation(model: Any, before: str | None) -> None:
    if model is None or before is None or before == NAME:
        return
    base = _base(model)
    if base.config.get_text_config(decoder=True)._attn_implementation != before:
        _use_attention(base, before)


@contextlib.contextmanager
def scoped_compressed_kv_attention(model: Any) -> Iterator[str]:
    before = enable_compressed_kv_attention(model)
    try:
        yield before
    finally:
        restore_attn_implementation(model, before)


def _softcap_value(module: Any, kwargs: Mapping[str, Any]) -> float | None:
    for cand in (
        kwargs.get("softcap"),
        getattr(module, "softcap", None),
        getattr(module, "attn_logit_softcapping", None),
    ):
        if isinstance(cand, (int, float)) and not isinstance(cand, bool) and float(cand) > 0.0:
            return float(cand)
    return None


def _wants_output_attentions(module: Any, kwargs: Mapping[str, Any]) -> bool:
    if kwargs.get("output_attentions", False) or bool(
        getattr(getattr(module, "config", None), "output_attentions", False)
    ):
        return True
    try:
        from transformers.utils.output_capturing import _active_collector
    except ImportError:
        return False
    collected = _active_collector.get()
    return isinstance(collected, dict) and any("attentions" in k for k in collected)


def _needs_eager_fallback(module: Any, kwargs: Mapping[str, Any]) -> bool:
    return (
        _wants_output_attentions(module, kwargs)
        or kwargs.get("s_aux") is not None
        or kwargs.get("head_mask") is not None
        or _softcap_value(module, kwargs) is not None
        or kwargs.get("position_bias") is not None
    )


def _has_unsupported_attention_modifier(
    module: Any, layer: CompressedLayer, kwargs: Mapping[str, Any]
) -> bool:
    if _needs_eager_fallback(module, kwargs):
        return True
    sw = kwargs.get("sliding_window")
    if sw is None:
        sw = getattr(module, "sliding_window", None)
    return (
        isinstance(sw, int) and not isinstance(sw, bool) and sw > 0 and layer.get_seq_length() > sw
    )


def _common_attention_dtype(query: torch.Tensor, value: torch.Tensor) -> torch.dtype:
    if (
        query.is_floating_point()
        and value.is_floating_point()
        and query.element_size() < value.element_size()
    ):
        return query.dtype
    return value.dtype


def _eager_attention_fallback(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact FP32 eager attention supporting softcap, position_bias, s_aux, and output_attentions."""
    key = key.to(query.device) if key.device != query.device else key
    value = value.to(query.device) if value.device != query.device else value
    b, h_q, q_len, d = query.shape
    h_kv = int(key.shape[1])
    kv_len = int(key.shape[2])
    if h_kv > 0 and h_q != h_kv and h_q % h_kv == 0:
        n_rep = h_q // h_kv
        key_states = (
            key[:, :, None, :, :]
            .expand(b, h_kv, n_rep, kv_len, key.shape[3])
            .reshape(b, h_q, kv_len, key.shape[3])
        )
        value_states = (
            value[:, :, None, :, :]
            .expand(b, h_kv, n_rep, value.shape[2], value.shape[3])
            .reshape(b, h_q, value.shape[2], value.shape[3])
        )
    else:
        key_states = key
        value_states = value

    scale = float(scaling) if scaling is not None else (d**-0.5)
    attn_weights = torch.matmul(query.float(), key_states.float().transpose(-2, -1)) * scale
    softcap = _softcap_value(module, kwargs)
    if softcap is not None:
        attn_weights = torch.tanh(attn_weights / softcap) * softcap
    pos_bias = kwargs.get("position_bias")
    if pos_bias is not None:
        pb = pos_bias.to(device=attn_weights.device, dtype=torch.float32)
        attn_weights = attn_weights + (pb[..., :kv_len] if pb.shape[-1] > kv_len else pb)

    eff_causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
    if attention_mask is not None:
        mask = attention_mask.to(device=attn_weights.device)
        mask = mask[..., :kv_len] if mask.shape[-1] > kv_len else mask
        attn_weights = (
            attn_weights.masked_fill(~mask, -float("inf"))
            if mask.dtype == torch.bool
            else (attn_weights + mask.float())
        )
    elif eff_causal and q_len > 1:
        q_pos = torch.arange(q_len, device=attn_weights.device)[:, None] + max(0, kv_len - q_len)
        k_pos = torch.arange(kv_len, device=attn_weights.device)[None, :]
        attn_weights = attn_weights.masked_fill(
            ~(k_pos <= q_pos).view(1, 1, q_len, kv_len), -float("inf")
        )

    s_aux = kwargs.get("s_aux")
    if s_aux is not None:
        sinks = s_aux.to(device=attn_weights.device, dtype=torch.float32)
        if sinks.ndim == 1:
            sinks = sinks.reshape(1, -1, 1, 1).expand(b, -1, q_len, 1)
        elif sinks.ndim == 2:
            sinks = sinks.reshape(1, -1, 1, sinks.shape[-1]).expand(b, -1, q_len, -1)
        combined = torch.cat([attn_weights, sinks], dim=-1)
        probs = F.softmax(
            combined - combined.max(dim=-1, keepdim=True).values, dim=-1, dtype=torch.float32
        )[..., :kv_len]
    else:
        probs = torch.nan_to_num(F.softmax(attn_weights, dim=-1, dtype=torch.float32), nan=0.0)

    if dropout > 0.0 and getattr(module, "training", False):
        probs = F.dropout(probs, p=dropout, training=True)
    head_mask = kwargs.get("head_mask")
    if head_mask is not None:
        probs = probs * head_mask.to(device=probs.device, dtype=probs.dtype)
    out_dtype = _common_attention_dtype(query, value_states)
    attn_output = (
        torch.matmul(probs, value_states.float()).to(out_dtype).transpose(1, 2).contiguous()
    )
    return attn_output, (probs.to(out_dtype) if _wants_output_attentions(module, kwargs) else None)


def _attention(
    module: Any,
    query: Any,
    key: Any,
    value: Any,
    attention_mask: Any,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    if isinstance(key, CompressedLayer):
        layer = key
        can_fuse = (
            query.is_cuda
            and query.ndim == 4
            and query.shape[2] == 1
            and query.shape[0] == layer.keys.shape[0]
            and query.shape[-1] == layer.keys.shape[-1]
            and layer.keys.device == query.device
            and layer.keys.shape[1] > 0
            and query.shape[1] % layer.keys.shape[1] == 0
            and attention_mask is None
            and dropout == 0.0
            and not _has_unsupported_attention_modifier(module, layer, kwargs)
        )
        if can_fuse:
            scale = query.shape[-1] ** -0.5 if scaling is None else float(scaling)
            out = layer.attend(query, scale)
            if out is not None:
                layer.calls["fused_decode_calls"] += 1
                return out, None
        layer.calls["deq_sdpa_calls"] += 1
        key, value = layer.read()
        key = key.to(query.device) if key.device != query.device else key
        value = value.to(query.device) if value.device != query.device else value
    if _needs_eager_fallback(module, kwargs):
        return _eager_attention_fallback(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )
    if query.dtype != value.dtype or key.dtype != value.dtype:
        common = _common_attention_dtype(query, value)
        query = query.to(common) if query.dtype != common else query
        key = key.to(common) if key.dtype != common else key
        value = value.to(common) if value.dtype != common else value
    return sdpa_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        is_causal=is_causal,
        **kwargs,
    )


def register_compressed_kv_attention() -> str:
    """Idempotently register the compressed KV attention backend with ``transformers``."""
    global _ATTENTION_REGISTERED
    if _ATTENTION_REGISTERED:
        return ATTN_IMPL_NAME
    with _ATTN_LOCK:
        if _ATTENTION_REGISTERED:
            return ATTN_IMPL_NAME
        AttentionInterface.register(ATTN_IMPL_NAME, _attention)
        AttentionMaskInterface.register(ATTN_IMPL_NAME, sdpa_mask)
        _ATTENTION_REGISTERED = True
    return ATTN_IMPL_NAME


register_compressed_kv_attention()

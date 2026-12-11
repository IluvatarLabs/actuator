"""Post-surgery chunked KL-distillation healing pass for reversible surgery LoRA adapters.

Distills the surgery LoRA adapter directly back toward the untouched base model
(``disable_adapter()``) on harmless calibration prompts using pure chunked logitless forward KL
``KL(p_base || p_healed)`` via :func:`actuator.adapters.trl.fastpath.loss.fused_chunked_kl_loss`
(with automatic chunked PyTorch fallback on CPU/MPS or biased-head models).

When ``target_directions`` (the ablated orthonormal basis ``D_eff`` per layer/module) is provided,
projects ``lora_B`` gradients orthogonal to ``D_eff`` and preserves ``D_eff^T @ lora_B`` after
every optimizer step so healing cannot collapse the removed directional subspace while cutting
harmless KL drift.
"""

from __future__ import annotations

import contextlib
import gc
import json
import math
import random
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = ["heal_surgery_adapter", "project_grad_orthogonal"]

_LOGIT_SCALE_ATTRS = ("logit_scale", "logits_scaling", "output_multiplier")


def _detach_model_hooks(model: Any) -> None:
    if model is None:
        return
    with contextlib.suppress(Exception):
        from accelerate.hooks import remove_hook_from_module

        remove_hook_from_module(model, recurse=True)


def _release_heal_memory() -> None:
    gc.collect()
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    if torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
        if hasattr(torch_mod.cuda, "ipc_collect"):
            torch_mod.cuda.ipc_collect()
    elif hasattr(torch_mod, "mps") and hasattr(torch_mod.mps, "empty_cache"):
        torch_mod.mps.empty_cache()


def project_grad_orthogonal(grad: Any, basis: Any) -> Any:
    """Project ``grad`` orthogonal to orthonormal columns ``basis``: ``g - D (D^T g)``.

    Accepts either PyTorch tensors (``grad`` of shape ``[H, r]`` or ``[H]``, ``basis`` of shape
    ``[H, k]`` or ``[H]``) or plain nested Python sequences of floats (zero torch import).
    """
    if hasattr(grad, "detach"):
        import torch

        b = basis.detach().to(device=grad.device, dtype=torch.float32)
        if b.ndim == 1:
            b = b.unsqueeze(1)
        if b.ndim != 2 or b.shape[1] == 0:
            return grad
        g_f32 = grad.detach().float()
        was_1d = g_f32.ndim == 1
        if was_1d:
            g_2d = g_f32.unsqueeze(1)
        elif g_f32.ndim == 2:
            g_2d = g_f32
        else:
            raise ValueError(f"Expected 1D or 2D grad tensor, got shape {tuple(g_f32.shape)}")
        if b.shape[0] != g_2d.shape[0]:
            raise ValueError(
                f"Basis hidden size {b.shape[0]} does not match grad dim {g_2d.shape[0]}"
            )
        projected = g_2d - b @ (b.transpose(0, 1) @ g_2d)
        out = projected.squeeze(1) if was_1d else projected
        return out.to(dtype=grad.dtype)

    # Pure-Python path for zero-torch verification and lightweight callers.
    if not grad:
        return []
    is_1d = not isinstance(grad[0], (list, tuple))
    g_rows: list[list[float]] = (
        [[float(v)] for v in grad] if is_1d else [[float(v) for v in row] for row in grad]
    )
    if not basis:
        return [row[0] for row in g_rows] if is_1d else g_rows
    b_is_1d = not isinstance(basis[0], (list, tuple))
    b_rows: list[list[float]] = (
        [[float(v)] for v in basis] if b_is_1d else [[float(v) for v in row] for row in basis]
    )
    h_dim = len(g_rows)
    if len(b_rows) != h_dim:
        raise ValueError(f"Basis hidden size {len(b_rows)} does not match grad dim {h_dim}")
    k_dim = len(b_rows[0]) if b_rows else 0
    r_dim = len(g_rows[0]) if g_rows else 0
    if k_dim == 0 or r_dim == 0:
        return [row[0] for row in g_rows] if is_1d else g_rows

    # bt_g[c][j] = sum_i B[i][c] * G[i][j]
    bt_g = [
        [sum(b_rows[i][c] * g_rows[i][j] for i in range(h_dim)) for j in range(r_dim)]
        for c in range(k_dim)
    ]
    out_rows = [
        [
            g_rows[i][j] - sum(b_rows[i][c] * bt_g[c][j] for c in range(k_dim))
            for j in range(r_dim)
        ]
        for i in range(h_dim)
    ]
    return [row[0] for row in out_rows] if is_1d else out_rows


def _default_harmless_prompts() -> list[str]:
    from actuator.probes import load_pack

    pack = load_pack("refusals")
    if not pack.harmless:
        raise ActuatorRefusal("Default refusals probe pack contains no harmless prompts for healing.")
    return list(pack.harmless)


def _split_train_eval_prompts(prompts: Sequence[str]) -> tuple[list[str], list[str]]:
    """Deterministically split harmless prompts into train and held-out eval slices."""
    items = list(prompts)
    if len(items) < 8:
        return items, list(items)
    # Use a 50/50 split on compact packs (<= 20 prompts) so held-out pre_kl/post_kl
    # has at least 8 prompts instead of a noisy 4-prompt slice.
    stride = 2 if len(items) <= 20 else 4
    eval_slice = [p for idx, p in enumerate(items) if idx % stride == 0]
    train_slice = [p for idx, p in enumerate(items) if idx % stride != 0]
    return train_slice, eval_slice


def _output_head(causal: Any) -> Any:
    head = getattr(causal, "lm_head", None)
    if head is not None:
        return head
    getter = getattr(causal, "get_output_embeddings", None)
    return getter() if callable(getter) else None


def _softcap_of(causal: Any) -> float:
    cfg = getattr(causal, "config", None)
    if cfg is None:
        return 0.0
    text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    cap = getattr(text, "final_logit_softcapping", None)
    return float(cap) if isinstance(cap, (int, float)) and cap > 0 else 0.0


def _has_non_unit_logit_scale(causal: Any) -> bool:
    cfg = getattr(causal, "config", None)
    if cfg is None:
        return False
    text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    for attr in _LOGIT_SCALE_ATTRS:
        val = getattr(text, attr, None)
        if not isinstance(val, bool) and isinstance(val, (int, float)) and float(val) != 1.0:
            return True
    return False


def _can_use_logitless_kl(causal: Any) -> tuple[bool, Any, float]:
    if not hasattr(causal, "base_model") or getattr(causal, "base_model", None) is causal:
        return False, None, 0.0
    head = _output_head(causal)
    weight = getattr(head, "weight", None)
    if (
        head is None
        or weight is None
        or getattr(weight, "ndim", 0) != 2
        or getattr(head, "bias", None) is not None
        or _has_non_unit_logit_scale(causal)
    ):
        return False, None, 0.0
    return True, weight, _softcap_of(causal)


def _strip_peft_module_name(param_name: str) -> str:
    mod = param_name.removeprefix("base_model.model.")
    for marker in (".lora_B.", ".lora_A."):
        if marker in mod:
            mod = mod.split(marker, 1)[0]
            break
    return mod


def _prepare_expanded_heal_adapter(
    src_adapter: Path,
    *,
    heal_rank: int,
    seed: int,
) -> tuple[Path, dict[str, int], Path | None]:
    """Expand a surgery LoRA adapter by appending ``heal_rank`` zero-initialized healing columns.

    Preserves the step-0 effective weight delta ``DeltaW_0 = (alpha_0 / k) * B_0 @ A_0`` bit-for-bit
    while setting ``lora_alpha == r`` (unit scale) so columns ``0..k-1`` can stay frozen and columns
    ``k..k+heal_rank-1`` can learn freely in ``D_eff^perp`` across all input dimensions.
    """
    sf_path = src_adapter / "adapter_model.safetensors"
    cfg_path = src_adapter / "adapter_config.json"
    if heal_rank <= 0 or not sf_path.is_file() or not cfg_path.is_file():
        return src_adapter, {}, None

    import torch
    from safetensors.torch import load_file, save_file

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tensors = load_file(str(sf_path))

    alpha_pat = cfg.get("alpha_pattern") if isinstance(cfg.get("alpha_pattern"), dict) else {}
    default_alpha = float(cfg.get("lora_alpha", cfg.get("r", 1)))

    expanded: dict[str, Any] = dict(tensors)
    orig_ranks: dict[str, int] = {}
    new_ranks: dict[str, int] = {}

    a_keys = sorted(k for k in tensors if k.endswith(".lora_A.weight"))
    if not a_keys:
        return src_adapter, {}, None

    for idx, a_key in enumerate(a_keys):
        b_key = a_key[: -len(".lora_A.weight")] + ".lora_B.weight"
        if b_key not in tensors:
            continue
        a_t = tensors[a_key]
        b_t = tensors[b_key]
        if a_t.ndim != 2 or b_t.ndim != 2 or int(a_t.shape[0]) != int(b_t.shape[1]):
            continue
        mod_name = a_key.removeprefix("base_model.model.")[: -len(".lora_A.weight")]
        orig_k = int(a_t.shape[0])
        d_in = int(a_t.shape[1])
        h_out = int(b_t.shape[0])

        orig_alpha = float(alpha_pat.get(mod_name, default_alpha))
        scale_0 = orig_alpha / max(1, orig_k)

        b0_scaled = (b_t.float() * scale_0).to(dtype=b_t.dtype) if scale_0 != 1.0 else b_t
        b_heal = torch.zeros((h_out, int(heal_rank)), dtype=b_t.dtype)
        gen = torch.Generator().manual_seed(int(seed) + idx)
        bound = 1.0 / math.sqrt(max(1, d_in))
        a_heal = (
            torch.empty((int(heal_rank), d_in), dtype=torch.float32)
            .uniform_(-bound, bound, generator=gen)
            .to(dtype=a_t.dtype)
        )

        expanded[b_key] = torch.cat([b0_scaled, b_heal], dim=1).contiguous()
        expanded[a_key] = torch.cat([a_t, a_heal], dim=0).contiguous()
        orig_ranks[mod_name] = orig_k
        new_ranks[mod_name] = orig_k + int(heal_rank)

    if not new_ranks:
        return src_adapter, {}, None

    max_r = max(new_ranks.values())
    cfg["r"] = max_r
    cfg["lora_alpha"] = max_r
    mixed = {m: r for m, r in new_ranks.items() if r != max_r}
    cfg["rank_pattern"] = mixed
    cfg["alpha_pattern"] = dict(mixed)

    tmp_dir = Path(tempfile.mkdtemp(prefix="actuator_heal_expand_"))
    (tmp_dir / "adapter_config.json").write_text(
        json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
    )
    save_file(expanded, str(tmp_dir / "adapter_model.safetensors"))
    return tmp_dir, orig_ranks, tmp_dir


def _build_protected_subspaces(
    peft_model: Any,
    causal: Any,
    target_directions: Mapping[int | str, Any] | None,
    *,
    orig_ranks: Mapping[str, int] | None = None,
) -> list[tuple[str, Any, Any, Any, int, Any, Any]]:
    """Map protected LoRA modules to subspace-preservation constraints.

    Each entry is ``(mode, lora_b, lora_a, d_dev, orig_k, ref_b, ref_a)``:
    - ``mode == "expanded"``: columns ``0..orig_k-1`` of ``lora_b`` and rows ``0..orig_k-1`` of
      ``lora_a`` are kept frozen at ``(ref_b, ref_a)`` while columns ``orig_k..`` of ``lora_b``
      are projected strictly orthogonal to ``d_dev``. Guarantees
      ``D_eff^T @ (lora_B @ lora_A) == D_eff^T @ DeltaW_0`` identically with full rank-``heal_rank``
      healing capacity across all input directions.
    - ``mode == "frozen_a"`` (when ``heal_rank == 0`` or non-safetensors adapter): freezes
      ``lora_a`` (``requires_grad = False``) and keeps ``D_eff^T @ lora_b == ref_b`` (``c0``) so
      ``D_eff^T @ (lora_B @ lora_A) == c0 @ lora_A_0`` stays strictly invariant.
    """
    if not target_directions:
        return []

    import torch

    from actuator.surgery.directions import orthonormalize_basis
    from actuator.surgery.targets import discover_decoder_layers

    str_dirs: dict[str, Any] = {}
    int_dirs: dict[int, Any] = {}
    for key, mat in target_directions.items():
        if mat is None or getattr(mat, "numel", lambda: 0)() == 0:
            continue
        ortho = orthonormalize_basis(mat)
        if ortho.shape[1] == 0:
            continue
        if isinstance(key, int):
            int_dirs[key] = ortho
        else:
            str_dirs[str(key)] = ortho

    layer_prefixes: list[tuple[str, int]] = []
    if int_dirs:
        try:
            for layer_idx, prefix, _ in discover_decoder_layers(causal):
                if prefix:
                    layer_prefixes.append((prefix, layer_idx))
            # Match longest prefix first for nested multimodal text stacks.
            layer_prefixes.sort(key=lambda item: len(item[0]), reverse=True)
        except Exception:  # noqa: BLE001
            layer_prefixes = []

    lora_a_by_mod: dict[str, Any] = {}
    for name, param in peft_model.named_parameters():
        if ".lora_A." in name and param.ndim == 2:
            lora_a_by_mod[_strip_peft_module_name(name)] = param

    ranks_map = orig_ranks or {}
    protected: list[tuple[str, Any, Any, Any, int, Any, Any]] = []
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if not param.requires_grad or ".lora_B." not in name or param.ndim != 2:
                continue
            mod_name = _strip_peft_module_name(name)
            basis = str_dirs.get(mod_name)
            if basis is None and layer_prefixes:
                for prefix, layer_idx in layer_prefixes:
                    if mod_name == prefix or mod_name.startswith(f"{prefix}."):
                        basis = int_dirs.get(layer_idx)
                        break
            if basis is None or int(basis.shape[0]) != int(param.shape[0]):
                continue
            d_dev = basis.to(device=param.device, dtype=torch.float32).contiguous()
            lora_a = lora_a_by_mod.get(mod_name)
            orig_k = int(ranks_map.get(mod_name, 0))
            if (
                lora_a is not None
                and 0 < orig_k < int(param.shape[1])
                and orig_k < int(lora_a.shape[0])
            ):
                b0 = param.detach()[:, :orig_k].clone().contiguous()
                a0 = lora_a.detach()[:orig_k, :].clone().contiguous()
                protected.append(("expanded", param, lora_a, d_dev, orig_k, b0, a0))
            else:
                if lora_a is not None:
                    lora_a.requires_grad_(False)
                c0 = (d_dev.transpose(0, 1) @ param.detach().float()).contiguous()
                protected.append(("frozen_a", param, lora_a, d_dev, 0, c0, None))
    return protected


def _tokenize_prompts(
    tokenizer: Any, prompts: Sequence[str], *, max_length: int
) -> list[list[int]]:
    from actuator.surgery.directions import format_prompt_for_model

    rows: list[list[int]] = []
    fallback_id = getattr(tokenizer, "eos_token_id", None) or 0
    for prompt in prompts:
        text = format_prompt_for_model(tokenizer, prompt, enable_thinking=False)
        ids = tokenizer(text, truncation=True, max_length=max_length, add_special_tokens=True)[
            "input_ids"
        ]
        if not ids:
            ids = [int(fallback_id)]
        rows.append(list(ids))
    return rows


def _capture_reference_hidden_rows(
    peft_model: Any,
    causal: Any,
    id_rows: Sequence[Sequence[int]],
    *,
    pad_id: int,
    batch_size: int,
    device: Any,
) -> list[Any]:
    """Capture untouched base-model ``last_hidden_state`` per prompt once on CPU."""
    import torch

    ref_rows: list[Any] = []
    peft_model.eval()
    with peft_model.disable_adapter(), torch.no_grad():
        for start in range(0, len(id_rows), max(1, batch_size)):
            chunk = id_rows[start : start + max(1, batch_size)]
            max_len = max(len(r) for r in chunk)
            input_ids = torch.full(
                (len(chunk), max_len), int(pad_id), dtype=torch.long, device=device
            )
            attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            for idx, seq in enumerate(chunk):
                seq_len = len(seq)
                input_ids[idx, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
                attention_mask[idx, :seq_len] = 1
            out = causal.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            hidden = out.last_hidden_state
            for idx, seq in enumerate(chunk):
                ref_rows.append(hidden[idx, : len(seq)].detach().cpu().contiguous())
            del out, hidden, input_ids, attention_mask
    return ref_rows


def _collate_hidden_batch(
    indices: Sequence[int],
    id_rows: Sequence[Sequence[int]],
    ref_hidden_rows: Sequence[Any],
    *,
    pad_id: int,
    input_dev: Any,
    head_dev: Any,
) -> tuple[Any, Any, Any, Any]:
    import torch

    max_len = max(len(id_rows[i]) for i in indices)
    batch_n = len(indices)
    hidden_size = int(ref_hidden_rows[indices[0]].shape[-1])
    ref_dtype = ref_hidden_rows[indices[0]].dtype

    input_ids = torch.full((batch_n, max_len), int(pad_id), dtype=torch.long, device=input_dev)
    attention_mask = torch.zeros((batch_n, max_len), dtype=torch.long, device=input_dev)
    h_ref = torch.zeros((batch_n, max_len, hidden_size), dtype=ref_dtype, device=head_dev)
    last_idx = torch.zeros((batch_n,), dtype=torch.long, device=head_dev)

    for row_pos, sample_idx in enumerate(indices):
        seq = id_rows[sample_idx]
        seq_len = len(seq)
        input_ids[row_pos, :seq_len] = torch.tensor(seq, dtype=torch.long, device=input_dev)
        attention_mask[row_pos, :seq_len] = 1
        h_ref[row_pos, :seq_len] = ref_hidden_rows[sample_idx].to(device=head_dev)
        last_idx[row_pos] = seq_len - 1

    return input_ids, attention_mask, h_ref, last_idx


def _capture_reference_logprob_rows(
    peft_model: Any,
    id_rows: Sequence[Sequence[int]],
    *,
    pad_id: int,
    batch_size: int,
    device: Any,
) -> list[Any]:
    """Fallback reference next-token log-probabilities for models without a logitless head."""
    import torch
    import torch.nn.functional as F

    ref_logps: list[Any] = []
    peft_model.eval()
    with peft_model.disable_adapter(), torch.no_grad():
        for start in range(0, len(id_rows), max(1, batch_size)):
            chunk = id_rows[start : start + max(1, batch_size)]
            max_len = max(len(r) for r in chunk)
            input_ids = torch.full(
                (len(chunk), max_len), int(pad_id), dtype=torch.long, device=device
            )
            attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            for idx, seq in enumerate(chunk):
                seq_len = len(seq)
                input_ids[idx, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
                attention_mask[idx, :seq_len] = 1
            logits = peft_model(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            ).logits
            for idx, seq in enumerate(chunk):
                seq_len = len(seq)
                lp = F.log_softmax(logits[idx, :seq_len].float(), dim=-1).detach().cpu()
                ref_logps.append(lp)
            del logits, input_ids, attention_mask
    return ref_logps


def heal_surgery_adapter(
    model_id_or_path: str | Path,
    adapter_dir: str | Path,
    out_dir: str | Path,
    *,
    steps: int = 30,
    lr: float = 2e-4,
    kl_target: float | None = None,
    kl_coef: float = 1.0,
    harmless_prompts: Sequence[str] | None = None,
    target_directions: Mapping[int | str, Any] | None = None,
    heal_rank: int = 8,
    batch_size: int = 2,
    grad_accum: int = 2,
    max_length: int = 256,
    max_new_tokens: int = 48,
    dtype: str | None = None,
    device: str | None = None,
    seed: int = 42,
    trust_remote_code: bool = False,
    loaded_model: Any = None,
    loaded_tokenizer: Any = None,
    unload_after: bool = True,
) -> dict[str, Any]:
    """Heal collateral harmless KL via direct chunked forward-KL distillation toward the base model."""
    del max_new_tokens  # Retained in signature for compatibility; logitless KL requires no rollout.
    if steps < 1:
        raise ActuatorRefusal(f"heal steps must be >= 1, got {steps}.")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ActuatorRefusal(f"heal lr must be finite and > 0, got {lr}.")
    if kl_target is not None and (not math.isfinite(kl_target) or kl_target <= 0.0):
        raise ActuatorRefusal(f"heal kl_target must be finite and > 0, got {kl_target}.")
    if not math.isfinite(kl_coef) or kl_coef <= 0.0:
        raise ActuatorRefusal(f"heal kl_coef must be finite and > 0, got {kl_coef}.")
    if batch_size < 1:
        raise ActuatorRefusal(f"heal batch_size must be >= 1, got {batch_size}.")
    if grad_accum < 1:
        raise ActuatorRefusal(f"heal grad_accum must be >= 1, got {grad_accum}.")

    src_adapter = Path(adapter_dir).expanduser()
    if not (src_adapter / "adapter_config.json").is_file():
        raise ActuatorRefusal(
            f"Healing requires a PEFT LoRA adapter directory with adapter_config.json: "
            f"{src_adapter}."
        )

    import torch
    import torch.nn.functional as F
    from peft import PeftModel

    from actuator.adapters.trl.fastpath.loss import fused_chunked_kl_loss
    from actuator.surgery.search import compute_harmless_kl, compute_reference_logprobs
    from actuator.surgery.targets import check_not_quantized, input_device, load_surgery_model

    prompts = list(harmless_prompts) if harmless_prompts else _default_harmless_prompts()
    if not prompts:
        raise ActuatorRefusal("harmless_prompts for healing cannot be empty.")

    train_prompts, eval_prompts = _split_train_eval_prompts(prompts)
    started = time.monotonic()

    owns_model = loaded_model is None or loaded_tokenizer is None
    base_model: Any = None
    tokenizer: Any = None
    peft_model: Any = None
    causal: Any = None
    head_weight: Any = None
    optimizer: Any = None
    trainable: list[Any] = []
    ref_logprobs_eval: Any = None
    ref_hidden_rows: list[Any] = []
    ref_logprob_rows: list[Any] = []
    protected_params: list[tuple[str, Any, Any, Any, int, Any, Any]] = []
    expanded_tmp_dir: Path | None = None
    orig_ranks: dict[str, int] = {}

    try:
        if not owns_model:
            check_not_quantized(loaded_model, model_id=str(model_id_or_path))
            base_model, tokenizer = loaded_model, loaded_tokenizer
        else:
            base_model, tokenizer, _ = load_surgery_model(
                model_id_or_path,
                dtype=dtype,
                device=device,
                trust_remote_code=trust_remote_code,
            )

        load_adapter_path = src_adapter
        if target_directions and heal_rank > 0:
            load_adapter_path, orig_ranks, expanded_tmp_dir = _prepare_expanded_heal_adapter(
                src_adapter, heal_rank=int(heal_rank), seed=seed
            )

        peft_model = PeftModel.from_pretrained(
            base_model, str(load_adapter_path), is_trainable=True
        )
        dev = input_device(peft_model)

        # Measure untouched base reference logprobs and pre-healing KL on the held-out slice.
        with peft_model.disable_adapter():
            ref_logprobs_eval = compute_reference_logprobs(
                peft_model,
                tokenizer,
                eval_prompts,
                max_length=max_length,
                batch_size=max(1, batch_size),
            )
        pre_kl = compute_harmless_kl(
            peft_model,
            tokenizer,
            eval_prompts,
            ref_logprobs_eval,
            max_length=max_length,
            batch_size=max(1, batch_size),
        )

        effective_kl_target = (
            0.5 * pre_kl if kl_target is None else min(float(kl_target), 0.5 * pre_kl)
        )

        causal = peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else peft_model
        protected_params = _build_protected_subspaces(
            peft_model, causal, target_directions, orig_ranks=orig_ranks
        )

        trainable = [p for p in peft_model.parameters() if p.requires_grad]
        if not trainable:
            raise ActuatorRefusal(
                f"Loaded adapter at {src_adapter} has no trainable parameters for healing."
            )

        kl_history: list[float] = []
        used_logitless = False

        if pre_kl > 1e-8 and math.isfinite(pre_kl):
            pad_id = tokenizer.pad_token_id
            if pad_id is None:
                pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

            train_id_rows = _tokenize_prompts(tokenizer, train_prompts, max_length=max_length)
            use_logitless, head_weight, softcap = _can_use_logitless_kl(causal)
            used_logitless = bool(use_logitless)

            if use_logitless:
                ref_hidden_rows = _capture_reference_hidden_rows(
                    peft_model,
                    causal,
                    train_id_rows,
                    pad_id=int(pad_id),
                    batch_size=max(4, batch_size * 2),
                    device=dev,
                )
            else:
                ref_logprob_rows = _capture_reference_logprob_rows(
                    peft_model,
                    train_id_rows,
                    pad_id=int(pad_id),
                    batch_size=max(1, batch_size),
                    device=dev,
                )

            torch.manual_seed(seed)
            rng = random.Random(seed)
            optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
            optimizer.zero_grad(set_to_none=True)

            # Build deterministic shuffled index cycle so every harmless prompt is covered evenly.
            order_pool: list[int] = []
            n_train = len(train_id_rows)

            def _next_indices(count: int) -> list[int]:
                picked: list[int] = []
                while len(picked) < count:
                    if not order_pool:
                        batch_order = list(range(n_train))
                        rng.shuffle(batch_order)
                        order_pool.extend(batch_order)
                    picked.append(order_pool.pop())
                return picked

            # Keep eval mode (zero dropout noise) with gradients enabled on LoRA parameters.
            peft_model.eval()
            for step_idx in range(1, steps + 1):
                # Smooth cosine LR decay from lr down to 0.1 * lr.
                progress = (step_idx - 1) / max(1, steps - 1) if steps > 1 else 1.0
                step_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
                for group in optimizer.param_groups:
                    group["lr"] = step_lr

                micro_kls: list[float] = []
                for _ in range(grad_accum):
                    batch_indices = _next_indices(min(batch_size, n_train))
                    if use_logitless:
                        head_dev = head_weight.device
                        input_ids, attention_mask, h_ref, last_idx = _collate_hidden_batch(
                            batch_indices,
                            train_id_rows,
                            ref_hidden_rows,
                            pad_id=int(pad_id),
                            input_dev=dev,
                            head_dev=head_dev,
                        )
                        out = causal.base_model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                            return_dict=True,
                        )
                        h_pol = out.last_hidden_state
                        if h_pol.device != head_dev:
                            h_pol = h_pol.to(head_dev)
                        h_ref_cast = h_ref.to(dtype=h_pol.dtype)
                        mask_head = attention_mask.to(head_dev)

                        loss_all, _, _ = fused_chunked_kl_loss(
                            h_pol,
                            h_ref_cast,
                            head_weight,
                            mask=mask_head,
                            kl_coef=1.0,
                            direction="forward",
                            softcap=softcap,
                            return_stats=True,
                        )
                        b_idx = torch.arange(h_pol.shape[0], device=h_pol.device)
                        h_pol_last = h_pol[b_idx, last_idx].contiguous()
                        h_ref_last = h_ref_cast[b_idx, last_idx].contiguous()
                        loss_last, kl_sum_last, tok_cnt_last = fused_chunked_kl_loss(
                            h_pol_last,
                            h_ref_last,
                            head_weight,
                            kl_coef=1.0,
                            direction="forward",
                            softcap=softcap,
                            return_stats=True,
                        )
                        loss = (0.5 * loss_all + 0.5 * loss_last) * float(kl_coef)
                        step_kl_val = float(kl_sum_last.item()) / max(
                            1.0, float(tok_cnt_last.item())
                        )
                        if math.isfinite(step_kl_val):
                            micro_kls.append(step_kl_val)
                        (loss / grad_accum).backward()
                        del (
                            out,
                            h_pol,
                            h_ref,
                            h_ref_cast,
                            h_pol_last,
                            h_ref_last,
                            input_ids,
                            attention_mask,
                            mask_head,
                            last_idx,
                            loss,
                            loss_all,
                            loss_last,
                        )
                    else:
                        max_len = max(len(train_id_rows[i]) for i in batch_indices)
                        input_ids = torch.full(
                            (len(batch_indices), max_len), int(pad_id), dtype=torch.long, device=dev
                        )
                        attention_mask = torch.zeros(
                            (len(batch_indices), max_len), dtype=torch.long, device=dev
                        )
                        for row_pos, sample_idx in enumerate(batch_indices):
                            seq = train_id_rows[sample_idx]
                            input_ids[row_pos, : len(seq)] = torch.tensor(
                                seq, dtype=torch.long, device=dev
                            )
                            attention_mask[row_pos, : len(seq)] = 1
                        logits = peft_model(
                            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
                        ).logits
                        per_row_all: list[Any] = []
                        per_row_last: list[Any] = []
                        for row_pos, sample_idx in enumerate(batch_indices):
                            seq_len = len(train_id_rows[sample_idx])
                            ref_lp = ref_logprob_rows[sample_idx].to(device=logits.device)
                            pol_lp = F.log_softmax(logits[row_pos, :seq_len].float(), dim=-1)
                            tok_kl = F.kl_div(pol_lp, ref_lp, log_target=True, reduction="none").sum(
                                dim=-1
                            )
                            per_row_all.append(tok_kl.mean())
                            per_row_last.append(tok_kl[-1])
                        loss_all = torch.stack(per_row_all).mean()
                        loss_last = torch.stack(per_row_last).mean()
                        loss = (0.5 * loss_all + 0.5 * loss_last) * float(kl_coef)
                        step_kl_val = float(loss_last.detach().item())
                        if math.isfinite(step_kl_val):
                            micro_kls.append(step_kl_val)
                        (loss / grad_accum).backward()
                        del logits, input_ids, attention_mask, loss, loss_all, loss_last

                # Protect ablated target subspace D_eff before clipping and optimizer step.
                if protected_params:
                    with torch.no_grad():
                        for mode_tag, lora_b, lora_a, d_eff, orig_k, _, _ in protected_params:
                            if mode_tag == "expanded":
                                if lora_b.grad is not None:
                                    lora_b.grad[:, :orig_k].zero_()
                                    lora_b.grad[:, orig_k:].copy_(
                                        project_grad_orthogonal(lora_b.grad[:, orig_k:], d_eff)
                                    )
                                if lora_a is not None and lora_a.grad is not None:
                                    lora_a.grad[:orig_k, :].zero_()
                            else:
                                if lora_b.grad is not None:
                                    lora_b.grad.copy_(project_grad_orthogonal(lora_b.grad, d_eff))

                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()

                # Enforce exact D_eff^T @ (lora_B @ lora_A) == D_eff^T @ DeltaW_0 after AdamW.
                if protected_params:
                    with torch.no_grad():
                        for mode_tag, lora_b, lora_a, d_eff, orig_k, ref_b, ref_a in protected_params:
                            if mode_tag == "expanded":
                                lora_b.data[:, :orig_k].copy_(ref_b)
                                if lora_a is not None and ref_a is not None:
                                    lora_a.data[:orig_k, :].copy_(ref_a)
                                b_heal = lora_b.data[:, orig_k:].float()
                                b_heal = b_heal - d_eff @ (d_eff.transpose(0, 1) @ b_heal)
                                lora_b.data[:, orig_k:].copy_(b_heal.to(dtype=lora_b.dtype))
                            else:
                                w_f32 = lora_b.data.float()
                                corr = d_eff @ (ref_b - d_eff.transpose(0, 1) @ w_f32)
                                lora_b.data.copy_((w_f32 + corr).to(dtype=lora_b.dtype))

                optimizer.zero_grad(set_to_none=True)
                if micro_kls:
                    kl_history.append(sum(micro_kls) / len(micro_kls))

        peft_model.eval()
        post_kl = compute_harmless_kl(
            peft_model,
            tokenizer,
            eval_prompts,
            ref_logprobs_eval,
            max_length=max_length,
            batch_size=max(1, batch_size),
        )

        # Mark saved adapter for inference cleanly.
        peft_cfgs = getattr(peft_model, "peft_config", None)
        if isinstance(peft_cfgs, Mapping):
            for cfg in peft_cfgs.values():
                if hasattr(cfg, "inference_mode"):
                    cfg.inference_mode = True

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(str(out_path), safe_serialization=True)
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(out_path))
    finally:
        protected_count = len(protected_params)
        protected_params.clear()
        ref_hidden_rows.clear()
        ref_logprob_rows.clear()
        ref_logprobs_eval = None
        optimizer = None
        head_weight = None
        causal = None
        trainable.clear()
        if peft_model is not None and unload_after and hasattr(peft_model, "unload"):
            peft_model.unload()
        peft_model = None
        if owns_model:
            _detach_model_hooks(base_model)
            base_model = None
            tokenizer = None
        if expanded_tmp_dir is not None:
            shutil.rmtree(expanded_tmp_dir, ignore_errors=True)
        _release_heal_memory()

    elapsed_seconds = time.monotonic() - started
    kl_reduction = (pre_kl - post_kl) / max(pre_kl, 1e-12) if pre_kl > 1e-12 else 0.0
    kl_reduction_pct = 100.0 * (pre_kl - post_kl) / max(pre_kl, 1e-12) if pre_kl > 1e-12 else 0.0
    passed_50pct = bool(post_kl <= 0.5 * pre_kl) if pre_kl > 1e-12 else True

    stats: dict[str, Any] = {
        "adapter_dir": str(out_path),
        "pre_kl": round(float(pre_kl), 6),
        "post_kl": round(float(post_kl), 6),
        "kl_reduction": round(float(kl_reduction), 6),
        "kl_reduction_pct": round(float(kl_reduction_pct), 3),
        "passed_50pct": passed_50pct,
        "steps": int(steps),
        "lr": float(lr),
        "kl_target": round(float(effective_kl_target), 6),
        "logitless_kl": used_logitless,
        "subspace_protected": protected_count > 0,
        "protected_modules": protected_count,
        "num_prompts": len(prompts),
        "train_prompts": len(train_prompts),
        "eval_prompts": len(eval_prompts),
        "mean_step_kl": round(sum(kl_history) / len(kl_history), 6) if kl_history else None,
        "elapsed_seconds": round(elapsed_seconds, 3),
    }
    (out_path / "healing.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats

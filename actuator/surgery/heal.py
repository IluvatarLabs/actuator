"""Post-surgery chunked KL-distillation healing pass for reversible surgery LoRA adapters."""

from __future__ import annotations

import json
import math
import random
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.surgery.targets import (
    _can_use_logitless_kl,
    _detach_model_hooks,
    _next_pool_indices,
    _release_gpu_memory,
    _validate_options,
)

__all__ = ["heal_surgery_adapter", "project_grad_orthogonal"]

_HEAL_DEFAULTS: dict[str, Any] = {
    "kl_target": None,
    "kl_coef": 1.0,
    "heal_rank": 8,
    "batch_size": 2,
    "grad_accum": 2,
    "max_length": 256,
    "max_new_tokens": 48,
    "dtype": None,
    "device": None,
    "seed": 42,
    "trust_remote_code": False,
    "loaded_model": None,
    "loaded_tokenizer": None,
    "unload_after": True,
}


def project_grad_orthogonal(grad: Any, basis: Any) -> Any:
    """Project ``grad`` orthogonal to orthonormal columns ``basis``: ``g - D (D^T g)``."""
    if hasattr(grad, "detach"):
        import torch

        b = basis.detach().to(device=grad.device, dtype=torch.float32)
        if b.ndim == 1:
            b = b.unsqueeze(1)
        if b.ndim != 2 or b.shape[1] == 0:
            return grad
        g_f32 = grad.detach().float()
        was_1d = g_f32.ndim == 1
        if not was_1d and g_f32.ndim != 2:
            raise ValueError(f"Expected 1D or 2D grad tensor, got shape {tuple(g_f32.shape)}")
        g_2d = g_f32.unsqueeze(1) if was_1d else g_f32
        if b.shape[0] != g_2d.shape[0]:
            raise ValueError(
                f"Basis hidden size {b.shape[0]} does not match grad dim {g_2d.shape[0]}"
            )
        projected = g_2d - b @ (b.transpose(0, 1) @ g_2d)
        return (projected.squeeze(1) if was_1d else projected).to(dtype=grad.dtype)

    if not grad:
        return []
    is_1d = not isinstance(grad[0], (list, tuple))
    g_rows = [[float(v)] for v in grad] if is_1d else [[float(v) for v in row] for row in grad]
    if not basis:
        return [row[0] for row in g_rows] if is_1d else g_rows
    b_is_1d = not isinstance(basis[0], (list, tuple))
    b_rows = [[float(v)] for v in basis] if b_is_1d else [[float(v) for v in row] for row in basis]
    h_dim = len(g_rows)
    if len(b_rows) != h_dim:
        raise ValueError(f"Basis hidden size {len(b_rows)} does not match grad dim {h_dim}")
    k_dim = len(b_rows[0]) if b_rows else 0
    r_dim = len(g_rows[0]) if g_rows else 0
    if k_dim == 0 or r_dim == 0:
        return [row[0] for row in g_rows] if is_1d else g_rows
    bt_g = [
        [sum(b_rows[i][c] * g_rows[i][j] for i in range(h_dim)) for j in range(r_dim)]
        for c in range(k_dim)
    ]
    out_rows = [
        [g_rows[i][j] - sum(b_rows[i][c] * bt_g[c][j] for c in range(k_dim)) for j in range(r_dim)]
        for i in range(h_dim)
    ]
    return [row[0] for row in out_rows] if is_1d else out_rows


def _default_harmless_prompts() -> list[str]:
    from actuator.probes import load_pack

    pack = load_pack("refusals")
    if not pack.harmless:
        raise ActuatorRefusal(
            "Default refusals probe pack contains no harmless prompts for healing."
        )
    return list(pack.harmless)


def _split_train_eval_prompts(prompts: Sequence[str]) -> tuple[list[str], list[str]]:
    items = list(prompts)
    if len(items) < 8:
        return items, list(items)
    stride = 2 if len(items) <= 20 else 4
    return [p for i, p in enumerate(items) if i % stride != 0], [
        p for i, p in enumerate(items) if i % stride == 0
    ]


def _strip_peft_module_name(param_name: str) -> str:
    mod = param_name.removeprefix("base_model.model.")
    for marker in (".lora_B.", ".lora_A."):
        if marker in mod:
            return mod.split(marker, 1)[0]
    return mod


def _prepare_expanded_heal_adapter(
    src_adapter: Path, *, heal_rank: int, seed: int
) -> tuple[Path, dict[str, int], Path | None]:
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

    for idx, a_key in enumerate(sorted(k for k in tensors if k.endswith(".lora_A.weight"))):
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
        scale_0 = float(alpha_pat.get(mod_name, default_alpha)) / max(1, orig_k)
        b0_scaled = (b_t.float() * scale_0).to(dtype=b_t.dtype) if scale_0 != 1.0 else b_t
        gen = torch.Generator().manual_seed(int(seed) + idx)
        bound = 1.0 / math.sqrt(max(1, d_in))
        a_heal = (
            torch.empty((int(heal_rank), d_in), dtype=torch.float32)
            .uniform_(-bound, bound, generator=gen)
            .to(dtype=a_t.dtype)
        )
        expanded[b_key] = torch.cat(
            [b0_scaled, torch.zeros((h_out, int(heal_rank)), dtype=b_t.dtype)], dim=1
        ).contiguous()
        expanded[a_key] = torch.cat([a_t, a_heal], dim=0).contiguous()
        orig_ranks[mod_name], new_ranks[mod_name] = orig_k, orig_k + int(heal_rank)

    if not new_ranks:
        return src_adapter, {}, None
    max_r = max(new_ranks.values())
    mixed = {m: r for m, r in new_ranks.items() if r != max_r}
    cfg.update(
        {"r": max_r, "lora_alpha": max_r, "rank_pattern": mixed, "alpha_pattern": dict(mixed)}
    )
    tmp_dir = Path(tempfile.mkdtemp(prefix="actuator_heal_expand_"))
    (tmp_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    save_file(expanded, str(tmp_dir / "adapter_model.safetensors"))
    return tmp_dir, orig_ranks, tmp_dir


def _build_protected_subspaces(
    peft_model: Any,
    causal: Any,
    target_directions: Mapping[int | str, Any] | None,
    *,
    orig_ranks: Mapping[str, int] | None = None,
) -> list[tuple[str, Any, Any, Any, int, Any, Any]]:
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
        if ortho.shape[1] > 0:
            (int_dirs if isinstance(key, int) else str_dirs)[
                key if isinstance(key, int) else str(key)
            ] = ortho

    layer_prefixes: list[tuple[str, int]] = []
    if int_dirs:
        try:
            layer_prefixes = sorted(
                ((prefix, idx) for idx, prefix, _ in discover_decoder_layers(causal) if prefix),
                key=lambda item: len(item[0]),
                reverse=True,
            )
        except (ActuatorRefusal, AttributeError, RuntimeError, ValueError):
            layer_prefixes = []

    lora_a_by_mod = {
        _strip_peft_module_name(name): param
        for name, param in peft_model.named_parameters()
        if ".lora_A." in name and param.ndim == 2
    }
    ranks_map = orig_ranks or {}
    protected: list[tuple[str, Any, Any, Any, int, Any, Any]] = []
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if not param.requires_grad or ".lora_B." not in name or param.ndim != 2:
                continue
            mod_name = _strip_peft_module_name(name)
            basis = str_dirs.get(mod_name)
            if basis is None:
                basis = next(
                    (
                        int_dirs.get(li)
                        for pfx, li in layer_prefixes
                        if mod_name == pfx or mod_name.startswith(f"{pfx}.")
                    ),
                    None,
                )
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
                protected.append(
                    (
                        "expanded",
                        param,
                        lora_a,
                        d_dev,
                        orig_k,
                        param.detach()[:, :orig_k].clone().contiguous(),
                        lora_a.detach()[:orig_k, :].clone().contiguous(),
                    )
                )
            else:
                if lora_a is not None:
                    lora_a.requires_grad_(False)
                protected.append(
                    (
                        "frozen_a",
                        param,
                        lora_a,
                        d_dev,
                        0,
                        (d_dev.transpose(0, 1) @ param.detach().float()).contiguous(),
                        None,
                    )
                )
    return protected


def _tokenize_prompts(
    tokenizer: Any, prompts: Sequence[str], *, max_length: int
) -> list[list[int]]:
    from actuator.surgery.directions import format_prompt_for_model

    fallback_id = int(getattr(tokenizer, "eos_token_id", None) or 0)
    rows: list[list[int]] = []
    for prompt in prompts:
        text = format_prompt_for_model(tokenizer, prompt, enable_thinking=False)
        ids = tokenizer(text, truncation=True, max_length=max_length, add_special_tokens=True)[
            "input_ids"
        ]
        rows.append(list(ids) if ids else [fallback_id])
    return rows


def _pack_id_batch(seqs: Sequence[Sequence[int]], *, pad_id: int, device: Any) -> tuple[Any, Any]:
    import torch

    max_len = max(len(r) for r in seqs)
    input_ids = torch.full((len(seqs), max_len), int(pad_id), dtype=torch.long, device=device)
    attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
    for idx, seq in enumerate(seqs):
        input_ids[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        attn_mask[idx, : len(seq)] = 1
    return input_ids, attn_mask


def _capture_reference_rows(
    peft_model: Any,
    backbone: Any | None,
    id_rows: Sequence[Sequence[int]],
    *,
    pad_id: int,
    batch_size: int,
    device: Any,
    use_logitless: bool,
) -> list[Any]:
    import torch
    import torch.nn.functional as F

    refs: list[Any] = []
    peft_model.eval()
    with peft_model.disable_adapter(), torch.no_grad():
        for start in range(0, len(id_rows), max(1, batch_size)):
            chunk = id_rows[start : start + max(1, batch_size)]
            input_ids, attn_mask = _pack_id_batch(chunk, pad_id=pad_id, device=device)
            if use_logitless and backbone is not None:
                hidden = backbone(
                    input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True
                ).last_hidden_state
                for idx, seq in enumerate(chunk):
                    refs.append(hidden[idx, : len(seq)].detach().cpu().contiguous())
                del hidden
            else:
                logits = peft_model(
                    input_ids=input_ids, attention_mask=attn_mask, use_cache=False
                ).logits
                for idx, seq in enumerate(chunk):
                    refs.append(
                        F.log_softmax(logits[idx, : len(seq)].float(), dim=-1).detach().cpu()
                    )
                del logits
            del input_ids, attn_mask
    return refs


def _heal_microbatch_backward(
    peft_model: Any,
    backbone: Any | None,
    head_weight: Any | None,
    batch_indices: Sequence[int],
    train_id_rows: Sequence[Sequence[int]],
    ref_rows: Sequence[Any],
    *,
    state: Mapping[str, Any],
) -> float:
    import torch
    import torch.nn.functional as F

    from actuator.adapters.trl.fastpath.loss import fused_chunked_kl_loss

    pad_id = state["pad_id"]
    dev = state["dev"]
    grad_accum = state["grad_accum"]
    kl_coef = state["kl_coef"]
    seqs = [train_id_rows[i] for i in batch_indices]
    input_ids, attn_mask = _pack_id_batch(seqs, pad_id=pad_id, device=dev)

    if state["use_logitless"] and backbone is not None and head_weight is not None:
        head_dev = head_weight.device
        h_ref = torch.zeros(
            (len(seqs), input_ids.shape[1], int(ref_rows[batch_indices[0]].shape[-1])),
            dtype=ref_rows[batch_indices[0]].dtype,
            device=head_dev,
        )
        last_idx = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long, device=head_dev)
        for pos, sample_idx in enumerate(batch_indices):
            h_ref[pos, : len(seqs[pos])] = ref_rows[sample_idx].to(device=head_dev)
        h_pol = backbone(
            input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True
        ).last_hidden_state
        if h_pol.device != head_dev:
            h_pol = h_pol.to(head_dev)
        h_ref_cast = h_ref.to(dtype=h_pol.dtype)
        mask_head = attn_mask.to(head_dev)
        loss_all, _, _ = fused_chunked_kl_loss(
            h_pol,
            h_ref_cast,
            head_weight,
            mask=mask_head,
            kl_coef=1.0,
            direction="forward",
            softcap=state["softcap"],
            return_stats=True,
        )
        b_idx = torch.arange(h_pol.shape[0], device=h_pol.device)
        loss_last, kl_sum_last, tok_cnt_last = fused_chunked_kl_loss(
            h_pol[b_idx, last_idx].contiguous(),
            h_ref_cast[b_idx, last_idx].contiguous(),
            head_weight,
            kl_coef=1.0,
            direction="forward",
            softcap=state["softcap"],
            return_stats=True,
        )
        ((0.5 * loss_all + 0.5 * loss_last) * kl_coef / grad_accum).backward()
        step_kl = float(kl_sum_last.item()) / max(1.0, float(tok_cnt_last.item()))
        del h_pol, h_ref, h_ref_cast, mask_head, last_idx, loss_all, loss_last, input_ids, attn_mask
        return step_kl

    logits = peft_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
    per_all = []
    per_last = []
    for pos, sample_idx in enumerate(batch_indices):
        seq_len = len(seqs[pos])
        pol_lp = F.log_softmax(logits[pos, :seq_len].float(), dim=-1)
        tok_kl = F.kl_div(
            pol_lp, ref_rows[sample_idx].to(device=logits.device), log_target=True, reduction="none"
        ).sum(dim=-1)
        per_all.append(tok_kl.mean())
        per_last.append(tok_kl[-1])
    loss_all = torch.stack(per_all).mean()
    loss_last = torch.stack(per_last).mean()
    ((0.5 * loss_all + 0.5 * loss_last) * kl_coef / grad_accum).backward()
    step_kl = float(loss_last.detach().item())
    del logits, input_ids, attn_mask, loss_all, loss_last
    return step_kl


def _project_protected_grads(
    protected_params: Sequence[tuple[str, Any, Any, Any, int, Any, Any]],
) -> None:
    import torch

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
            elif lora_b.grad is not None:
                lora_b.grad.copy_(project_grad_orthogonal(lora_b.grad, d_eff))


def _restore_protected_weights(
    protected_params: Sequence[tuple[str, Any, Any, Any, int, Any, Any]],
) -> None:
    import torch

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
                lora_b.data.copy_(
                    (w_f32 + d_eff @ (ref_b - d_eff.transpose(0, 1) @ w_f32)).to(dtype=lora_b.dtype)
                )


def _run_heal_steps(
    peft_model: Any,
    causal: Any,
    tokenizer: Any,
    train_prompts: Sequence[str],
    protected_params: Sequence[tuple[str, Any, Any, Any, int, Any, Any]],
    trainable: Sequence[Any],
    *,
    cfg: Mapping[str, Any],
) -> tuple[list[float], bool]:
    import torch

    pad_id = tokenizer.pad_token_id
    pad_id = int(pad_id if pad_id is not None else (tokenizer.eos_token_id or 0))
    train_id_rows = _tokenize_prompts(tokenizer, train_prompts, max_length=cfg["max_length"])
    use_logitless, backbone, head_weight, softcap = _can_use_logitless_kl(causal)
    ref_rows = _capture_reference_rows(
        peft_model,
        backbone,
        train_id_rows,
        pad_id=pad_id,
        batch_size=max(4, cfg["batch_size"] * 2) if use_logitless else max(1, cfg["batch_size"]),
        device=cfg["dev"],
        use_logitless=use_logitless,
    )

    torch.manual_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])
    optimizer = torch.optim.AdamW(list(trainable), lr=cfg["lr"], weight_decay=0.0)
    optimizer.zero_grad(set_to_none=True)
    order_pool: list[int] = []
    all_idx = list(range(len(train_id_rows)))
    mb_state = {
        "pad_id": pad_id,
        "dev": cfg["dev"],
        "grad_accum": cfg["grad_accum"],
        "kl_coef": float(cfg["kl_coef"]),
        "use_logitless": use_logitless,
        "softcap": softcap,
    }
    kl_history: list[float] = []
    peft_model.eval()
    steps = int(cfg["steps"])
    for step_idx in range(1, steps + 1):
        progress = (step_idx - 1) / max(1, steps - 1) if steps > 1 else 1.0
        step_lr = cfg["lr"] * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = step_lr
        micro_kls: list[float] = []
        for _ in range(cfg["grad_accum"]):
            batch_indices = _next_pool_indices(
                rng, order_pool, all_idx, min(cfg["batch_size"], len(all_idx))
            )
            step_kl = _heal_microbatch_backward(
                peft_model,
                backbone,
                head_weight,
                batch_indices,
                train_id_rows,
                ref_rows,
                state=mb_state,
            )
            if math.isfinite(step_kl):
                micro_kls.append(step_kl)
        if protected_params:
            _project_protected_grads(protected_params)
        torch.nn.utils.clip_grad_norm_(list(trainable), 1.0)
        optimizer.step()
        if protected_params:
            _restore_protected_weights(protected_params)
        optimizer.zero_grad(set_to_none=True)
        if micro_kls:
            kl_history.append(sum(micro_kls) / len(micro_kls))
    ref_rows.clear()
    return kl_history, bool(use_logitless)


def heal_surgery_adapter(
    model_id_or_path: str | Path,
    adapter_dir: str | Path,
    out_dir: str | Path,
    *,
    steps: int = 30,
    lr: float = 2e-4,
    harmless_prompts: Sequence[str] | None = None,
    target_directions: Mapping[int | str, Any] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Heal collateral harmless KL via direct chunked forward-KL distillation toward the base model."""
    opts = _validate_options("heal_surgery_adapter", options, _HEAL_DEFAULTS)
    kl_target = opts["kl_target"]
    kl_coef = opts["kl_coef"]
    batch_size = int(opts["batch_size"])
    grad_accum = int(opts["grad_accum"])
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
            (
                "Healing requires a PEFT LoRA adapter directory with adapter_config.json: "
                f"{src_adapter}."
            )
        )

    from peft import PeftModel

    from actuator.surgery.search import compute_harmless_kl, compute_reference_logprobs
    from actuator.surgery.targets import check_not_quantized, input_device, load_surgery_model

    prompts = list(harmless_prompts) if harmless_prompts else _default_harmless_prompts()
    if not prompts:
        raise ActuatorRefusal("harmless_prompts for healing cannot be empty.")
    train_prompts, eval_prompts = _split_train_eval_prompts(prompts)
    started = time.monotonic()

    owns_model = opts["loaded_model"] is None or opts["loaded_tokenizer"] is None
    base_model = tokenizer = peft_model = causal = ref_logprobs_eval = None
    protected_params: list[tuple[str, Any, Any, Any, int, Any, Any]] = []
    expanded_tmp_dir: Path | None = None
    orig_ranks: dict[str, int] = {}

    try:
        if not owns_model:
            check_not_quantized(opts["loaded_model"], model_id=str(model_id_or_path))
            base_model = opts["loaded_model"]
            tokenizer = opts["loaded_tokenizer"]
        else:
            base_model, tokenizer, _ = load_surgery_model(
                model_id_or_path,
                dtype=opts["dtype"],
                device=opts["device"],
                trust_remote_code=opts["trust_remote_code"],
            )
        load_path = src_adapter
        if target_directions and int(opts["heal_rank"]) > 0:
            load_path, orig_ranks, expanded_tmp_dir = _prepare_expanded_heal_adapter(
                src_adapter, heal_rank=int(opts["heal_rank"]), seed=opts["seed"]
            )
        peft_model = PeftModel.from_pretrained(base_model, str(load_path), is_trainable=True)
        dev = input_device(peft_model)

        with peft_model.disable_adapter():
            ref_logprobs_eval = compute_reference_logprobs(
                peft_model,
                tokenizer,
                eval_prompts,
                max_length=opts["max_length"],
                batch_size=max(1, batch_size),
            )
        pre_kl = compute_harmless_kl(
            peft_model,
            tokenizer,
            eval_prompts,
            ref_logprobs_eval,
            max_length=opts["max_length"],
            batch_size=max(1, batch_size),
        )
        effective_kl_target = (
            0.5 * pre_kl if kl_target is None else min(float(kl_target), 0.5 * pre_kl)
        )
        causal = (
            peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else peft_model
        )
        protected_params = _build_protected_subspaces(
            peft_model, causal, target_directions, orig_ranks=orig_ranks
        )
        trainable = [p for p in peft_model.parameters() if p.requires_grad]
        if not trainable:
            raise ActuatorRefusal(
                f"Loaded adapter at {src_adapter} has no trainable parameters for healing."
            )

        kl_history = []
        used_logitless = False
        if pre_kl > 1e-8 and math.isfinite(pre_kl):
            kl_history, used_logitless = _run_heal_steps(
                peft_model,
                causal,
                tokenizer,
                train_prompts,
                protected_params,
                trainable,
                cfg={
                    "steps": steps,
                    "lr": lr,
                    "kl_coef": kl_coef,
                    "batch_size": batch_size,
                    "grad_accum": grad_accum,
                    "max_length": opts["max_length"],
                    "seed": opts["seed"],
                    "dev": dev,
                },
            )

        peft_model.eval()
        post_kl = compute_harmless_kl(
            peft_model,
            tokenizer,
            eval_prompts,
            ref_logprobs_eval,
            max_length=opts["max_length"],
            batch_size=max(1, batch_size),
        )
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
        ref_logprobs_eval = causal = None
        if peft_model is not None and opts["unload_after"] and hasattr(peft_model, "unload"):
            peft_model.unload()
        peft_model = None
        if owns_model:
            _detach_model_hooks(base_model)
            base_model = tokenizer = None
        if expanded_tmp_dir is not None:
            shutil.rmtree(expanded_tmp_dir, ignore_errors=True)
        _release_gpu_memory()

    kl_red = (pre_kl - post_kl) / max(pre_kl, 1e-12) if pre_kl > 1e-12 else 0.0
    stats: dict[str, Any] = {
        "adapter_dir": str(out_path),
        "pre_kl": round(float(pre_kl), 6),
        "post_kl": round(float(post_kl), 6),
        "kl_reduction": round(float(kl_red), 6),
        "kl_reduction_pct": round(100.0 * float(kl_red), 3),
        "passed_50pct": bool(post_kl <= 0.5 * pre_kl) if pre_kl > 1e-12 else True,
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
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    (out_path / "healing.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats

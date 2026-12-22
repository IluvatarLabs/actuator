"""Shared zero-torch bundle, math, chat, and lazy-torch backbone/MLP helpers for specialists."""

from __future__ import annotations

import gc
import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.specialist.policy import (
    ContractMismatch,
    IntegrityError,
    sha256_json,
    verify_bundle_manifest,
)

log = logging.getLogger(__name__)

LAYER_NORM_EPS = 1e-5
DEFAULT_HIDDEN_DIM = 256
DEFAULT_DROPOUT = 0.15
DEFAULT_LRS: tuple[float, ...] = (3e-4, 1e-3)
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 1.0
EPOCHS_SMALL = 80
EPOCHS_LARGE = 50
SMALL_N = 200
PATIENCE = 12


# ---------------------------------------------------------------------------
# Pure-stdlib validation, formatting, JSON, and Ship-Gate helpers
# ---------------------------------------------------------------------------


def validate_positive_finite(
    value: Any,
    name: str,
    *,
    err_cls: type[Exception] = ValueError,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise err_cls(f"{name} must be a positive finite number, got {value!r}.")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise err_cls(f"{name} must be a positive finite number, got {value!r}.")
    return out


def validate_non_negative_finite(
    value: Any,
    name: str,
    *,
    err_cls: type[Exception] = ValueError,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise err_cls(f"{name} must be a non-negative finite number, got {value!r}.")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise err_cls(f"{name} must be a non-negative finite number, got {value!r}.")
    return out


def positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        return None
    ival = int(value)
    return ival if ival > 0 else None


def round_opt(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    fval = float(value)
    return None if not math.isfinite(fval) else round(fval, digits)


def normalize_role(raw_role: Any, *, default: str = "user") -> str:
    role = str(raw_role or default).strip().lower()
    if role == "developer":
        return "system"
    if role == "model":
        return "assistant"
    return role


def is_role_turn_list(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and bool(value)
        and all(isinstance(m, Mapping) and "role" in m for m in value)
    )


def flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        parts: list[str] = []
        for item in value:
            if isinstance(item, Mapping) and "role" in item:
                role = str(item.get("role") or "user").upper()
                parts.append(f"{role}: {flatten_text(item.get('content'))}")
            else:
                parts.append(flatten_text(item))
        return "\n".join(p for p in parts if p)
    if isinstance(value, Mapping):
        return json.dumps(dict(value), ensure_ascii=False, sort_keys=True, default=str)
    return str(value).strip()


def render_chat_prompt(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> str:
    kwargs: dict[str, Any] = {"add_generation_prompt": True, "enable_thinking": False}
    if chat_template_kwargs:
        kwargs.update(dict(chat_template_kwargs))
    if getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(tokenizer.apply_chat_template(list(messages), tokenize=False, **kwargs))
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return str(tokenizer.apply_chat_template(list(messages), tokenize=False, **kwargs))
    parts = [f"{str(m.get('role', 'user')).upper()}: {m.get('content', '')}" for m in messages]
    parts.append("ASSISTANT:")
    return "\n".join(parts)


def write_json_file(path: Path, doc: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_split_manifest(
    seed: int,
    split_idx: Mapping[str, Sequence[int]],
    *,
    extra: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    manifest: dict[str, Any] = {
        "seed": int(seed),
        "counts": {str(k): len(v) for k, v in split_idx.items()},
        "indices": {str(k): list(v) for k, v in split_idx.items()},
    }
    if extra:
        manifest.update(dict(extra))
    return manifest, sha256_json(manifest)


def gate_verdict(
    outcome: str,
    *,
    reason: str,
    strict_gate: bool = False,
    metrics: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a canonical specialist Ship-Gate verdict dictionary."""
    if outcome == "certified":
        status = "certified"
        verdict = "improved"
        certified = True
        blocks = False
    elif outcome == "regressed":
        status = "blocked" if strict_gate else "regressed"
        verdict = "regressed"
        certified = False
        blocks = bool(strict_gate)
    elif outcome == "not_applicable":
        status = "not_applicable"
        verdict = "not_evaluated"
        certified = False
        blocks = False
    else:
        status = "blocked" if strict_gate else "indeterminate"
        verdict = "inconclusive"
        certified = False
        blocks = bool(strict_gate)
    doc: dict[str, Any] = dict(metrics) if metrics else {}
    doc.update(
        {
            "status": status,
            "verdict": verdict,
            "certified": certified,
            "blocks_export": blocks,
            "reason": reason,
        }
    )
    if extra:
        doc.update(dict(extra))
    return doc


# ---------------------------------------------------------------------------
# Verified Bundle Loading & Pure-NumPy MLP Forward Pass (zero torch)
# ---------------------------------------------------------------------------


def load_safetensors_numpy(data: bytes, *, name: str) -> dict[str, Any]:
    """Load safetensors weights from verified bytes without importing PyTorch."""
    import safetensors.numpy as st_np

    try:
        return dict(st_np.load(data))
    except Exception as exc:
        raise IntegrityError(f"Failed to load safetensors weights from {name!r}: {exc}") from None


def load_verified_bundle_files(
    bundle_dir: str | Path,
    *,
    expected_kind: str,
    config_filename: str,
    weights_filename: str,
    verify: bool = True,
) -> tuple[dict[str, Any], bytes, str, dict[str, Any] | None]:
    """Verify (TOCTOU-free) and read a specialist bundle's JSON config and weights bytes."""
    root = Path(bundle_dir)
    if verify:
        manifest = verify_bundle_manifest(root, expected_kind=expected_kind, include_bytes=True)
        verified_files: dict[str, bytes] = manifest.pop("verified_files")
        cfg_name = str(manifest["config_file"])
        head_name = str(manifest["head_file"])
        config_bytes = verified_files[cfg_name]
        weights_bytes = verified_files[head_name]
        manifest_sha = str(manifest["manifest_sha256"])
    else:
        cfg_path = root / config_filename
        wt_path = root / weights_filename
        if not cfg_path.is_file() or not wt_path.is_file():
            raise IntegrityError(
                f"Specialist {expected_kind} bundle at {root} is missing config or weights."
            )
        cfg_name = config_filename
        head_name = weights_filename
        config_bytes = cfg_path.read_bytes()
        weights_bytes = wt_path.read_bytes()
        manifest_sha = ""
        manifest = None

    try:
        config = json.loads(config_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise IntegrityError(f"Failed to parse {cfg_name!r} in {root}: {exc}") from None
    if not isinstance(config, dict):
        raise IntegrityError(f"{cfg_name!r} in {root} must be a JSON object.")
    if verify and config.get("head_file") is not None and str(config.get("head_file")) != head_name:
        raise IntegrityError(
            (
                f"{expected_kind} config head_file {config.get('head_file')!r} disagrees with "
                f"manifest {head_name!r}."
            )
        )
    return config, weights_bytes, manifest_sha, manifest


def gelu_erf(x: Any) -> Any:
    import numpy as np

    vec_erf = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * x * (1.0 + vec_erf(x / math.sqrt(2.0)))


def validate_mlp_tensors(
    tensors: Mapping[str, Any],
    *,
    expected_out: int,
    expected_hidden: int | None = None,
    prefix: str = "",
    has_alpha: bool = False,
    label: str = "head",
    mismatch_out_as_contract: bool = False,
) -> None:
    """Validate presence and shapes of LayerNorm + 2-layer MLP (plus optional ``alpha``) tensors."""
    keys = ["norm.weight", "norm.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]
    if has_alpha:
        keys.insert(0, "alpha")
    missing = [k for k in keys if f"{prefix}{k}" not in tensors]
    if missing:
        raise IntegrityError(f"{label} weights are missing tensor(s): {missing}.")
    norm_w = tensors[f"{prefix}norm.weight"]
    norm_b = tensors[f"{prefix}norm.bias"]
    fc1_w = tensors[f"{prefix}fc1.weight"]
    fc1_b = tensors[f"{prefix}fc1.bias"]
    fc2_w = tensors[f"{prefix}fc2.weight"]
    fc2_b = tensors[f"{prefix}fc2.bias"]
    alpha_bad = has_alpha and tensors[f"{prefix}alpha"].size != 1
    if (
        alpha_bad
        or norm_w.ndim != 1
        or norm_b.shape != norm_w.shape
        or fc1_w.ndim != 2
        or fc1_w.shape[1] != norm_w.shape[0]
        or fc1_b.shape != (fc1_w.shape[0],)
        or fc2_w.ndim != 2
        or fc2_w.shape[1] != fc1_w.shape[0]
        or fc2_b.ndim != 1
        or (expected_hidden is not None and norm_w.shape[0] != expected_hidden)
    ):
        raise IntegrityError(
            f"{label} tensor shape mismatch (expected hidden {expected_hidden or norm_w.shape[0]})."
        )
    if fc2_w.shape[0] != expected_out or fc2_b.shape[0] != expected_out:
        if mismatch_out_as_contract:
            raise ContractMismatch(
                f"{label} fc2 output dimension ({fc2_w.shape[0]}/{fc2_b.shape[0]}) does not match "
                f"expected count ({expected_out}).",
                errors=(f"fc2 output dimension {fc2_w.shape[0]} != {expected_out}",),
            )
        raise IntegrityError(
            f"{label} tensor output shape mismatch (expected output dim {expected_out}, "
            f"got {fc2_w.shape[0]}/{fc2_b.shape[0]})."
        )


def forward_mlp_numpy(
    tensors: Mapping[str, Any],
    h: Any,
    *,
    layer_norm_eps: float,
    prefix: str = "",
    base: Any = None,
    label: str = "head",
) -> Any:
    """Exact float64 ``LayerNorm -> fc1 -> gelu_erf -> fc2`` (+ optional ``alpha * base``)."""
    import numpy as np

    keys = ("norm.weight", "norm.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")
    req = ("alpha", *keys) if base is not None else keys
    missing = [k for k in req if f"{prefix}{k}" not in tensors]
    if missing:
        raise IntegrityError(f"{label} weights are missing tensor(s): {missing}.")
    t = {k: np.asarray(tensors[f"{prefix}{k}"], dtype=np.float64) for k in req}
    h_arr = np.asarray(h, dtype=np.float64).reshape(-1)
    expected_h = int(t["norm.weight"].shape[0])
    if h_arr.shape[0] != expected_h:
        raise ContractMismatch(
            (
                f"{label} hidden state dimension mismatch: expected {expected_h}, got "
                f"{h_arr.shape[0]}."
            ),
            errors=(f"hidden_size mismatch: expected {expected_h}, got {h_arr.shape[0]}",),
        )
    mean = float(h_arr.mean())
    var = float(((h_arr - mean) ** 2).mean())
    x = (h_arr - mean) / math.sqrt(var + float(layer_norm_eps))
    x = x * t["norm.weight"] + t["norm.bias"]
    x = gelu_erf(t["fc1.weight"] @ x + t["fc1.bias"])
    out = t["fc2.weight"] @ x + t["fc2.bias"]
    if base is not None:
        return float(t["alpha"].reshape(-1)[0]) * base + out
    return out


# ---------------------------------------------------------------------------
# Lazy-torch backbone, device, and MLP head training helpers
# ---------------------------------------------------------------------------


def resolve_torch_device(device: str = "auto") -> Any:
    import torch

    dev = str(device or "auto").strip().lower()
    if dev == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(dev)


def resolve_torch_dtype(device: Any) -> Any:
    import torch

    if getattr(device, "type", str(device)) == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def release_torch_model(model: Any) -> None:
    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def extract_base_decoder(model: Any) -> Any | None:
    """Return the underlying causal decoder module (before ``lm_head``) when exposed."""
    if hasattr(model, "get_decoder"):
        try:
            base = model.get_decoder()
            if base is not None and base is not model:
                return base
        except (AttributeError, NotImplementedError, TypeError, ValueError) as exc:
            log.debug("get_decoder() unavailable on %s: %s", type(model).__name__, exc)
    prefix = getattr(model, "base_model_prefix", "model")
    cand = getattr(model, prefix, None) if prefix else None
    if cand is not None and cand is not model:
        return cand
    return None


def tokenizer_basic_fingerprint(
    tokenizer: Any,
    *,
    include_class: bool = True,
    include_chat_template: bool = False,
) -> str:
    payload: dict[str, Any] = {
        "vocab_size": int(getattr(tokenizer, "vocab_size", 0) or 0),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
    }
    if include_class:
        payload["class"] = type(tokenizer).__name__
    if include_chat_template:
        payload["chat_template"] = getattr(tokenizer, "chat_template", None)
    return sha256_json(payload)


def load_frozen_causal_backbone(
    model_id: str,
    *,
    device: str = "auto",
    expected_hidden_size: int | None = None,
    tokenizer_validator: Callable[[Any], None] | None = None,
    ensure_pad_token: bool = False,
    freeze: bool = True,
) -> tuple[Any, Any, Any]:
    """Load a frozen HF ``AutoModelForCausalLM`` + ``AutoTokenizer`` and verify contract."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dev = resolve_torch_device(device)
    dtype = resolve_torch_dtype(torch_dev)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if ensure_pad_token and tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer_validator is not None:
        tokenizer_validator(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    if expected_hidden_size is not None and int(expected_hidden_size) > 0:
        actual_hidden = getattr(getattr(model, "config", None), "hidden_size", None)
        if (
            isinstance(actual_hidden, int)
            and actual_hidden > 0
            and actual_hidden != int(expected_hidden_size)
        ):
            raise ContractMismatch(
                (
                    f"Backbone hidden_size drift for {model_id!r}: expected "
                    f"{expected_hidden_size}, got {actual_hidden}."
                ),
                errors=(f"expected hidden_size {expected_hidden_size}, got {actual_hidden}",),
            )
    if freeze:
        model.to(torch_dev)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model, tokenizer, torch_dev


def run_mlp_head_sweep(
    *,
    configs: Sequence[dict[str, Any]],
    build_head: Callable[[dict[str, Any]], Any],
    batch_loss_fn: Callable[[Any, Any], Any],
    eval_train_fn: Callable[[Any], float],
    eval_select_fn: Callable[[Any], float] | None,
    n_train: int,
    batch_size: int,
    seed: int,
    device: Any,
) -> dict[str, Any]:
    """Shared AdamW + cosine + early-stopping head sweep used by decision and router specialists."""
    import torch

    bs = max(1, min(int(batch_size), n_train))
    epochs = EPOCHS_SMALL if n_train <= SMALL_N else EPOCHS_LARGE
    has_sel = eval_select_fn is not None

    def _cpu_state(head: Any) -> dict[str, Any]:
        return {k: v.detach().to("cpu", copy=True) for k, v in head.state_dict().items()}

    best_sel = math.inf
    best_state: dict[str, Any] | None = None
    best_cfg: dict[str, Any] | None = None
    best_epoch = 0
    best_train_loss: float | None = None
    total_steps = 0
    sweep_summary: list[dict[str, Any]] = []

    use_configs = list(configs) if has_sel else list(configs)[:1]
    for cfg in use_configs:
        lr = float(cfg["lr"])
        torch.manual_seed(seed)
        head = build_head(cfg).to(device)
        params = [p for p in head.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        gen = torch.Generator(device="cpu").manual_seed(seed)

        local_best = math.inf
        stale = 0
        epochs_done = 0

        head.eval()
        tr0 = eval_train_fn(head)
        if eval_select_fn is not None:
            local_best = eval_select_fn(head)
            if best_state is None or local_best < best_sel:
                best_sel = local_best
                best_state = _cpu_state(head)
                best_cfg = dict(cfg)
                best_epoch = 0
                best_train_loss = tr0

        for ep in range(1, epochs + 1):
            head.train()
            order = torch.randperm(n_train, generator=gen).to(device)
            for start in range(0, n_train, bs):
                idx = order[start : start + bs]
                opt.zero_grad(set_to_none=True)
                loss = batch_loss_fn(head, idx)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
                opt.step()
                total_steps += 1
            sched.step()
            epochs_done = ep
            head.eval()
            tr_val = eval_train_fn(head)
            if eval_select_fn is None:
                best_train_loss = tr_val
                continue
            sel_val = eval_select_fn(head)
            if sel_val < best_sel:
                best_sel = sel_val
                best_state = _cpu_state(head)
                best_cfg = dict(cfg)
                best_epoch = ep
                best_train_loss = tr_val
            if sel_val < local_best - 1e-5:
                local_best = sel_val
                stale = 0
            else:
                stale += 1
                if stale >= PATIENCE:
                    break

        if eval_select_fn is None:
            best_sel = math.nan
            best_state = _cpu_state(head)
            best_cfg = dict(cfg)
            best_epoch = epochs_done

        sweep_summary.append(
            {
                **cfg,
                "epochs_run": epochs_done,
                "best_select_loss": None if not has_sel else round(local_best, 6),
            }
        )

    assert best_state is not None and best_cfg is not None
    final_head = build_head(best_cfg)
    final_head.load_state_dict(best_state)
    final_head.eval()
    return {
        "head": final_head,
        "best_cfg": best_cfg,
        "best_epoch": best_epoch,
        "select_loss": None if math.isnan(best_sel) else best_sel,
        "train_loss": best_train_loss,
        "steps_completed": total_steps,
        "sweep": sweep_summary,
    }

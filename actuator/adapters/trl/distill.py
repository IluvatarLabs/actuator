"""Knowledge distillation, on-policy multi-teacher distillation, SDPO, and MOPD trainers.

Off-policy distillation (:class:`ActuatorDistillTrainer`) keeps TRL's supervised
SFT loss while a frozen teacher supplies forward ``KL(teacher || student)`` over
labelled tokens.

On-policy builders expose TRL ``>=1.19`` distillation trainers:
- :func:`build_on_policy_distill_trainer` — single or multi-teacher
  ``trl.DistillationTrainer`` with matched dtype/load options, optional
  ``Uni-MOPD`` task-vector LoRA warm-start, and optional clean-room ``TRSD``.
- :func:`build_sdpo_trainer` — ``trl.experimental.sdpo.SDPOTrainer`` wired to
  Actuator's reward/environment verifiers, student-only EMA adapter isolation
  (:func:`actuator.adapters.trl.self_distill._keep_teacher_apart`), optional
  ``SKALD`` abstract skill cards, and optional ``TRSD``.
- :func:`build_mopd_trainer` — ``trl.experimental.async_distillation.AsyncDistillationTrainer``
  with conversational prompt normalization, CUDA ``bfloat16`` default, optional
  ``Uni-MOPD`` merge initialization, and optional packed-segment ``TRSD``.

Imports stay lightweight at module load time so validation and metadata helpers
run without importing ``torch`` or ``trl``.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    ActuatorDistillTrainer: type

__all__ = [
    "ActuatorDistillTrainer",
    "DistillationTier",
    "build_mopd_trainer",
    "build_on_policy_distill_trainer",
    "build_sdpo_trainer",
    "load_uni_mopd_student_model",
    "masked_kl",
    "normalize_mopd_dataset",
    "normalize_mopd_rows",
    "prepare_uni_mopd_init_adapter",
    "resolve_teacher_source",
    "validate_uni_mopd_adapters",
]

_ACTUATOR_DISTILL_TRAINER_CLS: type | None = None


def resolve_teacher_source(teacher_source: str, model_source: str) -> str:
    """Resolve ``teacher_source``, mapping ``"self"`` to ``model_source``."""
    text = str(teacher_source).strip()
    if text.lower() == "self":
        return str(model_source)
    return str(teacher_source)


def masked_kl(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    labels: torch.Tensor,
    temperature: float = 1.0,
    t_squared: bool = True,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Mean forward KL(teacher || student) over labelled next-token positions.

    Computes log-probabilities in float32 for numerical stability across bf16/fp16
    student/teacher models. Returns a zero tensor attached to ``student_logits``
    if no active tokens exist in ``labels``.
    """
    import torch.nn.functional as F

    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and positive, got {temperature!r}")
    mask = labels != ignore_index
    active = mask.sum()
    if int(active.item()) == 0:
        return student_logits.sum() * 0.0
    t_flat = teacher_logits[mask].float() / temperature
    s_flat = student_logits[mask].float() / temperature
    t_log_probs = F.log_softmax(t_flat, dim=-1)
    s_log_probs = F.log_softmax(s_flat, dim=-1)
    kl_per_token = F.kl_div(s_log_probs, t_log_probs, log_target=True, reduction="none").sum(dim=-1)
    mean_kl = kl_per_token.mean().to(dtype=student_logits.dtype)
    if t_squared:
        mean_kl = mean_kl * (temperature * temperature)
    return mean_kl


@dataclass
class DistillationTier:
    """Live distillation loss state and telemetry."""

    weight: float
    start_weight: float
    teacher_source: str
    temperature: float
    t_squared: bool = True
    self_distill: bool = False
    weight_in_force: float = 0.0
    last_supervised_loss: float = float("nan")
    last_train_kl: float = float("nan")
    last_contribution: float = float("nan")
    last_total_loss: float = float("nan")
    last_step: int = -1
    teacher_forwards: int = 0
    non_finite: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "weight": self.weight,
            "weight_in_force": self.weight_in_force,
            "teacher_source": self.teacher_source,
            "self_distill": self.self_distill,
            "temperature": self.temperature,
            "t_squared": self.t_squared,
            "last_supervised_loss": self.last_supervised_loss,
            "last_train_kl": self.last_train_kl,
            "last_contribution": self.last_contribution,
            "last_total_loss": self.last_total_loss,
            "last_step": self.last_step,
            "teacher_forwards": self.teacher_forwards,
            "non_finite": self.non_finite,
            "teacher_frozen": True,
        }


def _build_actuator_distill_trainer_cls() -> type:
    """Lazily construct :class:`ActuatorDistillTrainer` once TRL and PyTorch are needed."""
    global _ACTUATOR_DISTILL_TRAINER_CLS
    if _ACTUATOR_DISTILL_TRAINER_CLS is not None:
        return _ACTUATOR_DISTILL_TRAINER_CLS

    import torch
    from trl import SFTTrainer

    class ActuatorDistillTrainer(SFTTrainer):
        """TRL ``SFTTrainer`` plus a frozen-teacher masked-KL distillation term."""

        _actuator_handles_shared_vllm_checkpoints = True

        def __init__(
            self,
            *args: Any,
            teacher_model: Any,
            teacher_source: str,
            distill_weight: float,
            distill_temperature: float,
            self_distill: bool = False,
            **kwargs: Any,
        ) -> None:
            weight = float(distill_weight)
            temperature = float(distill_temperature)
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(
                    f"distill_weight must be a finite nonnegative value, got {weight!r}"
                )
            if not math.isfinite(temperature) or temperature <= 0.0:
                raise ValueError(
                    f"distill_temperature must be a positive finite value, got {temperature!r}"
                )
            if not str(teacher_source):
                raise ValueError("teacher_source must identify the frozen teacher")
            trainer_args = kwargs.get("args")
            if trainer_args is not None and getattr(trainer_args, "loss_type", None) != "nll":
                raise ValueError(
                    "ActuatorDistillTrainer requires SFTConfig(loss_type='nll') so the "
                    "single student forward returns logits for masked KL."
                )

            super().__init__(*args, **kwargs)

            teacher_model.requires_grad_(False)
            teacher_model.eval()
            if self.is_deepspeed_enabled:
                from trl.models import prepare_deepspeed

                self.teacher_model = prepare_deepspeed(teacher_model, self.accelerator)
            else:
                self.teacher_model = self.accelerator.prepare_model(
                    teacher_model, evaluation_mode=True
                )
            self.teacher_model.requires_grad_(False)
            self.teacher_model.eval()

            self.actuator_distill = DistillationTier(
                weight=weight,
                start_weight=weight,
                teacher_source=str(teacher_source),
                temperature=temperature,
                self_distill=bool(self_distill),
            )

        def compute_loss(  # type: ignore[override]
            self,
            model: Any,
            inputs: Mapping[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            """Return supervised SFT loss plus weighted teacher KL in a single backward graph."""
            labels = inputs.get("labels")
            attention_mask = inputs.get("attention_mask")
            input_ids = inputs.get("input_ids")
            if labels is None or attention_mask is None or input_ids is None:
                missing = [
                    name
                    for name, value in (
                        ("input_ids", input_ids),
                        ("attention_mask", attention_mask),
                        ("labels", labels),
                    )
                    if value is None
                ]
                raise ValueError(
                    f"distillation requires tokenized SFT inputs with {missing}; the "
                    "labels mask defines which next-token positions enter KL."
                )

            if not model.training and not return_outputs:
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=False,
                    num_items_in_batch=num_items_in_batch,
                )

            # Call base HF Trainer.compute_loss directly so the model runs a single
            # differentiable forward pass (fused_lm_head=False) producing both the
            # supervised NLL loss and full student logits. TRL 1.19's SFTTrainer.compute_loss
            # recomputes logits inside torch.no_grad() when return_outputs=True, which would
            # detach student logits and zero out distillation gradients.
            fwd_inputs = dict(inputs)
            fwd_inputs["use_cache"] = False
            if getattr(self, "aux_loss_enabled", False):
                fwd_inputs["output_router_logits"] = True
            supervised, outputs = super(SFTTrainer, self).compute_loss(
                model,
                fwd_inputs,
                return_outputs=True,
                num_items_in_batch=num_items_in_batch,
            )
            mode = "train" if model.training else "eval"
            metrics_by_mode = getattr(self, "_metrics", None)
            if isinstance(metrics_by_mode, Mapping) and mode in metrics_by_mode:
                if mode == "train" and "attention_mask" in inputs:
                    num_tokens_in_batch = (
                        self.accelerator.gather_for_metrics(inputs["attention_mask"].sum())
                        .sum()
                        .item()
                    )
                    self._total_train_tokens = getattr(self, "_total_train_tokens", 0) + (
                        num_tokens_in_batch // getattr(self, "_tp_size", 1)
                    )
                metrics_by_mode[mode]["num_tokens"] = [getattr(self, "_total_train_tokens", 0)]
            if not model.training:
                return (supervised, outputs) if return_outputs else supervised

            student_logits = getattr(outputs, "logits", None)
            if outputs is None or student_logits is None:
                raise RuntimeError(
                    "ActuatorDistillTrainer requires full student logits from forward(), "
                    f"got {type(outputs).__name__} without logits."
                )
            if torch.is_grad_enabled() and not student_logits.requires_grad:
                raise RuntimeError(
                    "ActuatorDistillTrainer received detached student logits "
                    "(requires_grad=False); gradients would not flow through distillation KL."
                )

            state = self.actuator_distill
            state.last_step = int(self.state.global_step)
            state.weight_in_force = float(state.weight)
            state.last_supervised_loss = float(supervised.detach())

            contribution: torch.Tensor | None = None
            if state.weight_in_force != 0.0:
                self.teacher_model.eval()
                with torch.no_grad():
                    teacher_outputs = self.teacher_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
                train_kl = masked_kl(
                    teacher_outputs.logits[..., :-1, :],
                    student_logits[..., :-1, :],
                    labels=labels[..., 1:],
                    temperature=state.temperature,
                    t_squared=True,
                )
                if num_items_in_batch is not None:
                    local_items = (labels[..., 1:] != -100).sum().to(train_kl.device)
                    denominator = torch.as_tensor(
                        num_items_in_batch,
                        device=train_kl.device,
                        dtype=train_kl.dtype,
                    ).clamp_min(1)
                    train_kl = train_kl * local_items.to(train_kl.dtype) / denominator
                    train_kl = train_kl * self._token_average_scale()
                contribution = train_kl * state.weight_in_force
                state.last_train_kl = float(train_kl.detach())
                state.last_contribution = float(contribution.detach())
                state.teacher_forwards += 1
            else:
                state.last_train_kl = float("nan")
                state.last_contribution = 0.0

            loss = supervised if contribution is None else supervised + contribution
            state.last_total_loss = float(loss.detach())
            state.non_finite = not all(
                math.isfinite(value)
                for value in (state.last_supervised_loss, state.last_total_loss)
            ) or (
                state.weight_in_force != 0.0 and not math.isfinite(state.last_train_kl)
            )
            return (loss, outputs) if return_outputs else loss

        def _token_average_scale(self) -> int:
            if not self.args.average_tokens_across_devices:
                return 1
            scale = self.accelerator.num_processes
            parallelism = getattr(self.accelerator, "parallelism_config", None)
            if parallelism is not None:
                scale //= parallelism.tp_size
            return scale

        def _save(self, output_dir: str | None = None, state_dict: Any = None) -> None:
            from actuator.adapters.trl.vllm_shared import (
                get_shared_vllm_handle,
                save_shared_checkpoint_model,
            )

            if get_shared_vllm_handle(self.model) is not None:
                save_shared_checkpoint_model(self, output_dir=output_dir, state_dict=state_dict)
                return
            super()._save(output_dir=output_dir, state_dict=state_dict)

        def _load_from_checkpoint(self, resume_from_checkpoint: str, model: Any = None) -> None:
            from actuator.adapters.trl.vllm_shared import (
                get_shared_vllm_handle,
                load_shared_weights_inplace,
            )

            target = self.model if model is None else model
            if get_shared_vllm_handle(target) is not None:
                load_shared_weights_inplace(target, resume_from_checkpoint)
                return
            super()._load_from_checkpoint(resume_from_checkpoint, model=model)

        def _load_best_model(self) -> None:
            from actuator.adapters.trl.vllm_shared import (
                get_shared_vllm_handle,
                load_shared_weights_inplace,
            )

            best_ckpt = getattr(self.state, "best_model_checkpoint", None)
            if get_shared_vllm_handle(self.model) is not None and best_ckpt:
                load_shared_weights_inplace(self.model, best_ckpt)
                return
            super()._load_best_model()

    ActuatorDistillTrainer.__module__ = __name__
    ActuatorDistillTrainer.__qualname__ = "ActuatorDistillTrainer"
    _ACTUATOR_DISTILL_TRAINER_CLS = ActuatorDistillTrainer
    globals()["ActuatorDistillTrainer"] = ActuatorDistillTrainer
    return ActuatorDistillTrainer


def __getattr__(name: str) -> Any:
    if name == "ActuatorDistillTrainer":
        return _build_actuator_distill_trainer_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Runtime TRL 1.19 capability guards
# ---------------------------------------------------------------------------


def _installed_trl_version() -> str:
    try:
        return importlib.metadata.version("trl")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _require_trl_119_feature(
    feature_name: str,
    check: Callable[[], bool] | bool,
    *,
    detail: str = "",
) -> None:
    """Refuse pre-spend with a clear upgrade hint if installed TRL lacks a ``trl>=1.19`` API."""
    from actuator.errors import install_command
    from actuator.recipes.pipeline import FlowError

    try:
        ok = bool(check()) if callable(check) else bool(check)
    except Exception:  # noqa: BLE001
        ok = False
    if ok:
        return
    installed = _installed_trl_version()
    suffix = f" ({detail})" if detail else ""
    raise FlowError(
        f"{feature_name} requires TRL >= 1.19 (trl>=1.19,<1.20), but this environment has "
        f"trl=={installed}{suffix}. Upgrade with `{install_command('trl')}` (or "
        "`uv pip install 'trl>=1.19,<1.20'`). Nothing was run.",
        code="trl_version_unsupported",
        facts={"feature": feature_name, "installed_trl": installed, "required": "trl>=1.19,<1.20"},
    )


def _trl_supports_multi_teacher_distill() -> bool:
    try:
        from trl import DistillationTrainer
    except ImportError:
        return False
    try:
        sig = inspect.signature(DistillationTrainer.__init__)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get("teacher_model")
    if param is None:
        return False
    ann = str(param.annotation)
    if "dict" in ann.lower():
        return True
    try:
        src = inspect.getsource(DistillationTrainer.__init__)
    except (OSError, TypeError):
        return False
    return "_multi_teacher" in src or "isinstance(teacher_model, dict)" in src


def _trl_supports_sdpo() -> bool:
    try:
        from trl.experimental.sdpo import SDPOConfig, SDPOTrainer  # noqa: F401
    except ImportError:
        return False
    return True


def _trl_supports_async_distill_lora_sync() -> bool:
    try:
        from trl.experimental.async_distillation import (  # noqa: F401
            AsyncDistillationConfig,
            AsyncDistillationTrainer,
        )
        from trl.experimental.async_distillation.async_distillation_trainer import (
            select_adapter_sync,
        )
    except ImportError:
        return False
    return callable(select_adapter_sync)


# ---------------------------------------------------------------------------
# Uni-MOPD uniform task-vector LoRA initialization
# ---------------------------------------------------------------------------


def _normalize_model_ref(value: str) -> str:
    text = str(value).strip()
    if not text:
        return ""
    candidate = Path(text).expanduser()
    if candidate.exists():
        return str(candidate.resolve())
    return text


def _read_adapter_receipt(adapter_dir: Path) -> dict[str, Any] | None:
    for candidate in (adapter_dir / "receipt.json", adapter_dir.parent / "receipt.json"):
        if not candidate.is_file():
            continue
        try:
            loaded = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(loaded, dict):
            return loaded
    return None


def _extract_receipt_model_revision(receipt: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """Return ``(model_source, pinned_revision)`` recorded in an adapter's receipt if present."""
    from actuator.recipes.schema import hub_source

    model_str: str | None = None
    rev_str: str | None = None
    for section_key in ("recipe", "run"):
        section = receipt.get(section_key)
        if not isinstance(section, Mapping):
            continue
        raw_model = section.get("model")
        if isinstance(raw_model, str) and raw_model.strip() and model_str is None:
            model_str = raw_model.strip()
        for rev_key in ("model_revision", "base_model_revision", "revision", "model_sha"):
            raw_rev = section.get(rev_key)
            if isinstance(raw_rev, str) and raw_rev.strip() and rev_str is None:
                rev_str = raw_rev.strip()
    for rev_key in ("model_revision", "base_model_revision", "model_sha"):
        raw_rev = receipt.get(rev_key)
        if isinstance(raw_rev, str) and raw_rev.strip() and rev_str is None:
            rev_str = raw_rev.strip()
    if model_str is not None:
        src, parsed_rev = hub_source(model_str)
        return src, (rev_str or parsed_rev)
    return None, rev_str


def validate_uni_mopd_adapters(
    adapter_paths: Sequence[Path | str],
    *,
    expected_base_model: str,
    target_acl_scope: str | None = None,
    method: str = "svd",
    svd_rank: int | None = None,
    max_lora_rank: int | None = None,
) -> tuple[list[Any], list[str]]:
    """Validate ``Uni-MOPD`` specialist LoRA adapters purely from JSON metadata (zero torch).

    Checks:
    1. ``>= 2`` adapters and full compatibility via
       :func:`actuator.doors.adapters.validate_adapter_compatibility`.
    2. Every adapter's ``base_model`` matches ``expected_base_model`` (and pinned
       revision/SHA when present in the adapter's ``receipt.json``).
    3. Every adapter's ``acl_scope`` is permitted into ``target_acl_scope``
       without widening.
    """
    from actuator.doors.adapters import (
        AdapterCompositionError,
        inspect_adapter,
        validate_adapter_compatibility,
    )
    from actuator.recipes.pipeline import FlowError
    from actuator.recipes.schema import hub_source
    from actuator.recipes.stages import acl_allows_target, validate_acl_scope

    paths = [Path(p).expanduser() for p in adapter_paths]
    if len(paths) < 2:
        raise FlowError(
            f"transform.uni_mopd_init_adapters requires at least 2 compatible LoRA adapters, "
            f"got {len(paths)}. Nothing was trained."
        )
    try:
        metas = [inspect_adapter(p) for p in paths]
    except AdapterCompositionError as exc:
        raise FlowError(f"Uni-MOPD adapter inspection failed: {exc} Nothing was trained.") from exc

    errors, warnings = validate_adapter_compatibility(
        metas,
        mode="lora_soup",
        target_acl_scope=target_acl_scope,
        max_lora_rank=max_lora_rank,
        method=method,  # type: ignore[arg-type]
        svd_rank=svd_rank,
    )

    expected_src, expected_rev = hub_source(str(expected_base_model))
    norm_expected_full = _normalize_model_ref(str(expected_base_model))
    norm_expected_src = _normalize_model_ref(expected_src)

    for meta in metas:
        adapter_src, adapter_rev = hub_source(meta.base_model) if meta.base_model else ("", None)
        norm_adapter_full = _normalize_model_ref(meta.base_model)
        norm_adapter_src = _normalize_model_ref(adapter_src)
        if norm_adapter_src not in (norm_expected_src, norm_expected_full) and norm_adapter_full not in (
            norm_expected_src,
            norm_expected_full,
        ):
            errors.append(
                f"Adapter {meta.path} was trained on base_model {meta.base_model!r}, which does "
                f"not match student recipe.model {expected_base_model!r}."
            )
        receipt = _read_adapter_receipt(meta.path)
        receipt_rev = adapter_rev
        if receipt is not None:
            rec_model, rec_rev = _extract_receipt_model_revision(receipt)
            if rec_model is not None:
                norm_rec = _normalize_model_ref(rec_model)
                if norm_rec not in (norm_expected_src, norm_expected_full):
                    errors.append(
                        f"Adapter {meta.path} receipt records base model {rec_model!r}, which "
                        f"does not match student recipe.model {expected_base_model!r}."
                    )
            if rec_rev is not None:
                receipt_rev = rec_rev
        if expected_rev is not None and receipt_rev is not None and receipt_rev != expected_rev:
            errors.append(
                f"Adapter {meta.path} base model revision {receipt_rev!r} does not match pinned "
                f"student revision {expected_rev!r} ({expected_base_model!r})."
            )

    if target_acl_scope is not None:
        try:
            clean_target = validate_acl_scope(target_acl_scope)
        except ValueError as exc:
            errors.append(f"Invalid target_acl_scope {target_acl_scope!r}: {exc}")
        else:
            for meta in metas:
                if not acl_allows_target(meta.acl_scope, clean_target):
                    errors.append(
                        f"Adapter {meta.path} acl_scope {meta.acl_scope!r} cannot enter target "
                        f"acl_scope {clean_target!r} (refusing cross-scope widening)."
                    )

    if errors:
        raise FlowError(
            "Uni-MOPD adapter initialization refused:\n- "
            + "\n- ".join(errors)
            + "\nNothing was trained."
        )
    return metas, warnings


def prepare_uni_mopd_init_adapter(
    recipe: Any,
    output_dir: str | Path,
) -> tuple[Path, dict[str, Any]]:
    """Build a uniform CPU task-vector merged LoRA warm-start adapter for ``Uni-MOPD``."""
    from actuator.doors.adapters import AdapterCompositionError, compose_lora_soup
    from actuator.recipes.pipeline import FlowError

    transform = recipe.transform
    raw_adapters = getattr(transform, "uni_mopd_init_adapters", ()) or ()
    adapter_paths = [Path(str(p)).expanduser() for p in raw_adapters]
    method = str(getattr(transform, "uni_mopd_merge_method", "svd") or "svd").strip().lower()
    target_rank = getattr(transform, "uni_mopd_target_rank", None)
    if target_rank is None and getattr(recipe, "lora", None) is not None:
        target_rank = int(recipe.lora.r)
    target_acl_scope = getattr(transform, "acl_scope", None)

    validate_uni_mopd_adapters(
        adapter_paths,
        expected_base_model=str(recipe.model),
        target_acl_scope=target_acl_scope,
        method=method,
        svd_rank=target_rank if method == "svd" else None,
    )

    weights = [1.0 / float(len(adapter_paths))] * len(adapter_paths)
    init_dir = Path(output_dir) / ".uni_mopd_init_adapter"
    try:
        manifest = compose_lora_soup(
            adapter_paths,
            weights=weights,
            out_dir=init_dir,
            method=method,  # type: ignore[arg-type]
            svd_rank=int(target_rank) if (method == "svd" and target_rank is not None) else None,
            target_acl_scope=target_acl_scope,
        )
    except AdapterCompositionError as exc:
        raise FlowError(f"Uni-MOPD composition failed: {exc} Nothing was trained.") from exc

    metadata: dict[str, Any] = {
        "adapters": [str(p) for p in adapter_paths],
        "method": method,
        "weights": weights,
        "effective_rank": manifest.get("effective_rank"),
        "pairwise_cosine": manifest.get("pairwise_cosine", {}),
        "max_abs_cosine": manifest.get("max_abs_cosine", 0.0),
        "init_dir": str(init_dir),
        "warnings": list(manifest.get("warnings", ())),
    }
    return init_dir, metadata


def load_uni_mopd_student_model(model: Any, init_dir: Path | str) -> Any:
    """Wrap student ``model`` with the composed ``Uni-MOPD`` LoRA warm-start adapter."""
    from peft import PeftModel

    return PeftModel.from_pretrained(model, str(Path(init_dir)), is_trainable=True)


# ---------------------------------------------------------------------------
# MOPD conversational dataset normalization (pure Python)
# ---------------------------------------------------------------------------


def _is_turn_list(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and bool(value)
        and all(isinstance(item, Mapping) and "role" in item for item in value)
    )


def normalize_mopd_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    teacher_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Normalize prompt rows into TRL ``AsyncDistillationTrainer`` conversational format.

    TRL's ``AsyncRolloutWorker`` calls ``tokenizer.apply_chat_template(row["prompt"], ...)``
    directly and crashes on plain-string prompts. Every row's ``prompt`` becomes a
    non-empty ``[{"role": ..., "content": ...}]`` list ending at the last user turn,
    while preserving ``teacher_id`` (and validating membership when multiple teachers
    are configured) plus auxiliary metadata columns.
    """
    from actuator.recipes.pipeline import FlowError

    expected_teachers = tuple(str(t) for t in teacher_ids) if teacher_ids else ()
    multi_teacher = len(expected_teachers) > 1
    out: list[dict[str, Any]] = []

    for idx, raw in enumerate(rows):
        if not isinstance(raw, Mapping):
            raise FlowError(
                f"MOPD row {idx} must be a mapping, got {type(raw).__name__}. Nothing was trained."
            )
        prompt = raw.get("prompt")
        if _is_turn_list(prompt):
            user_idxs = [i for i, turn in enumerate(prompt) if turn.get("role") == "user"]
            if not user_idxs:
                raise FlowError(
                    f"MOPD row {idx} has a conversational prompt with no 'user' turn. Nothing was trained."
                )
            norm_prompt = [dict(turn) for turn in prompt[: user_idxs[-1] + 1]]
        elif isinstance(prompt, str) and prompt.strip():
            norm_prompt = [{"role": "user", "content": prompt.strip()}]
        elif _is_turn_list(raw.get("messages")):
            msgs = raw["messages"]
            user_idxs = [i for i, turn in enumerate(msgs) if turn.get("role") == "user"]
            if not user_idxs:
                raise FlowError(
                    f"MOPD row {idx} has messages with no 'user' turn. Nothing was trained."
                )
            norm_prompt = [dict(turn) for turn in msgs[: user_idxs[-1] + 1]]
        elif isinstance(raw.get("question"), str) and raw["question"].strip():
            norm_prompt = [{"role": "user", "content": raw["question"].strip()}]
        else:
            raise FlowError(
                f"MOPD row {idx} has no usable 'prompt', 'messages', or 'question' column. "
                "Nothing was trained."
            )

        if multi_teacher:
            tid = raw.get("teacher_id")
            if tid not in expected_teachers:
                raise FlowError(
                    f"MOPD row {idx} has teacher_id={tid!r}, which is not in configured "
                    f"teacher_server_urls {list(expected_teachers)}. Nothing was trained."
                )

        row_out = {k: v for k, v in raw.items() if k != "messages"}
        row_out["prompt"] = norm_prompt
        out.append(row_out)

    if not out:
        raise FlowError("MOPD received an empty training dataset. Nothing was trained.")
    return out


def normalize_mopd_dataset(
    dataset: Any,
    *,
    teacher_ids: Sequence[str] | None = None,
) -> Any:
    """Normalize an HF ``Dataset`` or sequence of rows for ``AsyncDistillationTrainer``."""
    from datasets import Dataset

    rows = normalize_mopd_rows(list(dataset), teacher_ids=teacher_ids)
    columns = dict.fromkeys(key for row in rows for key in row)
    columnar = {key: [row.get(key) for row in rows] for key in columns}
    try:
        return Dataset.from_dict(columnar, on_mixed_types="use_json")
    except TypeError:
        return Dataset.from_dict(columnar)


# ---------------------------------------------------------------------------
# TRL 1.19 on-policy trainer builders
# ---------------------------------------------------------------------------


def build_on_policy_distill_trainer(
    recipe: Any,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    *,
    eval_dataset: Any,
    common: Mapping[str, Any],
    peft_config: Any,
) -> Any:
    """Build TRL ``DistillationTrainer`` (single or multi-teacher, optional Uni-MOPD & TRSD)."""
    from trl import DistillationConfig, DistillationTrainer

    from actuator.adapters.loading import loaders
    from actuator.adapters.trl.appliance import _model_options
    from actuator.adapters.trl.methods import _name_by_snapshot, _vllm_arguments
    from actuator.recipes.pipeline import FlowError
    from actuator.recipes.schema import hub_source

    settings = recipe.trainer_settings
    transform = recipe.transform
    teacher_models_map = getattr(transform, "teacher_models", None)
    single_teacher = getattr(transform, "teacher_model", None)
    load_opts = _model_options(recipe)
    loader_cls = loaders("distill", None)[0]

    def _load_one_teacher(spec: str) -> Any:
        resolved = resolve_teacher_source(str(spec), str(recipe.model))
        src, rev = hub_source(resolved)
        return loader_cls.from_pretrained(src, revision=rev, **load_opts)

    if teacher_models_map:
        _require_trl_119_feature(
            "Multi-teacher on-policy DistillationTrainer (transform.teacher_models)",
            _trl_supports_multi_teacher_distill,
        )

        def _validate_teacher_id_split(ds: Any, split_label: str) -> set[str]:
            cols = set(getattr(ds, "column_names", None) or ())
            if len(teacher_models_map) > 1:
                if "teacher_id" not in cols:
                    raise FlowError(
                        "Multi-teacher on-policy distillation (transform.teacher_models with "
                        f"{len(teacher_models_map)} teachers) requires a 'teacher_id' column in "
                        f"the {split_label} matching keys {list(teacher_models_map)}. "
                        "Nothing was trained."
                    )
                unknown_ids = sorted(
                    {str(tid) for tid in ds["teacher_id"] if tid not in teacher_models_map}
                )
                if unknown_ids:
                    raise FlowError(
                        f"{split_label.capitalize()} contains unknown teacher_id value(s) "
                        f"{unknown_ids}; expected keys from transform.teacher_models: "
                        f"{list(teacher_models_map)}. Nothing was trained."
                    )
            return cols

        dataset_cols = _validate_teacher_id_split(dataset, "training dataset")
        if eval_dataset is not None:
            if isinstance(eval_dataset, Mapping):
                for split_key, split_ds in eval_dataset.items():
                    _validate_teacher_id_split(split_ds, f"evaluation dataset ({split_key})")
            else:
                _validate_teacher_id_split(eval_dataset, "evaluation dataset")
        loaded_teachers = {
            str(tid): _load_one_teacher(tspec) for tid, tspec in teacher_models_map.items()
        }
        if len(loaded_teachers) == 1 and "teacher_id" not in dataset_cols:
            teacher_arg: Any = next(iter(loaded_teachers.values()))
        else:
            teacher_arg = loaded_teachers
    elif single_teacher:
        teacher_arg = _load_one_teacher(str(single_teacher))
    else:
        raise FlowError(
            "On-policy distillation requires transform.teacher_model or transform.teacher_models. "
            "Nothing was trained."
        )

    uni_mopd_meta: dict[str, Any] | None = None
    init_adapters = getattr(transform, "uni_mopd_init_adapters", ()) or ()
    if init_adapters:
        output_dir = str(common.get("output_dir") or ".")
        init_dir, uni_mopd_meta = prepare_uni_mopd_init_adapter(recipe, output_dir)
        model = load_uni_mopd_student_model(model, init_dir)
        peft_config = None
        from actuator.adapters.trl.vllm_shared import (
            check_shared_vllm_alias,
            get_shared_vllm_handle,
            validate_shared_vllm_peft_model,
        )

        if get_shared_vllm_handle(model) is not None:
            check_shared_vllm_alias(model)
            validate_shared_vllm_peft_model(model)

    arguments: dict[str, Any] = {
        **common,
        "max_completion_length": settings.max_length,
        "temperature": float(transform.temperature or 1.0),
        **_vllm_arguments(recipe, model=model),
    }
    if settings.beta is not None:
        arguments["beta"] = float(settings.beta)
    from actuator.adapters.trl.vllm_placement import is_colocated_vllm

    if is_colocated_vllm(settings.use_vllm, settings.vllm_mode):
        _name_by_snapshot(recipe, model)

    trsd_enabled = bool(getattr(transform, "trsd_trust_region", False))
    trsd_epsilon = getattr(transform, "trsd_epsilon", None)
    trsd_divergence = str(getattr(transform, "trsd_divergence", "reverse_kl") or "reverse_kl")
    explicit_trsd_div = (
        "trsd_divergence" in getattr(transform, "model_fields_set", ())
        or "trsd_divergence" in recipe.trainer_args
    )

    distill_args = DistillationConfig(**arguments)
    trainer_cls: type = DistillationTrainer
    extra_kwargs: dict[str, Any] = {}
    trsd_meta: dict[str, Any] | None = None
    if trsd_enabled:
        from actuator.adapters.trl.trsd import (
            DEFAULT_TRSD_EPSILON,
            make_trsd_distillation_trainer_cls,
            resolve_chunked_trsd_divergence,
        )

        eff_eps = float(DEFAULT_TRSD_EPSILON if trsd_epsilon is None else trsd_epsilon)
        try:
            active_div = resolve_chunked_trsd_divergence(
                trsd_divergence,
                float(getattr(distill_args, "beta", 1.0)),
                explicit=explicit_trsd_div,
            )
        except ValueError as exc:
            raise FlowError(f"{exc} Nothing was trained.") from exc
        trainer_cls = make_trsd_distillation_trainer_cls(DistillationTrainer)
        extra_kwargs = {
            "trsd_enabled": True,
            "trsd_epsilon": eff_eps,
            "trsd_divergence": trsd_divergence,
            "trsd_divergence_explicit": explicit_trsd_div,
        }
        trsd_meta = {
            "enabled": True,
            "epsilon": eff_eps,
            "divergence": active_div,
        }

    from actuator.adapters.trl.vllm_shared import (
        get_shared_vllm_handle,
        intercept_shared_vllm_generation,
        make_shared_vllm_trainer_cls,
    )

    shared_handle = get_shared_vllm_handle(model)
    if shared_handle is not None and not any(
        cls.__name__ == "ActuatorDistillTrainer" for cls in trainer_cls.__mro__
    ):
        trainer_cls = make_shared_vllm_trainer_cls(trainer_cls)

    with intercept_shared_vllm_generation(shared_handle):
        trainer = trainer_cls(
            model=model,
            teacher_model=teacher_arg,
            args=distill_args,
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
            **extra_kwargs,
        )
    if uni_mopd_meta is not None:
        trainer.actuator_uni_mopd = uni_mopd_meta
    if trsd_meta is not None:
        trainer.actuator_trsd = trsd_meta
    return trainer


def _feedback_only_reward(completions: Sequence[Any], **_kwargs: Any) -> list[float]:
    """Zero-reward placeholder enabling feedback-only pure-distillation SDPO (distillation_weight=1.0)."""
    return [0.0] * len(completions)


def _attach_skald_for_sdpo(
    recipe: Any,
    dataset: Any,
    *,
    eval_dataset: Any = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Attach SKALD skill cards to SDPO rows while preserving all reward/grading columns."""
    from datasets import Dataset

    from actuator.harness.skald import (
        attach_skald_privileged_context,
        load_and_validate_skill_cards,
        load_consolidation_manifest,
    )
    from actuator.recipes.pipeline import FlowError

    transform = recipe.transform
    cards_dir = getattr(transform, "skald_skill_cards_dir", None)
    if not cards_dir:
        raise FlowError(
            "transform.skald_enabled requires transform.skald_skill_cards_dir to point to a "
            "directory of Markdown skill cards. Nothing was trained."
        )
    max_chars = int(getattr(transform, "skald_max_chars", 2000) or 2000)
    target_acl_scope = getattr(transform, "acl_scope", None)
    manifest = load_consolidation_manifest(cards_dir)
    cards = load_and_validate_skill_cards(cards_dir, target_acl_scope=target_acl_scope)

    def _to_dataset(rows_list: list[dict[str, Any]]) -> Any:
        cols = dict.fromkeys(k for row in rows_list for k in row)
        columnar = {k: [row.get(k) for row in rows_list] for k in cols}
        try:
            return Dataset.from_dict(columnar, on_mixed_types="use_json")
        except TypeError:
            return Dataset.from_dict(columnar)

    train_rows, summary = attach_skald_privileged_context(
        list(dataset), cards, max_chars=max_chars, manifest=manifest
    )
    matched_train = [row for row in train_rows if str(row.get("privileged_context") or "").strip()]
    dropped_train = len(train_rows) - len(matched_train)
    if not matched_train:
        raise FlowError(
            "SKALD matched zero SDPO training rows with non-empty skill cards. Nothing was trained."
        )
    train_ds = _to_dataset(matched_train)
    summary["matched_rows"] = len(matched_train)
    summary["dropped_unmatched_rows"] = dropped_train

    eval_ds = None
    if eval_dataset is not None:
        eval_rows, _ = attach_skald_privileged_context(
            list(eval_dataset), cards, max_chars=max_chars, manifest=manifest
        )
        matched_eval = [row for row in eval_rows if str(row.get("privileged_context") or "").strip()]
        summary["eval_matched_rows"] = len(matched_eval)
        summary["eval_dropped_unmatched_rows"] = len(eval_rows) - len(matched_eval)
        if matched_eval:
            eval_ds = _to_dataset(matched_eval)
    summary["skill_cards_dir"] = str(Path(cards_dir).expanduser())
    return train_ds, eval_ds, summary


def build_sdpo_trainer(
    recipe: Any,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    *,
    eval_dataset: Any,
    common: Mapping[str, Any],
    peft_config: Any,
) -> Any:
    """Build TRL ``SDPOTrainer`` with Actuator rewards, EMA isolation, optional SKALD & TRSD."""
    _require_trl_119_feature("SDPOTrainer", _trl_supports_sdpo)
    from trl.experimental.sdpo import SDPOConfig, SDPOTrainer

    from actuator.adapters.trl import self_distill
    from actuator.adapters.trl.environments import (
        resolve_environment,
        trains_on_builtin_env,
        trains_on_harness,
        trains_on_openenv,
        trains_on_verifiers,
        unscored_follows_environment,
    )
    from actuator.adapters.trl.methods import _env_dataset, _name_by_snapshot, _vllm_arguments
    from actuator.probes.reward import reward_functions
    from actuator.recipes.pipeline import FlowError

    if trains_on_harness(recipe):
        raise FlowError(
            "transform.kind: sdpo does not support external agent harnesses (--harness / "
            "transform.harness); SDPOTrainer is single-turn and exposes no tools or "
            "environment_factory. Use grpo or harness_adapter for multi-turn harness RL. "
            "Nothing was trained."
        )

    settings = recipe.trainer_settings
    transform = recipe.transform
    skald_active = bool(
        getattr(transform, "skald_enabled", False)
        or getattr(transform, "skald_skill_cards_dir", None)
    )
    skald_summary: dict[str, Any] | None = None

    rollout_env = None
    funcs: list[Any] = []
    reward_weights: list[float] | None = None

    try:
        if (
            trains_on_builtin_env(recipe)
            or trains_on_verifiers(recipe)
            or trains_on_openenv(recipe)
        ):
            rollout_env = resolve_environment(str(transform.environment))
            bind_runtime = getattr(rollout_env, "bind_runtime", None)
            if callable(bind_runtime):
                bind_runtime(
                    tokenizer=getattr(tokenizer, "tokenizer", tokenizer),
                    disable_thinking=(settings.enable_thinking is False),
                )
            if dataset is None or len(dataset) == 0:
                env_rows = rollout_env.dataset_rows()
                raw_task_ids = getattr(transform, "task_ids", None)
                if raw_task_ids:
                    allowed_ids = {str(t).strip() for t in raw_task_ids if str(t).strip()}
                    env_rows = [
                        row for row in env_rows
                        if str(row.get("task_id") or "").strip() in allowed_ids
                    ]
                    if not env_rows:
                        raise FlowError(
                            f"transform.task_ids matched zero tasks in {transform.environment!r}."
                        )
                dataset = _env_dataset(env_rows)
            if skald_active:
                dataset, eval_dataset, skald_summary = _attach_skald_for_sdpo(
                    recipe, dataset, eval_dataset=eval_dataset
                )
            funcs = [rollout_env.reward_func()]
            if transform.reward:
                extra_funcs, extra_weights = reward_functions(
                    str(transform.reward), dataset, training=True
                )
                funcs = unscored_follows_environment(funcs[0], extra_funcs)
                if extra_weights is not None:
                    reward_weights = [1.0, *extra_weights]
        else:
            if skald_active and dataset is not None:
                dataset, eval_dataset, skald_summary = _attach_skald_for_sdpo(
                    recipe, dataset, eval_dataset=eval_dataset
                )
            if transform.reward:
                funcs, reward_weights = reward_functions(
                    str(transform.reward), dataset, training=True
                )
            elif not (
                skald_active
                or bool(common.get("include_environment_feedback"))
                or bool(getattr(transform, "include_environment_feedback", False))
            ):
                raise FlowError(
                    "transform.kind: sdpo requires transform.reward, transform.environment, or "
                    "include_environment_feedback=True (with SKALD or privileged_context rows). "
                    "Nothing was trained."
                )

        teacher_kind = getattr(transform, "teacher_model_kind", None) or "ema"
        own_logging = "logging_steps" in recipe.trainer_args
        copied = recipe.lora is None and teacher_kind in ("base", "ema")
        arguments: dict[str, Any] = {
            "num_generations": 4,
            "distillation_weight": 1.0,
            "max_prompt_length": None,
            **common,
            **({} if own_logging else {"logging_steps": 1}),
            **({"model_init_kwargs": self_distill._copy_options(recipe, common)} if copied else {}),
            "teacher_model_kind": teacher_kind,
            "temperature": float(transform.temperature or 1.0),
            "max_completion_length": settings.max_length,
            **_vllm_arguments(recipe, model=model),
        }
        # Never expose dead SDPOConfig.beta as an active KL lever.
        arguments.pop("beta", None)

        if skald_active:
            from actuator.harness.skald import SKALD_SDPO_FEEDBACK_TEMPLATE

            if "include_environment_feedback" not in recipe.trainer_args:
                arguments["include_environment_feedback"] = True
            if "feedback_template" not in recipe.trainer_args:
                arguments["feedback_template"] = SKALD_SDPO_FEEDBACK_TEMPLATE
        for opt_key in (
            "distillation_weight",
            "include_environment_feedback",
            "distillation_mode",
            "distillation_alpha",
            "distillation_topk",
            "success_reward_threshold",
            "remove_thinking_from_demonstration",
        ):
            opt_val = getattr(transform, opt_key, None)
            if opt_val is not None and opt_key not in recipe.trainer_args:
                arguments[opt_key] = opt_val
        if reward_weights is not None:
            arguments["reward_weights"] = reward_weights

        from actuator.adapters.trl.vllm_placement import is_colocated_vllm

        if is_colocated_vllm(settings.use_vllm, settings.vllm_mode):
            _name_by_snapshot(recipe, model)

        trsd_enabled = bool(getattr(transform, "trsd_trust_region", False))
        trsd_epsilon = getattr(transform, "trsd_epsilon", None)
        trsd_divergence = str(getattr(transform, "trsd_divergence", "reverse_kl") or "reverse_kl")
        skald_tilt_init = float(getattr(transform, "skald_tilt_init", 0.0) or 0.0)
        skald_adv_gate = bool(getattr(transform, "skald_advantage_gate", False))

        sdpo_args = SDPOConfig(**arguments)
        if not funcs:
            if abs(float(sdpo_args.distillation_weight) - 1.0) > 1e-9:
                raise FlowError(
                    "Feedback-only SDPO (without transform.reward or transform.environment) "
                    f"requires distillation_weight=1.0, got {sdpo_args.distillation_weight}. "
                    "Constant zero rewards would produce a degenerate policy-gradient loss; set "
                    "trainer_args.distillation_weight: 1.0 or add transform.reward / "
                    "transform.environment. Nothing was trained."
                )
            funcs = [_feedback_only_reward]
        if (
            trsd_enabled
            and sdpo_args.distillation_mode == "sampled_token"
            and trsd_divergence == "hellinger"
        ):
            raise FlowError(
                "transform.trsd_divergence='hellinger' is not supported with SDPO "
                "distillation_mode='sampled_token'; use 'reverse_kl' or set "
                "trainer_args.distillation_mode to 'topk_logits' or 'full_logits'. "
                "Nothing was trained."
            )
        if skald_tilt_init > 0.0 and sdpo_args.distillation_mode == "sampled_token":
            raise FlowError(
                "transform.skald_tilt_init > 0.0 is not supported with SDPO "
                "distillation_mode='sampled_token' (tilting requires distribution logits); "
                "set trainer_args.distillation_mode to 'topk_logits' or 'full_logits', or set "
                "transform.skald_tilt_init: 0.0. Nothing was trained."
            )

        trainer_cls: type = SDPOTrainer
        extra_kwargs: dict[str, Any] = {}
        trsd_meta: dict[str, Any] | None = None
        if trsd_enabled or skald_tilt_init > 0.0 or skald_adv_gate:
            from actuator.adapters.trl.trsd import (
                DEFAULT_TRSD_EPSILON,
                make_trsd_sdpo_trainer_cls,
            )

            eff_eps = float(DEFAULT_TRSD_EPSILON if trsd_epsilon is None else trsd_epsilon)
            trainer_cls = make_trsd_sdpo_trainer_cls(SDPOTrainer)
            extra_kwargs = {
                "trsd_enabled": trsd_enabled,
                "trsd_epsilon": eff_eps,
                "trsd_divergence": trsd_divergence,
                "skald_tilt_init": skald_tilt_init,
                "skald_advantage_gate": skald_adv_gate,
            }
            trsd_meta = {
                "enabled": trsd_enabled,
                "epsilon": eff_eps,
                "divergence": trsd_divergence,
                "skald_tilt_init": skald_tilt_init,
                "skald_advantage_gate": skald_adv_gate,
            }

        from actuator.adapters.trl.vllm_shared import (
            get_shared_vllm_handle,
            intercept_shared_vllm_generation,
            make_shared_vllm_trainer_cls,
        )

        shared_handle = get_shared_vllm_handle(model)
        if shared_handle is not None:
            trainer_cls = make_shared_vllm_trainer_cls(trainer_cls)

        with intercept_shared_vllm_generation(shared_handle):
            trainer = trainer_cls(
                model=model,
                reward_funcs=funcs,
                args=sdpo_args,
                train_dataset=dataset,
                eval_dataset=eval_dataset,
                processing_class=tokenizer,
                peft_config=peft_config,
                **extra_kwargs,
            )
    except BaseException:
        if rollout_env is not None and callable(getattr(rollout_env, "close", None)):
            try:
                rollout_env.close()
            except Exception:  # noqa: BLE001
                pass
        raise

    if rollout_env is not None and callable(getattr(rollout_env, "close", None)):
        weakref.finalize(trainer, rollout_env.close)

    # Isolate the EMA teacher adapter so exports contain only the trained student adapter and
    # teacher_ema.safetensors persists across checkpoints and resumes.
    self_distill._keep_teacher_apart(trainer, recipe)
    if skald_summary is not None:
        trainer.actuator_skald = skald_summary
    if trsd_meta is not None:
        trainer.actuator_trsd = trsd_meta
    return trainer


def _resolve_mopd_teacher_urls(recipe: Any, common: Mapping[str, Any]) -> dict[str, str]:
    """Resolve ``teacher_server_urls`` from recipe, ``trainer_args``, or launcher env."""
    from actuator.recipes.pipeline import FlowError

    raw = getattr(recipe.transform, "teacher_server_urls", None) or common.get("teacher_server_urls")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise FlowError(
                f"teacher_server_urls could not be parsed as JSON mapping: {exc}. Nothing was trained."
            ) from exc
    if not raw:
        from actuator.cli.launch import TEACHER_SERVERS_ENV

        env_raw = os.environ.get(TEACHER_SERVERS_ENV) or os.environ.get(
            "ACTUATOR_TEACHER_SERVER_URLS"
        )
        if env_raw:
            try:
                raw = json.loads(env_raw)
            except json.JSONDecodeError as exc:
                raise FlowError(
                    f"{TEACHER_SERVERS_ENV} is invalid JSON: {exc}. Nothing was trained."
                ) from exc
    if not isinstance(raw, Mapping) or not raw:
        raise FlowError(
            "transform.kind: mopd requires teacher_server_urls (or managed teacher vLLM servers "
            "launched from transform.teacher_models / transform.teacher_model via `actuator run`). "
            "Nothing was trained."
        )
    return {str(k): str(v).rstrip("/") for k, v in raw.items()}


def build_mopd_trainer(
    recipe: Any,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    *,
    common: Mapping[str, Any],
    peft_config: Any,
) -> Any:
    """Build TRL ``AsyncDistillationTrainer`` (MOPD) with optional ``Uni-MOPD`` & ``TRSD``."""
    _require_trl_119_feature(
        "AsyncDistillationTrainer (MOPD) with adapter-only vLLM sync",
        _trl_supports_async_distill_lora_sync,
    )
    from actuator.errors import install_command
    from actuator.recipes.pipeline import FlowError

    if importlib.util.find_spec("aiohttp") is None:
        raise FlowError(
            "transform.kind: mopd requires aiohttp>=3.9 for TRL's async rollout worker, "
            f"which is not installed here. Install with `{install_command('rl')}` (or "
            "`uv pip install 'aiohttp>=3.9'`). Nothing was trained."
        )

    settings = recipe.trainer_settings
    transform = recipe.transform
    if settings.use_liger_kernel or bool(common.get("use_liger_kernel", False)):
        raise FlowError(
            "transform.kind: mopd does not support training.use_liger_kernel=True "
            "(TRL's AsyncDistillationTrainer raises NotImplementedError). Set "
            "training.use_liger_kernel: false. Nothing was trained."
        )

    import torch
    from trl.experimental.async_distillation import (
        AsyncDistillationConfig,
        AsyncDistillationTrainer,
    )

    teacher_urls = _resolve_mopd_teacher_urls(recipe, common)
    student_url = (
        str(
            recipe.trainer_args.get("vllm_server_base_url")
            or common.get("vllm_server_base_url")
            or os.environ.get("ACTUATOR_VLLM_SERVER")
            or "http://127.0.0.1:8000"
        )
        .strip()
        .rstrip("/")
    )

    norm_dataset = normalize_mopd_dataset(dataset, teacher_ids=list(teacher_urls))

    uni_mopd_meta: dict[str, Any] | None = None
    init_adapters = getattr(transform, "uni_mopd_init_adapters", ()) or ()
    if init_adapters:
        output_dir = str(common.get("output_dir") or ".")
        init_dir, uni_mopd_meta = prepare_uni_mopd_init_adapter(recipe, output_dir)
        model = load_uni_mopd_student_model(model, init_dir)
        peft_config = None
        from actuator.adapters.trl.vllm_shared import (
            check_shared_vllm_alias,
            get_shared_vllm_handle,
            validate_shared_vllm_peft_model,
        )

        if get_shared_vllm_handle(model) is not None:
            check_shared_vllm_alias(model)
            validate_shared_vllm_peft_model(model)

    allowed_fields = {f.name for f in dataclasses.fields(AsyncDistillationConfig)}
    filtered_common = {k: v for k, v in common.items() if k in allowed_fields}

    # Override TRL's float32 default to bfloat16 on CUDA unless user explicitly declared dtype.
    explicit_dtype = recipe.trainer_args.get("dtype") or settings.dtype
    if explicit_dtype is not None:
        resolved_dtype = str(explicit_dtype)
    elif torch.cuda.is_available():
        resolved_dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    else:
        resolved_dtype = "float32"

    arguments: dict[str, Any] = {
        **filtered_common,
        "dtype": resolved_dtype,
        "use_liger_kernel": False,
        "vllm_server_base_url": student_url,
        "teacher_server_urls": teacher_urls,
        "max_completion_length": int(settings.max_length or 1024),
        "temperature": float(transform.temperature or 1.0),
    }
    if settings.beta is not None:
        arguments["beta"] = float(settings.beta)
    elif "beta" not in arguments:
        arguments["beta"] = 0.0
    for opt_key in ("teacher_top_k", "teacher_temperature", "max_staleness", "token_budget"):
        opt_val = getattr(transform, opt_key, None)
        if opt_val is not None and opt_key not in recipe.trainer_args:
            arguments[opt_key] = opt_val

    trsd_enabled = bool(getattr(transform, "trsd_trust_region", False))
    trsd_epsilon = getattr(transform, "trsd_epsilon", None)
    trsd_divergence = str(getattr(transform, "trsd_divergence", "reverse_kl") or "reverse_kl")
    explicit_trsd_div = (
        "trsd_divergence" in getattr(transform, "model_fields_set", ())
        or "trsd_divergence" in recipe.trainer_args
    )

    mopd_args = AsyncDistillationConfig(**arguments)
    trainer_cls: type = AsyncDistillationTrainer
    extra_kwargs: dict[str, Any] = {}
    trsd_meta: dict[str, Any] | None = None
    if trsd_enabled:
        from actuator.adapters.trl.trsd import (
            DEFAULT_TRSD_EPSILON,
            make_trsd_async_distillation_trainer_cls,
            resolve_chunked_trsd_divergence,
        )

        eff_eps = float(DEFAULT_TRSD_EPSILON if trsd_epsilon is None else trsd_epsilon)
        try:
            active_div = resolve_chunked_trsd_divergence(
                trsd_divergence,
                float(getattr(mopd_args, "beta", 0.0)),
                explicit=explicit_trsd_div,
            )
        except ValueError as exc:
            raise FlowError(f"{exc} Nothing was trained.") from exc
        trainer_cls = make_trsd_async_distillation_trainer_cls(AsyncDistillationTrainer)
        extra_kwargs = {
            "trsd_enabled": True,
            "trsd_epsilon": eff_eps,
            "trsd_divergence": trsd_divergence,
            "trsd_divergence_explicit": explicit_trsd_div,
        }
        trsd_meta = {
            "enabled": True,
            "epsilon": eff_eps,
            "divergence": active_div,
        }

    trainer = trainer_cls(
        model=model,
        args=mopd_args,
        train_dataset=norm_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        **extra_kwargs,
    )
    if uni_mopd_meta is not None:
        trainer.actuator_uni_mopd = uni_mopd_meta
    if trsd_meta is not None:
        trainer.actuator_trsd = trsd_meta
    return trainer

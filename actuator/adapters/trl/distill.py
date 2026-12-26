"""What distillation adds to TRL's trainers: a frozen teacher's KL, SKALD's skill cards and teacher
tilt, SSD's gate, a kept EMA teacher, and a student started from its teachers' own adapters."""

from __future__ import annotations

import contextlib
import importlib
import time
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from transformers import TrainerCallback
from trl import SFTTrainer
from trl.models import prepare_deepspeed

from actuator.adapters.trl._appliance_data import rows_to_dataset
from actuator.adapters.trl.fastpath.chunked_lm_head import (
    chunked_kl_jsd,
    resolve_lm_head_and_softcap,
)
from actuator.doors.adapters import compose
from actuator.harness import skald
from actuator.recipes.pipeline import FlowError

EMA_FILE = "teacher_ema.safetensors"
_READS = ("input_ids", "attention_mask", "position_ids")


class DistillTrainer(SFTTrainer):
    """SFT whose loss adds ``weight`` times KL(teacher || student) over the answers' tokens."""

    def __init__(
        self, *args: Any, teacher_model: Any, weight: float, temperature: float, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        if self.is_deepspeed_enabled:
            teacher = prepare_deepspeed(teacher_model, self.accelerator)
        else:
            teacher = self.accelerator.prepare_model(teacher_model, evaluation_mode=True)
        self.teacher_model = teacher.requires_grad_(False).eval()
        self.distill_weight = weight
        self.distill_temperature = temperature

    def compute_loss(
        self, model: Any, inputs: Any, return_outputs: bool = False, num_items_in_batch: Any = None
    ) -> Any:
        if not model.training or not self.distill_weight:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        student = resolve_lm_head_and_softcap(self.accelerator.unwrap_model(model))
        read: list[Any] = []
        hook = student.backbone.register_forward_hook(
            lambda _module, _args, out: read.append(out.last_hidden_state)
        )
        try:
            result = super().compute_loss(
                model,
                dict(inputs),
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )
        finally:
            hook.remove()
        if return_outputs:
            loss, outputs = result
        else:
            loss = result
            outputs = None
        teacher = resolve_lm_head_and_softcap(self.accelerator.unwrap_model(self.teacher_model))
        seen = {name: value for name, value in inputs.items() if name in _READS}
        with torch.no_grad():
            taught = teacher.backbone(**seen, use_cache=False).last_hidden_state
        answers = inputs["labels"][:, 1:] != -100
        kl = chunked_kl_jsd(
            read[0][:, :-1],
            taught[:, :-1],
            student,
            teacher,
            mask=answers,
            temperature=self.distill_temperature,
        )
        self._metrics["train"]["distill_kl"].append(kl.detach().item())
        if num_items_in_batch is not None:
            kl = kl * answers.sum() / torch.as_tensor(num_items_in_batch).clamp(min=1)
            if self.args.average_tokens_across_devices:
                kl = kl * (self.accelerator.num_processes // self.get_tp_size())
        total = loss + self.distill_weight * kl.to(loss.device)
        return (total, outputs) if return_outputs else total


# --- SKALD: skill cards as the teacher's private context ---


def with_skill_cards(recipe: Any, *tables: Any, columns: Sequence[str] | None = None) -> Any:
    """Each table's rows that match a skill card, and how the cards were matched.

    ``columns`` keeps only those. The first table must keep at least one row."""
    asked = recipe.transform
    folder = asked.skald_skill_cards_dir
    if not folder:
        raise FlowError("transform.skald_enabled requires transform.skald_skill_cards_dir.")
    cards = skald.load_and_validate_skill_cards(folder, target_acl_scope=asked.acl_scope)
    manifest = skald.load_consolidation_manifest(folder)
    made: list[Any] = []
    summary: dict[str, Any] = {}
    for part, table in zip(("", "eval_"), tables, strict=False):
        if table is None:
            made.append(None)
            continue
        rows, counts = skald.attach_skald_privileged_context(
            list(table), cards, max_chars=asked.skald_max_chars or 2000, manifest=manifest
        )
        kept = [row for row in rows if str(row.get("privileged_context") or "").strip()]
        if columns is not None:
            kept = [{name: row[name] for name in columns} for row in kept]
        summary = summary or dict(counts)
        summary[f"{part}matched_rows"] = len(kept)
        summary[f"{part}dropped_unmatched_rows"] = len(rows) - len(kept)
        made.append(rows_to_dataset(kept) if kept else None)
    if made[0] is None:
        raise FlowError("SKALD matched zero training rows with non-empty skill cards.")
    summary["skill_cards_dir"] = str(Path(folder).expanduser())
    return (*made, summary)


class SkaldTrainer:
    """Mixin: tilts the teacher towards the student early in the run, and distills only the groups
    that hold a better-than-average answer."""

    def __init__(
        self, *args: Any, skald_tilt_init: float, skald_advantage_gate: bool, **kwargs: Any
    ) -> None:
        self._tilt = skald_tilt_init
        self._gates = skald_advantage_gate
        super().__init__(*args, **kwargs)

    def _prepare_training_batch(self, inputs: Any) -> Any:
        batch = super()._prepare_training_batch(inputs)
        gains = batch.get("advantages")
        mask = batch.get("self_distillation_mask")
        if not self._gates or gains is None or mask is None:
            return batch
        training = self.model.training
        group = self.num_generations if training else self.num_generations_eval
        useful = self.accelerator.gather(gains) > 0.0
        if len(useful) % group == 0:
            useful = useful.view(-1, group).any(dim=1).repeat_interleave(group)
        first = self.accelerator.process_index * len(gains)
        mine = useful[first : first + len(gains)]
        batch["self_distillation_mask"] = mask * mine.to(mask.device, mask.dtype)
        metrics = self._metrics["train" if training else "eval"]
        metrics["skald/advantage_gate_active_frac"].append(useful.float().mean().item())
        return batch

    @contextlib.contextmanager
    def _tilted(self, loss_of: Any, training: bool) -> Iterator[None]:
        """Have TRL compare the student with ``log_softmax(teacher + gamma * student)``."""
        done = self.state.global_step / max(1, self.state.max_steps)
        gamma = self._tilt * max(0.0, 1.0 - done)
        trainer = importlib.import_module(loss_of.__func__.__module__)
        losses = importlib.import_module(f"{trainer.__package__}.loss_utils")
        divergence = losses.compute_divergence

        def compared(student: Any, teacher: Any, alpha: float) -> Any:
            if gamma > 0.0:
                pulled = teacher.float() + gamma * student.detach().float()
                teacher = torch.log_softmax(pulled, dim=-1).to(teacher.dtype)
            return divergence(student, teacher, alpha)

        self._metrics["train" if training else "eval"]["skald/tilt_gamma"].append(gamma)
        for module in (trainer, losses):
            module.compute_divergence = compared
        try:
            yield
        finally:
            for module in (trainer, losses):
                module.compute_divergence = divergence

    def _compute_self_distillation_loss(self, model: Any, *args: Any) -> Any:
        loss_of = super()._compute_self_distillation_loss
        with self._tilted(loss_of, model.training):
            return loss_of(model, *args)

    def _compute_server_distillation_loss(self, model: Any, *args: Any) -> Any:
        loss_of = super()._compute_server_distillation_loss
        with self._tilted(loss_of, model.training):
            return loss_of(model, *args)


# --- SSD: distill only where teacher and student disagree ---


class SsdTrainer:
    """Mixin: distills only the tokens where teacher and student differ by ``ssd_jsd_threshold``."""

    def __init__(self, *args: Any, ssd_jsd_threshold: float, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        counted = dict.fromkeys(("ssd_interventions", "ssd_total_tokens", "steps_recorded"), 0)
        self.actuator_ssd = {
            "enabled": True,
            "ssd_jsd_threshold": ssd_jsd_threshold,
            "num_gpus": self.accelerator.num_processes,
            **counted,
            "wall_clock_seconds": 0.0,
        }

    def _compute_self_distillation_loss(self, model: Any, inputs: Any, logits: Any) -> Any:
        started = time.perf_counter()
        record = self.actuator_ssd
        with torch.no_grad():
            valid = logits.loss_mask > 0
            gap = chunked_kl_jsd(
                logits.student_logits, logits.teacher_logits, mode="jsd", reduction="none"
            )
            kept = valid & (gap > record["ssd_jsd_threshold"])
        gated = replace(logits, loss_mask=logits.loss_mask * kept)
        loss = super()._compute_self_distillation_loss(model, inputs, gated)
        changed = int(kept.sum())
        record["ssd_interventions"] += changed
        record["ssd_total_tokens"] += int(valid.sum())
        record["steps_recorded"] += 1
        record["wall_clock_seconds"] += time.perf_counter() - started
        rate = record["ssd_interventions"] / max(1, record["ssd_total_tokens"])
        hours = record["wall_clock_seconds"] * record["num_gpus"] / 3600.0
        record.update(ssd_intervention_rate=rate, gpu_hours=hours)
        metrics = self._metrics["train" if model.training else "eval"]
        metrics["ssd/intervention_rate"].append(rate)
        metrics["ssd/interventions"].append(float(changed))
        return loss


# --- The EMA teacher adapter ---


class KeptTeacher(TrainerCallback):
    """Starts TRL's EMA teacher adapter from the run's, saves it beside checkpoints, and drops it."""

    def __init__(self, ema: Any, *, resume: str | None, from_student: bool) -> None:
        self.ema = ema
        self.resume = resume
        self.from_student = from_student

    def _model(self) -> Any:
        accelerator = self.ema.accelerator
        return self.ema.model if accelerator is None else accelerator.unwrap_model(self.ema.model)

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        model = self._model()
        student = model.active_adapter
        saved = Path(self.resume) / EMA_FILE if self.resume else None
        if saved is not None and saved.is_file():
            weights = load_file(str(saved))
        elif self.from_student:
            weights = get_peft_model_state_dict(model, adapter_name=student)
        else:
            return
        teacher = self.ema.teacher_adapter_name
        for name, held in self.ema.shadow_weights.items():
            held.copy_(weights[name].to(held.device, held.dtype))
        model.set_adapter(teacher)
        set_peft_model_state_dict(model, self.ema.shadow_weights, adapter_name=teacher)
        model.set_adapter(student)

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if state.is_world_process_zero and folder.is_dir():
            held = {k: v.contiguous().cpu() for k, v in self.ema.shadow_weights.items()}
            save_file(held, str(folder / EMA_FILE))

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._model().delete_adapter(self.ema.teacher_adapter_name)


def keep_teacher_apart(trainer: Any, recipe: Any, *, from_student: bool) -> None:
    """Carry an EMA teacher adapter across a resume, and leave it out of what the run keeps."""
    resume = recipe.trainer_settings.resume_from_checkpoint
    callbacks = trainer.callback_handler.callbacks
    ema = next((c for c in callbacks if type(c).__name__ == "PEFTAdapterEMACallback"), None)
    if ema is not None:
        trainer.add_callback(KeptTeacher(ema, resume=resume, from_student=from_student))
    elif (
        trainer.args.teacher_model_kind == "ema" and resume and trainer.accelerator.is_main_process
    ):
        print("Resuming: the EMA teacher restarts from the original weights.", flush=True)


# --- Uni-MOPD: a student started from its teachers' own adapters ---


def started_from_adapters(recipe: Any, model: Any, folder: Path) -> tuple[Any, dict[str, Any]]:
    """``model`` wearing the merge of ``transform.uni_mopd_init_adapters``, and its record."""
    asked = recipe.transform
    paths = [str(Path(path).expanduser()) for path in asked.uni_mopd_init_adapters]
    method = (asked.uni_mopd_merge_method or "svd").strip().lower()
    rank = asked.uni_mopd_target_rank or (recipe.lora.r if recipe.lora is not None else None)
    weights = [1.0 / len(paths)] * len(paths)
    merged = compose(
        paths,
        weights=weights,
        out_dir=folder,
        method=method,
        svd_rank=rank if method == "svd" else None,
        target_acl_scope=asked.acl_scope,
    )
    told = ("effective_rank", "pairwise_cosine", "max_abs_cosine", "warnings")
    record = {
        "adapters": paths,
        "method": method,
        "weights": weights,
        **{key: merged.get(key) for key in told},
        "init_dir": str(folder),
    }
    return PeftModel.from_pretrained(model, str(folder), is_trainable=True), record

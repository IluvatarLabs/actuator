"""Antidoom doom-loop dataset filtering/mining and GRAFT SFT trainer builder."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.schema import ApplianceRecipe


def _extract_row_field_text(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list) and val and isinstance(val[-1], Mapping):
        for msg in reversed(val):
            if isinstance(msg, Mapping) and msg.get("role") == "assistant":
                return str(msg.get("content", ""))
        return str(val[-1].get("content", ""))
    if isinstance(val, Mapping) and "content" in val:
        return str(val.get("content", ""))
    return str(val or "")


def _replace_completion_text(val: Any, new_text: str) -> Any:
    if isinstance(val, str):
        return new_text
    if isinstance(val, list):
        copied = [dict(m) if isinstance(m, Mapping) else m for m in val]
        for msg in reversed(copied):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                msg["content"] = new_text
                return copied
        if copied and isinstance(copied[-1], dict):
            copied[-1]["content"] = new_text
            return copied
        return [{"role": "assistant", "content": new_text}]
    if isinstance(val, Mapping) and "content" in val:
        copied_m = dict(val)
        copied_m["content"] = new_text
        return copied_m
    return new_text


def _format_mined_field(val: Any, *, as_chat: bool, role: str) -> Any:
    if as_chat:
        if isinstance(val, list) and all(isinstance(m, Mapping) for m in val):
            return [dict(m) for m in val]
        return [{"role": role, "content": _extract_row_field_text(val)}]
    return _extract_row_field_text(val)


def _rebuild_dataset_like(original: Any, rows: list[dict[str, Any]]) -> Any:
    if hasattr(original, "column_names"):
        from datasets import Dataset

        return Dataset.from_list(rows)
    return rows


def _extract_sft_row_text(row: Mapping[str, Any]) -> str:
    if "messages" in row and isinstance(row["messages"], list):
        for msg in reversed(row["messages"]):
            if isinstance(msg, Mapping) and msg.get("role") == "assistant":
                return str(msg.get("content", ""))
    if "completion" in row:
        val = row["completion"]
        if isinstance(val, list) and val and isinstance(val[-1], Mapping):
            return str(val[-1].get("content", ""))
        return str(val or "")
    return str(row.get("text", ""))


def _antidoom_unpaired_kto(
    dataset: Any, rows: list[dict[str, Any]], kind: str
) -> tuple[Any, dict[str, Any]]:
    from actuator.adapters.trl.antidoom import build_antidoom_pairs, detect_doom_loop

    rows_before = len(rows)
    prompt_is_chat = any(isinstance(r.get("prompt"), list) for r in rows)
    completion_is_chat = any(isinstance(r.get("completion"), list) for r in rows)
    traj_views: list[dict[str, Any]] = []
    out_rows: list[dict[str, Any]] = []
    seen_kto: set[tuple[str, str, bool]] = set()
    loops_detected = 0

    for row in rows:
        prompt = row.get("prompt", "")
        comp_raw = row.get("completion")
        label = bool(row.get("label"))
        row_copy = dict(row)
        keep_row = True
        if comp_raw is not None:
            comp_text = _extract_row_field_text(comp_raw)
            det = detect_doom_loop(comp_text)
            if det.detected:
                loops_detected += 1
                if label:
                    traj_views.append({"prompt": prompt, "completion": comp_text})
                    clean_prefix = (
                        comp_text[: det.onset_char_index].rstrip()
                        if det.onset_char_index is not None
                        else ""
                    )
                    if clean_prefix:
                        row_copy["completion"] = _replace_completion_text(comp_raw, clean_prefix)
                    else:
                        keep_row = False
            elif label:
                traj_views.append({"prompt": prompt, "completion": comp_text})
        if keep_row:
            out_rows.append(row_copy)
            seen_kto.add(
                (
                    repr(row_copy.get("prompt")),
                    repr(row_copy.get("completion")),
                    bool(row_copy.get("label")),
                )
            )

    mined_pairs = build_antidoom_pairs(traj_views) if traj_views else []
    pairs_added = 0
    for pair in mined_pairs:
        if not str(pair.chosen or "").strip():
            continue
        mp = _format_mined_field(pair.prompt, as_chat=prompt_is_chat, role="user")
        mc = _format_mined_field(pair.chosen, as_chat=completion_is_chat, role="assistant")
        mr = _format_mined_field(pair.rejected, as_chat=completion_is_chat, role="assistant")
        added_any = False
        for comp_val, lbl_val in ((mc, True), (mr, False)):
            key = (repr(mp), repr(comp_val), lbl_val)
            if key not in seen_kto:
                seen_kto.add(key)
                out_rows.append({"prompt": mp, "completion": comp_val, "label": lbl_val})
                added_any = True
        if added_any:
            pairs_added += 1

    if rows_before > 0 and not out_rows:
        raise ActuatorRefusal(
            "transform.antidoom_enabled=True filtered every KTO training row as a doom loop; "
            "provide clean non-looping training examples.",
            code="refused",
            facts={"rows_before": rows_before, "loops_detected": loops_detected},
        )
    meta = {
        "enabled": True,
        "kind": kind,
        "schema": "unpaired_kto",
        "rows_before": rows_before,
        "rows_after": len(out_rows),
        "loops_detected": loops_detected,
        "pairs_mined": len(mined_pairs),
        "pairs_added": pairs_added,
    }
    return _rebuild_dataset_like(dataset, out_rows), meta


def _antidoom_paired_pref(
    dataset: Any, rows: list[dict[str, Any]], kind: str
) -> tuple[Any, dict[str, Any]]:
    from actuator.adapters.trl.antidoom import build_antidoom_pairs, detect_doom_loop

    rows_before = len(rows)
    prompt_is_chat = any(isinstance(r.get("prompt"), list) for r in rows)
    completion_is_chat = any(
        isinstance(r.get("chosen"), list) or isinstance(r.get("rejected"), list) for r in rows
    )
    traj_views: list[dict[str, Any]] = []
    out_rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    loops_detected = 0

    for row in rows:
        prompt = row.get("prompt", "")
        chosen_raw = row.get("chosen")
        rejected_raw = row.get("rejected")
        row_copy = dict(row)
        if chosen_raw is not None:
            chosen_text = _extract_row_field_text(chosen_raw)
            det_c = detect_doom_loop(chosen_text)
            if det_c.detected and det_c.onset_char_index is not None:
                loops_detected += 1
                traj_views.append({"prompt": prompt, "completion": chosen_text})
                clean_prefix = chosen_text[: det_c.onset_char_index].rstrip()
                if clean_prefix:
                    row_copy["chosen"] = _replace_completion_text(chosen_raw, clean_prefix)
        chosen_view = (
            _extract_row_field_text(row_copy["chosen"])
            if row_copy.get("chosen") is not None
            else None
        )
        if rejected_raw is not None:
            rej_text = _extract_row_field_text(rejected_raw)
            if detect_doom_loop(rej_text).detected:
                loops_detected += 1
                traj_views.append({"prompt": prompt, "completion": rej_text, "chosen": chosen_view})
        for key in ("completion", "response", "text", "output"):
            if key in row and row[key] is not None:
                txt = _extract_row_field_text(row[key])
                if detect_doom_loop(txt).detected:
                    loops_detected += 1
                traj_views.append({"prompt": prompt, "completion": txt, "chosen": chosen_view})
                break
        out_rows.append(row_copy)
        seen_pairs.add((repr(prompt), repr(row_copy.get("chosen")), repr(row_copy.get("rejected"))))

    mined_pairs = build_antidoom_pairs(traj_views) if traj_views else []
    pairs_added = 0
    for pair in mined_pairs:
        mp = _format_mined_field(pair.prompt, as_chat=prompt_is_chat, role="user")
        mc = _format_mined_field(pair.chosen, as_chat=completion_is_chat, role="assistant")
        mr = _format_mined_field(pair.rejected, as_chat=completion_is_chat, role="assistant")
        key_t = (repr(mp), repr(mc), repr(mr))
        if key_t not in seen_pairs:
            seen_pairs.add(key_t)
            out_rows.append({"prompt": mp, "chosen": mc, "rejected": mr})
            pairs_added += 1

    meta = {
        "enabled": True,
        "kind": kind,
        "schema": "paired",
        "rows_before": rows_before,
        "rows_after": len(out_rows),
        "loops_detected": loops_detected,
        "pairs_mined": len(mined_pairs),
        "pairs_added": pairs_added,
    }
    return _rebuild_dataset_like(dataset, out_rows), meta


def apply_antidoom_to_dataset(
    recipe: ApplianceRecipe, dataset: Any
) -> tuple[Any, dict[str, Any] | None]:
    """Apply opt-in Antidoom / FTPO doom-loop filtering or preference-pair augmentation."""
    if not getattr(recipe.transform, "antidoom_enabled", False) or dataset is None:
        return dataset, None
    from actuator.adapters.trl.antidoom import detect_doom_loop

    kind = recipe.transform.kind
    rows = [dict(r) for r in dataset]
    if kind in ("dpo", "simpo", "orpo", "kto"):
        is_unpaired_kto = bool(rows) and (
            any("completion" in r and "label" in r for r in rows)
            and not any("chosen" in r and "rejected" in r for r in rows)
        )
        return (_antidoom_unpaired_kto if is_unpaired_kto else _antidoom_paired_pref)(
            dataset, rows, kind
        )
    if kind == "sft":
        kept_rows = [
            row for row in rows if not detect_doom_loop(_extract_sft_row_text(row)).detected
        ]
        loops_filtered = len(rows) - len(kept_rows)
        if len(rows) > 0 and not kept_rows:
            raise ActuatorRefusal(
                "transform.antidoom_enabled=True filtered every SFT training row as a doom loop; "
                "provide clean non-looping training examples.",
                code="refused",
                facts={"rows_before": len(rows), "loops_filtered": loops_filtered},
            )
        return _rebuild_dataset_like(dataset, kept_rows), {
            "enabled": True,
            "kind": kind,
            "rows_before": len(rows),
            "rows_after": len(kept_rows),
            "loops_filtered": loops_filtered,
        }
    raise ActuatorRefusal(
        f"transform.antidoom_enabled=True is not supported on transform.kind: {kind!r}.",
        code="refused",
        facts={"kind": kind},
    )


class _GraftCollator:
    def __init__(self, base_collator: Any) -> None:
        self.base = base_collator
        self.allow_missing_flags = False

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        if not features:
            raise ActuatorRefusal("GRAFT SFT collator received an empty feature batch.")
        present = ["_graft_flagged" in f for f in features]
        if not all(present):
            if any(present) or not self.allow_missing_flags:
                raise ActuatorRefusal(
                    "GRAFT SFT batch arrived without per-row '_graft_flagged' metadata; "
                    "refusing to default missing flags to False. Ensure packing, padding_free, "
                    "and use_liger_kernel are disabled and remove_unused_columns=False."
                )
            return self.base(features)
        flags = [bool(f["_graft_flagged"]) for f in features]
        batch = self.base([{k: v for k, v in f.items() if k != "_graft_flagged"} for f in features])
        input_ids = batch.get("input_ids")
        if isinstance(input_ids, torch.Tensor) and int(input_ids.shape[0]) != len(flags):
            raise ActuatorRefusal(
                f"GRAFT SFT batch row mismatch after collation: input_ids has "
                f"{int(input_ids.shape[0])} row(s) but {len(flags)} '_graft_flagged' flag(s). "
                "Packing and padding_free flattening are incompatible with GRAFT."
            )
        batch["graft_flagged"] = torch.tensor(flags, dtype=torch.bool)
        return batch


def _graft_sft_masked_loss(
    trainer: Any, model: Any, prepared: Mapping[str, Any], row_mask: Any, num_items_in_batch: Any
) -> Any:
    import torch

    from actuator.adapters.trl.graft import _slice_batch

    current_gas = float(
        max(
            1,
            int(
                getattr(trainer, "current_gradient_accumulation_steps", None)
                or trainer.args.gradient_accumulation_steps
                or 1
            ),
        )
    )
    uses_num_items = bool(
        getattr(trainer, "model_accepts_loss_kwargs", False)
        and num_items_in_batch is not None
        and getattr(trainer, "compute_loss_func", None) is None
    )
    if bool(row_mask.all()):
        if uses_num_items:
            return trainer.compute_loss(
                model, dict(prepared), num_items_in_batch=num_items_in_batch
            )
        return trainer.compute_loss(model, dict(prepared), num_items_in_batch=None) / current_gas

    batch_size = int(row_mask.numel())
    active_idx = row_mask.nonzero(as_tuple=False).squeeze(1)
    sub = _slice_batch(prepared, active_idx, batch_size)
    if uses_num_items:
        return trainer.compute_loss(model, sub, num_items_in_batch=num_items_in_batch)
    sub_loss = trainer.compute_loss(model, sub, num_items_in_batch=None)
    full_labels = prepared.get("shift_labels", prepared.get("labels"))
    sub_labels = sub.get("shift_labels", sub.get("labels"))
    if isinstance(full_labels, torch.Tensor) and isinstance(sub_labels, torch.Tensor):
        full_valid = (
            (full_labels != -100 if "shift_labels" in prepared else full_labels[:, 1:] != -100)
            .sum()
            .float()
        )
        sub_valid = (
            (sub_labels != -100 if "shift_labels" in prepared else sub_labels[:, 1:] != -100)
            .sum()
            .float()
        )
        if float(full_valid.item()) > 0.0:
            return sub_loss * ((sub_valid / full_valid) / current_gas)
    return sub_loss * ((float(active_idx.numel()) / float(batch_size)) / current_gas)


def _make_graft_sft_trainer_cls(graft_cfg: Any, anchor_batches: list[dict[str, Any]]) -> type:
    import torch
    from trl import SFTTrainer

    from actuator.adapters.trl.graft import (
        GRAFT_BRANCHES_FILE,
        SplitMomentAdamW,
        clip_graft_gradients,
        graft_branch_parameters,
        graft_mode,
        graft_routed_backward,
        load_graft_checkpoint,
        save_graft_checkpoint,
        unscale_graft_pre_grads,
    )

    class _GraftSFTTrainer(SFTTrainer):
        def __init__(self, *t_args: Any, **t_kwargs: Any) -> None:
            super().__init__(*t_args, **t_kwargs)
            self._graft_config = graft_cfg
            self.data_collator = _GraftCollator(self.data_collator)
            self._graft_anchor_batches = list(anchor_batches)
            self._graft_anchor_cursor = 0

        def create_optimizer(self) -> Any:
            if self.optimizer is None:
                retain_params, forget_params = graft_branch_parameters(self.model)
                self.optimizer = SplitMomentAdamW(
                    retain_params + forget_params,
                    lr=float(self.args.learning_rate),
                    betas=(float(self.args.adam_beta1), float(self.args.adam_beta2)),
                    eps=float(self.args.adam_epsilon),
                    weight_decay=float(self.args.weight_decay),
                )
            return self.optimizer

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            return super().compute_loss(
                model,
                {k: v for k, v in inputs.items() if k != "graft_flagged"},
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )

        def _next_anchor_loss_fn(self, model: Any) -> Callable[[], torch.Tensor] | None:
            if float(self._graft_config.anchor_weight) <= 0.0:
                return None
            if not self._graft_anchor_batches:
                raise ActuatorRefusal(
                    "GRAFT graft_anchor_weight > 0 but no anchor batches are loaded.",
                    code="missing_anchor_data",
                )
            raw_batch = self._graft_anchor_batches[
                self._graft_anchor_cursor % len(self._graft_anchor_batches)
            ]
            self._graft_anchor_cursor += 1
            prepared_anchor = self._prepare_inputs(dict(raw_batch))
            return lambda: self.compute_loss(model, prepared_anchor, num_items_in_batch=None)

        def _clip_grad_norm(self, model: Any) -> Any:
            return clip_graft_gradients(
                model,
                self.args.max_grad_norm,
                accelerator=self.accelerator,
                optimizer=self.optimizer,
            )

        def _get_grad_norm(self, model: Any, grad_norm: Any = None) -> Any:
            if grad_norm is None:
                unscale_graft_pre_grads(
                    model,
                    scaler=getattr(self.accelerator, "scaler", None),
                    optimizer=self.optimizer,
                )
            return super()._get_grad_norm(model, grad_norm=grad_norm)

        def evaluate(self, *eval_args: Any, **eval_kwargs: Any) -> dict[str, float]:
            prev_allow = getattr(self.data_collator, "allow_missing_flags", False)
            if hasattr(self.data_collator, "allow_missing_flags"):
                self.data_collator.allow_missing_flags = True
            try:
                with graft_mode(self.model, "retain_only"):
                    return super().evaluate(*eval_args, **eval_kwargs)
            finally:
                if hasattr(self.data_collator, "allow_missing_flags"):
                    self.data_collator.allow_missing_flags = prev_allow

        def prediction_step(
            self,
            model: Any,
            inputs: dict[str, Any],
            prediction_loss_only: bool,
            ignore_keys: list[str] | None = None,
        ) -> Any:
            clean = {k: v for k, v in inputs.items() if k != "graft_flagged"}
            with graft_mode(model, "retain_only"):
                return super().prediction_step(
                    model, clean, prediction_loss_only, ignore_keys=ignore_keys
                )

        def training_step(
            self, model: Any, inputs: dict[str, Any], num_items_in_batch: Any = None
        ) -> torch.Tensor:
            model.train()
            prepared = self._prepare_inputs(inputs)
            flagged = prepared.get("graft_flagged")
            if flagged is None:
                raise ActuatorRefusal(
                    "GRAFT SFT training_step received a batch without 'graft_flagged' flags; "
                    "refusing to default missing flags to False."
                )
            input_ids = prepared.get("input_ids")
            if isinstance(input_ids, torch.Tensor) and int(flagged.numel()) != int(
                input_ids.shape[0]
            ):
                raise ActuatorRefusal(
                    (
                        f"GRAFT SFT training_step flag mismatch: {int(flagged.numel())} "
                        f"flag(s) for {int(input_ids.shape[0])} batch row(s)."
                    )
                )
            current_gas = float(
                max(
                    1,
                    int(
                        getattr(self, "current_gradient_accumulation_steps", None)
                        or self.args.gradient_accumulation_steps
                        or 1
                    ),
                )
            )
            with self.compute_loss_context_manager():
                loss = graft_routed_backward(
                    model,
                    None,
                    prepared,
                    flagged,
                    backward_fn=self.accelerator.backward,
                    grad_scaler=getattr(self.accelerator, "scaler", None),
                    compute_masked_loss_fn=lambda full_in, rmask: _graft_sft_masked_loss(
                        self, model, full_in, rmask, num_items_in_batch
                    ),
                    anchor_loss_fn=self._next_anchor_loss_fn(model),
                    anchor_weight=float(self._graft_config.anchor_weight) / current_gas,
                )
            return loss.detach()

        def _save_checkpoint(self, model: Any, trial: Any, metrics: Any = None) -> None:
            super()._save_checkpoint(model, trial)
            ckpt_dir = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
            if ckpt_dir.is_dir():
                save_graft_checkpoint(self.model, self.optimizer, ckpt_dir)

        def train(self, resume_from_checkpoint: Any = None, *t_args: Any, **t_kwargs: Any) -> Any:
            if isinstance(resume_from_checkpoint, str):
                ckpt = Path(resume_from_checkpoint)
                if (ckpt / GRAFT_BRANCHES_FILE).is_file():
                    self.create_optimizer()
                    load_graft_checkpoint(self.model, self.optimizer, ckpt)
            return super().train(*t_args, resume_from_checkpoint=resume_from_checkpoint, **t_kwargs)

    return _GraftSFTTrainer


def build_graft_sft_trainer(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    args: Any,
    *,
    eval_dataset: Any = None,
    anchor_dataset: Any = None,
) -> Any:
    """Build an ``SFTTrainer`` wrapped with opt-in GRAFT gradient routing and ``SplitMomentAdamW``."""
    from actuator.adapters.trl.graft import (
        attach_graft_branches,
        load_graft_anchor_batches,
        prepare_graft_anchor_batches,
        resolve_graft_checker,
        validate_graft_runtime,
    )

    graft_cfg = validate_graft_runtime(
        recipe, model=model, args=args, has_explicit_anchor=(anchor_dataset is not None)
    )
    anchor_batches: list[dict[str, Any]] = []
    if float(graft_cfg.anchor_weight) > 0.0:
        anchor_bs = max(1, int(getattr(args, "per_device_train_batch_size", 1) or 1))
        anchor_max_len = int(
            getattr(args, "max_length", None) or recipe.trainer_settings.max_length or 512
        )
        if anchor_dataset is not None:
            anchor_batches = prepare_graft_anchor_batches(
                anchor_dataset, tokenizer, batch_size=anchor_bs, max_length=anchor_max_len
            )
        elif graft_cfg.anchor_dataset:
            anchor_batches = load_graft_anchor_batches(
                graft_cfg.anchor_dataset, tokenizer, batch_size=anchor_bs, max_length=anchor_max_len
            )
        else:
            raise ActuatorRefusal(
                (
                    "GRAFT graft_anchor_weight > 0 requires training.graft_anchor_dataset or "
                    "an explicit anchor_dataset."
                ),
                code="missing_anchor_data",
            )

    fp16_amp = bool(
        getattr(args, "fp16", False)
        or (getattr(recipe, "trainer_args", None) or {}).get("fp16", False)
    )
    attach_graft_branches(model, branch_width=graft_cfg.branch_width, fp16=fp16_amp)
    checker = resolve_graft_checker(graft_cfg.checker)

    raw_rows = [dataset[i] for i in range(len(dataset))]
    completions = [_extract_sft_row_text(r) for r in raw_rows]
    prompts = [r.get("prompt") for r in raw_rows]
    columns = {
        k: [r.get(k) for r in raw_rows]
        for k in dict.fromkeys(k for r in raw_rows for k in r if k != "prompt")
    }
    row_flags = [bool(f) for f in checker(completions, prompts=prompts, **columns)]
    if len(row_flags) != len(raw_rows):
        raise ActuatorRefusal(
            (
                f"GRAFT route_flagged checker returned {len(row_flags)} flag(s) for "
                f"{len(raw_rows)} SFT row(s)."
            )
        )
    if "_graft_flagged" in dataset.column_names:
        dataset = dataset.remove_columns(["_graft_flagged"])
    dataset = dataset.add_column("_graft_flagged", row_flags)
    args.remove_unused_columns = False

    trainer_cls = _make_graft_sft_trainer_cls(graft_cfg, anchor_batches)
    return trainer_cls(
        model=model,
        args=args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=None,
    )
